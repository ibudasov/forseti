"""Agent Engine checks: deployment, identity, API invoker, privilege boundaries, and staging bucket."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from scripts.cloud_scorecard import gcp3
from scripts.cloud_scorecard.environment import Environment
from scripts.cloud_scorecard.model import Check, Cost, Outcome
from scripts.cloud_scorecard.redaction import redact

GROUP = "Agent Engine"
EXPECTED_REGION = "europe-west4"
DISPLAY_NAME = "forseti-conversational-agent"
AGENT_IDENTITY = "forseti-conversational-agent"
API_SERVICE = "forseti-api"
STAGING_BUCKET_SUFFIX = "agent-engine-staging"
ARTIFACTS_BUCKET_SUFFIX = "artifacts"
ALLOWED_PROJECT_ROLE_NAMES = frozenset({"aiplatform.user", "cloudtrace.agent", "logging.logWriter"})
ALLOWED_PROJECT_ROLES = frozenset(f"roles/{role}" for role in ALLOWED_PROJECT_ROLE_NAMES)
FORBIDDEN_PROJECT_ROLE_PREFIXES = ("roles/cloudsql.", "roles/secretmanager.", "roles/storage.", "roles/run.")


def _passed(detail: str) -> Outcome:
    return Outcome.passed(redact(detail))


def _failed(detail: str) -> Outcome:
    return Outcome.failed(redact(detail))


def _pending(detail: str) -> Outcome:
    return Outcome.pending(redact(detail))


def _extract_engines(response: Any) -> list[Mapping[str, Any]]:
    if isinstance(response, Mapping):
        raw = response.get("reasoningEngines") or []
    elif isinstance(response, list):
        raw = response
    else:
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _lookup_agent_engine(env: Environment) -> tuple[Mapping[str, Any] | None, Outcome | None]:
    if env.region != EXPECTED_REGION:
        return None, _failed(f"Agent Engine region must be {EXPECTED_REGION}")
    response = env.vertex_ai(["projects", env.project, "locations", EXPECTED_REGION, "reasoningEngines"])
    if response is None:
        return None, _failed(f"Agent Engine {DISPLAY_NAME} is missing in {EXPECTED_REGION}")
    matches = [item for item in _extract_engines(response) if item.get("displayName") == DISPLAY_NAME]
    if not matches:
        return None, _failed(f"Agent Engine {DISPLAY_NAME} is missing in {EXPECTED_REGION}")
    if len(matches) > 1:
        return None, _failed(f"multiple Agent Engine resources match {DISPLAY_NAME}")
    return matches[0], None


def check_deployment(env: Environment) -> Outcome:
    engine, error = _lookup_agent_engine(env)
    if error is not None or engine is None:
        return error or _failed(f"Agent Engine {DISPLAY_NAME} is missing in {EXPECTED_REGION}")
    name = str(engine.get("name") or "")
    if f"/locations/{EXPECTED_REGION}/" not in name:
        return _failed(f"Agent Engine {DISPLAY_NAME} has unexpected resource location")
    state = engine.get("state")
    if state is not None and str(state) != "ACTIVE":
        return _failed(f"Agent Engine {DISPLAY_NAME} is not ACTIVE")
    return _passed(f"Agent Engine {DISPLAY_NAME} is active in {EXPECTED_REGION}")


def check_service_account(env: Environment) -> Outcome:
    engine, error = _lookup_agent_engine(env)
    if error is not None or engine is None:
        return error or _failed(f"Agent Engine {DISPLAY_NAME} is missing in {EXPECTED_REGION}")
    spec = engine.get("spec")
    if not isinstance(spec, Mapping):
        return _failed("Agent Engine has no explicit service account configured")
    expected_sa = env.service_account_email(AGENT_IDENTITY)
    actual_sa = str(spec.get("serviceAccount") or "").strip()
    if not actual_sa:
        return _failed("Agent Engine has no explicit service account configured")
    if actual_sa != expected_sa:
        return _failed(f"Agent Engine does not run as {AGENT_IDENTITY}")
    effective_id = str(spec.get("effectiveIdentity") or "").strip()
    if effective_id and effective_id != expected_sa:
        return _failed(f"Agent Engine effective identity does not match {AGENT_IDENTITY}")
    return _passed(f"Agent Engine runs as {AGENT_IDENTITY}")


def check_api_invoker(env: Environment) -> Outcome:
    policy = env.gcloud([
        "run", "services", "get-iam-policy", API_SERVICE,
        "--region", env.region, "--project", env.project,
    ])
    if policy is None:
        return _failed(f"Cloud Run service {API_SERVICE} IAM policy is unavailable")
    expected_member = f"serviceAccount:{env.service_account_email(AGENT_IDENTITY)}"
    has_invoker = any(
        isinstance(binding, Mapping)
        and binding.get("role") == "roles/run.invoker"
        and not binding.get("condition")
        and expected_member in (binding.get("members") or [])
        for binding in (policy.get("bindings") or [])
    )
    if not has_invoker:
        return _failed(f"{AGENT_IDENTITY} lacks unconditional roles/run.invoker on {API_SERVICE}")
    return _passed(f"{AGENT_IDENTITY} holds unconditional roles/run.invoker on {API_SERVICE}")


def _manifest_role_violations(account: Mapping[str, Any]) -> list[str]:
    violations: list[str] = []
    if account.get("workflow") is not None:
        violations.append("manifest grants workflow trigger to conversational agent")
    if account.get("act_as"):
        violations.append("manifest grants act_as to conversational agent")
    cond_roles = [
        str(grant.get("role") or "")
        for grant in (account.get("conditional_project_roles") or [])
        if isinstance(grant, Mapping)
    ]
    if cond_roles:
        violations.append("manifest grants conditional project roles to conversational agent")
    raw_roles = [str(role) for role in (account.get("project_roles") or [])]
    for role_name in sorted(set(raw_roles) | set(cond_roles)):
        if role_name not in ALLOWED_PROJECT_ROLE_NAMES:
            violations.append(_classify_role_violation(f"roles/{role_name}", prefix="manifest "))
    return violations


def _manifest_grant_violation(grant: Mapping[str, Any], staging_buckets: set[str]) -> str | None:
    kind = str(grant.get("kind") or "")
    resource = str(grant.get("resource") or "")
    role = str(grant.get("role") or "")
    if kind == "service" and resource == API_SERVICE and role == "run.invoker":
        return None
    if kind == "bucket" and resource in staging_buckets and role == "storage.objectViewer":
        return None
    if kind == "secret":
        return "manifest grants Secret Manager resource to conversational agent"
    if kind == "job":
        return "manifest grants Cloud Run job to conversational agent"
    if kind == "bucket":
        return "manifest grants unexpected bucket to conversational agent"
    return "manifest grants unexpected resource to conversational agent"


def _has_agent_state_grant(manifest: Mapping[str, Any]) -> bool:
    for grant in manifest.get("state_grants") or []:
        if isinstance(grant, Mapping) and grant.get("member") == AGENT_IDENTITY:
            return True
    return False


def _manifest_violations(env: Environment) -> list[str]:
    accounts = env.manifest.get("service_accounts", {})
    account = accounts.get(AGENT_IDENTITY) if isinstance(accounts, Mapping) else None
    if not isinstance(account, Mapping):
        return [f"{AGENT_IDENTITY} missing from manifest"]
    violations = _manifest_role_violations(account)
    staging_buckets = {
        "forseti-505116-agent-engine-staging",
        f"{env.project}-{STAGING_BUCKET_SUFFIX}",
    }
    for grant in env.manifest.get("resource_grants") or []:
        if isinstance(grant, Mapping) and grant.get("member") == AGENT_IDENTITY:
            issue = _manifest_grant_violation(grant, staging_buckets)
            if issue:
                violations.append(issue)
    if _has_agent_state_grant(env.manifest):
        violations.append("manifest grants state bucket to conversational agent")
    return violations


def _classify_role_violation(role: str, *, prefix: str = "") -> str:
    if role.startswith(FORBIDDEN_PROJECT_ROLE_PREFIXES):
        category = role.removeprefix("roles/").split(".", 1)[0]
        return f"{prefix}forbidden {category} project role"
    return f"{prefix}unexpected project role"


def _project_policy_violations(policy: Mapping[str, Any], sa_member: str) -> list[str]:
    violations: list[str] = []
    for binding in policy.get("bindings") or []:
        if not isinstance(binding, Mapping) or sa_member not in (binding.get("members") or []):
            continue
        role = str(binding.get("role") or "")
        if role.startswith(FORBIDDEN_PROJECT_ROLE_PREFIXES):
            violations.append(_classify_role_violation(role))
        elif role not in ALLOWED_PROJECT_ROLES or bool(binding.get("condition")):
            violations.append("unexpected project role")
    return violations


def _has_member_in_policy(policy: Mapping[str, Any], member: str) -> bool:
    return any(
        isinstance(binding, Mapping) and member in (binding.get("members") or [])
        for binding in (policy.get("bindings") or [])
    )


def check_privilege_boundary(env: Environment) -> Outcome:
    manifest_issues = _manifest_violations(env)
    if manifest_issues:
        return _failed("; ".join(dict.fromkeys(manifest_issues)))

    sa_member = f"serviceAccount:{env.service_account_email(AGENT_IDENTITY)}"
    project_policy = env.gcloud(["projects", "get-iam-policy", env.project])
    if project_policy is not None:
        project_issues = _project_policy_violations(project_policy, sa_member)
        if project_issues:
            return _failed("; ".join(dict.fromkeys(project_issues)))

    for secret in gcp3.SECRETS:
        secret_policy = env.gcloud(["secrets", "get-iam-policy", secret, "--project", env.project])
        if secret_policy is not None and _has_member_in_policy(secret_policy, sa_member):
            return _failed(f"{AGENT_IDENTITY} has forbidden Secret Manager grant")

    artifacts_policy = env.gcloud([
        "storage", "buckets", "get-iam-policy",
        f"gs://{env.project}-{ARTIFACTS_BUCKET_SUFFIX}", "--project", env.project,
    ])
    if artifacts_policy is not None and _has_member_in_policy(artifacts_policy, sa_member):
        return _failed(f"{AGENT_IDENTITY} has forbidden artifacts bucket grant")

    if project_policy is None:
        return _pending("project IAM policy is not available yet")
    return _passed(f"{AGENT_IDENTITY} respects least-privilege boundaries")


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _is_archived_delete_rule(rule: Mapping[str, Any]) -> bool:
    action = _as_mapping(rule.get("action"))
    if action.get("type") != "Delete":
        return False
    cond = _as_mapping(rule.get("condition"))
    num_newer = cond.get("numNewerVersions", cond.get("num_newer_versions"))
    days = cond.get("daysSinceNoncurrentTime", cond.get("days_since_noncurrent_time"))
    with_state = cond.get("withState") or cond.get("with_state")
    is_archived = with_state == "ARCHIVED" or (with_state is None and cond.get("isLive") is False)
    return num_newer == 3 and days == 30 and is_archived


def _has_archived_lifecycle_rule(rules: Sequence[Mapping[str, Any]]) -> bool:
    return any(isinstance(rule, Mapping) and _is_archived_delete_rule(rule) for rule in rules)


def _staging_bucket_problems(bucket: Mapping[str, Any]) -> list[str]:
    iam_cfg = _as_mapping(bucket.get("iamConfiguration"))
    ubla_cfg = _as_mapping(iam_cfg.get("uniformBucketLevelAccess"))
    ubla = (
        bucket.get("uniform_bucket_level_access") is True
        or ubla_cfg.get("enabled") is True
    )
    pap = (
        bucket.get("public_access_prevention") == "enforced"
        or iam_cfg.get("publicAccessPrevention") == "enforced"
    )
    versioning_cfg = _as_mapping(bucket.get("versioning"))
    versioning = (
        versioning_cfg.get("enabled") is True
        or bucket.get("versioning_enabled") is True
    )
    location = bucket.get("location")
    lc_cfg = _as_mapping(bucket.get("lifecycle_config"))
    lc = _as_mapping(bucket.get("lifecycle"))
    raw_rules = lc_cfg.get("rule") or lc.get("rule") or []
    rules = raw_rules if isinstance(raw_rules, Sequence) and not isinstance(raw_rules, (str, bytes)) else []
    problems = [
        label
        for ok, label in (
            (ubla, "uniformBucketLevelAccess disabled"),
            (pap, "publicAccessPrevention not enforced"),
            (versioning, "versioning disabled"),
            (location is None or str(location).lower() == EXPECTED_REGION, "unexpected location"),
            (_has_archived_lifecycle_rule(rules), "missing ARCHIVED noncurrent-version Delete lifecycle rule"),
        )
        if not ok
    ]
    return problems


def check_staging_bucket(env: Environment) -> Outcome:
    bucket = env.gcloud(["storage", "buckets", "describe", f"gs://{env.project}-{STAGING_BUCKET_SUFFIX}"])
    if bucket is None:
        return _pending("Agent Engine staging bucket does not exist yet")
    problems = _staging_bucket_problems(bucket)
    if problems:
        return _failed(f"Agent Engine staging bucket policy issue: {', '.join(problems)}")
    return _passed("Agent Engine staging bucket policy, versioning and lifecycle valid")


CHECKS = (
    Check(
        "agent-engine.deployment",
        GROUP,
        "Agent Engine resource exists and is ACTIVE in europe-west4",
        Cost.FREE,
        check_deployment,
    ),
    Check(
        "agent-engine.service-account",
        GROUP,
        "Agent Engine runs as forseti-conversational-agent",
        Cost.FREE,
        check_service_account,
    ),
    Check(
        "agent-engine.api-invoker",
        GROUP,
        "forseti-conversational-agent holds unconditional roles/run.invoker on forseti-api",
        Cost.FREE,
        check_api_invoker,
    ),
    Check(
        "agent-engine.privilege-boundary",
        GROUP,
        "forseti-conversational-agent has zero Cloud SQL, Secret Manager, or artifacts bucket grants",
        Cost.FREE,
        check_privilege_boundary,
    ),
    Check(
        "agent-engine.staging-bucket",
        GROUP,
        "Agent Engine staging bucket enforces UBLA, PAP, versioning, and ARCHIVED lifecycle",
        Cost.FREE,
        check_staging_bucket,
    ),
)
