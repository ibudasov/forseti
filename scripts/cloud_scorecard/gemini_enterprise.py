"""Gemini Enterprise checks: API enablement, registration, access control, boundaries, observability, and linkage."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from scripts.cloud_scorecard import agent_engine, exit_criteria, gcp3, gcp4, gcp6
from scripts.cloud_scorecard.environment import Environment
from scripts.cloud_scorecard.model import Check, Cost, Outcome
from scripts.cloud_scorecard.redaction import redact

GROUP = "Gemini Enterprise"
DISCOVERY_ENGINE_API = "discoveryengine.googleapis.com"
VALID_LOCATIONS = frozenset({"global", "us", "eu"})
DEFAULT_LOCATION = "eu"
DEFAULT_ENGINE_ID = "forseti-enterprise"
EXPECTED_AGENT_ID = "forseti-conversational-agent"
EXPECTED_AGENT_DISPLAY_NAME = "Forseti Equity Research"
EXPECTED_REASONING_ENGINE_DISPLAY_NAME = "forseti-conversational-agent"
EXPECTED_REASONING_ENGINE_REGION = "europe-west4"
AGENT_IDENTITY = "forseti-conversational-agent"
ALLOWED_ENGINE_ACCESS_ROLES = frozenset(
    {
        "roles/discoveryengine.agentspaceUser",
        "roles/discoveryengine.user",
        "roles/discoveryengine.viewer",
    }
)
FORBIDDEN_PUBLIC_PRINCIPALS = frozenset({"allusers", "allauthenticatedusers"})
FORBIDDEN_PROJECT_ROLE_PREFIXES = (
    "roles/discoveryengine.",
    "roles/cloudsql.",
    "roles/secretmanager.",
    "roles/storage.",
    "roles/run.",
)
EXPECTED_METRICS = (
    "forseti/gemini_enterprise_error_count",
    "forseti/gemini_enterprise_session_count",
)
EXPECTED_ALERT = "Forseti Gemini Enterprise logged an error"
EXPECTED_AUDIT_LOG_TYPES = frozenset({"ADMIN_READ", "DATA_READ", "DATA_WRITE"})
SESSION_LINKAGE_FILTER = 'jsonPayload.event="analysis_completed" AND jsonPayload.caller_channel!=""'


def _passed(detail: str) -> Outcome:
    return Outcome.passed(redact(detail))


def _failed(detail: str) -> Outcome:
    return Outcome.failed(redact(detail))


def _pending(detail: str) -> Outcome:
    return Outcome.pending(redact(detail))


def _target_location() -> tuple[str | None, Outcome | None]:
    raw = os.getenv("GEMINI_ENTERPRISE_LOCATION", DEFAULT_LOCATION).strip().lower()
    location = raw or DEFAULT_LOCATION
    if location not in VALID_LOCATIONS:
        return None, _failed("Gemini Enterprise location must be one of global, us, eu")
    return location, None


def _target_engine_id() -> str:
    return os.getenv("GEMINI_ENTERPRISE_ENGINE_ID", DEFAULT_ENGINE_ID).strip() or DEFAULT_ENGINE_ID


def _is_enabled_service(item: Any, service_name: str) -> bool:
    if not isinstance(item, Mapping):
        return False
    config = item.get("config")
    config_name = config.get("name") if isinstance(config, Mapping) else None
    full_name = str(item.get("name") or "")
    matches_name = config_name == service_name or full_name.endswith(f"/{service_name}")
    state = item.get("state")
    is_enabled = state is None or str(state) == "ENABLED"
    return matches_name and is_enabled


def check_api_enabled(env: Environment) -> Outcome:
    services = env.gcloud(
        [
            "services",
            "list",
            "--enabled",
            f"--filter=config.name:{DISCOVERY_ENGINE_API}",
            "--project",
            env.project,
        ]
    )
    if isinstance(services, Sequence) and not isinstance(services, (str, bytes)):
        if any(_is_enabled_service(item, DISCOVERY_ENGINE_API) for item in services):
            return _passed(f"{DISCOVERY_ENGINE_API} is enabled")
    return _pending(f"{DISCOVERY_ENGINE_API} is not enabled yet")


def _extract_list(response: Any, key: str) -> list[Mapping[str, Any]]:
    if isinstance(response, Mapping):
        raw = response.get(key) or []
    elif isinstance(response, list):
        raw = response
    else:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [item for item in raw if isinstance(item, Mapping)]


def _lookup_discovery_engine(
    env: Environment, location: str, engine_id: str,
) -> tuple[Mapping[str, Any] | None, Outcome | None]:
    response = env.discovery_engine(
        ["projects", env.project, "locations", location, "collections", "default_collection", "engines"]
    )
    if response is None:
        return None, _pending(f"Gemini Enterprise engine {engine_id} does not exist yet in {location}")
    matches = [
        item
        for item in _extract_list(response, "engines")
        if str(item.get("name") or "").endswith(f"/engines/{engine_id}") or item.get("engineId") == engine_id
    ]
    if not matches:
        return None, _pending(f"Gemini Enterprise engine {engine_id} does not exist yet in {location}")
    if len(matches) > 1:
        return None, _failed(f"multiple Gemini Enterprise engines match {engine_id}")
    return matches[0], None


def _extract_agent_reasoning_engine(agent: Mapping[str, Any]) -> str:
    adk_def = agent.get("adkAgentDefinition")
    if not isinstance(adk_def, Mapping):
        return ""
    provisioned = adk_def.get("provisionedReasoningEngine")
    if not isinstance(provisioned, Mapping):
        return ""
    return str(provisioned.get("reasoningEngine") or "").strip()


def _matches_forseti_agent(agent: Mapping[str, Any]) -> bool:
    name = str(agent.get("name") or "")
    if name.endswith(f"/agents/{EXPECTED_AGENT_ID}"):
        return True
    if agent.get("displayName") == EXPECTED_AGENT_DISPLAY_NAME:
        return True
    return bool(_extract_agent_reasoning_engine(agent))


def _lookup_registered_adk_agent(
    env: Environment, location: str, engine_id: str,
) -> tuple[Mapping[str, Any] | None, Outcome | None]:
    response = env.discovery_engine(
        [
            "projects",
            env.project,
            "locations",
            location,
            "collections",
            "default_collection",
            "engines",
            engine_id,
            "assistants",
            "default_assistant",
            "agents",
        ]
    )
    if response is None:
        return None, _failed(f"Gemini Enterprise default_assistant agents unavailable for {engine_id}")
    matches = [agent for agent in _extract_list(response, "agents") if _matches_forseti_agent(agent)]
    if not matches:
        return None, _failed(f"Gemini Enterprise engine {engine_id} has no registered ADK agent")
    if len(matches) > 1:
        return None, _failed(f"multiple Gemini Enterprise agents match {EXPECTED_AGENT_ID}")
    return matches[0], None


def _lookup_target_reasoning_engine(env: Environment) -> tuple[str | None, Outcome | None]:
    response = env.vertex_ai(
        ["projects", env.project, "locations", EXPECTED_REASONING_ENGINE_REGION, "reasoningEngines"]
    )
    if response is None:
        return None, _failed(
            f"Agent Engine {EXPECTED_REASONING_ENGINE_DISPLAY_NAME} is missing in {EXPECTED_REASONING_ENGINE_REGION}"
        )
    matches = [
        item
        for item in _extract_list(response, "reasoningEngines")
        if item.get("displayName") == EXPECTED_REASONING_ENGINE_DISPLAY_NAME
    ]
    if not matches:
        return None, _failed(
            f"Agent Engine {EXPECTED_REASONING_ENGINE_DISPLAY_NAME} is missing in {EXPECTED_REASONING_ENGINE_REGION}"
        )
    if len(matches) > 1:
        return None, _failed(f"multiple Agent Engine resources match {EXPECTED_REASONING_ENGINE_DISPLAY_NAME}")
    engine = matches[0]
    state = engine.get("state")
    if state is not None and str(state) != "ACTIVE":
        return None, _failed(f"Agent Engine {EXPECTED_REASONING_ENGINE_DISPLAY_NAME} is not ACTIVE")
    resource_name = str(engine.get("name") or "").strip()
    if not resource_name:
        return None, _failed(f"Agent Engine {EXPECTED_REASONING_ENGINE_DISPLAY_NAME} has no resource name")
    return resource_name, None


def check_registration(env: Environment) -> Outcome:
    location, loc_error = _target_location()
    if loc_error is not None or location is None:
        return loc_error or _failed("Gemini Enterprise location is invalid")
    engine_id = _target_engine_id()
    _, engine_error = _lookup_discovery_engine(env, location, engine_id)
    if engine_error is not None:
        return engine_error
    agent, agent_error = _lookup_registered_adk_agent(env, location, engine_id)
    if agent_error is not None or agent is None:
        return agent_error or _failed(f"Gemini Enterprise engine {engine_id} has no registered ADK agent")
    state = agent.get("state")
    if state is not None and str(state) != "ACTIVE":
        return _failed(f"Gemini Enterprise agent {EXPECTED_AGENT_ID} is not ACTIVE")
    linked_re = _extract_agent_reasoning_engine(agent)
    if not linked_re:
        return _failed(f"Gemini Enterprise agent {EXPECTED_AGENT_ID} has no Reasoning Engine target")
    if f"/locations/{EXPECTED_REASONING_ENGINE_REGION}/reasoningEngines/" not in linked_re:
        return _failed(f"Gemini Enterprise agent Reasoning Engine target is not in {EXPECTED_REASONING_ENGINE_REGION}")
    expected_re, re_error = _lookup_target_reasoning_engine(env)
    if re_error is not None or expected_re is None:
        return re_error or _failed(f"Agent Engine {EXPECTED_REASONING_ENGINE_DISPLAY_NAME} is unavailable")
    if linked_re != expected_re:
        return _failed("Gemini Enterprise agent points to unexpected Reasoning Engine")
    return _passed(f"Gemini Enterprise engine {engine_id} ({location}) links active ADK agent to {EXPECTED_AGENT_ID}")


def _is_forbidden_public_principal(member: str) -> bool:
    normalized = member.strip().lower()
    return normalized in FORBIDDEN_PUBLIC_PRINCIPALS or normalized.startswith("domain:")


def _is_google_managed_service_account(member: str) -> bool:
    stripped = member.strip()
    if not stripped.lower().startswith("serviceaccount:"):
        return False
    email = stripped.split(":", 1)[1]
    return bool(re.search(exit_criteria.GOOGLE_MANAGED_ACCOUNT, email))


def _evaluate_access_member(member: str, role: str, users: set[str], groups: set[str]) -> str | None:
    if _is_forbidden_public_principal(member):
        return "Gemini Enterprise IAM policy contains forbidden public or domain principal"
    if role not in ALLOWED_ENGINE_ACCESS_ROLES:
        return None
    normalized = member.strip().lower()
    if normalized.startswith("user:"):
        users.add(normalized)
        return None
    if normalized.startswith("group:"):
        groups.add(normalized)
        return None
    if normalized.startswith("serviceaccount:"):
        if not _is_google_managed_service_account(member):
            return "Gemini Enterprise user-access policy contains unexpected serviceAccount principal"
        return None
    return "Gemini Enterprise user-access policy contains unexpected principal type"


def _evaluate_access_bindings(bindings: Sequence[Any]) -> tuple[int, int, str | None]:
    users: set[str] = set()
    groups: set[str] = set()
    for binding in bindings:
        if not isinstance(binding, Mapping):
            continue
        role = str(binding.get("role") or "")
        members = binding.get("members") or []
        if not isinstance(members, Sequence) or isinstance(members, (str, bytes)):
            continue
        for member in members:
            if not isinstance(member, str):
                continue
            error = _evaluate_access_member(member, role, users, groups)
            if error is not None:
                return 0, 0, error
    return len(users), len(groups), None


def check_access_control(env: Environment) -> Outcome:
    location, loc_error = _target_location()
    if loc_error is not None or location is None:
        return loc_error or _failed("Gemini Enterprise location is invalid")
    engine_id = _target_engine_id()
    _, engine_error = _lookup_discovery_engine(env, location, engine_id)
    if engine_error is not None:
        return engine_error
    policy = env.discovery_engine(
        [
            "projects",
            env.project,
            "locations",
            location,
            "collections",
            "default_collection",
            "engines",
            f"{engine_id}:getIamPolicy",
        ]
    )
    if policy is None:
        return _pending(f"Gemini Enterprise engine {engine_id} IAM policy is unavailable")
    if not isinstance(policy, Mapping):
        return _failed("Gemini Enterprise IAM policy response malformed")
    raw_bindings = policy.get("bindings")
    bindings = [] if raw_bindings is None else raw_bindings
    if not isinstance(bindings, Sequence) or isinstance(bindings, (str, bytes)):
        return _failed("Gemini Enterprise IAM policy bindings malformed")
    user_count, group_count, error = _evaluate_access_bindings(bindings)
    if error is not None:
        return _failed(error)
    if user_count + group_count < 1:
        return _failed("Gemini Enterprise engine has no authorized user or group principals")
    return _passed(f"Gemini Enterprise access restricted to {user_count} user and {group_count} group principal(s)")


def _classify_role_violation(role: str, *, prefix: str = "") -> str:
    if role.startswith(FORBIDDEN_PROJECT_ROLE_PREFIXES):
        category = role.removeprefix("roles/").split(".", 1)[0]
        return f"{prefix}forbidden {category} project role"
    return f"{prefix}unexpected project role"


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
        if role_name not in agent_engine.ALLOWED_PROJECT_ROLE_NAMES:
            violations.append(_classify_role_violation(f"roles/{role_name}", prefix="manifest "))
    return violations


def _manifest_violations(env: Environment) -> list[str]:
    accounts = env.manifest.get("service_accounts", {})
    account = accounts.get(AGENT_IDENTITY) if isinstance(accounts, Mapping) else None
    if not isinstance(account, Mapping):
        return [f"{AGENT_IDENTITY} missing from manifest"]
    violations = _manifest_role_violations(account)
    staging_buckets = {
        "forseti-505116-agent-engine-staging",
        f"{env.project}-{agent_engine.STAGING_BUCKET_SUFFIX}",
    }
    for grant in env.manifest.get("resource_grants") or []:
        if isinstance(grant, Mapping) and grant.get("member") == AGENT_IDENTITY:
            issue = agent_engine._manifest_grant_violation(grant, staging_buckets)
            if issue:
                violations.append(issue)
    if agent_engine._has_agent_state_grant(env.manifest):
        violations.append("manifest grants state bucket to conversational agent")
    return violations


def _project_policy_violations(policy: Mapping[str, Any], sa_member: str) -> list[str]:
    violations: list[str] = []
    for binding in policy.get("bindings") or []:
        if not isinstance(binding, Mapping) or sa_member not in (binding.get("members") or []):
            continue
        role = str(binding.get("role") or "")
        if role.startswith(FORBIDDEN_PROJECT_ROLE_PREFIXES):
            violations.append(_classify_role_violation(role))
        elif role not in agent_engine.ALLOWED_PROJECT_ROLES or bool(binding.get("condition")):
            violations.append("unexpected project role")
    return violations


def check_privilege_boundary(env: Environment) -> Outcome:
    manifest_issues = _manifest_violations(env)
    if manifest_issues:
        return _failed("; ".join(dict.fromkeys(manifest_issues)))

    sa_member = f"serviceAccount:{env.service_account_email(AGENT_IDENTITY)}"
    project_policy = env.gcloud(["projects", "get-iam-policy", env.project])
    if isinstance(project_policy, Mapping):
        project_issues = _project_policy_violations(project_policy, sa_member)
        if project_issues:
            return _failed("; ".join(dict.fromkeys(project_issues)))

    for secret in gcp3.SECRETS:
        secret_policy = env.gcloud(["secrets", "get-iam-policy", secret, "--project", env.project])
        if isinstance(secret_policy, Mapping) and agent_engine._has_member_in_policy(secret_policy, sa_member):
            return _failed(f"{AGENT_IDENTITY} has forbidden Secret Manager grant")

    artifacts_policy = env.gcloud(
        [
            "storage",
            "buckets",
            "get-iam-policy",
            f"gs://{env.project}-{agent_engine.ARTIFACTS_BUCKET_SUFFIX}",
            "--project",
            env.project,
        ]
    )
    if isinstance(artifacts_policy, Mapping) and agent_engine._has_member_in_policy(artifacts_policy, sa_member):
        return _failed(f"{AGENT_IDENTITY} has forbidden artifacts bucket grant")

    if project_policy is None:
        return _pending("project IAM policy is not available yet")
    return _passed(f"{AGENT_IDENTITY} retains zero Discovery Engine, Cloud SQL, Secret Manager, or artifacts grants")


def _has_discovery_engine_audit_config(project_policy: Any) -> bool:
    if not isinstance(project_policy, Mapping):
        return False
    for entry in project_policy.get("auditConfigs") or []:
        if not isinstance(entry, Mapping) or entry.get("service") != DISCOVERY_ENGINE_API:
            continue
        configs = [cfg for cfg in (entry.get("auditLogConfigs") or []) if isinstance(cfg, Mapping)]
        if any(cfg.get("exemptedMembers") for cfg in configs):
            return False
        log_types = {str(cfg.get("logType") or "") for cfg in configs}
        if EXPECTED_AUDIT_LOG_TYPES <= log_types:
            return True
    return False


def check_observability(env: Environment) -> Outcome:
    metrics = env.gcloud(["logging", "metrics", "list", "--project", env.project]) or []
    enabled_metrics = {
        metric.get("name")
        for metric in metrics
        if isinstance(metric, Mapping) and not metric.get("disabled", False)
    }
    missing_metrics = [name for name in EXPECTED_METRICS if name not in enabled_metrics]

    policies = env.gcloud(["monitoring", "policies", "list", "--project", env.project]) or []
    enabled_alerts = {
        policy.get("displayName")
        for policy in policies
        if isinstance(policy, Mapping) and gcp6._is_enabled(dict(policy))
    }

    project_policy = env.gcloud(["projects", "get-iam-policy", env.project])
    problems: list[str] = []
    if missing_metrics:
        problems.append(f"missing or disabled metrics: {', '.join(missing_metrics)}")
    if EXPECTED_ALERT not in enabled_alerts:
        problems.append(f"missing or disabled alert: {EXPECTED_ALERT}")
    if not _has_discovery_engine_audit_config(project_policy):
        problems.append(f"missing auditConfigs for {DISCOVERY_ENGINE_API}")
    if problems:
        return _failed("; ".join(problems))
    return _passed("Gemini Enterprise metrics, alert policy, and Discovery Engine audit config enabled")


def _verify_persisted_run(
    env: Environment,
    token: str,
    run_id: str,
    expected_session_id: str,
    expected_caller_channel: str,
) -> str | None:
    service = gcp4._service(env)
    if service is None:
        return None
    service_url = gcp4._service_url(service).rstrip("/")
    if not service_url:
        return None
    status, body = gcp4._http_get(f"{service_url}/runs/{quote(run_id, safe='')}", token)
    if status != 200:
        return f"authenticated /runs lookup returned HTTP {status}"
    try:
        run_data = json.loads(body)
    except json.JSONDecodeError:
        return "authenticated /runs response was not valid JSON"
    if not isinstance(run_data, Mapping):
        return "authenticated /runs response was not a JSON object"
    if run_data.get("session_id") != expected_session_id:
        return "persisted AgentRun session_id does not match analysis log"
    if expected_caller_channel and run_data.get("caller_channel") != expected_caller_channel:
        return "persisted AgentRun caller_channel does not match analysis log"
    return None


def _extract_run_linkage(entry: Mapping[str, Any]) -> tuple[str, str, str] | None:
    payload = entry.get("jsonPayload")
    if not isinstance(payload, Mapping):
        return None
    run_id = str(payload.get("run_id") or "").strip()
    session_id = str(payload.get("session_id") or "").strip()
    caller_channel = str(payload.get("caller_channel") or "").strip()
    if not run_id or not session_id:
        return None
    return run_id, session_id, caller_channel


def check_session_linkage(env: Environment) -> Outcome:
    entries = (
        env.gcloud(
            [
                "logging",
                "read",
                SESSION_LINKAGE_FILTER,
                "--freshness=7d",
                "--limit=5",
                "--project",
                env.project,
            ]
        )
        or []
    )
    if not entries:
        return _pending("no caller-channel analysis_completed logs in the last 7 days")

    for entry in entries:
        if not isinstance(entry, Mapping):
            return _failed("recent caller-channel analysis log entry is malformed")
        trace = str(entry.get("trace") or "").strip()
        payload = entry.get("jsonPayload")
        session_id = str(payload.get("session_id") or "").strip() if isinstance(payload, Mapping) else ""
        if not trace or not session_id:
            return _failed("recent caller-channel analysis log is missing trace or session_id")

    token = os.environ.get("SCORECARD_ID_TOKEN", "").strip()
    if token:
        linkage = next((_extract_run_linkage(entry) for entry in entries if isinstance(entry, Mapping)), None)
        if linkage is not None:
            run_id, session_id, caller_channel = linkage
            error = _verify_persisted_run(env, token, run_id, session_id, caller_channel)
            if error is not None:
                return _failed(error)

    return _passed(f"{len(entries)} recent caller-channel analysis log(s) include trace and session_id")


CHECKS = (
    Check(
        "gemini-enterprise.api-enabled",
        GROUP,
        "Discovery Engine API (discoveryengine.googleapis.com) is enabled",
        Cost.FREE,
        check_api_enabled,
    ),
    Check(
        "gemini-enterprise.registration",
        GROUP,
        "Gemini Enterprise engine links active ADK agent to forseti-conversational-agent",
        Cost.FREE,
        check_registration,
    ),
    Check(
        "gemini-enterprise.access-control",
        GROUP,
        "Gemini Enterprise engine restricts access to authorized user/group principals only",
        Cost.FREE,
        check_access_control,
    ),
    Check(
        "gemini-enterprise.privilege-boundary",
        GROUP,
        "forseti-conversational-agent retains zero Discovery Engine, Cloud SQL, Secret Manager, or artifacts grants",
        Cost.FREE,
        check_privilege_boundary,
    ),
    Check(
        "gemini-enterprise.observability",
        GROUP,
        "Gemini Enterprise log metrics, alert policy, and Discovery Engine audit config are enabled",
        Cost.FREE,
        check_observability,
    ),
    Check(
        "gemini-enterprise.session-linkage",
        GROUP,
        "Recent caller-channel analysis logs carry Cloud Trace and session_id linkage",
        Cost.FREE,
        check_session_linkage,
    ),
)
