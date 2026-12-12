"""Release Eval checks: Cloud Run system-judges job and least-privilege IAM boundaries."""
from __future__ import annotations

from typing import Any, Mapping

from scripts.cloud_scorecard.environment import Environment
from scripts.cloud_scorecard.model import Check, Cost, Outcome
from scripts.cloud_scorecard.redaction import redact

GROUP = "Release Eval"
JOB_NAME = "forseti-release-eval"
JOB_IDENTITY = "forseti-jobs"
RELEASE_EVAL_IDENTITY = "forseti-release-eval"
EXPECTED_REPORT_PATH = "/gcs/reports/release-eval/system-judges-latest.json"
MUTATING_ROLE_MARKERS = ("admin", "developer", "editor", "writer")
FORBIDDEN_PROJECT_ROLE_PREFIXES = ("roles/secretmanager.", "roles/cloudsql.", "roles/storage.")


def _passed(detail: str) -> Outcome:
    return Outcome.passed(redact(detail))


def _failed(detail: str) -> Outcome:
    return Outcome.failed(redact(detail))


def _pending(detail: str) -> Outcome:
    return Outcome.pending(redact(detail))


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _job_template_spec(job: Mapping[str, Any]) -> Mapping[str, Any]:
    outer = _as_mapping(_as_mapping(job.get("spec")).get("template"))
    v1_spec = _as_mapping(_as_mapping(outer.get("spec")).get("template")).get("spec")
    if isinstance(v1_spec, Mapping) and v1_spec:
        return v1_spec
    v2_template = _as_mapping(job.get("template")).get("template")
    return _as_mapping(v2_template)


def _gcs_bucket_name(volume: Mapping[str, Any]) -> str:
    gcs = _as_mapping(volume.get("gcs"))
    if gcs.get("bucket"):
        return str(gcs["bucket"])
    csi = _as_mapping(volume.get("csi"))
    attrs = _as_mapping(csi.get("volumeAttributes"))
    return str(attrs.get("bucketName") or "")


def _has_cloudsql_mount(job: Mapping[str, Any], mounts: Mapping[str, str]) -> bool:
    if "/cloudsql" in mounts:
        return True
    template = _as_mapping(_as_mapping(job.get("spec")).get("template"))
    annotations = _as_mapping(_as_mapping(template.get("metadata")).get("annotations"))
    return bool(annotations.get("run.googleapis.com/cloudsql-instances"))


def _container_env(container: Mapping[str, Any]) -> dict[str, str]:
    env_items = container.get("env") or []
    return {
        str(item["name"]): str(item.get("value", ""))
        for item in env_items
        if isinstance(item, Mapping) and "name" in item
    }


def _container_mounts(container: Mapping[str, Any]) -> dict[str, str]:
    mount_items = container.get("volumeMounts") or []
    return {
        str(mount["mountPath"]): str(mount["name"])
        for mount in mount_items
        if isinstance(mount, Mapping) and mount.get("mountPath") and mount.get("name")
    }


def _first_container(spec: Mapping[str, Any]) -> Mapping[str, Any]:
    containers = spec.get("containers")
    if isinstance(containers, list) and containers:
        return _as_mapping(containers[0])
    return {}


def _volumes_by_name(spec: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    volumes: dict[str, Mapping[str, Any]] = {}
    for vol in spec.get("volumes") or []:
        if isinstance(vol, Mapping) and "name" in vol:
            volumes[str(vol["name"])] = vol
    return volumes


def _gcs_mount_problem(
    env: Environment,
    mounts: Mapping[str, str],
    volumes: Mapping[str, Mapping[str, Any]],
) -> str | None:
    gcs_vol_name = mounts.get("/gcs")
    if not gcs_vol_name:
        return "missing /gcs mount"
    bucket = _gcs_bucket_name(_as_mapping(volumes.get(gcs_vol_name)))
    if bucket != f"{env.project}-artifacts":
        return "wrong artifacts bucket mount"
    return None


def _job_problems(env: Environment, job: Mapping[str, Any]) -> list[str]:
    spec = _job_template_spec(job)
    service_account = str(spec.get("serviceAccountName") or spec.get("serviceAccount") or "")
    first_container = _first_container(spec)
    env_map = _container_env(first_container)
    mounts = _container_mounts(first_container)
    volumes = _volumes_by_name(spec)

    problems: list[str] = []
    if service_account != env.service_account_email(JOB_IDENTITY):
        problems.append("unexpected service account")
    if "CONFIRM_COST" in env_map:
        problems.append("static CONFIRM_COST must not be set")
    if env_map.get("SYSTEM_JUDGES_REPORT_PATH") != EXPECTED_REPORT_PATH:
        problems.append(f"SYSTEM_JUDGES_REPORT_PATH!={EXPECTED_REPORT_PATH}")
    gcs_problem = _gcs_mount_problem(env, mounts, volumes)
    if gcs_problem:
        problems.append(gcs_problem)
    if not _has_cloudsql_mount(job, mounts):
        problems.append("missing /cloudsql mount")
    return problems


def check_job(env: Environment) -> Outcome:
    job = env.gcloud(["run", "jobs", "describe", JOB_NAME, "--region", env.region, "--project", env.project])
    if job is None:
        return _pending(f"Cloud Run job {JOB_NAME} does not exist yet")
    if not isinstance(job, Mapping):
        return _failed(f"Cloud Run job {JOB_NAME} response malformed")
    problems = _job_problems(env, job)
    if problems:
        return _failed(f"Cloud Run job {JOB_NAME} misconfigured: {', '.join(problems)}")
    return _passed(f"Cloud Run job {JOB_NAME} configured with {JOB_IDENTITY}, no static CONFIRM_COST, and required mounts")


def _service_account_exists(env: Environment, email: str) -> bool:
    accounts = env.gcloud(["iam", "service-accounts", "list", "--project", env.project]) or []
    return any(isinstance(account, Mapping) and account.get("email") == email for account in accounts)


def _has_unconditional_binding(policy: Mapping[str, Any], role: str, member: str) -> bool:
    for binding in policy.get("bindings") or []:
        if not isinstance(binding, Mapping):
            continue
        if binding.get("role") == role and not binding.get("condition") and member in (binding.get("members") or []):
            return True
    return False


def _has_nonempty_role_members(policy: Mapping[str, Any], role: str) -> bool:
    for binding in policy.get("bindings") or []:
        if isinstance(binding, Mapping) and binding.get("role") == role and (binding.get("members") or []):
            return True
    return False


def _has_forbidden_project_role(policy: Mapping[str, Any], member: str) -> bool:
    for binding in policy.get("bindings") or []:
        if not isinstance(binding, Mapping) or member not in (binding.get("members") or []):
            continue
        role = str(binding.get("role") or "")
        normalized = role.lower()
        if any(marker in normalized for marker in MUTATING_ROLE_MARKERS):
            return True
        if role.startswith(FORBIDDEN_PROJECT_ROLE_PREFIXES):
            return True
    return False


def _iam_problems(
    project_policy: Mapping[str, Any],
    job_policy: Mapping[str, Any],
    sa_member: str,
) -> list[str]:
    problems: list[str] = []
    if not _has_unconditional_binding(project_policy, "roles/aiplatform.user", sa_member):
        problems.append(f"{RELEASE_EVAL_IDENTITY} lacks unconditional roles/aiplatform.user")
    if _has_forbidden_project_role(project_policy, sa_member):
        problems.append(f"{RELEASE_EVAL_IDENTITY} holds forbidden mutating or data-plane role")
    if not _has_unconditional_binding(job_policy, "roles/run.jobsExecutorWithOverrides", sa_member):
        problems.append(f"{RELEASE_EVAL_IDENTITY} lacks roles/run.jobsExecutorWithOverrides on {JOB_NAME}")
    if _has_nonempty_role_members(job_policy, "roles/run.invoker"):
        problems.append(f"{JOB_NAME} must have zero members on roles/run.invoker")
    return problems


def check_iam(env: Environment) -> Outcome:
    sa_email = env.service_account_email(RELEASE_EVAL_IDENTITY)
    if not _service_account_exists(env, sa_email):
        return _pending(f"service account {RELEASE_EVAL_IDENTITY} does not exist yet")

    job_policy = env.gcloud([
        "run", "jobs", "get-iam-policy", JOB_NAME,
        "--region", env.region, "--project", env.project,
    ])
    if job_policy is None:
        return _pending(f"Cloud Run job {JOB_NAME} IAM policy is unavailable")

    project_policy = env.gcloud(["projects", "get-iam-policy", env.project])
    if project_policy is None:
        return _pending("project IAM policy is not available yet")

    if not isinstance(job_policy, Mapping) or not isinstance(project_policy, Mapping):
        return _failed("IAM policy response malformed")

    problems = _iam_problems(project_policy, job_policy, f"serviceAccount:{sa_email}")
    if problems:
        return _failed("; ".join(problems))
    return _passed(f"{RELEASE_EVAL_IDENTITY} holds least-privilege judge and override-executor IAM")


CHECKS = (
    Check(
        "release_eval.job",
        GROUP,
        "Release-eval Cloud Run job runs as forseti-jobs without static CONFIRM_COST and mounts /gcs + /cloudsql",
        Cost.FREE,
        check_job,
    ),
    Check(
        "release_eval.iam",
        GROUP,
        "forseti-release-eval holds least-privilege aiplatform.user and override-only job execution",
        Cost.FREE,
        check_iam,
    ),
)
