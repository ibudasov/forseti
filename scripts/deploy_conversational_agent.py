"""Deploy the Forseti conversational agent to Vertex AI Agent Engine."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

import vertexai
from vertexai import agent_engines

# Mirror conversational_agent.config defaults locally so importing this CLI module
# does not execute conversational_agent/__init__.py (which eagerly builds root_agent).
AuthMode = Literal["none", "gcp_id_token"]
DEFAULT_MODEL = "gemini-2.5-flash-lite"
VALID_AUTH_MODES: frozenset[str] = frozenset({"none", "gcp_id_token"})

_GCS_BUCKET_NAME_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]\Z", re.ASCII)
_SERVICE_ACCOUNT_RE = re.compile(
    r"\A[a-z0-9][a-z0-9._-]*@(?:[a-z0-9-]+\.)+gserviceaccount\.com\Z",
    re.ASCII,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCATION = "europe-west4"
DEFAULT_DISPLAY_NAME = "forseti-conversational-agent"
DEFAULT_DESCRIPTION = "API-grounded Forseti conversational assistant on Vertex AI Agent Engine."
DEFAULT_AUTH_MODE: AuthMode = "gcp_id_token"
DEFAULT_REQUIREMENTS_PATH = REPO_ROOT / "conversational_agent" / "requirements.txt"
DEFAULT_EXTRA_PACKAGE = "conversational_agent"
MAX_DISPLAY_NAME_LENGTH = 128


class DeployConfigError(ValueError):
    """Raised when required Agent Engine deployment configuration is missing or invalid."""


class DeploymentError(RuntimeError):
    """Raised when Agent Engine deployment cannot resolve or complete cleanly."""


@dataclass(frozen=True)
class DeployConfig:
    """Validated deployment configuration for Vertex AI Agent Engine."""

    project: str
    location: str
    staging_bucket: str
    forseti_api_base_url: str
    service_account: str
    display_name: str = DEFAULT_DISPLAY_NAME
    description: str = DEFAULT_DESCRIPTION
    model: str = DEFAULT_MODEL
    auth_mode: AuthMode = DEFAULT_AUTH_MODE
    requirements_path: Path = DEFAULT_REQUIREMENTS_PATH
    extra_package: str = DEFAULT_EXTRA_PACKAGE
    resource_name: str | None = None
    dry_run: bool = False


def _require_non_empty(value: str | None, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeployConfigError(f"Missing required deployment configuration: {field_name}")
    return value.strip()


def _normalize_staging_bucket(raw_bucket: str | None) -> str:
    cleaned = _require_non_empty(raw_bucket, "staging_bucket")
    if "://" in cleaned and not cleaned.startswith("gs://"):
        raise DeployConfigError(
            f"staging_bucket must be a gs:// URI or bucket name, got scheme in: {cleaned!r}"
        )
    without_scheme = cleaned[5:] if cleaned.startswith("gs://") else cleaned
    bucket_body = without_scheme.rstrip("/")
    if "/" in bucket_body:
        raise DeployConfigError(
            f"staging_bucket must not contain a subpath: {cleaned!r}"
        )
    max_len = 222 if "." in bucket_body else 63
    if not _GCS_BUCKET_NAME_RE.fullmatch(bucket_body) or len(bucket_body) > max_len:
        raise DeployConfigError(f"Invalid staging_bucket value: {cleaned!r}")
    return f"gs://{bucket_body}"


def _validate_base_url(raw_url: str | None) -> str:
    cleaned = _require_non_empty(raw_url, "forseti_api_base_url").rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DeployConfigError(
            f"forseti_api_base_url must be a valid http(s) URL, got: {cleaned!r}"
        )
    return cleaned


def _validate_service_account(raw_sa: str | None) -> str:
    cleaned = _require_non_empty(raw_sa, "service_account")
    if not _SERVICE_ACCOUNT_RE.fullmatch(cleaned):
        raise DeployConfigError(f"Invalid service_account email: {cleaned!r}")
    return cleaned


def _validate_paths(requirements_path: Path, extra_package: str) -> tuple[Path, str]:
    resolved_req = (
        requirements_path if requirements_path.is_absolute() else (REPO_ROOT / requirements_path)
    )
    if not resolved_req.is_file():
        raise DeployConfigError(f"Requirements file does not exist: {resolved_req}")

    cleaned_pkg = extra_package.strip().rstrip("/")
    if not cleaned_pkg:
        raise DeployConfigError("extra_package must not be empty.")
    pkg_path = Path(cleaned_pkg)
    resolved_pkg = pkg_path if pkg_path.is_absolute() else (REPO_ROOT / pkg_path)
    if not resolved_pkg.is_dir():
        raise DeployConfigError(f"Extra package directory does not exist: {resolved_pkg}")
    return resolved_req, cleaned_pkg


def _validate_cloud_security(forseti_api_base_url: str, auth_mode: str, dry_run: bool) -> None:
    if dry_run:
        return
    normalized_url = forseti_api_base_url.strip()
    normalized_auth_mode = auth_mode.strip().lower()
    if urlparse(normalized_url).scheme.lower() != "https":
        raise DeployConfigError(
            f"forseti_api_base_url must use https for cloud deployment, got: {normalized_url!r}"
        )
    if normalized_auth_mode == "none":
        raise DeployConfigError(
            "auth_mode='none' is only allowed with --dry-run; cloud deployment requires 'gcp_id_token'."
        )


def validate_deploy_config(config: DeployConfig) -> DeployConfig:
    """Validate and normalize all Agent Engine deployment settings."""
    project = _require_non_empty(config.project, "project")
    location = _require_non_empty(config.location, "location")
    staging_bucket = _normalize_staging_bucket(config.staging_bucket)
    forseti_api_base_url = _validate_base_url(config.forseti_api_base_url)
    service_account = _validate_service_account(config.service_account)

    display_name = _require_non_empty(config.display_name, "display_name")
    if len(display_name) > MAX_DISPLAY_NAME_LENGTH:
        raise DeployConfigError(
            f"display_name exceeds {MAX_DISPLAY_NAME_LENGTH} characters."
        )

    description = _require_non_empty(config.description, "description")
    model = _require_non_empty(config.model, "model")

    auth_mode = _require_non_empty(config.auth_mode, "auth_mode").lower()
    if auth_mode not in VALID_AUTH_MODES:
        valid = ", ".join(sorted(VALID_AUTH_MODES))
        raise DeployConfigError(f"auth_mode must be one of ({valid}), got: {auth_mode!r}")

    dry_run = bool(config.dry_run)
    _validate_cloud_security(forseti_api_base_url, auth_mode, dry_run)

    requirements_path, extra_package = _validate_paths(
        config.requirements_path, config.extra_package
    )
    resource_name = config.resource_name.strip() if isinstance(config.resource_name, str) else None
    if resource_name == "":
        resource_name = None

    return DeployConfig(
        project=project,
        location=location,
        staging_bucket=staging_bucket,
        forseti_api_base_url=forseti_api_base_url,
        service_account=service_account,
        display_name=display_name,
        description=description,
        model=model,
        auth_mode=cast(AuthMode, auth_mode),
        requirements_path=requirements_path,
        extra_package=extra_package,
        resource_name=resource_name,
        dry_run=dry_run,
    )


def _pick_value(cli_value: str | None, env_source: Mapping[str, str], *keys: str, default: str = "") -> str:
    if cli_value is not None:
        return cli_value
    for key in keys:
        candidate = env_source.get(key)
        if candidate is not None and candidate.strip():
            return candidate
    return default


def load_deploy_config(
    args: argparse.Namespace | None = None,
    env: Mapping[str, str] | None = None,
) -> DeployConfig:
    """Build and validate DeployConfig from CLI arguments and environment variables."""
    source = os.environ if env is None else env
    req_arg = getattr(args, "requirements_path", None) if args is not None else None
    raw_resource = getattr(args, "resource_name", None) if args is not None else None
    if raw_resource is None:
        raw_resource = source.get("AGENT_ENGINE_RESOURCE_NAME")

    config = DeployConfig(
        project=_pick_value(getattr(args, "project", None), source, "GCP_PROJECT_ID", "GOOGLE_CLOUD_PROJECT"),
        location=_pick_value(
            getattr(args, "location", None),
            source,
            "GCP_REGION",
            "GOOGLE_CLOUD_LOCATION",
            default=DEFAULT_LOCATION,
        ),
        staging_bucket=_pick_value(
            getattr(args, "staging_bucket", None), source, "AGENT_ENGINE_STAGING_BUCKET"
        ),
        forseti_api_base_url=_pick_value(
            getattr(args, "forseti_api_base_url", None), source, "FORSETI_API_BASE_URL"
        ),
        service_account=_pick_value(
            getattr(args, "service_account", None), source, "CONVERSATIONAL_AGENT_SA"
        ),
        display_name=_pick_value(
            getattr(args, "display_name", None),
            source,
            "AGENT_ENGINE_DISPLAY_NAME",
            default=DEFAULT_DISPLAY_NAME,
        ),
        description=_pick_value(
            getattr(args, "description", None),
            source,
            "AGENT_ENGINE_DESCRIPTION",
            default=DEFAULT_DESCRIPTION,
        ),
        model=_pick_value(
            getattr(args, "model", None),
            source,
            "CONVERSATIONAL_AGENT_MODEL",
            default=DEFAULT_MODEL,
        ),
        auth_mode=cast(
            AuthMode,
            _pick_value(
                getattr(args, "auth_mode", None),
                source,
                "FORSETI_API_AUTH_MODE",
                default=DEFAULT_AUTH_MODE,
            ),
        ),
        requirements_path=Path(req_arg) if req_arg else DEFAULT_REQUIREMENTS_PATH,
        extra_package=_pick_value(
            getattr(args, "extra_package", None), source, default=DEFAULT_EXTRA_PACKAGE
        ),
        resource_name=raw_resource,
        dry_run=bool(getattr(args, "dry_run", False)) if args is not None else False,
    )
    return validate_deploy_config(config)


def build_runtime_env_vars(config: DeployConfig) -> dict[str, str]:
    """Return runtime environment variables injected into the deployed Agent Engine."""
    return {
        "FORSETI_API_BASE_URL": config.forseti_api_base_url,
        "FORSETI_API_AUTH_MODE": config.auth_mode,
        "CONVERSATIONAL_AGENT_MODEL": config.model,
        "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
        "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
    }


@contextlib.contextmanager
def _temporary_agent_import_env(config: DeployConfig) -> Iterator[None]:
    """Ensure first-time import of conversational_agent does not fail on caller env."""
    if "conversational_agent" in sys.modules:
        yield
        return
    overrides = {
        "CONVERSATIONAL_AGENT_MODEL": config.model,
        "FORSETI_API_BASE_URL": config.forseti_api_base_url,
        "FORSETI_API_AUTH_MODE": config.auth_mode,
    }
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def build_adk_app(config: DeployConfig) -> Any:
    """Construct an explicit-config LlmAgent wrapped in Agent Engine AdkApp."""
    with _temporary_agent_import_env(config):
        from conversational_agent.agent import build_root_agent
        from conversational_agent.config import ConversationalAgentConfig

    agent_config = ConversationalAgentConfig(
        model_name=config.model,
        forseti_api_base_url=config.forseti_api_base_url,
        auth_mode=config.auth_mode,
    )
    local_agent = build_root_agent(agent_config)
    return agent_engines.AdkApp(agent=local_agent)


def _find_existing_resource_name(display_name: str) -> str | None:
    escaped = display_name.replace("\\", "\\\\").replace('"', '\\"')
    candidates = list(agent_engines.list(filter=f'display_name="{escaped}"'))
    matches = [
        item for item in candidates if getattr(item, "display_name", None) == display_name
    ]
    if not matches:
        return None
    if len(matches) > 1:
        names = [
            str(getattr(item, "resource_name", None) or getattr(item, "name", "<unknown>"))
            for item in matches
        ]
        raise DeploymentError(
            f"Multiple Agent Engine resources match display_name {display_name!r} "
            f"({', '.join(names)}); pass --resource-name to disambiguate."
        )
    resolved = getattr(matches[0], "resource_name", None) or getattr(matches[0], "name", None)
    if not isinstance(resolved, str) or not resolved:
        raise DeploymentError(
            f"Matched Agent Engine resource for {display_name!r} has no resource_name."
        )
    return resolved


def deploy_conversational_agent(config: DeployConfig) -> dict[str, Any]:
    """Create or update the Forseti conversational agent on Vertex AI Agent Engine."""
    resolved = validate_deploy_config(config)
    env_vars = build_runtime_env_vars(resolved)

    base_summary: dict[str, Any] = {
        "display_name": resolved.display_name,
        "project": resolved.project,
        "location": resolved.location,
        "staging_bucket": resolved.staging_bucket,
        "service_account": resolved.service_account,
        "forseti_api_base_url": resolved.forseti_api_base_url,
        "auth_mode": resolved.auth_mode,
        "model": resolved.model,
    }

    if resolved.dry_run:
        return {
            "action": "dry_run",
            "resource_name": resolved.resource_name,
            **base_summary,
            "requirements_path": str(resolved.requirements_path),
            "extra_packages": [resolved.extra_package],
            "env_vars": env_vars,
        }

    adk_app = build_adk_app(resolved)
    vertexai.init(
        project=resolved.project,
        location=resolved.location,
        staging_bucket=resolved.staging_bucket,
    )

    target_resource = resolved.resource_name or _find_existing_resource_name(resolved.display_name)
    with contextlib.chdir(REPO_ROOT):
        if target_resource:
            action = "updated"
            remote = agent_engines.update(
                target_resource,
                agent_engine=adk_app,
                requirements=str(resolved.requirements_path),
                extra_packages=[resolved.extra_package],
                display_name=resolved.display_name,
                description=resolved.description,
                env_vars=env_vars,
                service_account=resolved.service_account,
            )
        else:
            action = "created"
            remote = agent_engines.create(
                adk_app,
                requirements=str(resolved.requirements_path),
                extra_packages=[resolved.extra_package],
                display_name=resolved.display_name,
                description=resolved.description,
                env_vars=env_vars,
                service_account=resolved.service_account,
            )

    deployed_name = (
        getattr(remote, "resource_name", None)
        or getattr(remote, "name", None)
        or target_resource
    )
    return {
        "action": action,
        "resource_name": deployed_name,
        **base_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Agent Engine deployment."""
    parser = argparse.ArgumentParser(
        description="Deploy the Forseti conversational agent to Vertex AI Agent Engine."
    )
    parser.add_argument("--project", default=None, help="GCP project ID.")
    parser.add_argument(
        "--location",
        default=None,
        help=f"Vertex AI Agent Engine region (default: {DEFAULT_LOCATION}).",
    )
    parser.add_argument(
        "--staging-bucket",
        default=None,
        help="GCS staging bucket name or gs:// URI.",
    )
    parser.add_argument(
        "--forseti-api-base-url",
        default=None,
        help="Target Forseti Cloud Run API base URL.",
    )
    parser.add_argument(
        "--service-account",
        default=None,
        help="Runtime service account email for the Agent Engine.",
    )
    parser.add_argument(
        "--display-name",
        default=None,
        help=f"Agent Engine display name (default: {DEFAULT_DISPLAY_NAME}).",
    )
    parser.add_argument("--description", default=None, help="Agent Engine description.")
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--auth-mode",
        default=None,
        choices=sorted(VALID_AUTH_MODES),
        help=f"Forseti API auth mode (default: {DEFAULT_AUTH_MODE}).",
    )
    parser.add_argument(
        "--requirements-path",
        default=None,
        help="Path to conversational_agent requirements.txt.",
    )
    parser.add_argument(
        "--extra-package",
        default=None,
        help=f"Package directory to bundle (default: {DEFAULT_EXTRA_PACKAGE}).",
    )
    parser.add_argument(
        "--resource-name",
        default=None,
        help="Explicit existing Agent Engine resource name to update.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and build local AdkApp without calling Vertex AI.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit deployment metadata as JSON.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        dest="output_file",
        help="Write deployment metadata JSON directly to this file path.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """CLI entrypoint for deploying the Forseti conversational agent."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        config = load_deploy_config(args, env=env)
        if args.json_output:
            with contextlib.redirect_stdout(sys.stderr):
                result = deploy_conversational_agent(config)
        else:
            result = deploy_conversational_agent(config)
    except (DeployConfigError, DeploymentError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: deployment failed ({type(exc).__name__})", file=sys.stderr)
        return 1

    payload = json.dumps(result, sort_keys=True)
    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(f"{payload}\n", encoding="utf-8")

    if args.json_output and not args.output_file:
        print(payload)
    elif not args.output_file:
        print(
            f"Agent Engine {result['action']}: {result.get('resource_name') or result['display_name']} "
            f"({result['location']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
