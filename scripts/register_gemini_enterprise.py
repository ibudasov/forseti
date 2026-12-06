"""Register or update the Forseti conversational agent in Gemini Enterprise."""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_LOCATIONS: frozenset[str] = frozenset({"global", "us", "eu"})
DEFAULT_LOCATION = "eu"
DEFAULT_AGENT_ID = "forseti-conversational-agent"
DEFAULT_AGENT_LOCATION = "europe-west4"
DEFAULT_DISPLAY_NAME = "Forseti Equity Research"
DEFAULT_DESCRIPTION = "API-grounded Forseti equity swing-trade research assistant."
DEFAULT_TOOL_DESCRIPTION = (
    "Forseti equity research tools: analyze_ticker, get_ticker, "
    "get_ticker_evidence, get_run, run_screening, list_universe."
)
DEFAULT_REASONING_ENGINE_DISPLAY_NAME = "forseti-conversational-agent"
MAX_DISPLAY_NAME_LENGTH = 128
REQUEST_TIMEOUT_SECONDS = 60

ALLOWED_ENGINE_ACCESS_ROLES: frozenset[str] = frozenset(
    {
        "roles/discoveryengine.agentspaceUser",
        "roles/discoveryengine.user",
        "roles/discoveryengine.viewer",
    }
)
FORBIDDEN_PUBLIC_PRINCIPALS: frozenset[str] = frozenset({"allusers", "allauthenticatedusers"})

_RESOURCE_ID_RE = re.compile(r"\A[a-z][a-z0-9-]{2,61}[a-z0-9]\Z", re.ASCII)
_REGION_RE = re.compile(r"\A[a-z0-9-]+\Z", re.ASCII)
_REASONING_ENGINE_NAME_RE = re.compile(
    r"\Aprojects/[a-z0-9-]+/locations/[a-z0-9-]+/reasoningEngines/[A-Za-z0-9._-]+\Z",
    re.ASCII,
)
_PRINCIPAL_RE = re.compile(r"\A(?:user|group):[^@\s]+@[^@\s]+\.[^@\s]+\Z", re.ASCII)

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_YA29_RE = re.compile(r"ya29\.[A-Za-z0-9._-]+")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_TOKEN_PARAM_RE = re.compile(r"((?:access_)?token=)[^&\s]+", re.IGNORECASE)

TokenFetcher = Callable[[], str]
HttpRequester = Callable[[str, str, dict[str, str], dict[str, Any] | None], Any]


class RegistrationConfigError(ValueError):
    """Raised when required Gemini Enterprise registration config is missing or invalid."""


class RegistrationError(RuntimeError):
    """Raised when Gemini Enterprise registration or verification fails."""


@dataclasses.dataclass(frozen=True)
class RegistrationConfig:
    """Validated configuration for Gemini Enterprise assistant-agent registration."""

    project: str
    engine_id: str
    location: str = DEFAULT_LOCATION
    agent_id: str = DEFAULT_AGENT_ID
    display_name: str = DEFAULT_DISPLAY_NAME
    description: str = DEFAULT_DESCRIPTION
    tool_description: str = DEFAULT_TOOL_DESCRIPTION
    agent_resource_name: str | None = None
    agent_location: str = DEFAULT_AGENT_LOCATION
    allowed_principals: tuple[str, ...] = ()
    dry_run: bool = False


def redact_sensitive(text: str, *, token: str | None = None) -> str:
    """Scrub access tokens, JWTs, query tokens, and email addresses from text."""
    scrubbed = text
    if token:
        scrubbed = scrubbed.replace(token, "[redacted-token]")
    scrubbed = _BEARER_RE.sub("Bearer [redacted-token]", scrubbed)
    scrubbed = _YA29_RE.sub("[redacted-token]", scrubbed)
    scrubbed = _JWT_RE.sub("[redacted-token]", scrubbed)
    scrubbed = _TOKEN_PARAM_RE.sub(r"\1[redacted-token]", scrubbed)
    return _EMAIL_RE.sub("[redacted-email]", scrubbed)


def _require_non_empty(value: str | None, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RegistrationConfigError(f"Missing required registration configuration: {field_name}")
    return value.strip()


def _validate_resource_id(value: str | None, field_name: str) -> str:
    cleaned = _require_non_empty(value, field_name)
    if not _RESOURCE_ID_RE.fullmatch(cleaned):
        raise RegistrationConfigError(
            f"{field_name} must match ^[a-z][a-z0-9-]{{2,61}}[a-z0-9]$, got: {cleaned!r}"
        )
    return cleaned


def _validate_location(value: str | None) -> str:
    cleaned = _require_non_empty(value, "location").lower()
    if cleaned not in VALID_LOCATIONS:
        valid = ", ".join(sorted(VALID_LOCATIONS))
        raise RegistrationConfigError(f"location must be one of ({valid}), got: {cleaned!r}")
    return cleaned


def _validate_principal(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise RegistrationConfigError("allowed_principals entries must not be empty.")
    item = raw.strip()
    lowered = item.lower()
    if lowered in FORBIDDEN_PUBLIC_PRINCIPALS or lowered.startswith("domain:"):
        raise RegistrationConfigError(
            f"Forbidden public or domain principal in allowed_principals: {item.split(':', 1)[0]}"
        )
    if not _PRINCIPAL_RE.fullmatch(item):
        raise RegistrationConfigError(
            "Invalid principal in allowed_principals (expected user:<email> or group:<email>)."
        )
    return item


def parse_allowed_principals(raw: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated list of user:/group: principals."""
    if not isinstance(raw, str) or not raw.strip():
        raise RegistrationConfigError("allowed_principals must not be empty when provided.")
    items = [_validate_principal(part) for part in raw.split(",")]
    return tuple(dict.fromkeys(items))


def validate_registration_config(config: RegistrationConfig) -> RegistrationConfig:
    """Validate and normalize Gemini Enterprise registration settings."""
    project = _require_non_empty(config.project, "project")
    location = _validate_location(config.location)
    engine_id = _validate_resource_id(config.engine_id, "engine_id")
    agent_id = _validate_resource_id(config.agent_id, "agent_id")

    display_name = _require_non_empty(config.display_name, "display_name")
    if len(display_name) > MAX_DISPLAY_NAME_LENGTH:
        raise RegistrationConfigError(
            f"display_name exceeds {MAX_DISPLAY_NAME_LENGTH} characters."
        )

    description = _require_non_empty(config.description, "description")
    tool_description = _require_non_empty(config.tool_description, "tool_description")

    agent_location = _require_non_empty(config.agent_location, "agent_location")
    if not _REGION_RE.fullmatch(agent_location):
        raise RegistrationConfigError(f"Invalid agent_location: {agent_location!r}")

    agent_resource_name: str | None = None
    if isinstance(config.agent_resource_name, str) and config.agent_resource_name.strip():
        candidate = config.agent_resource_name.strip()
        if not _REASONING_ENGINE_NAME_RE.fullmatch(candidate):
            raise RegistrationConfigError(
                "agent_resource_name must match "
                "projects/<project>/locations/<region>/reasoningEngines/<id>."
            )
        agent_resource_name = candidate

    principals = tuple(
        dict.fromkeys(_validate_principal(item) for item in config.allowed_principals)
    )

    return RegistrationConfig(
        project=project,
        engine_id=engine_id,
        location=location,
        agent_id=agent_id,
        display_name=display_name,
        description=description,
        tool_description=tool_description,
        agent_resource_name=agent_resource_name,
        agent_location=agent_location,
        allowed_principals=principals,
        dry_run=bool(config.dry_run),
    )


def _pick_value(
    cli_value: str | None,
    env_source: Mapping[str, str],
    *keys: str,
    default: str = "",
) -> str:
    if cli_value is not None:
        return cli_value
    for key in keys:
        candidate = env_source.get(key)
        if candidate is not None and candidate.strip():
            return candidate
    return default


def load_registration_config(
    args: argparse.Namespace | None = None,
    env: Mapping[str, str] | None = None,
) -> RegistrationConfig:
    """Build and validate RegistrationConfig from CLI arguments and environment."""
    source = os.environ if env is None else env
    raw_resource = getattr(args, "agent_resource_name", None) if args is not None else None
    if raw_resource is None:
        raw_resource = source.get("AGENT_ENGINE_RESOURCE_NAME")

    cli_principals = getattr(args, "allowed_principals", None) if args is not None else None
    if cli_principals is not None:
        allowed_principals = parse_allowed_principals(cli_principals)
    elif "GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS" in source:
        allowed_principals = parse_allowed_principals(source["GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS"])
    else:
        allowed_principals = ()

    config = RegistrationConfig(
        project=_pick_value(
            getattr(args, "project", None), source, "GCP_PROJECT_ID", "GOOGLE_CLOUD_PROJECT"
        ),
        location=_pick_value(
            getattr(args, "location", None),
            source,
            "GEMINI_ENTERPRISE_LOCATION",
            default=DEFAULT_LOCATION,
        ),
        engine_id=_pick_value(
            getattr(args, "engine_id", None), source, "GEMINI_ENTERPRISE_ENGINE_ID"
        ),
        agent_id=_pick_value(
            getattr(args, "agent_id", None),
            source,
            "GEMINI_ENTERPRISE_AGENT_ID",
            default=DEFAULT_AGENT_ID,
        ),
        display_name=_pick_value(
            getattr(args, "display_name", None),
            source,
            "GEMINI_ENTERPRISE_AGENT_DISPLAY_NAME",
            default=DEFAULT_DISPLAY_NAME,
        ),
        description=_pick_value(
            getattr(args, "description", None),
            source,
            "GEMINI_ENTERPRISE_AGENT_DESCRIPTION",
            default=DEFAULT_DESCRIPTION,
        ),
        tool_description=_pick_value(
            getattr(args, "tool_description", None),
            source,
            "GEMINI_ENTERPRISE_TOOL_DESCRIPTION",
            default=DEFAULT_TOOL_DESCRIPTION,
        ),
        agent_resource_name=raw_resource,
        agent_location=_pick_value(
            getattr(args, "agent_location", None),
            source,
            "GCP_REGION",
            default=DEFAULT_AGENT_LOCATION,
        ),
        allowed_principals=allowed_principals,
        dry_run=bool(getattr(args, "dry_run", False)) if args is not None else False,
    )
    return validate_registration_config(config)


def discovery_engine_base_url(location: str) -> str:
    """Return the regional Discovery Engine v1alpha base URL."""
    prefix = "" if location == "global" else f"{location}-"
    return f"https://{prefix}discoveryengine.googleapis.com/v1alpha"


def default_token_fetcher() -> str:
    """Obtain an OAuth2 access token via gcloud without logging it."""
    try:
        completed = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RegistrationError("Failed to invoke gcloud for access token.") from exc

    if completed.returncode != 0:
        raise RegistrationError("gcloud auth print-access-token failed.")
    token = completed.stdout.strip()
    if not token:
        raise RegistrationError("gcloud returned an empty access token.")
    return token


def default_http_requester(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
) -> Any:
    """Execute an HTTPS JSON request via stdlib urllib with redacted error handling."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request_headers = {"Accept": "application/json", **headers}
    if body is not None:
        request_headers["Content-Type"] = "application/json"

    req = Request(url, data=data, headers=request_headers, method=method)
    auth_header = headers.get("Authorization", "")
    token = auth_header.removeprefix("Bearer ").strip() if auth_header else None
    safe_url = redact_sensitive(url.split("?", 1)[0], token=token)
    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as exc:
        if exc.code == 404 and method == "GET":
            return None
        raise RegistrationError(
            f"{method} {safe_url} failed with HTTP {exc.code}."
        ) from exc
    except (URLError, TimeoutError, OSError, UnicodeDecodeError, ValueError) as exc:
        detail = redact_sensitive(str(exc), token=token)
        raise RegistrationError(f"{method} {safe_url} failed: {detail}") from exc

    try:
        return json.loads(raw or "null")
    except json.JSONDecodeError as exc:
        raise RegistrationError(f"{method} {safe_url} returned invalid JSON.") from exc


def _paginated_get(
    base_url: str,
    list_key: str,
    headers: dict[str, str],
    requester: HttpRequester,
    token: str,
) -> list[dict[str, Any]] | None:
    items: list[dict[str, Any]] = []
    page_token: str | None = None
    seen_tokens: set[str] = set()
    while True:
        params = {"pageSize": "100"}
        if page_token:
            params["pageToken"] = page_token
        payload = _call_json("GET", f"{base_url}?{urlencode(params)}", headers, None, requester, token)
        if payload is None:
            if page_token is not None:
                raise RegistrationError("Paginated GET failed with missing subsequent page.")
            return None
        if not isinstance(payload, Mapping):
            raise RegistrationError("Unexpected non-object response from paginated GET.")
        raw_items = payload.get(list_key) or []
        if isinstance(raw_items, list):
            items.extend(dict(item) for item in raw_items if isinstance(item, Mapping))
        next_token = payload.get("nextPageToken")
        if not next_token:
            return items
        page_token = str(next_token)
        if page_token in seen_tokens:
            raise RegistrationError("Pagination cycle detected while listing GCP resources.")
        seen_tokens.add(page_token)


def _call_json(
    method: str,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any] | None,
    requester: HttpRequester,
    token: str,
) -> Any:
    try:
        return requester(method, url, headers, body)
    except RegistrationError:
        raise
    except Exception as exc:
        detail = redact_sensitive(str(exc), token=token)
        raise RegistrationError(f"{method} request failed: {detail}") from exc


def _resolve_reasoning_engine(
    config: RegistrationConfig,
    headers: dict[str, str],
    requester: HttpRequester,
    token: str,
) -> str:
    if config.agent_resource_name:
        return config.agent_resource_name

    url = (
        f"https://{config.agent_location}-aiplatform.googleapis.com/v1/"
        f"projects/{config.project}/locations/{config.agent_location}/reasoningEngines"
    )
    engines = _paginated_get(url, "reasoningEngines", headers, requester, token)
    if engines is None:
        raise RegistrationError(
            f"No ACTIVE Reasoning Engine named {DEFAULT_REASONING_ENGINE_DISPLAY_NAME!r} "
            f"found in {config.agent_location}."
        )
    matches = [
        item
        for item in engines
        if item.get("displayName") == DEFAULT_REASONING_ENGINE_DISPLAY_NAME
        and item.get("state") == "ACTIVE"
    ]
    if not matches:
        raise RegistrationError(
            f"No ACTIVE Reasoning Engine named {DEFAULT_REASONING_ENGINE_DISPLAY_NAME!r} "
            f"found in {config.agent_location}."
        )
    if len(matches) > 1:
        raise RegistrationError(
            f"Multiple ACTIVE Reasoning Engines named {DEFAULT_REASONING_ENGINE_DISPLAY_NAME!r} "
            f"found in {config.agent_location}; pass --agent-resource-name to disambiguate."
        )
    resolved = matches[0].get("name")
    if not isinstance(resolved, str) or not resolved.strip():
        raise RegistrationError("Matched Reasoning Engine has no resource name.")
    return resolved.strip()


def _extract_agent_reasoning_engine(agent: Mapping[str, Any]) -> str | None:
    adk_def = agent.get("adkAgentDefinition")
    if not isinstance(adk_def, Mapping):
        return None
    provisioned = adk_def.get("provisionedReasoningEngine")
    if not isinstance(provisioned, Mapping):
        return None
    value = provisioned.get("reasoningEngine")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _agent_matches(
    agent: Mapping[str, Any],
    *,
    agent_id: str,
    display_name: str,
    reasoning_engine: str,
) -> bool:
    name = str(agent.get("name") or "")
    if name.endswith(f"/agents/{agent_id}"):
        return True
    if agent.get("displayName") == display_name:
        return True
    return _extract_agent_reasoning_engine(agent) == reasoning_engine


def _find_matching_agent(
    agents: Sequence[Mapping[str, Any]],
    *,
    agent_id: str,
    display_name: str,
    reasoning_engine: str,
) -> Mapping[str, Any] | None:
    matches: list[Mapping[str, Any]] = []
    seen_keys: set[str] = set()
    for idx, agent in enumerate(agents):
        if not _agent_matches(
            agent,
            agent_id=agent_id,
            display_name=display_name,
            reasoning_engine=reasoning_engine,
        ):
            continue
        dedup_key = str(agent.get("name") or f"__idx_{idx}")
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            matches.append(agent)
    if len(matches) > 1:
        raise RegistrationError(
            f"Multiple distinct Gemini Enterprise agents match ({len(matches)}); "
            "clean up duplicate registrations before re-running."
        )
    return matches[0] if matches else None


def _build_agent_payload(
    config: RegistrationConfig,
    reasoning_engine: str,
) -> dict[str, Any]:
    return {
        "displayName": config.display_name,
        "description": config.description,
        "adkAgentDefinition": {
            "toolSettings": {"toolDescription": config.tool_description},
            "provisionedReasoningEngine": {"reasoningEngine": reasoning_engine},
        },
    }


def _collect_iam_principals(policy: Mapping[str, Any]) -> set[str]:
    authorized: set[str] = set()
    bindings = policy.get("bindings") or []
    if not isinstance(bindings, list):
        raise RegistrationError("Engine IAM policy bindings must be a list.")
    for binding in bindings:
        if not isinstance(binding, Mapping):
            continue
        role = str(binding.get("role") or "")
        members = binding.get("members") or []
        if not isinstance(members, list):
            continue
        for member in members:
            if not isinstance(member, str):
                continue
            lowered = member.strip().lower()
            if lowered in FORBIDDEN_PUBLIC_PRINCIPALS or lowered.startswith("domain:"):
                raise RegistrationError(
                    "Gemini Enterprise engine IAM policy contains forbidden public or domain principal."
                )
            if role in ALLOWED_ENGINE_ACCESS_ROLES and member.startswith(("user:", "group:")):
                authorized.add(member)
    return authorized


def _verify_engine_iam_policy(
    config: RegistrationConfig,
    discovery_base: str,
    engine_path: str,
    headers: dict[str, str],
    requester: HttpRequester,
    token: str,
) -> int:
    policy = _call_json(
        "POST",
        f"{discovery_base}/{engine_path}:getIamPolicy",
        headers,
        {},
        requester,
        token,
    )
    if not isinstance(policy, Mapping):
        raise RegistrationError("Failed to read Gemini Enterprise engine IAM policy.")
    authorized = _collect_iam_principals(policy)
    if not authorized:
        raise RegistrationError(
            "Gemini Enterprise engine IAM policy has no authorized user: or group: principal."
        )
    if config.allowed_principals:
        missing_count = sum(
            1 for principal in config.allowed_principals if principal not in authorized
        )
        if missing_count:
            raise RegistrationError(
                f"Gemini Enterprise engine IAM policy is missing {missing_count} "
                "required allowed principal(s); apply Terraform IAM bindings via infra.yml."
            )
    return len(authorized)


def register_gemini_enterprise(
    config: RegistrationConfig,
    *,
    token_fetcher: TokenFetcher = default_token_fetcher,
    http_requester: HttpRequester = default_http_requester,
) -> dict[str, Any]:
    """Idempotently register or update the Forseti ADK agent in Gemini Enterprise."""
    resolved = validate_registration_config(config)

    token = ""
    headers: dict[str, str] = {}
    if not resolved.dry_run or not resolved.agent_resource_name:
        raw_token = token_fetcher()
        if not isinstance(raw_token, str) or not raw_token.strip():
            raise RegistrationError("Obtained an empty access token.")
        token = raw_token.strip()
        headers = {"Authorization": f"Bearer {token}"}

    reasoning_engine = _resolve_reasoning_engine(resolved, headers, http_requester, token)

    if resolved.dry_run:
        return {
            "action": "dry_run",
            "project": resolved.project,
            "location": resolved.location,
            "engine_id": resolved.engine_id,
            "agent_id": resolved.agent_id,
            "agent_name": None,
            "display_name": resolved.display_name,
            "agent_location": resolved.agent_location,
            "agent_resource_name": reasoning_engine,
            "authorized_principal_count": 0,
            "allowed_principal_count": len(resolved.allowed_principals),
        }

    discovery_base = discovery_engine_base_url(resolved.location)
    engine_path = (
        f"projects/{resolved.project}/locations/{resolved.location}/"
        f"collections/default_collection/engines/{resolved.engine_id}"
    )
    assistant_path = f"{engine_path}/assistants/default_assistant"
    agents_path = f"{assistant_path}/agents"

    assistant = _call_json(
        "GET",
        f"{discovery_base}/{assistant_path}",
        headers,
        None,
        http_requester,
        token,
    )
    if not isinstance(assistant, Mapping):
        raise RegistrationError(
            f"Gemini Enterprise default_assistant not found for engine {resolved.engine_id!r} "
            f"in {resolved.location}; provision infrastructure via infra.yml first."
        )

    existing_agents = _paginated_get(
        f"{discovery_base}/{agents_path}",
        "agents",
        headers,
        http_requester,
        token,
    )
    match = _find_matching_agent(
        existing_agents or [],
        agent_id=resolved.agent_id,
        display_name=resolved.display_name,
        reasoning_engine=reasoning_engine,
    )
    payload = _build_agent_payload(resolved, reasoning_engine)

    if match is None:
        create_url = f"{discovery_base}/{agents_path}?agentId={quote(resolved.agent_id, safe='')}"
        response = _call_json("POST", create_url, headers, payload, http_requester, token)
        action = "created"
        fallback_name = f"{agents_path}/{resolved.agent_id}"
        agent_name = str(
            (response.get("name") if isinstance(response, Mapping) else None) or fallback_name
        )
    else:
        existing_name = str(match.get("name") or "").strip()
        if not existing_name:
            raise RegistrationError("Matched Gemini Enterprise agent has no resource name.")
        patch_url = (
            f"{discovery_base}/{existing_name}?"
            "updateMask=displayName,description,adkAgentDefinition"
        )
        response = _call_json("PATCH", patch_url, headers, payload, http_requester, token)
        action = "updated"
        agent_name = str(
            (response.get("name") if isinstance(response, Mapping) else None) or existing_name
        )

    authorized_count = _verify_engine_iam_policy(
        resolved, discovery_base, engine_path, headers, http_requester, token
    )

    return {
        "action": action,
        "project": resolved.project,
        "location": resolved.location,
        "engine_id": resolved.engine_id,
        "agent_id": resolved.agent_id,
        "agent_name": agent_name,
        "display_name": resolved.display_name,
        "agent_location": resolved.agent_location,
        "agent_resource_name": reasoning_engine,
        "authorized_principal_count": authorized_count,
        "allowed_principal_count": len(resolved.allowed_principals),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Gemini Enterprise registration."""
    parser = argparse.ArgumentParser(
        description="Register or update the Forseti conversational agent in Gemini Enterprise."
    )
    parser.add_argument("--project", default=None, help="GCP project ID.")
    parser.add_argument(
        "--location",
        default=None,
        help=f"Gemini Enterprise multi-region (default: {DEFAULT_LOCATION}).",
    )
    parser.add_argument("--engine-id", default=None, help="Gemini Enterprise engine ID.")
    parser.add_argument(
        "--agent-id",
        default=None,
        help=f"Deterministic Discovery Engine agent ID (default: {DEFAULT_AGENT_ID}).",
    )
    parser.add_argument(
        "--display-name",
        default=None,
        help=f"Agent display name in Gemini Enterprise (default: {DEFAULT_DISPLAY_NAME}).",
    )
    parser.add_argument("--description", default=None, help="Agent description.")
    parser.add_argument("--tool-description", default=None, help="ADK tool description.")
    parser.add_argument(
        "--agent-resource-name",
        default=None,
        help="Explicit Vertex AI Reasoning Engine resource name.",
    )
    parser.add_argument(
        "--agent-location",
        default=None,
        help=f"Vertex AI Agent Engine region (default: {DEFAULT_AGENT_LOCATION}).",
    )
    parser.add_argument(
        "--allowed-principals",
        default=None,
        help="Comma-separated authorized user:<email> / group:<email> principals.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without mutating Discovery Engine.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit registration metadata as JSON.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        dest="output_file",
        help="Write registration metadata JSON directly to this file path.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    token_fetcher: TokenFetcher = default_token_fetcher,
    http_requester: HttpRequester = default_http_requester,
) -> int:
    """CLI entrypoint for Gemini Enterprise agent registration."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        config = load_registration_config(args, env=env)
        if args.json_output:
            with contextlib.redirect_stdout(sys.stderr):
                result = register_gemini_enterprise(
                    config,
                    token_fetcher=token_fetcher,
                    http_requester=http_requester,
                )
        else:
            result = register_gemini_enterprise(
                config,
                token_fetcher=token_fetcher,
                http_requester=http_requester,
            )
    except (RegistrationConfigError, RegistrationError) as exc:
        print(f"Error: {redact_sensitive(str(exc))}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: registration failed ({type(exc).__name__})", file=sys.stderr)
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
            f"Gemini Enterprise agent {result['action']}: "
            f"{result.get('agent_name') or result['agent_id']} "
            f"({result['location']}/{result['engine_id']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
