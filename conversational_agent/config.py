"""Runtime configuration and OpenAPI snapshot loader for the Forseti conversational agent."""
from __future__ import annotations

import copy
import ipaddress
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, cast
from urllib.parse import urlparse

AuthMode = Literal["none", "gcp_id_token"]

DEFAULT_MODEL = "gemini-2.5-flash-lite"
DEFAULT_API_BASE_URL = "http://app:8000"
DEFAULT_AUTH_MODE: AuthMode = "none"
DEFAULT_OPENAPI_SPEC_PATH = Path(__file__).resolve().parent / "openapi.json"
VALID_AUTH_MODES: frozenset[str] = frozenset({"none", "gcp_id_token"})
_LOCAL_HOSTNAMES: frozenset[str] = frozenset({"localhost", "localhost.localdomain"})


@dataclass(frozen=True)
class ConversationalAgentConfig:
    """Typed runtime settings for the standalone ADK conversational agent."""

    model_name: str = DEFAULT_MODEL
    forseti_api_base_url: str = DEFAULT_API_BASE_URL
    auth_mode: AuthMode = DEFAULT_AUTH_MODE
    openapi_spec_path: Path = DEFAULT_OPENAPI_SPEC_PATH

    @property
    def allow_private_network_access(self) -> bool:
        """Allow private/loopback targets for local Compose/test servers, disallow for public HTTPS."""
        return should_allow_private_network_access(self.forseti_api_base_url, self.auth_mode)


def should_allow_private_network_access(base_url: str, auth_mode: str) -> bool:
    """Return True when OpenAPIToolset must reach local, private, or single-label hosts."""
    if auth_mode == "none":
        return True
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in _LOCAL_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        return True
    if "." not in host:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(addr.is_private or addr.is_loopback or addr.is_link_local)


def load_config(env: Mapping[str, str] | None = None) -> ConversationalAgentConfig:
    """Load configuration from an environment mapping without network or file side effects."""
    source = os.environ if env is None else env

    raw_model = source.get("CONVERSATIONAL_AGENT_MODEL", DEFAULT_MODEL).strip()
    if not raw_model:
        raise ValueError("CONVERSATIONAL_AGENT_MODEL must not be empty.")

    raw_base_url = source.get("FORSETI_API_BASE_URL", DEFAULT_API_BASE_URL).strip().rstrip("/")
    if not raw_base_url:
        raise ValueError("FORSETI_API_BASE_URL must not be empty.")
    parsed_url = urlparse(raw_base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"FORSETI_API_BASE_URL must be an http(s) URL, got: {raw_base_url!r}")

    raw_auth_mode = source.get("FORSETI_API_AUTH_MODE", DEFAULT_AUTH_MODE).strip().lower()
    if raw_auth_mode not in VALID_AUTH_MODES:
        valid = ", ".join(sorted(VALID_AUTH_MODES))
        raise ValueError(f"FORSETI_API_AUTH_MODE must be one of ({valid}), got: {raw_auth_mode!r}")

    return ConversationalAgentConfig(
        model_name=raw_model,
        forseti_api_base_url=raw_base_url,
        auth_mode=cast(AuthMode, raw_auth_mode),
        openapi_spec_path=DEFAULT_OPENAPI_SPEC_PATH,
    )


def _unwrap_nullable_anyof(out: dict[str, Any]) -> dict[str, Any]:
    any_of = out.get("anyOf")
    if not isinstance(any_of, list) or len(any_of) != 2:
        return out
    non_null = [item for item in any_of if not (isinstance(item, dict) and item.get("type") == "null")]
    nulls = [item for item in any_of if isinstance(item, dict) and item.get("type") == "null"]
    if len(non_null) != 1 or len(nulls) != 1:
        return out
    branch = non_null[0]
    if not isinstance(branch, dict) or "type" not in branch or "$ref" in branch:
        return out
    merged = dict(branch)
    for key, val in out.items():
        if key != "anyOf" and key not in merged:
            merged[key] = val
    merged["nullable"] = True
    return merged


def _normalize_schema_for_gemini(node: Any) -> Any:
    """Normalize OpenAPI 3.1 nullable/exclusive bounds in memory for Gemini tool calling."""
    if isinstance(node, list):
        return [_normalize_schema_for_gemini(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _normalize_schema_for_gemini(val) for key, val in node.items()}
    out = _unwrap_nullable_anyof(out)
    if "exclusiveMinimum" in out:
        val = out.pop("exclusiveMinimum")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and "minimum" not in out:
            out["minimum"] = val
    if "exclusiveMaximum" in out:
        val = out.pop("exclusiveMaximum")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and "maximum" not in out:
            out["maximum"] = val
    return out


def load_openapi_spec(base_url: str, spec_path: Path | None = None) -> dict[str, Any]:
    """Load the OpenAPI snapshot and inject servers=[{url: base_url}] in memory only."""
    normalized_base_url = base_url.strip().rstrip("/")
    if not normalized_base_url:
        raise ValueError("base_url must not be empty.")
    target_path = spec_path or DEFAULT_OPENAPI_SPEC_PATH
    with target_path.open("r", encoding="utf-8") as handle:
        raw_spec = json.load(handle)
    if not isinstance(raw_spec, dict):
        raise ValueError(f"OpenAPI spec at {target_path} must be a JSON object.")
    spec_copy: dict[str, Any] = _normalize_schema_for_gemini(copy.deepcopy(raw_spec))
    spec_copy["servers"] = [{"url": normalized_base_url}]
    return spec_copy
