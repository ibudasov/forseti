"""Outbound HTTP header provider for auth, OpenTelemetry trace, and session propagation."""
from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Callable

from conversational_agent.config import ConversationalAgentConfig

MAX_SESSION_ID_LENGTH = 128
MAX_CALLER_CHANNEL_LENGTH = 64
CALLER_CHANNEL_HEADER = "X-Forseti-Caller-Channel"
ACTOR_REF_HEADER = "X-Forseti-Actor-Ref"
AGENT_ENGINE_CALLER_CHANNEL = "adk_agent_engine"

_DISALLOWED_SESSION_CHARS = re.compile(r"[^A-Za-z0-9._:-]+")
_ALLOWED_CALLER_CHANNEL_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z", re.ASCII)
_JWT_LIKE_RE = re.compile(r"\AeyJ[A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]*){1,}\Z", re.IGNORECASE)
_SECRET_LIKE_RE = re.compile(
    r"\A(?:"
    r"(?:bearer|basic|token|secret|password|passwd|apikey|api[_-]?key|auth(?:orization)?|"
    r"id[_-]?token|access[_-]?token|refresh[_-]?token)(?:[\s:._-])"
    r"|(?:sk|pk|rk)[_-](?:live|test|proj|ant)[_-]"
    r"|sk-[A-Za-z0-9]{16,}"
    r"|AIza[0-9A-Za-z_-]{8,}"
    r"|ya29\.[0-9A-Za-z_.-]+"
    r"|gh[pousr]_[A-Za-z0-9_]+"
    r"|github_pat_[A-Za-z0-9_]+"
    r"|xox[bporas]-[A-Za-z0-9-]+"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r")",
    re.IGNORECASE,
)

TokenFetcher = Callable[[str], str]


def _is_token_or_secret_like(value: str) -> bool:
    return bool(_JWT_LIKE_RE.fullmatch(value) or _SECRET_LIKE_RE.match(value))


def sanitize_session_id(raw: object) -> str | None:
    """Normalize an opaque session identifier to [A-Za-z0-9._:-] bounded to 128 chars."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    cleaned = _DISALLOWED_SESSION_CHARS.sub("-", stripped).strip("-")
    if not cleaned:
        return None
    return cleaned[:MAX_SESSION_ID_LENGTH]


def sanitize_caller_channel(raw: object) -> str | None:
    """Validate a caller channel slug against the lowercase ASCII allowlist."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped or len(stripped) > MAX_CALLER_CHANNEL_LENGTH:
        return None
    if any(ch in stripped for ch in ("\r", "\n", "\x00")):
        return None
    if not _ALLOWED_CALLER_CHANNEL_RE.fullmatch(stripped):
        return None
    if _is_token_or_secret_like(stripped):
        return None
    return stripped


def extract_session_id(context: Any) -> str | None:
    """Extract and sanitize a session ID from an ADK ReadonlyContext or mock context."""
    if context is None:
        return None

    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    if session_id is None:
        invocation_ctx = getattr(context, "_invocation_context", None)
        inv_session = getattr(invocation_ctx, "session", None) if invocation_ctx is not None else None
        session_id = getattr(inv_session, "id", None) if inv_session is not None else None
    if session_id is None:
        state = getattr(context, "state", None)
        if state is not None and hasattr(state, "get"):
            session_id = state.get("session_id")
    return sanitize_session_id(session_id)


def extract_caller_channel(context: Any) -> str | None:
    """Resolve and validate the outbound caller channel from state or runtime environment."""
    if context is not None:
        state = getattr(context, "state", None)
        if state is not None and hasattr(state, "get"):
            raw_state_channel = state.get("caller_channel")
            if isinstance(raw_state_channel, str) and raw_state_channel.strip():
                return sanitize_caller_channel(raw_state_channel)

    env_channel = os.getenv("FORSETI_CALLER_CHANNEL")
    if env_channel is not None and env_channel.strip():
        return sanitize_caller_channel(env_channel)

    if os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY") == "true":
        return AGENT_ENGINE_CALLER_CHANNEL

    return None


def _extract_raw_actor_candidate(context: Any) -> str | None:
    if context is None:
        return None

    session = getattr(context, "session", None)
    candidates: list[object] = [getattr(session, "user_id", None) if session is not None else None]

    invocation_ctx = getattr(context, "_invocation_context", None)
    inv_session = getattr(invocation_ctx, "session", None) if invocation_ctx is not None else None
    candidates.append(getattr(inv_session, "user_id", None) if inv_session is not None else None)
    candidates.append(getattr(context, "user_id", None))

    state = getattr(context, "state", None)
    if state is not None and hasattr(state, "get"):
        candidates.append(state.get("actor_ref"))

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return None


def derive_opaque_actor_ref(context: Any) -> str | None:
    """Derive a deterministic pseudonymous actor_<24-hex> reference without leaking raw PII."""
    stripped = _extract_raw_actor_candidate(context)
    if stripped is None:
        return None
    if any(ch in stripped for ch in ("\r", "\n", "\x00")):
        return None
    if _is_token_or_secret_like(stripped):
        return None
    digest = hashlib.sha256(stripped.encode("utf-8")).hexdigest()[:24]
    return f"actor_{digest}"


def extract_trace_headers() -> dict[str, str]:
    """Build W3C traceparent/tracestate and X-Cloud-Trace-Context from the active OTel span."""
    try:
        from opentelemetry import trace
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    except ImportError:
        return {}

    span_context = trace.get_current_span().get_span_context()
    if span_context is None or not span_context.is_valid:
        return {}

    headers: dict[str, str] = {}
    TraceContextTextMapPropagator().inject(headers)
    sampled = 1 if span_context.trace_flags.sampled else 0
    headers["X-Cloud-Trace-Context"] = f"{span_context.trace_id:032x}/{span_context.span_id};o={sampled}"
    return headers


def fetch_gcp_id_token(audience: str) -> str:
    """Mint a Google Cloud ID token for the target Cloud Run audience without logging it."""
    from google.auth.transport.requests import Request
    from google.oauth2 import id_token

    token = id_token.fetch_id_token(Request(), audience)
    if not isinstance(token, str) or not token:
        raise RuntimeError("Failed to fetch a valid GCP ID token.")
    return token


def build_header_provider(
    config: ConversationalAgentConfig,
    *,
    token_fetcher: TokenFetcher | None = None,
) -> Callable[[Any], dict[str, str]]:
    """Build an ADK OpenAPIToolset header_provider callback."""
    resolved_fetcher = token_fetcher or fetch_gcp_id_token

    def _header_provider(readonly_context: Any) -> dict[str, str]:
        headers: dict[str, str] = {}
        if config.auth_mode == "gcp_id_token":
            token = resolved_fetcher(config.forseti_api_base_url)
            headers["Authorization"] = f"Bearer {token}"

        headers.update(extract_trace_headers())

        session_id = extract_session_id(readonly_context)
        if session_id is not None:
            headers["X-Forseti-Session-Id"] = session_id

        caller_channel = extract_caller_channel(readonly_context)
        if caller_channel is not None:
            headers[CALLER_CHANNEL_HEADER] = caller_channel

        actor_ref = derive_opaque_actor_ref(readonly_context)
        if actor_ref is not None:
            headers[ACTOR_REF_HEADER] = actor_ref

        return headers

    return _header_provider
