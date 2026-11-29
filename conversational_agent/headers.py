"""Outbound HTTP header provider for auth, OpenTelemetry trace, and session propagation."""
from __future__ import annotations

import re
from typing import Any, Callable

from conversational_agent.config import ConversationalAgentConfig

MAX_SESSION_ID_LENGTH = 128
_DISALLOWED_SESSION_CHARS = re.compile(r"[^A-Za-z0-9._:-]+")

TokenFetcher = Callable[[str], str]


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

        return headers

    return _header_provider
