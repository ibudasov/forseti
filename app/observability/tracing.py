from __future__ import annotations

import os
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

SESSION_ID_HEADER = "X-Forseti-Session-Id"
SESSION_ID_SPAN_ATTRIBUTE = "forseti.session_id"
MAX_SESSION_ID_LENGTH = 128

_ALLOWED_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9._:-]{1,128}\Z", re.ASCII)
_JWT_LIKE_RE = re.compile(r"\AeyJ[A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]*){1,}\Z", re.IGNORECASE)
_SECRET_LIKE_RE = re.compile(
    r"\A(?:"
    r"(?:bearer|basic|token|secret|password|passwd|apikey|api[_-]?key|auth(?:orization)?|"
    r"id[_-]?token|access[_-]?token|refresh[_-]?token)[:._-]"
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

_session_id_var: ContextVar[str | None] = ContextVar("forseti_session_id", default=None)

_Scope = MutableMapping[str, Any]
_Message = MutableMapping[str, Any]
_Receive = Callable[[], Awaitable[_Message]]
_Send = Callable[[_Message], Awaitable[None]]
_ASGIApp = Callable[[_Scope, _Receive, _Send], Awaitable[None]]

_configured = False
_provider: Any = None
_instrumented_apps: set[int] = set()


def _is_token_or_secret_like(value: str) -> bool:
    return bool(_JWT_LIKE_RE.fullmatch(value) or _SECRET_LIKE_RE.match(value))


def validate_session_id(raw: object) -> str | None:
    """Validate an incoming opaque session ID; return None when absent or unsafe."""
    if not isinstance(raw, str):
        return None
    if len(raw) > MAX_SESSION_ID_LENGTH or any(ch in raw for ch in ("\r", "\n", "\x00")):
        return None
    if not _ALLOWED_SESSION_ID_RE.fullmatch(raw) or not any(ch.isalnum() for ch in raw):
        return None
    if _is_token_or_secret_like(raw):
        return None
    return raw


def extract_session_id_from_headers(headers: Iterable[tuple[bytes, bytes]]) -> str | None:
    """Extract and validate a single X-Forseti-Session-Id header from raw ASGI headers."""
    matches: list[str] = []
    for name, value in headers:
        if name.lower() == b"x-forseti-session-id":
            matches.append(value.decode("latin-1"))
    if len(matches) != 1:
        return None
    return validate_session_id(matches[0])


def get_session_id() -> str | None:
    """Return the active sanitized session ID from contextvars, if present."""
    return _session_id_var.get()


def set_session_id(session_id: str | None) -> Token[str | None]:
    """Bind a sanitized session ID (or None) into contextvars and return its reset token."""
    validated = validate_session_id(session_id) if session_id is not None else None
    return _session_id_var.set(validated)


def reset_session_id(token: Token[str | None]) -> None:
    """Restore the session ID contextvar to its previous state."""
    _session_id_var.reset(token)


def set_session_span_attribute(session_id: str | None, *, span: Any = None) -> None:
    """Attach a validated session_id as forseti.session_id on a recording OTel span."""
    validated = validate_session_id(session_id)
    if validated is None:
        return
    try:
        from opentelemetry import trace
    except ImportError:
        return

    target = trace.get_current_span() if span is None else span
    if target is None or not target.is_recording():
        return
    target.set_attribute(SESSION_ID_SPAN_ATTRIBUTE, validated)


class SessionContextMiddleware:
    """Pure ASGI middleware propagating sanitized X-Forseti-Session-Id into contextvars and spans."""

    def __init__(self, app: _ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: _Scope, receive: _Receive, send: _Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        session_id = extract_session_id_from_headers(scope.get("headers", ()))
        token = set_session_id(session_id)
        try:
            if session_id is not None:
                set_session_span_attribute(session_id)
            await self.app(scope, receive, send)
        finally:
            reset_session_id(token)


def configure_tracing(app: FastAPI | None = None) -> bool:
    """Install Cloud Trace instrumentation only when explicitly enabled."""
    global _configured, _provider

    if os.getenv("OTEL_TRACES_EXPORTER", "").lower() != "gcp":
        return False

    if not _configured:
        from opentelemetry import propagate, trace
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        from opentelemetry.propagators.cloud_trace_propagator import CloudTraceFormatPropagator
        from opentelemetry.propagators.composite import CompositePropagator
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
        from opentelemetry.instrumentation.requests import RequestsInstrumentor
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        provider = TracerProvider(
            resource=Resource.create(
                {"service.name": os.getenv("OTEL_SERVICE_NAME", "forseti-api")}
            )
        )
        provider.add_span_processor(
            BatchSpanProcessor(
                CloudTraceSpanExporter(project_id=os.getenv("GOOGLE_CLOUD_PROJECT"))
            )
        )
        _provider = provider
        trace.set_tracer_provider(provider)
        propagate.set_global_textmap(
            CompositePropagator(
                [
                    CloudTraceFormatPropagator(),
                    TraceContextTextMapPropagator(),
                ]
            )
        )
        RequestsInstrumentor().instrument()
        SQLAlchemyInstrumentor().instrument()
        _configured = True

    if app is not None and id(app) not in _instrumented_apps:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app)
        _instrumented_apps.add(id(app))
    return True


def shutdown_tracing() -> None:
    if _provider is not None:
        _provider.shutdown()


@contextmanager
def analysis_span() -> Iterator[Any]:
    if not _configured:
        yield None
        return
    from opentelemetry import trace

    with trace.get_tracer("forseti").start_as_current_span("forseti.analysis") as span:
        set_session_span_attribute(get_session_id(), span=span)
        yield span


def set_analysis_span_attributes(
    *,
    response: Any,
    pipeline: str,
    fundamental_mode: str,
    technical_mode: str,
    critic_mode: str,
) -> None:
    """Attach the final analysis outcome to the active request span."""
    try:
        from opentelemetry import trace
    except ImportError:
        return

    span = trace.get_current_span()
    if not span.is_recording():
        return

    run_id = response.trace.run_id if response.trace is not None else response.trace_id
    span.set_attribute("forseti.run_id", run_id or "")
    span.set_attribute("ticker", response.ticker)
    span.set_attribute("forseti.pipeline", pipeline)
    span.set_attribute("forseti.agent_mode.fundamental", fundamental_mode)
    span.set_attribute("forseti.agent_mode.technical", technical_mode)
    span.set_attribute("forseti.agent_mode.critic", critic_mode)
    span.set_attribute("forseti.final_decision", response.decision)
    degraded_reasons = list(response.warnings)
    if response.trace is not None:
        degraded_reasons.extend(
            f"{step.agent_name}:{step.output.get('reason', step.status)}"
            for step in response.trace.steps
            if step.status == "degraded" and step.output is not None
        )
    degraded_reasons = list(dict.fromkeys(degraded_reasons))
    span.set_attribute("forseti.degraded", bool(degraded_reasons))
    if degraded_reasons:
        span.set_attribute("forseti.degraded_reasons", degraded_reasons)
    set_session_span_attribute(get_session_id(), span=span)


def current_trace_id() -> str | None:
    try:
        from opentelemetry import trace
    except ImportError:
        return None

    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return None
    return f"{span_context.trace_id:032x}"
