from __future__ import annotations

import logging
import os
import re
from collections.abc import Awaitable, Callable, Iterable, Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)

SESSION_ID_HEADER = "X-Forseti-Session-Id"
SESSION_ID_SPAN_ATTRIBUTE = "forseti.session_id"
MAX_SESSION_ID_LENGTH = 128

CALLER_CHANNEL_HEADER = "X-Forseti-Caller-Channel"
CALLER_CHANNEL_SPAN_ATTRIBUTE = "forseti.caller_channel"
MAX_CALLER_CHANNEL_LENGTH = 64

ACTOR_REF_HEADER = "X-Forseti-Actor-Ref"
ACTOR_REF_SPAN_ATTRIBUTE = "forseti.actor_ref"
MAX_ACTOR_REF_LENGTH = 128

_ALLOWED_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9._:-]{1,128}\Z", re.ASCII)
_ALLOWED_CALLER_CHANNEL_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z", re.ASCII)
_ALLOWED_ACTOR_REF_RE = _ALLOWED_SESSION_ID_RE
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
_caller_channel_var: ContextVar[str | None] = ContextVar("forseti_caller_channel", default=None)
_actor_ref_var: ContextVar[str | None] = ContextVar("forseti_actor_ref", default=None)

_Scope = MutableMapping[str, Any]
_Message = MutableMapping[str, Any]
_Receive = Callable[[], Awaitable[_Message]]
_Send = Callable[[_Message], Awaitable[None]]
_ASGIApp = Callable[[_Scope, _Receive, _Send], Awaitable[None]]

_configured = False
_provider: Any = None
_instrumented_apps: set[int] = set()
_sqlalchemy_engine_fallback = False
_instrumented_engines: set[int] = set()


def _is_token_or_secret_like(value: str) -> bool:
    return bool(_JWT_LIKE_RE.fullmatch(value) or _SECRET_LIKE_RE.match(value))


def _validate_identifier(
    raw: object,
    *,
    max_length: int,
    pattern: re.Pattern[str],
) -> str | None:
    if not isinstance(raw, str):
        return None
    if len(raw) > max_length or any(ch in raw for ch in ("\r", "\n", "\x00")):
        return None
    if not pattern.fullmatch(raw) or not any(ch.isalnum() for ch in raw):
        return None
    if _is_token_or_secret_like(raw):
        return None
    return raw


def validate_session_id(raw: object) -> str | None:
    """Validate an incoming opaque session ID; return None when absent or unsafe."""
    return _validate_identifier(
        raw,
        max_length=MAX_SESSION_ID_LENGTH,
        pattern=_ALLOWED_SESSION_ID_RE,
    )


def validate_caller_channel(raw: object) -> str | None:
    """Validate an incoming caller channel slug; return None when absent or unsafe."""
    return _validate_identifier(
        raw,
        max_length=MAX_CALLER_CHANNEL_LENGTH,
        pattern=_ALLOWED_CALLER_CHANNEL_RE,
    )


def validate_actor_ref(raw: object) -> str | None:
    """Validate an incoming pseudonymous actor ref; return None when absent or unsafe."""
    return _validate_identifier(
        raw,
        max_length=MAX_ACTOR_REF_LENGTH,
        pattern=_ALLOWED_ACTOR_REF_RE,
    )


def _extract_single_header(
    headers: Iterable[tuple[bytes, bytes]],
    header_name: bytes,
    validator: Callable[[object], str | None],
) -> str | None:
    matches: list[str] = []
    for name, value in headers:
        if name.lower() == header_name:
            matches.append(value.decode("latin-1"))
    if len(matches) != 1:
        return None
    return validator(matches[0])


def extract_session_id_from_headers(headers: Iterable[tuple[bytes, bytes]]) -> str | None:
    """Extract and validate a single X-Forseti-Session-Id header from raw ASGI headers."""
    return _extract_single_header(headers, b"x-forseti-session-id", validate_session_id)


def extract_caller_channel_from_headers(headers: Iterable[tuple[bytes, bytes]]) -> str | None:
    """Extract and validate a single X-Forseti-Caller-Channel header from raw ASGI headers."""
    return _extract_single_header(headers, b"x-forseti-caller-channel", validate_caller_channel)


def extract_actor_ref_from_headers(headers: Iterable[tuple[bytes, bytes]]) -> str | None:
    """Extract and validate a single X-Forseti-Actor-Ref header from raw ASGI headers."""
    return _extract_single_header(headers, b"x-forseti-actor-ref", validate_actor_ref)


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


def get_caller_channel() -> str | None:
    """Return the active sanitized caller channel from contextvars, if present."""
    return _caller_channel_var.get()


def set_caller_channel(caller_channel: str | None) -> Token[str | None]:
    """Bind a sanitized caller channel (or None) into contextvars and return its reset token."""
    validated = validate_caller_channel(caller_channel) if caller_channel is not None else None
    return _caller_channel_var.set(validated)


def reset_caller_channel(token: Token[str | None]) -> None:
    """Restore the caller channel contextvar to its previous state."""
    _caller_channel_var.reset(token)


def get_actor_ref() -> str | None:
    """Return the active sanitized actor ref from contextvars, if present."""
    return _actor_ref_var.get()


def set_actor_ref(actor_ref: str | None) -> Token[str | None]:
    """Bind a sanitized actor ref (or None) into contextvars and return its reset token."""
    validated = validate_actor_ref(actor_ref) if actor_ref is not None else None
    return _actor_ref_var.set(validated)


def reset_actor_ref(token: Token[str | None]) -> None:
    """Restore the actor ref contextvar to its previous state."""
    _actor_ref_var.reset(token)


def _set_span_attribute(
    value: str | None,
    *,
    validator: Callable[[object], str | None],
    attribute_name: str,
    span: Any = None,
) -> None:
    validated = validator(value)
    if validated is None:
        return
    try:
        from opentelemetry import trace
    except ImportError:
        return

    target = trace.get_current_span() if span is None else span
    if target is None or not target.is_recording():
        return
    target.set_attribute(attribute_name, validated)


def set_session_span_attribute(session_id: str | None, *, span: Any = None) -> None:
    """Attach a validated session_id as forseti.session_id on a recording OTel span."""
    _set_span_attribute(
        session_id,
        validator=validate_session_id,
        attribute_name=SESSION_ID_SPAN_ATTRIBUTE,
        span=span,
    )


def set_caller_channel_span_attribute(caller_channel: str | None, *, span: Any = None) -> None:
    """Attach a validated caller_channel as forseti.caller_channel on a recording OTel span."""
    _set_span_attribute(
        caller_channel,
        validator=validate_caller_channel,
        attribute_name=CALLER_CHANNEL_SPAN_ATTRIBUTE,
        span=span,
    )


def set_actor_ref_span_attribute(actor_ref: str | None, *, span: Any = None) -> None:
    """Attach a validated actor_ref as forseti.actor_ref on a recording OTel span."""
    _set_span_attribute(
        actor_ref,
        validator=validate_actor_ref,
        attribute_name=ACTOR_REF_SPAN_ATTRIBUTE,
        span=span,
    )


def _attach_correlation_span_attributes(
    *,
    session_id: str | None,
    caller_channel: str | None,
    actor_ref: str | None,
    span: Any = None,
) -> None:
    set_session_span_attribute(session_id, span=span)
    set_caller_channel_span_attribute(caller_channel, span=span)
    set_actor_ref_span_attribute(actor_ref, span=span)


class SessionContextMiddleware:
    """Pure ASGI middleware propagating sanitized Forseti correlation headers into contextvars and spans."""

    def __init__(self, app: _ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: _Scope, receive: _Receive, send: _Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", ())
        session_id = extract_session_id_from_headers(headers)
        caller_channel = extract_caller_channel_from_headers(headers)
        actor_ref = extract_actor_ref_from_headers(headers)
        session_token = set_session_id(session_id)
        channel_token = set_caller_channel(caller_channel)
        actor_token = set_actor_ref(actor_ref)
        try:
            _attach_correlation_span_attributes(
                session_id=session_id,
                caller_channel=caller_channel,
                actor_ref=actor_ref,
            )
            await self.app(scope, receive, send)
        finally:
            reset_actor_ref(actor_token)
            reset_caller_channel(channel_token)
            reset_session_id(session_token)


def _instrument_sqlalchemy_globally() -> None:
    global _sqlalchemy_engine_fallback
    from opentelemetry.instrumentation.dependencies import DependencyConflictError
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    try:
        SQLAlchemyInstrumentor().instrument(raise_exception_on_conflict=True)
        _sqlalchemy_engine_fallback = False
    except DependencyConflictError:
        _sqlalchemy_engine_fallback = True
        logger.info(
            "sqlalchemy_global_instrumentor_skipped_using_sync_engine_tracer"
        )


def instrument_sqlalchemy_engine(engine: Any) -> bool:
    """Attach OpenTelemetry SQLAlchemy EngineTracer to sync engines when global hook is unavailable."""
    if not (_configured and _sqlalchemy_engine_fallback):
        return False
    engine_id = id(engine)
    if engine_id in _instrumented_engines:
        return False
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.instrumentation.sqlalchemy.engine import EngineTracer
    except ImportError:
        return False

    tracer = trace.get_tracer("opentelemetry.instrumentation.sqlalchemy")
    counter = metrics.get_meter("opentelemetry.instrumentation.sqlalchemy").create_up_down_counter(
        name="db.client.connections.usage",
        unit="connections",
        description="The number of connections that are currently in state described by the state attribute.",
    )
    EngineTracer(tracer, engine, counter)
    _instrumented_engines.add(engine_id)
    return True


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
        _instrument_sqlalchemy_globally()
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
        _attach_correlation_span_attributes(
            session_id=get_session_id(),
            caller_channel=get_caller_channel(),
            actor_ref=get_actor_ref(),
            span=span,
        )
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
    _attach_correlation_span_attributes(
        session_id=get_session_id(),
        caller_channel=get_caller_channel(),
        actor_ref=get_actor_ref(),
        span=span,
    )


def current_trace_id() -> str | None:
    try:
        from opentelemetry import trace
    except ImportError:
        return None

    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return None
    return f"{span_context.trace_id:032x}"
