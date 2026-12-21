from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from app.observability.tracing import (
    get_actor_ref,
    get_caller_channel,
    get_session_id,
    validate_actor_ref,
    validate_caller_channel,
    validate_session_id,
)
from app.services.redaction import redact


class JsonFormatter(logging.Formatter):
    """Format application records for Cloud Logging's structured payload."""

    EVENT_FIELDS = (
        "event",
        "session_id",
        "caller_channel",
        "actor_ref",
        "decision",
        "pipeline",
        "cost_status",
        "degraded",
        "confidence",
        "total_latency_ms",
        "agent_latency_ms",
        "token_usage",
        "cost_usd",
        "pricing_version",
        "degraded_reasons",
        "agent_effects",
        "agent_modes",
        "agent",
        "reason",
        "status",
        "exit_status",
        "market_closed",
        "duration_seconds",
        "stored_chunks",
        "failed_sources",
        "trace_id",
        "mode",
        "universe_size",
        "analyzed_count",
        "failed_count",
        "duration_ms",
        "warnings",
        "action",
        "categories",
        "issue_count",
        "field_counts",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "run_id": getattr(record, "run_id", None),
            "ticker": getattr(record, "ticker", None),
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
        }
        payload.update(
            {
                field: getattr(record, field)
                for field in self.EVENT_FIELDS
                if hasattr(record, field)
            }
        )
        for field_name, resolver in (
            ("session_id", _resolve_record_session_id),
            ("caller_channel", _resolve_record_caller_channel),
            ("actor_ref", _resolve_record_actor_ref),
        ):
            resolved = resolver(record)
            if resolved is not None:
                payload[field_name] = resolved
            else:
                payload.pop(field_name, None)
        payload.update(self._format_diagnostic_fields(record))
        payload.update(_current_trace_fields())
        return json.dumps(payload, default=str, separators=(",", ":"))

    def _format_diagnostic_fields(self, record: logging.LogRecord) -> dict[str, str]:
        diagnostics: dict[str, str] = {}
        exception_text = record.exc_text
        if not exception_text and record.exc_info:
            exception_text = self.formatException(record.exc_info)
        if exception_text:
            diagnostics["exception"] = redact(exception_text)
        if record.stack_info:
            diagnostics["stack_info"] = redact(self.formatStack(record.stack_info))
        return diagnostics


def _resolve_record_field(
    record: logging.LogRecord,
    field_name: str,
    validator: Callable[[object], str | None],
    context_getter: Callable[[], str | None],
) -> str | None:
    if hasattr(record, field_name):
        explicit = getattr(record, field_name)
        if explicit is not None:
            return validator(explicit)
    return context_getter()


def _resolve_record_session_id(record: logging.LogRecord) -> str | None:
    return _resolve_record_field(record, "session_id", validate_session_id, get_session_id)


def _resolve_record_caller_channel(record: logging.LogRecord) -> str | None:
    return _resolve_record_field(
        record,
        "caller_channel",
        validate_caller_channel,
        get_caller_channel,
    )


def _resolve_record_actor_ref(record: logging.LogRecord) -> str | None:
    return _resolve_record_field(record, "actor_ref", validate_actor_ref, get_actor_ref)


def _current_trace_fields() -> dict[str, str]:
    try:
        from opentelemetry import trace
    except ImportError:
        return {}

    span_context = trace.get_current_span().get_span_context()
    if not span_context.is_valid:
        return {}

    result = {
        "logging.googleapis.com/spanId": f"{span_context.span_id:016x}",
    }
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if project:
        result["logging.googleapis.com/trace"] = (
            f"projects/{project}/traces/{span_context.trace_id:032x}"
        )
    return result


def configure_logging() -> None:
    """Configure text logs locally and structured JSON logs when requested."""
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not root_logger.handlers:
        root_logger.addHandler(logging.StreamHandler(sys.stdout))

    formatter: logging.Formatter
    if os.getenv("LOG_FORMAT", "text").lower() == "json":
        formatter = JsonFormatter()
        for handler in root_logger.handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream is not sys.stdout:
                handler.setStream(sys.stdout)
    else:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    for handler in root_logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setFormatter(formatter)
