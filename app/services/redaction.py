"""Scrub anything that must not appear in a public comment or job log."""
from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

URL: re.Pattern[str] = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
EMAIL: re.Pattern[str] = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PROJECT_NUMBER: re.Pattern[str] = re.compile(r"(projects/)\d+")
LONG_NUMBER: re.Pattern[str] = re.compile(r"\b\d{9,}\b")
JWT: re.Pattern[str] = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
LONG_IDENTIFIER: re.Pattern[str] = re.compile(r"\b[A-Za-z0-9_-]{32,}\b")

BEARER_TOKEN: re.Pattern[str] = re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]+\b")
ALPACA_KEY: re.Pattern[str] = re.compile(r"(?<![A-Za-z0-9])(?:PK|AK)[A-Z0-9]{16,}(?![A-Za-z0-9])")
DECIMAL_SAFE_LONG_NUMBER: re.Pattern[str] = re.compile(r"(?<!\.)\b\d{9,}\b")

FORBIDDEN_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "account_number",
        "api_key",
        "api_secret",
        "apca_api_key_id",
        "apca_api_secret_key",
        "authorization",
        "bearer_token",
        "id_token",
        "password",
        "database_url",
    }
)

ALLOWLISTED_ID_KEYS: frozenset[str] = frozenset(
    {
        "client_order_id",
        "trace_id",
        "run_id",
        "agent_run_id",
        "symbol_backtest_run_id",
        "portfolio_backtest_run_id",
        "broker_order_id",
        "order_id",
        "strategy_config_hash",
    }
)

__all__ = [
    "URL",
    "EMAIL",
    "PROJECT_NUMBER",
    "LONG_NUMBER",
    "JWT",
    "LONG_IDENTIFIER",
    "BEARER_TOKEN",
    "ALPACA_KEY",
    "DECIMAL_SAFE_LONG_NUMBER",
    "FORBIDDEN_PAYLOAD_KEYS",
    "ALLOWLISTED_ID_KEYS",
    "redact",
    "sanitize_payload",
]


def redact(text: str) -> str:
    """Replace URLs, emails, bearer tokens, keys, project numbers, JWTs and long identifiers."""
    scrubbed = BEARER_TOKEN.sub("[token]", text)
    scrubbed = URL.sub("[url]", scrubbed)
    scrubbed = EMAIL.sub("[email]", scrubbed)
    scrubbed = ALPACA_KEY.sub("[secret]", scrubbed)
    scrubbed = PROJECT_NUMBER.sub(r"\1[project-number]", scrubbed)
    scrubbed = LONG_NUMBER.sub("[id]", scrubbed)
    scrubbed = JWT.sub("[id]", scrubbed)
    return LONG_IDENTIFIER.sub("[id]", scrubbed)


def _scrub_payload_string(text: str, *, allow_long_identifier: bool = False) -> str:
    scrubbed = URL.sub("[url]", text)
    scrubbed = EMAIL.sub("[email]", scrubbed)
    scrubbed = BEARER_TOKEN.sub("[token]", scrubbed)
    scrubbed = PROJECT_NUMBER.sub(r"\1[project-number]", scrubbed)
    scrubbed = JWT.sub("[id]", scrubbed)
    scrubbed = ALPACA_KEY.sub("[secret]", scrubbed)
    if allow_long_identifier:
        return scrubbed
    scrubbed = DECIMAL_SAFE_LONG_NUMBER.sub("[id]", scrubbed)
    return LONG_IDENTIFIER.sub("[id]", scrubbed)


def sanitize_payload(value: Any) -> Any:
    """Recursively strip forbidden keys and scrub secrets/URLs while preserving structural IDs and decimals."""
    if isinstance(value, str):
        return _scrub_payload_string(value, allow_long_identifier=False)
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for raw_key, item in value.items():
            normalized_key = str(raw_key).strip().lower().replace("-", "_")
            if normalized_key in FORBIDDEN_PAYLOAD_KEYS:
                continue
            if isinstance(item, str):
                sanitized[raw_key] = _scrub_payload_string(
                    item,
                    allow_long_identifier=normalized_key in ALLOWLISTED_ID_KEYS,
                )
            else:
                sanitized[raw_key] = sanitize_payload(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_payload(item) for item in value)
    return value
