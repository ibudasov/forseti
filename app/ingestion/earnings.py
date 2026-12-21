from __future__ import annotations

import csv
import io
import json
import logging
from datetime import date, datetime, timezone
from typing import Any, Optional

import httpx

from app.db.models import EarningsEvent
from app.db.repository import list_active_securities, upsert_earnings_events
from app.services.redaction import redact
from app.settings import get_settings

logger = logging.getLogger(__name__)
_EARNINGS_CALENDAR_URL = "https://www.alphavantage.co/query"
MISSING_API_KEY_MARKER = "earnings_missing_api_key"
SOURCE_FAILURE_MARKER = "earnings_source"
_REQUIRED_CSV_COLUMN = "symbol"
_REFUSAL_KEYS = ("Error Message", "Information", "Note")
_PLACEHOLDER_API_KEYS = frozenset(
    {"", "changeme", "demo", "none", "null", "todo", "your_api_key", "your-api-key"}
)


class EarningsSourceError(RuntimeError):
    """Alpha Vantage responded, but not with a usable earnings calendar."""


def normalize_api_key(raw_api_key: Optional[str]) -> Optional[str]:
    if raw_api_key is None:
        return None

    api_key = raw_api_key.strip()
    if api_key.lower() in _PLACEHOLDER_API_KEYS:
        return None

    return api_key


def mask_api_key(api_key: str) -> str:
    if len(api_key) <= 4:
        return "*" * len(api_key)

    return f"{api_key[:2]}***{api_key[-2:]}"


def _sanitize_earnings_error(exc: Exception, api_key: str) -> str:
    detail = str(exc)
    if api_key:
        detail = detail.replace(api_key, mask_api_key(api_key))
    return redact(detail)


def _refusal_reason(payload_text: str) -> Optional[str]:
    try:
        payload = json.loads(payload_text)
    except ValueError:
        return None

    if not isinstance(payload, dict):
        return None

    for key in _REFUSAL_KEYS:
        if payload.get(key):
            return f"{key}: {payload[key]}"

    return None


def _first_meaningful_line(payload_text: str) -> str:
    for line in payload_text.splitlines():
        if line.strip():
            return line.strip()

    return ""


def validate_earnings_payload(payload_text: str) -> str:
    refusal_reason = _refusal_reason(payload_text)
    if refusal_reason is not None:
        raise EarningsSourceError(
            f"{refusal_reason}. EARNINGS_CALENDAR is a premium endpoint that a free-tier key cannot read."
        )

    first_line = _first_meaningful_line(payload_text)
    if _REQUIRED_CSV_COLUMN not in first_line.split(","):
        raise EarningsSourceError(f"Invalid earnings calendar payload: {first_line[:120]!r}")

    return payload_text


def fetch_earnings_calendar_csv(api_key: str) -> str:
    response = httpx.get(
        _EARNINGS_CALENDAR_URL,
        params={"function": "EARNINGS_CALENDAR", "horizon": "12month", "apikey": api_key},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.text


def parse_earnings_calendar(csv_text: str, active_tickers: dict[str, int]) -> list[EarningsEvent]:
    rows = csv.DictReader(io.StringIO(csv_text))
    events: list[EarningsEvent] = []

    for row in rows:
        ticker = str(row.get("symbol", "")).strip().upper()
        if ticker not in active_tickers:
            continue

        report_date_raw = str(row.get("reportDate", "")).strip()
        if not report_date_raw:
            continue

        # Alpha Vantage calendar is an estimate feed, not confirmed event reporting.
        events.append(
            EarningsEvent(
                security_id=active_tickers[ticker],
                report_date=date.fromisoformat(report_date_raw),
                confirmed=False,
            )
        )

    return events


def _active_tickers(engine=None, ticker: Optional[str] = None) -> dict[str, int]:
    active_securities = list_active_securities(engine=engine)
    if ticker is not None:
        normalized_ticker = ticker.strip().upper()
        active_securities = [security for security in active_securities if security.ticker == normalized_ticker]

    return {security.ticker: security.id for security in active_securities}


def _coerce_report_date(value: Any) -> Optional[date]:
    if value is None or str(value).strip().lower() in {"", "nat", "nan", "none"}:
        return None
    if hasattr(value, "date") and callable(value.date):
        try:
            coerced = value.date()
            return coerced if isinstance(coerced, date) else None
        except (TypeError, ValueError):
            return None
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def _first_valid_report_date(raw_value: Any) -> Optional[date]:
    if hasattr(raw_value, "tolist") and not isinstance(raw_value, (str, bytes)):
        candidates = raw_value.tolist()
    elif isinstance(raw_value, (list, tuple)):
        candidates = raw_value
    else:
        return _coerce_report_date(raw_value)

    for candidate in candidates:
        parsed = _coerce_report_date(candidate)
        if parsed is not None:
            return parsed
    return None


def _extract_calendar_report_date(calendar: Any) -> Optional[date]:
    if calendar is None:
        return None
    raw_value: Any = None
    if hasattr(calendar, "get") and not hasattr(calendar, "iloc"):
        raw_value = calendar.get("Earnings Date")
    elif hasattr(calendar, "index") and hasattr(calendar, "loc"):
        if "Earnings Date" in calendar.index:
            raw_value = calendar.loc["Earnings Date"]
        elif "Earnings Date" in getattr(calendar, "columns", ()):
            raw_value = calendar["Earnings Date"]
    return _first_valid_report_date(raw_value)


def _extract_earnings_dates_fallback(ticker_obj: Any, *, today: Optional[date] = None) -> Optional[date]:
    get_earnings_dates = getattr(ticker_obj, "get_earnings_dates", None)
    if callable(get_earnings_dates):
        frame = get_earnings_dates(limit=8)
    else:
        frame = getattr(ticker_obj, "earnings_dates", None)
    if frame is None or getattr(frame, "empty", False):
        return None
    index = getattr(frame, "index", None)
    if index is None:
        return None
    cutoff = today or datetime.now(timezone.utc).date()
    upcoming = [
        parsed
        for item in index
        if (parsed := _coerce_report_date(item)) is not None and parsed >= cutoff
    ]
    return min(upcoming) if upcoming else None


def _fetch_yfinance_earnings_date(ticker: str, yf_module: Any) -> Optional[date]:
    ticker_obj = yf_module.Ticker(ticker)
    try:
        report_date = _extract_calendar_report_date(ticker_obj.calendar)
    except Exception:
        logger.warning("earnings_fallback_calendar_failed: ticker=%s", ticker, exc_info=True)
        report_date = None
    if report_date is not None:
        return report_date

    try:
        return _extract_earnings_dates_fallback(ticker_obj)
    except Exception:
        logger.warning("earnings_fallback_dates_failed: ticker=%s", ticker, exc_info=True)
        return None


def _fallback_earnings_events(active_tickers: dict[str, int]) -> list[EarningsEvent]:
    try:
        import yfinance as yf
    except ImportError:
        logger.exception("earnings_fallback_unavailable")
        return []

    events: list[EarningsEvent] = []
    for ticker, security_id in active_tickers.items():
        try:
            report_date = _fetch_yfinance_earnings_date(ticker, yf)
            if report_date is None:
                logger.warning("earnings_fallback_missing_date: ticker=%s", ticker)
                continue
            events.append(
                EarningsEvent(
                    security_id=security_id,
                    report_date=report_date,
                    confirmed=False,
                )
            )
        except Exception:
            logger.exception("earnings_fallback_failed: ticker=%s", ticker)
    return events


def _merge_fallback_events(
    events: list[EarningsEvent],
    active_tickers: dict[str, int],
    *,
    fallback_enabled: bool,
) -> list[EarningsEvent]:
    """Backfill active tickers absent from the primary feed via Yahoo fallback."""
    if not fallback_enabled:
        return events

    present_ids = {event.security_id for event in events}
    missing_tickers = {
        symbol: security_id
        for symbol, security_id in active_tickers.items()
        if security_id not in present_ids
    }
    if not missing_tickers:
        return events

    return [*events, *_fallback_earnings_events(missing_tickers)]


def _missing_tickers(events: list[EarningsEvent], active_tickers: dict[str, int]) -> list[str]:
    covered_ids = {event.security_id for event in events}
    return [
        symbol
        for symbol, security_id in active_tickers.items()
        if security_id not in covered_ids
    ]


def _persist_and_summarize(
    events: list[EarningsEvent],
    active_tickers: dict[str, int],
    *,
    engine=None,
) -> tuple[int, list[str]]:
    upsert_earnings_events(events, engine=engine)
    failed_tickers = _missing_tickers(events, active_tickers)
    if failed_tickers:
        logger.warning(
            "earnings_partial_ingestion: rows=%s failed_tickers=%s",
            len(events),
            failed_tickers,
        )
    else:
        logger.info("earnings_ingested: rows=%s", len(events))
    return len(events), failed_tickers


def _ingest_without_api_key(
    settings: Any,
    *,
    fallback_enabled: bool,
    engine=None,
    ticker: Optional[str] = None,
) -> tuple[int, list[str]]:
    if not fallback_enabled:
        logger.error(
            "%s: set ALPHA_VANTAGE_API_KEY in .env or enable EARNINGS_FALLBACK_ENABLED",
            MISSING_API_KEY_MARKER,
        )
    else:
        logger.info("earnings_alpha_vantage_skipped: reason=missing_api_key using_yahoo_fallback=true")
        active_tickers = _active_tickers(engine=engine, ticker=ticker)
        events = _fallback_earnings_events(active_tickers)
        if events:
            return _persist_and_summarize(events, active_tickers, engine=engine)
        logger.error("%s: yahoo fallback returned no earnings events", MISSING_API_KEY_MARKER)

    if getattr(settings, "INGEST_ALLOW_MISSING_SOURCES", False):
        return 0, []
    return 0, [MISSING_API_KEY_MARKER]


def ingest_earnings(engine=None, ticker: Optional[str] = None) -> tuple[int, list[str]]:
    settings = get_settings()
    fallback_enabled = bool(getattr(settings, "EARNINGS_FALLBACK_ENABLED", False))
    api_key = normalize_api_key(settings.ALPHA_VANTAGE_API_KEY)
    if api_key is None:
        return _ingest_without_api_key(
            settings,
            fallback_enabled=fallback_enabled,
            engine=engine,
            ticker=ticker,
        )

    active_tickers = _active_tickers(engine=engine, ticker=ticker)
    try:
        events = parse_earnings_calendar(
            validate_earnings_payload(fetch_earnings_calendar_csv(api_key)),
            active_tickers,
        )
    except Exception as exc:
        sanitized_detail = _sanitize_earnings_error(exc, api_key)
        if fallback_enabled:
            logger.warning(
                "earnings_primary_source_failed: using_yahoo_fallback=true error_type=%s detail=%s",
                type(exc).__name__,
                sanitized_detail,
            )
            events = _fallback_earnings_events(active_tickers)
            if events:
                return _persist_and_summarize(events, active_tickers, engine=engine)
        else:
            logger.error(
                "earnings_ingestion_failed: error_type=%s detail=%s",
                type(exc).__name__,
                sanitized_detail,
            )
        return 0, [SOURCE_FAILURE_MARKER]

    events = _merge_fallback_events(events, active_tickers, fallback_enabled=fallback_enabled)
    if not events:
        logger.error("earnings_ingestion_failed: reason=no_rows_matched active_tickers=%s", len(active_tickers))
        return 0, [SOURCE_FAILURE_MARKER]

    return _persist_and_summarize(events, active_tickers, engine=engine)
