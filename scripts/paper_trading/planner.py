"""Pure domain logic for parsing Forseti responses and planning Alpaca bracket orders."""
from __future__ import annotations

import hashlib
import re
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Literal

from scripts.paper_trading.models import (
    BracketOrderPlan,
    Decision,
    SkippedSignal,
    TimeInForce,
    TradeSignal,
)

PRICE_PRECISION = Decimal("0.01")
MIN_BRACKET_SPREAD = Decimal("0.01")
DECISION_LOOKUP: dict[str, Decision] = {
    "trade": "trade",
    "watchlist": "watchlist",
    "no_trade": "no_trade",
}
STATUS_LOOKUP: dict[str, Literal["ok", "error"]] = {
    "ok": "ok",
    "error": "error",
}
VALID_TICKER_RE = re.compile(r"^[A-Z0-9.-]{1,10}$")
SAFE_ORDER_ID_CHARS = re.compile(r"[^A-Za-z0-9._:-]+")
MAX_CLIENT_ORDER_ID_LENGTH = 128


class SignalParseError(ValueError):
    """Raised when a Forseti API response payload cannot be parsed safely."""


def parse_forseti_payload(payload: Any) -> list[TradeSignal]:
    """Parse an AnalyzeResponse, ScreeningResponse, or list of signal dicts into TradeSignals."""
    if isinstance(payload, list):
        if not payload:
            raise SignalParseError("Forseti payload list is empty.")
        return [_parse_signal_item(item, generated_at=None) for item in payload]

    if not isinstance(payload, dict):
        raise SignalParseError("Forseti payload must be a JSON object or list of objects.")

    if "items" in payload:
        items = payload["items"]
        if not isinstance(items, list):
            raise SignalParseError("Screening payload 'items' must be a list.")
        generated_at = _optional_str(payload.get("generated_at"))
        return [_parse_signal_item(item, generated_at=generated_at) for item in items]

    return [_parse_signal_item(payload, generated_at=None)]


def build_order_plan(
    signal: TradeSignal,
    *,
    time_in_force: TimeInForce = "gtc",
    id_suffix: str | None = None,
) -> BracketOrderPlan | SkippedSignal:
    """Convert a TradeSignal into a validated Alpaca bracket limit buy plan or an explicit skip."""
    if signal.status == "error":
        return SkippedSignal(
            ticker=signal.ticker,
            reason="screening_error",
            detail=signal.error or "Forseti screening reported an error for this ticker.",
            is_error=True,
        )

    if signal.decision != "trade":
        decision_label = signal.decision or "unknown"
        return SkippedSignal(
            ticker=signal.ticker,
            reason=f"decision_{decision_label}",
            detail=f"Forseti decision is '{decision_label}'; only 'trade' opens a position.",
        )

    missing_fields = _missing_trade_fields(signal)
    if missing_fields:
        return SkippedSignal(
            ticker=signal.ticker,
            reason="incomplete_trade_levels",
            detail=f"Trade response is missing required fields: {', '.join(missing_fields)}.",
            is_error=True,
        )

    assert signal.entry_range is not None
    assert signal.stop_loss is not None
    assert signal.take_profit is not None
    assert signal.position_size_eur is not None

    entry_low = _quantize_price(signal.entry_range[0])
    limit_price = _quantize_price(signal.entry_range[1])
    stop_loss_price = _quantize_price(signal.stop_loss)
    take_profit_price = _quantize_price(signal.take_profit[0])
    take_profit_2 = _quantize_price(signal.take_profit[1])

    geometry_error = _validate_bracket_geometry(
        entry_low=entry_low,
        limit_price=limit_price,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
    )
    if geometry_error is not None:
        return SkippedSignal(
            ticker=signal.ticker,
            reason="invalid_bracket_geometry",
            detail=geometry_error,
            is_error=True,
        )

    qty = compute_whole_shares(signal.position_size_eur, limit_price)
    if qty < 1:
        return SkippedSignal(
            ticker=signal.ticker,
            reason="computed_shares_zero",
            detail=(
                f"Derived whole-share quantity is 0 from position_size_eur={signal.position_size_eur} "
                f"and limit_price={limit_price} (Alpaca bracket orders require >= 1 whole share)."
            ),
            is_error=True,
        )

    client_order_id = build_client_order_id(
        signal=signal,
        limit_price=limit_price,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
        qty=qty,
        suffix=id_suffix,
    )
    return BracketOrderPlan(
        symbol=signal.ticker,
        qty=qty,
        limit_price=limit_price,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
        time_in_force=time_in_force,
        client_order_id=client_order_id,
        entry_range=(entry_low, limit_price),
        take_profit_2=take_profit_2,
        position_size_eur=signal.position_size_eur,
        time_stop_at=signal.time_stop_at,
        trace_id=signal.trace_id,
        warnings=signal.warnings,
    )


def compute_whole_shares(position_size_eur: Decimal, limit_price: Decimal) -> int:
    """Derive whole share quantity from Forseti's position_size_eur and entry_high limit price."""
    if position_size_eur <= 0 or limit_price <= 0:
        return 0
    raw_shares = position_size_eur / limit_price
    return int(raw_shares.to_integral_value(rounding=ROUND_FLOOR))


def build_client_order_id(
    *,
    signal: TradeSignal,
    limit_price: Decimal,
    stop_loss_price: Decimal,
    take_profit_price: Decimal,
    qty: int,
    suffix: str | None = None,
) -> str:
    """Build a deterministic, Alpaca-compliant client_order_id (<= 128 chars)."""
    if signal.trace_id:
        base_token = _sanitize_order_id_segment(signal.trace_id)
    else:
        fingerprint_source = "|".join(
            [
                signal.ticker,
                signal.generated_at or "",
                f"{limit_price:.2f}",
                f"{stop_loss_price:.2f}",
                f"{take_profit_price:.2f}",
                str(qty),
            ]
        )
        digest = hashlib.sha256(fingerprint_source.encode("utf-8")).hexdigest()[:16]
        base_token = f"screen-{digest}"

    parts = ["forseti", signal.ticker.lower(), base_token]
    if suffix:
        parts.append(_sanitize_order_id_segment(suffix))
    candidate = "-".join(part for part in parts if part)
    return candidate[:MAX_CLIENT_ORDER_ID_LENGTH]


def _parse_signal_item(raw: Any, *, generated_at: str | None) -> TradeSignal:
    if not isinstance(raw, dict):
        raise SignalParseError("Each Forseti signal item must be a JSON object.")

    ticker = _parse_ticker(raw.get("ticker"))
    status = _parse_status(raw.get("status"))
    decision = _parse_decision(raw.get("decision"), status=status)
    return TradeSignal(
        ticker=ticker,
        decision=decision,
        status=status,
        entry_range=_parse_price_pair(raw.get("entry_range"), "entry_range"),
        stop_loss=_parse_optional_decimal(raw.get("stop_loss"), "stop_loss"),
        take_profit=_parse_price_pair(raw.get("take_profit"), "take_profit"),
        risk_reward=_parse_optional_decimal(raw.get("risk_reward"), "risk_reward"),
        position_size_eur=_parse_optional_decimal(raw.get("position_size_eur"), "position_size_eur"),
        confidence=_parse_optional_decimal(raw.get("confidence"), "confidence"),
        time_stop_at=_parse_optional_date(raw.get("time_stop_at")),
        trace_id=_optional_str(raw.get("trace_id")),
        generated_at=generated_at or _optional_str(raw.get("created_at")),
        warnings=_parse_warnings(raw.get("warnings")),
        error=_optional_str(raw.get("error")),
    )


def _parse_ticker(value: Any) -> str:
    if not isinstance(value, str):
        raise SignalParseError("Signal is missing a string 'ticker'.")
    normalized = value.strip().upper()
    if not VALID_TICKER_RE.fullmatch(normalized):
        raise SignalParseError(f"Invalid ticker symbol: {value!r}")
    return normalized


def _parse_status(value: Any) -> Literal["ok", "error"]:
    if value is None:
        return "ok"
    if isinstance(value, str) and value in STATUS_LOOKUP:
        return STATUS_LOOKUP[value]
    raise SignalParseError(f"Unexpected signal status: {value!r}")


def _parse_decision(value: Any, *, status: str) -> Decision | None:
    if value is None:
        if status == "error":
            return None
        raise SignalParseError("Signal with status='ok' must include 'decision'.")
    if isinstance(value, str) and value in DECISION_LOOKUP:
        return DECISION_LOOKUP[value]
    raise SignalParseError(f"Unsupported Forseti decision: {value!r}")


def _parse_price_pair(value: Any, field_name: str) -> tuple[Decimal, Decimal] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SignalParseError(f"Field '{field_name}' must be a 2-element price pair.")
    first = _parse_decimal(value[0], f"{field_name}[0]")
    second = _parse_decimal(value[1], f"{field_name}[1]")
    return (first, second)


def _parse_optional_decimal(value: Any, field_name: str) -> Decimal | None:
    if value is None:
        return None
    return _parse_decimal(value, field_name)


def _parse_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise SignalParseError(f"Field '{field_name}' must be numeric, not boolean.")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise SignalParseError(f"Field '{field_name}' is not a valid number: {value!r}") from exc
    if not parsed.is_finite():
        raise SignalParseError(f"Field '{field_name}' must be finite.")
    return parsed


def _parse_optional_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise SignalParseError("Field 'time_stop_at' must be an ISO date string.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SignalParseError(f"Invalid ISO date for 'time_stop_at': {value!r}") from exc


def _parse_warnings(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise SignalParseError("Field 'warnings' must be a list.")
    return tuple(str(item) for item in value)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _missing_trade_fields(signal: TradeSignal) -> list[str]:
    missing: list[str] = []
    if signal.entry_range is None:
        missing.append("entry_range")
    if signal.stop_loss is None:
        missing.append("stop_loss")
    if signal.take_profit is None:
        missing.append("take_profit")
    if signal.position_size_eur is None:
        missing.append("position_size_eur")
    return missing


def _validate_bracket_geometry(
    *,
    entry_low: Decimal,
    limit_price: Decimal,
    stop_loss_price: Decimal,
    take_profit_price: Decimal,
) -> str | None:
    if entry_low <= 0 or limit_price <= 0:
        return f"Entry prices must be positive (got entry_low={entry_low}, entry_high={limit_price})."
    if limit_price < entry_low:
        return f"entry_range upper bound ({limit_price}) is below lower bound ({entry_low})."
    if stop_loss_price <= 0:
        return f"stop_loss must be positive (got {stop_loss_price})."
    if stop_loss_price > limit_price - MIN_BRACKET_SPREAD:
        return (
            f"stop_loss ({stop_loss_price}) must be at least ${MIN_BRACKET_SPREAD} below "
            f"entry limit_price ({limit_price}) for a long bracket order."
        )
    if take_profit_price < limit_price + MIN_BRACKET_SPREAD:
        return (
            f"take_profit[0] ({take_profit_price}) must be at least ${MIN_BRACKET_SPREAD} above "
            f"entry limit_price ({limit_price}) for a long bracket order."
        )
    return None


def _quantize_price(value: Decimal) -> Decimal:
    return value.quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)


def _sanitize_order_id_segment(raw: str) -> str:
    return SAFE_ORDER_ID_CHARS.sub("-", raw.strip()).strip("-")
