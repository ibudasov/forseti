"""Pure domain logic for parsing Forseti responses and planning Alpaca bracket orders."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import re
from dataclasses import replace
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Literal

from scripts.paper_trading.models import (
    BracketOrderPlan,
    CriticSummary,
    Decision,
    SOFT_ACCEPT_VERDICTS,
    ScreeningSummary,
    SkippedSignal,
    TimeInForce,
    TradeSignal,
    WatchlistRunnerUp,
    derive_critic_cohort,
)

PRICE_PRECISION = Decimal("0.01")
MIN_BRACKET_SPREAD = Decimal("0.01")
RUNNER_UP_MIN_SCORE = 8
CRITIC_HAIRCUT_SLOPE = Decimal("5.0")
CRITIC_HAIRCUT_MIN = Decimal("0.2500")
CRITIC_HAIRCUT_CLEAN = Decimal("1.0000")
_HAIRCUT_PRECISION = Decimal("0.0001")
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


def parse_forseti_payload(payload: Any, *, include_ranking_score: bool = True) -> list[TradeSignal]:
    """Parse an AnalyzeResponse, ScreeningResponse, or list of signal dicts into TradeSignals."""
    if isinstance(payload, list):
        if not payload:
            raise SignalParseError("Forseti payload list is empty.")
        return [
            _parse_signal_item(
                item,
                generated_at=None,
                include_ranking_score=include_ranking_score,
            )
            for item in payload
        ]

    if not isinstance(payload, dict):
        raise SignalParseError("Forseti payload must be a JSON object or list of objects.")

    if "items" in payload:
        items = payload["items"]
        if not isinstance(items, list):
            raise SignalParseError("Screening payload 'items' must be a list.")
        generated_at = _optional_str(payload.get("generated_at"))
        default_fx = _parse_payload_fx(payload)
        default_account_size = _parse_optional_decimal(payload.get("account_size_eur"), "account_size_eur")
        return [
            _parse_signal_item(
                item,
                generated_at=generated_at,
                default_fx_usd_per_eur=default_fx,
                default_account_size_eur=default_account_size,
                include_ranking_score=include_ranking_score,
            )
            for item in items
        ]

    return [
        _parse_signal_item(
            payload,
            generated_at=None,
            include_ranking_score=include_ranking_score,
        )
    ]


def extract_screening_summary(payload: Any) -> ScreeningSummary:
    """Summarize a Forseti GET /screening response into totals, trade candidates, and runners-up."""
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise SignalParseError("Screening payload must be a JSON object containing an 'items' list.")

    generated_at = _optional_str(payload.get("generated_at"))
    engine_version = _optional_str(payload.get("engine_version"))
    default_fx = _parse_payload_fx(payload)
    signals = [
        _parse_signal_item(item, generated_at=generated_at, default_fx_usd_per_eur=default_fx)
        for item in payload["items"]
    ]

    trade_candidates = tuple(
        signal.ticker for signal in signals if signal.status == "ok" and signal.decision == "trade"
    )
    runners_up = tuple(
        WatchlistRunnerUp(
            ticker=signal.ticker,
            sector_tag=signal.sector_tag,
            checklist_score=signal.checklist_score,
            debug_reason=signal.debug_reason,
        )
        for signal in signals
        if (
            signal.status == "ok"
            and signal.decision == "watchlist"
            and signal.checklist_score is not None
            and signal.checklist_score >= RUNNER_UP_MIN_SCORE
        )
    )
    return ScreeningSummary(
        generated_at=generated_at,
        engine_version=engine_version,
        total=len(signals),
        trade_count=len(trade_candidates),
        watchlist_count=sum(1 for signal in signals if signal.status == "ok" and signal.decision == "watchlist"),
        no_trade_count=sum(1 for signal in signals if signal.status == "ok" and signal.decision == "no_trade"),
        error_count=sum(1 for signal in signals if signal.status == "error"),
        trade_candidates=trade_candidates,
        watchlist_runners_up=runners_up,
    )


def compute_critic_haircut_multiplier(
    critic_effect: CriticSummary | None,
    *,
    enabled: bool = True,
) -> Decimal:
    """Compute deterministic position-size multiplier for soft Critic confidence penalties."""
    if not enabled or critic_effect is None or critic_effect.blocks_auto_execute:
        return CRITIC_HAIRCUT_CLEAN
    if not critic_effect.is_soft_penalty:
        return CRITIC_HAIRCUT_CLEAN
    raw = Decimal("1.0") - (CRITIC_HAIRCUT_SLOPE * critic_effect.applied_confidence_penalty)
    clamped = max(CRITIC_HAIRCUT_MIN, min(CRITIC_HAIRCUT_CLEAN, raw))
    return clamped.quantize(_HAIRCUT_PRECISION, rounding=ROUND_HALF_UP)


def build_order_plan(
    signal: TradeSignal,
    *,
    time_in_force: TimeInForce = "gtc",
    id_suffix: str | None = None,
    apply_critic_haircut: bool = False,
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
            detail=_non_trade_skip_detail(signal, decision_label),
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

    baseline_qty = compute_whole_shares(
        signal.position_size_eur,
        limit_price,
        shares=signal.shares,
        position_size_usd=signal.position_size_usd,
        fx_usd_per_eur=signal.fx_usd_per_eur,
    )
    if baseline_qty < 1:
        return SkippedSignal(
            ticker=signal.ticker,
            reason="computed_shares_zero",
            detail=(
                f"Derived whole-share quantity is 0 from shares={signal.shares}, "
                f"position_size_usd={signal.position_size_usd}, "
                f"position_size_eur={signal.position_size_eur}, "
                f"fx_usd_per_eur={signal.fx_usd_per_eur}, "
                f"and limit_price={limit_price} (Alpaca bracket orders require >= 1 whole share)."
            ),
            is_error=True,
        )

    haircut_multiplier = compute_critic_haircut_multiplier(
        signal.critic_effect,
        enabled=apply_critic_haircut,
    )
    effective_qty, effective_position_size_eur, haircut_skip = _apply_critic_haircut_to_qty(
        ticker=signal.ticker,
        baseline_qty=baseline_qty,
        position_size_eur=signal.position_size_eur,
        haircut_multiplier=haircut_multiplier,
    )
    if haircut_skip is not None:
        return haircut_skip

    client_order_id = build_client_order_id(
        signal=signal,
        limit_price=limit_price,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
        qty=effective_qty,
        suffix=id_suffix,
    )
    return BracketOrderPlan(
        symbol=signal.ticker,
        qty=effective_qty,
        limit_price=limit_price,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
        time_in_force=time_in_force,
        client_order_id=client_order_id,
        entry_range=(entry_low, limit_price),
        take_profit_2=take_profit_2,
        position_size_eur=effective_position_size_eur,
        time_stop_at=signal.time_stop_at,
        trace_id=signal.trace_id,
        warnings=signal.warnings,
        critic_cohort=derive_critic_cohort(signal.critic_effect),
        critic_verdict=signal.critic_effect.verdict if signal.critic_effect is not None else None,
        critic_penalty=(
            signal.critic_effect.applied_confidence_penalty if signal.critic_effect is not None else None
        ),
        critic_haircut_multiplier=haircut_multiplier,
    )


def _apply_critic_haircut_to_qty(
    *,
    ticker: str,
    baseline_qty: int,
    position_size_eur: Decimal | None,
    haircut_multiplier: Decimal,
) -> tuple[int, Decimal | None, SkippedSignal | None]:
    if haircut_multiplier >= Decimal("1"):
        return baseline_qty, position_size_eur, None
    effective_qty = int(
        (Decimal(baseline_qty) * haircut_multiplier).to_integral_value(rounding=ROUND_FLOOR)
    )
    if effective_qty < 1:
        skip = SkippedSignal(
            ticker=ticker,
            reason="critic_haircut_below_min_size",
            detail=(
                f"Graded Critic haircut multiplier ({haircut_multiplier:.4f}x) reduced "
                f"baseline qty={baseline_qty} below 1 whole share."
            ),
            is_error=False,
        )
        return 0, position_size_eur, skip
    scaled_eur: Decimal | None = None
    if position_size_eur is not None:
        scaled_eur = (
            position_size_eur * Decimal(effective_qty) / Decimal(baseline_qty)
        ).quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)
    return effective_qty, scaled_eur, None


def scale_order_plan(
    plan: BracketOrderPlan,
    *,
    multiplier: Decimal,
    id_suffix: str = "dd",
) -> BracketOrderPlan | None:
    """Scale a BracketOrderPlan's share count by multiplier, returning None if < 1 whole share."""
    if plan.qty < 1 or multiplier <= 0:
        return None
    scaled_qty = int((Decimal(plan.qty) * multiplier).to_integral_value(rounding=ROUND_FLOOR))
    if scaled_qty < 1:
        return None

    scaled_position_size: Decimal | None = None
    if plan.position_size_eur is not None:
        scaled_position_size = (
            plan.position_size_eur * Decimal(scaled_qty) / Decimal(plan.qty)
        ).quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)

    clean_suffix = _sanitize_order_id_segment(id_suffix)
    suffix_token = f"-{clean_suffix}" if clean_suffix else ""
    new_client_order_id = _append_scaled_order_id_suffix(plan.client_order_id, suffix_token)

    return replace(
        plan,
        qty=scaled_qty,
        client_order_id=new_client_order_id,
        position_size_eur=scaled_position_size,
    )


def _append_scaled_order_id_suffix(client_order_id: str, suffix_token: str) -> str:
    if not suffix_token or client_order_id.endswith(suffix_token):
        return client_order_id[:MAX_CLIENT_ORDER_ID_LENGTH]
    if len(client_order_id) + len(suffix_token) <= MAX_CLIENT_ORDER_ID_LENGTH:
        return f"{client_order_id}{suffix_token}"
    digest = hashlib.sha256(client_order_id.encode("utf-8")).hexdigest()[:8]
    tail = f"-{digest}{suffix_token}"
    max_prefix = MAX_CLIENT_ORDER_ID_LENGTH - len(tail)
    return f"{client_order_id[:max_prefix]}{tail}"


def split_order_plan(
    base_plan: BracketOrderPlan,
    *,
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
) -> list[BracketOrderPlan]:
    """Optionally split a multi-share BracketOrderPlan into TP1 and TP2 legs."""
    can_split = (
        split_tp2
        and base_plan.qty >= 2
        and base_plan.take_profit_2 is not None
        and base_plan.take_profit_2 > base_plan.take_profit_price
        and Decimal("0") < tp1_partial_exit_pct < Decimal("1")
    )
    if not can_split:
        return [base_plan]

    raw_tp1 = int((Decimal(base_plan.qty) * tp1_partial_exit_pct).to_integral_value(rounding=ROUND_FLOOR))
    qty_tp1 = max(1, min(raw_tp1, base_plan.qty - 1))
    qty_tp2 = base_plan.qty - qty_tp1
    assert base_plan.take_profit_2 is not None

    plan_tp1 = replace(
        base_plan,
        qty=qty_tp1,
        client_order_id=_append_client_order_suffix(base_plan.client_order_id, "-tp1"),
    )
    plan_tp2 = replace(
        base_plan,
        qty=qty_tp2,
        take_profit_price=base_plan.take_profit_2,
        client_order_id=_append_client_order_suffix(base_plan.client_order_id, "-tp2"),
    )
    return [plan_tp1, plan_tp2]


def build_order_plans(
    signal: TradeSignal,
    *,
    time_in_force: TimeInForce = "gtc",
    id_suffix: str | None = None,
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
    apply_critic_haircut: bool = False,
) -> list[BracketOrderPlan] | SkippedSignal:
    """Build 1 or 2 bracket order plans (optional TP1/TP2 split when qty >= 2 and TP2 > TP1)."""
    base_plan = build_order_plan(
        signal,
        time_in_force=time_in_force,
        id_suffix=id_suffix,
        apply_critic_haircut=apply_critic_haircut,
    )
    if isinstance(base_plan, SkippedSignal):
        return base_plan
    return split_order_plan(
        base_plan,
        split_tp2=split_tp2,
        tp1_partial_exit_pct=tp1_partial_exit_pct,
    )


def compute_whole_shares(
    position_size_eur: Decimal | None,
    limit_price: Decimal,
    *,
    shares: int | None = None,
    position_size_usd: Decimal | None = None,
    fx_usd_per_eur: Decimal | None = None,
) -> int:
    """Derive whole share quantity from explicit shares, USD sizing, FX-converted EUR, or legacy EUR."""
    if limit_price <= 0:
        return 0
    if shares is not None and shares >= 1:
        return shares
    if position_size_usd is not None and position_size_usd > 0:
        return int((position_size_usd / limit_price).to_integral_value(rounding=ROUND_FLOOR))
    if position_size_eur is not None and position_size_eur > 0:
        notional_usd = (
            position_size_eur * fx_usd_per_eur
            if (fx_usd_per_eur is not None and fx_usd_per_eur > 0)
            else position_size_eur
        )
        return int((notional_usd / limit_price).to_integral_value(rounding=ROUND_FLOOR))
    return 0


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


def _parse_signal_item(
    raw: Any,
    *,
    generated_at: str | None,
    default_fx_usd_per_eur: Decimal | None = None,
    default_account_size_eur: Decimal | None = None,
    include_ranking_score: bool = True,
) -> TradeSignal:
    if not isinstance(raw, dict):
        raise SignalParseError("Each Forseti signal item must be a JSON object.")

    ticker = _parse_ticker(raw.get("ticker"))
    status = _parse_status(raw.get("status"))
    decision = _parse_decision(raw.get("decision"), status=status)
    raw_trace = raw.get("trace")
    trace_payload: dict[str, Any] = raw_trace if isinstance(raw_trace, dict) else {}
    raw_synthesizer = trace_payload.get("synthesizer_effect") or raw.get("synthesizer_effect")
    synthesizer_payload: dict[str, Any] = raw_synthesizer if isinstance(raw_synthesizer, dict) else {}
    critic_raw = raw.get("critic_effect") or trace_payload.get("critic_effect")
    raw_ranking_score = (
        raw.get("ranking_score")
        if raw.get("ranking_score") is not None
        else raw.get("cross_sectional_score")
    )
    item_fx = _parse_payload_fx(raw)
    item_account_size = _parse_optional_decimal(raw.get("account_size_eur"), "account_size_eur")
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
        sector_tag=_optional_str(raw.get("sector_tag")),
        checklist_score=_parse_optional_int(raw.get("checklist_score")),
        debug_reason=_optional_str(raw.get("debug_reason")),
        critic_effect=_parse_critic_summary(critic_raw),
        fundamental_signal=_extract_overall_signal(raw.get("fundamental_agent_effect")),
        technical_signal=_extract_overall_signal(raw.get("technical_agent_effect")),
        synthesizer_fallback=_parse_optional_bool(synthesizer_payload.get("fallback_used")),
        synthesizer_decision_changed=_parse_optional_bool(synthesizer_payload.get("decision_changed")),
        synthesizer_proposed_decision=_optional_str(synthesizer_payload.get("proposed_decision")),
        estimated_cost_usd=_parse_lenient_decimal(trace_payload.get("estimated_cost_usd")),
        ranking_score=_parse_lenient_decimal(raw_ranking_score) if include_ranking_score else None,
        shares=_parse_optional_int(raw.get("shares")),
        position_size_usd=_parse_optional_decimal(raw.get("position_size_usd"), "position_size_usd"),
        fx_usd_per_eur=item_fx if item_fx is not None else default_fx_usd_per_eur,
        account_size_eur=item_account_size if item_account_size is not None else default_account_size_eur,
    )


def _parse_payload_fx(raw: dict[str, Any]) -> Decimal | None:
    if raw.get("fx_usd_per_eur") is not None:
        return _parse_optional_decimal(raw.get("fx_usd_per_eur"), "fx_usd_per_eur")
    if raw.get("fx_rate_eur_usd") is not None:
        return _parse_optional_decimal(raw.get("fx_rate_eur_usd"), "fx_rate_eur_usd")
    return None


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


def _parse_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _parse_optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _parse_lenient_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _extract_overall_signal(effect: Any) -> str | None:
    if not isinstance(effect, dict):
        return None
    return _optional_str(effect.get("overall_signal"))


def _parse_critic_summary(raw: Any) -> CriticSummary | None:
    if not isinstance(raw, dict):
        return None
    raw_penalty = raw.get("applied_confidence_penalty")
    if raw_penalty is None:
        penalty = Decimal("0")
    else:
        parsed_penalty = _parse_lenient_decimal(raw_penalty)
        penalty = parsed_penalty if parsed_penalty is not None else Decimal("NaN")
    raw_codes = raw.get("reason_codes")
    reason_codes = tuple(str(code) for code in raw_codes) if isinstance(raw_codes, list) else ()
    raw_counts = raw.get("objection_counts")
    objection_counts: dict[str, int] = (
        {
            str(k): v
            for k, v in raw_counts.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        if isinstance(raw_counts, Mapping)
        else {}
    )
    return CriticSummary(
        status=_optional_str(raw.get("status")),
        verdict=_optional_str(raw.get("verdict")),
        applied_confidence_penalty=penalty,
        decision_changed=bool(raw.get("decision_changed", False)),
        proposed_decision=_optional_str(raw.get("proposed_decision")),
        reason_codes=reason_codes,
        objection_counts=objection_counts,
    )


def _non_trade_skip_detail(signal: TradeSignal, decision_label: str) -> str:
    critic = signal.critic_effect
    if critic is not None and (critic.decision_changed or critic.blocks_auto_execute):
        return (
            f"Forseti decision is '{decision_label}' (Critic {critic.describe()}); "
            "only 'trade' opens a position."
        )
    if signal.synthesizer_decision_changed is True:
        critic_note = f"; Critic {critic.describe()}" if critic is not None else ""
        return (
            f"Forseti decision is '{decision_label}' "
            f"(downgraded by DecisionSynthesizer{critic_note}); "
            "only 'trade' opens a position."
        )
    if critic is not None and (critic.verdict or "").strip().lower() in SOFT_ACCEPT_VERDICTS:
        return (
            f"Forseti decision is '{decision_label}' "
            f"(Critic accepted: {critic.describe()}); "
            "only 'trade' opens a position."
        )
    return f"Forseti decision is '{decision_label}'; only 'trade' opens a position."


def _missing_trade_fields(signal: TradeSignal) -> list[str]:
    missing: list[str] = []
    if signal.entry_range is None:
        missing.append("entry_range")
    if signal.stop_loss is None:
        missing.append("stop_loss")
    if signal.take_profit is None:
        missing.append("take_profit")
    if signal.shares is None and signal.position_size_usd is None and signal.position_size_eur is None:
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


def _append_client_order_suffix(client_order_id: str, suffix: str) -> str:
    max_prefix_len = MAX_CLIENT_ORDER_ID_LENGTH - len(suffix)
    return f"{client_order_id[:max_prefix_len]}{suffix}"
