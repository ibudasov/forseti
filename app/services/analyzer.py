from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from typing import TYPE_CHECKING, List, Optional
from uuid import uuid4

from app.db.models import Recommendation
from app.db.repository import (
    get_latest_bars,
    get_latest_eur_usd,
    get_latest_fundamental,
    get_latest_macro_daily,
    get_latest_technical_feature,
    get_next_earnings_event,
    get_security,
    save_recommendation,
)
from app.services.checklist import (
    collect_checklist_missing_data,
    evaluate_checklist_with_diagnostics,
    has_short_term_uptrend,
)
from app.services.risk import RiskConfig, calculate_risk_levels, RiskDowngrade
from app.services.time_stop import calculate_time_stop_at
from app.services.vetoes import check_vetoes
from app.services.decision_diagnosis import (
    from_checklist,
    from_data_gate,
    from_risk_downgrade,
    from_unknown_security,
    from_veto,
)
from app.settings import get_settings

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse

logger = logging.getLogger(__name__)

# Frozen constants
ENGINE_VERSION = "v1.rules.1"
MIN_TICKER_LENGTH = 1
MAX_TICKER_LENGTH = 10
SAFE_TICKER_RE = re.compile(r"^[A-Z0-9.-]+$")
URL_HINTS = ("http://", "https://", "www.", "/", "?", "&", "=", ":")

# Decision thresholds
SCORE_TRADE_MIN = 8
SCORE_WATCHLIST_MIN = 5
CONFIDENCE_WARNING_PENALTY = Decimal("0.05")

# Data gate
STALE_PRICE_DATA_THRESHOLD_DAYS = 7
SMA_LONG = 200


def validate_and_normalize_ticker(ticker: str) -> str:
    """Validate and normalize a ticker symbol."""
    normalized = ticker.strip().upper()
    if not normalized:
        raise ValueError("Ticker must not be empty.")
    if any(marker in normalized for marker in URL_HINTS):
        raise ValueError("Ticker must be a ticker abbreviation, not a URL or reference.")
    if not (MIN_TICKER_LENGTH <= len(normalized) <= MAX_TICKER_LENGTH):
        raise ValueError("Ticker must be between 1 and 10 ticker-safe characters.")
    if normalized.isalpha() and len(normalized) > 5:
        raise ValueError("Ticker must be a ticker abbreviation, not a company description.")
    if not SAFE_TICKER_RE.fullmatch(normalized):
        raise ValueError("Ticker may contain only A-Z, 0-9, dot, and hyphen.")
    return normalized


def analyze_request(request: "AnalyzeRequest", engine: Optional["Engine"] = None) -> "AnalyzeResponse":
    """Main entry point for analysis request."""
    from fastapi import HTTPException

    normalized_ticker = validate_and_normalize_ticker(request.ticker)
    trace_id = str(uuid4())
    today = request.as_of_date or datetime.now(timezone.utc).date()

    logger.info(
        "analyze_request_received",
        extra={"trace_id": trace_id, "ticker": normalized_ticker},
    )

    # Check if ticker exists
    security = get_security(normalized_ticker, engine=engine)
    if security is None:
        raise HTTPException(status_code=404, detail=f"ticker_not_found: {normalized_ticker}")

    response = analyze(
        normalized_ticker,
        engine=engine,
        today=today,
        account_size_eur=request.account_size_eur,
        risk_percentage=request.risk_percentage,
        max_position_size_eur=request.max_position_size_eur,
    )

    # Persist recommendation
    try:
        recommendation = _to_recommendation(security.id, response, today, request=request)
        save_recommendation(recommendation, engine=engine)
        logger.info(
            "recommendation_persisted",
            extra={
                "trace_id": trace_id,
                "ticker": normalized_ticker,
                "decision": response.decision,
            },
        )
    except Exception:
        logger.exception(
            "recommendation_persistence_failed",
            extra={"trace_id": trace_id, "ticker": normalized_ticker},
        )

    # Add trace info
    response.trace_id = trace_id
    logger.info("analyze_completed", extra={"trace_id": trace_id, "ticker": normalized_ticker})
    return response


def analyze(
    symbol: str,
    engine: Optional["Engine"] = None,
    today: Optional[date] = None,
    *,
    account_size_eur: Optional[float] = None,
    risk_percentage: Optional[float] = None,
    max_position_size_eur: Optional[float] = None,
) -> "AnalyzeResponse":
    """
    6-step evaluation pipeline:
    Step 0: Data gate (freshness/completeness)
    Step 1: Hard vetoes
    Step 2: Checklist scoring
    Step 3: Decision thresholds
    Step 4: Risk math (if trade)
    Step 5: Confidence and warnings
    """
    from app.schemas.analyze import AnalyzeResponse

    if today is None:
        today = datetime.now(timezone.utc).date()

    # Step 0: Data gate
    security = get_security(symbol, engine=engine)
    if security is None:
        return AnalyzeResponse(
            ticker=symbol,
            decision="no_trade",
            entry_range=None,
            stop_loss=None,
            take_profit=None,
            risk_reward=None,
            position_size_eur=None,
            confidence=0.0,
            reasons=[],
            warnings=[],
            engine_version=ENGINE_VERSION,
            trace_id="",
            diagnosis=from_unknown_security(symbol),
        )

    gates = _evaluate_data_gate(symbol, security, today, engine)
    decision = gates["initial_decision"]
    gate_warnings = gates["warnings"]
    bars = gates["bars"]

    if decision != "trade":
        # Already decided by gate
        confidence = _calculate_confidence(0, gate_warnings)
        return AnalyzeResponse(
            ticker=symbol,
            decision=decision,
            entry_range=None,
            stop_loss=None,
            take_profit=None,
            risk_reward=None,
            position_size_eur=None,
            confidence=float(confidence),
            reasons=gates.get("gate_reasons", []),
            warnings=gate_warnings,
            engine_version=ENGINE_VERSION,
            trace_id="",
            diagnosis=from_data_gate(
                gates["gate_reasons"],
                gate_warnings,
                gates.get("rule_id"),
                extra_missing_data=gates.get("extra_missing_data", ()),
            ),
        )

    # Get all required data for evaluation
    latest_bar = bars[-1] if bars else None
    technical_feature = get_latest_technical_feature(symbol, engine=engine, as_of_date=today)
    fundamental = get_latest_fundamental(symbol, engine=engine, as_of_date=today)
    vix_row = get_latest_macro_daily(engine=engine, as_of_date=today)
    next_earnings = get_next_earnings_event(symbol, on_or_after=today, engine=engine)

    vix_close = Decimal(str(vix_row.vix)) if vix_row and vix_row.vix is not None else None

    # Step 1: Hard vetoes
    veto = check_vetoes(
        rsi=technical_feature.rsi_14 if technical_feature else None,
        latest_bar=latest_bar,
        vix_close=vix_close,
        next_earnings=next_earnings,
        sma_200=technical_feature.sma_200 if technical_feature else None,
        today=today,
    )

    if veto:
        return _veto_response(
            symbol=symbol,
            veto=veto,
            latest_bar=latest_bar,
            technical_feature=technical_feature,
            fundamental=fundamental,
            vix_close=vix_close,
            gate_warnings=gate_warnings,
            gate_extra_missing=gates.get("extra_missing_data", ()),
        )

    currency = getattr(security, "currency", "USD") or "USD"

    return _evaluate_trade(
        symbol=symbol,
        bars=bars,
        latest_bar=latest_bar,
        technical_feature=technical_feature,
        fundamental=fundamental,
        vix_close=vix_close,
        gate_warnings=gate_warnings,
        recommendation_date=today,
        gate_extra_missing=gates.get("extra_missing_data", ()),
        currency=currency,
        engine=engine,
        account_size_eur=account_size_eur,
        risk_percentage=risk_percentage,
        max_position_size_eur=max_position_size_eur,
    )


def _veto_response(
    *,
    symbol: str,
    veto,
    latest_bar,
    technical_feature,
    fundamental,
    vix_close,
    gate_warnings: list[str],
    gate_extra_missing: list[str] | tuple[str, ...],
) -> "AnalyzeResponse":
    from app.schemas.analyze import AnalyzeResponse

    decision = "watchlist" if veto.rule_id == "earnings_too_close" else "no_trade"
    confidence = _calculate_confidence(0, gate_warnings)
    checklist_missing = collect_checklist_missing_data(
        latest_bar=latest_bar,
        fundamental=fundamental,
        technical_feature=technical_feature,
        vix_close=vix_close,
    )
    extra_missing = [*gate_extra_missing, *checklist_missing]
    return AnalyzeResponse(
        ticker=symbol,
        decision=decision,
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        confidence=float(confidence),
        reasons=[f"{veto.rule_id}: {veto.detail}"],
        warnings=gate_warnings,
        engine_version=ENGINE_VERSION,
        trace_id="",
        diagnosis=from_veto(
            veto,
            warnings=gate_warnings,
            extra_missing_data=extra_missing,
        ),
    )


def _evaluate_trade(
    symbol,
    bars,
    latest_bar,
    technical_feature,
    fundamental,
    vix_close,
    gate_warnings,
    recommendation_date,
    gate_extra_missing=(),
    *,
    currency: str = "USD",
    engine=None,
    account_size_eur: Optional[float] = None,
    risk_percentage: Optional[float] = None,
    max_position_size_eur: Optional[float] = None,
):
    from app.schemas.analyze import AnalyzeResponse

    # Step 2: Checklist scoring
    score, checklist_results, checklist_missing = evaluate_checklist_with_diagnostics(
        latest_bar=latest_bar,
        fundamental=fundamental,
        technical_feature=technical_feature,
        vix_close=vix_close,
    )
    extra_missing = [*gate_extra_missing, *checklist_missing]

    has_uptrend = has_short_term_uptrend(checklist_results)
    warnings = list(gate_warnings)
    decision = _decision_for_score(score, warnings, checklist_results)
    decision, risk_levels, risk_downgrade = _risk_decision(
        decision,
        latest_bar,
        bars,
        currency=currency,
        engine=engine,
        recommendation_date=recommendation_date,
        account_size_eur=account_size_eur,
        risk_percentage=risk_percentage,
        max_position_size_eur=max_position_size_eur,
    )
    if risk_downgrade and risk_downgrade.reason == "missing_fx_rate" and "missing_fx_rate" not in warnings:
        warnings.append("missing_fx_rate")

    diagnosis = (
        from_risk_downgrade(
            risk_downgrade,
            warnings=warnings,
            checklist_score=score,
            extra_missing_data=extra_missing,
        )
        if risk_downgrade
        else from_checklist(
            score,
            checklist_results,
            warnings,
            extra_missing_data=extra_missing,
            below_sma50=not has_uptrend,
        )
    )

    reasons = _build_trade_reasons(
        checklist_results,
        score=score,
        has_uptrend=has_uptrend,
        risk_downgrade=risk_downgrade,
    )

    # Step 5: Confidence
    confidence = _calculate_confidence(score, warnings)

    entry_range = None
    stop_loss = None
    take_profit = None
    risk_reward = None
    position_size_eur = None
    shares = None
    position_size_usd = None
    fx_usd_per_eur = None
    resolved_account_size_eur = None
    time_stop_at = None

    if decision == "trade" and risk_levels:
        entry_range = (float(risk_levels.entry_low), float(risk_levels.entry_high))
        stop_loss = float(risk_levels.stop_loss)
        take_profit = (float(risk_levels.take_profit_1), float(risk_levels.take_profit_2))
        risk_reward = float(risk_levels.risk_reward)
        position_size_eur = float(risk_levels.position_size_eur)
        shares = risk_levels.shares
        position_size_usd = (
            float(risk_levels.position_size_usd)
            if risk_levels.position_size_usd is not None
            else None
        )
        fx_usd_per_eur = float(risk_levels.fx_usd_per_eur)
        resolved_account_size_eur = float(_resolved_account_capital_eur(account_size_eur))
        time_stop_at = calculate_time_stop_at(recommendation_date)

    return AnalyzeResponse(
        ticker=symbol,
        decision=decision,
        time_stop_at=time_stop_at,
        entry_range=entry_range,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=risk_reward,
        position_size_eur=position_size_eur,
        shares=shares,
        position_size_usd=position_size_usd,
        fx_usd_per_eur=fx_usd_per_eur,
        account_size_eur=resolved_account_size_eur,
        confidence=float(confidence),
        reasons=reasons,
        warnings=warnings,
        engine_version=ENGINE_VERSION,
        trace_id="",
        diagnosis=diagnosis,
    )


def _build_trade_reasons(
    checklist_results,
    *,
    score: int,
    has_uptrend: bool,
    risk_downgrade,
) -> list[str]:
    reasons = [f"{check.rule_id}: {check.detail}" for check in checklist_results]
    if score >= SCORE_TRADE_MIN and not has_uptrend:
        reasons.append("below_sma50: close <= sma_50 or missing (capped at watchlist)")
    if risk_downgrade:
        reasons.append(f"{risk_downgrade.reason}: {risk_downgrade.detail}")
    return reasons


def _decision_for_score(score, gate_warnings, checklist_results=()):
    if score < SCORE_WATCHLIST_MIN:
        return "no_trade"
    if score < SCORE_TRADE_MIN:
        return "watchlist"

    has_trade_cap = (
        "stale_price_data" in gate_warnings
        or "no_fundamentals" in gate_warnings
        or not has_short_term_uptrend(checklist_results)
    )
    return "watchlist" if has_trade_cap else "trade"


def _resolved_account_capital_eur(
    account_size_eur: Optional[float],
    settings=None,
) -> Decimal:
    resolved_settings = settings or get_settings()
    raw = account_size_eur if account_size_eur is not None else resolved_settings.ACCOUNT_CAPITAL_EUR
    return Decimal(str(raw))


def _risk_decision(
    decision,
    latest_bar,
    bars,
    *,
    currency: str = "USD",
    engine=None,
    recommendation_date: Optional[date] = None,
    account_size_eur: Optional[float] = None,
    risk_percentage: Optional[float] = None,
    max_position_size_eur: Optional[float] = None,
):
    if decision != "trade" or latest_bar is None or not bars:
        return decision, None, None

    settings = get_settings()
    resolved_capital = _resolved_account_capital_eur(account_size_eur, settings=settings)
    resolved_risk_pct = Decimal(
        str(risk_percentage if risk_percentage is not None else settings.RISK_PER_TRADE_PCT)
    )
    raw_max_pos = (
        max_position_size_eur
        if max_position_size_eur is not None
        else getattr(settings, "MAX_POSITION_SIZE_EUR", None)
    )
    resolved_max_pos = Decimal(str(raw_max_pos)) if raw_max_pos is not None else None
    raw_phase1_cap = getattr(settings, "PHASE1_MAX_RISK_EUR", 1000.0)
    resolved_max_risk = Decimal(str(raw_phase1_cap)) if raw_phase1_cap is not None else None

    normalized_currency = (currency or "USD").strip().upper()
    eur_usd = (
        Decimal("1.0")
        if normalized_currency == "EUR"
        else get_latest_eur_usd(engine=engine, as_of_date=recommendation_date)
    )

    risk_config = RiskConfig(
        capital_eur=resolved_capital,
        risk_per_trade_pct=resolved_risk_pct,
        max_position_size_eur=resolved_max_pos,
        max_risk_per_trade_eur=resolved_max_risk,
        currency=normalized_currency,
        eur_usd=eur_usd,
        tp1_policy=getattr(settings, "TP1_POLICY", "r_multiple"),
        tp1_r_multiple=Decimal(str(getattr(settings, "TP1_R_MULTIPLE", 1.5))),
        tp2_r_multiple=Decimal(str(getattr(settings, "TP2_R_MULTIPLE", 2.0))),
        risk_reward_min=Decimal(str(getattr(settings, "RISK_REWARD_MIN", 1.5))),
    )
    result = calculate_risk_levels(bars, risk_config)
    if isinstance(result, RiskDowngrade):
        return "watchlist", None, result
    return decision, result, None


def _check_earnings_gate(
    symbol: str,
    today: date,
    engine,
    warnings: list[str],
    extra_missing_data: list[str],
) -> None:
    next_earnings = get_next_earnings_event(symbol, on_or_after=today, engine=engine)
    if next_earnings is not None:
        return
    warnings.append("no_earnings_data")
    if get_next_earnings_event(symbol, on_or_after=date.min, engine=engine) is not None:
        extra_missing_data.append("no_upcoming_earnings")


def _evaluate_data_gate(
    symbol: str,
    security,
    today: date,
    engine,
) -> dict:
    """
    Step 0: Data gate.
    Returns dict with initial_decision, warnings, bars, gate_reasons, and extra_missing_data.
    """
    warnings: list[str] = []
    gate_reasons: list[str] = []
    extra_missing_data: list[str] = []

    if not security.is_active:
        warnings.append("security_inactive")
        return {
            "initial_decision": "no_trade",
            "warnings": warnings,
            "bars": [],
            "gate_reasons": ["security_inactive: security is inactive"],
            "rule_id": "security_inactive",
            "extra_missing_data": extra_missing_data,
        }

    # Get latest bars
    bars = list(reversed(get_latest_bars(symbol, 250, engine=engine, as_of_date=today)))
    if not bars:
        warnings.append("no_price_data")
        return {
            "initial_decision": "no_trade",
            "warnings": warnings,
            "bars": [],
            "gate_reasons": ["no_price_data: no price data available"],
            "rule_id": "no_price_data",
            "extra_missing_data": extra_missing_data,
        }

    # Check for insufficient bars for SMA_LONG
    if len(bars) < SMA_LONG:
        warnings.append("insufficient_price_data")
        return {
            "initial_decision": "watchlist",
            "warnings": warnings,
            "bars": bars,
            "gate_reasons": ["insufficient_price_data: fewer than 200 price bars available"],
            "rule_id": "insufficient_price_data",
            "extra_missing_data": extra_missing_data,
        }

    latest_bar = bars[-1]
    bars_age_days = (today - latest_bar.bar_date).days

    if bars_age_days > STALE_PRICE_DATA_THRESHOLD_DAYS:
        warnings.append("stale_price_data")

    # Check for technical features
    technical_feature = get_latest_technical_feature(symbol, engine=engine, as_of_date=today)
    if technical_feature is None:
        warnings.append("no_technical_features")

    # Check for fundamentals
    fundamental = get_latest_fundamental(symbol, engine=engine, as_of_date=today)
    if fundamental is None:
        warnings.append("no_fundamentals")

    # Check for earnings data
    _check_earnings_gate(symbol, today, engine, warnings, extra_missing_data)

    return {
        "initial_decision": "trade",  # will be refined further
        "warnings": warnings,
        "bars": bars,
        "gate_reasons": gate_reasons,
        "rule_id": None,
        "extra_missing_data": extra_missing_data,
    }


def _calculate_confidence(score: int, warnings: List[str]) -> Decimal:
    """
    Calculate confidence as clamp(score / 11 - 0.05 * len(warnings), 0.0, 1.0).
    """
    confidence = Decimal(score) / Decimal(11) - (CONFIDENCE_WARNING_PENALTY * len(warnings))
    confidence = max(Decimal("0"), min(Decimal("1"), confidence))
    return confidence.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _to_recommendation(
    security_id: int,
    response: "AnalyzeResponse",
    today: date,
    *,
    request: Optional["AnalyzeRequest"] = None,
) -> Recommendation:
    """Convert response to Recommendation model for persistence."""
    entry_range = response.entry_range or (None, None)
    take_profit = response.take_profit or (None, None)
    settings = get_settings()
    resolved_account_size = (
        request.account_size_eur
        if request is not None and request.account_size_eur is not None
        else getattr(settings, "ACCOUNT_CAPITAL_EUR", None)
    )
    resolved_risk_pct = (
        request.risk_percentage
        if request is not None and request.risk_percentage is not None
        else getattr(settings, "RISK_PER_TRADE_PCT", None)
    )
    resolved_max_position = (
        request.max_position_size_eur
        if request is not None and request.max_position_size_eur is not None
        else getattr(settings, "MAX_POSITION_SIZE_EUR", None)
    )

    return Recommendation(
        security_id=security_id,
        created_at=datetime.now(timezone.utc),
        decision=response.decision,
        entry_low=Decimal(str(entry_range[0])) if entry_range[0] is not None else None,
        entry_high=Decimal(str(entry_range[1])) if entry_range[1] is not None else None,
        stop_loss=Decimal(str(response.stop_loss)) if response.stop_loss is not None else None,
        take_profit_1=Decimal(str(take_profit[0])) if take_profit[0] is not None else None,
        take_profit_2=Decimal(str(take_profit[1])) if take_profit[1] is not None else None,
        risk_reward=Decimal(str(response.risk_reward)) if response.risk_reward is not None else None,
        position_size=(
            Decimal(str(response.position_size_eur))
            if response.position_size_eur is not None
            else None
        ),
        confidence=Decimal(str(response.confidence)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP),
        reasons=response.reasons,
        warnings=response.warnings,
        full_payload={
            "trace_id": response.trace_id,
            "ticker": response.ticker,
            "engine_version": ENGINE_VERSION,
            "decision": response.decision,
            "time_stop_at": response.time_stop_at.isoformat() if response.time_stop_at else None,
            "shares": response.shares,
            "position_size_usd": response.position_size_usd,
            "fx_usd_per_eur": response.fx_usd_per_eur,
            "account_size_eur": resolved_account_size,
            "risk_percentage": resolved_risk_pct,
            "max_position_size_eur": resolved_max_position,
        },
        engine_version=ENGINE_VERSION,
    )
