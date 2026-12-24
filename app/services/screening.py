from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from typing import Optional

from app.db.repository import get_latest_eur_usd, get_ranking_inputs_for_tickers, list_active_securities
from app.schemas.analyze import AnalyzeResponse
from app.schemas.screening import ScreeningItem, ScreeningResponse
from app.services import analyzer as analyzer_module
from app.services.analyzer import ENGINE_VERSION
from app.services.ranking import RankingCandidate, compute_cross_sectional_scores
from app.services.redaction import redact
from app.settings import get_settings

logger = logging.getLogger(__name__)

_DECISION_RANK = {"trade": 0, "watchlist": 1, "no_trade": 2}


def _to_screening_item(security, response: AnalyzeResponse, verbose: bool = False) -> ScreeningItem:
    return ScreeningItem(
        ticker=response.ticker,
        sector_tag=security.sector_tag.value if hasattr(security.sector_tag, "value") else str(security.sector_tag),
        status="ok",
        decision=response.decision,
        entry_range=response.entry_range,
        stop_loss=response.stop_loss,
        take_profit=response.take_profit,
        risk_reward=response.risk_reward,
        position_size_eur=response.position_size_eur,
        shares=response.shares,
        position_size_usd=response.position_size_usd,
        fx_usd_per_eur=response.fx_usd_per_eur,
        confidence=float(response.confidence),
        warnings=list(response.warnings),
        error=None,
        checklist_score=response.diagnosis.checklist_score if response.diagnosis else None,
        debug_reason=response.diagnosis.debug_reason if response.diagnosis else None,
        diagnosis=response.diagnosis if verbose else None,
        reasons=list(response.reasons) if verbose else None,
        time_stop_at=response.time_stop_at if verbose else None,
    )


def _to_error_item(security, exc: Exception) -> ScreeningItem:
    redacted_error = redact(str(exc))
    first_line = redacted_error.splitlines()[0] if redacted_error else type(exc).__name__
    return ScreeningItem(
        ticker=security.ticker,
        sector_tag=security.sector_tag.value if hasattr(security.sector_tag, "value") else str(security.sector_tag),
        status="error",
        decision=None,
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        confidence=None,
        warnings=[],
        error=redacted_error,
        debug_reason=f"error/{type(exc).__name__}: {first_line}",
    )


def _sort_key(item: ScreeningItem):
    if item.status == "error":
        return (1, 0, 0.0, 0.0, 0.0, item.ticker)
    if item.decision == "trade":
        return (
            0,
            _DECISION_RANK["trade"],
            -(item.ranking_score or 0.0),
            -(item.risk_reward or 0.0),
            -(item.confidence or 0.0),
            item.ticker,
        )
    return (
        0,
        _DECISION_RANK[item.decision],
        0.0,
        0.0,
        -(item.confidence or 0.0),
        item.ticker,
    )


def _apply_trade_ranking(
    items: list[ScreeningItem],
    *,
    as_of_date: date,
    engine=None,
) -> None:
    trade_items = [item for item in items if item.status == "ok" and item.decision == "trade"]
    if not trade_items:
        return

    if engine is not None:
        bars_by_ticker, features_by_ticker = get_ranking_inputs_for_tickers(
            [item.ticker for item in trade_items],
            as_of_date=as_of_date,
            engine=engine,
        )
    else:
        bars_by_ticker, features_by_ticker = {}, {}

    candidates = [
        RankingCandidate(
            ticker=item.ticker,
            risk_reward=item.risk_reward,
            confidence=item.confidence,
            checklist_score=item.checklist_score,
            bars=bars_by_ticker.get(item.ticker),
            sma_200=(
                features_by_ticker[item.ticker].sma_200
                if item.ticker in features_by_ticker
                else None
            ),
        )
        for item in trade_items
    ]
    ranked_by_ticker = compute_cross_sectional_scores(candidates)
    for item in trade_items:
        ranked = ranked_by_ticker.get(item.ticker)
        if ranked is not None:
            item.ranking_score = float(ranked.ranking_score)
            item.cross_sectional_rank = ranked.cross_sectional_rank


def _sort_items(items: list[ScreeningItem]) -> list[ScreeningItem]:
    return sorted(items, key=_sort_key)


def run_screening(
    engine=None,
    today: Optional[date] = None,
    verbose: bool = False,
    *,
    account_size_eur: Optional[float] = None,
    risk_percentage: Optional[float] = None,
    max_position_size_eur: Optional[float] = None,
) -> ScreeningResponse:
    if today is None:
        today = datetime.now(timezone.utc).date()

    started = time.perf_counter()
    securities = list_active_securities(engine=engine)
    analyze_kwargs: dict[str, float] = {}
    if account_size_eur is not None:
        analyze_kwargs["account_size_eur"] = account_size_eur
    if risk_percentage is not None:
        analyze_kwargs["risk_percentage"] = risk_percentage
    if max_position_size_eur is not None:
        analyze_kwargs["max_position_size_eur"] = max_position_size_eur

    items = []

    for security in securities:
        try:
            response = analyzer_module.analyze(
                security.ticker,
                engine=engine,
                today=today,
                **analyze_kwargs,
            )
            items.append(_to_screening_item(security, response, verbose=verbose))
        except Exception as exc:
            logger.exception("screening_ticker_failed", extra={"ticker": security.ticker})
            items.append(_to_error_item(security, exc))

    _apply_trade_ranking(items, as_of_date=today, engine=engine)
    ordered_items = _sort_items(items)
    trade_count = sum(1 for item in ordered_items if item.status == "ok" and item.decision == "trade")
    watchlist_count = sum(1 for item in ordered_items if item.status == "ok" and item.decision == "watchlist")
    no_trade_count = sum(1 for item in ordered_items if item.status == "ok" and item.decision == "no_trade")
    failed_count = sum(1 for item in ordered_items if item.status == "error")
    analyzed_count = len(ordered_items) - failed_count
    latest_eur_usd = get_latest_eur_usd(engine=engine, as_of_date=today)
    resolved_account_size_eur = (
        float(account_size_eur)
        if account_size_eur is not None
        else float(get_settings().ACCOUNT_CAPITAL_EUR)
    )

    response = ScreeningResponse(
        generated_at=datetime.now(timezone.utc),
        engine_version=ENGINE_VERSION,
        universe_size=len(securities),
        analyzed_count=analyzed_count,
        failed_count=failed_count,
        trade_count=trade_count,
        watchlist_count=watchlist_count,
        no_trade_count=no_trade_count,
        items=ordered_items,
        fx_usd_per_eur=float(latest_eur_usd) if latest_eur_usd is not None else None,
        account_size_eur=resolved_account_size_eur,
    )
    response.summary = {
        "total": len(ordered_items),
        "trade": trade_count,
        "watchlist": watchlist_count,
        "no_trade": no_trade_count,
        "errors": failed_count,
    }
    logger.info(
        "screening_completed",
        extra={
            "universe_size": len(securities),
            "analyzed_count": analyzed_count,
            "failed_count": failed_count,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )
    return response
