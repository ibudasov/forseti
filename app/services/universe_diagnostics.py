from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import sqlalchemy as sa
from sqlalchemy import func
from sqlmodel import Session, col, select

from app.db.models import (
    DocumentChunk,
    EarningsEvent,
    Fundamental,
    FundamentalObservation,
    PriceBar,
    Security,
    TechnicalFeature,
)
from app.db.repository import get_latest_macro_daily, list_active_securities
from app.db.session import get_session
from app.schemas.diagnostics import (
    UniverseCoverage,
    UniverseDiagnosticsItem,
    UniverseDiagnosticsResponse,
)
from app.services.analyzer import ENGINE_VERSION, analyze
from app.services.redaction import redact
from app.services.fundamental_pit import (
    FISCAL_PERIOD_PRIORITY,
    PROJECTED_FUNDAMENTAL_METRICS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SecurityCoverage:
    price_bar_count: int = 0
    latest_bar_date: date | None = None
    technical_as_of: date | None = None
    fundamental_as_of: date | None = None
    earnings_count: int = 0
    next_earnings_date: date | None = None
    document_count: int = 0


@dataclass(frozen=True)
class _PreloadedCoverage:
    price_bars: dict[int, tuple[int, date | None]]
    technical_as_of: dict[int, date]
    fundamental_as_of: dict[int, date | None]
    earnings_stats: dict[int, tuple[int, date | None]]
    document_counts: dict[str, int]


def _sector(security: Security) -> str:
    return security.sector_tag.value if hasattr(security.sector_tag, "value") else str(security.sector_tag)


def _normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def _load_price_bar_stats(
    session: Session,
    security_ids: list[int],
) -> dict[int, tuple[int, date | None]]:
    if not security_ids:
        return {}
    stmt = (
        select(
            col(PriceBar.security_id),
            func.count(),
            func.max(col(PriceBar.bar_date)),
        )
        .where(col(PriceBar.security_id).in_(security_ids))
        .group_by(col(PriceBar.security_id))
    )
    return {
        security_id: (int(bar_count), latest_date)
        for security_id, bar_count, latest_date in session.exec(stmt).all()
    }


def _load_technical_as_of(
    session: Session,
    security_ids: list[int],
) -> dict[int, date]:
    if not security_ids:
        return {}
    stmt = (
        select(
            col(TechnicalFeature.security_id),
            func.max(col(TechnicalFeature.as_of_date)),
        )
        .where(col(TechnicalFeature.security_id).in_(security_ids))
        .group_by(col(TechnicalFeature.security_id))
    )
    return {
        security_id: latest_date
        for security_id, latest_date in session.exec(stmt).all()
        if latest_date is not None
    }


def _load_fundamental_as_of(
    session: Session,
    security_ids: list[int],
) -> dict[int, date | None]:
    if not security_ids:
        return {}
    obs_stmt = (
        select(
            col(FundamentalObservation.security_id),
            col(FundamentalObservation.period_end),
            col(FundamentalObservation.fiscal_period),
        )
        .where(col(FundamentalObservation.security_id).in_(security_ids))
        .where(col(FundamentalObservation.metric_name).in_(sorted(PROJECTED_FUNDAMENTAL_METRICS)))
        .distinct()
    )
    observed_security_ids: set[int] = set()
    best_obs_period: dict[int, tuple[date, int]] = {}
    for security_id, period_end, fiscal_period in session.exec(obs_stmt).all():
        observed_security_ids.add(security_id)
        priority = FISCAL_PERIOD_PRIORITY.get(fiscal_period)
        if priority is None:
            continue
        candidate = (period_end, priority)
        current = best_obs_period.get(security_id)
        if current is None or candidate > current:
            best_obs_period[security_id] = candidate

    fund_stmt = (
        select(
            col(Fundamental.security_id),
            func.max(col(Fundamental.as_of_date)),
        )
        .where(col(Fundamental.security_id).in_(security_ids))
        .group_by(col(Fundamental.security_id))
    )
    fallback_as_of = {
        security_id: latest_date
        for security_id, latest_date in session.exec(fund_stmt).all()
        if latest_date is not None
    }

    result: dict[int, date | None] = {}
    for security_id in security_ids:
        if security_id in observed_security_ids:
            best = best_obs_period.get(security_id)
            result[security_id] = best[0] if best is not None else None
        else:
            result[security_id] = fallback_as_of.get(security_id)
    return result


def _load_earnings_stats(
    session: Session,
    security_ids: list[int],
    today: date,
) -> dict[int, tuple[int, date | None]]:
    if not security_ids:
        return {}
    next_report_expr = func.min(
        sa.case(
            (col(EarningsEvent.report_date) >= today, col(EarningsEvent.report_date)),
            else_=None,
        )
    )
    stmt = (
        select(
            col(EarningsEvent.security_id),
            func.count(),
            next_report_expr,
        )
        .where(col(EarningsEvent.security_id).in_(security_ids))
        .group_by(col(EarningsEvent.security_id))
    )
    return {
        security_id: (int(event_count), next_date)
        for security_id, event_count, next_date in session.exec(stmt).all()
    }


def _load_document_chunk_counts(
    session: Session,
    tickers: list[str],
) -> dict[str, int]:
    normalized_tickers = sorted({_normalize_ticker(ticker) for ticker in tickers if ticker.strip()})
    if not normalized_tickers:
        return {}
    stmt = (
        select(col(DocumentChunk.ticker), func.count())
        .where(col(DocumentChunk.ticker).in_(normalized_tickers))
        .group_by(col(DocumentChunk.ticker))
    )
    return {
        ticker: int(chunk_count)
        for ticker, chunk_count in session.exec(stmt).all()
    }


def _preload_coverage(
    engine: Any,
    securities: list[Security],
    today: date,
) -> _PreloadedCoverage:
    security_ids = [security.id for security in securities if security.id is not None]
    tickers = [security.ticker for security in securities]
    if not security_ids and not tickers:
        return _PreloadedCoverage(
            price_bars={},
            technical_as_of={},
            fundamental_as_of={},
            earnings_stats={},
            document_counts={},
        )
    with get_session(engine) as session:
        return _PreloadedCoverage(
            price_bars=_load_price_bar_stats(session, security_ids),
            technical_as_of=_load_technical_as_of(session, security_ids),
            fundamental_as_of=_load_fundamental_as_of(session, security_ids),
            earnings_stats=_load_earnings_stats(session, security_ids, today),
            document_counts=_load_document_chunk_counts(session, tickers),
        )


def _coverage_for_security(
    security: Security,
    preloaded: _PreloadedCoverage,
) -> _SecurityCoverage:
    document_count = preloaded.document_counts.get(_normalize_ticker(security.ticker), 0)
    if security.id is None:
        return _SecurityCoverage(document_count=document_count)
    price_bar_count, latest_bar_date = preloaded.price_bars.get(security.id, (0, None))
    earnings_count, next_earnings_date = preloaded.earnings_stats.get(security.id, (0, None))
    return _SecurityCoverage(
        price_bar_count=price_bar_count,
        latest_bar_date=latest_bar_date,
        technical_as_of=preloaded.technical_as_of.get(security.id),
        fundamental_as_of=preloaded.fundamental_as_of.get(security.id),
        earnings_count=earnings_count,
        next_earnings_date=next_earnings_date,
        document_count=document_count,
    )


def _build_diagnostics_item(
    security: Security,
    today: date,
    sec_cov: _SecurityCoverage,
    *,
    decision: str,
    checklist_score: int | None,
    debug_reason: str,
) -> UniverseDiagnosticsItem:
    return UniverseDiagnosticsItem(
        ticker=security.ticker,
        sector_tag=_sector(security),
        price_bar_count=sec_cov.price_bar_count,
        latest_bar_date=sec_cov.latest_bar_date,
        price_age_days=(today - sec_cov.latest_bar_date).days if sec_cov.latest_bar_date else None,
        has_technical_features=sec_cov.technical_as_of is not None,
        technical_as_of=sec_cov.technical_as_of,
        has_fundamentals=sec_cov.fundamental_as_of is not None,
        fundamental_as_of=sec_cov.fundamental_as_of,
        earnings_event_count=sec_cov.earnings_count,
        next_earnings_date=sec_cov.next_earnings_date,
        document_chunk_count=sec_cov.document_count,
        decision=decision,
        checklist_score=checklist_score,
        debug_reason=debug_reason,
    )


def build_universe_diagnostics(engine=None, today: date | None = None) -> UniverseDiagnosticsResponse:
    today = today or datetime.now(timezone.utc).date()
    started = time.perf_counter()
    securities = list_active_securities(engine=engine)
    coverage = UniverseCoverage()
    blocked_by: dict[str, Counter[str]] = defaultdict(Counter)
    items: list[UniverseDiagnosticsItem] = []
    macro = get_latest_macro_daily(engine=engine)
    preloaded = _preload_coverage(engine, securities, today)

    for security in securities:
        sec_cov = _coverage_for_security(security, preloaded)
        coverage.tickers_with_price_bars += sec_cov.price_bar_count > 0
        coverage.tickers_with_200_bars += sec_cov.price_bar_count >= 200
        coverage.tickers_with_technical_features += sec_cov.technical_as_of is not None
        coverage.tickers_with_fundamentals += sec_cov.fundamental_as_of is not None
        coverage.tickers_with_earnings_events += sec_cov.earnings_count > 0
        coverage.tickers_with_document_chunks += sec_cov.document_count > 0

        try:
            response = analyze(security.ticker, engine=engine, today=today)
        except Exception as exc:
            logger.exception("universe_diagnostics_ticker_failed", extra={"ticker": security.ticker})
            blocked_by["errors"]["count"] += 1
            redacted_msg = redact(str(exc))
            first_line = redacted_msg.splitlines()[0] if redacted_msg else type(exc).__name__
            items.append(
                _build_diagnostics_item(
                    security,
                    today,
                    sec_cov,
                    decision="error",
                    checklist_score=None,
                    debug_reason=f"error/{type(exc).__name__}: {first_line}",
                )
            )
            continue

        diagnosis = response.diagnosis
        if response.decision == "trade":
            blocked_by["passed"]["count"] += 1
        elif diagnosis is not None:
            stage_counts = blocked_by.setdefault(diagnosis.stage, Counter())
            assert isinstance(stage_counts, Counter)
            stage_counts[diagnosis.rule_id] += 1

        items.append(
            _build_diagnostics_item(
                security,
                today,
                sec_cov,
                decision=response.decision,
                checklist_score=diagnosis.checklist_score if diagnosis else None,
                debug_reason=(
                    diagnosis.debug_reason
                    if diagnosis
                    else "error/DiagnosisMissing: analyzer returned no diagnosis"
                ),
            )
        )

    coverage.latest_macro_daily_date = macro.obs_date if macro else None
    blocked_by_payload: dict[str, Any] = {
        stage: (counts["count"] if stage in {"errors", "passed"} else dict(counts))
        for stage, counts in blocked_by.items()
    }
    blocked_by_payload.setdefault("data_gate", {})
    blocked_by_payload.setdefault("hard_veto", {})
    blocked_by_payload.setdefault("checklist", {})
    blocked_by_payload.setdefault("risk_math", {})
    blocked_by_payload.setdefault("passed", 0)
    response = UniverseDiagnosticsResponse(
        generated_at=datetime.now(timezone.utc),
        engine_version=ENGINE_VERSION,
        universe_size=len(securities),
        coverage=coverage,
        blocked_by=blocked_by_payload,
        items=items,
    )
    logger.info(
        "universe_diagnostics_completed",
        extra={"universe_size": len(securities), "duration_ms": round((time.perf_counter() - started) * 1000, 3)},
    )
    return response
