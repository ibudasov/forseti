from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Optional, Sequence

import sqlalchemy as sa
from sqlalchemy.engine import Engine
from sqlmodel import Session, select

from app.db.models import (
    EarningsEvent,
    Fundamental,
    FundamentalObservation,
    MacroDaily,
    PriceBar,
    Security,
    TechnicalFeature,
)
from app.db.repository import _authoritative_observations
from app.db.session import get_engine, get_session
from app.ingestion.features import (
    SMA_LONG,
    SMA_SHORT,
    compute_rsi,
    compute_sma,
    compute_volume_trend,
)
from app.services.fundamental_pit import (
    PROJECTED_FUNDAMENTAL_METRICS,
    effective_filed_at,
    filter_observations_as_of,
    project_point_in_time_fundamental,
)

LOOKBACK_BAR_LIMIT = 250
_PROJECTED_FIELD_TO_METRIC: tuple[tuple[str, str], ...] = (
    ("revenue_growth", "revenue_growth_yoy"),
    ("fcf", "free_cash_flow"),
    ("debt_to_equity", "debt_to_equity"),
    ("eps_trend", "diluted_eps_growth_delta"),
    ("margins", "net_margin"),
)


class UnknownTickerError(LookupError):
    """Raised when a requested ticker does not exist in the security master."""

    def __init__(self, ticker: str) -> None:
        self.ticker = ticker
        super().__init__(f"ticker_not_found: {ticker}")


@dataclass(frozen=True)
class TickerMarketData:
    """Point-in-time historical series container for a single security."""

    ticker: str
    sector_tag: str
    is_active: bool
    bars: tuple[PriceBar, ...]
    bar_dates: tuple[date, ...]
    bar_by_date: dict[date, PriceBar]
    stored_features_by_date: dict[date, TechnicalFeature]
    earnings_dates: tuple[date, ...]
    earnings_by_date: dict[date, EarningsEvent]
    has_projected_observations: bool
    fundamental_observations: tuple[FundamentalObservation, ...]
    fundamentals: tuple[Fundamental, ...]
    fundamental_dates: tuple[date, ...]
    bar_closes: tuple[Decimal, ...] = ()
    bar_volumes: tuple[int, ...] = ()
    pit_breakpoint_dates: tuple[date, ...] = ()
    pit_projected_fundamentals: tuple[Optional[Fundamental], ...] = ()
    pit_precomputed: bool = False


@dataclass(frozen=True)
class BacktestDataset:
    """Complete point-in-time dataset for single-ticker or portfolio walk-forward simulation."""

    start_date: date
    as_of_date: date
    tickers: dict[str, TickerMarketData]
    macro_dates: tuple[date, ...]
    macro_vix_by_date: dict[date, Optional[Decimal]]
    sessions: tuple[date, ...]


def bars_up_to(
    data: TickerMarketData,
    as_of_date: date,
    limit: int = LOOKBACK_BAR_LIMIT,
) -> list[PriceBar]:
    """Return up to `limit` ascending PriceBars with bar_date <= as_of_date."""
    end_idx = bisect_right(data.bar_dates, as_of_date)
    start_idx = max(0, end_idx - limit)
    return list(data.bars[start_idx:end_idx])


def _extract_closes_and_volumes(
    data: TickerMarketData,
    bars: Sequence[PriceBar],
) -> tuple[list[Decimal], list[int]]:
    bar_count = len(bars)
    if len(data.bar_closes) == len(data.bars) and len(data.bar_volumes) == len(data.bars):
        end_idx = bisect_right(data.bar_dates, bars[-1].bar_date)
        start_idx = end_idx - bar_count
        if (
            start_idx >= 0
            and data.bars[start_idx] is bars[0]
            and data.bars[end_idx - 1] is bars[-1]
        ):
            return (
                list(data.bar_closes[start_idx:end_idx]),
                list(data.bar_volumes[start_idx:end_idx]),
            )
    return (
        [Decimal(str(bar.close)) for bar in bars],
        [int(bar.volume) for bar in bars],
    )


def resolve_technical_feature(
    data: TickerMarketData,
    bars: Sequence[PriceBar],
    as_of_date: date,
) -> Optional[TechnicalFeature]:
    """Return stored TechnicalFeature for `as_of_date == t`, else compute deterministically."""
    stored = data.stored_features_by_date.get(as_of_date)
    if stored is not None:
        return stored
    if not bars:
        return None
    closes, volumes = _extract_closes_and_volumes(data, bars)
    return TechnicalFeature(
        security_id=bars[-1].security_id,
        as_of_date=as_of_date,
        rsi_14=compute_rsi(closes),
        sma_50=compute_sma(closes, SMA_SHORT),
        sma_200=compute_sma(closes, SMA_LONG),
        volume_trend=compute_volume_trend(volumes),
    )


def _project_pit_at_date(
    observations: tuple[FundamentalObservation, ...],
    fundamentals: tuple[Fundamental, ...],
    as_of_date: date,
) -> Optional[Fundamental]:
    eligible = filter_observations_as_of(observations, as_of_date)
    authoritative = _authoritative_observations(eligible)
    resolved = project_point_in_time_fundamental(authoritative)
    if resolved is None:
        return None
    return _backfill_unobserved_fields_from_rows(observations, fundamentals, resolved)


def resolve_fundamental_as_of(
    data: TickerMarketData,
    as_of_date: date,
) -> Optional[Fundamental]:
    """Resolve PIT Fundamental using effective_filed_at <= t (or legacy Fundamental fallback)."""
    if data.has_projected_observations:
        if data.pit_precomputed:
            bp_idx = bisect_right(data.pit_breakpoint_dates, as_of_date)
            if bp_idx == 0:
                return None
            return data.pit_projected_fundamentals[bp_idx - 1]
        return _project_pit_at_date(
            data.fundamental_observations,
            data.fundamentals,
            as_of_date,
        )

    idx = bisect_right(data.fundamental_dates, as_of_date)
    if idx == 0:
        return None
    return data.fundamentals[idx - 1]


def _backfill_unobserved_fields_from_rows(
    observations: tuple[FundamentalObservation, ...],
    fundamentals: tuple[Fundamental, ...],
    resolved: Fundamental,
) -> Fundamental:
    if all(getattr(resolved, field_name) is not None for field_name, _ in _PROJECTED_FIELD_TO_METRIC):
        return resolved

    same_period_row = next(
        (row for row in reversed(fundamentals) if row.as_of_date == resolved.as_of_date),
        None,
    )
    if same_period_row is None:
        return resolved

    observed_metrics = {obs.metric_name for obs in observations}
    updates: dict[str, Decimal] = {}
    for field_name, metric_name in _PROJECTED_FIELD_TO_METRIC:
        if getattr(resolved, field_name) is not None or metric_name in observed_metrics:
            continue
        fallback_value = getattr(same_period_row, field_name)
        if fallback_value is not None:
            updates[field_name] = fallback_value

    if not updates:
        return resolved
    return Fundamental(
        security_id=resolved.security_id,
        as_of_date=resolved.as_of_date,
        revenue_growth=updates.get("revenue_growth", resolved.revenue_growth),
        fcf=updates.get("fcf", resolved.fcf),
        debt_to_equity=updates.get("debt_to_equity", resolved.debt_to_equity),
        eps_trend=updates.get("eps_trend", resolved.eps_trend),
        margins=updates.get("margins", resolved.margins),
        raw_payload=resolved.raw_payload,
    )


def resolve_vix_as_of(
    dataset: BacktestDataset,
    as_of_date: date,
) -> Optional[Decimal]:
    """Return latest MacroDaily.vix with obs_date <= as_of_date."""
    idx = bisect_right(dataset.macro_dates, as_of_date)
    if idx == 0:
        return None
    return dataset.macro_vix_by_date.get(dataset.macro_dates[idx - 1])


def resolve_next_earnings(
    data: TickerMarketData,
    as_of_date: date,
) -> Optional[EarningsEvent]:
    """Return earliest EarningsEvent with report_date >= as_of_date."""
    idx = bisect_left(data.earnings_dates, as_of_date)
    if idx >= len(data.earnings_dates):
        return None
    return data.earnings_by_date[data.earnings_dates[idx]]


def load_backtest_dataset(
    *,
    start_date: date,
    as_of_date: date,
    ticker: Optional[str] = None,
    tickers: Optional[Sequence[str]] = None,
    engine: Optional[Engine] = None,
) -> BacktestDataset:
    """Load all point-in-time market, technical, fundamental, macro, and earnings series."""
    if start_date > as_of_date:
        raise ValueError("start_date must be on or before as_of_date.")

    target_engine = engine or get_engine()
    with get_session(target_engine) as session:
        securities = _load_securities(session, ticker=ticker, tickers=tickers)
        sec_ids = [sec.id for sec in securities if sec.id is not None]
        bars_map = _load_bars_by_security(
            session,
            sec_ids,
            start_date=start_date,
            as_of_date=as_of_date,
        )
        features_map = _load_features_by_security(
            session,
            sec_ids,
            start_date=start_date,
            as_of_date=as_of_date,
        )
        earnings_map = _load_earnings_by_security(session, sec_ids)
        obs_map = _load_observations_by_security(session, sec_ids)
        funds_map = _load_fundamentals_by_security(session, sec_ids, as_of_date=as_of_date)
        macro_dates, macro_vix_by_date = _load_macro_series(session, as_of_date=as_of_date)

    ticker_map: dict[str, TickerMarketData] = {}
    session_dates: set[date] = set()
    for sec in securities:
        sec_id = sec.id
        if sec_id is None:
            continue
        sec_bars = bars_map.get(sec_id, ())
        for bar in sec_bars:
            if start_date <= bar.bar_date <= as_of_date:
                session_dates.add(bar.bar_date)
        ticker_map[sec.ticker] = _build_ticker_data(
            sec=sec,
            bars=sec_bars,
            features=features_map.get(sec_id, {}),
            earnings=earnings_map.get(sec_id, ()),
            observations=obs_map.get(sec_id, ()),
            fundamentals=funds_map.get(sec_id, ()),
        )

    return BacktestDataset(
        start_date=start_date,
        as_of_date=as_of_date,
        tickers=dict(sorted(ticker_map.items())),
        macro_dates=macro_dates,
        macro_vix_by_date=macro_vix_by_date,
        sessions=tuple(sorted(session_dates)),
    )


def _precompute_pit_step_function(
    observations: tuple[FundamentalObservation, ...],
    fundamentals: tuple[Fundamental, ...],
    *,
    has_projected: bool,
) -> tuple[tuple[date, ...], tuple[Optional[Fundamental], ...]]:
    if not has_projected:
        return (), ()
    breakpoints = tuple(
        sorted({max(obs.period_end, effective_filed_at(obs)) for obs in observations})
    )
    projected = tuple(
        _project_pit_at_date(observations, fundamentals, bp_date)
        for bp_date in breakpoints
    )
    return breakpoints, projected


def _build_ticker_data(
    *,
    sec: Security,
    bars: tuple[PriceBar, ...],
    features: dict[date, TechnicalFeature],
    earnings: tuple[EarningsEvent, ...],
    observations: tuple[FundamentalObservation, ...],
    fundamentals: tuple[Fundamental, ...],
) -> TickerMarketData:
    sector_tag = (
        sec.sector_tag.value
        if hasattr(sec.sector_tag, "value")
        else str(sec.sector_tag)
    )
    has_projected = any(
        obs.metric_name in PROJECTED_FUNDAMENTAL_METRICS for obs in observations
    )
    pit_dates, pit_projected = _precompute_pit_step_function(
        observations,
        fundamentals,
        has_projected=has_projected,
    )
    return TickerMarketData(
        ticker=sec.ticker,
        sector_tag=sector_tag,
        is_active=bool(sec.is_active),
        bars=bars,
        bar_dates=tuple(bar.bar_date for bar in bars),
        bar_by_date={bar.bar_date: bar for bar in bars},
        stored_features_by_date=features,
        earnings_dates=tuple(event.report_date for event in earnings),
        earnings_by_date={event.report_date: event for event in earnings},
        has_projected_observations=has_projected,
        fundamental_observations=observations,
        fundamentals=fundamentals,
        fundamental_dates=tuple(row.as_of_date for row in fundamentals),
        bar_closes=tuple(Decimal(str(bar.close)) for bar in bars),
        bar_volumes=tuple(int(bar.volume) for bar in bars),
        pit_breakpoint_dates=pit_dates,
        pit_projected_fundamentals=pit_projected,
        pit_precomputed=has_projected,
    )


def _load_securities(
    session: Session,
    *,
    ticker: Optional[str],
    tickers: Optional[Sequence[str]],
) -> list[Security]:
    table = Security.__table__
    if ticker is not None:
        normalized = ticker.strip().upper()
        found = session.exec(select(Security).where(table.c.ticker == normalized)).first()
        if found is None:
            raise UnknownTickerError(normalized)
        return [found]

    if tickers:
        normalized_list = sorted({item.strip().upper() for item in tickers if item.strip()})
        rows = list(
            session.exec(
                select(Security)
                .where(table.c.ticker.in_(normalized_list))
                .order_by(table.c.ticker.asc())
            ).all()
        )
        found_tickers = {row.ticker for row in rows}
        for requested in normalized_list:
            if requested not in found_tickers:
                raise UnknownTickerError(requested)
        return rows

    return list(
        session.exec(
            select(Security)
            .where(table.c.is_active.is_(True))
            .order_by(table.c.ticker.asc())
        ).all()
    )


def _load_bars_by_security(
    session: Session,
    sec_ids: list[int],
    *,
    start_date: Optional[date] = None,
    as_of_date: date,
) -> dict[int, tuple[PriceBar, ...]]:
    if start_date is not None and start_date > as_of_date:
        raise ValueError("start_date must be on or before as_of_date.")
    if not sec_ids:
        return {}
    table = PriceBar.__table__
    if start_date is None:
        rows = session.exec(
            select(PriceBar)
            .where(table.c.security_id.in_(sec_ids))
            .where(table.c.bar_date <= as_of_date)
            .order_by(table.c.security_id.asc(), table.c.bar_date.asc())
        ).all()
        return _group_bars_by_security(rows)

    ranked_pre_start = (
        sa.select(
            table.c.security_id.label("security_id"),
            table.c.bar_date.label("bar_date"),
            sa.func.row_number()
            .over(
                partition_by=table.c.security_id,
                order_by=table.c.bar_date.desc(),
            )
            .label("rn"),
        )
        .where(table.c.security_id.in_(sec_ids))
        .where(table.c.bar_date < start_date)
        .where(table.c.bar_date <= as_of_date)
        .subquery()
    )
    lookback_rows = session.exec(
        select(PriceBar)
        .join(
            ranked_pre_start,
            sa.and_(
                table.c.security_id == ranked_pre_start.c.security_id,
                table.c.bar_date == ranked_pre_start.c.bar_date,
            ),
        )
        .where(ranked_pre_start.c.rn <= LOOKBACK_BAR_LIMIT)
        .order_by(table.c.security_id.asc(), table.c.bar_date.asc())
    ).all()
    in_window_rows = session.exec(
        select(PriceBar)
        .where(table.c.security_id.in_(sec_ids))
        .where(table.c.bar_date >= start_date)
        .where(table.c.bar_date <= as_of_date)
        .order_by(table.c.security_id.asc(), table.c.bar_date.asc())
    ).all()
    return _group_bars_by_security([*lookback_rows, *in_window_rows])


def _group_bars_by_security(rows: Sequence[PriceBar]) -> dict[int, tuple[PriceBar, ...]]:
    grouped: dict[int, list[PriceBar]] = {}
    for row in rows:
        grouped.setdefault(row.security_id, []).append(row)
    return {sec_id: tuple(items) for sec_id, items in grouped.items()}


def _load_features_by_security(
    session: Session,
    sec_ids: list[int],
    *,
    start_date: date,
    as_of_date: date,
) -> dict[int, dict[date, TechnicalFeature]]:
    if not sec_ids:
        return {}
    table = TechnicalFeature.__table__
    rows = session.exec(
        select(TechnicalFeature)
        .where(table.c.security_id.in_(sec_ids))
        .where(table.c.as_of_date >= start_date)
        .where(table.c.as_of_date <= as_of_date)
    ).all()
    grouped: dict[int, dict[date, TechnicalFeature]] = {}
    for row in rows:
        grouped.setdefault(row.security_id, {})[row.as_of_date] = row
    return grouped


def _load_earnings_by_security(
    session: Session,
    sec_ids: list[int],
) -> dict[int, tuple[EarningsEvent, ...]]:
    if not sec_ids:
        return {}
    table = EarningsEvent.__table__
    rows = session.exec(
        select(EarningsEvent)
        .where(table.c.security_id.in_(sec_ids))
        .order_by(table.c.security_id.asc(), table.c.report_date.asc())
    ).all()
    grouped: dict[int, list[EarningsEvent]] = {}
    for row in rows:
        grouped.setdefault(row.security_id, []).append(row)
    return {sec_id: tuple(items) for sec_id, items in grouped.items()}


def _load_observations_by_security(
    session: Session,
    sec_ids: list[int],
) -> dict[int, tuple[FundamentalObservation, ...]]:
    if not sec_ids:
        return {}
    table = FundamentalObservation.__table__
    rows = session.exec(
        select(FundamentalObservation)
        .where(table.c.security_id.in_(sec_ids))
        .where(table.c.metric_name.in_(sorted(PROJECTED_FUNDAMENTAL_METRICS)))
        .order_by(
            table.c.metric_name.asc(),
            table.c.fiscal_period.asc(),
            table.c.period_end.asc(),
            sa.nullslast(table.c.filed_at.desc()),
            sa.nullslast(table.c.accession_number.desc()),
            table.c.id.desc(),
        )
    ).all()
    grouped: dict[int, list[FundamentalObservation]] = {}
    for row in rows:
        grouped.setdefault(row.security_id, []).append(row)
    return {sec_id: tuple(items) for sec_id, items in grouped.items()}


def _load_fundamentals_by_security(
    session: Session,
    sec_ids: list[int],
    *,
    as_of_date: date,
) -> dict[int, tuple[Fundamental, ...]]:
    if not sec_ids:
        return {}
    table = Fundamental.__table__
    rows = session.exec(
        select(
            table.c.security_id,
            table.c.as_of_date,
            table.c.revenue_growth,
            table.c.fcf,
            table.c.debt_to_equity,
            table.c.eps_trend,
            table.c.margins,
        )
        .where(table.c.security_id.in_(sec_ids))
        .where(table.c.as_of_date <= as_of_date)
        .order_by(table.c.security_id.asc(), table.c.as_of_date.asc())
    ).all()
    grouped: dict[int, list[Fundamental]] = {}
    for row in rows:
        grouped.setdefault(row.security_id, []).append(
            Fundamental(
                security_id=row.security_id,
                as_of_date=row.as_of_date,
                revenue_growth=row.revenue_growth,
                fcf=row.fcf,
                debt_to_equity=row.debt_to_equity,
                eps_trend=row.eps_trend,
                margins=row.margins,
                raw_payload={},
            )
        )
    return {sec_id: tuple(items) for sec_id, items in grouped.items()}


def _load_macro_series(
    session: Session,
    *,
    as_of_date: date,
) -> tuple[tuple[date, ...], dict[date, Optional[Decimal]]]:
    table = MacroDaily.__table__
    rows = session.exec(
        select(MacroDaily)
        .where(table.c.obs_date <= as_of_date)
        .where(table.c.vix.is_not(None))
        .order_by(table.c.obs_date.asc())
    ).all()
    dates: list[date] = []
    vix_map: dict[date, Optional[Decimal]] = {}
    for row in rows:
        dates.append(row.obs_date)
        vix_map[row.obs_date] = Decimal(str(row.vix)) if row.vix is not None else None
    return tuple(dates), vix_map
