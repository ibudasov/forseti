from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import socket
from typing import Any, Optional

import pytest
from pydantic import ValidationError
from sqlmodel import Session

from app.db.backtest_repository import get_cached_backtest_run
from app.db.models import (
    EarningsEvent,
    Fundamental,
    FundamentalObservation,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    TechnicalFeature,
)
from app.db.repository import (
    upsert_earnings_events,
    upsert_fundamental_observations,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_features,
)
from app.ingestion.universe import SURVIVORSHIP_CAVEAT
from app.schemas.backtest import (
    BacktestCostModel,
    BacktestRunRequest,
    BacktestStrategyConfig,
)
from app.services.backtest import (
    BACKTEST_ENGINE_VERSION,
    BacktestDataset,
    TickerMarketData,
    UnknownTickerError,
    compute_strategy_config_hash,
    run_backtest,
    run_backtest_from_request,
    run_walk_forward_simulation,
)
from app.services.backtest.data_loader import resolve_fundamental_as_of
from app.services.risk import RiskConfig, calculate_risk_levels
from app.services.time_stop import calculate_time_stop_at


def _weekday_dates(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _make_uptrend_bars(
    security_id: int,
    dates: list[date],
    *,
    base_price: Decimal = Decimal("100.00"),
    step: Decimal = Decimal("0.20"),
    volume: int = 2_000_000,
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        close = base_price + (step * Decimal(idx))
        bar_vol = volume if idx < len(dates) - 20 else int(volume * 1.5)
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=close - Decimal("0.50"),
                high=close + Decimal("1.00"),
                low=close - Decimal("1.00"),
                close=close,
                volume=bar_vol,
            )
        )
    return bars


def _make_healthy_fundamental(
    security_id: int,
    as_of_date: date,
    *,
    revenue_growth: Decimal = Decimal("0.25"),
) -> Fundamental:
    return Fundamental(
        security_id=security_id,
        as_of_date=as_of_date,
        revenue_growth=revenue_growth,
        fcf=Decimal("1000000000.00"),
        debt_to_equity=Decimal("0.40"),
        eps_trend=Decimal("0.15"),
        margins=Decimal("0.22"),
        raw_payload={},
    )


def _make_ticker_data(
    *,
    ticker: str,
    sector_tag: str = "ai",
    is_active: bool = True,
    bars: list[PriceBar],
    features: Optional[dict[date, TechnicalFeature]] = None,
    earnings: Optional[list[EarningsEvent]] = None,
    observations: Optional[list[FundamentalObservation]] = None,
    fundamentals: Optional[list[Fundamental]] = None,
) -> TickerMarketData:
    sorted_bars = tuple(sorted(bars, key=lambda b: b.bar_date))
    sorted_earnings = tuple(sorted(earnings or [], key=lambda e: e.report_date))
    sorted_obs = tuple(observations or [])
    sorted_funds = tuple(sorted(fundamentals or [], key=lambda f: f.as_of_date))
    return TickerMarketData(
        ticker=ticker,
        sector_tag=sector_tag,
        is_active=is_active,
        bars=sorted_bars,
        bar_dates=tuple(b.bar_date for b in sorted_bars),
        bar_by_date={b.bar_date: b for b in sorted_bars},
        stored_features_by_date=features or {},
        earnings_dates=tuple(e.report_date for e in sorted_earnings),
        earnings_by_date={e.report_date: e for e in sorted_earnings},
        has_projected_observations=bool(sorted_obs),
        fundamental_observations=sorted_obs,
        fundamentals=sorted_funds,
        fundamental_dates=tuple(f.as_of_date for f in sorted_funds),
    )


def _make_dataset(
    *,
    start_date: date,
    as_of_date: date,
    tickers_data: list[TickerMarketData],
    vix: Decimal = Decimal("18.0"),
) -> BacktestDataset:
    session_dates = sorted(
        {
            bar.bar_date
            for data in tickers_data
            for bar in data.bars
            if start_date <= bar.bar_date <= as_of_date
        }
    )
    return BacktestDataset(
        start_date=start_date,
        as_of_date=as_of_date,
        tickers={data.ticker: data for data in sorted(tickers_data, key=lambda d: d.ticker)},
        macro_dates=(start_date - timedelta(days=1),),
        macro_vix_by_date={start_date - timedelta(days=1): vix},
        sessions=tuple(session_dates),
    )


def _seed_signal_bars_with_high_tp1(
    dates: list[date],
    *,
    signal_idx: int,
    security_id: int = 1,
    spike_high: Decimal = Decimal("120.00"),
) -> list[PriceBar]:
    """Create 205+ bars where `signal_idx` produces a clean trade signal with 60-bar swing high >= spike_high."""
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        close = Decimal("100.00") + Decimal("0.10") * Decimal(idx)
        high = close + Decimal("0.80")
        low = close - Decimal("0.80")
        open_px = close - Decimal("0.20")
        if idx == signal_idx - 10:
            high = spike_high
        if idx == signal_idx:
            # Ensure close > sma50 & sma200 and RSI in [45, 65], steady volume trend > 1
            open_px = Decimal("120.00")
            close = Decimal("121.00")
            high = Decimal("121.50")
            low = Decimal("119.50")
        vol = 1_000_000 if idx < signal_idx - 19 else 1_500_000
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=open_px,
                high=high,
                low=low,
                close=close,
                volume=vol,
            )
        )
    return bars


def _force_signal_feature(security_id: int, signal_date: date, close: Decimal) -> TechnicalFeature:
    return TechnicalFeature(
        security_id=security_id,
        as_of_date=signal_date,
        rsi_14=Decimal("55.0000"),
        sma_50=close - Decimal("5.00"),
        sma_200=close - Decimal("10.00"),
        volume_trend=Decimal("1.5000"),
    )


def test_schema_validation_and_strategy_config_hash():
    with pytest.raises(ValidationError):
        BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=None)
    with pytest.raises(ValidationError):
        BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=Decimal("0"))
    with pytest.raises(ValidationError):
        BacktestRunRequest(mode="single_ticker", ticker=None)
    with pytest.raises(ValidationError):
        BacktestRunRequest(mode="portfolio", ticker="NVDA")
    with pytest.raises(ValidationError):
        BacktestRunRequest(
            mode="portfolio",
            start_date=date(2025, 6, 1),
            as_of_date=date(2025, 5, 1),
        )

    valid_req = BacktestRunRequest(mode="single_ticker", ticker=" nvda ")
    assert valid_req.ticker == "NVDA"

    cfg_a = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.8"),
        fx_eur_per_usd=Decimal("0.92"),
    )
    cfg_b = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.8"),
        fx_eur_per_usd=Decimal("0.92"),
    )
    cfg_c = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("2.0"),
        fx_eur_per_usd=Decimal("0.92"),
    )
    assert compute_strategy_config_hash(cfg_a) == compute_strategy_config_hash(cfg_b)
    assert len(compute_strategy_config_hash(cfg_a)) == 64
    assert compute_strategy_config_hash(cfg_a) != compute_strategy_config_hash(cfg_c)


def test_simulation_executes_with_sockets_blocked_and_zero_llm_calls(monkeypatch):
    def blocked_socket(*_args, **_kwargs):
        raise AssertionError("Live network/socket calls are forbidden during backtesting")

    monkeypatch.setattr(socket, "socket", blocked_socket)
    monkeypatch.setattr(socket, "create_connection", blocked_socket)

    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("135.00"))
    # Set t+1..t+3 bars so fill happens at limit_price and TP1 hits later
    sig_close = Decimal(str(bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px + Decimal("0.50"),
        high=limit_px + Decimal("1.00"),
        low=limit_px - Decimal("0.50"),
        close=limit_px + Decimal("0.20"),
        volume=1_500_000,
    )
    bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=Decimal("136.00"),
        high=Decimal("140.00"),
        low=Decimal("135.50"),
        close=Decimal("139.00"),
        volume=1_500_000,
    )

    data = _make_ticker_data(
        ticker="NVDA",
        bars=bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=30), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dataset = _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 3], tickers_data=[data])
    config = BacktestStrategyConfig(tp1_partial_exit_pct=Decimal("1.0"))

    result = run_walk_forward_simulation(dataset, config)
    assert result.metrics.total_trades == 1
    assert result.metrics.closed_trades == 1
    assert result.metrics.win_rate == Decimal("1.000000")
    assert result.metrics.survivorship_caveat == SURVIVORSHIP_CAVEAT
    assert result.metrics.net_return_after_costs_pct < result.metrics.gross_return_pct
    assert result.metrics.total_costs_eur > Decimal("0")


def test_next_session_limit_fill_variants_and_no_same_bar_tp():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("135.00"))
    sig_close = Decimal(str(bars[signal_idx].close))
    levels = calculate_risk_levels(
        bars[: signal_idx + 1],
        RiskConfig(capital_eur=Decimal("10000.00"), risk_per_trade_pct=Decimal("0.01")),
    )
    assert levels is not None and not isinstance(levels, type(None))
    assert hasattr(levels, "entry_high")
    limit_px = getattr(levels, "entry_high")
    tp1_px = getattr(levels, "take_profit_1")

    # 1) Missed fill when bar.low > limit_price on t+1, then gap-down fill at bar.open on t+2
    #    with same-bar high > tp1 (must NOT take profit on fill_date t+2!)
    bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px + Decimal("3.00"),
        high=limit_px + Decimal("5.00"),
        low=limit_px + Decimal("1.00"),
        close=limit_px + Decimal("2.00"),
        volume=1_500_000,
    )
    bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=limit_px - Decimal("1.50"),
        high=tp1_px + Decimal("5.00"),
        low=limit_px - Decimal("2.00"),
        close=tp1_px + Decimal("1.00"),
        volume=1_500_000,
    )
    # 2) On t+3 (> fill_date), hits TP1 cleanly
    bars[signal_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 3],
        open=tp1_px - Decimal("1.00"),
        high=tp1_px + Decimal("2.00"),
        low=tp1_px - Decimal("1.50"),
        close=tp1_px + Decimal("1.00"),
        volume=1_500_000,
    )

    data = _make_ticker_data(
        ticker="NVDA",
        bars=bars,
        features={
            dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close),
            dates[signal_idx + 1]: TechnicalFeature(
                security_id=1,
                as_of_date=dates[signal_idx + 1],
                rsi_14=Decimal("75.0000"),  # Veto on t+1 so original t signal order remains
                sma_50=sig_close - Decimal("5.00"),
                sma_200=sig_close - Decimal("10.00"),
                volume_trend=Decimal("1.5000"),
            ),
        },
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=30), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dataset = _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 3], tickers_data=[data])
    config = BacktestStrategyConfig(tp1_partial_exit_pct=Decimal("1.0"))

    result = run_walk_forward_simulation(dataset, config)
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.signal_date == dates[signal_idx]
    assert trade.fill_date == dates[signal_idx + 2]
    assert trade.entry_fill_price == limit_px - Decimal("1.50")
    assert trade.exit_date == dates[signal_idx + 3]
    assert trade.exit_reason == "take_profit_1"
    assert trade.exit_price == tp1_px


def test_exit_precedence_gap_stop_partial_tp1_breakeven_tp2_and_time_stop():
    dates = _weekday_dates(date(2025, 1, 2), 260)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("138.00"))
    sig_close = Decimal(str(bars[signal_idx].close))
    levels = calculate_risk_levels(
        bars[: signal_idx + 1],
        RiskConfig(capital_eur=Decimal("10000.00"), risk_per_trade_pct=Decimal("0.01")),
    )
    assert levels is not None and not isinstance(levels, type(None))
    limit_px = getattr(levels, "entry_high")
    stop_px = getattr(levels, "stop_loss")
    tp1_px = getattr(levels, "take_profit_1")
    tp2_px = getattr(levels, "take_profit_2")

    # Scenario 1: Overnight gap-through-stop on t+2 exits at bar.open (beats intra-bar TP1)
    gap_bars = list(bars)
    gap_bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px,
        volume=1_500_000,
    )
    gap_bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=stop_px - Decimal("2.00"),
        high=tp1_px + Decimal("2.00"),
        low=stop_px - Decimal("3.00"),
        close=stop_px - Decimal("1.00"),
        volume=1_500_000,
    )
    gap_data = _make_ticker_data(
        ticker="NVDA",
        bars=gap_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    gap_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 3], tickers_data=[gap_data]),
        BacktestStrategyConfig(),
    )
    assert gap_res.trades[0].exit_reason == "gap_through_stop"
    assert gap_res.trades[0].exit_price == stop_px - Decimal("2.00")

    # Scenario 2: Partial TP1 on t+2 with breakeven_after_tp1 (must NOT stop on t+2, stops at entry on t+3)
    be_bars = list(bars)
    be_bars[signal_idx + 1] = gap_bars[signal_idx + 1]
    be_bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=limit_px + Decimal("1.00"),
        high=tp1_px,  # hits TP1 (138.00) without reaching TP2 (139.72)
        low=limit_px - Decimal("0.50"),  # below entry_fill_price on t+2, must NOT trigger same-bar BE!
        close=tp1_px - Decimal("0.10"),
        volume=1_500_000,
    )
    be_bars[signal_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 3],
        open=limit_px + Decimal("0.50"),
        high=limit_px + Decimal("1.00"),
        low=limit_px - Decimal("0.20"),  # triggers breakeven trailing_stop on t+3!
        close=limit_px,
        volume=1_500_000,
    )
    be_data = _make_ticker_data(
        ticker="NVDA",
        bars=be_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    be_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 4], tickers_data=[be_data]),
        BacktestStrategyConfig(
            tp1_partial_exit_pct=Decimal("0.5"),
            trailing_stop_policy="breakeven_after_tp1",
            cost_model=BacktestCostModel(
                slippage_bps=Decimal("5.0"),
                spread_bps=Decimal("5.0"),
                fx_fee_bps=Decimal("10.0"),
                commission_per_order_eur=Decimal("1.0"),
            ),
        ),
    )
    be_trade = be_res.trades[0]
    assert be_trade.tp1_hit is True
    assert be_trade.tp1_exit_date == dates[signal_idx + 2]
    assert be_trade.tp1_shares == be_trade.shares // 2
    assert be_trade.exit_date == dates[signal_idx + 3]
    assert be_trade.exit_reason == "trailing_stop"
    assert be_trade.exit_price == limit_px
    assert be_trade.costs_eur > Decimal("3.0")  # entry + TP1 exit + trailing_stop exit commissions >= 3.0

    # Scenario 3: TP1 partial + TP2 remainder, and 40-session XNYS time-stop
    ts_bars = list(bars)
    ts_bars[signal_idx + 1] = gap_bars[signal_idx + 1]
    for offset in range(2, 50):
        idx = signal_idx + offset
        if idx >= len(ts_bars):
            break
        ts_bars[idx] = PriceBar(
            security_id=1,
            bar_date=dates[idx],
            open=limit_px,
            high=limit_px + Decimal("1.00"),
            low=stop_px + Decimal("1.00"),
            close=limit_px + Decimal("0.25"),
            volume=1_500_000,
        )
    expected_time_stop = calculate_time_stop_at(dates[signal_idx])
    ts_data = _make_ticker_data(
        ticker="NVDA",
        bars=ts_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=120), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    ts_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[-1], tickers_data=[ts_data]),
        BacktestStrategyConfig(),
    )
    assert ts_res.trades[0].exit_reason == "time_stop"
    assert ts_res.trades[0].exit_date is not None
    assert ts_res.trades[0].exit_date >= expected_time_stop

    # Scenario 4: TP2 exit after TP1
    tp2_bars = list(ts_bars)
    tp2_bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=limit_px + Decimal("1.00"),
        high=tp1_px + Decimal("0.10"),
        low=limit_px,
        close=tp1_px,
        volume=1_500_000,
    )
    tp2_bars[signal_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 3],
        open=tp2_px + Decimal("1.00"),
        high=tp2_px + Decimal("2.00"),
        low=tp2_px,
        close=tp2_px + Decimal("1.50"),
        volume=1_500_000,
    )
    tp2_data = _make_ticker_data(
        ticker="NVDA",
        bars=tp2_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=120), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    tp2_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 4], tickers_data=[tp2_data]),
        BacktestStrategyConfig(tp1_partial_exit_pct=Decimal("0.5")),
    )
    assert tp2_res.trades[0].exit_reason == "take_profit_2"
    assert tp2_res.trades[0].exit_price == tp2_px + Decimal("1.00")


def test_signal_replacement_order_expiry_open_mtm_and_drawdown_cap():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("135.00"))
    sig_close = Decimal(str(bars[signal_idx].close))

    # Keep price above limit on t+1..t+3 so order_expiry_sessions=1 cancels the order
    for offset in range(1, 4):
        bars[signal_idx + offset] = PriceBar(
            security_id=1,
            bar_date=dates[signal_idx + offset],
            open=Decimal("130.00"),
            high=Decimal("131.00"),
            low=Decimal("129.00"),
            close=Decimal("130.00"),
            volume=1_500_000,
        )

    expiry_data = _make_ticker_data(
        ticker="NVDA",
        bars=bars,
        features={
            dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close),
            dates[signal_idx + 1]: TechnicalFeature(
                security_id=1,
                as_of_date=dates[signal_idx + 1],
                rsi_14=Decimal("78.0000"),  # Veto on t+1 so signal isn't replaced
                sma_50=sig_close,
                sma_200=sig_close,
                volume_trend=Decimal("1.5000"),
            ),
        },
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    expiry_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 3], tickers_data=[expiry_data]),
        BacktestStrategyConfig(order_expiry_sessions=1),
    )
    assert expiry_res.metrics.total_trades == 0
    assert expiry_res.metrics.cancelled_orders == 1
    assert expiry_res.metrics.win_rate is None

    # Open position MTM + drawdown cap exceeded (> 1000 EUR)
    dd_bars = list(bars)
    dd_bars[signal_idx - 5] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx - 5],
        open=Decimal("92.00"),
        high=Decimal("93.00"),
        low=Decimal("90.00"),  # sets 20-bar swing low stop_loss = 90.00 so position stays open at close=95.00
        close=Decimal("92.00"),
        volume=1_500_000,
    )
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    dd_bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px - Decimal("3.00"),
        volume=1_500_000,
    )
    dd_bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=limit_px - Decimal("3.00"),
        high=limit_px - Decimal("2.00"),
        low=Decimal("95.00"),
        close=Decimal("95.00"),
        volume=1_500_000,
    )
    dd_data = _make_ticker_data(
        ticker="NVDA",
        bars=dd_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dd_res = run_walk_forward_simulation(
        _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 2], tickers_data=[dd_data]),
        BacktestStrategyConfig(
            account_size_eur=Decimal("10000.00"),
            risk_percentage=Decimal("0.30"),
            max_position_size_eur=Decimal("9500.00"),
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
        ),
    )
    assert dd_res.metrics.open_trades == 1
    assert dd_res.metrics.closed_trades == 0
    assert dd_res.metrics.win_rate is None
    assert dd_res.metrics.max_drawdown_eur > Decimal("1000.00")
    assert dd_res.metrics.exceeded_drawdown_cap is True


def test_portfolio_308_and_310_hooks_ranking_caps_and_throttle():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    base_bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("140.00"))
    sig_close = Decimal(str(base_bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))

    tickers_data: list[TickerMarketData] = []
    # AAA (ai, conf ~0.82), BBB (ai, conf ~0.91), CCC (defence, conf ~0.91)
    specs = [
        ("AAA", 1, "ai", True),   # missing earnings -> lower confidence (-0.05)
        ("BBB", 2, "ai", False),
        ("CCC", 3, "defence", False),
    ]
    for ticker, sec_id, sector, omit_earnings in specs:
        t_bars = [
            PriceBar(
                security_id=sec_id,
                bar_date=b.bar_date,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
            for b in base_bars
        ]
        t_bars[signal_idx + 1] = PriceBar(
            security_id=sec_id,
            bar_date=dates[signal_idx + 1],
            open=limit_px,
            high=limit_px + Decimal("0.50"),
            low=limit_px - Decimal("0.50"),
            close=limit_px + Decimal("0.20"),
            volume=1_500_000,
        )
        t_bars[signal_idx + 2] = PriceBar(
            security_id=sec_id,
            bar_date=dates[signal_idx + 2],
            open=limit_px + Decimal("0.20"),
            high=limit_px + Decimal("1.00"),
            low=limit_px,
            close=limit_px + Decimal("0.50"),
            volume=1_500_000,
        )
        earnings = (
            []
            if omit_earnings
            else [EarningsEvent(security_id=sec_id, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)]
        )
        tickers_data.append(
            _make_ticker_data(
                ticker=ticker,
                sector_tag=sector,
                bars=t_bars,
                features={dates[signal_idx]: _force_signal_feature(sec_id, dates[signal_idx], sig_close)},
                earnings=earnings,
                fundamentals=[_make_healthy_fundamental(sec_id, dates[0])],
            )
        )

    dataset = _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 2], tickers_data=tickers_data)

    # max_positions_per_sector=1, max_open_positions=2, slot_ranking=confidence_desc -> BBB & CCC fill (AAA skipped)
    config = BacktestStrategyConfig(
        account_size_eur=Decimal("10000.00"),
        risk_percentage=Decimal("0.05"),
        max_position_size_eur=Decimal("2000.00"),
        fx_eur_per_usd=Decimal("0.90"),
        max_open_positions=2,
        max_positions_per_sector=1,
        slot_ranking="confidence_desc",
    )
    res = run_walk_forward_simulation(dataset, config)
    filled_tickers = sorted(trade.ticker for trade in res.trades)
    assert filled_tickers == ["BBB", "CCC"]
    for trade in res.trades:
        # #308 max_position_size_eur cap respected
        assert Decimal(trade.shares) * trade.limit_price * config.fx_eur_per_usd <= Decimal("2000.00")


def test_pit_fundamentals_and_cache_idempotency_with_db(db_engine, monkeypatch):
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    signal_date = dates[signal_idx]

    with Session(db_engine) as session:
        sec = Security(
            ticker="NVDA",
            name="NVIDIA Corp",
            exchange="NASDAQ",
            sector_tag=SectorTag.ai,
            currency="USD",
            is_active=True,
        )
        session.add(sec)
        session.commit()
        session.refresh(sec)
        sec_id = sec.id
        assert sec_id is not None

    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, security_id=sec_id, spike_high=Decimal("135.00"))
    sig_close = Decimal(str(bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    bars[signal_idx + 1] = PriceBar(
        security_id=sec_id,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px + Decimal("0.20"),
        volume=1_500_000,
    )
    bars[signal_idx + 2] = PriceBar(
        security_id=sec_id,
        bar_date=dates[signal_idx + 2],
        open=Decimal("136.00"),
        high=Decimal("140.00"),
        low=Decimal("135.00"),
        close=Decimal("138.00"),
        volume=1_500_000,
    )
    upsert_price_bars(bars, engine=db_engine)
    upsert_technical_features([_force_signal_feature(sec_id, signal_date, sig_close)], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=dates[0], vix=Decimal("17.5"))], engine=db_engine)
    upsert_earnings_events(
        [EarningsEvent(security_id=sec_id, report_date=signal_date + timedelta(days=45), confirmed=True)],
        engine=db_engine,
    )

    # Future filing (filed_at > signal_date + 1) must be invisible on signal_date!
    future_filed_obs = [
        FundamentalObservation(
            security_id=sec_id,
            metric_name="revenue_growth_yoy",
            value=Decimal("0.35"),
            unit="ratio",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 9, 30),
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=signal_date + timedelta(days=30),
            accession_number="future-1",
            source_concept="derived:revenue_growth_yoy",
            source_url="sec://future-1/rev",
            is_derived=True,
        ),
        FundamentalObservation(
            security_id=sec_id,
            metric_name="free_cash_flow",
            value=Decimal("1000000000"),
            unit="USD",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 9, 30),
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=signal_date + timedelta(days=30),
            accession_number="future-1",
            source_concept="derived:free_cash_flow",
            source_url="sec://future-1/fcf",
            is_derived=True,
        ),
        FundamentalObservation(
            security_id=sec_id,
            metric_name="debt_to_equity",
            value=Decimal("0.30"),
            unit="ratio",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 9, 30),
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=signal_date + timedelta(days=30),
            accession_number="future-1",
            source_concept="derived:debt_to_equity",
            source_url="sec://future-1/dte",
            is_derived=True,
        ),
        FundamentalObservation(
            security_id=sec_id,
            metric_name="diluted_eps_growth_delta",
            value=Decimal("0.20"),
            unit="currency_per_share_delta",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 9, 30),
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=signal_date + timedelta(days=30),
            accession_number="future-1",
            source_concept="derived:diluted_eps_growth_delta",
            source_url="sec://future-1/eps",
            is_derived=True,
        ),
    ]
    upsert_fundamental_observations(future_filed_obs, engine=db_engine)

    no_leak = run_backtest(
        mode="single_ticker",
        ticker="nvda",
        start_date=signal_date,
        as_of_date=dates[signal_idx + 2],
        use_cache=False,
        engine=db_engine,
    )
    assert no_leak.metrics.total_trades == 0

    # Now add a filing observable BEFORE signal_date
    past_filed_obs = [
        FundamentalObservation(
            security_id=sec_id,
            metric_name=obs.metric_name,
            value=obs.value,
            unit=obs.unit,
            period_start=date(2025, 1, 1),
            period_end=date(2025, 6, 30),
            fiscal_year=2025,
            fiscal_period="Q2",
            form_type="10-Q",
            filed_at=signal_date - timedelta(days=10),
            accession_number="past-1",
            source_concept=obs.source_concept,
            source_url=obs.source_url.replace("future-1", "past-1"),
            is_derived=True,
        )
        for obs in future_filed_obs
    ]
    upsert_fundamental_observations(past_filed_obs, engine=db_engine)

    cfg = BacktestStrategyConfig(tp1_partial_exit_pct=Decimal("1.0"))
    first_run = run_backtest(
        mode="single_ticker",
        ticker="NVDA",
        start_date=signal_date,
        as_of_date=dates[signal_idx + 2],
        strategy_config=cfg,
        use_cache=True,
        engine=db_engine,
    )
    assert first_run.cache_hit is False
    assert first_run.engine_version == BACKTEST_ENGINE_VERSION
    assert first_run.metrics.total_trades == 1
    assert first_run.trades[0].exit_reason == "take_profit_1"

    cached_run = run_backtest_from_request(
        BacktestRunRequest(
            mode="single_ticker",
            ticker="nvda",
            start_date=signal_date,
            as_of_date=dates[signal_idx + 2],
            strategy_config=cfg,
            use_cache=True,
        ),
        engine=db_engine,
    )
    assert cached_run.cache_hit is True
    assert cached_run.run_id == first_run.run_id
    assert cached_run.metrics == first_run.metrics
    assert cached_run.trades == first_run.trades

    # use_cache=False on existing cache key does not raise IntegrityError or mutate run_id
    fresh_run = run_backtest(
        mode="single_ticker",
        ticker="NVDA",
        start_date=signal_date,
        as_of_date=dates[signal_idx + 2],
        strategy_config=cfg,
        use_cache=False,
        engine=db_engine,
    )
    assert fresh_run.cache_hit is False
    assert fresh_run.run_id == first_run.run_id

    # Portfolio mode also runs and caches cleanly
    portfolio_run = run_backtest(
        mode="portfolio",
        start_date=signal_date,
        as_of_date=dates[signal_idx + 2],
        strategy_config=cfg,
        use_cache=True,
        engine=db_engine,
    )
    assert portfolio_run.scope_key == "PORTFOLIO"
    assert portfolio_run.metrics.total_trades == 1
    assert get_cached_backtest_run(
        scope_key="PORTFOLIO",
        start_date=signal_date,
        as_of_date=dates[signal_idx + 2],
        engine_version=BACKTEST_ENGINE_VERSION,
        strategy_config_hash=compute_strategy_config_hash(cfg),
        engine=db_engine,
    ) is not None

    with pytest.raises(UnknownTickerError):
        run_backtest(mode="single_ticker", ticker="ZZZZ", engine=db_engine)


def test_atr_trail_signal_replacement_and_computed_technical_features():
    dates = _weekday_dates(date(2025, 1, 2), 218)
    signal_idx = 205
    # Construct alternating up/down bars so computed RSI lands in [45, 65], close > SMA50 > SMA200, volume_trend > 1
    bars: list[PriceBar] = []
    running_close = Decimal("100.00")
    for idx, bar_date in enumerate(dates):
        if idx > 0:
            running_close += Decimal("0.60") if idx % 2 == 0 else Decimal("-0.40")
        close_px = running_close - Decimal("2.00") if idx == signal_idx else running_close
        vol = 1_000_000 if idx < signal_idx - 19 else 2_000_000
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=bar_date,
                open=close_px - Decimal("0.20"),
                high=close_px + Decimal("0.50"),
                low=close_px - Decimal("0.50"),
                close=close_px,
                volume=vol,
            )
        )

    # Set signal_idx+1 bar just above signal_idx limit (close * 1.02) while keeping RSI in [45, 65],
    # so signal_idx order is NOT filled and gets replaced at signal_idx+1, then filled at signal_idx+2!
    sig0_limit = (Decimal(str(bars[signal_idx].close)) * Decimal("1.02")).quantize(Decimal("0.01"))
    sig1_close = sig0_limit + Decimal("0.30")
    bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=sig0_limit + Decimal("0.20"),
        high=sig0_limit + Decimal("0.50"),
        low=sig0_limit + Decimal("0.10"),
        close=sig1_close,
        volume=2_000_000,
    )
    replaced_limit = (sig1_close * Decimal("1.02")).quantize(Decimal("0.01"))
    bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=replaced_limit,
        high=replaced_limit + Decimal("0.40"),
        low=replaced_limit - Decimal("0.30"),
        close=replaced_limit,
        volume=2_000_000,
    )
    bars[signal_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 3],
        open=replaced_limit + Decimal("1.00"),
        high=replaced_limit + Decimal("5.00"),
        low=replaced_limit + Decimal("0.50"),
        close=replaced_limit + Decimal("4.00"),
        volume=2_000_000,
    )
    bars[signal_idx + 4] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 4],
        open=replaced_limit + Decimal("3.00"),
        high=replaced_limit + Decimal("3.50"),
        low=Decimal("110.00"),
        close=Decimal("111.00"),
        volume=2_000_000,
    )

    data = _make_ticker_data(
        ticker="MSFT",
        bars=bars,
        features={},  # No stored TechnicalFeature -> forces deterministic computation from bars[-250:]
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 4],
        tickers_data=[data],
    )
    config = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("5.0"),
        tp2_r_multiple=Decimal("8.0"),
        trailing_stop_policy="atr_trail",
        trailing_atr_multiple=Decimal("1.0"),
    )
    res = run_walk_forward_simulation(dataset, config)
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.signal_date == dates[signal_idx + 1]  # Signal at signal_idx replaced by signal_idx+1
    assert trade.fill_date == dates[signal_idx + 2]
    assert trade.exit_date == dates[signal_idx + 4]
    assert trade.exit_reason == "trailing_stop"
    assert trade.active_stop > trade.initial_stop_loss


def test_drawdown_throttle_pauses_and_resumes_and_heat_cap_enforced():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    base_bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("140.00"))
    sig_close = Decimal(str(base_bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))

    # Ticker AAA enters on t+1, drops on t+1 close causing drawdown >= 150 EUR (throttles BBB on t+2!),
    # then recovers on t+2 close so drawdown < 150 EUR (resuming BBB entry on t+3!).
    aaa_bars = list(base_bars)
    aaa_bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("0.20"),
        low=limit_px - Decimal("1.00"),
        close=limit_px - Decimal("4.00"),
        volume=1_500_000,
    )
    aaa_bars[signal_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 2],
        open=limit_px - Decimal("4.00"),
        high=limit_px + Decimal("1.00"),
        low=limit_px - Decimal("4.50"),
        close=limit_px + Decimal("0.50"),
        volume=1_500_000,
    )
    aaa_bars[signal_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 3],
        open=limit_px + Decimal("0.50"),
        high=limit_px + Decimal("1.00"),
        low=limit_px,
        close=limit_px + Decimal("0.80"),
        volume=1_500_000,
    )

    bbb_bars = [
        PriceBar(
            security_id=2,
            bar_date=b.bar_date,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
        )
        for b in base_bars
    ]
    # BBB misses on t+1 (low > limit), eligible on t+2 (blocked by drawdown_throttle), eligible on t+3 (fills!)
    bbb_bars[signal_idx + 1] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 1],
        open=limit_px + Decimal("2.00"),
        high=limit_px + Decimal("2.50"),
        low=limit_px + Decimal("1.00"),
        close=sig_close,
        volume=1_500_000,
    )
    bbb_bars[signal_idx + 2] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 2],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=sig_close,
        volume=1_500_000,
    )
    bbb_bars[signal_idx + 3] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 3],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px + Decimal("0.20"),
        volume=1_500_000,
    )

    aaa_data = _make_ticker_data(
        ticker="AAA",
        sector_tag="ai",
        bars=aaa_bars,
        features={
            dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close),
        },
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    bbb_data = _make_ticker_data(
        ticker="BBB",
        sector_tag="defence",
        bars=bbb_bars,
        features={
            dates[signal_idx]: _force_signal_feature(2, dates[signal_idx], sig_close),
            dates[signal_idx + 1]: _force_signal_feature(2, dates[signal_idx + 1], sig_close),
            dates[signal_idx + 2]: _force_signal_feature(2, dates[signal_idx + 2], sig_close),
        },
        earnings=[EarningsEvent(security_id=2, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(2, dates[0])],
    )

    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 3],
        tickers_data=[aaa_data, bbb_data],
    )
    throttle_cfg = BacktestStrategyConfig(
        account_size_eur=Decimal("25000.00"),
        risk_percentage=Decimal("0.02"),
        drawdown_throttle_eur=Decimal("150.00"),
    )
    res = run_walk_forward_simulation(dataset, throttle_cfg)
    by_ticker = {trade.ticker: trade for trade in res.trades}
    assert by_ticker["AAA"].fill_date == dates[signal_idx + 1]
    assert by_ticker["BBB"].fill_date == dates[signal_idx + 3]

    # Heat cap 0.06 prevents 2nd 5%-risk trade from filling simultaneously
    heat_cfg = BacktestStrategyConfig(
        account_size_eur=Decimal("25000.00"),
        risk_percentage=Decimal("0.05"),
        max_portfolio_heat_pct=Decimal("0.06"),
    )
    heat_res = run_walk_forward_simulation(dataset, heat_cfg)
    assert [trade.ticker for trade in heat_res.trades] == ["AAA"]


def test_resolve_fundamental_as_of_partial_observation_parity():
    period_q3 = date(2025, 9, 30)
    period_q4 = date(2025, 12, 31)
    as_of = date(2025, 11, 15)

    observations = [
        # Eligible Q3 observation for revenue_growth_yoy
        FundamentalObservation(
            security_id=1,
            metric_name="revenue_growth_yoy",
            value=Decimal("0.28"),
            unit="ratio",
            period_start=date(2025, 1, 1),
            period_end=period_q3,
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=date(2025, 11, 1),
            accession_number="q3-rev",
            source_concept="derived:revenue_growth_yoy",
            source_url="sec://q3-rev",
            is_derived=True,
        ),
        # Future-filed observation for net_margin -> in observed_metrics, must remain None as of 2025-11-15
        FundamentalObservation(
            security_id=1,
            metric_name="net_margin",
            value=Decimal("0.35"),
            unit="ratio",
            period_start=date(2025, 1, 1),
            period_end=period_q3,
            fiscal_year=2025,
            fiscal_period="Q3",
            form_type="10-Q",
            filed_at=date(2025, 12, 1),
            accession_number="q3-margin-future",
            source_concept="derived:net_margin",
            source_url="sec://q3-margin-future",
            is_derived=True,
        ),
    ]
    fundamentals = [
        # Same period as resolved Q3: fcf, debt_to_equity, eps_trend unobserved -> backfilled; margins observed -> None!
        Fundamental(
            security_id=1,
            as_of_date=period_q3,
            revenue_growth=Decimal("0.99"),
            fcf=Decimal("500000000"),
            debt_to_equity=Decimal("0.25"),
            eps_trend=Decimal("0.12"),
            margins=Decimal("0.40"),
            raw_payload={},
        ),
        # Future period Q4: must never be used for Q3 backfill
        Fundamental(
            security_id=1,
            as_of_date=period_q4,
            revenue_growth=Decimal("0.99"),
            fcf=Decimal("999999999"),
            debt_to_equity=Decimal("0.10"),
            eps_trend=Decimal("0.99"),
            margins=Decimal("0.99"),
            raw_payload={},
        ),
    ]

    data = _make_ticker_data(
        ticker="MSFT",
        bars=[],
        observations=observations,
        fundamentals=fundamentals,
    )

    # Before any observation is filed -> None (no fallback to Fundamental row)
    assert resolve_fundamental_as_of(data, date(2025, 10, 15)) is None

    resolved = resolve_fundamental_as_of(data, as_of)
    assert resolved is not None
    assert resolved.as_of_date == period_q3
    assert resolved.revenue_growth == Decimal("0.28")
    assert resolved.fcf == Decimal("500000000")
    assert resolved.debt_to_equity == Decimal("0.25")
    assert resolved.eps_trend == Decimal("0.12")
    assert resolved.margins is None


def _make_310_contender_ticker(
    *,
    ticker: str,
    sec_id: int,
    sector_tag: str,
    dates: list[date],
    signal_idx: int,
    spike_high: Decimal,
    swing_low: Decimal | None = None,
    omit_earnings: bool = False,
    t1_bar: PriceBar | None = None,
    t2_bar: PriceBar | None = None,
    t3_bar: PriceBar | None = None,
) -> TickerMarketData:
    bars = _seed_signal_bars_with_high_tp1(
        dates,
        signal_idx=signal_idx,
        security_id=sec_id,
        spike_high=spike_high,
    )
    if swing_low is not None:
        bars[signal_idx - 5] = PriceBar(
            security_id=sec_id,
            bar_date=dates[signal_idx - 5],
            open=swing_low + Decimal("2.00"),
            high=swing_low + Decimal("3.00"),
            low=swing_low,
            close=swing_low + Decimal("2.00"),
            volume=1_500_000,
        )
    if t1_bar is not None:
        bars[signal_idx + 1] = t1_bar
    if t2_bar is not None:
        bars[signal_idx + 2] = t2_bar
    if t3_bar is not None:
        bars[signal_idx + 3] = t3_bar

    sig_close = Decimal(str(bars[signal_idx].close))
    earnings = (
        []
        if omit_earnings
        else [EarningsEvent(security_id=sec_id, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)]
    )
    return _make_ticker_data(
        ticker=ticker,
        sector_tag=sector_tag,
        bars=bars,
        features={dates[signal_idx]: _force_signal_feature(sec_id, dates[signal_idx], sig_close)},
        earnings=earnings,
        fundamentals=[_make_healthy_fundamental(sec_id, dates[0])],
    )


def _peak_sector_concurrent_positions(trades: list[Any], sector_tag: str) -> int:
    events: list[tuple[date, int]] = []
    for trade in trades:
        if trade.sector_tag != sector_tag:
            continue
        events.append((trade.fill_date, 1))
        if trade.exit_date is not None:
            events.append((trade.exit_date, -1))
    # Sort opens before closes on same date to measure peak concurrent intraday/close overlap
    events.sort(key=lambda item: (item[0], -item[1]))
    active = 0
    peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    return peak


def test_310_schema_validation_and_config_hash_parity():
    base = BacktestStrategyConfig()
    extended = BacktestStrategyConfig(
        slot_ranking="risk_reward_x_confidence",
        max_sector_heat_pct=Decimal("0.04"),
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="scale_risk",
        drawdown_risk_multiplier=Decimal("0.5"),
    )
    assert extended.slot_ranking == "risk_reward_x_confidence"
    assert compute_strategy_config_hash(base) != compute_strategy_config_hash(extended)

    for bad_kwargs in (
        {"max_sector_heat_pct": Decimal("0")},
        {"max_sector_heat_pct": Decimal("1.1")},
        {"drawdown_throttle_pct": Decimal("0")},
        {"drawdown_throttle_pct": Decimal("1.0")},
        {"drawdown_risk_multiplier": Decimal("0")},
        {"drawdown_risk_multiplier": Decimal("1.1")},
        {"drawdown_throttle_mode": "invalid"},
    ):
        with pytest.raises(ValidationError):
            BacktestStrategyConfig(**bad_kwargs)


def test_310_risk_reward_x_confidence_ranking_and_sector_heat_cap():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    sig_close = Decimal("121.00")
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))

    def fill_bar(sec_id: int, bar_date: date) -> PriceBar:
        return PriceBar(
            security_id=sec_id,
            bar_date=bar_date,
            open=limit_px,
            high=limit_px + Decimal("0.50"),
            low=limit_px - Decimal("0.50"),
            close=limit_px + Decimal("0.20"),
            volume=1_500_000,
        )

    # BBB (ai, omit_earnings -> lower conf, huge spike_high=160 -> much higher R:R * conf)
    # CCC (ai, with earnings -> higher conf, lower spike_high=136 -> lower R:R * conf)
    # DDD (defence, with earnings, spike_high=140)
    bbb = _make_310_contender_ticker(
        ticker="BBB",
        sec_id=1,
        sector_tag="ai",
        dates=dates,
        signal_idx=signal_idx,
        spike_high=Decimal("160.00"),
        omit_earnings=True,
        t1_bar=fill_bar(1, dates[signal_idx + 1]),
    )
    ccc = _make_310_contender_ticker(
        ticker="CCC",
        sec_id=2,
        sector_tag="ai",
        dates=dates,
        signal_idx=signal_idx,
        spike_high=Decimal("136.00"),
        omit_earnings=False,
        t1_bar=fill_bar(2, dates[signal_idx + 1]),
    )
    ddd = _make_310_contender_ticker(
        ticker="DDD",
        sec_id=3,
        sector_tag="defence",
        dates=dates,
        signal_idx=signal_idx,
        spike_high=Decimal("140.00"),
        omit_earnings=True,
        t1_bar=fill_bar(3, dates[signal_idx + 1]),
    )
    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 1],
        tickers_data=[bbb, ccc, ddd],
    )

    conf_only = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("25000.00"),
            risk_percentage=Decimal("0.02"),
            max_open_positions=1,
            slot_ranking="confidence_desc",
        ),
    )
    assert [trade.ticker for trade in conf_only.trades] == ["CCC"]

    rr_x_conf = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("25000.00"),
            risk_percentage=Decimal("0.02"),
            max_open_positions=1,
            slot_ranking="risk_reward_x_confidence",
        ),
    )
    assert [trade.ticker for trade in rr_x_conf.trades] == ["BBB"]

    # max_portfolio_heat_pct=0.15 allows all 3 (~9.22% total), so CCC is skipped strictly by max_sector_heat_pct=0.04
    sector_heat_res = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("25000.00"),
            risk_percentage=Decimal("0.03"),
            max_portfolio_heat_pct=Decimal("0.15"),
            max_sector_heat_pct=Decimal("0.04"),
            max_positions_per_sector=3,
            slot_ranking="risk_reward_x_confidence",
        ),
    )
    assert sorted(trade.ticker for trade in sector_heat_res.trades) == ["BBB", "DDD"]


def test_310_drawdown_throttle_pct_halt_vs_scale_risk():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    sig_close = Decimal("121.00")
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))

    # AAA fills on t+1, drops on t+1 close causing >= 1% portfolio drawdown, then recovers on t+2
    aaa = _make_310_contender_ticker(
        ticker="AAA",
        sec_id=1,
        sector_tag="ai",
        dates=dates,
        signal_idx=signal_idx,
        spike_high=Decimal("175.00"),
        swing_low=Decimal("90.00"),
        t1_bar=PriceBar(
            security_id=1,
            bar_date=dates[signal_idx + 1],
            open=limit_px,
            high=limit_px + Decimal("0.20"),
            low=limit_px - Decimal("11.00"),
            close=limit_px - Decimal("10.00"),
            volume=1_500_000,
        ),
        t2_bar=PriceBar(
            security_id=1,
            bar_date=dates[signal_idx + 2],
            open=limit_px - Decimal("10.00"),
            high=limit_px + Decimal("2.50"),
            low=limit_px - Decimal("10.50"),
            close=limit_px + Decimal("2.00"),
            volume=1_500_000,
        ),
        t3_bar=PriceBar(
            security_id=1,
            bar_date=dates[signal_idx + 3],
            open=limit_px + Decimal("2.00"),
            high=limit_px + Decimal("2.50"),
            low=limit_px,
            close=limit_px + Decimal("2.20"),
            volume=1_500_000,
        ),
    )

    # BBB misses on t+1 (low > limit_px), eligible on t+2 (under drawdown!) and t+3 (recovered)
    bbb_bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, security_id=2, spike_high=Decimal("175.00"))
    bbb_bars[signal_idx - 5] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx - 5],
        open=Decimal("92.00"),
        high=Decimal("93.00"),
        low=Decimal("90.00"),
        close=Decimal("92.00"),
        volume=1_500_000,
    )
    bbb_bars[signal_idx + 1] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 1],
        open=limit_px + Decimal("2.00"),
        high=limit_px + Decimal("2.50"),
        low=limit_px + Decimal("1.00"),
        close=sig_close,
        volume=1_500_000,
    )
    bbb_bars[signal_idx + 2] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 2],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=sig_close,
        volume=1_500_000,
    )
    bbb_bars[signal_idx + 3] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 3],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px + Decimal("0.20"),
        volume=1_500_000,
    )
    bbb = _make_ticker_data(
        ticker="BBB",
        sector_tag="defence",
        bars=bbb_bars,
        features={
            dates[signal_idx]: _force_signal_feature(2, dates[signal_idx], sig_close),
            dates[signal_idx + 1]: TechnicalFeature(
                security_id=2,
                as_of_date=dates[signal_idx + 1],
                rsi_14=Decimal("78.0000"),
                sma_50=sig_close - Decimal("5.00"),
                sma_200=sig_close - Decimal("10.00"),
                volume_trend=Decimal("1.5000"),
            ),
            dates[signal_idx + 2]: TechnicalFeature(
                security_id=2,
                as_of_date=dates[signal_idx + 2],
                rsi_14=Decimal("78.0000"),
                sma_50=sig_close - Decimal("5.00"),
                sma_200=sig_close - Decimal("10.00"),
                volume_trend=Decimal("1.5000"),
            ),
        },
        earnings=[EarningsEvent(security_id=2, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(2, dates[0])],
    )

    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 3],
        tickers_data=[aaa, bbb],
    )

    halt_res = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("25000.00"),
            risk_percentage=Decimal("0.04"),
            drawdown_throttle_pct=Decimal("0.01"),
            drawdown_throttle_mode="halt",
        ),
    )
    halt_by_ticker = {trade.ticker: trade for trade in halt_res.trades}
    assert halt_by_ticker["BBB"].fill_date == dates[signal_idx + 3]

    scale_res = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("25000.00"),
            risk_percentage=Decimal("0.04"),
            drawdown_throttle_pct=Decimal("0.01"),
            drawdown_throttle_mode="scale_risk",
            drawdown_risk_multiplier=Decimal("0.5"),
        ),
    )
    scale_by_ticker = {trade.ticker: trade for trade in scale_res.trades}
    assert scale_by_ticker["BBB"].fill_date == dates[signal_idx + 2]
    assert scale_by_ticker["BBB"].shares == halt_by_ticker["BBB"].shares // 2


def test_310_portfolio_ablation_capped_vs_uncapped_drawdown_and_sector_concentration():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    sig_close = Decimal("121.00")
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    swing_low = Decimal("90.00")

    tickers_data: list[TickerMarketData] = []
    # 4 correlated AI tickers stop out together on t+2; 2 defence tickers hold and hit TP1 on t+3
    ai_specs = [
        ("NVDA", 1, Decimal("186.00")),
        ("AMD", 2, Decimal("184.00")),
        ("PLTR", 3, Decimal("181.00")),
        ("MRVL", 4, Decimal("179.00")),
    ]
    for ticker, sec_id, spike_high in ai_specs:
        tickers_data.append(
            _make_310_contender_ticker(
                ticker=ticker,
                sec_id=sec_id,
                sector_tag="ai",
                dates=dates,
                signal_idx=signal_idx,
                spike_high=spike_high,
                swing_low=swing_low,
                t1_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 1],
                    open=limit_px,
                    high=limit_px + Decimal("0.50"),
                    low=limit_px - Decimal("0.50"),
                    close=limit_px,
                    volume=1_500_000,
                ),
                t2_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 2],
                    open=limit_px - Decimal("1.00"),
                    high=limit_px,
                    low=swing_low - Decimal("1.00"),
                    close=swing_low,
                    volume=1_500_000,
                ),
                t3_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 3],
                    open=swing_low,
                    high=swing_low + Decimal("2.00"),
                    low=swing_low - Decimal("1.00"),
                    close=swing_low + Decimal("1.00"),
                    volume=1_500_000,
                ),
            )
        )

    for ticker, sec_id, spike_high in [("LMT", 5, Decimal("183.00")), ("NOC", 6, Decimal("180.00"))]:
        tickers_data.append(
            _make_310_contender_ticker(
                ticker=ticker,
                sec_id=sec_id,
                sector_tag="defence",
                dates=dates,
                signal_idx=signal_idx,
                spike_high=spike_high,
                swing_low=swing_low,
                t1_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 1],
                    open=limit_px,
                    high=limit_px + Decimal("0.50"),
                    low=limit_px - Decimal("0.50"),
                    close=limit_px,
                    volume=1_500_000,
                ),
                t2_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 2],
                    open=limit_px,
                    high=limit_px + Decimal("2.00"),
                    low=limit_px - Decimal("0.50"),
                    close=limit_px + Decimal("1.50"),
                    volume=1_500_000,
                ),
                t3_bar=PriceBar(
                    security_id=sec_id,
                    bar_date=dates[signal_idx + 3],
                    open=spike_high,
                    high=spike_high + Decimal("2.00"),
                    low=spike_high - Decimal("1.00"),
                    close=spike_high + Decimal("1.00"),
                    volume=1_500_000,
                ),
            )
        )

    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 3],
        tickers_data=tickers_data,
    )

    uncapped = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("20000.00"),
            risk_percentage=Decimal("0.02"),
            phase1_max_drawdown_cap_eur=Decimal("1000.00"),
            slot_ranking="ticker_asc",
            tp1_partial_exit_pct=Decimal("1.0"),
        ),
    )
    capped = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("20000.00"),
            risk_percentage=Decimal("0.02"),
            phase1_max_drawdown_cap_eur=Decimal("1000.00"),
            max_portfolio_heat_pct=Decimal("0.06"),
            max_positions_per_sector=2,
            max_open_positions=6,
            slot_ranking="risk_reward_x_confidence",
            tp1_partial_exit_pct=Decimal("1.0"),
        ),
    )

    uncapped_ai_peak = _peak_sector_concurrent_positions(uncapped.trades, "ai")
    capped_ai_peak = _peak_sector_concurrent_positions(capped.trades, "ai")
    assert uncapped_ai_peak == 4
    assert capped_ai_peak <= 2
    assert capped_ai_peak < uncapped_ai_peak
    assert capped.metrics.max_drawdown_eur < uncapped.metrics.max_drawdown_eur
    assert uncapped.metrics.exceeded_drawdown_cap is True
    assert capped.metrics.exceeded_drawdown_cap is False
    assert capped.metrics.phase1_drawdown_cap_eur == Decimal("1000.0000")


def _make_flat_anchor_bars(
    dates: list[date],
    *,
    security_id: int,
    signal_idx: int,
    anchor_close: Decimal,
    spike_high: Decimal,
    swing_low: Decimal,
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    start_close = anchor_close - (Decimal("0.10") * Decimal(signal_idx))
    for idx, bar_date in enumerate(dates):
        close = start_close + (Decimal("0.10") * Decimal(idx))
        high = close + Decimal("0.80")
        low = close - Decimal("0.80")
        open_px = close - Decimal("0.20")
        if idx == signal_idx - 10:
            high = spike_high
        if idx == signal_idx - 5:
            low = swing_low
        if idx == signal_idx:
            open_px = anchor_close - Decimal("0.50")
            close = anchor_close
            high = anchor_close + Decimal("0.50")
            low = anchor_close - Decimal("0.50")
        vol = 1_000_000 if idx < signal_idx - 19 else 1_500_000
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=open_px,
                high=high,
                low=low,
                close=close,
                volume=vol,
            )
        )
    return bars


def test_310_gap_down_fill_uses_entry_price_for_intraday_heat_equity():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205

    # AAA closes at 100 on t, gaps down to open=50 on t+1 (50 shares, stop=40 -> 500 EUR risk, true equity 10,000)
    aaa_bars = _make_flat_anchor_bars(
        dates,
        security_id=1,
        signal_idx=signal_idx,
        anchor_close=Decimal("100.00"),
        spike_high=Decimal("200.00"),
        swing_low=Decimal("40.00"),
    )
    aaa_bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=Decimal("50.00"),
        high=Decimal("52.00"),
        low=Decimal("48.00"),
        close=Decimal("51.00"),
        volume=1_500_000,
    )
    aaa_tmd = _make_ticker_data(
        ticker="AAA",
        sector_tag="ai",
        bars=aaa_bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], Decimal("100.00"))},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )

    # BBB closes at 500 on t, opens at 500 on t+1 (10 shares via max_position_size_eur=5100, stop=485 -> 150 EUR risk).
    # Combined risk = 500 + 150 = 650 EUR > 6% of true 10,000 EUR equity (600 EUR), whereas phantom valuation at
    # AAA's prior close (100) would inflate intraday equity to 12,500 EUR (6% = 750 EUR) and wrongly admit BBB.
    bbb_bars = _make_flat_anchor_bars(
        dates,
        security_id=2,
        signal_idx=signal_idx,
        anchor_close=Decimal("500.00"),
        spike_high=Decimal("535.00"),
        swing_low=Decimal("485.00"),
    )
    bbb_bars[signal_idx + 1] = PriceBar(
        security_id=2,
        bar_date=dates[signal_idx + 1],
        open=Decimal("500.00"),
        high=Decimal("505.00"),
        low=Decimal("498.00"),
        close=Decimal("502.00"),
        volume=1_500_000,
    )
    bbb_tmd = _make_ticker_data(
        ticker="BBB",
        sector_tag="defence",
        bars=bbb_bars,
        features={dates[signal_idx]: _force_signal_feature(2, dates[signal_idx], Decimal("500.00"))},
        earnings=[EarningsEvent(security_id=2, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(2, dates[0])],
    )

    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 1],
        tickers_data=[aaa_tmd, bbb_tmd],
    )
    res = run_walk_forward_simulation(
        dataset,
        BacktestStrategyConfig(
            account_size_eur=Decimal("10000.00"),
            risk_percentage=Decimal("0.31"),
            max_position_size_eur=Decimal("5100.00"),
            max_portfolio_heat_pct=Decimal("0.06"),
            slot_ranking="ticker_asc",
            cost_model=BacktestCostModel(
                slippage_bps=Decimal("0"),
                spread_bps=Decimal("0"),
                fx_fee_bps=Decimal("0"),
                commission_per_order_eur=Decimal("0"),
            ),
        ),
    )
    assert [trade.ticker for trade in res.trades] == ["AAA"]


def test_simulator_r_multiple_and_fx_parity_with_risk_engine():
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("125.00"))
    sig_close = Decimal(str(bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("0.50"),
        low=limit_px - Decimal("0.50"),
        close=limit_px + Decimal("0.20"),
        volume=1_500_000,
    )

    data = _make_ticker_data(
        ticker="NVDA",
        bars=bars,
        features={dates[signal_idx]: _force_signal_feature(1, dates[signal_idx], sig_close)},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dataset = _make_dataset(start_date=dates[signal_idx], as_of_date=dates[signal_idx + 1], tickers_data=[data])

    # swing_high_60 rejects low swing high under entry_high anchor
    swing_res = run_walk_forward_simulation(dataset, BacktestStrategyConfig(tp1_policy="swing_high_60"))
    assert swing_res.metrics.total_trades == 0

    # r_multiple unblocks breakout and matches calculate_risk_levels with fx_usd_per_eur = 1 / fx_eur_per_usd
    fx_eur_per_usd = Decimal("0.80")
    cfg = BacktestStrategyConfig(
        account_size_eur=Decimal("12000.00"),
        risk_percentage=Decimal("0.01"),
        max_position_size_eur=Decimal("2000.00"),
        fx_eur_per_usd=fx_eur_per_usd,
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.5"),
        tp2_r_multiple=Decimal("2.5"),
    )
    sim_res = run_walk_forward_simulation(dataset, cfg)
    assert sim_res.metrics.total_trades == 1
    trade = sim_res.trades[0]

    risk_levels = calculate_risk_levels(
        bars[: signal_idx + 1],
        RiskConfig(
            capital_eur=cfg.account_size_eur,
            risk_per_trade_pct=cfg.risk_percentage,
            max_position_size_eur=cfg.max_position_size_eur,
            currency="USD",
            eur_usd=Decimal("1") / fx_eur_per_usd,
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
            tp2_r_multiple=Decimal("2.5"),
        ),
    )
    assert risk_levels is not None and not hasattr(risk_levels, "reason")
    assert trade.limit_price == risk_levels.entry_high
    assert trade.initial_stop_loss == risk_levels.stop_loss
    assert trade.take_profit_1 == risk_levels.take_profit_1
    assert trade.take_profit_2 == risk_levels.take_profit_2
    assert trade.risk_reward == risk_levels.risk_reward
    assert trade.shares == risk_levels.shares


@pytest.mark.parametrize("sma_50_value", [Decimal("121.00"), Decimal("125.00"), None])
def test_simulator_skips_pullback_or_missing_sma50_even_with_high_score(sma_50_value: Optional[Decimal]) -> None:
    dates = _weekday_dates(date(2025, 1, 2), 215)
    signal_idx = 205
    bars = _seed_signal_bars_with_high_tp1(dates, signal_idx=signal_idx, spike_high=Decimal("140.00"))
    sig_close = Decimal(str(bars[signal_idx].close))
    limit_px = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    bars[signal_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[signal_idx + 1],
        open=limit_px,
        high=limit_px + Decimal("1.00"),
        low=limit_px - Decimal("1.00"),
        close=limit_px + Decimal("0.50"),
        volume=1_500_000,
    )
    pullback_feature = TechnicalFeature(
        security_id=1,
        as_of_date=dates[signal_idx],
        rsi_14=Decimal("55.0000"),
        sma_50=sma_50_value,
        sma_200=sig_close - Decimal("10.00"),
        volume_trend=Decimal("1.5000"),
    )
    data = _make_ticker_data(
        ticker="PULL",
        bars=bars,
        features={dates[signal_idx]: pullback_feature},
        earnings=[EarningsEvent(security_id=1, report_date=dates[signal_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_make_healthy_fundamental(1, dates[0])],
    )
    dataset = _make_dataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 2],
        tickers_data=[data],
    )
    res = run_walk_forward_simulation(dataset, BacktestStrategyConfig())
    assert res.metrics.total_trades == 0
    assert res.trades == []


def test_load_backtest_dataset_skips_fx_only_macro_rows_raw_payload_and_unprojected_obs(db_engine):
    from app.db.models import FundamentalObservation, MacroDaily
    from app.db.repository import upsert_fundamental, upsert_macro_daily_rows
    from app.services.backtest.data_loader import load_backtest_dataset, resolve_vix_as_of

    with Session(db_engine) as session:
        sec = Security(ticker="MEMOPT", name="Memory Opt Corp", exchange="NASDAQ", sector_tag="ai")
        session.add(sec)
        session.commit()
        session.refresh(sec)

    upsert_fundamental(
        Fundamental(
            security_id=sec.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.20"),
            fcf=Decimal("500"),
            debt_to_equity=Decimal("0.40"),
            eps_trend=Decimal("0.15"),
            margins=Decimal("0.25"),
            raw_payload={"huge_sec_blob": "x" * 2048},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            FundamentalObservation(
                security_id=sec.id,
                metric_name="revenue_growth_yoy",
                value=Decimal("0.20"),
                unit="ratio",
                period_start=date(2025, 1, 1),
                period_end=date(2025, 12, 31),
                fiscal_year=2025,
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 1),
                accession_number="accn-proj",
                source_concept="derived:revenue_growth_yoy",
                source_url="sec://accn-proj/revenue_growth_yoy",
                is_derived=True,
            ),
            FundamentalObservation(
                security_id=sec.id,
                metric_name="raw_unprojected_xbrl_metric",
                value=Decimal("999"),
                unit="USD",
                period_start=date(2025, 1, 1),
                period_end=date(2025, 12, 31),
                fiscal_year=2025,
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 1),
                accession_number="accn-raw",
                source_concept="us-gaap:Assets",
                source_url="sec://accn-raw/assets",
                is_derived=False,
            ),
        ],
        engine=db_engine,
    )
    upsert_macro_daily_rows(
        [
            MacroDaily(obs_date=date(2026, 3, 1), vix=Decimal("18.500")),
            MacroDaily(obs_date=date(2026, 3, 2), vix=None, eur_usd=Decimal("1.095000")),
        ],
        engine=db_engine,
    )

    dataset = load_backtest_dataset(
        start_date=date(2026, 2, 1),
        as_of_date=date(2026, 3, 2),
        ticker="MEMOPT",
        engine=db_engine,
    )

    assert resolve_vix_as_of(dataset, date(2026, 3, 2)) == Decimal("18.500")
    ticker_data = dataset.tickers["MEMOPT"]
    assert len(ticker_data.fundamentals) == 1
    assert ticker_data.fundamentals[0].raw_payload == {}
    assert [obs.metric_name for obs in ticker_data.fundamental_observations] == ["revenue_growth_yoy"]


def test_load_backtest_dataset_bounds_pre_start_bars_to_lookback_limit_with_full_parity(db_engine):
    from app.services.backtest.data_loader import (
        LOOKBACK_BAR_LIMIT,
        _load_bars_by_security,
        load_backtest_dataset,
    )

    pre_start_count = 265
    in_window_count = 15
    dates = _weekday_dates(date(2024, 6, 3), pre_start_count + in_window_count)
    start_date = dates[pre_start_count]
    as_of_date = dates[-1]

    with Session(db_engine) as session:
        sec_bound = Security(ticker="BOUND", name="Bounded Corp", exchange="NASDAQ", sector_tag="ai")
        sec_short = Security(ticker="SHORT", name="Short Hist Corp", exchange="NASDAQ", sector_tag="defence")
        session.add(sec_bound)
        session.add(sec_short)
        session.commit()
        session.refresh(sec_bound)
        session.refresh(sec_short)
        assert sec_bound.id is not None
        assert sec_short.id is not None
        bound_id = sec_bound.id
        short_id = sec_short.id

    # Alternating pattern produces deterministic computed RSI/SMA signals without stored TechnicalFeatures.
    bound_bars: list[PriceBar] = []
    running_close = Decimal("100.00")
    for idx, bar_date in enumerate(dates):
        if idx > 0:
            running_close += Decimal("0.60") if idx % 2 == 0 else Decimal("-0.40")
        close_px = running_close
        high_px = close_px + Decimal("0.50")
        if idx == pre_start_count - 10:
            high_px = Decimal("160.00")
        vol = 1_000_000 if idx < pre_start_count - 19 else 2_000_000
        bound_bars.append(
            PriceBar(
                security_id=bound_id,
                bar_date=bar_date,
                open=close_px - Decimal("0.20"),
                high=high_px,
                low=close_px - Decimal("0.50"),
                close=close_px,
                volume=vol,
            )
        )

    short_bars = _make_uptrend_bars(short_id, dates[-115:])
    upsert_price_bars([*bound_bars, *short_bars], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=dates[0], vix=Decimal("17.0"))], engine=db_engine)
    upsert_earnings_events(
        [EarningsEvent(security_id=bound_id, report_date=as_of_date + timedelta(days=45), confirmed=True)],
        engine=db_engine,
    )
    with Session(db_engine) as session:
        session.add(_make_healthy_fundamental(bound_id, dates[0]))
        session.add(_make_healthy_fundamental(short_id, dates[0]))
        session.commit()

        with pytest.raises(ValueError):
            _load_bars_by_security(
                session,
                [bound_id],
                start_date=as_of_date + timedelta(days=1),
                as_of_date=as_of_date,
            )

        unbounded = _load_bars_by_security(session, [bound_id, short_id], as_of_date=as_of_date)
        bounded = _load_bars_by_security(
            session,
            [bound_id, short_id],
            start_date=start_date,
            as_of_date=as_of_date,
        )

    assert len(unbounded[bound_id]) == pre_start_count + in_window_count
    assert len(bounded[bound_id]) == LOOKBACK_BAR_LIMIT + in_window_count
    assert bounded[bound_id][0].bar_date == dates[pre_start_count - LOOKBACK_BAR_LIMIT]
    assert bounded[bound_id][-1].bar_date == as_of_date
    assert len(bounded[short_id]) == 115

    bounded_dataset = load_backtest_dataset(
        start_date=start_date,
        as_of_date=as_of_date,
        ticker="BOUND",
        engine=db_engine,
    )
    loaded_bars = bounded_dataset.tickers["BOUND"].bars
    assert len(loaded_bars) == LOOKBACK_BAR_LIMIT + in_window_count
    assert [bar.bar_date for bar in loaded_bars] == [
        bar.bar_date for bar in bound_bars[pre_start_count - LOOKBACK_BAR_LIMIT:]
    ]

    full_dataset = _make_dataset(
        start_date=start_date,
        as_of_date=as_of_date,
        tickers_data=[
            _make_ticker_data(
                ticker="BOUND",
                bars=bound_bars,
                earnings=[
                    EarningsEvent(
                        security_id=bound_id,
                        report_date=as_of_date + timedelta(days=45),
                        confirmed=True,
                    )
                ],
                fundamentals=[_make_healthy_fundamental(bound_id, dates[0])],
            )
        ],
        vix=Decimal("17.0"),
    )
    cfg = BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=Decimal("1.5"))
    bounded_sim = run_walk_forward_simulation(bounded_dataset, cfg)
    full_sim = run_walk_forward_simulation(full_dataset, cfg)
    assert bounded_sim.metrics == full_sim.metrics
    assert bounded_sim.trades == full_sim.trades
