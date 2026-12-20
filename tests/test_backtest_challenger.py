from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import socket
import threading
from typing import Any

import exchange_calendars as xcals
from fastapi.testclient import TestClient
import httpx
import pandas as pd
import pytest
from sqlmodel import Session, select

from app.api.backtests import get_backtest_engine, get_backtest_settings
from app.db.backtest_repository import count_trade_backtest_snapshots
from app.db.models import (
    EarningsEvent,
    Fundamental,
    FundamentalObservation,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    StrategyBacktestRun,
    TechnicalFeature,
)
from app.db.repository import (
    get_latest_fundamental,
    list_fundamental_observations,
    upsert_earnings_events,
    upsert_fundamental,
    upsert_fundamental_observations,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_features,
)
from app.main import app, get_analysis_engine
from app.schemas.backtest import BacktestCostModel, BacktestStrategyConfig
from app.services.analyzer import analyze
from app.services.backtest.data_loader import (
    BacktestDataset,
    TickerMarketData,
    load_backtest_dataset,
    resolve_fundamental_as_of,
)
from app.services.backtest.runner import run_backtest
from app.services.backtest.simulator import run_walk_forward_simulation
from app.services.fundamental_context import build_fundamental_analysis_request
from app.services.fundamental_pit import resolve_point_in_time_fundamental
from app.services.redaction import sanitize_payload
from app.services.risk import RiskConfig, calculate_risk_levels
from app.services.time_stop import calculate_time_stop_at
from app.settings import Settings, get_settings
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.automation import render_auto_markdown, run_screen_and_trade
from scripts.paper_trading.forseti_client import ForsetiApiClient
from scripts.paper_trading.models import redact_public_text, sanitize_snapshot_payload
from scripts.paper_trading.models import PortfolioRiskConfig
from scripts.paper_trading.planner import parse_forseti_payload
from scripts.paper_trading.runner import execute_signals, render_execution_report


def _xnys_sessions(start: date, count: int) -> list[date]:
    cal = xcals.get_calendar("XNYS")
    sessions = cal.sessions[cal.sessions >= pd.Timestamp(start)]
    return [ts.date() for ts in sessions[:count]]


def _seed_security(db_engine: Any, ticker: str, sector: SectorTag = SectorTag.ai) -> Security:
    with Session(db_engine) as session:
        sec = Security(
            ticker=ticker,
            name=f"{ticker} Corp",
            exchange="NASDAQ",
            sector_tag=sector,
            currency="USD",
            is_active=True,
        )
        session.add(sec)
        session.commit()
        session.refresh(sec)
        return sec


def _obs(
    security_id: int,
    *,
    metric_name: str,
    value: str,
    period_end: date,
    fiscal_period: str,
    form_type: str,
    filed_at: date | None,
    accession_number: str,
    unit: str = "ratio",
) -> FundamentalObservation:
    return FundamentalObservation(
        security_id=security_id,
        metric_name=metric_name,
        value=Decimal(value),
        unit=unit,
        period_start=date(period_end.year, 1, 1),
        period_end=period_end,
        fiscal_year=period_end.year,
        fiscal_period=fiscal_period,
        form_type=form_type,
        filed_at=filed_at,
        accession_number=accession_number,
        source_concept=f"derived:{metric_name}",
        source_url=f"sec://{accession_number}/{metric_name}",
        is_derived=True,
    )


def _make_signal_bars(
    dates: list[date],
    *,
    signal_idx: int,
    security_id: int = 1,
    spike_high: Decimal = Decimal("140.00"),
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        close = Decimal("100.00") + Decimal("0.10") * Decimal(idx)
        open_px = close - Decimal("0.20")
        high = close + Decimal("0.80")
        low = close - Decimal("0.80")
        if idx == signal_idx - 10:
            high = spike_high
        if idx == signal_idx:
            open_px = Decimal("120.00")
            close = Decimal("121.00")
            high = Decimal("121.50")
            low = Decimal("119.50")
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=open_px,
                high=high,
                low=low,
                close=close,
                volume=1_500_000,
            )
        )
    return bars


def _feature(security_id: int, as_of: date, rsi: Decimal = Decimal("55.0")) -> TechnicalFeature:
    return TechnicalFeature(
        security_id=security_id,
        as_of_date=as_of,
        rsi_14=rsi,
        sma_50=Decimal("115.00"),
        sma_200=Decimal("110.00"),
        volume_trend=Decimal("1.5000"),
    )


def _ticker_data(
    *,
    ticker: str,
    sector_tag: str,
    bars: list[PriceBar],
    features: dict[date, TechnicalFeature],
    earnings: list[EarningsEvent],
    fundamentals: list[Fundamental],
) -> TickerMarketData:
    sorted_bars = tuple(sorted(bars, key=lambda b: b.bar_date))
    sorted_earnings = tuple(sorted(earnings, key=lambda e: e.report_date))
    sorted_funds = tuple(sorted(fundamentals, key=lambda f: f.as_of_date))
    return TickerMarketData(
        ticker=ticker,
        sector_tag=sector_tag,
        is_active=True,
        bars=sorted_bars,
        bar_dates=tuple(b.bar_date for b in sorted_bars),
        bar_by_date={b.bar_date: b for b in sorted_bars},
        stored_features_by_date=features,
        earnings_dates=tuple(e.report_date for e in sorted_earnings),
        earnings_by_date={e.report_date: e for e in sorted_earnings},
        has_projected_observations=False,
        fundamental_observations=(),
        fundamentals=sorted_funds,
        fundamental_dates=tuple(f.as_of_date for f in sorted_funds),
    )


def _dataset(
    *,
    start_date: date,
    as_of_date: date,
    tickers_data: list[TickerMarketData],
    macro_date: date,
) -> BacktestDataset:
    sessions = sorted(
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
        tickers={d.ticker: d for d in sorted(tickers_data, key=lambda x: x.ticker)},
        macro_dates=(macro_date,),
        macro_vix_by_date={macro_date: Decimal("16.50")},
        sessions=tuple(sessions),
    )


def _healthy_fundamental(security_id: int, as_of: date) -> Fundamental:
    return Fundamental(
        security_id=security_id,
        as_of_date=as_of,
        revenue_growth=Decimal("0.30"),
        fcf=Decimal("1000000000.00"),
        debt_to_equity=Decimal("0.30"),
        eps_trend=Decimal("0.20"),
        margins=Decimal("0.25"),
        raw_payload={},
    )


def test_pit_boundaries_and_cross_loader_parity(db_engine: Any) -> None:
    sec = _seed_security(db_engine, "CHLPIT")
    assert sec.id is not None
    upsert_fundamental_observations(
        [
            _obs(
                sec.id,
                metric_name="debt_to_equity",
                value="0.44",
                period_end=date(2024, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=None,
                accession_number="fy24-null",
            ),
            _obs(
                sec.id,
                metric_name="net_margin",
                value="0.11",
                period_end=date(2025, 9, 30),
                fiscal_period="Q3",
                form_type="10-Q",
                filed_at=date(2025, 11, 5),
                accession_number="q3-explicit",
            ),
            _obs(
                sec.id,
                metric_name="net_margin",
                value="0.22",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="fy25-explicit",
            ),
            _obs(
                sec.id,
                metric_name="net_margin",
                value="0.99",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K/A",
                filed_at=date(2026, 4, 1),
                accession_number="fy25-restated",
            ),
            _obs(
                sec.id,
                metric_name="revenue_growth_yoy",
                value="0.33",
                period_end=date(2026, 3, 31),
                fiscal_period="Q1",
                form_type="10-Q",
                filed_at=None,
                accession_number="q1-26-null",
            ),
        ],
        engine=db_engine,
    )
    upsert_fundamental(
        Fundamental(
            security_id=sec.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.77"),
            fcf=Decimal("123.00"),
            margins=Decimal("0.88"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental(
        Fundamental(
            security_id=sec.id,
            as_of_date=date(2026, 3, 31),
            fcf=Decimal("999.00"),
            raw_payload={},
        ),
        engine=db_engine,
    )

    dataset = load_backtest_dataset(
        start_date=date(2025, 1, 2),
        as_of_date=date(2026, 6, 1),
        ticker="CHLPIT",
        engine=db_engine,
    )
    tmd = dataset.tickers["CHLPIT"]

    expectations = [
        (date(2025, 3, 30), None, None, None),
        (date(2025, 3, 31), date(2024, 12, 31), None, None),
        (date(2026, 2, 9), date(2025, 9, 30), Decimal("0.110000"), None),
        (date(2026, 2, 10), date(2025, 12, 31), Decimal("0.220000"), Decimal("123.0000")),
        (date(2026, 3, 31), date(2025, 12, 31), Decimal("0.220000"), Decimal("123.0000")),
        (date(2026, 4, 1), date(2025, 12, 31), Decimal("0.990000"), Decimal("123.0000")),
        (date(2026, 5, 14), date(2025, 12, 31), Decimal("0.990000"), Decimal("123.0000")),
        (date(2026, 5, 15), date(2026, 3, 31), Decimal("0.990000"), Decimal("999.0000")),
    ]
    for check_date, exp_period, exp_margin, exp_fcf in expectations:
        pit = resolve_point_in_time_fundamental("CHLPIT", as_of_date=check_date, engine=db_engine)
        repo = get_latest_fundamental("CHLPIT", engine=db_engine, as_of_date=check_date)
        dl = resolve_fundamental_as_of(tmd, check_date)
        ctx = build_fundamental_analysis_request(
            "CHLPIT",
            f"run-{check_date.isoformat()}",
            as_of=check_date,
            engine=db_engine,
            retriever=lambda *_args: [],
            snapshot_at=datetime.combine(check_date, datetime.max.time(), tzinfo=timezone.utc),
        )
        assert (pit.as_of_date if pit else None) == exp_period
        assert (repo.as_of_date if repo else None) == exp_period
        assert (dl.as_of_date if dl else None) == exp_period
        assert ctx.deterministic_result.as_of_date == exp_period
        assert (repo.margins if repo else None) == exp_margin
        assert (dl.margins if dl else None) == exp_margin
        assert (repo.fcf if repo else None) == exp_fcf
        assert (dl.fcf if dl else None) == exp_fcf

    pre_restatement = list_fundamental_observations(
        "CHLPIT",
        metric_name="net_margin",
        authoritative_only=True,
        as_of_date=date(2026, 3, 31),
        engine=db_engine,
    )
    assert [obs.accession_number for obs in pre_restatement] == ["fy25-explicit", "q3-explicit"]


def test_simulator_zero_single_bar_expensive_stock_and_differential_parity(
    db_engine: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dates = _xnys_sessions(date(2025, 1, 2), 215)
    empty_ds = BacktestDataset(
        start_date=dates[0],
        as_of_date=dates[0],
        tickers={},
        macro_dates=(),
        macro_vix_by_date={},
        sessions=(),
    )
    empty_res = run_walk_forward_simulation(empty_ds, BacktestStrategyConfig())
    assert empty_res.metrics.total_trades == 0
    assert empty_res.metrics.win_rate is None
    assert empty_res.metrics.ending_equity_eur == Decimal("10000.0000")

    single_bar = PriceBar(
        security_id=1,
        bar_date=dates[0],
        open=Decimal("100.00"),
        high=Decimal("101.00"),
        low=Decimal("99.00"),
        close=Decimal("100.00"),
        volume=1_000_000,
    )
    one_tmd = _ticker_data(
        ticker="ONE",
        sector_tag="ai",
        bars=[single_bar],
        features={},
        earnings=[],
        fundamentals=[],
    )
    one_res = run_walk_forward_simulation(
        _dataset(start_date=dates[0], as_of_date=dates[0], tickers_data=[one_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(),
    )
    assert one_res.metrics.sessions_evaluated == 1
    assert one_res.metrics.total_trades == 0

    exp_bars = [
        PriceBar(
            security_id=1,
            bar_date=d,
            open=Decimal("5000.00") + Decimal("5.00") * Decimal(idx),
            high=Decimal("5020.00") + Decimal("5.00") * Decimal(idx),
            low=Decimal("4980.00") + Decimal("5.00") * Decimal(idx),
            close=Decimal("5000.00") + Decimal("5.00") * Decimal(idx),
            volume=2_000_000,
        )
        for idx, d in enumerate(dates[:210])
    ]
    exp_bars[195] = PriceBar(
        security_id=1,
        bar_date=dates[195],
        open=Decimal("6000.00"),
        high=Decimal("9000.00"),
        low=Decimal("5900.00"),
        close=Decimal("6000.00"),
        volume=2_000_000,
    )
    exp_tmd = _ticker_data(
        ticker="EXP",
        sector_tag="ai",
        bars=exp_bars,
        features={dates[205]: _feature(1, dates[205])},
        earnings=[EarningsEvent(security_id=1, report_date=dates[205] + timedelta(days=45), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )
    exp_res = run_walk_forward_simulation(
        _dataset(start_date=dates[205], as_of_date=dates[209], tickers_data=[exp_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(account_size_eur=Decimal("1000.00"), risk_percentage=Decimal("0.01")),
    )
    assert exp_res.metrics.total_trades == 0

    sec = _seed_security(db_engine, "DIFF")
    assert sec.id is not None
    diff_bars = _make_signal_bars(dates, signal_idx=205, security_id=sec.id, spike_high=Decimal("140.00"))
    diff_bars[206] = PriceBar(
        security_id=sec.id,
        bar_date=dates[206],
        open=Decimal("122.00"),
        high=Decimal("125.00"),
        low=Decimal("120.00"),
        close=Decimal("123.00"),
        volume=1_500_000,
    )
    upsert_price_bars(diff_bars, engine=db_engine)
    upsert_fundamental(_healthy_fundamental(sec.id, dates[0]), engine=db_engine)
    upsert_macro_daily_rows(
        [MacroDaily(obs_date=dates[0], vix=Decimal("16.50"), eur_usd=Decimal("1.0"))],
        engine=db_engine,
    )
    upsert_earnings_events(
        [EarningsEvent(security_id=sec.id, report_date=dates[205] + timedelta(days=45), confirmed=True)],
        engine=db_engine,
    )
    upsert_technical_features([_feature(sec.id, dates[205])], engine=db_engine)

    with monkeypatch.context() as mp:
        mp.setenv("TP1_POLICY", "swing_high_60")
        get_settings.cache_clear()
        try:
            ref = analyze("DIFF", engine=db_engine, today=dates[205])
        finally:
            get_settings.cache_clear()
    get_settings.cache_clear()

    bt = run_backtest(
        mode="single_ticker",
        ticker="DIFF",
        start_date=dates[205],
        as_of_date=dates[206],
        use_cache=False,
        engine=db_engine,
    )
    assert ref.decision == "trade" and ref.entry_range is not None and ref.take_profit is not None
    trade = bt.trades[0]
    assert Decimal(str(ref.entry_range[1])) == trade.limit_price
    assert Decimal(str(ref.stop_loss)) == trade.initial_stop_loss
    assert Decimal(str(ref.take_profit[0])) == trade.take_profit_1
    assert Decimal(str(ref.take_profit[1])) == trade.take_profit_2
    assert Decimal(str(ref.risk_reward)) == trade.risk_reward
    assert ref.shares == trade.shares
    assert Decimal(str(ref.confidence)) == trade.confidence
    assert ref.time_stop_at == trade.time_stop_at

    with monkeypatch.context() as mp:
        mp.setenv("TP1_POLICY", "r_multiple")
        mp.setenv("TP1_R_MULTIPLE", "1.5")
        get_settings.cache_clear()
        try:
            ref_r = analyze("DIFF", engine=db_engine, today=dates[205])
        finally:
            get_settings.cache_clear()
    get_settings.cache_clear()

    bt_r = run_backtest(
        mode="single_ticker",
        ticker="DIFF",
        start_date=dates[205],
        as_of_date=dates[206],
        strategy_config=BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=Decimal("1.5")),
        use_cache=False,
        engine=db_engine,
    )
    assert ref_r.decision == "trade" and ref_r.entry_range is not None and ref_r.take_profit is not None
    trade_r = bt_r.trades[0]
    assert Decimal(str(ref_r.entry_range[1])) == trade_r.limit_price
    assert Decimal(str(ref_r.stop_loss)) == trade_r.initial_stop_loss
    assert Decimal(str(ref_r.take_profit[0])) == trade_r.take_profit_1
    assert Decimal(str(ref_r.take_profit[1])) == trade_r.take_profit_2
    assert Decimal(str(ref_r.risk_reward)) == trade_r.risk_reward
    assert ref_r.shares == trade_r.shares
    assert Decimal(str(ref_r.confidence)) == trade_r.confidence
    assert ref_r.time_stop_at == trade_r.time_stop_at


def test_simulator_limit_equality_fill_date_gap_same_bar_tp_and_xnys_holidays() -> None:
    dates = _xnys_sessions(date(2025, 1, 2), 265)
    sig_idx = next(i for i, d in enumerate(dates) if d >= date(2025, 11, 20))
    base_bars = _make_signal_bars(dates, signal_idx=sig_idx, spike_high=Decimal("140.00"))
    levels = calculate_risk_levels(
        base_bars[: sig_idx + 1],
        RiskConfig(capital_eur=Decimal("10000.00"), risk_per_trade_pct=Decimal("0.01")),
    )
    assert levels is not None and hasattr(levels, "entry_high")
    lim = getattr(levels, "entry_high")
    sl = getattr(levels, "stop_loss")

    lim_bars = list(base_bars)
    lim_bars[sig_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 1],
        open=lim + Decimal("1.00"),
        high=lim + Decimal("2.00"),
        low=lim + Decimal("0.01"),
        close=lim + Decimal("0.50"),
        volume=1_500_000,
    )
    lim_bars[sig_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 2],
        open=lim + Decimal("0.50"),
        high=lim + Decimal("1.00"),
        low=lim,
        close=lim + Decimal("0.20"),
        volume=1_500_000,
    )
    lim_tmd = _ticker_data(
        ticker="LIM",
        sector_tag="ai",
        bars=lim_bars,
        features={
            dates[sig_idx]: _feature(1, dates[sig_idx]),
            dates[sig_idx + 1]: _feature(1, dates[sig_idx + 1], rsi=Decimal("78.0")),
        },
        earnings=[EarningsEvent(security_id=1, report_date=dates[sig_idx] + timedelta(days=120), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )
    lim_res = run_walk_forward_simulation(
        _dataset(start_date=dates[sig_idx], as_of_date=dates[sig_idx + 2], tickers_data=[lim_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(),
    )
    assert lim_res.trades[0].fill_date == dates[sig_idx + 2]
    assert lim_res.trades[0].entry_fill_price == lim

    gap_bars = list(base_bars)
    gap_bars[sig_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 1],
        open=sl - Decimal("3.00"),
        high=sl - Decimal("1.00"),
        low=sl - Decimal("4.00"),
        close=sl - Decimal("2.00"),
        volume=1_500_000,
    )
    gap_tmd = _ticker_data(
        ticker="GAP",
        sector_tag="ai",
        bars=gap_bars,
        features={dates[sig_idx]: _feature(1, dates[sig_idx])},
        earnings=[EarningsEvent(security_id=1, report_date=dates[sig_idx] + timedelta(days=120), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )
    gap_res = run_walk_forward_simulation(
        _dataset(start_date=dates[sig_idx], as_of_date=dates[sig_idx + 1], tickers_data=[gap_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(),
    )
    assert gap_res.trades[0].exit_reason == "gap_through_stop"
    assert gap_res.trades[0].fill_date == gap_res.trades[0].exit_date == dates[sig_idx + 1]
    assert gap_res.trades[0].net_pnl_eur < Decimal("0")

    tp_bars = list(base_bars)
    tp_bars[sig_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 1],
        open=lim,
        high=lim + Decimal("0.50"),
        low=lim - Decimal("0.50"),
        close=lim,
        volume=1_500_000,
    )
    tp_bars[sig_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 2],
        open=lim + Decimal("1.00"),
        high=Decimal("160.00"),
        low=lim,
        close=Decimal("158.00"),
        volume=1_500_000,
    )
    tp_tmd = _ticker_data(
        ticker="TP12",
        sector_tag="ai",
        bars=tp_bars,
        features={dates[sig_idx]: _feature(1, dates[sig_idx])},
        earnings=[EarningsEvent(security_id=1, report_date=dates[sig_idx] + timedelta(days=120), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )
    tp_res = run_walk_forward_simulation(
        _dataset(start_date=dates[sig_idx], as_of_date=dates[sig_idx + 2], tickers_data=[tp_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
            tp2_r_multiple=Decimal("2.5"),
            fx_eur_per_usd=Decimal("0.85"),
            cost_model=BacktestCostModel(fx_fee_bps=Decimal("15"), commission_per_order_eur=Decimal("2.50")),
        ),
    )
    assert tp_res.trades[0].tp1_hit is True
    assert tp_res.trades[0].exit_reason == "take_profit_2"
    assert tp_res.trades[0].tp1_exit_date == tp_res.trades[0].exit_date
    assert tp_res.metrics.net_return_after_costs_pct <= tp_res.metrics.gross_return_pct

    ts_bars = list(base_bars)
    ts_bars[sig_idx + 1] = tp_bars[sig_idx + 1]
    for off in range(2, 46):
        if sig_idx + off >= len(ts_bars):
            break
        ts_bars[sig_idx + off] = PriceBar(
            security_id=1,
            bar_date=dates[sig_idx + off],
            open=lim,
            high=lim + Decimal("1.00"),
            low=sl + Decimal("1.00"),
            close=lim + Decimal("0.50"),
            volume=1_500_000,
        )
    ts_tmd = _ticker_data(
        ticker="XMAS",
        sector_tag="ai",
        bars=ts_bars,
        features={dates[sig_idx]: _feature(1, dates[sig_idx])},
        earnings=[EarningsEvent(security_id=1, report_date=dates[sig_idx] + timedelta(days=150), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )
    ts_res = run_walk_forward_simulation(
        _dataset(start_date=dates[sig_idx], as_of_date=dates[-1], tickers_data=[ts_tmd], macro_date=dates[0]),
        BacktestStrategyConfig(),
    )
    assert ts_res.trades[0].exit_reason == "time_stop"
    assert ts_res.trades[0].exit_date == calculate_time_stop_at(dates[sig_idx])


def test_simulator_drawdown_cap_exact_boundary_and_portfolio_contention() -> None:
    dates = _xnys_sessions(date(2025, 1, 2), 215)
    base_bars = _make_signal_bars(dates, signal_idx=205, spike_high=Decimal("140.00"))
    base_bars[200] = PriceBar(
        security_id=1,
        bar_date=dates[200],
        open=Decimal("110.00"),
        high=Decimal("115.00"),
        low=Decimal("80.00"),
        close=Decimal("110.00"),
        volume=1_500_000,
    )

    for drop, expected_exceeded in [(Decimal("9.99"), False), (Decimal("10.00"), False), (Decimal("10.01"), True)]:
        dd_bars = list(base_bars)
        dd_bars[206] = PriceBar(
            security_id=1,
            bar_date=dates[206],
            open=Decimal("100.00"),
            high=Decimal("101.00"),
            low=Decimal("100.00") - drop,
            close=Decimal("100.00") - drop,
            volume=1_500_000,
        )
        dd_tmd = _ticker_data(
            ticker="DD",
            sector_tag="ai",
            bars=dd_bars,
            features={dates[205]: _feature(1, dates[205])},
            earnings=[EarningsEvent(security_id=1, report_date=dates[205] + timedelta(days=45), confirmed=True)],
            fundamentals=[_healthy_fundamental(1, dates[0])],
        )
        cfg = BacktestStrategyConfig(
            account_size_eur=Decimal("15000.00"),
            risk_percentage=Decimal("0.30"),
            max_position_size_eur=Decimal("12342.00"),
            tp1_policy="r_multiple",
            tp1_r_multiple=Decimal("1.5"),
            cost_model=BacktestCostModel(
                slippage_bps=Decimal("0"),
                spread_bps=Decimal("0"),
                fx_fee_bps=Decimal("0"),
                commission_per_order_eur=Decimal("0"),
            ),
        )
        res = run_walk_forward_simulation(
            _dataset(start_date=dates[205], as_of_date=dates[206], tickers_data=[dd_tmd], macro_date=dates[0]),
            cfg,
        )
        assert res.trades[0].shares == 100
        assert res.metrics.exceeded_drawdown_cap is expected_exceeded

    sig_close = Decimal(str(base_bars[205].close))
    lim = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))
    contenders = []
    for sec_id, ticker in [(1, "CCC"), (2, "AAA"), (3, "BBB")]:
        c_bars = [
            PriceBar(
                security_id=sec_id,
                bar_date=b.bar_date,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
            for b in _make_signal_bars(dates, signal_idx=205, security_id=sec_id, spike_high=Decimal("140.00"))
        ]
        c_bars[206] = PriceBar(
            security_id=sec_id,
            bar_date=dates[206],
            open=lim,
            high=lim + Decimal("0.50"),
            low=lim - Decimal("0.50"),
            close=lim,
            volume=1_500_000,
        )
        contenders.append(
            _ticker_data(
                ticker=ticker,
                sector_tag="ai",
                bars=c_bars,
                features={dates[205]: _feature(sec_id, dates[205])},
                earnings=[EarningsEvent(security_id=sec_id, report_date=dates[205] + timedelta(days=45), confirmed=True)],
                fundamentals=[_healthy_fundamental(sec_id, dates[0])],
            )
        )
    tie_res = run_walk_forward_simulation(
        _dataset(start_date=dates[205], as_of_date=dates[206], tickers_data=contenders, macro_date=dates[0]),
        BacktestStrategyConfig(
            account_size_eur=Decimal("3000.00"),
            risk_percentage=Decimal("0.10"),
            max_position_size_eur=Decimal("1400.00"),
            slot_ranking="confidence_desc",
        ),
    )
    assert [t.ticker for t in tie_res.trades] == ["AAA", "BBB"]
    assert tie_res.metrics.ending_equity_eur >= Decimal("0")


def test_concurrent_portfolio_cache_and_snapshot_replay_idempotency(db_engine: Any) -> None:
    sec = _seed_security(db_engine, "RACE")
    assert sec.id is not None
    dates = _xnys_sessions(date(2025, 1, 2), 215)
    bars = _make_signal_bars(dates, signal_idx=205, security_id=sec.id, spike_high=Decimal("140.00"))
    bars[206] = PriceBar(
        security_id=sec.id,
        bar_date=dates[206],
        open=Decimal("122.00"),
        high=Decimal("125.00"),
        low=Decimal("120.00"),
        close=Decimal("123.00"),
        volume=1_500_000,
    )
    upsert_price_bars(bars, engine=db_engine)
    upsert_fundamental(_healthy_fundamental(sec.id, dates[0]), engine=db_engine)
    upsert_macro_daily_rows(
        [MacroDaily(obs_date=dates[0], vix=Decimal("16.50"), eur_usd=Decimal("1.0"))],
        engine=db_engine,
    )
    upsert_earnings_events(
        [EarningsEvent(security_id=sec.id, report_date=dates[205] + timedelta(days=45), confirmed=True)],
        engine=db_engine,
    )
    upsert_technical_features([_feature(sec.id, dates[205])], engine=db_engine)

    barrier = threading.Barrier(6)

    def _run_port(_idx: int) -> str:
        barrier.wait()
        return run_backtest(
            mode="portfolio",
            start_date=dates[205],
            as_of_date=dates[206],
            use_cache=True,
            engine=db_engine,
        ).run_id

    with ThreadPoolExecutor(max_workers=6) as pool:
        run_ids = list(pool.map(_run_port, range(6)))

    assert len(set(run_ids)) == 1
    with Session(db_engine) as session:
        assert len(session.exec(select(StrategyBacktestRun)).all()) == 1

    local_settings = Settings(_env_file=None, APP_ENV="local", BACKTEST_REQUIRE_AUTH=False)
    app.dependency_overrides[get_backtest_engine] = lambda: db_engine
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    app.dependency_overrides[get_backtest_settings] = lambda: local_settings
    try:
        barrier2 = threading.Barrier(6)

        def _snap_post(idx: int) -> tuple[int, dict[str, Any]]:
            client = TestClient(app)
            barrier2.wait()
            resp = client.post(
                "/backtests/trade-snapshots",
                json={
                    "client_order_id": "race-cid-snapshot-1",
                    "account_mode": "paper",
                    "ticker": "RACE",
                    "broker_order_id": f"brk-{idx}",
                    "start_date": dates[205].isoformat(),
                    "as_of_date": dates[205].isoformat(),
                    "order_plan": {"ticker": "RACE", "qty": 3},
                },
            )
            return resp.status_code, resp.json()

        with ThreadPoolExecutor(max_workers=6) as pool:
            responses = list(pool.map(_snap_post, range(6)))
        assert all(code == 200 for code, _ in responses)
        assert len({body["id"] for _, body in responses}) == 1
        assert count_trade_backtest_snapshots(client_order_id="race-cid-snapshot-1", engine=db_engine) == 1
    finally:
        app.dependency_overrides.clear()


def test_sanitize_payload_preserves_agent_run_id_and_decimals() -> None:
    nested = {
        "Account-Number": "PA3999111222",
        "nested": {
            "apca_api_secret_key": "secret-val",
            "note": (
                "Bearer "
                + ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "payload", "sig"])
                + " PK1234567890ABCDEF AK9876543210ZYXWVU "
                "https://secret-12345.a.run.app user@example.com projects/123456789012"
            ),
            "precision": "0.1234567890",
        },
        "agent_run_id": "550e8400-e29b-41d4-a716-446655440000",
        "client_order_id": "forseti-nvda-550e8400-e29b-41d4-a716-446655440000",
    }
    sanitized_app = sanitize_payload(nested)
    sanitized_cli = sanitize_snapshot_payload(nested)
    assert "Account-Number" not in sanitized_app
    assert "apca_api_secret_key" not in sanitized_app["nested"]
    assert sanitized_app["nested"]["precision"] == "0.1234567890"
    assert sanitized_cli["agent_run_id"] == "550e8400-e29b-41d4-a716-446655440000"
    assert sanitized_app["agent_run_id"] == "550e8400-e29b-41d4-a716-446655440000"


def test_cli_json_preserves_structural_ids_while_scrubbing_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:

    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://secret-12345.a.run.app")
    synthetic_id_token = "Bearer " + ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "aaa", "bbb"])
    monkeypatch.setenv("FORSETI_API_ID_TOKEN", synthetic_id_token)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK1234567890ABCDEF")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "ALPACA_SECRET_999")
    monkeypatch.setenv("FORSETI_PENDING_SNAPSHOT_DIR", str(tmp_path))

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/backtests/trade-snapshots":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": 7,
                    "client_order_id": body["client_order_id"],
                    "account_mode": "paper",
                    "ticker": "NVDA",
                    "broker_order_id": "987654321012",
                    "symbol_backtest_run_id": "11111111-2222-3333-4444-555566667777",
                    "portfolio_backtest_run_id": "aaaaaaaa-bbbb-cccc-dddd-123456789012",
                    "as_of_date": "2026-12-16",
                    "engine_version": "v1.rules.0.backtest.1",
                    "strategy_config_hash": "a" * 64,
                    "survivorship_caveat": "Active UNIVERSE excludes delisted equities.",
                    "symbol_summary": {"total_trades": 2, "net_return_after_costs_pct": "0.1234567890"},
                    "portfolio_summary": {"total_trades": 5, "net_return_after_costs_pct": "0.9876543210"},
                },
            )
        return httpx.Response(404)

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(
                200,
                json={
                    "account_number": "PA3999111222",
                    "status": "ACTIVE",
                    "currency": "USD",
                    "buying_power": "50000.00",
                    "cash": "50000.00",
                    "equity": "50000.00",
                    "portfolio_value": "50000.00",
                    "trading_blocked": False,
                    "account_blocked": False,
                },
            )
        if request.url.path in ("/v2/positions", "/v2/orders") and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "987654321012",
                    "client_order_id": body["client_order_id"],
                    "symbol": body["symbol"],
                    "status": "accepted",
                    "qty": body["qty"],
                    "limit_price": body["limit_price"],
                    "legs": [{}, {}],
                },
            )
        return httpx.Response(404)

    orig_f = cli_main.ForsetiApiClient
    orig_a = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda url, **kw: orig_f(url, transport=httpx.MockTransport(forseti_handler), **kw),
    )
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kw: orig_a(creds, transport=httpx.MockTransport(alpaca_handler), **kw),
    )

    sig_file = tmp_path / "sig.json"
    sig_file.write_text(
        json.dumps(
            {
                "ticker": "NVDA",
                "decision": "trade",
                "entry_range": [100.0, 102.0],
                "stop_loss": 92.0,
                "take_profit": [128.0, 120.0],
                "risk_reward": 3.25,
                "position_size_eur": 510.0,
                "confidence": 0.9,
                "trace_id": "550e8400-e29b-41d4-a716-446655440000",
                "warnings": [
                    "Bearer secret-tok-1 PK1234567890ABCDEF AK9876543210ZYXWVU "
                    "https://secret-12345.a.run.app user@example.com projects/123456789012"
                ],
            }
        ),
        encoding="utf-8",
    )

    rc = cli_main.main(["--input-file", str(sig_file), "--execute", "--json"])
    out_raw = capsys.readouterr().out
    assert rc == 0
    for leaked in ("secret-12345.a.run.app", "secret-tok-1", "PK1234567890ABCDEF", "user@example.com", "PA3999111222"):
        assert leaked not in out_raw
    parsed = json.loads(out_raw)
    item = parsed["results"][0]
    assert item["plan"]["client_order_id"] == "forseti-nvda-550e8400-e29b-41d4-a716-446655440000"
    assert item["submitted_order"]["order_id"] == "987654321012"
    assert item["backtest_snapshot"]["symbol_backtest_run_id"] == "11111111-2222-3333-4444-555566667777"
    assert item["backtest_snapshot"]["portfolio_backtest_run_id"] == "aaaaaaaa-bbbb-cccc-dddd-123456789012"
    assert item["backtest_snapshot"]["symbol_summary"]["net_return_after_costs_pct"] == "0.1234567890"


def test_replay_pending_snapshot_partial_dir_failure_never_calls_alpaca(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(socket, "create_connection", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no net")))
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://secret-12345.a.run.app")
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Alpaca must not be called")),
    )

    p1 = tmp_path / "pending-a.json"
    p2 = tmp_path / "pending-b.json"
    p1.write_text(json.dumps({"client_order_id": "cid-a", "account_mode": "paper", "ticker": "NVDA"}), encoding="utf-8")
    p2.write_text(json.dumps({"client_order_id": "cid-b", "account_mode": "paper", "ticker": "ASML"}), encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["client_order_id"] == "cid-a":
            return httpx.Response(200, json={"id": 1, "client_order_id": "cid-a", "ticker": "NVDA"})
        return httpx.Response(503, json={"detail": "db busy at https://secret-12345.a.run.app"})

    orig_f = cli_main.ForsetiApiClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda url, **kw: orig_f(url, transport=httpx.MockTransport(handler), **kw),
    )

    rc = cli_main.main(["--replay-pending-snapshot", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    assert not p1.exists()
    assert p2.exists()
    assert "secret-12345.a.run.app" not in out

    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"id": 2, "client_order_id": body["client_order_id"], "ticker": body["ticker"]})

    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda url, **kw: orig_f(url, transport=httpx.MockTransport(ok_handler), **kw),
    )
    rc2 = cli_main.main(["--replay-pending-snapshot", str(tmp_path), "--json"])
    assert rc2 == 0
    assert not p2.exists()


def test_render_reports_and_auto_markdown_scrub_nested_secrets(tmp_path: Path) -> None:
    signals = parse_forseti_payload(
        {
            "ticker": "NVDA",
            "decision": "trade",
            "entry_range": [100.0, 102.0],
            "stop_loss": 92.0,
            "take_profit": [128.0, 120.0],
            "risk_reward": 3.25,
            "position_size_eur": 510.0,
            "confidence": 0.9,
            "trace_id": "trace-secret-test",
            "warnings": ["Bearer tok_123 PK1234567890ABCDEF https://secret-12345.a.run.app user@example.com"],
        }
    )

    class _FakeBroker:
        def get_account(self) -> Any:
            from scripts.paper_trading.models import PaperAccount

            return PaperAccount(
                account_number="PA3999111222",
                status="ACTIVE",
                currency="USD",
                buying_power=Decimal("50000"),
                cash=Decimal("50000"),
                equity=Decimal("50000"),
                portfolio_value=Decimal("50000"),
                trading_blocked=False,
                account_blocked=False,
            )

        def list_open_positions(self) -> list[Any]:
            return []

        def list_open_orders(self) -> list[Any]:
            return []

        def submit_bracket_order(self, plan: Any) -> Any:
            from scripts.paper_trading.models import SubmittedOrder

            return SubmittedOrder(
                order_id="ord-1",
                client_order_id=plan.client_order_id,
                symbol=plan.symbol,
                status="accepted",
                qty="5",
            )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/screening":
            return httpx.Response(200, json={"items": [{"ticker": "NVDA", "status": "ok", "decision": "trade"}]})
        if request.url.path == "/analyze":
            return httpx.Response(
                200,
                json={
                    "ticker": "NVDA",
                    "decision": "trade",
                    "entry_range": [100.0, 102.0],
                    "stop_loss": 92.0,
                    "take_profit": [128.0, 120.0],
                    "risk_reward": 3.25,
                    "position_size_eur": 510.0,
                    "confidence": 0.9,
                    "trace_id": "trace-secret-test",
                    "warnings": ["Bearer tok_123 PK1234567890ABCDEF https://secret-12345.a.run.app user@example.com"],
                },
            )
        return httpx.Response(503, json={"detail": "down at https://secret-12345.a.run.app"})

    with ForsetiApiClient("https://secret-12345.a.run.app", transport=httpx.MockTransport(handler)) as forseti:
        exec_report = execute_signals(
            signals, broker=_FakeBroker(), execute=True, forseti=forseti, pending_snapshot_dir=tmp_path
        )
        auto_report = run_screen_and_trade(
            forseti=forseti, broker=_FakeBroker(), execute=True, pending_snapshot_dir=tmp_path
        )

    rendered_txt = render_execution_report(exec_report)
    rendered_md = render_auto_markdown(auto_report)
    for text_out in (rendered_txt, rendered_md, redact_public_text("projects/123456789012")):
        assert "secret-12345.a.run.app" not in text_out
        assert "tok_123" not in text_out
        assert "PK1234567890ABCDEF" not in text_out
        assert "PA3999111222" not in text_out
        assert "123456789012" not in text_out


def test_challenger_310_trade_snapshot_endpoint_and_paper_trading_parity(db_engine: Any) -> None:
    dates = _xnys_sessions(date(2025, 1, 2), 215)
    sig_idx = 205
    sec = _seed_security(db_engine, "NVDA", SectorTag.ai)
    assert sec.id is not None
    bars = _make_signal_bars(dates, signal_idx=sig_idx, security_id=sec.id, spike_high=Decimal("140.00"))
    bars[sig_idx + 1] = PriceBar(
        security_id=sec.id,
        bar_date=dates[sig_idx + 1],
        open=Decimal("122.00"),
        high=Decimal("125.00"),
        low=Decimal("120.00"),
        close=Decimal("123.00"),
        volume=1_500_000,
    )
    upsert_price_bars(bars, engine=db_engine)
    upsert_fundamental(_healthy_fundamental(sec.id, dates[0]), engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=dates[0], vix=Decimal("16.50"))], engine=db_engine)
    upsert_earnings_events(
        [EarningsEvent(security_id=sec.id, report_date=dates[sig_idx] + timedelta(days=45), confirmed=True)],
        engine=db_engine,
    )
    upsert_technical_features([_feature(sec.id, dates[sig_idx])], engine=db_engine)

    local_settings = Settings(_env_file=None, APP_ENV="local", BACKTEST_REQUIRE_AUTH=False)
    app.dependency_overrides[get_backtest_engine] = lambda: db_engine
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    app.dependency_overrides[get_backtest_settings] = lambda: local_settings

    try:
        api_client = TestClient(app)

        def forseti_transport_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/backtests/trade-snapshots":
                body = json.loads(request.content.decode("utf-8"))
                resp = api_client.post("/backtests/trade-snapshots", json=body)
                return httpx.Response(resp.status_code, json=resp.json())
            if request.method == "GET" and request.url.path == "/universe":
                resp = api_client.get("/universe")
                return httpx.Response(resp.status_code, json=resp.json())
            return httpx.Response(404)

        class _ParityBroker:
            def get_account(self) -> Any:
                from scripts.paper_trading.models import PaperAccount

                return PaperAccount(
                    account_number="PA3PARITY",
                    status="ACTIVE",
                    currency="USD",
                    buying_power=Decimal("50000"),
                    cash=Decimal("50000"),
                    equity=Decimal("50000"),
                    portfolio_value=Decimal("50000"),
                    last_equity=Decimal("50000"),
                    trading_blocked=False,
                    account_blocked=False,
                )

            def list_open_positions(self) -> list[Any]:
                return []

            def list_open_orders(self) -> list[Any]:
                return []

            def submit_bracket_order(self, plan: Any) -> Any:
                from scripts.paper_trading.models import SubmittedOrder

                return SubmittedOrder(
                    order_id="ord-parity-1",
                    client_order_id=plan.client_order_id,
                    symbol=plan.symbol,
                    status="accepted",
                    qty=str(plan.qty),
                )

        signals = parse_forseti_payload(
            {
                "ticker": "NVDA",
                "decision": "trade",
                "entry_range": [120.0, 123.42],
                "stop_loss": 117.70,
                "take_profit": [140.0, 132.42],
                "risk_reward": 3.0,
                "position_size_eur": 617.10,
                "confidence": 0.90,
                "trace_id": "trace-310-parity-1",
            }
        )
        risk_cfg = PortfolioRiskConfig(
            max_portfolio_heat_pct=Decimal("0.06"),
            max_positions_per_sector=2,
            max_sector_heat_pct=Decimal("0.04"),
            max_open_positions=6,
            slot_ranking="risk_reward_x_confidence",
            drawdown_throttle_pct=Decimal("0.05"),
            drawdown_throttle_mode="scale_risk",
            drawdown_risk_multiplier=Decimal("0.5"),
        )
        with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(forseti_transport_handler)) as forseti:
            exec_report = execute_signals(
                signals,
                broker=_ParityBroker(),
                execute=True,
                forseti=forseti,
                as_of_date=dates[sig_idx + 1],
                risk_config=risk_cfg,
            )

        assert exec_report.has_failures is False
        item = exec_report.results[0]
        assert item.outcome == "submitted"
        assert item.backtest_warning is None
        assert item.backtest_snapshot is not None
        assert item.backtest_snapshot.portfolio_summary["total_trades"] >= 0

        capped_run = api_client.post(
            "/backtests/run",
            json={
                "mode": "portfolio",
                "start_date": dates[sig_idx].isoformat(),
                "as_of_date": dates[sig_idx + 1].isoformat(),
                "strategy_config": {
                    "max_portfolio_heat_pct": "0.06",
                    "max_positions_per_sector": 2,
                    "max_sector_heat_pct": "0.04",
                    "max_open_positions": 6,
                    "slot_ranking": "risk_reward_x_confidence",
                    "drawdown_throttle_pct": "0.05",
                    "drawdown_throttle_mode": "scale_risk",
                    "drawdown_risk_multiplier": "0.5",
                },
            },
        )
        uncapped_run = api_client.post(
            "/backtests/run",
            json={
                "mode": "portfolio",
                "start_date": dates[sig_idx].isoformat(),
                "as_of_date": dates[sig_idx + 1].isoformat(),
                "strategy_config": {},
            },
        )
        assert capped_run.status_code == 200
        assert uncapped_run.status_code == 200
        assert capped_run.json()["strategy_config_hash"] != uncapped_run.json()["strategy_config_hash"]
    finally:
        app.dependency_overrides.clear()


def test_challenger_310_scale_risk_unfilled_preserves_pending_shares_and_ablation_costs() -> None:
    dates = _xnys_sessions(date(2025, 1, 2), 215)
    sig_idx = 205
    sig_close = Decimal("121.00")
    lim = (sig_close * Decimal("1.02")).quantize(Decimal("0.01"))

    # 1. Verify scale_risk floor(1 * 0.5) == 0 leaves pending order unmutated until drawdown recovers
    aaa_bars = _make_signal_bars(dates, signal_idx=sig_idx, security_id=1, spike_high=Decimal("155.00"))
    aaa_bars[sig_idx - 5] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx - 5],
        open=Decimal("110.00"),
        high=Decimal("111.00"),
        low=Decimal("108.00"),
        close=Decimal("110.00"),
        volume=1_500_000,
    )
    aaa_bars[sig_idx + 1] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 1],
        open=lim,
        high=lim + Decimal("0.20"),
        low=lim - Decimal("12.50"),
        close=lim - Decimal("12.00"),
        volume=1_500_000,
    )
    aaa_bars[sig_idx + 2] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 2],
        open=lim - Decimal("12.00"),
        high=lim + Decimal("2.50"),
        low=lim - Decimal("12.50"),
        close=lim + Decimal("2.00"),
        volume=1_500_000,
    )
    aaa_bars[sig_idx + 3] = PriceBar(
        security_id=1,
        bar_date=dates[sig_idx + 3],
        open=lim + Decimal("2.00"),
        high=lim + Decimal("2.50"),
        low=lim,
        close=lim + Decimal("2.20"),
        volume=1_500_000,
    )
    aaa_tmd = _ticker_data(
        ticker="AAA",
        sector_tag="ai",
        bars=aaa_bars,
        features={dates[sig_idx]: _feature(1, dates[sig_idx])},
        earnings=[EarningsEvent(security_id=1, report_date=dates[sig_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_healthy_fundamental(1, dates[0])],
    )

    one_bars = _make_signal_bars(dates, signal_idx=sig_idx, security_id=2, spike_high=Decimal("175.00"))
    one_bars[sig_idx - 5] = PriceBar(
        security_id=2,
        bar_date=dates[sig_idx - 5],
        open=Decimal("92.00"),
        high=Decimal("93.00"),
        low=Decimal("90.00"),
        close=Decimal("92.00"),
        volume=1_500_000,
    )
    one_bars[sig_idx + 1] = PriceBar(
        security_id=2,
        bar_date=dates[sig_idx + 1],
        open=lim + Decimal("2.00"),
        high=lim + Decimal("2.50"),
        low=lim + Decimal("1.00"),
        close=sig_close,
        volume=1_500_000,
    )
    one_bars[sig_idx + 2] = PriceBar(
        security_id=2,
        bar_date=dates[sig_idx + 2],
        open=lim,
        high=lim + Decimal("0.50"),
        low=lim - Decimal("0.50"),
        close=sig_close,
        volume=1_500_000,
    )
    one_bars[sig_idx + 3] = PriceBar(
        security_id=2,
        bar_date=dates[sig_idx + 3],
        open=lim,
        high=lim + Decimal("0.50"),
        low=lim - Decimal("0.50"),
        close=lim + Decimal("0.20"),
        volume=1_500_000,
    )
    one_tmd = _ticker_data(
        ticker="ONE",
        sector_tag="defence",
        bars=one_bars,
        features={
            dates[sig_idx]: _feature(2, dates[sig_idx]),
            dates[sig_idx + 1]: _feature(2, dates[sig_idx + 1], rsi=Decimal("78.0")),
            dates[sig_idx + 2]: _feature(2, dates[sig_idx + 2], rsi=Decimal("78.0")),
        },
        earnings=[EarningsEvent(security_id=2, report_date=dates[sig_idx] + timedelta(days=90), confirmed=True)],
        fundamentals=[_healthy_fundamental(2, dates[0])],
    )

    ds = _dataset(
        start_date=dates[sig_idx],
        as_of_date=dates[sig_idx + 3],
        tickers_data=[aaa_tmd, one_tmd],
        macro_date=dates[0],
    )
    res = run_walk_forward_simulation(
        ds,
        BacktestStrategyConfig(
            account_size_eur=Decimal("5000.00"),
            risk_percentage=Decimal("0.01"),
            drawdown_throttle_pct=Decimal("0.005"),
            drawdown_throttle_mode="scale_risk",
            drawdown_risk_multiplier=Decimal("0.5"),
        ),
    )
    by_ticker = {t.ticker: t for t in res.trades}
    assert by_ticker["ONE"].fill_date == dates[sig_idx + 3]
    assert by_ticker["ONE"].shares == 1

    # 2. Realistic-cost ablation: capped portfolio preserves <= EUR 1,000 phase-1 cap under correlated sector shock
    ablation_tickers: list[TickerMarketData] = []
    for sec_id, ticker, sector, spike in [
        (1, "NVDA", "ai", Decimal("186.00")),
        (2, "AMD", "ai", Decimal("184.00")),
        (3, "PLTR", "ai", Decimal("182.00")),
        (4, "MRVL", "ai", Decimal("180.00")),
        (5, "LMT", "defence", Decimal("183.00")),
    ]:
        t_bars = _make_signal_bars(dates, signal_idx=sig_idx, security_id=sec_id, spike_high=spike)
        t_bars[sig_idx - 5] = PriceBar(
            security_id=sec_id,
            bar_date=dates[sig_idx - 5],
            open=Decimal("92.00"),
            high=Decimal("93.00"),
            low=Decimal("90.00"),
            close=Decimal("92.00"),
            volume=1_500_000,
        )
        t_bars[sig_idx + 1] = PriceBar(
            security_id=sec_id,
            bar_date=dates[sig_idx + 1],
            open=lim,
            high=lim + Decimal("0.50"),
            low=lim - Decimal("0.50"),
            close=lim,
            volume=1_500_000,
        )
        if sector == "ai":
            t_bars[sig_idx + 2] = PriceBar(
                security_id=sec_id,
                bar_date=dates[sig_idx + 2],
                open=Decimal("95.00"),
                high=Decimal("96.00"),
                low=Decimal("89.00"),
                close=Decimal("90.00"),
                volume=1_500_000,
            )
        else:
            t_bars[sig_idx + 2] = PriceBar(
                security_id=sec_id,
                bar_date=dates[sig_idx + 2],
                open=lim,
                high=lim + Decimal("1.50"),
                low=lim - Decimal("0.50"),
                close=lim + Decimal("1.00"),
                volume=1_500_000,
            )
        ablation_tickers.append(
            _ticker_data(
                ticker=ticker,
                sector_tag=sector,
                bars=t_bars,
                features={dates[sig_idx]: _feature(sec_id, dates[sig_idx])},
                earnings=[EarningsEvent(security_id=sec_id, report_date=dates[sig_idx] + timedelta(days=90), confirmed=True)],
                fundamentals=[_healthy_fundamental(sec_id, dates[0])],
            )
        )

    ablation_ds = _dataset(
        start_date=dates[sig_idx],
        as_of_date=dates[sig_idx + 2],
        tickers_data=ablation_tickers,
        macro_date=dates[0],
    )
    cost_model = BacktestCostModel(
        slippage_bps=Decimal("5"),
        spread_bps=Decimal("5"),
        fx_fee_bps=Decimal("10"),
        commission_per_order_eur=Decimal("1.50"),
    )
    uncapped = run_walk_forward_simulation(
        ablation_ds,
        BacktestStrategyConfig(
            account_size_eur=Decimal("20000.00"),
            risk_percentage=Decimal("0.02"),
            tp1_partial_exit_pct=Decimal("1.0"),
            cost_model=cost_model,
        ),
    )
    capped = run_walk_forward_simulation(
        ablation_ds,
        BacktestStrategyConfig(
            account_size_eur=Decimal("20000.00"),
            risk_percentage=Decimal("0.02"),
            max_portfolio_heat_pct=Decimal("0.06"),
            max_positions_per_sector=2,
            max_open_positions=6,
            slot_ranking="risk_reward_x_confidence",
            tp1_partial_exit_pct=Decimal("1.0"),
            cost_model=cost_model,
        ),
    )
    assert sum(1 for t in uncapped.trades if t.sector_tag == "ai") == 4
    assert sum(1 for t in capped.trades if t.sector_tag == "ai") <= 2
    assert capped.metrics.max_drawdown_eur < uncapped.metrics.max_drawdown_eur
    assert uncapped.metrics.exceeded_drawdown_cap is True
    assert capped.metrics.exceeded_drawdown_cap is False
