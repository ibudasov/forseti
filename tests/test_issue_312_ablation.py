"""Black-box acceptance tests for Issue #312 R1/R2/R3 (#309 walk-forward ablation)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

import exchange_calendars as xcals
import pandas as pd

from app.db.models import (
    Fundamental,
    PriceBar,
    StrategyBacktestRun,
    TechnicalFeature,
)
from app.schemas.backtest import BacktestCostModel, BacktestStrategyConfig
from app.services.backtest.ablation import Ablation312Report, run_312_ablation
from app.services.backtest.config import compute_strategy_config_hash
from app.services.backtest.data_loader import BacktestDataset, TickerMarketData
from app.services.backtest.runner import _response_from_cached_run
from app.services.backtest.simulator import run_walk_forward_simulation
from app.services.context_hash import compute_context_hash


def _xnys_sessions(start: date, count: int) -> list[date]:
    cal = xcals.get_calendar("XNYS")
    sessions = cal.sessions[cal.sessions >= pd.Timestamp(start)]
    return [ts.date() for ts in sessions[:count]]


def _build_ticker_data(
    *,
    ticker: str,
    sector_tag: str,
    security_id: int,
    sessions: list[date],
    start_close: Decimal,
    daily_step: Decimal,
    signal_idx: int,
    fill_dip_pct: Decimal = Decimal("0.015"),
    gap_below_stop_on_fill: bool = False,
    after_fill_step: Decimal = Decimal("0.80"),
    revenue_growth: Decimal = Decimal("0.30"),
    debt_to_equity: Decimal = Decimal("0.30"),
    eps_trend: Decimal = Decimal("0.20"),
    margins: Decimal = Decimal("0.25"),
    rsi_14: Decimal = Decimal("56.0"),
) -> TickerMarketData:
    bars: list[PriceBar] = []
    features: dict[date, TechnicalFeature] = {}
    for idx, bar_date in enumerate(sessions):
        if idx <= signal_idx:
            close = start_close + daily_step * Decimal(idx)
            open_px = close - Decimal("0.20")
            high = close + Decimal("1.00")
            low = close - Decimal("1.00")
            if idx == signal_idx - 10:
                high = close + Decimal("40.00")
        elif idx == signal_idx + 1:
            prev_close = bars[-1].close
            if gap_below_stop_on_fill:
                # Gap down sharply below ATR stop so entry fills <= initial_stop_loss
                open_px = (prev_close * Decimal("0.70")).quantize(Decimal("0.01"))
                low = open_px - Decimal("1.00")
                high = open_px + Decimal("0.50")
                close = open_px
            else:
                open_px = (prev_close * (Decimal("1") - fill_dip_pct)).quantize(Decimal("0.01"))
                low = open_px - Decimal("0.50")
                high = prev_close + Decimal("0.50")
                close = prev_close + after_fill_step
        else:
            prev_close = bars[-1].close
            close = prev_close + after_fill_step
            open_px = close - Decimal("0.20")
            high = close + Decimal("1.50")
            low = max(Decimal("0.01"), close - Decimal("0.40"))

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
        if idx >= 199:
            sma_50 = sum((b.close for b in bars[-50:]), Decimal("0")) / Decimal(min(50, len(bars)))
            sma_200 = sum((b.close for b in bars[-200:]), Decimal("0")) / Decimal(min(200, len(bars)))
            features[bar_date] = TechnicalFeature(
                security_id=security_id,
                as_of_date=bar_date,
                rsi_14=rsi_14,
                sma_50=sma_50.quantize(Decimal("0.01")),
                sma_200=sma_200.quantize(Decimal("0.01")),
                volume_trend=Decimal("1.20"),
            )

    fundamental = Fundamental(
        security_id=security_id,
        as_of_date=sessions[0],
        revenue_growth=revenue_growth,
        fcf=Decimal("2000000000.00"),
        debt_to_equity=debt_to_equity,
        eps_trend=eps_trend,
        margins=margins,
        raw_payload={},
    )
    return TickerMarketData(
        ticker=ticker,
        sector_tag=sector_tag,
        is_active=True,
        bars=tuple(bars),
        bar_dates=tuple(b.bar_date for b in bars),
        bar_by_date={b.bar_date: b for b in bars},
        stored_features_by_date=features,
        earnings_dates=(),
        earnings_by_date={},
        has_projected_observations=False,
        fundamental_observations=(),
        fundamentals=(fundamental,),
        fundamental_dates=(fundamental.as_of_date,),
    )


def _build_dataset(
    *,
    tickers: dict[str, TickerMarketData],
    all_sessions: list[date],
    start_idx: int,
    as_of_idx: Optional[int] = None,
) -> BacktestDataset:
    end_idx = as_of_idx + 1 if as_of_idx is not None else None
    window_sessions = all_sessions[start_idx:end_idx]
    return BacktestDataset(
        start_date=window_sessions[0],
        as_of_date=window_sessions[-1],
        tickers=tickers,
        macro_dates=tuple(all_sessions),
        macro_vix_by_date={d: Decimal("16.0") for d in all_sessions},
        sessions=tuple(window_sessions),
    )


def test_strategy_config_hash_preservation_and_ablation_differentiation():
    default_cfg = BacktestStrategyConfig()
    legacy_payload = default_cfg.model_dump(mode="json")
    legacy_payload.pop("critic_haircut_ablation_mode", None)
    legacy_payload.pop("critic_soft_penalty_score_max", None)
    legacy_payload.pop("critic_soft_penalty_amount", None)

    legacy_hash = compute_context_hash(legacy_payload)
    assert compute_strategy_config_hash(default_cfg) == legacy_hash

    off_variant = BacktestStrategyConfig(
        critic_haircut_ablation_mode="off",
        critic_soft_penalty_score_max=6,
        critic_soft_penalty_amount=Decimal("0.10"),
    )
    assert compute_strategy_config_hash(off_variant) == legacy_hash

    enabled_cfg = BacktestStrategyConfig(critic_haircut_ablation_mode="soft_penalty_by_score")
    assert compute_strategy_config_hash(enabled_cfg) != legacy_hash


def test_run_312_ablation_compares_all_three_arms_under_finite_caps_and_dd_tracking():
    sessions = _xnys_sessions(date(2025, 1, 2), 220)
    signal_idx = 201

    # LEAD: strong RS momentum & checklist_score=11, modest confidence (8/11 vs 11/11)
    # LAG: weak RS momentum, borderline fundamentals (checklist_score=8), so soft_penalty_by_score applies 0.75x
    lead_data = _build_ticker_data(
        ticker="LEAD",
        sector_tag="ai",
        security_id=1,
        sessions=sessions,
        start_close=Decimal("100.00"),
        daily_step=Decimal("0.45"),
        signal_idx=signal_idx,
        after_fill_step=Decimal("4.00"),
    )
    lag_data = _build_ticker_data(
        ticker="LAG",
        sector_tag="defence",
        security_id=2,
        sessions=sessions,
        start_close=Decimal("100.00"),
        daily_step=Decimal("0.08"),
        signal_idx=signal_idx,
        after_fill_step=Decimal("4.00"),
        debt_to_equity=Decimal("1.80"),
        eps_trend=Decimal("-0.05"),
        margins=Decimal("0.05"),
    )
    dataset = _build_dataset(
        tickers={"LEAD": lead_data, "LAG": lag_data},
        all_sessions=sessions,
        start_idx=signal_idx,
    )

    base_config = BacktestStrategyConfig(
        account_size_eur=Decimal("10000.00"),
        risk_percentage=Decimal("0.01"),
        max_open_positions=2,
        max_positions_per_sector=1,
        max_portfolio_heat_pct=Decimal("0.06"),
        phase1_max_drawdown_cap_eur=Decimal("1000.00"),
        critic_soft_penalty_score_max=9,
        critic_soft_penalty_amount=Decimal("0.05"),
        cost_model=BacktestCostModel(slippage_bps=Decimal("0"), spread_bps=Decimal("0")),
    )
    report = run_312_ablation(dataset, base_config)
    assert isinstance(report, Ablation312Report)
    assert len(report.arms) == 3

    assert report.baseline.slot_ranking == "confidence_desc"
    assert report.baseline.critic_haircut_ablation_mode == "off"
    assert report.cross_sectional_rs.slot_ranking == "cross_sectional_rs"
    assert report.cross_sectional_rs.critic_haircut_ablation_mode == "off"
    assert report.cross_sectional_rs_with_haircut.slot_ranking == "cross_sectional_rs"
    assert report.cross_sectional_rs_with_haircut.critic_haircut_ablation_mode == "soft_penalty_by_score"

    for arm in report.arms:
        assert arm.metrics.total_trades >= 1
        assert arm.metrics.phase1_drawdown_cap_eur == Decimal("1000.0000")
        assert arm.metrics.exceeded_drawdown_cap == (arm.metrics.max_drawdown_eur > Decimal("1000.0000"))
        assert arm.metrics.sharpe_ratio is not None
        assert arm.metrics.expectancy_r is not None
        assert isinstance(arm.metrics.net_return_after_costs_pct, Decimal)

    # Borderline LAG gets soft-haircutted (0.7500x) in arm 3, while LEAD stays 1.0000x
    assert report.cross_sectional_rs_with_haircut.haircutted_trades >= 1
    lag_rs_trade = next(t for t in report.cross_sectional_rs.trades if t.ticker == "LAG")
    lag_hc_trade = next(t for t in report.cross_sectional_rs_with_haircut.trades if t.ticker == "LAG")
    assert lag_hc_trade.critic_haircut_multiplier == Decimal("0.7500")
    assert lag_hc_trade.critic_penalty == Decimal("0.05")
    assert lag_hc_trade.shares < lag_rs_trade.shares

    # Under 1-slot cap, cross_sectional_rs selects LEAD over LAG
    capped_report = run_312_ablation(dataset, base_config.model_copy(update={"max_open_positions": 1}))
    assert [t.ticker for t in capped_report.cross_sectional_rs.trades] == ["LEAD"]

    md = report.to_markdown()
    assert "cross_sectional_rs_with_haircut" in md
    assert "Expectancy (R)" in md


def test_gap_through_stop_expectancy_r_fallback_and_sharpe_short_series_guard():
    sessions = _xnys_sessions(date(2025, 1, 2), 210)
    signal_idx = 201

    gap_data = _build_ticker_data(
        ticker="GAP",
        sector_tag="ai",
        security_id=1,
        sessions=sessions,
        start_close=Decimal("100.00"),
        daily_step=Decimal("0.20"),
        signal_idx=signal_idx,
        gap_below_stop_on_fill=True,
    )
    dataset = _build_dataset(
        tickers={"GAP": gap_data},
        all_sessions=sessions,
        start_idx=signal_idx,
    )
    cfg = BacktestStrategyConfig(
        slot_ranking="cross_sectional_rs",
        cost_model=BacktestCostModel(slippage_bps=Decimal("5.0"), spread_bps=Decimal("5.0")),
    )
    sim = run_walk_forward_simulation(dataset, cfg)
    assert len(sim.trades) == 1
    trade = sim.trades[0]
    assert trade.exit_reason == "gap_through_stop"
    assert trade.entry_fill_price <= trade.initial_stop_loss
    # Fallback risk denominator (limit_price - initial_stop_loss) keeps expectancy_r defined and negative
    assert sim.metrics.expectancy_r is not None
    assert sim.metrics.expectancy_r < Decimal("0")

    # Single-session dataset -> len(daily_returns) == 1 (< 2) -> sharpe_ratio must be None
    one_session_dataset = _build_dataset(
        tickers={"GAP": gap_data},
        all_sessions=sessions,
        start_idx=signal_idx,
        as_of_idx=signal_idx,
    )
    short_sim = run_walk_forward_simulation(one_session_dataset, cfg)
    assert short_sim.metrics.sessions_evaluated == 1
    assert short_sim.metrics.sharpe_ratio is None


def test_ablation_zero_lookahead_and_below_one_share_haircut_skip():
    sessions = _xnys_sessions(date(2025, 1, 2), 215)
    signal_idx = 201
    as_of_idx = 206

    # Expensive stock with small account -> baseline shares == 1, so 0.50x haircut -> 0 shares -> skipped
    exp_data = _build_ticker_data(
        ticker="PRICEY",
        sector_tag="ai",
        security_id=1,
        sessions=sessions,
        start_close=Decimal("400.00"),
        daily_step=Decimal("0.50"),
        signal_idx=signal_idx,
        after_fill_step=Decimal("1.00"),
        debt_to_equity=Decimal("1.80"),
        eps_trend=Decimal("-0.05"),
    )
    base_dataset = _build_dataset(
        tickers={"PRICEY": exp_data},
        all_sessions=sessions,
        start_idx=signal_idx,
        as_of_idx=as_of_idx,
    )
    cfg = BacktestStrategyConfig(
        account_size_eur=Decimal("1200.00"),
        risk_percentage=Decimal("0.02"),
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.8"),
        critic_soft_penalty_score_max=11,
        critic_soft_penalty_amount=Decimal("0.10"),
        cost_model=BacktestCostModel(slippage_bps=Decimal("0"), spread_bps=Decimal("0")),
    )
    report_before = run_312_ablation(base_dataset, cfg)
    assert report_before.cross_sectional_rs.metrics.total_trades == 1
    assert report_before.cross_sectional_rs.trades[0].shares == 1
    assert report_before.cross_sectional_rs_with_haircut.metrics.total_trades == 0

    # Mutate bars strictly after as_of_date -> identical results for window ending at as_of_date
    mutated_bars = list(exp_data.bars)
    for idx in range(as_of_idx + 1, len(mutated_bars)):
        b = mutated_bars[idx]
        mutated_bars[idx] = PriceBar(
            security_id=b.security_id,
            bar_date=b.bar_date,
            open=Decimal("1.00"),
            high=Decimal("1.00"),
            low=Decimal("1.00"),
            close=Decimal("1.00"),
            volume=100,
        )
    mutated_data = TickerMarketData(
        ticker=exp_data.ticker,
        sector_tag=exp_data.sector_tag,
        is_active=exp_data.is_active,
        bars=tuple(mutated_bars),
        bar_dates=tuple(b.bar_date for b in mutated_bars),
        bar_by_date={b.bar_date: b for b in mutated_bars},
        stored_features_by_date=exp_data.stored_features_by_date,
        earnings_dates=exp_data.earnings_dates,
        earnings_by_date=exp_data.earnings_by_date,
        has_projected_observations=exp_data.has_projected_observations,
        fundamental_observations=exp_data.fundamental_observations,
        fundamentals=exp_data.fundamentals,
        fundamental_dates=exp_data.fundamental_dates,
    )
    mutated_dataset = _build_dataset(
        tickers={"PRICEY": mutated_data},
        all_sessions=sessions,
        start_idx=signal_idx,
        as_of_idx=as_of_idx,
    )
    report_after = run_312_ablation(mutated_dataset, cfg)
    assert report_after.model_dump() == report_before.model_dump()


def test_legacy_cached_strategy_backtest_run_row_compatibility():
    legacy_row = StrategyBacktestRun(
        run_id="run-legacy-312-compat",
        mode="single_ticker",
        scope_key="TICKER:NVDA",
        ticker="NVDA",
        start_date=date(2025, 1, 2),
        as_of_date=date(2026, 1, 2),
        engine_version="v1.rules.1.backtest.1",
        strategy_config_hash="b" * 64,
        strategy_config={
            "account_size_eur": "10000.00",
            "risk_percentage": "0.01",
            "slot_ranking": "confidence_desc",
        },
        cost_model={"slippage_bps": "5.0", "spread_bps": "5.0"},
        survivorship_caveat="Active universe excludes delisted equities.",
        total_trades=1,
        win_rate=Decimal("1.000000"),
        gross_return_pct=Decimal("2.500000"),
        net_return_after_costs_pct=Decimal("2.400000"),
        total_costs_eur=Decimal("10.0000"),
        max_drawdown_eur=Decimal("50.0000"),
        max_drawdown_pct=Decimal("0.500000"),
        phase1_drawdown_cap_eur=Decimal("1000.0000"),
        exceeded_drawdown_cap=False,
        ending_equity_eur=Decimal("10240.0000"),
        metrics_summary={
            "closed_trades": 1,
            "open_trades": 0,
            "winning_trades": 1,
            "losing_trades": 0,
            "trades": [
                {
                    "ticker": "NVDA",
                    "sector_tag": "ai",
                    "signal_date": "2025-11-03",
                    "fill_date": "2025-11-04",
                    "exit_date": "2025-11-18",
                    "status": "closed",
                    "shares": 5,
                    "remaining_shares": 0,
                    "limit_price": "120.00",
                    "entry_fill_price": "120.00",
                    "initial_stop_loss": "110.00",
                    "active_stop": "110.00",
                    "take_profit_1": "140.00",
                    "take_profit_2": "150.00",
                    "time_stop_at": "2026-01-05",
                    "exit_price": "140.00",
                    "exit_reason": "take_profit_1",
                    "gross_pnl_eur": "100.00",
                    "net_pnl_eur": "95.00",
                    "costs_eur": "5.00",
                    "gross_return_pct": "16.6667",
                    "net_return_pct": "15.8333",
                }
            ],
        },
        created_at=datetime(2026, 1, 3, 12, 0, tzinfo=timezone.utc),
    )

    response = _response_from_cached_run(legacy_row)
    assert response.cache_hit is True
    assert response.metrics.expectancy_r is None
    assert response.metrics.sharpe_ratio is None
    assert response.strategy_config.critic_haircut_ablation_mode == "off"
    assert len(response.trades) == 1
    assert response.trades[0].critic_penalty is None
    assert response.trades[0].critic_haircut_multiplier is None
