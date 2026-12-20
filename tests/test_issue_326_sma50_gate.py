"""Black-box acceptance tests for Issue #326: deterministic close > SMA50 uptrend gate."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Optional

import pytest

from app.db.models import EarningsEvent, Fundamental, PriceBar, TechnicalFeature
from app.services.analyzer import analyze
from app.services.backtest import (
    BACKTEST_ENGINE_VERSION,
    BacktestDataset,
    BacktestStrategyConfig,
    TickerMarketData,
    run_walk_forward_simulation,
)

AS_OF_DATE = date(2026, 2, 10)


def _active_security():
    return SimpleNamespace(id=1, is_active=True, currency="USD")


def _build_bars(
    count: int = 210,
    *,
    security_id: int = 1,
    latest_close: Decimal = Decimal("100.00"),
    latest_bar_date: date = AS_OF_DATE,
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    start_date = latest_bar_date - timedelta(days=count - 1)
    for idx in range(count):
        close = latest_close if idx == count - 1 else Decimal("100.00")
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=start_date + timedelta(days=idx),
                open=close - Decimal("0.20"),
                high=close + Decimal("1.00"),
                low=close - Decimal("1.00"),
                close=close,
                volume=1_500_000,
            )
        )
    return bars


def _healthy_fundamental(
    *,
    security_id: int = 1,
    as_of_date: date = date(2025, 12, 31),
) -> Fundamental:
    return Fundamental(
        security_id=security_id,
        as_of_date=as_of_date,
        revenue_growth=Decimal("0.25"),
        fcf=Decimal("1000000000"),
        debt_to_equity=Decimal("0.40"),
        eps_trend=Decimal("0.15"),
        margins=Decimal("0.22"),
        raw_payload={},
    )


def _patch_analyzer(
    monkeypatch,
    *,
    bars: list[PriceBar],
    technical_feature: Optional[TechnicalFeature],
    fundamental: Optional[Fundamental] = None,
    vix: Decimal = Decimal("18.0"),
    eur_usd: Decimal = Decimal("1.10"),
) -> None:
    earnings = EarningsEvent(security_id=1, report_date=AS_OF_DATE + timedelta(days=30), confirmed=True)
    monkeypatch.setattr("app.services.analyzer.get_security", lambda symbol, engine=None: _active_security())
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_bars",
        lambda symbol, limit, engine=None, as_of_date=None: list(reversed(bars)),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_technical_feature",
        lambda symbol, engine=None, as_of_date=None: technical_feature,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_fundamental",
        lambda symbol, engine=None, as_of_date=None: fundamental or _healthy_fundamental(),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_macro_daily",
        lambda engine=None, as_of_date=None: SimpleNamespace(vix=vix),
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_latest_eur_usd",
        lambda engine=None, as_of_date=None: eur_usd,
    )
    monkeypatch.setattr(
        "app.services.analyzer.get_next_earnings_event",
        lambda symbol, on_or_after, engine=None: earnings,
    )


@pytest.mark.parametrize(
    ("label", "close", "sma_50"),
    [
        ("strictly_below_sma50", Decimal("100.00"), Decimal("105.00")),
        ("equal_to_sma50_boundary", Decimal("100.00"), Decimal("100.00")),
        ("missing_sma50_fail_closed", Decimal("100.00"), None),
    ],
)
def test_analyze_caps_high_score_at_watchlist_when_not_above_sma50(
    monkeypatch,
    label: str,
    close: Decimal,
    sma_50: Optional[Decimal],
):
    del label
    feature = TechnicalFeature(
        security_id=1,
        as_of_date=AS_OF_DATE,
        rsi_14=Decimal("55.0"),
        sma_50=sma_50,
        sma_200=Decimal("90.00"),
        volume_trend=Decimal("1.25"),
    )
    _patch_analyzer(
        monkeypatch,
        bars=_build_bars(latest_close=close),
        technical_feature=feature,
    )

    response = analyze("NVDA", today=AS_OF_DATE)

    assert response.engine_version == "v1.rules.1"
    assert response.decision == "watchlist"
    assert response.entry_range is None
    assert response.stop_loss is None
    assert response.take_profit is None
    assert response.risk_reward is None
    assert response.position_size_eur is None
    assert "below_sma50" not in response.warnings
    assert response.warnings == []
    assert any("below_sma50" in reason for reason in response.reasons)
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert response.diagnosis.rule_id == "below_sma50"
    assert response.diagnosis.checklist_score is not None
    assert response.diagnosis.checklist_score >= 8
    assert response.diagnosis.debug_reason.startswith("checklist/below_sma50:")
    assert response.confidence == pytest.approx(round(response.diagnosis.checklist_score / 11.0, 2))


def test_analyze_fails_closed_when_technical_feature_is_missing(monkeypatch):
    _patch_analyzer(
        monkeypatch,
        bars=_build_bars(latest_close=Decimal("100.00")),
        technical_feature=None,
    )

    response = analyze("NVDA", today=AS_OF_DATE)

    assert response.engine_version == "v1.rules.1"
    assert response.decision == "watchlist"
    assert response.entry_range is None
    assert response.stop_loss is None
    assert response.take_profit is None
    assert response.risk_reward is None
    assert response.position_size_eur is None
    assert "below_sma50" not in response.warnings
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"


def test_analyze_allows_trade_when_close_above_sma50_and_score_at_least_8(monkeypatch):
    feature = TechnicalFeature(
        security_id=1,
        as_of_date=AS_OF_DATE,
        rsi_14=Decimal("55.0"),
        sma_50=Decimal("99.99"),
        sma_200=Decimal("90.00"),
        volume_trend=Decimal("1.25"),
    )
    _patch_analyzer(
        monkeypatch,
        bars=_build_bars(latest_close=Decimal("105.00")),
        technical_feature=feature,
    )

    response = analyze("NVDA", today=AS_OF_DATE)

    assert response.engine_version == "v1.rules.1"
    assert response.decision == "trade"
    assert response.entry_range is not None
    assert response.stop_loss is not None
    assert response.take_profit is not None
    assert response.risk_reward is not None
    assert response.position_size_eur is not None
    assert not any("below_sma50" in reason for reason in response.reasons)
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert response.diagnosis.rule_id == "checklist_passed"


def _weekday_dates(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _make_simulation_bars(security_id: int, dates: list[date]) -> list[PriceBar]:
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        close = Decimal("100.00") + Decimal("0.20") * Decimal(idx)
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=close - Decimal("0.40"),
                high=close + Decimal("1.00"),
                low=close - Decimal("1.00"),
                close=close,
                volume=2_000_000,
            )
        )
    return bars


def _make_ticker_market_data(
    *,
    ticker: str,
    security_id: int,
    sector_tag: str,
    dates: list[date],
    above_sma50: bool,
) -> TickerMarketData:
    bars = _make_simulation_bars(security_id, dates)
    features: dict[date, TechnicalFeature] = {}
    for idx, bar in enumerate(bars):
        close = Decimal(str(bar.close))
        if above_sma50:
            sma_50 = close - Decimal("5.00")
        elif idx % 2 == 0:
            sma_50 = close + Decimal("5.00")
        else:
            sma_50 = close
        features[bar.bar_date] = TechnicalFeature(
            security_id=security_id,
            as_of_date=bar.bar_date,
            rsi_14=Decimal("55.0000"),
            sma_50=sma_50,
            sma_200=close - Decimal("12.00"),
            volume_trend=Decimal("1.2500"),
        )
    fundamental = _healthy_fundamental(security_id=security_id, as_of_date=dates[0])
    earnings = EarningsEvent(
        security_id=security_id,
        report_date=dates[-1] + timedelta(days=45),
        confirmed=True,
    )
    return TickerMarketData(
        ticker=ticker,
        sector_tag=sector_tag,
        is_active=True,
        bars=tuple(bars),
        bar_dates=tuple(bar.bar_date for bar in bars),
        bar_by_date={bar.bar_date: bar for bar in bars},
        stored_features_by_date=features,
        earnings_dates=(earnings.report_date,),
        earnings_by_date={earnings.report_date: earnings},
        has_projected_observations=False,
        fundamental_observations=(),
        fundamentals=(fundamental,),
        fundamental_dates=(fundamental.as_of_date,),
    )


def _make_dataset(
    *,
    start_date: date,
    as_of_date: date,
    tickers_data: list[TickerMarketData],
) -> BacktestDataset:
    sessions = tuple(
        sorted(
            {
                bar.bar_date
                for data in tickers_data
                for bar in data.bars
                if start_date <= bar.bar_date <= as_of_date
            }
        )
    )
    return BacktestDataset(
        start_date=start_date,
        as_of_date=as_of_date,
        tickers={data.ticker: data for data in sorted(tickers_data, key=lambda item: item.ticker)},
        macro_dates=(start_date - timedelta(days=1),),
        macro_vix_by_date={start_date - timedelta(days=1): Decimal("18.0")},
        sessions=sessions,
    )


def test_backtest_issue_309_blocks_pullback_below_sma50_without_uptrend_regression():
    assert BACKTEST_ENGINE_VERSION == "v1.rules.1.backtest.1"

    dates = _weekday_dates(date(2025, 1, 2), 235)
    start_date = dates[210]
    as_of_date = dates[-1]
    config = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.5"),
        tp2_r_multiple=Decimal("2.0"),
        time_stop_sessions=10,
    )

    uptrend = _make_ticker_market_data(
        ticker="UPTRD",
        security_id=1,
        sector_tag="ai",
        dates=dates,
        above_sma50=True,
    )
    pullback = _make_ticker_market_data(
        ticker="PLBCK",
        security_id=2,
        sector_tag="defence",
        dates=dates,
        above_sma50=False,
    )

    pullback_only = run_walk_forward_simulation(
        _make_dataset(start_date=start_date, as_of_date=as_of_date, tickers_data=[pullback]),
        config,
    )
    assert pullback_only.metrics.engine_version == "v1.rules.1.backtest.1"
    assert pullback_only.metrics.total_trades == 0
    assert pullback_only.trades == []
    assert pullback_only.metrics.cancelled_orders == 0

    uptrend_only = run_walk_forward_simulation(
        _make_dataset(start_date=start_date, as_of_date=as_of_date, tickers_data=[uptrend]),
        config,
    )
    combined = run_walk_forward_simulation(
        _make_dataset(start_date=start_date, as_of_date=as_of_date, tickers_data=[uptrend, pullback]),
        config,
    )

    assert uptrend_only.metrics.total_trades >= 1
    assert combined.metrics.total_trades == uptrend_only.metrics.total_trades
    assert all(trade.ticker == "UPTRD" for trade in combined.trades)
    assert combined.metrics.win_rate == uptrend_only.metrics.win_rate
    assert combined.metrics.max_drawdown_eur == uptrend_only.metrics.max_drawdown_eur
    assert combined.metrics.net_return_after_costs_pct == uptrend_only.metrics.net_return_after_costs_pct
    assert combined.metrics.ending_equity_eur == uptrend_only.metrics.ending_equity_eur
