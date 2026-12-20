"""Challenger regression and boundary tests for Issue #326 (close > SMA50 gate)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import pytest
from sqlmodel import Session

from app.db.models import (
    EarningsEvent,
    Fundamental,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    TechnicalFeature,
)
from app.db.repository import (
    upsert_earnings_events,
    upsert_fundamental,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_features,
)
from app.domain.fundamentals import DeterministicFundamentalAnalysis, FundamentalMetricRef, FundamentalRuleResult
from app.domain.technicals import DeterministicTechnicalAnalysis, TechnicalMetricRef, TechnicalRuleResult
from app.schemas.fundamentals import (
    FundamentalAnalysisRequest,
    FundamentalAssessmentResponse,
    FundamentalAssessmentResult,
    FundamentalAssessmentValidation,
    FundamentalContextCoverage,
)
from app.schemas.technicals import (
    TechnicalAnalysisRequest,
    TechnicalAssessmentResponse,
    TechnicalAssessmentResult,
    TechnicalAssessmentValidation,
    TechnicalContextCoverage,
)
from app.services.analyzer import ENGINE_VERSION, analyze
from app.services.backtest import (
    BACKTEST_ENGINE_VERSION,
    BacktestDataset,
    BacktestStrategyConfig,
    TickerMarketData,
    run_walk_forward_simulation,
)
from app.services.fundamental_policy import apply_fundamental_policy
from app.services.scorecard import MetricDirection, build_scorecard, compare
from app.services.screening import run_screening
from app.services.technical_policy import apply_technical_policy
from app.services.universe_diagnostics import build_universe_diagnostics

AS_OF_DATE = date(2026, 2, 10)


def _weekday_dates(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _seed_ticker(
    db_engine,
    *,
    ticker: str,
    sector: SectorTag = SectorTag.ai,
    as_of_date: date = AS_OF_DATE,
    latest_close: Decimal = Decimal("100.0000"),
    latest_bar_date: Optional[date] = None,
    sma_50: Optional[Decimal] = Decimal("95.0000"),
    sma_200: Optional[Decimal] = Decimal("90.0000"),
    rsi_14: Decimal = Decimal("55.0000"),
    volume_trend: Decimal = Decimal("1.250000"),
    fundamental: Optional[Fundamental] = None,
    include_fundamental: bool = True,
    vix: Decimal = Decimal("18.000"),
    eur_usd: Decimal = Decimal("1.100000"),
) -> Security:
    bar_end = latest_bar_date or as_of_date
    bar_dates = _weekday_dates(bar_end - timedelta(days=310), 210)
    bar_dates[-1] = bar_end

    with Session(db_engine) as session:
        sec = Security(
            ticker=ticker,
            name=f"{ticker} Inc.",
            exchange="NASDAQ",
            sector_tag=sector,
            currency="USD",
            is_active=True,
        )
        session.add(sec)
        session.commit()
        session.refresh(sec)

    assert sec.id is not None
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(bar_dates):
        close = latest_close if idx == len(bar_dates) - 1 else Decimal("100.0000")
        bars.append(
            PriceBar(
                security_id=sec.id,
                bar_date=bar_date,
                open=close - Decimal("0.2000"),
                high=close + Decimal("1.0000"),
                low=close - Decimal("1.0000"),
                close=close,
                volume=1_500_000,
            )
        )
    upsert_price_bars(bars, engine=db_engine)
    upsert_technical_features(
        [
            TechnicalFeature(
                security_id=sec.id,
                as_of_date=bar_end,
                rsi_14=rsi_14,
                sma_50=sma_50,
                sma_200=sma_200,
                volume_trend=volume_trend,
            )
        ],
        engine=db_engine,
    )
    if include_fundamental:
        fund_row = fundamental or Fundamental(
            security_id=sec.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.250000"),
            fcf=Decimal("1000000000.0000"),
            debt_to_equity=Decimal("0.400000"),
            eps_trend=Decimal("0.150000"),
            margins=Decimal("0.220000"),
            raw_payload={},
        )
        fund_row.security_id = sec.id
        upsert_fundamental(fund_row, engine=db_engine)
    upsert_macro_daily_rows(
        [MacroDaily(obs_date=as_of_date, vix=vix, eur_usd=eur_usd)],
        engine=db_engine,
    )
    upsert_earnings_events(
        [EarningsEvent(security_id=sec.id, report_date=as_of_date + timedelta(days=30), confirmed=True)],
        engine=db_engine,
    )
    return sec


def _make_sim_dataset(
    *,
    dates: list[date],
    signal_idx: int,
    latest_close: Decimal,
    sma_50: Optional[Decimal],
    sma_200: Optional[Decimal] = Decimal("90.0000"),
    bar_date_override: Optional[date] = None,
    include_fundamental: bool = True,
    constant_bars_without_feature: bool = False,
) -> BacktestDataset:
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        if constant_bars_without_feature:
            close = Decimal("100.0000")
        elif idx >= signal_idx:
            close = latest_close
        else:
            close = Decimal("100.0000")
        actual_date = bar_date_override if (idx == signal_idx and bar_date_override is not None) else bar_date
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=actual_date,
                open=close - Decimal("0.2000"),
                high=close + Decimal("1.0000"),
                low=close - Decimal("1.0000"),
                close=close,
                volume=1_500_000,
            )
        )
    spike_high = Decimal("115.0000") if constant_bars_without_feature else Decimal("120.0000")
    bars[signal_idx - 10] = PriceBar(
        security_id=1,
        bar_date=bars[signal_idx - 10].bar_date,
        open=Decimal("100.0000"),
        high=spike_high,
        low=Decimal("99.0000"),
        close=Decimal("100.0000"),
        volume=1_500_000,
    )

    features: dict[date, TechnicalFeature] = {}
    if not constant_bars_without_feature:
        for feat_idx in (signal_idx, signal_idx + 1):
            features[bars[feat_idx].bar_date] = TechnicalFeature(
                security_id=1,
                as_of_date=bars[feat_idx].bar_date,
                rsi_14=Decimal("55.0000"),
                sma_50=sma_50,
                sma_200=sma_200,
                volume_trend=Decimal("1.500000"),
            )

    fundamentals = (
        (
            Fundamental(
                security_id=1,
                as_of_date=dates[0],
                revenue_growth=Decimal("0.30"),
                fcf=Decimal("1000000000.00"),
                debt_to_equity=Decimal("0.30"),
                eps_trend=Decimal("0.20"),
                margins=Decimal("0.25"),
                raw_payload={},
            ),
        )
        if include_fundamental
        else ()
    )
    earnings = EarningsEvent(
        security_id=1,
        report_date=dates[-1] + timedelta(days=45),
        confirmed=True,
    )
    tmd = TickerMarketData(
        ticker="PROBE",
        sector_tag="ai",
        is_active=True,
        bars=tuple(bars),
        bar_dates=tuple(b.bar_date for b in bars),
        bar_by_date={b.bar_date: b for b in bars},
        stored_features_by_date=features,
        earnings_dates=(earnings.report_date,),
        earnings_by_date={earnings.report_date: earnings},
        has_projected_observations=False,
        fundamental_observations=(),
        fundamentals=fundamentals,
        fundamental_dates=tuple(f.as_of_date for f in fundamentals),
    )
    sessions = tuple(
        sorted({b.bar_date for b in bars if dates[signal_idx] <= b.bar_date <= dates[signal_idx + 2]})
    )
    return BacktestDataset(
        start_date=dates[signal_idx],
        as_of_date=dates[signal_idx + 2],
        tickers={"PROBE": tmd},
        macro_dates=(dates[0],),
        macro_vix_by_date={dates[0]: Decimal("18.000")},
        sessions=sessions,
    )


@pytest.mark.parametrize(
    ("ticker", "close", "sma_50", "expected_decision", "expected_rule_id", "expected_score"),
    [
        ("EQSMA", Decimal("100.0000"), Decimal("100.0000"), "watchlist", "below_sma50", 10),
        ("TICKUP", Decimal("100.0001"), Decimal("100.0000"), "trade", "checklist_passed", 11),
        ("TICKDN", Decimal("100.0000"), Decimal("100.0001"), "watchlist", "below_sma50", 10),
    ],
)
def test_analyze_exact_sma50_boundary_and_minimal_tick_with_real_db(
    db_engine,
    ticker: str,
    close: Decimal,
    sma_50: Decimal,
    expected_decision: str,
    expected_rule_id: str,
    expected_score: int,
):
    _seed_ticker(db_engine, ticker=ticker, latest_close=close, sma_50=sma_50)

    response = analyze(ticker, engine=db_engine, today=AS_OF_DATE)

    assert response.engine_version == ENGINE_VERSION == "v1.rules.1"
    assert response.decision == expected_decision
    assert response.warnings == []
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert response.diagnosis.rule_id == expected_rule_id
    assert response.diagnosis.checklist_score == expected_score

    if expected_decision == "trade":
        assert response.entry_range is not None
        assert response.stop_loss is not None
        assert response.take_profit is not None
        assert response.shares is not None and response.shares >= 1
        assert not any("below_sma50" in reason for reason in response.reasons)
    else:
        assert response.entry_range is None
        assert response.stop_loss is None
        assert response.take_profit is None
        assert response.position_size_eur is None
        assert response.shares is None
        assert "below_sma50: close <= sma_50 or missing (capped at watchlist)" in response.reasons


def test_backtest_simulator_exact_sma50_equality_minimal_tick_and_computed_sma(db_engine):
    del db_engine
    dates = _weekday_dates(date(2025, 1, 2), 215)
    sig_idx = 205
    cfg = BacktestStrategyConfig(
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.5"),
        tp2_r_multiple=Decimal("2.0"),
        time_stop_sessions=5,
    )

    eq_res = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("100.0000"),
            sma_50=Decimal("100.0000"),
        ),
        cfg,
    )
    assert eq_res.metrics.engine_version == BACKTEST_ENGINE_VERSION == "v1.rules.1.backtest.1"
    assert eq_res.metrics.total_trades == 0

    down_tick_res = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("100.0000"),
            sma_50=Decimal("100.0001"),
        ),
        cfg,
    )
    assert down_tick_res.metrics.total_trades == 0

    flat_computed_res = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("100.0000"),
            sma_50=None,
            constant_bars_without_feature=True,
        ),
        cfg,
    )
    assert flat_computed_res.metrics.total_trades == 0

    up_tick_res = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("100.0001"),
            sma_50=Decimal("100.0000"),
        ),
        cfg,
    )
    assert up_tick_res.metrics.total_trades == 1


@pytest.mark.parametrize(
    ("ticker", "fundamental_kwargs", "rsi_14", "expected_decision", "expected_rule_id", "expected_score"),
    [
        (
            "LOW4",
            dict(
                revenue_growth=Decimal("0.05"),
                fcf=Decimal("-100.0"),
                debt_to_equity=Decimal("2.0"),
                eps_trend=Decimal("0.0"),
                margins=Decimal("0.05"),
            ),
            Decimal("55.0000"),
            "no_trade",
            "score_below_watchlist",
            4,
        ),
        (
            "MID5",
            dict(
                revenue_growth=Decimal("0.05"),
                fcf=Decimal("-100.0"),
                debt_to_equity=Decimal("0.4"),
                eps_trend=Decimal("0.0"),
                margins=Decimal("0.05"),
            ),
            Decimal("55.0000"),
            "watchlist",
            "score_below_trade",
            5,
        ),
        (
            "MID7",
            dict(
                revenue_growth=Decimal("0.25"),
                fcf=Decimal("-100.0"),
                debt_to_equity=Decimal("0.4"),
                eps_trend=Decimal("0.0"),
                margins=Decimal("0.05"),
            ),
            Decimal("55.0000"),
            "watchlist",
            "score_below_trade",
            7,
        ),
    ],
)
def test_low_and_mid_scores_with_below_sma50_preserve_decision_and_diagnosis(
    db_engine,
    ticker: str,
    fundamental_kwargs: dict,
    rsi_14: Decimal,
    expected_decision: str,
    expected_rule_id: str,
    expected_score: int,
):
    fund = Fundamental(
        security_id=1,
        as_of_date=date(2025, 12, 31),
        raw_payload={},
        **fundamental_kwargs,
    )
    _seed_ticker(
        db_engine,
        ticker=ticker,
        latest_close=Decimal("100.0000"),
        sma_50=Decimal("105.0000"),
        rsi_14=rsi_14,
        fundamental=fund,
    )

    response = analyze(ticker, engine=db_engine, today=AS_OF_DATE)

    assert response.decision == expected_decision
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "checklist"
    assert response.diagnosis.rule_id == expected_rule_id
    assert response.diagnosis.checklist_score == expected_score
    assert not any("below_sma50" in reason for reason in response.reasons)


def test_stale_and_no_fundamentals_with_sma50_and_scorecard_bucketing(db_engine):
    stale_date = AS_OF_DATE - timedelta(days=14)
    _seed_ticker(
        db_engine,
        ticker="STLUP",
        latest_close=Decimal("105.0000"),
        latest_bar_date=stale_date,
        sma_50=Decimal("100.0000"),
    )
    _seed_ticker(
        db_engine,
        ticker="STLDN",
        latest_close=Decimal("100.0000"),
        latest_bar_date=stale_date,
        sma_50=Decimal("105.0000"),
    )
    _seed_ticker(
        db_engine,
        ticker="NFUP",
        latest_close=Decimal("105.0000"),
        sma_50=Decimal("100.0000"),
        include_fundamental=False,
    )
    _seed_ticker(
        db_engine,
        ticker="NFDN",
        latest_close=Decimal("100.0000"),
        sma_50=Decimal("105.0000"),
        include_fundamental=False,
    )

    screening = run_screening(engine=db_engine, today=AS_OF_DATE, verbose=True)
    by_ticker = {item.ticker: item for item in screening.items}

    assert by_ticker["STLUP"].decision == "watchlist"
    assert by_ticker["STLUP"].warnings == ["stale_price_data"]
    assert by_ticker["STLUP"].diagnosis is not None
    assert by_ticker["STLUP"].diagnosis.rule_id == "checklist_passed"
    assert by_ticker["STLUP"].confidence == pytest.approx(0.95)

    assert by_ticker["STLDN"].decision == "watchlist"
    assert by_ticker["STLDN"].warnings == ["stale_price_data"]
    assert by_ticker["STLDN"].diagnosis is not None
    assert by_ticker["STLDN"].diagnosis.rule_id == "below_sma50"
    assert by_ticker["STLDN"].diagnosis.missing_data == ["price_data"]
    assert by_ticker["STLDN"].confidence == pytest.approx(0.86)
    assert any("below_sma50" in r for r in (by_ticker["STLDN"].reasons or []))

    assert by_ticker["NFUP"].decision == "watchlist"
    assert by_ticker["NFUP"].diagnosis is not None
    assert by_ticker["NFUP"].diagnosis.rule_id == "score_below_trade"

    assert by_ticker["NFDN"].decision == "no_trade"
    assert by_ticker["NFDN"].diagnosis is not None
    assert by_ticker["NFDN"].diagnosis.rule_id == "score_below_watchlist"

    scorecard = build_scorecard(screening)
    assert scorecard.blocked_by_counts == {
        "checklist/below_sma50": 1,
        "checklist/checklist_passed": 1,
        "checklist/score_below_trade": 1,
        "checklist/score_below_watchlist": 1,
    }

    baseline = build_scorecard(
        screening.model_copy(
            update={
                "items": [
                    item.model_copy(update={"debug_reason": "checklist/checklist_passed: score 10/11"})
                    if item.ticker == "STLDN"
                    else item
                    for item in screening.items
                ]
            }
        )
    )
    delta = compare(baseline, scorecard)
    below_change = next(c for c in delta.changes if c.name == "blocked_by:checklist/below_sma50")
    assert below_change.direction is MetricDirection.NEUTRAL
    assert not delta.has_regressions

    diagnostics = build_universe_diagnostics(engine=db_engine, today=AS_OF_DATE)
    assert diagnostics.blocked_by["checklist"]["below_sma50"] == 1
    assert diagnostics.blocked_by["checklist"]["checklist_passed"] == 1

    # Simulator parity: no_fundamentals and missing sma_50 never trade
    dates = _weekday_dates(date(2025, 1, 2), 215)
    sig_idx = 205
    cfg = BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=Decimal("1.5"))
    missing_sma50_sim = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("105.0000"),
            sma_50=None,
        ),
        cfg,
    )
    no_fund_sim = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=sig_idx,
            latest_close=Decimal("105.0000"),
            sma_50=Decimal("100.0000"),
            include_fundamental=False,
        ),
        cfg,
    )
    assert missing_sma50_sim.metrics.total_trades == 0
    assert no_fund_sim.metrics.total_trades == 0


def test_deep_below_sma200_hard_veto_stays_no_trade_when_below_sma50(db_engine):
    _seed_ticker(
        db_engine,
        ticker="DEEPV",
        latest_close=Decimal("89.0000"),
        sma_50=Decimal("95.0000"),
        sma_200=Decimal("100.0000"),
    )

    response = analyze("DEEPV", engine=db_engine, today=AS_OF_DATE)

    assert response.decision == "no_trade"
    assert response.warnings == []
    assert response.diagnosis is not None
    assert response.diagnosis.stage == "hard_veto"
    assert response.diagnosis.rule_id == "deep_below_sma200"
    assert len(response.reasons) == 1
    assert response.reasons[0].startswith("deep_below_sma200:")

    dates = _weekday_dates(date(2025, 1, 2), 215)
    sim = run_walk_forward_simulation(
        _make_sim_dataset(
            dates=dates,
            signal_idx=205,
            latest_close=Decimal("89.0000"),
            sma_50=Decimal("95.0000"),
            sma_200=Decimal("100.0000"),
        ),
        BacktestStrategyConfig(tp1_policy="r_multiple", tp1_r_multiple=Decimal("1.5")),
    )
    assert sim.metrics.total_trades == 0


def test_specialist_policies_never_promote_below_sma50_watchlist_to_trade(db_engine):
    _seed_ticker(
        db_engine,
        ticker="POLWL",
        latest_close=Decimal("100.0000"),
        sma_50=Decimal("100.0000"),
    )
    det_resp = analyze("POLWL", engine=db_engine, today=AS_OF_DATE)
    assert det_resp.decision == "watchlist"
    assert det_resp.diagnosis is not None
    assert det_resp.diagnosis.rule_id == "below_sma50"
    assert det_resp.diagnosis.checklist_score == 10

    fund_req = FundamentalAnalysisRequest(
        run_id="run-326-pol",
        context_hash="ctx-326-pol",
        ticker="POLWL",
        company_name="POLWL Inc.",
        sector="ai",
        currency="USD",
        snapshot_at=datetime(2026, 2, 10, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=AS_OF_DATE,
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="POLWL",
            as_of_date=date(2025, 12, 31),
            score=2,
            maximum_score=6,
            rule_results=[
                FundamentalRuleResult(
                    rule_id="revenue_growth",
                    status="passed",
                    points_awarded=2,
                    points_available=2,
                    metric_ids=["revenue_growth:2025-12-31"],
                    explanation="revenue_growth: 0.25 > 0.15 min",
                )
            ],
            warnings=[],
            metrics=[
                FundamentalMetricRef(
                    metric_id="revenue_growth:2025-12-31",
                    name="Revenue growth",
                    value=Decimal("0.25"),
                    unit="ratio",
                    period_end=date(2025, 12, 31),
                )
            ],
        ),
        metric_series=[],
        evidence_chunks=[],
        coverage=FundamentalContextCoverage(),
    )
    fund_res = FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id="run-326-pol",
            context_hash=fund_req.context_hash,
            status="completed",
            overall_signal="positive",
            proposed_score_adjustment=0,
            findings=[],
            contradictions=[],
            material_red_flags=[],
            evidence_coverage=1.0,
            missing_information=[],
            summary="Neutral fundamentals.",
        ),
        validation=FundamentalAssessmentValidation(accepted=True),
        raw_output="{}",
        latency_ms=1.0,
        token_usage={},
        model_name="test-model",
        prompt_version="fundamental-analyst.v1",
    )
    fund_effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=det_resp,
        request=fund_req,
        assessment_result=fund_res,
    )
    assert fund_effect.final_decision == "watchlist"
    assert fund_effect.counterfactual_decision == "watchlist"
    assert fund_effect.decision_changed is False

    tech_req = TechnicalAnalysisRequest(
        run_id="run-326-pol",
        context_hash="ctx-326-pol",
        ticker="POLWL",
        sector="ai",
        snapshot_at=datetime(2026, 2, 10, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=AS_OF_DATE,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="POLWL",
            as_of_date=AS_OF_DATE,
            score=0,
            maximum_score=5,
            rule_results=[
                TechnicalRuleResult(
                    rule_id="close_vs_sma50",
                    status="failed",
                    points_awarded=0,
                    points_available=1,
                    metric_ids=["close:2026-02-10", "sma_50:2026-02-10"],
                    explanation="close: 100.00 <= sma_50: 100.00",
                )
            ],
            warnings=[],
            metrics=[
                TechnicalMetricRef(
                    metric_id="close:2026-02-10",
                    metric_name="close",
                    value=Decimal("100.0000"),
                    unit="price",
                    as_of_date=AS_OF_DATE,
                ),
                TechnicalMetricRef(
                    metric_id="sma_50:2026-02-10",
                    metric_name="sma_50",
                    value=Decimal("100.0000"),
                    unit="price",
                    as_of_date=AS_OF_DATE,
                ),
            ],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(bar_count=210),
    )
    tech_res = TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id="run-326-pol",
            context_hash=tech_req.context_hash,
            status="completed",
            overall_signal="neutral",
            trend_state="range",
            momentum_state="stable",
            proposed_score_adjustment=0,
            findings=[],
            contradictions=[],
            risk_flags=[],
            missing_information=[],
            summary="Neutral technicals.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        raw_output="{}",
        latency_ms=1.0,
        token_usage={},
        model_name="test-model",
        prompt_version="technical-analyst.v1",
    )
    tech_effect = apply_technical_policy(
        mode="enforced",
        deterministic_response=det_resp,
        post_fundamental_response=det_resp.model_copy(update={"fundamental_agent_effect": fund_effect}),
        request=tech_req,
        assessment_result=tech_res,
    )
    assert tech_effect.final_decision == "watchlist"
    assert tech_effect.counterfactual_decision == "watchlist"
    assert tech_effect.decision_changed is False
