"""Black-box acceptance tests for Issue #312 R1: cross-sectional ranking & screening."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
import json
from pathlib import Path
import time

import exchange_calendars as xcals
import pandas as pd
import pytest
from sqlalchemy import event
from sqlmodel import Session, select

from app.db.models import (
    Fundamental,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    TechnicalFeature,
)
from app.db.repository import (
    get_ranking_inputs_for_tickers,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_features,
)
from app.ingestion.universe import seed_universe
from app.main import app
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.screening import ScreeningResponse
from app.services.ranking import (
    ATR_FLOOR_PCT,
    FACTOR_WEIGHTS,
    RankingCandidate,
    compute_cross_sectional_scores,
    compute_quality_score,
    compute_rs_momentum,
    compute_trend_strength,
    rank_candidates,
)
from app.services.screening import run_screening
from app.trust.invariants import RISK_EQUALITY_FIELDS
from scripts.export_conversational_openapi import (
    build_filtered_openapi_spec,
    main as export_openapi_main,
    render_openapi_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "conversational_agent" / "openapi.json"


def _xnys_sessions(start: date, count: int) -> list[date]:
    cal = xcals.get_calendar("XNYS")
    sessions = cal.sessions[cal.sessions >= pd.Timestamp(start)]
    return [ts.date() for ts in sessions[:count]]


def _make_bars(
    security_id: int,
    dates: list[date],
    *,
    start_close: Decimal,
    daily_step: Decimal,
    spread: Decimal = Decimal("1.00"),
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    for idx, bar_date in enumerate(dates):
        close = start_close + (daily_step * Decimal(idx))
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=close - (spread / Decimal("2")),
                high=close + spread,
                low=max(Decimal("0.01"), close - spread),
                close=close,
                volume=1_500_000,
            )
        )
    return bars


def _seed_security_with_history(
    db_engine,
    *,
    ticker: str,
    sector: SectorTag,
    dates: list[date],
    start_close: Decimal,
    daily_step: Decimal,
    sma_200: Decimal,
    sma_50: Decimal,
    rsi_14: Decimal = Decimal("58.0"),
    revenue_growth: Decimal = Decimal("0.25"),
) -> int:
    with Session(db_engine) as session:
        sec = Security(
            ticker=ticker,
            name=f"{ticker} Corp",
            exchange="NASDAQ",
            sector_tag=sector,
            is_active=True,
        )
        session.add(sec)
        session.commit()
        session.refresh(sec)
        assert sec.id is not None

        bars = _make_bars(sec.id, dates, start_close=start_close, daily_step=daily_step)
        session.add_all(bars)
        session.add(
            TechnicalFeature(
                security_id=sec.id,
                as_of_date=dates[-1],
                rsi_14=rsi_14,
                sma_50=sma_50,
                sma_200=sma_200,
                volume_trend=Decimal("1.20"),
            )
        )
        session.add(
            Fundamental(
                security_id=sec.id,
                as_of_date=dates[0],
                revenue_growth=revenue_growth,
                fcf=Decimal("2500000000.00"),
                debt_to_equity=Decimal("0.30"),
                eps_trend=Decimal("0.18"),
                margins=Decimal("0.24"),
                raw_payload={},
            )
        )
        session.commit()
        return sec.id


def _make_analyze_response(
    ticker: str,
    *,
    decision: str,
    risk_reward: float | None,
    confidence: float,
    checklist_score: int,
    position_size_eur: float | None = 500.0,
) -> AnalyzeResponse:
    if decision == "trade":
        return AnalyzeResponse(
            ticker=ticker,
            decision="trade",
            entry_range=(100.0, 102.0),
            stop_loss=95.0,
            take_profit=(115.0, 120.0),
            risk_reward=risk_reward,
            position_size_eur=position_size_eur,
            shares=4,
            position_size_usd=440.0,
            fx_usd_per_eur=1.1,
            account_size_eur=10000.0,
            confidence=confidence,
            reasons=["checklist_passed"],
            warnings=[],
            engine_version="v1.rules.1",
            trace_id="",
            diagnosis=DecisionDiagnosis(
                stage="checklist",
                rule_id="checklist_passed",
                detail=f"score {checklist_score}/11",
                checklist_score=checklist_score,
                missing_data=[],
                debug_reason=f"checklist/checklist_passed: score {checklist_score}/11",
            ),
        )
    return AnalyzeResponse(
        ticker=ticker,
        decision=decision,  # type: ignore[arg-type]
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        confidence=confidence,
        reasons=[f"{decision}_reason"],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id="",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id=f"{decision}_rule",
            detail=f"score {checklist_score}/11",
            checklist_score=checklist_score,
            missing_data=[],
            debug_reason=f"checklist/{decision}_rule: score {checklist_score}/11",
        ),
    )


def test_composite_factor_ordering_and_tie_breaking():
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(140)]
    leader_bars = _make_bars(1, dates, start_close=Decimal("100"), daily_step=Decimal("0.60"))
    mid_bars = _make_bars(2, dates, start_close=Decimal("100"), daily_step=Decimal("0.25"))
    lag_bars = _make_bars(3, dates, start_close=Decimal("100"), daily_step=Decimal("0.05"))

    candidates = [
        RankingCandidate(
            ticker="LAG",
            bars=lag_bars,
            sma_200=Decimal("98"),
            risk_reward=Decimal("1.60"),
            confidence=Decimal("0.75"),
            checklist_score=8,
        ),
        RankingCandidate(
            ticker="LEAD",
            bars=leader_bars,
            sma_200=Decimal("120"),
            risk_reward=Decimal("3.20"),
            confidence=Decimal("0.90"),
            checklist_score=11,
        ),
        RankingCandidate(
            ticker="MID",
            bars=mid_bars,
            sma_200=Decimal("110"),
            risk_reward=Decimal("2.40"),
            confidence=Decimal("0.80"),
            checklist_score=9,
        ),
    ]

    ranked = rank_candidates(candidates)
    assert [item.ticker for item in ranked] == ["LEAD", "MID", "LAG"]
    assert [item.cross_sectional_rank for item in ranked] == [1, 2, 3]
    assert sum(FACTOR_WEIGHTS.values()) == Decimal("1.00")
    # For N=3 distinct items: top percentile = (2 + 0.5)/3 = 5/6 -> 0.833333
    assert ranked[0].ranking_score == Decimal("0.833333")
    assert ranked[1].ranking_score == Decimal("0.500000")
    assert ranked[2].ranking_score == Decimal("0.166667")

    # Deterministic tie-breaking: (-ranking_score, -risk_reward, -confidence, ticker)
    tied = rank_candidates(
        [
            RankingCandidate(ticker="ZETA", rs_momentum=Decimal("2.0"), trend_strength=Decimal("0.2"),
                             risk_reward=Decimal("2.0"), confidence=Decimal("0.80"), checklist_score=9),
            RankingCandidate(ticker="BETA", rs_momentum=Decimal("2.0"), trend_strength=Decimal("0.2"),
                             risk_reward=Decimal("2.0"), confidence=Decimal("0.90"), checklist_score=9),
            RankingCandidate(ticker="ALPHA", rs_momentum=Decimal("2.0"), trend_strength=Decimal("0.2"),
                             risk_reward=Decimal("2.0"), confidence=Decimal("0.90"), checklist_score=9),
            RankingCandidate(ticker="RRTOP", rs_momentum=Decimal("2.0"), trend_strength=Decimal("0.2"),
                             risk_reward=Decimal("2.5"), confidence=Decimal("0.70"), checklist_score=9),
        ]
    )
    assert [item.ticker for item in tied] == ["RRTOP", "ALPHA", "BETA", "ZETA"]
    assert [item.cross_sectional_rank for item in tied] == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("bad_value",),
    [(None,), (float("nan"),), (float("inf"),), (float("-inf"),), (Decimal("NaN"),), (Decimal("Infinity"),)],
)
def test_ranking_edge_cases_non_finite_and_invalid_inputs(bad_value):
    assert compute_trend_strength(Decimal("100"), bad_value) is None
    assert compute_trend_strength(Decimal("100"), Decimal("0")) is None
    assert compute_trend_strength(Decimal("100"), Decimal("-5")) is None
    assert compute_trend_strength(bad_value, Decimal("100")) is None
    assert compute_quality_score(None) is None
    assert compute_quality_score(-1) is None

    ranked = rank_candidates(
        [
            RankingCandidate(
                ticker="BROKEN",
                rs_momentum=bad_value,
                trend_strength=bad_value,
                risk_reward=bad_value,
                confidence=bad_value,
                checklist_score=None,
            ),
            RankingCandidate(
                ticker="VALID",
                rs_momentum=Decimal("1.5"),
                trend_strength=Decimal("0.15"),
                risk_reward=Decimal("2.0"),
                confidence=Decimal("0.80"),
                checklist_score=9,
            ),
        ]
    )
    assert [item.ticker for item in ranked] == ["VALID", "BROKEN"]
    assert ranked[1].ranking_score == Decimal("0.000000")
    assert ranked[1].risk_reward == Decimal("0")
    assert ranked[1].confidence == Decimal("0")


def test_ranking_short_bars_near_zero_atr_floor_and_single_candidate():
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(25)]
    assert compute_rs_momentum([]) is None
    assert compute_rs_momentum(_make_bars(1, dates[:1], start_close=Decimal("100"), daily_step=Decimal("0"))) is None

    # Flat prices -> zero ATR -> clamped to ATR_FLOOR_PCT = 0.005 without ZeroDivisionError
    flat_bars = _make_bars(1, dates, start_close=Decimal("100"), daily_step=Decimal("0"), spread=Decimal("0"))
    # Bump final bar slightly so ret_6m > 0 while ATR stays ~0 or near-floor
    flat_bars[-1] = PriceBar(
        security_id=1,
        bar_date=dates[-1],
        open=Decimal("100.00"),
        high=Decimal("100.01"),
        low=Decimal("100.00"),
        close=Decimal("100.01"),
        volume=1_000_000,
    )
    rs = compute_rs_momentum(flat_bars)
    assert rs is not None
    expected_ret = Decimal("0.0001")
    assert rs <= (expected_ret / ATR_FLOOR_PCT) + Decimal("0.0001")

    # Single candidate N=1 -> mid-rank pct = 0.5 across all non-missing factors -> 0.500000
    single = rank_candidates(
        [
            RankingCandidate(
                ticker="SOLO",
                bars=flat_bars,
                sma_200=Decimal("95"),
                risk_reward=Decimal("2.0"),
                confidence=Decimal("0.85"),
                checklist_score=9,
            )
        ]
    )
    assert len(single) == 1
    assert single[0].cross_sectional_rank == 1
    assert single[0].ranking_score == Decimal("0.500000")

    # All ties -> identical ranking_score (0.500000), broken alphabetically
    ties = compute_cross_sectional_scores(
        [
            RankingCandidate(ticker="B", rs_momentum=Decimal("1"), trend_strength=Decimal("0.1"),
                             risk_reward=Decimal("2"), confidence=Decimal("0.8"), checklist_score=8),
            RankingCandidate(ticker="A", rs_momentum=Decimal("1"), trend_strength=Decimal("0.1"),
                             risk_reward=Decimal("2"), confidence=Decimal("0.8"), checklist_score=8),
        ]
    )
    assert list(ties.keys()) == ["A", "B"]
    assert ties["A"].ranking_score == ties["B"].ranking_score == Decimal("0.500000")


def test_zero_lookahead_and_batch_query_budget_in_db(db_engine):
    sessions = _xnys_sessions(date(2025, 1, 2), 230)
    as_of = sessions[209]
    future_dates = sessions[210:]

    sec_a_id = _seed_security_with_history(
        db_engine,
        ticker="ALPHA",
        sector=SectorTag.ai,
        dates=sessions[:210],
        start_close=Decimal("100"),
        daily_step=Decimal("0.50"),
        sma_200=Decimal("140"),
        sma_50=Decimal("185"),
    )
    sec_b_id = _seed_security_with_history(
        db_engine,
        ticker="BETA",
        sector=SectorTag.defence,
        dates=sessions[:210],
        start_close=Decimal("100"),
        daily_step=Decimal("0.15"),
        sma_200=Decimal("115"),
        sma_50=Decimal("125"),
    )
    upsert_macro_daily_rows([MacroDaily(obs_date=as_of, vix=Decimal("16.0"), eur_usd=Decimal("1.10"))], engine=db_engine)

    executed_sql: list[str] = []

    def _capture_sql(_conn, _cursor, statement, _parameters, _context, _executemany):
        executed_sql.append(statement)

    event.listen(db_engine, "before_cursor_execute", _capture_sql)
    try:
        bars_before, feat_before = get_ranking_inputs_for_tickers(
            ["ALPHA", "BETA"],
            as_of_date=as_of,
            engine=db_engine,
        )
    finally:
        event.remove(db_engine, "before_cursor_execute", _capture_sql)

    assert len(executed_sql) <= 2
    assert all(bar.bar_date <= as_of for bar in bars_before["ALPHA"])
    assert [bar.bar_date for bar in bars_before["ALPHA"]] == sorted(
        bar.bar_date for bar in bars_before["ALPHA"]
    )
    assert feat_before["ALPHA"].as_of_date <= as_of

    screening_before = run_screening(engine=db_engine, today=as_of)

    # Inject extreme future bars and features strictly after as_of_date
    future_bars = [
        *_make_bars(sec_a_id, future_dates, start_close=Decimal("1.00"), daily_step=Decimal("0.01")),
        *_make_bars(sec_b_id, future_dates, start_close=Decimal("9999.00"), daily_step=Decimal("50.00")),
    ]
    upsert_price_bars(future_bars, engine=db_engine)
    upsert_technical_features(
        [
            TechnicalFeature(
                security_id=sec_a_id,
                as_of_date=future_dates[-1],
                rsi_14=Decimal("20.0"),
                sma_50=Decimal("500.0"),
                sma_200=Decimal("9999.0"),
            ),
            TechnicalFeature(
                security_id=sec_b_id,
                as_of_date=future_dates[-1],
                rsi_14=Decimal("60.0"),
                sma_50=Decimal("100.0"),
                sma_200=Decimal("10.0"),
            ),
        ],
        engine=db_engine,
    )

    bars_after, feat_after = get_ranking_inputs_for_tickers(["ALPHA", "BETA"], as_of_date=as_of, engine=db_engine)
    assert [b.bar_date for b in bars_after["ALPHA"]] == [b.bar_date for b in bars_before["ALPHA"]]
    assert [b.close for b in bars_after["BETA"]] == [b.close for b in bars_before["BETA"]]
    assert feat_after["BETA"].as_of_date == feat_before["BETA"].as_of_date

    screening_after = run_screening(engine=db_engine, today=as_of)
    assert [(i.ticker, i.ranking_score, i.cross_sectional_rank) for i in screening_after.items] == [
        (i.ticker, i.ranking_score, i.cross_sectional_rank) for i in screening_before.items
    ]


def test_run_screening_engine_none_preserves_decisions_risk_fields_and_non_trade_order(monkeypatch):
    securities = [
        Security(ticker="T_LOW", name="Low", exchange="NYSE", sector_tag=SectorTag.ai),
        Security(ticker="T_HIGH", name="High", exchange="NYSE", sector_tag=SectorTag.space),
        Security(ticker="W_HIGH", name="Watch H", exchange="NYSE", sector_tag=SectorTag.nuclear),
        Security(ticker="W_LOW", name="Watch L", exchange="NYSE", sector_tag=SectorTag.defence),
        Security(ticker="N_ONLY", name="NoTrade", exchange="NYSE", sector_tag=SectorTag.quantum),
        Security(ticker="ERR_ONE", name="Error", exchange="NYSE", sector_tag=SectorTag.energy),
    ]
    responses = {
        "T_LOW": _make_analyze_response("T_LOW", decision="trade", risk_reward=1.6, confidence=0.95, checklist_score=8),
        "T_HIGH": _make_analyze_response("T_HIGH", decision="trade", risk_reward=3.2, confidence=0.70, checklist_score=11),
        "W_HIGH": _make_analyze_response("W_HIGH", decision="watchlist", risk_reward=None, confidence=0.65, checklist_score=6),
        "W_LOW": _make_analyze_response("W_LOW", decision="watchlist", risk_reward=None, confidence=0.50, checklist_score=5),
        "N_ONLY": _make_analyze_response("N_ONLY", decision="no_trade", risk_reward=None, confidence=0.20, checklist_score=2),
    }

    def fake_analyze(ticker, engine=None, today=None, **_kwargs):
        if ticker == "ERR_ONE":
            raise RuntimeError("simulated error")
        return responses[ticker]

    monkeypatch.setattr("app.services.screening.list_active_securities", lambda engine=None: securities)
    monkeypatch.setattr("app.services.screening.get_latest_eur_usd", lambda engine=None, as_of_date=None: Decimal("1.10"))
    monkeypatch.setattr("app.services.analyzer.analyze", fake_analyze)

    result = run_screening(engine=None, today=date(2026, 4, 1))
    assert isinstance(result, ScreeningResponse)
    assert result.trade_count == 2
    assert result.watchlist_count == 2
    assert result.no_trade_count == 1
    assert result.failed_count == 1

    # Trades ranked by ranking_score (T_HIGH beats T_LOW despite lower confidence);
    # non-trades preserve watchlist/no_trade/error relative ordering with None ranking fields.
    assert [item.ticker for item in result.items] == ["T_HIGH", "T_LOW", "W_HIGH", "W_LOW", "N_ONLY", "ERR_ONE"]

    by_ticker = {item.ticker: item for item in result.items}
    assert by_ticker["T_HIGH"].cross_sectional_rank == 1
    assert by_ticker["T_LOW"].cross_sectional_rank == 2
    assert by_ticker["T_HIGH"].ranking_score > by_ticker["T_LOW"].ranking_score

    for non_trade in ("W_HIGH", "W_LOW", "N_ONLY", "ERR_ONE"):
        assert by_ticker[non_trade].ranking_score is None
        assert by_ticker[non_trade].cross_sectional_rank is None

    # Verify _RISK_FIELDS on trade items match AnalyzeResponse identically
    for trade_ticker in ("T_HIGH", "T_LOW"):
        expected = responses[trade_ticker]
        actual = by_ticker[trade_ticker]
        for field_name in RISK_EQUALITY_FIELDS:
            if field_name == "account_size_eur":
                continue
            assert getattr(actual, field_name) == getattr(expected, field_name)


def test_run_screening_68_tickers_completes_under_3_seconds(db_engine):
    assert seed_universe(db_engine) == 68
    sessions = _xnys_sessions(date(2025, 1, 2), 215)
    as_of = sessions[-1]

    with Session(db_engine) as session:
        securities = session.exec(select(Security).order_by(Security.ticker.asc())).all()
        assert len(securities) == 68
        bars_to_insert: list[PriceBar] = []
        features_to_insert: list[TechnicalFeature] = []
        funds_to_insert: list[Fundamental] = []
        for idx, sec in enumerate(securities):
            assert sec.id is not None
            step = Decimal("0.05") + Decimal("0.01") * Decimal(idx % 7)
            sec_bars = _make_bars(sec.id, sessions, start_close=Decimal("100"), daily_step=step)
            bars_to_insert.extend(sec_bars)
            features_to_insert.append(
                TechnicalFeature(
                    security_id=sec.id,
                    as_of_date=as_of,
                    rsi_14=Decimal("55.0"),
                    sma_50=Decimal("102.0"),
                    sma_200=Decimal("98.0"),
                    volume_trend=Decimal("1.10"),
                )
            )
            funds_to_insert.append(
                Fundamental(
                    security_id=sec.id,
                    as_of_date=sessions[0],
                    revenue_growth=Decimal("0.22"),
                    fcf=Decimal("1000000000.00"),
                    debt_to_equity=Decimal("0.30"),
                    eps_trend=Decimal("0.15"),
                    margins=Decimal("0.20"),
                    raw_payload={},
                )
            )
        session.add_all(bars_to_insert)
        session.add_all(features_to_insert)
        session.add_all(funds_to_insert)
        session.commit()

    upsert_macro_daily_rows([MacroDaily(obs_date=as_of, vix=Decimal("16.0"), eur_usd=Decimal("1.10"))], engine=db_engine)

    started = time.perf_counter()
    response = run_screening(engine=db_engine, today=as_of)
    elapsed = time.perf_counter() - started

    assert response.universe_size == 68
    assert response.analyzed_count == 68
    assert response.trade_count > 0
    assert elapsed < 3.0, f"68-ticker run_screening took {elapsed:.3f}s (>= 3.0s)"


def test_conversational_openapi_snapshot_zero_drift_and_includes_ranking_fields():
    assert export_openapi_main(["--check"]) == 0
    snapshot_text = SNAPSHOT_PATH.read_text(encoding="utf-8")
    snapshot_dict = json.loads(snapshot_text)
    expected_dict = build_filtered_openapi_spec(app.openapi())
    assert snapshot_dict == expected_dict
    assert snapshot_text == render_openapi_json(expected_dict)

    screening_props = snapshot_dict["components"]["schemas"]["ScreeningItem"]["properties"]
    assert "ranking_score" in screening_props
    assert "cross_sectional_rank" in screening_props
