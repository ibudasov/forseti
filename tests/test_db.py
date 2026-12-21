from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlmodel import Session, select

from app.main import app, get_analysis_engine

from app.db.models import (
    AgentRun,
    AgentRunStep,
    EarningsEvent,
    MacroDaily,
    PriceBar,
    Recommendation,
    Security,
    Fundamental,
    FundamentalObservation,
    TechnicalFeature,
)
from agents.config import load_agent_config
from agents.orchestration.workflow import AgenticAnalysisWorkflow, load_trace
from app.schemas.analyze import AnalysisTrace, TraceStep
from app.schemas.critique import CriticEffect, CriticVersionStamp
from app.db.repository import (
    count_fundamental_observations,
    get_latest_eur_usd,
    get_latest_fundamental,
    get_latest_authoritative_observation,
    get_latest_macro_daily,
    get_latest_technical_feature,
    get_next_earnings_event,
    count_price_bars,
    get_latest_bars,
    list_active_securities,
    list_fundamental_observations,
    save_recommendation,
    upsert_fundamental,
    upsert_fundamental_observations,
    upsert_earnings_event,
    upsert_earnings_events,
    upsert_macro_daily,
    upsert_macro_daily_rows,
    upsert_price_bars,
    upsert_technical_feature,
    save_agent_run,
)
from app.services.fundamental_history import build_fundamental_history
from app.settings import Settings


def test_tables_exist(db_engine):
    inspector = inspect(db_engine)
    assert inspector.has_table("security")
    assert inspector.has_table("price_bar")
    assert inspector.has_table("fundamental")
    assert inspector.has_table("fundamental_observation")
    assert inspector.has_table("earnings_event")
    assert inspector.has_table("macro_daily")
    assert inspector.has_table("technical_feature")
    assert inspector.has_table("recommendation")
    assert inspector.has_table("document_chunk")


def test_agent_run_persists_and_loads_critic_effect_losslessly(db_engine):
    workflow = AgenticAnalysisWorkflow(load_agent_config(Settings(_env_file=None)), engine=db_engine)
    trace = AnalysisTrace(
        run_id="critic-roundtrip",
        trace_id="a" * 32,
        ticker="NVDA",
        final_decision="no_trade",
        token_usage={"total_token_count": 3},
        critic_effect=CriticEffect(
            mode="shadow",
            accepted=True,
            status="completed",
            verdict="reject",
            reason_codes=["critic_reject_applied"],
            objection_counts={"unsupported_claim": 1},
            deterministic_objection_ids=["det:1"],
            model_objection_ids=["model:1"],
            baseline_decision="watchlist",
            proposed_decision="no_trade",
            final_decision="no_trade",
            decision_changed=True,
            baseline_confidence=0.5,
            applied_confidence_penalty=0.1,
            final_confidence=0.4,
            revisions_requested=1,
            revisions_performed=1,
            versions=CriticVersionStamp(
                request_schema_version="1.0",
                critique_schema_version="1.0",
                prompt_version="critic-guardrail.v1",
                model_name="fake-critic",
                policy_version="1.0",
            ),
        ),
        steps=[
            TraceStep(
                sequence=1,
                agent_name="critic_guardrail",
                status="completed",
                output={"verdict": "reject"},
            )
        ],
    )

    workflow._persist_trace(trace)

    loaded = load_trace(trace.run_id, engine=db_engine)
    assert loaded is not None
    assert loaded.trace_id == trace.trace_id
    assert loaded.critic_effect == trace.critic_effect


def test_agent_run_persists_and_loads_session_correlation_and_legacy_nulls(db_engine):
    workflow = AgenticAnalysisWorkflow(load_agent_config(Settings(_env_file=None)), engine=db_engine)
    correlated = AnalysisTrace(
        run_id="correlated-roundtrip",
        trace_id="b" * 32,
        session_id="sess-db-1",
        caller_channel="gemini_enterprise",
        actor_ref="actor_0123456789abcdef01234567",
        ticker="NVDA",
        final_decision="watchlist",
    )
    workflow._persist_trace(correlated)

    loaded = load_trace("correlated-roundtrip", engine=db_engine)
    assert loaded is not None
    assert loaded.session_id == "sess-db-1"
    assert loaded.caller_channel == "gemini_enterprise"
    assert loaded.actor_ref == "actor_0123456789abcdef01234567"

    save_agent_run(
        AgentRun(
            run_id="legacy-null-correlation",
            ticker="NVDA",
            final_decision="watchlist",
            token_usage={},
            warnings=[],
            observed_agents=[],
        ),
        [],
        engine=db_engine,
    )
    legacy_loaded = load_trace("legacy-null-correlation", engine=db_engine)
    assert legacy_loaded is not None
    assert legacy_loaded.session_id is None
    assert legacy_loaded.caller_channel is None
    assert legacy_loaded.actor_ref is None

    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        client = TestClient(app)
        corr_body = client.get("/runs/correlated-roundtrip").json()
        legacy_body = client.get("/runs/legacy-null-correlation").json()
    finally:
        app.dependency_overrides.clear()

    assert corr_body["session_id"] == "sess-db-1"
    assert corr_body["caller_channel"] == "gemini_enterprise"
    assert corr_body["actor_ref"] == "actor_0123456789abcdef01234567"
    assert legacy_body["session_id"] is None
    assert legacy_body["caller_channel"] is None
    assert legacy_body["actor_ref"] is None


def test_load_trace_tolerates_legacy_null_critic_effect(db_engine):
    save_agent_run(
        AgentRun(
            run_id="legacy-null-critic",
            ticker="NVDA",
            final_decision="watchlist",
            token_usage={},
            warnings=[],
            observed_agents=[],
            critic_effect=None,
        ),
        [
            AgentRunStep(
                run_id="legacy-null-critic",
                sequence=1,
                agent_name="critic_guardrail",
                status="skipped",
                output={"reason": "critic_mode_off"},
            )
        ],
        engine=db_engine,
    )

    loaded = load_trace("legacy-null-critic", engine=db_engine)
    assert loaded is not None
    assert loaded.critic_effect is None


def test_load_trace_and_get_run_tolerate_historical_null_synthesizer_and_legacy_steps(db_engine):
    save_agent_run(
        AgentRun(
            run_id="legacy-null-synth",
            ticker="NVDA",
            final_decision="watchlist",
            token_usage={"prompt_token_count": 10, "candidates_token_count": 5, "total_token_count": 15},
            warnings=["agentic_synthesis_unparsable"],
            observed_agents=["decision_synthesizer", "critic_guardrail"],
            critic_effect=None,
            synthesizer_effect=None,
        ),
        [
            AgentRunStep(
                run_id="legacy-null-synth",
                sequence=1,
                agent_name="decision_synthesizer",
                status="degraded",
                tool_calls=["calculate_risk"],
                output={"reason": "unparsable_synthesis", "detail": "invalid_json", "text": "raw"},
            ),
            AgentRunStep(
                run_id="legacy-null-synth",
                sequence=2,
                agent_name="critic_guardrail",
                status="skipped",
                skip_reason="critic_mode_off",
                output=None,
            ),
        ],
        engine=db_engine,
    )

    loaded = load_trace("legacy-null-synth", engine=db_engine)
    assert loaded is not None
    assert loaded.synthesizer_effect is None
    assert loaded.steps[0].tool_calls == ["calculate_risk"]
    assert loaded.steps[0].output == {"reason": "unparsable_synthesis", "detail": "invalid_json", "text": "raw"}
    assert loaded.steps[1].skip_reason == "critic_mode_off"

    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        response = TestClient(app).get("/runs/legacy-null-synth")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert "synthesizer_effect" not in body
    assert body["steps"][0]["tool_calls"] == ["calculate_risk"]
    assert body["steps"][0]["output"]["reason"] == "unparsable_synthesis"
    assert body["steps"][1]["skip_reason"] == "critic_mode_off"


def test_load_trace_and_get_run_tolerate_historical_legacy_contract_synthesizer_effect(db_engine):
    legacy_effect = {
        "contract": "legacy",
        "prompt_version": "legacy-v1",
        "fallback_used": False,
        "proposed_decision": "watchlist",
        "final_decision": "watchlist",
        "validation_failures": [],
        "memo_hash": "a" * 64,
    }
    save_agent_run(
        AgentRun(
            run_id="legacy-contract-synth",
            ticker="NVDA",
            final_decision="watchlist",
            token_usage={},
            warnings=[],
            observed_agents=["decision_synthesizer"],
            synthesizer_effect=legacy_effect,
        ),
        [
            AgentRunStep(
                run_id="legacy-contract-synth",
                sequence=1,
                agent_name="decision_synthesizer",
                status="completed",
                tool_calls=["calculate_risk"],
                output={"source": "legacy", "text": "Historical legacy synthesis."},
            ),
        ],
        engine=db_engine,
    )

    loaded = load_trace("legacy-contract-synth", engine=db_engine)
    assert loaded is not None
    assert loaded.synthesizer_effect is not None
    assert loaded.synthesizer_effect.contract == "legacy"
    assert loaded.synthesizer_effect.prompt_version == "legacy-v1"

    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        response = TestClient(app).get("/runs/legacy-contract-synth")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["synthesizer_effect"] == legacy_effect
    assert body["steps"][0]["tool_calls"] == ["calculate_risk"]


def test_idempotent_price_bar_upsert(db_engine):
    security = Security(ticker="NVDA", name="NVIDIA Corporation", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    bar = PriceBar(
        security_id=security.id,
        bar_date=date(2026, 1, 1),
        open=Decimal("100.0000"),
        high=Decimal("110.0000"),
        low=Decimal("99.5000"),
        close=Decimal("108.2500"),
        volume=1_000_000,
    )

    upsert_price_bars([bar], engine=db_engine)
    upsert_price_bars([bar], engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(PriceBar).where(PriceBar.security_id == security.id)).all()
        assert len(rows) == 1
        assert rows[0].close == Decimal("108.2500")


def test_idempotent_earnings_event_upsert(db_engine):
    security = Security(ticker="AAPL", name="Apple Inc.", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    event = EarningsEvent(security_id=security.id, report_date=date(2026, 2, 1), confirmed=True)
    upsert_earnings_event(event, engine=db_engine)
    upsert_earnings_event(event, engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(EarningsEvent).where(EarningsEvent.security_id == security.id)).all()
        assert len(rows) == 1
        assert rows[0].confirmed is True


def test_earnings_event_upsert_updates_existing_row(db_engine):
    security = Security(ticker="EUPD", name="Earnings Update", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    upsert_earnings_events(
        [EarningsEvent(security_id=security.id, report_date=date(2026, 2, 1), confirmed=False)],
        engine=db_engine,
    )
    upsert_earnings_events(
        [EarningsEvent(security_id=security.id, report_date=date(2026, 2, 1), confirmed=True)],
        engine=db_engine,
    )

    with Session(db_engine) as session:
        row = session.exec(
            select(EarningsEvent).where(EarningsEvent.security_id == security.id)
        ).one()
        assert row.confirmed is True


def test_idempotent_macro_daily_upsert(db_engine):
    row = MacroDaily(obs_date=date(2026, 3, 1), vix=Decimal("20.123"))
    upsert_macro_daily(row, engine=db_engine)
    upsert_macro_daily(row, engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(MacroDaily).where(MacroDaily.obs_date == date(2026, 3, 1))).all()
        assert len(rows) == 1
        assert rows[0].vix == Decimal("20.123")


def test_macro_daily_upsert_updates_existing_row(db_engine):
    upsert_macro_daily_rows([MacroDaily(obs_date=date(2026, 3, 2), vix=Decimal("21.000"))], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=date(2026, 3, 2), vix=Decimal("19.100"))], engine=db_engine)

    with Session(db_engine) as session:
        row = session.exec(select(MacroDaily).where(MacroDaily.obs_date == date(2026, 3, 2))).one()
        assert row.vix == Decimal("19.100")


def test_save_recommendation_is_append_only(db_engine):
    security = Security(ticker="MSFT", name="Microsoft Corporation", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    recommendation = Recommendation(
        security_id=security.id,
        decision="trade",
        entry_low=Decimal("250.0000"),
        entry_high=Decimal("260.0000"),
        stop_loss=Decimal("245.0000"),
        take_profit_1=Decimal("270.0000"),
        take_profit_2=Decimal("280.0000"),
        risk_reward=Decimal("2.0000"),
        position_size=Decimal("9999.0000"),
        confidence=Decimal("0.850"),
        reasons=["momentum breakout"],
        warnings=["high beta"],
        full_payload={"decision": "trade"},
        engine_version="v1.0.0",
    )

    saved = save_recommendation(recommendation, engine=db_engine)
    assert saved.id is not None
    assert saved.security_id == security.id

    with pytest.raises(ValueError):
        save_recommendation(saved, engine=db_engine)


def test_get_latest_bars_returns_expected_rows(db_engine):
    security = Security(ticker="GOOG", name="Alphabet Inc.", exchange="NASDAQ", sector_tag="ai")

    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    bars = [
        PriceBar(
            security_id=security.id,
            bar_date=date(2026, 1, 1),
            open=Decimal("100.0000"),
            high=Decimal("105.0000"),
            low=Decimal("99.0000"),
            close=Decimal("104.0000"),
            volume=500_000,
        ),
        PriceBar(
            security_id=security.id,
            bar_date=date(2026, 1, 2),
            open=Decimal("104.0000"),
            high=Decimal("108.0000"),
            low=Decimal("103.0000"),
            close=Decimal("107.5000"),
            volume=600_000,
        ),
    ]
    upsert_price_bars(bars, engine=db_engine)

    latest_bars = get_latest_bars("goog", 2, engine=db_engine)
    assert len(latest_bars) == 2
    assert latest_bars[0].bar_date == date(2026, 1, 2)


def test_count_price_bars(db_engine):
    security = Security(ticker="CPBR", name="Count PriceBar", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    bars = [
        PriceBar(
            security_id=security.id, bar_date=date(2026, 1, 1), open=Decimal("10"),
            high=Decimal("11"), low=Decimal("9"), close=Decimal("10"), volume=100,
        ),
        PriceBar(
            security_id=security.id, bar_date=date(2026, 1, 2), open=Decimal("10"),
            high=Decimal("11"), low=Decimal("9"), close=Decimal("10"), volume=100,
        ),
    ]
    upsert_price_bars(bars, engine=db_engine)

    assert count_price_bars("CPBR", engine=db_engine) == 2
    assert count_price_bars("UNKNOWN_XYZ", engine=db_engine) == 0


def test_get_latest_technical_feature_returns_latest(db_engine):
    security = Security(ticker="TECH1", name="Tech One", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)
        session.add_all([
            TechnicalFeature(security_id=security.id, as_of_date=date(2026, 1, 1), rsi_14=Decimal("45.0")),
            TechnicalFeature(security_id=security.id, as_of_date=date(2026, 1, 2), rsi_14=Decimal("58.0")),
        ])
        session.commit()

    result = get_latest_technical_feature("TECH1", engine=db_engine)
    assert result is not None
    assert result.as_of_date == date(2026, 1, 2)
    assert result.rsi_14 == Decimal("58.0")


def test_get_latest_fundamental_returns_latest(db_engine):
    security = Security(ticker="FUND1", name="Fund One", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)
        session.add_all([
            Fundamental(security_id=security.id, as_of_date=date(2025, 12, 31), revenue_growth=Decimal("0.3"), raw_payload={}),
            Fundamental(security_id=security.id, as_of_date=date(2026, 3, 31), revenue_growth=Decimal("0.5"), raw_payload={}),
        ])
        session.commit()

    result = get_latest_fundamental("FUND1", engine=db_engine)
    assert result is not None
    assert result.as_of_date == date(2026, 3, 31)
    assert result.revenue_growth == Decimal("0.5")


def test_get_next_earnings_event_skips_past(db_engine):
    security = Security(ticker="EARN1", name="Earnings One", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)
        session.add_all([
            EarningsEvent(security_id=security.id, report_date=date(2025, 10, 1), confirmed=True),
            EarningsEvent(security_id=security.id, report_date=date(2026, 4, 1), confirmed=False),
        ])
        session.commit()

    today = date(2026, 1, 1)
    result = get_next_earnings_event("EARN1", on_or_after=today, engine=db_engine)
    assert result is not None
    assert result.report_date == date(2026, 4, 1)

    past_only = get_next_earnings_event("EARN1", on_or_after=date(2027, 1, 1), engine=db_engine)
    assert past_only is None


def test_upsert_fundamental_updates_matching_security_and_date(db_engine):
    security = Security(ticker="FUPD", name="Fund Update", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    initial = Fundamental(
        security_id=security.id,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.100000"),
        raw_payload={"version": 1},
    )
    updated = Fundamental(
        security_id=security.id,
        as_of_date=date(2025, 12, 31),
        revenue_growth=Decimal("0.250000"),
        fcf=Decimal("1000.0000"),
        raw_payload={"version": 2},
    )

    upsert_fundamental(initial, engine=db_engine)
    upsert_fundamental(updated, engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(Fundamental).where(Fundamental.security_id == security.id)).all()
        assert len(rows) == 1
        assert rows[0].revenue_growth == Decimal("0.250000")
        assert rows[0].fcf == Decimal("1000.0000")
        assert rows[0].raw_payload == {"version": 2}


def test_fundamental_observation_upsert_and_authoritative_reads(db_engine):
    security = Security(ticker="OBS1", name="Observation One", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    observations = [
        FundamentalObservation(
            security_id=security.id,
            metric_name="revenue",
            value=Decimal("250.000000"),
            unit="USD",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 6, 30),
            fiscal_year=2025,
            fiscal_period="Q2",
            form_type="10-Q",
            filed_at=date(2025, 7, 20),
            accession_number="0002",
            source_concept="Revenues",
            source_url="sec://revenues",
            is_derived=False,
        ),
        FundamentalObservation(
            security_id=security.id,
            metric_name="revenue",
            value=Decimal("260.000000"),
            unit="USD",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 6, 30),
            fiscal_year=2025,
            fiscal_period="Q2",
            form_type="10-Q/A",
            filed_at=date(2025, 8, 1),
            accession_number="0002A",
            source_concept="Revenues",
            source_url="sec://revenues-amended",
            is_derived=False,
        ),
        FundamentalObservation(
            security_id=security.id,
            metric_name="revenue",
            value=Decimal("700.000000"),
            unit="USD",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 12, 31),
            fiscal_year=2025,
            fiscal_period="FY",
            form_type="10-K",
            filed_at=date(2026, 2, 10),
            accession_number="0004",
            source_concept="Revenues",
            source_url="sec://revenues-fy",
            is_derived=False,
        ),
        FundamentalObservation(
            security_id=security.id,
            metric_name="net_margin",
            value=Decimal("0.200000"),
            unit="ratio",
            period_start=date(2025, 1, 1),
            period_end=date(2025, 12, 31),
            fiscal_year=2025,
            fiscal_period="FY",
            form_type="10-K",
            filed_at=date(2026, 2, 10),
            accession_number="0004",
            source_concept="derived:net_margin",
            source_url="sec://revenues-fy",
            is_derived=True,
            derivation="net_margin derived from test rows",
        ),
    ]

    upsert_fundamental_observations(observations, engine=db_engine)
    upsert_fundamental_observations(observations, engine=db_engine)

    assert count_fundamental_observations("OBS1", engine=db_engine) == 4

    all_q2_rows = list_fundamental_observations(
        "obs1",
        metric_name="revenue",
        fiscal_period="Q2",
        engine=db_engine,
    )
    authoritative_q2_rows = list_fundamental_observations(
        "OBS1",
        metric_name="revenue",
        fiscal_period="Q2",
        authoritative_only=True,
        engine=db_engine,
    )
    latest_q2 = get_latest_authoritative_observation(
        "OBS1",
        metric_name="revenue",
        fiscal_period="Q2",
        engine=db_engine,
    )

    assert len(all_q2_rows) == 2
    assert len(authoritative_q2_rows) == 1
    assert latest_q2 is not None
    assert latest_q2.value == Decimal("260.000000")
    assert latest_q2.accession_number == "0002A"


def test_build_fundamental_history_groups_annual_and_quarterly_points(db_engine):
    security = Security(ticker="HIST1", name="History One", exchange="NYSE", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    upsert_fundamental_observations(
        [
            FundamentalObservation(
                security_id=security.id,
                metric_name="revenue",
                value=Decimal("130.000000"),
                unit="USD",
                period_start=date(2025, 1, 1),
                period_end=date(2025, 3, 31),
                fiscal_year=2025,
                fiscal_period="Q1",
                form_type="10-Q",
                filed_at=date(2025, 4, 20),
                accession_number="1001",
                source_concept="Revenues",
                source_url="sec://q1",
                is_derived=False,
            ),
            FundamentalObservation(
                security_id=security.id,
                metric_name="revenue",
                value=Decimal("690.000000"),
                unit="USD",
                period_start=date(2025, 1, 1),
                period_end=date(2025, 12, 31),
                fiscal_year=2025,
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="1004",
                source_concept="Revenues",
                source_url="sec://fy",
                is_derived=False,
            ),
        ],
        engine=db_engine,
    )

    history = build_fundamental_history("hist1", engine=db_engine)

    assert history.ticker == "HIST1"
    assert len(history.series) == 1
    assert history.series[0].metric_name == "revenue"
    assert [point.fiscal_period for point in history.series[0].annual] == ["FY"]
    assert [point.fiscal_period for point in history.series[0].quarterly] == ["Q1"]
    assert history.series[0].annual[0].value == Decimal("690.000000")


def test_list_active_securities_filters_inactive_rows(db_engine):
    with Session(db_engine) as session:
        session.add(Security(ticker="ACT1", name="Active One", exchange="NASDAQ", sector_tag="ai", is_active=True))
        session.add(Security(ticker="INACT1", name="Inactive One", exchange="NYSE", sector_tag="ai", is_active=False))
        session.commit()

    active = list_active_securities(engine=db_engine)
    active_tickers = [security.ticker for security in active]
    assert "ACT1" in active_tickers
    assert "INACT1" not in active_tickers


def test_get_latest_macro_daily_returns_latest_vix(db_engine):
    rows = [
        MacroDaily(obs_date=date(2026, 1, 1), vix=Decimal("18.0")),
        MacroDaily(obs_date=date(2026, 1, 2), vix=Decimal("22.5")),
        MacroDaily(obs_date=date(2026, 1, 3), vix=Decimal("19.0")),
    ]
    upsert_macro_daily_rows(rows, engine=db_engine)

    latest = get_latest_macro_daily(engine=db_engine)
    assert latest is not None
    assert latest.obs_date == date(2026, 1, 3)
    assert latest.vix == Decimal("19.0")


def test_upsert_technical_feature_idempotent(db_engine):
    security = Security(ticker="TECH2", name="Tech Two", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    feature = TechnicalFeature(
        security_id=security.id,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("55.0000"),
        sma_50=Decimal("100.5000"),
        sma_200=Decimal("95.2500"),
        volume_trend=Decimal("1.0500"),
    )

    upsert_technical_feature(feature, engine=db_engine)
    upsert_technical_feature(feature, engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(TechnicalFeature).where(TechnicalFeature.security_id == security.id)).all()
        assert len(rows) == 1
        assert rows[0].rsi_14 == Decimal("55.0000")


def test_upsert_technical_feature_updates_existing(db_engine):
    security = Security(ticker="TECH3", name="Tech Three", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    initial = TechnicalFeature(
        security_id=security.id,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("45.0000"),
        sma_50=None,
        sma_200=None,
        volume_trend=None,
    )
    upsert_technical_feature(initial, engine=db_engine)

    updated = TechnicalFeature(
        security_id=security.id,
        as_of_date=date(2026, 1, 1),
        rsi_14=Decimal("55.0000"),
        sma_50=Decimal("100.0000"),
        sma_200=Decimal("95.0000"),
        volume_trend=Decimal("1.2000"),
    )
    upsert_technical_feature(updated, engine=db_engine)

    with Session(db_engine) as session:
        rows = session.exec(select(TechnicalFeature).where(TechnicalFeature.security_id == security.id)).all()
        assert len(rows) == 1
        assert rows[0].rsi_14 == Decimal("55.0000")
        assert rows[0].sma_50 == Decimal("100.0000")
        assert rows[0].volume_trend == Decimal("1.2000")


def test_macro_daily_upsert_coalesces_vix_and_eur_usd(db_engine):
    obs_date_1 = date(2026, 3, 10)
    upsert_macro_daily_rows([MacroDaily(obs_date=obs_date_1, vix=Decimal("20.500"))], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=obs_date_1, eur_usd=Decimal("1.102345"))], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=obs_date_1, vix=Decimal("21.250"))], engine=db_engine)

    obs_date_2 = date(2026, 3, 11)
    upsert_macro_daily_rows([MacroDaily(obs_date=obs_date_2, eur_usd=Decimal("1.095000"))], engine=db_engine)
    upsert_macro_daily_rows([MacroDaily(obs_date=obs_date_2, vix=Decimal("18.750"))], engine=db_engine)

    with Session(db_engine) as session:
        row_1 = session.exec(select(MacroDaily).where(MacroDaily.obs_date == obs_date_1)).one()
        row_2 = session.exec(select(MacroDaily).where(MacroDaily.obs_date == obs_date_2)).one()
        assert row_1.vix == Decimal("21.250")
        assert row_1.eur_usd == Decimal("1.102345")
        assert row_2.vix == Decimal("18.750")
        assert row_2.eur_usd == Decimal("1.095000")


def test_get_latest_eur_usd_respects_as_of_date_and_nulls(db_engine):
    assert get_latest_eur_usd(engine=db_engine) is None

    upsert_macro_daily_rows(
        [MacroDaily(obs_date=date(2026, 3, 1), vix=Decimal("20.000"))],
        engine=db_engine,
    )
    assert get_latest_eur_usd(engine=db_engine) is None

    upsert_macro_daily_rows(
        [
            MacroDaily(obs_date=date(2026, 3, 2), eur_usd=Decimal("1.080000")),
            MacroDaily(obs_date=date(2026, 3, 4), eur_usd=Decimal("1.105000")),
            MacroDaily(obs_date=date(2026, 3, 5), vix=Decimal("19.000"), eur_usd=None),
        ],
        engine=db_engine,
    )

    assert get_latest_eur_usd(engine=db_engine) == Decimal("1.105000")
    assert get_latest_eur_usd(engine=db_engine, as_of_date=date(2026, 3, 3)) == Decimal("1.080000")
    assert get_latest_eur_usd(engine=db_engine, as_of_date=date(2026, 3, 1)) is None


def test_get_latest_macro_daily_skips_newer_fx_only_rows(db_engine):
    upsert_macro_daily_rows(
        [
            MacroDaily(obs_date=date(2026, 3, 1), vix=Decimal("18.500")),
            MacroDaily(obs_date=date(2026, 3, 2), eur_usd=Decimal("1.095000")),
        ],
        engine=db_engine,
    )

    latest = get_latest_macro_daily(engine=db_engine)
    assert latest is not None
    assert latest.obs_date == date(2026, 3, 1)
    assert latest.vix == Decimal("18.500")


def test_recommendation_persists_large_position_size_without_overflow(db_engine):
    security = Security(ticker="BIGPOS", name="Big Position Corp", exchange="NASDAQ", sector_tag="ai")
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)

    recommendation = Recommendation(
        security_id=security.id,
        decision="trade",
        entry_low=Decimal("100.0000"),
        entry_high=Decimal("102.0000"),
        stop_loss=Decimal("95.0000"),
        take_profit_1=Decimal("115.0000"),
        risk_reward=Decimal("2.5000"),
        position_size=Decimal("2500000.0000"),
        confidence=Decimal("0.800"),
        reasons=["trend"],
        warnings=[],
        full_payload={"decision": "trade"},
        engine_version="v1.0.0",
    )

    saved = save_recommendation(recommendation, engine=db_engine)
    with Session(db_engine) as session:
        loaded = session.get(Recommendation, saved.id)
        assert loaded is not None
        assert loaded.position_size == Decimal("2500000.0000")


def test_normalize_database_url_and_create_engine_support_legacy_postgres_scheme(monkeypatch):
    from app.db import session as db_session

    normalized = db_session.normalize_database_url("postgres://user:pass@db.example:5432/forseti")
    assert normalized.drivername == "postgresql+psycopg2"

    captured: dict[str, object] = {}

    def _fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(db_session, "create_engine", _fake_create_engine)
    db_session._create_engine("postgres://user:pass@db.example:5432/forseti")

    assert captured["url"].drivername == "postgresql+psycopg2"
    assert captured["kwargs"]["connect_args"] == {"options": "-c timezone=utc"}
    assert "pool_size" in captured["kwargs"]
