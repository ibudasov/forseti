"""Unit tests for typed view rendering helpers and off-mode blackboard agents."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
import json
from types import SimpleNamespace

from agents.orchestration.adk_events import event_author, event_text, event_token_usage
from agents.orchestration.blackboard import (
    BlackboardCriticAgent,
    BlackboardFundamentalAgent,
    BlackboardRuntime,
    BlackboardTechnicalAgent,
)
from agents.orchestration.constants import (
    CRITIC_REVISION_COUNT_KEY,
    CRITIQUE_OUTPUT_KEY,
    FUNDAMENTAL_ASSESSMENT_KEY,
    FUNDAMENTAL_REQUEST_KEY,
    FUNDAMENTAL_VIEW_OUTPUT_KEY,
    TECHNICAL_ASSESSMENT_KEY,
    TECHNICAL_REQUEST_KEY,
    TECHNICAL_VIEW_OUTPUT_KEY,
)
from agents.orchestration.typed_view_agent import (
    NEUTRAL_FUNDAMENTAL_VIEW,
    NEUTRAL_TECHNICAL_VIEW,
    render_fundamental_view,
    render_technical_view,
)
from app.domain.fundamentals import DeterministicFundamentalAnalysis
from app.domain.technicals import DeterministicTechnicalAnalysis
from app.schemas.analyze import AnalyzeResponse
from app.schemas.fundamentals import (
    CitedFinding,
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
    TechnicalFinding,
)


def _finding(finding_id: str = "f1") -> TechnicalFinding:
    return TechnicalFinding(
        finding_id=finding_id,
        category="trend",
        direction="positive",
        materiality="high",
        claim="Price above the 50-day moving average.",
        metric_ids=["trend_50dma:2026-09-08"],
    )


def _assessment(
    *, status: str = "completed", findings: list[TechnicalFinding] | None = None
) -> TechnicalAssessmentResult:
    response = TechnicalAssessmentResponse(
        run_id="run-1",
        context_hash="ctx-1",
        status=status,
        overall_signal="positive",
        trend_state="uptrend",
        momentum_state="strengthening",
        proposed_score_adjustment=0,
        findings=findings or [],
        contradictions=[],
        risk_flags=[],
        missing_information=[],
        summary="Technical summary.",
    )
    return TechnicalAssessmentResult(
        response=response,
        validation=TechnicalAssessmentValidation(accepted=True, reason_codes=[]),
        raw_output="{}",
        latency_ms=4.0,
        token_usage={"total_token_count": 5},
        model_name="fake-technical",
        prompt_version="technical-analyst.v1",
    )


def _fundamental_assessment() -> FundamentalAssessmentResult:
    response = FundamentalAssessmentResponse(
        run_id="run-1",
        context_hash="ctx-1",
        status="completed",
        overall_signal="positive",
        proposed_score_adjustment=0,
        findings=[
            CitedFinding(
                finding_id="fundamental-1",
                category="growth_quality",
                direction="positive",
                materiality="high",
                claim="Revenue growth is supported by cited evidence.",
                metric_ids=["revenue_growth:2026-06-30"],
                chunk_ids=[10],
            )
        ],
        contradictions=[],
        material_red_flags=[],
        evidence_coverage=0.75,
        missing_information=["cash-flow outlook"],
        summary="Fundamental summary.",
    )
    return FundamentalAssessmentResult(
        response=response,
        validation=FundamentalAssessmentValidation(accepted=True, reason_codes=[]),
        model_name="fake-fundamental",
        prompt_version="fundamental-analyst.v2",
    )


def _run_agent(agent):
    """Run a blackboard BaseAgent through real ADK session/runner machinery."""
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai.types import Content, Part

    session_service = InMemorySessionService()
    session = asyncio.run(session_service.create_session(app_name="forseti-test", user_id="NVDA"))
    runner = Runner(app_name="forseti-test", agent=agent, session_service=session_service)
    events = list(
        runner.run(
            user_id="NVDA",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="Analyze ticker NVDA")]),
        )
    )
    final_session = asyncio.run(
        session_service.get_session(app_name="forseti-test", user_id="NVDA", session_id=session.id)
    )
    return events, final_session


def _baseline_response() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.6,
        reasons=["Checklist baseline"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="run-1",
    )


def test_render_technical_view_merges_findings_contradictions_and_risk_flags():
    finding = _finding("f1")
    contradiction = _finding("f2")
    risk_flag = _finding("f3")
    response = TechnicalAssessmentResponse(
        run_id="run-1",
        context_hash="ctx-1",
        status="completed",
        overall_signal="positive",
        trend_state="uptrend",
        momentum_state="strengthening",
        proposed_score_adjustment=0,
        findings=[finding],
        contradictions=[contradiction],
        risk_flags=[risk_flag],
        missing_information=[],
        summary="Technical summary.",
    )
    assessment = TechnicalAssessmentResult(
        response=response,
        validation=TechnicalAssessmentValidation(accepted=True, reason_codes=[]),
        raw_output="{}",
        latency_ms=1.0,
        token_usage={},
        model_name="fake-technical",
        prompt_version="technical-analyst.v1",
    )

    rendered = render_technical_view(assessment)

    assert rendered["status"] == "completed"
    assert rendered["overall_signal"] == "positive"
    assert [item["finding_id"] for item in rendered["findings"]] == ["f1", "f2", "f3"]
    assert rendered["summary"] == "Technical summary."


def test_render_technical_view_returns_neutral_json_when_assessment_is_absent():
    assert render_technical_view(None) == NEUTRAL_TECHNICAL_VIEW


def test_render_technical_view_returns_neutral_status_when_assessment_failed():
    rendered = render_technical_view(_assessment(status="failed"))
    assert rendered["status"] == "failed"
    assert rendered["findings"] == []


def test_render_fundamental_view_handles_absent_failed_and_completed():
    assert render_fundamental_view(None) == NEUTRAL_FUNDAMENTAL_VIEW

    failed = _fundamental_assessment()
    failed_resp = failed.response.model_copy(update={"status": "failed"})
    assert render_fundamental_view(failed.model_copy(update={"response": failed_resp})) == {
        **NEUTRAL_FUNDAMENTAL_VIEW,
        "status": "failed",
    }

    completed = render_fundamental_view(_fundamental_assessment())
    assert completed["status"] == "completed"
    assert completed["findings"][0]["metric_ids"] == ["revenue_growth:2026-06-30"]
    assert completed["findings"][0]["chunk_ids"] == [10]


def test_blackboard_technical_agent_emits_zero_tokens_and_writes_state():
    as_of = date(2026, 9, 8)
    snapshot = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)
    tech_req = TechnicalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        sector="ai",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=as_of,
            score=0,
            maximum_score=5,
            rule_results=[],
            metrics=[],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=120,
            required_facts_missing=[],
            latest_bar_date=as_of,
            bars_stale=False,
            series_truncated=False,
        ),
    )
    assessment = _assessment(findings=[_finding()])
    runtime = BlackboardRuntime(
        technical_mode="enforced",
        analyze_request_fn=lambda req, engine=None: _baseline_response(),
        build_technical_request_fn=lambda *a, **k: tech_req,
        technical_analyst_factory=lambda: SimpleNamespace(assess=lambda req: assessment),
    )
    agent = BlackboardTechnicalAgent(name="technical_analyst", runtime=runtime)

    events, session = _run_agent(agent)

    expected = render_technical_view(assessment)
    assert len(events) == 1
    assert event_author(events[0]) == "technical_analyst"
    assert event_token_usage(events[0]) == {}
    assert session.state[TECHNICAL_VIEW_OUTPUT_KEY] == expected
    assert TECHNICAL_REQUEST_KEY in session.state
    assert TECHNICAL_ASSESSMENT_KEY in session.state
    assert json.loads(event_text(events[0])) == expected


def test_blackboard_technical_agent_off_mode_writes_neutral_view_with_zero_tokens():
    runtime = BlackboardRuntime(
        technical_mode="off",
        analyze_request_fn=lambda req, engine=None: _baseline_response(),
        build_technical_request_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run")),
    )
    agent = BlackboardTechnicalAgent(name="technical_analyst", runtime=runtime)

    events, session = _run_agent(agent)

    assert len(events) == 1
    assert event_author(events[0]) == "technical_analyst"
    assert event_token_usage(events[0]) == {}
    assert session.state[TECHNICAL_VIEW_OUTPUT_KEY] == NEUTRAL_TECHNICAL_VIEW
    assert TECHNICAL_REQUEST_KEY not in session.state


def test_blackboard_fundamental_agent_enforced_and_off_modes():
    as_of = date(2026, 9, 8)
    snapshot = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)
    fund_req = FundamentalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 6, 30),
            score=0,
            maximum_score=6,
            rule_results=[],
            warnings=[],
            metrics=[],
        ),
        metric_series=[],
        evidence_chunks=[],
        coverage=FundamentalContextCoverage(
            required_metrics_present=[],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=[],
            source_types_missing=[],
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=0,
            selected_character_count=0,
            question_coverage=[],
        ),
    )
    assessment = _fundamental_assessment()
    enforced_runtime = BlackboardRuntime(
        fundamental_mode="enforced",
        embedding_client_provider=lambda: None,
        analyze_request_fn=lambda req, engine=None: _baseline_response(),
        build_fundamental_request_fn=lambda *a, **k: fund_req,
        fundamental_analyst_factory=lambda: SimpleNamespace(assess=lambda req: assessment),
    )
    events, session = _run_agent(BlackboardFundamentalAgent(name="fundamental_analyst", runtime=enforced_runtime))

    expected = render_fundamental_view(assessment)
    assert len(events) == 1
    assert event_author(events[0]) == "fundamental_analyst"
    assert event_token_usage(events[0]) == {}
    assert session.state[FUNDAMENTAL_VIEW_OUTPUT_KEY] == expected
    assert FUNDAMENTAL_REQUEST_KEY in session.state
    assert FUNDAMENTAL_ASSESSMENT_KEY in session.state

    off_runtime = BlackboardRuntime(
        fundamental_mode="off",
        analyze_request_fn=lambda req, engine=None: _baseline_response(),
        build_fundamental_request_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not run")),
    )
    off_events, off_session = _run_agent(BlackboardFundamentalAgent(name="fundamental_analyst", runtime=off_runtime))
    assert len(off_events) == 1
    assert event_token_usage(off_events[0]) == {}
    assert off_session.state[FUNDAMENTAL_VIEW_OUTPUT_KEY] == NEUTRAL_FUNDAMENTAL_VIEW
    assert FUNDAMENTAL_REQUEST_KEY not in off_session.state


def test_blackboard_critic_agent_off_mode_emits_zero_token_skip_payload():
    runtime = BlackboardRuntime(
        critic_mode="off",
        review_critique_fn=lambda _req: (_ for _ in ()).throw(AssertionError("should not run")),
    )
    events, session = _run_agent(BlackboardCriticAgent(name="critic_guardrail", runtime=runtime))

    assert len(events) == 1
    assert event_author(events[0]) == "critic_guardrail"
    assert event_token_usage(events[0]) == {}
    assert session.state[CRITIQUE_OUTPUT_KEY] == {"status": "skipped", "reason": "critic_mode_off"}
    assert session.state[CRITIC_REVISION_COUNT_KEY] == 0
