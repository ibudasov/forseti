"""Offline trajectory tests for the public agent workflow entry point."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
import socket
from types import SimpleNamespace

import pytest

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.blackboard import apply_downgrade_only_transition, validate_risk_output
from agents.orchestration.workflow import AgenticAnalysisWorkflow, GoogleWorkflowError
from app.domain.fundamentals import DeterministicFundamentalAnalysis
from app.domain.technicals import DeterministicTechnicalAnalysis
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import (
    CritiqueResponse,
    CritiqueResult,
    CritiqueValidation,
    DraftRecommendation,
)
from app.schemas.fundamentals import (
    CitedFinding,
    EvidenceChunkInput,
    EvidenceQuestionCoverage,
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
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput
from app.settings import Settings
from tests.agents.support.scripted_runner import (
    Turn,
    empty_runner,
    exploding_runner,
    scripted_runner,
)
from tests.agents.support.trace_assertions import (
    assert_never_upgraded,
    assert_retries,
    assert_skipped_reason,
    assert_step_order,
)

AS_OF = date(2026, 9, 27)
SNAPSHOT_AT = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)


def _poison_network(monkeypatch) -> None:
    def _reject(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _deterministic_response() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.4,
        reasons=["deterministic"],
        warnings=[],
        engine_version="test",
        trace_id="linear",
        entry_range=(100.0, 101.0),
        stop_loss=95.0,
        take_profit=(110.0, 115.0),
        risk_reward=2.0,
        position_size_eur=500.0,
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_watchlist",
            detail="score 6/11",
            checklist_score=6,
            debug_reason="checklist/checklist_watchlist: score 6/11",
        ),
    )


def _fundamental_request(run_id: str = "run-1") -> FundamentalAnalysisRequest:
    return FundamentalAnalysisRequest(
        run_id=run_id,
        context_hash="fund-hash-1",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=SNAPSHOT_AT,
        as_of_date=AS_OF,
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
        evidence_chunks=[
            EvidenceChunkInput(
                chunk_id=10,
                retrieval_question_id="growth",
                source_type="filing_business",
                source_url="https://example.com/10",
                source_hash="hash-10",
                chunk_index=0,
                quality_tier="primary",
                text="Demand remains strong.",
            )
        ],
        coverage=FundamentalContextCoverage(
            required_metrics_present=[],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=["filing_business"],
            source_types_missing=[],
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=1,
            selected_character_count=22,
            question_coverage=[
                EvidenceQuestionCoverage(
                    question_id="growth",
                    chunk_ids=[10],
                    source_types=["filing_business"],
                    truncated=False,
                )
            ],
        ),
    )


def _fundamental_assessment(run_id: str = "run-1", *, token_usage: dict[str, int] | None = None):
    return FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id=run_id,
            context_hash="fund-hash-1",
            status="completed",
            overall_signal="positive",
            proposed_score_adjustment=0,
            findings=[
                CitedFinding(
                    finding_id="f1",
                    category="growth_quality",
                    direction="positive",
                    materiality="medium",
                    claim="Demand remains strong.",
                    chunk_ids=[10],
                )
            ],
            evidence_coverage=1.0,
            summary="Positive fundamentals.",
        ),
        validation=FundamentalAssessmentValidation(accepted=True),
        token_usage=token_usage or {},
        model_name="offline-fund",
        prompt_version="v1",
    )


def _technical_request(run_id: str = "run-1") -> TechnicalAnalysisRequest:
    return TechnicalAnalysisRequest(
        run_id=run_id,
        context_hash="tech-hash-1",
        ticker="NVDA",
        sector="ai",
        snapshot_at=SNAPSHOT_AT,
        as_of_date=AS_OF,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=AS_OF,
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
            latest_bar_date=AS_OF,
            bars_stale=False,
            series_truncated=False,
        ),
    )


def _technical_assessment(
    run_id: str = "run-1",
    *,
    overall_signal: str = "positive",
    trend_state: str = "uptrend",
    token_usage: dict[str, int] | None = None,
):
    return TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id=run_id,
            context_hash="tech-hash-1",
            status="completed",
            overall_signal=overall_signal,
            trend_state=trend_state,
            momentum_state="strengthening" if overall_signal == "positive" else "weakening",
            proposed_score_adjustment=0,
            findings=[],
            summary=f"{overall_signal} technicals.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        token_usage=token_usage or {},
        model_name="offline-tech",
        prompt_version="v1",
    )


def _blackboard_workflow(
    monkeypatch,
    *,
    fundamental_mode: str = "off",
    technical_mode: str = "off",
    critic_mode: str = "off",
    fund_tokens: dict[str, int] | None = None,
    tech_tokens: dict[str, int] | None = None,
    synth_tokens: dict[str, int] | None = None,
    critic_tokens: dict[str, int] | None = None,
    tech_signal: str = "positive",
):
    _poison_network(monkeypatch)
    response = _deterministic_response()
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE=fundamental_mode,
        TECHNICAL_AGENT_MODE=technical_mode,
        CRITIC_MODE=critic_mode,
        AGENT_MAX_RETRIES=0,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "analyze_request", lambda request, engine=None: response.model_copy(deep=True))
    monkeypatch.setattr(
        workflow_module,
        "build_fundamental_analysis_request",
        lambda ticker, run_id, **kwargs: _fundamental_request(run_id=run_id),
    )
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: SimpleNamespace(
            assess=lambda req: _fundamental_assessment(run_id=req.run_id, token_usage=fund_tokens)
        ),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_technical_analysis_request",
        lambda ticker, run_id, **kwargs: _technical_request(run_id=run_id),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: SimpleNamespace(
            assess=lambda req: _technical_assessment(
                run_id=req.run_id,
                overall_signal=tech_signal,
                trend_state="downtrend" if tech_signal == "negative" else "uptrend",
                token_usage=tech_tokens,
            )
        ),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: _critique_request(kwargs["draft"]),
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", lambda **kwargs: [])
    monkeypatch.setattr(
        workflow_module.AgenticAnalysisWorkflow,
        "_review_critique",
        lambda self, critique_request: _critique_result(token_usage=critic_tokens),
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    class _ScriptedSynthModel:
        model_name = "offline-synth"

        def generate(self, prompt: str) -> ModelOutput:
            payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
            return ModelOutput(
                text=json.dumps(
                    {
                        "schema_version": "1.0",
                        "run_id": payload["run_id"],
                        "context_hash": payload["context_hash"],
                        "proposed_decision": payload["baseline_decision"],
                        "confidence": payload["baseline_confidence"],
                        "thesis": "Watchlist thesis.",
                        "key_reasons": [],
                        "key_risks": [],
                        "what_would_change": [],
                    }
                ),
                token_usage=dict(synth_tokens or {}),
            )

    return AgenticAnalysisWorkflow(
        load_agent_config(settings),
        decision_synthesizer=DecisionSynthesizer(_ScriptedSynthModel(), max_retries=0),
    )


def _runner_workflow(monkeypatch, runner, *, critic_mode: str = "off"):
    _poison_network(monkeypatch)
    response = _deterministic_response()
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="off",
        TECHNICAL_AGENT_MODE="off",
        CRITIC_MODE=critic_mode,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "analyze_request", lambda request, engine=None: response.model_copy(deep=True))
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: _critique_request(kwargs["draft"]),
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", lambda **kwargs: [])
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)
    return AgenticAnalysisWorkflow(
        load_agent_config(settings),
        runner_factory=runner,
    )


def _run(monkeypatch, turns, *, critic_mode: str = "off"):
    return _runner_workflow(monkeypatch, scripted_runner(turns), critic_mode=critic_mode).analyze("NVDA")


def test_happy_path_records_the_complete_scripted_trajectory(monkeypatch):
    response = _blackboard_workflow(
        monkeypatch,
        fundamental_mode="enforced",
        technical_mode="enforced",
        critic_mode="shadow",
    ).analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    step_names = [step.agent_name for step in response.trace.steps]
    assert "input_resolver" in step_names
    assert "deterministic_pipeline" in step_names
    assert "fundamental_context_builder" in step_names
    assert "fundamental_analyst" in step_names
    assert "technical_context_builder" in step_names
    assert "technical_analyst" in step_names
    assert "decision_synthesizer" in step_names
    assert "critic_guardrail" in step_names
    assert "retriever" in step_names
    assert response.trace.entered_agent_layer is True
    assert response.trace.adk_event_count > 0
    for step in response.trace.steps:
        assert "calculate_risk" not in step.tool_calls
        assert "transfer_to_agent" not in step.tool_calls


def test_critic_is_ordered_after_synthesizer(monkeypatch):
    response = _blackboard_workflow(monkeypatch, critic_mode="shadow").analyze(
        "NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF)
    )
    assert_step_order(response.trace, ["decision_synthesizer", "critic_guardrail"])


def test_critic_not_reached_is_visible(monkeypatch):
    response = _run(monkeypatch, [Turn("specialist_policy_fold"), Turn("decision_synthesizer")])
    assert "critic_guardrail" not in response.trace.observed_agents
    assert_skipped_reason(response.trace, "critic_guardrail", "critic_never_reached")
    assert response.decision == "watchlist"


def test_no_agent_activity_preserves_deterministic_response(monkeypatch):
    response = _runner_workflow(monkeypatch, empty_runner()).analyze("NVDA")
    assert response.trace.entered_agent_layer is False
    assert response.trace.adk_event_count == 0
    assert_skipped_reason(response.trace, "fundamental_analyst", "fundamental_analyst_never_reached")
    assert_skipped_reason(response.trace, "technical_analyst", "technical_analyst_never_reached")
    assert_skipped_reason(response.trace, "decision_synthesizer", "decision_synthesizer_never_reached")
    assert_skipped_reason(response.trace, "critic_guardrail", "critic_never_reached")
    assert response.decision == "watchlist"


def test_attempted_upgrade_is_refused_and_recorded():
    deterministic = _deterministic_response()
    guarded = deterministic.model_copy(deep=True)
    changed = apply_downgrade_only_transition(
        response=guarded,
        proposed_decision="trade",
        proposed_confidence=0.9,
    )
    assert changed is False
    assert_never_upgraded(guarded, deterministic)


def test_fabricated_risk_number_is_refused():
    deterministic = _deterministic_response()
    proposal = DraftRecommendation(
        decision="watchlist",
        confidence=0.4,
        reasons=[],
        warnings=[],
        memo="",
        source="decision_synthesizer",
        stop_loss=1.0,
    )
    with pytest.raises(ValueError, match="agent_output_changed_risk_value: stop_loss"):
        validate_risk_output(proposal, deterministic)


def test_contradictory_specialists_and_critic_are_all_traced(monkeypatch):
    response = _blackboard_workflow(
        monkeypatch,
        fundamental_mode="enforced",
        technical_mode="enforced",
        critic_mode="shadow",
        tech_signal="negative",
    ).analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    step_names = [step.agent_name for step in response.trace.steps]
    assert "fundamental_analyst" in step_names
    assert "technical_analyst" in step_names
    assert "cross_domain_tension" in step_names
    assert "decision_synthesizer" in step_names
    assert "critic_guardrail" in step_names
    assert response.decision == "watchlist"


def test_model_error_degrades_one_step_and_later_turns_continue(monkeypatch):
    response = _run(
        monkeypatch,
        [
            Turn("technical_analyst", error_code="TOOL_ERROR", error_message="first line\nmore"),
            Turn("specialist_policy_fold"),
            Turn("critic_guardrail"),
        ],
        critic_mode="off",
    )
    tech_step = next(step for step in response.trace.steps if step.agent_name == "technical_analyst")
    assert tech_step.status == "degraded"
    assert response.warnings[-1] == "agent_narration_degraded: first line"
    assert_step_order(response.trace, ["technical_analyst", "critic_guardrail"])


def test_runner_failure_is_mapped_to_google_workflow_error(monkeypatch):
    with pytest.raises(GoogleWorkflowError, match="vertex unavailable"):
        _runner_workflow(monkeypatch, exploding_runner(RuntimeError("vertex unavailable"))).analyze("NVDA")


def test_token_usage_is_aggregated_across_turns(monkeypatch):
    response = _blackboard_workflow(
        monkeypatch,
        fundamental_mode="enforced",
        technical_mode="enforced",
        critic_mode="shadow",
        fund_tokens={"prompt_token_count": 2, "total_token_count": 3},
        tech_tokens={"prompt_token_count": 4, "total_token_count": 5},
        critic_tokens={"prompt_token_count": 1, "total_token_count": 2},
    ).analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    assert response.trace.token_usage == {"prompt_token_count": 7, "total_token_count": 10}


def test_retries_remain_zero_until_retry_loop_exists(monkeypatch):
    response = _blackboard_workflow(monkeypatch).analyze(
        "NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF)
    )
    assert_retries(response.trace, "decision_synthesizer", 0)


def test_deterministic_fields_remain_identical_for_multiple_agent_trajectories(monkeypatch):
    expected = _deterministic_response()
    for modes in (
        {"fundamental_mode": "off", "technical_mode": "off", "critic_mode": "off"},
        {"fundamental_mode": "enforced", "technical_mode": "enforced", "critic_mode": "shadow"},
    ):
        response = _blackboard_workflow(monkeypatch, **modes).analyze(
            "NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF)
        )
        assert response.decision == expected.decision
        assert response.entry_range == expected.entry_range
        assert response.stop_loss == expected.stop_loss
        assert response.take_profit == expected.take_profit
        assert response.risk_reward == expected.risk_reward
        assert response.position_size_eur == expected.position_size_eur
        assert response.time_stop_at == expected.time_stop_at


def _critique_result(*, token_usage: dict[str, int] | None = None):
    response = CritiqueResponse.model_construct(
        schema_version="1.0",
        run_id="run-1",
        context_hash="ctx-1",
        agent_name="critic_guardrail",
        status="completed",
        verdict="accept",
        objections=[],
        proposed_decision=None,
        proposed_confidence_penalty=0.0,
        revision_instructions="",
        summary="Critic summary.",
    )
    return CritiqueResult(
        response=response,
        validation=CritiqueValidation(accepted=True, reason_codes=[]),
        raw_output="{}",
        latency_ms=1.0,
        token_usage=token_usage or {},
        model_name="fake-critic",
        prompt_version="critic-guardrail.v1",
    )


def _critique_request(draft):
    from app.schemas.critique import CritiqueRequest

    return CritiqueRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        as_of_date=AS_OF,
        snapshot_at=SNAPSHOT_AT,
        draft=draft,
        analyst_views=[],
        evidence_chunks=[],
        deterministic_warnings=[],
        allowed_actions=[
            "accept",
            "downgrade_confidence",
            "downgrade_decision",
            "force_no_trade",
            "request_revision",
        ],
    )
