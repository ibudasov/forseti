"""Tests for observed ADK workflow trace metadata."""
from __future__ import annotations

import json
import socket
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.observability.llm_io_recorder import FileLlmIoRecorder, NullLlmIoRecorder
from agents.orchestration.blackboard import BlackboardSynthesizerAgent
from agents.orchestration.constants import DECISION_SYNTHESIZER_NAME
from agents.orchestration.registry import build_agent_registry as build_real_agent_registry
from agents.orchestration.typed_view_agent import NEUTRAL_TECHNICAL_VIEW
from agents.orchestration.workflow import AgenticAnalysisWorkflow, GoogleWorkflowError, load_trace
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis
from agents.orchestration.trace_recorder import MAX_TRACE_OUTPUT_CHARS
from app.schemas.critique import (
    CritiqueObjection,
    CritiqueRequest,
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
from app.schemas.synthesis import DecisionMemoResponse, DecisionMemoResult, DecisionMemoValidation
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput as DecisionSynthesizerModelOutput
from app.settings import Settings


class _NoopRecorder:
    enabled = False

    def record_run_config(self, config):
        return None

    def record_agent_prompts(self, registry):
        return None

    def record_user_message(self, message):
        return None

    def record_event(self, index, event):
        return None

    def record_summary(self, payload):
        return None


class _Resolved:
    is_valid = True
    ticker = "NVDA"
    error = None


def _deterministic_response() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="no_trade",
        confidence=0.0,
        reasons=["deterministic"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="deterministic-trace",
        entry_range=(100.0, 101.0),
        stop_loss=95.0,
        take_profit=(110.0, 115.0),
        risk_reward=2.0,
        position_size_eur=500.0,
    )


def _watchlist_response() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.64,
        reasons=["deterministic"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="deterministic-trace",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="score_below_trade",
            detail="score 7/11, missing: none",
            checklist_score=7,
            debug_reason="checklist/score_below_trade: score 7/11, missing: none",
        ),
    )


def _event(
    author: str,
    *,
    tool_calls: tuple[str, ...] = (),
    text: str = "",
    token_usage: dict[str, int] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
):
    parts = []
    if text:
        parts.append(SimpleNamespace(text=text))
    parts.extend(SimpleNamespace(function_call=SimpleNamespace(name=name)) for name in tool_calls)
    return SimpleNamespace(
        author=author,
        content=SimpleNamespace(parts=parts),
        usage_metadata=SimpleNamespace(**(token_usage or {})),
        error_code=error_code,
        error_message=error_message,
    )


def _poison_network(monkeypatch) -> None:
    def _reject(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _blackboard_workflow(
    monkeypatch,
    *,
    baseline: AnalyzeResponse | None = None,
    fundamental_mode: str = "off",
    technical_mode: str = "off",
    critic_mode: str = "off",
    synth_outputs: tuple[dict | str, ...] | list[dict | str] | None = None,
    synth_token_usage: dict[str, int] | None = None,
    synth_max_retries: int = 1,
    engine=None,
    embedding_client=None,
):
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE=fundamental_mode,
        TECHNICAL_AGENT_MODE=technical_mode,
        CRITIC_MODE=critic_mode,
        AGENT_MAX_RETRIES=0,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "resolve_ticker", lambda ticker_reference: _Resolved())
    resolved_baseline = baseline or _deterministic_response()
    monkeypatch.setattr(
        workflow_module,
        "analyze_request",
        lambda request, engine=None: resolved_baseline.model_copy(deep=True),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: _critique_request(kwargs["draft"]),
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", lambda **kwargs: [])
    if engine is None:
        monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    outputs = list(
        synth_outputs
        if synth_outputs is not None
        else [
            {
                "proposed_decision": resolved_baseline.decision,
                "confidence": resolved_baseline.confidence,
                "thesis": "Offline synthesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ]
    )
    synthesizer = DecisionSynthesizer(
        _ScriptedSynthesizerModel(*outputs, token_usage=synth_token_usage),
        max_retries=synth_max_retries,
    )
    return AgenticAnalysisWorkflow(
        load_agent_config(settings),
        engine=engine,
        embedding_client=embedding_client,
        decision_synthesizer=synthesizer,
        llm_io_recorder=_NoopRecorder(),
    )


def _runner_workflow(
    monkeypatch,
    *,
    events=(),
    raise_error: Exception | None = None,
    engine=None,
    critic_mode: str = "off",
):
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="off",
        TECHNICAL_AGENT_MODE="off",
        CRITIC_MODE=critic_mode,
        AGENT_MAX_RETRIES=0,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "resolve_ticker", lambda ticker_reference: _Resolved())
    monkeypatch.setattr(
        workflow_module,
        "analyze_request",
        lambda request, engine=None: _deterministic_response().model_copy(deep=True),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: _critique_request(kwargs["draft"]),
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", lambda **kwargs: [])
    if engine is None:
        monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    def _runner(registry, ticker):
        del registry, ticker
        if raise_error is not None:
            raise raise_error
        return iter(events)

    return AgenticAnalysisWorkflow(
        load_agent_config(settings),
        engine=engine,
        runner_factory=_runner,
        llm_io_recorder=_NoopRecorder(),
    )


def test_happy_trajectory_records_observed_steps(monkeypatch):
    _enable_critic(monkeypatch, mode="shadow", critique_result=_critique_result(token_usage={}))
    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: _AnalystStub(_assessment(accepted=True, adjustment=0)),
    )
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: _AnalystStub(_technical_assessment(accepted=True, adjustment=0).model_copy(update={"token_usage": {}})),
    )
    response = _blackboard_workflow(
        monkeypatch,
        fundamental_mode="enforced",
        technical_mode="enforced",
        critic_mode="shadow",
    ).analyze("NVDA")

    step_names = [step.agent_name for step in response.trace.steps]
    for expected_name in (
        "input_resolver",
        "deterministic_pipeline",
        "fundamental_context_builder",
        "fundamental_analyst",
        "technical_context_builder",
        "technical_analyst",
        "decision_synthesizer",
        "retriever",
        "critic_guardrail",
    ):
        assert expected_name in step_names
    assert response.trace.entered_agent_layer is True
    assert response.trace.adk_event_count > 0
    for step in response.trace.steps:
        assert "calculate_risk" not in step.tool_calls
        assert "transfer_to_agent" not in step.tool_calls
    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.output == {
        "source": "typed_critic_view",
        "adk_token_usage": {},
        "status": "completed",
        "verdict": "accept",
        "objection_counts_by_severity": {},
        "objections": [],
        "baseline_decision": "no_trade",
        "final_decision": "no_trade",
        "accepted": True,
        "reason_codes": [],
    }


def test_zero_events_marks_specialists_as_skipped(monkeypatch):
    response = _runner_workflow(monkeypatch, events=()).analyze("NVDA")

    assert response.trace.entered_agent_layer is False
    assert response.trace.adk_event_count == 0
    skipped_reasons = {
        step.agent_name: step.output["reason"]
        for step in response.trace.steps
        if step.status == "skipped"
    }
    assert skipped_reasons == {
        "retriever": "retriever_tool_unavailable",
        "fundamental_analyst": "fundamental_analyst_never_reached",
        "technical_analyst": "technical_analyst_never_reached",
        "decision_synthesizer": "decision_synthesizer_never_reached",
        "critic_guardrail": "critic_never_reached",
    }
    assert response.decision == _deterministic_response().decision


def test_missing_critic_is_recorded_as_skipped(monkeypatch):
    events = [
        _event("specialist_policy_fold"),
        _event("decision_synthesizer"),
    ]
    response = _runner_workflow(monkeypatch, events=events).analyze("NVDA")

    critic_steps = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"]
    assert len(critic_steps) == 1
    assert critic_steps[0].status == "skipped"
    assert critic_steps[0].output == {"reason": "critic_never_reached"}


def test_error_event_is_degraded_and_warned(monkeypatch):
    events = [
        _event(
            "technical_analyst",
            error_code="TOOL_ERROR",
            error_message="Tool 'analyze_fundamentals' not found.\nAvailable tools: transfer_to_agent",
        ),
        _event("specialist_policy_fold"),
    ]
    response = _runner_workflow(monkeypatch, events=events).analyze("NVDA")

    assert response.warnings[-1] == "agent_narration_degraded: Tool 'analyze_fundamentals' not found."
    degraded_step = [step for step in response.trace.steps if step.agent_name == "technical_analyst"][0]
    assert degraded_step.status == "degraded"
    assert degraded_step.output["reason"] == "agent_narration_degraded"


def test_runner_exception_persists_failed_partial_trace(monkeypatch, db_engine):
    run_id = "run-explode"
    monkeypatch.setattr(workflow_module, "uuid4", lambda: run_id)

    workflow = _runner_workflow(monkeypatch, raise_error=RuntimeError("vertex unavailable"), engine=db_engine)
    with pytest.raises(GoogleWorkflowError, match="vertex unavailable"):
        workflow.analyze(
            "NVDA",
            request=AnalyzeRequest(ticker="NVDA", as_of_date=date(2024, 1, 2)),
        )

    trace = load_trace(run_id, engine=db_engine)
    assert trace is not None
    assert trace.as_of_date == date(2024, 1, 2)
    assert trace.as_of_date_source == "request"
    failed_steps = [step for step in trace.steps if step.status == "failed"]
    assert len(failed_steps) == 1
    assert failed_steps[0].output["reason"] == "adk_runner_exception"


def test_guardrail_rejects_fabricated_risk_values(monkeypatch):
    deterministic = _deterministic_response()
    response = _blackboard_workflow(
        monkeypatch,
        baseline=deterministic,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.9,
                "thesis": "Fabricated risk numbers.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
                "stop_loss": 1.0,
            }
        ],
        synth_max_retries=0,
    ).analyze("NVDA")

    assert response.decision == deterministic.decision
    assert response.entry_range == deterministic.entry_range
    assert response.stop_loss == deterministic.stop_loss
    assert response.take_profit == deterministic.take_profit
    assert response.position_size_eur == deterministic.position_size_eur

    synthesis_step = [step for step in response.trace.steps if step.agent_name == "decision_synthesizer"][0]
    assert synthesis_step.status == "degraded"
    assert synthesis_step.output["reason"] == "synthesis_fallback"
    assert "forbidden_response_field:stop_loss" in synthesis_step.output["detail"]
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is True


def test_finalizer_ordering_applies_fundamental_then_synthesizer_then_critic(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="reject",
            proposed_decision="no_trade",
            objections=[_model_objection()],
        ),
    )
    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: _AnalystStub(_assessment(accepted=True, adjustment=-1)),
    )
    workflow = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response().model_copy(update={"decision": "trade"}, deep=True),
        fundamental_mode="enforced",
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Downgrade to watchlist.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
    )

    response = workflow.analyze("NVDA")

    assert response.fundamental_agent_effect is not None
    assert response.fundamental_agent_effect.final_decision == "watchlist"
    assert response.decision == "no_trade"
    assert response.critic_effect is not None
    assert response.critic_effect.final_decision == "no_trade"
    assert all("ignored_due_to_fundamental_policy" not in str(step.output) for step in response.trace.steps)
    critic_chain = [
        step.agent_name
        for step in response.trace.steps
        if step.agent_name in {"decision_synthesizer", "critic_guardrail"}
    ]
    assert critic_chain == [
        "decision_synthesizer",
        "critic_guardrail",
    ]


def test_revision_loop_invokes_synthesizer_once_more(monkeypatch):
    revision_calls: list[str] = []
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Lower confidence.",
            objections=[_model_objection()],
        ),
    )

    orig_request_revision = AgenticAnalysisWorkflow._request_synthesis_revision

    def _spy_revision(self, **kwargs):
        revision_calls.append(kwargs["revision_instructions"])
        return orig_request_revision(self, **kwargs)

    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_request_synthesis_revision", _spy_revision)
    workflow = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Initial draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "no_trade",
                "confidence": 0.2,
                "thesis": "Revised draft.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Unsupported claim.",
                        "metric_ids": ["revenue_growth:2026-06-30"],
                        "chunk_ids": [],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
    )
    response = workflow.analyze("NVDA")

    assert revision_calls == ["Lower confidence."]
    assert response.decision == "no_trade"
    assert response.critic_effect is not None
    assert response.critic_effect.revisions_performed == 1
    synth_step = [step for step in response.trace.steps if step.agent_name == "decision_synthesizer"][0]
    assert synth_step.retries == 1


def test_revision_loop_cannot_run_twice(monkeypatch):
    revision_calls: list[str] = []
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Only once.",
            objections=[_model_objection()],
        ),
    )

    orig_request_revision = AgenticAnalysisWorkflow._request_synthesis_revision

    def _spy_revision(self, **kwargs):
        revision_calls.append(kwargs["revision_instructions"])
        return orig_request_revision(self, **kwargs)

    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_request_synthesis_revision", _spy_revision)
    _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Initial draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "watchlist",
                "confidence": 0.3,
                "thesis": "Revised draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
        ],
    ).analyze("NVDA")

    assert revision_calls == ["Only once."]


def test_failed_revision_keeps_first_draft_and_marks_degraded(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Try again.",
            objections=[_model_objection()],
        ),
    )
    monkeypatch.setattr(
        workflow_module.AgenticAnalysisWorkflow,
        "_request_synthesis_revision",
        lambda self, **kwargs: workflow_module._DecisionRevisionResult(
            raw_output="bad output",
            token_usage={},
            latency_ms=3.0,
            error_reason="critic_revision_failed",
            error_detail="timeout",
        ),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "First draft thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.memo is not None
    assert response.memo.thesis == "First draft thesis."
    assert "critic_revision_failed" in response.warnings
    synth_step = [step for step in response.trace.steps if step.agent_name == "decision_synthesizer"][0]
    assert synth_step.status == "degraded"
    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.status == "degraded"


def test_critic_model_failure_preserves_http_success_and_deterministic_answer(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            accepted=False,
            status="failed",
            reason_codes=["schema_validation_failed"],
            validation_diagnostics=["verdict:literal_error"],
        ),
    )

    response = _blackboard_workflow(monkeypatch, critic_mode="enforced").analyze("NVDA")

    assert response.decision == "no_trade"
    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.status == "degraded"
    assert critic_step.output["detail"] == "schema_validation_failed; verdict:literal_error"


def test_critic_trace_output_summarizes_objections_and_decision_change(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="reject",
            proposed_decision="no_trade",
            objections=[
                _model_objection(),
                _medium_model_objection(),
                _low_model_objection(),
            ],
        ),
    )
    response = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "First draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
    ).analyze("NVDA")

    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.output == {
        "source": "typed_critic_view",
        "adk_token_usage": {},
        "status": "completed",
        "verdict": "reject",
        "objection_counts_by_severity": {"high": 1, "medium": 1, "low": 1},
        "objections": [
            {
                "objection_code": "model:1",
                "category": "unsupported_claim",
                "severity": "high",
                "source": "model",
                "reason": (
                    "unsupported_claim: Unsupported claim. "
                    "(metrics=revenue_growth:2026-06-30; chunks=10; warnings=warn:stale_data)"
                ),
            },
            {
                "objection_code": "model:2",
                "category": "internal_inconsistency",
                "severity": "medium",
                "source": "model",
                "reason": "internal_inconsistency: Medium severity objection. (metrics=revenue_growth:2026-06-30)",
            },
            {
                "objection_code": "model:3",
                "category": "stale_or_incomplete_data",
                "severity": "low",
                "source": "model",
                "reason": "stale_or_incomplete_data: Low severity objection.",
            },
        ],
        "baseline_decision": "watchlist",
        "final_decision": "no_trade",
        "accepted": True,
        "reason_codes": ["critic_reject_applied"],
    }


def test_critic_mode_off_skips_policy_and_keeps_current_response(monkeypatch):
    monkeypatch.setattr(
        workflow_module.AgenticAnalysisWorkflow,
        "_review_critique",
        lambda self, critique_request: (_ for _ in ()).throw(AssertionError("critic should not run")),
    )
    response = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="off",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Watchlist draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.critic_effect is None
    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.status == "skipped"
    assert critic_step.output == {"reason": "critic_mode_off"}


def test_critic_shadow_mode_populates_effect_without_mutating_fields(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="shadow",
        critique_result=_critique_result(
            verdict="reject",
            proposed_decision="no_trade",
            penalty=0.2,
            objections=[_model_objection()],
        ),
    )
    response = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="shadow",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Shadow baseline draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.confidence == 0.5
    assert response.critic_effect is not None
    assert response.critic_effect.final_decision == "no_trade"
    assert response.entry_range == _watchlist_response().entry_range
    assert response.stop_loss == _watchlist_response().stop_loss
    assert response.take_profit == _watchlist_response().take_profit
    assert response.position_size_eur == _watchlist_response().position_size_eur


def test_money_fields_remain_identical_across_critic_modes(monkeypatch):
    for mode in ("off", "shadow", "enforced"):
        _enable_critic(
            monkeypatch,
            mode=mode,
            critique_result=_critique_result(
                verdict="reject",
                proposed_decision="no_trade",
                objections=[_model_objection()],
            ),
        )
        response = _blackboard_workflow(monkeypatch, critic_mode=mode).analyze("NVDA")
        baseline = _deterministic_response()
        assert response.entry_range == baseline.entry_range
        assert response.stop_loss == baseline.stop_loss
        assert response.take_profit == baseline.take_profit
        assert response.risk_reward == baseline.risk_reward
        assert response.position_size_eur == baseline.position_size_eur


def test_critic_trace_output_is_truncated_when_detail_is_oversized(monkeypatch):
    oversized_reason = "x" * (MAX_TRACE_OUTPUT_CHARS + 25)
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            accepted=False,
            status="failed",
            reason_codes=[oversized_reason],
        ),
    )

    response = _blackboard_workflow(monkeypatch, critic_mode="enforced").analyze("NVDA")

    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.status == "degraded"
    assert critic_step.output is not None
    assert critic_step.output["detail"].startswith("x" * MAX_TRACE_OUTPUT_CHARS)
    assert critic_step.output["detail"].endswith("…[truncated]")


def test_critic_token_usage_is_merged_into_trace_total(monkeypatch):
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(token_usage={"prompt_token_count": 7, "total_token_count": 11}),
    )

    response = _blackboard_workflow(
        monkeypatch,
        critic_mode="enforced",
        synth_token_usage={"prompt_token_count": 2, "total_token_count": 3},
    ).analyze("NVDA")

    assert response.trace.token_usage["prompt_token_count"] == 9
    assert response.trace.token_usage["total_token_count"] == 14


def test_trace_carries_cost_estimate_for_run_token_usage(monkeypatch):
    response = _blackboard_workflow(
        monkeypatch,
        synth_token_usage={"prompt_token_count": 1000, "candidates_token_count": 500},
    ).analyze("NVDA")

    trace = response.trace
    assert trace.cost_status == "priced"
    assert trace.estimated_cost_usd == pytest.approx((1000 * 1.65 + 500 * 8.25) / 1_000_000)
    assert trace.pricing_version
    assert trace.cost_breakdown["lines"]
    synth_lines = [line for line in trace.cost_breakdown["lines"] if line["step"] == "decision_synthesizer"]
    assert len(synth_lines) == 1
    assert synth_lines[0]["model"] == "gemini-4-hydrogen"


def test_persisted_run_stores_cost_columns(monkeypatch, db_engine):
    run_id = "run-priced"
    monkeypatch.setattr(workflow_module, "uuid4", lambda: run_id)
    _blackboard_workflow(
        monkeypatch,
        synth_token_usage={"prompt_token_count": 1_000_000},
        engine=db_engine,
    ).analyze("NVDA")

    trace = load_trace(run_id, engine=db_engine)

    assert trace.estimated_cost_usd == pytest.approx(1.65)
    assert trace.cost_status == "priced"
    assert trace.pricing_version
    synth_lines = [line for line in trace.cost_breakdown["lines"] if line["step"] == "decision_synthesizer"]
    assert len(synth_lines) == 1
    assert synth_lines[0]["model"] == "gemini-4-hydrogen"


def test_rejected_critic_revision_prices_all_synthesizer_tokens_via_synthesizer_model(monkeypatch):
    from app.schemas.synthesis import DecisionMemoResponse, DecisionMemoResult, DecisionMemoValidation

    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Revise draft.",
            objections=[_model_objection()],
            token_usage={"prompt_token_count": 500, "candidates_token_count": 100},
        ),
    )
    workflow = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Initial watchlist draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
        ],
        synth_token_usage={"prompt_token_count": 1000, "candidates_token_count": 200},
    )
    rejected_revision_tokens = {"prompt_token_count": 800, "candidates_token_count": 300}

    def _upgrade_revision(self, **kwargs):
        typed_request = kwargs["typed_request"]
        upgrade_resp = DecisionMemoResponse(
            run_id=typed_request.run_id,
            context_hash=typed_request.context_hash,
            proposed_decision="trade",
            confidence=0.9,
            thesis="Illegal upgrade.",
        )
        typed_res = DecisionMemoResult(
            response=upgrade_resp,
            rendered_memo="Decision: trade",
            validation=DecisionMemoValidation(accepted=True),
            used_fallback=False,
            token_usage=dict(rejected_revision_tokens),
            model_name="gemini-4-hydrogen",
            prompt_version="decision-synthesizer.v1",
        )
        return workflow_module._DecisionRevisionResult(
            raw_output="Decision: trade",
            token_usage=dict(rejected_revision_tokens),
            latency_ms=4.0,
            typed_request=typed_request,
            typed_result=typed_res,
        )

    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_request_synthesis_revision", _upgrade_revision)

    response = workflow.analyze("NVDA")

    assert "critic_revision_failed" in response.warnings
    assert response.critic_effect is not None
    assert "critic_revision_rejected_deterministic" in response.critic_effect.reason_codes
    assert response.trace is not None
    critic_step = [step for step in response.trace.steps if step.agent_name == "critic_guardrail"][0]
    assert critic_step.status == "degraded"
    lines_by_step = {line["step"]: line for line in response.trace.cost_breakdown["lines"]}
    assert "unattributed_model_calls" not in lines_by_step
    assert lines_by_step["decision_synthesizer"]["model"] == "gemini-4-hydrogen"
    assert lines_by_step["decision_synthesizer"]["token_usage"] == {
        "prompt_token_count": 1800,
        "candidates_token_count": 500,
    }


def test_preserved_initial_revision_does_not_double_count_initial_synthesizer_tokens(monkeypatch):
    from app.schemas.synthesis import DecisionMemoResponse, DecisionMemoResult, DecisionMemoValidation

    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Revise draft.",
            objections=[_model_objection()],
            token_usage={"prompt_token_count": 400, "candidates_token_count": 100},
        ),
    )
    baseline = _watchlist_response()
    workflow = _blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        critic_mode="enforced",
        synth_outputs=[
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Initial draft.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
        ],
        synth_token_usage={"prompt_token_count": 1000, "candidates_token_count": 200},
    )
    fallback_revision_tokens = {"prompt_token_count": 700, "candidates_token_count": 150}

    def _fallback_revision(self, **kwargs):
        typed_request = kwargs["typed_request"]
        fallback_resp = DecisionMemoResponse(
            run_id=typed_request.run_id,
            context_hash=typed_request.context_hash,
            proposed_decision="watchlist",
            confidence=0.45,
            thesis="Deterministic fallback.",
        )
        typed_res = DecisionMemoResult(
            response=fallback_resp,
            rendered_memo="Decision: watchlist",
            validation=DecisionMemoValidation(accepted=True),
            used_fallback=True,
            token_usage=dict(fallback_revision_tokens),
            model_name="gemini-4-hydrogen",
            prompt_version="decision-synthesizer.v1",
        )
        return workflow_module._DecisionRevisionResult(
            raw_output="Decision: watchlist",
            token_usage=dict(fallback_revision_tokens),
            latency_ms=5.0,
            typed_request=typed_request,
            typed_result=typed_res,
        )

    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_request_synthesis_revision", _fallback_revision)

    response = workflow.analyze("NVDA")

    assert response.memo is not None
    assert response.memo.thesis == "Initial draft."
    assert response.trace is not None
    lines_by_step = {line["step"]: line for line in response.trace.cost_breakdown["lines"]}
    assert "unattributed_model_calls" not in lines_by_step
    assert lines_by_step["decision_synthesizer"]["model"] == "gemini-4-hydrogen"
    assert lines_by_step["decision_synthesizer"]["token_usage"] == {
        "prompt_token_count": 1700,
        "candidates_token_count": 350,
    }


def test_completed_non_deterministic_steps_do_not_exceed_event_count(monkeypatch):
    events = [_event("fundamental_analyst"), _event("technical_analyst"), _event("specialist_policy_fold")]
    response = _runner_workflow(monkeypatch, events=events).analyze("NVDA")

    deterministic_names = {"input_resolver", "deterministic_pipeline"}
    completed_non_deterministic = [
        step
        for step in response.trace.steps
        if step.status == "completed" and step.agent_name not in deterministic_names
    ]
    assert len(completed_non_deterministic) <= len(events)


def test_explicit_file_recorder_writes_run_artifacts(monkeypatch, tmp_path):
    _poison_network(monkeypatch)
    settings = Settings(_env_file=None, FUNDAMENTAL_AGENT_MODE="off", TECHNICAL_AGENT_MODE="off", CRITIC_MODE="off")
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "resolve_ticker", lambda ticker_reference: _Resolved())
    monkeypatch.setattr(
        workflow_module,
        "analyze_request",
        lambda request, engine=None: _deterministic_response().model_copy(deep=True),
    )
    registry = build_real_agent_registry(load_agent_config(settings))
    monkeypatch.setattr(
        workflow_module,
        "build_agent_registry",
        lambda config, engine=None, today=None, **_kwargs: registry,
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)
    recorder = FileLlmIoRecorder(tmp_path / "run-1")
    recorder.run_directory.mkdir()
    events = [
        _event("trade_analyst_supervisor"),
        _event("fundamental_analyst", text="bullish"),
        _event("specialist_policy_fold"),
    ]

    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        runner_factory=lambda configured_registry, ticker: iter(events),
        llm_io_recorder=recorder,
    )

    workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=date(2026, 3, 1)))

    assert [path.name for path in sorted(recorder.run_directory.iterdir())] == [
        "000-run-config.json",
        "001-agent-prompts.json",
        "002-user-message.json",
        "003-event-000.json",
        "003-event-001.json",
        "003-event-002.json",
        "999-summary.json",
    ]
    run_config = json.loads((recorder.run_directory / "000-run-config.json").read_text(encoding="utf-8"))
    summary = json.loads((recorder.run_directory / "999-summary.json").read_text(encoding="utf-8"))
    assert run_config["today"] == "2026-03-01"
    assert summary["deterministic_fields"]["decision"] == "no_trade"


def test_default_workflow_uses_null_recorder_when_capture_disabled(monkeypatch):
    recorder_calls: list[str] = []

    def fake_builder(run_id, config=None):
        recorder_calls.append(run_id)
        return NullLlmIoRecorder()

    monkeypatch.setattr(workflow_module, "build_llm_io_recorder", fake_builder)

    workflow = _runner_workflow(monkeypatch, events=[_event("fundamental_analyst"), _event("specialist_policy_fold")])
    workflow.llm_io_recorder = None
    response = workflow.analyze("NVDA")

    assert recorder_calls == [response.trace.run_id]
    assert response.trace.adk_event_count == 2


def test_fundamental_mode_off_skips_context_builder(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "build_fundamental_analysis_request",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not build context")),
    )
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: (_ for _ in ()).throw(AssertionError("should not call analyst")),
    )

    response = _blackboard_workflow(monkeypatch, fundamental_mode="off").analyze("NVDA")

    assert response.fundamental_agent_effect is None
    assert "fundamental_context_builder" not in [step.agent_name for step in response.trace.steps]
    fund_step = next(step for step in response.trace.steps if step.agent_name == "fundamental_analyst")
    assert fund_step.token_usage == {}


def test_fundamental_shadow_mode_records_counterfactual_without_changing_baseline(monkeypatch):
    baseline = _watchlist_response()
    baseline.diagnosis.checklist_score = 6
    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: _AnalystStub(_assessment(accepted=True, adjustment=-2)),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        fundamental_mode="shadow",
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.fundamental_agent_effect is not None
    assert response.fundamental_agent_effect.mode == "shadow"
    assert response.fundamental_agent_effect.counterfactual_decision == "no_trade"
    assert response.fundamental_agent_effect.final_decision == "watchlist"
    assert response.trace.fundamental_agent_effect is not None


@pytest.mark.parametrize("adjustment", [1, 2])
def test_fundamental_enforced_mode_rejects_promotion_without_creating_risk(monkeypatch, adjustment):
    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: _AnalystStub(_assessment(accepted=True, adjustment=adjustment)),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response(),
        fundamental_mode="enforced",
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.entry_range is None
    assert response.stop_loss is None
    assert response.take_profit is None
    assert response.risk_reward is None
    assert response.position_size_eur is None
    assert response.time_stop_at is None
    assert response.fundamental_agent_effect is not None
    assert response.fundamental_agent_effect.final_decision == "watchlist"
    assert "promotion_not_allowed" in response.fundamental_agent_effect.reason_codes


def test_fundamental_enforced_mode_assesses_once_and_uses_typed_registry_view(monkeypatch):
    assessment = _assessment(accepted=True, adjustment=0).model_copy(
        update={"token_usage": {"total_token_count": 7}}
    )
    model_port_calls = []

    class _CountingAnalyst:
        def assess(self, request):
            model_port_calls.append(request)
            return assessment

    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(workflow_module, "FundamentalAnalyst", lambda: _CountingAnalyst())

    response = _blackboard_workflow(
        monkeypatch,
        fundamental_mode="enforced",
    ).analyze("NVDA")

    assert len(model_port_calls) == 1
    assert response.trace.token_usage["total_token_count"] == 7
    typed_step = next(
        step
        for step in response.trace.steps
        if step.agent_name == "fundamental_analyst"
        and step.output
        and step.output.get("source") == "typed_assessment"
    )
    assert typed_step.token_usage == {}


def test_technical_mode_off_skips_context_builder(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "build_technical_analysis_request",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not build context")),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: (_ for _ in ()).throw(AssertionError("should not call analyst")),
    )

    response = _blackboard_workflow(monkeypatch, technical_mode="off").analyze("NVDA")

    assert response.technical_agent_effect is None
    step_names = [step.agent_name for step in response.trace.steps]
    assert "technical_context_builder" not in step_names
    technical_step = [step for step in response.trace.steps if step.agent_name == "technical_analyst"][0]
    assert technical_step.token_usage == {}
    assert json.loads(technical_step.output["text"]) == NEUTRAL_TECHNICAL_VIEW


def test_technical_shadow_mode_records_counterfactual_without_changing_baseline(monkeypatch):
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: _AnalystStub(_technical_assessment(accepted=True, adjustment=-1)),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_trade_response(checklist_score=8),
        technical_mode="shadow",
    ).analyze("NVDA")

    assert response.decision == "trade"
    assert response.entry_range is not None
    assert response.technical_agent_effect is not None
    assert response.technical_agent_effect.mode == "shadow"
    assert response.technical_agent_effect.counterfactual_decision == "watchlist"
    assert response.technical_agent_effect.final_decision == "trade"
    assert response.trace.technical_agent_effect is not None
    technical_step_names = [step.agent_name for step in response.trace.steps]
    assert "technical_context_builder" in technical_step_names
    assert "technical_analyst" in technical_step_names


def test_technical_enforced_mode_downgrades_trade_and_clears_risk_fields(monkeypatch):
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: _AnalystStub(_technical_assessment(accepted=True, adjustment=-1)),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_trade_response(checklist_score=8),
        technical_mode="enforced",
    ).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.entry_range is None
    assert response.stop_loss is None
    assert response.take_profit is None
    assert response.risk_reward is None
    assert response.position_size_eur is None
    assert response.time_stop_at is None
    assert response.technical_agent_effect is not None
    assert response.technical_agent_effect.final_decision == "watchlist"
    assert response.technical_agent_effect.final_confidence <= response.technical_agent_effect.baseline_confidence


def test_technical_failing_model_port_leaves_deterministic_response_unchanged(monkeypatch):
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: _AnalystStub(
            _technical_assessment(accepted=False, adjustment=0, reason_codes=["provider_error:timeout"])
        ),
    )

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_trade_response(checklist_score=8),
        technical_mode="enforced",
    ).analyze("NVDA")

    assert response.decision == "trade"
    assert response.entry_range is not None
    assert response.technical_agent_effect is not None
    assert response.technical_agent_effect.accepted is False
    assert response.technical_agent_effect.final_decision == "trade"
    degraded_step = [step for step in response.trace.steps if step.agent_name == "technical_analyst"][0]
    assert degraded_step.status == "degraded"
    assert degraded_step.output["reason"] == "assessment_invalid"


def test_clean_insufficient_data_does_not_tag_assessment_invalid(monkeypatch):
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    tech_insufficient = _technical_assessment(
        accepted=False,
        adjustment=0,
        reason_codes=["insufficient_coverage"],
        status="insufficient_data",
    )
    monkeypatch.setattr(workflow_module, "TechnicalAnalyst", lambda: _AnalystStub(tech_insufficient))

    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    fund_insufficient = FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id="run-1",
            context_hash="ctx-1",
            status="insufficient_data",
            overall_signal="neutral",
            proposed_score_adjustment=0,
            findings=[],
            contradictions=[],
            material_red_flags=[],
            evidence_coverage=0.0,
            missing_information=["evidence:growth_sustainability"],
            summary="Insufficient evidence.",
        ),
        validation=FundamentalAssessmentValidation(accepted=False, reason_codes=["insufficient_evidence"]),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )
    monkeypatch.setattr(workflow_module, "FundamentalAnalyst", lambda: _AnalystStub(fund_insufficient))

    response = _blackboard_workflow(
        monkeypatch,
        baseline=_trade_response(checklist_score=8),
        fundamental_mode="enforced",
        technical_mode="enforced",
    ).analyze("NVDA")

    assert response.fundamental_agent_effect is not None
    assert response.fundamental_agent_effect.reason_codes == ["insufficient_evidence"]
    assert "assessment_invalid" not in response.fundamental_agent_effect.reason_codes

    assert response.technical_agent_effect is not None
    assert response.technical_agent_effect.reason_codes == ["insufficient_coverage"]
    assert "assessment_invalid" not in response.technical_agent_effect.reason_codes

    fund_step = [step for step in response.trace.steps if step.agent_name == "fundamental_analyst"][0]
    tech_step = [step for step in response.trace.steps if step.agent_name == "technical_analyst"][0]
    assert fund_step.status == "degraded"
    assert fund_step.output["reason"] == "insufficient_evidence"
    assert tech_step.status == "degraded"
    assert tech_step.output["reason"] == "insufficient_coverage"


class _AnalystStub:
    def __init__(self, result):
        self._result = result

    def assess(self, request):
        return self._result


def _request() -> FundamentalAnalysisRequest:
    return FundamentalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=date(2026, 9, 8),
        deterministic_result=_fundamental_result(),
        metric_series=[],
        evidence_chunks=[
            EvidenceChunkInput(
                chunk_id=10,
                retrieval_question_id="growth_sustainability",
                source_type="filing_business",
                source_url="https://example.com/10",
                source_hash="hash-10",
                chunk_index=0,
                quality_tier="primary",
                text="Recurring demand supports growth.",
            )
        ],
        coverage=FundamentalContextCoverage(
            required_metrics_present=["revenue_growth"],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=["filing_business"],
            source_types_missing=[],
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=1,
            selected_character_count=32,
            question_coverage=[
                EvidenceQuestionCoverage(
                    question_id="growth_sustainability",
                    chunk_ids=[10],
                    source_types=["filing_business"],
                    truncated=False,
                )
            ],
        ),
    )


def _fundamental_result():
    from decimal import Decimal

    from app.domain.fundamentals import DeterministicFundamentalAnalysis, FundamentalMetricRef, FundamentalRuleResult

    return DeterministicFundamentalAnalysis(
        ticker="NVDA",
        as_of_date=date(2026, 6, 30),
        score=2,
        maximum_score=6,
        rule_results=[
            FundamentalRuleResult(
                rule_id="revenue_growth",
                status="passed",
                points_awarded=2,
                points_available=2,
                metric_ids=["revenue_growth:2026-06-30"],
                explanation="revenue_growth: 0.20 > 0.15 min",
            )
        ],
        warnings=[],
        metrics=[
            FundamentalMetricRef(
                metric_id="revenue_growth:2026-06-30",
                name="Revenue growth",
                value=Decimal("0.20"),
                unit="ratio",
                period_end=date(2026, 6, 30),
            )
        ],
    )


def _assessment(*, accepted: bool, adjustment: int) -> FundamentalAssessmentResult:
    response = FundamentalAssessmentResponse(
        run_id="run-1",
        context_hash="ctx-1",
        status="completed",
        overall_signal="positive",
        proposed_score_adjustment=adjustment,
        findings=[
            CitedFinding(
                finding_id="f1",
                category="growth_quality",
                direction="positive",
                materiality="high",
                claim="Supported claim.",
                metric_ids=["revenue_growth:2026-06-30"],
                chunk_ids=[10],
            )
        ],
        contradictions=[],
        material_red_flags=[],
        evidence_coverage=0.5,
        missing_information=[],
        summary="Assessment summary.",
    )
    return FundamentalAssessmentResult(
        response=response,
        validation=FundamentalAssessmentValidation(accepted=accepted, reason_codes=[]),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )


def _enable_critic(
    monkeypatch,
    *,
    mode: str,
    critique_result: CritiqueResult | None = None,
):
    monkeypatch.setattr(workflow_module, "_critic_mode", lambda: mode)
    monkeypatch.setattr(
        workflow_module.AgenticAnalysisWorkflow,
        "_review_critique",
        lambda self, critique_request: critique_result or _critique_result(),
    )


def _critique_result(
    *,
    accepted: bool = True,
    status: str = "completed",
    verdict: str = "accept",
    proposed_decision: str | None = None,
    penalty: float = 0.0,
    reason_codes: list[str] | None = None,
    objections: list[CritiqueObjection] | None = None,
    revision_instructions: str = "",
    token_usage: dict[str, int] | None = None,
    validation_diagnostics: list[str] | None = None,
) -> CritiqueResult:
    response = CritiqueResponse.model_construct(
        schema_version="1.0",
        run_id="run-1",
        context_hash="ctx-1",
        agent_name="critic_guardrail",
        status=status,
        verdict=verdict,
        objections=objections or [],
        proposed_decision=proposed_decision,
        proposed_confidence_penalty=penalty,
        revision_instructions=revision_instructions,
        summary="Critic summary.",
    )
    return CritiqueResult(
        response=response,
        validation=CritiqueValidation(accepted=accepted, reason_codes=reason_codes or []),
        validation_diagnostics=validation_diagnostics or [],
        raw_output="{}",
        latency_ms=6.0,
        token_usage=token_usage or {"total_token_count": 3},
        model_name="fake-critic",
        prompt_version="critic-guardrail.v1",
    )


def _model_objection() -> CritiqueObjection:
    return CritiqueObjection.model_construct(
        objection_id="model:1",
        category="unsupported_claim",
        severity="high",
        source="model",
        claim="Unsupported claim.",
        metric_ids=["revenue_growth:2026-06-30"],
        chunk_ids=[10],
        warning_codes=["warn:stale_data"],
    )


def _medium_model_objection() -> CritiqueObjection:
    return CritiqueObjection.model_construct(
        objection_id="model:2",
        category="internal_inconsistency",
        severity="medium",
        source="model",
        claim="Medium severity objection.",
        metric_ids=["revenue_growth:2026-06-30"],
        chunk_ids=[],
        warning_codes=[],
    )


def _low_model_objection() -> CritiqueObjection:
    return CritiqueObjection.model_construct(
        objection_id="model:3",
        category="stale_or_incomplete_data",
        severity="low",
        source="model",
        claim="Low severity objection.",
        metric_ids=[],
        chunk_ids=[],
        warning_codes=[],
    )


def _critique_request(draft: DraftRecommendation) -> CritiqueRequest:
    return CritiqueRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        as_of_date=date(2026, 9, 27),
        snapshot_at=datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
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


def _trade_response(*, checklist_score: int) -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        confidence=0.72,
        reasons=["deterministic"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="deterministic-trace",
        entry_range=(100.0, 101.0),
        stop_loss=95.0,
        take_profit=(110.0, 115.0),
        risk_reward=2.0,
        position_size_eur=500.0,
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed",
            detail=f"score {checklist_score}/11",
            checklist_score=checklist_score,
            debug_reason=f"checklist/checklist_passed: score {checklist_score}/11",
        ),
    )


def _technical_request() -> TechnicalAnalysisRequest:
    from decimal import Decimal

    from app.domain.technicals import DeterministicTechnicalAnalysis, TechnicalMetricRef, TechnicalRuleResult

    return TechnicalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        sector="ai",
        snapshot_at=datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=date(2026, 9, 8),
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 9, 8),
            score=2,
            maximum_score=5,
            rule_results=[
                TechnicalRuleResult(
                    rule_id="rsi_healthy",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    metric_ids=["rsi_14:2026-09-08"],
                    explanation="rsi_14 55.00 within healthy range",
                ),
                TechnicalRuleResult(
                    rule_id="volume_trend",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    metric_ids=["volume_trend:2026-09-08"],
                    explanation="volume_trend 1.20 >= 1.0 min",
                ),
            ],
            warnings=[],
            metrics=[
                TechnicalMetricRef(
                    metric_id="rsi_14:2026-09-08",
                    metric_name="rsi_14",
                    value=Decimal("55.00"),
                    unit="rsi_points",
                    as_of_date=date(2026, 9, 8),
                ),
                TechnicalMetricRef(
                    metric_id="volume_trend:2026-09-08",
                    metric_name="volume_trend",
                    value=Decimal("1.20"),
                    unit="ratio",
                    as_of_date=date(2026, 9, 8),
                ),
            ],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=200,
            required_facts_missing=[],
            latest_bar_date=date(2026, 9, 8),
            bars_stale=False,
            series_truncated=False,
        ),
    )


def _technical_assessment(
    *,
    accepted: bool,
    adjustment: int,
    reason_codes: list[str] | None = None,
    status: str = "completed",
) -> TechnicalAssessmentResult:
    response = TechnicalAssessmentResponse(
        run_id="run-1",
        context_hash="ctx-1",
        status=status,
        overall_signal="negative" if adjustment < 0 else "neutral",
        trend_state="range",
        momentum_state="weakening" if adjustment < 0 else "stable",
        proposed_score_adjustment=adjustment,
        findings=[],
        contradictions=[],
        risk_flags=[],
        missing_information=[],
        summary="Technical assessment summary.",
    )
    return TechnicalAssessmentResult(
        response=response,
        validation=TechnicalAssessmentValidation(accepted=accepted, reason_codes=reason_codes or []),
        raw_output="{}",
        latency_ms=5.0,
        token_usage={"total_token_count": 3},
        model_name="fake-technical",
        prompt_version="technical-analyst.v1",
    )


class _ScriptedSynthesizerModel:
    """Typed synthesizer model port: replays scripted memos bound to the request in the prompt."""

    model_name = "scripted-synthesizer"

    def __init__(self, *outputs: dict | str, token_usage: dict[str, int] | None = None) -> None:
        self._outputs = list(outputs)
        self._token_usage = token_usage or {}
        self.prompts: list[str] = []

    def generate(self, prompt: str):
        self.prompts.append(prompt)
        output = self._outputs[min(len(self.prompts), len(self._outputs)) - 1]
        if isinstance(output, str):
            return DecisionSynthesizerModelOutput(text=output, token_usage=self._token_usage)
        request = json.loads(prompt.split("DecisionSynthesisRequest:\n", maxsplit=1)[1])
        memo = {"schema_version": "1.0", "run_id": request["run_id"], "context_hash": request["context_hash"], **output}
        return DecisionSynthesizerModelOutput(text=json.dumps(memo), token_usage=self._token_usage)


def _memo_output(decision: str = "watchlist", confidence: float = 0.5, thesis: str = "Price data is stale.") -> dict:
    return {
        "proposed_decision": decision,
        "confidence": confidence,
        "thesis": thesis,
        "key_reasons": [{"claim": "Prices are stale.", "warning_codes": ["stale_price_data"]}],
        "key_risks": [],
        "what_would_change": [],
    }


def _typed_workflow(
    monkeypatch,
    model: _ScriptedSynthesizerModel,
    *,
    critic_mode: str = "off",
    synthesizer=None,
):
    workflow = _blackboard_workflow(
        monkeypatch,
        baseline=_watchlist_response().model_copy(update={"warnings": ["stale_price_data"]}, deep=True),
        critic_mode=critic_mode,
    )
    workflow.decision_synthesizer = synthesizer or DecisionSynthesizer(model, max_retries=1)
    return workflow


def _synthesizer_step(response):
    return [step for step in response.trace.steps if step.agent_name == "decision_synthesizer"][0]


def test_typed_synthesizer_happy_path_exposes_cited_memo_and_effect(monkeypatch):
    model = _ScriptedSynthesizerModel(_memo_output(), token_usage={"total_token_count": 9})
    response = _typed_workflow(monkeypatch, model).analyze("NVDA")

    assert response.decision == "watchlist"
    assert response.memo is not None
    assert response.memo.thesis == "Price data is stale."
    assert response.memo.key_reasons[0].warning_codes == ["stale_price_data"]
    assert response.memo.risk_block == "Deterministic risk: no trade levels available."
    step = _synthesizer_step(response)
    assert step.status == "completed"
    assert step.token_usage == {}
    assert step.output["source"] == "typed_synthesis"
    assert response.trace.token_usage["total_token_count"] == 9
    effect = response.trace.synthesizer_effect
    assert effect is not None
    assert (effect.contract, effect.fallback_used, effect.validation_failures) == ("typed", False, [])
    assert (effect.proposed_decision, effect.final_decision) == ("watchlist", "watchlist")
    assert len(effect.memo_hash) == 64


def test_typed_synthesizer_downgrade_is_blocked_on_initial_synthesis(monkeypatch):
    model = _ScriptedSynthesizerModel(_memo_output(decision="no_trade", confidence=0.3))

    response = _typed_workflow(monkeypatch, model).analyze("NVDA")

    assert (response.decision, response.confidence) == ("watchlist", 0.64)
    assert _synthesizer_step(response).output["guardrail"] == "unchanged"
    effect = response.trace.synthesizer_effect
    assert effect is not None
    assert effect.fallback_used is True
    assert "decision_not_allowed" in effect.validation_failures
    assert effect.baseline_decision == "watchlist"
    assert effect.final_decision == "watchlist"
    assert effect.decision_changed is False


def test_typed_synthesizer_validation_failure_uses_fallback_memo_never_unparsable(monkeypatch):
    model = _ScriptedSynthesizerModel("this is not json")

    response = _typed_workflow(monkeypatch, model).analyze("NVDA")

    assert (response.decision, response.confidence) == ("watchlist", 0.64)
    assert response.memo is not None
    assert "no model claims were used" in response.memo.thesis
    step = _synthesizer_step(response)
    assert (step.status, step.output["reason"]) == ("degraded", "synthesis_fallback")
    assert "unparsable_synthesis" not in str([trace_step.output for trace_step in response.trace.steps])
    effect = response.trace.synthesizer_effect
    assert effect.fallback_used is True
    assert effect.validation_failures == ["malformed_json"]
    assert len(model.prompts) == 2


def test_typed_synthesizer_promotion_attempt_is_rejected_by_the_service(monkeypatch):
    model = _ScriptedSynthesizerModel(_memo_output(decision="trade", confidence=0.9))

    response = _typed_workflow(monkeypatch, model).analyze("NVDA")

    assert (response.decision, response.confidence) == ("watchlist", 0.64)
    effect = response.trace.synthesizer_effect
    assert effect.fallback_used is True
    assert {"decision_not_allowed", "decision_promotion", "confidence_above_baseline"} <= set(
        effect.validation_failures
    )


def test_typed_synthesizer_promotion_is_ignored_even_if_the_service_returned_it(monkeypatch):
    class _PromotingSynthesizer:
        def synthesize(self, request):
            promoted = DecisionMemoResponse.model_construct(
                schema_version="1.0",
                run_id=request.run_id,
                context_hash=request.context_hash,
                proposed_decision="trade",
                confidence=0.99,
                thesis="Promoted.",
                key_reasons=[],
                key_risks=[],
                what_would_change=[],
            )
            return DecisionMemoResult(
                response=promoted,
                validation=DecisionMemoValidation(accepted=True),
                rendered_memo="Decision: trade",
                used_fallback=False,
                model_name="promoter",
                prompt_version="decision-synthesizer.v1",
            )

    workflow = _typed_workflow(monkeypatch, _ScriptedSynthesizerModel(_memo_output()))
    workflow.decision_synthesizer = _PromotingSynthesizer()

    response = workflow.analyze("NVDA")

    assert (response.decision, response.confidence) == ("watchlist", 0.64)
    assert response.entry_range is None


def test_typed_synthesizer_slot_in_registry_makes_no_llm_call(monkeypatch):
    captured: dict = {}
    orig_build = build_real_agent_registry

    def _capture(config, **kwargs):
        registry = orig_build(config, **kwargs)
        captured["synthesizer"] = registry.specialists[DECISION_SYNTHESIZER_NAME]
        return registry

    monkeypatch.setattr(workflow_module, "build_agent_registry", _capture)
    workflow = _typed_workflow(monkeypatch, _ScriptedSynthesizerModel(_memo_output()))

    response = workflow.analyze("NVDA")

    assert isinstance(captured["synthesizer"], BlackboardSynthesizerAgent)
    assert response.memo is not None
    assert _synthesizer_step(response).token_usage == {}


def test_typed_revision_loop_reuses_the_synthesizer_with_critic_findings(monkeypatch):
    revision_memo = _memo_output(decision="no_trade", confidence=0.2, thesis="Revised after critic.")
    revision_memo["key_risks"] = [
        {"claim": "Unsupported claim.", "metric_ids": ["revenue_growth:2026-06-30"], "chunk_ids": [], "warning_codes": []}
    ]
    model = _ScriptedSynthesizerModel(
        _memo_output(),
        revision_memo,
        token_usage={"total_token_count": 4},
    )
    _enable_critic(
        monkeypatch,
        mode="enforced",
        critique_result=_critique_result(
            verdict="revise",
            revision_instructions="Lower confidence.",
            objections=[_model_objection()],
        ),
    )

    response = _typed_workflow(monkeypatch, model, critic_mode="enforced").analyze("NVDA")

    assert len(model.prompts) == 2
    assert "Lower confidence." in model.prompts[1]
    assert "Unsupported claim." in model.prompts[1]
    assert "Lower confidence." not in model.prompts[0]
    assert response.critic_effect.revisions_performed == 1
    assert (response.decision, response.confidence) == ("no_trade", 0.2)
    assert response.memo.thesis == "Revised after critic."
    step = _synthesizer_step(response)
    assert step.retries == 1
    assert step.token_usage == {}
    assert response.trace.token_usage["total_token_count"] >= 8
    assert response.trace.synthesizer_effect.proposed_decision == "watchlist"
    assert response.trace.synthesizer_effect.final_decision == "no_trade"


def test_typed_memo_claims_reach_the_critic_draft(monkeypatch):
    seen_drafts: list[DraftRecommendation] = []
    _enable_critic(monkeypatch, mode="shadow")
    workflow = _typed_workflow(monkeypatch, _ScriptedSynthesizerModel(_memo_output()), critic_mode="shadow")
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: seen_drafts.append(kwargs["draft"]) or _critique_request(kwargs["draft"]),
    )

    workflow.analyze("NVDA")

    draft = seen_drafts[0]
    assert "Decision: watchlist" in draft.memo
    assert draft.memo_claims == ["Price data is stale.", "Prices are stale."]


def _setup_real_adk_all_typed_workflow(monkeypatch, *, critic_mode: str):
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        FUNDAMENTAL_AGENT_MODE="enforced",
        TECHNICAL_AGENT_MODE="enforced",
        CRITIC_MODE=critic_mode,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    baseline = _watchlist_response().model_copy(update={"warnings": ["stale_price_data"]}, deep=True)
    monkeypatch.setattr(workflow_module, "resolve_ticker", lambda ticker_reference: _Resolved())
    monkeypatch.setattr(workflow_module, "analyze_request", lambda request, engine=None: baseline.model_copy(deep=True))
    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", lambda *a, **k: _request())
    monkeypatch.setattr(workflow_module, "FundamentalAnalyst", lambda: _AnalystStub(_assessment(accepted=True, adjustment=0)))
    monkeypatch.setattr(workflow_module, "build_technical_analysis_request", lambda *a, **k: _technical_request())
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: _AnalystStub(_technical_assessment(accepted=True, adjustment=0)),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: _critique_request(kwargs["draft"]),
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", lambda **kwargs: [])
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    critic_calls = []

    class _CountingCritic:
        def review(self, critique_request):
            critic_calls.append(critique_request)
            return _critique_result(token_usage={"prompt_token_count": 7, "total_token_count": 11})

    monkeypatch.setattr(workflow_module, "Critic", _CountingCritic)
    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        decision_synthesizer=DecisionSynthesizer(
            _ScriptedSynthesizerModel(_memo_output(), token_usage={"total_token_count": 9}),
            max_retries=1,
        ),
        llm_io_recorder=_NoopRecorder(),
    )
    return workflow, baseline, critic_calls


def test_real_adk_runner_critic_mode_off_makes_zero_critic_calls_and_zero_tokens(monkeypatch):
    from app.trust.invariants import CRITIC_OFF_ALLOWED_SKIPS, evaluate_agentic_invariants

    workflow, baseline, critic_calls = _setup_real_adk_all_typed_workflow(monkeypatch, critic_mode="off")

    response = workflow.analyze("NVDA")

    assert critic_calls == []
    assert response.critic_effect is None
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.status == "skipped"
    assert critic_step.output == {"reason": "critic_mode_off"}
    assert critic_step.token_usage == {}
    assert response.trace.token_usage == {"total_token_count": 12}
    assert (
        evaluate_agentic_invariants(
            deterministic_response=baseline,
            agentic_response=response,
            trace=response.trace,
            allowed_skip_reasons=CRITIC_OFF_ALLOWED_SKIPS,
        )
        == []
    )


@pytest.mark.parametrize("critic_mode", ("shadow", "enforced"))
def test_real_adk_runner_typed_critic_view_runs_at_most_one_critic_call(monkeypatch, critic_mode):
    from app.trust.invariants import evaluate_agentic_invariants

    workflow, baseline, critic_calls = _setup_real_adk_all_typed_workflow(monkeypatch, critic_mode=critic_mode)

    response = workflow.analyze("NVDA")

    assert len(critic_calls) == 1
    assert response.critic_effect is not None
    assert response.critic_effect.mode == critic_mode
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.status == "completed"
    assert critic_step.output is not None
    assert critic_step.output["source"] == "typed_critic_view"
    assert critic_step.output["adk_token_usage"] == {}
    assert critic_step.token_usage == {"prompt_token_count": 7, "total_token_count": 11}
    assert response.trace.token_usage == {"prompt_token_count": 7, "total_token_count": 23}
    assert (
        evaluate_agentic_invariants(
            deterministic_response=baseline,
            agentic_response=response,
            trace=response.trace,
        )
        == []
    )


def test_redundant_adk_critic_tokens_trigger_trust_invariant_violations(monkeypatch):
    from app.trust.invariants import CRITIC_OFF_ALLOWED_SKIPS, evaluate_agentic_invariants

    events = [
        _event("fundamental_analyst", text="ok"),
        _event("technical_analyst", text="ok"),
        _event("specialist_policy_fold"),
        _event("decision_synthesizer"),
        _event("critic_guardrail", text="redundant", token_usage={"prompt_token_count": 4, "total_token_count": 9}),
    ]
    baseline = _deterministic_response()

    _enable_critic(monkeypatch, mode="enforced")
    enforced_response = _runner_workflow(monkeypatch, events=events, critic_mode="enforced").analyze("NVDA")
    enforced_violations = evaluate_agentic_invariants(
        deterministic_response=baseline,
        agentic_response=enforced_response,
        trace=enforced_response.trace,
    )
    assert "critic_redundant_adk_tokens" in {violation.code for violation in enforced_violations}

    monkeypatch.setattr(workflow_module, "_critic_mode", lambda: "off")
    off_response = _runner_workflow(monkeypatch, events=events, critic_mode="off").analyze("NVDA")
    off_violations = evaluate_agentic_invariants(
        deterministic_response=baseline,
        agentic_response=off_response,
        trace=off_response.trace,
        allowed_skip_reasons=CRITIC_OFF_ALLOWED_SKIPS,
    )
    assert {"critic_redundant_adk_tokens", "critic_skipped_step_nonzero_tokens"} <= {
        violation.code for violation in off_violations
    }


def test_real_adk_workflow_all_modes_off_runs_zero_llm_calls_and_zero_tokens_on_specialists_and_critic(monkeypatch):
    from app.trust.invariants import CRITIC_OFF_ALLOWED_SKIPS, evaluate_agentic_invariants

    monkeypatch.setattr(
        workflow_module,
        "build_fundamental_analysis_request",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Fundamental builder must not run when off.")),
    )
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: (_ for _ in ()).throw(AssertionError("FundamentalAnalyst must not run when off.")),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_technical_analysis_request",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Technical builder must not run when off.")),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: (_ for _ in ()).throw(AssertionError("TechnicalAnalyst must not run when off.")),
    )
    monkeypatch.setattr(
        workflow_module.AgenticAnalysisWorkflow,
        "_review_critique",
        lambda self, critique_request: (_ for _ in ()).throw(AssertionError("Critic must not run when off.")),
    )

    baseline = _deterministic_response()
    response = _blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        fundamental_mode="off",
        technical_mode="off",
        critic_mode="off",
        synth_token_usage={},
    ).analyze("NVDA")

    fund_step = next(step for step in response.trace.steps if step.agent_name == "fundamental_analyst")
    tech_step = next(step for step in response.trace.steps if step.agent_name == "technical_analyst")
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert fund_step.token_usage == {}
    assert tech_step.token_usage == {}
    assert critic_step.status == "skipped"
    assert critic_step.output == {"reason": "critic_mode_off"}
    assert critic_step.token_usage == {}
    assert response.fundamental_agent_effect is None
    assert response.technical_agent_effect is None
    assert response.critic_effect is None
    assert response.trace.synthesizer_effect is not None
    assert (
        evaluate_agentic_invariants(
            deterministic_response=baseline,
            agentic_response=response,
            trace=response.trace,
            allowed_skip_reasons=CRITIC_OFF_ALLOWED_SKIPS,
        )
        == []
    )


def test_what_would_change_excludes_decision_labels_across_blackboard_workflow_and_critic(monkeypatch):
    from agents.orchestration.blackboard import _build_unclamped_candidate_draft, _extract_memo_claims
    from app.schemas.memo import DecisionMemoItem
    from app.services.critic_rules import evaluate_deterministic_objections
    from app.services.decision_synthesizer import render_decision_memo
    from app.services.synthesis_context import build_synthesis_request

    baseline = _watchlist_response().model_copy(update={"warnings": ["stale_price_data"]}, deep=True)
    synth_request = build_synthesis_request(
        run_id="run-1",
        response=baseline,
        analyst_views=[],
        as_of_date=date(2026, 9, 27),
        snapshot_at=datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
    )
    memo_response = DecisionMemoResponse(
        run_id=synth_request.run_id,
        context_hash=synth_request.context_hash,
        proposed_decision="watchlist",
        confidence=0.5,
        thesis="Price data is stale.",
        key_reasons=[DecisionMemoItem(claim="Prices are stale.", warning_codes=["stale_price_data"])],
        key_risks=[DecisionMemoItem(claim="Stale pricing blurs entry timing.", warning_codes=["stale_price_data"])],
        what_would_change=[
            DecisionMemoItem(
                claim="Upgrade to trade once fresh bars confirm, or downgrade to no_trade on breakdown.",
                warning_codes=["stale_price_data"],
            )
        ],
    )
    rendered_memo = render_decision_memo(memo_response, synth_request)
    memo_result = DecisionMemoResult(
        response=memo_response,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=rendered_memo,
        used_fallback=False,
        model_name="scripted-synthesizer",
        prompt_version="decision-synthesizer.v1",
    )

    expected_claims = [
        "Price data is stale.",
        "Prices are stale.",
        "Stale pricing blurs entry timing.",
    ]
    assert _extract_memo_claims(memo_result) == expected_claims
    assert workflow_module._TypedSynthesisRun(request=synth_request, results=[memo_result]).memo_claims() == expected_claims

    typed_draft, _ = _build_unclamped_candidate_draft(
        base_response=baseline,
        typed_result=memo_result,
        raw_output=rendered_memo,
        state_draft=None,
        snapshot_state_draft=None,
    )
    assert typed_draft.memo_claims == expected_claims
    assert (
        evaluate_deterministic_objections(
            request=_critique_request(typed_draft),
            baseline=typed_draft,
        )
        == []
    )

    # End-to-end workflow + real evaluate_deterministic_objections produces zero objections.
    seen_critique_requests: list[CritiqueRequest] = []
    _enable_critic(monkeypatch, mode="shadow")
    workflow = _typed_workflow(
        monkeypatch,
        _ScriptedSynthesizerModel(
            {
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Price data is stale.",
                "key_reasons": [{"claim": "Prices are stale.", "warning_codes": ["stale_price_data"]}],
                "key_risks": [{"claim": "Stale pricing blurs entry timing.", "warning_codes": ["stale_price_data"]}],
                "what_would_change": [
                    {
                        "claim": "Upgrade to trade once fresh bars confirm, or downgrade to no_trade on breakdown.",
                        "warning_codes": ["stale_price_data"],
                    }
                ],
            }
        ),
        critic_mode="shadow",
    )
    monkeypatch.setattr(workflow_module, "evaluate_deterministic_objections", evaluate_deterministic_objections)
    monkeypatch.setattr(
        workflow_module,
        "build_critique_request",
        lambda *args, **kwargs: (
            seen_critique_requests.append(_critique_request(kwargs["draft"])) or seen_critique_requests[-1]
        ),
    )

    response = workflow.analyze("NVDA")

    assert seen_critique_requests[0].draft.memo_claims == expected_claims
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.output is not None
    assert critic_step.output["objections"] == []


@pytest.mark.parametrize("untyped_fallback", [False, True])
def test_blackboard_candidate_draft_still_flags_wrong_stop_loss_in_what_would_change_once(
    untyped_fallback: bool,
):
    from agents.orchestration.blackboard import _build_unclamped_candidate_draft
    from app.schemas.memo import DecisionMemoItem
    from app.services.critic_rules import evaluate_deterministic_objections
    from app.services.synthesis_context import build_synthesis_request

    baseline = _watchlist_response().model_copy(
        update={"stop_loss": 95.0, "warnings": ["stale_price_data"]},
        deep=True,
    )
    synth_request = build_synthesis_request(
        run_id="run-1",
        response=baseline,
        analyst_views=[],
        as_of_date=date(2026, 9, 27),
        snapshot_at=datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
    )
    memo_response = DecisionMemoResponse(
        run_id=synth_request.run_id,
        context_hash=synth_request.context_hash,
        proposed_decision="watchlist",
        confidence=0.5,
        thesis="Price data is stale.",
        key_reasons=[DecisionMemoItem(claim="Prices are stale.", warning_codes=["stale_price_data"])],
        key_risks=[],
        what_would_change=[
            DecisionMemoItem(
                claim="Upgrade to trade if stop loss holds at 80.00; otherwise pass.",
                warning_codes=["stale_price_data"],
            )
        ],
    )
    rendered_with_wrong_stop = (
        "Decision: watchlist (confidence 0.50)\n\n"
        "Price data is stale.\n\n"
        "Key reasons:\n"
        "- Prices are stale.\n\n"
        "What would change:\n"
        "- Upgrade to trade if stop loss holds at 80.00; otherwise pass.\n\n"
        "Deterministic risk:\n"
        "- Stop loss: 95"
    )
    memo_result = DecisionMemoResult(
        response=memo_response,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=rendered_with_wrong_stop,
        used_fallback=False,
        model_name="scripted-synthesizer",
        prompt_version="decision-synthesizer.v1",
    )

    draft, _ = _build_unclamped_candidate_draft(
        base_response=baseline,
        typed_result=memo_result,
        raw_output="" if untyped_fallback else rendered_with_wrong_stop,
        state_draft=rendered_with_wrong_stop if untyped_fallback else None,
        snapshot_state_draft="" if untyped_fallback else None,
    )
    objections = evaluate_deterministic_objections(
        request=_critique_request(draft),
        baseline=draft,
    )
    memo_objections = [
        obj for obj in objections if obj.objection_id.startswith("det:memo_claim_mismatch")
    ]

    assert len(memo_objections) == 1
    assert memo_objections[0].warning_codes == ["memo_claim_mismatch:numeric_claim_mismatch"]
    assert "stop_loss" in memo_objections[0].claim
