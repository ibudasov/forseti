"""Deterministic offline tests for M4 structured Critic routing, post-revision gate, and M1 degraded invariants."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
import re
import socket
from types import SimpleNamespace
from typing import Any

import pytest

import agents.orchestration.blackboard as blackboard_module
import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.blackboard import (
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    _DecisionRevisionResult,
)
from agents.orchestration.workflow import MAX_CRITIC_REVISIONS, AgenticAnalysisWorkflow
from app.domain.fundamentals import DeterministicFundamentalAnalysis
from app.domain.technicals import DeterministicTechnicalAnalysis
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import (
    CritiqueObjection,
    CritiqueResponse,
    CritiqueResult,
    CritiqueRevisionTarget,
    CritiqueValidation,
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
from app.schemas.synthesis import (
    DecisionMemoResponse,
    DecisionMemoResult,
    DecisionMemoValidation,
)
from app.schemas.technicals import (
    TechnicalAnalysisRequest,
    TechnicalAssessmentResponse,
    TechnicalAssessmentResult,
    TechnicalAssessmentValidation,
    TechnicalContextCoverage,
)
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput, render_decision_memo
from app.settings import Settings
from app.trust.invariants import CRITIC_OFF_ALLOWED_SKIPS, RISK_FIELDS, evaluate_agentic_invariants

AS_OF = date(2026, 9, 8)
SNAPSHOT_AT = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)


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


def _poison_network(monkeypatch) -> None:
    def _reject(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _baseline(*, decision: Any = "watchlist", with_risk: bool = False) -> AnalyzeResponse:
    risk_kwargs = (
        {
            "entry_range": (100.0, 102.0),
            "stop_loss": 95.0,
            "take_profit": (112.0, 118.0),
            "risk_reward": 2.5,
            "position_size_eur": 1000.0,
        }
        if with_risk
        else {}
    )
    return AnalyzeResponse(
        ticker="NVDA",
        decision=decision,
        confidence=0.70,
        reasons=["Deterministic baseline"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="det-trace",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed",
            detail="score 8/11" if decision == "trade" else "score 7/11",
            checklist_score=8 if decision == "trade" else 7,
            debug_reason=(
                "checklist/checklist_passed: score 8/11"
                if decision == "trade"
                else "checklist/checklist_passed: score 7/11"
            ),
        ),
        **risk_kwargs,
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


def _fundamental_assessment(run_id: str = "run-1") -> FundamentalAssessmentResult:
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


def _technical_assessment(run_id: str = "run-1") -> TechnicalAssessmentResult:
    return TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id=run_id,
            context_hash="tech-hash-1",
            status="completed",
            overall_signal="positive",
            trend_state="uptrend",
            momentum_state="strengthening",
            proposed_score_adjustment=0,
            findings=[],
            summary="Positive technicals.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        model_name="offline-tech",
        prompt_version="v1",
    )


def _setup_blackboard_workflow(
    monkeypatch,
    *,
    baseline: AnalyzeResponse,
    critic_mode: str = "enforced",
    synth_outputs: list[dict[str, Any]] | None = None,
    synth_max_retries: int = 0,
):
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="enforced",
        TECHNICAL_AGENT_MODE="enforced",
        CRITIC_MODE=critic_mode,
        AGENT_MAX_RETRIES=0,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        workflow_module,
        "resolve_ticker",
        lambda ref: SimpleNamespace(is_valid=True, ticker="NVDA", error=None),
    )
    monkeypatch.setattr(workflow_module, "analyze_request", lambda req, engine=None: baseline.model_copy(deep=True))
    monkeypatch.setattr(
        workflow_module,
        "build_fundamental_analysis_request",
        lambda ticker, run_id, **kwargs: _fundamental_request(run_id=run_id),
    )
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: SimpleNamespace(assess=lambda req: _fundamental_assessment(run_id=req.run_id)),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_technical_analysis_request",
        lambda ticker, run_id, **kwargs: _technical_request(run_id=run_id),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: SimpleNamespace(assess=lambda req: _technical_assessment(run_id=req.run_id)),
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    seen_synth_requests: list[dict[str, Any]] = []
    seen_synth_prompts: list[str] = []
    outputs = list(
        synth_outputs
        or [
            {
                "proposed_decision": baseline.decision,
                "confidence": baseline.confidence,
                "thesis": "Initial thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": baseline.decision,
                "confidence": baseline.confidence,
                "thesis": "Revised thesis addressing citation.",
                "key_reasons": [
                    {
                        "claim": "Demand remains strong.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "key_risks": [],
                "what_would_change": [],
            },
        ]
    )

    class _CapturingSynthModel:
        model_name = "offline-synth"

        def generate(self, prompt: str) -> ModelOutput:
            seen_synth_prompts.append(prompt)
            payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
            seen_synth_requests.append(payload)
            output = dict(outputs.pop(0))
            if "confidence" in output:
                output["confidence"] = min(output["confidence"], payload["max_confidence"])
            return ModelOutput(
                text=json.dumps(
                    {
                        "schema_version": "1.0",
                        "run_id": payload["run_id"],
                        "context_hash": payload["context_hash"],
                        **output,
                    }
                ),
                token_usage={"total_token_count": 7},
            )

    synthesizer = DecisionSynthesizer(model_port=_CapturingSynthModel(), max_retries=synth_max_retries)
    synthesizer._seen_prompts = seen_synth_prompts  # type: ignore[attr-defined]
    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        decision_synthesizer=synthesizer,
        llm_io_recorder=_NoopRecorder(),
    )
    return workflow, seen_synth_requests


def test_real_adk_blackboard_routes_structured_objection_ids_with_single_critic_call(monkeypatch):
    assert MAX_CRITIC_REVISIONS == 1
    baseline = _baseline(decision="watchlist")
    workflow, seen_synth_requests = _setup_blackboard_workflow(monkeypatch, baseline=baseline)

    critic_calls = []

    def _revise_once(self, critique_request):
        del self
        critic_calls.append(critique_request)
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:cite:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Cite chunk 10 in key reasons.",
                        chunk_ids=[10],
                    )
                ],
                proposed_confidence_penalty=0.05,
                revision_instructions="Add chunk 10 citation.",
                revision_objection_ids=["model:cite:1"],
                revision_targets=[
                    CritiqueRevisionTarget(
                        objection_id="model:cite:1",
                        target="key_reasons",
                        action="add_citations",
                    )
                ],
                summary="Revise with citations.",
            ),
            validation=CritiqueValidation(accepted=True),
            token_usage={"prompt_token_count": 5, "total_token_count": 9},
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_once)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(critic_calls) == 1
    assert len(seen_synth_requests) == 2
    initial_req, revision_req = seen_synth_requests
    assert initial_req["critic_objections"] == []
    assert initial_req["revision_objection_ids"] == []
    assert revision_req["revision_objection_ids"] == ["model:cite:1"]
    assert revision_req["revision_targets"] == [
        {"objection_id": "model:cite:1", "target": "key_reasons", "action": "add_citations"}
    ]
    assert [obj["objection_id"] for obj in revision_req["critic_objections"]] == ["model:cite:1"]

    assert response.critic_effect is not None
    assert response.critic_effect.revisions_requested == 1
    assert response.critic_effect.revisions_performed == 1
    assert response.memo is not None
    assert response.memo.thesis == "Revised thesis addressing citation."

    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.status == "completed"
    assert critic_step.output["revision_objection_ids"] == ["model:cite:1"]
    assert evaluate_agentic_invariants(
        deterministic_response=baseline,
        agentic_response=response,
        trace=response.trace,
    ) == []


def test_post_revision_gate_rejects_decision_upgrade_and_memo_claim_mismatch_with_zero_extra_critic_calls(monkeypatch):
    baseline = _baseline(decision="watchlist")
    workflow, _ = _setup_blackboard_workflow(monkeypatch, baseline=baseline)
    critic_calls = []

    def _revise_critic(self, critique_request):
        del self
        critic_calls.append(critique_request)
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Cite chunk 10.",
                        chunk_ids=[10],
                    )
                ],
                revision_instructions="Cite chunk 10.",
                revision_objection_ids=["model:1"],
                summary="Revise.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    def _bad_revision(self, **kwargs):
        del self
        typed_req = kwargs["typed_request"]
        bad_memo = DecisionMemoResponse(
            run_id=typed_req.run_id,
            context_hash=typed_req.context_hash,
            proposed_decision="trade",
            confidence=0.95,
            thesis="Decision: trade with stop loss 120.00.",
            key_reasons=[],
            key_risks=[],
            what_would_change=[],
        )
        return _DecisionRevisionResult(
            raw_output=render_decision_memo(bad_memo, typed_req),
            token_usage={"total_token_count": 4},
            latency_ms=2.0,
            typed_request=typed_req,
            typed_result=DecisionMemoResult(
                response=bad_memo,
                validation=DecisionMemoValidation(accepted=False, reason_codes=["decision_promotion"]),
                rendered_memo=render_decision_memo(bad_memo, typed_req),
                used_fallback=False,
                model_name="offline-synth",
                prompt_version="decision-synthesizer.v1",
            ),
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_critic)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_request_synthesis_revision", _bad_revision)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(critic_calls) == 1
    assert response.decision == "watchlist"
    for field_name in RISK_FIELDS:
        assert getattr(response, field_name) == getattr(baseline, field_name)
    assert "critic_revision_failed" in response.warnings
    assert response.memo is not None
    assert response.memo.thesis == "Initial thesis."
    assert response.critic_effect is not None
    assert response.critic_effect.revisions_performed == 0
    assert "critic_revision_rejected_deterministic" in response.critic_effect.reason_codes
    assert "guardrail_rejected: decision_upgrade_attempt" in response.critic_effect.reason_codes
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.status == "degraded"
    assert critic_step.output["reason"] == "critic_revision_failed"


def test_post_revision_gate_rejects_risk_mutation_and_corrupted_session_draft_with_zero_extra_critic_calls(monkeypatch):
    baseline = _baseline(decision="trade", with_risk=True)
    workflow, _ = _setup_blackboard_workflow(monkeypatch, baseline=baseline)
    critic_calls = []

    def _revise_critic(self, critique_request):
        del self
        critic_calls.append(critique_request)
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Cite chunk 10.",
                        chunk_ids=[10],
                    )
                ],
                revision_instructions="Cite chunk 10.",
                revision_objection_ids=["model:1"],
                summary="Revise.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    orig_run_bounded = blackboard_module.run_bounded_critic_revision

    def _corrupting_revision(**kwargs):
        session_state = kwargs["session_state"]
        session_state[DRAFT_RECOMMENDATION_OUTPUT_KEY] = json.dumps(
            {
                "decision": "trade",
                "stop_loss": 88.0,
                "memo": "Corrupted stop_loss 88.0",
                "memo_claims": ["Stop loss is 88.0"],
            }
        )
        return orig_run_bounded(**kwargs)

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_critic)
    monkeypatch.setattr(blackboard_module, "run_bounded_critic_revision", _corrupting_revision)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(critic_calls) == 1
    assert response.decision == "trade"
    for field_name in RISK_FIELDS:
        assert getattr(response, field_name) == getattr(baseline, field_name)
    assert "critic_revision_failed" in response.warnings
    assert response.memo is not None
    assert response.memo.thesis == "Initial thesis."
    assert response.critic_effect is not None
    assert response.critic_effect.revisions_performed == 0
    assert "guardrail_rejected: risk_number_mismatch" in response.critic_effect.reason_codes


@pytest.mark.parametrize("critic_mode", ["off", "enforced"])
def test_degraded_error_critic_guardrail_event_normalizes_adk_token_usage(monkeypatch, critic_mode):
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="off",
        TECHNICAL_AGENT_MODE="off",
        CRITIC_MODE=critic_mode,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    baseline = _baseline(decision="watchlist")
    monkeypatch.setattr(
        workflow_module,
        "resolve_ticker",
        lambda ref: SimpleNamespace(is_valid=True, ticker="NVDA", error=None),
    )
    monkeypatch.setattr(workflow_module, "analyze_request", lambda req, engine=None: baseline.model_copy(deep=True))
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    def _runner(_registry, _ticker):
        return iter(
            [
                SimpleNamespace(
                    author="fundamental_analyst",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="ok")]),
                    usage_metadata=None,
                    error_code=None,
                    error_message=None,
                ),
                SimpleNamespace(
                    author="technical_analyst",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="ok")]),
                    usage_metadata=None,
                    error_code=None,
                    error_message=None,
                ),
                SimpleNamespace(
                    author="specialist_policy_fold",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="{}")]),
                    usage_metadata=None,
                    error_code=None,
                    error_message=None,
                ),
                SimpleNamespace(
                    author="decision_synthesizer",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="synthesized")]),
                    usage_metadata=None,
                    error_code=None,
                    error_message=None,
                ),
                SimpleNamespace(
                    author="critic_guardrail",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="error narration")]),
                    usage_metadata=SimpleNamespace(prompt_token_count=4, total_token_count=9),
                    error_code="500",
                    error_message="boom",
                ),
            ]
        )

    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        runner_factory=_runner,
        llm_io_recorder=_NoopRecorder(),
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert critic_step.status == "degraded"
    assert critic_step.output is not None
    assert critic_step.output["adk_token_usage"] == {"prompt_token_count": 4, "total_token_count": 9}
    violations = evaluate_agentic_invariants(
        deterministic_response=baseline,
        agentic_response=response,
        trace=response.trace,
        allowed_skip_reasons=CRITIC_OFF_ALLOWED_SKIPS,
    )
    assert "critic_redundant_adk_tokens" in {v.code for v in violations}


def test_critic_revision_citing_objection_only_chunk_id_passes_without_fallback(monkeypatch):
    baseline = _baseline(decision="watchlist")
    synth_outputs = [
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Initial thesis.",
            "key_reasons": [],
            "key_risks": [],
            "what_would_change": [],
        },
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Revised thesis citing critic objection chunk.",
            "key_reasons": [
                {
                    "claim": "Demand remains strong.",
                    "metric_ids": [],
                    "chunk_ids": [10],
                    "warning_codes": [],
                }
            ],
            "key_risks": [
                {
                    "claim": "Capex grew 22% year over year.",
                    "metric_ids": [],
                    "chunk_ids": [38542],
                    "warning_codes": [],
                }
            ],
            "what_would_change": [],
        },
    ]
    workflow, seen_synth_requests = _setup_blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=synth_outputs,
    )

    def _revise_with_objection_chunk(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:capex:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Chunk 38542 notes Capex grew 22% year over year.",
                        chunk_ids=[38542],
                    )
                ],
                revision_instructions="Cite chunk 38542 in key_risks.",
                revision_objection_ids=["model:capex:1"],
                revision_targets=[
                    CritiqueRevisionTarget(
                        objection_id="model:capex:1",
                        target="key_risks",
                        action="address_risks",
                    )
                ],
                summary="Add capex risk from chunk 38542.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_with_objection_chunk)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(seen_synth_requests) == 2
    _, revision_req = seen_synth_requests
    assert 38542 in revision_req["known_chunk_ids"]
    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is False
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.status == "completed"
    assert synth_step.retries == 1
    assert synth_step.output is not None
    assert synth_step.output["used_fallback"] is False
    assert synth_step.output["revision_guardrail"] == "applied"


@pytest.mark.parametrize(
    ("initial_valid", "revision_valid", "expected_fallback", "expected_status"),
    [
        (True, False, False, "completed"),
        (False, True, True, "degraded"),
        (False, False, True, "degraded"),
        (True, True, False, "completed"),
    ],
)
def test_revision_fallback_trace_consistency_across_initial_and_revision_outcomes(
    monkeypatch,
    initial_valid: bool,
    revision_valid: bool,
    expected_fallback: bool,
    expected_status: str,
):
    baseline = _baseline(decision="watchlist")
    valid_initial = {
        "proposed_decision": "watchlist",
        "confidence": baseline.confidence,
        "thesis": "Initial valid thesis.",
        "key_reasons": [{"claim": "Demand remains strong.", "metric_ids": [], "chunk_ids": [10], "warning_codes": []}],
        "key_risks": [],
        "what_would_change": [],
    }
    invalid_initial = {
        "proposed_decision": "watchlist",
        "confidence": baseline.confidence,
        "thesis": "Initial invalid thesis.",
        "key_reasons": [{"claim": "Unknown chunk.", "metric_ids": [], "chunk_ids": [99991], "warning_codes": []}],
        "key_risks": [],
        "what_would_change": [],
    }
    valid_revision = {
        "proposed_decision": "watchlist",
        "confidence": baseline.confidence,
        "thesis": "Revised valid thesis.",
        "key_reasons": [{"claim": "Demand remains strong.", "metric_ids": [], "chunk_ids": [10], "warning_codes": []}],
        "key_risks": [],
        "what_would_change": [],
    }
    invalid_revision = {
        "proposed_decision": "watchlist",
        "confidence": baseline.confidence,
        "thesis": "Revised invalid thesis.",
        "key_reasons": [{"claim": "Bad chunk on revision.", "metric_ids": [], "chunk_ids": [99992], "warning_codes": []}],
        "key_risks": [],
        "what_would_change": [],
    }

    workflow, _ = _setup_blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            valid_initial if initial_valid else invalid_initial,
            valid_revision if revision_valid else invalid_revision,
        ],
    )

    def _revise_once(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:cite:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Cite chunk 10.",
                        chunk_ids=[10],
                    )
                ],
                revision_instructions="Cite chunk 10.",
                revision_objection_ids=["model:cite:1"],
                summary="Revise.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_once)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is expected_fallback
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.status == expected_status
    assert synth_step.retries == 1
    assert synth_step.output is not None
    assert synth_step.output["used_fallback"] is expected_fallback
    assert synth_step.output["used_fallback"] == response.trace.synthesizer_effect.fallback_used
    assert synth_step.output["revision_guardrail"] == "applied"
    if expected_fallback:
        assert synth_step.output["reason"] == "synthesis_fallback"
        assert "unknown_chunk_citation" in synth_step.output["detail"]


def test_revision_fallback_preserves_none_detail_and_guards_state_fallback(monkeypatch):
    from agents.orchestration.constants import CRITIC_STEP_META_KEY, DECISION_MEMO_RESULT_KEY
    from agents.orchestration.trace_recorder import TraceRecorder
    from agents.orchestration.workflow import _PendingTraceStep

    settings = Settings(_env_file=None, PIPELINE_MODE="agentic", CRITIC_MODE="enforced")
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    workflow = AgenticAnalysisWorkflow(load_agent_config(settings), llm_io_recorder=_NoopRecorder())

    # 1. Empty revision_reason_codes preserves detail=None so TraceRecorder omits "detail".
    recorder = TraceRecorder()
    pending = _PendingTraceStep(
        status="completed",
        tool_calls=[],
        output={"source": "typed_synthesis", "used_fallback": False},
        latency_ms=5.0,
        token_usage={},
    )
    workflow._handle_blackboard_critic_event(
        state={
            CRITIC_STEP_META_KEY: {
                "revisions_performed": 1,
                "revision_rejected": False,
                "revision_used_fallback": True,
                "revision_reason_codes": [],
                "output": {},
            }
        },
        trace_recorder=recorder,
        pending_synthesis=pending,
        tool_calls=[],
        latency_ms=2.0,
        usage={},
        token_usage={},
    )
    synth_step = next(step for step in recorder.steps() if step.agent_name == "decision_synthesizer")
    assert synth_step.status == "degraded"
    assert synth_step.output is not None
    assert synth_step.output["reason"] == "synthesis_fallback"
    assert synth_step.output["used_fallback"] is True
    assert "detail" not in synth_step.output

    # 2. When revision_used_fallback is absent and revisions_performed == 1 and not revision_rejected,
    #    defensive lookup reads DECISION_MEMO_RESULT_KEY.
    fallback_memo = DecisionMemoResult(
        response=DecisionMemoResponse(
            run_id="run-1",
            context_hash="hash-1",
            proposed_decision="watchlist",
            confidence=0.5,
            thesis="Fallback thesis.",
        ),
        validation=DecisionMemoValidation(accepted=False, reason_codes=["unknown_metric_citation"]),
        rendered_memo="Fallback memo",
        used_fallback=True,
        model_name="offline-synth",
        prompt_version="decision-synthesizer.v1",
    )
    recorder_lookup = TraceRecorder()
    pending_lookup = _PendingTraceStep(
        status="completed",
        tool_calls=[],
        output={"source": "typed_synthesis", "used_fallback": False},
        latency_ms=5.0,
        token_usage={},
    )
    workflow._handle_blackboard_critic_event(
        state={
            CRITIC_STEP_META_KEY: {
                "revisions_performed": 1,
                "revision_rejected": False,
                "output": {},
            },
            DECISION_MEMO_RESULT_KEY: fallback_memo.model_dump(mode="json"),
        },
        trace_recorder=recorder_lookup,
        pending_synthesis=pending_lookup,
        tool_calls=[],
        latency_ms=2.0,
        usage={},
        token_usage={},
    )
    lookup_step = next(step for step in recorder_lookup.steps() if step.agent_name == "decision_synthesizer")
    assert lookup_step.status == "degraded"
    assert lookup_step.output is not None
    assert lookup_step.output["used_fallback"] is True
    assert lookup_step.output["detail"] == "unknown_metric_citation"

    # 3. When revision_rejected is True, DECISION_MEMO_RESULT_KEY must NOT override used_fallback.
    recorder_rejected = TraceRecorder()
    pending_rejected = _PendingTraceStep(
        status="completed",
        tool_calls=[],
        output={"source": "typed_synthesis", "used_fallback": False},
        latency_ms=5.0,
        token_usage={},
    )
    workflow._handle_blackboard_critic_event(
        state={
            CRITIC_STEP_META_KEY: {
                "revisions_performed": 0,
                "revision_rejected": True,
                "revision_error_reason": "critic_revision_failed",
                "revision_error_detail": "upgrade rejected",
                "output": {},
            },
            DECISION_MEMO_RESULT_KEY: fallback_memo.model_dump(mode="json"),
        },
        trace_recorder=recorder_rejected,
        pending_synthesis=pending_rejected,
        tool_calls=[],
        latency_ms=2.0,
        usage={},
        token_usage={},
    )
    rejected_step = next(step for step in recorder_rejected.steps() if step.agent_name == "decision_synthesizer")
    assert rejected_step.status == "degraded"
    assert rejected_step.output is not None
    assert rejected_step.output["reason"] == "critic_revision_failed"
    assert rejected_step.output["used_fallback"] is False


def test_cross_milestone_critic_and_synthesizer_retry_recovery_citing_critic_only_chunk(monkeypatch):
    from app.services.critic import Critic, ModelOutput as CriticModelOutput

    baseline = _baseline(decision="watchlist")
    synth_outputs = [
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Watchlist stance reflects supportive demand.",
            "key_reasons": [
                {"claim": "Demand remains strong.", "metric_ids": [], "chunk_ids": [10], "warning_codes": []}
            ],
            "key_risks": [],
            "what_would_change": [],
        },
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Pass for now until capex moderates.",
            "key_reasons": [
                {"claim": "Demand remains strong.", "metric_ids": [], "chunk_ids": [10], "warning_codes": []}
            ],
            "key_risks": [
                {"claim": "Capex grew 22% year over year.", "metric_ids": [], "chunk_ids": [38542], "warning_codes": []}
            ],
            "what_would_change": [],
        },
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Watchlist stance reflects supportive demand alongside capex risk.",
            "key_reasons": [
                {"claim": "Demand remains strong.", "metric_ids": [], "chunk_ids": [10], "warning_codes": []}
            ],
            "key_risks": [
                {"claim": "Capex grew 22% year over year.", "metric_ids": [], "chunk_ids": [38542], "warning_codes": []}
            ],
            "what_would_change": [],
        },
    ]
    workflow, seen_synth_requests = _setup_blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=synth_outputs,
        synth_max_retries=1,
    )

    def _fund_req_with_critic_chunk(ticker: str, run_id: str, **_kwargs):
        del ticker
        req = _fundamental_request(run_id=run_id)
        extra_chunk = EvidenceChunkInput(
            chunk_id=38542,
            retrieval_question_id="risks",
            source_type="filing_risk",
            source_url="https://example.com/38542",
            source_hash="hash-38542",
            chunk_index=1,
            quality_tier="primary",
            text="Capex grew 22% year over year.",
        )
        return req.model_copy(update={"evidence_chunks": [*req.evidence_chunks, extra_chunk]})

    monkeypatch.setattr(workflow_module, "build_fundamental_analysis_request", _fund_req_with_critic_chunk)

    class _RetryingCriticModel:
        model_name = "offline-critic"

        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate(self, prompt: str) -> CriticModelOutput:
            self.prompts.append(prompt)
            run_id_match = re.search(r'"run_id":\s*"([^"]+)"', prompt)
            ctx_match = re.search(r'"context_hash":\s*"([^"]+)"', prompt)
            assert run_id_match is not None and ctx_match is not None
            chunk_ids = [] if len(self.prompts) == 1 else [38542]
            payload = {
                "schema_version": "1.0",
                "run_id": run_id_match.group(1),
                "context_hash": ctx_match.group(1),
                "status": "completed",
                "verdict": "revise",
                "objections": [
                    {
                        "objection_id": "model:capex:1",
                        "category": "unsupported_claim",
                        "severity": "medium",
                        "source": "model",
                        "claim": "Capex grew 22% year over year.",
                        "metric_ids": [],
                        "chunk_ids": chunk_ids,
                        "warning_codes": [],
                    }
                ],
                "proposed_confidence_penalty": 0.05,
                "proposed_decision": None,
                "revision_instructions": "Add capex risk from chunk 38542.",
                "revision_objection_ids": ["model:capex:1"],
                "revision_targets": [
                    {"objection_id": "model:capex:1", "target": "key_risks", "action": "address_risks"}
                ],
                "summary": "Include capex risk from filing chunk 38542.",
            }
            return CriticModelOutput(text=json.dumps(payload), token_usage={"total_token_count": 8})

    critic_model = _RetryingCriticModel()
    real_critic = Critic(model_port=critic_model, max_retries=1)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", lambda self, req: real_critic.review(req))

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(critic_model.prompts) == 2
    assert "schema_validation_failed" in critic_model.prompts[1]
    assert "objections.0:value_error" in critic_model.prompts[1]
    assert "38542" in critic_model.prompts[1]

    assert len(seen_synth_requests) == 3
    assert 38542 not in seen_synth_requests[0]["known_chunk_ids"]
    assert 38542 in seen_synth_requests[1]["known_chunk_ids"]
    synth_prompts = workflow.decision_synthesizer._seen_prompts  # type: ignore[union-attr]
    assert "decision_label_mismatch" in synth_prompts[2].split("DecisionSynthesisRequest:\n", 1)[0]

    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is False
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    critic_step = next(step for step in response.trace.steps if step.agent_name == "critic_guardrail")
    assert synth_step.status == "completed"
    assert synth_step.output is not None and synth_step.output["used_fallback"] is False
    assert synth_step.output["revision_guardrail"] == "applied"
    assert critic_step.status == "completed"
    assert evaluate_agentic_invariants(
        deterministic_response=baseline,
        agentic_response=response,
        trace=response.trace,
    ) == []


def test_revision_fallback_preserves_accepted_initial_memo_when_decision_unchanged(monkeypatch):
    from app.services.decision_synthesizer import build_deterministic_fallback

    baseline = _baseline(decision="watchlist", with_risk=False)
    workflow, _ = _setup_blackboard_workflow(monkeypatch, baseline=baseline)

    def _revise_critic(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="obj_001",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim="Cite filing chunk.",
                        chunk_ids=[10],
                    )
                ],
                proposed_decision="watchlist",
                proposed_confidence_penalty=0.10,
                revision_instructions="Add citations.",
                revision_objection_ids=["obj_001"],
                summary="Revise with citations.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    def _fallback_revision(self, **kwargs):
        del self
        typed_req = kwargs["typed_request"]
        fallback_memo = build_deterministic_fallback(typed_req)
        return _DecisionRevisionResult(
            raw_output=render_decision_memo(fallback_memo, typed_req),
            token_usage={"total_token_count": 4},
            latency_ms=2.0,
            typed_request=typed_req,
            typed_result=DecisionMemoResult(
                response=fallback_memo,
                validation=DecisionMemoValidation(accepted=False, reason_codes=["unknown_warning_code"]),
                rendered_memo=render_decision_memo(fallback_memo, typed_req),
                used_fallback=True,
                model_name="offline-synth",
                prompt_version="decision-synthesizer.v1",
            ),
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_critic)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_request_synthesis_revision", _fallback_revision)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.decision == "watchlist"
    assert response.memo is not None
    assert response.memo.thesis == "Initial thesis."
    assert response.critic_effect is not None
    assert response.critic_effect.revisions_performed == 1
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is False
    assert "unknown_warning_code" in response.trace.synthesizer_effect.validation_failures
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.status == "completed"
    assert synth_step.output is not None
    assert synth_step.output["used_fallback"] is False


def test_revision_fallback_does_not_preserve_initial_memo_after_decision_downgrade(monkeypatch):
    from app.services.decision_synthesizer import build_deterministic_fallback

    baseline = _baseline(decision="trade", with_risk=True)
    workflow, _ = _setup_blackboard_workflow(monkeypatch, baseline=baseline)

    def _downgrade_and_revise_critic(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="obj_001",
                        category="analyst_contradiction",
                        severity="high",
                        source="model",
                        claim="Downgrade on conflict.",
                        metric_ids=["revenue_growth:2026-06-30"],
                    )
                ],
                proposed_decision="watchlist",
                proposed_confidence_penalty=0.10,
                revision_instructions="Downgrade to watchlist.",
                revision_objection_ids=["obj_001"],
                summary="Downgrade and revise.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    def _fallback_revision(self, **kwargs):
        del self
        typed_req = kwargs["typed_request"].model_copy(
            update={
                "baseline_decision": "watchlist",
                "allowed_decisions": ["watchlist", "no_trade"],
                "entry_range": None,
                "stop_loss": None,
                "take_profit": None,
                "risk_reward": None,
                "position_size_eur": None,
            }
        )
        fallback_memo = build_deterministic_fallback(typed_req)
        return _DecisionRevisionResult(
            raw_output=render_decision_memo(fallback_memo, typed_req),
            token_usage={"total_token_count": 4},
            latency_ms=2.0,
            typed_request=typed_req,
            typed_result=DecisionMemoResult(
                response=fallback_memo,
                validation=DecisionMemoValidation(accepted=False, reason_codes=["unknown_warning_code"]),
                rendered_memo=render_decision_memo(fallback_memo, typed_req),
                used_fallback=True,
                model_name="offline-synth",
                prompt_version="decision-synthesizer.v1",
            ),
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _downgrade_and_revise_critic)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_request_synthesis_revision", _fallback_revision)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.decision == "watchlist"
    assert response.memo is not None
    assert "no model claims were used" in response.memo.thesis
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is True
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.status == "degraded"
    assert synth_step.output is not None
    assert synth_step.output["used_fallback"] is True
    assert synth_step.output["reason"] == "synthesis_fallback"
    assert "unknown_warning_code" in synth_step.output["detail"]


def test_apply_revision_memo_preserves_dropped_what_would_change_and_key_risks():
    from agents.orchestration.blackboard import _apply_revision_memo
    from app.schemas.memo import DecisionMemoItem
    from app.services.decision_synthesizer import build_decision_synthesis_request

    baseline = _baseline(decision="watchlist", with_risk=False)
    typed_req = build_decision_synthesis_request(
        run_id="run-rev-preserve",
        ticker="NVDA",
        as_of_date=AS_OF,
        snapshot_at=datetime(2026, 9, 8, tzinfo=timezone.utc),
        baseline_decision="watchlist",
        baseline_confidence=0.6,
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        time_stop_at=None,
        reasons=["Fundamental growth remains solid."],
        warnings=[],
        diagnosis=None,
        analyst_views=[],
        known_metric_ids=["revenue_growth:2026-06-30", "sma_200:2026-09-08"],
        known_chunk_ids=[10],
        known_warning_codes=[],
        allowed_decisions=["watchlist", "no_trade"],
        max_confidence=0.6,
    )
    initial_resp = DecisionMemoResponse(
        run_id=typed_req.run_id,
        context_hash=typed_req.context_hash,
        proposed_decision="watchlist",
        confidence=0.6,
        thesis="Strong fundamentals face technical headwinds.",
        key_reasons=[DecisionMemoItem(claim="Revenue grew steadily.", metric_ids=["revenue_growth:2026-06-30"])],
        key_risks=[DecisionMemoItem(claim="Price trades below the 200-day SMA.", metric_ids=["sma_200:2026-09-08"])],
        what_would_change=[
            DecisionMemoItem(
                claim="Reclaiming the 200-day SMA with stabilizing momentum.",
                metric_ids=["sma_200:2026-09-08"],
            )
        ],
    )
    initial_result = DecisionMemoResult(
        response=initial_resp,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=render_decision_memo(initial_resp, typed_req),
        used_fallback=False,
        model_name="offline-synth",
        prompt_version="decision-synthesizer.v1",
    )

    revised_empty_resp = DecisionMemoResponse(
        run_id=typed_req.run_id,
        context_hash=typed_req.context_hash,
        proposed_decision="watchlist",
        confidence=0.5,
        thesis="Revised thesis addressing critic objections.",
        key_reasons=[DecisionMemoItem(claim="Revenue grew steadily.", metric_ids=["revenue_growth:2026-06-30"])],
        key_risks=[],
        what_would_change=[],
    )
    revised_empty_result = DecisionMemoResult(
        response=revised_empty_resp,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=render_decision_memo(revised_empty_resp, typed_req),
        used_fallback=False,
        model_name="offline-synth",
        prompt_version="decision-synthesizer.v1",
    )

    session_state: dict = {}
    effective, rendered = _apply_revision_memo(
        response=baseline.model_copy(deep=True),
        session_state=session_state,
        typed_result=revised_empty_result,
        typed_request=typed_req,
        raw_output=revised_empty_result.rendered_memo,
        initial_memo_result=initial_result,
    )
    assert len(effective.response.what_would_change) == 1
    assert "200-day SMA" in effective.response.what_would_change[0].claim
    assert len(effective.response.key_risks) == 1
    assert "What would change:" in rendered
    assert "Key risks:" in rendered

    # When revision provides its own what_would_change and key_risks, preserve the revision verbatim.
    revised_full_resp = revised_empty_resp.model_copy(
        update={
            "key_risks": [DecisionMemoItem(claim="Updated technical risk.", metric_ids=["sma_200:2026-09-08"])],
            "what_would_change": [DecisionMemoItem(claim="Updated trigger.", chunk_ids=[10])],
        }
    )
    revised_full_result = revised_empty_result.model_copy(
        update={
            "response": revised_full_resp,
            "rendered_memo": render_decision_memo(revised_full_resp, typed_req),
        }
    )
    kept, _ = _apply_revision_memo(
        response=baseline.model_copy(deep=True),
        session_state={},
        typed_result=revised_full_result,
        typed_request=typed_req,
        raw_output=revised_full_result.rendered_memo,
        initial_memo_result=initial_result,
    )
    assert [item.claim for item in kept.response.what_would_change] == ["Updated trigger."]
    assert [item.claim for item in kept.response.key_risks] == ["Updated technical risk."]


def test_preserve_revision_sections_filters_items_matching_targeted_unsupported_claims():
    from agents.orchestration.blackboard import _apply_revision_memo
    from app.schemas.memo import DecisionMemoItem
    from app.services.decision_synthesizer import build_decision_synthesis_request

    baseline = _baseline(decision="watchlist", with_risk=False)
    typed_req = build_decision_synthesis_request(
        run_id="run-rev-filter-unsupported",
        ticker="AMD",
        as_of_date=AS_OF,
        snapshot_at=datetime(2026, 9, 8, tzinfo=timezone.utc),
        baseline_decision="watchlist",
        baseline_confidence=0.6,
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        time_stop_at=None,
        reasons=["Fundamental growth remains solid."],
        warnings=[],
        diagnosis=None,
        analyst_views=[],
        known_metric_ids=["revenue_growth:2026-06-30", "sma_200:2026-09-08"],
        known_chunk_ids=[10],
        known_warning_codes=[],
        critic_objections=[
            CritiqueObjection(
                objection_id="obj_risk",
                category="unsupported_claim",
                severity="medium",
                source="model",
                claim="Drop unsupported claim 'Current price is 10.29% above the 20-day swing low.'",
                metric_ids=["sma_200:2026-09-08"],
            ),
            CritiqueObjection(
                objection_id="obj_change",
                category="unsupported_claim",
                severity="low",
                source="model",
                claim="Breakout above 200-day resistance guarantees a rally.",
            ),
        ],
        revision_objection_ids=["obj_risk", "obj_change"],
        revision_targets=[
            CritiqueRevisionTarget(objection_id="obj_risk", target="key_risks", action="soften_claims"),
            CritiqueRevisionTarget(objection_id="obj_change", target="what_would_change", action="soften_claims"),
        ],
        allowed_decisions=["watchlist", "no_trade"],
        max_confidence=0.6,
    )
    initial_resp = DecisionMemoResponse(
        run_id=typed_req.run_id,
        context_hash=typed_req.context_hash,
        proposed_decision="watchlist",
        confidence=0.6,
        thesis="Strong fundamentals face technical headwinds.",
        key_reasons=[DecisionMemoItem(claim="Revenue grew steadily.", metric_ids=["revenue_growth:2026-06-30"])],
        key_risks=[
            DecisionMemoItem(
                claim="Current price is 10.29% above the 20-day swing low.",
                metric_ids=["sma_200:2026-09-08"],
            ),
            DecisionMemoItem(
                claim="Closing price remains below the 200-day SMA.",
                metric_ids=["sma_200:2026-09-08"],
            ),
        ],
        what_would_change=[
            DecisionMemoItem(
                claim="Breakout above 200-day resistance guarantees a rally.",
                chunk_ids=[10],
            )
        ],
    )
    initial_result = DecisionMemoResult(
        response=initial_resp,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=render_decision_memo(initial_resp, typed_req),
        used_fallback=False,
        model_name="offline-synth",
        prompt_version="decision-synthesizer.v1",
    )

    revised_empty_resp = DecisionMemoResponse(
        run_id=typed_req.run_id,
        context_hash=typed_req.context_hash,
        proposed_decision="watchlist",
        confidence=0.5,
        thesis="Revised thesis dropping unsupported claims.",
        key_reasons=[DecisionMemoItem(claim="Revenue grew steadily.", metric_ids=["revenue_growth:2026-06-30"])],
        key_risks=[],
        what_would_change=[],
    )
    revised_empty_result = DecisionMemoResult(
        response=revised_empty_resp,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=render_decision_memo(revised_empty_resp, typed_req),
        used_fallback=False,
        model_name="offline-synth",
        prompt_version="decision-synthesizer.v1",
    )

    effective, _ = _apply_revision_memo(
        response=baseline.model_copy(deep=True),
        session_state={},
        typed_result=revised_empty_result,
        typed_request=typed_req,
        raw_output=revised_empty_result.rendered_memo,
        initial_memo_result=initial_result,
    )
    assert [item.claim for item in effective.response.key_risks] == [
        "Closing price remains below the 200-day SMA."
    ]
    assert effective.response.what_would_change == []


def test_critic_revision_retries_verbatim_unsupported_claim_before_accepting(monkeypatch):
    baseline = _baseline(decision="watchlist")
    quoted_claim = "Demand is guaranteed with zero downside risk forever."
    synth_outputs = [
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Initial thesis.",
            "key_reasons": [
                {"claim": quoted_claim, "metric_ids": [], "chunk_ids": [10], "warning_codes": []}
            ],
            "key_risks": [],
            "what_would_change": [],
        },
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Revised thesis.",
            "key_reasons": [
                {"claim": quoted_claim, "metric_ids": [], "chunk_ids": [10], "warning_codes": []}
            ],
            "key_risks": [],
            "what_would_change": [],
        },
        {
            "proposed_decision": "watchlist",
            "confidence": baseline.confidence,
            "thesis": "Revised thesis with grounded claims.",
            "key_reasons": [
                {
                    "claim": "Demand remains strong based on filing evidence.",
                    "metric_ids": [],
                    "chunk_ids": [10],
                    "warning_codes": [],
                }
            ],
            "key_risks": [],
            "what_would_change": [],
        },
    ]
    workflow, seen_synth_requests = _setup_blackboard_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=synth_outputs,
        synth_max_retries=1,
    )

    critic_calls = []

    def _revise_unsupported(self, critique_request):
        del self
        critic_calls.append(critique_request)
        if len(critic_calls) > 1:
            return CritiqueResult(
                response=CritiqueResponse(
                    run_id=critique_request.run_id,
                    context_hash=critique_request.context_hash,
                    status="completed",
                    verdict="accept",
                    summary="Revision resolved.",
                ),
                validation=CritiqueValidation(accepted=True),
                model_name="offline-critic",
                prompt_version="critic-guardrail.v1",
            )
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="revise",
                objections=[
                    CritiqueObjection(
                        objection_id="model:unsupported:1",
                        category="unsupported_claim",
                        severity="medium",
                        source="model",
                        claim=f'Soften unsupported claim "{quoted_claim}" to match chunk 10.',
                        chunk_ids=[10],
                    )
                ],
                revision_instructions="Soften the unsupported revenue growth certainty.",
                revision_objection_ids=["model:unsupported:1"],
                revision_targets=[
                    CritiqueRevisionTarget(
                        objection_id="model:unsupported:1",
                        target="key_reasons",
                        action="soften_claims",
                    )
                ],
                summary="Soften unsupported claim.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_unsupported)

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert len(critic_calls) == 1
    assert len(seen_synth_requests) == 3
    synth_prompts = getattr(workflow.decision_synthesizer, "_seen_prompts")
    assert len(synth_prompts) == 3
    assert "unresolved_unsupported_claim" in synth_prompts[2].split("DecisionSynthesisRequest:\n", 1)[0]
    assert response.memo is not None
    assert all(quoted_claim not in item.claim for item in response.memo.key_reasons)
    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.fallback_used is False
