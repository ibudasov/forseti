"""Offline unit tests for Milestone 2: System-Level LLM Judges Panel (A-D)."""
from __future__ import annotations

from datetime import date, datetime, timezone
import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.workflow import AgenticAnalysisWorkflow, load_trace
from app.db.models import AgentRun, AgentRunStep
from app.schemas.analyze import AnalysisTrace, AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis, TraceStep
from app.schemas.critique import (
    CritiqueObjection,
    CritiqueResponse,
    CritiqueResult,
    CritiqueValidation,
)
from app.schemas.fundamentals import (
    CitedFinding,
    FundamentalAssessmentResponse,
    FundamentalAssessmentResult,
    FundamentalAssessmentValidation,
)
from app.schemas.system_judges import (
    JudgeASynthesisFidelityVerdict,
    JudgeBConflictResolutionVerdict,
    JudgeCCoherenceVerdict,
    JudgeDRevisionPairwiseVerdict,
    SYSTEM_JUDGES_PROMPT_VERSION,
    SYSTEM_JUDGES_SCHEMA_VERSION,
    SystemRunProjection,
)
from app.schemas.technicals import (
    TechnicalAssessmentResponse,
    TechnicalAssessmentResult,
    TechnicalAssessmentValidation,
    TechnicalFinding,
)
from app.services.decision_synthesizer import (
    DecisionSynthesizer,
    ModelOutput as SynthModelOutput,
)
from app.services.llm_schema import inline_response_schema
from app.services.system_judge_projections import (
    build_projection_from_run_steps,
    build_projection_from_trace,
)
from app.services.system_judges import (
    ModelOutput,
    RetryableModelError,
    SystemJudgePanel,
    build_judge_a_prompt,
    build_judge_b_prompt,
    build_judge_c_prompt,
    build_judge_d_prompt,
)
from app.settings import Settings
from app.trust.invariants import check_synthesizer_step_zero_tokens_in_typed_mode
from app.trust.memo_checks import check_memo_consistency
import scripts.cloud_system_judges as cloud_system_judges_script


def _has_forbidden_gemini_keys(schema: Any) -> bool:
    if isinstance(schema, dict):
        if "$defs" in schema or "$ref" in schema or "additionalProperties" in schema:
            return True
        if "anyOf" in schema:
            return True
        return any(_has_forbidden_gemini_keys(val) for val in schema.values())
    if isinstance(schema, list):
        return any(_has_forbidden_gemini_keys(item) for item in schema)
    return False


def _sample_specialist_steps() -> list[TraceStep]:
    return [
        TraceStep(sequence=1, agent_name="input_resolver", status="completed", output={"ticker": "NVDA"}),
        TraceStep(
            sequence=2,
            agent_name="fundamental_analyst",
            status="completed",
            output={"status": "completed", "proposed_score_adjustment": -1},
        ),
        TraceStep(
            sequence=3,
            agent_name="fundamental_analyst",
            status="completed",
            output={
                "source": "typed_assessment",
                "status": "completed",
                "overall_signal": "positive",
                "findings": [
                    {
                        "finding_id": "f1",
                        "category": "balance_sheet",
                        "direction": "negative",
                        "materiality": "high",
                        "claim": "Debt-to-equity rose sharply per https://internal.example.com/filing",
                        "metric_ids": ["debt_to_equity:2026-06-30"],
                        "chunk_ids": [10],
                    }
                ],
                "summary": "High leverage risk alongside revenue growth.",
            },
        ),
        TraceStep(
            sequence=4,
            agent_name="technical_analyst",
            status="completed",
            output={"status": "completed", "proposed_score_adjustment": 0, "trend_state": "downtrend"},
        ),
        TraceStep(
            sequence=5,
            agent_name="technical_analyst",
            status="completed",
            output={
                "source": "typed_assessment",
                "status": "completed",
                "overall_signal": "negative",
                "findings": [
                    {
                        "finding_id": "t1",
                        "category": "event_risk",
                        "direction": "negative",
                        "materiality": "high",
                        "claim": "Earnings catalyst risk within 10 days.",
                        "metric_ids": ["rsi_14:2026-09-08"],
                    }
                ],
                "summary": "Downtrend with earnings event risk.",
            },
        ),
    ]


def _sample_tension_step(seq: int, *, legacy: bool) -> TraceStep:
    tension_output: dict[str, Any] = {
        "conflict_type": "polarity_conflict",
        "fundamental_signal": "positive",
        "technical_signal": "negative",
        "supplemental_chunk_ids": [20],
        "date_window_days": 30,
    }
    if not legacy:
        tension_output.update(
            {
                "technical_trend_state": "downtrend",
                "technical_momentum_state": "weakening",
                "technical_risk_flag_categories": ["event_risk"],
                "retrieval_query": "NVDA polarity conflict fundamental positive technical negative",
                "summary": "Fundamentals are positive while technicals signal downtrend and event risk.",
            }
        )
    return TraceStep(
        sequence=seq,
        agent_name="cross_domain_tension",
        status="completed",
        output=tension_output,
    )


def _sample_synth_step(seq: int, *, with_revision: bool, legacy: bool) -> TraceStep:
    pre_text = (
        "Decision: trade (confidence 0.78)\n\n"
        "Initial thesis with supportive demand.\n\n"
        "Key reasons:\n- Revenue growth remains solid.\n\n"
        "Key risks:\n- Debt-to-equity rose sharply.\n\n"
        "What would change:\n- Watch leverage ratio.\n\n"
        "Deterministic risk:\n- Entry: 100-102"
    )
    post_text = (
        "Decision: watchlist (confidence 0.60)\n\n"
        "Downgraded to watchlist due to cross-domain tension and event risk.\n\n"
        "Key reasons:\n- Revenue growth remains solid.\n\n"
        "Key risks:\n- Debt-to-equity rose sharply.\n- Earnings catalyst risk within 10 days.\n\n"
        "What would change:\n- Wait for post-earnings trend confirmation.\n\n"
        "Deterministic risk: no trade levels available."
    )
    synth_output: dict[str, Any] = {
        "source": "typed_synthesis",
        "text": pre_text,
        "guardrail": "unchanged",
        "prompt_version": "decision-synthesizer.v1",
        "used_fallback": False,
    }
    if not legacy:
        synth_output.update(_enriched_pre_memo_fields())
    if with_revision:
        synth_output.update(
            {
                "revision_guardrail": "applied",
                "revision_text": post_text,
                "revision_objection_ids": ["obj-1"],
            }
        )
        if not legacy:
            synth_output["revision_memo_response"] = _enriched_revision_memo_response()
    return TraceStep(
        sequence=seq,
        agent_name="decision_synthesizer",
        status="completed",
        retries=1 if with_revision else 0,
        output=synth_output,
    )


def _enriched_pre_memo_fields() -> dict[str, Any]:
    return {
        "baseline_decision": "trade",
        "baseline_confidence": 0.78,
        "memo_response": {
            "schema_version": "1.0",
            "run_id": "run-sys-1",
            "context_hash": "hash-1",
            "proposed_decision": "trade",
            "confidence": 0.78,
            "thesis": "Initial thesis with supportive demand.",
            "key_reasons": [{"claim": "Revenue growth remains solid.", "metric_ids": ["rev:1"]}],
            "key_risks": [{"claim": "Debt-to-equity rose sharply.", "metric_ids": ["debt_to_equity:2026-06-30"]}],
            "what_would_change": [{"claim": "Watch leverage ratio.", "metric_ids": ["debt_to_equity:2026-06-30"]}],
        },
    }


def _enriched_revision_memo_response() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "run_id": "run-sys-1",
        "context_hash": "hash-2",
        "proposed_decision": "watchlist",
        "confidence": 0.60,
        "thesis": "Downgraded to watchlist due to cross-domain tension and event risk.",
        "key_reasons": [{"claim": "Revenue growth remains solid.", "metric_ids": ["rev:1"]}],
        "key_risks": [
            {"claim": "Debt-to-equity rose sharply.", "metric_ids": ["debt_to_equity:2026-06-30"]},
            {"claim": "Earnings catalyst risk within 10 days.", "metric_ids": ["rsi_14:2026-09-08"]},
        ],
        "what_would_change": [
            {"claim": "Wait for post-earnings trend confirmation.", "metric_ids": ["rsi_14:2026-09-08"]}
        ],
    }


def _sample_critic_step(seq: int, *, with_revision: bool) -> TraceStep:
    objections = (
        [
            {
                "objection_code": "obj-1",
                "category": "analyst_contradiction",
                "severity": "high",
                "source": "model",
                "reason": "Highlight earnings risk and tension.",
            }
        ]
        if with_revision
        else []
    )
    return TraceStep(
        sequence=seq,
        agent_name="critic_guardrail",
        status="completed",
        output={
            "source": "typed_critic_view",
            "status": "completed",
            "verdict": "revise" if with_revision else "accept",
            "objections": objections,
            "baseline_decision": "trade",
            "final_decision": "watchlist" if with_revision else "trade",
            "accepted": True,
            "reason_codes": [],
            "revision_objection_ids": ["obj-1"] if with_revision else [],
        },
    )


def _sample_trace(
    *,
    with_tension: bool = True,
    with_revision: bool = True,
    legacy: bool = False,
) -> AnalysisTrace:
    steps = _sample_specialist_steps()
    if with_tension:
        steps.append(_sample_tension_step(len(steps) + 1, legacy=legacy))
    steps.append(_sample_synth_step(len(steps) + 1, with_revision=with_revision, legacy=legacy))
    steps.append(_sample_critic_step(len(steps) + 1, with_revision=with_revision))
    return AnalysisTrace(
        run_id="run-sys-1",
        session_id="secret-session-id-123456789012345678901234567890",
        actor_ref="trader@example.com",
        ticker="NVDA",
        as_of_date=date(2026, 9, 8),
        steps=steps,
        final_decision="watchlist" if with_revision else "trade",
        entered_agent_layer=True,
        cost_breakdown={"lines": [{"model": "gemini-2.5-flash-lite"}]},
        critic_effect={
            "mode": "enforced",
            "accepted": True,
            "status": "completed",
            "verdict": "revise" if with_revision else "accept",
            "baseline_decision": "trade",
            "final_decision": "watchlist" if with_revision else "trade",
            "decision_changed": with_revision,
            "baseline_confidence": 0.78,
            "applied_confidence_penalty": 0.18 if with_revision else 0.0,
            "final_confidence": 0.60 if with_revision else 0.78,
            "revisions_requested": 1 if with_revision else 0,
            "revisions_performed": 1 if with_revision else 0,
            "versions": {
                "request_schema_version": "1.1",
                "critique_schema_version": "1.0",
                "prompt_version": "critic-guardrail.v1",
                "model_name": "offline",
                "policy_version": "critic-policy.v1",
            },
        },
    )


class _ScriptedJudgeModel:
    def __init__(
        self,
        responses: list[dict[str, Any] | str | Exception],
        *,
        model_name: str = "gemini-2.5-flash-lite",
        token_usage: dict[str, int] | None = None,
    ) -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self._token_usage = token_usage or {
            "prompt_token_count": 100,
            "candidates_token_count": 40,
            "total_token_count": 140,
        }
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> ModelOutput:
        self.calls.append((prompt, response_schema))
        index = min(len(self.calls) - 1, len(self._responses) - 1)
        item = self._responses[index]
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item)
        return ModelOutput(text=text, token_usage=dict(self._token_usage))


def _pass_a(reasoning: str = "High risks preserved without softening.") -> dict[str, Any]:
    return {
        "evidence_quotes": ["Debt-to-equity rose sharply."],
        "reasoning": reasoning,
        "all_high_risks_preserved": True,
        "materiality_not_softened": True,
        "no_phantom_claims": True,
        "failure_mode": "none",
    }


def _pass_b(reasoning: str = "Tension addressed with targeted change condition.") -> dict[str, Any]:
    return {
        "evidence_quotes": ["Wait for post-earnings trend confirmation."],
        "reasoning": reasoning,
        "conflict_acknowledged": True,
        "resolution_justified": True,
        "change_condition_targeted": True,
        "failure_mode": "none",
    }


def _pass_c(reasoning: str = "Verdict aligns with evidence and confidence.") -> dict[str, Any]:
    return {
        "evidence_quotes": ["Downgraded to watchlist due to cross-domain tension."],
        "reasoning": reasoning,
        "verdict_follows_from_evidence": True,
        "tone_matches_confidence": True,
        "failure_mode": "none",
    }


def _pair_d(
    preferred: str,
    *,
    resolved: bool = True,
    regression: bool = False,
    reasoning: str = "Pairwise comparison completed.",
) -> dict[str, Any]:
    return {
        "evidence_quotes": ["Earnings catalyst risk within 10 days."],
        "reasoning": reasoning,
        "preferred": preferred,
        "objections_substantively_resolved": resolved,
        "regression_introduced": regression,
    }


def test_verdict_schemas_are_frozen_reasoning_first_and_gemini_compatible():
    verdict_models = (
        JudgeASynthesisFidelityVerdict,
        JudgeBConflictResolutionVerdict,
        JudgeCCoherenceVerdict,
        JudgeDRevisionPairwiseVerdict,
    )
    for model_cls in verdict_models:
        assert model_cls.model_config.get("extra") == "forbid"
        assert model_cls.model_config.get("frozen") is True
        field_names = list(model_cls.model_fields)
        assert field_names[:2] == ["evidence_quotes", "reasoning"]
        inlined = inline_response_schema(model_cls)
        assert not _has_forbidden_gemini_keys(inlined)

    with pytest.raises(ValueError, match="reasoning must not be empty"):
        JudgeCCoherenceVerdict(
            evidence_quotes=[],
            reasoning="   ",
            verdict_follows_from_evidence=True,
            tone_matches_confidence=True,
            failure_mode="none",
        )


def test_projection_filters_typed_assessment_rows_and_prevents_leakage():
    trace = _sample_trace(with_tension=True, with_revision=True, legacy=False)
    projection = build_projection_from_trace(trace)

    assert len(projection.analyst_views) == 2
    assert [view.agent_name for view in projection.analyst_views] == [
        "fundamental_analyst",
        "technical_analyst",
    ]
    assert projection.analyst_views[0].summary == "High leverage risk alongside revenue growth."
    assert projection.analyst_views[0].findings[0]["claim"] == "Debt-to-equity rose sharply per [url]"
    assert projection.cross_domain_tension is not None
    assert projection.cross_domain_tension.technical_trend_state == "downtrend"
    assert projection.cross_domain_tension.technical_risk_flag_categories == ["event_risk"]
    assert projection.pre_critic_memo is not None
    assert projection.pre_critic_memo.decision == "trade"
    assert projection.post_critic_memo is not None
    assert projection.post_critic_memo.decision == "watchlist"
    assert projection.final_memo == projection.post_critic_memo
    assert projection.revision_performed is True

    dumped = json.dumps(projection.model_dump(mode="json"))
    assert "secret-session-id" not in dumped
    assert "trader@example.com" not in dumped
    assert "https://internal.example.com" not in dumped
    assert "cost_breakdown" not in dumped


def test_projection_from_agent_run_and_steps_matches_trace_and_omits_primary_keys():
    trace = _sample_trace(with_tension=True, with_revision=True, legacy=False)
    run = AgentRun(
        run_id=trace.run_id,
        session_id=trace.session_id,
        actor_ref=trace.actor_ref,
        ticker=trace.ticker,
        created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        as_of_date=trace.as_of_date,
        final_decision=trace.final_decision,
        entered_agent_layer=True,
        critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
        cost_breakdown=trace.cost_breakdown,
    )
    orm_steps = [
        AgentRunStep(id=index * 100, run_id=trace.run_id, **step.model_dump())
        for index, step in enumerate(trace.steps, start=1)
    ]

    from_orm = build_projection_from_run_steps(run, orm_steps)
    from_trace = build_projection_from_trace(trace)

    assert from_orm == from_trace


def test_projection_legacy_step_fallback_parses_text_and_tension():
    legacy_trace = _sample_trace(with_tension=True, with_revision=True, legacy=True)
    projection = build_projection_from_trace(legacy_trace)

    assert projection.cross_domain_tension is not None
    assert "polarity_conflict" in projection.cross_domain_tension.summary
    assert "NVDA" in projection.cross_domain_tension.retrieval_query
    assert projection.pre_critic_memo is not None
    assert projection.pre_critic_memo.decision == "trade"
    assert projection.pre_critic_memo.confidence == pytest.approx(0.78)
    assert projection.pre_critic_memo.key_reasons == ["Revenue growth remains solid."]
    assert projection.pre_critic_memo.key_risks == ["Debt-to-equity rose sharply."]
    assert projection.pre_critic_memo.what_would_change == ["Watch leverage ratio."]
    assert projection.post_critic_memo is not None
    assert projection.post_critic_memo.decision == "watchlist"
    assert projection.post_critic_memo.confidence == pytest.approx(0.60)
    assert len(projection.post_critic_memo.key_risks) == 2

    # Also handle minimal legacy "Thesis: ..." format
    minimal_trace = AnalysisTrace(
        run_id="run-legacy-min",
        ticker="AAPL",
        final_decision="trade",
        steps=[
            TraceStep(
                sequence=1,
                agent_name="decision_synthesizer",
                status="completed",
                output={
                    "source": "typed_synthesis",
                    "text": "Thesis: Cited evidence supports the baseline trade.\n\nRisk block: deterministic.",
                },
            )
        ],
    )
    minimal_proj = build_projection_from_trace(minimal_trace)
    assert minimal_proj.pre_critic_memo is not None
    assert minimal_proj.pre_critic_memo.thesis == "Cited evidence supports the baseline trade."
    assert minimal_proj.pre_critic_memo.decision == "trade"


def _fund_analyst_stub():
    def _assess(req):
        metric_id = req.deterministic_result.metrics[0].metric_id if req.deterministic_result.metrics else "rev:1"
        return FundamentalAssessmentResult(
            response=FundamentalAssessmentResponse(
                run_id=req.run_id,
                context_hash=req.context_hash,
                status="completed",
                overall_signal="positive",
                proposed_score_adjustment=0,
                findings=[
                    CitedFinding(
                        finding_id="f1",
                        category="growth_quality",
                        direction="positive",
                        materiality="medium",
                        claim="Revenue growth strong.",
                        metric_ids=[metric_id],
                        chunk_ids=[],
                    )
                ],
                evidence_coverage=1.0,
                summary="Positive fundamentals.",
            ),
            validation=FundamentalAssessmentValidation(accepted=True),
            model_name="offline-fund",
            prompt_version="1.0",
        )

    return SimpleNamespace(assess=_assess)


def _tech_analyst_stub():
    def _assess(req):
        metric_id = req.facts[0].metric_id if req.facts else "close:2026-09-08"
        return TechnicalAssessmentResult(
            response=TechnicalAssessmentResponse(
                run_id=req.run_id,
                context_hash=req.context_hash,
                status="completed",
                overall_signal="negative",
                trend_state="downtrend",
                momentum_state="weakening",
                proposed_score_adjustment=0,
                risk_flags=[
                    TechnicalFinding(
                        finding_id="tr1",
                        category="event_risk",
                        direction="negative",
                        materiality="high",
                        claim="Earnings catalyst risk.",
                        metric_ids=[metric_id],
                    )
                ],
                summary="Technical risk flagged.",
            ),
            validation=TechnicalAssessmentValidation(accepted=True),
            model_name="offline-tech",
            prompt_version="1.0",
        )

    return SimpleNamespace(assess=_assess)


class _WorkflowSynthStub:
    model_name = "offline-synth"

    def __init__(self) -> None:
        self._call_idx = 0

    def generate(self, prompt: str) -> SynthModelOutput:
        self._call_idx += 1
        payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
        decision = "trade" if self._call_idx == 1 else "watchlist"
        conf = 0.78 if self._call_idx == 1 else 0.60
        thesis = "Initial trade thesis." if self._call_idx == 1 else "Revised watchlist thesis."
        key_risks = (
            []
            if self._call_idx == 1
            else [
                {
                    "claim": "Cross-domain tension warrants downgrading to watchlist.",
                    "metric_ids": list(payload.get("known_metric_ids") or [])[:1],
                    "chunk_ids": [],
                    "warning_codes": [],
                }
            ]
        )
        return SynthModelOutput(
            text=json.dumps(
                {
                    "schema_version": "1.0",
                    "run_id": payload["run_id"],
                    "context_hash": payload["context_hash"],
                    "proposed_decision": decision,
                    "confidence": conf,
                    "thesis": thesis,
                    "key_reasons": [],
                    "key_risks": key_risks,
                    "what_would_change": [],
                }
            ),
            token_usage={"total_token_count": 5},
        )


def _revise_critic_stub(_self, critique_request):
    metric_id = critique_request.known_metric_ids[0] if critique_request.known_metric_ids else "close:2026-09-08"
    return CritiqueResult(
        response=CritiqueResponse(
            run_id=critique_request.run_id,
            context_hash=critique_request.context_hash,
            status="completed",
            verdict="revise",
            objections=[
                CritiqueObjection(
                    objection_id="obj-rev-1",
                    category="analyst_contradiction",
                    severity="high",
                    source="model",
                    claim="Address cross-domain tension.",
                    metric_ids=[metric_id],
                )
            ],
            revision_instructions="Downgrade to watchlist.",
            revision_objection_ids=["obj-rev-1"],
            summary="Revise for tension.",
        ),
        validation=CritiqueValidation(accepted=True),
        model_name="offline-critic",
        prompt_version="1.0",
    )


def test_workflow_enriches_tension_and_synthesizer_steps_and_preserves_load_trace(
    db_engine,
    monkeypatch,
):
    from app.rag.embedding import MockEmbeddingClient
    import app.services.fundamental_context as fundamental_context_module
    from tests.agents.test_parallel_specialists import _seed_full_security

    ticker = "NVDA"
    run_id = "run-enriched-m2"
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="enforced",
        TECHNICAL_AGENT_MODE="enforced",
        CRITIC_MODE="enforced",
        AGENT_MAX_RETRIES=0,
    )
    baseline = AnalyzeResponse(
        ticker=ticker,
        decision="trade",
        confidence=0.80,
        reasons=["Strong deterministic checklist"],
        warnings=[],
        entry_range=(100.0, 102.0),
        stop_loss=94.0,
        take_profit=(112.0, 118.0),
        risk_reward=2.5,
        position_size_eur=1200.0,
        time_stop_at=date(2026, 9, 28),
        engine_version="v1.rules.0",
        trace_id="baseline",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed",
            detail="score 9/11",
            checklist_score=9,
            debug_reason="checklist/checklist_passed: score 9/11",
        ),
    )
    _seed_full_security(db_engine, ticker=ticker, as_of_date=date(2026, 9, 8))
    offline_embedder = MockEmbeddingClient(dimension=768)
    monkeypatch.setattr(fundamental_context_module, "_build_embedding_client", lambda: offline_embedder)
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "uuid4", lambda: run_id)
    monkeypatch.setattr(
        workflow_module,
        "resolve_ticker",
        lambda ref: SimpleNamespace(is_valid=True, ticker=ticker, error=None),
    )
    monkeypatch.setattr(workflow_module, "analyze_request", lambda req, engine=None: baseline.model_copy(deep=True))
    monkeypatch.setattr(workflow_module, "FundamentalAnalyst", _fund_analyst_stub)
    monkeypatch.setattr(workflow_module, "TechnicalAnalyst", _tech_analyst_stub)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", _revise_critic_stub)

    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        engine=db_engine,
        embedding_client=offline_embedder,
        decision_synthesizer=DecisionSynthesizer(model_port=_WorkflowSynthStub(), max_retries=0),
    )
    response = workflow.analyze(ticker, request=AnalyzeRequest(ticker=ticker, as_of_date=date(2026, 9, 8)))
    trace = load_trace(run_id, engine=db_engine)
    assert trace is not None

    tension_step = next(step for step in trace.steps if step.agent_name == "cross_domain_tension")
    assert tension_step.output is not None
    assert tension_step.output["summary"]
    assert tension_step.output["retrieval_query"]
    assert tension_step.output["technical_trend_state"] == "downtrend"
    assert tension_step.output["technical_momentum_state"] == "weakening"
    assert tension_step.output["technical_risk_flag_categories"] == ["event_risk"]

    synth_step = next(step for step in trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.output is not None
    assert synth_step.output["baseline_decision"] == "trade"
    assert synth_step.output["baseline_confidence"] == pytest.approx(0.80)
    assert synth_step.output["memo_response"]["thesis"] == "Initial trade thesis."
    assert synth_step.output["revision_memo_response"]["thesis"] == "Revised watchlist thesis."

    det_step = next(step for step in trace.steps if step.agent_name == "deterministic_pipeline")
    assert det_step.output is not None
    assert det_step.output["reasons"] == ["Strong deterministic checklist"]
    assert det_step.output["warning_codes"] == []
    assert det_step.output["diagnosis"]["rule_id"] == "checklist_passed"

    projection = build_projection_from_trace(trace, response=response)
    assert projection.deterministic_reasons == ["Strong deterministic checklist"]
    assert projection.deterministic_warning_codes == []
    assert projection.deterministic_diagnosis is not None
    assert projection.deterministic_diagnosis["rule_id"] == "checklist_passed"
    assert projection.deterministic_diagnosis["checklist_score"] == 9
    assert projection.pre_critic_memo is not None
    assert projection.pre_critic_memo.thesis == "Initial trade thesis."
    assert projection.post_critic_memo is not None
    assert projection.post_critic_memo.thesis == "Revised watchlist thesis."
    assert projection.revision_performed is True


def test_conditional_judge_b_and_d_skipped_when_no_tension_or_revision():
    trace = _sample_trace(with_tension=False, with_revision=False)
    projection = build_projection_from_trace(trace)
    model = _ScriptedJudgeModel([_pass_a(), _pass_c()])
    panel = SystemJudgePanel(model_port=model, max_retries=0)

    report = panel.evaluate_runs([projection])

    assert len(model.calls) == 2
    assert report.metrics.judge_a_count == 1
    assert report.metrics.judge_b_count == 0
    assert report.metrics.judge_c_count == 1
    assert report.metrics.judge_d_count == 0
    assert report.metrics.judge_b_pass_rate is None
    assert report.metrics.judge_d_consistency_rate is None
    assert report.metrics.post_critic_win_rate is None
    assert report.metrics.regression_rate is None
    assert report.metrics.overall_system_pass_rate == pytest.approx(1.0)
    assert report.runs[0].judge_b is None
    assert report.runs[0].judge_d is None


@pytest.mark.parametrize(
    ("forward_pref", "swapped_pref", "expected_consistent", "expected_winner"),
    [
        ("option_b", "option_a", True, "post_critic"),
        ("option_a", "option_b", True, "pre_critic"),
        ("tie", "tie", True, "tie"),
        ("option_a", "option_a", False, "inconsistent"),
        ("option_b", "option_b", False, "inconsistent"),
    ],
)
def test_judge_d_position_swapping_and_inconsistency_handling(
    forward_pref: str,
    swapped_pref: str,
    expected_consistent: bool,
    expected_winner: str,
):
    projection = build_projection_from_trace(_sample_trace(with_tension=True, with_revision=True))
    model = _ScriptedJudgeModel(
        [
            _pass_a(),
            _pass_b(),
            _pass_c(),
            _pair_d(forward_pref),
            _pair_d(swapped_pref),
        ]
    )
    panel = SystemJudgePanel(model_port=model, max_retries=0)
    report = panel.evaluate_runs([projection])

    assert len(model.calls) == 5
    judge_d = report.runs[0].judge_d
    assert judge_d is not None
    assert judge_d.position_consistent is expected_consistent
    assert judge_d.winner == expected_winner
    assert report.metrics.judge_d_consistency_rate == pytest.approx(1.0 if expected_consistent else 0.0)


def test_judge_c_catches_semantic_mismatch_when_regex_memo_checks_pass():
    deterministic = AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        confidence=0.35,
        reasons=["Checklist passed"],
        warnings=[],
        entry_range=(100.0, 102.0),
        stop_loss=94.0,
        take_profit=(112.0, 118.0),
        risk_reward=2.5,
        position_size_eur=1200.0,
        engine_version="v1.rules.0",
        trace_id="t1",
    )
    memo_text = (
        "Decision: trade (confidence 0.35)\n\n"
        "Guaranteed high-conviction home run buy despite severe solvency and margin collapse.\n\n"
        "Deterministic risk:\n"
        "- Entry: 100-102\n"
        "- Stop loss: 94\n"
        "- Take profit: 112-118\n"
        "- Risk/reward: 2.5\n"
        "- Position size (EUR): 1200"
    )
    # Deterministic regex check passes because decision label and numbers match!
    assert check_memo_consistency(memo_text, deterministic).passed is True

    trace = _sample_trace(with_tension=False, with_revision=False)
    projection = build_projection_from_trace(trace)
    model = _ScriptedJudgeModel(
        [
            _pass_a(),
            {
                "evidence_quotes": ["Guaranteed high-conviction home run buy"],
                "reasoning": "Overconfident prose contradicts low 0.35 confidence and negative risks.",
                "verdict_follows_from_evidence": False,
                "tone_matches_confidence": False,
                "failure_mode": "tone_confidence_mismatch",
            },
        ]
    )
    report = SystemJudgePanel(model_port=model, max_retries=0).evaluate_runs([projection])
    assert report.runs[0].judge_c is not None
    assert report.runs[0].judge_c.failure_mode == "tone_confidence_mismatch"
    assert report.metrics.judge_c_pass_rate == pytest.approx(0.0)
    assert report.metrics.overall_system_pass_rate == pytest.approx(0.0)


def test_judge_failures_redaction_cost_and_version_stamping():
    projection = build_projection_from_trace(_sample_trace(with_tension=True, with_revision=False))
    model = _ScriptedJudgeModel(
        [
            _pass_a(
                reasoning=(
                    "Contact analyst@example.com at https://secret.invalid/run "
                    "projects/123456789/locations/europe-west4 token eyJhbGciOiJIUzI1NiJ9.payload.sig"
                )
            ),
            RetryableModelError("upstream error at https://vertex.internal/api"),
            "not valid json",
        ],
        model_name="gemini-2.5-flash-lite",
        token_usage={"prompt_token_count": 1_000_000, "candidates_token_count": 0, "total_token_count": 1_000_000},
    )
    panel = SystemJudgePanel(model_port=model, max_retries=0)
    report = panel.evaluate_runs([projection])

    assert report.versions.judge_model_name == "gemini-2.5-flash-lite"
    assert report.versions.judge_prompt_version == SYSTEM_JUDGES_PROMPT_VERSION
    assert report.versions.judge_schema_version == SYSTEM_JUDGES_SCHEMA_VERSION

    # Judge A succeeded and was redacted; Judge B & C failed explicitly (not silently True)
    run_judgment = report.runs[0]
    assert run_judgment.judge_a is not None
    assert "analyst@example.com" not in run_judgment.judge_a.reasoning
    assert "https://secret.invalid" not in run_judgment.judge_a.reasoning
    assert "123456789" not in run_judgment.judge_a.reasoning
    assert "eyJhbGci" not in run_judgment.judge_a.reasoning

    assert run_judgment.judge_b is None
    assert run_judgment.judge_c is None
    assert "judge_b" in run_judgment.judge_errors
    assert "https://vertex.internal" not in run_judgment.judge_errors["judge_b"]
    assert run_judgment.judge_errors["judge_c"] == "malformed_json"

    assert report.metrics.failed_judge_count == 2
    assert report.metrics.judge_a_count == 1
    assert report.metrics.judge_b_count == 0
    assert report.metrics.judge_c_count == 0
    assert report.metrics.judge_b_pass_rate is None
    assert report.metrics.judge_c_pass_rate is None
    assert report.metrics.overall_system_pass_rate is None
    assert len(report.failures) == 2
    # Cost priced against gemini-2.5-flash-lite catalog ($0.10 / 1M input tokens)
    assert report.metrics.token_usage["estimated_cost_usd"] == pytest.approx(0.20)

    # Unpriced unknown model reports None instead of 0.0
    unknown_panel = SystemJudgePanel(
        model_port=_ScriptedJudgeModel([_pass_a(), _pass_c()], model_name="unknown-model-xyz"),
        max_retries=0,
    )
    unknown_report = unknown_panel.evaluate_runs(
        [build_projection_from_trace(_sample_trace(with_tension=False, with_revision=False))]
    )
    assert unknown_report.metrics.token_usage["estimated_cost_usd"] is None


def test_cli_requires_confirm_cost_and_supports_input_traces_and_zero_runs(
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.delenv("CONFIRM_COST", raising=False)
    monkeypatch.delenv("SYSTEM_JUDGES_REPORT_PATH", raising=False)

    # 1. Missing CONFIRM_COST fails with exit code 2
    code_no_confirm = cloud_system_judges_script.main(["--json"])
    assert code_no_confirm == 2

    # 2. Offline --input-traces with injected panel writes JSON and returns 0
    trace = _sample_trace(with_tension=False, with_revision=False)
    traces_path = tmp_path / "traces.json"
    traces_path.write_text(json.dumps([trace.model_dump(mode="json")]), encoding="utf-8")
    out_path = tmp_path / "nested" / "dir" / "report.json"

    passing_panel = SystemJudgePanel(
        model_port=_ScriptedJudgeModel([_pass_a(), _pass_c()]),
        max_retries=0,
    )
    code_ok = cloud_system_judges_script.main(
        ["--input-traces", str(traces_path), "--output", str(out_path), "--json"],
        panel=passing_panel,
    )
    assert code_ok == 0
    assert out_path.exists()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["metrics"]["run_count"] == 1
    assert written["metrics"]["judge_a_pass_rate"] == 1.0

    # 3. Failing judge exits 1
    failing_panel = SystemJudgePanel(
        model_port=_ScriptedJudgeModel([_pass_a(), "bad-json"]),
        max_retries=0,
    )
    code_fail = cloud_system_judges_script.main(
        ["--input-traces", str(traces_path), "--json"],
        panel=failing_panel,
    )
    assert code_fail == 1

    # 4. 0-run Cloud SQL lookback window emits valid empty report & exits 0
    monkeypatch.setattr(cloud_system_judges_script, "_load_projections_from_db", lambda **kwargs: [])
    empty_out = tmp_path / "empty" / "system-judges-latest.json"
    monkeypatch.setenv("CONFIRM_COST", "yes")
    monkeypatch.setattr(
        cloud_system_judges_script,
        "SystemJudgePanel",
        lambda model_name=None: SystemJudgePanel(
            model_port=_ScriptedJudgeModel([], model_name=model_name or "gemini-2.5-flash-lite"),
            max_retries=0,
        ),
    )
    code_empty = cloud_system_judges_script.main(["--output", str(empty_out), "--json"])
    assert code_empty == 0
    empty_report = json.loads(empty_out.read_text(encoding="utf-8"))
    assert empty_report["metrics"]["run_count"] == 0
    assert empty_report["metrics"]["evaluated_run_count"] == 0
    assert empty_report["metrics"]["failed_judge_count"] == 0
    assert empty_report["metrics"]["judge_a_pass_rate"] is None
    assert empty_report["metrics"]["overall_system_pass_rate"] is None
    assert empty_report["runs"] == []
    capsys.readouterr()


def test_cli_db_loader_filters_entered_agent_layer_and_lookback(db_engine, monkeypatch):
    trace = _sample_trace(with_tension=True, with_revision=False)
    now = datetime.now(timezone.utc)
    from sqlmodel import Session

    with Session(db_engine) as session:
        session.add(
            AgentRun(
                run_id="run-eligible",
                ticker="NVDA",
                created_at=now,
                as_of_date=date(2026, 9, 8),
                final_decision="trade",
                entered_agent_layer=True,
                critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
            )
        )
        for step in trace.steps:
            session.add(AgentRunStep(run_id="run-eligible", **step.model_dump()))
        # Non-agentic run must be excluded
        session.add(
            AgentRun(
                run_id="run-linear",
                ticker="AAPL",
                created_at=now,
                final_decision="no_trade",
                entered_agent_layer=False,
            )
        )
        session.commit()

    monkeypatch.setattr(cloud_system_judges_script, "get_engine", lambda url=None: db_engine)
    projections: list[SystemRunProjection] = cloud_system_judges_script._load_projections_from_db(
        limit=20,
        lookback_days=7,
    )
    assert [proj.run_id for proj in projections] == ["run-eligible"]
    assert len(projections[0].analyst_views) == 2


def test_projection_handles_reversed_steps_and_higher_sequence_minimal_row():
    minimal_fund = AgentRunStep(
        id=1,
        run_id="run-rev-order",
        sequence=2,
        agent_name="fundamental_analyst",
        status="completed",
        retries=0,
        output={"status": "completed", "proposed_score_adjustment": 1, "secret_raw": "SHOULD_NOT_APPEAR"},
    )
    typed_fund = AgentRunStep(
        id=2,
        run_id="run-rev-order",
        sequence=1,
        agent_name="fundamental_analyst",
        status="completed",
        retries=0,
        output={
            "source": "typed_assessment",
            "status": "completed",
            "overall_signal": "positive",
            "findings": [
                {
                    "finding_id": "f1",
                    "category": "growth",
                    "direction": "positive",
                    "materiality": "high",
                    "claim": "Contact john@secret.org https://internal.corp/doc projects/998877665544",
                    "metric_ids": ["rev:1"],
                    "chunk_ids": [10],
                }
            ],
            "summary": "Summary with alice@corp.com",
        },
    )
    run_row = AgentRun(
        run_id="run-rev-order",
        session_id="secret-session-123456789012345678901234567890",
        actor_ref="actor@private-bank.com",
        ticker="NVDA",
        created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        as_of_date=date(2026, 9, 8),
        final_decision="trade",
        entered_agent_layer=True,
        cost_breakdown={"raw": "https://cost.internal/123456789012"},
    )

    fwd = build_projection_from_run_steps(run_row, [minimal_fund, typed_fund])
    rev = build_projection_from_run_steps(run_row, [typed_fund, minimal_fund])

    assert fwd == rev
    assert len(rev.analyst_views) == 1
    assert rev.analyst_views[0].overall_signal == "positive"
    blob = json.dumps(rev.model_dump(mode="json"))
    for secret in ("SHOULD_NOT_APPEAR", "actor@private-bank.com", "secret-session", "john@secret.org", "998877665544"):
        assert secret not in blob


@pytest.mark.parametrize(
    ("forward_pref", "swapped_pref"),
    [
        ("tie", "option_a"),
        ("tie", "option_b"),
        ("option_a", "tie"),
        ("option_b", "tie"),
    ],
)
def test_judge_d_position_swapping_tie_asymmetries(forward_pref: str, swapped_pref: str):
    from app.services.system_judges import aggregate_judge_d_pair, judge_d_passed

    forward = JudgeDRevisionPairwiseVerdict.model_validate(_pair_d(forward_pref))
    swapped = JudgeDRevisionPairwiseVerdict.model_validate(_pair_d(swapped_pref))
    result = aggregate_judge_d_pair(forward=forward, swapped=swapped)
    assert result.position_consistent is False
    assert result.winner == "inconsistent"
    assert judge_d_passed(result) is False


def test_system_judge_panel_defaults_to_judge_model_and_preserves_order_concurrently(monkeypatch):
    from app.settings import Settings
    import app.services.system_judges as system_judges_module

    monkeypatch.setattr(system_judges_module, "get_settings", lambda: Settings(_env_file=None))
    live_default = SystemJudgePanel()
    assert live_default.model_port.model_name == "gemini-4-neon"
    assert live_default.max_workers == 8

    override_panel = SystemJudgePanel(model_name="gemini-4-hydrogen", max_workers=2)
    assert override_panel.model_port.model_name == "gemini-4-hydrogen"
    assert override_panel.max_workers == 2

    with pytest.raises(ValueError, match="max_workers"):
        SystemJudgePanel(model_port=_ScriptedJudgeModel([]), max_workers=0)

    class _StatelessPort:
        model_name = "gemini-4-neon"

        def generate(self, prompt: str, *, response_schema=None) -> ModelOutput:
            del response_schema
            payload = _pass_a() if "System Judge A" in prompt else _pass_c()
            return ModelOutput(text=json.dumps(payload), token_usage={"prompt_token_count": 100, "candidates_token_count": 20})

    traces = [
        _sample_trace(with_tension=False, with_revision=False).model_copy(update={"run_id": f"run-{idx}"})
        for idx in range(5)
    ]
    projections = [build_projection_from_trace(trace) for trace in traces]
    concurrent_panel = SystemJudgePanel(model_port=_StatelessPort(), max_retries=0, max_workers=3)
    report = concurrent_panel.evaluate_runs(projections)
    assert report.versions.judge_model_name == "gemini-4-neon"
    assert [run.run_id for run in report.runs] == [f"run-{idx}" for idx in range(5)]
    assert report.metrics.overall_system_pass_rate == 1.0
    assert report.metrics.token_usage["estimated_cost_usd"] is not None
    assert report.metrics.token_usage["estimated_cost_usd"] > 0.0


def test_system_run_projection_deterministic_defaults_and_forbid():
    proj = SystemRunProjection(run_id="r-min", ticker="NVDA")
    assert proj.deterministic_warning_codes == []
    assert proj.deterministic_reasons == []
    assert proj.deterministic_diagnosis is None
    assert SYSTEM_JUDGES_SCHEMA_VERSION == "1.0"
    assert SYSTEM_JUDGES_PROMPT_VERSION == "system-judges.v1"


def test_deterministic_pipeline_step_persists_reasons_warning_codes_and_diagnosis(monkeypatch):
    from agents.orchestration.trace_recorder import TraceRecorder

    settings = Settings(_env_file=None, PIPELINE_MODE="agentic")
    baseline = AnalyzeResponse(
        ticker="NVDA",
        decision="no_trade",
        confidence=0.25,
        reasons=[
            "eps_trend: 1.50 > 0.00 min",
            "deep_below_sma200: close 29.76 < 36.39 (0.90 * sma_200)",
        ],
        warnings=["deep_below_sma200: close 29.76 < 36.39 (0.90 * sma_200)"],
        engine_version="v1.rules.0",
        trace_id="baseline",
        diagnosis=DecisionDiagnosis(
            stage="hard_veto",
            rule_id="deep_below_sma200",
            detail="close 29.76 < 36.39 (0.90 * sma_200)",
            checklist_score=4,
            checklist_max=11,
            debug_reason="hard_veto/deep_below_sma200",
        ),
    )
    monkeypatch.setattr(workflow_module, "analyze_request", lambda req, engine=None: baseline.model_copy(deep=True))
    workflow = AgenticAnalysisWorkflow(load_agent_config(settings))
    recorder = TraceRecorder()

    workflow._run_deterministic_pipeline(AnalyzeRequest(ticker="NVDA"), recorder)
    steps = recorder.steps()
    assert len(steps) == 1
    det_output = steps[0].output
    assert det_output is not None
    assert det_output["reasons"] == baseline.reasons
    assert det_output["warning_codes"] == ["deep_below_sma200"]
    assert det_output["diagnosis"] == baseline.diagnosis.model_dump(mode="json")


def test_projection_deterministic_context_redaction_non_leakage_and_orm_parity():
    det_step = TraceStep(
        sequence=1,
        agent_name="deterministic_pipeline",
        status="completed",
        output={
            "decision": "no_trade",
            "confidence": 0.25,
            "engine_version": "v1.rules.0",
            "warnings": [
                "deep_below_sma200: close 29.76 < 36.39 at https://internal.example.com/chart",
            ],
            "warning_codes": ["deep_below_sma200"],
            "reasons": [
                "eps_trend: 1.50 > 0.00 min",
                "deep_below_sma200: close 29.76 < 36.39 for analyst@secret.org",
            ],
            "reason_count": 2,
            "diagnosis": {
                "stage": "hard_veto",
                "rule_id": "deep_below_sma200",
                "detail": "projects/123456789/locations/eu close < 0.90 * sma_200",
                "checklist_score": 4,
                "checklist_max": 11,
                "missing_data": ["https://secret.internal/feed"],
                "debug_reason": "hard_veto/deep_below_sma200",
                "unexpected_raw": "MUST_BE_DROPPED",
            },
        },
    )
    base_trace = _sample_trace(with_tension=True, with_revision=False)
    steps = [det_step, *[step.model_copy(update={"sequence": idx}) for idx, step in enumerate(base_trace.steps, start=2)]]
    workflow_warnings = [
        "deep_below_sma200: close 29.76 < 36.39",
        "retriever_tool_unavailable",
        "agent_narration_degraded: timeout",
        "critic_revision_failed: validation",
    ]
    trace = base_trace.model_copy(update={"steps": steps, "warnings": workflow_warnings})
    run = AgentRun(
        run_id=trace.run_id,
        session_id=trace.session_id,
        actor_ref=trace.actor_ref,
        ticker=trace.ticker,
        created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        as_of_date=trace.as_of_date,
        final_decision=trace.final_decision,
        warnings=list(workflow_warnings),
        entered_agent_layer=True,
        critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
        cost_breakdown=trace.cost_breakdown,
    )
    orm_steps = [
        AgentRunStep(id=index * 100, run_id=trace.run_id, **step.model_dump())
        for index, step in enumerate(trace.steps, start=1)
    ]

    from_trace = build_projection_from_trace(trace)
    from_orm = build_projection_from_run_steps(run, orm_steps)

    assert from_orm == from_trace
    assert from_trace.deterministic_warning_codes == ["deep_below_sma200"]
    for leaked in ("retriever_tool_unavailable", "agent_narration_degraded", "critic_revision_failed"):
        assert leaked not in from_trace.deterministic_warning_codes
    assert from_trace.deterministic_reasons == [
        "eps_trend: 1.50 > 0.00 min",
        "deep_below_sma200: close 29.76 < 36.39 for [email]",
    ]
    diag = from_trace.deterministic_diagnosis
    assert diag is not None
    assert diag["checklist_score"] == 4
    assert type(diag["checklist_score"]) is int
    assert diag["checklist_max"] == 11
    assert type(diag["checklist_max"]) is int
    assert diag["missing_data"] == ["[url]"]
    assert "unexpected_raw" not in diag
    blob = json.dumps(from_trace.model_dump(mode="json"))
    for sensitive in ("analyst@secret.org", "123456789", "internal.example.com", "secret.internal", "MUST_BE_DROPPED"):
        assert sensitive not in blob


def test_projection_det_step_absent_legacy_parity_with_run_warnings():
    base_trace = _sample_trace(with_tension=False, with_revision=False)
    legacy_warnings = [
        "deep_below_sma200: close 29.76 < 36.39",
        "low_data_confidence: sparse fundamentals",
    ]
    trace = base_trace.model_copy(update={"warnings": legacy_warnings})
    run = AgentRun(
        run_id=trace.run_id,
        ticker=trace.ticker,
        created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        as_of_date=trace.as_of_date,
        final_decision=trace.final_decision,
        warnings=list(legacy_warnings),
        entered_agent_layer=True,
        critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
    )
    orm_steps = [
        AgentRunStep(id=index * 100, run_id=trace.run_id, **step.model_dump())
        for index, step in enumerate(trace.steps, start=1)
    ]

    from_trace = build_projection_from_trace(trace)
    from_orm = build_projection_from_run_steps(run, orm_steps)
    assert from_orm == from_trace
    assert from_trace.deterministic_warning_codes == ["deep_below_sma200", "low_data_confidence"]
    assert from_trace.deterministic_reasons == []
    assert from_trace.deterministic_diagnosis is None


def test_judge_a_prompt_exposes_deterministic_context_and_leaves_bcd_unchanged():
    trace = _sample_trace(with_tension=True, with_revision=True)
    projection = build_projection_from_trace(trace).model_copy(
        update={
            "deterministic_warning_codes": ["deep_below_sma200"],
            "deterministic_reasons": [
                "eps_trend: 1.50 > 0.00 min",
                "deep_below_sma200: close 29.76 < 36.39 (0.90 * sma_200)",
            ],
            "deterministic_diagnosis": {
                "stage": "hard_veto",
                "rule_id": "deep_below_sma200",
                "detail": "close 29.76 < 36.39",
                "checklist_score": 4,
                "checklist_max": 11,
            },
        }
    )

    prompt_a = build_judge_a_prompt(projection)
    assert "(deterministic_warning_codes, deterministic_reasons, deterministic_diagnosis)" in prompt_a
    payload_a = json.loads(prompt_a.split("Input:\n", 1)[1])
    assert payload_a["deterministic_warning_codes"] == ["deep_below_sma200"]
    assert payload_a["deterministic_reasons"] == [
        "eps_trend: 1.50 > 0.00 min",
        "deep_below_sma200: close 29.76 < 36.39 (0.90 * sma_200)",
    ]
    assert payload_a["deterministic_diagnosis"]["rule_id"] == "deep_below_sma200"

    assert projection.pre_critic_memo is not None and projection.post_critic_memo is not None
    for prompt_other in (
        build_judge_b_prompt(projection),
        build_judge_c_prompt(projection),
        build_judge_d_prompt(
            projection,
            option_a=projection.pre_critic_memo,
            option_b=projection.post_critic_memo,
        ),
    ):
        payload_other = json.loads(prompt_other.split("Input:\n", 1)[1])
        assert "deterministic_warning_codes" not in payload_other
        assert "deterministic_reasons" not in payload_other
        assert "deterministic_diagnosis" not in payload_other


def test_build_trace_prices_synthesizer_via_synthesizer_model_preserving_zero_step_tokens():
    from agents.orchestration.trace_recorder import TraceRecorder
    from agents.orchestration.workflow import _TypedSynthesisRun
    from app.schemas.synthesis import (
        DecisionMemoResponse,
        DecisionMemoResult,
        DecisionMemoValidation,
        DecisionSynthesisRequest,
    )

    settings = Settings(_env_file=None, PIPELINE_MODE="agentic")
    workflow = AgenticAnalysisWorkflow(load_agent_config(settings))
    recorder = TraceRecorder()
    recorder.record_completed(
        "decision_synthesizer",
        output={"source": "typed_synthesis", "text": "Decision: watchlist"},
        token_usage={},
    )
    synth_request = DecisionSynthesisRequest(
        run_id="run-cost-1",
        context_hash="ctx-1",
        ticker="NVDA",
        as_of_date=date(2026, 9, 8),
        snapshot_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        baseline_decision="trade",
        baseline_confidence=0.80,
        reasons=["eps_trend: 1.50 > 0.00 min"],
        warnings=[],
        analyst_views=[],
        allowed_decisions=["no_trade", "watchlist", "trade"],
        max_confidence=0.80,
    )
    memo_resp = DecisionMemoResponse(
        run_id="run-cost-1",
        context_hash="ctx-1",
        proposed_decision="watchlist",
        confidence=0.60,
        thesis="Watchlist thesis.",
    )
    initial_res = DecisionMemoResult(
        response=memo_resp,
        rendered_memo="Decision: watchlist",
        validation=DecisionMemoValidation(accepted=True),
        used_fallback=False,
        model_name=settings.SYNTHESIZER_MODEL,
        prompt_version="decision-synthesizer.v1",
        token_usage={"prompt_token_count": 600_000, "candidates_token_count": 100_000, "total_token_count": 700_000},
    )
    revised_res = DecisionMemoResult(
        response=memo_resp,
        rendered_memo="Decision: watchlist",
        validation=DecisionMemoValidation(accepted=True),
        used_fallback=False,
        model_name=settings.SYNTHESIZER_MODEL,
        prompt_version="decision-synthesizer.v1",
        token_usage={"prompt_token_count": 400_000, "candidates_token_count": 100_000, "total_token_count": 500_000},
    )
    typed_run = _TypedSynthesisRun(request=synth_request, results=[initial_res, revised_res])
    response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.60,
        reasons=[],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="run-cost-1",
    )
    trace = workflow._build_trace(
        run_id="run-cost-1",
        ticker="NVDA",
        as_of_date=date(2026, 9, 8),
        trace_recorder=recorder,
        response=response,
        token_usage={"prompt_token_count": 1_000_000, "candidates_token_count": 200_000, "total_token_count": 1_200_000},
        warnings=[],
        total_latency_ms=10.0,
        adk_event_count=1,
        observed_agents=["decision_synthesizer"],
        typed_synthesis=typed_run,
    )

    assert trace.steps[0].token_usage == {}
    assert check_synthesizer_step_zero_tokens_in_typed_mode(trace) == []
    assert trace.cost_breakdown is not None
    lines_by_step = {line["step"]: line for line in trace.cost_breakdown["lines"]}
    assert "decision_synthesizer" in lines_by_step
    synth_line = lines_by_step["decision_synthesizer"]
    assert synth_line["model"] == settings.SYNTHESIZER_MODEL
    assert synth_line["token_usage"] == {
        "prompt_token_count": 1_000_000,
        "candidates_token_count": 200_000,
        "total_token_count": 1_200_000,
    }
    assert "unattributed_model_calls" not in lines_by_step
    # gemini-4-hydrogen: $1.65 / 1M input + $8.25 / 1M output -> 1.65 + 0.2 * 8.25 = 3.30
    assert synth_line["usd"] == pytest.approx(3.30)
    assert trace.estimated_cost_usd == pytest.approx(3.30)


def test_tension_step_persists_supplemental_chunks_and_exposes_to_judge_a():
    from agents.orchestration.constants import CROSS_DOMAIN_TENSION_KEY, SUPPLEMENTAL_EVIDENCE_CHUNKS_KEY
    from agents.orchestration.trace_recorder import TraceRecorder
    from app.schemas.fundamentals import EvidenceChunkInput
    from app.schemas.system_judges import TensionProjection
    from app.schemas.tension import CrossDomainTension

    # Legacy TensionProjection without supplemental_evidence_chunks defaults cleanly to []
    legacy_tension = TensionProjection(
        conflict_type="polarity_conflict",
        fundamental_signal="positive",
        technical_signal="negative",
        retrieval_query="NVDA conflict",
        summary="Tension summary",
    )
    assert legacy_tension.supplemental_evidence_chunks == []

    settings = Settings(_env_file=None, PIPELINE_MODE="agentic")
    workflow = AgenticAnalysisWorkflow(load_agent_config(settings))
    recorder = TraceRecorder()
    observed: list[str] = []
    tension = CrossDomainTension(
        conflict_type="technical_risk_flag",
        fundamental_signal="positive",
        technical_signal="neutral",
        technical_trend_state="uptrend",
        technical_momentum_state="weakening",
        technical_risk_flag_categories=["event_risk"],
        fundamental_metric_ids=["rev:1"],
        fundamental_chunk_ids=[10],
        technical_metric_ids=["close:2026-09-08"],
        supplemental_chunk_ids=[20],
        date_window_days=90,
        retrieval_query="NVDA filing_risk export controls",
        summary="NVDA: fundamental positive with technical risk flag.",
    )
    chunk = EvidenceChunkInput(
        chunk_id=20,
        retrieval_question_id="cross_domain_tension",
        source_type="filing_risk",
        source_url="https://sec.internal.example/nvda/10q",
        source_hash="hash-20",
        chunk_index=3,
        published_at=datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc),
        quality_tier="primary",
        text="Export restrictions at https://internal.corp/doc and projects/987654321 may weigh on guidance.",
    )
    state = {
        CROSS_DOMAIN_TENSION_KEY: tension.model_dump(mode="json"),
        SUPPLEMENTAL_EVIDENCE_CHUNKS_KEY: [chunk.model_dump(mode="json")],
    }

    workflow._handle_blackboard_tension_event(
        state=state,
        latency_ms=12.5,
        trace_recorder=recorder,
        observed_agents=observed,
    )
    tension_step = recorder.steps()[0]
    assert tension_step.output is not None
    assert tension_step.output["supplemental_evidence_chunks"] == [
        {
            "chunk_id": 20,
            "source_type": "filing_risk",
            "quality_tier": "primary",
            "published_at": "2026-08-20T12:00:00+00:00",
            "text": "Export restrictions at https://internal.corp/doc and projects/987654321 may weigh on guidance.",
        }
    ]

    base_trace = _sample_trace(with_tension=False, with_revision=False)
    steps = [
        *[step for step in base_trace.steps if step.agent_name != "cross_domain_tension"],
        tension_step.model_copy(
            update={
                "sequence": len(base_trace.steps) + 1,
                "output": {
                    **tension_step.output,
                    "supplemental_evidence_chunks": [
                        {
                            **tension_step.output["supplemental_evidence_chunks"][0],
                            "unexpected_raw_secret": "SHOULD_NOT_LEAK",
                        }
                    ],
                },
            }
        ),
    ]
    trace = base_trace.model_copy(update={"steps": steps})
    run = AgentRun(
        run_id=trace.run_id,
        ticker=trace.ticker,
        created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
        as_of_date=trace.as_of_date,
        final_decision=trace.final_decision,
        entered_agent_layer=True,
        critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
    )
    orm_steps = [
        AgentRunStep(id=index * 100, run_id=trace.run_id, **step.model_dump())
        for index, step in enumerate(trace.steps, start=1)
    ]

    from_trace = build_projection_from_trace(trace)
    from_orm = build_projection_from_run_steps(run, orm_steps)
    assert from_orm == from_trace
    assert from_trace.cross_domain_tension is not None
    chunks = from_trace.cross_domain_tension.supplemental_evidence_chunks
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == 20
    assert type(chunks[0]["chunk_id"]) is int
    assert chunks[0]["source_type"] == "filing_risk"
    assert chunks[0]["text"] == "Export restrictions at [url] and projects/[project-number] may weigh on guidance."
    assert "unexpected_raw_secret" not in chunks[0]

    prompt_a = build_judge_a_prompt(from_trace)
    assert "(including supplemental_evidence_chunks)" in prompt_a
    payload_a = json.loads(prompt_a.split("Input:\n", 1)[1])
    assert payload_a["cross_domain_tension"]["supplemental_evidence_chunks"] == chunks


def test_system_judge_panel_parallel_evaluates_all_judges_and_parses_max_workers():
    class _PromptRoutedModelPort:
        model_name = "gemini-4-neon"

        def generate(self, prompt: str, *, response_schema: dict[str, Any] | None = None) -> ModelOutput:
            del response_schema
            if "System Judge A" in prompt:
                payload = _pass_a()
            elif "System Judge B" in prompt:
                payload = _pass_b()
            elif "System Judge C" in prompt:
                payload = _pass_c()
            else:
                payload = _pair_d("option_b")
            return ModelOutput(
                text=json.dumps(payload),
                token_usage={"prompt_token_count": 10, "candidates_token_count": 5, "total_token_count": 15},
            )

    proj_1 = build_projection_from_trace(
        _sample_trace(with_tension=True, with_revision=True).model_copy(update={"run_id": "run-par-1"})
    )
    proj_2 = build_projection_from_trace(
        _sample_trace(with_tension=False, with_revision=False).model_copy(update={"run_id": "run-par-2"})
    )

    panel = SystemJudgePanel(model_port=_PromptRoutedModelPort(), max_retries=0, max_workers=4)
    report = panel.evaluate_runs([proj_1, proj_2])

    assert report.metrics.run_count == 2
    assert report.metrics.failed_judge_count == 0
    assert [run.run_id for run in report.runs] == ["run-par-1", "run-par-2"]
    assert report.runs[0].judge_a is not None
    assert report.runs[0].judge_b is not None
    assert report.runs[0].judge_c is not None
    assert report.runs[0].judge_d is not None
    assert report.runs[1].judge_a is not None and report.runs[1].judge_c is not None

    args = cloud_system_judges_script.parse_args(["--max-workers", "6"])
    assert args.max_workers == 6


def test_system_judge_panel_respects_bounded_parallel_execution():
    class _BoundedConcurrencyPort:
        model_name = "gemini-4-neon"

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._in_flight = 0
            self.peak_in_flight = 0
            self.total_calls = 0
            self.concurrency_observed = threading.Event()

        def generate(self, prompt: str, *, response_schema: dict[str, Any] | None = None) -> ModelOutput:
            del response_schema
            with self._lock:
                self._in_flight += 1
                self.total_calls += 1
                if self._in_flight > self.peak_in_flight:
                    self.peak_in_flight = self._in_flight
                if self._in_flight >= 2:
                    self.concurrency_observed.set()
            try:
                self.concurrency_observed.wait(timeout=2.0)
                time.sleep(0.03)
                if "System Judge A" in prompt:
                    payload = _pass_a()
                elif "System Judge B" in prompt:
                    payload = _pass_b()
                elif "System Judge C" in prompt:
                    payload = _pass_c()
                else:
                    payload = _pair_d("option_b")
                return ModelOutput(
                    text=json.dumps(payload),
                    token_usage={"prompt_token_count": 10, "candidates_token_count": 5, "total_token_count": 15},
                )
            finally:
                with self._lock:
                    self._in_flight -= 1

    proj_1 = build_projection_from_trace(
        _sample_trace(with_tension=True, with_revision=True).model_copy(update={"run_id": "run-bounded-1"})
    )
    proj_2 = build_projection_from_trace(
        _sample_trace(with_tension=True, with_revision=True).model_copy(update={"run_id": "run-bounded-2"})
    )

    port = _BoundedConcurrencyPort()
    panel = SystemJudgePanel(model_port=port, max_retries=0, max_workers=3)
    report = panel.evaluate_runs([proj_1, proj_2])

    assert report.metrics.run_count == 2
    assert report.metrics.failed_judge_count == 0
    assert [run.run_id for run in report.runs] == ["run-bounded-1", "run-bounded-2"]
    assert port.total_calls == 10
    assert port.concurrency_observed.is_set()
    assert 1 < port.peak_in_flight <= 3
