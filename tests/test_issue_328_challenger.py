"""Adversarial challenger probes for Issue #328: Synthesizer control, attribution, and edge cases."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import json
import socket
from types import SimpleNamespace
from typing import Any, Literal

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.blackboard import _DecisionRevisionResult
from agents.orchestration.workflow import AgenticAnalysisWorkflow, load_trace
from app.db.models import AgentRun
from app.domain.fundamentals import DeterministicFundamentalAnalysis, FundamentalRuleResult
from app.domain.technicals import DeterministicTechnicalAnalysis, TechnicalRuleResult
from app.main import app, get_analysis_engine
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import (
    CritiqueObjection,
    CritiqueResponse,
    CritiqueResult,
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
from app.schemas.memo import SynthesizerEffect
from app.schemas.technicals import (
    TechnicalAnalysisRequest,
    TechnicalAssessmentResponse,
    TechnicalAssessmentResult,
    TechnicalAssessmentValidation,
    TechnicalContextCoverage,
)
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput
from app.settings import Settings
from app.trust.invariants import evaluate_agentic_invariants
from scripts.paper_trading.models import SkippedSignal
from scripts.paper_trading.planner import build_order_plan, parse_forseti_payload

AS_OF = date(2026, 9, 8)
SNAPSHOT_AT = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)


def _poison_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _baseline_response(
    decision: Literal["trade", "watchlist", "no_trade"] = "trade",
    *,
    score: int = 9,
) -> AnalyzeResponse:
    is_trade = decision == "trade"
    confidence = 0.82 if decision == "trade" else (0.64 if decision == "watchlist" else 0.27)
    return AnalyzeResponse(
        ticker="NVDA",
        decision=decision,
        confidence=confidence,
        reasons=["revenue_growth: strong", "close_vs_sma50: passed"],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id=f"det-328-challenger-{decision}",
        entry_range=(100.0, 102.0) if is_trade else None,
        stop_loss=95.0 if is_trade else None,
        take_profit=(112.0, 118.0) if is_trade else None,
        risk_reward=2.5 if is_trade else None,
        position_size_eur=1000.0 if is_trade else None,
        shares=10 if is_trade else None,
        position_size_usd=1100.0 if is_trade else None,
        fx_usd_per_eur=1.1 if is_trade else None,
        account_size_eur=10000.0 if is_trade else None,
        time_stop_at=date(2026, 10, 30) if is_trade else None,
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed" if is_trade else "score_below_trade",
            detail=f"score {score}/11, missing: none",
            checklist_score=score,
            debug_reason=f"checklist: score {score}/11, missing: none",
        ),
    )


def _fundamental_request(run_id: str) -> FundamentalAnalysisRequest:
    return FundamentalAnalysisRequest(
        run_id=run_id,
        context_hash="fund-hash-328-challenger",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=SNAPSHOT_AT,
        as_of_date=AS_OF,
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 6, 30),
            score=6,
            maximum_score=6,
            rule_results=[
                FundamentalRuleResult(
                    rule_id="revenue_growth",
                    status="passed",
                    points_awarded=2,
                    points_available=2,
                    explanation="revenue_growth passed",
                ),
                FundamentalRuleResult(
                    rule_id="fcf",
                    status="passed",
                    points_awarded=2,
                    points_available=2,
                    explanation="fcf passed",
                ),
                FundamentalRuleResult(
                    rule_id="margins",
                    status="passed",
                    points_awarded=2,
                    points_available=2,
                    explanation="margins passed",
                ),
            ],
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
                text="Customer concentration risk remains elevated.",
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
            selected_character_count=44,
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


def _fundamental_assessment(run_id: str, adjustment: int = 0) -> FundamentalAssessmentResult:
    findings = []
    if adjustment < 0:
        findings.append(
            CitedFinding(
                finding_id="f1",
                category="concentration",
                direction="negative",
                materiality="medium",
                claim="Customer concentration warrants caution.",
                chunk_ids=[10],
            )
        )
    return FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id=run_id,
            context_hash="fund-hash-328-challenger",
            status="completed",
            overall_signal="neutral",
            proposed_score_adjustment=adjustment,
            findings=findings,
            evidence_coverage=1.0,
            summary="Fundamental assessment complete.",
        ),
        validation=FundamentalAssessmentValidation(accepted=True),
        model_name="offline-fund",
        prompt_version="v1",
    )


def _technical_request(run_id: str) -> TechnicalAnalysisRequest:
    return TechnicalAnalysisRequest(
        run_id=run_id,
        context_hash="tech-hash-328-challenger",
        ticker="NVDA",
        sector="ai",
        snapshot_at=SNAPSHOT_AT,
        as_of_date=AS_OF,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=AS_OF,
            score=3,
            maximum_score=5,
            rule_results=[
                TechnicalRuleResult(
                    rule_id="close_vs_sma50",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    explanation="close > sma_50",
                ),
                TechnicalRuleResult(
                    rule_id="close_vs_sma200",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    explanation="close > sma_200",
                ),
                TechnicalRuleResult(
                    rule_id="rsi_healthy",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    explanation="rsi healthy",
                ),
            ],
            metrics=[],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=200,
            required_facts_missing=[],
            latest_bar_date=AS_OF,
            bars_stale=False,
            series_truncated=False,
        ),
    )


def _technical_assessment(run_id: str) -> TechnicalAssessmentResult:
    return TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id=run_id,
            context_hash="tech-hash-328-challenger",
            status="completed",
            overall_signal="neutral",
            trend_state="uptrend",
            momentum_state="stable",
            proposed_score_adjustment=0,
            findings=[],
            summary="Technical setup confirms uptrend.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        model_name="offline-tech",
        prompt_version="v1",
    )


class _ScriptedSynthModel:
    model_name = "offline-328-challenger-synth"

    def __init__(self, outputs: list[dict[str, Any] | str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def generate(self, prompt: str) -> ModelOutput:
        payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
        self.calls.append(payload)
        raw_item = self._outputs[min(len(self.calls) - 1, len(self._outputs) - 1)]
        if isinstance(raw_item, str):
            return ModelOutput(text=raw_item, token_usage={"total_token_count": 5})
        envelope = {
            "schema_version": "1.0",
            "run_id": payload["run_id"],
            "context_hash": payload["context_hash"],
            **raw_item,
        }
        return ModelOutput(text=json.dumps(envelope), token_usage={"total_token_count": 8})


def _setup_workflow(
    monkeypatch: pytest.MonkeyPatch,
    *,
    baseline: AnalyzeResponse,
    synth_outputs: list[dict[str, Any] | str],
    critic_fn,
    fundamental_adjustment: int = 0,
) -> tuple[AgenticAnalysisWorkflow, _ScriptedSynthModel]:
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="enforced",
        TECHNICAL_AGENT_MODE="enforced",
        CRITIC_MODE="enforced",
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
        lambda: SimpleNamespace(assess=lambda req: _fundamental_assessment(req.run_id, fundamental_adjustment)),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_technical_analysis_request",
        lambda ticker, run_id, **kwargs: _technical_request(run_id=run_id),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: SimpleNamespace(assess=lambda req: _technical_assessment(req.run_id)),
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_review_critique", critic_fn)

    model = _ScriptedSynthModel(synth_outputs)
    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        decision_synthesizer=DecisionSynthesizer(model, max_retries=0),
    )
    return workflow, model


def _accept_critic(self, critique_request):
    del self
    return CritiqueResult(
        response=CritiqueResponse(
            run_id=critique_request.run_id,
            context_hash=critique_request.context_hash,
            status="completed",
            verdict="accept",
            proposed_confidence_penalty=0.0,
            summary="Clean accept.",
        ),
        validation=CritiqueValidation(accepted=True),
        model_name="offline-critic",
        prompt_version="critic-guardrail.v1",
    )


def _revise_critic(
    *,
    proposed_decision: str | None,
    chunk_ids: list[int] | None = None,
    metric_ids: list[str] | None = None,
):
    def _review(self, critique_request):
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
                        claim="Customer concentration risk requires re-evaluation.",
                        chunk_ids=chunk_ids if chunk_ids is not None else [10],
                        metric_ids=metric_ids or [],
                    )
                ],
                proposed_decision=proposed_decision,
                proposed_confidence_penalty=0.10,
                revision_instructions="Re-evaluate concentration risk and cite supporting evidence.",
                revision_objection_ids=["obj_001"],
                summary="Revision requested.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    return _review


def test_historical_synthesizer_effect_backward_compatibility_and_get_run_endpoint(db_engine):
    legacy_typed = {
        "contract": "typed",
        "prompt_version": "decision-synthesizer.v1",
        "fallback_used": False,
        "proposed_decision": "watchlist",
        "final_decision": "watchlist",
        "validation_failures": [],
        "memo_hash": "a" * 64,
    }
    legacy_old_contract = {
        "contract": "legacy",
        "prompt_version": "legacy.v1",
        "fallback_used": True,
        "proposed_decision": "trade",
        "final_decision": "trade",
        "validation_failures": ["legacy_fallback"],
        "memo_hash": "b" * 64,
    }

    parsed_typed = SynthesizerEffect.model_validate(legacy_typed)
    assert parsed_typed.baseline_decision is None
    assert parsed_typed.decision_changed is False
    assert parsed_typed.downgrade_reason_codes == []

    parsed_old = SynthesizerEffect.model_validate(legacy_old_contract)
    assert parsed_old.contract == "legacy"
    assert parsed_old.baseline_decision is None
    assert parsed_old.decision_changed is False
    assert parsed_old.downgrade_reason_codes == []

    run_id = "legacy-328-run-001"
    with Session(db_engine) as session:
        session.add(
            AgentRun(
                run_id=run_id,
                ticker="NVDA",
                created_at=datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc),
                as_of_date=AS_OF,
                as_of_date_source="request",
                final_decision="watchlist",
                total_latency_ms=120.0,
                token_usage={"total_token_count": 42},
                warnings=[],
                entered_agent_layer=True,
                adk_event_count=3,
                observed_agents=["decision_synthesizer"],
                synthesizer_effect=legacy_typed,
            )
        )
        session.commit()

    loaded = load_trace(run_id, engine=db_engine)
    assert loaded is not None
    assert loaded.synthesizer_effect is not None
    assert loaded.synthesizer_effect.baseline_decision is None
    assert loaded.synthesizer_effect.decision_changed is False
    assert loaded.synthesizer_effect.downgrade_reason_codes == []

    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        client = TestClient(app)
        resp = client.get(f"/runs/{run_id}")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["synthesizer_effect"]["contract"] == "typed"
    assert body["synthesizer_effect"]["baseline_decision"] is None
    assert body["synthesizer_effect"]["decision_changed"] is False
    assert body["synthesizer_effect"]["downgrade_reason_codes"] == []


@pytest.mark.parametrize(
    ("baseline_decision", "attempted_decision", "expect_promotion"),
    [
        ("watchlist", "trade", True),
        ("no_trade", "watchlist", True),
        ("trade", "watchlist", False),
        ("trade", "no_trade", False),
        ("watchlist", "no_trade", False),
    ],
)
def test_initial_synthesis_rejects_promotion_and_downgrade_attempts(
    monkeypatch: pytest.MonkeyPatch,
    baseline_decision: Literal["trade", "watchlist", "no_trade"],
    attempted_decision: str,
    expect_promotion: bool,
):
    score = 9 if baseline_decision == "trade" else (7 if baseline_decision == "watchlist" else 3)
    baseline = _baseline_response(baseline_decision, score=score)
    workflow, synth_model = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": attempted_decision,
                "confidence": baseline.confidence,
                "thesis": f"Attempted transition to {attempted_decision}.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
        critic_fn=_accept_critic,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert synth_model.calls[0]["allowed_decisions"] == [baseline_decision]
    assert response.decision == baseline_decision
    assert response.trace is not None
    synth_effect = response.trace.synthesizer_effect
    assert synth_effect is not None
    assert synth_effect.baseline_decision == baseline_decision
    assert synth_effect.final_decision == baseline_decision
    assert synth_effect.decision_changed is False
    assert synth_effect.fallback_used is True
    assert "decision_not_allowed" in synth_effect.validation_failures
    assert ("decision_promotion" in synth_effect.validation_failures) is expect_promotion
    assert response.critic_effect is not None
    assert response.critic_effect.decision_changed is False
    assert (
        evaluate_agentic_invariants(
            deterministic_response=baseline,
            agentic_response=response,
            trace=response.trace,
        )
        == []
    )


@pytest.mark.parametrize(
    ("revision_key_risks", "expected_reason"),
    [
        ([], "downgrade_requires_cited_risk"),
        (
            [
                {
                    "claim": "Customer concentration cited with fabricated chunk.",
                    "metric_ids": [],
                    "chunk_ids": [99999],
                    "warning_codes": [],
                }
            ],
            "unknown_chunk_citation",
        ),
        (
            [
                {
                    "claim": "Customer concentration cited with fabricated metric.",
                    "metric_ids": ["fabricated_metric:2026-09-08"],
                    "chunk_ids": [],
                    "warning_codes": [],
                }
            ],
            "unknown_metric_citation",
        ),
    ],
)
def test_revision_downgrade_rejects_empty_and_fabricated_citations(
    monkeypatch: pytest.MonkeyPatch,
    revision_key_risks: list[dict[str, Any]],
    expected_reason: str,
):
    baseline = _baseline_response("trade", score=9)
    workflow, synth_model = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.82,
                "thesis": "Initial explanation-only trade thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "watchlist",
                "confidence": 0.65,
                "thesis": "Downgrade to watchlist.",
                "key_reasons": [],
                "key_risks": revision_key_risks,
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_critic(proposed_decision=None, chunk_ids=[10]),
        fundamental_adjustment=-1,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert set(synth_model.calls[1]["allowed_decisions"]) == {"no_trade", "watchlist", "trade"}
    assert response.decision == "trade"
    assert response.trace is not None
    synth_effect = response.trace.synthesizer_effect
    assert synth_effect is not None
    assert synth_effect.final_decision == "trade"
    assert synth_effect.decision_changed is False
    assert expected_reason in synth_effect.validation_failures


def test_revision_downgrade_with_valid_citation_succeeds_and_records_reason_codes(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_response("trade", score=9)
    workflow, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.82,
                "thesis": "Initial trade thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "watchlist",
                "confidence": 0.65,
                "thesis": "Downgraded to watchlist due to customer concentration.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Customer concentration risk remains elevated.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_critic(proposed_decision=None, chunk_ids=[10]),
        fundamental_adjustment=-1,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.decision == "watchlist"
    assert response.trace is not None
    synth_effect = response.trace.synthesizer_effect
    assert synth_effect is not None
    assert synth_effect.baseline_decision == "trade"
    assert synth_effect.final_decision == "watchlist"
    assert synth_effect.decision_changed is True
    assert "obj_001" in synth_effect.downgrade_reason_codes
    assert response.critic_effect is not None
    assert response.critic_effect.decision_changed is True


def test_critic_revise_watchlist_blocks_no_trade_and_preserves_synth_effect_on_rejection(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_response("trade", score=9)
    initial_memo = {
        "proposed_decision": "trade",
        "confidence": 0.82,
        "thesis": "Initial trade thesis.",
        "key_reasons": [],
        "key_risks": [],
        "what_would_change": [],
    }

    # Subcase A: Revision LLM explicitly attempts "no_trade" despite Critic proposed_decision="watchlist".
    workflow_no_trade, synth_model = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            initial_memo,
            {
                "proposed_decision": "no_trade",
                "confidence": 0.50,
                "thesis": "Attempted deeper downgrade to no_trade.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Customer concentration risk remains elevated.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_critic(proposed_decision="watchlist", chunk_ids=[10]),
        fundamental_adjustment=-1,
    )
    resp_nt = workflow_no_trade.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    assert synth_model.calls[1]["allowed_decisions"] == ["watchlist"]
    assert resp_nt.decision == "watchlist"
    assert resp_nt.trace is not None
    assert resp_nt.trace.synthesizer_effect is not None
    assert "decision_not_allowed" in resp_nt.trace.synthesizer_effect.validation_failures
    assert resp_nt.critic_effect is not None
    assert resp_nt.critic_effect.final_decision == "watchlist"
    assert evaluate_agentic_invariants(deterministic_response=baseline, agentic_response=resp_nt, trace=resp_nt.trace) == []

    # Subcase B: Post-revision deterministic gate rejects revision (e.g., risk_number_mismatch).
    # Decision must stay "watchlist" and synthesizer_effect.final_decision must NOT be overwritten.
    workflow_gate_rej, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[initial_memo],
        critic_fn=_revise_critic(proposed_decision="watchlist", chunk_ids=[10]),
        fundamental_adjustment=-1,
    )

    def _tampered_revision(self, **kwargs):
        del self
        typed_req = kwargs["typed_request"]
        from app.services.decision_synthesizer import (
            DecisionMemoResult,
            DecisionMemoValidation,
            build_deterministic_fallback,
            render_decision_memo,
        )

        fb = build_deterministic_fallback(typed_req).model_copy(
            update={"thesis": "Stop loss adjusted to 80.0."}
        )
        return _DecisionRevisionResult(
            raw_output=render_decision_memo(fb, typed_req),
            token_usage={"total_token_count": 4},
            latency_ms=2.0,
            typed_request=typed_req,
            typed_result=DecisionMemoResult(
                response=fb,
                validation=DecisionMemoValidation(accepted=True),
                rendered_memo=render_decision_memo(fb, typed_req),
                used_fallback=False,
                model_name="offline-synth",
                prompt_version="decision-synthesizer.v1",
            ),
        )

    monkeypatch.setattr(AgenticAnalysisWorkflow, "_request_synthesis_revision", _tampered_revision)
    resp_rej = workflow_gate_rej.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    assert resp_rej.decision == "watchlist"
    assert resp_rej.critic_effect is not None
    assert resp_rej.critic_effect.final_decision == "watchlist"
    assert resp_rej.critic_effect.decision_changed is True
    assert resp_rej.trace is not None
    assert resp_rej.trace.synthesizer_effect is not None
    assert resp_rej.trace.synthesizer_effect.final_decision == "trade"
    assert resp_rej.trace.synthesizer_effect.decision_changed is False
    assert (
        evaluate_agentic_invariants(
            deterministic_response=baseline,
            agentic_response=resp_rej,
            trace=resp_rej.trace,
        )
        == []
    )


def test_critic_revise_watchlist_with_force_no_trade_still_forces_no_trade(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_response("trade", score=9)
    workflow, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.82,
                "thesis": "Initial trade thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "no_trade",
                "confidence": 0.50,
                "thesis": "Deterministic missing risk field forces no_trade.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Customer concentration risk remains elevated.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_critic(proposed_decision="watchlist", chunk_ids=[10]),
        fundamental_adjustment=-1,
    )

    monkeypatch.setattr(
        workflow_module,
        "evaluate_deterministic_objections",
        lambda *, request, baseline: [
            CritiqueObjection(
                objection_id="det:missing_trade_field:1",
                category="internal_inconsistency",
                severity="high",
                source="deterministic",
                claim="Trade draft is missing required field 'stop_loss'.",
                warning_codes=["missing_risk_field:stop_loss"],
            )
        ],
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.decision == "no_trade"
    assert response.critic_effect is not None
    assert response.critic_effect.final_decision == "no_trade"
    assert "guardrail_forced_no_trade" in response.critic_effect.reason_codes


def test_critic_revise_without_proposed_decision_still_allows_no_trade(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_response("trade", score=9)
    workflow, synth_model = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.82,
                "thesis": "Initial trade thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "no_trade",
                "confidence": 0.40,
                "thesis": "Escalated to no_trade on cited concentration risk.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Customer concentration risk remains elevated.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_critic(proposed_decision=None, chunk_ids=[10]),
        fundamental_adjustment=-1,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert set(synth_model.calls[1]["allowed_decisions"]) == {"no_trade", "watchlist", "trade"}
    assert response.decision == "no_trade"
    assert response.critic_effect is not None
    assert response.critic_effect.final_decision == "no_trade"
    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.final_decision == "no_trade"
    assert evaluate_agentic_invariants(deterministic_response=baseline, agentic_response=response, trace=response.trace) == []


def test_paper_trade_skip_detail_attribution_across_accept_revise_and_legacy():
    # Case 1: Critic accepted with soft penalty + DecisionSynthesizer downgraded
    payload_synth = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.70,
        "warnings": [],
        "trace_id": "skip-synth",
        "trace": {
            "critic_effect": {
                "status": "completed",
                "verdict": "accept",
                "applied_confidence_penalty": 0.05,
                "decision_changed": False,
                "proposed_decision": None,
            },
            "synthesizer_effect": {
                "contract": "typed",
                "prompt_version": "decision-synthesizer.v1",
                "fallback_used": False,
                "baseline_decision": "trade",
                "proposed_decision": "watchlist",
                "final_decision": "watchlist",
                "decision_changed": True,
                "downgrade_reason_codes": ["obj_001"],
                "validation_failures": [],
                "memo_hash": "abc",
            },
        },
    }
    sig_synth = parse_forseti_payload(payload_synth)[0]
    skip_synth = build_order_plan(sig_synth)
    assert isinstance(skip_synth, SkippedSignal)
    assert "DecisionSynthesizer" in skip_synth.detail
    assert "Critic verdict=accept" in skip_synth.detail

    # Case 2: Critic revised and decision_changed=True -> Critic attributed
    payload_critic = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.65,
        "warnings": [],
        "trace_id": "skip-critic",
        "trace": {
            "critic_effect": {
                "status": "completed",
                "verdict": "revise",
                "applied_confidence_penalty": 0.10,
                "decision_changed": True,
                "proposed_decision": "watchlist",
            },
            "synthesizer_effect": {
                "contract": "typed",
                "prompt_version": "decision-synthesizer.v1",
                "fallback_used": False,
                "baseline_decision": "trade",
                "proposed_decision": "trade",
                "final_decision": "watchlist",
                "decision_changed": True,
                "downgrade_reason_codes": ["obj_001"],
                "validation_failures": [],
                "memo_hash": "def",
            },
        },
    }
    sig_critic = parse_forseti_payload(payload_critic)[0]
    skip_critic = build_order_plan(sig_critic)
    assert isinstance(skip_critic, SkippedSignal)
    assert "Critic verdict=revise" in skip_critic.detail
    assert "DecisionSynthesizer" not in skip_critic.detail

    # Case 3: Legacy trace missing synthesizer_effect entirely + Critic accept
    payload_legacy_accept = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.65,
        "warnings": [],
        "trace_id": "skip-legacy-accept",
        "trace": {
            "critic_effect": {
                "status": "completed",
                "verdict": "accept",
                "applied_confidence_penalty": Decimal("0.05"),
                "decision_changed": False,
                "proposed_decision": None,
            },
        },
    }
    sig_legacy = parse_forseti_payload(payload_legacy_accept)[0]
    assert sig_legacy.synthesizer_decision_changed is None
    skip_legacy = build_order_plan(sig_legacy)
    assert isinstance(skip_legacy, SkippedSignal)
    assert "Critic accepted:" in skip_legacy.detail

    # Case 4: Legacy trace missing both effects
    payload_legacy_bare = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.65,
        "warnings": [],
        "trace_id": "skip-legacy-bare",
    }
    sig_bare = parse_forseti_payload(payload_legacy_bare)[0]
    skip_bare = build_order_plan(sig_bare)
    assert isinstance(skip_bare, SkippedSignal)
    assert skip_bare.detail == "Forseti decision is 'watchlist'; only 'trade' opens a position."
