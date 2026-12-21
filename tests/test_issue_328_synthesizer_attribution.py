"""Black-box acceptance tests for Issue #328: Synthesizer downgrade control, attribution & consistency."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import json
import socket
from types import SimpleNamespace
from typing import Any

import pytest

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.blackboard import _DecisionRevisionResult
from agents.orchestration.workflow import AgenticAnalysisWorkflow
from app.domain.fundamentals import DeterministicFundamentalAnalysis, FundamentalRuleResult
from app.domain.technicals import DeterministicTechnicalAnalysis, TechnicalRuleResult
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
from scripts.paper_trading.models import CriticSummary, SkippedSignal
from scripts.paper_trading.planner import build_order_plan, parse_forseti_payload

AS_OF = date(2026, 9, 8)
SNAPSHOT_AT = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)


def _poison_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _baseline_trade_9() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        confidence=0.82,
        reasons=["revenue_growth: strong", "close_vs_sma50: passed"],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id="det-328-trace",
        entry_range=(100.0, 102.0),
        stop_loss=95.0,
        take_profit=(112.0, 118.0),
        risk_reward=2.5,
        position_size_eur=1000.0,
        shares=10,
        position_size_usd=1100.0,
        fx_usd_per_eur=1.1,
        account_size_eur=10000.0,
        time_stop_at=date(2026, 10, 30),
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed",
            detail="score 9/11, missing: none",
            checklist_score=9,
            debug_reason="checklist/checklist_passed: score 9/11, missing: none",
        ),
    )


def _fundamental_request(run_id: str) -> FundamentalAnalysisRequest:
    return FundamentalAnalysisRequest(
        run_id=run_id,
        context_hash="fund-hash-328",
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


def _fundamental_assessment(run_id: str, adjustment: int = -1) -> FundamentalAssessmentResult:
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
            context_hash="fund-hash-328",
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
        context_hash="tech-hash-328",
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
            context_hash="tech-hash-328",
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
    model_name = "offline-328-synth"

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
    fundamental_adjustment: int = -1,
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


@pytest.mark.parametrize("attempted_decision", ["watchlist", "no_trade"])
def test_initial_synthesis_blocks_unrequested_downgrade_and_attributes_layers(
    monkeypatch: pytest.MonkeyPatch,
    attempted_decision: str,
):
    baseline = _baseline_trade_9()

    def _accept_critic(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="accept",
                proposed_confidence_penalty=0.05,
                summary="Soft note only.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    workflow, synth_model = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": attempted_decision,
                "confidence": 0.60,
                "thesis": "Attempted unrequested downgrade.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
        ],
        critic_fn=_accept_critic,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert synth_model.calls[0]["allowed_decisions"] == ["trade"]
    assert response.decision == "trade"
    assert response.entry_range == baseline.entry_range
    assert response.stop_loss == baseline.stop_loss
    assert response.take_profit == baseline.take_profit
    assert response.risk_reward == baseline.risk_reward
    assert response.position_size_eur == baseline.position_size_eur
    assert response.trace is not None
    synth_effect = response.trace.synthesizer_effect
    assert synth_effect is not None
    assert synth_effect.baseline_decision == "trade"
    assert synth_effect.final_decision == "trade"
    assert synth_effect.decision_changed is False
    assert synth_effect.fallback_used is True
    assert "decision_not_allowed" in synth_effect.validation_failures
    assert response.critic_effect is not None
    assert response.critic_effect.verdict == "accept"
    assert response.critic_effect.baseline_decision == "trade"
    assert response.critic_effect.final_decision == "trade"
    assert response.critic_effect.decision_changed is False
    assert response.critic_effect.applied_confidence_penalty == pytest.approx(0.05)
    assert evaluate_agentic_invariants(deterministic_response=baseline, agentic_response=response, trace=response.trace) == []


def test_critic_revise_watchlist_ceiling_bounds_fallback_and_rejected_revision(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_trade_9()

    def _revise_to_watchlist(self, critique_request):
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
                        claim="Customer concentration conflict requires watchlist.",
                        metric_ids=["revenue_growth"],
                    )
                ],
                proposed_decision="watchlist",
                proposed_confidence_penalty=0.10,
                revision_instructions="Downgrade to watchlist and cite concentration.",
                revision_objection_ids=["obj_001"],
                summary="Revise to watchlist.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    initial_memo = {
        "proposed_decision": "trade",
        "confidence": 0.72,
        "thesis": "Initial explanation-only trade thesis.",
        "key_reasons": [],
        "key_risks": [],
        "what_would_change": [],
    }

    # Subcase 1: Revision synthesis fails validation/parses invalid JSON -> fallback stays bounded at watchlist.
    workflow_fb, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[initial_memo, "NOT_JSON_REVISION"],
        critic_fn=_revise_to_watchlist,
    )
    resp_fb = workflow_fb.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    assert resp_fb.decision == "watchlist"
    assert resp_fb.critic_effect is not None
    assert resp_fb.critic_effect.baseline_decision == "trade"
    assert resp_fb.critic_effect.final_decision == "watchlist"
    assert resp_fb.critic_effect.decision_changed is True
    assert resp_fb.trace is not None
    assert evaluate_agentic_invariants(deterministic_response=baseline, agentic_response=resp_fb, trace=resp_fb.trace) == []

    # Subcase 2: Revision request errors/rejects -> decision stays bounded at watchlist, not trade or no_trade.
    workflow_rej, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[initial_memo],
        critic_fn=_revise_to_watchlist,
    )
    monkeypatch.setattr(
        AgenticAnalysisWorkflow,
        "_request_synthesis_revision",
        lambda self, **kwargs: _DecisionRevisionResult(
            raw_output="",
            token_usage={},
            latency_ms=1.0,
            error_reason="revision_failed",
            error_detail="simulated failure",
        ),
    )
    resp_rej = workflow_rej.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
    assert resp_rej.decision == "watchlist"
    assert resp_rej.critic_effect is not None
    assert resp_rej.critic_effect.baseline_decision == "trade"
    assert resp_rej.critic_effect.final_decision == "watchlist"
    assert resp_rej.critic_effect.decision_changed is True
    assert resp_rej.trace is not None
    assert evaluate_agentic_invariants(deterministic_response=baseline, agentic_response=resp_rej, trace=resp_rej.trace) == []


def test_critic_revision_valid_downgrade_records_downgrade_reason_codes(
    monkeypatch: pytest.MonkeyPatch,
):
    baseline = _baseline_trade_9()

    def _revise_to_watchlist(self, critique_request):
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
                        claim="Customer concentration risk requires downgrade.",
                        chunk_ids=[10],
                    )
                ],
                proposed_decision="watchlist",
                proposed_confidence_penalty=0.10,
                revision_instructions="Downgrade to watchlist citing chunk 10.",
                revision_objection_ids=["obj_001"],
                summary="Revise to watchlist.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    workflow, _ = _setup_workflow(
        monkeypatch,
        baseline=baseline,
        synth_outputs=[
            {
                "proposed_decision": "trade",
                "confidence": 0.72,
                "thesis": "Initial trade thesis.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            {
                "proposed_decision": "watchlist",
                "confidence": 0.62,
                "thesis": "Downgraded to watchlist due to concentration risk.",
                "key_reasons": [],
                "key_risks": [
                    {
                        "claim": "Customer concentration risk requires downgrade.",
                        "metric_ids": [],
                        "chunk_ids": [10],
                        "warning_codes": [],
                    }
                ],
                "what_would_change": [],
            },
        ],
        critic_fn=_revise_to_watchlist,
    )

    response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))

    assert response.decision == "watchlist"
    assert response.trace is not None
    synth_effect = response.trace.synthesizer_effect
    assert synth_effect is not None
    assert synth_effect.final_decision == "watchlist"
    assert synth_effect.decision_changed is True
    assert len(synth_effect.downgrade_reason_codes) >= 1
    assert response.critic_effect is not None
    assert response.critic_effect.decision_changed is True


def test_critic_summary_blocks_auto_execute_and_skip_detail_attribution():
    soft_accept = CriticSummary(
        status="completed",
        verdict="accept",
        applied_confidence_penalty=Decimal("0.05"),
        decision_changed=False,
        proposed_decision=None,
    )
    assert soft_accept.blocks_auto_execute is False

    payload = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.70,
        "reasons": ["close_vs_sma50: passed"],
        "warnings": [],
        "engine_version": "v1.rules.1",
        "trace_id": "trace-skip-328",
        "trace": {
            "run_id": "trace-skip-328",
            "ticker": "NVDA",
            "critic_effect": {
                "mode": "enforced",
                "accepted": True,
                "status": "completed",
                "verdict": "accept",
                "applied_confidence_penalty": 0.05,
                "decision_changed": False,
                "proposed_decision": None,
                "baseline_decision": "watchlist",
                "final_decision": "watchlist",
                "baseline_confidence": 0.75,
                "final_confidence": 0.70,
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
                "memo_hash": "abc123",
            },
        },
    }

    signals = parse_forseti_payload(payload)
    assert len(signals) == 1
    result = build_order_plan(signals[0])
    assert isinstance(result, SkippedSignal)
    assert result.reason == "decision_watchlist"
    assert "DecisionSynthesizer" in result.detail
    assert "Critic flagged" not in result.detail


def test_repeated_borderline_consistency_and_zero_temperature_default(
    monkeypatch: pytest.MonkeyPatch,
):
    assert Settings(_env_file=None).AGENT_MODEL_TEMPERATURE == pytest.approx(0.0)

    baseline = _baseline_trade_9()

    def _accept_critic(self, critique_request):
        del self
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=critique_request.run_id,
                context_hash=critique_request.context_hash,
                status="completed",
                verdict="accept",
                proposed_confidence_penalty=0.05,
                summary="Acceptable borderline trade.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    decisions: list[str] = []
    for run_idx in range(5):
        attempted = "watchlist" if run_idx % 2 == 0 else "trade"
        workflow, _ = _setup_workflow(
            monkeypatch,
            baseline=baseline,
            synth_outputs=[
                {
                    "proposed_decision": attempted,
                    "confidence": 0.72,
                    "thesis": "Borderline score 8 trade.",
                    "key_reasons": [],
                    "key_risks": [],
                    "what_would_change": [],
                }
            ],
            critic_fn=_accept_critic,
        )
        response = workflow.analyze("NVDA", request=AnalyzeRequest(ticker="NVDA", as_of_date=AS_OF))
        decisions.append(response.decision)
        assert response.critic_effect is not None
        assert response.critic_effect.decision_changed is False
        summary = CriticSummary(
            status=response.critic_effect.status,
            verdict=response.critic_effect.verdict,
            applied_confidence_penalty=Decimal(str(response.critic_effect.applied_confidence_penalty)),
            decision_changed=response.critic_effect.decision_changed,
            proposed_decision=response.critic_effect.proposed_decision,
        )
        assert summary.blocks_auto_execute is False
        assert response.trace is not None
        assert (
            evaluate_agentic_invariants(
                deterministic_response=baseline,
                agentic_response=response,
                trace=response.trace,
            )
            == []
        )

    assert decisions == ["trade"] * 5
