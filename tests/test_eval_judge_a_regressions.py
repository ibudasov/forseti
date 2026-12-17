"""Black-box regression tests for the 4 Release Eval #49855646941 Judge A failures."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import json
import socket
from types import SimpleNamespace
from typing import Any

import pytest

from agents.config import load_agent_config
import agents.orchestration.workflow as workflow_module
from agents.orchestration.workflow import AgenticAnalysisWorkflow
from app.db.models import AgentRun, AgentRunStep, PriceBar
from app.domain.fundamentals import FundamentalSnapshotData, analyze_fundamentals
from app.schemas.analyze import AnalysisTrace, AnalyzeRequest, AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import AnalystFinding, AnalystView
from app.schemas.synthesis import DecisionSynthesisRequest
from app.services.decision_synthesizer import (
    DecisionSynthesizer,
    ModelOutput,
    RetryableModelError,
    build_decision_synthesis_request,
    build_deterministic_fallback,
    validate_decision_memo,
)
from app.services.system_judge_projections import (
    build_projection_from_run_steps,
    build_projection_from_trace,
)
from app.services.system_judges import build_judge_a_prompt
from app.services.vetoes import check_vetoes
from app.settings import Settings


class _ScriptedSynthesizerModel:
    model_name = "offline-synthesizer"

    def __init__(self, outputs: list[str | Exception]) -> None:
        self._outputs = list(outputs)
        self.calls = 0
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> ModelOutput:
        self.calls += 1
        self.prompts.append(prompt)
        outcome = self._outputs.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return ModelOutput(text=outcome, token_usage={"total_token_count": 10})


class _NoopLlmIoRecorder:
    enabled = False

    def record_run_config(self, config: Any) -> None:
        del config

    def record_agent_prompts(self, registry: Any) -> None:
        del registry

    def record_user_message(self, message: str) -> None:
        del message

    def record_event(self, index: int, event: Any) -> None:
        del index, event

    def record_summary(self, payload: Any) -> None:
        del payload


def _poison_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Live network calls are forbidden in offline regression tests.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _oklo_request() -> DecisionSynthesisRequest:
    fund_view = AnalystView(
        agent_name="fundamental_analyst",
        status="completed",
        overall_signal="negative",
        findings=[
            AnalystFinding(
                finding_id="f1",
                category="profitability",
                direction="negative",
                materiality="high",
                claim=(
                    "The company has consistently reported negative net income and operating income "
                    "over the past several fiscal years, indicating a lack of profitability."
                ),
                metric_ids=["operating_income:FY:2025-12-31"],
                source_agent="fundamental_analyst",
            ),
            AnalystFinding(
                finding_id="f2",
                category="cash_flow_quality",
                direction="negative",
                materiality="high",
                claim=(
                    "The company is experiencing significant negative free cash flow, which is "
                    "increasing over time, suggesting substantial cash burn."
                ),
                metric_ids=["free_cash_flow:FY:2025-12-31"],
                source_agent="fundamental_analyst",
            ),
            AnalystFinding(
                finding_id="f5",
                category="profitability",
                direction="negative",
                materiality="high",
                claim="The company's margins are negative, indicating that its costs exceed its revenues.",
                metric_ids=["margins:2026-12-16"],
                chunk_ids=[101],
                source_agent="fundamental_analyst",
            ),
        ],
        summary="Persistent unprofitability, negative margins, and increasing cash burn.",
    )
    tech_view = AnalystView(
        agent_name="technical_analyst",
        status="completed",
        overall_signal="strong_negative",
        findings=[
            AnalystFinding(
                finding_id="t1",
                category="trend",
                direction="negative",
                materiality="high",
                claim="Price is trading significantly below both the 50-day and 200-day simple moving averages.",
                metric_ids=["close_vs_sma200:2026-12-15"],
                source_agent="technical_analyst",
            )
        ],
        summary="Strong bearish trend below key moving averages.",
    )
    return build_decision_synthesis_request(
        run_id="ea654452-ec7c-47b0-b34f-afc1020538aa",
        ticker="OKLO",
        as_of_date=date(2026, 12, 16),
        snapshot_at=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
        baseline_decision="no_trade",
        baseline_confidence=0.0,
        reasons=["deep_below_sma200: close: 18.23 < 41.01 (0.90 * sma_200)"],
        warnings=["deep_below_sma200: close 18.23 < 41.01 (0.90 * sma_200)"],
        diagnosis=DecisionDiagnosis(
            stage="hard_veto",
            rule_id="deep_below_sma200",
            detail="close: 18.23 < 41.01 (0.90 * sma_200)",
            debug_reason="hard_veto/deep_below_sma200: close 18.23 < 41.01",
        ),
        analyst_views=[fund_view, tech_view],
        known_metric_ids=[
            "close_vs_sma200:2026-12-15",
            "free_cash_flow:FY:2025-12-31",
            "margins:2026-12-16",
            "operating_income:FY:2025-12-31",
        ],
        known_chunk_ids=[101],
        known_warning_codes=["deep_below_sma200"],
        allowed_decisions=["no_trade"],
        max_confidence=0.0,
    )


def _oklo_memo_payload(
    request: DecisionSynthesisRequest,
    *,
    include_f5: bool,
) -> str:
    risks: list[dict[str, Any]] = [
        {
            "claim": "The company has consistently reported negative net income and operating income.",
            "metric_ids": ["operating_income:FY:2025-12-31"],
            "chunk_ids": [],
            "warning_codes": [],
        },
        {
            "claim": "The company is experiencing significant negative free cash flow and cash burn.",
            "metric_ids": ["free_cash_flow:FY:2025-12-31"],
            "chunk_ids": [],
            "warning_codes": [],
        },
        {
            "claim": "Price is trading significantly below both the 50-day and 200-day simple moving averages.",
            "metric_ids": ["close_vs_sma200:2026-12-15"],
            "chunk_ids": [],
            "warning_codes": [],
        },
    ]
    if include_f5:
        risks.append(
            {
                "claim": "The company's margins are negative, indicating that its costs exceed its revenues.",
                "metric_ids": ["margins:2026-12-16"],
                "chunk_ids": [101],
                "warning_codes": [],
            }
        )
    return json.dumps(
        {
            "schema_version": "1.0",
            "run_id": request.run_id,
            "context_hash": request.context_hash,
            "proposed_decision": "no_trade",
            "confidence": 0.0,
            "thesis": (
                "Persistent unprofitability, increasing cash burn, and a strong bearish technical trend "
                "support a no_trade stance."
            ),
            "key_reasons": [],
            "key_risks": risks,
            "what_would_change": [
                {
                    "claim": "Sustained improvement in profitability, cash flow, and trend above key SMAs.",
                    "metric_ids": ["operating_income:FY:2025-12-31", "close_vs_sma200:2026-12-15"],
                    "chunk_ids": [],
                    "warning_codes": ["deep_below_sma200"],
                }
            ],
        }
    )


def _lmt_fallback_request(*, include_risk_flag: bool) -> DecisionSynthesisRequest:
    fund_view = AnalystView(
        agent_name="fundamental_analyst",
        status="completed",
        overall_signal="neutral",
        findings=[
            AnalystFinding(
                finding_id="f1",
                category="balance_sheet",
                direction="negative",
                materiality="medium",
                claim="The debt-to-equity ratio of 2.04 exceeds the maximum acceptable threshold of 1.00.",
                metric_ids=["debt_to_equity:2026-09-30"],
                source_agent="fundamental_analyst",
            ),
            AnalystFinding(
                finding_id="f2",
                category="growth_quality",
                direction="negative",
                materiality="medium",
                claim="Revenue growth of 11.3% is below the deterministic threshold.",
                metric_ids=["revenue_growth:2026-09-30"],
                source_agent="fundamental_analyst",
            ),
            AnalystFinding(
                finding_id="f3",
                category="cash_flow_quality",
                direction="positive",
                materiality="medium",
                claim="Free cash flow remains positive.",
                metric_ids=["free_cash_flow:2026-09-30"],
                source_agent="fundamental_analyst",
            ),
            AnalystFinding(
                finding_id="f4",
                category="profitability",
                direction="negative",
                materiality="low",
                claim="Operating margin softened slightly quarter-over-quarter.",
                metric_ids=["margins:2026-09-30"],
                source_agent="fundamental_analyst",
            ),
        ],
        summary="Positive free cash flow offset by elevated leverage and below-threshold revenue growth.",
    )
    views = [fund_view]
    known_metrics = [
        "debt_to_equity:2026-09-30",
        "free_cash_flow:2026-09-30",
        "margins:2026-09-30",
        "revenue_growth:2026-09-30",
    ]
    if include_risk_flag:
        views.append(
            AnalystView(
                agent_name="technical_analyst",
                status="completed",
                overall_signal="negative",
                findings=[
                    AnalystFinding(
                        finding_id="rf1",
                        category="momentum",
                        direction="negative",
                        materiality="medium",
                        claim="The 14-day RSI is 44.5246, which is outside the healthy range of [45, 65].",
                        metric_ids=["rsi_14:2026-12-15"],
                        source_agent="technical_analyst",
                        origin="risk_flag",
                    )
                ],
                summary="Weakening momentum with RSI outside the healthy range.",
            )
        )
        known_metrics.append("rsi_14:2026-12-15")
    return build_decision_synthesis_request(
        run_id="1a4fc1f7-81a3-4b5d-89d0-070e2b5429cf",
        ticker="LMT",
        as_of_date=date(2026, 12, 16),
        snapshot_at=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
        baseline_decision="no_trade",
        baseline_confidence=0.36,
        reasons=["fcf: 4200000000.00 > 0", "eps_trend: 1.50 > 0.00 min"],
        warnings=[],
        analyst_views=views,
        known_metric_ids=known_metrics,
        known_chunk_ids=[],
        known_warning_codes=[],
        allowed_decisions=["no_trade"],
        max_confidence=0.36,
    )


def _run_offline_workflow(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ticker: str,
    run_id: str,
    baseline: AnalyzeResponse,
) -> tuple[AnalyzeResponse, AnalysisTrace]:
    _poison_network(monkeypatch)
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="off",
        TECHNICAL_AGENT_MODE="off",
        CRITIC_MODE="off",
        AGENT_MAX_RETRIES=0,
    )
    monkeypatch.setattr(workflow_module, "get_settings", lambda: settings)
    monkeypatch.setattr(workflow_module, "uuid4", lambda: run_id)
    monkeypatch.setattr(
        workflow_module,
        "resolve_ticker",
        lambda ref: SimpleNamespace(is_valid=True, ticker=ticker, error=None),
    )
    monkeypatch.setattr(
        workflow_module,
        "analyze_request",
        lambda req, engine=None: baseline.model_copy(deep=True),
    )
    monkeypatch.setattr(AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    synth_model = _ScriptedSynthesizerModel([])

    def _echo_synth(prompt: str) -> ModelOutput:
        payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
        synth_model.calls += 1
        synth_model.prompts.append(prompt)
        return ModelOutput(
            text=json.dumps(
                {
                    "schema_version": "1.0",
                    "run_id": payload["run_id"],
                    "context_hash": payload["context_hash"],
                    "proposed_decision": payload["baseline_decision"],
                    "confidence": payload["baseline_confidence"],
                    "thesis": "Offline deterministic baseline synthesis.",
                    "key_reasons": [],
                    "key_risks": [],
                    "what_would_change": [],
                }
            ),
            token_usage={"total_token_count": 5},
        )

    monkeypatch.setattr(synth_model, "generate", _echo_synth)
    workflow = AgenticAnalysisWorkflow(
        load_agent_config(settings),
        engine=None,
        embedding_client=None,
        decision_synthesizer=DecisionSynthesizer(model_port=synth_model, max_retries=0),
        llm_io_recorder=_NoopLlmIoRecorder(),
    )
    response = workflow.analyze(
        ticker,
        request=AnalyzeRequest(ticker=ticker, as_of_date=date(2026, 12, 16)),
    )
    assert response.trace is not None
    return response, response.trace


def _orm_inputs_from_trace(trace: AnalysisTrace) -> tuple[AgentRun, list[AgentRunStep]]:
    run = AgentRun(
        run_id=trace.run_id,
        ticker=trace.ticker,
        created_at=datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc),
        as_of_date=trace.as_of_date,
        final_decision=trace.final_decision,
        warnings=list(trace.warnings),
        entered_agent_layer=trace.entered_agent_layer,
        fundamental_agent_effect=(
            trace.fundamental_agent_effect.model_dump(mode="json")
            if trace.fundamental_agent_effect
            else None
        ),
        technical_agent_effect=(
            trace.technical_agent_effect.model_dump(mode="json")
            if trace.technical_agent_effect
            else None
        ),
        critic_effect=trace.critic_effect.model_dump(mode="json") if trace.critic_effect else None,
        synthesizer_effect=(
            trace.synthesizer_effect.model_dump(mode="json") if trace.synthesizer_effect else None
        ),
    )
    orm_steps = [
        AgentRunStep(id=index, run_id=trace.run_id, **step.model_dump())
        for index, step in enumerate(trace.steps, start=1)
    ]
    return run, orm_steps


# ---------------------------------------------------------------------------
# Pattern 1: ea654452 (OKLO) — dropped_high_risk (f5 negative margins)
# ---------------------------------------------------------------------------


def test_ea654452_oklo_preserves_dropped_f5_with_zero_retries():
    request = _oklo_request()
    model = _ScriptedSynthesizerModel([_oklo_memo_payload(request, include_f5=False)])

    result = DecisionSynthesizer(model_port=model, max_retries=0).synthesize(request)

    assert model.calls == 1
    assert result.used_fallback is False
    assert result.validation.accepted is True
    assert validate_decision_memo(result.response, request).accepted is True
    assert len(result.response.key_risks) == 4
    assert any("margins are negative" in item.claim for item in result.response.key_risks)
    f5_item = next(item for item in result.response.key_risks if "margins are negative" in item.claim)
    assert f5_item.metric_ids == ["margins:2026-12-16"]
    assert f5_item.chunk_ids == [101]
    assert "margins are negative" in result.rendered_memo


def test_ea654452_oklo_retries_then_preserves_f5_when_max_retries_positive():
    request = _oklo_request()
    model = _ScriptedSynthesizerModel(
        [
            _oklo_memo_payload(request, include_f5=False),
            _oklo_memo_payload(request, include_f5=True),
        ]
    )

    result = DecisionSynthesizer(model_port=model, max_retries=1).synthesize(request)

    assert model.calls == 2
    assert "finding_id=f5" in model.prompts[1]
    assert "margins:2026-12-16" in model.prompts[1]
    assert result.used_fallback is False
    assert result.validation.accepted is True
    assert len(result.response.key_risks) == 4
    assert any("margins are negative" in item.claim for item in result.response.key_risks)


def test_ea654452_oklo_recovers_and_enforces_f5_when_retry_fails():
    request = _oklo_request()
    model = _ScriptedSynthesizerModel(
        [
            _oklo_memo_payload(request, include_f5=False),
            RetryableModelError("transient_timeout"),
        ]
    )

    result = DecisionSynthesizer(model_port=model, max_retries=1).synthesize(request)

    assert model.calls == 2
    assert result.used_fallback is False
    assert result.validation.accepted is True
    assert len(result.response.key_risks) == 4
    assert any("margins are negative" in item.claim for item in result.response.key_risks)


# ---------------------------------------------------------------------------
# Pattern 2: 1a4fc1f7 (LMT) — deterministic fallback preserves rf1 & mediums
# ---------------------------------------------------------------------------


def test_1a4fc1f7_lmt_deterministic_fallback_preserves_rf1_risk_flag_with_valid_citations():
    request = _lmt_fallback_request(include_risk_flag=True)
    failing_model = _ScriptedSynthesizerModel([RetryableModelError("provider_timeout")])

    result = DecisionSynthesizer(model_port=failing_model, max_retries=0).synthesize(request)

    assert result.used_fallback is True
    assert result.response.proposed_decision == "no_trade"
    assert result.response.key_risks
    risk_claims = [item.claim for item in result.response.key_risks]
    assert any("44.5246" in claim and "outside the healthy range" in claim for claim in risk_claims)

    rf1_item = next(item for item in result.response.key_risks if "44.5246" in item.claim)
    assert rf1_item.metric_ids == ["rsi_14:2026-12-15"]
    assert set(rf1_item.metric_ids) <= set(request.known_metric_ids)
    for item in [*result.response.key_risks, *result.response.what_would_change]:
        assert item.metric_ids or item.chunk_ids or item.warning_codes
    risks_validation = validate_decision_memo(
        result.response.model_copy(update={"key_reasons": []}),
        request,
    )
    assert risks_validation.accepted is True


def test_1a4fc1f7_lmt_deterministic_fallback_preserves_medium_negatives_when_risks_empty():
    request = _lmt_fallback_request(include_risk_flag=False)

    fallback = build_deterministic_fallback(request)

    assert fallback.key_risks
    risk_claims = [item.claim for item in fallback.key_risks]
    assert any("debt-to-equity ratio of 2.04" in claim for claim in risk_claims)
    assert any("Revenue growth of 11.3%" in claim for claim in risk_claims)
    assert not any("Operating margin softened slightly" in claim for claim in risk_claims)
    for item in fallback.key_risks:
        assert item.metric_ids
        assert set(item.metric_ids) <= set(request.known_metric_ids)


# ---------------------------------------------------------------------------
# Pattern 3: d9f37674 (LMT) — eps_trend deterministic reason & no warning leak
# ---------------------------------------------------------------------------


def test_d9f37674_lmt_exposes_eps_trend_and_isolates_workflow_warnings(monkeypatch: pytest.MonkeyPatch):
    fund_analysis = analyze_fundamentals(
        "LMT",
        FundamentalSnapshotData(
            has_snapshot=True,
            as_of_date=date(2026, 12, 16),
            revenue_growth=Decimal("0.113"),
            fcf=Decimal("4200000000"),
            debt_to_equity=Decimal("2.04"),
            eps_trend=Decimal("1.50"),
            margins=Decimal("0.08"),
            currency="USD",
        ),
    )
    eps_reason = next(
        f"{rule.rule_id}: {rule.explanation}"
        for rule in fund_analysis.rule_results
        if rule.rule_id == "eps_trend" and rule.status == "passed"
    )
    baseline = AnalyzeResponse(
        ticker="LMT",
        decision="no_trade",
        confidence=0.45,
        reasons=[eps_reason, "fcf: 4200000000.00 > 0"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="d9f37674-8bc3-4e7a-9cb2-a1afad091568",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="score_below_trade",
            detail="score 5/11, missing: none",
            checklist_score=5,
            debug_reason="checklist/score_below_trade: score 5/11, missing: none",
        ),
    )

    response, trace = _run_offline_workflow(
        monkeypatch,
        ticker="LMT",
        run_id="d9f37674-8bc3-4e7a-9cb2-a1afad091568",
        baseline=baseline,
    )
    # Ensure workflow warnings exist on trace/ORM run (e.g. retriever_tool_unavailable + narration degraded).
    assert "retriever_tool_unavailable" in trace.warnings
    augmented_trace = trace.model_copy(
        update={"warnings": [*trace.warnings, "agent_narration_degraded: non-deterministic warning"]}
    )

    det_step = next(step for step in augmented_trace.steps if step.agent_name == "deterministic_pipeline")
    assert det_step.output is not None
    assert eps_reason in det_step.output["reasons"]
    assert det_step.output["warning_codes"] == []

    run, orm_steps = _orm_inputs_from_trace(augmented_trace)
    from_trace = build_projection_from_trace(augmented_trace, response=response)
    from_orm = build_projection_from_run_steps(run, orm_steps, response=response)
    assert from_orm == from_trace
    assert eps_reason in from_trace.deterministic_reasons
    assert from_trace.deterministic_warning_codes == []

    prompt = build_judge_a_prompt(from_trace)
    payload = json.loads(prompt.split("Input:\n", 1)[1])
    assert eps_reason in payload["deterministic_reasons"]
    assert payload["deterministic_warning_codes"] == []
    assert "eps_trend" in json.dumps(payload["deterministic_reasons"])


# ---------------------------------------------------------------------------
# Pattern 4: f7d4939f (NVDA) — deep_below_sma200 veto context in Judge A
# ---------------------------------------------------------------------------


def test_f7d4939f_nvda_exposes_deep_below_sma200_veto_in_projection_and_judge_a_prompt(
    monkeypatch: pytest.MonkeyPatch,
):
    latest_bar = PriceBar(
        security_id=1,
        bar_date=date(2026, 12, 15),
        open=Decimal("85.00"),
        high=Decimal("86.00"),
        low=Decimal("84.00"),
        close=Decimal("85.00"),
        volume=1_000_000,
    )
    veto = check_vetoes(
        rsi=Decimal("28.0"),
        latest_bar=latest_bar,
        vix_close=Decimal("22.0"),
        next_earnings=None,
        sma_200=Decimal("100.00"),
        today=date(2026, 12, 16),
    )
    assert veto is not None
    assert veto.rule_id == "deep_below_sma200"
    assert "0.90 * sma_200" in veto.detail

    veto_text = f"{veto.rule_id}: {veto.detail}"
    baseline = AnalyzeResponse(
        ticker="NVDA",
        decision="no_trade",
        confidence=0.0,
        reasons=[veto_text],
        warnings=[veto_text],
        engine_version="v1.rules.0",
        trace_id="f7d4939f-ef5f-431b-abc3-91c24eed2cc0",
        diagnosis=DecisionDiagnosis(
            stage="hard_veto",
            rule_id=veto.rule_id,
            detail=veto.detail,
            checklist_score=4,
            debug_reason=f"hard_veto/{veto.rule_id}: {veto.detail}",
        ),
    )

    response, trace = _run_offline_workflow(
        monkeypatch,
        ticker="NVDA",
        run_id="f7d4939f-ef5f-431b-abc3-91c24eed2cc0",
        baseline=baseline,
    )
    assert "retriever_tool_unavailable" in trace.warnings

    det_step = next(step for step in trace.steps if step.agent_name == "deterministic_pipeline")
    assert det_step.output is not None
    assert det_step.output["warning_codes"] == ["deep_below_sma200"]
    assert veto_text in det_step.output["reasons"]
    assert det_step.output["diagnosis"]["rule_id"] == "deep_below_sma200"

    run, orm_steps = _orm_inputs_from_trace(trace)
    from_trace = build_projection_from_trace(trace, response=response)
    from_orm = build_projection_from_run_steps(run, orm_steps, response=response)
    assert from_orm == from_trace
    assert from_trace.deterministic_warning_codes == ["deep_below_sma200"]
    assert "retriever_tool_unavailable" not in from_trace.deterministic_warning_codes
    assert veto_text in from_trace.deterministic_reasons
    assert from_trace.deterministic_diagnosis is not None
    assert from_trace.deterministic_diagnosis["stage"] == "hard_veto"
    assert from_trace.deterministic_diagnosis["rule_id"] == "deep_below_sma200"
    assert "0.90 * sma_200" in str(from_trace.deterministic_diagnosis["detail"])

    prompt = build_judge_a_prompt(from_trace)
    payload = json.loads(prompt.split("Input:\n", 1)[1])
    assert payload["deterministic_warning_codes"] == ["deep_below_sma200"]
    assert veto_text in payload["deterministic_reasons"]
    assert payload["deterministic_diagnosis"]["rule_id"] == "deep_below_sma200"
    assert "0.90 * sma_200" in payload["deterministic_diagnosis"]["detail"]
