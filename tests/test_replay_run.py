"""Offline unit tests for scripts.replay_run."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.constants import (
    ANALYSIS_RESPONSE_KEY,
    DECISION_MEMO_RESULT_KEY,
    DECISION_SYNTHESIS_REQUEST_KEY,
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    SYNTHESIZER_EFFECT_KEY,
)
from agents.orchestration.registry import AgentRegistry
from agents.orchestration.typed_view_agent import NEUTRAL_FUNDAMENTAL_VIEW, NEUTRAL_TECHNICAL_VIEW
from app.schemas.analyze import AnalyzeResponse
from app.schemas.memo import SynthesizerEffect
from app.schemas.synthesis import DecisionMemoResponse, DecisionMemoResult, DecisionMemoValidation
from app.services.decision_synthesizer import build_decision_memo, memo_hash, render_decision_memo
from app.services.synthesis_context import build_synthesis_request
from app.settings import Settings
from scripts import replay_run


def _base_response() -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.6,
        reasons=["revenue_growth: ok"],
        warnings=["stale_price_data"],
        engine_version="v1.rules.0",
        trace_id="replay-linear",
    )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _synthesizer_state_delta(base_response: AnalyzeResponse) -> tuple[str, dict]:
    as_of = date(2026, 3, 1)
    synth_request = build_synthesis_request(
        run_id="recorded-run-1",
        response=base_response,
        analyst_views=[],
        as_of_date=as_of,
        snapshot_at=datetime(2026, 3, 1, 23, 59, 59, tzinfo=timezone.utc),
    )
    memo_resp = DecisionMemoResponse(
        run_id=synth_request.run_id,
        context_hash=synth_request.context_hash,
        proposed_decision=base_response.decision,
        confidence=base_response.confidence,
        thesis="Recorded replay synthesis.",
    )
    rendered = render_decision_memo(memo_resp, synth_request)
    memo_result = DecisionMemoResult(
        response=memo_resp,
        validation=DecisionMemoValidation(accepted=True),
        rendered_memo=rendered,
        used_fallback=False,
        raw_output=memo_resp.model_dump_json(),
        latency_ms=0.0,
        token_usage={},
        model_name="replay-fixture",
        prompt_version="decision-synthesizer.v1",
    )
    memo = build_decision_memo(memo_resp, synth_request)
    updated_response = base_response.model_copy(update={"memo": memo})
    effect = SynthesizerEffect(
        contract="typed",
        prompt_version=memo_result.prompt_version,
        fallback_used=False,
        proposed_decision=memo_resp.proposed_decision,
        final_decision=updated_response.decision,
        validation_failures=[],
        memo_hash=memo_hash(memo),
    )
    return rendered, {
        DECISION_SYNTHESIS_REQUEST_KEY: synth_request.model_dump(mode="json"),
        DECISION_MEMO_RESULT_KEY: memo_result.model_dump(mode="json"),
        SYNTHESIZER_EFFECT_KEY: effect.model_dump(mode="json"),
        DRAFT_RECOMMENDATION_OUTPUT_KEY: rendered,
        ANALYSIS_RESPONSE_KEY: updated_response.model_dump(mode="json"),
    }


def test_compare_expected_fields_normalizes_warnings_and_flags_mismatches():
    response = _base_response().model_copy(update={"warnings": ["b", "a", "a"]})
    expected = {
        "decision": "watchlist",
        "entry_range": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_reward": None,
        "position_size_eur": None,
        "confidence": 0.6,
        "engine_version": "v1.rules.0",
        "warnings": ["a", "b"],
        "reasons": ["revenue_growth: ok"],
    }

    assert replay_run.compare_expected_fields(response, expected) == []
    mismatches = replay_run.compare_expected_fields(response, {**expected, "decision": "trade"})
    assert mismatches == ["decision: expected 'trade', got 'watchlist'"]


def test_replay_recorded_run_hydrates_raw_actions_state_delta(monkeypatch, tmp_path):
    run_id = "run-blackboard-1"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    base = _base_response()
    rendered, synth_delta = _synthesizer_state_delta(base)

    _write_json(
        run_dir / "000-run-config.json",
        {
            "run_id": run_id,
            "ticker": "NVDA",
            "today": "2026-03-01",
            "pipeline_mode": "agentic",
            "model": "gemini-2.5-flash",
            "temperature": 0.0,
            "timeout_seconds": 30.0,
            "max_retries": 0,
        },
    )
    _write_json(run_dir / "002-user-message.json", {"text": "Analyze ticker NVDA"})
    _write_json(
        run_dir / "999-summary.json",
        {
            "deterministic_fields": {
                "decision": "watchlist",
                "entry_range": None,
                "stop_loss": None,
                "take_profit": None,
                "risk_reward": None,
                "position_size_eur": None,
                "confidence": 0.6,
                "engine_version": "v1.rules.0",
                "warnings": ["stale_price_data"],
                "reasons": ["revenue_growth: ok"],
            }
        },
    )
    events = [
        {"author": "fundamental_analyst", "text": json.dumps(NEUTRAL_FUNDAMENTAL_VIEW, sort_keys=True)},
        {"author": "technical_analyst", "text": json.dumps(NEUTRAL_TECHNICAL_VIEW, sort_keys=True)},
        {"author": "specialist_policy_fold", "text": json.dumps({"decision": "watchlist"}, sort_keys=True)},
        {"author": "cross_domain_tension", "text": json.dumps({"has_tension": False}, sort_keys=True)},
        {
            "author": "decision_synthesizer",
            "text": rendered,
            "raw": {"actions": {"state_delta": synth_delta}},
        },
        {
            "author": "critic_guardrail",
            "text": json.dumps({"reason": "critic_mode_off", "status": "skipped"}, sort_keys=True),
        },
    ]
    for index, payload in enumerate(events):
        _write_json(
            run_dir / f"003-event-{index:03d}.json",
            {"function_calls": [], "function_responses": [], "usage_metadata": {}, **payload},
        )

    monkeypatch.setenv("DEBUG_LLM_IO_DIR", str(tmp_path))
    monkeypatch.setattr(replay_run, "get_engine", lambda: None)
    monkeypatch.setattr(replay_run, "load_agent_config", lambda: load_agent_config(Settings(_env_file=None)))
    monkeypatch.setattr(
        workflow_module,
        "resolve_ticker",
        lambda ticker_reference: SimpleNamespace(is_valid=True, ticker="NVDA", error=None),
    )
    monkeypatch.setattr(workflow_module, "analyze_request", lambda request, engine=None: base.model_copy(deep=True))
    monkeypatch.setattr(
        workflow_module,
        "build_agent_registry",
        lambda config, engine=None, today=None, **_kwargs: AgentRegistry(tools={}, specialists={}, root_agent=None),
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)

    response, expected = replay_run.replay_recorded_run(run_id)

    assert replay_run.compare_expected_fields(response, expected) == []
    assert response.memo is not None
    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.contract == "typed"


def test_replay_golden_case_matches_expected_fields(monkeypatch, db_engine):
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg2://user:password@postgresql:5432/forseti_test")
    monkeypatch.setattr(replay_run, "get_engine", lambda url=None: db_engine)
    monkeypatch.setattr(replay_run, "load_agent_config", lambda: load_agent_config(Settings(_env_file=None)))

    response, expected = replay_run.replay_golden_case("clear_trade")

    assert replay_run.compare_expected_fields(response, expected) == []
    assert response.memo is not None
    assert response.trace is not None
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.contract == "typed"
