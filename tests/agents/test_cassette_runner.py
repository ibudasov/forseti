"""Tests for offline ADK cassette replay."""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import agents.orchestration.workflow as workflow_module
from agents.config import load_agent_config
from agents.orchestration.adk_events import event_error, event_function_calls, event_text, event_token_usage
from agents.orchestration.cassette_runner import (
    CassetteExhaustedError,
    CassetteNotFoundError,
    build_cassette_runner_factory,
)
from agents.orchestration.constants import (
    ANALYSIS_RESPONSE_KEY,
    DECISION_MEMO_RESULT_KEY,
    DECISION_SYNTHESIS_REQUEST_KEY,
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    SYNTHESIZER_EFFECT_KEY,
)
from agents.orchestration.registry import AgentRegistry
from agents.orchestration.typed_view_agent import NEUTRAL_FUNDAMENTAL_VIEW, NEUTRAL_TECHNICAL_VIEW
from agents.orchestration.workflow import AgenticAnalysisWorkflow
from app.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from app.schemas.memo import SynthesizerEffect
from app.schemas.synthesis import DecisionMemoResponse, DecisionMemoResult, DecisionMemoValidation
from app.services.decision_synthesizer import build_decision_memo, memo_hash, render_decision_memo
from app.services.synthesis_context import build_synthesis_request
from app.settings import Settings


class _NoopRecorder:
    enabled = False

    def record_run_config(self, payload):
        return None

    def record_agent_prompts(self, registry):
        return None

    def record_user_message(self, text):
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
        decision="watchlist",
        confidence=0.5,
        reasons=["fixture"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="deterministic-trace",
    )


def _write_event(directory: Path, index: int, payload: dict) -> None:
    (directory / f"003-event-{index:03d}.json").write_text(json.dumps(payload), encoding="utf-8")


def _workflow(monkeypatch, runner_factory):
    monkeypatch.setattr(workflow_module, "resolve_ticker", lambda ticker_reference: _Resolved())
    monkeypatch.setattr(
        workflow_module,
        "analyze_request",
        lambda request, engine=None: _deterministic_response().model_copy(deep=True),
    )
    monkeypatch.setattr(
        workflow_module,
        "build_agent_registry",
        lambda config, engine=None, today=None, **_kwargs: AgentRegistry(tools={}, specialists={}, root_agent=None),
    )
    monkeypatch.setattr(workflow_module.AgenticAnalysisWorkflow, "_persist_trace", lambda self, trace: None)
    return AgenticAnalysisWorkflow(
        load_agent_config(Settings(_env_file=None)),
        runner_factory=runner_factory,
        llm_io_recorder=_NoopRecorder(),
    )


def test_runner_yields_events_in_filename_order(tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()
    _write_event(
        cassette_dir,
        1,
        {
            "author": "technical_analyst",
            "text": "trend",
            "function_calls": ["calculate_risk"],
            "function_responses": [{"ok": True}],
            "usage_metadata": {"prompt_token_count": 3, "total_token_count": 5},
            "error_code": "TOOL_ERROR",
            "error_message": "tool missing",
        },
    )
    _write_event(
        cassette_dir,
        0,
        {
            "author": "fundamental_analyst",
            "text": "growth",
            "function_calls": [],
            "function_responses": [],
            "usage_metadata": {"prompt_token_count": 2, "total_token_count": 4},
            "error_code": None,
            "error_message": None,
        },
    )

    events = list(build_cassette_runner_factory(cassette_dir)(None, "NVDA"))

    assert [event.author for event in events] == ["fundamental_analyst", "technical_analyst"]
    assert event_text(events[0]) == "growth"
    assert event_function_calls(events[0]) == []
    assert event_token_usage(events[0]) == {"prompt_token_count": 2, "total_token_count": 4}
    assert event_text(events[1]) == "trend"
    assert event_function_calls(events[1]) == ["calculate_risk"]
    assert event_token_usage(events[1]) == {"prompt_token_count": 3, "total_token_count": 5}
    assert event_error(events[1]) == "tool missing"


def test_missing_directory_raises_cassette_not_found():
    runner = build_cassette_runner_factory(Path("/does/not/exist"))

    with pytest.raises(CassetteNotFoundError, match="Cassette directory not found"):
        list(runner(None, "NVDA"))


def test_missing_event_index_raises_cassette_exhausted(tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()
    _write_event(cassette_dir, 1, {"author": "fundamental_analyst"})

    with pytest.raises(CassetteExhaustedError, match="003-event-000.json"):
        list(build_cassette_runner_factory(cassette_dir)(None, "NVDA"))


def test_empty_directory_keeps_workflow_outside_agent_layer(monkeypatch, tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()

    response = _workflow(monkeypatch, build_cassette_runner_factory(cassette_dir)).analyze(
        "NVDA",
        request=AnalyzeRequest(ticker="NVDA", as_of_date=date(2026, 3, 1)),
    )

    assert response.trace is not None
    assert response.trace.entered_agent_layer is False
    assert response.trace.adk_event_count == 0


def test_malformed_event_names_the_file(tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()
    (cassette_dir / "003-event-000.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="003-event-000.json"):
        list(build_cassette_runner_factory(cassette_dir)(None, "NVDA"))


def test_extracts_state_delta_from_top_level_actions_and_raw(tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()
    _write_event(cassette_dir, 0, {"author": "fundamental_analyst", "state_delta": {"k": "top"}})
    _write_event(
        cassette_dir,
        1,
        {"author": "technical_analyst", "actions": {"state_delta": {"k": "actions"}}},
    )
    _write_event(
        cassette_dir,
        2,
        {"author": "decision_synthesizer", "raw": {"actions": {"state_delta": {"k": "raw"}}}},
    )
    _write_event(cassette_dir, 3, {"author": "critic_guardrail"})

    events = list(build_cassette_runner_factory(cassette_dir)(None, "NVDA"))

    assert events[0].actions.state_delta == {"k": "top"}
    assert events[1].actions.state_delta == {"k": "actions"}
    assert events[2].actions.state_delta == {"k": "raw"}
    assert events[3].actions is None


def _synthesizer_state_delta(base_response: AnalyzeResponse) -> tuple[str, dict]:
    as_of = date(2026, 3, 1)
    synth_request = build_synthesis_request(
        run_id="cassette-run",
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
        thesis="Cassette replay thesis.",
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
        model_name="cassette-fixture",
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


def test_workflow_accepts_cassette_runner_factory(monkeypatch, tmp_path):
    cassette_dir = tmp_path / "cassette"
    cassette_dir.mkdir()
    rendered_memo, synth_state_delta = _synthesizer_state_delta(_deterministic_response())
    events = [
        {"author": "fundamental_analyst", "text": json.dumps(NEUTRAL_FUNDAMENTAL_VIEW, sort_keys=True)},
        {"author": "technical_analyst", "text": json.dumps(NEUTRAL_TECHNICAL_VIEW, sort_keys=True)},
        {"author": "specialist_policy_fold", "text": json.dumps({"decision": "watchlist"}, sort_keys=True)},
        {"author": "cross_domain_tension", "text": json.dumps({"has_tension": False}, sort_keys=True)},
        {
            "author": "decision_synthesizer",
            "text": rendered_memo,
            "raw": {"actions": {"state_delta": synth_state_delta}},
        },
        {
            "author": "critic_guardrail",
            "text": json.dumps({"reason": "critic_mode_off", "status": "skipped"}, sort_keys=True),
        },
    ]
    for index, payload in enumerate(events):
        _write_event(
            cassette_dir,
            index,
            {
                "function_calls": [],
                "function_responses": [],
                "usage_metadata": {},
                "error_code": None,
                "error_message": None,
                **payload,
            },
        )

    response = _workflow(monkeypatch, build_cassette_runner_factory(cassette_dir)).analyze(
        "NVDA",
        request=AnalyzeRequest(ticker="NVDA", as_of_date=date(2026, 3, 1)),
    )

    assert response.memo is not None
    assert response.trace is not None
    assert response.trace.entered_agent_layer is True
    assert response.trace.observed_agents == [
        "fundamental_analyst",
        "technical_analyst",
        "decision_synthesizer",
        "critic_guardrail",
    ]
    synth_step = next(step for step in response.trace.steps if step.agent_name == "decision_synthesizer")
    assert synth_step.status == "completed"
    assert synth_step.output is not None
    assert synth_step.output["source"] == "typed_synthesis"
    assert response.trace.synthesizer_effect is not None
    assert response.trace.synthesizer_effect.contract == "typed"
