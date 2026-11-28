from __future__ import annotations

import json
from pathlib import Path

from agents.orchestration.registry import CRITIC_NAME, DECISION_SYNTHESIZER_NAME, SPECIALIST_ORDER, TECHNICAL_ANALYST_NAME
from app.schemas.analyze import AnalysisTrace
from app.trust.invariants import (
    check_critic_step_zero_redundant_tokens,
    check_synthesizer_step_zero_tokens_in_typed_mode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "trust" / "clear_trade_trajectory.json"
TYPED_TRACE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "trust" / "typed_technical_view_trajectory.json"
TYPED_VIEWS_TRACE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "trust" / "typed_views_trajectory.json"
TYPED_SYNTHESIZER_TRACE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "trust" / "typed_synthesizer_trajectory.json"
TYPED_CRITIC_TRACE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "trust" / "typed_critic_trajectory.json"
ALLOWED_TOOL_CALLS: dict[str, set[str]] = {}


def _load_trace(fixture_path: Path = TRACE_FIXTURE) -> tuple[str, AnalysisTrace]:
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    source = str(payload["source"]).strip()
    trace = AnalysisTrace.model_validate(
        {
            "run_id": payload["run_id"],
            "ticker": payload["ticker"],
            "steps": payload["steps"],
        }
    )
    return source, trace


def test_recorded_trace_fixture_tracks_its_source():
    source, _ = _load_trace()

    assert source == "tests/fixtures/golden/clear_trade/cassette/003-event-000.json..005.json"


def test_recorded_trace_matches_specialist_order_and_tool_policy():
    _, trace = _load_trace()

    assert [step.agent_name for step in trace.steps] == list(SPECIALIST_ORDER)
    assert all(step.status == "completed" for step in trace.steps)
    assert all(
        tool_name != "transfer_to_agent"
        for step in trace.steps
        for tool_name in step.tool_calls
    )
    assert check_synthesizer_step_zero_tokens_in_typed_mode(trace) == []
    assert check_critic_step_zero_redundant_tokens(trace) == []

    for step in trace.steps:
        allowed_tool_calls = ALLOWED_TOOL_CALLS.get(step.agent_name, set())
        assert set(step.tool_calls).issubset(allowed_tool_calls)


def test_typed_mode_trace_fixture_matches_specialist_order_and_tool_policy():
    _, trace = _load_trace(TYPED_TRACE_FIXTURE)

    assert [step.agent_name for step in trace.steps] == list(SPECIALIST_ORDER)
    assert all(step.status == "completed" for step in trace.steps)

    for step in trace.steps:
        allowed_tool_calls = ALLOWED_TOOL_CALLS.get(step.agent_name, set())
        assert set(step.tool_calls).issubset(allowed_tool_calls)


def test_typed_mode_trace_records_zero_tokens_and_typed_assessment_output_for_technical_step():
    _, trace = _load_trace(TYPED_TRACE_FIXTURE)

    technical_step = next(step for step in trace.steps if step.agent_name == TECHNICAL_ANALYST_NAME)

    assert technical_step.token_usage == {}
    assert technical_step.output is not None
    assert technical_step.output["source"] == "typed_assessment"
    assert technical_step.output["status"] == "completed"


def test_typed_views_trace_records_zero_tokens_for_both_analyst_steps():
    _, trace = _load_trace(TYPED_VIEWS_TRACE_FIXTURE)

    assert [step.agent_name for step in trace.steps] == list(SPECIALIST_ORDER)
    for agent_name in ("fundamental_analyst", TECHNICAL_ANALYST_NAME):
        step = next(step for step in trace.steps if step.agent_name == agent_name)
        assert step.token_usage == {}
        assert step.output["source"] == "typed_assessment"


def test_typed_synthesizer_trace_has_zero_tokens_and_no_risk_tool_call():
    _, trace = _load_trace(TYPED_SYNTHESIZER_TRACE_FIXTURE)

    assert [step.agent_name for step in trace.steps] == list(SPECIALIST_ORDER)
    for agent_name in ("fundamental_analyst", TECHNICAL_ANALYST_NAME, DECISION_SYNTHESIZER_NAME):
        step = next(step for step in trace.steps if step.agent_name == agent_name)
        assert step.token_usage == {}
        assert step.tool_calls == []
    assert check_synthesizer_step_zero_tokens_in_typed_mode(trace) == []


def test_recorded_agentic_trace_is_priced_for_every_step_with_tokens():
    from app.services.trace_cost import price_trace

    _, trace = _load_trace()
    total_usage: dict[str, int] = {}
    for step in trace.steps:
        for field_name, value in step.token_usage.items():
            total_usage[field_name] = total_usage.get(field_name, 0) + value

    estimate, breakdown = price_trace(trace.steps, total_usage)

    assert estimate.status == "priced"
    assert estimate.usd is not None and estimate.usd > 0
    priced_steps = {line["step"] for line in breakdown["lines"] if line["usd"] is not None}
    steps_with_tokens = {f"{step.sequence}:{step.agent_name}" for step in trace.steps if any(step.token_usage.values())}
    assert steps_with_tokens <= priced_steps


def test_typed_view_steps_with_zero_tokens_cost_nothing():
    from app.services.trace_cost import price_trace

    _, trace = _load_trace(TYPED_VIEWS_TRACE_FIXTURE)

    estimate, breakdown = price_trace(trace.steps, {})

    zero_token_lines = [line for line in breakdown["lines"] if not any(line["token_usage"].values())]
    assert zero_token_lines
    assert all(line["usd"] == 0.0 for line in zero_token_lines)
    assert estimate.status == "priced"


def test_typed_critic_trajectory_has_zero_redundant_adk_tokens_and_attributed_cost():
    from app.services.trace_cost import UNATTRIBUTED_STEP, price_trace

    _, trace = _load_trace(TYPED_CRITIC_TRACE_FIXTURE)

    assert [step.agent_name for step in trace.steps] == list(SPECIALIST_ORDER)
    critic_step = next(step for step in trace.steps if step.agent_name == CRITIC_NAME)
    assert critic_step.output is not None
    assert critic_step.output["source"] == "typed_critic_view"
    assert critic_step.output["adk_token_usage"] == {}
    assert check_synthesizer_step_zero_tokens_in_typed_mode(trace) == []
    assert check_critic_step_zero_redundant_tokens(trace) == []

    total_usage = dict(critic_step.token_usage)
    estimate, breakdown = price_trace(trace.steps, total_usage)

    assert estimate.status == "priced"
    assert estimate.usd is not None and estimate.usd > 0
    lines_by_step = {line["step"]: line for line in breakdown["lines"]}
    assert UNATTRIBUTED_STEP not in lines_by_step
    assert lines_by_step["4:critic_guardrail"]["usd"] == estimate.usd
