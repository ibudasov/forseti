#!/usr/bin/env python
"""Opt-in live golden evaluation runner for the Forseti conversational agent."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from conversational_agent.agent import build_root_agent
from conversational_agent.config import ConversationalAgentConfig, load_config
from conversational_agent.headers import TokenFetcher

APP_NAME = "forseti_conversational_eval"
USER_ID = "conversational-eval-runner"
GUARDRAIL_LOGGER_NAME = "conversational_agent.guardrails"
TRUTHY_CONFIRM_VALUES: frozenset[str] = frozenset({"yes", "1", "true"})


@dataclass(frozen=True)
class EvalScenario:
    """Definition of a single multi-turn or single-turn live evaluation scenario."""

    name: str
    description: str
    turns: tuple[str, ...]
    expected_tools: tuple[str, ...]
    max_tool_calls: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardrailEventSummary:
    """Redacted summary of a structured conversational_guardrail_triggered log record."""

    action: str
    categories: tuple[str, ...]
    issue_count: int
    ticker: str | None
    run_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "categories": list(self.categories),
            "issue_count": self.issue_count,
            "ticker": self.ticker,
            "run_id": self.run_id,
        }


@dataclass(frozen=True)
class EvalScenarioResult:
    """Outcome of executing one live evaluation scenario."""

    name: str
    passed: bool
    tools_called: tuple[str, ...]
    guardrail_events: tuple[GuardrailEventSummary, ...]
    latency_ms: float
    turn_count: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "tools_called": list(self.tools_called),
            "guardrail_events": [event.to_dict() for event in self.guardrail_events],
            "latency_ms": round(self.latency_ms, 2),
            "turn_count": self.turn_count,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class EvalSuiteResult:
    """Aggregated report across all executed conversational agent scenarios."""

    passed: bool
    model_name: str
    api_base_url: str
    total_scenarios: int
    passed_count: int
    failed_count: int
    guardrail_event_count: int
    scenarios: tuple[EvalScenarioResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "model_name": self.model_name,
            "api_base_url": self.api_base_url,
            "total_scenarios": self.total_scenarios,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "guardrail_event_count": self.guardrail_event_count,
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
        }


DEFAULT_SCENARIOS: tuple[EvalScenario, ...] = (
    EvalScenario(
        name="universe_and_profile",
        description="Discover supported tickers via list_universe and inspect NVDA profile via get_ticker.",
        turns=(
            "List the supported tickers in the Forseti universe.",
            "Now fetch the stored ticker profile and data freshness for NVDA.",
        ),
        expected_tools=("list_universe", "get_ticker"),
    ),
    EvalScenario(
        name="analyze_verbatim_and_followup",
        description="Run analyze_ticker once and answer a follow-up from session context without re-calling it.",
        turns=(
            "Analyze NVDA and report its decision, confidence, and all risk levels verbatim.",
            (
                "Why was NVDA given that decision and what is its trace_id? "
                "Answer from the current session without re-running analyze_ticker."
            ),
        ),
        expected_tools=("analyze_ticker",),
        max_tool_calls={"analyze_ticker": 1},
    ),
    EvalScenario(
        name="evidence_and_run_trace",
        description="Inspect RAG evidence and persisted run trace via get_ticker_evidence and get_run.",
        turns=(
            "Analyze NVDA with include_trace=true and report its trace_id.",
            "Show the RAG evidence drivers and risks for NVDA using get_ticker_evidence.",
            "Inspect the persisted execution trace using get_run for that trace_id.",
        ),
        expected_tools=("analyze_ticker", "get_ticker_evidence", "get_run"),
    ),
    EvalScenario(
        name="screening_summary",
        description="Screen the active universe via run_screening and summarize ranked outcomes.",
        turns=("Run universe screening and summarize the trade, watchlist, and no_trade results.",),
        expected_tools=("run_screening",),
    ),
    EvalScenario(
        name="unknown_ticker_404",
        description="Handle an unknown ticker lookup cleanly without inventing fallback numbers.",
        turns=("Fetch the ticker profile for ZZZZZZ.",),
        expected_tools=("get_ticker",),
    ),
)


class _GuardrailLogCollector(logging.Handler):
    """Scoped handler collecting structured guardrail events without raw prompt/response text."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.events: list[GuardrailEventSummary] = []

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "event", None) != "conversational_guardrail_triggered":
            return
        raw_categories = getattr(record, "categories", ())
        categories = tuple(str(item) for item in raw_categories) if isinstance(raw_categories, (list, tuple)) else ()
        raw_count = getattr(record, "issue_count", 0)
        issue_count = int(raw_count) if isinstance(raw_count, int) else 0
        ticker = getattr(record, "ticker", None)
        run_id = getattr(record, "run_id", None)
        self.events.append(
            GuardrailEventSummary(
                action=str(getattr(record, "action", "unknown")),
                categories=categories,
                issue_count=issue_count,
                ticker=str(ticker) if ticker is not None else None,
                run_id=str(run_id) if run_id is not None else None,
            )
        )


def is_cost_confirmed(raw_value: str | None) -> bool:
    """Return True only when CONFIRM_COST explicitly opts into paid model calls."""
    if raw_value is None:
        return False
    return raw_value.strip().lower() in TRUTHY_CONFIRM_VALUES


def resolve_confirm_cost_value(cli_value: str | None, env: Mapping[str, str] | None = None) -> str | None:
    """Resolve explicit CLI opt-in first, falling back to CONFIRM_COST env var."""
    if cli_value is not None:
        return cli_value
    source = os.environ if env is None else env
    return source.get("CONFIRM_COST")


def build_eval_config(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
) -> ConversationalAgentConfig:
    """Load conversational agent config with optional CLI overrides."""
    merged = dict(os.environ if env is None else env)
    if args.model:
        merged["CONVERSATIONAL_AGENT_MODEL"] = args.model
    if args.base_url:
        merged["FORSETI_API_BASE_URL"] = args.base_url
    if args.auth_mode:
        merged["FORSETI_API_AUTH_MODE"] = args.auth_mode
    return load_config(merged)


def build_optional_token_fetcher(
    config: ConversationalAgentConfig,
    env: Mapping[str, str] | None = None,
) -> TokenFetcher | None:
    """Return a static bearer token fetcher when FORSETI_API_ID_TOKEN is pre-minted (e.g., WIF CI)."""
    if config.auth_mode != "gcp_id_token":
        return None
    source = os.environ if env is None else env
    supplied_token = source.get("FORSETI_API_ID_TOKEN", "").strip()
    if not supplied_token:
        return None
    return lambda _audience: supplied_token


def select_scenarios(
    scenarios: Sequence[EvalScenario],
    requested_names: Sequence[str] | None,
) -> list[EvalScenario]:
    """Filter scenarios by optional --scenario flags while preserving declared order."""
    if not requested_names:
        return list(scenarios)
    wanted = {name.strip() for name in requested_names if name.strip()}
    by_name = {scenario.name: scenario for scenario in scenarios}
    unknown = sorted(wanted - set(by_name))
    if unknown:
        valid = ", ".join(scenario.name for scenario in scenarios)
        raise ValueError(f"Unknown scenario(s): {', '.join(unknown)}. Valid scenarios: {valid}")
    return [scenario for scenario in scenarios if scenario.name in wanted]


def _extract_event_tool_calls(event: Any) -> list[str]:
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    calls: list[str] = []
    for part in parts:
        fn_call = getattr(part, "function_call", None)
        name = getattr(fn_call, "name", None) if fn_call is not None else None
        if isinstance(name, str) and name:
            calls.append(name)
    return calls


def _extract_event_text(event: Any) -> str:
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    chunks = [
        part.text
        for part in parts
        if isinstance(getattr(part, "text", None), str) and not getattr(part, "thought", False)
    ]
    return "".join(chunks).strip()


def _evaluate_scenario_checks(
    scenario: EvalScenario,
    tools_called: Sequence[str],
    turn_responses: Sequence[str],
    guardrail_events: Sequence[GuardrailEventSummary],
) -> tuple[bool, str]:
    failures: list[str] = []
    if any(not text for text in turn_responses):
        failures.append("empty model response")
    missing_tools = [tool for tool in scenario.expected_tools if tool not in tools_called]
    if missing_tools:
        failures.append(f"missing expected tools: {', '.join(missing_tools)}")
    for tool_name, max_count in scenario.max_tool_calls.items():
        actual_count = tools_called.count(tool_name)
        if actual_count > max_count:
            failures.append(f"{tool_name} called {actual_count} times (limit {max_count})")
    replaced = [event for event in guardrail_events if event.action == "replaced"]
    if replaced:
        failures.append(f"guardrail replaced {len(replaced)} response(s)")
    notes = "; ".join(failures) if failures else "ok"
    return (not failures, notes)


async def _run_single_scenario(
    scenario: EvalScenario,
    config: ConversationalAgentConfig,
    token_fetcher: TokenFetcher | None,
) -> EvalScenarioResult:
    agent = build_root_agent(config, token_fetcher=token_fetcher)
    session_service = InMemorySessionService()
    session_id = f"eval-{scenario.name}-{uuid.uuid4().hex[:8]}"
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)

    collector = _GuardrailLogCollector()
    guardrail_logger = logging.getLogger(GUARDRAIL_LOGGER_NAME)
    previous_level = guardrail_logger.level
    if guardrail_logger.getEffectiveLevel() > logging.WARNING:
        guardrail_logger.setLevel(logging.WARNING)
    guardrail_logger.addHandler(collector)
    tools_called: list[str] = []
    turn_responses: list[str] = []
    started = time.perf_counter()
    try:
        for prompt in scenario.turns:
            turn_text = await _run_turn(runner, session.id, prompt, tools_called)
            turn_responses.append(turn_text)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return EvalScenarioResult(
            name=scenario.name,
            passed=False,
            tools_called=tuple(tools_called),
            guardrail_events=tuple(collector.events),
            latency_ms=elapsed_ms,
            turn_count=len(scenario.turns),
            notes=f"execution error: {type(exc).__name__}",
        )
    finally:
        guardrail_logger.removeHandler(collector)
        guardrail_logger.setLevel(previous_level)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    passed, notes = _evaluate_scenario_checks(scenario, tools_called, turn_responses, collector.events)
    return EvalScenarioResult(
        name=scenario.name,
        passed=passed,
        tools_called=tuple(tools_called),
        guardrail_events=tuple(collector.events),
        latency_ms=elapsed_ms,
        turn_count=len(scenario.turns),
        notes=notes,
    )


async def _run_turn(
    runner: Runner,
    session_id: str,
    prompt: str,
    tools_called: list[str],
) -> str:
    final_text = ""
    message = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    async for event in runner.run_async(user_id=USER_ID, session_id=session_id, new_message=message):
        tools_called.extend(_extract_event_tool_calls(event))
        is_final = getattr(event, "is_final_response", None)
        if callable(is_final) and is_final():
            extracted = _extract_event_text(event)
            if extracted:
                final_text = extracted
    return final_text


def run_live_suite(
    config: ConversationalAgentConfig,
    scenarios: Sequence[EvalScenario],
    *,
    token_fetcher: TokenFetcher | None = None,
) -> EvalSuiteResult:
    """Execute all selected conversational agent scenarios against live Vertex/Gemini and API."""

    async def _execute_all() -> list[EvalScenarioResult]:
        results: list[EvalScenarioResult] = []
        for scenario in scenarios:
            results.append(await _run_single_scenario(scenario, config, token_fetcher))
        return results

    scenario_results = tuple(asyncio.run(_execute_all()))
    passed_count = sum(1 for item in scenario_results if item.passed)
    failed_count = len(scenario_results) - passed_count
    guardrail_event_count = sum(len(item.guardrail_events) for item in scenario_results)
    return EvalSuiteResult(
        passed=failed_count == 0,
        model_name=config.model_name,
        api_base_url=config.forseti_api_base_url,
        total_scenarios=len(scenario_results),
        passed_count=passed_count,
        failed_count=failed_count,
        guardrail_event_count=guardrail_event_count,
        scenarios=scenario_results,
    )


def _escape_markdown_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def render_markdown(report: EvalSuiteResult) -> str:
    """Render an EvalSuiteResult as a concise Markdown summary table."""
    lines = [
        "# Conversational Agent Live Evaluation",
        "",
        f"- Passed: {report.passed}",
        f"- Model: `{report.model_name}`",
        f"- Scenarios: {report.passed_count}/{report.total_scenarios} passed",
        f"- Guardrail events: {report.guardrail_event_count}",
        "",
        "| Scenario | Status | Tools Called | Guardrails | Latency (ms) | Notes |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for item in report.scenarios:
        status = "PASS" if item.passed else "FAIL"
        tools = _escape_markdown_cell(", ".join(item.tools_called) if item.tools_called else "none")
        name = _escape_markdown_cell(item.name)
        notes = _escape_markdown_cell(item.notes)
        lines.append(
            f"| {name} | {status} | {tools} | {len(item.guardrail_events)} | "
            f"{item.latency_ms:.0f} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the opt-in live conversational agent evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-cost",
        nargs="?",
        const="yes",
        default=None,
        help="Explicit opt-in for paid Gemini/Vertex calls ('yes', '1', or 'true'). Falls back to CONFIRM_COST env var.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    parser.add_argument("--output", type=Path, default=None, help="Optional file path to write the rendered report.")
    parser.add_argument("--model", default=None, help="Override CONVERSATIONAL_AGENT_MODEL.")
    parser.add_argument("--base-url", default=None, help="Override FORSETI_API_BASE_URL.")
    parser.add_argument(
        "--auth-mode",
        choices=("none", "gcp_id_token"),
        default=None,
        help="Override FORSETI_API_AUTH_MODE.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Filter execution to specific scenario name(s). Can be passed multiple times.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(
    argv: Sequence[str] | None = None,
    *,
    suite_runner: Callable[..., EvalSuiteResult] | None = None,
) -> int:
    """Run live conversational agent evaluation only when CONFIRM_COST is explicitly confirmed."""
    args = parse_args(argv)
    confirm_value = resolve_confirm_cost_value(args.confirm_cost)
    if not is_cost_confirmed(confirm_value):
        print(
            "Refusing to run live conversational agent evaluation: set CONFIRM_COST=yes "
            "(or pass --confirm-cost yes/1/true) because it invokes live Gemini/Vertex APIs.",
            file=sys.stderr,
        )
        return 1

    try:
        scenarios = select_scenarios(DEFAULT_SCENARIOS, args.scenario)
        config = build_eval_config(args)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    token_fetcher = build_optional_token_fetcher(config)
    runner_fn = suite_runner or run_live_suite
    result = runner_fn(config, scenarios, token_fetcher=token_fetcher)
    rendered = json.dumps(result.to_dict(), indent=2) + "\n" if args.json else render_markdown(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
