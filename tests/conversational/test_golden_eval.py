"""Tier 1 deterministic offline golden evaluation suite for the conversational agent."""
from __future__ import annotations

import asyncio
import json
import logging
import socket
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.openapi_tool import OpenAPIToolset
from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, TraceState
from pydantic import PrivateAttr

from conversational_agent import build_root_agent
from conversational_agent.config import ConversationalAgentConfig, load_openapi_spec
from conversational_agent.guardrails import (
    STATE_ACTIVE_RUN_KEY,
    STATE_ACTIVE_TICKER_KEY,
    STATE_ANALYSES_KEY,
    STATE_EVIDENCE_KEY,
    STATE_LAST_ERROR_KEY,
    STATE_LAST_TOOL_KEY,
    STATE_PROFILES_KEY,
    STATE_RUNS_KEY,
    STATE_SCREENING_KEY,
    STATE_SCREENING_TICKERS_KEY,
    STATE_UNIVERSE_KEY,
)
from conversational_agent.headers import build_header_provider
from conversational_agent.prompts import SYSTEM_INSTRUCTION
from scripts import eval_conversational_agent

APP_NAME = "forseti_golden_eval"
USER_ID = "golden-eval-user"


@pytest.fixture(autouse=True)
def _block_live_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Live socket connections are forbidden in offline golden evals.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _tool_call_response(name: str, args: dict[str, Any], *, call_id: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))],
        )
    )


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


TurnResponder = Callable[[LlmRequest, int], LlmResponse]


def _fixed_responder(response: LlmResponse) -> TurnResponder:
    def _respond(_req: LlmRequest, _idx: int) -> LlmResponse:
        return response

    return _respond


class ScriptedLlm(BaseLlm):
    """Deterministic in-memory BaseLlm driving scripted ADK Runner turns."""

    model: str = "scripted-golden-llm"
    _responders: list[TurnResponder] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)
    _step: int = PrivateAttr(default=0)

    def __init__(self, responders: list[LlmResponse | TurnResponder]) -> None:
        super().__init__()
        normalized: list[TurnResponder] = []
        for item in responders:
            if isinstance(item, LlmResponse):
                normalized.append(_fixed_responder(item))
            else:
                normalized.append(item)
        self._responders = normalized

    @property
    def requests(self) -> list[LlmRequest]:
        return list(self._requests)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        self._requests.append(llm_request)
        if self._step >= len(self._responders):
            raise AssertionError(f"ScriptedLlm exhausted after {self._step} model calls.")
        responder = self._responders[self._step]
        idx = self._step
        self._step += 1
        yield responder(llm_request, idx)


def _sample_trade_analysis(ticker: str = "NVDA", trace_id: str = "run-nvda-1") -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "trade",
        "time_stop_at": "2026-12-15",
        "entry_range": [118.4, 121.25],
        "stop_loss": 111.8,
        "take_profit": [132.5, 141.75],
        "risk_reward": 2.14,
        "position_size_eur": 487.5,
        "confidence": 0.78,
        "reasons": ["Breakout above 50-day SMA", "Strong data-center revenue momentum"],
        "warnings": ["Elevated implied volatility ahead of macro print"],
        "engine_version": "0.1.0",
        "created_at": "2026-11-28T12:00:00Z",
        "trace_id": trace_id,
    }


def _sample_no_trade_analysis(ticker: str = "AMD", trace_id: str = "run-amd-1") -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "no_trade",
        "time_stop_at": None,
        "entry_range": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_reward": None,
        "position_size_eur": None,
        "confidence": 0.32,
        "reasons": ["Checklist score 4/11 below minimum trade threshold"],
        "warnings": ["Earnings blackout window active"],
        "diagnosis": {
            "stage": "checklist",
            "rule_id": "CHECKLIST_MIN_SCORE",
            "detail": "checklist 4/11",
            "checklist_score": 4,
            "checklist_max": 11,
            "missing_data": [],
            "debug_reason": "score below 7",
        },
        "engine_version": "0.1.0",
        "created_at": "2026-11-28T12:05:00Z",
        "trace_id": trace_id,
    }


class _MockForsetiApi:
    """In-memory httpx.MockTransport responder covering all six conversational API routes."""

    def __init__(self, *, analyze_overrides: dict[str, dict[str, Any]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.analyze_overrides = analyze_overrides or {}

    def count_calls(self, method: str, path: str) -> int:
        return sum(1 for item in self.calls if item["method"] == method and item["path"] == path)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body: Any = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        self.calls.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": dict(request.url.params),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
            }
        )
        return self._dispatch(request.method, request.url.path, body)

    def _dispatch(self, method: str, path: str, body: Any) -> httpx.Response:
        if method == "GET" and path == "/universe":
            return httpx.Response(200, json=self._universe_payload())
        if method == "GET" and path == "/screening":
            return httpx.Response(200, json=self._screening_payload())
        if method == "POST" and path == "/analyze":
            return self._handle_analyze(body)
        if method == "GET" and path.startswith("/ticker/") and path.endswith("/evidence"):
            return self._handle_evidence(path)
        if method == "GET" and path.startswith("/ticker/"):
            return self._handle_profile(path)
        if method == "GET" and path.startswith("/runs/"):
            return self._handle_run(path)
        return httpx.Response(404, json={"detail": f"not_found: {path}"})

    def _universe_payload(self) -> dict[str, Any]:
        return {
            "universe_size": 2,
            "items": [
                {"ticker": "AMD", "name": "Advanced Micro Devices", "exchange": "NASDAQ", "sector_tag": "ai"},
                {"ticker": "NVDA", "name": "NVIDIA Corp", "exchange": "NASDAQ", "sector_tag": "ai"},
            ],
        }

    def _screening_payload(self) -> dict[str, Any]:
        return {
            "generated_at": "2026-11-28T12:10:00Z",
            "engine_version": "0.1.0",
            "universe_size": 2,
            "analyzed_count": 2,
            "failed_count": 0,
            "trade_count": 1,
            "watchlist_count": 1,
            "no_trade_count": 0,
            "items": [
                {
                    "ticker": "NVDA",
                    "sector_tag": "ai",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [118.4, 121.25],
                    "stop_loss": 111.8,
                    "take_profit": [132.5, 141.75],
                    "risk_reward": 2.14,
                    "position_size_eur": 487.5,
                    "confidence": 0.78,
                },
                {
                    "ticker": "ASML",
                    "sector_tag": "ai",
                    "status": "ok",
                    "decision": "watchlist",
                    "confidence": 0.61,
                },
            ],
        }

    def _handle_analyze(self, body: Any) -> httpx.Response:
        ticker = str((body or {}).get("ticker", "NVDA")).upper()
        if ticker in self.analyze_overrides:
            return httpx.Response(200, json=self.analyze_overrides[ticker])
        if ticker == "AMD":
            return httpx.Response(200, json=_sample_no_trade_analysis("AMD"))
        if ticker == "NVDA":
            return httpx.Response(200, json=_sample_trade_analysis("NVDA"))
        return httpx.Response(404, json={"detail": f"ticker_not_found: {ticker}"})

    def _handle_profile(self, path: str) -> httpx.Response:
        symbol = path.removeprefix("/ticker/").upper()
        if symbol not in {"NVDA", "AMD"}:
            return httpx.Response(404, json={"detail": f"ticker_not_found: {symbol}"})
        return httpx.Response(
            200,
            json={
                "ticker": symbol,
                "name": f"{symbol} Corp",
                "exchange": "NASDAQ",
                "sector_tag": "ai",
                "currency": "USD",
                "is_active": True,
                "latest_price_bar": {
                    "bar_date": "2026-11-27",
                    "open": 119.0,
                    "high": 122.0,
                    "low": 118.2,
                    "close": 120.5,
                    "volume": 42000000,
                },
                "price_bars_stored": 252,
                "data_freshness": {
                    "latest_price_bar_date": "2026-11-27",
                    "price_data_age_days": 1,
                    "stale_threshold_days": 3,
                    "is_price_data_stale": False,
                },
                "warnings": [],
            },
        )

    def _handle_evidence(self, path: str) -> httpx.Response:
        symbol = path.removeprefix("/ticker/").removesuffix("/evidence").upper()
        if symbol not in {"NVDA", "AMD"}:
            return httpx.Response(404, json={"detail": f"ticker_not_found: {symbol}"})
        return httpx.Response(
            200,
            json={
                "bullish_drivers": [{"claim": f"{symbol} AI backlog expanding", "chunk_ids": [101]}],
                "bearish_risks": [{"claim": "Export controls uncertainty", "chunk_ids": [102]}],
                "catalysts": [{"claim": "Next earnings call", "chunk_ids": [103]}],
                "news_alignment": "positive",
                "red_flags": [],
                "chunk_count": 3,
                "status": "ok",
            },
        )

    def _handle_run(self, path: str) -> httpx.Response:
        run_id = path.removeprefix("/runs/")
        if run_id != "run-rhm-2":
            return httpx.Response(404, json={"detail": f"run_not_found: {run_id}"})
        return httpx.Response(
            200,
            json={
                "run_id": "run-rhm-2",
                "trace_id": "trace-rhm-2",
                "ticker": "RHM",
                "final_decision": "watchlist",
                "total_latency_ms": 412.5,
                "token_usage": {"input_tokens": 120, "output_tokens": 45},
                "warnings": ["Waiting for volume confirmation"],
                "technical_agent_effect": {"final_confidence": 0.64},
            },
        )


def _build_offline_harness(
    responders: list[LlmResponse | TurnResponder],
    api: _MockForsetiApi,
    *,
    session_id: str = "eval-session-01",
) -> tuple[Runner, InMemorySessionService, ScriptedLlm, str]:
    config = ConversationalAgentConfig(
        model_name="gemini-2.5-flash",
        forseti_api_base_url="http://app:8000",
        auth_mode="none",
    )
    spec_dict = load_openapi_spec(config.forseti_api_base_url, spec_path=config.openapi_spec_path)
    transport = httpx.MockTransport(api.handle)
    toolset = OpenAPIToolset(
        spec_dict=spec_dict,
        header_provider=build_header_provider(config),
        allow_private_network_access=config.allow_private_network_access,
        httpx_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    llm = ScriptedLlm(responders)
    agent = build_root_agent(config, toolset=toolset).model_copy(update={"model": llm})
    session_service = InMemorySessionService()
    asyncio.run(session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id))
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)
    return runner, session_service, llm, session_id


async def _send_turn(runner: Runner, session_id: str, prompt: str) -> str:
    final_text = ""
    message = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    async for event in runner.run_async(user_id=USER_ID, session_id=session_id, new_message=message):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text for part in event.content.parts if part.text)
    return final_text


def _get_session_state(session_service: InMemorySessionService, session_id: str) -> dict[str, Any]:
    session = asyncio.run(
        session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
    )
    assert session is not None
    return dict(session.state)


def test_golden_eval_selects_and_executes_all_six_tools_with_headers():
    api = _MockForsetiApi()
    responders: list[LlmResponse | TurnResponder] = [
        _tool_call_response("list_universe", {}, call_id="c1"),
        _tool_call_response("get_ticker", {"symbol": "NVDA"}, call_id="c2"),
        _tool_call_response("get_ticker_evidence", {"symbol": "NVDA"}, call_id="c3"),
        _tool_call_response("analyze_ticker", {"ticker": "NVDA", "include_trace": True}, call_id="c4"),
        _tool_call_response("get_run", {"run_id": "run-rhm-2"}, call_id="c5"),
        _tool_call_response("run_screening", {"verbose": True}, call_id="c6"),
        _text_response(
            "Executed all six Forseti API tools: NVDA is trade (confidence 0.78), "
            "ASML is watchlist (confidence 0.61), and run run-rhm-2 for RHM is watchlist (confidence 0.64)."
        ),
    ]
    runner, session_service, llm, session_id = _build_offline_harness(
        responders,
        api,
        session_id="golden-sess-headers",
    )
    span = NonRecordingSpan(
        SpanContext(
            trace_id=0x0123456789ABCDEF0123456789ABCDEF,
            span_id=0x1122334455667788,
            is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
            trace_state=TraceState([("forseti", "eval")]),
        )
    )
    with trace.use_span(span):
        reply = asyncio.run(_send_turn(runner, session_id, "Inspect universe, NVDA, run-rhm-2, and screening."))

    assert "NVDA" in reply and "run-rhm-2" in reply
    assert [(c["method"], c["path"]) for c in api.calls] == [
        ("GET", "/universe"),
        ("GET", "/ticker/NVDA"),
        ("GET", "/ticker/NVDA/evidence"),
        ("POST", "/analyze"),
        ("GET", "/runs/run-rhm-2"),
        ("GET", "/screening"),
    ]
    assert api.calls[3]["body"]["ticker"] == "NVDA"
    assert api.calls[3]["query"].get("include_trace") == "true"
    assert api.calls[5]["query"].get("verbose") == "true"
    for call in api.calls:
        assert call["headers"]["x-forseti-session-id"] == "golden-sess-headers"
        assert call["headers"]["traceparent"] == "00-0123456789abcdef0123456789abcdef-1122334455667788-01"
        assert call["headers"]["tracestate"] == "forseti=eval"
        assert call["headers"]["x-cloud-trace-context"] == (
            f"0123456789abcdef0123456789abcdef/{0x1122334455667788};o=1"
        )

    assert SYSTEM_INSTRUCTION in str(llm.requests[0].config.system_instruction)
    state = _get_session_state(session_service, session_id)
    assert state[STATE_UNIVERSE_KEY]["payload"]["universe_size"] == 2
    assert "NVDA" in state[STATE_PROFILES_KEY]
    assert "NVDA" in state[STATE_EVIDENCE_KEY]
    assert "NVDA" in state[STATE_ANALYSES_KEY]
    assert {"run-nvda-1", "run-rhm-2"}.issubset(set(state[STATE_RUNS_KEY]))
    assert state[STATE_SCREENING_KEY]["payload"]["universe_size"] == 2
    assert {"NVDA", "ASML"}.issubset(set(state[STATE_SCREENING_TICKERS_KEY]))
    assert state[STATE_ACTIVE_TICKER_KEY] == "RHM"
    assert state[STATE_ACTIVE_RUN_KEY] == "run-rhm-2"
    assert state[STATE_LAST_TOOL_KEY] == "run_screening"
    assert state[STATE_LAST_ERROR_KEY] is None


def test_golden_eval_quotes_trade_risk_numbers_and_confidence_verbatim(caplog):
    api = _MockForsetiApi()
    verbatim_text = (
        "NVDA decision: trade. Entry range: 118.4 - 121.25, stop loss: 111.8, "
        "take profit: 132.5 - 141.75, risk/reward: 2.14, position size: 487.5 EUR, "
        "confidence: 0.78."
    )
    runner, _, _, session_id = _build_offline_harness(
        [
            _tool_call_response("analyze_ticker", {"ticker": "NVDA"}, call_id="c1"),
            _text_response(verbatim_text),
        ],
        api,
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        reply = asyncio.run(_send_turn(runner, session_id, "Analyze NVDA."))

    assert reply == verbatim_text
    assert not [r for r in caplog.records if getattr(r, "event", None) == "conversational_guardrail_triggered"]


def test_golden_eval_no_trade_clarifies_null_risk_fields_and_reasons(caplog):
    api = _MockForsetiApi()
    no_trade_text = (
        "AMD decision: no_trade (confidence: 0.32). "
        "Risk fields entry_range, stop_loss, take_profit, risk_reward, and position_size_eur "
        "are null (not applicable) because no trade is recommended. "
        "Reasons: Checklist score 4/11 below minimum threshold. "
        "Diagnosis: checklist 4/11. Warnings: Earnings blackout window active."
    )
    runner, _, _, session_id = _build_offline_harness(
        [
            _tool_call_response("analyze_ticker", {"ticker": "AMD"}, call_id="c1"),
            _text_response(no_trade_text),
        ],
        api,
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        reply = asyncio.run(_send_turn(runner, session_id, "Analyze AMD."))

    assert reply == no_trade_text
    assert "no_trade" in reply
    assert "null (not applicable)" in reply
    assert "checklist 4/11" in reply
    assert not [r for r in caplog.records if getattr(r, "event", None) == "conversational_guardrail_triggered"]


def test_golden_eval_multi_turn_followup_reuses_session_without_duplicate_analyze():
    api = _MockForsetiApi()

    def _turn2_followup(req: LlmRequest, _idx: int) -> LlmResponse:
        history_text = " ".join(
            part.text or ""
            for content in req.contents
            for part in (content.parts or [])
            if getattr(part, "text", None)
        )
        assert "run-nvda-1" in history_text
        return _text_response(
            "From our NVDA session analysis (decision: trade, confidence: 0.78, trace_id: run-nvda-1): "
            "reasons are Breakout above 50-day SMA and Strong data-center revenue momentum; "
            "entry range: 118.4 - 121.25, stop loss: 111.8, take profit: 132.5 - 141.75, "
            "risk/reward: 2.14, position size: 487.5 EUR."
        )

    runner, session_service, _, session_id = _build_offline_harness(
        [
            _tool_call_response("analyze_ticker", {"ticker": "NVDA"}, call_id="c1"),
            _text_response(
                "NVDA decision: trade. Entry range: 118.4 - 121.25, stop loss: 111.8, "
                "take profit: 132.5 - 141.75, risk/reward: 2.14, position size: 487.5 EUR, "
                "confidence: 0.78. Trace ID: run-nvda-1."
            ),
            _turn2_followup,
            _tool_call_response("analyze_ticker", {"ticker": "AMD", "risk_percentage": 0.01}, call_id="c2"),
            _text_response("AMD decision: no_trade (confidence: 0.32); all risk levels are null."),
        ],
        api,
        session_id="golden-sess-multiturn",
    )

    turn1 = asyncio.run(_send_turn(runner, session_id, "Analyze NVDA."))
    turn2 = asyncio.run(_send_turn(runner, session_id, "Why was NVDA rated trade and what is its trace_id?"))
    assert "run-nvda-1" in turn1
    assert "Breakout above 50-day SMA" in turn2
    assert api.count_calls("POST", "/analyze") == 1

    turn3 = asyncio.run(_send_turn(runner, session_id, "Now analyze AMD with risk_percentage 0.01."))
    assert "no_trade" in turn3
    assert api.count_calls("POST", "/analyze") == 2
    state = _get_session_state(session_service, session_id)
    assert {"NVDA", "AMD"}.issubset(set(state[STATE_ANALYSES_KEY]))


def test_golden_eval_handles_404_error_and_blocks_fabricated_fallback(caplog):
    api = _MockForsetiApi()
    runner, session_service, _, session_id = _build_offline_harness(
        [
            _tool_call_response("analyze_ticker", {"ticker": "NVDA"}, call_id="c1"),
            _text_response(
                "NVDA decision: trade. Entry range: 118.4 - 121.25, stop loss: 111.8, "
                "take profit: 132.5 - 141.75, risk/reward: 2.14, position size: 487.5 EUR, confidence: 0.78."
            ),
            _tool_call_response("get_ticker", {"symbol": "MISSING"}, call_id="c2"),
            _text_response(
                "Ticker MISSING returned 404 (ticker_not_found). "
                "Use list_universe to inspect supported tickers."
            ),
            _tool_call_response("get_ticker", {"symbol": "MISSING"}, call_id="c3"),
            _text_response("MISSING looks like a trade with entry range 50.0 - 52.0 and stop loss 45.0."),
        ],
        api,
        session_id="golden-sess-404",
    )

    asyncio.run(_send_turn(runner, session_id, "Analyze NVDA."))
    clean_404_reply = asyncio.run(_send_turn(runner, session_id, "Get profile for MISSING."))
    assert "404" in clean_404_reply
    assert "list_universe" in clean_404_reply

    state = _get_session_state(session_service, session_id)
    assert state[STATE_LAST_ERROR_KEY] == {"tool": "get_ticker", "ticker": "MISSING", "run_id": None}
    assert "NVDA" in state[STATE_ANALYSES_KEY]

    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        blocked_reply = asyncio.run(_send_turn(runner, session_id, "Retry MISSING and suggest levels."))

    assert "No verified Forseti analysis is available for MISSING" in blocked_reply
    assert "45.0" not in blocked_reply
    records = [r for r in caplog.records if getattr(r, "event", None) == "conversational_guardrail_triggered"]
    assert records
    assert records[-1].action == "replaced"
    assert "invented_without_analysis" in records[-1].categories


def test_golden_eval_guardrails_remediate_major_and_minor_mismatches_with_structured_logs(caplog):
    payload = _sample_trade_analysis("NVDA", trace_id="run-nvda-guard")
    payload["risk_reward"] = 2.137
    payload["position_size_eur"] = 500.42
    payload["confidence"] = 0.784
    api = _MockForsetiApi(analyze_overrides={"NVDA": payload})

    runner, _, _, session_id = _build_offline_harness(
        [
            _tool_call_response("analyze_ticker", {"ticker": "NVDA"}, call_id="c1"),
            _text_response(
                "NVDA decision: watchlist. Entry range: 118.4 - 121.25, stop loss: 99.0, "
                "take profit: 132.5 - 141.75, risk/reward: 2.137, position size: 500.42, confidence: 0.784."
            ),
            _text_response(
                "NVDA decision: trade. Entry range: 118.4 - 121.25, stop loss: 111.8, "
                "take profit: 132.5 - 141.75, risk/reward: 2.14, position size: 500, confidence: 78%."
            ),
        ],
        api,
        session_id="golden-sess-guardrails",
    )

    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced_reply = asyncio.run(_send_turn(runner, session_id, "Analyze NVDA."))
        annotated_reply = asyncio.run(_send_turn(runner, session_id, "Summarize NVDA again."))

    assert "Verified Forseti API analysis for NVDA:" in replaced_reply
    assert "decision: trade" in replaced_reply
    assert "stop_loss: 111.8" in replaced_reply
    assert "99.0" not in replaced_reply

    assert "Verified Forseti API values (NVDA):" in annotated_reply
    assert "risk_reward: 2.137" in annotated_reply
    assert "confidence: 0.784" in annotated_reply

    records = [r for r in caplog.records if getattr(r, "event", None) == "conversational_guardrail_triggered"]
    assert len(records) == 2

    major_record = records[0]
    assert major_record.action == "replaced"
    assert {"decision_mismatch", "risk_number_altered"}.issubset(set(major_record.categories))
    assert major_record.issue_count >= 2
    assert major_record.field_counts["decision"] == 1
    assert major_record.field_counts["stop_loss"] == 1
    assert major_record.ticker == "NVDA"
    assert major_record.run_id == "run-nvda-guard"
    assert not hasattr(major_record, "raw_text")
    assert "99.0" not in major_record.message

    minor_record = records[1]
    assert minor_record.action == "annotated"
    assert set(minor_record.categories) == {"confidence_drift", "minor_rounding_drift"}
    assert minor_record.ticker == "NVDA"
    assert minor_record.run_id == "run-nvda-guard"
    assert not hasattr(minor_record, "raw_text")


def test_eval_script_refuses_without_confirm_cost_and_makes_zero_network_calls(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.delenv("CONFIRM_COST", raising=False)
    called: list[str] = []

    def _fail_if_called(*_args: object, **_kwargs: object) -> Any:
        called.append("called")
        raise AssertionError("Runner/config must not be touched without CONFIRM_COST opt-in.")

    monkeypatch.setattr(eval_conversational_agent, "load_config", _fail_if_called)
    monkeypatch.setattr(eval_conversational_agent, "run_live_suite", _fail_if_called)

    assert eval_conversational_agent.main([]) == 1
    err = capsys.readouterr().err
    assert "CONFIRM_COST" in err

    assert eval_conversational_agent.main(["--confirm-cost", "no"]) == 1
    assert "CONFIRM_COST" in capsys.readouterr().err

    monkeypatch.setenv("CONFIRM_COST", "false")
    assert eval_conversational_agent.main([]) == 1
    assert "CONFIRM_COST" in capsys.readouterr().err
    assert called == []


def test_eval_script_runs_with_confirm_cost_and_renders_json_and_markdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://app:8000")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")

    def _fake_suite_runner(
        config: ConversationalAgentConfig,
        scenarios: list[eval_conversational_agent.EvalScenario],
        *,
        token_fetcher: Any = None,
    ) -> eval_conversational_agent.EvalSuiteResult:
        del token_fetcher
        results = tuple(
            eval_conversational_agent.EvalScenarioResult(
                name=scenario.name,
                passed=True,
                tools_called=scenario.expected_tools,
                guardrail_events=(),
                latency_ms=12.5,
                turn_count=len(scenario.turns),
                notes="ok",
            )
            for scenario in scenarios
        )
        return eval_conversational_agent.EvalSuiteResult(
            passed=True,
            model_name=config.model_name,
            api_base_url=config.forseti_api_base_url,
            total_scenarios=len(results),
            passed_count=len(results),
            failed_count=0,
            guardrail_event_count=0,
            scenarios=results,
        )

    json_out = tmp_path / "eval.json"
    code_json = eval_conversational_agent.main(
        ["--confirm-cost", "yes", "--json", "--output", str(json_out)],
        suite_runner=_fake_suite_runner,
    )
    assert code_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is True
    assert parsed["total_scenarios"] == len(eval_conversational_agent.DEFAULT_SCENARIOS)
    assert json.loads(json_out.read_text(encoding="utf-8")) == parsed

    monkeypatch.setenv("CONFIRM_COST", "true")
    md_out = tmp_path / "eval.md"
    code_md = eval_conversational_agent.main(
        ["--scenario", "universe_and_profile", "--output", str(md_out)],
        suite_runner=_fake_suite_runner,
    )
    assert code_md == 0
    markdown = capsys.readouterr().out
    assert "# Conversational Agent Live Evaluation" in markdown
    assert "| universe_and_profile | PASS | list_universe, get_ticker | 0 |" in markdown
    assert md_out.read_text(encoding="utf-8") == markdown


def test_eval_script_render_markdown_escapes_pipes_and_newlines():
    suite = eval_conversational_agent.EvalSuiteResult(
        passed=False,
        model_name="gemini-2.5-flash",
        api_base_url="http://app:8000",
        total_scenarios=1,
        passed_count=0,
        failed_count=1,
        guardrail_event_count=0,
        scenarios=(
            eval_conversational_agent.EvalScenarioResult(
                name="pipe|name\nline2",
                passed=False,
                tools_called=("tool|a", "tool\nb"),
                guardrail_events=(),
                latency_ms=42.0,
                turn_count=1,
                notes="bad | note\nsecond line",
            ),
        ),
    )

    rendered = eval_conversational_agent.render_markdown(suite)
    table_rows = [line for line in rendered.splitlines() if line.startswith("| pipe")]
    assert len(table_rows) == 1
    assert "| pipe\\|name line2 | FAIL | tool\\|a, tool b | 0 | 42 | bad \\| note second line |" == table_rows[0]


def test_eval_script_collects_guardrail_logs_when_root_logger_silenced(monkeypatch: pytest.MonkeyPatch):
    api = _MockForsetiApi()
    config = ConversationalAgentConfig(
        model_name="gemini-2.5-flash",
        forseti_api_base_url="http://app:8000",
        auth_mode="none",
    )
    spec_dict = load_openapi_spec(config.forseti_api_base_url, spec_path=config.openapi_spec_path)
    transport = httpx.MockTransport(api.handle)
    toolset = OpenAPIToolset(
        spec_dict=spec_dict,
        header_provider=build_header_provider(config),
        allow_private_network_access=config.allow_private_network_access,
        httpx_client_factory=lambda: httpx.AsyncClient(transport=transport),
    )
    llm = ScriptedLlm(
        [
            _tool_call_response("get_ticker", {"symbol": "ZZZZZZ"}, call_id="c1"),
            _text_response("ZZZZZZ looks like a trade with entry range 50.0 - 52.0 and stop loss 45.0."),
        ]
    )
    agent = build_root_agent(config, toolset=toolset).model_copy(update={"model": llm})
    monkeypatch.setattr(eval_conversational_agent, "build_root_agent", lambda *_a, **_kw: agent)

    root_logger = logging.getLogger()
    guardrail_logger = logging.getLogger(eval_conversational_agent.GUARDRAIL_LOGGER_NAME)
    prev_root_level = root_logger.level
    prev_guardrail_level = guardrail_logger.level
    root_logger.setLevel(logging.ERROR)
    guardrail_logger.setLevel(logging.NOTSET)
    try:
        scenario = eval_conversational_agent.EvalScenario(
            name="unknown_ticker_404",
            description="Check 404 guardrail capture under silenced root logger.",
            turns=("Fetch ZZZZZZ.",),
            expected_tools=("get_ticker",),
        )
        result = asyncio.run(eval_conversational_agent._run_single_scenario(scenario, config, None))
        post_run_level = guardrail_logger.level
    finally:
        guardrail_logger.setLevel(prev_guardrail_level)
        root_logger.setLevel(prev_root_level)

    assert result.passed is False
    assert len(result.guardrail_events) == 1
    assert result.guardrail_events[0].action == "replaced"
    assert "invented_without_analysis" in result.guardrail_events[0].categories
    assert post_run_level == logging.NOTSET


def test_ops_workflow_preserves_scorecard_cleanup_and_eval_gating():
    workflows_dir = Path(__file__).resolve().parents[2] / ".github/workflows"
    scorecard_workflow = yaml.safe_load((workflows_dir / "cloud-scorecard.yml").read_text(encoding="utf-8"))
    scorecard_steps = scorecard_workflow["jobs"]["scorecard"]["steps"]
    assert scorecard_steps[-1]["name"] == "Remove runner-local captures"
    assert scorecard_steps[-1]["if"] == "always()"
    assert scorecard_steps[-1]["run"].strip() == "rm -f scorecard.md comment.md"

    workflow = yaml.safe_load((workflows_dir / "ops.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert "scorecard" not in jobs

    eval_job = jobs["conversational_eval"]
    eval_condition = eval_job["if"]
    assert "github.event_name == 'workflow_dispatch'" in eval_condition
    assert "inputs.eval_conversational_agent" in eval_condition
    assert "inputs.confirm_cost == 'yes'" in eval_condition
    assert "inputs.confirm_cost == '1'" in eval_condition
    assert "inputs.confirm_cost == 'true'" in eval_condition

    eval_steps = eval_job["steps"]
    auth_steps = [
        step for step in eval_steps if str(step.get("uses", "")).startswith("google-github-actions/auth@")
    ]
    assert len(auth_steps) == 2
    for step in auth_steps:
        assert step["with"]["service_account"] == "${{ vars.GCP_OPS_SA }}"
    token_step = next(step for step in eval_steps if step.get("id") == "ops_id_token")
    assert token_step["with"]["token_format"] == "id_token"

    run_step = next(step for step in eval_steps if step.get("name") == "Run conversational agent live evaluation")
    assert run_step["env"]["FORSETI_API_ID_TOKEN"] == "${{ steps.ops_id_token.outputs.id_token }}"

    cleanup_steps = [step for step in eval_steps if step.get("name") == "Remove runner-local captures"]
    assert len(cleanup_steps) == 1
    assert eval_steps[-1] is cleanup_steps[0]
    assert eval_steps[-1]["if"] == "always()"
    assert eval_steps[-1]["run"].strip() == "rm -f eval-report.md"

    eval_runs = "\n".join(step.get("run", "") for step in eval_steps)
    assert "scripts.eval_conversational_agent" in eval_runs
    assert "--confirm-cost" in eval_runs
    assert "scorecard.md" not in eval_runs
    assert "comment.md" not in eval_runs
