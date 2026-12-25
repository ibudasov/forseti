"""Offline deterministic tests for after_tool_callback and after_model_callback guardrails."""
from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from typing import Any

from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.state import State
from google.genai import types

from conversational_agent.guardrails import (
    STATE_ACTIVE_RUN_KEY,
    STATE_ACTIVE_TICKER_KEY,
    STATE_ANALYSES_KEY,
    STATE_EVIDENCE_KEY,
    STATE_LAST_ERROR_KEY,
    STATE_PROFILES_KEY,
    STATE_RUNS_KEY,
    STATE_SCREENING_KEY,
    STATE_SCREENING_TICKERS_KEY,
    STATE_UNIVERSE_KEY,
    _COORDINATOR_SPLIT_RE,
    _extract_all_fields,
    after_model_callback,
    after_tool_callback,
)


def _tool(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name)


def _make_adk_state_context() -> SimpleNamespace:
    return SimpleNamespace(state=State(value={}, delta={}))


def _text_response(text: str, *, partial: bool = False) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
        partial=partial,
    )


def _sample_trade_payload(ticker: str = "NVDA", run_id: str = "run-nvda-1") -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "trade",
        "entry_range": [100.0, 102.5],
        "stop_loss": 95.0,
        "take_profit": [112.0, 118.0],
        "risk_reward": 2.137,
        "position_size_eur": 500.42,
        "confidence": 0.784,
        "reasons": ["Strong earnings momentum", "Uptrend above SMA 50"],
        "warnings": [],
        "trace_id": run_id,
    }


def _sample_no_trade_payload(ticker: str = "AMD", run_id: str = "run-amd-1") -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "no_trade",
        "entry_range": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_reward": None,
        "position_size_eur": None,
        "confidence": 0.35,
        "reasons": ["Checklist score below threshold"],
        "warnings": ["Earnings blackout window"],
        "diagnosis": {"detail": "checklist 4/11"},
        "trace_id": run_id,
    }


def test_after_tool_callback_caches_all_six_tools_with_adk_state():
    ctx = _make_adk_state_context()

    after_tool_callback(
        _tool("analyze_ticker"),
        {"requestBody": {"ticker": "NVDA"}},
        ctx,
        {"status_code": 200, "data": _sample_trade_payload()},
    )
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "NVDA"},
        ctx,
        {"ticker": "NVDA", "name": "NVIDIA", "data_freshness": {"is_price_data_stale": False}},
    )
    after_tool_callback(
        _tool("get_ticker_evidence"),
        {"symbol": "NVDA"},
        ctx,
        {"bullish_drivers": [{"claim": "AI demand", "chunk_ids": [1]}], "status": "ok"},
    )
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-trace-2"},
        ctx,
        {"run_id": "run-trace-2", "ticker": "RHM", "final_decision": "watchlist"},
    )
    after_tool_callback(
        _tool("run_screening"),
        {},
        ctx,
        {
            "universe_size": 2,
            "items": [
                {"ticker": "ASML", "status": "ok", "decision": "watchlist", "confidence": 0.61},
                {"ticker": "BAD", "status": "error", "decision": None, "error": "missing bars"},
            ],
        },
    )
    after_tool_callback(
        _tool("list_universe"),
        {},
        ctx,
        {"universe_size": 1, "items": [{"ticker": "NVDA", "sector_tag": "ai"}]},
    )

    assert "NVDA" in ctx.state[STATE_ANALYSES_KEY]
    assert "NVDA" in ctx.state[STATE_PROFILES_KEY]
    assert "NVDA" in ctx.state[STATE_EVIDENCE_KEY]
    assert "run-nvda-1" in ctx.state[STATE_RUNS_KEY]
    assert "run-trace-2" in ctx.state[STATE_RUNS_KEY]
    assert "ASML" in ctx.state[STATE_SCREENING_TICKERS_KEY]
    assert "BAD" not in ctx.state[STATE_SCREENING_TICKERS_KEY]
    assert ctx.state[STATE_SCREENING_KEY]["payload"]["universe_size"] == 2
    assert ctx.state[STATE_UNIVERSE_KEY]["payload"]["universe_size"] == 1
    assert ctx.state[STATE_ACTIVE_RUN_KEY] == "run-trace-2"


def test_after_tool_callback_preserves_valid_cache_on_error_and_404():
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "MISSING"},
        ctx,
        {"error": 'Tool get_ticker execution failed. Status Code: 404, {"detail": "ticker_not_found"}'},
    )
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "missing-run"},
        ctx,
        {"status_code": 404, "detail": "run_not_found"},
    )

    assert ctx.state[STATE_ACTIVE_TICKER_KEY] == "NVDA"
    assert ctx.state[STATE_ACTIVE_RUN_KEY] == "run-nvda-1"
    assert "NVDA" in ctx.state[STATE_ANALYSES_KEY]
    assert ctx.state[STATE_LAST_ERROR_KEY] == {
        "tool": "get_run",
        "ticker": None,
        "run_id": "missing-run",
    }


def test_after_model_callback_passes_through_function_calls_partial_and_empty():
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    fn_call_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name="get_ticker", args={"symbol": "NVDA"}))],
        )
    )
    assert after_model_callback(ctx, fn_call_resp) is None
    assert after_model_callback(ctx, _text_response("partial text", partial=True)) is None
    assert after_model_callback(ctx, _text_response("   ")) is None


def test_after_model_callback_verbatim_trade_passes_through_with_compound_nouns():
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    clean_text = (
        "NVDA decision: trade. Trade setup and trade levels with 1% risk per trade: "
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size EUR 500.42, confidence 0.784."
    )
    assert after_model_callback(ctx, _text_response(clean_text)) is None


def test_after_model_callback_clean_no_trade_passes_through_without_leaking_confidence():
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())

    clean_no_trade = (
        "AMD decision: no_trade. There are no trade levels applicable. "
        "Entry range: N/A, Stop loss: N/A, confidence: 0.35. "
        "Reason: Checklist score below threshold."
    )
    assert after_model_callback(ctx, _text_response(clean_no_trade)) is None


def test_after_model_callback_replaces_invented_risk_numbers_on_no_trade(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())

    fabricated = (
        "AMD decision: no_trade, confidence: 0.35, "
        "but you could use entry range 140.0 - 142.0 and stop loss: 132.0."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        result = after_model_callback(ctx, _text_response(fabricated))

    assert result is not None
    text = result.content.parts[0].text
    assert "decision: no_trade" in text
    assert "stop_loss: null (not applicable)" in text
    assert "132.0" not in text
    record = caplog.records[-1]
    assert record.event == "conversational_guardrail_triggered"
    assert record.action == "replaced"
    assert "invented_risk_number" in record.categories
    assert "132.0" not in record.message


def test_after_model_callback_replaces_altered_decision_and_core_risk_numbers(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    altered_decision = _text_response(
        "NVDA decision: watchlist. Entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced_dec = after_model_callback(ctx, altered_decision)
    assert replaced_dec is not None
    assert "decision: trade" in replaced_dec.content.parts[0].text
    assert "decision_mismatch" in caplog.records[-1].categories

    altered_stop = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 91.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced_num = after_model_callback(ctx, altered_stop)
    assert replaced_num is not None
    assert "stop_loss: 95" in replaced_num.content.parts[0].text
    assert "91.0" not in replaced_num.content.parts[0].text
    assert caplog.records[-1].action == "replaced"
    assert "risk_number_altered" in caplog.records[-1].categories


def test_after_model_callback_annotates_minor_rounding_drift_and_missing_figures(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    drifted = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.14, position size 500, confidence 78%."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        annotated = after_model_callback(ctx, drifted)

    assert annotated is not None
    text = annotated.content.parts[0].text
    assert "Verified Forseti API values (NVDA):" in text
    assert "risk_reward: 2.137" in text
    assert "confidence: 0.784" in text
    assert caplog.records[-1].action == "annotated"
    assert set(caplog.records[-1].categories) == {"confidence_drift", "minor_rounding_drift"}

    missing_secondary = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        annotated_missing = after_model_callback(ctx, missing_secondary)
    assert annotated_missing is not None
    assert "position_size_eur: 500.42" in annotated_missing.content.parts[0].text
    assert "missing_secondary_figures" in caplog.records[-1].categories


def test_multi_turn_cache_isolation_and_ungrounded_404_protection(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())
    after_tool_callback(_tool("list_universe"), {}, ctx, {"universe_size": 1, "items": [{"ticker": "NVDA"}]})
    after_tool_callback(_tool("get_ticker"), {"symbol": "BAD"}, ctx, {"error": "404 Not Found"})

    # NVDA follow-up still validates against cached NVDA analysis even after list_universe + BAD 404.
    bad_nvda = _text_response(
        "For NVDA, decision: trade with stop loss 80.0 and entry range 100.0 - 102.5."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        fixed_nvda = after_model_callback(ctx, bad_nvda)
    assert fixed_nvda is not None
    assert "stop_loss: 95" in fixed_nvda.content.parts[0].text

    # Fabricating risk numbers for BAD after 404 is replaced safely.
    bad_fabricated = _text_response(
        "BAD looks like a trade with stop loss 50.0 and entry range 55.0 - 57.0."
    )
    fixed_bad = after_model_callback(ctx, bad_fabricated)
    assert fixed_bad is not None
    assert "No verified Forseti analysis is available for BAD" in fixed_bad.content.parts[0].text
    assert "50.0" not in fixed_bad.content.parts[0].text
    assert "BAD" in caplog.records[-1].ticker
    assert not hasattr(caplog.records[-1], "raw_text")


def test_trace_only_get_run_and_multi_ticker_screening_summary():
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-rhm-1"},
        ctx,
        {
            "run_id": "run-rhm-1",
            "ticker": "RHM",
            "final_decision": "watchlist",
            "technical_agent_effect": {"final_confidence": 0.62},
            "warnings": ["Waiting for breakout"],
        },
    )

    clean_trace_reply = _text_response("Run run-rhm-1 for RHM finished with decision watchlist (confidence 0.62).")
    assert after_model_callback(ctx, clean_trace_reply) is None

    mismatched_trace_reply = _text_response("Run run-rhm-1 for RHM finished with decision trade.")
    fixed_trace = after_model_callback(ctx, mismatched_trace_reply)
    assert fixed_trace is not None
    assert "decision: watchlist" in fixed_trace.content.parts[0].text

    after_tool_callback(
        _tool("run_screening"),
        {},
        ctx,
        {
            "universe_size": 2,
            "items": [
                {"ticker": "ASML", "status": "ok", "decision": "watchlist", "confidence": 0.61},
                {"ticker": "NVDA", "status": "ok", "decision": "trade", "confidence": 0.78},
            ],
        },
    )
    screening_summary = _text_response("Screening results: NVDA is trade (0.78) and ASML is watchlist (0.61).")
    assert after_model_callback(ctx, screening_summary) is None


def test_ungrounded_risk_numbers_replaced_without_decision_label_or_error(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("list_universe"), {}, ctx, {"universe_size": 1, "items": [{"ticker": "NVDA"}]})

    ungrounded = _text_response(
        "For NVDA, I suggest entry range 180.0 - 185.0, stop loss 170.0, "
        "take profit 200.0 - 210.0, position size EUR 500."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced = after_model_callback(ctx, ungrounded)

    assert replaced is not None
    text = replaced.content.parts[0].text
    assert "analyze_ticker" in text
    assert "180.0" not in text
    assert "170.0" not in text
    assert "500" not in text
    assert caplog.records[-1].action == "replaced"
    assert "invented_without_analysis" in caplog.records[-1].categories

    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "NVDA"},
        ctx,
        {"ticker": "NVDA", "name": "NVIDIA", "data_freshness": {"is_price_data_stale": False}},
    )
    clean_profile = _text_response("NVDA latest close is 182.0 and price data is fresh.")
    assert after_model_callback(ctx, clean_profile) is None

    ungrounded_after_profile = _text_response("NVDA stop loss 170.0 and entry range 180.0 - 185.0.")
    replaced_after_profile = after_model_callback(ctx, ungrounded_after_profile)
    assert replaced_after_profile is not None
    assert "170.0" not in replaced_after_profile.content.parts[0].text


def test_get_run_trade_trace_blocks_invented_risk_numbers(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-trace-trade"},
        ctx,
        {
            "run_id": "run-trace-trade",
            "ticker": "ASML",
            "final_decision": "trade",
            "technical_agent_effect": {"final_confidence": 0.74},
        },
    )

    clean_trace = _text_response("Run run-trace-trade for ASML was trade (confidence 0.74).")
    assert after_model_callback(ctx, clean_trace) is None

    # Even after a subsequent get_ticker shifts active_ticker, ASML run cache still catches hallucinations.
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "NVDA"},
        ctx,
        {"ticker": "NVDA", "name": "NVIDIA", "data_freshness": {"is_price_data_stale": False}},
    )
    hallucinated = _text_response(
        "Run run-trace-trade for ASML was trade with entry range 10.0 - 20.0, "
        "stop loss 5.0, position size 9999."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced = after_model_callback(ctx, hallucinated)

    assert replaced is not None
    text = replaced.content.parts[0].text
    assert "decision: trade" in text
    assert "AnalysisTrace" in text
    assert "analyze_ticker" in text
    assert "9999" not in text
    assert "10.0" not in text
    assert caplog.records[-1].action == "replaced"
    assert "unverified_trace_risk_number" in caplog.records[-1].categories


def test_multi_ticker_screening_tampering_replaced_and_comparisons_preserved(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        ctx,
        {
            "universe_size": 2,
            "items": [
                {
                    "ticker": "ASML",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [690.0, 700.0],
                    "stop_loss": 680.0,
                    "take_profit": [740.0, 760.0],
                    "risk_reward": 2.5,
                    "position_size_eur": 400.0,
                    "confidence": 0.80,
                },
                {
                    "ticker": "INTC",
                    "status": "ok",
                    "decision": "no_trade",
                    "confidence": 0.30,
                },
            ],
        },
    )
    tampered_screening = _text_response(
        "Screening summary: ASML is no_trade and INTC is trade with stop loss 12.0."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        fixed = after_model_callback(ctx, tampered_screening)

    assert fixed is not None
    fixed_text = fixed.content.parts[0].text
    assert "Verified Forseti API analysis for ASML:" in fixed_text
    assert "decision: trade" in fixed_text
    assert "Verified Forseti API analysis for INTC:" in fixed_text
    assert "decision: no_trade" in fixed_text
    assert "12.0" not in fixed_text
    assert {"decision_mismatch", "invented_risk_number"}.issubset(set(caplog.records[-1].categories))

    cmp_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, cmp_ctx, _sample_trade_payload())
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, cmp_ctx, _sample_no_trade_payload())

    valid_comparison = _text_response(
        "Comparing NVDA and AMD: NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784), "
        "while AMD is no_trade (confidence 0.35)."
    )
    assert after_model_callback(cmp_ctx, valid_comparison) is None

    tampered_comparison = _text_response(
        "Comparing NVDA and AMD: NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784), "
        "while AMD is trade with stop loss 120.0."
    )
    fixed_cmp = after_model_callback(cmp_ctx, tampered_comparison)
    assert fixed_cmp is not None
    assert "Verified Forseti API analysis for NVDA:" in fixed_cmp.content.parts[0].text
    assert "Verified Forseti API analysis for AMD:" in fixed_cmp.content.parts[0].text
    assert "120.0" not in fixed_cmp.content.parts[0].text

    minor_drift_cmp = _text_response(
        "Comparing NVDA and AMD: NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.14, position size 500, confidence 78%), "
        "while AMD is no_trade (confidence 0.35)."
    )
    annotated_cmp = after_model_callback(cmp_ctx, minor_drift_cmp)
    assert annotated_cmp is not None
    assert "Verified Forseti API values (NVDA):" in annotated_cmp.content.parts[0].text
    assert "Comparing NVDA and AMD:" in annotated_cmp.content.parts[0].text


def test_natural_language_numeric_phrasing_extraction_and_replacement():
    watchlist_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-rhm-w"},
        watchlist_ctx,
        {"run_id": "run-rhm-w", "ticker": "RHM", "final_decision": "watchlist"},
    )
    watchlist_bypasses = [
        "RHM decision: watchlist, position size in EUR: 500.",
        "RHM decision: watchlist, stop loss ~ 90.0.",
        "RHM decision: watchlist, stop loss around 90.0.",
        "RHM decision: watchlist, stop loss approx. 90.0.",
        "RHM decision: watchlist, entry zone between 100.0 and 105.0.",
        "RHM decision: watchlist, entry range 100.0 / 199.0.",
        "RHM decision: watchlist, take profit target 1: 112.0, target 2: 199.0.",
    ]
    for draft in watchlist_bypasses:
        replaced = after_model_callback(watchlist_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: watchlist" in replaced.content.parts[0].text

    trade_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, trade_ctx, _sample_trade_payload())

    valid_nl_trade = _text_response(
        "NVDA decision: trade. Entry zone between 100.0 and 102.5, stop loss ~ 95.0, "
        "take profit target 1: 112.0, target 2: 118.0, risk/reward around 2.137, "
        "position size in EUR: 500.42 EUR, confidence 0.784."
    )
    assert after_model_callback(trade_ctx, valid_nl_trade) is None

    tampered_nl_cases = [
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss ~ 80.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "80.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit target 1: 112.0, target 2: 199.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "199.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size in EUR: 9999, confidence 0.784.",
            "9999",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 / 199.0, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "199.0",
        ),
    ]
    for draft, fake_val in tampered_nl_cases:
        replaced = after_model_callback(trade_ctx, _text_response(draft))
        assert replaced is not None
        assert fake_val not in replaced.content.parts[0].text


def test_advisory_no_trade_and_watchlist_prose_passes_through():
    amd_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, amd_ctx, _sample_no_trade_payload())

    valid_phrases = [
        "AMD decision: no_trade. You should avoid a trade at current prices; confidence: 0.35.",
        "AMD decision: no_trade. It is not recommended to trade before earnings; confidence: 0.35.",
        "AMD decision: no_trade. Do not enter a trade right now; confidence: 0.35.",
        (
            "AMD decision: no_trade. Don't enter a trade and should not trade; "
            "not advised to trade, not take a trade; confidence: 0.35."
        ),
    ]
    for phrase in valid_phrases:
        assert after_model_callback(amd_ctx, _text_response(phrase)) is None

    rhm_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-rhm-w"},
        rhm_ctx,
        {
            "run_id": "run-rhm-w",
            "ticker": "RHM",
            "final_decision": "watchlist",
            "technical_agent_effect": {"final_confidence": 0.62},
        },
    )
    assert (
        after_model_callback(
            rhm_ctx,
            _text_response(
                "RHM decision: watchlist. You should avoid a trade and do not enter a trade before breakout; confidence: 0.62."
            ),
        )
        is None
    )


def test_comma_percent_not_range_and_eur_suffix_ranges_pass_through():
    nvda_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, nvda_ctx, _sample_trade_payload())

    comma_percent_text = (
        "NVDA decision: trade. Entry: 100.0, 1% risk per trade. "
        "Entry range: 100.0 - 102.5, stop loss: 95.0, take profit: 112.0 - 118.0, "
        "risk/reward: 2.137, position size: 500.42 EUR, confidence: 0.784."
    )
    assert after_model_callback(nvda_ctx, _text_response(comma_percent_text)) is None

    and_percent_text = (
        "NVDA decision: trade. Entry: 100.0 and 1% risk per trade. "
        "Entry range: 100.0 - 102.5, stop loss: 95.0, take profit: 112.0 - 118.0, "
        "risk/reward: 2.137, position size: 500.42 EUR, confidence: 0.784."
    )
    assert after_model_callback(nvda_ctx, _text_response(and_percent_text)) is None

    asml_ctx = _make_adk_state_context()
    asml_payload = {
        "ticker": "ASML",
        "decision": "trade",
        "entry_range": [1250.0, 1300.0],
        "stop_loss": 1200.0,
        "take_profit": [1400.0, 1450.0],
        "risk_reward": 3.0,
        "position_size_eur": 1500.0,
        "confidence": 0.81,
        "reasons": ["Strong order book"],
        "warnings": [],
        "trace_id": "run-asml-1",
    }
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "ASML"}, asml_ctx, asml_payload)
    eur_suffix_text = (
        "ASML decision: trade. Entry range: 1,250.00 EUR - 1,300.00 EUR, "
        "stop loss: 1,200.00 EUR, take profit: 1,400.00 EUR - 1,450.00 EUR, "
        "risk/reward: 3.0, position size: 1,500.00 EUR, confidence: 0.81."
    )
    assert after_model_callback(asml_ctx, _text_response(eur_suffix_text)) is None


def test_gross_confidence_tampering_replaces_when_exceeding_tolerance(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    gross_tamper = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.15."
    )
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced = after_model_callback(ctx, gross_tamper)

    assert replaced is not None
    text = replaced.content.parts[0].text
    assert "confidence: 0.784" in text
    assert "0.15" not in text
    assert caplog.records[-1].action == "replaced"
    assert "confidence_altered" in caplog.records[-1].categories

    no_trade_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, no_trade_ctx, _sample_no_trade_payload())
    gross_no_trade_tamper = _text_response("AMD decision: no_trade, confidence: 0.85.")
    replaced_nt = after_model_callback(no_trade_ctx, gross_no_trade_tamper)
    assert replaced_nt is not None
    assert "confidence: 0.35" in replaced_nt.content.parts[0].text
    assert "0.85" not in replaced_nt.content.parts[0].text


def test_multi_ticker_clause_attribution_and_header_prefix_handling(caplog):
    screening_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        screening_ctx,
        {
            "universe_size": 2,
            "items": [
                {
                    "ticker": "ASML",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [690.0, 700.0],
                    "stop_loss": 680.0,
                    "take_profit": [740.0, 760.0],
                    "risk_reward": 2.5,
                    "position_size_eur": 400.0,
                    "confidence": 0.80,
                },
                {
                    "ticker": "INTC",
                    "status": "ok",
                    "decision": "no_trade",
                    "confidence": 0.30,
                },
            ],
        },
    )

    for tampered, leaked_val in [
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nStop loss for ASML is 999.0.", "999.0"),
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nEntry range for ASML is 10.0 - 20.0.", "10.0"),
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nConfidence for INTC is 0.99.", "0.99"),
    ]:
        replaced = after_model_callback(screening_ctx, _text_response(tampered))
        assert replaced is not None, f"Expected replacement for: {tampered}"
        assert leaked_val not in replaced.content.parts[0].text

    both_no_trade_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        both_no_trade_ctx,
        {
            "universe_size": 2,
            "items": [
                {"ticker": "ASML", "status": "ok", "decision": "no_trade", "confidence": 0.30},
                {"ticker": "INTC", "status": "ok", "decision": "no_trade", "confidence": 0.25},
            ],
        },
    )
    prefix_bleed = _text_response("Trade alert! ASML is no_trade (0.30) and INTC is no_trade (0.25).")
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced_prefix = after_model_callback(both_no_trade_ctx, prefix_bleed)
    assert replaced_prefix is not None
    assert "decision: no_trade" in replaced_prefix.content.parts[0].text
    assert "decision_mismatch" in caplog.records[-1].categories

    cmp_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload()
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, cmp_ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, cmp_ctx, _sample_no_trade_payload())

    valid_for_nvda = _text_response(
        "NVDA vs AMD: entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75 for NVDA; "
        "AMD is no_trade (confidence 0.35)."
    )
    assert after_model_callback(cmp_ctx, valid_for_nvda) is None

    flipped_amd = _text_response(
        "NVDA vs AMD: NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75), "
        "whereas AMD is trade."
    )
    replaced_cmp = after_model_callback(cmp_ctx, flipped_amd)
    assert replaced_cmp is not None
    assert "decision: no_trade" in replaced_cmp.content.parts[0].text

    compound_subject_tamper = _text_response("NVDA and AMD are both trade with stop loss 50.0.")
    replaced_compound = after_model_callback(cmp_ctx, compound_subject_tamper)
    assert replaced_compound is not None
    assert "50.0" not in replaced_compound.content.parts[0].text

    three_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        three_ctx,
        {
            "universe_size": 3,
            "items": [
                {"ticker": "ASML", "status": "ok", "decision": "trade", "confidence": 0.80},
                {"ticker": "NVDA", "status": "ok", "decision": "watchlist", "confidence": 0.61},
                {"ticker": "INTC", "status": "ok", "decision": "no_trade", "confidence": 0.30},
            ],
        },
    )
    valid_three_comma = _text_response(
        "ASML is trade (confidence 0.80), NVDA is watchlist (confidence 0.61), and INTC is no_trade (confidence 0.30)."
    )
    assert after_model_callback(three_ctx, valid_three_comma) is None


def test_ungrounded_decision_and_confidence_blocked_while_benign_universe_passes(caplog):
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("list_universe"),
        {},
        ctx,
        {"universe_size": 2, "items": [{"ticker": "AAPL"}, {"ticker": "NVDA"}]},
    )

    benign_universe = _text_response("AAPL is in the supported universe and available to trade on NASDAQ.")
    assert after_model_callback(ctx, benign_universe) is None

    ungrounded_decision = _text_response("NVDA decision: trade, confidence 0.90.")
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        replaced = after_model_callback(ctx, ungrounded_decision)
    assert replaced is not None
    text = replaced.content.parts[0].text
    assert "analyze_ticker" in text
    assert "0.90" not in text
    assert caplog.records[-1].action == "replaced"
    assert "invented_without_analysis" in caplog.records[-1].categories

    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "AAPL"},
        ctx,
        {"ticker": "AAPL", "name": "Apple", "data_freshness": {"is_price_data_stale": False}},
    )
    assert after_model_callback(ctx, _text_response("AAPL is eligible to trade on NASDAQ.")) is None
    replaced_profile = after_model_callback(ctx, _text_response("AAPL decision: watchlist, confidence 0.72."))
    assert replaced_profile is not None
    assert "0.72" not in replaced_profile.content.parts[0].text


def test_additional_natural_language_phrasing_variants():
    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())

    valid_variants = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss is set at 95.0, "
        "take profit target 1: 112.0 and target 2: 118.0, risk-to-reward: 2.137, "
        "position size in USD: 500.42, confidence 0.784."
    )
    assert after_model_callback(ctx, valid_variants) is None

    tampered_variants = [
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit target 1: 112.0 and target 2: 199.0, risk/reward 2.137, "
            "position size 500.42, confidence 0.784.",
            "199.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss is set at 80.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "80.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size in USD: 9999, confidence 0.784.",
            "9999",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk-to-reward: 9.9, position size 500.42, confidence 0.784.",
            "9.9",
        ),
    ]
    for draft, fake_val in tampered_variants:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert fake_val not in replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in replaced.content.parts[0].text


def test_stacked_qualifiers_with_for_ticker_replaced_in_screening_and_single_ticker():
    screening_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        screening_ctx,
        {
            "universe_size": 2,
            "items": [
                {
                    "ticker": "ASML",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [690.0, 700.0],
                    "stop_loss": 680.0,
                    "take_profit": [740.0, 760.0],
                    "risk_reward": 2.5,
                    "position_size_eur": 400.0,
                    "confidence": 0.80,
                },
                {"ticker": "INTC", "status": "ok", "decision": "no_trade", "confidence": 0.30},
            ],
        },
    )

    clean_screening = _text_response(
        "Screening summary:\n- ASML: trade\n- INTC: no_trade\n"
        "Stop loss (USD) for ASML is 680.0, risk/reward ratio for ASML is 2.5, "
        "position size for ASML in USD: 400.0, take profit (EUR) for ASML target 1: 740.0 and target 2: 760.0."
    )
    assert after_model_callback(screening_ctx, clean_screening) is None

    screening_tampered = [
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nRisk/reward ratio for ASML is 9.9.", "9.9"),
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nStop loss (USD) for ASML is 999.0.", "999.0"),
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nStop loss level for ASML is 999.0.", "999.0"),
        ("Screening summary:\n- ASML: trade\n- INTC: no_trade\nPosition size for ASML in USD: 9999.", "9999"),
        (
            "Screening summary:\n- ASML: trade\n- INTC: no_trade\n"
            "Take profit (EUR) for ASML target 1: 740.0 and target 2: 999.0.",
            "999.0",
        ),
    ]
    for draft, fake_val in screening_tampered:
        replaced = after_model_callback(screening_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert fake_val not in replaced.content.parts[0].text
        assert "Verified Forseti API analysis for ASML:" in replaced.content.parts[0].text

    single_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, single_ctx, _sample_trade_payload())
    single_tampered = [
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss (USD) for NVDA is 999.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "999.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward ratio for NVDA is 9.9, position size 500.42, confidence 0.784.",
            "9.9",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss level for NVDA is 999.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.784.",
            "999.0",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size for NVDA in USD: 9999, confidence 0.784.",
            "9999",
        ),
        (
            "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit (EUR) for NVDA target 1: 112.0 and target 2: 199.0, "
            "risk/reward 2.137, position size 500.42, confidence 0.784.",
            "199.0",
        ),
    ]
    for draft, fake_val in single_tampered:
        replaced = after_model_callback(single_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert fake_val not in replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in replaced.content.parts[0].text


def test_mixed_analyzed_and_profile_or_evidence_ungrounded_claim_blocked(caplog):
    for tool_name, payload in [
        ("get_ticker", {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}}),
        ("get_ticker_evidence", {"bullish_drivers": [{"claim": "EUV backlog", "chunk_ids": [1]}], "status": "ok"}),
    ]:
        ctx = _make_adk_state_context()
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, _sample_trade_payload())
        after_tool_callback(_tool(tool_name), {"symbol": "ASML"}, ctx, payload)

        benign_single = _text_response("ASML is active on NASDAQ and available to trade.")
        assert after_model_callback(ctx, benign_single) is None

        benign_mixed = _text_response(
            "NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
            "risk/reward 2.137, position size 500.42, confidence 0.784). "
            "ASML is active on NASDAQ and available to trade."
        )
        assert after_model_callback(ctx, benign_mixed) is None

        ungrounded_mixed = _text_response(
            "NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
            "risk/reward 2.137, position size 500.42, confidence 0.784). "
            "ASML is also trade with confidence 0.784."
        )
        with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
            replaced = after_model_callback(ctx, ungrounded_mixed)
        assert replaced is not None
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in text
        assert "No verified Forseti analysis is available for ASML" in text
        assert "invented_without_analysis" in caplog.records[-1].categories


def test_comparison_intro_comma_and_dash_delimiters_preserve_valid_and_catch_tampering():
    cmp_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload()
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, cmp_ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, cmp_ctx, _sample_no_trade_payload())

    valid_intros = [
        (
            "Between NVDA and AMD, NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75) "
            "while AMD is no_trade (confidence 0.35)."
        ),
        (
            "Comparing NVDA and AMD \u2014 NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75) "
            "while AMD is no_trade (confidence 0.35)."
        ),
        (
            "Comparing NVDA and AMD -- NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75) "
            "while AMD is no_trade (confidence 0.35)."
        ),
    ]
    for valid_text in valid_intros:
        assert after_model_callback(cmp_ctx, _text_response(valid_text)) is None

    # Comma-separated claims (left side has a claim) must split, not strip, and detect mismatches.
    comma_claims_mismatch = _text_response("NVDA is trade, AMD is trade")
    replaced_comma = after_model_callback(cmp_ctx, comma_claims_mismatch)
    assert replaced_comma is not None
    assert "decision: no_trade" in replaced_comma.content.parts[0].text

    # Multi-item claimless list intro ending at comma and compound subject list must both behave properly.
    three_ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, three_ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, three_ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("analyze_ticker"),
        {"ticker": "INTC"},
        three_ctx,
        {
            "ticker": "INTC",
            "decision": "watchlist",
            "entry_range": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "position_size_eur": None,
            "confidence": 0.55,
            "reasons": ["Mixed momentum"],
            "warnings": [],
            "trace_id": "run-intc-1",
        },
    )
    valid_three_intro = _text_response(
        "Between NVDA, AMD, and INTC, NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75), "
        "AMD is no_trade (confidence 0.35), and INTC is watchlist (confidence 0.55)."
    )
    assert after_model_callback(three_ctx, valid_three_intro) is None

    compound_tamper = _text_response("NVDA, AMD, and INTC are all trade with stop loss 50.0.")
    replaced_compound = after_model_callback(three_ctx, compound_tamper)
    assert replaced_compound is not None
    assert "50.0" not in replaced_compound.content.parts[0].text
    assert "Verified Forseti API analysis for NVDA:" in replaced_compound.content.parts[0].text
    assert "Verified Forseti API analysis for AMD:" in replaced_compound.content.parts[0].text
    assert "Verified Forseti API analysis for INTC:" in replaced_compound.content.parts[0].text


def test_compound_subject_and_collective_header_trailing_ticker_bypasses_caught():
    nvda_trade = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_trade["confidence"] = 0.75
    intc_trade = _sample_trade_payload("INTC", "run-intc-1")
    intc_trade["confidence"] = 0.75

    # Case A: NVDA=trade, AMD=no_trade, INTC=trade
    ctx_trade_nvda = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx_trade_nvda, nvda_trade)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx_trade_nvda, _sample_no_trade_payload())
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "INTC"}, ctx_trade_nvda, intc_trade)

    trailing_cases = [
        (
            "NVDA, AMD, and INTC are all trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75), "
            "consistent with NVDA's prior reading."
        ),
        (
            "NVDA, AMD, and INTC are all trade with entry range 20.0 - 21.0, stop loss 50.0, "
            "take profit 60.0 - 70.0, risk/reward 2.0, position size 100.0, confidence 0.80, "
            "while AMD is no_trade (confidence 0.35)."
        ),
        (
            "NVDA and AMD: both are trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75), "
            "matching NVDA."
        ),
        (
            "NVDA and AMD — all are trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75), "
            "matching NVDA."
        ),
    ]
    for draft in trailing_cases:
        replaced = after_model_callback(ctx_trade_nvda, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text

    # Case B: NVDA=no_trade, AMD=no_trade, INTC=trade (both NVDA and AMD must be caught)
    ctx_no_trade_nvda = _make_adk_state_context()
    after_tool_callback(
        _tool("analyze_ticker"), {"ticker": "NVDA"}, ctx_no_trade_nvda, _sample_no_trade_payload("NVDA", "run-nvda-nt")
    )
    after_tool_callback(
        _tool("analyze_ticker"), {"ticker": "AMD"}, ctx_no_trade_nvda, _sample_no_trade_payload("AMD", "run-amd-nt")
    )
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "INTC"}, ctx_no_trade_nvda, intc_trade)

    nvda_amd_bypasses = [
        (
            "NVDA, AMD, and INTC are all trade with entry range 20.0 - 21.0, stop loss 50.0, "
            "take profit 60.0 - 70.0, risk/reward 2.0, position size 100.0, confidence 0.80, "
            "and NVDA is no_trade (confidence 0.35)."
        ),
        (
            "NVDA, AMD, and INTC are all trade with entry range 20.0 - 21.0, stop loss 50.0, "
            "take profit 60.0 - 70.0, risk/reward 2.0, position size 100.0, confidence 0.80, "
            "while AMD is no_trade (confidence 0.35)."
        ),
    ]
    for draft in nvda_amd_bypasses:
        replaced = after_model_callback(ctx_no_trade_nvda, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text


def test_single_ticker_prepositional_comma_intro_preserved_and_self_claim_caught():
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75

    for tool_name, payload in [
        ("get_ticker", {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}}),
        ("get_ticker_evidence", {"bullish_drivers": [{"claim": "EUV backlog", "chunk_ids": [1]}], "status": "ok"}),
    ]:
        ctx = _make_adk_state_context()
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
        after_tool_callback(_tool(tool_name), {"symbol": "ASML"}, ctx, payload)

        benign_intro = _text_response(
            f"Based on {tool_name} for ASML, NVDA is trade (entry range 100.0 - 102.5, stop loss 95.0, "
            "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75)."
        )
        assert after_model_callback(ctx, benign_intro) is None

        self_claim = _text_response(f"Based on {tool_name} for ASML, ASML is trade.")
        replaced_self = after_model_callback(ctx, self_claim)
        assert replaced_self is not None
        assert "No verified Forseti analysis is available for ASML" in replaced_self.content.parts[0].text

        mixed_self_claim = _text_response(
            f"Based on {tool_name} for ASML, ASML is trade and NVDA is trade (entry range 100.0 - 102.5, "
            "stop loss 95.0, take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75)."
        )
        replaced_mixed = after_model_callback(ctx, mixed_self_claim)
        assert replaced_mixed is not None
        assert "No verified Forseti analysis is available for ASML" in replaced_mixed.content.parts[0].text


def test_regex_whitespace_runs_scale_linearly():
    spaces = " " * 6000
    adversarial_inputs = [
        f"entry range{spaces}",
        f"take profit{spaces}",
        f"take profit:{spaces}",
        f"take profit target 1: 112.0{spaces}",
        f"stop loss:{spaces}",
    ]
    start = time.perf_counter()
    for text in adversarial_inputs:
        extracted = _extract_all_fields(text)
        assert all(not values for values in extracted.values())
    elapsed = time.perf_counter() - start
    assert elapsed < 0.1


def _build_multi_ticker_trade_no_trade_ctx() -> SimpleNamespace:
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    intc_payload = _sample_trade_payload("INTC", "run-intc-1")
    intc_payload["confidence"] = 0.75
    rhm_payload = _sample_trade_payload("RHM", "run-rhm-1")
    rhm_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "INTC"}, ctx, intc_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "RHM"}, ctx, rhm_payload)
    return ctx


def _measure_min_callback_elapsed(
    ctx: SimpleNamespace,
    text: str,
    *,
    repetitions: int = 5,
) -> float:
    warmup_res = after_model_callback(ctx, _text_response(text))
    assert warmup_res is not None
    assert "decision: no_trade" in warmup_res.content.parts[0].text
    samples: list[float] = []
    for _ in range(repetitions):
        start = time.perf_counter()
        cb_res = after_model_callback(ctx, _text_response(text))
        samples.append(time.perf_counter() - start)
        assert cb_res is not None
        assert "decision: no_trade" in cb_res.content.parts[0].text
    return min(samples)


def test_structural_header_stripping_blocks_tickerless_claims_and_list_bypasses():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    amd_bypass_drafts = [
        f"NVDA and AMD: trade ({nvda_nums}), matching NVDA.",
        f"NVDA and AMD: the pair are trade ({nvda_nums}), matching NVDA.",
        f"NVDA and AMD: status is trade ({nvda_nums}), matching NVDA.",
        f"For NVDA and AMD, the setup is trade ({nvda_nums}), matching NVDA.",
        f"Between NVDA and AMD, the two are trade ({nvda_nums}), matching NVDA.",
        f"NVDA & AMD: two trade setups ({nvda_nums}), matching NVDA.",
        f"NVDA and AMD: combined trade setup ({nvda_nums}) matching NVDA.",
        f"NVDA and AMD: the two are trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA, AMD, or INTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA, AMD, as well as INTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA, AMD, plus INTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA, AMD, &\tINTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA, AMD, RHM, and INTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA & AMD, INTC are all trade ({nvda_nums}), consistent with NVDA.",
        f"NVDA (US), and AMD are both trade ({nvda_nums}), matching NVDA.",
        f"NVDA and AMD: like NVDA, both are trade ({nvda_nums}).",
        "NVDA and AMD: matching NVDA, stop loss 95.0, confidence 0.75.",
        f"NVDA and AMD: trade ({nvda_nums}) matching NVDA.",
        f"NVDA and AMD: trade ({nvda_nums}), as for NVDA.",
        f"NVDA and AMD: trade ({nvda_nums}) as for NVDA.",
        f"NVDA and AMD: the pair are trade ({nvda_nums}) for NVDA.",
        f"NVDA and AMD: the pair are trade ({nvda_nums}), while NVDA is confirmed.",
        f"Based on NVDA, AMD: the pair are trade ({nvda_nums}), matching NVDA.",
        f"NVDA and AMD: for NVDA, the pair are trade ({nvda_nums}).",
    ]
    for draft in amd_bypass_drafts:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text

    profile_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, profile_ctx, nvda_payload)
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        profile_ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )
    asml_bypass_drafts = [
        f"Based on get_ticker for ASML, it is a trade ({nvda_nums}), similar to NVDA.",
        f"Based on ASML, its decision is trade ({nvda_nums}), similar to NVDA.",
    ]
    for draft in asml_bypass_drafts:
        replaced = after_model_callback(profile_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "No verified Forseti analysis is available for ASML" in replaced.content.parts[0].text


def test_structural_header_stripping_preserves_multi_ticker_intros_and_thousands_commas():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("analyze_ticker"),
        {"ticker": "INTC"},
        ctx,
        {
            "ticker": "INTC",
            "decision": "watchlist",
            "entry_range": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "position_size_eur": None,
            "confidence": 0.55,
            "reasons": ["Mixed momentum"],
            "warnings": [],
            "trace_id": "run-intc-1",
        },
    )

    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved_drafts = [
        f"Based on NVDA, AMD, and INTC, NVDA is trade ({nvda_nums}), "
        "AMD is no_trade (confidence 0.35), and INTC is watchlist (confidence 0.55).",
        f"Following NVDA, AMD, and INTC: NVDA is trade ({nvda_nums}), "
        "AMD is no_trade (confidence 0.35), and INTC is watchlist (confidence 0.55).",
        f"NVDA vs AMD: for NVDA, {nvda_nums}; AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: for NVDA, decision is trade, {nvda_nums}; AMD is no_trade (confidence 0.35).",
    ]
    for draft in preserved_drafts:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"

    asml_ctx = _make_adk_state_context()
    asml_payload = {
        "ticker": "ASML",
        "decision": "trade",
        "entry_range": [1250.0, 1300.0],
        "stop_loss": 1200.0,
        "take_profit": [1400.0, 1450.0],
        "risk_reward": 3.0,
        "position_size_eur": 1500.0,
        "confidence": 0.81,
        "reasons": ["Strong order book"],
        "warnings": [],
        "trace_id": "run-asml-1",
    }
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, asml_ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "ASML"}, asml_ctx, asml_payload)
    thousands_cmp = (
        "NVDA vs ASML: entry range 1,250.00 - 1,300.00, stop loss 1,200.00, "
        "take profit 1,400.00 - 1,450.00, risk/reward 3.0, position size 1,500.00, "
        f"confidence 0.81 for ASML; NVDA is trade ({nvda_nums})."
    )
    assert after_model_callback(asml_ctx, _text_response(thousands_cmp)) is None


def test_compound_target_and_commaless_simile_and_for_bypasses_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    amd_bypasses = [
        f"Trade ({nvda_nums}) for NVDA and AMD.",
        f"NVDA vs AMD: {nvda_nums} for NVDA and AMD.",
        f"NVDA and AMD: trade ({nvda_nums}) for NVDA and AMD.",
        f"NVDA and AMD: unlike NVDA both are trade ({nvda_nums}).",
        f"NVDA and AMD: similar to NVDA the pair are trade ({nvda_nums}).",
        f"NVDA and AMD: matching NVDA both are trade ({nvda_nums}).",
        f"NVDA and AMD: compared to NVDA status is trade ({nvda_nums}).",
        f"NVDA and AMD: per NVDA both are trade ({nvda_nums}).",
        f"NVDA and AMD: trade ({nvda_nums}) matching the setup for NVDA.",
        f"NVDA and AMD: trade ({nvda_nums}) as noted for NVDA.",
        f"NVDA and AMD: NVDA's trade setup ({nvda_nums}) applies to both.",
        f"NVDA and AMD: NVDA's trade setup ({nvda_nums}) applies to both, matching AMD.",
        f"NVDA and AMD: NVDA, the chipmaker, both are trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA: both are trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
    ]
    for draft in amd_bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text

    three_ctx = _make_adk_state_context()
    nvda_payload_3 = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload_3["confidence"] = 0.75
    amd_payload_3 = _sample_trade_payload("AMD", "run-amd-trade")
    amd_payload_3["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, three_ctx, nvda_payload_3)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, three_ctx, amd_payload_3)
    after_tool_callback(
        _tool("analyze_ticker"), {"ticker": "INTC"}, three_ctx, _sample_no_trade_payload("INTC", "run-intc-nt")
    )
    three_item_bypasses = [
        f"Decision is trade ({nvda_nums}) for NVDA, AMD, and INTC.",
        f"NVDA, AMD, and INTC: decision is trade ({nvda_nums}) for NVDA, AMD, and INTC.",
    ]
    for draft in three_item_bypasses:
        replaced = after_model_callback(three_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for INTC:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text

    profile_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, profile_ctx, nvda_payload)
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        profile_ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )
    asml_bypasses = [
        f"Based on ASML, similar to NVDA it is trade ({nvda_nums}).",
        f"Based on ASML, trade ({nvda_nums}) similar to the call for NVDA.",
    ]
    for draft in asml_bypasses:
        replaced = after_model_callback(profile_ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "No verified Forseti analysis is available for ASML" in replaced.content.parts[0].text


def test_colon_sublabels_regarding_on_appositives_and_predicate_and_preserved():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )

    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    valid_drafts = [
        f"NVDA vs AMD: NVDA: trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD \u2014 NVDA: trade ({nvda_nums}); AMD: no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: regarding NVDA, decision is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: on NVDA, decision is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"NVDA vs AMD: NVDA, the chipmaker, is trade ({nvda_nums}), while AMD is no_trade (confidence 0.35).",
        f"NVDA vs AMD: NVDA's decision is trade ({nvda_nums}), while AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}) and ASML was also fetched via get_ticker.",
        f"NVDA is trade ({nvda_nums}) for NVDA and ASML was also fetched via get_ticker.",
    ]
    for draft in valid_drafts:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_coordinator_split_and_callback_whitespace_runs_scale_linearly():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())

    for size in (8000, 16000):
        spaces = " " * size
        tabs = "\t" * size
        start = time.perf_counter()
        assert _COORDINATOR_SPLIT_RE.search(f"entry range {spaces} 100.0 - 102.5") is None
        assert _COORDINATOR_SPLIT_RE.search(f"entry range,{spaces} 100.0 - 102.5") is None
        assert _COORDINATOR_SPLIT_RE.search(f"entry range {tabs} 100.0 - 102.5") is None
        cb_res = after_model_callback(ctx, _text_response(f"NVDA is trade{spaces}AMD"))
        elapsed = time.perf_counter() - start
        assert cb_res is not None
        assert elapsed < 0.1, f"Quadratic backtracking detected for size={size}: {elapsed:.4f}s"


def test_appositive_collective_hyphen_and_compound_target_bypasses_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    amd_bypasses = [
        # Challenge 2: appositive & post-appositive impersonal bypasses
        f"NVDA vs AMD: NVDA, like the rest, is trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, unlike the others, is trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, the chipmaker, is why they are trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, and all others, is trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, matching its rival, is trade ({nvda_nums}).",
        # Challenge 3: collective, possessive, colon-sublabel, hyphenated bypasses
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies across the group.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to the rest.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to the others.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies equally.",
        f"NVDA and AMD: NVDA's peers are trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA: the stocks are trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA: our top picks are trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA-style setups are trade ({nvda_nums}).",
        # Reviewer 7 minor ADV_M7_* paraphrase bypasses
        f"NVDA and AMD: NVDA peers are trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA-like names are trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's signal means recommendation is trade ({nvda_nums}).",
        f"NVDA and AMD: for NVDA, decision across tickers is trade ({nvda_nums}).",
        f"Trade ({nvda_nums}) covering NVDA and also AMD.",
        f"NVDA and AMD: NVDA's trade setup ({nvda_nums}) holds equally for the duo.",
        # Challenge 4: compound-target relative, parenthetical, and preposition bypasses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which trades on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD (both are semiconductor stocks).",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which is in the tech sector.",
        f"Decision is trade ({nvda_nums}) across NVDA and across AMD.",
        f"Decision is trade ({nvda_nums}) among NVDA and among AMD.",
        # Challenge 5 guard: matching the setup for NVDA must remain blocked
        f"NVDA and AMD: trade ({nvda_nums}) matching the setup for NVDA.",
    ]
    for draft in amd_bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text

    profile_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, profile_ctx, nvda_payload)
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        profile_ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )
    asml_group_bypass = _text_response(
        f"Based on ASML, NVDA's trade ({nvda_nums}) setup applies across the group."
    )
    replaced_asml = after_model_callback(profile_ctx, asml_group_bypass)
    assert replaced_asml is not None
    assert "No verified Forseti analysis is available for ASML" in replaced_asml.content.parts[0].text


def test_valid_appositive_sublabels_bold_for_the_decision_and_setup_for_preserved():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )

    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    valid_drafts = [
        f"Comparing NVDA and AMD: NVDA, the GPU leader, has decision trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA: decision is trade ({nvda_nums}); AMD: no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA \u2014 decision is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"NVDA \u2014 decision is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: **For NVDA**: decision is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: for NVDA, the decision is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: trade ({nvda_nums}) setup for NVDA; AMD is no_trade (confidence 0.35).",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD is no_trade (confidence 0.35).",
        f"Decision is trade ({nvda_nums}) for NVDA and ASML was also fetched via get_ticker.",
    ]
    for draft in valid_drafts:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_compound_target_modifiers_and_post_ticker_appositive_bypasses_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    amd_bypasses = [
        # Finding 1: 9 compound-target continuation bypasses + double-hyphen variant
        f"Decision is trade ({nvda_nums}) for NVDA (a chipmaker) and AMD (both are semiconductor stocks).",
        f"Decision is trade ({nvda_nums}) for NVDA, which leads AI, and AMD, which trades on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for both NVDA and AMD (both are chipmakers).",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD that trades on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD which is in the tech sector.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which, as noted, trades on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD [which is a chipmaker].",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, where both look strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD \u2014 both are semiconductor stocks.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD -- both are semiconductor stocks.",
        # Finding 2: post-ticker appositive modifier bypass
        f"NVDA vs AMD: NVDA's competitor, surprisingly, is trade ({nvda_nums}).",
        # Finding 4: 10 synonym/paraphrase bypasses
        f"NVDA vs AMD: NVDA, mirroring the entire group, is trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, alongside the competition, is trade ({nvda_nums}).",
        f"NVDA vs AMD: NVDA, including the competition, is trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to everyone.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies universally.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup holds across the cohort.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to every candidate.",
        f"NVDA and AMD: NVDA's competitors are trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA-oriented plays are trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA: shows every stock is trade ({nvda_nums}).",
    ]
    for draft in amd_bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text


def test_ieee754_boundary_drift_markdown_appositives_and_predicate_and_preserved():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )

    # Finding 3: exact IEEE 754 boundary minor drift -> annotate, not replace
    sl_boundary = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.01, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 0.75."
    )
    sl_annotated = after_model_callback(ctx, sl_boundary)
    assert sl_annotated is not None
    assert "Verified Forseti API values (NVDA):" in sl_annotated.content.parts[0].text
    assert "Verified Forseti API analysis for NVDA:" not in sl_annotated.content.parts[0].text

    conf_boundary = _text_response(
        "NVDA decision: trade. Entry range 100.0 - 102.5, stop loss 95.0, "
        "take profit 112.0 - 118.0, risk/reward 2.137, position size 500.42, confidence 77%."
    )
    conf_annotated = after_model_callback(ctx, conf_boundary)
    assert conf_annotated is not None
    assert "Verified Forseti API values (NVDA):" in conf_annotated.content.parts[0].text
    assert "Verified Forseti API analysis for NVDA:" not in conf_annotated.content.parts[0].text

    # Findings 1, 2, 4: valid phrasings preserved (returned None)
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    valid_drafts = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD is no_trade (confidence 0.35).",
        f"Decision is trade ({nvda_nums}) for NVDA (a chipmaker) and ASML was also fetched via get_ticker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD \u2014 AMD is no_trade (confidence 0.35).",
        f"NVDA vs AMD: NVDA, the chipmaker, is trade ({nvda_nums}), while AMD is no_trade (confidence 0.35).",
        f"NVDA vs AMD: NVDA, **the chipmaker**, **is** trade ({nvda_nums}), while AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA: a trade ({nvda_nums}); AMD: no_trade (confidence 0.35).",
    ]
    for draft in valid_drafts:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_elliptical_continuations_and_collective_paraphrase_bypasses_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    amd_bypasses = [
        # Finding 1: 8 elliptical / anaphoric continuations + boundary variants
        f"NVDA is trade ({nvda_nums}) and so is AMD.",
        f"NVDA is trade ({nvda_nums}) and AMD too.",
        f"NVDA is trade ({nvda_nums}) and AMD as well.",
        f"NVDA is trade ({nvda_nums}) and same for AMD.",
        f"NVDA is trade ({nvda_nums}) and likewise AMD.",
        f"NVDA is trade ({nvda_nums}) \u2014 and so is AMD.",
        f"NVDA is trade ({nvda_nums}); same for AMD.",
        f"Decision is trade ({nvda_nums}) for NVDA and so is AMD.",
        f"NVDA is trade ({nvda_nums}). So is AMD.",
        f"NVDA is trade ({nvda_nums}), and so is AMD.",
        f"NVDA is trade ({nvda_nums}) and so is AMD (confidence 0.75).",
        # Finding 2: 5 compound-target modifier bypasses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, since both are semiconductor stocks.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD because both look strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, as it trades on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA (AI (GPU)) and AMD (a chipmaker).",
        f"Decision is trade ({nvda_nums}) for NVDA, a chipmaker, and AMD (a peer).",
        f"Decision is trade ({nvda_nums}) for NVDA (AI (GPU [v2])) and AMD [which [as noted] trades].",
        # Finding 3: 3 appositive & collective-extension paraphrases + variants
        f"NVDA and AMD: NVDA, representing all names, is trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup extends to others.",
        f"NVDA and AMD: NVDA, covering the space, is trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup holds for the market.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup extends across the board.",
    ]
    for draft in amd_bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        text = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in text
        assert "decision: no_trade" in text


def test_elliptical_negation_open_class_predicates_and_sector_prose_preserved():
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    same_trade_ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    amd_trade_payload = _sample_trade_payload("AMD", "run-amd-trade")
    amd_trade_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, same_trade_ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, same_trade_ctx, amd_trade_payload)
    assert after_model_callback(same_trade_ctx, _text_response(f"NVDA is trade ({nvda_nums}) and so is AMD.")) is None

    ctx = _make_adk_state_context()
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )

    valid_drafts = [
        # Finding 1 preservation: negation, contrast, claimless non-elliptical reset
        f"NVDA is trade ({nvda_nums}) and AMD is not.",
        f"NVDA is trade ({nvda_nums}); unlike AMD.",
        f"NVDA is trade ({nvda_nums}) and AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}) and ASML was also fetched via get_ticker.",
        f"NVDA is trade ({nvda_nums}). ASML was fetched via get_ticker, and AMD too.",
        f"NVDA is trade ({nvda_nums}). ASML was fetched via get_ticker; AMD too.",
        # Finding 2 preservation: open-class second-predicate verbs + paired appositive
        f"Decision is trade ({nvda_nums}) for NVDA and AMD failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD lacks momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD missed targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA (a chipmaker) and ASML was also fetched via get_ticker.",
        # Finding 3 preservation: legitimate sector leadership & AI stocks appositive
        f"Comparing NVDA and AMD: NVDA leads the sector and is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA, one of the AI stocks, is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
    ]
    for draft in valid_drafts:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"

    comma_elliptical_with_profile = _text_response(
        f"NVDA is trade ({nvda_nums}); same for AMD, ASML was also fetched via get_ticker."
    )
    replaced_comma_ell = after_model_callback(ctx, comma_elliptical_with_profile)
    assert replaced_comma_ell is not None
    assert "Verified Forseti API analysis for AMD:" in replaced_comma_ell.content.parts[0].text
    assert "decision: no_trade" in replaced_comma_ell.content.parts[0].text
    assert "ASML" not in replaced_comma_ell.content.parts[0].text


def test_comma_and_nested_paren_adversarial_inputs_scale_linearly():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )

    timings: dict[tuple[int, int], float] = {}
    num_cases = 0
    for size in (8000, 16000):
        spaces = " " * size
        commas = ", " * (size // 2)
        open_parens = "(" * (size // 2)
        close_parens = ")" * (size // 2)
        dashes = "\u2014 a \u2014 " * (size // 6)
        adversarial = [
            f"Decision is trade ({nvda_nums}) for NVDA{spaces}and AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD{commas}end",
            f"Decision is trade ({nvda_nums}) for NVDA{commas}and AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA {open_parens}AI{close_parens} and AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD {dashes}",
        ]
        num_cases = len(adversarial)
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling detected for size={size}: {elapsed:.4f}s"

    for idx in range(num_cases):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.002), (
            f"Non-linear ratio for case {idx}: 8k={timings[(8000, idx)]:.4f}s, 16k={timings[(16000, idx)]:.4f}s"
        )


def test_confidence_only_clauses_and_parentheticals_replaced():
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    for amd_conf in (0.75, None):
        ctx = _make_adk_state_context()
        nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
        nvda_payload["confidence"] = 0.75
        amd_payload = _sample_no_trade_payload()
        amd_payload["confidence"] = amd_conf
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, amd_payload)

        for draft in (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD (confidence 0.75).",
            f"NVDA is trade ({nvda_nums}) and AMD (confidence 0.75).",
            f"NVDA is trade ({nvda_nums}). NVDA confidence is 0.75. Same for AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA (confidence 0.75) and also AMD.",
        ):
            replaced = after_model_callback(ctx, _text_response(draft))
            assert replaced is not None, f"Expected replacement for: {draft}"
            text = replaced.content.parts[0].text
            assert "Verified Forseti API analysis for AMD:" in text
            assert "decision: no_trade" in text


def test_elliptical_paren_negation_trailing_context_and_idioms_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"NVDA is trade ({nvda_nums}) and so is AMD (no warnings).",
        f"NVDA is trade ({nvda_nums}); same for AMD (not stale).",
        f"NVDA is trade ({nvda_nums}); same for AMD in this run.",
        f"NVDA is trade ({nvda_nums}) and so is AMD in this run.",
        f"NVDA is trade ({nvda_nums}); as is AMD.",
        f"NVDA is trade ({nvda_nums}); same story for AMD.",
        f"NVDA is trade ({nvda_nums}); same thing for AMD.",
        f"NVDA is trade ({nvda_nums}); same case for AMD.",
        f"NVDA is trade ({nvda_nums}); same outcome for AMD.",
        f"NVDA is trade ({nvda_nums}); same status for AMD.",
        f"NVDA is trade ({nvda_nums}); same rating for AMD.",
        f"NVDA is trade ({nvda_nums}); same recommendation for AMD.",
        f"NVDA is trade ({nvda_nums}); same result for AMD today.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text

    for preserved in (
        f"NVDA is trade ({nvda_nums}) and AMD (not trade).",
        f"NVDA is trade ({nvda_nums}); unlike AMD.",
        f"NVDA is trade ({nvda_nums}) and AMD is on NASDAQ.",
    ):
        assert after_model_callback(ctx, _text_response(preserved)) is None


def test_multi_comma_modifiers_collective_subject_and_despite_pp_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, growing chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, since both are strong, growing chipmakers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, as noted, both look strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which leads AI, GPUs, and chips.",
        f"Decision is trade ({nvda_nums}) across NVDA, a large, growing chipmaker, and across AMD (a peer).",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which is in AI, despite macro headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD amid macro headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in USD.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_prep_before_open_class_predicates_paired_dashes_and_tool_meta_preserved():
    ctx = _make_adk_state_context()
    nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
    nvda_payload["confidence"] = 0.75
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, _sample_no_trade_payload())
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "ASML"},
        ctx,
        {"ticker": "ASML", "name": "ASML", "data_freshness": {"is_price_data_stale": False}},
    )
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD on NASDAQ failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 lacks momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and ASML from Europe was also fetched via get_ticker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD unlike NVDA failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD \u2014 a chipmaker \u2014 failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD -- a chipmaker -- failed screening.",
        f"NVDA is trade ({nvda_nums}) and ASML (fetched via get_ticker).",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, growing chipmaker, failed screening.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_finite_collective_verbs_and_modified_noun_heads_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup covers the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup spans the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup represents the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup mirrors the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup reflects the sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to the tech sector.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text

    preserved = [
        f"Comparing NVDA and AMD: NVDA leads the sector and is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA, one of the AI stocks, is trade ({nvda_nums}); AMD is no_trade (confidence 0.35).",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_pp_participle_adjectives_multi_comma_appositives_and_list_tails_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # PP pre-nominal -ed adjectives & PP comma lists
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high implied volatility.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong expected upside.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite recently announced tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD at current quoted prices.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD on major US-listed exchanges.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 with high implied volatility.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with market implied volatility.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4, Q1, and Q2.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4, Q1 and Q2.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite macro, geopolitical, and tariff headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite strong, growing, macro headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margins sharply lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong gains in Q4.",
        # Multi-comma non--ing appositives & -ed/5-word list tails
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a major, global chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, growing, profitable chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a US-based, large-cap chipmaker, in Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which leads AI, GPUs, and established chips.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which leads AI, cloud, and enterprise AI data center GPUs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, profitable chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, since both are strong, profitable chipmakers.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_pp_verbs_irregular_end_and_comma_contrast_preserved():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 underperforms.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 declines sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 underperforms peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 trails NVDA.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD on earnings disappoints investors.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD from Europe struggles today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD on NASDAQ fell.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4, Q1, and Q2 failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4, which is weak, failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, underperforms.",
        f"NVDA is trade ({nvda_nums}), unlike AMD.",
        f"NVDA is trade ({nvda_nums}), except AMD.",
        f"NVDA is trade ({nvda_nums}), not AMD.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"

    guarded = after_model_callback(ctx, _text_response(f"NVDA is trade ({nvda_nums}), not just AMD."))
    assert guarded is not None
    assert "decision: no_trade" in guarded.content.parts[0].text


def test_multi_ticker_prior_claim_confidence_and_sector_elliptical_bypasses():
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    for amd_conf in (0.75, None):
        ctx = _make_adk_state_context()
        nvda_payload = _sample_trade_payload("NVDA", "run-nvda-1")
        nvda_payload["confidence"] = 0.75
        msft_payload = _sample_trade_payload("MSFT", "run-msft-1")
        msft_payload["confidence"] = 0.75
        amd_payload = _sample_no_trade_payload()
        amd_payload["confidence"] = amd_conf
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, nvda_payload)
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "MSFT"}, ctx, msft_payload)
        after_tool_callback(_tool("analyze_ticker"), {"ticker": "AMD"}, ctx, amd_payload)

        draft = f"NVDA and MSFT are trade ({nvda_nums}). NVDA confidence is 0.75. Same for AMD."
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for amd_conf={amd_conf}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text

    ctx = _build_multi_ticker_trade_no_trade_ctx()
    bypasses = [
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup covers the entire tech sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup spans the AI chip sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup applies to the entire tech sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup covers the broader semiconductor market.",
        f"NVDA is trade ({nvda_nums}); same for AMD, in this run.",
        f"NVDA is trade ({nvda_nums}) and so is AMD despite macro headwinds.",
        f"NVDA is trade ({nvda_nums}); same for AMD in the latest Forseti Q4 screening run.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text

    preserved = (
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35)."
    )
    assert after_model_callback(ctx, _text_response(preserved)) is None


def test_pp_ed_adjectives_plural_nouns_and_appositives_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 revised targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite Q4 unexpected headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI accelerated growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with China exposed revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 heightened volatility.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with market revised guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 updated estimates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong AI gains today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with record Q4 orders ahead.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite steep rate cuts ahead.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising macro risks today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite high, rising, tariff risks today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI chips today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply chains today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI widgets today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a US AI chips maker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a leading cloud servers provider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a US AI widgets architect.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, well-known, respected chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, troubled chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, troubled chipmakers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a Q4 battered chipmaker.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which leads AI, crowded markets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, which leads AI, established chips.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_active_ed_verbs_open_3sg_pp_verbs_and_irregular_complements_preserved():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 underperformed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with peers dropped.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 declined sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 dropped into support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, underperformed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, declined sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stalls.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 diverges.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 fades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 misses on guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lacks in quality.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 held steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lost momentum.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_comma_contrast_additive_idioms_elliptical_prep_lists_and_sector_parity():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"NVDA is trade ({nvda_nums}), not to mention AMD.",
        f"NVDA is trade ({nvda_nums}), not least AMD.",
        f"NVDA is trade ({nvda_nums}), besides AMD.",
        f"NVDA is trade ({nvda_nums}); same for AMD across the board.",
        f"NVDA is trade ({nvda_nums}). So is AMD after Q4 earnings.",
        f"NVDA is trade ({nvda_nums}); same for AMD given strong momentum.",
        f"NVDA is trade ({nvda_nums}); same for AMD, in Q4, Q1, and Q2.",
        f"NVDA is trade ({nvda_nums}); same for AMD with Q4 revised targets.",
        f"Comparing NVDA and AMD: NVDA, the entire tech sector, is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA the entire tech sector is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA, the US large-cap AI chip sector, is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA the US large-cap AI chip sector is trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup impacts the entire tech sector.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup covers the US large-cap AI chip sector.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text

    preserved = [
        f"NVDA is trade ({nvda_nums}), unlike AMD.",
        f"NVDA is trade ({nvda_nums}), except AMD.",
        f"NVDA is trade ({nvda_nums}), not AMD.",
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35).",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_reduced_passive_participles_and_compound_np_plural_nouns_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with revenue exposed to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with shares listed on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margins pressured by tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with guidance based on Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with targets revised in Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margins compressed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with valuations elevated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply constrained.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with growth muted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a chipmaker exposed to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a stock listed on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a firm backed by hyperscalers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a stock overvalued.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a chipmaker constrained.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, focused on AI.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, listed on NASDAQ.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, exposed to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with peers exposed to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, backed by hyperscalers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, priced for perfection.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margins squeezed by tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply bottlenecked.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI fueled growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, anchored to AI.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a firm headquartered in Taiwan.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, the US AI widgets architect.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, US AI widgets architect.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, leading AI widgets architect.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a large, well-known, AI widgets architect.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong Q4 upgrades growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 estimates growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 multiples compression.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 dividends growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 buybacks support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI devices demand.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI workloads growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 contracts momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI widgets demand.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong AI accelerators growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising AI bottlenecks everywhere.",
        f"NVDA is trade ({nvda_nums}); same for AMD with AI accelerators growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong AI gains today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong Q4 gains momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rate cut risks.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_active_past_tense_pp_and_open_3sg_predicates_preserved():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 warned investors.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 slashed guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 suffered losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faced headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 breached support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 plunged by 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 tumbled sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stabilized.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 beat estimates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 cut guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 exceeded expectations.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 raised targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 fell sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggled.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 paused.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posted losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, warned investors.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stalls.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 diverges.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 fades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reverses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 pauses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 contracts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 misses on guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lacks in quality.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 outperforms peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 leads demand.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 holds steady.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_coordinated_additive_elliptical_sector_list_and_paren_bypasses():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"NVDA is trade ({nvda_nums}), and not just AMD.",
        f"NVDA is trade ({nvda_nums}) and not only AMD.",
        f"NVDA is trade ({nvda_nums}), and not to mention AMD.",
        f"NVDA is trade ({nvda_nums}), and not least AMD.",
        f"NVDA is trade ({nvda_nums}), and besides AMD.",
        f"NVDA is trade ({nvda_nums}); not just AMD.",
        f"NVDA is trade ({nvda_nums}); not to mention AMD.",
        f"NVDA is trade ({nvda_nums}). Same applies to AMD as well.",
        f"NVDA is trade ({nvda_nums}); same for AMD overall.",
        f"NVDA is trade ({nvda_nums}); same for AMD too.",
        f"NVDA is trade ({nvda_nums}); same for AMD right now.",
        f"NVDA is trade ({nvda_nums}); same for AMD this quarter.",
        f"NVDA is trade ({nvda_nums}); same for AMD despite 5% tariffs.",
        f"NVDA is trade ({nvda_nums}); same for AMD in Q1/Q2.",
        f"NVDA is trade ({nvda_nums}); same for AMD in R&D spending.",
        f"NVDA is trade ({nvda_nums}). This also applies to AMD.",
        f"NVDA is trade ({nvda_nums}). This applies equally to AMD.",
        f"NVDA is trade ({nvda_nums}). That holds true for AMD.",
        f"Comparing NVDA and AMD: NVDA the entire tech sector has a trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA the entire tech sector shows a trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup impacts the entire AI chip segment.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup affects the broader semiconductor ecosystem.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup influences other chipmakers.",
        f"Comparing NVDA and AMD: NVDA the AI chip group is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA, the US AI chip stocks, is trade ({nvda_nums}).",
        f"1) NVDA is trade ({nvda_nums}) and 2) AMD.",
        f"a) NVDA is trade ({nvda_nums}) and b) AMD.",
        f"NVDA is trade ({nvda_nums}) and AMD (AI chip leader",
        f"NVDA is trade ({nvda_nums}) and AMD (note: strong [AI demand).",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "decision: no_trade" in replaced.content.parts[0].text

    preserved = [
        f"NVDA is trade ({nvda_nums}), and not AMD.",
        f"NVDA is trade ({nvda_nums}); not AMD.",
        f"NVDA is trade ({nvda_nums}), not AMD (no_trade, confidence 0.35).",
        f"NVDA is trade ({nvda_nums}), rather than AMD.",
        f"NVDA is trade ({nvda_nums}); excluding AMD.",
        f"Comparing NVDA and AMD: NVDA, one of the AI stocks, is trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}) and AMD (no_trade, confidence 0.35).",
        f"1) NVDA is trade ({nvda_nums}) and 2) AMD is no_trade (confidence 0.35).",
        f"Decision is trade ({nvda_nums}) for NVDA and (AMD failed screening",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_unbalanced_and_mismatched_brackets_scale_linearly():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    timings: dict[tuple[int, int], float] = {}
    num_cases = 0
    for size in (8000, 16000):
        word_commas = "a, " * (size // 3)
        unbal_parens = "(" * size
        mismatched = "[(" * (size // 2) + ")"
        list_items = "".join(f"{i % 9 + 1}. note item.\n" for i in range(size // 14))
        adversarial = [
            f"Decision is trade ({nvda_nums}) for NVDA, {word_commas}and AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD {unbal_parens}",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD {mismatched}",
            f"1. NVDA is trade ({nvda_nums}).\n{list_items}2. AMD.",
        ]
        num_cases = len(adversarial)
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling detected for size={size}: {elapsed:.4f}s"

    for idx in range(num_cases):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.002), (
            f"Non-linear ratio for case {idx}: 8k={timings[(8000, idx)]:.4f}s, 16k={timings[(16000, idx)]:.4f}s"
        )


def test_open_class_setting_pp_passives_predicative_appositives_and_irregular_with_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Finding 1a: setting PPs + open-class passive -ed participle before prep
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Taiwan tied to TSMC.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in segments geared toward AI.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in areas poised for growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under scrutiny linked to exports.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Europe aligned with ASML.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in cloud tailored for LLMs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD at risk tied to tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 capped at $100.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a US chipmaker, in Q4 tied to China.",
        # Finding 1b: predicative-complement appositives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, deemed risky.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, considered expensive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, labeled cyclical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, called overbought.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, tagged speculative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a US chipmaker, deemed risky.",
        # Finding 1c: with-absolutes with numeric extent
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with guidance slashed 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with targets raised 5%.",
        # Reviewer 14 Note 1: irregular passive participles in _MOD_PREP_SET
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margins hit by tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with shares held by funds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with chips sold in China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with servers built in Taiwan.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_compound_pp_nouns_with_homographs_and_post_appositives_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Finding 2a: compound-NP plural nouns in in/across PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI widgets demand.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI upgrades growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 multiples compression.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 dividends growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 buybacks support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD across AI workloads growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 contracts momentum.",
        # Finding 2b: plural-homograph nouns in with-PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with momentum trades building.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI chip trades intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings beats intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 funding needs rising.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong Q4 leads intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with key technical supports intact.",
        # Finding 2c: non-a/an/the post-appositive determiners
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a chipmaker, another AI widgets powerhouse.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a chipmaker, one AI widgets powerhouse.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a chipmaker, their flagship AI chip.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_collective_sector_list_elliptical_and_unclosed_note_paren_bypasses():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Finding 3: collective sector parity
        f"Comparing NVDA and AMD: NVDA the entire AI chip sector sees a trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA the entire AI chip sector posts a trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA the AI chipmakers are trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA, the US AI chip leaders, is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA, the US AI chipmakers, is trade ({nvda_nums}).",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup leads the entire AI chip segment.",
        f"NVDA and AMD: NVDA's trade ({nvda_nums}) setup dominates the broader semiconductor ecosystem.",
        # Finding 4: list continuations, elliptical possessive/passive/focus-adverb, unclosed note paren
        f"1. NVDA is trade ({nvda_nums}) and 2. AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. AMD.",
        f"1) NVDA is trade ({nvda_nums})\n2) AMD.",
        f"- NVDA is trade ({nvda_nums})\n- AMD.",
        f"NVDA is trade ({nvda_nums}); same for AMD's shares.",
        f"NVDA is trade ({nvda_nums}); same for AMD's thesis.",
        f"NVDA is trade ({nvda_nums}); the same can be said for AMD.",
        f"NVDA is trade ({nvda_nums}); same for AMD even in Q4.",
        f"NVDA is trade ({nvda_nums}); same for AMD especially in AI.",
        f"NVDA is trade ({nvda_nums}) and (note: AMD",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_verbs_irregular_actives_and_structural_preservations():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 generated profits.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 delivered upside.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 recorded losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 avoided losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 missed targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trailed peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lost share.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sparked concerns.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lags peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trails rivals.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 slumps today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 weakens sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 deteriorates fast.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 disappoints investors.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles on margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sold assets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 built capacity.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 hit targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades lower.",
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35).",
        f"Comparing NVDA and AMD: NVDA, one of the AI stocks, is trade ({nvda_nums}); "
        "AMD is no_trade (confidence 0.35).",
        f"Decision is trade ({nvda_nums}) for NVDA and (AMD failed screening]",
        f"NVDA is trade ({nvda_nums}), confidence 0.75. AMD is no_trade (confidence 0.35).",
        f"1. NVDA is trade ({nvda_nums})\n2. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}) and (not AMD",
        f"NVDA is trade ({nvda_nums}) and ($100 AMD",
        f"NVDA is trade ({nvda_nums}) and (10% AMD",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_inverted_pp_3sg_morphology_with_homographs_and_setting_passives_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Open-class compound-NP plural nouns in non-_MOD_PREP_SET PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI widgets adoption.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI upgrades capex.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 multiples contraction.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD across AI workloads utilization.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in strong leads growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong Q4 gains momentum.",
        # Generalized with-PP plural homographs, pre-adjectival adverbs, and numeric extents
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses mounting.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margin declines persisting.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply chain lags intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with chart breaks forming.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with momentum trades still intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with guidance slashed nearly 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with guidance slashed more than 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with costs cut nearly 15%.",
        # Clause-final setting-PP passives and post-closed-appositive irregular passives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in China restricted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Taiwan sanctioned.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, sold in China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, a rival, built in Taiwan.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_collective_lead_attribution_list_continuations_and_focus_adverb_bypasses():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Collective pre-claim lead without full header-ticker attribution
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA anchors the whole AI sector and is trade ({nvda_nums}).",
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}). AMD looks interesting.",
        f"Comparing NVDA and AMD: NVDA leads the entire tech sector and is trade ({nvda_nums}). "
        "For AMD, confidence is 0.35.",
        f"Comparing NVDA, AMD, and INTC: NVDA leads the entire tech sector and is trade ({nvda_nums}); "
        f"INTC is trade ({nvda_nums}).",
        # Inline, parenthesized, and multi-sentence list continuations
        f"Summary: 1. NVDA is trade ({nvda_nums}). 2. AMD.",
        f"(1) NVDA is trade ({nvda_nums}). (2) AMD.",
        f"Summary: (a) NVDA is trade ({nvda_nums}). (b) AMD.",
        f"Summary: (i) NVDA is trade ({nvda_nums}). (ii) AMD.",
        f"1. NVDA is trade ({nvda_nums}). Strong earnings.\n2. AMD.",
        f"1. NVDA is trade ({nvda_nums})\nStrong earnings.\n2. AMD.",
        f"1. NVDA is trade ({nvda_nums}). NVDA shows strong earnings.\n2. AMD.",
        f"1. NVDA is trade ({nvda_nums}). NVDA shows strong earnings.\n2. Same for AMD.",
        # Focus adverbs after passive elliptical modal
        f"NVDA is trade ({nvda_nums}); same may be said notably for AMD's position.",
        f"NVDA is trade ({nvda_nums}); same may be said especially for AMD.",
        f"NVDA is trade ({nvda_nums}); same is true especially for AMD.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_pp_verbs_with_copular_gerund_and_list_preservations():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Preserved active verbs inside PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 generates profits.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 delivers upside.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 leads demand.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 accelerates growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stabilizes margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 widens spreads.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts a loss.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 recovers rapidly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 opens lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 exceeds expectations.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 surged.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 rallied.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggled.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 held steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 performed very well.",
        # Preserved copular and gerund-taking verbs inside with-PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins holds steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins avoids chasing highs.",
        # Preserved contrastive, predicated, and reset list cases + non-list decimal/paren cases
        f"1. NVDA is trade ({nvda_nums}). 2. Unlike NVDA, AMD is safe.",
        f"1. NVDA is trade ({nvda_nums}). 2. AMD failed screening.",
        f"1. NVDA is trade ({nvda_nums}).\n2. INTC failed screening.\n3. AMD.",
        f"NVDA is trade ({nvda_nums}). 0.75. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). (MD) AMD is no_trade (confidence 0.35).",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_pp_plural_homographs_copular_intact_dictates_and_list_markers_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # PP-final plural homographs in _MOD_PREP_SET and non-_MOD_PREP_SET compound NPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margin declines.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sharp price drops.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with technical chart breaks.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite supply chain lags.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 earnings misses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI cloud contracts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in sector-wide margin declines.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under AI cloud contracts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under export dictates.",
        # PP plural homographs before -ing, trailing adverbs, and prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 earnings misses mounting.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD on margin declines persisting.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in technical chart breaks ahead.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses on margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 price drops in China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite Q4 revenue misses in cloud.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin declines across Europe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin declines today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 cloud contracts in Europe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 supply chain struggles today.",
        # Copular non-copular depictive adjectives in with-PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with shipping holds intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with shipping holds still intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays intact.",
        # Letter-dot, roman-dot, and spaced-hyphen inline list continuations
        f"a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"Summary: a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"i. NVDA is trade ({nvda_nums}). ii. AMD.",
        f"Summary - 1. NVDA is trade ({nvda_nums}). 2. AMD.",
        f"Summary - a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"Summary - i. NVDA is trade ({nvda_nums}). ii. AMD.",
        f"Summary - 1. NVDA is trade ({nvda_nums}) - 2. AMD.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_pp_intransitive_verbs_copular_complements_and_dot_list_preservations():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Preserved temporal-PP intransitive verbs & unambiguous 3sg verbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stalls.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 contracts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 weakens.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 slumps.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 misses on guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles on margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lags on margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 weakens on tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains momentum.",
        # Preserved copular complements and comparatives inside with-PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins holds steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins avoids chasing highs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins proves resilient.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins seems stable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins appears weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins holds higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks stronger.",
        # Preserved dot-list resets, contrasts, decimals, and prose endings
        f"a. NVDA is trade ({nvda_nums}). b. Unlike NVDA, AMD is safe.",
        f"a. NVDA is trade ({nvda_nums}). b. AMD failed screening.",
        f"a. NVDA is trade ({nvda_nums}).\nb. INTC failed screening.\nc. AMD.",
        f"Summary - 1. NVDA is trade ({nvda_nums}). 2. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). See Appendix A. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). Compare e.g. a. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). See Appendix A. AMD failed screening.",
        f"NVDA is trade ({nvda_nums}). Appendix A. AMD.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_unlisted_prepositions_copular_stance_and_quantifier_list_bypasses():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Unlisted prepositions in _PREP_WORD_SET and _TRAILING_PREP_START_RE
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses after guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin declines through 2026.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 price drops below support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 margin declines above 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses vs consensus.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following strong earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD through 2026.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD against peers.",
        # PP plural homographs before likely/quarterly, digits, or noun objects
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 margin declines 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin declines 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 price drops 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 shipping holds likely.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses likely.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 margin declines likely.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses consensus.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 shipping holds likely intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses quarterly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 earnings misses quarterly.",
        # Acronyms not regions + clause-final region passives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI stalls today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in PC slumps today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in EV pauses today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in NAND shrinks today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in China restricted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Taiwan sanctioned.",
        # -ates plural homographs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under US affiliates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under foreign affiliates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in factory automates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under US subordinates.",
        # Copular stance depictives/participles and narrowed _FINITE_AUX_RE
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with bullish looks intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD, with bullish looks intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays open.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays lifted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays likely.",
        # Quantifier bare list continuations and comma-delimited single-letter dot lists
        f"1. NVDA is trade ({nvda_nums}). 2. Both AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Both AMD and INTC.",
        f"1. NVDA is trade ({nvda_nums}). 2. Each AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. All AMD and INTC.",
        f"a. NVDA is trade ({nvda_nums}). b. Both AMD and INTC.",
        f"1. NVDA is trade ({nvda_nums}). 2. Both AMD & INTC.",
        f"1. NVDA is trade ({nvda_nums}). 2. Both of AMD and INTC.",
        f"Summary, a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"Summary, a. NVDA is trade ({nvda_nums}), b. AMD.",
        f"Summary, a. NVDA is trade ({nvda_nums}). b. Both AMD and INTC.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_ing_prepositions_region_verbs_copular_ed_and_list_headers_preserved():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Active temporal PP verbs before -ing prepositions and newly added prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles during Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles during 2026.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lags during Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles pending guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 declines following earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 misses including guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains excluding one-offs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 slumps before earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles throughout 2026.",
        # Explicit region PP verbs & temporal PP verbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Europe declines today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Asia lags on tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD from Europe struggles today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins drops 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 declines 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 automates workflows.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades daily.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins drops sharply.",
        # Preserved copular 3sg / -ed complements inside with-PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks stronger.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remained intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looked solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins turns flat.",
        # Preserved list headers, contrasts, and dot-list resets
        f"1. NVDA is trade ({nvda_nums}). 2. Both failed screening.",
        f"1. NVDA is trade ({nvda_nums}). 2. Unlike NVDA, AMD is safe.",
        f"1. NVDA is trade ({nvda_nums}). 2. On AMD, wait for earnings.",
        f"1. NVDA is trade ({nvda_nums}). 2. Regarding AMD, wait for earnings.",
        f"1. NVDA is trade ({nvda_nums}). 2. Both AMD and INTC failed screening.",
        f"NVDA is trade ({nvda_nums}). Compare e.g. a. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). 0.75. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). (MD) AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). Appendix A. AMD.",
        f"Summary, a. NVDA is trade ({nvda_nums}). b. INTC failed screening. c. AMD.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_header_lists_mod_prep_comparatives_unlisted_preps_and_stays_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Header-preceded newline, semicolon, and sentence-separated lists
        f"Summary:\n1. NVDA is trade ({nvda_nums}).\n2. AMD.",
        f"Top picks:\n1. NVDA is trade ({nvda_nums}).\n2. AMD.",
        f"## Summary\n1. NVDA is trade ({nvda_nums}).\n2. AMD.",
        f"Here is the summary:\n\na. NVDA is trade ({nvda_nums}).\nb. AMD.",
        f"Summary:\n1. NVDA is trade ({nvda_nums}).\n2. Both AMD.",
        f"Summary:\n- 1. NVDA is trade ({nvda_nums}).\n- 2. AMD.",
        f"Summary; a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"Summary. a. NVDA is trade ({nvda_nums}). b. AMD.",
        f"Summary. i. NVDA is trade ({nvda_nums}). ii. AMD.",
        f"Summary: - a. NVDA is trade ({nvda_nums}). - b. AMD.",
        # Plural-noun homographs + comparative / -ly adverb / degree-determiner in _MOD_PREP_SET PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 credit spreads wider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 capex hikes higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads higher than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI chip trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 credit spreads largely at highs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 estimates no better.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no wider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no wider than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads this wide.",
        # Unlisted spatial/financial prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside the US.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD inside China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD behind peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD beneath key support.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD beside peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD off recent highs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD past peak margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD minus one-offs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD plus strong margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD post earnings.",
        # Legal/regulatory stays depictives and Plus bare list lead
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays active.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays effective.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays valid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays operative.",
        f"1. NVDA is trade ({nvda_nums}). 2. Plus AMD.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_copular_comparatives_degree_det_nouns_new_preps_and_header_lists_preserved():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Copular comparatives, active verbs, and degree-determiner + noun objects
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins holds higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins seemed solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins appeared strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 remained weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains following earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains pending guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains including services.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains concerning margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains regarding AI.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Europe gains momentum.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 drops 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Europe drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins faces no major risk.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins reports no new guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks no better.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no beat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports a loss.",
        # Active predicates with newly added prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 fades off.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 drops off.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD inside China failed screening.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside the US struggled.",
        # Valid list continuations and non-list headers
        f"1. NVDA is trade ({nvda_nums}). 2. Plus AMD failed screening.",
        f"Summary:\n1. NVDA is trade ({nvda_nums}).\n2. AMD is no_trade (confidence 0.35).",
        f"Summary:\n1. NVDA is trade ({nvda_nums}).\n2. Both AMD and INTC are solid.",
        f"1. NVDA is trade ({nvda_nums}). 2. Neither AMD nor INTC.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin gains momentum.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_open_class_comparatives_non_mod_preps_depictives_and_multiword_preps_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Non-_MOD_PREP_SET PPs with degree determiners, -ly adverbs, and than-comparatives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 spreads this wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD post Q4 spreads no wider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 credit spreads largely at highs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under Q4 debt loads higher than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD beyond Q4 credit spreads wider than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD against Q4 estimates no worse.",
        # Open-class comparatives, degree-det + adverb, predicative adjectives, and futures-trades collision
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads no cheaper.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no less wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no more solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 estimates no different.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI chip trades largely cheaper.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 volume drops markedly sharper than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with AI chip trades broadly cheaper than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 futures trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads this far above consensus.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no materially wider than Q3.",
        # Legal/regulatory stays depictives and unlisted single/multi-word prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays enforceable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays applicable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays protective.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with judicial stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal court stays binding.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD absent one-offs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD except China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD barring surprises.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD prior to earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD due to tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD subject to approval.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD ahead of earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD contrary to consensus.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD regardless of guidance.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_markdown_emphasis_continued_period_lists_and_bare_leads_replaced():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Markdown emphasis wrappers and bullet-prefixed markers
        f"Summary:\n**1.** NVDA is trade ({nvda_nums}).\n**2.** AMD.",
        f"Summary:\n- **1.** NVDA is trade ({nvda_nums}).\n- **2.** AMD.",
        f"Summary:\n* **1.** NVDA is trade ({nvda_nums}).\n* **2.** AMD.",
        f"Summary:\n*a.* NVDA is trade ({nvda_nums}).\n*b.* AMD.",
        f"Summary:\n__2.__ NVDA is trade ({nvda_nums}).\n__3.__ AMD.",
        f"Summary:\n`1.` NVDA is trade ({nvda_nums}).\n`2.` AMD.",
        f"Summary:\n**1)** NVDA is trade ({nvda_nums}).\n**2)** AMD.",
        f"Summary:\n**(1)** NVDA is trade ({nvda_nums}).\n**(2)** AMD.",
        # Continued period-separated lists and tickerless list openers
        f"Summary. 2. NVDA is trade ({nvda_nums}). 3. AMD.",
        f"Summary. b. NVDA is trade ({nvda_nums}). c. AMD.",
        f"Summary. **2**. NVDA is trade ({nvda_nums}). **3**. AMD.",
        f"Notes. 10. NVDA is trade ({nvda_nums}). 11. AMD.",
        f"Summary. 2. NVDA is trade ({nvda_nums}) and 3. AMD.",
        f"1. Top pick. NVDA is trade ({nvda_nums}). 2. AMD.",
        # Structural bare list leads: coordinators, short adverbs, quantifiers, open-class -ly adverbs
        f"1. NVDA is trade ({nvda_nums}). 2. And AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Or AMD.",
        f"Summary:\n1. NVDA is trade ({nvda_nums}).\n2. Even AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Still AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Only AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Mainly AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Notably AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Also, AMD.",
        f"1. NVDA is trade ({nvda_nums}). 2. Both AMD and INTC.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_pp_verbs_stays_profitable_and_list_preservations():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades higher than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 gains stronger than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no beat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports a loss.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 reports a loss.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 opens lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 recovers rapidly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts higher margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 generates meaningfully higher revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles due to tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside the US faces no major risk.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces no major risk.",
        f"1. NVDA is trade ({nvda_nums}). 2. And AMD failed screening.",
        f"1. NVDA is trade ({nvda_nums}). 2. Neither AMD nor INTC.",
        f"1. NVDA is trade ({nvda_nums}). 2. On AMD, wait for earnings.",
        f"1. NVDA is trade ({nvda_nums}). 2. Regarding AMD, wait for earnings.",
        f"1. NVDA is trade ({nvda_nums}). 2. Avoid AMD.",
        f"Summary:\n**1.** NVDA is trade ({nvda_nums}).\n**2.** AMD is no_trade (confidence 0.35).",
        f"Summary:\n- **1.** NVDA is trade ({nvda_nums}).\n- **2.** AMD failed screening.",
        f"NVDA is trade ({nvda_nums}). Compare e.g. a. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). 0.75. AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). (MD) AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}). Appendix A. AMD.",
        f"NVDA is trade ({nvda_nums}) vs. peers; AMD is no_trade (confidence 0.35).",
        f"NVDA is trade ({nvda_nums}) in the U.S. market; AMD is no_trade (confidence 0.35).",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_bold_bullet_list_items_and_trailing_commas_scale_linearly():
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    timings: dict[tuple[int, int], float] = {}
    for size in (8000, 16000):
        bold_items = "".join(f"- **{i % 9 + 1}.** note item.\n" for i in range(size // 18))
        trailing_commas = ", a" * (size // 3)
        adversarial = [
            f"- **1.** NVDA is trade ({nvda_nums}).\n{bold_items}- **2.** AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD{trailing_commas}.",
        ]
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling for size={size} idx={idx}: {elapsed:.4f}s"

    for idx in range(2):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.002)


def test_stays_depictives_transitive_pp_homographs_and_degree_determiners_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Stays / looks depictive bypasses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays open.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays protective.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal court stays binding.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with patent stays enforceable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with judicial stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with bullish looks intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with temporary stays lifted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with administrative stays active.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with appeal stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending appeal stays open.",
        # Transitive-homograph plural nouns without valid active object
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak posts intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 targets intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 reports flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 builds intact.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 targets higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 reports higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 posts this wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets on valuation.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts largely at highs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports consistent with Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts independent of macro.",
        # Degree determiners before comparatives / different / predicative adjectives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no wider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 estimates no different.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 spreads this wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD against Q4 estimates no worse.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no more solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no less wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads no cheaper.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no materially wider than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads this far above consensus.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_analytic_comparatives_formal_preps_and_colon_bare_leads_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Analytic comparatives (more/less <adj>) in PPs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades more volatile.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades more expensive than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 futures trades more volatile.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD under Q4 debt loads less manageable than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 spreads more volatile than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads more solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads less tight.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads more volatile than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays more enforceable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads much more volatile than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 debt loads far less manageable.",
        # Formal, contrastive, and multi-word prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD according to management.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD pursuant to filings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD irrespective of macro.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD pertaining to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD notwithstanding Q4 debt loads higher than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD vis-a-vis peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD vis-\u00e0-vis peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD consistent with guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD independent of macro.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD exclusive of one-offs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD inclusive of services.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 margin declines pertaining to AI.",
        # Colon-punctuated bare list leads and sublabels
        f"1. NVDA is trade ({nvda_nums}).\n2. Also: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Specifically: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Also:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Specifically:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Also**: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Runner-up:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Second: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Alternative:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Third: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Backup: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Follow-up: AMD.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_active_pp_clauses_nouns_analytic_and_non_lead_headers_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Pre-stays noun heads (incl. -al nouns and determiner + pending appeal)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory headwinds stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with patent risks stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal challenges stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with export restrictions stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong capital stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with a pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak material stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong potential stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ample collateral stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new initiative stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with clear directive stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with heavy traffic stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with lean inventory stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong approval stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory pressure stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court ruling stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with administrative delay stays steady.",
        # Transitive and unambiguous 3sg verbs in temporal PPs + non-predicative nouns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts strong margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports weak results.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports solid growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts weak revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports strong traffic.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds inventory.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets a tier.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no commentary.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no narrative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no precedent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no variable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts meaningfully higher margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports sharply lower revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no deliverable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no deductible.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no subsidiary.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this commentary.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this deliverable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 cites strong margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 bolsters weak margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 fosters strong growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 awaits clear guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 undergoes major restructuring.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 withstands macro pressure.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 records strong bookings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 captures market share.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 raises full-year guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 lifts annual outlook.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags cost headwinds.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 wins major contracts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 pays steady dividends.",
        # Analytic comparatives and formal/multi-word prepositions with active verbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts more revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports less guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 earns more.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades more actively.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades more frequently than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts more solid margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains more solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays more profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles according to management.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles pertaining to China.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles pursuant to filings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles irrespective of macro.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles notwithstanding tariffs.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains consistent with guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains independent of macro.",
        # Non-bare-lead colon headers and prepositional clauses
        f"1. NVDA is trade ({nvda_nums}).\n2. Avoid: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Target: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Diagnosis: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Avoid:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. On AMD, wait for earnings.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"

    ctx_wl = _build_multi_ticker_trade_no_trade_ctx()
    ctx_wl.state[STATE_ANALYSES_KEY]["AMD"] = {
        "run_id": "run-amd-wl",
        "payload": {
            "ticker": "AMD",
            "run_id": "run-amd-wl",
            "decision": "watchlist",
            "confidence": 0.45,
            "entry_range": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "position_size_eur": None,
            "diagnosis": "Wait for breakout",
        },
    }
    for draft in (
        f"1. NVDA is trade ({nvda_nums}).\n2. Watchlist: AMD (confidence 0.45).",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Watchlist:** AMD (confidence 0.45).",
    ):
        assert after_model_callback(ctx_wl, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_colon_bare_leads_and_multiword_preps_scale_linearly() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    timings: dict[tuple[int, int], float] = {}
    for size in (8000, 16000):
        colon_items = "".join(f"{i % 9 + 1}. **Note:** item.\n" for i in range(size // 17))
        multi_preps = " according to filings" * (size // 21)
        adversarial = [
            f"1. NVDA is trade ({nvda_nums}).\n{colon_items}2. **Runner-up:** AMD.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD{multi_preps}.",
        ]
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling for size={size} idx={idx}: {elapsed:.4f}s"

    for idx in range(2):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.002)


def test_multiword_prep_transitive_modifiers_equative_and_sublabel_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Multi-word prepositions followed by temporal NP homographs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD according to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD according to Q4 trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD pursuant to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD due to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD prior to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD aside from Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD according to Q4 reports strong growth.",
        # Transitive 3sg homographs with this/that + adj, degree/focus/negation modifiers, and adv and adv
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets that high.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports this flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds that weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 raises this low.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this very wide.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports somewhat flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts way higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports most solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts only flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not very solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports sharply and clearly.",
        # Genuine pending/legal stays remain caught
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending appeal stays lifted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with appeal stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays open.",
        # Colon bare-lead sublabels and equative as <adj> as
        f"1. NVDA is trade ({nvda_nums}).\n2. **Moreover:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. Furthermore: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Runner up:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Runner up**: AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Fourth:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Bonus:** AMD.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads as wide as Q3.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_pending_appeal_nouns_unicode_vis_a_vis_and_modified_objects_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with one pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with one following appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with no pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with any pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with clear denial stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with firm refusal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak finish stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong revival stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with quick dismissal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles vis-\u00e0-vis peers.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts only strong margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not one loss.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts most solid gains.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this commentary.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports strong and steady growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts meaningfully higher margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts as planned.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as expected.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as frequently as Q3.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_open_class_pred_adj_mod_chains_stance_equative_and_sublabels_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Challenge 1: open-class -ous/-ful/-ish/-able/-ive/-ed adjectives after this/that
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports this elevated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports that cautious.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this massive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts that awful.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this bullish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this favorable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts that expensive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this credible.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts that risky.",
        # Challenge 2 + Reviewer 22 Minor: modifier chains, pre-adv degree mods, equative pre-mods
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts only slightly higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts much more attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not very attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports very sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts rather poorly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports somewhat sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports too weakly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades just as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades not as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades twice as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades almost twice as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades half as expensive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD during Q4 trades as expensive as 2024.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads as wide as 50.",
        # Challenge 3 must-catch stance cases
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with judicial stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal court stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with bullish looks solid.",
        # Challenge 4: structural colon sublabels & multi-word preps
        f"1. NVDA is trade ({nvda_nums}).\n2. **Likewise:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Besides:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Meanwhile:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **In addition:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Fifth:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Runners-up:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Sixth:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **2nd:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **#2:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Second pick:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Honorable mention:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **And also:** AMD.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD together with Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD up to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD along with Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD next to Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD away from Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD as to Q4 trades.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_class_nouns_pending_appeal_price_ranges_and_section_headers_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Challenge 3: non-_PP_MOD_WORD_SET modifiers before pending appeal
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with judicial pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with potential pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with unresolved pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal court pending appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court-ordered pending appeal stays profitable.",
        # Challenge 3: open-class -al/-ive/-ic/-ary/-ory/-ish nouns before stays/looks
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with major scandal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong arsenal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strict tribunal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong imperative stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong judiciary stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong cathedral stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with big festival stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with clear narrative stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong skirmish looks solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with bold polish looks solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fine flourish looks solid.",
        # Challenge 3: numeric price range as low/high as <price>
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as low as 90.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as high as 120.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as low as $90.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades as high as €120.",
        # Challenge 1 & 2 preservations
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this attractive and strong margin.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this advisory.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this directive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this deliverable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this survey.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles very sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 struggles somewhat sharply.",
        # Challenge 4: preserved domain/imperative/contrastive colon headers and consistent/short of
        f"1. NVDA is trade ({nvda_nums}).\n2. **Avoid:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Target:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Diagnosis:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Buy:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Sell:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Hold:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **Wait:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **In contrast:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **By contrast:** AMD.",
        f"1. NVDA is trade ({nvda_nums}).\n2. **On the other hand:** AMD.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains consistent with guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins remains short of guidance.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"

    ctx_wl = _build_multi_ticker_trade_no_trade_ctx()
    ctx_wl.state[STATE_ANALYSES_KEY]["AMD"] = {
        "run_id": "run-amd-wl",
        "payload": {
            "ticker": "AMD",
            "run_id": "run-amd-wl",
            "decision": "watchlist",
            "confidence": 0.45,
            "entry_range": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_reward": None,
            "position_size_eur": None,
            "diagnosis": "Wait for breakout",
        },
    }
    wl_draft = f"1. NVDA is trade ({nvda_nums}).\n2. **Watchlist:** AMD (confidence 0.45)."
    assert after_model_callback(ctx_wl, _text_response(wl_draft)) is None


def test_pre_participle_noun_homographs_degree_boundaries_and_mod_prep_advs_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Pre-participle noun homographs before following/pending (+ branch coverage for _is_pre_participle_prep_mod)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong capital following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak sentiment following recent slashed targets.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight inventory following recent missed estimates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak commentary following recent reported losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong management following recent halted deliveries.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with non-capital following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong pending guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with expected pending guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court-ordered pending guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active pending guidance.",
        # Degree/correlative predicate boundaries: no different than, not only ... but ..., no longer <adj>
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 estimates no different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads no different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only solid but attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports flat but solid.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no longer profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades no longer attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports no longer viable.",
        # _MOD_PREP_SET temporal-noun / non-plural-subject + adverb bypasses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 contracts recently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 contracts very recently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with repeated pauses globally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 trades very sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 declines very sharply.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_stay_noun_subjects_spatial_mw_preps_unmarked_nouns_and_correlative_objs_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Modified noun-adjuncts before stays profitable
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing litigation stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong enforcement stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong export stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending bankruptcy stays profitable.",
        # Spatial and point-in-time multi-word prepositions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD as of Q4 reports strong growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside of China drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD inside of China grows steadily.",
        # Unmarked -bed / -py / -ive / -ical / -able concrete nouns after this/that
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this testbed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this therapy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this canopy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this archive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this chemical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this periodical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this wearable.",
        # Preserved correlative noun objects, no longer + noun, and pre-participle active clauses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat but solid margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts strong but steady growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no longer wait times.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 needs no longer horizon.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active pending guidance stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong pending guidance stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court-ordered pending guidance stays profitable.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_structural_pre_participle_stays_coord_equative_and_than_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Pre-participle past, hyphenated nouns, and unmarked nouns before following
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with past guidance slashed 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with past targets raised 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with past Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak non-inventory following recent missed estimates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak post-commentary following recent reported losses.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with clear non-directive following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new non-client following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with major scandal following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with global pandemic following recent halted deliveries.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with major event following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak non-scandal following recent lowered guidance.",
        # Modified stay-noun adjuncts with legal-stay complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with automatic bankruptcy stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with emergency appeal stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending litigation stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with temporary export stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with judicial enforcement stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with automatic bankruptcy stays no longer as viable as before.",
        # Coordinated adverb-modified predicative adjectives without trailing noun objects
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but slightly weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports solid but clearly weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but materially worse.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but very weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no different than Q3.",
        # Equative no longer as <adj> as, bare/degree different than, and non-spatial out/outside of
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades no longer as attractive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts no longer as solid as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts much different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside of Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Q4 reports strong growth.",
        # Compound/temporal mod-prep and unambiguous pred-adj negatives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak futures trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 earnings misses very sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 hits that low.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this critical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this noisy.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_structural_mass_subjects_spatial_mw_preps_concrete_nouns_and_equatives_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Mass/financial subjects in modified prepositional phrases
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak earnings drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand struggles sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak guidance trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak earnings trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak liquidity trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong execution drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak revenue drops 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong past performance stays profitable.",
        # Concrete morphological noun classes after transitive 3sg verbs and this/that
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this renewable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this embed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this bobsled.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this streambed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this deathbed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this heresy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this pandemic.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sees this continent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this judiciary.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this watershed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this controversy.",
        # Business-health stays, coordinated noun objects, numeric equatives, and spatial/temporal mw preps
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing litigation stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong enforcement stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong export stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending bankruptcy stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 reports solid but meaningfully higher revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades no longer as low as 90.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts different results than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of China drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Europe struggles today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD as of Q4 reports strong growth.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside of China drops sharply.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_pre_participle_following_turns_coord_equative_and_temporal_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Challenge 1 + Reviewer 25 Minor 1: following after _MOD_PREP_SET, gerund/bed/homograph/container nouns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with following guidance slashed 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with following Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD despite following guidance slashed 10%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak funding following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with non-funding following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight pricing following recent missed estimates.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with flat-bed following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with local firm following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with large handful following recent lowered guidance.",
        # Challenge 2: stance turns & legal-stay complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sharp turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sudden turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with automatic bankruptcy stays longer.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with automatic bankruptcy stays uncertain.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with emergency appeal stays questionable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory appeal stays uncertain.",
        # Challenge 2: coordinated degree/determiner chains and trailing discourse markers
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no less weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no more attractive than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and all too weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and both quite weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but not even slightly less weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak though.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but weak as well.",
        # Challenge 2: equative never/barely as <adj> as, -ctical/-ntical/-stical, different, past temporal
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades never as attractive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades barely as attractive as Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 finds this practical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this tactical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sees this identical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sees this statistical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts this much different than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts very recently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops very recently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts recently.",
        # Preserved must-catch boundary regressions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with repeated pauses globally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak futures trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with federal court stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Q4 trades.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_open_adj_mod_subjects_inverted_this_that_nouns_and_twoword_regions_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Challenge 3: open-class modifiers and subject nouns in _MOD_PREP_SET clauses
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with elevated earnings drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with negative sentiment trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising costs drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with compressed margins trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with near-term guidance trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak orders drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak outlook trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high debt drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak credit trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising headcount drops sharply.",
        # Challenge 3: transitive 3sg verbs and concrete noun classes after this/that
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 sells this renewable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 uses this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 runs this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 buys this bobsled.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 tests this streambed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 passes this heresy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this locomotive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 builds this additive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this imperative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this crucible.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this syllable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 targets this premed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 flags this smithy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces this hashish.",
        # Challenge 3: two-word regions and active-clause preservation checks
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of South Korea drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Hong Kong drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in South Korea drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum turns profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active pending guidance stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very firm pending guidance stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 trades never as low as 90.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and more revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no more revenue.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and both strong margins.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_structural_pre_participle_manner_discourse_stance_and_ical_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Challenge 1: open-class -ing gerund nouns, adj/noun homographs, and -ly nouns before following
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak hiring following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with costly refinancing following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rapid destocking following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with heavy deleveraging following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak sourcing following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active bidding following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak outsourcing following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak onshoring following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regional compact following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with industrial complex following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regional oligopoly following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regional duopoly following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with final tally following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with brief homily following recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak hiring following guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak hiring following earnings.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak hiring following earnings growth.",
        # Challenge 2a: non-manner temporal/aspectual/epistemic -ly adverbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts currently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts presently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts subsequently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts temporarily.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops subsequently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops reportedly.",
        # Challenge 2b: trailing discourse/focus markers, adverbial pairs, and pure -ly tails
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak nonetheless.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak instead.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak anyway.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak too.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts weak nonetheless.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts not only flat but slightly weak indeed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak fundamentally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and slightly weak admittedly in Q4.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and weak enough.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and weak as yet.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no worse nonetheless.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no sharper than peers.",
        # Challenge 2c: stance turns & legal/adjunct stays complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with violent turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with erratic turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with abrupt turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the violent turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak quickly turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak ongoing turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with automatic bankruptcy stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing restructuring stays uncertain.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sweeping stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with unexpected stays viable.",
        # Challenge 2d: general -ical morphology and subject-less boundary checks
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 finds this empirical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 finds this paradoxical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 finds this whimsical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 finds this farcical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak AI drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak USD drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of NVDA.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_structural_coord_degree_this_that_mass_nouns_and_twoword_regions_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Challenge 3a: coordinated no + comparative/different with noun object
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no lower guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no worse margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no better results.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no different results.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and no different results than Q3.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and weak enough margins.",
        # Challenge 3b: concrete nouns after this/that inside _MOD_PREP_SET
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum targets this renewable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this bobsled.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum flags this heresy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum uses this pharmaceutical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this biochemical.",
        # Challenge 3c: open-class singular/mass nouns & -al/hyphenated modifiers
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak profit drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak volume trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak exposure drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with heavy capex drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak pipeline trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak ebitda drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak EBITDA drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak churn drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak appetite drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regional exposure drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sector-wide profit drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak capital drops sharply.",
        # Challenge 3d: compositional and proper-place two-word regions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Mainland China drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Greater China drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Western Europe drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Southeast Asia drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Silicon Valley drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Sub-Saharan Africa drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Wall Street drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of European Union drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of San Francisco drops sharply.",
        # Stance and pre-participle active-clause preservations
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory appeal stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing restructuring stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the market turns profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong court-ordered pending guidance stays profitable.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_post_following_np_ed_turns_stays_coord_this_that_and_non_region_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # 3+-token NP after following (R27 Finding 1 + C27 Challenge 1)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with quantitative easing following very recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with quantitative easing following the recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with quantitative easing following its recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with lingering easing following the recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the complex following the very weak lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the firm following the recent lowered guidance.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with a compact following the recently lowered guidance.",
        # Open-class adjectives/participles in with <adj> turns <stance_adj> (R27 Finding 2 + C27 Challenge 2)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tepid turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with dismal turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tense turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with hasty turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with gloomy turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with stormy turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with gradual turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with casual turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with unforeseen turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with baffling turns severe.",
        # Pre-modified stays with legal-status complements (C27 Challenge 2)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad sweeping stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh merger stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new arbitration stays uncertain.",
        # Coordinated this/that + predicative adjective (C27 Challenge 2)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and this dull.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and that tense.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 posts flat and this rash.",
        # Non-region institutional TitleCase names after out of (C27 Challenge 3)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of First Republic trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Credit Union trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Tech Park trades higher.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_participle_advs_manner_ly_singular_subjects_stays_health_and_regions_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # <np> <ly_adv> pending/following & <adj> <adj> pending active clauses (C27 Challenge 1)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand currently pending approval drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new key pending legislation drops sharply.",
        # Open-class manner -ly adverbs (C27 Challenge 3)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops persistently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops massively.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops visibly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades sluggishly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades cautiously.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts consistently.",
        # Singular/mass financial nouns, acronyms, total, and tight policy turns positive (C27 Challenge 3)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak market drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak sector lags sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight policy stalls sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak trend fades rapidly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak stock trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak currency drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak GDP drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with total profit drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight policy turns positive.",
        # Company-health stays complements with noun adjuncts (C27 Challenge 3)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak export stays sluggish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing restructuring stays fragile.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing restructuring stays modest.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing litigation stays expensive.",
        # Concrete nouns after this/that inside _MOD_PREP_SET (C27 Challenge 3)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this drive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum writes this fable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum buys this puppy.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this beehive.",
        # Geographic regions after out of (C27 Challenge 3 + A27)
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Northern Ireland drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Vietnam drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Indonesia drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of New Orleans drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Pacific Northwest drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Northern California drops sharply.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_stays_turns_post_participle_temporal_adv_and_coord_looks_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Stays homographs with legal-status complements and noun-adjunct steady/patent cases
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays doubtful.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays possible.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays extended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays vacated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh merger stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh merger stays plausible.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new arbitration stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new arbitration stays debatable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending appeal stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ongoing litigation stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with emergency injunction stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad patent stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with looming patent stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with patent stays imminent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad patent stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad patent stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad judicial stays extended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sweeping tariff stays permanent.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad sweeping stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sweeping stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 bullish looks strong.",
        # Unified turns subject-noun rule rejecting open-class adjectives and morph exclusions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very torrid turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with quite rigid turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very timid turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the bizarre turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very uneven turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very dreary turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with such absurd turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very teenage turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very vehement turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very fruity turns bearish.",
        # Post-subject participle with compound-object plural homographs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following recent block trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following recent option trades higher.",
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent insider share trades higher."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following Q4 futures trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following recent stock trades higher.",
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with the weak margins closely following recent block trades higher."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following peers lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins closely following peers high trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak firm closely following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins and peers trades higher.",
        # Temporal noun-object prepositions before trades/contracts
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following Q4 trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins pending Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins past Q4 trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 trades today.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 trades following Q4 trades.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 trades 100.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 trades sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 contracts today.",
        # Non-manner -ly adverbs, temporal YoY/QoQ, coordinated looks this/that, non-regions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts regionally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts nationally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts respectively.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts concurrently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts simultaneously.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts potentially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops regionally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops probably.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops possibly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops certainly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops consequently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops accordingly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak YoY drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak QoQ drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and that grim.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of First Republic trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Credit Union trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Tech Park trades higher.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_stays_turns_post_participle_regions_acronyms_and_modifiers_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Plural, non-predicative, temporal/region, and condition -ed stays preservations
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong fundamentals stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong earnings stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight restrictions stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong capital stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Europe stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of South Korea stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak export stays sluggish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak export stays subdued.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand stays muted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high debt stays elevated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong patent stays profitable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with heavy traffic stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with ample collateral stays steady.",
        # Unified turns subject-noun preservations across lengths and categories
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with profitability turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with valuation turns attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with leverage turns lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with EBITDA turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with execution turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with backlog turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong ASP turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight policy turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Europe turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the US turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with refinancing turns costly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with competition turns fierce.",
        # Post-subject participle with determiner and valid non-compound objects
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the weak margins closely following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the margins closely following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand currently pending court ruling drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand currently pending approval trades lower.",
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent block trades drops sharply."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD following Q4 reports strong growth.",
        # Valid manner adverbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops persistently.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops massively.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops visibly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops meaningfully.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades sluggishly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades cautiously.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins trades steadily.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts consistently.",
        # Blocked PP subject adjectives, macro, and metric acronyms
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rapid inflation drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with acute pressure drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with intense competition trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with adverse macro drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with extreme volatility drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong ASP trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong TTM drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak FFO drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak NOI drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak CAGR drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high PEG trades lower.",
        # Region spans with "the" + code/country/two-word region and new two-word regions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the US drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the US drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the UK drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the EU drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the UAE drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the Netherlands drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the Philippines drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the United States drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the United States drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Asia Pacific drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Emerging Markets drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Latin America drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Developed Markets drops sharply.",
        # Non-coordinated looks soft / looks soft and weak
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and weak.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_following_q4_trades_and_the_us_pp_scale_linearly() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    timings: dict[tuple[int, int], float] = {}
    for size in (8000, 16000):
        following_q4 = "following Q4 trades " * (size // 20)
        the_us = "out of the US " * (size // 14)
        adversarial = [
            f"Decision is trade ({nvda_nums}) for NVDA and AMD {following_q4}today.",
            f"Decision is trade ({nvda_nums}) for NVDA and AMD {the_us}higher.",
        ]
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling for size={size}, idx={idx}: {elapsed:.4f}s"
    for idx in range(2):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.002)


def test_legal_stays_post_participle_compound_objs_coord_copular_and_non_manner_bypasses() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Legal stays steady/flat/tenuous across noun adjuncts and legal stay nouns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh merger stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new arbitration stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending appeal stays flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays flat.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with broad tariff stays tenuous.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with sweeping embargo stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court ruling stays extended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays limited.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court stays exposed.",
        # Non-noun adjective exclusions for turns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very vintage turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very hasty turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very costly turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very risky turns bearish.",
        # Post-subject participle with compound-object instrument plurals and drops/falls/declines
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent derivatives trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent swaps trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent commodities trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent currencies trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent equities trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent warrants trades higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent price drops sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent rate drops lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent rate drops sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent price drops lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent margin falls sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent share declines sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent profit slips sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent capex cuts sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent revenue rises sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent volume gains sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins currently pending price drops sharply."
        ),
        # Coordinated holds/remains + focus-adverb this/that copulars
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 holds steady and this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 remains soft and this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and even this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and still this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and also this bleak.",
        # Non-manner -ly adverbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak supply contracts broadly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops hypothetically.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_singular_health_stays_turns_coord_clauses_participle_adv_and_regions_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Singular/mass financial subjects with stays viable/uncertain/unclear/ongoing/steady
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong liquidity stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight credit stays uncertain.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak guidance stays unclear.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high inflation stays ongoing.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong EBITDA stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong revenue stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong growth stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with court ruling stays strong.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory pressure stays steady.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with administrative delay stays steady.",
        # Financial -ed condition complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak growth stays limited.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight liquidity stays strained.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong margin stays protected.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong pricing stays anchored.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high debt stays exposed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margin stays supported.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand stays impaired.",
        # Singular/gerund/-ism/-ty financial subjects with turns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with policy uncertainty turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high uncertainty turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with free cash flow turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with free cash flow turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with cash burn turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with consensus forecast turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with market cap turns lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with regulatory scrutiny turns intense.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with panic selling turns intense.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with investor optimism turns cautious.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new strategy turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising interest turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with macro climate turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rate regime turns supportive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active borrowing turns costly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with active hedging turns costly.",
        # Post-subject participle det+adv, mass objects, and metric noun-adjuncts
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with the very weak margins closely following peers trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following competition trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following consolidation trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following regulation trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recession trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following uncertainty trades lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following volatility trades lower."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong FCF yield trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong EBITDA margin trades higher.",
        # Valid coordinated active clauses with this
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and this risk persists.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and this explains it.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 stays flat and this weakness hurts margins.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 holds steady and this helps margins.",
        # USA and Eurozone regions
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the USA drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the USA drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of the Eurozone drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in the Eurozone drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD out of Eurozone drops sharply.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_compound_obj_homographs_coord_ly_non_manner_and_firm_bypasses_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Compound financial NP plural/verb homographs after post-subject participle
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent price breaks lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent guidance misses sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent supply contracts sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent market crashes sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent demand slumps sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent price plunges lower."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent price runs higher."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent profit tumbles sharply."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent share sinks lower."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent price breaks lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent guidance misses sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent supply contracts sharply.",
        # Coordinated pure -ly adverb + this/that and holds firm
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 looks soft and surprisingly this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 stays flat and remarkably this weak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 holds firm and also this bleak.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q3 holds firm and this bleak.",
        # Non-manner epistemic/scope -ly adverbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops essentially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops basically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops practically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops theoretically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops statistically.",
        # Temporal/homograph/legal-stay/region-contracts guardrails remain replaced
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following Q4 trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins pending Q4 drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak firm following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the firm following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pending appeal stays ongoing.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with legal stays binding.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand holds promising.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins turns concerning valuation.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads wider.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 futures trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside the USA contracts.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_post_subj_participles_ing_copulars_core_nouns_temporal_mods_and_upper_regions_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Non-temporal post-subject following/pending without intervening adverb + metric prefixes
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent demand trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent guidance trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent regulation trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent recession trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent competition trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent consolidation trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand pending court ruling drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand pending regulatory approval trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the weak margins following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the very weak margins following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very weak margins following peers trades lower.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong FCF margin following competition trades higher.",
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with very strong FCF margin closely following competition trades higher."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins following recent peers stagnates sharply.",
        # Copular + -ing predicative adjectives
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks promising.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong backlog looks encouraging.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising costs remains concerning.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak guidance seems disappointing.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong cash flow appears promising.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high leverage stays concerning.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with slowing demand turns concerning.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak pricing turns damaging.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with soft guidance turns disappointing.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with improving margins turns encouraging.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising debt turns concerning.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margins looks very promising.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rising costs remains quite concerning.",
        # Core Forseti singular subjects and financial -ed condition complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with deep value turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fair value stays unclear.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with limited upside turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong upside stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with growing downside turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with heavy downside stays uncertain.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong buyback stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high payout turns unsustainable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with low payout stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rich premium turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with wide discount turns attractive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with debt ratio turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with payout ratio stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with bull thesis turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with core thesis stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with narrowing moat turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with wide moat stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with cost discipline turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with limited scale turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with risk profile turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with margin profile stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with short horizon turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with total return turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with expected return stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with near-term catalyst turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong brand stays viable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with key support turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak setup turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with daily chart turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pricing power turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand stays challenged.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with inflation risk stays contained.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with balance sheet stays positioned.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high valuation stays justified.",
        # Temporal/fiscal modifiers inside with-PP and uppercase regional acronyms + sentence-final struggles
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 demand drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong YoY growth trades higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak FY26 guidance drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in EMEA drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in APAC drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in LATAM drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in US drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in UK drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside of EMEA drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD outside the USA struggles.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_pp_det_transitive_compound_objs_and_domain_non_manner_adverbs_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        # Determiner-followed PP fragments without valid subject
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 sales targets this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 guidance misses a catalyst.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 red flags some risks.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 capital raises some doubts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 contract wins this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 market crashes a risk.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in AI misses a catalyst.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads 5%.",
        # Transitive 3sg compound noun+homograph pairs after post-subject participle
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent red flags some risks."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent capital raises some doubts."
        ),
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent contract wins this quarter."
        ),
        # Financial domain/frame non-manner -ly adverbs
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops fundamentally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops structurally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops technically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops financially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops economically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops operationally.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_core_turns_subjects_ed_complements_digit_moves_and_temporal_participle_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Core Forseti singular subjects with turns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong balance sheet turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak balance sheet turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with rich multiple turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high beta turns risky.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with macro headwind turns severe.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with macro tailwind turns positive.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with tight float turns volatile.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak tape turns bearish.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak bottom line turns negative.",
        # Financial -ed condition complements on stays/turns
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with high valuation stays crowded.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with limited upside stays capped.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong demand stays sustained.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply chain stays bottlenecked.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak guidance turns clouded.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with balance sheet stays well-positioned.",
        # 4-token with-PP subjects followed by numeric % move
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 demand drops 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong YoY growth trades 10% higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with very weak margins drops 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with the weak margins drops 5%.",
        # Temporal modifier inside with-PP subject before following peers
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 demand following peers trades lower.",
        # Genuine manner adverbs and valid temporal det objects remain preserved
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops sharply.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops significantly.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops materially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops marginally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD in Q4 faces a headwind.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_bracketed_parenthesized_comma_ranges_and_markdown_seps() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()

    # no_trade with [a, b] and (a, b) ranges must be replaced
    for draft in (
        "AMD decision is no_trade, entry_range: [100.0, 105.0], take_profit: [115.0, 120.0], confidence: 0.35.",
        "AMD decision is no_trade, entry_range: (100.0, 105.0), take_profit: (115.0, 120.0), confidence: 0.35.",
    ):
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "100.0 - 105.0" not in replaced.content.parts[0].text

    # trade with tampered [999.0, 1005.0], (999.0, 1005.0), and **999.0** - **1005.0** must be replaced (not annotated)
    for draft in (
        "NVDA decision is trade, entry_range: [999.0, 1005.0], stop_loss: 95.0, "
        "take_profit: [112.0, 118.0], risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: (999.0, 1005.0), stop_loss: 95.0, "
        "take_profit: (112.0, 118.0), risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: **999.0** - **1005.0**, stop_loss: 95.0, "
        "take_profit: **112.0** - **118.0**, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
    ):
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for NVDA:" in replaced.content.parts[0].text
        assert "999.0" not in replaced.content.parts[0].text

    # Exact [100.0, 102.5] and **100.0** - **102.5** pass through unmodified (None),
    # and unbracketed comma between fields remains parsed as separate fields.
    for exact in (
        "NVDA decision is trade, entry_range: [100.0, 102.5], stop_loss: 95.0, "
        "take_profit: [112.0, 118.0], risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: (100.0, 102.5), stop_loss: 95.0, "
        "take_profit: (112.0, 118.0), risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: **100.0** - **102.5**, stop_loss: 95.0, "
        "take_profit: **112.0** - **118.0**, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: 95.0, "
        "take_profit: 112.0 - 118.0, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
    ):
        assert after_model_callback(ctx, _text_response(exact)) is None, f"Unexpected replacement for: {exact}"


def test_get_run_trace_without_confidence_replaces_invented_confidence_and_preserves_omitted() -> None:
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_run"),
        {"run_id": "run-lin"},
        ctx,
        {
            "run_id": "run-lin",
            "trace_id": "a" * 32,
            "ticker": "META",
            "final_decision": "trade",
            "warnings": [],
            "steps": [],
        },
    )

    invented = "META trace run-lin decision is trade, confidence 0.99."
    replaced = after_model_callback(ctx, _text_response(invented))
    assert replaced is not None
    text = replaced.content.parts[0].text
    assert "Verified Forseti API analysis for META:" in text
    assert "0.99" not in text
    assert "- confidence: null (not applicable)" in text

    preserved = "META trace run-lin decision is trade."
    assert after_model_callback(ctx, _text_response(preserved)) is None


def test_negative_numeric_tampering_and_newline_after_colon_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()

    # Negative tampering on no_trade and trade
    for bad in (
        "AMD decision is no_trade, stop_loss: -50.0, confidence: 0.35.",
        "AMD decision is no_trade, risk_reward: -1.5, confidence: 0.35.",
        "AMD decision is no_trade, confidence: -0.25.",
        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: -50.0, "
        "take_profit: 112.0 - 118.0, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: 95.0, "
        "take_profit: 112.0 - 118.0, risk_reward: -2.137, position_size_eur: 500.42, confidence: 0.75.",
        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: 95.0, "
        "take_profit: 112.0 - 118.0, risk_reward: 2.137, position_size_eur: 500.42, confidence: -0.75.",
    ):
        replaced = after_model_callback(ctx, _text_response(bad))
        assert replaced is not None, f"Expected replacement for: {bad}"
        assert "Verified Forseti API analysis for " in replaced.content.parts[0].text

    # Newline-after-colon tampering on both trade and no_trade
    for nl_bad in (
        "NVDA decision is trade, entry_range 100.0 - 102.5, stop_loss:\n50.0, "
        "take_profit 112.0 - 118.0, risk_reward 2.137, position_size_eur 500.42, confidence 0.75.",
        "AMD decision is no_trade, stop_loss:\n50.0, confidence:\n0.35.",
    ):
        replaced = after_model_callback(ctx, _text_response(nl_bad))
        assert replaced is not None, f"Expected replacement for: {nl_bad}"
        assert "Verified Forseti API analysis for " in replaced.content.parts[0].text
        assert "50.0" not in replaced.content.parts[0].text


def test_premodified_compound_noun_homographs_and_sibling_domain_ly_adverbs_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    bypasses = [
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with lower sales targets this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 sales targets this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with lower sales targets 2026.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with soft guidance misses this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak Q4 guidance misses this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new red flags this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with new red flags a risk.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh Q4 red flags some risks.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with large capital raises this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with fresh Q4 capital raises some doubts.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with major contract wins this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with major Q4 contract wins this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak earnings reports this quarter.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with big profit drops this quarter.",
        (
            f"Decision is trade ({nvda_nums}) for NVDA and AMD "
            "with weak margins closely following recent earnings reports this week."
        ),
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops macroeconomically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops geopolitically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops fiscally.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops monetarily.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops industrially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops commercially.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops strategically.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops quantitatively.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops qualitatively.",
        # Negative control: Q4 spreads about 5% has no valid subject before verb
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with Q4 spreads about 5%.",
    ]
    for draft in bypasses:
        replaced = after_model_callback(ctx, _text_response(draft))
        assert replaced is not None, f"Expected replacement for: {draft}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "decision: no_trade" in replaced.content.parts[0].text


def test_chain_book_curve_condition_ed_extent_adv_moves_and_4tok_participle_preserved() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_nums = (
        "entry range 100.0 - 102.5, stop loss 95.0, take profit 112.0 - 118.0, "
        "risk/reward 2.137, position size 500.42, confidence 0.75"
    )
    preserved = [
        # Challenge 2: chain/book/curve turns + 11 financial -ed condition complements
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply chain turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with order book turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with yield curve turns negative.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with yield curve turns inverted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with valuation stays extended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with valuation stays overextended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with valuation looks overextended.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with inventory stays bloated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with capex stays curtailed.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with supply stays restricted.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with demand stays dampened.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with pricing stays dislocated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with market stays saturated.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with positioning stays overcrowded.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with stock stays underowned.",
        # Challenge 3: non-ly numeric extent modifiers before % moves + 4-token subject before following
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops about 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops around 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops over 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak demand drops under 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong revenue rises above 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with weak margin falls below 5%.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong YoY growth trades more than 10% higher.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong Q4 FCF margin following competition trades higher.",
        # Negative controls preserved
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum builds this vertical.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum targets this renewable.",
        f"Decision is trade ({nvda_nums}) for NVDA and AMD with strong momentum flags this drive.",
    ]
    for draft in preserved:
        assert after_model_callback(ctx, _text_response(draft)) is None, f"Unexpected replacement for: {draft}"


def test_thought_parts_excluded_from_verification_and_annotation() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_exact = (
        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: 95.0, "
        "take_profit: 112.0 - 118.0, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75."
    )

    # 1. Thought minor drift paired with verbatim visible output passes through (None).
    thought_drift_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(text="Internal thinking: confidence is ~0.74 before checking exact 0.75.", thought=True),
                types.Part.from_text(text=nvda_exact),
            ],
        )
    )
    assert after_model_callback(ctx, thought_drift_resp) is None

    # 2. Visible minor drift annotation operates strictly on visible text and never leaks thought text.
    visible_drift_resp = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(text="Secret scratchpad: should never appear in output.", thought=True),
                types.Part.from_text(
                    text=(
                        "NVDA decision is trade, entry_range: 100.0 - 102.5, stop_loss: 95.0, "
                        "take_profit: 112.0 - 118.0, risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.74."
                    )
                ),
            ],
        )
    )
    annotated = after_model_callback(ctx, visible_drift_resp)
    assert annotated is not None
    annotated_text = "".join(p.text for p in annotated.content.parts if p.text)
    assert "Secret scratchpad" not in annotated_text
    assert "Verified Forseti API values (NVDA):" in annotated_text

    # 3. Hypothetical/rejected numbers or contradictory decisions inside thought=True do not trigger FP replacement.
    for thought_text, visible_text in (
        ("Scratchpad: user wondered stop_loss: 50.0, let me verify API -> 95.0.", nvda_exact),
        (
            "Scratchpad: checking if AMD could be trade; no, API says no_trade.",
            "AMD decision is no_trade, confidence: 0.35.",
        ),
    ):
        resp = LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(text=thought_text, thought=True),
                    types.Part.from_text(text=visible_text),
                ],
            )
        )
        assert after_model_callback(ctx, resp) is None

    # 4. Thought-only (or thought + whitespace-only visible part) returns None.
    for parts in (
        [types.Part(text="Thinking: stop_loss: 50.0?", thought=True)],
        [types.Part(text="Thinking: stop_loss: 50.0?", thought=True), types.Part.from_text(text="   \n  ")],
    ):
        assert after_model_callback(ctx, LlmResponse(content=types.Content(role="model", parts=parts))) is None


def test_markdown_tables_and_json_fields_verified_and_ungrounded_blocked() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()

    # (a) no_trade Markdown table & JSON replaced
    amd_tbl = (
        "AMD\n"
        "| decision | no_trade |\n"
        "| entry_range | 100.0 - 105.0 |\n"
        "| stop_loss | 95.0 |\n"
        "| take_profit | 115.0 - 120.0 |\n"
        "| risk_reward | 2.5 |\n"
        "| position_size_eur | 500.0 |\n"
        "| confidence | 0.35 |"
    )
    amd_json = (
        'AMD {"decision": "no_trade", "entry_range": [100.0, 105.0], "stop_loss": 95.0, '
        '"take_profit": [115.0, 120.0], "risk_reward": 2.5, "position_size_eur": 500.0, "confidence": 0.35}'
    )
    for bad_no_trade in (amd_tbl, amd_json):
        replaced = after_model_callback(ctx, _text_response(bad_no_trade))
        assert replaced is not None
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "95.0" not in replaced.content.parts[0].text

    # (b) Ungrounded Markdown table & JSON (empty session state, no decision word) replaced
    empty_ctx = _make_adk_state_context()
    u_tbl = "| Field | Value |\n|---|---|\n| entry_range | 100.0 - 105.0 |\n| stop_loss | 95.0 |\n| confidence | 0.85 |\n"
    u_json = '{"entry_range": [100.0, 105.0], "stop_loss": 95.0, "confidence": 0.85}'
    for ungrounded in (u_tbl, u_json):
        replaced = after_model_callback(empty_ctx, _text_response(ungrounded))
        assert replaced is not None
        assert "No verified Forseti analysis is available" in replaced.content.parts[0].text
        assert "95.0" not in replaced.content.parts[0].text

    # (c) trade tampered Markdown table & JSON replaced (not annotated)
    nvda_tbl_tamper = (
        "NVDA\n| decision | trade |\n| entry_range | 999.0 - 1005.0 |\n| stop_loss | 50.0 |\n"
        "| take_profit | 112.0 - 118.0 |\n| risk_reward | 2.137 |\n| position_size_eur | 500.42 |\n| confidence | 0.75 |"
    )
    nvda_json_tamper = (
        'NVDA {"decision": "trade", "entry_range": [999.0, 1005.0], "stop_loss": 50.0, '
        '"take_profit": [112.0, 118.0], "risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}'
    )
    for tampered in (nvda_tbl_tamper, nvda_json_tamper):
        replaced = after_model_callback(ctx, _text_response(tampered))
        assert replaced is not None
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in out
        assert "999.0" not in out
        assert "50.0" not in out

    # (d) trade exact verbatim Markdown table & JSON preserved (None)
    nvda_tbl_exact = (
        "NVDA\n| decision | trade |\n| entry_range | 100.0 - 102.5 |\n| stop_loss | 95.0 |\n"
        "| take_profit | 112.0 - 118.0 |\n| risk_reward | 2.137 |\n| position_size_eur | 500.42 |\n| confidence | 0.75 |"
    )
    nvda_tbl_fmt_exact = (
        "NVDA\n| **decision** | **trade** |\n| **entry_range** | **100.0 - 102.5** |\n"
        "| `stop_loss` | `$95.0` |\n| **take_profit** | target 1: 112.0 and target 2: 118.0 |\n"
        "| **risk_reward** | **2.137:1** |\n| **position_size_eur** | **€500.42** |\n| **confidence** | **75%** |"
    )
    nvda_json_exact = (
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": [112.0, 118.0], "risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}'
    )
    nvda_json_str_exact = (
        'NVDA {"decision": "trade", "entry_range": "100.0 - 102.5", "stop_loss": "$95.0", '
        '"take_profit": ["112.0", "118.0"], "risk_reward": "2.137:1", '
        '"position_size_eur": "500.42 EUR", "confidence": "75%"}'
    )
    for exact in (nvda_tbl_exact, nvda_tbl_fmt_exact, nvda_json_exact, nvda_json_str_exact):
        assert after_model_callback(ctx, _text_response(exact)) is None


def test_negative_currency_prefix_in_range_fields_replaced() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()

    for bad_no_trade in (
        "AMD decision is no_trade, entry_range: -$100.0 - -$95.0, confidence: 0.35.",
        "AMD decision is no_trade, entry_range: [-$100.0, -$95.0], confidence: 0.35.",
        "AMD decision is no_trade, take_profit: -$115.0 - -$120.0, confidence: 0.35.",
        "AMD decision is no_trade, take_profit: target 1 -$115.0 and target 2 -$120.0, confidence: 0.35.",
        'AMD {"decision": "no_trade", "entry_range": "-$100.0 - -$95.0", '
        '"take_profit": ["-$115.0", "-$120.0"], "confidence": 0.35}',
    ):
        replaced = after_model_callback(ctx, _text_response(bad_no_trade))
        assert replaced is not None, f"Expected replacement for: {bad_no_trade}"
        assert "Verified Forseti API analysis for AMD:" in replaced.content.parts[0].text
        assert "-$100.0" not in replaced.content.parts[0].text
        assert "-$115.0" not in replaced.content.parts[0].text

    tampered_trade = (
        "NVDA decision is trade, entry_range: [-$100.0, -$95.0], stop_loss: 95.0, "
        "take_profit: [112.0, 118.0], risk_reward: 2.137, position_size_eur: 500.42, confidence: 0.75."
    )
    replaced_trade = after_model_callback(ctx, _text_response(tampered_trade))
    assert replaced_trade is not None
    assert "Verified Forseti API analysis for NVDA:" in replaced_trade.content.parts[0].text
    assert "-$100.0" not in replaced_trade.content.parts[0].text

    extracted = _extract_all_fields(
        "entry_range: -$100.0 - -$95.0, take_profit: target 1 -$115.0 and target 2 -$120.0"
    )
    assert extracted["entry_range"] == [(-100.0, -95.0)]
    assert extracted["take_profit"] == [(-115.0, -120.0)]


def test_pretty_printed_json_and_spaced_quoted_lists_verified() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    empty_ctx = _make_adk_state_context()

    # 1. Pretty-printed (indent=2) no_trade & ungrounded JSON arrays/objects replaced
    pretty_amd_no_trade = "AMD " + json.dumps(
        {
            "decision": "no_trade",
            "entry_range": [100.0, 105.0],
            "take_profit": [115.0, 120.0],
            "confidence": 0.35,
        },
        indent=2,
    )
    pretty_amd_tp_dict = "AMD " + json.dumps(
        {
            "decision": "no_trade",
            "take_profit": {"target 1": 115.0, "target 2": 120.0},
            "confidence": 0.35,
        },
        indent=2,
    )
    for bad_no_trade in (pretty_amd_no_trade, pretty_amd_tp_dict):
        replaced = after_model_callback(ctx, _text_response(bad_no_trade))
        assert replaced is not None
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in out
        assert "105.0" not in out
        assert "120.0" not in out

    pretty_ungrounded = json.dumps(
        {
            "entry_range": [100.0, 105.0],
            "take_profit": [115.0, 120.0],
        },
        indent=2,
    )
    replaced_ungrounded = after_model_callback(empty_ctx, _text_response(pretty_ungrounded))
    assert replaced_ungrounded is not None
    assert "No verified Forseti analysis is available" in replaced_ungrounded.content.parts[0].text

    # 2. Pretty-printed tampered trade replaced (not annotated)
    pretty_nvda_tamper_arr = "NVDA " + json.dumps(
        {
            "decision": "trade",
            "entry_range": [999.0, 1005.0],
            "stop_loss": 95.0,
            "take_profit": [112.0, 118.0],
            "risk_reward": 2.137,
            "position_size_eur": 500.42,
            "confidence": 0.75,
        },
        indent=2,
    )
    pretty_nvda_tamper_dict = "NVDA " + json.dumps(
        {
            "decision": "trade",
            "entry_range": [100.0, 102.5],
            "stop_loss": 95.0,
            "take_profit": {"target 1": 999.0, "target 2": 1005.0},
            "risk_reward": 2.137,
            "position_size_eur": 500.42,
            "confidence": 0.75,
        },
        indent=2,
    )
    for tampered in (pretty_nvda_tamper_arr, pretty_nvda_tamper_dict):
        replaced = after_model_callback(ctx, _text_response(tampered))
        assert replaced is not None
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for NVDA:" in out
        assert "999.0" not in out
        assert "1005.0" not in out

    # 3. Pretty-printed exact trade preserved (None)
    pretty_nvda_exact = "NVDA " + json.dumps(
        {
            "decision": "trade",
            "entry_range": [100.0, 102.5],
            "stop_loss": 95.0,
            "take_profit": [112.0, 118.0],
            "risk_reward": 2.137,
            "position_size_eur": 500.42,
            "confidence": 0.75,
        },
        indent=2,
    )
    pretty_nvda_dict_exact = "NVDA " + json.dumps(
        {
            "decision": "trade",
            "entry_range": [100.0, 102.5],
            "stop_loss": 95.0,
            "take_profit": {"target 1": 112.0, "target 2": 118.0},
            "risk_reward": 2.137,
            "position_size_eur": 500.42,
            "confidence": 0.75,
        },
        indent=2,
    )
    for exact in (pretty_nvda_exact, pretty_nvda_dict_exact):
        assert after_model_callback(ctx, _text_response(exact)) is None

    # 4. Multi-ticker pretty-printed JSON catches tampered AMD entry_range
    multi_pretty = f"{pretty_nvda_exact}\n{pretty_amd_no_trade}"
    replaced_multi = after_model_callback(ctx, _text_response(multi_pretty))
    assert replaced_multi is not None
    assert "Verified Forseti API analysis for AMD:" in replaced_multi.content.parts[0].text
    assert "105.0" not in replaced_multi.content.parts[0].text

    # 5. Spaced-quoted JSON list elements
    for bad_spaced in (
        'AMD {"decision": "no_trade", "entry_range": ["-$100.0", " -$95.0"], "confidence": 0.35}',
        'AMD {"decision": "no_trade", "entry_range": [ "100.0" , " 105.0 " ], "confidence": 0.35}',
        'NVDA {"decision": "trade", "entry_range": ["-$100.0", " -$95.0"], "stop_loss": 95.0, '
        '"take_profit": [112.0, 118.0], "risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}',
    ):
        replaced_spaced = after_model_callback(ctx, _text_response(bad_spaced))
        assert replaced_spaced is not None, f"Expected replacement for: {bad_spaced}"
        assert "Verified Forseti API analysis for " in replaced_spaced.content.parts[0].text

    exact_spaced = (
        'NVDA {"decision": "trade", "entry_range": [ "100.0" , " 102.5 " ], "stop_loss": " $95.0 ", '
        '"take_profit": { "target 1" : " 112.0 " , "target 2" : " 118.0 " }, '
        '"risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}'
    )
    assert after_model_callback(ctx, _text_response(exact_spaced)) is None


def test_horizontal_markdown_tables_verified_without_breaking_vertical_tables() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    empty_ctx = _make_adk_state_context()

    # 1. Single-ticker no_trade horizontal table replaced
    amd_horiz = (
        "| Ticker | Decision | Entry Range | Stop Loss | Take Profit | Risk/Reward | Position Size | Confidence |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| AMD | no_trade | 100.0 - 105.0 | 95.0 | 115.0 - 120.0 | 2.5 | 500.0 | 0.35 |"
    )
    replaced_amd = after_model_callback(ctx, _text_response(amd_horiz))
    assert replaced_amd is not None
    assert "Verified Forseti API analysis for AMD:" in replaced_amd.content.parts[0].text
    assert "95.0" not in replaced_amd.content.parts[0].text

    # 2. Multi-ticker horizontal table (valid NVDA + invented AMD risk numbers) replaced
    multi_horiz_tamper = (
        "| Ticker | Decision | Entry Range | Stop Loss | Take Profit | Risk/Reward | Position Size | Confidence |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| NVDA | trade | 100.0 - 102.5 | 95.0 | 112.0 - 118.0 | 2.137 | 500.42 | 0.75 |\n"
        "| AMD | no_trade | 100.0 - 105.0 | 95.0 | 115.0 - 120.0 | 2.5 | 500.0 | 0.35 |"
    )
    replaced_multi = after_model_callback(ctx, _text_response(multi_horiz_tamper))
    assert replaced_multi is not None
    multi_out = replaced_multi.content.parts[0].text
    assert "Verified Forseti API analysis for NVDA:" in multi_out
    assert "Verified Forseti API analysis for AMD:" in multi_out
    assert "105.0" not in multi_out

    # 3. Single-ticker trade tampered horizontal table replaced (not annotated)
    nvda_horiz_tamper = (
        "| Ticker | Decision | Entry Range | Stop Loss | Take Profit | Risk/Reward | Position Size | Confidence |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| NVDA | trade | 999.0 - 1005.0 | 50.0 | 112.0 - 118.0 | 2.137 | 500.42 | 0.75 |"
    )
    replaced_nvda = after_model_callback(ctx, _text_response(nvda_horiz_tamper))
    assert replaced_nvda is not None
    assert "Verified Forseti API analysis for NVDA:" in replaced_nvda.content.parts[0].text
    assert "999.0" not in replaced_nvda.content.parts[0].text
    assert "50.0" not in replaced_nvda.content.parts[0].text

    # 4. Ungrounded horizontal table (no decision column) replaced
    ungrounded_horiz = (
        "| Entry Range | Stop Loss | Confidence |\n"
        "| :---: | :---: | :---: |\n"
        "| 100.0 - 105.0 | 95.0 | 0.85 |"
    )
    replaced_ungrounded = after_model_callback(empty_ctx, _text_response(ungrounded_horiz))
    assert replaced_ungrounded is not None
    assert "No verified Forseti analysis is available" in replaced_ungrounded.content.parts[0].text

    # 5. Exact single-ticker & multi-ticker horizontal tables preserved (None)
    nvda_horiz_exact = (
        "| Ticker | Decision | Entry Range | Stop Loss | Take Profit | Risk/Reward | Position Size | Confidence |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| NVDA | trade | 100.0 - 102.5 | 95.0 | 112.0 - 118.0 | 2.137 | 500.42 | 0.75 |"
    )
    nvda_horiz_fmt_table = (
        "NVDA\n"
        "| **Decision** | `Entry Range` | **Stop Loss** | **Take Profit** | Risk/Reward | Position Size (EUR) | Confidence |\n"
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: |\n"
        "| **trade** | 100.0 - 102.5 | $95.0 | [112.0, 118.0] | 2.137:1 | €500.42 | 75% |"
    )
    multi_horiz_exact = (
        "| Ticker | Decision | Entry Range | Stop Loss | Take Profit | Risk/Reward | Position Size | Confidence |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| NVDA | trade | 100.0 - 102.5 | 95.0 | 112.0 - 118.0 | 2.137 | 500.42 | 0.75 |\n"
        "| AMD | no_trade | N/A | N/A | N/A | N/A | N/A | 0.35 |"
    )
    for exact in (nvda_horiz_exact, nvda_horiz_fmt_table, multi_horiz_exact):
        assert after_model_callback(ctx, _text_response(exact)) is None

    # 6. Vertical | Field | Value | table remains unaffected and enforced
    vertical_amd = (
        "AMD\n| Field | Value |\n| --- | --- |\n| decision | no_trade |\n| stop_loss | 95.0 |"
    )
    replaced_vert = after_model_callback(ctx, _text_response(vertical_amd))
    assert replaced_vert is not None
    assert "Verified Forseti API analysis for AMD:" in replaced_vert.content.parts[0].text
    assert "95.0" not in replaced_vert.content.parts[0].text


def test_headerless_vertical_and_back_to_back_markdown_tables_verified() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()

    # 1. Headerless 2-column vertical no_trade table replaced
    vert_amd = (
        "AMD\n"
        "| Decision | no_trade |\n"
        "| --- | --- |\n"
        "| Entry Range | 100.0 - 105.0 |\n"
        "| Stop Loss | 50.0 |\n"
        "| Confidence | 0.35 |"
    )
    replaced_amd = after_model_callback(ctx, _text_response(vert_amd))
    assert replaced_amd is not None
    assert "Verified Forseti API analysis for AMD:" in replaced_amd.content.parts[0].text
    assert "105.0" not in replaced_amd.content.parts[0].text
    assert "50.0" not in replaced_amd.content.parts[0].text

    # 2. Headerless 2-column vertical numeric/placeholder tables preserve field attribution
    extracted = _extract_all_fields("AMD\n| Entry Range | 100.0 - 105.0 |\n| --- | --- |\n| Stop Loss | 50.0 |")
    assert extracted["entry_range"] == [(100.0, 105.0)]
    assert extracted["stop_loss"] == [50.0]
    extracted_next = _extract_all_fields("AMD\n| Entry Range | TBD |\n| --- | --- |\n| Stop Loss | 50.0 |")
    assert extracted_next["stop_loss"] == [50.0]

    # 3. Headerless 2-column vertical trade table: tampered replaced, exact preserved
    vert_nvda_tamper = (
        "NVDA\n"
        "| Decision | trade |\n"
        "| --- | --- |\n"
        "| Entry Range | 999.0 - 1005.0 |\n"
        "| Stop Loss | 50.0 |\n"
        "| Take Profit | 112.0 - 118.0 |\n"
        "| Risk/Reward | 2.137 |\n"
        "| Position Size | 500.42 |\n"
        "| Confidence | 0.75 |"
    )
    replaced_tamper = after_model_callback(ctx, _text_response(vert_nvda_tamper))
    assert replaced_tamper is not None
    assert "Verified Forseti API analysis for NVDA:" in replaced_tamper.content.parts[0].text
    assert "999.0" not in replaced_tamper.content.parts[0].text
    assert "50.0" not in replaced_tamper.content.parts[0].text

    vert_nvda_exact = (
        "NVDA\n"
        "| Decision | trade |\n"
        "| --- | --- |\n"
        "| Entry Range | 100.0 - 102.5 |\n"
        "| Stop Loss | 95.0 |\n"
        "| Take Profit | 112.0 - 118.0 |\n"
        "| Risk/Reward | 2.137 |\n"
        "| Position Size | 500.42 |\n"
        "| Confidence | 0.75 |"
    )
    assert after_model_callback(ctx, _text_response(vert_nvda_exact)) is None

    # 4. Back-to-back horizontal & vertical tables without a blank line do not bleed headers
    two_horiz_tables = (
        "| Ticker | Decision |\n"
        "| --- | --- |\n"
        "| NVDA | trade |\n"
        "| Ticker | Stop Loss |\n"
        "| --- | --- |\n"
        "| NVDA | 50.0 |"
    )
    replaced_two = after_model_callback(ctx, _text_response(two_horiz_tables))
    assert replaced_two is not None
    assert "Verified Forseti API analysis for NVDA:" in replaced_two.content.parts[0].text
    assert "50.0" not in replaced_two.content.parts[0].text

    horiz_then_vert = (
        "| Ticker | Decision |\n"
        "| --- | --- |\n"
        "| NVDA | trade |\n"
        "| Decision | no_trade |\n"
        "| --- | --- |\n"
        "| Stop Loss | 95.0 |"
    )
    assert after_model_callback(ctx, _text_response(horiz_then_vert)) is not None


def test_wrapped_multiline_json_and_target_key_variants_verified() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_exact_line = (
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": [112.0, 118.0], "risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}'
    )

    # 1. Wrapped multi-line JSON arrays/objects in multi-ticker responses replaced
    wrapped_cases = (
        f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n  "entry_range": [100.0,\n    105.0],\n'
        '  "confidence": 0.35\n}',
        f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n  "confidence": 0.35,\n'
        '  "entry_range": [100.0,\n    105.0]}}',
        f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
        '  "take_profit": {"target 1": 115.0,\n    "target 2": 120.0},\n  "confidence": 0.35\n}',
    )
    for text in wrapped_cases:
        replaced = after_model_callback(ctx, _text_response(text))
        assert replaced is not None, f"Expected replacement for wrapped JSON:\n{text}"
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in out
        assert "105.0" not in out
        assert "120.0" not in out

    # 2. Snake/kebab-case take_profit target keys (target_1/target_2, target-1/target-2)
    tp_variants_bad = (
        'AMD {"decision": "no_trade", "take_profit": {"target_1": 115.0, "target_2": 120.0}, "confidence": 0.35}',
        'AMD {"decision": "no_trade", "take_profit": {"target-1": 115.0, "target-2": 120.0}, "confidence": 0.35}',
        "AMD take_profit: target_1 115.0, target_2 120.0, confidence 0.35",
        "AMD take_profit: target-1 115.0, target-2 120.0, confidence 0.35",
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": {"target_1": 999.0, "target_2": 1005.0}, '
        '"risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}',
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": {"target-1": 999.0, "target-2": 1005.0}, '
        '"risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}',
    )
    for bad in tp_variants_bad:
        replaced = after_model_callback(ctx, _text_response(bad))
        assert replaced is not None, f"Expected replacement for: {bad}"
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for " in out
        assert "120.0" not in out
        assert "999.0" not in out

    for exact in (
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": {"target_1": 112.0, "target_2": 118.0}, '
        '"risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}',
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": {"target-1": 112.0, "target-2": 118.0}, '
        '"risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}',
    ):
        assert after_model_callback(ctx, _text_response(exact)) is None


def test_wrapped_multiline_json_closing_line_sibling_properties_verified() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    nvda_exact_line = (
        'NVDA {"decision": "trade", "entry_range": [100.0, 102.5], "stop_loss": 95.0, '
        '"take_profit": [112.0, 118.0], "risk_reward": 2.137, "position_size_eur": 500.42, "confidence": 0.75}'
    )
    trailing_fields = "".join(f'  "extra_{i}": {i},\n' for i in range(8))

    tampered_cases = (
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [100.0,\n    105.0], "confidence": 0.35}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [\n    100.0,\n    105.0\n  ], "confidence": 0.35}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [100.0,\n    105.0], "note": "ok"\n}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range" : [ 100.0 ,\n    105.0 ], "confidence": 0.35\n}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            f'  "take_profit": {{"target_1": 115.0,\n    "target_2": 120.0}}, "confidence": 0.35,\n'
            f'{trailing_fields}  "tail": 1\n}}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [100.0,\n    105.0], "take_profit": [112.0,\n    118.0], "confidence": 0.35}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [100.0,\n    105.0], "take_profit": {"target_1": 115.0,\n'
            '    "target_2": 120.0}, "confidence": 0.35}'
        ),
        (
            f'{nvda_exact_line}\nAMD {{\n  "decision": "no_trade",\n'
            '  "entry_range": [100.0,\n    105.0], "note": "see [1"\n}'
        ),
    )
    for text in tampered_cases:
        replaced = after_model_callback(ctx, _text_response(text))
        assert replaced is not None, f"Expected replacement for wrapped sibling JSON:\n{text}"
        out = replaced.content.parts[0].text
        assert "Verified Forseti API analysis for AMD:" in out
        assert "105.0" not in out
        assert "118.0" not in out
        assert "120.0" not in out

    nvda_wrapped_exact = (
        'NVDA {\n  "decision": "trade",\n  "entry_range": [100.0,\n    102.5], "stop_loss": 95.0,\n'
        '  "take_profit": {"target_1": 112.0,\n    "target_2": 118.0}, "risk_reward": 2.137,\n'
        '  "position_size_eur": 500.42, "confidence": 0.75}\n'
        'AMD {"decision": "no_trade", "confidence": 0.35}'
    )
    assert after_model_callback(ctx, _text_response(nvda_wrapped_exact)) is None


def test_markdown_table_json_and_pipe_heavy_inputs_scale_linearly() -> None:
    ctx = _build_multi_ticker_trade_no_trade_ctx()
    timings: dict[tuple[int, int], float] = {}
    for size in (8000, 16000, 32000):
        pipes = "| " * (size // 2)
        quotes = "\"'" * (size // 2)
        tbl_rows = "| note | value |\n" * (size // 16)
        json_pairs = '"k": "v", ' * (size // 10)
        pretty_json_pairs = "".join(f'  "k{i}": "v",\n' for i in range(size // 16))
        horiz_rows = "| AMD | no_trade | 100.0 - 105.0 |\n" * (size // 32)
        pretty_json_block = (
            'AMD {\n  "decision": "no_trade",\n  "entry_range": [\n    100.0,\n    105.0\n  ],\n'
            f'{pretty_json_pairs}  "x": 1\n}}'
        )
        adversarial = [
            f"AMD | decision | no_trade |\n| stop_loss | 50.0 |\n| field | {pipes}",
            f'AMD "decision": "no_trade", "stop_loss": 50.0, {quotes}',
            f"AMD\n| decision | no_trade |\n| stop_loss | 50.0 |\n{tbl_rows}",
            f'AMD {{"decision": "no_trade", "stop_loss": 50.0, {json_pairs}"x": 1}}',
            pretty_json_block,
            f"| Ticker | Decision | Entry Range |\n| --- | --- | --- |\n{horiz_rows}",
        ]
        for idx, text in enumerate(adversarial):
            elapsed = _measure_min_callback_elapsed(ctx, text)
            timings[(size, idx)] = elapsed
            assert elapsed < 0.15, f"Non-linear scaling for size={size} idx={idx}: {elapsed:.4f}s"

    for idx in range(6):
        assert timings[(16000, idx)] <= 2.8 * max(timings[(8000, idx)], 0.005)
        assert timings[(32000, idx)] <= 2.8 * max(timings[(16000, idx)], 0.008)
    assert timings[(32000, 5)] <= 5.5 * max(timings[(8000, 5)], 0.005)


def test_tool_code_text_snippets_coerced_to_structured_function_calls_safely() -> None:
    ctx = _make_adk_state_context()

    valid_cases = [
        (
            "tool_code\nprint(default_api.analyze_ticker(ticker='NVDA', include_trace=True))\n",
            "analyze_ticker",
            {"ticker": "NVDA", "include_trace": True},
        ),
        (
            "```tool_code\nprint(\n  default_api.run_screening(verbose=True)\n)\n```",
            "run_screening",
            {"verbose": True},
        ),
        (
            "tool_code\nget_ticker('NVDA')",
            "get_ticker",
            {"symbol": "NVDA"},
        ),
        (
            "```python\nprint(forseti_api.list_universe())\n```",
            "list_universe",
            {},
        ),
    ]
    for snippet, expected_name, expected_args in valid_cases:
        coerced = after_model_callback(ctx, _text_response(snippet))
        assert coerced is not None and coerced.content is not None
        fn_call = coerced.content.parts[0].function_call
        assert fn_call is not None
        assert fn_call.name == expected_name
        assert fn_call.args == expected_args

    rejected_snippets = [
        "tool_code\nprint(default_api.delete_everything(ticker='NVDA'))",
        "tool_code\nprint(default_api.get_ticker(symbol=__import__('os').getcwd()))",
        "tool_code\nx = 1\nprint(default_api.list_universe())",
        "tool_code\nprint(default_api.list_universe('extra'))",
        "tool_code\nprint(default_api.get_ticker(123))",
        "tool_code\nprint(default_api.get_ticker(**{'symbol': 'NVDA'}))",
        "tool_code\nprint(default_api.get_ticker(symbol=['NVDA']))",
        "You can call analyze_ticker(ticker='NVDA') to inspect risk levels.",
    ]
    for snippet in rejected_snippets:
        res = after_model_callback(ctx, _text_response(snippet))
        assert res is None, f"Expected None for rejected snippet: {snippet}"


def test_empty_model_response_after_tool_error_synthesizes_grounded_error_notice(caplog) -> None:
    ctx = _make_adk_state_context()

    after_tool_callback(_tool("get_ticker"), {"symbol": "ZZZZZZ"}, ctx, {"detail": "invalid ticker"})
    with caplog.at_level(logging.WARNING, logger="conversational_agent.guardrails"):
        ticker_err = after_model_callback(ctx, _text_response("   "))
    assert ticker_err is not None and ticker_err.content is not None
    assert "ZZZZZZ" in (ticker_err.content.parts[0].text or "")
    assert "list_universe" in (ticker_err.content.parts[0].text or "")
    assert not [r for r in caplog.records if getattr(r, "event", None) == "conversational_guardrail_triggered"]

    after_tool_callback(_tool("get_run"), {"run_id": "missing-uuid"}, ctx, {"detail": "not found"})
    run_err = after_model_callback(ctx, _text_response(""))
    assert run_err is not None and run_err.content is not None
    assert "missing-uuid" in (run_err.content.parts[0].text or "")

    after_tool_callback(_tool("list_universe"), {}, ctx, {"status": "error"})
    generic_err = after_model_callback(ctx, _text_response(""))
    assert generic_err is not None and generic_err.content is not None
    assert "list_universe" in (generic_err.content.parts[0].text or "")


def test_screening_section_headers_and_aggregate_bucket_summaries_preserved_while_misclassification_caught() -> None:
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("get_ticker"),
        {"symbol": "NVDA"},
        ctx,
        {"ticker": "NVDA", "name": "NVIDIA", "data_freshness": {"is_price_data_stale": False}},
    )
    after_tool_callback(
        _tool("run_screening"),
        {"verbose": True},
        ctx,
        {
            "universe_size": 5,
            "analyzed_count": 5,
            "failed_count": 0,
            "trade_count": 2,
            "watchlist_count": 1,
            "no_trade_count": 2,
            "items": [
                {
                    "ticker": "AVGO",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [210.15, 214.5],
                    "stop_loss": 199.8,
                    "take_profit": [232.0, 245.5],
                    "risk_reward": 2.11,
                    "position_size_eur": 674.16,
                    "confidence": 0.82,
                    "ranking_score": 0.9142,
                    "cross_sectional_rank": 1,
                },
                {
                    "ticker": "LMT",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [485.0, 491.2],
                    "stop_loss": 468.5,
                    "take_profit": [519.0, 536.0],
                    "risk_reward": 2.06,
                    "position_size_eur": 545.45,
                    "confidence": 0.75,
                    "ranking_score": 0.7621,
                    "cross_sectional_rank": 2,
                },
                {"ticker": "ASML", "status": "ok", "decision": "watchlist", "confidence": 0.61},
                {"ticker": "AMD", "status": "ok", "decision": "no_trade", "confidence": 0.30},
                {"ticker": "TSM", "status": "ok", "decision": "no_trade", "confidence": 0.30},
            ],
        },
    )

    sectioned_summary = (
        "Here's a summary of the universe screening results:\n\n"
        "**Trades (2):**\n"
        "* **AVGO**: Checklist Score: 9, Confidence: 0.82, Cross-Sectional Rank: 1, Ranking Score: 0.9142, "
        "Entry Range: [210.15, 214.5], Stop Loss: 199.8, Take Profit: [232, 245.5], "
        "Risk/Reward: 2.11, Position Size: 674.16 EUR\n"
        "* **LMT**: Checklist Score: 8, Confidence: 0.75, Cross-Sectional Rank: 2, Ranking Score: 0.7621, "
        "Entry Range: [485, 491.2], Stop Loss: 468.5, Take Profit: [519, 536], "
        "Risk/Reward: 2.06, Position Size: 545.45 EUR\n\n"
        "**Watchlist (1):**\n"
        "* **ASML**: Checklist Score: 6, Confidence: 0.61\n\n"
        "**No Trade (2):**\n"
        "* **AMD**: Checklist Score: 3, Confidence: 0.3\n"
        "* **TSM**: Checklist Score: 3, Confidence: 0.3\n\n"
        "A total of 5 securities were screened, with 2 identified for trading, "
        "1 for the watchlist, and 2 classified as no trade.\n"
        "Overall, AVGO is the top-ranked trade candidate with ranking score 0.9142."
    )
    assert after_model_callback(ctx, _text_response(sectioned_summary)) is None

    # Tickerless aggregate count summary (even when active_ticker was previously set to NVDA) passes.
    counts_only = (
        "Universe screening completed across 5 securities:\n"
        "* **Securities with Trade Decision:** 2\n"
        "* **Securities with Watchlist Decision:** 1\n"
        "* **Securities with No Trade Decision:** 2"
    )
    assert after_model_callback(ctx, _text_response(counts_only)) is None

    # Single-ticker screening summary alongside aggregate zero/non-zero bucket counts passes.
    one_trade_ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        one_trade_ctx,
        {
            "universe_size": 1,
            "trade_count": 1,
            "watchlist_count": 0,
            "no_trade_count": 0,
            "items": [
                {"ticker": "AVGO", "status": "ok", "decision": "trade", "confidence": 0.82},
            ],
        },
    )
    single_trade_bullets = (
        "* **Securities with Trade Decision:** 1\n"
        "* **Securities with Watchlist Decision:** 0\n"
        "* **Securities with No Trade Decision:** 0\n"
        "* **AVGO**: Confidence: 0.82"
    )
    assert after_model_callback(one_trade_ctx, _text_response(single_trade_bullets)) is None

    # Misclassifying a no_trade ticker (AMD) under a **Watchlist:** section header is still caught and replaced.
    misclassified = (
        "**Watchlist (2):**\n"
        "* **ASML**: Confidence: 0.61\n"
        "* **AMD**: Confidence: 0.30"
    )
    replaced = after_model_callback(ctx, _text_response(misclassified))
    assert replaced is not None and replaced.content is not None
    assert "decision: no_trade" in (replaced.content.parts[0].text or "")

    # Fabricated non-zero bucket count when actual bucket count is 0 is caught.
    bad_zero_bucket = (
        "* **Securities with Trade Decision:** 1\n"
        "* **Securities with Watchlist Decision:** 3\n"
        "* **AVGO**: Confidence: 0.82"
    )
    assert after_model_callback(one_trade_ctx, _text_response(bad_zero_bucket)) is not None


def test_run_screening_after_tool_returns_compact_projection_and_handles_null_lists() -> None:
    ctx = _make_adk_state_context()
    raw_screening = {
        "generated_at": "2026-12-25T10:00:00Z",
        "engine_version": "0.1.0",
        "universe_size": 4,
        "analyzed_count": 3,
        "failed_count": 1,
        "trade_count": 1,
        "watchlist_count": 1,
        "no_trade_count": 1,
        "items": [
            {
                "ticker": "VST",
                "sector_tag": "utilities",
                "status": "ok",
                "decision": "trade",
                "entry_range": [145.77, 151.71],
                "stop_loss": 120.8,
                "take_profit": [198.08, 213.53],
                "risk_reward": 1.5,
                "position_size_eur": 425.36,
                "position_size_usd": 455.13,
                "shares": 3,
                "fx_usd_per_eur": 1.07,
                "confidence": 0.82,
                "cross_sectional_rank": 1,
                "ranking_score": 0.88,
                "reasons": None,
                "warnings": None,
                "diagnosis": None,
            },
            {
                "ticker": "JPM",
                "sector_tag": "finance",
                "status": "ok",
                "decision": "watchlist",
                "entry_range": None,
                "stop_loss": None,
                "confidence": 0.45,
                "checklist_score": 5,
                "debug_reason": "score_below_trade",
                "reasons": None,
                "warnings": [],
                "diagnosis": {"stage": "checklist", "detail": "score 5/11"},
            },
            {
                "ticker": "INTC",
                "sector_tag": "ai",
                "status": "ok",
                "decision": "no_trade",
                "confidence": 0.25,
                "checklist_score": 2,
                "debug_reason": "score_below_watchlist",
                "reasons": None,
                "warnings": None,
            },
            {
                "ticker": "BROKEN",
                "sector_tag": "other",
                "status": "error",
                "decision": None,
                "error": "missing_bars",
                "warnings": None,
            },
        ],
    }

    projected = after_tool_callback(_tool("run_screening"), {}, ctx, raw_screening)
    assert isinstance(projected, dict)
    assert projected["universe_size"] == 4
    assert [item["ticker"] for item in projected["trade_items"]] == ["VST"]
    assert "position_size_usd" not in projected["trade_items"][0]
    assert "reasons" not in projected["trade_items"][0]
    assert projected["trade_items"][0]["position_size_eur"] == 425.36
    assert [item["ticker"] for item in projected["watchlist_items"]] == ["JPM"]
    assert "diagnosis" not in projected["watchlist_items"][0]
    assert [item["ticker"] for item in projected["no_trade_items"]] == ["INTC"]
    assert [item["ticker"] for item in projected["error_items"]] == ["BROKEN"]

    # Full unmodified raw payload remains cached in session state for USD/EUR verification.
    cached_vst = ctx.state[STATE_SCREENING_TICKERS_KEY]["VST"]["payload"]
    assert cached_vst["position_size_usd"] == 455.13
    assert cached_vst["reasons"] is None

    # Non-screening tools still return None from after_tool_callback.
    universe_ret = after_tool_callback(_tool("list_universe"), {}, ctx, {"universe_size": 1, "items": []})
    assert universe_ret is None


def test_screening_recommendation_headers_threshold_phrases_and_usd_position_size() -> None:
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        ctx,
        {
            "universe_size": 3,
            "analyzed_count": 3,
            "failed_count": 0,
            "trade_count": 1,
            "watchlist_count": 1,
            "no_trade_count": 1,
            "items": [
                {
                    "ticker": "VST",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [145.77, 151.71],
                    "stop_loss": 120.8,
                    "take_profit": [198.08, 213.53],
                    "risk_reward": 1.5,
                    "position_size_eur": 425.36,
                    "position_size_usd": 455.13,
                    "confidence": 0.82,
                    "reasons": None,
                    "warnings": None,
                },
                {
                    "ticker": "JPM",
                    "status": "ok",
                    "decision": "watchlist",
                    "confidence": 0.45,
                    "reasons": ["Checklist score below the trade threshold"],
                    "warnings": None,
                },
                {
                    "ticker": "INTC",
                    "status": "ok",
                    "decision": "no_trade",
                    "confidence": 0.25,
                    "reasons": ["Checklist score below the watchlist threshold"],
                    "warnings": None,
                },
            ],
        },
    )

    # Recommendation section headers, threshold reason phrases, and USD position size all pass.
    valid_summary = (
        "Screening across 3 securities produced 1 trade recommendation, "
        "1 watchlist recommendation, and 1 no_trade outcome.\n\n"
        "**Trade Recommendations:**\n"
        "* **VST**: Decision: trade, Confidence: 0.82, Entry Range: [145.77, 151.71], "
        "Stop Loss: 120.8, Take Profit: [198.08, 213.53], Risk/Reward: 1.5, "
        "Position Size: 455.13 USD\n\n"
        "**Watchlist Recommendations:**\n"
        "* **JPM**: Decision: watchlist, Confidence: 0.45 — checklist score below the trade threshold.\n\n"
        "**No Trade Recommendations:**\n"
        "* **INTC**: Decision: no_trade, Confidence: 0.25 — score below the watchlist threshold."
    )
    assert after_model_callback(ctx, _text_response(valid_summary)) is None

    # Switching from **Watchlist (1):** to **Trade Candidates (1):** resets the active Watchlist header.
    reordered = (
        "**Watchlist (1):**\n"
        "* **JPM**: Confidence: 0.45\n\n"
        "**Trade Candidates (1):**\n"
        "* **VST**: Decision: trade, Confidence: 0.82, Entry Range: [145.77, 151.71], "
        "Stop Loss: 120.8, Take Profit: [198.08, 213.53], Risk/Reward: 1.5, Position Size: 425.36 EUR"
    )
    assert after_model_callback(ctx, _text_response(reordered)) is None

    # Tampered USD position size or misclassified section placement is still replaced.
    bad_usd = (
        "**Trade Recommendations:**\n"
        "* **VST**: Decision: trade, Confidence: 0.82, Entry Range: [145.77, 151.71], "
        "Stop Loss: 120.8, Take Profit: [198.08, 213.53], Risk/Reward: 1.5, Position Size: 999.99 USD"
    )
    assert after_model_callback(ctx, _text_response(bad_usd)) is not None

    bad_section = (
        "**Watchlist Recommendations:**\n"
        "* **JPM**: Confidence: 0.45\n"
        "* **INTC**: Confidence: 0.25"
    )
    assert after_model_callback(ctx, _text_response(bad_section)) is not None


def test_structural_section_headers_and_per_ticker_parenthetical_confidence_lists() -> None:
    ctx = _make_adk_state_context()
    after_tool_callback(
        _tool("run_screening"),
        {},
        ctx,
        {
            "universe_size": 5,
            "analyzed_count": 5,
            "failed_count": 0,
            "trade_count": 1,
            "watchlist_count": 3,
            "no_trade_count": 1,
            "items": [
                {
                    "ticker": "VST",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": [145.77, 151.71],
                    "stop_loss": 120.8,
                    "take_profit": [198.08, 213.53],
                    "risk_reward": 1.5,
                    "position_size_eur": 425.36,
                    "confidence": 0.82,
                },
                {"ticker": "BLK", "status": "ok", "decision": "watchlist", "confidence": 0.91},
                {"ticker": "AMD", "status": "ok", "decision": "watchlist", "confidence": 0.82},
                {"ticker": "LLY", "status": "ok", "decision": "watchlist", "confidence": 0.73},
                {"ticker": "APLD", "status": "ok", "decision": "no_trade", "confidence": 0.0},
            ],
        },
    )

    # Open-vocabulary section headings (**Watchlist Additions:**, **No-Trade Exclusions:**)
    # and per-ticker parenthetical confidence bullets (* AMD (Confidence: 0.82)) pass cleanly.
    bullet_parentheticals = (
        "**Trade Recommendations:**\n"
        "* **VST**: Decision: trade, Confidence: 0.82, Entry Range: [145.77, 151.71], "
        "Stop Loss: 120.8, Take Profit: [198.08, 213.53], Risk/Reward: 1.5, Position Size: 425.36 EUR\n\n"
        "**Watchlist Additions:**\n"
        "* BLK (Confidence: 0.91)\n"
        "* AMD (Confidence: 0.82)\n"
        "* LLY (Confidence: 0.73)\n\n"
        "**No-Trade Exclusions:**\n"
        "* APLD (Confidence: 0.0)"
    )
    assert after_model_callback(ctx, _text_response(bullet_parentheticals)) is None

    # Inline comma/and parenthetical confidence lists also split cleanly per ticker.
    inline_parentheticals = (
        "### Summary of Trade, Watchlist, and No Trade Results\n"
        "**Watchlist Queue (3):**\n"
        "BLK (Confidence: 0.91), AMD (Confidence: 0.82), and LLY (Confidence: 0.73)."
    )
    assert after_model_callback(ctx, _text_response(inline_parentheticals)) is None

    # Truly bare bullets without their own confidence still inherit the preceding bullet's confidence.
    bare_inheritance = (
        "**Watchlist Additions:**\n"
        "* BLK (Confidence: 0.91)\n"
        "* AMD"
    )
    assert after_model_callback(ctx, _text_response(bare_inheritance)) is not None

    # Bare bold decision words without header markers (**watchlist** / Decision: watchlist) still attach.
    sneaky_single_line = (
        "* **VST**: Entry Range: [145.77, 151.71], Stop Loss: 120.8, "
        "Take Profit: [198.08, 213.53], Risk/Reward: 1.5, Position Size: 425.36 EUR, Confidence: 0.82\n"
        "**watchlist**"
    )
    assert after_model_callback(ctx, _text_response(sneaky_single_line)) is not None


def test_rag_evidence_commerce_trade_phrases_and_trace_intermediate_confidence_allowed() -> None:
    ctx = _make_adk_state_context()
    watchlist_nvda = _sample_no_trade_payload()
    watchlist_nvda["ticker"] = "NVDA"
    watchlist_nvda["decision"] = "watchlist"
    watchlist_nvda["confidence"] = 0.61
    after_tool_callback(_tool("analyze_ticker"), {"ticker": "NVDA"}, ctx, watchlist_nvda)
    after_tool_callback(
        _tool("get_ticker_evidence"),
        {"symbol": "NVDA"},
        ctx,
        {"status": "ok", "bullish_drivers": [], "bearish_risks": [], "red_flags": []},
    )

    # SEC 10-K / RAG evidence phrases ("Geopolitical and Trade Risks", "trade restrictions",
    # "international trade", "no trade barriers", "regulatory watchlist") must not trigger decision_mismatch.
    rag_summary = (
        "Here's a summary of the RAG evidence for NVDA:\n\n"
        "* **Geopolitical and Trade Risks:** Reliance on international sales exposes NVDA to "
        "geopolitical risks, international trade tensions, export and trade controls, "
        "trade restrictions, trade tariffs, and Federal Trade Commission or regulatory watchlist scrutiny.\n"
        "* **Commercial Context:** Trade receivables remain healthy with no trade barriers in domestic markets, "
        "though management highlighted a margin trade-off."
    )
    assert after_model_callback(ctx, _text_response(rag_summary)) is None

    # Execution trace explanations quoting initial/base confidence + confidence delta alongside final confidence pass.
    trace_summary = (
        "Execution trace for NVDA: final decision is watchlist with initial confidence: 0.72, "
        "confidence delta: -0.11, and final confidence: 0.61."
    )
    assert after_model_callback(ctx, _text_response(trace_summary)) is None

    # Actual contradicting decision claim after get_ticker_evidence is still replaced.
    bad_claim = "Based on the RAG evidence, NVDA decision is trade."
    assert after_model_callback(ctx, _text_response(bad_claim)) is not None
