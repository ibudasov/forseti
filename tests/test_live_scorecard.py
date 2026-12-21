"""Unit tests for the live / ops product scorecard (`app/services/live_scorecard.py`)."""
from __future__ import annotations

import io
import json
import logging
import sys
from datetime import date, datetime, timezone

import pytest

from app.db.models import AgentRun, AgentRunStep
from app.schemas.diagnostics import UniverseCoverage, UniverseDiagnosticsResponse
from app.services.live_scorecard import SHADOW_PROMOTION_TARGET_RUNS, build_live_scorecard
from app.settings import get_settings
from scripts import live_scorecard as live_scorecard_script
from tests.fixtures.technical.loader import build_shadow_report as build_technical_shadow_report


def _diagnostics(
    *,
    universe_size: int = 10,
    bars_200: int = 8,
    fundamentals: int = 7,
    earnings: int = 6,
    chunks: int = 5,
    macro_date: date | None = date(2026, 11, 20),
    blocked_by: dict | None = None,
) -> UniverseDiagnosticsResponse:
    return UniverseDiagnosticsResponse(
        generated_at=datetime(2026, 11, 24, tzinfo=timezone.utc),
        engine_version="v1.rules.0",
        universe_size=universe_size,
        coverage=UniverseCoverage(
            tickers_with_price_bars=universe_size,
            tickers_with_200_bars=bars_200,
            tickers_with_technical_features=bars_200,
            tickers_with_fundamentals=fundamentals,
            tickers_with_earnings_events=earnings,
            tickers_with_document_chunks=chunks,
            latest_macro_daily_date=macro_date,
        ),
        blocked_by=blocked_by
        or {
            "data_gate": {"insufficient_price_data": 2},
            "hard_veto": {"rsi_overbought": 1},
            "checklist": {"score_below_watchlist": 5},
            "risk_math": {},
            "passed": 2,
        },
        items=[],
    )


def test_build_live_scorecard_aggregates_coverage_shadow_and_backtest():
    scorecard = build_live_scorecard(
        _diagnostics(),
        fundamental_shadow={
            "run_count": 25,
            "outcome_counts": {"downgrade": 5, "neutral": 20},
            "latency_ms": {"p50": 420.5, "p90": 800.0},
            "token_usage": {"estimated_cost_usd": 0.0125},
        },
        technical_shadow={
            "run_count": 40,
            "decision_change_rate": 0.25,
            "latency_ms": {"p50": 310.0, "p90": 600.0},
            "token_usage": {"estimated_cost_usd": 0.0080},
        },
        critic_shadow={
            "run_count": 15,
            "decision_change_rate": 0.2,
        },
        technical_backtest={
            "horizon_trading_days": 20,
            "downgrade": {"sample_size": 10, "mean_forward_return": -0.025},
            "neutral": {"sample_size": 30, "mean_forward_return": 0.041},
            "excluded_insufficient_bars_count": 3,
        },
    )

    payload = json.loads(scorecard.as_json())
    assert payload["universe"]["universe_size"] == 10
    assert payload["universe"]["tickers_with_200_bars"] == 8
    assert payload["universe"]["blocked_by"] == {
        "checklist/score_below_watchlist": 5,
        "data_gate/insufficient_price_data": 2,
        "hard_veto/rsi_overbought": 1,
        "passed": 2,
    }
    assert len(payload["shadow_agents"]) == 3
    assert payload["shadow_agents"][0]["agent"] == "fundamental"
    assert payload["shadow_agents"][0]["run_count"] == 25
    assert payload["shadow_agents"][0]["target_runs"] == SHADOW_PROMOTION_TARGET_RUNS
    assert payload["shadow_agents"][0]["decision_change_rate"] == 0.2
    assert payload["backtest"]["downgrade_mean_return"] == -0.025
    assert payload["backtest"]["neutral_mean_return"] == 0.041

    markdown = scorecard.as_markdown()
    assert "## Live Product Scorecard" in markdown
    assert "### Universe Data Coverage" in markdown
    assert "8/10 | 80.0%" in markdown
    assert "### Screening Outcomes (`blocked_by`)" in markdown
    assert "`data_gate/insufficient_price_data` | 2" in markdown
    assert "### Shadow-Mode Agent Progress" in markdown
    assert f"`fundamental` | 25/{SHADOW_PROMOTION_TARGET_RUNS} | 20.0% | 420.5 ms | 0.0125" in markdown
    assert "### Technical Shadow Backtest (20-day forward return)" in markdown
    assert "-2.50%" in markdown
    assert "+4.10%" in markdown


def test_build_live_scorecard_handles_empty_universe_and_zero_shadow_runs():
    scorecard = build_live_scorecard(
        _diagnostics(
            universe_size=0,
            bars_200=0,
            fundamentals=0,
            earnings=0,
            chunks=0,
            macro_date=None,
            blocked_by={"data_gate": {}, "hard_veto": {}, "checklist": {}, "risk_math": {}, "passed": 0},
        ),
        fundamental_shadow={"run_count": 0, "outcome_counts": {}},
        technical_shadow={"run_count": 0, "decision_change_rate": 0.0},
        critic_shadow={"run_count": 0, "decision_change_rate": 0.0},
        technical_backtest={
            "horizon_trading_days": 20,
            "downgrade": {"sample_size": 0, "mean_forward_return": None},
            "neutral": {"sample_size": 0, "mean_forward_return": None},
            "excluded_insufficient_bars_count": 0,
        },
    )

    markdown = scorecard.as_markdown()
    assert "0/0 | 0.0%" in markdown
    assert "Latest macro date | none" in markdown
    assert f"`critic` | 0/{SHADOW_PROMOTION_TARGET_RUNS} | n/a | n/a | n/a" in markdown
    assert "`technical_would_downgrade` | 0 | n/a" in markdown


def test_redirect_stdout_logs_to_stderr_preserves_stringio_handlers():
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    stdout_handler = logging.StreamHandler(sys.stdout)
    orig_stdout_handler = logging.StreamHandler(sys.__stdout__)
    stringio_buffer = io.StringIO()
    stringio_handler = logging.StreamHandler(stringio_buffer)
    try:
        root.handlers = [stdout_handler, orig_stdout_handler, stringio_handler]
        live_scorecard_script._redirect_stdout_logs_to_stderr()
    finally:
        root.handlers = original_handlers

    assert stdout_handler.stream is sys.stderr
    assert orig_stdout_handler.stream is sys.stderr
    assert stringio_handler.stream is stringio_buffer


@pytest.mark.parametrize("output_flag", ["--json", "--markdown"])
def test_live_scorecard_main_emits_clean_stdout_without_info_logs(monkeypatch, capsys, output_flag):
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.INFO)
    root.handlers = [stdout_handler]
    root.setLevel(logging.INFO)

    monkeypatch.setattr(live_scorecard_script, "get_engine", lambda _url=None: object())
    monkeypatch.setattr(live_scorecard_script, "_load_recent_runs", lambda _engine, *, limit: [])
    monkeypatch.setattr(live_scorecard_script, "_load_steps", lambda _engine, _run_ids: [])
    monkeypatch.setattr(live_scorecard_script, "load_shadow_records", lambda *, engine, limit: [])
    monkeypatch.setattr(live_scorecard_script, "load_bars_by_ticker", lambda _engine, _tickers: {})

    def fake_diagnostics(*, engine):
        logging.getLogger("app.services.universe_diagnostics").info("live_diag_log")
        return _diagnostics()

    monkeypatch.setattr(live_scorecard_script, "build_universe_diagnostics", fake_diagnostics)

    try:
        exit_code = live_scorecard_script.main([output_flag])
    finally:
        root.handlers = original_handlers
        root.setLevel(original_level)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "live_diag_log" not in captured.out
    assert "live_diag_log" in captured.err
    if output_flag == "--json":
        payload = json.loads(captured.out)
        assert payload["universe"]["universe_size"] == 10
    else:
        assert captured.out.startswith("## Live Product Scorecard")


def _technical_shadow_fixtures():
    runs = [
        AgentRun(
            run_id="run-tech-1",
            ticker="NVDA",
            created_at=datetime(2026, 11, 24, tzinfo=timezone.utc),
            total_latency_ms=250.0,
            token_usage={},
            warnings=[],
            entered_agent_layer=True,
            adk_event_count=1,
            observed_agents=["technical_analyst"],
            technical_agent_effect={
                "mode": "shadow",
                "applied_adjustment": -1,
                "decision_changed": True,
                "reason_codes": ["adjustment_applied"],
                "trend_state": "uptrend",
                "momentum_state": "overextended",
            },
        )
    ]
    steps = [
        AgentRunStep(
            run_id="run-tech-1",
            sequence=1,
            agent_name="technical_analyst",
            status="completed",
            tool_calls=[],
            latency_ms=250.0,
            token_usage={
                "prompt_token_count": 100_000,
                "candidates_token_count": 50_000,
                "total_token_count": 150_000,
            },
            retries=0,
        )
    ]
    return runs, steps


def test_live_scorecard_renders_technical_shadow_cost_for_priced_and_unpriced_models(monkeypatch):
    runs, steps = _technical_shadow_fixtures()

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    get_settings.cache_clear()
    try:
        priced_report = build_technical_shadow_report(runs, steps).to_dict()
        priced_scorecard = build_live_scorecard(
            _diagnostics(),
            fundamental_shadow={"run_count": 0, "outcome_counts": {}},
            technical_shadow=priced_report,
            critic_shadow={"run_count": 0, "decision_change_rate": 0.0},
            technical_backtest={
                "horizon_trading_days": 20,
                "downgrade": {"sample_size": 0, "mean_forward_return": None},
                "neutral": {"sample_size": 0, "mean_forward_return": None},
                "excluded_insufficient_bars_count": 0,
            },
        )

        assert priced_report["token_usage"]["estimated_cost_usd"] == pytest.approx(0.03)
        priced_md = priced_scorecard.as_markdown()
        assert f"`technical` | 1/{SHADOW_PROMOTION_TARGET_RUNS} | 100.0% | 250.0 ms | 0.0300 |" in priced_md

        monkeypatch.setenv("GEMINI_MODEL", "unpriced-test-model")
        get_settings.cache_clear()
        unpriced_report = build_technical_shadow_report(runs, steps).to_dict()
        unpriced_scorecard = build_live_scorecard(
            _diagnostics(),
            fundamental_shadow={"run_count": 0, "outcome_counts": {}},
            technical_shadow=unpriced_report,
            critic_shadow={"run_count": 0, "decision_change_rate": 0.0},
            technical_backtest={
                "horizon_trading_days": 20,
                "downgrade": {"sample_size": 0, "mean_forward_return": None},
                "neutral": {"sample_size": 0, "mean_forward_return": None},
                "excluded_insufficient_bars_count": 0,
            },
        )

        assert unpriced_report["token_usage"]["estimated_cost_usd"] is None
        unpriced_md = unpriced_scorecard.as_markdown()
        assert f"`technical` | 1/{SHADOW_PROMOTION_TARGET_RUNS} | 100.0% | 250.0 ms | n/a |" in unpriced_md
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


def test_fundamental_shadow_summary_counts_promotion_outcomes():
    scorecard = build_live_scorecard(
        _diagnostics(),
        fundamental_shadow={
            "run_count": 20,
            "outcome_counts": {"downgrade": 3, "promotion": 2, "unchanged": 15},
        },
        technical_shadow={"run_count": 0},
        critic_shadow={"run_count": 0},
    )
    payload = json.loads(scorecard.as_json())
    assert payload["shadow_agents"][0]["decision_change_rate"] == pytest.approx(5 / 20)
