"""Adversarial boundary & regression probes for Issue #327 (Paper-Trading Sizing Equity Sync)."""
from __future__ import annotations

from datetime import date, datetime, timezone
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.schemas.analyze import AnalysisTrace, AnalyzeResponse, TraceStep
from app.schemas.screening import ScreeningItem, ScreeningResponse
from app.trust.invariants import evaluate_agentic_invariants
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.automation import run_screen_and_trade
from scripts.paper_trading.sizing import fetch_account_equity

_PAPER_ENV_VARS = (
    "FORSETI_API_BASE_URL",
    "FORSETI_API_BEARER_TOKEN",
    "FORSETI_API_ID_TOKEN",
    "ALPACA_PAPER_API_KEY",
    "ALPACA_PAPER_API_SECRET",
    "ALPACA_PAPER_BASE_URL",
    "PAPER_MAX_PORTFOLIO_HEAT_PCT",
    "PAPER_MAX_POSITIONS_PER_SECTOR",
    "PAPER_MAX_SECTOR_HEAT_PCT",
    "PAPER_MAX_OPEN_POSITIONS",
    "PAPER_SLOT_RANKING",
    "PAPER_DRAWDOWN_THROTTLE_PCT",
    "PAPER_DRAWDOWN_THROTTLE_USD",
    "PAPER_DRAWDOWN_THROTTLE_MODE",
    "PAPER_DRAWDOWN_RISK_MULTIPLIER",
    "PAPER_UNBRACKETED_STOP_FALLBACK_PCT",
    "PAPER_PHASE1_DRAWDOWN_CAP_EUR",
    "PAPER_EQUITY_HWM_USD",
    "PAPER_EQUITY_HWM_FILE",
    "PAPER_MAX_ANALYZE_CANDIDATES",
)


def _clear_paper_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PAPER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _trade_payload(
    *,
    ticker: str = "NVDA",
    shares: int = 2,
    account_size_eur: float | None = 10000.0,
    fx_usd_per_eur: float | None = 1.10,
    position_size_eur: float = 200.0,
    entry_range: tuple[float, float] = (100.0, 102.0),
    stop_loss: float = 95.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ticker": ticker,
        "decision": "trade",
        "time_stop_at": "2026-12-31",
        "entry_range": list(entry_range),
        "stop_loss": stop_loss,
        "take_profit": [115.0, 120.0],
        "risk_reward": 2.6,
        "position_size_eur": position_size_eur,
        "shares": shares,
        "confidence": 0.85,
        "reasons": ["close_vs_sma50: passed"],
        "warnings": [],
        "engine_version": "v1.rules.1",
        "trace_id": f"trace-{ticker.lower()}",
    }
    if account_size_eur is not None:
        payload["account_size_eur"] = account_size_eur
    if fx_usd_per_eur is not None:
        payload["fx_usd_per_eur"] = fx_usd_per_eur
    return payload


def _alpaca_handler(
    request: httpx.Request,
    *,
    equity: str = "110000.00",
    submitted_orders: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    if request.url.path == "/v2/account":
        return httpx.Response(
            200,
            json={
                "account_number": "PA3CHAL327",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": equity,
                "cash": equity,
                "equity": equity,
                "portfolio_value": equity,
                "trading_blocked": False,
                "account_blocked": False,
            },
        )
    if request.url.path == "/v2/positions":
        return httpx.Response(200, json=[])
    if request.method == "GET" and request.url.path == "/v2/orders":
        return httpx.Response(200, json=[])
    if request.method == "POST" and request.url.path == "/v2/orders":
        body = json.loads(request.content.decode("utf-8"))
        if submitted_orders is not None:
            submitted_orders.append(body)
        return httpx.Response(
            200,
            json={
                "id": f"ord-{len(submitted_orders or [])}",
                "client_order_id": body["client_order_id"],
                "symbol": body["symbol"],
                "status": "accepted",
                "qty": body["qty"],
                "limit_price": body["limit_price"],
                "legs": [{}, {}],
            },
        )
    return httpx.Response(404)


def _install_cli_transports(
    monkeypatch: pytest.MonkeyPatch,
    *,
    forseti_handler,
    alpaca_equity: str = "110000.00",
    submitted_orders: list[dict[str, Any]] | None = None,
) -> None:
    forseti_transport = httpx.MockTransport(forseti_handler)
    alpaca_transport = httpx.MockTransport(
        lambda request: _alpaca_handler(
            request,
            equity=alpaca_equity,
            submitted_orders=submitted_orders,
        )
    )
    original_forseti = cli_main.ForsetiApiClient
    original_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=forseti_transport, **kwargs),
    )
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=alpaca_transport, **kwargs),
    )


def test_multi_ticker_no_trade_then_trade_requeries_only_trade_on_404_macro(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-CHAL-1")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-1")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    analyze_calls: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(404, json={"detail": "missing"})
        if request.url.path == "/analyze":
            body = json.loads(request.content.decode("utf-8"))
            analyze_calls.append(body)
            ticker = body["ticker"]
            if ticker == "DEAD":
                return httpx.Response(
                    200,
                    json={
                        "ticker": "DEAD",
                        "decision": "no_trade",
                        "confidence": 0.25,
                        "reasons": ["score_below_watchlist"],
                        "warnings": [],
                        "engine_version": "v1.rules.1",
                        "trace_id": "trace-dead",
                    },
                )
            if "account_size_eur" in body:
                return httpx.Response(
                    200,
                    json=_trade_payload(
                        ticker=ticker,
                        shares=22,
                        account_size_eur=body["account_size_eur"],
                        position_size_eur=2000.0,
                    ),
                )
            return httpx.Response(
                200,
                json=_trade_payload(ticker=ticker, shares=2, account_size_eur=10000.0, position_size_eur=200.0),
            )
        return httpx.Response(404)

    _install_cli_transports(monkeypatch, forseti_handler=forseti_handler, alpaca_equity="110000.00")

    rc = cli_main.main(["--ticker", "DEAD,NVDA", "--json"])
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert analyze_calls == [
        {"ticker": "DEAD"},
        {"ticker": "NVDA"},
        {"ticker": "NVDA", "account_size_eur": 100000.0, "max_position_size_eur": 25000.0},
    ]
    nvda = next(item for item in out["results"] if item["ticker"] == "NVDA")
    assert nvda["plan"]["qty"] == 22


def test_fx_override_beats_macro_and_non_positive_fx_override_is_safe(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-CHAL-2")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-2")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    macro_calls = 0
    analyze_calls: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        nonlocal macro_calls
        if request.url.path == "/macro/latest":
            macro_calls += 1
            return httpx.Response(200, json={"obs_date": "2026-12-21", "vix": 15.0, "eur_usd": 1.10})
        if request.url.path == "/analyze":
            body = json.loads(request.content.decode("utf-8"))
            analyze_calls.append(body)
            return httpx.Response(
                200,
                json=_trade_payload(
                    ticker="NVDA",
                    shares=16,
                    account_size_eur=body.get("account_size_eur", 10000.0),
                    fx_usd_per_eur=1.10,
                    position_size_eur=1500.0,
                ),
            )
        return httpx.Response(404)

    _install_cli_transports(monkeypatch, forseti_handler=forseti_handler, alpaca_equity="125000.00")

    # 1. Explicit positive override wins over valid /macro/latest FX (no /macro/latest call needed)
    rc_override = cli_main.main(["--ticker", "NVDA", "--fx-usd-per-eur", "1.25", "--json"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_override == 0
    assert macro_calls == 0
    assert analyze_calls == [
        {"ticker": "NVDA", "account_size_eur": 100000.0, "max_position_size_eur": 25000.0}
    ]

    # 2. Non-positive override (0 and negative) is ignored safely without division-by-zero
    for bad_fx in ("0", "-1.10"):
        analyze_calls.clear()
        rc_bad = cli_main.main(["--ticker", "NVDA", "--fx-usd-per-eur", bad_fx, "--json"])
        bad_out = json.loads(capsys.readouterr().out)
        assert rc_bad == 0
        assert any("Ignoring non-positive --fx-usd-per-eur override." in note for note in bad_out["notes"])
        assert all(call.get("account_size_eur", 1.0) > 0 for call in analyze_calls)


def test_screening_broker_get_account_alpaca_api_error_graceful_fallback():
    class _FailingAccountBroker:
        def get_account(self):
            raise AlpacaApiError("broker unreachable at https://secret.a.run.app PKABCDEFGHIJKLMNOP12", status_code=503)

    class _ZeroCandidateForseti:
        def screen_universe(self, **_kwargs):
            return {
                "generated_at": "2026-12-21T07:00:00Z",
                "engine_version": "v1.rules.1",
                "universe_size": 1,
                "analyzed_count": 1,
                "failed_count": 0,
                "trade_count": 0,
                "watchlist_count": 1,
                "no_trade_count": 0,
                "account_size_eur": 10000.0,
                "items": [
                    {
                        "ticker": "LMT",
                        "sector_tag": "defence",
                        "status": "ok",
                        "decision": "watchlist",
                        "warnings": [],
                    }
                ],
            }

        def analyze_ticker(self, *_args, **_kwargs):
            raise AssertionError("Should not analyze when 0 trade candidates")

    notes: list[str] = []
    assert fetch_account_equity(_FailingAccountBroker(), notes) is None
    assert len(notes) == 1
    assert "Equity sync skipped (broker error)" in notes[0]
    assert "https://secret.a.run.app" not in notes[0]
    assert "PKABCDEFGHIJKLMNOP12" not in notes[0]

    report = run_screen_and_trade(
        forseti=_ZeroCandidateForseti(),
        broker=_FailingAccountBroker(),
        execute=False,
    )
    assert report.has_failures is False
    assert any("Equity sync skipped (broker error)" in note for note in report.notes)
    assert not any("https://secret.a.run.app" in note for note in report.notes)


def test_input_file_mismatch_boundary_20_pct_vs_21_pct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-BOUND-1")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-BOUND-1")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    submitted_orders: list[dict[str, Any]] = []
    _install_cli_transports(
        monkeypatch,
        forseti_handler=lambda _req: httpx.Response(404),
        alpaca_equity="110000.00",  # / 1.10 = €100,000.00
        submitted_orders=submitted_orders,
    )

    # Exactly 0.20 relative difference (€80,000 vs €100,000) -> allowed (<= 0.20)
    boundary_ok = tmp_path / "boundary_20.json"
    boundary_ok.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=10, account_size_eur=80000.0, fx_usd_per_eur=1.10)),
        encoding="utf-8",
    )
    rc_ok = cli_main.main(["--input-file", str(boundary_ok), "--execute", "--json"])
    ok_out = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert len(submitted_orders) == 1
    assert not any("sizing_basis_mismatch" in note for note in ok_out["notes"])

    # 0.21 relative difference (€79,000 vs €100,000) -> refused before order submission (> 0.20)
    boundary_fail = tmp_path / "boundary_21.json"
    boundary_fail.write_text(
        json.dumps(_trade_payload(ticker="AMD", shares=10, account_size_eur=79000.0, fx_usd_per_eur=1.10)),
        encoding="utf-8",
    )
    rc_fail = cli_main.main(["--input-file", str(boundary_fail), "--execute"])
    err = capsys.readouterr().err
    assert rc_fail == 1
    assert "sizing_basis_mismatch" in err
    assert len(submitted_orders) == 1


def test_input_file_screening_response_top_level_account_size_and_zero_trade_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-SCR-1")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-SCR-1")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    submitted_orders: list[dict[str, Any]] = []
    _install_cli_transports(
        monkeypatch,
        forseti_handler=lambda _req: httpx.Response(404),
        alpaca_equity="110000.00",
        submitted_orders=submitted_orders,
    )

    # 1. ScreeningResponse with top-level account_size_eur=10000.0 and zero trade items -> does NOT fail --execute
    no_trade_screen = tmp_path / "screen_no_trades.json"
    no_trade_screen.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-21T07:00:00Z",
                "engine_version": "v1.rules.1",
                "universe_size": 2,
                "analyzed_count": 2,
                "failed_count": 0,
                "trade_count": 0,
                "watchlist_count": 1,
                "no_trade_count": 1,
                "account_size_eur": 10000.0,
                "fx_usd_per_eur": 1.10,
                "items": [
                    {"ticker": "LMT", "sector_tag": "defence", "status": "ok", "decision": "watchlist"},
                    {"ticker": "IONQ", "sector_tag": "quantum", "status": "ok", "decision": "no_trade"},
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_zero = cli_main.main(["--input-file", str(no_trade_screen), "--execute", "--json"])
    zero_out = json.loads(capsys.readouterr().out)
    assert rc_zero == 0
    assert submitted_orders == []
    assert not any("sizing_basis_mismatch" in note for note in zero_out["notes"])

    # 2. ScreeningResponse with top-level account_size_eur=10000.0 and a trade item -> blocks --execute
    trade_screen = tmp_path / "screen_with_trade.json"
    trade_screen.write_text(
        json.dumps(
            {
                "generated_at": "2026-12-21T07:00:00Z",
                "engine_version": "v1.rules.1",
                "universe_size": 2,
                "analyzed_count": 2,
                "failed_count": 0,
                "trade_count": 1,
                "watchlist_count": 1,
                "no_trade_count": 0,
                "account_size_eur": 10000.0,
                "fx_usd_per_eur": 1.10,
                "items": [
                    {"ticker": "LMT", "sector_tag": "defence", "status": "ok", "decision": "watchlist"},
                    {
                        "ticker": "NVDA",
                        "sector_tag": "ai",
                        "status": "ok",
                        "decision": "trade",
                        "entry_range": [100.0, 102.0],
                        "stop_loss": 95.0,
                        "take_profit": [115.0, 120.0],
                        "risk_reward": 2.6,
                        "position_size_eur": 200.0,
                        "shares": 2,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rc_block = cli_main.main(["--input-file", str(trade_screen), "--execute"])
    err = capsys.readouterr().err
    assert rc_block == 1
    assert "sizing_basis_mismatch" in err
    assert submitted_orders == []


def test_input_file_stdin_mismatch_refuses_before_broker_submission(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-STDIN-1")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-STDIN-1")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    submitted_orders: list[dict[str, Any]] = []
    _install_cli_transports(
        monkeypatch,
        forseti_handler=lambda _req: httpx.Response(404),
        alpaca_equity="110000.00",
        submitted_orders=submitted_orders,
    )
    stdin_payload = json.dumps(_trade_payload(ticker="NVDA", shares=2, account_size_eur=10000.0, fx_usd_per_eur=1.10))
    monkeypatch.setattr(cli_main.sys, "stdin", io.StringIO(stdin_payload))

    rc = cli_main.main(["--input-file", "-", "--execute"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "sizing_basis_mismatch" in err
    assert submitted_orders == []


def test_legacy_input_file_without_account_size_missing_fx_and_risk_extremes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-LEG-1")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-LEG-1")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    _install_cli_transports(
        monkeypatch,
        forseti_handler=lambda _req: httpx.Response(404),
        alpaca_equity="110000.00",
    )

    # 1. Missing FX completely -> sizing_basis_unverified missing FX rate
    no_fx = tmp_path / "legacy_no_fx.json"
    no_fx.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=2, account_size_eur=None, fx_usd_per_eur=None)),
        encoding="utf-8",
    )
    rc_no_fx = cli_main.main(["--input-file", str(no_fx), "--json"])
    out_no_fx = json.loads(capsys.readouterr().out)
    assert rc_no_fx == 0
    assert any("sizing_basis_unverified: missing FX rate" in note for note in out_no_fx["notes"])

    # 2. Small implied risk (€12.73 vs €1000 budget) -> sizing_basis_mismatch_suspected
    small_risk = tmp_path / "legacy_small.json"
    small_risk.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=2, account_size_eur=None, fx_usd_per_eur=1.10)),
        encoding="utf-8",
    )
    rc_small = cli_main.main(["--input-file", str(small_risk), "--json"])
    out_small = json.loads(capsys.readouterr().out)
    assert rc_small == 0
    assert any("sizing_basis_mismatch_suspected" in note for note in out_small["notes"])

    # 3. Large implied risk (€1590.91 vs €1000 budget) -> sizing_basis_mismatch_suspected
    large_risk = tmp_path / "legacy_large.json"
    large_risk.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=250, account_size_eur=None, fx_usd_per_eur=1.10)),
        encoding="utf-8",
    )
    rc_large = cli_main.main(["--input-file", str(large_risk), "--json"])
    out_large = json.loads(capsys.readouterr().out)
    assert rc_large == 0
    assert any("sizing_basis_mismatch_suspected" in note for note in out_large["notes"])


def test_response_serialization_and_invariants_account_size_eur():
    watchlist = AnalyzeResponse(
        ticker="LMT",
        decision="watchlist",
        confidence=0.64,
        reasons=[],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id="trace-w",
        account_size_eur=None,
    )
    assert "account_size_eur" not in watchlist.model_dump(mode="json")

    trade = AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        entry_range=(100.0, 102.0),
        stop_loss=95.0,
        take_profit=(115.0, 120.0),
        risk_reward=2.6,
        position_size_eur=1000.0,
        shares=10,
        position_size_usd=1020.0,
        fx_usd_per_eur=1.10,
        account_size_eur=50000.0,
        confidence=0.85,
        reasons=[],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id="trace-t",
        time_stop_at=date(2026, 12, 31),
    )
    assert trade.model_dump(mode="json")["account_size_eur"] == 50000.0

    screen = ScreeningResponse(
        generated_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
        engine_version="v1.rules.1",
        universe_size=1,
        analyzed_count=1,
        failed_count=0,
        trade_count=1,
        watchlist_count=0,
        no_trade_count=0,
        items=[ScreeningItem(ticker="NVDA", sector_tag="ai", status="ok", decision="trade")],
        account_size_eur=50000.0,
    )
    assert screen.model_dump(mode="json")["account_size_eur"] == 50000.0

    trace = AnalysisTrace(
        run_id="run-1",
        ticker="NVDA",
        steps=[
            TraceStep(sequence=1, agent_name="fundamental_analyst", status="completed"),
            TraceStep(sequence=2, agent_name="technical_analyst", status="completed"),
            TraceStep(sequence=3, agent_name="decision_synthesizer", status="completed"),
            TraceStep(sequence=4, agent_name="critic_guardrail", status="skipped", output={"reason": "critic_mode_off"}),
        ],
    )
    assert evaluate_agentic_invariants(
        deterministic_response=trade,
        agentic_response=trade.model_copy(deep=True),
        trace=trace,
        allowed_skip_reasons={"critic_guardrail": {"critic_mode_off"}},
    ) == []

    mismatched_agentic = trade.model_copy(update={"account_size_eur": 10000.0})
    violations = evaluate_agentic_invariants(
        deterministic_response=trade,
        agentic_response=mismatched_agentic,
        trace=trace,
        allowed_skip_reasons={"critic_guardrail": {"critic_mode_off"}},
    )
    assert any(
        v.code == "risk_field_mismatch" and v.details.get("field_name") == "account_size_eur"
        for v in violations
    )
