"""Black-box acceptance tests for Issue #327: Paper-trading sizing equity sync."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlmodel import Session

from agents.orchestration.blackboard import apply_technical_effect_to_response
from app.db.models import EarningsEvent, Fundamental, MacroDaily, PriceBar, Security, TechnicalFeature
from app.main import app, get_analysis_engine
from app.schemas.analyze import AnalyzeResponse
from app.schemas.technicals import TechnicalAgentEffect, TechnicalAgentVersionStamp
from scripts.paper_trading import __main__ as cli_main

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
    for var_name in _PAPER_ENV_VARS:
        monkeypatch.delenv(var_name, raising=False)


def _seed_trade_ready_universe(db_engine) -> None:
    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=204)
    security = Security(
        ticker="NVDA",
        name="NVIDIA Corporation",
        exchange="NASDAQ",
        sector_tag="ai",
        currency="USD",
        is_active=True,
    )
    with Session(db_engine) as session:
        session.add(security)
        session.commit()
        session.refresh(security)
        bars = []
        for idx in range(205):
            bar_date = start_date + timedelta(days=idx)
            close = Decimal("100.00") + (Decimal("0.20") * Decimal(idx))
            bars.append(
                PriceBar(
                    security_id=security.id,
                    bar_date=bar_date,
                    open=close - Decimal("0.30"),
                    high=close + Decimal("0.80"),
                    low=close - Decimal("0.80"),
                    close=close,
                    volume=2_000_000,
                )
            )
        session.add_all(bars)
        session.add(
            TechnicalFeature(
                security_id=security.id,
                as_of_date=today,
                rsi_14=Decimal("55.00"),
                sma_50=Decimal("135.00"),
                sma_200=Decimal("120.00"),
                volume_trend=Decimal("1.25"),
            )
        )
        session.add(
            Fundamental(
                security_id=security.id,
                as_of_date=today - timedelta(days=10),
                revenue_growth=Decimal("0.30"),
                fcf=Decimal("5000000000"),
                debt_to_equity=Decimal("0.30"),
                eps_trend=Decimal("0.20"),
                margins=Decimal("0.28"),
                raw_payload={},
            )
        )
        session.add(
            MacroDaily(
                obs_date=today,
                vix=Decimal("18.00"),
                eur_usd=Decimal("1.1000"),
            )
        )
        session.add(
            EarningsEvent(
                security_id=security.id,
                report_date=today + timedelta(days=30),
                confirmed=True,
            )
        )
        session.commit()


def _trade_payload(
    *,
    ticker: str = "NVDA",
    shares: int = 2,
    account_size_eur: float | None = 10000.0,
    fx_usd_per_eur: float | None = 1.10,
    position_size_eur: float = 200.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ticker": ticker,
        "decision": "trade",
        "time_stop_at": "2026-12-31",
        "entry_range": [100.0, 102.0],
        "stop_loss": 95.0,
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
    equity: str = "100000.00",
    submitted_orders: list[dict[str, Any]] | None = None,
) -> httpx.Response:
    if request.url.path == "/v2/account":
        return httpx.Response(
            200,
            json={
                "account_number": "PA3ISSUE327",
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
                "id": "ord-327-1",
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
    alpaca_equity: str = "100000.00",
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


def test_post_analyze_and_get_screening_surface_account_size_eur(db_engine):
    _seed_trade_ready_universe(db_engine)
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        client = TestClient(app)

        default_analyze = client.post("/analyze", json={"ticker": "NVDA"})
        assert default_analyze.status_code == 200
        default_body = default_analyze.json()
        assert default_body["decision"] == "trade"
        assert default_body["account_size_eur"] == pytest.approx(10000.0)
        assert default_body["shares"] >= 1

        synced_analyze = client.post(
            "/analyze",
            json={
                "ticker": "NVDA",
                "account_size_eur": 90921.49,
                "max_position_size_eur": 22730.37,
            },
        )
        assert synced_analyze.status_code == 200
        synced_body = synced_analyze.json()
        assert synced_body["decision"] == "trade"
        assert synced_body["account_size_eur"] == pytest.approx(90921.49)
        assert synced_body["shares"] > default_body["shares"]
        assert synced_body["position_size_eur"] > default_body["position_size_eur"]

        default_screen = client.get("/screening")
        assert default_screen.status_code == 200
        default_screen_body = default_screen.json()
        assert default_screen_body["account_size_eur"] == pytest.approx(10000.0)

        synced_screen = client.get(
            "/screening",
            params={"account_size_eur": 90921.49, "max_position_size_eur": 22730.37},
        )
        assert synced_screen.status_code == 200
        synced_screen_body = synced_screen.json()
        assert synced_screen_body["account_size_eur"] == pytest.approx(90921.49)
        nvda_item = next(item for item in synced_screen_body["items"] if item["ticker"] == "NVDA")
        assert nvda_item["decision"] == "trade"
        assert nvda_item["shares"] > default_body["shares"]
    finally:
        app.dependency_overrides.clear()


def test_analyze_response_clears_account_size_eur_on_technical_downgrade():
    response = AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        time_stop_at=date(2026, 12, 31),
        entry_range=(100.0, 102.0),
        stop_loss=95.0,
        take_profit=(115.0, 120.0),
        risk_reward=2.6,
        position_size_eur=1800.0,
        shares=18,
        position_size_usd=1980.0,
        fx_usd_per_eur=1.10,
        account_size_eur=90921.49,
        confidence=0.85,
        reasons=[],
        warnings=[],
        engine_version="v1.rules.1",
        trace_id="trace-downgrade",
    )
    effect = TechnicalAgentEffect(
        mode="enforced",
        accepted=True,
        assessment_status="completed",
        overall_signal="negative",
        trend_state="downtrend",
        momentum_state="weakening",
        raw_adjustment=-2,
        applied_adjustment=-2,
        baseline_technical_score=4,
        adjusted_technical_score=2,
        baseline_total_score=9,
        adjusted_total_score=7,
        baseline_decision="trade",
        counterfactual_decision="watchlist",
        final_decision="watchlist",
        decision_changed=True,
        baseline_confidence=0.85,
        final_confidence=0.75,
        versions=TechnicalAgentVersionStamp(
            context_schema_version="1.0",
            assessment_schema_version="1.0",
            prompt_version="technical-analyst.v1",
            model_name="fixture-tech",
            policy_version="1.0",
        ),
    )

    apply_technical_effect_to_response(effect, response)

    assert response.decision == "watchlist"
    assert response.account_size_eur is None
    assert response.shares is None
    assert response.position_size_eur is None
    assert "account_size_eur" not in response.model_dump(mode="json")


def test_cli_ticker_nvda_falls_back_to_response_fx_and_requeries_with_synced_equity(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    analyze_calls: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(404, json={"detail": "macro_daily_not_found"})
        if request.url.path == "/analyze":
            body = json.loads(request.content.decode("utf-8"))
            analyze_calls.append(body)
            if "account_size_eur" in body:
                return httpx.Response(
                    200,
                    json=_trade_payload(
                        ticker="NVDA",
                        shares=18,
                        account_size_eur=body["account_size_eur"],
                        position_size_eur=1650.0,
                    ),
                )
            return httpx.Response(
                200,
                json=_trade_payload(ticker="NVDA", shares=2, account_size_eur=10000.0, position_size_eur=200.0),
            )
        return httpx.Response(404)

    _install_cli_transports(monkeypatch, forseti_handler=forseti_handler, alpaca_equity="100000.00")

    rc = cli_main.main(["--ticker", "NVDA", "--json"])
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert len(analyze_calls) == 2
    assert "account_size_eur" not in analyze_calls[0]
    assert analyze_calls[1]["account_size_eur"] == pytest.approx(90909.09)
    assert analyze_calls[1]["max_position_size_eur"] == pytest.approx(22727.27)
    assert out["results"][0]["plan"]["qty"] == 18


def test_cli_ticker_watch_amd_requeries_only_trade_ticker_when_macro_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    analyze_calls: list[tuple[str, float | None]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(404, json={"detail": "macro_daily_not_found"})
        if request.url.path == "/analyze":
            body = json.loads(request.content.decode("utf-8"))
            ticker = body["ticker"]
            analyze_calls.append((ticker, body.get("account_size_eur")))
            if ticker == "WATCH":
                return httpx.Response(
                    200,
                    json={
                        "ticker": "WATCH",
                        "decision": "watchlist",
                        "confidence": 0.64,
                        "reasons": ["score_below_trade"],
                        "warnings": [],
                        "engine_version": "v1.rules.1",
                        "trace_id": "trace-watch",
                    },
                )
            if "account_size_eur" in body:
                return httpx.Response(
                    200,
                    json=_trade_payload(
                        ticker="AMD",
                        shares=18,
                        account_size_eur=body["account_size_eur"],
                        position_size_eur=1650.0,
                    ),
                )
            return httpx.Response(
                200,
                json=_trade_payload(ticker="AMD", shares=2, account_size_eur=10000.0, position_size_eur=200.0),
            )
        return httpx.Response(404)

    _install_cli_transports(monkeypatch, forseti_handler=forseti_handler, alpaca_equity="100000.00")

    rc = cli_main.main(["--ticker", "WATCH,AMD", "--json"])
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert analyze_calls == [
        ("WATCH", None),
        ("AMD", None),
        ("AMD", pytest.approx(90909.09)),
    ]
    amd_result = next(item for item in out["results"] if item["ticker"] == "AMD")
    assert amd_result["plan"]["qty"] == 18


def test_cli_screening_syncs_equity_and_handles_skip_broker_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    screening_params: list[dict[str, str]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(200, json={"obs_date": "2026-12-21", "vix": 16.0, "eur_usd": 1.10})
        if request.url.path == "/screening":
            params = dict(request.url.params)
            screening_params.append(params)
            return httpx.Response(
                200,
                json={
                    "generated_at": "2026-12-21T07:00:00Z",
                    "engine_version": "v1.rules.1",
                    "universe_size": 1,
                    "analyzed_count": 1,
                    "failed_count": 0,
                    "trade_count": 1,
                    "watchlist_count": 0,
                    "no_trade_count": 0,
                    "account_size_eur": float(params.get("account_size_eur", 10000.0)),
                    "fx_usd_per_eur": 1.10,
                    "items": [
                        {
                            "ticker": "NVDA",
                            "sector_tag": "ai",
                            "status": "ok",
                            "decision": "trade",
                            "entry_range": [100.0, 102.0],
                            "stop_loss": 95.0,
                            "take_profit": [115.0, 120.0],
                            "risk_reward": 2.6,
                            "position_size_eur": 1650.0,
                            "shares": 18,
                            "fx_usd_per_eur": 1.10,
                            "confidence": 0.85,
                            "warnings": [],
                        }
                    ],
                },
            )
        return httpx.Response(404)

    _install_cli_transports(monkeypatch, forseti_handler=forseti_handler, alpaca_equity="100000.00")

    rc_synced = cli_main.main(["--screening", "--risk-percentage", "0.015", "--json"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_synced == 0
    assert screening_params[-1]["account_size_eur"] == "90909.09"
    assert screening_params[-1]["max_position_size_eur"] == "22727.27"
    assert screening_params[-1]["risk_percentage"] == "0.015"

    rc_skipped = cli_main.main(["--screening", "--skip-broker-check", "--json"])
    skipped_out = json.loads(capsys.readouterr().out)
    assert rc_skipped == 0
    assert "account_size_eur" not in screening_params[-1]
    assert any("Equity sync skipped" in note for note in skipped_out["notes"])


def test_cli_input_file_explicit_mismatch_warns_blocks_and_allows_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    input_file = tmp_path / "mismatched_trade.json"
    input_file.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=2, account_size_eur=10000.0, position_size_eur=200.0)),
        encoding="utf-8",
    )
    submitted_orders: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(200, json={"obs_date": "2026-12-21", "vix": 16.0, "eur_usd": 1.10})
        if request.url.path == "/backtests/trade-snapshots":
            return httpx.Response(200, json={"id": "snap-1", "client_order_id": "cid-1", "ticker": "NVDA"})
        return httpx.Response(404)

    _install_cli_transports(
        monkeypatch,
        forseti_handler=forseti_handler,
        alpaca_equity="100000.00",
        submitted_orders=submitted_orders,
    )

    rc_dry = cli_main.main(["--input-file", str(input_file), "--json"])
    dry_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert any("sizing_basis_mismatch" in note for note in dry_out["notes"])
    assert submitted_orders == []

    rc_blocked = cli_main.main(["--input-file", str(input_file), "--execute"])
    blocked_err = capsys.readouterr().err
    assert rc_blocked == 1
    assert submitted_orders == []
    assert "allow-sizing-mismatch" in blocked_err

    rc_override = cli_main.main(["--input-file", str(input_file), "--execute", "--allow-sizing-mismatch", "--json"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_override == 0
    assert len(submitted_orders) == 1


def test_cli_input_file_offline_dry_run_without_forseti_url_does_not_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")

    def failing_forseti_client(*args: Any, **kwargs: Any):
        raise AssertionError("Offline --input-file dry-run without FORSETI_API_BASE_URL must not call ForsetiApiClient.")

    alpaca_transport = httpx.MockTransport(lambda request: _alpaca_handler(request, equity="100000.00"))
    original_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(cli_main, "ForsetiApiClient", failing_forseti_client)
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=alpaca_transport, **kwargs),
    )

    for idx, fx_rate in enumerate((1.10, None)):
        input_file = tmp_path / f"offline_trade_{idx}.json"
        input_file.write_text(
            json.dumps(
                _trade_payload(
                    ticker="NVDA",
                    shares=2,
                    account_size_eur=10000.0,
                    fx_usd_per_eur=fx_rate,
                    position_size_eur=200.0,
                )
            ),
            encoding="utf-8",
        )
        rc = cli_main.main(["--input-file", str(input_file), "--json"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert out["results"][0]["outcome"] == "dry_run"
        if fx_rate is not None:
            assert any("sizing_basis_mismatch" in note for note in out["notes"])


def test_cli_input_file_legacy_payload_without_account_size_eur_warns_but_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    input_file = tmp_path / "legacy_trade.json"
    input_file.write_text(
        json.dumps(_trade_payload(ticker="NVDA", shares=2, account_size_eur=None, position_size_eur=200.0)),
        encoding="utf-8",
    )
    submitted_orders: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/macro/latest":
            return httpx.Response(200, json={"obs_date": "2026-12-21", "vix": 16.0, "eur_usd": 1.10})
        if request.url.path == "/backtests/trade-snapshots":
            return httpx.Response(200, json={"id": "snap-1", "client_order_id": "cid-1", "ticker": "NVDA"})
        return httpx.Response(404)

    _install_cli_transports(
        monkeypatch,
        forseti_handler=forseti_handler,
        alpaca_equity="100000.00",
        submitted_orders=submitted_orders,
    )

    rc_dry = cli_main.main(["--input-file", str(input_file), "--json"])
    dry_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert any(
        "sizing_basis_unverified" in note or "sizing_basis_mismatch_suspected" in note
        for note in dry_out["notes"]
    )
    assert submitted_orders == []

    rc_exec = cli_main.main(["--input-file", str(input_file), "--execute", "--json"])
    _ = json.loads(capsys.readouterr().out)
    assert rc_exec == 0
    assert len(submitted_orders) == 1
