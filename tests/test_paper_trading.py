"""Offline unit and CLI tests for scripts.paper_trading (no live network calls)."""
from __future__ import annotations

import ast
import inspect
import io
import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from scripts.paper_trading import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    BracketOrderPlan,
    CriticSummary,
    ForsetiApiClient,
    ForsetiApiError,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SignalParseError,
    SkippedSignal,
    SubmittedOrder,
    TradeBacktestSnapshotSummary,
    UnsafeBrokerUrlError,
    build_order_plan,
    extract_screening_summary,
    parse_forseti_payload,
    redact_public_text,
    render_auto_markdown,
    run_screen_and_trade,
    sanitize_snapshot_payload,
    validate_paper_base_url,
)
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.models import (
    PortfolioRiskConfig,
    PortfolioRiskSnapshot,
    SectorRiskSummary,
)
from scripts.paper_trading.planner import MAX_CLIENT_ORDER_ID_LENGTH, compute_whole_shares
from scripts.paper_trading.runner import execute_signals, render_account_status, render_execution_report


def _sample_trade_response(
    *,
    ticker: str = "NVDA",
    entry_range: list[float] | None = None,
    stop_loss: float = 112.0,
    take_profit: list[float] | None = None,
    position_size_eur: float = 868.0,
    trace_id: str = "trace-nvda-001",
    time_stop_at: str | None = "2026-11-02",
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "trade",
        "time_stop_at": time_stop_at,
        "entry_range": entry_range or [120.0, 124.0],
        "stop_loss": stop_loss,
        "take_profit": take_profit or [145.0, 152.0],
        "risk_reward": 2.08,
        "position_size_eur": position_size_eur,
        "confidence": 0.82,
        "reasons": ["revenue_growth: strong"],
        "warnings": ["no_earnings_data"],
        "engine_version": "v1.rules.0",
        "trace_id": trace_id,
    }


def _sample_screening_response() -> dict[str, Any]:
    return {
        "generated_at": "2026-09-08T12:00:00Z",
        "engine_version": "v1.rules.0",
        "universe_size": 4,
        "analyzed_count": 3,
        "failed_count": 1,
        "trade_count": 1,
        "watchlist_count": 1,
        "no_trade_count": 1,
        "items": [
            {
                "ticker": "NVDA",
                "sector_tag": "ai",
                "status": "ok",
                "decision": "trade",
                "entry_range": [120.0, 124.0],
                "stop_loss": 112.0,
                "take_profit": [145.0, 152.0],
                "risk_reward": 2.08,
                "position_size_eur": 868.0,
                "confidence": 0.82,
                "warnings": [],
            },
            {
                "ticker": "OKLO",
                "sector_tag": "nuclear",
                "status": "ok",
                "decision": "watchlist",
                "confidence": 0.55,
                "warnings": [],
            },
            {
                "ticker": "LMT",
                "sector_tag": "defence",
                "status": "ok",
                "decision": "no_trade",
                "confidence": 0.25,
                "warnings": [],
            },
            {
                "ticker": "ERRX",
                "sector_tag": "space",
                "status": "error",
                "error": "database timeout",
            },
        ],
    }


class FakeBroker:
    """In-memory PaperBroker stub for deterministic orchestrator testing."""

    def __init__(
        self,
        *,
        buying_power: str = "100000.00",
        equity: str | None = None,
        portfolio_value: str | None = None,
        last_equity: str | None = None,
        status: str = "ACTIVE",
        trading_blocked: bool = False,
        account_blocked: bool = False,
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
        fail_symbols: set[str] | None = None,
    ) -> None:
        resolved_equity = Decimal(equity) if equity is not None else Decimal(buying_power)
        resolved_pv = Decimal(portfolio_value) if portfolio_value is not None else resolved_equity
        self.account = PaperAccount(
            account_number="PA3PAPER001",
            status=status,
            currency="USD",
            buying_power=Decimal(buying_power),
            cash=Decimal(buying_power),
            equity=resolved_equity,
            portfolio_value=resolved_pv,
            last_equity=Decimal(last_equity) if last_equity is not None else None,
            trading_blocked=trading_blocked,
            account_blocked=account_blocked,
        )
        self.positions = positions or []
        self.orders = orders or []
        self.fail_symbols = fail_symbols or set()
        self.submitted_plans: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
        return self.account

    def list_open_positions(self) -> list[PaperPosition]:
        return list(self.positions)

    def list_open_orders(self) -> list[PaperOrder]:
        return list(self.orders)

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        if plan.symbol in self.fail_symbols:
            raise AlpacaApiError(f"rejected {plan.symbol}", status_code=422, error_code=42210000)
        self.submitted_plans.append(plan)
        return SubmittedOrder(
            order_id=f"ord-{len(self.submitted_plans)}",
            client_order_id=plan.client_order_id,
            symbol=plan.symbol,
            status="accepted",
            qty=str(plan.qty),
            limit_price=f"{plan.limit_price:.2f}",
            leg_count=2,
        )


def test_parse_analyze_response_and_build_bracket_order_plan():
    signals = parse_forseti_payload(_sample_trade_response())
    assert len(signals) == 1

    plan = build_order_plan(signals[0])
    assert isinstance(plan, BracketOrderPlan)
    assert plan.symbol == "NVDA"
    assert plan.qty == 7
    assert plan.limit_price == Decimal("124.00")
    assert plan.stop_loss_price == Decimal("112.00")
    assert plan.take_profit_price == Decimal("145.00")
    assert plan.take_profit_2 == Decimal("152.00")
    assert plan.time_stop_at == date(2026, 11, 2)
    assert plan.estimated_notional_usd == Decimal("868.00")

    payload = plan.to_alpaca_payload()
    assert payload == {
        "symbol": "NVDA",
        "qty": "7",
        "side": "buy",
        "type": "limit",
        "limit_price": "124.00",
        "time_in_force": "gtc",
        "order_class": "bracket",
        "client_order_id": "forseti-nvda-trace-nvda-001",
        "take_profit": {"limit_price": "145.00"},
        "stop_loss": {"stop_price": "112.00"},
    }
    assert "time_stop_at" not in payload
    assert "expire" not in json.dumps(payload)


def test_parse_screening_payload_and_list_payload():
    screening_signals = parse_forseti_payload(_sample_screening_response())
    assert [signal.ticker for signal in screening_signals] == ["NVDA", "OKLO", "LMT", "ERRX"]
    assert screening_signals[0].generated_at == "2026-09-08T12:00:00Z"
    assert screening_signals[3].status == "error"

    list_signals = parse_forseti_payload([_sample_trade_response(ticker="AMD")])
    assert len(list_signals) == 1
    assert list_signals[0].ticker == "AMD"


@pytest.mark.parametrize(
    "bad_payload",
    [
        [],
        "not-an-object",
        {"items": "not-a-list"},
        {"decision": "trade"},
        {"ticker": "BAD TICKER!", "decision": "trade"},
        {"ticker": "NVDA", "decision": "buy"},
        {"ticker": "NVDA", "status": "weird", "decision": "trade"},
        {"ticker": "NVDA", "decision": "trade", "entry_range": [100.0]},
        {"ticker": "NVDA", "decision": "trade", "stop_loss": True},
        {"ticker": "NVDA", "decision": "trade", "stop_loss": float("nan")},
        {"ticker": "NVDA", "decision": "trade", "time_stop_at": "not-a-date"},
        {"ticker": "NVDA", "decision": "trade", "warnings": "not-a-list"},
    ],
)
def test_parse_rejects_malformed_forseti_payloads(bad_payload: Any):
    with pytest.raises(SignalParseError):
        parse_forseti_payload(bad_payload)


def test_build_order_plan_skips_non_trade_and_screening_errors():
    signals = parse_forseti_payload(_sample_screening_response())
    plans = [build_order_plan(signal) for signal in signals]

    assert isinstance(plans[0], BracketOrderPlan)
    assert plans[0].client_order_id.startswith("forseti-nvda-screen-")

    assert isinstance(plans[1], SkippedSignal)
    assert plans[1].reason == "decision_watchlist"
    assert plans[1].is_error is False

    assert isinstance(plans[2], SkippedSignal)
    assert plans[2].reason == "decision_no_trade"
    assert plans[2].is_error is False

    assert isinstance(plans[3], SkippedSignal)
    assert plans[3].reason == "screening_error"
    assert plans[3].is_error is True


@pytest.mark.parametrize(
    ("overrides", "expected_reason"),
    [
        ({"stop_loss": None}, "incomplete_trade_levels"),
        ({"entry_range": [125.0, 120.0]}, "invalid_bracket_geometry"),
        ({"stop_loss": 124.0}, "invalid_bracket_geometry"),
        ({"stop_loss": 123.995}, "invalid_bracket_geometry"),
        ({"take_profit": [124.0, 150.0]}, "invalid_bracket_geometry"),
        ({"take_profit": [124.004, 150.0]}, "invalid_bracket_geometry"),
        ({"position_size_eur": 100.0}, "computed_shares_zero"),
    ],
)
def test_build_order_plan_validates_bracket_geometry_and_shares(
    overrides: dict[str, Any],
    expected_reason: str,
):
    raw = _sample_trade_response()
    raw.update(overrides)
    signal = parse_forseti_payload(raw)[0]

    result = build_order_plan(signal)
    assert isinstance(result, SkippedSignal)
    assert result.reason == expected_reason
    assert result.is_error is True


def test_compute_whole_shares_floors_safely_and_matches_risk_engine_math():
    assert compute_whole_shares(Decimal("868.00"), Decimal("124.00")) == 7
    assert compute_whole_shares(Decimal("999.99"), Decimal("124.00")) == 8
    assert compute_whole_shares(Decimal("123.99"), Decimal("124.00")) == 0
    assert compute_whole_shares(Decimal("-10.00"), Decimal("124.00")) == 0


def test_validate_paper_base_url_blocks_live_and_untrusted_hosts():
    assert validate_paper_base_url("https://paper-api.alpaca.markets/") == ALPACA_PAPER_BASE_URL
    assert validate_paper_base_url("https://paper-api.alpaca.markets/v2") == ALPACA_PAPER_BASE_URL
    assert validate_paper_base_url("https://paper-api.alpaca.markets/v2/") == ALPACA_PAPER_BASE_URL

    with pytest.raises(UnsafeBrokerUrlError, match="Refusing live Alpaca endpoint"):
        validate_paper_base_url("https://api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError, match="Refusing live Alpaca endpoint"):
        validate_paper_base_url("https://api.alpaca.markets/v2")

    for bad_url in (
        "http://paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets/v1",
        "https://example.com",
    ):
        with pytest.raises(UnsafeBrokerUrlError):
            validate_paper_base_url(bad_url)


def test_credentials_repr_redacts_secrets():
    creds = AlpacaCredentials(api_key="PK-SUPER-SECRET-KEY", api_secret="SECRET-VALUE-999")
    rendered = repr(creds)
    assert "PK-SUPER-SECRET-KEY" not in rendered
    assert "SECRET-VALUE-999" not in rendered


def test_forseti_api_client_analyze_and_screening_with_mock_transport():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/analyze":
            return httpx.Response(200, json=_sample_trade_response(ticker="NVDA"))
        if request.url.path == "/screening":
            return httpx.Response(200, json=_sample_screening_response())
        return httpx.Response(404, json={"detail": "ticker_not_found: ZZZZ"})

    transport = httpx.MockTransport(handler)
    with ForsetiApiClient(
        "http://forseti.local:8000",
        bearer_token="bearer-secret-token",
        transport=transport,
    ) as client:
        analyzed = client.analyze_ticker("NVDA", pipeline="linear")
        screened = client.screen_universe()

    assert analyzed["ticker"] == "NVDA"
    assert screened["trade_count"] == 1
    assert captured_requests[0].headers["Authorization"] == "Bearer bearer-secret-token"
    assert captured_requests[0].url.params["pipeline"] == "linear"

    with ForsetiApiClient("http://forseti.local:8000", transport=httpx.MockTransport(
        lambda req: httpx.Response(404, json={"detail": "ticker_not_found: ZZZZ"})
    )) as client:
        with pytest.raises(ForsetiApiError, match="HTTP 404: ticker_not_found: ZZZZ"):
            client.analyze_ticker("ZZZZ")


def test_alpaca_paper_client_endpoints_and_error_handling():
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["APCA-API-KEY-ID"] == "PK-TEST-KEY"
        assert request.headers["APCA-API-SECRET-KEY"] == "SECRET-TEST-VAL"
        if request.method == "GET" and request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3TEST",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "100000.00",
                "cash": "100000.00",
                "equity": "100000.00",
                "portfolio_value": "100000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.method == "GET" and request.url.path == "/v2/positions":
            return httpx.Response(200, json=[{
                "symbol": "MSFT",
                "qty": "5",
                "side": "long",
                "avg_entry_price": "400.00",
                "current_price": "410.00",
                "market_value": "2050.00",
                "unrealized_pl": "50.00",
            }])
        if request.method == "GET" and request.url.path == "/v2/orders":
            return httpx.Response(200, json=[{
                "id": "ord-open-1",
                "client_order_id": "forseti-amd-1",
                "symbol": "AMD",
                "side": "buy",
                "type": "limit",
                "qty": "4",
                "status": "new",
                "time_in_force": "gtc",
                "limit_price": "150.00",
                "stop_price": None,
            }])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            return httpx.Response(200, json={
                "id": "ord-created-1",
                "client_order_id": body["client_order_id"],
                "symbol": body["symbol"],
                "status": "accepted",
                "qty": body["qty"],
                "limit_price": body["limit_price"],
                "legs": [{"id": "leg-tp"}, {"id": "leg-sl"}],
            })
        return httpx.Response(422, json={"code": 42210000, "message": "invalid bracket"})

    creds = AlpacaCredentials(api_key="PK-TEST-KEY", api_secret="SECRET-TEST-VAL")
    plan = build_order_plan(parse_forseti_payload(_sample_trade_response())[0])
    assert isinstance(plan, BracketOrderPlan)

    with AlpacaPaperClient(creds, transport=httpx.MockTransport(handler)) as client:
        account = client.get_account()
        positions = client.list_open_positions()
        orders = client.list_open_orders()
        submitted = client.submit_bracket_order(plan)

    assert account.account_number == "PA3TEST"
    assert account.buying_power == Decimal("100000.00")
    assert [position.symbol for position in positions] == ["MSFT"]
    assert [order.symbol for order in orders] == ["AMD"]
    assert submitted.order_id == "ord-created-1"
    assert submitted.leg_count == 2
    assert captured_payloads[0]["order_class"] == "bracket"

    status_text = render_account_status(account, positions, orders)
    assert "PA3TEST" not in status_text
    assert "ACTIVE" in status_text
    assert "MSFT" in status_text
    assert "AMD" in status_text

    error_transport = httpx.MockTransport(
        lambda req: httpx.Response(422, json={"code": 42210000, "message": "stop_price invalid"})
    )
    with AlpacaPaperClient(creds, transport=error_transport) as client:
        with pytest.raises(AlpacaApiError) as exc_info:
            client.submit_bracket_order(plan)
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == 42210000
    assert "PK-TEST-KEY" not in str(exc_info.value)
    assert "SECRET-TEST-VAL" not in str(exc_info.value)


def test_execute_signals_dry_run_skips_duplicates_and_never_submits():
    existing_position = PaperPosition(
        symbol="NVDA",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("120.00"),
        current_price=Decimal("125.00"),
        market_value=Decimal("625.00"),
        unrealized_pl=Decimal("25.00"),
    )
    existing_order = PaperOrder(
        order_id="ord-1",
        client_order_id="forseti-amd-1",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="3",
        status="new",
        time_in_force="gtc",
        limit_price="150.00",
    )
    broker = FakeBroker(positions=[existing_position], orders=[existing_order])
    lmt_trade = _sample_trade_response(
        ticker="LMT",
        entry_range=[400.0, 410.0],
        stop_loss=380.0,
        take_profit=[470.0, 490.0],
        position_size_eur=820.0,
    )
    signals = parse_forseti_payload([
        _sample_trade_response(ticker="NVDA"),
        _sample_trade_response(ticker="AMD"),
        lmt_trade,
        lmt_trade,
    ])

    report = execute_signals(signals, broker=broker, execute=False)

    assert report.mode == "dry_run"
    assert report.broker_checked is True
    assert broker.submitted_plans == []
    assert [(item.ticker, item.outcome, item.reason) for item in report.results] == [
        ("NVDA", "skipped", "already_open_position"),
        ("AMD", "skipped", "already_open_order"),
        ("LMT", "dry_run", "ready_to_submit"),
        ("LMT", "skipped", "duplicate_in_batch"),
    ]
    rendered = render_execution_report(report)
    assert "Dry-run only" in rendered
    assert "time_stop_at, not broker GTD" in rendered


def test_execute_signals_submits_tracks_buying_power_and_isolates_failures():
    broker = FakeBroker(buying_power="1500.00", fail_symbols={"FAIL"})
    signals = parse_forseti_payload([
        _sample_trade_response(ticker="NVDA", position_size_eur=868.0),
        _sample_trade_response(ticker="FAIL", position_size_eur=248.0),
        _sample_trade_response(ticker="BIG", position_size_eur=868.0),
    ])

    report = execute_signals(signals, broker=broker, execute=True, time_in_force="day")

    assert report.mode == "execute"
    assert report.has_failures is True
    assert [plan.symbol for plan in broker.submitted_plans] == ["NVDA"]
    assert broker.submitted_plans[0].time_in_force == "day"
    assert [(item.ticker, item.outcome, item.reason) for item in report.results] == [
        ("NVDA", "submitted", "order_submitted"),
        ("FAIL", "failed", "broker_order_rejected"),
        ("BIG", "rejected", "insufficient_buying_power"),
    ]


def test_execute_signals_rejects_missing_broker_or_blocked_account():
    signals = parse_forseti_payload(_sample_trade_response())

    with pytest.raises(ValueError, match="ALPACA_PAPER_API_KEY"):
        execute_signals(signals, broker=None, execute=True)

    blocked_broker = FakeBroker(trading_blocked=True)
    with pytest.raises(AlpacaApiError, match="blocked"):
        execute_signals(signals, broker=blocked_broker, execute=True)


def test_execute_signals_allow_duplicate_assigns_unique_client_order_ids():
    existing_position = PaperPosition(
        symbol="NVDA",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("120.00"),
        current_price=Decimal("125.00"),
        market_value=Decimal("625.00"),
        unrealized_pl=Decimal("25.00"),
    )
    broker = FakeBroker(positions=[existing_position])
    signals = parse_forseti_payload([_sample_trade_response(), _sample_trade_response()])

    report = execute_signals(
        signals,
        broker=broker,
        execute=True,
        allow_duplicate=True,
        duplicate_suffix="dup-test",
    )

    assert len(broker.submitted_plans) == 2
    assert broker.submitted_plans[0].client_order_id == "forseti-nvda-trace-nvda-001-dup-test-1"
    assert broker.submitted_plans[1].client_order_id == "forseti-nvda-trace-nvda-001-dup-test-2"
    assert report.has_failures is False


def test_cli_dry_run_from_input_file_and_stdin_without_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.delenv("ALPACA_PAPER_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_API_SECRET", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_BASE_URL", raising=False)
    response_file = tmp_path / "analyze.json"
    response_file.write_text(json.dumps(_sample_trade_response()), encoding="utf-8")

    exit_code = cli_main.main(["--input-file", str(response_file), "--json"])
    assert exit_code == 0

    output = json.loads(capsys.readouterr().out)
    assert output["mode"] == "dry_run"
    assert output["broker_checked"] is False
    assert output["summary"]["dry_run"] == 1
    assert output["results"][0]["plan"]["alpaca_payload"]["limit_price"] == "124.00"

    monkeypatch.setattr(cli_main.sys, "stdin", io.StringIO(json.dumps(_sample_screening_response())))
    stdin_exit = cli_main.main(["--input-file", "-"])
    assert stdin_exit == 0
    stdin_out = capsys.readouterr().out
    assert "[DRY_RUN] NVDA" in stdin_out
    assert "[SKIPPED] OKLO (decision_watchlist)" in stdin_out


def test_cli_ticker_execute_and_status_with_mocked_clients(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-NEVER-PRINT-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "NEVER-PRINT-SECRET")
    monkeypatch.setenv("FORSETI_API_BEARER_TOKEN", "NEVER-PRINT-BEARER")

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/analyze":
            payload = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json=_sample_trade_response(ticker=payload["ticker"]))
        if request.method == "GET" and request.url.path == "/universe":
            return httpx.Response(
                200,
                json={"universe_size": 1, "items": [{"ticker": "NVDA", "sector_tag": "ai"}]},
            )
        return httpx.Response(404)

    forseti_transport = httpx.MockTransport(forseti_handler)
    alpaca_orders: list[dict[str, Any]] = []

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3CLI",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "50000.00",
                "cash": "50000.00",
                "equity": "50000.00",
                "portfolio_value": "50000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path == "/v2/positions":
            return httpx.Response(200, json=[])
        if request.method == "GET" and request.url.path == "/v2/orders":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            alpaca_orders.append(body)
            return httpx.Response(200, json={
                "id": "ord-cli-1",
                "client_order_id": body["client_order_id"],
                "symbol": body["symbol"],
                "status": "accepted",
                "qty": body["qty"],
                "limit_price": body["limit_price"],
                "legs": [{}, {}],
            })
        return httpx.Response(404)

    alpaca_transport = httpx.MockTransport(alpaca_handler)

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

    exit_code = cli_main.main(["--ticker", "NVDA", "--execute"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert len(alpaca_orders) == 1
    assert alpaca_orders[0]["symbol"] == "NVDA"
    assert "TradingView" in captured.out
    for secret in ("PK-NEVER-PRINT-KEY", "NEVER-PRINT-SECRET", "NEVER-PRINT-BEARER"):
        assert secret not in captured.out
        assert secret not in captured.err

    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)
    status_exit = cli_main.main(["--status", "--json"])
    status_captured = capsys.readouterr()
    assert status_exit == 0
    status_json = json.loads(status_captured.out)
    assert "account_number" not in status_json["account"]
    assert "PA3CLI" not in status_captured.out
    assert status_json["account"]["status"] == "ACTIVE"
    assert "portfolio_risk" in status_json
    assert "PA3CLI" not in json.dumps(status_json["portfolio_risk"])
    assert "attribution" in status_json
    assert "PK-NEVER-PRINT-KEY" not in status_captured.out


def test_cli_rejects_live_alpaca_url_and_missing_execute_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.delenv("ALPACA_PAPER_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_API_SECRET", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_BASE_URL", raising=False)
    response_file = tmp_path / "analyze.json"
    response_file.write_text(json.dumps(_sample_trade_response()), encoding="utf-8")

    live_exit = cli_main.main([
        "--input-file", str(response_file),
        "--alpaca-url", "https://api.alpaca.markets",
    ])
    assert live_exit == 1
    assert "Refusing live Alpaca endpoint" in capsys.readouterr().err

    creds_exit = cli_main.main(["--input-file", str(response_file), "--execute"])
    assert creds_exit == 1
    assert "ALPACA_PAPER_API_KEY" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Two-stage automated workflow, Critic gate, XNYS gate, redaction & ops.yml
# ---------------------------------------------------------------------------


class FakeForsetiReader:
    """In-memory ForsetiReader stub for deterministic two-stage workflow tests."""

    def __init__(
        self,
        *,
        screening_payload: dict[str, Any],
        analyze_by_ticker: dict[str, dict[str, Any] | Exception] | None = None,
        macro_snapshot: Any = None,
        snapshot_items: list[dict[str, Any]] | None = None,
    ) -> None:
        self.screening_payload = screening_payload
        self.analyze_by_ticker = analyze_by_ticker or {}
        self.macro_snapshot = macro_snapshot
        self.snapshot_items = list(snapshot_items or [])
        self.screen_calls: list[bool] = []
        self.screen_sizing_calls: list[dict[str, float | None]] = []
        self.analyze_calls: list[tuple[str, str | None, bool]] = []
        self.analyze_sizing_calls: list[dict[str, float | None]] = []

    def get_latest_macro(self) -> Any:
        if isinstance(self.macro_snapshot, Exception):
            raise self.macro_snapshot
        return self.macro_snapshot

    def list_trade_snapshot_items(
        self,
        *,
        account_mode: str = "paper",
        ticker: str | None = None,
        client_order_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return list(self.snapshot_items)

    def screen_universe(
        self,
        *,
        verbose: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]:
        self.screen_calls.append(verbose)
        self.screen_sizing_calls.append(
            {
                "account_size_eur": account_size_eur,
                "risk_percentage": risk_percentage,
                "max_position_size_eur": max_position_size_eur,
            }
        )
        return self.screening_payload

    def analyze_ticker(
        self,
        ticker: str,
        *,
        pipeline: str | None = None,
        include_trace: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]:
        self.analyze_calls.append((ticker, pipeline, include_trace))
        self.analyze_sizing_calls.append(
            {
                "account_size_eur": account_size_eur,
                "risk_percentage": risk_percentage,
                "max_position_size_eur": max_position_size_eur,
            }
        )
        outcome = self.analyze_by_ticker[ticker]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _screening_payload_multi() -> dict[str, Any]:
    return {
        "generated_at": "2026-12-09T00:15:00Z",
        "engine_version": "v1.rules.0",
        "items": [
            {
                "ticker": "CLEAN",
                "sector_tag": "ai",
                "status": "ok",
                "decision": "trade",
                "checklist_score": 10,
                "entry_range": [100.0, 102.0],
                "stop_loss": 92.0,
                "take_profit": [128.0, 120.0],
                "risk_reward": 2.6,
                "position_size_eur": 510.0,
                "confidence": 0.91,
                "warnings": [],
            },
            {
                "ticker": "PENAL",
                "sector_tag": "ai",
                "status": "ok",
                "decision": "trade",
                "checklist_score": 9,
                "entry_range": [200.0, 204.0],
                "stop_loss": 185.0,
                "take_profit": [250.0, 240.0],
                "risk_reward": 2.4,
                "position_size_eur": 612.0,
                "confidence": 0.82,
                "warnings": [],
            },
            {
                "ticker": "DOWN",
                "sector_tag": "robotics",
                "status": "ok",
                "decision": "trade",
                "checklist_score": 8,
                "entry_range": [50.0, 51.0],
                "stop_loss": 45.0,
                "take_profit": [65.0, 62.0],
                "risk_reward": 2.2,
                "position_size_eur": 255.0,
                "confidence": 0.73,
                "warnings": [],
            },
            {
                "ticker": "PLTR",
                "sector_tag": "ai",
                "status": "ok",
                "decision": "watchlist",
                "checklist_score": 9,
                "debug_reason": "risk_math/risk_reward_below_min: risk_reward: 0.98 < 1.50 min",
                "confidence": 0.82,
                "warnings": [],
            },
            {
                "ticker": "IBM",
                "sector_tag": "quantum",
                "status": "ok",
                "decision": "watchlist",
                "checklist_score": 6,
                "debug_reason": "checklist/score_below_trade: score 6/11",
                "confidence": 0.55,
                "warnings": [],
            },
            {
                "ticker": "LMT",
                "sector_tag": "defence",
                "status": "ok",
                "decision": "no_trade",
                "checklist_score": 4,
                "confidence": 0.36,
                "warnings": [],
            },
        ],
    }


def test_critic_summary_blocks_on_penalty_revision_or_downgrade_proposal():
    clean = CriticSummary(status="completed", verdict="accept", applied_confidence_penalty=Decimal("0"))
    assert not clean.blocks_auto_execute
    assert clean.describe() == "verdict=accept"

    penalized = CriticSummary(
        status="completed",
        verdict="revise",
        applied_confidence_penalty=Decimal("0.20"),
        proposed_decision="watchlist",
    )
    assert penalized.blocks_auto_execute
    assert "penalty=-0.2" in penalized.describe()
    assert "proposed=watchlist" in penalized.describe()

    noisy_float_penalty = CriticSummary(
        status="completed",
        verdict="revise",
        applied_confidence_penalty=Decimal(str(0.15000000000000002)),
        proposed_decision="watchlist",
    )
    assert "penalty=-0.15" in noisy_float_penalty.describe()
    assert "0.150000000" not in noisy_float_penalty.describe()

    soft_accept = CriticSummary(
        status="completed",
        verdict="accept",
        applied_confidence_penalty=Decimal("0.05"),
        decision_changed=False,
        proposed_decision="trade",
    )
    assert not soft_accept.blocks_auto_execute
    assert soft_accept.describe() == "verdict=accept, penalty=-0.05"


@pytest.mark.parametrize(
    ("verdict", "penalty", "decision_changed", "proposed_decision", "expected_blocked"),
    [
        ("accept", Decimal("0"), False, None, False),
        ("accept", Decimal("0.05"), False, "trade", False),
        ("accept", Decimal("0.10"), False, "trade", False),
        ("accept", Decimal("0.11"), False, "trade", True),
        ("accept", Decimal("0.05"), True, "trade", True),
        ("accept", Decimal("0.05"), False, "watchlist", True),
        ("accept", Decimal("0"), False, "no_trade", True),
        ("revise", Decimal("0"), False, "trade", True),
        ("reject", Decimal("0"), False, "trade", True),
        ("downgrade", Decimal("0"), False, "trade", True),
        (None, Decimal("0.05"), False, None, True),
        ("", Decimal("0.05"), False, None, True),
        ("accept", Decimal("-0.01"), False, None, True),
        ("accept", Decimal("NaN"), False, None, True),
        ("accept", Decimal("Infinity"), False, None, True),
        (None, Decimal("0"), False, None, False),
    ],
)
def test_critic_summary_blocks_auto_execute_boundary_matrix(
    verdict: str | None,
    penalty: Decimal,
    decision_changed: bool,
    proposed_decision: str | None,
    expected_blocked: bool,
):
    summary = CriticSummary(
        status="completed",
        verdict=verdict,
        applied_confidence_penalty=penalty,
        decision_changed=decision_changed,
        proposed_decision=proposed_decision,
    )
    assert summary.blocks_auto_execute is expected_blocked


def test_extract_screening_summary_captures_trade_candidates_and_high_score_runners_up():
    summary = extract_screening_summary(_screening_payload_multi())
    assert summary.total == 6
    assert summary.trade_count == 3
    assert summary.watchlist_count == 2
    assert summary.no_trade_count == 1
    assert summary.error_count == 0
    assert summary.trade_candidates == ("CLEAN", "PENAL", "DOWN")
    assert [item.ticker for item in summary.watchlist_runners_up] == ["PLTR"]


def test_run_screen_and_trade_skips_non_trading_day_using_ny_date():
    seen_dates: list[date] = []

    def checker(target: date) -> bool:
        seen_dates.append(target)
        return False

    forseti = FakeForsetiReader(screening_payload=_screening_payload_multi())
    broker = FakeBroker()
    # 00:15 UTC on Wednesday 2026-12-09 is Tuesday 2026-12-08 19:15 EST in America/New_York.
    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        trading_days_only=True,
        now_utc=datetime(2026, 12, 9, 0, 15, tzinfo=timezone.utc),
        trading_day_checker=checker,
    )
    assert seen_dates == [date(2026, 12, 8)]
    assert report.trading_day_skipped is True
    assert report.skip_reason == "market_closed_xnys"
    assert forseti.screen_calls == []
    assert forseti.analyze_calls == []
    assert broker.submitted_plans == []
    md = render_auto_markdown(report)
    assert "market_closed_xnys" in md
    assert "2026-12-08" in md


def test_run_screen_and_trade_zero_candidates_skips_analyze_and_reports_account():
    screening = {
        "generated_at": "2026-12-09T00:15:00Z",
        "engine_version": "v1.rules.0",
        "items": [{"ticker": "LMT", "status": "ok", "decision": "no_trade", "warnings": []}],
    }
    forseti = FakeForsetiReader(screening_payload=screening)
    broker = FakeBroker()
    report = run_screen_and_trade(forseti=forseti, broker=broker, execute=True)
    assert forseti.screen_calls == [True]
    assert forseti.analyze_calls == []
    assert report.execution_report is None
    assert report.account_after is not None
    assert "PA3PAPER001" not in render_auto_markdown(report)


def test_run_screen_and_trade_enforces_critic_gate_and_redacts_markdown():
    clean_resp = _sample_trade_response(
        ticker="CLEAN",
        entry_range=[100.0, 102.0],
        stop_loss=92.0,
        take_profit=[128.0, 120.0],
        position_size_eur=510.0,
        trace_id="trace-clean-001",
    )
    clean_resp["fundamental_agent_effect"] = {"overall_signal": "positive"}
    clean_resp["technical_agent_effect"] = {"overall_signal": "positive"}
    clean_resp["critic_effect"] = {
        "status": "completed",
        "verdict": "accept",
        "applied_confidence_penalty": 0,
        "decision_changed": False,
        "proposed_decision": "trade",
    }

    penalized_resp = _sample_trade_response(
        ticker="PENAL",
        entry_range=[200.0, 204.0],
        stop_loss=185.0,
        take_profit=[250.0, 240.0],
        position_size_eur=612.0,
        trace_id="trace-penal-001",
    )
    penalized_resp["confidence"] = 0.3400000000000001
    penalized_resp["critic_effect"] = {
        "status": "completed",
        "verdict": "revise",
        "applied_confidence_penalty": 0.15000000000000002,
        "decision_changed": False,
        "proposed_decision": "watchlist",
    }

    downgraded_resp = {
        "ticker": "DOWN",
        "decision": "watchlist",
        "entry_range": None,
        "stop_loss": None,
        "take_profit": None,
        "risk_reward": None,
        "position_size_eur": None,
        "confidence": 0.49,
        "warnings": [],
        "trace_id": "trace-down-001",
    }

    forseti = FakeForsetiReader(
        screening_payload=_screening_payload_multi(),
        analyze_by_ticker={"CLEAN": clean_resp, "PENAL": penalized_resp, "DOWN": downgraded_resp},
    )
    broker = FakeBroker()
    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        require_clean_critic=True,
    )
    assert forseti.analyze_calls == [
        ("CLEAN", None, True),
        ("PENAL", None, True),
        ("DOWN", None, True),
    ]
    assert [plan.symbol for plan in broker.submitted_plans] == ["CLEAN"]
    assert report.execution_report is not None
    by_ticker = {item.ticker: item for item in report.execution_report.results}
    assert by_ticker["CLEAN"].outcome == "submitted"
    assert by_ticker["PENAL"].outcome == "skipped"
    assert by_ticker["PENAL"].reason == "critic_penalty_requires_review"
    assert by_ticker["PENAL"].plan is not None
    assert by_ticker["DOWN"].outcome == "skipped"
    assert by_ticker["DOWN"].reason == "decision_watchlist"

    md = render_auto_markdown(report)
    assert "critic_penalty_requires_review" in md
    assert "PLTR" in md
    assert "PA3PAPER001" not in md
    assert "`0.34`" in md
    assert "penalty=-0.15" in md
    assert "[id]" not in md

    # Overriding require_clean_critic=False submits PENAL as well.
    broker_permissive = FakeBroker()
    report_permissive = run_screen_and_trade(
        forseti=forseti,
        broker=broker_permissive,
        execute=True,
        require_clean_critic=False,
    )
    assert [plan.symbol for plan in broker_permissive.submitted_plans] == ["CLEAN", "PENAL"]
    assert not report_permissive.has_failures


def test_run_screen_and_trade_auto_submits_soft_accept_critic_penalty_and_blocks_revise_or_high_penalty():
    screening = {
        "generated_at": "2026-12-09T00:15:00Z",
        "engine_version": "v1.rules.0",
        "items": [
            {"ticker": "SOFT", "sector_tag": "ai", "status": "ok", "decision": "trade", "checklist_score": 10},
            {"ticker": "REVISE", "sector_tag": "robotics", "status": "ok", "decision": "trade", "checklist_score": 9},
            {"ticker": "HIGHPEN", "sector_tag": "nuclear", "status": "ok", "decision": "trade", "checklist_score": 9},
        ],
    }

    def _resp(ticker: str, critic_effect: dict[str, Any]) -> dict[str, Any]:
        payload = _sample_trade_response(
            ticker=ticker,
            entry_range=[100.0, 102.0],
            stop_loss=92.0,
            take_profit=[120.0, 128.0],
            position_size_eur=510.0,
            trace_id=f"trace-{ticker.lower()}-001",
        )
        payload["critic_effect"] = critic_effect
        return payload

    forseti = FakeForsetiReader(
        screening_payload=screening,
        analyze_by_ticker={
            "SOFT": _resp(
                "SOFT",
                {
                    "status": "completed",
                    "verdict": "accept",
                    "applied_confidence_penalty": 0.05,
                    "decision_changed": False,
                    "proposed_decision": "trade",
                },
            ),
            "REVISE": _resp(
                "REVISE",
                {
                    "status": "completed",
                    "verdict": "revise",
                    "applied_confidence_penalty": 0.0,
                    "decision_changed": False,
                    "proposed_decision": "trade",
                },
            ),
            "HIGHPEN": _resp(
                "HIGHPEN",
                {
                    "status": "completed",
                    "verdict": "accept",
                    "applied_confidence_penalty": 0.11,
                    "decision_changed": False,
                    "proposed_decision": "trade",
                },
            ),
        },
    )
    broker = FakeBroker()
    report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=True,
        require_clean_critic=True,
    )
    assert [plan.symbol for plan in broker.submitted_plans] == ["SOFT"]
    assert broker.submitted_plans[0].critic_cohort == "clean"
    assert broker.submitted_plans[0].time_in_force == "gtc"
    assert report.execution_report is not None
    by_ticker = {item.ticker: item for item in report.execution_report.results}
    assert by_ticker["SOFT"].outcome == "submitted"
    assert by_ticker["REVISE"].outcome == "skipped"
    assert by_ticker["REVISE"].reason == "critic_penalty_requires_review"
    assert by_ticker["HIGHPEN"].outcome == "skipped"
    assert by_ticker["HIGHPEN"].reason == "critic_penalty_requires_review"
    md = render_auto_markdown(report)
    assert "verdict=accept, penalty=-0.05" in md
    assert "critic_penalty_requires_review" in md


def test_run_screen_and_trade_isolates_per_ticker_analyze_errors():
    forseti = FakeForsetiReader(
        screening_payload=_screening_payload_multi(),
        analyze_by_ticker={
            "CLEAN": _sample_trade_response(
                ticker="CLEAN",
                entry_range=[100.0, 102.0],
                stop_loss=92.0,
                take_profit=[128.0, 120.0],
                position_size_eur=510.0,
            ),
            "PENAL": ForsetiApiError("upstream error at https://forseti-api-secret.a.run.app for owner@example.com"),
            "DOWN": {"ticker": "DOWN", "decision": "no_trade", "warnings": []},
        },
    )
    broker = FakeBroker()
    report = run_screen_and_trade(forseti=forseti, broker=broker, execute=False)
    assert report.has_failures is True
    assert report.execution_report is not None
    by_ticker = {item.ticker: item for item in report.execution_report.results}
    assert by_ticker["CLEAN"].outcome == "dry_run"
    assert by_ticker["PENAL"].outcome == "rejected"
    assert by_ticker["PENAL"].reason == "screening_error"
    md = render_auto_markdown(report)
    assert "forseti-api-secret.a.run.app" not in md
    assert "owner@example.com" not in md


def test_forseti_client_omits_private_base_url_on_transport_error():
    def fail_transport(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with ForsetiApiClient(
        "https://forseti-api-private-xyz.a.run.app",
        transport=httpx.MockTransport(fail_transport),
    ) as client:
        with pytest.raises(ForsetiApiError) as exc_info:
            client.screen_universe(verbose=True)
    assert "forseti-api-private-xyz.a.run.app" not in str(exc_info.value)


def test_redact_public_text_scrubs_urls_emails_jwts_and_project_numbers():
    raw = (
        "Failed https://forseti-api-7kv.a.run.app for user@example.com "
        "token eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig projects/123456789012 "
        "id=987654321012 conf=0.3400000000000001 penalty=-0.15000000000000002"
    )
    scrubbed = redact_public_text(raw)
    for secret in ("a.run.app", "user@example.com", "eyJhbGciOi", "123456789012", "987654321012"):
        assert secret not in scrubbed
    assert "conf=0.3400000000000001" in scrubbed
    assert "penalty=-0.15000000000000002" in scrubbed
    assert "0.[id]" not in scrubbed


def test_cli_screen_and_analyze_supports_id_token_and_markdown_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api-private.a.run.app")
    monkeypatch.delenv("FORSETI_API_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("FORSETI_API_ID_TOKEN", "eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.sig")
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("ALPACA_PAPER_BASE_URL", ALPACA_PAPER_BASE_URL)

    seen_auth: list[str] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        if request.method == "GET" and request.url.path == "/screening":
            assert request.url.params.get("verbose") == "true"
            return httpx.Response(200, json={
                "generated_at": "2026-12-09T00:15:00Z",
                "engine_version": "v1.rules.0",
                "items": [{
                    "ticker": "NVDA",
                    "sector_tag": "ai",
                    "status": "ok",
                    "decision": "trade",
                    "checklist_score": 9,
                    "entry_range": [120.0, 124.0],
                    "stop_loss": 112.0,
                    "take_profit": [145.0, 152.0],
                    "risk_reward": 2.08,
                    "position_size_eur": 868.0,
                    "confidence": 0.82,
                    "warnings": [],
                }],
            })
        if request.method == "POST" and request.url.path == "/analyze":
            assert request.url.params.get("include_trace") == "true"
            return httpx.Response(200, json=_sample_trade_response(ticker="NVDA"))
        return httpx.Response(404)

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3SECRET99",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "50000.00",
                "cash": "50000.00",
                "equity": "50000.00",
                "portfolio_value": "50000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path == "/v2/positions":
            return httpx.Response(200, json=[])
        if request.method == "GET" and request.url.path == "/v2/orders":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    original_forseti = cli_main.ForsetiApiClient
    original_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=httpx.MockTransport(forseti_handler), **kwargs),
    )
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=httpx.MockTransport(alpaca_handler), **kwargs),
    )

    out_file = tmp_path / "summary.md"
    exit_code = cli_main.main(["--screen-and-analyze", "--markdown", "--output", str(out_file)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert len(seen_auth) >= 2
    assert all(header == "Bearer eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.sig" for header in seen_auth)
    report_text = out_file.read_text(encoding="utf-8")
    assert report_text == captured.out
    assert "Forseti Automated Paper Trading Summary" in report_text
    for leaked in ("forseti-api-private.a.run.app", "eyJhbGciOi", "PK-TEST-KEY", "TEST-SECRET", "PA3SECRET99"):
        assert leaked not in report_text
        assert leaked not in captured.err


def test_ops_workflow_schedules_and_gates_paper_trade_job():
    ops_path = Path(__file__).resolve().parents[1] / ".github/workflows/ops.yml"
    ops_text = ops_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(ops_text)
    on_block = workflow.get("on") or workflow.get(True)
    crons = [entry["cron"] for entry in on_block["schedule"]]
    assert "37 5 * * *" not in crons
    assert "15 0 * * 2-6" in crons
    assert "scorecard" not in workflow["jobs"]

    job = workflow["jobs"]["paper_trade"]
    assert "environment" not in job
    assert "github.event.schedule == '15 0 * * 2-6'" in job["if"]
    assert "inputs.run_paper_trade" in job["if"]

    steps = job["steps"]
    auth_step = next(
        step for step in steps if str(step.get("uses", "")).startswith("google-github-actions/auth@") and "id" not in step
    )
    assert auth_step["with"]["service_account"] == "${{ vars.GCP_OPS_SA }}"
    url_step = next(step for step in steps if step.get("id") == "service_url")
    assert "::add-mask::$url" in url_step["run"]
    token_step = next(step for step in steps if step.get("id") == "ops_id_token")
    assert token_step["with"]["service_account"] == "${{ vars.GCP_OPS_SA }}"
    assert token_step["with"]["token_format"] == "id_token"
    assert token_step["with"]["create_credentials_file"] is False
    assert "GCP_VERIFIER_SA" not in ops_text

    run_step = next(step for step in steps if step.get("name") == "Run cloud screening and paper trading")
    assert run_step["env"]["FORSETI_API_ID_TOKEN"] == "${{ steps.ops_id_token.outputs.id_token }}"
    assert run_step["env"]["ALPACA_PAPER_BASE_URL"] == ALPACA_PAPER_BASE_URL
    assert "--screen-and-analyze" in run_step["run"]
    assert "--trading-days-only" in run_step["run"]
    assert "--execute" in run_step["run"]
    assert "--allow-critic-penalty" in run_step["run"]

    assert steps[-1]["name"] == "Remove runner-local captures"
    assert steps[-1]["if"] == "always()"
    assert steps[-1]["run"].strip() == "rm -f paper-trade-report.md"


# ---------------------------------------------------------------------------
# Trade-time backtest snapshot capture, fallback artifacts, replay & redaction
# ---------------------------------------------------------------------------


def _sample_snapshot_response(
    *,
    ticker: str = "NVDA",
    client_order_id: str = "forseti-nvda-trace-nvda-001",
    account_mode: str = "paper",
    exceeded_cap: bool = False,
) -> dict[str, Any]:
    return {
        "id": 42,
        "client_order_id": client_order_id,
        "account_mode": account_mode,
        "ticker": ticker,
        "broker_order_id": "ord-1",
        "trace_id": "trace-nvda-001",
        "agent_run_id": None,
        "symbol_backtest_run_id": "run-symbol-1234567890",
        "portfolio_backtest_run_id": "run-portfolio-1234567890",
        "as_of_date": "2026-12-09",
        "engine_version": "v1.rules.0",
        "strategy_config_hash": "a" * 64,
        "order_plan": {"symbol": ticker, "qty": 7},
        "symbol_summary": {
            "total_trades": 12,
            "win_rate": "0.6667",
            "net_return_after_costs_pct": "14.25",
            "max_drawdown_eur": "240.00",
            "phase1_drawdown_cap_eur": "1000.00",
            "exceeded_drawdown_cap": exceeded_cap,
        },
        "portfolio_summary": {
            "total_trades": 38,
            "win_rate": "0.5833",
            "net_return_after_costs_pct": "22.10",
            "max_drawdown_eur": "1150.00" if exceeded_cap else "410.00",
            "phase1_drawdown_cap_eur": "1000.00",
            "exceeded_drawdown_cap": exceeded_cap,
        },
        "survivorship_caveat": "Active UNIVERSE excludes delisted equities (survivorship bias).",
        "submitted_at": "2026-12-09T14:30:00Z",
        "created_at": "2026-12-09T14:30:01Z",
        "updated_at": "2026-12-09T14:30:01Z",
    }


def test_scripts_paper_trading_has_zero_app_imports():
    package_dir = Path(__file__).resolve().parents[1] / "scripts/paper_trading"
    for py_file in sorted(package_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("app"), f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("app"), f"{py_file.name} imports {node.module}"


def test_forseti_client_snapshot_endpoints_and_base_url_redaction():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.method == "POST" and request.url.path == "/backtests/trade-snapshots":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json=_sample_snapshot_response(
                    ticker=body["ticker"],
                    client_order_id=body["client_order_id"],
                    account_mode=body["account_mode"],
                ),
            )
        if request.method == "GET" and request.url.path == "/backtests/trade-snapshots":
            return httpx.Response(200, json={"items": [_sample_snapshot_response()], "total": 1})
        return httpx.Response(404, json={"detail": "not_found"})

    with ForsetiApiClient(
        "https://forseti-api-private.a.run.app",
        bearer_token="id-token-value",
        transport=httpx.MockTransport(handler),
    ) as client:
        created = client.persist_trade_snapshot(
            {"client_order_id": "forseti-nvda-1", "account_mode": "paper", "ticker": "NVDA"}
        )
        listed = client.list_trade_snapshots(ticker="NVDA", account_mode="paper", limit=10)

    assert created["id"] == 42
    assert listed["total"] == 1
    assert captured_requests[0].headers["Authorization"] == "Bearer id-token-value"
    assert captured_requests[1].url.params["ticker"] == "NVDA"
    assert captured_requests[1].url.params["account_mode"] == "paper"
    assert captured_requests[1].url.params["limit"] == "10"

    def fail_transport(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with ForsetiApiClient(
        "https://forseti-api-secret-xyz.a.run.app",
        transport=httpx.MockTransport(fail_transport),
    ) as client:
        with pytest.raises(ForsetiApiError) as exc_info:
            client.persist_trade_snapshot({"client_order_id": "x", "account_mode": "paper", "ticker": "NVDA"})
    assert "forseti-api-secret-xyz.a.run.app" not in str(exc_info.value)


@pytest.mark.parametrize("account_mode", ["paper", "live"], ids=["mode_paper", "mode_live"])
def test_execute_signals_persists_trade_snapshot_and_renders_summary(account_mode: str):
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/backtests/trade-snapshots"
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        return httpx.Response(
            200,
            json=_sample_snapshot_response(
                ticker=body["ticker"],
                client_order_id=body["client_order_id"],
                account_mode=body["account_mode"],
            ),
        )

    broker = FakeBroker()
    raw = _sample_trade_response(ticker="NVDA")
    raw["warnings"] = [
        "checked https://forseti-internal.a.run.app by user@example.com with PKABCDEFGHIJKLMNOP12"
    ]
    signals = parse_forseti_payload(raw)

    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(handler)) as forseti:
        report = execute_signals(
            signals,
            broker=broker,
            execute=True,
            forseti=forseti,
            account_mode="live" if account_mode == "live" else "paper",
            as_of_date=date(2026, 12, 9),
        )

    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["account_mode"] == account_mode
    assert sent["ticker"] == "NVDA"
    assert sent["client_order_id"] == "forseti-nvda-trace-nvda-001"
    assert sent["as_of_date"] == "2026-12-09"
    assert "account_number" not in json.dumps(sent)
    assert "forseti-internal.a.run.app" not in json.dumps(sent)
    assert "PKABCDEFGHIJKLMNOP12" not in json.dumps(sent)

    item = report.results[0]
    assert item.outcome == "submitted"
    assert isinstance(item.backtest_snapshot, TradeBacktestSnapshotSummary)
    assert item.backtest_snapshot.account_mode == account_mode
    assert item.backtest_snapshot.symbol_summary["total_trades"] == 12
    assert item.backtest_snapshot.portfolio_summary["total_trades"] == 38
    assert item.backtest_warning is None

    rendered = render_execution_report(report)
    assert "Backtest Snapshots:" in rendered
    assert "forseti-nvda-trace-nvda-001" in rendered
    assert "12 trades, win_rate=66.7%, net_return=14.25%, max_dd=€240.00 vs €1,000 cap (ok)" in rendered
    assert "38 trades, win_rate=58.3%, net_return=22.10%, max_dd=€410.00 vs €1,000 cap (ok)" in rendered
    assert "Active UNIVERSE excludes delisted equities" in rendered
    assert "forseti-internal.a.run.app" not in rendered
    assert "PKABCDEFGHIJKLMNOP12" not in rendered


def test_execute_signals_writes_redacted_fallback_artifact_on_snapshot_failure(tmp_path: Path):
    def fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"detail": "upstream unavailable at https://forseti-secret.a.run.app"})

    broker = FakeBroker()
    raw = _sample_trade_response(ticker="NVDA", trace_id="trace-nvda-999")
    raw["warnings"] = ["Bearer my-secret-bearer-token PKABCDEFGHIJKLMNOP12 user@example.com"]
    signals = parse_forseti_payload(raw)

    with ForsetiApiClient(
        "https://forseti-secret.a.run.app",
        bearer_token="Bearer top-secret-token",
        transport=httpx.MockTransport(fail_handler),
    ) as forseti:
        report = execute_signals(
            signals,
            broker=broker,
            execute=True,
            forseti=forseti,
            pending_snapshot_dir=tmp_path,
        )

    assert len(broker.submitted_plans) == 1
    assert report.has_failures is False
    item = report.results[0]
    assert item.outcome == "submitted"
    assert item.backtest_snapshot is None
    assert item.backtest_warning == "backtest_persist_failed"
    assert item.pending_snapshot_path is not None

    artifact_path = Path(item.pending_snapshot_path)
    assert artifact_path.exists()
    assert artifact_path.parent == tmp_path
    assert artifact_path.name == "pending-forseti-nvda-trace-nvda-999.json"

    artifact_text = artifact_path.read_text(encoding="utf-8")
    artifact_json = json.loads(artifact_text)
    assert artifact_json["client_order_id"] == "forseti-nvda-trace-nvda-999"
    assert artifact_json["account_mode"] == "paper"
    assert artifact_json["ticker"] == "NVDA"
    for forbidden in (
        "PA3PAPER001",
        "account_number",
        "forseti-secret.a.run.app",
        "my-secret-bearer-token",
        "top-secret-token",
        "PKABCDEFGHIJKLMNOP12",
        "user@example.com",
    ):
        assert forbidden not in artifact_text

    expected_hint = (
        f"python -m scripts.paper_trading --replay-pending-snapshot {artifact_path} "
        '--forseti-url "$FORSETI_API_BASE_URL"'
    )
    assert any("backtest_persist_failed" in note and expected_hint in note for note in report.notes)
    rendered = render_execution_report(report)
    assert "backtest_persist_failed" in rendered
    assert expected_hint in rendered
    assert "forseti-secret.a.run.app" not in rendered


def test_run_screen_and_trade_persists_snapshot_and_renders_redacted_markdown(tmp_path: Path):
    clean_resp = _sample_trade_response(
        ticker="CLEAN",
        entry_range=[100.0, 102.0],
        stop_loss=92.0,
        take_profit=[128.0, 120.0],
        position_size_eur=510.0,
        trace_id="trace-clean-001",
    )
    clean_resp["warnings"] = ["Bearer leak-bearer-123 AKABCDEFGHIJKLMNOP99"]
    snapshot_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/screening":
            return httpx.Response(200, json={
                "generated_at": "2026-12-09T00:15:00Z",
                "engine_version": "v1.rules.0",
                "items": [{
                    "ticker": "CLEAN",
                    "status": "ok",
                    "decision": "trade",
                    "checklist_score": 10,
                    "entry_range": [100.0, 102.0],
                    "stop_loss": 92.0,
                    "take_profit": [128.0, 120.0],
                    "position_size_eur": 510.0,
                    "confidence": 0.9,
                    "warnings": [],
                }],
            })
        if request.method == "POST" and request.url.path == "/analyze":
            return httpx.Response(200, json=clean_resp)
        if request.method == "POST" and request.url.path == "/backtests/trade-snapshots":
            body = json.loads(request.content.decode("utf-8"))
            snapshot_calls.append(body)
            return httpx.Response(
                200,
                json=_sample_snapshot_response(
                    ticker=body["ticker"],
                    client_order_id=body["client_order_id"],
                    exceeded_cap=True,
                ),
            )
        return httpx.Response(404)

    broker = FakeBroker()
    with ForsetiApiClient("https://forseti-api.a.run.app", transport=httpx.MockTransport(handler)) as forseti:
        report = run_screen_and_trade(
            forseti=forseti,
            broker=broker,
            execute=True,
            pending_snapshot_dir=tmp_path,
        )

    assert len(snapshot_calls) == 1
    assert report.execution_report is not None
    assert report.execution_report.results[0].backtest_snapshot is not None

    md = render_auto_markdown(report)
    assert "### Backtest Snapshots" in md
    assert "`CLEAN`" in md
    assert "`paper`" in md
    assert "forseti-clean-trace-clean-001" in md
    assert "EXCEEDED" in md
    assert "€1,000 cap" in md
    assert "Active UNIVERSE excludes delisted equities" in md
    for leaked in ("leak-bearer-123", "AKABCDEFGHIJKLMNOP99", "forseti-api.a.run.app", "PA3PAPER001"):
        assert leaked not in md


def test_redact_public_text_and_sanitize_snapshot_payload():
    raw = (
        "Bearer opaque-token_123.abc PK1234567890ABCDEF AK9876543210ZYXWVU "
        "https://forseti-api.a.run.app user@example.com "
        "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sig projects/123456789012 id=987654321012"
    )
    scrubbed = redact_public_text(raw)
    for secret in (
        "opaque-token_123.abc",
        "PK1234567890ABCDEF",
        "AK9876543210ZYXWVU",
        "a.run.app",
        "user@example.com",
        "eyJhbGciOi",
        "123456789012",
        "987654321012",
    ):
        assert secret not in scrubbed

    sanitized = sanitize_snapshot_payload(
        {
            "client_order_id": "forseti-nvda-123456789012",
            "broker_order_id": "987654321012",
            "order_id": "987654321012",
            "account_number": "PA3SECRET",
            "api_key": "PK1234567890ABCDEF",
            "nested": {
                "APCA-API-SECRET-KEY": "secret",
                "note": "Bearer raw-bearer-token https://private.a.run.app",
            },
        }
    )
    assert sanitized["client_order_id"] == "forseti-nvda-123456789012"
    assert sanitized["broker_order_id"] == "987654321012"
    assert sanitized["order_id"] == "987654321012"
    assert "account_number" not in sanitized
    assert "api_key" not in sanitized
    assert "APCA-API-SECRET-KEY" not in sanitized["nested"]
    assert "raw-bearer-token" not in sanitized["nested"]["note"]
    assert "private.a.run.app" not in sanitized["nested"]["note"]


def test_cli_execute_persists_snapshots_and_redacts_json_and_replay_never_calls_alpaca(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-private.a.run.app")
    monkeypatch.setenv("FORSETI_API_ID_TOKEN", "eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.sig")
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK1234567890ABCDEF")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SECRET-VAL")
    monkeypatch.setenv("FORSETI_PENDING_SNAPSHOT_DIR", str(tmp_path))

    fail_snapshots = True
    snapshot_requests: list[dict[str, Any]] = []
    alpaca_post_orders: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/analyze":
            resp = _sample_trade_response(ticker="NVDA")
            resp["warnings"] = ["Bearer cli-secret-token https://forseti-private.a.run.app"]
            return httpx.Response(200, json=resp)
        if request.url.path == "/backtests/trade-snapshots":
            body = json.loads(request.content.decode("utf-8"))
            snapshot_requests.append(body)
            if fail_snapshots:
                return httpx.Response(503, json={"detail": "down"})
            return httpx.Response(
                200,
                json=_sample_snapshot_response(
                    ticker=body["ticker"],
                    client_order_id=body["client_order_id"],
                ),
            )
        return httpx.Response(404)

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3CLI",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "50000.00",
                "cash": "50000.00",
                "equity": "50000.00",
                "portfolio_value": "50000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path in ("/v2/positions", "/v2/orders") and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            alpaca_post_orders.append(body)
            return httpx.Response(200, json={
                "id": "ord-cli-1",
                "client_order_id": body["client_order_id"],
                "symbol": body["symbol"],
                "status": "accepted",
                "qty": body["qty"],
                "limit_price": body["limit_price"],
                "legs": [{}, {}],
            })
        return httpx.Response(404)

    original_forseti = cli_main.ForsetiApiClient
    original_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=httpx.MockTransport(forseti_handler), **kwargs),
    )
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=httpx.MockTransport(alpaca_handler), **kwargs),
    )

    input_file = tmp_path / "signal.json"
    signal_payload = _sample_trade_response(ticker="NVDA")
    signal_payload["warnings"] = ["Bearer cli-secret-token https://forseti-private.a.run.app"]
    input_file.write_text(json.dumps(signal_payload), encoding="utf-8")

    # 1. Execute from --input-file when snapshot API is down -> writes pending artifact and scrubs --json output
    exit_code = cli_main.main([
        "--input-file", str(input_file),
        "--execute",
        "--pending-snapshot-dir", str(tmp_path),
        "--json",
    ])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert len(alpaca_post_orders) == 1
    assert "cli-secret-token" not in captured.out
    assert "forseti-private.a.run.app" not in captured.out
    parsed_json = json.loads(captured.out)
    assert parsed_json["results"][0]["outcome"] == "submitted"
    assert parsed_json["results"][0]["backtest_warning"] == "backtest_persist_failed"
    pending_file = Path(parsed_json["results"][0]["pending_snapshot_path"])
    assert pending_file.exists()

    # 2. Replay pending snapshot: must NEVER instantiate AlpacaPaperClient or call POST /v2/orders
    def forbidden_alpaca(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("AlpacaPaperClient must never be instantiated during --replay-pending-snapshot")

    monkeypatch.setattr(cli_main, "AlpacaPaperClient", forbidden_alpaca)
    monkeypatch.delenv("ALPACA_PAPER_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_API_SECRET", raising=False)

    # First replay fails (503) -> pending file stays on disk and CLI exits 1
    fail_replay_code = cli_main.main(["--replay-pending-snapshot", str(pending_file)])
    assert fail_replay_code == 1
    assert pending_file.exists()
    capsys.readouterr()

    # Second replay succeeds (200) -> pending file is deleted and CLI exits 0
    fail_snapshots = False
    ok_replay_code = cli_main.main(["--replay-pending-snapshot", str(pending_file), "--json"])
    replay_out = capsys.readouterr().out
    assert ok_replay_code == 0
    assert not pending_file.exists()
    replay_json = json.loads(replay_out)
    assert len(replay_json["replayed"]) == 1
    assert replay_json["replayed"][0]["client_order_id"] == "forseti-nvda-trace-nvda-001"
    assert len(alpaca_post_orders) == 1
    assert len(snapshot_requests) == 3


def test_makefile_and_ops_workflow_support_backtest_snapshots_and_replay():
    makefile_text = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8")
    assert "paper-replay-snapshots" in makefile_text.splitlines()[7]
    assert "paper-replay-snapshots: check-compose" in makefile_text
    assert makefile_text.count("FORSETI_PENDING_SNAPSHOT_DIR") >= 8
    assert makefile_text.count("--forseti-url") >= 4
    assert makefile_text.count("FORSETI_API_ID_TOKEN") >= 4

    ops_path = Path(__file__).resolve().parents[1] / ".github/workflows/ops.yml"
    workflow = yaml.safe_load(ops_path.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["paper_trade"]["steps"]
    run_step = next(step for step in steps if step.get("name") == "Run cloud screening and paper trading")
    assert run_step["env"]["FORSETI_PENDING_SNAPSHOT_DIR"] == "pending-backtest-snapshots"

    upload_step = next(step for step in steps if step.get("name") == "Upload pending backtest snapshots")
    assert upload_step["if"] == "always()"
    assert upload_step["uses"] == "actions/upload-artifact@v7"
    assert upload_step["with"]["path"] == "pending-backtest-snapshots/*.json"
    assert upload_step["with"]["if-no-files-found"] == "ignore"

    cleanup_pending = next(step for step in steps if step.get("name") == "Remove pending backtest snapshots")
    assert cleanup_pending["if"] == "always()"
    assert cleanup_pending["run"].strip() == "rm -rf pending-backtest-snapshots"

    assert steps[-1]["name"] == "Remove runner-local captures"
    assert steps[-1]["run"].strip() == "rm -f paper-trade-report.md"


# ---------------------------------------------------------------------------
# Issue #310: Portfolio risk snapshot, caps, slot ranking, drawdown & HWM
# ---------------------------------------------------------------------------

_PAPER_RISK_ENV_VARS = (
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


def _clear_paper_risk_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var_name in _PAPER_RISK_ENV_VARS:
        monkeypatch.delenv(var_name, raising=False)


def _make_trade_signal_dict(
    *,
    ticker: str,
    sector_tag: str | None = "ai",
    entry_high: float = 100.0,
    stop_loss: float = 95.0,
    take_profit_1: float = 115.0,
    risk_reward: float = 2.0,
    confidence: float = 0.80,
    position_size_eur: float = 1000.0,
    ranking_score: float | None = None,
    cross_sectional_score: float | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ticker": ticker,
        "decision": "trade",
        "entry_range": [round(entry_high - 1.0, 2), entry_high],
        "stop_loss": stop_loss,
        "take_profit": [take_profit_1, round(take_profit_1 + 5.0, 2)],
        "risk_reward": risk_reward,
        "position_size_eur": position_size_eur,
        "confidence": confidence,
        "warnings": [],
        "trace_id": trace_id or f"trace-{ticker.lower()}",
    }
    if sector_tag is not None:
        payload["sector_tag"] = sector_tag
    if ranking_score is not None:
        payload["ranking_score"] = ranking_score
    if cross_sectional_score is not None:
        payload["cross_sectional_score"] = cross_sectional_score
    return payload


def test_portfolio_risk_config_from_env_defaults_overrides_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_paper_risk_env(monkeypatch)
    defaults = PortfolioRiskConfig.from_env()
    assert defaults.max_portfolio_heat_pct == Decimal("0.06")
    assert defaults.max_positions_per_sector == 2
    assert defaults.max_sector_heat_pct is None
    assert defaults.max_open_positions == 6
    assert defaults.slot_ranking == "risk_reward_x_confidence"
    assert defaults.drawdown_throttle_pct == Decimal("0.05")
    assert defaults.drawdown_throttle_usd is None
    assert defaults.drawdown_throttle_mode == "scale_risk"
    assert defaults.drawdown_risk_multiplier == Decimal("0.5")
    assert defaults.unbracketed_stop_fallback_pct == Decimal("0.15")
    assert defaults.phase1_drawdown_cap_eur == Decimal("1000.00")
    assert defaults.peak_equity_override_usd is None
    assert defaults.hwm_state_path is None
    assert defaults.enable_312_ranking is True
    assert defaults.enable_312_haircut is False
    from scripts.paper_trading.portfolio_risk import to_backtest_strategy_config_dict

    default_bt = to_backtest_strategy_config_dict(defaults)
    assert default_bt is not None
    assert default_bt["slot_ranking"] == "cross_sectional_rs"

    uncapped = PortfolioRiskConfig.uncapped()
    assert uncapped.max_portfolio_heat_pct is None
    assert uncapped.max_positions_per_sector is None
    assert uncapped.max_open_positions is None
    assert uncapped.slot_ranking == "input_order"
    assert uncapped.drawdown_throttle_pct is None

    hwm_file = tmp_path / "hwm.json"
    monkeypatch.setenv("PAPER_MAX_PORTFOLIO_HEAT_PCT", "none")
    monkeypatch.setenv("PAPER_MAX_POSITIONS_PER_SECTOR", "")
    monkeypatch.setenv("PAPER_MAX_SECTOR_HEAT_PCT", "0.03")
    monkeypatch.setenv("PAPER_MAX_OPEN_POSITIONS", "4")
    monkeypatch.setenv("PAPER_SLOT_RANKING", "risk_reward_desc")
    monkeypatch.setenv("PAPER_DRAWDOWN_THROTTLE_PCT", "none")
    monkeypatch.setenv("PAPER_DRAWDOWN_THROTTLE_USD", "1500")
    monkeypatch.setenv("PAPER_DRAWDOWN_THROTTLE_MODE", "halt")
    monkeypatch.setenv("PAPER_DRAWDOWN_RISK_MULTIPLIER", "0.25")
    monkeypatch.setenv("PAPER_UNBRACKETED_STOP_FALLBACK_PCT", "0.20")
    monkeypatch.setenv("PAPER_PHASE1_DRAWDOWN_CAP_EUR", "1200")
    monkeypatch.setenv("PAPER_EQUITY_HWM_USD", "105000")
    monkeypatch.setenv("PAPER_EQUITY_HWM_FILE", str(hwm_file))

    custom = PortfolioRiskConfig.from_env()
    assert custom.max_portfolio_heat_pct is None
    assert custom.max_positions_per_sector is None
    assert custom.max_sector_heat_pct == Decimal("0.03")
    assert custom.max_open_positions == 4
    assert custom.slot_ranking == "risk_reward_desc"
    assert custom.drawdown_throttle_pct is None
    assert custom.drawdown_throttle_usd == Decimal("1500")
    assert custom.drawdown_throttle_mode == "halt"
    assert custom.drawdown_risk_multiplier == Decimal("0.25")
    assert custom.unbracketed_stop_fallback_pct == Decimal("0.20")
    assert custom.phase1_drawdown_cap_eur == Decimal("1200")
    assert custom.peak_equity_override_usd == Decimal("105000")
    assert custom.hwm_state_path == hwm_file

    monkeypatch.setenv("PAPER_MAX_PORTFOLIO_HEAT_PCT", "1.5")
    with pytest.raises(ValueError):
        PortfolioRiskConfig.from_env()


def test_alpaca_and_forseti_clients_parse_nested_legs_last_equity_and_universe():
    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3NESTED",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "90000.00",
                "cash": "90000.00",
                "equity": "95000.00",
                "portfolio_value": "95000.00",
                "last_equity": "100000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path == "/v2/orders":
            assert request.url.params.get("nested") == "true"
            return httpx.Response(200, json=[{
                "id": "ord-parent-1",
                "client_order_id": "forseti-nvda-1",
                "symbol": "NVDA",
                "side": "buy",
                "type": "limit",
                "qty": "10",
                "filled_qty": "4",
                "status": "partially_filled",
                "time_in_force": "gtc",
                "order_class": "bracket",
                "limit_price": "100.00",
                "legs": [
                    {
                        "id": "leg-tp",
                        "symbol": "NVDA",
                        "side": "sell",
                        "type": "limit",
                        "qty": "10",
                        "filled_qty": "0",
                        "status": "held",
                        "limit_price": "120.00",
                    },
                    {
                        "id": "leg-sl",
                        "symbol": "NVDA",
                        "side": "sell",
                        "type": "stop",
                        "qty": "10",
                        "filled_qty": "0",
                        "status": "held",
                        "stop_price": "92.00",
                    },
                ],
            }])
        return httpx.Response(404)

    creds = AlpacaCredentials(api_key="PK-TEST-KEY", api_secret="SECRET-TEST-VAL")
    with AlpacaPaperClient(creds, transport=httpx.MockTransport(alpaca_handler)) as alpaca:
        account = alpaca.get_account()
        orders = alpaca.list_open_orders()

    assert account.last_equity == Decimal("100000.00")
    assert len(orders) == 1
    assert orders[0].filled_qty == Decimal("4")
    assert orders[0].order_class == "bracket"
    assert len(orders[0].legs) == 2
    assert orders[0].legs[1] == PaperOrder(
        order_id="leg-sl",
        client_order_id="",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="10",
        status="held",
        time_in_force="",
        filled_qty=Decimal("0"),
        limit_price=None,
        stop_price="92.00",
    )

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/universe":
            return httpx.Response(200, json={
                "universe_size": 2,
                "items": [
                    {"ticker": "NVDA", "sector_tag": "ai"},
                    {"ticker": "CRWV", "sector_tag": "neocloud"},
                ],
            })
        return httpx.Response(404)

    with ForsetiApiClient(
        "https://forseti-secret.a.run.app",
        transport=httpx.MockTransport(forseti_handler),
    ) as forseti:
        universe = forseti.list_universe()
    assert universe["universe_size"] == 2

    with ForsetiApiClient(
        "https://forseti-secret.a.run.app",
        transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down"))),
    ) as broken_forseti:
        with pytest.raises(ForsetiApiError) as exc_info:
            broken_forseti.list_universe()
    assert "forseti-secret.a.run.app" not in str(exc_info.value)


def test_portfolio_risk_snapshot_accounts_partial_fills_shorts_non_limit_and_unbracketed_heat():
    positions = [
        # Long 10 shares, ref_price=max(100,105)=105; sell stop covers 6 @ 95 -> 6*10=60 + 4/10*1050*0.15=63 = 123
        PaperPosition(
            symbol="NVDA",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("105.00"),
            market_value=Decimal("1050.00"),
            unrealized_pl=Decimal("50.00"),
        ),
        # Short -10 shares, ref_price=min(100,95)=95; buy stop covers 4 @ 105 -> 4*10=40 + 6/10*950*0.15=85.5 = 125.5
        PaperPosition(
            symbol="TSLA",
            qty=Decimal("-10"),
            side="short",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("95.00"),
            market_value=Decimal("-950.00"),
            unrealized_pl=Decimal("50.00"),
        ),
        # Unbracketed long: 2000 * 0.15 = 300 (must never be 0)
        PaperPosition(
            symbol="PLTR",
            qty=Decimal("20"),
            side="long",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("100.00"),
            market_value=Decimal("2000.00"),
            unrealized_pl=Decimal("0.00"),
        ),
    ]
    orders = [
        # Partial protective sell stop for NVDA (covers 6 of 10)
        PaperOrder(
            order_id="sl-nvda",
            client_order_id="sl-nvda-1",
            symbol="NVDA",
            side="sell",
            order_type="stop",
            qty="8",
            filled_qty=Decimal("2"),
            status="partially_filled",
            time_in_force="gtc",
            stop_price="95.00",
        ),
        # Partial protective buy stop for TSLA short (covers 4 of 10) - must NOT count as open entry order!
        PaperOrder(
            order_id="sl-tsla",
            client_order_id="sl-tsla-1",
            symbol="TSLA",
            side="buy",
            order_type="stop",
            qty="4",
            filled_qty=Decimal("0"),
            status="new",
            time_in_force="gtc",
            stop_price="105.00",
        ),
        # Partially filled bracket entry buy: remaining_qty = 6, entry=100, stop=90 -> 6*10 = 60
        PaperOrder(
            order_id="ent-amd",
            client_order_id="ent-amd-1",
            symbol="AMD",
            side="buy",
            order_type="limit",
            qty="10",
            filled_qty=Decimal("4"),
            status="partially_filled",
            time_in_force="gtc",
            order_class="bracket",
            limit_price="100.00",
            legs=(
                PaperOrder(
                    order_id="leg-sl-amd",
                    client_order_id="",
                    symbol="AMD",
                    side="sell",
                    order_type="stop",
                    qty="10",
                    filled_qty=Decimal("0"),
                    status="held",
                    time_in_force="gtc",
                    stop_price="90.00",
                ),
            ),
        ),
        # Non-limit buy order (limit_price=None, stop_price=100, qty=5, unbracketed) -> 5*100*0.15 = 75
        PaperOrder(
            order_id="ent-rklb",
            client_order_id="ent-rklb-1",
            symbol="RKLB",
            side="buy",
            order_type="stop",
            qty="5",
            status="new",
            time_in_force="day",
            limit_price=None,
            stop_price="100.00",
        ),
        # Unpriced market buy with no position reference -> equity(10000)*0.15 = 1500 + note
        PaperOrder(
            order_id="ent-mkt",
            client_order_id="ent-mkt-1",
            symbol="IONQ",
            side="buy",
            order_type="market",
            qty="3",
            status="new",
            time_in_force="day",
            limit_price=None,
            stop_price=None,
        ),
    ]
    broker = FakeBroker(buying_power="10000.00", equity="10000.00", positions=positions, orders=orders)
    risk_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.50"),
        max_positions_per_sector=5,
        max_open_positions=10,
        unbracketed_stop_fallback_pct=Decimal("0.15"),
    )
    report = execute_signals(
        [],
        broker=broker,
        execute=False,
        risk_config=risk_cfg,
        sector_by_ticker={
            "NVDA": "ai",
            "TSLA": "robotics",
            "PLTR": "ai",
            "AMD": "ai",
            "RKLB": "space",
            "IONQ": "quantum",
        },
    )

    snap = report.portfolio_risk_before
    assert isinstance(snap, PortfolioRiskSnapshot)
    assert snap.open_positions_count == 3
    assert snap.open_entry_orders_count == 3
    assert snap.active_slots_count == 6
    assert snap.open_positions_heat_usd == Decimal("548.50")
    assert snap.open_orders_heat_usd == Decimal("1635.00")
    assert snap.total_heat_usd == Decimal("2183.50")
    assert snap.exceeds_phase1_cap is True
    assert set(snap.unbracketed_positions) == {"NVDA", "TSLA", "PLTR"}
    assert set(snap.unbracketed_orders) == {"RKLB", "IONQ"}
    assert any("unpriced_open_order:IONQ" in note for note in report.notes)
    assert snap.by_sector["ai"] == SectorRiskSummary(
        sector_tag="ai",
        open_positions=2,
        open_entry_orders=1,
        active_slots=3,
        heat_usd=Decimal("483.00"),
        heat_pct=Decimal("0.0483"),
    )
    serialized = json.dumps(snap.to_dict())
    assert "PA3PAPER001" not in serialized


def test_portfolio_caps_skip_reasons_and_broker_failure_does_not_consume_slot():
    open_positions = [
        PaperPosition(
            symbol="NVDA",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("100.00"),
            market_value=Decimal("1000.00"),
            unrealized_pl=Decimal("0.00"),
        ),
        PaperPosition(
            symbol="MSFT",
            qty=Decimal("10"),
            side="long",
            avg_entry_price=Decimal("100.00"),
            current_price=Decimal("100.00"),
            market_value=Decimal("1000.00"),
            unrealized_pl=Decimal("0.00"),
        ),
    ]
    open_orders = [
        PaperOrder(
            order_id="sl-nvda",
            client_order_id="sl-nvda",
            symbol="NVDA",
            side="sell",
            order_type="stop",
            qty="10",
            status="new",
            time_in_force="gtc",
            stop_price="95.00",
        ),
        PaperOrder(
            order_id="sl-msft",
            client_order_id="sl-msft",
            symbol="MSFT",
            side="sell",
            order_type="stop",
            qty="10",
            status="new",
            time_in_force="gtc",
            stop_price="95.00",
        ),
    ]
    # Existing heat: 50 + 50 = 100 USD on 10,000 equity (1.0%). AI slots = 2 (already at cap).
    broker = FakeBroker(
        buying_power="10000.00",
        equity="10000.00",
        positions=open_positions,
        orders=open_orders,
        fail_symbols={"FAILDEF"},
    )
    signals = parse_forseti_payload([
        # AI sector already has 2 positions -> sector_cap_reached
        _make_trade_signal_dict(
            ticker="PLTR", sector_tag="ai", entry_high=100.0, stop_loss=95.0,
            risk_reward=3.0, confidence=0.95, position_size_eur=1000.0,
        ),
        # Defence sector, fails broker submission -> must NOT consume max_open_positions slot!
        _make_trade_signal_dict(
            ticker="FAILDEF", sector_tag="defence", entry_high=100.0, stop_loss=95.0,
            risk_reward=2.9, confidence=0.90, position_size_eur=500.0,
        ),
        # Defence sector, huge stop risk: 10 * (100 - 50) = 500 USD -> 100+500=600 > 300 cap -> portfolio_heat_cap_reached
        _make_trade_signal_dict(
            ticker="HUGEHEAT", sector_tag="defence", entry_high=100.0, stop_loss=50.0,
            risk_reward=2.8, confidence=0.90, position_size_eur=1000.0,
        ),
        # Nuclear sector, small stop risk: 5 * (100 - 90) = 50 USD -> fits! Admitted to slot 3.
        _make_trade_signal_dict(
            ticker="CCJ", sector_tag="nuclear", entry_high=100.0, stop_loss=90.0,
            risk_reward=2.5, confidence=0.85, position_size_eur=500.0,
        ),
        # Space sector -> max_open_positions=3 reached!
        _make_trade_signal_dict(
            ticker="RKLB", sector_tag="space", entry_high=100.0, stop_loss=95.0,
            risk_reward=2.0, confidence=0.80, position_size_eur=500.0,
        ),
    ])
    cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.03"),
        max_positions_per_sector=2,
        max_open_positions=3,
        slot_ranking="risk_reward_x_confidence",
    )
    report = execute_signals(
        signals,
        broker=broker,
        execute=True,
        risk_config=cfg,
        sector_by_ticker={"NVDA": "ai", "MSFT": "ai"},
    )

    by_ticker = {item.ticker: item for item in report.results}
    assert by_ticker["PLTR"].outcome == "skipped"
    assert by_ticker["PLTR"].reason == "sector_cap_reached"
    assert by_ticker["FAILDEF"].outcome == "failed"
    assert by_ticker["FAILDEF"].reason == "broker_order_rejected"
    assert by_ticker["HUGEHEAT"].outcome == "skipped"
    assert by_ticker["HUGEHEAT"].reason == "portfolio_heat_cap_reached"
    assert by_ticker["CCJ"].outcome == "submitted"
    assert by_ticker["RKLB"].outcome == "skipped"
    assert by_ticker["RKLB"].reason == "max_open_positions_reached"
    assert [plan.symbol for plan in broker.submitted_plans] == ["CCJ"]
    assert report.portfolio_risk_after is not None
    assert report.portfolio_risk_after.active_slots_count == 3


def test_sector_heat_cap_and_broker_none_vs_zero_equity_contracts():
    # 1. max_sector_heat_pct skips sector-heavy candidate while admitting another sector
    broker_sector = FakeBroker(buying_power="10000.00", equity="10000.00")
    signals_sector = parse_forseti_payload([
        # Heat = 10 * (100 - 80) = 200 USD (2.0%) -> fits <= 2.5%
        _make_trade_signal_dict(
            ticker="NVDA", sector_tag="ai", entry_high=100.0, stop_loss=80.0,
            risk_reward=3.0, confidence=0.90, position_size_eur=1000.0,
        ),
        # Heat = 10 * (100 - 90) = 100 USD -> ai sector heat would be 3.0% > 2.5% -> sector_cap_reached
        _make_trade_signal_dict(
            ticker="AMD", sector_tag="ai", entry_high=100.0, stop_loss=90.0,
            risk_reward=2.5, confidence=0.85, position_size_eur=1000.0,
        ),
        # Heat = 10 * (100 - 90) = 100 USD in defence -> admitted
        _make_trade_signal_dict(
            ticker="LMT", sector_tag="defence", entry_high=100.0, stop_loss=90.0,
            risk_reward=2.0, confidence=0.80, position_size_eur=1000.0,
        ),
    ])
    sec_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.06"),
        max_positions_per_sector=5,
        max_sector_heat_pct=Decimal("0.025"),
        max_open_positions=6,
    )
    sec_report = execute_signals(signals_sector, broker=broker_sector, execute=False, risk_config=sec_cfg)
    sec_by_ticker = {item.ticker: item for item in sec_report.results}
    assert sec_by_ticker["NVDA"].outcome == "dry_run"
    assert sec_by_ticker["AMD"].outcome == "skipped"
    assert sec_by_ticker["AMD"].reason == "sector_cap_reached"
    assert sec_by_ticker["LMT"].outcome == "dry_run"

    # 2. broker=None (broker_checked=False): equity unknown -> equity checks skipped with note,
    #    while batch slot ranking + count caps still apply!
    none_signals = parse_forseti_payload([
        _make_trade_signal_dict(ticker="AAA", sector_tag="ai", risk_reward=1.6, confidence=0.60),
        _make_trade_signal_dict(ticker="ZZZ", sector_tag="ai", risk_reward=3.5, confidence=0.95),
        _make_trade_signal_dict(ticker="MMM", sector_tag="ai", risk_reward=2.5, confidence=0.80),
    ])
    none_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.01"),
        max_sector_heat_pct=Decimal("0.01"),
        max_positions_per_sector=1,
        max_open_positions=2,
        drawdown_throttle_pct=Decimal("0.01"),
        slot_ranking="risk_reward_x_confidence",
    )
    none_report = execute_signals(none_signals, broker=None, execute=False, risk_config=none_cfg)
    assert none_report.broker_checked is False
    assert none_report.portfolio_risk_before is None
    assert any("equity" in note.lower() for note in none_report.notes)
    none_by_ticker = {item.ticker: item for item in none_report.results}
    assert none_by_ticker["ZZZ"].outcome == "dry_run"
    assert none_by_ticker["MMM"].outcome == "skipped"
    assert none_by_ticker["MMM"].reason == "sector_cap_reached"
    assert none_by_ticker["AAA"].outcome == "skipped"
    assert none_by_ticker["AAA"].reason == "sector_cap_reached"

    # 3. broker_checked=True with equity <= 0 fails closed on heat checks
    zero_broker = FakeBroker(buying_power="10000.00", equity="0.00", portfolio_value="0.00")
    zero_report = execute_signals(
        parse_forseti_payload(_make_trade_signal_dict(ticker="NVDA")),
        broker=zero_broker,
        execute=False,
        risk_config=PortfolioRiskConfig(max_portfolio_heat_pct=Decimal("0.06")),
    )
    assert zero_report.results[0].outcome == "skipped"
    assert zero_report.results[0].reason == "portfolio_heat_cap_reached"


def test_drawdown_throttle_halt_vs_scale_risk_and_hwm_state_file(tmp_path: Path):
    hwm_path = tmp_path / "hwm.json"
    hwm_path.write_text(json.dumps({"peak_equity": "10000.00", "updated_at": "2026-12-01T00:00:00Z"}), encoding="utf-8")

    # Drawdown = (10000 - 9400) / 10000 = 6% >= 5% trigger
    broker = FakeBroker(buying_power="9400.00", equity="9400.00")
    long_trace = "t" * 130
    signals = parse_forseti_payload([
        # qty=11 -> scaled floor(11 * 0.5) = 5 shares; post-scaled heat = 5*(100-90)=50 (fits <= 60 cap)
        _make_trade_signal_dict(
            ticker="NVDA", sector_tag="ai", entry_high=100.0, stop_loss=90.0,
            risk_reward=3.0, confidence=0.90, position_size_eur=1100.0, trace_id=long_trace,
        ),
        # qty=1 -> scaled floor(1 * 0.5) = 0 -> skipped drawdown_throttle_active
        _make_trade_signal_dict(
            ticker="TINY", sector_tag="defence", entry_high=100.0, stop_loss=90.0,
            risk_reward=2.0, confidence=0.80, position_size_eur=100.0,
        ),
    ])

    scale_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.0064"),  # 9400 * 0.0064 = 60.16 USD (unscaled NVDA 110 would fail!)
        max_positions_per_sector=2,
        max_open_positions=6,
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="scale_risk",
        drawdown_risk_multiplier=Decimal("0.5"),
        hwm_state_path=hwm_path,
    )

    # Dry-run MUST NOT mutate hwm_path
    before_text = hwm_path.read_text(encoding="utf-8")
    dry_report = execute_signals(signals, broker=broker, execute=False, risk_config=scale_cfg)
    assert hwm_path.read_text(encoding="utf-8") == before_text
    assert dry_report.portfolio_risk_before is not None
    assert dry_report.portfolio_risk_before.drawdown_throttle_active is True

    dry_by_ticker = {item.ticker: item for item in dry_report.results}
    assert dry_by_ticker["NVDA"].outcome == "dry_run"
    assert dry_by_ticker["NVDA"].drawdown_throttle_applied is True
    assert dry_by_ticker["NVDA"].plan is not None
    assert dry_by_ticker["NVDA"].plan.qty == 5
    assert dry_by_ticker["NVDA"].plan.client_order_id.endswith("-dd")
    assert len(dry_by_ticker["NVDA"].plan.client_order_id) <= MAX_CLIENT_ORDER_ID_LENGTH
    assert dry_by_ticker["TINY"].outcome == "skipped"
    assert dry_by_ticker["TINY"].reason == "drawdown_throttle_active"

    # Halt mode skips NVDA
    halt_cfg = PortfolioRiskConfig(
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="halt",
        hwm_state_path=hwm_path,
    )
    halt_report = execute_signals(signals, broker=broker, execute=False, risk_config=halt_cfg)
    assert all(item.outcome == "skipped" and item.reason == "drawdown_throttle_active" for item in halt_report.results)

    # Execute mode updates HWM atomically when equity exceeds previous peak (redacted, no account_number)
    higher_broker = FakeBroker(buying_power="11200.00", equity="11200.00")
    exec_report = execute_signals(
        parse_forseti_payload(_make_trade_signal_dict(ticker="NVDA", position_size_eur=500.0)),
        broker=higher_broker,
        execute=True,
        risk_config=scale_cfg,
    )
    assert exec_report.results[0].outcome == "submitted"
    updated_hwm = json.loads(hwm_path.read_text(encoding="utf-8"))
    assert Decimal(updated_hwm["peak_equity"]) == Decimal("11200.00")
    assert "PA3PAPER001" not in hwm_path.read_text(encoding="utf-8")

    # Corrupt HWM JSON fails loudly with redacted ValueError
    corrupt_hwm = tmp_path / "corrupt-hwm.json"
    corrupt_hwm.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError) as exc_info:
        execute_signals(
            signals,
            broker=broker,
            execute=False,
            risk_config=PortfolioRiskConfig(hwm_state_path=corrupt_hwm),
        )
    assert "PA3PAPER001" not in str(exc_info.value)


def test_deterministic_slot_ranking_5_candidates_2_slots_and_312_score():
    broker = FakeBroker(buying_power="100000.00", equity="100000.00")
    # 5 valid trade candidates in non-alphabetical / reverse order competing for 2 open slots:
    # Winners by risk_reward * confidence:
    #   ZETA: 3.0 * 0.90 = 2.70 (#1)
    #   BETA: 2.5 * 0.80 = 2.00 (#2, beats DELTA 2.0*0.90=1.80? wait: tie-break test below)
    #   DELTA: 2.0 * 0.85 = 1.70
    #   GAMMA: 2.0 * 0.70 = 1.40
    #   ALPHA: 1.5 * 0.80 = 1.20
    # Plus an invalid/watchlist signal in the middle that goes to pre_slot_results without consuming slots.
    raw_signals = [
        _make_trade_signal_dict(ticker="ALPHA", sector_tag="ai", risk_reward=1.5, confidence=0.80),
        {"ticker": "WATCH1", "decision": "watchlist", "confidence": 0.99, "warnings": []},
        _make_trade_signal_dict(ticker="GAMMA", sector_tag="defence", risk_reward=2.0, confidence=0.70),
        _make_trade_signal_dict(ticker="ZETA", sector_tag="nuclear", risk_reward=3.0, confidence=0.90),
        _make_trade_signal_dict(ticker="DELTA", sector_tag="space", risk_reward=2.0, confidence=0.85),
        _make_trade_signal_dict(ticker="BETA", sector_tag="quantum", risk_reward=2.5, confidence=0.80),
    ]
    cfg = PortfolioRiskConfig(
        max_open_positions=2,
        max_positions_per_sector=2,
        max_portfolio_heat_pct=Decimal("0.50"),
        slot_ranking="risk_reward_x_confidence",
    )
    report = execute_signals(parse_forseti_payload(raw_signals), broker=broker, execute=False, risk_config=cfg)

    assert [item.ticker for item in report.results] == ["ZETA", "BETA", "DELTA", "GAMMA", "ALPHA", "WATCH1"]
    assert [(item.ticker, item.outcome, item.reason) for item in report.results] == [
        ("ZETA", "dry_run", "ready_to_submit"),
        ("BETA", "dry_run", "ready_to_submit"),
        ("DELTA", "skipped", "max_open_positions_reached"),
        ("GAMMA", "skipped", "max_open_positions_reached"),
        ("ALPHA", "skipped", "max_open_positions_reached"),
        ("WATCH1", "skipped", "decision_watchlist"),
    ]

    # #312 ranking_score / cross_sectional_score precedence + deterministic tie-breakers (-rr, -conf, ticker asc)
    ranked_312 = parse_forseti_payload([
        _make_trade_signal_dict(ticker="AAA", sector_tag="ai", risk_reward=3.0, confidence=0.95, ranking_score=0.50),
        _make_trade_signal_dict(
            ticker="ZZZ", sector_tag="defence", risk_reward=1.6, confidence=0.60, cross_sectional_score=0.95
        ),
        _make_trade_signal_dict(ticker="CCC", sector_tag="space", risk_reward=2.5, confidence=0.70, ranking_score=0.80),
        _make_trade_signal_dict(ticker="BBB", sector_tag="nuclear", risk_reward=2.5, confidence=0.70, ranking_score=0.80),
    ])
    report_312 = execute_signals(
        ranked_312,
        broker=broker,
        execute=False,
        risk_config=PortfolioRiskConfig(max_open_positions=3, slot_ranking="risk_reward_x_confidence"),
    )
    assert [item.ticker for item in report_312.results] == ["ZZZ", "BBB", "CCC", "AAA"]
    assert [item.outcome for item in report_312.results] == ["dry_run", "dry_run", "dry_run", "skipped"]


def test_lazy_universe_sector_lookup_graceful_fallback_and_snapshot_strategy_config_sync(tmp_path: Path):
    universe_calls = 0
    snapshot_payloads: list[dict[str, Any]] = []

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        nonlocal universe_calls
        if request.method == "GET" and request.url.path == "/universe":
            universe_calls += 1
            return httpx.Response(200, json={
                "universe_size": 2,
                "items": [
                    {"ticker": "NVDA", "sector_tag": "ai"},
                    {"ticker": "AMD", "sector_tag": "ai"},
                ],
            })
        if request.method == "POST" and request.url.path == "/backtests/trade-snapshots":
            body = json.loads(request.content.decode("utf-8"))
            snapshot_payloads.append(body)
            return httpx.Response(
                200,
                json=_sample_snapshot_response(ticker=body["ticker"], client_order_id=body["client_order_id"]),
            )
        return httpx.Response(404)

    # Open position MSFT has explicit override "ai"; NVDA & AMD have no sector_tag on signal -> resolved via GET /universe
    existing_msft = PaperPosition(
        symbol="MSFT",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("100.00"),
        current_price=Decimal("100.00"),
        market_value=Decimal("500.00"),
        unrealized_pl=Decimal("0.00"),
    )
    broker = FakeBroker(positions=[existing_msft])
    signals = parse_forseti_payload([
        _make_trade_signal_dict(ticker="NVDA", sector_tag=None, risk_reward=3.0, confidence=0.90),
        _make_trade_signal_dict(ticker="AMD", sector_tag=None, risk_reward=2.0, confidence=0.80),
    ])
    risk_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.06"),
        max_positions_per_sector=2,
        max_open_positions=6,
        slot_ranking="risk_reward_x_confidence",
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="scale_risk",
    )

    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(forseti_handler)) as forseti:
        report = execute_signals(
            signals,
            broker=broker,
            execute=True,
            forseti=forseti,
            risk_config=risk_cfg,
            sector_by_ticker={"MSFT": "ai"},
            pending_snapshot_dir=tmp_path,
        )

    assert universe_calls == 1
    by_ticker = {item.ticker: item for item in report.results}
    assert by_ticker["NVDA"].outcome == "submitted"
    assert by_ticker["AMD"].outcome == "skipped"
    assert by_ticker["AMD"].reason == "sector_cap_reached"
    assert len(snapshot_payloads) == 1
    synced_cfg = snapshot_payloads[0]["strategy_config"]
    assert synced_cfg["slot_ranking"] == "risk_reward_x_confidence"
    assert synced_cfg["max_positions_per_sector"] == 2
    assert Decimal(synced_cfg["max_portfolio_heat_pct"]) == Decimal("0.06")

    # Uncapped config omits strategy_config for backwards compatibility
    snapshot_payloads.clear()
    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(forseti_handler)) as forseti:
        execute_signals(
            parse_forseti_payload(_make_trade_signal_dict(ticker="CCJ", sector_tag="nuclear")),
            broker=FakeBroker(),
            execute=True,
            forseti=forseti,
            risk_config=PortfolioRiskConfig.uncapped(),
            pending_snapshot_dir=tmp_path,
        )
    assert "strategy_config" not in snapshot_payloads[0]

    # Graceful degradation when GET /universe returns 404
    def failing_universe_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not_found"})

    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(failing_universe_handler)) as no_uni:
        fallback_report = execute_signals(
            parse_forseti_payload(_make_trade_signal_dict(ticker="CCJ", sector_tag=None)),
            broker=FakeBroker(),
            execute=False,
            forseti=no_uni,
            risk_config=risk_cfg,
        )
    assert fallback_report.results[0].outcome == "dry_run"
    assert fallback_report.portfolio_risk_before is not None
    assert fallback_report.portfolio_risk_after is not None
    assert "unknown" in fallback_report.portfolio_risk_after.by_sector


def test_run_screen_and_trade_and_cli_portfolio_risk_rendering_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    screening = {
        "generated_at": "2026-12-09T00:15:00Z",
        "engine_version": "v1.rules.0",
        "items": [
            {"ticker": "AAA", "sector_tag": "ai", "status": "ok", "decision": "trade"},
            {"ticker": "BBB", "sector_tag": "ai", "status": "ok", "decision": "trade"},
            {"ticker": "CCC", "sector_tag": "ai", "status": "ok", "decision": "trade"},
            {"ticker": "DDD", "sector_tag": "defence", "status": "ok", "decision": "trade"},
        ],
    }
    forseti = FakeForsetiReader(
        screening_payload=screening,
        analyze_by_ticker={
            "AAA": _make_trade_signal_dict(ticker="AAA", sector_tag="ai", risk_reward=1.6, confidence=0.70),
            "BBB": _make_trade_signal_dict(ticker="BBB", sector_tag="ai", risk_reward=3.2, confidence=0.90),
            "CCC": _make_trade_signal_dict(ticker="CCC", sector_tag="ai", risk_reward=2.4, confidence=0.85),
            "DDD": _make_trade_signal_dict(ticker="DDD", sector_tag="defence", risk_reward=2.2, confidence=0.80),
        },
    )
    unbracketed_pos = PaperPosition(
        symbol="NVDA",
        qty=Decimal("10"),
        side="long",
        avg_entry_price=Decimal("200.00"),
        current_price=Decimal("200.00"),
        market_value=Decimal("2000.00"),
        unrealized_pl=Decimal("0.00"),
    )
    broker = FakeBroker(
        buying_power="10000.00",
        equity="9400.00",
        last_equity="10000.00",
        positions=[unbracketed_pos],
    )
    cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.06"),
        max_positions_per_sector=2,
        max_open_positions=6,
        slot_ranking="risk_reward_x_confidence",
        drawdown_throttle_pct=Decimal("0.05"),
        drawdown_throttle_mode="scale_risk",
        phase1_drawdown_cap_eur=Decimal("500.00"),
    )
    auto_report = run_screen_and_trade(
        forseti=forseti,
        broker=broker,
        execute=False,
        risk_config=cfg,
        sector_by_ticker={"NVDA": "nuclear"},
    )
    assert auto_report.execution_report is not None
    assert auto_report.execution_report.portfolio_risk_before is not None
    assert auto_report.execution_report.portfolio_risk_after is not None

    md = render_auto_markdown(auto_report)
    assert "Portfolio Risk" in md
    assert "sector_cap_reached" in md
    assert "unbracketed" in md.lower()
    assert "PA3PAPER001" not in md

    # CLI flags test with input file and --no-portfolio-caps vs explicit caps
    monkeypatch.delenv("ALPACA_PAPER_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_PAPER_API_SECRET", raising=False)
    input_file = tmp_path / "batch.json"
    input_file.write_text(
        json.dumps([
            _make_trade_signal_dict(ticker="AAA", sector_tag="ai", risk_reward=1.6, confidence=0.70),
            _make_trade_signal_dict(ticker="ZZZ", sector_tag="ai", risk_reward=3.0, confidence=0.90),
            _make_trade_signal_dict(ticker="MMM", sector_tag="ai", risk_reward=2.5, confidence=0.80),
        ]),
        encoding="utf-8",
    )
    rc_capped = cli_main.main([
        "--input-file", str(input_file),
        "--skip-broker-check",
        "--max-sector-positions", "1",
        "--max-open-positions", "2",
        "--slot-ranking", "risk_reward_x_confidence",
        "--json",
    ])
    assert rc_capped == 0
    capped_out = json.loads(capsys.readouterr().out)
    assert capped_out["results"][0]["ticker"] == "ZZZ"
    assert capped_out["results"][0]["outcome"] == "dry_run"
    assert capped_out["results"][1]["reason"] == "sector_cap_reached"

    rc_uncapped = cli_main.main([
        "--input-file", str(input_file),
        "--skip-broker-check",
        "--no-portfolio-caps",
        "--json",
    ])
    assert rc_uncapped == 0
    uncapped_out = json.loads(capsys.readouterr().out)
    assert uncapped_out["summary"]["dry_run"] == 3
    assert [item["ticker"] for item in uncapped_out["results"]] == ["AAA", "ZZZ", "MMM"]


def test_bug1_unfilled_bracket_held_stop_leg_does_not_mask_unbracketed_position():
    unbracketed_pos = PaperPosition(
        symbol="NVDA",
        qty=Decimal("10"),
        side="long",
        avg_entry_price=Decimal("100.00"),
        current_price=Decimal("100.00"),
        market_value=Decimal("1000.00"),
        unrealized_pl=Decimal("0.00"),
    )
    unfilled_bracket = PaperOrder(
        order_id="ord-new-nvda",
        client_order_id="forseti-nvda-new",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="10",
        filled_qty=Decimal("0"),
        status="new",
        time_in_force="gtc",
        order_class="bracket",
        limit_price="100.00",
        legs=(
            PaperOrder(
                order_id="leg-sl-held",
                client_order_id="",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="10",
                filled_qty=Decimal("0"),
                status="held",
                time_in_force="gtc",
                stop_price="99.00",
            ),
        ),
    )
    broker = FakeBroker(
        buying_power="10000.00",
        equity="10000.00",
        positions=[unbracketed_pos],
        orders=[unfilled_bracket],
    )
    report = execute_signals(
        [],
        broker=broker,
        execute=False,
        risk_config=PortfolioRiskConfig(unbracketed_stop_fallback_pct=Decimal("0.15")),
        sector_by_ticker={"NVDA": "ai"},
    )
    assert report.portfolio_risk_before is not None
    assert report.portfolio_risk_before.unbracketed_positions == ("NVDA",)
    assert report.portfolio_risk_before.open_positions_heat_usd == Decimal("150.00")
    assert report.portfolio_risk_before.open_orders_heat_usd == Decimal("10.00")


def test_bug2_filled_stop_leg_does_not_protect_partially_filled_entry_order():
    partial_order = PaperOrder(
        order_id="ord-part-nvda",
        client_order_id="forseti-nvda-part",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="10",
        filled_qty=Decimal("5"),
        status="partially_filled",
        time_in_force="gtc",
        order_class="bracket",
        limit_price="100.00",
        legs=(
            PaperOrder(
                order_id="leg-sl-filled",
                client_order_id="",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="5",
                filled_qty=Decimal("5"),
                status="filled",
                time_in_force="gtc",
                stop_price="90.00",
            ),
        ),
    )
    broker = FakeBroker(buying_power="10000.00", equity="10000.00", orders=[partial_order])
    report = execute_signals(
        [],
        broker=broker,
        execute=False,
        risk_config=PortfolioRiskConfig(unbracketed_stop_fallback_pct=Decimal("0.15")),
        sector_by_ticker={"NVDA": "ai"},
    )
    assert report.portfolio_risk_before is not None
    assert report.portfolio_risk_before.unbracketed_orders == ("NVDA",)
    assert report.portfolio_risk_before.open_orders_heat_usd == Decimal("75.00")


def test_bug3_signal_sector_tag_classifies_existing_position_without_forseti():
    existing_nvda = PaperPosition(
        symbol="NVDA",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("100.00"),
        current_price=Decimal("100.00"),
        market_value=Decimal("500.00"),
        unrealized_pl=Decimal("0.00"),
    )
    broker = FakeBroker(buying_power="10000.00", equity="10000.00", positions=[existing_nvda])
    signals = parse_forseti_payload([
        _make_trade_signal_dict(
            ticker="NVDA",
            sector_tag="ai",
            risk_reward=3.0,
            confidence=0.90,
            trace_id="trace-nvda-1",
        ),
        _make_trade_signal_dict(
            ticker="NVDA",
            sector_tag="ai",
            risk_reward=2.0,
            confidence=0.80,
            trace_id="trace-nvda-2",
        ),
    ])
    cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.50"),
        max_positions_per_sector=2,
        max_open_positions=6,
        slot_ranking="risk_reward_x_confidence",
    )
    report = execute_signals(
        signals,
        broker=broker,
        execute=False,
        allow_duplicate=True,
        forseti=None,
        sector_by_ticker=None,
        risk_config=cfg,
    )
    assert report.portfolio_risk_before is not None
    assert "ai" in report.portfolio_risk_before.by_sector
    assert report.portfolio_risk_before.by_sector["ai"].open_positions == 1
    assert [(item.outcome, item.reason) for item in report.results] == [
        ("dry_run", "ready_to_submit"),
        ("skipped", "sector_cap_reached"),
    ]


# ---------------------------------------------------------------------------
# M3: Sizing, TP1/TP2 split, nested/closed orders, fills, macro & lifecycle
# ---------------------------------------------------------------------------


def test_models_critic_cohort_and_new_dataclasses():
    from scripts.paper_trading.models import (
        AccountFillActivity,
        LifecycleAction,
        LifecycleReport,
        MacroSnapshot,
        derive_critic_cohort,
    )

    assert derive_critic_cohort(None) == "unknown"
    assert derive_critic_cohort(CriticSummary(status="completed", verdict="accept")) == "clean"
    assert derive_critic_cohort(
        CriticSummary(status="completed", verdict="revise", applied_confidence_penalty=Decimal("0.1"))
    ) == "penalized"

    signal = parse_forseti_payload({
        **_sample_trade_response(ticker="NVDA"),
        "critic_effect": {"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0},
    })[0]
    plan = build_order_plan(signal)
    assert isinstance(plan, BracketOrderPlan)
    assert plan.critic_cohort == "clean"
    assert plan.to_summary_dict()["critic_cohort"] == "clean"

    fill = AccountFillActivity(
        activity_id="act-1",
        symbol="NVDA",
        side="buy",
        qty=Decimal("5"),
        price=Decimal("120.50"),
        transaction_time=datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc),
        order_id="ord-1",
        order_status="filled",
    )
    assert fill.to_dict()["symbol"] == "NVDA"
    assert fill.to_dict()["price"] == "120.5000"

    macro = MacroSnapshot(obs_date=date(2026, 12, 9), vix=Decimal("16.5"), eur_usd=Decimal("1.085"))
    assert macro.to_dict() == {"obs_date": "2026-12-09", "vix": "16.5", "eur_usd": "1.085"}

    report = LifecycleReport(
        mode="execute",
        trading_date_et="2026-12-09",
        actions=(
            LifecycleAction(symbol="NVDA", action="canceled_stale_gtc", detail="canceled"),
            LifecycleAction(
                symbol="AMD",
                action="time_stop_close_failed_unprotected",
                detail="503 error",
                is_error=True,
            ),
        ),
    )
    assert report.has_failures is True
    assert report.to_dict()["has_failures"] is True


def test_planner_sizing_precedence_fx_and_tp2_split():
    from scripts.paper_trading.planner import build_order_plans

    # 1. Explicit shares >= 1 takes precedence over USD/EUR amounts
    raw_shares = _sample_trade_response(ticker="NVDA", position_size_eur=500.0)
    raw_shares["shares"] = 9
    raw_shares["position_size_usd"] = 1000.0
    sig_shares = parse_forseti_payload(raw_shares)[0]
    plan_shares = build_order_plan(sig_shares)
    assert isinstance(plan_shares, BracketOrderPlan)
    assert plan_shares.qty == 9

    # 2. position_size_usd takes precedence over position_size_eur * fx
    raw_usd = _sample_trade_response(ticker="NVDA", position_size_eur=100.0)
    raw_usd["position_size_usd"] = 620.0
    raw_usd["fx_usd_per_eur"] = 1.10
    sig_usd = parse_forseti_payload(raw_usd)[0]
    plan_usd = build_order_plan(sig_usd)
    assert isinstance(plan_usd, BracketOrderPlan)
    assert plan_usd.qty == 5  # floor(620 / 124)

    # 3. ScreeningResponse top-level fx_rate_eur_usd propagates to items
    screening = {
        "generated_at": "2026-12-09T00:15:00Z",
        "fx_rate_eur_usd": 1.10,
        "items": [
            {
                "ticker": "NVDA",
                "status": "ok",
                "decision": "trade",
                "entry_range": [120.0, 124.0],
                "stop_loss": 112.0,
                "take_profit": [145.0, 152.0],
                "position_size_eur": 700.0,  # 700 * 1.10 = 770 USD -> floor(770 / 124) = 6
            }
        ],
    }
    sig_fx = parse_forseti_payload(screening)[0]
    assert sig_fx.fx_usd_per_eur == Decimal("1.10")
    plan_fx = build_order_plan(sig_fx)
    assert isinstance(plan_fx, BracketOrderPlan)
    assert plan_fx.qty == 6

    # 4. Legacy EUR-only fallback still works
    assert compute_whole_shares(Decimal("868.00"), Decimal("124.00")) == 7

    # 5. Split TP1/TP2 plans with long trace_id preserve -tp1 / -tp2 within 128 chars
    long_trace = "x" * 130
    sig_split = parse_forseti_payload({
        **_sample_trade_response(ticker="NVDA", trace_id=long_trace),
        "shares": 7,
        "critic_effect": {"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0},
    })[0]
    split_plans = build_order_plans(sig_split, split_tp2=True, tp1_partial_exit_pct=Decimal("0.5"))
    assert isinstance(split_plans, list)
    assert len(split_plans) == 2
    p1, p2 = split_plans
    assert p1.qty == 3
    assert p2.qty == 4
    assert p1.take_profit_price == Decimal("145.00")
    assert p2.take_profit_price == Decimal("152.00")
    assert p1.limit_price == p2.limit_price == Decimal("124.00")
    assert p1.stop_loss_price == p2.stop_loss_price == Decimal("112.00")
    assert p1.critic_cohort == p2.critic_cohort == "clean"
    assert p1.time_stop_at == p2.time_stop_at == date(2026, 11, 2)
    assert p1.client_order_id.endswith("-tp1")
    assert p2.client_order_id.endswith("-tp2")
    assert len(p1.client_order_id) <= 128
    assert len(p2.client_order_id) <= 128

    # 6. No split when qty == 1 or take_profit_2 <= take_profit_1
    sig_one = parse_forseti_payload({**_sample_trade_response(ticker="NVDA"), "shares": 1})[0]
    single_plan = build_order_plans(sig_one, split_tp2=True)
    assert isinstance(single_plan, list)
    assert len(single_plan) == 1


def test_alpaca_client_nested_closed_fills_malformed_and_lifecycle_writes():
    captured_requests: list[tuple[str, str, dict[str, str], Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured_requests.append((request.method, request.url.path, params, body))

        if request.method == "GET" and request.url.path == "/v2/orders" and params.get("status") == "open":
            return httpx.Response(200, json=[{
                "id": "parent-open-1",
                "client_order_id": "forseti-nvda-1",
                "symbol": "NVDA",
                "side": "buy",
                "type": "limit",
                "qty": "5",
                "status": "new",
                "time_in_force": "gtc",
                "limit_price": "124.00",
                "created_at": "2026-12-01T14:30:00Z",
                "filled_qty": "0",
                "legs": [{
                    "id": "leg-tp-1",
                    "client_order_id": "uuid-tp",
                    "symbol": "NVDA",
                    "side": "sell",
                    "type": "limit",
                    "qty": "5",
                    "status": "held",
                    "time_in_force": "gtc",
                    "limit_price": "145.00",
                }],
            }])

        if request.method == "GET" and request.url.path == "/v2/orders" and params.get("status") == "closed":
            if "until" not in params:
                return httpx.Response(200, json=[
                    {
                        "id": "closed-1",
                        "client_order_id": "forseti-amd-1",
                        "symbol": "AMD",
                        "side": "buy",
                        "type": "limit",
                        "qty": "4",
                        "status": "filled",
                        "time_in_force": "gtc",
                        "created_at": "2026-12-05T14:30:00Z",
                        "filled_at": "not-a-timestamp",
                        "filled_qty": True,
                        "filled_avg_price": "NaN",
                        "legs": None,
                    },
                    {
                        "id": "closed-2",
                        "client_order_id": "forseti-msft-1",
                        "symbol": "MSFT",
                        "side": "buy",
                        "type": "limit",
                        "qty": "2",
                        "status": "filled",
                        "time_in_force": "gtc",
                        "created_at": "2026-12-02T14:30:00Z",
                        "filled_at": "2026-12-03T15:00:00Z",
                        "filled_qty": "2",
                        "filled_avg_price": "400.00",
                    },
                ])
            return httpx.Response(200, json=[
                {
                    "id": "closed-2",
                    "client_order_id": "forseti-msft-1",
                    "symbol": "MSFT",
                    "side": "buy",
                    "type": "limit",
                    "qty": "2",
                    "status": "filled",
                    "time_in_force": "gtc",
                    "created_at": "2026-12-02T14:30:00Z",
                },
                {
                    "id": "closed-3",
                    "client_order_id": "forseti-aapl-1",
                    "symbol": "AAPL",
                    "side": "buy",
                    "type": "limit",
                    "qty": "3",
                    "status": "canceled",
                    "time_in_force": "gtc",
                    "created_at": "2026-12-01T14:30:00Z",
                },
            ])

        if request.method == "GET" and request.url.path == "/v2/account/activities/FILL":
            if "page_token" not in params:
                return httpx.Response(200, json=[
                    {
                        "id": "fill-1",
                        "symbol": "MSFT",
                        "side": "buy",
                        "qty": "2",
                        "price": "400.00",
                        "transaction_time": "2026-12-03T15:00:00Z",
                        "order_id": "closed-2",
                        "order_status": "filled",
                    },
                    {
                        "id": "fill-bad",
                        "symbol": "BAD",
                        "side": "buy",
                        "qty": "Infinity",
                        "price": "10.00",
                    },
                ])
            return httpx.Response(200, json=[])

        if request.method == "DELETE" and request.url.path == "/v2/orders/ord-cancel":
            return httpx.Response(204)

        if request.method == "PATCH" and request.url.path == "/v2/orders/ord-sl":
            return httpx.Response(200, json={
                "id": "ord-sl-new",
                "client_order_id": "uuid-sl",
                "symbol": "NVDA",
                "side": "sell",
                "type": "stop",
                "qty": "4",
                "status": "accepted",
                "time_in_force": "gtc",
                "stop_price": body["stop_price"],
            })

        if request.method == "DELETE" and request.url.path == "/v2/positions/NVDA":
            return httpx.Response(200, json={
                "id": "ord-close-1",
                "client_order_id": "close-nvda",
                "symbol": "NVDA",
                "status": "accepted",
                "qty": "5",
            })

        return httpx.Response(404)

    creds = AlpacaCredentials(api_key="PK-TEST", api_secret="SEC-TEST")
    with AlpacaPaperClient(creds, transport=httpx.MockTransport(handler)) as client:
        open_orders = client.list_open_orders()
        assert len(open_orders) == 1
        assert len(open_orders[0].legs) == 1
        assert open_orders[0].legs[0].order_id == "leg-tp-1"

        closed_orders, truncated = client.list_closed_orders(limit=2, max_pages=1)
        assert truncated is True
        assert [o.order_id for o in closed_orders] == ["closed-1", "closed-2"]
        assert closed_orders[0].filled_at is None
        assert closed_orders[0].filled_qty is None
        assert closed_orders[0].filled_avg_price is None
        assert closed_orders[0].legs == ()

        closed_all, truncated_all = client.list_closed_orders(limit=2, max_pages=5)
        assert truncated_all is True  # page 2 had len == 2; page 3 would return 0 or stop on max_pages
        assert len(closed_all) == 3

        fills, fills_trunc = client.list_fill_activities(page_size=2, max_pages=1)
        assert fills_trunc is True
        assert len(fills) == 1
        assert fills[0].activity_id == "fill-1"

        client.cancel_order("ord-cancel")
        replaced = client.replace_order_stop("ord-sl", stop_price=Decimal("124.00"))
        assert replaced.stop_price == "124.00"
        closed_pos = client.close_position("nvda", qty=Decimal("5"))
        assert closed_pos.order_id == "ord-close-1"


def test_forseti_client_sizing_params_macro_and_snapshot_items():
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if request.url.path == "/analyze":
            return httpx.Response(200, json=_sample_trade_response(ticker="NVDA"))
        if request.url.path == "/screening":
            return httpx.Response(200, json=_sample_screening_response())
        if request.url.path == "/macro/latest":
            if request.headers.get("x-case") == "null-eur":
                return httpx.Response(200, json={"obs_date": "2026-12-09", "vix": 15.2, "eur_usd": None})
            return httpx.Response(200, json={"obs_date": "2026-12-09", "vix": 16.4, "eur_usd": 1.0842})
        if request.url.path == "/backtests/trade-snapshots":
            return httpx.Response(200, json={"items": [_sample_snapshot_response()], "total": 1})
        return httpx.Response(404)

    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(handler)) as client:
        client.analyze_ticker("NVDA")
        client.analyze_ticker(
            "NVDA",
            account_size_eur=12000.0,
            risk_percentage=0.015,
            max_position_size_eur=2500.0,
        )
        client.screen_universe(verbose=True)
        client.screen_universe(
            verbose=True,
            account_size_eur=12000.0,
            risk_percentage=0.01,
            max_position_size_eur=2000.0,
        )
        macro = client.get_latest_macro()
        items = client.list_trade_snapshot_items(account_mode="paper", limit=50)

    body_default = json.loads(captured_requests[0].content.decode("utf-8"))
    assert body_default == {"ticker": "NVDA"}
    body_sized = json.loads(captured_requests[1].content.decode("utf-8"))
    assert body_sized == {
        "ticker": "NVDA",
        "account_size_eur": 12000.0,
        "risk_percentage": 0.015,
        "max_position_size_eur": 2500.0,
    }
    assert "account_size_eur" not in captured_requests[2].url.params
    assert captured_requests[3].url.params["account_size_eur"] == "12000.0"
    assert captured_requests[3].url.params["risk_percentage"] == "0.01"
    assert captured_requests[3].url.params["max_position_size_eur"] == "2000.0"
    assert macro is not None
    assert macro.obs_date == date(2026, 12, 9)
    assert macro.vix == Decimal("16.4")
    assert macro.eur_usd == Decimal("1.0842")
    assert len(items) == 1

    # 404 or null eur_usd returns None cleanly
    with ForsetiApiClient(
        "https://forseti.local",
        transport=httpx.MockTransport(lambda _r: httpx.Response(404, json={"detail": "missing"})),
    ) as client_404:
        assert client_404.get_latest_macro() is None
        assert client_404.list_trade_snapshot_items() == []

    with ForsetiApiClient(
        "https://forseti.local",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"obs_date": "2026-12-09", "vix": 15.0, "eur_usd": None})
        ),
    ) as client_null:
        assert client_null.get_latest_macro() is None


class FakeLifecycleBroker:
    """In-memory LifecycleBroker stub for deterministic lifecycle reconciliation tests."""

    def __init__(
        self,
        *,
        positions: list[PaperPosition] | None = None,
        open_orders: list[PaperOrder] | None = None,
        closed_orders: list[PaperOrder] | None = None,
        closed_truncated: bool = False,
        fail_close_attempts: dict[str, int] | None = None,
    ) -> None:
        self.positions = list(positions or [])
        self.open_orders = list(open_orders or [])
        self.closed_orders = list(closed_orders or [])
        self.closed_truncated = closed_truncated
        self.fail_close_attempts = dict(fail_close_attempts or {})
        self.canceled_order_ids: list[str] = []
        self.replaced_stops: list[tuple[str, Decimal]] = []
        self.close_calls: list[str] = []

    def list_open_positions(self) -> list[PaperPosition]:
        return list(self.positions)

    def list_open_orders(self) -> list[PaperOrder]:
        return list(self.open_orders)

    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]:
        return list(self.closed_orders), self.closed_truncated

    def cancel_order(self, order_id: str) -> None:
        self.canceled_order_ids.append(order_id)
        self.open_orders = [o for o in self.open_orders if o.order_id != order_id]

    def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder:
        self.replaced_stops.append((order_id, stop_price))
        updated: list[PaperOrder] = []
        target: PaperOrder | None = None
        for order in self.open_orders:
            if order.order_id == order_id:
                target = PaperOrder(
                    order_id=order.order_id,
                    client_order_id=order.client_order_id,
                    symbol=order.symbol,
                    side=order.side,
                    order_type=order.order_type,
                    qty=order.qty,
                    status=order.status,
                    time_in_force=order.time_in_force,
                    limit_price=order.limit_price,
                    stop_price=f"{stop_price:.2f}",
                )
                updated.append(target)
            else:
                updated.append(order)
        self.open_orders = updated
        assert target is not None
        return target

    def close_position(self, symbol: str, *, qty: Decimal | None = None) -> SubmittedOrder:
        self.close_calls.append(symbol)
        remaining_failures = self.fail_close_attempts.get(symbol, 0)
        if remaining_failures > 0:
            self.fail_close_attempts[symbol] = remaining_failures - 1
            raise AlpacaApiError(f"temporary close error for {symbol}", status_code=503)
        self.positions = [p for p in self.positions if p.symbol != symbol]
        return SubmittedOrder(
            order_id=f"close-{symbol}",
            client_order_id="",
            symbol=symbol,
            status="accepted",
            qty=str(qty or "1"),
        )


def test_lifecycle_xnys_session_helpers_and_stale_gtc_orders():
    from scripts.paper_trading.lifecycle import (
        nth_trading_session_after,
        reconcile_lifecycle,
        trading_sessions_between,
    )

    # Friday 2026-12-04 -> Wednesday 2026-12-09 has Mon Dec 7, Tue Dec 8, Wed Dec 9 = 3 sessions
    assert trading_sessions_between(date(2026, 12, 4), date(2026, 12, 9)) == 3
    assert trading_sessions_between(date(2026, 12, 7), date(2026, 12, 7)) == 0
    assert nth_trading_session_after(date(2026, 12, 4), 3) == date(2026, 12, 9)

    stale_unfilled = PaperOrder(
        order_id="ord-stale",
        client_order_id="forseti-amd-1",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="5",
        status="new",
        time_in_force="gtc",
        limit_price="150.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),  # 2026-12-04 15:00 ET
        filled_qty=Decimal("0"),
    )
    stale_partial = PaperOrder(
        order_id="ord-partial",
        client_order_id="forseti-nvda-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="partially_filled",
        time_in_force="gtc",
        limit_price="120.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
    )
    fresh_order = PaperOrder(
        order_id="ord-fresh",
        client_order_id="forseti-lmt-1",
        symbol="LMT",
        side="buy",
        order_type="limit",
        qty="3",
        status="new",
        time_in_force="gtc",
        limit_price="400.00",
        created_at=datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc),  # 1 session old on Dec 9
        filled_qty=Decimal("0"),
    )

    now_utc = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)  # 2026-12-09 16:00 ET
    broker = FakeLifecycleBroker(open_orders=[stale_unfilled, stale_partial, fresh_order])

    dry_report = reconcile_lifecycle(broker=broker, execute=False, now_utc=now_utc)
    assert broker.canceled_order_ids == []
    assert [(a.symbol, a.action) for a in dry_report.actions] == [
        ("AMD", "would_cancel_stale_gtc"),
        ("NVDA", "stale_partial_fill"),
    ]

    exec_report = reconcile_lifecycle(broker=broker, execute=True, now_utc=now_utc)
    assert exec_report.has_failures is False
    assert broker.canceled_order_ids == ["ord-stale"]
    assert [(a.symbol, a.action) for a in exec_report.actions] == [
        ("AMD", "canceled_stale_gtc"),
        ("NVDA", "stale_partial_fill"),
    ]
    assert [o.order_id for o in exec_report.refreshed_orders] == ["ord-partial", "ord-fresh"]


def test_lifecycle_time_stop_snapshot_fallback_retry_and_breakeven():
    from scripts.paper_trading.lifecycle import (
        nth_trading_session_after,
        reconcile_lifecycle,
    )

    # 1. NVDA: matched via snapshot order_plan["time_stop_at"], retry close succeeds on 2nd attempt
    nvda_pos = PaperPosition(
        symbol="NVDA",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("120.00"),
        current_price=Decimal("130.00"),
        market_value=Decimal("650.00"),
        unrealized_pl=Decimal("50.00"),
    )
    nvda_sl_open = PaperOrder(
        order_id="nvda-sl-uuid",
        client_order_id="alpaca-uuid-sl",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="5",
        status="new",
        time_in_force="gtc",
        stop_price="112.00",
    )
    nvda_parent_closed = PaperOrder(
        order_id="nvda-parent-id",
        client_order_id="forseti-nvda-snap-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("5"),
        filled_avg_price=Decimal("120.00"),
        legs=(nvda_sl_open,),
    )

    # 2. AMD: already has pending market sell -> idempotent skip
    amd_pos = PaperPosition(
        symbol="AMD",
        qty=Decimal("4"),
        side="long",
        avg_entry_price=Decimal("150.00"),
        current_price=Decimal("155.00"),
        market_value=Decimal("620.00"),
        unrealized_pl=Decimal("20.00"),
    )
    amd_pending_close = PaperOrder(
        order_id="amd-close-pending",
        client_order_id="",
        symbol="AMD",
        side="sell",
        order_type="market",
        qty="4",
        status="new",
        time_in_force="day",
    )

    # 3. MSFT: no snapshot; has BOTH an ancient filled order (>40 sessions) and a recent one (2 sessions)
    # Must walk most recent filled_at descending and NOT trigger time stop!
    msft_pos = PaperPosition(
        symbol="MSFT",
        qty=Decimal("3"),
        side="long",
        avg_entry_price=Decimal("400.00"),
        current_price=Decimal("405.00"),
        market_value=Decimal("1215.00"),
        unrealized_pl=Decimal("15.00"),
    )
    msft_old_closed = PaperOrder(
        order_id="msft-old",
        client_order_id="forseti-msft-old",
        symbol="MSFT",
        side="buy",
        order_type="limit",
        qty="3",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 9, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("3"),
    )
    msft_recent_closed = PaperOrder(
        order_id="msft-recent",
        client_order_id="forseti-msft-recent",
        symbol="MSFT",
        side="buy",
        order_type="limit",
        qty="3",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("3"),
    )

    # 4. AAPL: split -tp1/-tp2 where -tp1 TP limit leg filled -> move -tp2 SL up to breakeven
    aapl_pos = PaperPosition(
        symbol="AAPL",
        qty=Decimal("4"),
        side="long",
        avg_entry_price=Decimal("200.126"),
        current_price=Decimal("220.00"),
        market_value=Decimal("880.00"),
        unrealized_pl=Decimal("79.50"),
    )
    aapl_tp1_parent = PaperOrder(
        order_id="aapl-tp1-parent",
        client_order_id="forseti-aapl-trace-1-tp1",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="4",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("4"),
        filled_avg_price=Decimal("200.126"),
        legs=(
            PaperOrder(
                order_id="aapl-tp1-leg",
                client_order_id="uuid-aapl-tp1",
                symbol="AAPL",
                side="sell",
                order_type="limit",
                qty="4",
                status="filled",
                time_in_force="gtc",
                limit_price="220.00",
            ),
        ),
    )
    aapl_tp2_sl_open = PaperOrder(
        order_id="aapl-tp2-sl-uuid",
        client_order_id="uuid-aapl-tp2-sl",
        symbol="AAPL",
        side="sell",
        order_type="stop",
        qty="4",
        status="new",
        time_in_force="gtc",
        stop_price="185.00",
    )
    aapl_tp2_parent = PaperOrder(
        order_id="aapl-tp2-parent",
        client_order_id="forseti-aapl-trace-1-tp2",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="4",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("4"),
        filled_avg_price=Decimal("200.126"),
        legs=(aapl_tp2_sl_open,),
    )

    snapshots = [
        {
            "client_order_id": "forseti-nvda-snap-1",
            "ticker": "NVDA",
            "submitted_at": "2026-10-01T15:00:00Z",
            "order_plan": {"time_stop_at": "2026-12-09"},
        },
        {
            "client_order_id": "forseti-amd-snap-1",
            "ticker": "AMD",
            "submitted_at": "2026-10-01T15:00:00Z",
            "order_plan": {"time_stop_at": "2026-12-08"},
        },
    ]

    broker = FakeLifecycleBroker(
        positions=[nvda_pos, amd_pos, msft_pos, aapl_pos],
        open_orders=[nvda_sl_open, amd_pending_close, aapl_tp2_sl_open],
        closed_orders=[
            nvda_parent_closed,
            msft_old_closed,
            msft_recent_closed,
            aapl_tp1_parent,
            aapl_tp2_parent,
        ],
        fail_close_attempts={"NVDA": 1},  # first close fails, retry succeeds
    )

    report = reconcile_lifecycle(
        broker=broker,
        snapshots=snapshots,
        execute=True,
        now_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
        trailing_stop_policy="breakeven_after_tp1",
    )
    assert report.has_failures is False
    assert broker.canceled_order_ids == ["nvda-sl-uuid"]
    assert broker.close_calls == ["NVDA", "NVDA"]
    assert broker.replaced_stops == [("aapl-tp2-sl-uuid", Decimal("200.13"))]
    assert [(a.symbol, a.action) for a in report.actions] == [
        ("NVDA", "closed_time_stop"),
        ("AMD", "skipped_close_already_pending"),
        ("AAPL", "moved_stop_breakeven"),
    ]

    # 5. Failure after canceling protective stops records time_stop_close_failed_unprotected
    failing_broker = FakeLifecycleBroker(
        positions=[nvda_pos],
        open_orders=[nvda_sl_open],
        closed_orders=[nvda_parent_closed],
        fail_close_attempts={"NVDA": 5},
    )
    fail_report = reconcile_lifecycle(
        broker=failing_broker,
        snapshots=snapshots,
        execute=True,
        now_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
    )
    assert fail_report.has_failures is True
    assert failing_broker.canceled_order_ids == ["nvda-sl-uuid"]
    assert failing_broker.close_calls == ["NVDA", "NVDA"]
    assert fail_report.actions[0].action == "time_stop_close_failed_unprotected"
    assert fail_report.actions[0].is_error is True

    # 6. Fallback 40th session date triggers close when no snapshot exists
    fallback_fill_date = date(2026, 10, 1)
    due_date = nth_trading_session_after(fallback_fill_date, 40)
    fallback_broker = FakeLifecycleBroker(
        positions=[msft_pos],
        closed_orders=[
            PaperOrder(
                order_id="msft-due",
                client_order_id="forseti-msft-due",
                symbol="MSFT",
                side="buy",
                order_type="limit",
                qty="3",
                status="filled",
                time_in_force="gtc",
                filled_at=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
                filled_qty=Decimal("3"),
            )
        ],
    )
    fallback_report = reconcile_lifecycle(
        broker=fallback_broker,
        snapshots=(),
        execute=False,
        now_utc=datetime(due_date.year, due_date.month, due_date.day, 20, 0, tzinfo=timezone.utc),
    )
    assert [(a.symbol, a.action) for a in fallback_report.actions] == [("MSFT", "would_close_time_stop")]


def test_lifecycle_partial_status_guard_and_open_parent_leg_index():
    from scripts.paper_trading.lifecycle import build_parent_leg_index, reconcile_lifecycle

    # 1. partially_filled with filled_qty=None -> stale_partial_fill (not canceled);
    #    pending_cancel -> skipped (not canceled)
    partial_no_qty = PaperOrder(
        order_id="ord-partial-no-qty",
        client_order_id="forseti-amd-1",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="5",
        status="partially_filled",
        time_in_force="gtc",
        limit_price="150.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=None,
    )
    pending_cancel_order = PaperOrder(
        order_id="ord-pending-cancel",
        client_order_id="forseti-lmt-1",
        symbol="LMT",
        side="buy",
        order_type="limit",
        qty="3",
        status="pending_cancel",
        time_in_force="gtc",
        limit_price="400.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    broker = FakeLifecycleBroker(open_orders=[partial_no_qty, pending_cancel_order])
    report = reconcile_lifecycle(
        broker=broker,
        execute=True,
        now_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
    )
    assert broker.canceled_order_ids == []
    assert [(a.symbol, a.action) for a in report.actions] == [("AMD", "stale_partial_fill")]

    # 2. open_orders parent legs are indexed in build_parent_leg_index without overriding closed parents
    open_parent = PaperOrder(
        order_id="open-parent-1",
        client_order_id="forseti-nvda-open-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="partially_filled",
        time_in_force="gtc",
        legs=(
            PaperOrder(
                order_id="open-leg-sl",
                client_order_id="uuid-open-sl",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="5",
                status="held",
                time_in_force="gtc",
                stop_price="110.00",
            ),
        ),
    )
    index = build_parent_leg_index(
        [],
        snapshots=[{"client_order_id": "forseti-nvda-open-1", "order_plan": {"time_stop_at": "2026-12-09"}}],
        open_orders=[open_parent],
    )
    assert "open-leg-sl" in index
    assert index["open-leg-sl"][0] == "forseti-nvda-open-1"
    assert index["open-leg-sl"][2] is not None


# ---------------------------------------------------------------------------
# M4: Realized P&L attribution, split-TP2 runner, FX sync, CLI & redaction
# ---------------------------------------------------------------------------


def test_attribution_exclusive_fifo_repeat_same_symbol_and_partial_fills():
    from scripts.paper_trading import AccountFillActivity, build_realized_attribution

    # Repeat NVDA trades: Trade #1 (clean, TP1 hit via parent.legs) and Trade #2 (penalized, SL hit via FIFO sell)
    # Plus a duplicate FILL activity matching Trade #1's sell leg (must NOT double-count!)
    nvda_leg_1 = PaperOrder(
        order_id="nvda-1-tp",
        client_order_id="uuid-nvda-1-tp",
        symbol="NVDA",
        side="sell",
        order_type="limit",
        qty="4",
        status="filled",
        time_in_force="gtc",
        limit_price="140.00",
        filled_at=datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("4"),
        filled_avg_price=Decimal("140.00"),
    )
    nvda_entry_1 = PaperOrder(
        order_id="nvda-1-buy",
        client_order_id="forseti-nvda-trace-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="4",
        status="filled",
        time_in_force="gtc",
        limit_price="120.00",
        filled_at=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("4"),
        filled_avg_price=Decimal("119.50"),  # favorable slippage: -0.50 USD/sh
        legs=(nvda_leg_1,),
    )
    nvda_entry_2 = PaperOrder(
        order_id="nvda-2-buy",
        client_order_id="forseti-nvda-trace-2",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="filled",
        time_in_force="gtc",
        limit_price="130.00",
        filled_at=datetime(2026, 11, 10, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("5"),
        filled_avg_price=Decimal("130.65"),  # +0.50% = +50 bps slippage
    )
    # Trade #2 exited in 2 partial pieces: 3 sh via closed stop order, 2 sh via standalone fill activity
    nvda_2_exit_part1 = PaperOrder(
        order_id="nvda-2-sl-part",
        client_order_id="uuid-nvda-2-sl",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="3",
        status="filled",
        time_in_force="gtc",
        stop_price="120.65",
        filled_at=datetime(2026, 11, 12, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("3"),
        filled_avg_price=Decimal("120.65"),
    )
    fills = [
        AccountFillActivity(
            activity_id="fill-nvda-1-tp-dup",
            symbol="NVDA",
            side="sell",
            qty=Decimal("4"),
            price=Decimal("140.00"),
            transaction_time=datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc),
            order_id="nvda-1-tp",
            order_status="filled",
        ),
        AccountFillActivity(
            activity_id="fill-nvda-2-part2",
            symbol="NVDA",
            side="sell",
            qty=Decimal("2"),
            price=Decimal("120.65"),
            transaction_time=datetime(2026, 11, 13, 15, 0, tzinfo=timezone.utc),
            order_id="nvda-2-extra-fill-order",
            order_status="filled",
        ),
    ]
    snapshots = [
        {
            "client_order_id": "forseti-nvda-trace-1",
            "trace_id": "trace-1",
            "order_plan": {
                "stop_loss_price": "109.50",
                "take_profit_price": "140.00",
                "take_profit_2": "150.00",
                "time_stop_at": "2026-12-30",
                "critic_cohort": "clean",
            },
        },
        {
            "client_order_id": "forseti-nvda-trace-2",
            "trace_id": "trace-2",
            "order_plan": {
                "stop_loss_price": "120.65",
                "take_profit_price": "155.00",
                "time_stop_at": "2027-01-08",
                "critic_cohort": "penalized",
            },
        },
    ]

    summary = build_realized_attribution(
        closed_orders=[nvda_entry_1, nvda_leg_1, nvda_entry_2, nvda_2_exit_part1],
        fill_activities=fills,
        open_positions=[],
        open_orders=[],
        snapshots=snapshots,
        trading_date_et=date(2026, 11, 16),
    )

    assert summary.total_closed_trades == 2
    assert summary.win_count == 1
    assert summary.loss_count == 1
    assert summary.win_rate == Decimal("0.5")
    # Trade 1: (140 - 119.50) * 4 = +82.00; Trade 2: (120.65 - 130.65) * 5 = -50.00 -> net +32.00
    assert summary.total_realized_pnl_usd == Decimal("32.00")
    assert summary.unmatched_closed_orders_count == 0
    assert summary.history_truncated is False

    t1, t2 = summary.trades
    assert t1.critic_cohort == "clean"
    assert t1.exit_reason == "TP1"
    assert t1.qty_filled == Decimal("4")
    assert t1.entry_slippage_usd == Decimal("-0.50")
    assert t1.realized_r_multiple == Decimal("2.05")  # (140 - 119.50) / (119.50 - 109.50)
    assert t1.holding_sessions == 2  # Nov 3, Nov 4

    assert t2.critic_cohort == "penalized"
    assert t2.qty_filled == Decimal("5")
    assert t2.realized_pnl_usd == Decimal("-50.00")
    assert t2.realized_r_multiple == Decimal("-1")
    assert t2.entry_slippage_bps == Decimal("50.0")
    assert t2.holding_sessions == 3  # Nov 11, Nov 12, Nov 13
    assert summary.by_critic_cohort["clean"]["win_count"] == 1
    assert summary.by_critic_cohort["penalized"]["loss_count"] == 1
    assert summary.by_exit_reason["TP1"]["count"] == 1


def test_attribution_exit_reasons_overdue_stale_unmatched_and_truncation():
    from scripts.paper_trading import build_realized_attribution

    # Closed trades covering TP2 (-tp2), time_stop (market >= time_stop_at), manual (market < time_stop_at),
    # and cancelled (canceled partial exit)
    tp2_leg = PaperOrder(
        order_id="aapl-tp2-leg",
        client_order_id="uuid-tp2",
        symbol="AAPL",
        side="sell",
        order_type="limit",
        qty="3",
        status="filled",
        time_in_force="gtc",
        limit_price="240.00",
        filled_at=datetime(2026, 11, 5, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("3"),
        filled_avg_price=Decimal("240.00"),
    )
    tp2_entry = PaperOrder(
        order_id="aapl-tp2-buy",
        client_order_id="forseti-aapl-trace-1-tp2",
        symbol="AAPL",
        side="buy",
        order_type="limit",
        qty="3",
        status="filled",
        time_in_force="gtc",
        limit_price="200.00",
        filled_at=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("3"),
        filled_avg_price=Decimal("200.00"),
        legs=(tp2_leg,),
    )
    ts_entry = PaperOrder(
        order_id="msft-buy",
        client_order_id="forseti-msft-ts",
        symbol="MSFT",
        side="buy",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        limit_price="400.00",
        filled_at=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("400.00"),
    )
    ts_exit = PaperOrder(
        order_id="msft-exit",
        client_order_id="close-msft",
        symbol="MSFT",
        side="sell",
        order_type="market",
        qty="2",
        status="filled",
        time_in_force="day",
        filled_at=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("410.00"),
    )
    manual_entry = PaperOrder(
        order_id="amd-buy",
        client_order_id="forseti-amd-manual",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        limit_price="150.00",
        filled_at=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("150.00"),
    )
    manual_exit = PaperOrder(
        order_id="amd-exit",
        client_order_id="",
        symbol="AMD",
        side="sell",
        order_type="market",
        qty="2",
        status="filled",
        time_in_force="day",
        filled_at=datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("152.00"),
    )
    canceled_entry = PaperOrder(
        order_id="meta-buy",
        client_order_id="forseti-meta-cancel",
        symbol="META",
        side="buy",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        limit_price="500.00",
        filled_at=datetime(2026, 11, 2, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("500.00"),
    )
    canceled_exit = PaperOrder(
        order_id="meta-exit",
        client_order_id="uuid-meta-exit",
        symbol="META",
        side="sell",
        order_type="limit",
        qty="2",
        status="canceled",
        time_in_force="gtc",
        filled_at=datetime(2026, 11, 3, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("1"),
        filled_avg_price=Decimal("505.00"),
    )
    orphan_sell = PaperOrder(
        order_id="orphan-sell-1",
        client_order_id="manual-orphan",
        symbol="TSLA",
        side="sell",
        order_type="market",
        qty="1",
        status="filled",
        time_in_force="day",
        filled_at=datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("1"),
        filled_avg_price=Decimal("250.00"),
    )

    # Open overdue position matched via parent.legs child UUID
    open_child_sl = PaperOrder(
        order_id="lmt-child-sl-uuid",
        client_order_id="uuid-lmt-sl",
        symbol="LMT",
        side="sell",
        order_type="stop",
        qty="2",
        status="new",
        time_in_force="gtc",
        stop_price="380.00",
    )
    lmt_open_parent = PaperOrder(
        order_id="lmt-parent",
        client_order_id="forseti-lmt-open",
        symbol="LMT",
        side="buy",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("400.00"),
        legs=(open_child_sl,),
    )
    lmt_pos = PaperPosition(
        symbol="LMT",
        qty=Decimal("2"),
        side="long",
        avg_entry_price=Decimal("400.00"),
        current_price=Decimal("410.00"),
        market_value=Decimal("820.00"),
        unrealized_pl=Decimal("20.00"),
    )
    stale_gtc = PaperOrder(
        order_id="ord-stale-gtc",
        client_order_id="forseti-pltr-stale",
        symbol="PLTR",
        side="buy",
        order_type="limit",
        qty="5",
        status="new",
        time_in_force="gtc",
        limit_price="50.00",
        created_at=datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    snapshots = [
        {"client_order_id": "forseti-msft-ts", "order_plan": {"time_stop_at": "2026-11-30"}},
        {"client_order_id": "forseti-amd-manual", "order_plan": {"time_stop_at": "2026-12-30"}},
        {"client_order_id": "forseti-lmt-open", "order_plan": {"time_stop_at": "2026-12-08"}},
    ]

    summary = build_realized_attribution(
        closed_orders=[
            tp2_entry,
            ts_entry,
            ts_exit,
            manual_entry,
            manual_exit,
            canceled_entry,
            canceled_exit,
            orphan_sell,
            lmt_open_parent,
        ],
        fill_activities=[],
        open_positions=[lmt_pos],
        open_orders=[open_child_sl, stale_gtc],
        snapshots=snapshots,
        trading_date_et=date(2026, 12, 9),
        stale_gtc_sessions=3,
        history_truncated=True,
    )

    reasons = {t.ticker: t.exit_reason for t in summary.trades}
    assert reasons == {
        "AAPL": "TP2",
        "MSFT": "time_stop",
        "AMD": "manual",
        "META": "cancelled",
    }
    assert summary.unmatched_closed_orders_count == 1
    assert summary.history_truncated is True
    assert len(summary.overdue_open_positions) == 1
    assert summary.overdue_open_positions[0].symbol == "LMT"
    assert summary.overdue_open_positions[0].client_order_id == "forseti-lmt-open"
    assert len(summary.stale_open_orders) == 1
    assert summary.stale_open_orders[0].order_id == "ord-stale-gtc"
    assert summary.to_dict()["history_truncated"] is True


def test_attribution_handles_malformed_and_missing_fields_safely():
    from scripts.paper_trading import build_realized_attribution

    malformed_entry = PaperOrder(
        order_id="bad-1",
        client_order_id="forseti-bad-1",
        symbol="BAD",
        side="buy",
        order_type="limit",
        qty="not-a-number",
        status="filled",
        time_in_force="gtc",
        limit_price="not-a-price",
        filled_at=None,
        filled_qty=None,
        filled_avg_price=None,
    )
    summary = build_realized_attribution(
        closed_orders=[malformed_entry],
        fill_activities=[],
        open_positions=[],
        open_orders=[],
        snapshots=[{"client_order_id": "forseti-bad-1", "order_plan": {"time_stop_at": "invalid-date"}}],
        trading_date_et=date(2026, 12, 9),
    )
    assert summary.total_closed_trades == 0
    assert summary.unmatched_closed_orders_count == 1


def test_runner_split_tp2_single_duplicate_check_combined_buying_power_and_snapshots():
    snapshot_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        snapshot_payloads.append(body)
        return httpx.Response(
            200,
            json=_sample_snapshot_response(
                ticker=body["ticker"],
                client_order_id=body["client_order_id"],
            ),
        )

    raw = _sample_trade_response(ticker="NVDA")
    raw["shares"] = 7
    raw["critic_effect"] = {"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0}
    signals = parse_forseti_payload([raw])

    # 1. Combined notional 7 * 124 = 868.00 fits inside 900.00 -> submits both -tp1 (3) and -tp2 (4)
    broker_ok = FakeBroker(buying_power="900.00")
    with ForsetiApiClient("https://forseti.local", transport=httpx.MockTransport(handler)) as forseti:
        report_ok = execute_signals(
            signals,
            broker=broker_ok,
            execute=True,
            forseti=forseti,
            split_tp2=True,
            tp1_partial_exit_pct=Decimal("0.5"),
        )

    assert len(broker_ok.submitted_plans) == 2
    assert [p.qty for p in broker_ok.submitted_plans] == [3, 4]
    assert [p.take_profit_price for p in broker_ok.submitted_plans] == [Decimal("145.00"), Decimal("152.00")]
    assert broker_ok.submitted_plans[0].client_order_id.endswith("-tp1")
    assert broker_ok.submitted_plans[1].client_order_id.endswith("-tp2")
    assert all(r.outcome == "submitted" for r in report_ok.results)
    assert len(snapshot_payloads) == 2
    assert snapshot_payloads[0]["order_plan"]["critic_cohort"] == "clean"
    assert snapshot_payloads[1]["order_plan"]["critic_cohort"] == "clean"

    # 2. Buying power 600.00 covers -tp1 (3*124=372) alone, but NOT combined 868 -> atomic reject, 0 orders!
    broker_short = FakeBroker(buying_power="600.00")
    report_short = execute_signals(
        signals,
        broker=broker_short,
        execute=True,
        split_tp2=True,
        tp1_partial_exit_pct=Decimal("0.5"),
    )
    assert broker_short.submitted_plans == []
    assert len(report_short.results) == 1
    assert report_short.results[0].outcome == "rejected"
    assert report_short.results[0].reason == "insufficient_buying_power"


def test_automation_equity_sync_macro_and_screening_fallback_and_missing_fx_skip():
    from scripts.paper_trading import MacroSnapshot

    broker = FakeBroker(buying_power="55000.00")  # equity=55000 USD

    # 1. /macro/latest eur_usd=1.10 -> account_size_eur=50000.0, max_position_size_eur=12500.0 (25%)
    forseti_macro = FakeForsetiReader(
        screening_payload=_screening_payload_multi(),
        analyze_by_ticker={
            "CLEAN": _sample_trade_response(ticker="CLEAN", position_size_eur=510.0),
            "PENAL": _sample_trade_response(ticker="PENAL", position_size_eur=612.0),
            "DOWN": {"ticker": "DOWN", "decision": "no_trade", "warnings": []},
        },
        macro_snapshot=MacroSnapshot(obs_date=date(2026, 12, 9), vix=Decimal("16.0"), eur_usd=Decimal("1.10")),
    )
    run_screen_and_trade(forseti=forseti_macro, broker=broker, execute=False, risk_percentage=0.01)
    assert forseti_macro.screen_sizing_calls == [
        {"account_size_eur": 50000.0, "risk_percentage": 0.01, "max_position_size_eur": 12500.0}
    ]
    assert forseti_macro.analyze_sizing_calls[0] == {
        "account_size_eur": 50000.0,
        "risk_percentage": 0.01,
        "max_position_size_eur": 12500.0,
    }

    # 2. /macro/latest 404 -> falls back to screening fx_rate_eur_usd and re-screens with equity sizing
    screening_with_fx = {**_screening_payload_multi(), "fx_rate_eur_usd": 1.10}
    forseti_screening_fx = FakeForsetiReader(
        screening_payload=screening_with_fx,
        analyze_by_ticker={
            "CLEAN": _sample_trade_response(ticker="CLEAN", position_size_eur=510.0),
            "PENAL": _sample_trade_response(ticker="PENAL", position_size_eur=612.0),
            "DOWN": {"ticker": "DOWN", "decision": "no_trade", "warnings": []},
        },
        macro_snapshot=ForsetiApiError("missing", status_code=404),
    )
    run_screen_and_trade(forseti=forseti_screening_fx, broker=broker, execute=False)
    assert forseti_screening_fx.screen_sizing_calls == [
        {"account_size_eur": None, "risk_percentage": None, "max_position_size_eur": None},
        {"account_size_eur": 50000.0, "risk_percentage": None, "max_position_size_eur": 12500.0},
    ]

    # 3. Both /macro/latest and screening FX absent -> skips equity sync cleanly with warning note
    forseti_no_fx = FakeForsetiReader(
        screening_payload={
            "generated_at": "2026-12-09T00:15:00Z",
            "engine_version": "v1.rules.0",
            "items": [{"ticker": "LMT", "status": "ok", "decision": "no_trade", "warnings": []}],
        },
        macro_snapshot=None,
    )
    report_no_fx = run_screen_and_trade(forseti=forseti_no_fx, broker=broker, execute=False)
    assert "equity_sync_skipped: missing_fx_rate" in report_no_fx.notes
    assert report_no_fx.has_failures is False


class FakeFullBroker(FakeLifecycleBroker):
    """Fake broker implementing both PaperBroker, LifecycleBroker, and attribution endpoints."""

    def __init__(
        self,
        *,
        account_number: str = "PA3SECRET999",
        equity: str = "55000.00",
        positions: list[PaperPosition] | None = None,
        open_orders: list[PaperOrder] | None = None,
        closed_orders: list[PaperOrder] | None = None,
        fill_activities: list[Any] | None = None,
        closed_truncated: bool = False,
        fills_truncated: bool = False,
        fail_close_attempts: dict[str, int] | None = None,
    ) -> None:
        super().__init__(
            positions=positions,
            open_orders=open_orders,
            closed_orders=closed_orders,
            closed_truncated=closed_truncated,
            fail_close_attempts=fail_close_attempts,
        )
        self.account = PaperAccount(
            account_number=account_number,
            status="ACTIVE",
            currency="USD",
            buying_power=Decimal(equity),
            cash=Decimal(equity),
            equity=Decimal(equity),
            portfolio_value=Decimal(equity),
            trading_blocked=False,
            account_blocked=False,
        )
        self.fill_activities = list(fill_activities or [])
        self.fills_truncated = fills_truncated
        self.submitted_plans: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
        return self.account

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        self.submitted_plans.append(plan)
        return SubmittedOrder(
            order_id=f"ord-{len(self.submitted_plans)}",
            client_order_id=plan.client_order_id,
            symbol=plan.symbol,
            status="accepted",
            qty=str(plan.qty),
            limit_price=f"{plan.limit_price:.2f}",
            leg_count=2,
        )

    def list_fill_activities(
        self,
        *,
        after: datetime | None = None,
        page_size: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[Any], bool]:
        return list(self.fill_activities), self.fills_truncated


def test_automation_lifecycle_integration_failure_propagation_and_markdown_sections():
    from scripts.paper_trading import MacroSnapshot

    nvda_pos = PaperPosition(
        symbol="NVDA",
        qty=Decimal("5"),
        side="long",
        avg_entry_price=Decimal("120.00"),
        current_price=Decimal("130.00"),
        market_value=Decimal("650.00"),
        unrealized_pl=Decimal("50.00"),
    )
    nvda_sl_open = PaperOrder(
        order_id="nvda-sl-open",
        client_order_id="uuid-nvda-sl",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="5",
        status="new",
        time_in_force="gtc",
        stop_price="112.00",
    )
    msft_closed_exit = PaperOrder(
        order_id="msft-tp-exit",
        client_order_id="uuid-msft-tp",
        symbol="MSFT",
        side="sell",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        limit_price="440.00",
        filled_at=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("440.00"),
    )
    msft_closed_buy = PaperOrder(
        order_id="msft-buy-1",
        client_order_id="forseti-msft-snap-1",
        symbol="MSFT",
        side="buy",
        order_type="limit",
        qty="2",
        status="filled",
        time_in_force="gtc",
        limit_price="400.00",
        filled_at=datetime(2026, 12, 4, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
        filled_avg_price=Decimal("400.00"),
        legs=(msft_closed_exit,),
    )
    snapshots = [
        {
            "client_order_id": "forseti-nvda-snap-1",
            "ticker": "NVDA",
            "order_plan": {"time_stop_at": "2026-12-09"},
        },
        {
            "client_order_id": "forseti-msft-snap-1",
            "ticker": "MSFT",
            "trace_id": "trace-msft-1",
            "order_plan": {
                "stop_loss_price": "380.00",
                "take_profit_price": "440.00",
                "critic_cohort": "clean",
            },
        },
    ]
    forseti = FakeForsetiReader(
        screening_payload={
            "generated_at": "2026-12-09T00:15:00Z",
            "engine_version": "v1.rules.0",
            "items": [{"ticker": "LMT", "status": "ok", "decision": "no_trade", "warnings": []}],
        },
        macro_snapshot=MacroSnapshot(obs_date=date(2026, 12, 9), vix=Decimal("15.0"), eur_usd=Decimal("1.10")),
        snapshot_items=snapshots,
    )
    nvda_parent_closed = PaperOrder(
        order_id="nvda-parent-1",
        client_order_id="forseti-nvda-snap-1",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="filled",
        time_in_force="gtc",
        filled_at=datetime(2026, 10, 1, 15, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("5"),
        legs=(nvda_sl_open,),
    )
    failing_broker = FakeFullBroker(
        positions=[nvda_pos],
        open_orders=[nvda_sl_open],
        closed_orders=[nvda_parent_closed, msft_closed_buy],
        closed_truncated=True,
        fail_close_attempts={"NVDA": 5},
    )

    report = run_screen_and_trade(
        forseti=forseti,
        broker=failing_broker,
        execute=True,
        now_utc=datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc),
    )
    assert report.has_failures is True
    assert report.lifecycle_report is not None
    assert report.attribution is not None
    assert report.attribution.total_closed_trades == 1
    assert report.attribution.history_truncated is True

    md = render_auto_markdown(report)
    assert "### Lifecycle Actions" in md
    assert "time_stop_close_failed_unprotected" in md
    assert "ERROR (UNPROTECTED)" in md
    assert "### Realized P&L & Order Attribution" in md
    assert "MSFT" in md
    assert "history_truncated=true" in md
    assert "PA3SECRET999" not in md

    as_dict = report.to_dict()
    assert as_dict["lifecycle"]["has_failures"] is True
    assert as_dict["attribution"]["total_closed_trades"] == 1


def test_cli_new_flags_status_attribution_redaction_and_makefile_env(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-STATUS-KEY-123")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "STATUS-SECRET-999")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-private.a.run.app")
    monkeypatch.setenv("FORSETI_API_ID_TOKEN", "eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.sig")

    def forseti_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/backtests/trade-snapshots":
            return httpx.Response(200, json={
                "items": [{
                    "client_order_id": "forseti-nvda-1",
                    "ticker": "NVDA",
                    "trace_id": "trace-nvda-status",
                    "order_plan": {
                        "stop_loss_price": "110.00",
                        "take_profit_price": "140.00",
                        "critic_cohort": "clean",
                    },
                }],
                "total": 1,
            })
        return httpx.Response(404)

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3STATUSSECRET",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "50000.00",
                "cash": "50000.00",
                "equity": "50000.00",
                "portfolio_value": "50000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path == "/v2/positions":
            return httpx.Response(200, json=[])
        if request.url.path == "/v2/orders" and params.get("status") == "open":
            return httpx.Response(200, json=[])
        if request.url.path == "/v2/orders" and params.get("status") == "closed":
            return httpx.Response(200, json=[{
                "id": "ord-buy-1",
                "client_order_id": "forseti-nvda-1",
                "symbol": "NVDA",
                "side": "buy",
                "type": "limit",
                "qty": "5",
                "status": "filled",
                "time_in_force": "gtc",
                "limit_price": "120.00",
                "filled_at": "2026-12-01T15:00:00Z",
                "filled_qty": "5",
                "filled_avg_price": "120.00",
                "legs": [{
                    "id": "ord-tp-1",
                    "client_order_id": "uuid-tp",
                    "symbol": "NVDA",
                    "side": "sell",
                    "type": "limit",
                    "qty": "5",
                    "status": "filled",
                    "time_in_force": "gtc",
                    "limit_price": "140.00",
                    "filled_at": "2026-12-05T15:00:00Z",
                    "filled_qty": "5",
                    "filled_avg_price": "140.00",
                }],
            }])
        if request.url.path == "/v2/account/activities/FILL":
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    original_forseti = cli_main.ForsetiApiClient
    original_alpaca = cli_main.AlpacaPaperClient
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(base_url, transport=httpx.MockTransport(forseti_handler), **kwargs),
    )
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=httpx.MockTransport(alpaca_handler), **kwargs),
    )

    assert cli_main.main(["--status"]) == 0
    text_out = capsys.readouterr().out
    assert "Realized P&L Attribution (1 closed" in text_out
    assert "Total Realized P/L: USD 100.00" in text_out
    for secret in ("PA3STATUSSECRET", "PK-STATUS-KEY-123", "STATUS-SECRET-999", "forseti-private.a.run.app"):
        assert secret not in text_out

    assert cli_main.main(["--status", "--json"]) == 0
    json_raw = capsys.readouterr().out
    parsed = json.loads(json_raw)
    assert "account_number" not in parsed["account"]
    assert parsed["attribution"]["total_closed_trades"] == 1
    assert parsed["attribution"]["total_realized_pnl_usd"] == "100.00"
    assert "PA3STATUSSECRET" not in json_raw

    # Verify all M4 CLI flags parse cleanly
    args = cli_main.build_parser().parse_args([
        "--screen-and-analyze",
        "--split-tp2",
        "--tp1-partial-exit-pct", "0.4",
        "--trailing-stop-policy", "breakeven_after_tp1",
        "--stale-gtc-sessions", "5",
        "--max-position-pct", "0.2",
        "--risk-percentage", "0.015",
        "--fx-usd-per-eur", "1.12",
        "--no-manage-lifecycle",
    ])
    assert args.split_tp2 is True
    assert args.tp1_partial_exit_pct == Decimal("0.4")
    assert args.trailing_stop_policy == "breakeven_after_tp1"
    assert args.stale_gtc_sessions == 5
    assert args.max_position_pct == 0.2
    assert args.risk_percentage == 0.015
    assert args.fx_usd_per_eur == 1.12
    assert args.no_manage_lifecycle is True

    # Verify Makefile paper-status target forwards Forseti env vars
    makefile_text = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8")
    status_section = makefile_text.split("paper-status: check-compose", 1)[1].split("\n\n", 1)[0]
    assert "FORSETI_API_BASE_URL" in status_section
    assert "FORSETI_API_BEARER_TOKEN" in status_section
    assert "FORSETI_API_ID_TOKEN" in status_section


# ---------------------------------------------------------------------------
# Fix 3: DEFAULT_STALE_GTC_SESSIONS = 2, reconcile_stale_gtc_orders, & runner
# ---------------------------------------------------------------------------


class FakeCancelBroker(FakeBroker):
    """FakeBroker supporting cancel_order for stale-GTC execute_signals tests."""

    def __init__(
        self,
        *,
        buying_power: str = "100000.00",
        equity: str | None = None,
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
        fail_symbols: set[str] | None = None,
        fail_cancel_order_ids: set[str] | None = None,
    ) -> None:
        super().__init__(
            buying_power=buying_power,
            equity=equity,
            positions=positions,
            orders=orders,
            fail_symbols=fail_symbols,
        )
        self.fail_cancel_order_ids = set(fail_cancel_order_ids or set())
        self.canceled_order_ids: list[str] = []

    def cancel_order(self, order_id: str) -> None:
        if order_id in self.fail_cancel_order_ids:
            raise AlpacaApiError(
                f"cancel rejected at https://paper-api.alpaca.markets for {order_id} PKABCDEFGHIJKLMNOP12",
                status_code=422,
                error_code=42210000,
            )
        self.canceled_order_ids.append(order_id)
        self.orders = [order for order in self.orders if order.order_id != order_id]


class _NoIoSentinel:
    """Test double that fails if any broker/reader method is invoked before validation."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"Unexpected I/O method call before validation: {name}")


def test_stale_gtc_default_sessions_and_validation_before_io():
    from scripts.paper_trading import (
        DEFAULT_STALE_GTC_SESSIONS as PKG_DEFAULT,
        build_realized_attribution,
        reconcile_stale_gtc_orders,
    )
    from scripts.paper_trading.lifecycle import (
        DEFAULT_STALE_GTC_SESSIONS,
        reconcile_lifecycle,
    )

    assert PKG_DEFAULT == 2
    assert DEFAULT_STALE_GTC_SESSIONS == 2
    assert inspect.signature(reconcile_stale_gtc_orders).parameters["stale_gtc_sessions"].default == 2
    assert inspect.signature(reconcile_lifecycle).parameters["stale_gtc_sessions"].default == 2
    assert inspect.signature(run_screen_and_trade).parameters["stale_gtc_sessions"].default == 2
    assert inspect.signature(execute_signals).parameters["stale_gtc_sessions"].default == 2
    assert inspect.signature(build_realized_attribution).parameters["stale_gtc_sessions"].default == 2
    assert cli_main.build_parser().parse_args(["--status"]).stale_gtc_sessions == 2

    sentinel: Any = _NoIoSentinel()
    for bad_sessions in (0, -1, True, False):
        with pytest.raises(ValueError, match="stale_gtc_sessions"):
            reconcile_stale_gtc_orders(
                open_orders=[],
                broker=sentinel,
                execute=True,
                stale_gtc_sessions=bad_sessions,
            )
        with pytest.raises(ValueError, match="stale_gtc_sessions"):
            reconcile_lifecycle(broker=sentinel, execute=False, stale_gtc_sessions=bad_sessions)
        with pytest.raises(ValueError, match="stale_gtc_sessions"):
            execute_signals([], broker=sentinel, execute=False, stale_gtc_sessions=bad_sessions)
        with pytest.raises(ValueError, match="stale_gtc_sessions"):
            run_screen_and_trade(forseti=sentinel, broker=sentinel, execute=False, stale_gtc_sessions=bad_sessions)
        with pytest.raises(ValueError, match="stale_gtc_sessions"):
            build_realized_attribution(
                closed_orders=[],
                fill_activities=[],
                open_positions=[],
                open_orders=[],
                snapshots=[],
                trading_date_et=date(2026, 12, 9),
                stale_gtc_sessions=bad_sessions,
            )


def test_reconcile_stale_gtc_orders_cancels_two_session_unfilled_and_preserves_protected_orders():
    from scripts.paper_trading.lifecycle import reconcile_stale_gtc_orders

    # Wed 2026-12-09 16:00 ET: Mon Dec 7 = 2 sessions old, Tue Dec 8 = 1 session old, Fri Dec 4 = 3 sessions old.
    now_utc = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
    two_session_new = PaperOrder(
        order_id="ord-2sess",
        client_order_id="forseti-amd-stale2",
        symbol="AMD",
        side="buy",
        order_type="limit",
        qty="5",
        status="new",
        time_in_force="gtc",
        limit_price="150.00",
        created_at=datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    one_session_fresh = PaperOrder(
        order_id="ord-1sess",
        client_order_id="forseti-lmt-fresh1",
        symbol="LMT",
        side="buy",
        order_type="limit",
        qty="3",
        status="new",
        time_in_force="gtc",
        limit_price="400.00",
        created_at=datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    two_session_partial = PaperOrder(
        order_id="ord-part2",
        client_order_id="forseti-nvda-part2",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="partially_filled",
        time_in_force="gtc",
        limit_price="120.00",
        created_at=datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("2"),
    )
    non_forseti_old = PaperOrder(
        order_id="ord-manual",
        client_order_id="manual-buy-1",
        symbol="MSFT",
        side="buy",
        order_type="limit",
        qty="2",
        status="new",
        time_in_force="gtc",
        limit_price="410.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    filled_bracket_tp_sell = PaperOrder(
        order_id="ord-tp-sell",
        client_order_id="forseti-aapl-tp",
        symbol="AAPL",
        side="sell",
        order_type="limit",
        qty="4",
        status="new",
        time_in_force="gtc",
        limit_price="240.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )
    filled_bracket_sl_sell = PaperOrder(
        order_id="ord-sl-sell",
        client_order_id="forseti-aapl-sl",
        symbol="AAPL",
        side="sell",
        order_type="stop",
        qty="4",
        status="new",
        time_in_force="gtc",
        stop_price="190.00",
        created_at=datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc),
        filled_qty=Decimal("0"),
    )

    orders = [
        two_session_new,
        one_session_fresh,
        two_session_partial,
        non_forseti_old,
        filled_bracket_tp_sell,
        filled_bracket_sl_sell,
    ]
    broker = FakeCancelBroker(orders=orders)

    dry_actions, dry_mutated = reconcile_stale_gtc_orders(
        open_orders=orders,
        broker=broker,
        execute=False,
        now_utc=now_utc,
    )
    assert dry_mutated is False
    assert broker.canceled_order_ids == []
    assert [(a.symbol, a.action) for a in dry_actions] == [
        ("AMD", "would_cancel_stale_gtc"),
        ("NVDA", "stale_partial_fill"),
    ]

    exec_actions, exec_mutated = reconcile_stale_gtc_orders(
        open_orders=orders,
        broker=broker,
        execute=True,
        now_utc=now_utc,
    )
    assert exec_mutated is True
    assert broker.canceled_order_ids == ["ord-2sess"]
    assert [(a.symbol, a.action) for a in exec_actions] == [
        ("AMD", "canceled_stale_gtc"),
        ("NVDA", "stale_partial_fill"),
    ]
    remaining_ids = [order.order_id for order in broker.orders]
    assert remaining_ids == ["ord-1sess", "ord-part2", "ord-manual", "ord-tp-sell", "ord-sl-sell"]


def _stale_gtc_forseti_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/screening":
        return httpx.Response(200, json={
            "generated_at": "2026-12-09T00:15:00Z",
            "engine_version": "v1.rules.0",
            "items": [{"ticker": "NVDA", "status": "ok", "decision": "trade", "checklist_score": 10}],
        })
    if request.url.path == "/analyze":
        return httpx.Response(200, json=_sample_trade_response(ticker="NVDA"))
    if request.url.path == "/macro/latest":
        return httpx.Response(200, json={"obs_date": "2026-12-09", "vix": 15.0, "eur_usd": 1.10})
    if request.url.path == "/backtests/trade-snapshots":
        return httpx.Response(200, json=_sample_snapshot_response(ticker="NVDA"))
    return httpx.Response(404)


def _stale_gtc_alpaca_handler(
    request: httpx.Request,
    *,
    delete_calls: list[str],
    fail_delete: bool,
) -> httpx.Response:
    params = dict(request.url.params)
    if request.url.path == "/v2/account":
        return httpx.Response(200, json={
            "account_number": "PA3STALECLI",
            "status": "ACTIVE",
            "currency": "USD",
            "buying_power": "50000.00",
            "cash": "50000.00",
            "equity": "50000.00",
            "portfolio_value": "50000.00",
            "trading_blocked": False,
            "account_blocked": False,
        })
    if request.url.path == "/v2/positions":
        return httpx.Response(200, json=[])
    if request.method == "GET" and request.url.path == "/v2/orders":
        if params.get("status") == "closed":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=[{
            "id": "ord-stale-cli",
            "client_order_id": "forseti-nvda-old",
            "symbol": "NVDA",
            "side": "buy",
            "type": "limit",
            "qty": "5",
            "status": "new",
            "time_in_force": "gtc",
            "limit_price": "110.00",
            "created_at": "2020-01-02T15:00:00Z",
            "filled_qty": "0",
        }])
    if request.method == "GET" and request.url.path == "/v2/account/activities/FILL":
        return httpx.Response(200, json=[])
    if request.method == "DELETE" and request.url.path == "/v2/orders/ord-stale-cli":
        delete_calls.append(request.url.path)
        if fail_delete:
            return httpx.Response(422, json={"code": 42210000, "message": "cancel failed"})
        return httpx.Response(204)
    return httpx.Response(404)


def _install_stale_gtc_cli_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_delete: bool = False,
) -> list[str]:
    delete_calls: list[str] = []
    forseti_transport = httpx.MockTransport(_stale_gtc_forseti_handler)
    alpaca_transport = httpx.MockTransport(
        lambda request: _stale_gtc_alpaca_handler(
            request,
            delete_calls=delete_calls,
            fail_delete=fail_delete,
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
    return delete_calls


def test_execute_signals_stale_gtc_dry_run_execute_reprice_and_failure_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    now_utc = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
    stale_nvda = PaperOrder(
        order_id="ord-stale-nvda",
        client_order_id="forseti-nvda-old",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="10",
        status="new",
        time_in_force="gtc",
        limit_price="100.00",
        created_at=datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc),  # 2 sessions old
        filled_qty=Decimal("0"),
        order_class="bracket",
        legs=(
            PaperOrder(
                order_id="leg-stale-sl",
                client_order_id="",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="10",
                status="held",
                time_in_force="gtc",
                stop_price="70.00",  # high heat (300 USD = 3% on 10k equity) + occupies the single slot
            ),
        ),
    )
    repriced_signal = parse_forseti_payload(
        _make_trade_signal_dict(
            ticker="NVDA",
            sector_tag="ai",
            entry_high=124.0,
            stop_loss=112.0,
            take_profit_1=145.0,
            position_size_eur=868.0,  # 7 sh * (124 - 112) = 84 USD heat
            trace_id="trace-nvda-reprice",
        )
    )
    risk_cfg = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.035"),  # 350 USD cap; stale (300) + new (84) = 384 would fail if not freed!
        max_positions_per_sector=1,
        max_open_positions=1,
        slot_ranking="risk_reward_x_confidence",
    )

    # 1. Dry-run previews cancellation without mutating broker
    dry_broker = FakeCancelBroker(buying_power="10000.00", equity="10000.00", orders=[stale_nvda])
    dry_report = execute_signals(
        repriced_signal,
        broker=dry_broker,
        execute=False,
        risk_config=risk_cfg,
        now_utc=now_utc,
    )
    assert dry_broker.canceled_order_ids == []
    assert dry_broker.submitted_plans == []
    assert [(a.symbol, a.action) for a in dry_report.lifecycle_actions] == [("NVDA", "would_cancel_stale_gtc")]
    assert any("would_cancel_stale_gtc" in note for note in dry_report.notes)
    assert dry_report.results[0].outcome == "skipped"
    assert dry_report.results[0].reason == "already_open_order"

    # 2. Execute cancels stale GTC order, refreshes open_orders, frees duplicate/slot/heat, and submits re-priced GTC
    exec_broker = FakeCancelBroker(buying_power="10000.00", equity="10000.00", orders=[stale_nvda])
    exec_report = execute_signals(
        repriced_signal,
        broker=exec_broker,
        execute=True,
        risk_config=risk_cfg,
        now_utc=now_utc,
    )
    assert exec_report.has_failures is False
    assert exec_broker.canceled_order_ids == ["ord-stale-nvda"]
    assert [(a.symbol, a.action) for a in exec_report.lifecycle_actions] == [("NVDA", "canceled_stale_gtc")]
    assert exec_report.portfolio_risk_before is not None
    assert exec_report.portfolio_risk_before.active_slots_count == 0
    assert exec_report.portfolio_risk_after is not None
    assert exec_report.portfolio_risk_after.active_slots_count == 1
    assert len(exec_broker.submitted_plans) == 1
    submitted_plan = exec_broker.submitted_plans[0]
    assert submitted_plan.symbol == "NVDA"
    assert submitted_plan.limit_price == Decimal("124.00")
    assert submitted_plan.time_in_force == "gtc"
    assert exec_report.results[0].outcome == "submitted"

    # 3. cancel_stale_gtc_failed sets has_failures=True and causes CLI to exit with code 1
    fail_broker = FakeCancelBroker(
        buying_power="10000.00",
        equity="10000.00",
        orders=[stale_nvda],
        fail_cancel_order_ids={"ord-stale-nvda"},
    )
    fail_report = execute_signals(
        repriced_signal,
        broker=fail_broker,
        execute=True,
        now_utc=now_utc,
    )
    assert fail_report.has_failures is True
    assert fail_report.lifecycle_actions[0].action == "cancel_stale_gtc_failed"
    assert fail_report.lifecycle_actions[0].is_error is True
    assert fail_report.to_dict()["lifecycle_actions"][0]["is_error"] is True
    rendered_fail = render_execution_report(fail_report)
    assert "cancel_stale_gtc_failed" in rendered_fail
    assert "PKABCDEFGHIJKLMNOP12" not in rendered_fail
    assert "paper-api.alpaca.markets" not in rendered_fail

    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")
    input_file = tmp_path / "repriced.json"
    input_file.write_text(json.dumps(_sample_trade_response(ticker="NVDA")), encoding="utf-8")
    delete_calls = _install_stale_gtc_cli_mocks(monkeypatch, fail_delete=True)

    rc = cli_main.main(["--input-file", str(input_file), "--execute"])
    cli_out = capsys.readouterr().out
    assert rc == 1
    assert delete_calls == ["/v2/orders/ord-stale-cli"]
    assert "cancel_stale_gtc_failed" in cli_out
    assert "PA3STALECLI" not in cli_out


def test_run_screen_and_trade_suppresses_duplicate_stale_gtc_in_execute_signals(
    monkeypatch: pytest.MonkeyPatch,
):
    from scripts.paper_trading import MacroSnapshot, automation as automation_mod

    now_utc = datetime(2026, 12, 9, 21, 0, tzinfo=timezone.utc)
    stale_nvda = PaperOrder(
        order_id="ord-stale-auto",
        client_order_id="forseti-nvda-old",
        symbol="NVDA",
        side="buy",
        order_type="limit",
        qty="5",
        status="new",
        time_in_force="gtc",
        limit_price="110.00",
        created_at=datetime(2026, 12, 7, 20, 0, tzinfo=timezone.utc),  # 2 sessions old
        filled_qty=Decimal("0"),
    )
    screening_payload = {
        "generated_at": "2026-12-09T00:15:00Z",
        "engine_version": "v1.rules.0",
        "items": [
            {"ticker": "NVDA", "sector_tag": "ai", "status": "ok", "decision": "trade", "checklist_score": 10},
        ],
    }
    seen_stale_args: list[int | None] = []
    real_execute_signals = automation_mod.execute_signals

    def _spy_execute_signals(*args: Any, **kwargs: Any) -> Any:
        seen_stale_args.append(kwargs.get("stale_gtc_sessions"))
        return real_execute_signals(*args, **kwargs)

    monkeypatch.setattr(automation_mod, "execute_signals", _spy_execute_signals)

    forseti = FakeForsetiReader(
        screening_payload=screening_payload,
        analyze_by_ticker={"NVDA": _sample_trade_response(ticker="NVDA")},
        macro_snapshot=MacroSnapshot(obs_date=date(2026, 12, 9), vix=Decimal("15.0"), eur_usd=Decimal("1.10")),
    )

    # 1. manage_lifecycle=True: lifecycle cancels once, execute_signals gets stale_gtc_sessions=None, NVDA re-submits
    broker_managed = FakeFullBroker(open_orders=[stale_nvda])
    report_managed = run_screen_and_trade(
        forseti=forseti,
        broker=broker_managed,
        execute=True,
        now_utc=now_utc,
        manage_lifecycle=True,
    )
    assert seen_stale_args == [None]
    assert broker_managed.canceled_order_ids == ["ord-stale-auto"]
    assert report_managed.lifecycle_report is not None
    assert [(a.symbol, a.action) for a in report_managed.lifecycle_report.actions] == [("NVDA", "canceled_stale_gtc")]
    assert report_managed.execution_report is not None
    assert report_managed.execution_report.lifecycle_actions == ()
    assert [p.symbol for p in broker_managed.submitted_plans] == ["NVDA"]
    assert broker_managed.submitted_plans[0].time_in_force == "gtc"

    # 2. manage_lifecycle=False: stale_gtc_sessions=None suppresses cancellation in BOTH phases
    seen_stale_args.clear()
    analyze_calls_before = len(forseti.analyze_calls)
    broker_unmanaged = FakeFullBroker(open_orders=[stale_nvda])
    report_unmanaged = run_screen_and_trade(
        forseti=forseti,
        broker=broker_unmanaged,
        execute=True,
        now_utc=now_utc,
        manage_lifecycle=False,
    )
    assert seen_stale_args == [None]
    assert len(forseti.analyze_calls) == analyze_calls_before
    assert broker_unmanaged.canceled_order_ids == []
    assert report_unmanaged.lifecycle_report is None
    assert report_unmanaged.stage2_analyzed_count == 0
    assert report_unmanaged.stage2_skipped_pre_analyze_count == 1
    assert len(report_unmanaged.pre_analyze_skips) == 1
    assert report_unmanaged.pre_analyze_skips[0].ticker == "NVDA"
    assert report_unmanaged.pre_analyze_skips[0].reason == "duplicate_symbol_pre_analyze"
    assert report_unmanaged.execution_report is not None
    assert report_unmanaged.execution_report.lifecycle_actions == ()
    assert report_unmanaged.execution_report.results == ()


def test_cli_no_manage_lifecycle_suppresses_stale_gtc_across_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-TEST-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "TEST-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    input_file = tmp_path / "signal.json"
    input_file.write_text(json.dumps(_sample_trade_response(ticker="NVDA")), encoding="utf-8")
    delete_calls = _install_stale_gtc_cli_mocks(monkeypatch)

    rc_direct = cli_main.main(["--input-file", str(input_file), "--execute", "--no-manage-lifecycle", "--json"])
    direct_out = json.loads(capsys.readouterr().out)
    assert rc_direct == 0
    assert delete_calls == []
    assert direct_out["lifecycle_actions"] == []
    assert direct_out["results"][0]["reason"] == "already_open_order"

    rc_auto = cli_main.main(["--screen-and-analyze", "--execute", "--no-manage-lifecycle", "--json"])
    auto_out = json.loads(capsys.readouterr().out)
    assert rc_auto == 0
    assert delete_calls == []
    assert auto_out["lifecycle"] is None
    assert auto_out["stage2_analyzed_count"] == 0
    assert auto_out["stage2_skipped_pre_analyze_count"] == 1
    assert auto_out["pre_analyze_skips"][0]["ticker"] == "NVDA"
    assert auto_out["pre_analyze_skips"][0]["reason"] == "duplicate_symbol_pre_analyze"
    assert auto_out["analyzed"] == []
    assert auto_out["execution"]["lifecycle_actions"] == []
    assert auto_out["execution"]["results"] == []


# ---------------------------------------------------------------------------
# Issue #327: Paper-Trading Sizing Equity Sync Across All Entry Points
# ---------------------------------------------------------------------------


def test_planner_parses_account_size_eur_from_analyze_and_screening_payloads():
    analyze_payload = _sample_trade_response(ticker="NVDA")
    analyze_payload["account_size_eur"] = 90909.09
    analyze_signals = parse_forseti_payload(analyze_payload)
    assert analyze_signals[0].account_size_eur == Decimal("90909.09")

    screening_payload = _sample_screening_response()
    screening_payload["account_size_eur"] = 50000.0
    screening_payload["items"][1]["account_size_eur"] = 12345.0
    screening_signals = parse_forseti_payload(screening_payload)
    assert screening_signals[0].account_size_eur == Decimal("50000.0")
    assert screening_signals[1].account_size_eur == Decimal("12345.0")


def _equity_sync_forseti_response(
    request: httpx.Request,
    *,
    macro_flag: dict[str, bool],
    analyze_requests: list[dict[str, Any]],
    screening_params: list[dict[str, str]],
) -> httpx.Response:
    if request.url.path == "/macro/latest":
        if not macro_flag["available"]:
            return httpx.Response(404)
        return httpx.Response(200, json={"obs_date": "2026-12-09", "vix": 16.0, "eur_usd": 1.10})
    if request.url.path == "/analyze":
        body = json.loads(request.content.decode("utf-8"))
        analyze_requests.append(body)
        if body["ticker"] == "LMT":
            return httpx.Response(200, json={"ticker": "LMT", "decision": "watchlist", "warnings": []})
        resp = _sample_trade_response(ticker=body["ticker"])
        resp["fx_usd_per_eur"] = 1.10
        resp["account_size_eur"] = body.get("account_size_eur", 10000.0)
        return httpx.Response(200, json=resp)
    if request.url.path == "/screening":
        screening_params.append(dict(request.url.params))
        payload = _sample_screening_response()
        payload["fx_usd_per_eur"] = 1.10
        payload["account_size_eur"] = float(request.url.params.get("account_size_eur", 10000.0))
        return httpx.Response(200, json=payload)
    if request.url.path == "/universe":
        return httpx.Response(200, json={"universe_size": 0, "items": []})
    return httpx.Response(404)


def _equity_sync_alpaca_response(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/v2/account":
        return httpx.Response(
            200,
            json={
                "account_number": "PA3SYNC01",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "110000.00",
                "cash": "110000.00",
                "equity": "110000.00",
                "portfolio_value": "110000.00",
                "trading_blocked": False,
                "account_blocked": False,
            },
        )
    if request.url.path in {"/v2/positions", "/v2/orders"}:
        return httpx.Response(200, json=[])
    return httpx.Response(404)


def _install_equity_sync_cli_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    macro_flag: dict[str, bool],
    analyze_requests: list[dict[str, Any]],
    screening_params: list[dict[str, str]],
) -> None:
    original_forseti = cli_main.ForsetiApiClient
    original_alpaca = cli_main.AlpacaPaperClient
    forseti_transport = httpx.MockTransport(
        lambda request: _equity_sync_forseti_response(
            request,
            macro_flag=macro_flag,
            analyze_requests=analyze_requests,
            screening_params=screening_params,
        )
    )
    alpaca_transport = httpx.MockTransport(_equity_sync_alpaca_response)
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


def test_cli_ticker_and_screening_sync_equity_and_fallback_fx(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-SYNC-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SYNC-SECRET")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti.local")

    analyze_requests: list[dict[str, Any]] = []
    screening_params: list[dict[str, str]] = []
    macro_flag = {"available": True}
    _install_equity_sync_cli_mocks(
        monkeypatch,
        macro_flag=macro_flag,
        analyze_requests=analyze_requests,
        screening_params=screening_params,
    )

    # 1. --ticker dry-run syncs equity from /macro/latest + forwards --max-position-pct & --risk-percentage
    rc_ticker = cli_main.main([
        "--ticker", "NVDA",
        "--max-position-pct", "0.2",
        "--risk-percentage", "0.015",
        "--json",
    ])
    assert rc_ticker == 0
    capsys.readouterr()
    assert analyze_requests == [
        {
            "ticker": "NVDA",
            "account_size_eur": 100000.0,
            "risk_percentage": 0.015,
            "max_position_size_eur": 20000.0,
        }
    ]

    # 2. --ticker multi-ticker when /macro/latest returns 404: scans tickers, finds FX on NVDA, re-queries trade only
    analyze_requests.clear()
    macro_flag["available"] = False
    rc_multi = cli_main.main(["--ticker", "LMT,NVDA", "--json"])
    assert rc_multi == 0
    capsys.readouterr()
    assert analyze_requests == [
        {"ticker": "LMT"},
        {"ticker": "NVDA"},
        {"ticker": "NVDA", "account_size_eur": 100000.0, "max_position_size_eur": 25000.0},
    ]

    # 3. --screening when /macro/latest returns 404: extracts FX from screening payload and re-queries once
    rc_screen = cli_main.main(["--screening", "--json"])
    assert rc_screen == 0
    capsys.readouterr()
    assert screening_params == [
        {},
        {"account_size_eur": "100000.0", "max_position_size_eur": "25000.0"},
    ]

    # 4. --skip-broker-check skips equity sync, logs note, and still forwards --risk-percentage
    analyze_requests.clear()
    rc_skip = cli_main.main(["--ticker", "NVDA", "--skip-broker-check", "--risk-percentage", "0.02", "--json"])
    skip_out = json.loads(capsys.readouterr().out)
    assert rc_skip == 0
    assert analyze_requests == [{"ticker": "NVDA", "risk_percentage": 0.02}]
    assert any("Equity sync skipped (broker unavailable)" in note for note in skip_out["notes"])


def test_cli_input_file_sizing_mismatch_protection_and_offline_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-FILE-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "FILE-SECRET")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    posted_orders: list[dict[str, Any]] = []

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(
                200,
                json={
                    "account_number": "PA3FILE01",
                    "status": "ACTIVE",
                    "currency": "USD",
                    "buying_power": "100000.00",
                    "cash": "100000.00",
                    "equity": "100000.00",
                    "portfolio_value": "100000.00",
                    "trading_blocked": False,
                    "account_blocked": False,
                },
            )
        if request.url.path in {"/v2/positions", "/v2/orders"} and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            posted_orders.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "ord-mismatch-override",
                    "client_order_id": body["client_order_id"],
                    "symbol": body["symbol"],
                    "status": "accepted",
                    "qty": body["qty"],
                    "limit_price": body["limit_price"],
                    "legs": [{}, {}],
                },
            )
        return httpx.Response(404)

    def forbidden_forseti(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline --input-file dry-run must not open ForsetiApiClient when URL is unset")

    original_alpaca = cli_main.AlpacaPaperClient
    original_forseti = cli_main.ForsetiApiClient
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=httpx.MockTransport(alpaca_handler), **kwargs),
    )
    monkeypatch.setattr(cli_main, "ForsetiApiClient", forbidden_forseti)

    mismatch_payload = _sample_trade_response(ticker="NVDA")
    mismatch_payload["fx_usd_per_eur"] = 1.10
    mismatch_payload["account_size_eur"] = 10000.0  # vs ~90909 EUR broker equity (>20% diff)
    mismatch_file = tmp_path / "mismatch.json"
    mismatch_file.write_text(json.dumps(mismatch_payload), encoding="utf-8")

    # 1. Offline dry-run with active broker warns cleanly without contacting Forseti API
    rc_dry = cli_main.main(["--input-file", str(mismatch_file), "--json"])
    dry_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert any("sizing_basis_mismatch" in note for note in dry_out["notes"])

    # 2. --execute refuses before submitting any broker order unless --allow-sizing-mismatch is set
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(
            base_url,
            transport=httpx.MockTransport(lambda _req: httpx.Response(404)),
            **kwargs,
        ),
    )
    rc_refused = cli_main.main(["--input-file", str(mismatch_file), "--execute"])
    err_out = capsys.readouterr().err
    assert rc_refused == 1
    assert "sizing_basis_mismatch" in err_out
    assert posted_orders == []

    # 3. --execute --allow-sizing-mismatch permits submission with warning note
    rc_override = cli_main.main([
        "--input-file", str(mismatch_file),
        "--execute",
        "--allow-sizing-mismatch",
        "--json",
    ])
    override_out = json.loads(capsys.readouterr().out)
    assert rc_override == 0
    assert len(posted_orders) == 1
    assert any("sizing_basis_mismatch" in note for note in override_out["notes"])

    # 4. Legacy payload omitting account_size_eur warns without blocking --execute
    legacy_payload = _sample_trade_response(ticker="AMD")
    legacy_payload["fx_usd_per_eur"] = 1.10
    legacy_file = tmp_path / "legacy.json"
    legacy_file.write_text(json.dumps(legacy_payload), encoding="utf-8")
    rc_legacy = cli_main.main(["--input-file", str(legacy_file), "--execute", "--json"])
    legacy_out = json.loads(capsys.readouterr().out)
    assert rc_legacy == 0
    assert len(posted_orders) == 2
    assert any(
        "sizing_basis_mismatch_suspected" in note or "sizing_basis_unverified" in note
        for note in legacy_out["notes"]
    )


@pytest.mark.parametrize("bad_account_size", [0.0, -5000.0])
def test_cli_input_file_rejects_non_positive_account_size_eur(
    bad_account_size: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    _clear_paper_risk_env(monkeypatch)
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-FILE-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "FILE-SECRET")
    monkeypatch.delenv("FORSETI_API_BASE_URL", raising=False)

    posted_orders: list[dict[str, Any]] = []

    def alpaca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(
                200,
                json={
                    "account_number": "PA3NONPOS",
                    "status": "ACTIVE",
                    "currency": "USD",
                    "buying_power": "100000.00",
                    "cash": "100000.00",
                    "equity": "100000.00",
                    "portfolio_value": "100000.00",
                    "trading_blocked": False,
                    "account_blocked": False,
                },
            )
        if request.url.path in {"/v2/positions", "/v2/orders"} and request.method == "GET":
            return httpx.Response(200, json=[])
        if request.method == "POST" and request.url.path == "/v2/orders":
            body = json.loads(request.content.decode("utf-8"))
            posted_orders.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "ord-nonpos-override",
                    "client_order_id": body["client_order_id"],
                    "symbol": body["symbol"],
                    "status": "accepted",
                    "qty": body["qty"],
                    "limit_price": body["limit_price"],
                    "legs": [{}, {}],
                },
            )
        return httpx.Response(404)

    original_alpaca = cli_main.AlpacaPaperClient
    original_forseti = cli_main.ForsetiApiClient
    monkeypatch.setattr(
        cli_main,
        "AlpacaPaperClient",
        lambda creds, **kwargs: original_alpaca(creds, transport=httpx.MockTransport(alpaca_handler), **kwargs),
    )
    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, **kwargs: original_forseti(
            base_url,
            transport=httpx.MockTransport(lambda _req: httpx.Response(404)),
            **kwargs,
        ),
    )

    payload = _sample_trade_response(ticker="NVDA")
    payload["fx_usd_per_eur"] = 1.10
    payload["account_size_eur"] = bad_account_size
    bad_file = tmp_path / "nonpositive.json"
    bad_file.write_text(json.dumps(payload), encoding="utf-8")

    rc_dry = cli_main.main(["--input-file", str(bad_file), "--json"])
    dry_out = json.loads(capsys.readouterr().out)
    assert rc_dry == 0
    assert any("sizing_basis_mismatch" in note for note in dry_out["notes"])

    rc_refused = cli_main.main(["--input-file", str(bad_file), "--execute"])
    err_out = capsys.readouterr().err
    assert rc_refused == 1
    assert "sizing_basis_mismatch" in err_out
    assert posted_orders == []

    rc_override = cli_main.main([
        "--input-file", str(bad_file),
        "--execute",
        "--allow-sizing-mismatch",
        "--json",
    ])
    override_out = json.loads(capsys.readouterr().out)
    assert rc_override == 0
    assert len(posted_orders) == 1
    assert any("sizing_basis_mismatch" in note for note in override_out["notes"])


def test_parse_signal_extracts_synthesizer_attribution_and_formats_skip_detail():
    payload = {
        "ticker": "NVDA",
        "decision": "watchlist",
        "confidence": 0.70,
        "warnings": [],
        "trace_id": "trace-skip-attr",
        "trace": {
            "critic_effect": {
                "status": "completed",
                "verdict": "accept",
                "applied_confidence_penalty": 0.05,
                "decision_changed": False,
                "proposed_decision": None,
            },
            "synthesizer_effect": {
                "contract": "typed",
                "prompt_version": "decision-synthesizer.v1",
                "fallback_used": False,
                "baseline_decision": "trade",
                "proposed_decision": "watchlist",
                "final_decision": "watchlist",
                "decision_changed": True,
                "downgrade_reason_codes": ["obj_001"],
                "validation_failures": [],
                "memo_hash": "abc123",
            },
        },
    }
    signals = parse_forseti_payload(payload)
    assert len(signals) == 1
    assert signals[0].synthesizer_decision_changed is True
    assert signals[0].synthesizer_proposed_decision == "watchlist"
    skipped = build_order_plan(signals[0])
    assert isinstance(skipped, SkippedSignal)
    assert skipped.reason == "decision_watchlist"
    assert "DecisionSynthesizer" in skipped.detail
    assert "Critic flagged" not in skipped.detail


def test_portfolio_risk_converts_usd_to_eur_for_phase1_cap_and_backtest_throttle():
    from scripts.paper_trading.portfolio_risk import (
        PortfolioAllocationTracker,
        build_portfolio_risk_snapshot,
        to_backtest_strategy_config_dict,
    )

    # €1000 cap at $1.20/€ equals $1200 USD: $1100 drawdown does not exceed cap, $1250 does.
    cfg = PortfolioRiskConfig(
        phase1_drawdown_cap_eur=Decimal("1000.00"),
        drawdown_throttle_usd=Decimal("600.00"),
    )
    account_under = PaperAccount(
        account_number="acct-fx-1",
        status="ACTIVE",
        currency="USD",
        equity=Decimal("8900.00"),
        cash=Decimal("8900.00"),
        buying_power=Decimal("8900.00"),
        portfolio_value=Decimal("8900.00"),
        last_equity=Decimal("10000.00"),
        account_blocked=False,
        trading_blocked=False,
    )
    snap_under, _ = build_portfolio_risk_snapshot(
        account=account_under,
        positions=[],
        open_orders=[],
        config=cfg,
        fx_usd_per_eur=Decimal("1.20"),
    )
    assert snap_under.drawdown_usd == Decimal("1100.00")
    assert snap_under.exceeds_phase1_cap is False

    # Adding $150 of new heat brings heat below $1200, while $1250 heat exceeds €1000 ($1200).
    tracker = PortfolioAllocationTracker.from_snapshot(
        snap_under,
        config=cfg,
        fx_usd_per_eur=Decimal("1.20"),
    )
    tracker.record_accepted(sector_tag="ai", candidate_heat_usd=Decimal("1150.00"))
    snap_after_under = tracker.to_snapshot()
    assert snap_after_under is not None
    assert snap_after_under.exceeds_phase1_cap is False

    tracker.record_accepted(sector_tag="ai", candidate_heat_usd=Decimal("100.00"))
    snap_after_over = tracker.to_snapshot()
    assert snap_after_over is not None
    assert snap_after_over.exceeds_phase1_cap is True

    # Backtest strategy config converts USD throttle ($600 / 1.20 = €500.00) instead of mislabeling USD.
    strategy_dict = to_backtest_strategy_config_dict(cfg, fx_usd_per_eur=Decimal("1.20"))
    assert strategy_dict is not None
    assert strategy_dict["drawdown_throttle_eur"] == "500.00"
    assert strategy_dict["phase1_max_drawdown_cap_eur"] == "1000.00"


def test_resolve_universe_sectors_records_diagnostic_note_on_failure():
    from scripts.paper_trading.runner import resolve_universe_sectors

    class _BrokenForseti:
        def list_universe(self):
            raise ForsetiApiError("https://forseti-api.run.app unavailable")

    notes: list[str] = []
    sectors = resolve_universe_sectors(_BrokenForseti(), notes=notes)
    assert sectors == {}
    assert len(notes) == 1
    assert "Universe sector lookup failed" in notes[0]
    assert "forseti-api.run.app" not in notes[0]
