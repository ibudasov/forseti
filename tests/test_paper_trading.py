"""Offline unit and CLI tests for scripts.paper_trading (no live network calls)."""
from __future__ import annotations

import io
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.paper_trading import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    BracketOrderPlan,
    ForsetiApiClient,
    ForsetiApiError,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SignalParseError,
    SkippedSignal,
    SubmittedOrder,
    UnsafeBrokerUrlError,
    build_order_plan,
    parse_forseti_payload,
    validate_paper_base_url,
)
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.planner import compute_whole_shares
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
        status: str = "ACTIVE",
        trading_blocked: bool = False,
        account_blocked: bool = False,
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
        fail_symbols: set[str] | None = None,
    ) -> None:
        self.account = PaperAccount(
            account_number="PA3PAPER001",
            status=status,
            currency="USD",
            buying_power=Decimal(buying_power),
            cash=Decimal(buying_power),
            equity=Decimal(buying_power),
            portfolio_value=Decimal(buying_power),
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
    assert "PA3TEST" in status_text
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
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PK-NEVER-PRINT-KEY")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "NEVER-PRINT-SECRET")
    monkeypatch.setenv("FORSETI_API_BEARER_TOKEN", "NEVER-PRINT-BEARER")

    forseti_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json=_sample_trade_response(ticker=json.loads(req.content)["ticker"]))
    )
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

    status_exit = cli_main.main(["--status", "--json"])
    status_captured = capsys.readouterr()
    assert status_exit == 0
    status_json = json.loads(status_captured.out)
    assert status_json["account"]["account_number"] == "PA3CLI"
    assert "PK-NEVER-PRINT-KEY" not in status_captured.out


def test_cli_rejects_live_alpaca_url_and_missing_execute_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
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
