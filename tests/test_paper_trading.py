"""Offline unit and CLI tests for scripts.paper_trading (no live network calls)."""
from __future__ import annotations

import ast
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
    PaperOrderLeg,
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
    assert status_json["account"]["account_number"] == "PA3CLI"
    assert "portfolio_risk" in status_json
    assert "PA3CLI" not in json.dumps(status_json["portfolio_risk"])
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
    ) -> None:
        self.screening_payload = screening_payload
        self.analyze_by_ticker = analyze_by_ticker or {}
        self.screen_calls: list[bool] = []
        self.analyze_calls: list[tuple[str, str | None, bool]] = []

    def screen_universe(self, *, verbose: bool = False) -> dict[str, Any]:
        self.screen_calls.append(verbose)
        return self.screening_payload

    def analyze_ticker(
        self,
        ticker: str,
        *,
        pipeline: str | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        self.analyze_calls.append((ticker, pipeline, include_trace))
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
    assert len(seen_auth) == 2
    assert all(header == "Bearer eyJhbGciOiJSUzI1NiJ9.eyJhdWQiOiJ0ZXN0In0.sig" for header in seen_auth)
    report_text = out_file.read_text(encoding="utf-8")
    assert report_text == captured.out
    assert "Forseti Automated Paper Trading Summary" in report_text
    for leaked in ("forseti-api-private.a.run.app", "eyJhbGciOi", "PK-TEST-KEY", "TEST-SECRET", "PA3SECRET99"):
        assert leaked not in report_text
        assert leaked not in captured.err


def test_ops_workflow_schedules_and_gates_paper_trade_job():
    ops_path = Path(__file__).resolve().parents[1] / ".github/workflows/ops.yml"
    workflow = yaml.safe_load(ops_path.read_text(encoding="utf-8"))
    on_block = workflow.get("on") or workflow.get(True)
    crons = [entry["cron"] for entry in on_block["schedule"]]
    assert "37 5 * * *" in crons
    assert "15 0 * * 2-6" in crons

    scorecard_if = workflow["jobs"]["scorecard"]["if"]
    assert "github.event.schedule == '37 5 * * *'" in scorecard_if
    assert "!inputs.run_paper_trade" in scorecard_if

    job = workflow["jobs"]["paper_trade"]
    assert "environment" not in job
    assert "github.event.schedule == '15 0 * * 2-6'" in job["if"]
    assert "inputs.run_paper_trade" in job["if"]

    steps = job["steps"]
    url_step = next(step for step in steps if step.get("id") == "service_url")
    assert "::add-mask::$url" in url_step["run"]
    token_step = next(step for step in steps if step.get("id") == "verifier_id_token")
    assert token_step["with"]["service_account"] == "${{ vars.GCP_VERIFIER_SA }}"
    assert token_step["with"]["token_format"] == "id_token"
    assert token_step["with"]["create_credentials_file"] is False

    run_step = next(step for step in steps if step.get("name") == "Run cloud screening and paper trading")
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
    assert orders[0].filled_qty == "4"
    assert orders[0].order_class == "bracket"
    assert len(orders[0].legs) == 2
    assert orders[0].legs[1] == PaperOrderLeg(
        order_id="leg-sl",
        symbol="NVDA",
        side="sell",
        order_type="stop",
        qty="10",
        status="held",
        filled_qty="0",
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
            filled_qty="2",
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
            filled_qty="0",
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
            filled_qty="4",
            status="partially_filled",
            time_in_force="gtc",
            order_class="bracket",
            limit_price="100.00",
            legs=(
                PaperOrderLeg(
                    order_id="leg-sl-amd",
                    symbol="AMD",
                    side="sell",
                    order_type="stop",
                    qty="10",
                    filled_qty="0",
                    status="held",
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
        filled_qty="0",
        status="new",
        time_in_force="gtc",
        order_class="bracket",
        limit_price="100.00",
        legs=(
            PaperOrderLeg(
                order_id="leg-sl-held",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="10",
                filled_qty="0",
                status="held",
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
        filled_qty="5",
        status="partially_filled",
        time_in_force="gtc",
        order_class="bracket",
        limit_price="100.00",
        legs=(
            PaperOrderLeg(
                order_id="leg-sl-filled",
                symbol="NVDA",
                side="sell",
                order_type="stop",
                qty="5",
                filled_qty="5",
                status="filled",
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
