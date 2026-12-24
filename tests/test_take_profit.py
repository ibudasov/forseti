"""Offline black-box acceptance tests for take-profit routing, broker logic, and CLI."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts import take_profit as take_profit_cli
from scripts.paper_trading import (
    ALPACA_LIVE_BASE_URL,
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    AlpacaTradingClient,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SubmittedOrder,
    UnsafeBrokerUrlError,
    validate_broker_base_url,
    validate_live_base_url,
    validate_paper_base_url,
)
from scripts.paper_trading.take_profit import (
    EnvironmentConfig,
    render_take_profit_markdown,
    render_take_profit_text,
    resolve_environment_config,
    take_profit_positions,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_account(
    *,
    account_number: str = "PA3SECRET999",
    status: str = "ACTIVE",
    trading_blocked: bool = False,
    account_blocked: bool = False,
) -> PaperAccount:
    return PaperAccount(
        account_number=account_number,
        status=status,
        currency="USD",
        buying_power=Decimal("50000.00"),
        cash=Decimal("50000.00"),
        equity=Decimal("50000.00"),
        portfolio_value=Decimal("50000.00"),
        trading_blocked=trading_blocked,
        account_blocked=account_blocked,
    )


def _make_position(
    symbol: str,
    unrealized_pl: str,
    *,
    qty: str = "5",
    side: str = "long",
) -> PaperPosition:
    return PaperPosition(
        symbol=symbol,
        qty=Decimal(qty),
        side=side,
        avg_entry_price=Decimal("100.00"),
        current_price=Decimal("110.00"),
        market_value=Decimal("550.00"),
        unrealized_pl=Decimal(unrealized_pl),
    )


def _make_order(
    order_id: str,
    symbol: str,
    *,
    side: str = "sell",
    order_type: str = "limit",
    status: str = "new",
    order_class: str | None = None,
    legs: tuple[PaperOrder, ...] = (),
) -> PaperOrder:
    return PaperOrder(
        order_id=order_id,
        client_order_id=f"cid-{order_id}",
        symbol=symbol,
        side=side,
        order_type=order_type,
        qty="5",
        status=status,
        time_in_force="gtc",
        limit_price="120.00" if order_type == "limit" else None,
        stop_price="90.00" if order_type == "stop" else None,
        order_class=order_class,
        legs=legs,
    )


class FakeTakeProfitBroker:
    """In-memory TakeProfitBroker stub for deterministic take-profit tests."""

    def __init__(
        self,
        *,
        account: PaperAccount | None = None,
        positions: list[PaperPosition] | None = None,
        orders: list[PaperOrder] | None = None,
        fail_close_symbols: set[str] | None = None,
        fail_cancel_ids: set[str] | None = None,
        close_error_sequence: dict[str, list[int]] | None = None,
    ) -> None:
        self.account = account or _make_account()
        self.positions = list(positions or [])
        self.orders = list(orders or [])
        self.fail_close_symbols = set(fail_close_symbols or ())
        self.fail_cancel_ids = set(fail_cancel_ids or ())
        self.close_error_sequence = {k: list(v) for k, v in (close_error_sequence or {}).items()}
        self.canceled_order_ids: list[str] = []
        self.closed_symbols: list[str] = []
        self.close_calls: list[tuple[str, bool]] = []

    def get_account(self) -> PaperAccount:
        return self.account

    def list_open_positions(self) -> list[PaperPosition]:
        return list(self.positions)

    def list_open_orders(self) -> list[PaperOrder]:
        return list(self.orders)

    def cancel_order(self, order_id: str) -> None:
        if order_id in self.fail_cancel_ids:
            raise AlpacaApiError(f"cannot cancel {order_id}", status_code=422)
        self.canceled_order_ids.append(order_id)

    def close_position(
        self,
        symbol: str,
        *,
        qty: Decimal | None = None,
        cancel_orders: bool = False,
    ) -> SubmittedOrder:
        self.close_calls.append((symbol, cancel_orders))
        pending_errors = self.close_error_sequence.get(symbol)
        if pending_errors:
            status_code = pending_errors.pop(0)
            raise AlpacaApiError(
                f"close failed ({status_code}) for {symbol}",
                status_code=status_code,
            )
        if symbol in self.fail_close_symbols:
            raise AlpacaApiError(
                f"close failed for {symbol} with PK1234567890ABCDEF https://secret.a.run.app",
                status_code=500,
            )
        self.closed_symbols.append(symbol)
        return SubmittedOrder(
            order_id=f"close-{symbol.lower()}",
            client_order_id=f"tp-close-{symbol.lower()}",
            symbol=symbol,
            status="accepted",
            qty=str(qty) if qty is not None else "5",
        )


def test_take_profit_closes_only_strictly_positive_positions_and_leaves_others_untouched():
    positions = [
        _make_position("NVDA", "125.50", side="long"),
        _make_position("MSFT", "0.01", side="long"),
        _make_position("TSLA", "42.00", qty="-3", side="short"),
        _make_position("AMD", "0.00", side="long"),
        _make_position("INTC", "-0.00", side="long"),
        _make_position("LMT", "-45.00", side="long"),
    ]
    orders = [
        _make_order("ord-amd-sell", "AMD", side="sell"),
        _make_order("ord-lmt-sell", "LMT", side="sell"),
    ]
    broker = FakeTakeProfitBroker(positions=positions, orders=orders)

    report = take_profit_positions(
        broker=broker,
        trading_environment="paper",
        execute=True,
        now_utc=datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc),
    )

    assert report.mode == "execute"
    assert report.trading_environment == "paper"
    assert report.has_failures is False
    assert report.closed_count == 3
    assert report.untouched_count == 3
    assert report.skipped_count == 0
    assert report.failed_count == 0
    assert report.total_profitable_unrealized_pl == Decimal("167.51")
    assert broker.closed_symbols == ["NVDA", "MSFT", "TSLA"]
    assert broker.canceled_order_ids == []

    outcomes = {item.symbol: item for item in report.results}
    for winner in ("NVDA", "MSFT", "TSLA"):
        assert outcomes[winner].outcome == "closed"
        assert outcomes[winner].reason == "closed_profitable_position"
        assert outcomes[winner].submitted_order is not None
    for loser in ("AMD", "INTC", "LMT"):
        assert outcomes[loser].outcome == "untouched"
        assert outcomes[loser].reason == "non_positive_unrealized_pl"
        assert outcomes[loser].is_error is False


def test_take_profit_dry_run_performs_zero_broker_writes():
    positions = [
        _make_position("NVDA", "80.00"),
        _make_position("AMD", "-10.00"),
    ]
    orders = [
        _make_order("ord-nvda-tp", "NVDA", side="sell"),
        _make_order("ord-amd-tp", "AMD", side="sell"),
    ]
    broker = FakeTakeProfitBroker(positions=positions, orders=orders)

    report = take_profit_positions(broker=broker, trading_environment="live", execute=False)

    assert report.mode == "dry_run"
    assert report.trading_environment == "live"
    assert report.dry_run_count == 1
    assert report.untouched_count == 1
    assert report.closed_count == 0
    assert report.has_failures is False
    assert broker.closed_symbols == []
    assert broker.canceled_order_ids == []


@pytest.mark.parametrize(
    "positions",
    [
        [],
        [_make_position("ZERO", "0.00"), _make_position("LOSS", "-25.50")],
        [_make_position("FLAT", "10.00", qty="0")],
    ],
)
def test_take_profit_completes_cleanly_with_no_profitable_positions(positions: list[PaperPosition]):
    broker = FakeTakeProfitBroker(positions=positions)
    report = take_profit_positions(broker=broker, trading_environment="paper", execute=True)

    assert report.has_failures is False
    assert report.closed_count == 0
    assert broker.closed_symbols == []
    assert broker.canceled_order_ids == []
    assert report.notes


def test_take_profit_cancels_blocking_exit_orders_skips_held_legs_and_pending_market_close():
    held_sl_leg = _make_order("leg-sl-held", "NVDA", side="sell", order_type="stop", status="held")
    bracket_tp = _make_order(
        "ord-nvda-tp",
        "NVDA",
        side="sell",
        order_type="limit",
        status="new",
        order_class="oco",
        legs=(held_sl_leg,),
    )
    nvda_entry_buy = _make_order("ord-nvda-buy", "NVDA", side="buy", order_type="limit", status="new")
    tsla_short_exit_buy = _make_order("ord-tsla-buy", "TSLA", side="buy", order_type="limit", status="new")
    tsla_short_sell = _make_order("ord-tsla-sell", "TSLA", side="sell", order_type="limit", status="new")
    aapl_pending_close = _make_order("ord-aapl-mkt", "AAPL", side="sell", order_type="market", status="accepted")
    amd_loser_sell = _make_order("ord-amd-sell", "AMD", side="sell", order_type="limit", status="new")

    positions = [
        _make_position("NVDA", "150.00", side="long"),
        _make_position("TSLA", "65.00", qty="-4", side="short"),
        _make_position("AAPL", "30.00", side="long"),
        _make_position("AMD", "-15.00", side="long"),
    ]
    broker = FakeTakeProfitBroker(
        positions=positions,
        orders=[
            bracket_tp,
            nvda_entry_buy,
            tsla_short_exit_buy,
            tsla_short_sell,
            aapl_pending_close,
            amd_loser_sell,
        ],
    )

    report = take_profit_positions(broker=broker, trading_environment="paper", execute=True)

    assert report.has_failures is False
    assert broker.canceled_order_ids == ["ord-nvda-tp", "ord-tsla-buy"]
    assert "leg-sl-held" not in broker.canceled_order_ids
    assert "ord-nvda-buy" not in broker.canceled_order_ids
    assert "ord-tsla-sell" not in broker.canceled_order_ids
    assert "ord-amd-sell" not in broker.canceled_order_ids
    assert broker.closed_symbols == ["NVDA", "TSLA"]

    by_symbol = {item.symbol: item for item in report.results}
    assert by_symbol["NVDA"].canceled_order_ids == ("ord-nvda-tp",)
    assert by_symbol["TSLA"].canceled_order_ids == ("ord-tsla-buy",)
    assert by_symbol["AAPL"].outcome == "skipped"
    assert by_symbol["AAPL"].reason == "close_already_pending"
    assert by_symbol["AMD"].outcome == "untouched"


def test_take_profit_isolates_partial_close_failures():
    positions = [
        _make_position("FAIL1", "90.00"),
        _make_position("WIN2", "45.00"),
    ]
    orders = [_make_order("ord-fail1-sell", "FAIL1", side="sell")]
    broker = FakeTakeProfitBroker(
        positions=positions,
        orders=orders,
        fail_close_symbols={"FAIL1"},
    )

    report = take_profit_positions(broker=broker, trading_environment="live", execute=True)

    assert report.has_failures is True
    assert report.failed_count == 1
    assert report.closed_count == 1
    assert broker.closed_symbols == ["WIN2"]

    by_symbol = {item.symbol: item for item in report.results}
    failed = by_symbol["FAIL1"]
    assert failed.outcome == "failed"
    assert failed.is_error is True
    assert failed.reason == "close_failed_unprotected"
    assert failed.canceled_order_ids == ("ord-fail1-sell",)
    assert "PK1234567890ABCDEF" not in failed.detail
    assert "secret.a.run.app" not in failed.detail
    assert by_symbol["WIN2"].outcome == "closed"


@pytest.mark.parametrize(
    "account_kwargs",
    [
        {"trading_blocked": True},
        {"account_blocked": True},
        {"status": "SUSPENDED"},
    ],
)
def test_take_profit_execute_aborts_on_blocked_or_inactive_account(account_kwargs: dict[str, Any]):
    broker = FakeTakeProfitBroker(
        account=_make_account(**account_kwargs),
        positions=[_make_position("NVDA", "100.00")],
        orders=[_make_order("ord-nvda-sell", "NVDA", side="sell")],
    )

    with pytest.raises(AlpacaApiError, match="blocked|inactive"):
        take_profit_positions(broker=broker, trading_environment="paper", execute=True)

    assert broker.canceled_order_ids == []
    assert broker.closed_symbols == []


def test_environment_config_routing_and_cross_environment_isolation():
    paper_env = {
        "ALPACA_PAPER_API_KEY": "PKPAPERKEY1234567890",
        "ALPACA_PAPER_API_SECRET": "paper-secret",
        "ALPACA_LIVE_API_KEY": "AKLIVEKEY12345678901",
        "ALPACA_LIVE_API_SECRET": "live-secret",
        "ALPACA_API_KEY": "PKGENERICKEY12345678",
        "ALPACA_API_SECRET": "generic-secret",
    }
    paper_cfg = resolve_environment_config("paper", env=paper_env)
    assert isinstance(paper_cfg, EnvironmentConfig)
    assert paper_cfg.trading_environment == "paper"
    assert paper_cfg.base_url == ALPACA_PAPER_BASE_URL
    assert paper_cfg.credentials.auth_headers()["APCA-API-KEY-ID"] == "PKPAPERKEY1234567890"

    live_cfg = resolve_environment_config("live", env=paper_env)
    assert live_cfg.trading_environment == "live"
    assert live_cfg.base_url == ALPACA_LIVE_BASE_URL
    assert live_cfg.credentials.auth_headers()["APCA-API-KEY-ID"] == "AKLIVEKEY12345678901"

    fallback_env = {
        "ALPACA_API_KEY": "PKENVSCOPED123456789",
        "ALPACA_API_SECRET": "env-scoped-secret",
    }
    assert resolve_environment_config("paper", env=fallback_env).base_url == ALPACA_PAPER_BASE_URL
    assert resolve_environment_config("live", env=fallback_env).base_url == ALPACA_LIVE_BASE_URL

    # Paper never falls back to ALPACA_LIVE_* and live never falls back to ALPACA_PAPER_*
    with pytest.raises(ValueError, match="ALPACA_PAPER_API_KEY"):
        resolve_environment_config(
            "paper",
            env={"ALPACA_LIVE_API_KEY": "AKLIVEONLY1234567890", "ALPACA_LIVE_API_SECRET": "live-only"},
        )
    with pytest.raises(ValueError, match="ALPACA_LIVE_API_KEY"):
        resolve_environment_config(
            "live",
            env={"ALPACA_PAPER_API_KEY": "PKPAPERONLY123456789", "ALPACA_PAPER_API_SECRET": "paper-only"},
        )

    # Half-configured credentials never leak secret values in error messages
    with pytest.raises(ValueError) as exc_info:
        resolve_environment_config("live", env={"ALPACA_LIVE_API_KEY": "AKSECRETVALUE1234567"})
    assert "AKSECRETVALUE1234567" not in str(exc_info.value)

    with pytest.raises(ValueError):
        resolve_environment_config("staging", env=fallback_env)


def test_url_validators_and_clients_enforce_environment_boundaries():
    assert validate_paper_base_url("https://paper-api.alpaca.markets/") == ALPACA_PAPER_BASE_URL
    assert validate_live_base_url("https://api.alpaca.markets/v2") == ALPACA_LIVE_BASE_URL
    assert validate_broker_base_url("https://paper-api.alpaca.markets", trading_environment="paper") == (
        ALPACA_PAPER_BASE_URL
    )
    assert validate_broker_base_url("https://api.alpaca.markets", trading_environment="live") == ALPACA_LIVE_BASE_URL

    with pytest.raises(UnsafeBrokerUrlError):
        validate_paper_base_url("https://api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError):
        validate_live_base_url("https://paper-api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError):
        validate_broker_base_url("https://api.alpaca.markets", trading_environment="paper")
    with pytest.raises(UnsafeBrokerUrlError):
        validate_broker_base_url("https://paper-api.alpaca.markets", trading_environment="live")
    with pytest.raises(UnsafeBrokerUrlError):
        validate_live_base_url("http://api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError):
        validate_live_base_url("https://evil.example.com")

    creds = AlpacaCredentials(api_key="PKTESTKEY12345678901", api_secret="secret-val")
    with pytest.raises(UnsafeBrokerUrlError):
        AlpacaPaperClient(creds, base_url="https://api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError):
        AlpacaTradingClient(creds, trading_environment="paper", base_url="https://api.alpaca.markets")
    with pytest.raises(UnsafeBrokerUrlError):
        AlpacaTradingClient(creds, trading_environment="live", base_url="https://paper-api.alpaca.markets")


def test_alpaca_trading_client_routes_http_requests_for_paper_and_live():
    recorded_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_urls.append(str(request.url))
        if request.method == "GET" and request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "LA9LIVE",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "25000.00",
                "cash": "25000.00",
                "equity": "25000.00",
                "portfolio_value": "25000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.method == "GET" and request.url.path == "/v2/positions":
            return httpx.Response(200, json=[{
                "symbol": "NVDA",
                "qty": "5",
                "side": "long",
                "avg_entry_price": "100.00",
                "current_price": "120.00",
                "market_value": "600.00",
                "unrealized_pl": "100.00",
            }])
        if request.method == "GET" and request.url.path == "/v2/orders":
            return httpx.Response(200, json=[])
        if request.method == "DELETE" and request.url.path == "/v2/positions/NVDA":
            return httpx.Response(200, json={
                "id": "close-1",
                "client_order_id": "tp-1",
                "symbol": "NVDA",
                "status": "accepted",
                "qty": "5",
            })
        return httpx.Response(404)

    creds = AlpacaCredentials(api_key="AKLIVEKEY12345678901", api_secret="live-secret-val")
    with AlpacaTradingClient(
        creds,
        trading_environment="live",
        transport=httpx.MockTransport(handler),
    ) as client:
        assert client.trading_environment == "live"
        assert client.base_url == ALPACA_LIVE_BASE_URL
        report = take_profit_positions(broker=client, trading_environment="live", execute=True)

    assert report.closed_count == 1
    assert any(url.startswith("https://api.alpaca.markets/v2/positions/NVDA") for url in recorded_urls)


def test_alpaca_trading_client_encodes_slash_symbols_and_supports_cancel_orders_param():
    recorded_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append((request.method, str(request.url)))
        if request.method == "DELETE" and request.url.raw_path.startswith(b"/v2/positions/BTC%2FUSD"):
            return httpx.Response(200, json={
                "id": "close-btc",
                "client_order_id": "tp-btc",
                "symbol": "BTC/USD",
                "status": "accepted",
                "qty": "0.5",
            })
        return httpx.Response(404)

    creds = AlpacaCredentials(api_key="PKTESTKEY12345678901", api_secret="secret-val")
    with AlpacaTradingClient(
        creds,
        trading_environment="paper",
        transport=httpx.MockTransport(handler),
    ) as client:
        submitted = client.close_position("BTC/USD", cancel_orders=True)

    assert submitted.symbol == "BTC/USD"
    assert recorded_requests == [
        ("DELETE", "https://paper-api.alpaca.markets/v2/positions/BTC%2FUSD?cancel_orders=true")
    ]


@pytest.mark.parametrize("bad_value", [None, "", "NaN", "Infinity", "not-a-number", True])
def test_alpaca_client_rejects_malformed_position_numeric_fields_with_alpaca_api_error(bad_value: Any):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/v2/positions":
            return httpx.Response(200, json=[{
                "symbol": "NVDA",
                "qty": "5",
                "side": "long",
                "avg_entry_price": "100.00",
                "current_price": "110.00",
                "market_value": "550.00",
                "unrealized_pl": bad_value,
            }])
        return httpx.Response(404)

    creds = AlpacaCredentials(api_key="PKTESTKEY12345678901", api_secret="secret-val")
    with AlpacaTradingClient(
        creds,
        trading_environment="paper",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(AlpacaApiError, match="unrealized_pl"):
            client.list_open_positions()


def test_take_profit_partially_filled_bracket_uses_cancel_orders_true():
    held_tp = _make_order("leg-tp-held", "NVDA", side="sell", order_type="limit", status="held")
    held_sl = _make_order("leg-sl-held", "NVDA", side="sell", order_type="stop", status="held")
    parent_buy = _make_order(
        "ord-nvda-entry",
        "NVDA",
        side="buy",
        order_type="limit",
        status="partially_filled",
        order_class="bracket",
        legs=(held_tp, held_sl),
    )
    broker = FakeTakeProfitBroker(
        positions=[_make_position("NVDA", "75.00")],
        orders=[parent_buy],
    )

    dry_report = take_profit_positions(broker=broker, trading_environment="paper", execute=False)
    assert dry_report.dry_run_count == 1
    assert "cancel_orders=true" in dry_report.results[0].detail

    exec_report = take_profit_positions(broker=broker, trading_environment="paper", execute=True)
    assert exec_report.has_failures is False
    assert exec_report.closed_count == 1
    assert broker.canceled_order_ids == []
    assert broker.close_calls == [("NVDA", True)]


@pytest.mark.parametrize("status_code", [403, 422])
def test_take_profit_retries_with_cancel_orders_true_on_403_or_422(status_code: int):
    broker = FakeTakeProfitBroker(
        positions=[_make_position("MSFT", "55.00")],
        close_error_sequence={"MSFT": [status_code]},
    )

    report = take_profit_positions(broker=broker, trading_environment="live", execute=True)

    assert report.has_failures is False
    assert report.closed_count == 1
    assert broker.close_calls == [("MSFT", False), ("MSFT", True)]


def test_take_profit_treats_http_404_concurrent_close_as_already_closed_skipped():
    broker = FakeTakeProfitBroker(
        positions=[_make_position("AAPL", "40.00"), _make_position("NVDA", "80.00")],
        close_error_sequence={"AAPL": [404]},
    )

    report = take_profit_positions(broker=broker, trading_environment="paper", execute=True)

    assert report.has_failures is False
    assert report.skipped_count == 1
    assert report.closed_count == 1
    assert report.failed_count == 0
    by_symbol = {item.symbol: item for item in report.results}
    assert by_symbol["AAPL"].outcome == "skipped"
    assert by_symbol["AAPL"].reason == "already_closed"
    assert by_symbol["AAPL"].is_error is False
    assert by_symbol["NVDA"].outcome == "closed"


@pytest.mark.parametrize(
    ("target_env", "expected_url", "expected_key"),
    [
        ("paper", ALPACA_PAPER_BASE_URL, "PKPAPERCLI1234567890"),
        ("live", ALPACA_LIVE_BASE_URL, "AKLIVECLI12345678901"),
    ],
)
def test_cli_routes_environment_writes_output_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target_env: str,
    expected_url: str,
    expected_key: str,
):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PKPAPERCLI1234567890")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "PAPER-SECRET-NEVER-LEAK")
    monkeypatch.setenv("ALPACA_LIVE_API_KEY", "AKLIVECLI12345678901")
    monkeypatch.setenv("ALPACA_LIVE_API_SECRET", "LIVE-SECRET-NEVER-LEAK")

    seen_client_args: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3SECRETACCOUNT",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "10000.00",
                "cash": "10000.00",
                "equity": "10000.00",
                "portfolio_value": "10000.00",
                "trading_blocked": False,
                "account_blocked": False,
            })
        if request.url.path == "/v2/positions":
            return httpx.Response(200, json=[
                {
                    "symbol": "NVDA",
                    "qty": "2",
                    "side": "long",
                    "avg_entry_price": "100.00",
                    "current_price": "115.00",
                    "market_value": "230.00",
                    "unrealized_pl": "30.00",
                },
                {
                    "symbol": "AMD",
                    "qty": "2",
                    "side": "long",
                    "avg_entry_price": "100.00",
                    "current_price": "95.00",
                    "market_value": "190.00",
                    "unrealized_pl": "-10.00",
                },
            ])
        if request.url.path == "/v2/orders":
            return httpx.Response(200, json=[])
        if request.method == "DELETE" and request.url.path == "/v2/positions/NVDA":
            return httpx.Response(200, json={
                "id": "ord-close-nvda",
                "client_order_id": "tp-nvda",
                "symbol": "NVDA",
                "status": "accepted",
                "qty": "2",
            })
        return httpx.Response(404)

    original_client = take_profit_cli.AlpacaTradingClient

    def fake_client_factory(creds: AlpacaCredentials, **kwargs: Any) -> AlpacaTradingClient:
        seen_client_args.append(
            {
                "key": creds.auth_headers()["APCA-API-KEY-ID"],
                "trading_environment": kwargs.get("trading_environment"),
                "base_url": kwargs.get("base_url"),
            }
        )
        return original_client(creds, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(take_profit_cli, "AlpacaTradingClient", fake_client_factory)

    md_path = tmp_path / "report.md"
    exit_code = take_profit_cli.main([
        "--environment", target_env,
        "--execute",
        "--markdown",
        "--output", str(md_path),
    ])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert seen_client_args == [{
        "key": expected_key,
        "trading_environment": target_env,
        "base_url": expected_url,
    }]
    md_text = md_path.read_text(encoding="utf-8")
    assert md_text == captured.out
    assert "NVDA" in md_text
    assert "AMD" in md_text
    for secret in (
        "PA3SECRETACCOUNT",
        "PKPAPERCLI1234567890",
        "AKLIVECLI12345678901",
        "PAPER-SECRET-NEVER-LEAK",
        "LIVE-SECRET-NEVER-LEAK",
    ):
        assert secret not in md_text

    json_exit = take_profit_cli.main(["--environment", target_env, "--json"])
    assert json_exit == 0
    json_out = capsys.readouterr().out
    parsed = json.loads(json_out)
    assert parsed["trading_environment"] == target_env
    assert parsed["mode"] == "dry_run"
    assert "account_number" not in json_out
    assert "PA3SECRETACCOUNT" not in json_out


def test_cli_returns_nonzero_on_blocked_account_partial_failure_and_redacts_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setenv("ALPACA_PAPER_API_KEY", "PKSECRETPAPER12345678")
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "SUPER-SECRET-VALUE")

    def blocked_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v2/account":
            return httpx.Response(200, json={
                "account_number": "PA3BLOCKED",
                "status": "ACTIVE",
                "currency": "USD",
                "buying_power": "0.00",
                "cash": "0.00",
                "equity": "0.00",
                "portfolio_value": "0.00",
                "trading_blocked": True,
                "account_blocked": False,
            })
        return httpx.Response(500)

    original_client = take_profit_cli.AlpacaTradingClient
    monkeypatch.setattr(
        take_profit_cli,
        "AlpacaTradingClient",
        lambda creds, **kwargs: original_client(creds, transport=httpx.MockTransport(blocked_handler), **kwargs),
    )

    rc = take_profit_cli.main(["--environment", "paper", "--execute"])
    err_out = capsys.readouterr().err
    assert rc == 1
    assert "PA3BLOCKED" not in err_out
    assert "PKSECRETPAPER12345678" not in err_out
    assert "SUPER-SECRET-VALUE" not in err_out

    # Also check renderers scrub sensitive tokens
    broker = FakeTakeProfitBroker(
        positions=[_make_position("FAIL", "10.00")],
        fail_close_symbols={"FAIL"},
    )
    report = take_profit_positions(broker=broker, trading_environment="paper", execute=True)
    rendered_text = render_take_profit_text(report)
    rendered_md = render_take_profit_markdown(report)
    for rendered in (rendered_text, rendered_md):
        assert "PK1234567890ABCDEF" not in rendered
        assert "secret.a.run.app" not in rendered


def test_take_profit_modules_have_zero_app_imports():
    targets = list((ROOT / "scripts" / "paper_trading").glob("*.py")) + [ROOT / "scripts" / "take_profit.py"]
    for py_file in sorted(targets):
        if not py_file.exists():
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("app"), f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("app"), f"{py_file.name} imports {node.module}"
