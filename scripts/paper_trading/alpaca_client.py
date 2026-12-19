"""Paper-only HTTP client for Alpaca Trading API v2 (connects to TradingView's Trading Panel)."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse

import httpx

from scripts.paper_trading.models import (
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperOrderLeg,
    PaperPosition,
    SubmittedOrder,
)

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_PAPER_HOST = "paper-api.alpaca.markets"
ALPACA_LIVE_HOST = "api.alpaca.markets"
DEFAULT_ALPACA_TIMEOUT_SECONDS = 30.0


class UnsafeBrokerUrlError(ValueError):
    """Raised when a caller attempts to configure a non-paper Alpaca URL."""


class AlpacaApiError(RuntimeError):
    """Raised when Alpaca Paper Trading API returns an error or transport failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


@dataclass(frozen=True)
class AlpacaCredentials:
    """API credentials for Alpaca Paper Trading; repr intentionally redacts secret values."""

    api_key: str
    api_secret: str

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise ValueError("ALPACA_PAPER_API_KEY must not be empty.")
        if not self.api_secret.strip():
            raise ValueError("ALPACA_PAPER_API_SECRET must not be empty.")

    def __repr__(self) -> str:
        return "AlpacaCredentials(api_key='***', api_secret='***')"

    def auth_headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key.strip(),
            "APCA-API-SECRET-KEY": self.api_secret.strip(),
            "Accept": "application/json",
            "Content-Type": "application/json",
        }


def validate_paper_base_url(base_url: str) -> str:
    """Enforce that the broker URL targets Alpaca Paper Trading only, never live trading."""
    normalized = base_url.strip().rstrip("/")
    parsed = urlparse(normalized)
    hostname = (parsed.hostname or "").lower()

    if hostname == ALPACA_LIVE_HOST:
        raise UnsafeBrokerUrlError(
            f"Refusing live Alpaca endpoint ({base_url!r}); "
            f"this script is restricted to paper trading ({ALPACA_PAPER_BASE_URL})."
        )
    if parsed.scheme != "https" or hostname != ALPACA_PAPER_HOST or parsed.path not in ("", "/", "/v2"):
        raise UnsafeBrokerUrlError(
            f"Broker URL must be {ALPACA_PAPER_BASE_URL!r} (or with '/v2'; got {base_url!r})."
        )
    return ALPACA_PAPER_BASE_URL


class AlpacaPaperClient:
    """Client for Alpaca Paper Trading REST API v2."""

    def __init__(
        self,
        credentials: AlpacaCredentials,
        *,
        base_url: str = ALPACA_PAPER_BASE_URL,
        timeout_seconds: float = DEFAULT_ALPACA_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        validated_url = validate_paper_base_url(base_url)
        self._base_url = validated_url
        self._client = httpx.Client(
            base_url=validated_url,
            headers=credentials.auth_headers(),
            timeout=timeout_seconds,
            transport=transport,
        )

    def __enter__(self) -> AlpacaPaperClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def get_account(self) -> PaperAccount:
        """Fetch paper trading account status and balances via GET /v2/account."""
        payload = self._request_json("GET", "/v2/account")
        if not isinstance(payload, dict):
            raise AlpacaApiError("GET /v2/account returned a non-object JSON payload.")
        return PaperAccount(
            account_number=str(payload.get("account_number", "")),
            status=str(payload.get("status", "")),
            currency=str(payload.get("currency", "USD")),
            buying_power=Decimal(str(payload.get("buying_power", "0"))),
            cash=Decimal(str(payload.get("cash", "0"))),
            equity=Decimal(str(payload.get("equity", "0"))),
            portfolio_value=Decimal(str(payload.get("portfolio_value", "0"))),
            trading_blocked=bool(payload.get("trading_blocked", False)),
            account_blocked=bool(payload.get("account_blocked", False)),
            last_equity=_optional_decimal(payload.get("last_equity")),
        )

    def list_open_positions(self) -> list[PaperPosition]:
        """List currently open positions via GET /v2/positions."""
        payload = self._request_json("GET", "/v2/positions")
        if not isinstance(payload, list):
            raise AlpacaApiError("GET /v2/positions returned a non-list JSON payload.")
        return [
            PaperPosition(
                symbol=str(item["symbol"]).upper(),
                qty=Decimal(str(item.get("qty", "0"))),
                side=str(item.get("side", "long")),
                avg_entry_price=Decimal(str(item.get("avg_entry_price", "0"))),
                current_price=Decimal(str(item.get("current_price", "0"))),
                market_value=Decimal(str(item.get("market_value", "0"))),
                unrealized_pl=Decimal(str(item.get("unrealized_pl", "0"))),
            )
            for item in payload
            if isinstance(item, dict) and item.get("symbol")
        ]

    def list_open_orders(self) -> list[PaperOrder]:
        """List currently open orders via GET /v2/orders?status=open."""
        payload = self._request_json("GET", "/v2/orders", params={"status": "open", "nested": "true"})
        if not isinstance(payload, list):
            raise AlpacaApiError("GET /v2/orders returned a non-list JSON payload.")
        return [
            _parse_open_order(item)
            for item in payload
            if isinstance(item, dict) and item.get("symbol")
        ]

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        """Submit a bracket limit buy order via POST /v2/orders."""
        payload = self._request_json("POST", "/v2/orders", json_body=plan.to_alpaca_payload())
        if not isinstance(payload, dict):
            raise AlpacaApiError("POST /v2/orders returned a non-object JSON payload.")
        legs = payload.get("legs")
        return SubmittedOrder(
            order_id=str(payload.get("id", "")),
            client_order_id=str(payload.get("client_order_id", plan.client_order_id)),
            symbol=str(payload.get("symbol", plan.symbol)).upper(),
            status=str(payload.get("status", "accepted")),
            qty=str(payload.get("qty", plan.qty)),
            limit_price=_optional_str(payload.get("limit_price")),
            leg_count=len(legs) if isinstance(legs, list) else 0,
        )

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> Any:
        try:
            response = self._client.request(method, path, json=json_body, params=params)
        except httpx.HTTPError as exc:
            raise AlpacaApiError(
                f"Alpaca Paper API request {method} {path} failed: {exc.__class__.__name__}"
            ) from exc

        if response.status_code < 200 or response.status_code >= 300:
            code, detail = _extract_alpaca_error(response)
            raise AlpacaApiError(
                f"Alpaca Paper API {method} {path} returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                error_code=code,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise AlpacaApiError(
                f"Alpaca Paper API {method} {path} returned invalid JSON.",
                status_code=response.status_code,
            ) from exc


def _extract_alpaca_error(response: httpx.Response) -> tuple[int | None, str]:
    try:
        body = response.json()
    except ValueError:
        return None, response.reason_phrase or "unexpected error"
    if isinstance(body, dict):
        raw_code = body.get("code")
        error_code = int(raw_code) if isinstance(raw_code, int) else None
        message = body.get("message") or response.reason_phrase or "unexpected error"
        return error_code, str(message)
    return None, response.reason_phrase or "unexpected error"


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _parse_open_order(item: dict[str, Any]) -> PaperOrder:
    return PaperOrder(
        order_id=str(item.get("id", "")),
        client_order_id=str(item.get("client_order_id", "")),
        symbol=str(item["symbol"]).upper(),
        side=str(item.get("side", "")),
        order_type=str(item.get("type", "")),
        qty=str(item.get("qty") or "0"),
        status=str(item.get("status", "")),
        time_in_force=str(item.get("time_in_force", "")),
        limit_price=_optional_str(item.get("limit_price")),
        stop_price=_optional_str(item.get("stop_price")),
        filled_qty=str(item.get("filled_qty") or "0"),
        order_class=_optional_str(item.get("order_class")),
        legs=_parse_order_legs(item.get("legs"), fallback_symbol=str(item["symbol"]).upper()),
    )


def _parse_order_legs(raw_legs: Any, *, fallback_symbol: str) -> tuple[PaperOrderLeg, ...]:
    if not isinstance(raw_legs, list):
        return ()
    legs: list[PaperOrderLeg] = []
    for raw in raw_legs:
        if not isinstance(raw, dict):
            continue
        symbol = str(raw.get("symbol") or fallback_symbol).upper()
        legs.append(
            PaperOrderLeg(
                order_id=str(raw.get("id", "")),
                symbol=symbol,
                side=str(raw.get("side", "")),
                order_type=str(raw.get("type", "")),
                qty=str(raw.get("qty") or ""),
                status=str(raw.get("status", "")),
                filled_qty=str(raw.get("filled_qty") or "0"),
                limit_price=_optional_str(raw.get("limit_price")),
                stop_price=_optional_str(raw.get("stop_price")),
            )
        )
    return tuple(legs)
