"""HTTP clients for Alpaca Trading API v2 (paper-only and environment-routed)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Self
from urllib.parse import quote, urlparse

import httpx

from scripts.paper_trading.models import (
    AccountFillActivity,
    AccountMode,
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SubmittedOrder,
)

ALPACA_PAPER_BASE_URL = "https://paper-api.alpaca.markets"
ALPACA_LIVE_BASE_URL = "https://api.alpaca.markets"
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


def validate_live_base_url(base_url: str) -> str:
    """Enforce that the broker URL targets Alpaca Live Trading only, never paper or untrusted hosts."""
    normalized = base_url.strip().rstrip("/")
    parsed = urlparse(normalized)
    hostname = (parsed.hostname or "").lower()

    if hostname == ALPACA_PAPER_HOST:
        raise UnsafeBrokerUrlError(
            f"Refusing paper Alpaca endpoint ({base_url!r}); "
            f"live trading requires ({ALPACA_LIVE_BASE_URL})."
        )
    if (
        parsed.scheme != "https"
        or hostname != ALPACA_LIVE_HOST
        or parsed.path not in ("", "/", "/v2")
        or parsed.port is not None
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        raise UnsafeBrokerUrlError(
            f"Live broker URL must be {ALPACA_LIVE_BASE_URL!r} (or with '/v2'; got {base_url!r})."
        )
    return ALPACA_LIVE_BASE_URL


def validate_broker_base_url(base_url: str, *, trading_environment: AccountMode) -> str:
    """Validate a broker base URL for the requested trading environment ('paper' or 'live')."""
    if trading_environment == "paper":
        return validate_paper_base_url(base_url)
    if trading_environment == "live":
        return validate_live_base_url(base_url)
    raise ValueError(f"Unsupported trading_environment: {trading_environment!r}")


class _BaseAlpacaClient:
    """Shared HTTP client implementation for Alpaca Trading REST API v2."""

    def __init__(
        self,
        credentials: AlpacaCredentials,
        *,
        validated_url: str,
        api_label: str = "Alpaca Paper API",
        timeout_seconds: float = DEFAULT_ALPACA_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = validated_url
        self._api_label = api_label
        self._client = httpx.Client(
            base_url=validated_url,
            headers=credentials.auth_headers(),
            timeout=timeout_seconds,
            transport=transport,
        )

    def __enter__(self) -> Self:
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
            last_equity=_parse_optional_decimal(payload.get("last_equity")),
        )

    def list_open_positions(self) -> list[PaperPosition]:
        """List currently open positions via GET /v2/positions."""
        payload = self._request_json("GET", "/v2/positions")
        if not isinstance(payload, list):
            raise AlpacaApiError("GET /v2/positions returned a non-list JSON payload.")
        return [
            _parse_paper_position(item)
            for item in payload
            if isinstance(item, dict) and item.get("symbol")
        ]

    def list_open_orders(self) -> list[PaperOrder]:
        """List currently open orders via GET /v2/orders?status=open&nested=true."""
        payload = self._request_json("GET", "/v2/orders", params={"status": "open", "nested": "true"})
        if not isinstance(payload, list):
            raise AlpacaApiError("GET /v2/orders returned a non-list JSON payload.")
        return [
            _parse_paper_order(item)
            for item in payload
            if isinstance(item, dict) and item.get("symbol")
        ]

    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]:
        """List closed orders via cursor pagination, returning (orders, truncated)."""
        if limit < 1 or max_pages < 1:
            raise ValueError("limit and max_pages must be >= 1.")

        orders: list[PaperOrder] = []
        seen_ids: set[str] = set()
        until_cursor: str | None = None

        for _ in range(max_pages):
            params: dict[str, str] = {
                "status": "closed",
                "nested": "true",
                "direction": "desc",
                "limit": str(limit),
            }
            if after is not None:
                params["after"] = after.isoformat()
            if until_cursor is not None:
                params["until"] = until_cursor

            payload = self._request_json("GET", "/v2/orders", params=params)
            if not isinstance(payload, list):
                raise AlpacaApiError("GET /v2/orders returned a non-list JSON payload.")

            _append_unique_orders(orders, seen_ids, payload)
            if len(payload) < limit:
                return orders, False

            next_cursor = _extract_orders_until_cursor(payload)
            if next_cursor is None or next_cursor == until_cursor:
                return orders, True
            until_cursor = next_cursor

        return orders, True

    def list_fill_activities(
        self,
        *,
        after: datetime | None = None,
        page_size: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[AccountFillActivity], bool]:
        """List executed FILL activities via page_token pagination, returning (activities, truncated)."""
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be >= 1.")

        activities: list[AccountFillActivity] = []
        seen_ids: set[str] = set()
        page_token: str | None = None

        for _ in range(max_pages):
            params: dict[str, str] = {"page_size": str(page_size), "direction": "desc"}
            if after is not None:
                params["after"] = after.isoformat()
            if page_token is not None:
                params["page_token"] = page_token

            payload = self._request_json("GET", "/v2/account/activities/FILL", params=params)
            if not isinstance(payload, list):
                raise AlpacaApiError("GET /v2/account/activities/FILL returned a non-list JSON payload.")

            _append_unique_fills(activities, seen_ids, payload)
            if len(payload) < page_size:
                return activities, False

            next_token = _extract_last_activity_id(payload)
            if next_token is None or next_token == page_token:
                return activities, True
            page_token = next_token

        return activities, True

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

    def cancel_order(self, order_id: str) -> None:
        """Cancel an open order via DELETE /v2/orders/{order_id}."""
        cleaned = order_id.strip()
        if not cleaned:
            raise ValueError("order_id must not be empty.")
        self._request_optional_json("DELETE", f"/v2/orders/{cleaned}")

    def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder:
        """Replace an open stop order's stop_price via PATCH /v2/orders/{order_id}."""
        cleaned = order_id.strip()
        if not cleaned:
            raise ValueError("order_id must not be empty.")
        if stop_price <= 0:
            raise ValueError("stop_price must be positive.")
        payload = self._request_json(
            "PATCH",
            f"/v2/orders/{cleaned}",
            json_body={"stop_price": f"{stop_price:.2f}"},
        )
        if not isinstance(payload, dict) or not payload.get("symbol"):
            raise AlpacaApiError(f"PATCH /v2/orders/{cleaned} returned an invalid order payload.")
        return _parse_paper_order(payload)

    def close_position(
        self,
        symbol: str,
        *,
        qty: Decimal | None = None,
        cancel_orders: bool = False,
    ) -> SubmittedOrder:
        """Close an open position via DELETE /v2/positions/{symbol}."""
        normalized = symbol.strip().upper()
        if not normalized:
            raise ValueError("symbol must not be empty.")
        if qty is not None and qty <= 0:
            raise ValueError("qty must be positive when provided.")
        params: dict[str, str] = {}
        if qty is not None:
            params["qty"] = str(qty)
        if cancel_orders:
            params["cancel_orders"] = "true"
        encoded_symbol = quote(normalized, safe="")
        payload = self._request_optional_json(
            "DELETE",
            f"/v2/positions/{encoded_symbol}",
            params=params or None,
        )
        if payload is None:
            return SubmittedOrder(
                order_id="",
                client_order_id="",
                symbol=normalized,
                status="accepted",
                qty=str(qty) if qty is not None else "0",
            )
        if not isinstance(payload, dict):
            raise AlpacaApiError(f"DELETE /v2/positions/{encoded_symbol} returned a non-object JSON payload.")
        legs = payload.get("legs")
        return SubmittedOrder(
            order_id=str(payload.get("id", "")),
            client_order_id=str(payload.get("client_order_id", "")),
            symbol=str(payload.get("symbol", normalized)).upper(),
            status=str(payload.get("status", "accepted")),
            qty=str(payload.get("qty", qty if qty is not None else "0")),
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
        response = self._send_request(method, path, json_body=json_body, params=params)
        try:
            return response.json()
        except ValueError as exc:
            raise AlpacaApiError(
                f"{self._api_label} {method} {path} returned invalid JSON.",
                status_code=response.status_code,
            ) from exc

    def _request_optional_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> Any:
        response = self._send_request(method, path, json_body=json_body, params=params)
        if response.status_code == 204 or not response.content.strip():
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise AlpacaApiError(
                f"{self._api_label} {method} {path} returned invalid JSON.",
                status_code=response.status_code,
            ) from exc

    def _send_request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        try:
            response = self._client.request(method, path, json=json_body, params=params)
        except httpx.HTTPError as exc:
            raise AlpacaApiError(
                f"{self._api_label} request {method} {path} failed: {exc.__class__.__name__}"
            ) from exc

        if response.status_code < 200 or response.status_code >= 300:
            code, detail = _extract_alpaca_error(response)
            raise AlpacaApiError(
                f"{self._api_label} {method} {path} returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                error_code=code,
            )
        return response


class AlpacaPaperClient(_BaseAlpacaClient):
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
        super().__init__(
            credentials,
            validated_url=validated_url,
            api_label="Alpaca Paper API",
            timeout_seconds=timeout_seconds,
            transport=transport,
        )


class AlpacaTradingClient(_BaseAlpacaClient):
    """Environment-routed client for Alpaca Trading REST API v2 (paper or live)."""

    def __init__(
        self,
        credentials: AlpacaCredentials,
        *,
        trading_environment: AccountMode = "paper",
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_ALPACA_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if trading_environment == "paper":
            default_url = ALPACA_PAPER_BASE_URL
        elif trading_environment == "live":
            default_url = ALPACA_LIVE_BASE_URL
        else:
            raise ValueError(f"Unsupported trading_environment: {trading_environment!r}")
        target_url = base_url if base_url is not None else default_url
        validated_url = validate_broker_base_url(
            target_url,
            trading_environment=trading_environment,
        )
        self._trading_environment: AccountMode = trading_environment
        super().__init__(
            credentials,
            validated_url=validated_url,
            api_label=f"Alpaca {trading_environment.capitalize()} API",
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    @property
    def trading_environment(self) -> AccountMode:
        return self._trading_environment

    @property
    def base_url(self) -> str:
        return self._base_url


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


def _parse_position_decimal(item: Mapping[str, Any], field: str, *, symbol: str) -> Decimal:
    raw = item.get(field)
    if raw is None or isinstance(raw, bool):
        raise AlpacaApiError(f"GET /v2/positions returned missing or invalid '{field}' for {symbol}.")
    text = str(raw).strip()
    if not text:
        raise AlpacaApiError(f"GET /v2/positions returned empty '{field}' for {symbol}.")
    try:
        parsed = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise AlpacaApiError(f"GET /v2/positions returned non-numeric '{field}' for {symbol}.") from exc
    if not parsed.is_finite():
        raise AlpacaApiError(f"GET /v2/positions returned non-finite '{field}' for {symbol}.")
    return parsed


def _parse_paper_position(item: Mapping[str, Any]) -> PaperPosition:
    symbol = str(item["symbol"]).strip().upper()
    return PaperPosition(
        symbol=symbol,
        qty=_parse_position_decimal(item, "qty", symbol=symbol),
        side=str(item.get("side") or "long"),
        avg_entry_price=_parse_position_decimal(item, "avg_entry_price", symbol=symbol),
        current_price=_parse_position_decimal(item, "current_price", symbol=symbol),
        market_value=_parse_position_decimal(item, "market_value", symbol=symbol),
        unrealized_pl=_parse_position_decimal(item, "unrealized_pl", symbol=symbol),
    )


def _parse_optional_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _parse_optional_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_paper_order(item: Mapping[str, Any]) -> PaperOrder:
    symbol = str(item["symbol"]).upper()
    raw_legs = item.get("legs")
    legs: tuple[PaperOrder, ...] = ()
    if isinstance(raw_legs, list):
        legs = tuple(
            _parse_paper_order(leg)
            for leg in raw_legs
            if isinstance(leg, Mapping) and leg.get("symbol")
        )
    raw_qty = item.get("qty")
    qty_text = str(raw_qty) if raw_qty is not None else "0"
    return PaperOrder(
        order_id=str(item.get("id", "")),
        client_order_id=str(item.get("client_order_id", "")),
        symbol=symbol,
        side=str(item.get("side", "")),
        order_type=str(item.get("type", "")),
        qty=qty_text,
        status=str(item.get("status", "")),
        time_in_force=str(item.get("time_in_force", "")),
        limit_price=_optional_str(item.get("limit_price")),
        stop_price=_optional_str(item.get("stop_price")),
        created_at=_parse_optional_datetime(item.get("created_at")),
        filled_at=_parse_optional_datetime(item.get("filled_at")),
        canceled_at=_parse_optional_datetime(item.get("canceled_at")),
        expired_at=_parse_optional_datetime(item.get("expired_at")),
        filled_qty=_parse_optional_decimal(item.get("filled_qty")),
        filled_avg_price=_parse_optional_decimal(item.get("filled_avg_price")),
        order_class=_optional_str(item.get("order_class")),
        legs=legs,
    )


def _parse_fill_activity(item: Any) -> AccountFillActivity | None:
    if not isinstance(item, Mapping) or not item.get("symbol"):
        return None
    qty = _parse_optional_decimal(item.get("qty"))
    price = _parse_optional_decimal(item.get("price"))
    if qty is None or price is None:
        return None
    return AccountFillActivity(
        activity_id=str(item.get("id", "")),
        symbol=str(item["symbol"]).upper(),
        side=str(item.get("side", "")),
        qty=qty,
        price=price,
        transaction_time=_parse_optional_datetime(item.get("transaction_time")),
        order_id=str(item.get("order_id", "")),
        order_status=str(item.get("order_status", "")),
    )


def _append_unique_orders(orders: list[PaperOrder], seen_ids: set[str], payload: list[Any]) -> None:
    for item in payload:
        if not isinstance(item, Mapping) or not item.get("symbol"):
            continue
        order = _parse_paper_order(item)
        if order.order_id and order.order_id in seen_ids:
            continue
        if order.order_id:
            seen_ids.add(order.order_id)
        orders.append(order)


def _append_unique_fills(
    activities: list[AccountFillActivity],
    seen_ids: set[str],
    payload: list[Any],
) -> None:
    for item in payload:
        activity = _parse_fill_activity(item)
        if activity is None:
            continue
        if activity.activity_id and activity.activity_id in seen_ids:
            continue
        if activity.activity_id:
            seen_ids.add(activity.activity_id)
        activities.append(activity)


def _extract_orders_until_cursor(payload: list[Any]) -> str | None:
    for item in reversed(payload):
        if not isinstance(item, Mapping):
            continue
        for key in ("created_at", "submitted_at"):
            parsed = _parse_optional_datetime(item.get(key))
            if parsed is not None:
                return parsed.isoformat()
    return None


def _extract_last_activity_id(payload: list[Any]) -> str | None:
    for item in reversed(payload):
        if isinstance(item, Mapping):
            activity_id = _optional_str(item.get("id"))
            if activity_id is not None:
                return activity_id
    return None
