"""HTTP client for reading trade recommendations from the Forseti API."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
import time
from typing import Any

import httpx

from scripts.paper_trading.models import MacroSnapshot

DEFAULT_FORSETI_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_FORSETI_TIMEOUT_SECONDS = 300.0
DEFAULT_FORSETI_MAX_RETRIES = 1
DEFAULT_FORSETI_RETRY_BACKOFF_SECONDS = 1.0
_TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})


class ForsetiApiError(RuntimeError):
    """Raised when the Forseti API request fails or returns a non-2xx status."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ForsetiApiClient:
    """Thin client over Forseti screening, analysis, and trade-snapshot backtest endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_FORSETI_BASE_URL,
        *,
        bearer_token: str | None = None,
        timeout_seconds: float = DEFAULT_FORSETI_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_FORSETI_MAX_RETRIES,
        retry_backoff_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0 (got {max_retries}).")
        resolved_backoff = (
            (0.0 if transport is not None else DEFAULT_FORSETI_RETRY_BACKOFF_SECONDS)
            if retry_backoff_seconds is None
            else float(retry_backoff_seconds)
        )
        if resolved_backoff < 0:
            raise ValueError(f"retry_backoff_seconds must be >= 0 (got {resolved_backoff}).")
        normalized_url = base_url.strip().rstrip("/")
        if not normalized_url.startswith(("http://", "https://")):
            raise ValueError(f"Forseti base URL must start with http:// or https:// (got {base_url!r}).")
        headers = {"Accept": "application/json"}
        if bearer_token and bearer_token.strip():
            headers["Authorization"] = f"Bearer {bearer_token.strip()}"
        self._base_url = normalized_url
        self._max_retries = max_retries
        self._retry_backoff_seconds = resolved_backoff
        self._client = httpx.Client(
            base_url=normalized_url,
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )

    def __enter__(self) -> ForsetiApiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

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
        """Call POST /analyze for a single ticker and return the parsed JSON response."""
        params: dict[str, str] = {}
        if include_trace:
            params["include_trace"] = "true"
        if pipeline is not None:
            params["pipeline"] = pipeline
        json_body: dict[str, Any] = {"ticker": ticker}
        if account_size_eur is not None:
            json_body["account_size_eur"] = account_size_eur
        if risk_percentage is not None:
            json_body["risk_percentage"] = risk_percentage
        if max_position_size_eur is not None:
            json_body["max_position_size_eur"] = max_position_size_eur
        payload = self._request_json("POST", "/analyze", json_body=json_body, params=params)
        if not isinstance(payload, dict):
            raise ForsetiApiError(f"POST /analyze for {ticker} returned a non-object JSON payload.")
        return payload

    def screen_universe(
        self,
        *,
        verbose: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]:
        """Call GET /screening and return the parsed JSON response."""
        params: dict[str, str] = {}
        if verbose:
            params["verbose"] = "true"
        if account_size_eur is not None:
            params["account_size_eur"] = str(account_size_eur)
        if risk_percentage is not None:
            params["risk_percentage"] = str(risk_percentage)
        if max_position_size_eur is not None:
            params["max_position_size_eur"] = str(max_position_size_eur)
        payload = self._request_json("GET", "/screening", params=params or None)
        if not isinstance(payload, dict):
            raise ForsetiApiError("GET /screening returned a non-object JSON payload.")
        return payload

    def list_universe(self) -> dict[str, Any]:
        """Call GET /universe and return the parsed JSON response."""
        payload = self._request_json("GET", "/universe")
        if not isinstance(payload, dict):
            raise ForsetiApiError("GET /universe returned a non-object JSON payload.")
        return payload

    def get_latest_macro(self) -> MacroSnapshot | None:
        """Call GET /macro/latest and return a MacroSnapshot, or None on 404 / null eur_usd."""
        try:
            payload = self._request_json("GET", "/macro/latest")
        except ForsetiApiError as exc:
            if exc.status_code == 404:
                return None
            raise
        if not isinstance(payload, dict):
            raise ForsetiApiError("GET /macro/latest returned a non-object JSON payload.")
        eur_usd = _parse_optional_decimal(payload.get("eur_usd"))
        if eur_usd is None or eur_usd <= 0:
            return None
        return MacroSnapshot(
            obs_date=_parse_optional_date(payload.get("obs_date") or payload.get("date")),
            vix=_parse_optional_decimal(payload.get("vix")),
            eur_usd=eur_usd,
        )

    def persist_trade_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /backtests/trade-snapshots to persist a trade-time backtest snapshot."""
        response_payload = self._request_json(
            "POST",
            "/backtests/trade-snapshots",
            json_body=payload,
            max_retries=0,
        )
        if not isinstance(response_payload, dict):
            raise ForsetiApiError("POST /backtests/trade-snapshots returned a non-object JSON payload.")
        return response_payload

    def list_trade_snapshots(
        self,
        *,
        ticker: str | None = None,
        account_mode: str | None = None,
        client_order_id: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Call GET /backtests/trade-snapshots and return the parsed JSON list response."""
        params: dict[str, str] = {}
        if ticker is not None:
            params["ticker"] = ticker
        if account_mode is not None:
            params["account_mode"] = account_mode
        if client_order_id is not None:
            params["client_order_id"] = client_order_id
        if limit is not None:
            params["limit"] = str(limit)
        response_payload = self._request_json("GET", "/backtests/trade-snapshots", params=params or None)
        if not isinstance(response_payload, dict):
            raise ForsetiApiError("GET /backtests/trade-snapshots returned a non-object JSON payload.")
        return response_payload

    def list_trade_snapshot_items(
        self,
        *,
        account_mode: str = "paper",
        ticker: str | None = None,
        client_order_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Call GET /backtests/trade-snapshots and return snapshot item dicts cleanly."""
        try:
            response_payload = self.list_trade_snapshots(
                ticker=ticker,
                account_mode=account_mode,
                client_order_id=client_order_id,
                limit=limit,
            )
        except ForsetiApiError as exc:
            if exc.status_code == 404:
                return []
            raise
        raw_items = response_payload.get("items")
        if not isinstance(raw_items, list):
            return []
        return [item for item in raw_items if isinstance(item, dict)]

    def _sleep_before_retry(self, attempt: int) -> None:
        if self._retry_backoff_seconds > 0:
            time.sleep(self._retry_backoff_seconds * (2**attempt))

    def _send_with_retries(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        max_retries: int | None = None,
    ) -> httpx.Response:
        allowed_retries = self._max_retries if max_retries is None else max_retries
        attempt = 0
        while True:
            try:
                response = self._client.request(method, path, json=json_body, params=params)
            except httpx.HTTPError as exc:
                if attempt >= allowed_retries:
                    # Deliberately omit self._base_url so private Cloud Run URLs never leak into CI logs.
                    raise ForsetiApiError(
                        f"Forseti API request {method} {path} failed: {exc.__class__.__name__}"
                    ) from exc
                self._sleep_before_retry(attempt)
                attempt += 1
                continue

            if response.status_code in _TRANSIENT_HTTP_STATUS_CODES and attempt < allowed_retries:
                self._sleep_before_retry(attempt)
                attempt += 1
                continue
            return response

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        max_retries: int | None = None,
    ) -> Any:
        response = self._send_with_retries(
            method,
            path,
            json_body=json_body,
            params=params,
            max_retries=max_retries,
        )

        if response.status_code < 200 or response.status_code >= 300:
            detail = _extract_error_detail(response)
            raise ForsetiApiError(
                f"Forseti API {method} {path} returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise ForsetiApiError(
                f"Forseti API {method} {path} returned invalid JSON.",
                status_code=response.status_code,
            ) from exc


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.reason_phrase or "unexpected error"
    if isinstance(body, dict) and body.get("detail"):
        return str(body["detail"])
    return response.reason_phrase or "unexpected error"


def _parse_optional_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _parse_optional_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None
