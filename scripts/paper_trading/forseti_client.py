"""HTTP client for reading trade recommendations from the Forseti API."""
from __future__ import annotations

from typing import Any

import httpx

DEFAULT_FORSETI_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_FORSETI_TIMEOUT_SECONDS = 300.0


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
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized_url = base_url.strip().rstrip("/")
        if not normalized_url.startswith(("http://", "https://")):
            raise ValueError(f"Forseti base URL must start with http:// or https:// (got {base_url!r}).")
        headers = {"Accept": "application/json"}
        if bearer_token and bearer_token.strip():
            headers["Authorization"] = f"Bearer {bearer_token.strip()}"
        self._base_url = normalized_url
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
    ) -> dict[str, Any]:
        """Call POST /analyze for a single ticker and return the parsed JSON response."""
        params: dict[str, str] = {}
        if include_trace:
            params["include_trace"] = "true"
        if pipeline is not None:
            params["pipeline"] = pipeline
        payload = self._request_json("POST", "/analyze", json_body={"ticker": ticker}, params=params)
        if not isinstance(payload, dict):
            raise ForsetiApiError(f"POST /analyze for {ticker} returned a non-object JSON payload.")
        return payload

    def screen_universe(self, *, verbose: bool = False) -> dict[str, Any]:
        """Call GET /screening and return the parsed JSON response."""
        params = {"verbose": "true"} if verbose else None
        payload = self._request_json("GET", "/screening", params=params)
        if not isinstance(payload, dict):
            raise ForsetiApiError("GET /screening returned a non-object JSON payload.")
        return payload

    def list_universe(self) -> dict[str, Any]:
        """Call GET /universe and return the parsed JSON response."""
        payload = self._request_json("GET", "/universe")
        if not isinstance(payload, dict):
            raise ForsetiApiError("GET /universe returned a non-object JSON payload.")
        return payload

    def persist_trade_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /backtests/trade-snapshots to persist a trade-time backtest snapshot."""
        response_payload = self._request_json("POST", "/backtests/trade-snapshots", json_body=payload)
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
            # Deliberately omit self._base_url so private Cloud Run URLs never leak into CI logs.
            raise ForsetiApiError(
                f"Forseti API request {method} {path} failed: {exc.__class__.__name__}"
            ) from exc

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
