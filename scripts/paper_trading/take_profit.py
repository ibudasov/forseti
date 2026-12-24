"""Environment-routed profit-taking engine for closing profitable Alpaca positions."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import os
from typing import Any, Literal, Protocol

from scripts.paper_trading.alpaca_client import (
    ALPACA_LIVE_BASE_URL,
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    validate_live_base_url,
    validate_paper_base_url,
)
from scripts.paper_trading.models import (
    AccountMode,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SubmittedOrder,
    redact_public_text,
    sanitize_snapshot_payload,
)

TakeProfitOutcome = Literal["closed", "dry_run", "untouched", "skipped", "failed"]


class TakeProfitBroker(Protocol):
    """Minimal broker contract needed for closing profitable open positions."""

    def get_account(self) -> PaperAccount: ...

    def list_open_positions(self) -> list[PaperPosition]: ...

    def list_open_orders(self) -> list[PaperOrder]: ...

    def cancel_order(self, order_id: str) -> None: ...

    def close_position(
        self,
        symbol: str,
        *,
        qty: Decimal | None = None,
        cancel_orders: bool = False,
    ) -> SubmittedOrder: ...


@dataclass(frozen=True)
class EnvironmentConfig:
    """Resolved credentials and validated Alpaca endpoint for a trading environment."""

    trading_environment: AccountMode
    credentials: AlpacaCredentials
    base_url: str


@dataclass(frozen=True)
class TakeProfitItemResult:
    """Per-position outcome from evaluating or executing take-profit."""

    symbol: str
    side: str
    qty: Decimal
    unrealized_pl: Decimal
    outcome: TakeProfitOutcome
    reason: str
    detail: str
    canceled_order_ids: tuple[str, ...] = ()
    submitted_order: SubmittedOrder | None = None
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": str(self.qty),
            "unrealized_pl": f"{self.unrealized_pl:.2f}",
            "outcome": self.outcome,
            "reason": self.reason,
            "detail": redact_public_text(self.detail),
            "canceled_order_ids": list(self.canceled_order_ids),
            "submitted_order": self.submitted_order.to_dict() if self.submitted_order is not None else None,
            "is_error": self.is_error,
        }


@dataclass(frozen=True)
class TakeProfitReport:
    """Aggregated report for a take-profit evaluation or execution run."""

    trading_environment: AccountMode
    mode: Literal["dry_run", "execute"]
    ran_at: str
    results: tuple[TakeProfitItemResult, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def closed_count(self) -> int:
        return sum(1 for item in self.results if item.outcome == "closed")

    @property
    def dry_run_count(self) -> int:
        return sum(1 for item in self.results if item.outcome == "dry_run")

    @property
    def untouched_count(self) -> int:
        return sum(1 for item in self.results if item.outcome == "untouched")

    @property
    def skipped_count(self) -> int:
        return sum(1 for item in self.results if item.outcome == "skipped")

    @property
    def failed_count(self) -> int:
        return sum(1 for item in self.results if item.is_error or item.outcome == "failed")

    @property
    def has_failures(self) -> bool:
        return any(item.is_error or item.outcome == "failed" for item in self.results)

    @property
    def total_profitable_unrealized_pl(self) -> Decimal:
        return sum(
            (
                item.unrealized_pl
                for item in self.results
                if item.unrealized_pl.is_finite() and item.unrealized_pl > Decimal("0")
            ),
            Decimal("0"),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trading_environment": self.trading_environment,
            "mode": self.mode,
            "ran_at": self.ran_at,
            "has_failures": self.has_failures,
            "summary": {
                "total_positions": len(self.results),
                "closed": self.closed_count,
                "dry_run": self.dry_run_count,
                "untouched": self.untouched_count,
                "skipped": self.skipped_count,
                "failed": self.failed_count,
                "total_profitable_unrealized_pl": f"{self.total_profitable_unrealized_pl:.2f}",
            },
            "results": [item.to_dict() for item in self.results],
            "notes": [redact_public_text(note) for note in self.notes],
        }
        sanitized = sanitize_snapshot_payload(payload)
        assert isinstance(sanitized, dict)
        return sanitized


def resolve_environment_config(
    trading_environment: str,
    *,
    env: Mapping[str, str] | None = None,
    base_url_override: str | None = None,
) -> EnvironmentConfig:
    """Resolve isolated Alpaca credentials and validated base URL for 'paper' or 'live'."""
    mode = _validate_trading_environment(trading_environment)
    source = os.environ if env is None else env
    credentials = _resolve_env_credentials(mode=mode, source=source)
    base_url = _resolve_env_base_url(
        mode=mode,
        source=source,
        base_url_override=base_url_override,
    )
    return EnvironmentConfig(
        trading_environment=mode,
        credentials=credentials,
        base_url=base_url,
    )


def take_profit_positions(
    *,
    broker: TakeProfitBroker,
    trading_environment: AccountMode,
    execute: bool = False,
    now_utc: datetime | None = None,
) -> TakeProfitReport:
    """Close all open positions with strictly positive unrealized P/L in the target environment."""
    mode_env = _validate_trading_environment(trading_environment)
    timestamp = now_utc or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    ran_at = timestamp.astimezone(timezone.utc).isoformat()
    run_mode: Literal["dry_run", "execute"] = "execute" if execute else "dry_run"

    notes: list[str] = []
    account = broker.get_account()
    _validate_account_status(account, execute=execute, notes=notes)

    positions = broker.list_open_positions()
    open_orders = broker.list_open_orders()
    active_positions = [position for position in positions if position.qty != 0]

    if not active_positions:
        notes.append("No open positions found.")
        return TakeProfitReport(
            trading_environment=mode_env,
            mode=run_mode,
            ran_at=ran_at,
            results=(),
            notes=tuple(notes),
        )

    results: list[TakeProfitItemResult] = []
    profitable_count = 0
    for position in active_positions:
        item_result, is_profitable = _process_position(
            position=position,
            open_orders=open_orders,
            execute=execute,
            broker=broker,
            notes=notes,
        )
        results.append(item_result)
        if is_profitable:
            profitable_count += 1

    if profitable_count == 0:
        notes.append("No profitable open positions found.")

    return TakeProfitReport(
        trading_environment=mode_env,
        mode=run_mode,
        ran_at=ran_at,
        results=tuple(results),
        notes=tuple(notes),
    )


def render_take_profit_markdown(report: TakeProfitReport) -> str:
    """Render a redacted Markdown summary of a TakeProfitReport."""
    lines = [
        f"## Take Profit ({report.trading_environment}, {report.mode})",
        "",
        (
            f"- **Ran at:** `{report.ran_at}`\n"
            f"- **Closed:** {report.closed_count} | "
            f"**Dry-run:** {report.dry_run_count} | "
            f"**Untouched:** {report.untouched_count} | "
            f"**Skipped:** {report.skipped_count} | "
            f"**Failed:** {report.failed_count}\n"
            f"- **Total Profitable Unrealized P/L:** `${report.total_profitable_unrealized_pl:.2f}`"
        ),
    ]
    for note in report.notes:
        lines.append(f"- **Note:** {redact_public_text(note)}")

    if report.results:
        lines.extend(
            [
                "",
                "| Symbol | Side | Qty | Unrealized P/L | Outcome | Reason | Detail |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in report.results:
            safe_detail = _escape_markdown_cell(redact_public_text(item.detail))
            lines.append(
                f"| `{item.symbol}` | `{item.side}` | {item.qty} | `${item.unrealized_pl:.2f}` | "
                f"`{item.outcome}` | `{item.reason}` | {safe_detail} |"
            )

    return redact_public_text("\n".join(lines) + "\n")


def render_take_profit_text(report: TakeProfitReport) -> str:
    """Render a redacted plain-text summary of a TakeProfitReport."""
    lines = [
        f"Take Profit ({report.trading_environment}, {report.mode}) @ {report.ran_at}",
        (
            f"Summary: closed={report.closed_count} dry_run={report.dry_run_count} "
            f"untouched={report.untouched_count} skipped={report.skipped_count} "
            f"failed={report.failed_count} "
            f"total_profitable_unrealized_pl=${report.total_profitable_unrealized_pl:.2f}"
        ),
    ]
    for note in report.notes:
        lines.append(f"Note: {redact_public_text(note)}")

    for item in report.results:
        lines.append(
            f"  {item.symbol} ({item.side} {item.qty} sh, unrealized_pl=${item.unrealized_pl:.2f}): "
            f"{item.outcome} [{item.reason}] - {redact_public_text(item.detail)}"
        )

    return redact_public_text("\n".join(lines) + "\n")


def _validate_trading_environment(trading_environment: str) -> AccountMode:
    if not isinstance(trading_environment, str):
        raise ValueError(f"Unsupported trading_environment: {trading_environment!r} (expected 'paper' or 'live').")
    normalized = trading_environment.strip().lower()
    if normalized == "paper":
        return "paper"
    if normalized == "live":
        return "live"
    raise ValueError(f"Unsupported trading_environment: {trading_environment!r} (expected 'paper' or 'live').")


def _resolve_env_credentials(*, mode: AccountMode, source: Mapping[str, str]) -> AlpacaCredentials:
    prefix = "ALPACA_PAPER" if mode == "paper" else "ALPACA_LIVE"
    scoped_key_name = f"{prefix}_API_KEY"
    scoped_secret_name = f"{prefix}_API_SECRET"
    scoped_key = (source.get(scoped_key_name) or "").strip()
    scoped_secret = (source.get(scoped_secret_name) or "").strip()

    if scoped_key or scoped_secret:
        if not scoped_key or not scoped_secret:
            raise ValueError(
                f"Incomplete Alpaca {mode} credentials: both {scoped_key_name} and {scoped_secret_name} must be set."
            )
        return AlpacaCredentials(api_key=scoped_key, api_secret=scoped_secret)

    generic_key = (source.get("ALPACA_API_KEY") or "").strip()
    generic_secret = (source.get("ALPACA_API_SECRET") or "").strip()
    if not generic_key and not generic_secret:
        raise ValueError(
            f"Missing Alpaca {mode} credentials: set {scoped_key_name} and {scoped_secret_name} "
            "(or ALPACA_API_KEY and ALPACA_API_SECRET)."
        )
    if not generic_key or not generic_secret:
        raise ValueError(
            f"Incomplete Alpaca {mode} credentials: both ALPACA_API_KEY and ALPACA_API_SECRET must be set."
        )
    return AlpacaCredentials(api_key=generic_key, api_secret=generic_secret)


def _resolve_env_base_url(
    *,
    mode: AccountMode,
    source: Mapping[str, str],
    base_url_override: str | None,
) -> str:
    if mode == "paper":
        raw_url = (
            base_url_override
            if base_url_override is not None
            else ((source.get("ALPACA_PAPER_BASE_URL") or "").strip() or ALPACA_PAPER_BASE_URL)
        )
        return validate_paper_base_url(raw_url)

    raw_url = (
        base_url_override
        if base_url_override is not None
        else ((source.get("ALPACA_LIVE_BASE_URL") or "").strip() or ALPACA_LIVE_BASE_URL)
    )
    return validate_live_base_url(raw_url)


def _validate_account_status(account: PaperAccount, *, execute: bool, notes: list[str]) -> None:
    inactive = account.status.strip().upper() != "ACTIVE"
    blocked = account.trading_blocked or account.account_blocked
    if execute and (inactive or blocked):
        raise AlpacaApiError("Alpaca account is blocked or inactive for trading.")
    if inactive:
        notes.append(f"Warning: Alpaca account status is '{account.status}', expected 'ACTIVE'.")
    if blocked:
        notes.append("Warning: Alpaca account is currently blocked from trading.")


def _process_position(
    *,
    position: PaperPosition,
    open_orders: Sequence[PaperOrder],
    execute: bool,
    broker: TakeProfitBroker,
    notes: list[str],
) -> tuple[TakeProfitItemResult, bool]:
    is_profitable = position.unrealized_pl.is_finite() and position.unrealized_pl > Decimal("0")
    if not is_profitable:
        return (
            TakeProfitItemResult(
                symbol=position.symbol,
                side=position.side,
                qty=position.qty,
                unrealized_pl=position.unrealized_pl,
                outcome="untouched",
                reason="non_positive_unrealized_pl",
                detail=f"Unrealized P/L ${position.unrealized_pl:.2f} is not positive; leaving untouched.",
            ),
            False,
        )

    closing_side = "buy" if position.side.strip().lower() == "short" or position.qty < 0 else "sell"
    pending_close = _find_pending_market_close(position.symbol, closing_side, open_orders)
    if pending_close is not None:
        return (
            TakeProfitItemResult(
                symbol=position.symbol,
                side=position.side,
                qty=position.qty,
                unrealized_pl=position.unrealized_pl,
                outcome="skipped",
                reason="close_already_pending",
                detail=f"Market {closing_side} order {pending_close.order_id} is already open.",
            ),
            True,
        )

    blocking_orders, has_held_exit_leg = _collect_open_exit_orders(
        position.symbol, closing_side, open_orders
    )
    if not execute:
        detail_parts: list[str] = []
        if blocking_orders:
            detail_parts.append(f"after canceling {len(blocking_orders)} open {closing_side} order(s)")
        if has_held_exit_leg:
            detail_parts.append("with cancel_orders=true for held exit leg(s)")
        cancel_note = f" {' and '.join(detail_parts)}" if detail_parts else ""
        return (
            TakeProfitItemResult(
                symbol=position.symbol,
                side=position.side,
                qty=position.qty,
                unrealized_pl=position.unrealized_pl,
                outcome="dry_run",
                reason="would_close_profitable_position",
                detail=(
                    f"Would close {position.side} {position.qty} sh "
                    f"(unrealized P/L +${position.unrealized_pl:.2f}){cancel_note}."
                ),
            ),
            True,
        )

    return (
        _execute_profitable_close(
            position=position,
            closing_side=closing_side,
            blocking_orders=blocking_orders,
            has_held_exit_leg=has_held_exit_leg,
            broker=broker,
            notes=notes,
        ),
        True,
    )


def _execute_profitable_close(
    *,
    position: PaperPosition,
    closing_side: str,
    blocking_orders: Sequence[PaperOrder],
    has_held_exit_leg: bool,
    broker: TakeProfitBroker,
    notes: list[str],
) -> TakeProfitItemResult:
    canceled_ids, cancel_errors = _cancel_blocking_orders(blocking_orders, broker=broker)
    submitted, close_error, already_closed = _close_position_with_retry(
        broker=broker,
        symbol=position.symbol,
        has_held_exit_leg=has_held_exit_leg,
    )
    if submitted is not None:
        if cancel_errors:
            notes.append(
                f"Warning: {position.symbol} closed, but {len(cancel_errors)} {closing_side} order "
                f"cancellation(s) failed: {'; '.join(cancel_errors)}"
            )
        cancel_suffix = f" (canceled {len(canceled_ids)} {closing_side} order(s))" if canceled_ids else ""
        return TakeProfitItemResult(
            symbol=position.symbol,
            side=position.side,
            qty=position.qty,
            unrealized_pl=position.unrealized_pl,
            outcome="closed",
            reason="closed_profitable_position",
            detail=(
                f"Submitted close for {position.side} {position.qty} sh "
                f"with unrealized P/L +${position.unrealized_pl:.2f}{cancel_suffix}."
            ),
            canceled_order_ids=tuple(canceled_ids),
            submitted_order=submitted,
            is_error=False,
        )

    if already_closed:
        if cancel_errors:
            notes.append(
                f"Warning: {position.symbol} was already closed, and {len(cancel_errors)} {closing_side} "
                f"order cancellation(s) failed: {'; '.join(cancel_errors)}"
            )
        return TakeProfitItemResult(
            symbol=position.symbol,
            side=position.side,
            qty=position.qty,
            unrealized_pl=position.unrealized_pl,
            outcome="skipped",
            reason="already_closed",
            detail=f"Position {position.symbol} was already closed before close_position executed.",
            canceled_order_ids=tuple(canceled_ids),
            submitted_order=None,
            is_error=False,
        )

    reason = "close_failed_unprotected" if canceled_ids else "close_failed"
    detail = redact_public_text(close_error or "close_position failed")
    if cancel_errors:
        detail = f"{detail}; exit order cancel errors: {'; '.join(cancel_errors)}"
    return TakeProfitItemResult(
        symbol=position.symbol,
        side=position.side,
        qty=position.qty,
        unrealized_pl=position.unrealized_pl,
        outcome="failed",
        reason=reason,
        detail=detail,
        canceled_order_ids=tuple(canceled_ids),
        submitted_order=None,
        is_error=True,
    )


def _cancel_blocking_orders(
    blocking_orders: Sequence[PaperOrder],
    *,
    broker: TakeProfitBroker,
) -> tuple[list[str], list[str]]:
    canceled_ids: list[str] = []
    cancel_errors: list[str] = []
    for order in blocking_orders:
        try:
            broker.cancel_order(order.order_id)
            canceled_ids.append(order.order_id)
        except AlpacaApiError as exc:
            cancel_errors.append(redact_public_text(str(exc)))
    return canceled_ids, cancel_errors


def _close_position_with_retry(
    *,
    broker: TakeProfitBroker,
    symbol: str,
    has_held_exit_leg: bool,
) -> tuple[SubmittedOrder | None, str | None, bool]:
    use_cancel_orders = has_held_exit_leg
    last_error: str | None = None
    for _ in range(2):
        try:
            submitted = (
                broker.close_position(symbol, cancel_orders=True)
                if use_cancel_orders
                else broker.close_position(symbol)
            )
            return submitted, None, False
        except AlpacaApiError as exc:
            if exc.status_code == 404:
                return None, redact_public_text(str(exc)), True
            last_error = str(exc)
            if exc.status_code in (403, 422):
                use_cancel_orders = True
    return None, last_error, False


def _iter_orders_with_legs(orders: Sequence[PaperOrder]) -> Iterator[PaperOrder]:
    for order in orders:
        yield order
        if order.legs:
            yield from _iter_orders_with_legs(order.legs)


def _find_pending_market_close(
    symbol: str,
    closing_side: str,
    open_orders: Sequence[PaperOrder],
) -> PaperOrder | None:
    target_symbol = symbol.strip().upper()
    for order in _iter_orders_with_legs(open_orders):
        if (
            order.symbol.strip().upper() == target_symbol
            and order.side.strip().lower() == closing_side
            and order.order_type.strip().lower() == "market"
        ):
            return order
    return None


def _append_unique_order(
    orders: list[PaperOrder],
    seen_ids: set[str],
    order: PaperOrder,
) -> None:
    order_id = order.order_id.strip()
    if not order_id or order_id in seen_ids:
        return
    seen_ids.add(order_id)
    orders.append(order)


def _collect_exit_legs(
    legs: Sequence[PaperOrder],
    *,
    target_symbol: str,
    closing_side: str,
    exit_orders: list[PaperOrder],
    seen_ids: set[str],
) -> bool:
    has_held_exit_leg = False
    for leg in _iter_orders_with_legs(legs):
        if leg.symbol.strip().upper() != target_symbol or leg.side.strip().lower() != closing_side:
            continue
        if leg.status.strip().lower() == "held":
            has_held_exit_leg = True
        else:
            _append_unique_order(exit_orders, seen_ids, leg)
    return has_held_exit_leg


def _collect_open_exit_orders(
    symbol: str,
    closing_side: str,
    open_orders: Sequence[PaperOrder],
) -> tuple[list[PaperOrder], bool]:
    target_symbol = symbol.strip().upper()
    exit_orders: list[PaperOrder] = []
    seen_ids: set[str] = set()
    has_held_exit_leg = False
    for order in open_orders:
        if order.symbol.strip().upper() != target_symbol:
            continue
        if order.side.strip().lower() == closing_side:
            if order.status.strip().lower() == "held":
                has_held_exit_leg = True
            else:
                _append_unique_order(exit_orders, seen_ids, order)
            continue
        if _collect_exit_legs(
            order.legs,
            target_symbol=target_symbol,
            closing_side=closing_side,
            exit_orders=exit_orders,
            seen_ids=seen_ids,
        ):
            has_held_exit_leg = True
    return exit_orders, has_held_exit_leg


def _escape_markdown_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
