"""Broker lifecycle reconciliation: stale GTC cancellation, 40-session time-stop, and breakeven stops."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
from typing import Any, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.models import (
    LifecycleAction,
    LifecycleReport,
    PaperOrder,
    PaperPosition,
    SubmittedOrder,
    redact_public_text,
)

ET_ZONE = ZoneInfo("America/New_York")
PRICE_PRECISION = Decimal("0.01")
DEFAULT_STALE_GTC_SESSIONS = 2
ParentLegEntry = tuple[str, PaperOrder, Mapping[str, Any] | None]


@runtime_checkable
class CancelOrderBroker(Protocol):
    """Minimal broker contract needed for canceling stale open GTC orders."""

    def cancel_order(self, order_id: str) -> None: ...


def validate_stale_gtc_sessions(stale_gtc_sessions: int) -> int:
    """Validate stale_gtc_sessions >= 1 and reject bool values."""
    if isinstance(stale_gtc_sessions, bool) or stale_gtc_sessions < 1:
        raise ValueError("stale_gtc_sessions must be >= 1.")
    return stale_gtc_sessions


class LifecycleBroker(Protocol):
    """Minimal broker contract needed for lifecycle reconciliation."""

    def list_open_positions(self) -> list[PaperPosition]: ...

    def list_open_orders(self) -> list[PaperOrder]: ...

    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]: ...

    def cancel_order(self, order_id: str) -> None: ...

    def replace_order_stop(self, order_id: str, *, stop_price: Decimal) -> PaperOrder: ...

    def close_position(self, symbol: str, *, qty: Decimal | None = None) -> SubmittedOrder: ...


@lru_cache(maxsize=1)
def _load_xnys_calendar() -> Any:
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS")


def trading_sessions_between(start_date: date, end_date: date) -> int:
    """Return the count of XNYS trading sessions strictly after start_date through end_date."""
    if end_date <= start_date:
        return 0
    import pandas as pd

    calendar = _load_xnys_calendar()
    sessions = calendar.sessions[
        (calendar.sessions > pd.Timestamp(start_date)) & (calendar.sessions <= pd.Timestamp(end_date))
    ]
    return int(len(sessions))


def nth_trading_session_after(start_date: date, n: int) -> date:
    """Return the nth XNYS trading session strictly after start_date."""
    if n < 1:
        raise ValueError(f"n must be >= 1 (got {n}).")
    import pandas as pd

    calendar = _load_xnys_calendar()
    sessions_after = calendar.sessions[calendar.sessions > pd.Timestamp(start_date)]
    if len(sessions_after) < n:
        raise RuntimeError(
            f"XNYS calendar has fewer than {n} sessions after {start_date.isoformat()}."
        )
    return sessions_after[n - 1].date()


def build_parent_leg_index(
    closed_orders: Sequence[PaperOrder],
    snapshots: Sequence[Mapping[str, Any]] = (),
    open_orders: Sequence[PaperOrder] = (),
) -> dict[str, ParentLegEntry]:
    """Index child leg order_id -> (parent.client_order_id, parent_order, snapshot)."""
    snapshots_by_cid = _index_snapshots_by_client_order_id(snapshots)
    index: dict[str, ParentLegEntry] = {}
    for parent in (*closed_orders, *open_orders):
        snapshot = snapshots_by_cid.get(parent.client_order_id)
        for leg in _iter_orders_with_legs(parent.legs):
            if leg.order_id and leg.order_id not in index:
                index[leg.order_id] = (parent.client_order_id, parent, snapshot)
    return index


def reconcile_stale_gtc_orders(
    *,
    open_orders: Sequence[PaperOrder],
    broker: CancelOrderBroker | None,
    execute: bool,
    now_utc: datetime | None = None,
    stale_gtc_sessions: int = DEFAULT_STALE_GTC_SESSIONS,
) -> tuple[tuple[LifecycleAction, ...], bool]:
    """Preview or cancel stale unfilled Forseti GTC buy limit orders."""
    validate_stale_gtc_sessions(stale_gtc_sessions)
    if execute and broker is None:
        raise ValueError("broker is required when execute=True.")

    timestamp = now_utc or datetime.now(timezone.utc)
    trading_date_et = _to_et_date(timestamp)
    actions: list[LifecycleAction] = []
    mutated = False
    for order in open_orders:
        did_mutate = _process_stale_gtc_order(
            order=order,
            trading_date_et=trading_date_et,
            stale_gtc_sessions=stale_gtc_sessions,
            execute=execute,
            broker=broker,
            actions=actions,
        )
        mutated = mutated or did_mutate
    return tuple(actions), mutated


def reconcile_lifecycle(
    *,
    broker: LifecycleBroker,
    snapshots: Sequence[Mapping[str, Any]] = (),
    execute: bool = False,
    now_utc: datetime | None = None,
    stale_gtc_sessions: int = DEFAULT_STALE_GTC_SESSIONS,
    time_stop_sessions: int = 40,
    trailing_stop_policy: Literal["none", "breakeven_after_tp1"] = "none",
    closed_orders_limit: int = 100,
    closed_orders_max_pages: int = 10,
) -> LifecycleReport:
    """Reconcile stale GTC orders, 40-session time stops, and optional TP1 breakeven stops."""
    validate_stale_gtc_sessions(stale_gtc_sessions)
    timestamp = now_utc or datetime.now(timezone.utc)
    trading_date_et = _to_et_date(timestamp)
    mode: Literal["dry_run", "execute"] = "execute" if execute else "dry_run"

    positions = broker.list_open_positions()
    open_orders = broker.list_open_orders()
    closed_orders, closed_truncated = broker.list_closed_orders(
        limit=closed_orders_limit,
        max_pages=closed_orders_max_pages,
    )

    notes: list[str] = []
    if closed_truncated:
        notes.append("Closed order history was truncated; lifecycle fallback matching may be incomplete.")

    snapshots_by_cid = _index_snapshots_by_client_order_id(snapshots)
    snapshots_by_symbol = _index_snapshots_by_symbol(snapshots)
    parent_leg_index = build_parent_leg_index(closed_orders, snapshots, open_orders=open_orders)

    stale_actions, mutated = reconcile_stale_gtc_orders(
        open_orders=open_orders,
        broker=broker,
        execute=execute,
        now_utc=timestamp,
        stale_gtc_sessions=stale_gtc_sessions,
    )
    actions: list[LifecycleAction] = list(stale_actions)

    closed_symbols, time_stop_mutated = _reconcile_time_stops(
        positions=positions,
        open_orders=open_orders,
        closed_orders=closed_orders,
        parent_leg_index=parent_leg_index,
        snapshots_by_cid=snapshots_by_cid,
        snapshots_by_symbol=snapshots_by_symbol,
        trading_date_et=trading_date_et,
        time_stop_sessions=time_stop_sessions,
        execute=execute,
        broker=broker,
        actions=actions,
    )
    mutated = mutated or time_stop_mutated

    if trailing_stop_policy == "breakeven_after_tp1":
        be_mutated = _reconcile_breakeven_stops(
            open_orders=open_orders,
            closed_orders=closed_orders,
            parent_leg_index=parent_leg_index,
            closed_symbols=closed_symbols,
            execute=execute,
            broker=broker,
            actions=actions,
        )
        mutated = mutated or be_mutated

    refreshed_positions, refreshed_orders = _refresh_broker_state(
        broker=broker,
        execute=execute,
        mutated=mutated,
        initial_positions=positions,
        initial_orders=open_orders,
        notes=notes,
    )
    return LifecycleReport(
        mode=mode,
        trading_date_et=trading_date_et.isoformat(),
        actions=tuple(actions),
        notes=tuple(notes),
        refreshed_positions=refreshed_positions,
        refreshed_orders=refreshed_orders,
        closed_orders_truncated=closed_truncated,
    )


def _process_stale_gtc_order(
    *,
    order: PaperOrder,
    trading_date_et: date,
    stale_gtc_sessions: int,
    execute: bool,
    broker: CancelOrderBroker | None,
    actions: list[LifecycleAction],
) -> bool:
    if not _is_forseti_gtc_buy_limit(order) or order.created_at is None:
        return False
    age_sessions = trading_sessions_between(_to_et_date(order.created_at), trading_date_et)
    if age_sessions < stale_gtc_sessions:
        return False

    status_lower = order.status.lower()
    filled_qty = order.filled_qty if order.filled_qty is not None else Decimal("0")
    if status_lower == "partially_filled" or filled_qty > 0:
        actions.append(
            LifecycleAction(
                symbol=order.symbol,
                action="stale_partial_fill",
                detail=(
                    f"Open GTC order {order.client_order_id} is {age_sessions} sessions old "
                    f"with partial fill (status={order.status}, qty={filled_qty}); leaving open."
                ),
                order_id=order.order_id,
                client_order_id=order.client_order_id,
            )
        )
        return False

    if status_lower not in {"new", "accepted", "pending_new"}:
        return False

    return _execute_or_preview_cancel(
        order=order,
        age_sessions=age_sessions,
        execute=execute,
        broker=broker,
        actions=actions,
    )


def _execute_or_preview_cancel(
    *,
    order: PaperOrder,
    age_sessions: int,
    execute: bool,
    broker: CancelOrderBroker | None,
    actions: list[LifecycleAction],
) -> bool:
    if not execute:
        actions.append(
            LifecycleAction(
                symbol=order.symbol,
                action="would_cancel_stale_gtc",
                detail=(
                    f"Would cancel unfilled GTC buy order {order.client_order_id} "
                    f"(age={age_sessions} XNYS sessions)."
                ),
                order_id=order.order_id,
                client_order_id=order.client_order_id,
            )
        )
        return False

    assert broker is not None
    try:
        broker.cancel_order(order.order_id)
    except AlpacaApiError as exc:
        actions.append(
            LifecycleAction(
                symbol=order.symbol,
                action="cancel_stale_gtc_failed",
                detail=redact_public_text(str(exc)),
                order_id=order.order_id,
                client_order_id=order.client_order_id,
                is_error=True,
            )
        )
        return False

    actions.append(
        LifecycleAction(
            symbol=order.symbol,
            action="canceled_stale_gtc",
            detail=(
                f"Canceled unfilled GTC buy order {order.client_order_id} "
                f"(age={age_sessions} XNYS sessions)."
            ),
            order_id=order.order_id,
            client_order_id=order.client_order_id,
        )
    )
    return True


def _reconcile_time_stops(
    *,
    positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    snapshots_by_cid: Mapping[str, Mapping[str, Any]],
    snapshots_by_symbol: Mapping[str, list[Mapping[str, Any]]],
    trading_date_et: date,
    time_stop_sessions: int,
    execute: bool,
    broker: LifecycleBroker,
    actions: list[LifecycleAction],
) -> tuple[set[str], bool]:
    closed_symbols: set[str] = set()
    mutated = False
    for position in positions:
        if position.qty == 0:
            continue
        time_stop_at = _resolve_position_time_stop(
            position=position,
            open_orders=open_orders,
            closed_orders=closed_orders,
            parent_leg_index=parent_leg_index,
            snapshots_by_cid=snapshots_by_cid,
            snapshots_by_symbol=snapshots_by_symbol,
            time_stop_sessions=time_stop_sessions,
        )
        if time_stop_at is None or trading_date_et < time_stop_at:
            continue

        closed_symbols.add(position.symbol)
        did_mutate = _handle_due_time_stop(
            position=position,
            time_stop_at=time_stop_at,
            open_orders=open_orders,
            execute=execute,
            broker=broker,
            actions=actions,
        )
        mutated = mutated or did_mutate
    return closed_symbols, mutated


def _handle_due_time_stop(
    *,
    position: PaperPosition,
    time_stop_at: date,
    open_orders: Sequence[PaperOrder],
    execute: bool,
    broker: LifecycleBroker,
    actions: list[LifecycleAction],
) -> bool:
    pending_close = _find_pending_market_sell(position.symbol, open_orders)
    if pending_close is not None:
        actions.append(
            LifecycleAction(
                symbol=position.symbol,
                action="skipped_close_already_pending",
                detail=(
                    f"Time stop due ({time_stop_at.isoformat()}), but market sell order "
                    f"{pending_close.order_id} is already open."
                ),
                order_id=pending_close.order_id,
                client_order_id=pending_close.client_order_id,
            )
        )
        return False

    sell_orders = _collect_open_sell_orders(position.symbol, open_orders)
    if not execute:
        actions.append(
            LifecycleAction(
                symbol=position.symbol,
                action="would_close_time_stop",
                detail=(
                    f"Would cancel {len(sell_orders)} open sell order(s) and close "
                    f"{position.symbol} qty={position.qty} (time_stop_at={time_stop_at.isoformat()})."
                ),
            )
        )
        return False

    stops_canceled = _cancel_open_sell_orders(sell_orders, broker=broker)
    submitted, close_error = _close_position_with_retry(broker=broker, symbol=position.symbol)
    if submitted is not None:
        actions.append(
            LifecycleAction(
                symbol=position.symbol,
                action="closed_time_stop",
                detail=(
                    f"Closed {position.symbol} at time_stop_at={time_stop_at.isoformat()} "
                    f"after canceling {stops_canceled} open sell order(s)."
                ),
                order_id=submitted.order_id or None,
                client_order_id=submitted.client_order_id or None,
            )
        )
        return True

    action_name = (
        "time_stop_close_failed_unprotected" if stops_canceled > 0 else "time_stop_close_failed"
    )
    actions.append(
        LifecycleAction(
            symbol=position.symbol,
            action=action_name,
            detail=redact_public_text(close_error or "close_position failed"),
            is_error=True,
        )
    )
    return stops_canceled > 0


def _resolve_position_time_stop(
    *,
    position: PaperPosition,
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    snapshots_by_cid: Mapping[str, Mapping[str, Any]],
    snapshots_by_symbol: Mapping[str, list[Mapping[str, Any]]],
    time_stop_sessions: int,
) -> date | None:
    for order in _iter_orders_with_legs(open_orders):
        if order.symbol != position.symbol:
            continue
        entry = parent_leg_index.get(order.order_id)
        if entry is not None:
            parsed = _time_stop_from_snapshot(entry[2])
            if parsed is not None:
                return parsed

    filled_buys = _sorted_filled_forseti_buys(position.symbol, closed_orders)
    covering_buys = _covering_filled_buys(abs(position.qty), filled_buys)
    if covering_buys:
        for buy_order in covering_buys:
            parsed = _time_stop_from_snapshot(snapshots_by_cid.get(buy_order.client_order_id))
            if parsed is not None:
                return parsed
        return _time_stop_from_covering_buys(covering_buys, time_stop_sessions=time_stop_sessions)

    for snapshot in snapshots_by_symbol.get(position.symbol, ()):
        parsed = _time_stop_from_snapshot(snapshot)
        if parsed is not None:
            return parsed

    return None


def _sorted_filled_forseti_buys(symbol: str, closed_orders: Sequence[PaperOrder]) -> list[PaperOrder]:
    candidates = [
        order
        for order in closed_orders
        if (
            order.symbol == symbol
            and order.side.lower() == "buy"
            and order.client_order_id.startswith("forseti-")
            and order.status.lower() == "filled"
        )
    ]
    return sorted(
        candidates,
        key=lambda order: order.filled_at or order.created_at or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )


def _covering_filled_buys(
    target_qty: Decimal,
    filled_buys: Sequence[PaperOrder],
) -> list[PaperOrder]:
    if target_qty <= 0 or not filled_buys:
        return []
    covered = Decimal("0")
    covering: list[PaperOrder] = []
    for order in filled_buys:
        order_qty = order.filled_qty if order.filled_qty is not None else _parse_optional_decimal(order.qty)
        if order_qty is None or order_qty <= 0:
            continue
        covering.append(order)
        covered += order_qty
        if covered >= target_qty:
            break
    return covering


def _time_stop_from_covering_buys(
    covering_buys: Sequence[PaperOrder],
    *,
    time_stop_sessions: int,
) -> date | None:
    entry_dates: list[date] = []
    for order in covering_buys:
        fill_ts = order.filled_at or order.created_at
        if fill_ts is not None:
            entry_dates.append(_to_et_date(fill_ts))
    if not entry_dates:
        return None
    return nth_trading_session_after(min(entry_dates), time_stop_sessions)


def _reconcile_breakeven_stops(
    *,
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    closed_symbols: set[str],
    execute: bool,
    broker: LifecycleBroker,
    actions: list[LifecycleAction],
) -> bool:
    filled_tp1_parents = _find_filled_tp1_parents(closed_orders, parent_leg_index)
    if not filled_tp1_parents:
        return False

    closed_buys_by_cid = {
        order.client_order_id: order
        for order in closed_orders
        if order.side.lower() == "buy" and order.status.lower() == "filled" and order.client_order_id
    }
    mutated = False

    for tp1_cid, tp1_parent in filled_tp1_parents.items():
        tp2_cid = f"{tp1_cid[:-4]}-tp2"
        tp2_parent = closed_buys_by_cid.get(tp2_cid)
        if tp2_parent is None or tp2_parent.symbol in closed_symbols:
            continue

        entry_fill = tp2_parent.filled_avg_price or tp1_parent.filled_avg_price
        if entry_fill is None or entry_fill <= 0:
            continue
        breakeven_price = entry_fill.quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)

        sl_order = _find_open_tp2_stop_order(
            symbol=tp2_parent.symbol,
            tp2_cid=tp2_cid,
            open_orders=open_orders,
            parent_leg_index=parent_leg_index,
        )
        if sl_order is None:
            continue

        current_stop = _parse_optional_decimal(sl_order.stop_price)
        if current_stop is None or current_stop >= breakeven_price:
            continue

        did_mutate = _execute_or_preview_breakeven(
            sl_order=sl_order,
            tp2_cid=tp2_cid,
            current_stop=current_stop,
            breakeven_price=breakeven_price,
            execute=execute,
            broker=broker,
            actions=actions,
        )
        mutated = mutated or did_mutate
    return mutated


def _execute_or_preview_breakeven(
    *,
    sl_order: PaperOrder,
    tp2_cid: str,
    current_stop: Decimal,
    breakeven_price: Decimal,
    execute: bool,
    broker: LifecycleBroker,
    actions: list[LifecycleAction],
) -> bool:
    if not execute:
        actions.append(
            LifecycleAction(
                symbol=sl_order.symbol,
                action="would_move_stop_breakeven",
                detail=(
                    f"Would raise {tp2_cid} stop from ${current_stop:.2f} "
                    f"to breakeven ${breakeven_price:.2f} after TP1 fill."
                ),
                order_id=sl_order.order_id,
                client_order_id=tp2_cid,
            )
        )
        return False

    try:
        broker.replace_order_stop(sl_order.order_id, stop_price=breakeven_price)
    except AlpacaApiError as exc:
        actions.append(
            LifecycleAction(
                symbol=sl_order.symbol,
                action="move_stop_breakeven_failed",
                detail=redact_public_text(str(exc)),
                order_id=sl_order.order_id,
                client_order_id=tp2_cid,
                is_error=True,
            )
        )
        return False

    actions.append(
        LifecycleAction(
            symbol=sl_order.symbol,
            action="moved_stop_breakeven",
            detail=(
                f"Raised {tp2_cid} stop from ${current_stop:.2f} "
                f"to breakeven ${breakeven_price:.2f} after TP1 fill."
            ),
            order_id=sl_order.order_id,
            client_order_id=tp2_cid,
        )
    )
    return True


def _find_filled_tp1_parents(
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
) -> dict[str, PaperOrder]:
    filled_limit_sell_ids = {
        order.order_id
        for order in closed_orders
        if (
            order.side.lower() == "sell"
            and order.order_type.lower() == "limit"
            and order.status.lower() == "filled"
            and order.order_id
        )
    }
    parents: dict[str, PaperOrder] = {}
    for order in closed_orders:
        if _is_filled_tp1_parent(order, filled_limit_sell_ids):
            parents[order.client_order_id] = order

    for order_id in filled_limit_sell_ids:
        entry = parent_leg_index.get(order_id)
        if entry is not None and entry[0].endswith("-tp1"):
            parents[entry[0]] = entry[1]
    return parents


def _is_filled_tp1_parent(order: PaperOrder, filled_limit_sell_ids: set[str]) -> bool:
    if not (
        order.client_order_id.endswith("-tp1")
        and order.side.lower() == "buy"
        and order.status.lower() == "filled"
    ):
        return False
    return any(
        leg.side.lower() == "sell"
        and leg.order_type.lower() == "limit"
        and (leg.status.lower() == "filled" or leg.order_id in filled_limit_sell_ids)
        for leg in order.legs
    )


def _find_open_tp2_stop_order(
    *,
    symbol: str,
    tp2_cid: str,
    open_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
) -> PaperOrder | None:
    for order in _iter_orders_with_legs(open_orders):
        if order.symbol != symbol or order.side.lower() != "sell":
            continue
        if order.order_type.lower() not in {"stop", "stop_limit"}:
            continue
        entry = parent_leg_index.get(order.order_id)
        if entry is not None and entry[0] == tp2_cid:
            return order
        if order.client_order_id == tp2_cid or order.client_order_id.startswith(f"{tp2_cid}-"):
            return order
    return None


def _cancel_open_sell_orders(sell_orders: Sequence[PaperOrder], *, broker: LifecycleBroker) -> int:
    canceled = 0
    for order in sell_orders:
        try:
            broker.cancel_order(order.order_id)
            canceled += 1
        except AlpacaApiError:
            continue
    return canceled


def _close_position_with_retry(
    *,
    broker: LifecycleBroker,
    symbol: str,
) -> tuple[SubmittedOrder | None, str | None]:
    last_error: str | None = None
    for _ in range(2):
        try:
            return broker.close_position(symbol), None
        except AlpacaApiError as exc:
            last_error = str(exc)
    return None, last_error


def _refresh_broker_state(
    *,
    broker: LifecycleBroker,
    execute: bool,
    mutated: bool,
    initial_positions: Sequence[PaperPosition],
    initial_orders: Sequence[PaperOrder],
    notes: list[str],
) -> tuple[tuple[PaperPosition, ...], tuple[PaperOrder, ...]]:
    if not (execute and mutated):
        return tuple(initial_positions), tuple(initial_orders)
    try:
        return tuple(broker.list_open_positions()), tuple(broker.list_open_orders())
    except AlpacaApiError as exc:
        notes.append(f"Post-lifecycle broker refresh failed: {redact_public_text(str(exc))}")
        return tuple(initial_positions), tuple(initial_orders)


def _index_snapshots_by_client_order_id(
    snapshots: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for snap in snapshots:
        raw_cid = snap.get("client_order_id")
        if isinstance(raw_cid, str) and raw_cid.strip():
            indexed[raw_cid.strip()] = snap
    return indexed


def _index_snapshots_by_symbol(
    snapshots: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for snap in snapshots:
        raw_ticker = snap.get("ticker")
        if isinstance(raw_ticker, str) and raw_ticker.strip():
            grouped.setdefault(raw_ticker.strip().upper(), []).append(snap)
    for items in grouped.values():
        items.sort(key=lambda item: str(item.get("submitted_at") or item.get("created_at") or ""), reverse=True)
    return grouped


def _time_stop_from_snapshot(snapshot: Mapping[str, Any] | None) -> date | None:
    if not isinstance(snapshot, Mapping):
        return None
    order_plan = snapshot.get("order_plan")
    if not isinstance(order_plan, Mapping):
        return None
    raw_date = order_plan.get("time_stop_at")
    if not isinstance(raw_date, str) or not raw_date.strip():
        return None
    try:
        return date.fromisoformat(raw_date.strip())
    except ValueError:
        return None


def _iter_orders_with_legs(orders: Sequence[PaperOrder]) -> Iterator[PaperOrder]:
    for order in orders:
        yield order
        if order.legs:
            yield from _iter_orders_with_legs(order.legs)


def _append_unique_order(
    orders: list[PaperOrder],
    seen_ids: set[str],
    order: PaperOrder,
) -> None:
    if order.order_id and order.order_id in seen_ids:
        return
    if order.order_id:
        seen_ids.add(order.order_id)
    orders.append(order)


def _collect_open_sell_orders(symbol: str, open_orders: Sequence[PaperOrder]) -> list[PaperOrder]:
    sell_orders: list[PaperOrder] = []
    seen_ids: set[str] = set()
    for order in open_orders:
        if order.symbol != symbol:
            continue
        if order.side.lower() == "sell":
            # Canceling the top-level OCO sell order already cancels its nested child legs.
            _append_unique_order(sell_orders, seen_ids, order)
            continue
        for leg in _iter_orders_with_legs(order.legs):
            if leg.symbol == symbol and leg.side.lower() == "sell" and leg.status.lower() != "held":
                _append_unique_order(sell_orders, seen_ids, leg)
    return sell_orders


def _find_pending_market_sell(symbol: str, open_orders: Sequence[PaperOrder]) -> PaperOrder | None:
    for order in _iter_orders_with_legs(open_orders):
        if (
            order.symbol == symbol
            and order.side.lower() == "sell"
            and order.order_type.lower() == "market"
        ):
            return order
    return None


def _is_forseti_gtc_buy_limit(order: PaperOrder) -> bool:
    return (
        order.client_order_id.startswith("forseti-")
        and order.side.lower() == "buy"
        and order.order_type.lower() == "limit"
        and order.time_in_force.lower() == "gtc"
    )


def _to_et_date(ts: datetime) -> date:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(ET_ZONE).date()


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
