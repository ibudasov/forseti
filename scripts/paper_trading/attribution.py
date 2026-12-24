"""Pure realized P&L, slippage, R-multiple, and order-lifecycle attribution engine."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any
from zoneinfo import ZoneInfo

from scripts.paper_trading.lifecycle import (
    DEFAULT_STALE_GTC_SESSIONS,
    ParentLegEntry,
    build_parent_leg_index,
    nth_trading_session_after,
    trading_sessions_between,
    validate_stale_gtc_sessions,
)
from scripts.paper_trading.models import (
    AccountFillActivity,
    CriticCohort,
    HARD_BLOCK_VERDICTS,
    PaperOrder,
    PaperPosition,
    format_decimal,
)

ET_ZONE = ZoneInfo("America/New_York")
PRICE_TOLERANCE = Decimal("0.02")
BPS_MULTIPLIER = Decimal("10000")
DEFAULT_TIME_STOP_SESSIONS = 40
VALID_CRITIC_COHORTS: frozenset[str] = frozenset({"clean", "penalized", "unknown"})


@dataclass(frozen=True)
class ClosedTradeAttribution:
    """Realized execution and outcome metrics for a single closed Forseti trade."""

    ticker: str
    client_order_id: str
    trace_id: str | None
    critic_cohort: CriticCohort
    entry_limit_price: Decimal | None
    entry_fill_price: Decimal
    entry_slippage_usd: Decimal | None
    entry_slippage_bps: Decimal | None
    exit_fill_price: Decimal
    qty_filled: Decimal
    realized_pnl_usd: Decimal
    initial_stop_loss: Decimal | None
    realized_r_multiple: Decimal | None
    exit_reason: str
    entry_filled_at: datetime | None
    exit_filled_at: datetime | None
    holding_sessions: int | None
    time_stop_at: date | None
    critic_verdict: str | None = None
    critic_penalty: Decimal | None = None
    critic_haircut_multiplier: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "client_order_id": self.client_order_id,
            "trace_id": self.trace_id,
            "critic_cohort": self.critic_cohort,
            "critic_verdict": self.critic_verdict,
            "critic_penalty": _fmt_price(self.critic_penalty, decimals=4),
            "critic_haircut_multiplier": _fmt_price(self.critic_haircut_multiplier, decimals=4),
            "entry_limit_price": _fmt_price(self.entry_limit_price),
            "entry_fill_price": _fmt_price(self.entry_fill_price),
            "entry_slippage_usd": _fmt_price(self.entry_slippage_usd, decimals=4),
            "entry_slippage_bps": _fmt_price(self.entry_slippage_bps, decimals=2),
            "exit_fill_price": _fmt_price(self.exit_fill_price),
            "qty_filled": format_decimal(self.qty_filled),
            "realized_pnl_usd": _fmt_price(self.realized_pnl_usd),
            "initial_stop_loss": _fmt_price(self.initial_stop_loss),
            "realized_r_multiple": _fmt_price(self.realized_r_multiple, decimals=2),
            "exit_reason": self.exit_reason,
            "entry_filled_at": self.entry_filled_at.isoformat() if self.entry_filled_at is not None else None,
            "exit_filled_at": self.exit_filled_at.isoformat() if self.exit_filled_at is not None else None,
            "holding_sessions": self.holding_sessions,
            "time_stop_at": self.time_stop_at.isoformat() if self.time_stop_at is not None else None,
        }


@dataclass(frozen=True)
class OverdueOpenPosition:
    """Open position whose holding period has reached or exceeded its time_stop_at."""

    symbol: str
    holding_sessions: int
    time_stop_at: date
    client_order_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "holding_sessions": self.holding_sessions,
            "time_stop_at": self.time_stop_at.isoformat(),
            "client_order_id": self.client_order_id,
        }


@dataclass(frozen=True)
class StaleOpenOrder:
    """Unfilled GTC entry limit order older than stale_gtc_sessions XNYS sessions."""

    symbol: str
    order_id: str
    age_sessions: int
    client_order_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "order_id": self.order_id,
            "age_sessions": self.age_sessions,
            "client_order_id": self.client_order_id,
        }


@dataclass(frozen=True)
class AttributionSummary:
    """Aggregate realized P&L, slippage, R-multiple, cohort, and lifecycle health metrics."""

    trades: tuple[ClosedTradeAttribution, ...] = ()
    total_closed_trades: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate: Decimal | None = None
    total_realized_pnl_usd: Decimal = Decimal("0")
    avg_realized_r_multiple: Decimal | None = None
    avg_entry_slippage_bps: Decimal | None = None
    by_exit_reason: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_critic_cohort: dict[str, dict[str, Any]] = field(default_factory=dict)
    by_critic_haircut: dict[str, dict[str, Any]] = field(default_factory=dict)
    overdue_open_positions: tuple[OverdueOpenPosition, ...] = ()
    stale_open_orders: tuple[StaleOpenOrder, ...] = ()
    unmatched_closed_orders_count: int = 0
    history_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_closed_trades": self.total_closed_trades,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "win_rate": _fmt_price(self.win_rate, decimals=4),
            "total_realized_pnl_usd": _fmt_price(self.total_realized_pnl_usd),
            "avg_realized_r_multiple": _fmt_price(self.avg_realized_r_multiple, decimals=2),
            "avg_entry_slippage_bps": _fmt_price(self.avg_entry_slippage_bps, decimals=2),
            "by_exit_reason": dict(self.by_exit_reason),
            "by_critic_cohort": dict(self.by_critic_cohort),
            "by_critic_haircut": dict(self.by_critic_haircut),
            "overdue_open_positions": [item.to_dict() for item in self.overdue_open_positions],
            "stale_open_orders": [item.to_dict() for item in self.stale_open_orders],
            "unmatched_closed_orders_count": self.unmatched_closed_orders_count,
            "history_truncated": self.history_truncated,
            "trades": [trade.to_dict() for trade in self.trades],
        }


@dataclass
class _ExitSlice:
    qty: Decimal
    price: Decimal
    order: PaperOrder | None
    filled_at: datetime | None


@dataclass
class _ExitPool:
    orders_by_id: dict[str, PaperOrder]
    ordered_sell_ids: list[str]
    remaining_order_qty: dict[str, Decimal]
    order_fill_price: dict[str, Decimal]
    order_fill_time: dict[str, datetime | None]
    fills_by_id: dict[str, AccountFillActivity]
    fills_by_order_id: dict[str, list[AccountFillActivity]]
    ordered_fill_ids: list[str]
    remaining_fill_qty: dict[str, Decimal]
    leg_owner_by_order_id: dict[str, str]
    consumed_order_ids: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class _SnapshotContext:
    by_cid: dict[str, Mapping[str, Any]]
    by_broker_id: dict[str, Mapping[str, Any]]


def build_realized_attribution(
    *,
    closed_orders: Sequence[PaperOrder],
    fill_activities: Sequence[AccountFillActivity],
    open_positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    snapshots: Sequence[Mapping[str, Any]],
    trading_date_et: date,
    stale_gtc_sessions: int = DEFAULT_STALE_GTC_SESSIONS,
    history_truncated: bool = False,
) -> AttributionSummary:
    """Compute exclusive FIFO realized P&L attribution and open overdue/stale flags."""
    validate_stale_gtc_sessions(stale_gtc_sessions)
    snap_ctx = _build_snapshot_context(snapshots)
    parent_leg_index = _build_combined_leg_index(closed_orders, open_orders, snapshots)
    pool = _build_exit_pool(closed_orders, fill_activities)
    entry_orders = _select_forseti_entries(closed_orders, snap_ctx)
    open_entry_ids, open_covered_qty = _identify_open_position_entry_ids(
        open_positions=open_positions,
        open_orders=open_orders,
        closed_orders=closed_orders,
        parent_leg_index=parent_leg_index,
        pool=pool,
    )

    trades: list[ClosedTradeAttribution] = []
    matched_entry_ids: set[str] = set()
    for entry in entry_orders:
        is_open_entry = bool(entry.order_id and entry.order_id in open_entry_ids)
        covered_open = open_covered_qty.get(entry.order_id, Decimal("0")) if entry.order_id else Decimal("0")
        trade = _attribute_entry_order(
            entry,
            pool=pool,
            snap_ctx=snap_ctx,
            is_open_entry=is_open_entry,
            covered_open_qty=covered_open,
        )
        if trade is None:
            continue
        trades.append(trade)
        if entry.order_id:
            matched_entry_ids.add(entry.order_id)

    overdue_positions = _find_overdue_open_positions(
        open_positions=open_positions,
        open_orders=open_orders,
        closed_orders=closed_orders,
        parent_leg_index=parent_leg_index,
        snap_ctx=snap_ctx,
        trading_date_et=trading_date_et,
    )
    stale_orders = _find_stale_open_orders(
        open_orders=open_orders,
        trading_date_et=trading_date_et,
        stale_gtc_sessions=stale_gtc_sessions,
    )
    unmatched_count = _count_unmatched_closed_orders(
        closed_orders=closed_orders,
        matched_entry_ids=matched_entry_ids | open_entry_ids,
        consumed_exit_ids=pool.consumed_order_ids,
    )
    return _summarize_trades(
        trades=trades,
        overdue_positions=overdue_positions,
        stale_orders=stale_orders,
        unmatched_closed_orders_count=unmatched_count,
        history_truncated=history_truncated,
    )


def _build_snapshot_context(snapshots: Sequence[Mapping[str, Any]]) -> _SnapshotContext:
    by_cid: dict[str, Mapping[str, Any]] = {}
    by_broker_id: dict[str, Mapping[str, Any]] = {}
    for snap in snapshots:
        if not isinstance(snap, Mapping):
            continue
        cid = _optional_text(snap.get("client_order_id"))
        if cid is not None:
            by_cid[cid] = snap
        broker_id = _optional_text(snap.get("broker_order_id"))
        if broker_id is not None:
            by_broker_id[broker_id] = snap
    return _SnapshotContext(by_cid=by_cid, by_broker_id=by_broker_id)


def _build_combined_leg_index(
    closed_orders: Sequence[PaperOrder],
    open_orders: Sequence[PaperOrder],
    snapshots: Sequence[Mapping[str, Any]],
) -> dict[str, ParentLegEntry]:
    combined = build_parent_leg_index(closed_orders, snapshots)
    open_index = build_parent_leg_index(open_orders, snapshots)
    for leg_id, entry in open_index.items():
        combined.setdefault(leg_id, entry)
    return combined


def _build_exit_pool(
    closed_orders: Sequence[PaperOrder],
    fill_activities: Sequence[AccountFillActivity],
) -> _ExitPool:
    fills_by_id: dict[str, AccountFillActivity] = {}
    fills_by_order_id: dict[str, list[AccountFillActivity]] = {}
    sell_fills: list[AccountFillActivity] = []
    remaining_fill_qty: dict[str, Decimal] = {}

    for fill in fill_activities:
        if not _is_valid_positive(fill.qty) or not _is_valid_positive(fill.price):
            continue
        if fill.activity_id:
            fills_by_id[fill.activity_id] = fill
        if fill.order_id:
            fills_by_order_id.setdefault(fill.order_id, []).append(fill)
        if fill.side.lower() == "sell" and fill.activity_id:
            sell_fills.append(fill)
            remaining_fill_qty[fill.activity_id] = fill.qty

    sell_fills.sort(key=lambda item: (_sort_ts(item.transaction_time), item.activity_id))
    ordered_fill_ids = [item.activity_id for item in sell_fills]

    orders_by_id, leg_owner_by_order_id = _collect_sell_orders(closed_orders)
    remaining_order_qty: dict[str, Decimal] = {}
    order_fill_price: dict[str, Decimal] = {}
    order_fill_time: dict[str, datetime | None] = {}

    for order_id, order in orders_by_id.items():
        qty, price, fill_ts = _resolve_order_fill_metrics(order, fills_by_order_id.get(order_id, ()))
        if qty is not None and qty > 0 and price is not None and price > 0:
            remaining_order_qty[order_id] = qty
            order_fill_price[order_id] = price
            order_fill_time[order_id] = fill_ts

    ordered_sell_ids = sorted(
        remaining_order_qty.keys(),
        key=lambda oid: (_sort_ts(order_fill_time.get(oid) or orders_by_id[oid].created_at), oid),
    )
    return _ExitPool(
        orders_by_id=orders_by_id,
        ordered_sell_ids=ordered_sell_ids,
        remaining_order_qty=remaining_order_qty,
        order_fill_price=order_fill_price,
        order_fill_time=order_fill_time,
        fills_by_id=fills_by_id,
        fills_by_order_id=fills_by_order_id,
        ordered_fill_ids=ordered_fill_ids,
        remaining_fill_qty=remaining_fill_qty,
        leg_owner_by_order_id=leg_owner_by_order_id,
    )


def _collect_sell_orders(
    closed_orders: Sequence[PaperOrder],
) -> tuple[dict[str, PaperOrder], dict[str, str]]:
    orders_by_id: dict[str, PaperOrder] = {}
    leg_owner_by_order_id: dict[str, str] = {}

    for order in closed_orders:
        if order.side.lower() == "sell" and order.order_id:
            orders_by_id[order.order_id] = _prefer_richer_order(orders_by_id.get(order.order_id), order)
        for leg in order.legs:
            if leg.order_id and order.client_order_id:
                leg_owner_by_order_id[leg.order_id] = order.client_order_id
            if leg.side.lower() == "sell" and leg.order_id:
                orders_by_id[leg.order_id] = _prefer_richer_order(orders_by_id.get(leg.order_id), leg)
    return orders_by_id, leg_owner_by_order_id


def _prefer_richer_order(existing: PaperOrder | None, candidate: PaperOrder) -> PaperOrder:
    if existing is None:
        return candidate
    if _order_richness(candidate) > _order_richness(existing):
        return candidate
    return existing


def _order_richness(order: PaperOrder) -> tuple[int, int, int, int]:
    return (
        1 if order.status.lower() == "filled" else 0,
        1 if _is_valid_positive(order.filled_qty) else 0,
        1 if _is_valid_positive(order.filled_avg_price) else 0,
        1 if order.filled_at is not None else 0,
    )


def _resolve_order_fill_metrics(
    order: PaperOrder,
    linked_fills: Sequence[AccountFillActivity],
) -> tuple[Decimal | None, Decimal | None, datetime | None]:
    qty = order.filled_qty if _is_valid_positive(order.filled_qty) else None
    price = order.filled_avg_price if _is_valid_positive(order.filled_avg_price) else None
    fill_ts = order.filled_at

    if linked_fills:
        valid_fills = [f for f in linked_fills if _is_valid_positive(f.qty) and _is_valid_positive(f.price)]
        if valid_fills:
            fill_qty = sum((f.qty for f in valid_fills), Decimal("0"))
            if qty is None and fill_qty > 0:
                qty = fill_qty
            if price is None and fill_qty > 0:
                weighted_notional = sum((f.qty * f.price for f in valid_fills), Decimal("0"))
                price = weighted_notional / fill_qty
            if fill_ts is None:
                timestamps = [f.transaction_time for f in valid_fills if f.transaction_time is not None]
                fill_ts = max(timestamps) if timestamps else None

    if qty is None and order.status.lower() == "filled":
        parsed_qty = _parse_optional_decimal(order.qty)
        if _is_valid_positive(parsed_qty):
            qty = parsed_qty

    if fill_ts is None and qty is not None and price is not None:
        fill_ts = order.canceled_at or order.created_at
    return qty, price, fill_ts


def _select_forseti_entries(
    closed_orders: Sequence[PaperOrder],
    snap_ctx: _SnapshotContext,
) -> list[PaperOrder]:
    entries: list[PaperOrder] = []
    for order in closed_orders:
        if order.side.lower() != "buy":
            continue
        is_forseti = (
            order.client_order_id.startswith("forseti-")
            or order.client_order_id in snap_ctx.by_cid
            or order.order_id in snap_ctx.by_broker_id
        )
        if is_forseti:
            entries.append(order)
    entries.sort(key=lambda item: (_sort_ts(item.filled_at or item.created_at), item.order_id))
    return entries


def _attribute_entry_order(
    entry: PaperOrder,
    *,
    pool: _ExitPool,
    snap_ctx: _SnapshotContext,
    is_open_entry: bool = False,
    covered_open_qty: Decimal = Decimal("0"),
) -> ClosedTradeAttribution | None:
    entry_qty, entry_fill_price, entry_filled_at = _resolve_order_fill_metrics(
        entry,
        pool.fills_by_order_id.get(entry.order_id, ()),
    )
    if (
        entry_qty is None
        or entry_qty <= 0
        or entry_fill_price is None
        or entry_fill_price <= 0
    ):
        return None

    target_exit_qty = max(Decimal("0"), entry_qty - covered_open_qty) if is_open_entry else entry_qty
    if target_exit_qty <= 0:
        return None

    snapshot = _find_snapshot_for_entry(entry, snap_ctx)
    exits = _consume_exit_slices(
        entry,
        entry_qty=target_exit_qty,
        entry_filled_at=entry_filled_at,
        pool=pool,
        allow_fifo_fallback=not is_open_entry,
    )
    if not exits:
        return None

    qty_filled = sum((slice_item.qty for slice_item in exits), Decimal("0"))
    if qty_filled <= 0:
        return None

    total_exit_notional = sum((slice_item.qty * slice_item.price for slice_item in exits), Decimal("0"))
    exit_fill_price = total_exit_notional / qty_filled
    exit_timestamps = [slice_item.filled_at for slice_item in exits if slice_item.filled_at is not None]
    exit_filled_at = max(exit_timestamps) if exit_timestamps else None

    entry_limit_price = _resolve_entry_limit_price(entry, snapshot)
    slippage_usd, slippage_bps = _compute_entry_slippage(entry_limit_price, entry_fill_price)
    initial_stop_loss = _resolve_initial_stop_loss(entry, snapshot)
    realized_pnl_usd = (exit_fill_price - entry_fill_price) * qty_filled
    realized_r = _compute_realized_r(entry_fill_price, exit_fill_price, initial_stop_loss)
    time_stop_at = _resolve_time_stop_date(entry_filled_at, snapshot)
    exit_reason = _classify_exit_reason(
        entry=entry,
        exits=exits,
        exit_fill_price=exit_fill_price,
        exit_filled_at=exit_filled_at,
        initial_stop_loss=initial_stop_loss,
        time_stop_at=time_stop_at,
        snapshot=snapshot,
    )
    holding_sessions = _compute_holding_sessions(entry_filled_at, exit_filled_at)
    return ClosedTradeAttribution(
        ticker=entry.symbol,
        client_order_id=entry.client_order_id or entry.order_id,
        trace_id=_resolve_trace_id(snapshot),
        critic_cohort=_resolve_critic_cohort(snapshot),
        entry_limit_price=entry_limit_price,
        entry_fill_price=entry_fill_price,
        entry_slippage_usd=slippage_usd,
        entry_slippage_bps=slippage_bps,
        exit_fill_price=exit_fill_price,
        qty_filled=qty_filled,
        realized_pnl_usd=realized_pnl_usd,
        initial_stop_loss=initial_stop_loss,
        realized_r_multiple=realized_r,
        exit_reason=exit_reason,
        entry_filled_at=entry_filled_at,
        exit_filled_at=exit_filled_at,
        holding_sessions=holding_sessions,
        time_stop_at=time_stop_at,
        critic_verdict=_resolve_critic_verdict(snapshot),
        critic_penalty=_resolve_critic_penalty(snapshot),
        critic_haircut_multiplier=_resolve_critic_haircut_multiplier(snapshot),
    )


def _consume_exit_slices(
    entry: PaperOrder,
    *,
    entry_qty: Decimal,
    entry_filled_at: datetime | None,
    pool: _ExitPool,
    allow_fifo_fallback: bool = True,
) -> list[_ExitSlice]:
    needed = entry_qty
    slices: list[_ExitSlice] = []

    for leg in entry.legs:
        if needed <= 0:
            break
        if leg.side.lower() != "sell" or not leg.order_id:
            continue
        needed = _take_from_order_id(leg.order_id, needed=needed, pool=pool, slices=slices)
        if needed > 0:
            needed = _take_from_order_fills(leg.order_id, needed=needed, pool=pool, slices=slices)

    if not allow_fifo_fallback:
        return slices

    if needed > 0:
        needed = _take_fifo_orders(
            symbol=entry.symbol,
            entry_cid=entry.client_order_id,
            entry_filled_at=entry_filled_at,
            needed=needed,
            pool=pool,
            slices=slices,
        )

    if needed > 0:
        _take_fifo_fills(
            symbol=entry.symbol,
            entry_cid=entry.client_order_id,
            entry_filled_at=entry_filled_at,
            needed=needed,
            pool=pool,
            slices=slices,
        )
    return slices


def _take_from_order_id(
    order_id: str,
    *,
    needed: Decimal,
    pool: _ExitPool,
    slices: list[_ExitSlice],
) -> Decimal:
    avail = pool.remaining_order_qty.get(order_id, Decimal("0"))
    if avail <= 0:
        return needed
    take = min(needed, avail)
    pool.remaining_order_qty[order_id] = avail - take
    pool.consumed_order_ids.add(order_id)
    _deduct_linked_fills(order_id, qty=take, pool=pool)
    slices.append(
        _ExitSlice(
            qty=take,
            price=pool.order_fill_price[order_id],
            order=pool.orders_by_id[order_id],
            filled_at=pool.order_fill_time.get(order_id),
        )
    )
    return needed - take


def _take_from_order_fills(
    order_id: str,
    *,
    needed: Decimal,
    pool: _ExitPool,
    slices: list[_ExitSlice],
) -> Decimal:
    for fill in pool.fills_by_order_id.get(order_id, ()):
        if needed <= 0:
            break
        if fill.side.lower() != "sell" or not fill.activity_id:
            continue
        avail = pool.remaining_fill_qty.get(fill.activity_id, Decimal("0"))
        if avail <= 0:
            continue
        take = min(needed, avail)
        pool.remaining_fill_qty[fill.activity_id] = avail - take
        slices.append(
            _ExitSlice(
                qty=take,
                price=fill.price,
                order=pool.orders_by_id.get(order_id),
                filled_at=fill.transaction_time,
            )
        )
        needed -= take
    return needed


def _take_fifo_orders(
    *,
    symbol: str,
    entry_cid: str,
    entry_filled_at: datetime | None,
    needed: Decimal,
    pool: _ExitPool,
    slices: list[_ExitSlice],
) -> Decimal:
    for order_id in pool.ordered_sell_ids:
        if needed <= 0:
            break
        if pool.remaining_order_qty.get(order_id, Decimal("0")) <= 0:
            continue
        order = pool.orders_by_id[order_id]
        if order.symbol != symbol:
            continue
        owner_cid = pool.leg_owner_by_order_id.get(order_id)
        if owner_cid is not None and owner_cid != entry_cid:
            continue
        exit_ts = pool.order_fill_time.get(order_id)
        if entry_filled_at is not None and exit_ts is not None and exit_ts < entry_filled_at:
            continue
        needed = _take_from_order_id(order_id, needed=needed, pool=pool, slices=slices)
    return needed


def _take_fifo_fills(
    *,
    symbol: str,
    entry_cid: str,
    entry_filled_at: datetime | None,
    needed: Decimal,
    pool: _ExitPool,
    slices: list[_ExitSlice],
) -> Decimal:
    for fill_id in pool.ordered_fill_ids:
        if needed <= 0:
            break
        avail = pool.remaining_fill_qty.get(fill_id, Decimal("0"))
        if avail <= 0:
            continue
        fill = pool.fills_by_id[fill_id]
        if fill.symbol != symbol:
            continue
        owner_cid = pool.leg_owner_by_order_id.get(fill.order_id)
        if owner_cid is not None and owner_cid != entry_cid:
            continue
        if entry_filled_at is not None and fill.transaction_time is not None and fill.transaction_time < entry_filled_at:
            continue
        take = min(needed, avail)
        pool.remaining_fill_qty[fill_id] = avail - take
        if fill.order_id and fill.order_id in pool.orders_by_id:
            pool.consumed_order_ids.add(fill.order_id)
        slices.append(
            _ExitSlice(
                qty=take,
                price=fill.price,
                order=pool.orders_by_id.get(fill.order_id),
                filled_at=fill.transaction_time,
            )
        )
        needed -= take
    return needed


def _deduct_linked_fills(order_id: str, *, qty: Decimal, pool: _ExitPool) -> None:
    remaining = qty
    for fill in pool.fills_by_order_id.get(order_id, ()):
        if remaining <= 0:
            break
        if not fill.activity_id:
            continue
        avail = pool.remaining_fill_qty.get(fill.activity_id, Decimal("0"))
        if avail <= 0:
            continue
        deduct = min(remaining, avail)
        pool.remaining_fill_qty[fill.activity_id] = avail - deduct
        remaining -= deduct


def _find_snapshot_for_entry(entry: PaperOrder, snap_ctx: _SnapshotContext) -> Mapping[str, Any] | None:
    if entry.client_order_id and entry.client_order_id in snap_ctx.by_cid:
        return snap_ctx.by_cid[entry.client_order_id]
    if entry.order_id and entry.order_id in snap_ctx.by_broker_id:
        return snap_ctx.by_broker_id[entry.order_id]
    return None


def _resolve_entry_limit_price(entry: PaperOrder, snapshot: Mapping[str, Any] | None) -> Decimal | None:
    parsed = _parse_optional_decimal(entry.limit_price)
    if _is_valid_positive(parsed):
        return parsed
    order_plan = _extract_order_plan(snapshot)
    plan_limit = _parse_optional_decimal(order_plan.get("limit_price"))
    return plan_limit if _is_valid_positive(plan_limit) else None


def _resolve_initial_stop_loss(entry: PaperOrder, snapshot: Mapping[str, Any] | None) -> Decimal | None:
    order_plan = _extract_order_plan(snapshot)
    for key in ("stop_loss_price", "stop_loss"):
        parsed = _parse_optional_decimal(order_plan.get(key))
        if _is_valid_positive(parsed):
            return parsed
    for leg in entry.legs:
        if leg.side.lower() == "sell" and leg.order_type.lower() in {"stop", "stop_limit"}:
            parsed = _parse_optional_decimal(leg.stop_price)
            if _is_valid_positive(parsed):
                return parsed
    return None


def _resolve_take_profits(
    entry: PaperOrder,
    snapshot: Mapping[str, Any] | None,
) -> tuple[Decimal | None, Decimal | None]:
    order_plan = _extract_order_plan(snapshot)
    tp1 = _parse_optional_decimal(order_plan.get("take_profit_price"))
    tp2 = _parse_optional_decimal(order_plan.get("take_profit_2"))
    if tp1 is None:
        for leg in entry.legs:
            if leg.side.lower() == "sell" and leg.order_type.lower() == "limit":
                parsed = _parse_optional_decimal(leg.limit_price)
                if _is_valid_positive(parsed):
                    tp1 = parsed
                    break
    return (tp1 if _is_valid_positive(tp1) else None, tp2 if _is_valid_positive(tp2) else None)


def _resolve_time_stop_date(
    entry_filled_at: datetime | None,
    snapshot: Mapping[str, Any] | None,
) -> date | None:
    order_plan = _extract_order_plan(snapshot)
    parsed = _parse_optional_date(order_plan.get("time_stop_at"))
    if parsed is not None:
        return parsed
    if entry_filled_at is not None:
        return nth_trading_session_after(_to_et_date(entry_filled_at), DEFAULT_TIME_STOP_SESSIONS)
    return None


def _resolve_trace_id(snapshot: Mapping[str, Any] | None) -> str | None:
    if snapshot is None:
        return None
    direct = _optional_text(snapshot.get("trace_id"))
    if direct is not None:
        return direct
    order_plan = _extract_order_plan(snapshot)
    return _optional_text(order_plan.get("trace_id"))


def _resolve_critic_cohort(snapshot: Mapping[str, Any] | None) -> CriticCohort:
    if snapshot is None:
        return "unknown"
    order_plan = _extract_order_plan(snapshot)
    raw = _optional_text(order_plan.get("critic_cohort")) or _optional_text(snapshot.get("critic_cohort"))
    if raw == "clean":
        return "clean"
    if raw == "penalized":
        return "penalized"
    return "unknown"


def _resolve_critic_verdict(snapshot: Mapping[str, Any] | None) -> str | None:
    if snapshot is None:
        return None
    top = _optional_text(snapshot.get("critic_verdict"))
    if top is not None:
        return top
    order_plan = _extract_order_plan(snapshot)
    return _optional_text(order_plan.get("critic_verdict"))


def _resolve_critic_penalty(snapshot: Mapping[str, Any] | None) -> Decimal | None:
    if snapshot is None:
        return None
    top = _parse_optional_decimal(snapshot.get("critic_penalty"))
    if top is not None:
        return top
    order_plan = _extract_order_plan(snapshot)
    return _parse_optional_decimal(order_plan.get("critic_penalty"))


def _resolve_critic_haircut_multiplier(snapshot: Mapping[str, Any] | None) -> Decimal | None:
    if snapshot is None:
        return None
    top = _parse_optional_decimal(snapshot.get("critic_haircut_multiplier"))
    if top is not None:
        return top
    order_plan = _extract_order_plan(snapshot)
    return _parse_optional_decimal(order_plan.get("critic_haircut_multiplier"))


def _critic_haircut_bucket(trade: ClosedTradeAttribution) -> str:
    if trade.critic_haircut_multiplier is not None and trade.critic_haircut_multiplier < Decimal("1"):
        return "haircutted"
    is_penalized = (
        trade.critic_cohort == "penalized"
        or (trade.critic_penalty is not None and trade.critic_penalty > Decimal("0"))
        or (
            trade.critic_verdict is not None
            and trade.critic_verdict.strip().lower() in HARD_BLOCK_VERDICTS
        )
    )
    if is_penalized:
        return "penalized_unhaircutted"
    if trade.critic_cohort == "clean" or trade.critic_verdict is not None or trade.critic_penalty is not None:
        return "clean"
    return "unknown"


def _compute_entry_slippage(
    entry_limit_price: Decimal | None,
    entry_fill_price: Decimal,
) -> tuple[Decimal | None, Decimal | None]:
    if entry_limit_price is None or entry_limit_price <= 0:
        return None, None
    slippage_usd = entry_fill_price - entry_limit_price
    slippage_bps = (slippage_usd / entry_limit_price) * BPS_MULTIPLIER
    return slippage_usd, slippage_bps


def _compute_realized_r(
    entry_fill_price: Decimal,
    exit_fill_price: Decimal,
    initial_stop_loss: Decimal | None,
) -> Decimal | None:
    if initial_stop_loss is None or entry_fill_price <= initial_stop_loss:
        return None
    risk_per_share = entry_fill_price - initial_stop_loss
    return (exit_fill_price - entry_fill_price) / risk_per_share


def _compute_holding_sessions(entry_filled_at: datetime | None, exit_filled_at: datetime | None) -> int | None:
    if entry_filled_at is None or exit_filled_at is None:
        return None
    return trading_sessions_between(_to_et_date(entry_filled_at), _to_et_date(exit_filled_at))


def _classify_exit_reason(
    *,
    entry: PaperOrder,
    exits: Sequence[_ExitSlice],
    exit_fill_price: Decimal,
    exit_filled_at: datetime | None,
    initial_stop_loss: Decimal | None,
    time_stop_at: date | None,
    snapshot: Mapping[str, Any] | None,
) -> str:
    tp1, tp2 = _resolve_take_profits(entry, snapshot)
    latest_exit = max(exits, key=lambda item: _sort_ts(item.filled_at))
    order = latest_exit.order
    if order is not None:
        if order.status.lower() == "canceled":
            return "cancelled"
        order_type = order.order_type.lower()
        if order_type in {"stop", "stop_limit"}:
            return "SL"
        if order_type == "limit":
            return _classify_limit_tp(entry.client_order_id, exit_fill_price, tp1=tp1, tp2=tp2)
        if order_type == "market":
            if time_stop_at is not None and exit_filled_at is not None and _to_et_date(exit_filled_at) >= time_stop_at:
                return "time_stop"
            if order.client_order_id.startswith(("forseti-timestop", "time-stop")):
                return "time_stop"
            return "manual"

    return _classify_by_price_fallback(
        entry_cid=entry.client_order_id,
        exit_fill_price=exit_fill_price,
        exit_filled_at=exit_filled_at,
        initial_stop_loss=initial_stop_loss,
        time_stop_at=time_stop_at,
        tp1=tp1,
        tp2=tp2,
    )


def _classify_limit_tp(
    entry_cid: str,
    exit_fill_price: Decimal,
    *,
    tp1: Decimal | None,
    tp2: Decimal | None,
) -> str:
    if entry_cid.endswith("-tp2"):
        return "TP2"
    if tp2 is not None and abs(exit_fill_price - tp2) <= PRICE_TOLERANCE:
        return "TP2"
    if tp1 is not None and tp2 is not None and tp2 > tp1 and exit_fill_price >= (tp1 + tp2) / Decimal("2"):
        return "TP2"
    return "TP1"


def _classify_by_price_fallback(
    *,
    entry_cid: str,
    exit_fill_price: Decimal,
    exit_filled_at: datetime | None,
    initial_stop_loss: Decimal | None,
    time_stop_at: date | None,
    tp1: Decimal | None,
    tp2: Decimal | None,
) -> str:
    if tp2 is not None and abs(exit_fill_price - tp2) <= PRICE_TOLERANCE:
        return "TP2"
    if tp1 is not None and abs(exit_fill_price - tp1) <= PRICE_TOLERANCE:
        return "TP2" if entry_cid.endswith("-tp2") else "TP1"
    if initial_stop_loss is not None and abs(exit_fill_price - initial_stop_loss) <= PRICE_TOLERANCE:
        return "SL"
    if time_stop_at is not None and exit_filled_at is not None and _to_et_date(exit_filled_at) >= time_stop_at:
        return "time_stop"
    return "unknown"


def _entry_open_remaining_qty(entry: PaperOrder, pool: _ExitPool) -> Decimal:
    entry_qty, _, _ = _resolve_order_fill_metrics(entry, pool.fills_by_order_id.get(entry.order_id, ()))
    if entry_qty is None or entry_qty <= 0:
        parsed = _parse_optional_decimal(entry.qty)
        if parsed is None or not parsed.is_finite() or parsed <= 0:
            return Decimal("0")
        entry_qty = parsed
    explicit_exited = Decimal("0")
    for leg in entry.legs:
        if leg.side.lower() == "sell" and leg.order_id:
            explicit_exited += pool.remaining_order_qty.get(leg.order_id, Decimal("0"))
    return max(Decimal("0"), entry_qty - explicit_exited)


def _open_order_entry_coverage(
    *,
    open_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    pool: _ExitPool,
    open_entry_ids: set[str],
    open_covered_qty: dict[str, Decimal],
) -> dict[str, Decimal]:
    covered_by_symbol: dict[str, Decimal] = {}
    for order in open_orders:
        entry_tuple = parent_leg_index.get(order.order_id)
        if entry_tuple is None or not entry_tuple[1].order_id:
            continue
        parent = entry_tuple[1]
        if parent.order_id in open_entry_ids:
            continue
        open_entry_ids.add(parent.order_id)
        rem_open = _entry_open_remaining_qty(parent, pool)
        if rem_open > 0:
            open_covered_qty[parent.order_id] = rem_open
            covered_by_symbol[parent.symbol] = covered_by_symbol.get(parent.symbol, Decimal("0")) + rem_open
    return covered_by_symbol


def _fill_position_open_entries(
    *,
    position: PaperPosition,
    already_covered: Decimal,
    closed_orders: Sequence[PaperOrder],
    pool: _ExitPool,
    open_entry_ids: set[str],
    open_covered_qty: dict[str, Decimal],
) -> None:
    remaining = abs(position.qty) - already_covered
    if remaining <= 0:
        return
    for buy in _sorted_filled_buys_for_symbol(position.symbol, closed_orders, forseti_only=False):
        if remaining <= 0:
            break
        if buy.order_id in open_entry_ids:
            continue
        rem_open = _entry_open_remaining_qty(buy, pool)
        if rem_open <= 0:
            continue
        take = min(remaining, rem_open)
        if buy.order_id:
            open_entry_ids.add(buy.order_id)
            open_covered_qty[buy.order_id] = open_covered_qty.get(buy.order_id, Decimal("0")) + take
        remaining -= take


def _identify_open_position_entry_ids(
    *,
    open_positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    pool: _ExitPool,
) -> tuple[set[str], dict[str, Decimal]]:
    open_entry_ids: set[str] = set()
    open_covered_qty: dict[str, Decimal] = {}
    covered_by_symbol = _open_order_entry_coverage(
        open_orders=open_orders,
        parent_leg_index=parent_leg_index,
        pool=pool,
        open_entry_ids=open_entry_ids,
        open_covered_qty=open_covered_qty,
    )
    for position in open_positions:
        if position.qty != 0:
            _fill_position_open_entries(
                position=position,
                already_covered=covered_by_symbol.get(position.symbol, Decimal("0")),
                closed_orders=closed_orders,
                pool=pool,
                open_entry_ids=open_entry_ids,
                open_covered_qty=open_covered_qty,
            )
    return open_entry_ids, open_covered_qty


def _sorted_filled_buys_for_symbol(
    symbol: str,
    closed_orders: Sequence[PaperOrder],
    *,
    forseti_only: bool,
) -> list[PaperOrder]:
    buys = [
        o
        for o in closed_orders
        if (
            o.symbol == symbol
            and o.side.lower() == "buy"
            and (not forseti_only or o.client_order_id.startswith("forseti-"))
            and (_is_valid_positive(o.filled_qty) or o.status.lower() == "filled")
        )
    ]
    buys.sort(key=lambda item: (_sort_ts(item.filled_at or item.created_at), item.order_id), reverse=True)
    return buys


def _find_overdue_open_positions(
    *,
    open_positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    snap_ctx: _SnapshotContext,
    trading_date_et: date,
) -> tuple[OverdueOpenPosition, ...]:
    overdue: list[OverdueOpenPosition] = []
    for position in open_positions:
        if position.qty == 0:
            continue
        time_stop_at, entry_date, resolved_cid = _resolve_open_position_timing(
            position=position,
            open_orders=open_orders,
            closed_orders=closed_orders,
            parent_leg_index=parent_leg_index,
            snap_ctx=snap_ctx,
        )
        if time_stop_at is None or trading_date_et < time_stop_at:
            continue
        if entry_date is not None:
            holding_sessions = trading_sessions_between(entry_date, trading_date_et)
        else:
            holding_sessions = DEFAULT_TIME_STOP_SESSIONS + trading_sessions_between(time_stop_at, trading_date_et)
        overdue.append(
            OverdueOpenPosition(
                symbol=position.symbol,
                holding_sessions=holding_sessions,
                time_stop_at=time_stop_at,
                client_order_id=resolved_cid,
            )
        )
    return tuple(overdue)


def _timing_from_open_orders(
    *,
    symbol: str,
    open_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
) -> tuple[date | None, date | None, str | None]:
    for order in open_orders:
        if order.symbol != symbol:
            continue
        entry = parent_leg_index.get(order.order_id)
        if entry is None:
            continue
        resolved_cid = entry[0]
        entry_date = _to_et_date(entry[1].filled_at) if entry[1].filled_at is not None else None
        time_stop_at = _snapshot_time_stop(entry[2])
        if time_stop_at is not None:
            return time_stop_at, entry_date, resolved_cid
    return None, None, None


def _active_buys_for_position(
    target_qty: Decimal,
    buys: Sequence[PaperOrder],
) -> list[PaperOrder]:
    if target_qty <= 0:
        return []
    covered = Decimal("0")
    active: list[PaperOrder] = []
    for buy in buys:
        order_qty = buy.filled_qty if _is_valid_positive(buy.filled_qty) else _parse_optional_decimal(buy.qty)
        if order_qty is None or order_qty <= 0:
            continue
        active.append(buy)
        covered += order_qty
        if covered >= target_qty:
            break
    return active


def _resolve_open_position_timing(
    *,
    position: PaperPosition,
    open_orders: Sequence[PaperOrder],
    closed_orders: Sequence[PaperOrder],
    parent_leg_index: Mapping[str, ParentLegEntry],
    snap_ctx: _SnapshotContext,
) -> tuple[date | None, date | None, str | None]:
    time_stop_at, entry_date, resolved_cid = _timing_from_open_orders(
        symbol=position.symbol,
        open_orders=open_orders,
        parent_leg_index=parent_leg_index,
    )
    if time_stop_at is not None:
        return time_stop_at, entry_date, resolved_cid

    buys = _sorted_filled_buys_for_symbol(position.symbol, closed_orders, forseti_only=True)
    active_buys = _active_buys_for_position(abs(position.qty), buys)
    entry_dates: list[date] = []

    for buy in active_buys:
        resolved_cid = resolved_cid or buy.client_order_id
        ts = buy.filled_at or buy.created_at
        if ts is not None:
            et_date = _to_et_date(ts)
            entry_dates.append(et_date)
            entry_date = entry_date or et_date
        snap = snap_ctx.by_cid.get(buy.client_order_id) or snap_ctx.by_broker_id.get(buy.order_id)
        snap_ts = _snapshot_time_stop(snap)
        if snap_ts is not None:
            return snap_ts, entry_date, buy.client_order_id

    if entry_dates:
        earliest_active = min(entry_dates)
        time_stop_at = nth_trading_session_after(earliest_active, DEFAULT_TIME_STOP_SESSIONS)
        entry_date = earliest_active
    return time_stop_at, entry_date, resolved_cid


def _find_stale_open_orders(
    *,
    open_orders: Sequence[PaperOrder],
    trading_date_et: date,
    stale_gtc_sessions: int,
) -> tuple[StaleOpenOrder, ...]:
    stale: list[StaleOpenOrder] = []
    for order in open_orders:
        is_entry_gtc = (
            order.client_order_id.startswith("forseti-")
            and order.side.lower() == "buy"
            and order.order_type.lower() == "limit"
            and order.time_in_force.lower() == "gtc"
        )
        if not is_entry_gtc or order.created_at is None:
            continue
        filled_qty = order.filled_qty if order.filled_qty is not None else Decimal("0")
        if filled_qty > 0:
            continue
        age_sessions = trading_sessions_between(_to_et_date(order.created_at), trading_date_et)
        if age_sessions >= stale_gtc_sessions:
            stale.append(
                StaleOpenOrder(
                    symbol=order.symbol,
                    order_id=order.order_id,
                    age_sessions=age_sessions,
                    client_order_id=order.client_order_id,
                )
            )
    return tuple(stale)


def _count_unmatched_closed_orders(
    *,
    closed_orders: Sequence[PaperOrder],
    matched_entry_ids: set[str],
    consumed_exit_ids: set[str],
) -> int:
    count = 0
    for order in closed_orders:
        has_fill = _is_valid_positive(order.filled_qty) or order.status.lower() in {"filled", "partially_filled"}
        if not has_fill:
            continue
        if order.order_id in matched_entry_ids or order.order_id in consumed_exit_ids:
            continue
        if order.side.lower() == "buy" and any(leg.order_id in consumed_exit_ids for leg in order.legs):
            continue
        count += 1
    return count


def _summarize_trades(
    *,
    trades: Sequence[ClosedTradeAttribution],
    overdue_positions: tuple[OverdueOpenPosition, ...],
    stale_orders: tuple[StaleOpenOrder, ...],
    unmatched_closed_orders_count: int,
    history_truncated: bool,
) -> AttributionSummary:
    total = len(trades)
    win_count = sum(1 for t in trades if t.realized_pnl_usd > 0)
    loss_count = sum(1 for t in trades if t.realized_pnl_usd < 0)
    win_rate = (Decimal(win_count) / Decimal(total)) if total > 0 else None
    total_pnl = sum((t.realized_pnl_usd for t in trades), Decimal("0"))

    r_values = [t.realized_r_multiple for t in trades if t.realized_r_multiple is not None]
    avg_r = (sum(r_values, Decimal("0")) / Decimal(len(r_values))) if r_values else None

    slip_values = [t.entry_slippage_bps for t in trades if t.entry_slippage_bps is not None]
    avg_slip = (sum(slip_values, Decimal("0")) / Decimal(len(slip_values))) if slip_values else None

    return AttributionSummary(
        trades=tuple(trades),
        total_closed_trades=total,
        win_count=win_count,
        loss_count=loss_count,
        win_rate=win_rate,
        total_realized_pnl_usd=total_pnl,
        avg_realized_r_multiple=avg_r,
        avg_entry_slippage_bps=avg_slip,
        by_exit_reason=_group_trade_stats(trades, key_fn=lambda t: t.exit_reason),
        by_critic_cohort=_group_trade_stats(trades, key_fn=lambda t: t.critic_cohort),
        by_critic_haircut=_group_trade_stats(trades, key_fn=_critic_haircut_bucket),
        overdue_open_positions=overdue_positions,
        stale_open_orders=stale_orders,
        unmatched_closed_orders_count=unmatched_closed_orders_count,
        history_truncated=history_truncated,
    )


def _group_trade_stats(
    trades: Sequence[ClosedTradeAttribution],
    *,
    key_fn: Any,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[ClosedTradeAttribution]] = {}
    for trade in trades:
        grouped.setdefault(str(key_fn(trade)), []).append(trade)

    summary: dict[str, dict[str, Any]] = {}
    for key, items in sorted(grouped.items()):
        count = len(items)
        wins = sum(1 for item in items if item.realized_pnl_usd > 0)
        losses = sum(1 for item in items if item.realized_pnl_usd < 0)
        pnl = sum((item.realized_pnl_usd for item in items), Decimal("0"))
        r_vals = [item.realized_r_multiple for item in items if item.realized_r_multiple is not None]
        avg_r = (sum(r_vals, Decimal("0")) / Decimal(len(r_vals))) if r_vals else None
        summary[key] = {
            "count": count,
            "win_count": wins,
            "loss_count": losses,
            "win_rate": _fmt_price(Decimal(wins) / Decimal(count), decimals=4) if count else None,
            "realized_pnl_usd": _fmt_price(pnl),
            "avg_realized_r_multiple": _fmt_price(avg_r, decimals=2),
        }
    return summary


def _extract_order_plan(snapshot: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(snapshot, Mapping):
        return {}
    order_plan = snapshot.get("order_plan")
    return order_plan if isinstance(order_plan, Mapping) else {}


def _snapshot_time_stop(snapshot: Mapping[str, Any] | None) -> date | None:
    order_plan = _extract_order_plan(snapshot)
    return _parse_optional_date(order_plan.get("time_stop_at"))


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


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


def _parse_optional_date(value: Any) -> date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def _is_valid_positive(value: Decimal | None) -> bool:
    return value is not None and value.is_finite() and value > 0


def _to_et_date(ts: datetime) -> date:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(ET_ZONE).date()


def _sort_ts(ts: datetime | None) -> datetime:
    if ts is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _fmt_price(value: Decimal | None, *, decimals: int = 2) -> str | None:
    if value is None or not value.is_finite():
        return None
    quant = Decimal(10) ** -decimals
    return f"{value.quantize(quant, rounding=ROUND_HALF_UP):.{decimals}f}"
