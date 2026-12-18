"""Execution orchestrator and output formatters for paper trading runs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import re
from typing import Any, Protocol, Sequence, runtime_checkable

import httpx

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.attribution import AttributionSummary
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.models import (
    AccountMode,
    BracketOrderPlan,
    ExecutionItemResult,
    ExecutionOutcome,
    ExecutionReport,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    SkippedSignal,
    SubmittedOrder,
    TimeInForce,
    TradeBacktestSnapshotSummary,
    TradeSignal,
    format_backtest_metrics_brief,
    format_decimal,
    redact_public_text,
    sanitize_snapshot_payload,
)
from scripts.paper_trading.planner import build_order_plans

DEFAULT_PENDING_SNAPSHOT_DIR = "/tmp/forseti-pending-snapshots"
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@runtime_checkable
class ForsetiBacktestClient(Protocol):
    """Minimal Forseti API contract for persisting trade-time backtest snapshots."""

    def persist_trade_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]: ...


def default_pending_snapshot_dir() -> Path:
    """Resolve the fallback directory for pending trade-time backtest snapshots."""
    raw = (os.getenv("FORSETI_PENDING_SNAPSHOT_DIR") or "").strip()
    return Path(raw or DEFAULT_PENDING_SNAPSHOT_DIR)


class PaperBroker(Protocol):
    """Minimal broker contract needed by the orchestrator."""

    def get_account(self) -> PaperAccount: ...

    def list_open_positions(self) -> list[PaperPosition]: ...

    def list_open_orders(self) -> list[PaperOrder]: ...

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder: ...


@dataclass
class _BrokerContext:
    checked: bool
    open_positions: set[str]
    open_orders: set[str]
    remaining_buying_power: Decimal | None


@dataclass(frozen=True)
class _BacktestSnapshotContext:
    forseti: ForsetiBacktestClient | None
    account_mode: AccountMode
    as_of_date: date | None
    pending_snapshot_dir: Path | None
    notes: list[str]


def execute_signals(
    signals: Sequence[TradeSignal],
    *,
    broker: PaperBroker | None,
    execute: bool,
    time_in_force: TimeInForce = "gtc",
    allow_duplicate: bool = False,
    duplicate_suffix: str | None = None,
    require_clean_critic: bool = False,
    forseti: ForsetiBacktestClient | None = None,
    account_mode: AccountMode = "paper",
    as_of_date: date | None = None,
    pending_snapshot_dir: Path | None = None,
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
) -> ExecutionReport:
    """Plan and optionally submit Alpaca Paper bracket orders for parsed Forseti signals."""
    if account_mode not in ("paper", "live"):
        raise ValueError(f"Unsupported account_mode: {account_mode!r}")
    if execute and broker is None:
        raise ValueError(
            "Alpaca Paper credentials (ALPACA_PAPER_API_KEY and ALPACA_PAPER_API_SECRET) "
            "are required when --execute is enabled."
        )

    notes: list[str] = []
    broker_context = _load_broker_context(broker, execute=execute, notes=notes)
    snapshot_context = _BacktestSnapshotContext(
        forseti=forseti,
        account_mode=account_mode,
        as_of_date=as_of_date,
        pending_snapshot_dir=pending_snapshot_dir,
        notes=notes,
    )
    suffix = _resolve_duplicate_suffix(allow_duplicate, duplicate_suffix)
    seen_trade_symbols: set[str] = set()
    results: list[ExecutionItemResult] = []

    for index, signal in enumerate(signals, start=1):
        item_suffix = f"{suffix}-{index}" if suffix is not None else None
        item_results = _process_signal(
            signal,
            broker=broker,
            broker_context=broker_context,
            seen_trade_symbols=seen_trade_symbols,
            execute=execute,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            id_suffix=item_suffix,
            require_clean_critic=require_clean_critic,
            snapshot_context=snapshot_context,
            split_tp2=split_tp2,
            tp1_partial_exit_pct=tp1_partial_exit_pct,
        )
        results.extend(item_results)

    return ExecutionReport(
        mode="execute" if execute else "dry_run",
        broker_checked=broker_context.checked,
        results=tuple(results),
        notes=tuple(notes),
    )


def render_execution_report(report: ExecutionReport) -> str:
    """Render a redacted human-readable summary of planned or submitted paper orders."""
    lines = [
        f"Mode: {report.mode} | Broker duplicate check: {'yes' if report.broker_checked else 'skipped'}",
    ]
    for note in report.notes:
        lines.append(f"Note: {note}")

    if not report.results:
        lines.append("No Forseti signals to evaluate.")
        return redact_public_text("\n".join(lines) + "\n")

    for item in report.results:
        lines.extend(_render_item_lines(item))

    lines.extend(_render_backtest_snapshots_lines(report.results))

    if report.mode == "dry_run" and any(item.outcome == "dry_run" for item in report.results):
        lines.append("Dry-run only: pass --execute to submit these bracket orders to Alpaca Paper Trading.")
    if report.mode == "execute" and any(item.outcome == "submitted" for item in report.results):
        lines.append("Submitted orders appear automatically in TradingView when connected to your Alpaca Paper account.")
    return redact_public_text("\n".join(lines) + "\n")


def render_account_status(
    account: PaperAccount,
    positions: Sequence[PaperPosition],
    orders: Sequence[PaperOrder],
    *,
    attribution: AttributionSummary | None = None,
) -> str:
    """Render a redacted snapshot of Alpaca Paper balances, positions, orders, and attribution."""
    lines = [
        f"Alpaca Paper Account ({account.status})",
        (
            f"  Equity: {account.currency} {account.equity:.2f} | "
            f"Cash: {account.currency} {account.cash:.2f} | "
            f"Buying Power: {account.currency} {account.buying_power:.2f}"
        ),
        f"Open Positions ({len(positions)}):",
    ]
    if not positions:
        lines.append("  (none)")
    for position in positions:
        lines.append(
            f"  {position.symbol}: {position.qty} sh ({position.side}) "
            f"avg=${position.avg_entry_price:.2f} curr=${position.current_price:.2f} "
            f"P/L=${position.unrealized_pl:.2f}"
        )

    lines.append(f"Open Orders ({len(orders)}):")
    if not orders:
        lines.append("  (none)")
    for order in orders:
        price_note = _format_order_prices(order)
        lines.append(
            f"  {order.symbol}: {order.side.upper()} {order.qty} {order.order_type} "
            f"{price_note}tif={order.time_in_force} status={order.status} id={order.order_id}"
        )

    if attribution is not None:
        lines.extend(_render_attribution_status_lines(attribution))

    return redact_public_text("\n".join(lines) + "\n")


def _render_attribution_status_lines(attribution: AttributionSummary) -> list[str]:
    win_rate_text = (
        f"{(attribution.win_rate * Decimal('100')):.1f}%"
        if attribution.win_rate is not None
        else "n/a"
    )
    avg_r_text = (
        f"{format_decimal(attribution.avg_realized_r_multiple, max_decimals=2)}R"
        if attribution.avg_realized_r_multiple is not None
        else "n/a"
    )
    avg_slip_text = (
        f"{format_decimal(attribution.avg_entry_slippage_bps, max_decimals=2)} bps"
        if attribution.avg_entry_slippage_bps is not None
        else "n/a"
    )
    lines = [
        (
            f"Realized P&L Attribution ({attribution.total_closed_trades} closed, "
            f"wins={attribution.win_count}, losses={attribution.loss_count}, win_rate={win_rate_text}):"
        ),
        (
            f"  Total Realized P/L: USD {attribution.total_realized_pnl_usd:.2f} | "
            f"Avg R: {avg_r_text} | Avg Entry Slippage: {avg_slip_text} | "
            f"Unmatched Closed Orders: {attribution.unmatched_closed_orders_count}"
        ),
    ]
    if attribution.history_truncated:
        lines.append("  Warning: Closed order/fill history was truncated at pagination limit.")
    for trade in attribution.trades:
        r_str = (
            f"{format_decimal(trade.realized_r_multiple, max_decimals=2)}R"
            if trade.realized_r_multiple is not None
            else "n/a"
        )
        sess_str = str(trade.holding_sessions) if trade.holding_sessions is not None else "n/a"
        lines.append(
            f"  {trade.ticker} [{trade.critic_cohort}]: qty={format_decimal(trade.qty_filled)} "
            f"entry=${trade.entry_fill_price:.2f} exit=${trade.exit_fill_price:.2f} "
            f"pnl=${trade.realized_pnl_usd:.2f} R={r_str} reason={trade.exit_reason} "
            f"sessions={sess_str} cid={trade.client_order_id}"
        )
    if attribution.overdue_open_positions:
        lines.append(f"Overdue Open Positions ({len(attribution.overdue_open_positions)}):")
        for pos in attribution.overdue_open_positions:
            lines.append(
                f"  {pos.symbol}: holding_sessions={pos.holding_sessions} "
                f"time_stop_at={pos.time_stop_at.isoformat()} cid={pos.client_order_id or 'n/a'}"
            )
    if attribution.stale_open_orders:
        lines.append(f"Stale Open GTC Orders ({len(attribution.stale_open_orders)}):")
        for stale in attribution.stale_open_orders:
            lines.append(
                f"  {stale.symbol}: age_sessions={stale.age_sessions} "
                f"order_id={stale.order_id} cid={stale.client_order_id or 'n/a'}"
            )
    return lines


def _load_broker_context(
    broker: PaperBroker | None,
    *,
    execute: bool,
    notes: list[str],
) -> _BrokerContext:
    if broker is None:
        notes.append("Alpaca credentials not configured (or --skip-broker-check used); duplicate broker checks skipped.")
        return _BrokerContext(checked=False, open_positions=set(), open_orders=set(), remaining_buying_power=None)

    open_positions = {position.symbol for position in broker.list_open_positions() if position.qty != 0}
    open_orders = {order.symbol for order in broker.list_open_orders()}
    remaining_buying_power: Decimal | None = None

    if execute:
        account = broker.get_account()
        _ensure_account_tradable(account)
        remaining_buying_power = account.buying_power

    return _BrokerContext(
        checked=True,
        open_positions=open_positions,
        open_orders=open_orders,
        remaining_buying_power=remaining_buying_power,
    )


def _ensure_account_tradable(account: PaperAccount) -> None:
    if account.status.upper() != "ACTIVE":
        raise AlpacaApiError(f"Alpaca Paper account status is '{account.status}', expected 'ACTIVE'.")
    if account.account_blocked or account.trading_blocked:
        raise AlpacaApiError("Alpaca Paper account is currently blocked from trading.")


def _resolve_duplicate_suffix(allow_duplicate: bool, duplicate_suffix: str | None) -> str | None:
    if not allow_duplicate:
        return None
    if duplicate_suffix:
        return duplicate_suffix
    return datetime.now(timezone.utc).strftime("dup%Y%m%dT%H%M%SZ")


def _process_signal(
    signal: TradeSignal,
    *,
    broker: PaperBroker | None,
    broker_context: _BrokerContext,
    seen_trade_symbols: set[str],
    execute: bool,
    time_in_force: TimeInForce,
    allow_duplicate: bool,
    id_suffix: str | None,
    require_clean_critic: bool = False,
    snapshot_context: _BacktestSnapshotContext | None = None,
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
) -> list[ExecutionItemResult]:
    planned = build_order_plans(
        signal,
        time_in_force=time_in_force,
        id_suffix=id_suffix,
        split_tp2=split_tp2,
        tp1_partial_exit_pct=tp1_partial_exit_pct,
    )
    if isinstance(planned, SkippedSignal):
        outcome: ExecutionOutcome = "rejected" if planned.is_error else "skipped"
        return [
            ExecutionItemResult(
                ticker=planned.ticker,
                outcome=outcome,
                reason=planned.reason,
                detail=planned.detail,
            )
        ]

    primary_plan = planned[0]
    critic_skip = _check_critic_gate(signal, primary_plan, require_clean_critic=require_clean_critic)
    if critic_skip is not None:
        return [critic_skip]

    duplicate_skip = _check_duplicate_symbol(
        primary_plan.symbol,
        broker_context=broker_context,
        seen_trade_symbols=seen_trade_symbols,
        allow_duplicate=allow_duplicate,
    )
    if duplicate_skip is not None:
        return [duplicate_skip]

    combined_notional = sum((plan.estimated_notional_usd for plan in planned), Decimal("0"))
    if _exceeds_notional_buying_power(combined_notional, broker_context.remaining_buying_power):
        return [
            ExecutionItemResult(
                ticker=primary_plan.symbol,
                outcome="rejected",
                reason="insufficient_buying_power",
                detail=(
                    f"Estimated order notional ${combined_notional:.2f} exceeds remaining "
                    f"paper buying power ${broker_context.remaining_buying_power:.2f}."
                ),
                plan=primary_plan,
            )
        ]

    if not execute:
        seen_trade_symbols.add(primary_plan.symbol)
        return [
            ExecutionItemResult(
                ticker=plan.symbol,
                outcome="dry_run",
                reason="ready_to_submit",
                detail=(
                    f"BUY {plan.qty} {plan.symbol} LIMIT @ ${plan.limit_price:.2f} "
                    f"(SL=${plan.stop_loss_price:.2f}, TP=${plan.take_profit_price:.2f}, "
                    f"tif={plan.time_in_force})."
                ),
                plan=plan,
            )
            for plan in planned
        ]

    assert broker is not None
    return [
        _submit_plan(
            plan,
            broker=broker,
            broker_context=broker_context,
            seen_trade_symbols=seen_trade_symbols,
            snapshot_context=snapshot_context,
        )
        for plan in planned
    ]


def _check_critic_gate(
    signal: TradeSignal,
    plan: BracketOrderPlan,
    *,
    require_clean_critic: bool,
) -> ExecutionItemResult | None:
    if not require_clean_critic or signal.critic_effect is None:
        return None
    if not signal.critic_effect.blocks_auto_execute:
        return None
    return ExecutionItemResult(
        ticker=plan.symbol,
        outcome="skipped",
        reason="critic_penalty_requires_review",
        detail=(
            f"Paused auto-execution because Critic flagged this trade ({signal.critic_effect.describe()}); "
            "pass --allow-critic-penalty to submit anyway."
        ),
        plan=plan,
    )


def _check_duplicate_symbol(
    symbol: str,
    *,
    broker_context: _BrokerContext,
    seen_trade_symbols: set[str],
    allow_duplicate: bool,
) -> ExecutionItemResult | None:
    if allow_duplicate:
        return None
    if symbol in seen_trade_symbols:
        return ExecutionItemResult(
            ticker=symbol,
            outcome="skipped",
            reason="duplicate_in_batch",
            detail=f"{symbol} was already planned/submitted earlier in this run.",
        )
    if symbol in broker_context.open_positions:
        return ExecutionItemResult(
            ticker=symbol,
            outcome="skipped",
            reason="already_open_position",
            detail=f"{symbol} already has an open position in Alpaca Paper (pass --allow-duplicate to override).",
        )
    if symbol in broker_context.open_orders:
        return ExecutionItemResult(
            ticker=symbol,
            outcome="skipped",
            reason="already_open_order",
            detail=f"{symbol} already has an open order in Alpaca Paper (pass --allow-duplicate to override).",
        )
    return None


def _exceeds_notional_buying_power(notional_usd: Decimal, remaining_buying_power: Decimal | None) -> bool:
    if remaining_buying_power is None:
        return False
    return notional_usd > remaining_buying_power


def _submit_plan(
    plan: BracketOrderPlan,
    *,
    broker: PaperBroker,
    broker_context: _BrokerContext,
    seen_trade_symbols: set[str],
    snapshot_context: _BacktestSnapshotContext | None = None,
) -> ExecutionItemResult:
    try:
        submitted = broker.submit_bracket_order(plan)
    except AlpacaApiError as exc:
        return ExecutionItemResult(
            ticker=plan.symbol,
            outcome="failed",
            reason="broker_order_rejected",
            detail=str(exc),
            plan=plan,
        )

    seen_trade_symbols.add(plan.symbol)
    if broker_context.remaining_buying_power is not None:
        broker_context.remaining_buying_power -= plan.estimated_notional_usd

    backtest_snapshot, backtest_warning, pending_path = _persist_order_backtest_snapshot(
        plan=plan,
        submitted=submitted,
        snapshot_context=snapshot_context,
    )
    return ExecutionItemResult(
        ticker=plan.symbol,
        outcome="submitted",
        reason="order_submitted",
        detail=(
            f"Submitted bracket order {submitted.order_id} ({submitted.status}): "
            f"BUY {plan.qty} {plan.symbol} LIMIT @ ${plan.limit_price:.2f} "
            f"(SL=${plan.stop_loss_price:.2f}, TP1=${plan.take_profit_price:.2f})."
        ),
        plan=plan,
        submitted_order=submitted,
        backtest_snapshot=backtest_snapshot,
        backtest_warning=backtest_warning,
        pending_snapshot_path=pending_path,
    )


def build_trade_snapshot_request(
    *,
    plan: BracketOrderPlan,
    submitted: SubmittedOrder,
    account_mode: AccountMode,
    as_of_date: date | None,
) -> dict[str, Any]:
    """Build a redacted TradeBacktestSnapshotRequest payload from an accepted broker order."""
    client_order_id = submitted.client_order_id or plan.client_order_id
    raw_payload: dict[str, Any] = {
        "client_order_id": client_order_id,
        "account_mode": account_mode,
        "ticker": plan.symbol,
        "broker_order_id": submitted.order_id,
        "trace_id": plan.trace_id,
        "agent_run_id": None,
        "as_of_date": as_of_date.isoformat() if as_of_date is not None else None,
        "start_date": None,
        "order_plan": plan.to_summary_dict(),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    return dict(sanitize_snapshot_payload(raw_payload))


def _persist_order_backtest_snapshot(
    *,
    plan: BracketOrderPlan,
    submitted: SubmittedOrder,
    snapshot_context: _BacktestSnapshotContext | None,
) -> tuple[TradeBacktestSnapshotSummary | None, str | None, str | None]:
    if snapshot_context is None or snapshot_context.forseti is None:
        return None, None, None

    request_payload = build_trade_snapshot_request(
        plan=plan,
        submitted=submitted,
        account_mode=snapshot_context.account_mode,
        as_of_date=snapshot_context.as_of_date,
    )
    client_order_id = str(request_payload["client_order_id"])
    try:
        response_payload = snapshot_context.forseti.persist_trade_snapshot(request_payload)
        summary = TradeBacktestSnapshotSummary.from_api_response(
            response_payload,
            fallback_client_order_id=client_order_id,
            fallback_account_mode=snapshot_context.account_mode,
            fallback_ticker=plan.symbol,
        )
        return summary, None, None
    except (ForsetiApiError, httpx.HTTPError) as exc:
        pending_path = _write_pending_snapshot(
            request_payload,
            client_order_id=client_order_id,
            pending_snapshot_dir=snapshot_context.pending_snapshot_dir,
        )
        snapshot_context.notes.append(
            f"backtest_persist_failed for {plan.symbol} ({client_order_id}): "
            f"{redact_public_text(str(exc))}. Replay with: "
            f"python -m scripts.paper_trading --replay-pending-snapshot {pending_path} "
            f'--forseti-url "$FORSETI_API_BASE_URL"'
        )
        return None, "backtest_persist_failed", str(pending_path)


def _write_pending_snapshot(
    payload: dict[str, Any],
    *,
    client_order_id: str,
    pending_snapshot_dir: Path | None,
) -> Path:
    target_dir = pending_snapshot_dir or default_pending_snapshot_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_id = _SAFE_FILENAME_RE.sub("-", client_order_id).strip("-") or "snapshot"
    artifact_path = target_dir / f"pending-{safe_id}.json"
    redacted_payload = sanitize_snapshot_payload(payload)
    artifact_path.write_text(json.dumps(redacted_payload, indent=2) + "\n", encoding="utf-8")
    return artifact_path


def _render_backtest_snapshots_lines(results: Sequence[ExecutionItemResult]) -> list[str]:
    snapshot_items = [
        item for item in results if item.backtest_snapshot is not None or item.backtest_warning is not None
    ]
    if not snapshot_items:
        return []
    lines = ["Backtest Snapshots:"]
    seen_caveats: list[str] = []
    for item in snapshot_items:
        snap = item.backtest_snapshot
        if snap is not None:
            lines.append(f"  - {snap.ticker} ({snap.account_mode}, client_order_id={snap.client_order_id}):")
            lines.append(f"      Symbol: {format_backtest_metrics_brief(snap.symbol_summary)}")
            lines.append(f"      Portfolio: {format_backtest_metrics_brief(snap.portfolio_summary)}")
            if snap.survivorship_caveat and snap.survivorship_caveat not in seen_caveats:
                seen_caveats.append(snap.survivorship_caveat)
        if item.backtest_warning:
            pending_info = f" pending_snapshot={item.pending_snapshot_path}" if item.pending_snapshot_path else ""
            lines.append(f"  - {item.ticker}: warning={item.backtest_warning}{pending_info}")
    for caveat in seen_caveats:
        lines.append(f"  Survivorship caveat: {caveat}")
    return lines


def _render_item_lines(item: ExecutionItemResult) -> list[str]:
    lines = [f"[{item.outcome.upper()}] {item.ticker} ({item.reason}): {item.detail}"]
    if item.plan is None:
        return lines
    plan = item.plan
    lines.append(
        f"  Bracket: entry_range=[${plan.entry_range[0]:.2f}, ${plan.entry_range[1]:.2f}] "
        f"| notional=${plan.estimated_notional_usd:.2f} | client_order_id={plan.client_order_id}"
    )
    if plan.take_profit_2 is not None and plan.take_profit_price != plan.take_profit_2:
        lines.append(f"  Reference TP2 (not submitted): ${plan.take_profit_2:.2f}")
    if plan.time_stop_at is not None:
        lines.append(
            f"  Thesis reassessment date (time_stop_at, not broker GTD): {plan.time_stop_at.isoformat()}"
        )
    if plan.warnings:
        lines.append(f"  Forseti warnings: {', '.join(plan.warnings)}")
    return lines


def _format_order_prices(order: PaperOrder) -> str:
    fragments: list[str] = []
    if order.limit_price is not None:
        fragments.append(f"limit=${order.limit_price}")
    if order.stop_price is not None:
        fragments.append(f"stop=${order.stop_price}")
    return (" ".join(fragments) + " ") if fragments else ""
