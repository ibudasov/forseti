"""Execution orchestrator and output formatters for paper trading runs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Protocol, Sequence

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.models import (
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
    TradeSignal,
)
from scripts.paper_trading.planner import build_order_plan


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


def execute_signals(
    signals: Sequence[TradeSignal],
    *,
    broker: PaperBroker | None,
    execute: bool,
    time_in_force: TimeInForce = "gtc",
    allow_duplicate: bool = False,
    duplicate_suffix: str | None = None,
    require_clean_critic: bool = False,
) -> ExecutionReport:
    """Plan and optionally submit Alpaca Paper bracket orders for parsed Forseti signals."""
    if execute and broker is None:
        raise ValueError(
            "Alpaca Paper credentials (ALPACA_PAPER_API_KEY and ALPACA_PAPER_API_SECRET) "
            "are required when --execute is enabled."
        )

    notes: list[str] = []
    broker_context = _load_broker_context(broker, execute=execute, notes=notes)
    suffix = _resolve_duplicate_suffix(allow_duplicate, duplicate_suffix)
    seen_trade_symbols: set[str] = set()
    results: list[ExecutionItemResult] = []

    for index, signal in enumerate(signals, start=1):
        item_suffix = f"{suffix}-{index}" if suffix is not None else None
        item_result = _process_signal(
            signal,
            broker=broker,
            broker_context=broker_context,
            seen_trade_symbols=seen_trade_symbols,
            execute=execute,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            id_suffix=item_suffix,
            require_clean_critic=require_clean_critic,
        )
        results.append(item_result)

    return ExecutionReport(
        mode="execute" if execute else "dry_run",
        broker_checked=broker_context.checked,
        results=tuple(results),
        notes=tuple(notes),
    )


def render_execution_report(report: ExecutionReport) -> str:
    """Render a concise human-readable summary of planned or submitted paper orders."""
    lines = [
        f"Mode: {report.mode} | Broker duplicate check: {'yes' if report.broker_checked else 'skipped'}",
    ]
    for note in report.notes:
        lines.append(f"Note: {note}")

    if not report.results:
        lines.append("No Forseti signals to evaluate.")
        return "\n".join(lines) + "\n"

    for item in report.results:
        lines.extend(_render_item_lines(item))

    if report.mode == "dry_run" and any(item.outcome == "dry_run" for item in report.results):
        lines.append("Dry-run only: pass --execute to submit these bracket orders to Alpaca Paper Trading.")
    if report.mode == "execute" and any(item.outcome == "submitted" for item in report.results):
        lines.append("Submitted orders appear automatically in TradingView when connected to your Alpaca Paper account.")
    return "\n".join(lines) + "\n"


def render_account_status(
    account: PaperAccount,
    positions: Sequence[PaperPosition],
    orders: Sequence[PaperOrder],
) -> str:
    """Render a human-readable snapshot of Alpaca Paper account balances, positions, and open orders."""
    lines = [
        f"Alpaca Paper Account {account.account_number} ({account.status})",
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
    return "\n".join(lines) + "\n"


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
) -> ExecutionItemResult:
    planned = build_order_plan(signal, time_in_force=time_in_force, id_suffix=id_suffix)
    if isinstance(planned, SkippedSignal):
        outcome: ExecutionOutcome = "rejected" if planned.is_error else "skipped"
        return ExecutionItemResult(
            ticker=planned.ticker,
            outcome=outcome,
            reason=planned.reason,
            detail=planned.detail,
        )

    critic_skip = _check_critic_gate(signal, planned, require_clean_critic=require_clean_critic)
    if critic_skip is not None:
        return critic_skip

    duplicate_skip = _check_duplicate_symbol(
        planned.symbol,
        broker_context=broker_context,
        seen_trade_symbols=seen_trade_symbols,
        allow_duplicate=allow_duplicate,
    )
    if duplicate_skip is not None:
        return duplicate_skip

    if _exceeds_buying_power(planned, broker_context.remaining_buying_power):
        return ExecutionItemResult(
            ticker=planned.symbol,
            outcome="rejected",
            reason="insufficient_buying_power",
            detail=(
                f"Estimated order notional ${planned.estimated_notional_usd:.2f} exceeds remaining "
                f"paper buying power ${broker_context.remaining_buying_power:.2f}."
            ),
            plan=planned,
        )

    if not execute:
        seen_trade_symbols.add(planned.symbol)
        return ExecutionItemResult(
            ticker=planned.symbol,
            outcome="dry_run",
            reason="ready_to_submit",
            detail=(
                f"BUY {planned.qty} {planned.symbol} LIMIT @ ${planned.limit_price:.2f} "
                f"(SL=${planned.stop_loss_price:.2f}, TP1=${planned.take_profit_price:.2f}, "
                f"tif={planned.time_in_force})."
            ),
            plan=planned,
        )

    assert broker is not None
    return _submit_plan(
        planned,
        broker=broker,
        broker_context=broker_context,
        seen_trade_symbols=seen_trade_symbols,
    )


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


def _exceeds_buying_power(plan: BracketOrderPlan, remaining_buying_power: Decimal | None) -> bool:
    if remaining_buying_power is None:
        return False
    return plan.estimated_notional_usd > remaining_buying_power


def _submit_plan(
    plan: BracketOrderPlan,
    *,
    broker: PaperBroker,
    broker_context: _BrokerContext,
    seen_trade_symbols: set[str],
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
    )


def _render_item_lines(item: ExecutionItemResult) -> list[str]:
    lines = [f"[{item.outcome.upper()}] {item.ticker} ({item.reason}): {item.detail}"]
    if item.plan is None:
        return lines
    plan = item.plan
    lines.append(
        f"  Bracket: entry_range=[${plan.entry_range[0]:.2f}, ${plan.entry_range[1]:.2f}] "
        f"| notional=${plan.estimated_notional_usd:.2f} | client_order_id={plan.client_order_id}"
    )
    if plan.take_profit_2 is not None:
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
