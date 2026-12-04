"""Immutable domain models for Forseti-to-Alpaca paper trading orders."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, Literal

TimeInForce = Literal["gtc", "day"]
Decision = Literal["trade", "watchlist", "no_trade"]
ExecutionOutcome = Literal["dry_run", "submitted", "skipped", "rejected", "failed"]


@dataclass(frozen=True)
class TradeSignal:
    """Normalized recommendation extracted from Forseti POST /analyze or GET /screening."""

    ticker: str
    decision: Decision | None
    status: Literal["ok", "error"] = "ok"
    entry_range: tuple[Decimal, Decimal] | None = None
    stop_loss: Decimal | None = None
    take_profit: tuple[Decimal, Decimal] | None = None
    risk_reward: Decimal | None = None
    position_size_eur: Decimal | None = None
    confidence: Decimal | None = None
    time_stop_at: date | None = None
    trace_id: str | None = None
    generated_at: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class BracketOrderPlan:
    """Validated long bracket limit buy order ready for Alpaca Paper Trading API v2."""

    symbol: str
    qty: int
    limit_price: Decimal
    stop_loss_price: Decimal
    take_profit_price: Decimal
    time_in_force: TimeInForce
    client_order_id: str
    entry_range: tuple[Decimal, Decimal]
    take_profit_2: Decimal | None = None
    position_size_eur: Decimal | None = None
    time_stop_at: date | None = None
    trace_id: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def estimated_notional_usd(self) -> Decimal:
        return (self.limit_price * Decimal(self.qty)).quantize(Decimal("0.01"))

    def to_alpaca_payload(self) -> dict[str, Any]:
        """Serialize to Alpaca REST API v2 POST /v2/orders bracket payload."""
        return {
            "symbol": self.symbol,
            "qty": str(self.qty),
            "side": "buy",
            "type": "limit",
            "limit_price": f"{self.limit_price:.2f}",
            "time_in_force": self.time_in_force,
            "order_class": "bracket",
            "client_order_id": self.client_order_id,
            "take_profit": {"limit_price": f"{self.take_profit_price:.2f}"},
            "stop_loss": {"stop_price": f"{self.stop_loss_price:.2f}"},
        }

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "limit_price": f"{self.limit_price:.2f}",
            "stop_loss_price": f"{self.stop_loss_price:.2f}",
            "take_profit_price": f"{self.take_profit_price:.2f}",
            "take_profit_2": f"{self.take_profit_2:.2f}" if self.take_profit_2 is not None else None,
            "time_in_force": self.time_in_force,
            "estimated_notional_usd": f"{self.estimated_notional_usd:.2f}",
            "client_order_id": self.client_order_id,
            "time_stop_at": self.time_stop_at.isoformat() if self.time_stop_at is not None else None,
            "trace_id": self.trace_id,
            "warnings": list(self.warnings),
            "alpaca_payload": self.to_alpaca_payload(),
        }


@dataclass(frozen=True)
class SkippedSignal:
    """A Forseti signal that will not produce an order, with explicit machine-readable reason."""

    ticker: str
    reason: str
    detail: str
    is_error: bool = False


@dataclass(frozen=True)
class PaperAccount:
    """Snapshot of the Alpaca Paper Trading account."""

    account_number: str
    status: str
    currency: str
    buying_power: Decimal
    cash: Decimal
    equity: Decimal
    portfolio_value: Decimal
    trading_blocked: bool
    account_blocked: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_number": self.account_number,
            "status": self.status,
            "currency": self.currency,
            "buying_power": f"{self.buying_power:.2f}",
            "cash": f"{self.cash:.2f}",
            "equity": f"{self.equity:.2f}",
            "portfolio_value": f"{self.portfolio_value:.2f}",
            "trading_blocked": self.trading_blocked,
            "account_blocked": self.account_blocked,
        }


@dataclass(frozen=True)
class PaperPosition:
    """Open position in the Alpaca Paper Trading account."""

    symbol: str
    qty: Decimal
    side: str
    avg_entry_price: Decimal
    current_price: Decimal
    market_value: Decimal
    unrealized_pl: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "qty": str(self.qty),
            "side": self.side,
            "avg_entry_price": f"{self.avg_entry_price:.2f}",
            "current_price": f"{self.current_price:.2f}",
            "market_value": f"{self.market_value:.2f}",
            "unrealized_pl": f"{self.unrealized_pl:.2f}",
        }


@dataclass(frozen=True)
class PaperOrder:
    """Open order in the Alpaca Paper Trading account."""

    order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    qty: str
    status: str
    time_in_force: str
    limit_price: str | None = None
    stop_price: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "type": self.order_type,
            "qty": self.qty,
            "status": self.status,
            "time_in_force": self.time_in_force,
            "limit_price": self.limit_price,
            "stop_price": self.stop_price,
        }


@dataclass(frozen=True)
class SubmittedOrder:
    """Confirmation returned by Alpaca Paper Trading POST /v2/orders."""

    order_id: str
    client_order_id: str
    symbol: str
    status: str
    qty: str
    limit_price: str | None = None
    leg_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "status": self.status,
            "qty": self.qty,
            "limit_price": self.limit_price,
            "leg_count": self.leg_count,
        }


@dataclass(frozen=True)
class ExecutionItemResult:
    """Per-ticker result recorded in the final execution report."""

    ticker: str
    outcome: ExecutionOutcome
    reason: str
    detail: str
    plan: BracketOrderPlan | None = None
    submitted_order: SubmittedOrder | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "outcome": self.outcome,
            "reason": self.reason,
            "detail": self.detail,
            "plan": self.plan.to_summary_dict() if self.plan is not None else None,
            "submitted_order": self.submitted_order.to_dict() if self.submitted_order is not None else None,
        }


@dataclass(frozen=True)
class ExecutionReport:
    """Full run output across all evaluated Forseti signals."""

    mode: Literal["dry_run", "execute"]
    broker_checked: bool
    results: tuple[ExecutionItemResult, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_failures(self) -> bool:
        return any(item.outcome == "failed" for item in self.results)

    def to_dict(self) -> dict[str, Any]:
        counts = {
            "total": len(self.results),
            "dry_run": sum(1 for item in self.results if item.outcome == "dry_run"),
            "submitted": sum(1 for item in self.results if item.outcome == "submitted"),
            "skipped": sum(1 for item in self.results if item.outcome == "skipped"),
            "rejected": sum(1 for item in self.results if item.outcome == "rejected"),
            "failed": sum(1 for item in self.results if item.outcome == "failed"),
        }
        return {
            "mode": self.mode,
            "broker_checked": self.broker_checked,
            "summary": counts,
            "notes": list(self.notes),
            "results": [item.to_dict() for item in self.results],
        }
