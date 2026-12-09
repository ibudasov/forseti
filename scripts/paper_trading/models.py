"""Immutable domain models for Forseti-to-Alpaca paper trading orders."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal

TimeInForce = Literal["gtc", "day"]
Decision = Literal["trade", "watchlist", "no_trade"]
ExecutionOutcome = Literal["dry_run", "submitted", "skipped", "rejected", "failed"]


def format_decimal(value: Decimal, *, max_decimals: int = 4) -> str:
    """Format a Decimal with bounded precision and no trailing fractional zeros."""
    quantized = value.quantize(Decimal(10) ** -max_decimals, rounding=ROUND_HALF_UP)
    text = f"{quantized:f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


@dataclass(frozen=True)
class CriticSummary:
    """Critic/Guardrail summary extracted from POST /analyze responses."""

    status: str | None = None
    verdict: str | None = None
    applied_confidence_penalty: Decimal = Decimal("0")
    decision_changed: bool = False
    proposed_decision: str | None = None
    reason_codes: tuple[str, ...] = ()

    @property
    def blocks_auto_execute(self) -> bool:
        """Return True when Critic penalized, revised, or proposed downgrading a trade."""
        if self.applied_confidence_penalty > 0:
            return True
        if self.decision_changed:
            return True
        normalized_verdict = (self.verdict or "").strip().lower()
        if normalized_verdict in {"revise", "reject", "downgrade"}:
            return True
        if self.proposed_decision is not None and self.proposed_decision != "trade":
            return True
        return False

    def describe(self) -> str:
        parts: list[str] = []
        if self.verdict:
            parts.append(f"verdict={self.verdict}")
        if self.applied_confidence_penalty > 0:
            parts.append(f"penalty=-{format_decimal(self.applied_confidence_penalty)}")
        if self.proposed_decision and self.proposed_decision != "trade":
            parts.append(f"proposed={self.proposed_decision}")
        if self.status and self.status != "completed":
            parts.append(f"status={self.status}")
        return ", ".join(parts) if parts else "clean"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verdict": self.verdict,
            "applied_confidence_penalty": f"{self.applied_confidence_penalty:.4f}",
            "decision_changed": self.decision_changed,
            "proposed_decision": self.proposed_decision,
            "reason_codes": list(self.reason_codes),
            "blocks_auto_execute": self.blocks_auto_execute,
        }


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
    sector_tag: str | None = None
    checklist_score: int | None = None
    debug_reason: str | None = None
    critic_effect: CriticSummary | None = None
    fundamental_signal: str | None = None
    technical_signal: str | None = None
    synthesizer_fallback: bool | None = None
    estimated_cost_usd: Decimal | None = None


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


@dataclass(frozen=True)
class WatchlistRunnerUp:
    """High-scoring watchlist ticker downgraded during screening (e.g. R:R below minimum)."""

    ticker: str
    sector_tag: str | None = None
    checklist_score: int | None = None
    debug_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "sector_tag": self.sector_tag,
            "checklist_score": self.checklist_score,
            "debug_reason": self.debug_reason,
        }


@dataclass(frozen=True)
class ScreeningSummary:
    """Summary of Stage 1 deterministic GET /screening results."""

    generated_at: str | None
    engine_version: str | None
    total: int
    trade_count: int
    watchlist_count: int
    no_trade_count: int
    error_count: int
    trade_candidates: tuple[str, ...] = ()
    watchlist_runners_up: tuple[WatchlistRunnerUp, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "engine_version": self.engine_version,
            "total": self.total,
            "trade": self.trade_count,
            "watchlist": self.watchlist_count,
            "no_trade": self.no_trade_count,
            "errors": self.error_count,
            "trade_candidates": list(self.trade_candidates),
            "watchlist_runners_up": [item.to_dict() for item in self.watchlist_runners_up],
        }


@dataclass(frozen=True)
class AccountSnapshot:
    """Redacted Alpaca Paper account snapshot (deliberately omits account_number)."""

    status: str
    currency: str
    equity: Decimal
    cash: Decimal
    buying_power: Decimal
    positions: tuple[PaperPosition, ...] = ()
    open_orders: tuple[PaperOrder, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "currency": self.currency,
            "equity": f"{self.equity:.2f}",
            "cash": f"{self.cash:.2f}",
            "buying_power": f"{self.buying_power:.2f}",
            "positions": [position.to_dict() for position in self.positions],
            "open_orders": [order.to_dict() for order in self.open_orders],
        }


@dataclass(frozen=True)
class AutoRunReport:
    """End-to-end report for the automated screening -> analyze -> paper-trade loop."""

    ran_at: str
    mode: Literal["dry_run", "execute"]
    require_clean_critic: bool
    trading_day_skipped: bool = False
    trading_date_et: str | None = None
    skip_reason: str | None = None
    screening: ScreeningSummary | None = None
    analyzed_signals: tuple[TradeSignal, ...] = ()
    execution_report: ExecutionReport | None = None
    account_after: AccountSnapshot | None = None
    notes: tuple[str, ...] = ()

    @property
    def has_failures(self) -> bool:
        if self.execution_report is not None and self.execution_report.has_failures:
            return True
        return any(signal.status == "error" for signal in self.analyzed_signals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran_at": self.ran_at,
            "mode": self.mode,
            "require_clean_critic": self.require_clean_critic,
            "trading_day_skipped": self.trading_day_skipped,
            "trading_date_et": self.trading_date_et,
            "skip_reason": self.skip_reason,
            "screening": self.screening.to_dict() if self.screening is not None else None,
            "analyzed": [_signal_to_dict(signal) for signal in self.analyzed_signals],
            "execution": self.execution_report.to_dict() if self.execution_report is not None else None,
            "account_after": self.account_after.to_dict() if self.account_after is not None else None,
            "notes": list(self.notes),
        }


def _signal_to_dict(signal: TradeSignal) -> dict[str, Any]:
    return {
        "ticker": signal.ticker,
        "status": signal.status,
        "decision": signal.decision,
        "entry_range": [str(signal.entry_range[0]), str(signal.entry_range[1])] if signal.entry_range else None,
        "stop_loss": str(signal.stop_loss) if signal.stop_loss is not None else None,
        "take_profit": [str(signal.take_profit[0]), str(signal.take_profit[1])] if signal.take_profit else None,
        "risk_reward": str(signal.risk_reward) if signal.risk_reward is not None else None,
        "position_size_eur": str(signal.position_size_eur) if signal.position_size_eur is not None else None,
        "confidence": str(signal.confidence) if signal.confidence is not None else None,
        "time_stop_at": signal.time_stop_at.isoformat() if signal.time_stop_at is not None else None,
        "trace_id": signal.trace_id,
        "warnings": list(signal.warnings),
        "error": signal.error,
        "fundamental_signal": signal.fundamental_signal,
        "technical_signal": signal.technical_signal,
        "synthesizer_fallback": signal.synthesizer_fallback,
        "critic_effect": signal.critic_effect.to_dict() if signal.critic_effect is not None else None,
        "estimated_cost_usd": f"{signal.estimated_cost_usd:.6f}" if signal.estimated_cost_usd is not None else None,
    }
