"""Immutable domain models for Forseti-to-Alpaca paper trading orders."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re
from typing import Any, Literal

AccountMode = Literal["paper", "live"]
TimeInForce = Literal["gtc", "day"]
Decision = Literal["trade", "watchlist", "no_trade"]
ExecutionOutcome = Literal["dry_run", "submitted", "skipped", "rejected", "failed"]
CriticCohort = Literal["clean", "penalized", "unknown"]

_URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>\\]+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
_ALPACA_KEY_RE = re.compile(r"\b(?:PK|AK)[A-Z0-9]{16,}\b")
_PROJECT_NUMBER_RE = re.compile(r"(projects/)\d+")
_LONG_NUMBER_RE = re.compile(r"(?<!\.)\b\d{9,}\b")

_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "account_number",
        "api_key",
        "api_secret",
        "apca_api_key_id",
        "apca_api_secret_key",
        "authorization",
        "bearer_token",
        "id_token",
        "password",
        "database_url",
    }
)
_ALLOWLISTED_ID_KEYS = frozenset(
    {
        "client_order_id",
        "trace_id",
        "run_id",
        "order_id",
        "symbol_backtest_run_id",
        "portfolio_backtest_run_id",
        "broker_order_id",
        "strategy_config_hash",
        "agent_run_id",
    }
)


def redact_public_text(text: str) -> str:
    """Scrub URLs, emails, bearer/JWT tokens, Alpaca keys, project numbers, and long IDs."""
    scrubbed = _URL_RE.sub("[url]", text)
    scrubbed = _EMAIL_RE.sub("[email]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub("[token]", scrubbed)
    scrubbed = _JWT_RE.sub("[token]", scrubbed)
    scrubbed = _ALPACA_KEY_RE.sub("[secret]", scrubbed)
    scrubbed = _PROJECT_NUMBER_RE.sub(r"\1[project-number]", scrubbed)
    return _LONG_NUMBER_RE.sub("[id]", scrubbed)


def _scrub_payload_string(text: str, *, allow_long_number: bool) -> str:
    scrubbed = _URL_RE.sub("[url]", text)
    scrubbed = _EMAIL_RE.sub("[email]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub("[token]", scrubbed)
    scrubbed = _JWT_RE.sub("[token]", scrubbed)
    scrubbed = _ALPACA_KEY_RE.sub("[secret]", scrubbed)
    scrubbed = _PROJECT_NUMBER_RE.sub(r"\1[project-number]", scrubbed)
    if allow_long_number:
        return scrubbed
    return _LONG_NUMBER_RE.sub("[id]", scrubbed)


def sanitize_snapshot_payload(value: Any) -> Any:
    """Recursively strip forbidden keys and scrub URLs/secrets while keeping structural IDs."""
    if isinstance(value, str):
        return _scrub_payload_string(value, allow_long_number=False)
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            normalized_key = str(raw_key).strip().lower().replace("-", "_")
            if normalized_key in _FORBIDDEN_PAYLOAD_KEYS:
                continue
            if isinstance(item, str):
                sanitized[str(raw_key)] = _scrub_payload_string(
                    item,
                    allow_long_number=normalized_key in _ALLOWLISTED_ID_KEYS,
                )
            else:
                sanitized[str(raw_key)] = sanitize_snapshot_payload(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_snapshot_payload(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_snapshot_payload(item) for item in value]
    return value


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


def derive_critic_cohort(critic_effect: CriticSummary | None) -> CriticCohort:
    """Derive a coarse Critic cohort label from a CriticSummary."""
    if critic_effect is None:
        return "unknown"
    if critic_effect.blocks_auto_execute:
        return "penalized"
    return "clean"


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
    shares: int | None = None
    position_size_usd: Decimal | None = None
    fx_usd_per_eur: Decimal | None = None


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
    critic_cohort: CriticCohort = "unknown"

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
            "critic_cohort": self.critic_cohort,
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
    """Order in the Alpaca Paper Trading account (open or closed, optionally with OCO legs)."""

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
    created_at: datetime | None = None
    filled_at: datetime | None = None
    canceled_at: datetime | None = None
    expired_at: datetime | None = None
    filled_qty: Decimal | None = None
    filled_avg_price: Decimal | None = None
    legs: tuple[PaperOrder, ...] = ()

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
            "created_at": self.created_at.isoformat() if self.created_at is not None else None,
            "filled_at": self.filled_at.isoformat() if self.filled_at is not None else None,
            "canceled_at": self.canceled_at.isoformat() if self.canceled_at is not None else None,
            "expired_at": self.expired_at.isoformat() if self.expired_at is not None else None,
            "filled_qty": str(self.filled_qty) if self.filled_qty is not None else None,
            "filled_avg_price": str(self.filled_avg_price) if self.filled_avg_price is not None else None,
            "legs": [leg.to_dict() for leg in self.legs],
        }


@dataclass(frozen=True)
class AccountFillActivity:
    """Executed trade fill activity from Alpaca GET /v2/account/activities/FILL."""

    activity_id: str
    symbol: str
    side: str
    qty: Decimal
    price: Decimal
    transaction_time: datetime | None
    order_id: str
    order_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_id": self.activity_id,
            "symbol": self.symbol,
            "side": self.side,
            "qty": str(self.qty),
            "price": f"{self.price:.4f}",
            "transaction_time": self.transaction_time.isoformat() if self.transaction_time is not None else None,
            "order_id": self.order_id,
            "order_status": self.order_status,
        }


@dataclass(frozen=True)
class MacroSnapshot:
    """Latest macro observation returned by Forseti GET /macro/latest."""

    obs_date: date | None
    vix: Decimal | None
    eur_usd: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_date": self.obs_date.isoformat() if self.obs_date is not None else None,
            "vix": format_decimal(self.vix) if self.vix is not None else None,
            "eur_usd": format_decimal(self.eur_usd) if self.eur_usd is not None else None,
        }


@dataclass(frozen=True)
class LifecycleAction:
    """Single lifecycle reconciliation decision, broker action, or error."""

    symbol: str
    action: str
    detail: str
    order_id: str | None = None
    client_order_id: str | None = None
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "action": self.action,
            "detail": self.detail,
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "is_error": self.is_error,
        }


@dataclass(frozen=True)
class LifecycleReport:
    """Result of broker lifecycle reconciliation across open orders and positions."""

    mode: Literal["dry_run", "execute"]
    trading_date_et: str
    actions: tuple[LifecycleAction, ...] = ()
    notes: tuple[str, ...] = ()
    refreshed_positions: tuple[PaperPosition, ...] = ()
    refreshed_orders: tuple[PaperOrder, ...] = ()
    closed_orders_truncated: bool = False

    @property
    def has_failures(self) -> bool:
        return any(action.is_error for action in self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "trading_date_et": self.trading_date_et,
            "has_failures": self.has_failures,
            "closed_orders_truncated": self.closed_orders_truncated,
            "actions": [action.to_dict() for action in self.actions],
            "notes": list(self.notes),
            "refreshed_positions": [position.to_dict() for position in self.refreshed_positions],
            "refreshed_orders": [order.to_dict() for order in self.refreshed_orders],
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


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _parse_optional_decimal_text(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _format_win_rate(value: Any) -> str:
    parsed = _parse_optional_decimal_text(value)
    if parsed is None:
        return "n/a"
    pct = parsed * Decimal("100") if parsed <= Decimal("1") else parsed
    return f"{pct.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def _format_eur(
    value: Any,
    *,
    default_value: Decimal | None = None,
    trim_whole: bool = False,
) -> str:
    parsed = _parse_optional_decimal_text(value)
    if parsed is None:
        parsed = default_value
    if parsed is None:
        return "n/a"
    if trim_whole and parsed == parsed.to_integral_value():
        return f"€{int(parsed):,}"
    return f"€{parsed.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


def format_backtest_metrics_brief(summary: Mapping[str, Any]) -> str:
    """Render a compact single-line summary of key backtest metrics without '|' characters."""
    if not summary:
        return "n/a"
    total_trades = summary.get("total_trades", 0)
    win_rate = _format_win_rate(summary.get("win_rate"))
    net_ret = _parse_optional_decimal_text(summary.get("net_return_after_costs_pct"))
    net_str = f"{net_ret.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%" if net_ret is not None else "n/a"
    max_dd = _format_eur(summary.get("max_drawdown_eur"))
    cap = _format_eur(summary.get("phase1_drawdown_cap_eur"), default_value=Decimal("1000"), trim_whole=True)
    exceeded = bool(summary.get("exceeded_drawdown_cap", False))
    cap_status = "EXCEEDED" if exceeded else "ok"
    return (
        f"{total_trades} trades, win_rate={win_rate}, "
        f"net_return={net_str}, max_dd={max_dd} vs {cap} cap ({cap_status})"
    )


@dataclass(frozen=True)
class TradeBacktestSnapshotSummary:
    """Persisted symbol + portfolio backtest snapshot attached to a submitted order."""

    client_order_id: str
    account_mode: AccountMode
    ticker: str
    symbol_backtest_run_id: str | None = None
    portfolio_backtest_run_id: str | None = None
    as_of_date: str | None = None
    engine_version: str | None = None
    strategy_config_hash: str | None = None
    survivorship_caveat: str | None = None
    symbol_summary: dict[str, Any] = field(default_factory=dict)
    portfolio_summary: dict[str, Any] = field(default_factory=dict)
    snapshot_id: int | None = None

    @classmethod
    def from_api_response(
        cls,
        payload: Mapping[str, Any],
        *,
        fallback_client_order_id: str,
        fallback_account_mode: AccountMode,
        fallback_ticker: str,
    ) -> TradeBacktestSnapshotSummary:
        raw_mode = payload.get("account_mode")
        resolved_mode: AccountMode = "live" if raw_mode == "live" else (
            "paper" if raw_mode == "paper" else fallback_account_mode
        )
        raw_symbol = payload.get("symbol_summary")
        raw_portfolio = payload.get("portfolio_summary")
        raw_id = payload.get("id")
        return cls(
            snapshot_id=raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None,
            client_order_id=_optional_text(payload.get("client_order_id")) or fallback_client_order_id,
            account_mode=resolved_mode,
            ticker=(_optional_text(payload.get("ticker")) or fallback_ticker).upper(),
            symbol_backtest_run_id=_optional_text(payload.get("symbol_backtest_run_id")),
            portfolio_backtest_run_id=_optional_text(payload.get("portfolio_backtest_run_id")),
            as_of_date=_optional_text(payload.get("as_of_date")),
            engine_version=_optional_text(payload.get("engine_version")),
            strategy_config_hash=_optional_text(payload.get("strategy_config_hash")),
            survivorship_caveat=_optional_text(payload.get("survivorship_caveat")),
            symbol_summary=dict(raw_symbol) if isinstance(raw_symbol, Mapping) else {},
            portfolio_summary=dict(raw_portfolio) if isinstance(raw_portfolio, Mapping) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.snapshot_id,
            "client_order_id": self.client_order_id,
            "account_mode": self.account_mode,
            "ticker": self.ticker,
            "symbol_backtest_run_id": self.symbol_backtest_run_id,
            "portfolio_backtest_run_id": self.portfolio_backtest_run_id,
            "as_of_date": self.as_of_date,
            "engine_version": self.engine_version,
            "strategy_config_hash": self.strategy_config_hash,
            "survivorship_caveat": self.survivorship_caveat,
            "symbol_summary": dict(self.symbol_summary),
            "portfolio_summary": dict(self.portfolio_summary),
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
    backtest_snapshot: TradeBacktestSnapshotSummary | None = None
    backtest_warning: str | None = None
    pending_snapshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "outcome": self.outcome,
            "reason": self.reason,
            "detail": self.detail,
            "plan": self.plan.to_summary_dict() if self.plan is not None else None,
            "submitted_order": self.submitted_order.to_dict() if self.submitted_order is not None else None,
            "backtest_snapshot": self.backtest_snapshot.to_dict() if self.backtest_snapshot is not None else None,
            "backtest_warning": self.backtest_warning,
            "pending_snapshot_path": self.pending_snapshot_path,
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
        "shares": signal.shares,
        "position_size_usd": str(signal.position_size_usd) if signal.position_size_usd is not None else None,
        "fx_usd_per_eur": str(signal.fx_usd_per_eur) if signal.fx_usd_per_eur is not None else None,
    }
