"""Execution orchestrator and output formatters for paper trading runs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Protocol, Sequence, runtime_checkable

import httpx

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.attribution import AttributionSummary
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.lifecycle import (
    DEFAULT_STALE_GTC_SESSIONS,
    CancelOrderBroker,
    reconcile_stale_gtc_orders,
    validate_stale_gtc_sessions,
)
from scripts.paper_trading.models import (
    AccountMode,
    BracketOrderPlan,
    ExecutionItemResult,
    ExecutionOutcome,
    ExecutionReport,
    LifecycleAction,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    PortfolioRiskSnapshot,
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
from scripts.paper_trading.planner import build_order_plan, split_order_plan
from scripts.paper_trading.portfolio_risk import (
    PortfolioAllocationTracker,
    SlotCandidate,
    build_portfolio_risk_snapshot,
    compute_candidate_ranking_score,
    compute_plan_heat_usd,
    evaluate_portfolio_slot,
    load_hwm_state,
    rank_trade_candidates,
    save_hwm_state,
    to_backtest_strategy_config_dict,
)

logger = logging.getLogger(__name__)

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
    risk_snapshot: PortfolioRiskSnapshot | None = None
    lifecycle_actions: tuple[LifecycleAction, ...] = ()


@dataclass(frozen=True)
class _BacktestSnapshotContext:
    forseti: ForsetiBacktestClient | None
    account_mode: AccountMode
    as_of_date: date | None
    pending_snapshot_dir: Path | None
    notes: list[str]
    strategy_config: Mapping[str, Any] | None = None


class _SectorResolver:
    """Lazy sector resolver: explicit mapping -> signal.sector_tag -> GET /universe -> 'unknown'."""

    def __init__(
        self,
        explicit_sectors: Mapping[str, str] | None,
        *,
        signal_sectors: Mapping[str, str] | None = None,
        forseti: Any = None,
        notes: list[str] | None = None,
    ) -> None:
        self._explicit: dict[str, str] = {
            str(k).strip().upper(): str(v).strip()
            for k, v in (explicit_sectors or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self._signal_sectors: dict[str, str] = {
            str(k).strip().upper(): str(v).strip()
            for k, v in (signal_sectors or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self._forseti = forseti
        self._notes = notes
        self._universe_cache: dict[str, str] | None = None

    def known_sectors(self) -> dict[str, str]:
        merged = dict(self._universe_cache or {})
        merged.update(self._signal_sectors)
        merged.update(self._explicit)
        return merged

    def prefetch_for_symbols(self, symbols: set[str]) -> None:
        unresolved = {
            sym.upper()
            for sym in symbols
            if sym.upper() not in self._explicit and sym.upper() not in self._signal_sectors
        }
        if not unresolved or self._universe_cache is not None:
            return
        self._load_universe_once()

    def resolve(self, symbol: str, *, signal_sector: str | None = None) -> str:
        upper = symbol.upper()
        if upper in self._explicit:
            return self._explicit[upper]
        if signal_sector and signal_sector.strip():
            return signal_sector.strip()
        if upper in self._signal_sectors:
            return self._signal_sectors[upper]
        if self._universe_cache is None:
            self._load_universe_once()
        return (self._universe_cache or {}).get(upper, "unknown")

    def _load_universe_once(self) -> None:
        self._universe_cache = resolve_universe_sectors(self._forseti, notes=self._notes)


def resolve_universe_sectors(forseti: Any, *, notes: list[str] | None = None) -> dict[str, str]:
    """Fetch ticker -> sector_tag mapping via ForsetiApiClient.list_universe(), degrading safely."""
    if forseti is None or not hasattr(forseti, "list_universe"):
        return {}
    try:
        payload = forseti.list_universe()
    except (ForsetiApiError, httpx.HTTPError, ValueError, TypeError) as exc:
        redacted_err = redact_public_text(str(exc))
        logger.warning("paper_trading_universe_sector_lookup_failed: %s", redacted_err)
        if notes is not None:
            notes.append(f"Universe sector lookup failed ({redacted_err}); falling back to 'unknown'.")
        return {}
    if not isinstance(payload, Mapping):
        return {}
    items = payload.get("items")
    if not isinstance(items, list):
        return {}
    sectors: dict[str, str] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        raw_ticker = item.get("ticker")
        raw_sector = item.get("sector_tag")
        if raw_ticker and raw_sector:
            sectors[str(raw_ticker).strip().upper()] = str(raw_sector).strip()
    return sectors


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
    risk_config: PortfolioRiskConfig | None = None,
    sector_by_ticker: Mapping[str, str] | None = None,
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
    stale_gtc_sessions: int | None = DEFAULT_STALE_GTC_SESSIONS,
    now_utc: datetime | None = None,
    fx_usd_per_eur: Decimal | None = None,
) -> ExecutionReport:
    """Plan and optionally submit Alpaca Paper bracket orders for parsed Forseti signals."""
    if account_mode not in ("paper", "live"):
        raise ValueError(f"Unsupported account_mode: {account_mode!r}")
    if stale_gtc_sessions is not None:
        validate_stale_gtc_sessions(stale_gtc_sessions)
    if execute and broker is None:
        raise ValueError(
            "Alpaca Paper credentials (ALPACA_PAPER_API_KEY and ALPACA_PAPER_API_SECRET) "
            "are required when --execute is enabled."
        )

    resolved_config = risk_config if risk_config is not None else PortfolioRiskConfig.uncapped()
    effective_fx = _resolve_signals_fx_usd_per_eur(signals, explicit=fx_usd_per_eur)
    notes: list[str] = []
    signal_sectors = {
        sig.ticker.upper(): sig.sector_tag.strip()
        for sig in signals
        if sig.sector_tag and sig.sector_tag.strip()
    }
    sector_resolver = _SectorResolver(
        sector_by_ticker,
        signal_sectors=signal_sectors,
        forseti=forseti,
        notes=notes,
    )
    broker_context = _load_broker_context(
        broker,
        execute=execute,
        risk_config=resolved_config,
        sector_resolver=sector_resolver,
        notes=notes,
        stale_gtc_sessions=stale_gtc_sessions,
        now_utc=now_utc,
        fx_usd_per_eur=effective_fx,
    )
    snapshot_context = _BacktestSnapshotContext(
        forseti=forseti,
        account_mode=account_mode,
        as_of_date=as_of_date,
        pending_snapshot_dir=pending_snapshot_dir,
        notes=notes,
        strategy_config=to_backtest_strategy_config_dict(resolved_config, fx_usd_per_eur=effective_fx),
    )
    suffix = _resolve_duplicate_suffix(allow_duplicate, duplicate_suffix)
    tracker = PortfolioAllocationTracker.from_snapshot(
        broker_context.risk_snapshot,
        config=resolved_config,
        fx_usd_per_eur=effective_fx,
    )

    if resolved_config.slot_ranking == "input_order":
        results = _execute_input_order(
            signals,
            broker=broker,
            broker_context=broker_context,
            tracker=tracker,
            risk_config=resolved_config,
            sector_resolver=sector_resolver,
            execute=execute,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            suffix=suffix,
            require_clean_critic=require_clean_critic,
            snapshot_context=snapshot_context,
            split_tp2=split_tp2,
            tp1_partial_exit_pct=tp1_partial_exit_pct,
        )
    else:
        results = _execute_ranked_slots(
            signals,
            broker=broker,
            broker_context=broker_context,
            tracker=tracker,
            risk_config=resolved_config,
            sector_resolver=sector_resolver,
            execute=execute,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            suffix=suffix,
            require_clean_critic=require_clean_critic,
            snapshot_context=snapshot_context,
            split_tp2=split_tp2,
            tp1_partial_exit_pct=tp1_partial_exit_pct,
        )

    risk_after = tracker.to_snapshot() if resolved_config.has_active_governance else None
    return ExecutionReport(
        mode="execute" if execute else "dry_run",
        broker_checked=broker_context.checked,
        results=tuple(results),
        notes=tuple(notes),
        portfolio_risk_before=broker_context.risk_snapshot,
        portfolio_risk_after=risk_after,
        lifecycle_actions=broker_context.lifecycle_actions,
    )


def render_execution_report(report: ExecutionReport) -> str:
    """Render a redacted human-readable summary of planned or submitted paper orders."""
    lines = [
        f"Mode: {report.mode} | Broker duplicate check: {'yes' if report.broker_checked else 'skipped'}",
    ]
    if report.portfolio_risk_before is not None:
        lines.extend(render_portfolio_risk_lines(report.portfolio_risk_before, title="Portfolio Risk (Before)"))
    if report.portfolio_risk_after is not None:
        lines.extend(render_portfolio_risk_lines(report.portfolio_risk_after, title="Portfolio Risk (After)"))
    if report.lifecycle_actions:
        lines.extend(_render_execution_lifecycle_lines(report.lifecycle_actions))
    lines.extend(f"Note: {note}" for note in report.notes)

    if not report.results:
        lines.append("No Forseti signals to evaluate.")
        return redact_public_text("\n".join(lines) + "\n")

    for item in report.results:
        lines.extend(_render_item_lines(item))
    lines.extend(_render_backtest_snapshots_lines(report.results))
    lines.extend(_render_execution_footer(report))
    return redact_public_text("\n".join(lines) + "\n")


def _render_execution_lifecycle_lines(actions: Sequence[LifecycleAction]) -> list[str]:
    lines = [
        "### Lifecycle Actions",
        "| Symbol | Action | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for action in actions:
        status_label = "**ERROR**" if action.is_error else "ok"
        lines.append(
            f"| `{action.symbol}` | `{action.action}` | {status_label} | {redact_public_text(action.detail)} |"
        )
    return lines


def _render_execution_footer(report: ExecutionReport) -> list[str]:
    if report.mode == "dry_run" and any(item.outcome == "dry_run" for item in report.results):
        return ["Dry-run only: pass --execute to submit these bracket orders to Alpaca Paper Trading."]
    if report.mode == "execute" and any(item.outcome == "submitted" for item in report.results):
        return ["Submitted orders appear automatically in TradingView when connected to your Alpaca Paper account."]
    return []


def render_portfolio_risk_lines(
    snapshot: PortfolioRiskSnapshot,
    *,
    title: str = "Portfolio Risk",
    config: PortfolioRiskConfig | None = None,
) -> list[str]:
    """Render a redacted text summary of a PortfolioRiskSnapshot (no account_number or URLs)."""
    heat_cap_label = (
        f" / cap {format_decimal(config.max_portfolio_heat_pct * Decimal('100'))}%"
        if config is not None and config.max_portfolio_heat_pct is not None
        else ""
    )
    pos_cap_label = (
        f" / max {config.max_open_positions}"
        if config is not None and config.max_open_positions is not None
        else ""
    )
    throttle_label = (
        f"ACTIVE ({snapshot.drawdown_throttle_mode})"
        if snapshot.drawdown_throttle_active
        else "inactive"
    )
    heat_pct_text = format_decimal(snapshot.total_heat_pct * Decimal("100"))
    lines = [
        f"{title}:",
        (
            f"  Equity: ${snapshot.equity_usd:.2f} | Peak: ${snapshot.peak_equity_usd:.2f} | "
            f"Drawdown: ${snapshot.drawdown_usd:.2f} ({format_decimal(snapshot.drawdown_pct * Decimal('100'))}%) | "
            f"Throttle: {throttle_label}"
        ),
        (
            f"  Heat: ${snapshot.total_heat_usd:.2f} ({heat_pct_text}%{heat_cap_label}) | "
            f"Slots: {snapshot.active_slots_count}{pos_cap_label} "
            f"(positions={snapshot.open_positions_count}, open_entry_orders={snapshot.open_entry_orders_count})"
        ),
    ]
    if snapshot.exceeds_phase1_cap:
        lines.append(
            f"  Advisory: exceeds Phase-1 €{snapshot.phase1_drawdown_cap_eur:.2f} cap "
            f"(drawdown=${snapshot.drawdown_usd:.2f}, total_heat=${snapshot.total_heat_usd:.2f})."
        )
    if snapshot.unbracketed_positions:
        lines.append(f"  Unbracketed positions (fallback stop): {', '.join(snapshot.unbracketed_positions)}")
    if snapshot.unbracketed_orders:
        lines.append(f"  Unbracketed entry orders (fallback stop): {', '.join(snapshot.unbracketed_orders)}")
    for sector, summary in sorted(snapshot.by_sector.items()):
        lines.append(
            f"  Sector [{sector}]: slots={summary.active_slots} "
            f"(pos={summary.open_positions}, ord={summary.open_entry_orders}) "
            f"heat=${summary.heat_usd:.2f} ({format_decimal(summary.heat_pct * Decimal('100'))}%)"
        )
    return lines


def render_account_status(
    account: PaperAccount,
    positions: Sequence[PaperPosition],
    orders: Sequence[PaperOrder],
    *,
    portfolio_risk: PortfolioRiskSnapshot | None = None,
    risk_config: PortfolioRiskConfig | None = None,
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
    if portfolio_risk is not None:
        lines.extend(render_portfolio_risk_lines(portfolio_risk, title="Portfolio Risk", config=risk_config))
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
        haircut_note = (
            f" haircut={trade.critic_haircut_multiplier:.4f}x"
            if trade.critic_haircut_multiplier is not None
            and trade.critic_haircut_multiplier < Decimal("1")
            else ""
        )
        lines.append(
            f"  {trade.ticker} [{trade.critic_cohort}]: qty={format_decimal(trade.qty_filled)} "
            f"entry=${trade.entry_fill_price:.2f} exit=${trade.exit_fill_price:.2f} "
            f"pnl=${trade.realized_pnl_usd:.2f} R={r_str}{haircut_note} reason={trade.exit_reason} "
            f"sessions={sess_str} cid={trade.client_order_id}"
        )
    if attribution.by_critic_haircut:
        lines.append("  Critic Haircut Cohorts:")
        for bucket, stats in attribution.by_critic_haircut.items():
            lines.append(
                f"    {bucket}: count={stats['count']} wins={stats['win_count']} "
                f"losses={stats['loss_count']} pnl=${stats['realized_pnl_usd']} "
                f"avg_r={stats['avg_realized_r_multiple'] or 'n/a'}"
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


def _resolve_signals_fx_usd_per_eur(
    signals: Sequence[TradeSignal],
    *,
    explicit: Decimal | None = None,
) -> Decimal | None:
    if explicit is not None and explicit.is_finite() and explicit > 0:
        return explicit
    for sig in signals:
        if sig.fx_usd_per_eur is not None and sig.fx_usd_per_eur.is_finite() and sig.fx_usd_per_eur > 0:
            return sig.fx_usd_per_eur
    return None


def _load_broker_context(
    broker: PaperBroker | None,
    *,
    execute: bool,
    risk_config: PortfolioRiskConfig,
    sector_resolver: _SectorResolver,
    notes: list[str],
    stale_gtc_sessions: int | None = DEFAULT_STALE_GTC_SESSIONS,
    now_utc: datetime | None = None,
    fx_usd_per_eur: Decimal | None = None,
) -> _BrokerContext:
    if broker is None:
        notes.append("Alpaca credentials not configured (or --skip-broker-check used); duplicate broker checks skipped.")
        if risk_config.has_active_governance:
            notes.append(
                "Broker equity unavailable; equity-denominated heat/drawdown checks skipped "
                "while slot ranking and count caps remain active."
            )
        return _BrokerContext(checked=False, open_positions=set(), open_orders=set(), remaining_buying_power=None)

    account = broker.get_account()
    if execute:
        _ensure_account_tradable(account)
    else:
        _warn_if_account_inactive(account, notes=notes)

    positions = broker.list_open_positions()
    orders = broker.list_open_orders()
    lifecycle_actions: tuple[LifecycleAction, ...] = ()
    if stale_gtc_sessions is not None and isinstance(broker, CancelOrderBroker):
        lifecycle_actions, orders = _reconcile_stale_gtc_in_context(
            broker=broker,
            cancel_broker=broker,
            orders=orders,
            execute=execute,
            now_utc=now_utc,
            stale_gtc_sessions=stale_gtc_sessions,
            notes=notes,
        )

    open_positions = {position.symbol.upper() for position in positions if position.qty != 0}
    open_orders = {order.symbol.upper() for order in orders}
    remaining_buying_power = account.buying_power if execute else None

    risk_snapshot = (
        _build_initial_risk_snapshot(
            account=account,
            positions=positions,
            orders=orders,
            open_symbols=open_positions | open_orders,
            execute=execute,
            risk_config=risk_config,
            sector_resolver=sector_resolver,
            notes=notes,
            fx_usd_per_eur=fx_usd_per_eur,
        )
        if risk_config.has_active_governance
        else None
    )

    return _BrokerContext(
        checked=True,
        open_positions=open_positions,
        open_orders=open_orders,
        remaining_buying_power=remaining_buying_power,
        risk_snapshot=risk_snapshot,
        lifecycle_actions=lifecycle_actions,
    )


def _reconcile_stale_gtc_in_context(
    *,
    broker: PaperBroker,
    cancel_broker: CancelOrderBroker,
    orders: list[PaperOrder],
    execute: bool,
    now_utc: datetime | None,
    stale_gtc_sessions: int,
    notes: list[str],
) -> tuple[tuple[LifecycleAction, ...], list[PaperOrder]]:
    lifecycle_actions, mutated = reconcile_stale_gtc_orders(
        open_orders=orders,
        broker=cancel_broker,
        execute=execute,
        now_utc=now_utc,
        stale_gtc_sessions=stale_gtc_sessions,
    )
    for action in lifecycle_actions:
        notes.append(f"Stale GTC [{action.symbol}] ({action.action}): {redact_public_text(action.detail)}")
    if not mutated:
        return lifecycle_actions, orders
    return lifecycle_actions, _refresh_orders_after_stale_cancel(
        broker=broker,
        orders=orders,
        lifecycle_actions=lifecycle_actions,
        notes=notes,
    )


def _refresh_orders_after_stale_cancel(
    *,
    broker: PaperBroker,
    orders: list[PaperOrder],
    lifecycle_actions: tuple[LifecycleAction, ...],
    notes: list[str],
) -> list[PaperOrder]:
    try:
        return broker.list_open_orders()
    except AlpacaApiError as exc:
        notes.append(
            f"Post-stale-GTC open orders refresh failed: {redact_public_text(str(exc))}; "
            "excluding canceled order IDs locally."
        )
        canceled_ids = {
            action.order_id
            for action in lifecycle_actions
            if action.action == "canceled_stale_gtc" and action.order_id
        }
        return [order for order in orders if order.order_id not in canceled_ids]


def _build_initial_risk_snapshot(
    *,
    account: PaperAccount,
    positions: Sequence[PaperPosition],
    orders: Sequence[PaperOrder],
    open_symbols: set[str],
    execute: bool,
    risk_config: PortfolioRiskConfig,
    sector_resolver: _SectorResolver,
    notes: list[str],
    fx_usd_per_eur: Decimal | None = None,
) -> PortfolioRiskSnapshot:
    stored_hwm = load_hwm_state(risk_config.hwm_state_path) if risk_config.hwm_state_path is not None else None
    sector_resolver.prefetch_for_symbols(open_symbols)
    risk_snapshot, risk_notes = build_portfolio_risk_snapshot(
        account=account,
        positions=positions,
        open_orders=orders,
        config=risk_config,
        sector_by_ticker=sector_resolver.known_sectors(),
        stored_hwm=stored_hwm,
        fx_usd_per_eur=fx_usd_per_eur,
    )
    notes.extend(risk_notes)
    if risk_snapshot.exceeds_phase1_cap:
        notes.append(
            f"Phase-1 €{risk_snapshot.phase1_drawdown_cap_eur:.2f} cap advisory: "
            f"drawdown=${risk_snapshot.drawdown_usd:.2f}, total_heat=${risk_snapshot.total_heat_usd:.2f}."
        )
    if execute and risk_config.hwm_state_path is not None and risk_snapshot.peak_equity_usd > 0:
        save_hwm_state(risk_config.hwm_state_path, risk_snapshot.peak_equity_usd)
    return risk_snapshot


def _warn_if_account_inactive(account: PaperAccount, *, notes: list[str]) -> None:
    if account.status.upper() != "ACTIVE":
        notes.append(f"Warning: Alpaca Paper account status is '{account.status}', expected 'ACTIVE'.")
    if account.account_blocked or account.trading_blocked:
        notes.append("Warning: Alpaca Paper account is currently blocked from trading.")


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


def _execute_input_order(
    signals: Sequence[TradeSignal],
    *,
    broker: PaperBroker | None,
    broker_context: _BrokerContext,
    tracker: PortfolioAllocationTracker,
    risk_config: PortfolioRiskConfig,
    sector_resolver: _SectorResolver,
    execute: bool,
    time_in_force: TimeInForce,
    allow_duplicate: bool,
    suffix: str | None,
    require_clean_critic: bool,
    snapshot_context: _BacktestSnapshotContext,
    split_tp2: bool,
    tp1_partial_exit_pct: Decimal,
) -> list[ExecutionItemResult]:
    seen_trade_symbols: set[str] = set()
    results: list[ExecutionItemResult] = []
    for index, signal in enumerate(signals, start=1):
        item_suffix = f"{suffix}-{index}" if suffix is not None else None
        planned_or_skip = _prepare_candidate(
            signal,
            index=index,
            broker_context=broker_context,
            seen_trade_symbols=seen_trade_symbols,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            id_suffix=item_suffix,
            require_clean_critic=require_clean_critic,
            risk_config=risk_config,
            sector_resolver=sector_resolver,
        )
        if isinstance(planned_or_skip, ExecutionItemResult):
            results.append(planned_or_skip)
            continue
        if not allow_duplicate:
            seen_trade_symbols.add(planned_or_skip.plan.symbol)
        results.extend(
            _execute_admitted_slot(
                planned_or_skip,
                broker=broker,
                broker_context=broker_context,
                tracker=tracker,
                risk_config=risk_config,
                execute=execute,
                snapshot_context=snapshot_context,
                split_tp2=split_tp2,
                tp1_partial_exit_pct=tp1_partial_exit_pct,
            )
        )
    return results


def _execute_ranked_slots(
    signals: Sequence[TradeSignal],
    *,
    broker: PaperBroker | None,
    broker_context: _BrokerContext,
    tracker: PortfolioAllocationTracker,
    risk_config: PortfolioRiskConfig,
    sector_resolver: _SectorResolver,
    execute: bool,
    time_in_force: TimeInForce,
    allow_duplicate: bool,
    suffix: str | None,
    require_clean_critic: bool,
    snapshot_context: _BacktestSnapshotContext,
    split_tp2: bool,
    tp1_partial_exit_pct: Decimal,
) -> list[ExecutionItemResult]:
    seen_trade_symbols: set[str] = set()
    pre_slot_results: list[ExecutionItemResult] = []
    eligible: list[SlotCandidate] = []

    for index, signal in enumerate(signals, start=1):
        item_suffix = f"{suffix}-{index}" if suffix is not None else None
        prepared = _prepare_candidate(
            signal,
            index=index,
            broker_context=broker_context,
            seen_trade_symbols=seen_trade_symbols,
            time_in_force=time_in_force,
            allow_duplicate=allow_duplicate,
            id_suffix=item_suffix,
            require_clean_critic=require_clean_critic,
            risk_config=risk_config,
            sector_resolver=sector_resolver,
        )
        if isinstance(prepared, ExecutionItemResult):
            pre_slot_results.append(prepared)
            continue
        if not allow_duplicate:
            seen_trade_symbols.add(prepared.plan.symbol)
        eligible.append(prepared)

    ranked = rank_trade_candidates(eligible, risk_config.slot_ranking)
    ranked_results: list[ExecutionItemResult] = []
    for candidate in ranked:
        ranked_results.extend(
            _execute_admitted_slot(
                candidate,
                broker=broker,
                broker_context=broker_context,
                tracker=tracker,
                risk_config=risk_config,
                execute=execute,
                snapshot_context=snapshot_context,
                split_tp2=split_tp2,
                tp1_partial_exit_pct=tp1_partial_exit_pct,
            )
        )
    return [*ranked_results, *pre_slot_results]


def _prepare_candidate(
    signal: TradeSignal,
    *,
    index: int,
    broker_context: _BrokerContext,
    seen_trade_symbols: set[str],
    time_in_force: TimeInForce,
    allow_duplicate: bool,
    id_suffix: str | None,
    require_clean_critic: bool,
    risk_config: PortfolioRiskConfig,
    sector_resolver: _SectorResolver,
) -> SlotCandidate | ExecutionItemResult:
    planned = build_order_plan(
        signal,
        time_in_force=time_in_force,
        id_suffix=id_suffix,
        apply_critic_haircut=risk_config.enable_312_haircut,
    )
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

    sector = (
        sector_resolver.resolve(planned.symbol, signal_sector=signal.sector_tag)
        if risk_config.has_active_governance
        else (signal.sector_tag or "unknown")
    )
    score = (
        compute_candidate_ranking_score(signal, planned, risk_config.slot_ranking)
        if risk_config.has_active_governance
        else None
    )
    return SlotCandidate(
        index=index,
        signal=signal,
        plan=planned,
        sector_tag=sector,
        ranking_score=score if score is not None else Decimal("0"),
    )


def _execute_admitted_slot(
    candidate: SlotCandidate,
    *,
    broker: PaperBroker | None,
    broker_context: _BrokerContext,
    tracker: PortfolioAllocationTracker,
    risk_config: PortfolioRiskConfig,
    execute: bool,
    snapshot_context: _BacktestSnapshotContext,
    split_tp2: bool,
    tp1_partial_exit_pct: Decimal,
) -> list[ExecutionItemResult]:
    has_governance = risk_config.has_active_governance
    ranking_score = candidate.ranking_score if has_governance else None
    effective_plan, drawdown_applied, candidate_heat, slot_skip = _gate_candidate_slot(
        candidate,
        tracker=tracker,
        risk_config=risk_config,
        ranking_score=ranking_score,
    )
    if slot_skip is not None:
        return [slot_skip]

    leg_plans = split_order_plan(
        effective_plan,
        split_tp2=split_tp2,
        tp1_partial_exit_pct=tp1_partial_exit_pct,
    )
    combined_notional = sum((plan.estimated_notional_usd for plan in leg_plans), Decimal("0"))
    if _exceeds_notional_buying_power(combined_notional, broker_context.remaining_buying_power):
        return [
            ExecutionItemResult(
                ticker=effective_plan.symbol,
                outcome="rejected",
                reason="insufficient_buying_power",
                detail=(
                    f"Estimated order notional ${combined_notional:.2f} exceeds remaining "
                    f"paper buying power ${broker_context.remaining_buying_power:.2f}."
                ),
                plan=effective_plan,
                drawdown_throttle_applied=drawdown_applied,
                ranking_score=ranking_score,
                incremental_heat_usd=candidate_heat,
            )
        ]

    if not execute:
        return _dry_run_leg_plans(
            leg_plans,
            candidate=candidate,
            tracker=tracker,
            has_governance=has_governance,
            drawdown_applied=drawdown_applied,
            ranking_score=ranking_score,
            candidate_heat=candidate_heat,
        )

    assert broker is not None
    return _submit_leg_plans(
        leg_plans,
        candidate=candidate,
        broker=broker,
        broker_context=broker_context,
        tracker=tracker,
        has_governance=has_governance,
        snapshot_context=snapshot_context,
        drawdown_applied=drawdown_applied,
        ranking_score=ranking_score,
    )


def _gate_candidate_slot(
    candidate: SlotCandidate,
    *,
    tracker: PortfolioAllocationTracker,
    risk_config: PortfolioRiskConfig,
    ranking_score: Decimal | None,
) -> tuple[BracketOrderPlan, bool, Decimal | None, ExecutionItemResult | None]:
    if not risk_config.has_active_governance:
        return candidate.plan, False, None, None
    slot_decision = evaluate_portfolio_slot(candidate, tracker=tracker, config=risk_config)
    if slot_decision.admitted:
        return (
            slot_decision.plan,
            slot_decision.drawdown_throttle_applied,
            slot_decision.candidate_heat_usd,
            None,
        )
    skip = ExecutionItemResult(
        ticker=slot_decision.plan.symbol,
        outcome="skipped",
        reason=slot_decision.skip_reason or "portfolio_cap_reached",
        detail=slot_decision.skip_detail or "Skipped by portfolio risk gate.",
        plan=slot_decision.plan,
        drawdown_throttle_applied=slot_decision.drawdown_throttle_applied,
        ranking_score=ranking_score,
        incremental_heat_usd=slot_decision.candidate_heat_usd,
    )
    return slot_decision.plan, slot_decision.drawdown_throttle_applied, slot_decision.candidate_heat_usd, skip


def _dry_run_leg_plans(
    leg_plans: Sequence[BracketOrderPlan],
    *,
    candidate: SlotCandidate,
    tracker: PortfolioAllocationTracker,
    has_governance: bool,
    drawdown_applied: bool,
    ranking_score: Decimal | None,
    candidate_heat: Decimal | None,
) -> list[ExecutionItemResult]:
    if has_governance:
        total_heat = (
            candidate_heat
            if candidate_heat is not None
            else sum((compute_plan_heat_usd(p) for p in leg_plans), Decimal("0"))
        )
        tracker.record_accepted(sector_tag=candidate.sector_tag, candidate_heat_usd=total_heat)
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
            drawdown_throttle_applied=drawdown_applied,
            ranking_score=ranking_score,
            incremental_heat_usd=compute_plan_heat_usd(plan) if has_governance else None,
        )
        for plan in leg_plans
    ]


def _submit_leg_plans(
    leg_plans: Sequence[BracketOrderPlan],
    *,
    candidate: SlotCandidate,
    broker: PaperBroker,
    broker_context: _BrokerContext,
    tracker: PortfolioAllocationTracker,
    has_governance: bool,
    snapshot_context: _BacktestSnapshotContext,
    drawdown_applied: bool,
    ranking_score: Decimal | None,
) -> list[ExecutionItemResult]:
    results = [
        _submit_plan(
            plan,
            broker=broker,
            broker_context=broker_context,
            snapshot_context=snapshot_context,
            drawdown_throttle_applied=drawdown_applied,
            ranking_score=ranking_score,
            incremental_heat_usd=compute_plan_heat_usd(plan) if has_governance else None,
        )
        for plan in leg_plans
    ]
    if has_governance:
        submitted_legs = [item for item in results if item.outcome == "submitted" and item.plan is not None]
        if submitted_legs:
            submitted_heat = sum(
                (compute_plan_heat_usd(item.plan) for item in submitted_legs if item.plan is not None),
                Decimal("0"),
            )
            tracker.record_accepted(sector_tag=candidate.sector_tag, candidate_heat_usd=submitted_heat)
    return results


def _check_critic_gate(
    signal: TradeSignal,
    plan: BracketOrderPlan,
    *,
    require_clean_critic: bool,
) -> ExecutionItemResult | None:
    if signal.critic_effect is None:
        return None
    if signal.critic_effect.hard_safety_block:
        return ExecutionItemResult(
            ticker=plan.symbol,
            outcome="skipped",
            reason="critic_hard_block",
            detail=(
                f"Blocked auto-execution due to hard Critic safety block ({signal.critic_effect.describe()}); "
                "this cannot be overridden."
            ),
            plan=plan,
        )
    if not require_clean_critic or not signal.critic_effect.blocks_auto_execute:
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
    snapshot_context: _BacktestSnapshotContext | None = None,
    drawdown_throttle_applied: bool = False,
    ranking_score: Decimal | None = None,
    incremental_heat_usd: Decimal | None = None,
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
            drawdown_throttle_applied=drawdown_throttle_applied,
            ranking_score=ranking_score,
            incremental_heat_usd=incremental_heat_usd,
        )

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
        drawdown_throttle_applied=drawdown_throttle_applied,
        ranking_score=ranking_score,
        incremental_heat_usd=incremental_heat_usd,
    )


def build_trade_snapshot_request(
    *,
    plan: BracketOrderPlan,
    submitted: SubmittedOrder,
    account_mode: AccountMode,
    as_of_date: date | None,
    strategy_config: Mapping[str, Any] | None = None,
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
        "critic_verdict": plan.critic_verdict,
        "critic_penalty": (
            f"{plan.critic_penalty:.4f}"
            if plan.critic_penalty is not None and plan.critic_penalty.is_finite()
            else None
        ),
        "critic_haircut_multiplier": (
            f"{plan.critic_haircut_multiplier:.4f}"
            if plan.critic_haircut_multiplier.is_finite()
            else "1.0000"
        ),
        "order_plan": plan.to_summary_dict(),
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }
    if strategy_config is not None:
        raw_payload["strategy_config"] = dict(strategy_config)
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
        strategy_config=snapshot_context.strategy_config,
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
    haircut_note = (
        f" | critic_haircut={plan.critic_haircut_multiplier:.4f}x"
        if plan.critic_haircut_multiplier < Decimal("1")
        else ""
    )
    lines.append(
        f"  Bracket: entry_range=[${plan.entry_range[0]:.2f}, ${plan.entry_range[1]:.2f}] "
        f"| notional=${plan.estimated_notional_usd:.2f}{haircut_note} | client_order_id={plan.client_order_id}"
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
