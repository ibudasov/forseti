"""Automated two-stage cloud screening -> enforced analysis -> Alpaca Paper Trading workflow."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence
from zoneinfo import ZoneInfo

import httpx

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.models import (
    AccountMode,
    AccountSnapshot,
    AutoRunReport,
    ExecutionItemResult,
    PortfolioRiskConfig,
    PortfolioRiskSnapshot,
    ScreeningSummary,
    TimeInForce,
    TradeSignal,
    format_backtest_metrics_brief,
    format_decimal,
    redact_public_text,
)
from scripts.paper_trading.planner import (
    SignalParseError,
    extract_screening_summary,
    parse_forseti_payload,
)
from scripts.paper_trading.portfolio_risk import build_portfolio_risk_snapshot, load_hwm_state, save_hwm_state
from scripts.paper_trading.runner import (
    ForsetiBacktestClient,
    PaperBroker,
    execute_signals,
    resolve_universe_sectors,
)

ET_ZONE = ZoneInfo("America/New_York")


class ForsetiReader(Protocol):
    """Minimal Forseti API contract for the automated screening-and-analysis loop."""

    def screen_universe(self, *, verbose: bool = False) -> dict[str, Any]: ...

    def analyze_ticker(
        self,
        ticker: str,
        *,
        pipeline: str | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]: ...


@lru_cache(maxsize=1)
def _load_xnys_calendar() -> Any:
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS")


def is_xnys_trading_day(target_date: date) -> bool:
    """Return True when target_date is a scheduled XNYS trading session."""
    import pandas as pd

    calendar = _load_xnys_calendar()
    return bool(calendar.is_session(pd.Timestamp(target_date)))


def run_screen_and_trade(
    *,
    forseti: ForsetiReader,
    broker: PaperBroker | None,
    execute: bool,
    time_in_force: TimeInForce = "gtc",
    pipeline: str | None = None,
    allow_duplicate: bool = False,
    require_clean_critic: bool = True,
    trading_days_only: bool = False,
    now_utc: datetime | None = None,
    trading_day_checker: Callable[[date], bool] = is_xnys_trading_day,
    account_mode: AccountMode = "paper",
    as_of_date: date | None = None,
    pending_snapshot_dir: Path | None = None,
    risk_config: PortfolioRiskConfig | None = None,
    sector_by_ticker: Mapping[str, str] | None = None,
) -> AutoRunReport:
    """Execute the full two-stage screening -> agentic analysis -> Alpaca Paper loop."""
    timestamp = now_utc or datetime.now(timezone.utc)
    trading_date_et = timestamp.astimezone(ET_ZONE).date()
    mode: Literal["dry_run", "execute"] = "execute" if execute else "dry_run"
    resolved_config = risk_config if risk_config is not None else PortfolioRiskConfig.from_env()

    if trading_days_only and not trading_day_checker(trading_date_et):
        return AutoRunReport(
            ran_at=timestamp.isoformat(),
            mode=mode,
            require_clean_critic=require_clean_critic,
            trading_day_skipped=True,
            trading_date_et=trading_date_et.isoformat(),
            skip_reason="market_closed_xnys",
            notes=(f"XNYS market closed on {trading_date_et.isoformat()}; skipped cloud screening and trading.",),
        )

    screening_payload = forseti.screen_universe(verbose=True)
    screening = extract_screening_summary(screening_payload)
    merged_sectors = _merge_screening_sectors(screening_payload, sector_by_ticker=sector_by_ticker)
    notes: list[str] = []

    if not screening.trade_candidates:
        notes.append("No deterministic trade candidates from /screening; skipped /analyze and order submission.")
        account_after = _capture_account_snapshot(broker, notes)
        risk_snapshot = _capture_zero_candidate_risk_snapshot(
            broker=broker,
            forseti=forseti,
            execute=execute,
            config=resolved_config,
            sector_by_ticker=merged_sectors,
            notes=notes,
        )
        return AutoRunReport(
            ran_at=timestamp.isoformat(),
            mode=mode,
            require_clean_critic=require_clean_critic,
            trading_date_et=trading_date_et.isoformat(),
            screening=screening,
            account_after=account_after,
            notes=tuple(notes),
            portfolio_risk_before=risk_snapshot,
            portfolio_risk_after=risk_snapshot,
        )

    analyzed = _analyze_candidates(forseti, screening.trade_candidates, pipeline=pipeline)
    backtest_client = forseti if isinstance(forseti, ForsetiBacktestClient) else None
    execution_report = execute_signals(
        analyzed,
        broker=broker,
        execute=execute,
        time_in_force=time_in_force,
        allow_duplicate=allow_duplicate,
        require_clean_critic=require_clean_critic,
        forseti=backtest_client,
        account_mode=account_mode,
        as_of_date=as_of_date,
        pending_snapshot_dir=pending_snapshot_dir,
        risk_config=resolved_config,
        sector_by_ticker=merged_sectors,
    )
    account_after = _capture_account_snapshot(broker, notes)
    return AutoRunReport(
        ran_at=timestamp.isoformat(),
        mode=mode,
        require_clean_critic=require_clean_critic,
        trading_date_et=trading_date_et.isoformat(),
        screening=screening,
        analyzed_signals=tuple(analyzed),
        execution_report=execution_report,
        account_after=account_after,
        notes=tuple(notes),
        portfolio_risk_before=execution_report.portfolio_risk_before,
        portfolio_risk_after=execution_report.portfolio_risk_after,
    )


def render_auto_markdown(report: AutoRunReport) -> str:
    """Render a redacted GitHub-Flavored Markdown report suitable for $GITHUB_STEP_SUMMARY."""
    gate_label = "strict (pause on Critic penalty)" if report.require_clean_critic else "permissive (allow Critic penalty)"
    lines = [
        "## Forseti Automated Paper Trading Summary",
        "",
        f"- **Run time (UTC):** `{report.ran_at}`",
        f"- **Trading session (ET):** `{report.trading_date_et or 'n/a'}`",
        f"- **Mode:** `{report.mode}` | **Critic gate:** `{gate_label}`",
    ]
    if report.trading_day_skipped:
        lines.extend(["", f"> Skipped (`{report.skip_reason}`): XNYS market closed on `{report.trading_date_et}`."])
        return redact_public_text("\n".join(lines) + "\n")

    lines.extend(_render_auto_sections(report))
    return redact_public_text("\n".join(lines) + "\n")


def _render_auto_sections(report: AutoRunReport) -> list[str]:
    lines: list[str] = []
    if report.screening is not None:
        lines.extend(_render_screening_markdown(report.screening))
    if report.analyzed_signals:
        lines.extend(_render_analysis_markdown(report.analyzed_signals))

    risk_before = report.portfolio_risk_before
    risk_after = report.portfolio_risk_after
    if report.execution_report is not None:
        risk_before = risk_before or report.execution_report.portfolio_risk_before
        risk_after = risk_after or report.execution_report.portfolio_risk_after
    if risk_before is not None or risk_after is not None:
        lines.extend(_render_portfolio_risk_markdown(risk_before=risk_before, risk_after=risk_after))

    if report.execution_report is not None:
        lines.extend(_render_execution_markdown(report.execution_report.results))
        lines.extend(_render_backtest_snapshots_markdown(report.execution_report.results))
    if report.account_after is not None:
        lines.extend(_render_account_markdown(report.account_after))
    all_notes = _collect_auto_notes(report)
    if all_notes:
        lines.extend(["", "### Notes", *[f"- {note}" for note in all_notes]])
    return lines


def _collect_auto_notes(report: AutoRunReport) -> list[str]:
    exec_notes = report.execution_report.notes if report.execution_report is not None else ()
    return [*exec_notes, *report.notes]


def _merge_screening_sectors(
    screening_payload: Mapping[str, Any],
    *,
    sector_by_ticker: Mapping[str, str] | None,
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for sig in parse_forseti_payload(screening_payload):
        if sig.sector_tag:
            merged[sig.ticker] = sig.sector_tag
    if sector_by_ticker:
        for ticker, sector in sector_by_ticker.items():
            if ticker.strip() and sector.strip():
                merged[ticker.strip().upper()] = sector.strip()
    return merged


def _capture_zero_candidate_risk_snapshot(
    *,
    broker: PaperBroker | None,
    forseti: ForsetiReader,
    execute: bool,
    config: PortfolioRiskConfig,
    sector_by_ticker: Mapping[str, str],
    notes: list[str],
) -> PortfolioRiskSnapshot | None:
    if broker is None or not config.has_active_governance:
        return None
    try:
        account = broker.get_account()
        positions = broker.list_open_positions()
        orders = broker.list_open_orders()
    except (AlpacaApiError, httpx.HTTPError):
        return None

    sectors = _resolve_zero_candidate_sectors(forseti, positions=positions, orders=orders, initial=sector_by_ticker)
    stored_hwm = load_hwm_state(config.hwm_state_path) if config.hwm_state_path is not None else None
    snapshot, risk_notes = build_portfolio_risk_snapshot(
        account=account,
        positions=positions,
        open_orders=orders,
        config=config,
        sector_by_ticker=sectors,
        stored_hwm=stored_hwm,
    )
    notes.extend(risk_notes)
    if execute and config.hwm_state_path is not None and snapshot.peak_equity_usd > 0:
        save_hwm_state(config.hwm_state_path, snapshot.peak_equity_usd)
    return snapshot


def _resolve_zero_candidate_sectors(
    forseti: ForsetiReader,
    *,
    positions: Sequence[Any],
    orders: Sequence[Any],
    initial: Mapping[str, str],
) -> dict[str, str]:
    sectors = dict(initial)
    active_symbols = {p.symbol.upper() for p in positions if p.qty != 0}
    for order in orders:
        active_symbols.add(order.symbol.upper())
    if any(sym not in sectors for sym in active_symbols):
        for sym, sec in resolve_universe_sectors(forseti).items():
            sectors.setdefault(sym, sec)
    return sectors


def _render_portfolio_risk_markdown(
    *,
    risk_before: PortfolioRiskSnapshot | None,
    risk_after: PortfolioRiskSnapshot | None,
) -> list[str]:
    primary = risk_after or risk_before
    if primary is None:
        return []
    throttle_text = f"ACTIVE (`{primary.drawdown_throttle_mode}`)" if primary.drawdown_throttle_active else "inactive"
    lines = [
        "",
        "### Portfolio Risk",
        (
            f"- **Equity:** `${primary.equity_usd:.2f}` | **Peak:** `${primary.peak_equity_usd:.2f}` | "
            f"**Drawdown:** `${primary.drawdown_usd:.2f}` (`{format_decimal(primary.drawdown_pct * Decimal('100'))}%`) | "
            f"**Throttle:** {throttle_text}"
        ),
        (
            f"- **Total Heat:** `${primary.total_heat_usd:.2f}` "
            f"(`{format_decimal(primary.total_heat_pct * Decimal('100'))}%`) | "
            f"**Active Slots:** `{primary.active_slots_count}` "
            f"(positions=`{primary.open_positions_count}`, open_entry_orders=`{primary.open_entry_orders_count}`)"
        ),
    ]
    if risk_before is not None and risk_after is not None and risk_before != risk_after:
        lines.append(
            f"- **Pre-Batch Heat / Slots:** `${risk_before.total_heat_usd:.2f}` "
            f"(`{format_decimal(risk_before.total_heat_pct * Decimal('100'))}%`) / `{risk_before.active_slots_count}`"
        )
    if primary.exceeds_phase1_cap:
        lines.append(
            f"- **Phase-1 €{primary.phase1_drawdown_cap_eur:.2f} Cap Advisory:** "
            f"exceeds_phase1_cap=`true` (drawdown=`${primary.drawdown_usd:.2f}`, total_heat=`${primary.total_heat_usd:.2f}`)"
        )
    if primary.unbracketed_positions:
        lines.append(
            "- **Unbracketed Positions (fallback stop applied):** "
            + ", ".join(f"`{sym}`" for sym in primary.unbracketed_positions)
        )
    if primary.unbracketed_orders:
        lines.append(
            "- **Unbracketed Entry Orders (fallback stop applied):** "
            + ", ".join(f"`{sym}`" for sym in primary.unbracketed_orders)
        )
    if primary.by_sector:
        lines.extend(_render_sector_risk_table(primary))
    return lines


def _render_sector_risk_table(snapshot: PortfolioRiskSnapshot) -> list[str]:
    lines = [
        "",
        "| Sector | Open Positions | Open Entry Orders | Active Slots | Heat (USD) | Heat (%) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for sector, summary in sorted(snapshot.by_sector.items()):
        lines.append(
            f"| `{sector}` | `{summary.open_positions}` | `{summary.open_entry_orders}` | "
            f"`{summary.active_slots}` | `${summary.heat_usd:.2f}` | "
            f"`{format_decimal(summary.heat_pct * Decimal('100'))}%` |"
        )
    return lines


def _analyze_candidates(
    forseti: ForsetiReader,
    tickers: Sequence[str],
    *,
    pipeline: str | None,
) -> list[TradeSignal]:
    analyzed: list[TradeSignal] = []
    for ticker in tickers:
        try:
            payload = forseti.analyze_ticker(ticker, pipeline=pipeline, include_trace=True)
            parsed = parse_forseti_payload(payload)
            analyzed.extend(parsed)
        except (ForsetiApiError, SignalParseError) as exc:
            analyzed.append(
                TradeSignal(
                    ticker=ticker,
                    decision=None,
                    status="error",
                    error=redact_public_text(str(exc)),
                )
            )
    return analyzed


def _capture_account_snapshot(broker: PaperBroker | None, notes: list[str]) -> AccountSnapshot | None:
    if broker is None:
        return None
    try:
        account = broker.get_account()
        positions = broker.list_open_positions()
        orders = broker.list_open_orders()
    except AlpacaApiError as exc:
        notes.append(f"Post-run Alpaca Paper status check failed: {redact_public_text(str(exc))}")
        return None
    return AccountSnapshot(
        status=account.status,
        currency=account.currency,
        equity=account.equity,
        cash=account.cash,
        buying_power=account.buying_power,
        positions=tuple(positions),
        open_orders=tuple(orders),
    )


def _render_screening_markdown(screening: ScreeningSummary) -> list[str]:
    candidates = ", ".join(f"`{t}`" for t in screening.trade_candidates) if screening.trade_candidates else "(none)"
    lines = [
        "",
        "### 1. Cloud Universe Screening (`GET /screening?verbose=true`)",
        (
            f"- **Totals:** `{screening.total}` active — **`{screening.trade_count}` `trade`**, "
            f"`{screening.watchlist_count}` `watchlist`, `{screening.no_trade_count}` `no_trade`, "
            f"`{screening.error_count}` errors (`engine_version: {screening.engine_version or 'unknown'}`)"
        ),
        f"- **`trade` candidates:** {candidates}",
    ]
    if screening.watchlist_runners_up:
        formatted = ", ".join(
            f"`{item.ticker}` ({item.checklist_score}/11: {item.debug_reason or 'watchlist'})"
            for item in screening.watchlist_runners_up
        )
        lines.append(f"- **Notable `watchlist` runners-up (≥ 8/11):** {formatted}")
    return lines


def _render_analysis_markdown(signals: Sequence[TradeSignal]) -> list[str]:
    lines = [
        "",
        "### 2. Full Enforced Agentic Analysis (`POST /analyze?include_trace=true`)",
        "",
        "| Ticker | Decision | Entry | Stop | TP1 / TP2 | R:R | Size (EUR) | Conf | Specialists (F/T) | Critic | Trace |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for signal in signals:
        lines.append(_format_analysis_row(signal))
    return lines


def _fmt_opt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, Decimal):
        return format_decimal(value)
    return str(value)


def _fmt_pair(pair: tuple[Any, Any] | None) -> str:
    return f"[{_fmt_opt(pair[0])}, {_fmt_opt(pair[1])}]" if pair is not None else "null"


def _format_analysis_row(signal: TradeSignal) -> str:
    if signal.status == "error":
        return f"| `{signal.ticker}` | `error` | — | — | — | — | — | — | — | `{signal.error or 'error'}` | — |"
    specialists = f"{signal.fundamental_signal or 'n/a'} / {signal.technical_signal or 'n/a'}"
    critic = signal.critic_effect.describe() if signal.critic_effect is not None else "none"
    trace_short = f"`{signal.trace_id[:8]}`" if signal.trace_id else "—"
    return (
        f"| `{signal.ticker}` | `{signal.decision}` | `{_fmt_pair(signal.entry_range)}` | "
        f"`{_fmt_opt(signal.stop_loss)}` | `{_fmt_pair(signal.take_profit)}` | "
        f"`{_fmt_opt(signal.risk_reward)}` | `{_fmt_opt(signal.position_size_eur)}` | "
        f"`{_fmt_opt(signal.confidence)}` | `{specialists}` | `{critic}` | {trace_short} |"
    )


def _render_execution_markdown(results: Sequence[ExecutionItemResult]) -> list[str]:
    lines = [
        "",
        "### 3. Alpaca Paper Execution",
        "",
        "| Ticker | Outcome | Reason | Bracket / Detail |",
        "| --- | --- | --- | --- |",
    ]
    for item in results:
        detail = item.detail
        if item.drawdown_throttle_applied:
            detail = f"{detail} (drawdown-scaled)"
        if item.plan is not None and item.outcome == "skipped":
            detail = (
                f"{detail} Planned: BUY {item.plan.qty} @ ${item.plan.limit_price:.2f} "
                f"(SL=${item.plan.stop_loss_price:.2f}, TP1=${item.plan.take_profit_price:.2f})."
            )
        lines.append(f"| `{item.ticker}` | `{item.outcome}` | `{item.reason}` | {detail} |")
    return lines


def _render_account_markdown(account: AccountSnapshot) -> list[str]:
    lines = [
        "",
        "### 4. Alpaca Paper Account Status",
        (
            f"- **Status:** `{account.status}` | **Equity:** `{account.currency} {account.equity:.2f}` | "
            f"**Cash:** `{account.currency} {account.cash:.2f}` | "
            f"**Buying Power:** `{account.currency} {account.buying_power:.2f}`"
        ),
        f"- **Open Positions ({len(account.positions)}):**"
        + ("" if account.positions else " `(none)`"),
    ]
    for position in account.positions:
        lines.append(
            f"  - `{position.symbol}`: {position.qty} sh ({position.side}) "
            f"avg=${position.avg_entry_price:.2f} curr=${position.current_price:.2f} "
            f"P/L=${position.unrealized_pl:.2f}"
        )
    lines.append(
        f"- **Open Orders ({len(account.open_orders)}):**"
        + ("" if account.open_orders else " `(none)`")
    )
    for order in account.open_orders:
        price = f"limit=${order.limit_price}" if order.limit_price else f"stop=${order.stop_price}"
        lines.append(
            f"  - `{order.symbol}`: {order.side.upper()} {order.qty} {order.order_type} "
            f"{price} tif={order.time_in_force} status={order.status}"
        )
    return lines


def _render_backtest_snapshots_markdown(results: Sequence[ExecutionItemResult]) -> list[str]:
    snapshot_items = [
        item for item in results if item.backtest_snapshot is not None or item.backtest_warning is not None
    ]
    if not snapshot_items:
        return []
    lines = [
        "",
        "### Backtest Snapshots",
        "",
        "| Ticker | Mode | Client Order ID | Symbol Summary | Portfolio Summary | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    seen_caveats: list[str] = []
    for item in snapshot_items:
        lines.append(_format_snapshot_markdown_row(item, seen_caveats))
    for caveat in seen_caveats:
        lines.append(f"- **Survivorship caveat:** {caveat}")
    return lines


def _format_snapshot_markdown_row(item: ExecutionItemResult, seen_caveats: list[str]) -> str:
    snap = item.backtest_snapshot
    if snap is not None:
        if snap.survivorship_caveat and snap.survivorship_caveat not in seen_caveats:
            seen_caveats.append(snap.survivorship_caveat)
        symbol_text = format_backtest_metrics_brief(snap.symbol_summary)
        portfolio_text = format_backtest_metrics_brief(snap.portfolio_summary)
        status_text = item.backtest_warning or "persisted"
        return (
            f"| `{snap.ticker}` | `{snap.account_mode}` | `{snap.client_order_id}` | "
            f"{symbol_text} | {portfolio_text} | `{status_text}` |"
        )
    client_id = item.plan.client_order_id if item.plan is not None else "n/a"
    warning_text = item.backtest_warning or "pending"
    pending_note = f"pending (`{item.pending_snapshot_path}`)" if item.pending_snapshot_path else "pending"
    return f"| `{item.ticker}` | `paper` | `{client_id}` | — | — | `{warning_text}` ({pending_note}) |"
