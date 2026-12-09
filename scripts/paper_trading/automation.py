"""Automated two-stage cloud screening -> enforced analysis -> Alpaca Paper Trading workflow."""
from __future__ import annotations

import re
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import lru_cache
from typing import Any, Callable, Literal, Protocol, Sequence
from zoneinfo import ZoneInfo

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.models import (
    AccountSnapshot,
    AutoRunReport,
    ExecutionItemResult,
    ScreeningSummary,
    TimeInForce,
    TradeSignal,
    format_decimal,
)
from scripts.paper_trading.planner import (
    SignalParseError,
    extract_screening_summary,
    parse_forseti_payload,
)
from scripts.paper_trading.runner import PaperBroker, execute_signals

ET_ZONE = ZoneInfo("America/New_York")

_URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
_PROJECT_NUMBER_RE = re.compile(r"(projects/)\d+")
_LONG_NUMBER_RE = re.compile(r"(?<!\.)\b\d{9,}\b")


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


def redact_public_text(text: str) -> str:
    """Scrub URLs, emails, JWT tokens, and project numbers before publishing to public CI summaries."""
    scrubbed = _URL_RE.sub("[url]", text)
    scrubbed = _EMAIL_RE.sub("[email]", scrubbed)
    scrubbed = _JWT_RE.sub("[token]", scrubbed)
    scrubbed = _PROJECT_NUMBER_RE.sub(r"\1[project-number]", scrubbed)
    return _LONG_NUMBER_RE.sub("[id]", scrubbed)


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
) -> AutoRunReport:
    """Execute the full two-stage screening -> agentic analysis -> Alpaca Paper loop."""
    timestamp = now_utc or datetime.now(timezone.utc)
    trading_date_et = timestamp.astimezone(ET_ZONE).date()
    mode: Literal["dry_run", "execute"] = "execute" if execute else "dry_run"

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
    notes: list[str] = []

    if not screening.trade_candidates:
        notes.append("No deterministic trade candidates from /screening; skipped /analyze and order submission.")
        account_after = _capture_account_snapshot(broker, notes)
        return AutoRunReport(
            ran_at=timestamp.isoformat(),
            mode=mode,
            require_clean_critic=require_clean_critic,
            trading_date_et=trading_date_et.isoformat(),
            screening=screening,
            account_after=account_after,
            notes=tuple(notes),
        )

    analyzed = _analyze_candidates(forseti, screening.trade_candidates, pipeline=pipeline)
    execution_report = execute_signals(
        analyzed,
        broker=broker,
        execute=execute,
        time_in_force=time_in_force,
        allow_duplicate=allow_duplicate,
        require_clean_critic=require_clean_critic,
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

    if report.screening is not None:
        lines.extend(_render_screening_markdown(report.screening))
    if report.analyzed_signals:
        lines.extend(_render_analysis_markdown(report.analyzed_signals))
    if report.execution_report is not None:
        lines.extend(_render_execution_markdown(report.execution_report.results))
    if report.account_after is not None:
        lines.extend(_render_account_markdown(report.account_after))
    if report.notes:
        lines.extend(["", "### Notes", *[f"- {note}" for note in report.notes]])

    return redact_public_text("\n".join(lines) + "\n")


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
