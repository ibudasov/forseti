"""Automated two-stage cloud screening -> enforced analysis -> Alpaca Paper Trading workflow."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable
from zoneinfo import ZoneInfo

import httpx

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.attribution import AttributionSummary, build_realized_attribution
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.lifecycle import (
    DEFAULT_STALE_GTC_SESSIONS,
    reconcile_lifecycle,
    validate_stale_gtc_sessions,
)
from scripts.paper_trading.models import (
    AccountFillActivity,
    AccountMode,
    AccountSnapshot,
    AutoRunReport,
    ExecutionItemResult,
    LifecycleReport,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    PortfolioRiskSnapshot,
    ScreeningSummary,
    SkippedSignal,
    SlotRankingMode,
    SubmittedOrder,
    TimeInForce,
    TradeSignal,
    _validate_optional_positive_int,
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
from scripts.paper_trading.sizing import (
    build_sizing_kwargs as _build_sizing_kwargs,
    extract_fx_from_payload as _extract_fx_from_screening,
    fetch_account_equity as _fetch_account_equity,
    resolve_fx_rate as _resolve_fx_rate,
)

ET_ZONE = ZoneInfo("America/New_York")


class _Unset:
    pass


_UNSET = _Unset()


@dataclass(frozen=True)
class _PreAnalyzeContext:
    open_positions: set[str]
    open_orders: set[str]
    snapshot: PortfolioRiskSnapshot | None


class ForsetiReader(Protocol):
    """Minimal Forseti API contract for the automated screening-and-analysis loop."""

    def screen_universe(
        self,
        *,
        verbose: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]: ...

    def analyze_ticker(
        self,
        ticker: str,
        *,
        pipeline: str | None = None,
        include_trace: bool = False,
        account_size_eur: float | None = None,
        risk_percentage: float | None = None,
        max_position_size_eur: float | None = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class _RuntimeLifecycleBroker(Protocol):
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


@runtime_checkable
class _AttributionBroker(Protocol):
    def list_closed_orders(
        self,
        *,
        after: datetime | None = None,
        limit: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[PaperOrder], bool]: ...

    def list_fill_activities(
        self,
        *,
        after: datetime | None = None,
        page_size: int = 100,
        max_pages: int = 10,
    ) -> tuple[list[AccountFillActivity], bool]: ...


@dataclass(frozen=True)
class DetailedAutoRunReport(AutoRunReport):
    """AutoRunReport extended with lifecycle reconciliation and realized P&L attribution."""

    lifecycle_report: LifecycleReport | None = None
    attribution: AttributionSummary | None = None

    @property
    def has_failures(self) -> bool:
        if self.lifecycle_report is not None and self.lifecycle_report.has_failures:
            return True
        return super().has_failures

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["lifecycle"] = self.lifecycle_report.to_dict() if self.lifecycle_report is not None else None
        payload["attribution"] = self.attribution.to_dict() if self.attribution is not None else None
        return payload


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
    split_tp2: bool = False,
    tp1_partial_exit_pct: Decimal = Decimal("0.5"),
    trailing_stop_policy: Literal["none", "breakeven_after_tp1"] = "none",
    stale_gtc_sessions: int = DEFAULT_STALE_GTC_SESSIONS,
    max_position_pct: float = 0.25,
    risk_percentage: float | None = None,
    fx_usd_per_eur: float | None = None,
    manage_lifecycle: bool = True,
    max_analyze_candidates: int | None | _Unset = _UNSET,
) -> DetailedAutoRunReport:
    """Execute the full two-stage screening -> agentic analysis -> Alpaca Paper loop."""
    validate_stale_gtc_sessions(stale_gtc_sessions)
    _validate_max_analyze_override(max_analyze_candidates)
    timestamp = now_utc or datetime.now(timezone.utc)
    trading_date_et = timestamp.astimezone(ET_ZONE).date()
    mode: Literal["dry_run", "execute"] = "execute" if execute else "dry_run"
    resolved_config = risk_config if risk_config is not None else PortfolioRiskConfig.from_env()
    effective_max_analyze = _resolve_effective_max_analyze(max_analyze_candidates, resolved_config)

    if trading_days_only and not trading_day_checker(trading_date_et):
        return DetailedAutoRunReport(
            ran_at=timestamp.isoformat(),
            mode=mode,
            require_clean_critic=require_clean_critic,
            trading_day_skipped=True,
            trading_date_et=trading_date_et.isoformat(),
            skip_reason="market_closed_xnys",
            notes=(f"XNYS market closed on {trading_date_et.isoformat()}; skipped cloud screening and trading.",),
            max_analyze_candidates=effective_max_analyze,
            stage2_analyzed_count=0,
            stage2_skipped_pre_analyze_count=0,
            pre_analyze_skips=(),
        )

    notes: list[str] = []
    snapshots = _fetch_snapshots_safely(forseti, account_mode=account_mode, notes=notes)
    lifecycle_report = _run_lifecycle_if_supported(
        broker=broker,
        snapshots=snapshots,
        execute=execute,
        now_utc=timestamp,
        stale_gtc_sessions=stale_gtc_sessions,
        trailing_stop_policy=trailing_stop_policy,
        manage_lifecycle=manage_lifecycle,
        notes=notes,
    )

    screening_payload, sizing_kwargs = _resolve_sizing_and_screen(
        forseti=forseti,
        broker=broker,
        max_position_pct=max_position_pct,
        risk_percentage=risk_percentage,
        fx_usd_per_eur=fx_usd_per_eur,
        notes=notes,
    )
    screening = extract_screening_summary(screening_payload)
    merged_sectors = _merge_screening_sectors(screening_payload, sector_by_ticker=sector_by_ticker)
    effective_fx = _resolve_effective_fx(screening_payload, fx_usd_per_eur=fx_usd_per_eur)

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
            fx_usd_per_eur=effective_fx,
        )
        attribution = _build_attribution_safely(
            broker=broker,
            account_after=account_after,
            snapshots=snapshots,
            trading_date_et=trading_date_et,
            stale_gtc_sessions=stale_gtc_sessions,
            notes=notes,
        )
        return DetailedAutoRunReport(
            ran_at=timestamp.isoformat(),
            mode=mode,
            require_clean_critic=require_clean_critic,
            trading_date_et=trading_date_et.isoformat(),
            screening=screening,
            account_after=account_after,
            notes=tuple(notes),
            portfolio_risk_before=risk_snapshot,
            portfolio_risk_after=risk_snapshot,
            max_analyze_candidates=effective_max_analyze,
            stage2_analyzed_count=0,
            stage2_skipped_pre_analyze_count=0,
            pre_analyze_skips=(),
            lifecycle_report=lifecycle_report,
            attribution=attribution,
        )

    selected_tickers, pre_analyze_skips = _prepare_stage2_candidates(
        screening_payload=screening_payload,
        forseti=forseti,
        broker=broker,
        config=resolved_config,
        allow_duplicate=allow_duplicate,
        merged_sectors=merged_sectors,
        effective_fx=effective_fx,
        max_analyze_candidates=effective_max_analyze,
        notes=notes,
    )
    analyzed = _analyze_selected_candidates(
        forseti=forseti,
        selected_tickers=selected_tickers,
        screening_payload=screening_payload,
        pipeline=pipeline,
        sizing_kwargs=sizing_kwargs,
        include_ranking_score=resolved_config.uses_312_ranking,
    )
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
        split_tp2=split_tp2,
        tp1_partial_exit_pct=tp1_partial_exit_pct,
        stale_gtc_sessions=None,
        fx_usd_per_eur=effective_fx,
    )
    account_after = _capture_account_snapshot(broker, notes)
    attribution = _build_attribution_safely(
        broker=broker,
        account_after=account_after,
        snapshots=snapshots,
        trading_date_et=trading_date_et,
        stale_gtc_sessions=stale_gtc_sessions,
        notes=notes,
    )
    return DetailedAutoRunReport(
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
        max_analyze_candidates=effective_max_analyze,
        stage2_analyzed_count=len(selected_tickers),
        stage2_skipped_pre_analyze_count=len(pre_analyze_skips),
        pre_analyze_skips=tuple(pre_analyze_skips),
        lifecycle_report=lifecycle_report,
        attribution=attribution,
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
    lifecycle_report: LifecycleReport | None = getattr(report, "lifecycle_report", None)
    if lifecycle_report is not None:
        lines.extend(_render_lifecycle_markdown(lifecycle_report))
    if report.screening is not None:
        lines.extend(_render_screening_markdown(report.screening))
        lines.append(_render_stage2_budget_line(report))
    if report.pre_analyze_skips:
        lines.extend(_render_pre_analyze_skips_markdown(report.pre_analyze_skips))
    if report.analyzed_signals:
        lines.extend(_render_analysis_markdown(report.analyzed_signals))
    lines.extend(_render_report_portfolio_risk_section(report))
    if report.execution_report is not None:
        lines.extend(_render_execution_markdown(report.execution_report.results))
        lines.extend(_render_backtest_snapshots_markdown(report.execution_report.results))
    if report.account_after is not None:
        lines.extend(_render_account_markdown(report.account_after))
    attribution: AttributionSummary | None = getattr(report, "attribution", None)
    if attribution is not None:
        lines.extend(_render_attribution_markdown(attribution))
    all_notes = _collect_auto_notes(report)
    if all_notes:
        lines.extend(["", "### Notes", *[f"- {note}" for note in all_notes]])
    return lines


def _render_report_portfolio_risk_section(report: AutoRunReport) -> list[str]:
    risk_before = report.portfolio_risk_before
    risk_after = report.portfolio_risk_after
    if report.execution_report is not None:
        risk_before = risk_before or report.execution_report.portfolio_risk_before
        risk_after = risk_after or report.execution_report.portfolio_risk_after
    if risk_before is None and risk_after is None:
        return []
    return _render_portfolio_risk_markdown(risk_before=risk_before, risk_after=risk_after)


def _collect_auto_notes(report: AutoRunReport) -> list[str]:
    exec_notes = report.execution_report.notes if report.execution_report is not None else ()
    return [*exec_notes, *report.notes]


def _validate_max_analyze_override(value: int | None | _Unset) -> None:
    if isinstance(value, _Unset):
        return
    _validate_optional_positive_int(value, "max_analyze_candidates")


def _resolve_effective_max_analyze(
    override: int | None | _Unset,
    config: PortfolioRiskConfig,
) -> int | None:
    if isinstance(override, _Unset):
        return config.max_analyze_candidates
    return override


def _resolve_effective_fx(
    screening_payload: Mapping[str, Any],
    *,
    fx_usd_per_eur: float | None,
) -> Decimal | None:
    if fx_usd_per_eur is not None and fx_usd_per_eur > 0:
        return Decimal(str(fx_usd_per_eur))
    extracted_fx = _extract_fx_from_screening(screening_payload)
    if extracted_fx is not None and extracted_fx > 0:
        return extracted_fx
    return None


def _analyze_selected_candidates(
    *,
    forseti: ForsetiReader,
    selected_tickers: Sequence[str],
    screening_payload: Mapping[str, Any],
    pipeline: str | None,
    sizing_kwargs: dict[str, float],
    include_ranking_score: bool,
) -> list[TradeSignal]:
    if not selected_tickers:
        return []
    stage1_scores = _extract_stage1_ranking_scores(screening_payload) if include_ranking_score else {}
    return _analyze_candidates(
        forseti,
        selected_tickers,
        pipeline=pipeline,
        sizing_kwargs=sizing_kwargs,
        include_ranking_score=include_ranking_score,
        stage1_ranking_scores=stage1_scores,
    )


def _prepare_stage2_candidates(
    *,
    screening_payload: Mapping[str, Any],
    forseti: ForsetiReader,
    broker: PaperBroker | None,
    config: PortfolioRiskConfig,
    allow_duplicate: bool,
    merged_sectors: dict[str, str],
    effective_fx: Decimal | None,
    max_analyze_candidates: int | None,
    notes: list[str],
) -> tuple[list[str], list[SkippedSignal]]:
    stage1_signals = [
        sig
        for sig in parse_forseti_payload(
            screening_payload,
            include_ranking_score=config.uses_312_ranking,
        )
        if sig.status == "ok" and sig.decision == "trade"
    ]
    pre_context = _load_pre_analyze_context(
        forseti=forseti,
        broker=broker,
        config=config,
        stage1_signals=stage1_signals,
        merged_sectors=merged_sectors,
        effective_fx=effective_fx,
        notes=notes,
    )
    eligible, pre_skips = _filter_pre_analyze_signals(
        stage1_signals,
        pre_context=pre_context,
        config=config,
        allow_duplicate=allow_duplicate,
        merged_sectors=merged_sectors,
    )
    selected, cap_skips = _rank_and_cap_stage1_signals(
        eligible,
        slot_ranking=config.slot_ranking,
        max_analyze_candidates=max_analyze_candidates,
    )
    return [sig.ticker for sig in selected], [*pre_skips, *cap_skips]


def _load_pre_analyze_context(
    *,
    forseti: ForsetiReader,
    broker: PaperBroker | None,
    config: PortfolioRiskConfig,
    stage1_signals: Sequence[TradeSignal],
    merged_sectors: dict[str, str],
    effective_fx: Decimal | None,
    notes: list[str],
) -> _PreAnalyzeContext:
    if broker is None:
        return _PreAnalyzeContext(open_positions=set(), open_orders=set(), snapshot=None)
    try:
        account = broker.get_account()
        positions = broker.list_open_positions()
        orders = broker.list_open_orders()
    except (AlpacaApiError, httpx.HTTPError) as exc:
        notes.append(f"Pre-analyze broker state check skipped: {redact_public_text(str(exc))}")
        return _PreAnalyzeContext(open_positions=set(), open_orders=set(), snapshot=None)

    open_positions = {pos.symbol.upper() for pos in positions if pos.qty != 0}
    open_orders = {order.symbol.upper() for order in orders}
    _resolve_pre_analyze_sectors(
        forseti=forseti,
        open_symbols=open_positions | open_orders,
        stage1_signals=stage1_signals,
        config=config,
        merged_sectors=merged_sectors,
    )
    pre_snapshot: PortfolioRiskSnapshot | None = None
    if config.has_active_governance:
        stored_hwm = load_hwm_state(config.hwm_state_path) if config.hwm_state_path is not None else None
        pre_snapshot, _ = build_portfolio_risk_snapshot(
            account=account,
            positions=positions,
            open_orders=orders,
            config=config,
            sector_by_ticker=merged_sectors,
            stored_hwm=stored_hwm,
            fx_usd_per_eur=effective_fx,
        )
    return _PreAnalyzeContext(open_positions=open_positions, open_orders=open_orders, snapshot=pre_snapshot)


def _resolve_pre_analyze_sectors(
    *,
    forseti: ForsetiReader,
    open_symbols: set[str],
    stage1_signals: Sequence[TradeSignal],
    config: PortfolioRiskConfig,
    merged_sectors: dict[str, str],
) -> None:
    missing_broker = any(sym not in merged_sectors for sym in open_symbols)
    missing_stage1 = config.max_positions_per_sector is not None and any(
        sig.ticker.upper() not in merged_sectors and not (sig.sector_tag and sig.sector_tag.strip())
        for sig in stage1_signals
    )
    if not (missing_broker or missing_stage1):
        return
    for sym, sec in resolve_universe_sectors(forseti, notes=None).items():
        merged_sectors.setdefault(sym, sec)


def _filter_pre_analyze_signals(
    stage1_signals: Sequence[TradeSignal],
    *,
    pre_context: _PreAnalyzeContext,
    config: PortfolioRiskConfig,
    allow_duplicate: bool,
    merged_sectors: Mapping[str, str],
) -> tuple[list[TradeSignal], list[SkippedSignal]]:
    eligible: list[TradeSignal] = []
    skips: list[SkippedSignal] = []
    seen_stage1_symbols: set[str] = set()
    for sig in stage1_signals:
        skip = _evaluate_pre_analyze_signal(
            sig,
            pre_context=pre_context,
            config=config,
            allow_duplicate=allow_duplicate,
            seen_stage1_symbols=seen_stage1_symbols,
            merged_sectors=merged_sectors,
        )
        if skip is not None:
            skips.append(skip)
            continue
        seen_stage1_symbols.add(sig.ticker.upper())
        eligible.append(sig)
    return eligible, skips


def _evaluate_pre_analyze_signal(
    sig: TradeSignal,
    *,
    pre_context: _PreAnalyzeContext,
    config: PortfolioRiskConfig,
    allow_duplicate: bool,
    seen_stage1_symbols: set[str],
    merged_sectors: Mapping[str, str],
) -> SkippedSignal | None:
    pre_snapshot = pre_context.snapshot
    if (
        pre_snapshot is not None
        and pre_snapshot.drawdown_throttle_active
        and config.drawdown_throttle_mode == "halt"
    ):
        return SkippedSignal(
            ticker=sig.ticker,
            reason="drawdown_throttle_pre_analyze",
            detail="Drawdown throttle active in 'halt' mode; skipped Stage 2 analysis.",
        )

    dup_skip = _check_pre_analyze_duplicate(
        sig.ticker,
        pre_context=pre_context,
        allow_duplicate=allow_duplicate,
        seen_stage1_symbols=seen_stage1_symbols,
    )
    if dup_skip is not None:
        return dup_skip

    if (
        pre_snapshot is not None
        and config.max_open_positions is not None
        and pre_snapshot.active_slots_count >= config.max_open_positions
    ):
        return SkippedSignal(
            ticker=sig.ticker,
            reason="max_open_positions_pre_analyze",
            detail=(
                f"Active portfolio slots ({pre_snapshot.active_slots_count}) already at "
                f"max_open_positions={config.max_open_positions}."
            ),
        )

    return _check_pre_analyze_sector_cap(
        sig,
        pre_snapshot=pre_snapshot,
        config=config,
        merged_sectors=merged_sectors,
    )


def _check_pre_analyze_duplicate(
    ticker: str,
    *,
    pre_context: _PreAnalyzeContext,
    allow_duplicate: bool,
    seen_stage1_symbols: set[str],
) -> SkippedSignal | None:
    if allow_duplicate:
        return None
    symbol = ticker.upper()
    if symbol in pre_context.open_positions:
        return SkippedSignal(
            ticker=ticker,
            reason="duplicate_symbol_pre_analyze",
            detail=f"{symbol} already has an open position in Alpaca Paper (pass --allow-duplicate to override).",
        )
    if symbol in pre_context.open_orders:
        return SkippedSignal(
            ticker=ticker,
            reason="duplicate_symbol_pre_analyze",
            detail=f"{symbol} already has an open order in Alpaca Paper (pass --allow-duplicate to override).",
        )
    if symbol in seen_stage1_symbols:
        return SkippedSignal(
            ticker=ticker,
            reason="duplicate_symbol_pre_analyze",
            detail=f"{symbol} is duplicated in the Stage 1 screening batch (pass --allow-duplicate to override).",
        )
    return None


def _check_pre_analyze_sector_cap(
    sig: TradeSignal,
    *,
    pre_snapshot: PortfolioRiskSnapshot | None,
    config: PortfolioRiskConfig,
    merged_sectors: Mapping[str, str],
) -> SkippedSignal | None:
    if pre_snapshot is None or config.max_positions_per_sector is None:
        return None
    symbol = sig.ticker.upper()
    fallback_sector = sig.sector_tag.strip() if sig.sector_tag and sig.sector_tag.strip() else "unknown"
    sector = merged_sectors.get(symbol) or fallback_sector
    sector_slots = pre_snapshot.by_sector[sector].active_slots if sector in pre_snapshot.by_sector else 0
    if sector_slots >= config.max_positions_per_sector:
        return SkippedSignal(
            ticker=sig.ticker,
            reason="sector_cap_pre_analyze",
            detail=(
                f"Sector '{sector}' already has {sector_slots} active slot(s) "
                f"(max_positions_per_sector={config.max_positions_per_sector})."
            ),
        )
    return None


def _stage1_effective_rr(sig: TradeSignal) -> Decimal:
    if sig.risk_reward is not None and sig.risk_reward.is_finite():
        return sig.risk_reward
    if sig.take_profit is not None and sig.entry_range is not None and sig.stop_loss is not None:
        tp1 = sig.take_profit[0]
        entry_high = sig.entry_range[1]
        stop = sig.stop_loss
        if tp1.is_finite() and entry_high.is_finite() and stop.is_finite():
            risk = entry_high - stop
            if risk > 0:
                return (tp1 - entry_high) / risk
    return Decimal("0")


def _stage1_effective_conf(sig: TradeSignal) -> Decimal:
    if sig.confidence is not None and sig.confidence.is_finite():
        return sig.confidence
    return Decimal("0")


def _stage1_sort_key(sig: TradeSignal, mode: SlotRankingMode) -> tuple[Any, ...]:
    if mode == "ticker_asc":
        return (sig.ticker,)
    rr = _stage1_effective_rr(sig)
    conf = _stage1_effective_conf(sig)
    if mode == "confidence_desc":
        return (-conf, -rr, sig.ticker)
    if mode == "risk_reward_desc":
        return (-rr, -conf, sig.ticker)
    if mode == "cross_sectional_rs":
        score = sig.ranking_score if (sig.ranking_score is not None and sig.ranking_score.is_finite()) else Decimal("0")
        return (-score, -rr, -conf, sig.ticker)
    score = sig.ranking_score if (sig.ranking_score is not None and sig.ranking_score.is_finite()) else (rr * conf)
    return (-score, -rr, -conf, sig.ticker)


def _rank_and_cap_stage1_signals(
    eligible: Sequence[TradeSignal],
    *,
    slot_ranking: SlotRankingMode,
    max_analyze_candidates: int | None,
) -> tuple[list[TradeSignal], list[SkippedSignal]]:
    ranked = (
        list(eligible)
        if slot_ranking == "input_order"
        else sorted(eligible, key=lambda sig: _stage1_sort_key(sig, slot_ranking))
    )
    if max_analyze_candidates is None or len(ranked) <= max_analyze_candidates:
        return ranked, []
    selected = ranked[:max_analyze_candidates]
    truncated = ranked[max_analyze_candidates:]
    cap_skips = [
        SkippedSignal(
            ticker=sig.ticker,
            reason="analyze_cap_reached",
            detail=(
                f"Truncated after top-{max_analyze_candidates} Stage 1 trade candidates "
                f"ranked by {slot_ranking} (Stage 2 budget cap)."
            ),
        )
        for sig in truncated
    ]
    return selected, cap_skips


def _render_stage2_budget_line(report: AutoRunReport) -> str:
    cap_label = str(report.max_analyze_candidates) if report.max_analyze_candidates is not None else "none"
    return (
        f"- **Stage 2 Analysis Budget:** `stage2_analyzed_count={report.stage2_analyzed_count}`, "
        f"`stage2_skipped_pre_analyze_count={report.stage2_skipped_pre_analyze_count}` (cap: `{cap_label}`)"
    )


def _render_pre_analyze_skips_markdown(skips: Sequence[SkippedSignal]) -> list[str]:
    lines = [
        "",
        "### Pre-Stage-2 Skipped Candidates",
        "",
        "| Ticker | Reason | Detail |",
        "| --- | --- | --- |",
    ]
    for item in skips:
        lines.append(f"| `{item.ticker}` | `{item.reason}` | {item.detail} |")
    return lines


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
    fx_usd_per_eur: Decimal | None = None,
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
        fx_usd_per_eur=fx_usd_per_eur,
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


def _fetch_snapshots_safely(
    forseti: ForsetiReader,
    *,
    account_mode: AccountMode,
    notes: list[str],
) -> list[dict[str, Any]]:
    list_fn = getattr(forseti, "list_trade_snapshot_items", None)
    if not callable(list_fn):
        return []
    try:
        items = list_fn(account_mode=account_mode, limit=200)
        return [item for item in items if isinstance(item, dict)]
    except (ForsetiApiError, httpx.HTTPError) as exc:
        notes.append(f"Trade snapshot history fetch skipped: {redact_public_text(str(exc))}")
        return []


def _run_lifecycle_if_supported(
    *,
    broker: PaperBroker | None,
    snapshots: Sequence[dict[str, Any]],
    execute: bool,
    now_utc: datetime,
    stale_gtc_sessions: int,
    trailing_stop_policy: Literal["none", "breakeven_after_tp1"],
    manage_lifecycle: bool,
    notes: list[str],
) -> LifecycleReport | None:
    if not manage_lifecycle or broker is None or not isinstance(broker, _RuntimeLifecycleBroker):
        return None
    try:
        return reconcile_lifecycle(
            broker=broker,
            snapshots=snapshots,
            execute=execute,
            now_utc=now_utc,
            stale_gtc_sessions=stale_gtc_sessions,
            trailing_stop_policy=trailing_stop_policy,
        )
    except AlpacaApiError as exc:
        notes.append(f"Lifecycle reconciliation skipped: {redact_public_text(str(exc))}")
        return None


def _resolve_sizing_and_screen(
    *,
    forseti: ForsetiReader,
    broker: PaperBroker | None,
    max_position_pct: float,
    risk_percentage: float | None,
    fx_usd_per_eur: float | None,
    notes: list[str],
) -> tuple[dict[str, Any], dict[str, float]]:
    account_equity = _fetch_account_equity(broker, notes)
    resolved_fx = _resolve_fx_rate(
        forseti=forseti,
        account_equity=account_equity,
        fx_usd_per_eur=fx_usd_per_eur,
        notes=notes,
    )
    sizing_kwargs = _build_sizing_kwargs(
        account_equity=account_equity,
        fx_usd_per_eur=resolved_fx,
        max_position_pct=max_position_pct,
        risk_percentage=risk_percentage,
    )
    screening_payload = _call_screen_universe(forseti, sizing_kwargs)

    if account_equity is not None and resolved_fx is None:
        screening_fx = _extract_fx_from_screening(screening_payload)
        if screening_fx is not None:
            sizing_kwargs = _build_sizing_kwargs(
                account_equity=account_equity,
                fx_usd_per_eur=screening_fx,
                max_position_pct=max_position_pct,
                risk_percentage=risk_percentage,
            )
            screening_payload = _call_screen_universe(forseti, sizing_kwargs)
        else:
            notes.append("equity_sync_skipped: missing_fx_rate")

    return screening_payload, sizing_kwargs


def _call_screen_universe(forseti: ForsetiReader, sizing_kwargs: dict[str, float]) -> dict[str, Any]:
    if not sizing_kwargs:
        return forseti.screen_universe(verbose=True)
    return forseti.screen_universe(verbose=True, **sizing_kwargs)


def _extract_stage1_ranking_scores(screening_payload: Mapping[str, Any]) -> dict[str, Decimal]:
    scores: dict[str, Decimal] = {}
    for sig in parse_forseti_payload(screening_payload, include_ranking_score=True):
        if sig.ranking_score is not None:
            scores[sig.ticker] = sig.ranking_score
    return scores


def _analyze_candidates(
    forseti: ForsetiReader,
    tickers: Sequence[str],
    *,
    pipeline: str | None,
    sizing_kwargs: dict[str, float] | None = None,
    include_ranking_score: bool = False,
    stage1_ranking_scores: Mapping[str, Decimal] | None = None,
) -> list[TradeSignal]:
    analyzed: list[TradeSignal] = []
    extra_kwargs = sizing_kwargs or {}
    scores = stage1_ranking_scores or {}
    for ticker in tickers:
        try:
            if extra_kwargs:
                payload = forseti.analyze_ticker(
                    ticker,
                    pipeline=pipeline,
                    include_trace=True,
                    **extra_kwargs,
                )
            else:
                payload = forseti.analyze_ticker(ticker, pipeline=pipeline, include_trace=True)
            parsed = parse_forseti_payload(payload, include_ranking_score=include_ranking_score)
            for sig in parsed:
                if include_ranking_score and sig.ticker in scores and sig.ranking_score is None:
                    analyzed.append(replace(sig, ranking_score=scores[sig.ticker]))
                else:
                    analyzed.append(sig)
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


def _build_attribution_safely(
    *,
    broker: PaperBroker | None,
    account_after: AccountSnapshot | None,
    snapshots: Sequence[dict[str, Any]],
    trading_date_et: date,
    stale_gtc_sessions: int,
    notes: list[str],
) -> AttributionSummary | None:
    if broker is None or not isinstance(broker, _AttributionBroker):
        return None
    try:
        closed_orders, closed_truncated = broker.list_closed_orders()
    except AlpacaApiError as exc:
        notes.append(f"Closed order attribution skipped: {redact_public_text(str(exc))}")
        return None

    fill_activities: list[AccountFillActivity] = []
    fills_truncated = False
    try:
        fill_activities, fills_truncated = broker.list_fill_activities()
    except AlpacaApiError as exc:
        if exc.status_code != 404:
            notes.append(f"Fill activity lookup degraded: {redact_public_text(str(exc))}")

    positions: Sequence[PaperPosition] = account_after.positions if account_after is not None else ()
    open_orders: Sequence[PaperOrder] = account_after.open_orders if account_after is not None else ()
    return build_realized_attribution(
        closed_orders=closed_orders,
        fill_activities=fill_activities,
        open_positions=positions,
        open_orders=open_orders,
        snapshots=snapshots,
        trading_date_et=trading_date_et,
        stale_gtc_sessions=stale_gtc_sessions,
        history_truncated=closed_truncated or fills_truncated,
    )


def _render_lifecycle_markdown(lifecycle: LifecycleReport) -> list[str]:
    lines = [
        "",
        "### Lifecycle Actions",
        f"- **Mode:** `{lifecycle.mode}` | **Session:** `{lifecycle.trading_date_et}`",
    ]
    if lifecycle.closed_orders_truncated:
        lines.append("- **Warning:** Closed order history truncated at pagination cap.")
    for note in lifecycle.notes:
        lines.append(f"- **Note:** {note}")
    if not lifecycle.actions:
        lines.append("- No stale GTC cancellations, due time-stops, or stop moves triggered.")
        return lines

    lines.extend(["", "| Symbol | Action | Status | Detail |", "| --- | --- | --- | --- |"])
    for action in lifecycle.actions:
        status_label = "**ERROR (UNPROTECTED)**" if action.is_error else "ok"
        lines.append(f"| `{action.symbol}` | `{action.action}` | {status_label} | {action.detail} |")
    return lines


def _render_attribution_markdown(attribution: AttributionSummary) -> list[str]:
    win_rate = (
        f"{(attribution.win_rate * Decimal('100')):.1f}%"
        if attribution.win_rate is not None
        else "n/a"
    )
    avg_r = (
        f"{format_decimal(attribution.avg_realized_r_multiple, max_decimals=2)}R"
        if attribution.avg_realized_r_multiple is not None
        else "n/a"
    )
    avg_slip = (
        f"{format_decimal(attribution.avg_entry_slippage_bps, max_decimals=2)} bps"
        if attribution.avg_entry_slippage_bps is not None
        else "n/a"
    )
    lines = [
        "",
        "### Realized P&L & Order Attribution",
        "",
        "| Closed Trades | Wins / Losses | Win Rate | Realized P&L (USD) | Avg R | Avg Entry Slippage | Unmatched Closed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        (
            f"| {attribution.total_closed_trades} | {attribution.win_count} / {attribution.loss_count} | "
            f"{win_rate} | ${attribution.total_realized_pnl_usd:.2f} | {avg_r} | "
            f"{avg_slip} | {attribution.unmatched_closed_orders_count} |"
        ),
    ]
    if attribution.history_truncated:
        lines.append("- **Warning:** Closed order or fill history was truncated (`history_truncated=true`).")
    lines.extend(_render_attribution_trades_markdown(attribution))
    lines.extend(_render_attribution_cohorts_markdown(attribution))
    lines.extend(_render_attribution_haircuts_markdown(attribution))
    lines.extend(_render_attribution_flags_markdown(attribution))
    return lines


def _render_attribution_trades_markdown(attribution: AttributionSummary) -> list[str]:
    if not attribution.trades:
        return []
    lines = [
        "",
        "| Ticker | Cohort | Qty | Entry Fill | Slippage (bps) | Exit Fill | Realized P&L | R | Reason | Sessions |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for trade in attribution.trades:
        slip = (
            format_decimal(trade.entry_slippage_bps, max_decimals=2)
            if trade.entry_slippage_bps is not None
            else "n/a"
        )
        r_val = (
            f"{format_decimal(trade.realized_r_multiple, max_decimals=2)}R"
            if trade.realized_r_multiple is not None
            else "n/a"
        )
        sess = str(trade.holding_sessions) if trade.holding_sessions is not None else "n/a"
        cohort_cell = f"`{trade.critic_cohort}`"
        if trade.critic_haircut_multiplier is not None and trade.critic_haircut_multiplier < Decimal("1"):
            cohort_cell = f"`{trade.critic_cohort}` (`{trade.critic_haircut_multiplier:.4f}x`)"
        lines.append(
            f"| `{trade.ticker}` | {cohort_cell} | {format_decimal(trade.qty_filled)} | "
            f"${trade.entry_fill_price:.2f} | {slip} | ${trade.exit_fill_price:.2f} | "
            f"${trade.realized_pnl_usd:.2f} | {r_val} | `{trade.exit_reason}` | {sess} |"
        )
    return lines


def _render_attribution_cohorts_markdown(attribution: AttributionSummary) -> list[str]:
    if not attribution.by_critic_cohort:
        return []
    lines = [
        "",
        "| Critic Cohort | Trades | Wins / Losses | Win Rate | Realized P&L (USD) | Avg R |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cohort, stats in attribution.by_critic_cohort.items():
        lines.append(
            f"| `{cohort}` | {stats['count']} | {stats['win_count']} / {stats['loss_count']} | "
            f"{stats['win_rate'] or 'n/a'} | ${stats['realized_pnl_usd']} | "
            f"{stats['avg_realized_r_multiple'] or 'n/a'} |"
        )
    return lines


def _render_attribution_haircuts_markdown(attribution: AttributionSummary) -> list[str]:
    if not attribution.by_critic_haircut:
        return []
    lines = [
        "",
        "| Critic Haircut Cohort | Trades | Wins / Losses | Win Rate | Realized P&L (USD) | Avg R |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for bucket, stats in attribution.by_critic_haircut.items():
        lines.append(
            f"| `{bucket}` | {stats['count']} | {stats['win_count']} / {stats['loss_count']} | "
            f"{stats['win_rate'] or 'n/a'} | ${stats['realized_pnl_usd']} | "
            f"{stats['avg_realized_r_multiple'] or 'n/a'} |"
        )
    return lines


def _render_attribution_flags_markdown(attribution: AttributionSummary) -> list[str]:
    lines: list[str] = []
    if attribution.overdue_open_positions:
        formatted = ", ".join(
            f"`{item.symbol}` ({item.holding_sessions} sessions, due `{item.time_stop_at.isoformat()}`)"
            for item in attribution.overdue_open_positions
        )
        lines.append(f"- **Overdue Open Positions:** {formatted}")
    if attribution.stale_open_orders:
        formatted = ", ".join(
            f"`{item.symbol}` (`{item.order_id}`, age={item.age_sessions} sessions)"
            for item in attribution.stale_open_orders
        )
        lines.append(f"- **Stale Open GTC Orders:** {formatted}")
    return lines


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
        if item.plan is not None and item.plan.critic_haircut_multiplier < Decimal("1"):
            detail = f"{detail} (critic-haircut={item.plan.critic_haircut_multiplier:.4f}x)"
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
