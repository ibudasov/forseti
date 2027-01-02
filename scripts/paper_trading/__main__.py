"""CLI entrypoint: read Forseti API responses and place bracket orders in Alpaca Paper (TradingView)."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import sys
from typing import Any, Literal, Sequence
from zoneinfo import ZoneInfo

import httpx

from scripts.paper_trading.alpaca_client import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    UnsafeBrokerUrlError,
    validate_paper_base_url,
)
from scripts.paper_trading.attribution import build_realized_attribution
from scripts.paper_trading.automation import (
    redact_public_text,
    render_auto_markdown,
    run_screen_and_trade,
)
from scripts.paper_trading.forseti_client import (
    DEFAULT_FORSETI_BASE_URL,
    ForsetiApiClient,
    ForsetiApiError,
)
from scripts.paper_trading.lifecycle import DEFAULT_STALE_GTC_SESSIONS
from scripts.paper_trading.models import (
    AccountFillActivity,
    DrawdownThrottleMode,
    ExecutionReport,
    PaperOrder,
    PortfolioRiskConfig,
    SlotRankingMode,
    TimeInForce,
    TradeSignal,
    sanitize_snapshot_payload,
)
from scripts.paper_trading.planner import SignalParseError, parse_forseti_payload
from scripts.paper_trading.portfolio_risk import build_portfolio_risk_snapshot
from scripts.paper_trading.runner import (
    default_pending_snapshot_dir,
    execute_signals,
    render_account_status,
    render_execution_report,
    resolve_universe_sectors,
)
from scripts.paper_trading.sizing import (
    build_sizing_kwargs,
    extract_fx_from_payload,
    fetch_account_equity,
    resolve_fx_rate,
    validate_input_file_sizing,
)

TIME_IN_FORCE_LOOKUP: dict[str, TimeInForce] = {"gtc": "gtc", "day": "day"}
_DISABLED_CLI_TOKENS: frozenset[str] = frozenset({"", "none", "null", "off", "disabled"})
_SLOT_RANKING_LOOKUP: dict[str, SlotRankingMode] = {
    "risk_reward_x_confidence": "risk_reward_x_confidence",
    "confidence_desc": "confidence_desc",
    "risk_reward_desc": "risk_reward_desc",
    "ticker_asc": "ticker_asc",
    "input_order": "input_order",
    "cross_sectional_rs": "cross_sectional_rs",
}
_DRAWDOWN_MODE_LOOKUP: dict[str, DrawdownThrottleMode] = {
    "scale_risk": "scale_risk",
    "halt": "halt",
}
TRAILING_STOP_POLICY_LOOKUP: dict[str, Literal["none", "breakeven_after_tp1"]] = {
    "none": "none",
    "breakeven_after_tp1": "breakeven_after_tp1",
}
ET_ZONE = ZoneInfo("America/New_York")


def _parse_decimal_arg(raw: str) -> Decimal:
    try:
        parsed = Decimal(raw)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal value: {raw!r}") from exc
    if not parsed.is_finite():
        raise ValueError(f"Decimal value must be finite: {raw!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.paper_trading",
        description=(
            "Read trade recommendations from the Forseti API (POST /analyze, GET /screening, or saved JSON) "
            "and place single bracket limit buy orders in Alpaca Paper Trading (visible in TradingView)."
        ),
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--ticker",
        action="append",
        help="Ticker symbol(s) to query via POST /analyze (repeatable or comma-separated, e.g. --ticker NVDA,LMT).",
    )
    source_group.add_argument(
        "--screening",
        action="store_true",
        help="Query GET /screening and plan bracket orders for all 'trade' verdicts.",
    )
    source_group.add_argument(
        "--screen-and-analyze",
        action="store_true",
        help=(
            "Run the two-stage cloud loop: GET /screening?verbose=true, then POST /analyze?include_trace=true "
            "on every deterministic trade candidate before Critic-gated Alpaca Paper execution."
        ),
    )
    source_group.add_argument(
        "--input-file",
        help="Read a saved Forseti JSON response from a file path, or '-' to read from stdin.",
    )
    source_group.add_argument(
        "--status",
        action="store_true",
        help="Display current Alpaca Paper account summary, open positions, and open orders.",
    )
    source_group.add_argument(
        "--replay-pending-snapshot",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help=(
            "Replay pending backtest snapshot JSON file (or directory of *.json files) to "
            "POST /backtests/trade-snapshots without submitting Alpaca broker orders."
        ),
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit orders to Alpaca Paper Trading (omit for dry-run preview).",
    )
    parser.add_argument(
        "--time-in-force",
        choices=("gtc", "day"),
        default="gtc",
        help="Alpaca bracket order time-in-force (default: gtc).",
    )
    parser.add_argument(
        "--allow-duplicate",
        action="store_true",
        help="Allow submitting an order even if the ticker already has an open position or open order.",
    )
    parser.add_argument(
        "--skip-broker-check",
        action="store_true",
        help="In dry-run mode, skip querying Alpaca Paper for existing positions and open orders.",
    )
    parser.add_argument(
        "--allow-critic-penalty",
        action="store_true",
        help=(
            "In --screen-and-analyze mode, allow submitting trade verdicts even when Critic applied a "
            "confidence penalty or requested revision (default: pause/skip penalized trades)."
        ),
    )
    parser.add_argument(
        "--trading-days-only",
        action="store_true",
        help="In --screen-and-analyze mode, exit 0 without API calls when today (America/New_York) is not an XNYS session.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Render a redacted Markdown summary (supported by --screen-and-analyze).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write rendered output to (in addition to stdout unless empty).",
    )
    parser.add_argument(
        "--forseti-url",
        default=None,
        help="Forseti API base URL (default: $FORSETI_API_BASE_URL or http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--pipeline",
        choices=("linear", "agentic"),
        default=None,
        help="Optional pipeline query parameter passed to POST /analyze.",
    )
    parser.add_argument(
        "--alpaca-url",
        default=None,
        help=f"Alpaca Paper API base URL (must be {ALPACA_PAPER_BASE_URL}).",
    )
    parser.add_argument(
        "--pending-snapshot-dir",
        default=None,
        help=(
            "Directory for pending backtest snapshot JSON artifacts "
            "(default: $FORSETI_PENDING_SNAPSHOT_DIR or /tmp/forseti-pending-snapshots)."
        ),
    )
    parser.add_argument(
        "--max-heat-pct",
        default=None,
        help="Max portfolio open stop-risk ratio (0, 1] (default: $PAPER_MAX_PORTFOLIO_HEAT_PCT or 0.06; 'none' disables).",
    )
    parser.add_argument(
        "--max-sector-positions",
        default=None,
        help="Max active slots per sector (>= 1) (default: $PAPER_MAX_POSITIONS_PER_SECTOR or 2; 'none' disables).",
    )
    parser.add_argument(
        "--max-sector-heat-pct",
        default=None,
        help="Optional max portfolio heat ratio per sector (0, 1] (default: $PAPER_MAX_SECTOR_HEAT_PCT; 'none' disables).",
    )
    parser.add_argument(
        "--max-open-positions",
        default=None,
        help="Max concurrent active positions/slots (>= 1) (default: $PAPER_MAX_OPEN_POSITIONS or 6; 'none' disables).",
    )
    parser.add_argument(
        "--max-analyze-candidates",
        default=None,
        help=(
            "Max Stage 1 trade candidates sent to POST /analyze (>= 1) "
            "(default: $PAPER_MAX_ANALYZE_CANDIDATES or 12; 'none' disables)."
        ),
    )
    parser.add_argument(
        "--slot-ranking",
        choices=(
            "risk_reward_x_confidence",
            "confidence_desc",
            "risk_reward_desc",
            "ticker_asc",
            "input_order",
            "cross_sectional_rs",
        ),
        default=None,
        help="Deterministic candidate slot ranking strategy (default: $PAPER_SLOT_RANKING or risk_reward_x_confidence).",
    )
    parser.add_argument(
        "--enable-312-ranking",
        action="store_true",
        help=(
            "Enable #312 cross-sectional relative-strength ranking propagation "
            "(enabled by default via $PAPER_ENABLE_312_RANKING=true after #309 validation)."
        ),
    )
    parser.add_argument(
        "--disable-312-ranking",
        action="store_true",
        help="Disable #312 cross-sectional relative-strength ranking propagation for this run.",
    )
    parser.add_argument(
        "--enable-312-haircut",
        action="store_true",
        help=(
            "Enable #312 graded Critic confidence-penalty position-size haircuts "
            "(gated off by default until #309 validated)."
        ),
    )
    parser.add_argument(
        "--drawdown-throttle-pct",
        default=None,
        help="Drawdown ratio (0, 1) triggering throttle (default: $PAPER_DRAWDOWN_THROTTLE_PCT or 0.05; 'none' disables).",
    )
    parser.add_argument(
        "--drawdown-throttle-usd",
        default=None,
        help="Absolute drawdown USD (> 0) triggering throttle (default: $PAPER_DRAWDOWN_THROTTLE_USD; 'none' disables).",
    )
    parser.add_argument(
        "--drawdown-throttle-mode",
        choices=("scale_risk", "halt"),
        default=None,
        help="Drawdown throttle behavior: scale_risk or halt (default: $PAPER_DRAWDOWN_THROTTLE_MODE or scale_risk).",
    )
    parser.add_argument(
        "--drawdown-risk-multiplier",
        default=None,
        help=(
            "Qty multiplier (0, 1] when drawdown throttle mode is scale_risk "
            "(default: $PAPER_DRAWDOWN_RISK_MULTIPLIER or 0.5)."
        ),
    )
    parser.add_argument(
        "--peak-equity",
        default=None,
        help="Optional explicit peak equity USD (> 0) baseline (default: $PAPER_EQUITY_HWM_USD; 'none' disables).",
    )
    parser.add_argument(
        "--hwm-file",
        default=None,
        help="Optional JSON file tracking equity high-water mark (default: $PAPER_EQUITY_HWM_FILE; 'none' disables).",
    )
    parser.add_argument(
        "--no-portfolio-caps",
        action="store_true",
        help="Disable all portfolio heat/sector/position/drawdown caps and slot ranking.",
    )
    parser.add_argument(
        "--split-tp2",
        action="store_true",
        help="Split multi-share orders into TP1 and TP2 bracket legs (-tp1 and -tp2).",
    )
    parser.add_argument(
        "--tp1-partial-exit-pct",
        type=_parse_decimal_arg,
        default=Decimal("0.5"),
        help="Fraction of shares allocated to the TP1 leg when --split-tp2 is enabled (default: 0.5).",
    )
    parser.add_argument(
        "--trailing-stop-policy",
        choices=("none", "breakeven_after_tp1"),
        default="none",
        help="Lifecycle stop-management policy after TP1 fills (default: none).",
    )
    parser.add_argument(
        "--stale-gtc-sessions",
        type=int,
        default=DEFAULT_STALE_GTC_SESSIONS,
        help=(
            "Cancel unfilled GTC entry buy orders at or above this many XNYS sessions "
            f"(default: {DEFAULT_STALE_GTC_SESSIONS})."
        ),
    )
    parser.add_argument(
        "--max-position-pct",
        type=float,
        default=0.25,
        help="Max position size cap as a fraction of equity when syncing live equity (default: 0.25).",
    )
    parser.add_argument(
        "--risk-percentage",
        type=float,
        default=None,
        help="Optional per-trade risk fraction override passed to Forseti /screening and /analyze.",
    )
    parser.add_argument(
        "--fx-usd-per-eur",
        type=float,
        default=None,
        help="Optional explicit EUR->USD FX rate override (USD per 1 EUR) for live equity sync.",
    )
    parser.add_argument(
        "--allow-sizing-mismatch",
        action="store_true",
        help="Allow --input-file --execute even when payload account_size_eur mismatches broker equity.",
    )
    parser.add_argument(
        "--no-manage-lifecycle",
        action="store_true",
        help="Disable active lifecycle reconciliation (stale GTC cancel, time-stop close, breakeven move).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Print structured JSON output instead of human-readable text.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_cli(args)
    except (
        AlpacaApiError,
        ForsetiApiError,
        SignalParseError,
        UnsafeBrokerUrlError,
        ValueError,
        OSError,
    ) as exc:
        print(f"Error: {redact_public_text(str(exc))}", file=sys.stderr)
        return 1


def run_cli(args: argparse.Namespace) -> int:
    if args.replay_pending_snapshot is not None:
        return _run_replay_pending_snapshot(args)

    alpaca_url = validate_paper_base_url(
        args.alpaca_url or os.getenv("ALPACA_PAPER_BASE_URL") or ALPACA_PAPER_BASE_URL
    )
    if args.status:
        return _run_status(args, alpaca_url=alpaca_url)
    if args.screen_and_analyze:
        return _run_screen_and_analyze(args, alpaca_url=alpaca_url)

    return _run_signals_cli(args, alpaca_url=alpaca_url)


def _forseti_connection(args: argparse.Namespace) -> tuple[str, str | None]:
    forseti_url = args.forseti_url or os.getenv("FORSETI_API_BASE_URL") or DEFAULT_FORSETI_BASE_URL
    bearer_token = os.getenv("FORSETI_API_BEARER_TOKEN") or os.getenv("FORSETI_API_ID_TOKEN")
    return forseti_url, bearer_token


def _resolve_pending_snapshot_dir(raw_dir: str | None) -> Path | None:
    if raw_dir and raw_dir.strip():
        return Path(raw_dir.strip())
    return None


def _run_signals_cli(args: argparse.Namespace, *, alpaca_url: str) -> int:
    risk_config = _resolve_risk_config(args)
    broker = _build_optional_broker(
        alpaca_url=alpaca_url,
        execute=bool(args.execute),
        skip_broker_check=bool(args.skip_broker_check),
    )
    time_in_force = TIME_IN_FORCE_LOOKUP[args.time_in_force]
    pending_snapshot_dir = _resolve_pending_snapshot_dir(args.pending_snapshot_dir)
    forseti_url, bearer_token = _forseti_connection(args)

    try:
        report = _execute_with_optional_forseti(
            args=args,
            broker=broker,
            time_in_force=time_in_force,
            forseti_url=forseti_url,
            bearer_token=bearer_token,
            pending_snapshot_dir=pending_snapshot_dir,
            risk_config=risk_config,
        )
    finally:
        if broker is not None:
            broker.close()

    rendered = (
        json.dumps(sanitize_snapshot_payload(report.to_dict()), indent=2) + "\n"
        if args.output_json
        else render_execution_report(report)
    )
    _emit_output(rendered, output_path=args.output)
    return 1 if report.has_failures else 0


def _execute_with_optional_forseti(
    *,
    args: argparse.Namespace,
    broker: AlpacaPaperClient | None,
    time_in_force: TimeInForce,
    forseti_url: str,
    bearer_token: str | None,
    pending_snapshot_dir: Path | None,
    risk_config: PortfolioRiskConfig,
) -> ExecutionReport:
    stale_gtc_sessions = None if args.no_manage_lifecycle else int(args.stale_gtc_sessions)
    if args.input_file:
        return _execute_input_file_signals(
            args=args,
            broker=broker,
            time_in_force=time_in_force,
            forseti_url=forseti_url,
            bearer_token=bearer_token,
            pending_snapshot_dir=pending_snapshot_dir,
            risk_config=risk_config,
            stale_gtc_sessions=stale_gtc_sessions,
        )

    fetch_notes: list[str] = []
    with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as client:
        signals = _fetch_forseti_signals(
            client,
            args,
            broker=broker,
            notes=fetch_notes,
            include_ranking_score=risk_config.uses_312_ranking,
        )
        report = execute_signals(
            signals,
            broker=broker,
            execute=bool(args.execute),
            time_in_force=time_in_force,
            allow_duplicate=bool(args.allow_duplicate),
            require_clean_critic=not bool(args.allow_critic_penalty),
            forseti=client,
            pending_snapshot_dir=pending_snapshot_dir,
            risk_config=risk_config,
            split_tp2=bool(args.split_tp2),
            tp1_partial_exit_pct=args.tp1_partial_exit_pct,
            stale_gtc_sessions=stale_gtc_sessions,
        )
    return _merge_report_notes(report, fetch_notes)


def _execute_input_file_signals(
    *,
    args: argparse.Namespace,
    broker: AlpacaPaperClient | None,
    time_in_force: TimeInForce,
    forseti_url: str,
    bearer_token: str | None,
    pending_snapshot_dir: Path | None,
    risk_config: PortfolioRiskConfig,
    stale_gtc_sessions: int | None,
) -> ExecutionReport:
    signals = parse_forseti_payload(
        _read_json_input(args.input_file),
        include_ranking_score=risk_config.uses_312_ranking,
    )
    sizing_notes: list[str] = []
    if not args.execute:
        _validate_dry_run_input_file_sizing(
            signals,
            args=args,
            broker=broker,
            forseti_url=forseti_url,
            bearer_token=bearer_token,
            notes=sizing_notes,
        )
        report = execute_signals(
            signals,
            broker=broker,
            execute=False,
            time_in_force=time_in_force,
            allow_duplicate=bool(args.allow_duplicate),
            require_clean_critic=not bool(args.allow_critic_penalty),
            pending_snapshot_dir=pending_snapshot_dir,
            risk_config=risk_config,
            split_tp2=bool(args.split_tp2),
            tp1_partial_exit_pct=args.tp1_partial_exit_pct,
            stale_gtc_sessions=stale_gtc_sessions,
        )
        return _merge_report_notes(report, sizing_notes)

    with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as client:
        validate_input_file_sizing(
            signals,
            broker=broker,
            execute=True,
            allow_sizing_mismatch=bool(args.allow_sizing_mismatch),
            fx_usd_per_eur=args.fx_usd_per_eur,
            risk_percentage=args.risk_percentage,
            forseti=client,
            notes=sizing_notes,
        )
        report = execute_signals(
            signals,
            broker=broker,
            execute=True,
            time_in_force=time_in_force,
            allow_duplicate=bool(args.allow_duplicate),
            require_clean_critic=not bool(args.allow_critic_penalty),
            forseti=client,
            pending_snapshot_dir=pending_snapshot_dir,
            risk_config=risk_config,
            split_tp2=bool(args.split_tp2),
            tp1_partial_exit_pct=args.tp1_partial_exit_pct,
            stale_gtc_sessions=stale_gtc_sessions,
        )
    return _merge_report_notes(report, sizing_notes)


def _validate_dry_run_input_file_sizing(
    signals: Sequence[TradeSignal],
    *,
    args: argparse.Namespace,
    broker: AlpacaPaperClient | None,
    forseti_url: str,
    bearer_token: str | None,
    notes: list[str],
) -> None:
    if broker is None:
        return
    needs_macro_fx = _input_file_needs_macro_fx(signals, fx_usd_per_eur=args.fx_usd_per_eur)
    has_configured_forseti = bool(args.forseti_url or os.getenv("FORSETI_API_BASE_URL"))
    if needs_macro_fx and has_configured_forseti:
        with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as client:
            validate_input_file_sizing(
                signals,
                broker=broker,
                execute=False,
                allow_sizing_mismatch=bool(args.allow_sizing_mismatch),
                fx_usd_per_eur=args.fx_usd_per_eur,
                risk_percentage=args.risk_percentage,
                forseti=client,
                notes=notes,
            )
        return
    validate_input_file_sizing(
        signals,
        broker=broker,
        execute=False,
        allow_sizing_mismatch=bool(args.allow_sizing_mismatch),
        fx_usd_per_eur=args.fx_usd_per_eur,
        risk_percentage=args.risk_percentage,
        forseti=None,
        notes=notes,
    )


def _input_file_needs_macro_fx(
    signals: Sequence[TradeSignal],
    *,
    fx_usd_per_eur: float | None,
) -> bool:
    if fx_usd_per_eur is not None:
        return False
    trade_signals = [signal for signal in signals if signal.status == "ok" and signal.decision == "trade"]
    if not trade_signals:
        return False
    return not any(
        signal.fx_usd_per_eur is not None and signal.fx_usd_per_eur > 0
        for signal in trade_signals
    )


def _merge_report_notes(report: ExecutionReport, extra_notes: Sequence[str]) -> ExecutionReport:
    if not extra_notes:
        return report
    return replace(report, notes=(*extra_notes, *report.notes))


def _fetch_forseti_signals(
    client: ForsetiApiClient,
    args: argparse.Namespace,
    *,
    broker: AlpacaPaperClient | None = None,
    notes: list[str] | None = None,
    include_ranking_score: bool = False,
) -> list[TradeSignal]:
    sync_notes = notes if notes is not None else []
    account_equity, resolved_fx, sizing_kwargs = _resolve_cli_sizing(
        client=client,
        args=args,
        broker=broker,
        notes=sync_notes,
    )
    if args.screening:
        return _fetch_screening_signals(
            client=client,
            args=args,
            account_equity=account_equity,
            resolved_fx=resolved_fx,
            sizing_kwargs=sizing_kwargs,
            notes=sync_notes,
            include_ranking_score=include_ranking_score,
        )
    return _fetch_ticker_signals(
        client=client,
        args=args,
        account_equity=account_equity,
        resolved_fx=resolved_fx,
        sizing_kwargs=sizing_kwargs,
        notes=sync_notes,
        include_ranking_score=include_ranking_score,
    )


def _resolve_cli_sizing(
    *,
    client: ForsetiApiClient,
    args: argparse.Namespace,
    broker: AlpacaPaperClient | None,
    notes: list[str],
) -> tuple[Decimal | None, Decimal | None, dict[str, float]]:
    max_position_pct = float(getattr(args, "max_position_pct", 0.25))
    risk_percentage = getattr(args, "risk_percentage", None)
    fx_override = getattr(args, "fx_usd_per_eur", None)
    if broker is None:
        notes.append("Equity sync skipped (broker unavailable); using Forseti API default sizing.")
        return (
            None,
            None,
            build_sizing_kwargs(
                account_equity=None,
                fx_usd_per_eur=None,
                max_position_pct=max_position_pct,
                risk_percentage=risk_percentage,
            ),
        )
    account_equity = fetch_account_equity(broker, notes)
    resolved_fx = resolve_fx_rate(
        forseti=client,
        account_equity=account_equity,
        fx_usd_per_eur=fx_override,
        notes=notes,
    )
    sizing_kwargs = build_sizing_kwargs(
        account_equity=account_equity,
        fx_usd_per_eur=resolved_fx,
        max_position_pct=max_position_pct,
        risk_percentage=risk_percentage,
    )
    return account_equity, resolved_fx, sizing_kwargs


def _call_screen_universe(client: ForsetiApiClient, sizing_kwargs: dict[str, float]) -> dict[str, Any]:
    return client.screen_universe(
        account_size_eur=sizing_kwargs.get("account_size_eur"),
        risk_percentage=sizing_kwargs.get("risk_percentage"),
        max_position_size_eur=sizing_kwargs.get("max_position_size_eur"),
    )


def _call_analyze_ticker(
    client: ForsetiApiClient,
    ticker: str,
    *,
    pipeline: str | None,
    sizing_kwargs: dict[str, float],
) -> dict[str, Any]:
    return client.analyze_ticker(
        ticker,
        pipeline=pipeline,
        account_size_eur=sizing_kwargs.get("account_size_eur"),
        risk_percentage=sizing_kwargs.get("risk_percentage"),
        max_position_size_eur=sizing_kwargs.get("max_position_size_eur"),
    )


def _fetch_screening_signals(
    *,
    client: ForsetiApiClient,
    args: argparse.Namespace,
    account_equity: Decimal | None,
    resolved_fx: Decimal | None,
    sizing_kwargs: dict[str, float],
    notes: list[str],
    include_ranking_score: bool = False,
) -> list[TradeSignal]:
    payload = _call_screen_universe(client, sizing_kwargs)
    if account_equity is not None and resolved_fx is None:
        screening_fx = extract_fx_from_payload(payload)
        if screening_fx is not None:
            synced_kwargs = build_sizing_kwargs(
                account_equity=account_equity,
                fx_usd_per_eur=screening_fx,
                max_position_pct=float(getattr(args, "max_position_pct", 0.25)),
                risk_percentage=getattr(args, "risk_percentage", None),
            )
            payload = _call_screen_universe(client, synced_kwargs)
        else:
            notes.append("equity_sync_skipped: missing_fx_rate")
    return parse_forseti_payload(payload, include_ranking_score=include_ranking_score)


def _fetch_ticker_signals(
    *,
    client: ForsetiApiClient,
    args: argparse.Namespace,
    account_equity: Decimal | None,
    resolved_fx: Decimal | None,
    sizing_kwargs: dict[str, float],
    notes: list[str],
    include_ranking_score: bool = False,
) -> list[TradeSignal]:
    tickers = _expand_tickers(args.ticker or [])
    payloads = [
        _call_analyze_ticker(client, ticker, pipeline=args.pipeline, sizing_kwargs=sizing_kwargs)
        for ticker in tickers
    ]
    if account_equity is not None and resolved_fx is None:
        discovered_fx = _discover_fx_from_payloads(payloads)
        if discovered_fx is not None:
            synced_kwargs = build_sizing_kwargs(
                account_equity=account_equity,
                fx_usd_per_eur=discovered_fx,
                max_position_pct=float(getattr(args, "max_position_pct", 0.25)),
                risk_percentage=getattr(args, "risk_percentage", None),
            )
            for idx, payload in enumerate(payloads):
                if payload.get("decision") == "trade":
                    payloads[idx] = _call_analyze_ticker(
                        client,
                        tickers[idx],
                        pipeline=args.pipeline,
                        sizing_kwargs=synced_kwargs,
                    )
        else:
            notes.append("equity_sync_skipped: missing_fx_rate")

    signals: list[TradeSignal] = []
    for payload in payloads:
        signals.extend(parse_forseti_payload(payload, include_ranking_score=include_ranking_score))
    return signals


def _discover_fx_from_payloads(payloads: Sequence[dict[str, Any]]) -> Decimal | None:
    for payload in payloads:
        fx = extract_fx_from_payload(payload)
        if fx is not None:
            return fx
    return None


def _run_screen_and_analyze(args: argparse.Namespace, *, alpaca_url: str) -> int:
    risk_config = _resolve_risk_config(args)
    forseti_url, bearer_token = _forseti_connection(args)
    pending_snapshot_dir = _resolve_pending_snapshot_dir(args.pending_snapshot_dir)
    broker = _build_optional_broker(
        alpaca_url=alpaca_url,
        execute=bool(args.execute),
        skip_broker_check=bool(args.skip_broker_check),
    )
    time_in_force = TIME_IN_FORCE_LOOKUP[args.time_in_force]
    trailing_stop_policy = TRAILING_STOP_POLICY_LOOKUP[args.trailing_stop_policy]
    try:
        with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as forseti:
            report = run_screen_and_trade(
                forseti=forseti,
                broker=broker,
                execute=bool(args.execute),
                time_in_force=time_in_force,
                pipeline=args.pipeline,
                allow_duplicate=bool(args.allow_duplicate),
                require_clean_critic=not bool(args.allow_critic_penalty),
                trading_days_only=bool(args.trading_days_only),
                pending_snapshot_dir=pending_snapshot_dir,
                risk_config=risk_config,
                split_tp2=bool(args.split_tp2),
                tp1_partial_exit_pct=args.tp1_partial_exit_pct,
                trailing_stop_policy=trailing_stop_policy,
                stale_gtc_sessions=int(args.stale_gtc_sessions),
                max_position_pct=float(args.max_position_pct),
                risk_percentage=args.risk_percentage,
                fx_usd_per_eur=args.fx_usd_per_eur,
                manage_lifecycle=not bool(args.no_manage_lifecycle),
            )
    finally:
        if broker is not None:
            broker.close()

    if args.output_json:
        rendered = json.dumps(sanitize_snapshot_payload(report.to_dict()), indent=2) + "\n"
    else:
        rendered = render_auto_markdown(report)
    _emit_output(rendered, output_path=args.output)
    return 1 if report.has_failures else 0


def _run_replay_pending_snapshot(args: argparse.Namespace) -> int:
    target_files = _resolve_pending_snapshot_files(
        args.replay_pending_snapshot or "",
        args.pending_snapshot_dir,
    )
    if not target_files:
        empty_summary: dict[str, Any] = {"total": 0, "replayed": [], "failed": []}
        rendered = (
            json.dumps(empty_summary, indent=2) + "\n"
            if args.output_json
            else "No pending backtest snapshots found to replay.\n"
        )
        _emit_output(rendered, output_path=args.output)
        return 0

    forseti_url, bearer_token = _forseti_connection(args)
    replayed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as forseti:
        for file_path in target_files:
            _replay_single_snapshot(file_path, forseti=forseti, replayed=replayed, failed=failed)

    summary = {"total": len(target_files), "replayed": replayed, "failed": failed}
    rendered = (
        json.dumps(sanitize_snapshot_payload(summary), indent=2) + "\n"
        if args.output_json
        else _render_replay_text(summary)
    )
    _emit_output(rendered, output_path=args.output)
    return 1 if failed else 0


def _resolve_pending_snapshot_files(raw_target: str, raw_dir: str | None) -> list[Path]:
    cleaned = raw_target.strip()
    if cleaned:
        target = Path(cleaned)
        if not target.exists():
            raise FileNotFoundError(f"Pending snapshot path does not exist: {target}")
        if target.is_dir():
            return sorted(path for path in target.glob("*.json") if path.is_file())
        return [target]

    directory = _resolve_pending_snapshot_dir(raw_dir) or default_pending_snapshot_dir()
    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())


def _replay_single_snapshot(
    file_path: Path,
    *,
    forseti: ForsetiApiClient,
    replayed: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> None:
    try:
        raw_payload = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw_payload, dict):
            raise ValueError(f"Pending snapshot '{file_path}' must contain a JSON object.")
        sanitized = dict(sanitize_snapshot_payload(raw_payload))
        response = forseti.persist_trade_snapshot(sanitized)
    except (ForsetiApiError, httpx.HTTPError, ValueError, OSError) as exc:
        failed.append({"path": str(file_path), "error": redact_public_text(str(exc))})
        return

    file_path.unlink()
    replayed.append(
        {
            "path": str(file_path),
            "client_order_id": response.get("client_order_id") or sanitized.get("client_order_id"),
            "ticker": response.get("ticker") or sanitized.get("ticker"),
            "snapshot_id": response.get("id"),
        }
    )


def _render_replay_text(summary: dict[str, Any]) -> str:
    lines = [
        f"Replayed {len(summary['replayed'])}/{summary['total']} pending backtest snapshot(s)."
    ]
    for item in summary["replayed"]:
        lines.append(
            f"  [REPLAYED] {item['ticker']} client_order_id={item['client_order_id']} (removed {item['path']})"
        )
    for item in summary["failed"]:
        lines.append(f"  [FAILED] {item['path']}: {item['error']}")
    return redact_public_text("\n".join(lines) + "\n")


def _emit_output(rendered: str, *, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _run_status(args: argparse.Namespace, *, alpaca_url: str) -> int:
    risk_config = _resolve_risk_config(args)
    credentials = _load_alpaca_credentials(required=True)
    assert credentials is not None
    with AlpacaPaperClient(credentials, base_url=alpaca_url) as client:
        account = client.get_account()
        positions = client.list_open_positions()
        orders = client.list_open_orders()
        closed_orders, closed_truncated = _safe_closed_orders(client)
        fill_activities, fills_truncated = _safe_fill_activities(client)

    sector_map = _status_universe_sectors(args=args, has_open_exposure=bool(positions or orders))
    status_fx_arg = getattr(args, "fx_usd_per_eur", None)
    status_fx = Decimal(str(status_fx_arg)) if (status_fx_arg is not None and status_fx_arg > 0) else None
    portfolio_risk, _ = build_portfolio_risk_snapshot(
        account=account,
        positions=positions,
        open_orders=orders,
        config=risk_config,
        sector_by_ticker=sector_map,
        fx_usd_per_eur=status_fx,
    )
    snapshots = _optional_status_snapshots(args)
    trading_date_et = datetime.now(timezone.utc).astimezone(ET_ZONE).date()
    attribution = build_realized_attribution(
        closed_orders=closed_orders,
        fill_activities=fill_activities,
        open_positions=positions,
        open_orders=orders,
        snapshots=snapshots,
        trading_date_et=trading_date_et,
        stale_gtc_sessions=int(args.stale_gtc_sessions),
        history_truncated=closed_truncated or fills_truncated,
    )

    if args.output_json:
        payload = sanitize_snapshot_payload(
            {
                "account": account.to_dict(),
                "positions": [position.to_dict() for position in positions],
                "open_orders": [order.to_dict() for order in orders],
                "portfolio_risk": portfolio_risk.to_dict(),
                "attribution": attribution.to_dict(),
            }
        )
        rendered = json.dumps(payload, indent=2) + "\n"
    else:
        rendered = render_account_status(
            account,
            positions,
            orders,
            portfolio_risk=portfolio_risk,
            risk_config=risk_config,
            attribution=attribution,
        )
    _emit_output(rendered, output_path=args.output)
    return 0


def _status_universe_sectors(*, args: argparse.Namespace, has_open_exposure: bool) -> dict[str, str]:
    if not has_open_exposure:
        return {}
    configured_url = args.forseti_url or os.getenv("FORSETI_API_BASE_URL")
    if not configured_url or not configured_url.strip():
        return {}
    bearer_token = os.getenv("FORSETI_API_BEARER_TOKEN") or os.getenv("FORSETI_API_ID_TOKEN")
    try:
        with ForsetiApiClient(configured_url, bearer_token=bearer_token, timeout_seconds=5.0) as client:
            return resolve_universe_sectors(client)
    except (ForsetiApiError, httpx.HTTPError, ValueError):
        return {}


def _resolve_risk_config(args: argparse.Namespace) -> PortfolioRiskConfig:
    if getattr(args, "no_portfolio_caps", False):
        return PortfolioRiskConfig.uncapped()
    base = PortfolioRiskConfig.from_env()
    slot_raw = getattr(args, "slot_ranking", None)
    mode_raw = getattr(args, "drawdown_throttle_mode", None)
    return PortfolioRiskConfig(
        max_portfolio_heat_pct=_override_optional_decimal(
            getattr(args, "max_heat_pct", None), base.max_portfolio_heat_pct, "--max-heat-pct"
        ),
        max_positions_per_sector=_override_optional_int(
            getattr(args, "max_sector_positions", None), base.max_positions_per_sector, "--max-sector-positions"
        ),
        max_sector_heat_pct=_override_optional_decimal(
            getattr(args, "max_sector_heat_pct", None), base.max_sector_heat_pct, "--max-sector-heat-pct"
        ),
        max_open_positions=_override_optional_int(
            getattr(args, "max_open_positions", None), base.max_open_positions, "--max-open-positions"
        ),
        slot_ranking=_SLOT_RANKING_LOOKUP[slot_raw] if slot_raw is not None else base.slot_ranking,
        drawdown_throttle_pct=_override_optional_decimal(
            getattr(args, "drawdown_throttle_pct", None), base.drawdown_throttle_pct, "--drawdown-throttle-pct"
        ),
        drawdown_throttle_usd=_override_optional_decimal(
            getattr(args, "drawdown_throttle_usd", None), base.drawdown_throttle_usd, "--drawdown-throttle-usd"
        ),
        drawdown_throttle_mode=(
            _DRAWDOWN_MODE_LOOKUP[mode_raw] if mode_raw is not None else base.drawdown_throttle_mode
        ),
        drawdown_risk_multiplier=_override_required_decimal(
            getattr(args, "drawdown_risk_multiplier", None),
            base.drawdown_risk_multiplier,
            "--drawdown-risk-multiplier",
        ),
        unbracketed_stop_fallback_pct=base.unbracketed_stop_fallback_pct,
        phase1_drawdown_cap_eur=base.phase1_drawdown_cap_eur,
        peak_equity_override_usd=_override_optional_decimal(
            getattr(args, "peak_equity", None), base.peak_equity_override_usd, "--peak-equity"
        ),
        hwm_state_path=_override_optional_path(getattr(args, "hwm_file", None), base.hwm_state_path),
        enable_312_ranking=_resolve_312_ranking_flag(args, base.enable_312_ranking),
        enable_312_haircut=base.enable_312_haircut or bool(getattr(args, "enable_312_haircut", False)),
        max_analyze_candidates=_override_optional_int(
            getattr(args, "max_analyze_candidates", None),
            base.max_analyze_candidates,
            "--max-analyze-candidates",
        ),
    )


def _resolve_312_ranking_flag(args: argparse.Namespace, fallback: bool) -> bool:
    enable_flag = bool(getattr(args, "enable_312_ranking", False))
    disable_flag = bool(getattr(args, "disable_312_ranking", False))
    if enable_flag and disable_flag:
        raise ValueError("Cannot pass both --enable-312-ranking and --disable-312-ranking.")
    if disable_flag:
        return False
    if enable_flag:
        return True
    return fallback


def _override_optional_decimal(raw: str | None, fallback: Decimal | None, flag: str) -> Decimal | None:
    if raw is None:
        return fallback
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_CLI_TOKENS:
        return None
    try:
        parsed = Decimal(cleaned)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal for {flag}: {raw!r}") from exc
    return parsed


def _override_required_decimal(raw: str | None, fallback: Decimal, flag: str) -> Decimal:
    if raw is None:
        return fallback
    try:
        return Decimal(raw.strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal for {flag}: {raw!r}") from exc


def _override_optional_int(raw: str | None, fallback: int | None, flag: str) -> int | None:
    if raw is None:
        return fallback
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_CLI_TOKENS:
        return None
    try:
        return int(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {flag}: {raw!r}") from exc


def _override_optional_path(raw: str | None, fallback: Path | None) -> Path | None:
    if raw is None:
        return fallback
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_CLI_TOKENS:
        return None
    return Path(cleaned)


def _safe_closed_orders(client: AlpacaPaperClient) -> tuple[list[PaperOrder], bool]:
    try:
        return client.list_closed_orders()
    except AlpacaApiError as exc:
        if exc.status_code == 404:
            return [], False
        raise


def _safe_fill_activities(client: AlpacaPaperClient) -> tuple[list[AccountFillActivity], bool]:
    try:
        return client.list_fill_activities()
    except AlpacaApiError as exc:
        if exc.status_code == 404:
            return [], False
        raise


def _optional_status_snapshots(args: argparse.Namespace) -> list[dict[str, Any]]:
    raw_url = args.forseti_url or os.getenv("FORSETI_API_BASE_URL")
    if not raw_url or not raw_url.strip():
        return []
    _, bearer_token = _forseti_connection(args)
    try:
        with ForsetiApiClient(raw_url.strip(), bearer_token=bearer_token) as forseti:
            return forseti.list_trade_snapshot_items(account_mode="paper", limit=200)
    except (ForsetiApiError, httpx.HTTPError, ValueError):
        return []


def _expand_tickers(raw_entries: Sequence[str]) -> list[str]:
    tickers: list[str] = []
    for entry in raw_entries:
        for fragment in entry.split(","):
            cleaned = fragment.strip().upper()
            if cleaned:
                tickers.append(cleaned)
    if not tickers:
        raise ValueError("At least one ticker symbol is required.")
    return tickers


def _read_json_input(input_path: str) -> Any:
    if input_path == "-":
        raw_text = sys.stdin.read()
    else:
        raw_text = Path(input_path).read_text(encoding="utf-8")
    try:
        return json.loads(raw_text)
    except ValueError as exc:
        raise SignalParseError(f"Input '{input_path}' does not contain valid JSON.") from exc


def _build_optional_broker(
    *,
    alpaca_url: str,
    execute: bool,
    skip_broker_check: bool,
) -> AlpacaPaperClient | None:
    if not execute and skip_broker_check:
        return None
    credentials = _load_alpaca_credentials(required=execute)
    if credentials is None:
        return None
    return AlpacaPaperClient(credentials, base_url=alpaca_url)


def _load_alpaca_credentials(*, required: bool) -> AlpacaCredentials | None:
    api_key = (os.getenv("ALPACA_PAPER_API_KEY") or "").strip()
    api_secret = (os.getenv("ALPACA_PAPER_API_SECRET") or "").strip()

    if not api_key and not api_secret:
        if required:
            raise ValueError(
                "Missing Alpaca Paper credentials: set ALPACA_PAPER_API_KEY and ALPACA_PAPER_API_SECRET."
            )
        return None

    if not api_key or not api_secret:
        raise ValueError(
            "Incomplete Alpaca Paper credentials: both ALPACA_PAPER_API_KEY and ALPACA_PAPER_API_SECRET must be set."
        )
    return AlpacaCredentials(api_key=api_key, api_secret=api_secret)


if __name__ == "__main__":
    raise SystemExit(main())
