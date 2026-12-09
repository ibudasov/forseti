"""CLI entrypoint: read Forseti API responses and place bracket orders in Alpaca Paper (TradingView)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from scripts.paper_trading.alpaca_client import (
    ALPACA_PAPER_BASE_URL,
    AlpacaApiError,
    AlpacaCredentials,
    AlpacaPaperClient,
    UnsafeBrokerUrlError,
    validate_paper_base_url,
)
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
from scripts.paper_trading.models import TimeInForce, TradeSignal
from scripts.paper_trading.planner import SignalParseError, parse_forseti_payload
from scripts.paper_trading.runner import (
    execute_signals,
    render_account_status,
    render_execution_report,
)

TIME_IN_FORCE_LOOKUP: dict[str, TimeInForce] = {"gtc": "gtc", "day": "day"}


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
    alpaca_url = validate_paper_base_url(
        args.alpaca_url or os.getenv("ALPACA_PAPER_BASE_URL") or ALPACA_PAPER_BASE_URL
    )
    if args.status:
        return _run_status(alpaca_url=alpaca_url, output_json=bool(args.output_json))
    if args.screen_and_analyze:
        return _run_screen_and_analyze(args, alpaca_url=alpaca_url)

    signals = _load_signals(args)
    broker = _build_optional_broker(
        alpaca_url=alpaca_url,
        execute=bool(args.execute),
        skip_broker_check=bool(args.skip_broker_check),
    )
    time_in_force = TIME_IN_FORCE_LOOKUP[args.time_in_force]

    try:
        report = execute_signals(
            signals,
            broker=broker,
            execute=bool(args.execute),
            time_in_force=time_in_force,
            allow_duplicate=bool(args.allow_duplicate),
        )
    finally:
        if broker is not None:
            broker.close()

    rendered = json.dumps(report.to_dict(), indent=2) + "\n" if args.output_json else render_execution_report(report)
    _emit_output(rendered, output_path=args.output)
    return 1 if report.has_failures else 0


def _run_screen_and_analyze(args: argparse.Namespace, *, alpaca_url: str) -> int:
    forseti_url = args.forseti_url or os.getenv("FORSETI_API_BASE_URL") or DEFAULT_FORSETI_BASE_URL
    bearer_token = os.getenv("FORSETI_API_BEARER_TOKEN") or os.getenv("FORSETI_API_ID_TOKEN")
    broker = _build_optional_broker(
        alpaca_url=alpaca_url,
        execute=bool(args.execute),
        skip_broker_check=bool(args.skip_broker_check),
    )
    time_in_force = TIME_IN_FORCE_LOOKUP[args.time_in_force]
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
            )
    finally:
        if broker is not None:
            broker.close()

    if args.output_json:
        rendered = redact_public_text(json.dumps(report.to_dict(), indent=2)) + "\n"
    else:
        rendered = render_auto_markdown(report)
    _emit_output(rendered, output_path=args.output)
    return 1 if report.has_failures else 0


def _emit_output(rendered: str, *, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _run_status(*, alpaca_url: str, output_json: bool) -> int:
    credentials = _load_alpaca_credentials(required=True)
    assert credentials is not None
    with AlpacaPaperClient(credentials, base_url=alpaca_url) as client:
        account = client.get_account()
        positions = client.list_open_positions()
        orders = client.list_open_orders()

    if output_json:
        payload = {
            "account": account.to_dict(),
            "positions": [position.to_dict() for position in positions],
            "open_orders": [order.to_dict() for order in orders],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_account_status(account, positions, orders), end="")
    return 0


def _load_signals(args: argparse.Namespace) -> list[TradeSignal]:
    if args.input_file:
        payload = _read_json_input(args.input_file)
        return parse_forseti_payload(payload)

    forseti_url = args.forseti_url or os.getenv("FORSETI_API_BASE_URL") or DEFAULT_FORSETI_BASE_URL
    bearer_token = os.getenv("FORSETI_API_BEARER_TOKEN") or os.getenv("FORSETI_API_ID_TOKEN")

    with ForsetiApiClient(forseti_url, bearer_token=bearer_token) as client:
        if args.screening:
            return parse_forseti_payload(client.screen_universe())
        tickers = _expand_tickers(args.ticker or [])
        signals: list[TradeSignal] = []
        for ticker in tickers:
            response_payload = client.analyze_ticker(ticker, pipeline=args.pipeline)
            signals.extend(parse_forseti_payload(response_payload))
        return signals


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
