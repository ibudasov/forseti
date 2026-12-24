"""CLI entrypoint for closing profitable open Alpaca positions in a target environment."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys

from scripts.paper_trading.alpaca_client import (
    AlpacaApiError,
    AlpacaTradingClient,
    UnsafeBrokerUrlError,
)
from scripts.paper_trading.models import redact_public_text
from scripts.paper_trading.take_profit import (
    TakeProfitReport,
    render_take_profit_markdown,
    render_take_profit_text,
    resolve_environment_config,
    take_profit_positions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.take_profit",
        description=(
            "Identify open Alpaca positions with strictly positive unrealized P/L in the "
            "selected trading environment ('paper' or 'live') and close them."
        ),
    )
    parser.add_argument(
        "--environment",
        choices=("paper", "live"),
        default=None,
        help="Target Alpaca trading environment (default: $TRADING_ENVIRONMENT or 'paper').",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Submit exit cancellations and position close orders (omit for dry-run preview).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional Alpaca API base URL override (strictly validated against --environment).",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Render output as redacted Markdown.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Render output as redacted structured JSON.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional file path to write rendered output to (in addition to stdout).",
    )
    return parser


def _format_report(report: TakeProfitReport, *, output_json: bool, markdown: bool) -> str:
    if output_json:
        return json.dumps(report.to_dict(), indent=2) + "\n"
    if markdown:
        return render_take_profit_markdown(report)
    return render_take_profit_text(report)


def _emit_output(rendered: str, *, output_path: str | None) -> None:
    if output_path:
        Path(output_path).write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def run_cli(args: argparse.Namespace) -> int:
    raw_environment = (
        args.environment
        if args.environment is not None
        else (os.getenv("TRADING_ENVIRONMENT") or "paper")
    )
    config = resolve_environment_config(
        raw_environment,
        base_url_override=args.base_url,
    )
    with AlpacaTradingClient(
        config.credentials,
        trading_environment=config.trading_environment,
        base_url=config.base_url,
    ) as client:
        report = take_profit_positions(
            broker=client,
            trading_environment=config.trading_environment,
            execute=bool(args.execute),
        )

    rendered = _format_report(
        report,
        output_json=bool(args.output_json),
        markdown=bool(args.markdown),
    )
    _emit_output(rendered, output_path=args.output)
    return 1 if report.has_failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_cli(args)
    except (
        AlpacaApiError,
        UnsafeBrokerUrlError,
        ValueError,
        OSError,
    ) as exc:
        print(f"Error: {redact_public_text(str(exc))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
