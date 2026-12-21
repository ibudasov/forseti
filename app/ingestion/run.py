from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from app.ingestion.coverage import build_coverage_report
from app.ingestion.earnings import (
    MISSING_API_KEY_MARKER,
    SOURCE_FAILURE_MARKER,
    ingest_earnings,
)
from app.ingestion.features import compute_technical_features
from app.ingestion.fundamentals import backfill_fundamental_observations, ingest_fundamentals
from app.ingestion.fx import ingest_fx
from app.ingestion.prices import ingest_prices
from app.ingestion.universe import SURVIVORSHIP_CAVEAT, seed_universe
from app.ingestion.vix import ingest_vix
from app.settings import get_settings

logger = logging.getLogger(__name__)
_EARNINGS_SOURCE_FAILURE_MARKERS = frozenset({MISSING_API_KEY_MARKER, SOURCE_FAILURE_MARKER})


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forseti structured data ingestion")
    parser.add_argument(
        "--source",
        choices=["all", "prices", "vix", "fx", "fundamentals", "fundamentals-backfill", "earnings", "features"],
        default="all",
        help="Select which source to ingest",
    )
    parser.add_argument("--ticker", default=None, help="Optional ticker filter for per-security sources")
    parser.add_argument(
        "--refetch-fundamentals",
        action="store_true",
        help="When backfilling fundamentals, refetch SEC payloads after replaying stored raw payloads",
    )
    parser.add_argument(
        "--price-period",
        default=None,
        help="Override INGEST_PRICE_PERIOD for prices, ^VIX, and EURUSD=X (e.g. 2y, 5y, 10y, max)",
    )
    return parser


def _run_prices(ticker: str | None, *, price_period: str | None = None) -> tuple[int, list[str]]:
    if price_period is None:
        return ingest_prices(ticker=ticker)
    return ingest_prices(ticker=ticker, period=price_period)


def _run_vix(_: str | None, *, price_period: str | None = None) -> tuple[int, list[str]]:
    if price_period is None:
        return ingest_vix(), []
    return ingest_vix(period=price_period), []


def _run_fx(_: str | None, *, price_period: str | None = None) -> tuple[int, list[str]]:
    if price_period is None:
        return ingest_fx(), []
    return ingest_fx(period=price_period), []


def _run_fundamentals(ticker: str | None) -> tuple[int, list[str]]:
    return ingest_fundamentals(ticker=ticker)


def _run_fundamentals_backfill(ticker: str | None, *, refetch: bool) -> tuple[int, list[str]]:
    return backfill_fundamental_observations(ticker=ticker, refetch=refetch)


def _run_earnings(ticker: str | None) -> tuple[int, list[str]]:
    return ingest_earnings(ticker=ticker)


def _run_features(_: str | None) -> tuple[int, list[str]]:
    rows_upserted, failed_tickers = compute_technical_features()
    return rows_upserted, failed_tickers


def _source_handlers() -> dict[str, Callable[[str | None], tuple[int, list[str]]]]:
    return {
        "prices": _run_prices,
        "vix": _run_vix,
        "fx": _run_fx,
        "fundamentals": _run_fundamentals,
        "fundamentals-backfill": lambda ticker: _run_fundamentals_backfill(ticker, refetch=False),
        "earnings": _run_earnings,
        "features": _run_features,
    }


def _write_coverage_report() -> None:
    report = build_coverage_report()
    payload = {
        "survivorship_caveat": SURVIVORSHIP_CAVEAT,
        "sources": [source.as_dict() for source in report],
    }
    report_path = Path(get_settings().INGEST_REPORT_PATH)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class StructuredIngestionResult:
    inserted_securities: int
    rows_by_source: dict[str, int]
    failed_tickers_by_source: dict[str, list[str]]
    attempted_tickers_by_source: dict[str, int]
    failed_sources: list[str]
    duration_seconds: float
    coverage_report_written: bool
    survivorship_caveat: str = SURVIVORSHIP_CAVEAT


def _attempted_count_for_source(
    source_name: str,
    ticker: str | None,
    active_tickers: Sequence[str] | None,
) -> int:
    if source_name in {"vix", "fx"}:
        return 1
    if ticker is not None:
        return 1
    if active_tickers is None:
        return 0
    return len(active_tickers)


def _apply_handler_overrides(
    handlers: dict[str, Callable[[str | None], tuple[int, list[str]]]],
    *,
    source: str,
    refetch_fundamentals: bool,
    price_period: str | None,
) -> None:
    if source == "fundamentals-backfill" and refetch_fundamentals:
        handlers["fundamentals-backfill"] = lambda t: _run_fundamentals_backfill(
            t,
            refetch=True,
        )
    if price_period is None:
        return
    if handlers.get("prices") is _run_prices:
        handlers["prices"] = lambda t: _run_prices(t, price_period=price_period)
    if handlers.get("vix") is _run_vix:
        handlers["vix"] = lambda t: _run_vix(t, price_period=price_period)
    if handlers.get("fx") is _run_fx:
        handlers["fx"] = lambda t: _run_fx(t, price_period=price_period)


def run_structured_ingestion(
    *,
    source: str = "all",
    ticker: str | None = None,
    refetch_fundamentals: bool = False,
    active_tickers: Sequence[str] | None = None,
    price_period: str | None = None,
) -> StructuredIngestionResult:
    """Execute structured ingestion and return per-source counts, attempts, and failures."""
    handlers = _source_handlers()
    _apply_handler_overrides(
        handlers,
        source=source,
        refetch_fundamentals=refetch_fundamentals,
        price_period=price_period,
    )

    start_time = time.monotonic()
    selected_sources = [
        source_name
        for source_name in handlers
        if source_name != "fundamentals-backfill"
    ]
    if source != "all":
        selected_sources = [source]

    inserted_securities = seed_universe()
    logger.info("seed_universe_done: inserted=%s", inserted_securities)

    rows_by_source: dict[str, int] = {}
    failed_tickers_by_source: dict[str, list[str]] = {}
    attempted_tickers_by_source: dict[str, int] = {}
    failed_sources: list[str] = []

    for source_name in selected_sources:
        handler = handlers[source_name]
        attempted_tickers_by_source[source_name] = _attempted_count_for_source(
            source_name,
            ticker,
            active_tickers,
        )
        try:
            rows_upserted, failed_tickers = handler(ticker)
            rows_by_source[source_name] = rows_upserted
            failed_tickers_by_source[source_name] = failed_tickers
            if (
                source_name == "earnings"
                and rows_upserted == 0
                and any(marker in _EARNINGS_SOURCE_FAILURE_MARKERS for marker in failed_tickers)
            ):
                failed_sources.append(source_name)
        except Exception:
            rows_by_source[source_name] = 0
            failed_tickers_by_source[source_name] = []
            failed_sources.append(source_name)
            logger.exception("source_ingestion_failed: source=%s", source_name)

    coverage_report_written = False
    if source == "all" and ticker is None:
        try:
            _write_coverage_report()
            coverage_report_written = True
        except Exception:
            logger.exception("ingestion_coverage_report_failed")

    duration_seconds = round(time.monotonic() - start_time, 2)
    logger.info(
        "ingestion_summary: seed_inserted=%s rows=%s failed_tickers=%s failed_sources=%s duration_seconds=%s",
        inserted_securities,
        rows_by_source,
        failed_tickers_by_source,
        failed_sources,
        duration_seconds,
    )
    return StructuredIngestionResult(
        inserted_securities=inserted_securities,
        rows_by_source=rows_by_source,
        failed_tickers_by_source=failed_tickers_by_source,
        attempted_tickers_by_source=attempted_tickers_by_source,
        failed_sources=failed_sources,
        duration_seconds=duration_seconds,
        coverage_report_written=coverage_report_written,
    )


def main() -> int:
    from app.observability.logging import configure_logging

    configure_logging()
    args = _build_parser().parse_args()
    result = run_structured_ingestion(
        source=args.source,
        ticker=args.ticker,
        refetch_fundamentals=getattr(args, "refetch_fundamentals", False),
        price_period=getattr(args, "price_period", None),
    )

    any_failed_tickers = any(tickers for tickers in result.failed_tickers_by_source.values())
    if result.failed_sources or any_failed_tickers:
        return 1
    return 0


if __name__ == "__main__":
    from app.runtime import run_job

    sys.exit(run_job(main))
