from __future__ import annotations

from argparse import Namespace
from datetime import date
from decimal import Decimal

import pandas as pd
from app.ingestion.earnings import MISSING_API_KEY_MARKER, ingest_earnings
from app.ingestion import run
from app.ingestion.vix import to_macro_rows


class TestIngestionRun:
    def test_to_macro_rows_maps_yfinance_multiindex_close_column(self):
        index = pd.DatetimeIndex([pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")])
        frame = pd.DataFrame(
            {
                ("Close", "^VIX"): [17.1234, 18.9],
                ("Open", "^VIX"): [16.0, 18.0],
            },
            index=index,
        )

        rows = to_macro_rows(frame)

        assert len(rows) == 2
        assert rows[0].obs_date == date(2026, 1, 2)
        assert rows[0].vix == Decimal("17.123")
        assert rows[1].obs_date == date(2026, 1, 3)
        assert rows[1].vix == Decimal("18.900")

    def test_ingest_earnings_without_api_key_reports_a_failure(self, monkeypatch):
        monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "")
        monkeypatch.setattr("app.ingestion.earnings.get_settings", lambda: Namespace(ALPHA_VANTAGE_API_KEY=""))

        rows, failures = ingest_earnings()

        assert rows == 0
        assert failures == [MISSING_API_KEY_MARKER]

    def test_run_continues_after_source_failure_and_returns_non_zero(self, monkeypatch):
        execution_order: list[str] = []

        class ParserStub:
            def parse_args(self):
                return Namespace(source="all", ticker=None)

        monkeypatch.setattr(run, "_build_parser", lambda: ParserStub())
        monkeypatch.setattr(run, "seed_universe", lambda: 35)

        def prices_handler(_):
            execution_order.append("prices")
            return 10, ["NVDA"]

        def vix_handler(_):
            execution_order.append("vix")
            return 20, []

        def fundamentals_handler(_):
            execution_order.append("fundamentals")
            return 5, []

        def earnings_handler(_):
            execution_order.append("earnings")
            return 7, []

        monkeypatch.setattr(
            run,
            "_source_handlers",
            lambda: {
                "prices": prices_handler,
                "vix": vix_handler,
                "fundamentals": fundamentals_handler,
                "earnings": earnings_handler,
            },
        )

        exit_code = run.main()

        assert execution_order == ["prices", "vix", "fundamentals", "earnings"]
        assert exit_code == 1

    def test_run_returns_zero_when_selected_source_succeeds(self, monkeypatch):
        class ParserStub:
            def parse_args(self):
                return Namespace(source="vix", ticker=None, refetch_fundamentals=False)

        monkeypatch.setattr(run, "_build_parser", lambda: ParserStub())
        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(run, "_source_handlers", lambda: {"vix": lambda _: (12, [])})

        exit_code = run.main()

        assert exit_code == 0

    def test_run_backfill_source_passes_refetch_flag(self, monkeypatch):
        class ParserStub:
            def parse_args(self):
                return Namespace(
                    source="fundamentals-backfill",
                    ticker="NVDA",
                    refetch_fundamentals=True,
                )

        calls: list[tuple[str | None, bool]] = []

        monkeypatch.setattr(run, "_build_parser", lambda: ParserStub())
        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(
            run,
            "_source_handlers",
            lambda: {"fundamentals-backfill": lambda _: (0, [])},
        )
        monkeypatch.setattr(
            run,
            "_run_fundamentals_backfill",
            lambda ticker, refetch: (calls.append((ticker, refetch)) or (3, [])),
        )

        exit_code = run.main()

        assert exit_code == 0
        assert calls == [("NVDA", True)]

    def test_run_all_source_ignores_refetch_flag_for_backfill(self, monkeypatch):
        class ParserStub:
            def parse_args(self):
                return Namespace(source="all", ticker=None, refetch_fundamentals=True)

        calls: list[bool] = []

        monkeypatch.setattr(run, "_build_parser", lambda: ParserStub())
        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(
            run,
            "_source_handlers",
            lambda: {
                "prices": lambda _: (1, []),
                "vix": lambda _: (1, []),
                "fundamentals": lambda _: (1, []),
                "earnings": lambda _: (1, []),
                "features": lambda _: (1, []),
                "fundamentals-backfill": lambda _: (calls.append(True) or (1, [])),
            },
        )

        exit_code = run.main()

        assert exit_code == 0
        assert calls == []

    def test_run_structured_ingestion_records_attempted_tickers_and_empty_input(self, monkeypatch):
        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(run, "_write_coverage_report", lambda: None)
        monkeypatch.setattr(
            run,
            "_source_handlers",
            lambda: {
                "prices": lambda _: (10, ["NVDA"]),
                "vix": lambda _: (1, []),
                "fundamentals": lambda _: (_ for _ in ()).throw(RuntimeError("boom")),
            },
        )

        result = run.run_structured_ingestion(source="all", active_tickers=["NVDA", "AMD", "MSFT"])
        assert result.attempted_tickers_by_source == {"prices": 3, "vix": 1, "fundamentals": 3}
        assert result.failed_sources == ["fundamentals"]
        assert result.failed_tickers_by_source["prices"] == ["NVDA"]

        empty_result = run.run_structured_ingestion(source="all", active_tickers=[])
        assert empty_result.attempted_tickers_by_source == {"prices": 0, "vix": 1, "fundamentals": 0}

    def test_parser_accepts_fx_source_and_price_period(self):
        args = run._build_parser().parse_args(["--source", "fx", "--price-period", "5y"])
        assert args.source == "fx"
        assert args.price_period == "5y"

    def test_run_structured_ingestion_fx_passes_price_period_and_counts_attempt(self, monkeypatch):
        observed_periods: list[str | None] = []

        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(
            run,
            "ingest_fx",
            lambda *, period=None: observed_periods.append(period) or 42,
        )

        result = run.run_structured_ingestion(source="fx", price_period="5y")

        assert observed_periods == ["5y"]
        assert result.rows_by_source == {"fx": 42}
        assert result.attempted_tickers_by_source == {"fx": 1}
        assert result.failed_sources == []

    def test_source_handlers_include_fx_and_attempt_count_is_one(self):
        handlers = run._source_handlers()
        assert "fx" in handlers
        assert run._attempted_count_for_source("fx", None, ["NVDA", "AMD"]) == 1

    def test_total_earnings_source_failure_marks_failed_sources_for_daily_refresh(self, monkeypatch):
        from app.ingestion.earnings import SOURCE_FAILURE_MARKER
        from app.jobs.daily_refresh import evaluate_refresh_exit_code

        monkeypatch.setattr(run, "seed_universe", lambda: 0)
        monkeypatch.setattr(run, "_write_coverage_report", lambda: None)
        monkeypatch.setattr(
            run,
            "_source_handlers",
            lambda: {
                "prices": lambda _: (100, []),
                "earnings": lambda _: (0, [SOURCE_FAILURE_MARKER]),
            },
        )
        tickers = [f"T{idx}" for idx in range(68)]
        result = run.run_structured_ingestion(source="all", active_tickers=tickers)

        assert "earnings" in result.failed_sources
        exit_code, _, _ = evaluate_refresh_exit_code(
            failed_sources=result.failed_sources,
            failed_tickers_by_source=result.failed_tickers_by_source,
            attempted_tickers_by_source=result.attempted_tickers_by_source,
            max_failed_ratio=0.1,
        )
        assert exit_code == 1
