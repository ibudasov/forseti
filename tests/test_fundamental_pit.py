from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd
from sqlmodel import Session

from app.db.models import Fundamental, FundamentalObservation, SectorTag, Security
from app.db.repository import (
    get_latest_fundamental,
    list_fundamental_observations,
    upsert_fundamental,
    upsert_fundamental_observations,
)
from app.ingestion import prices as prices_module
from app.ingestion import run as run_module
from app.ingestion import vix as vix_module
from app.ingestion.fundamentals import project_latest_fundamental
from app.ingestion.universe import SURVIVORSHIP_CAVEAT
from app.services.fundamental_context import build_fundamental_analysis_request
from app.services.fundamental_pit import (
    ANNUAL_FORM_TYPES,
    effective_filed_at,
    filter_observations_as_of,
    resolve_point_in_time_fundamental,
)
from app.settings import get_settings


def _seed_security(db_engine, ticker: str) -> Security:
    with Session(db_engine) as session:
        security = Security(
            ticker=ticker,
            name=f"{ticker} Corp",
            exchange="NASDAQ",
            sector_tag=SectorTag.ai,
            currency="USD",
        )
        session.add(security)
        session.commit()
        session.refresh(security)
        return security


def _obs(
    security_id: int,
    *,
    metric_name: str,
    value: str,
    period_end: date,
    fiscal_period: str,
    form_type: str,
    filed_at: date | None,
    accession_number: str = "accn-1",
    unit: str = "ratio",
    is_derived: bool = True,
) -> FundamentalObservation:
    return FundamentalObservation(
        security_id=security_id,
        metric_name=metric_name,
        value=Decimal(value),
        unit=unit,
        period_start=date(period_end.year, 1, 1),
        period_end=period_end,
        fiscal_year=period_end.year,
        fiscal_period=fiscal_period,
        form_type=form_type,
        filed_at=filed_at,
        accession_number=accession_number,
        source_concept=f"derived:{metric_name}",
        source_url=f"sec://{accession_number}/{metric_name}",
        is_derived=is_derived,
    )


def test_effective_filed_at_enforces_conservative_lags():
    obs_10k = _obs(
        1,
        metric_name="net_margin",
        value="0.20",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="10-K",
        filed_at=None,
    )
    obs_10ka = _obs(
        1,
        metric_name="net_margin",
        value="0.21",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="10-K/A",
        filed_at=None,
    )
    obs_10q = _obs(
        1,
        metric_name="net_margin",
        value="0.18",
        period_end=date(2026, 3, 31),
        fiscal_period="Q1",
        form_type="10-Q",
        filed_at=None,
    )
    obs_nonstandard_fy = _obs(
        1,
        metric_name="net_margin",
        value="0.19",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="20-F",
        filed_at=None,
    )
    obs_explicit = _obs(
        1,
        metric_name="net_margin",
        value="0.22",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="10-K",
        filed_at=date(2026, 2, 15),
    )

    assert effective_filed_at(obs_10k) == date(2026, 3, 31)
    assert effective_filed_at(obs_10ka) == date(2026, 3, 31)
    assert effective_filed_at(obs_10q) == date(2026, 5, 15)
    assert effective_filed_at(obs_nonstandard_fy) == date(2026, 3, 31)
    assert effective_filed_at(obs_explicit) == date(2026, 2, 15)

    assert filter_observations_as_of([obs_10q], date(2026, 5, 14)) == []
    assert filter_observations_as_of([obs_10q], date(2026, 5, 15)) == [obs_10q]
    assert filter_observations_as_of([obs_10k], date(2026, 3, 30)) == []
    assert filter_observations_as_of([obs_10k], date(2026, 3, 31)) == [obs_10k]


def test_pit_excludes_future_filed_at_across_resolver_repo_and_context(db_engine):
    security = _seed_security(db_engine, "PIT1")
    # Seed un-dated Fundamental row for 2025-12-31 (which used to leak on 2026-01-15!)
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.40"),
            fcf=Decimal("900"),
            debt_to_equity=Decimal("0.30"),
            eps_trend=Decimal("0.50"),
            margins=Decimal("0.25"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.15",
                period_end=date(2025, 9, 30),
                fiscal_period="Q3",
                form_type="10-Q",
                filed_at=date(2025, 11, 1),
                accession_number="q3-2025",
            ),
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.40",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 15),
                accession_number="fy-2025",
            ),
        ],
        engine=db_engine,
    )

    jan_resolved = resolve_point_in_time_fundamental("PIT1", as_of_date=date(2026, 1, 15), engine=db_engine)
    jan_latest = get_latest_fundamental("PIT1", engine=db_engine, as_of_date=date(2026, 1, 15))
    jan_obs = list_fundamental_observations("PIT1", as_of_date=date(2026, 1, 15), engine=db_engine)
    jan_ctx = build_fundamental_analysis_request(
        "PIT1",
        "run-jan",
        as_of=date(2026, 1, 15),
        engine=db_engine,
        retriever=lambda *_args: [],
        snapshot_at=datetime(2026, 1, 15, 23, 59, 59, tzinfo=timezone.utc),
    )

    assert jan_resolved is not None
    assert jan_resolved.as_of_date == date(2025, 9, 30)
    assert jan_resolved.revenue_growth == Decimal("0.15")
    assert jan_latest is not None
    assert jan_latest.as_of_date == date(2025, 9, 30)
    assert jan_latest.revenue_growth == Decimal("0.15")
    assert [obs.accession_number for obs in jan_obs] == ["q3-2025"]
    assert jan_ctx.deterministic_result.as_of_date == date(2025, 9, 30)
    rev_growth_metric = next(
        m
        for m in jan_ctx.deterministic_result.metrics
        if m.metric_id.split(":", 1)[0] == "revenue_growth"
    )
    assert rev_growth_metric.value == Decimal("0.15")

    # Once filed on 2026-02-15, FY 2025-12-31 becomes visible
    feb_latest = get_latest_fundamental("PIT1", engine=db_engine, as_of_date=date(2026, 2, 15))
    assert feb_latest is not None
    assert feb_latest.as_of_date == date(2025, 12, 31)
    assert feb_latest.revenue_growth == Decimal("0.40")


def test_pit_strictly_returns_none_when_only_future_projected_observations_exist(db_engine):
    security = _seed_security(db_engine, "PITNONE")
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.40"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.40",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 15),
                accession_number="fy-future",
            )
        ],
        engine=db_engine,
    )

    # Must NEVER fall back to un-dated Fundamental row when projected observations exist
    assert resolve_point_in_time_fundamental("PITNONE", as_of_date=date(2026, 1, 15), engine=db_engine) is None
    assert get_latest_fundamental("PITNONE", engine=db_engine, as_of_date=date(2026, 1, 15)) is None


def test_pit_null_filed_at_lag_in_db_and_context(db_engine):
    security = _seed_security(db_engine, "PITLAG")
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.22",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=None,
                accession_number="fy-null-filed",
            ),
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.25",
                period_end=date(2026, 3, 31),
                fiscal_period="Q1",
                form_type="10-Q",
                filed_at=None,
                accession_number="q1-null-filed",
            ),
        ],
        engine=db_engine,
    )

    # 10-K 2025-12-31 + 90d = 2026-03-31 -> excluded on 2026-03-30, included on 2026-03-31
    assert get_latest_fundamental("PITLAG", engine=db_engine, as_of_date=date(2026, 3, 30)) is None
    mar31 = get_latest_fundamental("PITLAG", engine=db_engine, as_of_date=date(2026, 3, 31))
    assert mar31 is not None
    assert mar31.margins == Decimal("0.22")

    # 10-Q 2026-03-31 + 45d = 2026-05-15 -> excluded on 2026-05-14, included on 2026-05-15
    may14_ctx = build_fundamental_analysis_request(
        "PITLAG",
        "run-may14",
        as_of=date(2026, 5, 14),
        engine=db_engine,
        retriever=lambda *_args: [],
        snapshot_at=datetime(2026, 5, 14, 23, 59, 59, tzinfo=timezone.utc),
    )
    may14_series = may14_ctx.metric_series[0]
    assert may14_series.quarterly == []
    assert [p.value for p in may14_series.annual] == [Decimal("0.220000")]

    may15_ctx = build_fundamental_analysis_request(
        "PITLAG",
        "run-may15",
        as_of=date(2026, 5, 15),
        engine=db_engine,
        retriever=lambda *_args: [],
        snapshot_at=datetime(2026, 5, 15, 23, 59, 59, tzinfo=timezone.utc),
    )
    may15_series = may15_ctx.metric_series[0]
    assert [p.value for p in may15_series.quarterly] == [Decimal("0.250000")]


def test_post_as_of_amendments_do_not_mask_prior_filings(db_engine):
    security = _seed_security(db_engine, "RESTATE1")
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="100.0000",
                period_end=date(2025, 6, 30),
                fiscal_period="Q2",
                form_type="10-Q",
                filed_at=date(2025, 7, 25),
                accession_number="0001",
                unit="USD",
            ),
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="85.0000",
                period_end=date(2025, 6, 30),
                fiscal_period="Q2",
                form_type="10-Q/A",
                filed_at=date(2025, 9, 10),
                accession_number="0001A",
                unit="USD",
            ),
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.200000",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="0002",
            ),
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.160000",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K/A",
                filed_at=date(2026, 4, 1),
                accession_number="0002A",
            ),
        ],
        engine=db_engine,
    )

    aug_obs = list_fundamental_observations(
        "RESTATE1",
        metric_name="free_cash_flow",
        authoritative_only=True,
        as_of_date=date(2025, 8, 15),
        engine=db_engine,
    )
    assert len(aug_obs) == 1
    assert aug_obs[0].value == Decimal("100.000000")
    assert aug_obs[0].form_type == "10-Q"

    aug_fund = get_latest_fundamental("RESTATE1", engine=db_engine, as_of_date=date(2025, 8, 15))
    assert aug_fund is not None
    assert aug_fund.fcf == Decimal("100.000000")

    mar_fund = get_latest_fundamental("RESTATE1", engine=db_engine, as_of_date=date(2026, 3, 1))
    assert mar_fund is not None
    assert mar_fund.margins == Decimal("0.200000")
    assert mar_fund.fcf == Decimal("85.000000")

    apr_fund = get_latest_fundamental("RESTATE1", engine=db_engine, as_of_date=date(2026, 4, 5))
    assert apr_fund is not None
    assert apr_fund.margins == Decimal("0.160000")


def test_pit_tie_breaks_period_priority_and_handles_staggered_metrics(db_engine):
    security = _seed_security(db_engine, "STAGGER")
    upsert_fundamental_observations(
        [
            # Raw revenue (non-projected) for FY 2026-12-31 must not mask Q1 2026-03-31
            _obs(
                security.id,
                metric_name="revenue",
                value="999.0",
                period_end=date(2026, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 5, 1),
                accession_number="raw-rev",
                unit="USD",
                is_derived=False,
            ),
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.18",
                period_end=date(2025, 12, 31),
                fiscal_period="Q4",
                form_type="10-K",
                filed_at=date(2026, 2, 1),
                accession_number="q4-2025",
            ),
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.22",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="fy-2025",
            ),
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="500.0",
                period_end=date(2025, 9, 30),
                fiscal_period="Q3",
                form_type="10-Q",
                filed_at=date(2025, 11, 1),
                accession_number="q3-fcf",
                unit="USD",
            ),
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="650.0",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 20),
                accession_number="fy-fcf-late",
                unit="USD",
            ),
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.28",
                period_end=date(2026, 3, 31),
                fiscal_period="Q1",
                form_type="10-Q",
                filed_at=date(2026, 5, 1),
                accession_number="q1-2026",
            ),
        ],
        engine=db_engine,
    )

    # On 2026-02-12: FY 2025-12-31 beats Q4 2025-12-31 for revenue_growth_yoy; FCF falls back to Q3
    feb12 = resolve_point_in_time_fundamental("STAGGER", as_of_date=date(2026, 2, 12), engine=db_engine)
    assert feb12 is not None
    assert feb12.as_of_date == date(2025, 12, 31)
    assert feb12.revenue_growth == Decimal("0.220000")
    assert feb12.fcf == Decimal("500.000000")

    # On 2026-05-05: Q1 2026-03-31 projected net_margin is selected (not masked by raw revenue)
    may05 = resolve_point_in_time_fundamental("STAGGER", as_of_date=date(2026, 5, 5), engine=db_engine)
    assert may05 is not None
    assert may05.as_of_date == date(2026, 3, 31)
    assert may05.margins == Decimal("0.280000")
    assert may05.revenue_growth == Decimal("0.220000")
    assert may05.fcf == Decimal("650.000000")


def test_non_projected_observations_do_not_disable_fundamental_fallback(db_engine):
    security = _seed_security(db_engine, "FALLBACK1")
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.30"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="revenue",
                value="1000.0",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 15),
                accession_number="raw-only",
                unit="USD",
                is_derived=False,
            )
        ],
        engine=db_engine,
    )

    resolved = get_latest_fundamental("FALLBACK1", engine=db_engine, as_of_date=date(2026, 1, 15))
    assert resolved is not None
    assert resolved.as_of_date == date(2025, 12, 31)
    assert resolved.revenue_growth == Decimal("0.300000")


def test_partial_observations_backfill_only_unobserved_same_period_metrics(db_engine):
    security = _seed_security(db_engine, "PARTIAL1")
    # Same-period Fundamental row (2025-12-31) and a different future-period Fundamental row (2026-03-31)
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=date(2025, 12, 31),
            revenue_growth=Decimal("0.18"),
            fcf=Decimal("500.00"),
            debt_to_equity=Decimal("0.25"),
            eps_trend=Decimal("1.10"),
            margins=Decimal("0.30"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=date(2026, 3, 31),
            revenue_growth=Decimal("0.99"),
            fcf=Decimal("999.00"),
            debt_to_equity=Decimal("0.01"),
            eps_trend=Decimal("9.99"),
            margins=Decimal("0.99"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="revenue_growth_yoy",
                value="0.18",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="fy-rev",
            ),
            # fcf has a future-filed observation (> 2026-02-15), so it must NOT be backfilled
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="777.0",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 3, 1),
                accession_number="fy-fcf-future",
                unit="USD",
            ),
        ],
        engine=db_engine,
    )

    resolved = get_latest_fundamental("PARTIAL1", engine=db_engine, as_of_date=date(2026, 2, 15))
    assert resolved is not None
    assert resolved.as_of_date == date(2025, 12, 31)
    assert resolved.revenue_growth == Decimal("0.180000")
    assert resolved.fcf is None
    assert resolved.debt_to_equity == Decimal("0.250000")
    assert resolved.eps_trend == Decimal("1.100000")
    assert resolved.margins == Decimal("0.300000")

    # Different-period Fundamental row (2026-03-31) must NOT backfill when 2026-03-31 has no match
    security_diff = _seed_security(db_engine, "PARTIAL2")
    upsert_fundamental(
        Fundamental(
            security_id=security_diff.id,
            as_of_date=date(2026, 3, 31),
            fcf=Decimal("888.00"),
            raw_payload={},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            _obs(
                security_diff.id,
                metric_name="revenue_growth_yoy",
                value="0.20",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2026, 2, 10),
                accession_number="p2-rev",
            )
        ],
        engine=db_engine,
    )
    resolved_diff = get_latest_fundamental("PARTIAL2", engine=db_engine, as_of_date=date(2026, 2, 15))
    assert resolved_diff is not None
    assert resolved_diff.as_of_date == date(2025, 12, 31)
    assert resolved_diff.fcf is None


def test_project_latest_fundamental_respects_as_of_date():
    observations = [
        _obs(
            1,
            metric_name="net_margin",
            value="0.18",
            period_end=date(2024, 12, 31),
            fiscal_period="FY",
            form_type="10-K",
            filed_at=date(2025, 2, 10),
            accession_number="2024-fy",
        ),
        _obs(
            1,
            metric_name="net_margin",
            value="0.24",
            period_end=date(2025, 12, 31),
            fiscal_period="FY",
            form_type="10-K",
            filed_at=date(2026, 2, 15),
            accession_number="2025-fy",
        ),
    ]

    jan_proj = project_latest_fundamental(1, {}, observations, as_of_date=date(2026, 1, 15))
    feb_proj = project_latest_fundamental(1, {}, observations, as_of_date=date(2026, 2, 15))

    assert jan_proj is not None
    assert jan_proj.as_of_date == date(2024, 12, 31)
    assert jan_proj.margins == Decimal("0.18")
    assert feb_proj is not None
    assert feb_proj.as_of_date == date(2025, 12, 31)
    assert feb_proj.margins == Decimal("0.24")


def test_configurable_ingest_price_period_and_survivorship_caveat(db_engine, monkeypatch, tmp_path):
    security = _seed_security(db_engine, "NVDA")
    download_calls: list[tuple[str, str]] = []
    sample_frame = pd.DataFrame(
        [[100.0, 102.0, 99.0, 101.0, 1000]],
        index=pd.to_datetime(["2026-01-02"]),
        columns=["Open", "High", "Low", "Close", "Volume"],
    )

    def fake_download(ticker, *, period, interval, auto_adjust, progress):
        del interval, auto_adjust, progress
        download_calls.append((ticker, period))
        return sample_frame

    monkeypatch.setattr(prices_module.yf, "download", fake_download)
    monkeypatch.setattr(vix_module.yf, "download", fake_download)
    monkeypatch.setenv("INGEST_PRICE_PERIOD", "5y")
    report_path = tmp_path / "coverage.json"
    monkeypatch.setenv("INGEST_REPORT_PATH", str(report_path))
    get_settings.cache_clear()
    try:
        prices_module.ingest_prices(engine=db_engine, ticker=security.ticker)
        vix_module.ingest_vix(engine=db_engine)
        assert ("NVDA", "5y") in download_calls
        assert ("^VIX", "5y") in download_calls

        download_calls.clear()
        monkeypatch.setattr(run_module, "seed_universe", lambda: 0)
        monkeypatch.setattr(run_module, "build_coverage_report", lambda: ())
        monkeypatch.setattr(
            run_module,
            "_source_handlers",
            lambda: {
                "prices": run_module._run_prices,
                "vix": run_module._run_vix,
            },
        )
        monkeypatch.setattr(prices_module, "ingest_prices", lambda **kw: _record_and_return(download_calls, "prices", kw))
        monkeypatch.setattr(vix_module, "ingest_vix", lambda **kw: _record_and_return_int(download_calls, "vix", kw))
        monkeypatch.setattr(run_module, "ingest_prices", prices_module.ingest_prices)
        monkeypatch.setattr(run_module, "ingest_vix", vix_module.ingest_vix)

        result = run_module.run_structured_ingestion(source="all", price_period="10y")
        assert ("prices", "10y") in download_calls
        assert ("vix", "10y") in download_calls
        assert result.survivorship_caveat == SURVIVORSHIP_CAVEAT
        assert "survivorship" in SURVIVORSHIP_CAVEAT.lower()
        assert "delisted" in SURVIVORSHIP_CAVEAT.lower()
        assert Path(report_path).exists()
        report_json = json.loads(Path(report_path).read_text(encoding="utf-8"))
        assert report_json["survivorship_caveat"] == SURVIVORSHIP_CAVEAT
    finally:
        get_settings.cache_clear()


def _record_and_return(calls: list[tuple[str, str]], label: str, kw: dict) -> tuple[int, list[str]]:
    calls.append((label, str(kw.get("period"))))
    return 1, []


def _record_and_return_int(calls: list[tuple[str, str]], label: str, kw: dict) -> int:
    calls.append((label, str(kw.get("period"))))
    return 1


def test_annual_form_types_and_effective_filed_at_include_20f_and_20fa():
    assert {"20-F", "20-F/A"} <= ANNUAL_FORM_TYPES

    obs_20f = _obs(
        1,
        metric_name="net_margin",
        value="0.21",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="20-F",
        filed_at=None,
    )
    obs_20fa = _obs(
        1,
        metric_name="net_margin",
        value="0.23",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="20-F/A",
        filed_at=None,
    )

    assert effective_filed_at(obs_20f) == date(2026, 3, 31)
    assert effective_filed_at(obs_20fa) == date(2026, 3, 31)
    assert filter_observations_as_of([obs_20f, obs_20fa], date(2026, 3, 30)) == []
    assert filter_observations_as_of([obs_20f, obs_20fa], date(2026, 3, 31)) == [obs_20f, obs_20fa]


def test_pit_20f_null_filed_at_lag_and_20fa_amendment_precedence(db_engine):
    security = _seed_security(db_engine, "NBIS20F")
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.18",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="20-F",
                filed_at=None,
                accession_number="0001-20f",
            ),
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.24",
                period_end=date(2025, 12, 31),
                fiscal_period="FY",
                form_type="20-F/A",
                filed_at=date(2026, 4, 15),
                accession_number="0002-20fa",
            ),
        ],
        engine=db_engine,
    )

    # 20-F with filed_at=None uses 90-day lag (2025-12-31 -> 2026-03-31)
    assert resolve_point_in_time_fundamental("NBIS20F", as_of_date=date(2026, 3, 30), engine=db_engine) is None

    mar31 = resolve_point_in_time_fundamental("NBIS20F", as_of_date=date(2026, 3, 31), engine=db_engine)
    assert mar31 is not None
    assert mar31.margins == Decimal("0.180000")

    # Before 20-F/A filed_at (2026-04-15), 20-F remains authoritative; on/after 2026-04-15, 20-F/A wins
    apr14 = get_latest_fundamental("NBIS20F", engine=db_engine, as_of_date=date(2026, 4, 14))
    assert apr14 is not None
    assert apr14.margins == Decimal("0.180000")

    apr15 = get_latest_fundamental("NBIS20F", engine=db_engine, as_of_date=date(2026, 4, 15))
    assert apr15 is not None
    assert apr15.margins == Decimal("0.240000")
    apr15_obs = list_fundamental_observations(
        "NBIS20F", metric_name="net_margin", authoritative_only=True, as_of_date=date(2026, 4, 15), engine=db_engine
    )
    assert [obs.form_type for obs in apr15_obs] == ["20-F/A"]


def test_build_fundamental_history_handles_none_filed_at_same_period(db_engine):
    from app.services.fundamental_history import _sorted_history, build_fundamental_history

    security = _seed_security(db_engine, "HISTNONE")
    obs_null = _obs(
        security.id,
        metric_name="net_margin",
        value="0.18",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="10-K",
        filed_at=None,
        accession_number="accn-null-filed",
    )
    obs_dated = _obs(
        security.id,
        metric_name="net_margin",
        value="0.20",
        period_end=date(2025, 12, 31),
        fiscal_period="FY",
        form_type="10-K/A",
        filed_at=date(2026, 3, 1),
        accession_number="accn-dated",
    )
    ordered = _sorted_history([obs_dated, obs_null], fiscal_periods={"FY"})
    assert [obs.accession_number for obs in ordered] == ["accn-null-filed", "accn-dated"]

    upsert_fundamental_observations([obs_null, obs_dated], engine=db_engine)
    snapshot = build_fundamental_history("HISTNONE", engine=db_engine, metric_names=["net_margin"])
    assert len(snapshot.series) == 1
    assert len(snapshot.series[0].annual) == 1


def test_precomputed_pit_and_bar_slices_match_dynamic_projection_bit_for_bit(db_engine):
    from dataclasses import replace as dc_replace
    from app.db.models import PriceBar
    from app.db.repository import upsert_price_bars
    from app.services.backtest.data_loader import (
        bars_up_to,
        load_backtest_dataset,
        resolve_fundamental_as_of,
        resolve_technical_feature,
    )

    security = _seed_security(db_engine, "PITFAST")
    bars = [
        PriceBar(
            security_id=security.id,
            bar_date=date(2025, 1, 1) + pd.Timedelta(days=offset).to_pytimedelta(),
            open=Decimal("100.00") + Decimal(offset % 7),
            high=Decimal("103.00") + Decimal(offset % 7),
            low=Decimal("98.00") + Decimal(offset % 7),
            close=Decimal("101.00") + Decimal(offset % 9),
            volume=100_000 + (offset * 250),
        )
        for offset in range(230)
    ]
    upsert_price_bars(bars, engine=db_engine)
    upsert_fundamental_observations(
        [
            _obs(
                security.id,
                metric_name="net_margin",
                value="0.15",
                period_end=date(2024, 12, 31),
                fiscal_period="FY",
                form_type="10-K",
                filed_at=date(2025, 2, 15),
                accession_number="accn-fy24",
            ),
            _obs(
                security.id,
                metric_name="free_cash_flow",
                value="500",
                period_end=date(2025, 3, 31),
                fiscal_period="Q1",
                form_type="10-Q",
                filed_at=None,
                accession_number="accn-q125",
            ),
        ],
        engine=db_engine,
    )

    dataset = load_backtest_dataset(
        start_date=date(2025, 1, 1),
        as_of_date=date(2025, 8, 25),
        ticker="PITFAST",
        engine=db_engine,
    )
    fast_data = dataset.tickers["PITFAST"]
    assert fast_data.pit_precomputed is True
    assert len(fast_data.pit_breakpoint_dates) == 2

    unprecomputed_data = dc_replace(
        fast_data,
        bar_closes=(),
        bar_volumes=(),
        pit_breakpoint_dates=(),
        pit_projected_fundamentals=(),
        pit_precomputed=False,
    )

    def _dump(row):
        return None if row is None else row.model_dump(exclude={"created_at", "updated_at"})

    for session_date in dataset.sessions:
        assert _dump(resolve_fundamental_as_of(fast_data, session_date)) == _dump(
            resolve_fundamental_as_of(unprecomputed_data, session_date)
        )
        window = bars_up_to(fast_data, session_date)
        assert _dump(resolve_technical_feature(fast_data, window, session_date)) == _dump(
            resolve_technical_feature(unprecomputed_data, window, session_date)
        )
