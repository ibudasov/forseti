from __future__ import annotations

import json
from copy import deepcopy
from datetime import date
from decimal import Decimal
from pathlib import Path

from app.ingestion.fundamentals import (
    MONETARY_UNIT_TAGS_BY_METRIC,
    EdgarClient,
    normalize_fundamental_observations,
    project_latest_fundamental,
    summarize_observation_coverage,
    to_fundamental,
)


def _load_sample_payload() -> dict:
    fixture_path = Path(__file__).parent.parent / "fixtures" / "edgar_companyfacts_sample.json"
    with open(fixture_path, "r", encoding="utf-8") as file:
        return json.load(file)


def _quarterly_payload() -> dict:
    return {
        "cik": "1234567890",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 100,
                                "form": "10-Q",
                                "fp": "Q1",
                                "fy": 2024,
                                "filed": "2024-04-25",
                                "accn": "0001",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-06-30",
                                "val": 250,
                                "form": "10-Q",
                                "fp": "Q2",
                                "fy": 2024,
                                "filed": "2024-07-25",
                                "accn": "0002",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-09-30",
                                "val": 390,
                                "form": "10-Q",
                                "fp": "Q3",
                                "fy": 2024,
                                "filed": "2024-10-25",
                                "accn": "0003",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 560,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-03-31",
                                "val": 130,
                                "form": "10-Q",
                                "fp": "Q1",
                                "fy": 2025,
                                "filed": "2025-04-20",
                                "accn": "1001",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-06-30",
                                "val": 300,
                                "form": "10-Q",
                                "fp": "Q2",
                                "fy": 2025,
                                "filed": "2025-07-20",
                                "accn": "1002",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-09-30",
                                "val": 480,
                                "form": "10-Q",
                                "fp": "Q3",
                                "fy": 2025,
                                "filed": "2025-10-20",
                                "accn": "1003",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "val": 690,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 20,
                                "form": "10-Q",
                                "fp": "Q1",
                                "fy": 2024,
                                "filed": "2024-04-25",
                                "accn": "0001",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-06-30",
                                "val": 55,
                                "form": "10-Q",
                                "fp": "Q2",
                                "fy": 2024,
                                "filed": "2024-07-25",
                                "accn": "0002",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-09-30",
                                "val": 90,
                                "form": "10-Q",
                                "fp": "Q3",
                                "fy": 2024,
                                "filed": "2024-10-25",
                                "accn": "0003",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 120,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-03-31",
                                "val": 35,
                                "form": "10-Q",
                                "fp": "Q1",
                                "fy": 2025,
                                "filed": "2025-04-20",
                                "accn": "1001",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-06-30",
                                "val": 80,
                                "form": "10-Q",
                                "fp": "Q2",
                                "fy": 2025,
                                "filed": "2025-07-20",
                                "accn": "1002",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-09-30",
                                "val": 135,
                                "form": "10-Q",
                                "fp": "Q3",
                                "fy": 2025,
                                "filed": "2025-10-20",
                                "accn": "1003",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "val": 190,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 200,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "val": 260,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 50,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "start": "2025-01-01",
                                "end": "2025-12-31",
                                "val": 70,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 300,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "end": "2025-12-31",
                                "val": 320,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "LongTermDebtNoncurrent": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 80,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "end": "2025-12-31",
                                "val": 100,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "DebtCurrent": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 20,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "end": "2025-12-31",
                                "val": 30,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "end": "2024-12-31",
                                "val": 1.2,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2024,
                                "filed": "2025-02-10",
                                "accn": "0004",
                            },
                            {
                                "end": "2025-12-31",
                                "val": 1.6,
                                "form": "10-K",
                                "fp": "FY",
                                "fy": 2025,
                                "filed": "2026-02-10",
                                "accn": "1004",
                            },
                        ]
                    }
                },
            }
        },
    }


class TestFundamentalMapping:
    def test_to_fundamental_derives_metrics_from_payload(self):
        payload = _load_sample_payload()

        result = to_fundamental(11, payload)

        assert result.security_id == 11
        assert result.as_of_date == date(2024, 12, 31)
        assert result.revenue_growth == Decimal("0.2")
        assert result.fcf == Decimal("300")
        assert result.debt_to_equity == Decimal("0.5")
        assert result.eps_trend == Decimal("0.5")
        assert result.margins == Decimal("0.2")
        assert result.raw_payload == payload

    def test_to_fundamental_uses_revenue_fallback_tags(self):
        payload = _load_sample_payload()
        us_gaap = payload["facts"]["us-gaap"]
        us_gaap.pop("Revenues")
        us_gaap["SalesRevenueNet"] = {
            "units": {
                "USD": [
                    {"end": "2023-12-31", "val": 900, "form": "10-K", "fp": "FY"},
                    {"end": "2024-12-31", "val": 990, "form": "10-K", "fp": "FY"},
                ]
            }
        }

        result = to_fundamental(13, payload)

        assert result.as_of_date == date(2024, 12, 31)
        assert result.revenue_growth == Decimal("0.1")

    def test_to_fundamental_uses_liabilities_fallback_for_debt_ratio(self):
        payload = _load_sample_payload()
        us_gaap = payload["facts"]["us-gaap"]
        us_gaap.pop("LongTermDebtNoncurrent")
        us_gaap.pop("DebtCurrent")

        result = to_fundamental(17, payload)

        assert result.debt_to_equity == Decimal("1.285714285714285714285714286")

    def test_to_fundamental_returns_none_for_missing_optional_metrics(self):
        payload = _load_sample_payload()
        stripped_payload = deepcopy(payload)
        us_gaap = stripped_payload["facts"]["us-gaap"]
        us_gaap.pop("NetCashProvidedByUsedInOperatingActivities")
        us_gaap.pop("PaymentsToAcquirePropertyPlantAndEquipment")
        us_gaap.pop("EarningsPerShareDiluted")
        us_gaap.pop("NetIncomeLoss")
        us_gaap["Revenues"]["units"]["USD"] = [
            {"end": "2024-12-31", "val": 1200, "form": "10-K", "fp": "FY"}
        ]

        result = to_fundamental(21, stripped_payload)

        assert result.revenue_growth is None
        assert result.fcf is None
        assert result.eps_trend is None
        assert result.margins is None

    def test_to_fundamental_projects_only_metrics_from_latest_annual_period(self):
        payload = _load_sample_payload()
        payload["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"] = [
            {"end": "2023-12-31", "val": 400, "form": "10-K", "fp": "FY"},
        ]

        result = to_fundamental(22, payload)

        assert result.as_of_date == date(2024, 12, 31)
        assert result.fcf is None

    def test_to_fundamental_keeps_latest_snapshot_without_revenue_row(self):
        payload = _load_sample_payload()
        payload["facts"]["us-gaap"].pop("Revenues")

        result = to_fundamental(23, payload)

        assert result is not None
        assert result.as_of_date == date(2024, 12, 31)
        assert result.fcf == Decimal("300")


class TestObservationNormalization:
    def test_normalize_fundamental_observations_derives_standalone_quarters_and_provenance(self):
        observations = normalize_fundamental_observations(11, _quarterly_payload())

        revenue_observations = {
            (observation.fiscal_year, observation.fiscal_period): observation
            for observation in observations
            if observation.metric_name == "revenue"
        }

        assert revenue_observations[(2025, "Q1")].value == Decimal("130")
        assert revenue_observations[(2025, "Q2")].value == Decimal("170")
        assert revenue_observations[(2025, "Q3")].value == Decimal("180")
        assert revenue_observations[(2025, "Q4")].value == Decimal("210")
        assert revenue_observations[(2025, "Q2")].is_derived is True
        assert "derived from" in revenue_observations[(2025, "Q2")].derivation
        assert revenue_observations[(2025, "Q1")].source_concept == (
            "RevenueFromContractWithCustomerExcludingAssessedTax"
        )

    def test_normalize_fundamental_observations_prefers_amended_filings(self):
        payload = _quarterly_payload()
        revenue_rows = payload["facts"]["us-gaap"]["RevenueFromContractWithCustomerExcludingAssessedTax"]["units"]["USD"]
        revenue_rows.append(
            {
                "start": "2025-01-01",
                "end": "2025-06-30",
                "val": 310,
                "form": "10-Q/A",
                "fp": "Q2",
                "fy": 2025,
                "filed": "2025-08-01",
                "accn": "1002A",
            }
        )

        observations = normalize_fundamental_observations(11, payload)
        revenue_observations = {
            (observation.fiscal_year, observation.fiscal_period): observation
            for observation in observations
            if observation.metric_name == "revenue"
        }

        assert revenue_observations[(2025, "Q2")].value == Decimal("180")
        assert revenue_observations[(2025, "Q2")].accession_number == "1002A"

    def test_normalize_fundamental_observations_avoids_overlapping_debt_double_count(self):
        payload = _quarterly_payload()
        payload["facts"]["us-gaap"]["LongTermDebt"] = {
            "units": {
                "USD": [
                    {
                        "end": "2025-12-31",
                        "val": 100,
                        "form": "10-K",
                        "fp": "FY",
                        "fy": 2025,
                        "filed": "2026-02-10",
                        "accn": "1004",
                    }
                ]
            }
        }

        observations = normalize_fundamental_observations(11, payload)
        debt_observation = next(
            observation
            for observation in observations
            if observation.metric_name == "total_debt"
            and observation.fiscal_year == 2025
            and observation.fiscal_period == "FY"
        )

        assert debt_observation.value == Decimal("130")

    def test_summarize_observation_coverage_reports_latest_periods(self):
        observations = normalize_fundamental_observations(11, _quarterly_payload())

        coverage = summarize_observation_coverage("TEST", observations)

        assert coverage.latest_annual_period == date(2025, 12, 31)
        assert coverage.latest_quarterly_period == date(2025, 12, 31)
        assert coverage.annual_period_count == 2
        assert coverage.quarterly_period_count == 8
        assert coverage.missing_metrics == ()

    def test_comparative_10k_rows_derive_latest_annual_revenue_growth_and_eps_trend(self):
        """SEC 10-K filings tag comparative prior-year rows with the filing's `fy`."""
        payload = {
            "cik": "0001321655",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2023-01-01",
                                    "end": "2023-12-31",
                                    "val": 2000,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 2500,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 3500,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                                # Footnote Q4 row in the same 10-K must not beat the full-year row.
                                {
                                    "start": "2025-10-01",
                                    "end": "2025-12-31",
                                    "val": 1000,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                            ]
                        }
                    },
                    "EarningsPerShareDiluted": {
                        "units": {
                            "USD/shares": [
                                {
                                    "start": "2023-01-01",
                                    "end": "2023-12-31",
                                    "val": 0.09,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 0.19,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 0.64,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-17",
                                    "accn": "0001321655-26-000011",
                                },
                            ]
                        }
                    },
                }
            },
        }

        observations = normalize_fundamental_observations(42, payload)
        revenue_growth = {
            obs.period_end: obs
            for obs in observations
            if obs.metric_name == "revenue_growth_yoy" and obs.fiscal_period == "FY"
        }
        eps_delta = {
            obs.period_end: obs
            for obs in observations
            if obs.metric_name == "diluted_eps_growth_delta" and obs.fiscal_period == "FY"
        }

        assert revenue_growth[date(2024, 12, 31)].value == Decimal("0.25")
        assert revenue_growth[date(2024, 12, 31)].fiscal_year == 2024
        assert revenue_growth[date(2025, 12, 31)].value == Decimal("0.4")
        assert revenue_growth[date(2025, 12, 31)].fiscal_year == 2025

        assert eps_delta[date(2024, 12, 31)].value == Decimal("0.10")
        assert eps_delta[date(2024, 12, 31)].fiscal_year == 2024
        assert eps_delta[date(2025, 12, 31)].value == Decimal("0.45")
        assert eps_delta[date(2025, 12, 31)].fiscal_year == 2025

        fundamental = to_fundamental(42, payload)
        assert fundamental is not None
        assert fundamental.as_of_date == date(2025, 12, 31)
        assert fundamental.revenue_growth == Decimal("0.4")
        assert fundamental.eps_trend == Decimal("0.45")

    def test_comparative_10q_rows_preserve_non_calendar_fiscal_year(self):
        """Comparative prior-year 10-Q rows shift by 1 fiscal year without breaking non-calendar FYs."""
        payload = {
            "cik": "0000789019",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-07-01",
                                    "end": "2024-09-30",
                                    "val": 100,
                                    "form": "10-Q",
                                    "fp": "Q1",
                                    "fy": 2026,
                                    "filed": "2025-10-30",
                                    "accn": "0000789019-25-000099",
                                },
                                {
                                    "start": "2025-07-01",
                                    "end": "2025-09-30",
                                    "val": 120,
                                    "form": "10-Q",
                                    "fp": "Q1",
                                    "fy": 2026,
                                    "filed": "2025-10-30",
                                    "accn": "0000789019-25-000099",
                                },
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(7, payload)
        growth = [obs for obs in observations if obs.metric_name == "revenue_growth_yoy"]
        assert len(growth) == 1
        assert growth[0].period_end == date(2025, 9, 30)
        assert growth[0].fiscal_period == "Q1"
        assert growth[0].fiscal_year == 2026
        assert growth[0].value == Decimal("0.2")


def test_edgar_client_uses_configured_user_agent():
    client = EdgarClient("Forseti/0.1 (gazer-flair9o@icloud.com)")

    assert client._http_client.headers["User-Agent"] == (
        "Forseti/0.1 (gazer-flair9o@icloud.com)"
    )
    client._http_client.close()


def test_edgar_client_retries_429_and_503_with_backoff():
    import httpx

    sleeps: list[float] = []
    attempts = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"})
        if attempts["count"] == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"facts": {"us-gaap": {}}})

    client = EdgarClient(
        "Forseti/0.1 (test@example.com)",
        request_delay_seconds=0.0,
        max_retries=3,
        backoff_base_seconds=0.25,
        sleep_fn=sleeps.append,
    )
    client._http_client.close()
    client._http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    try:
        payload = client.fetch_company_facts("0001045810")
        assert payload == {"facts": {"us-gaap": {}}}
        assert attempts["count"] == 3
        assert sleeps == [1.5, 0.5]
    finally:
        client.close()


class TestExpandedGaapAndQuarterlyHardening:
    def test_monetary_unit_tags_by_metric_exports_expected_contract(self):
        assert set(MONETARY_UNIT_TAGS_BY_METRIC.keys()) == {
            "fcf",
            "revenue_growth",
            "debt_to_equity",
            "eps_trend",
            "margins",
        }
        for key, tags in MONETARY_UNIT_TAGS_BY_METRIC.items():
            assert isinstance(tags, tuple), key
            assert all(isinstance(tag, str) for tag in tags), key
        assert "RegulatedAndUnregulatedOperatingRevenue" in MONETARY_UNIT_TAGS_BY_METRIC["revenue_growth"]
        assert "PaymentsToAcquireProductiveAssets" in MONETARY_UNIT_TAGS_BY_METRIC["fcf"]
        assert (
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
            in MONETARY_UNIT_TAGS_BY_METRIC["debt_to_equity"]
        )
        assert "LongTermDebtAndCapitalLeaseObligations" in MONETARY_UNIT_TAGS_BY_METRIC["debt_to_equity"]

    def test_expanded_utility_capex_nci_and_lease_debt_tags_map_cleanly(self):
        payload = {
            "cik": "0000753308",
            "facts": {
                "us-gaap": {
                    "RegulatedAndUnregulatedOperatingRevenue": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 2000,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2024,
                                    "filed": "2025-02-15",
                                    "accn": "0001",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 2400,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                },
                            ]
                        }
                    },
                    "NetIncomeLoss": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 480,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "NetCashProvidedByUsedInOperatingActivities": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 900,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "PaymentsToAcquireProductiveAssets": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 300,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2025-12-31",
                                    "val": 1000,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "LongTermDebtAndCapitalLeaseObligations": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2025-12-31",
                                    "val": 400,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "LongTermDebtAndCapitalLeaseObligationsCurrent": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2025-12-31",
                                    "val": 100,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                }
            },
        }

        fundamental = to_fundamental(99, payload)

        assert fundamental is not None
        assert fundamental.as_of_date == date(2025, 12, 31)
        assert fundamental.revenue_growth == Decimal("0.2")
        assert fundamental.margins == Decimal("0.2")
        assert fundamental.fcf == Decimal("600")
        assert fundamental.debt_to_equity == Decimal("0.5")

    def test_primary_stockholders_equity_beats_nci_tag_in_same_filing(self):
        payload = _load_sample_payload()
        payload["facts"]["us-gaap"]["StockholdersEquity"]["units"]["USD"] = [
            {"end": "2024-12-31", "val": 700, "form": "10-K", "fp": "FY", "fy": 2024, "filed": "2025-02-10", "accn": "A1"}
        ]
        payload["facts"]["us-gaap"]["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"] = {
            "units": {
                "USD": [
                    {
                        "end": "2024-12-31",
                        "val": 999,
                        "form": "10-K",
                        "fp": "FY",
                        "fy": 2024,
                        "filed": "2025-02-10",
                        "accn": "A1",
                    }
                ]
            }
        }

        observations = normalize_fundamental_observations(15, payload)
        equity = next(obs for obs in observations if obs.metric_name == "stockholders_equity")

        assert equity.value == Decimal("700")
        assert equity.source_concept == "StockholdersEquity"

    def test_project_latest_fundamental_falls_back_to_10q_when_no_annual_exists(self):
        payload = {
            "cik": "0001900001",
            "facts": {
                "us-gaap": {
                    "RevenueFromContractWithCustomerIncludingAssessedTax": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-04-01",
                                    "end": "2024-06-30",
                                    "val": 100,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2024,
                                    "filed": "2024-08-05",
                                    "accn": "0001",
                                },
                                {
                                    "start": "2025-04-01",
                                    "end": "2025-06-30",
                                    "val": 150,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-05",
                                    "accn": "0002",
                                },
                            ]
                        }
                    },
                    "NetIncomeLoss": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-04-01",
                                    "end": "2025-06-30",
                                    "val": 30,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-05",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "StockholdersEquity": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2025-06-30",
                                    "val": 200,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-05",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                    "ShortTermBorrowings": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2025-06-30",
                                    "val": 50,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-05",
                                    "accn": "0002",
                                }
                            ]
                        }
                    },
                }
            },
        }

        observations = normalize_fundamental_observations(55, payload)
        projected = project_latest_fundamental(55, payload, observations)

        assert projected is not None
        assert projected.as_of_date == date(2025, 6, 30)
        assert projected.revenue_growth == Decimal("0.5")
        assert projected.margins == Decimal("0.2")
        assert projected.debt_to_equity == Decimal("0.25")

    def test_standalone_quarterly_facts_are_not_subtracted_as_ytd(self):
        payload = {
            "cik": "0001900002",
            "facts": {
                "us-gaap": {
                    "SalesRevenueServicesNet": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-03-31",
                                    "val": 100,
                                    "form": "10-Q",
                                    "fp": "Q1",
                                    "fy": 2025,
                                    "filed": "2025-05-01",
                                    "accn": "Q1",
                                },
                                {
                                    "start": "2025-04-01",
                                    "end": "2025-06-30",
                                    "val": 120,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-01",
                                    "accn": "Q2",
                                },
                                {
                                    "start": "2025-07-01",
                                    "end": "2025-09-30",
                                    "val": 140,
                                    "form": "10-Q",
                                    "fp": "Q3",
                                    "fy": 2025,
                                    "filed": "2025-11-01",
                                    "accn": "Q3",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 520,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-15",
                                    "accn": "FY",
                                },
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(77, payload)
        rev_by_period = {
            obs.fiscal_period: obs
            for obs in observations
            if obs.metric_name == "revenue"
        }

        assert rev_by_period["Q1"].value == Decimal("100")
        assert rev_by_period["Q2"].value == Decimal("120")
        assert rev_by_period["Q2"].is_derived is False
        assert rev_by_period["Q3"].value == Decimal("140")
        assert rev_by_period["Q3"].is_derived is False
        assert rev_by_period["Q4"].value == Decimal("160")
        assert rev_by_period["Q4"].is_derived is True

    def test_misaligned_standalone_q2_and_ytd_q3_does_not_subtract_q3_minus_q2(self):
        payload = {
            "cik": "0001900003",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-04-01",
                                    "end": "2025-06-30",
                                    "val": 120,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-01",
                                    "accn": "Q2",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-09-30",
                                    "val": 360,
                                    "form": "10-Q",
                                    "fp": "Q3",
                                    "fy": 2025,
                                    "filed": "2025-11-01",
                                    "accn": "Q3",
                                },
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(88, payload)
        rev_by_period = {
            obs.fiscal_period: obs
            for obs in observations
            if obs.metric_name == "revenue"
        }

        assert set(rev_by_period.keys()) == {"Q2"}
        assert rev_by_period["Q2"].value == Decimal("120")

    def test_q2_both_standalone_and_ytd_preserves_standalone_when_q1_missing(self):
        payload = {
            "cik": "0001900004",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-04-01",
                                    "end": "2025-06-30",
                                    "val": 120,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-01",
                                    "accn": "Q2",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-06-30",
                                    "val": 220,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-01",
                                    "accn": "Q2",
                                },
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(89, payload)
        rev_by_period = {
            obs.fiscal_period: obs
            for obs in observations
            if obs.metric_name == "revenue"
        }

        assert set(rev_by_period.keys()) == {"Q2"}
        assert rev_by_period["Q2"].value == Decimal("120")
        assert rev_by_period["Q2"].is_derived is False

    def test_mixed_ytd_q2_and_standalone_q3_derives_q4_from_derived_q2(self):
        payload = {
            "cik": "0001900005",
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-03-31",
                                    "val": 100,
                                    "form": "10-Q",
                                    "fp": "Q1",
                                    "fy": 2025,
                                    "filed": "2025-05-01",
                                    "accn": "Q1",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-06-30",
                                    "val": 220,
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "fy": 2025,
                                    "filed": "2025-08-01",
                                    "accn": "Q2",
                                },
                                {
                                    "start": "2025-07-01",
                                    "end": "2025-09-30",
                                    "val": 140,
                                    "form": "10-Q",
                                    "fp": "Q3",
                                    "fy": 2025,
                                    "filed": "2025-11-01",
                                    "accn": "Q3",
                                },
                                {
                                    "start": "2025-01-01",
                                    "end": "2025-12-31",
                                    "val": 500,
                                    "form": "10-K",
                                    "fp": "FY",
                                    "fy": 2025,
                                    "filed": "2026-02-01",
                                    "accn": "FY",
                                },
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(90, payload)
        rev_by_period = {
            obs.fiscal_period: obs
            for obs in observations
            if obs.metric_name == "revenue"
        }

        assert rev_by_period["Q1"].value == Decimal("100")
        assert rev_by_period["Q2"].value == Decimal("120")
        assert rev_by_period["Q3"].value == Decimal("140")
        assert rev_by_period["Q4"].value == Decimal("140")
        assert rev_by_period["Q4"].is_derived is True

    def test_20f_us_gaap_extracts_and_derives_metrics(self):
        payload = _load_sample_payload()
        for concept in payload["facts"]["us-gaap"].values():
            for rows in concept["units"].values():
                for row in rows:
                    row["form"] = "20-F"

        observations = normalize_fundamental_observations(201, payload)
        projected = project_latest_fundamental(201, payload, observations)
        coverage = summarize_observation_coverage("NBIS", observations)

        assert projected is not None
        assert projected.as_of_date == date(2024, 12, 31)
        assert projected.revenue_growth == Decimal("0.2")
        assert projected.fcf == Decimal("300")
        assert projected.debt_to_equity == Decimal("0.5")
        assert projected.eps_trend == Decimal("0.5")
        assert projected.margins == Decimal("0.2")
        assert coverage.latest_annual_period == date(2024, 12, 31)
        assert coverage.annual_period_count == 2
        assert coverage.missing_metrics == ()

    def test_20fa_amendment_takes_precedence_over_original_20f(self):
        payload = _load_sample_payload()
        us_gaap = payload["facts"]["us-gaap"]
        for concept in us_gaap.values():
            for rows in concept["units"].values():
                for row in rows:
                    row["form"] = "20-F"
                    row["filed"] = "2025-02-15"
                    row["accn"] = "0001-20f"

        us_gaap["NetIncomeLoss"]["units"]["USD"].append(
            {
                "start": "2024-01-01",
                "end": "2024-12-31",
                "val": 360,
                "form": "20-F/A",
                "fp": "FY",
                "fy": 2024,
                "filed": "2025-04-01",
                "accn": "0002-20fa",
            }
        )

        observations = normalize_fundamental_observations(202, payload)
        projected = project_latest_fundamental(202, payload, observations)
        direct = to_fundamental(202, payload)

        assert projected is not None
        assert direct is not None
        assert projected.margins == Decimal("0.3")
        assert direct.margins == Decimal("0.3")
        fy2024_margins = [
            obs for obs in observations if obs.metric_name == "net_margin" and obs.period_end == date(2024, 12, 31)
        ]
        assert [obs.form_type for obs in fy2024_margins] == ["20-F/A"]
        assert fy2024_margins[0].accession_number == "0002-20fa"

    def test_non_us_gaap_ifrs_full_facts_are_excluded(self):
        payload = {
            "cik": "0001900099",
            "facts": {
                "ifrs-full": {
                    "Revenue": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2024-01-01",
                                    "end": "2024-12-31",
                                    "val": 500,
                                    "form": "20-F",
                                    "fp": "FY",
                                    "fy": 2024,
                                    "filed": "2025-03-01",
                                    "accn": "ifrs-1",
                                }
                            ]
                        }
                    }
                }
            },
        }

        observations = normalize_fundamental_observations(203, payload)
        projected = project_latest_fundamental(203, payload, observations)

        assert observations == []
        assert projected is None
