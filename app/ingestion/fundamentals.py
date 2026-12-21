from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal, Optional

import httpx

from app.db.models import Fundamental, FundamentalObservation
from app.db.repository import (
    list_active_securities,
    list_fundamentals,
    upsert_fundamental,
    upsert_fundamental_observations,
)
from app.services.fundamental_pit import (
    ANNUAL_FORM_TYPES,
    QUARTERLY_FORM_TYPES,
    filter_observations_as_of,
)
from app.settings import get_settings

logger = logging.getLogger(__name__)

_CIK_LOOKUP_URL = "https://www.sec.gov/files/company_tickers.json"
_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

_REVENUE_TAGS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RegulatedAndUnregulatedOperatingRevenue",
    "RegulatedOperatingRevenue",
    "SalesRevenueNet",
    "SalesRevenueServicesNet",
    "SalesRevenueGoodsNet",
    "ElectricUtilityRevenue",
)
_GROSS_PROFIT_TAGS = ("GrossProfit",)
_OPERATING_INCOME_TAGS = ("OperatingIncomeLoss",)
_NET_INCOME_TAGS = (
    "NetIncomeLoss",
    "ProfitLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
)
_OPERATING_CASH_FLOW_TAGS = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
_CAPEX_TAGS = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsForCapitalImprovements",
)
_DILUTED_EPS_TAGS = (
    "EarningsPerShareDiluted",
    "IncomeLossFromContinuingOperationsPerDilutedShare",
)
_CASH_AND_EQUIVALENTS_TAGS = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
)
_STOCKHOLDERS_EQUITY_TAGS = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
_DILUTED_SHARES_TAGS = ("WeightedAverageNumberOfDilutedSharesOutstanding",)
_DEBT_COMPONENT_TAGS = (
    "LongTermDebtNoncurrent",
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligations",
    "DebtCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "ShortTermBorrowings",
)
_LIABILITIES_FALLBACK_TAGS = ("Liabilities",)

MONETARY_UNIT_TAGS_BY_METRIC: dict[str, tuple[str, ...]] = {
    "fcf": _OPERATING_CASH_FLOW_TAGS + _CAPEX_TAGS,
    "revenue_growth": _REVENUE_TAGS,
    "debt_to_equity": (
        _DEBT_COMPONENT_TAGS
        + _LIABILITIES_FALLBACK_TAGS
        + _STOCKHOLDERS_EQUITY_TAGS
    ),
    "eps_trend": (),
    "margins": _NET_INCOME_TAGS + _REVENUE_TAGS,
}

_DIRECT_DURATION_METRICS = (
    ("revenue", _REVENUE_TAGS),
    ("gross_profit", _GROSS_PROFIT_TAGS),
    ("operating_income", _OPERATING_INCOME_TAGS),
    ("net_income", _NET_INCOME_TAGS),
    ("operating_cash_flow", _OPERATING_CASH_FLOW_TAGS),
    ("capex", _CAPEX_TAGS),
    ("diluted_eps", _DILUTED_EPS_TAGS),
    ("diluted_shares_outstanding", _DILUTED_SHARES_TAGS),
)
_DIRECT_INSTANT_METRICS = (
    ("cash_and_equivalents", _CASH_AND_EQUIVALENTS_TAGS),
    ("stockholders_equity", _STOCKHOLDERS_EQUITY_TAGS),
)

_REQUIRED_CONTEXT_METRICS = (
    "revenue",
    "free_cash_flow",
    "debt_to_equity",
    "diluted_eps_growth_delta",
    "net_margin",
)


@dataclass(frozen=True)
class ObservationSeed:
    metric_name: str
    value: Decimal
    unit: str | None
    period_start: date
    period_end: date
    fiscal_year: int | None
    fiscal_period: str
    form_type: str
    filed_at: date | None
    accession_number: str | None
    source_concept: str
    source_url: str
    is_derived: bool
    derivation: str | None = None


@dataclass(frozen=True)
class FundamentalObservationCoverage:
    ticker: str
    latest_annual_period: date | None
    latest_quarterly_period: date | None
    annual_period_count: int
    quarterly_period_count: int
    missing_metrics: tuple[str, ...]


_EDGAR_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class EdgarClient:
    def __init__(
        self,
        user_agent: str,
        request_delay_seconds: float = 0.2,
        *,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        sleep_fn=time.sleep,
    ):
        self._http_client = httpx.Client(
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=30.0,
        )
        self._request_delay_seconds = request_delay_seconds
        self._max_retries = max(1, max_retries)
        self._backoff_base_seconds = max(0.0, backoff_base_seconds)
        self._sleep = sleep_fn
        self._has_fetched_company_facts = False

    def _retry_delay_seconds(self, attempt: int, response: Optional[httpx.Response]) -> float:
        if response is not None:
            raw_retry_after = response.headers.get("Retry-After")
            if raw_retry_after is not None:
                try:
                    parsed = float(raw_retry_after.strip())
                    if parsed >= 0:
                        return min(parsed, 30.0)
                except ValueError:
                    pass
        return self._backoff_base_seconds * (2 ** (attempt - 1))

    def _get_with_retry(self, url: str, endpoint_name: str, cik: Optional[str]) -> httpx.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                response = self._http_client.get(url)
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    cik_fragment = f" cik={cik}" if cik is not None else ""
                    raise RuntimeError(
                        f"SEC {endpoint_name} transport error{cik_fragment}: {type(exc).__name__}"
                    ) from exc
                self._sleep(self._retry_delay_seconds(attempt, None))
                continue

            if response.status_code in _EDGAR_RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                self._sleep(self._retry_delay_seconds(attempt, response))
                continue

            self._raise_for_status(response, endpoint_name, cik)
            return response

        raise RuntimeError(f"SEC {endpoint_name} request exhausted retries") from last_exc

    def resolve_cik(self, tickers: list[str]) -> dict[str, str]:
        response = self._get_with_retry(_CIK_LOOKUP_URL, "ticker lookup", None)
        payload = response.json()

        requested_tickers = {ticker.upper() for ticker in tickers}
        cik_by_ticker: dict[str, str] = {}
        for row in payload.values():
            ticker = str(row.get("ticker", "")).upper()
            if ticker not in requested_tickers:
                continue
            cik_by_ticker[ticker] = str(row.get("cik_str", "")).zfill(10)

        return cik_by_ticker

    def fetch_company_facts(self, cik: str) -> dict[str, Any]:
        if self._has_fetched_company_facts:
            self._sleep(self._request_delay_seconds)
        self._has_fetched_company_facts = True

        response = self._get_with_retry(_COMPANY_FACTS_URL.format(cik=cik), "company facts", cik)
        return response.json()

    def close(self) -> None:
        self._http_client.close()

    def _raise_for_status(self, response: httpx.Response, endpoint_name: str, cik: Optional[str]) -> None:
        if response.status_code < 400:
            return

        cik_fragment = f" cik={cik}" if cik is not None else ""
        raise RuntimeError(
            f"SEC {endpoint_name} request failed{cik_fragment}: status={response.status_code}"
        )


def to_fundamental(
    security_id: int,
    payload: dict[str, Any],
    as_of_date: date | None = None,
) -> Optional[Fundamental]:
    observations = normalize_fundamental_observations(security_id, payload)
    return project_latest_fundamental(security_id, payload, observations, as_of_date=as_of_date)


def normalize_fundamental_observations(
    security_id: int,
    payload: dict[str, Any],
) -> list[FundamentalObservation]:
    cik = _resolve_cik(payload)
    reported_observations = _reported_observations(payload, cik)
    derived_observations = _derived_observations(reported_observations)
    authoritative_observations = _authoritative_seeds(reported_observations + derived_observations)
    return [
        FundamentalObservation(
            security_id=security_id,
            metric_name=observation.metric_name,
            value=observation.value,
            unit=observation.unit,
            period_start=observation.period_start,
            period_end=observation.period_end,
            fiscal_year=observation.fiscal_year,
            fiscal_period=observation.fiscal_period,
            form_type=observation.form_type,
            filed_at=observation.filed_at,
            accession_number=observation.accession_number,
            source_concept=observation.source_concept,
            source_url=observation.source_url,
            is_derived=observation.is_derived,
            derivation=observation.derivation,
        )
        for observation in authoritative_observations
    ]


def project_latest_fundamental(
    security_id: int,
    payload: dict[str, Any],
    observations: list[FundamentalObservation],
    as_of_date: date | None = None,
) -> Optional[Fundamental]:
    eligible_observations = (
        filter_observations_as_of(observations, as_of_date)
        if as_of_date is not None
        else observations
    )
    target_period = _latest_annual_period_end(eligible_observations)
    fiscal_periods = {"FY"}
    if target_period is None:
        target_period = _latest_quarterly_period_end(eligible_observations)
        fiscal_periods = {"Q1", "Q2", "Q3", "Q4"}
    if target_period is None:
        return None

    observations_by_metric = _observations_for_period(
        eligible_observations,
        period_end=target_period,
        fiscal_periods=fiscal_periods,
    )
    return Fundamental(
        security_id=security_id,
        as_of_date=target_period,
        revenue_growth=_observation_value(observations_by_metric.get("revenue_growth_yoy")),
        fcf=_observation_value(observations_by_metric.get("free_cash_flow")),
        debt_to_equity=_observation_value(observations_by_metric.get("debt_to_equity")),
        eps_trend=_observation_value(observations_by_metric.get("diluted_eps_growth_delta")),
        margins=_observation_value(observations_by_metric.get("net_margin")),
        raw_payload=payload,
    )


def ingest_fundamentals(engine=None, ticker: Optional[str] = None) -> tuple[int, list[str]]:
    settings = get_settings()
    active_securities = list_active_securities(engine=engine)
    if ticker is not None:
        normalized_ticker = ticker.strip().upper()
        active_securities = [security for security in active_securities if security.ticker == normalized_ticker]

    client = EdgarClient(user_agent=settings.EDGAR_USER_AGENT)
    persisted_observations = 0
    failed_tickers: list[str] = []

    try:
        cik_by_ticker = client.resolve_cik([security.ticker for security in active_securities])
        for security in active_securities:
            cik = cik_by_ticker.get(security.ticker)
            if cik is None:
                failed_tickers.append(security.ticker)
                logger.error("fundamentals_cik_missing: ticker=%s", security.ticker)
                continue

            try:
                payload = client.fetch_company_facts(cik)
                observations = normalize_fundamental_observations(security.id, payload)
                if not observations:
                    logger.warning(
                        "fundamentals_skipped: ticker=%s cik=%s reason=no_observations",
                        security.ticker,
                        cik,
                    )
                    continue

                upsert_fundamental_observations(observations, engine=engine)
                projection = project_latest_fundamental(
                    security.id,
                    payload,
                    observations,
                    as_of_date=datetime.now(timezone.utc).date(),
                )
                if projection is not None:
                    upsert_fundamental(projection, engine=engine)

                persisted_observations += len(observations)
                coverage = summarize_observation_coverage(security.ticker, observations)
                logger.info(
                    (
                        "fundamentals_ingested: ticker=%s cik=%s observations=%s "
                        "latest_annual=%s latest_quarterly=%s missing_metrics=%s"
                    ),
                    security.ticker,
                    cik,
                    len(observations),
                    coverage.latest_annual_period.isoformat() if coverage.latest_annual_period else None,
                    coverage.latest_quarterly_period.isoformat() if coverage.latest_quarterly_period else None,
                    list(coverage.missing_metrics),
                )
            except Exception:
                failed_tickers.append(security.ticker)
                logger.exception("fundamentals_ingestion_failed: ticker=%s cik=%s", security.ticker, cik)
    finally:
        client.close()

    return persisted_observations, failed_tickers


def backfill_fundamental_observations(
    engine=None,
    ticker: Optional[str] = None,
    *,
    refetch: bool = False,
) -> tuple[int, list[str]]:
    fundamentals = list_fundamentals(engine=engine, ticker=ticker)
    persisted_observations = 0
    failed_tickers: list[str] = []

    for fundamental in fundamentals:
        if not fundamental.raw_payload:
            continue
        try:
            observations = normalize_fundamental_observations(fundamental.security_id, fundamental.raw_payload)
            upsert_fundamental_observations(observations, engine=engine)
            projection = project_latest_fundamental(
                fundamental.security_id,
                fundamental.raw_payload,
                observations,
                as_of_date=datetime.now(timezone.utc).date(),
            )
            if projection is not None:
                upsert_fundamental(projection, engine=engine)
            persisted_observations += len(observations)
        except Exception:
            failed_tickers.append(str(fundamental.security_id))
            logger.exception("fundamentals_backfill_failed: security_id=%s", fundamental.security_id)

    if refetch:
        refetched_count, refetch_failures = ingest_fundamentals(engine=engine, ticker=ticker)
        persisted_observations += refetched_count
        failed_tickers.extend(refetch_failures)

    return persisted_observations, failed_tickers


def summarize_observation_coverage(
    ticker: str,
    observations: list[FundamentalObservation],
) -> FundamentalObservationCoverage:
    annual_observations = [observation for observation in observations if observation.fiscal_period == "FY"]
    quarterly_observations = [
        observation for observation in observations if observation.fiscal_period in {"Q1", "Q2", "Q3", "Q4"}
    ]

    annual_periods = {observation.period_end for observation in annual_observations}
    quarterly_periods = {observation.period_end for observation in quarterly_observations}
    latest_annual_period = max(annual_periods) if annual_periods else None
    latest_quarterly_period = max(quarterly_periods) if quarterly_periods else None
    latest_annual_metrics = {
        observation.metric_name
        for observation in annual_observations
        if latest_annual_period is not None and observation.period_end == latest_annual_period
    }
    missing_metrics = tuple(
        metric_name
        for metric_name in _REQUIRED_CONTEXT_METRICS
        if metric_name not in latest_annual_metrics
    )
    return FundamentalObservationCoverage(
        ticker=ticker,
        latest_annual_period=latest_annual_period,
        latest_quarterly_period=latest_quarterly_period,
        annual_period_count=len(annual_periods),
        quarterly_period_count=len(quarterly_periods),
        missing_metrics=missing_metrics,
    )


def _reported_observations(payload: dict[str, Any], cik: str | None) -> list[ObservationSeed]:
    observations: list[ObservationSeed] = []

    for metric_name, tags in _DIRECT_DURATION_METRICS:
        observations.extend(_reported_duration_metric_seeds(payload, cik, metric_name, tags))
    for metric_name, tags in _DIRECT_INSTANT_METRICS:
        observations.extend(_reported_instant_metric_seeds(payload, cik, metric_name, tags))

    observations.extend(_reported_total_debt_seeds(payload, cik))
    return observations


def _derived_observations(reported_observations: list[ObservationSeed]) -> list[ObservationSeed]:
    observations_by_metric = _group_by_metric(reported_observations)
    derived: list[ObservationSeed] = []
    derived.extend(_derive_growth_metric("revenue_growth_yoy", observations_by_metric.get("revenue", [])))
    derived.extend(
        _derive_margin_metric(
            "gross_margin",
            observations_by_metric.get("gross_profit", []),
            observations_by_metric.get("revenue", []),
        )
    )
    derived.extend(
        _derive_margin_metric(
            "operating_margin",
            observations_by_metric.get("operating_income", []),
            observations_by_metric.get("revenue", []),
        )
    )
    derived.extend(
        _derive_margin_metric(
            "net_margin",
            observations_by_metric.get("net_income", []),
            observations_by_metric.get("revenue", []),
        )
    )
    derived.extend(_derive_free_cash_flow(
        observations_by_metric.get("operating_cash_flow", []),
        observations_by_metric.get("capex", []),
    ))
    derived.extend(_derive_growth_delta(
        "diluted_eps_growth_delta",
        observations_by_metric.get("diluted_eps", []),
    ))
    derived.extend(_derive_ratio_metric(
        "debt_to_equity",
        observations_by_metric.get("total_debt", []),
        observations_by_metric.get("stockholders_equity", []),
    ))
    return derived


def _reported_duration_metric_seeds(
    payload: dict[str, Any],
    cik: str | None,
    metric_name: str,
    tags: tuple[str, ...],
) -> list[ObservationSeed]:
    rows = _authoritative_raw_rows(payload, tags, split_quarterly_duration=True)
    observations: list[ObservationSeed] = []

    annual_rows = [
        row for row in rows
        if row.fiscal_period == "FY" and _is_annual_form(row.form_type)
    ]
    observations.extend(
        _reported_rows_to_seeds(metric_name, annual_rows, is_derived=False, derivation=None)
    )

    quarterly_rows = [
        row for row in rows
        if row.fiscal_period in {"Q1", "Q2", "Q3"} and _is_quarterly_form(row.form_type)
    ]
    observations.extend(_derive_quarterly_duration_seeds(metric_name, annual_rows, quarterly_rows, cik))
    return observations


def _reported_instant_metric_seeds(
    payload: dict[str, Any],
    cik: str | None,
    metric_name: str,
    tags: tuple[str, ...],
) -> list[ObservationSeed]:
    rows = _authoritative_raw_rows(payload, tags)
    observations: list[ObservationSeed] = []

    annual_rows = [
        row for row in rows
        if row.fiscal_period == "FY" and _is_annual_form(row.form_type)
    ]
    observations.extend(
        _reported_rows_to_seeds(metric_name, annual_rows, is_derived=False, derivation=None)
    )

    quarterly_rows = [
        row for row in rows
        if row.fiscal_period in {"Q1", "Q2", "Q3"} and _is_quarterly_form(row.form_type)
    ]
    observations.extend(
        _reported_rows_to_seeds(metric_name, quarterly_rows, is_derived=False, derivation=None)
    )
    observations.extend(_derive_q4_instant_seeds(metric_name, annual_rows, cik))
    return observations


def _reported_total_debt_seeds(payload: dict[str, Any], cik: str | None) -> list[ObservationSeed]:
    debt_rows = []
    for tag in _DEBT_COMPONENT_TAGS:
        debt_rows.extend(_authoritative_raw_rows(payload, (tag,)))

    liabilities_rows = _authoritative_raw_rows(payload, _LIABILITIES_FALLBACK_TAGS)
    observations: list[ObservationSeed] = []
    observations.extend(_derive_total_debt_from_components(debt_rows, cik))
    observations.extend(_derive_total_debt_from_liabilities(liabilities_rows, debt_rows, cik))
    return observations


@dataclass(frozen=True)
class RawFactRow:
    value: Decimal
    unit: str | None
    period_start: date
    period_end: date
    fiscal_year: int | None
    fiscal_period: str
    form_type: str
    filed_at: date | None
    accession_number: str | None
    source_concept: str
    source_url: str


_COMPARATIVE_YEAR_MIN_DAYS = 300


def _authoritative_raw_rows(
    payload: dict[str, Any],
    tags: tuple[str, ...],
    *,
    split_quarterly_duration: bool = False,
) -> list[RawFactRow]:
    rows: list[RawFactRow] = []
    for tag in tags:
        rows.extend(_raw_rows_for_tag(payload, tag))
    normalized_rows = _normalize_comparative_fiscal_years(rows)
    return _select_authoritative_raw_rows(
        normalized_rows,
        tags=tags,
        split_quarterly_duration=split_quarterly_duration,
    )


def _normalize_comparative_fiscal_years(rows: list[RawFactRow]) -> list[RawFactRow]:
    """Adjust SEC filing-level `fy` on comparative prior-year rows to each row's period fiscal year."""
    max_period_end_by_filing: dict[tuple[str, str, int], date] = {}
    for row in rows:
        if row.fiscal_year is None:
            continue
        key = (row.accession_number or "", row.fiscal_period, row.fiscal_year)
        current_max = max_period_end_by_filing.get(key)
        if current_max is None or row.period_end > current_max:
            max_period_end_by_filing[key] = row.period_end

    normalized: list[RawFactRow] = []
    for row in rows:
        if row.fiscal_year is None:
            normalized.append(row)
            continue
        key = (row.accession_number or "", row.fiscal_period, row.fiscal_year)
        days_earlier = (max_period_end_by_filing[key] - row.period_end).days
        if days_earlier < _COMPARATIVE_YEAR_MIN_DAYS:
            normalized.append(row)
            continue
        year_offset = round(days_earlier / 365.25)
        if year_offset <= 0:
            normalized.append(row)
            continue
        normalized.append(replace(row, fiscal_year=row.fiscal_year - year_offset))
    return normalized


def _raw_rows_for_tag(payload: dict[str, Any], tag: str) -> list[RawFactRow]:
    us_gaap = payload.get("facts", {}).get("us-gaap", {})
    units_payload = us_gaap.get(tag, {}).get("units", {})
    cik = _resolve_cik(payload)
    rows: list[RawFactRow] = []
    for unit_name, unit_rows in units_payload.items():
        for row in unit_rows:
            raw_row = _to_raw_fact_row(tag, unit_name, row, cik)
            if raw_row is not None:
                rows.append(raw_row)
    return rows


def _to_raw_fact_row(
    tag: str,
    unit_name: str,
    row: dict[str, Any],
    cik: str | None,
) -> RawFactRow | None:
    form_type = str(row.get("form", ""))
    fiscal_period = _normalize_fiscal_period(row.get("fp"))
    end_value = row.get("end")
    metric_value = row.get("val")
    if not _is_supported_form(form_type) or fiscal_period is None or end_value is None or metric_value is None:
        return None

    period_end = date.fromisoformat(end_value)
    period_start = _row_period_start(row, period_end)
    filed_at = date.fromisoformat(row["filed"]) if row.get("filed") else None
    fiscal_year = int(row["fy"]) if row.get("fy") is not None else period_end.year
    return RawFactRow(
        value=Decimal(str(metric_value)),
        unit=unit_name,
        period_start=period_start,
        period_end=period_end,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        form_type=form_type,
        filed_at=filed_at,
        accession_number=str(row["accn"]) if row.get("accn") else "",
        source_concept=tag,
        source_url=_source_url(cik, tag),
    )


def _row_period_start(row: dict[str, Any], period_end: date) -> date:
    if row.get("start"):
        return date.fromisoformat(str(row["start"]))
    return period_end


def _source_url(cik: str | None, concept: str) -> str:
    if cik is None:
        return f"sec-companyfacts://us-gaap/{concept}"
    return f"{_COMPANY_FACTS_URL.format(cik=cik)}#us-gaap/{concept}"


def _normalize_fiscal_period(raw_value: Any) -> Literal["FY", "Q1", "Q2", "Q3", "Q4"] | None:
    if raw_value is None:
        return None
    normalized = str(raw_value).upper()
    if normalized in {"FY", "Q1", "Q2", "Q3", "Q4"}:
        return normalized
    return None


_SUPPORTED_FORM_TYPES: frozenset[str] = ANNUAL_FORM_TYPES | QUARTERLY_FORM_TYPES


def _is_supported_form(form_type: str) -> bool:
    return form_type in _SUPPORTED_FORM_TYPES


def _is_annual_form(form_type: str) -> bool:
    return form_type in ANNUAL_FORM_TYPES


def _is_quarterly_form(form_type: str) -> bool:
    return form_type in QUARTERLY_FORM_TYPES


def _raw_row_dedupe_key(
    row: RawFactRow,
    split_quarterly_duration: bool,
) -> tuple[str | None, int | None, str, date, bool]:
    is_standalone = (
        split_quarterly_duration
        and row.fiscal_period in {"Q1", "Q2", "Q3"}
        and _is_standalone_quarter(row)
    )
    return (row.unit, row.fiscal_year, row.fiscal_period, row.period_end, is_standalone)


def _select_authoritative_raw_rows(
    rows: list[RawFactRow],
    *,
    tags: tuple[str, ...] = (),
    split_quarterly_duration: bool = False,
) -> list[RawFactRow]:
    tag_priority = {tag: len(tags) - index for index, tag in enumerate(tags)}
    winners: dict[tuple[str | None, int | None, str, date, bool], RawFactRow] = {}
    for row in rows:
        key = _raw_row_dedupe_key(row, split_quarterly_duration)
        current = winners.get(key)
        if current is None or _raw_row_sort_key(row, tag_priority) > _raw_row_sort_key(current, tag_priority):
            winners[key] = row
    return list(winners.values())


def _raw_row_sort_key(
    row: RawFactRow,
    tag_priority: dict[str, int] | None = None,
) -> tuple[date, str, int, int, str]:
    priority = tag_priority.get(row.source_concept, 0) if tag_priority is not None else 0
    return (
        row.filed_at or date.min,
        row.accession_number or "",
        (row.period_end - row.period_start).days,
        priority,
        row.source_url,
    )


def _reported_rows_to_seeds(
    metric_name: str,
    rows: list[RawFactRow],
    *,
    is_derived: bool,
    derivation: str | None,
) -> list[ObservationSeed]:
    return [
        ObservationSeed(
            metric_name=metric_name,
            value=row.value,
            unit=row.unit,
            period_start=row.period_start,
            period_end=row.period_end,
            fiscal_year=row.fiscal_year,
            fiscal_period=row.fiscal_period,
            form_type=row.form_type,
            filed_at=row.filed_at,
            accession_number=row.accession_number,
            source_concept=row.source_concept,
            source_url=row.source_url,
            is_derived=is_derived,
            derivation=derivation,
        )
        for row in rows
    ]


_STANDALONE_QUARTER_MIN_DAYS = 60
_STANDALONE_QUARTER_MAX_DAYS = 125
_YTD_Q2_MIN_DAYS = 140
_YTD_Q2_MAX_DAYS = 220
_YTD_Q3_MIN_DAYS = 230
_YTD_Q3_MAX_DAYS = 310
_ANNUAL_MIN_DAYS = 300
_PERIOD_START_ALIGNMENT_DAYS = 7


def _is_standalone_quarter(row: RawFactRow) -> bool:
    days = (row.period_end - row.period_start).days
    return _STANDALONE_QUARTER_MIN_DAYS <= days <= _STANDALONE_QUARTER_MAX_DAYS


def _is_aligned_ytd_pair(
    previous: RawFactRow,
    current: RawFactRow,
    *,
    min_days: int,
    max_days: int | None,
) -> bool:
    if not _same_series(previous, current):
        return False
    if abs((current.period_start - previous.period_start).days) > _PERIOD_START_ALIGNMENT_DAYS:
        return False
    increment_days = (current.period_end - previous.period_end).days
    if not (_STANDALONE_QUARTER_MIN_DAYS <= increment_days <= _STANDALONE_QUARTER_MAX_DAYS):
        return False
    current_days = (current.period_end - current.period_start).days
    return current_days >= min_days and (max_days is None or current_days <= max_days)


def _standalone_seeds_cover_fy(
    annual: RawFactRow,
    quarters: tuple[ObservationSeed | None, ObservationSeed | None, ObservationSeed | None],
) -> bool:
    if None in quarters or (annual.period_end - annual.period_start).days < _ANNUAL_MIN_DAYS:
        return False
    q1, q2, q3 = quarters
    assert q1 is not None and q2 is not None and q3 is not None
    starts_aligned = (
        abs((q1.period_start - annual.period_start).days) <= _PERIOD_START_ALIGNMENT_DAYS
        and abs((q2.period_start - (q1.period_end + timedelta(days=1))).days) <= _PERIOD_START_ALIGNMENT_DAYS
        and abs((q3.period_start - (q2.period_end + timedelta(days=1))).days) <= _PERIOD_START_ALIGNMENT_DAYS
    )
    q4_days = (annual.period_end - q3.period_end).days
    return starts_aligned and _STANDALONE_QUARTER_MIN_DAYS <= q4_days <= _STANDALONE_QUARTER_MAX_DAYS


def _derive_q4_from_standalone_seeds(
    metric_name: str,
    annual: RawFactRow,
    quarters: tuple[ObservationSeed | None, ObservationSeed | None, ObservationSeed | None],
) -> ObservationSeed | None:
    if not _standalone_seeds_cover_fy(annual, quarters):
        return None
    q1, q2, q3 = quarters
    assert q1 is not None and q2 is not None and q3 is not None
    return ObservationSeed(
        metric_name=metric_name,
        value=annual.value - (q1.value + q2.value + q3.value),
        unit=annual.unit,
        period_start=q3.period_end + timedelta(days=1),
        period_end=annual.period_end,
        fiscal_year=annual.fiscal_year,
        fiscal_period="Q4",
        form_type=annual.form_type,
        filed_at=annual.filed_at,
        accession_number=annual.accession_number,
        source_concept=annual.source_concept,
        source_url=annual.source_url,
        is_derived=True,
        derivation=(
            f"{metric_name} Q4 derived from {_raw_row_key(annual)} - "
            f"({_seed_key(q1)} + {_seed_key(q2)} + {_seed_key(q3)})"
        ),
    )


def _split_quarterly_buckets(
    rows: list[RawFactRow],
) -> tuple[dict[str, RawFactRow], dict[str, RawFactRow]]:
    standalone: dict[str, RawFactRow] = {}
    ytd: dict[str, RawFactRow] = {}
    for row in rows:
        target = standalone if _is_standalone_quarter(row) else ytd
        target[row.fiscal_period] = row
    return standalone, ytd


def _derive_interim_quarter_seed(
    metric_name: str,
    fiscal_period: Literal["Q2", "Q3"],
    standalone_row: RawFactRow | None,
    ytd_row: RawFactRow | None,
    previous_ytd_row: RawFactRow | None,
    cik: str | None,
    *,
    min_ytd_days: int,
    max_ytd_days: int,
) -> ObservationSeed | None:
    if standalone_row is not None:
        return _reported_rows_to_seeds(metric_name, [standalone_row], is_derived=False, derivation=None)[0]
    if (
        ytd_row is not None
        and previous_ytd_row is not None
        and _is_aligned_ytd_pair(previous_ytd_row, ytd_row, min_days=min_ytd_days, max_days=max_ytd_days)
    ):
        return _subtract_rows(metric_name, fiscal_period, ytd_row, previous_ytd_row, cik)
    return None


def _derive_q4_duration_seeds(
    metric_name: str,
    standalone_seeds: tuple[ObservationSeed | None, ObservationSeed | None, ObservationSeed | None],
    q3_ytd: RawFactRow | None,
    annual_by_year: dict[tuple[int | None, str | None, str], RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    anchor = q3_ytd or standalone_seeds[2]
    if anchor is None:
        return []
    annual = annual_by_year.get((anchor.fiscal_year, anchor.unit, anchor.source_concept))
    if annual is None:
        return []
    if q3_ytd is not None and _is_aligned_ytd_pair(q3_ytd, annual, min_days=_ANNUAL_MIN_DAYS, max_days=None):
        return [_subtract_rows(metric_name, "Q4", annual, q3_ytd, cik)]
    q4_seed = _derive_q4_from_standalone_seeds(metric_name, annual, standalone_seeds)
    return [q4_seed] if q4_seed is not None else []


def _derive_year_quarterly_duration_seeds(
    metric_name: str,
    rows: list[RawFactRow],
    annual_by_year: dict[tuple[int | None, str | None, str], RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    standalone, ytd = _split_quarterly_buckets(rows)
    q1_row = standalone.get("Q1")
    q1_seed = (
        _reported_rows_to_seeds(metric_name, [q1_row], is_derived=False, derivation=None)[0]
        if q1_row is not None
        else None
    )
    q2_seed = _derive_interim_quarter_seed(
        metric_name,
        "Q2",
        standalone.get("Q2"),
        ytd.get("Q2"),
        q1_row,
        cik,
        min_ytd_days=_YTD_Q2_MIN_DAYS,
        max_ytd_days=_YTD_Q2_MAX_DAYS,
    )
    q3_seed = _derive_interim_quarter_seed(
        metric_name,
        "Q3",
        standalone.get("Q3"),
        ytd.get("Q3"),
        ytd.get("Q2"),
        cik,
        min_ytd_days=_YTD_Q3_MIN_DAYS,
        max_ytd_days=_YTD_Q3_MAX_DAYS,
    )
    q4_seeds = _derive_q4_duration_seeds(
        metric_name,
        (q1_seed, q2_seed, q3_seed),
        ytd.get("Q3"),
        annual_by_year,
        cik,
    )
    return [seed for seed in (q1_seed, q2_seed, q3_seed, *q4_seeds) if seed is not None]


def _derive_quarterly_duration_seeds(
    metric_name: str,
    annual_rows: list[RawFactRow],
    quarterly_rows: list[RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    grouped_quarterly = _rows_by_fiscal_year(quarterly_rows)
    annual_by_year = {
        (row.fiscal_year, row.unit, row.source_concept): row
        for row in annual_rows
    }
    observations: list[ObservationSeed] = []

    for rows in grouped_quarterly.values():
        observations.extend(
            _derive_year_quarterly_duration_seeds(
                metric_name,
                rows,
                annual_by_year,
                cik,
            )
        )
    return observations


def _derive_q4_instant_seeds(
    metric_name: str,
    annual_rows: list[RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    observations: list[ObservationSeed] = []
    for annual in annual_rows:
        observations.append(
            ObservationSeed(
                metric_name=metric_name,
                value=annual.value,
                unit=annual.unit,
                period_start=annual.period_end,
                period_end=annual.period_end,
                fiscal_year=annual.fiscal_year,
                fiscal_period="Q4",
                form_type=annual.form_type,
                filed_at=annual.filed_at,
                accession_number=annual.accession_number,
                source_concept=annual.source_concept,
                source_url=annual.source_url if cik is None else annual.source_url,
                is_derived=True,
                derivation=f"Q4 point-in-time derived from FY {annual.source_concept}",
            )
        )
    return observations


def _rows_by_fiscal_year(rows: list[RawFactRow]) -> dict[tuple[int | None, str | None, str], list[RawFactRow]]:
    grouped: dict[tuple[int | None, str | None, str], list[RawFactRow]] = {}
    for row in rows:
        key = (row.fiscal_year, row.unit, row.source_concept)
        grouped.setdefault(key, []).append(row)
    return grouped


def _same_series(left: RawFactRow, right: RawFactRow) -> bool:
    return (
        left.fiscal_year == right.fiscal_year
        and left.unit == right.unit
        and left.source_concept == right.source_concept
    )


def _subtract_rows(
    metric_name: str,
    fiscal_period: Literal["Q2", "Q3", "Q4"],
    current_row: RawFactRow,
    previous_row: RawFactRow,
    cik: str | None,
) -> ObservationSeed:
    return ObservationSeed(
        metric_name=metric_name,
        value=current_row.value - previous_row.value,
        unit=current_row.unit,
        period_start=previous_row.period_end + timedelta(days=1),
        period_end=current_row.period_end,
        fiscal_year=current_row.fiscal_year,
        fiscal_period=fiscal_period,
        form_type=current_row.form_type,
        filed_at=current_row.filed_at,
        accession_number=current_row.accession_number,
        source_concept=current_row.source_concept,
        source_url=current_row.source_url if cik is None else current_row.source_url,
        is_derived=True,
        derivation=(
            f"{metric_name} {fiscal_period} derived from "
            f"{_raw_row_key(current_row)} - {_raw_row_key(previous_row)}"
        ),
    )


def _derive_total_debt_from_components(
    debt_rows: list[RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    rows_by_period: dict[tuple[int | None, str, date, str | None, str], list[RawFactRow]] = {}
    for row in debt_rows:
        key = (
            row.fiscal_year,
            row.fiscal_period,
            row.period_end,
            row.unit,
            row.accession_number or "",
        )
        rows_by_period.setdefault(key, []).append(row)

    observations: list[ObservationSeed] = []
    for rows in rows_by_period.values():
        if not rows:
            continue
        selected_rows = _select_debt_components(rows)
        latest_row = max(selected_rows, key=_raw_row_sort_key)
        value = sum((row.value for row in selected_rows), Decimal("0"))
        observations.append(
            ObservationSeed(
                metric_name="total_debt",
                value=value,
                unit=latest_row.unit,
                period_start=latest_row.period_start,
                period_end=latest_row.period_end,
                fiscal_year=latest_row.fiscal_year,
                fiscal_period=latest_row.fiscal_period,
                form_type=latest_row.form_type,
                filed_at=latest_row.filed_at,
                accession_number=latest_row.accession_number,
                source_concept="+".join(sorted({row.source_concept for row in selected_rows})),
                source_url=latest_row.source_url if cik is None else latest_row.source_url,
                is_derived=True,
                derivation=(
                    "total_debt derived from "
                    + ", ".join(sorted(_raw_row_key(row) for row in selected_rows))
                ),
            )
        )
    return observations


def _derive_total_debt_from_liabilities(
    liabilities_rows: list[RawFactRow],
    debt_rows: list[RawFactRow],
    cik: str | None,
) -> list[ObservationSeed]:
    debt_periods = {
        (row.fiscal_year, row.fiscal_period, row.period_end, row.unit)
        for row in debt_rows
    }
    observations: list[ObservationSeed] = []
    for row in liabilities_rows:
        key = (row.fiscal_year, row.fiscal_period, row.period_end, row.unit)
        if key in debt_periods:
            continue
        observations.append(
            ObservationSeed(
                metric_name="total_debt",
                value=row.value,
                unit=row.unit,
                period_start=row.period_start,
                period_end=row.period_end,
                fiscal_year=row.fiscal_year,
                fiscal_period=row.fiscal_period,
                form_type=row.form_type,
                filed_at=row.filed_at,
                accession_number=row.accession_number,
                source_concept=row.source_concept,
                source_url=row.source_url if cik is None else row.source_url,
                is_derived=True,
                derivation=f"total_debt fallback derived from {_raw_row_key(row)}",
            )
        )
    return observations


def _select_debt_components(rows: list[RawFactRow]) -> list[RawFactRow]:
    rows_by_concept = {row.source_concept: row for row in rows}
    preferred_concept_sets = (
        ("LongTermDebtNoncurrent", "DebtCurrent"),
        ("LongTermDebt", "DebtCurrent"),
        ("LongTermDebtNoncurrent", "LongTermDebtCurrent"),
        ("LongTermDebt", "LongTermDebtCurrent"),
        ("LongTermDebtNoncurrent", "ShortTermBorrowings"),
        ("LongTermDebt", "ShortTermBorrowings"),
        ("LongTermDebtAndCapitalLeaseObligations", "DebtCurrent"),
        ("LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
        ("LongTermDebtAndCapitalLeaseObligations", "LongTermDebtCurrent"),
        ("LongTermDebtAndCapitalLeaseObligations", "ShortTermBorrowings"),
        ("LongTermDebtAndCapitalLeaseObligations",),
        ("LongTermDebt",),
        ("LongTermDebtNoncurrent",),
        ("DebtCurrent",),
        ("LongTermDebtCurrent",),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent",),
        ("ShortTermBorrowings",),
    )
    for concept_set in preferred_concept_sets:
        if all(concept in rows_by_concept for concept in concept_set):
            return [rows_by_concept[concept] for concept in concept_set]
    return [max(rows, key=_raw_row_sort_key)]


def _derive_growth_metric(
    metric_name: str,
    observations: list[ObservationSeed],
) -> list[ObservationSeed]:
    grouped = _authoritative_by_metric_period(observations)
    derived: list[ObservationSeed] = []
    for current in grouped.values():
        if current.fiscal_year is None:
            continue
        previous = grouped.get((current.metric_name, current.fiscal_period, current.fiscal_year - 1))
        if previous is None or previous.value == 0 or current.unit != previous.unit:
            continue
        derived.append(
            _derived_seed(
                metric_name=metric_name,
                value=(current.value - previous.value) / previous.value,
                unit="ratio",
                current=current,
                peers=(current, previous),
                derivation=f"{metric_name} derived from {_seed_key(current)} vs {_seed_key(previous)}",
            )
        )
    return derived


def _derive_growth_delta(
    metric_name: str,
    observations: list[ObservationSeed],
) -> list[ObservationSeed]:
    grouped = _authoritative_by_metric_period(observations)
    derived: list[ObservationSeed] = []
    for current in grouped.values():
        if current.fiscal_year is None:
            continue
        previous = grouped.get((current.metric_name, current.fiscal_period, current.fiscal_year - 1))
        if previous is None or current.unit != previous.unit:
            continue
        derived.append(
            _derived_seed(
                metric_name=metric_name,
                value=current.value - previous.value,
                unit=current.unit,
                current=current,
                peers=(current, previous),
                derivation=f"{metric_name} derived from {_seed_key(current)} - {_seed_key(previous)}",
            )
        )
    return derived


def _derive_margin_metric(
    metric_name: str,
    numerators: list[ObservationSeed],
    denominators: list[ObservationSeed],
) -> list[ObservationSeed]:
    numerator_by_period = _authoritative_by_period(numerators)
    denominator_by_period = _authoritative_by_period(denominators)
    derived: list[ObservationSeed] = []
    for key, numerator in numerator_by_period.items():
        denominator = denominator_by_period.get(key)
        if denominator is None or denominator.value == 0 or numerator.unit != denominator.unit:
            continue
        derived.append(
            _derived_seed(
                metric_name=metric_name,
                value=numerator.value / denominator.value,
                unit="ratio",
                current=numerator,
                peers=(numerator, denominator),
                derivation=f"{metric_name} derived from {_seed_key(numerator)} / {_seed_key(denominator)}",
            )
        )
    return derived


def _derive_free_cash_flow(
    operating_cash_flow: list[ObservationSeed],
    capex: list[ObservationSeed],
) -> list[ObservationSeed]:
    operating_by_period = _authoritative_by_period(operating_cash_flow)
    capex_by_period = _authoritative_by_period(capex)
    derived: list[ObservationSeed] = []
    for key, cash_flow in operating_by_period.items():
        capex = capex_by_period.get(key)
        if capex is None or cash_flow.unit != capex.unit:
            continue
        derived.append(
            _derived_seed(
                metric_name="free_cash_flow",
                value=cash_flow.value - capex.value,
                unit=cash_flow.unit,
                current=cash_flow,
                peers=(cash_flow, capex),
                derivation=f"free_cash_flow derived from {_seed_key(cash_flow)} - {_seed_key(capex)}",
            )
        )
    return derived


def _derive_ratio_metric(
    metric_name: str,
    numerators: list[ObservationSeed],
    denominators: list[ObservationSeed],
) -> list[ObservationSeed]:
    numerator_by_period = _authoritative_by_period(numerators)
    denominator_by_period = _authoritative_by_period(denominators)
    derived: list[ObservationSeed] = []
    for key, numerator in numerator_by_period.items():
        denominator = denominator_by_period.get(key)
        if denominator is None or denominator.value == 0 or numerator.unit != denominator.unit:
            continue
        derived.append(
            _derived_seed(
                metric_name=metric_name,
                value=numerator.value / denominator.value,
                unit="ratio",
                current=numerator,
                peers=(numerator, denominator),
                derivation=f"{metric_name} derived from {_seed_key(numerator)} / {_seed_key(denominator)}",
            )
        )
    return derived


def _authoritative_by_metric_period(
    observations: list[ObservationSeed],
) -> dict[tuple[str, str, int], ObservationSeed]:
    grouped: dict[tuple[str, str, int], ObservationSeed] = {}
    for observation in observations:
        if observation.fiscal_year is None:
            continue
        key = (observation.metric_name, observation.fiscal_period, observation.fiscal_year)
        current = grouped.get(key)
        if current is None or _metric_period_sort_key(observation) > _metric_period_sort_key(current):
            grouped[key] = observation
    return grouped


def _metric_period_sort_key(observation: ObservationSeed) -> tuple[date, str, str, date]:
    return (
        observation.filed_at or date.min,
        observation.accession_number or "",
        observation.source_url,
        observation.period_end,
    )


def _authoritative_by_period(
    observations: list[ObservationSeed],
) -> dict[tuple[str, date, int | None], ObservationSeed]:
    grouped: dict[tuple[str, date, int | None], ObservationSeed] = {}
    for observation in observations:
        key = (observation.fiscal_period, observation.period_end, observation.fiscal_year)
        current = grouped.get(key)
        if current is None or _seed_sort_key(observation) > _seed_sort_key(current):
            grouped[key] = observation
    return grouped


def _derived_seed(
    *,
    metric_name: str,
    value: Decimal,
    unit: str | None,
    current: ObservationSeed,
    peers: tuple[ObservationSeed, ...],
    derivation: str,
) -> ObservationSeed:
    latest_source = max(peers, key=_seed_sort_key)
    return ObservationSeed(
        metric_name=metric_name,
        value=value,
        unit=unit,
        period_start=current.period_start,
        period_end=current.period_end,
        fiscal_year=current.fiscal_year,
        fiscal_period=current.fiscal_period,
        form_type=current.form_type,
        filed_at=latest_source.filed_at,
        accession_number=latest_source.accession_number,
        source_concept=f"derived:{metric_name}",
        source_url=latest_source.source_url,
        is_derived=True,
        derivation=derivation,
    )


def _authoritative_seeds(observations: list[ObservationSeed]) -> list[ObservationSeed]:
    winners: dict[tuple[str, str, date, str | None], ObservationSeed] = {}
    for observation in observations:
        key = (
            observation.metric_name,
            observation.fiscal_period,
            observation.period_end,
            observation.unit,
        )
        current = winners.get(key)
        if current is None or _seed_sort_key(observation) > _seed_sort_key(current):
            winners[key] = observation
    return sorted(
        winners.values(),
        key=lambda observation: (
            observation.metric_name,
            observation.fiscal_period,
            observation.period_end,
        ),
    )


def _seed_sort_key(observation: ObservationSeed) -> tuple[date, str, str]:
    return (
        observation.filed_at or date.min,
        observation.accession_number or "",
        observation.source_url,
    )


def _group_by_metric(
    observations: list[ObservationSeed],
) -> dict[str, list[ObservationSeed]]:
    grouped: dict[str, list[ObservationSeed]] = {}
    for observation in observations:
        grouped.setdefault(observation.metric_name, []).append(observation)
    return grouped


def _seed_key(observation: ObservationSeed) -> str:
    return (
        f"{observation.metric_name}:{observation.fiscal_period}:{observation.period_end.isoformat()}:"
        f"{observation.accession_number or 'na'}"
    )


def _raw_row_key(row: RawFactRow) -> str:
    return (
        f"{row.source_concept}:{row.fiscal_period}:{row.period_end.isoformat()}:"
        f"{row.accession_number or 'na'}"
    )


def _observation_value(observation: FundamentalObservation | None) -> Decimal | None:
    if observation is None:
        return None
    return observation.value


def _latest_annual_period_end(
    observations: list[FundamentalObservation],
) -> date | None:
    annual_periods = [
        observation.period_end
        for observation in observations
        if observation.fiscal_period == "FY"
    ]
    if not annual_periods:
        return None
    return max(annual_periods)


def _latest_quarterly_period_end(
    observations: list[FundamentalObservation],
) -> date | None:
    quarterly_periods = [
        observation.period_end
        for observation in observations
        if observation.fiscal_period in {"Q1", "Q2", "Q3", "Q4"}
    ]
    if not quarterly_periods:
        return None
    return max(quarterly_periods)


def _observations_for_period(
    observations: list[FundamentalObservation],
    *,
    period_end: date,
    fiscal_periods: set[str],
) -> dict[str, FundamentalObservation]:
    winners: dict[str, FundamentalObservation] = {}
    for observation in observations:
        if observation.fiscal_period not in fiscal_periods or observation.period_end != period_end:
            continue
        current = winners.get(observation.metric_name)
        if current is None or _persisted_observation_sort_key(observation) > _persisted_observation_sort_key(current):
            winners[observation.metric_name] = observation
    return winners


def _persisted_observation_sort_key(
    observation: FundamentalObservation,
) -> tuple[date, date, str, str]:
    return (
        observation.period_end,
        observation.filed_at or date.min,
        observation.accession_number or "",
        observation.source_url,
    )


def _resolve_cik(payload: dict[str, Any]) -> str | None:
    cik = payload.get("cik")
    if cik is None:
        return None
    cik_text = str(cik)
    if cik_text.startswith("CIK"):
        cik_text = cik_text[3:]
    return cik_text.zfill(10)
