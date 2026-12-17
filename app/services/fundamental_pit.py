from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Iterable, Optional

from app.db.models import Fundamental, FundamentalObservation

ANNUAL_FORM_TYPES: frozenset[str] = frozenset({"10-K", "10-K/A", "20-F", "20-F/A"})
QUARTERLY_FORM_TYPES: frozenset[str] = frozenset({"10-Q", "10-Q/A"})
ANNUAL_FILING_LAG_DAYS = 90
INTERIM_FILING_LAG_DAYS = 45

PROJECTED_FUNDAMENTAL_METRICS: frozenset[str] = frozenset(
    {
        "revenue_growth_yoy",
        "free_cash_flow",
        "debt_to_equity",
        "diluted_eps_growth_delta",
        "net_margin",
    }
)

FISCAL_PERIOD_PRIORITY: dict[str, int] = {
    "Q1": 1,
    "Q2": 2,
    "Q3": 3,
    "Q4": 4,
    "FY": 5,
}


def effective_filed_at(observation: FundamentalObservation) -> date:
    """Return the date a filing observation became observable in point-in-time replay."""
    if observation.filed_at is not None:
        return observation.filed_at
    form_type = (observation.form_type or "").strip().upper()
    if form_type in ANNUAL_FORM_TYPES:
        return observation.period_end + timedelta(days=ANNUAL_FILING_LAG_DAYS)
    if form_type not in QUARTERLY_FORM_TYPES and observation.fiscal_period == "FY":
        return observation.period_end + timedelta(days=ANNUAL_FILING_LAG_DAYS)
    return observation.period_end + timedelta(days=INTERIM_FILING_LAG_DAYS)


def filter_observations_as_of(
    observations: Iterable[FundamentalObservation],
    as_of_date: date,
) -> list[FundamentalObservation]:
    """Filter observations to those with period_end and effective_filed_at on or before as_of_date."""
    return [
        observation
        for observation in observations
        if observation.period_end <= as_of_date and effective_filed_at(observation) <= as_of_date
    ]


def resolve_point_in_time_fundamental(
    ticker: str,
    as_of_date: Optional[date] = None,
    engine: Any = None,
) -> Optional[Fundamental]:
    """Resolve the point-in-time projected Fundamental snapshot from authoritative observations."""
    from app.db.repository import list_fundamental_observations

    observations = list_fundamental_observations(
        ticker,
        authoritative_only=True,
        as_of_date=as_of_date,
        engine=engine,
    )
    return project_point_in_time_fundamental(observations)


def project_point_in_time_fundamental(
    observations: Iterable[FundamentalObservation],
) -> Optional[Fundamental]:
    """Project authoritative PIT observations into a Fundamental snapshot."""
    eligible = [
        observation
        for observation in observations
        if observation.metric_name in PROJECTED_FUNDAMENTAL_METRICS
        and observation.fiscal_period in FISCAL_PERIOD_PRIORITY
    ]
    if not eligible:
        return None

    target_period, target_fiscal_period = _select_target_period(eligible)
    selected_by_metric = _select_metrics_with_fallback(
        eligible,
        target_period=target_period,
        target_fiscal_period=target_fiscal_period,
    )
    return Fundamental(
        security_id=eligible[0].security_id,
        as_of_date=target_period,
        revenue_growth=_metric_value(selected_by_metric.get("revenue_growth_yoy")),
        fcf=_metric_value(selected_by_metric.get("free_cash_flow")),
        debt_to_equity=_metric_value(selected_by_metric.get("debt_to_equity")),
        eps_trend=_metric_value(selected_by_metric.get("diluted_eps_growth_delta")),
        margins=_metric_value(selected_by_metric.get("net_margin")),
        raw_payload={},
    )


def _select_target_period(observations: list[FundamentalObservation]) -> tuple[date, str]:
    best = max(
        observations,
        key=lambda obs: (obs.period_end, FISCAL_PERIOD_PRIORITY[obs.fiscal_period]),
    )
    return best.period_end, best.fiscal_period


def _select_metrics_with_fallback(
    observations: list[FundamentalObservation],
    *,
    target_period: date,
    target_fiscal_period: str,
) -> dict[str, FundamentalObservation]:
    by_metric: dict[str, list[FundamentalObservation]] = {}
    for observation in observations:
        by_metric.setdefault(observation.metric_name, []).append(observation)

    selected: dict[str, FundamentalObservation] = {}
    for metric_name, candidates in by_metric.items():
        target_candidates = [
            obs
            for obs in candidates
            if obs.period_end == target_period and obs.fiscal_period == target_fiscal_period
        ]
        pool = target_candidates or candidates
        selected[metric_name] = max(pool, key=_metric_candidate_sort_key)
    return selected


def _metric_candidate_sort_key(
    observation: FundamentalObservation,
) -> tuple[date, int, date, str, str, int]:
    return (
        observation.period_end,
        FISCAL_PERIOD_PRIORITY.get(observation.fiscal_period, 0),
        effective_filed_at(observation),
        observation.accession_number or "",
        observation.source_url,
        observation.id or 0,
    )


def _metric_value(observation: Optional[FundamentalObservation]) -> Optional[Decimal]:
    if observation is None:
        return None
    return observation.value
