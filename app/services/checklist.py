from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import List, Optional, Sequence

from app.db.models import Fundamental, PriceBar, TechnicalFeature
from app.domain.fundamentals import (
    FundamentalSnapshotData,
    analyze_fundamentals,
)
from app.domain.technicals import (
    RSI_HEALTHY_MAX as _RSI_HEALTHY_MAX,
    RSI_HEALTHY_MIN as _RSI_HEALTHY_MIN,
    VIX_CALM_MAX as _VIX_CALM_MAX,
    analyze_technicals,
)
from app.ingestion.fundamentals import MONETARY_UNIT_TAGS_BY_METRIC

# Frozen constants for checklist scoring. These mirror app.domain.technicals;
# other modules import the int-typed aliases below for veto comparisons.
RSI_HEALTHY_MIN = int(_RSI_HEALTHY_MIN)
RSI_HEALTHY_MAX = int(_RSI_HEALTHY_MAX)
VIX_CALM_MAX = int(_VIX_CALM_MAX)
MAX_SCORE = 11


@dataclass
class ChecklistResult:
    """Result of a single checklist rule."""
    rule_id: str
    points: int
    detail: str


def has_short_term_uptrend(checklist_results: Sequence[ChecklistResult]) -> bool:
    """Return True iff the deterministic close > sma_50 checklist rule passed."""
    return any(result.rule_id == "close_vs_sma50" for result in checklist_results)


def _passed_checklist_results(rule_results) -> tuple[int, List[ChecklistResult]]:
    results: List[ChecklistResult] = []
    total_score = 0
    for rule_result in rule_results:
        if rule_result.status != "passed":
            continue
        result = ChecklistResult(
            rule_id=rule_result.rule_id,
            points=rule_result.points_awarded,
            detail=rule_result.explanation,
        )
        results.append(result)
        total_score += result.points
    return total_score, results


def evaluate_checklist_with_diagnostics(
    latest_bar: Optional[PriceBar],
    fundamental: Optional[Fundamental],
    technical_feature: Optional[TechnicalFeature],
    vix_close: Optional[Decimal],
) -> tuple[int, List[ChecklistResult], list[str]]:
    """Evaluate all checklist rules and return ``(total_score, passed_results, domain_missing)``."""
    fundamental_analysis = analyze_fundamentals(
        ticker="UNKNOWN",
        snapshot=to_fundamental_snapshot(fundamental),
    )
    technical_analysis = analyze_technicals(
        latest_bar,
        technical_feature,
        vix_close,
        ticker="UNKNOWN",
    )
    fundamental_score, fundamental_results = _passed_checklist_results(fundamental_analysis.rule_results)
    technical_score, technical_results = _passed_checklist_results(technical_analysis.rule_results)
    missing_data = list(dict.fromkeys([*fundamental_analysis.warnings, *technical_analysis.warnings]))
    return (
        fundamental_score + technical_score,
        [*fundamental_results, *technical_results],
        missing_data,
    )


def collect_checklist_missing_data(
    latest_bar: Optional[PriceBar],
    fundamental: Optional[Fundamental],
    technical_feature: Optional[TechnicalFeature],
    vix_close: Optional[Decimal],
) -> list[str]:
    """Return granular missing-input diagnostics from fundamental and technical domain baselines."""
    _, _, missing_data = evaluate_checklist_with_diagnostics(
        latest_bar=latest_bar,
        fundamental=fundamental,
        technical_feature=technical_feature,
        vix_close=vix_close,
    )
    return missing_data


def evaluate_checklist(
    latest_bar: Optional[PriceBar],
    fundamental: Optional[Fundamental],
    technical_feature: Optional[TechnicalFeature],
    vix_close: Optional[Decimal],
) -> tuple[int, List[ChecklistResult]]:
    """
    Evaluate all checklist rules.
    Returns tuple of (total_score, results_list).
    Null inputs score 0 for that rule.
    """
    score, results, _ = evaluate_checklist_with_diagnostics(
        latest_bar=latest_bar,
        fundamental=fundamental,
        technical_feature=technical_feature,
        vix_close=vix_close,
    )
    return score, results


def to_fundamental_snapshot(
    fundamental: Optional[Fundamental],
) -> FundamentalSnapshotData:
    if fundamental is None:
        return FundamentalSnapshotData(has_snapshot=False)

    return FundamentalSnapshotData(
        has_snapshot=fundamental.as_of_date is not None,
        as_of_date=fundamental.as_of_date,
        revenue_growth=fundamental.revenue_growth,
        fcf=fundamental.fcf,
        debt_to_equity=fundamental.debt_to_equity,
        eps_trend=fundamental.eps_trend,
        margins=fundamental.margins,
        currency=_fundamental_currency(fundamental),
    )


def _fundamental_currency(fundamental: Fundamental) -> str | None:
    us_gaap = fundamental.raw_payload.get("facts", {}).get("us-gaap", {})
    projected_metric_names = _projected_metric_names(fundamental)
    for metric_name in projected_metric_names:
        for tag_name in MONETARY_UNIT_TAGS_BY_METRIC.get(metric_name, ()):
            fact_payload = us_gaap.get(tag_name, {})
            for unit_name, unit_rows in fact_payload.get("units", {}).items():
                if "/" in unit_name or unit_name == "shares":
                    continue
                if _unit_rows_cover_snapshot_period(unit_rows, fundamental.as_of_date):
                    return unit_name
    return None


def _projected_metric_names(fundamental: Fundamental) -> list[str]:
    projected_metrics: list[str] = []
    if fundamental.fcf is not None:
        projected_metrics.append("fcf")
    if fundamental.revenue_growth is not None:
        projected_metrics.append("revenue_growth")
    if fundamental.debt_to_equity is not None:
        projected_metrics.append("debt_to_equity")
    if fundamental.margins is not None:
        projected_metrics.append("margins")
    if fundamental.eps_trend is not None:
        projected_metrics.append("eps_trend")
    return projected_metrics


def _unit_rows_cover_snapshot_period(unit_rows: list[dict], as_of_date) -> bool:
    for row in unit_rows:
        if row.get("end") == as_of_date.isoformat():
            return True
    return False
