from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.domain.fundamentals import DeterministicFundamentalAnalysis, FundamentalMetricRef, FundamentalRuleResult
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.fundamentals import (
    CitedFinding,
    EvidenceChunkInput,
    EvidenceQuestionCoverage,
    FundamentalAnalysisRequest,
    FundamentalAssessmentResponse,
    FundamentalAssessmentResult,
    FundamentalAssessmentValidation,
    FundamentalContextCoverage,
)
from app.services.fundamental_policy import apply_fundamental_policy, normalize_missing_information


def test_shadow_mode_records_downgrade_without_changing_response():
    response = _response(decision="trade", checklist_score=8, warnings=[])
    request = _request()
    assessment = _assessment(request, adjustment=-1, accepted=True)

    effect = apply_fundamental_policy(
        mode="shadow",
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.counterfactual_decision == "watchlist"
    assert effect.final_decision == "trade"
    assert effect.decision_changed is False
    assert effect.reason_codes == ["adjustment_applied", "shadow_mode"]


def test_enforced_mode_applies_negative_adjustment_across_threshold():
    response = _response(decision="trade", checklist_score=8, warnings=[])
    request = _request()
    assessment = _assessment(request, adjustment=-1, accepted=True)

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.counterfactual_decision == "watchlist"
    assert effect.final_decision == "watchlist"
    assert effect.decision_changed is True


@pytest.mark.parametrize("mode", ["off", "shadow", "enforced"])
@pytest.mark.parametrize("adjustment", [1, 2])
@pytest.mark.parametrize("warnings", [[], ["stale_price_data"]])
def test_positive_adjustments_are_rejected(mode, adjustment, warnings):
    response = _response(decision="watchlist", checklist_score=7, warnings=warnings)
    request = _request()
    assessment = _assessment(request, adjustment=adjustment, accepted=True)

    effect = apply_fundamental_policy(
        mode=mode,
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.accepted is False
    assert effect.raw_adjustment == adjustment
    assert effect.applied_adjustment == 0
    assert effect.adjusted_total_score == 7
    assert effect.counterfactual_decision == "watchlist"
    assert effect.final_decision == "watchlist"
    assert "promotion_not_allowed" in effect.reason_codes


@pytest.mark.parametrize("decision", ["no_trade", "watchlist"])
@pytest.mark.parametrize("adjustment", [0, -1, -2])
def test_counterfactual_never_exceeds_baseline_even_with_high_score(decision, adjustment):
    response = _response(decision=decision, checklist_score=11, warnings=[])
    request = _request()

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=_assessment(request, adjustment=adjustment, accepted=True),
    )

    assert effect.counterfactual_decision == decision
    assert effect.final_decision == decision


@pytest.mark.parametrize("maximum", [1, 2])
def test_request_cannot_enable_positive_adjustments(maximum):
    payload = _request().model_dump()
    payload["allowed_adjustment_max"] = maximum

    with pytest.raises(ValidationError):
        FundamentalAnalysisRequest.model_validate(payload)


def test_invalid_assessment_is_neutral():
    response = _response(decision="watchlist", checklist_score=7, warnings=[])
    request = _request()
    assessment = _assessment(request, adjustment=1, accepted=False, reason_codes=["unknown_chunk_citation"])

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.accepted is False
    assert effect.applied_adjustment == 0
    assert effect.final_decision == "watchlist"
    assert effect.reason_codes == ["unknown_chunk_citation", "assessment_invalid"]


def test_clean_insufficient_evidence_omits_assessment_invalid_while_violations_keep_it():
    response = _response(decision="watchlist", checklist_score=7, warnings=[])
    request = _request()
    insufficient_resp = FundamentalAssessmentResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        status="insufficient_data",
        overall_signal="neutral",
        proposed_score_adjustment=0,
        findings=[],
        contradictions=[],
        material_red_flags=[],
        evidence_coverage=0.0,
        missing_information=["evidence:growth_sustainability"],
        summary="Insufficient fundamental evidence.",
    )
    clean_result = FundamentalAssessmentResult(
        response=insufficient_resp,
        validation=FundamentalAssessmentValidation(accepted=False, reason_codes=["insufficient_evidence"]),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=clean_result,
    )
    assert effect.accepted is False
    assert effect.applied_adjustment == 0
    assert effect.reason_codes == ["insufficient_evidence"]
    assert "assessment_invalid" not in effect.reason_codes

    violated_result = FundamentalAssessmentResult(
        response=insufficient_resp,
        validation=FundamentalAssessmentValidation(
            accepted=False, reason_codes=["insufficient_evidence", "unknown_chunk_citation"]
        ),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )
    violated_effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=violated_result,
    )
    assert "assessment_invalid" in violated_effect.reason_codes


def test_duplicate_citations_reject_the_adjustment():
    response = _response(decision="watchlist", checklist_score=7, warnings=[])
    request = _request()
    duplicated = FundamentalAssessmentResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        status="completed",
        overall_signal="positive",
        proposed_score_adjustment=1,
        findings=[
            CitedFinding(
                finding_id="a",
                category="growth_quality",
                direction="positive",
                materiality="high",
                claim="A",
                metric_ids=["revenue_growth:2026-06-30"],
                chunk_ids=[10],
            ),
            CitedFinding(
                finding_id="b",
                category="profitability",
                direction="positive",
                materiality="medium",
                claim="B",
                metric_ids=["revenue_growth:2026-06-30"],
                chunk_ids=[10],
            ),
        ],
        contradictions=[],
        material_red_flags=[],
        evidence_coverage=0.5,
        missing_information=[],
        summary="Duplicate evidence should be rejected.",
    )
    assessment = FundamentalAssessmentResult(
        response=duplicated,
        validation=FundamentalAssessmentValidation(accepted=True, reason_codes=[]),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.accepted is False
    assert effect.applied_adjustment == 0
    assert "duplicate_evidence_detected" in effect.reason_codes


def test_normalize_missing_information_strips_trivial_echoes_when_completed():
    entries = [
        "Earnings release data",
        "Filing risk data",
        "earnings_release",
        "Missing filing_risk",
        "Management did not provide FY27 capex guidance",
    ]
    cleaned = normalize_missing_information(
        entries,
        status="completed",
        source_types_missing=["earnings_release", "filing_risk"],
    )
    assert cleaned == ["Management did not provide FY27 capex guidance"]


@pytest.mark.parametrize("status", ["insufficient_data", "failed"])
def test_normalize_missing_information_preserves_all_entries_when_not_completed(status):
    entries = ["Earnings release data", "Filing risk data"]
    preserved = normalize_missing_information(
        entries,
        status=status,
        source_types_missing=["earnings_release", "filing_risk"],
    )
    assert preserved == entries


def test_apply_fundamental_policy_normalizes_missing_information_defensively():
    response = _response(decision="trade", checklist_score=9, warnings=[])
    request = _request().model_copy(
        update={
            "coverage": _request().coverage.model_copy(
                update={"source_types_missing": ["earnings_release", "filing_risk"]}
            )
        }
    )
    assessment = _assessment(request, adjustment=0, accepted=True)
    assessment = assessment.model_copy(
        update={
            "response": assessment.response.model_copy(
                update={
                    "missing_information": [
                        "Earnings release data",
                        "Filing risk data",
                        "Management did not provide FY27 capex guidance",
                    ]
                }
            )
        }
    )

    effect = apply_fundamental_policy(
        mode="enforced",
        deterministic_response=response,
        request=request,
        assessment_result=assessment,
    )

    assert effect.missing_information == ["Management did not provide FY27 capex guidance"]
    assert effect.source_types_missing == ["earnings_release", "filing_risk"]


def test_normalize_missing_information_strips_no_data_available_and_keeps_genuine_gaps():
    entries = [
        "Earnings release",
        "Missing earnings release data.",
        "No filing risk data available",
        "Missing Q4 earnings guidance in management commentary",
    ]
    cleaned = normalize_missing_information(
        entries,
        status="completed",
        source_types_missing=["earnings_release", "filing_risk"],
    )
    assert cleaned == ["Missing Q4 earnings guidance in management commentary"]


def _response(*, decision: str, checklist_score: int, warnings: list[str]) -> AnalyzeResponse:
    return AnalyzeResponse(
        ticker="NVDA",
        decision=decision,
        confidence=0.5,
        reasons=["deterministic"],
        warnings=warnings,
        engine_version="v1.rules.0",
        trace_id="trace-1",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed" if checklist_score >= 8 else "score_below_trade",
            detail="baseline",
            checklist_score=checklist_score,
            debug_reason="baseline",
        ),
    )


def _request() -> FundamentalAnalysisRequest:
    return FundamentalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-1",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=date(2026, 9, 8),
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 6, 30),
            score=2,
            maximum_score=6,
            rule_results=[
                FundamentalRuleResult(
                    rule_id="revenue_growth",
                    status="passed",
                    points_awarded=2,
                    points_available=2,
                    metric_ids=["revenue_growth:2026-06-30"],
                    explanation="revenue_growth: 0.20 > 0.15 min",
                )
            ],
            warnings=[],
            metrics=[
                FundamentalMetricRef(
                    metric_id="revenue_growth:2026-06-30",
                    name="Revenue growth",
                    value=Decimal("0.20"),
                    unit="ratio",
                    period_end=date(2026, 6, 30),
                )
            ],
        ),
        metric_series=[],
        evidence_chunks=[
            EvidenceChunkInput(
                chunk_id=10,
                retrieval_question_id="growth_sustainability",
                source_type="filing_business",
                source_url="https://example.com/10",
                source_hash="hash-10",
                chunk_index=0,
                published_at=datetime(2026, 7, 20, tzinfo=timezone.utc),
                quality_tier="primary",
                text="Recurring demand supports growth.",
            )
        ],
        coverage=FundamentalContextCoverage(
            required_metrics_present=["revenue_growth"],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=["filing_business"],
            source_types_missing=[],
            newest_evidence_published_at=datetime(2026, 7, 20, tzinfo=timezone.utc),
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=1,
            selected_character_count=32,
            question_coverage=[
                EvidenceQuestionCoverage(
                    question_id="growth_sustainability",
                    chunk_ids=[10],
                    source_types=["filing_business"],
                    truncated=False,
                )
            ],
        ),
    )


def _assessment(
    request: FundamentalAnalysisRequest,
    *,
    adjustment: int,
    accepted: bool,
    reason_codes: list[str] | None = None,
) -> FundamentalAssessmentResult:
    response = FundamentalAssessmentResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        status="completed",
        overall_signal="positive" if adjustment > 0 else "negative" if adjustment < 0 else "neutral",
        proposed_score_adjustment=adjustment,
        findings=[
            CitedFinding(
                finding_id="f1",
                category="growth_quality",
                direction="positive" if adjustment >= 0 else "negative",
                materiality="high",
                claim="Well-supported claim.",
                metric_ids=["revenue_growth:2026-06-30"],
                chunk_ids=[10],
            )
        ],
        contradictions=[],
        material_red_flags=[],
        evidence_coverage=0.5,
        missing_information=[],
        summary="Assessment summary.",
    )
    return FundamentalAssessmentResult(
        response=response,
        validation=FundamentalAssessmentValidation(
            accepted=accepted,
            reason_codes=reason_codes or [],
        ),
        raw_output="",
        latency_ms=0.0,
        token_usage={},
        model_name="fake",
        prompt_version="v1",
    )
