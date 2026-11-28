"""Deterministic helpers that render validated analyst assessments for session state."""
from __future__ import annotations

from typing import Any, Optional

from app.schemas.fundamentals import CitedFinding, FundamentalAssessmentResult
from app.schemas.technicals import TechnicalAssessmentResult, TechnicalFinding

NEUTRAL_TECHNICAL_VIEW = {
    "status": "absent",
    "overall_signal": "neutral",
    "trend_state": "unknown",
    "momentum_state": "unknown",
    "proposed_score_adjustment": 0,
    "findings": [],
    "summary": "",
}
NEUTRAL_FUNDAMENTAL_VIEW = {
    "status": "absent",
    "overall_signal": "neutral",
    "proposed_score_adjustment": 0,
    "evidence_coverage": 0,
    "findings": [],
    "missing_information": [],
    "summary": "",
}


def render_fundamental_view(
    assessment: Optional[FundamentalAssessmentResult],
) -> dict[str, Any]:
    """Render a validated fundamental assessment with its citations."""
    if assessment is None:
        return dict(NEUTRAL_FUNDAMENTAL_VIEW)

    response = assessment.response
    if response.status != "completed":
        return {**NEUTRAL_FUNDAMENTAL_VIEW, "status": response.status}

    findings = (*response.findings, *response.contradictions, *response.material_red_flags)
    return {
        "status": response.status,
        "overall_signal": response.overall_signal,
        "proposed_score_adjustment": response.proposed_score_adjustment,
        "evidence_coverage": response.evidence_coverage,
        "findings": [_render_fundamental_finding(finding) for finding in findings],
        "missing_information": list(response.missing_information),
        "summary": response.summary,
    }


def render_technical_view(assessment: Optional[TechnicalAssessmentResult]) -> dict[str, Any]:
    """Render a `TechnicalAssessmentResult` into the compact JSON shape the
    Decision Synthesizer and Critic prompts interpolate as `{technical_view}`.
    """
    if assessment is None:
        return dict(NEUTRAL_TECHNICAL_VIEW)

    response = assessment.response
    if response.status != "completed":
        return {**NEUTRAL_TECHNICAL_VIEW, "status": response.status}

    return {
        "status": response.status,
        "overall_signal": response.overall_signal,
        "trend_state": response.trend_state,
        "momentum_state": response.momentum_state,
        "proposed_score_adjustment": response.proposed_score_adjustment,
        "findings": [
            _render_technical_finding(finding)
            for finding in (*response.findings, *response.contradictions, *response.risk_flags)
        ],
        "summary": response.summary,
    }


def _render_fundamental_finding(finding: CitedFinding) -> dict[str, Any]:
    return {
        "finding_id": finding.finding_id,
        "category": finding.category,
        "direction": finding.direction,
        "materiality": finding.materiality,
        "claim": finding.claim,
        "metric_ids": list(finding.metric_ids),
        "chunk_ids": list(finding.chunk_ids),
    }


def _render_technical_finding(finding: TechnicalFinding) -> dict[str, Any]:
    return {
        "finding_id": finding.finding_id,
        "category": finding.category,
        "direction": finding.direction,
        "materiality": finding.materiality,
        "claim": finding.claim,
        "metric_ids": list(finding.metric_ids),
    }
