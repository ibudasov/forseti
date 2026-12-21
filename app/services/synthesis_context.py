from __future__ import annotations

from datetime import date, datetime
import re
from typing import Sequence

from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import AnalystView, CritiqueObjection, CritiqueRevisionTarget
from app.schemas.fundamentals import EvidenceChunkInput
from app.schemas.synthesis import DecisionSynthesisRequest
from app.schemas.tension import CrossDomainTension
from app.services.decision_synthesizer import build_decision_synthesis_request

_DECISION_RANK = {"no_trade": 0, "watchlist": 1, "trade": 2}
_BLOCKING_DIAGNOSIS_STAGES = frozenset({"risk_math", "hard_veto", "data_gate"})
_REASON_RULE_PREFIX = re.compile(r"^[a-z][a-z0-9_]*$")


def build_synthesis_request(
    *,
    run_id: str,
    response: AnalyzeResponse,
    analyst_views: Sequence[AnalystView],
    as_of_date: date,
    snapshot_at: datetime,
    critic_findings: Sequence[str] = (),
    critic_objections: Sequence[CritiqueObjection] = (),
    revision_objection_ids: Sequence[str] = (),
    revision_targets: Sequence[CritiqueRevisionTarget] = (),
    cross_domain_tension: CrossDomainTension | None = None,
    supplemental_evidence_chunks: Sequence[EvidenceChunkInput] = (),
    known_metric_ids: Sequence[str] = (),
    lock_to_response_decision: bool = False,
) -> DecisionSynthesisRequest:
    """Freeze the current deterministic response and analyst views for one synthesis call.

    Initial synthesis is explanation-only (`allowed_decisions = [response.decision]`);
    Critic-routed revisions allow downgrade-only choices unless locked to a ceiling.
    """
    is_critic_revision = bool(
        critic_findings or critic_objections or revision_objection_ids or revision_targets
    )
    allowed_decisions = (
        [response.decision]
        if (lock_to_response_decision or not is_critic_revision)
        else _decisions_up_to(response.decision)
    )
    return build_decision_synthesis_request(
        run_id=run_id,
        ticker=response.ticker,
        as_of_date=as_of_date,
        snapshot_at=snapshot_at,
        baseline_decision=response.decision,
        baseline_confidence=response.confidence,
        entry_range=response.entry_range,
        stop_loss=response.stop_loss,
        take_profit=response.take_profit,
        risk_reward=response.risk_reward,
        position_size_eur=response.position_size_eur,
        time_stop_at=response.time_stop_at,
        reasons=response.reasons,
        warnings=response.warnings,
        diagnosis=response.diagnosis,
        analyst_views=list(analyst_views),
        known_metric_ids=_known_metric_ids(
            analyst_views,
            response=response,
            as_of_date=as_of_date,
            critic_objections=critic_objections,
            extra_metric_ids=known_metric_ids,
        ),
        known_chunk_ids=_known_chunk_ids(
            analyst_views,
            supplemental_evidence_chunks,
            critic_objections=critic_objections,
        ),
        known_warning_codes=_known_warning_codes(
            response.warnings,
            response.diagnosis,
            critic_objections=critic_objections,
        ),
        critic_findings=list(critic_findings),
        critic_objections=list(critic_objections),
        revision_objection_ids=list(revision_objection_ids),
        revision_targets=list(revision_targets),
        cross_domain_tension=cross_domain_tension,
        supplemental_evidence_chunks=list(supplemental_evidence_chunks),
        allowed_decisions=allowed_decisions,
        max_confidence=response.confidence,
    )


def _decisions_up_to(decision: str) -> list[str]:
    ceiling = _DECISION_RANK[decision]
    return [name for name, rank in _DECISION_RANK.items() if rank <= ceiling]


def _known_metric_ids(
    analyst_views: Sequence[AnalystView],
    *,
    response: AnalyzeResponse | None = None,
    as_of_date: date | None = None,
    critic_objections: Sequence[CritiqueObjection] = (),
    extra_metric_ids: Sequence[str] = (),
) -> list[str]:
    metric_ids = {
        metric_id
        for view in analyst_views
        for finding in view.findings
        for metric_id in finding.metric_ids
    }
    metric_ids.update(
        metric_id
        for objection in critic_objections
        for metric_id in objection.metric_ids
    )
    metric_ids.update(metric_id for metric_id in extra_metric_ids if metric_id.strip())
    if response is not None:
        metric_ids.update(_deterministic_metric_ids(response, as_of_date=as_of_date))
    return sorted(metric_ids)


def _deterministic_metric_ids(response: AnalyzeResponse, *, as_of_date: date | None) -> set[str]:
    metric_ids: set[str] = set()
    for reason in response.reasons:
        if ":" not in reason:
            continue
        prefix = reason.split(":", maxsplit=1)[0].strip()
        if _REASON_RULE_PREFIX.match(prefix):
            metric_ids.add(prefix)
    diagnosis = response.diagnosis
    if diagnosis is not None:
        if diagnosis.rule_id.strip():
            metric_ids.add(diagnosis.rule_id.strip())
            metric_ids.add(f"diagnosis:{diagnosis.rule_id.strip()}")
        if diagnosis.checklist_score is not None:
            metric_ids.add("checklist_score")
            if as_of_date is not None:
                metric_ids.add(f"checklist_score:{as_of_date.isoformat()}")
    return metric_ids


def _known_chunk_ids(
    analyst_views: Sequence[AnalystView],
    supplemental_evidence_chunks: Sequence[EvidenceChunkInput] = (),
    *,
    critic_objections: Sequence[CritiqueObjection] = (),
) -> list[int]:
    chunk_ids = {
        chunk_id
        for view in analyst_views
        for finding in view.findings
        for chunk_id in finding.chunk_ids
    }
    chunk_ids.update(chunk.chunk_id for chunk in supplemental_evidence_chunks)
    chunk_ids.update(
        chunk_id
        for objection in critic_objections
        for chunk_id in objection.chunk_ids
    )
    return sorted(chunk_ids)


def _known_warning_codes(
    warnings: Sequence[str],
    diagnosis: DecisionDiagnosis | None = None,
    *,
    critic_objections: Sequence[CritiqueObjection] = (),
) -> list[str]:
    codes = {warning.split(":", maxsplit=1)[0] for warning in warnings if warning.strip()}
    if (
        diagnosis is not None
        and diagnosis.stage in _BLOCKING_DIAGNOSIS_STAGES
        and diagnosis.rule_id.strip()
    ):
        codes.add(diagnosis.rule_id.strip())
    for objection in critic_objections:
        for code in objection.warning_codes:
            stripped = code.strip()
            if stripped:
                codes.add(stripped)
    return sorted(codes)
