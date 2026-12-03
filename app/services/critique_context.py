from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional, Sequence

from app.rag.embedding import EmbeddingClient
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import AnalystFinding, AnalystView, CritiqueRequest, DraftRecommendation
from app.schemas.fundamentals import (
    EvidenceChunkInput,
    FundamentalAnalysisRequest,
    FundamentalAssessmentResult,
)
from app.schemas.technicals import TechnicalAssessmentResult
from app.schemas.tension import CrossDomainTension
from app.services.context_hash import compute_context_hash
from app.services.fundamental_context import build_fundamental_analysis_request

MAX_EVIDENCE_CHUNKS = 24
MAX_EVIDENCE_CHARACTERS = 60_000
DEFAULT_ALLOWED_ACTIONS = (
    "accept",
    "downgrade_confidence",
    "downgrade_decision",
    "force_no_trade",
    "request_revision",
)


def build_draft_from_response(
    response: AnalyzeResponse,
    *,
    memo: str = "",
    memo_claims: Sequence[str] = (),
    source: Literal["deterministic", "decision_synthesizer"] = "deterministic",
) -> DraftRecommendation:
    return DraftRecommendation(
        decision=response.decision,
        confidence=response.confidence,
        reasons=list(response.reasons),
        warnings=list(response.warnings),
        entry_range=response.entry_range,
        stop_loss=response.stop_loss,
        take_profit=response.take_profit,
        risk_reward=response.risk_reward,
        position_size_eur=response.position_size_eur,
        memo=memo,
        memo_claims=list(memo_claims),
        source=source,
    )


def build_analyst_views(
    *,
    fundamental: FundamentalAssessmentResult | None = None,
    technical: TechnicalAssessmentResult | None = None,
) -> list[AnalystView]:
    views = [
        _build_fundamental_view(fundamental),
        _build_technical_view(technical),
    ]
    return sorted(views, key=lambda view: view.agent_name)


def build_critique_request(
    ticker: str,
    run_id: str,
    *,
    draft: DraftRecommendation,
    analyst_views: Sequence[AnalystView],
    deterministic_warnings: Sequence[str],
    deterministic_diagnosis: DecisionDiagnosis | None = None,
    as_of: date | None = None,
    engine: object | None = None,
    fundamental_request: FundamentalAnalysisRequest | None = None,
    cross_domain_tension: CrossDomainTension | None = None,
    supplemental_evidence_chunks: Sequence[EvidenceChunkInput] = (),
    known_metric_ids: Sequence[str] = (),
    snapshot_at: datetime | None = None,
    embedding_client: Optional[EmbeddingClient] = None,
) -> CritiqueRequest:
    resolved_ticker, resolved_as_of_date, resolved_snapshot_at, base_chunks, context_metric_ids = (
        _resolve_fundamental_context(
            ticker=ticker,
            run_id=run_id,
            as_of=as_of,
            engine=engine,
            fundamental_request=fundamental_request,
            snapshot_at=snapshot_at,
            embedding_client=embedding_client,
        )
    )
    merged_chunks = _deduplicated_chunks(base_chunks, supplemental_evidence_chunks)
    sorted_views = sorted(list(analyst_views), key=lambda view: view.agent_name)
    resolved_metric_ids = _collect_known_metric_ids(
        context_metric_ids=context_metric_ids,
        analyst_views=sorted_views,
        extra_metric_ids=known_metric_ids,
    )
    request = CritiqueRequest(
        run_id=run_id,
        context_hash="pending",
        ticker=resolved_ticker,
        as_of_date=resolved_as_of_date,
        snapshot_at=resolved_snapshot_at,
        draft=draft,
        analyst_views=sorted_views,
        known_metric_ids=resolved_metric_ids,
        evidence_chunks=_cap_evidence_chunks(merged_chunks),
        deterministic_warnings=_deduplicated(deterministic_warnings),
        deterministic_diagnosis=deterministic_diagnosis,
        cross_domain_tension=cross_domain_tension,
        allowed_actions=list(DEFAULT_ALLOWED_ACTIONS),
    )
    payload = request.model_dump(exclude={"context_hash", "run_id", "snapshot_at"})
    if payload.get("cross_domain_tension") is None:
        payload.pop("cross_domain_tension", None)
    return request.model_copy(update={"context_hash": compute_context_hash(payload)})


def _resolve_fundamental_context(
    *,
    ticker: str,
    run_id: str,
    as_of: date | None,
    engine: object | None,
    fundamental_request: FundamentalAnalysisRequest | None,
    snapshot_at: datetime | None,
    embedding_client: Optional[EmbeddingClient],
) -> tuple[str, date, datetime, Sequence[EvidenceChunkInput], list[str]]:
    if fundamental_request is not None:
        return (
            fundamental_request.ticker,
            fundamental_request.as_of_date,
            snapshot_at or fundamental_request.snapshot_at,
            fundamental_request.evidence_chunks,
            _fundamental_metric_ids(fundamental_request),
        )
    builder_kwargs: dict[str, Any] = {
        "ticker": ticker,
        "run_id": run_id,
        "as_of": as_of,
        "engine": engine,
    }
    if snapshot_at is not None:
        builder_kwargs["snapshot_at"] = snapshot_at
    if embedding_client is not None:
        builder_kwargs["embedding_client"] = embedding_client
    context = build_fundamental_analysis_request(**builder_kwargs)
    return (
        context.ticker,
        context.as_of_date,
        context.snapshot_at,
        context.evidence_chunks,
        _fundamental_metric_ids(context),
    )


def _fundamental_metric_ids(context: FundamentalAnalysisRequest) -> list[str]:
    metric_ids = {metric.metric_id for metric in context.deterministic_result.metrics}
    metric_ids.update(
        point.metric_id
        for series in context.metric_series
        for point in [*series.annual, *series.quarterly]
    )
    return sorted(metric_ids)


def _collect_known_metric_ids(
    *,
    context_metric_ids: Sequence[str],
    analyst_views: Sequence[AnalystView],
    extra_metric_ids: Sequence[str],
) -> list[str]:
    metric_ids = set(context_metric_ids)
    metric_ids.update(
        metric_id
        for view in analyst_views
        for finding in view.findings
        for metric_id in finding.metric_ids
    )
    metric_ids.update(metric_id for metric_id in extra_metric_ids if metric_id.strip())
    return sorted(metric_ids)


def _deduplicated_chunks(
    base_chunks: Sequence[EvidenceChunkInput],
    supplemental_chunks: Sequence[EvidenceChunkInput],
) -> list[EvidenceChunkInput]:
    merged: list[EvidenceChunkInput] = []
    seen_ids: set[int] = set()
    for chunk in (*base_chunks, *supplemental_chunks):
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        merged.append(chunk)
    return merged


def _build_fundamental_view(
    fundamental: FundamentalAssessmentResult | None,
) -> AnalystView:
    if fundamental is None:
        return _absent_view("fundamental_analyst")
    response = fundamental.response
    return AnalystView(
        agent_name=response.agent_name,
        status=response.status,
        overall_signal=response.overall_signal,
        findings=[
            *_cited_findings(response.findings, origin="finding"),
            *_cited_findings(response.contradictions, origin="contradiction"),
            *_cited_findings(response.material_red_flags, origin="risk_flag"),
        ],
        summary=response.summary,
    )


def _cited_findings(
    findings: Sequence,
    *,
    origin: Literal["finding", "contradiction", "risk_flag"],
) -> list[AnalystFinding]:
    return [
        AnalystFinding.from_cited_finding(finding, source_agent="fundamental_analyst", origin=origin)
        for finding in findings
    ]


def _build_technical_view(technical: TechnicalAssessmentResult | None) -> AnalystView:
    if technical is None:
        return _absent_view("technical_analyst")
    response = technical.response
    return AnalystView(
        agent_name="technical_analyst",
        status=response.status,
        overall_signal=response.overall_signal,
        findings=[
            *_technical_findings(response.findings, origin="finding"),
            *_technical_findings(response.contradictions, origin="contradiction"),
            *_technical_findings(response.risk_flags, origin="risk_flag"),
        ],
        summary=response.summary,
    )


def _technical_findings(
    findings: Sequence,
    *,
    origin: Literal["finding", "contradiction", "risk_flag"],
) -> list[AnalystFinding]:
    return [AnalystFinding.from_technical_finding(finding, origin=origin) for finding in findings]


def _absent_view(agent_name: Literal["fundamental_analyst", "technical_analyst"]) -> AnalystView:
    return AnalystView(
        agent_name=agent_name,
        status="absent",
        overall_signal="neutral",
        findings=[],
        summary="",
    )


def _cap_evidence_chunks(chunks: Sequence[EvidenceChunkInput]) -> list[EvidenceChunkInput]:
    sorted_chunks = sorted(chunks, key=_evidence_sort_key)[:MAX_EVIDENCE_CHUNKS]
    selected_chunks: list[EvidenceChunkInput] = []
    selected_characters = 0
    for chunk in sorted_chunks:
        next_total = selected_characters + len(chunk.text)
        if next_total > MAX_EVIDENCE_CHARACTERS:
            break
        selected_chunks.append(chunk)
        selected_characters = next_total
    return selected_chunks


def _evidence_sort_key(chunk: EvidenceChunkInput) -> tuple[str, str, str, str, int, int]:
    return (
        chunk.published_at.isoformat() if chunk.published_at is not None else "",
        chunk.retrieval_question_id,
        chunk.source_type,
        chunk.source_hash,
        chunk.chunk_index,
        chunk.chunk_id,
    )


def _deduplicated(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(values))
