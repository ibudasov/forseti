"""Compact frozen projection builders from AgentRun/AgentRunStep or AnalysisTrace."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping, Sequence, cast

from app.db.models import AgentRun, AgentRunStep
from app.schemas.analyze import AnalysisTrace, AnalyzeResponse, TraceStep
from app.schemas.memo import DecisionMemo
from app.schemas.system_judges import (
    CritiqueObjectionProjection,
    MemoDecision,
    MemoProjection,
    SpecialistViewProjection,
    SystemRunProjection,
    TensionProjection,
)
from app.services.agent_run_dates import resolve_agent_run_as_of_date
from app.services.redaction import redact

_SPECIALIST_AGENTS = frozenset({"fundamental_analyst", "technical_analyst"})
_VALID_DECISIONS = frozenset({"trade", "watchlist", "no_trade"})
_BLOCKING_DIAGNOSIS_STAGES = frozenset({"risk_math", "hard_veto", "data_gate"})
_DIAGNOSIS_KEYS = (
    "stage",
    "rule_id",
    "detail",
    "checklist_score",
    "checklist_max",
    "missing_data",
    "debug_reason",
)
_FINDING_KEYS = (
    "finding_id",
    "category",
    "direction",
    "materiality",
    "claim",
    "metric_ids",
    "chunk_ids",
)
_SUPPLEMENTAL_CHUNK_KEYS = (
    "chunk_id",
    "source_type",
    "quality_tier",
    "published_at",
    "text",
)
_DECISION_LINE_RE = re.compile(
    r"^\s*Decision:\s*(trade|watchlist|no_trade)\b(?:\s*\(\s*confidence\s+([0-9]+(?:\.[0-9]+)?)\s*\))?",
    re.IGNORECASE,
)
_SECTION_HEADERS = {
    "key reasons:": "key_reasons",
    "key risks:": "key_risks",
    "what would change:": "what_would_change",
    "deterministic risk:": "risk_block",
    "risk block:": "risk_block",
}


@dataclass(frozen=True)
class _StepRecord:
    agent_name: str
    status: str
    retries: int
    output: dict[str, Any] | None


@dataclass(frozen=True)
class _RunSummary:
    run_id: str
    ticker: str
    as_of_date: str | None
    final_decision: str | None
    fundamental_effect: Mapping[str, Any] | None
    technical_effect: Mapping[str, Any] | None
    critic_effect: Mapping[str, Any] | None
    synthesizer_effect: Mapping[str, Any] | None
    warnings: Sequence[str] = ()


def build_projection_from_run_steps(
    run: AgentRun,
    steps: Sequence[AgentRunStep],
    *,
    response: AnalyzeResponse | None = None,
) -> SystemRunProjection:
    """Build a compact redacted SystemRunProjection from ORM rows."""
    resolved_date = resolve_agent_run_as_of_date(run)
    envelope = _RunSummary(
        run_id=str(run.run_id),
        ticker=str(run.ticker),
        as_of_date=resolved_date.isoformat() if resolved_date is not None else None,
        final_decision=str(run.final_decision) if run.final_decision is not None else None,
        fundamental_effect=_as_mapping(run.fundamental_agent_effect),
        technical_effect=_as_mapping(run.technical_agent_effect),
        critic_effect=_as_mapping(run.critic_effect),
        synthesizer_effect=_as_mapping(run.synthesizer_effect),
        warnings=_as_str_sequence(run.warnings),
    )
    step_records = [
        _StepRecord(
            agent_name=step.agent_name,
            status=step.status,
            retries=int(step.retries),
            output=step.output if isinstance(step.output, dict) else None,
        )
        for step in sorted(steps, key=lambda item: item.sequence)
    ]
    return _build_projection(envelope, step_records, response=response)


def build_projection_from_trace(
    trace: AnalysisTrace,
    *,
    response: AnalyzeResponse | None = None,
) -> SystemRunProjection:
    """Build a compact redacted SystemRunProjection from an AnalysisTrace."""
    envelope = _RunSummary(
        run_id=trace.run_id,
        ticker=trace.ticker,
        as_of_date=trace.as_of_date.isoformat() if trace.as_of_date is not None else None,
        final_decision=str(trace.final_decision) if trace.final_decision is not None else None,
        fundamental_effect=_model_as_mapping(trace.fundamental_agent_effect),
        technical_effect=_model_as_mapping(trace.technical_agent_effect),
        critic_effect=_model_as_mapping(trace.critic_effect),
        synthesizer_effect=_model_as_mapping(trace.synthesizer_effect),
        warnings=_as_str_sequence(trace.warnings),
    )
    step_records = [_trace_step_record(step) for step in sorted(trace.steps, key=lambda item: item.sequence)]
    return _build_projection(envelope, step_records, response=response)


def _trace_step_record(step: TraceStep) -> _StepRecord:
    return _StepRecord(
        agent_name=step.agent_name,
        status=step.status,
        retries=int(step.retries),
        output=step.output if isinstance(step.output, dict) else None,
    )


def _as_mapping(value: Any) -> Mapping[str, Any] | None:
    return value if isinstance(value, Mapping) else None


def _model_as_mapping(value: Any) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value
    return cast(Mapping[str, Any], value.model_dump(mode="json"))


def _build_projection(
    envelope: _RunSummary,
    steps: Sequence[_StepRecord],
    *,
    response: AnalyzeResponse | None,
) -> SystemRunProjection:
    analyst_views = _extract_specialist_views(steps)
    tension = _extract_tension(steps, ticker=envelope.ticker)
    det_step = _find_step(steps, "deterministic_pipeline")
    synth_step = _find_step(steps, "decision_synthesizer")
    critic_step = _find_step(steps, "critic_guardrail")
    deterministic_warning_codes = _extract_deterministic_warning_codes(
        det_step,
        envelope=envelope,
        response=response,
    )
    deterministic_reasons = _extract_deterministic_reasons(det_step, response=response)
    deterministic_diagnosis = _extract_deterministic_diagnosis(det_step, response=response)
    final_decision = _resolve_final_decision(envelope, response=response)
    baseline_decision = _resolve_baseline_decision(
        envelope,
        synth_step=synth_step,
        critic_step=critic_step,
        final_decision=final_decision,
    )
    revision_performed = _is_revision_performed(envelope, synth_step=synth_step)
    pre_critic_memo = _extract_pre_critic_memo(
        synth_step=synth_step,
        fallback_decision=_normalize_decision(
            _synth_proposed_decision(envelope, synth_step, final_decision)
        ),
        fallback_confidence=_extract_baseline_confidence(synth_step, response=response),
    )
    post_critic_memo = _extract_post_critic_memo(
        revision_performed=revision_performed,
        synth_step=synth_step,
        final_decision=_normalize_decision(final_decision),
        response=response,
    )
    final_memo = _resolve_final_memo(
        pre_critic_memo=pre_critic_memo,
        post_critic_memo=post_critic_memo,
        final_decision=_normalize_decision(final_decision),
        response=response,
    )
    critic_verdict, critic_objections = _extract_critic_details(critic_step)
    revision_objection_ids = _extract_revision_objection_ids(synth_step, critic_step)

    return SystemRunProjection(
        run_id=envelope.run_id,
        ticker=envelope.ticker,
        as_of_date=envelope.as_of_date,
        baseline_decision=baseline_decision,
        final_decision=final_decision,
        deterministic_warning_codes=deterministic_warning_codes,
        deterministic_reasons=deterministic_reasons,
        deterministic_diagnosis=deterministic_diagnosis,
        analyst_views=analyst_views,
        cross_domain_tension=tension,
        pre_critic_memo=pre_critic_memo,
        post_critic_memo=post_critic_memo,
        final_memo=final_memo,
        critic_verdict=critic_verdict,
        critic_objections=critic_objections,
        revision_performed=revision_performed,
        revision_objection_ids=revision_objection_ids,
    )


def _find_step(steps: Sequence[_StepRecord], agent_name: str) -> _StepRecord | None:
    matched: _StepRecord | None = None
    for step in steps:
        if step.agent_name == agent_name:
            matched = step
    return matched


def _extract_specialist_views(steps: Sequence[_StepRecord]) -> list[SpecialistViewProjection]:
    """Select only typed_assessment specialist steps; never fall back to raw state rows."""
    by_agent: dict[str, SpecialistViewProjection] = {}
    for step in steps:
        if step.agent_name not in _SPECIALIST_AGENTS:
            continue
        if not isinstance(step.output, dict) or step.output.get("source") != "typed_assessment":
            continue
        by_agent[step.agent_name] = SpecialistViewProjection(
            agent_name=step.agent_name,
            status=str(step.output.get("status") or step.status),
            overall_signal=str(step.output.get("overall_signal") or "neutral"),
            findings=_sanitize_findings(step.output.get("findings")),
            summary=redact(str(step.output.get("summary") or "")),
        )
    return list(by_agent.values())


def _sanitize_findings(raw_findings: Any) -> list[dict[str, object]]:
    if not isinstance(raw_findings, list):
        return []
    sanitized: list[dict[str, object]] = []
    for item in raw_findings:
        if not isinstance(item, Mapping):
            continue
        sanitized.append({key: _sanitize_finding_value(item[key]) for key in _FINDING_KEYS if key in item})
    return sanitized


def _sanitize_finding_value(value: Any) -> object:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redact(elem) if isinstance(elem, str) else elem for elem in value]
    return value


def _sanitize_supplemental_chunks(raw_chunks: Any) -> list[dict[str, object]]:
    if not isinstance(raw_chunks, list):
        return []
    sanitized: list[dict[str, object]] = []
    for item in raw_chunks:
        if not isinstance(item, Mapping):
            continue
        entry = {
            key: _sanitize_finding_value(item[key])
            for key in _SUPPLEMENTAL_CHUNK_KEYS
            if key in item
        }
        if entry:
            sanitized.append(entry)
    return sanitized


def _extract_tension(steps: Sequence[_StepRecord], *, ticker: str) -> TensionProjection | None:
    step = _find_step(steps, "cross_domain_tension")
    if step is None or not isinstance(step.output, dict):
        return None
    output = step.output
    conflict_type = str(output.get("conflict_type") or "signal_conflict")
    fundamental_signal = str(output.get("fundamental_signal") or "neutral")
    technical_signal = str(output.get("technical_signal") or "neutral")
    retrieval_query, summary = _tension_text_fields(
        output,
        ticker=ticker,
        conflict_type=conflict_type,
        fundamental_signal=fundamental_signal,
        technical_signal=technical_signal,
    )
    return TensionProjection(
        conflict_type=conflict_type,
        fundamental_signal=fundamental_signal,
        technical_signal=technical_signal,
        technical_trend_state=str(output.get("technical_trend_state") or "unknown"),
        technical_momentum_state=str(output.get("technical_momentum_state") or "unknown"),
        technical_risk_flag_categories=[
            redact(cat) for cat in _as_str_list(output.get("technical_risk_flag_categories"))
        ],
        supplemental_chunk_ids=_as_int_list(output.get("supplemental_chunk_ids")),
        supplemental_evidence_chunks=_sanitize_supplemental_chunks(
            output.get("supplemental_evidence_chunks")
        ),
        date_window_days=int(output.get("date_window_days") or 0),
        retrieval_query=retrieval_query,
        summary=summary,
    )


def _tension_text_fields(
    output: Mapping[str, Any],
    *,
    ticker: str,
    conflict_type: str,
    fundamental_signal: str,
    technical_signal: str,
) -> tuple[str, str]:
    raw_query = str(output.get("retrieval_query") or "").strip()
    raw_summary = str(output.get("summary") or "").strip()
    retrieval_query = redact(
        raw_query or f"{ticker} {conflict_type} fundamental {fundamental_signal} technical {technical_signal}"
    )
    summary = redact(
        raw_summary
        or f"Cross-domain {conflict_type}: fundamental={fundamental_signal}, technical={technical_signal}."
    )
    return retrieval_query, summary


def _resolve_final_decision(envelope: _RunSummary, *, response: AnalyzeResponse | None) -> str | None:
    if response is not None:
        return response.decision
    if envelope.final_decision is not None:
        return envelope.final_decision
    if envelope.synthesizer_effect and envelope.synthesizer_effect.get("final_decision"):
        return str(envelope.synthesizer_effect["final_decision"])
    if envelope.critic_effect and envelope.critic_effect.get("final_decision"):
        return str(envelope.critic_effect["final_decision"])
    return None


def _resolve_baseline_decision(
    envelope: _RunSummary,
    *,
    synth_step: _StepRecord | None,
    critic_step: _StepRecord | None,
    final_decision: str | None,
) -> str | None:
    if synth_step and isinstance(synth_step.output, dict) and synth_step.output.get("baseline_decision"):
        return str(synth_step.output["baseline_decision"])
    for effect in (envelope.fundamental_effect, envelope.technical_effect, envelope.critic_effect):
        if effect and effect.get("baseline_decision"):
            return str(effect["baseline_decision"])
    if critic_step and isinstance(critic_step.output, dict) and critic_step.output.get("baseline_decision"):
        return str(critic_step.output["baseline_decision"])
    return final_decision


def _synth_proposed_decision(
    envelope: _RunSummary,
    synth_step: _StepRecord | None,
    final_decision: str | None,
) -> str | None:
    if synth_step and isinstance(synth_step.output, dict):
        memo_response = synth_step.output.get("memo_response")
        if isinstance(memo_response, Mapping) and memo_response.get("proposed_decision"):
            return str(memo_response["proposed_decision"])
    if envelope.synthesizer_effect and envelope.synthesizer_effect.get("proposed_decision"):
        return str(envelope.synthesizer_effect["proposed_decision"])
    return final_decision


def _extract_baseline_confidence(
    synth_step: _StepRecord | None,
    *,
    response: AnalyzeResponse | None,
) -> float | None:
    if synth_step and isinstance(synth_step.output, dict):
        raw_conf = synth_step.output.get("baseline_confidence")
        if isinstance(raw_conf, (int, float)):
            return float(raw_conf)
    if response is not None:
        return float(response.confidence)
    return None


def _is_revision_performed(envelope: _RunSummary, *, synth_step: _StepRecord | None) -> bool:
    if envelope.critic_effect is not None:
        return int(envelope.critic_effect.get("revisions_performed") or 0) > 0
    if synth_step is None or not isinstance(synth_step.output, dict):
        return False
    if synth_step.output.get("revision_guardrail") == "applied":
        return True
    return synth_step.output.get("revision_memo_response") is not None


def _extract_pre_critic_memo(
    *,
    synth_step: _StepRecord | None,
    fallback_decision: MemoDecision,
    fallback_confidence: float | None,
) -> MemoProjection | None:
    if synth_step is None or not isinstance(synth_step.output, dict):
        return None
    output = synth_step.output
    rendered_text = str(output.get("text") or "")
    memo_response = output.get("memo_response")
    if isinstance(memo_response, Mapping):
        return _memo_from_response_mapping(memo_response, rendered_text=rendered_text)
    if not rendered_text.strip():
        return None
    return _parse_legacy_memo_text(
        rendered_text,
        fallback_decision=fallback_decision,
        fallback_confidence=fallback_confidence,
    )


def _extract_post_critic_memo(
    *,
    revision_performed: bool,
    synth_step: _StepRecord | None,
    final_decision: MemoDecision,
    response: AnalyzeResponse | None,
) -> MemoProjection | None:
    if not revision_performed:
        return None
    if synth_step and isinstance(synth_step.output, dict):
        revision_response = synth_step.output.get("revision_memo_response")
        revision_text = str(synth_step.output.get("revision_text") or "")
        if isinstance(revision_response, Mapping):
            return _memo_from_response_mapping(revision_response, rendered_text=revision_text)
        if revision_text.strip():
            return _parse_legacy_memo_text(
                revision_text,
                fallback_decision=final_decision,
                fallback_confidence=response.confidence if response is not None else None,
            )
    if response is not None and response.memo is not None:
        return _memo_from_decision_memo(
            response.memo,
            decision=final_decision,
            confidence=response.confidence,
            rendered_text="",
        )
    return None


def _resolve_final_memo(
    *,
    pre_critic_memo: MemoProjection | None,
    post_critic_memo: MemoProjection | None,
    final_decision: MemoDecision,
    response: AnalyzeResponse | None,
) -> MemoProjection | None:
    if post_critic_memo is not None:
        return post_critic_memo
    if response is not None and response.memo is not None:
        rendered = pre_critic_memo.rendered_text if pre_critic_memo is not None else ""
        return _memo_from_decision_memo(
            response.memo,
            decision=final_decision,
            confidence=response.confidence,
            rendered_text=rendered,
        )
    return pre_critic_memo


def _memo_from_response_mapping(
    payload: Mapping[str, Any],
    *,
    rendered_text: str,
) -> MemoProjection:
    raw_conf = payload.get("confidence")
    confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
    return MemoProjection(
        decision=_normalize_decision(payload.get("proposed_decision")),
        confidence=confidence,
        thesis=redact(str(payload.get("thesis") or "")),
        key_reasons=_extract_claim_list(payload.get("key_reasons")),
        key_risks=_extract_claim_list(payload.get("key_risks")),
        what_would_change=_extract_claim_list(payload.get("what_would_change")),
        rendered_text=redact(rendered_text),
    )


def _memo_from_decision_memo(
    memo: DecisionMemo,
    *,
    decision: MemoDecision,
    confidence: float | None,
    rendered_text: str,
) -> MemoProjection:
    return MemoProjection(
        decision=decision,
        confidence=confidence,
        thesis=redact(memo.thesis),
        key_reasons=[redact(item.claim) for item in memo.key_reasons],
        key_risks=[redact(item.claim) for item in memo.key_risks],
        what_would_change=[redact(item.claim) for item in memo.what_would_change],
        rendered_text=redact(rendered_text),
    )


def _extract_claim_list(raw_items: Any) -> list[str]:
    if not isinstance(raw_items, list):
        return []
    claims: list[str] = []
    for item in raw_items:
        if isinstance(item, Mapping) and "claim" in item:
            claims.append(redact(str(item["claim"])))
        elif isinstance(item, str) and item.strip():
            claims.append(redact(item.strip()))
    return claims


def _parse_legacy_memo_text(
    text: str,
    *,
    fallback_decision: MemoDecision,
    fallback_confidence: float | None = None,
) -> MemoProjection:
    decision = fallback_decision
    confidence = fallback_confidence
    sections: dict[str, list[str]] = {
        "header": [],
        "key_reasons": [],
        "key_risks": [],
        "what_would_change": [],
        "risk_block": [],
    }
    current = "header"
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        header_match = _DECISION_LINE_RE.match(stripped)
        if current == "header" and header_match:
            decision = _normalize_decision(header_match.group(1).lower())
            if header_match.group(2) is not None:
                confidence = float(header_match.group(2))
            continue
        section_name = _match_section_header(stripped)
        if section_name is not None:
            current = section_name
            continue
        _append_section_line(sections[current], stripped, is_bullet_section=current != "header")

    thesis = _build_legacy_thesis(sections["header"], decision=decision)
    return MemoProjection(
        decision=decision,
        confidence=confidence,
        thesis=redact(thesis),
        key_reasons=[redact(item) for item in sections["key_reasons"]],
        key_risks=[redact(item) for item in sections["key_risks"]],
        what_would_change=[redact(item) for item in sections["what_would_change"]],
        rendered_text=redact(text.strip()),
    )


def _match_section_header(line: str) -> str | None:
    lowered = line.lower()
    for prefix, target in _SECTION_HEADERS.items():
        if lowered == prefix or lowered.startswith(prefix):
            return target
    return None


def _append_section_line(bucket: list[str], line: str, *, is_bullet_section: bool) -> None:
    if is_bullet_section and line.startswith(("- ", "* ")):
        cleaned = line[2:].strip()
        if cleaned:
            bucket.append(cleaned)
        return
    bucket.append(line)


def _build_legacy_thesis(header_lines: list[str], *, decision: MemoDecision) -> str:
    cleaned: list[str] = []
    for line in header_lines:
        if line.lower().startswith("thesis:"):
            stripped = line.split(":", maxsplit=1)[1].strip()
            if stripped:
                cleaned.append(stripped)
            continue
        cleaned.append(line)
    if cleaned:
        return " ".join(cleaned)
    return f"Decision remains {decision}."


def _extract_critic_details(
    critic_step: _StepRecord | None,
) -> tuple[str | None, list[CritiqueObjectionProjection]]:
    if critic_step is None or critic_step.status == "skipped" or not isinstance(critic_step.output, dict):
        return None, []
    verdict_raw = critic_step.output.get("verdict")
    verdict = str(verdict_raw) if verdict_raw is not None else None
    raw_objections = critic_step.output.get("objections")
    if not isinstance(raw_objections, list):
        return verdict, []
    objections = [
        _build_critic_objection_projection(item)
        for item in raw_objections
        if isinstance(item, Mapping)
    ]
    return verdict, objections


def _build_critic_objection_projection(item: Mapping[str, Any]) -> CritiqueObjectionProjection:
    return CritiqueObjectionProjection(
        objection_id=str(item.get("objection_code") or item.get("objection_id") or ""),
        category=str(item.get("category") or ""),
        severity=str(item.get("severity") or ""),
        source=str(item.get("source") or ""),
        claim=redact(str(item.get("reason") or item.get("claim") or "")),
    )


def _extract_revision_objection_ids(
    synth_step: _StepRecord | None,
    critic_step: _StepRecord | None,
) -> list[str]:
    if critic_step and isinstance(critic_step.output, dict):
        ids = _as_str_list(critic_step.output.get("revision_objection_ids"))
        if ids:
            return ids
    if synth_step and isinstance(synth_step.output, dict):
        return _as_str_list(synth_step.output.get("revision_objection_ids"))
    return []


def _normalize_decision(value: Any) -> MemoDecision:
    text = str(value).strip().lower() if value is not None else ""
    if text in _VALID_DECISIONS:
        return cast(MemoDecision, text)
    return "no_trade"


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _as_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return [int(item) for item in value if isinstance(item, int)]


def _as_str_sequence(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    return tuple(str(item) for item in value if isinstance(item, str) and item.strip())


def _extract_deterministic_warning_codes(
    det_step: _StepRecord | None,
    *,
    envelope: _RunSummary,
    response: AnalyzeResponse | None,
) -> list[str]:
    if det_step is not None:
        return _warning_codes_from_det_output(det_step.output)
    codes: list[str] = []
    _append_warning_prefixes(codes, envelope.warnings)
    if response is not None:
        _append_warning_prefixes(codes, response.warnings)
        if response.diagnosis is not None:
            rule_id = _blocking_diagnosis_rule_id(
                stage=response.diagnosis.stage,
                rule_id=response.diagnosis.rule_id,
            )
            if rule_id:
                codes.append(rule_id)
    return list(dict.fromkeys(code for code in codes if code))


def _warning_codes_from_det_output(output: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(output, Mapping):
        return []
    codes: list[str] = []
    raw_codes = output.get("warning_codes")
    if isinstance(raw_codes, list):
        codes.extend(redact(item.strip()) for item in raw_codes if isinstance(item, str) and item.strip())
    _append_warning_prefixes(codes, output.get("warnings"))
    diagnosis = output.get("diagnosis")
    if isinstance(diagnosis, Mapping):
        rule_id = _blocking_diagnosis_rule_id(
            stage=diagnosis.get("stage"),
            rule_id=diagnosis.get("rule_id"),
        )
        if rule_id:
            codes.append(rule_id)
    return list(dict.fromkeys(code for code in codes if code))


def _blocking_diagnosis_rule_id(*, stage: Any, rule_id: Any) -> str | None:
    if str(stage or "").strip() not in _BLOCKING_DIAGNOSIS_STAGES:
        return None
    cleaned = str(rule_id or "").strip()
    return redact(cleaned) if cleaned else None


def _append_warning_prefixes(target: list[str], raw_warnings: Any) -> None:
    if not isinstance(raw_warnings, Sequence) or isinstance(raw_warnings, (str, bytes)):
        return
    for item in raw_warnings:
        if not isinstance(item, str):
            continue
        scrubbed = redact(item).strip()
        if not scrubbed:
            continue
        prefix = scrubbed.split(":", 1)[0].strip()
        if prefix:
            target.append(redact(prefix))


def _extract_deterministic_reasons(
    det_step: _StepRecord | None,
    *,
    response: AnalyzeResponse | None,
) -> list[str]:
    raw_reasons: Any = None
    if det_step is not None and isinstance(det_step.output, Mapping) and isinstance(det_step.output.get("reasons"), list):
        raw_reasons = det_step.output.get("reasons")
    elif response is not None:
        raw_reasons = response.reasons
    if not isinstance(raw_reasons, Sequence) or isinstance(raw_reasons, (str, bytes)):
        return []
    cleaned = [redact(item.strip()) for item in raw_reasons if isinstance(item, str) and item.strip()]
    return list(dict.fromkeys(cleaned))


def _extract_deterministic_diagnosis(
    det_step: _StepRecord | None,
    *,
    response: AnalyzeResponse | None,
) -> dict[str, object] | None:
    raw_diag: Any = None
    if det_step is not None and isinstance(det_step.output, Mapping) and "diagnosis" in det_step.output:
        raw_diag = det_step.output.get("diagnosis")
    elif response is not None and response.diagnosis is not None:
        raw_diag = response.diagnosis.model_dump(mode="json")
    if not isinstance(raw_diag, Mapping):
        return None
    return {
        key: _sanitize_finding_value(raw_diag[key])
        for key in _DIAGNOSIS_KEYS
        if key in raw_diag
    }
