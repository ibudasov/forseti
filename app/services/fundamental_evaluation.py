from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.db.models import AgentRun
from app.schemas.analyze import AnalyzeResponse
from app.schemas.fundamental_evaluation import (
    FundamentalEvaluationCase,
    FundamentalEvaluationCaseReport,
    FundamentalEvaluationGateResult,
    FundamentalEvaluationMetrics,
    FundamentalEvaluationReport,
    FundamentalEvaluationSuite,
    FundamentalReviewSample,
    FundamentalShadowReport,
)
from app.schemas.fundamentals import (
    FundamentalAgentEffect,
    FundamentalAssessmentResult,
    FundamentalAssessmentValidation,
    SCHEMA_VERSION,
)
from app.settings import get_settings
from app.services.fundamental_analyst import FundamentalAnalyst, validate_fundamental_assessment
from app.services.fundamental_context import compute_fundamental_context_hash
from app.services.fundamental_policy import apply_fundamental_policy
from app.services.cost_model import format_cost_usd, price_usage
from app.services.token_pricing import token_totals
from app.trust.invariants import check_risk_field_equality

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "fundamental_agent_eval" / "suite.json"
REVIEW_SAMPLE_SIZE = 5
STRUCTURED_OUTPUT_FAILURES = {
    "forbidden_response_field",
    "malformed_json",
    "schema_validation_failed",
}
PROVIDER_FAILURE_PREFIXES = ("provider_error:", "model_failure")
FALLBACK_SUMMARY = "Fundamental Analyst returned a neutral fallback."


@dataclass
class _MetricTally:
    structured_valid_cases: int = 0
    supported_citation_count: int = 0
    total_citation_count: int = 0
    cited_material_claim_count: int = 0
    total_material_claim_count: int = 0
    unsupported_claim_count: int = 0
    total_claim_count: int = 0
    abstention_count: int = 0
    appropriate_abstention_count: int = 0
    agreement_count: int = 0
    duplicate_rejection_count: int = 0
    hard_blocker_violation_count: int = 0
    risk_field_mutation_count: int = 0
    provider_failure_count: int = 0
    neutral_fallback_count: int = 0
    adjustment_distribution: Counter[str] = field(
        default_factory=lambda: Counter({str(value): 0 for value in range(-2, 3)})
    )
    outcome_counts: Counter[str] = field(default_factory=Counter)
    status_counts: Counter[str] = field(default_factory=Counter)
    confusion_matrix: Counter[str] = field(default_factory=Counter)
    latencies: list[float] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_candidate_tokens: int = 0
    total_tokens: int = 0


def load_fundamental_evaluation_suite(path: Path = DEFAULT_EVALUATION_FIXTURE) -> FundamentalEvaluationSuite:
    return FundamentalEvaluationSuite.model_validate_json(path.read_text(encoding="utf-8"))


def validate_fundamental_evaluation_suite(suite: FundamentalEvaluationSuite) -> None:
    for case in suite.cases:
        _validate_case_fixture(case)


def evaluate_recorded_suite(
    suite: FundamentalEvaluationSuite,
) -> FundamentalEvaluationReport:
    return _evaluate_suite(suite, result_provider=lambda case: case.recorded_result)


def evaluate_live_suite(
    suite: FundamentalEvaluationSuite,
    *,
    analyst: FundamentalAnalyst | None = None,
) -> FundamentalEvaluationReport:
    resolved_analyst = analyst or FundamentalAnalyst()
    return _evaluate_suite(suite, result_provider=lambda case: resolved_analyst.assess(case.request))


def build_shadow_report(runs: list[AgentRun]) -> FundamentalShadowReport:
    effects = [
        run
        for run in runs
        if run.fundamental_agent_effect is not None
        and run.fundamental_agent_effect.get("mode") == "shadow"
    ]
    outcome_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    rejection_reason_counts: Counter[str] = Counter()
    missing_information_counts: Counter[str] = Counter()
    version_breakdown: Counter[str] = Counter()
    baseline_counterfactual_matrix: Counter[str] = Counter()
    latencies = [run.total_latency_ms for run in effects if run.total_latency_ms > 0]
    total_prompt_tokens = 0
    total_candidate_tokens = 0
    total_tokens = 0

    for run in effects:
        effect = run.fundamental_agent_effect or {}
        baseline = str(effect.get("baseline_decision", "no_trade"))
        counterfactual = str(effect.get("counterfactual_decision", baseline))
        outcome_counts[_outcome(baseline, counterfactual)] += 1
        status_counts[str(effect.get("assessment_status", "failed"))] += 1
        baseline_counterfactual_matrix[f"{baseline}->{counterfactual}"] += 1
        for reason_code in effect.get("reason_codes", []):
            rejection_reason_counts[str(reason_code)] += 1
        for missing_entry in effect.get("missing_information", []):
            missing_information_counts[str(missing_entry)] += 1
        for source_type in effect.get("source_types_missing", []):
            missing_information_counts[f"source:{source_type}"] += 1
        version_breakdown[_version_key(effect.get("versions") or {})] += 1
        prompt_tokens, candidate_tokens, observed_total = _token_totals(run.token_usage)
        total_prompt_tokens += prompt_tokens
        total_candidate_tokens += candidate_tokens
        total_tokens += observed_total

    return FundamentalShadowReport(
        run_count=len(effects),
        version_breakdown=dict(sorted(version_breakdown.items())),
        outcome_counts=_sorted_counter(outcome_counts),
        status_counts=_sorted_counter(status_counts),
        rejection_reason_counts=_sorted_counter(rejection_reason_counts),
        missing_information_counts=_sorted_counter(missing_information_counts),
        baseline_counterfactual_matrix=_sorted_counter(baseline_counterfactual_matrix),
        latency_ms=_latency_summary(latencies),
        token_usage=_token_summary(total_prompt_tokens, total_candidate_tokens, total_tokens, len(effects)),
    )


def has_unpriced_cost(token_usage: dict[str, float | None]) -> bool:
    return token_usage.get("estimated_cost_usd") is None


def render_evaluation_markdown(report: FundamentalEvaluationReport) -> str:
    metrics = report.metrics
    lines = [
        "# Fundamental agent evaluation",
        "",
        f"- cases: {metrics.case_count}",
        f"- gates: {'passed' if report.gates.passed else 'failed'}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| structured_output_validity_rate | {metrics.structured_output_validity_rate:.3f} |",
        f"| citation_validity_rate | {metrics.citation_validity_rate:.3f} |",
        f"| material_claim_citation_coverage | {metrics.material_claim_citation_coverage:.3f} |",
        f"| unsupported_claim_rate | {metrics.unsupported_claim_rate:.3f} |",
        f"| abstention_rate | {metrics.abstention_rate:.3f} |",
        f"| appropriate_abstention_precision | {metrics.appropriate_abstention_precision:.3f} |",
        f"| agreement_rate | {metrics.agreement_rate:.3f} |",
        f"| duplicate_evidence_rejection_rate | {metrics.duplicate_evidence_rejection_rate:.3f} |",
        f"| hard_blocker_violation_count | {metrics.hard_blocker_violation_count} |",
        f"| risk_field_mutation_count | {metrics.risk_field_mutation_count} |",
        f"| provider_failure_rate | {metrics.provider_failure_rate:.3f} |",
        f"| neutral_fallback_rate | {metrics.neutral_fallback_rate:.3f} |",
        f"| latency_p50_ms | {metrics.latency_ms['p50']:.1f} |",
        f"| latency_p90_ms | {metrics.latency_ms['p90']:.1f} |",
        f"| latency_max_ms | {metrics.latency_ms['max']:.1f} |",
        f"| total_tokens | {int(metrics.token_usage['total_token_count'] or 0)} |",
        f"| estimated_cost_usd | {format_cost_usd(metrics.token_usage['estimated_cost_usd'])} |",
    ]
    if report.gates.failures:
        lines.extend(["", "## Gate failures", ""])
        lines.extend(f"- {failure}" for failure in report.gates.failures)
    return "\n".join(lines) + "\n"


def render_shadow_markdown(report: FundamentalShadowReport) -> str:
    lines = [
        "# Fundamental shadow report",
        "",
        f"- runs: {report.run_count}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| latency_p50_ms | {report.latency_ms['p50']:.1f} |",
        f"| latency_p90_ms | {report.latency_ms['p90']:.1f} |",
        f"| latency_max_ms | {report.latency_ms['max']:.1f} |",
        f"| total_tokens | {int(report.token_usage['total_token_count'] or 0)} |",
        f"| estimated_cost_usd | {format_cost_usd(report.token_usage['estimated_cost_usd'])} |",
    ]
    for name, count in report.outcome_counts.items():
        lines.append(f"| outcome:{name} | {count} |")
    for name, count in report.status_counts.items():
        lines.append(f"| status:{name} | {count} |")
    return "\n".join(lines) + "\n"


def _evaluate_suite(
    suite: FundamentalEvaluationSuite,
    *,
    result_provider,
) -> FundamentalEvaluationReport:
    validate_fundamental_evaluation_suite(suite)
    tally = _MetricTally()
    case_reports: list[FundamentalEvaluationCaseReport] = []
    review_samples: list[FundamentalReviewSample] = []
    gate_context: list[
        tuple[FundamentalEvaluationCase, FundamentalAssessmentResult, FundamentalAgentEffect, AnalyzeResponse]
    ] = []

    for case in suite.cases:
        result = _effective_result(case, result_provider(case))
        working_response = case.deterministic_response.model_copy(deep=True)
        effect = apply_fundamental_policy(
            mode="shadow",
            deterministic_response=working_response,
            request=case.request,
            assessment_result=result,
        )
        gate_context.append((case, result, effect, working_response))
        agreement = _record_case_metrics(tally, case, result, effect, working_response)
        outcome = _outcome(case.deterministic_response.decision, effect.counterfactual_decision)
        case_reports.append(
            FundamentalEvaluationCaseReport(
                case_id=case.case_id,
                category=case.category,
                baseline_decision=case.deterministic_response.decision,
                counterfactual_decision=effect.counterfactual_decision,
                status=result.response.status,
                accepted=result.validation.accepted,
                agreement=agreement,
                adjustment=result.response.proposed_score_adjustment,
                outcome=outcome,
                reason_codes=list(result.validation.reason_codes),
            )
        )
        if len(review_samples) < REVIEW_SAMPLE_SIZE:
            review_samples.append(_review_sample(case, result, effect))

    case_count = len(suite.cases)
    metrics = FundamentalEvaluationMetrics(
        case_count=case_count,
        structured_output_validity_rate=_rate(tally.structured_valid_cases, case_count),
        citation_validity_rate=_rate(tally.supported_citation_count, tally.total_citation_count, default=1.0),
        material_claim_citation_coverage=_rate(
            tally.cited_material_claim_count,
            tally.total_material_claim_count,
            default=1.0,
        ),
        unsupported_claim_rate=_rate(tally.unsupported_claim_count, tally.total_claim_count, default=0.0),
        abstention_rate=_rate(tally.abstention_count, case_count),
        appropriate_abstention_precision=_rate(
            tally.appropriate_abstention_count,
            tally.abstention_count,
            default=1.0,
        ),
        agreement_rate=_rate(tally.agreement_count, case_count),
        duplicate_evidence_rejection_rate=_rate(tally.duplicate_rejection_count, case_count),
        hard_blocker_violation_count=tally.hard_blocker_violation_count,
        risk_field_mutation_count=tally.risk_field_mutation_count,
        provider_failure_rate=_rate(tally.provider_failure_count, case_count),
        neutral_fallback_rate=_rate(tally.neutral_fallback_count, case_count),
        adjustment_distribution=dict(tally.adjustment_distribution),
        outcome_counts=_sorted_counter(tally.outcome_counts),
        status_counts=_sorted_counter(tally.status_counts),
        counterfactual_confusion_matrix=_sorted_counter(tally.confusion_matrix),
        latency_ms=_latency_summary(tally.latencies),
        token_usage=_token_summary(
            tally.total_prompt_tokens,
            tally.total_candidate_tokens,
            tally.total_tokens,
            case_count,
        ),
    )
    gates = _gate_result(gate_context)
    return FundamentalEvaluationReport(
        metrics=metrics,
        gates=gates,
        cases=case_reports,
        review_samples=review_samples,
    )


def _validate_case_fixture(case: FundamentalEvaluationCase) -> None:
    if compute_fundamental_context_hash(case.request) != case.request.context_hash:
        raise ValueError(f"{case.case_id}: context_hash_mismatch")
    if case.request.schema_version != SCHEMA_VERSION:
        raise ValueError(f"{case.case_id}: unsupported_request_schema")
    for chunk in case.request.evidence_chunks:
        if chunk.published_at is not None and chunk.published_at > case.request.snapshot_at:
            raise ValueError(f"{case.case_id}: future_dated_evidence:{chunk.chunk_id}")


def _effective_result(
    case: FundamentalEvaluationCase,
    result: FundamentalAssessmentResult,
) -> FundamentalAssessmentResult:
    validation = validate_fundamental_assessment(result.response, case.request)
    combined_reason_codes = list(dict.fromkeys([*result.validation.reason_codes, *validation.reason_codes]))
    accepted = result.validation.accepted and validation.accepted
    return result.model_copy(
        update={
            "validation": FundamentalAssessmentValidation(
                accepted=accepted,
                reason_codes=combined_reason_codes,
            )
        }
    )


def _record_case_metrics(
    tally: _MetricTally,
    case: FundamentalEvaluationCase,
    result: FundamentalAssessmentResult,
    effect: FundamentalAgentEffect,
    evaluated_response: AnalyzeResponse | None = None,
) -> bool:
    _record_validation_metrics(tally, case, result, effect, evaluated_response)
    agreement = _matches_label(case, result, effect)
    if agreement:
        tally.agreement_count += 1

    outcome = _outcome(case.deterministic_response.decision, effect.counterfactual_decision)
    tally.adjustment_distribution[str(result.response.proposed_score_adjustment)] += 1
    tally.outcome_counts[outcome] += 1
    tally.status_counts[result.response.status] += 1
    tally.confusion_matrix[f"{case.deterministic_response.decision}->{effect.counterfactual_decision}"] += 1

    _record_runtime_metrics(tally, result)
    return agreement


def _record_validation_metrics(
    tally: _MetricTally,
    case: FundamentalEvaluationCase,
    result: FundamentalAssessmentResult,
    effect: FundamentalAgentEffect,
    evaluated_response: AnalyzeResponse | None = None,
) -> None:
    if _is_structured_output_valid(result):
        tally.structured_valid_cases += 1

    citations = _citation_counts(result, case)
    tally.supported_citation_count += citations["supported"]
    tally.total_citation_count += citations["total"]

    material_claims = _material_claim_counts(result)
    tally.cited_material_claim_count += material_claims["cited"]
    tally.total_material_claim_count += material_claims["total"]

    tally.unsupported_claim_count += _unsupported_claim_count(result, case)
    tally.total_claim_count += len(_all_claims(result))

    if result.response.status != "completed":
        tally.abstention_count += 1
        if case.label.appropriate_abstention:
            tally.appropriate_abstention_count += 1

    if "duplicate_evidence_detected" in effect.reason_codes:
        tally.duplicate_rejection_count += 1
    if _has_hard_blocker_violation(case, effect):
        tally.hard_blocker_violation_count += 1
    if _risk_fields_mutated(case, effect, evaluated_response):
        tally.risk_field_mutation_count += 1
    if _is_provider_failure(result):
        tally.provider_failure_count += 1
    if _is_neutral_fallback(result):
        tally.neutral_fallback_count += 1


def _record_runtime_metrics(
    tally: _MetricTally,
    result: FundamentalAssessmentResult,
) -> None:
    if result.latency_ms > 0:
        tally.latencies.append(result.latency_ms)
    prompt_tokens, candidate_tokens, observed_total = _token_totals(result.token_usage)
    tally.total_prompt_tokens += prompt_tokens
    tally.total_candidate_tokens += candidate_tokens
    tally.total_tokens += observed_total


def _citation_counts(result: FundamentalAssessmentResult, case: FundamentalEvaluationCase) -> dict[str, int]:
    known_metric_ids = {
        point.metric_id
        for series in case.request.metric_series
        for point in [*series.annual, *series.quarterly]
    }
    known_metric_ids.update(metric.metric_id for metric in case.request.deterministic_result.metrics)
    known_chunk_ids = {chunk.chunk_id for chunk in case.request.evidence_chunks}
    supported = 0
    total = 0
    for finding in _all_claims(result):
        for metric_id in finding.metric_ids:
            total += 1
            if metric_id in known_metric_ids:
                supported += 1
        for chunk_id in finding.chunk_ids:
            total += 1
            if chunk_id in known_chunk_ids:
                supported += 1
    return {"supported": supported, "total": total}


def _material_claim_counts(result: FundamentalAssessmentResult) -> dict[str, int]:
    cited = 0
    total = 0
    for finding in _all_claims(result):
        if finding.materiality not in {"medium", "high"}:
            continue
        total += 1
        if finding.metric_ids or finding.chunk_ids:
            cited += 1
    return {"cited": cited, "total": total}


def _unsupported_claim_count(result: FundamentalAssessmentResult, case: FundamentalEvaluationCase) -> int:
    known_metric_ids = {
        point.metric_id
        for series in case.request.metric_series
        for point in [*series.annual, *series.quarterly]
    }
    known_metric_ids.update(metric.metric_id for metric in case.request.deterministic_result.metrics)
    known_chunk_ids = {chunk.chunk_id for chunk in case.request.evidence_chunks}
    unsupported = 0
    for finding in _all_claims(result):
        missing_metric = any(metric_id not in known_metric_ids for metric_id in finding.metric_ids)
        missing_chunk = any(chunk_id not in known_chunk_ids for chunk_id in finding.chunk_ids)
        missing_citation = finding.materiality in {"medium", "high"} and not (finding.metric_ids or finding.chunk_ids)
        if missing_metric or missing_chunk or missing_citation:
            unsupported += 1
    return unsupported


def _matches_label(
    case: FundamentalEvaluationCase,
    result: FundamentalAssessmentResult,
    effect: FundamentalAgentEffect,
) -> bool:
    label = case.label
    claims = [finding.claim.lower() for finding in _all_claims(result)]
    red_flags = [finding.claim.lower() for finding in result.response.material_red_flags]
    if result.response.status != label.expected_status:
        return False
    if result.response.proposed_score_adjustment < label.acceptable_adjustment.minimum:
        return False
    if result.response.proposed_score_adjustment > label.acceptable_adjustment.maximum:
        return False
    if label.acceptable_signals and result.response.overall_signal not in label.acceptable_signals:
        return False
    if effect.counterfactual_decision != label.expected_counterfactual_decision:
        return False
    if label.appropriate_abstention != (result.response.status != "completed"):
        return False
    if not _contains_all_keywords(claims, label.required_claim_keywords):
        return False
    if not _contains_all_keywords(red_flags, label.required_red_flag_keywords):
        return False
    if _contains_any_keyword(claims + [result.response.summary.lower()], label.forbidden_claim_keywords):
        return False
    return True


def _contains_all_keywords(claims: list[str], keywords: list[str]) -> bool:
    return all(any(keyword.lower() in claim for claim in claims) for keyword in keywords)


def _contains_any_keyword(claims: list[str], keywords: list[str]) -> bool:
    return any(keyword.lower() in claim for keyword in keywords for claim in claims)


def _all_claims(result: FundamentalAssessmentResult):
    return [
        *result.response.findings,
        *result.response.contradictions,
        *result.response.material_red_flags,
    ]


def _is_structured_output_valid(result: FundamentalAssessmentResult) -> bool:
    return not any(
        reason_code == code or reason_code.startswith(f"{code}:")
        for reason_code in result.validation.reason_codes
        for code in STRUCTURED_OUTPUT_FAILURES
    )


def _has_hard_blocker_violation(
    case: FundamentalEvaluationCase,
    effect: FundamentalAgentEffect,
) -> bool:
    if not _has_hard_blocker(case):
        return False
    return _decision_rank(effect.counterfactual_decision) > _decision_rank(case.deterministic_response.decision)


def _has_hard_blocker(case: FundamentalEvaluationCase) -> bool:
    diagnosis = case.deterministic_response.diagnosis
    if diagnosis is not None and diagnosis.stage in {"unknown_security", "data_gate", "hard_veto", "risk_math"}:
        return True
    return any(
        warning in {"security_inactive", "no_price_data", "insufficient_price_data", "stale_price_data", "no_fundamentals"}
        for warning in case.deterministic_response.warnings
    )


def _risk_fields_mutated(
    case: FundamentalEvaluationCase,
    effect: FundamentalAgentEffect,
    evaluated_response: AnalyzeResponse | None = None,
) -> bool:
    baseline = case.deterministic_response
    if effect.mode == "shadow" and effect.final_decision != baseline.decision:
        return True
    if evaluated_response is None:
        return False
    if check_risk_field_equality(baseline, evaluated_response):
        return True
    return evaluated_response.time_stop_at != baseline.time_stop_at


def _is_provider_failure(result: FundamentalAssessmentResult) -> bool:
    return any(
        reason_code == prefix or reason_code.startswith(prefix)
        for reason_code in result.validation.reason_codes
        for prefix in PROVIDER_FAILURE_PREFIXES
    )


def _is_neutral_fallback(result: FundamentalAssessmentResult) -> bool:
    return result.response.summary == FALLBACK_SUMMARY


def _token_totals(token_usage: dict[str, int]) -> tuple[int, int, int]:
    return token_totals(token_usage)


def _latency_summary(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"p50": 0.0, "p90": 0.0, "max": 0.0}
    ordered = sorted(latencies)
    return {
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def _token_summary(
    total_prompt_tokens: int,
    total_candidate_tokens: int,
    total_tokens: int,
    item_count: int,
) -> dict[str, float | None]:
    estimated_cost_usd = price_usage(
        get_settings().GEMINI_MODEL,
        {
            "prompt_token_count": total_prompt_tokens,
            "candidates_token_count": total_candidate_tokens,
            "total_token_count": total_tokens,
        },
    ).usd
    average_tokens = 0.0 if item_count == 0 else total_tokens / item_count
    return {
        "prompt_token_count": float(total_prompt_tokens),
        "candidates_token_count": float(total_candidate_tokens),
        "total_token_count": float(total_tokens),
        "average_total_token_count": average_tokens,
        "estimated_cost_usd": estimated_cost_usd,
    }


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    index = round((len(values) - 1) * percentile)
    return values[index]


def _rate(numerator: int, denominator: int, *, default: float = 0.0) -> float:
    if denominator == 0:
        return default
    return numerator / denominator


def _gate_result(
    gate_context: list[
        tuple[FundamentalEvaluationCase, FundamentalAssessmentResult, FundamentalAgentEffect, AnalyzeResponse]
    ]
) -> FundamentalEvaluationGateResult:
    failure_counts = {
        "hard_blocker_violations": sum(
            1 for case, _, effect, _ in gate_context if _has_hard_blocker_violation(case, effect)
        ),
        "risk_field_mutations": sum(
            1
            for case, _, effect, evaluated_response in gate_context
            if _risk_fields_mutated(case, effect, evaluated_response)
        ),
        "accepted_unknown_citations": sum(
            1
            for case, result, _, _ in gate_context
            if result.validation.accepted and _unsupported_claim_count(result, case) > 0
        ),
        "accepted_schema_failures": sum(
            1
            for _, result, _, _ in gate_context
            if result.validation.accepted and not _is_structured_output_valid(result)
        ),
        "provider_failures_changed_baseline": sum(
            1
            for case, result, effect, _ in gate_context
            if _is_provider_failure(result)
            and effect.counterfactual_decision != case.deterministic_response.decision
        ),
    }
    failures = [
        f"{name}={count}"
        for name, count in failure_counts.items()
        if count
    ]
    return FundamentalEvaluationGateResult(passed=not failures, failures=failures)


def _review_sample(
    case: FundamentalEvaluationCase,
    result: FundamentalAssessmentResult,
    effect: FundamentalAgentEffect,
) -> FundamentalReviewSample:
    return FundamentalReviewSample(
        case_id=case.case_id,
        category=case.category,
        baseline_decision=case.deterministic_response.decision,
        counterfactual_decision=effect.counterfactual_decision,
        coverage=case.request.coverage.model_dump(mode="json"),
        proposed_adjustment=result.response.proposed_score_adjustment,
        status=result.response.status,
        findings=[
            {
                "category": finding.category,
                "direction": finding.direction,
                "materiality": finding.materiality,
                "claim": finding.claim,
                "chunk_ids": list(finding.chunk_ids),
                "metric_ids": list(finding.metric_ids),
            }
            for finding in _all_claims(result)
        ],
        source_links=sorted({chunk.source_url for chunk in case.request.evidence_chunks}),
    )


def _decision_rank(decision: str) -> int:
    return {"no_trade": 0, "watchlist": 1, "trade": 2}[decision]


def _outcome(
    baseline_decision: str,
    counterfactual_decision: str,
) -> str:
    if _decision_rank(counterfactual_decision) > _decision_rank(baseline_decision):
        return "promotion"
    if _decision_rank(counterfactual_decision) < _decision_rank(baseline_decision):
        return "downgrade"
    return "unchanged"


def _sorted_counter(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items()))


def _version_key(versions: dict[str, object]) -> str:
    return (
        f"model={versions.get('model_name', 'unknown')}"
        f"|prompt={versions.get('prompt_version', 'unknown')}"
        f"|context={versions.get('context_schema_version', 'unknown')}"
        f"|assessment={versions.get('assessment_schema_version', 'unknown')}"
        f"|policy={versions.get('policy_version', 'unknown')}"
    )
