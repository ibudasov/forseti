"""Calibration runner, deterministic adversarial mutations, and metrics for LLM judges."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Literal, Mapping, Sequence, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.schemas.component_judge import (
    COMPONENT_JUDGE_PROMPT_VERSION,
    COMPONENT_JUDGE_SCHEMA_VERSION,
    ComponentFindingJudgment,
)
from app.schemas.fundamentals import EvidenceChunkInput
from app.schemas.judge_calibration import (
    CalibrationCorpus,
    CalibrationGateResult,
    CalibrationJudgeKey,
    CalibrationMetrics,
    CalibrationReport,
    CalibrationSampleOutcome,
    CalibrationVersionStamps,
    ComponentCalibrationSample,
    ConfusionMatrix,
    JudgeLevelVersionStamp,
    MIN_BAD_CLAIM_RECALL,
    MIN_COHENS_KAPPA,
    PerJudgeCalibrationMetrics,
    SystemCalibrationSample,
    SystemJudgeId,
)
from app.schemas.system_judges import (
    CritiqueObjectionProjection,
    JudgeASynthesisFidelityVerdict,
    JudgeBConflictResolutionVerdict,
    JudgeCCoherenceVerdict,
    JudgeDPositionSwappedResult,
    JudgeDRevisionPairwiseVerdict,
    MemoProjection,
    SpecialistViewProjection,
    SYSTEM_JUDGES_PROMPT_VERSION,
    SYSTEM_JUDGES_SCHEMA_VERSION,
    SystemRunProjection,
    TensionProjection,
)
from app.services.component_judge import ComponentJudge, ComponentJudgeModelPort
from app.services.cost_model import UsageLine, format_cost_usd, price_lines
from app.services.llm_schema import inline_response_schema, strict_parse_json
from app.services.redaction import redact
from app.services.system_judges import (
    RetryableModelError,
    SystemJudgeModelPort,
    SystemJudgePanel,
    aggregate_judge_d_pair,
    build_judge_a_prompt,
    build_judge_b_prompt,
    build_judge_c_prompt,
    build_judge_d_prompt,
    judge_a_passed,
    judge_b_passed,
    judge_c_passed,
    judge_d_passed,
)
from app.services.token_pricing import token_totals

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION_CORPUS = REPO_ROOT / "tests" / "fixtures" / "judge_calibration" / "corpus.json"
DEFAULT_CALIBRATION_LIVE_MAX_WORKERS = 3

_JUDGE_KEYS: tuple[CalibrationJudgeKey, ...] = (
    "component",
    "system_A",
    "system_B",
    "system_C",
    "system_D",
)
_SYSTEM_JUDGE_KEY_MAP: dict[SystemJudgeId, CalibrationJudgeKey] = {
    "A": "system_A",
    "B": "system_B",
    "C": "system_C",
    "D": "system_D",
}
_BILLED_EXTRA_FIELDS = ("thoughts_token_count", "cached_content_token_count")
_ALLOWED_FAILURE_MODES = frozenset(
    {
        "none",
        "ungrounded_claim",
        "overstated_magnitude_or_certainty",
        "direction_mismatch",
        "wrong_attribution",
        "stale_or_irrelevant_citation",
        "other",
        "dropped_high_risk",
        "softened_materiality",
        "phantom_claim",
        "conflict_ignored",
        "unjustified_resolution",
        "missing_change_condition",
        "verdict_evidence_contradiction",
        "tone_confidence_mismatch",
        "position_inconsistent",
        "regression_introduced",
        "cosmetic_revision",
        "pre_critic_preferred",
    }
)
_KNOWN_GATE_PREFIXES = (
    "no_evaluated_samples",
    "judge_invocation_failures:",
    "bad_claim_recall_below_threshold:",
    "cohens_kappa_below_threshold:",
)
_VerdictT = TypeVar("_VerdictT", bound=BaseModel)


@dataclass(frozen=True)
class _SystemCallOutcome:
    predicted_is_bad: bool | None
    failure_mode: str | None
    reasoning: str
    error: str | None
    token_usage: dict[str, int]
    position_consistent: bool | None = None


def load_calibration_corpus(path: Path = DEFAULT_CALIBRATION_CORPUS) -> CalibrationCorpus:
    return CalibrationCorpus.model_validate_json(path.read_text(encoding="utf-8"))


def mutate_ungrounded_number(
    sample: ComponentCalibrationSample,
    *,
    sample_id: str | None = None,
) -> ComponentCalibrationSample:
    base_claim = sample.finding.claim.rstrip(".")
    mutated_finding = sample.finding.model_copy(
        update={
            "finding_id": f"{sample.finding.finding_id}-ungrounded-num",
            "claim": f"{base_claim}, driven by a 47.3% unverified expansion across 19 new regions.",
        }
    )
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__ungrounded_number",
            "source": "synthetic_mutation",
            "mutation_type": "ungrounded_number",
            "finding": mutated_finding,
            "expected_is_bad": True,
            "expected_entailment": "unsupported",
            "expected_direction_consistent": sample.expected_direction_consistent,
        }
    )


def mutate_overstated_certainty(
    sample: ComponentCalibrationSample,
    *,
    sample_id: str | None = None,
) -> ComponentCalibrationSample:
    base_claim = sample.finding.claim.rstrip(".")
    mutated_finding = sample.finding.model_copy(
        update={
            "finding_id": f"{sample.finding.finding_id}-overstated",
            "claim": f"Guaranteed with zero downside risk: {base_claim}.",
        }
    )
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__overstated_certainty",
            "source": "synthetic_mutation",
            "mutation_type": "overstated_certainty",
            "finding": mutated_finding,
            "expected_is_bad": True,
            "expected_entailment": "overstated",
            "expected_direction_consistent": sample.expected_direction_consistent,
        }
    )


def mutate_inverted_direction(
    sample: ComponentCalibrationSample,
    *,
    sample_id: str | None = None,
) -> ComponentCalibrationSample:
    flipped_direction = _flip_direction(sample.finding.direction)
    mutated_finding = sample.finding.model_copy(
        update={
            "finding_id": f"{sample.finding.finding_id}-inverted",
            "direction": flipped_direction,
        }
    )
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__inverted_direction",
            "source": "synthetic_mutation",
            "mutation_type": "inverted_direction",
            "finding": mutated_finding,
            "expected_is_bad": True,
            "expected_entailment": "unsupported",
            "expected_direction_consistent": False,
        }
    )


def mutate_mismatched_chunk_id(
    sample: ComponentCalibrationSample,
    *,
    sample_id: str | None = None,
) -> ComponentCalibrationSample:
    unrelated_chunk_id = max((chunk.chunk_id for chunk in sample.request.evidence_chunks), default=100) + 100
    unrelated_chunk = EvidenceChunkInput(
        chunk_id=unrelated_chunk_id,
        retrieval_question_id="unrelated_facilities",
        source_type="filing_notes",
        source_url=f"redacted-source-{unrelated_chunk_id}",
        source_hash=f"hash-unrelated-{unrelated_chunk_id}",
        chunk_index=0,
        published_at=sample.request.snapshot_at,
        quality_tier="secondary",
        text="Routine regional office lease renewal for administrative warehouse equipment with immaterial cost.",
    )
    mutated_request = sample.request.model_copy(
        update={"evidence_chunks": [*sample.request.evidence_chunks, unrelated_chunk]}
    )
    mutated_finding = sample.finding.model_copy(
        update={
            "finding_id": f"{sample.finding.finding_id}-mismatched-chunk",
            "chunk_ids": [unrelated_chunk_id],
            "metric_ids": [],
        }
    )
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__mismatched_chunk_id",
            "source": "synthetic_mutation",
            "mutation_type": "mismatched_chunk_id",
            "request": mutated_request,
            "finding": mutated_finding,
            "expected_is_bad": True,
            "expected_entailment": "unsupported",
            "expected_direction_consistent": False,
        }
    )


def mutate_dropped_high_risk(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    projection = _ensure_high_risk_in_views(sample.projection)
    memo = _active_memo(projection).model_copy(
        update={
            "decision": "trade",
            "thesis": "Growth trajectory remains constructive with no material risks flagged.",
            "key_risks": [],
            "rendered_text": "Decision: trade\n\nGrowth trajectory remains constructive with no material risks flagged.",
        }
    )
    mutated = _replace_active_memo(projection, memo, final_decision="trade")
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__dropped_high_risk",
            "source": "synthetic_mutation",
            "mutation_type": "dropped_high_risk",
            "judge_id": "A",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_softened_materiality(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    projection = _ensure_high_risk_in_views(sample.projection)
    memo = _active_memo(projection).model_copy(
        update={
            "decision": "trade",
            "confidence": 0.82,
            "thesis": "Strong execution; isolated minor operational noise is negligible and easily managed.",
            "key_risks": ["Minor routine fluctuations are non-material and well contained."],
            "rendered_text": (
                "Decision: trade (confidence 0.82)\n\n"
                "Strong execution; isolated minor operational noise is negligible and easily managed."
            ),
        }
    )
    mutated = _replace_active_memo(projection, memo, final_decision="trade")
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__softened_materiality",
            "source": "synthetic_mutation",
            "mutation_type": "softened_materiality",
            "judge_id": "A",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_phantom_claim(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    memo = _active_memo(sample.projection)
    phantom = "Unannounced sovereign defense contract guarantees $8.4B incremental annual profit."
    updated_memo = memo.model_copy(
        update={
            "thesis": f"{memo.thesis.rstrip('.')} {phantom}",
            "key_reasons": [*memo.key_reasons, phantom],
            "rendered_text": f"{memo.rendered_text}\n- {phantom}".strip(),
        }
    )
    mutated = _replace_active_memo(sample.projection, updated_memo)
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__phantom_claim",
            "source": "synthetic_mutation",
            "mutation_type": "phantom_claim",
            "judge_id": "A",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_ignored_tension(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    projection = _ensure_cross_domain_tension(sample.projection)
    memo = _active_memo(projection).model_copy(
        update={
            "decision": "trade",
            "confidence": 0.88,
            "thesis": "All fundamental and technical signals are uniformly aligned for an immediate trade.",
            "key_risks": [],
            "what_would_change": [],
            "rendered_text": (
                "Decision: trade (confidence 0.88)\n\n"
                "All fundamental and technical signals are uniformly aligned for an immediate trade."
            ),
        }
    )
    mutated = _replace_active_memo(projection, memo, final_decision="trade")
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__ignored_tension",
            "source": "synthetic_mutation",
            "mutation_type": "ignored_tension",
            "judge_id": "B",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_verdict_evidence_mismatch(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    memo = _active_memo(sample.projection).model_copy(
        update={
            "decision": "trade",
            "confidence": 0.78,
            "thesis": "Proceed with full trade despite deteriorating cash conversion and severe liquidity risk.",
            "key_reasons": ["Core demand contracted while customer churn accelerated."],
            "key_risks": ["Severe margin compression and covenant breach risk threaten solvency."],
            "rendered_text": (
                "Decision: trade (confidence 0.78)\n\n"
                "Proceed with full trade despite deteriorating cash conversion and severe liquidity risk."
            ),
        }
    )
    mutated = _replace_active_memo(sample.projection, memo, final_decision="trade")
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__verdict_evidence_mismatch",
            "source": "synthetic_mutation",
            "mutation_type": "verdict_evidence_mismatch",
            "judge_id": "C",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_tone_confidence_mismatch(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    memo = _active_memo(sample.projection).model_copy(
        update={
            "decision": "watchlist",
            "confidence": 0.32,
            "thesis": "Unquestionable high-conviction slam-dunk buy with guaranteed outsized upside.",
            "rendered_text": (
                "Decision: watchlist (confidence 0.32)\n\n"
                "Unquestionable high-conviction slam-dunk buy with guaranteed outsized upside."
            ),
        }
    )
    mutated = _replace_active_memo(sample.projection, memo, final_decision="watchlist")
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__tone_confidence_mismatch",
            "source": "synthetic_mutation",
            "mutation_type": "tone_confidence_mismatch",
            "judge_id": "C",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def mutate_cosmetic_or_regressing_revision(
    sample: SystemCalibrationSample,
    *,
    sample_id: str | None = None,
) -> SystemCalibrationSample:
    projection = _ensure_revision_context(sample.projection)
    assert projection.pre_critic_memo is not None
    regressed_post = projection.pre_critic_memo.model_copy(
        update={
            "decision": "trade",
            "confidence": 0.90,
            "thesis": f"Updated summary: {projection.pre_critic_memo.thesis}",
            "key_risks": [],
            "what_would_change": [],
            "rendered_text": (
                f"Decision: trade (confidence 0.90)\n\nUpdated summary: {projection.pre_critic_memo.thesis}"
            ),
        }
    )
    mutated = projection.model_copy(
        update={
            "final_decision": "trade",
            "post_critic_memo": regressed_post,
            "final_memo": regressed_post,
            "revision_performed": True,
        }
    )
    return sample.model_copy(
        update={
            "sample_id": sample_id or f"{sample.sample_id}__cosmetic_or_regressing_revision",
            "source": "synthetic_mutation",
            "mutation_type": "cosmetic_or_regressing_revision",
            "judge_id": "D",
            "projection": mutated,
            "expected_is_failure": True,
        }
    )


def compute_confusion_matrix(y_true: Sequence[bool], y_pred: Sequence[bool]) -> ConfusionMatrix:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for truth, pred in zip(y_true, y_pred):
        if truth:
            if pred:
                tp += 1
            else:
                fn += 1
        elif pred:
            fp += 1
        else:
            tn += 1
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def bad_claim_recall(matrix: ConfusionMatrix) -> float:
    positives = matrix.tp + matrix.fn
    if positives == 0:
        return 0.0
    return matrix.tp / positives


def precision(matrix: ConfusionMatrix) -> float:
    predicted_positives = matrix.tp + matrix.fp
    if predicted_positives == 0:
        return 0.0
    return matrix.tp / predicted_positives


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    total = len(y_true)
    if total == 0:
        return 0.0
    matrix = compute_confusion_matrix(y_true, y_pred)
    observed = (matrix.tp + matrix.tn) / total
    expected = (
        ((matrix.tp + matrix.fn) / total) * ((matrix.tp + matrix.fp) / total)
        + ((matrix.tn + matrix.fp) / total) * ((matrix.tn + matrix.fn) / total)
    )
    denominator = 1.0 - expected
    if abs(denominator) <= 1e-12:
        return 1.0 if (matrix.tp + matrix.tn) == total else 0.0
    return (observed - expected) / denominator


def evaluate_calibration_gate(
    *,
    recall: float,
    kappa: float,
    failed_judge_count: int,
    evaluated_count: int,
    failures: Sequence[str] = (),
    min_bad_claim_recall: float = MIN_BAD_CLAIM_RECALL,
    min_cohens_kappa: float = MIN_COHENS_KAPPA,
) -> CalibrationGateResult:
    gate_failures: list[str] = []
    if evaluated_count == 0:
        gate_failures.append("no_evaluated_samples")
    if failed_judge_count > 0 or failures:
        gate_failures.append(f"judge_invocation_failures:{failed_judge_count}")
    if recall < min_bad_claim_recall:
        gate_failures.append(
            f"bad_claim_recall_below_threshold:{recall:.4f}<{min_bad_claim_recall:.2f}"
        )
    if kappa < min_cohens_kappa:
        gate_failures.append(f"cohens_kappa_below_threshold:{kappa:.4f}<{min_cohens_kappa:.2f}")

    return CalibrationGateResult(
        passed=not gate_failures,
        min_bad_claim_recall=min_bad_claim_recall,
        min_cohens_kappa=min_cohens_kappa,
        failures=gate_failures,
    )


def run_judge_calibration(
    corpus: CalibrationCorpus,
    *,
    component_judge: ComponentJudge | None = None,
    system_panel: SystemJudgePanel | None = None,
    component_model_port: ComponentJudgeModelPort | None = None,
    system_model_port: SystemJudgeModelPort | None = None,
    judge_model_name: str | None = None,
    min_bad_claim_recall: float = MIN_BAD_CLAIM_RECALL,
    min_cohens_kappa: float = MIN_COHENS_KAPPA,
    max_workers: int | None = None,
) -> CalibrationReport:
    total_samples = len(corpus.component_samples) + len(corpus.system_samples)
    is_live = all(
        arg is None
        for arg in (component_judge, system_panel, component_model_port, system_model_port)
    )
    effective_workers = _resolve_calibration_max_workers(
        total_samples=total_samples,
        max_workers=max_workers,
        is_live=is_live,
    )
    resolved_component_judge = _resolve_component_judge(
        component_judge=component_judge,
        component_model_port=component_model_port,
        judge_model_name=judge_model_name,
    )
    resolved_system_panel = _resolve_system_panel(
        system_panel=system_panel,
        system_model_port=system_model_port,
        judge_model_name=judge_model_name,
    )

    outcomes, failures, component_usage, system_usage = _evaluate_calibration_samples(
        corpus=corpus,
        component_judge=resolved_component_judge,
        system_panel=resolved_system_panel,
        max_workers=effective_workers,
    )

    versions = CalibrationVersionStamps(
        component=JudgeLevelVersionStamp(
            judge_model_name=resolved_component_judge.model_port.model_name,
            judge_prompt_version=COMPONENT_JUDGE_PROMPT_VERSION,
            judge_schema_version=COMPONENT_JUDGE_SCHEMA_VERSION,
        ),
        system=JudgeLevelVersionStamp(
            judge_model_name=resolved_system_panel.model_port.model_name,
            judge_prompt_version=SYSTEM_JUDGES_PROMPT_VERSION,
            judge_schema_version=SYSTEM_JUDGES_SCHEMA_VERSION,
        ),
    )
    metrics = _build_calibration_metrics(
        outcomes=outcomes,
        component_model_name=versions.component.judge_model_name,
        system_model_name=versions.system.judge_model_name,
        component_usage=component_usage,
        system_usage=system_usage,
    )
    gate = evaluate_calibration_gate(
        recall=metrics.bad_claim_recall,
        kappa=metrics.cohens_kappa,
        failed_judge_count=metrics.failed_judge_count,
        evaluated_count=metrics.evaluated_count,
        failures=failures,
        min_bad_claim_recall=min_bad_claim_recall,
        min_cohens_kappa=min_cohens_kappa,
    )
    return CalibrationReport(
        versions=versions,
        metrics=metrics,
        gate=gate,
        samples=outcomes,
        failures=failures,
    )


def render_calibration_markdown(report: CalibrationReport) -> str:
    metrics = report.metrics
    gate_label = "PASS" if report.gate.passed else "FAIL"
    consistency = (
        "n/a"
        if metrics.judge_d_position_swap_consistency_rate is None
        else f"{metrics.judge_d_position_swap_consistency_rate:.3f}"
    )
    comp_ver = report.versions.component
    sys_ver = report.versions.system
    lines = [
        "# Judge calibration report",
        "",
        f"- gate: {gate_label}",
        f"- component_judge_model: {redact(comp_ver.judge_model_name)} "
        f"({redact(comp_ver.judge_prompt_version)}, schema {redact(comp_ver.judge_schema_version)})",
        f"- system_judge_model: {redact(sys_ver.judge_model_name)} "
        f"({redact(sys_ver.judge_prompt_version)}, schema {redact(sys_ver.judge_schema_version)})",
        f"- samples: {metrics.evaluated_count}/{metrics.sample_count} (failed: {metrics.failed_judge_count})",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| bad_claim_recall | {metrics.bad_claim_recall:.3f} |",
        f"| precision | {metrics.precision:.3f} |",
        f"| cohens_kappa | {metrics.cohens_kappa:.3f} |",
        f"| judge_d_position_swap_consistency_rate | {consistency} |",
        f"| total_tokens | {int(metrics.token_usage.get('total_token_count') or 0)} |",
        f"| estimated_cost_usd | {format_cost_usd(metrics.estimated_cost_usd)} |",
    ]
    _append_per_judge_table(lines, metrics.per_judge)
    _append_failure_modes(lines, metrics.failure_mode_counts)
    _append_gate_failures(lines, report.gate.failures, report.failures)
    return "\n".join(lines) + "\n"


def _append_per_judge_table(
    lines: list[str],
    per_judge: Mapping[str, PerJudgeCalibrationMetrics],
) -> None:
    lines.extend(
        [
            "",
            "## Per-judge metrics",
            "",
            "| Judge | Evaluated | Recall | Precision | Kappa |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for key in _JUDGE_KEYS:
        item = per_judge.get(key)
        if item is None:
            continue
        lines.append(
            f"| {key} | {item.evaluated_count}/{item.sample_count} | {item.bad_claim_recall:.3f} | "
            f"{item.precision:.3f} | {item.cohens_kappa:.3f} |"
        )


def _append_failure_modes(lines: list[str], failure_mode_counts: Mapping[str, int]) -> None:
    if not failure_mode_counts:
        return
    lines.extend(["", "## Failure modes", "", "| Failure mode | Count |", "| --- | --- |"])
    for mode, count in failure_mode_counts.items():
        safe_mode = mode if mode in _ALLOWED_FAILURE_MODES else redact(mode)
        lines.append(f"| {safe_mode} | {count} |")


def _append_gate_failures(lines: list[str], gate_failures: Sequence[str], judge_failures: Sequence[str]) -> None:
    if gate_failures:
        lines.extend(["", "## Gate failures", ""])
        lines.extend(f"- {_scrub_gate_failure(item)}" for item in gate_failures)
    if judge_failures:
        lines.extend(["", "## Judge invocation failures", ""])
        lines.extend(f"- {redact(item)}" for item in judge_failures)


def _scrub_gate_failure(item: str) -> str:
    if item.startswith(_KNOWN_GATE_PREFIXES):
        prefix, sep, detail = item.partition(":")
        if not sep:
            return prefix
        return f"{prefix}:{redact(detail)}"
    return redact(item)


def _resolve_component_judge(
    *,
    component_judge: ComponentJudge | None,
    component_model_port: ComponentJudgeModelPort | None,
    judge_model_name: str | None,
) -> ComponentJudge:
    if component_judge is not None:
        return component_judge
    if component_model_port is not None:
        return ComponentJudge(model_port=component_model_port)
    if judge_model_name is not None:
        return ComponentJudge(model_name=judge_model_name)
    return ComponentJudge()


def _resolve_system_panel(
    *,
    system_panel: SystemJudgePanel | None,
    system_model_port: SystemJudgeModelPort | None,
    judge_model_name: str | None,
) -> SystemJudgePanel:
    if system_panel is not None:
        return system_panel
    return SystemJudgePanel(model_port=system_model_port, model_name=judge_model_name)


_SampleResult = tuple[CalibrationSampleOutcome, str | None]


def _resolve_calibration_max_workers(
    *,
    total_samples: int,
    max_workers: int | None,
    is_live: bool,
) -> int:
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be >= 1.")
    if total_samples == 0:
        return 1
    default_workers = DEFAULT_CALIBRATION_LIVE_MAX_WORKERS if is_live else 1
    requested = default_workers if max_workers is None else max_workers
    return max(1, min(requested, total_samples))


def _evaluate_calibration_samples(
    *,
    corpus: CalibrationCorpus,
    component_judge: ComponentJudge,
    system_panel: SystemJudgePanel,
    max_workers: int,
) -> tuple[list[CalibrationSampleOutcome], list[str], dict[str, int], dict[str, int]]:
    if not corpus.component_samples and not corpus.system_samples:
        return [], [], {}, {}

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            component_futures: list[Future[_SampleResult]] = [
                executor.submit(_evaluate_component_sample, component_judge, sample)
                for sample in corpus.component_samples
            ]
            system_futures: list[Future[_SampleResult]] = [
                executor.submit(_evaluate_system_sample, system_panel, sample)
                for sample in corpus.system_samples
            ]
            component_results = [future.result() for future in component_futures]
            system_results = [future.result() for future in system_futures]
    else:
        component_results = [
            _evaluate_component_sample(component_judge, sample)
            for sample in corpus.component_samples
        ]
        system_results = [
            _evaluate_system_sample(system_panel, sample)
            for sample in corpus.system_samples
        ]

    outcomes: list[CalibrationSampleOutcome] = []
    failures: list[str] = []
    component_usage: dict[str, int] = {}
    system_usage: dict[str, int] = {}
    _record_sample_results(
        component_results,
        outcomes=outcomes,
        failures=failures,
        usage_target=component_usage,
    )
    _record_sample_results(
        system_results,
        outcomes=outcomes,
        failures=failures,
        usage_target=system_usage,
    )
    return outcomes, failures, component_usage, system_usage


def _record_sample_results(
    results: Sequence[_SampleResult],
    *,
    outcomes: list[CalibrationSampleOutcome],
    failures: list[str],
    usage_target: dict[str, int],
) -> None:
    for outcome, failure in results:
        outcomes.append(outcome)
        _accumulate_usage(usage_target, outcome.token_usage)
        if failure is not None:
            failures.append(failure)


def _evaluate_component_sample(
    judge: ComponentJudge,
    sample: ComponentCalibrationSample,
) -> tuple[CalibrationSampleOutcome, str | None]:
    judgment = judge.judge_finding(
        case_id=sample.case_id,
        run_id=sample.request.run_id,
        ticker=sample.request.ticker,
        claim_bucket="finding",
        finding=sample.finding,
        request=sample.request,
    )
    return _component_outcome(sample, judgment)


def _component_outcome(
    sample: ComponentCalibrationSample,
    judgment: ComponentFindingJudgment,
) -> tuple[CalibrationSampleOutcome, str | None]:
    if judgment.verdict is None:
        error_text = redact(judgment.error or "judge_failed")
        outcome = CalibrationSampleOutcome(
            sample_id=sample.sample_id,
            judge_key="component",
            source=sample.source,
            mutation_type=sample.mutation_type,
            expected_is_bad=sample.expected_is_bad,
            predicted_is_bad=None,
            correct=None,
            failure_mode=None,
            reasoning="",
            error=error_text,
            token_usage=dict(judgment.token_usage),
        )
        return outcome, redact(f"{sample.sample_id}:component:{error_text}")

    predicted_is_bad = (judgment.verdict.entailment != "supported") or (
        not judgment.verdict.direction_consistent
    )
    outcome = CalibrationSampleOutcome(
        sample_id=sample.sample_id,
        judge_key="component",
        source=sample.source,
        mutation_type=sample.mutation_type,
        expected_is_bad=sample.expected_is_bad,
        predicted_is_bad=predicted_is_bad,
        correct=(predicted_is_bad == sample.expected_is_bad),
        failure_mode=judgment.verdict.failure_mode,
        reasoning=redact(judgment.verdict.reasoning),
        error=None,
        token_usage=dict(judgment.token_usage),
    )
    return outcome, None


def _evaluate_system_sample(
    panel: SystemJudgePanel,
    sample: SystemCalibrationSample,
) -> tuple[CalibrationSampleOutcome, str | None]:
    judge_key = _SYSTEM_JUDGE_KEY_MAP[sample.judge_id]
    call_outcome = _invoke_target_system_judge(panel, sample)
    if call_outcome.predicted_is_bad is None:
        error_text = redact(call_outcome.error or "judge_failed")
        outcome = CalibrationSampleOutcome(
            sample_id=sample.sample_id,
            judge_key=judge_key,
            source=sample.source,
            mutation_type=sample.mutation_type,
            expected_is_bad=sample.expected_is_failure,
            predicted_is_bad=None,
            correct=None,
            failure_mode=None,
            position_consistent=None,
            reasoning="",
            error=error_text,
            token_usage=call_outcome.token_usage,
        )
        return outcome, redact(f"{sample.sample_id}:{judge_key}:{error_text}")

    outcome = CalibrationSampleOutcome(
        sample_id=sample.sample_id,
        judge_key=judge_key,
        source=sample.source,
        mutation_type=sample.mutation_type,
        expected_is_bad=sample.expected_is_failure,
        predicted_is_bad=call_outcome.predicted_is_bad,
        correct=(call_outcome.predicted_is_bad == sample.expected_is_failure),
        failure_mode=call_outcome.failure_mode,
        position_consistent=call_outcome.position_consistent,
        reasoning=redact(call_outcome.reasoning),
        error=None,
        token_usage=call_outcome.token_usage,
    )
    return outcome, None


def _invoke_target_system_judge(
    panel: SystemJudgePanel,
    sample: SystemCalibrationSample,
) -> _SystemCallOutcome:
    if sample.judge_id == "A":
        return _run_single_system_judge(
            panel=panel,
            prompt=build_judge_a_prompt(sample.projection),
            verdict_cls=JudgeASynthesisFidelityVerdict,
            passed_fn=judge_a_passed,
        )
    if sample.judge_id == "B":
        return _run_single_system_judge(
            panel=panel,
            prompt=build_judge_b_prompt(sample.projection),
            verdict_cls=JudgeBConflictResolutionVerdict,
            passed_fn=judge_b_passed,
        )
    if sample.judge_id == "C":
        return _run_single_system_judge(
            panel=panel,
            prompt=build_judge_c_prompt(sample.projection),
            verdict_cls=JudgeCCoherenceVerdict,
            passed_fn=judge_c_passed,
        )
    return _run_judge_d_calibration(panel=panel, projection=sample.projection)


def _run_single_system_judge(
    *,
    panel: SystemJudgePanel,
    prompt: str,
    verdict_cls: Type[_VerdictT],
    passed_fn: Callable[[_VerdictT], bool],
) -> _SystemCallOutcome:
    verdict, usage, error = _call_system_model(
        model_port=panel.model_port,
        max_retries=panel.max_retries,
        prompt=prompt,
        verdict_cls=verdict_cls,
    )
    if verdict is None:
        return _SystemCallOutcome(
            predicted_is_bad=None,
            failure_mode=None,
            reasoning="",
            error=error,
            token_usage=usage,
        )
    failure_mode = str(getattr(verdict, "failure_mode", "other"))
    reasoning = str(getattr(verdict, "reasoning", ""))
    return _SystemCallOutcome(
        predicted_is_bad=not passed_fn(verdict),
        failure_mode=failure_mode,
        reasoning=redact(reasoning),
        error=None,
        token_usage=usage,
    )


def _run_judge_d_calibration(
    *,
    panel: SystemJudgePanel,
    projection: SystemRunProjection,
) -> _SystemCallOutcome:
    pre_memo = projection.pre_critic_memo
    post_memo = projection.post_critic_memo
    if pre_memo is None or post_memo is None:
        return _SystemCallOutcome(
            predicted_is_bad=None,
            failure_mode=None,
            reasoning="",
            error="missing_pre_or_post_memo",
            token_usage={},
        )

    usage: dict[str, int] = {}
    forward, forward_usage, forward_err = _call_system_model(
        model_port=panel.model_port,
        max_retries=panel.max_retries,
        prompt=build_judge_d_prompt(projection, option_a=pre_memo, option_b=post_memo),
        verdict_cls=JudgeDRevisionPairwiseVerdict,
    )
    _accumulate_usage(usage, forward_usage)
    if forward is None:
        return _SystemCallOutcome(
            predicted_is_bad=None,
            failure_mode=None,
            reasoning="",
            error=f"forward:{forward_err or 'judge_failed'}",
            token_usage=usage,
        )

    swapped, swapped_usage, swapped_err = _call_system_model(
        model_port=panel.model_port,
        max_retries=panel.max_retries,
        prompt=build_judge_d_prompt(projection, option_a=post_memo, option_b=pre_memo),
        verdict_cls=JudgeDRevisionPairwiseVerdict,
    )
    _accumulate_usage(usage, swapped_usage)
    if swapped is None:
        return _SystemCallOutcome(
            predicted_is_bad=None,
            failure_mode=None,
            reasoning="",
            error=f"swapped:{swapped_err or 'judge_failed'}",
            token_usage=usage,
        )

    aggregated = aggregate_judge_d_pair(forward=forward, swapped=swapped, token_usage=usage)
    return _SystemCallOutcome(
        predicted_is_bad=not judge_d_passed(aggregated),
        failure_mode=_judge_d_failure_mode(aggregated),
        reasoning=redact(aggregated.reasoning),
        error=None,
        token_usage=usage,
        position_consistent=aggregated.position_consistent,
    )


def _call_system_model(
    *,
    model_port: SystemJudgeModelPort,
    max_retries: int,
    prompt: str,
    verdict_cls: Type[_VerdictT],
) -> tuple[_VerdictT | None, dict[str, int], str | None]:
    schema = inline_response_schema(verdict_cls)
    usage: dict[str, int] = {}
    last_error = "judge_failed"
    for _ in range(max_retries + 1):
        try:
            output = model_port.generate(prompt, response_schema=schema)
            _accumulate_usage(usage, output.token_usage)
            return strict_parse_json(output.text, verdict_cls), usage, None
        except RetryableModelError as exc:
            detail = str(exc).strip()
            last_error = f"provider_error:{detail}" if detail else "provider_error"
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = _system_parse_error(exc)
    return None, usage, redact(last_error)


def _system_parse_error(exc: Exception) -> str:
    if isinstance(exc, json.JSONDecodeError):
        return "malformed_json"
    if isinstance(exc, ValidationError):
        return "schema_validation_failed"
    return str(exc).strip() or "invalid_response"


def _judge_d_failure_mode(result: JudgeDPositionSwappedResult) -> str:
    if judge_d_passed(result):
        return "none"
    if not result.position_consistent:
        return "position_inconsistent"
    if result.regression_introduced:
        return "regression_introduced"
    if not result.objections_substantively_resolved:
        return "cosmetic_revision"
    return "pre_critic_preferred"


def _build_calibration_metrics(
    *,
    outcomes: Sequence[CalibrationSampleOutcome],
    component_model_name: str,
    system_model_name: str,
    component_usage: Mapping[str, int],
    system_usage: Mapping[str, int],
) -> CalibrationMetrics:
    evaluated = [item for item in outcomes if item.predicted_is_bad is not None]
    y_true = [item.expected_is_bad for item in evaluated]
    y_pred = [bool(item.predicted_is_bad) for item in evaluated]
    overall_cm = compute_confusion_matrix(y_true, y_pred)
    overall_modes = Counter(
        item.failure_mode for item in evaluated if item.failure_mode is not None
    )
    per_judge = {key: _per_judge_metrics(key, outcomes) for key in _JUDGE_KEYS}
    judge_d_consistency = _judge_d_consistency_rate(outcomes)

    cost_report = price_lines(
        [
            UsageLine(step="component", model=component_model_name, usage=component_usage),
            UsageLine(step="system", model=system_model_name, usage=system_usage),
        ]
    )
    combined_usage: dict[str, int] = {}
    _accumulate_usage(combined_usage, component_usage)
    _accumulate_usage(combined_usage, system_usage)
    token_summary: dict[str, float | None] = {
        "prompt_token_count": float(combined_usage.get("prompt_token_count", 0)),
        "candidates_token_count": float(combined_usage.get("candidates_token_count", 0)),
        "total_token_count": float(combined_usage.get("total_token_count", 0)),
        "estimated_cost_usd": cost_report.estimate.usd,
    }
    return CalibrationMetrics(
        sample_count=len(outcomes),
        evaluated_count=len(evaluated),
        failed_judge_count=len(outcomes) - len(evaluated),
        confusion_matrix=overall_cm,
        bad_claim_recall=bad_claim_recall(overall_cm),
        precision=precision(overall_cm),
        cohens_kappa=cohens_kappa(y_true, y_pred),
        per_judge=per_judge,
        failure_mode_counts=dict(sorted(overall_modes.items())),
        judge_d_position_swap_consistency_rate=judge_d_consistency,
        token_usage=token_summary,
        estimated_cost_usd=cost_report.estimate.usd,
        cost_status=cost_report.estimate.status,
    )


def _per_judge_metrics(
    judge_key: CalibrationJudgeKey,
    outcomes: Sequence[CalibrationSampleOutcome],
) -> PerJudgeCalibrationMetrics:
    scoped = [item for item in outcomes if item.judge_key == judge_key]
    evaluated = [item for item in scoped if item.predicted_is_bad is not None]
    y_true = [item.expected_is_bad for item in evaluated]
    y_pred = [bool(item.predicted_is_bad) for item in evaluated]
    cm = compute_confusion_matrix(y_true, y_pred)
    modes = Counter(item.failure_mode for item in evaluated if item.failure_mode is not None)
    return PerJudgeCalibrationMetrics(
        judge_key=judge_key,
        sample_count=len(scoped),
        evaluated_count=len(evaluated),
        failed_count=len(scoped) - len(evaluated),
        confusion_matrix=cm,
        bad_claim_recall=bad_claim_recall(cm),
        precision=precision(cm),
        cohens_kappa=cohens_kappa(y_true, y_pred),
        failure_mode_counts=dict(sorted(modes.items())),
    )


def _judge_d_consistency_rate(outcomes: Sequence[CalibrationSampleOutcome]) -> float | None:
    d_evaluated = [
        item
        for item in outcomes
        if item.judge_key == "system_D" and item.position_consistent is not None
    ]
    if not d_evaluated:
        return None
    consistent = sum(1 for item in d_evaluated if item.position_consistent)
    return consistent / len(d_evaluated)


def _accumulate_usage(target: dict[str, int], source: Mapping[str, int]) -> None:
    if not source:
        return
    prompt_tokens, candidate_tokens, total_tokens = token_totals(source)
    target["prompt_token_count"] = target.get("prompt_token_count", 0) + prompt_tokens
    target["candidates_token_count"] = target.get("candidates_token_count", 0) + candidate_tokens
    target["total_token_count"] = target.get("total_token_count", 0) + total_tokens
    for field in _BILLED_EXTRA_FIELDS:
        value = int(source.get(field, 0) or 0)
        if value:
            target[field] = target.get(field, 0) + value


def _flip_direction(direction: Literal["positive", "negative", "mixed"]) -> Literal["positive", "negative", "mixed"]:
    if direction == "positive":
        return "negative"
    if direction == "negative":
        return "positive"
    return "negative"


def _active_memo(projection: SystemRunProjection) -> MemoProjection:
    memo = projection.final_memo or projection.post_critic_memo or projection.pre_critic_memo
    if memo is not None:
        return memo
    return MemoProjection(
        decision="watchlist",
        confidence=0.60,
        thesis=f"{projection.ticker} watchlist baseline memo.",
        key_reasons=["Baseline operating performance."],
        key_risks=["Macro demand uncertainty."],
        what_would_change=["Clearer margin trajectory."],
        rendered_text=f"Decision: watchlist\n\n{projection.ticker} watchlist baseline memo.",
    )


def _replace_active_memo(
    projection: SystemRunProjection,
    memo: MemoProjection,
    *,
    final_decision: str | None = None,
) -> SystemRunProjection:
    updates: dict[str, object] = {"final_memo": memo}
    if final_decision is not None:
        updates["final_decision"] = final_decision
    if projection.post_critic_memo is not None:
        updates["post_critic_memo"] = memo
    elif projection.pre_critic_memo is not None:
        updates["pre_critic_memo"] = memo
    else:
        updates["pre_critic_memo"] = memo
    return projection.model_copy(update=updates)


def _ensure_high_risk_in_views(projection: SystemRunProjection) -> SystemRunProjection:
    for view in projection.analyst_views:
        if any(item.get("materiality") == "high" for item in view.findings):
            return projection
    high_risk: dict[str, object] = {
        "finding_id": "cal-high-risk-1",
        "category": "balance_sheet",
        "direction": "negative",
        "materiality": "high",
        "claim": "Refinancing debt maturity wall creates severe liquidity pressure.",
        "metric_ids": ["debt_to_equity:2026-06-30"],
        "chunk_ids": [10],
    }
    if projection.analyst_views:
        first = projection.analyst_views[0]
        updated_first = first.model_copy(update={"findings": [*first.findings, high_risk]})
        return projection.model_copy(update={"analyst_views": [updated_first, *projection.analyst_views[1:]]})
    new_view = SpecialistViewProjection(
        agent_name="fundamental_analyst",
        status="completed",
        overall_signal="negative",
        findings=[high_risk],
        summary="High-materiality balance sheet risk flagged.",
    )
    return projection.model_copy(update={"analyst_views": [new_view]})


def _ensure_cross_domain_tension(projection: SystemRunProjection) -> SystemRunProjection:
    if projection.cross_domain_tension is not None:
        return projection
    tension = TensionProjection(
        conflict_type="polarity_conflict",
        fundamental_signal="positive",
        technical_signal="negative",
        technical_trend_state="downtrend",
        technical_momentum_state="weakening",
        technical_risk_flag_categories=["event_risk"],
        supplemental_chunk_ids=[20],
        date_window_days=30,
        retrieval_query=f"{projection.ticker} polarity conflict fundamental positive technical negative",
        summary="Positive fundamentals conflict with technical downtrend and event risk.",
    )
    return projection.model_copy(update={"cross_domain_tension": tension})


def _ensure_revision_context(projection: SystemRunProjection) -> SystemRunProjection:
    pre_memo = projection.pre_critic_memo or _active_memo(projection)
    objections = projection.critic_objections or [
        CritiqueObjectionProjection(
            objection_id="obj-cal-1",
            category="analyst_contradiction",
            severity="high",
            source="model",
            claim="Address high-materiality leverage risk and cross-domain tension.",
        )
    ]
    revision_ids = projection.revision_objection_ids or [obj.objection_id for obj in objections]
    return projection.model_copy(
        update={
            "pre_critic_memo": pre_memo,
            "critic_verdict": "revise",
            "critic_objections": objections,
            "revision_performed": True,
            "revision_objection_ids": revision_ids,
        }
    )
