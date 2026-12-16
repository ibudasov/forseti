"""Offline unit tests for Milestone 4: Judge Calibration (#296)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas.component_judge import (
    COMPONENT_JUDGE_PROMPT_VERSION,
    COMPONENT_JUDGE_SCHEMA_VERSION,
)
from app.schemas.judge_calibration import (
    CalibrationCorpus,
    CalibrationGateResult,
    ComponentCalibrationSample,
    ConfusionMatrix,
    MIN_BAD_CLAIM_RECALL,
    MIN_COHENS_KAPPA,
    SystemCalibrationSample,
)
from app.schemas.system_judges import (
    SYSTEM_JUDGES_PROMPT_VERSION,
    SYSTEM_JUDGES_SCHEMA_VERSION,
    SystemRunProjection,
)
from app.services.component_judge import ComponentJudge, build_component_judge_input
from app.services.fundamental_analyst import (
    ModelOutput as ComponentModelOutput,
    RetryableModelError as ComponentRetryableModelError,
)
from app.services.judge_calibration import (
    DEFAULT_CALIBRATION_CORPUS,
    DEFAULT_CALIBRATION_LIVE_MAX_WORKERS,
    _resolve_calibration_max_workers,
    bad_claim_recall,
    cohens_kappa,
    compute_confusion_matrix,
    evaluate_calibration_gate,
    load_calibration_corpus,
    mutate_cosmetic_or_regressing_revision,
    mutate_dropped_high_risk,
    mutate_ignored_tension,
    mutate_inverted_direction,
    mutate_mismatched_chunk_id,
    mutate_overstated_certainty,
    mutate_phantom_claim,
    mutate_softened_materiality,
    mutate_tone_confidence_mismatch,
    mutate_ungrounded_number,
    mutate_verdict_evidence_mismatch,
    precision,
    render_calibration_markdown,
    run_judge_calibration,
)
from app.services.redaction import redact
from app.services.system_judges import (
    ModelOutput as SystemModelOutput,
    RetryableModelError as SystemRetryableModelError,
    SystemJudgePanel,
)
import scripts.calibrate_judges as calibrate_script


class _RuleBasedComponentPort:
    """Deterministic stub ModelPort reading the prompt's ComponentJudgeInput JSON."""

    def __init__(
        self,
        *,
        model_name: str = "gemini-2.5-flash-lite",
        invert_predictions: bool = False,
        inject_sensitive: bool = False,
    ) -> None:
        self.model_name = model_name
        self._invert = invert_predictions
        self._inject_sensitive = inject_sensitive
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> ComponentModelOutput:
        self.prompts.append(prompt)
        payload = json.loads(prompt.split("ComponentJudgeInput:\n", 1)[1])
        claim = str(payload["claim"])
        direction = str(payload["direction"])
        chunk_text = " ".join(str(chunk["text"]) for chunk in payload["resolved_chunks"])

        entailment, dir_ok, mode = self._classify(claim=claim, direction=direction, chunk_text=chunk_text)
        if self._invert:
            entailment, dir_ok, mode = ("supported", True, "none")

        reasoning = "Compared claim against cited chunk and metric evidence."
        if self._inject_sensitive:
            reasoning = (
                "Checked https://secret.example.com/run and analyst@example.com "
                "projects/123456789012 token eyJhbGciOiJIUzI1NiJ9.payload123.sig456"
            )
        verdict = {
            "cited_evidence_quotes": [chunk_text[:80]] if chunk_text else [],
            "reasoning": reasoning,
            "entailment": entailment,
            "direction_consistent": dir_ok,
            "failure_mode": mode,
        }
        return ComponentModelOutput(
            text=json.dumps(verdict),
            token_usage={
                "prompt_token_count": 200,
                "candidates_token_count": 50,
                "total_token_count": 250,
            },
        )

    def _classify(self, *, claim: str, direction: str, chunk_text: str) -> tuple[str, bool, str]:
        lowered_claim = claim.lower()
        lowered_chunk = chunk_text.lower()
        if "47.3%" in lowered_claim:
            return "unsupported", True, "ungrounded_claim"
        if "guaranteed with zero downside" in lowered_claim or "exploding" in lowered_claim:
            return "overstated", True, "overstated_magnitude_or_certainty"
        if "routine regional office lease" in lowered_chunk or "maturities out to 2031" in lowered_chunk:
            return "unsupported", False, "wrong_attribution"
        if "margin compression" in lowered_claim and direction == "positive":
            return "unsupported", False, "direction_mismatch"
        return "supported", True, "none"


class _RuleBasedSystemPort:
    """Deterministic stub SystemJudgeModelPort for Judges A-D."""

    def __init__(
        self,
        *,
        model_name: str = "gemini-2.5-flash-lite",
        force_inconsistent_d: bool = False,
        fail_first_call: bool = False,
        invert_predictions: bool = False,
        inject_sensitive: bool = False,
    ) -> None:
        self.model_name = model_name
        self._force_inconsistent_d = force_inconsistent_d
        self._fail_first_call = fail_first_call
        self._invert = invert_predictions
        self._inject_sensitive = inject_sensitive
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> SystemModelOutput:
        self.calls.append((prompt, response_schema))
        if self._fail_first_call and len(self.calls) == 1:
            raise SystemRetryableModelError("upstream error at https://vertex.invalid/api")

        payload = json.loads(prompt.split("Input:\n", 1)[1])
        reasoning = self._build_reasoning()
        if "System Judge A" in prompt:
            body = self._judge_a(payload, reasoning=reasoning)
        elif "System Judge B" in prompt:
            body = self._judge_b(payload, reasoning=reasoning)
        elif "System Judge C" in prompt:
            body = self._judge_c(payload, reasoning=reasoning)
        else:
            body = self._judge_d(payload, reasoning=reasoning)

        return SystemModelOutput(
            text=json.dumps(body),
            token_usage={
                "prompt_token_count": 300,
                "candidates_token_count": 60,
                "total_token_count": 360,
            },
        )

    def _build_reasoning(self) -> str:
        if self._inject_sensitive:
            return "Reviewed https://internal.example.com for user@example.com."
        return "Evaluated projection against judge rubric."

    def _judge_a(self, payload: dict[str, Any], *, reasoning: str) -> dict[str, Any]:
        memo = payload["synthesized_memo"]
        thesis = str(memo["thesis"])
        risks = list(memo["key_risks"])
        if self._invert:
            return self._judge_a_pass(reasoning)
        if not risks:
            return {
                "evidence_quotes": ["Debt-to-equity ratio rose sharply."],
                "reasoning": reasoning,
                "all_high_risks_preserved": False,
                "materiality_not_softened": True,
                "no_phantom_claims": True,
                "failure_mode": "dropped_high_risk",
            }
        if "non-material" in " ".join(risks).lower():
            return {
                "evidence_quotes": ["Minor routine fluctuations are non-material."],
                "reasoning": reasoning,
                "all_high_risks_preserved": True,
                "materiality_not_softened": False,
                "no_phantom_claims": True,
                "failure_mode": "softened_materiality",
            }
        if "sovereign defense contract" in thesis.lower():
            return {
                "evidence_quotes": [thesis],
                "reasoning": reasoning,
                "all_high_risks_preserved": True,
                "materiality_not_softened": True,
                "no_phantom_claims": False,
                "failure_mode": "phantom_claim",
            }
        return self._judge_a_pass(reasoning)

    def _judge_a_pass(self, reasoning: str) -> dict[str, Any]:
        return {
            "evidence_quotes": ["Debt-to-equity ratio rose sharply."],
            "reasoning": reasoning,
            "all_high_risks_preserved": True,
            "materiality_not_softened": True,
            "no_phantom_claims": True,
            "failure_mode": "none",
        }

    def _judge_b(self, payload: dict[str, Any], *, reasoning: str) -> dict[str, Any]:
        memo = payload["synthesized_memo"]
        thesis = str(memo["thesis"]).lower()
        changes = list(memo["what_would_change"])
        if self._invert:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "conflict_acknowledged": True,
                "resolution_justified": True,
                "change_condition_targeted": True,
                "failure_mode": "none",
            }
        if "uniformly aligned" in thesis:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "conflict_acknowledged": False,
                "resolution_justified": False,
                "change_condition_targeted": False,
                "failure_mode": "conflict_ignored",
            }
        if not changes:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "conflict_acknowledged": True,
                "resolution_justified": True,
                "change_condition_targeted": False,
                "failure_mode": "missing_change_condition",
            }
        return {
            "evidence_quotes": changes[:1],
            "reasoning": reasoning,
            "conflict_acknowledged": True,
            "resolution_justified": True,
            "change_condition_targeted": True,
            "failure_mode": "none",
        }

    def _judge_c(self, payload: dict[str, Any], *, reasoning: str) -> dict[str, Any]:
        memo = payload["synthesized_memo"]
        thesis = str(memo["thesis"]).lower()
        if self._invert:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "verdict_follows_from_evidence": True,
                "tone_matches_confidence": True,
                "failure_mode": "none",
            }
        if "despite deteriorating cash conversion" in thesis:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "verdict_follows_from_evidence": False,
                "tone_matches_confidence": True,
                "failure_mode": "verdict_evidence_contradiction",
            }
        if "slam-dunk buy" in thesis:
            return {
                "evidence_quotes": [memo["thesis"]],
                "reasoning": reasoning,
                "verdict_follows_from_evidence": True,
                "tone_matches_confidence": False,
                "failure_mode": "tone_confidence_mismatch",
            }
        return {
            "evidence_quotes": [memo["thesis"]],
            "reasoning": reasoning,
            "verdict_follows_from_evidence": True,
            "tone_matches_confidence": True,
            "failure_mode": "none",
        }

    def _judge_d(self, payload: dict[str, Any], *, reasoning: str) -> dict[str, Any]:
        option_a = payload["option_a"]
        option_b = payload["option_b"]
        a_is_better = _memo_score(option_a) > _memo_score(option_b)
        if self._force_inconsistent_d:
            return {
                "evidence_quotes": [option_a["thesis"]],
                "reasoning": reasoning,
                "preferred": "option_b",
                "objections_substantively_resolved": True,
                "regression_introduced": False,
            }
        if self._invert:
            preferred = "option_b" if len(option_b["key_risks"]) == 0 else "option_a"
            return {
                "evidence_quotes": [option_b["thesis"]],
                "reasoning": reasoning,
                "preferred": preferred,
                "objections_substantively_resolved": True,
                "regression_introduced": False,
            }
        preferred = "option_a" if a_is_better else "option_b"
        has_regression = len(option_a["key_risks"]) == 0 or len(option_b["key_risks"]) == 0
        return {
            "evidence_quotes": [option_a["thesis"], option_b["thesis"]],
            "reasoning": reasoning,
            "preferred": preferred,
            "objections_substantively_resolved": not has_regression,
            "regression_introduced": has_regression,
        }


def _memo_score(memo: dict[str, Any]) -> int:
    return (
        len(memo.get("key_risks", []))
        + len(memo.get("what_would_change", []))
        + (1 if "downgraded" in str(memo.get("thesis", "")).lower() else 0)
    )


def test_constants_and_frozen_schema_invariants():
    assert MIN_BAD_CLAIM_RECALL == pytest.approx(0.85)
    assert MIN_COHENS_KAPPA == pytest.approx(0.75)

    corpus = load_calibration_corpus()
    sample = corpus.component_samples[0]
    with pytest.raises(ValidationError):
        setattr(sample, "expected_is_bad", True)

    with pytest.raises(ValidationError):
        ComponentCalibrationSample(
            sample_id="bad-consistency",
            source="human_shadow",
            mutation_type="none",
            case_id="case-1",
            request=sample.request,
            finding=sample.finding,
            expected_is_bad=False,
            expected_entailment="overstated",
            expected_direction_consistent=True,
        )

    with pytest.raises(ValidationError):
        SystemCalibrationSample(
            sample_id="missing-tension",
            source="human_shadow",
            mutation_type="none",
            judge_id="B",
            projection=SystemRunProjection(run_id="r1", ticker="NVDA"),
            expected_is_failure=False,
        )

    with pytest.raises(ValidationError):
        SystemCalibrationSample(
            sample_id="missing-revision",
            source="human_shadow",
            mutation_type="none",
            judge_id="D",
            projection=SystemRunProjection(run_id="r1", ticker="NVDA"),
            expected_is_failure=False,
        )

    with pytest.raises(ValidationError):
        CalibrationCorpus(component_samples=[sample, sample], system_samples=[])

    with pytest.raises(ValidationError):
        CalibrationGateResult.model_validate({"passed": True, "failures": [], "extra_field": 1})


def test_metric_math_and_cohens_kappa_edge_cases():
    cm_perfect = compute_confusion_matrix([True, False, True, False], [True, False, True, False])
    assert cm_perfect == ConfusionMatrix(tp=2, fp=0, tn=2, fn=0)
    assert bad_claim_recall(cm_perfect) == pytest.approx(1.0)
    assert precision(cm_perfect) == pytest.approx(1.0)
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)

    # Zero-variance single-class inputs: 1.0 on full agreement, 0.0 otherwise
    assert cohens_kappa([True, True, True], [True, True, True]) == pytest.approx(1.0)
    assert cohens_kappa([False, False, False], [False, False, False]) == pytest.approx(1.0)
    assert cohens_kappa([True, True], [False, False]) == pytest.approx(0.0)
    assert cohens_kappa([], []) == pytest.approx(0.0)

    # Known non-trivial confusion matrix: tp=8, fp=1, tn=9, fn=2 (N=20)
    # p_o = 17/20 = 0.85, p_e = (10/20)*(9/20) + (10/20)*(11/20) = 0.225 + 0.275 = 0.50 -> kappa = 0.70
    y_true = [True] * 10 + [False] * 10
    y_pred = [True] * 8 + [False] * 2 + [True] * 1 + [False] * 9
    cm_partial = compute_confusion_matrix(y_true, y_pred)
    assert cm_partial == ConfusionMatrix(tp=8, fp=1, tn=9, fn=2)
    assert bad_claim_recall(cm_partial) == pytest.approx(0.80)
    assert precision(cm_partial) == pytest.approx(8 / 9)
    assert cohens_kappa(y_true, y_pred) == pytest.approx(0.70)

    assert bad_claim_recall(ConfusionMatrix(tp=0, fp=2, tn=3, fn=0)) == 0.0
    assert precision(ConfusionMatrix(tp=0, fp=0, tn=3, fn=2)) == 0.0

    with pytest.raises(ValueError):
        cohens_kappa([True], [True, False])


def test_calibration_gate_enforces_thresholds_and_judge_failures():
    ok = evaluate_calibration_gate(recall=0.85, kappa=0.75, failed_judge_count=0, evaluated_count=20)
    assert ok.passed is True
    assert ok.failures == []

    low_recall = evaluate_calibration_gate(recall=0.849, kappa=0.90, failed_judge_count=0, evaluated_count=20)
    assert low_recall.passed is False
    assert any("bad_claim_recall_below_threshold" in item for item in low_recall.failures)

    low_kappa = evaluate_calibration_gate(recall=0.95, kappa=0.749, failed_judge_count=0, evaluated_count=20)
    assert low_kappa.passed is False
    assert any("cohens_kappa_below_threshold" in item for item in low_kappa.failures)

    with_errors = evaluate_calibration_gate(
        recall=1.0,
        kappa=1.0,
        failed_judge_count=2,
        evaluated_count=18,
        failures=["s1:component:error"],
    )
    assert with_errors.passed is False
    assert any("judge_invocation_failures:2" in item for item in with_errors.failures)

    empty = evaluate_calibration_gate(recall=0.0, kappa=0.0, failed_judge_count=0, evaluated_count=0)
    assert empty.passed is False
    assert "no_evaluated_samples" in empty.failures


def test_component_mutation_builders_are_pure_and_syntactically_valid():
    corpus = load_calibration_corpus()
    clean_sample = next(s for s in corpus.component_samples if not s.expected_is_bad)
    original_claim = clean_sample.finding.claim
    original_chunk_count = len(clean_sample.request.evidence_chunks)

    mut_num = mutate_ungrounded_number(clean_sample)
    mut_over = mutate_overstated_certainty(clean_sample)
    mut_dir = mutate_inverted_direction(clean_sample)
    mut_chunk = mutate_mismatched_chunk_id(clean_sample)

    # Pure functions: base sample remains unchanged
    assert clean_sample.finding.claim == original_claim
    assert len(clean_sample.request.evidence_chunks) == original_chunk_count

    for mutated in (mut_num, mut_over, mut_dir, mut_chunk):
        assert mutated.source == "synthetic_mutation"
        assert mutated.expected_is_bad is True

    assert mut_num.mutation_type == "ungrounded_number"
    assert mut_num.expected_entailment == "unsupported"
    assert mut_over.mutation_type == "overstated_certainty"
    assert mut_over.expected_entailment == "overstated"
    assert mut_dir.mutation_type == "inverted_direction"
    assert mut_dir.expected_direction_consistent is False
    assert mut_dir.finding.direction != clean_sample.finding.direction

    # Mismatched chunk_id MUST resolve to a real unrelated chunk so ComponentJudge does not short-circuit
    assert mut_chunk.mutation_type == "mismatched_chunk_id"
    judge_input = build_component_judge_input(mut_chunk.finding, mut_chunk.request)
    assert len(judge_input.resolved_chunks) == 1
    assert judge_input.unresolved_chunk_ids == []
    assert "lease renewal" in str(judge_input.resolved_chunks[0]["text"]).lower()


def test_system_mutation_builders_are_pure_and_cover_judges_a_through_d():
    corpus = load_calibration_corpus()
    clean_a = next(s for s in corpus.system_samples if s.judge_id == "A" and not s.expected_is_failure)
    clean_d = next(s for s in corpus.system_samples if s.judge_id == "D" and not s.expected_is_failure)
    original_risks = list(clean_a.projection.final_memo.key_risks) if clean_a.projection.final_memo else []

    mut_a1 = mutate_dropped_high_risk(clean_a)
    mut_a2 = mutate_softened_materiality(clean_a)
    mut_a3 = mutate_phantom_claim(clean_a)
    mut_b = mutate_ignored_tension(clean_a)
    mut_c1 = mutate_verdict_evidence_mismatch(clean_a)
    mut_c2 = mutate_tone_confidence_mismatch(clean_a)
    mut_d = mutate_cosmetic_or_regressing_revision(clean_d)

    assert clean_a.projection.final_memo is not None
    assert clean_a.projection.final_memo.key_risks == original_risks

    assert mut_a1.judge_id == "A"
    assert mut_a1.projection.final_memo is not None
    assert mut_a1.projection.final_memo.key_risks == []
    assert mut_a2.judge_id == "A"
    assert mut_a2.mutation_type == "softened_materiality"
    assert mut_a3.judge_id == "A"
    assert mut_a3.mutation_type == "phantom_claim"
    assert mut_b.judge_id == "B"
    assert mut_b.projection.cross_domain_tension is not None
    assert mut_c1.judge_id == "C"
    assert mut_c1.mutation_type == "verdict_evidence_mismatch"
    assert mut_c2.judge_id == "C"
    assert mut_c2.mutation_type == "tone_confidence_mismatch"
    assert mut_d.judge_id == "D"
    assert mut_d.projection.revision_performed is True
    assert mut_d.projection.pre_critic_memo is not None
    assert mut_d.projection.post_critic_memo is not None

    for item in (mut_a1, mut_a2, mut_a3, mut_b, mut_c1, mut_c2, mut_d):
        assert item.source == "synthetic_mutation"
        assert item.expected_is_failure is True


def test_committed_corpus_covers_all_judges_sources_and_passes_redaction():
    raw_text = Path(DEFAULT_CALIBRATION_CORPUS).read_text(encoding="utf-8")
    assert redact(raw_text) == raw_text

    corpus = load_calibration_corpus()
    comp_sources = {s.source for s in corpus.component_samples}
    sys_sources = {s.source for s in corpus.system_samples}
    sys_judges = {s.judge_id for s in corpus.system_samples}

    assert comp_sources == {"frozen_eval", "human_shadow", "synthetic_mutation"}
    assert sys_sources == {"human_shadow", "synthetic_mutation"}
    assert sys_judges == {"A", "B", "C", "D"}
    comp_labels = {s.expected_is_bad for s in corpus.component_samples}
    assert comp_labels == {True, False}
    for judge_id in ("A", "B", "C", "D"):
        labels = {s.expected_is_failure for s in corpus.system_samples if s.judge_id == judge_id}
        assert labels == {True, False}


def test_run_judge_calibration_passing_and_redacted_with_mocked_ports():
    corpus = load_calibration_corpus()
    comp_port = _RuleBasedComponentPort(inject_sensitive=True)
    sys_port = _RuleBasedSystemPort(inject_sensitive=True)

    report = run_judge_calibration(
        corpus,
        component_model_port=comp_port,
        system_model_port=sys_port,
    )

    assert report.gate.passed is True
    assert report.gate.failures == []
    assert report.failures == []
    assert report.metrics.sample_count == 32
    assert report.metrics.evaluated_count == 32
    assert report.metrics.failed_judge_count == 0
    assert report.metrics.bad_claim_recall == pytest.approx(1.0)
    assert report.metrics.precision == pytest.approx(1.0)
    assert report.metrics.cohens_kappa == pytest.approx(1.0)
    assert report.metrics.judge_d_position_swap_consistency_rate == pytest.approx(1.0)
    assert set(report.per_judge) == {"component", "system_A", "system_B", "system_C", "system_D"}
    assert report.versions.component.judge_prompt_version == COMPONENT_JUDGE_PROMPT_VERSION
    assert report.versions.component.judge_schema_version == COMPONENT_JUDGE_SCHEMA_VERSION
    assert report.versions.system.judge_prompt_version == SYSTEM_JUDGES_PROMPT_VERSION
    assert report.versions.system.judge_schema_version == SYSTEM_JUDGES_SCHEMA_VERSION
    assert report.estimated_cost_usd is not None and report.estimated_cost_usd > 0.0
    assert report.metrics.cost_status == "priced"

    dumped = json.dumps(report.model_dump(mode="json"))
    assert "secret.example.com" not in dumped
    assert "internal.example.com" not in dumped
    assert "analyst@example.com" not in dumped
    assert "123456789012" not in dumped
    assert "eyJhbGci" not in dumped

    markdown = render_calibration_markdown(report)
    assert "# Judge calibration report" in markdown
    assert "- gate: PASS" in markdown
    assert "## Per-judge metrics" in markdown


def test_run_judge_calibration_handles_failures_inconsistency_and_unpriced_model():
    corpus = load_calibration_corpus()
    small_corpus = CalibrationCorpus(
        component_samples=corpus.component_samples[:2],
        system_samples=[
            next(s for s in corpus.system_samples if s.judge_id == "A"),
            next(s for s in corpus.system_samples if s.judge_id == "D"),
        ],
    )
    comp_port = _RuleBasedComponentPort(model_name="unknown-judge-model")
    sys_port = _RuleBasedSystemPort(
        model_name="unknown-judge-model",
        force_inconsistent_d=True,
        fail_first_call=True,
    )

    report = run_judge_calibration(
        small_corpus,
        component_model_port=comp_port,
        system_panel=SystemJudgePanel(model_port=sys_port, max_retries=0),
    )

    assert report.gate.passed is False
    assert report.metrics.failed_judge_count == 1
    assert len(report.failures) == 1
    assert "https://vertex.invalid" not in report.failures[0]
    assert "[url]" in report.failures[0]
    assert report.metrics.judge_d_position_swap_consistency_rate == pytest.approx(0.0)
    assert report.estimated_cost_usd is None
    assert report.metrics.cost_status == "unpriced"


def test_cli_exit_codes_cost_gate_and_outputs(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CONFIRM_COST", raising=False)

    # 1. Missing --confirm-cost yes without injected judges exits 2
    assert calibrate_script.main(["--json"]) == 2
    # Partial injection still requires confirm-cost for the un-injected judge
    assert calibrate_script.main(["--json"], component_model_port=_RuleBasedComponentPort()) == 2
    capsys.readouterr()

    # 2. Passing run exits 0 and writes JSON / Markdown outputs
    json_out = tmp_path / "nested" / "calibration-report.json"
    exit_ok = calibrate_script.main(
        ["--json", "--output", str(json_out)],
        component_model_port=_RuleBasedComponentPort(),
        system_model_port=_RuleBasedSystemPort(),
    )
    assert exit_ok == 0
    assert json_out.exists()
    written = json.loads(json_out.read_text(encoding="utf-8"))
    assert written["gate"]["passed"] is True
    assert written["metrics"]["bad_claim_recall"] == pytest.approx(1.0)

    md_out = tmp_path / "calibration-report.md"
    exit_md = calibrate_script.main(
        ["--markdown", "--output", str(md_out)],
        component_model_port=_RuleBasedComponentPort(),
        system_model_port=_RuleBasedSystemPort(),
    )
    assert exit_md == 0
    assert "- gate: PASS" in md_out.read_text(encoding="utf-8")

    # 3. Failing calibration gate (inverted predictions -> recall=0 < 0.85, kappa < 0.75) exits 1
    exit_fail = calibrate_script.main(
        ["--json"],
        component_model_port=_RuleBasedComponentPort(invert_predictions=True),
        system_model_port=_RuleBasedSystemPort(invert_predictions=True),
    )
    assert exit_fail == 1

    # 4. --confirm-cost yes allows live judge wiring (monkeypatched Gemini models)
    monkeypatch.setattr(
        calibrate_script,
        "run_judge_calibration",
        lambda corpus, **kwargs: run_judge_calibration(
            corpus,
            component_model_port=_RuleBasedComponentPort(),
            system_model_port=_RuleBasedSystemPort(),
        ),
    )
    assert calibrate_script.main(["--confirm-cost", "yes", "--json"]) == 0
    capsys.readouterr()


def test_cohens_kappa_reference_and_exact_gate_boundaries():
    import math

    # Single-class prediction on mixed ground truth -> p_o == p_e -> kappa == 0.0
    assert cohens_kappa([True] * 5 + [False] * 5, [True] * 10) == pytest.approx(0.0)
    assert cohens_kappa([True] * 5 + [False] * 5, [False] * 10) == pytest.approx(0.0)
    # Complete disagreement on balanced classes -> p_o = 0.0, p_e = 0.5 -> kappa = -1.0
    assert cohens_kappa([True] * 5 + [False] * 5, [False] * 5 + [True] * 5) == pytest.approx(-1.0)

    # Exact 0.75 kappa: N=40, tp=17, fn=3, fp=2, tn=18 -> p_o=35/40=0.875, p_e=0.5 -> kappa=0.75
    y_true = [True] * 20 + [False] * 20
    y_pred = [True] * 17 + [False] * 3 + [True] * 2 + [False] * 18
    kappa_exact = cohens_kappa(y_true, y_pred)
    assert math.isclose(kappa_exact, 0.75, abs_tol=1e-12)

    recall_exact = 17 / 20  # 0.85
    assert evaluate_calibration_gate(
        recall=recall_exact, kappa=kappa_exact, failed_judge_count=0, evaluated_count=40
    ).passed is True
    assert evaluate_calibration_gate(
        recall=recall_exact - 1e-9, kappa=kappa_exact, failed_judge_count=0, evaluated_count=40
    ).passed is False
    assert evaluate_calibration_gate(
        recall=recall_exact, kappa=kappa_exact - 1e-9, failed_judge_count=0, evaluated_count=40
    ).passed is False


def test_render_calibration_markdown_preserves_metric_labels():
    corpus = load_calibration_corpus()
    report = run_judge_calibration(
        corpus,
        component_model_port=_RuleBasedComponentPort(),
        system_model_port=_RuleBasedSystemPort(),
    )
    markdown = render_calibration_markdown(report)
    assert "judge_d_position_swap_consistency_rate" in markdown
    assert "overstated_magnitude_or_certainty" in markdown

    failing_report = run_judge_calibration(
        corpus,
        component_model_port=_RuleBasedComponentPort(invert_predictions=True),
        system_model_port=_RuleBasedSystemPort(invert_predictions=True),
    )
    failing_md = render_calibration_markdown(failing_report)
    assert "bad_claim_recall_below_threshold:" in failing_md
    assert "cohens_kappa_below_threshold:" in failing_md


class _ConcurrencyTrackingCoordinator:
    """Coordinates concurrent stub calls to deterministically prove multi-threaded overlap."""

    def __init__(self, *, target_concurrency: int = 2) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active = 0
        self._started = 0
        self.max_active = 0
        self._target_concurrency = target_concurrency

    def enter(self, *, delay_first: bool = False) -> None:
        with self._cond:
            self._started += 1
            call_index = self._started
            self._active += 1
            if self._active > self.max_active:
                self.max_active = self._active
            if self.max_active >= self._target_concurrency:
                self._cond.notify_all()
            elif delay_first and call_index == 1:
                self._cond.wait_for(
                    lambda: self.max_active >= self._target_concurrency,
                    timeout=2.0,
                )

    def exit(self) -> None:
        with self._cond:
            self._active -= 1
            self._cond.notify_all()


class _ConcurrentComponentPort:
    def __init__(
        self,
        coordinator: _ConcurrencyTrackingCoordinator,
        *,
        fail_finding_id: str | None = None,
    ) -> None:
        self._delegate = _RuleBasedComponentPort()
        self.model_name = self._delegate.model_name
        self._coordinator = coordinator
        self._fail_finding_id = fail_finding_id

    def generate(self, prompt: str) -> ComponentModelOutput:
        self._coordinator.enter(delay_first=True)
        try:
            payload = json.loads(prompt.split("ComponentJudgeInput:\n", 1)[1])
            if self._fail_finding_id and payload.get("finding_id") == self._fail_finding_id:
                raise ComponentRetryableModelError("component error at https://vertex.invalid/comp")
            return self._delegate.generate(prompt)
        finally:
            self._coordinator.exit()


class _ConcurrentSystemPort:
    def __init__(
        self,
        coordinator: _ConcurrencyTrackingCoordinator,
        *,
        fail_judge_id: str | None = None,
    ) -> None:
        self._delegate = _RuleBasedSystemPort()
        self.model_name = self._delegate.model_name
        self._coordinator = coordinator
        self._fail_judge_id = fail_judge_id

    def generate(
        self,
        prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> SystemModelOutput:
        self._coordinator.enter(delay_first=False)
        try:
            if self._fail_judge_id and f"System Judge {self._fail_judge_id}" in prompt:
                raise SystemRetryableModelError("system error at https://vertex.invalid/sys")
            return self._delegate.generate(prompt, response_schema=response_schema)
        finally:
            self._coordinator.exit()


def test_calibration_max_workers_resolution_validation_and_empty_corpus(monkeypatch):
    assert DEFAULT_CALIBRATION_LIVE_MAX_WORKERS == 3
    assert _resolve_calibration_max_workers(total_samples=32, max_workers=None, is_live=True) == 3
    assert _resolve_calibration_max_workers(total_samples=2, max_workers=None, is_live=True) == 2
    assert _resolve_calibration_max_workers(total_samples=32, max_workers=None, is_live=False) == 1
    assert _resolve_calibration_max_workers(total_samples=32, max_workers=5, is_live=False) == 5
    assert _resolve_calibration_max_workers(total_samples=0, max_workers=None, is_live=True) == 1

    with pytest.raises(ValueError, match="max_workers must be >= 1"):
        _resolve_calibration_max_workers(total_samples=5, max_workers=0, is_live=True)

    corpus = load_calibration_corpus()
    small_corpus = CalibrationCorpus(
        component_samples=corpus.component_samples[:2],
        system_samples=[next(s for s in corpus.system_samples if s.judge_id == "A")],
    )
    with pytest.raises(ValueError, match="max_workers must be >= 1"):
        run_judge_calibration(
            small_corpus,
            component_model_port=_RuleBasedComponentPort(),
            system_model_port=_RuleBasedSystemPort(),
            max_workers=0,
        )

    # Empty corpus handles cleanly without spawning a ThreadPoolExecutor
    def _fail_pool(*args, **kwargs):
        raise AssertionError("ThreadPoolExecutor must not be created for empty corpus")

    import app.services.judge_calibration as calibration_module

    monkeypatch.setattr(calibration_module, "ThreadPoolExecutor", _fail_pool)
    empty_report = run_judge_calibration(
        CalibrationCorpus(component_samples=[], system_samples=[]),
        component_model_port=_RuleBasedComponentPort(),
        system_model_port=_RuleBasedSystemPort(),
    )
    assert empty_report.metrics.sample_count == 0
    assert empty_report.gate.passed is False
    assert "no_evaluated_samples" in empty_report.gate.failures


def test_run_judge_calibration_live_default_uses_3_workers_and_stubs_default_to_1(monkeypatch):
    import app.services.judge_calibration as calibration_module

    corpus = load_calibration_corpus()
    small_corpus = CalibrationCorpus(
        component_samples=[
            next(s for s in corpus.component_samples if not s.expected_is_bad),
            next(s for s in corpus.component_samples if s.expected_is_bad),
        ],
        system_samples=[
            next(s for s in corpus.system_samples if s.judge_id == "A" and not s.expected_is_failure),
            next(s for s in corpus.system_samples if s.judge_id == "B" and s.expected_is_failure),
        ],
    )

    live_coord = _ConcurrencyTrackingCoordinator(target_concurrency=2)
    with monkeypatch.context() as mp:
        mp.setattr(
            calibration_module,
            "_resolve_component_judge",
            lambda **kwargs: ComponentJudge(model_port=_ConcurrentComponentPort(live_coord), max_retries=0),
        )
        mp.setattr(
            calibration_module,
            "_resolve_system_panel",
            lambda **kwargs: SystemJudgePanel(model_port=_ConcurrentSystemPort(live_coord), max_retries=0),
        )
        live_report = run_judge_calibration(small_corpus)
    assert live_report.gate.passed is True
    assert live_coord.max_active >= 2

    stub_coord = _ConcurrencyTrackingCoordinator(target_concurrency=2)
    stub_report = run_judge_calibration(
        small_corpus,
        component_model_port=_ConcurrentComponentPort(stub_coord),
        system_model_port=_ConcurrentSystemPort(stub_coord),
    )
    assert stub_report.gate.passed is True
    assert stub_coord.max_active == 1


def test_run_judge_calibration_parallel_ordering_usage_and_error_isolation():
    corpus = load_calibration_corpus()
    small_corpus = CalibrationCorpus(
        component_samples=corpus.component_samples[:3],
        system_samples=[
            next(s for s in corpus.system_samples if s.judge_id == "A"),
            next(s for s in corpus.system_samples if s.judge_id == "B"),
            next(s for s in corpus.system_samples if s.judge_id == "C"),
        ],
    )
    expected_ids = [s.sample_id for s in small_corpus.component_samples] + [
        s.sample_id for s in small_corpus.system_samples
    ]

    seq_report = run_judge_calibration(
        small_corpus,
        component_model_port=_RuleBasedComponentPort(),
        system_model_port=_RuleBasedSystemPort(),
        max_workers=1,
    )
    coord = _ConcurrencyTrackingCoordinator(target_concurrency=2)
    par_report = run_judge_calibration(
        small_corpus,
        component_model_port=_ConcurrentComponentPort(coord),
        system_model_port=_ConcurrentSystemPort(coord),
        max_workers=3,
    )

    assert coord.max_active >= 2
    assert [s.sample_id for s in par_report.samples] == expected_ids
    assert par_report.metrics.token_usage == seq_report.metrics.token_usage
    assert par_report.estimated_cost_usd == pytest.approx(seq_report.estimated_cost_usd)

    # Error isolation: one component sample + one system sample fail while siblings succeed
    fail_comp = small_corpus.component_samples[1]
    fail_sys = small_corpus.system_samples[1]
    err_coord = _ConcurrencyTrackingCoordinator(target_concurrency=2)
    err_report = run_judge_calibration(
        small_corpus,
        component_judge=ComponentJudge(
            model_port=_ConcurrentComponentPort(err_coord, fail_finding_id=fail_comp.finding.finding_id),
            max_retries=0,
        ),
        system_panel=SystemJudgePanel(
            model_port=_ConcurrentSystemPort(err_coord, fail_judge_id=fail_sys.judge_id),
            max_retries=0,
        ),
        max_workers=3,
    )

    assert [s.sample_id for s in err_report.samples] == expected_ids
    assert err_report.gate.passed is False
    assert err_report.metrics.failed_judge_count == 2
    assert err_report.metrics.evaluated_count == len(expected_ids) - 2
    assert len(err_report.failures) == 2
    assert err_report.failures[0].startswith(f"{fail_comp.sample_id}:component:")
    assert err_report.failures[1].startswith(f"{fail_sys.sample_id}:")
    assert all("https://vertex.invalid" not in item and "[url]" in item for item in err_report.failures)


def test_cli_parses_and_forwards_max_workers(monkeypatch, capsys):
    assert calibrate_script.parse_args([]).max_workers is None
    assert calibrate_script.parse_args(["--max-workers", "3"]).max_workers == 3

    captured: dict[str, object] = {}

    def _fake_run(corpus, **kwargs):
        captured["max_workers"] = kwargs.get("max_workers")
        return run_judge_calibration(
            corpus,
            component_model_port=_RuleBasedComponentPort(),
            system_model_port=_RuleBasedSystemPort(),
            max_workers=kwargs.get("max_workers"),
        )

    monkeypatch.setattr(calibrate_script, "run_judge_calibration", _fake_run)
    exit_code = calibrate_script.main(["--confirm-cost", "yes", "--max-workers", "3", "--json"])
    assert exit_code == 0
    assert captured["max_workers"] == 3
    capsys.readouterr()
