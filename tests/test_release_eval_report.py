"""Offline unit tests for Milestone 5: Release-Eval Report Aggregator & Baseline Diff."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.schemas.component_judge import (
    COMPONENT_JUDGE_PROMPT_VERSION,
    COMPONENT_JUDGE_SCHEMA_VERSION,
    ComponentFindingJudgment,
    ComponentJudgeMetrics,
    ComponentJudgeReport,
    ComponentJudgeVerdict,
    ComponentJudgeVersionStamp,
)
from app.schemas.judge_calibration import (
    CalibrationGateResult,
    CalibrationMetrics,
    CalibrationReport,
    CalibrationSampleOutcome,
    CalibrationVersionStamps,
    ConfusionMatrix,
    JudgeLevelVersionStamp,
)
from app.schemas.release_eval import BaselineMetricSpec, ReleaseEvalBaseline
from app.schemas.system_judges import (
    JudgeASynthesisFidelityVerdict,
    JudgeBConflictResolutionVerdict,
    JudgeCCoherenceVerdict,
    JudgeDPositionSwappedResult,
    SYSTEM_JUDGES_PROMPT_VERSION,
    SYSTEM_JUDGES_SCHEMA_VERSION,
    SystemJudgesMetrics,
    SystemJudgesReport,
    SystemJudgesVersionStamp,
    SystemRunJudgment,
)
from app.services.release_eval_report import (
    aggregate_release_eval_report,
    load_release_eval_baseline,
    render_release_eval_markdown,
)
import scripts.release_eval_report as report_cli

ROOT = Path(__file__).resolve().parents[1]
COMMITTED_BASELINE = ROOT / "docs" / "release-eval-baseline.json"


def _component_report(
    *,
    faithfulness: float = 0.91,
    overstatement: float = 0.04,
    unsupported: float = 0.05,
    evaluated_claims: int = 11,
    failed_judge_count: int = 0,
    failures: list[str] | None = None,
    findings: list[ComponentFindingJudgment] | None = None,
    model_name: str = "gemini-2.5-flash-lite",
) -> ComponentJudgeReport:
    return ComponentJudgeReport(
        versions=ComponentJudgeVersionStamp(
            judge_model_name=model_name,
            judge_prompt_version=COMPONENT_JUDGE_PROMPT_VERSION,
            judge_schema_version=COMPONENT_JUDGE_SCHEMA_VERSION,
        ),
        metrics=ComponentJudgeMetrics(
            case_count=11,
            evaluated_case_count=11,
            claim_count=evaluated_claims,
            evaluated_claim_count=evaluated_claims,
            failed_judge_count=failed_judge_count,
            semantic_faithfulness_rate=faithfulness,
            overstatement_rate=overstatement,
            semantic_unsupported_rate=unsupported,
            direction_mismatch_rate=0.0,
            failure_mode_counts={"none": evaluated_claims},
            token_usage={
                "prompt_token_count": 2000.0,
                "candidates_token_count": 400.0,
                "total_token_count": 2400.0,
                "estimated_cost_usd": 0.00036,
            },
        ),
        findings=findings or [],
        failures=failures or [],
    )


def _system_report(
    *,
    run_count: int = 10,
    evaluated_run_count: int = 10,
    judge_a_rate: float | None = 0.90,
    judge_b_rate: float | None = 0.85,
    judge_c_rate: float | None = 0.90,
    judge_d_rate: float | None = 0.90,
    overall_rate: float | None = 0.85,
    failed_judge_count: int = 0,
    failures: list[str] | None = None,
    runs: list[SystemRunJudgment] | None = None,
    model_name: str = "gemini-2.5-flash-lite",
    prompt_tokens: float = 4000.0,
    candidate_tokens: float = 800.0,
) -> SystemJudgesReport:
    total_tokens = prompt_tokens + candidate_tokens
    return SystemJudgesReport(
        versions=SystemJudgesVersionStamp(
            judge_model_name=model_name,
            judge_prompt_version=SYSTEM_JUDGES_PROMPT_VERSION,
            judge_schema_version=SYSTEM_JUDGES_SCHEMA_VERSION,
        ),
        metrics=SystemJudgesMetrics(
            run_count=run_count,
            evaluated_run_count=evaluated_run_count,
            failed_judge_count=failed_judge_count,
            judge_a_count=evaluated_run_count,
            judge_b_count=evaluated_run_count if judge_b_rate is not None else 0,
            judge_c_count=evaluated_run_count,
            judge_d_count=evaluated_run_count if judge_d_rate is not None else 0,
            judge_a_pass_rate=judge_a_rate,
            judge_b_pass_rate=judge_b_rate,
            judge_c_pass_rate=judge_c_rate,
            judge_d_consistency_rate=judge_d_rate,
            post_critic_win_rate=0.5 if judge_d_rate is not None else None,
            regression_rate=0.0 if judge_d_rate is not None else None,
            overall_system_pass_rate=overall_rate,
            token_usage={
                "prompt_token_count": prompt_tokens,
                "candidates_token_count": candidate_tokens,
                "total_token_count": total_tokens,
                "estimated_cost_usd": 0.00072 if total_tokens else 0.0,
            },
        ),
        runs=runs or [],
        failures=failures or [],
    )


def _calibration_report(
    *,
    passed: bool = True,
    recall: float = 0.92,
    kappa: float = 0.85,
    failed_judge_count: int = 0,
    gate_failures: list[str] | None = None,
    failures: list[str] | None = None,
    samples: list[CalibrationSampleOutcome] | None = None,
    system_model_name: str = "gemini-2.5-flash-lite",
    cost_status: str = "priced",
) -> CalibrationReport:
    return CalibrationReport(
        versions=CalibrationVersionStamps(
            component=JudgeLevelVersionStamp(
                judge_model_name="gemini-2.5-flash-lite",
                judge_prompt_version=COMPONENT_JUDGE_PROMPT_VERSION,
                judge_schema_version=COMPONENT_JUDGE_SCHEMA_VERSION,
            ),
            system=JudgeLevelVersionStamp(
                judge_model_name=system_model_name,
                judge_prompt_version=SYSTEM_JUDGES_PROMPT_VERSION,
                judge_schema_version=SYSTEM_JUDGES_SCHEMA_VERSION,
            ),
        ),
        metrics=CalibrationMetrics(
            sample_count=32,
            evaluated_count=32 - failed_judge_count,
            failed_judge_count=failed_judge_count,
            confusion_matrix=ConfusionMatrix(tp=12, fp=1, tn=18, fn=1),
            bad_claim_recall=recall,
            precision=0.923,
            cohens_kappa=kappa,
            judge_d_position_swap_consistency_rate=1.0,
            token_usage={
                "prompt_token_count": 3000.0,
                "candidates_token_count": 600.0,
                "total_token_count": 3600.0,
                "estimated_cost_usd": None if cost_status == "unpriced" else 0.00054,
            },
            estimated_cost_usd=None if cost_status == "unpriced" else 0.00054,
            cost_status="unpriced" if cost_status == "unpriced" else "priced",
        ),
        gate=CalibrationGateResult(
            passed=passed,
            failures=gate_failures or ([] if passed else ["bad_claim_recall_below_threshold:0.7000<0.85"]),
        ),
        samples=samples or [],
        failures=failures or [],
    )


def test_committed_baseline_loads_and_covers_component_and_system_metrics():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)

    assert baseline.schema_version == "1.0"
    assert set(baseline.metrics) == {
        "component.semantic_faithfulness_rate",
        "component.overstatement_rate",
        "component.semantic_unsupported_rate",
        "system.judge_a_pass_rate",
        "system.judge_b_pass_rate",
        "system.judge_c_pass_rate",
        "system.judge_d_consistency_rate",
        "system.overall_system_pass_rate",
    }


def test_full_passing_report_aggregates_cost_versions_and_noise_band():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    comp = _component_report(faithfulness=0.91, overstatement=0.04, unsupported=0.05)
    sys_rep = _system_report(judge_a_rate=0.92, judge_b_rate=0.86, judge_c_rate=0.90, judge_d_rate=0.88)

    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=comp,
        system_report=sys_rep,
    )

    assert report.verdict == "PASS"
    assert report.suites_included == ["component", "system"]
    assert report.failure_reasons == []
    assert report.cost.total_prompt_tokens == 6000
    assert report.cost.total_candidates_tokens == 1200
    assert report.cost.total_tokens == 7200
    assert report.cost.cost_status == "priced"
    assert report.cost.estimated_cost_usd == pytest.approx(0.00108)
    assert report.cost.formatted_cost_usd == "0.001080"
    assert report.versions.component is not None
    assert report.versions.system is not None
    statuses = {item.metric_name: item.status for item in report.comparisons}
    assert statuses["component.semantic_faithfulness_rate"] == "within_noise_band"
    assert statuses["system.judge_a_pass_rate"] == "improved"

    markdown = render_release_eval_markdown(report)
    assert "# Release Evaluation Report — **PASS**" in markdown
    assert "0.001080" in markdown
    assert "gemini-2.5-flash-lite" in markdown


def test_partial_suites_mark_omitted_metrics_not_run_and_do_not_regress():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)

    comp_only = aggregate_release_eval_report(baseline=baseline, component_report=_component_report())
    assert comp_only.verdict == "PASS"
    assert comp_only.suites_included == ["component"]
    for item in comp_only.comparisons:
        if item.suite == "system":
            assert item.status == "not_run"
            assert item.current is None
            assert item.delta is None

    sys_only = aggregate_release_eval_report(baseline=baseline, system_report=_system_report())
    assert sys_only.verdict == "PASS"
    assert sys_only.suites_included == ["system"]
    for item in sys_only.comparisons:
        if item.suite == "component":
            assert item.status == "not_run"

    cal_only = aggregate_release_eval_report(baseline=baseline, calibration_report=_calibration_report())
    assert cal_only.verdict == "PASS"
    assert cal_only.suites_included == ["calibration"]
    assert cal_only.calibration is not None
    assert cal_only.calibration.passed is True
    assert all(item.status == "not_run" for item in cal_only.comparisons)


def test_zero_run_system_window_and_none_conditional_judges_do_not_regress():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    empty_sys = _system_report(
        run_count=0,
        evaluated_run_count=0,
        judge_a_rate=None,
        judge_b_rate=None,
        judge_c_rate=None,
        judge_d_rate=None,
        overall_rate=None,
        prompt_tokens=0.0,
        candidate_tokens=0.0,
    )

    report = aggregate_release_eval_report(baseline=baseline, system_report=empty_sys)
    assert report.verdict == "PASS"
    system_statuses = {item.status for item in report.comparisons if item.suite == "system"}
    assert system_statuses == {"no_runs_in_window"}

    partial_judges = _system_report(judge_b_rate=None, judge_d_rate=None)
    partial_report = aggregate_release_eval_report(baseline=baseline, system_report=partial_judges)
    assert partial_report.verdict == "PASS"
    by_name = {item.metric_name: item for item in partial_report.comparisons}
    assert by_name["system.judge_b_pass_rate"].status == "no_runs_in_window"
    assert by_name["system.judge_d_consistency_rate"].status == "no_runs_in_window"
    assert by_name["system.judge_a_pass_rate"].status == "within_noise_band"


def test_noise_band_boundaries_for_higher_lower_and_neutral_directions():
    baseline = ReleaseEvalBaseline(
        metrics={
            "component.semantic_faithfulness_rate": BaselineMetricSpec(
                value=0.87,
                direction="higher_is_better",
                noise_tolerance=0.03,
            ),
            "component.overstatement_rate": BaselineMetricSpec(
                value=0.05,
                direction="lower_is_better",
                noise_tolerance=0.03,
            ),
            "component.semantic_unsupported_rate": BaselineMetricSpec(
                value=0.05,
                direction="neutral",
                noise_tolerance=0.01,
            ),
        }
    )

    # Exact boundaries (0.87 - 0.03 == 0.84, 0.05 + 0.03 == 0.08) stay within_noise_band
    boundary_comp = _component_report(faithfulness=0.84, overstatement=0.08, unsupported=0.90)
    boundary_report = aggregate_release_eval_report(baseline=baseline, component_report=boundary_comp)
    assert boundary_report.verdict == "PASS"
    assert {c.status for c in boundary_report.comparisons} == {"within_noise_band"}

    # Just beyond tolerance triggers regression
    regressed_comp = _component_report(faithfulness=0.839, overstatement=0.081, unsupported=0.90)
    regressed_report = aggregate_release_eval_report(baseline=baseline, component_report=regressed_comp)
    assert regressed_report.verdict == "FAIL"
    by_name = {c.metric_name: c.status for c in regressed_report.comparisons}
    assert by_name["component.semantic_faithfulness_rate"] == "regression"
    assert by_name["component.overstatement_rate"] == "regression"
    assert by_name["component.semantic_unsupported_rate"] == "within_noise_band"


def test_failure_propagation_from_calibration_gate_and_judge_errors():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)

    cal_fail = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(),
        calibration_report=_calibration_report(passed=False, recall=0.70, kappa=0.60),
    )
    assert cal_fail.verdict == "FAIL"
    assert any("calibration_gate_failed" in reason for reason in cal_fail.failure_reasons)

    comp_fail = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(failed_judge_count=1, failures=["case-1:f1:malformed_json"]),
    )
    assert comp_fail.verdict == "FAIL"
    assert any("component_judge_failures" in reason for reason in comp_fail.failure_reasons)

    sys_fail = aggregate_release_eval_report(
        baseline=baseline,
        system_report=_system_report(failed_judge_count=2, failures=["run-1:judge_a:provider_error"]),
    )
    assert sys_fail.verdict == "FAIL"
    assert any("system_judge_failures" in reason for reason in sys_fail.failure_reasons)


def test_unpriced_model_reports_unpriced_cost():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(model_name="unknown-model-v9"),
        calibration_report=_calibration_report(system_model_name="unknown-model-v9", cost_status="unpriced"),
    )

    assert report.cost.cost_status == "unpriced"
    assert report.cost.estimated_cost_usd is None
    assert report.cost.formatted_cost_usd == "unpriced"


def test_flagged_cases_and_markdown_strictly_redact_sensitive_tokens():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    secret_id = "SecretLongIdentifierValue1234567890"
    jwt = "eyJhbGciOiJIUzI1NiJ9.payload123.sig456"
    finding = ComponentFindingJudgment(
        case_id="case-secret",
        run_id="run-1",
        ticker="NVDA",
        finding_id="f-1",
        claim_bucket="finding",
        category="revenue",
        direction="positive",
        materiality="high",
        claim=f"Claim leaked https://internal.example.com/a and user@example.com {secret_id}",
        metric_ids=["rev"],
        chunk_ids=[1],
        unresolved_metric_ids=[],
        unresolved_chunk_ids=[],
        verdict=ComponentJudgeVerdict(
            cited_evidence_quotes=["quote"],
            reasoning=f"Checked projects/123456789012 with {jwt}",
            entailment="unsupported",
            direction_consistent=True,
            failure_mode="ungrounded_claim",
        ),
    )
    run = SystemRunJudgment(
        run_id="run-sys-1",
        ticker="MSFT",
        judge_a=JudgeASynthesisFidelityVerdict(
            evidence_quotes=["q"],
            reasoning="Dropped risk noted at https://db.example.com/row and owner@example.com",
            all_high_risks_preserved=False,
            materiality_not_softened=True,
            no_phantom_claims=True,
            failure_mode="dropped_high_risk",
        ),
        judge_b=JudgeBConflictResolutionVerdict(
            evidence_quotes=["q"],
            reasoning="ok",
            conflict_acknowledged=True,
            resolution_justified=True,
            change_condition_targeted=True,
            failure_mode="none",
        ),
        judge_c=JudgeCCoherenceVerdict(
            evidence_quotes=["q"],
            reasoning="ok",
            verdict_follows_from_evidence=True,
            tone_matches_confidence=True,
            failure_mode="none",
        ),
        judge_d=JudgeDPositionSwappedResult(
            forward_preferred="option_a",
            swapped_preferred="option_a",
            position_consistent=False,
            winner="inconsistent",
            objections_substantively_resolved=False,
            regression_introduced=True,
            reasoning=f"Inconsistent swap for {secret_id}",
        ),
        judge_errors={"judge_c": "https://vertex.example.com/err"},
    )
    cal_sample = CalibrationSampleOutcome(
        sample_id="cal-1",
        judge_key="system_A",
        source="synthetic_mutation",
        mutation_type="dropped_high_risk",
        expected_is_bad=True,
        predicted_is_bad=False,
        correct=False,
        failure_mode="none",
        reasoning="Missed risk at projects/987654321098",
    )

    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(findings=[finding]),
        system_report=_system_report(runs=[run], failed_judge_count=1, failures=["run-sys-1:judge_c:err"]),
        calibration_report=_calibration_report(samples=[cal_sample]),
    )

    assert len(report.flagged_cases) == 3
    dumped = json.dumps(report.model_dump(mode="json"))
    markdown = render_release_eval_markdown(report)
    for blob in (dumped, markdown):
        assert "internal.example.com" not in blob
        assert "db.example.com" not in blob
        assert "vertex.example.com" not in blob
        assert "user@example.com" not in blob
        assert "owner@example.com" not in blob
        assert "123456789012" not in blob
        assert "987654321098" not in blob
        assert "eyJhbGci" not in blob
        assert secret_id not in blob

    assert "## Top Flagged Cases" in markdown
    assert "## Calibration Gate" in markdown
    assert "## Failure Reasons" in markdown


def test_cli_validates_inputs_writes_outputs_and_enforces_exit_codes(tmp_path, capsys):
    assert report_cli.main(["--baseline", str(COMMITTED_BASELINE)]) == 2
    assert "at least one of" in capsys.readouterr().err

    comp_path = tmp_path / "component-judge.json"
    sys_path = tmp_path / "system-judges.json"
    cal_path = tmp_path / "calibration-report.json"
    md_out = tmp_path / "out" / "report.md"
    json_out = tmp_path / "out" / "release-eval.json"

    comp_path.write_text(_component_report().model_dump_json(), encoding="utf-8")
    sys_path.write_text(_system_report().model_dump_json(), encoding="utf-8")
    cal_path.write_text(_calibration_report().model_dump_json(), encoding="utf-8")

    exit_ok = report_cli.main(
        [
            "--baseline",
            str(COMMITTED_BASELINE),
            "--component-report",
            str(comp_path),
            "--system-report",
            str(sys_path),
            "--calibration-report",
            str(cal_path),
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--fail-on-regression",
        ]
    )
    assert exit_ok == 0
    assert md_out.is_file()
    assert json_out.is_file()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["verdict"] == "PASS"
    assert parsed["suites_included"] == ["component", "system", "calibration"]

    # Failing calibration gate causes exit 1 with --fail-on-regression, exit 0 without it
    cal_path.write_text(_calibration_report(passed=False).model_dump_json(), encoding="utf-8")
    exit_fail = report_cli.main(
        [
            "--baseline",
            str(COMMITTED_BASELINE),
            "--calibration-report",
            str(cal_path),
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--fail-on-regression",
        ]
    )
    assert exit_fail == 1
    assert json.loads(json_out.read_text(encoding="utf-8"))["verdict"] == "FAIL"

    exit_no_fail_flag = report_cli.main(
        [
            "--baseline",
            str(COMMITTED_BASELINE),
            "--calibration-report",
            str(cal_path),
        ]
    )
    assert exit_no_fail_flag == 0
    assert "Release Evaluation Report" in capsys.readouterr().out


def test_redaction_scrubs_secrets_in_ids_errors_failures_and_reasoning():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    long_id = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    jwt = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig123456"
    secrets = [
        "leak-user@private.example.com",
        "https://secret.internal.example.com/trace/123",
        "gs://forseti-505116-private/agent_runs.json",
        "postgresql://forseti:supersecret@10.0.0.1:5432/forseti",
        jwt,
        "projects/123456789",
        long_id,
    ]
    blob_secret = " | ".join(secrets)

    comp = _component_report(
        failed_judge_count=1,
        failures=[f"comp-failure {blob_secret}"],
        findings=[
            ComponentFindingJudgment(
                case_id="case-leak-user@private.example.com-projects/123456789",
                run_id=f"run-{long_id}",
                ticker="AAPL",
                finding_id=f"find-{jwt}",
                claim_bucket="material_red_flag",
                category="debt",
                direction="negative",
                materiality="high",
                claim=f"Claim {blob_secret}",
                metric_ids=["m1"],
                chunk_ids=[1],
                unresolved_metric_ids=[],
                unresolved_chunk_ids=[],
                verdict=None,
                error=f"Error {blob_secret}",
            )
        ],
    )
    sys_rep = _system_report(
        failed_judge_count=1,
        failures=[f"sys-failure {blob_secret}"],
        runs=[
            SystemRunJudgment(
                run_id=f"run-projects/123456789-{long_id}",
                ticker="MSFT",
                judge_errors={"judge_b": f"Err {blob_secret}"},
            )
        ],
    )
    cal = _calibration_report(
        passed=False,
        gate_failures=[f"gate-fail {blob_secret}"],
        failures=[f"cal-fail {blob_secret}"],
        samples=[
            CalibrationSampleOutcome(
                sample_id=f"sample-{long_id}",
                judge_key="component",
                source="synthetic_mutation",
                mutation_type="ungrounded_number",
                expected_is_bad=True,
                predicted_is_bad=False,
                correct=False,
                failure_mode="none",
                reasoning=f"Cal reasoning {blob_secret}",
                error=f"Cal err {blob_secret}",
            )
        ],
    )

    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=comp,
        system_report=sys_rep,
        calibration_report=cal,
    )
    dumped = json.dumps(report.model_dump(mode="json"))
    markdown = render_release_eval_markdown(report)
    leaked_markers = (
        "private.example.com",
        "secret.internal.example.com",
        "gs://",
        "postgresql://",
        "supersecret",
        "123456789",
        "eyJhbGci",
        long_id,
    )
    for output_text in (dumped, markdown):
        for marker in leaked_markers:
            assert marker not in output_text


def test_noise_band_ieee754_boundary_and_failure_mode_preservation():
    baseline = ReleaseEvalBaseline(
        metrics={
            "component.semantic_faithfulness_rate": BaselineMetricSpec(
                value=0.85,
                direction="higher_is_better",
                noise_tolerance=0.03,
            ),
            "component.overstatement_rate": BaselineMetricSpec(
                value=0.10,
                direction="lower_is_better",
                noise_tolerance=0.20,
            ),
        }
    )
    # In IEEE-754 float: 0.85 - 0.03 == 0.8200000000000001 and 0.10 + 0.20 == 0.30000000000000004.
    # Exact decimal boundaries (0.82 and 0.30) must stay within_noise_band.
    overstated_finding = ComponentFindingJudgment(
        case_id="case-overstated",
        run_id="run-1",
        ticker="NVDA",
        finding_id="f-over",
        claim_bucket="finding",
        category="revenue",
        direction="positive",
        materiality="high",
        claim="Revenue will grow 10x.",
        metric_ids=["rev"],
        chunk_ids=[1],
        unresolved_metric_ids=[],
        unresolved_chunk_ids=[],
        verdict=ComponentJudgeVerdict(
            cited_evidence_quotes=["Revenue grew 12%."],
            reasoning="Claim exaggerates magnitude beyond cited growth.",
            entailment="overstated",
            direction_consistent=True,
            failure_mode="overstated_magnitude_or_certainty",
        ),
    )
    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(
            faithfulness=0.82,
            overstatement=0.30,
            findings=[overstated_finding],
        ),
    )
    assert report.verdict == "PASS"
    assert {c.status for c in report.comparisons} == {"within_noise_band"}
    assert report.flagged_cases[0].failure_mode == "overstated_magnitude_or_certainty"
    markdown = render_release_eval_markdown(report)
    assert "overstated_magnitude_or_certainty" in markdown


def test_redaction_does_not_bypass_when_preserved_token_is_embedded_in_secret():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    url_secret = "https://overstated_magnitude_or_certainty.example.com/secret"
    email_secret = "user-overstated_magnitude_or_certainty@example.com"
    id_secret = "token-overstated_magnitude_or_certainty-secret12345"
    finding = ComponentFindingJudgment(
        case_id="case-embedded",
        run_id="run-1",
        ticker="NVDA",
        finding_id="f-emb",
        claim_bucket="finding",
        category="revenue",
        direction="positive",
        materiality="high",
        claim=f"See {url_secret} and {email_secret}",
        metric_ids=["rev"],
        chunk_ids=[1],
        unresolved_metric_ids=[],
        unresolved_chunk_ids=[],
        verdict=ComponentJudgeVerdict(
            cited_evidence_quotes=["quote"],
            reasoning=f"Token {id_secret}",
            entailment="overstated",
            direction_consistent=True,
            failure_mode="overstated_magnitude_or_certainty",
        ),
    )

    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(findings=[finding]),
    )
    flagged = report.flagged_cases[0]
    assert flagged.failure_mode == "overstated_magnitude_or_certainty"
    assert url_secret not in flagged.details
    assert email_secret not in flagged.details
    assert "[url]" in flagged.details
    assert "[email]" in flagged.details
    assert id_secret not in flagged.reasoning
    assert "[id]" in flagged.reasoning

    markdown = render_release_eval_markdown(report)
    assert "overstated_magnitude_or_certainty.example.com" not in markdown
    assert email_secret not in markdown
    assert id_secret not in markdown
    assert "overstated_magnitude_or_certainty" in markdown

    # Also verify _redact_preserving_known_modes inside render_release_eval_markdown & calibration failures
    cal = _calibration_report(
        passed=False,
        gate_failures=[f"{url_secret} {email_secret} {id_secret}"],
    )
    cal_report = aggregate_release_eval_report(baseline=baseline, calibration_report=cal)
    assert cal_report.calibration is not None
    assert cal_report.calibration.failures == ["[url] [email] [id]"]
    cal_md = render_release_eval_markdown(cal_report)
    assert "overstated_magnitude_or_certainty" not in cal_md
    assert "[url] [email] [id]" in cal_md


def test_bad_claim_recall_below_threshold_preserved_while_secrets_scrubbed():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)
    cal = _calibration_report(
        passed=False,
        gate_failures=[
            "bad_claim_recall_below_threshold:0.7000<0.85",
            "detail https://internal.example.com/cal owner@example.com",
        ],
    )
    report = aggregate_release_eval_report(baseline=baseline, calibration_report=cal)

    assert report.calibration is not None
    assert "bad_claim_recall_below_threshold:0.7000<0.85" in report.calibration.failures
    assert any("bad_claim_recall_below_threshold:0.7000<0.85" in r for r in report.failure_reasons)
    assert "internal.example.com" not in report.calibration.failures[1]
    assert "owner@example.com" not in report.calibration.failures[1]
    assert "[url]" in report.calibration.failures[1]
    assert "[email]" in report.calibration.failures[1]

    markdown = render_release_eval_markdown(report)
    assert "bad_claim_recall_below_threshold:0.7000<0.85" in markdown
    assert "internal.example.com" not in markdown
    assert "owner@example.com" not in markdown


def test_committed_empirical_baseline_passes_measured_live_metrics_and_flags_drops():
    baseline = load_release_eval_baseline(COMMITTED_BASELINE)

    # Measured live metrics from Release Eval run #49696089831 (after fixture fixes).
    passing = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(faithfulness=1.0, overstatement=0.0, unsupported=0.0),
        system_report=_system_report(
            judge_a_rate=0.833333,
            judge_b_rate=0.857143,
            judge_c_rate=1.0,
            judge_d_rate=1.0,
            overall_rate=0.50,
        ),
    )
    assert passing.verdict == "PASS"
    assert passing.failure_reasons == []

    # Drops below ratcheted floors (0.75, 0.90, 0.80, 0.40) and component ceiling (0.08) fail.
    regressed = aggregate_release_eval_report(
        baseline=baseline,
        component_report=_component_report(faithfulness=1.0, overstatement=0.0, unsupported=0.0909),
        system_report=_system_report(
            judge_a_rate=0.833333,
            judge_b_rate=0.74,
            judge_c_rate=0.89,
            judge_d_rate=0.79,
            overall_rate=0.39,
        ),
    )
    assert regressed.verdict == "FAIL"
    regressed_names = {c.metric_name for c in regressed.comparisons if c.status == "regression"}
    assert regressed_names == {
        "component.semantic_unsupported_rate",
        "system.judge_b_pass_rate",
        "system.judge_c_pass_rate",
        "system.judge_d_consistency_rate",
        "system.overall_system_pass_rate",
    }
