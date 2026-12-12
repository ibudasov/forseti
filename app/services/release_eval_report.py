"""Pure release-eval report aggregation, noise-band baseline diffing, and Markdown rendering."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import re
from typing import TypeVar, get_args

from app.schemas.component_judge import (
    ComponentFailureMode,
    ComponentFindingJudgment,
    ComponentJudgeReport,
)
from app.schemas.judge_calibration import CalibrationReport, CalibrationSampleOutcome
from app.schemas.release_eval import (
    BaselineMetricSpec,
    CalibrationSummary,
    FlaggedCaseSummary,
    MetricComparison,
    MetricDiffStatus,
    MetricDirection,
    ReleaseEvalBaseline,
    ReleaseEvalCostSummary,
    ReleaseEvalJudgeVersions,
    ReleaseEvalReport,
    ReleaseEvalSuite,
)
from app.schemas.system_judges import (
    JudgeAFailureMode,
    JudgeBFailureMode,
    JudgeCFailureMode,
    JudgeDWinner,
    SystemJudgesReport,
    SystemRunJudgment,
)
from app.services.cost_model import UsageLine, format_cost_usd, price_lines, price_usage
from app.services.redaction import (
    EMAIL,
    JWT,
    LONG_IDENTIFIER,
    LONG_NUMBER,
    PROJECT_NUMBER,
    URL,
    redact,
)
from app.services.system_judges import (
    judge_a_passed,
    judge_b_passed,
    judge_c_passed,
    judge_d_passed,
)
from app.services.token_pricing import token_totals

_FLOAT_EPS = 1e-9
_BILLED_EXTRA_FIELDS = ("thoughts_token_count", "cached_content_token_count")
_DEFAULT_MAX_FLAGGED_CASES = 10
_VerdictT = TypeVar("_VerdictT")
_KNOWN_FAILURE_MODES: frozenset[str] = frozenset(
    {
        *get_args(ComponentFailureMode),
        *get_args(JudgeAFailureMode),
        *get_args(JudgeBFailureMode),
        *get_args(JudgeCFailureMode),
        *get_args(JudgeDWinner),
        "position_inconsistent",
        "regression_introduced",
        "cosmetic_revision",
        "pre_critic_preferred",
        "judge_error",
        "calibration_mismatch",
    }
)
_PRESERVED_TOKENS = tuple(
    sorted(
        {
            *(mode for mode in _KNOWN_FAILURE_MODES if len(mode) >= 32),
            "bad_claim_recall_below_threshold",
        },
        key=len,
        reverse=True,
    )
)
_PRESERVED_MODE_PATTERN: re.Pattern[str] | None = (
    re.compile(
        r"((?<![A-Za-z0-9_-])(?:"
        + "|".join(re.escape(token) for token in _PRESERVED_TOKENS)
        + r")(?![A-Za-z0-9_-]))"
    )
    if _PRESERVED_TOKENS
    else None
)


def load_release_eval_baseline(path: Path) -> ReleaseEvalBaseline:
    return ReleaseEvalBaseline.model_validate_json(path.read_text(encoding="utf-8"))


def aggregate_release_eval_report(
    *,
    baseline: ReleaseEvalBaseline,
    component_report: ComponentJudgeReport | None = None,
    system_report: SystemJudgesReport | None = None,
    calibration_report: CalibrationReport | None = None,
    max_flagged_cases: int = _DEFAULT_MAX_FLAGGED_CASES,
) -> ReleaseEvalReport:
    if component_report is None and system_report is None and calibration_report is None:
        raise ValueError("At least one of component_report, system_report, or calibration_report is required.")
    if max_flagged_cases < 0:
        raise ValueError("max_flagged_cases must be non-negative.")

    suites_included = _suites_included(component_report, system_report, calibration_report)
    versions = _build_versions(component_report, system_report, calibration_report)
    cost = _build_cost_summary(component_report, system_report, calibration_report)
    comparisons = _compare_baseline(baseline, component_report, system_report)
    calibration = _build_calibration_summary(calibration_report)
    flagged_cases = _collect_flagged_cases(
        component_report=component_report,
        system_report=system_report,
        calibration_report=calibration_report,
        limit=max_flagged_cases,
    )
    failure_reasons = _collect_failure_reasons(
        comparisons=comparisons,
        component_report=component_report,
        system_report=system_report,
        calibration_report=calibration_report,
    )
    verdict = "FAIL" if failure_reasons else "PASS"
    return ReleaseEvalReport(
        verdict=verdict,
        suites_included=suites_included,
        versions=versions,
        cost=cost,
        comparisons=comparisons,
        calibration=calibration,
        flagged_cases=flagged_cases,
        failure_reasons=failure_reasons,
    )


def render_release_eval_markdown(report: ReleaseEvalReport) -> str:
    lines = [
        f"# Release Evaluation Report — **{report.verdict}**",
        "",
        f"- Suites included: `{', '.join(report.suites_included)}`",
        f"- Estimated cost (USD): `{report.cost.formatted_cost_usd}` (`{report.cost.cost_status}`, "
        f"{report.cost.total_tokens} total tokens)",
    ]
    _append_versions_lines(lines, report.versions)
    _append_comparisons_table(lines, report.comparisons)
    if report.calibration is not None:
        _append_calibration_section(lines, report.calibration)
    if report.failure_reasons:
        lines.extend(["", "## Failure Reasons", ""])
        lines.extend(f"- {_redact_preserving_known_modes(reason)}" for reason in report.failure_reasons)
    if report.flagged_cases:
        _append_flagged_cases_section(lines, report.flagged_cases)
    return _redact_preserving_known_modes("\n".join(lines) + "\n")


def _suites_included(
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
    calibration_report: CalibrationReport | None,
) -> list[ReleaseEvalSuite]:
    suites: list[ReleaseEvalSuite] = []
    if component_report is not None:
        suites.append("component")
    if system_report is not None:
        suites.append("system")
    if calibration_report is not None:
        suites.append("calibration")
    return suites


def _scrub_version_dict(model_name: str, prompt_version: str, schema_version: str) -> dict[str, str]:
    return {
        "judge_model_name": redact(model_name),
        "judge_prompt_version": redact(prompt_version),
        "judge_schema_version": redact(schema_version),
    }


def _build_versions(
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
    calibration_report: CalibrationReport | None,
) -> ReleaseEvalJudgeVersions:
    component_ver = (
        _scrub_version_dict(
            component_report.versions.judge_model_name,
            component_report.versions.judge_prompt_version,
            component_report.versions.judge_schema_version,
        )
        if component_report is not None
        else None
    )
    system_ver = (
        _scrub_version_dict(
            system_report.versions.judge_model_name,
            system_report.versions.judge_prompt_version,
            system_report.versions.judge_schema_version,
        )
        if system_report is not None
        else None
    )
    cal_comp_ver = (
        _scrub_version_dict(
            calibration_report.versions.component.judge_model_name,
            calibration_report.versions.component.judge_prompt_version,
            calibration_report.versions.component.judge_schema_version,
        )
        if calibration_report is not None
        else None
    )
    cal_sys_ver = (
        _scrub_version_dict(
            calibration_report.versions.system.judge_model_name,
            calibration_report.versions.system.judge_prompt_version,
            calibration_report.versions.system.judge_schema_version,
        )
        if calibration_report is not None
        else None
    )
    return ReleaseEvalJudgeVersions(
        component=component_ver,
        system=system_ver,
        calibration_component=cal_comp_ver,
        calibration_system=cal_sys_ver,
    )


def _build_cost_summary(
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
    calibration_report: CalibrationReport | None,
) -> ReleaseEvalCostSummary:
    lines: list[UsageLine] = []
    prompt_total = 0
    candidate_total = 0
    token_total = 0

    if component_report is not None:
        lines.extend(_component_usage_lines(component_report))
        prompt_t, cand_t, total_t = _token_counts_from_summary(component_report.metrics.token_usage)
        prompt_total += prompt_t
        candidate_total += cand_t
        token_total += total_t

    if system_report is not None:
        lines.extend(_system_usage_lines(system_report))
        prompt_t, cand_t, total_t = _token_counts_from_summary(system_report.metrics.token_usage)
        prompt_total += prompt_t
        candidate_total += cand_t
        token_total += total_t

    if calibration_report is not None:
        lines.extend(_calibration_usage_lines(calibration_report))
        prompt_t, cand_t, total_t = _token_counts_from_summary(calibration_report.metrics.token_usage)
        prompt_total += prompt_t
        candidate_total += cand_t
        token_total += total_t

    cost_report = price_lines(lines)
    estimate = cost_report.estimate
    return ReleaseEvalCostSummary(
        total_prompt_tokens=prompt_total,
        total_candidates_tokens=candidate_total,
        total_tokens=token_total,
        estimated_cost_usd=estimate.usd,
        cost_status=estimate.status,
        formatted_cost_usd=format_cost_usd(estimate.usd),
    )


def _component_usage_lines(report: ComponentJudgeReport) -> list[UsageLine]:
    usage = _sum_usage_dicts([finding.token_usage for finding in report.findings])
    if not any(usage.values()):
        usage = _usage_dict_from_summary(report.metrics.token_usage)
    if not any(usage.values()):
        return []
    return [UsageLine(step="component", model=report.versions.judge_model_name, usage=usage)]


def _system_usage_lines(report: SystemJudgesReport) -> list[UsageLine]:
    usage = _sum_usage_dicts([run.token_usage for run in report.runs])
    if not any(usage.values()):
        usage = _usage_dict_from_summary(report.metrics.token_usage)
    if not any(usage.values()):
        return []
    return [UsageLine(step="system", model=report.versions.judge_model_name, usage=usage)]


def _calibration_usage_lines(report: CalibrationReport) -> list[UsageLine]:
    comp_usage = _sum_usage_dicts(
        [sample.token_usage for sample in report.samples if sample.judge_key == "component"]
    )
    sys_usage = _sum_usage_dicts(
        [sample.token_usage for sample in report.samples if sample.judge_key != "component"]
    )
    lines: list[UsageLine] = []
    if any(comp_usage.values()):
        lines.append(
            UsageLine(
                step="calibration_component",
                model=report.versions.component.judge_model_name,
                usage=comp_usage,
            )
        )
    if any(sys_usage.values()):
        lines.append(
            UsageLine(
                step="calibration_system",
                model=report.versions.system.judge_model_name,
                usage=sys_usage,
            )
        )
    if lines:
        return lines

    fallback_usage = _usage_dict_from_summary(report.metrics.token_usage)
    if not any(fallback_usage.values()):
        return []
    model_name = _pick_calibration_fallback_model(report, fallback_usage)
    return [UsageLine(step="calibration", model=model_name, usage=fallback_usage)]


def _pick_calibration_fallback_model(
    report: CalibrationReport,
    usage: Mapping[str, int],
) -> str:
    comp_model = report.versions.component.judge_model_name
    sys_model = report.versions.system.judge_model_name
    if report.metrics.cost_status == "unpriced" and price_usage(sys_model, usage).usd is None:
        return sys_model
    return comp_model


def _sum_usage_dicts(items: Sequence[Mapping[str, int]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for item in items:
        if not item:
            continue
        prompt_t, cand_t, total_t = token_totals(item)
        totals["prompt_token_count"] = totals.get("prompt_token_count", 0) + prompt_t
        totals["candidates_token_count"] = totals.get("candidates_token_count", 0) + cand_t
        totals["total_token_count"] = totals.get("total_token_count", 0) + total_t
        for field in _BILLED_EXTRA_FIELDS:
            extra = int(item.get(field, 0) or 0)
            if extra:
                totals[field] = totals.get(field, 0) + extra
    return totals


def _usage_dict_from_summary(summary: Mapping[str, float | None]) -> dict[str, int]:
    prompt_t, cand_t, total_t = _token_counts_from_summary(summary)
    return {
        "prompt_token_count": prompt_t,
        "candidates_token_count": cand_t,
        "total_token_count": total_t,
    }


def _token_counts_from_summary(summary: Mapping[str, float | None]) -> tuple[int, int, int]:
    prompt_t = int(summary.get("prompt_token_count") or 0)
    cand_t = int(summary.get("candidates_token_count") or 0)
    total_t = int(summary.get("total_token_count") or (prompt_t + cand_t))
    return prompt_t, cand_t, total_t


def _compare_baseline(
    baseline: ReleaseEvalBaseline,
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
) -> list[MetricComparison]:
    comparisons: list[MetricComparison] = []
    for metric_name, spec in baseline.metrics.items():
        suite, field_name = _split_metric_name(metric_name)
        current, empty_status = _extract_current_metric(
            suite=suite,
            field_name=field_name,
            component_report=component_report,
            system_report=system_report,
        )
        comparisons.append(
            _build_metric_comparison(
                metric_name=metric_name,
                suite=suite,
                spec=spec,
                current=current,
                empty_status=empty_status,
            )
        )
    return comparisons


def _split_metric_name(metric_name: str) -> tuple[str, str]:
    if "." not in metric_name:
        raise ValueError(f"Baseline metric '{metric_name}' must use '<suite>.<metric>' format.")
    suite, field_name = metric_name.split(".", 1)
    if suite not in ("component", "system"):
        raise ValueError(f"Unsupported baseline metric suite '{suite}' in '{metric_name}'.")
    return suite, field_name


def _extract_current_metric(
    *,
    suite: str,
    field_name: str,
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
) -> tuple[float | None, MetricDiffStatus]:
    if suite == "component":
        if component_report is None:
            return None, "not_run"
        if component_report.metrics.evaluated_claim_count == 0:
            return None, "no_runs_in_window"
        raw_value = getattr(component_report.metrics, field_name, None)
        return (None, "no_runs_in_window") if raw_value is None else (float(raw_value), "within_noise_band")

    if system_report is None:
        return None, "not_run"
    if system_report.metrics.run_count == 0 or system_report.metrics.evaluated_run_count == 0:
        return None, "no_runs_in_window"
    raw_value = getattr(system_report.metrics, field_name, None)
    return (None, "no_runs_in_window") if raw_value is None else (float(raw_value), "within_noise_band")


def _build_metric_comparison(
    *,
    metric_name: str,
    suite: str,
    spec: BaselineMetricSpec,
    current: float | None,
    empty_status: MetricDiffStatus,
) -> MetricComparison:
    typed_suite = "component" if suite == "component" else "system"
    if current is None:
        return MetricComparison(
            metric_name=metric_name,
            suite=typed_suite,
            direction=spec.direction,
            baseline=spec.value,
            current=None,
            delta=None,
            noise_tolerance=spec.noise_tolerance,
            status=empty_status,
        )
    delta = round(current - spec.value, 6)
    status = _classify_diff(
        baseline=spec.value,
        current=current,
        direction=spec.direction,
        noise_tolerance=spec.noise_tolerance,
    )
    return MetricComparison(
        metric_name=metric_name,
        suite=typed_suite,
        direction=spec.direction,
        baseline=spec.value,
        current=round(current, 6),
        delta=delta,
        noise_tolerance=spec.noise_tolerance,
        status=status,
    )


def _classify_diff(
    *,
    baseline: float,
    current: float,
    direction: MetricDirection,
    noise_tolerance: float,
) -> MetricDiffStatus:
    if direction == "higher_is_better":
        if current < baseline - noise_tolerance - _FLOAT_EPS:
            return "regression"
        if current > baseline + noise_tolerance + _FLOAT_EPS:
            return "improved"
        return "within_noise_band"
    if direction == "lower_is_better":
        if current > baseline + noise_tolerance + _FLOAT_EPS:
            return "regression"
        if current < baseline - noise_tolerance - _FLOAT_EPS:
            return "improved"
        return "within_noise_band"
    return "within_noise_band"


def _build_calibration_summary(calibration_report: CalibrationReport | None) -> CalibrationSummary | None:
    if calibration_report is None:
        return None
    metrics = calibration_report.metrics
    return CalibrationSummary(
        passed=calibration_report.gate.passed,
        sample_count=metrics.sample_count,
        evaluated_count=metrics.evaluated_count,
        failed_judge_count=metrics.failed_judge_count,
        bad_claim_recall=metrics.bad_claim_recall,
        precision=metrics.precision,
        cohens_kappa=metrics.cohens_kappa,
        judge_d_position_swap_consistency_rate=metrics.judge_d_position_swap_consistency_rate,
        failures=[_redact_preserving_known_modes(item) for item in calibration_report.gate.failures],
    )


def _collect_failure_reasons(
    *,
    comparisons: Sequence[MetricComparison],
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
    calibration_report: CalibrationReport | None,
) -> list[str]:
    reasons = [
        _regression_reason(item)
        for item in comparisons
        if item.status == "regression" and item.current is not None
    ]
    _append_judge_suite_failure(reasons, "component", component_report)
    _append_judge_suite_failure(reasons, "system", system_report)
    _append_calibration_failure(reasons, calibration_report)
    return [_redact_preserving_known_modes(reason) for reason in reasons]


def _regression_reason(item: MetricComparison) -> str:
    current = 0.0 if item.current is None else item.current
    return (
        f"regression:{item.metric_name}:current={current:.3f},baseline={item.baseline:.3f},"
        f"tol={item.noise_tolerance:.3f}"
    )


def _append_judge_suite_failure(
    reasons: list[str],
    suite_name: str,
    report: ComponentJudgeReport | SystemJudgesReport | None,
) -> None:
    if report is None:
        return
    failed_count = report.metrics.failed_judge_count
    if failed_count == 0 and not report.failures:
        return
    reasons.append(f"{suite_name}_judge_failures:count={failed_count},entries={len(report.failures)}")


def _append_calibration_failure(
    reasons: list[str],
    calibration_report: CalibrationReport | None,
) -> None:
    if calibration_report is None:
        return
    failed = (
        not calibration_report.gate.passed
        or calibration_report.metrics.failed_judge_count > 0
        or bool(calibration_report.failures)
    )
    if not failed:
        return
    gate_detail = "; ".join(calibration_report.gate.failures) or "failed"
    reasons.append(f"calibration_gate_failed:{gate_detail}")


def _collect_flagged_cases(
    *,
    component_report: ComponentJudgeReport | None,
    system_report: SystemJudgesReport | None,
    calibration_report: CalibrationReport | None,
    limit: int,
) -> list[FlaggedCaseSummary]:
    if limit == 0:
        return []
    flagged: list[FlaggedCaseSummary] = []
    if component_report is not None:
        flagged.extend(_component_flagged_cases(component_report.findings))
    if system_report is not None:
        flagged.extend(_system_flagged_cases(system_report.runs))
    if calibration_report is not None:
        flagged.extend(_calibration_flagged_cases(calibration_report.samples))
    return flagged[:limit]


def _component_flagged_cases(findings: Sequence[ComponentFindingJudgment]) -> list[FlaggedCaseSummary]:
    flagged: list[FlaggedCaseSummary] = []
    for item in findings:
        verdict = item.verdict
        is_clean = (
            verdict is not None
            and verdict.entailment == "supported"
            and verdict.direction_consistent
            and verdict.failure_mode == "none"
        )
        if is_clean:
            continue
        if verdict is None:
            mode = "judge_error"
            details = f"bucket={item.claim_bucket}, error={item.error or 'judge_failed'}, claim={item.claim}"
            reasoning = item.error or "judge_failed"
        else:
            mode = verdict.failure_mode
            details = (
                f"bucket={item.claim_bucket}, entailment={verdict.entailment}, "
                f"direction_consistent={verdict.direction_consistent}, claim={item.claim}"
            )
            reasoning = verdict.reasoning
        flagged.append(
            FlaggedCaseSummary(
                suite="component",
                identifier=redact(f"{item.case_id}:{item.finding_id}"),
                ticker=redact(item.ticker),
                failure_mode=_sanitize_failure_mode(mode),
                details=redact(details),
                reasoning=redact(reasoning),
            )
        )
    return flagged


def _system_flagged_cases(runs: Sequence[SystemRunJudgment]) -> list[FlaggedCaseSummary]:
    flagged: list[FlaggedCaseSummary] = []
    for run in runs:
        summary = _summarize_system_run_failure(run)
        if summary is not None:
            flagged.append(summary)
    return flagged


def _summarize_system_run_failure(run: SystemRunJudgment) -> FlaggedCaseSummary | None:
    entries: list[tuple[str, str, str]] = [
        (f"{judge_id}:error", f"{judge_id}_error={error}", f"{judge_id}: {error}")
        for judge_id, error in sorted(run.judge_errors.items())
    ]
    _collect_verdict_failure(entries, "judge_a", "Judge A", run.judge_a, judge_a_passed)
    _collect_verdict_failure(entries, "judge_b", "Judge B", run.judge_b, judge_b_passed)
    _collect_verdict_failure(entries, "judge_c", "Judge C", run.judge_c, judge_c_passed)
    _collect_judge_d_failure(entries, run)
    if not entries:
        return None
    modes = ", ".join(item[0] for item in entries)
    details = "; ".join(item[1] for item in entries)
    reasonings = " | ".join(item[2] for item in entries)
    return FlaggedCaseSummary(
        suite="system",
        identifier=redact(run.run_id),
        ticker=redact(run.ticker),
        failure_mode=_sanitize_failure_mode(modes),
        details=redact(details),
        reasoning=redact(reasonings),
    )


def _collect_verdict_failure(
    entries: list[tuple[str, str, str]],
    judge_key: str,
    label: str,
    verdict: _VerdictT | None,
    passed_fn: Callable[[_VerdictT], bool],
) -> None:
    if verdict is None or passed_fn(verdict):
        return
    mode = str(getattr(verdict, "failure_mode", "other"))
    reasoning = str(getattr(verdict, "reasoning", ""))
    entries.append((f"{judge_key}:{mode}", f"{judge_key}={mode}", f"{label}: {reasoning}"))


def _collect_judge_d_failure(
    entries: list[tuple[str, str, str]],
    run: SystemRunJudgment,
) -> None:
    judge_d = run.judge_d
    if judge_d is None or judge_d_passed(judge_d):
        return
    entries.append(
        (
            f"judge_d:{judge_d.winner}",
            (
                f"judge_d_consistent={judge_d.position_consistent}, "
                f"winner={judge_d.winner}, regression={judge_d.regression_introduced}"
            ),
            f"Judge D: {judge_d.reasoning}",
        )
    )


def _calibration_flagged_cases(samples: Sequence[CalibrationSampleOutcome]) -> list[FlaggedCaseSummary]:
    flagged: list[FlaggedCaseSummary] = []
    for sample in samples:
        is_inconsistent_d = sample.judge_key == "system_D" and sample.position_consistent is False
        if sample.error is None and sample.correct is not False and not is_inconsistent_d:
            continue
        mode = sample.failure_mode or ("judge_error" if sample.error else "calibration_mismatch")
        details = (
            f"judge={sample.judge_key}, mutation={sample.mutation_type}, "
            f"expected_bad={sample.expected_is_bad}, predicted_bad={sample.predicted_is_bad}"
        )
        reasoning = sample.reasoning or sample.error or ""
        flagged.append(
            FlaggedCaseSummary(
                suite="calibration",
                identifier=redact(sample.sample_id),
                ticker=None,
                failure_mode=_sanitize_failure_mode(mode),
                details=redact(details),
                reasoning=redact(reasoning),
            )
        )
    return flagged


def _append_versions_lines(lines: list[str], versions: ReleaseEvalJudgeVersions) -> None:
    entries = (
        ("Component judge", versions.component),
        ("System judges", versions.system),
        ("Calibration component", versions.calibration_component),
        ("Calibration system", versions.calibration_system),
    )
    for label, stamp in entries:
        if stamp is None:
            continue
        lines.append(
            f"- {label}: `{stamp['judge_model_name']}` "
            f"(`{stamp['judge_prompt_version']}`, schema `{stamp['judge_schema_version']}`)"
        )


def _append_comparisons_table(lines: list[str], comparisons: Sequence[MetricComparison]) -> None:
    lines.extend(
        [
            "",
            "## Baseline Comparisons",
            "",
            "| Metric | Suite | Baseline | Current | Delta | Tolerance | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for item in comparisons:
        current_str = "—" if item.current is None else f"{item.current:.3f}"
        delta_str = "—" if item.delta is None else f"{item.delta:+.3f}"
        lines.append(
            f"| `{item.metric_name}` | {item.suite} | {item.baseline:.3f} | {current_str} | "
            f"{delta_str} | ±{item.noise_tolerance:.3f} | `{item.status}` |"
        )


def _append_calibration_section(lines: list[str], calibration: CalibrationSummary) -> None:
    gate_label = "PASS" if calibration.passed else "FAIL"
    consistency = (
        "n/a"
        if calibration.judge_d_position_swap_consistency_rate is None
        else f"{calibration.judge_d_position_swap_consistency_rate:.3f}"
    )
    lines.extend(
        [
            "",
            "## Calibration Gate",
            "",
            f"- Gate: **{gate_label}** ({calibration.evaluated_count}/{calibration.sample_count} evaluated, "
            f"{calibration.failed_judge_count} failed)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| `bad_claim_recall` | {calibration.bad_claim_recall:.3f} |",
            f"| `precision` | {calibration.precision:.3f} |",
            f"| `cohens_kappa` | {calibration.cohens_kappa:.3f} |",
            f"| `judge_d_consistency_rate` | {consistency} |",
        ]
    )
    if calibration.failures:
        lines.append("")
        lines.extend(
            f"- Gate failure: `{_redact_preserving_known_modes(item)}`" for item in calibration.failures
        )


def _append_flagged_cases_section(lines: list[str], flagged_cases: Sequence[FlaggedCaseSummary]) -> None:
    lines.extend(["", "## Top Flagged Cases", ""])
    for item in flagged_cases:
        ticker_tag = f" ({item.ticker})" if item.ticker else ""
        lines.append(
            f"- **[{item.suite}]** `{item.identifier}`{ticker_tag} — `{item.failure_mode}`: "
            f"{item.details} | Reasoning: {item.reasoning}"
        )


def _sanitize_failure_mode(mode: str) -> str:
    if mode in _KNOWN_FAILURE_MODES:
        return mode
    return _redact_preserving_known_modes(mode)


def _redact_preserving_known_modes(text: str) -> str:
    scrubbed = URL.sub("[url]", text)
    scrubbed = EMAIL.sub("[email]", scrubbed)
    scrubbed = PROJECT_NUMBER.sub(r"\1[project-number]", scrubbed)
    scrubbed = LONG_NUMBER.sub("[id]", scrubbed)
    scrubbed = JWT.sub("[id]", scrubbed)
    if _PRESERVED_MODE_PATTERN is None:
        return LONG_IDENTIFIER.sub("[id]", scrubbed)
    parts = _PRESERVED_MODE_PATTERN.split(scrubbed)
    return "".join(
        part if index % 2 == 1 else LONG_IDENTIFIER.sub("[id]", part)
        for index, part in enumerate(parts)
    )
