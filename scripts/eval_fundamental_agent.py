#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from sqlmodel import col, select

from app.db.models import AgentRun
from app.db.session import get_engine, get_session
from app.schemas.fundamental_evaluation import FundamentalEvaluationSuite
from app.schemas.fundamentals import FundamentalAssessmentResult
from app.services.agent_run_dates import render_agent_run_date_summary, summarize_agent_run_dates
from app.services.component_judge import (
    ComponentJudge,
    ComponentJudgeModelPort,
    GeminiComponentJudgeModel,
    evaluate_component_suite,
    render_component_judge_markdown,
)
from app.services.fundamental_analyst import FundamentalAnalyst
from app.services.fundamental_evaluation import (
    DEFAULT_EVALUATION_FIXTURE,
    build_shadow_report,
    evaluate_live_suite,
    evaluate_recorded_suite,
    has_unpriced_cost,
    load_fundamental_evaluation_suite,
    render_evaluation_markdown,
    render_shadow_markdown,
)
from app.settings import get_settings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_EVALUATION_FIXTURE)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--live", action="store_true", help="Run live model calls against the frozen request snapshots.")
    parser.add_argument(
        "--confirm-cost",
        default="",
        help="Required when --live or --component-judge (live) is used. Must be 'yes'.",
    )
    parser.add_argument(
        "--shadow-report",
        action="store_true",
        help="Aggregate persisted shadow-mode runs instead of fixture cases.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=200,
        help="Maximum persisted runs to include in --shadow-report mode.",
    )
    parser.add_argument(
        "--allow-unpriced",
        action="store_true",
        help="Do not fail when the report cannot price its token usage.",
    )
    parser.add_argument(
        "--component-judge",
        action="store_true",
        help="Run post-hoc LLM component judge over fundamental findings.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional Gemini model override for --component-judge (defaults to Settings.JUDGE_MODEL).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON or Markdown report output.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    judge: ComponentJudge | None = None,
    model_port: ComponentJudgeModelPort | None = None,
) -> int:
    args = parse_args(argv)
    if args.shadow_report:
        return _run_shadow_report(args)

    suite = load_fundamental_evaluation_suite(args.fixture)
    if args.component_judge:
        return _run_component_judge(args, suite, judge=judge, model_port=model_port)
    return _run_standard_eval(args, suite)


def _run_shadow_report(args: argparse.Namespace) -> int:
    runs = _load_shadow_runs(limit=args.limit)
    shadow_runs = [
        run
        for run in runs
        if run.fundamental_agent_effect is not None
        and run.fundamental_agent_effect.get("mode") == "shadow"
    ]
    report = build_shadow_report(runs)
    date_summary = summarize_agent_run_dates(shadow_runs)
    if args.json:
        report_data = report.model_dump(mode="json")
        report_data.update(date_summary)
        rendered = json.dumps(report_data, indent=2) + "\n"
    else:
        rendered = render_shadow_markdown(report) + render_agent_run_date_summary(date_summary)
    _emit_output(rendered, args.output)
    return _unpriced_exit_code(report.token_usage, args.allow_unpriced)


def _run_component_judge(
    args: argparse.Namespace,
    suite: FundamentalEvaluationSuite,
    *,
    judge: ComponentJudge | None,
    model_port: ComponentJudgeModelPort | None,
) -> int:
    results_by_case_id = _live_results_by_case_id(args, suite) if args.live else None
    resolved_judge = _resolve_component_judge(args, judge=judge, model_port=model_port)
    report = evaluate_component_suite(
        suite,
        judge=resolved_judge,
        results_by_case_id=results_by_case_id,
    )
    rendered = (
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n"
        if args.json
        else render_component_judge_markdown(report)
    )
    _emit_output(rendered, args.output)
    if _unpriced_exit_code(report.metrics.token_usage, args.allow_unpriced):
        return 1
    if report.failures or report.metrics.failed_judge_count > 0:
        return 1
    return 0


def _run_standard_eval(args: argparse.Namespace, suite: FundamentalEvaluationSuite) -> int:
    if args.live:
        _require_live_confirmation(args.confirm_cost)
        report = evaluate_live_suite(suite)
    else:
        report = evaluate_recorded_suite(suite)

    rendered = (
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n"
        if args.json
        else render_evaluation_markdown(report)
    )
    _emit_output(rendered, args.output)
    if _unpriced_exit_code(report.metrics.token_usage, args.allow_unpriced):
        return 1
    return 0 if report.gates.passed else 1


def _live_results_by_case_id(
    args: argparse.Namespace,
    suite: FundamentalEvaluationSuite,
) -> dict[str, FundamentalAssessmentResult]:
    _require_live_confirmation(args.confirm_cost)
    analyst = FundamentalAnalyst()
    return {case.case_id: analyst.assess(case.request) for case in suite.cases}


def _resolve_component_judge(
    args: argparse.Namespace,
    *,
    judge: ComponentJudge | None,
    model_port: ComponentJudgeModelPort | None,
) -> ComponentJudge:
    if judge is not None:
        return judge
    if model_port is not None:
        return ComponentJudge(model_port=model_port)
    _require_component_judge_confirmation(args.confirm_cost)
    settings = get_settings()
    model_name = args.judge_model or settings.JUDGE_MODEL
    return ComponentJudge(
        model_port=GeminiComponentJudgeModel(
            model_name=model_name,
            vertex_project=settings.VERTEX_AI_PROJECT,
            vertex_location=settings.VERTEX_AI_LOCATION,
            temperature=0.0,
            thinking_level=settings.JUDGE_THINKING_LEVEL,
        )
    )


def _emit_output(rendered: str, output_path: Path | None) -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


def _unpriced_exit_code(token_usage: dict[str, float | None], allow_unpriced: bool) -> int:
    if allow_unpriced or not has_unpriced_cost(token_usage):
        return 0
    print("Error: report contains unpriced runs; update app/pricing/catalog.json or pass --allow-unpriced.", file=sys.stderr)
    return 1


def _effective_confirm_cost(confirm_cost: str) -> str:
    return confirm_cost or os.environ.get("CONFIRM_COST", "")


def _require_live_confirmation(confirm_cost: str) -> None:
    if _effective_confirm_cost(confirm_cost).lower() != "yes":
        raise RuntimeError("Live evaluation requires --confirm-cost yes.")
    if not get_settings().VERTEX_AI_PROJECT:
        raise RuntimeError("Live evaluation requires VERTEX_AI_PROJECT.")


def _require_component_judge_confirmation(confirm_cost: str) -> None:
    if _effective_confirm_cost(confirm_cost).lower() != "yes":
        raise RuntimeError("Component judge evaluation requires --confirm-cost yes.")
    if not get_settings().VERTEX_AI_PROJECT:
        raise RuntimeError("Component judge evaluation requires VERTEX_AI_PROJECT.")


def _load_shadow_runs(*, limit: int) -> list[AgentRun]:
    engine = get_engine(os.environ.get("DATABASE_URL"))
    statement = (
        select(AgentRun)
        .where(col(AgentRun.fundamental_agent_effect).is_not(None))
        .order_by(col(AgentRun.created_at).desc())
        .limit(limit)
    )
    with get_session(engine) as session:
        return list(session.exec(statement).all())


if __name__ == "__main__":
    from app.runtime import run_job

    sys.exit(run_job(main))
