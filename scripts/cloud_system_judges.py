#!/usr/bin/env python
"""Cloud Run Job & offline CLI entrypoint for System-Level LLM Judges Panel (A-D)."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from sqlmodel import col, select

from app.db.models import AgentRun, AgentRunStep
from app.db.session import get_engine, get_session
from app.schemas.analyze import AnalysisTrace, AnalyzeResponse
from app.schemas.system_judges import SystemJudgesReport, SystemRunProjection
from app.services.redaction import redact
from app.services.system_judge_projections import (
    build_projection_from_run_steps,
    build_projection_from_trace,
)
from app.services.system_judges import SystemJudgePanel, render_system_judges_markdown
from app.settings import get_settings

CONFIRM_COST_VARIABLE = "CONFIRM_COST"
DEFAULT_CLOUD_REPORT_PATH = "/gcs/reports/release-eval/system-judges-latest.json"
DEFAULT_LIMIT = 20
DEFAULT_LOOKBACK_DAYS = 7


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-traces",
        type=Path,
        default=None,
        help="Offline JSON fixture containing AnalysisTrace object(s) instead of querying Cloud SQL.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=_env_int("SYSTEM_JUDGES_LIMIT", DEFAULT_LIMIT),
        help="Maximum recent agentic runs to evaluate.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=_env_int("SYSTEM_JUDGES_LOOKBACK_DAYS", DEFAULT_LOOKBACK_DAYS),
        help="Lookback window in days when querying Cloud SQL AgentRun rows.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional Gemini model override (defaults to Settings.JUDGE_MODEL).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=_env_optional_int("SYSTEM_JUDGES_MAX_WORKERS"),
        help="Optional concurrent worker cap for live judge calls.",
    )
    parser.add_argument(
        "--confirm-cost",
        default="",
        help="Must be 'yes' (or set CONFIRM_COST=yes) before making live Gemini judge calls.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report output path (overrides SYSTEM_JUDGES_REPORT_PATH).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON report to stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print Markdown summary to stdout.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    panel: SystemJudgePanel | None = None,
) -> int:
    args = parse_args(argv)
    if panel is None and not _is_cost_confirmed(args.confirm_cost):
        print(
            f"Error: system judges spend model budget; pass --confirm-cost yes or set {CONFIRM_COST_VARIABLE}=yes.",
            file=sys.stderr,
        )
        return 2

    projections = (
        _load_projections_from_file(args.input_traces)
        if args.input_traces is not None
        else _load_projections_from_db(limit=args.limit, lookback_days=args.lookback_days)
    )
    if panel is not None:
        active_panel = panel
    elif args.max_workers is not None:
        active_panel = SystemJudgePanel(model_name=args.judge_model, max_workers=args.max_workers)
    else:
        active_panel = SystemJudgePanel(model_name=args.judge_model)
    report = active_panel.evaluate_runs(projections)
    _emit_report(report, args=args)

    if report.metrics.failed_judge_count > 0 or report.failures:
        return 1
    return 0


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return int(raw)


def _is_cost_confirmed(cli_value: str) -> bool:
    effective = (cli_value or os.environ.get(CONFIRM_COST_VARIABLE, "")).strip().lower()
    return effective == "yes"


def _resolve_output_path(args: argparse.Namespace) -> Path | None:
    if args.output is not None:
        return Path(args.output)
    env_path = os.environ.get("SYSTEM_JUDGES_REPORT_PATH", "").strip()
    if env_path:
        return Path(env_path)
    if not args.json and args.input_traces is None:
        return Path(DEFAULT_CLOUD_REPORT_PATH)
    return None


def _emit_report(report: SystemJudgesReport, *, args: argparse.Namespace) -> None:
    payload_json = json.dumps(report.model_dump(mode="json"), indent=2)
    output_path = _resolve_output_path(args)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload_json + "\n", encoding="utf-8")

    if args.json:
        print(payload_json)
    if args.markdown or (not args.json):
        print(render_system_judges_markdown(report), end="")


def _load_projections_from_file(path: Path) -> list[SystemRunProjection]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = _extract_trace_entries(raw)
    projections: list[SystemRunProjection] = []
    for entry in entries:
        if "trace" in entry and isinstance(entry["trace"], dict):
            trace = AnalysisTrace.model_validate(entry["trace"])
            response = (
                AnalyzeResponse.model_validate(entry["response"])
                if isinstance(entry.get("response"), dict)
                else None
            )
            projections.append(build_projection_from_trace(trace, response=response))
            continue
        trace = AnalysisTrace.model_validate(entry)
        projections.append(build_projection_from_trace(trace))
    return projections


def _extract_trace_entries(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return _dict_items(raw)
    if not isinstance(raw, dict):
        raise ValueError("Unsupported trace fixture JSON structure.")
    for key in ("traces", "runs"):
        if isinstance(raw.get(key), list):
            return _dict_items(raw[key])
    return [raw]


def _dict_items(items: Sequence[Any]) -> list[dict[str, Any]]:
    return [item for item in items if isinstance(item, dict)]


def _load_projections_from_db(*, limit: int, lookback_days: int) -> list[SystemRunProjection]:
    if limit <= 0:
        return []
    settings = get_settings()
    engine = get_engine(settings.DATABASE_URL)
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, lookback_days))
    runs = _query_agent_runs(engine, cutoff=cutoff, limit=limit)
    if not runs:
        return []
    steps_by_run = _query_agent_run_steps(engine, [run.run_id for run in runs])
    return [
        build_projection_from_run_steps(run, steps_by_run.get(run.run_id, ()))
        for run in runs
    ]


def _query_agent_runs(engine: Any, *, cutoff: datetime, limit: int) -> list[AgentRun]:
    statement = (
        select(AgentRun)
        .where(col(AgentRun.entered_agent_layer).is_(True))
        .where(col(AgentRun.created_at) >= cutoff)
        .order_by(col(AgentRun.created_at).desc())
        .limit(limit)
    )
    with get_session(engine) as session:
        return list(session.exec(statement).all())


def _query_agent_run_steps(
    engine: Any,
    run_ids: Sequence[str],
) -> dict[str, list[AgentRunStep]]:
    if not run_ids:
        return {}
    statement = (
        select(AgentRunStep)
        .where(col(AgentRunStep.run_id).in_(list(run_ids)))
        .order_by(col(AgentRunStep.run_id), col(AgentRunStep.sequence))
    )
    with get_session(engine) as session:
        rows = list(session.exec(statement).all())
    grouped: dict[str, list[AgentRunStep]] = {}
    for row in rows:
        grouped.setdefault(row.run_id, []).append(row)
    return grouped


def _run_entrypoint() -> int:
    try:
        return main()
    except Exception as exc:
        print(redact(f"System judges failed: {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    from app.runtime import run_job

    sys.exit(run_job(_run_entrypoint))
