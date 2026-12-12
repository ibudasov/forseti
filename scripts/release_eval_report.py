#!/usr/bin/env python
"""CLI entrypoint to aggregate release-eval judge reports and compare against baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from app.schemas.component_judge import ComponentJudgeReport
from app.schemas.judge_calibration import CalibrationReport
from app.schemas.system_judges import SystemJudgesReport
from app.services.redaction import redact
from app.services.release_eval_report import (
    aggregate_release_eval_report,
    load_release_eval_baseline,
    render_release_eval_markdown,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to committed release-eval baseline JSON.",
    )
    parser.add_argument(
        "--component-report",
        type=Path,
        default=None,
        help="Optional path to ComponentJudgeReport JSON.",
    )
    parser.add_argument(
        "--system-report",
        type=Path,
        default=None,
        help="Optional path to SystemJudgesReport JSON.",
    )
    parser.add_argument(
        "--calibration-report",
        type=Path,
        default=None,
        help="Optional path to CalibrationReport JSON.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write rendered Markdown report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write aggregated ReleaseEvalReport JSON.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 1 when report verdict is FAIL.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (
        args.component_report is None
        and args.system_report is None
        and args.calibration_report is None
    ):
        print(
            "Error: at least one of --component-report, --system-report, or --calibration-report is required.",
            file=sys.stderr,
        )
        return 2

    baseline = load_release_eval_baseline(args.baseline)
    component_report = (
        ComponentJudgeReport.model_validate_json(args.component_report.read_text(encoding="utf-8"))
        if args.component_report is not None
        else None
    )
    system_report = (
        SystemJudgesReport.model_validate_json(args.system_report.read_text(encoding="utf-8"))
        if args.system_report is not None
        else None
    )
    calibration_report = (
        CalibrationReport.model_validate_json(args.calibration_report.read_text(encoding="utf-8"))
        if args.calibration_report is not None
        else None
    )

    report = aggregate_release_eval_report(
        baseline=baseline,
        component_report=component_report,
        system_report=system_report,
        calibration_report=calibration_report,
    )
    markdown = render_release_eval_markdown(report)
    payload_json = json.dumps(report.model_dump(mode="json"), indent=2) + "\n"

    _write_optional_file(args.markdown_out, markdown)
    _write_optional_file(args.json_out, payload_json)
    if args.markdown_out is None:
        print(markdown, end="")

    if args.fail_on_regression and report.verdict == "FAIL":
        return 1
    return 0


def _write_optional_file(path: Path | None, content: str) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _run_entrypoint() -> int:
    try:
        return main()
    except Exception as exc:
        print(redact(f"Release eval report aggregation failed: {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(_run_entrypoint())
