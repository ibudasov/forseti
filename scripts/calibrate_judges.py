#!/usr/bin/env python
"""CLI entrypoint for calibrating Component and System LLM Judges (Milestone 4)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from app.schemas.judge_calibration import CalibrationCorpus, CalibrationReport
from app.services.component_judge import ComponentJudge, ComponentJudgeModelPort
from app.services.judge_calibration import (
    DEFAULT_CALIBRATION_CORPUS,
    load_calibration_corpus,
    render_calibration_markdown,
    run_judge_calibration,
)
from app.services.redaction import redact
from app.services.system_judges import SystemJudgeModelPort, SystemJudgePanel

CONFIRM_COST_VARIABLE = "CONFIRM_COST"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CALIBRATION_CORPUS,
        help="Path to calibration corpus JSON fixture.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional Gemini model override (defaults to Settings.JUDGE_MODEL).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent judge worker threads (defaults to 3 for live runs, 1 for injected stubs).",
    )
    parser.add_argument(
        "--confirm-cost",
        default="",
        help="Must be 'yes' (or set CONFIRM_COST=yes) before making live Vertex AI calls.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON or Markdown calibration report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON calibration report to stdout.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print Markdown calibration summary to stdout.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    *,
    component_judge: ComponentJudge | None = None,
    system_panel: SystemJudgePanel | None = None,
    component_model_port: ComponentJudgeModelPort | None = None,
    system_model_port: SystemJudgeModelPort | None = None,
) -> int:
    args = parse_args(argv)
    corpus = load_calibration_corpus(args.corpus)
    if _needs_cost_confirmation(
        corpus=corpus,
        component_judge=component_judge,
        system_panel=system_panel,
        component_model_port=component_model_port,
        system_model_port=system_model_port,
    ) and not _is_cost_confirmed(args.confirm_cost):
        print(
            "Error: judge calibration spends model budget; "
            f"pass --confirm-cost yes or set {CONFIRM_COST_VARIABLE}=yes.",
            file=sys.stderr,
        )
        return 2

    report = run_judge_calibration(
        corpus,
        component_judge=component_judge,
        system_panel=system_panel,
        component_model_port=component_model_port,
        system_model_port=system_model_port,
        judge_model_name=args.judge_model,
        max_workers=args.max_workers,
    )
    _emit_report(report, args=args)
    return 0 if report.gate.passed else 1


def _needs_cost_confirmation(
    *,
    corpus: CalibrationCorpus,
    component_judge: ComponentJudge | None,
    system_panel: SystemJudgePanel | None,
    component_model_port: ComponentJudgeModelPort | None,
    system_model_port: SystemJudgeModelPort | None,
) -> bool:
    has_component_inject = component_judge is not None or component_model_port is not None
    has_system_inject = system_panel is not None or system_model_port is not None
    if not has_component_inject and not has_system_inject:
        return True
    if corpus.component_samples and not has_component_inject:
        return True
    if corpus.system_samples and not has_system_inject:
        return True
    return False


def _is_cost_confirmed(cli_value: str) -> bool:
    effective = (cli_value or os.environ.get(CONFIRM_COST_VARIABLE, "")).strip().lower()
    return effective == "yes"


def _emit_report(report: CalibrationReport, *, args: argparse.Namespace) -> None:
    payload_json = json.dumps(report.model_dump(mode="json"), indent=2) + "\n"
    markdown_text = render_calibration_markdown(report)

    if args.output is not None:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        use_json_file = bool(args.json or (not args.markdown and output_path.suffix.lower() == ".json"))
        output_path.write_text(payload_json if use_json_file else markdown_text, encoding="utf-8")

    if args.json:
        print(payload_json, end="")
    if args.markdown or not args.json:
        print(markdown_text, end="")


def _run_entrypoint() -> int:
    try:
        return main()
    except Exception as exc:
        print(redact(f"Judge calibration failed: {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    from app.runtime import run_job

    sys.exit(run_job(_run_entrypoint))
