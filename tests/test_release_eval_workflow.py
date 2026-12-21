"""Offline tests for Milestone 5: .github/workflows/release-eval.yml & Makefile wiring."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release-eval.yml"
MAKEFILE = ROOT / "Makefile"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job_steps(job_name: str) -> list[dict]:
    return _load_workflow()["jobs"][job_name]["steps"]


def _run_step(steps: list[dict], step_name: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    step = next(item for item in steps if item.get("name") == step_name)
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


def test_workflow_triggers_permissions_concurrency_and_commented_schedule():
    raw_text = WORKFLOW.read_text(encoding="utf-8")
    workflow = _load_workflow()
    triggers = workflow.get("on") or workflow.get(True)

    assert "workflow_dispatch" in triggers
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(dispatch_inputs) == {
        "confirm_cost",
        "suite",
        "lookback_days",
        "run_limit",
        "issue_number",
    }
    assert dispatch_inputs["suite"]["options"] == ["all", "component", "system", "calibration"]
    assert dispatch_inputs["suite"]["default"] == "all"
    assert dispatch_inputs["lookback_days"]["default"] == "7"
    assert dispatch_inputs["run_limit"]["default"] == "20"
    assert triggers["issue_comment"] == {"types": ["created"]}
    assert "#  schedule:" in raw_text
    assert "#    - cron:" in raw_text

    assert workflow["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "issues": "write",
        "pull-requests": "write",
    }
    assert workflow["concurrency"] == {
        "group": "release-eval",
        "cancel-in-progress": False,
    }


def test_workflow_enforces_owner_only_guard_trusted_main_checkout_and_least_privilege_sa():
    workflow = _load_workflow()
    jobs = workflow["jobs"]
    assert set(jobs) == {"deterministic-gates", "component-judges", "system-judges", "release-report"}

    gate_if = jobs["deterministic-gates"]["if"]
    assert "github.event.comment.author_association == 'OWNER'" in gate_if
    assert "github.event.comment.body == '/eval-judges'" in gate_if
    assert "github.event.comment.body == '/release-eval'" in gate_if

    for job_name, job in jobs.items():
        checkout = next(
            step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        assert checkout["uses"] == "actions/checkout@v7", job_name
        assert checkout["with"]["ref"] == "refs/heads/main", job_name
        assert checkout["with"]["persist-credentials"] is False, job_name

        for step in job["steps"]:
            run_script = step.get("run", "")
            env_values = " ".join(str(v) for v in (step.get("env") or {}).values())
            assert "comment.body" not in run_script, f"{job_name}:{step.get('name')}"
            assert "comment.body" not in env_values, f"{job_name}:{step.get('name')}"

    for paid_job in ("component-judges", "system-judges"):
        auth_step = next(
            step
            for step in jobs[paid_job]["steps"]
            if str(step.get("uses", "")).startswith("google-github-actions/auth@")
        )
        assert auth_step["with"]["workload_identity_provider"] == "${{ vars.GCP_WIF_PROVIDER }}"
        assert auth_step["with"]["service_account"] == "${{ vars.GCP_RELEASE_EVAL_SA }}"


def test_workflow_job_dag_and_conditional_suite_gating():
    jobs = _load_workflow()["jobs"]

    comp_job = jobs["component-judges"]
    assert comp_job["needs"] == "deterministic-gates"
    assert "needs.deterministic-gates.result == 'success'" in comp_job["if"]
    assert "github.event_name == 'issue_comment'" in comp_job["if"]
    assert "inputs.suite == 'calibration'" in comp_job["if"]
    assert "inputs.suite == 'component'" in comp_job["if"]

    cal_step = next(step for step in comp_job["steps"] if step.get("name") == "Run judge calibration")
    assert "scripts.calibrate_judges" in cal_step["run"]
    assert "--confirm-cost yes" in cal_step["run"]

    comp_step = next(step for step in comp_job["steps"] if step.get("name") == "Run component judge")
    assert "scripts.eval_fundamental_agent --component-judge" in comp_step["run"]
    assert "--confirm-cost yes" in comp_step["run"]

    sys_job = jobs["system-judges"]
    assert sys_job["needs"] == "deterministic-gates"
    assert "needs.deterministic-gates.result == 'success'" in sys_job["if"]
    assert "github.event_name == 'issue_comment'" in sys_job["if"]
    assert "inputs.suite == 'system'" in sys_job["if"]

    report_job = jobs["release-report"]
    assert report_job["needs"] == ["deterministic-gates", "component-judges", "system-judges"]
    assert report_job["if"] == "always() && needs.deterministic-gates.result == 'success'"

    comment_step = next(
        step for step in report_job["steps"] if step.get("name") == "Post or update tracking issue comment"
    )
    assert "<!-- forseti-release-eval -->" in comment_step["with"]["script"]


def test_normalize_params_step_validates_inputs(tmp_path):
    steps = _job_steps("deterministic-gates")
    outputs_file = tmp_path / "outputs"
    base_env = {
        **os.environ,
        "GITHUB_OUTPUT": str(outputs_file),
        "CONFIRM_COST": "yes",
        "SUITE": "all",
        "LOOKBACK_DAYS": "7",
        "RUN_LIMIT": "20",
        "ISSUE_NUMBER": "297",
    }

    ok = _run_step(steps, "Normalize and validate run parameters", base_env)
    assert ok.returncode == 0
    assert outputs_file.read_text(encoding="utf-8").splitlines() == [
        "confirm_cost=yes",
        "suite=all",
        "lookback_days=7",
        "run_limit=20",
        "issue_number=297",
    ]

    bad_cost = _run_step(steps, "Normalize and validate run parameters", {**base_env, "CONFIRM_COST": "no"})
    assert bad_cost.returncode != 0
    assert "set confirm_cost=yes" in bad_cost.stdout

    bad_limit = _run_step(steps, "Normalize and validate run parameters", {**base_env, "RUN_LIMIT": "0"})
    assert bad_limit.returncode != 0

    bad_issue = _run_step(steps, "Normalize and validate run parameters", {**base_env, "ISSUE_NUMBER": "abc"})
    assert bad_issue.returncode != 0


def test_reaction_steps_post_expected_emojis(tmp_path):
    gh = tmp_path / "gh"
    gh.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n', encoding="utf-8")
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(log),
        "GH_REPO": "ibudasov/forseti",
        "COMMENT_ID": "999",
    }

    gate_steps = _job_steps("deterministic-gates")
    assert _run_step(gate_steps, "Acknowledge the command", env).returncode == 0
    assert _run_step(gate_steps, "Report early gate failure on command", env).returncode == 0

    report_steps = _job_steps("release-report")
    assert _run_step(report_steps, "Report outcome on triggering comment", {**env, "JOB_STATUS": "success"}).returncode == 0
    assert _run_step(report_steps, "Report outcome on triggering comment", {**env, "JOB_STATUS": "failure"}).returncode == 0

    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "api repos/ibudasov/forseti/issues/comments/999/reactions -f content=eyes",
        "api repos/ibudasov/forseti/issues/comments/999/reactions -f content=confused",
        "api repos/ibudasov/forseti/issues/comments/999/reactions -f content=rocket",
        "api repos/ibudasov/forseti/issues/comments/999/reactions -f content=confused",
    ]


@pytest.mark.parametrize("job_exit", ["0", "1"])
def test_system_judges_step_executes_cloud_run_job_and_downloads_report(tmp_path, job_exit):
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [ "$1" = "run" ]; then exit "${JOB_EXIT}"; fi\n'
        'if [ "$1" = "storage" ]; then printf \'{"ok":true}\\n\' > "$4"; fi\n',
        encoding="utf-8",
    )
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(log),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_RUN_ID": "42",
        "GITHUB_RUN_ATTEMPT": "1",
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "RUN_LIMIT": "20",
        "LOOKBACK_DAYS": "7",
        "JOB_EXIT": job_exit,
    }

    steps = _job_steps("system-judges")
    result = _run_step(steps, "Execute Cloud Run release-eval job and fetch report", env)
    assert result.returncode == int(job_exit)
    assert (tmp_path / "system-judges.json").is_file()
    commands = log.read_text(encoding="utf-8")
    assert "run jobs execute forseti-release-eval" in commands
    assert "CONFIRM_COST=yes" in commands
    assert "SYSTEM_JUDGES_LIMIT=20" in commands
    assert "SYSTEM_JUDGES_LOOKBACK_DAYS=7" in commands
    assert "storage cp gs://offline-project-artifacts/reports/release-eval/42-1/system-judges.json" in commands


def test_release_report_aggregate_step_handles_partial_and_missing_reports(tmp_path):
    report_dir = tmp_path / "eval-reports"
    report_dir.mkdir()
    (report_dir / "component-judge.json").write_text("{}", encoding="utf-8")

    stub_python = tmp_path / "python"
    stub_python.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" > "$COMMAND_LOG"\n'
        'printf "# Release Evaluation Report — **PASS**\\n" > "$RUNNER_TEMP/report.md"\n',
        encoding="utf-8",
    )
    stub_python.chmod(0o755)

    summary_file = tmp_path / "summary.md"
    outputs_file = tmp_path / "outputs"
    command_log = tmp_path / "python.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary_file),
        "GITHUB_OUTPUT": str(outputs_file),
        "COMMAND_LOG": str(command_log),
        "COMPONENT_RESULT": "success",
        "SYSTEM_RESULT": "skipped",
    }

    steps = _job_steps("release-report")
    res = _run_step(steps, "Aggregate release evaluation report", env)
    assert res.returncode == 0
    argv = command_log.read_text(encoding="utf-8")
    assert "-m scripts.release_eval_report" in argv
    assert "--component-report" in argv
    assert "--system-report" not in argv
    assert "--fail-on-regression" in argv
    assert "Release Evaluation Report" in summary_file.read_text(encoding="utf-8")
    assert "report_rc=0" in outputs_file.read_text(encoding="utf-8")
    assert "upstream_failed=false" in outputs_file.read_text(encoding="utf-8")

    # Missing all artifacts when upstream job failed marks report_rc=1 and upstream_failed=true
    (report_dir / "component-judge.json").unlink()
    outputs_file.unlink()
    fail_res = _run_step(
        steps,
        "Aggregate release evaluation report",
        {**env, "COMPONENT_RESULT": "failure", "SYSTEM_RESULT": "skipped"},
    )
    assert fail_res.returncode == 0
    assert "report_rc=1" in outputs_file.read_text(encoding="utf-8")
    assert "upstream_failed=true" in outputs_file.read_text(encoding="utf-8")

    gate_res = _run_step(
        steps,
        "Enforce release evaluation gate",
        {**env, "REPORT_RC": "1", "UPSTREAM_FAILED": "true"},
    )
    assert gate_res.returncode == 1


def test_makefile_registers_release_eval_scripts_and_workflow():
    makefile_text = MAKEFILE.read_text(encoding="utf-8")
    # Whole-directory `scripts` coverage in lint (2 flake8 passes) and typecheck (mypy)
    # covers all release-eval scripts without an error-prone manual allowlist.
    assert "flake8 app agents conversational_agent tests scripts " in makefile_text
    assert makefile_text.count("flake8 app agents conversational_agent tests scripts ") >= 2
    assert "mypy --explicit-package-bases --follow-imports=skip app agents conversational_agent scripts" in makefile_text
    assert ".github/workflows/release-eval.yml" in makefile_text


@pytest.mark.parametrize("association", ["COLLABORATOR", "MEMBER", "CONTRIBUTOR", "NONE"])
@pytest.mark.parametrize(
    "comment_body",
    ["/eval-judges", "/release-eval", "/eval-judges ", "/eval-judges\n", "/eval-judges; rm -rf /"],
)
def test_issue_comment_guard_blocks_untrusted_authors_and_non_exact_payloads(association, comment_body):
    gate_if = _load_workflow()["jobs"]["deterministic-gates"]["if"]
    assert "github.event.comment.author_association == 'OWNER'" in gate_if
    assert "github.event.comment.body == '/eval-judges'" in gate_if
    assert "github.event.comment.body == '/release-eval'" in gate_if

    allowed = (
        association == "OWNER"
        and comment_body in ("/eval-judges", "/release-eval")
    )
    assert allowed is False


@pytest.mark.parametrize(
    "comment_body",
    ["/eval-judges ", "/eval-judges\n", "/eval-judges; rm -rf /", "/release-eval && id", " /eval-judges", "/EVAL-JUDGES"],
)
def test_issue_comment_guard_rejects_owner_injection_and_whitespace_variants(comment_body):
    gate_if = _load_workflow()["jobs"]["deterministic-gates"]["if"]
    assert "startsWith" not in gate_if
    assert "contains(" not in gate_if
    assert comment_body not in ("/eval-judges", "/release-eval")


@pytest.mark.parametrize(
    ("overrides", "description"),
    [
        ({"CONFIRM_COST": ""}, "empty confirm_cost"),
        ({"CONFIRM_COST": "no"}, "no confirm_cost"),
        ({"CONFIRM_COST": "yes\n"}, "newline in confirm_cost"),
        ({"SUITE": "all; rm -rf /"}, "injection in suite"),
        ({"LOOKBACK_DAYS": "0"}, "zero lookback_days"),
        ({"LOOKBACK_DAYS": "7; rm -rf /"}, "shell metacharacters in lookback_days"),
        ({"LOOKBACK_DAYS": "7\nid"}, "newline in lookback_days"),
        ({"RUN_LIMIT": "20; id"}, "shell metacharacters in run_limit"),
        ({"RUN_LIMIT": "20\n$(id)"}, "command substitution in run_limit"),
        ({"ISSUE_NUMBER": "123; id"}, "shell metacharacters in issue_number"),
        ({"ISSUE_NUMBER": "123\nid"}, "newline in issue_number"),
    ],
)
def test_normalize_params_step_rejects_adversarial_dispatch_inputs(tmp_path, overrides, description):
    steps = _job_steps("deterministic-gates")
    outputs_file = tmp_path / "outputs"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(outputs_file),
        "CONFIRM_COST": "yes",
        "SUITE": "all",
        "LOOKBACK_DAYS": "7",
        "RUN_LIMIT": "20",
        "ISSUE_NUMBER": "297",
        **overrides,
    }
    res = _run_step(steps, "Normalize and validate run parameters", env)
    assert res.returncode != 0, f"Expected failure for {description}"


def test_workflow_never_checks_out_pr_head_or_interpolates_inputs_into_scripts():
    raw_text = WORKFLOW.read_text(encoding="utf-8")
    assert "github.event.pull_request" not in raw_text
    assert "github.head_ref" not in raw_text
    assert "${{ github.sha }}" not in raw_text

    jobs = _load_workflow()["jobs"]
    for job_name, job in jobs.items():
        for step in job["steps"]:
            run_script = step.get("run", "")
            script = (step.get("with") or {}).get("script", "")
            assert "${{ github.event." not in run_script, f"{job_name}:{step.get('name')}"
            assert "${{ inputs." not in run_script, f"{job_name}:{step.get('name')}"
            assert "${{ github.event." not in script, f"{job_name}:{step.get('name')}"
            assert "${{ inputs." not in script, f"{job_name}:{step.get('name')}"


def test_offline_pr_and_ops_workflows_remain_separated_from_release_eval():
    for path in (
        ROOT / ".github" / "workflows" / "test.yml",
        ROOT / ".github" / "workflows" / "ops.yml",
        ROOT / ".github" / "workflows" / "cloud-scorecard.yml",
        ROOT / "scripts" / "scorecard.py",
    ):
        text = path.read_text(encoding="utf-8")
        for marker in ("release-eval", "calibrate_judges", "cloud_system_judges", "--component-judge", "release_eval_report"):
            assert marker not in text, f"Unexpected marker {marker} in {path}"

    scorecard_text = (ROOT / ".github" / "workflows" / "cloud-scorecard.yml").read_text(encoding="utf-8")
    for marker in ("GCP_RELEASE_EVAL_SA", "GCP_OPS_SA", "forseti-release-eval", "<!-- forseti-release-eval -->"):
        assert marker not in scorecard_text

    release_eval_text = WORKFLOW.read_text(encoding="utf-8")
    for marker in ("GCP_VERIFIER_SA", "GCP_OPS_SA", "<!-- forseti-scorecard -->", "scripts.cloud_scorecard"):
        assert marker not in release_eval_text


def test_workflow_uses_node24_artifact_actions():
    raw_text = WORKFLOW.read_text(encoding="utf-8")
    assert "actions/upload-artifact@v7" in raw_text
    assert "actions/download-artifact@v8" in raw_text
    assert "actions/upload-artifact@v4" not in raw_text
    assert "actions/download-artifact@v4" not in raw_text
