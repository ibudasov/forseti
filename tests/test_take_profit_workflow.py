"""Offline black-box acceptance tests for .github/workflows/take-profit.yml & Makefile wiring."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "take-profit.yml"
MAKEFILE = ROOT / "Makefile"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _job_steps(job_name: str) -> list[dict]:
    return _load_workflow()["jobs"][job_name]["steps"]


def _run_step(steps: list[dict], step_name: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    step = next(item for item in steps if item.get("name") == step_name)
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


def test_workflow_trigger_inputs_permissions_and_concurrency():
    workflow = _load_workflow()
    triggers = workflow.get("on") or workflow.get(True)

    assert set(triggers) == {"workflow_dispatch"}
    dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(dispatch_inputs) == {"trading_environment", "dry_run"}

    env_input = dispatch_inputs["trading_environment"]
    assert env_input["type"] == "choice"
    assert env_input["options"] == ["paper", "live"]
    assert env_input["default"] == "paper"
    assert env_input["required"] is True

    dry_run_input = dispatch_inputs["dry_run"]
    assert dry_run_input["type"] == "boolean"
    assert dry_run_input["default"] is False

    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["concurrency"] == {
        "group": "take-profit-${{ inputs.trading_environment }}",
        "cancel-in-progress": False,
    }


def test_authorize_job_has_no_environment_secrets_or_checkout_and_gates_take_profit():
    workflow = _load_workflow()
    jobs = workflow["jobs"]
    assert set(jobs) == {"authorize", "take_profit"}

    authorize_job = jobs["authorize"]
    assert "environment" not in authorize_job
    authorize_yaml = yaml.safe_dump(authorize_job)
    assert "secrets." not in authorize_yaml
    for step in authorize_job["steps"]:
        assert not str(step.get("uses", "")).startswith("actions/checkout")

    tp_job = jobs["take_profit"]
    assert tp_job["needs"] == "authorize"
    assert tp_job["environment"] == "${{ inputs.trading_environment }}"
    tp_if = tp_job["if"]
    for guard in (
        "needs.authorize.result == 'success'",
        "github.event_name == 'workflow_dispatch'",
        "github.actor == github.repository_owner",
        "github.triggering_actor == github.repository_owner",
    ):
        assert guard in tp_if


@pytest.mark.parametrize(
    ("actor", "triggering_actor", "owner", "event_name", "expected_rc"),
    [
        ("ibudasov", "ibudasov", "ibudasov", "workflow_dispatch", 0),
        ("Ibudasov", "IBUDASOV", "ibudasov", "workflow_dispatch", 0),
        ("someone-else", "ibudasov", "ibudasov", "workflow_dispatch", 1),
        ("ibudasov", "someone-else", "ibudasov", "workflow_dispatch", 1),
        ("", "ibudasov", "ibudasov", "workflow_dispatch", 1),
        ("ibudasov", "", "ibudasov", "workflow_dispatch", 1),
        ("ibudasov", "ibudasov", "", "workflow_dispatch", 1),
        ("ibudasov\nattacker", "ibudasov", "ibudasov", "workflow_dispatch", 1),
        ("ibudasov", "ibudasov\rattacker", "ibudasov", "workflow_dispatch", 1),
        ("ibudasov", "ibudasov", "ibudasov", "push", 1),
        ("ibudasov", "ibudasov", "ibudasov", "issue_comment", 1),
    ],
)
def test_authorize_step_permits_owner_and_rejects_non_owner_or_bad_event(
    actor: str,
    triggering_actor: str,
    owner: str,
    event_name: str,
    expected_rc: int,
):
    steps = _job_steps("authorize")
    env = {
        **os.environ,
        "EVENT_NAME": event_name,
        "GITHUB_ACTOR": actor,
        "GITHUB_TRIGGERING_ACTOR": triggering_actor,
        "GITHUB_REPOSITORY_OWNER": owner,
    }
    res = _run_step(steps, "Verify triggering actor is repository owner", env)
    if expected_rc == 0:
        assert res.returncode == 0
    else:
        assert res.returncode != 0


def test_take_profit_job_checkout_injection_hygiene_summary_and_cleanup(tmp_path):
    jobs = _load_workflow()["jobs"]
    tp_steps = jobs["take_profit"]["steps"]

    checkout = next(step for step in tp_steps if str(step.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "refs/heads/main"
    assert checkout["with"]["persist-credentials"] is False

    for job_name, job in jobs.items():
        for step in job["steps"]:
            run_script = step.get("run", "")
            assert "${{ inputs." not in run_script, f"{job_name}:{step.get('name')}"
            assert "${{ github.event." not in run_script, f"{job_name}:{step.get('name')}"

    summary_step = next(step for step in tp_steps if step.get("name") == "Publish take-profit summary")
    assert summary_step["if"] == "always()"

    cleanup_step = next(step for step in tp_steps if step.get("name") == "Remove runner-local captures")
    assert cleanup_step["if"] == "always()"
    assert "take-profit-report.md" in cleanup_step["run"]

    report_file = tmp_path / "take-profit-report.md"
    summary_file = tmp_path / "step-summary.md"
    report_file.write_text("# Take-Profit Summary\n", encoding="utf-8")

    pub_res = subprocess.run(
        ["bash", "-c", summary_step["run"]],
        cwd=tmp_path,
        env={**os.environ, "GITHUB_STEP_SUMMARY": str(summary_file)},
        capture_output=True,
        text=True,
    )
    assert pub_res.returncode == 0
    assert "Take-Profit Summary" in summary_file.read_text(encoding="utf-8")

    clean_res = subprocess.run(
        ["bash", "-c", cleanup_step["run"]],
        cwd=tmp_path,
        env=os.environ,
        capture_output=True,
        text=True,
    )
    assert clean_res.returncode == 0
    assert not report_file.exists()


@pytest.mark.parametrize(
    ("trading_env", "dry_run", "expected_execute"),
    [
        ("paper", "false", True),
        ("live", "false", True),
        ("paper", "true", False),
        ("live", "true", False),
        ("paper", "", True),
    ],
)
def test_take_profit_step_routes_environment_and_dry_run_flags(
    tmp_path: Path,
    trading_env: str,
    dry_run: str,
    expected_execute: bool,
):
    stub_python = tmp_path / "python3"
    stub_python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" > "$COMMAND_LOG"\n',
        encoding="utf-8",
    )
    stub_python.chmod(0o755)
    command_log = tmp_path / "python3.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(command_log),
        "TRADING_ENVIRONMENT": trading_env,
        "DRY_RUN": dry_run,
    }
    res = _run_step(_job_steps("take_profit"), "Close profitable open positions", env)
    assert res.returncode == 0
    argv = command_log.read_text(encoding="utf-8").strip().split()
    expected_prefix = [
        "-m",
        "scripts.take_profit",
        "--environment",
        trading_env,
        "--markdown",
        "--output",
        "take-profit-report.md",
    ]
    if expected_execute:
        expected_prefix.append("--execute")
    assert argv == expected_prefix


@pytest.mark.parametrize(
    ("trading_env", "dry_run"),
    [
        ("staging", "false"),
        ("", "false"),
        ("paper; rm -rf /", "false"),
        ("paper\nid", "false"),
        ("paper", "yes"),
        ("paper", "true; id"),
    ],
)
def test_take_profit_step_rejects_invalid_inputs_before_invoking_python(
    tmp_path: Path,
    trading_env: str,
    dry_run: str,
):
    stub_python = tmp_path / "python3"
    stub_python.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" > "$COMMAND_LOG"\n',
        encoding="utf-8",
    )
    stub_python.chmod(0o755)
    command_log = tmp_path / "python3.log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(command_log),
        "TRADING_ENVIRONMENT": trading_env,
        "DRY_RUN": dry_run,
    }
    res = _run_step(_job_steps("take_profit"), "Close profitable open positions", env)
    assert res.returncode != 0
    assert not command_log.exists()


def test_makefile_registers_take_profit_workflow_and_target():
    makefile_text = MAKEFILE.read_text(encoding="utf-8")
    assert ".github/workflows/take-profit.yml" in makefile_text
    assert "take-profit:" in makefile_text
    assert "scripts.take_profit" in makefile_text
    assert "$(DOCKER_COMPOSE)" in makefile_text
