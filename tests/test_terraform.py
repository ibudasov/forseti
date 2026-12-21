"""Cloud-free policy, owner-authentication and state-migration regression tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from scripts import check_terraform_policy as policy
from scripts import doc_coverage, iam_doc, terraform_cli
from scripts.cloud_scorecard import exit_criteria

ROOT = Path(__file__).resolve().parents[1]

STUB = r'''
import json
import os
from pathlib import Path
import sys

name = Path(sys.argv[0]).name
arguments = sys.argv[1:]
with Path(os.environ["STUB_LOG"]).open("a") as log:
    log.write(json.dumps({
        "name": name, "args": arguments,
        "github_token": os.environ.get("GITHUB_TOKEN"),
        "gh_token": os.environ.get("GH_TOKEN"),
    }) + "\n")
if name == "gh":
    if arguments == ["auth", "token"]:
        print("owner-test-token")
        raise SystemExit(int(os.environ.get("STUB_TOKEN_FAILURE", "0")))
    if os.environ.get("STUB_PERMISSION_FAILURE"):
        raise SystemExit(1)
    if arguments == ["api", "user"]:
        print(json.dumps({"login": os.environ.get("STUB_LOGIN", "ibudasov")}))
    elif arguments == ["api", "repos/ibudasov/forseti"]:
        print('{"permissions": {"admin": true}}')
    else:
        print("{}")
elif name == "gcloud":
    if arguments[:3] == ["auth", "application-default", "print-access-token"]:
        print("dummy-adc-token")
        raise SystemExit(int(os.environ.get("STUB_ADC_FAILURE", "0")))
    if os.environ.get("STUB_BUCKET_DENIED"):
        print("HTTPError 403: permission denied", file=sys.stderr)
        raise SystemExit(1)
    if os.environ.get("STUB_BUCKET_EXISTS"):
        print("{}")
    else:
        print("HTTPError 404: bucket not found", file=sys.stderr)
        raise SystemExit(1)
elif name == "docker":
    directory = Path(os.environ["STUB_ROOT"]) / "infra/terraform/bootstrap"
    if arguments[-1] == "apply" and not (directory / "backend.generated.tf").exists():
        (directory / "terraform.tfstate").write_text('{"serial": 1}')
        (directory / "terraform.tfstate.backup").write_text('{"serial": 0}')
        if os.environ.get("STUB_APPLY_FAILURE"):
            raise SystemExit(1)
    if "-migrate-state" in arguments and os.environ.get("STUB_MIGRATION_FAILURE"):
        raise SystemExit(1)
'''


@pytest.fixture
def owner_tools(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    directory = root / "infra/terraform/bootstrap"
    directory.mkdir(parents=True)
    home = tmp_path / "home"
    credentials = home / ".config/gcloud/application_default_credentials.json"
    credentials.parent.mkdir(parents=True)
    credentials.write_text('{"type":"authorized_user"}')
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ("gh", "gcloud", "docker"):
        executable = binaries / name
        executable.write_text(f"#!{sys.executable}\n{STUB}")
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binaries}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "commands.jsonl"))
    monkeypatch.setenv("STUB_ROOT", str(root))
    monkeypatch.setenv("GITHUB_TOKEN", "codespace-test-token")
    monkeypatch.setenv("GH_TOKEN", "ambient-test-token")
    monkeypatch.delenv("TF_GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(terraform_cli, "ROOT", root)
    return directory, credentials, tmp_path / "commands.jsonl"


def commands(log):
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_bootstrap_ignores_builtin_tokens_and_migrates_state(owner_tools):
    directory, _, log = owner_tools
    terraform_cli.bootstrap()
    recorded = commands(log)
    github = [command for command in recorded if command["name"] == "gh"]
    assert github[0]["args"] == ["auth", "token"]
    assert github[0]["github_token"] is None
    assert github[0]["gh_token"] is None
    assert all(command["gh_token"] == "owner-test-token" for command in github[1:])
    docker = [command for command in recorded if command["name"] == "docker"]
    assert all(command["github_token"] == "owner-test-token" for command in docker)
    assert all(command["gh_token"] is None for command in docker)
    assert any("-migrate-state" in command["args"] for command in docker)
    assert 'prefix = "bootstrap/"' in (directory / "backend.generated.tf").read_text()
    assert not (directory / "terraform.tfstate").exists()
    assert not (directory / "terraform.tfstate.backup").exists()
    assert not any("owner-test-token" in argument for command in docker for argument in command["args"])
    workloads = [
        command["args"] for command in docker
        if "/workspace/infra/terraform/main" in command["args"]
    ]
    assert workloads[0][-2:] == ["init", "-backend-config=bucket=forseti-505116-tfstate"]
    assert workloads[1][-2:] == ["state", "list"]
    assert not any("apply" in command for command in workloads)


def test_explicit_owner_token_does_not_read_ambient_login(owner_tools, monkeypatch):
    _, _, log = owner_tools
    monkeypatch.setenv("TF_GITHUB_TOKEN", "explicit-test-token")
    environment = terraform_cli.github_preflight(terraform_cli.github_environment())
    assert environment["GITHUB_TOKEN"] == "explicit-test-token"
    assert all(command["args"] != ["auth", "token"] for command in commands(log))


@pytest.mark.parametrize("kind", ["missing", "directory", "expired"])
def test_adc_failure_stops_before_terraform(owner_tools, monkeypatch, kind):
    _, credentials, log = owner_tools
    if kind != "expired":
        credentials.unlink()
    if kind == "directory":
        credentials.mkdir()
    if kind == "expired":
        monkeypatch.setenv("STUB_ADC_FAILURE", "1")
    with pytest.raises(RuntimeError, match="make gcloud-login"):
        terraform_cli.bootstrap()
    assert all(command["name"] != "docker" for command in commands(log))


@pytest.mark.parametrize("setting,value", [
    ("STUB_TOKEN_FAILURE", "1"),
    ("STUB_PERMISSION_FAILURE", "1"),
    ("STUB_LOGIN", "someone-else"),
])
def test_github_failure_stops_before_terraform(owner_tools, monkeypatch, setting, value):
    _, _, log = owner_tools
    monkeypatch.setenv(setting, value)
    with pytest.raises(RuntimeError, match="make gh-login"):
        terraform_cli.bootstrap()
    assert all(command["name"] != "docker" for command in commands(log))


def test_failed_migration_preserves_recovery_state_and_retry_cleans_up(owner_tools, monkeypatch):
    directory, _, log = owner_tools
    monkeypatch.setenv("STUB_MIGRATION_FAILURE", "1")
    with pytest.raises(subprocess.CalledProcessError):
        terraform_cli.bootstrap()
    assert (directory / "terraform.tfstate").exists()
    assert (directory / "terraform.tfstate.backup").exists()
    monkeypatch.delenv("STUB_MIGRATION_FAILURE")
    terraform_cli.bootstrap()
    assert not (directory / "terraform.tfstate").exists()
    assert sum("-migrate-state" in command["args"] for command in commands(log)) == 2


def test_fresh_checkout_reconnects_to_remote_state(owner_tools, monkeypatch):
    directory, _, log = owner_tools
    monkeypatch.setenv("STUB_BUCKET_EXISTS", "1")
    terraform_cli.bootstrap()
    assert (directory / "backend.generated.tf").exists()
    assert not any("-migrate-state" in command["args"] for command in commands(log))
    assert not (directory / "terraform.tfstate").exists()


def test_bucket_access_failure_does_not_fall_back_to_local_state(owner_tools, monkeypatch):
    directory, _, log = owner_tools
    monkeypatch.setenv("STUB_BUCKET_DENIED", "1")
    with pytest.raises(RuntimeError, match="state bucket access"):
        terraform_cli.bootstrap()
    assert not (directory / "backend.generated.tf").exists()
    assert all(command["name"] != "docker" for command in commands(log))


def test_partial_apply_keeps_local_state_for_retry(owner_tools, monkeypatch):
    directory, _, _ = owner_tools
    monkeypatch.setenv("STUB_APPLY_FAILURE", "1")
    with pytest.raises(subprocess.CalledProcessError):
        terraform_cli.bootstrap()
    assert (directory / "terraform.tfstate").exists()
    assert not (directory / "backend.generated.tf").exists()
    monkeypatch.delenv("STUB_APPLY_FAILURE")
    terraform_cli.bootstrap()
    assert (directory / "backend.generated.tf").exists()
    assert not (directory / "terraform.tfstate").exists()


@pytest.mark.parametrize("resource", [
    'resource "google_service_account_key" "key" {}',
    'resource google_service_account_key key {}',
    'resource /* comment */ "google_service_account_key" /* comment */ "key" {}',
    r'resource "google_service_account_\u006bey" "key" {}',
    'resource\n"google_project_iam_member"\n"grant" {}',
    'resource "google_service_account_iam_member" "grant" {}',
    'resource "google_storage_bucket_iam_policy" "grant" {}',
])
def test_workload_policy_rejects_identity_changes(tmp_path, resource):
    directory = tmp_path / "main"
    directory.mkdir()
    (directory / "unsafe.tf").write_text(resource)
    assert policy.check_layer(directory)


def test_policy_accepts_resource_members_and_rejects_public_access(tmp_path):
    directory = tmp_path / "main"
    directory.mkdir()
    resource = directory / "access.tf"
    resource.write_text('resource "google_storage_bucket_iam_member" "grant" { member = "owner" }')
    assert policy.check_layer(directory) == []
    resource.write_text('resource "google_storage_bucket_iam_member" "grant" { member = "allUsers" }')
    assert "public IAM principals" in policy.check_layer(directory)[0]


def test_bootstrap_policy_rejects_keys_but_allows_identity_creation(tmp_path):
    directory = tmp_path / "bootstrap"
    directory.mkdir()
    resource = directory / "identity.tf"
    resource.write_text('resource "google_service_account" "runtime" {}')
    assert policy.check_layer(directory) == []
    resource.write_text('resource "google_service_account_key" "runtime" {}')
    assert policy.check_layer(directory)


def test_policy_checks_json_resources_and_rejects_hidden_modules(tmp_path):
    directory = tmp_path / "main"
    directory.mkdir()
    resource = directory / "identity.tf.json"
    resource.write_text(json.dumps({"resource": {"google_service_account_key": {"key": {}}}}))
    assert policy.check_layer(directory)
    resource.write_text(json.dumps({"module": {"hidden": {"source": "./module"}}}))
    assert policy.check_layer(directory)
    resource.unlink()
    (directory / "module.tf").write_text('module /* first */ // second\n /* third */ "hidden" { source = "./module" }')
    assert policy.check_layer(directory)


def test_cloud_sql_instance_keeps_terraform_and_api_deletion_protections():
    sql_configuration = (ROOT / "infra/terraform/main/sql.tf").read_text()

    assert "deletion_protection = true" in sql_configuration
    assert "deletion_protection_enabled = true" in sql_configuration


def test_apply_workflow_applies_saved_plan_without_destroy_gate():
    workflow = (ROOT / ".github/workflows/infra.yml").read_text()

    assert "terraform -chdir=\"$directory\" apply -input=false apply.tfplan" in workflow
    assert "check_terraform_policy.py --plan" not in workflow
    assert "allow_destroy" not in workflow


def test_pre_approval_plan_runs_before_apply_and_writes_summary():
    workflow = (ROOT / ".github/workflows/infra.yml").read_text()
    identities = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())

    assert "name: Pre-approval workload plan" in workflow
    assert "needs: [checks, changes, plan-apply]" in workflow
    assert "needs.plan-apply.result == 'success'" in workflow
    assert "terraform -chdir=\"$directory\" plan -input=false -lock=false -no-color -out=preview.tfplan" in workflow
    assert (
        "python3 -m scripts.terraform_drift_summary "
        "--title \"Pre-approval workload plan for $short_sha\""
    ) in workflow
    assert "[Review full plan below](#full-terraform-plan)" in workflow
    assert "rm -f infra/terraform/main/preview.tfplan plan.txt plan-error.txt plan-show-error.txt" in workflow
    assert "push" in identities["service_accounts"]["forseti-tf-plan"]["workflow"]["events"]


def test_drift_workflow_summarizes_redacted_plan_and_removes_captures():
    workflow = (ROOT / ".github/workflows/infra.yml").read_text()

    assert workflow.count("      - 'scripts/terraform_drift_summary.py'") == 2
    assert (
        "terraform -chdir=infra/terraform/main plan -input=false -lock=false "
        "-detailed-exitcode -out=drift.tfplan"
    ) in workflow
    assert (
        "terraform -chdir=infra/terraform/main show -json drift.tfplan "
        "2>drift-show-error.txt | "
        "python3 -m scripts.terraform_drift_summary"
    ) in workflow
    assert "rm -f drift-error.txt drift-show-error.txt infra/terraform/main/drift.tfplan" in workflow


def test_custom_metric_alerts_wait_for_their_logging_metrics():
    monitoring = (ROOT / "infra/terraform/main/monitoring.tf").read_text()
    expected_filters = {
        "refresh_failed": (
            "daily_refresh_status",
            "cloud_run_job",
            r'metric.label.status=\"failed\"',
        ),
        "refresh_missing": (
            "daily_refresh_status",
            "cloud_run_job",
            r'metric.label.status=one_of(\"success\",\"market_closed\")',
        ),
        "daily_llm_cost": ("analysis_cost_usd", "cloud_run_revision", None),
        "unpriced_run": (
            "analysis_count",
            "cloud_run_revision",
            r'metric.label.cost_status!=\"priced\"',
        ),
        "agent_engine_errors": (
            "agent_engine_error_count",
            "aiplatform.googleapis.com/ReasoningEngine",
            None,
        ),
        "gemini_enterprise_errors": (
            "gemini_enterprise_error_count",
            "audited_resource",
            None,
        ),
    }

    for alert_policy, (metric, resource_type, label_filter) in expected_filters.items():
        declaration = (
            f'resource "google_monitoring_alert_policy" "{alert_policy}" {{\n'
            f"  depends_on = [google_logging_metric.{metric}]"
        )
        assert declaration in monitoring
        alert_start = monitoring.index(declaration)
        next_alert_start = monitoring.find(
            '\nresource "google_monitoring_alert_policy"',
            alert_start + len(declaration),
        )
        alert = monitoring[alert_start:next_alert_start if next_alert_start != -1 else None]
        if alert_policy == "daily_llm_cost":
            assert f"fetch {resource_type}" in alert
            assert f"| metric 'logging.googleapis.com/user/forseti/{metric}'" in alert
        else:
            assert (
                f'metric.type=\\"logging.googleapis.com/user/forseti/{metric}\\"'
                in alert
            )
            assert f'resource.type=\\"{resource_type}\\"' in alert
        if label_filter is not None:
            assert label_filter in alert

    refresh_missing_start = monitoring.index(
        'resource "google_monitoring_alert_policy" "refresh_missing" {'
    )
    next_alert_start = monitoring.find(
        '\nresource "google_monitoring_alert_policy"',
        refresh_missing_start + 1,
    )
    refresh_missing = monitoring[
        refresh_missing_start:next_alert_start if next_alert_start != -1 else None
    ]
    assert 'display_name = "No refresh heartbeat in 25h"' in refresh_missing
    assert "condition_threshold" in refresh_missing
    assert "condition_absent" not in refresh_missing
    assert 'metric.label.status=one_of(\\"success\\",\\"market_closed\\")' in refresh_missing
    assert 'comparison              = "COMPARISON_LT"' in refresh_missing
    assert 'duration                = "60s"' in refresh_missing
    assert "EVALUATION_MISSING_DATA_ACTIVE" in refresh_missing
    assert 'alignment_period     = "90000s"' in refresh_missing  # 25h log-metric maximum
    assert 'cross_series_reducer = "REDUCE_SUM"' in refresh_missing
    assert "84600s" not in refresh_missing

    scheduler = (ROOT / "infra/terraform/main/scheduler.tf").read_text()
    assert 'schedule         = "30 18 * * *"' in scheduler
    assert 'time_zone        = "America/New_York"' in scheduler


def test_threshold_alerts_with_evaluation_missing_data_use_nonzero_duration():
    monitoring = (ROOT / "infra/terraform/main/monitoring.tf").read_text()
    blocks = monitoring.split('\nresource "google_monitoring_alert_policy" ')[1:]
    checked = 0
    for block in blocks:
        if "evaluation_missing_data" not in block:
            continue
        checked += 1
        durations = [
            line.split("=", 1)[1].strip().strip('"')
            for line in block.splitlines()
            if line.strip().startswith("duration") and "=" in line
        ]
        assert durations, "Missing duration in alert policy setting evaluation_missing_data"
        for duration in durations:
            assert duration.endswith("s"), f"Expected seconds duration, got {duration!r}"
            seconds = int(duration[:-1])
            assert seconds > 0 and seconds % 60 == 0, (
                f"Cloud Monitoring requires a non-zero multiple of 60s when "
                f"evaluation_missing_data is set, got {duration!r}"
            )
    assert checked >= 1


def test_daily_llm_cost_alert_sums_distribution_totals_over_rolling_day():
    monitoring = (ROOT / "infra/terraform/main/monitoring.tf").read_text()
    cost_metric_start = monitoring.index(
        'resource "google_logging_metric" "analysis_cost_usd" {'
    )
    next_metric_start = monitoring.find(
        '\nresource "google_logging_metric"',
        cost_metric_start + 1,
    )
    cost_metric = monitoring[cost_metric_start:next_metric_start]
    cost_alert_start = monitoring.index(
        'resource "google_monitoring_alert_policy" "daily_llm_cost" {'
    )
    next_alert_start = monitoring.find(
        '\nresource "google_monitoring_alert_policy"',
        cost_alert_start + 1,
    )
    cost_alert = monitoring[cost_alert_start:next_alert_start]

    assert 'value_type  = "DISTRIBUTION"' in cost_metric
    assert 'unit        = "{USD}"' in cost_metric
    assert "condition_monitoring_query_language {" in cost_alert
    assert "condition_threshold {" not in cost_alert
    assert "fetch cloud_run_revision" in cost_alert
    assert "| metric 'logging.googleapis.com/user/forseti/analysis_cost_usd'" in cost_alert
    assert (
        "| group_by [], sliding(1d), "
        "[daily_cost_usd: sum(sum_from(value.analysis_cost_usd))]"
        in cost_alert
    )
    assert "| every 1m" in cost_alert
    assert (
        "| condition val() > ${var.daily_llm_cost_threshold_usd}"
        in cost_alert
    )


def test_dashboard_grid_columns_use_monitoring_int64_json_encoding():
    dashboard = json.loads(
        (ROOT / "infra/terraform/dashboards/forseti.json").read_text()
    )
    columns = dashboard["gridLayout"]["columns"]

    assert isinstance(columns, str), "Monitoring returns int64 columns as a JSON string"
    assert int(columns) > 0


def test_dashboard_datasets_use_the_monitoring_time_series_query_schema():
    dashboard = json.loads(
        (ROOT / "infra/terraform/dashboards/forseti.json").read_text()
    )
    filters = []
    for widget in dashboard["gridLayout"]["widgets"]:
        for dataset in widget["xyChart"]["dataSets"]:
            query = dataset["timeSeriesQuery"]
            assert set(query) in (
                {"timeSeriesFilter"},
                {"timeSeriesFilterRatio"},
            )
            assert "timeSeriesFilter" not in dataset
            assert "timeSeriesFilterRatio" not in dataset
            if "timeSeriesFilter" in query:
                filters.append(query["timeSeriesFilter"]["filter"])

    assert any(
        'metric.type="logging.googleapis.com/user/forseti/gemini_enterprise_session_count"' in item
        for item in filters
    )
    assert any(
        'metric.type="logging.googleapis.com/user/forseti/gemini_enterprise_error_count"' in item
        for item in filters
    )


def test_document_generation_preserves_prose_and_detects_manifest_changes():
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    document = (ROOT / "docs/gcp-access.md").read_text()
    assert iam_doc.update_document(document, manifest) == document
    manifest["service_accounts"]["forseti-api"]["project_roles"].append("new.role")
    updated = iam_doc.update_document(document, manifest)
    assert "new.role" in updated
    assert updated.split(iam_doc.START)[0] == document.split(iam_doc.START)[0]
    assert updated.split(iam_doc.END)[1] == document.split(iam_doc.END)[1]


def test_drift_summary_reports_resource_actions_without_private_values():
    plan = {
        "resource_changes": [
            {
                "address": 'google_cloud_run_v2_job_iam_member.grants["job/private-job"]',
                "type": "google_cloud_run_v2_job_iam_member",
                "change": {"actions": ["create"], "after": {"name": "private-job"}},
            },
            {
                "address": 'google_cloud_run_v2_job_iam_member.grants["job/another-private-job"]',
                "type": "google_cloud_run_v2_job_iam_member",
                "change": {"actions": ["create"], "after": {"name": "another-private-job"}},
            },
            {
                "address": 'google_secret_manager_secret.secret["private-secret"]',
                "type": "google_secret_manager_secret",
                "change": {"actions": ["delete", "create"]},
            },
            {
                "address": "google_storage_bucket.artifacts",
                "type": "google_storage_bucket",
                "change": {"actions": ["no-op"]},
            },
        ]
    }

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/terraform_drift_summary.py")],
        input=json.dumps(plan),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Plan: 2 to create, 0 to update, 1 to replace, 0 to delete." in result.stdout
    assert "| google_cloud_run_v2_job_iam_member | create | 2 |" in result.stdout
    assert "| google_secret_manager_secret | replace | 1 |" in result.stdout
    assert "private-job" not in result.stdout
    assert "private-secret" not in result.stdout


def test_drift_summary_supports_custom_title():
    plan = {"resource_changes": []}

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/terraform_drift_summary.py"),
            "--title",
            "Pre-approval workload plan for abc1234",
        ],
        input=json.dumps(plan),
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "## Pre-approval workload plan for abc1234" in result.stdout
    assert "No resource changes to summarize." in result.stdout


def test_drift_summary_rejects_invalid_json():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/terraform_drift_summary.py")],
        input="{",
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert result.stdout == ""
    assert "Invalid Terraform plan JSON" in result.stderr


def test_daily_refresh_job_and_scheduler_configuration():
    run_jobs = (ROOT / "infra/terraform/main/run_jobs.tf").read_text()
    scheduler = (ROOT / "infra/terraform/main/scheduler.tf").read_text()
    identities = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())

    assert 'resource "google_cloud_run_v2_job" "daily_refresh"' in run_jobs
    assert 'execution_environment = "EXECUTION_ENVIRONMENT_GEN2"' in run_jobs
    assert 'memory = "2Gi"' in run_jobs
    assert 'timeout               = "3600s"' in run_jobs
    assert "max_retries           = 1" in run_jobs
    assert 'RAW_DOCUMENT_DIR          = "/mnt/artifacts/raw"' in run_jobs
    assert 'REPORT_DIR                = "/mnt/artifacts/reports"' in run_jobs
    assert 'INGEST_REPORT_PATH        = "/mnt/artifacts/reports/ingest/coverage-latest.json"' in run_jobs
    assert 'EARNINGS_FALLBACK_ENABLED = "true"' in run_jobs

    assert 'resource "google_cloud_scheduler_job" "daily_refresh"' in scheduler
    assert 'schedule         = "30 18 * * *"' in scheduler
    assert 'time_zone        = "America/New_York"' in scheduler
    assert "retry_count = 1" in scheduler

    grants = {(g["kind"], g["resource"], g["member"], g["role"]) for g in identities["resource_grants"]}
    assert ("job", "forseti-daily-refresh", "forseti-scheduler", "run.invoker") in grants
    assert ("job", "forseti-daily-refresh", "forseti-ops", "run.invoker") in grants
    assert ("job", "forseti-daily-refresh", "forseti-verifier", "run.invoker") not in grants
    assert ("bucket", "forseti-505116-artifacts", "forseti-verifier", "storage.legacyBucketReader") in grants
    assert ("bucket", "forseti-505116-artifacts", "forseti-verifier", "storage.objectViewer") in grants


def test_conversational_agent_least_privilege_boundaries():
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    accounts = manifest["service_accounts"]

    agent = accounts["forseti-conversational-agent"]
    assert agent["workflow"] is None
    assert agent["act_as"] == []
    assert not agent.get("conditional_project_roles")
    assert set(agent["project_roles"]) == {
        "aiplatform.user",
        "cloudtrace.agent",
        "logging.logWriter",
    }
    assert not any(
        role.startswith(("cloudsql.", "secretmanager.", "storage.", "run."))
        for role in agent["project_roles"]
    )
    assert "forseti-conversational-agent" not in exit_criteria._resource_mutators(manifest)

    agent_grants = {
        (g["kind"], g["resource"], g["role"])
        for g in manifest["resource_grants"]
        if g["member"] == "forseti-conversational-agent"
    }
    assert agent_grants == {
        ("service", "forseti-api", "run.invoker"),
        ("bucket", "forseti-505116-agent-engine-staging", "storage.objectViewer"),
    }
    assert not any(g[0] in {"secret", "job"} for g in agent_grants)
    assert not any(g[1] == "forseti-505116-artifacts" for g in agent_grants)

    deployer = accounts["forseti-deployer"]
    assert "aiplatform.user" in deployer["project_roles"]
    assert "forseti-conversational-agent" in deployer["act_as"]
    grants = {(g["kind"], g["resource"], g["member"], g["role"]) for g in manifest["resource_grants"]}
    assert ("bucket", "forseti-505116-agent-engine-staging", "forseti-deployer", "storage.legacyBucketReader") in grants
    assert ("bucket", "forseti-505116-agent-engine-staging", "forseti-deployer", "storage.objectUser") in grants
    assert ("bucket", "forseti-505116-agent-engine-staging", "forseti-verifier", "storage.legacyBucketReader") in grants

    verifier = accounts["forseti-verifier"]
    assert "aiplatform.viewer" in verifier["project_roles"]
    assert "forseti-verifier" not in exit_criteria._resource_mutators(manifest)


def test_terraform_policy_passes_on_repository_layers():
    assert policy.check_layer(ROOT / "infra/terraform/bootstrap") == []
    assert policy.check_layer(ROOT / "infra/terraform/main") == []
    identities = ROOT / "infra/terraform/bootstrap/identities.json"
    assert policy.check_public_members(identities.read_text(), str(identities)) == []


def test_architecture_doc_covers_all_declared_main_resources():
    declared = doc_coverage.declared_resources(ROOT / "infra/terraform/main")
    document = (ROOT / "docs/architecture-gcp.md").read_text()

    assert "google_storage_bucket.agent_engine_staging" in declared
    assert "google_logging_metric.agent_engine_error_count" in declared
    assert "google_monitoring_alert_policy.agent_engine_errors" in declared
    assert "google_monitoring_alert_policy.agent_engine_5xx" in declared
    assert "google_logging_metric.gemini_enterprise_error_count" in declared
    assert "google_logging_metric.gemini_enterprise_session_count" in declared
    assert "google_monitoring_alert_policy.gemini_enterprise_errors" in declared
    assert "google_discovery_engine_data_store.forseti_placeholder" in declared
    assert "google_discovery_engine_search_engine.forseti" in declared
    assert "google_discovery_engine_search_engine_iam_member.owner" in declared
    assert "google_discovery_engine_search_engine_iam_member.authorized_group" in declared
    assert "google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent" in declared
    assert "google_cloud_run_v2_job.release_eval" in declared
    assert "google_cloud_run_v2_job_iam_binding.release_eval_invoker" in declared
    assert doc_coverage.undocumented(declared, document) == []


def test_gemini_enterprise_bootstrap_and_iam_boundaries():
    apis = (ROOT / "infra/terraform/bootstrap/apis.tf").read_text()
    audit = (ROOT / "infra/terraform/bootstrap/audit.tf").read_text()
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    accounts = manifest["service_accounts"]

    assert '"discoveryengine.googleapis.com"' in apis
    assert 'service    = "discoveryengine.googleapis.com"' in audit
    assert 'service    = "aiplatform.googleapis.com"' in audit
    for log_type in ('"ADMIN_READ"', '"DATA_READ"', '"DATA_WRITE"'):
        assert audit.count(log_type) == 2

    assert "discoveryengine.viewer" in accounts["forseti-tf-plan"]["project_roles"]
    assert "discoveryengine.admin" in accounts["forseti-tf-apply"]["project_roles"]
    assert "aiplatform.admin" in accounts["forseti-tf-apply"]["project_roles"]
    assert "discoveryengine.editor" in accounts["forseti-deployer"]["project_roles"]
    assert "discoveryengine.viewer" in accounts["forseti-verifier"]["project_roles"]
    assert "serviceusage.serviceUsageViewer" in accounts["forseti-verifier"]["project_roles"]
    assert exit_criteria._resource_mutators(manifest) == ("forseti-deployer", "forseti-tf-apply")

    for runtime_account in (
        "forseti-api",
        "forseti-jobs",
        "forseti-housekeeping",
        "forseti-scheduler",
        "forseti-conversational-agent",
    ):
        assert not any(
            role.startswith("discoveryengine.")
            for role in accounts[runtime_account]["project_roles"]
        )


def test_agent_engine_staging_bucket_and_access_registration():
    storage = (ROOT / "infra/terraform/main/storage.tf").read_text()
    outputs = (ROOT / "infra/terraform/main/outputs.tf").read_text()
    access = (ROOT / "infra/terraform/main/access.tf").read_text()

    assert 'resource "google_storage_bucket" "agent_engine_staging"' in storage
    assert 'name                        = "${var.project_id}-agent-engine-staging"' in storage
    assert "uniform_bucket_level_access = true" in storage
    assert 'public_access_prevention    = "enforced"' in storage
    assert "force_destroy               = false" in storage
    assert 'output "agent_engine_staging_bucket"' in outputs
    assert '"${var.project_id}-agent-engine-staging" = google_storage_bucket.agent_engine_staging.name' in access


def test_release_eval_identity_and_job_configuration():
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    accounts = manifest["service_accounts"]
    github_tf = (ROOT / "infra/terraform/bootstrap/github.tf").read_text()
    release_eval_tf = (ROOT / "infra/terraform/main/release_eval.tf").read_text()
    access_tf = (ROOT / "infra/terraform/main/access.tf").read_text()

    sa = accounts["forseti-release-eval"]
    assert sa["project_roles"] == ["aiplatform.user", "run.viewer", "logging.viewer"]
    assert sa["act_as"] == []
    assert sa["workflow"] == {
        "file": "release-eval.yml",
        "environment": None,
        "events": ["workflow_dispatch", "issue_comment", "schedule"],
    }
    assert "aiplatform.viewer" in accounts["forseti-verifier"]["project_roles"]
    assert exit_criteria._resource_mutators(manifest) == ("forseti-deployer", "forseti-tf-apply")

    grants = {(g["kind"], g["resource"], g["member"], g["role"]) for g in manifest["resource_grants"]}
    assert ("job", "forseti-release-eval", "forseti-release-eval", "run.jobsExecutorWithOverrides") in grants
    assert ("bucket", "forseti-505116-artifacts", "forseti-release-eval", "storage.legacyBucketReader") in grants
    assert ("bucket", "forseti-505116-artifacts", "forseti-release-eval", "storage.objectViewer") in grants
    assert "GCP_RELEASE_EVAL_SA" in github_tf

    assert 'resource "google_cloud_run_v2_job" "release_eval"' in release_eval_tf
    assert 'name                = "forseti-release-eval"' in release_eval_tf
    assert 'command = ["python", "-m", "scripts.cloud_system_judges"]' in release_eval_tf
    assert "CONFIRM_COST" not in {
        line.split("=")[0].strip()
        for line in release_eval_tf.splitlines()
        if "=" in line and not line.strip().startswith("#")
    }
    assert 'mount_path = "/gcs"' in release_eval_tf
    assert 'mount_path = "/cloudsql"' in release_eval_tf
    assert re.search(r'"forseti-release-eval"\s*=\s*google_cloud_run_v2_job\.release_eval\.name', access_tf)
    assert 'resource "google_cloud_run_v2_job_iam_binding" "release_eval_invoker"' in access_tf


def test_verifier_and_ops_workflow_separation():
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    accounts = manifest["service_accounts"]
    github_tf = (ROOT / "infra/terraform/bootstrap/github.tf").read_text()
    grants = {(g["kind"], g["resource"], g["member"], g["role"]) for g in manifest["resource_grants"]}

    verifier = accounts["forseti-verifier"]
    assert verifier["workflow"] == {
        "file": "cloud-scorecard.yml",
        "environment": None,
        "events": ["workflow_dispatch", "schedule", "workflow_run", "issue_comment"],
    }
    assert verifier["act_as"] == []

    ops = accounts["forseti-ops"]
    assert ops["workflow"] == {
        "file": "ops.yml",
        "environment": None,
        "events": ["workflow_dispatch", "schedule", "issue_comment"],
    }
    assert set(ops["project_roles"]) == {"aiplatform.user", "run.viewer"}
    assert ops["act_as"] == []
    assert ("service", "forseti-api", "forseti-ops", "run.invoker") in grants
    assert ("job", "forseti-daily-refresh", "forseti-ops", "run.invoker") in grants
    assert "GCP_OPS_SA" in github_tf
    assert 'local.account_emails["forseti-ops"]' in github_tf
    assert "forseti-ops" not in exit_criteria._resource_mutators(manifest)
    assert "forseti-verifier" not in exit_criteria._resource_mutators(manifest)


def test_doc_coverage_cli_returns_usage_error_when_no_args(capsys):
    from scripts import doc_coverage

    assert doc_coverage.main([]) == 2
    assert "Usage:" in capsys.readouterr().err
