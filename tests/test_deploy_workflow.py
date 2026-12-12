"""Execute deployment shell steps offline against a deterministic gcloud stub."""
import os
from pathlib import Path
import subprocess

from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/deploy.yml"
ROOT = WORKFLOW.parents[2]


@pytest.fixture
def steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy"]["steps"]


@pytest.fixture
def gate_steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["deployment-gate"]["steps"]


@pytest.fixture
def agent_deploy_steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy-conversational-agent"]["steps"]


@pytest.fixture
def register_gemini_enterprise_steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["register-gemini-enterprise"]["steps"]


@pytest.fixture
def cloud_environment(tmp_path):
    executable = tmp_path / "gcloud"
    executable.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [ "$2" = deploy ]; then printf "%s\\n" "$DEPLOYED_REVISION"; fi\n'
        'if [ "$3" = describe ]; then printf "%s\\n" "$TRAFFIC"; fi\n'
    )
    executable.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(tmp_path / "commands"),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "IMAGE": "offline-image",
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "offline-region",
        "DEPLOYED_REVISION": "api-new",
        "REVISION": "api-new",
        "PREVIOUS_REVISION": "api-old",
        "TRAFFIC": "api-new\t100",
    }


@pytest.fixture
def gate_environment(tmp_path):
    executable_directory = tmp_path / "bin"
    executable_directory.mkdir()
    git = executable_directory / "git"
    git.write_text(
        '#!/bin/bash\n'
        'printf "git %s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [ "$1" = "merge-base" ]; then\n'
        '  [ "$3" = "$PREVIOUS_BUILD_SHA" ]\n'
        '  exit $?\n'
        'fi\n'
        'if [ "$1" = "diff" ]; then printf "%s" "$CHANGED_FILES"; fi\n'
    )
    git.chmod(0o755)
    gh = executable_directory / "gh"
    gh.write_text(
        '#!/bin/bash\n'
        'printf "gh %s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [[ "$*" == *"actions/workflows/test.yml/runs?branch="* ]]; then\n'
        '  printf "%s\\n" "$PREVIOUS_BUILD_SHAS"\n'
        'elif [[ "$*" == *"actions/workflows/infra.yml/runs?branch="* ]]; then\n'
        '  printf "%s\\n" "${PENDING_INFRA_COUNT:-0}"\n'
        'elif [[ "$*" == *"actions/workflows/test.yml/runs?head_sha="* ]]; then\n'
        '  printf "%s\\n" "$BUILD_CONCLUSION"\n'
        'else\n'
        '  printf "%s\\n" "$GH_RESPONSE"\n'
        'fi\n'
    )
    gh.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{executable_directory}:{os.environ['PATH']}",
        "COMMAND_LOG": str(tmp_path / "commands"),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GITHUB_SHA": "dispatch-sha",
        "EVENT_NAME": "workflow_run",
        "REF": "refs/heads/main",
        "RUN_CONCLUSION": "success",
        "RUN_EVENT": "push",
        "RUN_BRANCH": "main",
        "RUN_REPOSITORY": "ibudasov/forseti",
        "RUN_WORKFLOW": "Build-n-test",
        "RUN_ID": "123",
        "RUN_ATTEMPT": "1",
        "SOURCE_SHA": "source-sha",
        "REPOSITORY": "ibudasov/forseti",
        "PREVIOUS_BUILD_SHA": "previous-sha",
        "PREVIOUS_BUILD_SHAS": "previous-sha",
        "BUILD_CONCLUSION": "success",
        "CHANGED_FILES": "",
        "GH_RESPONSE": "success",
    }


def run_step(steps, name, environment):
    step = next(step for step in steps if step.get("name") == name)
    return subprocess.run(["bash", "-c", step["run"]], env=environment, capture_output=True, text=True)


def deployment_gate_outputs(environment):
    return Path(environment["GITHUB_OUTPUT"]).read_text().splitlines()


def test_deploy_run_name_distinguishes_triggers():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    run_name = workflow["run-name"]

    assert "github.event_name == 'workflow_dispatch'" in run_name
    assert "github.event.workflow_run.name" in run_name
    assert "github.event.workflow_run.display_title" in run_name
    assert "github.event.workflow_run.event" in run_name


def test_app_only_build_deploys_after_successful_build(gate_steps, gate_environment):
    result = run_step(gate_steps, "Gate deployment on workload apply", gate_environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(gate_environment) == [
        "should_deploy=true",
        "source_sha=source-sha",
    ]
    commands = Path(gate_environment["COMMAND_LOG"]).read_text()
    assert "workflows/test.yml/runs?branch=main" in commands
    assert "attempts/" not in commands


def test_build_defers_deployment_when_workload_infrastructure_changes(gate_steps, gate_environment):
    environment = {**gate_environment, "CHANGED_FILES": "infra/terraform/main/trust_check.tf"}

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]
    assert "Deferring deployment" in result.stdout
    commands = Path(environment["COMMAND_LOG"]).read_text()
    assert "workflows/test.yml/runs?branch=main" in commands
    assert "attempts/" not in commands


def test_build_defers_deployment_when_earlier_infrastructure_run_is_pending(gate_steps, gate_environment):
    environment = {**gate_environment, "PENDING_INFRA_COUNT": "1"}

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]
    assert "earlier workload infrastructure run on main is still pending or waiting" in result.stdout
    commands = Path(environment["COMMAND_LOG"]).read_text()
    assert "workflows/infra.yml/runs?branch=main" in commands


def test_infrastructure_deployment_requires_matching_successful_apply(gate_steps, gate_environment):
    environment = {
        **gate_environment,
        "RUN_WORKFLOW": "Infrastructure",
        "CHANGED_FILES": "infra/terraform/main/trust_check.tf",
    }

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=true",
        "source_sha=source-sha",
    ]
    assert "workflows/test.yml/runs?head_sha=source-sha" in Path(environment["COMMAND_LOG"]).read_text()
    assert "runs/123/attempts/1/jobs" in Path(environment["COMMAND_LOG"]).read_text()


@pytest.mark.parametrize("apply_conclusion", ["failure", "skipped", ""])
def test_failed_or_skipped_apply_never_deploys(gate_steps, gate_environment, apply_conclusion):
    environment = {
        **gate_environment,
        "RUN_WORKFLOW": "Infrastructure",
        "CHANGED_FILES": "infra/terraform/main/trust_check.tf",
        "GH_RESPONSE": apply_conclusion,
    }

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]


def test_infrastructure_apply_is_not_used_when_it_was_skipped(gate_steps, gate_environment):
    environment = {
        **gate_environment,
        "RUN_WORKFLOW": "Infrastructure",
        "GH_RESPONSE": "skipped",
    }

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]
    assert "workflows/test.yml/runs?head_sha=" not in Path(environment["COMMAND_LOG"]).read_text()


def test_infrastructure_deployment_waits_for_matching_build_success(gate_steps, gate_environment):
    environment = {
        **gate_environment,
        "RUN_WORKFLOW": "Infrastructure",
        "BUILD_CONCLUSION": "in_progress",
    }

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]
    assert "Build-n-test has not succeeded" in result.stdout


def test_build_fails_closed_without_a_previous_main_build(gate_steps, gate_environment):
    environment = {**gate_environment, "PREVIOUS_BUILD_SHAS": ""}

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=false",
        "source_sha=source-sha",
    ]
    assert "No earlier main build run" in result.stdout


def test_manual_deploy_remains_limited_to_main(gate_steps, gate_environment):
    environment = {
        **gate_environment,
        "EVENT_NAME": "workflow_dispatch",
        "GITHUB_SHA": "manual-source-sha",
    }

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode == 0
    assert deployment_gate_outputs(environment) == [
        "should_deploy=true",
        "source_sha=manual-source-sha",
    ]

    environment = {**environment, "REF": "refs/heads/feature"}
    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode != 0
    assert "Manual deployments must run from main" in result.stdout


def test_workflow_run_from_another_repository_is_rejected(gate_steps, gate_environment):
    environment = {**gate_environment, "RUN_REPOSITORY": "fork/forseti"}

    result = run_step(gate_steps, "Gate deployment on workload apply", environment)

    assert result.returncode != 0
    assert "Only successful pushes from this repository's main branch can deploy" in result.stdout


def test_missing_trust_check_job_fails_deployment_preflight(steps, cloud_environment, tmp_path):
    executable = tmp_path / "gcloud"
    executable.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [[ "$*" == *forseti-trust-check* ]]; then exit 1; fi\n'
    )
    executable.chmod(0o755)
    environment = {
        **cloud_environment,
        "PATH": f"{tmp_path}:{cloud_environment['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "SOURCE_SHA": "source-sha",
        "ARTIFACT_REPO": "offline-artifact-repo",
    }

    result = run_step(steps, "Verify workload resources and capture rollback revision", environment)

    assert result.returncode != 0
    assert "forseti-trust-check does not exist" in result.stdout
    commands = Path(environment["COMMAND_LOG"]).read_text()
    assert "run jobs describe forseti-housekeeping" in commands
    assert "run jobs describe forseti-trust-check" in commands
    assert "services describe forseti-api" not in commands


def test_missing_release_eval_job_fails_deployment_preflight(steps, cloud_environment, tmp_path):
    executable = tmp_path / "gcloud"
    executable.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [[ "$*" == *forseti-release-eval* ]]; then exit 1; fi\n'
    )
    executable.chmod(0o755)
    environment = {
        **cloud_environment,
        "PATH": f"{tmp_path}:{cloud_environment['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "SOURCE_SHA": "source-sha",
        "ARTIFACT_REPO": "offline-artifact-repo",
    }

    result = run_step(steps, "Verify workload resources and capture rollback revision", environment)

    assert result.returncode != 0
    assert "forseti-release-eval does not exist" in result.stdout
    commands = Path(environment["COMMAND_LOG"]).read_text()
    assert "run jobs describe forseti-housekeeping" in commands
    assert "run jobs describe forseti-trust-check" in commands
    assert "run jobs describe forseti-release-eval" in commands
    assert "services describe forseti-api" not in commands


def test_deploy_updates_release_eval_job_image(steps, cloud_environment):
    result = run_step(steps, "Point the release-eval job at the new image", cloud_environment)

    assert result.returncode == 0
    commands = Path(cloud_environment["COMMAND_LOG"]).read_text()
    assert (
        "run jobs update forseti-release-eval --image offline-image "
        "--region offline-region --project offline-project --quiet"
    ) in commands
    names = [step.get("name") for step in steps]
    assert names.index("Point the release-eval job at the new image") < names.index("Deploy API image")


def test_deploy_housekeeping_revision_remains_available_to_alembic():
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))

    revision = ScriptDirectory.from_config(config).get_revision("0015_agent_run_trace_id")

    assert revision is not None
    assert revision.down_revision == "0014_agent_run_cost"


def test_deploy_routes_to_captured_revision_before_smoke(steps, cloud_environment):
    environment = cloud_environment
    assert run_step(steps, "Deploy API image", environment).returncode == 0
    assert Path(environment["GITHUB_OUTPUT"]).read_text() == "revision=api-new\n"
    assert run_step(steps, "Route traffic to deployed revision", environment).returncode == 0
    commands = Path(environment["COMMAND_LOG"]).read_text()
    assert "--no-traffic" in commands
    assert "--to-revisions api-new=100" in commands
    names = [step.get("name") for step in steps]
    assert names.index("Route traffic to deployed revision") < names.index("Smoke test private service")


@pytest.mark.parametrize("traffic", ["api-old\t100", "api-new\t50", "api-new;api-old\t50;50", ""])
def test_wrong_or_split_traffic_fails_validation(steps, cloud_environment, traffic):
    result = run_step(steps, "Route traffic to deployed revision", {**cloud_environment, "TRAFFIC": traffic})
    assert result.returncode != 0
    assert "did not assign 100% traffic" in result.stdout


def test_empty_deployed_revision_fails_before_routing(steps, cloud_environment):
    result = run_step(steps, "Deploy API image", {**cloud_environment, "DEPLOYED_REVISION": ""})
    assert result.returncode != 0
    assert "no deployed revision" in result.stdout
    assert not Path(cloud_environment["GITHUB_OUTPUT"]).exists()


def test_rollback_covers_all_post_deploy_failures_and_restores_old_revision(steps, cloud_environment):
    step = next(step for step in steps if step.get("name") == "Roll traffic back after failed deployment validation")
    assert step["if"] == "failure() && steps.deploy.outcome == 'success'"
    result = run_step(steps, step["name"], cloud_environment)
    assert result.returncode == 0
    assert "--to-revisions api-old=100" in Path(cloud_environment["COMMAND_LOG"]).read_text()


@pytest.mark.parametrize("database_status", ["ok", "unreachable"])
def test_smoke_uses_non_reserved_paths_and_checks_database(steps, cloud_environment, database_status):
    directory = Path(cloud_environment["COMMAND_LOG"]).parent
    curl = directory / "curl"
    curl.write_text(
        '#!/bin/bash\n'
        'authorization=""\n'
        'url=""\n'
        'while (($#)); do\n'
        '  if [ "$1" = "--header" ]; then authorization="$2"; shift 2; continue; fi\n'
        '  url="$1"\n'
        '  shift\n'
        'done\n'
        'if [ "$authorization" != "Authorization: Bearer offline-token" ]; then\n'
        '  echo "unexpected authorization header: $authorization" >&2\n'
        '  exit 22\n'
        'fi\n'
        'printf "%s %s\\n" "$authorization" "$url" >> "$COMMAND_LOG"\n'
        'case "$url" in\n'
        '  */live|*/ticker/NVDA) printf 200 ;;\n'
        '  */health) printf \'{"app":"ok","db":"%s"}\' "$DATABASE_STATUS" ;;\n'
        '  *) exit 22 ;;\n'
        'esac\n'
    )
    curl.chmod(0o755)
    jq = directory / "jq"
    jq.write_text(
        '#!/usr/bin/env python3\n'
        'import json, sys\n'
        'assert sys.argv[1:] == ["-e", \'.app == "ok" and .db == "ok"\']\n'
        'body = json.load(sys.stdin)\n'
        'sys.exit(0 if body == {"app": "ok", "db": "ok"} else 1)\n'
    )
    jq.chmod(0o755)
    result = run_step(steps, "Smoke test private service", {
        **cloud_environment, "SERVICE_URL": "https://offline.invalid", "ID_TOKEN": "offline-token",
        "DATABASE_STATUS": database_status,
    })
    assert result.returncode == (0 if database_status == "ok" else 1)
    requests = Path(cloud_environment["COMMAND_LOG"]).read_text().splitlines()
    authorization_header = "Authorization: Bearer offline-token"
    expected_requests = [
        f"{authorization_header} https://offline.invalid/live",
        f"{authorization_header} https://offline.invalid/health",
    ]
    if database_status == "ok":
        expected_requests.append(f"{authorization_header} https://offline.invalid/ticker/NVDA")
    else:
        assert "did not report app and database healthy" in result.stdout
    assert requests == expected_requests


def test_deploy_job_exposes_service_url_and_gates_conversational_agent():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    deploy_job = workflow["jobs"]["deploy"]
    assert deploy_job["outputs"]["service_url"] == "${{ steps.source.outputs.service_url }}"

    agent_job = workflow["jobs"]["deploy-conversational-agent"]
    assert agent_job["needs"] == ["deployment-gate", "deploy"]
    assert agent_job["if"] == "needs.deployment-gate.outputs.should_deploy == 'true'"
    assert agent_job["environment"] == "gcp-dev"
    assert agent_job["permissions"] == {"contents": "read", "id-token": "write"}

    checkout = next(step for step in agent_job["steps"] if str(step.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["ref"] == "${{ needs.deployment-gate.outputs.source_sha }}"
    assert checkout["with"]["persist-credentials"] is False

    auth = next(
        step for step in agent_job["steps"] if str(step.get("uses", "")).startswith("google-github-actions/auth@")
    )
    assert auth["with"]["workload_identity_provider"] == "${{ vars.GCP_WIF_PROVIDER }}"
    assert auth["with"]["service_account"] == "${{ vars.GCP_DEPLOYER_SA }}"

    install_step = next(
        step for step in agent_job["steps"] if step.get("name") == "Install conversational agent deployment dependencies"
    )
    assert "conversational_agent/requirements.txt" in install_step["run"]
    assert "google-cloud-aiplatform[agent_engines]==2.11.0" in install_step["run"]


@pytest.mark.parametrize("bucket_exists", [True, False])
def test_verify_staging_bucket_step_checks_bucket_and_outputs_sa(agent_deploy_steps, tmp_path, bucket_exists):
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n'
        'if [ "${BUCKET_EXISTS}" != "true" ]; then exit 1; fi\n'
    )
    gcloud.chmod(0o755)
    outputs_file = tmp_path / "outputs"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(tmp_path / "commands"),
        "GITHUB_OUTPUT": str(outputs_file),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "FORSETI_API_BASE_URL": "https://forseti-api.offline.invalid",
        "BUCKET_EXISTS": "true" if bucket_exists else "false",
    }

    result = run_step(agent_deploy_steps, "Verify staging bucket and deployment inputs", env)
    assert result.returncode == (0 if bucket_exists else 1)
    commands = Path(env["COMMAND_LOG"]).read_text()
    assert "storage buckets describe gs://offline-project-agent-engine-staging --project offline-project" in commands
    if bucket_exists:
        assert outputs_file.read_text().splitlines() == [
            "staging_bucket=gs://offline-project-agent-engine-staging",
            "service_account=forseti-conversational-agent@offline-project.iam.gserviceaccount.com",
        ]
    else:
        assert "staging bucket gs://offline-project-agent-engine-staging does not exist" in result.stdout
        assert not outputs_file.exists()


def test_verify_staging_bucket_step_rejects_missing_service_url(agent_deploy_steps, tmp_path):
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "FORSETI_API_BASE_URL": "",
    }
    result = run_step(agent_deploy_steps, "Verify staging bucket and deployment inputs", env)
    assert result.returncode != 0
    assert "Missing GCP_PROJECT_ID, GCP_REGION, or forseti-api service URL" in result.stdout


def test_deploy_conversational_agent_step_passes_expected_flags_and_records_summary(agent_deploy_steps, tmp_path):
    stub_python = tmp_path / "python"
    stub_python.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" > "$COMMAND_LOG"\n'
        'out_file=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--output-file" ]; then out_file="$2"; shift 2; continue; fi\n'
        '  shift\n'
        'done\n'
        'json=\'{"action":"updated","display_name":"forseti-conversational-agent",'
        '"resource_name":"projects/offline-project/locations/europe-west4/reasoningEngines/42"}\'\n'
        'if [ -n "$out_file" ]; then printf "%s\\n" "$json" > "$out_file"; else printf "%s\\n" "$json"; fi\n'
    )
    stub_python.chmod(0o755)
    stub_jq = tmp_path / "jq"
    stub_jq.write_text(
        '#!/usr/bin/env python3\n'
        'import json, sys\n'
        'query = sys.argv[2]\n'
        'data = json.load(open(sys.argv[3]))\n'
        'key = query.split()[0].lstrip(".")\n'
        'print(data.get(key) or "")\n'
    )
    stub_jq.chmod(0o755)
    summary_file = tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(tmp_path / "argv"),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary_file),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "STAGING_BUCKET": "gs://offline-project-agent-engine-staging",
        "FORSETI_API_BASE_URL": "https://forseti-api.offline.invalid",
        "CONVERSATIONAL_AGENT_SA": "forseti-conversational-agent@offline-project.iam.gserviceaccount.com",
    }

    deploy_res = run_step(agent_deploy_steps, "Deploy conversational agent to Agent Engine", env)
    assert deploy_res.returncode == 0
    assert deploy_res.stdout == ""

    argv = Path(env["COMMAND_LOG"]).read_text()
    assert "-m scripts.deploy_conversational_agent" in argv
    assert "--project offline-project" in argv
    assert "--location europe-west4" in argv
    assert "--staging-bucket gs://offline-project-agent-engine-staging" in argv
    assert "--forseti-api-base-url https://forseti-api.offline.invalid" in argv
    assert "--service-account forseti-conversational-agent@offline-project.iam.gserviceaccount.com" in argv
    assert "--auth-mode gcp_id_token" in argv
    assert "--model gemini-2.5-flash-lite" in argv
    assert "--json" in argv
    assert f"--output-file {tmp_path}/agent-engine-deploy.json" in argv
    assert (tmp_path / "agent-engine-deploy.json").is_file()

    record_res = run_step(agent_deploy_steps, "Record deployed conversational agent", env)
    assert record_res.returncode == 0
    assert (
        "Conversational agent (updated): `projects/offline-project/locations/europe-west4/reasoningEngines/42`"
        in summary_file.read_text()
    )


def test_deploy_conversational_agent_outputs_resource_name_and_gates_registration():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    agent_job = workflow["jobs"]["deploy-conversational-agent"]
    assert agent_job["outputs"]["resource_name"] == "${{ steps.deploy_agent.outputs.resource_name }}"

    reg_job = workflow["jobs"]["register-gemini-enterprise"]
    assert reg_job["needs"] == ["deployment-gate", "deploy-conversational-agent"]
    assert (
        reg_job["if"]
        == "needs.deployment-gate.outputs.should_deploy == 'true' && vars.GEMINI_ENTERPRISE_ENGINE_ID != ''"
    )
    assert reg_job["environment"] == "gcp-dev"
    assert reg_job["permissions"] == {"contents": "read", "id-token": "write"}

    auth = next(
        step for step in reg_job["steps"] if str(step.get("uses", "")).startswith("google-github-actions/auth@")
    )
    assert auth["with"]["workload_identity_provider"] == "${{ vars.GCP_WIF_PROVIDER }}"
    assert auth["with"]["service_account"] == "${{ vars.GCP_DEPLOYER_SA }}"

    reg_step = next(
        step for step in reg_job["steps"] if step.get("name") == "Register agent in Gemini Enterprise"
    )
    assert reg_step["env"]["ALLOWED_PRINCIPALS_SECRET"] == "${{ secrets.GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS }}"
    assert reg_step["env"]["OWNER_EMAIL_SECRET"] == "${{ secrets.OWNER_EMAIL }}"
    assert "secrets.OWNER_EMAIL" not in reg_step["run"]
    assert "secrets.GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS" not in reg_step["run"]


def test_deploy_conversational_agent_writes_github_output_resource_name(agent_deploy_steps, tmp_path):
    stub_python = tmp_path / "python"
    stub_python.write_text(
        '#!/bin/bash\n'
        'out_file=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--output-file" ]; then out_file="$2"; shift 2; continue; fi\n'
        '  shift\n'
        'done\n'
        'printf \'{"action":"created",'
        '"resource_name":"projects/p/locations/europe-west4/reasoningEngines/99"}\\n\' > "$out_file"\n'
    )
    stub_python.chmod(0o755)
    stub_jq = tmp_path / "jq"
    stub_jq.write_text(
        '#!/bin/bash\n'
        'python3 -c "import json,sys; d=json.load(open(sys.argv[3])); print(d.get(\'resource_name\') or \'\')" "$@"\n'
    )
    stub_jq.chmod(0o755)
    outputs_file = tmp_path / "outputs"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(outputs_file),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "STAGING_BUCKET": "gs://offline-project-agent-engine-staging",
        "FORSETI_API_BASE_URL": "https://forseti-api.offline.invalid",
        "CONVERSATIONAL_AGENT_SA": "forseti-conversational-agent@offline-project.iam.gserviceaccount.com",
    }

    res = run_step(agent_deploy_steps, "Deploy conversational agent to Agent Engine", env)
    assert res.returncode == 0
    assert outputs_file.read_text().splitlines() == [
        "resource_name=projects/p/locations/europe-west4/reasoningEngines/99"
    ]


@pytest.mark.parametrize(
    ("allowed_secret", "owner_secret", "expected_principals"),
    [
        (
            "user:owner@example.com,group:team@example.com",
            "fallback@example.com",
            "user:owner@example.com,group:team@example.com",
        ),
        ("", "owner@example.com", "user:owner@example.com"),
    ],
)
def test_register_gemini_enterprise_step_resolves_principals_and_records_redacted_summary(
    register_gemini_enterprise_steps,
    tmp_path,
    allowed_secret: str,
    owner_secret: str,
    expected_principals: str,
):
    stub_python = tmp_path / "python"
    stub_python.write_text(
        '#!/bin/bash\n'
        'printf "%s\\n" "$*" > "$COMMAND_LOG"\n'
        'printf "%s\\n" "$GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS" > "$PRINCIPALS_LOG"\n'
        'out_file=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--output-file" ]; then out_file="$2"; shift 2; continue; fi\n'
        '  shift\n'
        'done\n'
        'printf \'{"action":"created","display_name":"Forseti Equity Research",'
        '"engine_id":"forseti-enterprise","location":"eu"}\\n\' > "$out_file"\n'
    )
    stub_python.chmod(0o755)
    stub_jq = tmp_path / "jq"
    stub_jq.write_text(
        '#!/usr/bin/env python3\n'
        'import json, sys\n'
        'key = sys.argv[2].split()[0].lstrip(".")\n'
        'data = json.load(open(sys.argv[3]))\n'
        'print(data.get(key) or "")\n'
    )
    stub_jq.chmod(0o755)
    summary_file = tmp_path / "summary.md"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "COMMAND_LOG": str(tmp_path / "argv"),
        "PRINCIPALS_LOG": str(tmp_path / "principals"),
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary_file),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "GEMINI_ENTERPRISE_LOCATION": "eu",
        "GEMINI_ENTERPRISE_ENGINE_ID": "forseti-enterprise",
        "AGENT_ENGINE_RESOURCE_NAME": "projects/offline-project/locations/europe-west4/reasoningEngines/42",
        "ALLOWED_PRINCIPALS_SECRET": allowed_secret,
        "OWNER_EMAIL_SECRET": owner_secret,
    }

    reg_res = run_step(register_gemini_enterprise_steps, "Register agent in Gemini Enterprise", env)
    assert reg_res.returncode == 0
    assert Path(env["PRINCIPALS_LOG"]).read_text().strip() == expected_principals
    argv = Path(env["COMMAND_LOG"]).read_text()
    assert "-m scripts.register_gemini_enterprise" in argv
    assert "--project offline-project" in argv
    assert "--location eu" in argv
    assert "--engine-id forseti-enterprise" in argv
    assert "--agent-location europe-west4" in argv
    assert "--agent-resource-name projects/offline-project/locations/europe-west4/reasoningEngines/42" in argv

    record_res = run_step(register_gemini_enterprise_steps, "Record Gemini Enterprise registration", env)
    assert record_res.returncode == 0
    summary = summary_file.read_text()
    assert "Gemini Enterprise (created): `Forseti Equity Research` on engine `forseti-enterprise` (`eu`)" in summary
    assert "example.com" not in summary


def test_register_gemini_enterprise_step_rejects_empty_principals(register_gemini_enterprise_steps, tmp_path):
    env = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GCP_PROJECT_ID": "offline-project",
        "GCP_REGION": "europe-west4",
        "GEMINI_ENTERPRISE_LOCATION": "eu",
        "GEMINI_ENTERPRISE_ENGINE_ID": "forseti-enterprise",
        "AGENT_ENGINE_RESOURCE_NAME": "projects/offline-project/locations/europe-west4/reasoningEngines/42",
        "ALLOWED_PRINCIPALS_SECRET": "",
        "OWNER_EMAIL_SECRET": "",
    }
    res = run_step(register_gemini_enterprise_steps, "Register agent in Gemini Enterprise", env)
    assert res.returncode != 0
    assert "Missing GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS or OWNER_EMAIL secret" in res.stdout
