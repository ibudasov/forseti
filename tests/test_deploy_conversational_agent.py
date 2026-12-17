"""Offline unit tests for scripts/deploy_conversational_agent.py."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.cloud.aiplatform import initializer
from vertexai import agent_engines

from scripts import deploy_conversational_agent as deploy_script
from scripts.deploy_conversational_agent import (
    DEFAULT_DISPLAY_NAME,
    DEFAULT_EXTRA_PACKAGE,
    DEFAULT_LOCATION,
    DEFAULT_MODEL,
    DEFAULT_REQUIREMENTS_PATH,
    REPO_ROOT,
    VALID_AUTH_MODES,
    AuthMode,
    DeployConfig,
    DeployConfigError,
    DeploymentError,
    build_adk_app,
    deploy_conversational_agent,
    load_deploy_config,
    main,
    validate_deploy_config,
)


@pytest.fixture(autouse=True)
def _stub_vertex_global_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(initializer.global_config, "_project", "forseti-505116")
    monkeypatch.setattr(initializer.global_config, "_credentials", SimpleNamespace())


def _valid_env() -> dict[str, str]:
    return {
        "GCP_PROJECT_ID": "forseti-505116",
        "GCP_REGION": "europe-west4",
        "AGENT_ENGINE_STAGING_BUCKET": "forseti-505116-agent-engine-staging",
        "FORSETI_API_BASE_URL": "https://forseti-api-xyz.a.run.app/",
        "CONVERSATIONAL_AGENT_SA": "forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com",
    }


def _valid_config(
    *,
    project: str = "forseti-505116",
    location: str = "europe-west4",
    staging_bucket: str = "forseti-505116-agent-engine-staging",
    forseti_api_base_url: str = "https://forseti-api-xyz.a.run.app/",
    service_account: str = "forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com",
    display_name: str = DEFAULT_DISPLAY_NAME,
    auth_mode: AuthMode = "gcp_id_token",
    model: str = "gemini-2.5-flash-lite",
    requirements_path: Path = DEFAULT_REQUIREMENTS_PATH,
    extra_package: str = DEFAULT_EXTRA_PACKAGE,
    resource_name: str | None = None,
) -> DeployConfig:
    return DeployConfig(
        project=project,
        location=location,
        staging_bucket=staging_bucket,
        forseti_api_base_url=forseti_api_base_url,
        service_account=service_account,
        display_name=display_name,
        auth_mode=auth_mode,
        model=model,
        requirements_path=requirements_path,
        extra_package=extra_package,
        resource_name=resource_name,
    )


def test_script_does_not_import_cloudpickle_directly():
    source_path = REPO_ROOT / "scripts" / "deploy_conversational_agent.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "cloudpickle" not in imported


def test_load_deploy_config_normalizes_bucket_and_url_from_env():
    config = load_deploy_config(env=_valid_env())
    assert config.project == "forseti-505116"
    assert config.location == DEFAULT_LOCATION
    assert config.staging_bucket == "gs://forseti-505116-agent-engine-staging"
    assert config.forseti_api_base_url == "https://forseti-api-xyz.a.run.app"
    assert config.auth_mode == "gcp_id_token"
    assert config.model == "gemini-2.5-flash-lite"
    assert config.extra_package == "conversational_agent"
    assert config.requirements_path == REPO_ROOT / "conversational_agent" / "requirements.txt"


@pytest.mark.parametrize(
    ("raw_bucket", "expected"),
    [
        ("my-bucket", "gs://my-bucket"),
        ("gs://my-bucket/", "gs://my-bucket"),
        ("gs://my-bucket///", "gs://my-bucket"),
    ],
)
def test_staging_bucket_normalization(raw_bucket: str, expected: str):
    config = validate_deploy_config(_valid_config(staging_bucket=raw_bucket))
    assert config.staging_bucket == expected


@pytest.mark.parametrize(
    "invalid_config",
    [
        pytest.param(_valid_config(project=""), id="empty-project"),
        pytest.param(_valid_config(project="   "), id="whitespace-project"),
        pytest.param(_valid_config(location=""), id="empty-location"),
        pytest.param(_valid_config(staging_bucket=""), id="empty-bucket"),
        pytest.param(_valid_config(staging_bucket="gs://"), id="scheme-only-bucket"),
        pytest.param(
            _valid_config(staging_bucket="https://storage.googleapis.com/bucket"),
            id="https-bucket",
        ),
        pytest.param(_valid_config(staging_bucket="gs://bad bucket"), id="space-bucket"),
        pytest.param(_valid_config(staging_bucket="gs://bucket/subpath"), id="gs-subpath-bucket"),
        pytest.param(_valid_config(staging_bucket="bucket/subpath"), id="bare-subpath-bucket"),
        pytest.param(_valid_config(staging_bucket="gs:///bucket"), id="triple-slash-bucket"),
        pytest.param(_valid_config(staging_bucket="ab"), id="short-bucket"),
        pytest.param(_valid_config(staging_bucket="UPPERCASE-BUCKET"), id="uppercase-bucket"),
        pytest.param(_valid_config(forseti_api_base_url=""), id="empty-url"),
        pytest.param(
            _valid_config(forseti_api_base_url="ftp://forseti-api.example.com"),
            id="ftp-url",
        ),
        pytest.param(_valid_config(forseti_api_base_url="not-a-url"), id="invalid-url"),
        pytest.param(_valid_config(service_account=""), id="empty-sa"),
        pytest.param(_valid_config(service_account="missing-at-sign"), id="missing-at-sa"),
        pytest.param(_valid_config(service_account="bad@localhost"), id="localhost-sa"),
        pytest.param(
            _valid_config(service_account="bad sa@example.iam.gserviceaccount.com"),
            id="space-sa",
        ),
        pytest.param(_valid_config(service_account="user@gmail.com"), id="gmail-sa"),
        pytest.param(_valid_config(display_name=""), id="empty-display-name"),
        pytest.param(_valid_config(display_name="x" * 129), id="long-display-name"),
        pytest.param(
            _valid_config(requirements_path=Path("does/not/exist/requirements.txt")),
            id="missing-requirements",
        ),
        pytest.param(_valid_config(extra_package="missing_package_dir"), id="missing-package"),
    ],
)
def test_validate_deploy_config_rejects_invalid_inputs(invalid_config: DeployConfig):
    with pytest.raises(DeployConfigError):
        validate_deploy_config(invalid_config)


def test_validate_deploy_config_rejects_invalid_auth_mode():
    env = {**_valid_env(), "FORSETI_API_AUTH_MODE": "invalid_mode"}
    with pytest.raises(DeployConfigError, match="auth_mode"):
        load_deploy_config(env=env)

    config = _valid_config()
    object.__setattr__(config, "auth_mode", "invalid_mode")
    with pytest.raises(DeployConfigError, match="auth_mode"):
        validate_deploy_config(config)


def test_validate_deploy_config_requires_https_and_gcp_auth_outside_dry_run():
    with pytest.raises(DeployConfigError, match="https"):
        validate_deploy_config(
            _valid_config(forseti_api_base_url="http://forseti-api.example.com")
        )

    with pytest.raises(DeployConfigError, match="auth_mode"):
        validate_deploy_config(_valid_config(auth_mode="none"))

    dry_http = validate_deploy_config(
        DeployConfig(
            project="forseti-505116",
            location="europe-west4",
            staging_bucket="forseti-505116-agent-engine-staging",
            forseti_api_base_url="http://localhost:8000",
            service_account="forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com",
            auth_mode="none",
            dry_run=True,
        )
    )
    assert dry_http.dry_run is True
    assert dry_http.auth_mode == "none"
    assert dry_http.forseti_api_base_url == "http://localhost:8000"

    with pytest.raises(DeployConfigError, match="https"):
        deploy_script._validate_cloud_security("  http://forseti-api.example.com ", "GCP_ID_TOKEN", False)
    with pytest.raises(DeployConfigError, match="auth_mode"):
        deploy_script._validate_cloud_security(" https://forseti-api.example.com ", "  NoNe ", False)
    deploy_script._validate_cloud_security("  HTTPS://forseti-api.example.com ", " GCP_ID_TOKEN ", False)
    deploy_script._validate_cloud_security("http://localhost:8000", "NONE", True)


def test_cli_missing_required_args_exits_nonzero_without_sdk_calls(monkeypatch, capsys):
    sdk_called = False

    def _fail_sdk(*args, **kwargs):
        nonlocal sdk_called
        sdk_called = True
        raise AssertionError("SDK must not be called on invalid config")

    monkeypatch.setattr(deploy_script.vertexai, "init", _fail_sdk)
    exit_code = main(["--project", "forseti-505116"], env={})
    captured = capsys.readouterr()
    assert exit_code == 1
    assert sdk_called is False
    assert "Missing required deployment configuration" in captured.err


def test_build_adk_app_binds_target_url_and_gcp_auth_not_local_defaults(monkeypatch):
    import google.oauth2.id_token as google_id_token

    audiences: list[str] = []

    def _fake_fetch_id_token(_request, audience: str) -> str:
        audiences.append(audience)
        return "stub-id-token"

    monkeypatch.setattr(google_id_token, "fetch_id_token", _fake_fetch_id_token)

    config = validate_deploy_config(
        _valid_config(
            forseti_api_base_url="https://forseti-api-prod.a.run.app/",
            auth_mode="gcp_id_token",
            model="gemini-2.5-flash-lite",
        )
    )
    adk_app = build_adk_app(config)
    assert isinstance(adk_app, agent_engines.AdkApp)
    local_agent = adk_app._tmpl_attrs["agent"]
    toolset = local_agent.tools[0]
    assert toolset._allow_private_network_access is False
    assert len(toolset._tools) == 6
    assert all(
        tool.endpoint.base_url == "https://forseti-api-prod.a.run.app"
        for tool in toolset._tools
    )
    assert local_agent.model == "gemini-2.5-flash-lite"
    headers = toolset._header_provider(None)
    assert audiences == ["https://forseti-api-prod.a.run.app"]
    assert headers["Authorization"] == "Bearer stub-id-token"


def test_deploy_creates_new_agent_engine_when_none_exists(monkeypatch):
    calls: dict[str, object] = {}

    def _fake_init(*, project: str, location: str, staging_bucket: str) -> None:
        calls["init"] = (project, location, staging_bucket)

    def _fake_list(*, filter: str = ""):
        calls["list_filter"] = filter
        return []

    def _fake_create(agent_engine, **kwargs):
        calls["create_cwd"] = Path.cwd()
        calls["create_agent_engine"] = agent_engine
        calls["create_kwargs"] = kwargs
        return SimpleNamespace(
            resource_name="projects/forseti-505116/locations/europe-west4/reasoningEngines/1001"
        )

    def _unexpected_update(*args, **kwargs):
        raise AssertionError("update must not be called when no resource matches")

    monkeypatch.setattr(deploy_script.vertexai, "init", _fake_init)
    monkeypatch.setattr(deploy_script.agent_engines, "list", _fake_list)
    monkeypatch.setattr(deploy_script.agent_engines, "create", _fake_create)
    monkeypatch.setattr(deploy_script.agent_engines, "update", _unexpected_update)

    result = deploy_conversational_agent(load_deploy_config(env=_valid_env()))

    assert result["action"] == "created"
    assert (
        result["resource_name"]
        == "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001"
    )
    assert calls["init"] == (
        "forseti-505116",
        "europe-west4",
        "gs://forseti-505116-agent-engine-staging",
    )
    assert calls["list_filter"] == 'display_name="forseti-conversational-agent"'
    assert calls["create_cwd"] == REPO_ROOT
    assert isinstance(calls["create_agent_engine"], agent_engines.AdkApp)
    kwargs = calls["create_kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["requirements"] == str(REPO_ROOT / "conversational_agent" / "requirements.txt")
    assert kwargs["extra_packages"] == ["conversational_agent"]
    assert (
        kwargs["service_account"]
        == "forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com"
    )
    assert kwargs["env_vars"] == {
        "FORSETI_API_BASE_URL": "https://forseti-api-xyz.a.run.app",
        "FORSETI_API_AUTH_MODE": "gcp_id_token",
        "CONVERSATIONAL_AGENT_MODEL": "gemini-2.5-flash-lite",
        "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
        "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
    }


def test_deploy_updates_existing_single_match(monkeypatch):
    calls: dict[str, object] = {}
    existing = SimpleNamespace(
        display_name="forseti-conversational-agent",
        resource_name="projects/forseti-505116/locations/europe-west4/reasoningEngines/2002",
    )
    other = SimpleNamespace(
        display_name="forseti-conversational-agent-canary",
        resource_name="projects/forseti-505116/locations/europe-west4/reasoningEngines/9999",
    )

    monkeypatch.setattr(deploy_script.vertexai, "init", lambda **kwargs: None)
    monkeypatch.setattr(deploy_script.agent_engines, "list", lambda *, filter="": [other, existing])

    def _unexpected_create(*args, **kwargs):
        raise AssertionError("create must not be called when an exact match exists")

    def _fake_update(resource_name: str, *, agent_engine, **kwargs):
        calls["resource_name"] = resource_name
        calls["cwd"] = Path.cwd()
        calls["kwargs"] = kwargs
        return SimpleNamespace(resource_name=resource_name)

    monkeypatch.setattr(deploy_script.agent_engines, "create", _unexpected_create)
    monkeypatch.setattr(deploy_script.agent_engines, "update", _fake_update)

    result = deploy_conversational_agent(load_deploy_config(env=_valid_env()))
    assert result["action"] == "updated"
    assert result["resource_name"] == existing.resource_name
    assert calls["resource_name"] == existing.resource_name
    assert calls["cwd"] == REPO_ROOT


def test_deploy_raises_on_ambiguous_display_name_matches(monkeypatch):
    matches = [
        SimpleNamespace(
            display_name="forseti-conversational-agent",
            resource_name="projects/p/locations/europe-west4/reasoningEngines/1",
        ),
        SimpleNamespace(
            display_name="forseti-conversational-agent",
            resource_name="projects/p/locations/europe-west4/reasoningEngines/2",
        ),
    ]
    monkeypatch.setattr(deploy_script.vertexai, "init", lambda **kwargs: None)
    monkeypatch.setattr(deploy_script.agent_engines, "list", lambda *, filter="": matches)
    monkeypatch.setattr(
        deploy_script.agent_engines,
        "create",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("create called")),
    )
    monkeypatch.setattr(
        deploy_script.agent_engines,
        "update",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("update called")),
    )

    with pytest.raises(DeploymentError, match="--resource-name"):
        deploy_conversational_agent(load_deploy_config(env=_valid_env()))


def test_deploy_explicit_resource_name_skips_list_and_updates(monkeypatch):
    explicit_name = "projects/forseti-505116/locations/europe-west4/reasoningEngines/777"
    updated: dict[str, object] = {}

    monkeypatch.setattr(deploy_script.vertexai, "init", lambda **kwargs: None)
    monkeypatch.setattr(
        deploy_script.agent_engines,
        "list",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("list should be skipped")),
    )

    def _fake_update(resource_name: str, **kwargs):
        updated["resource_name"] = resource_name
        return SimpleNamespace(resource_name=resource_name)

    monkeypatch.setattr(deploy_script.agent_engines, "update", _fake_update)

    config = validate_deploy_config(_valid_config(resource_name=explicit_name))
    result = deploy_conversational_agent(config)
    assert result["action"] == "updated"
    assert updated["resource_name"] == explicit_name


def test_cli_dry_run_and_json_emit_safe_metadata_without_sdk_calls(monkeypatch, capsys):
    monkeypatch.setattr(
        deploy_script.vertexai,
        "init",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("init must not run in dry-run")),
    )
    monkeypatch.setattr(
        deploy_script.agent_engines,
        "create",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("create must not run in dry-run")),
    )

    exit_code = main(["--dry-run", "--json"], env=_valid_env())
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["action"] == "dry_run"
    assert payload["staging_bucket"] == "gs://forseti-505116-agent-engine-staging"
    assert payload["forseti_api_base_url"] == "https://forseti-api-xyz.a.run.app"
    assert payload["env_vars"]["GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY"] == "true"
    assert "ya29." not in captured.out
    assert "Bearer " not in captured.out


def test_script_does_not_import_conversational_agent_at_top_level_and_matches_defaults():
    source_path = REPO_ROOT / "scripts" / "deploy_conversational_agent.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    top_level_modules: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            top_level_modules.update(alias.name.split(".")[0] for alias in stmt.names)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top_level_modules.add(stmt.module.split(".")[0])
    assert "conversational_agent" not in top_level_modules

    from conversational_agent import config as agent_config

    assert DEFAULT_MODEL == agent_config.DEFAULT_MODEL
    assert VALID_AUTH_MODES == agent_config.VALID_AUTH_MODES


@pytest.mark.parametrize(
    ("env_base_url", "env_auth_mode"),
    [
        ("", "invalid"),
        ("not-a-url", "invalid"),
    ],
)
def test_cli_help_succeeds_with_empty_or_invalid_agent_env(env_base_url: str, env_auth_mode: str):
    env = {
        **os.environ,
        "FORSETI_API_BASE_URL": env_base_url,
        "FORSETI_API_AUTH_MODE": env_auth_mode,
        "CONVERSATIONAL_AGENT_MODEL": "",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.deploy_conversational_agent", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--forseti-api-base-url" in proc.stdout


@pytest.mark.parametrize(
    ("env_base_url", "env_auth_mode", "extra_args", "expected_auth_mode"),
    [
        ("", "", [], "gcp_id_token"),
        ("not-a-url", "none", [], "none"),
        ("not-a-url", "invalid", ["--auth-mode", "gcp_id_token"], "gcp_id_token"),
    ],
)
def test_cli_dry_run_succeeds_when_process_env_has_invalid_agent_vars(
    env_base_url: str,
    env_auth_mode: str,
    extra_args: list[str],
    expected_auth_mode: str,
):
    env = {
        **os.environ,
        "FORSETI_API_BASE_URL": env_base_url,
        "FORSETI_API_AUTH_MODE": env_auth_mode,
        "CONVERSATIONAL_AGENT_MODEL": "",
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.deploy_conversational_agent",
            "--project",
            "forseti-505116",
            "--staging-bucket",
            "forseti-505116-agent-engine-staging",
            "--forseti-api-base-url",
            "https://good.run.app",
            "--service-account",
            "forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com",
            *extra_args,
            "--dry-run",
            "--json",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["action"] == "dry_run"
    assert payload["forseti_api_base_url"] == "https://good.run.app"
    assert payload["auth_mode"] == expected_auth_mode
    assert payload["model"] == DEFAULT_MODEL


def test_temporary_agent_import_env_restores_environ_when_cold(monkeypatch):
    monkeypatch.delitem(sys.modules, "conversational_agent", raising=False)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "not-a-url")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "invalid")
    monkeypatch.delenv("CONVERSATIONAL_AGENT_MODEL", raising=False)

    config = validate_deploy_config(
        _valid_config(forseti_api_base_url="https://good.run.app")
    )
    with pytest.raises(RuntimeError, match="boom"):
        with deploy_script._temporary_agent_import_env(config):
            assert os.environ["FORSETI_API_BASE_URL"] == "https://good.run.app"
            assert os.environ["FORSETI_API_AUTH_MODE"] == "gcp_id_token"
            assert os.environ["CONVERSATIONAL_AGENT_MODEL"] == DEFAULT_MODEL
            raise RuntimeError("boom")

    assert os.environ["FORSETI_API_BASE_URL"] == "not-a-url"
    assert os.environ["FORSETI_API_AUTH_MODE"] == "invalid"
    assert "CONVERSATIONAL_AGENT_MODEL" not in os.environ


def test_cli_json_redirects_sdk_stdout_to_stderr(monkeypatch, capsys):
    monkeypatch.setattr(deploy_script.vertexai, "init", lambda **kwargs: None)
    monkeypatch.setattr(deploy_script.agent_engines, "list", lambda **kwargs: [])

    def _noisy_create(*args, **kwargs):
        print("Using bucket gs://forseti-505116-agent-engine-staging")
        print("Creating AgentEngine...")
        return SimpleNamespace(
            resource_name="projects/forseti-505116/locations/europe-west4/reasoningEngines/999"
        )

    monkeypatch.setattr(deploy_script.agent_engines, "create", _noisy_create)

    exit_code = main(["--json"], env=_valid_env())
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["action"] == "created"
    assert payload["resource_name"].endswith("/reasoningEngines/999")
    assert "Creating AgentEngine..." in captured.err


def test_cli_output_file_writes_clean_json_with_fd1_noise(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy_script.vertexai, "init", lambda **kwargs: None)
    monkeypatch.setattr(deploy_script.agent_engines, "list", lambda **kwargs: [])

    def _fd1_noisy_create(*args, **kwargs):
        os.write(1, b"2026-12-03 Creating AgentEngine...\n")
        return SimpleNamespace(
            resource_name="projects/forseti-505116/locations/europe-west4/reasoningEngines/1000"
        )

    monkeypatch.setattr(deploy_script.agent_engines, "create", _fd1_noisy_create)
    out_file = tmp_path / "nested" / "deploy.json"

    exit_code = main(["--json", "--output-file", str(out_file)], env=_valid_env())
    assert exit_code == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["action"] == "created"
    assert payload["resource_name"].endswith("/reasoningEngines/1000")
