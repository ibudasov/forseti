"""Offline unit tests for scripts/register_gemini_enterprise.py."""
from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
from typing import Any
from urllib.error import HTTPError, URLError

import pytest

from scripts import register_gemini_enterprise as reg_script
from scripts.register_gemini_enterprise import (
    DEFAULT_AGENT_ID,
    DEFAULT_AGENT_LOCATION,
    DEFAULT_DESCRIPTION,
    DEFAULT_DISPLAY_NAME,
    DEFAULT_LOCATION,
    DEFAULT_TOOL_DESCRIPTION,
    REPO_ROOT,
    RegistrationConfig,
    RegistrationConfigError,
    RegistrationError,
    discovery_engine_base_url,
    load_registration_config,
    main,
    parse_allowed_principals,
    redact_sensitive,
    register_gemini_enterprise,
    validate_registration_config,
)


def _valid_env() -> dict[str, str]:
    return {
        "GCP_PROJECT_ID": "forseti-505116",
        "GCP_REGION": "europe-west4",
        "GEMINI_ENTERPRISE_LOCATION": "eu",
        "GEMINI_ENTERPRISE_ENGINE_ID": "forseti-enterprise",
        "GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS": "user:owner@example.com,group:research@example.com",
    }


def _valid_config(
    *,
    project: str = "forseti-505116",
    engine_id: str = "forseti-enterprise",
    location: str = DEFAULT_LOCATION,
    agent_id: str = DEFAULT_AGENT_ID,
    display_name: str = DEFAULT_DISPLAY_NAME,
    description: str = DEFAULT_DESCRIPTION,
    tool_description: str = DEFAULT_TOOL_DESCRIPTION,
    agent_resource_name: str | None = "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001",
    agent_location: str = DEFAULT_AGENT_LOCATION,
    allowed_principals: tuple[str, ...] = ("user:owner@example.com",),
    dry_run: bool = False,
) -> RegistrationConfig:
    return RegistrationConfig(
        project=project,
        engine_id=engine_id,
        location=location,
        agent_id=agent_id,
        display_name=display_name,
        description=description,
        tool_description=tool_description,
        agent_resource_name=agent_resource_name,
        agent_location=agent_location,
        allowed_principals=allowed_principals,
        dry_run=dry_run,
    )


def test_script_uses_stdlib_only():
    source_path = REPO_ROOT / "scripts" / "register_gemini_enterprise.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names)


def test_load_registration_config_from_env_defaults_and_normalization():
    config = load_registration_config(env=_valid_env())
    assert config.project == "forseti-505116"
    assert config.location == "eu"
    assert config.engine_id == "forseti-enterprise"
    assert config.agent_id == DEFAULT_AGENT_ID
    assert config.display_name == DEFAULT_DISPLAY_NAME
    assert config.description == DEFAULT_DESCRIPTION
    assert config.tool_description == DEFAULT_TOOL_DESCRIPTION
    assert config.agent_location == DEFAULT_AGENT_LOCATION
    assert config.agent_resource_name is None
    assert config.allowed_principals == (
        "user:owner@example.com",
        "group:research@example.com",
    )


@pytest.mark.parametrize(
    ("location", "expected_base"),
    [
        ("eu", "https://eu-discoveryengine.googleapis.com/v1alpha"),
        ("us", "https://us-discoveryengine.googleapis.com/v1alpha"),
        ("global", "https://discoveryengine.googleapis.com/v1alpha"),
    ],
)
def test_discovery_engine_base_url(location: str, expected_base: str):
    assert discovery_engine_base_url(location) == expected_base


@pytest.mark.parametrize(
    "invalid_config",
    [
        pytest.param(_valid_config(project=""), id="empty-project"),
        pytest.param(_valid_config(project="   "), id="whitespace-project"),
        pytest.param(_valid_config(location="europe-west4"), id="invalid-location"),
        pytest.param(_valid_config(engine_id=""), id="empty-engine-id"),
        pytest.param(_valid_config(engine_id="abc"), id="short-engine-id"),
        pytest.param(_valid_config(engine_id="BadEngine"), id="uppercase-engine-id"),
        pytest.param(_valid_config(engine_id="1engine"), id="leading-digit-engine-id"),
        pytest.param(_valid_config(engine_id="forseti-"), id="trailing-hyphen-engine-id"),
        pytest.param(_valid_config(agent_id="bad_agent"), id="underscore-agent-id"),
        pytest.param(_valid_config(display_name=""), id="empty-display-name"),
        pytest.param(_valid_config(display_name="x" * 129), id="long-display-name"),
        pytest.param(_valid_config(description=""), id="empty-description"),
        pytest.param(_valid_config(tool_description=""), id="empty-tool-description"),
        pytest.param(_valid_config(agent_location="bad region"), id="invalid-agent-location"),
        pytest.param(
            _valid_config(agent_resource_name="projects/p/locations/europe-west4/agents/1"),
            id="invalid-reasoning-engine-name",
        ),
        pytest.param(
            _valid_config(allowed_principals=("allUsers",)),
            id="all-users-principal",
        ),
        pytest.param(
            _valid_config(allowed_principals=("allAuthenticatedUsers",)),
            id="all-authenticated-users-principal",
        ),
        pytest.param(
            _valid_config(allowed_principals=("domain:example.com",)),
            id="domain-principal",
        ),
        pytest.param(
            _valid_config(allowed_principals=("owner@example.com",)),
            id="missing-principal-prefix",
        ),
        pytest.param(
            _valid_config(allowed_principals=("user:invalid",)),
            id="malformed-principal-email",
        ),
    ],
)
def test_validate_registration_config_rejects_invalid_inputs(invalid_config: RegistrationConfig):
    with pytest.raises(RegistrationConfigError):
        validate_registration_config(invalid_config)


@pytest.mark.parametrize(
    "raw_principals",
    [
        "",
        "   ",
        "user:owner@example.com,",
        "user:owner@example.com,,group:team@example.com",
        "allUsers",
        "allAuthenticatedUsers",
        "domain:example.com",
        "serviceAccount:sa@forseti-505116.iam.gserviceaccount.com",
        "user:not-an-email",
    ],
)
def test_parse_allowed_principals_rejects_invalid_values(raw_principals: str):
    with pytest.raises(RegistrationConfigError):
        parse_allowed_principals(raw_principals)


def test_load_registration_config_rejects_empty_env_principals():
    env = {**_valid_env(), "GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS": ""}
    with pytest.raises(RegistrationConfigError):
        load_registration_config(env=env)


def test_dry_run_with_explicit_resource_name_makes_zero_network_or_token_calls():
    def _fail_token() -> str:
        raise AssertionError("token_fetcher must not be called in dry-run with resource name")

    def _fail_http(*args: Any) -> Any:
        raise AssertionError("http_requester must not be called in dry-run with resource name")

    config = validate_registration_config(_valid_config(dry_run=True))
    result = register_gemini_enterprise(
        config, token_fetcher=_fail_token, http_requester=_fail_http
    )
    assert result["action"] == "dry_run"
    assert result["agent_name"] is None
    assert (
        result["agent_resource_name"]
        == "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001"
    )
    assert result["allowed_principal_count"] == 1
    assert "owner@example.com" not in json.dumps(result)


def test_dry_run_without_resource_name_resolves_reasoning_engine_without_mutating():
    calls: list[tuple[str, str]] = []

    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        calls.append((method, url))
        assert method == "GET"
        assert "aiplatform.googleapis.com" in url
        return {
            "reasoningEngines": [
                {
                    "name": "projects/forseti-505116/locations/europe-west4/reasoningEngines/555",
                    "displayName": "forseti-conversational-agent",
                    "state": "ACTIVE",
                }
            ]
        }

    config = validate_registration_config(_valid_config(agent_resource_name=None, dry_run=True))
    result = register_gemini_enterprise(
        config, token_fetcher=lambda: "ya29.test-token", http_requester=_fake_http
    )
    assert result["action"] == "dry_run"
    assert (
        result["agent_resource_name"]
        == "projects/forseti-505116/locations/europe-west4/reasoningEngines/555"
    )
    assert len(calls) == 1
    assert not any("discoveryengine" in url for _, url in calls)


def test_reasoning_engine_auto_discovery_handles_pagination_and_rejects_zero_or_multiple():
    seen_urls: list[str] = []

    def _paginated_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        seen_urls.append(url)
        if "pageToken=page-2" not in url:
            return {
                "reasoningEngines": [
                    {
                        "name": "projects/p/locations/europe-west4/reasoningEngines/1",
                        "displayName": "forseti-conversational-agent",
                        "state": "CREATING",
                    },
                    {
                        "name": "projects/p/locations/europe-west4/reasoningEngines/2",
                        "displayName": "other-agent",
                        "state": "ACTIVE",
                    },
                ],
                "nextPageToken": "page-2",
            }
        return {
            "reasoningEngines": [
                {
                    "name": "projects/p/locations/europe-west4/reasoningEngines/3",
                    "displayName": "forseti-conversational-agent",
                    "state": "ACTIVE",
                }
            ]
        }

    config = validate_registration_config(_valid_config(agent_resource_name=None, dry_run=True))
    result = register_gemini_enterprise(
        config, token_fetcher=lambda: "ya29.test-token", http_requester=_paginated_http
    )
    assert (
        result["agent_resource_name"]
        == "projects/p/locations/europe-west4/reasoningEngines/3"
    )
    assert len(seen_urls) == 2

    with pytest.raises(RegistrationError, match="No ACTIVE Reasoning Engine"):
        register_gemini_enterprise(
            config,
            token_fetcher=lambda: "ya29.test-token",
            http_requester=lambda m, u, h, b: {"reasoningEngines": []},
        )

    ambiguous = {
        "reasoningEngines": [
            {
                "name": "projects/p/locations/europe-west4/reasoningEngines/1",
                "displayName": "forseti-conversational-agent",
                "state": "ACTIVE",
            },
            {
                "name": "projects/p/locations/europe-west4/reasoningEngines/2",
                "displayName": "forseti-conversational-agent",
                "state": "ACTIVE",
            },
        ]
    }
    with pytest.raises(RegistrationError, match="Multiple ACTIVE Reasoning Engines"):
        register_gemini_enterprise(
            config,
            token_fetcher=lambda: "ya29.test-token",
            http_requester=lambda m, u, h, b: ambiguous,
        )


def _agent_resource(agent_id: str, project: str = "forseti-505116") -> str:
    return (
        f"projects/{project}/locations/eu/collections/default_collection/"
        f"engines/forseti-enterprise/assistants/default_assistant/agents/{agent_id}"
    )


def test_register_creates_agent_with_deterministic_id_and_verifies_iam():
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        assert headers["Authorization"] == "Bearer ya29.test-token"
        calls.append((method, url, body))
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            return {
                "name": (
                    "projects/forseti-505116/locations/eu/collections/default_collection/"
                    "engines/forseti-enterprise/assistants/default_assistant"
                )
            }
        if method == "GET" and "/assistants/default_assistant/agents?" in url:
            return {"agents": []}
        if method == "POST" and "/assistants/default_assistant/agents?agentId=forseti-conversational-agent" in url:
            return {"name": _agent_resource("forseti-conversational-agent")}
        if method == "POST" and url.endswith("/engines/forseti-enterprise:getIamPolicy"):
            assert body == {}
            return {
                "bindings": [
                    {
                        "role": "roles/discoveryengine.agentspaceUser",
                        "members": [
                            "user:owner@example.com",
                            "group:research@example.com",
                        ],
                    }
                ]
            }
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    config = validate_registration_config(
        _valid_config(
            allowed_principals=("user:owner@example.com", "group:research@example.com")
        )
    )
    result = register_gemini_enterprise(
        config, token_fetcher=lambda: "ya29.test-token", http_requester=_fake_http
    )

    assert result["action"] == "created"
    assert result["agent_id"] == "forseti-conversational-agent"
    assert result["agent_name"].endswith("/agents/forseti-conversational-agent")
    assert result["authorized_principal_count"] == 2
    assert result["allowed_principal_count"] == 2
    assert "owner@example.com" not in json.dumps(result)
    assert "ya29.test-token" not in json.dumps(result)
    assert not any(":setIamPolicy" in url for _, url, _ in calls)

    post_call = next(c for c in calls if c[0] == "POST" and "agentId=" in c[1])
    assert post_call[1].startswith("https://eu-discoveryengine.googleapis.com/v1alpha/")
    assert post_call[2] == {
        "displayName": DEFAULT_DISPLAY_NAME,
        "description": DEFAULT_DESCRIPTION,
        "adkAgentDefinition": {
            "toolSettings": {"toolDescription": DEFAULT_TOOL_DESCRIPTION},
            "provisionedReasoningEngine": {
                "reasoningEngine": "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001"
            },
        },
    }


@pytest.mark.parametrize(
    "existing_agent",
    [
        pytest.param(
            {
                "name": _agent_resource("forseti-conversational-agent"),
                "displayName": "Old Display Name",
                "adkAgentDefinition": {
                    "provisionedReasoningEngine": {
                        "reasoningEngine": "projects/forseti-505116/locations/europe-west4/reasoningEngines/999"
                    }
                },
            },
            id="match-by-agent-id",
        ),
        pytest.param(
            {
                "name": _agent_resource("legacy-id"),
                "displayName": DEFAULT_DISPLAY_NAME,
            },
            id="match-by-display-name",
        ),
        pytest.param(
            {
                "name": _agent_resource("legacy-id"),
                "displayName": "Different Name",
                "adkAgentDefinition": {
                    "provisionedReasoningEngine": {
                        "reasoningEngine": "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001"
                    }
                },
            },
            id="match-by-reasoning-engine",
        ),
    ],
)
def test_register_updates_existing_agent_idempotently(existing_agent: dict[str, Any]):
    calls: list[tuple[str, str]] = []

    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        calls.append((method, url))
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            return {"name": "assistant"}
        if method == "GET" and "/assistants/default_assistant/agents?" in url:
            return {"agents": [existing_agent]}
        if method == "PATCH":
            assert "updateMask=displayName,description,adkAgentDefinition" in url
            assert existing_agent["name"] in url
            return {"name": existing_agent["name"]}
        if method == "POST" and url.endswith(":getIamPolicy"):
            return {
                "bindings": [
                    {
                        "role": "roles/discoveryengine.agentspaceUser",
                        "members": [
                            "user:owner@example.com",
                            "group:research@example.com",
                        ],
                    }
                ]
            }
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    result = register_gemini_enterprise(
        validate_registration_config(_valid_config()),
        token_fetcher=lambda: "ya29.test-token",
        http_requester=_fake_http,
    )
    assert result["action"] == "updated"
    assert result["agent_name"] == existing_agent["name"]
    assert any(method == "PATCH" for method, _ in calls)
    assert not any(method == "POST" and "agentId=" in url for method, url in calls)


def test_register_fails_when_default_assistant_missing_or_multiple_agents_match():
    with pytest.raises(RegistrationError, match="default_assistant not found"):
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: "ya29.test-token",
            http_requester=lambda m, u, h, b: None,
        )

    def _duplicate_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        if url.endswith("/assistants/default_assistant"):
            return {"name": "assistant"}
        return {
            "agents": [
                {
                    "name": _agent_resource("forseti-conversational-agent", project="p"),
                    "displayName": "Other",
                },
                {
                    "name": _agent_resource("second-agent", project="p"),
                    "displayName": DEFAULT_DISPLAY_NAME,
                },
            ]
        }

    with pytest.raises(RegistrationError, match="Multiple distinct Gemini Enterprise agents"):
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: "ya29.test-token",
            http_requester=_duplicate_http,
        )


@pytest.mark.parametrize(
    ("bindings", "expected_match"),
    [
        (
            [{"role": "roles/discoveryengine.viewer", "members": ["allUsers"]}],
            "forbidden public or domain principal",
        ),
        (
            [{"role": "roles/discoveryengine.agentspaceUser", "members": ["allAuthenticatedUsers"]}],
            "forbidden public or domain principal",
        ),
        (
            [{"role": "roles/discoveryengine.agentspaceUser", "members": ["domain:example.com"]}],
            "forbidden public or domain principal",
        ),
        (
            [{"role": "roles/discoveryengine.agentspaceUser", "members": []}],
            "no authorized user: or group: principal",
        ),
        (
            [
                {
                    "role": "roles/discoveryengine.agentspaceUser",
                    "members": ["user:someone-else@example.com"],
                }
            ],
            "missing 1 required allowed principal",
        ),
    ],
)
def test_register_rejects_unsafe_or_missing_engine_iam_bindings(
    bindings: list[dict[str, Any]], expected_match: str
):
    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            return {"name": "assistant"}
        if method == "GET" and "/assistants/default_assistant/agents?" in url:
            return {"agents": []}
        if method == "POST" and "agentId=" in url:
            return {"name": _agent_resource("forseti-conversational-agent", project="p")}
        if method == "POST" and url.endswith(":getIamPolicy"):
            return {"bindings": bindings}
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    with pytest.raises(RegistrationError, match=expected_match) as exc_info:
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: "ya29.test-token",
            http_requester=_fake_http,
        )
    assert "owner@example.com" not in str(exc_info.value)


def test_error_and_http_redaction_never_leaks_tokens_or_emails(monkeypatch, capsys):
    secret_token = "ya29.super-secret-oauth-token-123456"
    assert secret_token not in redact_sensitive(
        f"Bearer {secret_token} failed for owner@example.com?access_token={secret_token}",
        token=secret_token,
    )

    def _bad_urlopen(req, timeout=60):
        raise URLError(
            f"failed calling https://eu-discoveryengine.googleapis.com/v1alpha/test?access_token={secret_token} "
            f"with Bearer {secret_token} for owner@example.com"
        )

    monkeypatch.setattr(reg_script, "urlopen", _bad_urlopen)

    exit_code = main(
        [
            "--project",
            "forseti-505116",
            "--engine-id",
            "forseti-enterprise",
            "--agent-resource-name",
            "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001",
            "--allowed-principals",
            "user:owner@example.com",
            "--json",
        ],
        env={},
        token_fetcher=lambda: secret_token,
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert secret_token not in captured.err
    assert secret_token not in captured.out
    assert "owner@example.com" not in captured.err
    assert "[redacted-token]" in captured.err


def test_default_http_requester_handles_http_status_and_invalid_json(monkeypatch):
    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return self._payload

    monkeypatch.setattr(
        reg_script,
        "urlopen",
        lambda req, timeout=60: _FakeResp(b'{"ok": true}'),
    )
    assert (
        reg_script.default_http_requester(
            "GET",
            "https://eu-discoveryengine.googleapis.com/v1alpha/x",
            {"Authorization": "Bearer tok"},
            None,
        )
        == {"ok": True}
    )

    def _raise_404(req, timeout=60):
        raise HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    monkeypatch.setattr(reg_script, "urlopen", _raise_404)
    assert (
        reg_script.default_http_requester(
            "GET",
            "https://eu-discoveryengine.googleapis.com/v1alpha/x",
            {"Authorization": "Bearer tok"},
            None,
        )
        is None
    )
    with pytest.raises(RegistrationError, match="HTTP 404"):
        reg_script.default_http_requester(
            "POST",
            "https://eu-discoveryengine.googleapis.com/v1alpha/x",
            {"Authorization": "Bearer tok"},
            {},
        )

    monkeypatch.setattr(
        reg_script,
        "urlopen",
        lambda req, timeout=60: _FakeResp(b"not-json"),
    )
    with pytest.raises(RegistrationError, match="invalid JSON"):
        reg_script.default_http_requester(
            "GET",
            "https://eu-discoveryengine.googleapis.com/v1alpha/x",
            {"Authorization": "Bearer tok"},
            None,
        )


def test_cli_json_and_output_file_and_help(tmp_path, capsys):
    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            print("unexpected stdout noise from transport")
            return {"name": "assistant"}
        if method == "GET" and "/agents?" in url:
            return {"agents": []}
        if method == "POST" and "agentId=" in url:
            return {"name": _agent_resource("forseti-conversational-agent")}
        if method == "POST" and url.endswith(":getIamPolicy"):
            return {
                "bindings": [
                    {
                        "role": "roles/discoveryengine.agentspaceUser",
                        "members": [
                            "user:owner@example.com",
                            "group:research@example.com",
                        ],
                    }
                ]
            }
        raise AssertionError(f"Unexpected call: {method} {url}")

    out_file = tmp_path / "nested" / "register.json"
    exit_code = main(
        [
            "--agent-resource-name",
            "projects/forseti-505116/locations/europe-west4/reasoningEngines/1001",
            "--json",
            "--output-file",
            str(out_file),
        ],
        env=_valid_env(),
        token_fetcher=lambda: "ya29.test-token",
        http_requester=_fake_http,
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == ""
    assert "unexpected stdout noise" in captured.err
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["action"] == "created"
    assert payload["engine_id"] == "forseti-enterprise"
    assert payload["authorized_principal_count"] == 2

    proc = subprocess.run(
        [sys.executable, "-m", "scripts.register_gemini_enterprise", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--engine-id" in proc.stdout
    assert "--agent-id" in proc.stdout


@pytest.mark.parametrize(
    "public_member",
    ["allusers", "ALLUSERS", "AllAuthenticatedUsers", "DOMAIN:example.com"],
)
def test_register_rejects_case_variant_public_and_domain_principals_in_engine_policy(
    public_member: str,
):
    def _fake_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            return {"name": "assistant"}
        if method == "GET" and "/assistants/default_assistant/agents?" in url:
            return {"agents": []}
        if method == "POST" and "agentId=" in url:
            return {"name": _agent_resource("forseti-conversational-agent", project="p")}
        if method == "POST" and url.endswith(":getIamPolicy"):
            return {
                "bindings": [
                    {
                        "role": "roles/discoveryengine.agentspaceUser",
                        "members": ["user:owner@example.com"],
                    },
                    {
                        "role": "roles/discoveryengine.admin",
                        "members": [public_member],
                    },
                ]
            }
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    with pytest.raises(RegistrationError, match="forbidden public or domain principal"):
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: "ya29.test-token",
            http_requester=_fake_http,
        )


def test_register_fails_when_paginated_agents_list_returns_none_on_subsequent_page():
    def _partial_http(
        method: str,
        url: str,
        headers: dict[str, str],
        body: dict[str, Any] | None,
    ) -> Any:
        if method == "GET" and url.endswith("/assistants/default_assistant"):
            return {"name": "assistant"}
        if method == "GET" and "/assistants/default_assistant/agents?" in url:
            if "pageToken=page-2" not in url:
                return {
                    "agents": [{"name": _agent_resource("forseti-conversational-agent")}],
                    "nextPageToken": "page-2",
                }
            return None
        if method == "POST" and "agentId=" in url:
            return {"name": _agent_resource("forseti-conversational-agent")}
        if method == "POST" and url.endswith(":getIamPolicy"):
            return {
                "bindings": [
                    {
                        "role": "roles/discoveryengine.agentspaceUser",
                        "members": ["user:owner@example.com"],
                    }
                ]
            }
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    with pytest.raises(RegistrationError):
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: "ya29.test-token",
            http_requester=_partial_http,
        )


def test_register_redacts_stripped_opaque_token_when_fetcher_returns_trailing_whitespace():
    raw_token = "opaque-secret-token-with-newline\n"

    def _boom_http(*_args: Any) -> Any:
        raise RuntimeError("transport failed using opaque-secret-token-with-newline")

    with pytest.raises(RegistrationError) as exc_info:
        register_gemini_enterprise(
            validate_registration_config(_valid_config()),
            token_fetcher=lambda: raw_token,
            http_requester=_boom_http,
        )

    assert "opaque-secret-token-with-newline" not in str(exc_info.value)
    assert "[redacted-token]" in str(exc_info.value)
