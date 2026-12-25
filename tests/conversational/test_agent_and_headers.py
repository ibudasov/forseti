"""Offline tests for agent construction, OpenAPIToolset, config, and header injection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions import InMemorySessionService
from google.adk.tools.openapi_tool import OpenAPIToolset
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, TraceState

from conversational_agent import build_openapi_toolset, build_root_agent, load_config, root_agent
from conversational_agent.config import ConversationalAgentConfig, load_openapi_spec
from conversational_agent.headers import (
    ACTOR_REF_HEADER,
    CALLER_CHANNEL_HEADER,
    build_header_provider,
    derive_opaque_actor_ref,
    extract_caller_channel,
    sanitize_caller_channel,
    sanitize_session_id,
)

EXPECTED_TOOL_NAMES = {
    "analyze_ticker",
    "get_ticker",
    "get_ticker_evidence",
    "get_run",
    "run_screening",
    "list_universe",
}


def _block_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def _reject(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Live network calls are forbidden in offline tests.")

    monkeypatch.setattr(socket.socket, "connect", _reject)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject)


def _make_readonly_context(session_id: str) -> ReadonlyContext:
    session_service = InMemorySessionService()
    session = asyncio.run(
        session_service.create_session(app_name="forseti", user_id="user-1", session_id=session_id)
    )
    inv_ctx = InvocationContext(
        invocation_id="inv-1",
        agent=root_agent,
        session=session,
        session_service=session_service,
    )
    return ReadonlyContext(inv_ctx)


def test_config_defaults_and_validation():
    cfg = load_config({})
    assert cfg.model_name == "gemini-2.5-flash-lite"
    assert cfg.forseti_api_base_url == "http://app:8000"
    assert cfg.auth_mode == "none"
    assert cfg.allow_private_network_access is True

    custom = load_config(
        {
            "CONVERSATIONAL_AGENT_MODEL": "gemini-2.5-pro",
            "FORSETI_API_BASE_URL": "https://forseti-api-abc-ew.a.run.app/",
            "FORSETI_API_AUTH_MODE": "GCP_ID_TOKEN",
        }
    )
    assert custom.model_name == "gemini-2.5-pro"
    assert custom.forseti_api_base_url == "https://forseti-api-abc-ew.a.run.app"
    assert custom.auth_mode == "gcp_id_token"
    assert custom.allow_private_network_access is False

    local_gcp = load_config(
        {
            "FORSETI_API_BASE_URL": "http://127.0.0.1:8000",
            "FORSETI_API_AUTH_MODE": "gcp_id_token",
        }
    )
    assert local_gcp.allow_private_network_access is True

    with pytest.raises(ValueError, match="FORSETI_API_AUTH_MODE"):
        load_config({"FORSETI_API_AUTH_MODE": "api_key"})

    with pytest.raises(ValueError, match="FORSETI_API_BASE_URL"):
        load_config({"FORSETI_API_BASE_URL": ""})

    with pytest.raises(ValueError, match="CONVERSATIONAL_AGENT_MODEL"):
        load_config({"CONVERSATIONAL_AGENT_MODEL": "   "})


def test_load_openapi_spec_injects_servers_in_memory_without_mutating_disk():
    spec_path = Path(__file__).resolve().parent.parent.parent / "conversational_agent" / "openapi.json"
    disk_before = spec_path.read_text(encoding="utf-8")
    assert "servers" not in json.loads(disk_before)

    injected = load_openapi_spec("http://app:8000/", spec_path=spec_path)
    assert injected["servers"] == [{"url": "http://app:8000"}]
    assert spec_path.read_text(encoding="utf-8") == disk_before

    analyze_req_props = injected["components"]["schemas"]["AnalyzeRequest"]["properties"]
    assert analyze_req_props["account_size_eur"]["type"] == "number"
    assert analyze_req_props["account_size_eur"]["nullable"] is True
    assert "anyOf" not in analyze_req_props["account_size_eur"]
    assert "exclusiveMinimum" not in analyze_req_props["account_size_eur"]
    assert analyze_req_props["account_size_eur"]["minimum"] == 0

    # $ref inside anyOf (such as DecisionDiagnosis | null) remains untouched.
    diag_prop = injected["components"]["schemas"]["AnalyzeResponse"]["properties"]["diagnosis"]
    assert "anyOf" in diag_prop


def test_build_root_agent_exposes_all_six_openapi_tools_offline(monkeypatch):
    _block_sockets(monkeypatch)
    cfg = ConversationalAgentConfig(
        model_name="gemini-2.5-flash-lite",
        forseti_api_base_url="http://app:8000",
        auth_mode="none",
    )
    toolset = build_openapi_toolset(cfg)
    assert isinstance(toolset, OpenAPIToolset)
    tools = asyncio.run(toolset.get_tools())
    assert {tool.name for tool in tools} == EXPECTED_TOOL_NAMES

    agent = build_root_agent(cfg)
    assert agent.name == "forseti_conversational_agent"
    assert agent.model == "gemini-2.5-flash-lite"
    assert agent.generate_content_config is not None
    assert agent.generate_content_config.temperature == 0.0
    assert root_agent.name == "forseti_conversational_agent"
    canonical_tools = asyncio.run(agent.canonical_tools())
    assert {tool.name for tool in canonical_tools} == EXPECTED_TOOL_NAMES


def test_header_provider_none_mode_omits_auth_and_injects_trace_and_session(monkeypatch):
    _block_sockets(monkeypatch)
    cfg = ConversationalAgentConfig(
        forseti_api_base_url="http://app:8000",
        auth_mode="none",
    )
    provider = build_header_provider(cfg)
    ctx = _make_readonly_context("sess-alpha_01")

    span = NonRecordingSpan(
        SpanContext(
            trace_id=0x0123456789ABCDEF0123456789ABCDEF,
            span_id=0x1122334455667788,
            is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
            trace_state=TraceState([("vendor", "val1")]),
        )
    )
    with trace.use_span(span):
        headers = provider(ctx)

    assert "Authorization" not in headers
    assert headers["traceparent"] == "00-0123456789abcdef0123456789abcdef-1122334455667788-01"
    assert headers["tracestate"] == "vendor=val1"
    assert headers["X-Cloud-Trace-Context"] == (
        f"0123456789abcdef0123456789abcdef/{0x1122334455667788};o=1"
    )
    assert headers["X-Forseti-Session-Id"] == "sess-alpha_01"


def test_header_provider_gcp_id_token_mints_for_audience_without_logging(monkeypatch, caplog):
    _block_sockets(monkeypatch)
    secret_token = "eyJ.secret-id-token-do-not-log.sig"
    seen_audiences: list[str] = []

    def _fake_fetcher(audience: str) -> str:
        seen_audiences.append(audience)
        return secret_token

    cfg = ConversationalAgentConfig(
        forseti_api_base_url="https://forseti-api-xyz-ew.a.run.app",
        auth_mode="gcp_id_token",
    )
    provider = build_header_provider(cfg, token_fetcher=_fake_fetcher)
    ctx = SimpleNamespace(_invocation_context=SimpleNamespace(session=SimpleNamespace(id="sess\n\r 42!!")), state={})

    with caplog.at_level(logging.DEBUG):
        headers = provider(ctx)

    assert seen_audiences == ["https://forseti-api-xyz-ew.a.run.app"]
    assert headers["Authorization"] == f"Bearer {secret_token}"
    assert headers["X-Forseti-Session-Id"] == "sess-42"
    assert secret_token not in caplog.text


def test_session_id_sanitization_and_state_fallback():
    assert sanitize_session_id(None) is None
    assert sanitize_session_id("   \n\t  ") is None
    assert sanitize_session_id("a" * 200) == "a" * 128
    assert sanitize_session_id("user:sess_1.2-3/bad?x=1") == "user:sess_1.2-3-bad-x-1"

    cfg = ConversationalAgentConfig(auth_mode="none")
    provider = build_header_provider(cfg)
    state_ctx = SimpleNamespace(state={"session_id": "state_sess:99"})
    assert provider(state_ctx)["X-Forseti-Session-Id"] == "state_sess:99"

    empty_ctx = SimpleNamespace(state={})
    assert "X-Forseti-Session-Id" not in provider(empty_ctx)


def test_fetch_gcp_id_token_calls_google_auth_without_logging(monkeypatch, caplog):
    from google.oauth2 import id_token as google_id_token
    from conversational_agent.headers import fetch_gcp_id_token

    captured: list[str] = []

    def _fake_fetch(_request: object, audience: str) -> str:
        captured.append(audience)
        return "minted-id-token-value"

    monkeypatch.setattr(google_id_token, "fetch_id_token", _fake_fetch)
    with caplog.at_level(logging.DEBUG):
        token = fetch_gcp_id_token("https://forseti-api-xyz-ew.a.run.app")

    assert token == "minted-id-token-value"
    assert captured == ["https://forseti-api-xyz-ew.a.run.app"]
    assert "minted-id-token-value" not in caplog.text


def test_private_network_access_rules():
    assert load_config(
        {"FORSETI_API_BASE_URL": "https://10.0.0.8:8443", "FORSETI_API_AUTH_MODE": "gcp_id_token"}
    ).allow_private_network_access is True
    assert load_config(
        {"FORSETI_API_BASE_URL": "http://localhost:8000", "FORSETI_API_AUTH_MODE": "gcp_id_token"}
    ).allow_private_network_access is True
    assert load_config(
        {"FORSETI_API_BASE_URL": "https://forseti-api-ew.a.run.app", "FORSETI_API_AUTH_MODE": "gcp_id_token"}
    ).allow_private_network_access is False


def test_caller_channel_sanitization_and_resolution_precedence(monkeypatch):
    assert sanitize_caller_channel("gemini_enterprise") == "gemini_enterprise"
    assert sanitize_caller_channel("adk_agent_engine") == "adk_agent_engine"
    assert sanitize_caller_channel("cli.v1-beta") == "cli.v1-beta"
    assert sanitize_caller_channel("Gemini_Enterprise") is None
    assert sanitize_caller_channel("alice@example.com") is None
    assert sanitize_caller_channel("Bearer secret") is None
    assert sanitize_caller_channel("a" * 65) is None
    assert sanitize_caller_channel("   ") is None

    monkeypatch.delenv("FORSETI_CALLER_CHANNEL", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", raising=False)
    assert extract_caller_channel(SimpleNamespace(state={})) is None

    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "false")
    assert extract_caller_channel(SimpleNamespace(state={})) is None

    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true")
    assert extract_caller_channel(SimpleNamespace(state={})) == "adk_agent_engine"

    monkeypatch.setenv("FORSETI_CALLER_CHANNEL", "gemini_enterprise")
    assert extract_caller_channel(SimpleNamespace(state={})) == "gemini_enterprise"

    state_override = SimpleNamespace(state={"caller_channel": "enterprise_web"})
    assert extract_caller_channel(state_override) == "enterprise_web"

    unsafe_state = SimpleNamespace(state={"caller_channel": "alice@example.com"})
    assert extract_caller_channel(unsafe_state) is None


def test_derive_opaque_actor_ref_hashes_emails_deterministically_and_omits_secrets():
    expected_alice = f"actor_{hashlib.sha256(b'alice@example.com').hexdigest()[:24]}"

    session_ctx = SimpleNamespace(session=SimpleNamespace(user_id="alice@example.com"))
    assert derive_opaque_actor_ref(session_ctx) == expected_alice

    inv_ctx = SimpleNamespace(
        _invocation_context=SimpleNamespace(session=SimpleNamespace(user_id="  alice@example.com  "))
    )
    assert derive_opaque_actor_ref(inv_ctx) == expected_alice

    direct_ctx = SimpleNamespace(user_id="alice@example.com")
    assert derive_opaque_actor_ref(direct_ctx) == expected_alice

    state_ctx = SimpleNamespace(state={"actor_ref": "alice@example.com"})
    assert derive_opaque_actor_ref(state_ctx) == expected_alice

    assert "alice@example.com" not in expected_alice
    assert expected_alice.startswith("actor_")
    assert len(expected_alice) == 30

    for unsafe in (
        "Bearer secret-token",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "sk-proj-secret123",
        "AIzaSy12345678",
        "token:xyz",
        "user\nheader-inject",
        "   ",
    ):
        assert derive_opaque_actor_ref(SimpleNamespace(user_id=unsafe)) is None

    assert derive_opaque_actor_ref(None) is None


def test_header_provider_propagates_channel_and_hashed_actor_without_raw_pii(monkeypatch):
    _block_sockets(monkeypatch)
    monkeypatch.delenv("FORSETI_CALLER_CHANNEL", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true")

    cfg = ConversationalAgentConfig(
        forseti_api_base_url="http://app:8000",
        auth_mode="none",
    )
    provider = build_header_provider(cfg)
    ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess-ge-1", user_id="analyst@example.com"),
        state={"caller_channel": "gemini_enterprise"},
    )

    headers = provider(ctx)
    expected_actor = f"actor_{hashlib.sha256(b'analyst@example.com').hexdigest()[:24]}"
    assert headers["X-Forseti-Session-Id"] == "sess-ge-1"
    assert headers[CALLER_CHANNEL_HEADER] == "gemini_enterprise"
    assert headers[ACTOR_REF_HEADER] == expected_actor
    assert "analyst@example.com" not in json.dumps(headers)

    fallback_ctx = SimpleNamespace(
        session=SimpleNamespace(id="sess-ae-2", user_id="eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig"),
        state={},
    )
    fallback_headers = provider(fallback_ctx)
    assert fallback_headers[CALLER_CHANNEL_HEADER] == "adk_agent_engine"
    assert ACTOR_REF_HEADER not in fallback_headers
