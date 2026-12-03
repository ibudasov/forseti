"""Offline tests for agent construction, OpenAPIToolset, config, and header injection."""
from __future__ import annotations

import asyncio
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
from conversational_agent.headers import build_header_provider, sanitize_session_id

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
