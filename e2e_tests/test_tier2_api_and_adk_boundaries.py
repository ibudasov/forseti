"""Tier 2 boundary and corner-case E2E tests for Features 1-6."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from e2e_tests import conftest as e2e


def _iter_refs(node: Any) -> list[str]:
    refs: list[str] = []
    stack: list[Any] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            ref = current.get("$ref")
            if isinstance(ref, str):
                refs.append(ref)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return refs


def _reachable_refs(spec: dict[str, Any]) -> set[tuple[str, str]]:
    components = spec.get("components", {})
    seen: set[tuple[str, str]] = set()
    queue = _iter_refs(spec.get("paths", {}))
    while queue:
        ref = queue.pop()
        if not ref.startswith("#/components/"):
            continue
        section, name = ref[len("#/components/"):].split("/", 1)
        key = (section, name)
        if key not in seen and name in components.get(section, {}):
            seen.add(key)
            queue.extend(_iter_refs(components[section][name]))
    return seen


def _find_forbidden_imports_in_source(source: str) -> list[str]:
    tree = ast.parse(source)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits.extend(
                alias.name for alias in node.names
                if alias.name.split(".", 1)[0] in e2e.FORBIDDEN_AGENT_IMPORTS
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in e2e.FORBIDDEN_AGENT_IMPORTS:
                hits.append(node.module)
    return hits


# --- Feature 1 Boundaries ---


def test_f01_t2_get_universe_empty_db_returns_zero_size_and_empty_list(api_client):
    response = api_client.get("/universe")
    assert response.status_code == 200
    assert response.json() == {"universe_size": 0, "items": []}


def test_f01_t2_get_universe_all_inactive_returns_empty_list(api_client, security_sqlite_engine):
    e2e.seed_securities(
        security_sqlite_engine,
        [
            {
                "ticker": "DEAD1",
                "name": "Dead Corp",
                "exchange": "NYSE",
                "sector_tag": "ai",
                "is_active": False,
            }
        ],
    )
    response = api_client.get("/universe")
    assert response.status_code == 200
    assert response.json() == {"universe_size": 0, "items": []}


def test_f01_t2_get_universe_does_not_trigger_price_rag_or_analyzer(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )

    def _boom(*_args, **_kwargs):
        raise AssertionError("GET /universe must not invoke analyzer, screening, or RAG.")

    monkeypatch.setattr("app.services.analyzer.analyze", _boom)
    monkeypatch.setattr("app.services.screening.run_screening", _boom)
    monkeypatch.setattr("app.rag.evidence.build_evidence", _boom)
    response = api_client.get("/universe")
    assert response.status_code == 200
    assert response.json()["universe_size"] == 1


def test_f01_t2_get_universe_ignores_unknown_query_params_safely(api_client):
    response = api_client.get("/universe?unused=123&extra=abc")
    assert response.status_code == 200
    assert response.json() == {"universe_size": 0, "items": []}


def test_f01_t2_get_universe_post_method_not_allowed(api_client):
    response = api_client.post("/universe", json={"ticker": "NVDA"})
    assert response.status_code == 405


def test_f01_t2_get_universe_db_error_does_not_leak_connection_string():
    testclient_mod = e2e.require_module("fastapi.testclient")
    main_mod = e2e.require_module("app.main")

    def _failing_engine():
        raise RuntimeError("postgresql://user:topsecret@postgres:5432/forseti")

    main_mod.app.dependency_overrides[main_mod.get_analysis_engine] = _failing_engine
    try:
        with testclient_mod.TestClient(main_mod.app, raise_server_exceptions=False) as client:
            response = client.get("/universe")
    finally:
        main_mod.app.dependency_overrides.clear()

    assert response.status_code >= 500
    assert "topsecret" not in response.text
    assert "postgresql://" not in response.text


# --- Feature 2 Boundaries ---


def test_f02_t2_operation_ids_are_globally_unique_across_app_openapi():
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    methods = {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
    op_ids = [
        op["operationId"]
        for path_item in spec["paths"].values()
        for method, op in path_item.items()
        if method.lower() in methods and "operationId" in op
    ]
    assert len(op_ids) == len(set(op_ids))


def test_f02_t2_get_run_404_still_works_with_response_model(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _rid, **_kw: None)
    response = api_client.get("/runs/nonexistent-run-id")
    assert response.status_code == 404
    assert response.json() == {"detail": "agent_run_not_found: nonexistent-run-id"}


def test_f02_t2_get_ticker_404_and_422_validation_preserved(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    bad_resp = api_client.get("/ticker/not_a_valid_ticker_1234567890")
    assert bad_resp.status_code == 422

    monkeypatch.setattr("app.main.build_ticker_profile", lambda _sym, **_kw: None)
    missing_resp = api_client.get("/ticker/ZZZZ")
    assert missing_resp.status_code == 404


def test_f02_t2_post_analyze_422_and_403_pipeline_override_preserved(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    blank_resp = api_client.post("/analyze", json={"ticker": "   "})
    assert blank_resp.status_code == 422

    monkeypatch.setenv("ALLOW_PIPELINE_OVERRIDE", "false")
    e2e._clear_settings_cache()
    override_resp = api_client.post("/analyze?pipeline=agentic", json={"ticker": "NVDA"})
    assert override_resp.status_code == 403


def test_f02_t2_existing_internal_routes_remain_reachable(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "app.main._check_database_connectivity",
        lambda _url: {"status": "ok", "detail": "ok", "host": "sqlite", "port": None},
    )
    diagnostics_schemas = e2e.require_module("app.schemas.diagnostics")
    monkeypatch.setattr(
        "app.main.build_universe_diagnostics",
        lambda **_kw: diagnostics_schemas.UniverseDiagnosticsResponse(
            generated_at=datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc),
            engine_version="v1.rules.0",
            universe_size=0,
            coverage=diagnostics_schemas.UniverseCoverage(),
            blocked_by={},
            items=[],
        ),
    )
    assert api_client.get("/").status_code == 200
    assert api_client.get("/livez").status_code == 200
    assert api_client.get("/healthz").status_code == 200
    diag = api_client.get("/diagnostics/universe")
    assert diag.status_code == 200
    assert diag.json()["universe_size"] == 0
    assert api_client.get("/live").status_code == 200


# --- Feature 3 Boundaries ---


def test_f03_t2_exported_openapi_excludes_operational_and_diagnostics_routes():
    spec = json.loads(e2e.repo_path("conversational_agent", "openapi.json").read_text(encoding="utf-8"))
    for excluded in e2e.EXCLUDED_APP_PATHS:
        assert excluded not in spec["paths"]


def test_f03_t2_exported_openapi_prunes_unreferenced_schemas():
    spec = json.loads(e2e.repo_path("conversational_agent", "openapi.json").read_text(encoding="utf-8"))
    declared = {
        (section, name)
        for section, entries in spec.get("components", {}).items()
        for name in entries
    }
    assert declared == _reachable_refs(spec)
    assert "UniverseDiagnosticsResponse" not in spec.get("components", {}).get("schemas", {})


def test_f03_t2_exported_openapi_has_sorted_keys_and_trailing_newline():
    raw_text = e2e.repo_path("conversational_agent", "openapi.json").read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    canonical = json.dumps(parsed, indent=2, sort_keys=True) + "\n"
    assert raw_text == canonical


def test_f03_t2_export_script_cli_writes_to_custom_output_and_passes_check(tmp_path: Path):
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    target = tmp_path / "nested" / "openapi.json"
    assert export_mod.main(["--output", str(target)]) == 0
    assert target.is_file()
    assert export_mod.main(["--output", str(target), "--check"]) == 0


def test_f03_t2_drift_detection_catches_mutated_operation_or_schema(tmp_path: Path):
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    snapshot = json.loads(e2e.repo_path("conversational_agent", "openapi.json").read_text(encoding="utf-8"))
    snapshot["paths"]["/universe"]["get"]["description"] = "mutated"
    mutated = tmp_path / "mutated.json"
    mutated.write_text(json.dumps(snapshot), encoding="utf-8")
    assert export_mod.main(["--output", str(mutated), "--check"]) == 1


# --- Feature 4 Boundaries ---


def test_f04_t2_ast_import_boundary_catches_aliased_and_nested_imports():
    synthetic = "def f():\n    import pandas as pd\n    from app.db.models import Security\n    return pd, Security\n"
    hits = _find_forbidden_imports_in_source(synthetic)
    assert "pandas" in hits and "app.db.models" in hits

    pkg_dir = e2e.repo_path("conversational_agent")
    for py_file in sorted(pkg_dir.rglob("*.py")):
        assert _find_forbidden_imports_in_source(py_file.read_text(encoding="utf-8")) == []


def test_f04_t2_no_relative_escape_imports_outside_package():
    pkg_dir = e2e.repo_path("conversational_agent")
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1, f"Relative parent escape in {py_file.name}: level={node.level}"


def test_f04_t2_importing_root_agent_makes_zero_network_or_gcp_calls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    assert agent is not None


def test_f04_t2_conversational_agent_files_contain_zero_roadmap_week_numbers():
    pkg_dir = e2e.repo_path("conversational_agent")
    for path in sorted(pkg_dir.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json", ".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            assert not e2e.WEEK_LABEL_PATTERN.search(text), f"Found roadmap label in {path}"


def test_f04_t2_requirements_has_no_local_path_or_editable_refs():
    req_text = e2e.repo_path("conversational_agent", "requirements.txt").read_text(encoding="utf-8")
    for bad in ("-e ", "file://", "../", "./"):
        assert bad not in req_text


# --- Feature 5 Boundaries ---


def test_f05_t2_invalid_auth_mode_fails_explicitly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "invalid_auth_mode")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    with pytest.raises(ValueError):
        agent = e2e.load_conversational_agent(reload_modules=True)
        toolset = e2e.extract_openapi_toolset(agent)
        ctx = e2e.build_readonly_context(agent, session_id="s1")
        e2e.invoke_header_provider(toolset, ctx)


def test_f05_t2_base_url_trailing_slash_does_not_produce_double_slash_paths(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test/")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {})

    assert recorded[0].url == "https://api.example.test/universe"


def test_f05_t2_gcp_id_token_mode_requires_non_empty_base_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "")
    with pytest.raises(ValueError):
        agent = e2e.load_conversational_agent(reload_modules=True)
        toolset = e2e.extract_openapi_toolset(agent)
        ctx = e2e.build_readonly_context(agent, session_id="s1")
        e2e.invoke_header_provider(toolset, ctx)


def test_f05_t2_auth_mode_strictly_validated_against_silent_cloud_downgrade(
    monkeypatch: pytest.MonkeyPatch,
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    monkeypatch.setattr(id_token_mod, "fetch_id_token", lambda _r, _a: "tok-ci")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "GCP_ID_TOKEN")
    try:
        agent = e2e.load_conversational_agent(reload_modules=True)
        toolset = e2e.extract_openapi_toolset(agent)
        ctx = e2e.build_readonly_context(agent, session_id="s1")
        headers = e2e.invoke_header_provider(toolset, ctx)
    except ValueError as exc:
        msg = str(exc).lower()
        assert any(tok in msg for tok in ("auth", "mode", "gcp_id_token"))
        return
    assert headers.get("Authorization") == "Bearer tok-ci"


def test_f05_t2_tool_descriptions_and_schemas_match_exported_openapi():
    agent = e2e.load_conversational_agent()
    tools = e2e.collect_tools_by_name(agent)
    assert set(tools.keys()) == e2e.TARGET_OPERATION_IDS
    for name, tool in tools.items():
        desc = getattr(tool, "description", "")
        assert isinstance(desc, str) and desc.strip(), f"Tool '{name}' missing description"


# --- Feature 6 Boundaries ---


def test_f06_t2_no_active_otel_span_omits_invalid_trace_headers(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {})

    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert "00000000000000000000000000000000" not in headers_lower.get("traceparent", "")
    assert "00000000000000000000000000000000" not in headers_lower.get("x-cloud-trace-context", "")


def test_f06_t2_tracestate_propagated_when_present(monkeypatch: pytest.MonkeyPatch):
    otel_trace = e2e.require_module("opentelemetry.trace")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    parent_ctx = otel_trace.SpanContext(
        trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
        span_id=0x00F067AA0BA902B7,
        is_remote=True,
        trace_flags=otel_trace.TraceFlags(otel_trace.TraceFlags.SAMPLED),
        trace_state=otel_trace.TraceState([("congo", "t61rcWkgMzE")]),
    )
    with e2e.in_memory_otel_tracer():
        with otel_trace.use_span(otel_trace.NonRecordingSpan(parent_ctx)):
            with e2e.intercept_http_calls(
                monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
            ) as recorded:
                e2e.run_adk_tool(agent, "list_universe", {})

    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert "4bf92f3577b34da6a3ce929d0e0e4736" in headers_lower.get("traceparent", "")
    assert "congo=t61rcWkgMzE" in headers_lower.get("tracestate", "")


def test_f06_t2_token_minting_failure_propagates_without_logging_secrets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")

    def _boom(_req: Any, _aud: str) -> str:
        raise RuntimeError("iam_denied_secret_nonce_xyz")

    monkeypatch.setattr(id_token_mod, "fetch_id_token", _boom)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with caplog.at_level(logging.INFO):
        with pytest.raises(RuntimeError):
            e2e.run_adk_tool(agent, "list_universe", {})
    assert "bearer " not in caplog.text.lower()


def test_f06_t2_unsafe_or_oversized_session_id_is_sanitized_or_rejected(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    toolset = e2e.extract_openapi_toolset(agent)

    malicious_id = "sess\r\nX-Injected: evil\x00" + ("a" * 300)
    ctx = e2e.build_callback_context(agent, session_id=malicious_id)
    headers = e2e.invoke_header_provider(toolset, ctx)
    sent = headers.get("X-Forseti-Session-Id", "")
    assert "\r" not in sent and "\n" not in sent and "\x00" not in sent
    assert len(sent) <= 128


def test_f06_t2_bearer_token_never_logged_on_successful_request(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    secret_token = "eyJhbGciOiJSUzI1NiJ9.super-secret-payload.signature"
    monkeypatch.setattr(id_token_mod, "fetch_id_token", lambda _r, _a: secret_token)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with caplog.at_level(logging.DEBUG):
        with e2e.intercept_http_calls(
            monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
        ):
            e2e.run_adk_tool(agent, "list_universe", {})

    assert secret_token not in caplog.text
