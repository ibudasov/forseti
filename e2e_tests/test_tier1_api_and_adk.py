"""Tier 1 happy-path E2E tests for Features 1-6 (API contract, OpenAPI, ADK package, headers)."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from e2e_tests import conftest as e2e


def _seed_sample_universe(engine: Any) -> None:
    e2e.seed_securities(
        engine,
        [
            {"ticker": "ZBRA", "name": "Zebra Robotics", "exchange": "NASDAQ", "sector_tag": "robotics"},
            {"ticker": "AAPL", "name": "Apple Inc", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "MSFT", "name": "Microsoft Corp", "exchange": "NASDAQ", "sector_tag": "ai"},
            {
                "ticker": "DEAD",
                "name": "Inactive Corp",
                "exchange": "NYSE",
                "sector_tag": "defence",
                "is_active": False,
            },
        ],
    )


def _iter_refs(node: Any) -> list[str]:
    refs: list[str] = []
    stack: list[Any] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            ref_val = current.get("$ref")
            if isinstance(ref_val, str):
                refs.append(ref_val)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return refs


def _scan_forbidden_imports(root_dir: Path) -> list[str]:
    violations: list[str] = []
    for py_file in sorted(root_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in e2e.FORBIDDEN_AGENT_IMPORTS:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in e2e.FORBIDDEN_AGENT_IMPORTS:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
    return violations


# --- Feature 1: GET /universe (list_universe) ---


def test_f01_t1_get_universe_returns_200_and_typed_payload(api_client, security_sqlite_engine):
    e2e.seed_securities(
        security_sqlite_engine,
        [
            {"ticker": "NVDA", "name": "NVIDIA Corp", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "AMD", "name": "Advanced Micro", "exchange": "NASDAQ", "sector_tag": "ai"},
        ],
    )
    universe_mod = e2e.require_module("app.schemas.universe")

    response = api_client.get("/universe")
    assert response.status_code == 200
    payload = response.json()
    validated = universe_mod.UniverseResponse(**payload)
    assert validated.universe_size == 2
    assert len(validated.items) == 2


def test_f01_t1_get_universe_item_fields_match_contract(api_client, security_sqlite_engine):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "RHM", "name": "Rheinmetall", "exchange": "XETR", "sector_tag": "defence"}],
    )
    models = e2e.require_module("app.db.models")

    response = api_client.get("/universe")
    assert response.status_code == 200
    item = response.json()["items"][0]
    assert set(item.keys()) == {"ticker", "name", "exchange", "sector_tag"}
    assert item["ticker"] == "RHM"
    assert item["name"] == "Rheinmetall"
    assert item["exchange"] == "XETR"
    assert item["sector_tag"] in {tag.value for tag in models.SectorTag}


def test_f01_t1_get_universe_ordered_deterministically_by_ticker(api_client, security_sqlite_engine):
    _seed_sample_universe(security_sqlite_engine)
    response = api_client.get("/universe")
    assert response.status_code == 200
    tickers = [item["ticker"] for item in response.json()["items"]]
    assert tickers == ["AAPL", "MSFT", "ZBRA"]


def test_f01_t1_get_universe_excludes_inactive_securities(api_client, security_sqlite_engine):
    _seed_sample_universe(security_sqlite_engine)
    response = api_client.get("/universe")
    assert response.status_code == 200
    body = response.json()
    assert body["universe_size"] == 3
    assert "DEAD" not in {item["ticker"] for item in body["items"]}


def test_f01_t1_get_universe_supports_all_sector_tags(api_client, security_sqlite_engine):
    models = e2e.require_module("app.db.models")
    rows = [
        {
            "ticker": f"T{idx}",
            "name": f"Company {tag.value}",
            "exchange": "NYSE",
            "sector_tag": tag.value,
        }
        for idx, tag in enumerate(models.SectorTag, start=1)
    ]
    e2e.seed_securities(security_sqlite_engine, rows)
    response = api_client.get("/universe")
    assert response.status_code == 200
    body = response.json()
    assert body["universe_size"] == len(models.SectorTag)
    assert {item["sector_tag"] for item in body["items"]} == {tag.value for tag in models.SectorTag}


# --- Feature 2: Explicit operation_ids & descriptions on 6 endpoints ---


def test_f02_t1_openapi_contains_exact_six_operation_ids():
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    methods = {"get", "post", "put", "delete", "patch"}
    found = {
        (method.lower(), path, op.get("operationId"))
        for path, path_item in spec["paths"].items()
        for method, op in path_item.items()
        if method.lower() in methods and op.get("operationId") in e2e.TARGET_OPERATION_IDS
    }
    assert found == e2e.EXPECTED_OPERATION_PAIRS


def test_f02_t1_all_six_operations_have_non_empty_descriptions():
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    for method, path, operation_id in e2e.EXPECTED_OPERATION_PAIRS:
        operation = spec["paths"][path][method]
        assert operation["operationId"] == operation_id
        assert isinstance(operation.get("description"), str)
        assert len(operation["description"].strip()) >= 10


def test_f02_t1_get_run_openapi_declares_typed_analysis_trace_schema():
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    schema = spec["paths"]["/runs/{run_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert schema == {"$ref": "#/components/schemas/AnalysisTrace"}


def test_f02_t1_all_six_endpoints_preserve_response_models_and_runtime_calls(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA Corp", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    analyze_resp = e2e.make_analyze_response("NVDA", include_trace=True)
    trace_obj = e2e.make_analysis_trace(run_id="run-123", ticker="NVDA")
    profile_obj = e2e.make_ticker_profile("NVDA")
    screening_obj = e2e.make_screening_response()
    evidence_obj = SimpleNamespace(
        bullish_drivers=[],
        bearish_risks=[],
        catalysts=[],
        news_alignment="neutral",
        red_flags=[],
        chunk_count=0,
        status="ok",
    )

    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: analyze_resp))
    monkeypatch.setattr("app.main.run_screening", lambda **_kw: screening_obj)
    monkeypatch.setattr("app.main.build_ticker_profile", lambda _sym, **_kw: profile_obj)
    monkeypatch.setattr("app.rag.evidence.build_evidence", lambda **_kw: evidence_obj)
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _rid, **_kw: trace_obj)

    assert api_client.get("/universe").status_code == 200
    assert api_client.get("/screening").status_code == 200
    assert api_client.get("/ticker/NVDA").status_code == 200
    assert api_client.get("/ticker/NVDA/evidence").status_code == 200
    assert api_client.get("/runs/run-123").json()["run_id"] == "run-123"
    post_resp = api_client.post("/analyze?include_trace=true", json={"ticker": "NVDA"})
    assert post_resp.status_code == 200
    assert post_resp.json()["decision"] == "trade"


def test_f02_t1_analysis_trace_schema_includes_run_id_steps_and_cost_fields():
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    props = spec["components"]["schemas"]["AnalysisTrace"]["properties"]
    for field_name in ("run_id", "ticker", "steps", "final_decision", "estimated_cost_usd"):
        assert field_name in props


# --- Feature 3: Deterministic OpenAPI export & drift check ---


def test_f03_t1_exported_openapi_json_exists_and_is_valid_json():
    snapshot_path = e2e.repo_path("conversational_agent", "openapi.json")
    spec = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert spec["openapi"].startswith("3.")
    assert "paths" in spec and "components" in spec


def test_f03_t1_exported_openapi_contains_only_six_target_operations():
    snapshot_path = e2e.repo_path("conversational_agent", "openapi.json")
    spec = json.loads(snapshot_path.read_text(encoding="utf-8"))
    methods = {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
    ops = {
        (method.lower(), path, op.get("operationId"))
        for path, path_item in spec["paths"].items()
        for method, op in path_item.items()
        if method.lower() in methods
    }
    assert ops == e2e.EXPECTED_OPERATION_PAIRS


def test_f03_t1_exported_openapi_matches_filtered_app_openapi():
    snapshot_path = e2e.repo_path("conversational_agent", "openapi.json")
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    main_mod = e2e.require_module("app.main")

    expected = export_mod.build_filtered_openapi_spec(main_mod.app.openapi())
    actual = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert actual == expected


def test_f03_t1_export_script_is_deterministic_across_repeated_runs(tmp_path: Path):
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    assert export_mod.main(["--output", str(first)]) == 0
    assert export_mod.main(["--output", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()


def test_f03_t1_exported_openapi_retains_all_referenced_component_schemas():
    snapshot_path = e2e.repo_path("conversational_agent", "openapi.json")
    spec = json.loads(snapshot_path.read_text(encoding="utf-8"))
    components = spec.get("components", {})

    pending = list(_iter_refs(spec["paths"]))
    seen: set[str] = set()
    while pending:
        ref = pending.pop()
        if ref in seen:
            continue
        seen.add(ref)
        assert ref.startswith("#/components/")
        section, name = ref[len("#/components/"):].split("/", 1)
        assert name in components.get(section, {}), f"Dangling schema ref: {ref}"
        pending.extend(_iter_refs(components[section][name]))


# --- Feature 4: Self-contained conversational_agent/ & minimal deps ---


def test_f04_t1_conversational_agent_exposes_root_agent_entrypoint():
    adk_agents = e2e.require_module("google.adk.agents")
    root_agent = e2e.load_conversational_agent()
    assert isinstance(root_agent, adk_agents.BaseAgent)
    assert getattr(root_agent, "name", "")


def test_f04_t1_conversational_agent_imports_without_heavy_modules():
    pkg_dir = e2e.repo_path("conversational_agent")
    assert pkg_dir.is_dir()
    code = (
        "import importlib.abc, sys\n"
        "BLOCKED = {'app', 'agents', 'sqlalchemy', 'psycopg2', 'yfinance', 'pandas', 'sqlmodel', 'alembic'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked:{fullname}')\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "import conversational_agent.agent as mod\n"
        "assert mod.root_agent is not None\n"
    )
    env = {**os.environ, "PYTHONPATH": str(e2e.repo_root()), "FORSETI_API_AUTH_MODE": "none"}
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Isolated import failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_f04_t1_ast_import_boundary_forbids_backend_and_heavy_deps():
    pkg_dir = e2e.repo_path("conversational_agent")
    violations = _scan_forbidden_imports(pkg_dir)
    assert violations == [], f"Forbidden imports in conversational_agent: {violations}"


def test_f04_t1_requirements_txt_contains_minimal_runtime_deps():
    req_path = e2e.repo_path("conversational_agent", "requirements.txt")
    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    joined = "\n".join(lines)
    for dep in ("google-adk", "httpx", "google-auth", "opentelemetry-api", "pydantic"):
        assert dep in joined, f"Missing runtime dependency '{dep}' in {req_path}"


def test_f04_t1_requirements_txt_excludes_heavy_deps():
    req_path = e2e.repo_path("conversational_agent", "requirements.txt")
    text = req_path.read_text(encoding="utf-8").lower()
    for heavy in ("sqlalchemy", "psycopg2", "yfinance", "pandas", "alembic", "fastapi", "uvicorn", "pytest"):
        assert heavy not in text, f"Heavy dependency '{heavy}' must not appear in {req_path}"


# --- Feature 5: OpenAPIToolset & model/env configuration ---


def test_f05_t1_root_agent_defaults_model_to_gemini_2_5_flash(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CONVERSATIONAL_AGENT_MODEL", raising=False)
    agent = e2e.load_conversational_agent(reload_modules=True)
    assert agent.model == "gemini-2.5-flash-lite"


def test_f05_t1_model_env_var_overrides_default_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONVERSATIONAL_AGENT_MODEL", "gemini-2.5-pro")
    agent = e2e.load_conversational_agent(reload_modules=True)
    assert agent.model == "gemini-2.5-pro"


def test_f05_t1_root_agent_exposes_openapitoolset_with_all_six_tools():
    agent = e2e.load_conversational_agent()
    e2e.extract_openapi_toolset(agent)
    tools = e2e.collect_tools_by_name(agent)
    assert set(tools.keys()) == e2e.TARGET_OPERATION_IDS


def test_f05_t1_base_url_env_var_configures_toolset_server_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {})

    assert len(recorded) == 1
    assert recorded[0].url.startswith("https://api.example.test/universe")


def test_f05_t1_env_example_and_packaging_declare_conversational_agent_config():
    env_text = e2e.repo_path(".env.example").read_text(encoding="utf-8")
    pyproject_text = e2e.repo_path("pyproject.toml").read_text(encoding="utf-8")
    dockerfile_text = e2e.repo_path("Dockerfile").read_text(encoding="utf-8")

    for var_name in ("CONVERSATIONAL_AGENT_MODEL", "FORSETI_API_BASE_URL", "FORSETI_API_AUTH_MODE"):
        assert var_name in env_text
    assert "conversational_agent" in pyproject_text
    assert "conversational_agent" in dockerfile_text


# --- Feature 6: Outbound auth, Cloud Trace & session header injection ---


def test_f06_t1_auth_mode_none_omits_authorization_header(monkeypatch: pytest.MonkeyPatch):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")

    def _forbid_mint(*_args, **_kwargs):
        raise AssertionError("fetch_id_token must not be called when FORSETI_API_AUTH_MODE=none")

    monkeypatch.setattr(id_token_mod, "fetch_id_token", _forbid_mint)
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {})

    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert "authorization" not in headers_lower


def test_f06_t1_auth_mode_gcp_id_token_injects_bearer_token_for_base_url_audience(
    monkeypatch: pytest.MonkeyPatch,
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    audiences: list[str] = []

    def _fake_fetch(_request: Any, audience: str) -> str:
        audiences.append(audience)
        return "fake-oidc-token"

    monkeypatch.setattr(id_token_mod, "fetch_id_token", _fake_fetch)
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {})

    assert audiences == ["https://forseti-api.run.app"]
    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert headers_lower.get("authorization") == "Bearer fake-oidc-token"


def test_f06_t1_active_otel_span_injects_traceparent_and_cloud_trace_context(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.in_memory_otel_tracer() as (tracer, _exporter):
        with tracer.start_as_current_span("e2e-agent-turn") as span:
            ctx = span.get_span_context()
            expected_trace_hex = f"{ctx.trace_id:032x}"
            with e2e.intercept_http_calls(
                monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
            ) as recorded:
                e2e.run_adk_tool(agent, "list_universe", {})

    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert expected_trace_hex in headers_lower.get("traceparent", "")
    assert expected_trace_hex in headers_lower.get("x-cloud-trace-context", "")


def test_f06_t1_session_id_from_adk_context_injects_x_forseti_session_id(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(
        monkeypatch, lambda _req: (200, {"universe_size": 0, "items": []})
    ) as recorded:
        e2e.run_adk_tool(agent, "list_universe", {}, session_id="sess-abc-123")

    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert headers_lower.get("x-forseti-session-id") == "sess-abc-123"


def test_f06_t1_end_to_end_header_roundtrip_to_fastapi_test_app(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
        result = e2e.run_adk_tool(agent, "list_universe", {}, session_id="sess-roundtrip-1")

    assert len(recorded) == 1
    headers_lower = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert headers_lower.get("x-forseti-session-id") == "sess-roundtrip-1"
    assert "NVDA" in json.dumps(result)
