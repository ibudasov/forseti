"""Tier 3 pairwise cross-feature E2E tests spanning all 17 features."""
from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from e2e_tests import conftest as e2e


_scorecard_env_for_pair = e2e.build_scorecard_env


def test_t3_01_universe_endpoint_matches_openapi_schema_and_db_ordering(
    api_client, security_sqlite_engine
):
    e2e.seed_securities(
        security_sqlite_engine,
        [
            {"ticker": "ZBRA", "name": "Zebra", "exchange": "NASDAQ", "sector_tag": "robotics"},
            {"ticker": "AAPL", "name": "Apple", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "DEAD", "name": "Dead", "exchange": "NYSE", "sector_tag": "ai", "is_active": False},
        ],
    )
    main_mod = e2e.require_module("app.main")
    spec = main_mod.app.openapi()
    op = spec["paths"]["/universe"]["get"]
    assert op["operationId"] == "list_universe"

    resp = api_client.get("/universe")
    assert resp.status_code == 200
    body = resp.json()
    assert body["universe_size"] == 2
    assert [row["ticker"] for row in body["items"]] == ["AAPL", "ZBRA"]


def test_t3_02_exported_openapi_json_matches_filtered_fastapi_schema_byte_for_byte():
    snapshot_path = e2e.repo_path("conversational_agent", "openapi.json")
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    main_mod = e2e.require_module("app.main")

    expected_text = export_mod.render_openapi_json(
        export_mod.build_filtered_openapi_spec(main_mod.app.openapi())
    )
    assert snapshot_path.read_text(encoding="utf-8") == expected_text
    spec = json.loads(expected_text)
    for excluded in e2e.EXCLUDED_APP_PATHS:
        assert excluded not in spec["paths"]


def test_t3_03_adk_openapi_toolset_loads_exact_6_tools_from_exported_spec():
    agent = e2e.load_conversational_agent()
    e2e.extract_openapi_toolset(agent)
    tools = e2e.collect_tools_by_name(agent)
    assert set(tools.keys()) == e2e.TARGET_OPERATION_IDS


def test_t3_04_conversational_agent_package_imports_cleanly_with_minimal_deps(
    monkeypatch: pytest.MonkeyPatch,
):
    pkg_dir = e2e.repo_path("conversational_agent")
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in e2e.FORBIDDEN_AGENT_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in e2e.FORBIDDEN_AGENT_IMPORTS

    monkeypatch.delenv("CONVERSATIONAL_AGENT_MODEL", raising=False)
    agent = e2e.load_conversational_agent(reload_modules=True)
    assert agent.model == "gemini-2.5-flash-lite"


def test_t3_05_header_provider_switches_cleanly_between_none_and_gcp_id_token(
    monkeypatch: pytest.MonkeyPatch,
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")

    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    monkeypatch.setattr(id_token_mod, "fetch_id_token", lambda *_a: (_ for _ in ()).throw(AssertionError("called")))
    agent_none = e2e.load_conversational_agent(reload_modules=True)
    with e2e.intercept_http_calls(monkeypatch, lambda _r: (200, {"universe_size": 0, "items": []})) as rec_none:
        e2e.run_adk_tool(agent_none, "list_universe", {})
    assert "authorization" not in {k.lower() for k in rec_none[0].headers}

    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setattr(id_token_mod, "fetch_id_token", lambda _req, aud: f"tok-{aud}")
    agent_gcp = e2e.load_conversational_agent(reload_modules=True)
    with e2e.intercept_http_calls(monkeypatch, lambda _r: (200, {"universe_size": 0, "items": []})) as rec_gcp:
        e2e.run_adk_tool(agent_gcp, "list_universe", {})
    headers_gcp = {k.lower(): v for k, v in rec_gcp[0].headers.items()}
    assert headers_gcp.get("authorization") == "Bearer tok-https://forseti-api.run.app"


def test_t3_06_outbound_headers_from_agent_propagate_to_forseti_api_spans_and_logs(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    logging_mod = e2e.require_module("app.observability.logging")
    tracing_mod = e2e.require_module("app.observability.tracing")
    monkeypatch.setattr(tracing_mod, "_configured", True)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "forseti-test")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA")),
    )
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("agent-root") as root_span:
            trace_hex = f"{root_span.get_span_context().trace_id:032x}"
            with e2e.capture_json_logs(logging_mod.JsonFormatter()) as (parsed, _lines):
                with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
                    e2e.run_adk_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, session_id="sess-pair-6")

    assert recorded
    outbound_headers = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert outbound_headers.get("x-forseti-session-id") == "sess-pair-6"
    assert trace_hex in outbound_headers.get("traceparent", "")
    assert trace_hex in outbound_headers.get("x-cloud-trace-context", "")

    spans = exporter.get_finished_spans()
    analysis_spans = [s for s in spans if s.name == "forseti.analysis"]
    assert analysis_spans, "Expected a finished 'forseti.analysis' OTel span."
    assert any(s.attributes.get("forseti.session_id") == "sess-pair-6" for s in analysis_spans)
    assert any(
        entry.get("session_id") == "sess-pair-6"
        and trace_hex in str(entry.get("logging.googleapis.com/trace", ""))
        for entry in parsed
    )


def test_t3_07_list_universe_and_run_screening_cached_without_colliding_ticker_keys():
    agent = e2e.load_conversational_agent()
    universe = {"universe_size": 1, "items": [{"ticker": "NVDA", "sector_tag": "ai"}]}
    screening = e2e.make_screening_response().model_dump(mode="json")
    analyze = e2e.make_analyze_response("NVDA", trace_id="run-7", stop_loss=114.0).model_dump(mode="json")

    _o1, state = e2e.invoke_after_tool(agent, "list_universe", {}, universe)
    _o2, state = e2e.invoke_after_tool(agent, "run_screening", {}, screening, state=state)
    _o3, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, analyze, state=state)
    assert state["forseti:latest_universe"]["payload"] == universe
    assert state["forseti:latest_screening"]["payload"]["universe_size"] == 1
    assert state["forseti:screening_by_ticker"]["NVDA"]["payload"]["stop_loss"] == 114.0
    assert state["forseti:analyses_by_ticker"]["NVDA"]["payload"]["trace_id"] == "run-7"
    assert state["forseti:analyses_by_ticker"]["NVDA"]["payload"]["stop_loss"] == 114.0


def test_t3_08_analyze_ticker_and_get_run_cache_keyed_by_ticker_and_run_id():
    agent = e2e.load_conversational_agent()
    analyze = e2e.make_analyze_response("NVDA", trace_id="run-8").model_dump(mode="json")
    trace = e2e.make_analysis_trace(run_id="run-8", ticker="NVDA").model_dump(mode="json")

    _o1, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, analyze)
    _o2, state = e2e.invoke_after_tool(agent, "get_run", {"run_id": "run-8"}, trace, state=state)
    assert state["forseti:analyses_by_ticker"]["NVDA"]["payload"]["trace_id"] == "run-8"
    assert state["forseti:runs_by_id"]["run-8"]["payload"]["run_id"] == "run-8"
    assert state["forseti:runs_by_id"]["run-8"]["payload"]["ticker"] == "NVDA"


def test_t3_09_followup_turn_uses_cached_analysis_without_recalling_analyze(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    assert "analyze" in str(agent.instruction).lower()
    payload = e2e.make_analyze_response("NVDA", decision="trade").model_dump(mode="json")

    with e2e.intercept_http_calls(monkeypatch, lambda _r: (200, payload)) as recorded:
        outputs, state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA", "Repeat the stop loss and risk_reward"],
            [
                [("analyze_ticker", {"ticker": "NVDA"})],
                (
                    "NVDA decision is trade, entry_range 120.5 to 123.0, stop_loss 114.0, "
                    "take_profit 135.0 to 145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.84."
                ),
                "NVDA stop_loss is 114.0 and risk_reward is 2.45 (trade, confidence 0.84).",
            ],
        )

    assert len([r for r in recorded if r.method == "POST"]) == 1
    assert "114.0" in outputs[1] and "2.45" in outputs[1]
    assert "NVDA" in json.dumps(state)


def test_t3_10_verbatim_quote_matching_cached_trade_passes_through_unmodified():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade").model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    exact = (
        "NVDA decision is trade. entry_range 120.5 to 123.0, stop_loss 114.0, "
        "take_profit 135.0 to 145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.84."
    )
    override, _state = e2e.invoke_after_model(agent, exact, state=state)
    assert override is None or e2e.extract_response_text(override) == exact


def test_t3_11_altered_stop_loss_or_decision_replaced_and_logged_without_secrets(
    caplog: pytest.LogCaptureFixture,
):
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.25).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)

    with caplog.at_level(logging.INFO):
        override, _state = e2e.invoke_after_model(
            agent,
            "NVDA decision is trade, stop_loss 95.0, confidence 0.25.",
            state=state,
        )
    assert override is not None
    text = e2e.extract_response_text(override)
    assert "no_trade" in text.lower()
    assert "95.0" not in text
    assert caplog.records
    assert "bearer " not in caplog.text.lower()


def test_t3_12_minor_numeric_rounding_drift_remediated_with_verified_block(
    caplog: pytest.LogCaptureFixture,
):
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade", confidence=0.714).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    drifted = (
        "NVDA decision is trade. entry_range 120.5-123.0, stop_loss 114.0, "
        "take_profit 135.0-145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.71."
    )
    with caplog.at_level(logging.INFO):
        override, _state = e2e.invoke_after_model(agent, drifted, state=state)
    assert override is not None
    assert "0.714" in e2e.extract_response_text(override)
    assert caplog.records


def test_t3_13_compose_adk_web_and_env_example_define_all_agent_env_vars():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose.get("services") or {}
    svc = services.get("adk-web") or services.get("adk_web")
    assert svc is not None
    assert ".env" in (svc.get("env_file") or [])
    env_example = e2e.repo_path(".env.example").read_text(encoding="utf-8")
    for var_name in ("CONVERSATIONAL_AGENT_MODEL", "FORSETI_API_BASE_URL", "FORSETI_API_AUTH_MODE"):
        assert var_name in env_example


def test_t3_14_live_eval_runner_shares_golden_cases_and_refuses_without_confirm_cost():
    eval_mod = e2e.require_module("scripts.eval_conversational_agent")
    golden_path = e2e.repo_path("tests", "conversational", "test_golden_eval.py")
    golden_text = golden_path.read_text(encoding="utf-8")
    tree = ast.parse(golden_text, filename=str(golden_path))
    imports_eval = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "scripts"
    ]
    assert any(
        alias.name == "eval_conversational_agent"
        for node in imports_eval
        for alias in node.names
    )
    assert "eval_conversational_agent" in golden_text
    covered_tools = {
        tool
        for scenario in eval_mod.DEFAULT_SCENARIOS
        for tool in scenario.expected_tools
    }
    assert covered_tools == e2e.TARGET_OPERATION_IDS

    env = {k: v for k, v in os.environ.items() if k != "CONFIRM_COST"}
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent"],
        cwd=e2e.repo_root(),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "CONFIRM_COST" in (proc.stderr + proc.stdout)


def test_t3_15_identities_manifest_matches_access_tf_and_generated_gcp_access_md():
    iam_doc = e2e.require_module("scripts.iam_doc")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    access_tf = e2e.repo_path("infra", "terraform", "main", "access.tf").read_text(encoding="utf-8")
    doc_text = e2e.repo_path("docs", "gcp-access.md").read_text(encoding="utf-8")

    assert iam_doc.update_document(doc_text, manifest) == doc_text
    for grant in manifest["resource_grants"]:
        if grant["member"] == "forseti-conversational-agent" and grant["kind"] == "bucket":
            assert "agent_engine_staging" in access_tf


def test_t3_16_all_main_tf_resources_documented_and_covered_by_scorecard_expectations():
    doc_cov = e2e.require_module("scripts.doc_coverage")
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    main_dir = e2e.repo_path("infra", "terraform", "main")
    arch_doc = e2e.repo_path("docs", "architecture-gcp.md").read_text(encoding="utf-8")
    assert doc_cov.undocumented(doc_cov.declared_resources(main_dir), arch_doc) == []

    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = e2e.find_agent_engine_checks(registry_mod)
    env = _scorecard_env_for_pair(manifest, agent_engines_payload=[e2e.agent_engine_resource()])
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert all(r.outcome.status is model_mod.Status.PASS for r in reports)


def test_t3_17_scorecard_negative_privilege_checks_enforce_identities_json_boundaries():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = e2e.find_agent_engine_checks(registry_mod)
    sa_member = "serviceAccount:forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"
    env = _scorecard_env_for_pair(
        manifest,
        agent_engines_payload=[e2e.agent_engine_resource()],
        project_bindings=[{"role": "roles/cloudsql.client", "members": [sa_member]}],
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status is model_mod.Status.FAIL for r in reports)


def test_t3_18_deploy_script_packages_only_conversational_agent_deps_and_sets_cloud_auth(
    monkeypatch: pytest.MonkeyPatch,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    created = e2e.install_fake_vertexai(monkeypatch)
    monkeypatch.delenv("AGENT_ENGINE_RESOURCE_NAME", raising=False)
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_SA", "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com")

    assert deploy_mod.main([]) == 0
    assert created, "Expected Agent Engine create call."
    reqs = created[0].get("requirements")
    if isinstance(reqs, str):
        reqs_text = Path(reqs).read_text(encoding="utf-8")
    else:
        reqs_text = "\n".join(str(r) for r in (reqs or []))
    lowered_reqs = reqs_text.lower()
    assert "google-adk" in lowered_reqs
    for heavy in ("sqlalchemy", "psycopg2", "yfinance", "pandas"):
        assert heavy not in lowered_reqs
    env_vars = created[0].get("env_vars") or {}
    assert env_vars.get("FORSETI_API_AUTH_MODE") == "gcp_id_token"
    assert env_vars.get("FORSETI_API_BASE_URL") == "https://forseti-api.run.app"
    assert created[0].get("service_account") == "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"
    assert created[0].get("extra_packages") == ["conversational_agent"]


def test_t3_19_deploy_smoke_and_session_header_compatible_with_private_api(
    api_client, security_sqlite_engine
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    assert api_client.get("/live").status_code == 200
    assert api_client.get("/universe").status_code == 200
    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("smoke-universe"):
            resp = api_client.get("/universe", headers={"X-Forseti-Session-Id": "smoke-sess-1"})
            assert resp.status_code == 200
    spans = exporter.get_finished_spans()
    assert any(s.attributes.get("forseti.session_id") == "smoke-sess-1" for s in spans)


def test_t3_20_ops_workflow_runs_scorecard_with_masked_url_and_redacted_output():
    scorecard_text = e2e.repo_path(".github", "workflows", "cloud-scorecard.yml").read_text(encoding="utf-8")
    ops_text = e2e.repo_path(".github", "workflows", "ops.yml").read_text(encoding="utf-8")
    redaction = e2e.require_module("scripts.cloud_scorecard.redaction")
    assert "::add-mask::$url" in scorecard_text
    assert "SCORECARD_ID_TOKEN" in scorecard_text
    assert 'echo "$SCORECARD_ID_TOKEN"' not in scorecard_text
    assert "SCORECARD_ID_TOKEN" not in ops_text
    scrubbed = redaction.redact("https://forseti-api-xyz.run.app projects/123456789012 sa@p.iam.gserviceaccount.com")
    assert "forseti-api-xyz" not in scrubbed and "123456789012" not in scrubbed and "@p.iam" not in scrubbed
