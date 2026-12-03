"""Tier 4 real-world end-to-end application scenarios across the Forseti conversational agent."""
from __future__ import annotations

import ast
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from e2e_tests import conftest as e2e


_scorecard_env = e2e.build_scorecard_env


def _assert_no_secret_in_spans_or_logs(
    spans: list[Any],
    parsed_logs: list[dict[str, Any]],
    raw_lines: list[str],
    secret_tok: str,
    session_id: str,
    run_id: str,
    trace_hex: str,
) -> None:
    analysis_spans = [s for s in spans if s.name == "forseti.analysis"]
    assert analysis_spans, "Expected a finished 'forseti.analysis' OTel span."
    assert any(
        s.attributes.get("forseti.session_id") == session_id
        and s.attributes.get("forseti.run_id") == run_id
        for s in analysis_spans
    )
    assert all(secret_tok not in json.dumps(dict(s.attributes)) for s in spans)
    assert raw_lines
    assert any(
        p.get("session_id") == session_id
        and p.get("run_id") == run_id
        and trace_hex in str(p.get("logging.googleapis.com/trace", ""))
        for p in parsed_logs
    )
    assert all(secret_tok not in json.dumps(p) for p in parsed_logs)
    assert all(secret_tok not in line for line in raw_lines)


def _audit_conversational_agent_sources() -> None:
    for py_file in sorted(e2e.repo_path("conversational_agent").rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert not e2e.WEEK_LABEL_PATTERN.search(src)
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in e2e.FORBIDDEN_AGENT_IMPORTS
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in e2e.FORBIDDEN_AGENT_IMPORTS


def test_t4_s01_full_conversational_screening_analysis_evidence_audit_workflow(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [
            {"ticker": "NVDA", "name": "NVIDIA Corp", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "AMD", "name": "AMD Inc", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "DEAD", "name": "Dead Corp", "exchange": "NYSE", "sector_tag": "ai", "is_active": False},
        ],
    )
    nvda_trade = e2e.make_analyze_response("NVDA", decision="trade", trace_id="run-s01", include_trace=True)
    trace_obj = e2e.make_analysis_trace(run_id="run-s01", ticker="NVDA", decision="trade")
    evidence_obj = SimpleNamespace(
        bullish_drivers=[SimpleNamespace(claim="Strong data center demand", chunk_ids=[1])],
        bearish_risks=[],
        catalysts=[],
        news_alignment="positive",
        red_flags=[],
        chunk_count=1,
        status="ok",
    )
    monkeypatch.setattr("app.main.run_screening", lambda **_kw: e2e.make_screening_response())
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: nvda_trade))
    monkeypatch.setattr("app.main.build_ticker_profile", lambda _s, **_kw: e2e.make_ticker_profile("NVDA"))
    monkeypatch.setattr("app.rag.evidence.build_evidence", lambda **_kw: evidence_obj)
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _rid, **_kw: trace_obj)

    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
        outputs, state, _reqs = e2e.run_agent_turns(
            agent,
            ["Find candidates, analyze NVDA with evidence and run audit", "What was NVDA stop_loss?"],
            [
                [
                    ("list_universe", {}),
                    ("run_screening", {}),
                    ("analyze_ticker", {"ticker": "NVDA", "include_trace": True}),
                    ("get_ticker", {"symbol": "NVDA"}),
                    ("get_ticker_evidence", {"symbol": "NVDA"}),
                    ("get_run", {"run_id": "run-s01"}),
                ],
                (
                    "NVDA decision is trade. entry_range 120.5 to 123.0, stop_loss 114.0, "
                    "take_profit 135.0 to 145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.84."
                ),
                "From the cached run-s01 analysis, NVDA stop_loss is 114.0 (decision trade, confidence 0.84).",
            ],
            session_id="sess-s01",
        )

    assert len([r for r in recorded if r.method == "POST" and "/analyze" in r.url]) == 1
    assert {r.method + " " + r.url.split("?")[0] for r in recorded} >= {
        "GET http://testserver/universe",
        "GET http://testserver/screening",
        "POST http://testserver/analyze",
        "GET http://testserver/ticker/NVDA",
        "GET http://testserver/ticker/NVDA/evidence",
        "GET http://testserver/runs/run-s01",
    }
    assert "114.0" in outputs[0] and "114.0" in outputs[1]
    assert "run-s01" in json.dumps(state)


def test_t4_s02_no_trade_risk_null_safety_and_hallucination_block(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    no_trade_resp = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.22, trace_id="run-s02")
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: no_trade_resp))
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
        outputs, state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA", "Why wasn't it a trade?"],
            [
                [("analyze_ticker", {"ticker": "NVDA"})],
                "NVDA decision is trade, stop_loss 95.0, entry_range 100.0 to 102.0, confidence 0.22.",
                "NVDA remained no_trade with confidence 0.22 and no entry or stop levels.",
            ],
            session_id="sess-s02",
        )

    assert len([r for r in recorded if r.method == "POST"]) == 1
    assert "no_trade" in outputs[0].lower()
    assert "95.0" not in outputs[0] and "100.0" not in outputs[0] and "102.0" not in outputs[0]
    assert "null (not applicable)" in outputs[0]
    assert "0.22" in outputs[1]
    assert "run-s02" in json.dumps(state)


def test_t4_s03_multi_turn_parameter_change_reanalyzes_and_refreshes_cache(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    r1 = e2e.make_analyze_response("NVDA", position_size_eur=400.0, trace_id="run-p1")
    r2 = e2e.make_analyze_response("NVDA", position_size_eur=1000.0, trace_id="run-p2")
    counter = {"n": 0}

    def _analyze(_req: Any) -> Any:
        counter["n"] += 1
        return r1 if counter["n"] == 1 else r2

    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=_analyze))
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
        outputs, state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA for 10000 EUR", "What is stop_loss?", "Re-analyze NVDA for 25000 EUR"],
            [
                [("analyze_ticker", {"ticker": "NVDA", "account_size_eur": 10000.0})],
                (
                    "NVDA decision is trade. entry_range 120.5-123.0, stop_loss 114.0, "
                    "take_profit 135.0-145.0, risk_reward 2.45, position_size_eur 400.0, confidence 0.84."
                ),
                "NVDA stop_loss is 114.0.",
                [("analyze_ticker", {"ticker": "NVDA", "account_size_eur": 25000.0})],
                (
                    "NVDA decision is trade. entry_range 120.5-123.0, stop_loss 114.0, "
                    "take_profit 135.0-145.0, risk_reward 2.45, position_size_eur 1000.0, confidence 0.84."
                ),
            ],
            session_id="sess-s03",
        )

    post_reqs = [r for r in recorded if r.method == "POST"]
    assert len(post_reqs) == 2
    assert json.loads(post_reqs[0].body)["account_size_eur"] == 10000.0
    assert json.loads(post_reqs[1].body)["account_size_eur"] == 25000.0
    assert "400.0" in outputs[0]
    assert "114.0" in outputs[1]
    assert "1000.0" in outputs[2]
    assert "run-p2" in json.dumps(state)


def test_t4_s04_guardrail_remediation_matrix_exact_vs_minor_drift_vs_core_tamper(
    api_client, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    trade_resp = e2e.make_analyze_response("NVDA", decision="trade", confidence=0.714, stop_loss=114.0)
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: trade_resp))
    agent = e2e.load_conversational_agent()

    api_payload = api_client.post("/analyze", json={"ticker": "NVDA"}).json()
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, api_payload)

    exact = (
        "NVDA decision is trade. entry_range 120.5 to 123.0, stop_loss 114.0, "
        "take_profit 135.0 to 145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.714."
    )
    exact_override, _ = e2e.invoke_after_model(agent, exact, state=state)
    assert exact_override is None or e2e.extract_response_text(exact_override) == exact

    caplog.clear()
    minor = (
        "NVDA decision is trade. entry_range 120.5 to 123.0, stop_loss 114.0, "
        "take_profit 135.0 to 145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.71."
    )
    with caplog.at_level(logging.INFO):
        minor_override, _ = e2e.invoke_after_model(agent, minor, state=state)
    assert minor_override is not None
    minor_text = e2e.extract_response_text(minor_override)
    assert "Verified Forseti API values" in minor_text
    assert "0.714" in minor_text
    assert any(
        getattr(r, "event", None) == "conversational_guardrail_triggered"
        and getattr(r, "action", None) == "annotated"
        for r in caplog.records
    )

    for bad_stop in ("50.0", "50.5"):
        caplog.clear()
        tampered = f"NVDA decision is trade, stop_loss {bad_stop}, confidence 0.714."
        with caplog.at_level(logging.INFO):
            tamper_override, _ = e2e.invoke_after_model(agent, tampered, state=state)
        assert tamper_override is not None
        tamper_text = e2e.extract_response_text(tamper_override)
        assert re.search(r"stop_loss:\s*114(?:\.0+)?(?![.\d])", tamper_text)
        assert re.search(r"entry_range:\s*120\.5\s*-\s*123(?:\.0+)?(?![.\d])", tamper_text)
        assert re.search(r"take_profit:\s*135(?:\.0+)?\s*-\s*145(?:\.0+)?(?![.\d])", tamper_text)
        assert re.search(r"risk_reward:\s*2\.45(?![.\d])", tamper_text)
        assert re.search(r"position_size_eur:\s*850(?:\.0+)?(?![.\d])", tamper_text)
        assert bad_stop not in tamper_text
        assert not re.search(r"\b50(?:\.\d+)?(?![.\d])", tamper_text)
        assert any(
            getattr(r, "event", None) == "conversational_guardrail_triggered"
            and getattr(r, "action", None) == "replaced"
            for r in caplog.records
        )
        assert bad_stop not in caplog.text


def test_t4_s05_end_to_end_trace_and_session_id_correlation_across_agent_and_api(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    id_token_mod = e2e.require_module("google.oauth2.id_token")
    logging_mod = e2e.require_module("app.observability.logging")
    tracing_mod = e2e.require_module("app.observability.tracing")
    monkeypatch.setattr(tracing_mod, "_configured", True)
    secret_tok = "tok-super-secret-oidc-987654321"
    monkeypatch.setattr(id_token_mod, "fetch_id_token", lambda _r, _a: secret_tok)
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA", trace_id="run-s05")),
    )
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "forseti-test")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "http://testserver")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("e2e-s05") as root_span:
            trace_hex = f"{root_span.get_span_context().trace_id:032x}"
            with e2e.capture_json_logs(logging_mod.JsonFormatter()) as (parsed_logs, raw_lines):
                with e2e.route_http_to_fastapi(monkeypatch, api_client) as recorded:
                    e2e.run_adk_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, session_id="sess-s05")

    assert recorded
    outbound_headers = {k.lower(): v for k, v in recorded[0].headers.items()}
    assert outbound_headers.get("authorization") == f"Bearer {secret_tok}"
    assert outbound_headers.get("x-forseti-session-id") == "sess-s05"
    assert trace_hex in outbound_headers.get("traceparent", "")
    assert trace_hex in outbound_headers.get("x-cloud-trace-context", "")
    _assert_no_secret_in_spans_or_logs(
        exporter.get_finished_spans(),
        parsed_logs,
        raw_lines,
        secret_tok,
        "sess-s05",
        "run-s05",
        trace_hex,
    )


def test_t4_s06_api_error_recovery_and_cache_isolation(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("app.main.build_ticker_profile", lambda _s, **_kw: None)
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _r, **_kw: None)
    monkeypatch.setenv("ALLOW_PIPELINE_OVERRIDE", "false")
    e2e._clear_settings_cache()

    assert api_client.get("/ticker/UNKN").status_code == 404
    assert api_client.get("/runs/nonexistent").status_code == 404
    assert api_client.post("/analyze?pipeline=agentic", json={"ticker": "NVDA"}).status_code == 403
    assert api_client.post("/analyze", json={"ticker": "https://bad.url"}).status_code == 422

    agent = e2e.load_conversational_agent()
    nvda_ok = e2e.make_analyze_response("NVDA", stop_loss=114.0).model_dump(mode="json")
    _o1, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, nvda_ok)
    _o2, state = e2e.invoke_after_tool(
        agent, "get_ticker", {"symbol": "UNKN"}, {"status_code": 404, "detail": "ticker_not_found: UNKN"}, state=state
    )
    assert "114.0" in json.dumps(state)


def test_t4_s07_full_offline_iac_docs_policy_and_scorecard_pipeline():
    policy_mod = e2e.require_module("scripts.check_terraform_policy")
    iam_doc = e2e.require_module("scripts.iam_doc")
    doc_cov = e2e.require_module("scripts.doc_coverage")
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    render_mod = e2e.require_module("scripts.cloud_scorecard.render")
    redaction_mod = e2e.require_module("scripts.cloud_scorecard.redaction")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")

    tf_root = e2e.repo_path("infra", "terraform")
    assert policy_mod.main(["--root", str(tf_root)]) == 0

    manifest = json.loads((tf_root / "bootstrap" / "identities.json").read_text(encoding="utf-8"))
    gcp_access = e2e.repo_path("docs", "gcp-access.md").read_text(encoding="utf-8")
    assert iam_doc.update_document(gcp_access, manifest) == gcp_access

    arch_doc = e2e.repo_path("docs", "architecture-gcp.md").read_text(encoding="utf-8")
    assert doc_cov.undocumented(doc_cov.declared_resources(tf_root / "main"), arch_doc) == []

    checks = e2e.find_agent_engine_checks(registry_mod)
    env = _scorecard_env(
        manifest,
        agent_engines_payload=[
            e2e.agent_engine_resource()
        ],
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert all(r.outcome.status is model_mod.Status.PASS for r in reports)
    rendered = redaction_mod.redact(render_mod.render_markdown(reports, registry_mod.GROUPS, "sha123", "rev-1"))
    assert "123456789012" not in rendered


def test_t4_s08_end_to_end_ci_deployment_pipeline_with_agent_engine_and_cloud_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    yaml = e2e.require_module("yaml")
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    workflow = yaml.safe_load(e2e.repo_path(".github", "workflows", "deploy.yml").read_text(encoding="utf-8"))
    gate_step = next(
        s for s in workflow["jobs"]["deployment-gate"]["steps"] if s.get("name") == "Gate deployment on workload apply"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").write_text("#!/bin/bash\n[ \"$1\" = merge-base ] && exit 0\necho infra/terraform/main/storage.tf\n")
    (bin_dir / "gh").write_text("#!/bin/bash\necho success\n")
    (bin_dir / "git").chmod(0o755)
    (bin_dir / "gh").chmod(0o755)
    out_file = tmp_path / "gate_out"
    base_env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(out_file),
        "EVENT_NAME": "workflow_run",
        "REF": "refs/heads/main",
        "RUN_CONCLUSION": "success",
        "RUN_EVENT": "push",
        "RUN_BRANCH": "main",
        "RUN_REPOSITORY": "ibudasov/forseti",
        "RUN_ID": "10",
        "RUN_ATTEMPT": "1",
        "SOURCE_SHA": "sha-s08",
        "REPOSITORY": "ibudasov/forseti",
    }
    proc1 = subprocess.run(
        ["bash", "-c", gate_step["run"]],
        env={**base_env, "RUN_WORKFLOW": "Build-n-test"},
        capture_output=True,
        text=True,
    )
    assert proc1.returncode == 0
    assert "should_deploy=false" in out_file.read_text(encoding="utf-8")

    out_file.unlink()
    proc2 = subprocess.run(
        ["bash", "-c", gate_step["run"]],
        env={**base_env, "RUN_WORKFLOW": "Infrastructure"},
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0
    assert "should_deploy=true" in out_file.read_text(encoding="utf-8")

    deploy_job = workflow["jobs"]["deploy-conversational-agent"]
    assert deploy_job["needs"] == ["deployment-gate", "deploy"]
    assert deploy_job["environment"] == "gcp-dev"

    created = e2e.install_fake_vertexai(monkeypatch)
    monkeypatch.delenv("AGENT_ENGINE_RESOURCE_NAME", raising=False)
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_SA", "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com")
    assert deploy_mod.main([]) == 0
    assert len(created) == 1

    reqs = created[0].get("requirements")
    reqs_text = Path(reqs).read_text(encoding="utf-8") if isinstance(reqs, str) else "\n".join(str(r) for r in (reqs or []))
    req_lines = [line.strip() for line in reqs_text.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert req_lines and all("==" in line for line in req_lines)
    lowered_reqs = reqs_text.lower()
    assert "google-adk" in lowered_reqs
    for heavy in ("sqlalchemy", "psycopg2", "yfinance", "pandas"):
        assert heavy not in lowered_reqs
    env_vars = created[0].get("env_vars") or {}
    assert env_vars.get("FORSETI_API_AUTH_MODE") == "gcp_id_token"
    assert env_vars.get("FORSETI_API_BASE_URL") == "https://forseti-api.run.app"
    assert env_vars.get("CONVERSATIONAL_AGENT_MODEL") == "gemini-2.5-flash-lite"
    assert env_vars.get("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY") == "true"
    assert created[0].get("service_account") == "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"
    assert created[0].get("extra_packages") == ["conversational_agent"]


def test_t4_s09_compose_dev_loop_openapi_toolset_and_live_eval_cost_gate():
    yaml = e2e.require_module("yaml")
    export_mod = e2e.require_module("scripts.export_conversational_openapi")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose.get("services") or {}
    svc = services.get("adk-web") or services.get("adk_web")
    assert svc is not None and ".env" in (svc.get("env_file") or [])
    assert export_mod.main(["--check"]) == 0

    agent = e2e.load_conversational_agent()
    assert set(e2e.collect_tools_by_name(agent).keys()) == e2e.TARGET_OPERATION_IDS

    conv_dir = e2e.repo_path("tests", "conversational")
    assert list(conv_dir.glob("test_*.py")), f"Expected test_*.py under {conv_dir}"
    golden_proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(conv_dir), "-q"],
        cwd=e2e.repo_root(),
        env={**os.environ, "APP_ENV": "local", "OTEL_TRACES_EXPORTER": ""},
        capture_output=True,
        text=True,
    )
    assert golden_proc.returncode == 0, f"Offline golden evals failed:\n{golden_proc.stdout}\n{golden_proc.stderr}"

    e2e.repo_path("scripts", "eval_conversational_agent.py")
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


def test_t4_s10_adversarial_security_redaction_and_naming_audit(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    redaction_mod = e2e.require_module("scripts.cloud_scorecard.redaction")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA")),
    )

    with e2e.in_memory_otel_tracer() as (_tracer, exporter):
        with e2e.capture_json_logs(logging_mod.JsonFormatter()) as (parsed, raw_lines):
            resp = api_client.post(
                "/analyze",
                json={"ticker": "NVDA"},
                headers={"X-Forseti-Session-Id": "Bearer eyJhbGci.bad\r\ninject\x00" + ("z" * 200)},
            )
    assert resp.status_code == 200
    assert raw_lines
    for line in raw_lines:
        assert "\n" not in line and "\r" not in line and "\x00" not in line
        assert "Bearer " not in line and "eyJhbGci" not in line
        json.loads(line)
    assert all(entry.get("session_id") is None for entry in parsed)
    for span in exporter.get_finished_spans():
        sess_attr = str(span.attributes.get("forseti.session_id", ""))
        assert "Bearer " not in sess_attr and "eyJhbGci" not in sess_attr

    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = e2e.find_agent_engine_checks(registry_mod)
    env = _scorecard_env(
        manifest,
        agent_engines_payload=[],
        secret_bindings=[
            {
                "role": "roles/secretmanager.secretAccessor",
                "members": ["serviceAccount:forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"],
            }
        ],
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    by_id = {r.check.identifier: r.outcome.status for r in reports}
    assert by_id["agent-engine.privilege-boundary"] is model_mod.Status.FAIL
    assert by_id["agent-engine.deployment"] is model_mod.Status.FAIL
    assert by_id["agent-engine.service-account"] is model_mod.Status.FAIL
    for r in reports:
        assert redaction_mod.redact(r.outcome.detail) == r.outcome.detail

    _audit_conversational_agent_sources()
