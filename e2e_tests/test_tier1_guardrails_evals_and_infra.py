"""Tier 1 happy-path E2E tests for Features 7-17 (guardrails, evals, IaC, deploy, tracing, scorecard)."""
from __future__ import annotations

import ast
from contextlib import contextmanager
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


def _find_adk_web_service(compose: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    services = compose.get("services") or {}
    for name in ("adk-web", "adk_web"):
        if name in services:
            return name, services[name]
    pytest.fail("docker-compose.yml must define an 'adk-web' (or 'adk_web') service.")


_find_agent_engine_checks = e2e.find_agent_engine_checks
_build_scorecard_env = e2e.build_scorecard_env
_agent_engine_resource = e2e.agent_engine_resource


def _install_fake_vertexai(monkeypatch: pytest.MonkeyPatch, existing: list[Any] | None = None) -> dict[str, Any]:
    calls: dict[str, Any] = {"init": [], "create": [], "update": [], "list": []}

    class _AdkApp:
        def __init__(self, *, agent: Any = None, **kwargs: Any) -> None:
            self.agent = agent
            self.kwargs = kwargs

    class _RemoteAgent:
        def __init__(self, name: str, display_name: str) -> None:
            self.resource_name = name
            self.name = name
            self.display_name = display_name

        def update(self, **kwargs: Any) -> "_RemoteAgent":
            calls["update"].append({"target": self.resource_name, **kwargs})
            return self

    def _list(**kwargs: Any) -> list[Any]:
        calls["list"].append(kwargs)
        return list(existing or [])

    def _create(*args: Any, **kwargs: Any) -> _RemoteAgent:
        entry = dict(kwargs)
        if args:
            entry["agent_engine"] = args[0]
        calls["create"].append(entry)
        return _RemoteAgent(
            "projects/forseti-test/locations/europe-west4/reasoningEngines/1",
            kwargs.get("display_name", "forseti-conversational-agent"),
        )

    def _update(*args: Any, **kwargs: Any) -> _RemoteAgent:
        entry = dict(kwargs)
        default_resource = "projects/forseti-test/locations/europe-west4/reasoningEngines/1"
        target = args[0] if args else kwargs.get("resource_name", default_resource)
        if args:
            entry["target"] = args[0]
        calls["update"].append(entry)
        return _RemoteAgent(
            str(target),
            kwargs.get("display_name", "forseti-conversational-agent"),
        )

    fake_ae_mod = SimpleNamespace(
        AdkApp=_AdkApp,
        list=_list,
        create=_create,
        update=_update,
        AgentEngine=_RemoteAgent,
    )
    fake_vertexai = SimpleNamespace(
        init=lambda **kwargs: calls["init"].append(kwargs),
        agent_engines=fake_ae_mod,
    )
    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.agent_engines", fake_ae_mod)
    deploy_mod = sys.modules.get("scripts.deploy_conversational_agent")
    if deploy_mod is not None:
        monkeypatch.setattr(deploy_mod, "vertexai", fake_vertexai, raising=False)
        monkeypatch.setattr(deploy_mod, "agent_engines", fake_ae_mod, raising=False)
    return calls


# --- Feature 7: Strict API-only system instruction ---


def test_f07_t1_system_instruction_enforces_api_only_grounding_and_verbatim_numbers():
    agent = e2e.load_conversational_agent()
    instruction = str(getattr(agent, "instruction", "") or "").lower()
    assert instruction
    assert any(tok in instruction for tok in ("api", "tool"))
    assert any(tok in instruction for tok in ("verbatim", "exact", "never invent", "do not invent"))
    for field in ("stop_loss", "take_profit", "entry_range", "confidence"):
        assert field in instruction


def test_f07_t1_system_instruction_covers_no_trade_and_error_handling():
    agent = e2e.load_conversational_agent()
    instruction = str(getattr(agent, "instruction", "") or "").lower()
    assert "no_trade" in instruction
    assert any(tok in instruction for tok in ("404", "error", "not found", "unavailable"))


def test_f07_t1_system_instruction_forbids_duplicate_post_analyze_on_followup():
    agent = e2e.load_conversational_agent()
    instruction = str(getattr(agent, "instruction", "") or "").lower()
    assert any(tok in instruction for tok in ("follow-up", "follow up", "session", "re-call", "re-run"))
    assert "analyze" in instruction


def test_f07_t1_single_turn_analyze_flow_calls_analyze_ticker_once_and_quotes_verbatim(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    payload = e2e.make_analyze_response("NVDA", decision="trade").model_dump(mode="json")

    with e2e.intercept_http_calls(monkeypatch, lambda _req: (200, payload)) as recorded:
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA"],
            [
                [("analyze_ticker", {"ticker": "NVDA"})],
                (
                    "NVDA decision is trade. entry_range is 120.5 to 123.0, stop_loss is 114.0, "
                    "take_profit is 135.0 to 145.0, risk_reward is 2.45, "
                    "position_size_eur is 850.0, confidence is 0.84."
                ),
            ],
        )

    assert len([r for r in recorded if r.method == "POST" and "/analyze" in r.url]) == 1
    assert "114.0" in outputs[0]
    assert "0.84" in outputs[0]


def test_f07_t1_multi_turn_followup_reuses_session_without_second_post_analyze(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    payload = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.31).model_dump(mode="json")

    with e2e.intercept_http_calls(monkeypatch, lambda _req: (200, payload)) as recorded:
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA", "Why was it no_trade?"],
            [
                [("analyze_ticker", {"ticker": "NVDA"})],
                "NVDA decision is no_trade with confidence 0.31 because deterministic checklist failed.",
                "From the prior run, NVDA remained no_trade at confidence 0.31 due to deterministic checklist failure.",
            ],
        )

    assert len([r for r in recorded if r.method == "POST" and "/analyze" in r.url]) == 1
    assert "no_trade" in outputs[1].lower()


# --- Feature 8: after_tool_callback session state cache ---


def test_f08_t1_after_tool_callback_caches_analyze_ticker_by_ticker_and_run_id():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", trace_id="run-cache-1").model_dump(mode="json")
    _resp, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    serialized = json.dumps(state)
    assert "NVDA" in serialized
    assert "run-cache-1" in serialized
    assert "114.0" in serialized


def test_f08_t1_after_tool_callback_handles_all_six_tools():
    agent = e2e.load_conversational_agent()
    state: dict[str, Any] = {}
    samples = [
        ("list_universe", {}, {"universe_size": 1, "items": [{"ticker": "NVDA", "sector_tag": "ai"}]}),
        ("run_screening", {}, e2e.make_screening_response().model_dump(mode="json")),
        ("analyze_ticker", {"ticker": "NVDA"}, e2e.make_analyze_response("NVDA", trace_id="r1").model_dump(mode="json")),
        ("get_ticker", {"symbol": "NVDA"}, e2e.make_ticker_profile("NVDA").model_dump(mode="json")),
        ("get_ticker_evidence", {"symbol": "NVDA"}, {"bullish_drivers": [], "status": "ok", "chunk_count": 0}),
        ("get_run", {"run_id": "r1"}, e2e.make_analysis_trace(run_id="r1", ticker="NVDA").model_dump(mode="json")),
    ]
    for tool_name, args, resp in samples:
        _out, state = e2e.invoke_after_tool(agent, tool_name, args, resp, state=state)
    assert len(state) > 0


def test_f08_t1_latest_active_ticker_and_run_id_updated_across_turns():
    agent = e2e.load_conversational_agent()
    nvda = e2e.make_analyze_response("NVDA", trace_id="run-nvda", stop_loss=111.0).model_dump(mode="json")
    amd = e2e.make_analyze_response("AMD", trace_id="run-amd", stop_loss=92.5).model_dump(mode="json")

    _r1, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, nvda)
    _r2, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "AMD"}, amd, state=state)

    serialized = json.dumps(state)
    assert "NVDA" in serialized and "AMD" in serialized
    assert "run-nvda" in serialized and "run-amd" in serialized


def test_f08_t1_get_run_response_cached_by_run_id_and_ticker():
    agent = e2e.load_conversational_agent()
    trace = e2e.make_analysis_trace(run_id="run-xyz-99", ticker="MSFT").model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "get_run", {"run_id": "run-xyz-99"}, trace)
    serialized = json.dumps(state)
    assert "run-xyz-99" in serialized
    assert "MSFT" in serialized


def test_f08_t1_cached_payload_preserves_exact_numeric_precision():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response(
        "NVDA",
        entry_range=(120.125, 123.375),
        stop_loss=114.625,
        take_profit=(135.875, 145.25),
        risk_reward=2.456,
        position_size_eur=850.75,
        confidence=0.842,
    ).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    serialized = json.dumps(state)
    for exact in ("120.125", "114.625", "2.456", "850.75", "0.842"):
        assert exact in serialized


# --- Feature 9: after_model_callback deterministic verifier & remediation ---


def test_f09_t1_exact_match_trade_response_passes_through_unmodified():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade").model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    exact_reply = (
        "NVDA decision is trade. entry_range is 120.5 to 123.0, stop_loss is 114.0, "
        "take_profit is 135.0 to 145.0, risk_reward is 2.45, position_size_eur is 850.0, confidence is 0.84."
    )
    override, _state = e2e.invoke_after_model(agent, exact_reply, state=state)
    assert override is None or e2e.extract_response_text(override) == exact_reply


def test_f09_t1_altered_stop_loss_replaces_response_with_safe_verbatim_summary():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade", stop_loss=114.0).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    tampered = "NVDA decision is trade with stop_loss 99.0 and entry_range 120.5 to 123.0."

    override, _state = e2e.invoke_after_model(agent, tampered, state=state)
    assert override is not None
    text = e2e.extract_response_text(override)
    assert re.search(r"stop_loss:\s*114(?:\.0+)?(?![.\d])", text)
    assert "99.0" not in text


def test_f09_t1_flipped_decision_label_replaces_response():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.28).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    flipped = "NVDA decision is trade with confidence 0.28."

    override, _state = e2e.invoke_after_model(agent, flipped, state=state)
    assert override is not None
    text = e2e.extract_response_text(override).lower()
    assert "no_trade" in text


def test_f09_t1_minor_numeric_drift_annotates_verified_numbers_block():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade", confidence=0.714).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    drifted = (
        "NVDA decision is trade. entry_range 120.5-123.0, stop_loss 114.0, "
        "take_profit 135.0-145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.71."
    )

    override, _state = e2e.invoke_after_model(agent, drifted, state=state)
    assert override is not None
    text = e2e.extract_response_text(override)
    assert "0.714" in text


def test_f09_t1_guardrail_emits_structured_log_with_counts_and_categories_only(
    caplog: pytest.LogCaptureFixture,
):
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade", stop_loss=114.0).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)

    with caplog.at_level(logging.INFO):
        e2e.invoke_after_model(agent, "NVDA decision is trade, stop_loss 77.0", state=state)

    assert caplog.records, "Guardrail mismatch must emit a structured log event."
    joined = " ".join(str(r.__dict__) for r in caplog.records).lower()
    assert "bearer " not in joined
    assert "guardrail" in joined or "mismatch" in joined or "event" in joined


# --- Feature 10: Docker Compose adk web service & .env env_file ---


def test_f10_t1_docker_compose_defines_adk_web_service():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    _name, svc = _find_adk_web_service(compose)
    assert isinstance(svc, dict)


def test_f10_t1_adk_web_service_loads_dotenv_via_env_file():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    _name, svc = _find_adk_web_service(compose)
    env_files = svc.get("env_file") or []
    assert ".env" in (env_files if isinstance(env_files, list) else [env_files])


def test_f10_t1_adk_web_service_runs_google_adk_cli_against_conversational_agent():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    _name, svc = _find_adk_web_service(compose)
    cmd = svc.get("command")
    cmd_str = " ".join(str(part) for part in cmd) if isinstance(cmd, list) else str(cmd or "")
    assert "google.adk.cli" in cmd_str or "adk web" in cmd_str
    assert "web" in cmd_str


def test_f10_t1_makefile_adk_web_target_uses_docker_compose_without_host_execution():
    makefile = e2e.repo_path("Makefile").read_text(encoding="utf-8")
    pattern = r"^[A-Za-z0-9_.-]*adk-web[A-Za-z0-9_.-]*:[\s\S]*?(?=\n[A-Za-z0-9_.-]+:|\Z)"
    bodies = [
        m.group(0).split("\n", 1)[1]
        for m in re.finditer(pattern, makefile, re.MULTILINE)
        if "\n" in m.group(0)
    ]
    assert bodies, "Expected an adk-web target in Makefile."
    assert any(
        "$(DOCKER_COMPOSE)" in body
        and ("conversational_agent" in body or re.search(r"\badk[-_]web\b", body) is not None)
        for body in bodies
    ), "Makefile must define an adk-web target serving conversational_agent or the Compose adk-web service."


def test_f10_t1_env_example_documents_required_conversational_agent_vars():
    env_text = e2e.repo_path(".env.example").read_text(encoding="utf-8")
    assert "CONVERSATIONAL_AGENT_MODEL=gemini-2.5-flash-lite" in env_text
    assert "FORSETI_API_BASE_URL=" in env_text
    assert "FORSETI_API_AUTH_MODE=none" in env_text


# --- Feature 11: Tier 1 offline golden eval suite (tests/conversational/) ---


def test_f11_t1_conversational_eval_directory_exists_with_tests_and_fixtures():
    conv_dir = e2e.repo_path("tests", "conversational")
    test_files = list(conv_dir.glob("test_*.py"))
    assert test_files, f"Expected test_*.py files under {conv_dir}"


def test_f11_t1_conversational_eval_suite_passes_offline_under_pytest():
    conv_dir = e2e.repo_path("tests", "conversational")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(conv_dir), "-q"],
        cwd=e2e.repo_root(),
        env={**os.environ, "APP_ENV": "local", "OTEL_TRACES_EXPORTER": ""},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Offline suite failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"


def test_f11_t1_golden_evals_cover_all_six_tools():
    conv_dir = e2e.repo_path("tests", "conversational")
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(conv_dir.rglob("*.py")) if p.is_file())
    for op_id in e2e.TARGET_OPERATION_IDS:
        assert op_id in corpus, f"Golden eval suite must exercise '{op_id}'."


def test_f11_t1_golden_evals_cover_verbatim_no_trade_followup_error_and_guardrail():
    conv_dir = e2e.repo_path("tests", "conversational")
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(conv_dir.rglob("*.py")) if p.is_file()).lower()
    assert "no_trade" in corpus
    assert any(tok in corpus for tok in ("404", "not_found", "not found", "502", "error"))
    assert any(tok in corpus for tok in ("follow", "multi_turn", "multiturn", "turn_2", "second_turn", "session"))
    assert any(tok in corpus for tok in ("guardrail", "mismatch", "tamper", "drift", "hallucinat", "override", "stop_loss"))
    test_funcs = [
        node.name
        for py_file in sorted(conv_dir.glob("test_*.py"))
        for node in ast.walk(ast.parse(py_file.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    ]
    assert len(test_funcs) >= 5, f"Expected >= 5 golden eval tests in {conv_dir}, found {len(test_funcs)}"


def test_f11_t1_ci_workflow_and_makefile_run_conversational_tests_offline():
    makefile = e2e.repo_path("Makefile").read_text(encoding="utf-8")
    test_yml = e2e.repo_path(".github", "workflows", "test.yml").read_text(encoding="utf-8")
    assert "pytest tests" in makefile
    assert "make test" in test_yml


# --- Feature 12: Tier 2 opt-in live eval runner ---


def test_f12_t1_live_eval_script_exists_and_shows_cli_help():
    e2e.repo_path("scripts", "eval_conversational_agent.py")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent", "--help"],
        cwd=e2e.repo_root(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage" in proc.stdout.lower()


def test_f12_t1_live_eval_script_exposes_confirm_cost_and_json_flags():
    e2e.repo_path("scripts", "eval_conversational_agent.py")
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent", "--help"],
        cwd=e2e.repo_root(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "--confirm-cost" in proc.stdout or "CONFIRM_COST" in proc.stdout
    assert "--json" in proc.stdout


def test_f12_t1_makefile_wires_live_eval_target_gated_on_confirm_cost():
    makefile = e2e.repo_path("Makefile").read_text(encoding="utf-8")
    assert "eval_conversational_agent" in makefile
    idx = makefile.index("eval_conversational_agent")
    window = makefile[max(0, idx - 600):idx + 200]
    assert "CONFIRM_COST" in window


def test_f12_t1_ops_workflow_wires_manual_dispatch_for_live_eval():
    yaml = e2e.require_module("yaml")
    ops_text = e2e.repo_path(".github", "workflows", "ops.yml").read_text(encoding="utf-8")
    ops = yaml.safe_load(ops_text)
    assert "workflow_dispatch" in ops.get("on", ops.get(True, {}))
    assert "eval_conversational_agent" in ops_text


def _function_mccabe(fn_node: ast.AST) -> int:
    complexity = 1
    stack: list[ast.AST] = list(ast.iter_child_nodes(fn_node))
    branch_types = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, branch_types):
            complexity += 1
        elif isinstance(node, ast.comprehension):
            complexity += len(node.ifs)
        elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
            complexity += 1
        stack.extend(ast.iter_child_nodes(node))
    return complexity


def test_f12_t1_live_eval_script_passes_syntax_and_complexity_rules():
    path = e2e.repo_path("scripts", "eval_conversational_agent.py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    assert all(len(line) <= 127 for line in source.splitlines())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            score = _function_mccabe(node)
            assert score <= 10, f"{path.name}:{node.name} McCabe complexity {score} exceeds 10"


# --- Feature 13: identities.json & IAM grants ---


def test_f13_t1_conversational_agent_identity_declared_with_least_privilege_roles():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    account = manifest["service_accounts"].get("forseti-conversational-agent")
    assert account is not None, "forseti-conversational-agent missing from identities.json"
    assert account["workflow"] is None
    assert account["act_as"] == []
    assert set(account["project_roles"]) == {"aiplatform.user", "cloudtrace.agent", "logging.logWriter"}


def test_f13_t1_conversational_agent_has_run_invoker_on_forseti_api():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    grants = manifest["resource_grants"]
    assert {
        "kind": "service",
        "resource": "forseti-api",
        "member": "forseti-conversational-agent",
        "role": "run.invoker",
    } in grants


def test_f13_t1_deployer_and_verifier_grants_updated_for_agent_engine():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    deployer = manifest["service_accounts"]["forseti-deployer"]
    verifier = manifest["service_accounts"]["forseti-verifier"]
    assert "aiplatform.user" in deployer["project_roles"]
    assert "forseti-conversational-agent" in deployer["act_as"]
    assert "aiplatform.viewer" in verifier["project_roles"]


def test_f13_t1_terraform_policy_checker_passes_on_real_bootstrap_and_main_layers():
    policy_mod = e2e.require_module("scripts.check_terraform_policy")
    tf_root = e2e.repo_path("infra", "terraform")
    assert policy_mod.main(["--root", str(tf_root)]) == 0


def test_f13_t1_foundation_and_workload_tftest_assertions_align_with_identities():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    foundation = e2e.repo_path("infra", "terraform", "bootstrap", "tests", "foundation.tftest.hcl").read_text(encoding="utf-8")
    workloads = e2e.repo_path("infra", "terraform", "main", "tests", "workloads.tftest.hcl").read_text(encoding="utf-8")
    assert f"length(google_service_account.accounts) == {len(manifest['service_accounts'])}" in foundation
    assert "forseti-conversational-agent" in foundation
    assert "forseti-conversational-agent" in workloads


# --- Feature 14: Staging bucket, IAM, monitoring & docs sync ---


def test_f14_t1_staging_bucket_hardened_and_registered_in_access_tf():
    main_dir = e2e.repo_path("infra", "terraform", "main")
    tf_text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(main_dir.glob("*.tf")))
    assert "agent_engine_staging" in tf_text
    assert 'uniform_bucket_level_access = true' in tf_text
    assert 'public_access_prevention    = "enforced"' in tf_text
    access_text = e2e.repo_path("infra", "terraform", "main", "access.tf").read_text(encoding="utf-8")
    assert "agent_engine_staging" in access_text


def test_f14_t1_iam_doc_check_passes_and_tables_include_conversational_agent():
    iam_doc_mod = e2e.require_module("scripts.iam_doc")
    doc = e2e.repo_path("docs", "gcp-access.md").read_text(encoding="utf-8")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    generated = iam_doc_mod.update_document(doc, manifest)
    assert generated == doc, "docs/gcp-access.md is stale vs identities.json; run make iam-doc."
    assert "forseti-conversational-agent" in generated


def test_f14_t1_doc_coverage_passes_for_all_declared_main_terraform_resources():
    doc_cov = e2e.require_module("scripts.doc_coverage")
    main_dir = e2e.repo_path("infra", "terraform", "main")
    arch_doc = e2e.repo_path("docs", "architecture-gcp.md").read_text(encoding="utf-8")
    resources = doc_cov.declared_resources(main_dir)
    missing = doc_cov.undocumented(resources, arch_doc)
    assert missing == [], f"Undocumented Terraform resources: {missing}"


def test_f14_t1_monitoring_and_dashboard_configs_parse_cleanly():
    dash_path = e2e.repo_path("infra", "terraform", "dashboards", "forseti.json")
    dashboard = json.loads(dash_path.read_text(encoding="utf-8"))
    assert isinstance(dashboard["gridLayout"]["columns"], str)
    monitoring = e2e.repo_path("infra", "terraform", "main", "monitoring.tf").read_text(encoding="utf-8")
    assert "google_monitoring_alert_policy" in monitoring
    assert "google_logging_metric" in monitoring


def test_f14_t1_main_outputs_expose_staging_bucket_and_existing_outputs():
    outputs = e2e.repo_path("infra", "terraform", "main", "outputs.tf").read_text(encoding="utf-8")
    assert "artifact_registry_repo" in outputs
    assert "cloud_sql_connection_name" in outputs
    assert "agent_engine_staging" in outputs


# --- Feature 15: deploy_conversational_agent.py & deploy.yml ---


def test_f15_t1_deploy_workflow_wires_agent_engine_deployment_under_gcp_dev():
    yaml = e2e.require_module("yaml")
    deploy_text = e2e.repo_path(".github", "workflows", "deploy.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(deploy_text)
    assert "deployment-gate" in workflow["jobs"]
    assert "deploy" in workflow["jobs"]
    assert "deploy_conversational_agent" in deploy_text


def test_f15_t1_deploy_script_packages_conversational_agent_with_minimal_requirements(
    monkeypatch: pytest.MonkeyPatch,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    calls = _install_fake_vertexai(monkeypatch)
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_SA", "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com")

    rc = deploy_mod.main([])
    assert rc == 0
    assert calls["create"], "Expected Agent Engine creation when none exists."
    created = calls["create"][0]
    assert any("europe-west4" in str(v) for v in calls["init"][0].values())
    reqs = created.get("requirements")
    reqs_text = Path(reqs).read_text(encoding="utf-8") if isinstance(reqs, str) else "\n".join(str(r) for r in (reqs or []))
    assert "google-adk" in reqs_text


def test_f15_t1_deploy_script_is_idempotent_update_when_agent_engine_exists(
    monkeypatch: pytest.MonkeyPatch,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    calls = _install_fake_vertexai(monkeypatch)
    existing = sys.modules["vertexai.agent_engines"].AgentEngine(
        "projects/forseti-test/locations/europe-west4/reasoningEngines/99",
        "forseti-conversational-agent",
    )
    monkeypatch.setattr(sys.modules["vertexai.agent_engines"], "list", lambda **_kw: [existing])
    monkeypatch.setattr(sys.modules["vertexai"].agent_engines, "list", lambda **_kw: [existing])
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_SA", "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com")

    rc = deploy_mod.main([])
    assert rc == 0
    assert len(calls["create"]) == 0
    assert len(calls["update"]) == 1


def test_f15_t1_deploy_gate_and_cloud_run_steps_execute_offline_with_stubbed_clis(tmp_path: Path):
    yaml = e2e.require_module("yaml")
    workflow = yaml.safe_load(e2e.repo_path(".github", "workflows", "deploy.yml").read_text(encoding="utf-8"))
    gate_step = next(
        s for s in workflow["jobs"]["deployment-gate"]["steps"] if s.get("name") == "Gate deployment on workload apply"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").write_text("#!/bin/bash\nif [ \"$1\" = merge-base ]; then exit 0; fi\n", encoding="utf-8")
    (bin_dir / "gh").write_text(
        "#!/bin/bash\nif [[ \"$*\" == *infra.yml* ]]; then echo 0; else echo prev-sha; fi\n",
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)
    (bin_dir / "gh").chmod(0o755)
    out_file = tmp_path / "gh_output"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GITHUB_OUTPUT": str(out_file),
        "EVENT_NAME": "workflow_run",
        "REF": "refs/heads/main",
        "RUN_CONCLUSION": "success",
        "RUN_EVENT": "push",
        "RUN_BRANCH": "main",
        "RUN_REPOSITORY": "ibudasov/forseti",
        "RUN_WORKFLOW": "Build-n-test",
        "RUN_ID": "1",
        "RUN_ATTEMPT": "1",
        "SOURCE_SHA": "head-sha",
        "REPOSITORY": "ibudasov/forseti",
    }
    proc = subprocess.run(["bash", "-c", gate_step["run"]], env=env, capture_output=True, text=True)
    assert proc.returncode == 0
    assert "should_deploy=true" in out_file.read_text(encoding="utf-8")


def test_f15_t1_deploy_script_emits_redacted_summary_without_secrets_or_tokens(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    _install_fake_vertexai(monkeypatch)
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://forseti-api.run.app")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "gcp_id_token")
    monkeypatch.setenv("CONVERSATIONAL_AGENT_SA", "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com")
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "super-secret-av-key-999")

    assert deploy_mod.main([]) == 0
    captured = capsys.readouterr()
    assert "super-secret-av-key-999" not in captured.out + captured.err


# --- Feature 16: X-Forseti-Session-Id trace & log capture on forseti-api ---


def test_f16_t1_session_id_header_captured_on_active_otel_span(
    api_client, security_sqlite_engine
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("test-request"):
            resp = api_client.get("/universe", headers={"X-Forseti-Session-Id": "sess-abc-12345"})
            assert resp.status_code == 200
    spans = exporter.get_finished_spans()
    assert any(span.attributes.get("forseti.session_id") == "sess-abc-12345" for span in spans)


@contextmanager
def _capture_json_logs(formatter: Any, logger_name: str = "app"):
    records: list[dict[str, Any]] = []
    target_logger = logging.getLogger(logger_name)
    prev_level = target_logger.level

    class _SyncJsonHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(json.loads(formatter.format(record)))

    handler = _SyncJsonHandler(level=logging.INFO)
    target_logger.addHandler(handler)
    target_logger.setLevel(logging.INFO)
    try:
        yield records
    finally:
        target_logger.removeHandler(handler)
        target_logger.setLevel(prev_level)


def test_f16_t1_session_id_captured_in_json_formatter_structured_logs(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    logging_mod = e2e.require_module("app.observability.logging")
    analyze_resp = e2e.make_analyze_response("NVDA")
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: analyze_resp))

    with _capture_json_logs(logging_mod.JsonFormatter()) as parsed:
        resp = api_client.post(
            "/analyze",
            json={"ticker": "NVDA"},
            headers={"X-Forseti-Session-Id": "sess-log-999"},
        )
    assert resp.status_code == 200
    assert any(entry.get("session_id") == "sess-log-999" for entry in parsed)


def test_f16_t1_traceparent_correlated_with_session_id_in_json_log(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "forseti-test")
    logging_mod = e2e.require_module("app.observability.logging")
    analyze_resp = e2e.make_analyze_response("NVDA")
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: analyze_resp))
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    with e2e.in_memory_otel_tracer() as (tracer, _exporter):
        with tracer.start_as_current_span("parent-trace"):
            with _capture_json_logs(logging_mod.JsonFormatter()) as parsed:
                resp = api_client.post(
                    "/analyze",
                    json={"ticker": "NVDA"},
                    headers={"X-Forseti-Session-Id": "sess-corr-1", "traceparent": traceparent},
                )
    assert resp.status_code == 200
    assert any(
        entry.get("session_id") == "sess-corr-1" and "logging.googleapis.com/trace" in entry
        for entry in parsed
    )


def test_f16_t1_session_id_captured_across_multiple_endpoints(
    api_client, security_sqlite_engine, monkeypatch: pytest.MonkeyPatch
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    monkeypatch.setattr("app.main.build_ticker_profile", lambda _s, **_kw: e2e.make_ticker_profile("NVDA"))
    monkeypatch.setattr("app.main.run_screening", lambda **_kw: e2e.make_screening_response())
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _r, **_kw: e2e.make_analysis_trace())

    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        for idx, path in enumerate(("/universe", "/ticker/NVDA", "/screening", "/runs/run-123")):
            with tracer.start_as_current_span(f"req-{idx}"):
                assert api_client.get(path, headers={"X-Forseti-Session-Id": f"sess-ep-{idx}"}).status_code == 200
    attrs = [s.attributes.get("forseti.session_id") for s in exporter.get_finished_spans()]
    for idx in range(4):
        assert f"sess-ep-{idx}" in attrs


def test_f16_t1_request_context_cleared_after_request_finishes(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    analyze_resp = e2e.make_analyze_response("NVDA")
    monkeypatch.setattr("app.main.select_pipeline", lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: analyze_resp))

    resp1 = api_client.post(
        "/analyze",
        json={"ticker": "NVDA"},
        headers={"X-Forseti-Session-Id": "sess-first"},
    )
    assert resp1.status_code == 200
    with _capture_json_logs(logging_mod.JsonFormatter()) as parsed:
        assert api_client.post("/analyze", json={"ticker": "NVDA"}).status_code == 200

    assert parsed
    assert all("session_id" not in entry for entry in parsed)


# --- Feature 17: Read-only Agent Engine scorecard checks & negative fixtures ---


def test_f17_t1_registry_groups_and_checks_include_agent_engine_checks():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    assert set(registry_mod.GROUPS) == {c.group for c in registry_mod.ALL_CHECKS}
    checks = _find_agent_engine_checks(registry_mod)
    assert all(c.cost.value == "free" for c in checks)


def test_f17_t1_agent_engine_checks_pass_with_valid_recorded_fixtures():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    env = _build_scorecard_env(manifest, agent_engines_payload=[_agent_engine_resource()])
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert all(r.outcome.status is model_mod.Status.PASS for r in reports), [
        (r.check.identifier, r.outcome) for r in reports
    ]


def test_f17_t1_agent_engine_checks_return_pending_before_deployment():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    env = _build_scorecard_env(
        manifest,
        agent_engines_payload=[],
        staging_bucket_meta=None,
        project_policy=None,
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    by_id = {r.check.identifier: r.outcome.status for r in reports}
    assert by_id["agent-engine.deployment"] is model_mod.Status.FAIL
    assert by_id["agent-engine.service-account"] is model_mod.Status.FAIL
    assert by_id["agent-engine.staging-bucket"] is model_mod.Status.PENDING
    assert by_id["agent-engine.privilege-boundary"] is model_mod.Status.PENDING


def test_f17_t1_markdown_render_and_redaction_cover_agent_engine_checks():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    render_mod = e2e.require_module("scripts.cloud_scorecard.render")
    redaction_mod = e2e.require_module("scripts.cloud_scorecard.redaction")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    env = _build_scorecard_env(manifest, agent_engines_payload=[_agent_engine_resource()])
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    md = redaction_mod.redact(render_mod.render_markdown(reports, registry_mod.GROUPS, "abc1234", "rev-1"))
    assert "forseti" in md.lower()
    assert "123456789012" not in md


def test_f17_t1_exit_criteria_unexpected_writers_excludes_conversational_agent():
    exit_mod = e2e.require_module("scripts.cloud_scorecard.exit_criteria")
    env_mod = e2e.require_module("scripts.cloud_scorecard.environment")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    captured_filters: list[str] = []

    def _gcloud(args: list[str] | tuple[str, ...]) -> Any:
        if tuple(args[:2]) == ("logging", "read"):
            captured_filters.append(" ".join(args))
            return []
        return {}

    env = env_mod.Environment(
        project="forseti-test",
        region="europe-west4",
        repository="ibudasov/forseti",
        repository_id="111",
        owner_id="222",
        manifest=manifest,
        gcloud=_gcloud,
        github=lambda _args: {"workflow_runs": []},
    )
    exit_mod.check_reproducible_deployment(env)
    assert captured_filters, "Expected logging read audit query."
    assert "forseti-conversational-agent" not in captured_filters[0]
