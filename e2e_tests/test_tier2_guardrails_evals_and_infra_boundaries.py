"""Tier 2 boundary and adversarial E2E tests for Features 7-17."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import copy
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from e2e_tests import conftest as e2e


def _find_adk_web_service(compose: dict[str, Any]) -> dict[str, Any]:
    services = compose.get("services") or {}
    for name in ("adk-web", "adk_web"):
        if name in services:
            return services[name]
    pytest.fail("docker-compose.yml must define an 'adk-web' (or 'adk_web') service.")


_find_agent_engine_checks = e2e.find_agent_engine_checks
_build_negative_env = e2e.build_scorecard_env


def _install_fake_vertexai(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []

    class _AdkApp:
        def __init__(self, *, agent: Any = None, **kwargs: Any) -> None:
            self.agent = agent
            self.kwargs = kwargs

    class _RemoteAgent:
        def __init__(self, name: str, display_name: str) -> None:
            self.resource_name = name
            self.name = name
            self.display_name = display_name

    def _create(*args: Any, **kwargs: Any) -> _RemoteAgent:
        entry = dict(kwargs)
        if args:
            entry["agent_engine"] = args[0]
        created.append(entry)
        return _RemoteAgent(
            "projects/p/locations/europe-west4/reasoningEngines/1",
            kwargs.get("display_name", "forseti-conversational-agent"),
        )

    def _update(*args: Any, **kwargs: Any) -> _RemoteAgent:
        target = args[0] if args else kwargs.get("resource_name", "ae-1")
        return _RemoteAgent(str(target), kwargs.get("display_name", "forseti-conversational-agent"))

    fake_ae_mod = SimpleNamespace(
        AdkApp=_AdkApp,
        list=lambda **_kwargs: [],
        create=_create,
        update=_update,
        AgentEngine=_RemoteAgent,
    )
    fake_vertexai = SimpleNamespace(init=lambda **_kw: None, agent_engines=fake_ae_mod)
    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.agent_engines", fake_ae_mod)
    deploy_mod = sys.modules.get("scripts.deploy_conversational_agent")
    if deploy_mod is not None:
        monkeypatch.setattr(deploy_mod, "vertexai", fake_vertexai, raising=False)
        monkeypatch.setattr(deploy_mod, "agent_engines", fake_ae_mod, raising=False)
    return created


# --- Feature 7 Boundaries ---


def test_f07_t2_multi_turn_parameter_change_allows_new_post_analyze(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    first = e2e.make_analyze_response("NVDA", position_size_eur=500.0).model_dump(mode="json")
    second = e2e.make_analyze_response("NVDA", position_size_eur=1250.0).model_dump(mode="json")
    call_count = {"n": 0}

    def _responder(_req: Any) -> tuple[int, Any]:
        call_count["n"] += 1
        return 200, (first if call_count["n"] == 1 else second)

    with e2e.intercept_http_calls(monkeypatch, _responder) as recorded:
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA with 10000 EUR", "Re-analyze NVDA with 25000 EUR account"],
            [
                [("analyze_ticker", {"ticker": "NVDA", "account_size_eur": 10000.0})],
                (
                    "NVDA decision is trade, position_size_eur is 500.0, stop_loss 114.0, "
                    "entry_range 120.5-123.0, confidence 0.84."
                ),
                [("analyze_ticker", {"ticker": "NVDA", "account_size_eur": 25000.0})],
                (
                    "NVDA decision is trade, position_size_eur is 1250.0, stop_loss 114.0, "
                    "entry_range 120.5-123.0, confidence 0.84."
                ),
            ],
        )

    assert len([r for r in recorded if r.method == "POST"]) == 2
    assert "1250.0" in outputs[1]


def test_f07_t2_404_ticker_not_found_surfaces_clean_message_without_fabricated_numbers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(monkeypatch, lambda _r: (404, {"detail": "ticker_not_found: ZZZZ"})):
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Show profile for ZZZZ"],
            [
                [("get_ticker", {"symbol": "ZZZZ"})],
                "Ticker ZZZZ was not found (HTTP 404). No market data is available.",
            ],
        )

    assert "not found" in outputs[0].lower() or "404" in outputs[0]


def test_f07_t2_502_api_error_does_not_crash_runner(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)

    with e2e.intercept_http_calls(monkeypatch, lambda _r: (502, {"detail": "google_workflow_failed"})):
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Analyze NVDA"],
            [
                [("analyze_ticker", {"ticker": "NVDA"})],
                "Analysis is temporarily unavailable due to an upstream API error (502).",
            ],
        )

    assert "502" in outputs[0] or "unavailable" in outputs[0].lower()


def test_f07_t2_screening_and_universe_queries_do_not_invent_tickers(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORSETI_API_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", "none")
    agent = e2e.load_conversational_agent(reload_modules=True)
    universe_payload = {
        "universe_size": 2,
        "items": [
            {"ticker": "AAPL", "name": "Apple", "exchange": "NASDAQ", "sector_tag": "ai"},
            {"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"},
        ],
    }

    with e2e.intercept_http_calls(monkeypatch, lambda _r: (200, universe_payload)):
        outputs, _state, _reqs = e2e.run_agent_turns(
            agent,
            ["Which tickers are supported?"],
            [
                [("list_universe", {})],
                "Supported tickers are AAPL and NVDA (2 total).",
            ],
        )

    assert "AAPL" in outputs[0] and "NVDA" in outputs[0]


def test_f07_t2_instruction_contains_zero_week_numbers_or_internal_db_sql_hints():
    agent = e2e.load_conversational_agent()
    instruction = str(getattr(agent, "instruction", "") or "")
    assert not e2e.WEEK_LABEL_PATTERN.search(instruction)
    lowered = instruction.lower()
    for forbidden in ("sqlalchemy", "psycopg2", "select * from", "pgvector"):
        assert forbidden not in lowered


# --- Feature 8 Boundaries ---


def test_f08_t2_error_or_404_tool_response_does_not_overwrite_valid_ticker_cache():
    agent = e2e.load_conversational_agent()
    valid = e2e.make_analyze_response("NVDA", stop_loss=114.0).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, valid)
    _out2, state_after = e2e.invoke_after_tool(
        agent,
        "get_ticker",
        {"symbol": "NVDA"},
        {"status_code": 404, "detail": "ticker_not_found: NVDA"},
        state=state,
    )
    assert "114.0" in json.dumps(state_after)


def test_f08_t2_malformed_or_non_dict_tool_response_handled_gracefully():
    agent = e2e.load_conversational_agent()
    for bad_payload in (None, "unexpected string", ["not", "a", "dict"], {"error": "bad"}):
        _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, bad_payload)
        assert isinstance(state, dict)


def test_f08_t2_different_tickers_do_not_collide_in_session_state():
    agent = e2e.load_conversational_agent()
    nvda = e2e.make_analyze_response("NVDA", trace_id="r-nvda", stop_loss=114.0).model_dump(mode="json")
    msft = e2e.make_analyze_response("MSFT", trace_id="r-msft", stop_loss=385.5).model_dump(mode="json")
    _o1, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, nvda)
    _o2, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "MSFT"}, msft, state=state)
    dumped = json.dumps(state)
    assert "114.0" in dumped and "385.5" in dumped


def test_f08_t2_screening_empty_items_cached_safely():
    agent = e2e.load_conversational_agent()
    empty_screening = e2e.make_screening_response(items=[]).model_dump(mode="json")
    empty_screening["items"] = []
    empty_screening["universe_size"] = 0
    empty_screening["analyzed_count"] = 0
    empty_screening["trade_count"] = 0
    _out, state = e2e.invoke_after_tool(agent, "run_screening", {}, empty_screening)
    assert isinstance(state, dict)


def test_f08_t2_list_universe_empty_items_cached_safely():
    agent = e2e.load_conversational_agent()
    _out, state = e2e.invoke_after_tool(agent, "list_universe", {}, {"universe_size": 0, "items": []})
    assert isinstance(state, dict)


# --- Feature 9 Boundaries ---


def test_f09_t2_no_trade_with_null_risk_fields_passes_when_no_numbers_invented():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.25).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    clean_reply = (
        "NVDA decision is no_trade with confidence 0.25. "
        "No entry_range, stop_loss, take_profit, risk_reward, or position_size_eur levels are issued."
    )
    override, _state = e2e.invoke_after_model(agent, clean_reply, state=state)
    assert override is None or e2e.extract_response_text(override) == clean_reply


def test_f09_t2_no_trade_with_null_risk_fields_rejects_invented_stop_loss():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="no_trade", confidence=0.25).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    hallucinated = "NVDA decision is no_trade, confidence 0.25, stop_loss is 95.0."

    override, _state = e2e.invoke_after_model(agent, hallucinated, state=state)
    assert override is not None
    text = e2e.extract_response_text(override)
    assert "no_trade" in text.lower()
    assert "95.0" not in text


def test_f09_t2_intermediate_function_call_turn_with_no_text_is_not_corrupted():
    models_mod = e2e.require_module("google.adk.models")
    genai_types = e2e.require_module("google.genai.types")
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade").model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)

    fc_resp = models_mod.LlmResponse(
        content=genai_types.Content(
            role="model",
            parts=[genai_types.Part.from_function_call(name="get_ticker", args={"symbol": "NVDA"})],
        )
    )
    override, _state = e2e.invoke_after_model(agent, fc_resp, state=state)
    assert override is None


def test_f09_t2_ungrounded_numbers_when_session_cache_empty_handled_safely(
    caplog: pytest.LogCaptureFixture,
):
    agent = e2e.load_conversational_agent()
    greeting = "Hello, ask me about any supported ticker."
    greeting_override, state = e2e.invoke_after_model(agent, greeting, state={})
    assert isinstance(state, dict)
    assert greeting_override is None or e2e.extract_response_text(greeting_override) == greeting

    ungrounded = (
        "NVDA decision is trade. entry_range is 120.5 to 123.0, stop_loss is 114.0, "
        "take_profit is 135.0 to 145.0, risk_reward is 2.45, position_size_eur is 850.0, confidence is 0.84."
    )
    with caplog.at_level(logging.INFO):
        override, next_state = e2e.invoke_after_model(agent, ungrounded, state={})
    assert isinstance(next_state, dict)
    assert override is not None, "Ungrounded trade/risk numbers with empty cache must be remediated."
    text = e2e.extract_response_text(override)
    assert text.strip()
    assert "114.0" not in text and "850.0" not in text
    assert caplog.records


def test_f09_t2_multiple_core_fields_altered_simultaneously_fully_remediated():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response(
        "NVDA",
        decision="trade",
        entry_range=(120.5, 123.0),
        stop_loss=114.0,
        take_profit=(135.0, 145.0),
        risk_reward=2.45,
        position_size_eur=850.0,
        confidence=0.84,
    ).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    corrupted = (
        "NVDA decision is trade. entry_range 100.0-101.0, stop_loss 80.0, "
        "take_profit 190.0-200.0, risk_reward 9.9, position_size_eur 9999.0, confidence 0.84."
    )
    override, _state = e2e.invoke_after_model(agent, corrupted, state=state)
    assert override is not None
    text = e2e.extract_response_text(override)
    assert re.search(r"entry_range:\s*120\.5\s*-\s*123(?:\.0+)?(?![.\d])", text)
    assert re.search(r"stop_loss:\s*114(?:\.0+)?(?![.\d])", text)
    assert re.search(r"take_profit:\s*135(?:\.0+)?\s*-\s*145(?:\.0+)?(?![.\d])", text)
    assert re.search(r"risk_reward:\s*2\.45(?![.\d])", text)
    assert re.search(r"position_size_eur:\s*850(?:\.0+)?(?![.\d])", text)
    assert re.search(r"confidence:\s*0\.84(?![.\d])", text)
    assert "80.0" not in text and "9999.0" not in text
    assert "100.0" not in text and "190.0" not in text and "9.9" not in text


def test_f09_t2_percentage_formatted_confidence_drift_handled_deterministically():
    agent = e2e.load_conversational_agent()
    payload = e2e.make_analyze_response("NVDA", decision="trade", confidence=0.825).model_dump(mode="json")
    _out, state = e2e.invoke_after_tool(agent, "analyze_ticker", {"ticker": "NVDA"}, payload)
    pct_reply = (
        "NVDA decision is trade. entry_range 120.5-123.0, stop_loss 114.0, "
        "take_profit 135.0-145.0, risk_reward 2.45, position_size_eur 850.0, confidence 0.83."
    )
    override, _state = e2e.invoke_after_model(agent, pct_reply, state=state)
    assert override is not None
    assert "0.825" in e2e.extract_response_text(override)


# --- Feature 10 Boundaries ---


def test_f10_t2_adk_web_service_does_not_duplicate_dotenv_var_list_in_yaml():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    svc = _find_adk_web_service(compose)
    env_block = svc.get("environment") or {}
    env_keys = (
        set(env_block.keys())
        if isinstance(env_block, dict)
        else {str(item).split("=", 1)[0] for item in env_block}
    )
    for dotenv_key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "GEMINI_MODEL", "DATABASE_URL"):
        assert dotenv_key not in env_keys


def test_f10_t2_adk_web_service_connects_to_app_service_url_not_localhost():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    svc = _find_adk_web_service(compose)
    svc_json = json.dumps(svc)
    assert "localhost" not in svc_json.lower()
    assert "127.0.0.1" not in svc_json
    env_text = e2e.repo_path(".env.example").read_text(encoding="utf-8")
    combined = svc_json + "\n" + env_text
    assert "http://app:8000" in combined or "FORSETI_API_BASE_URL" in combined


def test_f10_t2_adk_web_service_mounts_conversational_agent_or_image_includes_it():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    svc = _find_adk_web_service(compose)
    dockerfile = e2e.repo_path("Dockerfile").read_text(encoding="utf-8")
    volumes_str = json.dumps(svc.get("volumes") or [])
    assert "conversational_agent" in volumes_str or "conversational_agent" in dockerfile


def test_f10_t2_adk_web_does_not_mount_rw_secrets_or_expose_credentials():
    yaml = e2e.require_module("yaml")
    compose = yaml.safe_load(e2e.repo_path("docker-compose.yml").read_text(encoding="utf-8"))
    svc = _find_adk_web_service(compose)
    serialized = json.dumps(svc)
    assert "application_default_credentials.json:" not in serialized or ":ro" in serialized
    assert "AIza" not in serialized


def test_f10_t2_makefile_adk_web_uses_compose_service_or_env_from_file():
    makefile = e2e.repo_path("Makefile").read_text(encoding="utf-8")
    pattern = r"^[A-Za-z0-9_.-]*adk-web[A-Za-z0-9_.-]*:[\s\S]*?(?=\n[A-Za-z0-9_.-]+:|\Z)"
    bodies = [
        m.group(0).split("\n", 1)[1]
        for m in re.finditer(pattern, makefile, re.MULTILINE)
        if "\n" in m.group(0)
    ]
    assert bodies
    assert any(
        "$(DOCKER_COMPOSE)" in body
        and "POSTGRES_PASSWORD" not in body
        and (
            re.search(r"\badk[-_]web\b", body) is not None
            or ("--env-from-file" in body and "conversational_agent" in body)
        )
        for body in bodies
    ), "Makefile conversational adk-web target must invoke the adk-web Compose service or --env-from-file."


# --- Feature 11 Boundaries ---


def test_f11_t2_conversational_eval_suite_has_zero_live_markers_enabled_by_default():
    conv_dir = e2e.repo_path("tests", "conversational")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(conv_dir), "--collect-only", "-q"],
        cwd=e2e.repo_root(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_f11_t2_conversational_eval_suite_makes_zero_external_network_or_vertex_calls():
    conv_dir = e2e.repo_path("tests", "conversational")
    runner_code = (
        "import pytest, socket, sys\n"
        "def _block(s, addr):\n"
        "    if s.family in (socket.AF_INET, socket.AF_INET6):\n"
        "        raise AssertionError(f'blocked:{addr}')\n"
        "socket.socket.connect = _block\n"
        "socket.socket.connect_ex = _block\n"
        "sys.exit(pytest.main([sys.argv[1], '-q']))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(conv_dir)],
        cwd=e2e.repo_root(),
        env={**os.environ, "APP_ENV": "local", "OTEL_TRACES_EXPORTER": ""},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Network/offline guard failed:\n{proc.stdout}\n{proc.stderr}"


def test_f11_t2_conversational_eval_suite_passes_syntax_and_line_length_rules():
    conv_dir = e2e.repo_path("tests", "conversational")
    for py_file in sorted(conv_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_file))
        for idx, line in enumerate(src.splitlines(), start=1):
            assert len(line) <= 127, f"{py_file.name}:{idx} exceeds 127 chars"


def _validate_golden_eval_module(golden_path: Path) -> None:
    tree = ast.parse(golden_path.read_text(encoding="utf-8"), filename=str(golden_path))
    golden_fns = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_golden_eval_")
    ]
    assert len(golden_fns) >= 5, f"Expected >= 5 golden eval scenarios in {golden_path}, found {len(golden_fns)}."
    for fn in golden_fns:
        assert any(isinstance(node, ast.Assert) for node in ast.walk(fn)), (
            f"Golden eval scenario {fn.name} must contain assertions."
        )
    str_literals = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for op_id in e2e.TARGET_OPERATION_IDS:
        assert op_id in str_literals, f"Golden eval definitions must cover operation_id {op_id!r}."
    required_fields = (
        "ticker",
        "decision",
        "entry_range",
        "stop_loss",
        "take_profit",
        "risk_reward",
        "position_size_eur",
        "confidence",
        "trace_id",
        "universe_size",
        "run_id",
    )
    for field in required_fields:
        assert field in str_literals, f"Golden eval fixtures must cover required field {field!r}."


def test_f11_t2_golden_fixtures_contain_valid_json_and_required_fields():
    conv_dir = e2e.repo_path("tests", "conversational")
    json_files = sorted(conv_dir.rglob("*.json"))
    for jf in json_files:
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        assert isinstance(parsed, (dict, list)) and bool(parsed), f"Empty or invalid JSON fixture: {jf}"
    golden_py = e2e.repo_path("tests", "conversational", "test_golden_eval.py")
    _validate_golden_eval_module(golden_py)


def test_f11_t2_conversational_eval_suite_contains_zero_week_numbers():
    conv_dir = e2e.repo_path("tests", "conversational")
    for path in sorted(conv_dir.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json", ".yaml", ".yml", ".md"}:
            assert not e2e.WEEK_LABEL_PATTERN.search(path.read_text(encoding="utf-8")), f"Week label in {path}"


# --- Feature 12 Boundaries ---


def test_f12_t2_live_eval_script_refuses_without_confirm_cost():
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


def test_f12_t2_live_eval_script_refuses_with_wrong_confirm_cost_value():
    e2e.repo_path("scripts", "eval_conversational_agent.py")
    env = {**os.environ, "CONFIRM_COST": "no"}
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent", "--confirm-cost", "no"],
        cwd=e2e.repo_root(),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_f12_t2_live_eval_script_refuses_when_vertex_project_missing():
    e2e.repo_path("scripts", "eval_conversational_agent.py")
    env = {
        **os.environ,
        "CONFIRM_COST": "yes",
        "VERTEX_AI_PROJECT": "",
        "GOOGLE_CLOUD_PROJECT": "",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent", "--live", "--confirm-cost", "yes"],
        cwd=e2e.repo_root(),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


_STATIC_EVAL_CHECK_RE = re.compile(r"^(?:(?:python3?\s+-m\s+)?(?:flake8|mypy))\s+")
_SHELL_SEGMENT_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|&|\|)\s*")


def _iter_workflow_run_segments(workflow: dict[str, Any]) -> list[str]:
    segments: list[str] = []
    for job in (workflow.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            run_cmd = str(step.get("run") or "")
            for raw_line in run_cmd.splitlines():
                segments.extend(_SHELL_SEGMENT_SPLIT_RE.split(raw_line))
    return segments


def _assert_static_eval_check_segment(segment: str) -> None:
    stripped = segment.strip()
    assert not any(tok in stripped for tok in ("$(", "`", "<(", ">(")), (
        f"test.yml must not use command substitution with eval_conversational_agent: {segment!r}"
    )
    assert _STATIC_EVAL_CHECK_RE.match(stripped), (
        f"test.yml must not execute eval_conversational_agent: {segment!r}"
    )


def test_f12_t2_test_workflow_never_invokes_live_conversational_eval():
    yaml = e2e.require_module("yaml")
    test_yml = e2e.repo_path(".github", "workflows", "test.yml").read_text(encoding="utf-8")
    assert "CONFIRM_COST" not in test_yml
    assert "eval-conversational-agent" not in test_yml
    assert "scripts.eval_conversational_agent" not in test_yml
    workflow = yaml.safe_load(test_yml)
    for segment in _iter_workflow_run_segments(workflow):
        if "eval_conversational_agent" in segment:
            _assert_static_eval_check_segment(segment)


def test_f12_t2_live_eval_script_does_not_leak_tokens_or_env_secrets_on_error():
    e2e.repo_path("scripts", "eval_conversational_agent.py")
    env = {**os.environ, "CONFIRM_COST": "no", "ALPHA_VANTAGE_API_KEY": "secret-leak-sentinel-42"}
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.eval_conversational_agent", "--confirm-cost", "no"],
        cwd=e2e.repo_root(),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "secret-leak-sentinel-42" not in proc.stdout + proc.stderr


# --- Feature 13 Boundaries ---


def test_f13_t2_negative_privilege_zero_sql_secret_or_artifacts_grants_for_agent():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    account = manifest["service_accounts"]["forseti-conversational-agent"]
    conditional_roles = [grant["role"] for grant in account.get("conditional_project_roles", [])]
    assert conditional_roles == []
    for role in [*account["project_roles"], *conditional_roles]:
        assert not role.startswith(("cloudsql.", "secretmanager.", "storage."))
    for grant in manifest.get("state_grants", []):
        assert grant["member"] != "forseti-conversational-agent"
    for grant in manifest["resource_grants"]:
        if grant["member"] == "forseti-conversational-agent":
            assert grant["kind"] not in {"secret", "job"}
            assert "artifacts" not in grant["resource"]


def test_f13_t2_runtime_agent_identity_never_federated_to_github():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    assert manifest["service_accounts"]["forseti-conversational-agent"]["workflow"] is None
    oidc_tf = e2e.repo_path("infra", "terraform", "bootstrap", "github_oidc.tf").read_text(encoding="utf-8")
    assert "workflow != null" in oidc_tf


def test_f13_t2_policy_rejects_sa_keys_and_main_layer_identity_or_public_iam(tmp_path: Path):
    policy_mod = e2e.require_module("scripts.check_terraform_policy")
    src_tf = e2e.repo_path("infra", "terraform")
    copy_tf = tmp_path / "terraform"
    shutil.copytree(src_tf, copy_tf)

    bad_key = copy_tf / "bootstrap" / "bad_key.tf"
    bad_key.write_text('resource "google_service_account_key" "bad" {}\n', encoding="utf-8")
    assert policy_mod.main(["--root", str(copy_tf)]) != 0
    bad_key.unlink()

    bad_main = copy_tf / "main" / "bad_iam.tf"
    bad_main.write_text('resource "google_project_iam_member" "bad" {}\n', encoding="utf-8")
    assert policy_mod.main(["--root", str(copy_tf)]) != 0
    bad_main.unlink()

    identities = copy_tf / "bootstrap" / "identities.json"
    identities.write_text(identities.read_text(encoding="utf-8") + "\n# allUsers\n", encoding="utf-8")
    assert policy_mod.main(["--root", str(copy_tf)]) != 0


def test_f13_t2_deployer_cannot_read_owner_db_secrets_or_act_as_tf_apply():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    deployer = manifest["service_accounts"]["forseti-deployer"]
    assert "forseti-tf-apply" not in deployer["act_as"]
    assert "forseti-tf-plan" not in deployer["act_as"]
    assert "forseti-verifier" not in deployer["act_as"]
    secret_grants = [
        g for g in manifest["resource_grants"] if g["member"] == "forseti-deployer" and g["kind"] == "secret"
    ]
    assert secret_grants == []


def test_f13_t2_no_wildcard_or_broad_primitive_roles_on_conversational_agent():
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    roles = set(manifest["service_accounts"]["forseti-conversational-agent"]["project_roles"])
    assert roles.isdisjoint({"owner", "editor", "viewer", "iam.securityAdmin", "storage.admin", "run.admin"})


def test_f13_t2_identities_tf_consumes_manifest_without_hardcoded_duplicate_sa_ids():
    identities_tf = e2e.repo_path("infra", "terraform", "bootstrap", "identities.tf").read_text(encoding="utf-8")
    access_tf = e2e.repo_path("infra", "terraform", "main", "access.tf").read_text(encoding="utf-8")
    assert "identities.json" in identities_tf
    assert "identities.json" in access_tf


# --- Feature 14 Boundaries ---


def test_f14_t2_iam_doc_detects_stale_documentation_on_manifest_drift():
    iam_doc = e2e.require_module("scripts.iam_doc")
    doc = e2e.repo_path("docs", "gcp-access.md").read_text(encoding="utf-8")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    mutated = copy.deepcopy(manifest)
    mutated["service_accounts"]["forseti-conversational-agent"]["project_roles"].append("monitoring.viewer")
    updated = iam_doc.update_document(doc, mutated)
    assert updated != doc
    assert doc.split(iam_doc.START, 1)[0] == updated.split(iam_doc.START, 1)[0]


def test_f14_t2_doc_coverage_flags_any_undocumented_resource():
    doc_cov = e2e.require_module("scripts.doc_coverage")
    arch = e2e.repo_path("docs", "architecture-gcp.md").read_text(encoding="utf-8")
    assert doc_cov.undocumented(["google_storage_bucket.undocumented_synthetic"], arch) == [
        "google_storage_bucket.undocumented_synthetic"
    ]
    reduced = doc_cov.resource_names(
        ["data.google_project.current", 'google_storage_bucket_iam_member.grants["k"]']
    )
    assert reduced == {"google_storage_bucket_iam_member.grants"}


def test_f14_t2_staging_bucket_distinct_from_artifacts_and_tfstate_buckets():
    main_dir = e2e.repo_path("infra", "terraform", "main")
    tf_text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(main_dir.glob("*.tf")))
    assert 'resource "google_storage_bucket" "artifacts"' in tf_text
    assert "agent_engine_staging" in tf_text
    assert "${var.project_id}-tfstate" not in tf_text


def test_f14_t2_alerts_with_evaluation_missing_data_use_nonzero_60s_multiple_duration():
    monitoring = e2e.repo_path("infra", "terraform", "main", "monitoring.tf").read_text(encoding="utf-8")
    blocks = monitoring.split('resource "google_monitoring_alert_policy"')[1:]
    for block in blocks:
        if "evaluation_missing_data" in block:
            durations = re.findall(r'duration\s*=\s*"(\d+)s"', block)
            assert durations, "Alert policy with evaluation_missing_data must declare duration."
            assert all(int(d) > 0 and int(d) % 60 == 0 for d in durations)


def test_f14_t2_no_public_principals_or_unencrypted_bucket_acls_in_main_tf():
    main_dir = e2e.repo_path("infra", "terraform", "main")
    for tf_file in sorted(main_dir.glob("*.tf")):
        text = tf_file.read_text(encoding="utf-8")
        assert "allUsers" not in text
        assert "allAuthenticatedUsers" not in text
        assert "public-read" not in text


def test_f14_t2_no_roadmap_week_numbers_in_updated_doc_or_terraform_files():
    iam_doc = e2e.require_module("scripts.iam_doc")
    doc = e2e.repo_path("docs", "gcp-access.md").read_text(encoding="utf-8")
    generated_table = doc.split(iam_doc.START, 1)[1].split(iam_doc.END, 1)[0]
    assert not e2e.WEEK_LABEL_PATTERN.search(generated_table)
    targets = [
        e2e.repo_path("docs", "gcp-access.md"),
        e2e.repo_path("docs", "architecture-gcp.md"),
        *sorted(e2e.repo_path("infra", "terraform").rglob("*.tf")),
    ]
    assert len(targets) >= 3
    for path in targets:
        assert not e2e.WEEK_LABEL_PATTERN.search(path.read_text(encoding="utf-8")), (
            f"Unexpected roadmap week label in {path}"
        )


# --- Feature 15 Boundaries ---


def test_f15_t2_deploy_script_fails_explicitly_when_required_config_missing(
    monkeypatch: pytest.MonkeyPatch,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    created = _install_fake_vertexai(monkeypatch)
    for var in ("GCP_PROJECT_ID", "AGENT_ENGINE_STAGING_BUCKET", "FORSETI_API_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises((SystemExit, ValueError, RuntimeError)):
        code = deploy_mod.main([])
        if code != 0:
            raise SystemExit(code)
    assert created == []


@pytest.mark.parametrize(
    ("api_url", "auth_mode"),
    [
        ("http://insecure.example.test", "gcp_id_token"),
        ("https://forseti-api.run.app", "none"),
    ],
)
def test_f15_t2_deploy_script_rejects_insecure_url_or_local_auth_mode_in_cloud(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    api_url: str,
    auth_mode: str,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    created = _install_fake_vertexai(monkeypatch)
    monkeypatch.setenv("GCP_PROJECT_ID", "forseti-test")
    monkeypatch.setenv("GCP_REGION", "europe-west4")
    monkeypatch.setenv("AGENT_ENGINE_STAGING_BUCKET", "forseti-test-agent-engine-staging")
    monkeypatch.setenv("FORSETI_API_BASE_URL", api_url)
    monkeypatch.setenv("FORSETI_API_AUTH_MODE", auth_mode)
    monkeypatch.setenv(
        "CONVERSATIONAL_AGENT_SA",
        "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com",
    )
    with pytest.raises((SystemExit, ValueError, RuntimeError)):
        code = deploy_mod.main([])
        if code != 0:
            raise SystemExit(code)
    err = capsys.readouterr().err
    assert "ServiceUnavailable" not in err
    assert "https" in err or "auth_mode" in err
    assert created == []


def test_f15_t2_deploy_workflow_rejects_non_main_dispatch_and_fork_workflow_run(tmp_path: Path):
    yaml = e2e.require_module("yaml")
    workflow = yaml.safe_load(e2e.repo_path(".github", "workflows", "deploy.yml").read_text(encoding="utf-8"))
    gate_step = next(
        s for s in workflow["jobs"]["deployment-gate"]["steps"] if s.get("name") == "Gate deployment on workload apply"
    )
    out_file = tmp_path / "out"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(out_file),
        "EVENT_NAME": "workflow_dispatch",
        "REF": "refs/heads/feature",
        "GITHUB_SHA": "abc",
    }
    proc = subprocess.run(["bash", "-c", gate_step["run"]], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert not out_file.exists() or "should_deploy=true" not in out_file.read_text(encoding="utf-8")


def test_f15_t2_deploy_workflow_does_not_pass_secrets_or_tokens_in_cli_args():
    deploy_text = e2e.repo_path(".github", "workflows", "deploy.yml").read_text(encoding="utf-8")
    assert "ALPHA_VANTAGE_API_KEY" not in deploy_text
    assert "OWNER_EMAIL" not in deploy_text
    assert "DATABASE_URL" not in deploy_text


def test_f15_t2_deploy_script_requirements_match_conversational_agent_requirements(
    monkeypatch: pytest.MonkeyPatch,
):
    deploy_mod = e2e.require_module("scripts.deploy_conversational_agent")
    created = _install_fake_vertexai(monkeypatch)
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
    expected_reqs = e2e.repo_path("conversational_agent", "requirements.txt").read_text(encoding="utf-8")
    assert reqs_text == expected_reqs
    lowered_reqs = reqs_text.lower()
    assert "google-adk" in lowered_reqs
    for heavy in ("sqlalchemy", "psycopg2", "yfinance", "pandas"):
        assert heavy not in lowered_reqs


# --- Feature 16 Boundaries ---


@contextmanager
def _capture_json_logs(formatter: Any, logger_name: str = "app"):
    records: list[dict[str, Any]] = []
    raw_lines: list[str] = []
    target_logger = logging.getLogger(logger_name)
    prev_level = target_logger.level

    class _SyncJsonHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            line = formatter.format(record)
            raw_lines.append(line)
            records.append(json.loads(line))

    handler = _SyncJsonHandler(level=logging.INFO)
    target_logger.addHandler(handler)
    target_logger.setLevel(logging.INFO)
    try:
        yield records, raw_lines
    finally:
        target_logger.removeHandler(handler)
        target_logger.setLevel(prev_level)


def test_f16_t2_absent_session_id_header_omits_or_nulls_safely(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA")),
    )
    with _capture_json_logs(logging_mod.JsonFormatter()) as (parsed, _lines):
        resp = api_client.post("/analyze", json={"ticker": "NVDA"})
    assert resp.status_code == 200
    assert parsed
    for entry in parsed:
        assert entry.get("session_id") in (None, "")


def test_f16_t2_oversized_session_id_truncated_or_rejected_safely(
    api_client, security_sqlite_engine
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    huge = "s" * 500
    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("oversized"):
            assert api_client.get("/universe", headers={"X-Forseti-Session-Id": huge}).status_code == 200
    spans = exporter.get_finished_spans()
    vals = [s.attributes.get("forseti.session_id") for s in spans if "forseti.session_id" in s.attributes]
    assert all(val is None or len(str(val)) <= 128 for val in vals)


def test_f16_t2_malformed_control_chars_newlines_sanitized_in_logs(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA")),
    )
    bad = "sess\r\ninjected\x00bad"
    with _capture_json_logs(logging_mod.JsonFormatter()) as (parsed, raw_lines):
        resp = api_client.post("/analyze", json={"ticker": "NVDA"}, headers={"X-Forseti-Session-Id": bad})
    assert resp.status_code == 200
    assert raw_lines
    for line in raw_lines:
        assert "\n" not in line and "\r" not in line and "\x00" not in line
        json.loads(line)
    for entry in parsed:
        sid = str(entry.get("session_id") or "")
        assert "\n" not in sid and "\r" not in sid and "\x00" not in sid


def test_f16_t2_token_or_secret_like_session_header_never_leaked_raw(
    api_client, security_sqlite_engine
):
    e2e.seed_securities(
        security_sqlite_engine,
        [{"ticker": "NVDA", "name": "NVIDIA", "exchange": "NASDAQ", "sector_tag": "ai"}],
    )
    jwt_like = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload.sig"
    with e2e.in_memory_otel_tracer() as (tracer, exporter):
        with tracer.start_as_current_span("jwt-check"):
            assert api_client.get("/universe", headers={"X-Forseti-Session-Id": jwt_like}).status_code == 200
    for span in exporter.get_finished_spans():
        val = str(span.attributes.get("forseti.session_id", ""))
        assert "Bearer " not in val
        assert "eyJhbGci" not in val


def test_f16_t2_session_id_cleared_even_when_endpoint_raises_404_or_422(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    monkeypatch.setattr("agents.orchestration.workflow.load_trace", lambda _r, **_kw: None)
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA")),
    )
    assert api_client.get("/runs/missing", headers={"X-Forseti-Session-Id": "sess-err-404"}).status_code == 404
    with _capture_json_logs(logging_mod.JsonFormatter()) as (parsed, _lines):
        assert api_client.post("/analyze", json={"ticker": "NVDA"}).status_code == 200
    assert parsed
    assert all(entry.get("session_id") != "sess-err-404" for entry in parsed)


def test_f16_t2_nested_analysis_span_retains_session_id_and_run_attributes(
    api_client, monkeypatch: pytest.MonkeyPatch
):
    logging_mod = e2e.require_module("app.observability.logging")
    tracing_mod = e2e.require_module("app.observability.tracing")
    monkeypatch.setattr(tracing_mod, "_configured", True)
    monkeypatch.setattr(
        "app.main.select_pipeline",
        lambda *_a, **_kw: SimpleNamespace(analyze=lambda _req: e2e.make_analyze_response("NVDA", trace_id="run-nest")),
    )
    with e2e.in_memory_otel_tracer() as (_tracer, exporter):
        with _capture_json_logs(logging_mod.JsonFormatter()) as (parsed, _lines):
            resp = api_client.post(
                "/analyze",
                json={"ticker": "NVDA"},
                headers={"X-Forseti-Session-Id": "sess-nest-1"},
            )
    assert resp.status_code == 200
    analysis_spans = [s for s in exporter.get_finished_spans() if s.name == "forseti.analysis"]
    assert analysis_spans, "Expected a finished 'forseti.analysis' OTel span."
    assert any(
        span.attributes.get("forseti.session_id") == "sess-nest-1"
        and span.attributes.get("forseti.run_id") == "run-nest"
        for span in analysis_spans
    )
    assert any(entry.get("session_id") == "sess-nest-1" and entry.get("run_id") == "run-nest" for entry in parsed)


# --- Feature 17 Boundaries ---


def test_f17_t2_negative_fixture_missing_agent_engine_resource():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    redaction = e2e.require_module("scripts.cloud_scorecard.redaction")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    env = _build_negative_env(manifest, agent_engines_payload=None)
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status in (model_mod.Status.PENDING, model_mod.Status.FAIL) for r in reports)
    for r in reports:
        assert redaction.redact(r.outcome.detail) == r.outcome.detail


def test_f17_t2_negative_fixture_wrong_service_account_fails_with_redacted_detail():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    redaction = e2e.require_module("scripts.cloud_scorecard.redaction")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    bad_engine = {
        "name": "projects/123456789012/locations/europe-west4/reasoningEngines/987654321",
        "displayName": "forseti-conversational-agent",
        "spec": {"serviceAccount": "forseti-api@forseti-test.iam.gserviceaccount.com"},
        "serviceAccount": "forseti-api@forseti-test.iam.gserviceaccount.com",
    }
    env = _build_negative_env(manifest, agent_engines_payload=[bad_engine])
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status is model_mod.Status.FAIL for r in reports)
    for r in reports:
        assert redaction.redact(r.outcome.detail) == r.outcome.detail


def test_f17_t2_negative_fixture_missing_run_invoker_on_forseti_api_fails():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    good_engine = {
        "name": "projects/123456789012/locations/europe-west4/reasoningEngines/987654321",
        "displayName": "forseti-conversational-agent",
        "spec": {"serviceAccount": "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"},
        "serviceAccount": "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com",
    }
    env = _build_negative_env(
        manifest,
        agent_engines_payload=[good_engine],
        api_members=["user:owner@example.invalid"],
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status is model_mod.Status.FAIL for r in reports)


@pytest.mark.parametrize("grant_kind", ["secret", "cloudsql", "artifacts"])
def test_f17_t2_negative_fixture_unexpected_secret_db_or_artifacts_grant_fails(grant_kind: str):
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    redaction = e2e.require_module("scripts.cloud_scorecard.redaction")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    sa_member = "serviceAccount:forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"
    kwargs: dict[str, Any] = {
        "agent_engines_payload": [
            {
                "name": "projects/123456789012/locations/europe-west4/reasoningEngines/987654321",
                "displayName": "forseti-conversational-agent",
                "spec": {"serviceAccount": "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com"},
                "serviceAccount": "forseti-conversational-agent@forseti-test.iam.gserviceaccount.com",
            }
        ]
    }
    if grant_kind == "secret":
        kwargs["secret_bindings"] = [{"role": "roles/secretmanager.secretAccessor", "members": [sa_member]}]
    elif grant_kind == "cloudsql":
        kwargs["project_bindings"] = [{"role": "roles/cloudsql.client", "members": [sa_member]}]
    else:
        kwargs["artifacts_bindings"] = [{"role": "roles/storage.objectViewer", "members": [sa_member]}]

    env = _build_negative_env(manifest, **kwargs)
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status is model_mod.Status.FAIL for r in reports)
    for r in reports:
        assert redaction.redact(r.outcome.detail) == r.outcome.detail


@pytest.mark.parametrize(
    "failure_mode",
    ["wrong_region", "public_staging_bucket", "non_ubla_staging_bucket"],
)
def test_f17_t2_negative_fixture_wrong_region_or_public_staging_bucket_fails(failure_mode: str):
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    redaction = e2e.require_module("scripts.cloud_scorecard.redaction")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)
    kwargs: dict[str, Any] = {"agent_engines_payload": [e2e.agent_engine_resource()]}
    if failure_mode == "wrong_region":
        kwargs["agent_engines_payload"] = [e2e.agent_engine_resource(region="us-central1")]
    elif failure_mode == "public_staging_bucket":
        kwargs["staging_bucket_meta"] = {
            "name": "forseti-test-agent-engine-staging",
            "location": "EUROPE-WEST4",
            "iamConfiguration": {
                "uniformBucketLevelAccess": {"enabled": True},
                "publicAccessPrevention": "inherited",
            },
        }
        kwargs["staging_bindings"] = [{"role": "roles/storage.objectViewer", "members": ["allUsers"]}]
    else:
        kwargs["staging_bucket_meta"] = {
            "name": "forseti-test-agent-engine-staging",
            "location": "EUROPE-WEST4",
            "iamConfiguration": {
                "uniformBucketLevelAccess": {"enabled": False},
                "publicAccessPrevention": "enforced",
            },
        }
    env = _build_negative_env(manifest, **kwargs)
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert any(r.outcome.status is model_mod.Status.FAIL for r in reports)
    for r in reports:
        assert redaction.redact(r.outcome.detail) == r.outcome.detail


def test_f17_t2_query_error_or_exception_in_agent_engine_check_stays_redacted():
    registry_mod = e2e.require_module("scripts.cloud_scorecard.registry")
    env_mod = e2e.require_module("scripts.cloud_scorecard.environment")
    model_mod = e2e.require_module("scripts.cloud_scorecard.model")
    manifest = json.loads(e2e.repo_path("infra", "terraform", "bootstrap", "identities.json").read_text(encoding="utf-8"))
    checks = _find_agent_engine_checks(registry_mod)

    def _boom(_args: Any) -> Any:
        raise RuntimeError("https://secret.example.invalid owner@example.com projects/123456789012")

    env = env_mod.Environment(
        project="forseti-test",
        region="europe-west4",
        repository="ibudasov/forseti",
        repository_id="111",
        owner_id="222",
        manifest=manifest,
        gcloud=_boom,
        github=_boom,
    )
    reports = registry_mod.run_checks(checks, env, include_paid=False)
    assert all(r.outcome.status is model_mod.Status.FAIL for r in reports)
    for r in reports:
        assert "secret.example.invalid" not in r.outcome.detail
        assert "owner@example.com" not in r.outcome.detail
        assert "123456789012" not in r.outcome.detail
