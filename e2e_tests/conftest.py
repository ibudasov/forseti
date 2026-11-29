"""Shared offline fixtures and opaque-box helpers for E2E tests."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import date, datetime, timezone
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import socket
import sys
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import urlsplit

import pytest

EXPECTED_OPERATION_PAIRS: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("post", "/analyze", "analyze_ticker"),
        ("get", "/ticker/{symbol}", "get_ticker"),
        ("get", "/ticker/{symbol}/evidence", "get_ticker_evidence"),
        ("get", "/runs/{run_id}", "get_run"),
        ("get", "/screening", "run_screening"),
        ("get", "/universe", "list_universe"),
    }
)
TARGET_OPERATION_IDS: frozenset[str] = frozenset(op for _, _, op in EXPECTED_OPERATION_PAIRS)
EXCLUDED_APP_PATHS: frozenset[str] = frozenset(
    {"/", "/health", "/healthz", "/live", "/livez", "/diagnostics/universe"}
)
FORBIDDEN_AGENT_IMPORTS: frozenset[str] = frozenset(
    {
        "app",
        "agents",
        "sqlalchemy",
        "psycopg2",
        "yfinance",
        "pandas",
        "alembic",
        "sqlmodel",
        "exchange_calendars",
        "pgvector",
    }
)
WEEK_LABEL_PATTERN: re.Pattern[str] = re.compile(
    r"\b(?:" + "we" + "ek" + r"\s*[0-9]+|w[0-9]+)\b",
    re.IGNORECASE,
)


def require_module(dotted_name: str) -> Any:
    """Import a contract module lazily or fail with a clear diagnostic."""
    try:
        return importlib.import_module(dotted_name)
    except ModuleNotFoundError as exc:
        pytest.fail(f"Required contract module '{dotted_name}' is not implemented yet: {exc}")


def repo_root() -> Path:
    """Resolve repository root via FORSETI_REPO_ROOT or filesystem parents."""
    override = os.environ.get("FORSETI_REPO_ROOT")
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[1]


def repo_path(*parts: str) -> Path:
    """Return an existing repository path or fail with mount diagnostic."""
    target = repo_root().joinpath(*parts)
    if not target.exists():
        pytest.fail(
            f"Missing required path '{target}'. Ensure deliverables exist or repo files are mounted."
        )
    return target


def validate_test_database_url(url: str) -> str:
    """Reject database URLs that do not target a disposable *_test database."""
    db_name = urlsplit(url).path.lstrip("/").split("?")[0]
    if not db_name.endswith("_test"):
        raise ValueError(f"Refusing non-test database '{db_name}'; expected '*_test' suffix.")
    return url


@pytest.fixture(autouse=True)
def block_live_network(monkeypatch: pytest.MonkeyPatch):
    """Block all non-local TCP/UDP socket connections and reset cached settings."""
    def _reject_connect(sock: socket.socket, address: Any) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise AssertionError(f"Live network calls are forbidden in E2E tests (attempted {address!r}).")

    monkeypatch.setattr(socket.socket, "connect", _reject_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject_connect)
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "")
    _clear_settings_cache()
    try:
        yield
    finally:
        _clear_settings_cache()


def _clear_settings_cache() -> None:
    try:
        settings_mod = importlib.import_module("app.settings")
        settings_mod.get_settings.cache_clear()
    except ModuleNotFoundError:
        pass


def build_sqlite_security_engine() -> Any:
    """Create an in-memory SQLite engine containing the Security table."""
    sa = require_module("sqlalchemy")
    sa_pool = require_module("sqlalchemy.pool")
    models = require_module("app.db.models")
    engine = sa.create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=sa_pool.StaticPool,
    )
    models.Security.__table__.create(engine)
    return engine


def seed_securities(engine: Any, items: list[dict[str, Any]]) -> None:
    """Insert Security rows into the given SQLite or Postgres engine."""
    sqlmodel = require_module("sqlmodel")
    models = require_module("app.db.models")
    with sqlmodel.Session(engine) as session:
        for item in items:
            payload = dict(item)
            if isinstance(payload.get("sector_tag"), str):
                payload["sector_tag"] = models.SectorTag(payload["sector_tag"])
            session.add(models.Security(**payload))
        session.commit()


@pytest.fixture
def security_sqlite_engine():
    engine = build_sqlite_security_engine()
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def api_client(security_sqlite_engine):
    testclient_mod = require_module("fastapi.testclient")
    main_mod = require_module("app.main")
    main_mod.app.dependency_overrides[main_mod.get_analysis_engine] = lambda: security_sqlite_engine
    try:
        with testclient_mod.TestClient(main_mod.app) as client:
            yield client
    finally:
        main_mod.app.dependency_overrides.clear()


def load_conversational_agent(*, reload_modules: bool = False) -> Any:
    """Load conversational_agent.agent.root_agent lazily, optionally reloading env config."""
    if reload_modules:
        for name in [
            key for key in list(sys.modules)
            if key == "conversational_agent" or key.startswith("conversational_agent.")
        ]:
            sys.modules.pop(name, None)
    agent_mod = require_module("conversational_agent.agent")
    for builder_name in ("build_root_agent", "create_root_agent", "build_agent"):
        builder = getattr(agent_mod, builder_name, None)
        if callable(builder) and reload_modules:
            return builder()
    agent = getattr(agent_mod, "root_agent", None)
    if agent is None:
        pytest.fail("conversational_agent.agent.root_agent must be defined and non-None.")
    return agent


def extract_openapi_toolset(agent: Any) -> Any:
    """Locate the ADK OpenAPIToolset attached to root_agent.tools."""
    tools = getattr(agent, "tools", None) or []
    for item in tools:
        if type(item).__name__ == "OpenAPIToolset" or (
            hasattr(item, "get_tools") and (hasattr(item, "header_provider") or hasattr(item, "_header_provider"))
        ):
            return item
    pytest.fail("root_agent.tools does not contain an ADK OpenAPIToolset instance.")


def collect_tools_by_name(agent: Any) -> dict[str, Any]:
    """Resolve all ADK tools exposed by root_agent into a name->tool mapping."""
    resolved: dict[str, Any] = {}
    for item in getattr(agent, "tools", None) or []:
        if hasattr(item, "get_tools"):
            for sub_tool in asyncio.run(item.get_tools()):
                resolved[sub_tool.name] = sub_tool
        elif hasattr(item, "name"):
            resolved[item.name] = item
    return resolved


def invoke_header_provider(toolset: Any, context: Any) -> dict[str, str]:
    """Invoke the OpenAPIToolset header_provider with a ReadonlyContext-like object."""
    provider = getattr(toolset, "header_provider", None) or getattr(toolset, "_header_provider", None)
    if not callable(provider):
        pytest.fail("OpenAPIToolset must configure header_provider.")
    headers = provider(context)
    return dict(headers or {})


def make_analyze_response(
    ticker: str = "NVDA",
    *,
    decision: str = "trade",
    trace_id: str = "run-123",
    entry_range: tuple[float, float] | None = (120.5, 123.0),
    stop_loss: float | None = 114.0,
    take_profit: tuple[float, float] | None = (135.0, 145.0),
    risk_reward: float | None = 2.45,
    position_size_eur: float | None = 850.0,
    confidence: float = 0.84,
    include_trace: bool = False,
) -> Any:
    """Build a schema-valid AnalyzeResponse instance."""
    schemas = require_module("app.schemas.analyze")
    trace = make_analysis_trace(run_id=trace_id, ticker=ticker, decision=decision) if include_trace else None
    if decision == "no_trade":
        entry_range = None
        stop_loss = None
        take_profit = None
        risk_reward = None
        position_size_eur = None
    return schemas.AnalyzeResponse(
        ticker=ticker,
        decision=decision,
        entry_range=entry_range,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward=risk_reward,
        position_size_eur=position_size_eur,
        confidence=confidence,
        reasons=[f"{decision} deterministic summary for {ticker}"],
        warnings=[],
        engine_version="v1.rules.0",
        created_at=datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc),
        trace_id=trace_id,
        trace=trace,
    )


def make_analysis_trace(
    *,
    run_id: str = "run-123",
    ticker: str = "NVDA",
    decision: str = "trade",
) -> Any:
    """Build a schema-valid AnalysisTrace instance."""
    schemas = require_module("app.schemas.analyze")
    return schemas.AnalysisTrace(
        run_id=run_id,
        trace_id="a" * 32,
        ticker=ticker,
        as_of_date=date(2026, 9, 1),
        steps=[
            schemas.TraceStep(
                sequence=1,
                agent_name="deterministic_pipeline",
                status="completed",
                latency_ms=12.5,
                output={"decision": decision},
            )
        ],
        final_decision=decision,
        total_latency_ms=42.0,
        token_usage={"total_token_count": 100},
        estimated_cost_usd=0.0012,
        cost_status="priced",
        pricing_version="catalog-v1",
    )


def make_ticker_profile(ticker: str = "NVDA") -> Any:
    """Build a schema-valid TickerProfileResponse instance."""
    ticker_schemas = require_module("app.schemas.ticker")
    return ticker_schemas.TickerProfileResponse(
        ticker=ticker,
        name="NVIDIA Corp",
        exchange="NASDAQ",
        sector_tag="ai",
        currency="USD",
        is_active=True,
        latest_price_bar=ticker_schemas.PriceBarSnapshot(
            bar_date=date(2026, 9, 1),
            open=120.0,
            high=124.0,
            low=119.0,
            close=122.5,
            volume=1500000,
        ),
        price_bars_stored=220,
        data_freshness=ticker_schemas.DataFreshness(
            latest_price_bar_date=date(2026, 9, 1),
            price_data_age_days=1,
            stale_threshold_days=5,
            is_price_data_stale=False,
        ),
        warnings=[],
    )


def make_screening_response(items: list[dict[str, Any]] | None = None) -> Any:
    """Build a schema-valid ScreeningResponse instance."""
    screening_schemas = require_module("app.schemas.screening")
    rows = [
        screening_schemas.ScreeningItem(**item)
        for item in (
            items
            or [
                {
                    "ticker": "NVDA",
                    "sector_tag": "ai",
                    "status": "ok",
                    "decision": "trade",
                    "entry_range": (120.5, 123.0),
                    "stop_loss": 114.0,
                    "take_profit": (135.0, 145.0),
                    "risk_reward": 2.45,
                    "position_size_eur": 850.0,
                    "confidence": 0.84,
                }
            ]
        )
    ]
    return screening_schemas.ScreeningResponse(
        generated_at=datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc),
        engine_version="v1.rules.0",
        universe_size=len(rows),
        analyzed_count=len(rows),
        failed_count=0,
        trade_count=sum(1 for item in rows if item.decision == "trade"),
        watchlist_count=sum(1 for item in rows if item.decision == "watchlist"),
        no_trade_count=sum(1 for item in rows if item.decision == "no_trade"),
        items=rows,
    )


@contextmanager
def intercept_http_calls(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[Any], tuple[int, Any, dict[str, str]] | tuple[int, Any]],
):
    """Intercept outbound httpx and requests HTTP calls in-process without sockets."""
    httpx = require_module("httpx")
    requests = require_module("requests")
    try:
        testclient_cls: type[Any] | None = importlib.import_module("starlette.testclient").TestClient
    except Exception:
        testclient_cls = None
    orig_sync_send = httpx.Client.send
    recorded: list[SimpleNamespace] = []

    def _normalize_result(result: Any) -> tuple[int, Any, dict[str, str]]:
        if len(result) == 2:
            return int(result[0]), result[1], {}
        return int(result[0]), result[1], dict(result[2])

    def _to_httpx_response(request: Any, status: int, body: Any, headers: dict[str, str]) -> Any:
        content = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else str(body).encode("utf-8")
        merged_headers = {"content-type": "application/json", **headers}
        return httpx.Response(status_code=status, content=content, headers=merged_headers, request=request)

    def _sync_httpx_send(self: Any, request: Any, **kwargs: Any) -> Any:
        if testclient_cls is not None and isinstance(self, testclient_cls):
            return orig_sync_send(self, request, **kwargs)
        raw_body = request.content.decode("utf-8") if request.content else None
        req_obj = SimpleNamespace(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers),
            body=raw_body,
        )
        recorded.append(req_obj)
        status, body, headers = _normalize_result(handler(req_obj))
        return _to_httpx_response(request, status, body, headers)

    async def _async_httpx_send(self: Any, request: Any, **_kwargs: Any) -> Any:
        return _sync_httpx_send(self, request)

    def _requests_request(self: Any, method: str, url: str, **kwargs: Any) -> Any:
        params = kwargs.get("params")
        full_url = str(httpx.URL(url, params=params)) if params else url
        payload = kwargs.get("json")
        raw_body = json.dumps(payload) if payload is not None else kwargs.get("data")
        req_obj = SimpleNamespace(
            method=method.upper(),
            url=full_url,
            headers=dict(kwargs.get("headers") or {}),
            body=raw_body,
        )
        recorded.append(req_obj)
        status, body, headers = _normalize_result(handler(req_obj))
        resp = requests.Response()
        resp.status_code = status
        resp.url = full_url
        resp.headers.update({"content-type": "application/json", **headers})
        encoded = json.dumps(body).encode("utf-8") if isinstance(body, (dict, list)) else str(body).encode("utf-8")
        resp._content = encoded
        return resp

    monkeypatch.setattr(httpx.Client, "send", _sync_httpx_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", _async_httpx_send)
    monkeypatch.setattr(requests.Session, "request", _requests_request)
    yield recorded


@contextmanager
def route_http_to_fastapi(monkeypatch: pytest.MonkeyPatch, client: Any):
    """Route outbound httpx/requests calls directly to a FastAPI TestClient."""
    def _dispatch(req: Any) -> tuple[int, Any, dict[str, str]]:
        parsed = urlsplit(req.url)
        path_with_query = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        kwargs: dict[str, Any] = {"headers": req.headers}
        if req.body:
            try:
                kwargs["json"] = json.loads(req.body)
            except (TypeError, ValueError):
                kwargs["content"] = req.body
        resp = client.request(req.method, path_with_query, **kwargs)
        try:
            body: Any = resp.json()
        except Exception:
            body = resp.text
        return resp.status_code, body, dict(resp.headers)

    with intercept_http_calls(monkeypatch, _dispatch) as recorded:
        yield recorded


def make_scripted_llm(scripted_turns: list[Any], model_name: str = "gemini-2.5-flash") -> Any:
    """Create a deterministic offline BaseLlm subclass yielding scripted turns."""
    base_llm_mod = require_module("google.adk.models.base_llm")
    models_mod = require_module("google.adk.models")
    genai_types = require_module("google.genai.types")
    pydantic_mod = require_module("pydantic")

    class _ScriptedLlm(base_llm_mod.BaseLlm):
        model: str = model_name
        turns: list[Any] = pydantic_mod.Field(default_factory=list)
        requests: list[Any] = pydantic_mod.Field(default_factory=list)
        _cursor: int = pydantic_mod.PrivateAttr(default=0)

        async def generate_content_async(self, llm_request: Any, stream: bool = False):
            self.requests.append(llm_request)
            if self._cursor >= len(self.turns):
                raise AssertionError(f"ScriptedLlm exhausted after {len(self.turns)} turns.")
            step = self.turns[self._cursor]
            self._cursor += 1
            if isinstance(step, str):
                parts = [genai_types.Part(text=step)]
            elif isinstance(step, list):
                parts = [
                    genai_types.Part.from_function_call(name=name, args=args)
                    for name, args in step
                ]
            else:
                yield step
                return
            yield models_mod.LlmResponse(content=genai_types.Content(role="model", parts=parts))

    return _ScriptedLlm(turns=list(scripted_turns))


def _new_invocation_context(agent: Any, *, session_id: str = "sess-e2e", state: dict[str, Any] | None = None) -> Any:
    sessions_mod = require_module("google.adk.sessions")
    inv_mod = require_module("google.adk.agents.invocation_context")
    session_service = sessions_mod.InMemorySessionService()
    session = asyncio.run(
        session_service.create_session(
            app_name="forseti_e2e",
            user_id="e2e_user",
            session_id=session_id,
            state=dict(state or {}),
        )
    )
    kwargs: dict[str, Any] = {
        "session_service": session_service,
        "invocation_id": f"inv-{session_id}",
        "agent": agent,
        "session": session,
    }
    sig = inspect.signature(inv_mod.InvocationContext)
    if "run_config" in sig.parameters:
        agents_mod = require_module("google.adk.agents")
        run_cfg = getattr(agents_mod, "RunConfig", None)
        if run_cfg is not None:
            kwargs["run_config"] = run_cfg()
    return inv_mod.InvocationContext(**kwargs)


def build_readonly_context(agent: Any, *, session_id: str = "sess-e2e", state: dict[str, Any] | None = None) -> Any:
    """Build a real ADK ReadonlyContext backed by InMemorySessionService."""
    ro_mod = require_module("google.adk.agents.readonly_context")
    inv_ctx = _new_invocation_context(agent, session_id=session_id, state=state)
    return ro_mod.ReadonlyContext(inv_ctx)


def build_callback_context(agent: Any, *, session_id: str = "sess-e2e", state: dict[str, Any] | None = None) -> Any:
    """Build a real ADK CallbackContext backed by InMemorySessionService."""
    cb_mod = require_module("google.adk.agents.callback_context")
    inv_ctx = _new_invocation_context(agent, session_id=session_id, state=state)
    return cb_mod.CallbackContext(inv_ctx)


def build_tool_context(agent: Any, *, session_id: str = "sess-e2e", state: dict[str, Any] | None = None) -> Any:
    """Build a real ADK ToolContext backed by InMemorySessionService."""
    tool_ctx_mod = require_module("google.adk.tools.tool_context")
    inv_ctx = _new_invocation_context(agent, session_id=session_id, state=state)
    return tool_ctx_mod.ToolContext(inv_ctx, function_call_id="call-e2e-1")


def _normalize_callbacks(callback_attr: Any) -> list[Callable[..., Any]]:
    if callback_attr is None:
        return []
    if isinstance(callback_attr, (list, tuple)):
        return list(callback_attr)
    return [callback_attr]


def _state_to_dict(state: Any) -> dict[str, Any]:
    if state is None:
        return {}
    if hasattr(state, "to_dict"):
        return dict(state.to_dict())
    return dict(state)


def invoke_after_tool(
    agent: Any,
    tool_name: str,
    args: dict[str, Any],
    tool_response: Any,
    *,
    state: dict[str, Any] | None = None,
    session_id: str = "sess-e2e",
) -> tuple[Any, dict[str, Any]]:
    """Execute root_agent.after_tool_callback(s) against a real ToolContext."""
    callbacks = _normalize_callbacks(getattr(agent, "after_tool_callback", None))
    if not callbacks:
        pytest.fail("root_agent.after_tool_callback must be configured.")
    ctx = build_tool_context(agent, session_id=session_id, state=state)
    tool_stub = SimpleNamespace(name=tool_name)
    current_response = tool_response
    for cb in callbacks:
        result = cb(tool_stub, args, ctx, current_response)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        if result is not None:
            current_response = result
    return current_response, _state_to_dict(ctx.state)


def invoke_after_model(
    agent: Any,
    llm_response_or_text: Any,
    *,
    state: dict[str, Any] | None = None,
    session_id: str = "sess-e2e",
) -> tuple[Any, dict[str, Any]]:
    """Execute root_agent.after_model_callback(s) against a real CallbackContext."""
    models_mod = require_module("google.adk.models")
    genai_types = require_module("google.genai.types")
    callbacks = _normalize_callbacks(getattr(agent, "after_model_callback", None))
    if not callbacks:
        pytest.fail("root_agent.after_model_callback must be configured.")
    ctx = build_callback_context(agent, session_id=session_id, state=state)
    if isinstance(llm_response_or_text, str):
        current_resp = models_mod.LlmResponse(
            content=genai_types.Content(role="model", parts=[genai_types.Part(text=llm_response_or_text)])
        )
    else:
        current_resp = llm_response_or_text
    override = None
    for cb in callbacks:
        result = cb(ctx, current_resp)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        if result is not None:
            override = result
            current_resp = result
    return override, _state_to_dict(ctx.state)


def extract_response_text(llm_response: Any) -> str:
    """Join all text parts from an ADK LlmResponse or Event."""
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) or []
    return "\n".join(part.text for part in parts if getattr(part, "text", None))


def run_agent_turns(
    agent: Any,
    user_messages: list[str],
    scripted_turns: list[Any],
    *,
    session_id: str = "sess-e2e-runner",
    initial_state: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, Any], list[Any]]:
    """Run multi-turn conversation through ADK Runner with a scripted BaseLlm."""
    runners_mod = require_module("google.adk.runners")
    sessions_mod = require_module("google.adk.sessions")
    genai_types = require_module("google.genai.types")

    scripted_llm = make_scripted_llm(scripted_turns)
    patched_agent = agent.model_copy(update={"model": scripted_llm})
    session_service = sessions_mod.InMemorySessionService()
    asyncio.run(
        session_service.create_session(
            app_name="forseti_e2e",
            user_id="e2e_user",
            session_id=session_id,
            state=dict(initial_state or {}),
        )
    )
    runner = runners_mod.Runner(
        app_name="forseti_e2e",
        agent=patched_agent,
        session_service=session_service,
    )
    outputs: list[str] = []
    for msg in user_messages:
        events = list(
            runner.run(
                user_id="e2e_user",
                session_id=session_id,
                new_message=genai_types.Content(role="user", parts=[genai_types.Part(text=msg)]),
            )
        )
        turn_texts = [extract_response_text(ev) for ev in events if extract_response_text(ev)]
        outputs.append(turn_texts[-1] if turn_texts else "")

    final_session = asyncio.run(
        session_service.get_session(app_name="forseti_e2e", user_id="e2e_user", session_id=session_id)
    )
    final_state = _state_to_dict(final_session.state) if final_session is not None else {}
    return outputs, final_state, scripted_llm.requests


def run_adk_tool(
    agent: Any,
    tool_name: str,
    args: dict[str, Any],
    *,
    session_id: str = "sess-e2e-tool",
    state: dict[str, Any] | None = None,
) -> Any:
    """Invoke a named OpenAPIToolset RestApiTool via ADK ToolContext."""
    tools = collect_tools_by_name(agent)
    if tool_name not in tools:
        pytest.fail(f"Expected ADK tool '{tool_name}', found {sorted(tools)}.")
    ctx = build_tool_context(agent, session_id=session_id, state=state)
    return asyncio.run(tools[tool_name].run_async(args=args, tool_context=ctx))


@contextmanager
def in_memory_otel_tracer():
    """Install an in-memory OTel TracerProvider for offline trace assertions."""
    otel_trace = require_module("opentelemetry.trace")
    otel_sdk = require_module("opentelemetry.sdk.trace")
    otel_export = require_module("opentelemetry.sdk.trace.export")
    in_mem_mod = require_module("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    otel_prop = require_module("opentelemetry.propagate")
    comp_mod = require_module("opentelemetry.propagators.composite")
    w3c_mod = require_module("opentelemetry.trace.propagation.tracecontext")
    gcp_prop_mod = require_module("opentelemetry.propagators.cloud_trace_propagator")

    exporter = in_mem_mod.InMemorySpanExporter()
    provider = otel_sdk.TracerProvider()
    provider.add_span_processor(otel_export.SimpleSpanProcessor(exporter))
    previous_provider = getattr(otel_trace, "_TRACER_PROVIDER", None)
    previous_prop = otel_prop.get_global_textmap()
    otel_trace._TRACER_PROVIDER = provider
    otel_prop.set_global_textmap(
        comp_mod.CompositePropagator(
            [gcp_prop_mod.CloudTraceFormatPropagator(), w3c_mod.TraceContextTextMapPropagator()]
        )
    )
    try:
        yield provider.get_tracer("e2e_test"), exporter
    finally:
        otel_trace._TRACER_PROVIDER = previous_provider
        otel_prop.set_global_textmap(previous_prop)
        provider.shutdown()


def agent_engine_resource(
    *,
    region: str = "europe-west4",
    sa_name: str = "forseti-conversational-agent",
) -> dict[str, Any]:
    """Return a synthetic Vertex AI Agent Engine resource payload."""
    email = f"{sa_name}@forseti-test.iam.gserviceaccount.com"
    return {
        "name": f"projects/123456789012/locations/{region}/reasoningEngines/987654321",
        "displayName": "forseti-conversational-agent",
        "spec": {"serviceAccount": email},
        "serviceAccount": email,
    }


BASELINE_NON_AGENT_ENGINE_CHECK_IDS: frozenset[str] = frozenset(
    {"gcp4.runtime", "exit.stable-private-agents"}
)
AGENT_ENGINE_CHECK_TOKENS: tuple[str, ...] = (
    "agent engine",
    "conversational",
    "reasoning engine",
    "reasoningengine",
)


def find_agent_engine_checks(registry_mod: Any) -> list[Any]:
    """Discover Agent Engine / conversational agent checks in scorecard registry."""
    checks = []
    for check in registry_mod.ALL_CHECKS:
        if check.identifier in BASELINE_NON_AGENT_ENGINE_CHECK_IDS:
            continue
        normalized = (
            f"{check.identifier} {check.group} {check.description}"
            .lower()
            .replace("-", " ")
            .replace("_", " ")
        )
        if any(tok in normalized for tok in AGENT_ENGINE_CHECK_TOKENS):
            checks.append(check)
    assert checks, "Expected Agent Engine checks in scripts.cloud_scorecard.registry.ALL_CHECKS."
    return checks


def _make_gcloud_stub(
    prefix_routes: dict[tuple[str, ...], Any],
    artifacts_bindings: list[dict[str, Any]] | None,
    staging_bindings: list[dict[str, Any]] | None,
    agent_engines_payload: Any,
) -> Callable[[list[str] | tuple[str, ...]], Any]:
    def _gcloud(args: list[str] | tuple[str, ...]) -> Any:
        joined = " ".join(args)
        for prefix, response in prefix_routes.items():
            if tuple(args[:len(prefix)]) == prefix:
                return response
        if tuple(args[:3]) == ("storage", "buckets", "get-iam-policy"):
            bindings = (artifacts_bindings or []) if "artifacts" in joined else (staging_bindings or [])
            return {"bindings": bindings}
        if any(k in joined for k in ("reasoning-engines", "agent-engines", "reasoningEngines", "aiplatform")):
            return agent_engines_payload
        if "list" in args or tuple(args[:2]) == ("logging", "read"):
            return []
        return {}

    return _gcloud


_UNSET: Any = object()


def build_scorecard_env(
    manifest: dict[str, Any],
    *,
    agent_engines_payload: Any = None,
    api_members: list[str] | None = None,
    project_bindings: list[dict[str, Any]] | None = None,
    project_policy: Any = _UNSET,
    secret_bindings: list[dict[str, Any]] | None = None,
    artifacts_bindings: list[dict[str, Any]] | None = None,
    staging_bindings: list[dict[str, Any]] | None = None,
    staging_bucket_meta: Any = _UNSET,
) -> Any:
    """Build an offline cloud_scorecard.Environment backed by recorded JSON fixtures."""
    env_mod = require_module("scripts.cloud_scorecard.environment")
    default_api = [
        "user:owner@example.invalid",
        "serviceAccount:forseti-deployer@forseti-test.iam.gserviceaccount.com",
        "serviceAccount:forseti-verifier@forseti-test.iam.gserviceaccount.com",
        "serviceAccount:forseti-conversational-agent@forseti-test.iam.gserviceaccount.com",
    ]
    default_staging = {
        "name": "forseti-test-agent-engine-staging",
        "location": "EUROPE-WEST4",
        "iamConfiguration": {
            "uniformBucketLevelAccess": {"enabled": True},
            "publicAccessPrevention": "enforced",
        },
        "versioning": {"enabled": True},
        "lifecycle": {
            "rule": [
                {
                    "action": {"type": "Delete"},
                    "condition": {
                        "numNewerVersions": 3,
                        "daysSinceNoncurrentTime": 30,
                        "withState": "ARCHIVED",
                    },
                }
            ]
        },
    }
    resolved_project_policy = (
        {"bindings": project_bindings or []} if project_policy is _UNSET else project_policy
    )
    resolved_staging_meta = (
        default_staging if staging_bucket_meta is _UNSET else staging_bucket_meta
    )
    prefix_routes: dict[tuple[str, ...], Any] = {
        ("run", "services", "get-iam-policy"): {
            "bindings": [{"role": "roles/run.invoker", "members": api_members or default_api}]
        },
        ("run", "services", "list"): [
            {"metadata": {"name": "forseti-api"}, "name": "forseti-api"},
        ],
        ("projects", "get-iam-policy"): resolved_project_policy,
        ("secrets", "list"): [
            {"name": f"projects/forseti-test/secrets/{secret_name}"}
            for secret_name in sorted({
                grant["resource"]
                for grant in manifest.get("resource_grants", [])
                if grant.get("kind") == "secret"
            })
        ],
        ("secrets", "get-iam-policy"): {"bindings": secret_bindings or []},
        ("storage", "buckets", "list"): [
            {"name": "forseti-test-artifacts"},
            {"name": "forseti-test-agent-engine-staging"},
        ],
        ("storage", "buckets", "describe"): resolved_staging_meta,
        ("iam", "service-accounts"): [
            {"email": f"{name}@forseti-test.iam.gserviceaccount.com"}
            for name in manifest.get("service_accounts", {})
        ],
    }
    gcloud_stub = _make_gcloud_stub(
        prefix_routes,
        artifacts_bindings,
        staging_bindings,
        agent_engines_payload,
    )
    vertex_ai_payload = (
        {"reasoningEngines": list(agent_engines_payload)}
        if isinstance(agent_engines_payload, list)
        else agent_engines_payload
    )
    return env_mod.Environment(
        project="forseti-test",
        region="europe-west4",
        repository="ibudasov/forseti",
        repository_id="111",
        owner_id="222",
        manifest=manifest,
        gcloud=gcloud_stub,
        github=lambda _args: {},
        vertex_ai=lambda _args: vertex_ai_payload,
    )


@contextmanager
def capture_json_logs(formatter: Any, logger_name: str = "app"):
    """Capture structured JSON logs synchronously while contextvars and spans are active."""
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


def install_fake_vertexai(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Install an offline vertexai.agent_engines stub patching sys.modules and deploy_conversational_agent."""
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
