import asyncio
import json
import logging
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags, TraceState
import pytest

from app import main as app_main
from app.observability import tracing
from app.observability.events import log_analysis_completed
from app.observability.logging import JsonFormatter
from app.observability.tracing import (
    ACTOR_REF_HEADER,
    ACTOR_REF_SPAN_ATTRIBUTE,
    CALLER_CHANNEL_HEADER,
    CALLER_CHANNEL_SPAN_ATTRIBUTE,
    SESSION_ID_HEADER,
    SESSION_ID_SPAN_ATTRIBUTE,
    SessionContextMiddleware,
    analysis_span,
    extract_actor_ref_from_headers,
    extract_caller_channel_from_headers,
    extract_session_id_from_headers,
    get_actor_ref,
    get_caller_channel,
    get_session_id,
    reset_actor_ref,
    reset_caller_channel,
    reset_session_id,
    set_actor_ref,
    set_analysis_span_attributes,
    set_caller_channel,
    set_session_id,
    validate_actor_ref,
    validate_caller_channel,
    validate_session_id,
)
from app.schemas.analyze import AnalysisTrace, AnalyzeResponse, TraceStep


def test_json_formatter_includes_structured_fields_and_current_trace(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    record = logging.makeLogRecord(
        {
            "name": "app.api",
            "level": logging.INFO,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "analysis_completed",
            "args": (),
            "run_id": "run-123",
            "ticker": "NVDA",
        }
    )
    span = NonRecordingSpan(
        SpanContext(
            trace_id=0x123,
            span_id=0x456,
            is_remote=True,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
            trace_state=TraceState(),
        )
    )

    with trace.use_span(span):
        payload = json.loads(JsonFormatter().format(record))

    assert payload["severity"] == "INFO"
    assert payload["message"] == "analysis_completed"
    assert payload["logger"] == "app.api"
    assert payload["run_id"] == "run-123"
    assert payload["ticker"] == "NVDA"
    assert payload["logging.googleapis.com/trace"] == (
        "projects/test-project/traces/00000000000000000000000000000123"
    )
    assert payload["logging.googleapis.com/spanId"] == "0000000000000456"


def test_configure_tracing_is_a_noop_without_exporter(monkeypatch):
    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    monkeypatch.setattr(tracing, "_configured", False)

    assert tracing.configure_tracing() is False
    assert tracing._configured is False


def test_analysis_completed_uses_persisted_trace_cost_and_agent_latency(caplog):
    trace = AnalysisTrace(
        run_id="run-cost",
        trace_id="a" * 32,
        ticker="NVDA",
        total_latency_ms=150,
        token_usage={"total_token_count": 8},
        estimated_cost_usd=0.2500006,
        cost_status="priced",
        pricing_version="catalog-v1",
        steps=[
            TraceStep(
                sequence=1,
                agent_name="technical_analyst",
                status="completed",
                latency_ms=50,
            ),
            TraceStep(
                sequence=2,
                agent_name="technical_analyst",
                status="completed",
                latency_ms=25,
            ),
        ],
    )
    response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.7,
        reasons=[],
        warnings=[],
        engine_version="test",
        trace_id="run-cost",
        trace=trace,
    )

    with caplog.at_level(logging.INFO, logger="app.observability.events"):
        log_analysis_completed(
            response,
            pipeline="agentic",
            agent_modes={"fundamental": "enforced", "technical": "enforced", "critic": "off"},
        )

    completed = next(record for record in caplog.records if record.event == "analysis_completed")
    assert completed.cost_usd == 0.250001
    assert completed.cost_status == "priced"
    assert completed.pricing_version == "catalog-v1"
    assert completed.total_latency_ms == 150
    assert completed.agent_latency_ms == {"technical_analyst": 75}
    assert completed.token_usage == {"total_token_count": 8}


@pytest.mark.parametrize(
    "valid_id",
    [
        "sess-alpha_01",
        "sess-42",
        "state_sess:99",
        "user:sess_1.2-3-bad-x-1",
        "550e8400-e29b-41d4-a716-446655440000",
        "1234567890123456789",
        "0123456789abcdef" * 4,
        "a" * 128,
    ],
)
def test_validate_session_id_accepts_safe_opaque_ids(valid_id):
    assert validate_session_id(valid_id) == valid_id


@pytest.mark.parametrize(
    "invalid_id",
    [
        None,
        123,
        "",
        "   ",
        " sess-1",
        "sess-1 ",
        "sess 1",
        "sess\t1",
        "sess-1\n",
        "sess-1\r\nX-Evil: 1",
        "sess\x001",
        "a" * 129,
        "https://evil.example/sess",
        "../etc/passwd",
        "..",
        "---",
        ":::",
        "alice@example.com",
        "eyJ.secret-id-token-do-not-log.sig",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln",
        "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0",
        "eyJfoo.bar",
        "eyJfoo.",
        "eyjhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "eyjhbGciOiJub25lIn0.eyJzdWIiOiIxIn0",
        "EYJHBgciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "Bearer secret",
        "bearer:abc",
        "token:xyz",
        "secret_123",
        "api_key:xyz",
        "id_token:abc",
        "AIzaSy12345678",
        "ya29.token123",
        "sk-proj-secret123",
        "sk-1234567890abcdef1234",
        "ghp_1234567890abcdef",
        "AKIAIOSFODNN7EXAMPLE",
        "sess-é",
    ],
)
def test_validate_session_id_rejects_malformed_and_secret_values(invalid_id):
    assert validate_session_id(invalid_id) is None


def test_extract_session_id_from_headers_handles_case_duplicates_and_non_ascii():
    assert extract_session_id_from_headers([(b"x-forseti-session-id", b"sess-alpha_01")]) == "sess-alpha_01"
    assert extract_session_id_from_headers([(b"X-FORSETI-SESSION-ID", b"sess-42")]) == "sess-42"
    assert extract_session_id_from_headers([(b"authorization", b"Bearer secret")]) is None
    assert (
        extract_session_id_from_headers(
            [
                (b"x-forseti-session-id", b"sess-1"),
                (b"X-Forseti-Session-Id", b"sess-2"),
            ]
        )
        is None
    )
    assert extract_session_id_from_headers([(b"x-forseti-session-id", b"sess-\xe9")]) is None


def test_json_formatter_emits_and_resets_session_id():
    record = logging.makeLogRecord(
        {
            "name": "app.api",
            "level": logging.INFO,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "analysis_completed",
            "args": (),
            "run_id": "run-123",
            "ticker": "NVDA",
        }
    )

    token = set_session_id("sess-alpha_01")
    try:
        payload = json.loads(JsonFormatter().format(record))
        assert payload["session_id"] == "sess-alpha_01"
    finally:
        reset_session_id(token)

    after_reset = json.loads(JsonFormatter().format(record))
    assert "session_id" not in after_reset


def test_json_formatter_rejects_unsafe_explicit_session_id():
    unsafe_record = logging.makeLogRecord(
        {
            "name": "app.api",
            "level": logging.INFO,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "event",
            "args": (),
            "session_id": "Bearer super-secret-token",
        }
    )
    token = set_session_id("sess-alpha_01")
    try:
        payload = json.loads(JsonFormatter().format(unsafe_record))
    finally:
        reset_session_id(token)

    assert "session_id" not in payload
    assert "super-secret-token" not in json.dumps(payload)


def test_analysis_span_and_attributes_propagate_session_id(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_configured", True)
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))

    response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.7,
        reasons=[],
        warnings=[],
        engine_version="test",
        trace_id="run-span-1",
    )

    token = set_session_id("sess-span_99")
    try:
        with analysis_span() as span:
            assert span is not None
            set_analysis_span_attributes(
                response=response,
                pipeline="linear",
                fundamental_mode="off",
                technical_mode="off",
                critic_mode="off",
            )
    finally:
        reset_session_id(token)

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "forseti.analysis"
    assert spans[0].attributes[SESSION_ID_SPAN_ATTRIBUTE] == "sess-span_99"
    assert spans[0].attributes["forseti.run_id"] == "run-span-1"


def test_fastapi_app_propagates_session_id_to_server_span_and_logs(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    observed_logs: list[str] = []
    endpoint_logger = logging.getLogger("tests.test_observability.endpoint")
    original_livez = app_main.livez

    def _logged_livez():
        rec = endpoint_logger.makeRecord(
            endpoint_logger.name,
            logging.INFO,
            __file__,
            0,
            "livez_checked",
            (),
            None,
        )
        observed_logs.append(JsonFormatter().format(rec))
        return original_livez()

    monkeypatch.setattr(app_main, "livez", _logged_livez)
    for route in app_main.app.routes:
        if getattr(route, "path", None) in {"/livez", "/live"}:
            monkeypatch.setattr(route, "endpoint", _logged_livez)
            if getattr(route, "dependant", None) is not None:
                monkeypatch.setattr(route.dependant, "call", _logged_livez)

    FastAPIInstrumentor.instrument_app(
        app_main.app,
        tracer_provider=provider,
        exclude_spans=["receive", "send"],
    )
    app_main.app.middleware_stack = None
    try:
        client = TestClient(app_main.app)
        resp = client.get(
            "/livez",
            headers={
                SESSION_ID_HEADER: "sess-alpha_01",
                "Authorization": "Bearer top-secret-jwt-value",
            },
        )
        assert resp.status_code == 200

        bad_resp = client.get(
            "/livez",
            headers={SESSION_ID_HEADER: "eyJ.secret-id-token-do-not-log.sig"},
        )
        assert bad_resp.status_code == 200
    finally:
        FastAPIInstrumentor.uninstrument_app(app_main.app)
        app_main.app.middleware_stack = None

    assert get_session_id() is None
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert spans[0].attributes[SESSION_ID_SPAN_ATTRIBUTE] == "sess-alpha_01"
    assert SESSION_ID_SPAN_ATTRIBUTE not in spans[1].attributes

    first_log = json.loads(observed_logs[0])
    second_log = json.loads(observed_logs[1])
    assert first_log["session_id"] == "sess-alpha_01"
    assert "session_id" not in second_log
    serialized = json.dumps(observed_logs) + json.dumps([dict(s.attributes) for s in spans])
    assert "top-secret-jwt-value" not in serialized
    assert "secret-id-token-do-not-log" not in serialized


def test_analyze_endpoint_propagates_session_id_to_analysis_span_and_event_log(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_configured", True)
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))

    fake_response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.65,
        reasons=["Steady trend"],
        warnings=[],
        engine_version="test",
        trace_id="run-analyze-1",
    )
    fake_pipeline = SimpleNamespace(analyze=lambda request: fake_response.model_copy(deep=True))
    monkeypatch.setattr(app_main, "select_pipeline", lambda *args, **kwargs: fake_pipeline)
    app_main.app.dependency_overrides[app_main.get_analysis_engine] = lambda: object()

    formatted_events: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            formatted_events.append(JsonFormatter().format(record))

    events_logger = logging.getLogger("app.observability.events")
    capture_handler = _CaptureHandler()
    events_logger.addHandler(capture_handler)
    original_level = events_logger.level
    events_logger.setLevel(logging.INFO)

    FastAPIInstrumentor.instrument_app(
        app_main.app,
        tracer_provider=provider,
        exclude_spans=["receive", "send"],
    )
    app_main.app.middleware_stack = None
    try:
        client = TestClient(app_main.app)
        resp = client.post(
            "/analyze",
            json={"ticker": "NVDA"},
            headers={SESSION_ID_HEADER: "sess-analyze_7"},
        )
        assert resp.status_code == 200
    finally:
        FastAPIInstrumentor.uninstrument_app(app_main.app)
        app_main.app.middleware_stack = None
        events_logger.removeHandler(capture_handler)
        events_logger.setLevel(original_level)
        app_main.app.dependency_overrides.clear()

    spans = exporter.get_finished_spans()
    analysis_spans = [span for span in spans if span.name == "forseti.analysis"]
    server_spans = [span for span in spans if span.name != "forseti.analysis"]
    assert len(analysis_spans) == 1
    assert len(server_spans) == 1
    assert analysis_spans[0].attributes[SESSION_ID_SPAN_ATTRIBUTE] == "sess-analyze_7"
    assert server_spans[0].attributes[SESSION_ID_SPAN_ATTRIBUTE] == "sess-analyze_7"

    completed_logs = [
        json.loads(entry)
        for entry in formatted_events
        if json.loads(entry).get("event") == "analysis_completed"
    ]
    assert len(completed_logs) == 1
    assert completed_logs[0]["session_id"] == "sess-analyze_7"
    assert get_session_id() is None


def test_session_context_middleware_resets_on_exception_and_drops_raw_asgi_bad_headers():
    mini_app = FastAPI()
    mini_app.add_middleware(SessionContextMiddleware)

    @mini_app.get("/boom")
    def _boom():
        assert get_session_id() == "sess-boom-1"
        raise RuntimeError("boom")

    client = TestClient(mini_app, raise_server_exceptions=False)
    res = client.get("/boom", headers={SESSION_ID_HEADER: "sess-boom-1"})
    assert res.status_code == 500
    assert get_session_id() is None

    seen_in_inner: list[tuple[str, str | None]] = []

    async def _inner(scope, receive, send):
        seen_in_inner.append((scope["type"], get_session_id()))

    middleware = SessionContextMiddleware(_inner)

    async def _noop_receive():
        return {"type": "http.request"}

    async def _noop_send(_message):
        return None

    async def _exercise():
        await middleware({"type": "lifespan"}, _noop_receive, _noop_send)
        await middleware(
            {"type": "http", "headers": [(b"x-forseti-session-id", b"sess\r\nX-Injected: 1")]},
            _noop_receive,
            _noop_send,
        )
        await middleware(
            {"type": "http", "headers": [(b"x-forseti-session-id", b"sess\x001")]},
            _noop_receive,
            _noop_send,
        )
        await middleware(
            {
                "type": "http",
                "headers": [
                    (b"x-forseti-session-id", b"sess-1"),
                    (b"x-forseti-session-id", b"sess-2"),
                ],
            },
            _noop_receive,
            _noop_send,
        )
        await middleware(
            {
                "type": "http",
                "headers": [(b"x-forseti-session-id", b"eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0")],
            },
            _noop_receive,
            _noop_send,
        )
        await middleware(
            {
                "type": "http",
                "headers": [(b"x-forseti-session-id", b"eyjhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig")],
            },
            _noop_receive,
            _noop_send,
        )

    asyncio.run(_exercise())
    assert seen_in_inner == [
        ("lifespan", None),
        ("http", None),
        ("http", None),
        ("http", None),
        ("http", None),
        ("http", None),
    ]
    assert get_session_id() is None


@pytest.mark.parametrize(
    "valid_channel",
    [
        "a",
        "adk_agent_engine",
        "gemini_enterprise",
        "cli-tool.v1",
        "0channel",
        "a" * 64,
    ],
)
def test_validate_caller_channel_accepts_safe_slugs(valid_channel):
    assert validate_caller_channel(valid_channel) == valid_channel


@pytest.mark.parametrize(
    "invalid_channel",
    [
        None,
        123,
        "",
        " ",
        "gemini_enterprise ",
        " gemini_enterprise",
        "Gemini_Enterprise",
        "-leading-dash",
        ".leading-dot",
        "_leading_underscore",
        "chan:1",
        "chan/1",
        "alice@example.com",
        "a" * 65,
        "chan\n",
        "chan\r\nX-Evil: 1",
        "chan\x001",
        "eyjhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
        "bearer:abc",
        "token.xyz",
        "secret_123",
        "sk-1234567890abcdef1234",
        "ghp_1234567890abcdef",
    ],
)
def test_validate_caller_channel_rejects_unsafe_values(invalid_channel):
    assert validate_caller_channel(invalid_channel) is None


@pytest.mark.parametrize(
    "valid_actor",
    [
        "actor_0123456789abcdef01234567",
        "actor-1:sub.2",
        "a" * 128,
    ],
)
def test_validate_actor_ref_accepts_safe_opaque_refs(valid_actor):
    assert validate_actor_ref(valid_actor) == valid_actor


@pytest.mark.parametrize(
    "invalid_actor",
    [
        None,
        123,
        "",
        "   ",
        "actor 1",
        "actor\n1",
        "actor\x001",
        "a" * 129,
        "---",
        ":::",
        "alice@example.com",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln",
        "Bearer secret",
        "token:xyz",
        "secret_123",
        "AIzaSy12345678",
        "sk-proj-secret123",
    ],
)
def test_validate_actor_ref_rejects_pii_and_secret_values(invalid_actor):
    assert validate_actor_ref(invalid_actor) is None


def test_extract_caller_channel_and_actor_ref_from_headers():
    assert (
        extract_caller_channel_from_headers([(b"x-forseti-caller-channel", b"gemini_enterprise")])
        == "gemini_enterprise"
    )
    assert (
        extract_caller_channel_from_headers(
            [
                (b"x-forseti-caller-channel", b"gemini_enterprise"),
                (b"X-Forseti-Caller-Channel", b"adk_agent_engine"),
            ]
        )
        is None
    )
    assert extract_caller_channel_from_headers([(b"x-forseti-caller-channel", b"BadChannel")]) is None

    assert (
        extract_actor_ref_from_headers([(b"X-FORSETI-ACTOR-REF", b"actor_0123456789abcdef01234567")])
        == "actor_0123456789abcdef01234567"
    )
    assert (
        extract_actor_ref_from_headers(
            [
                (b"x-forseti-actor-ref", b"actor_1"),
                (b"x-forseti-actor-ref", b"actor_2"),
            ]
        )
        is None
    )
    assert extract_actor_ref_from_headers([(b"x-forseti-actor-ref", b"alice@example.com")]) is None


def test_json_formatter_emits_and_validates_caller_channel_and_actor_ref():
    record = logging.makeLogRecord(
        {
            "name": "app.api",
            "level": logging.INFO,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "analysis_completed",
            "args": (),
            "run_id": "run-corr-1",
            "ticker": "NVDA",
        }
    )
    chan_token = set_caller_channel("gemini_enterprise")
    actor_token = set_actor_ref("actor_0123456789abcdef01234567")
    try:
        payload = json.loads(JsonFormatter().format(record))
        assert payload["caller_channel"] == "gemini_enterprise"
        assert payload["actor_ref"] == "actor_0123456789abcdef01234567"
    finally:
        reset_actor_ref(actor_token)
        reset_caller_channel(chan_token)

    after_reset = json.loads(JsonFormatter().format(record))
    assert "caller_channel" not in after_reset
    assert "actor_ref" not in after_reset

    unsafe_record = logging.makeLogRecord(
        {
            "name": "app.api",
            "level": logging.INFO,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "event",
            "args": (),
            "caller_channel": "Bearer leaked",
            "actor_ref": "alice@example.com",
        }
    )
    chan_token = set_caller_channel("gemini_enterprise")
    actor_token = set_actor_ref("actor_0123456789abcdef01234567")
    try:
        unsafe_payload = json.loads(JsonFormatter().format(unsafe_record))
    finally:
        reset_actor_ref(actor_token)
        reset_caller_channel(chan_token)

    assert "caller_channel" not in unsafe_payload
    assert "actor_ref" not in unsafe_payload
    assert "alice@example.com" not in json.dumps(unsafe_payload)
    assert "leaked" not in json.dumps(unsafe_payload)


def test_analyze_endpoint_propagates_all_correlation_headers_and_resets_on_exception(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_configured", True)
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))

    fake_response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.65,
        reasons=["Steady trend"],
        warnings=[],
        engine_version="test",
        trace_id="run-corr-2",
    )
    fake_pipeline = SimpleNamespace(analyze=lambda request: fake_response.model_copy(deep=True))
    monkeypatch.setattr(app_main, "select_pipeline", lambda *args, **kwargs: fake_pipeline)
    app_main.app.dependency_overrides[app_main.get_analysis_engine] = lambda: object()

    formatted_events: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            formatted_events.append(JsonFormatter().format(record))

    events_logger = logging.getLogger("app.observability.events")
    capture_handler = _CaptureHandler()
    events_logger.addHandler(capture_handler)
    original_level = events_logger.level
    events_logger.setLevel(logging.INFO)

    FastAPIInstrumentor.instrument_app(
        app_main.app,
        tracer_provider=provider,
        exclude_spans=["receive", "send"],
    )
    app_main.app.middleware_stack = None
    try:
        client = TestClient(app_main.app)
        resp = client.post(
            "/analyze",
            json={"ticker": "NVDA"},
            headers={
                SESSION_ID_HEADER: "sess-corr-7",
                CALLER_CHANNEL_HEADER: "gemini_enterprise",
                ACTOR_REF_HEADER: "actor_0123456789abcdef01234567",
            },
        )
        assert resp.status_code == 200
    finally:
        FastAPIInstrumentor.uninstrument_app(app_main.app)
        app_main.app.middleware_stack = None
        events_logger.removeHandler(capture_handler)
        events_logger.setLevel(original_level)
        app_main.app.dependency_overrides.clear()

    spans = exporter.get_finished_spans()
    analysis_spans = [span for span in spans if span.name == "forseti.analysis"]
    server_spans = [span for span in spans if span.name != "forseti.analysis"]
    assert analysis_spans[0].attributes[SESSION_ID_SPAN_ATTRIBUTE] == "sess-corr-7"
    assert analysis_spans[0].attributes[CALLER_CHANNEL_SPAN_ATTRIBUTE] == "gemini_enterprise"
    assert analysis_spans[0].attributes[ACTOR_REF_SPAN_ATTRIBUTE] == "actor_0123456789abcdef01234567"
    assert server_spans[0].attributes[CALLER_CHANNEL_SPAN_ATTRIBUTE] == "gemini_enterprise"
    assert server_spans[0].attributes[ACTOR_REF_SPAN_ATTRIBUTE] == "actor_0123456789abcdef01234567"

    completed_logs = [
        json.loads(entry)
        for entry in formatted_events
        if json.loads(entry).get("event") == "analysis_completed"
    ]
    assert len(completed_logs) == 1
    assert completed_logs[0]["session_id"] == "sess-corr-7"
    assert completed_logs[0]["caller_channel"] == "gemini_enterprise"
    assert completed_logs[0]["actor_ref"] == "actor_0123456789abcdef01234567"

    mini_app = FastAPI()
    mini_app.add_middleware(SessionContextMiddleware)

    @mini_app.get("/boom")
    def _boom():
        assert get_session_id() == "sess-boom-2"
        assert get_caller_channel() == "adk_agent_engine"
        assert get_actor_ref() == "actor_fedcba9876543210fedcba98"
        raise RuntimeError("boom")

    boom_client = TestClient(mini_app, raise_server_exceptions=False)
    boom_res = boom_client.get(
        "/boom",
        headers={
            SESSION_ID_HEADER: "sess-boom-2",
            CALLER_CHANNEL_HEADER: "adk_agent_engine",
            ACTOR_REF_HEADER: "actor_fedcba9876543210fedcba98",
        },
    )
    assert boom_res.status_code == 500
    assert get_session_id() is None
    assert get_caller_channel() is None
    assert get_actor_ref() is None


def test_json_formatter_preserves_redacted_exception_and_extended_extra_fields():
    formatter = JsonFormatter()
    test_logger = logging.getLogger("tests.test_observability.exc")
    records: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Capture()
    test_logger.addHandler(handler)
    test_logger.setLevel(logging.INFO)
    try:
        try:
            raise RuntimeError("failed calling https://api.example.com with Authorization: Bearer super-secret-token")
        except RuntimeError:
            test_logger.exception(
                "screening_failed",
                extra={
                    "trace_id": "trace-xyz",
                    "mode": "agentic",
                    "universe_size": 68,
                    "analyzed_count": 67,
                    "failed_count": 1,
                    "duration_ms": 420.5,
                    "warnings": ["stale_price_data"],
                    "action": "redact",
                    "categories": ["secrets"],
                    "issue_count": 2,
                    "field_counts": {"summary": 1},
                },
            )
    finally:
        test_logger.removeHandler(handler)

    assert len(records) == 1
    payload = json.loads(formatter.format(records[0]))
    assert "exception" in payload
    assert "RuntimeError" in payload["exception"]
    assert "https://api.example.com" not in payload["exception"]
    assert "super-secret-token" not in payload["exception"]
    assert payload["trace_id"] == "trace-xyz"
    assert payload["mode"] == "agentic"
    assert payload["universe_size"] == 68
    assert payload["analyzed_count"] == 67
    assert payload["failed_count"] == 1
    assert payload["duration_ms"] == 420.5
    assert payload["warnings"] == ["stale_price_data"]
    assert payload["action"] == "redact"
    assert payload["categories"] == ["secrets"]
    assert payload["issue_count"] == 2
    assert payload["field_counts"] == {"summary": 1}


def test_events_emits_synthesizer_downgrade_and_warns_on_degraded_step(caplog):
    from app.schemas.memo import SynthesizerEffect

    trace = AnalysisTrace(
        run_id="run-synth-down",
        trace_id="b" * 32,
        ticker="NVDA",
        total_latency_ms=90,
        synthesizer_effect=SynthesizerEffect(
            contract="typed",
            prompt_version="decision-synthesizer.v1",
            fallback_used=False,
            baseline_decision="trade",
            proposed_decision="watchlist",
            final_decision="watchlist",
            decision_changed=True,
            downgrade_reason_codes=["cross_domain_tension"],
            memo_hash="a" * 64,
        ),
        steps=[
            TraceStep(
                sequence=1,
                agent_name="decision_synthesizer",
                status="degraded",
                output={"reason": "provider_timeout"},
                latency_ms=40,
            ),
        ],
    )
    response = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.65,
        reasons=[],
        warnings=[],
        engine_version="test",
        trace_id="run-synth-down",
        trace=trace,
    )

    with caplog.at_level(logging.INFO, logger="app.observability.events"):
        log_analysis_completed(
            response,
            pipeline="agentic",
            agent_modes={"fundamental": "enforced", "technical": "enforced", "critic": "enforced"},
        )

    downgraded = [r for r in caplog.records if getattr(r, "event", None) == "agent_downgraded"]
    assert [getattr(r, "agent", None) for r in downgraded] == ["decision_synthesizer"]

    degraded = [r for r in caplog.records if getattr(r, "event", None) == "agent_degraded"]
    assert len(degraded) == 1
    assert degraded[0].levelno == logging.WARNING


def test_sqlalchemy_engine_fallback_emits_spans_without_error_logs(monkeypatch, caplog):
    import sqlalchemy as sa

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", lambda name: provider.get_tracer(name))
    monkeypatch.setattr(tracing, "_configured", True)
    monkeypatch.setattr(tracing, "_sqlalchemy_engine_fallback", False)
    monkeypatch.setattr(tracing, "_instrumented_engines", set())

    with caplog.at_level(logging.ERROR):
        tracing._instrument_sqlalchemy_globally()

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert tracing._sqlalchemy_engine_fallback is True

    engine = sa.create_engine("sqlite:///:memory:")
    try:
        assert tracing.instrument_sqlalchemy_engine(engine) is True
        assert tracing.instrument_sqlalchemy_engine(engine) is False
        with engine.connect() as connection:
            assert connection.execute(sa.text("SELECT 1")).scalar() == 1
    finally:
        engine.dispose()

    spans = exporter.get_finished_spans()
    assert any("SELECT" in span.name for span in spans)
