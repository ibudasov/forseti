"""High-level integration tests for Forseti API endpoints."""

from datetime import datetime

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session
from sqlmodel import select

from agents.config import AGENTIC_PIPELINE_MODE, LINEAR_PIPELINE_MODE, AgentWorkflowConfig, load_agent_config
from agents.orchestration.workflow import AgenticAnalysisWorkflow
from app.db.models import PriceBar, Recommendation, Security
from app.main import app
from app.main import get_analysis_engine
from app.main import get_pipeline_override_allowed
from app.schemas.analyze import AnalysisTrace, AnalyzeResponse
from app.schemas.critique import CriticEffect, CriticVersionStamp
from app.settings import Settings
from tests.fixtures.golden.loader import load_golden_case


@pytest.fixture
def client():
    """Provide a test client for the FastAPI application."""
    return TestClient(app)


@pytest.fixture
def db_client(db_engine):
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


class TestRootEndpoint:
    """Integration tests for the root endpoint."""

    def test_read_root_returns_welcome_message(self, client):
        """Test that GET / returns a welcome message with 200 status."""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"message": "Welcome to Forseti API!"}

    def test_read_root_response_content_type(self, client):
        """Test that GET / returns JSON content type."""
        response = client.get("/")
        assert response.headers["content-type"] == "application/json"

    def test_read_root_has_message_key(self, client):
        """Test that GET / response contains the 'message' key."""
        response = client.get("/")
        data = response.json()
        assert "message" in data
        assert isinstance(data["message"], str)
        assert len(data["message"]) > 0


class TestAnalyzeEndpoint:
    def test_post_analyze_happy_path_persists_recommendation(self, db_client, db_engine):
        security = Security(
            ticker="NVDA",
            name="NVIDIA Corporation",
            exchange="NASDAQ",
            sector_tag="ai",
        )
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            session.add_all(
                [
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-01",
                        open="100.0000",
                        high="103.0000",
                        low="99.0000",
                        close="100.0000",
                        volume=1_000_000,
                    ),
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-02",
                        open="101.0000",
                        high="104.0000",
                        low="100.0000",
                        close="102.5000",
                        volume=1_100_000,
                    ),
                ]
            )
            session.commit()

        response = db_client.post(
            "/analyze",
            json={
                "ticker": " nvda ",
                "account_size_eur": 10000,
                "risk_percentage": 0.01,
                "max_position_size_eur": 500,
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["ticker"] == "NVDA"
        assert body["decision"] in ("trade", "watchlist", "no_trade")
        assert body["engine_version"] == "v1.rules.1"
        assert body["trace_id"]
        assert "confidence" in body
        assert "reasons" in body
        assert "warnings" in body

    def test_post_analyze_returns_422_for_empty_ticker(self, db_client):
        response = db_client.post("/analyze", json={"ticker": "   "})
        assert response.status_code == 422

    def test_post_analyze_returns_422_for_url_like_ticker(self, db_client):
        response = db_client.post("/analyze", json={"ticker": "https://broker.example/NVDA"})
        assert response.status_code == 422

    def test_post_analyze_response_shape_for_watchlist(self, db_client, db_engine):
        security = Security(
            ticker="AMD",
            name="Advanced Micro Devices",
            exchange="NASDAQ",
            sector_tag="ai",
        )
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            session.add(
                PriceBar(
                    security_id=security.id,
                    bar_date="2026-02-01",
                    open="95.0000",
                    high="96.0000",
                    low="94.0000",
                    close="95.2000",
                    volume=900_000,
                )
            )
            session.commit()

        response = db_client.post("/analyze", json={"ticker": "AMD"})
        assert response.status_code == 200
        body = response.json()
        for field in (
            "ticker",
            "decision",
            "time_stop_at",
            "entry_range",
            "stop_loss",
            "take_profit",
            "risk_reward",
            "position_size_eur",
            "confidence",
            "reasons",
            "warnings",
            "engine_version",
            "created_at",
            "trace_id",
        ):
            assert field in body
        assert body["decision"] == "watchlist"
        assert body["time_stop_at"] is None
        assert body["warnings"] == ["insufficient_price_data"]
        assert "account_size_eur" not in body


class TestGoldenCaseEndToEnd:
    def test_post_analyze_clear_trade_matches_expected_and_persists_recommendation(self, db_client, db_engine):
        case = load_golden_case("clear_trade")
        with Session(db_engine) as session:
            case.seed(session)

        response = db_client.post(
            "/analyze",
            json={"ticker": case.ticker, "as_of_date": case.today.isoformat()},
        )

        assert response.status_code == 200
        body = response.json()
        case.assert_matches(AnalyzeResponse(**body))

        with Session(db_engine) as session:
            recommendation = session.exec(select(Recommendation)).one()

        assert recommendation.decision == case.expected["decision"]
        assert recommendation.engine_version == case.expected["engine_version"]


class TestPipelineOverride:
    @staticmethod
    def _config(mode: str) -> AgentWorkflowConfig:
        return AgentWorkflowConfig(
            pipeline_mode=mode,
            model_name="test-model",
            temperature=0.2,
            timeout_seconds=30.0,
            max_retries=1,
        )

    @staticmethod
    def _seed_security(db_engine):
        security = Security(
            ticker="NVDA",
            name="NVIDIA Corporation",
            exchange="NASDAQ",
            sector_tag="ai",
        )
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            session.add_all(
                [
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-01",
                        open="100.0000",
                        high="103.0000",
                        low="99.0000",
                        close="100.0000",
                        volume=1_000_000,
                    ),
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-02",
                        open="101.0000",
                        high="104.0000",
                        low="100.0000",
                        close="102.5000",
                        volume=1_100_000,
                    ),
                ]
            )
            session.commit()

    @staticmethod
    def _response(*, warnings=None, trace=None) -> AnalyzeResponse:
        return AnalyzeResponse(
            ticker="NVDA",
            decision="trade",
            confidence=0.8,
            reasons=["ok"],
            warnings=warnings or [],
            engine_version="v1.rules.0",
            trace_id="trace-123",
            created_at=datetime(2026, 1, 1, 12, 0, 0),
            entry_range=(10.0, 11.0),
            stop_loss=9.0,
            take_profit=(12.0, 13.0),
            risk_reward=2.0,
            position_size_eur=100.0,
            trace=trace,
        )

    @staticmethod
    def _critic_effect() -> CriticEffect:
        return CriticEffect(
            mode="shadow",
            accepted=True,
            status="completed",
            verdict="reject",
            reason_codes=["critic_reject_applied"],
            objection_counts={"unsupported_claim": 1},
            deterministic_objection_ids=[],
            model_objection_ids=["model:1"],
            baseline_decision="watchlist",
            proposed_decision="no_trade",
            final_decision="no_trade",
            decision_changed=True,
            baseline_confidence=0.8,
            applied_confidence_penalty=0.1,
            final_confidence=0.7,
            revisions_requested=0,
            revisions_performed=0,
            versions=CriticVersionStamp(
                request_schema_version="1.0",
                critique_schema_version="1.0",
                prompt_version="critic-guardrail.v1",
                model_name="fake-critic",
                policy_version="1.0",
            ),
        )

    def test_post_analyze_refuses_pipeline_override_when_disabled(self, db_client, monkeypatch):
        def unexpected_agentic_call(self, request):
            pytest.fail("Agentic pipeline should not run when override is disabled.")

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: False
        monkeypatch.setattr("app.services.pipeline.AgenticPipeline.analyze", unexpected_agentic_call)

        response = db_client.post("/analyze?pipeline=agentic", json={"ticker": "NVDA"})

        assert response.status_code == 403
        assert response.json() == {"detail": "pipeline_override_disabled"}

    def test_post_analyze_runs_agentic_pipeline_when_override_is_enabled(self, db_client, monkeypatch):
        trace = AnalysisTrace(run_id="run-123", ticker="NVDA", entered_agent_layer=True)
        critic_effect = self._critic_effect()

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        monkeypatch.setattr(
            "app.services.pipeline.AgenticPipeline.analyze",
            lambda _pipeline, request: self._response(trace=trace).model_copy(
                update={"critic_effect": critic_effect, "trace": trace}
            ),
        )

        response = db_client.post("/analyze?pipeline=agentic&include_trace=true", json={"ticker": "NVDA"})

        assert response.status_code == 200
        body = response.json()
        assert body["warnings"] == ["pipeline_override:agentic"]
        assert body["critic_effect"]["final_decision"] == "no_trade"
        assert body["trace"]["run_id"] == "run-123"
        assert body["trace"]["entered_agent_layer"] is True

    def test_post_analyze_linear_override_skips_agentic_pipeline(self, db_client, db_engine, monkeypatch):
        def unexpected_agentic_call(self, request):
            pytest.fail("Agentic pipeline should not run when pipeline=linear is requested.")

        self._seed_security(db_engine)
        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        monkeypatch.setattr(
            "agents.config.load_agent_config",
            lambda: self._config(AGENTIC_PIPELINE_MODE),
        )
        monkeypatch.setattr("app.services.pipeline.AgenticPipeline.analyze", unexpected_agentic_call)

        response = db_client.post("/analyze?pipeline=linear", json={"ticker": "NVDA"})

        assert response.status_code == 200
        assert "pipeline_override:linear" in response.json()["warnings"]

    def test_post_analyze_rejects_unknown_pipeline_value(self, db_client):
        response = db_client.post("/analyze?pipeline=nonsense", json={"ticker": "NVDA"})

        assert response.status_code == 422

    def test_post_analyze_without_pipeline_keeps_default_response(self, db_client, monkeypatch):
        def unexpected_agentic_call(self, request):
            pytest.fail("Agentic pipeline should not run on the default linear path.")

        monkeypatch.setattr(
            "agents.config.load_agent_config",
            lambda: self._config(LINEAR_PIPELINE_MODE),
        )
        monkeypatch.setattr(
            "app.services.pipeline.LinearPipeline.analyze",
            lambda _pipeline, request: self._response(),
        )
        monkeypatch.setattr("app.services.pipeline.AgenticPipeline.analyze", unexpected_agentic_call)

        response = db_client.post("/analyze", json={"ticker": "NVDA"})

        assert response.status_code == 200
        assert response.json() == {
            "ticker": "NVDA",
            "decision": "trade",
            "time_stop_at": None,
            "entry_range": [10.0, 11.0],
            "stop_loss": 9.0,
            "take_profit": [12.0, 13.0],
            "risk_reward": 2.0,
            "position_size_eur": 100.0,
            "confidence": 0.8,
            "reasons": ["ok"],
            "warnings": [],
            "engine_version": "v1.rules.0",
            "created_at": "2026-01-01T12:00:00",
            "trace_id": "trace-123",
            "evidence": None,
            "trace": None,
            "diagnosis": None,
            "fundamental_agent_effect": None,
            "technical_agent_effect": None,
            "memo": None,
        }
        assert "critic_effect" not in response.json()

    def test_post_analyze_without_include_trace_strips_agentic_trace(self, db_client, monkeypatch):
        trace = AnalysisTrace(run_id="run-123", ticker="NVDA", entered_agent_layer=True)
        critic_effect = self._critic_effect()

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        monkeypatch.setattr(
            "app.services.pipeline.AgenticPipeline.analyze",
            lambda _pipeline, request: self._response(trace=trace).model_copy(
                update={"critic_effect": critic_effect, "trace": trace}
            ),
        )

        response = db_client.post("/analyze?pipeline=agentic", json={"ticker": "NVDA"})

        assert response.status_code == 200
        body = response.json()
        assert body["warnings"] == ["pipeline_override:agentic"]
        assert body["trace"] is None
        assert body["critic_effect"]["final_decision"] == "no_trade"


class TestRunTraceEndpoint:
    @staticmethod
    def _seed_security(db_engine):
        security = Security(
            ticker="NVDA",
            name="NVIDIA Corporation",
            exchange="NASDAQ",
            sector_tag="ai",
        )
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            session.add_all(
                [
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-01",
                        open="100.0000",
                        high="103.0000",
                        low="99.0000",
                        close="100.0000",
                        volume=1_000_000,
                    ),
                    PriceBar(
                        security_id=security.id,
                        bar_date="2026-01-02",
                        open="101.0000",
                        high="104.0000",
                        low="100.0000",
                        close="102.5000",
                        volume=1_100_000,
                    ),
                ]
            )
            session.commit()

    def test_get_run_returns_persisted_observed_trace(self, db_client, db_engine):
        self._seed_security(db_engine)
        critique_effect = CriticEffect(
            mode="shadow",
            accepted=True,
            status="completed",
            verdict="reject",
            reason_codes=["critic_reject_applied"],
            objection_counts={"unsupported_claim": 1},
            deterministic_objection_ids=[],
            model_objection_ids=["model:1"],
            baseline_decision="watchlist",
            proposed_decision="no_trade",
            final_decision="no_trade",
            decision_changed=True,
            baseline_confidence=0.64,
            applied_confidence_penalty=0.05,
            final_confidence=0.59,
            revisions_requested=0,
            revisions_performed=0,
            versions=CriticVersionStamp(
                request_schema_version="1.0",
                critique_schema_version="1.0",
                prompt_version="critic-guardrail.v1",
                model_name="fake-critic",
                policy_version="1.0",
            ),
        )
        trace = AnalysisTrace(
            run_id="run-critic-roundtrip",
            ticker="NVDA",
            entered_agent_layer=True,
            adk_event_count=2,
            observed_agents=["trade_analyst_supervisor", "fundamental_analyst"],
            critic_effect=critique_effect,
        )
        workflow = AgenticAnalysisWorkflow(
            load_agent_config(Settings(_env_file=None)),
            engine=db_engine,
            runner_factory=lambda registry, ticker: iter([]),
        )
        response = TestPipelineOverride._response(trace=trace).model_copy(
            update={"critic_effect": critique_effect, "trace": trace}
        )
        workflow._persist_trace(trace)

        run_response = db_client.get(f"/runs/{response.trace.run_id}")
        assert run_response.status_code == 200
        body = run_response.json()
        assert body["run_id"] == response.trace.run_id
        assert body["entered_agent_layer"] is True
        assert body["adk_event_count"] == 2
        assert body["observed_agents"] == ["trade_analyst_supervisor", "fundamental_analyst"]
        assert body["critic_effect"] == response.critic_effect.model_dump(mode="json")

    def test_get_run_returns_persisted_cost_fields(self, db_client, db_engine):
        self._seed_security(db_engine)
        workflow = AgenticAnalysisWorkflow(load_agent_config(Settings(_env_file=None)), engine=db_engine)
        trace = AnalysisTrace(
            run_id="run-with-cost",
            ticker="NVDA",
            steps=[],
            estimated_cost_usd=0.001234,
            cost_status="priced",
            cost_breakdown={"status": "priced", "unpriced_models": [], "lines": []},
            pricing_version="2026-10-31",
        )
        workflow._persist_trace(trace)

        body = db_client.get("/runs/run-with-cost").json()

        assert body["estimated_cost_usd"] == 0.001234
        assert body["cost_status"] == "priced"
        assert body["pricing_version"] == "2026-10-31"
        assert body["cost_breakdown"]["status"] == "priced"

    def test_get_run_returns_same_critic_effect_as_agentic_post_analyze(self, db_client, db_engine, monkeypatch):
        self._seed_security(db_engine)
        workflow = AgenticAnalysisWorkflow(load_agent_config(Settings(_env_file=None)), engine=db_engine)
        trace = AnalysisTrace(
            run_id="run-from-analyze",
            ticker="NVDA",
            steps=[],
            critic_effect=TestPipelineOverride._critic_effect(),
        )
        analyze_response = TestPipelineOverride._response(trace=trace).model_copy(
            update={"critic_effect": TestPipelineOverride._critic_effect(), "trace": trace}
        )
        workflow._persist_trace(trace)

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        monkeypatch.setattr(
            "app.services.pipeline.AgenticPipeline.analyze",
            lambda _pipeline, request: analyze_response,
        )

        post_response = db_client.post("/analyze?pipeline=agentic&include_trace=true", json={"ticker": "NVDA"})
        assert post_response.status_code == 200

        get_response = db_client.get(f"/runs/{trace.run_id}")
        assert get_response.status_code == 200
        assert get_response.json()["critic_effect"] == post_response.json()["critic_effect"]

    def test_get_run_returns_404_for_unknown_run_id(self, db_client):
        response = db_client.get("/runs/does-not-exist")
        assert response.status_code == 404
        assert response.json()["detail"] == "agent_run_not_found: does-not-exist"

    def test_post_analyze_without_include_trace_returns_null_trace(self, db_client, db_engine):
        self._seed_security(db_engine)
        response = db_client.post("/analyze", json={"ticker": "NVDA"})
        assert response.status_code == 200
        body = response.json()
        assert body["trace"] is None

    def test_agentic_post_analyze_persists_correlation_headers_to_get_run(self, db_client, db_engine, monkeypatch):
        self._seed_security(db_engine)
        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True

        class _NoopWorkflow(AgenticAnalysisWorkflow):
            def __init__(self, config, engine=None, **kwargs):
                super().__init__(config, engine=engine, runner_factory=lambda _reg, _t: iter([]))

        monkeypatch.setattr("agents.orchestration.workflow.AgenticAnalysisWorkflow", _NoopWorkflow)
        monkeypatch.setattr("app.services.pipeline.build_configured_embedding_client", lambda: None)

        post_resp = db_client.post(
            "/analyze?pipeline=agentic&include_trace=true",
            json={"ticker": "NVDA"},
            headers={
                "X-Forseti-Session-Id": "sess-e2e-42",
                "X-Forseti-Caller-Channel": "gemini_enterprise",
                "X-Forseti-Actor-Ref": "actor_0123456789abcdef01234567",
            },
        )
        assert post_resp.status_code == 200
        post_trace = post_resp.json()["trace"]
        assert post_trace["session_id"] == "sess-e2e-42"
        assert post_trace["caller_channel"] == "gemini_enterprise"
        assert post_trace["actor_ref"] == "actor_0123456789abcdef01234567"

        run_resp = db_client.get(f"/runs/{post_trace['run_id']}")
        assert run_resp.status_code == 200
        run_body = run_resp.json()
        assert run_body["session_id"] == "sess-e2e-42"
        assert run_body["caller_channel"] == "gemini_enterprise"
        assert run_body["actor_ref"] == "actor_0123456789abcdef01234567"

        unsafe_resp = db_client.post(
            "/analyze?pipeline=agentic&include_trace=true",
            json={"ticker": "NVDA"},
            headers={
                "X-Forseti-Session-Id": "sess-e2e-43",
                "X-Forseti-Caller-Channel": "BadChannel",
                "X-Forseti-Actor-Ref": "alice@example.com",
            },
        )
        assert unsafe_resp.status_code == 200
        unsafe_run = db_client.get(f"/runs/{unsafe_resp.json()['trace']['run_id']}").json()
        assert unsafe_run["session_id"] == "sess-e2e-43"
        assert unsafe_run["caller_channel"] is None
        assert unsafe_run["actor_ref"] is None


class TestScreeningEndpoint:
    def test_get_screening_returns_summary_and_priority_order(self, db_client, db_engine, monkeypatch):
        from app.db.models import Security
        from app.schemas.analyze import AnalyzeResponse

        with Session(db_engine) as session:
            session.add_all(
                [
                    Security(ticker="MSFT", name="Microsoft", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="AMD", name="AMD", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="AAPL", name="Apple", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="QQQ", name="Nasdaq", exchange="NASDAQ", sector_tag="ai", is_active=False),
                ]
            )
            session.commit()

        def fake_analyze(symbol, engine=None, today=None):
            mapping = {
                "MSFT": AnalyzeResponse(
                    ticker="MSFT",
                    decision="trade",
                    confidence=0.9,
                    reasons=["screened trade"],
                    warnings=[],
                    engine_version="v1.rules.0",
                    trace_id="",
                ),
                "AMD": AnalyzeResponse(
                    ticker="AMD",
                    decision="watchlist",
                    confidence=0.5,
                    reasons=["screened watchlist"],
                    warnings=["insufficient_price_data"],
                    engine_version="v1.rules.0",
                    trace_id="",
                ),
                "AAPL": AnalyzeResponse(
                    ticker="AAPL",
                    decision="no_trade",
                    confidence=0.2,
                    reasons=["screened no_trade"],
                    warnings=["no_price_data"],
                    engine_version="v1.rules.0",
                    trace_id="",
                ),
            }
            return mapping[symbol]

        monkeypatch.setattr("app.services.analyzer.analyze", fake_analyze)

        response = db_client.get("/screening")

        assert response.status_code == 200
        body = response.json()
        assert set(body.keys()) >= {"summary", "items"}
        assert body["summary"] == {"total": 3, "trade": 1, "watchlist": 1, "no_trade": 1, "errors": 0}
        assert [item["ticker"] for item in body["items"]] == ["MSFT", "AMD", "AAPL"]
        assert [item["decision"] for item in body["items"]] == ["trade", "watchlist", "no_trade"]


class TestScreeningDiagnostics:
    @staticmethod
    def _seed_screening_securities(db_engine):
        with Session(db_engine) as session:
            session.add_all(
                [
                    Security(ticker="MSFT", name="Microsoft", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="AMD", name="AMD", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="AAPL", name="Apple", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="ERR1", name="Error One", exchange="NASDAQ", sector_tag="ai"),
                    Security(ticker="QQQ", name="Nasdaq", exchange="NASDAQ", sector_tag="ai", is_active=False),
                ]
            )
            session.commit()

    @staticmethod
    def _diagnosis(stage, rule_id, detail, checklist_score=None):
        from app.schemas.analyze import DecisionDiagnosis

        return DecisionDiagnosis(
            stage=stage,
            rule_id=rule_id,
            detail=detail,
            checklist_score=checklist_score,
            debug_reason=f"{stage}/{rule_id}: {detail}",
        )

    def test_get_screening_verbose_false_keeps_diagnosis_null_and_populates_debug_reason(
        self,
        db_client,
        db_engine,
        monkeypatch,
    ):
        from app.schemas.analyze import AnalyzeResponse

        self._seed_screening_securities(db_engine)

        def fake_analyze(symbol, engine=None, today=None):
            mapping = {
                "MSFT": AnalyzeResponse(
                    ticker="MSFT",
                    decision="trade",
                    confidence=0.9,
                    reasons=["screened trade"],
                    warnings=[],
                    engine_version="v1.rules.0",
                    trace_id="",
                    diagnosis=self._diagnosis("checklist", "checklist_passed", "score 11/11, missing: none", 11),
                ),
                "AMD": AnalyzeResponse(
                    ticker="AMD",
                    decision="watchlist",
                    confidence=0.5,
                    reasons=["screened watchlist"],
                    warnings=["insufficient_price_data"],
                    engine_version="v1.rules.0",
                    trace_id="",
                    diagnosis=self._diagnosis(
                        "data_gate",
                        "insufficient_price_data",
                        "fewer than 200 price bars available",
                    ),
                ),
                "AAPL": AnalyzeResponse(
                    ticker="AAPL",
                    decision="no_trade",
                    confidence=0.0,
                    reasons=["screened no_trade"],
                    warnings=[],
                    engine_version="v1.rules.0",
                    trace_id="",
                    diagnosis=self._diagnosis(
                        "checklist",
                        "score_below_watchlist",
                        "score 0/11, missing: none",
                        0,
                    ),
                ),
            }
            if symbol == "ERR1":
                raise RuntimeError("broken\nsecond line")
            return mapping[symbol]

        monkeypatch.setattr("app.services.analyzer.analyze", fake_analyze)

        response = db_client.get("/screening")

        assert response.status_code == 200
        body = response.json()
        assert body["summary"] == {"total": 4, "trade": 1, "watchlist": 1, "no_trade": 1, "errors": 1}
        assert [item["ticker"] for item in body["items"]] == ["MSFT", "AMD", "AAPL", "ERR1"]
        assert [item["decision"] for item in body["items"]] == ["trade", "watchlist", "no_trade", None]
        ok_items = [item for item in body["items"] if item["status"] == "ok"]
        assert all(item["debug_reason"] for item in ok_items)
        assert all(item["diagnosis"] is None for item in ok_items)
        assert [item["checklist_score"] for item in ok_items] == [11, None, 0]
        error_item = body["items"][-1]
        assert error_item["status"] == "error"
        assert error_item["debug_reason"] == "error/RuntimeError: broken"

    def test_get_screening_verbose_true_includes_diagnosis(self, db_client, db_engine, monkeypatch):
        from app.schemas.analyze import AnalyzeResponse

        self._seed_screening_securities(db_engine)

        def fake_analyze(symbol, engine=None, today=None):
            if symbol == "ERR1":
                raise RuntimeError("broken")
            return AnalyzeResponse(
                ticker=symbol,
                decision="no_trade" if symbol == "AAPL" else "watchlist",
                confidence=0.0 if symbol == "AAPL" else 0.5,
                reasons=["screened"],
                warnings=[],
                engine_version="v1.rules.0",
                trace_id="",
                diagnosis=self._diagnosis(
                    "checklist",
                    "score_below_watchlist",
                    "score 0/11, missing: none",
                    0,
                ),
            )

        monkeypatch.setattr("app.services.analyzer.analyze", fake_analyze)

        response = db_client.get("/screening?verbose=true")

        assert response.status_code == 200
        body = response.json()
        ok_items = [item for item in body["items"] if item["status"] == "ok"]
        assert all(item["diagnosis"] is not None for item in ok_items)
        assert ok_items[0]["diagnosis"]["stage"] == "checklist"
        assert ok_items[0]["diagnosis"]["debug_reason"] == "checklist/score_below_watchlist: score 0/11, missing: none"
        assert body["items"][-1]["diagnosis"] is None


class TestUniverseDiagnosticsEndpoint:
    def test_get_universe_diagnostics_empty_universe_returns_zeroed_report(self, db_client):
        response = db_client.get("/diagnostics/universe")

        assert response.status_code == 200
        body = response.json()
        assert body["universe_size"] == 0
        assert body["items"] == []
        assert body["coverage"] == {
            "tickers_with_price_bars": 0,
            "tickers_with_200_bars": 0,
            "tickers_with_technical_features": 0,
            "tickers_with_fundamentals": 0,
            "tickers_with_earnings_events": 0,
            "tickers_with_document_chunks": 0,
            "latest_macro_daily_date": None,
        }
        assert body["blocked_by"] == {
            "data_gate": {},
            "hard_veto": {},
            "checklist": {},
            "risk_math": {},
            "passed": 0,
        }

    def test_get_universe_diagnostics_seeded_mix_is_read_only_and_reconciles(self, db_client, db_engine):
        from datetime import date, datetime, timezone
        from decimal import Decimal

        from sqlalchemy import func
        from sqlmodel import select

        from app.db.models import DocumentChunk, MacroDaily, Recommendation, SourceQualityTier, SourceType

        today = date(2026, 1, 10)
        with Session(db_engine) as session:
            bare = Security(ticker="BARE1", name="Bare One", exchange="NYSE", sector_tag="ai")
            one_bar = Security(ticker="ONEB1", name="One Bar", exchange="NYSE", sector_tag="ai")
            inactive = Security(ticker="DEAD1", name="Dead One", exchange="NYSE", sector_tag="ai", is_active=False)
            session.add_all([bare, one_bar, inactive])
            session.commit()
            session.refresh(bare)
            session.refresh(one_bar)
            session.add(
                PriceBar(
                    security_id=one_bar.id,
                    bar_date=today,
                    open=Decimal("10"),
                    high=Decimal("11"),
                    low=Decimal("9"),
                    close=Decimal("10"),
                    volume=100,
                )
            )
            session.add(
                DocumentChunk(
                    ticker="ONEB1",
                    source_type=SourceType.company_news,
                    document_id="news:oneb1",
                    source_url="https://example.invalid/oneb1",
                    publisher="Example Publisher",
                    title="ONEB1 company news",
                    source_quality_tier=SourceQualityTier.secondary_reputable,
                    source_hash="oneb1-hash",
                    published_at=datetime(2026, 1, 9, tzinfo=timezone.utc),
                    chunk_index=0,
                    text="ONEB1 coverage note",
                )
            )
            session.add(MacroDaily(obs_date=today, vix=Decimal("19.0")))
            session.commit()

        with Session(db_engine) as session:
            before_count = session.exec(select(func.count()).select_from(Recommendation)).one()

        response = db_client.get("/diagnostics/universe")

        with Session(db_engine) as session:
            after_count = session.exec(select(func.count()).select_from(Recommendation)).one()

        assert response.status_code == 200
        assert before_count == after_count == 0
        body = response.json()
        assert body["universe_size"] == 2
        assert [item["ticker"] for item in body["items"]] == ["BARE1", "ONEB1"]
        assert "DEAD1" not in [item["ticker"] for item in body["items"]]
        assert body["coverage"] == {
            "tickers_with_price_bars": 1,
            "tickers_with_200_bars": 0,
            "tickers_with_technical_features": 0,
            "tickers_with_fundamentals": 0,
            "tickers_with_earnings_events": 0,
            "tickers_with_document_chunks": 1,
            "latest_macro_daily_date": "2026-01-10",
        }
        blocked_by = body["blocked_by"]
        total = sum(sum(value.values()) if isinstance(value, dict) else value for value in blocked_by.values())
        assert total == body["universe_size"]
        assert blocked_by["data_gate"] == {"no_price_data": 1, "insufficient_price_data": 1}
        assert blocked_by["hard_veto"] == {}
        assert blocked_by["checklist"] == {}
        assert blocked_by["risk_math"] == {}
        assert blocked_by["passed"] == 0
        assert body["items"][0]["debug_reason"] == "data_gate/no_price_data: no price data available"
        assert body["items"][1]["debug_reason"] == (
            "data_gate/insufficient_price_data: fewer than 200 price bars available"
        )


class TestTickerEndpoint:
    def test_get_ticker_happy_path_full_data(self, db_client, db_engine):
        from decimal import Decimal
        from datetime import date, timedelta
        from app.db.models import EarningsEvent, Fundamental, TechnicalFeature

        security = Security(ticker="NVDA", name="NVIDIA Corporation", exchange="NASDAQ", sector_tag="ai")
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            today = date.today()
            bar1_date = today - timedelta(days=1)
            bar2_date = today
            session.add_all(
                [
                    PriceBar(
                        security_id=security.id, bar_date=bar2_date, open=Decimal("101.0"),
                        high=Decimal("104.0"), low=Decimal("100.0"), close=Decimal("102.5"),
                        volume=1_100_000,
                    ),
                    PriceBar(
                        security_id=security.id, bar_date=bar1_date, open=Decimal("100.0"),
                        high=Decimal("103.0"), low=Decimal("99.0"), close=Decimal("101.0"),
                        volume=1_000_000,
                    ),
                    TechnicalFeature(
                        security_id=security.id, as_of_date=bar2_date, rsi_14=Decimal("58.1234"),
                        sma_50=Decimal("99.5"), sma_200=Decimal("88.0"),
                        volume_trend=Decimal("1.05"),
                    ),
                    Fundamental(
                        security_id=security.id, as_of_date=date(2025, 12, 31),
                        revenue_growth=Decimal("0.62"), fcf=Decimal("21000000000.0"),
                        debt_to_equity=Decimal("0.41"), eps_trend=Decimal("0.18"),
                        margins=Decimal("0.55"), raw_payload={},
                    ),
                    EarningsEvent(
                        security_id=security.id,
                        report_date=today + timedelta(days=30),
                        confirmed=False,
                    ),
                ]
            )
            session.commit()

        response = db_client.get("/ticker/NVDA")
        assert response.status_code == 200
        body = response.json()
        assert body["ticker"] == "NVDA"
        assert body["name"] == "NVIDIA Corporation"
        assert body["exchange"] == "NASDAQ"
        assert body["sector_tag"] == "ai"
        assert body["is_active"] is True
        assert body["price_bars_stored"] == 2
        assert body["latest_price_bar"]["close"] == 102.5
        assert body["latest_price_bar"]["volume"] == 1_100_000
        assert body["latest_technical_features"]["rsi_14"] == pytest.approx(58.1234, rel=1e-4)
        assert body["latest_fundamentals"]["revenue_growth"] == pytest.approx(0.62, rel=1e-4)
        assert body["next_earnings_date"] == (today + timedelta(days=30)).isoformat()
        assert body["warnings"] == []
        assert body["data_freshness"]["is_price_data_stale"] is False

    def test_get_ticker_normalizes_symbol(self, db_client, db_engine):
        security = Security(ticker="NVDX", name="NVDX Corp", exchange="NYSE", sector_tag="ai")
        with Session(db_engine) as session:
            session.add(security)
            session.commit()

        response = db_client.get("/ticker/%20nvdx%20")
        assert response.status_code == 200
        assert response.json()["ticker"] == "NVDX"

    def test_get_ticker_without_market_data(self, db_client, db_engine):
        security = Security(ticker="BARE1", name="Bare One", exchange="NYSE", sector_tag="ai")
        with Session(db_engine) as session:
            session.add(security)
            session.commit()

        response = db_client.get("/ticker/BARE1")
        assert response.status_code == 200
        body = response.json()
        assert body["latest_price_bar"] is None
        assert body["price_bars_stored"] == 0
        assert body["data_freshness"]["is_price_data_stale"] is True
        assert "no_price_data" in body["warnings"]
        assert "no_technical_features" in body["warnings"]
        assert "no_fundamentals" in body["warnings"]
        assert "no_earnings_data" in body["warnings"]

    def test_get_ticker_with_stale_price_data(self, db_client, db_engine):
        from decimal import Decimal
        from datetime import date, timedelta

        security = Security(ticker="STALE", name="Stale Corp", exchange="NYSE", sector_tag="ai")
        with Session(db_engine) as session:
            session.add(security)
            session.commit()
            session.refresh(security)
            stale_date = date.today() - timedelta(days=30)
            session.add(
                PriceBar(
                    security_id=security.id, bar_date=stale_date, open=Decimal("10"),
                    high=Decimal("11"), low=Decimal("9"), close=Decimal("10"), volume=100,
                )
            )
            session.commit()

        response = db_client.get("/ticker/STALE")
        assert response.status_code == 200
        body = response.json()
        assert "stale_price_data" in body["warnings"]
        assert body["data_freshness"]["price_data_age_days"] == 30

    def test_get_ticker_unknown_returns_404(self, db_client):
        response = db_client.get("/ticker/MSFT")
        assert response.status_code == 404
        assert response.json()["detail"] == "ticker_not_found: MSFT"

    def test_get_ticker_invalid_symbol_returns_422(self, db_client):
        for symbol in [
            "%20",
            "TOOLONGTICKER",
            "NV%24DA",
        ]:
            response = db_client.get(f"/ticker/{symbol}")
            assert response.status_code == 422, f"Expected 422 for {symbol}"

    def test_get_ticker_inactive_security_warns(self, db_client, db_engine):
        security = Security(ticker="DEAD1", name="Dead Corp", exchange="NYSE", sector_tag="ai", is_active=False)
        with Session(db_engine) as session:
            session.add(security)
            session.commit()

        response = db_client.get("/ticker/DEAD1")
        assert response.status_code == 200
        body = response.json()
        assert "security_inactive" in body["warnings"]
        assert body["is_active"] is False

    def test_get_ticker_response_contains_no_analysis_fields(self, db_client, db_engine):
        security = Security(ticker="CHK1X", name="Check Corp", exchange="NYSE", sector_tag="ai")
        with Session(db_engine) as session:
            session.add(security)
            session.commit()

        response = db_client.get("/ticker/CHK1X")
        assert response.status_code == 200
        body = response.json()
        for absent_field in ("engine_version", "trace_id", "decision"):
            assert absent_field not in body


def _seed_bars_from_dicts(session: Session, security_id: int, bar_dicts: list[dict[str, object]]) -> None:
    from datetime import date
    from decimal import Decimal

    session.add_all(
        [
            PriceBar(
                security_id=security_id,
                bar_date=date.fromisoformat(str(bar["bar_date"])),
                open=Decimal(str(bar["open"])),
                high=Decimal(str(bar["high"])),
                low=Decimal(str(bar["low"])),
                close=Decimal(str(bar["close"])),
                volume=int(bar["volume"]),
            )
            for bar in bar_dicts
        ]
    )


def _extract_prompt_json(prompt: str, marker: str) -> dict:
    import json

    _, _, tail = prompt.partition(marker)
    return json.loads(tail.strip())


class TestScreeningRealDbEndToEnd:
    @staticmethod
    def _seed_screening_universe(db_engine, today):
        from datetime import timedelta
        from decimal import Decimal

        from app.db.models import EarningsEvent, Fundamental, MacroDaily, TechnicalFeature
        from tests.fixtures.golden.price_series import build_trade_ready_series, build_uptrend_series

        trade_bars = build_trade_ready_series(bars=250, end_date=today)
        riskd_bars = build_uptrend_series(bars=260, end_date=today)
        short_bars = build_uptrend_series(bars=10, end_date=today)

        with Session(db_engine) as session:
            trde = Security(ticker="TRDE", name="Trade Ready", exchange="NASDAQ", sector_tag="ai")
            riskd = Security(ticker="RISKD", name="Risk Downgraded", exchange="NASDAQ", sector_tag="ai")
            short = Security(ticker="SHORT", name="Short History", exchange="NASDAQ", sector_tag="ai")
            session.add_all([trde, riskd, short])
            session.commit()
            for sec in (trde, riskd, short):
                session.refresh(sec)

            _seed_bars_from_dicts(session, trde.id, trade_bars)
            _seed_bars_from_dicts(session, riskd.id, riskd_bars)
            _seed_bars_from_dicts(session, short.id, short_bars)

            trde_close = Decimal(str(trade_bars[-1]["close"]))
            riskd_close = Decimal(str(riskd_bars[-1]["close"]))
            session.add_all(
                [
                    MacroDaily(obs_date=today, vix=None, eur_usd=Decimal("1.10")),
                    TechnicalFeature(
                        security_id=trde.id,
                        as_of_date=today,
                        rsi_14=Decimal("55.0"),
                        sma_50=trde_close - Decimal("5.0"),
                        sma_200=trde_close - Decimal("15.0"),
                        volume_trend=Decimal("1.2"),
                    ),
                    TechnicalFeature(
                        security_id=riskd.id,
                        as_of_date=today,
                        rsi_14=Decimal("55.0"),
                        sma_50=riskd_close - Decimal("5.0"),
                        sma_200=riskd_close - Decimal("15.0"),
                        volume_trend=Decimal("1.2"),
                    ),
                    Fundamental(
                        security_id=trde.id,
                        as_of_date=today - timedelta(days=30),
                        revenue_growth=Decimal("0.30"),
                        fcf=Decimal("5000000000"),
                        debt_to_equity=Decimal("0.40"),
                        eps_trend=Decimal("0.20"),
                        margins=Decimal("0.25"),
                        raw_payload={},
                    ),
                    Fundamental(
                        security_id=riskd.id,
                        as_of_date=today - timedelta(days=30),
                        revenue_growth=Decimal("0.30"),
                        fcf=Decimal("5000000000"),
                        debt_to_equity=Decimal("0.40"),
                        eps_trend=None,
                        margins=Decimal("0.25"),
                        raw_payload={},
                    ),
                    EarningsEvent(
                        security_id=trde.id,
                        report_date=today + timedelta(days=30),
                        confirmed=True,
                    ),
                    EarningsEvent(
                        security_id=riskd.id,
                        report_date=today - timedelta(days=20),
                        confirmed=True,
                    ),
                ]
            )
            session.commit()

    def test_get_screening_real_db_verbose_false_vs_true(self, db_client, db_engine, monkeypatch):
        from datetime import datetime, timezone

        from app.settings import get_settings

        today = datetime.now(timezone.utc).date()
        self._seed_screening_universe(db_engine, today)

        monkeypatch.setenv("TP1_POLICY", "swing_high_60")
        get_settings.cache_clear()
        try:
            brief_response = db_client.get("/screening")
            assert brief_response.status_code == 200
            brief_body = brief_response.json()
            assert brief_body["summary"] == {"total": 3, "trade": 1, "watchlist": 2, "no_trade": 0, "errors": 0}
            assert [item["ticker"] for item in brief_body["items"]] == ["TRDE", "RISKD", "SHORT"]
            for item in brief_body["items"]:
                assert item["diagnosis"] is None
                assert item["reasons"] is None
                assert item["time_stop_at"] is None
            brief_by_ticker = {item["ticker"]: item for item in brief_body["items"]}
            assert brief_by_ticker["SHORT"]["warnings"] == ["insufficient_price_data"]

            analyze_short = db_client.post("/analyze", json={"ticker": "SHORT", "as_of_date": today.isoformat()})
            assert analyze_short.status_code == 200
            assert analyze_short.json()["warnings"] == ["insufficient_price_data"]

            verbose_response = db_client.get("/screening?verbose=true")
            assert verbose_response.status_code == 200
            by_ticker = {item["ticker"]: item for item in verbose_response.json()["items"]}

            trde = by_ticker["TRDE"]
            assert trde["decision"] == "trade"
            assert trde["time_stop_at"] is not None
            assert trde["reasons"]
            assert trde["diagnosis"]["stage"] == "checklist"
            assert trde["diagnosis"]["rule_id"] == "checklist_passed"
            assert trde["diagnosis"]["checklist_score"] == 10
            assert "no_vix" in trde["diagnosis"]["missing_data"]

            riskd = by_ticker["RISKD"]
            assert riskd["decision"] == "watchlist"
            assert riskd["time_stop_at"] is None
            assert any(reason.startswith("risk_reward_below_min:") for reason in riskd["reasons"])
            assert riskd["diagnosis"]["stage"] == "risk_math"
            assert riskd["diagnosis"]["rule_id"] == "risk_reward_below_min"
            assert riskd["diagnosis"]["checklist_score"] == 9
            assert riskd["checklist_score"] == 9
            assert {
                "no_vix",
                "missing_metric:eps_trend",
                "no_upcoming_earnings",
            } <= set(riskd["diagnosis"]["missing_data"])

            short = by_ticker["SHORT"]
            assert short["decision"] == "watchlist"
            assert short["warnings"] == ["insufficient_price_data"]
            assert short["time_stop_at"] is None
            assert short["reasons"] == ["insufficient_price_data: fewer than 200 price bars available"]
            assert short["diagnosis"]["stage"] == "data_gate"
            assert short["diagnosis"]["rule_id"] == "insufficient_price_data"
        finally:
            monkeypatch.delenv("TP1_POLICY", raising=False)
            get_settings.cache_clear()


class TestAgenticAnalyzeHardeningIntegration:
    @staticmethod
    def _configure_fake_synth(monkeypatch) -> None:
        import json

        from app.services.decision_synthesizer import GeminiDecisionSynthesizerModel, ModelOutput as SynthOutput

        def fake_synth_generate(self, prompt: str) -> SynthOutput:
            req = _extract_prompt_json(prompt, "DecisionSynthesisRequest:")
            payload = {
                "schema_version": "1.0",
                "run_id": req["run_id"],
                "context_hash": req["context_hash"],
                "proposed_decision": req["baseline_decision"],
                "confidence": req["baseline_confidence"],
                "thesis": f"Deterministic baseline {req['baseline_decision']} holds.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            }
            return SynthOutput(text=json.dumps(payload), token_usage={"total_token_count": 5})

        monkeypatch.setattr(GeminiDecisionSynthesizerModel, "generate", fake_synth_generate)

    def test_post_analyze_trending_stock_without_cross_or_earnings_avoids_insufficient_coverage(
        self,
        db_client,
        db_engine,
        monkeypatch,
    ):
        import json
        from datetime import date, timedelta
        from decimal import Decimal

        from app.db.models import Fundamental, MacroDaily, TechnicalFeature
        from app.services.technical_analyst import GeminiTechnicalModel, ModelOutput as TechOutput
        from tests.fixtures.golden.price_series import build_uptrend_series

        today = date(2026, 4, 15)
        bars = build_uptrend_series(bars=260, end_date=today)
        latest_close = Decimal(str(bars[-1]["close"]))

        with Session(db_engine) as session:
            sec = Security(ticker="TRND", name="Trending Corp", exchange="NASDAQ", sector_tag="ai")
            session.add(sec)
            session.commit()
            session.refresh(sec)
            _seed_bars_from_dicts(session, sec.id, bars)
            session.add_all(
                [
                    MacroDaily(obs_date=today, vix=Decimal("18.5"), eur_usd=Decimal("1.10")),
                    TechnicalFeature(
                        security_id=sec.id,
                        as_of_date=today,
                        rsi_14=Decimal("58.0"),
                        sma_50=latest_close - Decimal("5.0"),
                        sma_200=latest_close - Decimal("15.0"),
                        volume_trend=Decimal("1.2"),
                    ),
                    Fundamental(
                        security_id=sec.id,
                        as_of_date=today - timedelta(days=30),
                        revenue_growth=Decimal("0.25"),
                        fcf=Decimal("2000000000"),
                        debt_to_equity=Decimal("0.40"),
                        eps_trend=Decimal("0.15"),
                        margins=Decimal("0.22"),
                        raw_payload={},
                    ),
                ]
            )
            session.commit()

        captured_requests: list[dict] = []

        def fake_tech_generate(self, prompt: str) -> TechOutput:
            req = _extract_prompt_json(prompt, "TechnicalAnalysisRequest:")
            captured_requests.append(req)
            facts_by_name = {fact["name"]: fact for fact in req["facts"]}
            payload = {
                "schema_version": "1.0",
                "run_id": req["run_id"],
                "context_hash": req["context_hash"],
                "agent_name": "technical_analyst",
                "status": "completed",
                "overall_signal": "neutral",
                "trend_state": "uptrend",
                "momentum_state": "stable",
                "proposed_score_adjustment": 0,
                "findings": [
                    {
                        "finding_id": "f1",
                        "category": "trend",
                        "direction": "positive",
                        "materiality": "low",
                        "claim": "Price holds above the 50-day moving average in an established uptrend.",
                        "metric_ids": [facts_by_name["dist_sma50_pct"]["metric_id"]],
                    }
                ],
                "contradictions": [],
                "risk_flags": [],
                "missing_information": [],
                "summary": "Established uptrend remains intact without a recent moving-average cross.",
            }
            return TechOutput(text=json.dumps(payload), token_usage={"total_token_count": 7})

        from app.rag.embedding import MockEmbeddingClient
        from app.settings import get_settings

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        with monkeypatch.context() as mp:
            mp.setenv("FUNDAMENTAL_AGENT_MODE", "off")
            mp.setenv("TECHNICAL_AGENT_MODE", "enforced")
            mp.setenv("CRITIC_MODE", "off")
            mp.setattr("app.services.pipeline.build_configured_embedding_client", lambda: MockEmbeddingClient())
            mp.setattr("app.services.fundamental_context.build_configured_embedding_client", lambda: MockEmbeddingClient())
            mp.setattr(GeminiTechnicalModel, "generate", fake_tech_generate)
            self._configure_fake_synth(mp)
            get_settings.cache_clear()
            try:
                response = db_client.post(
                    "/analyze?pipeline=agentic&include_trace=true",
                    json={"ticker": "TRND", "as_of_date": today.isoformat()},
                )
            finally:
                get_settings.cache_clear()
        get_settings.cache_clear()

        assert response.status_code == 200
        assert len(captured_requests) == 1
        captured_facts = {fact["name"]: fact for fact in captured_requests[0]["facts"]}
        assert captured_facts["days_since_sma_cross"]["value"] is None
        assert captured_facts["days_to_earnings"]["value"] is None
        assert captured_requests[0]["coverage"]["required_facts_missing"] == []

        body = response.json()
        tech_effect = body["technical_agent_effect"]
        assert tech_effect is not None
        assert tech_effect["accepted"] is True
        assert tech_effect["assessment_status"] == "completed"
        assert "insufficient_coverage" not in tech_effect["reason_codes"]
        assert "assessment_invalid" not in tech_effect["reason_codes"]
        tech_step = next(step for step in body["trace"]["steps"] if step["agent_name"] == "technical_analyst")
        assert tech_step["status"] == "completed"

    def test_post_analyze_clean_insufficient_data_omits_assessment_invalid(
        self,
        db_client,
        db_engine,
        monkeypatch,
    ):
        from datetime import date

        from app.services.fundamental_analyst import GeminiFundamentalModel
        from app.services.technical_analyst import GeminiTechnicalModel
        from tests.fixtures.golden.price_series import build_uptrend_series

        today = date(2026, 4, 15)
        bars = build_uptrend_series(bars=10, end_date=today)

        with Session(db_engine) as session:
            sec = Security(ticker="THIN", name="Thin Data Corp", exchange="NASDAQ", sector_tag="ai")
            session.add(sec)
            session.commit()
            session.refresh(sec)
            _seed_bars_from_dicts(session, sec.id, bars)
            session.commit()

        def fail_if_model_called(self, prompt: str):
            raise AssertionError("Short-circuited insufficient_data analyst must not invoke LLM")

        from app.rag.embedding import MockEmbeddingClient
        from app.settings import get_settings

        app.dependency_overrides[get_pipeline_override_allowed] = lambda: True
        with monkeypatch.context() as mp:
            mp.setenv("FUNDAMENTAL_AGENT_MODE", "enforced")
            mp.setenv("TECHNICAL_AGENT_MODE", "enforced")
            mp.setenv("CRITIC_MODE", "off")
            mp.setattr("app.services.pipeline.build_configured_embedding_client", lambda: MockEmbeddingClient())
            mp.setattr("app.services.fundamental_context.build_configured_embedding_client", lambda: MockEmbeddingClient())
            mp.setattr(GeminiFundamentalModel, "generate", fail_if_model_called)
            mp.setattr(GeminiTechnicalModel, "generate", fail_if_model_called)
            self._configure_fake_synth(mp)
            get_settings.cache_clear()
            try:
                response = db_client.post(
                    "/analyze?pipeline=agentic&include_trace=true",
                    json={"ticker": "THIN", "as_of_date": today.isoformat()},
                )
            finally:
                get_settings.cache_clear()
        get_settings.cache_clear()

        assert response.status_code == 200
        body = response.json()

        fund_effect = body["fundamental_agent_effect"]
        assert fund_effect is not None
        assert fund_effect["assessment_status"] == "insufficient_data"
        assert fund_effect["reason_codes"] == ["insufficient_evidence"]
        assert "assessment_invalid" not in fund_effect["reason_codes"]

        tech_effect = body["technical_agent_effect"]
        assert tech_effect is not None
        assert tech_effect["assessment_status"] == "insufficient_data"
        assert "insufficient_coverage" in tech_effect["reason_codes"]
        assert "assessment_invalid" not in tech_effect["reason_codes"]

        fund_step = next(step for step in body["trace"]["steps"] if step["agent_name"] == "fundamental_analyst")
        tech_step = next(step for step in body["trace"]["steps"] if step["agent_name"] == "technical_analyst")
        assert fund_step["status"] == "degraded"
        assert fund_step["output"]["reason"] == "insufficient_evidence"
        assert tech_step["status"] == "degraded"
        assert tech_step["output"]["reason"] == "insufficient_coverage"


class TestSizingOverridesAndMacroEndpoint:
    def test_get_macro_latest_returns_404_when_empty_and_200_when_seeded(self, db_client, db_engine):
        from datetime import date
        from decimal import Decimal
        from app.db.models import MacroDaily

        empty_resp = db_client.get("/macro/latest")
        assert empty_resp.status_code == 404

        with Session(db_engine) as session:
            session.add(MacroDaily(obs_date=date(2026, 4, 15), vix=Decimal("18.500"), eur_usd=Decimal("1.105000")))
            session.commit()

        ok_resp = db_client.get("/macro/latest")
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {
            "obs_date": "2026-04-15",
            "vix": 18.5,
            "eur_usd": 1.105,
        }

    def test_post_analyze_and_get_screening_honor_sizing_overrides_and_fx(self, db_client, db_engine):
        from datetime import date, timedelta, timezone
        from decimal import Decimal
        from app.db.models import EarningsEvent, Fundamental, MacroDaily, TechnicalFeature
        from tests.fixtures.golden.price_series import build_trade_ready_series

        today = datetime.now(timezone.utc).date()
        latest_bar_date = today - timedelta(days=1)
        bars = build_trade_ready_series(bars=250, start=100.0, end_date=latest_bar_date)

        with Session(db_engine) as session:
            sec = Security(
                ticker="TRDU",
                name="Tradeup US",
                exchange="NASDAQ",
                sector_tag="robotics",
                currency="USD",
            )
            session.add(sec)
            session.commit()
            session.refresh(sec)
            for bar in bars:
                session.add(
                    PriceBar(
                        security_id=sec.id,
                        bar_date=date.fromisoformat(str(bar["bar_date"])),
                        open=Decimal(str(bar["open"])),
                        high=Decimal(str(bar["high"])),
                        low=Decimal(str(bar["low"])),
                        close=Decimal(str(bar["close"])),
                        volume=int(bar["volume"]),
                    )
                )
            session.add_all(
                [
                    MacroDaily(obs_date=today, vix=Decimal("19.0"), eur_usd=Decimal("1.10")),
                    TechnicalFeature(
                        security_id=sec.id,
                        as_of_date=latest_bar_date,
                        rsi_14=Decimal("55.0"),
                        sma_50=Decimal("168.0"),
                        sma_200=Decimal("140.0"),
                        volume_trend=Decimal("1.12"),
                    ),
                    Fundamental(
                        security_id=sec.id,
                        as_of_date=date(2025, 12, 31),
                        revenue_growth=Decimal("0.32"),
                        fcf=Decimal("21000000.0"),
                        debt_to_equity=Decimal("0.4"),
                        eps_trend=Decimal("0.18"),
                        margins=Decimal("0.29"),
                        raw_payload={},
                    ),
                    EarningsEvent(
                        security_id=sec.id,
                        report_date=today + timedelta(days=60),
                        confirmed=False,
                    ),
                ]
            )
            session.commit()

        default_resp = db_client.post(
            "/analyze",
            json={"ticker": "TRDU", "as_of_date": today.isoformat()},
        )
        assert default_resp.status_code == 200
        default_body = default_resp.json()
        assert default_body["decision"] == "trade"
        assert default_body["shares"] == 9
        assert default_body["fx_usd_per_eur"] == 1.1
        assert default_body["account_size_eur"] == 10000.0

        overridden_resp = db_client.post(
            "/analyze",
            json={
                "ticker": "TRDU",
                "as_of_date": today.isoformat(),
                "account_size_eur": 30000.0,
                "risk_percentage": 0.02,
                "max_position_size_eur": 2000.0,
            },
        )
        assert overridden_resp.status_code == 200
        overridden_body = overridden_resp.json()
        assert overridden_body["decision"] == "trade"
        assert overridden_body["shares"] == 12
        assert overridden_body["account_size_eur"] == 30000.0
        assert overridden_body["position_size_eur"] <= 2000.0
        assert overridden_body["position_size_usd"] == pytest.approx(12 * 181.56, abs=0.01)

        screen_resp = db_client.get(
            "/screening?account_size_eur=30000&risk_percentage=0.02&max_position_size_eur=2000"
        )
        assert screen_resp.status_code == 200
        screen_body = screen_resp.json()
        assert screen_body["fx_usd_per_eur"] == 1.1
        assert screen_body["account_size_eur"] == 30000.0
        assert screen_body["items"][0]["shares"] == 12
        assert screen_body["items"][0]["position_size_eur"] <= 2000.0
