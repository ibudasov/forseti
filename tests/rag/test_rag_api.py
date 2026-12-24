"""API tests for evidence endpoints."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.synthesis import SynthesisOutput


@pytest.fixture
def client():
    return TestClient(app)


class TestEvidenceEndpoint:
    def test_evidence_endpoint_returns_200(self, client):
        """GET /ticker/{symbol}/evidence returns 200 with insufficient_data when no corpus."""
        mock_output = SynthesisOutput(ticker="NVDA", chunk_count=0, status="insufficient_data")

        with patch("app.rag.evidence.build_evidence", return_value=mock_output):
            response = client.get("/ticker/NVDA/evidence")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "insufficient_data"
        assert body["chunk_count"] == 0

    def test_evidence_endpoint_normalises_ticker(self, client):
        """Ticker is normalised before evidence lookup."""
        mock_output = SynthesisOutput(ticker="NVDA", chunk_count=0, status="insufficient_data")

        with patch("app.rag.evidence.build_evidence", return_value=mock_output) as mock_build:
            response = client.get("/ticker/nvda/evidence")

        assert response.status_code == 200
        mock_build.assert_called_once()

    def test_evidence_endpoint_with_full_output(self, client):
        """Evidence endpoint maps SynthesisOutput fields to EvidenceBlock."""
        from app.rag.synthesis import EvidenceItem

        mock_output = SynthesisOutput(
            ticker="AAPL",
            bullish_drivers=[EvidenceItem(claim="Strong services growth.", chunk_ids=[1])],
            bearish_risks=[EvidenceItem(claim="China headwinds.", chunk_ids=[2])],
            catalysts=[],
            news_alignment="Positive.",
            red_flags=[],
            chunk_count=2,
            status="ok",
        )

        with patch("app.rag.evidence.build_evidence", return_value=mock_output):
            response = client.get("/ticker/AAPL/evidence")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert len(body["bullish_drivers"]) == 1
        assert body["bullish_drivers"][0]["claim"] == "Strong services growth."
        assert body["bullish_drivers"][0]["chunk_ids"] == [1]

    def test_evidence_endpoint_invalid_ticker_returns_422(self, client):
        response = client.get("/ticker/THISISTOOLONG/evidence")
        assert response.status_code == 422

    def test_evidence_endpoint_maps_provider_runtime_error_to_502(self, client):
        with patch("app.rag.evidence.build_evidence", side_effect=RuntimeError("vertex down https://secret.invalid")):
            response = client.get("/ticker/NVDA/evidence")

        assert response.status_code == 502
        assert response.json()["detail"] == "evidence_synthesis_unavailable"
        assert "secret.invalid" not in response.text

    def test_evidence_endpoint_maps_fail_loud_value_error_and_sdk_exceptions_to_502(self, client):
        class _VertexGatewayError(Exception):
            pass

        for exc in (
            ValueError("Gemini returned invalid JSON for NVDA https://internal.invalid"),
            _VertexGatewayError("503 upstream vertex timeout Bearer token-secret-123"),
        ):
            with patch("app.rag.evidence.build_evidence", side_effect=exc):
                response = client.get("/ticker/NVDA/evidence")

            assert response.status_code == 502
            assert response.json()["detail"] == "evidence_synthesis_unavailable"
            assert "internal.invalid" not in response.text
            assert "token-secret-123" not in response.text

    def test_evidence_endpoint_maps_sqlalchemy_error_to_503_and_preserves_http_exception(self, client):
        from fastapi import HTTPException
        from sqlalchemy.exc import OperationalError

        db_exc = OperationalError(
            "SELECT 1",
            {},
            Exception("postgresql://user:dbsecret@cloudsql.internal/forseti"),
        )
        with patch("app.rag.evidence.build_evidence", side_effect=db_exc):
            res_503 = client.get("/ticker/NVDA/evidence")

        assert res_503.status_code == 503
        assert res_503.json()["detail"] == "database_unavailable"
        assert "dbsecret" not in res_503.text
        assert "cloudsql.internal" not in res_503.text

        with patch("app.rag.evidence.build_evidence", side_effect=HTTPException(status_code=404, detail="missing")):
            res_404 = client.get("/ticker/NVDA/evidence")

        assert res_404.status_code == 404
        assert res_404.json()["detail"] == "missing"


class TestAnalyzeErrorMapping:
    def test_analyze_maps_time_stop_error_to_503_and_redacts_workflow_error(self, client, monkeypatch):
        from sqlalchemy.exc import OperationalError

        from agents.orchestration.workflow import GoogleWorkflowError
        from app.main import get_analysis_engine
        from app.services.time_stop import TimeStopCalculationError

        class _TimeStopPipeline:
            def analyze(self, request):
                del request
                raise TimeStopCalculationError("calendar gap")

        class _WorkflowErrorPipeline:
            def analyze(self, request):
                del request
                raise GoogleWorkflowError("upstream failed at https://internal.example/run Bearer secret123")

        class _DbErrorPipeline:
            def analyze(self, request):
                del request
                raise OperationalError(
                    "SELECT 1",
                    {},
                    Exception("postgresql://app:topsecret@10.0.0.5/forseti"),
                )

        app.dependency_overrides[get_analysis_engine] = lambda: object()
        try:
            monkeypatch.setattr("app.main.select_pipeline", lambda *args, **kwargs: _TimeStopPipeline())
            res_503 = client.post("/analyze", json={"ticker": "NVDA"})
            assert res_503.status_code == 503
            assert res_503.json()["detail"] == "time_stop_calculation_failed"

            monkeypatch.setattr("app.main.select_pipeline", lambda *args, **kwargs: _DbErrorPipeline())
            res_db = client.post("/analyze", json={"ticker": "NVDA"})
            assert res_db.status_code == 503
            assert res_db.json()["detail"] == "database_unavailable"
            assert "topsecret" not in res_db.text
            assert "10.0.0.5" not in res_db.text

            monkeypatch.setattr("app.main.select_pipeline", lambda *args, **kwargs: _WorkflowErrorPipeline())
            res_502 = client.post("/analyze", json={"ticker": "NVDA"})
            assert res_502.status_code == 502
            assert "internal.example" not in res_502.text
            assert "secret123" not in res_502.text
        finally:
            app.dependency_overrides.clear()

    def test_agentic_pipeline_wraps_embedding_init_failure_into_redacted_502(self, client, monkeypatch):
        from agents.config import load_agent_config
        from app.main import get_analysis_engine
        from app.schemas.analyze import AnalyzeRequest
        from app.services.pipeline import AgenticPipeline
        from app.settings import Settings

        def _broken_embedding_client():
            raise RuntimeError("vertex embedding init failed at https://vertex.invalid Bearer embed-secret")

        monkeypatch.setattr("app.services.pipeline.build_configured_embedding_client", _broken_embedding_client)
        config = load_agent_config(Settings(_env_file=None, PIPELINE_MODE="agentic"))
        pipeline = AgenticPipeline(config=config, engine=object())

        app.dependency_overrides[get_analysis_engine] = lambda: object()
        try:
            monkeypatch.setattr("app.main.select_pipeline", lambda *args, **kwargs: pipeline)
            response = client.post("/analyze", json=AnalyzeRequest(ticker="NVDA").model_dump())
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 502
        assert response.json()["detail"].startswith("google_workflow_failed:")
        assert "vertex.invalid" not in response.text
        assert "embed-secret" not in response.text


class TestAnalyzeResponseIncludesEvidence:
    def test_analyze_response_has_evidence_field(self, client):
        """The analyze response schema includes an optional evidence field."""
        from app.schemas.analyze import AnalyzeResponse

        fields = AnalyzeResponse.model_fields
        assert "evidence" in fields
