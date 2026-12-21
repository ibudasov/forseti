"""Offline and integration tests for GET /universe and conversational OpenAPI snapshot."""
from __future__ import annotations

from collections import deque
import copy
from datetime import date
import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import func
from sqlmodel import Session, select

from app.db.models import Recommendation, SectorTag, Security
from app.ingestion.universe import seed_universe
from app.main import app, get_analysis_engine
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.universe import UniverseResponse
from scripts.export_conversational_openapi import (
    DEFAULT_OUTPUT_PATH,
    HTTP_METHODS,
    TARGET_OPERATION_IDS,
    build_filtered_openapi_spec,
    export_openapi_snapshot,
    main as export_main,
    render_openapi_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = REPO_ROOT / "conversational_agent" / "openapi.json"
EXPECTED_OPERATIONS = {
    ("post", "/analyze", "analyze_ticker"),
    ("get", "/ticker/{symbol}", "get_ticker"),
    ("get", "/ticker/{symbol}/evidence", "get_ticker_evidence"),
    ("get", "/runs/{run_id}", "get_run"),
    ("get", "/screening", "run_screening"),
    ("get", "/universe", "list_universe"),
}
EXCLUDED_PATHS = {
    "/",
    "/health",
    "/healthz",
    "/live",
    "/livez",
    "/diagnostics/universe",
    "/backtests/run",
    "/backtests/trade-snapshots",
    "/macro/latest",
}


@pytest.fixture
def db_client(db_engine):
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _iter_refs(node: object) -> list[str]:
    refs: list[str] = []
    stack: list[object] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            ref_value = current.get("$ref")
            if isinstance(ref_value, str):
                refs.append(ref_value)
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return refs


class TestUniverseEndpointOffline:
    def test_get_universe_offline_empty_returns_zero_items(self, monkeypatch):
        sentinel_engine = object()
        captured_engines: list[object] = []

        def fake_list_active(*, engine=None):
            captured_engines.append(engine)
            return []

        app.dependency_overrides[get_analysis_engine] = lambda: sentinel_engine
        monkeypatch.setattr("app.main.list_active_securities", fake_list_active)
        try:
            response = TestClient(app).get("/universe")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json() == {"universe_size": 0, "items": []}
        assert captured_engines == [sentinel_engine]

    def test_get_universe_offline_serializes_items_without_analysis_or_rag_queries(self, monkeypatch):
        sentinel_engine = object()
        rows = [
            Security(ticker="ASML", name="ASML Holding", exchange="NASDAQ", sector_tag=SectorTag.ai),
            Security(ticker="RHM", name="Rheinmetall", exchange="XETR", sector_tag=SectorTag.defence),
            Security(ticker="RKLB", name="Rocket Lab", exchange="NASDAQ", sector_tag=SectorTag.space),
        ]

        def fail_if_called(*_args, **_kwargs):
            pytest.fail("GET /universe must not invoke analysis, profile, screening, or RAG queries")

        app.dependency_overrides[get_analysis_engine] = lambda: sentinel_engine
        monkeypatch.setattr("app.main.list_active_securities", lambda *, engine=None: rows)
        monkeypatch.setattr("app.services.analyzer.analyze", fail_if_called)
        monkeypatch.setattr("app.services.ticker_profile.build_ticker_profile", fail_if_called)
        monkeypatch.setattr("app.services.screening.run_screening", fail_if_called)
        monkeypatch.setattr("app.rag.evidence.build_evidence", fail_if_called)
        try:
            response = TestClient(app).get("/universe")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200
        body = response.json()
        assert body == {
            "universe_size": 3,
            "items": [
                {"ticker": "ASML", "name": "ASML Holding", "exchange": "NASDAQ", "sector_tag": "ai"},
                {"ticker": "RHM", "name": "Rheinmetall", "exchange": "XETR", "sector_tag": "defence"},
                {"ticker": "RKLB", "name": "Rocket Lab", "exchange": "NASDAQ", "sector_tag": "space"},
            ],
        }
        UniverseResponse(**body)


class TestUniverseEndpointDatabase:
    def test_get_universe_empty_db_returns_zero_items(self, db_client):
        response = db_client.get("/universe")
        assert response.status_code == 200
        body = response.json()
        assert body == {"universe_size": 0, "items": []}
        UniverseResponse(**body)

    def test_get_universe_only_inactive_rows_returns_zero_items(self, db_client, db_engine):
        with Session(db_engine) as session:
            session.add(
                Security(
                    ticker="DEAD1",
                    name="Inactive Corp",
                    exchange="NYSE",
                    sector_tag=SectorTag.ai,
                    is_active=False,
                )
            )
            session.commit()

        response = db_client.get("/universe")
        assert response.status_code == 200
        assert response.json() == {"universe_size": 0, "items": []}

    def test_get_universe_returns_active_sorted_by_ticker_and_excludes_inactive(self, db_client, db_engine):
        with Session(db_engine) as session:
            session.add_all(
                [
                    Security(ticker="ZBRA", name="Zebra Tech", exchange="NASDAQ", sector_tag=SectorTag.robotics),
                    Security(ticker="AAPL", name="Apple Inc", exchange="NASDAQ", sector_tag=SectorTag.ai),
                    Security(ticker="DEAD1", name="Dead One", exchange="NYSE", sector_tag=SectorTag.defence, is_active=False),
                    Security(ticker="CCJ", name="Cameco", exchange="NYSE", sector_tag=SectorTag.nuclear),
                ]
            )
            session.commit()

        response = db_client.get("/universe")
        assert response.status_code == 200
        body = response.json()
        validated = UniverseResponse(**body)
        assert validated.universe_size == 3
        assert [item["ticker"] for item in body["items"]] == ["AAPL", "CCJ", "ZBRA"]
        assert [item["sector_tag"] for item in body["items"]] == ["ai", "nuclear", "robotics"]
        assert "DEAD1" not in {item["ticker"] for item in body["items"]}

        with Session(db_engine) as session:
            rec_count = session.exec(select(func.count()).select_from(Recommendation)).one()
        assert rec_count == 0

    def test_get_universe_returns_all_68_seeded_securities_across_13_sectors(self, db_client, db_engine):
        assert seed_universe(db_engine) == 68

        response = db_client.get("/universe")
        assert response.status_code == 200
        body = response.json()
        validated = UniverseResponse(**body)
        assert validated.universe_size == 68
        neocloud_tickers = {
            item["ticker"] for item in body["items"] if item["sector_tag"] == SectorTag.neocloud.value
        }
        assert neocloud_tickers == {"CRWV", "NBIS", "WYFI", "IREN", "APLD", "CORZ", "WULF", "CIFR"}
        assert {item["sector_tag"] for item in body["items"]} == {sector.value for sector in SectorTag}


class TestConversationalOpenAPISnapshot:
    def test_live_app_openapi_exposes_operation_ids_descriptions_and_schemas(self):
        spec = app.openapi()
        paths = spec["paths"]

        found = set()
        for path, path_item in paths.items():
            for method, operation in path_item.items():
                if method.lower() in HTTP_METHODS and operation.get("operationId") in TARGET_OPERATION_IDS:
                    found.add((method.lower(), path, operation["operationId"]))
                    assert isinstance(operation.get("description"), str)
                    assert operation["description"].strip() != ""

        assert found == EXPECTED_OPERATIONS
        run_schema = paths["/runs/{run_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert run_schema == {"$ref": "#/components/schemas/AnalysisTrace"}
        universe_schema = paths["/universe"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert universe_schema == {"$ref": "#/components/schemas/UniverseResponse"}

    def test_openapi_snapshot_exists_and_exposes_only_target_operations(self):
        assert SNAPSHOT_PATH.is_file(), f"Missing snapshot at {SNAPSHOT_PATH}"
        spec = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

        assert set(spec["paths"].keys()) == {path for _, path, _ in EXPECTED_OPERATIONS}
        for excluded_path in EXCLUDED_PATHS:
            assert excluded_path not in spec["paths"]

        operations = {
            (method.lower(), path, op["operationId"])
            for path, path_item in spec["paths"].items()
            for method, op in path_item.items()
            if method.lower() in HTTP_METHODS
        }
        assert operations == EXPECTED_OPERATIONS

        run_schema = spec["paths"]["/runs/{run_id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert run_schema == {"$ref": "#/components/schemas/AnalysisTrace"}
        universe_schema = spec["paths"]["/universe"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        assert universe_schema == {"$ref": "#/components/schemas/UniverseResponse"}
        assert "AnalysisTrace" in spec["components"]["schemas"]
        assert "UniverseResponse" in spec["components"]["schemas"]
        assert "account_size_eur" in spec["components"]["schemas"]["AnalyzeResponse"]["properties"]
        assert "account_size_eur" in spec["components"]["schemas"]["ScreeningResponse"]["properties"]
        sector_enum = spec["components"]["schemas"]["SectorTag"]["enum"]
        assert "neocloud" in sector_enum
        assert set(sector_enum) == {sector.value for sector in SectorTag}
        assert len(sector_enum) == 13

    def test_openapi_snapshot_has_no_dangling_refs_or_unreferenced_schemas(self):
        spec = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        components = spec.get("components", {})

        reachable: set[tuple[str, str]] = set()
        queue: deque[str] = deque(_iter_refs(spec["paths"]))
        while queue:
            ref = queue.popleft()
            assert ref.startswith("#/components/"), f"Unexpected $ref format: {ref}"
            section, name = ref[len("#/components/"):].split("/", 1)
            assert section in components and name in components[section], f"Dangling $ref: {ref}"
            key = (section, name)
            if key not in reachable:
                reachable.add(key)
                queue.extend(_iter_refs(components[section][name]))

        declared = {
            (section, name)
            for section, entries in components.items()
            for name in entries
        }
        assert reachable == declared

        schemas = components.get("schemas", {})
        for diagnostic_schema in ("UniverseDiagnosticsResponse", "UniverseDiagnosticsItem", "UniverseCoverage"):
            assert diagnostic_schema not in schemas

    def test_openapi_snapshot_matches_filtered_app_openapi_with_zero_drift(self):
        snapshot_text = SNAPSHOT_PATH.read_text(encoding="utf-8")
        snapshot_dict = json.loads(snapshot_text)

        expected_dict = build_filtered_openapi_spec(app.openapi())
        expected_text = render_openapi_json(expected_dict)

        assert snapshot_dict == expected_dict
        assert snapshot_text == expected_text

    def test_export_script_check_mode_passes_and_detects_drift(self, tmp_path):
        assert DEFAULT_OUTPUT_PATH == SNAPSHOT_PATH
        assert export_main(["--check"]) == 0

        missing_path = tmp_path / "missing.json"
        assert export_openapi_snapshot(output_path=missing_path, check=True) == 1

        drifted_path = tmp_path / "drifted.json"
        drifted_path.write_text("{}\n", encoding="utf-8")
        assert export_openapi_snapshot(output_path=drifted_path, check=True) == 1

        written_path = tmp_path / "out.json"
        assert export_main(["--output", str(written_path)]) == 0
        assert export_main(["--output", str(written_path), "--check"]) == 0
        assert written_path.read_text(encoding="utf-8") == SNAPSHOT_PATH.read_text(encoding="utf-8")

    def test_build_filtered_openapi_spec_rejects_missing_ops_and_dangling_refs(self):
        with pytest.raises(ValueError, match="Missing target operationIds"):
            build_filtered_openapi_spec({"openapi": "3.1.0", "paths": {}})

        raw_spec = copy.deepcopy(app.openapi())
        raw_spec["components"]["schemas"].pop("UniverseResponse")
        with pytest.raises(ValueError, match="Dangling component"):
            build_filtered_openapi_spec(raw_spec)
        assert "UniverseResponse" in app.openapi()["components"]["schemas"]


class TestScreeningVerboseFieldsAndSchema:
    def test_screening_verbose_populates_reasons_and_time_stop_at_only_when_verbose(
        self,
        db_client,
        db_engine,
        monkeypatch,
    ):
        with Session(db_engine) as session:
            session.add(Security(ticker="NVDA", name="NVIDIA", exchange="NASDAQ", sector_tag=SectorTag.ai))
            session.commit()

        def fake_analyze(symbol, engine=None, today=None):
            return AnalyzeResponse(
                ticker=symbol,
                decision="trade",
                time_stop_at=date(2026, 4, 15),
                entry_range=(100.0, 104.0),
                stop_loss=95.0,
                take_profit=(115.0, 120.0),
                risk_reward=2.0,
                position_size_eur=500.0,
                confidence=0.9,
                reasons=["revenue_growth: 0.25 > 0.15 min", "close_vs_sma50: 102.00 > sma_50: 95.00"],
                warnings=[],
                engine_version="v1.rules.0",
                trace_id="",
                diagnosis=DecisionDiagnosis(
                    stage="checklist",
                    rule_id="checklist_passed",
                    detail="score 10/11, missing: none",
                    checklist_score=10,
                    missing_data=[],
                    debug_reason="checklist/checklist_passed: score 10/11, missing: none",
                ),
            )

        monkeypatch.setattr("app.services.analyzer.analyze", fake_analyze)

        compact = db_client.get("/screening").json()["items"][0]
        assert compact["diagnosis"] is None
        assert compact["reasons"] is None
        assert compact["time_stop_at"] is None

        verbose = db_client.get("/screening?verbose=true").json()["items"][0]
        assert verbose["diagnosis"] is not None
        assert verbose["reasons"] == [
            "revenue_growth: 0.25 > 0.15 min",
            "close_vs_sma50: 102.00 > sma_50: 95.00",
        ]
        assert verbose["time_stop_at"] == "2026-04-15"
