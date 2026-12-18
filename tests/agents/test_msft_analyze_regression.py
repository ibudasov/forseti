"""End-to-end offline regression test for the MSFT /analyze?include_trace=true scenario."""
from __future__ import annotations

import json
import re
import socket
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from fastapi.testclient import TestClient
from sqlmodel import Session

import agents.config as agent_config_module
import agents.orchestration.workflow as workflow_module
import app.main as main_module
import app.rag.embedding as embedding_module
import app.services.critic as critic_module
import app.services.decision_synthesizer as synthesizer_module
import app.services.fundamental_analyst as fundamental_analyst_module
import app.services.pipeline as pipeline_module
import app.services.technical_analyst as technical_analyst_module
from app.db.models import (
    DocumentChunk,
    Fundamental,
    FundamentalObservation,
    MacroDaily,
    PriceBar,
    Security,
    SourceQualityTier,
    SourceType,
    TechnicalFeature,
)
from app.db.repository import (
    upsert_fundamental,
    upsert_fundamental_observations,
    upsert_price_bars,
    upsert_technical_feature,
)
from app.main import app, get_analysis_engine
from app.rag.embedding import MockEmbeddingClient
from app.services.critic import Critic, ModelOutput as CriticModelOutput
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput as SynthesizerModelOutput
from app.services.fundamental_analyst import FundamentalAnalyst, ModelOutput as FundamentalModelOutput
from app.services.technical_analyst import ModelOutput as TechnicalModelOutput, TechnicalAnalyst
from app.settings import Settings


class _ScriptedFundamentalModel:
    model_name = "offline-fundamental"

    def generate(self, prompt: str) -> FundamentalModelOutput:
        request = json.loads(prompt.split("FundamentalAnalysisRequest:\n", maxsplit=1)[1])
        metric_id = request["deterministic_result"]["metrics"][0]["metric_id"]
        chunk_id = request["evidence_chunks"][0]["chunk_id"]
        payload = {
            "schema_version": "1.0",
            "run_id": request["run_id"],
            "context_hash": request["context_hash"],
            "agent_name": "fundamental_analyst",
            "status": "completed",
            "overall_signal": "positive",
            "proposed_score_adjustment": 0,
            "findings": [
                {
                    "finding_id": "f1",
                    "category": "growth_quality",
                    "direction": "positive",
                    "materiality": "high",
                    "claim": "Cloud demand supports durable revenue growth.",
                    "metric_ids": [metric_id],
                    "chunk_ids": [chunk_id],
                }
            ],
            "contradictions": [],
            "material_red_flags": [],
            "evidence_coverage": 0.8,
            "missing_information": [
                "Earnings release data",
                "Filing risk data",
                "Management did not disclose FY27 capex breakdown",
            ],
            "summary": "Core fundamentals and filing evidence remain supportive.",
        }
        return FundamentalModelOutput(text=json.dumps(payload), token_usage={"total_token_count": 12})


class _ScriptedTechnicalModel:
    model_name = "offline-technical"

    def __init__(self, captured_requests: list[dict]) -> None:
        self._captured_requests = captured_requests

    def generate(self, prompt: str) -> TechnicalModelOutput:
        request = json.loads(prompt.split("TechnicalAnalysisRequest:\n", maxsplit=1)[1])
        self._captured_requests.append(request)
        metric_id = next(
            fact["metric_id"] for fact in request["facts"] if fact["name"] == "dist_sma50_pct"
        )
        payload = {
            "schema_version": "1.0",
            "run_id": request["run_id"],
            "context_hash": request["context_hash"],
            "agent_name": "technical_analyst",
            "status": "completed",
            "overall_signal": "positive",
            "trend_state": "uptrend",
            "momentum_state": "stable",
            "proposed_score_adjustment": 0,
            "findings": [
                {
                    "finding_id": "t1",
                    "category": "trend",
                    "direction": "positive",
                    "materiality": "medium",
                    "claim": "Price holds cleanly above the 50-day SMA.",
                    "metric_ids": [metric_id],
                }
            ],
            "contradictions": [],
            "risk_flags": [],
            "missing_information": [],
            "summary": "Uptrend remains intact above key moving averages.",
        }
        return TechnicalModelOutput(text=json.dumps(payload), token_usage={"total_token_count": 10})


class _ScriptedSynthesizerModel:
    model_name = "offline-synthesizer"

    def generate(self, prompt: str) -> SynthesizerModelOutput:
        request = json.loads(prompt.split("DecisionSynthesisRequest:\n", maxsplit=1)[1])
        metric_id = request["known_metric_ids"][0]
        chunk_id = request["known_chunk_ids"][0]
        payload = {
            "schema_version": "1.0",
            "run_id": request["run_id"],
            "context_hash": request["context_hash"],
            "proposed_decision": request["baseline_decision"],
            "confidence": request["baseline_confidence"],
            "thesis": "Revenue growth of 0.18 exceeds the deterministic threshold with an intact uptrend.",
            "key_reasons": [
                {
                    "claim": "Cloud demand supports durable revenue growth.",
                    "metric_ids": [metric_id],
                    "chunk_ids": [chunk_id],
                    "warning_codes": [],
                }
            ],
            "key_risks": [
                {
                    "claim": "Elevated cloud capex could pressure margins if enterprise demand moderates.",
                    "metric_ids": [metric_id],
                    "chunk_ids": [chunk_id],
                    "warning_codes": [],
                }
            ],
            "what_would_change": [
                {
                    "claim": "Downgrade if revenue growth decelerates or price breaks below the 50-day SMA.",
                    "metric_ids": [metric_id],
                    "chunk_ids": [],
                    "warning_codes": [],
                }
            ],
        }
        return SynthesizerModelOutput(text=json.dumps(payload), token_usage={"total_token_count": 14})


class _ScriptedCriticModel:
    model_name = "offline-critic"

    def generate(self, prompt: str) -> CriticModelOutput:
        run_id_match = re.search(r'"run_id":\s*"([^"]+)"', prompt)
        context_hash_match = re.search(r'"context_hash":\s*"([^"]+)"', prompt)
        assert run_id_match is not None
        assert context_hash_match is not None
        payload = {
            "schema_version": "1.0",
            "run_id": run_id_match.group(1),
            "context_hash": context_hash_match.group(1),
            "agent_name": "critic_guardrail",
            "status": "completed",
            "verdict": "accept",
            "objections": [],
            "proposed_decision": None,
            "proposed_confidence_penalty": 0.0,
            "revision_instructions": "",
            "revision_objection_ids": [],
            "revision_targets": [],
            "summary": "Draft is grounded and complies with deterministic guardrails.",
        }
        return CriticModelOutput(text=json.dumps(payload), token_usage={"total_token_count": 8})


def _poison_network(monkeypatch) -> None:
    def _reject_network(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden in offline regression tests.")

    monkeypatch.setattr(socket.socket, "connect", _reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject_network)


def _seed_msft_scenario(db_engine) -> None:
    today = datetime.now(timezone.utc).date()
    with Session(db_engine) as session:
        security = Security(ticker="MSFT", name="Microsoft Corporation", exchange="NASDAQ", sector_tag="ai")
        session.add(security)
        session.commit()
        session.refresh(security)

    # 270 bars ending today: first 250 bars rise monotonically so SMA50 > SMA200 throughout
    # the last 61 bars (days_since_sma_cross is None), with a 60-bar swing high at 560 so
    # deterministic risk math passes (risk_reward >= 1.5, decision == "trade"). No EarningsEvent
    # is seeded so days_to_earnings is None.
    start_date = today - timedelta(days=269)
    bars = []
    for idx in range(270):
        close = Decimal("210") + Decimal(idx) if idx < 250 else Decimal("476")
        high = Decimal("560") if idx == 230 else close + Decimal("3")
        low = Decimal("455") if idx == 250 else close - Decimal("3")
        bars.append(
            PriceBar(
                security_id=security.id,
                bar_date=start_date + timedelta(days=idx),
                open=close - Decimal("1"),
                high=high,
                low=low,
                close=close,
                volume=1_500_000 + idx * 1_000,
            )
        )
    upsert_price_bars(bars, engine=db_engine)
    upsert_technical_feature(
        TechnicalFeature(
            security_id=security.id,
            as_of_date=today,
            rsi_14=Decimal("58.0000"),
            sma_50=Decimal("454.5000"),
            sma_200=Decimal("379.5000"),
            volume_trend=Decimal("1.3200"),
        ),
        engine=db_engine,
    )
    period_end = today - timedelta(days=30)
    upsert_fundamental(
        Fundamental(
            security_id=security.id,
            as_of_date=period_end,
            revenue_growth=Decimal("0.18"),
            fcf=Decimal("66987000000.00"),
            debt_to_equity=Decimal("0.09"),
            eps_trend=Decimal("4.31"),
            margins=Decimal("0.40"),
            raw_payload={"source": "seed"},
        ),
        engine=db_engine,
    )
    upsert_fundamental_observations(
        [
            FundamentalObservation(
                security_id=security.id,
                metric_name="revenue_growth_yoy",
                value=Decimal("0.18"),
                unit="ratio",
                period_start=period_end - timedelta(days=364),
                period_end=period_end,
                fiscal_year=period_end.year,
                fiscal_period="FY",
                form_type="10-K",
                filed_at=period_end + timedelta(days=15),
                accession_number="0001193125-26-323660",
                source_concept="Revenues",
                source_url="sec://msft/10k",
                is_derived=True,
            )
        ],
        engine=db_engine,
    )
    with Session(db_engine) as session:
        session.add(MacroDaily(obs_date=today, vix=Decimal("18.380"), eur_usd=Decimal("1.10")))
        # Seed filing_business, filing_mda, and company_news while omitting earnings_release and
        # filing_risk so source_types_missing is non-empty even while evidence supports completion.
        session.add_all(
            [
                DocumentChunk(
                    ticker="MSFT",
                    source_type=SourceType.filing_business,
                    document_id="msft-10k-biz",
                    source_url="https://example.com/msft/biz",
                    publisher="SEC",
                    title="MSFT 10-K Business",
                    source_quality_tier=SourceQualityTier.primary_regulatory,
                    source_hash="msft-hash-biz",
                    published_at=datetime.now(timezone.utc) - timedelta(days=10),
                    chunk_index=0,
                    text="Microsoft Intelligent Cloud and enterprise AI demand grew strongly.",
                    embedding=[0.0] * 768,
                ),
                DocumentChunk(
                    ticker="MSFT",
                    source_type=SourceType.filing_mda,
                    document_id="msft-10k-mda",
                    source_url="https://example.com/msft/mda",
                    publisher="SEC",
                    title="MSFT 10-K MD&A",
                    source_quality_tier=SourceQualityTier.primary_regulatory,
                    source_hash="msft-hash-mda",
                    published_at=datetime.now(timezone.utc) - timedelta(days=10),
                    chunk_index=0,
                    text="Operating income expanded with strong Azure adoption and disciplined costs.",
                    embedding=[0.0] * 768,
                ),
                DocumentChunk(
                    ticker="MSFT",
                    source_type=SourceType.company_news,
                    document_id="msft-news-1",
                    source_url="https://example.com/msft/news",
                    publisher="Reuters",
                    title="MSFT Cloud Update",
                    source_quality_tier=SourceQualityTier.secondary_reputable,
                    source_hash="msft-hash-news",
                    published_at=datetime.now(timezone.utc) - timedelta(days=2),
                    chunk_index=0,
                    text="Enterprise AI workloads continued accelerating across commercial bookings.",
                    embedding=[0.0] * 768,
                ),
            ]
        )
        session.commit()


def _configure_offline_agentic_app(monkeypatch, captured_tech_requests: list[dict]) -> None:
    settings = Settings(
        _env_file=None,
        PIPELINE_MODE="agentic",
        FUNDAMENTAL_AGENT_MODE="enforced",
        TECHNICAL_AGENT_MODE="enforced",
        CRITIC_MODE="enforced",
        VERTEX_AI_PROJECT=None,
        DEBUG_LLM_IO=False,
    )
    for mod in (
        main_module,
        agent_config_module,
        workflow_module,
        embedding_module,
        fundamental_analyst_module,
        technical_analyst_module,
        synthesizer_module,
        critic_module,
    ):
        monkeypatch.setattr(mod, "get_settings", lambda: settings)

    monkeypatch.setattr(
        pipeline_module,
        "build_configured_embedding_client",
        lambda: MockEmbeddingClient(dimension=768),
    )
    monkeypatch.setattr(
        workflow_module,
        "FundamentalAnalyst",
        lambda: FundamentalAnalyst(model_port=_ScriptedFundamentalModel(), max_retries=0),
    )
    monkeypatch.setattr(
        workflow_module,
        "TechnicalAnalyst",
        lambda: TechnicalAnalyst(model_port=_ScriptedTechnicalModel(captured_tech_requests), max_retries=0),
    )
    monkeypatch.setattr(
        workflow_module,
        "DecisionSynthesizer",
        lambda: DecisionSynthesizer(model_port=_ScriptedSynthesizerModel(), max_retries=0),
    )
    monkeypatch.setattr(
        workflow_module,
        "Critic",
        lambda: Critic(model_port=_ScriptedCriticModel(), max_retries=0),
    )


def test_msft_analyze_include_trace_offline_regression(db_engine, monkeypatch):
    _poison_network(monkeypatch)
    _seed_msft_scenario(db_engine)
    captured_tech_requests: list[dict] = []
    _configure_offline_agentic_app(monkeypatch, captured_tech_requests)

    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    try:
        client = TestClient(app)
        response = client.post("/analyze?include_trace=true", json={"ticker": "MSFT"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()

    assert body["ticker"] == "MSFT"
    assert body["decision"] == "trade"
    assert body["evidence"] is None
    assert body["trace"]["as_of_date"] is None
    assert body["trace"]["as_of_date_source"] is None

    assert len(captured_tech_requests) == 1
    tech_req = captured_tech_requests[0]
    assert tech_req["coverage"]["required_facts_missing"] == []
    tech_facts = {fact["name"]: fact["value"] for fact in tech_req["facts"]}
    assert tech_facts["days_since_sma_cross"] is None
    assert tech_facts["days_to_earnings"] is None

    tech_effect = body["technical_agent_effect"]
    assert tech_effect["accepted"] is True
    assert tech_effect["assessment_status"] == "completed"
    assert "insufficient_coverage" not in tech_effect["reason_codes"]
    assert "assessment_invalid" not in tech_effect["reason_codes"]
    assert "fact:days_since_sma_cross" not in tech_effect["missing_information"]

    step6 = next(step for step in body["trace"]["steps"] if step["sequence"] == 6)
    assert step6["agent_name"] == "technical_analyst"
    assert step6["status"] == "completed"

    fund_effect = body["fundamental_agent_effect"]
    assert fund_effect["accepted"] is True
    assert fund_effect["assessment_status"] == "completed"
    assert set(fund_effect["source_types_missing"]) >= {"earnings_release", "filing_risk"}
    assert "Earnings release data" not in fund_effect["missing_information"]
    assert "Filing risk data" not in fund_effect["missing_information"]
    assert fund_effect["missing_information"] == ["Management did not disclose FY27 capex breakdown"]

    step7 = next(
        step
        for step in body["trace"]["steps"]
        if step["sequence"] == 7 and step["agent_name"] == "fundamental_analyst"
    )
    assert "Earnings release data" not in step7["output"]["missing_information"]
    assert "Filing risk data" not in step7["output"]["missing_information"]

    memo = body["memo"]
    assert len(memo["key_risks"]) >= 1
    assert len(memo["what_would_change"]) >= 1
    assert all(
        item["metric_ids"] or item["chunk_ids"] or item["warning_codes"]
        for item in [*memo["key_reasons"], *memo["key_risks"], *memo["what_would_change"]]
    )
    assert body["trace"]["synthesizer_effect"]["fallback_used"] is False
