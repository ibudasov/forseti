from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from app.db.models import DocumentChunk, SectorTag, SourceQualityTier, SourceType
from app.db.repository import upsert_document_chunks
from app.rag import coverage as coverage_module
from app.rag.coverage import build_coverage_report
from app.rag.ingestion.base import IngestionResult, SourceCoverage


def test_build_coverage_report_combines_stored_and_live_results(db_engine, monkeypatch):
    chunk = DocumentChunk(
        ticker="NVDA",
        source_type=SourceType.filing_business,
        document_id="sec:0001",
        source_url="https://example.com/10k",
        publisher="Example Corp",
        title="NVDA 10-K Business",
        form_type="10-K",
        accession_number="0001",
        period_end=datetime(2025, 12, 31, tzinfo=timezone.utc).date(),
        source_quality_tier=SourceQualityTier.primary_regulatory,
        source_hash="hash-10k",
        published_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
        ingested_at=datetime(2026, 9, 12, tzinfo=timezone.utc),
        chunk_index=0,
        text="Business section text",
        embedding=[0.0] * 768,
    )
    upsert_document_chunks([chunk], engine=db_engine)
    monkeypatch.setattr(
        "app.rag.coverage._live_coverage",
        lambda ticker, engine=None: {
            SourceType.filing_business.value: SourceCoverage(
                ticker=ticker,
                source_type=SourceType.filing_business,
                source_quality_tier=SourceQualityTier.primary_regulatory,
                status="available",
                detail="section_extracted:10-K",
                document_count=1,
                latest_published_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            ),
            SourceType.earnings_call_transcript.value: SourceCoverage(
                ticker=ticker,
                source_type=SourceType.earnings_call_transcript,
                source_quality_tier=SourceQualityTier.unknown,
                status="unavailable",
                detail="earnings_call_transcript_unavailable",
            ),
        },
    )

    report = build_coverage_report("NVDA", live=True, engine=db_engine)

    business_row = next(row for row in report["sources"] if row["source_type"] == SourceType.filing_business.value)
    transcript_row = next(
        row for row in report["sources"] if row["source_type"] == SourceType.earnings_call_transcript.value
    )
    assert business_row["chunk_count"] == 1
    assert business_row["status"] == "available"
    assert transcript_row["status"] == "unavailable"


def test_build_coverage_report_live_accepts_string_enum_and_missing_sector_tag(monkeypatch):
    captured_sectors: list[str] = []

    class _StubIngestor:
        def __init__(self, source_type: SourceType, tier: SourceQualityTier, detail: str) -> None:
            self._source_type = source_type
            self._tier = tier
            self._detail = detail

        def fetch(self, ticker: str) -> IngestionResult:
            return IngestionResult(
                documents=[],
                coverage=[
                    SourceCoverage(
                        ticker=ticker,
                        source_type=self._source_type,
                        source_quality_tier=self._tier,
                        status="available",
                        detail=self._detail,
                    )
                ],
            )

    class _StubSectorIngestor(_StubIngestor):
        def __init__(self, sector: str) -> None:
            captured_sectors.append(sector)
            super().__init__(SourceType.sector_news, SourceQualityTier.secondary_reputable, f"sector:{sector}")

    monkeypatch.setattr(coverage_module, "summarize_document_coverage", lambda ticker, engine=None: [])
    monkeypatch.setattr(
        coverage_module,
        "get_settings",
        lambda: SimpleNamespace(EDGAR_USER_AGENT="Forseti/test", EARNINGS_TRANSCRIPT_URL_TEMPLATE=None),
    )
    monkeypatch.setattr(
        coverage_module,
        "SECEdgarIngestor",
        lambda user_agent: _StubIngestor(SourceType.filing_risk, SourceQualityTier.primary_regulatory, "edgar_ok"),
    )
    monkeypatch.setattr(
        coverage_module,
        "CompanyNewsIngestor",
        lambda: _StubIngestor(SourceType.company_news, SourceQualityTier.secondary_reputable, "news_ok"),
    )
    monkeypatch.setattr(
        coverage_module,
        "EarningsCallIngestor",
        lambda transcript_url_template=None: _StubIngestor(
            SourceType.earnings_call_transcript, SourceQualityTier.unknown, "transcript_unavailable"
        ),
    )
    monkeypatch.setattr(coverage_module, "SectorNewsIngestor", _StubSectorIngestor)

    monkeypatch.setattr(coverage_module, "get_security", lambda ticker, engine=None: SimpleNamespace(sector_tag="ai"))
    report_str = build_coverage_report("MSFT", live=True)
    sector_row_str = next(row for row in report_str["sources"] if row["source_type"] == SourceType.sector_news.value)
    assert sector_row_str["status"] == "available"
    assert sector_row_str["detail"] == "sector:ai"

    monkeypatch.setattr(
        coverage_module, "get_security", lambda ticker, engine=None: SimpleNamespace(sector_tag=SectorTag.ai)
    )
    report_enum = build_coverage_report("MSFT", live=True)
    sector_row_enum = next(row for row in report_enum["sources"] if row["source_type"] == SourceType.sector_news.value)
    assert sector_row_enum["detail"] == "sector:ai"

    monkeypatch.setattr(coverage_module, "get_security", lambda ticker, engine=None: None)
    report_none = build_coverage_report("MSFT", live=True)
    sector_row_none = next(row for row in report_none["sources"] if row["source_type"] == SourceType.sector_news.value)
    assert sector_row_none["status"] == "missing"
    assert captured_sectors == ["ai", "ai"]
