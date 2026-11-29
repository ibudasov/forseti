from __future__ import annotations

from pathlib import Path

import pytest

from app.db.models import SourceType
from app.rag.ingestion.edgar import SECEdgarIngestor

_FIXTURE_DIR = Path("/app/tests/fixtures/rag")


def _load_fixture(name: str) -> str:
    return (_FIXTURE_DIR / name).read_text()


def _recent_filings() -> dict:
    return {
        "form": ["10-Q", "10-K", "8-K"],
        "accessionNumber": ["0002-10q", "0001-10k", "0003-8k"],
        "primaryDocument": ["10q.htm", "10k.htm", "8k.htm"],
        "filingDate": ["2026-08-01", "2026-02-01", "2026-08-15"],
        "reportDate": ["2026-06-30", "2025-12-31", "2026-08-15"],
    }


@pytest.mark.parametrize(
    ("annual_fixture", "quarterly_fixture"),
    [
        ("edgar_10k_simple.html", "edgar_10q_simple.html"),
        ("edgar_10k_nested.html", "edgar_10q_nested.html"),
    ],
)
def test_fetch_extracts_sections_from_multiple_filing_layouts(monkeypatch, annual_fixture, quarterly_fixture):
    ingestor = SECEdgarIngestor("Forseti/test")
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(ingestor, "_load_recent_filings", lambda cik: _recent_filings())

    fixtures = {
        "0001-10k": _load_fixture(annual_fixture),
        "0002-10q": _load_fixture(quarterly_fixture),
        "0003-8k": _load_fixture("edgar_8k_results.html"),
    }
    monkeypatch.setattr(
        ingestor,
        "_fetch_filing_html",
        lambda cik, filing: fixtures[filing.accession_number],
    )

    result = ingestor.fetch("NVDA")

    extracted_types = [document.source_type for document in result.documents]
    assert extracted_types == [
        SourceType.filing_business,
        SourceType.filing_risk,
        SourceType.filing_mda,
        SourceType.filing_risk,
        SourceType.filing_mda,
        SourceType.earnings_release,
    ]
    assert all(document.document_id.startswith("sec:") for document in result.documents)
    assert all(document.publisher == "Example Corp" for document in result.documents)
    assert all(document.published_at is not None for document in result.documents)
    assert result.coverage[0].status == "available"
    assert result.coverage[1].document_count == 2


def test_fetch_reports_extraction_failure_when_required_section_is_missing(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test")
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["10-Q"],
            "accessionNumber": ["0002-10q"],
            "primaryDocument": ["10q.htm"],
            "filingDate": ["2026-08-01"],
            "reportDate": ["2026-06-30"],
        },
    )
    monkeypatch.setattr(
        ingestor,
        "_fetch_filing_html",
        lambda cik, filing: "<html><body><div>Item 4. Controls and Procedures</div></body></html>",
    )

    result = ingestor.fetch("NVDA")

    statuses = {coverage.source_type: coverage.status for coverage in result.coverage}
    assert statuses[SourceType.filing_business] == "missing"
    assert statuses[SourceType.filing_risk] == "extraction_failed"
    assert statuses[SourceType.filing_mda] == "extraction_failed"
    assert statuses[SourceType.earnings_release] == "missing"


def test_fetch_skips_table_of_contents_and_extracts_real_sections(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test")
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["10-K"],
            "accessionNumber": ["0001-10k"],
            "primaryDocument": ["10k.htm"],
            "filingDate": ["2026-02-17"],
            "reportDate": ["2025-12-31"],
        },
    )
    toc_and_body_html = """
    <html><body>
      <table>
        <tr><td>Item 1. Business</td><td>4</td></tr>
        <tr><td>Item 1A. Risk Factors</td><td>12</td></tr>
        <tr><td>Item 1B. Unresolved Staff Comments</td><td>60</td></tr>
        <tr><td>Item 7. Management's Discussion and Analysis of Financial Condition
        and Results of Operations</td><td>66</td></tr>
        <tr><td>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</td><td>84</td></tr>
      </table>
      <h2>Item 1. Business</h2>
      <p>We build enterprise software platforms for commercial and government customers worldwide.</p>
      <h2>Item 1A. Risk Factors</h2>
      <p>Our revenue depends on large multi-year government and commercial contracts with long sales cycles.</p>
      <h2>Item 1B. Unresolved Staff Comments</h2>
      <h2>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</h2>
      <p>Revenue increased 56 percent year-over-year driven by US commercial customer expansion and operating leverage.</p>
      <h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
    </body></html>
    """
    monkeypatch.setattr(ingestor, "_fetch_filing_html", lambda cik, filing: toc_and_body_html)

    result = ingestor.fetch("PLTR")
    docs_by_type = {doc.source_type: doc.text for doc in result.documents}

    assert "enterprise software platforms" in docs_by_type[SourceType.filing_business]
    assert "multi-year government and commercial contracts" in docs_by_type[SourceType.filing_risk]
    assert "Revenue increased 56 percent" in docs_by_type[SourceType.filing_mda]


def test_fetch_rejects_toc_only_page_number_match_as_extraction_failed(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test")
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["10-Q"],
            "accessionNumber": ["0002-10q"],
            "primaryDocument": ["10q.htm"],
            "filingDate": ["2026-08-01"],
            "reportDate": ["2026-06-30"],
        },
    )
    toc_only_html = """
    <html><body>
      <table>
        <tr><td>Item 1A. Risk Factors</td><td>36</td></tr>
        <tr><td>Item 2. Management's Discussion and Analysis</td><td>22</td></tr>
        <tr><td>Item 3. Quantitative and Qualitative Disclosures</td><td>35</td></tr>
      </table>
    </body></html>
    """
    monkeypatch.setattr(ingestor, "_fetch_filing_html", lambda cik, filing: toc_only_html)

    result = ingestor.fetch("PLTR")
    statuses = {coverage.source_type: coverage.status for coverage in result.coverage}

    assert result.documents == []
    assert statuses[SourceType.filing_risk] == "extraction_failed"
    assert statuses[SourceType.filing_mda] == "extraction_failed"
