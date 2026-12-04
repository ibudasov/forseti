from __future__ import annotations

from pathlib import Path

import pytest
import requests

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


def _stub_ingestor(monkeypatch, filings: dict, html_by_accession: dict[str, str]) -> SECEdgarIngestor:
    ingestor = SECEdgarIngestor("Forseti/test")
    monkeypatch.setattr(
        ingestor,
        "_resolve_company",
        lambda ticker: type("Company", (), {"cik": 789019, "name": "Microsoft Corporation"})(),
    )
    monkeypatch.setattr(ingestor, "_load_recent_filings", lambda cik: filings)
    monkeypatch.setattr(
        ingestor,
        "_fetch_filing_html",
        lambda cik, filing: html_by_accession[filing.accession_number],
    )
    monkeypatch.setattr(
        ingestor._session,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected live HTTP call")),
    )
    return ingestor


def test_fetch_scans_earlier_8k_when_latest_8k_is_non_earnings(monkeypatch):
    filings = {
        "form": ["8-K", "8-K"],
        "accessionNumber": ["0002-non-earnings", "0001-earnings"],
        "primaryDocument": ["8k-governance.htm", "8k-earnings.htm"],
        "filingDate": ["2026-09-01", "2026-07-30"],
        "reportDate": ["2026-09-01", "2026-06-30"],
        "items": [["5.02", "8.01"], ["2.02", "9.01"]],
    }
    html_by_accession = {
        "0002-non-earnings": (
            "<html><body><div>Item 5.02 Departure of Directors or Certain Officers.</div>"
            "<div>Board appointed a new committee chair effective immediately.</div></body></html>"
        ),
        "0001-earnings": (
            "<html><body><div>Item 2.02 Results of Operations and Financial Condition</div>"
            "<div>On July 30, 2026, the company furnished as Exhibit 99.1 a press release announcing "
            "fiscal fourth quarter revenue growth of 18 percent.</div></body></html>"
        ),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_accession)
    monkeypatch.setattr(ingestor, "_fetch_accession_index", lambda cik, accession: None)

    result = ingestor.fetch("MSFT")

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert earnings_docs[0].accession_number == "0001-earnings"
    assert "fiscal fourth quarter revenue growth" in earnings_docs[0].text
    statuses = {cov.source_type: cov.status for cov in result.coverage}
    assert statuses[SourceType.earnings_release] == "available"


def test_fetch_extracts_exhibit_99_1_via_index_json_without_item_202_header(monkeypatch):
    filings = {
        "form": ["8-K"],
        "accessionNumber": ["0001-11-222222"],
        "primaryDocument": ["msft-8k.htm"],
        "filingDate": ["2026-07-30"],
        "reportDate": ["2026-06-30"],
        "items": [["2.02", "9.01"]],
    }
    cover_html = (
        "<html><body><p>Item 2.02 Results of Operations and Financial Condition. "
        "The information furnished in this Form 8-K, including Exhibit 99.1, shall not be deemed filed.</p>"
        "</body></html>"
    )
    exhibit_html = (
        "<html><body><h1>Microsoft Cloud Strength Drives Fourth Quarter Results</h1>"
        "<p>REDMOND, Wash. — Revenue was $81.3 billion and increased 18% year-over-year, "
        "with operating income up 24% and intelligent cloud demand expanding globally.</p></body></html>"
    )
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-11-222222": cover_html})
    monkeypatch.setattr(
        ingestor,
        "_fetch_accession_index",
        lambda cik, accession: {
            "directory": {
                "item": [
                    {"name": "msft-8k.htm"},
                    {"name": "msft-ex99_1.htm"},
                    {"name": "000111222222-index.htm"},
                ]
            }
        },
    )
    monkeypatch.setattr(
        ingestor,
        "_fetch_exhibit_html",
        lambda cik, accession, doc: exhibit_html if doc == "msft-ex99_1.htm" else None,
    )

    result = ingestor.fetch("MSFT")

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert "Revenue was $81.3 billion and increased 18%" in earnings_docs[0].text
    assert earnings_docs[0].source_url.endswith("/msft-ex99_1.htm")
    cov = next(item for item in result.coverage if item.source_type == SourceType.earnings_release)
    assert cov.status == "available"
    assert "exhibit_99_1" in cov.detail


def test_fetch_falls_back_to_primary_8k_body_when_index_json_fails(monkeypatch):
    filings = {
        "form": ["8-K"],
        "accessionNumber": ["0003-8k"],
        "primaryDocument": ["8k.htm"],
        "filingDate": ["2026-08-15"],
        "reportDate": ["2026-08-15"],
    }
    ingestor = _stub_ingestor(monkeypatch, filings, {"0003-8k": _load_fixture("edgar_8k_results.html")})

    def _failing_get(*args, **kwargs):
        raise requests.ConnectionError("index.json unavailable")

    monkeypatch.setattr(ingestor._session, "get", _failing_get)

    result = ingestor.fetch("NVDA")

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert "record quarterly revenue and stronger margins" in earnings_docs[0].text


def test_fetch_amendments_do_not_mask_underlying_10k_and_10q_sections(monkeypatch):
    filings = {
        "form": ["10-K/A", "10-K", "10-Q/A", "10-Q"],
        "accessionNumber": ["0004-10ka", "0003-10k", "0002-10qa", "0001-10q"],
        "primaryDocument": ["10ka.htm", "10k.htm", "10qa.htm", "10q.htm"],
        "filingDate": ["2026-09-01", "2026-07-30", "2026-08-20", "2026-05-01"],
        "reportDate": ["2026-06-30", "2026-06-30", "2026-03-31", "2026-03-31"],
    }
    html_by_accession = {
        "0004-10ka": (
            "<html><body><p>Explanatory Note: This Amendment No. 1 on Form 10-K/A files Part III "
            "executive compensation disclosures and updated exhibit signatures only.</p></body></html>"
        ),
        "0003-10k": _load_fixture("edgar_10k_simple.html"),
        "0002-10qa": (
            "<html><body><p>Explanatory Note: This Form 10-Q/A is filed solely to furnish Exhibit 101 "
            "interactive data files without modifying financial statements.</p></body></html>"
        ),
        "0001-10q": _load_fixture("edgar_10q_simple.html"),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_accession)

    result = ingestor.fetch("MSFT")

    by_type = {}
    for doc in result.documents:
        by_type.setdefault(doc.source_type, []).append(doc.accession_number)
    assert by_type[SourceType.filing_business] == ["0003-10k"]
    assert by_type[SourceType.filing_risk] == ["0003-10k", "0001-10q"]
    assert by_type[SourceType.filing_mda] == ["0003-10k", "0001-10q"]


def test_fetch_extracts_10q_risk_without_item_2_and_ignores_inline_cross_refs(monkeypatch):
    filings = {
        "form": ["10-Q"],
        "accessionNumber": ["0005-10q"],
        "primaryDocument": ["10q.htm"],
        "filingDate": ["2026-08-01"],
        "reportDate": ["2026-06-30"],
    }
    html = """
    <html><body>
      <h2>Part II. Other Information</h2>
      <h2>Item 1A. Risk Factors</h2>
      <p>Cloud infrastructure capacity constraints may limit AI service deployment; see Item 3 for market risk details.</p>
      <p>Competition across enterprise productivity software remains intense and affects pricing power.</p>
      <h2>Item 3. Quantitative and Qualitative Disclosures About Market Risk</h2>
      <p>Foreign currency exposure is hedged quarterly.</p>
      <h2>Signatures</h2>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0005-10q": html})

    result = ingestor.fetch("MSFT")

    risk_docs = [doc for doc in result.documents if doc.source_type == SourceType.filing_risk]
    assert len(risk_docs) == 1
    assert "Cloud infrastructure capacity constraints" in risk_docs[0].text
    assert "Competition across enterprise productivity software" in risk_docs[0].text
    assert "Foreign currency exposure is hedged" not in risk_docs[0].text


def test_fetch_extracts_10k_risk_stopping_at_item_1c_without_inline_truncation(monkeypatch):
    filings = {
        "form": ["10-K"],
        "accessionNumber": ["0006-10k"],
        "primaryDocument": ["10k.htm"],
        "filingDate": ["2026-07-30"],
        "reportDate": ["2026-06-30"],
    }
    html = """
    <html><body>
      <h2>Item 1. Business</h2>
      <p>We develop and support software, cloud services, devices, and AI platforms worldwide.</p>
      <h2>Item 1A. Risk Factors</h2>
      <p>Cybersecurity threats and supply chain disruptions could harm operations; see Item 1B and see Item 7 for context.</p>
      <p>Regulatory scrutiny in major jurisdictions may delay acquisitions and increase compliance expenses.</p>
      <h2>Item 1C. Cybersecurity</h2>
      <p>Risk management and governance processes for cybersecurity threats.</p>
      <h2>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</h2>
      <p>Revenue increased 18 percent year-over-year driven by Intelligent Cloud adoption across enterprise customers.</p>
      <h2>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</h2>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0006-10k": html})

    result = ingestor.fetch("MSFT")

    docs_by_type = {doc.source_type: doc.text for doc in result.documents}
    risk_text = docs_by_type[SourceType.filing_risk]
    assert "Cybersecurity threats and supply chain disruptions" in risk_text
    assert "Regulatory scrutiny in major jurisdictions" in risk_text
    assert "Risk management and governance processes" not in risk_text


def test_fetch_filing_risk_ignores_wrapped_line_cross_references_in_10k_and_10q(monkeypatch):
    filings_10k = {
        "form": ["10-K"],
        "accessionNumber": ["0007-10k"],
        "primaryDocument": ["10k.htm"],
        "filingDate": ["2026-07-30"],
        "reportDate": ["2026-06-30"],
    }
    html_10k = """
    <html><body>
      <h2>Item 1A. Risk Factors</h2>
      <p>Cloud infrastructure capacity constraints may limit AI service deployment; see
Item 1B of this Form 10-K and see
Item 7 for additional context.</p>
      <p>Regulatory scrutiny in major jurisdictions may delay acquisitions and increase compliance expenses.</p>
      <h2>Item 1B. Unresolved Staff Comments</h2>
      <p>None.</p>
    </body></html>
    """
    res_10k = _stub_ingestor(monkeypatch, filings_10k, {"0007-10k": html_10k}).fetch("MSFT")
    risk_10k = [doc for doc in res_10k.documents if doc.source_type == SourceType.filing_risk]
    assert len(risk_10k) == 1
    assert "Regulatory scrutiny in major jurisdictions" in risk_10k[0].text
    assert "None." not in risk_10k[0].text

    filings_10q = {
        "form": ["10-Q"],
        "accessionNumber": ["0008-10q"],
        "primaryDocument": ["10q.htm"],
        "filingDate": ["2026-08-01"],
        "reportDate": ["2026-06-30"],
    }
    html_10q = """
    <html><body>
      <h2>Part II. Other Information</h2>
      <h2>Item 1A. Risk Factors</h2>
      <p>Cloud margins may fluctuate; see
Item 2 of Part I for MD&amp;A discussion.</p>
      <p>Supply chain disruptions remain material for server hardware deployments.</p>
      <h2>Item 5. Other Information</h2>
      <p>None.</p>
    </body></html>
    """
    res_10q = _stub_ingestor(monkeypatch, filings_10q, {"0008-10q": html_10q}).fetch("MSFT")
    risk_10q = [doc for doc in res_10q.documents if doc.source_type == SourceType.filing_risk]
    assert len(risk_10q) == 1
    assert "Supply chain disruptions remain material" in risk_10q[0].text
    assert "None." not in risk_10q[0].text


def test_fetch_rejects_unsafe_index_json_exhibit_names(monkeypatch):
    filings = {
        "form": ["8-K"],
        "accessionNumber": ["0009-11-222222"],
        "primaryDocument": ["msft-8k.htm"],
        "filingDate": ["2026-07-30"],
        "reportDate": ["2026-06-30"],
        "items": [["2.02", "9.01"]],
    }
    cover_html = "<html><body><p>Item 2.02. See Exhibit 99.1.</p></body></html>"
    ingestor = _stub_ingestor(monkeypatch, filings, {"0009-11-222222": cover_html})
    requested_urls: list[str] = []

    class _FakeResponse:
        def __init__(self, payload: dict | None = None, text: str = "") -> None:
            self._payload = payload
            self.text = text

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            assert self._payload is not None
            return self._payload

    def _fake_get(url: str, timeout: int = 10):
        del timeout
        requested_urls.append(url)
        if url.endswith("/index.json"):
            return _FakeResponse(
                payload={
                    "directory": {
                        "item": [
                            {"name": "../../other/ex99_1.htm"},
                            {"name": "ex99_1.htm?foo=bar"},
                            {"name": "dir/ex99_1.htm"},
                            {"name": "https://evil.example/ex99_1.htm"},
                        ]
                    }
                }
            )
        raise AssertionError(f"Unexpected request to unsafe exhibit URL: {url}")

    monkeypatch.setattr(ingestor._session, "get", _fake_get)

    result = ingestor.fetch("MSFT")

    assert requested_urls == [
        "https://www.sec.gov/Archives/edgar/data/789019/000911222222/index.json",
    ]
    statuses = {cov.source_type: cov.status for cov in result.coverage}
    assert statuses[SourceType.earnings_release] == "extraction_failed"


def test_fetch_ignores_non_202_8k_mentioning_exhibit_99_1_in_prose(monkeypatch):
    filings = {
        "form": ["8-K", "8-K"],
        "accessionNumber": ["0010-other-8k", "0011-earnings-8k"],
        "primaryDocument": ["8k-other.htm", "8k-earnings.htm"],
        "filingDate": ["2026-09-01", "2026-07-30"],
        "reportDate": ["2026-09-01", "2026-06-30"],
        "items": [["8.01", "9.01"], ["2.02", "9.01"]],
    }
    html_by_accession = {
        "0010-other-8k": (
            "<html><body><div>Item 8.01 Other Events.</div>"
            "<div>The company issued a debt offering press release furnished as Exhibit 99.1.</div></body></html>"
        ),
        "0011-earnings-8k": (
            "<html><body><div>Item 2.02 Results of Operations and Financial Condition.</div>"
            "<div>Quarterly financial results are furnished as Exhibit 99.1.</div></body></html>"
        ),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_accession)
    monkeypatch.setattr(
        ingestor,
        "_fetch_accession_index",
        lambda cik, accession: {
            "directory": {"item": [{"name": f"{accession}-ex99_1.htm"}]}
        },
    )
    monkeypatch.setattr(
        ingestor,
        "_fetch_exhibit_html",
        lambda cik, accession, doc: (
            f"<html><body><p>Exhibit body for {accession}: revenue and operating income update.</p></body></html>"
        ),
    )

    result = ingestor.fetch("MSFT")

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert earnings_docs[0].accession_number == "0011-earnings-8k"
    assert "Exhibit body for 0011earnings8k" in earnings_docs[0].text


def test_fetch_returns_extraction_failed_when_only_non_202_8k_mentions_exhibit_99_1(monkeypatch):
    filings = {
        "form": ["8-K"],
        "accessionNumber": ["0012-other-8k"],
        "primaryDocument": ["8k-other.htm"],
        "filingDate": ["2026-09-01"],
        "reportDate": ["2026-09-01"],
        "items": [["8.01", "9.01"]],
    }
    html = (
        "<html><body><div>Item 8.01 Other Events.</div>"
        "<div>A press release regarding senior notes is furnished as Exhibit 99.1.</div></body></html>"
    )
    ingestor = _stub_ingestor(monkeypatch, filings, {"0012-other-8k": html})

    result = ingestor.fetch("MSFT")

    assert [doc for doc in result.documents if doc.source_type == SourceType.earnings_release] == []
    statuses = {cov.source_type: cov.status for cov in result.coverage}
    assert statuses[SourceType.earnings_release] == "extraction_failed"
