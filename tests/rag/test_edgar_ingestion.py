from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from app.db.models import SourceType
from app.rag.ingestion.edgar import CompanyInfo, SECEdgarIngestor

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


def test_fetch_scans_past_non_earnings_8k_for_item_2_02_and_extracts_exhibit_99_1(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, backoff_seconds=0.0)
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["8-K", "8-K"],
            "accessionNumber": ["0009-26-000009", "0008-26-000008"],
            "primaryDocument": ["other8k.htm", "cover8k.htm"],
            "filingDate": ["2026-08-20", "2026-08-10"],
            "reportDate": ["2026-08-20", "2026-08-10"],
            "items": [["5.02"], ["2.02", "9.01"]],
        },
    )

    cover_html = """
    <html><body>
      <p>Item 2.02 Results of Operations and Financial Condition.</p>
      <p>On August 10, 2026, Example Corp issued a press release furnished as Exhibit 99.1.</p>
      <p>Item 9.01 Financial Statements and Exhibits.</p>
    </body></html>
    """
    exhibit_html = """
    <html><body>
      <h1>Example Corp Reports Record Second Quarter Revenue of $4.2 Billion</h1>
      <p>Revenue increased 38 percent year over year with strong operating cash flow and margin expansion.</p>
    </body></html>
    """
    requested_urls: list[str] = []

    class _FakeResponse:
        def __init__(self, *, text: str = "", json_data: dict | None = None, status_code: int = 200):
            self.text = text
            self._json_data = json_data
            self.status_code = status_code
            self.headers: dict[str, str] = {}

        def json(self):
            return self._json_data

        def raise_for_status(self):
            return None

    def fake_get(url: str, timeout: int = 30):
        del timeout
        requested_urls.append(url)
        if url.endswith("000826000008/cover8k.htm"):
            return _FakeResponse(text=cover_html)
        if url.endswith("000826000008/index.json"):
            return _FakeResponse(
                json_data={
                    "directory": {
                        "item": [
                            {"name": "cover8k.htm", "type": "text.gif"},
                            {"name": "ex99_1_q2.htm", "type": "text.gif"},
                        ]
                    }
                }
            )
        if url.endswith("000826000008/ex99_1_q2.htm"):
            return _FakeResponse(text=exhibit_html)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(ingestor._session, "get", fake_get)

    result = ingestor.fetch("NVDA")

    assert len(result.documents) == 1
    doc = result.documents[0]
    assert doc.source_type == SourceType.earnings_release
    assert doc.accession_number == "0008-26-000008"
    assert doc.source_url == "https://www.sec.gov/Archives/edgar/data/1/000826000008/ex99_1_q2.htm"
    assert "Record Second Quarter Revenue" in doc.text
    assert all("other8k.htm" not in url for url in requested_urls)


def test_fetch_scans_8k_body_when_items_metadata_missing(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, backoff_seconds=0.0)
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["8-K", "8-K"],
            "accessionNumber": ["0009-8k-other", "0008-8k-er"],
            "primaryDocument": ["other8k.htm", "er8k.htm"],
            "filingDate": ["2026-08-20", "2026-08-10"],
            "reportDate": ["2026-08-20", "2026-08-10"],
        },
    )
    bodies = {
        "0009-8k-other": "<html><body><div>Item 5.02 Departure of Directors. New director appointed.</div></body></html>",
        "0008-8k-er": _load_fixture("edgar_8k_results.html"),
    }
    monkeypatch.setattr(ingestor, "_fetch_filing_html", lambda cik, filing: bodies[filing.accession_number])

    result = ingestor.fetch("NVDA")

    assert len(result.documents) == 1
    assert result.documents[0].accession_number == "0008-8k-er"
    assert "record quarterly revenue" in result.documents[0].text


def test_fetch_falls_back_to_underlying_10q_and_10k_when_amendment_lacks_sections(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, backoff_seconds=0.0)
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["10-K/A", "10-K", "10-Q/A", "10-Q"],
            "accessionNumber": ["0011-10ka", "0010-10k", "0021-10qa", "0020-10q"],
            "primaryDocument": ["10ka.htm", "10k.htm", "10qa.htm", "10q.htm"],
            "filingDate": ["2026-03-01", "2026-02-01", "2026-08-15", "2026-08-01"],
            "reportDate": ["2025-12-31", "2025-12-31", "2026-06-30", "2026-06-30"],
        },
    )
    bodies = {
        "0011-10ka": "<html><body><div>Explanatory Note: Amending Part III executive compensation only.</div></body></html>",
        "0010-10k": _load_fixture("edgar_10k_simple.html"),
        "0021-10qa": (
            "<html><body>"
            "<div>Item 2. Management's Discussion &amp; Analysis of Financial Condition and Results of Operations</div>"
            "<div>Amended quarterly MD&amp;A shows 25 percent revenue growth and stronger operating margins.</div>"
            "<div>Item 3. Quantitative and Qualitative Disclosures About Market Risk</div>"
            "</body></html>"
        ),
        "0020-10q": _load_fixture("edgar_10q_simple.html"),
    }
    monkeypatch.setattr(ingestor, "_fetch_filing_html", lambda cik, filing: bodies[filing.accession_number])

    result = ingestor.fetch("NVDA")

    by_type_and_acc = {(doc.source_type, doc.accession_number): doc.text for doc in result.documents}
    assert (SourceType.filing_business, "0010-10k") in by_type_and_acc
    assert (SourceType.filing_risk, "0010-10k") in by_type_and_acc
    assert (SourceType.filing_mda, "0010-10k") in by_type_and_acc
    assert (SourceType.filing_mda, "0021-10qa") in by_type_and_acc
    assert (SourceType.filing_risk, "0020-10q") in by_type_and_acc


def test_fetch_extracts_10q_part_ii_item_1a_without_part_ii_item_2_and_ampersand_mda(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, backoff_seconds=0.0)
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: type("Company", (), {"cik": 1, "name": "Example Corp"})())
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["10-Q"],
            "accessionNumber": ["0020-10q"],
            "primaryDocument": ["10q.htm"],
            "filingDate": ["2026-08-01"],
            "reportDate": ["2026-06-30"],
        },
    )
    realistic_10q = """
    <html><body>
      <h2>PART I - FINANCIAL INFORMATION</h2>
      <h3>Item 1. Financial Statements</h3>
      <p>Condensed consolidated balance sheets and statements of operations.</p>
      <h3>Item 2. Management's Discussion &amp; Analysis of Financial Condition and Results of Operations</h3>
      <p>Quarterly revenue rose 41 percent due to cloud infrastructure demand. See Item 3 for market risk.</p>
      <h3>Item 3. Quantitative and Qualitative Disclosures About Market Risk</h3>
      <p>Interest rate sensitivity remained low.</p>
      <h2>PART II - OTHER INFORMATION</h2>
      <h3>Item 1. Legal Proceedings</h3>
      <p>None.</p>
      <h3>Item 1A. Risk Factors</h3>
      <p>Supply chain concentration and export licensing rules could delay shipments in coming quarters.</p>
      <h3>Item 5. Other Information</h3>
      <p>Trading plan disclosures.</p>
      <h3>SIGNATURES</h3>
    </body></html>
    """
    monkeypatch.setattr(ingestor, "_fetch_filing_html", lambda cik, filing: realistic_10q)

    result = ingestor.fetch("NVDA")

    docs_by_type = {doc.source_type: doc.text for doc in result.documents}
    assert "Supply chain concentration and export licensing rules" in docs_by_type[SourceType.filing_risk]
    assert "Condensed consolidated balance sheets" not in docs_by_type[SourceType.filing_risk]
    assert "Quarterly revenue rose 41 percent" in docs_by_type[SourceType.filing_mda]


def test_edgar_get_with_retry_handles_429_and_503_with_backoff(monkeypatch):
    ingestor = SECEdgarIngestor(
        "Forseti/test",
        request_delay_seconds=0.0,
        max_retries=2,
        backoff_seconds=0.5,
    )
    sleeps: list[float] = []
    monkeypatch.setattr("app.rag.ingestion.edgar.time.sleep", sleeps.append)

    class _Resp:
        def __init__(self, status_code: int, headers: dict[str, str] | None = None, text: str = "ok"):
            self.status_code = status_code
            self.headers = headers or {}
            self.text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    responses = iter(
        [
            _Resp(429, headers={"Retry-After": "1.5"}),
            _Resp(503),
            _Resp(200, text="success"),
        ]
    )
    monkeypatch.setattr(ingestor._session, "get", lambda url, timeout=30: next(responses))

    response = ingestor._get_with_retry("https://www.sec.gov/test", timeout=10)

    assert response.text == "success"
    assert sleeps == [1.5, 1.0]


def test_edgar_selects_ex99_1_suffixed_filename_over_ex99_2(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, max_retries=0)
    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: CompanyInfo(cik=1234, name="Test Co"))
    monkeypatch.setattr(
        ingestor,
        "_load_recent_filings",
        lambda cik: {
            "form": ["8-K"],
            "accessionNumber": ["0001-26-000002"],
            "primaryDocument": ["cover8k.htm"],
            "filingDate": ["2026-08-01"],
            "reportDate": ["2026-06-30"],
            "items": [["2.02", "9.01"]],
        },
    )

    url_map = {
        "https://www.sec.gov/Archives/edgar/data/1234/000126000002/cover8k.htm": (
            "<p>Item 2.02 Results of Operations. Furnished herewith as Exhibit 99.1.</p>"
        ),
        "https://www.sec.gov/Archives/edgar/data/1234/000126000002/index.json": {
            "directory": {
                "item": [
                    {"name": "cover8k.htm"},
                    {"name": "ex99_2_slides.htm"},
                    {"name": "ex99_1_earnings.htm"},
                ]
            }
        },
        "https://www.sec.gov/Archives/edgar/data/1234/000126000002/ex99_2_slides.htm": (
            "<p>Investor presentation slide deck overview for the quarter.</p>"
        ),
        "https://www.sec.gov/Archives/edgar/data/1234/000126000002/ex99_1_earnings.htm": (
            "<p>Press Release: Q2 revenue grew strongly with record operating cash flow.</p>"
        ),
    }

    class _Resp:
        def __init__(self, val):
            self.status_code = 200
            self._val = val
            self.text = val if isinstance(val, str) else json.dumps(val)

        def json(self):
            return self._val

        def raise_for_status(self):
            return None

    monkeypatch.setattr(ingestor, "_get_with_retry", lambda url, timeout=30: _Resp(url_map[url]))

    result = ingestor.fetch("TEST")

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert earnings_docs[0].source_url.endswith("ex99_1_earnings.htm")
    assert "Press Release" in earnings_docs[0].text


def test_parse_items_normalizes_trailing_punctuation_and_descriptions(monkeypatch):
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, max_retries=0)
    filings = {
        "form": ["8-K", "8-K"],
        "accessionNumber": ["0001-502", "0002-202"],
        "primaryDocument": ["other.htm", "er.htm"],
        "filingDate": ["2026-08-20", "2026-08-10"],
        "reportDate": ["2026-08-20", "2026-08-10"],
        "items": [["5.02."], ["Item 2.02 - Results of Operations", "9.01."]],
    }

    matches = ingestor._matching_filings(filings, ("8-K",))

    assert matches[0].items == ("5.02",)
    assert matches[1].items == ("2.02", "9.01")

    monkeypatch.setattr(ingestor, "_resolve_company", lambda ticker: CompanyInfo(cik=1, name="Example Corp"))
    monkeypatch.setattr(ingestor, "_load_recent_filings", lambda cik: filings)
    requested_accessions: list[str] = []

    def fake_fetch(cik, filing):
        del cik
        requested_accessions.append(filing.accession_number)
        return _load_fixture("edgar_8k_results.html")

    monkeypatch.setattr(ingestor, "_fetch_filing_html", fake_fetch)
    result = ingestor.fetch("NVDA")

    assert requested_accessions == ["0002-202"]
    assert len(result.documents) == 1
    assert result.documents[0].accession_number == "0002-202"


def _stub_ingestor(monkeypatch, filings: dict, html_by_accession: dict[str, str]) -> SECEdgarIngestor:
    ingestor = SECEdgarIngestor("Forseti/test", request_delay_seconds=0.0, max_retries=0, backoff_seconds=0.0)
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
