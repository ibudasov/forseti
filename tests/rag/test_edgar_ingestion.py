from __future__ import annotations

import json
from pathlib import Path

import pytest
import requests

from app.db.models import SourceQualityTier, SourceType
from app.rag.ingestion.edgar import CompanyInfo, SECEdgarIngestor, _normalize_html, _select_exhibit_candidates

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


def test_normalize_html_preserves_inline_words_and_separates_table_cells():
    raw = (
        "<html><body>"
        "<table><tr><td>Item 1.</td><td>Business</td><td>4</td></tr></table>"
        "<p><span>ITEM 1. BUSIN</span><span>ESS</span></p>"
        "<p><font>Item&#160;1A:\u200b R</font><font>isk\ufeff Factors</font></p>"
        "</body></html>"
    )
    normalized = _normalize_html(raw)
    assert "Item 1. Business 4" in normalized
    assert "ITEM 1. BUSINESS" in normalized
    assert "Item 1A: Risk Factors" in normalized
    assert "BUSIN ESS" not in normalized
    assert "R isk" not in normalized


def test_fetch_extracts_msft_style_split_span_10k_over_toc_stub(monkeypatch):
    filings = {
        "form": ["10-K"],
        "accessionNumber": ["0001-msft-10k"],
        "primaryDocument": ["msft-10k.htm"],
        "filingDate": ["2026-07-29"],
        "reportDate": ["2026-06-30"],
    }
    html = """
    <html><body>
      <table>
        <tr><td>ITEM 1. BUSINESS</td><td>3</td></tr>
        <tr><td>ITEM 1A. RISK FACTORS</td><td>15</td></tr>
      </table>
      <p><span>ITEM 1. BUSIN</span><span>ESS</span></p>
      <p>We develop and license productivity, cloud computing, and enterprise AI platforms globally.</p>
      <p><span>ITEM 1A. RIS</span><span>K FACTORS</span></p>
      <p>Intense competition in cloud infrastructure and cybersecurity threats could adversely impact margins.</p>
      <p><span>ITEM 1B. UNRESOL</span><span>VED STAFF COMMENTS</span></p>
      <p>None.</p>
      <p><span>ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS</span></p>
      <p>Intelligent Cloud revenue rose 22 percent year over year on strong Azure consumption growth.</p>
      <p><span>ITEM 7A. QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISK</span></p>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-msft-10k": html})

    result = ingestor.fetch("MSFT")
    docs_by_type = {doc.source_type: doc.text for doc in result.documents}

    assert "productivity, cloud computing, and enterprise AI platforms" in docs_by_type[SourceType.filing_business]
    assert len(docs_by_type[SourceType.filing_business]) > 60
    assert "cybersecurity threats could adversely impact margins" in docs_by_type[SourceType.filing_risk]
    assert "Intelligent Cloud revenue rose 22 percent" in docs_by_type[SourceType.filing_mda]


def test_fetch_extracts_ter_style_split_font_10k(monkeypatch):
    filings = {
        "form": ["10-K"],
        "accessionNumber": ["0001-ter-10k"],
        "primaryDocument": ["ter-10k.htm"],
        "filingDate": ["2026-02-19"],
        "reportDate": ["2025-12-31"],
    }
    html = """
    <html><body>
      <div><font>Item 1: B</font><font>usiness</font></div>
      <div>Teradyne designs automated test equipment for semiconductors and industrial robotics systems.</div>
      <div><font>Item 1A: R</font><font>isk Factors</font></div>
      <div>Cyclical semiconductor capital spending and customer concentration could cause revenue volatility.</div>
      <div><font>Item 1B: Unresolved Staff Comments</font></div>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-ter-10k": html})

    result = ingestor.fetch("TER")
    docs_by_type = {doc.source_type: doc.text for doc in result.documents}

    assert "automated test equipment for semiconductors" in docs_by_type[SourceType.filing_business]
    assert "Cyclical semiconductor capital spending" in docs_by_type[SourceType.filing_risk]


def test_fetch_extracts_pl_style_10k_business_past_item15_amendment(monkeypatch):
    filings = {
        "form": ["10-K/A", "10-K"],
        "accessionNumber": ["0002-pl-10ka", "0001-pl-10k"],
        "primaryDocument": ["pl-20260131.htm", "pl-20260131.htm"],
        "filingDate": ["2026-06-05", "2026-03-23"],
        "reportDate": ["2026-01-31", "2026-01-31"],
    }
    html_by_acc = {
        "0002-pl-10ka": (
            "<html><body><p>Explanatory Note: Amending Part IV Item 15 only to file Exhibit 97.1.</p>"
            "<p>Item 15. Exhibits, Financial Statement Schedules</p></body></html>"
        ),
        "0001-pl-10k": (
            "<html><body>"
            "<table><tr><td>Item 1. Business</td><td>4</td></tr>"
            "<tr><td>Item 1A. Risk Factors</td><td>12</td></tr></table>"
            "<p><span>Item 1. B</span><span>usiness</span></p>"
            "<p>Planet operates daily Earth observation satellite fleets delivering geospatial analytics worldwide.</p>"
            "<p><span>Item 1A. Risk Factors</span></p>"
            "<p>Satellite launch delays or orbital anomalies could impair imaging capacity and customer renewals.</p>"
            "<p><span>Item 1B. Unre</span><span>solved Staff Comments</span></p>"
            "</body></html>"
        ),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_acc)

    result = ingestor.fetch("PL")
    by_type = {doc.source_type: doc for doc in result.documents}

    assert by_type[SourceType.filing_business].accession_number == "0001-pl-10k"
    assert "daily Earth observation satellite fleets" in by_type[SourceType.filing_business].text
    assert by_type[SourceType.filing_risk].accession_number == "0001-pl-10k"


def test_fetch_splits_table_cell_heading_and_rejects_toc_only_rows(monkeypatch):
    filings = {
        "form": ["10-K"],
        "accessionNumber": ["0001-cells"],
        "primaryDocument": ["cells.htm"],
        "filingDate": ["2026-03-01"],
        "reportDate": ["2025-12-31"],
    }
    html = """
    <html><body>
      <table>
        <tr><td>Item 1.</td><td>Business</td></tr>
      </table>
      <p>Enterprise infrastructure software enables automated observability and workload orchestration across clouds.</p>
      <table>
        <tr><td>Item 1A.</td><td>Risk Factors</td></tr>
      </table>
      <p>Macroeconomic slowdowns could lengthen enterprise procurement cycles and compress renewal rates.</p>
      <table>
        <tr><td>Item 2.</td><td>Properties</td></tr>
      </table>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-cells": html})
    result = ingestor.fetch("TEST")
    docs = {doc.source_type: doc.text for doc in result.documents}
    assert "automated observability and workload orchestration" in docs[SourceType.filing_business]
    assert "lengthen enterprise procurement cycles" in docs[SourceType.filing_risk]


def _fetch_8k_exhibit(
    monkeypatch,
    *,
    ticker: str,
    primary_doc: str,
    cover_html: str,
    index_items: list[dict],
    exhibit_bodies: dict[str, str],
):
    filings = {
        "form": ["8-K"],
        "accessionNumber": ["0001-26-000991"],
        "primaryDocument": [primary_doc],
        "filingDate": ["2026-11-10"],
        "reportDate": ["2026-09-30"],
        "items": [["2.02", "9.01"]],
    }
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-26-000991": cover_html})
    monkeypatch.setattr(
        ingestor,
        "_fetch_accession_index",
        lambda cik, accession: {"directory": {"item": index_items}},
    )
    monkeypatch.setattr(
        ingestor,
        "_fetch_exhibit_html",
        lambda cik, accession, doc: exhibit_bodies.get(doc),
    )
    return ingestor.fetch(ticker)


@pytest.mark.parametrize(
    ("ticker", "primary_doc", "cover_html", "index_items", "expected_doc", "expected_phrase"),
    [
        (
            "RGTI",
            "rgti-20261110x8k.htm",
            "<html><body><p>Item 2.02 Results of Operations. See Exhibit 99.1.</p></body></html>",
            [{"name": "rgti-20261110x8k.htm"}, {"name": "rgti-ex99d1.htm"}],
            "rgti-ex99d1.htm",
            "Rigetti Reports Third Quarter Quantum Computing Revenue",
        ),
        (
            "NVDA",
            "nvda-20261117.htm",
            (
                "<html><body><p>Item 2.02 Results of Operations.</p><table>"
                "<tr><td>99.1</td><td><a href=\"q3fy27pr.htm\">Press Release, dated </a>"
                "<a href=\"q3fy27pr.htm\">November 17, 2026</a></td></tr>"
                "<tr><td>99.2</td><td><a href=\"q3fy27cfocommentary.htm\">CFO Commentary</a></td></tr>"
                "<tr><td>99.3</td><td><a href=\"supplementalfinancialinfor.htm\">"
                "Supplemental Financial Information</a></td></tr>"
                "</table></body></html>"
            ),
            [
                {"name": "nvda-20261117.htm"},
                {"name": "q3fy27cfocommentary.htm"},
                {"name": "supplementalfinancialinfor.htm"},
                {"name": "q3fy27pr.htm"},
            ],
            "q3fy27pr.htm",
            "NVIDIA Announces Record Third Quarter Data Center Revenue",
        ),
        (
            "AMD",
            "amd-20261103.htm",
            (
                "<html><body><p>Item 2.02 Results of Operations.</p><table>"
                "<tr><td>99.1</td><td><a href=\"q32026991.htm\">Press Release dated November 3, 2026</a></td></tr>"
                "<tr><td>99.2</td><td><a href=\"amdq32026earningsslidesf.htm\">"
                "Third Quarter 2026 Financial Results Presentation</a></td></tr>"
                "</table></body></html>"
            ),
            [
                {"name": "amd-20261103.htm"},
                {"name": "amdq32026earningsslidesf.htm"},
                {"name": "q32026991.htm"},
            ],
            "q32026991.htm",
            "AMD Reports Third Quarter Financial Results and Record EPYC Sales",
        ),
        (
            "NOC",
            "noc-20261020.htm",
            (
                "<html><body><p>Item 2.02 Results of Operations.</p><table>"
                "<tr><td>99.1</td><td><a href=\"noc-09302026xearningsrelea.htm\">"
                "Earnings Release dated October 20, 2026 (furnished)</a></td></tr>"
                "</table></body></html>"
            ),
            [{"name": "noc-20261020.htm"}, {"name": "noc-09302026xearningsrelea.htm"}],
            "noc-09302026xearningsrelea.htm",
            "Northrop Grumman Reports Third Quarter Aerospace and Defense Backlog",
        ),
        (
            "VST",
            "vistra-20261106.htm",
            (
                "<html><body><p>Item 2.02 Results of Operations.</p><table>"
                "<tr><td>99.1</td><td><a href=\"vistra-20260930xearningsre.htm\">"
                "News release dated November 6, 2026</a></td></tr>"
                "</table></body></html>"
            ),
            [{"name": "vistra-20261106.htm"}, {"name": "vistra-20260930xearningsre.htm"}],
            "vistra-20260930xearningsre.htm",
            "Vistra Reports Strong Third Quarter Retail and Generation EBITDA",
        ),
    ],
)
def test_fetch_selects_real_world_exhibit_99_1_layouts(
    monkeypatch,
    ticker,
    primary_doc,
    cover_html,
    index_items,
    expected_doc,
    expected_phrase,
):
    exhibit_bodies = {
        item["name"]: f"<html><body><p>Filler text for {item['name']} in this quarterly filing.</p></body></html>"
        for item in index_items
        if item["name"] != primary_doc
    }
    exhibit_bodies[expected_doc] = f"<html><body><h1>{expected_phrase}</h1><p>Operating income expanded.</p></body></html>"

    result = _fetch_8k_exhibit(
        monkeypatch,
        ticker=ticker,
        primary_doc=primary_doc,
        cover_html=cover_html,
        index_items=index_items,
        exhibit_bodies=exhibit_bodies,
    )

    earnings_docs = [doc for doc in result.documents if doc.source_type == SourceType.earnings_release]
    assert len(earnings_docs) == 1
    assert earnings_docs[0].source_url.endswith(f"/{expected_doc}")
    assert expected_phrase in earnings_docs[0].text


def test_select_exhibit_candidates_supports_release_href_and_truncated_filename_fallbacks():
    amd_no_99_cover = (
        "<html><body><table>"
        "<tr><td><a href=\"q32026991.htm\">Press Release dated November 3, 2026</a></td></tr>"
        "<tr><td><a href=\"amdq32026earningsslidesf.htm\">Financial Results Presentation</a></td></tr>"
        "</table></body></html>"
    )
    candidates = _select_exhibit_candidates(
        {
            "directory": {
                "item": [
                    {"name": "amd-8k.htm"},
                    {"name": "amdq32026earningsslidesf.htm"},
                    {"name": "q32026991.htm"},
                ]
            }
        },
        "amd-8k.htm",
        filing_html=amd_no_99_cover,
    )
    assert candidates == ["q32026991.htm"]

    truncated_candidates = _select_exhibit_candidates(
        {
            "directory": {
                "item": [
                    {"name": "cover.htm"},
                    {"name": "noc-09302026xearningsrelea.htm"},
                    {"name": "vistra-20260930xearningsre.htm"},
                ]
            }
        },
        "cover.htm",
        filing_html="",
    )
    assert truncated_candidates == [
        "noc-09302026xearningsrelea.htm",
        "vistra-20260930xearningsre.htm",
    ]


def test_select_exhibit_candidates_rejects_non_99_1_exhibits_and_99_2_press_release_rows():
    cover_html = (
        "<html><body><table>"
        "<tr><td>99.2</td><td><a href=\"supp_release.htm\">Press Release Supplement</a></td></tr>"
        "<tr><td>99.3</td><td><a href=\"ex99d2.htm\">News Release Slides</a></td></tr>"
        "<tr><td>99.10</td><td><a href=\"ex99_10.htm\">Earnings Release Table</a></td></tr>"
        "</table></body></html>"
    )
    candidates = _select_exhibit_candidates(
        {
            "directory": {
                "item": [
                    {"name": "cover.htm"},
                    {"name": "supp_release.htm"},
                    {"name": "ex99d2.htm"},
                    {"name": "ex99-2.htm"},
                    {"name": "ex99_10.htm"},
                    {"name": "ex99d10.htm"},
                ]
            }
        },
        "cover.htm",
        filing_html=cover_html,
    )
    assert candidates == []


def test_select_exhibit_candidates_rejects_non_99_1_named_press_releases_and_zero_padded_99_rows():
    cover_html = (
        "<html><body><table>"
        "<tr><td>99.2</td><td><a href=\"ex99_2_press_release.htm\">Press Release Supplement</a></td></tr>"
        "<tr><td>99.02</td><td><a href=\"supp_99_02.htm\">Press Release Supplement</a></td></tr>"
        "<tr><td>Ex. 99-2</td><td><a href=\"supp_99_d2.htm\">Press Release Supplement</a></td></tr>"
        "</table></body></html>"
    )
    candidates = _select_exhibit_candidates(
        {
            "directory": {
                "item": [
                    {"name": "cover.htm"},
                    {"name": "ex99_2_press_release.htm", "type": "EX-99.2"},
                    {"name": "ex99d2_earnings_release.htm"},
                    {"name": "ex99_10_news_release.htm"},
                    {"name": "supp_99_02.htm"},
                    {"name": "supp_99_d2.htm"},
                ]
            }
        },
        "cover.htm",
        filing_html=cover_html,
    )
    assert candidates == []


def test_fetch_extracts_20f_sections_from_fixture_and_complementary_6k(monkeypatch):
    filings = {
        "form": ["20-F", "6-K"],
        "accessionNumber": ["0001-nbis-20f", "0002-nbis-6k"],
        "primaryDocument": ["nbis-20f.htm", "nbis-6k.htm"],
        "filingDate": ["2026-03-30", "2026-08-12"],
        "reportDate": ["2025-12-31", "2026-06-30"],
    }
    html_by_acc = {
        "0001-nbis-20f": _load_fixture("edgar_20f_simple.html"),
        "0002-nbis-6k": (
            "<html><body><h1>Earnings Release</h1>"
            "<p>Nebius reported second quarter revenue growth driven by dedicated GPU cluster capacity.</p>"
            "<p>Signatures</p></body></html>"
        ),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_acc)

    result = ingestor.fetch("NBIS")

    docs_by_type = {doc.source_type: doc for doc in result.documents}
    assert set(docs_by_type) == {
        SourceType.filing_business,
        SourceType.filing_risk,
        SourceType.filing_mda,
        SourceType.earnings_release,
    }
    assert docs_by_type[SourceType.filing_business].title == "NBIS 20-F Business"
    assert "full-stack AI cloud infrastructure" in docs_by_type[SourceType.filing_business].text
    assert docs_by_type[SourceType.filing_risk].title == "NBIS 20-F Risk Factors"
    assert "power interconnect delays" in docs_by_type[SourceType.filing_risk].text
    assert docs_by_type[SourceType.filing_mda].title == "NBIS 20-F MD&A"
    assert "contracted GPU capacity scaled" in docs_by_type[SourceType.filing_mda].text
    assert docs_by_type[SourceType.earnings_release].accession_number == "0002-nbis-6k"
    assert all(
        doc.source_quality_tier == SourceQualityTier.primary_regulatory
        and doc.document_id.startswith("sec:")
        for doc in result.documents
    )


@pytest.mark.parametrize(
    ("variant_name", "html"),
    [
        (
            "nested_d_risk_factors_and_ampersand_item5",
            """
            <html><body>
              <h2>Item 3. Key Information</h2>
              <p>Summary note: see Item 3D. Risk Factors for a detailed overview of risks facing our cloud clusters.</p>
              <h3>D. Risk Factors</h3>
              <p>Power grid constraints, GPU supply bottlenecks, and customer concentration could reduce utilization.
              For our corporate history and footprint, see Item 4. Information on the Company below.
              Also refer to Item 4.<br/>Information on the Company regarding subsidiary structure.</p>
              <h2>Item 4. Information about the Company</h2>
              <p>We operate purpose-built AI data centers with liquid-cooled compute clusters for training workloads.</p>
              <h2>Item 5. Operating &amp; Financial Review</h2>
              <p>Operating revenue grew rapidly as contracted megawatts came online across European and US sites.</p>
              <h2>Item 6. Directors, Senior Management and Employees</h2>
            </body></html>
            """,
        ),
        (
            "item_3_dot_d_and_mda_fallback_single_line",
            (
                "<html><body>"
                "Item 3.D. Risk Factors Sovereign AI demand concentration and export restrictions pose material risks. "
                "Item 4. Information on the Company Dedicated neocloud provider operating multi-region GPU infrastructure. "
                "Item 5. Management's Discussion &amp; Analysis of Financial Condition and Results of Operations "
                "Revenue doubled year over year as annualized run-rate capacity increased substantially. "
                "Signatures"
                "</body></html>"
            ),
        ),
    ],
)
def test_fetch_handles_20f_heading_variants_peer_selection_and_inline_cross_refs(
    monkeypatch,
    variant_name,
    html,
):
    del variant_name
    filings = {
        "form": ["20-F"],
        "accessionNumber": ["0001-20f-var"],
        "primaryDocument": ["20f.htm"],
        "filingDate": ["2026-04-01"],
        "reportDate": ["2025-12-31"],
    }
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-20f-var": html})

    result = ingestor.fetch("NBIS")
    docs_by_type = {doc.source_type: doc.text for doc in result.documents}

    assert len(docs_by_type) == 3
    assert "Item 4. Information on the Company below" not in docs_by_type[SourceType.filing_business]
    assert "regarding subsidiary structure" not in docs_by_type[SourceType.filing_business]
    assert (
        "Power grid constraints" in docs_by_type[SourceType.filing_risk]
        or "Sovereign AI demand concentration" in docs_by_type[SourceType.filing_risk]
    )
    assert (
        "purpose-built AI data centers" in docs_by_type[SourceType.filing_business]
        or "Dedicated neocloud provider" in docs_by_type[SourceType.filing_business]
    )
    assert (
        "contracted megawatts came online" in docs_by_type[SourceType.filing_mda]
        or "annualized run-rate capacity increased" in docs_by_type[SourceType.filing_mda]
    )


@pytest.mark.parametrize("ending_marker", ["<h2>Signatures</h2>", ""])
def test_fetch_20fa_partial_amendment_and_per_section_fallback_to_20f(monkeypatch, ending_marker):
    filings = {
        "form": ["20-F/A", "20-F"],
        "accessionNumber": ["0002-20fa", "0001-20f"],
        "primaryDocument": ["20fa.htm", "20f.htm"],
        "filingDate": ["2026-05-01", "2026-03-30"],
        "reportDate": ["2025-12-31", "2025-12-31"],
    }
    html_by_acc = {
        "0002-20fa": (
            "<html><body>"
            "<p>Explanatory Note: Amending Item 5 only.</p>"
            "<h2>Item 5. Operating and Financial Review and Prospects</h2>"
            "<p>Restated operating and financial review reflects higher GPU cluster lease revenue and revised capex.</p>"
            f"{ending_marker}"
            "</body></html>"
        ),
        "0001-20f": _load_fixture("edgar_20f_simple.html"),
    }
    ingestor = _stub_ingestor(monkeypatch, filings, html_by_acc)

    result = ingestor.fetch("NBIS")
    by_type = {doc.source_type: doc for doc in result.documents}

    assert by_type[SourceType.filing_mda].accession_number == "0002-20fa"
    assert "Restated operating and financial review" in by_type[SourceType.filing_mda].text
    assert by_type[SourceType.filing_business].accession_number == "0001-20f"
    assert by_type[SourceType.filing_risk].accession_number == "0001-20f"


def test_fetch_20f_rejects_toc_stubs_and_reports_missing_sections_as_extraction_failed(monkeypatch):
    filings = {
        "form": ["20-F"],
        "accessionNumber": ["0001-20f-empty"],
        "primaryDocument": ["20f-empty.htm"],
        "filingDate": ["2026-03-30"],
        "reportDate": ["2025-12-31"],
    }
    toc_only_html = """
    <html><body>
      <table>
        <tr><td>Item 3D. Risk Factors</td><td>12</td></tr>
        <tr><td>Item 4. Information on the Company</td><td>45</td></tr>
        <tr><td>Item 5. Operating and Financial Review and Prospects</td><td>68</td></tr>
      </table>
      <h2>Item 3D. Risk Factors</h2>
      <p>See page 12.</p>
      <h2>Item 6. Directors</h2>
    </body></html>
    """
    ingestor = _stub_ingestor(monkeypatch, filings, {"0001-20f-empty": toc_only_html})

    result = ingestor.fetch("NBIS")

    assert result.documents == []
    cov_by_type = {cov.source_type: cov for cov in result.coverage}
    assert cov_by_type[SourceType.filing_business].status == "extraction_failed"
    assert cov_by_type[SourceType.filing_business].detail == "section_not_found:20-F"
    for section in (SourceType.filing_risk, SourceType.filing_mda):
        assert cov_by_type[section].status == "extraction_failed"
        assert cov_by_type[section].detail.startswith("section_not_found:20-F")
