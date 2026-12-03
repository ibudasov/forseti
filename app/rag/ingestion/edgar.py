"""SEC EDGAR ingestor for filing sections and official earnings releases."""
from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Iterable

import requests

from app.db.models import SourceQualityTier, SourceType
from app.rag.ingestion.base import IngestionResult, RawDocument, SourceCoverage

logger = logging.getLogger(__name__)

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
EDGAR_FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/index.json"

_HTML_BREAK_RE = re.compile(r"</?(?:div|p|br|tr|li|table|h\d|section|article)[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_ITEM_2_02_RE = re.compile(r"\bitem\s+2\.?02\b", re.IGNORECASE)
_REFERENCES_EX99_1_RE = re.compile(r"(?:exhibit|ex[._-]?)\s*99\.?1\b|\b99\.1\b", re.IGNORECASE)
_EX99_1_FILENAME_RE = re.compile(
    r"(?<![0-9])(?:ex(?:hibit)?[-_.]*)?99[-_.]?1(?![0-9])",
    re.IGNORECASE,
)
_ITEM_CODE_RE = re.compile(r"^(\d+(?:\.\d+)?[A-Za-z]?)\b")
_EX99_FALLBACK_NAME_RE = re.compile(r"(?:ex99|exhibit99|press|earnings|release)", re.IGNORECASE)
_ANCHOR_HREF_RE = re.compile(r"""<a\b[^>]*href=["']([^"']+)["'][^>]*>(.*?)</a>""", re.IGNORECASE | re.DOTALL)
_SKIP_EXHIBIT_NAME_RE = re.compile(r"^(?:r\d+\.htm|filingsummary\.xml|index.*\.htm)$", re.IGNORECASE)
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503})
_MAX_EARNINGS_FILINGS_TO_SCAN = 15
_MIN_SECTION_CHARS = 40
_MIN_SECTION_WORDS = 5
_SECTION_PATTERNS: dict[SourceType, dict[str, tuple[re.Pattern[str], ...]]] = {
    SourceType.filing_business: {
        "10-K": (
            re.compile(
                r"(?:^|\n)\s*item\s+1\b[^a-z0-9]{0,200}business\b(.*?)"
                r"(?=(?:^|\n)\s*item\s+1a\b|(?:^|\n)\s*item\s+2\b)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+1\b[^a-z0-9]{0,200}business\b(.*?)(?=item\s+1a\b|item\s+2\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_risk: {
        "10-K": (
            re.compile(
                r"(?:^|\n)\s*item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=(?:^|\n)\s*item\s+1b\b|(?:^|\n)\s*item\s+2\b|(?:^|\n)\s*item\s+7\b)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)(?=item\s+1b\b|item\s+2\b|item\s+7\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"(?:^|\n)\s*part\s+(?:ii|2)\b(?:(?!(?:^|\n)\s*part\s+(?:i|1)\b).)*?"
                r"(?:^|\n)\s*item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=(?:^|\n)\s*item\s+(?:2|3|4|5|6)\b|(?:^|\n)\s*signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"part\s+(?:ii|2)\b(?:(?!\bpart\s+(?:i|1)\b).)*?"
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=item\s+(?:2|3|4|5|6)\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"(?:^|\n)\s*item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=(?:^|\n)\s*item\s+(?:2|3|4|5|6)\b|(?:^|\n)\s*signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)(?=item\s+(?:2|3|4|5|6)\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_mda: {
        "10-K": (
            re.compile(
                r"(?:^|\n)\s*item\s+7\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=(?:^|\n)\s*item\s+7a\b|(?:^|\n)\s*item\s+8\b)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+7\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=item\s+7a\b|item\s+8\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"(?:^|\n)\s*item\s+2\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=(?:^|\n)\s*item\s+3\b|(?:^|\n)\s*item\s+4\b)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+2\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=item\s+3\b|item\s+4\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.earnings_release: {
        "8-K": (
            re.compile(
                r"item\s+2\.?02\b[^a-z0-9]{0,40}results\s+of\s+operations\s+and\s+financial\s+condition"
                r"(.*?)(?=item\s+\d|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"results\s+of\s+operations\s+and\s+financial\s+condition(.*?)(?=item\s+\d|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "6-K": (
            re.compile(
                r"earnings\s+release(.*?)(?=signature|exhibit|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
}


@dataclass(frozen=True)
class FilingMetadata:
    form_type: str
    accession_number: str
    primary_document: str
    filing_date: datetime
    report_date: date | None
    items: tuple[str, ...] = ()

    @property
    def canonical_form(self) -> str:
        return self.form_type.replace("/A", "")


@dataclass(frozen=True)
class CompanyInfo:
    cik: int
    name: str


@dataclass(frozen=True)
class SectionExtraction:
    source_type: SourceType
    documents: list[RawDocument]
    status: str
    detail: str


def _normalize_html(raw: str) -> str:
    text = _HTML_BREAK_RE.sub("\n", raw)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def _is_substantive_section_body(body: str) -> bool:
    """Reject Table-of-Contents page numbers and empty stubs."""
    return len(body) >= _MIN_SECTION_CHARS and len(_WORD_RE.findall(body)) >= _MIN_SECTION_WORDS


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value)


def _parse_items(raw_items: object) -> tuple[str, ...]:
    if not raw_items:
        return ()
    if isinstance(raw_items, str):
        tokens = raw_items.split(",")
    elif isinstance(raw_items, (list, tuple)):
        tokens = list(raw_items)
    else:
        tokens = []
    normalized: list[str] = []
    for token in tokens:
        cleaned = re.sub(r"^item\s+", "", str(token).strip(), flags=re.IGNORECASE)
        if not cleaned:
            continue
        code_match = _ITEM_CODE_RE.match(cleaned)
        item_code = code_match.group(1) if code_match else cleaned.rstrip(".,;: ")
        if item_code:
            normalized.append(item_code)
    return tuple(normalized)


def _periodic_candidates(filings_list: list[FilingMetadata]) -> list[FilingMetadata]:
    candidates: list[FilingMetadata] = []
    for filing in filings_list:
        candidates.append(filing)
        if not filing.form_type.endswith("/A"):
            break
    return candidates


def _is_item_2_02_filing(filing: FilingMetadata, normalized_text: str) -> bool:
    if filing.canonical_form == "6-K":
        return True
    if filing.items:
        return "2.02" in filing.items
    return bool(_ITEM_2_02_RE.search(normalized_text))


def _is_candidate_exhibit_name(name: str, primary_document: str) -> bool:
    lowered = name.lower()
    if not lowered or lowered == primary_document.lower():
        return False
    if not lowered.endswith((".htm", ".html", ".txt")):
        return False
    return not _SKIP_EXHIBIT_NAME_RE.match(lowered)


def _exhibit_href_candidates(filing_html: str) -> list[str]:
    candidates: list[str] = []
    for href, label in _ANCHOR_HREF_RE.findall(filing_html):
        clean_href = href.split("#", 1)[0].split("?", 1)[0].rsplit("/", 1)[-1].strip()
        if not clean_href:
            continue
        if _REFERENCES_EX99_1_RE.search(label) or _EX99_1_FILENAME_RE.search(clean_href):
            candidates.append(clean_href)
    return candidates


def _select_exhibit_99_1_filename(
    items: list[object],
    primary_document: str,
    filing_html: str,
) -> str | None:
    valid_names = [
        str(entry["name"])
        for entry in items
        if isinstance(entry, dict) and _is_candidate_exhibit_name(str(entry.get("name", "")), primary_document)
    ]
    for entry in items:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", ""))
        if name not in valid_names:
            continue
        metadata_blob = " ".join(str(entry.get(key, "")) for key in ("name", "type", "description"))
        if _EX99_1_FILENAME_RE.search(metadata_blob):
            return name
    valid_lookup = {name.lower(): name for name in valid_names}
    for href_name in _exhibit_href_candidates(filing_html):
        matched = valid_lookup.get(href_name.lower())
        if matched is not None:
            return matched
    return next((name for name in valid_names if _EX99_FALLBACK_NAME_RE.search(name)), None)


class SECEdgarIngestor:
    """Fetch the latest filing sections needed by the fundamental evidence pack."""

    def __init__(
        self,
        user_agent: str,
        *,
        request_delay_seconds: float = 0.15,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ) -> None:
        self._user_agent = user_agent
        self._request_delay_seconds = request_delay_seconds
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._last_request_at: float | None = None
        self._session = requests.Session()
        self._session.headers["User-Agent"] = user_agent

    def fetch(self, ticker: str) -> IngestionResult:
        normalized_ticker = ticker.upper()
        try:
            company = self._resolve_company(normalized_ticker)
            filings = self._load_recent_filings(company.cik)
        except Exception as exc:
            logger.warning("EDGAR metadata fetch failed for %s: %s", normalized_ticker, exc)
            return IngestionResult(
                documents=[],
                coverage=[
                    self._error_note(normalized_ticker, SourceType.filing_business, exc),
                    self._error_note(normalized_ticker, SourceType.filing_risk, exc),
                    self._error_note(normalized_ticker, SourceType.filing_mda, exc),
                    self._error_note(normalized_ticker, SourceType.earnings_release, exc),
                ],
            )

        extracted_sections = [
            self._extract_periodic_sections(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
                forms=("10-K", "10-K/A"),
                section_types=(SourceType.filing_business, SourceType.filing_risk, SourceType.filing_mda),
            ),
            self._extract_periodic_sections(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
                forms=("10-Q", "10-Q/A"),
                section_types=(SourceType.filing_risk, SourceType.filing_mda),
            ),
            self._extract_earnings_releases(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
            ),
        ]

        documents = [document for batch in extracted_sections for extraction in batch for document in extraction.documents]
        coverage = self._build_coverage(normalized_ticker, extracted_sections)
        return IngestionResult(documents=documents, coverage=coverage)

    def _throttle(self) -> None:
        if self._request_delay_seconds <= 0 or self._last_request_at is None:
            return
        remaining = self._request_delay_seconds - (time.monotonic() - self._last_request_at)
        if remaining > 0:
            time.sleep(remaining)

    def _retry_delay(self, response: requests.Response | None, attempt: int) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    pass
        return self._backoff_seconds * float(2**attempt)

    def _get_with_retry(self, url: str, *, timeout: int) -> requests.Response:
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                response = self._session.get(url, timeout=timeout)
            except (requests.Timeout, requests.ConnectionError):
                self._last_request_at = time.monotonic()
                if attempt >= self._max_retries:
                    raise
                time.sleep(self._retry_delay(None, attempt))
                continue

            self._last_request_at = time.monotonic()
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                time.sleep(self._retry_delay(response, attempt))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError(f"EDGAR request failed after retries: {url}")

    def _resolve_company(self, ticker: str) -> CompanyInfo:
        response = self._get_with_retry(EDGAR_TICKERS_URL, timeout=10)
        for entry in response.json().values():
            if entry.get("ticker", "").upper() == ticker:
                return CompanyInfo(cik=int(entry["cik_str"]), name=entry.get("title", ticker))
        raise ValueError(f"CIK not found for ticker {ticker}")

    def _load_recent_filings(self, cik: int) -> dict:
        response = self._get_with_retry(EDGAR_SUBMISSIONS_URL.format(cik=cik), timeout=10)
        return response.json().get("filings", {}).get("recent", {})

    def _matching_filings(self, filings: dict, forms: tuple[str, ...]) -> list[FilingMetadata]:
        all_forms = filings.get("form", [])
        accessions = filings.get("accessionNumber", [])
        documents = filings.get("primaryDocument", [])
        filing_dates = filings.get("filingDate", [])
        report_dates = filings.get("reportDate", [])
        raw_items = filings.get("items", [])
        matches: list[FilingMetadata] = []
        for index, (form, accession, document, filing_date, report_date) in enumerate(
            zip(all_forms, accessions, documents, filing_dates, report_dates)
        ):
            if form not in forms:
                continue
            items = _parse_items(raw_items[index]) if index < len(raw_items) else ()
            matches.append(
                FilingMetadata(
                    form_type=form,
                    accession_number=accession,
                    primary_document=document or "index.htm",
                    filing_date=datetime.fromisoformat(filing_date).replace(tzinfo=timezone.utc),
                    report_date=_parse_date(report_date),
                    items=items,
                )
            )
        return matches

    def _latest_filing(self, filings: dict, forms: tuple[str, ...]) -> FilingMetadata | None:
        return next(iter(self._matching_filings(filings, forms)), None)

    def _extract_periodic_sections(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filings: dict,
        forms: tuple[str, ...],
        section_types: tuple[SourceType, ...],
    ) -> list[SectionExtraction]:
        candidates = _periodic_candidates(self._matching_filings(filings, forms))
        if not candidates:
            return self._missing_extractions(section_types, "filing_not_available")

        best_by_type: dict[SourceType, SectionExtraction] = {}
        remaining = list(section_types)
        for filing in candidates:
            batch = self._extract_sections_for_filing(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
                section_types=tuple(remaining),
            )
            for extraction in batch:
                if extraction.documents or extraction.source_type not in best_by_type:
                    best_by_type[extraction.source_type] = extraction
            remaining = [st for st in section_types if not best_by_type[st].documents]
            if not remaining:
                break
        return [best_by_type[source_type] for source_type in section_types]

    def _extract_earnings_releases(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filings: dict,
    ) -> list[SectionExtraction]:
        candidates = self._matching_filings(filings, ("8-K", "8-K/A", "6-K"))
        if not candidates:
            return self._missing_extractions((SourceType.earnings_release,), "filing_not_available")

        probe_candidates = [
            filing
            for filing in candidates
            if filing.canonical_form == "6-K" or not filing.items or "2.02" in filing.items
        ][:_MAX_EARNINGS_FILINGS_TO_SCAN]
        if not probe_candidates:
            return self._missing_extractions((SourceType.earnings_release,), "item_2_02_not_available")

        last_failure: SectionExtraction | None = None
        for filing in probe_candidates:
            extraction, is_earnings_candidate = self._try_extract_earnings_candidate(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
            )
            if extraction is not None and extraction.documents:
                return [extraction]
            if is_earnings_candidate and extraction is not None:
                last_failure = extraction
        if last_failure is not None:
            return [last_failure]
        return self._missing_extractions((SourceType.earnings_release,), "item_2_02_not_available")

    def _try_extract_earnings_candidate(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata,
    ) -> tuple[SectionExtraction | None, bool]:
        try:
            filing_html = self._fetch_filing_html(cik, filing)
        except Exception as exc:
            logger.warning("EDGAR filing fetch failed for %s %s: %s", ticker, filing.accession_number, exc)
            return (
                SectionExtraction(
                    source_type=SourceType.earnings_release,
                    documents=[],
                    status="provider_error",
                    detail=str(exc),
                ),
                True,
            )

        normalized_text = _normalize_html(filing_html)
        if not _is_item_2_02_filing(filing, normalized_text):
            return None, False

        if _REFERENCES_EX99_1_RE.search(normalized_text):
            exhibit = self._try_extract_exhibit_99_1(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
                filing_html=filing_html,
            )
            if exhibit is not None:
                return exhibit, True

        raw_ext = "txt" if filing.primary_document.lower().endswith(".txt") else "html"
        inline = self._extract_section(
            ticker=ticker,
            company_name=company_name,
            cik=cik,
            filing=filing,
            normalized_text=normalized_text,
            source_type=SourceType.earnings_release,
            raw_payload=filing_html,
            raw_extension=raw_ext,
        )
        return inline, True

    def _try_extract_exhibit_99_1(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata,
        filing_html: str,
    ) -> SectionExtraction | None:
        accession = filing.accession_number.replace("-", "")
        index_url = EDGAR_FILING_INDEX_URL.format(cik=cik, accession=accession)
        try:
            items = self._get_with_retry(index_url, timeout=15).json().get("directory", {}).get("item", [])
            exhibit_doc = _select_exhibit_99_1_filename(items, filing.primary_document, filing_html)
            if exhibit_doc is None:
                return None
            exhibit_url = EDGAR_FILING_URL.format(cik=cik, accession=accession, document=exhibit_doc)
            exhibit_html = self._get_with_retry(exhibit_url, timeout=30).text
        except Exception as exc:
            logger.warning("EDGAR Exhibit 99.1 fetch failed for %s %s: %s", ticker, filing.accession_number, exc)
            return None

        exhibit_text = re.sub(r"\s{2,}", " ", _normalize_html(exhibit_html)).strip()
        if not _is_substantive_section_body(exhibit_text):
            return None

        raw_ext = "txt" if exhibit_doc.lower().endswith(".txt") else "html"
        document = RawDocument(
            ticker=ticker,
            source_type=SourceType.earnings_release,
            document_id=f"sec:{filing.accession_number}",
            source_url=exhibit_url,
            publisher=company_name,
            title=self._document_title(ticker, filing, SourceType.earnings_release),
            text=exhibit_text,
            source_quality_tier=SourceQualityTier.primary_regulatory,
            published_at=filing.filing_date,
            form_type=filing.form_type,
            accession_number=filing.accession_number,
            period_end=filing.report_date,
            raw_payload=exhibit_html,
            raw_extension=raw_ext,
        )
        return SectionExtraction(
            source_type=SourceType.earnings_release,
            documents=[document],
            status="available",
            detail=f"exhibit_99_1_extracted:{filing.form_type}",
        )

    def _missing_extractions(
        self,
        section_types: tuple[SourceType, ...],
        detail: str,
    ) -> list[SectionExtraction]:
        return [
            SectionExtraction(
                source_type=source_type,
                documents=[],
                status="missing",
                detail=detail,
            )
            for source_type in section_types
        ]

    def _extract_sections_for_filing(
        self,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata | None,
        section_types: tuple[SourceType, ...],
    ) -> list[SectionExtraction]:
        if filing is None:
            return self._missing_extractions(section_types, "filing_not_available")

        try:
            filing_html = self._fetch_filing_html(cik, filing)
        except Exception as exc:
            logger.warning("EDGAR filing fetch failed for %s %s: %s", ticker, filing.accession_number, exc)
            return [
                SectionExtraction(
                    source_type=source_type,
                    documents=[],
                    status="provider_error",
                    detail=str(exc),
                )
                for source_type in section_types
            ]

        normalized_text = _normalize_html(filing_html)
        raw_ext = "txt" if filing.primary_document.lower().endswith(".txt") else "html"
        return [
            self._extract_section(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
                normalized_text=normalized_text,
                source_type=source_type,
                raw_payload=filing_html,
                raw_extension=raw_ext,
            )
            for source_type in section_types
        ]

    def _fetch_filing_html(self, cik: int, filing: FilingMetadata) -> str:
        accession = filing.accession_number.replace("-", "")
        filing_url = EDGAR_FILING_URL.format(
            cik=cik,
            accession=accession,
            document=filing.primary_document,
        )
        response = self._get_with_retry(filing_url, timeout=30)
        return response.text

    def _extract_section(
        self,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata,
        normalized_text: str,
        source_type: SourceType,
        *,
        raw_payload: str | None = None,
        raw_extension: str | None = None,
    ) -> SectionExtraction:
        patterns = _SECTION_PATTERNS.get(source_type, {}).get(filing.canonical_form, ())
        candidates: list[str] = []
        for pattern in patterns:
            for match in pattern.finditer(normalized_text):
                body = re.sub(r"\s{2,}", " ", match.group(1)).strip()
                if _is_substantive_section_body(body):
                    candidates.append(body)
            if candidates:
                break

        if candidates:
            body = max(candidates, key=len)
            document = RawDocument(
                ticker=ticker,
                source_type=source_type,
                document_id=f"sec:{filing.accession_number}",
                source_url=self._filing_url(cik, filing),
                publisher=company_name,
                title=self._document_title(ticker, filing, source_type),
                text=body,
                source_quality_tier=SourceQualityTier.primary_regulatory,
                published_at=filing.filing_date,
                form_type=filing.form_type,
                accession_number=filing.accession_number,
                period_end=filing.report_date,
                raw_payload=raw_payload,
                raw_extension=raw_extension,
            )
            return SectionExtraction(
                source_type=source_type,
                documents=[document],
                status="available",
                detail=f"section_extracted:{filing.form_type}",
            )

        return SectionExtraction(
            source_type=source_type,
            documents=[],
            status="extraction_failed",
            detail=f"section_not_found:{filing.form_type}",
        )

    def _build_coverage(
        self,
        ticker: str,
        extracted_sections: Iterable[list[SectionExtraction]],
    ) -> list[SourceCoverage]:
        grouped: dict[SourceType, list[SectionExtraction]] = {
            SourceType.filing_business: [],
            SourceType.filing_risk: [],
            SourceType.filing_mda: [],
            SourceType.earnings_release: [],
        }
        for batch in extracted_sections:
            for extraction in batch:
                grouped[extraction.source_type].append(extraction)

        coverage: list[SourceCoverage] = []
        for source_type, extractions in grouped.items():
            documents = [document for extraction in extractions for document in extraction.documents]
            if documents:
                detail = ",".join(extraction.detail for extraction in extractions if extraction.documents)
                status = "available"
            else:
                status = self._worst_status(extractions)
                detail = ",".join(extraction.detail for extraction in extractions) or "missing"
            coverage.append(
                SourceCoverage(
                    ticker=ticker,
                    source_type=source_type,
                    source_quality_tier=SourceQualityTier.primary_regulatory,
                    status=status,
                    detail=detail,
                    document_count=len(documents),
                    latest_published_at=max(
                        (document.published_at for document in documents if document.published_at),
                        default=None,
                    ),
                )
            )
        return coverage

    def _worst_status(self, extractions: list[SectionExtraction]) -> str:
        if any(extraction.status == "provider_error" for extraction in extractions):
            return "provider_error"
        if any(extraction.status == "extraction_failed" for extraction in extractions):
            return "extraction_failed"
        return "missing"

    def _document_title(self, ticker: str, filing: FilingMetadata, source_type: SourceType) -> str:
        title_suffix = {
            SourceType.filing_business: "Business",
            SourceType.filing_risk: "Risk Factors",
            SourceType.filing_mda: "MD&A",
            SourceType.earnings_release: "Earnings Release",
        }[source_type]
        return f"{ticker} {filing.form_type} {title_suffix}"

    def _filing_url(self, cik: int, filing: FilingMetadata) -> str:
        accession = filing.accession_number.replace("-", "")
        return EDGAR_FILING_URL.format(
            cik=cik,
            accession=accession,
            document=filing.primary_document,
        )

    def _error_note(self, ticker: str, source_type: SourceType, error: Exception) -> SourceCoverage:
        return SourceCoverage(
            ticker=ticker,
            source_type=source_type,
            source_quality_tier=SourceQualityTier.primary_regulatory,
            status="provider_error",
            detail=str(error),
        )
