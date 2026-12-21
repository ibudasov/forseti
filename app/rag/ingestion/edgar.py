"""SEC EDGAR ingestor for filing sections and official earnings releases."""
from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Collection, Iterable

import requests

from app.db.models import SourceQualityTier, SourceType
from app.rag.ingestion.base import IngestionResult, RawDocument, SourceCoverage

logger = logging.getLogger(__name__)

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
EDGAR_INDEX_JSON_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/index.json"

_HTML_BREAK_RE = re.compile(
    r"</?(?:div|p|br|tr|li|table|h\d|section|article|hr|blockquote|dd|dt|ul|ol|pre|thead|tbody|tfoot)\b[^>]*>",
    re.IGNORECASE,
)
_HTML_CELL_RE = re.compile(r"</?(?:td|th)\b[^>]*>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_ITEM_202_RE = re.compile(r"\bitem\s+2\.?02\b", re.IGNORECASE)
_EXHIBIT_99_1_TEXT_RE = re.compile(r"(?:exhibit|ex[._-]?)\s*99\.?1\b|\b99\.1\b", re.IGNORECASE)
_EXCLUDED_EXHIBIT_99_RE = re.compile(
    r"(?<![0-9])99(?:[-_.]?d|[-_.])?(?:0(?![0-9])|0[02-9]|1[0-9]|[2-9][0-9]?)(?![0-9])",
    re.IGNORECASE,
)
_PRESS_RELEASE_TEXT_RE = re.compile(r"\b(?:press|earnings|news)\s+release\b", re.IGNORECASE)
_INNERMOST_TR_RE = re.compile(r"<tr\b[^>]*>((?:(?!<tr\b).)*?)</tr>", re.IGNORECASE | re.DOTALL)
_INDEX_DOC_RE = re.compile(
    r"(?:-index(?:-headers)?\.html?$|^r\d+\.htm$|^filingsummary\.xml$|^index.*\.htm$)",
    re.IGNORECASE,
)
_FULL_SUBMISSION_TXT_RE = re.compile(r"^\d{10}-\d{2}-\d{6}\.txt$")
_EXHIBIT_99_1_NAME_RE = re.compile(
    r"(?:ex(?:h|hibit)?[-_.]?99[-_.d]?1(?![0-9])|(?<![0-9])99[-_.d]?1(?![0-9]))",
    re.IGNORECASE,
)
_PRESS_RELEASE_NAME_RE = re.compile(
    r"(?:(?:press|earnings|news)[-_.]?rel(?:ease|ea)?|earningsre|"
    r"ex(?:h|hibit)?[-_.]?99(?![-_.d]?[02-9]|[-_.d]?1[0-9]))",
    re.IGNORECASE,
)
_ITEM_CODE_RE = re.compile(r"^(\d+(?:\.\d+)?[A-Za-z]?)\b")
_ANCHOR_HREF_RE = re.compile(r"""<a\b[^>]*href=["']([^"']+)["'][^>]*>(.*?)</a>""", re.IGNORECASE | re.DOTALL)
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503})
_MIN_SECTION_CHARS = 40
_MIN_SECTION_WORDS = 5
_MAX_FILINGS_SCAN = 10
_MAX_EARNINGS_FILINGS_TO_SCAN = 15

_SECTION_PATTERNS: dict[SourceType, dict[str, tuple[re.Pattern[str], ...]]] = {
    SourceType.filing_business: {
        "10-K": (
            re.compile(
                r"item\s+1\b[^a-z0-9]{0,200}business\b(.*?)(?=\n\s*(?:item\s+1a\b|item\s+2\b))",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"(?:^|\n)\s*item\s+4\b[^a-z0-9]{0,200}information\s+(?:on|about)\s+the\s+company\b(.*?)"
                r"(?=\n\s*(?:item\s+4a\b|item\s+5\b|item\s+6\b|signatures?\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_risk: {
        "10-K": (
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=\n\s*(?:item\s+1b\b|item\s+1c\b|item\s+2\b|item\s+7\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"(?:^|\n)\s*item\s+3\.?\s*d\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=\n\s*(?:item\s+4\b|item\s+4a\b|item\s+5\b|part\s+ii\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"(?:^|\n)\s*(?:3\.?\s*)?d\b[^a-z0-9\n]{1,20}risk\s+factors\b(.*?)"
                r"(?=\n\s*(?:item\s+4\b|item\s+4a\b|item\s+5\b|part\s+ii\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"(?:^|\n)\s*part\s+(?:ii|2)\b(?:(?!(?:^|\n)\s*part\s+(?:i|1)\b).)*?"
                r"(?:^|\n)\s*item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=\n\s*(?:item\s+[23456]\b|part\s+ii\b|signatures?\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=\n\s*(?:item\s+[23456]\b|part\s+ii\b|signatures?\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_mda: {
        "10-K": (
            re.compile(
                r"item\s+7\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=\n\s*(?:item\s+7a\b|item\s+8\b))",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"(?:^|\n)\s*item\s+5\b[^a-z0-9]{0,200}operating\s*(?:and|&)\s*financial\s+review"
                r"(?:\s*(?:and|&)\s*prospects)?(.*?)"
                r"(?=\n\s*(?:item\s+6\b|item\s+7\b|item\s+8\b|part\s+ii\b|signatures?\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"(?:^|\n)\s*item\s+5\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?(.*?)"
                r"(?=\n\s*(?:item\s+6\b|item\s+7\b|item\s+8\b|part\s+ii\b|signatures?\b)|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"item\s+2\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=\n\s*(?:item\s+3\b|item\s+4\b))",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.earnings_release: {
        "8-K": (
            re.compile(
                r"item\s+2\.?02\b[^a-z0-9]{0,40}results\s+of\s+operations\s*(?:and|&)\s*financial\s+condition"
                r"(.*?)(?=item\s+\d|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"results\s+of\s+operations\s*(?:and|&)\s*financial\s+condition(.*?)(?=item\s+\d|\Z)",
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
_SINGLE_LINE_PATTERNS: dict[SourceType, dict[str, tuple[re.Pattern[str], ...]]] = {
    SourceType.filing_business: {
        "10-K": (
            re.compile(
                r"item\s+1\b[^a-z0-9]{0,200}business\b(.*?)(?=item\s+1a\b|item\s+2\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"item\s+4\b[^a-z0-9]{0,200}information\s+(?:on|about)\s+the\s+company\b(.*?)"
                r"(?=item\s+4a\b|item\s+5\b|item\s+6\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_risk: {
        "10-K": (
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=item\s+1b\b|item\s+1c\b|item\s+2\b|item\s+7\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"item\s+3\.?\s*d\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=item\s+4\b|item\s+4a\b|item\s+5\b|part\s+ii\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"(?:^|\b)(?:3\.?\s*)?d\b[^a-z0-9]{1,20}risk\s+factors\b(.*?)"
                r"(?=item\s+4\b|item\s+4a\b|item\s+5\b|part\s+ii\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"part\s+(?:ii|2)\b(?:(?!\bpart\s+(?:i|1)\b).)*?"
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=item\s+[23456]\b|part\s+ii\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+1a\b[^a-z0-9]{0,200}risk\s+factors\b(.*?)"
                r"(?=item\s+[23456]\b|part\s+ii\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    },
    SourceType.filing_mda: {
        "10-K": (
            re.compile(
                r"item\s+7\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=item\s+7a\b|item\s+8\b)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "20-F": (
            re.compile(
                r"item\s+5\b[^a-z0-9]{0,200}operating\s*(?:and|&)\s*financial\s+review"
                r"(?:\s*(?:and|&)\s*prospects)?(.*?)"
                r"(?=item\s+6\b|item\s+7\b|item\s+8\b|part\s+ii\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"item\s+5\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?(.*?)"
                r"(?=item\s+6\b|item\s+7\b|item\s+8\b|part\s+ii\b|signatures?\b|\Z)",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
        "10-Q": (
            re.compile(
                r"item\s+2\b[^a-z0-9]{0,200}management.?s\s+discussion\s*(?:and|&)\s*analysis"
                r"(?:\s+of\s+financial\s+condition\s*(?:and|&)\s*results\s+of\s+operations)?"
                r"(.*?)(?=item\s+3\b|item\s+4\b)",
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
    text = raw
    if _HTML_BREAK_RE.search(text):
        text = re.sub(r"\r?\n", " ", text)
    text = _HTML_BREAK_RE.sub("\n", text)
    text = _HTML_CELL_RE.sub(" ", text)
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = _ZERO_WIDTH_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def _is_substantive_section_body(body: str) -> bool:
    """Reject Table-of-Contents page numbers and empty stubs."""
    return len(body) >= _MIN_SECTION_CHARS and len(_WORD_RE.findall(body)) >= _MIN_SECTION_WORDS


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _parse_filing_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_items(raw_items: Any) -> tuple[str, ...]:
    if not raw_items:
        return ()
    tokens: list[str] = []
    if isinstance(raw_items, str):
        tokens.extend(raw_items.split(","))
    elif isinstance(raw_items, (list, tuple)):
        for entry in raw_items:
            tokens.extend(str(entry).split(","))
    normalized: list[str] = []
    for token in tokens:
        cleaned = re.sub(r"^item\s+", "", token.strip(), flags=re.IGNORECASE)
        if not cleaned:
            continue
        code_match = _ITEM_CODE_RE.match(cleaned)
        item_code = code_match.group(1) if code_match else cleaned.rstrip(".,;: ")
        if item_code:
            normalized.append(item_code)
    return tuple(normalized)


def _patterns_for_section(
    source_type: SourceType,
    canonical_form: str,
    normalized_text: str,
) -> tuple[re.Pattern[str], ...]:
    if "\n" not in normalized_text:
        single_line = _SINGLE_LINE_PATTERNS.get(source_type, {}).get(canonical_form)
        if single_line is not None:
            return single_line
    return _SECTION_PATTERNS.get(source_type, {}).get(canonical_form, ())


def _match_section_candidates(
    patterns: tuple[re.Pattern[str], ...],
    normalized_text: str,
    stop_on_first_match: bool = True,
) -> list[str]:
    candidates: list[str] = []
    for pattern in patterns:
        for match in pattern.finditer(normalized_text):
            body = re.sub(r"\s{2,}", " ", match.group(1)).strip()
            if _is_substantive_section_body(body):
                candidates.append(body)
        if candidates and stop_on_first_match:
            break
    return candidates


def _should_try_exhibit_99_1(filing: FilingMetadata, normalized_text: str) -> bool:
    if "2.02" in filing.items:
        return True
    if filing.canonical_form == "8-K" and filing.items:
        return False
    return bool(_ITEM_202_RE.search(normalized_text) or _EXHIBIT_99_1_TEXT_RE.search(normalized_text))


def _is_safe_accession(accession: str) -> bool:
    return bool(accession) and accession.isdigit()


def _is_safe_exhibit_filename(name: str) -> bool:
    if not name or ".." in name:
        return False
    return bool(_SAFE_FILENAME_RE.fullmatch(name))


def _is_safe_document_path(document: str) -> bool:
    if not document or document.startswith("/") or ".." in document:
        return False
    if "\\" in document or "?" in document or "#" in document or "://" in document:
        return False
    return all(bool(_SAFE_FILENAME_RE.fullmatch(segment)) for segment in document.split("/"))


def _is_valid_exhibit_filename(name: str, primary_document: str) -> bool:
    if not _is_safe_exhibit_filename(name):
        return False
    lower = name.lower()
    if lower == primary_document.lower():
        return False
    if not lower.endswith((".htm", ".html", ".txt")):
        return False
    return not (_INDEX_DOC_RE.search(lower) or _FULL_SUBMISSION_TXT_RE.match(lower))


def _clean_exhibit_href(href: str) -> str:
    return href.split("#", 1)[0].split("?", 1)[0].rsplit("/", 1)[-1].strip()


def _enclosing_row_text(pos: int, row_spans: list[tuple[int, int, str]]) -> str:
    for start, end, row_text in row_spans:
        if start <= pos < end:
            return row_text
    return ""


def _classify_single_anchor(
    lower_href: str,
    label: str,
    row_text: str,
    exhibit_99_1_hrefs: set[str],
    press_release_hrefs: set[str],
    excluded_hrefs: set[str],
) -> None:
    row_has_99_1 = bool(row_text and _EXHIBIT_99_1_TEXT_RE.search(row_text))
    row_has_other_99 = bool(row_text and _EXCLUDED_EXHIBIT_99_RE.search(row_text))
    if (
        _EXHIBIT_99_1_TEXT_RE.search(label)
        or _EXHIBIT_99_1_NAME_RE.search(lower_href)
        or (row_has_99_1 and not row_has_other_99)
    ):
        exhibit_99_1_hrefs.add(lower_href)
    elif row_has_other_99 and not row_has_99_1:
        excluded_hrefs.add(lower_href)
    elif _PRESS_RELEASE_TEXT_RE.search(label):
        press_release_hrefs.add(lower_href)


def _classify_exhibit_hrefs(filing_html: str) -> tuple[set[str], set[str], set[str]]:
    if not filing_html:
        return set(), set(), set()
    row_spans = [
        (match.start(), match.end(), _normalize_html(match.group(1)))
        for match in _INNERMOST_TR_RE.finditer(filing_html)
    ]
    exhibit_99_1_hrefs: set[str] = set()
    press_release_hrefs: set[str] = set()
    excluded_hrefs: set[str] = set()
    for match in _ANCHOR_HREF_RE.finditer(filing_html):
        clean_href = _clean_exhibit_href(match.group(1))
        if not clean_href:
            continue
        label = _normalize_html(match.group(2))
        row_text = _enclosing_row_text(match.start(), row_spans)
        _classify_single_anchor(
            clean_href.lower(),
            label,
            row_text,
            exhibit_99_1_hrefs,
            press_release_hrefs,
            excluded_hrefs,
        )
    return exhibit_99_1_hrefs, press_release_hrefs, excluded_hrefs


def _exhibit_href_names(filing_html: str) -> set[str]:
    return _classify_exhibit_hrefs(filing_html)[0]


def _is_excluded_exhibit_candidate(
    lower: str,
    metadata_blob: str,
    href_names: set[str],
    excluded_href_names: Collection[str],
) -> bool:
    if _EXCLUDED_EXHIBIT_99_RE.search(lower) and not _EXHIBIT_99_1_NAME_RE.search(lower):
        return True
    if _EXCLUDED_EXHIBIT_99_RE.search(metadata_blob) and not _EXHIBIT_99_1_NAME_RE.search(metadata_blob):
        return True
    return lower in excluded_href_names and lower not in href_names


def _score_exhibit_entry(
    entry: dict[str, Any],
    primary_document: str,
    href_names: set[str],
    release_href_names: Collection[str] = (),
    excluded_href_names: Collection[str] = (),
) -> tuple[tuple[int, int], str] | None:
    name = entry.get("name")
    if not isinstance(name, str) or not _is_valid_exhibit_filename(name, primary_document):
        return None
    lower = name.lower()
    metadata_blob = " ".join(str(entry.get(key, "")) for key in ("type", "description"))
    if _is_excluded_exhibit_candidate(lower, metadata_blob, href_names, excluded_href_names):
        return None
    ext_rank = 0 if lower.endswith((".htm", ".html")) else 1
    if _EXHIBIT_99_1_NAME_RE.search(lower):
        return ((0, ext_rank), name)
    if _EXHIBIT_99_1_NAME_RE.search(metadata_blob):
        return ((1, ext_rank), name)
    if lower in href_names:
        return ((2, ext_rank), name)
    if lower in release_href_names:
        return ((3, ext_rank), name)
    if _PRESS_RELEASE_NAME_RE.search(lower):
        return ((4, ext_rank), name)
    return None


def _select_exhibit_candidates(
    index_payload: dict[str, Any],
    primary_document: str,
    filing_html: str = "",
) -> list[str]:
    directory = index_payload.get("directory")
    if not isinstance(directory, dict):
        return []
    entries = directory.get("item")
    if not isinstance(entries, list):
        return []
    href_names, release_href_names, excluded_href_names = _classify_exhibit_hrefs(filing_html)
    scored: list[tuple[tuple[int, int], str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        scored_entry = _score_exhibit_entry(
            entry,
            primary_document,
            href_names,
            release_href_names=release_href_names,
            excluded_href_names=excluded_href_names,
        )
        if scored_entry is not None:
            scored.append(scored_entry)
    scored.sort(key=lambda pair: pair[0])
    return [name for _, name in scored]


def _prioritize_item_202_filings(filings: list[FilingMetadata]) -> list[FilingMetadata]:
    item_202 = [filing for filing in filings if "2.02" in filing.items]
    others = [filing for filing in filings if "2.02" not in filing.items]
    return item_202 + others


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

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> SECEdgarIngestor:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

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
            self._extract_group_sections(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
                forms=("10-K", "10-K/A", "20-F", "20-F/A"),
                section_types=(SourceType.filing_business, SourceType.filing_risk, SourceType.filing_mda),
            ),
            self._extract_group_sections(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
                forms=("10-Q", "10-Q/A"),
                section_types=(SourceType.filing_risk, SourceType.filing_mda),
            ),
            self._extract_group_sections(
                ticker=normalized_ticker,
                company_name=company.name,
                cik=company.cik,
                filings=filings,
                forms=("8-K", "8-K/A", "6-K"),
                section_types=(SourceType.earnings_release,),
                prioritize_item_202=True,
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
            headers = getattr(response, "headers", None) or {}
            retry_after = headers.get("Retry-After")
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
            status_code = getattr(response, "status_code", None)
            if status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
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

    def _load_recent_filings(self, cik: int) -> dict[str, Any]:
        response = self._get_with_retry(EDGAR_SUBMISSIONS_URL.format(cik=cik), timeout=10)
        return response.json().get("filings", {}).get("recent", {})

    def _iter_filings(
        self,
        filings: dict[str, Any],
        forms: tuple[str, ...],
        limit: int | None = _MAX_FILINGS_SCAN,
    ) -> list[FilingMetadata]:
        if limit is not None and limit <= 0:
            return []
        all_forms = filings.get("form") or []
        accessions = filings.get("accessionNumber") or []
        documents = filings.get("primaryDocument") or []
        filing_dates = filings.get("filingDate") or []
        report_dates = filings.get("reportDate") or []
        items_column = filings.get("items") or []
        results: list[FilingMetadata] = []
        for idx, (form, accession, document, filing_date) in enumerate(
            zip(all_forms, accessions, documents, filing_dates)
        ):
            if form not in forms or not accession:
                continue
            parsed_filing_date = _parse_filing_datetime(filing_date)
            if parsed_filing_date is None:
                continue
            report_date = report_dates[idx] if idx < len(report_dates) else None
            raw_items = items_column[idx] if idx < len(items_column) else None
            results.append(
                FilingMetadata(
                    form_type=form,
                    accession_number=accession,
                    primary_document=document or "index.htm",
                    filing_date=parsed_filing_date,
                    report_date=_parse_date(report_date),
                    items=_parse_items(raw_items),
                )
            )
            if limit is not None and len(results) >= limit:
                break
        return results

    def _matching_filings(self, filings: dict[str, Any], forms: tuple[str, ...]) -> list[FilingMetadata]:
        return self._iter_filings(filings, forms, limit=None)

    def _latest_filing(self, filings: dict[str, Any], forms: tuple[str, ...]) -> FilingMetadata | None:
        matches = self._iter_filings(filings, forms, limit=1)
        return matches[0] if matches else None

    def _extract_group_sections(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filings: dict[str, Any],
        forms: tuple[str, ...],
        section_types: tuple[SourceType, ...],
        prioritize_item_202: bool = False,
    ) -> list[SectionExtraction]:
        if prioritize_item_202:
            candidates = _prioritize_item_202_filings(
                self._iter_filings(filings, forms, limit=None)
            )[:_MAX_EARNINGS_FILINGS_TO_SCAN]
        else:
            candidates = self._iter_filings(filings, forms, limit=_MAX_FILINGS_SCAN)
        if not candidates:
            return self._missing_sections(section_types)

        remaining = list(section_types)
        resolved: dict[SourceType, SectionExtraction] = {}
        failures: dict[SourceType, list[SectionExtraction]] = {st: [] for st in section_types}
        for filing in candidates:
            if not remaining:
                break
            batch = self._extract_sections_for_filing(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
                section_types=tuple(remaining),
            )
            remaining = self._record_batch_results(batch, remaining, resolved, failures)

        return self._merge_group_results(section_types, resolved, failures)

    def _missing_sections(self, section_types: tuple[SourceType, ...]) -> list[SectionExtraction]:
        return [
            SectionExtraction(
                source_type=source_type,
                documents=[],
                status="missing",
                detail="filing_not_available",
            )
            for source_type in section_types
        ]

    def _record_batch_results(
        self,
        batch: list[SectionExtraction],
        remaining: list[SourceType],
        resolved: dict[SourceType, SectionExtraction],
        failures: dict[SourceType, list[SectionExtraction]],
    ) -> list[SourceType]:
        for extraction in batch:
            if extraction.documents:
                resolved[extraction.source_type] = extraction
            else:
                failures[extraction.source_type].append(extraction)
        return [source_type for source_type in remaining if source_type not in resolved]

    def _merge_group_results(
        self,
        section_types: tuple[SourceType, ...],
        resolved: dict[SourceType, SectionExtraction],
        failures: dict[SourceType, list[SectionExtraction]],
    ) -> list[SectionExtraction]:
        merged: list[SectionExtraction] = []
        for source_type in section_types:
            if source_type in resolved:
                merged.append(resolved[source_type])
            else:
                merged.append(self._combine_failed_extractions(source_type, failures[source_type]))
        return merged

    def _combine_failed_extractions(
        self,
        source_type: SourceType,
        extractions: list[SectionExtraction],
    ) -> SectionExtraction:
        if not extractions:
            return SectionExtraction(
                source_type=source_type,
                documents=[],
                status="missing",
                detail="filing_not_available",
            )
        if len(extractions) == 1:
            return extractions[0]
        return SectionExtraction(
            source_type=source_type,
            documents=[],
            status=self._worst_status(extractions),
            detail=",".join(extraction.detail for extraction in extractions),
        )

    def _extract_sections_for_filing(
        self,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata | None,
        section_types: tuple[SourceType, ...],
    ) -> list[SectionExtraction]:
        if filing is None:
            return self._missing_sections(section_types)

        try:
            filing_html = self._fetch_filing_html(cik, filing)
        except Exception as exc:
            logger.warning("EDGAR filing fetch failed for %s %s: %s", ticker, filing.accession_number, exc)
            return self._provider_error_sections(section_types, str(exc))

        if filing_html is None:
            return self._provider_error_sections(section_types, "unsafe_filing_url")

        normalized_text = _normalize_html(filing_html)
        raw_ext = "txt" if filing.primary_document.lower().endswith(".txt") else "html"
        return [
            self._extract_single_source_type(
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

    def _provider_error_sections(
        self,
        section_types: tuple[SourceType, ...],
        detail: str,
    ) -> list[SectionExtraction]:
        return [
            SectionExtraction(
                source_type=source_type,
                documents=[],
                status="provider_error",
                detail=detail,
            )
            for source_type in section_types
        ]

    def _extract_single_source_type(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata,
        normalized_text: str,
        source_type: SourceType,
        raw_payload: str,
        raw_extension: str,
    ) -> SectionExtraction:
        if source_type == SourceType.earnings_release and _should_try_exhibit_99_1(filing, normalized_text):
            exhibit_extraction = self._extract_exhibit_99_1(
                ticker=ticker,
                company_name=company_name,
                cik=cik,
                filing=filing,
                filing_html=raw_payload,
            )
            if exhibit_extraction is not None:
                return exhibit_extraction

        return self._extract_section(
            ticker=ticker,
            company_name=company_name,
            cik=cik,
            filing=filing,
            normalized_text=normalized_text,
            source_type=source_type,
            raw_payload=raw_payload,
            raw_extension=raw_extension,
        )

    def _extract_exhibit_99_1(
        self,
        *,
        ticker: str,
        company_name: str,
        cik: int,
        filing: FilingMetadata,
        filing_html: str = "",
    ) -> SectionExtraction | None:
        accession = filing.accession_number.replace("-", "")
        index_payload = self._fetch_accession_index(cik, accession)
        if index_payload is None:
            return None
        for exhibit_doc in _select_exhibit_candidates(index_payload, filing.primary_document, filing_html=filing_html):
            exhibit_html = self._fetch_exhibit_html(cik, accession, exhibit_doc)
            if not exhibit_html:
                continue
            body = re.sub(r"\s{2,}", " ", _normalize_html(exhibit_html)).strip()
            if not _is_substantive_section_body(body):
                continue
            document = self._build_raw_document(
                ticker=ticker,
                company_name=company_name,
                source_url=EDGAR_FILING_URL.format(cik=int(cik), accession=accession, document=exhibit_doc),
                filing=filing,
                source_type=SourceType.earnings_release,
                body=body,
                raw_payload=exhibit_html,
                raw_extension="txt" if exhibit_doc.lower().endswith(".txt") else "html",
            )
            return SectionExtraction(
                source_type=SourceType.earnings_release,
                documents=[document],
                status="available",
                detail=f"section_extracted:{filing.form_type}:exhibit_99_1",
            )
        return None

    def _fetch_accession_index(self, cik: int, accession: str) -> dict[str, Any] | None:
        if not _is_safe_accession(accession):
            logger.debug("Refusing unsafe EDGAR accession for index.json: %r", accession)
            return None
        url = EDGAR_INDEX_JSON_URL.format(cik=int(cik), accession=accession)
        try:
            response = self._get_with_retry(url, timeout=15)
            payload = response.json()
        except Exception as exc:
            logger.debug("EDGAR index.json fetch failed for %s: %s", accession, exc)
            return None
        return payload if isinstance(payload, dict) else None

    def _fetch_exhibit_html(self, cik: int, accession: str, document: str) -> str | None:
        if not _is_safe_accession(accession) or not _is_safe_exhibit_filename(document):
            logger.debug("Refusing unsafe EDGAR exhibit URL: %r/%r", accession, document)
            return None
        url = EDGAR_FILING_URL.format(cik=int(cik), accession=accession, document=document)
        try:
            response = self._get_with_retry(url, timeout=30)
            text = response.text
        except Exception as exc:
            logger.debug("EDGAR exhibit fetch failed for %s/%s: %s", accession, document, exc)
            return None
        return text if isinstance(text, str) and text.strip() else None

    def _fetch_filing_html(self, cik: int, filing: FilingMetadata) -> str | None:
        filing_url = self._filing_url(cik, filing)
        if filing_url is None:
            logger.debug("Refusing unsafe EDGAR filing URL: %r/%r", filing.accession_number, filing.primary_document)
            return None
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
        patterns = _patterns_for_section(source_type, filing.canonical_form, normalized_text)
        candidates = _match_section_candidates(
            patterns,
            normalized_text,
            stop_on_first_match=(filing.canonical_form != "20-F"),
        )
        if candidates:
            source_url = self._filing_url(cik, filing) or f"sec:{filing.accession_number}"
            document = self._build_raw_document(
                ticker=ticker,
                company_name=company_name,
                source_url=source_url,
                filing=filing,
                source_type=source_type,
                body=max(candidates, key=len),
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

    def _build_raw_document(
        self,
        *,
        ticker: str,
        company_name: str,
        source_url: str,
        filing: FilingMetadata,
        source_type: SourceType,
        body: str,
        raw_payload: str | None,
        raw_extension: str | None,
    ) -> RawDocument:
        return RawDocument(
            ticker=ticker,
            source_type=source_type,
            document_id=f"sec:{filing.accession_number}",
            source_url=source_url,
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

    def _filing_url(self, cik: int, filing: FilingMetadata) -> str | None:
        accession = filing.accession_number.replace("-", "")
        if not _is_safe_accession(accession) or not _is_safe_document_path(filing.primary_document):
            return None
        return EDGAR_FILING_URL.format(
            cik=int(cik),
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
