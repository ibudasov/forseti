"""Runtime tool-caching and model-output verification guardrails for the conversational agent."""
from __future__ import annotations

import ast
import copy
import json
import logging
import math
import re
import uuid
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from google.adk.models.llm_response import LlmResponse
from google.genai import types

logger = logging.getLogger(__name__)

VALID_DECISIONS: frozenset[str] = frozenset({"trade", "watchlist", "no_trade"})

STATE_ANALYSES_KEY = "forseti:analyses_by_ticker"
STATE_SCREENING_TICKERS_KEY = "forseti:screening_by_ticker"
STATE_RUNS_KEY = "forseti:runs_by_id"
STATE_PROFILES_KEY = "forseti:profiles_by_ticker"
STATE_EVIDENCE_KEY = "forseti:evidence_by_ticker"
STATE_SCREENING_KEY = "forseti:latest_screening"
STATE_UNIVERSE_KEY = "forseti:latest_universe"
STATE_ACTIVE_TICKER_KEY = "forseti:active_ticker"
STATE_ACTIVE_RUN_KEY = "forseti:active_run_id"
STATE_LAST_TOOL_KEY = "forseti:last_tool"
STATE_LAST_ERROR_KEY = "forseti:last_error"
STATE_SEQ_KEY = "forseti:seq"

_EXACT_TOL = 1e-4
_MINOR_DRIFT_TOLERANCES: dict[str, float] = {
    "entry_range": 0.01,
    "stop_loss": 0.01,
    "take_profit": 0.01,
    "risk_reward": 0.05,
    "position_size_eur": 1.0,
    "confidence": 0.02,
}
_CORE_RISK_FIELDS: tuple[str, ...] = (
    "entry_range",
    "stop_loss",
    "take_profit",
    "risk_reward",
    "position_size_eur",
)
_VERIFIED_FIELDS: tuple[str, ...] = (
    "entry_range",
    "stop_loss",
    "take_profit",
    "risk_reward",
    "position_size_eur",
    "confidence",
)

_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_SIGNED_NUM = rf"(?<![A-Za-z])-?{_NUM}"
_CURR_WORD = r"(?:[$€]|eur(?:os?)?|USD)"
_MD_QUOTE = r"[*`_\"']"
_MD_QUOTE_WS = r"[*`_\"' \t]"
_MD_QUOTE_WS_NL = r"[*`_\"' \t\r\n]"
_CURR_PRE = rf"(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?"
_CURR_SUF = rf"(?:[ \t]*{_CURR_WORD})?"
_OPT_MD_PRE = rf"{_MD_QUOTE}*"
_OPT_PRE_CURR_MD = rf"{_MD_QUOTE}*(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?"
_OPT_SUF_MD_CURR = rf"{_MD_QUOTE}*(?:[ \t]*{_CURR_WORD}{_MD_QUOTE}*)?"
_APPROX_WORD = r"(?:~|around|approx(?:\.|imately)?|near|between)"
_DELIM_WORD = r"(?:(?:is|was)(?:[ \t]+(?:set|placed))?(?:[ \t]+(?:at|to))?|(?:set|placed)[ \t]+(?:at|to)|at|of)"
_QUALIFIER_TOKEN = (
    rf"(?:\([^)\n]{{1,20}}\)|targets?|levels?|ratio|prices?|scores?|amounts?|values?|"
    rf"for[ \t]+[A-Za-z][A-Za-z0-9_-]{{0,14}}(?:\.[A-Za-z0-9_-]{{1,6}})?|"
    rf"in[ \t]+{_CURR_WORD})"
)
_OPT_QUALIFIER = rf"(?:[*`_ \t]+{_QUALIFIER_TOKEN}|[*`_]*\([^)\n]{{1,20}}\)){{0,4}}"
_DELIM = (
    rf"{_OPT_QUALIFIER}"
    rf"(?:"
    rf"{_MD_QUOTE_WS}*[:=]{_MD_QUOTE_WS}*(?:\r?\n{_MD_QUOTE_WS}*)?(?:{_APPROX_WORD}{_MD_QUOTE_WS}*)?"
    rf"|{_MD_QUOTE_WS}*\|{_MD_QUOTE_WS}*(?:{_APPROX_WORD}{_MD_QUOTE_WS}*)?"
    rf"|{_MD_QUOTE}*[ \t]+{_DELIM_WORD}(?:[ \t]+{_APPROX_WORD})?{_MD_QUOTE_WS}*"
    rf"|{_MD_QUOTE_WS}*~{_MD_QUOTE_WS}*"
    rf"|{_MD_QUOTE}*[ \t]+{_APPROX_WORD}{_MD_QUOTE_WS}*"
    rf"|{_MD_QUOTE_WS}*"
    rf")"
)
_RANGE_SEP_LEAD = rf"{_MD_QUOTE_WS}*(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?(?:-|–|—|/|\bto\b|\band\b)[ \t]*"
_BRACKET_COMMA_SEP_LEAD = rf"{_MD_QUOTE_WS_NL}*(?:{_CURR_WORD}{_MD_QUOTE_WS_NL}*)?,{_MD_QUOTE_WS_NL}*"


def _range_field_patterns(label_pattern: str) -> tuple[re.Pattern[str], ...]:
    neg1 = rf"(?P<neg1>-(?={_CURR_WORD}))?"
    neg2 = rf"(?P<neg2>-(?={_CURR_WORD}))?"
    return (
        re.compile(
            rf"\b{label_pattern}{_DELIM}"
            rf"(?:[\[(]{_MD_QUOTE_WS_NL}*)?{neg1}{_CURR_PRE}(?P<first>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_RANGE_SEP_LEAD}(?:{_MD_QUOTE}+[ \t]*)?{neg2}{_CURR_PRE}(?P<second>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_MD_QUOTE_WS}*(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?(?:[\r\n]+{_MD_QUOTE_WS}*[\])]|[\])])?",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b{label_pattern}{_DELIM}"
            rf"\[{_MD_QUOTE_WS_NL}*{neg1}{_CURR_PRE}(?P<first>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_BRACKET_COMMA_SEP_LEAD}{neg2}{_CURR_PRE}(?P<second>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_MD_QUOTE_WS_NL}*(?:{_CURR_WORD}{_MD_QUOTE_WS_NL}*)?\]",
            re.IGNORECASE,
        ),
        re.compile(
            rf"\b{label_pattern}{_DELIM}"
            rf"\({_MD_QUOTE_WS_NL}*{neg1}{_CURR_PRE}(?P<first>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_BRACKET_COMMA_SEP_LEAD}{neg2}{_CURR_PRE}(?P<second>{_SIGNED_NUM})(?![ \t]*%)"
            rf"{_MD_QUOTE_WS_NL}*(?:{_CURR_WORD}{_MD_QUOTE_WS_NL}*)?\)",
            re.IGNORECASE,
        ),
    )


_ENTRY_RANGE_PATTERNS = _range_field_patterns(r"entry(?:[\s_-]?range|[\s_-]?zone|[\s_-]?price)?")
_TAKE_PROFIT_PATTERNS = _range_field_patterns(
    r"take[\s_-]?profit(?:[\s_-]?(?:range|zone|targets?|levels?))?"
) + (
    re.compile(
        rf"\btake[\s_-]?profit(?:[\s_-]?(?:range|zone|targets?|levels?))?{_OPT_QUALIFIER}"
        rf"{_MD_QUOTE_WS}*(?:[:=|](?:[ \t]*\r?\n)?{_MD_QUOTE_WS}*|{_DELIM_WORD}{_MD_QUOTE_WS}*)?"
        rf"(?:[\[({{]{_MD_QUOTE_WS_NL}*)?"
        rf"(?:target[ \t_-]*1|t1){_DELIM}(?P<neg1>-(?={_CURR_WORD}))?{_CURR_PRE}(?P<first>{_SIGNED_NUM})"
        rf"(?![ \t]*%){_MD_QUOTE_WS}*(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?"
        rf"(?:[,;|&]{_MD_QUOTE_WS_NL}*(?:\band(?![A-Za-z0-9_]){_MD_QUOTE_WS_NL}+)?|"
        rf"\band(?![A-Za-z0-9_]){_MD_QUOTE_WS_NL}+|(?:[\r\n]+{_MD_QUOTE_WS}*)+)?"
        rf"(?:take[\s_-]?profit[ \t]*)?(?:target[ \t_-]*2|t2){_DELIM}(?P<neg2>-(?={_CURR_WORD}))?{_CURR_PRE}"
        rf"(?P<second>{_SIGNED_NUM})(?![ \t]*%){_MD_QUOTE_WS}*(?:{_CURR_WORD}{_MD_QUOTE_WS}*)?"
        rf"(?:(?:[\r\n]+{_MD_QUOTE_WS}*)?[\])}}])?",
        re.IGNORECASE,
    ),
)
_STOP_LOSS_PATTERNS = (
    re.compile(
        rf"\bstop[\s_-]?loss{_DELIM}(?P<neg>-(?={_CURR_WORD}))?{_CURR_PRE}"
        rf"(?P<value>{_SIGNED_NUM})(?![ \t]*%){_CURR_SUF}",
        re.IGNORECASE,
    ),
)
_RISK_REWARD_PATTERNS = (
    re.compile(
        rf"\b(?:risk(?:[\s/_-]*|[\s-]+to[\s-]+)reward|r/r){_DELIM}"
        rf"(?P<value>{_SIGNED_NUM})(?:[ \t]*(?:x|:1|\bto[ \t]*1\b))?",
        re.IGNORECASE,
    ),
)
_POSITION_SIZE_PATTERNS = (
    re.compile(
        rf"\bposition[\s_-]?size(?:[\s_-]?(?:eur(?:os?)?|usd)|[ \t]+in[ \t]+{_CURR_WORD})?"
        rf"{_DELIM}(?P<neg>-(?={_CURR_WORD}))?{_CURR_PRE}(?P<value>{_SIGNED_NUM})(?![ \t]*%){_CURR_SUF}",
        re.IGNORECASE,
    ),
)
_CONFIDENCE_PATTERNS = (
    re.compile(
        rf"(?<!initial\s)(?<!base\s)(?<!prior\s)(?<!draft\s)(?<!pre-critic\s)"
        rf"\bconfidence(?!\s++(?:delta|adjustment|change|penalty|boost|shift|diff|difference|interval))"
        rf"{_DELIM}(?P<value>{_SIGNED_NUM})(?P<pct>[ \t]*%)?",
        re.IGNORECASE,
    ),
)

_IGNORED_DECISION = "_ignore"
_TABLE_FIELD_HEADER_RE = re.compile(
    r"^(?:(?:the[\s_]+)?decision|"
    r"entry(?:[\s_-]*(?:range|zone|price))?|"
    r"stop[\s_-]*loss|"
    r"take[\s_-]*profit(?:[\s_-]*(?:range|zone|targets?|levels?))?|"
    r"risk(?:[\s/_-]*|[\s-]+to[\s-]+)reward|r/r|"
    r"position[\s_-]*size(?:[\s_-]*(?:eur(?:os?)?|usd|\(eur\)|\(usd\)|in[ \t]+(?:eur(?:os?)?|usd)))?|"
    r"confidence)"
    r"(?:[ \t]*\([^)\n]{1,20}\))?$",
    re.IGNORECASE,
)
_MD_TABLE_SEP_CELL_RE = re.compile(r"^:?-+:?$")
_MD_VALUE_CELL_RE = re.compile(
    r"^(?:trade|watch[\s_-]?list|no[\s_-]?trade|n/?a|null|none|-|\u2014)$",
    re.IGNORECASE,
)
_JSON_OPEN_BRACE_END_RE = re.compile(r":\s*\{[^{}]*$")
_JSON_OPEN_BRACKET_END_RE = re.compile(r":\s*\[[^\[\]]*$")
_JSON_TOKEN_SCAN_RE = re.compile(r'\\.|"|([\[\]{}])')


def _split_md_table_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if "|" not in stripped:
        return None
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells = [cell.strip() for cell in stripped.split("|")]
    return cells if len(cells) >= 2 else None


def _is_md_separator_cells(cells: list[str]) -> bool:
    return len(cells) >= 2 and all(_MD_TABLE_SEP_CELL_RE.match(cell) is not None for cell in cells)


def _clean_md_header_cell(cell: str) -> str:
    return cell.replace("*", "").replace("`", "").strip(" \t_")


def _has_table_pipe_dash(header_line: str, sep_line: str) -> bool:
    return "|" in header_line and "|" in sep_line and "-" in sep_line


def _is_valid_md_table_pair(headers: list[str] | None, sep_cells: list[str] | None) -> bool:
    return (
        headers is not None
        and sep_cells is not None
        and len(headers) == len(sep_cells)
        and _is_md_separator_cells(sep_cells)
    )


def _is_recognized_table_header(cell: str) -> bool:
    return bool(cell) and _TABLE_FIELD_HEADER_RE.match(cell) is not None


def _looks_like_md_value(cell: str) -> bool:
    stripped = cell.strip(" \t\"'")
    if not stripped:
        return False
    return any(ch.isdigit() for ch in stripped) or _MD_VALUE_CELL_RE.match(stripped) is not None


def _is_vertical_two_col_table(cleaned: list[str], next_row_line: str | None) -> bool:
    if len(cleaned) != 2:
        return False
    if not _is_recognized_table_header(cleaned[0]) or _is_recognized_table_header(cleaned[1]):
        return False
    if _looks_like_md_value(cleaned[1]):
        return True
    if next_row_line is None:
        return False
    next_cells = _split_md_table_row(next_row_line)
    if not next_cells:
        return False
    return _is_recognized_table_header(_clean_md_header_cell(next_cells[0]))


def _parse_md_table_header(
    header_line: str,
    sep_line: str,
    next_row_line: str | None = None,
) -> list[str] | None:
    if not _has_table_pipe_dash(header_line, sep_line):
        return None
    headers = _split_md_table_row(header_line)
    sep_cells = _split_md_table_row(sep_line)
    if not _is_valid_md_table_pair(headers, sep_cells) or headers is None:
        return None
    cleaned = [_clean_md_header_cell(cell) for cell in headers]
    if not any(_is_recognized_table_header(cell) for cell in cleaned):
        return None
    if _is_vertical_two_col_table(cleaned, next_row_line):
        return None
    return cleaned


def _project_md_table_row(headers: list[str], cells: list[str]) -> str:
    parts = [f"{hdr}: {cell}" if hdr else cell for hdr, cell in zip(headers, cells) if cell]
    return " | ".join(parts)


def _starts_md_table_at(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    if not _has_table_pipe_dash(lines[idx], lines[idx + 1]):
        return False
    return _is_valid_md_table_pair(
        _split_md_table_row(lines[idx]),
        _split_md_table_row(lines[idx + 1]),
    )


def _consume_md_table_rows(
    lines: list[str],
    start_idx: int,
    headers: list[str],
    out: list[str],
) -> int:
    idx = start_idx
    while idx < len(lines):
        if _starts_md_table_at(lines, idx):
            break
        cells = _split_md_table_row(lines[idx])
        if cells is None:
            break
        projected = _project_md_table_row(headers, cells)
        if projected:
            out.append(projected)
        idx += 1
    return idx


def _has_potential_md_table(text: str) -> bool:
    return "\n" in text and "|" in text and "-" in text


def _normalize_horizontal_markdown_tables(text: str) -> str:
    if not _has_potential_md_table(text):
        return text
    lines = text.splitlines()
    out: list[str] = []
    changed = False
    idx = 0
    while idx < len(lines):
        next_row_line = lines[idx + 2] if idx + 2 < len(lines) else None
        headers = _parse_md_table_header(lines[idx], lines[idx + 1], next_row_line) if idx + 1 < len(lines) else None
        if headers is None:
            out.append(lines[idx])
            idx += 1
            continue
        changed = True
        idx = _consume_md_table_rows(lines, idx + 2, headers, out)
    return "\n".join(out) if changed else text


_EXPLICIT_DECISION_PATTERN = re.compile(
    rf"\b(?:the\s+)?decision{_MD_QUOTE_WS}*(?:[:=|](?:[ \t]*\n)?{_MD_QUOTE_WS}*|\b(?:is|was)\b{_MD_QUOTE_WS}*)"
    r"(?:trade|watchlist|watch[\s_-]?list|no[\s_-]?trade)\b",
    re.IGNORECASE,
)
_COMMERCE_TRADE_NOUNS = (
    r"risk|risks|restriction|restrictions|control|controls|policy|policies|"
    r"war|wars|tension|tensions|tariff|tariffs|barrier|barriers|sanction|sanctions|"
    r"embargo|embargoes|dispute|disputes|conflict|conflicts|friction|frictions|"
    r"agreement|agreements|pact|pacts|treaty|treaties|negotiation|negotiations|"
    r"talk|talks|relation|relations|regulation|regulations|law|laws|compliance|"
    r"enforcement|measure|measures|curb|curbs|ban|bans|headwind|headwinds|"
    r"uncertainty|uncertainties|exposure|disruption|disruptions|environment|dynamics|"
    r"secret|secrets|mark|marks|name|names|dress|credit|payable|payables|"
    r"receivable|receivables|account|accounts|discount|discounts|deficit|deficits|"
    r"surplus|surpluses|balance|flow|flows|route|routes|corridor|corridors|"
    r"partner|partners|bloc|blocs|commission|organization|representative|"
    r"ministry|department|association|associations|union|unions|body|bodies|"
    r"show|shows|off|offs"
)
_DECISION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(rf"\bno\s++trade\s++(?:{_COMMERCE_TRADE_NOUNS})\b", re.IGNORECASE),
        _IGNORED_DECISION,
    ),
    (re.compile(r"\bno[\s_-]?trade\b|\bnot\s++(?:a\s++)?trade\b|\bdo\s++not\s++trade\b", re.IGNORECASE), "no_trade"),
    (
        re.compile(
            r"\b(?:"
            r"(?:score[\s_-]++)?below\s++(?:the\s++|minimum\s++)?(?:watch[\s_-]?list|trade)"
            r"(?:\s++(?:threshold|thresholds|cutoff|cutoffs|score|scores|minimum|"
            r"bar|level|levels|gate|gates|requirement|requirements|criteria|criterion))?|"
            r"(?:sanction|sanctions|export|regulatory|government|federal|compliance|security|entity)"
            r"\s++watch[\s_-]?lists?"
            r")\b",
            re.IGNORECASE,
        ),
        _IGNORED_DECISION,
    ),
    (
        re.compile(
            r"\bwatch[\s_-]?list\b"
            r"(?!\s++(?:threshold|thresholds|cutoff|cutoffs|criteria|criterion|"
            r"requirement|requirements|gate|gates|minimum))\b",
            re.IGNORECASE,
        ),
        "watchlist",
    ),
    (
        re.compile(
            r"\b(?:"
            r"avoid(?:ing)?\s++(?:entering\s++)?(?:a\s++|any\s++|this\s++)?trade|"
            r"(?:not|never)\s++(?:recommended|advised|advisable|wise|safe|ready|ideal)\s++to\s++trade|"
            r"(?:not|never)\s++(?:a\s++)?(?:valid|good|clear|viable|actionable)\s++trade|"
            r"(?:do\s++not|don't|dont|should\s++not|shouldn't|must\s++not|cannot|can't|won't|would\s++not|not)\s++"
            r"(?:enter|open|take|make|place|initiate|execute|recommend)\s++(?:a\s++|any\s++|this\s++)?trade|"
            r"(?:should\s++not|shouldn't|must\s++not|cannot|can't|don't|dont|not\s++to)\s++trade|"
            r"(?:not\s++yet|no\s++reason\s++to|wait\s++to|hold\s++off\s++on|refrain\s++from|skip|pass\s++on)\s++"
            r"(?:a\s++|this\s++)?trade|"
            r"(?:available|eligible|open|able|allowed|permitted|listed)\s++to\s++trade|"
            r"(?:shares|stocks|equities|securities)\s++(?:that\s++)?trade|"
            r"trade\s++on\s++(?:NASDAQ|NYSE|XETRA|LSE|EURONEXT|AMEX|TSX|the\s++(?:exchange|market))|"
            r"(?:international|global|foreign|world|bilateral|multilateral|free|fair|"
            r"cross[\s_-]?border|export|import|geopolitical|intercompany|federal|"
            r"illicit|maritime|transatlantic|transpacific)\s++trade|"
            r"(?:geopolitical|export|import|regulatory|customs|diplomatic|macroeconomic|"
            r"tariff|tariffs|sanction|sanctions)\s++(?:and|or|&)\s++trade|"
            r"trade-(?:off|offs|in|ins|mark|marks|wind|winds)|"
            r"(?:risk\s++per|per)\s++trade"
            r")\b",
            re.IGNORECASE,
        ),
        _IGNORED_DECISION,
    ),
    (
        re.compile(
            r"(?<!per\s)(?<!no\s)(?<!no_)(?<!no-)\btrade\b"
            r"(?!\s++(?:level|levels|setup|setups|plan|plans|size|sizing|"
            r"param|params|parameter|parameters|rule|rules|history|volume|"
            r"date|window|horizon|idea|ideas|summary|details|candidate|candidates|"
            r"status|signal|signals|action|actions|"
            r"threshold|thresholds|cutoff|cutoffs|criteria|criterion|"
            r"requirement|requirements|gate|gates|score|scores|minimum|"
            r"filter|filters|checklist|eligibility|qualification|"
            rf"{_COMMERCE_TRADE_NOUNS}))\b",
            re.IGNORECASE,
        ),
        "trade",
    ),
)

_SENTENCE_SPLIT_RE = re.compile(
    r"\n+|;\s*|(?<!\bapprox\.)(?<!\bvs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+",
    re.IGNORECASE,
)
_COORDINATOR_SPLIT_RE = re.compile(
    r"(?:,\s+|(?<![,\s])\s+)\b(?:while|whereas|but|and)\b\s+",
    re.IGNORECASE,
)
_CONTRAST_COORD_RE = re.compile(r"\b(?:while|whereas|but)\b", re.IGNORECASE)
_COMMA_INTRO_RE = re.compile(
    r"^(?:"
    r"based\s+on|per|according\s+to|following|after|from|using|given|"
    r"comparing|between|among|across|for|regarding|concerning|as\s+for|"
    r"in|on|with|considering|evaluating|reviewing|looking\s+at"
    r")\b",
    re.IGNORECASE,
)
_VS_IN_PREFIX_RE = re.compile(r"\b(?:vs\.?|versus)\b", re.IGNORECASE)
_LIST_COORD_PREFIX_RE = re.compile(
    r"^(?:(?:and|or|nor|plus|as\s+well\s+as|along\s+with|together\s+with|and/or)\b|&)",
    re.IGNORECASE,
)
_METRIC_FIELD_START_RE = re.compile(
    r"^(?:entry(?:[\s_-]?range|[\s_-]?zone|[\s_-]?price)?|"
    r"stop[\s_-]?loss|"
    r"take[\s_-]?profit|"
    r"risk(?:[\s/_-]*|[\s-]+to[\s-]+)reward|r/r|"
    r"position[\s_-]?size|"
    r"confidence)\b",
    re.IGNORECASE,
)
_DECISION_FIELD_START_RE = re.compile(r"^(?:the\s+)?decision\b", re.IGNORECASE)
_DECISION_LEAD_RE = re.compile(
    r"^(?:the\s+)?decision(?:\s*(?:[:=]|is|was|remains?|remained))?$",
    re.IGNORECASE,
)
_FOR_TICKER_CLAUSE_RE = re.compile(
    r"^(?:for|on|regarding|concerning|covering|targeting)\s+"
    r"[A-Za-z][A-Za-z0-9_-]{0,14}(?:\.[A-Za-z0-9_-]{1,6})?$",
    re.IGNORECASE,
)
_TARGET_PREP_LEAD_RE = re.compile(r"^(?:for|on|regarding|concerning|covering|targeting)[ \t]+$", re.IGNORECASE)
_FOR_ATTR_RE = re.compile(r"\bfor[ \t]+$", re.IGNORECASE)
_FOR_NON_ATTR_RE = re.compile(
    r"\b(?:as|same[ \t]+as|except|other[ \t]+than|such[ \t]+as|than)[ \t]+for[ \t]+$",
    re.IGNORECASE,
)
_DIRECT_FOR_GAP_RE = re.compile(r"^[\s)\]*`_]*(?:(?:setup|call)[\s)\]*`_]*)?$", re.IGNORECASE)
_LEAD_PUNCT_CHARS = " \t\r\n-*`_•([\""
_UNCOMMA_HYPHEN_RE = re.compile(r"^-(?:style|like|based|related|type|oriented)\b", re.IGNORECASE)
_COLL_NOUN_HEAD = (
    r"(?:sector|space|cohort|market|board|industry|basket|universe|field|list|"
    r"segment|ecosystem|subsector|theme|complex|landscape|vertical)"
)
_COLL_GROUP_HEAD = r"(?:group|rest|others|duo|pair|two|three|cohort|stocks|tickers|names)"
_COLL_PLURAL_ITEMS = (
    r"(?:names|tickers|stocks|picks|candidates|peers|others|companies|assets|"
    r"equities|setups|plays|chipmakers|semiconductors|makers|suppliers|vendors|"
    r"players|producers|firms|leaders|giants)"
)
_COLL_EXT_VERB = (
    r"(?:applies|apply|holds?|extends?|spreads?|carries[ \t]+over|"
    r"generalizes?|maps?|pertains?|relates?)"
)
_COLL_FINITE_VERB = (
    r"(?:covers?|represents?|spans?|reflects?|mirrors?|impacts?|affects?|influences?|drives?|"
    r"leads?|dominates?|anchors?)"
)
_COLL_LEAD_VERB_RE = re.compile(r"^(?:leads?|dominates?|anchors?)\b", re.IGNORECASE)
_COLL_MOD_WORDS = r"(?:[A-Za-z][A-Za-z0-9_-]*[ \t]+){0,4}"
_COLL_TARGET = (
    rf"(?:both|all|each|them|everyone|everybody|others|all[ \t]+others|all[ \t]+{_COLL_PLURAL_ITEMS}|"
    rf"(?:other|remaining|fellow)[ \t]+{_COLL_MOD_WORDS}{_COLL_PLURAL_ITEMS}|"
    rf"the[ \t]+{_COLL_MOD_WORDS}(?:{_COLL_GROUP_HEAD}|{_COLL_NOUN_HEAD})|"
    rf"(?:the[ \t]+)?(?:entire|whole|broader)[ \t]+{_COLL_MOD_WORDS}(?:group|{_COLL_NOUN_HEAD})|"
    rf"every[ \t]+\w+)"
)
_IMPERSONAL_SUBJECT_RE = re.compile(
    rf"\b(?:both|all|each|neither|either|none|they|them|their|these|those|"
    rf"it|its|this|that|everything|everyone|everybody|universally|cohort|others|"
    rf"every[ \t]+\w+|"
    rf"all[ \t]+{_COLL_PLURAL_ITEMS}|"
    rf"(?:the[ \t]+)?(?:entire|whole|broader)[ \t]+group|"
    rf"(?:(?:the|this|that|these|those)[ \t]+(?:(?:entire|whole|broader)[ \t]+)?|(?:entire|whole|broader)[ \t]+)"
    rf"{_COLL_MOD_WORDS}(?:{_COLL_NOUN_HEAD}|{_COLL_GROUP_HEAD}|{_COLL_PLURAL_ITEMS})"
    rf"(?=[ \t]+(?:is|are|was|were|remains?|remained|looks?|looked|seems?|seemed|appears?|appeared|"
    rf"has|have|had|shows?|showed|carries?|carried|warrants?|offers?|presents?|receives?|gets?|earns?|holds?|"
    rf"sees?|posts?|finds?|delivers?|faces?|draws?|attracts?|deserves?|merits?|enjoys?|"
    rf"decision|trade|watchlist|no[\s_-]?trade)\b|[ \t]*[:=])|"
    rf"the[ \t]+{_COLL_GROUP_HEAD}|"
    rf"peers?|rivals?|counterparts?|competitors?|competition|"
    rf"setups|stocks|tickers|names|picks|candidates|"
    rf"recommendation|signal|status|verdict|outcome)\b",
    re.IGNORECASE,
)
_COLLECTIVE_ANAPHORA_RE = re.compile(
    rf"\b(?:"
    rf"{_COLL_EXT_VERB}[ \t]+(?:(?:equally|alike|universally|broadly|generally)[ \t]+)?"
    rf"(?:to|across|for|among|over)[ \t]+{_COLL_TARGET}|"
    rf"{_COLL_EXT_VERB}[ \t]+(?:equally|alike|universally|broadly|across[ \t]+the[ \t]+board)|"
    rf"{_COLL_FINITE_VERB}[ \t]+(?:{_COLL_TARGET}|peers?|rivals?|competitors?)|"
    rf"(?:for|to|by|across|among|covering|representing|spanning|including)[ \t]+{_COLL_TARGET}|"
    rf"(?:covering|representing|spanning|including)[ \t]+(?:peers?|rivals?|competitors?)|"
    rf"both|each|neither|everyone|everybody|universally|cohort|across[ \t]+the[ \t]+board|others|"
    rf"every[ \t]+\w+|"
    rf"(?:entire|whole|broader)[ \t]+{_COLL_MOD_WORDS}(?:group|{_COLL_NOUN_HEAD})|"
    rf"all[ \t]+of[ \t]+(?:them|these|those)|"
    rf"all[ \t]+{_COLL_PLURAL_ITEMS}|"
    rf"(?:other|remaining|fellow)[ \t]+{_COLL_MOD_WORDS}{_COLL_PLURAL_ITEMS}|"
    rf"(?<!\bof )(?:the|these|those)[ \t]+{_COLL_MOD_WORDS}{_COLL_GROUP_HEAD}|"
    rf"the[ \t]+other|"
    rf"peers?|rivals?|counterparts?|competitors?|competition"
    rf")\b",
    re.IGNORECASE,
)
_TARGET_PREP_TAIL_RE = re.compile(
    r"\b(?:for|on|regarding|to|with|of|between|across|among|covering|concerning|targeting)\b",
    re.IGNORECASE,
)
_TARGET_PAIRED_DASH_RE = re.compile(
    r"\u2014[^\u2014\n]+\u2014|(?:(?<=\s)|^)--(?:[^-\n]|-(?!-))+--(?=\s|$)",
)
_TARGET_MOD_DASH_RE = re.compile(r"(?:\u2014\s*|--\s+).*$", re.DOTALL)
_CONJ_WORD_RE = re.compile(r"^(?:and|or|nor|plus)$", re.IGNORECASE)
_BRACKET_PAIRS: dict[str, str] = {"(": ")", "[": "]"}
_SUBORD_CONJ_WORDS = (
    r"since|because|as(?![ \t]+(?:of|to)\b)|although|though|even[ \t]+though|given|"
    r"if|unless|when|whenever|wherever|while|whereas|after|before|until"
)
_RELATIVIZER_WORDS = r"which|who|whom|whose|that|where"
_TARGET_MOD_CLAUSE_START_RE = re.compile(
    rf"^(?:{_RELATIVIZER_WORDS}|{_SUBORD_CONJ_WORDS})\b",
    re.IGNORECASE,
)
_BARE_CLAUSE_OPENER_RE = re.compile(
    rf"^(?:{_RELATIVIZER_WORDS}|{_SUBORD_CONJ_WORDS})$",
    re.IGNORECASE,
)
_PRE_TARGET_LEAD_WORD = (
    r"(?:also|both|each|all|for|on|regarding|concerning|covering|targeting|"
    r"to|with|of|between|across|among)"
)
_PRE_TARGET_LEAD_RE = re.compile(
    rf"^(?:{_PRE_TARGET_LEAD_WORD}(?:[ \t]+{_PRE_TARGET_LEAD_WORD}){{0,2}})?$",
    re.IGNORECASE,
)
_TRAILING_TARGET_ADVERB_RE = re.compile(
    r"^(?:too|either|neither|respectively|alike|equally|together|both|also)$",
    re.IGNORECASE,
)
_COLLECTIVE_SUBJECT_START_RE = re.compile(
    r"^(?:both|all|each|neither|they|these|those)\b",
    re.IGNORECASE,
)
_TRAILING_PREP_START_RE = re.compile(
    r"^(?:in|on|at|of|with|without|from|by|for|to|per|via|under|over|near|"
    r"around|within|into|onto|upon|between|among|across|like|unlike|"
    r"despite|amid(?:st)?|beyond|toward(?:s)?|pending|besides|"
    r"including|excluding|during|after|before|through(?:out)?|"
    r"below|above|against|following|alongside|vs\.?|versus|"
    r"regarding|concerning|considering|notwithstanding|vis-[aà]-vis|"
    r"outside|inside|behind|beneath|beside|off|past|minus|plus|post|"
    r"absent|except|barring|underneath|atop|along|"
    r"(?:prior|due|subject|contrary|owing|thanks|close|relative|according|pursuant|pertaining|up|next|as)[ \t]+to|"
    r"(?:ahead|regardless|instead|because|out|as|irrespective|independent|exclusive|inclusive|short)[ \t]+of|"
    r"(?:apart|aside|away)[ \t]+from|"
    r"(?:consistent|together|along)[ \t]+with)\b",
    re.IGNORECASE,
)
_FINITE_AUX_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|do|does|did|has|have|had|"
    r"can|could|will|would|shall|should|may|might|must)\b",
    re.IGNORECASE,
)
_PREP_WORD_SET: frozenset[str] = frozenset({
    "in", "on", "at", "of", "with", "without", "from", "by", "for", "to", "per", "via",
    "under", "over", "near", "around", "within", "into", "onto", "upon", "between",
    "among", "across", "like", "unlike", "despite", "amid", "amidst", "beyond",
    "toward", "towards", "pending", "besides", "including", "excluding", "during",
    "after", "before", "through", "throughout", "below", "above", "against",
    "following", "alongside", "vs", "versus", "regarding", "concerning", "considering",
    "notwithstanding", "vis-a-vis", "vis-à-vis",
    "outside", "inside", "behind", "beneath", "beside", "off", "past", "minus", "plus", "post",
    "absent", "except", "barring", "underneath", "atop", "along",
})
_MULTIWORD_PREPS: frozenset[tuple[str, str]] = frozenset({
    ("prior", "to"),
    ("due", "to"),
    ("subject", "to"),
    ("ahead", "of"),
    ("contrary", "to"),
    ("regardless", "of"),
    ("instead", "of"),
    ("apart", "from"),
    ("aside", "from"),
    ("because", "of"),
    ("out", "of"),
    ("as", "of"),
    ("owing", "to"),
    ("thanks", "to"),
    ("close", "to"),
    ("relative", "to"),
    ("according", "to"),
    ("pursuant", "to"),
    ("irrespective", "of"),
    ("pertaining", "to"),
    ("together", "with"),
    ("up", "to"),
    ("along", "with"),
    ("next", "to"),
    ("away", "from"),
    ("as", "to"),
    ("except", "for"),
    ("outside", "of"),
    ("inside", "of"),
})
_TEMPORAL_MW_PREPS: frozenset[tuple[str, str]] = frozenset({
    ("as", "of"),
})
_SPATIAL_MW_PREPS: frozenset[tuple[str, str]] = frozenset({
    ("out", "of"),
    ("outside", "of"),
    ("inside", "of"),
})
_SPATIAL_TEMPORAL_MW_PREPS: frozenset[tuple[str, str]] = _TEMPORAL_MW_PREPS | _SPATIAL_MW_PREPS
_ING_PREP_WORDS: frozenset[str] = frozenset({
    "during", "pending", "following", "including", "excluding",
    "regarding", "concerning", "considering", "barring",
})
_DET_WORD_SET: frozenset[str] = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "my", "our", "their", "its",
    "your", "every", "each", "all", "both", "some", "no", "any", "such", "many",
    "several", "few", "more", "most", "less", "fewer", "other", "another", "own",
})
_ISH_MOD_ADJS: frozenset[str] = frozenset({
    "bullish", "bearish", "hawkish", "dovish", "sluggish",
    "feverish", "foolish", "selfish", "childish", "stylish", "lavish", "amateurish",
})
_PP_MOD_WORD_SET: frozenset[str] = frozenset({
    "high", "low", "higher", "lower", "highest", "lowest", "strong", "stronger",
    "strongest", "weak", "weaker", "weakest", "major", "minor", "current", "recent",
    "new", "newer", "newest", "old", "older", "large", "larger", "largest", "small",
    "smaller", "smallest", "big", "good", "better", "best", "bad", "worse", "worst",
    "poor", "rich", "deep", "wide", "narrow", "tight", "loose", "broad", "long",
    "short", "near", "far", "full", "half", "real", "net", "gross", "raw", "flat",
    "mixed", "key", "top", "main", "core", "soft", "hard", "hot", "cold", "warm",
    "cool", "fast", "slow", "steep", "sharp", "mild", "slight", "modest", "heavy",
    "light", "solid", "clear", "clean", "pure", "true", "fair", "macro", "micro",
    "global", "local", "financial", "economic", "geopolitical", "regulatory",
    "monetary", "fiscal", "commercial", "industrial", "technical", "structural",
    "seasonal", "cyclical", "secular", "very", "quite", "too", "so", "much", "even",
    "still", "already", "well",
    "severe", "unclear", "uncertain", "certain", "sure", "cheap", "safe", "stable",
    "unstable", "fragile", "volatile", "robust", "healthy", "unhealthy", "ready",
    "liable", "prone", "aware", "unaware", "bleak", "grim", "dim", "stale", "fresh",
    "keen", "bold", "calm", "dense", "sparse", "crisp", "swift", "lean", "bare",
    "dire", "fine", "firm", "huge", "vast", "loud", "plain", "quick", "quiet",
    "rough", "slim", "smart", "smooth", "stiff", "strict", "thick", "thin", "tiny",
    "tough", "vague", "busy", "easy", "complex", "simple", "secure", "insecure",
    "mature", "immature", "immune", "opaque", "unique", "distinct", "exact",
    "compact", "adequate", "inadequate", "accurate", "inaccurate", "moderate",
    "appropriate", "inappropriate", "viable", "civic", "toxic", "basic", "wary",
    "dull", "tense", "rash", "tepid", "dismal", "hasty", "gloomy", "stormy",
    "gradual", "casual", "harsh", "stark", "brisk", "terse",
}) | _ISH_MOD_ADJS
_HYPHEN_MOD_SUFFIXES: frozenset[str] = frozenset({
    "cap", "term", "like", "style", "type", "rate", "grade", "driven",
    "known", "grown", "shown", "drawn", "made", "built",
})
_LY_NOUN_EXCEPTIONS: frozenset[str] = frozenset({
    "supply", "rally", "reply", "family", "july", "italy", "ally", "belly", "folly",
    "gully", "holly", "jelly", "lily", "monopoly", "anomaly", "assembly",
    "homily", "panoply",
})
_ADJ_SUFFIX_RE = re.compile(r"^(?:.*(?:ous|ful|less))$", re.IGNORECASE)
_NOUN_ONLY_S_SUFFIX_RE = re.compile(
    r"^(?:.*(?:tions|sions|ments|ities|nesses|ances|ences|ics|isms|ships|hoods|ables|ibles|ators|itors|utors))$",
    re.IGNORECASE,
)
_SHORT_ING_VERBS: frozenset[str] = frozenset({
    "brings", "sings", "rings", "springs", "strings", "swings", "stings", "clings", "flings", "slings", "wrings",
})
_APPOSITIVE_DET_START: frozenset[str] = frozenset({
    "a", "an", "the", "another", "one", "this", "that", "our", "their",
})
_MOD_PREP_SET: frozenset[str] = frozenset({
    "with", "without", "despite", "amid", "amidst", "given", "for", "of",
})
_ATES_NOUN_HOMOGRAPHS: frozenset[str] = frozenset({
    "estimates", "updates", "debates", "mandates", "candidates", "certificates",
    "templates", "aggregates", "duplicates", "delegates", "advocates", "associates",
    "graduates", "syndicates", "conglomerates", "substrates", "climates", "rebates",
    "senates", "magnates", "pirates", "nitrates", "sulfates", "carbonates",
    "phosphates", "silicates", "estates", "dictates", "coordinates", "intermediates",
    "directorates", "electorates", "surrogates", "consulates", "emirates",
    "affiliates", "subordinates", "automates",
})
_IZES_NOUN_HOMOGRAPHS: frozenset[str] = frozenset({
    "prizes", "sizes", "premises", "promises", "enterprises", "franchises",
    "compromises", "exercises", "surprises", "treatises", "guises", "cruises",
    "bruises", "disguises", "demises", "praises",
})
_ENS_NOUN_HOMOGRAPHS: frozenset[str] = frozenset({
    "tokens", "citizens", "burdens", "gardens", "kitchens", "chickens", "dozens",
    "screens", "greens", "queens", "teens", "havens", "ovens", "ravens",
    "heavens", "sevens", "elevens", "womens", "kittens", "mittens", "sirens",
    "aliens", "hyphens", "specimens", "regimens", "abdomens", "pollens", "linens",
})
_MORPH_3SG_NOUN_EXCEPTIONS: frozenset[str] = (
    _ATES_NOUN_HOMOGRAPHS | _IZES_NOUN_HOMOGRAPHS | _ENS_NOUN_HOMOGRAPHS
)
_MORPH_3SG_VERB_RE = re.compile(
    r"^(?:[a-z]{2,}ifies|[a-z]{3,}(?:iz|is)es|[a-z]{3,}ates|[a-z]{3,}ens)$"
)
_UNAMBIGUOUS_3SG_VERBS: frozenset[str] = frozenset({
    "delivers", "exceeds", "avoids", "improves", "expands", "reduces", "produces",
    "retains", "maintains", "achieves", "secures", "attracts", "surpasses", "protects",
    "reflects", "enjoys", "earns", "warns", "lowers", "keeps", "brings", "sends",
    "prefers", "expects", "outpaces", "proves", "recovers",
    "cites", "bolsters", "fosters", "awaits", "undergoes", "withstands",
})
_PRE_PREP_DET_BLOCK: frozenset[str] = frozenset({
    "a", "an", "the", "this", "that", "these", "those",
    "its", "their", "our", "his", "her", "my", "your",
    "one", "no", "any", "every", "each", "some", "both",
})
_PARTICIPLE_PREP_WORDS: frozenset[str] = frozenset({"pending", "following", "past"})
_TEMPORAL_NOUN_OBJECT_PREPS: frozenset[str] = _PARTICIPLE_PREP_WORDS | frozenset({"prior"})
_THE_UPPER_REGIONS: frozenset[str] = frozenset({"us", "usa", "uk", "eu", "uae"})
_UPPER_REGIONS: frozenset[str] = _THE_UPPER_REGIONS | frozenset({
    "emea", "apac", "latam", "dach", "mena",
})
_PP_PARTICIPLE_COMPOUND_OBJ_VERBS: frozenset[str] = frozenset({
    "trades", "reports", "posts", "targets", "builds",
    "drops", "falls", "declines", "gains", "slips", "cuts", "rises",
    "breaks", "misses", "contracts", "crashes", "slumps", "plunges",
    "runs", "tumbles", "sinks",
})
_PARTICIPLE_COMPOUND_MASS_OBJS: frozenset[str] = frozenset({
    "guidance", "consensus", "demand", "supply", "growth", "inflation",
})
_PARTICIPLE_STANDALONE_MASS_OBJS: frozenset[str] = _PARTICIPLE_COMPOUND_MASS_OBJS | frozenset({
    "approval", "clearance", "legislation", "litigation", "arbitration",
    "restructuring", "settlement", "news", "data",
    "competition", "consolidation", "regulation", "recession",
    "uncertainty", "volatility", "ruling",
})
_VERB_OBJECT_DET_SET: frozenset[str] = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "its", "their", "our",
    "his", "her", "my", "your", "no", "any", "some", "every", "each", "another",
})
_PRE_ADJ_ADVS: frozenset[str] = frozenset({
    "still", "already", "currently", "yet", "now", "even", "very", "quite",
    "too", "so", "rather", "pretty", "fairly", "relatively", "mostly", "largely",
    "broadly", "nearly", "almost", "well",
})
_DEGREE_FOCUS_PRE_ADJ_MODS: frozenset[str] = frozenset({
    "somewhat", "way", "most", "only", "just", "not",
})
_EQUATIVE_NEG_ADVS: frozenset[str] = frozenset({
    "never", "hardly", "barely", "scarcely",
})
_PRE_ADJ_CHAIN_MODS: frozenset[str] = (
    _PRE_ADJ_ADVS | _DEGREE_FOCUS_PRE_ADJ_MODS | _EQUATIVE_NEG_ADVS | frozenset({"much", "far", "more", "less"})
)
_EQUATIVE_PRE_MODS: frozenset[str] = frozenset({"twice", "half"})
_COPULAR_3SG_VERBS: frozenset[str] = frozenset({
    "holds", "stays", "turns", "proves", "remains", "seems", "appears", "looks",
})
_UNAMBIGUOUS_COPULAR_VERBS: frozenset[str] = frozenset({
    "remains", "proves", "seems", "appears",
})
_STANCE_COPULAR_VERBS: frozenset[str] = frozenset({
    "stays", "turns", "looks",
})
_HOLD_COPULAR_COMPLEMENTS: frozenset[str] = frozenset({
    "steady", "firm", "flat", "unchanged",
})
_NON_COPULAR_DEPICTIVE_ADJS: frozenset[str] = frozenset({
    "intact", "pending", "underway", "ahead", "behind",
})
_PREDICATIVE_ING_ADJS: frozenset[str] = frozenset({
    "ongoing", "promising", "encouraging", "discouraging", "concerning",
    "disappointing", "damaging", "alarming", "rewarding", "challenging",
    "compelling", "troubling", "conflicting", "reassuring", "surprising",
    "striking", "convincing", "misleading", "demanding", "appealing",
    "overwhelming", "underwhelming", "lasting", "binding", "growing",
    "rising", "falling", "slowing", "accelerating", "improving",
    "deteriorating", "stabilizing", "strengthening", "weakening",
})
_PURE_PREDICATIVE_LY_ADJS: frozenset[str] = frozenset({
    "likely", "unlikely", "timely", "untimely", "costly",
    "orderly", "disorderly", "friendly", "unfriendly",
})
_FREQ_LY_WORDS: frozenset[str] = frozenset({
    "daily", "weekly", "monthly", "quarterly", "yearly",
})
_PREDICATIVE_LY_ADJS: frozenset[str] = _PURE_PREDICATIVE_LY_ADJS | _FREQ_LY_WORDS
_UNAMBIGUOUS_COPULAR_ED_VERBS: frozenset[str] = frozenset({
    "remained", "seemed", "appeared", "looked",
})
_REGION_PP_WORDS: frozenset[str] = frozenset({
    "europe", "eurozone", "asia", "africa", "china", "taiwan", "japan", "korea", "america", "americas",
    "india", "germany", "france", "britain", "england", "canada", "australia",
    "brazil", "mexico", "italy", "spain", "netherlands", "switzerland", "sweden",
    "ireland", "vietnam", "indonesia", "malaysia", "thailand", "philippines", "israel",
    "poland", "norway", "denmark", "finland", "belgium", "austria", "portugal",
    "greece", "turkey", "egypt", "nigeria", "chile", "colombia", "peru", "argentina",
    "scotland", "wales", "hungary", "czechia", "romania", "ukraine", "russia",
    "california", "texas", "florida", "massachusetts", "virginia", "carolina", "dakota",
    "georgia", "ohio", "michigan", "illinois", "arizona", "nevada", "colorado",
    "washington", "oregon", "utah", "pennsylvania",
    "london", "tokyo", "seoul", "shanghai", "beijing", "frankfurt", "paris",
    "munich", "zurich", "singapore", "seattle", "austin", "boston", "chicago",
    "miami", "dallas", "houston", "atlanta", "denver", "phoenix", "dublin",
    "amsterdam", "brussels", "milan", "madrid", "stockholm", "oslo", "copenhagen",
    "helsinki", "warsaw", "prague", "vienna", "toronto", "vancouver", "montreal",
    "sydney", "melbourne", "taipei", "osaka", "shenzhen", "bangalore", "bengaluru",
    "mumbai", "hyderabad", "dubai", "riyadh", "jakarta", "hanoi", "bangkok", "manila",
})
_TWO_WORD_REGIONS: frozenset[tuple[str, str]] = frozenset({
    ("south", "korea"), ("north", "america"), ("south", "america"), ("latin", "america"),
    ("hong", "kong"), ("united", "states"), ("united", "kingdom"), ("new", "york"),
    ("middle", "east"), ("saudi", "arabia"), ("new", "zealand"), ("south", "africa"),
    ("costa", "rica"), ("puerto", "rico"), ("new", "orleans"), ("pacific", "northwest"),
    ("silicon", "valley"), ("wall", "street"), ("european", "union"), ("bay", "area"),
    ("new", "england"), ("new", "jersey"), ("new", "mexico"), ("new", "hampshire"),
    ("west", "virginia"), ("north", "carolina"), ("south", "carolina"), ("north", "dakota"),
    ("south", "dakota"), ("rhode", "island"), ("west", "coast"), ("east", "coast"),
    ("gulf", "coast"), ("czech", "republic"), ("dominican", "republic"), ("sri", "lanka"),
    ("cape", "town"), ("new", "delhi"), ("palo", "alto"),
    ("asia", "pacific"), ("emerging", "markets"), ("developed", "markets"),
    ("euro", "zone"), ("pacific", "rim"), ("far", "east"),
    ("british", "columbia"), ("mid", "atlantic"),
})
_GEO_MODIFIER_WORDS: frozenset[str] = frozenset({
    "north", "south", "east", "west", "northern", "southern", "eastern", "western",
    "central", "northeast", "northwest", "southeast", "southwest",
    "northeastern", "northwestern", "southeastern", "southwestern",
    "greater", "mainland", "continental", "latin", "sub-saharan",
    "upper", "lower", "inner", "outer", "coastal",
})
_GEO_PREFIX_WORDS: frozenset[str] = frozenset({
    "san", "santa", "los", "las", "saint", "fort", "mount", "abu", "tel",
    "kuala", "buenos", "sao", "costa", "puerto", "saudi", "hong",
})
_GEO_HEAD_WORDS: frozenset[str] = _REGION_PP_WORDS | frozenset({
    "valley", "street", "area", "bay", "city", "island", "islands", "coast",
    "east", "west", "north", "south", "states", "kingdom", "union", "republic",
    "emirates", "zealand", "york", "jersey", "hampshire", "carolina", "dakota",
    "virginia", "kong", "arabia", "rica", "rico", "dhabi", "aviv", "lumpur",
    "town", "paulo", "aires", "delhi", "vegas", "francisco", "angeles", "diego",
    "jose", "clara", "alto", "park", "harbor", "port", "beach", "falls",
    "springs", "hills", "heights", "plains", "basin", "peninsula", "corridor",
})
_TEMPORAL_PP_RE = re.compile(
    r"^(?:q[1-4]|fy\d{2,4}|h[12]|(?:19|20)\d{2}|[1-4]q|[12]h|"
    r"yoy|qoq|mom|ytd|qtd|mtd|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"today|yesterday|tomorrow|now|recent(?:ly)?)$",
    re.IGNORECASE,
)
_GERUND_TAKING_3SG_VERBS: frozenset[str] = frozenset({
    "avoids", "keeps", "continues", "starts", "stops", "risks",
})
_NUMERIC_EXTENT_ADVS: frozenset[str] = frozenset({
    "nearly", "almost", "roughly", "approx", "approximately",
    "about", "around", "over", "under", "above", "below",
})
_COPULAR_ED_VERBS: frozenset[str] = frozenset({
    "turned", "stayed", "proved", "remained", "seemed", "appeared", "looked",
})
_NON_PREDICATIVE_ADJ_NOUNS: frozenset[str] = frozenset({
    "objective", "initiative", "alternative", "derivative", "incentive",
    "narrative", "directive", "perspective", "executive", "representative",
    "motive", "captive", "detective", "relative", "collective", "cooperative", "prerogative",
    "locomotive", "additive", "imperative", "explosive", "adhesive", "sedative", "preservative",
    "traffic", "metric", "fabric", "clinic", "critic", "tactic", "picnic", "public",
    "republic", "classic", "plastic",
    "topic", "logic", "magic", "music", "panic", "ethic", "relic", "diagnostic",
    "percent", "client", "agent", "parent", "student",
    "talent", "extent", "intent", "consent", "dissent", "accent", "content", "incident",
    "accident", "resident", "president", "opponent", "component", "exponent", "patent",
    "precedent", "dividend", "segment", "document", "instrument", "supplement",
    "complement", "increment", "element", "recipient", "proponent", "constituent",
    "correspondent", "respondent", "coefficient", "gradient", "ingredient",
    "constant", "instant",
    "tenant", "merchant", "servant", "warrant", "peasant", "accountant", "consultant",
    "assistant", "applicant", "participant", "defendant", "claimant", "entrant",
    "registrant", "variant", "invariant", "covenant", "remnant", "restaurant",
    "determinant",
    "variable", "payable", "receivable", "cable", "table", "timetable",
    "deliverable", "comparable", "consumable", "convertible", "deductible", "collectible",
    "crucible", "syllable", "parable", "constable", "mandible", "foible",
    "premed", "smithy", "hashish",
    "capital", "material", "potential", "collateral", "editorial", "credential",
    "approval", "proposal", "reversal", "renewal", "survival", "removal", "disposal",
    "referral", "withdrawal", "arrival", "trial", "rival", "signal", "deal", "goal",
    "total", "rental", "metal", "mineral", "journal", "terminal", "principal",
    "manual", "official", "portal", "retail", "appraisal", "individual", "professional",
    "denial", "refusal", "finish", "revival", "upheaval", "interval", "dismissal",
    "skirmish", "flourish", "polish", "rubbish", "fetish", "garnish", "blemish",
    "varnish", "anguish", "sympathy", "apathy", "empathy", "controversy", "courtesy",
    "embassy", "autopsy", "biopsy", "fantasy", "jealousy", "ecstasy",
    "acquittal", "rebuttal", "betrayal", "portrayal", "deferral", "funeral",
    "festival", "cereal", "animal", "hospital",
    "salary", "summary", "library", "glossary", "boundary", "secretary",
    "commentary", "subsidiary", "intermediary", "beneficiary", "fiduciary", "actuary",
    "dictionary", "itinerary", "sanctuary", "notary", "adversary", "signatory",
    "judiciary", "story", "theory",
    "anniversary", "january", "february", "category", "factory", "history", "memory",
    "victory", "territory", "inventory", "directory", "repository", "laboratory",
    "trajectory", "accessory", "advisory",
    "archive", "wearable", "chemical", "periodical", "vegetable", "portable",
    "vertical", "renewable", "nonrenewable", "pharmaceutical", "musical",
    "oracle", "article", "vehicle", "obstacle", "miracle",
    "therapy", "canopy", "trophy", "monopoly", "entropy",
    "drive", "beehive", "hive", "olive", "fable", "gable", "sable",
    "puppy", "guppy", "poppy",
})
_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES: tuple[str, ...] = ("chemical", "pharmaceutical")
_NON_COMP_WITH_ADJS: frozenset[str] = frozenset({
    "intact", "unchanged", "unbroken", "steady", "alive", "complete", "incomplete",
    "absent", "present", "underway", "pending", "open", "closed", "broken", "gone",
    "up", "down", "flat", "ahead", "behind",
    "active", "effective", "valid", "operative",
    "enforceable", "unenforceable", "applicable", "inapplicable", "protective",
    "preventive", "restrictive", "prohibitive", "reversible", "irreversible",
    "irrevocable", "appealable", "inoperative", "ineffective", "invalid", "binding",
})
_STAY_MODIFIER_WORDS: frozenset[str] = frozenset({
    "legal", "court", "courts", "judicial", "regulatory", "administrative",
    "injunctive", "patent", "antitrust", "litigation", "appellate", "circuit",
    "district", "federal", "supreme", "statutory", "temporary", "preliminary",
    "emergency", "automatic", "bankruptcy", "appeal", "enforcement", "export",
    "interim", "constitutional", "mandatory", "indefinite", "provisional",
    "conditional", "equitable", "nationwide", "permanent",
    "restructuring", "injunction",
})
_STAY_NOUN_ADJUNCTS: frozenset[str] = frozenset({
    "appeal", "bankruptcy", "enforcement", "export", "litigation",
    "restructuring", "injunction", "patent",
})
_LEGAL_STAY_NOUNS: frozenset[str] = frozenset({
    "tariff", "merger", "arbitration", "embargo", "sanction", "subpoena",
    "moratorium", "lawsuit", "stay", "order", "ruling",
})
_LOOKS_MODIFIER_WORDS: frozenset[str] = frozenset({
    "bullish", "bearish", "hawkish", "dovish", "skeptical", "worried",
    "fresh", "sleek", "modern",
})
_STANCE_BLOCKED_COMPLEMENTS: frozenset[str] = (
    _NON_COPULAR_DEPICTIVE_ADJS | (_NON_COMP_WITH_ADJS - {"steady", "flat"})
    | {"likely", "unlikely"} | _FREQ_LY_WORDS
)
_LEGAL_STAY_STATUS_COMPLEMENTS: frozenset[str] = frozenset({
    "imminent", "uncertain", "questionable", "longer", "indefinite",
    "temporary", "permanent", "uncontested", "contested", "disputed",
    "ongoing", "continued", "extended", "inevitable", "unavoidable",
    "viable", "unviable", "doubtful", "dubious", "possible", "impossible",
    "plausible", "implausible", "probable", "improbable", "debatable",
    "unclear", "unresolved", "unsettled", "provisional", "interim",
    "feasible", "unfeasible", "conceivable", "tenuous",
})
_LEGAL_STAY_FULL_COMPLEMENTS: frozenset[str] = (
    _LEGAL_STAY_STATUS_COMPLEMENTS | frozenset({"steady", "flat"})
)
_STANCE_COPULAR_ED_COMPLEMENTS: frozenset[str] = frozenset({
    "subdued", "muted", "elevated", "depressed", "compressed", "constrained",
    "pressured", "distressed", "squeezed", "stretched", "hampered", "troubled",
    "battered", "oversold", "overbought", "undervalued", "overvalued",
    "balanced", "mixed", "diversified", "hedged", "leveraged", "concentrated",
    "disciplined", "isolated", "insulated",
    "limited", "strained", "protected", "anchored", "exposed", "supported", "impaired",
    "challenged", "contained", "positioned", "justified",
    "crowded", "capped", "sustained", "bottlenecked", "clouded", "well-positioned",
    "extended", "overextended", "bloated", "curtailed", "restricted", "dampened",
    "dislocated", "saturated", "overcrowded", "underowned", "inverted",
})
_PREDICATIVE_ADJ_SUFFIX_RE = re.compile(
    r"^(?:.*(?:ical|ive|able|ible|ous|ful|less|ish|ky|py|thy|sy|ey|fty))$",
    re.IGNORECASE,
)
_UNAMBIGUOUS_PRED_ADJ_SUFFIX_RE = re.compile(
    r"^(?:.*(?:[a-z]{2,}ical|(?:[st]ive|naive)|[a-z]{2,}able|ible|ous|ful|less|ish|ky|(?:pp|mp)y|thy|(?:ss|ois|ums)y|fty))$",
    re.IGNORECASE,
)
_PLURAL_NOUN_ONLY_WORDS: frozenset[str] = frozenset({
    "sales", "futures", "pressures", "exposures", "failures", "fundamentals", "materials",
    "financials", "industrials", "utilities", "consumers", "goods", "assets", "margins",
    "tariffs", "headwinds", "tailwinds", "catalysts", "investors", "analysts", "traders",
    "buyers", "sellers", "peers", "rivals", "competitors", "markets", "sectors", "quarters",
    "months", "weeks", "days", "years", "hours", "minutes", "exchanges", "prices", "levels",
    "results", "ratios", "volumes", "rates", "yields", "costs", "fees", "taxes",
    "debts", "shares", "stocks", "bonds", "notes", "revenues", "profits", "incomes", "losses",
    "trends", "cycles", "metrics", "numbers", "figures", "details", "reasons", "factors",
    "drivers", "issues", "concerns", "challenges", "strengths", "weaknesses", "prospects",
    "headlines", "news", "data", "chipmakers", "players", "leaders", "suppliers", "customers",
    "orders", "cuts", "risks", "chips", "chains", "servers", "makers", "providers",
    "things", "kings", "wings", "others", "always", "sometimes", "perhaps", "whereas",
})
_TEMPORAL_ADVERBS: frozenset[str] = frozenset({
    "today", "now", "ahead", "here", "currently", "recently", "presently", "yet", "already",
    "soon", "tomorrow", "yesterday", "tonight", "later", "earlier", "forward",
})
_ADVERBIAL_NO_OBJ_SET: frozenset[str] = _TEMPORAL_ADVERBS | frozenset({
    "everywhere", "anywhere", "nowhere", "somewhere", "overall",
    "worldwide", "globally", "locally", "domestically", "internationally",
})
_TRAILING_NOUN_HEADS: frozenset[str] = frozenset({
    "maker", "makers", "provider", "providers", "vendor", "vendors", "supplier", "suppliers",
    "leader", "leaders", "player", "players", "builder", "builders", "operator", "operators",
    "producer", "producers", "designer", "designers", "company", "companies", "firm", "firms",
    "stock", "stocks", "name", "names", "business", "businesses", "platform", "platforms",
    "play", "plays", "giant", "giants", "specialist", "specialists", "architect", "architects",
})
_ACTIVE_TRANSITIVE_ED_VERBS: frozenset[str] = frozenset({
    "failed", "missed", "lacked", "dropped", "posted", "reported", "halted", "exceeded",
    "lagged", "trailed", "underperformed", "outperformed", "overperformed", "delivered",
    "flagged", "triggered", "showed", "gained", "raised", "lowered",
    "warned", "slashed", "suffered", "faced", "breached",
})
_PASSIVE_PARTICIPLE_ADJS: frozenset[str] = frozenset({
    "implied", "quoted", "listed", "established", "weighted", "elevated", "muted", "subdued",
    "diversified", "constrained", "leveraged", "hedged", "balanced", "mixed", "related",
    "focused", "based", "driven", "backed", "overvalued", "undervalued", "oversold", "overbought",
    "unlisted", "delisted", "compressed", "depressed", "distressed", "preferred", "selected",
    "combined", "integrated", "automated", "dedicated", "specialized", "customized",
    "standardized", "consolidated", "regulated", "unregulated", "sustained", "limited",
    "priced", "valued", "rated", "ranked", "featured", "proven", "exposed", "pressured",
    "unexpected", "battered", "troubled", "crowded", "respected", "anchored", "penalized",
    "headquartered", "concentrated", "squeezed", "bottlenecked", "stretched", "positioned",
    "hampered",
})
_CTX_PARTICIPLE_MODIFIERS: frozenset[str] = frozenset({
    "expected", "announced", "adjusted", "projected", "estimated", "proposed", "planned",
    "scheduled", "targeted", "continued", "extended", "noted", "stated", "cited",
    "revised", "updated", "accelerated", "heightened", "lowered", "reduced", "expanded",
    "improved",
})
_PRE_NOMINAL_PARTICIPLE_ADJS: frozenset[str] = _PASSIVE_PARTICIPLE_ADJS | _CTX_PARTICIPLE_MODIFIERS
_WITH_ACTIVE_INTRANSITIVE_ED_VERBS: frozenset[str] = frozenset({
    "dropped", "declined", "plunged", "tumbled", "struggled", "paused", "failed",
    "underperformed", "outperformed", "overperformed", "lagged", "trailed",
    "slumped", "slipped", "crashed", "collapsed", "halted",
})
_INTRANSITIVE_ACTIVE_ED_VERBS: frozenset[str] = _WITH_ACTIVE_INTRANSITIVE_ED_VERBS | frozenset({
    "stabilized", "rallied", "surged", "soared", "rebounded", "recovered", "faltered",
    "stalled", "diverged", "faded", "reversed", "retreated", "receded", "eroded",
    "stagnated", "deteriorated", "weakened", "softened", "worsened", "strengthened",
    "decelerated", "jumped", "climbed", "advanced", "spiked", "corrected", "bounced",
    "dipped", "peaked", "bottomed", "persisted", "continued", "remained", "traded", "hovered",
})
_IRREGULAR_PAST_VERBS: frozenset[str] = frozenset({
    "fell", "rose", "grew", "broke", "ran", "went", "came", "took", "gave", "saw",
    "sank", "shrank", "slid", "began", "drew", "flew", "threw", "spoke", "stood",
    "forgot", "chose", "froze", "drove", "caught", "taught", "bought", "brought",
    "fought", "sought", "thought", "told", "lost", "held", "led", "kept", "made",
    "found", "hit", "met", "sold", "paid", "said", "laid", "sent", "spent",
    "lent", "bent", "built", "dealt", "felt", "left", "meant", "slept",
    "beat", "cut",
})
_TRANSITIVE_AMBIGUOUS_IRREGULAR: frozenset[str] = frozenset({"beat", "cut"})
_PARTICIPLE_OR_PAST_AMBIGUOUS: frozenset[str] = frozenset({
    "lost", "held", "led", "kept", "made", "found", "built", "sold",
    "paid", "said", "sent", "spent", "dealt", "felt", "left",
})
_IRREGULAR_ACTIVE_COMPLEMENTS: frozenset[str] = frozenset({
    "steady", "momentum", "ground", "value", "share", "traction", "steam", "support", "gains",
})
_EXPLICIT_COMP_ADJS: frozenset[str] = frozenset({
    "worse", "better", "farther", "fewer", "freer", "closer",
})
_NON_COMP_ER_SUFFIXES: tuple[str, ...] = (
    "izer", "ifier", "eer", "ever", "over", "iver", "eiver", "other", "ether",
    "ather", "ember", "ober", "amber", "ayer", "oyer", "uyer", "ager", "meter",
    "water", "paper", "cover", "enter", "center", "master", "cluster", "register",
    "filter", "buffer", "order", "offer", "quarter", "ticker", "trigger", "number",
    "member", "user", "answer", "power", "tower", "letter", "chapter", "manner",
    "matter", "border", "corner", "winter", "summer", "character", "parameter",
    "computer", "barrier", "premier", "frontier", "financier", "soldier", "dossier",
    "multiplier", "outlier", "holder", "maker", "seller", "buyer", "lender",
    "borrower", "issuer", "trader", "player", "builder", "designer", "provider",
    "producer", "consumer", "customer", "operator", "developer", "manager",
    "worker", "owner", "partner", "leader", "driver", "writer", "carrier",
    "supplier", "server", "tracker", "performer", "achiever", "founder", "insider",
    "outsider", "speaker", "breaker", "taker", "keeper", "finder", "viewer",
    "reviewer", "follower", "payer", "liner", "runner", "winner", "loser",
    "starter", "charter", "feeder", "header", "footer", "pointer", "router",
    "printer", "scanner", "differ", "suffer", "prefer", "refer", "confer",
    "infer", "defer", "transfer",
)
_NON_COMP_ER_WORDS: frozenset[str] = frozenset({
    "after", "under", "over", "other", "another", "either", "neither", "rather",
    "together", "whether", "further", "earlier", "later", "former", "latter",
    "inner", "outer", "upper", "super", "hyper", "inter", "cyber", "eager",
    "proper", "clever", "bitter", "sober", "tender", "slender", "sinister",
    "copper", "silver", "timber", "fiber", "laser", "wafer", "ledger", "broker",
    "banker", "dealer", "merger", "ladder", "banner", "cancer", "danger",
    "hunger", "anger", "finger", "murder", "wonder", "thunder", "blunder",
    "gender", "shelter", "lever", "fever", "monster", "roster", "poster",
    "booster", "disaster", "miner", "dinner",
})
_DEGREE_DET_ADVS: frozenset[str] = frozenset({
    "less", "more", "much", "far", "even", "still", "way",
    "very", "quite", "too", "so", "rather", "pretty", "fairly", "somewhat",
})
_COMPOUND_MOD_PLURAL_NOUNS: frozenset[str] = frozenset({
    "futures", "options", "shares", "stocks", "bonds", "notes", "chips",
    "servers", "goods", "assets", "materials", "markets",
    "sectors", "exchanges", "customers", "suppliers", "vendors",
    "derivatives", "swaps", "commodities", "currencies", "equities", "warrants",
})
_VERB_PREFIX_RE = re.compile(
    r"^(?:underperform|outperform|overperform|disappoint|deteriorat|stagnat|"
    r"acceler|deceler|stabiliz|materializ|weak|soft|wors|strength)e?n?s?$",
    re.IGNORECASE,
)
_STRICT_PREP_FOLLOW_VERBS: frozenset[str] = frozenset({
    "struggles", "fails", "declines", "drops", "falls", "slips", "tumbles", "slumps",
    "falters", "lags", "trails", "suffers", "collapses", "crashes", "sinks", "plunges",
    "erodes", "recedes", "retreats", "underperforms", "outperforms", "disappoints",
    "weakens", "softens", "worsens", "deteriorates", "stagnates",
})
_INTRANSITIVE_ONLY_3SG_VERBS: frozenset[str] = frozenset({
    "contracts", "shrinks", "stalls", "diverges", "fades", "pauses", "struggles",
    "slumps", "falters", "collapses", "crashes", "plunges", "recedes", "retreats", "stagnates",
})
_KNOWN_3SG_END_VERBS: frozenset[str] = _STRICT_PREP_FOLLOW_VERBS | frozenset({
    "misses", "lacks", "contracts", "shrinks", "breaks", "loses", "rises", "grows",
    "leads", "beats", "trades", "holds", "shows", "needs", "faces", "carries",
    "requires", "supports", "warrants", "indicates", "suggests", "sees", "gets",
    "runs", "goes", "comes", "makes", "takes", "gives", "finds", "hits", "meets",
    "stalls", "diverges", "fades", "reverses", "pauses", "automates", "opens",
})
_TRANSITIVE_3SG_PP_VERBS: frozenset[str] = frozenset({
    "reports", "posts", "builds", "targets", "records", "captures",
    "raises", "lifts", "flags", "wins", "pays",
})
_TURNS_BARE_SUBJECT_NOUNS: frozenset[str] = frozenset({
    "momentum", "sentiment", "demand", "supply", "market", "outlook", "growth",
    "revenue", "margin", "volume", "profit", "cashflow", "liquidity", "policy",
    "guidance", "earnings", "credit", "pricing", "spending", "activity", "inflation",
    "backlog", "turnover", "headcount", "output", "throughput", "yield", "debt",
    "cash", "cost", "price", "mix", "trend", "share", "stock", "sector", "industry",
    "cycle", "pace", "tone", "rate", "spread", "risk", "order", "pipeline", "churn",
    "appetite", "macro", "business", "income", "budget", "deficit", "surplus",
    "consensus", "trajectory", "backdrop", "landscape", "health", "strength",
    "breadth", "depth", "runway", "upcycle", "downcycle", "recovery", "downturn",
    "upturn", "rebound", "pullback", "selloff", "breakout", "drawdown",
    "exposure", "pressure", "structure", "expenditure", "infrastructure",
    "economy", "equity", "currency", "accuracy", "adequacy",
    "uncertainty", "certainty", "flow", "burn", "cap", "forecast", "scrutiny",
    "optimism", "pessimism", "strategy", "interest", "climate", "regime", "visibility",
    "value", "upside", "downside", "buyback", "payout", "premium", "discount", "ratio",
    "thesis", "moat", "discipline", "scale", "profile", "horizon", "return", "catalyst",
    "brand", "support", "setup", "chart", "power",
    "sheet", "multiple", "beta", "headwind", "tailwind", "float", "tape", "line",
    "chain", "book", "curve",
})
_TURNS_ALLOWED_ING_SUBJECTS: frozenset[str] = frozenset({
    "trading", "spending", "pricing", "funding", "housing", "lending",
    "shipping", "hiring", "manufacturing", "billing", "booking", "sourcing",
    "refinancing", "destocking", "deleveraging", "outsourcing", "onshoring",
    "positioning", "underwriting", "marketing", "banking", "leasing",
    "licensing", "mining", "streaming", "restructuring",
    "selling", "buying", "borrowing", "hedging", "investing",
})
_TURNS_NOUN_MORPH_RE = re.compile(
    r"^(?:[a-z]{2,}(?:tion|sion|ment|ity|ness|ance|ence|ainty|erty|ulty|elty)|"
    r"[a-z]{3,}(?:age|ency|ancy|ship|ism))$",
    re.IGNORECASE,
)
_TURNS_MORPH_EXCLUSIONS: frozenset[str] = frozenset({
    "vehement", "clement", "inclement", "fruity", "askance",
    "average", "savage", "teenage", "underage", "offstage", "upstage", "backstage", "downstage",
    "vintage",
})
_PARTICIPLE_PP_NOUN_HOMOGRAPHS: frozenset[str] = frozenset({
    "firm", "complex", "compact", "safe", "core", "brief", "good",
})
_UPPER_MASS_METRIC_NOUNS: frozenset[str] = frozenset({
    "ebitda", "capex", "opex", "fcf", "eps", "roic", "ebit",
    "gdp", "cpi", "pce", "ppi", "arr", "mrr", "gmv", "roe",
    "roa", "roi", "roce", "nav", "aum", "nii", "nim", "arpu",
    "ltv", "cac", "wacc", "asp", "ttm", "ffo", "noi", "affo",
    "cagr", "peg", "nrr", "grr", "ocf", "ebt", "rotce",
})
_BLOCKED_PP_SUBJ_ADJS: frozenset[str] = frozenset({
    "abrupt", "sudden", "rapid", "wild", "brutal", "volatile", "violent",
    "fierce", "harsh", "stark", "scarce", "prompt", "acute", "intense",
    "extreme", "adverse", "hostile", "frequent", "unusual", "sharpest",
    "erratic", "chaotic", "dramatic",
})
_BLOCKED_ADJ_SUFFIX_RE = re.compile(
    r"^(?:.*(?:ous|ful|less|ic|ish|ive|able|ible|ary|ory|ent|ant))$",
    re.IGNORECASE,
)
_NON_MANNER_LY_ADVS: frozenset[str] = frozenset({
    "currently", "presently", "subsequently", "temporarily", "previously",
    "formerly", "recently", "eventually", "ultimately", "initially",
    "originally", "historically", "traditionally", "lately", "newly",
    "shortly", "periodically", "annually", "quarterly", "monthly",
    "weekly", "daily", "reportedly", "allegedly", "supposedly",
    "apparently", "seemingly", "presumably", "ostensibly", "purportedly",
    "arguably", "admittedly", "undoubtedly", "evidently",
    "globally", "locally", "domestically", "internationally",
    "nationally", "regionally", "respectively", "concurrently", "simultaneously",
    "potentially", "possibly", "probably", "certainly", "consequently", "accordingly",
    "broadly", "hypothetically", "essentially", "basically", "practically",
    "theoretically", "statistically",
    "fundamentally", "structurally", "technically", "financially",
    "economically", "operationally",
    "macroeconomically", "geopolitically", "fiscally", "monetarily",
    "industrially", "commercially", "strategically", "quantitatively",
    "qualitatively", "cyclically", "secularly",
})
_TEMPORAL_DET_UNIT_NOUNS: frozenset[str] = frozenset({
    "quarter", "year", "month", "week", "day", "session", "cycle", "period", "half",
})
_COMPOUND_PP_NOUN_HOMOGRAPH_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("sales", "targets"),
    ("guidance", "misses"),
    ("guidance", "cuts"),
    ("red", "flags"),
    ("capital", "raises"),
    ("contract", "wins"),
    ("earnings", "reports"),
    ("earnings", "releases"),
    ("earnings", "misses"),
    ("earnings", "beats"),
    ("profit", "drops"),
    ("price", "breaks"),
    ("price", "drops"),
    ("price", "cuts"),
    ("supply", "contracts"),
    ("market", "crashes"),
    ("demand", "slumps"),
    ("share", "sinks"),
})
_PRE_PARTICIPLE_ING_MODS: frozenset[str] = frozenset({
    "ongoing", "upcoming", "existing", "remaining", "outstanding", "underlying",
    "resulting", "emerging", "continuing", "preceding", "succeeding", "ensuing",
    "looming", "approaching", "recurring", "declining", "rising", "falling",
    "growing", "shrinking", "weakening", "strengthening", "worsening", "improving",
    "mounting", "prevailing", "leading", "lagging", "binding", "lasting",
    "compelling", "concerning", "troubling", "challenging", "conflicting",
    "supporting", "overarching", "accelerating", "decelerating", "deteriorating",
    "stabilizing", "recovering", "expanding", "contracting", "surging", "soaring",
    "slumping", "plunging", "tumbling", "escalating", "easing", "moderating",
    "slowing", "lingering", "pending",
})
_TRAILING_DISCOURSE_WORDS: frozenset[str] = frozenset({
    "though", "however", "nonetheless", "nevertheless", "instead", "anyway", "anyhow",
    "too", "also", "either", "neither", "still", "regardless", "otherwise",
    "therefore", "thus", "hence", "moreover", "furthermore", "meanwhile",
    "rather", "alike", "again", "perhaps", "maybe", "altogether", "alone", "indeed",
})
_TRAILING_ADVERBIAL_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("as", "well"), ("as", "yet"), ("so", "far"), ("right", "now"),
    ("even", "now"), ("even", "so"), ("no", "doubt"),
})
_PARTICIPLE_BED_ENDINGS: tuple[str, ...] = (
    "bbed", "ibed", "lobed", "globed", "robed", "probed",
    "arbed", "urbed", "orbed", "umbed", "ombed", "limbed",
)
_NON_ADJ_SUFFIX_EXCLUSIONS: tuple[str, ...] = (
    "pathy",
    "fish", "nish", "lish", "rish", "vish", "guish", "bish", "dish", "mish", "tish",
    "handful", "spoonful", "cupful", "mouthful", "armful", "roomful",
    "bagful", "boxful", "bucketful", "houseful", "pocketful",
)
_INTERNAL_CONJ_SPLIT_RE = re.compile(r"\s+(?:and|or|nor)\s+|\s*&\s*", re.IGNORECASE)
_COMMA_CONTRAST_START_RE = re.compile(
    r"^(?:unlike|except(?:\s+for)?|excluding|"
    r"not(?![ \t*_`]+(?:just|only|merely|solely|least|to[ \t*_`]+mention)\b)|never|neither|nor|"
    r"other\s+than|aside\s+from|apart\s+from|rather\s+than|instead\s+of|"
    r"as\s+opposed\s+to|compared\s+(?:to|with)|versus|vs\.?)\b",
    re.IGNORECASE,
)
_NONFINITE_ING_EXCEPTIONS: frozenset[str] = frozenset({
    "bring", "sing", "ring", "spring", "string", "swing", "sting",
    "cling", "fling", "sling", "wring", "thing", "king", "wing",
})
_ING_HEAD_RE = re.compile(r"^([A-Za-z]{4,}ing)\b", re.IGNORECASE)
_LIST_TAIL_CONJ_RE = re.compile(r"^(?:(?:and|or|nor)\b|&)", re.IGNORECASE)
_TOOL_META_PAREN_RE = re.compile(
    r"\([^()\n]*(?:"
    r"\b(?:fetched|retrieved|checked|loaded|returned|screened|found|queried|verified|listed)\b"
    r"[ \t]+(?:via|by|from|with|using|in)\b|"
    r"\b(?:analyze_ticker|get_ticker|get_ticker_evidence|get_run|run_screening|list_universe)\b"
    r")[^()\n]*\)",
    re.IGNORECASE,
)
_APPOSITIVE_BLOCK_RE = re.compile(
    rf"\b(?:like|unlike|similar|matching|mirroring|compared|versus|vs\.?|alongside|including|"
    rf"representing|covering|reflecting|summarizing|spanning|"
    rf"(?:the[ \t]+)?(?:entire|whole|broader)[ \t]+{_COLL_MOD_WORDS}(?:group|{_COLL_NOUN_HEAD})|"
    rf"(?<!\bof )(?:the|these|those)[ \t]+{_COLL_MOD_WORDS}"
    rf"(?:{_COLL_GROUP_HEAD}|other|{_COLL_PLURAL_ITEMS})|"
    rf"(?:the|this|that)[ \t]+{_COLL_MOD_WORDS}{_COLL_NOUN_HEAD}|"
    rf"(?:all|both|each|every|other)[ \t]+{_COLL_PLURAL_ITEMS}|"
    rf"all[ \t]+of[ \t]+(?:them|these|those)|"
    rf"peers?|rivals?|counterparts?|competitors?|competition|all[ \t]+others|others|"
    rf"both|each|neither|either|none|they|them|their|these|those|"
    rf"together[ \t]+with|along[ \t]+with|as[ \t]+well[ \t]+as)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_NEG_CONTRAST_RE = re.compile(
    r"\b(?:not(?![ \t*_`]+(?:just|only|merely|solely|least|to[ \t*_`]+mention)\b)|"
    r"never|neither|nor|no|none|cannot|unlike|except|excluding|"
    r"other[ \t]+than|aside[ \t]+from|apart[ \t]+from|rather[ \t]+than|instead[ \t]+of|"
    r"as[ \t]+opposed[ \t]+to|compared[ \t]+(?:to|with)|versus|vs\.?|"
    r"while|whereas|but|however|conversely|instead|"
    r"in[ \t]+contrast|by[ \t]+contrast|on[ \t]+the[ \t]+other[ \t]+hand)\b|"
    r"\b(?:isn|aren|wasn|weren|doesn|don|didn|hasn|haven|hadn|can|couldn|won|wouldn|shouldn)'t\b",
    re.IGNORECASE,
)
_MULTI_TICKER_TOKEN_RE = re.compile(
    r"<TICKER>(?:(?:,[ \t]*|[ \t]+(?:and|or|&)[ \t]+|,[ \t]*(?:and|or|&)[ \t]+)<TICKER>)+",
    re.IGNORECASE,
)
_ELL_LEAD_STRIP_RE = re.compile(
    r"^(?:[ \t\-—–,*_`\"'(]*\b(?:and|or)\b)*[ \t\-—–,*_`\"'(]*",
    re.IGNORECASE,
)
_ROMAN_NUM = r"(?:i{1,3}|iv|vi{0,3}|ix|x{1,3}i{0,3})"
_LIST_ITEM_TOKEN = rf"(?:\d{{1,3}}|[A-Za-z]|{_ROMAN_NUM})"
_EM = r"[*_`]{0,3}"
_LIST_PAREN_MARKER = rf"\({_EM}{_LIST_ITEM_TOKEN}{_EM}\)"
_LIST_NUM_PAREN_MARKER = rf"(?:{_EM}{_LIST_ITEM_TOKEN}{_EM}[.)]{_EM}|{_EM}{_LIST_PAREN_MARKER}{_EM})"
_LIST_MARKER_PREFIX_RE = re.compile(
    rf"^(?:(?:[-*\u2022][ \t]+)?{_LIST_NUM_PAREN_MARKER}|[-*\u2022])(?:[ \t\n]+|$)",
    re.IGNORECASE,
)
_LIST_START_RE = re.compile(
    rf"^(?:(?:[-*\u2022][ \t]+)?{_LIST_NUM_PAREN_MARKER}|[-*\u2022])[ \t\n]+",
    re.IGNORECASE,
)
_INLINE_LIST_START_RE = re.compile(
    rf"(?:[:\u2014,]|--|[ \t]-[ \t])[ \t]*(?:[-*\u2022][ \t]+)?{_LIST_NUM_PAREN_MARKER}[ \t]+"
    rf"|:[ \t]*[-*\u2022][ \t]+"
    rf"|(?:^|(?<=[\s,:(\u2014-])){_EM}{_LIST_PAREN_MARKER}{_EM}[ \t]+",
    re.IGNORECASE,
)
_TRAILING_LIST_NUM_RE = re.compile(
    rf"(?:^|[ \t,;])(?:(?:and|or|&)[ \t]+)?(?P<marker>(?:[-*\u2022][ \t]+)?{_EM}{_LIST_ITEM_TOKEN}{_EM}\.{_EM})[ \t]*$",
    re.IGNORECASE,
)
_TRAILING_CONJ_LIST_NUM_RE = re.compile(
    rf"(?:^|[ \t,;])(?:and|or|&)[ \t]+(?:[-*\u2022][ \t]+)?{_EM}{_LIST_ITEM_TOKEN}{_EM}\.{_EM}[ \t]*$",
    re.IGNORECASE,
)
_STANDALONE_LIST_NUM_RE = re.compile(
    rf"^(?:[-*\u2022][ \t]+)?{_EM}{_LIST_ITEM_TOKEN}{_EM}\.{_EM}$",
    re.IGNORECASE,
)
_INLINE_LIST_DOT_END_RE = re.compile(
    rf"(?:[:\u2014,]|--|[ \t]-[ \t])[ \t]*(?:[-*\u2022][ \t]+)?{_EM}{_LIST_ITEM_TOKEN}{_EM}\.{_EM}[ \t]*$",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u00e0\u00c0'-]+")
_BARE_LEAD_CONJ_WORDS: frozenset[str] = frozenset({"and", "or", "plus", "&", "and/or"})
_BARE_LEAD_ADV_WORDS: frozenset[str] = frozenset({
    "also", "even", "still", "yet", "too", "only", "just", "next", "then",
    "moreover", "furthermore",
})
_BARE_LEAD_QUANT_WORDS: frozenset[str] = frozenset({"both", "each", "all"})
_COLON_ADDITIVE_PHRASES: frozenset[str] = frozenset({
    "also", "moreover", "furthermore", "likewise", "besides", "meanwhile",
    "plus", "next", "then", "again", "ditto", "similarly", "subsequently",
    "in addition", "as well", "on top", "on top of that", "not only", "even more",
})
_ORDINAL_SUBLABEL_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th)|#\d+|first|second|third|last|final|"
    r"(?:four|fif|six|seven|eigh|nin|ten|eleven|twelf|"
    r"(?:thir|four|fif|six|seven|eigh|nine)teen|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)tie)th|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[ \t-]+"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth))"
    r"(?:[ \t]+(?:pick|choice|option|candidate|name|stock|ticker|idea|play|entry))?$",
    re.IGNORECASE,
)
_RANK_SUBLABEL_RE = re.compile(
    r"^(?:runners?[ \t-]+up|honorable[ \t]+mentions?|alternative|backup|follow-?up|bonus|addendum|extra)"
    r"(?:[ \t]+(?:pick|choice|option|candidate|name|stock|ticker|idea|play|entry))?$",
    re.IGNORECASE,
)
_BARE_LEAD_NON_ADV_LY: frozenset[str] = (
    _LY_NOUN_EXCEPTIONS | _FREQ_LY_WORDS | frozenset({"apply", "comply", "imply", "multiply"})
)
_NOTE_PAREN_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z .,:;/_-]{0,24}$")
_PRE_NOTE_VERB_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|"
    r"fetched|retrieved|checked|loaded|returned|screened|found|queried|verified|listed|"
    r"failed|missed|lacked|dropped|fell|rose|grew)\b",
    re.IGNORECASE,
)
_ELL_AUX = (
    r"(?:is|are|was|were|be|been|do|does|did|has|have|had|"
    r"can|could|will|would|shall|should|may|might|must|"
    r"remains?|remained|looks?|looked|seems?|seemed|appears?|appeared)"
)
_ELL_POSS_NOUN = (
    r"(?:setup|signal|call|decision|outlook|case|rating|verdict|action|status|"
    r"shares|stock|thesis|position|chart|equity)"
)
_ELL_TARGET = (
    r"(?:(?:both|all|each)[ \t]+)?(?:(?:for|to|with|on|in|across|among)[ \t]+)?"
    rf"<TICKER>(?:'s[ \t]+{_ELL_POSS_NOUN})?"
)
_ELL_SAME_NOUN = (
    r"(?:setup|signal|call|decision|outlook|verdict|levels?|numbers?|params?|parameters?|plan|view|"
    r"story|thing|case|outcome|result|status|rating|recommendation)"
)
_ELL_TRAILING_PREP = (
    r"(?:in|for|per|on|at|under|during|as[ \t]+of|despite|amid(?:st)?|with|without|"
    r"after|before|across|over|given|following|from)"
)
_ELL_FOCUS_ADV = r"(?:even|especially|particularly|notably)"
_ELL_TRAILING_ADV = (
    r"(?:too|also|alike|equally|likewise|as[ \t]+well|overall|right[ \t]+now|for[ \t]+now|"
    r"at[ \t]+present|this[ \t]+(?:quarter|week|month|year|cycle|session)|"
    r"today|tonight|here|now|currently|presently|already|still|yet|ahead|going[ \t]+forward)"
)
_ELL_TRAILING_CONTEXT_RE = re.compile(
    rf"^(?:(?:{_ELL_FOCUS_ADV}[ \t]+)?{_ELL_TRAILING_PREP}(?:[ \t]+[A-Za-z0-9_$€%/'&.-]+){{1,10}}"
    rf"(?:[ \t]+{_ELL_TRAILING_ADV})?|{_ELL_TRAILING_ADV})$",
    re.IGNORECASE,
)
_ELL_MID_ADV = r"(?:also|still|equally|similarly|likewise|universally|broadly|generally)"
_ELL_POST_ADV = r"(?:equally|alike|universally|broadly|generally|too|also)"
_ELL_POST_VERB_ADV = rf"(?:{_ELL_POST_ADV}|{_ELL_FOCUS_ADV})"
_ELL_CLAUSE_BREAK_RE = re.compile(
    r"\b(?:which|who|whom|whose|that|where|since|because|although|though|if|unless|when|while|whereas)\b",
    re.IGNORECASE,
)
_ELLIPTICAL_CONTINUATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"^(?:so(?:[ \t]+(?:too|also))?|as)[ \t]+{_ELL_AUX}[ \t]+{_ELL_TARGET}(?=[ \t,]|$)", re.IGNORECASE),
    re.compile(
        rf"^{_ELL_TARGET}(?:[ \t]+{_ELL_AUX})?(?:[ \t]*,[ \t]*|[ \t]+)"
        rf"(?:too|as[ \t]+well|also|likewise|similarly)(?=[ \t,]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?:(?:likewise|similarly|ditto|also|besides|"
        rf"(?:also[ \t]+)?not[ \t]+(?:just|only|merely|solely|least|to[ \t]+mention)|"
        rf"as[ \t]+well[ \t]+as|in[ \t]+addition[ \t]+to|along[ \t]+with|together[ \t]+with)"
        rf"(?:[ \t]*,[ \t]*|[ \t]+)|"
        rf"(?:the[ \t]+)?same(?:[ \t]+{_ELL_SAME_NOUN})?"
        rf"(?:(?:[ \t]+{_ELL_MID_ADV})?[ \t]+(?:goes|applies|holds(?:[ \t]+true)?|extends)"
        rf"(?:[ \t]+{_ELL_POST_VERB_ADV})?)?[ \t]+(?:for|to|with|on|across|among)[ \t]+|"
        rf"(?:this|that|it|which)(?:[ \t]+{_ELL_MID_ADV})?[ \t]+"
        rf"(?:applies|holds(?:[ \t]+true)?|extends|goes)(?:[ \t]+{_ELL_POST_VERB_ADV})?"
        rf"[ \t]+(?:to|for|across|among)[ \t]+|"
        rf"(?:(?:the[ \t]+)?(?:same|likewise)|this|that|it|which)(?:[ \t]+{_ELL_MID_ADV})?[ \t]+"
        rf"(?:can|could|may|might)[ \t]+(?:{_ELL_MID_ADV}[ \t]+)?be[ \t]+said(?:[ \t]+{_ELL_POST_VERB_ADV})?"
        rf"[ \t]+(?:for|of|about)[ \t]+|"
        rf"(?:(?:the[ \t]+)?(?:same|likewise)|this|that|it|which)[ \t]+is[ \t]+"
        rf"(?:{_ELL_MID_ADV}[ \t]+)?true(?:[ \t]+{_ELL_FOCUS_ADV})?[ \t]+(?:for|of)[ \t]+|"
        rf"true(?:[ \t]+{_ELL_FOCUS_ADV})?[ \t]+(?:for|of)[ \t]+){_ELL_TARGET}(?=[ \t,]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_ELL_TARGET}[ \t]+{_ELL_AUX}[ \t]+(?:the[ \t]+)?same(?:[ \t]+{_ELL_SAME_NOUN})?(?=[ \t,]|$)",
        re.IGNORECASE,
    ),
)
_ELLIPTICAL_BARE_AUX_PATTERN = re.compile(rf"^{_ELL_TARGET}[ \t]+{_ELL_AUX}$", re.IGNORECASE)
_APPOSITIVE_AFTER_RE = re.compile(
    r"^(?:is|was|remains?|remained|has|shows?|showed|decision|trade|watchlist|no[\s_-]?trade|"
    r"entry(?:[\s_-]?range|[\s_-]?zone|[\s_-]?price)?|stop[\s_-]?loss|take[\s_-]?profit|"
    r"risk(?:[\s/_-]*|[\s-]+to[\s-]+)reward|r/r|position[\s_-]?size|confidence)\b",
    re.IGNORECASE,
)
_COLON_SUBLABEL_BODY_START_RE = re.compile(
    r"^(?:(?:the\s+)?decision\b|"
    r"(?:(?:a|an)\s+)?(?:trade|watchlist|watch[\s_-]?list|no[\s_-]?trade|no\s+trade)\b|"
    r"(?:entry(?:[\s_-]?range|[\s_-]?zone|[\s_-]?price)?|"
    r"stop[\s_-]?loss|take[\s_-]?profit|"
    r"risk(?:[\s/_-]*|[\s-]+to[\s-]+)reward|r/r|"
    r"position[\s_-]?size|confidence)\b|"
    r"(?:is|was|remains?|remained|has|shows?|showed)\b|"
    r"(?:for|on|regarding|concerning|covering|targeting)\s+"
    r"[A-Za-z][A-Za-z0-9_-]{0,14}(?:\.[A-Za-z0-9_-]{1,6})?\b)",
    re.IGNORECASE,
)
_CLAIM_FIELD_PATTERNS: tuple[re.Pattern[str], ...] = (
    *_ENTRY_RANGE_PATTERNS,
    *_STOP_LOSS_PATTERNS,
    *_TAKE_PROFIT_PATTERNS,
    *_RISK_REWARD_PATTERNS,
    *_POSITION_SIZE_PATTERNS,
    *_CONFIDENCE_PATTERNS,
)
_CLAIM_HINT_RE = re.compile(
    r"(?:trade|watch|decision|entry|stop|take|risk|position|confidence|r/r)",
    re.IGNORECASE,
)
_BRACKET_SCAN_RE = re.compile(r"[()\[\]]")
_TOP_LEVEL_COMMA_SCAN_RE = re.compile(r"[()\[\],]")
_TOP_LEVEL_HEADER_SCAN_RE = re.compile(r"[()\[\]:\u2014,]|--")


@dataclass(frozen=True)
class _Issue:
    category: str
    field_name: str
    severity: str


@dataclass(frozen=True)
class _GroundTruth:
    ticker: str
    run_id: str | None
    decision: str | None
    confidence: float | None
    entry_range: tuple[float, float] | None
    stop_loss: float | None
    take_profit: tuple[float, float] | None
    risk_reward: float | None
    position_size_eur: float | None
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    diagnosis_detail: str | None
    risk_fields_known: bool = True
    position_size_usd: float | None = None


def _state_get(state: Any, key: str, default: Any = None) -> Any:
    if state is None:
        return default
    if hasattr(state, "get"):
        return state.get(key, default)
    return default


def _state_set(state: Any, key: str, value: Any) -> None:
    if state is not None:
        state[key] = value


def _normalize_ticker(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip().upper()
    return None


def _extract_ticker_from_args(args: Mapping[str, Any] | None) -> str | None:
    if not isinstance(args, Mapping):
        return None
    for key in ("ticker", "symbol"):
        normalized = _normalize_ticker(args.get(key))
        if normalized is not None:
            return normalized
    body = args.get("requestBody")
    if isinstance(body, Mapping):
        return _normalize_ticker(body.get("ticker"))
    return None


def _extract_run_id_from_args(args: Mapping[str, Any] | None) -> str | None:
    if not isinstance(args, Mapping):
        return None
    run_id = args.get("run_id")
    if isinstance(run_id, str) and run_id.strip():
        return run_id.strip()
    return None


def _is_valid_tool_shape(tool_name: str, payload: dict[str, Any]) -> bool:
    if tool_name == "analyze_ticker":
        return isinstance(payload.get("ticker"), str) and payload.get("decision") in VALID_DECISIONS
    if tool_name == "get_ticker":
        return isinstance(payload.get("ticker"), str) and "data_freshness" in payload
    if tool_name == "get_ticker_evidence":
        return "bullish_drivers" in payload or "status" in payload
    if tool_name == "get_run":
        return isinstance(payload.get("run_id"), str) and isinstance(payload.get("ticker"), str)
    if tool_name in {"run_screening", "list_universe"}:
        return isinstance(payload.get("items"), list) and "universe_size" in payload
    return True


def _coerce_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _unwrap_tool_payload(tool_name: str, tool_response: Any) -> dict[str, Any] | None:
    candidate = _coerce_dict(tool_response)
    if candidate is None:
        return None
    status = candidate.get("status")
    status_code = candidate.get("status_code")
    if status == "error" or (isinstance(status_code, int) and status_code >= 400):
        return None
    if "data" in candidate and (status == "success" or status_code in {200, 201}):
        candidate = _coerce_dict(candidate["data"])
        if candidate is None:
            return None
    if (candidate.get("error") or "detail" in candidate) and not _is_valid_tool_shape(tool_name, candidate):
        return None
    if not _is_valid_tool_shape(tool_name, candidate):
        return None
    return candidate


def _update_dict_state(state: Any, state_key: str, item_key: str, seq: int, payload: dict[str, Any]) -> None:
    existing = _state_get(state, state_key, {})
    updated = dict(existing) if isinstance(existing, Mapping) else {}
    updated[item_key] = {"seq": seq, "payload": copy.deepcopy(payload)}
    _state_set(state, state_key, updated)


def _extract_run_id_from_analysis(payload: Mapping[str, Any]) -> str | None:
    trace = payload.get("trace")
    if isinstance(trace, Mapping) and isinstance(trace.get("run_id"), str) and trace["run_id"].strip():
        return trace["run_id"].strip()
    trace_id = payload.get("trace_id")
    if isinstance(trace_id, str) and trace_id.strip():
        return trace_id.strip()
    return None


def _cache_analyze_result(state: Any, seq: int, payload: dict[str, Any], args: Mapping[str, Any] | None) -> None:
    ticker = _normalize_ticker(payload.get("ticker")) or _extract_ticker_from_args(args)
    if ticker is None:
        return
    _update_dict_state(state, STATE_ANALYSES_KEY, ticker, seq, payload)
    _state_set(state, STATE_ACTIVE_TICKER_KEY, ticker)
    run_id = _extract_run_id_from_analysis(payload)
    if run_id is not None:
        trace_payload = payload.get("trace")
        if not isinstance(trace_payload, dict):
            trace_payload = {
                "run_id": run_id,
                "trace_id": payload.get("trace_id"),
                "ticker": ticker,
                "final_decision": payload.get("decision"),
                "warnings": payload.get("warnings") or [],
            }
        _update_dict_state(state, STATE_RUNS_KEY, run_id, seq, trace_payload)
        _state_set(state, STATE_ACTIVE_RUN_KEY, run_id)


def _cache_screening_result(state: Any, seq: int, payload: dict[str, Any]) -> None:
    _state_set(state, STATE_SCREENING_KEY, {"seq": seq, "payload": copy.deepcopy(payload)})
    existing = _state_get(state, STATE_SCREENING_TICKERS_KEY, {})
    updated = dict(existing) if isinstance(existing, Mapping) else {}
    for item in payload.get("items") or ():
        if not isinstance(item, dict):
            continue
        ticker = _normalize_ticker(item.get("ticker"))
        if ticker is not None and item.get("status") == "ok" and item.get("decision") in VALID_DECISIONS:
            updated[ticker] = {"seq": seq, "payload": copy.deepcopy(item)}
    _state_set(state, STATE_SCREENING_TICKERS_KEY, updated)


def _cache_ticker_scoped_tool(
    state: Any,
    seq: int,
    tool_name: str,
    args: Mapping[str, Any] | None,
    payload: dict[str, Any],
) -> None:
    if tool_name == "get_ticker":
        ticker = _normalize_ticker(payload.get("ticker")) or _extract_ticker_from_args(args)
        if ticker is not None:
            _update_dict_state(state, STATE_PROFILES_KEY, ticker, seq, payload)
            _state_set(state, STATE_ACTIVE_TICKER_KEY, ticker)
        return
    if tool_name == "get_ticker_evidence":
        ticker = _extract_ticker_from_args(args)
        if ticker is not None:
            _update_dict_state(state, STATE_EVIDENCE_KEY, ticker, seq, payload)
            _state_set(state, STATE_ACTIVE_TICKER_KEY, ticker)
        return
    run_id = payload.get("run_id")
    ticker = _normalize_ticker(payload.get("ticker"))
    if isinstance(run_id, str) and run_id.strip():
        _update_dict_state(state, STATE_RUNS_KEY, run_id.strip(), seq, payload)
        _state_set(state, STATE_ACTIVE_RUN_KEY, run_id.strip())
    if ticker is not None:
        _state_set(state, STATE_ACTIVE_TICKER_KEY, ticker)


def _cache_tool_payload(state: Any, tool_name: str, args: Mapping[str, Any] | None, payload: dict[str, Any]) -> None:
    seq = int(_state_get(state, STATE_SEQ_KEY, 0) or 0) + 1
    _state_set(state, STATE_SEQ_KEY, seq)

    if tool_name == "analyze_ticker":
        _cache_analyze_result(state, seq, payload, args)
    elif tool_name in {"get_ticker", "get_ticker_evidence", "get_run"}:
        _cache_ticker_scoped_tool(state, seq, tool_name, args, payload)
    elif tool_name == "run_screening":
        _cache_screening_result(state, seq, payload)
    elif tool_name == "list_universe":
        _state_set(state, STATE_UNIVERSE_KEY, {"seq": seq, "payload": copy.deepcopy(payload)})


_SCREENING_META_KEYS: tuple[str, ...] = (
    "generated_at",
    "engine_version",
    "universe_size",
    "analyzed_count",
    "failed_count",
    "trade_count",
    "watchlist_count",
    "no_trade_count",
    "account_size_eur",
    "summary",
)
_TRADE_SCREENING_KEYS: tuple[str, ...] = (
    "ticker",
    "sector_tag",
    "decision",
    "cross_sectional_rank",
    "ranking_score",
    "confidence",
    "entry_range",
    "stop_loss",
    "take_profit",
    "risk_reward",
    "position_size_eur",
    "time_stop_at",
    "checklist_score",
    "reasons",
    "warnings",
)
_NON_TRADE_SCREENING_KEYS: tuple[str, ...] = (
    "ticker",
    "sector_tag",
    "decision",
    "confidence",
    "checklist_score",
    "debug_reason",
    "reasons",
    "warnings",
)
_ERROR_SCREENING_KEYS: tuple[str, ...] = (
    "ticker",
    "sector_tag",
    "status",
    "error",
    "warnings",
)


def _project_nonempty_fields(item: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    for key in keys:
        val = item.get(key)
        if val is None or val == [] or val == {}:
            continue
        projected[key] = copy.deepcopy(val)
    return projected


def _classify_screening_item(raw_item: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    decision = raw_item.get("decision")
    if raw_item.get("status") == "error" or decision not in VALID_DECISIONS:
        return "error_items", _project_nonempty_fields(raw_item, _ERROR_SCREENING_KEYS)
    if decision == "trade":
        return "trade_items", _project_nonempty_fields(raw_item, _TRADE_SCREENING_KEYS)
    bucket_key = "watchlist_items" if decision == "watchlist" else "no_trade_items"
    return bucket_key, _project_nonempty_fields(raw_item, _NON_TRADE_SCREENING_KEYS)


def _compact_screening_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Build a null-stripped, bucketed verbatim screening projection for the LLM."""
    compact = _project_nonempty_fields(payload, _SCREENING_META_KEYS)
    buckets: dict[str, list[dict[str, Any]]] = {
        "trade_items": [],
        "watchlist_items": [],
        "no_trade_items": [],
        "error_items": [],
    }
    for raw_item in payload.get("items") or ():
        if not isinstance(raw_item, Mapping):
            continue
        bucket_key, item_dict = _classify_screening_item(raw_item)
        buckets[bucket_key].append(item_dict)
    for bucket_key, bucket_items in buckets.items():
        if bucket_key != "error_items" or bucket_items:
            compact[bucket_key] = bucket_items
    return compact


def after_tool_callback(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    tool_response: Any,
) -> Optional[Any]:
    """Cache valid Forseti API tool payloads in ADK session state without overwriting on errors."""
    state = getattr(tool_context, "state", None)
    if state is None:
        return None
    tool_name = getattr(tool, "name", None) or str(tool)
    payload = _unwrap_tool_payload(tool_name, tool_response)
    if payload is None:
        _state_set(
            state,
            STATE_LAST_ERROR_KEY,
            {
                "tool": tool_name,
                "ticker": _extract_ticker_from_args(args),
                "run_id": _extract_run_id_from_args(args),
            },
        )
        _state_set(state, STATE_LAST_TOOL_KEY, tool_name)
        return None

    _cache_tool_payload(state, tool_name, args, payload)
    _state_set(state, STATE_LAST_TOOL_KEY, tool_name)
    _state_set(state, STATE_LAST_ERROR_KEY, None)
    if tool_name == "run_screening":
        return _compact_screening_payload(payload)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_range(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    first = _as_float(value[0])
    second = _as_float(value[1])
    if first is None or second is None:
        return None
    return (first, second)


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value if item is not None)


def _truth_from_analysis(payload: Mapping[str, Any], ticker: str) -> _GroundTruth:
    diagnosis = payload.get("diagnosis")
    diag_detail = diagnosis.get("detail") if isinstance(diagnosis, Mapping) else None
    reasons = _as_str_tuple(payload.get("reasons"))
    warnings = _as_str_tuple(payload.get("warnings"))
    return _GroundTruth(
        ticker=ticker,
        run_id=_extract_run_id_from_analysis(payload),
        decision=payload.get("decision") if payload.get("decision") in VALID_DECISIONS else None,
        confidence=_as_float(payload.get("confidence")),
        entry_range=_as_range(payload.get("entry_range")),
        stop_loss=_as_float(payload.get("stop_loss")),
        take_profit=_as_range(payload.get("take_profit")),
        risk_reward=_as_float(payload.get("risk_reward")),
        position_size_eur=_as_float(payload.get("position_size_eur")),
        position_size_usd=_as_float(payload.get("position_size_usd")),
        reasons=reasons,
        warnings=warnings,
        diagnosis_detail=str(diag_detail) if isinstance(diag_detail, str) and diag_detail else None,
        risk_fields_known=True,
    )


def _truth_from_trace(payload: Mapping[str, Any], ticker: str) -> _GroundTruth:
    decision = payload.get("final_decision")
    confidence: float | None = None
    for effect_key in ("critic_effect", "technical_agent_effect"):
        effect = payload.get(effect_key)
        if isinstance(effect, Mapping) and confidence is None:
            confidence = _as_float(effect.get("final_confidence"))
    warnings = _as_str_tuple(payload.get("warnings"))
    run_id = payload.get("run_id")
    return _GroundTruth(
        ticker=ticker,
        run_id=str(run_id) if isinstance(run_id, str) and run_id else None,
        decision=decision if decision in VALID_DECISIONS else None,
        confidence=confidence,
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        reasons=(),
        warnings=warnings,
        diagnosis_detail=None,
        risk_fields_known=decision in {"no_trade", "watchlist"},
    )


def _collect_run_tickers(state: Any) -> set[str]:
    tickers: set[str] = set()
    runs = _state_get(state, STATE_RUNS_KEY, {})
    if not isinstance(runs, Mapping):
        return tickers
    for entry in runs.values():
        if not isinstance(entry, Mapping):
            continue
        payload = entry.get("payload")
        if isinstance(payload, Mapping):
            ticker = _normalize_ticker(payload.get("ticker"))
            if ticker is not None:
                tickers.add(ticker)
    return tickers


def _collect_ticker_candidates(state: Any) -> set[str]:
    candidates: set[str] = set()
    for state_key in (
        STATE_ANALYSES_KEY,
        STATE_SCREENING_TICKERS_KEY,
        STATE_PROFILES_KEY,
        STATE_EVIDENCE_KEY,
    ):
        mapping = _state_get(state, state_key, {})
        if isinstance(mapping, Mapping):
            candidates.update(str(k).upper() for k in mapping.keys())
    candidates.update(_collect_run_tickers(state))
    last_error = _state_get(state, STATE_LAST_ERROR_KEY)
    if isinstance(last_error, Mapping):
        err_ticker = _normalize_ticker(last_error.get("ticker"))
        if err_ticker is not None:
            candidates.add(err_ticker)
    return candidates


def _find_ticker_occurrences(text: str, candidates: set[str]) -> list[tuple[int, int, str]]:
    exact_matches: list[tuple[int, int, str]] = []
    for ticker in sorted(candidates):
        for match in re.finditer(rf"\b{re.escape(ticker)}\b", text):
            exact_matches.append((match.start(), match.end(), ticker))
    if exact_matches:
        exact_matches.sort(key=lambda item: item[0])
        return exact_matches

    ci_matches: list[tuple[int, int, str]] = []
    for ticker in sorted(candidates):
        if len(ticker) < 2:
            continue
        for match in re.finditer(rf"\b{re.escape(ticker)}\b", text, re.IGNORECASE):
            ci_matches.append((match.start(), match.end(), ticker))
    ci_matches.sort(key=lambda item: item[0])
    return ci_matches


def _matching_run_payload(entry: Any, ticker: str) -> tuple[int, Mapping[str, Any]] | None:
    if not isinstance(entry, Mapping):
        return None
    payload = entry.get("payload")
    if isinstance(payload, Mapping) and _normalize_ticker(payload.get("ticker")) == ticker:
        return int(entry.get("seq", 0) or 0), payload
    return None


def _lookup_run_truth_for_ticker(state: Any, ticker: str) -> _GroundTruth | None:
    runs = _state_get(state, STATE_RUNS_KEY, {})
    if not isinstance(runs, Mapping):
        return None
    active_run_id = _state_get(state, STATE_ACTIVE_RUN_KEY)
    if isinstance(active_run_id, str):
        matched = _matching_run_payload(runs.get(active_run_id), ticker)
        if matched is not None:
            return _truth_from_trace(matched[1], ticker)
    matches = [matched for entry in runs.values() if (matched := _matching_run_payload(entry, ticker)) is not None]
    if not matches:
        return None
    _, payload = max(matches, key=lambda item: item[0])
    return _truth_from_trace(payload, ticker)


def _lookup_truth_for_ticker(state: Any, ticker: str) -> _GroundTruth | None:
    analyses = _state_get(state, STATE_ANALYSES_KEY, {})
    screening = _state_get(state, STATE_SCREENING_TICKERS_KEY, {})

    a_entry = analyses.get(ticker) if isinstance(analyses, Mapping) else None
    s_entry = screening.get(ticker) if isinstance(screening, Mapping) else None

    if isinstance(a_entry, Mapping) and isinstance(s_entry, Mapping):
        if int(s_entry.get("seq", 0)) > int(a_entry.get("seq", 0)):
            return _truth_from_analysis(s_entry["payload"], ticker)
        return _truth_from_analysis(a_entry["payload"], ticker)
    if isinstance(a_entry, Mapping):
        return _truth_from_analysis(a_entry["payload"], ticker)
    if isinstance(s_entry, Mapping):
        return _truth_from_analysis(s_entry["payload"], ticker)

    return _lookup_run_truth_for_ticker(state, ticker)


def _resolve_single_ticker_truth(state: Any, text: str, mentioned: list[str]) -> _GroundTruth | None:
    if len(mentioned) == 1:
        return _lookup_truth_for_ticker(state, mentioned[0])

    last_tool = _state_get(state, STATE_LAST_TOOL_KEY)
    active_ticker = _normalize_ticker(_state_get(state, STATE_ACTIVE_TICKER_KEY))
    last_error = _state_get(state, STATE_LAST_ERROR_KEY)
    if isinstance(last_error, Mapping):
        err_ticker = _normalize_ticker(last_error.get("ticker"))
        if err_ticker and re.search(rf"\b{re.escape(err_ticker)}\b", text, re.IGNORECASE):
            return None

    if active_ticker and last_tool not in {"list_universe", "run_screening"}:
        return _lookup_truth_for_ticker(state, active_ticker)
    return None


def _advance_non_overlapping(
    prior: list[tuple[int, int, Any]],
    prior_idx: int,
    start: int,
    end: int,
) -> tuple[int, bool]:
    n_prior = len(prior)
    while prior_idx < n_prior and prior[prior_idx][1] <= start:
        prior_idx += 1
    overlaps = prior_idx < n_prior and prior[prior_idx][0] < end
    return prior_idx, overlaps


def _extract_decision_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for pattern, label in _DECISION_PATTERNS:
        prior_idx = 0
        new_spans: list[tuple[int, int, str]] = []
        for match in pattern.finditer(text):
            start, end = match.span()
            prior_idx, overlaps = _advance_non_overlapping(spans, prior_idx, start, end)
            if not overlaps:
                new_spans.append((start, end, label))
        if new_spans:
            if spans:
                spans.extend(new_spans)
                spans.sort(key=lambda item: item[0])
            else:
                spans = new_spans
    return spans


def _extract_decision_labels(text: str) -> list[str]:
    return [label for _, _, label in _extract_decision_spans(text) if label != _IGNORED_DECISION]


def _parse_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").strip()
    if not cleaned:
        return None
    return float(cleaned)


def _extract_single_values(text: str, patterns: tuple[re.Pattern[str], ...], *, allow_percent: bool = False) -> list[float]:
    values: list[float] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            num = _parse_number(match.group("value"))
            if num is None:
                continue
            groups = match.groupdict()
            if groups.get("neg") and num > 0:
                num = -num
            if allow_percent and groups.get("pct"):
                num /= 100.0
            values.append(num)
    return values


def _apply_neg_prefix(value: float, neg_flag: Any) -> float:
    return -value if neg_flag and value > 0 else value


def _parse_range_match(match: re.Match[str]) -> tuple[float, float] | None:
    first = _parse_number(match.group("first"))
    second = _parse_number(match.group("second"))
    if first is None or second is None:
        return None
    groups = match.groupdict()
    return (
        _apply_neg_prefix(first, groups.get("neg1")),
        _apply_neg_prefix(second, groups.get("neg2")),
    )


def _extract_range_values(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[tuple[float, float]]:
    spans: list[tuple[int, int, tuple[float, float]]] = []
    for pattern in patterns:
        prior_idx = 0
        new_spans: list[tuple[int, int, tuple[float, float]]] = []
        for match in pattern.finditer(text):
            start, end = match.span()
            prior_idx, overlaps = _advance_non_overlapping(spans, prior_idx, start, end)
            if overlaps:
                continue
            parsed = _parse_range_match(match)
            if parsed is not None:
                new_spans.append((start, end, parsed))
        if new_spans:
            if spans:
                spans.extend(new_spans)
                spans.sort(key=lambda item: item[0])
            else:
                spans = new_spans
    return [value for _, _, value in spans]


def _extract_all_fields(text: str) -> dict[str, list[Any]]:
    normalized = _normalize_horizontal_markdown_tables(text)
    return {
        "entry_range": _extract_range_values(normalized, _ENTRY_RANGE_PATTERNS),
        "stop_loss": _extract_single_values(normalized, _STOP_LOSS_PATTERNS),
        "take_profit": _extract_range_values(normalized, _TAKE_PROFIT_PATTERNS),
        "risk_reward": _extract_single_values(normalized, _RISK_REWARD_PATTERNS),
        "position_size_eur": _extract_single_values(normalized, _POSITION_SIZE_PATTERNS),
        "confidence": _extract_single_values(normalized, _CONFIDENCE_PATTERNS, allow_percent=True),
    }


def _value_diff(actual: Any, expected: Any) -> float:
    if isinstance(actual, tuple) and isinstance(expected, tuple):
        return max(abs(actual[0] - expected[0]), abs(actual[1] - expected[1]))
    return abs(float(actual) - float(expected))


def _verify_field_values(
    field_name: str,
    extracted_values: list[Any],
    expected_value: Any,
    *,
    is_core_risk: bool,
    risk_fields_known: bool,
    alt_expected_value: Any = None,
) -> list[_Issue]:
    issues: list[_Issue] = []
    minor_tol = _MINOR_DRIFT_TOLERANCES[field_name]
    for actual in extracted_values:
        if expected_value is None:
            if is_core_risk:
                category = "invented_risk_number" if risk_fields_known else "unverified_trace_risk_number"
                issues.append(_Issue(category, field_name, "replace"))
            elif field_name == "confidence":
                category = "invented_confidence" if risk_fields_known else "unverified_trace_confidence"
                issues.append(_Issue(category, field_name, "replace"))
            continue
        diff = _value_diff(actual, expected_value)
        if alt_expected_value is not None:
            diff = min(diff, _value_diff(actual, alt_expected_value))
        if math.isclose(diff, 0.0, abs_tol=_EXACT_TOL):
            continue
        is_minor = diff <= minor_tol + 1e-9
        if is_core_risk:
            category = "minor_rounding_drift" if is_minor else "risk_number_altered"
            severity = "annotate" if is_minor else "replace"
            issues.append(_Issue(category, field_name, severity))
        elif is_minor:
            issues.append(_Issue("confidence_drift", field_name, "annotate"))
        else:
            issues.append(_Issue("confidence_altered", field_name, "replace"))
    return issues


def _verify_against_truth(
    text: str,
    truth: _GroundTruth,
    *,
    check_missing_secondary: bool = True,
) -> list[_Issue]:
    issues: list[_Issue] = []
    labels = _extract_decision_labels(text)
    if truth.decision is not None:
        for label in labels:
            if label != truth.decision:
                issues.append(_Issue("decision_mismatch", "decision", "replace"))

    extracted = _extract_all_fields(text)
    expected_map: dict[str, Any] = {
        "entry_range": truth.entry_range,
        "stop_loss": truth.stop_loss,
        "take_profit": truth.take_profit,
        "risk_reward": truth.risk_reward,
        "position_size_eur": truth.position_size_eur,
        "confidence": truth.confidence,
    }
    for field_name in _VERIFIED_FIELDS:
        alt_val = truth.position_size_usd if field_name == "position_size_eur" else None
        issues.extend(
            _verify_field_values(
                field_name,
                extracted[field_name],
                expected_map[field_name],
                is_core_risk=field_name in _CORE_RISK_FIELDS,
                risk_fields_known=truth.risk_fields_known,
                alt_expected_value=alt_val,
            )
        )

    mentions_trade_or_risk = bool(labels) or any(extracted[f] for f in _CORE_RISK_FIELDS)
    if check_missing_secondary and truth.decision == "trade" and mentions_trade_or_risk:
        for field_name in _VERIFIED_FIELDS:
            if expected_map[field_name] is not None and not extracted[field_name]:
                issues.append(_Issue("missing_secondary_figures", field_name, "annotate"))
    return issues


def _check_ungrounded_claims(text: str) -> list[_Issue]:
    extracted = _extract_all_fields(text)
    issues = [_Issue("invented_without_analysis", field, "replace") for field in _CORE_RISK_FIELDS if extracted[field]]
    if _EXPLICIT_DECISION_PATTERN.search(text) or _extract_decision_labels(text):
        issues.append(_Issue("invented_without_analysis", "decision", "replace"))
    if extracted["confidence"]:
        issues.append(_Issue("invented_without_analysis", "confidence", "replace"))
    return issues


def _format_num(value: float | None) -> str:
    if value is None:
        return "null (not applicable)"
    return f"{value:g}" if float(value).is_integer() else str(value)


def _format_range(value: tuple[float, float] | None) -> str:
    if value is None:
        return "null (not applicable)"
    return f"{_format_num(value[0])} - {_format_num(value[1])}"


def _render_verified_numbers_block(truth: _GroundTruth) -> str:
    lines = [
        f"Verified Forseti API values ({truth.ticker}):",
        f"- decision: {truth.decision}",
        f"- confidence: {_format_num(truth.confidence)}",
        f"- entry_range: {_format_range(truth.entry_range)}",
        f"- stop_loss: {_format_num(truth.stop_loss)}",
        f"- take_profit: {_format_range(truth.take_profit)}",
        f"- risk_reward: {_format_num(truth.risk_reward)}",
        f"- position_size_eur: {_format_num(truth.position_size_eur)}",
    ]
    if truth.run_id:
        lines.append(f"- run_id: {truth.run_id}")
    return "\n".join(lines)


def _render_verbatim_summary(truth: _GroundTruth) -> str:
    lines = [
        f"Verified Forseti API analysis for {truth.ticker}:",
        f"- decision: {truth.decision}",
        f"- confidence: {_format_num(truth.confidence)}",
    ]
    if truth.risk_fields_known:
        lines.extend(
            [
                f"- entry_range: {_format_range(truth.entry_range)}",
                f"- stop_loss: {_format_num(truth.stop_loss)}",
                f"- take_profit: {_format_range(truth.take_profit)}",
                f"- risk_reward: {_format_num(truth.risk_reward)}",
                f"- position_size_eur: {_format_num(truth.position_size_eur)}",
            ]
        )
    else:
        lines.append(
            "- risk_levels: risk and sizing numbers are not available in AnalysisTrace; "
            "call `analyze_ticker` for trade levels."
        )
    if truth.diagnosis_detail:
        lines.append(f"- diagnosis: {truth.diagnosis_detail}")
    if truth.reasons:
        lines.append(f"- reasons: {'; '.join(truth.reasons)}")
    if truth.warnings:
        lines.append(f"- warnings: {'; '.join(truth.warnings)}")
    if truth.run_id:
        lines.append(f"- trace_id: {truth.run_id}")
    return "\n".join(lines)


def _render_ungrounded_notice(state: Any, ticker: str | None = None) -> str:
    last_error = _state_get(state, STATE_LAST_ERROR_KEY)
    err_ticker = _normalize_ticker(last_error.get("ticker")) if isinstance(last_error, Mapping) else None
    if err_ticker and (ticker is None or ticker == err_ticker):
        return (
            f"No verified Forseti analysis is available for {err_ticker} "
            "because the API request returned an error. Use `list_universe` to check supported tickers."
        )
    target = f" for {ticker}" if ticker else " in this session"
    return (
        f"No verified Forseti analysis is available{target}. "
        "Please run `analyze_ticker` or `run_screening` via the Forseti API before citing trade decisions or risk levels."
    )


def _emit_guardrail_log(
    *,
    action: str,
    issues: list[_Issue],
    ticker: str | None,
    run_id: str | None,
) -> None:
    categories = sorted({issue.category for issue in issues})
    field_counts: dict[str, int] = {}
    for issue in issues:
        field_counts[issue.field_name] = field_counts.get(issue.field_name, 0) + 1
    logger.warning(
        "conversational_guardrail_triggered",
        extra={
            "event": "conversational_guardrail_triggered",
            "action": action,
            "categories": categories,
            "issue_count": len(issues),
            "field_counts": field_counts,
            "ticker": ticker,
            "run_id": run_id,
        },
    )


def _extract_response_text(llm_response: LlmResponse) -> str | None:
    if getattr(llm_response, "partial", False):
        return None
    get_calls = getattr(llm_response, "get_function_calls", None)
    if callable(get_calls) and get_calls():
        return None
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) or []
    if any(getattr(part, "function_call", None) is not None for part in parts):
        return None
    text = "".join(
        part.text
        for part in parts
        if isinstance(getattr(part, "text", None), str) and not getattr(part, "thought", False)
    )
    return text if text.strip() else None


def _build_text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def _clause_has_claim(clause: str) -> bool:
    if _CLAIM_HINT_RE.search(clause) is None:
        return False
    if _EXPLICIT_DECISION_PATTERN.search(clause) or _extract_decision_labels(clause):
        return True
    extracted = _extract_all_fields(clause)
    return any(extracted[field] for field in _VERIFIED_FIELDS)


def _span_occurrences(
    start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    return [(occ_s, occ_e, ticker) for occ_s, occ_e, ticker in occurrences if start <= occ_s and occ_e <= end]


def _span_tickers(start: int, end: int, occurrences: list[tuple[int, int, str]]) -> list[str]:
    return list(dict.fromkeys(ticker for occ_s, occ_e, ticker in occurrences if start <= occ_s and occ_e <= end))


def _split_spans(text: str, start: int, end: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in pattern.finditer(text, start, end):
        if match.start() > cursor:
            spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < end:
        spans.append((cursor, end))
    return spans


def _is_thousands_comma(text: str, idx: int, end: int) -> bool:
    return idx > 0 and idx + 1 < end and text[idx - 1].isdigit() and text[idx + 1].isdigit()


def _should_stop_header_delim_scan(
    text: str,
    start: int,
    m_start: int,
    m_end: int,
    stop_after_pos: int | None,
    first_claim_pos: int | None,
    counts: list[int],
) -> bool:
    if first_claim_pos is not None and m_start > first_claim_pos:
        counts[0] += 1
        if (counts[0] & (counts[0] - 1)) == 0 and _clause_has_claim(text[start:m_start]):
            return True
    if stop_after_pos is not None and m_end > stop_after_pos:
        counts[1] += 1
        return counts[1] >= 2
    return False


def _find_top_level_header_delims(
    text: str,
    start: int,
    end: int,
    stop_after_pos: int | None = None,
    first_claim_pos: int | None = None,
) -> list[tuple[int, int, str]]:
    depth = 0
    delims: list[tuple[int, int, str]] = []
    counts = [0, 0]
    for match in _TOP_LEVEL_HEADER_SCAN_RE.finditer(text, start, end):
        ch = match.group(0)
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and (ch != "," or not _is_thousands_comma(text, match.start(), end)):
            m_start, m_end = match.span()
            delims.append((m_start, m_end, ch))
            if _should_stop_header_delim_scan(
                text, start, m_start, m_end, stop_after_pos, first_claim_pos, counts
            ):
                break
    return delims


def _is_valid_header_rest(rest_stripped: str) -> bool:
    if not rest_stripped:
        return False
    return _LIST_COORD_PREFIX_RE.match(rest_stripped) is None


def _matches_strippable_header(
    prefix: str,
    kind: str,
    header_tickers: list[str],
    rest_tickers: list[str],
) -> bool:
    if not header_tickers or not rest_tickers:
        return False
    if kind in (":", "\u2014", "--"):
        return True
    stripped_prefix = prefix.lstrip()
    return (
        _COMMA_INTRO_RE.match(stripped_prefix) is not None
        or _VS_IN_PREFIX_RE.search(stripped_prefix) is not None
    )


def _first_claim_offset(text: str, start: int, end: int) -> int | None:
    sub = text[start:end]
    if _CLAIM_HINT_RE.search(sub) is None:
        return None
    positions: list[int] = []
    if (match := _EXPLICIT_DECISION_PATTERN.search(sub)) is not None:
        positions.append(start + match.start())
    for d_s, _, label in _extract_decision_spans(sub):
        if label != _IGNORED_DECISION:
            positions.append(start + d_s)
            break
    for pattern in _CLAIM_FIELD_PATTERNS:
        if (match := pattern.search(sub)) is not None:
            positions.append(start + match.start())
    return min(positions) if positions else None


def _comma_segment_bounds(
    commas: list[int],
    span_s: int,
    span_e: int,
    occ_s: int,
    occ_e: int,
) -> tuple[int, int]:
    seg_s = span_s
    seg_e = span_e
    for comma_idx in commas:
        if comma_idx < occ_s:
            seg_s = comma_idx + 1
        elif comma_idx >= occ_e:
            seg_e = comma_idx
            break
    return (seg_s, seg_e)


def _last_claim_end(sub: str) -> int | None:
    ends: list[int] = []
    for match in _EXPLICIT_DECISION_PATTERN.finditer(sub):
        ends.append(match.end())
    for _, d_e, label in _extract_decision_spans(sub):
        if label != _IGNORED_DECISION:
            ends.append(d_e)
    for pattern in _CLAIM_FIELD_PATTERNS:
        for match in pattern.finditer(sub):
            ends.append(match.end())
    return max(ends) if ends else None


def _has_direct_for_ticker(
    text: str,
    span_s: int,
    span_e: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    commas = _find_top_level_commas(text, span_s, span_e)
    for occ_s, occ_e, _ in occurrences:
        if not (span_s <= occ_s and occ_e <= span_e):
            continue
        seg_s, _ = _comma_segment_bounds(commas, span_s, span_e, occ_s, occ_e)
        before = text[seg_s:occ_s]
        for_match = _FOR_ATTR_RE.search(before)
        if for_match is None or _FOR_NON_ATTR_RE.search(before) is not None:
            continue
        claim_end = _last_claim_end(before[:for_match.start()])
        if claim_end is not None and _DIRECT_FOR_GAP_RE.fullmatch(before[claim_end:for_match.start()]) is not None:
            return True
    return False


def _is_appositive_segment(
    text: str,
    seg_s: int,
    comma_1: int,
    comma_2: int,
    after_end: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    lead_occs = [(occ_s, occ_e) for occ_s, occ_e, _ in occurrences if seg_s <= occ_s and occ_e <= comma_1]
    if len(lead_occs) != 1:
        return False
    lead_occ_s, lead_occ_e = lead_occs[0]
    if (
        text[seg_s:lead_occ_s].strip(_LEAD_PUNCT_CHARS)
        or text[lead_occ_e:comma_1].strip(" \t\r\n*_`\"')]")
        or _clause_has_claim(text[seg_s:comma_1])
    ):
        return False
    app_text = text[comma_1 + 1:comma_2].strip()
    if (
        not app_text
        or _span_tickers(comma_1 + 1, comma_2, occurrences)
        or _clause_has_claim(app_text)
        or _LIST_COORD_PREFIX_RE.match(app_text) is not None
        or _APPOSITIVE_BLOCK_RE.search(" ".join(app_text.split())) is not None
    ):
        return False
    return _APPOSITIVE_AFTER_RE.match(text[comma_2 + 1:after_end].lstrip(" \t\r\n*_`")) is not None


def _comma_continues_body(before_comma: str, after_comma: str) -> bool:
    if _clause_has_claim(before_comma) and _METRIC_FIELD_START_RE.match(after_comma) is not None:
        return True
    if _FOR_TICKER_CLAUSE_RE.match(before_comma.strip(" \t\r\n*_`")) is None:
        return False
    return (
        _METRIC_FIELD_START_RE.match(after_comma) is not None
        or _DECISION_FIELD_START_RE.match(after_comma) is not None
    )


def _first_body_clause_span(
    text: str,
    rest_start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> tuple[int, int]:
    c_s, c_e = _split_coordinator_spans(text, rest_start, end, occurrences)[0]
    commas = _find_top_level_commas(text, c_s, c_e)
    idx = 0
    while idx < len(commas):
        comma_idx = commas[idx]
        if idx == 0 and idx + 1 < len(commas) and _is_appositive_segment(
            text, c_s, comma_idx, commas[idx + 1], c_e, occurrences
        ):
            idx += 2
            continue
        after_comma = text[comma_idx + 1:c_e].lstrip()
        before_comma = text[c_s:comma_idx].strip()
        if not _comma_continues_body(before_comma, after_comma):
            return (c_s, comma_idx)
        idx += 1
    return (c_s, c_e)


def _is_valid_uncomma_subject(
    text: str,
    sub_s: int,
    claim_pos: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    span_occs = [(occ_s, occ_e) for occ_s, occ_e, _ in occurrences if sub_s <= occ_s and occ_e <= claim_pos]
    if not span_occs:
        return False
    pre_raw = text[sub_s:span_occs[0][0]].lstrip(_LEAD_PUNCT_CHARS)
    is_target_prep = _TARGET_PREP_LEAD_RE.match(pre_raw) is not None
    if pre_raw.strip(_LEAD_PUNCT_CHARS) and not is_target_prep:
        return False
    between = text[span_occs[-1][1]:claim_pos]
    if is_target_prep:
        post_lead = between.strip(" \t\r\n:*_`")
        return not post_lead or _DECISION_LEAD_RE.match(post_lead) is not None
    return _UNCOMMA_HYPHEN_RE.match(between) is None and _IMPERSONAL_SUBJECT_RE.search(between) is None


def _has_prep_lead_before_comma(
    text: str,
    fc_s: int,
    last_comma: int,
    claim_pos: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    first_occ_s = min((occ_s for occ_s, occ_e, _ in occurrences if fc_s <= occ_s and occ_e <= last_comma), default=None)
    if (
        first_occ_s is None
        or _TARGET_PREP_LEAD_RE.match(text[fc_s:first_occ_s].lstrip(_LEAD_PUNCT_CHARS)) is None
        or _IMPERSONAL_SUBJECT_RE.search(text[fc_s:last_comma]) is not None
    ):
        return False
    post_lead = text[last_comma + 1:claim_pos].strip()
    return not post_lead or _DECISION_LEAD_RE.match(post_lead) is not None


def _has_subject_ticker_before_claim(
    text: str,
    fc_s: int,
    claim_pos: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    commas = _find_top_level_commas(text, fc_s, claim_pos)
    if not commas:
        return _is_valid_uncomma_subject(text, fc_s, claim_pos, occurrences)
    if len(commas) == 2 and _is_appositive_segment(text, fc_s, commas[0], commas[1], claim_pos, occurrences):
        return _IMPERSONAL_SUBJECT_RE.search(text[commas[1] + 1:claim_pos]) is None
    last_comma = commas[-1]
    if _span_tickers(last_comma + 1, claim_pos, occurrences):
        return _is_valid_uncomma_subject(text, last_comma + 1, claim_pos, occurrences)
    return _has_prep_lead_before_comma(text, fc_s, last_comma, claim_pos, occurrences)


def _rest_has_attributed_first_clause(
    text: str,
    rest_start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    fc_s, fc_e = _first_body_clause_span(text, rest_start, end, occurrences)
    if not _span_tickers(fc_s, fc_e, occurrences):
        return False
    claim_pos = _first_claim_offset(text, fc_s, fc_e)
    if claim_pos is None:
        return False
    if _span_tickers(fc_s, claim_pos, occurrences):
        return _has_subject_ticker_before_claim(text, fc_s, claim_pos, occurrences)
    lead = text[fc_s:claim_pos].strip(_LEAD_PUNCT_CHARS)
    if lead:
        return False
    return _has_direct_for_ticker(text, fc_s, fc_e, occurrences)


def _allows_hard_delim_sub_item(
    text: str,
    rest_start: int,
    end: int,
    delims: list[tuple[int, int, str]],
    idx: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    if idx + 1 >= len(delims):
        return False
    next_s, next_e, next_kind = delims[idx + 1]
    if next_kind in (":", "\u2014", "--"):
        body = text[next_e:end].lstrip(" \t\r\n*_`")
        return _clause_has_claim(text[next_e:end]) and _COLON_SUBLABEL_BODY_START_RE.match(body) is not None
    if next_kind == "," and idx + 2 < len(delims):
        return _is_appositive_segment(text, rest_start, next_s, delims[idx + 2][0], end, occurrences)
    return False


def _first_segment_is_bare_ticker_item(
    text: str,
    rest_start: int,
    end: int,
    delims: list[tuple[int, int, str]],
    idx: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    seg_e = delims[idx + 1][0] if idx + 1 < len(delims) else end
    if not _span_tickers(rest_start, seg_e, occurrences) or _clause_has_claim(text[rest_start:seg_e]):
        return False
    first_occ_s = min((occ_s for occ_s, occ_e, _ in occurrences if rest_start <= occ_s and occ_e <= seg_e), default=seg_e)
    if _TARGET_PREP_LEAD_RE.match(text[rest_start:first_occ_s].lstrip(_LEAD_PUNCT_CHARS)) is not None:
        return False
    if delims[idx][2] == ",":
        return True
    return not _allows_hard_delim_sub_item(text, rest_start, end, delims, idx, occurrences)


def _is_pre_claim_lead_sector(
    text: str,
    rest_start: int,
    end: int,
    first_claim_pos: int | None,
) -> bool:
    if first_claim_pos is None or first_claim_pos <= rest_start:
        return False
    rel_claim = first_claim_pos - rest_start
    sub = text[rest_start:end]
    for match in _COLLECTIVE_ANAPHORA_RE.finditer(sub):
        if match.start() >= rel_claim or _COLL_LEAD_VERB_RE.match(match.group(0)) is None:
            return False
    return True


def _span_attributed_tickers(
    text: str,
    start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
    *,
    require_decision_or_core: bool = False,
) -> set[str]:
    attributed: set[str] = set()
    for coord_s, coord_e in _split_coordinator_spans(text, start, end, occurrences):
        for seg_s, seg_e in _split_comma_spans(text, coord_s, coord_e, occurrences):
            seg_tickers = _span_tickers(seg_s, seg_e, occurrences)
            if len(seg_tickers) == 1:
                seg_text = text[seg_s:seg_e]
                has_claim = (
                    _has_decision_or_core_risk(seg_text)
                    if require_decision_or_core
                    else _clause_has_claim(seg_text)
                )
                if has_claim:
                    attributed.add(seg_tickers[0])
    return attributed


def _collect_other_span_attributed(
    text: str,
    raw_spans: list[tuple[int, int]],
    cur_idx: int,
    occurrences: list[tuple[int, int, str]],
) -> set[str]:
    attributed: set[str] = set()
    for idx, (rs, re_pos) in enumerate(raw_spans):
        if idx == cur_idx:
            continue
        s_pos, e_pos = _strip_comparison_header_span(text, rs, re_pos, occurrences)
        attributed.update(
            _span_attributed_tickers(text, s_pos, e_pos, occurrences, require_decision_or_core=True)
        )
    return attributed


def _has_collective_extension(
    text: str,
    rest_start: int,
    end: int,
    header_tickers: list[str],
    occurrences: list[tuple[int, int, str]],
    other_span_context: tuple[list[tuple[int, int]], int] | None = None,
) -> bool:
    if not _COLLECTIVE_ANAPHORA_RE.search(text[rest_start:end]):
        return False
    attributed = _span_attributed_tickers(text, rest_start, end, occurrences)
    if set(header_tickers).issubset(attributed):
        return False
    if _is_pre_claim_lead_sector(text, rest_start, end, _first_claim_offset(text, rest_start, end)):
        if other_span_context is not None:
            raw_spans, cur_idx = other_span_context
            full_attributed = (
                _span_attributed_tickers(text, rest_start, end, occurrences, require_decision_or_core=True)
                | _collect_other_span_attributed(text, raw_spans, cur_idx, occurrences)
            )
            return not set(header_tickers).issubset(full_attributed)
    return True


def _is_empty_comma_run(
    text: str,
    delims: list[tuple[int, int, str]],
    idx: int,
    d_end: int,
    kind: str,
) -> bool:
    return (
        kind == ","
        and idx + 1 < len(delims)
        and delims[idx + 1][2] == ","
        and not text[d_end:delims[idx + 1][0]].strip()
    )


def _is_header_delim_strippable(
    text: str,
    start: int,
    end: int,
    delims: list[tuple[int, int, str]],
    idx: int,
    occurrences: list[tuple[int, int, str]],
    other_span_context: tuple[list[tuple[int, int]], int] | None = None,
) -> int | None:
    d_start, d_end, kind = delims[idx]
    rest_stripped = text[d_end:end].lstrip()
    if not _is_valid_header_rest(rest_stripped):
        return None
    rest_start = end - len(rest_stripped)
    prefix = text[start:d_start]
    header_tickers = _span_tickers(start, d_start, occurrences)
    rest_tickers = _span_tickers(rest_start, end, occurrences)
    if not _matches_strippable_header(prefix, kind, header_tickers, rest_tickers):
        return None
    if _first_segment_is_bare_ticker_item(text, rest_start, end, delims, idx, occurrences):
        return None
    if _has_collective_extension(
        text, rest_start, end, header_tickers, occurrences, other_span_context=other_span_context
    ):
        return None
    return rest_start if _rest_has_attributed_first_clause(text, rest_start, end, occurrences) else None


def _strip_comparison_header_span(
    text: str,
    start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
    other_span_context: tuple[list[tuple[int, int]], int] | None = None,
) -> tuple[int, int]:
    span_occs = _span_occurrences(start, end, occurrences)
    if len(span_occs) <= 1:
        return (start, end)
    first_claim_pos = _first_claim_offset(text, start, end)
    delims = _find_top_level_header_delims(
        text,
        start,
        end,
        stop_after_pos=span_occs[-1][0],
        first_claim_pos=first_claim_pos,
    )
    if not delims:
        return (start, end)
    best_rest_start = start
    for idx, (d_start, d_end, kind) in enumerate(delims):
        if first_claim_pos is not None and d_start > first_claim_pos and _clause_has_claim(text[start:d_start]):
            break
        if _is_empty_comma_run(text, delims, idx, d_end, kind):
            continue
        rest_start = _is_header_delim_strippable(
            text, start, end, delims, idx, occurrences, other_span_context=other_span_context
        )
        if rest_start is not None:
            best_rest_start = rest_start
    return (best_rest_start, end)


def _span_has_predicate_words(
    text: str,
    span_s: int,
    span_e: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    ticker_ranges = [
        (occ_s - span_s, occ_e - span_s)
        for occ_s, occ_e, _ in occurrences
        if span_s <= occ_s and occ_e <= span_e
    ]
    for match in re.finditer(r"[A-Za-z0-9_]+", text[span_s:span_e]):
        m_s, m_e = match.span()
        if any(t_s <= m_s and m_e <= t_e for t_s, t_e in ticker_ranges):
            continue
        if _CONJ_WORD_RE.match(match.group(0)) is None:
            return True
    return False


def _pop_matching_bracket(
    out: list[str],
    stack_out: list[int],
    stack_exp: list[str],
    stack_pos: list[int],
    expected_counts: dict[str, int],
    close_ch: str,
) -> None:
    while stack_exp:
        open_idx = stack_out.pop()
        pop_expected = stack_exp.pop()
        stack_pos.pop()
        expected_counts[pop_expected] -= 1
        if pop_expected == close_ch:
            del out[open_idx:]
            out.append(" ")
            return


def _strip_unclosed_brackets(
    out: list[str],
    stack_out: list[int],
    stack_pos: list[int],
    strip_unclosed_after: int,
) -> None:
    if strip_unclosed_after < 0:
        return
    for open_idx, src_pos in zip(stack_out, stack_pos):
        if src_pos >= strip_unclosed_after:
            del out[open_idx:]
            return


def _strip_balanced_delimiters(text: str, *, strip_unclosed_after: int = -1) -> str:
    if "(" not in text and "[" not in text:
        return text
    out: list[str] = []
    stack_out: list[int] = []
    stack_exp: list[str] = []
    stack_pos: list[int] = []
    expected_counts: dict[str, int] = {")": 0, "]": 0}
    cursor = 0
    for match in _BRACKET_SCAN_RE.finditer(text):
        pos = match.start()
        if pos > cursor:
            out.append(text[cursor:pos])
        ch = match.group(0)
        if ch in _BRACKET_PAIRS:
            expected = _BRACKET_PAIRS[ch]
            stack_out.append(len(out))
            stack_exp.append(expected)
            stack_pos.append(pos)
            expected_counts[expected] += 1
            out.append(ch)
        elif expected_counts.get(ch, 0) > 0:
            _pop_matching_bracket(out, stack_out, stack_exp, stack_pos, expected_counts, ch)
        else:
            out.append(ch)
        cursor = pos + 1
    out.append(text[cursor:])
    _strip_unclosed_brackets(out, stack_out, stack_pos, strip_unclosed_after)
    return "".join(out)


def _strip_paired_dashes(text: str) -> str:
    if _CLAIM_HINT_RE.search(text) is None:
        return _TARGET_PAIRED_DASH_RE.sub(" ", text)

    def _replace_if_no_claim(match: re.Match[str]) -> str:
        return match.group(0) if _clause_has_claim(match.group(0)) else " "

    return _TARGET_PAIRED_DASH_RE.sub(_replace_if_no_claim, text)


def _strip_dash_modifier(text: str) -> str:
    if "\u2014" not in text and "--" not in text:
        return text
    cleaned = _strip_paired_dashes(text)
    dash_match = _TARGET_MOD_DASH_RE.search(cleaned)
    if dash_match is None:
        return cleaned
    is_em_dash = dash_match.group(0).startswith("\u2014")
    has_dash_lead = dash_match.start() == 0 or cleaned[dash_match.start() - 1].isspace()
    if (is_em_dash or has_dash_lead) and not _clause_has_claim(dash_match.group(0)):
        return cleaned[:dash_match.start()].rstrip()
    return cleaned


def _skip_ws_md(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n*_`":
        pos += 1
    return pos


def _next_non_thousands_comma(text: str, start: int) -> int:
    idx = text.find(",", start)
    while idx != -1 and _is_thousands_comma(text, idx, len(text)):
        idx = text.find(",", idx + 1)
    return idx


def _is_nonfinite_participle_phrase(frag: str) -> bool:
    stripped = frag.strip(" \t\r\n.,;:)]*_`")
    match = _ING_HEAD_RE.match(stripped)
    if match is None or match.group(1).lower() in _NONFINITE_ING_EXCEPTIONS:
        return False
    return _FINITE_AUX_RE.search(stripped) is None


def _is_hyphenated_pp_mod(low: str) -> bool:
    suffix = low.rsplit("-", 1)[1]
    return (
        _is_unambiguous_ed_pred_adj(suffix)
        or suffix in _PRE_PARTICIPLE_ING_MODS
        or suffix in _HYPHEN_MOD_SUFFIXES
        or suffix in _PP_MOD_WORD_SET
    )


def _is_pp_modifier_word(word: str) -> bool:
    low = word.lower()
    if low in _DET_WORD_SET or low in _PP_MOD_WORD_SET:
        return True
    if "-" in low and _is_hyphenated_pp_mod(low):
        return True
    if _is_ly_adv(word):
        return True
    if low in _NON_PREDICATIVE_ADJ_NOUNS or low.endswith(_NON_ADJ_SUFFIX_EXCLUSIONS):
        return False
    return _ADJ_SUFFIX_RE.match(low) is not None


def _is_noun_only_s(word: str) -> bool:
    low = word.lower()
    if len(low) < 3 or not low.endswith("s"):
        return True
    if low in _DET_WORD_SET or low in _PREP_WORD_SET or low in _PP_MOD_WORD_SET or low in _PLURAL_NOUN_ONLY_WORDS:
        return True
    if low.endswith(("ss", "us", "is", "as", "os")) or (word[:-1].isupper() and len(word) >= 2):
        return True
    if len(low) >= 7 and low.endswith("ings") and low not in _SHORT_ING_VERBS:
        return True
    return _NOUN_ONLY_S_SUFFIX_RE.match(low) is not None


def _is_ly_noun_shape(low: str) -> bool:
    if low in _LY_NOUN_EXCEPTIONS or low.endswith("opoly"):
        return True
    return len(low) == 5 and low.endswith(("ally", "elly", "olly"))


def _is_ly_adv(word: str) -> bool:
    low = word.lower()
    return low.endswith("ly") and len(low) >= 5 and not _is_ly_noun_shape(low)


def _is_prep_at(words: list[str], pos: int) -> bool:
    if pos >= len(words):
        return False
    low = words[pos].lower()
    if low in _PREP_WORD_SET:
        return True
    return pos + 1 < len(words) and (low, words[pos + 1].lower()) in _MULTIWORD_PREPS


def _is_comp_adj_word(word: str) -> bool:
    low = word.lower()
    if low in _EXPLICIT_COMP_ADJS:
        return True
    if word.isupper() or len(low) < 5 or not low.endswith("er"):
        return False
    if (
        low in _NON_COMP_ER_WORDS
        or low in _PREP_WORD_SET
        or low in _DET_WORD_SET
        or low in _ADVERBIAL_NO_OBJ_SET
    ):
        return False
    return not low.endswith(_NON_COMP_ER_SUFFIXES)


def _is_comp_adv_modifier(words: list[str], idx: int) -> bool:
    if idx + 2 >= len(words):
        return False
    if not _is_ly_adv(words[idx + 1]):
        return False
    return _is_comp_adj_word(words[idx + 2])


def _has_3sg_verb_morphology(low: str) -> bool:
    return low not in _MORPH_3SG_NOUN_EXCEPTIONS and _MORPH_3SG_VERB_RE.match(low) is not None


def _is_unambiguous_3sg_only_verb(low: str) -> bool:
    return (
        low in _UNAMBIGUOUS_3SG_VERBS
        or _VERB_PREFIX_RE.match(low) is not None
        or _has_3sg_verb_morphology(low)
    )


def _is_known_3sg_verb(low: str) -> bool:
    return low in _KNOWN_3SG_END_VERBS or _is_unambiguous_3sg_only_verb(low)


def _is_ing_participle(word_low: str) -> bool:
    if word_low in _PREP_WORD_SET or word_low in _ING_PREP_WORDS or word_low == "ongoing":
        return False
    return (
        word_low.endswith("ing")
        and len(word_low) >= 6
        and word_low[:-3] not in _NONFINITE_ING_EXCEPTIONS
    )


def _is_pure_ly_adv(word: str) -> bool:
    return _is_ly_adv(word) and word.lower() not in _PREDICATIVE_LY_ADJS


def _has_predicative_adj_suffix(adj_low: str) -> bool:
    if adj_low.endswith("ed") or _PREDICATIVE_ADJ_SUFFIX_RE.match(adj_low) is not None:
        return True
    return (
        len(adj_low) >= 6
        and not adj_low.endswith("ment")
        and adj_low.endswith(("ic", "ant", "ent", "ary", "ory"))
    )


def _is_predicative_adj_word(adj_word: str, *, allow_freq_ly: bool = False) -> bool:
    adj_low = adj_word.lower()
    if (
        adj_word.isupper()
        or adj_low in _NON_PREDICATIVE_ADJ_NOUNS
        or adj_low.endswith(_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES)
        or adj_low in _PRE_ADJ_ADVS
    ):
        return False
    if (
        adj_low in (
            _PP_MOD_WORD_SET | _PASSIVE_PARTICIPLE_ADJS | _NON_COMP_WITH_ADJS
            | _BLOCKED_PP_SUBJ_ADJS | _PREDICATIVE_ING_ADJS
        )
        or _is_comp_adj_word(adj_word)
    ):
        return True
    if adj_low in _PURE_PREDICATIVE_LY_ADJS or (allow_freq_ly and adj_low in _FREQ_LY_WORDS):
        return True
    return _has_predicative_adj_suffix(adj_low)


def _is_more_less_before_adj(words: list[str], pos: int) -> bool:
    return (
        pos + 1 < len(words)
        and words[pos].lower() in {"more", "less"}
        and _is_predicative_adj_word(words[pos + 1])
    )


def _is_pre_adj_step_word(word: str) -> bool:
    low = word.lower()
    if low in _PRE_ADJ_CHAIN_MODS or low in _EQUATIVE_PRE_MODS or low in {"likely", "unlikely"}:
        return True
    return _is_pure_ly_adv(word)


def _skip_pre_adj_advs(words: list[str], start: int, *, cur_prep: str = "") -> int:
    limit = min(len(words), start + 5)
    last_target: int | None = None
    seen_equiv_only = False
    allow_freq = cur_prep in _MOD_PREP_SET
    for pos in range(start, limit):
        if _is_equative_as_adj(words, pos, cur_prep=cur_prep):
            return pos
        if not seen_equiv_only and pos > start and _is_predicative_adj_word(words[pos], allow_freq_ly=allow_freq):
            last_target = pos
        if not _is_pre_adj_step_word(words[pos]):
            break
        if words[pos].lower() in _EQUATIVE_PRE_MODS:
            seen_equiv_only = True
    return last_target if last_target is not None else start


def _is_equative_as_adj(words: list[str], adj_idx: int, *, cur_prep: str) -> bool:
    if not (
        adj_idx + 2 < len(words)
        and words[adj_idx].lower() == "as"
        and words[adj_idx + 2].lower() == "as"
        and _is_predicative_adj_word(words[adj_idx + 1], allow_freq_ly=cur_prep in _MOD_PREP_SET)
    ):
        return False
    if (
        cur_prep not in _MOD_PREP_SET
        and adj_idx + 3 < len(words)
        and words[adj_idx + 3][0].isdigit()
        and _TEMPORAL_PP_RE.match(words[adj_idx + 3]) is None
    ):
        return False
    return True


def _is_than_comp_adj(
    words: list[str],
    idx: int,
    adj_idx: int,
    adj_word: str,
    *,
    cur_prep: str,
) -> bool:
    return (
        _is_comp_adj_word(adj_word)
        or adj_word.lower() == "different"
        or (
            adj_idx > idx + 1
            and words[adj_idx - 1].lower() in {"more", "less"}
            and _is_predicative_adj_word(adj_word, allow_freq_ly=cur_prep in _MOD_PREP_SET)
        )
    )


def _skip_coord_pre_adj_advs(words: list[str], start: int) -> int:
    pos = start
    limit = min(len(words) - 1, start + 6)
    while pos < limit and (
        _is_pure_ly_adv(words[pos]) or words[pos].lower() in _PRE_ADJ_CHAIN_MODS
    ):
        nxt = words[pos + 1]
        if (
            _is_pure_ly_adv(nxt)
            or nxt.lower() in _PRE_ADJ_CHAIN_MODS
            or _is_predicative_adj_word(nxt)
            or _is_ing_participle(nxt.lower())
        ):
            pos += 1
        else:
            break
    return pos


def _is_no_obj_tail_after(words: list[str], adv_idx: int) -> bool:
    if adv_idx + 1 >= len(words):
        return True
    tail_low = words[adv_idx + 1].lower()
    return (
        tail_low in (_ADVERBIAL_NO_OBJ_SET | _TRAILING_DISCOURSE_WORDS | {"and", "or", "nor", "but"})
        or _is_prep_at(words, adv_idx + 1)
        or _is_pure_ly_adv(words[adv_idx + 1])
    )


def _is_trailing_no_obj_boundary(words: list[str], adj_idx: int) -> bool:
    if adj_idx + 1 >= len(words):
        return True
    after = words[adj_idx + 1]
    after_low = after.lower()
    if after_low in (_ADVERBIAL_NO_OBJ_SET | _TRAILING_DISCOURSE_WORDS) or _is_prep_at(words, adj_idx + 1):
        return True
    if adj_idx + 2 < len(words) and (after_low, words[adj_idx + 2].lower()) in _TRAILING_ADVERBIAL_PAIRS:
        return True
    if _is_pure_ly_adv(after) or after_low == "enough":
        return _is_no_obj_tail_after(words, adj_idx + 1)
    return False


def _has_coord_degree_adj_no_obj(words: list[str], coord_idx: int) -> bool:
    coord_low = words[coord_idx].lower()
    if coord_low in {"no", "any", "this", "that"}:
        return _is_degree_det_before_pred_adj(words, coord_idx - 1, coord_low, coordinated=True)
    tail_low = words[coord_idx + 1].lower()
    if coord_low in {"all", "both"} and (
        tail_low in _PRE_ADJ_CHAIN_MODS or _is_pure_ly_adv(words[coord_idx + 1])
    ):
        adj2_idx = _skip_coord_pre_adj_advs(words, coord_idx + 1)
    else:
        return False
    if adj2_idx >= len(words) or not _is_predicative_adj_word(words[adj2_idx]):
        return False
    return _is_trailing_no_obj_boundary(words, adj2_idx) or (
        adj2_idx + 1 < len(words)
        and words[adj2_idx + 1].lower() in {"and", "or", "nor", "than", "but"}
    )


def _has_coord_adj_noun_obj(words: list[str], adj_idx: int) -> bool:
    if adj_idx + 3 >= len(words):
        return False
    coord_idx = _skip_coord_pre_adj_advs(words, adj_idx + 2)
    if coord_idx + 1 >= len(words):
        return False
    coord_word = words[coord_idx]
    if _is_pure_ly_adv(coord_word) or coord_word.lower() in {"this", "that"}:
        return False
    if not (
        _is_predicative_adj_word(coord_word)
        or _is_pp_adj_mod(coord_word)
        or _is_ing_participle(coord_word.lower())
    ):
        return False
    if _has_coord_degree_adj_no_obj(words, coord_idx):
        return False
    tail_low = words[coord_idx + 1].lower()
    return (
        tail_low not in {"and", "or", "nor", "than", "but"}
        and not _is_trailing_no_obj_boundary(words, coord_idx)
    )


def _is_trailing_pred_adj_boundary(
    words: list[str],
    idx: int,
    adj_idx: int,
    adj_word: str,
    *,
    cur_prep: str,
) -> bool:
    after_low = words[adj_idx + 1].lower()
    if after_low == "than":
        return _is_than_comp_adj(words, idx, adj_idx, adj_word, cur_prep=cur_prep)
    if after_low in {"and", "or", "nor", "but"}:
        return not _has_coord_adj_noun_obj(words, adj_idx)
    return _is_trailing_no_obj_boundary(words, adj_idx)


def _is_trailing_predicative_adj(words: list[str], idx: int, *, cur_prep: str = "") -> bool:
    adj_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    if adj_idx >= len(words):
        return False
    if _is_equative_as_adj(words, adj_idx, cur_prep=cur_prep):
        return True
    if _is_prep_at(words, adj_idx) and not (
        words[idx].lower() in _COPULAR_3SG_VERBS and words[adj_idx].lower() in _PREDICATIVE_ING_ADJS
    ):
        return False
    adj_word = words[adj_idx]
    if adj_idx + 1 < len(words) and not _is_trailing_pred_adj_boundary(
        words, idx, adj_idx, adj_word, cur_prep=cur_prep
    ):
        return False
    return _is_predicative_adj_word(adj_word, allow_freq_ly=cur_prep in _MOD_PREP_SET)


def _is_ing_gerund_noun(low: str, words: list[str], target_idx: int) -> bool:
    return (
        low not in _GERUND_TAKING_3SG_VERBS
        or target_idx + 1 >= len(words)
        or words[target_idx + 1].lower() in ({"and", "or", "nor"} | _ADVERBIAL_NO_OBJ_SET)
        or _is_prep_at(words, target_idx + 1)
        or _is_ly_adv(words[target_idx + 1])
    )


def _pp_stays_complement_low(words: list[str], idx: int, cur_prep: str) -> str:
    comp_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    if comp_idx >= len(words):
        return ""
    low = words[comp_idx].lower()
    if low in {"no", "any", "this", "that"} and comp_idx + 1 < len(words):
        comp_idx = _skip_degree_advs(words, comp_idx + 1, allow_longer=(low == "no"))
        if low == "no" and words[comp_idx].lower() == "longer" and comp_idx + 1 < len(words):
            comp_idx = _skip_pre_adj_advs(words, comp_idx + 1, cur_prep=cur_prep)
        low = words[comp_idx].lower()
    if low == "as" and comp_idx + 1 < len(words):
        return words[comp_idx + 1].lower()
    return low


def _is_stance_plural_subject_noun(prev_low: str) -> bool:
    if prev_low in _PLURAL_NOUN_ONLY_WORDS:
        return True
    if len(prev_low) >= 7 and prev_low.endswith("ings") and prev_low not in _SHORT_ING_VERBS:
        return True
    return _NOUN_ONLY_S_SUFFIX_RE.match(prev_low) is not None


def _is_stays_adjunct_homograph(
    words: list[str],
    idx: int,
    prev_low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if prev_low not in _STAY_NOUN_ADJUNCTS or idx - prep_idx == 2:
        return True
    comp_low = _pp_stays_complement_low(words, idx, cur_prep)
    return comp_low in _LEGAL_STAY_FULL_COMPLEMENTS


def _is_stays_pp_homograph(
    words: list[str],
    idx: int,
    prev: str,
    prev_low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if _is_temporal_or_region_pp_at(words, idx, prep_idx):
        return False
    if prev_low in _STAY_MODIFIER_WORDS:
        return _is_stays_adjunct_homograph(words, idx, prev_low, cur_prep, prep_idx)
    if prev_low in _NON_PREDICATIVE_ADJ_NOUNS or prev_low.endswith(_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES):
        return False
    comp_low = _pp_stays_complement_low(words, idx, cur_prep)
    if prev_low in _LEGAL_STAY_NOUNS:
        return comp_low in _LEGAL_STAY_FULL_COMPLEMENTS
    if comp_low in _LEGAL_STAY_STATUS_COMPLEMENTS and not _is_turns_subject_noun(prev_low):
        return True
    if (
        idx - prep_idx == 2
        and not _is_turns_subject_noun(prev_low)
        and (_is_pp_adj_mod(prev) or _is_ing_participle(prev_low))
    ):
        return True
    return _is_unambiguous_pred_adj(prev)


def _is_turns_subject_noun(prev_low: str) -> bool:
    if (
        prev_low in _TURNS_BARE_SUBJECT_NOUNS
        or prev_low in _UPPER_MASS_METRIC_NOUNS
        or prev_low in _TURNS_ALLOWED_ING_SUBJECTS
        or _is_stance_plural_subject_noun(prev_low)
    ):
        return True
    if prev_low in _TURNS_MORPH_EXCLUSIONS:
        return False
    return _TURNS_NOUN_MORPH_RE.match(prev_low) is not None


def _is_turns_noun_homograph(words: list[str], idx: int, prep_idx: int) -> bool:
    prev = words[idx - 1]
    prev_low = prev.lower()
    if _TEMPORAL_PP_RE.match(prev) is not None or _is_region_pp_span(words, idx, prep_idx):
        return False
    return not _is_turns_subject_noun(prev_low)


def _is_pp_noun_homograph_for_stance(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep == "" or low not in _STANCE_COPULAR_VERBS or idx < 1:
        return False
    if prep_idx + 1 < idx and words[prep_idx + 1].lower() in {"a", "an", "this", "that", "one"}:
        return False
    prev = words[idx - 1]
    prev_low = prev.lower()
    if _is_stance_plural_subject_noun(prev_low):
        return False
    if low == "stays":
        return _is_stays_pp_homograph(words, idx, prev, prev_low, cur_prep, prep_idx)
    if prev_low in _NON_PREDICATIVE_ADJ_NOUNS or prev_low.endswith(_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES):
        return False
    if cur_prep not in _MOD_PREP_SET:
        return False
    if low == "turns":
        return _is_turns_noun_homograph(words, idx, prep_idx)
    return low == "looks" and prev_low in _LOOKS_MODIFIER_WORDS


def _is_copular_3sg_exempt(low: str, target_low: str) -> bool:
    if low in _UNAMBIGUOUS_COPULAR_VERBS:
        return True
    if low in _COPULAR_3SG_VERBS and _is_comp_adj_word(target_low):
        return True
    if low == "holds":
        return target_low in _HOLD_COPULAR_COMPLEMENTS
    if low in _STANCE_COPULAR_VERBS:
        return target_low not in _STANCE_BLOCKED_COMPLEMENTS and (
            not target_low.endswith("ed") or target_low in _STANCE_COPULAR_ED_COMPLEMENTS
        )
    return False


def _is_pp_adj_mod(word: str) -> bool:
    if word.isupper() or _TEMPORAL_PP_RE.match(word) is not None:
        return False
    low = word.lower()
    if low in _PRE_ADJ_ADVS:
        return False
    return (
        _is_pp_modifier_word(word)
        or low in _PRE_NOMINAL_PARTICIPLE_ADJS
        or _has_predicative_adj_suffix(low)
    )


def _is_pp_comp_adj_verb(
    words: list[str],
    idx: int,
    low: str,
    target_low: str,
    *,
    cur_prep: str,
    prep_idx: int = 0,
) -> bool:
    if not _is_comp_adj_word(target_low) or idx < 1:
        return False
    if cur_prep in _MOD_PREP_SET:
        return low in _KNOWN_3SG_END_VERBS and _has_mod_prep_plural_subj(words, idx, prep_idx)
    if cur_prep in _TEMPORAL_NOUN_OBJECT_PREPS:
        return False
    if low in _KNOWN_3SG_END_VERBS or low == "gains":
        return _is_temporal_or_region_pp_at(words, idx, prep_idx)
    return False


def _is_ing_gerund_target(low: str, words: list[str], target_idx: int, target_low: str) -> bool:
    if _is_prep_at(words, target_idx) or not _is_ing_participle(target_low):
        return False
    return not (low in _COPULAR_3SG_VERBS and target_low in _PREDICATIVE_ING_ADJS)


def _is_with_plural_homograph_noun(
    words: list[str],
    idx: int,
    low: str,
    *,
    cur_prep: str = "",
    prep_idx: int = 0,
) -> bool:
    if _is_unambiguous_3sg_only_verb(low):
        return False
    target_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    if target_idx >= len(words):
        return False
    target_low = words[target_idx].lower()
    if _is_ing_gerund_target(low, words, target_idx, target_low):
        return _is_ing_gerund_noun(low, words, target_idx)
    is_copular = (
        not _is_pp_noun_homograph_for_stance(words, idx, low, cur_prep, prep_idx)
        and _is_copular_3sg_exempt(low, target_low)
    )
    if is_copular or _is_pp_comp_adj_verb(
        words, idx, low, target_low, cur_prep=cur_prep, prep_idx=prep_idx
    ):
        return False
    return _is_trailing_predicative_adj(words, idx, cur_prep=cur_prep)


def _next_blocks_unknown_3sg(
    words: list[str],
    idx: int,
    next_low: str,
    *,
    cur_prep: str = "",
) -> bool:
    if (
        words[idx].lower() in _COPULAR_3SG_VERBS
        and next_low in _PREDICATIVE_ING_ADJS
        and _is_trailing_predicative_adj(words, idx, cur_prep=cur_prep)
    ):
        return False
    if _is_prep_at(words, idx + 1) or next_low in (_ADVERBIAL_NO_OBJ_SET | _TRAILING_NOUN_HEADS):
        return True
    return _is_ing_participle(next_low)


def _is_region_pp_word(word: str) -> bool:
    low = word.lower()
    if word.isupper():
        return low in _UPPER_REGIONS
    return word.istitle() and low in _REGION_PP_WORDS


def _is_alpha_title(word: str) -> bool:
    return word.istitle() and len(word) >= 2 and word.replace("-", "").isalpha()


def _is_two_word_region(first: str, second: str) -> bool:
    if not (_is_alpha_title(first) and _is_alpha_title(second)):
        return False
    first_low = first.lower()
    second_low = second.lower()
    if (first_low, second_low) in _TWO_WORD_REGIONS:
        return True
    if first_low in _GEO_MODIFIER_WORDS and second_low in _REGION_PP_WORDS:
        return True
    return first_low in _GEO_PREFIX_WORDS and second_low in _GEO_HEAD_WORDS


def _is_the_region_pair(first: str, second: str) -> bool:
    if first.lower() != "the":
        return False
    if second.isupper() and second.lower() in _THE_UPPER_REGIONS:
        return True
    return _is_region_pp_word(second)


def _is_region_pp_span(words: list[str], idx: int, prep_idx: int) -> bool:
    span_len = idx - prep_idx
    if span_len == 2:
        return _is_region_pp_word(words[idx - 1]) or (
            idx >= 2 and _is_two_word_region(words[idx - 2], words[idx - 1])
        )
    if span_len == 3 and idx >= 2:
        return _is_two_word_region(words[idx - 2], words[idx - 1]) or _is_the_region_pair(
            words[idx - 2], words[idx - 1]
        )
    return (
        span_len == 4
        and idx >= 3
        and words[idx - 3].lower() == "the"
        and _is_two_word_region(words[idx - 2], words[idx - 1])
    )


def _is_temporal_or_region_pp_at(words: list[str], idx: int, prep_idx: int) -> bool:
    if idx - prep_idx == 2 and _TEMPORAL_PP_RE.match(words[idx - 1]) is not None:
        return True
    return _is_region_pp_span(words, idx, prep_idx)


def _is_non_mod_prep_temporal_or_region(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep in _TEMPORAL_NOUN_OBJECT_PREPS and low not in _TRANSITIVE_3SG_PP_VERBS:
        return False
    return _is_temporal_or_region_pp_at(words, idx, prep_idx)


def _is_temporal_or_region_intrans_pp(words: list[str], idx: int, low: str, prep_idx: int) -> bool:
    if idx - prep_idx == 2 and _TEMPORAL_PP_RE.match(words[idx - 1]) is not None:
        return True
    return _is_region_pp_span(words, idx, prep_idx) and low in _KNOWN_3SG_END_VERBS and low != "contracts"


def _is_pp_prep_or_adv_3sg_allowed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep == "":
        return _is_known_3sg_verb(low)
    if _is_unambiguous_3sg_only_verb(low):
        return True
    if cur_prep in _MOD_PREP_SET:
        return _is_adj_plural_subj_before_digit(words, idx, low, prep_idx)
    if cur_prep in _TEMPORAL_NOUN_OBJECT_PREPS:
        return False
    if low == "gains" and idx - prep_idx == 2 and _TEMPORAL_PP_RE.match(words[idx - 1]) is not None:
        return next_low in _ING_PREP_WORDS
    if low not in _KNOWN_3SG_END_VERBS:
        return False
    return _is_temporal_or_region_intrans_pp(words, idx, low, prep_idx)


def _is_pp_next_blocked_3sg(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if next_low in _ADVERBIAL_NO_OBJ_SET or _is_prep_at(words, idx + 1):
        return _is_pp_prep_or_adv_3sg_allowed(
            words, idx, low, next_low, cur_prep=cur_prep, prep_idx=prep_idx
        )
    return _is_known_3sg_verb(low)


def _is_adj_preceded_pp_noun(words: list[str], idx: int, low: str, next_low: str) -> bool:
    if idx <= 1 or low in _STRICT_PREP_FOLLOW_VERBS or low in _UNAMBIGUOUS_3SG_VERBS or _has_3sg_verb_morphology(low):
        return False
    prev_low = words[idx - 1].lower()
    if prev_low not in _PP_MOD_WORD_SET or prev_low in _PRE_ADJ_ADVS:
        return False
    return (
        not _is_prep_at(words, idx + 1)
        and next_low not in (_ADVERBIAL_NO_OBJ_SET | _VERB_OBJECT_DET_SET)
        and not _is_comp_adj_word(next_low)
        and not _is_pure_ly_adv(next_low)
    )


def _is_numeric_move_after(words: list[str], idx: int) -> bool:
    if idx + 1 >= len(words):
        return False
    tok1 = words[idx + 1]
    if tok1[0].isdigit():
        return _TEMPORAL_PP_RE.match(tok1) is None
    next_low = tok1.lower()
    if idx + 2 < len(words) and words[idx + 2][0].isdigit():
        if next_low not in _NUMERIC_EXTENT_ADVS and not _is_ly_adv(next_low):
            return False
        return _TEMPORAL_PP_RE.match(words[idx + 2]) is None
    return (
        idx + 3 < len(words)
        and next_low in {"more", "less"}
        and words[idx + 2].lower() == "than"
        and words[idx + 3][0].isdigit()
        and _TEMPORAL_PP_RE.match(words[idx + 3]) is None
    )


def _is_adj_plural_subj_before_digit(words: list[str], idx: int, low: str, prep_idx: int) -> bool:
    return (
        idx - prep_idx >= 3
        and low in _KNOWN_3SG_END_VERBS
        and _is_numeric_move_after(words, idx)
        and _has_mod_prep_plural_subj(words, idx, prep_idx)
    )


def _is_degree_det_adv_at(words: list[str], pos: int, start: int, allow_longer: bool) -> bool:
    low = words[pos].lower()
    if low in _DEGREE_DET_ADVS or _is_pure_ly_adv(words[pos]):
        return True
    return allow_longer and pos == start and low == "longer"


def _skip_degree_advs(words: list[str], start: int, *, allow_longer: bool = False) -> int:
    pos = start
    limit = min(len(words), start + 3)
    while pos < limit and _is_degree_det_adv_at(words, pos, start, allow_longer):
        if pos + 1 >= len(words):
            break
        nxt = words[pos + 1]
        nxt_low = nxt.lower()
        if (
            nxt_low in _DEGREE_DET_ADVS
            or _is_pure_ly_adv(nxt)
            or _is_predicative_adj_word(nxt, allow_freq_ly=True)
        ):
            pos += 1
        else:
            break
    return pos


def _is_no_any_degree_adj(words: list[str], idx: int, adj_idx: int, adj_word: str) -> bool:
    if _is_comp_adj_word(adj_word) or adj_word.lower() == "different":
        return True
    if adj_idx <= idx + 2:
        return False
    return words[adj_idx - 1].lower() in {"more", "less"} or (
        words[idx + 1].lower() == "no" and words[idx + 2].lower() == "longer"
    )


def _is_degree_det_trailing_boundary(
    words: list[str],
    idx: int,
    adj_idx: int,
    adj_word: str,
) -> bool:
    if adj_idx + 1 >= len(words):
        return True
    after_low = words[adj_idx + 1].lower()
    if after_low == "than" and (
        _is_comp_adj_word(adj_word)
        or adj_word.lower() == "different"
        or (adj_idx > idx + 2 and words[adj_idx - 1].lower() in {"more", "less"})
    ):
        return True
    if after_low in {"and", "or", "nor", "but"}:
        return not _has_coord_adj_noun_obj(words, adj_idx)
    return _is_trailing_no_obj_boundary(words, adj_idx)


def _is_unambiguous_ed_pred_adj(adj_low: str) -> bool:
    if adj_low in _PASSIVE_PARTICIPLE_ADJS:
        return True
    if len(adj_low) < 5 or not adj_low.endswith("ed") or adj_low in {"shred", "newlywed", "premed"}:
        return False
    if adj_low.endswith("bed") and not adj_low.endswith(_PARTICIPLE_BED_ENDINGS):
        return False
    if adj_low.endswith("sled") and adj_low not in {"misled", "unmisled"}:
        return False
    if adj_low.endswith("shed") and len(adj_low) >= 6 and adj_low[-5] not in "aeiou":
        return False
    return not adj_low.endswith(("eed", "ead", "dred", "tred", "bred", "ped"))


def _is_unambiguous_pred_adj(adj_word: str) -> bool:
    adj_low = adj_word.lower()
    if (
        adj_word.isupper()
        or adj_low in _NON_PREDICATIVE_ADJ_NOUNS
        or adj_low.endswith(_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES)
        or adj_low in _PRE_ADJ_ADVS
    ):
        return False
    if _is_comp_adj_word(adj_word) or adj_low in (
        _PP_MOD_WORD_SET | _NON_COMP_WITH_ADJS | _PURE_PREDICATIVE_LY_ADJS | {"different"}
    ):
        return True
    if _is_unambiguous_ed_pred_adj(adj_low):
        return True
    return (
        len(adj_low) >= 5
        and adj_low != "fifty"
        and not adj_low.endswith(_NON_ADJ_SUFFIX_EXCLUSIONS)
        and _UNAMBIGUOUS_PRED_ADJ_SUFFIX_RE.match(adj_low) is not None
    )


def _is_no_longer_equative(words: list[str], idx: int, next_low: str, cur_prep: str) -> bool:
    if next_low != "no" or idx + 5 >= len(words) or words[idx + 2].lower() != "longer":
        return False
    eq_idx = _skip_pre_adj_advs(words, idx + 3, cur_prep=cur_prep)
    return _is_equative_as_adj(words, eq_idx, cur_prep=cur_prep)


def _is_degree_det_before_pred_adj(
    words: list[str],
    idx: int,
    next_low: str,
    *,
    cur_prep: str = "",
    coordinated: bool = False,
) -> bool:
    if next_low not in {"this", "that", "no", "any"} or idx + 2 >= len(words):
        return False
    if _is_no_longer_equative(words, idx, next_low, cur_prep):
        return True
    adj_idx = _skip_degree_advs(words, idx + 2, allow_longer=(next_low == "no"))
    adj_word = words[adj_idx]
    if (
        not coordinated
        and next_low in {"this", "that"}
        and words[idx].lower() not in _COPULAR_3SG_VERBS
        and not _is_unambiguous_pred_adj(adj_word)
    ):
        return False
    if not _is_predicative_adj_word(adj_word, allow_freq_ly=True):
        return False
    if next_low in {"no", "any"} and not _is_no_any_degree_adj(words, idx, adj_idx, adj_word):
        return False
    return _is_degree_det_trailing_boundary(words, idx, adj_idx, adj_word)


def _is_trailing_or_adv_comp(words: list[str], idx: int, next_low: str) -> bool:
    if not _is_comp_adj_word(next_low):
        return False
    if idx + 2 >= len(words):
        return True
    if words[idx + 2][0].isdigit() or words[idx + 2].lower() in {"and", "or", "nor", "than", "but"}:
        return True
    return _is_trailing_no_obj_boundary(words, idx + 1)


def _find_ly_adv_after_mods(words: list[str], start: int) -> int | None:
    limit = min(len(words), start + 4)
    for pos in range(start, limit):
        word = words[pos]
        if _is_pure_ly_adv(word):
            return pos
        if word.lower() not in _PRE_ADJ_CHAIN_MODS:
            return None
    return None


def _is_transitive_adv_obj_allowed(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
    adv_idx: int,
) -> bool:
    if (
        low not in _TRANSITIVE_3SG_PP_VERBS
        or cur_prep in _MOD_PREP_SET
        or adv_idx + 1 >= len(words)
    ):
        return False
    if not _is_temporal_or_region_pp_at(words, idx, prep_idx):
        return False
    after_adv_low = words[adv_idx + 1].lower()
    return (
        after_adv_low not in ({"and", "or", "nor"} | _ADVERBIAL_NO_OBJ_SET)
        and not _is_prep_at(words, adv_idx + 1)
    )


def _is_blocked_adj_or_verb_token(prev: str, prev_low: str) -> bool:
    if prev_low in (
        _PP_MOD_WORD_SET | _DET_WORD_SET | _PREP_WORD_SET
        | _NON_COMP_WITH_ADJS | _PRE_ADJ_CHAIN_MODS | _ADVERBIAL_NO_OBJ_SET
        | _BLOCKED_PP_SUBJ_ADJS
    ):
        return True
    if _is_ly_adv(prev) or _is_comp_adj_word(prev) or _is_unambiguous_ed_pred_adj(prev_low):
        return True
    if prev_low in (
        _PASSIVE_PARTICIPLE_ADJS | _PRE_NOMINAL_PARTICIPLE_ADJS
        | _ACTIVE_TRANSITIVE_ED_VERBS | _INTRANSITIVE_ACTIVE_ED_VERBS
        | _COPULAR_ED_VERBS | _IRREGULAR_PAST_VERBS | _KNOWN_3SG_END_VERBS
        | _PRE_PARTICIPLE_ING_MODS
    ):
        return True
    if prev_low in _NON_PREDICATIVE_ADJ_NOUNS or prev_low.endswith(_NON_PREDICATIVE_ADJ_NOUN_SUFFIXES):
        return False
    return (
        (len(prev_low) >= 5 and not prev_low.endswith("ment") and _BLOCKED_ADJ_SUFFIX_RE.match(prev_low) is not None)
        or (len(prev_low) >= 5 and prev_low.endswith("al"))
        or _UNAMBIGUOUS_PRED_ADJ_SUFFIX_RE.match(prev_low) is not None
    )


def _is_mod_prep_subject_noun(prev: str, prev_low: str) -> bool:
    if prev_low in _COMPOUND_MOD_PLURAL_NOUNS:
        return False
    if prev_low in _PLURAL_NOUN_ONLY_WORDS or prev_low in _UPPER_MASS_METRIC_NOUNS or prev_low == "macro":
        return True
    if prev_low.endswith("s"):
        return _is_noun_only_s(prev)
    if len(prev_low) < 3 or not prev_low.replace("-", "").isalpha():
        return False
    if prev.isupper() or _TEMPORAL_PP_RE.match(prev) is not None:
        return False
    return not _is_blocked_adj_or_verb_token(prev, prev_low)


def _is_mod_prep_subj_modifier(mod_word: str) -> bool:
    mod_low = mod_word.lower()
    if mod_low in _PRE_ADJ_ADVS or _TEMPORAL_PP_RE.match(mod_word) is not None:
        return False
    if mod_low == "total" or mod_low in _UPPER_MASS_METRIC_NOUNS:
        return True
    if (
        _is_pp_adj_mod(mod_word)
        or mod_low in _BLOCKED_PP_SUBJ_ADJS
        or mod_low in _PRE_PARTICIPLE_ING_MODS
        or _is_ing_participle(mod_low)
    ):
        return True
    tail = mod_low.rsplit("-", 1)[-1]
    return len(tail) >= 5 and tail.endswith("al") and tail not in _NON_PREDICATIVE_ADJ_NOUNS


def _post_subj_start_idx(words: list[str], idx: int, prep_idx: int) -> int:
    start = prep_idx + 1
    if start < idx and words[start].lower() in _DET_WORD_SET:
        start += 1
    if start < idx and words[start].lower() in _PRE_ADJ_ADVS:
        start += 1
    if idx - start >= 4 and _is_mod_prep_subj_modifier(words[start]):
        return start
    return prep_idx + 1


def _is_blocked_pp_compound_or_temporal_obj(words: list[str], idx: int, low: str) -> bool:
    if idx > 0 and (words[idx - 1].lower(), low) in _COMPOUND_PP_NOUN_HOMOGRAPH_PAIRS:
        return True
    return (
        idx + 2 < len(words)
        and words[idx + 1].lower() in {"this", "that", "next", "last"}
        and words[idx + 2].lower() in _TEMPORAL_DET_UNIT_NOUNS
    )


def _is_valid_post_participle_obj(words: list[str], idx: int) -> bool:
    obj = words[idx - 1]
    obj_low = obj.lower()
    if obj_low in _COMPOUND_MOD_PLURAL_NOUNS or _TEMPORAL_PP_RE.match(obj) is not None:
        return False
    verb_low = words[idx].lower()
    if (obj_low, verb_low) in _COMPOUND_PP_NOUN_HOMOGRAPH_PAIRS:
        return False
    if (
        verb_low not in _PP_PARTICIPLE_COMPOUND_OBJ_VERBS
        and verb_low not in _TRANSITIVE_3SG_PP_VERBS
        and (verb_low not in _KNOWN_3SG_END_VERBS or _is_unambiguous_3sg_only_verb(verb_low))
    ):
        return True
    if obj_low in _PARTICIPLE_COMPOUND_MASS_OBJS:
        return verb_low == "trades" or verb_low in _TRANSITIVE_3SG_PP_VERBS
    if obj_low in _PARTICIPLE_STANDALONE_MASS_OBJS or obj_low in _PLURAL_NOUN_ONLY_WORDS:
        return True
    return obj_low.endswith("s") and not obj_low.endswith(("ss", "us", "is", "as", "os"))


def _has_post_subj_participle_mod(words: list[str], idx: int, prep_idx: int) -> bool:
    subj_start = _post_subj_start_idx(words, idx, prep_idx)
    if idx - subj_start < 4 or _TEMPORAL_PP_RE.match(words[idx - 1]) is not None:
        return False
    prev_low = words[idx - 1].lower()
    if prev_low in (_PP_MOD_WORD_SET | _DET_WORD_SET | _PREP_WORD_SET) or _is_ly_adv(words[idx - 1]):
        return False
    noun_idx = subj_start + 1
    if noun_idx + 2 < idx - 1 and _TEMPORAL_PP_RE.match(words[noun_idx]) is not None:
        noun_idx += 1
    if noun_idx + 2 < idx - 1 and words[noun_idx].lower() in _UPPER_MASS_METRIC_NOUNS:
        noun_idx += 1
    if not (
        _is_mod_prep_subj_modifier(words[subj_start])
        and _is_mod_prep_subject_noun(words[noun_idx], words[noun_idx].lower())
    ):
        return False
    if not any(words[pos].lower() in {"following", "pending"} for pos in range(noun_idx + 1, idx - 1)):
        return False
    return _is_valid_post_participle_obj(words, idx)


def _has_mod_prep_plural_subj(words: list[str], idx: int, prep_idx: int) -> bool:
    if idx - prep_idx < 3 or idx < 2:
        return False
    if any(words[pos].lower() in {"following", "pending"} for pos in range(prep_idx + 2, idx - 2)):
        return _has_post_subj_participle_mod(words, idx, prep_idx)
    if (
        words[idx - 2].lower() == "pending"
        and idx - prep_idx >= 4
        and not _is_valid_post_participle_obj(words, idx)
    ):
        return False
    if _is_mod_prep_subj_modifier(words[idx - 2]) and _is_mod_prep_subject_noun(
        words[idx - 1], words[idx - 1].lower()
    ):
        return True
    if (
        idx - prep_idx >= 4
        and _TEMPORAL_PP_RE.match(words[idx - 2]) is not None
        and _is_mod_prep_subj_modifier(words[idx - 3])
        and _is_mod_prep_subject_noun(words[idx - 1], words[idx - 1].lower())
    ):
        return True
    return _has_post_subj_participle_mod(words, idx, prep_idx)


def _is_mod_prep_non_manner_adv(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    adv_idx: int | None,
) -> bool:
    return (
        adv_idx is not None
        and not _is_unambiguous_3sg_only_verb(low)
        and words[adv_idx].lower() in _NON_MANNER_LY_ADVS
        and not _is_trailing_or_adv_comp(words, idx, next_low)
    )


def _is_pp_det_obj_verb_allowed(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep in _MOD_PREP_SET:
        if _is_blocked_pp_compound_or_temporal_obj(words, idx, low):
            return False
        return _has_mod_prep_plural_subj(words, idx, prep_idx)
    return (
        _is_non_mod_prep_temporal_or_region(words, idx, low, cur_prep, prep_idx)
        or _is_unambiguous_3sg_only_verb(low)
    )


def _is_mod_prep_det_or_adv_allowed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str = "",
    prep_idx: int = 0,
    adv_idx: int | None = None,
) -> bool:
    if _is_trailing_or_adv_comp(words, idx, next_low) or adv_idx is not None:
        if low in _COPULAR_3SG_VERBS:
            return not _is_pp_noun_homograph_for_stance(words, idx, low, cur_prep, prep_idx)
        if adv_idx is not None and _is_transitive_adv_obj_allowed(
            words, idx, low, cur_prep, prep_idx, adv_idx
        ):
            return True
        if not (low in _KNOWN_3SG_END_VERBS or (low == "gains" and _is_comp_adj_word(next_low))):
            return False
        if cur_prep not in _MOD_PREP_SET:
            return _is_non_mod_prep_temporal_or_region(words, idx, low, cur_prep, prep_idx)
        if _is_mod_prep_non_manner_adv(words, idx, low, next_low, adv_idx):
            return False
        return _has_mod_prep_plural_subj(words, idx, prep_idx)
    if _is_degree_det_before_pred_adj(words, idx, next_low, cur_prep=cur_prep):
        return low in _COPULAR_3SG_VERBS and not _is_pp_noun_homograph_for_stance(
            words, idx, low, cur_prep, prep_idx
        )
    return _is_pp_det_obj_verb_allowed(words, idx, low, cur_prep, prep_idx)


def _is_equative_neg_after(words: list[str], idx: int, cur_prep: str) -> bool:
    if idx + 4 >= len(words) or words[idx + 1].lower() not in _EQUATIVE_NEG_ADVS:
        return False
    eq_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    return _is_equative_as_adj(words, eq_idx, cur_prep=cur_prep)


def _is_pp_homograph_verb_allowed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if low == "gains" and next_low == "momentum" and cur_prep not in _MOD_PREP_SET:
        return words[idx - 1].lower() not in _PP_MOD_WORD_SET
    if _is_equative_neg_after(words, idx, cur_prep):
        return low in _COPULAR_3SG_VERBS and not _is_pp_noun_homograph_for_stance(
            words, idx, low, cur_prep, prep_idx
        )
    adv_idx = _find_ly_adv_after_mods(words, idx + 1)
    if next_low in _VERB_OBJECT_DET_SET or _is_comp_adj_word(next_low) or adv_idx is not None:
        return _is_mod_prep_det_or_adv_allowed(
            words, idx, low, next_low, cur_prep=cur_prep, prep_idx=prep_idx, adv_idx=adv_idx
        )
    if low not in _KNOWN_3SG_END_VERBS and low not in _TRANSITIVE_3SG_PP_VERBS:
        return False
    if cur_prep not in _MOD_PREP_SET:
        return _is_non_mod_prep_temporal_or_region(words, idx, low, cur_prep, prep_idx)
    return _is_adj_plural_subj_before_digit(words, idx, low, prep_idx)


def _is_pp_3sg_verb_allowed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str = "",
    prep_idx: int = 0,
) -> bool:
    if _is_unambiguous_3sg_only_verb(low):
        return True
    if _is_adj_preceded_pp_noun(words, idx, low, next_low):
        return False
    return _is_pp_homograph_verb_allowed(
        words, idx, low, next_low, cur_prep=cur_prep, prep_idx=prep_idx
    )


def _has_coord_this_that_after(words: list[str], adj_idx: int) -> bool:
    if adj_idx + 2 >= len(words) or words[adj_idx + 1].lower() not in {"and", "or", "nor", "but"}:
        return False
    det_idx = adj_idx + 2
    limit = min(len(words) - 1, det_idx + 3)
    while det_idx < limit and (
        words[det_idx].lower() in (_PRE_ADJ_CHAIN_MODS | {"also"})
        or _is_pure_ly_adv(words[det_idx])
    ):
        det_idx += 1
    det_low = words[det_idx].lower()
    if det_low not in {"this", "that"}:
        return False
    return _is_degree_det_before_pred_adj(words, det_idx - 1, det_low, coordinated=True)


def _is_blocked_coord_copular(words: list[str], idx: int, low: str, cur_prep: str) -> bool:
    if cur_prep == "" or low not in _COPULAR_3SG_VERBS:
        return False
    target_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    return target_idx < len(words) and _has_coord_this_that_after(words, target_idx)


def _is_copular_3sg_verb_complement(
    words: list[str],
    idx: int,
    low: str,
    *,
    cur_prep: str = "",
    prep_idx: int = 0,
) -> bool:
    if low not in _COPULAR_3SG_VERBS:
        return False
    if _is_pp_noun_homograph_for_stance(words, idx, low, cur_prep, prep_idx):
        return False
    target_idx = _skip_pre_adj_advs(words, idx + 1, cur_prep=cur_prep)
    if target_idx >= len(words):
        return False
    return _is_copular_3sg_exempt(low, words[target_idx].lower()) and _is_trailing_predicative_adj(
        words, idx, cur_prep=cur_prep
    )


def _is_open_s_verb_followed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str,
    in_appositive: bool,
    prep_idx: int = 0,
) -> bool:
    if _is_copular_3sg_verb_complement(words, idx, low, cur_prep=cur_prep, prep_idx=prep_idx):
        return True
    if in_appositive:
        return _is_known_3sg_verb(low) or _is_pure_ly_adv(next_low)
    if cur_prep != "":
        return _is_pp_3sg_verb_allowed(
            words, idx, low, next_low, cur_prep=cur_prep, prep_idx=prep_idx
        )
    return True


def _is_intransitive_3sg_followed(
    words: list[str],
    idx: int,
    low: str,
    next_low: str,
    *,
    cur_prep: str,
    in_appositive: bool,
    prep_idx: int,
) -> bool:
    adv_idx = _find_ly_adv_after_mods(words, idx + 1)
    if adv_idx is not None:
        if cur_prep in _MOD_PREP_SET:
            if not _is_unambiguous_3sg_only_verb(low) and words[adv_idx].lower() in _NON_MANNER_LY_ADVS:
                return False
            return _has_mod_prep_plural_subj(words, idx, prep_idx)
        return True
    if cur_prep in _MOD_PREP_SET:
        if _is_numeric_move_after(words, idx) and _has_mod_prep_plural_subj(words, idx, prep_idx):
            return True
        return False
    if cur_prep in _TEMPORAL_NOUN_OBJECT_PREPS or in_appositive or not (
        next_low in _ADVERBIAL_NO_OBJ_SET or _is_prep_at(words, idx + 1)
    ):
        return False
    if cur_prep == "" or _is_unambiguous_3sg_only_verb(low):
        return True
    return _is_temporal_or_region_intrans_pp(words, idx, low, prep_idx)


def _is_blocked_comp_adv_s_word(words: list[str], idx: int, low: str, cur_prep: str) -> bool:
    return (
        cur_prep == ""
        and not _is_unambiguous_3sg_only_verb(low)
        and _is_comp_adv_modifier(words, idx)
        and _is_trailing_predicative_adj(words, idx, cur_prep=cur_prep)
    )


def _is_s_verb_followed(
    words: list[str],
    idx: int,
    low: str,
    *,
    cur_prep: str = "",
    in_appositive: bool = False,
    prep_idx: int = 0,
) -> bool:
    next_low = words[idx + 1].lower()
    if next_low in {"and", "or", "nor"} or _is_blocked_comp_adv_s_word(words, idx, low, cur_prep):
        return False
    if cur_prep != "" and _is_with_plural_homograph_noun(
        words, idx, low, cur_prep=cur_prep, prep_idx=prep_idx
    ):
        return False
    if _is_blocked_coord_copular(words, idx, low, cur_prep):
        return False
    if low in _INTRANSITIVE_ONLY_3SG_VERBS:
        return _is_intransitive_3sg_followed(
            words, idx, low, next_low, cur_prep=cur_prep, in_appositive=in_appositive, prep_idx=prep_idx
        )
    if _next_blocks_unknown_3sg(words, idx, next_low, cur_prep=cur_prep):
        return _is_pp_next_blocked_3sg(words, idx, low, next_low, cur_prep=cur_prep, prep_idx=prep_idx)
    return _is_open_s_verb_followed(
        words, idx, low, next_low, cur_prep=cur_prep, in_appositive=in_appositive, prep_idx=prep_idx
    )


def _is_non_object_ed_pos(words: list[str], idx: int) -> bool:
    if idx >= len(words) - 1:
        return True
    next_low = words[idx + 1].lower()
    if next_low in ({"and", "or", "nor"} | _ADVERBIAL_NO_OBJ_SET) or _is_prep_at(words, idx + 1):
        return True
    if words[idx].lower() not in _COPULAR_ED_VERBS and _is_trailing_predicative_adj(words, idx):
        return True
    return _is_ly_adv(next_low) and (
        idx + 2 >= len(words) or _is_prep_at(words, idx + 2)
    )


def _is_passive_by_agent(words: list[str], idx: int) -> bool:
    return (
        idx + 2 < len(words)
        and words[idx + 1].lower() == "by"
        and not words[idx + 2][0].isdigit()
    )


def _followed_by_prep_phrase(words: list[str], idx: int) -> bool:
    if idx + 1 >= len(words):
        return False
    if _is_prep_at(words, idx + 1):
        return True
    return _is_ly_adv(words[idx + 1]) and idx + 2 < len(words) and _is_prep_at(words, idx + 2)


def _is_ed_verb_in_non_obj_pos(
    words: list[str],
    idx: int,
    low: str,
    *,
    cur_prep: str,
    in_appositive: bool,
) -> bool:
    if in_appositive or low in _PASSIVE_PARTICIPLE_ADJS:
        return False
    if cur_prep in _MOD_PREP_SET:
        return low in _WITH_ACTIVE_INTRANSITIVE_ED_VERBS and not _is_passive_by_agent(words, idx)
    if _is_passive_by_agent(words, idx):
        return False
    if low in _CTX_PARTICIPLE_MODIFIERS or _followed_by_prep_phrase(words, idx):
        return low in _INTRANSITIVE_ACTIVE_ED_VERBS
    return low in _INTRANSITIVE_ACTIVE_ED_VERBS


def _is_candidate_ed_word(words: list[str], idx: int, has_head: bool) -> bool:
    if not has_head:
        return False
    word = words[idx]
    low = word.lower()
    if len(low) < 4 or not low.endswith("ed") or "-" in word:
        return False
    return not (idx > 0 and words[idx - 1].lower() in (_DET_WORD_SET | _PREP_WORD_SET))


def _has_numeric_extent_after(words: list[str], idx: int) -> bool:
    if idx + 1 >= len(words):
        return False
    if words[idx + 1][0].isdigit():
        return True
    next_low = words[idx + 1].lower()
    if idx + 2 < len(words) and words[idx + 2][0].isdigit():
        return next_low in _NUMERIC_EXTENT_ADVS or _is_ly_adv(next_low)
    return (
        idx + 3 < len(words)
        and next_low in {"more", "less"}
        and words[idx + 2].lower() == "than"
        and words[idx + 3][0].isdigit()
    )


def _is_ed_verb_at(
    words: list[str],
    idx: int,
    has_head: bool,
    *,
    cur_prep: str = "",
    in_appositive: bool = False,
) -> bool:
    if not _is_candidate_ed_word(words, idx, has_head):
        return False
    low = words[idx].lower()
    if _is_non_object_ed_pos(words, idx):
        return _is_ed_verb_in_non_obj_pos(words, idx, low, cur_prep=cur_prep, in_appositive=in_appositive)
    if low in _PASSIVE_PARTICIPLE_ADJS:
        return False
    if cur_prep in _MOD_PREP_SET or in_appositive:
        if cur_prep in _MOD_PREP_SET and _has_numeric_extent_after(words, idx):
            return False
        return low in _ACTIVE_TRANSITIVE_ED_VERBS or (
            low in _UNAMBIGUOUS_COPULAR_ED_VERBS
            and _is_trailing_predicative_adj(words, idx, cur_prep=cur_prep)
        )
    return True


def _is_np_plural_mod(words: list[str], idx: int, low: str) -> bool:
    if not words or words[0].lower() not in _APPOSITIVE_DET_START or idx >= len(words) - 1:
        return False
    if _is_known_3sg_verb(low):
        return False
    next_low = words[idx + 1].lower()
    if next_low in (_DET_WORD_SET | _PREP_WORD_SET):
        return False
    return not _is_ly_adv(next_low)


def _is_pp_end_s_verb(
    words: list[str],
    idx: int,
    low: str,
    *,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep in _MOD_PREP_SET or cur_prep in _TEMPORAL_NOUN_OBJECT_PREPS:
        return False
    if cur_prep == "":
        return _is_known_3sg_verb(low)
    if _is_unambiguous_3sg_only_verb(low):
        return True
    if low not in _KNOWN_3SG_END_VERBS:
        return False
    if idx - prep_idx == 2 and _TEMPORAL_PP_RE.match(words[idx - 1]) is not None:
        return True
    return (
        low in _INTRANSITIVE_ONLY_3SG_VERBS
        and low != "contracts"
        and _is_region_pp_span(words, idx, prep_idx)
    )


def _is_s_verb_at(
    words: list[str],
    idx: int,
    has_head: bool,
    *,
    cur_prep: str = "",
    in_appositive: bool = False,
    prep_idx: int = 0,
) -> bool:
    if not has_head or _is_noun_only_s(words[idx]):
        return False
    if idx > 0 and words[idx - 1].lower() in (_DET_WORD_SET | _PREP_WORD_SET):
        return False
    low = words[idx].lower()
    if idx == len(words) - 1:
        return _is_pp_end_s_verb(words, idx, low, cur_prep=cur_prep, prep_idx=prep_idx)
    return _is_s_verb_followed(words, idx, low, cur_prep=cur_prep, in_appositive=in_appositive, prep_idx=prep_idx)


def _is_ambiguous_transitive_irregular(
    words: list[str],
    idx: int,
    *,
    cur_prep: str,
    in_appositive: bool,
) -> bool:
    if idx >= len(words) - 1 or cur_prep in _MOD_PREP_SET or in_appositive:
        return False
    if _is_prep_at(words, idx + 1):
        return False
    return words[idx + 1].lower() not in (
        _ADVERBIAL_NO_OBJ_SET | _TRAILING_NOUN_HEADS | {"and", "or", "nor"}
    )


def _is_participle_or_past_irregular(
    words: list[str],
    idx: int,
    *,
    cur_prep: str,
    in_appositive: bool,
) -> bool:
    if cur_prep in _MOD_PREP_SET or in_appositive or _is_passive_by_agent(words, idx):
        return False
    return not _followed_by_prep_phrase(words, idx)


def _is_irregular_verb_at(
    words: list[str],
    idx: int,
    has_head: bool,
    *,
    cur_prep: str = "",
    in_appositive: bool = False,
) -> bool:
    if not has_head:
        return False
    low = words[idx].lower()
    if low not in _IRREGULAR_PAST_VERBS:
        return False
    if idx > 0 and words[idx - 1].lower() in (_DET_WORD_SET | _PREP_WORD_SET):
        return False
    if low in _TRANSITIVE_AMBIGUOUS_IRREGULAR:
        return _is_ambiguous_transitive_irregular(words, idx, cur_prep=cur_prep, in_appositive=in_appositive)
    if low in _PARTICIPLE_OR_PAST_AMBIGUOUS or low == "hit":
        return _is_participle_or_past_irregular(words, idx, cur_prep=cur_prep, in_appositive=in_appositive)
    return True


def _is_pre_nominal_participle_adj(words: list[str], idx: int) -> bool:
    if words[idx].lower() not in _PRE_NOMINAL_PARTICIPLE_ADJS or idx + 1 >= len(words):
        return False
    next_low = words[idx + 1].lower()
    return next_low not in _PREP_WORD_SET and next_low not in _DET_WORD_SET


def _is_multiword_prep_second_word(
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    return idx - 1 == prep_idx and (cur_prep, low) in _MULTIWORD_PREPS


def _is_hyphenated_pre_participle_mod(low: str) -> bool:
    tail = low.rsplit("-", 1)[1]
    if not tail or tail in _NON_PREDICATIVE_ADJ_NOUNS or tail in _PLURAL_NOUN_ONLY_WORDS:
        return False
    return (
        _is_unambiguous_ed_pred_adj(tail)
        or tail in _PRE_PARTICIPLE_ING_MODS
        or tail in _HYPHEN_MOD_SUFFIXES
        or _is_pp_modifier_word(tail)
        or tail in _NON_COMP_WITH_ADJS
    )


def _is_pre_participle_prep_mod(word: str) -> bool:
    low = word.lower()
    if "-" in low and not word.isupper():
        return _is_hyphenated_pre_participle_mod(low)
    if low in _NON_PREDICATIVE_ADJ_NOUNS or low in _PLURAL_NOUN_ONLY_WORDS:
        return False
    return (
        _is_pp_modifier_word(word)
        or low in _PRE_ADJ_ADVS
        or low in _NON_COMP_WITH_ADJS
        or low in _PRE_NOMINAL_PARTICIPLE_ADJS
        or low in _PRE_PARTICIPLE_ING_MODS
        or (_is_unambiguous_ed_pred_adj(low) and low not in _INTRANSITIVE_ACTIVE_ED_VERBS)
    )


def _advance_spatial_mw_prep_idx(words: list[str], idx: int, prep_idx: int) -> int:
    if _is_region_pp_word(words[idx + 1]):
        return idx
    if idx + 2 < len(words):
        if _is_the_region_pair(words[idx + 1], words[idx + 2]):
            return idx
        if _is_two_word_region(words[idx + 1], words[idx + 2]):
            return idx + 1
    if (
        idx + 3 < len(words)
        and words[idx + 1].lower() == "the"
        and _is_two_word_region(words[idx + 2], words[idx + 3])
    ):
        return idx
    return prep_idx


def _advance_mw_prep_idx(words: list[str], idx: int, low: str, cur_prep: str, prep_idx: int) -> int:
    if idx + 1 >= len(words):
        return prep_idx
    pair = (cur_prep, low)
    if pair in _TEMPORAL_MW_PREPS and _TEMPORAL_PP_RE.match(words[idx + 1]) is not None:
        return idx
    if pair in _SPATIAL_MW_PREPS:
        return _advance_spatial_mw_prep_idx(words, idx, prep_idx)
    return prep_idx


def _is_adj_modified_noun_before_participle(
    words: list[str],
    idx: int,
    prep_idx: int,
    prev: str,
) -> bool:
    if idx - 2 <= prep_idx or idx < 2:
        return False
    mod_low = words[idx - 2].lower()
    if mod_low in (_PRE_ADJ_ADVS | _DET_WORD_SET) or _is_ly_adv(words[idx - 2]):
        return False
    return prev.lower() in _PARTICIPLE_PP_NOUN_HOMOGRAPHS


def _has_post_following_np_ed(words: list[str], idx: int) -> bool:
    limit = min(len(words), idx + 6)
    for pos in range(idx + 1, limit):
        tok = words[pos]
        low = tok.lower()
        if pos > idx + 1 and (low in _ACTIVE_TRANSITIVE_ED_VERBS or _is_unambiguous_ed_pred_adj(low)):
            return True
        if not (
            low in (_DET_WORD_SET | _PRE_ADJ_CHAIN_MODS)
            or _is_ly_adv(tok)
            or _is_pp_adj_mod(tok)
            or _TEMPORAL_PP_RE.match(tok) is not None
        ):
            return False
    return False


def _has_mod_prep_subj_before_participle(
    words: list[str],
    idx: int,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if cur_prep not in _MOD_PREP_SET or idx + 1 >= len(words):
        return False
    if words[idx - 1].lower() in _PARTICIPLE_PP_NOUN_HOMOGRAPHS:
        return False
    start = prep_idx + 1
    if start + 2 < idx and words[start].lower() in _DET_WORD_SET:
        start += 1
    if start + 2 < idx and words[start].lower() in _PRE_ADJ_ADVS:
        start += 1
    noun_idx = start + 1
    if noun_idx + 1 < idx and _TEMPORAL_PP_RE.match(words[noun_idx]) is not None:
        noun_idx += 1
    if noun_idx + 1 < idx and words[noun_idx].lower() in _UPPER_MASS_METRIC_NOUNS:
        noun_idx += 1
    if noun_idx != idx - 1:
        return False
    return _is_mod_prep_subj_modifier(words[start]) and _is_mod_prep_subject_noun(
        words[noun_idx], words[noun_idx].lower()
    )


def _should_reset_participle_prep(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    prev = words[idx - 1]
    if low == "pending" and idx + 1 < len(words) and words[idx + 1].lower() == "appeal":
        return False
    if _is_adj_modified_noun_before_participle(words, idx, prep_idx, prev) or (
        low == "following" and _has_post_following_np_ed(words, idx)
    ):
        return True
    if low in {"following", "pending"} and _has_mod_prep_subj_before_participle(
        words, idx, cur_prep, prep_idx
    ):
        return False
    return not _is_pre_participle_prep_mod(prev)


def _should_reset_pp_prep(
    words: list[str],
    idx: int,
    low: str,
    cur_prep: str,
    prep_idx: int,
) -> bool:
    if not _is_prep_at(words, idx):
        return False
    prev = words[idx - 1]
    if prev.lower() in _PRE_PREP_DET_BLOCK:
        return False
    if low in _PARTICIPLE_PREP_WORDS and idx - 1 == prep_idx and prev.lower() in _MOD_PREP_SET:
        return False
    if low in _PARTICIPLE_PREP_WORDS and idx - 1 > prep_idx:
        return _should_reset_participle_prep(words, idx, low, cur_prep, prep_idx)
    return True


def _has_coord_pp_mod_next(words: list[str], idx: int) -> bool:
    return idx + 1 < len(words) and (
        _is_pp_modifier_word(words[idx + 1])
        or words[idx + 1].lower() in _PRE_NOMINAL_PARTICIPLE_ADJS
    )


def _pp_words_have_predicate(words: list[str]) -> bool:
    has_pp_head = False
    cur_prep = words[0].lower() if words else ""
    prep_idx = 0
    for idx in range(1, len(words)):
        word = words[idx]
        low = word.lower()
        if _is_multiword_prep_second_word(idx, low, cur_prep, prep_idx):
            prep_idx = _advance_mw_prep_idx(words, idx, low, cur_prep, prep_idx)
            continue
        if _should_reset_pp_prep(words, idx, low, cur_prep, prep_idx):
            has_pp_head = False
            cur_prep = low
            prep_idx = idx
            continue
        if low in {"and", "or", "nor"}:
            if _has_coord_pp_mod_next(words, idx):
                has_pp_head = False
            continue
        if idx >= 2 and (
            _is_ed_verb_at(words, idx, has_pp_head, cur_prep=cur_prep)
            or _is_s_verb_at(words, idx, has_pp_head, cur_prep=cur_prep, prep_idx=prep_idx)
            or _is_irregular_verb_at(words, idx, has_pp_head, cur_prep=cur_prep)
        ):
            return True
        if not _is_pp_modifier_word(word) and not _is_pre_nominal_participle_adj(words, idx):
            has_pp_head = True
    return False


def _np_words_have_verb(words: list[str], *, in_appositive: bool = False) -> bool:
    if words and words[0].lower() in _APPOSITIVE_DET_START:
        return False
    has_noun = False
    for idx, word in enumerate(words):
        low = word.lower()
        if low in {"and", "or", "nor", "also"}:
            continue
        has_verb_head = idx == 0 or has_noun or words[idx - 1].lower() in {"and", "or", "nor", "also"}
        if (
            _is_ed_verb_at(words, idx, has_verb_head, in_appositive=in_appositive)
            or (
                _is_s_verb_at(words, idx, has_verb_head, in_appositive=in_appositive)
                and not _is_np_plural_mod(words, idx, low)
            )
            or _is_irregular_verb_at(words, idx, has_verb_head, in_appositive=in_appositive)
        ):
            return True
        if not _is_pp_modifier_word(word) and not _is_pre_nominal_participle_adj(words, idx):
            has_noun = True
    return False


def _fragment_has_verb(frag: str, *, in_appositive: bool = False) -> bool:
    stripped = frag.strip(" \t\r\n.,;:)]*_`")
    if not stripped:
        return False
    if _FINITE_AUX_RE.search(stripped) is not None:
        return True
    if _TRAILING_PREP_START_RE.match(stripped) is not None:
        return _pp_has_trailing_predicate(stripped)
    words = _WORD_TOKEN_RE.findall(stripped)
    return _np_words_have_verb(words, in_appositive=in_appositive)


def _ends_with_modifier_word(seg: str) -> bool:
    words = _WORD_TOKEN_RE.findall(seg)
    if not words:
        return True
    last = words[-1]
    low = last.lower()
    if _is_pp_modifier_word(last) or low in _PRE_NOMINAL_PARTICIPLE_ADJS:
        return True
    if low.endswith("ing") and len(low) >= 6 and low[:-3] not in _NONFINITE_ING_EXCEPTIONS:
        return True
    return last.isupper() and len(last) <= 3


def _is_list_item_seg(seg: str) -> bool:
    if not seg or _TARGET_MOD_CLAUSE_START_RE.match(seg) is not None:
        return False
    words = _WORD_TOKEN_RE.findall(seg)
    if not words or len(words) > 7:
        return False
    return not _fragment_has_verb(seg)


def _is_conj_pair_seg(seg: str) -> bool:
    parts = _INTERNAL_CONJ_SPLIT_RE.split(seg)
    return len(parts) >= 2 and all(_is_list_item_seg(part.strip(" \t\r\n.,;:)]*_`")) for part in parts)


def _peel_list_tail(rest: str, start_pos: int) -> int | None:
    cur = _skip_ws_md(rest, start_pos)
    item_count = 0
    while cur < len(rest):
        comma = _next_non_thousands_comma(rest, cur)
        raw_seg = rest[cur:comma] if comma != -1 else rest[cur:]
        seg = raw_seg.strip(" \t\r\n.,;:)]*_`")
        if _LIST_TAIL_CONJ_RE.match(seg) is not None:
            tail = _LIST_TAIL_CONJ_RE.sub("", seg).strip()
            return ((comma + 1) if comma != -1 else len(rest)) if item_count >= 1 and _is_list_item_seg(tail) else None
        if comma == -1:
            return len(rest) if _is_conj_pair_seg(seg) else None
        if not _is_list_item_seg(seg):
            return None
        item_count += 1
        cur = _skip_ws_md(rest, comma + 1)
    return None


def _peel_one_comma_segment(
    rest: str,
    mid: str,
    c1: int,
    *,
    in_appositive: bool = True,
) -> int | None:
    if _BARE_CLAUSE_OPENER_RE.fullmatch(mid) is not None:
        c2 = _next_non_thousands_comma(rest, c1 + 1)
        next_c = _next_non_thousands_comma(rest, c2 + 1) if c2 != -1 else -1
        if next_c == -1:
            return len(rest)
        return _peel_list_tail(rest, next_c + 1) or (next_c + 1)
    if _TARGET_MOD_CLAUSE_START_RE.match(mid) is not None or _is_nonfinite_participle_phrase(mid):
        return _peel_list_tail(rest, c1 + 1) or (c1 + 1)
    if _fragment_has_verb(mid, in_appositive=in_appositive):
        return None
    return _peel_list_tail(rest, c1 + 1) or (c1 + 1)


def _peel_trailing_modifier_seg(rest: str, pos: int, *, in_appositive: bool = False) -> int | None:
    next_c = _next_non_thousands_comma(rest, pos)
    seg = rest[pos:next_c] if next_c != -1 else rest[pos:]
    if _is_nonfinite_participle_phrase(seg) or not _fragment_has_verb(seg, in_appositive=in_appositive):
        return (next_c + 1) if next_c != -1 else len(rest)
    return None


def _peel_comma_pair(
    rest: str,
    pos: int,
    empty_commas: int,
    *,
    in_appositive: bool = True,
) -> tuple[int | None, int, bool]:
    c1 = _next_non_thousands_comma(rest, pos + 1)
    if c1 == -1:
        tail = rest[pos + 1:].strip(" \t\r\n.,;:)]*_`")
        if (
            not tail
            or _TARGET_MOD_CLAUSE_START_RE.match(tail) is not None
            or _is_nonfinite_participle_phrase(tail)
            or not _fragment_has_verb(tail, in_appositive=in_appositive)
        ):
            return len(rest), empty_commas, False
        return None, empty_commas, False
    mid = rest[pos + 1:c1].strip(" \t\r\n*_`")
    if not mid:
        empty_commas += 1
        return (len(rest) if empty_commas >= 2 else c1 + 1), empty_commas, False
    next_pos = _peel_one_comma_segment(rest, mid, c1, in_appositive=in_appositive)
    closes = _TARGET_MOD_CLAUSE_START_RE.match(mid) is not None or not _ends_with_modifier_word(mid)
    return next_pos, empty_commas, closes


def _peel_comma_modifiers(rest: str) -> str:
    pos = _skip_ws_md(rest, 0)
    empty_commas = 0
    peeled_comma = False
    appositive_closed = False
    while pos < len(rest):
        if rest[pos] != ",":
            next_pos: int | None = (
                _peel_trailing_modifier_seg(rest, pos, in_appositive=not appositive_closed)
                if peeled_comma
                else None
            )
        else:
            peeled_comma = True
            next_pos, empty_commas, closes = _peel_comma_pair(
                rest,
                pos,
                empty_commas,
                in_appositive=not appositive_closed,
            )
            if next_pos is not None and closes:
                appositive_closed = True
        if next_pos is None:
            break
        pos = _skip_ws_md(rest, next_pos)
    return rest[pos:]


def _pp_comma_has_predicate(rem: str, comma_idx: int) -> bool:
    if _pp_has_trailing_predicate(rem[:comma_idx]):
        return True
    after_c = rem[comma_idx:]
    if _peel_list_tail(after_c, 1) == len(after_c):
        return False
    peeled = _peel_comma_modifiers(after_c).strip(" \t\r\n.,;:)]*_`")
    if not peeled or _TARGET_MOD_CLAUSE_START_RE.match(peeled) is not None:
        return False
    if _TRAILING_PREP_START_RE.match(peeled) is not None:
        return _pp_has_trailing_predicate(peeled)
    return bool(re.search(r"[A-Za-z0-9_]", peeled))


def _pp_has_trailing_predicate(rem: str) -> bool:
    comma_idx = _next_non_thousands_comma(rem, 0)
    if comma_idx != -1:
        return _pp_comma_has_predicate(rem, comma_idx)
    if _FINITE_AUX_RE.search(rem) is not None:
        return True
    words = _WORD_TOKEN_RE.findall(rem)
    return _pp_words_have_predicate(words)


def _has_trailing_predicate(after_ticker: str) -> bool:
    rem = _peel_comma_modifiers(after_ticker).strip(" \t\r\n.,;:)]*_`")
    if not rem or _TARGET_MOD_CLAUSE_START_RE.match(rem) is not None:
        return False
    if _TRAILING_TARGET_ADVERB_RE.fullmatch(rem) is not None or _COLLECTIVE_SUBJECT_START_RE.match(rem) is not None:
        return False
    if _TRAILING_PREP_START_RE.match(rem) is not None:
        return _pp_has_trailing_predicate(rem)
    return bool(re.search(r"[A-Za-z0-9_]", rem))


def _is_clean_ticker_gap(between: str, is_mid: bool) -> bool:
    if is_mid and _CONJ_WORD_RE.fullmatch(between.strip(" \t\r\n,.;:&_`*")) is not None:
        return True
    return not _has_trailing_predicate(between)


def _strip_leading_list_marker(text: str) -> str:
    return _LIST_MARKER_PREFIX_RE.sub("", text)


def _clean_after_last_ticker(
    raw: str,
    tickers: set[str],
    strip_chars: str = "",
) -> tuple[str, list[tuple[int, int, str]]]:
    clean = _strip_dash_modifier(_strip_balanced_delimiters(raw)).strip(strip_chars)
    occs = _find_ticker_occurrences(clean, tickers)
    if occs and ("(" in clean or "[" in clean):
        clean = _strip_dash_modifier(
            _strip_balanced_delimiters(clean, strip_unclosed_after=occs[-1][1])
        ).strip(strip_chars)
        occs = _find_ticker_occurrences(clean, tickers)
    return clean, occs


def _has_clean_ticker_gaps(clean: str, occs: list[tuple[int, int, str]]) -> bool:
    return all(
        _is_clean_ticker_gap(
            clean[occ_e:(occs[idx + 1][0] if idx + 1 < len(occs) else len(clean))],
            idx + 1 < len(occs),
        )
        for idx, (_, occ_e, _) in enumerate(occs)
    )


def _is_prep_target_tail(tail: str, prev_tickers: set[str]) -> bool:
    if _has_decision_or_core_risk(tail):
        return False
    clean, occs = _clean_after_last_ticker(tail, prev_tickers, " \t\r\n,.;:)]*_`")
    if not occs:
        return False
    pre_lead = _strip_leading_list_marker(clean[:occs[0][0]].strip(" \t\r\n*_`"))
    if _PRE_TARGET_LEAD_RE.fullmatch(pre_lead) is None:
        return False
    return _has_clean_ticker_gaps(clean, occs)


def _prev_ends_with_prep_target(
    text: str,
    prev_s: int,
    prev_e: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    raw_prev = text[prev_s:prev_e]
    prep_matches = list(_TARGET_PREP_TAIL_RE.finditer(raw_prev))
    if not prep_matches:
        return False
    prev_tickers = set(_span_tickers(prev_s, prev_e, occurrences))
    for prep_match in reversed(prep_matches):
        if _span_tickers(prev_s + prep_match.end(), prev_e, occurrences):
            if _is_prep_target_tail(raw_prev[prep_match.end():], prev_tickers):
                return True
    return False


def _strip_unclosed_note_prefix(pre_raw: str, clean_cur: str) -> str:
    if not pre_raw or pre_raw[0] not in "([":
        return pre_raw
    if ")" in pre_raw or "]" in pre_raw:
        return pre_raw
    close_ch = ")" if pre_raw[0] == "(" else "]"
    if close_ch in clean_cur:
        return pre_raw
    inner = pre_raw.lstrip("([ \t\r\n*_`").rstrip(": \t\r\n*_`")
    if not inner:
        return ""
    if len(inner) > 25 or re.search(r"[0-9$%]", inner) is not None:
        return pre_raw
    if _ELLIPTICAL_NEG_CONTRAST_RE.search(inner) or _COMMA_CONTRAST_START_RE.match(inner):
        return pre_raw
    if _PRE_NOTE_VERB_RE.search(inner) is not None or _NOTE_PAREN_PREFIX_RE.fullmatch(inner) is None:
        return pre_raw
    return ""


def _has_independent_span_claim(prev_text: str, cur_text: str) -> bool:
    if _has_decision_or_core_risk(cur_text):
        return True
    return _clause_has_claim(cur_text) and not _has_decision_or_core_risk(prev_text)


def _is_bare_target_continuation(
    text: str,
    prev_span: tuple[int, int],
    cur_span: tuple[int, int],
    occurrences: list[tuple[int, int, str]],
) -> bool:
    cur_text = text[cur_span[0]:cur_span[1]].strip()
    if _has_independent_span_claim(text[prev_span[0]:prev_span[1]], cur_text):
        return False
    if not _span_has_predicate_words(text, cur_span[0], cur_span[1], occurrences):
        return True
    has_prep_prev = _prev_ends_with_prep_target(text, prev_span[0], prev_span[1], occurrences)
    if _TOOL_META_PAREN_RE.search(cur_text) is not None and not has_prep_prev:
        return False
    cur_tickers = set(_span_tickers(cur_span[0], cur_span[1], occurrences))
    clean_cur, clean_occs = _clean_after_last_ticker(cur_text, cur_tickers)
    if not clean_occs:
        return True
    pre_raw = _strip_leading_list_marker(clean_cur[:clean_occs[0][0]].strip(" \t\r\n*_`"))
    pre_lead = _strip_unclosed_note_prefix(pre_raw, clean_cur).lstrip("([")
    if _PRE_TARGET_LEAD_RE.fullmatch(pre_lead) is None or (pre_lead and not has_prep_prev):
        return False
    return not _has_trailing_predicate(clean_cur[clean_occs[0][1]:])


def _has_decision_or_core_risk(clause: str) -> bool:
    if _CLAIM_HINT_RE.search(clause) is None:
        return False
    if _EXPLICIT_DECISION_PATTERN.search(clause) or _extract_decision_labels(clause):
        return True
    extracted = _extract_all_fields(clause)
    return any(extracted[field] for field in _CORE_RISK_FIELDS)


def _mask_ticker_spans(
    raw: str,
    seg_s: int,
    seg_e: int,
    occurrences: list[tuple[int, int, str]],
) -> str:
    parts: list[str] = []
    cursor = 0
    for occ_s, occ_e, _ in occurrences:
        if seg_s <= occ_s and occ_e <= seg_e:
            rel_s = occ_s - seg_s
            rel_e = occ_e - seg_s
            if rel_s >= cursor:
                parts.append(raw[cursor:rel_s])
                parts.append("<TICKER>")
                cursor = rel_e
    parts.append(raw[cursor:])
    return "".join(parts)


def _normalize_elliptical_clause(stripped: str) -> str:
    collapsed = " ".join(stripped.split())
    trimmed = (
        _strip_leading_list_marker(_ELL_LEAD_STRIP_RE.sub("", collapsed))
        .lstrip(" \t*_`")
        .rstrip(" \t\r\n.,;!?*_`\"'")
    )
    return _MULTI_TICKER_TOKEN_RE.sub("<TICKER>", trimmed)


def _is_elliptical_trailing_context(tail: str) -> bool:
    cleaned = tail[1:].lstrip() if tail.startswith(",") else tail
    if "<TICKER>" in cleaned or ";" in cleaned:
        return False
    if _ELL_CLAUSE_BREAK_RE.search(cleaned) is not None or _ELLIPTICAL_NEG_CONTRAST_RE.search(cleaned) is not None:
        return False
    comma_idx = _next_non_thousands_comma(cleaned, 0)
    head = cleaned[:comma_idx].strip() if comma_idx != -1 else cleaned
    if _ELL_TRAILING_CONTEXT_RE.fullmatch(head) is None:
        return False
    if comma_idx != -1 and _peel_list_tail(cleaned, comma_idx + 1) != len(cleaned):
        if _peel_comma_modifiers(cleaned[comma_idx:]).strip():
            return False
    return not _pp_has_trailing_predicate(cleaned)


def _matches_elliptical_pattern(norm: str) -> bool:
    if _ELLIPTICAL_BARE_AUX_PATTERN.match(norm) is not None:
        return True
    for pattern in _ELLIPTICAL_CONTINUATION_PATTERNS:
        match = pattern.match(norm)
        if match is None:
            continue
        tail = norm[match.end():].strip()
        if not tail or _is_elliptical_trailing_context(tail):
            return True
    return False


def _is_elliptical_continuation(
    text: str,
    seg_s: int,
    seg_e: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    if not _span_tickers(seg_s, seg_e, occurrences):
        return False
    raw = text[seg_s:seg_e]
    if raw.rstrip().endswith(":") or _has_decision_or_core_risk(raw):
        return False
    masked = _mask_ticker_spans(raw, seg_s, seg_e, occurrences)
    last_ticker_end = masked.rfind("<TICKER>")
    strip_after = (last_ticker_end + len("<TICKER>")) if last_ticker_end != -1 else -1
    stripped = _strip_balanced_delimiters(masked, strip_unclosed_after=strip_after)
    if _ELLIPTICAL_NEG_CONTRAST_RE.search(stripped):
        return False
    return _matches_elliptical_pattern(_normalize_elliptical_clause(stripped))


def _can_split_on_coordinator(
    text: str,
    prev_span: tuple[int, int],
    sep: str,
    cur_span: tuple[int, int],
    occurrences: list[tuple[int, int, str]],
) -> bool:
    if not _span_tickers(prev_span[0], prev_span[1], occurrences):
        return False
    if not _span_tickers(cur_span[0], cur_span[1], occurrences):
        return False
    if _CONTRAST_COORD_RE.search(sep):
        return True
    if not _clause_has_claim(text[prev_span[0]:prev_span[1]].rstrip()) and not _is_elliptical_continuation(
        text, prev_span[0], prev_span[1], occurrences
    ):
        return False
    if _is_elliptical_continuation(text, cur_span[0], cur_span[1], occurrences):
        return False
    return not _is_bare_target_continuation(text, prev_span, cur_span, occurrences)


def _has_occ_in_range(
    occ_starts: list[int],
    occ_ends: list[int],
    start: int,
    end: int,
) -> bool:
    idx = bisect_left(occ_starts, start)
    return idx < len(occ_starts) and occ_ends[idx] <= end


def _filter_ticker_coord_matches(
    matches: list[re.Match[str]],
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> list[re.Match[str]]:
    occ_starts = [occ_s for occ_s, _, _ in occurrences]
    occ_ends = [occ_e for _, occ_e, _ in occurrences]
    kept: list[re.Match[str]] = []
    boundary = end
    for match in reversed(matches):
        if _has_occ_in_range(occ_starts, occ_ends, match.end(), boundary):
            kept.append(match)
            boundary = match.start()
    kept.reverse()
    return kept


def _split_coordinator_spans(
    text: str,
    start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> list[tuple[int, int]]:
    if len(_span_tickers(start, end, occurrences)) <= 1:
        return [(start, end)]
    raw_matches = list(_COORDINATOR_SPLIT_RE.finditer(text, start, end))
    matches = _filter_ticker_coord_matches(raw_matches, end, occurrences)
    if not matches:
        return [(start, end)]
    merged: list[tuple[int, int]] = [(start, matches[0].start())]
    for idx, match in enumerate(matches):
        next_end = matches[idx + 1].start() if idx + 1 < len(matches) else end
        cur_span = (match.end(), next_end)
        if _can_split_on_coordinator(text, merged[-1], match.group(0), cur_span, occurrences):
            merged.append(cur_span)
        else:
            merged[-1] = (merged[-1][0], next_end)
    return merged


def _find_top_level_commas(text: str, start: int, end: int) -> list[int]:
    if text.find(",", start, end) == -1:
        return []
    depth = 0
    commas: list[int] = []
    for match in _TOP_LEVEL_COMMA_SCAN_RE.finditer(text, start, end):
        ch = match.group(0)
        if ch in "([":
            depth += 1
        elif ch in ")]":
            if depth > 0:
                depth -= 1
        elif depth == 0 and not _is_thousands_comma(text, match.start(), end):
            commas.append(match.start())
    return commas


def _can_split_comma_span(
    text: str,
    prev_span: tuple[int, int],
    cur_span: tuple[int, int],
    occurrences: list[tuple[int, int, str]],
) -> bool:
    if not _span_tickers(prev_span[0], prev_span[1], occurrences):
        return False
    if not _span_tickers(cur_span[0], cur_span[1], occurrences):
        return False
    cur_text = text[cur_span[0]:cur_span[1]]
    prev_has_claim = _clause_has_claim(text[prev_span[0]:prev_span[1]]) or _is_elliptical_continuation(
        text, prev_span[0], prev_span[1], occurrences
    )
    if _has_decision_or_core_risk(cur_text) or (
        _clause_has_claim(cur_text) and not _is_bare_target_continuation(text, prev_span, cur_span, occurrences)
    ):
        return prev_has_claim
    if prev_has_claim and _COMMA_CONTRAST_START_RE.match(cur_text.lstrip(" \t\r\n*_`\"'")) is not None:
        return True
    if _is_elliptical_continuation(text, cur_span[0], cur_span[1], occurrences):
        return prev_has_claim
    if _is_elliptical_continuation(text, prev_span[0], prev_span[1], occurrences):
        return not _is_bare_target_continuation(text, prev_span, cur_span, occurrences)
    return False


def _active_comma_segment_indices(
    commas: list[int],
    span_occs: list[tuple[int, int, str]],
) -> list[int]:
    active: list[int] = []
    for occ_s, _, _ in span_occs:
        idx = bisect_left(commas, occ_s)
        if not active or active[-1] != idx:
            active.append(idx)
    return active


def _comma_boundary(commas: list[int], start: int, end: int, b_idx: int) -> int:
    if b_idx == 0:
        return start
    if b_idx <= len(commas):
        return commas[b_idx - 1]
    return end


def _split_comma_spans(
    text: str,
    start: int,
    end: int,
    occurrences: list[tuple[int, int, str]],
) -> list[tuple[int, int]]:
    span_occs = _span_occurrences(start, end, occurrences)
    if len(dict.fromkeys(ticker for _, _, ticker in span_occs)) <= 1:
        return [(start, end)]
    commas = _find_top_level_commas(text, start, span_occs[-1][1])
    if not commas:
        return [(start, end)]
    active = _active_comma_segment_indices(commas, span_occs)
    if len(active) <= 1:
        return [(start, end)]
    merged: list[tuple[int, int]] = [(start, _comma_boundary(commas, start, end, active[0] + 1))]
    for idx in active[1:]:
        b_start = _comma_boundary(commas, start, end, idx)
        b_end = _comma_boundary(commas, start, end, idx + 1)
        merged[-1] = (merged[-1][0], b_start)
        cur_span = (b_start + 1, b_end)
        if _can_split_comma_span(text, merged[-1], cur_span, occurrences):
            merged.append(cur_span)
        else:
            merged[-1] = (merged[-1][0], cur_span[1])
    merged[-1] = (merged[-1][0], end)
    return merged


def _parse_bare_lead_tokens(pre_lead: str) -> list[tuple[str, bool]] | None:
    raw_words = pre_lead.lower().split()
    if len(raw_words) > 4:
        return None
    tokens: list[tuple[str, bool]] = []
    for raw_word in raw_words:
        stripped = raw_word.strip(" \t\r\n'*_`\"")
        has_colon = stripped.endswith(":")
        word_low = stripped.rstrip(",:").strip("'*_`\"")
        if not word_low:
            return None
        tokens.append((word_low, has_colon))
    return tokens


def _is_colon_sublabel_tokens(tokens: list[tuple[str, bool]]) -> bool:
    if not tokens or not tokens[-1][1] or any(has_colon for _, has_colon in tokens[:-1]):
        return False
    if len(tokens) >= 2 and tokens[0][0] in _BARE_LEAD_CONJ_WORDS:
        tokens = tokens[1:]
    label = " ".join(word_low for word_low, _ in tokens)
    if (
        label in _COLON_ADDITIVE_PHRASES
        or _ORDINAL_SUBLABEL_RE.fullmatch(label) is not None
        or _RANK_SUBLABEL_RE.fullmatch(label) is not None
    ):
        return True
    word_low = tokens[0][0]
    return (
        len(tokens) == 1
        and word_low.isalpha()
        and len(word_low) >= 5
        and word_low.endswith("ly")
        and word_low not in _BARE_LEAD_NON_ADV_LY
    )


def _is_bare_lead_word(word_low: str, prev_low: str) -> bool:
    if (
        word_low in _BARE_LEAD_CONJ_WORDS
        or word_low in _BARE_LEAD_ADV_WORDS
        or word_low in _BARE_LEAD_QUANT_WORDS
    ):
        return True
    if word_low == "of":
        return prev_low in _BARE_LEAD_QUANT_WORDS
    if not word_low.isalpha():
        return False
    return len(word_low) >= 5 and word_low.endswith("ly") and word_low not in _BARE_LEAD_NON_ADV_LY


def _is_bare_list_lead(pre_lead: str) -> bool:
    if not pre_lead:
        return True
    tokens = _parse_bare_lead_tokens(pre_lead)
    if tokens is None:
        return False
    if _is_colon_sublabel_tokens(tokens):
        return True
    prev_low = ""
    for word_low, has_colon in tokens:
        if has_colon or not _is_bare_lead_word(word_low, prev_low):
            return False
        prev_low = word_low
    return True


def _is_bare_list_target(
    text: str,
    seg_s: int,
    seg_e: int,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    if not _span_tickers(seg_s, seg_e, occurrences):
        return False
    raw = text[seg_s:seg_e].strip()
    if _has_decision_or_core_risk(raw) or _ELLIPTICAL_NEG_CONTRAST_RE.search(raw):
        return False
    if _TOOL_META_PAREN_RE.search(raw) is not None:
        return False
    tickers = set(_span_tickers(seg_s, seg_e, occurrences))
    clean, occs = _clean_after_last_ticker(raw, tickers)
    if not occs:
        return True
    pre_lead = _strip_unclosed_note_prefix(clean[:occs[0][0]].strip(" \t\r\n,*_`"), clean).lstrip("([")
    if not _is_bare_list_lead(pre_lead):
        return False
    return _has_clean_ticker_gaps(clean, occs)


def _has_list_item_start(text: str) -> bool:
    stripped = text.lstrip()
    return _LIST_START_RE.match(stripped) is not None or _INLINE_LIST_START_RE.search(stripped) is not None


def _detach_trailing_list_marker(
    text: str,
    prev_span: tuple[int, int],
    cur_span: tuple[int, int],
    occurrences: list[tuple[int, int, str]],
    *,
    in_list: bool = False,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    prev_s, prev_e = prev_span
    prev_text = text[prev_s:prev_e]
    if not in_list and not _has_list_item_start(prev_text):
        return None
    if not _is_bare_list_target(text, cur_span[0], cur_span[1], occurrences):
        return None
    match = _TRAILING_LIST_NUM_RE.search(prev_text)
    if match is None:
        return None
    marker_abs = prev_s + match.start("marker")
    if marker_abs <= prev_s:
        return None
    return (prev_s, marker_abs), (marker_abs, cur_span[1])


def _last_list_marker_span_idx(text: str, raw_spans: list[tuple[int, int]]) -> int:
    for idx in range(len(raw_spans) - 1, -1, -1):
        stripped = text[raw_spans[idx][0]:raw_spans[idx][1]].strip()
        if (
            _STANDALONE_LIST_NUM_RE.fullmatch(stripped) is not None
            or _LIST_START_RE.match(stripped) is not None
            or _INLINE_LIST_DOT_END_RE.search(stripped) is not None
            or _TRAILING_CONJ_LIST_NUM_RE.search(stripped) is not None
        ):
            return idx
    return -1


def _has_header_list_boundary(
    text: str,
    raw_spans: list[tuple[int, int]],
    idx: int,
    last_list_idx: int,
) -> bool:
    if idx <= 0:
        return True
    prev_s, prev_e = raw_spans[idx - 1]
    gap = text[prev_e:raw_spans[idx][0]]
    if "\n" in gap or ";" in gap or text[prev_s:prev_e].strip().endswith((":", ";")):
        return True
    if idx + 1 < last_list_idx:
        return True
    if idx + 1 == last_list_idx and last_list_idx + 1 < len(raw_spans):
        next_stripped = text[raw_spans[last_list_idx][0]:raw_spans[last_list_idx][1]].strip()
        return (
            _INLINE_LIST_DOT_END_RE.search(next_stripped) is not None
            or _TRAILING_CONJ_LIST_NUM_RE.search(next_stripped) is not None
        )
    return False


def _should_merge_next_span(
    text: str,
    raw_spans: list[tuple[int, int]],
    idx: int,
    *,
    has_merged: bool,
    in_list: bool,
    last_list_idx: int,
) -> bool:
    cur_s, cur_e = raw_spans[idx]
    cur_stripped = text[cur_s:cur_e].strip()
    if _STANDALONE_LIST_NUM_RE.fullmatch(cur_stripped) is not None:
        if not has_merged or in_list:
            return True
        return _has_header_list_boundary(text, raw_spans, idx, last_list_idx)
    return _INLINE_LIST_DOT_END_RE.search(cur_stripped) is not None


def _merge_list_sentence_spans(
    text: str,
    raw_spans: list[tuple[int, int]],
    occurrences: list[tuple[int, int, str]],
) -> list[tuple[int, int]]:
    if len(raw_spans) <= 1:
        return raw_spans
    last_list_idx = _last_list_marker_span_idx(text, raw_spans)
    merged: list[tuple[int, int]] = []
    in_list = False
    idx = 0
    while idx < len(raw_spans):
        cur_s, cur_e = raw_spans[idx]
        if idx + 1 < len(raw_spans) and _should_merge_next_span(
            text,
            raw_spans,
            idx,
            has_merged=bool(merged),
            in_list=in_list,
            last_list_idx=last_list_idx,
        ):
            cur_e = raw_spans[idx + 1][1]
            idx += 1
        if merged:
            detached = _detach_trailing_list_marker(
                text, merged[-1], (cur_s, cur_e), occurrences, in_list=in_list
            )
            if detached is not None:
                merged[-1], cur_span = detached
                merged.append(cur_span)
                in_list = True
                idx += 1
                continue
        in_list = in_list or _has_list_item_start(text[cur_s:cur_e])
        merged.append((cur_s, cur_e))
        idx += 1
    return merged


def _step_json_delimiter(ch: str, sq: int, cu: int) -> tuple[int, int]:
    if ch == "[":
        return sq + 1, cu
    if ch == "]":
        return (sq - 1 if sq > 0 else 0), cu
    if ch == "{":
        return sq, cu + 1
    return sq, (cu - 1 if cu > 0 else 0)


def _scan_json_span_balance(
    text: str,
    start: int,
    end: int,
    sq: int,
    cu: int,
    in_str: bool,
) -> tuple[int, int, bool, bool]:
    closed = False
    for match in _JSON_TOKEN_SCAN_RE.finditer(text, start, end):
        delim = match.group(1)
        if delim is None:
            if match.group(0) == '"':
                in_str = not in_str
            continue
        if in_str:
            continue
        sq, cu = _step_json_delimiter(delim, sq, cu)
        if sq == 0 and cu == 0:
            closed = True
    return sq, cu, in_str, closed


def _find_json_block_close_idx(
    text: str,
    raw_spans: list[tuple[int, int]],
    start_idx: int,
    open_ch: str,
    open_pos: int,
    occurrences: list[tuple[int, int, str]],
) -> int | None:
    sq, cu = (1, 0) if open_ch == "[" else (0, 1)
    seg_s0, seg_e0 = raw_spans[start_idx]
    sq, cu, in_str, _ = _scan_json_span_balance(text, seg_s0 + open_pos + 1, seg_e0, sq, cu, False)
    last_closed_idx: int | None = None
    limit = min(len(raw_spans), start_idx + 8)
    for j in range(start_idx + 1, limit):
        seg_s, seg_e = raw_spans[j]
        if _span_tickers(seg_s, seg_e, occurrences):
            return last_closed_idx
        sq, cu, in_str, closed = _scan_json_span_balance(text, seg_s, seg_e, sq, cu, in_str)
        if sq == 0 and cu == 0:
            return j
        if closed:
            last_closed_idx = j
    return last_closed_idx


def _json_block_open_info(span_text: str) -> tuple[str, int] | None:
    if "[" not in span_text and "{" not in span_text:
        return None
    stripped = span_text.rstrip()
    if stripped.endswith("[") or _JSON_OPEN_BRACKET_END_RE.search(stripped) is not None:
        return "[", stripped.rfind("[")
    if _JSON_OPEN_BRACE_END_RE.search(stripped) is not None:
        return "{", stripped.rfind("{")
    return None


def _merge_multiline_json_spans(
    text: str,
    raw_spans: list[tuple[int, int]],
    occurrences: list[tuple[int, int, str]],
) -> list[tuple[int, int]]:
    if len(raw_spans) <= 1 or ("[" not in text and "{" not in text):
        return raw_spans
    merged: list[tuple[int, int]] = []
    idx = 0
    while idx < len(raw_spans):
        cur_s, cur_e = raw_spans[idx]
        open_info = _json_block_open_info(text[cur_s:cur_e])
        if open_info is not None:
            open_ch, open_pos = open_info
            end_idx = _find_json_block_close_idx(text, raw_spans, idx, open_ch, open_pos, occurrences)
            if end_idx is not None:
                merged.append((cur_s, raw_spans[end_idx][1]))
                idx = end_idx + 1
                continue
        merged.append((cur_s, cur_e))
        idx += 1
    return merged


def _expand_clause_spans(text: str, occurrences: list[tuple[int, int, str]]) -> list[tuple[int, int]]:
    clause_spans: list[tuple[int, int]] = []
    split_spans = _merge_multiline_json_spans(
        text,
        _split_spans(text, 0, len(text), _SENTENCE_SPLIT_RE),
        occurrences,
    )
    raw_spans = _merge_list_sentence_spans(
        text,
        split_spans,
        occurrences,
    )
    for idx, (raw_s, raw_e) in enumerate(raw_spans):
        s_pos, e_pos = _strip_comparison_header_span(
            text, raw_s, raw_e, occurrences, other_span_context=(raw_spans, idx)
        )
        for coord_s, coord_e in _split_coordinator_spans(text, s_pos, e_pos, occurrences):
            clause_spans.extend(_split_comma_spans(text, coord_s, coord_e, occurrences))
    return clause_spans


@dataclass
class _SegmentTracker:
    segments: dict[str, list[str]] = field(default_factory=dict)
    leading_claims: list[str] = field(default_factory=list)
    first_attributed: str | None = None
    last_attributed: str | None = None
    last_claim_clauses: list[str] = field(default_factory=list)
    last_claim_tickers: set[str] = field(default_factory=set)
    list_item_claim_clauses: list[str] = field(default_factory=list)
    in_list_item: bool = False
    section_header_clause: str | None = None


_SECTION_HDR_WORD = r"[A-Za-z&/][A-Za-z0-9/&_-]{0,22}"
_BARE_DECISION_TITLE_RE = re.compile(
    r"^(?:trades?|watch[\s_-]?lists?|no[\s_-]?trades?)$",
    re.IGNORECASE,
)
_SECTION_HDR_FORBIDDEN_VERB_RE = re.compile(
    r"\b(?:is|was|are|were|be|been|being|remains?|remained|stays?|stayed|"
    r"gets?|got|has|have|had|looks?|seems?|appears?|"
    r"should|must|would|could|will|can|may|might|do|does|did)\b",
    re.IGNORECASE,
)
_DECISION_SECTION_HEADER_RE = re.compile(
    rf"^(?:(?P<hdr>#{{1,6}})[ \t]+|(?:[-*+\u2022]|\d+[.)])[ \t]+)?"
    rf"(?P<md1>{_MD_QUOTE}*)"
    rf"(?:\d+[.)][ \t]+)?"
    rf"(?P<core>(?:{_SECTION_HDR_WORD}[ \t]+){{0,4}}"
    rf"(?:trades?|watch[\s_-]?lists?|no[\s_-]?trades?)"
    rf"(?:[ \t]+{_SECTION_HDR_WORD}){{0,4}})"
    rf"{_MD_QUOTE}*"
    rf"(?P<cnt>[ \t]*(?:\([^)\r\n]{{1,32}}\)|\[[^\]\r\n]{{1,32}}\]|[—–-][ \t]*\d+(?:[ \t]+[A-Za-z_-]+)?))?"
    rf"{_MD_QUOTE}*(?P<colon>:)?{_MD_QUOTE}*$",
    re.IGNORECASE,
)
_AGGREGATE_COLON_COUNT_RE = re.compile(
    rf"[:=]{_MD_QUOTE_WS}*(?P<count>\d+){_MD_QUOTE_WS}*"
    r"(?:securities|tickers?|stocks?|equities|candidates?|results?|items?|names?|companies|"
    r"recommendations?|outcomes?|decisions?|setups?|signals?|opportunities|opportunity|picks?)?[ \t]*.?$",
    re.IGNORECASE,
)
_AGGREGATE_INLINE_COUNT_RE = re.compile(
    r"\b(?P<count>\d+)[*`_]*[ \t]+(?:[A-Za-z_-]+[ \t]+){0,4}"
    r"(?:securities|tickers?|stocks?|equities|candidates?|results?|items?|names?|companies|"
    r"recommendations?|outcomes?|decisions?|setups?|signals?|opportunities|opportunity|picks?|"
    r"classified|identified|marked|rated|assigned|categorized|placed|on|in|for|with)\b",
    re.IGNORECASE,
)
_AGGREGATE_ZERO_BUCKET_RE = re.compile(
    r"\b(?:no|none|zero)[ \t]+(?:of[ \t]+the[ \t]+)?(?:other[ \t]+|remaining[ \t]+|screened[ \t]+|active[ \t]+)?"
    r"(?:securities|tickers?|stocks?|equities|candidates?|results?|items?|setups?|trades?|watch[\s_-]?lists?|"
    r"recommendations?|outcomes?|decisions?|opportunities|picks?)\b",
    re.IGNORECASE,
)


def _has_section_header_marker(match: re.Match[str], core_title: str) -> bool:
    if match.group("hdr") or match.group("cnt") or match.group("colon"):
        return True
    return len(match.group("md1") or "") >= 2 and _BARE_DECISION_TITLE_RE.fullmatch(core_title) is None


def _is_decision_section_header(clause: str) -> bool:
    stripped = clause.strip()
    if not stripped or len(stripped) > 96 or "\n" in stripped:
        return False
    if _SECTION_HDR_FORBIDDEN_VERB_RE.search(stripped) is not None:
        return False
    if len(set(_extract_decision_labels(stripped))) > 1:
        return False
    match = _DECISION_SECTION_HEADER_RE.match(stripped)
    if match is None:
        return False
    return _has_section_header_marker(match, match.group("core").strip())


def _latest_screening_payload(state: Any) -> Mapping[str, Any] | None:
    if state is None:
        return None
    entry = _state_get(state, STATE_SCREENING_KEY)
    if isinstance(entry, Mapping) and isinstance(entry.get("payload"), Mapping):
        return entry["payload"]
    return None


def _screening_bucket_count(screening_payload: Mapping[str, Any], label: str) -> int:
    count_val = screening_payload.get(f"{label}_count")
    if isinstance(count_val, int) and not isinstance(count_val, bool):
        return count_val
    items = screening_payload.get("items")
    if not isinstance(items, list):
        return 0
    return sum(
        1
        for item in items
        if isinstance(item, Mapping) and item.get("status") == "ok" and item.get("decision") == label
    )


def _extract_aggregate_bucket_count(clause: str) -> int | None:
    colon_match = _AGGREGATE_COLON_COUNT_RE.search(clause)
    if colon_match is not None:
        return int(colon_match.group("count"))
    inline_match = _AGGREGATE_INLINE_COUNT_RE.search(clause)
    if inline_match is not None:
        return int(inline_match.group("count"))
    if _AGGREGATE_ZERO_BUCKET_RE.search(clause) is not None:
        return 0
    return None


def _is_aggregate_screening_clause(state: Any, clause: str) -> bool:
    extracted = _extract_all_fields(clause)
    if any(extracted[field_name] for field_name in _VERIFIED_FIELDS):
        return False
    distinct_labels = set(_extract_decision_labels(clause))
    if not distinct_labels:
        return False
    screening_payload = _latest_screening_payload(state)
    if len(distinct_labels) >= 2:
        return screening_payload is not None or (state is not None and len(_collect_ticker_candidates(state)) >= 2)
    if screening_payload is None:
        return False
    label = next(iter(distinct_labels))
    claimed_count = _extract_aggregate_bucket_count(clause)
    if claimed_count is None:
        return False
    actual_count = _screening_bucket_count(screening_payload, label)
    if claimed_count == 0:
        return actual_count == 0
    return 0 < claimed_count <= actual_count


def _start_decision_section(tracker: _SegmentTracker, clause: str) -> None:
    tracker.last_attributed = None
    tracker.last_claim_clauses = []
    tracker.list_item_claim_clauses = []
    tracker.in_list_item = False
    tracker.section_header_clause = clause


def _should_close_section_header(tracker: _SegmentTracker, clause: str, is_list_item: bool) -> bool:
    if tracker.last_attributed is None or is_list_item:
        return False
    if tracker.in_list_item:
        return True
    return bool(_extract_decision_labels(clause))


def _apply_section_header_to_tickers(
    tracker: _SegmentTracker,
    tickers: list[str],
    clause: str,
    is_list_item: bool,
) -> None:
    if tracker.section_header_clause is None:
        return
    if _should_close_section_header(tracker, clause, is_list_item):
        tracker.section_header_clause = None
        return
    header = tracker.section_header_clause
    for ticker in tickers:
        _extend_unique_clauses(tracker.segments.setdefault(ticker, []), [header])


def _flush_leading_claims(tracker: _SegmentTracker, first_ticker: str) -> list[str]:
    if not tracker.leading_claims:
        return []
    flushed = list(tracker.leading_claims)
    tracker.segments.setdefault(first_ticker, []).extend(flushed)
    tracker.leading_claims.clear()
    return flushed


def _extend_unique_clauses(bucket: list[str], clauses: list[str]) -> None:
    for item in clauses:
        if item not in bucket:
            bucket.append(item)


def _update_list_item_claims(
    tracker: _SegmentTracker,
    clause: str,
    flushed: list[str],
    is_elliptical: bool,
    is_list_item: bool,
) -> None:
    if is_list_item:
        tracker.in_list_item = True
    if not tracker.in_list_item:
        return
    if _has_decision_or_core_risk(clause) or (
        _clause_has_claim(clause) and (is_list_item or not tracker.list_item_claim_clauses)
    ):
        tracker.list_item_claim_clauses = [*flushed, clause]
    elif _clause_has_claim(clause):
        tracker.list_item_claim_clauses.append(clause)
    elif is_list_item and not is_elliptical:
        tracker.list_item_claim_clauses = []


def _update_last_claim_clauses(
    tracker: _SegmentTracker,
    clause: str,
    tickers: list[str],
    flushed: list[str],
    is_elliptical: bool,
    is_list_item: bool,
) -> None:
    if _has_decision_or_core_risk(clause):
        tracker.last_claim_clauses = [*flushed, clause]
        tracker.last_claim_tickers = set(tickers)
    elif _clause_has_claim(clause):
        if tracker.last_claim_clauses and tracker.last_claim_tickers.intersection(tickers):
            tracker.last_claim_clauses.append(clause)
            tracker.last_claim_tickers.update(tickers)
        else:
            tracker.last_claim_clauses = [*flushed, clause]
            tracker.last_claim_tickers = set(tickers)
    elif is_elliptical and tracker.last_claim_clauses:
        tracker.last_claim_tickers.update(tickers)
    else:
        tracker.last_claim_clauses = []
        tracker.last_claim_tickers = set()
    _update_list_item_claims(tracker, clause, flushed, is_elliptical, is_list_item)


def _is_bare_list_continuation(
    text: str,
    seg_s: int,
    seg_e: int,
    clause: str,
    occurrences: list[tuple[int, int, str]],
) -> bool:
    stripped = clause.lstrip()
    match = _LIST_START_RE.match(stripped)
    if match is None:
        return False
    offset = (len(clause) - len(stripped)) + match.end()
    lead_ws = len(text[seg_s:seg_e]) - len(text[seg_s:seg_e].lstrip())
    body_s = seg_s + lead_ws + offset
    if body_s >= seg_e:
        return False
    return _is_bare_list_target(text, body_s, seg_e, occurrences)


def _is_list_elliptical_clause(
    tracker: _SegmentTracker,
    text: str,
    seg_s: int,
    seg_e: int,
    clause: str,
    occurrences: list[tuple[int, int, str]],
    is_list_item: bool,
) -> bool:
    if not is_list_item or not tracker.list_item_claim_clauses:
        return False
    if _is_elliptical_continuation(text, seg_s, seg_e, occurrences):
        return True
    has_core_claim = any(_has_decision_or_core_risk(item) for item in tracker.list_item_claim_clauses)
    if not has_core_claim and _clause_has_claim(clause):
        return False
    return _is_bare_list_continuation(text, seg_s, seg_e, clause, occurrences)


def _record_ticker_clause(
    tracker: _SegmentTracker,
    text: str,
    seg_s: int,
    seg_e: int,
    clause: str,
    occurrences: list[tuple[int, int, str]],
) -> None:
    tickers = _span_tickers(seg_s, seg_e, occurrences)
    is_list_item = _has_list_item_start(clause)
    is_list_elliptical = _is_list_elliptical_clause(
        tracker, text, seg_s, seg_e, clause, occurrences, is_list_item
    )
    is_elliptical = is_list_elliptical or _is_elliptical_continuation(text, seg_s, seg_e, occurrences)
    inherited = (
        tracker.list_item_claim_clauses
        if is_list_elliptical
        else (tracker.last_claim_clauses if is_elliptical else [])
    )
    flushed = _flush_leading_claims(tracker, tickers[0]) if tracker.first_attributed is None else []
    _apply_section_header_to_tickers(tracker, tickers, clause, is_list_item)
    for ticker in tickers:
        bucket = tracker.segments.setdefault(ticker, [])
        if inherited:
            _extend_unique_clauses(bucket, inherited)
        bucket.append(clause)
    tracker.first_attributed = tracker.first_attributed or tickers[0]
    tracker.last_attributed = tickers[-1]
    _update_last_claim_clauses(tracker, clause, tickers, flushed, is_elliptical, is_list_item)


def _record_tickerless_claim(tracker: _SegmentTracker, clause: str) -> None:
    if tracker.last_attributed is not None:
        tracker.segments[tracker.last_attributed].append(clause)
        if tracker.last_claim_clauses:
            tracker.last_claim_clauses.append(clause)
        if tracker.list_item_claim_clauses:
            tracker.list_item_claim_clauses.append(clause)
    else:
        tracker.leading_claims.append(clause)


def _record_tickerless_span(tracker: _SegmentTracker, clause: str, state: Any = None) -> None:
    if not _clause_has_claim(clause):
        if _has_list_item_start(clause):
            tracker.in_list_item = True
        elif tracker.section_header_clause is not None and _is_decision_section_header(clause):
            _start_decision_section(tracker, clause)
        return
    extracted = _extract_all_fields(clause)
    has_verified_num = any(extracted[field_name] for field_name in _VERIFIED_FIELDS)
    if not has_verified_num and _is_decision_section_header(clause):
        _start_decision_section(tracker, clause)
        return
    if not has_verified_num and _is_aggregate_screening_clause(state, clause):
        return
    _record_tickerless_claim(tracker, clause)


def _build_ticker_segments(
    text: str,
    occurrences: list[tuple[int, int, str]],
    state: Any = None,
) -> dict[str, list[str]]:
    tracker = _SegmentTracker()
    for seg_s, seg_e in _expand_clause_spans(text, occurrences):
        clause = text[seg_s:seg_e].strip()
        if not clause:
            continue
        if _span_tickers(seg_s, seg_e, occurrences):
            _record_ticker_clause(tracker, text, seg_s, seg_e, clause, occurrences)
        else:
            _record_tickerless_span(tracker, clause, state=state)
    if tracker.leading_claims and occurrences:
        target = tracker.first_attributed or occurrences[0][2]
        tracker.segments[target] = tracker.leading_claims + tracker.segments.get(target, [])
    return tracker.segments


def _verify_multi_ticker(
    state: Any,
    text: str,
    occurrences: list[tuple[int, int, str]],
    *,
    raw_text: str | None = None,
) -> Optional[LlmResponse]:
    segments = _build_ticker_segments(text, occurrences, state=state)
    check_missing = _state_get(state, STATE_LAST_TOOL_KEY) != "run_screening"
    all_issues: list[_Issue] = []
    all_truths: list[_GroundTruth] = []
    annotated_truths: list[_GroundTruth] = []
    ungrounded_tickers: list[str] = []
    affected_tickers: list[str] = []

    for ticker, parts in segments.items():
        segment_text = "\n".join(parts)
        truth = _lookup_truth_for_ticker(state, ticker)
        if truth is None:
            issues = _check_ungrounded_claims(segment_text)
            if issues:
                ungrounded_tickers.append(ticker)
        else:
            all_truths.append(truth)
            issues = _verify_against_truth(segment_text, truth, check_missing_secondary=check_missing)
            if issues:
                annotated_truths.append(truth)
        if issues:
            all_issues.extend(issues)
            affected_tickers.append(ticker)

    if not all_issues:
        return None
    action = "replaced" if any(issue.severity == "replace" for issue in all_issues) else "annotated"
    _emit_guardrail_log(action=action, issues=all_issues, ticker=",".join(affected_tickers), run_id=None)
    if action == "replaced":
        blocks = [_render_verbatim_summary(item) for item in all_truths]
        blocks.extend(_render_ungrounded_notice(state, item) for item in ungrounded_tickers)
        return _build_text_response("\n\n".join(blocks))
    output_text = text if raw_text is None else raw_text
    blocks = [_render_verified_numbers_block(item) for item in annotated_truths]
    return _build_text_response(f"{output_text.rstrip()}\n\n" + "\n\n".join(blocks))


def _is_grounded_tickerless_screening_summary(state: Any, text: str) -> bool:
    if _latest_screening_payload(state) is None:
        return False
    extracted = _extract_all_fields(text)
    if any(extracted[field_name] for field_name in _VERIFIED_FIELDS):
        return False
    for seg_s, seg_e in _split_spans(text, 0, len(text), _SENTENCE_SPLIT_RE):
        clause = text[seg_s:seg_e].strip()
        if not clause or not _clause_has_claim(clause):
            continue
        if not (_is_decision_section_header(clause) or _is_aggregate_screening_clause(state, clause)):
            return False
    return True


def _handle_ungrounded_text(state: Any, text: str, mentioned: list[str]) -> Optional[LlmResponse]:
    if not mentioned and _is_grounded_tickerless_screening_summary(state, text):
        return None
    issues = _check_ungrounded_claims(text)
    if not issues:
        return None
    last_error = _state_get(state, STATE_LAST_ERROR_KEY)
    err_ticker = _normalize_ticker(last_error.get("ticker")) if isinstance(last_error, Mapping) else None
    notice_ticker = mentioned[0] if len(mentioned) == 1 else None
    err_matched = bool(err_ticker and re.search(rf"\b{re.escape(err_ticker)}\b", text, re.IGNORECASE))
    log_ticker = notice_ticker or (err_ticker if err_matched else None)
    _emit_guardrail_log(action="replaced", issues=issues, ticker=log_ticker, run_id=None)
    return _build_text_response(_render_ungrounded_notice(state, log_ticker))


ALLOWED_FORSETI_TOOLS: frozenset[str] = frozenset(
    {
        "analyze_ticker",
        "get_ticker",
        "get_ticker_evidence",
        "get_run",
        "run_screening",
        "list_universe",
    }
)
_SINGLE_POS_ARG_PARAM: dict[str, str] = {
    "analyze_ticker": "ticker",
    "get_ticker": "symbol",
    "get_ticker_evidence": "symbol",
    "get_run": "run_id",
}
_TOOL_CODE_BLOCK_RE = re.compile(
    r"^\s*(?:"
    r"```(?:tool_code|python)?[ \t]*\r?\n(?P<fenced>[\s\S]*?)\r?\n[ \t]*```"
    r"|tool_code[ \t]*\r?\n(?P<bare>[\s\S]*?)"
    r")\s*$",
    re.IGNORECASE,
)


def _unwrap_ast_tool_call(node: ast.AST) -> tuple[str, ast.Call] | None:
    if not isinstance(node, ast.Call):
        return None
    if (
        isinstance(node.func, ast.Name)
        and node.func.id == "print"
        and len(node.args) == 1
        and not node.keywords
    ):
        return _unwrap_ast_tool_call(node.args[0])
    tool_name: str | None = None
    if isinstance(node.func, ast.Name):
        tool_name = node.func.id
    elif (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in {"default_api", "forseti_api", "api"}
    ):
        tool_name = node.func.attr
    if tool_name not in ALLOWED_FORSETI_TOOLS or tool_name is None:
        return None
    return tool_name, node


def _extract_ast_call_args(tool_name: str, call_node: ast.Call) -> dict[str, Any] | None:
    args_dict: dict[str, Any] = {}
    if call_node.args:
        param_name = _SINGLE_POS_ARG_PARAM.get(tool_name)
        if len(call_node.args) != 1 or param_name is None:
            return None
        pos_val = ast.literal_eval(call_node.args[0])
        if not isinstance(pos_val, str):
            return None
        args_dict[param_name] = pos_val
    for kw in call_node.keywords:
        if kw.arg is None:
            return None
        val = ast.literal_eval(kw.value)
        if val is not None and not isinstance(val, (str, int, float, bool)):
            return None
        if val is not None:
            args_dict[kw.arg] = val
    return args_dict


def _coerce_text_tool_call(text: str) -> Optional[LlmResponse]:
    """Convert a Gemini text-mode `tool_code` snippet into a structured ADK FunctionCall."""
    match = _TOOL_CODE_BLOCK_RE.match(text)
    if match is None:
        return None
    expr_body = (match.group("fenced") or match.group("bare") or "").strip()
    if not expr_body:
        return None
    try:
        parsed = ast.parse(expr_body, mode="eval")
        unwrapped = _unwrap_ast_tool_call(parsed.body)
        if unwrapped is None:
            return None
        tool_name, call_node = unwrapped
        args_dict = _extract_ast_call_args(tool_name, call_node)
    except (SyntaxError, ValueError):
        return None
    if args_dict is None:
        return None
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id=f"call_{uuid.uuid4().hex[:12]}",
                        name=tool_name,
                        args=args_dict,
                    )
                )
            ],
        )
    )


def _is_non_partial_without_function_call(llm_response: LlmResponse) -> bool:
    if getattr(llm_response, "partial", False):
        return False
    get_calls = getattr(llm_response, "get_function_calls", None)
    if callable(get_calls) and get_calls():
        return False
    content = getattr(llm_response, "content", None)
    parts = getattr(content, "parts", None) or []
    return not any(getattr(part, "function_call", None) is not None for part in parts)


def _synthesize_last_error_fallback(state: Any, llm_response: LlmResponse) -> Optional[LlmResponse]:
    """Provide a grounded error summary when the model returns empty content right after a 4xx/5xx tool error."""
    if state is None or not _is_non_partial_without_function_call(llm_response):
        return None
    last_error = _state_get(state, STATE_LAST_ERROR_KEY)
    if not isinstance(last_error, Mapping):
        return None
    tool_name = str(last_error.get("tool") or "")
    if not tool_name or _state_get(state, STATE_LAST_TOOL_KEY) != tool_name:
        return None
    err_ticker = _normalize_ticker(last_error.get("ticker"))
    if err_ticker:
        return _build_text_response(
            f"Forseti API tool `{tool_name}` returned an error for `{err_ticker}` "
            "(ticker not found or invalid ticker symbol). Use `list_universe` to check supported tickers."
        )
    err_run_id = last_error.get("run_id")
    if isinstance(err_run_id, str) and err_run_id.strip():
        return _build_text_response(
            f"Forseti API tool `{tool_name}` returned an error for run ID `{err_run_id.strip()}` "
            "(execution trace not found)."
        )
    return _build_text_response(
        f"Forseti API tool `{tool_name}` returned an error and could not complete the request."
    )


def after_model_callback(
    callback_context: Any,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Verify model text against cached API results and remediate altered/invented outputs."""
    state = getattr(callback_context, "state", None)
    text = _extract_response_text(llm_response)
    if text is None:
        return _synthesize_last_error_fallback(state, llm_response)

    coerced_call = _coerce_text_tool_call(text)
    if coerced_call is not None:
        return coerced_call

    if state is None:
        return None

    scan_text = _normalize_horizontal_markdown_tables(text)
    candidates = _collect_ticker_candidates(state)
    occurrences = _find_ticker_occurrences(scan_text, candidates)
    mentioned = list(dict.fromkeys(ticker for _, _, ticker in occurrences))
    if len(mentioned) > 1 or (
        len(mentioned) == 1 and _state_get(state, STATE_LAST_TOOL_KEY) == "run_screening"
    ):
        return _verify_multi_ticker(state, scan_text, occurrences, raw_text=text)

    truth = _resolve_single_ticker_truth(state, scan_text, mentioned)
    if truth is None:
        return _handle_ungrounded_text(state, scan_text, mentioned)

    issues = _verify_against_truth(scan_text, truth)
    if not issues:
        return None

    action = "replaced" if any(issue.severity == "replace" for issue in issues) else "annotated"
    _emit_guardrail_log(action=action, issues=issues, ticker=truth.ticker, run_id=truth.run_id)
    if action == "replaced":
        return _build_text_response(_render_verbatim_summary(truth))
    return _build_text_response(f"{text.rstrip()}\n\n{_render_verified_numbers_block(truth)}")
