# `/screening` & Upstream Pipeline Root-Cause Assessment and Hardening Summary

This document summarizes the end-to-end root-cause assessment and hardening changes across `/screening` and its upstream data ingestion, RAG, and agentic analysis pipelines. It distinguishes **issues fixable in our codebase/configuration** from **legitimate external or operational data gaps**.

---

## 1. Architecture Clarification

Understanding where each error, warning, or diagnostic note originates requires separating two execution paths:

1. **Deterministic `/screening` path (`GET /screening`, `GET /screening?verbose=true`)**
   - `app/main.py` (`read_screening`, `operation_id="run_screening"`) delegates to `run_screening` in `app/services/screening.py`.
   - `run_screening` queries active securities (`list_active_securities`) and directly invokes the deterministic rule engine `analyzer_module.analyze(...)` (`app/services/analyzer.py`), **never** reading `Settings.PIPELINE_MODE` and **never** invoking `AgenticPipeline` or `AgenticAnalysisWorkflow`.
   - Consequently, `/screening` directly surfaces deterministic data-gate and rule outcomes (`"no_price_data"`, `"insufficient_price_data"`, `"stale_price_data"`, `"no_technical_features"`, `"no_fundamentals"`, `"no_earnings_data"`, `checklist_score`, `DecisionDiagnosis`, `reasons`, `time_stop_at`, and per-ticker runtime exceptions via `_to_error_item`).

2. **Upstream Ingestion, RAG, Evidence & Agentic Analysis Pipeline (`POST /analyze`, `GET /ticker/{symbol}/evidence`)**
   - `POST /analyze` (`app/main.py`: `analyze`) calls `select_pipeline(...)` in `app/services/pipeline.py`, routing to either `LinearPipeline` (`analyze_request`) or `AgenticPipeline` (`agents/orchestration/workflow.py`: `AgenticAnalysisWorkflow` + `agents/orchestration/blackboard.py`).
   - `GET /ticker/{symbol}/evidence` (`app/main.py`: `ticker_evidence`) calls `build_evidence(...)` (`app/rag/evidence.py`), which queries `app/rag/retrieval.py` (`retrieve`) and synthesizes output via `app/rag/synthesis.py` (`synthesize`).
   - Structured and RAG ingestion live under `app/ingestion/*` (`fundamentals.py`, `earnings.py`, etc.) and `app/rag/*` (`pipeline.py`, `ingestion/edgar.py`, `ingestion/news.py`, `ingestion/earnings.py`, `retrieval.py`, `synthesis.py`).
   - Notes and reason codes such as `"source_types_missing"`, `"insufficient_coverage"`, `"missing_information"` (`"missing information"`), and `"assessment_invalid"` originate in this upstream ingestion/RAG/context/agentic layer rather than in `run_screening` itself.

---

## 2. Root-Cause Classification Matrix

| Error / Note / Warning | Primary Modules | Fixable Root Causes on Our Side | Legitimate External / Operational Data Gaps |
| :--- | :--- | :--- | :--- |
| **`"insufficient_coverage"`** | `app/domain/technical_facts.py`, `app/services/technical_context.py`, `app/services/technical_analyst.py` | Event-conditional/optional `None` facts (`days_since_sma_cross`, `days_to_earnings`) and `<220`-bar `sma200_slope_20d_pct` were unconditionally placed into `required_facts_missing`. | Newly listed equities with genuinely `<200` trading days (missing `dist_sma200_pct`, etc.) or stale price bars (`bars_stale=True`) when the DB has not been refreshed. |
| **`"assessment_invalid"`** | `app/services/technical_policy.py`, `app/services/fundamental_policy.py`, `agents/orchestration/workflow.py`, `app/services/technical_analyst.py`, `app/services/fundamental_analyst.py`, `app/schemas/critique.py`, `app/services/critique_context.py`, `app/services/critic.py`, `app/services/synthesis_context.py`, `app/services/decision_synthesizer.py` | (1) Clean `insufficient_data` short-circuits were conflated with `"assessment_invalid"`; (2) `TechnicalAnalyst` numeric tolerances, comma-thousands regex, and directional negative `%` matching caused false rejections; (3) `FundamentalAnalyst` repeated citations tripped policy duplicate checks; (4) `Critic` lacked `known_metric_ids` and a retry loop; (5) `DecisionSynthesizer` checked `thesis` against `""`, lacked deterministic context/reason/diagnosis sources, and flagged domain identifiers (`10-K`, `50-day`, `RSI-14`, `2026`). | Genuine upstream LLM/Vertex AI outages (`provider_error:*`) after retries, or genuinely ungrounded/malformed model outputs that still fail schema/citation/numeric validation after retry. |
| **`"source_types_missing"`** (+ `GET /ticker/{symbol}/evidence` `fail_loud=False`) | `app/rag/ingestion/edgar.py`, `app/rag/ingestion/news.py`, `app/rag/pipeline.py`, `app/db/repository.py`, `app/services/fundamental_context.py`, `app/rag/retrieval.py`, `app/rag/synthesis.py` | (1) EDGAR inspected only the newest 8-K (routine 8-Ks masked Item 2.02) and never fetched Exhibit 99.1; (2) `10-K/A` & `10-Q/A` masked `10-K`/`10-Q`; (3) brittle Part II Item 1A / MD&A regexes and unthrottled SEC HTTP calls; (4) `_parse_yf_news` crashed on explicit `None` nested dicts and `robotics` used `"IRBT"`; (5) `_stored_source_types` omitted the 365-day `published_after` window used by `retrieve_diverse`; (6) `rag/pipeline.py` ignored `EARNINGS_TRANSCRIPT_URL_TEMPLATE`; (7) `rag/synthesis.py` ignored `fail_loud=False`. | Un-ingested RAG corpus before `make ingest-rag`; unset opt-in `EARNINGS_TRANSCRIPT_URL_TEMPLATE` (no free unauthenticated transcript API bundled); non-SEC filers / foreign ADRs without CIKs or standard US filing items; transient upstream HTTP/LLM outages after retry/backoff. |
| **`"no data"` / `no_*_data` / `missing_metric:*`** | `app/ingestion/fundamentals.py`, `app/ingestion/earnings.py`, `app/settings.py`, `docker-compose.yml`, `app/db/repository.py`, `app/services/analyzer.py`, `app/services/checklist.py`, `app/services/decision_diagnosis.py`, `app/schemas/screening.py`, `app/services/screening.py` | (1) Narrow XBRL GAAP tag lists & unshared tag map in `checklist.py`; (2) FY-only projection skipped `10-Q`-only filers & unaligned YTD subtraction; (3) `docker-compose.yml` empty `ALPHA_VANTAGE_API_KEY` override & silent partial earnings fallback; (4) missing `as_of_date` filtering in `repository.py`/`analyzer.py` & `date.min` past-earnings check; (5) `checklist.py` & `decision_diagnosis.py` dropped `missing_metric:*`, `no_vix`, and `checklist_score`; (6) `/screening?verbose=true` omitted `reasons` and `time_stop_at`. | Empty/un-ingested local DB prior to `make ingest` / `make ingest-earnings`; `<200`-day newly listed IPOs (`insufficient_price_data`); companies with genuinely unannounced future earnings dates (`no_earnings_data` / `no_upcoming_earnings`); non-SEC filers without CIKs; Alpha Vantage `EARNINGS_CALENDAR` requiring a premium key when `EARNINGS_FALLBACK_ENABLED=false`. |
| **`"missing information"` (`missing_information`)** | `app/services/fundamental_context.py`, `app/services/fundamental_analyst.py`, `app/services/technical_analyst.py` | (1) `required_metrics_missing` only checked `FundamentalObservation` series, ignoring non-null `deterministic_result.metrics`; (2) `_fallback_result` injected `missing_information` on `provider_error:*` and `malformed_json` failures. | Genuine absence of both `FundamentalObservation` series and non-null snapshot metrics, or true `insufficient_evidence` / `insufficient_coverage` short-circuits. |

---

## 3. Detailed Findings & Hardening Fixes

### 3.1 `"insufficient_coverage"`

#### Fixable on Our Side
- **Root Cause**: `_build_coverage` in `app/services/technical_context.py` previously treated every `TechnicalFact` whose `value` was `None` as a missing *required* fact (`required_facts_missing`). However, `build_technical_facts` (`app/domain/technical_facts.py`) emits event-conditional facts—`days_since_sma_cross` (`None` whenever SMA-50 and SMA-200 did not cross within the loaded bar history) and `days_to_earnings` (`None` whenever no future `EarningsEvent` is scheduled)—as well as `sma200_slope_20d_pct` (requiring `220` bars even when `200`-bar SMA-200 is available). Any steadily trending stock without a recent crossover or future earnings date therefore triggered `TechnicalAnalyst._coverage_insufficient` (`app/services/technical_analyst.py`) and short-circuited with `reason_codes=["insufficient_coverage"]`.
- **Hardening Implemented**:
  - `app/domain/technical_facts.py`: Defined `OPTIONAL_TECHNICAL_FACTS = frozenset({"days_since_sma_cross", "days_to_earnings"})`, `SMA200_SLOPE_MIN_BARS = SMA_LONG + SMA200_SLOPE_LOOKBACK_DAYS` (`220`), and `is_required_technical_fact(fact_name, *, bar_count)`.
  - `app/services/technical_context.py`: Updated `_build_coverage` to filter `required_facts_missing` through `is_required_technical_fact(fact.name, bar_count=len(bars))`, keeping core 200-bar indicators required (e.g., `dist_sma50_pct`, `dist_sma200_pct`) while excluding event-conditional and `<220`-bar slope facts.

#### Legitimate External / Operational Gaps
- Tickers with fewer than 200 trading days (newly listed equities) or stale price bars (`bars_stale=True` when ingestion has not run recently) still legitimately populate `required_facts_missing` / `bars_stale` and trigger `insufficient_coverage`.

---

### 3.2 `"assessment_invalid"`

#### Fixable on Our Side
1. **Conflation of `insufficient_data` with `"assessment_invalid"`**
   - **Root Cause**: When `FundamentalAnalyst` or `TechnicalAnalyst` cleanly short-circuited with `status="insufficient_data"` (`reason_codes=["insufficient_evidence"]` or `["insufficient_coverage"]`), `validation.accepted` was `False`, causing policy and workflow layers to unconditionally append `"assessment_invalid"`.
   - **Hardening Implemented**:
     - `app/services/technical_policy.py`: Added `_is_clean_insufficient_data(assessment_status, reason_codes)` (`assessment_status == "insufficient_data" and set(reason_codes) <= {"insufficient_coverage"}`) and updated `_resolve_applied_adjustment` so clean insufficient-data short-circuits do not append `"assessment_invalid"`.
     - `app/services/fundamental_policy.py`: Added `_is_clean_insufficient_data(assessment_status, reason_codes)` (`assessment_status == "insufficient_data" and set(reason_codes) <= {"insufficient_evidence"}`) with the same distinction.
     - `agents/orchestration/workflow.py`: Updated `_record_fundamental_steps_from_state` and `_record_technical_steps_from_state` to record trace degradation reason `"insufficient_evidence"` / `"insufficient_coverage"` on clean `insufficient_data` outcomes while keeping `"assessment_invalid"` for `failed`, citation violations, or provider/parse errors.

2. **`TechnicalAnalyst` Numeric Grounding False Rejections**
   - **Root Cause**: Tight rounding tolerances (`0.0001` raw / `0.01%`), failure to parse comma-grouped thousands (`1,250.50` split into `250.50`), and sign-strict matching on negative `pct` facts expressed with directional prose (e.g., `"5.23% below SMA-50"` for `dist_sma50_pct = -0.0523`) caused valid analyst outputs to fail `validate_technical_assessment` with `uncited_numeric_claim` and immediately fall back without retry.
   - **Hardening Implemented** (`app/services/technical_analyst.py`):
     - Calibrated `_RAW_VALUE_TOLERANCE = 0.01` and `_PERCENT_TOLERANCE = 0.055` for standard 1–2 decimal rounding.
     - Updated `_DECIMAL_OR_PERCENT_CLAIM` to parse comma-separated thousands (`\d{1,3}(?:,\d{3})+`) while continuing to ignore bare integers (such as `50` in `"50-day SMA"` or `20` in `"swing_low_20"`).
     - Added `_ClaimNumber`, `_DOWNWARD_WORDING`, `_DIRECTION_WINDOW`, `_extract_claim_numbers`, and updated `_number_matches_fact` (gating `fraction_match` on `not claim_number.is_percent`) so unsigned percentages match negative `pct` facts **only** when downward wording (`below`, `down`, `drawdown`, `drop`, `decline`, `under`) is present nearby, preserving rejection of wrong-sign or hallucinated numbers.

3. **`FundamentalAnalyst` Duplicate Citation Policy Rejections**
   - **Root Cause**: Repeated `metric_ids` or `chunk_ids` across/within findings triggered `FundamentalPolicy._has_duplicate_citations` (`duplicate_evidence_detected` + `assessment_invalid`).
   - **Hardening Implemented** (`app/services/fundamental_analyst.py`): Added `_normalize_citations` and `_deduplicate_finding_bucket` on parsed `FundamentalAssessmentResponse` prior to `validate_fundamental_assessment`, preserving `FundamentalPolicy`'s strict validation contract while deduplicating redundant LLM citations.

4. **`Critic` Missing Baseline `metric_ids` & Missing Retry Loop**
   - **Root Cause**: `Critic._available_metric_ids` only collected `metric_ids` present in `analyst_views[*].findings`, omitting deterministic/context metric IDs and triggering false `unknown_metric_citation` rejections. Additionally, `Critic.review` broke out of its loop without retrying on `ValidationError`, `JSONDecodeError`, or rejected validation.
   - **Hardening Implemented**:
     - `app/schemas/critique.py`: Added optional `known_metric_ids: list[str] = Field(default_factory=list)` to `CritiqueRequest`.
     - `app/services/critique_context.py`: Added `_fundamental_metric_ids` and `_collect_known_metric_ids` so `build_critique_request` populates `known_metric_ids` from the fundamental context, analyst views, and explicit extras.
     - `app/services/critic.py`: Included `request.known_metric_ids` in `_available_metric_ids` and added retry continuation (`if attempt < self.max_retries: continue`) in `Critic.review` across parse/schema errors and rejected `validate_critique` responses.

5. **`DecisionSynthesizer` `synthesis_fallback` False Rejections**
   - **Root Cause**: `_has_unsupported_numeric_claim` validated `response.thesis` against `""`, guaranteeing rejection whenever `thesis` contained any number. Furthermore, `_source_text_by_citation` omitted `request.reasons` and `request.diagnosis`, `synthesis_context.py` excluded deterministic rule/diagnosis/checklist metric IDs, and `_NUMBER_PATTERN` flagged numbers inside domain identifiers/dates (`10-K`, `50-day`, `RSI-14`, `2026`).
   - **Hardening Implemented**:
     - `app/services/synthesis_context.py`: Added `_deterministic_metric_ids` (used by `_known_metric_ids`) to include deterministic reason prefixes, `diagnosis.rule_id` (`diagnosis:<rule_id>`), `checklist_score`, and `checklist_score:<as_of_date>`.
     - `app/services/decision_synthesizer.py`:
       - Updated `_has_unsupported_numeric_claim` to validate `response.thesis` against `_full_request_context_text(request)` (reasons, warnings, critic findings, diagnosis texts, analyst views, critic objections, supplemental chunks, and rendered risk block).
       - Extended `_source_text_by_citation` via `_add_reason_sources`, `_add_diagnosis_sources`, and `_add_critic_objection_sources`.
       - Added `_DOMAIN_IDENTIFIER_PATTERN` in `_extract_numeric_claims` so ISO dates (`YYYY-MM-DD`), year ranges (`2025-2026`), year-month tokens (`2026-05`), SEC form names including plurals (`10-K`, `10-Ks`, `10-Q`, `8-K`, `20-F`, `6-K`), hyphenated and space-separated indicator names (`RSI-14`, `SMA-50`, `SMA 50`, `RSI 14`), lookback spans (`50-day`, `200-day`), and standalone calendar years are excluded from numeric-claim mismatches.

#### Legitimate External / Operational Gaps
- Persistent upstream Vertex AI / Gemini failures (`provider_error:*`) after retries, or genuinely invalid/hallucinated LLM responses that still fail validation after retry, legitimately remain `"assessment_invalid"` / `"failed"`.

---

### 3.3 `"source_types_missing"` (and `GET /ticker/{symbol}/evidence` `fail_loud=False`)

#### Fixable on Our Side
1. **EDGAR 8-K Masking & Missing Exhibit 99.1 (`earnings_release`)**
   - **Root Cause**: `SECEdgarIngestor` inspected only the single newest `8-K`/`8-K/A`/`6-K` (so routine non-earnings 8-Ks masked Item 2.02 filings) and fetched only `primaryDocument` (which for Item 2.02 8-Ks is typically a short cover sheet referencing Exhibit 99.1).
   - **Hardening Implemented** (`app/rag/ingestion/edgar.py`):
     - `_extract_group_sections(..., prioritize_item_202=True)`, `_prioritize_item_202_filings`, `_parse_items` (`_ITEM_CODE_RE` item-code normalization), and `_should_try_exhibit_99_1` prioritize Item 2.02 filings and scan up to `_MAX_EARNINGS_FILINGS_TO_SCAN = 15` recent `8-K`/`8-K/A`/`6-K` filings.
     - When an Item 2.02 filing is matched (`_should_try_exhibit_99_1`), `_extract_exhibit_99_1` inspects `index.json` (`EDGAR_INDEX_JSON_URL`, `_select_exhibit_candidates` with `_EXHIBIT_99_1_NAME_RE` and `_is_safe_exhibit_filename` SSRF/path guards so underscore-suffixed `ex99_1_*.htm` files match cleanly), extracts the standalone Exhibit 99.1 press release bypassing the 8-K cover-sheet regex, and stores the Exhibit 99.1 URL as `source_url`.

2. **EDGAR Amendment Masking (`10-K/A`, `10-Q/A`) & Brittle Section Extraction / SEC Rate Limiting**
   - **Root Cause**: Newer `10-K/A` or `10-Q/A` amendments (often containing only an explanatory note) masked the underlying `10-K`/`10-Q`; `10-Q` Item 1A regex collided with Part I Item 2 MD&A or failed when Part II Item 2 was absent; MD&A regexes missed `&` vs `and` or matched ToC stubs; and SEC HTTP calls lacked rate-limiting and retry backoff.
   - **Hardening Implemented** (`app/rag/ingestion/edgar.py`):
     - `_extract_group_sections` scans recent filings across amendments and underlying `10-K`/`10-Q` forms until all requested sections are extracted.
     - Hardened `_SECTION_PATTERNS` / `_SINGLE_LINE_PATTERNS` for `10-Q` Part II Item 1A, `10-K` Item 1A (`Item 1C` boundary), `10-K`/`10-Q` MD&A (`(?:and|&)`), wrapped cross-reference normalization in `_normalize_html`, and `_is_substantive_section_body` ToC filtering.
     - Added `_throttle`, `_retry_delay` (honoring `Retry-After` + exponential backoff), and `_get_with_retry` for HTTP `429`/`500`/`502`/`503` and transient network errors.

3. **News Ingestion Crash on Explicit `None` & Stale Proxy**
   - **Root Cause**: `_parse_yf_news` in `app/rag/ingestion/news.py` used `content.get("canonicalUrl", {}).get("url")` and `content.get("provider", {}).get("displayName")`, raising `AttributeError` whenever `yfinance` returned explicit `None` values for those keys; `SECTOR_PROXY_TICKERS["robotics"]` pointed to `"IRBT"`.
   - **Hardening Implemented** (`app/rag/ingestion/news.py`): Replaced unsafe chained `.get()` calls with `isinstance(..., dict)` guards for `content`, `canonicalUrl`, `clickThroughUrl`, and `provider`, and updated `SECTOR_PROXY_TICKERS["robotics"]` to `"ISRG"`.

4. **Storage vs. Retrieval 365-Day Date-Window Mismatch**
   - **Root Cause**: `_stored_source_types` in `app/services/fundamental_context.py` queried `summarize_document_coverage` with `published_before` only, whereas `retrieve_diverse` (`app/rag/retrieval.py`) enforces `DEFAULT_DATE_WINDOW_DAYS = 365`.
   - **Hardening Implemented**:
     - `app/db/repository.py`: Added optional `published_after: Optional[datetime | date] = None` to `summarize_document_coverage`.
     - `app/services/fundamental_context.py`: Updated `_stored_source_types` to pass `published_after=snapshot_at - timedelta(days=DEFAULT_DATE_WINDOW_DAYS)`.

5. **Earnings Call Transcript Template Wiring**
   - **Root Cause**: `app/rag/pipeline.py` instantiated `EarningsCallIngestor()` without passing `settings.EARNINGS_TRANSCRIPT_URL_TEMPLATE`.
   - **Hardening Implemented** (`app/rag/pipeline.py`): `ingest_ticker_with_cost` now passes `transcript_url_template=getattr(settings, "EARNINGS_TRANSCRIPT_URL_TEMPLATE", None)` into `EarningsCallIngestor(...)`.

6. **`GET /ticker/{symbol}/evidence` Ignoring `fail_loud=False`**
   - **Root Cause**: `synthesize(..., fail_loud: bool = False)` in `app/rag/synthesis.py` hardcoded `_parse_llm_json(..., fail_loud=True)` and unconditionally re-raised inside `except Exception`, causing `GET /ticker/{symbol}/evidence` to error instead of degrading to `status="insufficient_data"` when `RAG_FAIL_LOUD=false`.
   - **Hardening Implemented** (`app/rag/synthesis.py`): Passed `fail_loud=fail_loud` into `_parse_llm_json(...)` and gated `raise` on `if fail_loud:` so `fail_loud=False` returns `_insufficient_output(ticker, chunks)`.

#### Legitimate External / Operational Gaps
- Empty RAG corpus prior to running `make ingest-rag`.
- Opt-in `earnings_call_transcript`: `EARNINGS_TRANSCRIPT_URL_TEMPLATE` is intentionally blank by default in `.env.example` and `.env.cloud.example` because no free unauthenticated transcript API is bundled; `_expected_evidence_source_types()` (`app/services/fundamental_context.py`) expects transcripts only when the template is configured.
- Non-SEC filers or foreign ADRs lacking SEC CIKs or US `10-K`/`10-Q` item structures.
- Persistent upstream SEC EDGAR, Yahoo Finance, or Vertex AI outages after retry/backoff.

---

### 3.4 `"no data"` / `no_*_data` / `missing_metric:*`

#### Fixable on Our Side
1. **Narrow SEC XBRL GAAP Tags, Quarterly-Only Projection, YTD Alignment & Shared Currency Map**
   - **Root Cause**: Narrow GAAP tag lists missed valid XBRL concepts used by utilities/industrials/tech; `project_latest_fundamental` required `period_focus == "FY"` (skipping `10-Q`-only filers); `_derive_quarterly_duration_seeds` subtracted `Q2 - Q1` / `Q3 - Q2` without verifying cumulative YTD vs. standalone 3-month durations; and `app/services/checklist.py` duplicated a stale `_MONETARY_UNIT_TAGS_BY_METRIC` map.
   - **Hardening Implemented**:
     - `app/ingestion/fundamentals.py`: Expanded `_REVENUE_TAGS`, `_NET_INCOME_TAGS`, `_OPERATING_CASH_FLOW_TAGS`, `_CAPEX_TAGS`, `_DILUTED_EPS_TAGS`, `_CASH_AND_EQUIVALENTS_TAGS`, `_STOCKHOLDERS_EQUITY_TAGS`, and `_DEBT_COMPONENT_TAGS`; exported `MONETARY_UNIT_TAGS_BY_METRIC` (imported directly by `app/services/checklist.py`).
     - `app/ingestion/fundamentals.py`: Updated `project_latest_fundamental` to fall back to `_latest_quarterly_period_end(observations)` (`{"Q1", "Q2", "Q3", "Q4"}`) when no `FY` period is present; added `_raw_row_dedupe_key` (`split_quarterly_duration=True`) and `_split_quarterly_buckets` to preserve standalone quarterly rows alongside YTD rows when Q1 is missing; and added duration/start-date alignment checks (`_is_standalone_quarter`, `_is_aligned_ytd_pair`, `_derive_interim_quarter_seed`, `_derive_q4_duration_seeds`, `_derive_q4_from_standalone_seeds`, `_standalone_seeds_cover_fy`) before quarterly subtraction and across mixed YTD-derived Q2 + standalone Q3 seeds.

2. **Docker Compose `ALPHA_VANTAGE_API_KEY` Override & Silent Partial Earnings Fallback**
   - **Root Cause**: `docker-compose.yml` previously specified `- ALPHA_VANTAGE_API_KEY=${ALPHA_VANTAGE_API_KEY:-}`, clobbering `.env` when unset in the host shell; `EARNINGS_FALLBACK_ENABLED` defaulted to `False` in `Settings`; and `app/ingestion/earnings.py` reported `failed_tickers=[]` whenever at least one fallback ticker succeeded, silently masking missing tickers.
   - **Hardening Implemented**:
     - `docker-compose.yml`: Removed the empty `ALPHA_VANTAGE_API_KEY` override under `app.environment` so `env_file: .env` takes effect cleanly.
     - `app/settings.py`: Set `EARNINGS_FALLBACK_ENABLED` default to `True` (matching `.env.example`; `.env.cloud.example` remains explicit).
     - `app/ingestion/earnings.py`: Added `_missing_tickers`, `_persist_and_summarize`, `_merge_fallback_events`, and `_ingest_without_api_key` so partial fallback runs accurately return per-ticker `failed_tickers` and log `earnings_partial_ingestion`, while strengthening Yahoo Finance date extraction (`_extract_calendar_report_date`, `_extract_earnings_dates_fallback`).

3. **Point-in-Time `as_of_date` Queries & Earnings Gate Diagnostics**
   - **Root Cause**: `get_latest_bars`, `get_latest_technical_feature`, `get_latest_macro_daily`, and `get_latest_fundamental` (`app/db/repository.py`) ignored `as_of_date`, risking future-data leakage; and `_evaluate_data_gate` (`app/services/analyzer.py`) queried `get_next_earnings_event(..., on_or_after=date.min)`, letting stale historical earnings rows suppress `no_earnings_data`.
   - **Hardening Implemented**:
     - `app/db/repository.py`: Added optional `as_of_date: Optional[date] = None` (`<= as_of_date` filter) to `get_latest_bars`, `get_latest_technical_feature`, `get_latest_macro_daily`, and `get_latest_fundamental`.
     - `app/services/analyzer.py`: Passed `as_of_date=today` on all four `get_latest_*` lookups and updated `_check_earnings_gate` to check `on_or_after=today` for `no_earnings_data`, recording `"no_upcoming_earnings"` in `DecisionDiagnosis.missing_data` when only historical (`date.min`) earnings rows exist.

4. **Surfacing `missing_metric:*` / `no_vix`, Preserving `checklist_score`, and `/screening?verbose=true`**
   - **Root Cause**: `evaluate_checklist` (`app/services/checklist.py`) discarded domain `.warnings` (`missing_metric:*`, `no_fundamental_snapshot`, `no_vix`); `from_veto` and `from_risk_downgrade` (`app/services/decision_diagnosis.py`) omitted `missing_data` and `checklist_score`; and `_to_screening_item` (`app/services/screening.py`) omitted deterministic `reasons` and `time_stop_at` even when `verbose=True`.
   - **Hardening Implemented**:
     - `app/services/checklist.py`: Added `evaluate_checklist_with_diagnostics` and `collect_checklist_missing_data` while preserving `evaluate_checklist(...) -> tuple[int, List[ChecklistResult]]` and `AnalyzeResponse.warnings`.
     - `app/services/decision_diagnosis.py` & `app/services/analyzer.py`: Updated `_missing_data`, `from_veto`, and `from_risk_downgrade` to accept `checklist_score` and `extra_missing_data`, surfacing granular `missing_metric:*`, `no_vix`, `no_upcoming_earnings`, and `no_fundamental_snapshot` in `DecisionDiagnosis.missing_data` and preserving `checklist_score` on risk downgrades.
     - `app/schemas/screening.py` & `app/services/screening.py`: Added optional `reasons: Optional[list[str]] = None` and `time_stop_at: Optional[date] = None` to `ScreeningItem`, populated in `_to_screening_item` when `verbose=True`.

#### Legitimate External / Operational Gaps
- Empty or un-ingested local DB prior to running `make ingest` / `make ingest-earnings`.
- Newly listed `<200`-day equities (`insufficient_price_data` / missing SMA-200).
- Companies whose next earnings date has not yet been announced between reporting cycles (`no_earnings_data`, plus `no_upcoming_earnings` in `DecisionDiagnosis.missing_data` when historical earnings exist).
- Non-SEC filers without CIKs (no SEC companyfacts XBRL data) and Alpha Vantage `EARNINGS_CALENDAR` requiring a premium key when `EARNINGS_FALLBACK_ENABLED=false`.

---

### 3.5 `"missing information"` (`missing_information`)

#### Fixable on Our Side
- **Root Cause**:
  1. `app/services/fundamental_context.py` computed `required_metrics_missing` solely from `metric_series` (`FundamentalObservation` rows), ignoring non-null metrics already present in `deterministic_result.metrics` (from `Fundamental` snapshots).
  2. In `app/services/fundamental_analyst.py` and `app/services/technical_analyst.py`, `_fallback_result` populated `missing_information` even on `provider_error:*`, `malformed_json`, or `schema_validation_failed` failures, blaming data gaps for LLM transport/parsing errors.
- **Hardening Implemented**:
  - `app/services/fundamental_context.py`: Updated `_build_coverage` so `metrics_in_request` unions `metric_series` names with `deterministic_result.metrics` entries where `metric.value is not None`.
  - `app/services/fundamental_analyst.py` & `app/services/technical_analyst.py`: Updated `_fallback_result` to populate `missing_information` **only** when `is_insufficient_data` is true (`"insufficient_evidence"` / `"insufficient_coverage"`), returning `[]` on transport/validation failures (`status="failed"`).

#### Legitimate External / Operational Gaps
- Genuine absence of both `FundamentalObservation` series and non-null `Fundamental` metrics, or genuine `insufficient_evidence` / `insufficient_coverage` conditions.

---

## 4. API / OpenAPI & Scorecard Notes

- **`/screening` Backward Compatibility & OpenAPI Sync**:
  - `GET /screening?verbose=false` retains its existing response contract (`diagnosis=None`, `reasons=None`, `time_stop_at=None` on `ScreeningItem`).
  - `GET /screening?verbose=true` enriches `ScreeningItem` (`app/schemas/screening.py`, `app/services/screening.py`) with deterministic `reasons` and `time_stop_at` alongside `diagnosis`.
  - `conversational_agent/openapi.json` includes the updated `ScreeningItem` schema (`reasons`, `time_stop_at`) so schema parity verified by `tests/test_universe_and_openapi.py` stays in sync.
- **Preserved Scorecard & Deterministic Contracts**:
  - `AnalyzeResponse.warnings`, `evaluate_checklist(...) -> tuple[int, List[ChecklistResult]]`, and the `<200`-bar `["insufficient_price_data"]` / `no_vix` rules are preserved so `docs/scorecard-baseline.json` (`warning_counts`, `zero_confidence_count`, `blocked_by_counts`) contracts remain intact while exposing granular missing-input diagnostics through `DecisionDiagnosis.missing_data`.

---

## 5. Verification Summary

Per repository workflow rules, all verification gates ran inside Docker Compose (`Makefile` targets) rather than bare host binaries.

Verified results on the final post-edit tree:
- **Lint (`make lint`)**: PASS (`exit 0` — syntax pass + McCabe complexity `<=10` / line-length `<=127` across `app`, `agents`, `conversational_agent`, `tests`, and `scripts`).
- **Typecheck (`make typecheck`)**: PASS (`exit 0` — `0` issues across `122` `app`/`agents`/`conversational_agent`/`scripts` files and `23` `infra-tools` files).
- **Offline Test Suite (`make test`)**: PASS (`2323 passed, 6 skipped` in `72.38s`; total coverage `92.78%` vs. `70%` gate).
- **Dependency & Consistency Checks**: `deptry .` PASS (`0` issues across `180` files) and `pip check` PASS (`No broken requirements found.`).
- **Offline Agent Evals**:
  - `make eval-critic`: PASS (`16 / 16` passed, `failed_cases=0`).
  - `make eval-technical-agent`: PASS (`18 / 18` passed, `failed_cases=0`).
  - `make eval-synthesizer`: PASS (`7 / 7` passed, `valid_schema_rate=1.0`, `citation_precision=1.0`, `downgrade_only_compliance=1.0`).
  - `make eval-fundamental-agent`: PASS (`11` cases, `gates.passed=true`, `agreement_rate=1.0`, `citation_validity_rate=1.0`).
- **Product Scorecard (`make scorecard`)**: PASS (Engine `v1.rules.0`; `+0` / `+0.000` delta across all 44 metrics vs. `docs/scorecard-baseline.json`).
- **Docker Compose Runtime & `/screening` Check**:
  - `make test-runtime`: PASS (`56 passed` in `0.65s`).
  - Live Compose stack (`make migrate` `None -> 0015_agent_run_trace_id`, `GET /health`, `GET /screening`, and `GET /screening?verbose=true` on empty and seeded universes): PASS (`verbose=false` keeps `diagnosis`/`reasons`/`time_stop_at` as `null`; `verbose=true` returns deterministic `reasons`, `time_stop_at`, and `DecisionDiagnosis` including `missing_data`).
