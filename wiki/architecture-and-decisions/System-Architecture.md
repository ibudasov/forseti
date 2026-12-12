# System Architecture

**Forseti** is a private, AI-assisted decision-support system for US equity swing-trade research across 35 tracked tickers in 7 themes (`ai`, `defence`, `nuclear`, `green_energy`, `quantum`, `robotics`, `space`). Given a ticker, it returns a **Trade**, **Watchlist**, or **No Trade** verdict backed by deterministic risk math (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`, `time_stop_at`) and cited, evidence-grounded explanations.

This page presents the end-to-end architecture across all major moving parts: entry surfaces, the FastAPI service, the deterministic rules/risk engine, the Google ADK blackboard workflow, data and RAG ingestion, PostgreSQL + `pgvector` storage, Vertex AI Agent Engine and Gemini Enterprise, paper trading integration, observability, and CI/CD.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph ENTRY["1. Entry Surfaces & Delivery Control Plane"]
        direction LR
        OWNER(["Owner / Analyst<br/>Cloud Run Proxy · Local adk web"])
        GEM_ENT["Gemini Enterprise<br/>Discovery Engine (eu, opt-in)<br/>agentspaceUser · NO_CONTENT"]
        AGENT_ENG["Vertex AI Agent Engine<br/>forseti-conversational-agent<br/>ADK LlmAgent · OpenAPIToolset<br/>Output Guardrails"]
        PAPER["Paper Trading Loop<br/>scripts/paper_trading · ops.yml<br/>Critic Gate → Alpaca Paper → TradingView"]
        CICD["GitHub Actions (Keyless OIDC / WIF)<br/>Build-n-test (PR Scorecard) · Terraform<br/>Deploy · Ops (Cloud Scorecard #121)"]
        GEM_ENT -->|"aiplatform.user"| AGENT_ENG
    end

    subgraph CORE["2a. Core API Runtime — Cloud Run: forseti-api (FastAPI)"]
        direction TB
        REST["REST API & Middleware<br/>/analyze · /screening · /ticker<br/>/evidence · /runs · /diagnostics<br/>SessionContextMiddleware"]
        DET["Deterministic Engine (v1.rules.0)<br/>Data Gate · Hard Vetoes<br/>11-pt Checklist · Risk & Sizing Math<br/>(Authoritative & Immutable)"]
        ADK["ADK Blackboard Pipeline<br/>trade_analyst_supervisor<br/>Fundamental ∥ Technical → Policy Fold<br/>Tension → Synthesizer → Critic (≤1 rev)"]
        RAG_RET["RAG Retrieval, Pricing & Trust<br/>pgvector Cosine Search<br/>Pricing Catalog · Trust Invariants"]
        REST --> DET
        DET -->|"PIPELINE_MODE=agentic"| ADK
        ADK <--> RAG_RET
    end

    subgraph JOBS["2b. Scheduled Pipelines & Platform Jobs (Cloud Run Jobs)"]
        direction TB
        EXT_SRC["External Data Providers<br/>Yahoo Finance (OHLCV, VIX, News)<br/>SEC EDGAR (XBRL, 10-K/Q, 8-K)<br/>Alpha Vantage · Transcripts (opt-in)"]
        SCHED["Cloud Scheduler<br/>Daily 18:30 ET"]
        REFRESH["forseti-daily-refresh<br/>XNYS Calendar Gate<br/>Structured + Features + RAG Embed"]
        HOUSEKEEP["forseti-housekeeping<br/>Owner DDL · Alembic · pgvector<br/>Runtime Role Grants"]
        TRUST["forseti-trust-check<br/>On-Demand Live Pre-Flight<br/>& Invariant Checks"]
        SCHED -->|"run.invoker"| REFRESH
        EXT_SRC --> REFRESH
    end

    subgraph BACKBONE["3. Data, AI, Security & Observability Backbone (GCP europe-west4)"]
        direction LR
        PG[("Cloud SQL Postgres 15<br/>+ pgvector (11 tables)<br/>Market · Fundamentals · Vectors<br/>Recommendations · Agent Traces")]
        VERTEX["Vertex AI (Keyless IAM)<br/>Gemini LLMs (2.5-flash-lite)<br/>text-embedding-004 (768-d)"]
        GCS[("Cloud Storage Buckets<br/>artifacts (raw docs & reports)<br/>agent-engine-staging · tfstate")]
        SECRETS["Secret Manager &<br/>Artifact Registry<br/>DB URLs · AV Key · Images"]
        OBS["Cloud Observability<br/>Cloud Trace (OTel) · Cloud Logging<br/>Audit Logs · Dashboard & Alerts"]
    end

    OWNER -->|"ID Token HTTPS"| REST
    AGENT_ENG -->|"ID Token HTTPS<br/>6 OpenAPI ops"| REST
    PAPER -->|"ID Token HTTPS<br/>/screening + /analyze"| REST
    CICD -.->|"Deploy · Verify · Scorecard"| REST
    CICD -.->|"Run Migrations"| HOUSEKEEP
    CICD -.->|"Trigger Trust Check"| TRUST

    DET --> PG
    RAG_RET --> PG
    ADK --> VERTEX
    RAG_RET --> VERTEX
    REST -.->|"Reads Secrets"| SECRETS
    REST -->|"OTel Spans & JSON Logs"| OBS
    AGENT_ENG -.->|"Trace & Logs"| OBS

    REFRESH --> PG
    REFRESH --> VERTEX
    REFRESH --> GCS
    REFRESH -->|"daily_refresh_status"| OBS
    HOUSEKEEP -->|"Owner DDL"| PG
    HOUSEKEEP -.->|"Owner Secrets"| SECRETS
    TRUST --> PG
    TRUST --> GCS

    classDef entry fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F
    classDef det fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    classDef ai fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764
    classDef store fill:#FFFBEB,stroke:#D97706,stroke-width:1.5px,color:#78350F
    classDef ext fill:#F8FAFC,stroke:#64748B,stroke-width:1.5px,color:#1E293B
    classDef ops fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef obs fill:#ECFEFF,stroke:#0891B2,stroke-width:1.5px,color:#164E63

    class OWNER,GEM_ENT,PAPER entry
    class REST,DET det
    class AGENT_ENG,ADK,RAG_RET,VERTEX ai
    class PG,GCS,SECRETS store
    class EXT_SRC ext
    class SCHED,REFRESH,HOUSEKEEP,TRUST,CICD ops
    class OBS obs
```

### Core Architectural Invariants

Six non-negotiable rules govern every layer in the diagram above:

1. **Deterministic Risk Math Is Authoritative ([ADR 002](002-rag-never-touches-risk-math)):** Entry range, stop-loss, take-profit, risk/reward, position size, and time stop are computed strictly in deterministic Python (`app/services/risk.py`, `app/services/time_stop.py`). No LLM, RAG step, or conversational wrapper can alter trade math.
2. **AI Specialists Are Strictly Downgrade-Only ([ADR 006](006-critic-authority-is-downgrade-only), [ADR 007](007-technical-analyst-authority-is-downgrade-only), [ADR 008](008-agent-authority), [ADR 009](009-decision-synthesizer-contract)):** Fundamental, Technical, Synthesizer, and Critic stages can add evidence, lower confidence, or downgrade a verdict (`trade` → `watchlist` → `no_trade`), never upgrade it.
3. **Fixed Control Flow Over Shared Typed State ([ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer)):** The agentic spine runs as a model-less Google ADK `SequentialAgent` with an internal `ParallelAgent` fan-out over typed `session.state` blackboard slots — preventing skipped guardrails or hallucinated transfers.
4. **Private Zero-Trust API Boundary ([ADR 010](010-gemini-enterprise-identity-and-access)):** `forseti-api` has no public invoker. Both the conversational agent on Agent Engine and automation workflows call it with short-lived GCP ID tokens (`roles/run.invoker`) and hold zero direct access to Cloud SQL, Secret Manager, or raw artifacts.
5. **Strict DDL vs Runtime Database Separation:** `forseti-api` and data jobs connect as least-privilege `forseti_app` (DML only). Only the private `forseti-housekeeping` Cloud Run Job holds `forseti_owner` credentials to manage `pgvector`, Alembic migrations, and grants.
6. **Offline-First Testing & Three-Tier Scorecards:** `make test` and `make scorecard` run completely offline with deterministic fixtures and cassettes (zero live API/LLM calls), complemented by `make live-scorecard` and the automated Cloud Scorecard on [#121](https://github.com/ibudasov/forseti/issues/121).

---

## 2. Inside `POST /analyze`: Deterministic Spine & ADK Blackboard

`POST /analyze` runs the authoritative deterministic engine first (`PIPELINE_MODE=linear`, the default). When `PIPELINE_MODE=agentic` is enabled (enforced in cloud production), the deterministic baseline seeds a typed Google ADK blackboard (`agents/orchestration/blackboard.py`) orchestrated by `trade_analyst_supervisor` (`agents/orchestration/registry.py`).

```mermaid
flowchart TB
    REQ(["POST /analyze<br/>ticker · as_of_date · pipeline"]) --> RES["Input Resolver & Lookup<br/>validate_and_normalize_ticker<br/>security table"]

    subgraph DET_SPINE["Deterministic Engine (v1.rules.0) — Always Authoritative"]
        direction TB
        GATE["1. Data Gate<br/>Active security · ≥200 price bars<br/>Price freshness ≤7 days"]
        VETO{"2. Hard Vetoes<br/>RSI > 70 · VIX > 30<br/>Earnings ≤7d · Close < 0.90×SMA200"}
        CHECK["3. Checklist Scoring (0–11 pts)<br/>Fundamentals (6 pts) + Technicals & VIX (5 pts)<br/>≥8 Trade · 5–7 Watchlist · ≤4 No Trade"]
        RISK["4. Risk & Sizing Math (Locked)<br/>Entry ±2% · Stop min(20d low, close−2×ATR)<br/>TP1/TP2 (R:R ≥1.5) · Sizing · Time Stop"]
        BASE_CONF["5. Baseline Confidence & Persist<br/>clamp(score/11 − 0.05×warnings)<br/>Save append-only recommendation"]

        GATE --> VETO
        VETO -->|"Veto triggered → no_trade"| BASE_CONF
        VETO -->|"Clear"| CHECK
        CHECK -->|"trade"| RISK
        CHECK -->|"watchlist / no_trade"| BASE_CONF
        RISK --> BASE_CONF
    end

    RES --> GATE
    BASE_CONF --> MODE{"PIPELINE_MODE?"}
    MODE -->|"linear (default)"| OUT(["AnalyzeResponse<br/>(+ optional AnalysisTrace)"])

    subgraph BB["Google ADK SequentialAgent: trade_analyst_supervisor (Typed Blackboard)"]
        direction TB
        SEED["Seed Blackboard session.state<br/>Deterministic response · snapshot_at<br/>Scoped Fundamental & Technical contexts"]

        subgraph FANOUT["ParallelAgent: specialist_fan_out (when both modes ≠ off)"]
            direction LR
            FA["BlackboardFundamentalAgent<br/>SEC XBRL History + RAG Chunks<br/>Proposed adj ∈ [-2, 0]"]
            TA["BlackboardTechnicalAgent<br/>Price Action, Indicators & Flags<br/>Proposed adj ≤ 0"]
        end

        FOLD["BlackboardPolicyFoldAgent<br/>Sequential Downgrade-Only Fold<br/>Rules → Fundamental → Technical"]
        TENSION["CrossDomainTensionAgent<br/>Conflict Detection + ≤1 Bounded<br/>pgvector Supplemental Lookup"]
        SYNTH["BlackboardSynthesizerAgent<br/>Typed Cited DecisionMemo<br/>(Deterministic Fallback · Risk Locked)"]
        CRITIC["BlackboardCriticAgent<br/>Deterministic Rules + Single-Call Critic<br/>Policy Gate (Downgrade / Cap / Penalty)"]
        REV{"Revision requested?<br/>(MAX_CRITIC_REVISIONS = 1)"}
        POST_GATE["Zero-Token Deterministic<br/>Post-Revision Gate"]

        SEED --> FA
        SEED --> TA
        FA --> FOLD
        TA --> FOLD
        FOLD --> TENSION
        TENSION --> SYNTH
        SYNTH --> CRITIC
        CRITIC --> REV
        REV -->|"Yes (≤1 pass)"| SYNTH
        REV -->|"Done"| POST_GATE
    end

    MODE -->|"agentic"| SEED
    POST_GATE --> AUDIT["Persist Trace & Cost<br/>agent_runs · agent_run_steps<br/>price_trace() · analysis_completed log · OTel"]
    AUDIT --> OUT

    classDef entry fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F
    classDef det fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    classDef ai fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764
    classDef guard fill:#FFF1F2,stroke:#E11D48,stroke-width:2px,color:#881337
    classDef store fill:#FFFBEB,stroke:#D97706,stroke-width:1.5px,color:#78350F

    class REQ,OUT entry
    class RES,GATE,CHECK,RISK,BASE_CONF,MODE,SEED det
    class FA,TA,TENSION,SYNTH ai
    class VETO,FOLD,CRITIC,REV,POST_GATE guard
    class AUDIT store
```

**Graceful Degradation & Cost Accounting:**
- Each specialist (`FUNDAMENTAL_AGENT_MODE`, `TECHNICAL_AGENT_MODE`, `CRITIC_MODE`) supports `off`, `shadow`, and `enforced` modes (`0` LLM calls and `0` tokens when `off`).
- Any specialist or tool failure degrades cleanly back to the authoritative deterministic baseline with explicit warnings instead of returning a `500` or mutating risk math.
- `app/services/trace_cost.py` prices token and embedding-character usage once against `app/pricing/catalog.json` and stores `cost_usd`, `cost_breakdown`, and `pricing_version` on `agent_runs`.

For design deep-dives, see [Sequential Pipeline Pattern](Sequential-Pipeline-Pattern), [Blackboard Pattern](Blackboard-Pattern), [Supervisor Pattern](Supervisor-Pattern), and [Agent Trace Semantics](agent-trace).

---

## 3. Data Ingestion, RAG Pipeline & Storage Schema

Market data, regulatory filings, and news are refreshed every evening after the US close by `forseti-daily-refresh` (`app/jobs/daily_refresh.py`), triggered daily at `18:30 America/New_York` by Cloud Scheduler. On weekends and US market holidays, the `XNYS` trading-calendar gate logs a cheap `market_closed` heartbeat and exits `0`.

```mermaid
flowchart LR
    subgraph SOURCES["External Providers"]
        direction TB
        YF_MKT["Yahoo Finance<br/>2y Daily OHLCV · ^VIX<br/>Earnings fallback"]
        EDGAR_X["SEC EDGAR XBRL<br/>companyfacts JSON<br/>(CIK lookup)"]
        AV["Alpha Vantage<br/>Earnings Calendar<br/>(optional key)"]
        EDGAR_DOC["SEC EDGAR Filings<br/>10-K Business / Risk / MD&A<br/>10-Q · 8-K / 6-K Releases"]
        YF_NEWS["Yahoo Finance Feeds<br/>Company & Sector News<br/>Analyst Recommendations"]
        TRANS["Transcript Source<br/>Opt-in URL Template"]
    end

    subgraph REFRESH["forseti-daily-refresh (Cloud Scheduler 18:30 ET → XNYS Gate)"]
        direction TB
        STRUCT["Structured Ingestion<br/>seed_universe (35 tickers, 7 sectors)<br/>prices · vix · fundamentals · earnings"]
        FEAT["Technical Features<br/>RSI-14 · SMA-50 · SMA-200<br/>Volume Trend"]
        RAG_PIPE["RAG Pipeline<br/>Archive Raw Docs → Chunk (800 / 100 tok)<br/>Vertex text-embedding-004 (768-d)<br/>source_hash Deduplication"]
        REPORT["Ingest & Coverage Reports<br/>Failure-Ratio Policy Gate<br/>daily_refresh_status Log"]

        STRUCT --> FEAT
        STRUCT --> REPORT
        RAG_PIPE --> REPORT
    end

    subgraph STORAGE["Persistence — Cloud SQL Postgres 15 + pgvector & GCS"]
        direction TB
        DB_MKT[("Structured Tables (7)<br/>security · price_bar · technical_feature<br/>fundamental · fundamental_observation<br/>earnings_event · macro_daily")]
        DB_VEC[("Vector Table (1)<br/>document_chunk<br/>Vector(768) · source_quality_tier")]
        DB_AUD[("Audit Tables (3)<br/>recommendation<br/>agent_runs · agent_run_steps")]
        GCS_ART[("GCS: forseti-505116-artifacts<br/>raw/ archived source docs<br/>reports/ ingest & trust JSON")]
    end

    HK["forseti-housekeeping<br/>(forseti_owner)<br/>pgvector · Alembic · Role Grants"]

    YF_MKT --> STRUCT
    EDGAR_X --> STRUCT
    AV --> STRUCT
    EDGAR_DOC --> RAG_PIPE
    YF_NEWS --> RAG_PIPE
    TRANS -.->|"opt-in"| RAG_PIPE

    STRUCT --> DB_MKT
    FEAT --> DB_MKT
    RAG_PIPE --> DB_VEC
    RAG_PIPE --> GCS_ART
    REPORT --> GCS_ART
    HK -.->|"DDL Only"| DB_MKT
    HK -.->|"DDL Only"| DB_VEC
    HK -.->|"DDL Only"| DB_AUD

    classDef ext fill:#F8FAFC,stroke:#64748B,stroke-width:1.5px,color:#1E293B
    classDef ops fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef ai fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764
    classDef store fill:#FFFBEB,stroke:#D97706,stroke-width:1.5px,color:#78350F

    class YF_MKT,EDGAR_X,AV,EDGAR_DOC,YF_NEWS,TRANS ext
    class STRUCT,FEAT,REPORT,HK ops
    class RAG_PIPE ai
    class DB_MKT,DB_VEC,DB_AUD,GCS_ART store
```

**Key Storage & Retrieval Properties:**
- **11 PostgreSQL Tables (`app/db/models.py`):** Raw prices/fundamentals are separated from computed `technical_feature` rows and time-series `fundamental_observation` rows; `recommendation`, `agent_runs`, and `agent_run_steps` are append-only.
- **Source Quality Tiers & Anti-Crowding Retrieval (`app/rag/retrieval.py`):** Chunks are tagged with `primary_regulatory`, `primary_company`, `secondary_reputable`, or `unknown`. `retrieve_diverse()` balances across source types so long 10-K sections do not crowd out recent 8-K releases or news, with automatic `sector_news` fallback when ticker coverage is sparse.
- **Untrusted Evidence Rule:** Retrieved text is treated strictly as untrusted evidence, never as executable instructions.

See [Database](database), [Data Sources](data-sources), and [Data Refresh](data-refresh) for full schemas and coverage runbooks.

---

## 4. Conversational Surface, Identity Boundaries & Paper Trading

Two downstream consumers sit cleanly in front of the private `forseti-api` HTTP contract without ever touching the database, secrets, or deterministic risk math directly:

```mermaid
flowchart TB
    subgraph CONV["Conversational & Enterprise Layer (Non-Delegated Trust Chain — ADR 010)"]
        direction LR
        ENT_USER(["Authorized User / Group"])
        GE["Gemini Enterprise<br/>Discovery Engine (eu, opt-in)<br/>roles/discoveryengine.agentspaceUser<br/>NO_CONTENT Store · Cloud Audit Logs"]
        AE["Vertex AI Agent Engine (europe-west4)<br/>forseti-conversational-agent<br/>ADK LlmAgent · OpenAPIToolset (6 ops)<br/>after_tool & after_model Guardrails"]
        HDR["Correlation Headers (PII-Free)<br/>traceparent · X-Forseti-Session-Id<br/>X-Forseti-Caller-Channel<br/>X-Forseti-Actor-Ref (SHA-256 opaque)"]

        ENT_USER -->|"agentspaceUser"| GE
        GE -->|"Service Agent<br/>aiplatform.user"| AE
        AE --> HDR
    end

    API["Private Cloud Run: forseti-api<br/>IAM roles/run.invoker Only · Zero Public Access"]

    subgraph PT["Two-Stage Screening & Paper Trading Loop (ops.yml / Local)"]
        direction LR
        PT_RUNNER["Paper Trading Runner<br/>scripts/paper_trading<br/>Mon–Fri 00:15 UTC (post-refresh)<br/>or make paper-screen-trade"]
        PT_GATE["Safety & Critic Gates<br/>Dry-Run Default · Paper-Only URL<br/>Critic Zero-Penalty Gate<br/>Bracket Geometry & Buying Power"]
        ALPACA["Alpaca Paper API v2<br/>paper-api.alpaca.markets<br/>Limit + Stop-Loss + TP1 Bracket"]
        TV(["TradingView<br/>Trading Panel & Charts"])

        PT_RUNNER --> PT_GATE
        PT_GATE -->|"POST /v2/orders<br/>(execute=1)"| ALPACA
        ALPACA -->|"Native Sync"| TV
    end

    HDR -->|"Non-Delegated SA ID Token · run.invoker"| API
    API <-->|"1. GET /screening?verbose=true<br/>2. POST /analyze?include_trace=true"| PT_RUNNER

    classDef entry fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F
    classDef ai fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764
    classDef det fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    classDef guard fill:#FFF1F2,stroke:#E11D48,stroke-width:2px,color:#881337
    classDef ops fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef ext fill:#F8FAFC,stroke:#64748B,stroke-width:1.5px,color:#1E293B

    class ENT_USER,GE,TV entry
    class AE ai
    class API det
    class HDR,PT_GATE guard
    class PT_RUNNER ops
    class ALPACA ext
```

- **Anti-Hallucination Output Guardrails (`conversational_agent/guardrails.py`):** Caches structured tool outputs in session state (`after_tool_callback`) and verifies every numeric trade level (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`, `confidence`) and decision label emitted by the conversational LLM (`after_model_callback`) against the authoritative API response.
- **Privacy-Preserving Audit Correlation (`conversational_agent/headers.py`, `app/observability/tracing.py`):** Hashes caller identity into an opaque `actor_<24-hex>` token and rejects emails, whitespace, or JWTs server-side; spans disable prompt/response content capture (`ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`, `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`).
- **Two-Stage Paper Trading (`scripts/paper_trading/`):** Screens the entire universe deterministically first, runs full enforced agentic `POST /analyze` only on `trade` candidates, pauses for review if the Critic applied any confidence penalty or revision, and submits whole-share bracket orders to Alpaca Paper Trading (strictly rejecting live brokerage URLs).

See [Gemini Enterprise Governance](gemini-enterprise), [ADR 010](010-gemini-enterprise-identity-and-access), and [Paper Trading](paper-trading).

---

## 5. CI/CD, Terraform IaC & Three-Tier Verification Loop

All cloud changes flow through reviewed pull requests and keyless GitHub Actions Workload Identity Federation (OIDC) using least-privilege per-workflow service accounts defined in `infra/terraform/bootstrap/identities.json`.

```mermaid
flowchart LR
    PR(["Pull Request / Push to main"])

    subgraph CI["Offline Quality & IaC Validation"]
        direction TB
        TEST_WF["Build-n-test (test.yml)<br/>deptry · pip-audit · flake8<br/>ruff · mypy · pytest (Docker)<br/>PR Product Scorecard Comment"]
        INFRA_WF["Infrastructure (infra.yml)<br/>fmt · validate · tflint · policy<br/>doc-coverage · PR Plan<br/>Nightly Drift Check"]
    end

    subgraph TF["Terraform Two-Layer Split"]
        direction TB
        BOOT["infra/terraform/bootstrap/<br/>Owner-Only (make tf-bootstrap)<br/>APIs · identities.json · WIF<br/>Audit Logs · €30 Budget · tfstate"]
        MAIN["infra/terraform/main/<br/>CI-Approved (gcp-infra env)<br/>Cloud Run · Cloud SQL · Jobs<br/>Scheduler · Secrets · Alerts · GE"]
    end

    subgraph CD["Keyless OIDC Delivery & Continuous Verification"]
        direction TB
        DEP["Deploy (deploy.yml · forseti-deployer)<br/>1. Build & Push Image (Artifact Registry)<br/>2. Run forseti-housekeeping (Migrations)<br/>3. Deploy forseti-api & Refresh/Trust Jobs<br/>4. Deploy Agent Engine Bundle (GCS Staging)<br/>5. Register Gemini Enterprise (v1alpha)"]
        OPS["Ops (ops.yml · forseti-verifier)<br/>Nightly / Post-Deploy / /verify<br/>Cloud Scorecard → Issue #121<br/>forseti-trust-check · Paper Trade"]
        OBS_LOOP["Cloud Monitoring & Alerting<br/>Forseti Dashboard · Log Metrics<br/>API 5xx · LLM Cost · Refresh Alerts<br/>Agent Engine & GE Error Alerts"]
    end

    PR --> TEST_WF
    PR --> INFRA_WF
    INFRA_WF -->|"Manual Approve"| MAIN
    BOOT -.->|"WIF & Service Accounts"| MAIN
    TEST_WF -->|"main green"| DEP
    MAIN -->|"workload applied"| DEP
    DEP -->|"post-deploy"| OPS
    DEP --> OBS_LOOP
    OPS -->|"reads metrics, logs & /diagnostics"| OBS_LOOP

    classDef entry fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F
    classDef det fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    classDef ops fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef store fill:#FFFBEB,stroke:#D97706,stroke-width:1.5px,color:#78350F
    classDef obs fill:#ECFEFF,stroke:#0891B2,stroke-width:1.5px,color:#164E63

    class PR entry
    class TEST_WF det
    class INFRA_WF,MAIN,DEP,OPS ops
    class BOOT store
    class OBS_LOOP obs
```

### Three-Tier Quality Scorecards

| Scorecard | Trigger / Command | Scope | External Calls |
| --- | --- | --- | --- |
| **PR Product Scorecard** | `make scorecard` (`test.yml` sticky PR comment) | Offline evals (`synthesizer`, `fundamental`, `technical`, `critic`) + 6-ticker frozen deterministic regression fixture vs `docs/scorecard-baseline.json` | None (100% offline) |
| **Live / Ops Scorecard** | `make live-scorecard` | Live DB universe coverage, shadow-mode progress vs 100-run promotion bar, technical forward-return backtest (`scripts/technical_backtest.py`) | Configured Postgres only |
| **Cloud Scorecard** | `ops.yml` (nightly, post-deploy, `/verify` or `/verify full` on [#121](https://github.com/ibudasov/forseti/issues/121)) | Live GCP verification across `GCP-2..6`, `Agent Engine`, `Gemini Enterprise`, and `Exit criteria` (paid checks trigger `forseti-trust-check` + demo analyses) | GCP APIs & private `forseti-api` |

See [Scorecard](scorecard), [GCP Architecture](architecture-gcp), [GCP Access & Terraform](gcp-access), and [Observability](observability).

---

## 6. Component Inventory & Codebase Map

| Moving Part | Runtime / Host | Primary Code Path | Core Responsibility |
| --- | --- | --- | --- |
| **REST API** | Cloud Run `forseti-api` (0–2 inst, scale-to-zero) | `app/main.py`, `app/schemas/` | Private HTTP surface, input validation, `SessionContextMiddleware`, OTel tracing & structured JSON logging |
| **Deterministic Engine** | In-process inside `forseti-api` | `app/domain/`, `app/services/analyzer.py`, `vetoes.py`, `checklist.py`, `risk.py`, `time_stop.py`, `screening.py` | Data gate, hard vetoes, 0–11 pt checklist, ATR/swing-low stop-loss, TP1/TP2, position sizing, universe screening |
| **ADK Blackboard Workflow** | In-process inside `forseti-api` (`PIPELINE_MODE=agentic`) | `agents/orchestration/`, `agents/tools/`, `app/services/*_analyst.py`, `critic*.py`, `decision_synthesizer.py`, `cross_domain_tension.py` | Parallel Fundamental & Technical specialists, downgrade-only policy fold, cross-domain tension lookup, typed cited memo, single-call Critic + bounded ≤1 revision |
| **RAG Layer** | In-process (`forseti-api` + `forseti-daily-refresh`) | `app/rag/` | EDGAR/news/transcript ingestors, GCS archiving, chunking, Vertex AI `text-embedding-004`, `pgvector` source-diverse retrieval & evidence synthesis |
| **Database Layer** | Cloud SQL Postgres 15 (`db-f1-micro`) + `pgvector` | `app/db/`, `migrations/` | 11 SQLModel tables, Alembic schema migrations, idempotent `ON CONFLICT` upserts, shared pool (`3 + 2` overflow) |
| **Scheduled & Admin Jobs** | Cloud Run Jobs (`forseti-daily-refresh`, `forseti-housekeeping`, `forseti-trust-check`) | `app/jobs/daily_refresh.py`, `app/jobs/housekeeping.py`, `app/ingestion/`, `scripts/cloud_trust_check.py` | Post-close market + RAG refresh (XNYS gated), owner-role DDL & migrations, live cloud trust verification |
| **Conversational Agent** | Vertex AI Agent Engine (`europe-west4`) & local `adk-web` | `conversational_agent/`, `scripts/deploy_conversational_agent.py` | Thin ADK `LlmAgent` over `OpenAPIToolset` (6 API ops) with tool-caching, numeric anti-hallucination guardrails, and opaque correlation headers |
| **Gemini Enterprise** | Discovery Engine (`eu`, opt-in gated) | `infra/terraform/main/gemini_enterprise.tf`, `scripts/register_gemini_enterprise.py` | Enterprise assistant catalog with `agentspaceUser` IAM, `NO_CONTENT` placeholder store, cross-location `eu` → `europe-west4` bridge |
| **Paper Trading** | GitHub Actions (`ops.yml`) & local Docker Compose | `scripts/paper_trading/` | Two-stage screening + agentic verification, Critic zero-penalty gate, Alpaca Paper v2 bracket orders synced to TradingView |
| **Pricing, Trust & Evals** | In-process & CI/offline harnesses | `app/pricing/`, `app/trust/`, `scripts/eval_*.py`, `scripts/scorecard.py`, `agents/orchestration/cassette_runner.py` | Model/embedding cost catalog, trust invariant checkers, golden-case & cassette regression suites |
| **Infrastructure & Observability** | Terraform + Cloud Monitoring / Logging / Trace | `infra/terraform/bootstrap/`, `infra/terraform/main/`, `infra/terraform/dashboards/forseti.json` | Two-layer IaC, keyless OIDC identities (`identities.json`), log-based metrics, dashboard, and alert policies |

---

## 7. API Surface Summary

| Method & Path | Operation ID | Exposed to Conversational Agent | Purpose |
| --- | --- | :---: | --- |
| `POST /analyze` | `analyze_ticker` | Yes | Run deterministic (`linear`) or ADK blackboard (`agentic`) analysis for a ticker (`?include_trace`, `?pipeline`) |
| `GET /screening` | `run_screening` | Yes | Deterministically screen all active universe equities and return ranked `trade` / `watchlist` / `no_trade` summaries (`?verbose`) |
| `GET /universe` | `list_universe` | Yes | List active tracked securities with name, exchange, and sector tag |
| `GET /ticker/{symbol}` | `get_ticker` | Yes | Fetch stored market profile, latest OHLCV bar, data freshness, technicals, fundamentals, and next earnings date |
| `GET /ticker/{symbol}/evidence` | `get_ticker_evidence` | Yes | Return RAG-synthesized bullish drivers, bearish risks, catalysts, news alignment, and red flags |
| `GET /runs/{run_id}` | `get_run` | Yes | Fetch persisted `AnalysisTrace`, per-step outputs, token usage, cost breakdown, and correlation IDs |
| `GET /diagnostics/universe` | — | No | Live universe data-coverage metrics and `blocked_by` diagnostics (used by Cloud Scorecard `gcp5.universe-coverage`) |
| `GET /healthz` (`/health`) | — | No | Application and PostgreSQL connectivity check |
| `GET /livez` (`/live`) | — | No | Database-independent liveness and startup probe |

---

## 8. Local Development vs Cloud Runtime

Docker Compose (`docker-compose.yml`) is the first-class local runtime so linting, typing, testing, migrations, and serving mirror production containers:

| Concern | Local (`docker-compose.yml`) | Cloud (GCP `europe-west4`) |
| --- | --- | --- |
| **API Server** | `app` container (`localhost:8000`) | Cloud Run service `forseti-api` (private IAM) |
| **Database** | `postgresql` (`pgvector/pgvector:pg15`) | Cloud SQL PostgreSQL 15 (`db-f1-micro`) + `pgvector` |
| **Conversational UI** | `adk-web` container (`localhost:8010`) | Vertex AI Agent Engine (`forseti-conversational-agent`) + opt-in Gemini Enterprise |
| **Ops & Infra Tooling** | Compose `tools` profile (`infra-tools`, `terraform`, `tflint`, `actionlint`, `cloudsql-proxy`, `cloud-psql`) | GitHub Actions keyless WIF (`test.yml`, `infra.yml`, `deploy.yml`, `ops.yml`) |
| **Observability** | Plain-text stdout logs; tracing disabled unless `OTEL_TRACES_EXPORTER` set | Structured JSON Cloud Logging, Cloud Trace (OTel), Cloud Monitoring dashboard & alerts, Cloud Audit Logs |

---

## Related Documentation & ADRs

- **Cloud & Operations:** [GCP Architecture](architecture-gcp) · [Runbook](runbook) · [GCP Access & Terraform](gcp-access) · [Database](database) · [Data Sources](data-sources) · [Data Refresh](data-refresh) · [Observability](observability) · [Gemini Enterprise Governance](gemini-enterprise) · [Paper Trading](paper-trading) · [Cloud Go-Live](cloud-go-live)
- **Orchestration Patterns:** [Sequential Pipeline Pattern](Sequential-Pipeline-Pattern) · [Blackboard Pattern](Blackboard-Pattern) · [Supervisor Pattern](Supervisor-Pattern) · [Agent Trace Semantics](agent-trace) · [Historical Dataflow Diagram](Dataflow-Diagram)
- **Quality & Domain:** [Trading Framework](Trading-Framework) · [VIX & Panic Regime](VIX-and-Panic-Regime) · [Scorecard](scorecard) · [Trust Report](trust-report) · [Roadmap](Roadmap)
- **Architecture Decision Records:** [ADR 001 (pgvector)](001-pgvector-first) · [ADR 002 (RAG & Risk Math)](002-rag-never-touches-risk-math) · [ADR 003 (ADK vs LangGraph)](003-adk-vs-langgraph) · [ADR 004 (Managed Agents)](004-managed-agents-evaluation) · [ADR 005 (Sequential Spine)](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer) · [ADR 006 (Critic Authority)](006-critic-authority-is-downgrade-only) · [ADR 007 (Technical Authority)](007-technical-analyst-authority-is-downgrade-only) · [ADR 008 (Agent Authority)](008-agent-authority) · [ADR 009 (Synthesizer Contract)](009-decision-synthesizer-contract) · [ADR 010 (Gemini Enterprise Identity)](010-gemini-enterprise-identity-and-access)
