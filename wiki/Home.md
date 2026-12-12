# Forseti wiki

**Forseti** is an AI decision-support system for swing-trade research on US equities (AI, neoclouds, defence, nuclear, green energy, quantum, robotics, space). It returns **Trade / Watchlist / No trade** with deterministic risk math (entry, stop-loss, take-profit, position size) and an evidence-grounded explanation. It is not an autonomous trading bot.

## System Architecture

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

For subsystem zoom-in diagrams (`POST /analyze` blackboard flow, data & RAG ingestion, conversational identity & paper trading, CI/CD & scorecards), architectural invariants, and the component/API inventory, see **[System Architecture](System-Architecture)**.

## Start here

- [System Architecture](System-Architecture): end-to-end architecture diagrams covering the API, deterministic engine, ADK blackboard, RAG, GCP, paper trading, and CI/CD
- [Roadmap](Roadmap): project goal, design principles, architecture, tech stack and the week-by-week plan
- [Trading Framework](Trading-Framework): the trading rules and checklist the engine encodes
- [VIX & Panic Regime](VIX-and-Panic-Regime): what VIX is and why `VIX > 30` gates the entire universe to `no_trade`
- [Coding Agent Clean Code Instructions](Coding-Agent-Clean-Code-Instructions): binding code style for all contributors and coding agents

## Execution plans

| Phase | Page |
| --- | --- |
| Weeks 1–2: Service foundation | [GET /ticker/{symbol}](Execution-Plan-GET-ticker-symbol) |
| Weeks 3–4: Structured data + rules engine | [Structured Data Ingestion](Execution-Plan-Structured-Data-Ingestion) · [Evaluation Engine](Execution-Plan-Evaluation-Engine) |
| Weeks 5–6: RAG + vector database | [RAG + Vector Database](Execution-Plan-RAG-and-Vector-Database) |
| Weeks 7–8: Agentic workflow | [Agentic Workflow with ADK](Execution-Plan-Agentic-Workflow-with-ADK) |
| Week 9: Trust and hardening | [Prove the Agent Workflow Is Trustworthy](Execution-Plan-Prove-the-Agent-Workflow-Is-Trustworthy) · [Technical Analyst Hardening](Execution-Plan-Technical-Analyst-Hardening) · [Agent-Layer Loose Ends](Execution-Plan-Agent-Layer-Loose-Ends) |
| Week 10: GCP deployment | [Week 10: GCP Deployment Decisions](Week-10-GCP-Deployment-Decisions) |

## Other

- [Parent session prompt template](Parent-session-prompt-template)
- Code: <https://github.com/ibudasov/forseti> · Issues: <https://github.com/ibudasov/forseti/issues>
