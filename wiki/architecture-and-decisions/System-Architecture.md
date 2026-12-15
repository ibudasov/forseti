# System Architecture

## Request & Analysis Flow

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph CLIENTS["Callers · ID token"]
        direction TB
        OWNER(["<b>Owner / Analyst</b><br/>CLI · REST"])
        AGENT(["<b>Conversational Agent</b><br/>Vertex AI · Gemini Enterprise"])
        PAPER(["<b>Paper Trading</b><br/>Alpaca Paper → TradingView"])
    end

    subgraph API["Core API · Cloud Run (forseti-api)"]
        direction TB
        REST("<b>FastAPI REST API</b><br/>Auth · Validation · Tracing")
        DET("<b>Deterministic Engine</b><br/>Vetoes · 0–11 Checklist · Risk Math")
        RAG("<b>RAG & Trust</b><br/>pgvector Retrieval · Cost Guard")
        ADK("<b>ADK Blackboard</b><br/>Fund ∥ Tech → Synth → Critic")
        REST --> DET
        DET --> ADK
        ADK <--> RAG
    end

    subgraph PLATFORM["GCP Platform (europe-west4)"]
        direction TB
        OBS("<b>Cloud Observability</b><br/>Trace · Logs · Alerts")
        PG[("<b>Cloud SQL</b><br/>Postgres 15 + pgvector")]
        VERTEX("<b>Vertex AI</b><br/>Gemini & Embeddings")
    end

    OWNER --> REST
    AGENT --> REST
    PAPER --> REST

    REST -.-> OBS
    DET --> PG
    RAG --> PG
    RAG --> VERTEX
    ADK --> VERTEX

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class OWNER,AGENT,PAPER,OBS slate
    class REST,DET blue
    class ADK,RAG,VERTEX purple
    class PG green

    style CLIENTS  fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style API      fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style PLATFORM fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## Ingestion, Ops & CI/CD

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph TRIGGERS["Triggers & Sources"]
        direction TB
        SCHED(["<b>Cloud Scheduler</b><br/>Daily 18:30 ET"])
        EXT(["<b>Market & Filings APIs</b><br/>Yahoo · SEC EDGAR · Alpha Vantage"])
        CI(["<b>GitHub Actions (OIDC)</b><br/>CI · Terraform · Deploy · Ops"])
    end

    subgraph JOBS["Cloud Run Jobs"]
        direction TB
        REFRESH("<b>Daily Refresh</b><br/>Market Data + RAG Embed")
        TRUST("<b>Trust Check</b><br/>Freshness & Coverage")
        HK("<b>Housekeeping</b><br/>Migrations · DDL · DB Roles")
    end

    subgraph TARGETS["Data & Runtime"]
        direction TB
        VERTEX2("<b>Vertex AI</b><br/>Embeddings")
        GCS[("<b>Cloud Storage</b><br/>Raw Docs & Reports")]
        PG2[("<b>Cloud SQL</b><br/>Postgres 15 + pgvector")]
        API2("<b>forseti-api</b><br/>Cloud Run Service")
    end

    SCHED --> REFRESH
    EXT --> REFRESH
    CI -->|"Audit"| TRUST
    CI -->|"Migrate"| HK
    CI -.->|"Deploy / Verify"| API2

    REFRESH --> VERTEX2
    REFRESH --> GCS
    REFRESH --> PG2
    TRUST --> GCS
    TRUST --> PG2
    HK -->|"DDL"| PG2

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class SCHED,EXT,CI slate
    class REFRESH,TRUST,HK,API2 blue
    class VERTEX2 purple
    class GCS,PG2 green

    style TRIGGERS fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style JOBS     fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style TARGETS  fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## Components

| Component | Role | Docs |
| --- | --- | --- |
| **FastAPI (`forseti-api`)** | Private Cloud Run API (`/analyze`, `/screening`, `/ticker`, `/runs`) | [GCP Architecture](architecture-gcp) |
| **Deterministic Engine** | Authoritative vetoes, 0–11 checklist, entry/stop/TP/sizing math | [Trading Framework](Trading-Framework) · [ADR 002](002-rag-never-touches-risk-math) |
| **ADK Blackboard Agents** | Downgrade-only Fundamental ∥ Technical → Synthesizer → Critic (≤1 rev) | [Sequential Pipeline](Sequential-Pipeline-Pattern) · [Blackboard](Blackboard-Pattern) · [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer) · [ADR 008](008-agent-authority) |
| **RAG & Ingestion** | Daily Yahoo/EDGAR/Alpha Vantage ingest + `pgvector` retrieval | [Data Sources](data-sources) · [Data Refresh](data-refresh) · [ADR 001](001-pgvector-first) |
| **Cloud SQL & Housekeeping** | Postgres 15 + `pgvector` (11 tables); DDL isolated to `forseti-housekeeping` | [Database](database) |
| **Conversational & Gemini Enterprise** | Vertex AI Agent Engine + opt-in Discovery Engine over private API | [Gemini Enterprise](gemini-enterprise) · [ADR 010](010-gemini-enterprise-identity-and-access) |
| **Paper Trading** | Critic-gated bracket orders to Alpaca Paper → TradingView | [Paper Trading](paper-trading) |
| **Observability & Quality** | OpenTelemetry, Cloud Monitoring alerts, PR/live/cloud scorecards | [Observability](observability) · [Scorecard](scorecard) · [Runbook](runbook) |
| **CI/CD & Terraform** | Keyless OIDC workflows (`test`, `infra`, `deploy`, `ops`) + two-layer IaC | [GCP Access & Terraform](gcp-access) |
