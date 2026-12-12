# System Architecture

```mermaid
flowchart TB
    subgraph ENTRY["Entry Surfaces & CI/CD"]
        direction LR
        OWNER(["Owner / Analyst"])
        GE["Gemini Enterprise<br/>(opt-in)"]
        AE["Vertex AI Agent Engine<br/>Conversational Agent"]
        PT["Paper Trading<br/>Alpaca Paper → TradingView"]
        CI["GitHub Actions (OIDC)<br/>CI · Terraform · Deploy · Ops"]
        GE --> AE
    end

    subgraph CORE["Core API — Cloud Run (forseti-api)"]
        direction TB
        REST["FastAPI REST API"]
        DET["Deterministic Engine<br/>Vetoes · Checklist · Risk Math"]
        ADK["ADK Blackboard Agents<br/>Fund ∥ Tech → Synth → Critic"]
        RAG["RAG Retrieval<br/>& Trust / Cost"]
        REST --> DET
        DET --> ADK
        ADK <--> RAG
    end

    subgraph JOBS["Ingestion & Jobs — Cloud Run Jobs"]
        direction TB
        EXT["Market & Filings APIs<br/>Yahoo · SEC EDGAR · Alpha Vantage"]
        SCHED["Cloud Scheduler<br/>18:30 ET"]
        REFRESH["Daily Refresh Job<br/>Market Data + RAG Embed"]
        HK["Housekeeping Job<br/>Migrations & DB Roles"]
        TRUST["Trust Check Job"]
        SCHED --> REFRESH
        EXT --> REFRESH
    end

    subgraph BACKBONE["GCP Backbone (europe-west4)"]
        direction LR
        PG[("Cloud SQL Postgres 15<br/>+ pgvector")]
        VERTEX["Vertex AI<br/>Gemini & Embeddings"]
        GCS[("Cloud Storage<br/>Raw Docs & Reports")]
        SEC["Secret Manager &<br/>Artifact Registry"]
        OBS["Cloud Observability<br/>Trace · Logs · Alerts"]
    end

    OWNER -->|"ID token"| REST
    AE -->|"ID token"| REST
    PT -->|"ID token"| REST
    CI -.->|"Deploy / Verify"| REST
    CI -.->|"Migrate"| HK
    CI -.->|"Trust"| TRUST

    DET --> PG
    RAG --> PG
    ADK --> VERTEX
    RAG --> VERTEX
    REST -.-> SEC
    REST --> OBS
    AE -.-> OBS

    REFRESH --> PG
    REFRESH --> VERTEX
    REFRESH --> GCS
    REFRESH --> OBS
    HK -->|"DDL"| PG
    HK -.-> SEC
    TRUST --> PG
    TRUST --> GCS

    classDef entry fill:#EFF6FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A5F
    classDef det fill:#ECFDF5,stroke:#059669,stroke-width:2px,color:#064E3B
    classDef ai fill:#F5F3FF,stroke:#7C3AED,stroke-width:1.5px,color:#3B0764
    classDef store fill:#FFFBEB,stroke:#D97706,stroke-width:1.5px,color:#78350F
    classDef ext fill:#F8FAFC,stroke:#64748B,stroke-width:1.5px,color:#1E293B
    classDef ops fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#134E4A
    classDef obs fill:#ECFEFF,stroke:#0891B2,stroke-width:1.5px,color:#164E63

    class OWNER,GE,PT entry
    class REST,DET det
    class AE,ADK,RAG,VERTEX ai
    class PG,GCS,SEC store
    class EXT ext
    class SCHED,REFRESH,HK,TRUST,CI ops
    class OBS obs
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
