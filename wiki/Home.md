# Forseti wiki

**Forseti** is an AI decision-support system for swing-trade research on US equities (AI, neoclouds, defence, nuclear, green energy, quantum, robotics, space). It returns **Trade / Watchlist / No trade** with deterministic risk math (entry, stop-loss, take-profit, position size) and an evidence-grounded explanation. It is not an autonomous trading bot.

## System Architecture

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

See [System Architecture](System-Architecture) for component links.

## Start here

- [System Architecture](System-Architecture): architecture diagram and component links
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
