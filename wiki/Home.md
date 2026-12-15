# Forseti wiki

**Forseti** is an AI decision-support system for swing-trade research on US equities (AI, neoclouds, defence, nuclear, green energy, quantum, robotics, space). It returns **Trade / Watchlist / No trade** with deterministic risk math (entry, stop-loss, take-profit, position size) and an evidence-grounded explanation. It is not an autonomous trading bot.

## System Architecture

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

See [System Architecture](System-Architecture) for the ingestion/CI/CD diagram and component links.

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
