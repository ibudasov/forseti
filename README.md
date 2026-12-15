```text
     ᛟ  ═══════════════════════════════════════════════════════════════  ᛟ
    ╱│╲                                                                 ╱│╲
   ╱ │ ╲     ███████╗ ██████╗ ██████╗ ███████╗███████╗████████╗██╗     ╱ │ ╲
  ╱  │  ╲    ██╔════╝██╔═══██╗██╔══██╗██╔════╝██╔════╝╚══██╔══╝██║    ╱  │  ╲
 ▕───┼───▏   █████╗  ██║   ██║██████╔╝███████╗█████╗     ██║   ██║   ▕───┼───▏
  ╲  │  ╱    ██╔══╝  ██║   ██║██╔══██╗╚════██║██╔══╝     ██║   ██║    ╲  │  ╱
   ╲ │ ╱     ██║     ╚██████╔╝██║  ██║███████║███████╗   ██║   ██║     ╲ │ ╱
    ╲│╱      ╚═╝      ╚═════╝ ╚═╝  ╚═╝╚══════╝╚══════╝   ╚═╝   ╚═╝      ╲│╱
     ᛟ  ═════  Norse God of Justice · Deterministic Trade Verdict  ═════  ᛟ
```

[![CI Tests](https://github.com/ibudasov/forseti/actions/workflows/test.yml/badge.svg)](https://github.com/ibudasov/forseti/actions/workflows/test.yml)
[![Coverage Badge](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/ibudasov/c379641f823db1522632b363883f81f4/raw/coverage.json)](https://github.com/ibudasov/forseti/actions/workflows/test.yml)

## Goal

**Forseti** is an AI-assisted decision-support system for swing-trade research on US equities across high-conviction themes (AI, neoclouds, defence, nuclear, green energy, quantum, robotics, and space). Given a ticker, it evaluates market, technical, fundamental, and earnings data to issue a **Trade**, **Watchlist**, or **No Trade** verdict backed by deterministic risk math (entry range, stop-loss, take-profit, and position sizing) and an evidence-grounded explanation — it is not an autonomous trading bot.

A deterministic rules and risk engine is authoritative in every mode: optional AI specialists (fundamental, technical, synthesizer, and critic) can contribute evidence or downgrade a verdict, but can never inflate scores or alter risk numbers.

## Agentic Flow

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 50}}}%%
flowchart TB
    subgraph CONV_LAYER["Conversational & Enterprise Layer · Google Cloud"]
        direction LR
        USER(["<b>Authorized User</b><br/>Owner / Group"])
        GE("<b>Gemini Enterprise</b><br/>Discovery Engine (eu) · NO_CONTENT")
        CONV("<b>Conversational Agent</b><br/>ADK LlmAgent · Vertex AI Agent Engine<br/>OpenAPIToolset · Verbatim guardrails")
        DIRECT(["<b>Direct Callers</b><br/>Owner CLI / Ops / Paper Trading"])
        USER -->|"agentspaceUser"| GE
        GE -->|"aiplatform.user"| CONV
    end

    subgraph API["Private Analysis Service · forseti-api (Cloud Run)"]
        DET("<b>Deterministic Baseline · Rules & Risk Engine</b><br/>Data gate · Hard vetoes · Checklist · Locked risk math<br/>Authoritative Ceiling · ADR 002 / 008")

        subgraph SPINE["ADK SequentialAgent · trade_analyst_supervisor (ADR 005)"]
            subgraph PAR["ParallelAgent · specialist_fan_out"]
                direction LR
                FA("<b>Fundamental Analyst</b><br/>Gemini + RAG · adj [-2, 0]<br/>writes fundamental_view")
                TA("<b>Technical Analyst</b><br/>Gemini + TA · adj [-2, 0]<br/>writes technical_view")
            end

            FOLD("<b>Policy Fold</b> · specialist_policy_fold<br/>Sequential: Rules → Fund → Tech · Downgrade ceiling")
            TENSION("<b>Cross-Domain Tension</b> · cross_domain_tension<br/>Conflict check · ≤ 1 bounded pgvector lookup")
            SYNTH("<b>Decision Synthesizer</b> · decision_synthesizer<br/>Typed DecisionMemo · Cited claims · Zero risk fields · ADR 009")
            CRITIC("<b>Critic / Guardrail</b> · critic_guardrail<br/>Deterministic objections · 1-call Gemini · Downgrade / no_trade")
        end

        BB[("<b>Typed Blackboard · ADK session.state</b><br/>analysis_response · fundamental_view · technical_view<br/>cross_domain_tension · decision_memo · critique")]
    end

    subgraph PLATFORM["GCP Data, Models & Observability"]
        direction LR
        SQL[("<b>Cloud SQL Postgres 15 + pgvector</b><br/>Market & RAG store · agent_runs & traces")]
        VERTEX("<b>Vertex AI Gemini Models</b><br/>off / shadow / enforced · off = 0 LLM calls")
        OUT(["<b>Final Verdict & Observability</b><br/>Trade · Watchlist · No Trade + locked risk math<br/>rank(agentic) ≤ rank(linear) · Cloud Trace & metrics"])
    end

    CONV -->|"Private HTTPS · GCP ID Token (run.invoker)<br/>W3C Trace & Session Headers"| DET
    DIRECT -.->|"GCP ID Token"| DET

    DET -->|"agentic"| FA
    DET -->|"agentic"| TA
    FA --> FOLD
    TA --> FOLD
    FOLD --> TENSION
    TENSION --> SYNTH
    SYNTH --> CRITIC

    CRITIC -.->|"Bounded revise (MAX = 1)<br/>+ 0-token deterministic gate"| SYNTH

    DET -.->|"seeds baseline"| BB
    CRITIC <-.->|"typed Pydantic state deltas"| BB

    DET <-->|"Market & RAG data"| SQL
    BB -->|"Persists agent_runs & traces"| SQL
    CRITIC -.->|"Vertex AI Gemini<br/>(specialists · synth · critic)"| VERTEX
    CRITIC -->|"Verdict & Cloud Trace"| OUT

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class USER,DIRECT,OUT slate
    class GE,DET,FOLD blue
    class CONV,FA,TA,TENSION,SYNTH,CRITIC,VERTEX purple
    class BB,SQL green

    style CONV_LAYER fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style API        fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style SPINE      fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
    style PAR        fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
    style PLATFORM   fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

- **Conversational boundary:** Authorized users access Forseti via **Gemini Enterprise** and the managed **ADK `LlmAgent`** (`forseti-conversational-agent` on Vertex AI Agent Engine), which calls private `forseti-api` over ID-token-authenticated HTTPS with verbatim output guardrails and zero direct database or secret access ([ADR 010](docs/adr/010-gemini-enterprise-identity-and-access.md)).
- **Deterministic authority ceiling:** The rules and risk engine always runs first to compute data gates, hard vetoes, checklist score, baseline verdict, and locked risk math (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`). Every downstream agent is strictly downgrade-only (`rank(agentic) ≤ rank(linear)`) and can never alter risk numbers ([ADR 002](docs/adr/002-rag-never-touches-risk-math.md), [ADR 008](docs/adr/008-agent-authority.md)).
- **Unified typed blackboard spine:** In agentic mode, a model-less ADK `SequentialAgent` (`trade_analyst_supervisor`) guarantees fixed control flow over `session.state` with zero LLM routing ([ADR 005](docs/adr/005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)):
  1. **Parallel specialist fan-out (`ParallelAgent`):** `fundamental_analyst` and `technical_analyst` run concurrently when enabled, writing typed views with bounded score adjustments `[-2, 0]`.
  2. **Sequential policy fold & tension resolution:** `specialist_policy_fold` applies policies strictly in order (`Rules → Fundamental → Technical`), followed by `cross_domain_tension` with at most one bounded, point-in-time-safe `pgvector` evidence lookup.
  3. **Typed synthesis & mandatory critic gate:** `decision_synthesizer` emits a cited `DecisionMemo` with zero risk fields ([ADR 009](docs/adr/009-decision-synthesizer-contract.md)), reviewed by `critic_guardrail` with at most one bounded revision pass (`MAX_CRITIC_REVISIONS = 1`) verified by a zero-token deterministic gate ([ADR 006](docs/adr/006-critic-authority-is-downgrade-only.md)).

For full GCP topology and detailed rule mechanics, see [Architecture on GCP](docs/architecture-gcp.md) and the [Trading Framework](wiki/domain-knowledge/Trading-Framework.md).
