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
---
config:
  theme: base
  flowchart:
    curve: basis
    padding: 14
  themeVariables:
    fontFamily: "Google Sans, Roboto, -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
    fontSize: "13px"
    primaryColor: "#E8F0FE"
    primaryTextColor: "#202124"
    primaryBorderColor: "#4285F4"
    lineColor: "#5F6368"
    secondaryColor: "#F8F9FA"
    tertiaryColor: "#FFFFFF"
    edgeLabelBackground: "#FFFFFF"
---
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
        DET("<b>Deterministic Baseline · Rules & Risk Engine</b><br/>Data gate · Hard vetoes · Checklist · Locked risk math<br/><i>Authoritative Ceiling · ADR 002 / 008</i>")

        subgraph SPINE["ADK SequentialAgent · trade_analyst_supervisor (ADR 005)"]
            subgraph PAR["ParallelAgent · specialist_fan_out"]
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
        SQL[("<b>Cloud SQL Postgres 15 + pgvector</b><br/>Market & RAG store · agent_runs & traces")]
        VERTEX("<b>Vertex AI Gemini Models</b><br/>off / shadow / enforced · off = 0 LLM calls")
        OUT(["<b>Final Verdict & Observability</b><br/>Trade · Watchlist · No Trade + locked risk math<br/>rank(agentic) ≤ rank(linear) · Cloud Trace & metrics"])
    end

    %% Private HTTPS ID-token boundary (links 2-3)
    CONV -->|"Private HTTPS · GCP ID Token (run.invoker)<br/>W3C Trace & Session Headers"| DET
    DIRECT -.->|"GCP ID Token"| DET

    %% Deterministic baseline -> ADK SequentialAgent spine (links 4-10)
    DET -->|"agentic"| FA
    DET -->|"agentic"| TA
    FA --> FOLD
    TA --> FOLD
    FOLD --> TENSION
    TENSION --> SYNTH
    SYNTH --> CRITIC

    %% Bounded Critic revision loop (link 11)
    CRITIC -.->|"Bounded revise (MAX = 1)<br/>+ 0-token deterministic gate"| SYNTH

    %% Typed Blackboard coordination (links 12-13)
    DET -.->|"seeds baseline"| BB
    CRITIC <-.->|"typed Pydantic state deltas"| BB

    %% Persistence, Gemini models & verdict output (links 14-17)
    DET <-->|"Market & RAG data"| SQL
    BB -->|"Persists agent_runs & traces"| SQL
    CRITIC -.->|"Vertex AI Gemini<br/>(specialists · synth · critic)"| VERTEX
    CRITIC -->|"Verdict & Cloud Trace"| OUT

    %% Google Cloud / Material Design node palette
    classDef gcpNeutral fill:#F1F3F4,stroke:#5F6368,stroke-width:1.5px,color:#202124
    classDef gcpBlue fill:#E8F0FE,stroke:#1A73E8,stroke-width:2px,color:#174EA6
    classDef gcpGreen fill:#E6F4EA,stroke:#1E8E3E,stroke-width:2px,color:#137333
    classDef gcpYellow fill:#FEF7E0,stroke:#F9AB00,stroke-width:2px,color:#7A4F01
    classDef gcpRed fill:#FCE8E6,stroke:#D93025,stroke-width:2px,color:#A50E0E

    class USER gcpNeutral
    class GE,CONV,FA,TA,SYNTH,VERTEX gcpBlue
    class DIRECT,DET,FOLD,SQL gcpGreen
    class TENSION,BB gcpYellow
    class CRITIC,OUT gcpRed

    %% Google Cloud container styling
    style CONV_LAYER fill:#F8FAFD,stroke:#AECBFA,stroke-width:1.5px,stroke-dasharray:6 4,color:#1967D2
    style API fill:#F8F9FA,stroke:#DADCE0,stroke-width:1.5px,color:#137333
    style SPINE fill:#FFFFFF,stroke:#4285F4,stroke-width:2px,stroke-dasharray:6 4,color:#1967D2
    style PAR fill:#F8FBFF,stroke:#8AB4F8,stroke-width:1.5px,stroke-dasharray:4 3,color:#1967D2
    style PLATFORM fill:#FFFFFF,stroke:#DADCE0,stroke-width:1.5px,color:#3C4043

    %% Semantic Google-colored connector styling
    linkStyle 0,1 stroke:#5F6368,stroke-width:1.6px,color:#3C4043
    linkStyle 2 stroke:#1A73E8,stroke-width:2px,color:#174EA6
    linkStyle 3 stroke:#1E8E3E,stroke-width:1.6px,stroke-dasharray:5 3,color:#137333
    linkStyle 4,5,6,7,8,9,10 stroke:#5F6368,stroke-width:1.6px,color:#3C4043
    linkStyle 11 stroke:#D93025,stroke-width:2px,stroke-dasharray:5 3,color:#A50E0E
    linkStyle 12,13 stroke:#E37400,stroke-width:1.6px,stroke-dasharray:4 3,color:#B06000
    linkStyle 14,15 stroke:#1E8E3E,stroke-width:1.6px,color:#137333
    linkStyle 16 stroke:#1A73E8,stroke-width:1.6px,stroke-dasharray:4 3,color:#174EA6
    linkStyle 17 stroke:#D93025,stroke-width:2px,color:#A50E0E
```

- **Conversational boundary:** Authorized users access Forseti via **Gemini Enterprise** and the managed **ADK `LlmAgent`** (`forseti-conversational-agent` on Vertex AI Agent Engine), which calls private `forseti-api` over ID-token-authenticated HTTPS with verbatim output guardrails and zero direct database or secret access ([ADR 010](docs/adr/010-gemini-enterprise-identity-and-access.md)).
- **Deterministic authority ceiling:** The rules and risk engine always runs first to compute data gates, hard vetoes, checklist score, baseline verdict, and locked risk math (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`). Every downstream agent is strictly downgrade-only (`rank(agentic) ≤ rank(linear)`) and can never alter risk numbers ([ADR 002](docs/adr/002-rag-never-touches-risk-math.md), [ADR 008](docs/adr/008-agent-authority.md)).
- **Unified typed blackboard spine:** In agentic mode, a model-less ADK `SequentialAgent` (`trade_analyst_supervisor`) guarantees fixed control flow over `session.state` with zero LLM routing ([ADR 005](docs/adr/005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)):
  1. **Parallel specialist fan-out (`ParallelAgent`):** `fundamental_analyst` and `technical_analyst` run concurrently when enabled, writing typed views with bounded score adjustments `[-2, 0]`.
  2. **Sequential policy fold & tension resolution:** `specialist_policy_fold` applies policies strictly in order (`Rules → Fundamental → Technical`), followed by `cross_domain_tension` with at most one bounded, point-in-time-safe `pgvector` evidence lookup.
  3. **Typed synthesis & mandatory critic gate:** `decision_synthesizer` emits a cited `DecisionMemo` with zero risk fields ([ADR 009](docs/adr/009-decision-synthesizer-contract.md)), reviewed by `critic_guardrail` with at most one bounded revision pass (`MAX_CRITIC_REVISIONS = 1`) verified by a zero-token deterministic gate ([ADR 006](docs/adr/006-critic-authority-is-downgrade-only.md)).

For full GCP topology and detailed rule mechanics, see [Architecture on GCP](docs/architecture-gcp.md) and the [Trading Framework](wiki/domain-knowledge/Trading-Framework.md).
