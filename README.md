# Forseti

*Norse God of Justice · Deterministic Trade Verdict*

[![CI Tests](https://github.com/ibudasov/forseti/actions/workflows/test.yml/badge.svg)](https://github.com/ibudasov/forseti/actions/workflows/test.yml)
[![Coverage Badge](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/ibudasov/c379641f823db1522632b363883f81f4/raw/coverage.json)](https://github.com/ibudasov/forseti/actions/workflows/test.yml)

## Goal

**Forseti** is an AI-assisted decision-support system for swing-trade research on US equities across 13 sectors and high-conviction themes (AI, neoclouds, defence, nuclear, green energy, quantum, robotics, space, healthcare, financials, consumer, industrials, and energy). Given a ticker, it evaluates market, technical, fundamental, and earnings data to issue a **Trade**, **Watchlist**, or **No Trade** verdict backed by deterministic risk math (entry range, stop-loss, take-profit, and position sizing) and an evidence-grounded explanation — it is not an autonomous trading bot.

A deterministic rules and risk engine is authoritative in every mode: optional AI specialists (fundamental, technical, synthesizer, and critic) can contribute evidence or downgrade a verdict, but can never inflate scores or alter risk numbers.

## Agentic Flow

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph SPINE["Control · trade_analyst_supervisor · model-less SequentialAgent"]
        direction LR
        subgraph EVIDENCE["ParallelAgent · specialist_fan_out"]
            direction TB
            FA("<b>1a · Fundamental Analyst</b><br/>Gemini + RAG · adj [-2, 0]")
            TA("<b>1b · Technical Analyst</b><br/>Gemini + TA · adj [-2, 0]")
        end

        BB[("<b>Typed Blackboard</b><br/>ADK session.state<br/>Pydantic-validated slots")]

        subgraph REASON["Sequential Knowledge Sources"]
            direction TB
            FOLD("<b>2 · Policy Fold</b><br/>specialist_policy_fold · downgrade-only")
            TENSION("<b>3 · Cross-Domain Tension</b><br/>Conflict check · ≤ 1 pgvector lookup")
            SYNTH("<b>4 · Decision Synthesizer</b><br/>Cited DecisionMemo · zero risk fields")
            CRITIC("<b>5 · Critic Guardrail</b><br/>Objections · ≤ 1 bounded revision")
        end
    end

    FA -->|"fundamental_view"| BB
    TA -->|"technical_view"| BB
    BB <-->|"fundamental_effect · technical_effect"| FOLD
    BB <-->|"cross_domain_tension"| TENSION
    BB <-->|"decision_memo_result · draft"| SYNTH
    BB <-->|"critique · critic_effect"| CRITIC

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class FA,TA,SYNTH,CRITIC purple
    class FOLD,TENSION blue
    class BB green

    style SPINE    fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style EVIDENCE fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
    style REASON   fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

Agents never call each other: each one reads earlier typed slots from the shared blackboard (ADK `session.state`) and writes only its own slots, labelled on the edges. The model-less supervisor activates them in a fixed order (1a/1b in parallel, then 2 → 5) with no LLM routing. See the [Blackboard Pattern](wiki/architecture-and-decisions/Blackboard-Pattern.md).

- **Conversational boundary:** Authorized users access Forseti via **Gemini Enterprise** and the managed **ADK `LlmAgent`** (`forseti-conversational-agent` on Vertex AI Agent Engine), which calls private `forseti-api` over ID-token-authenticated HTTPS with verbatim output guardrails and zero direct database or secret access ([ADR 010](docs/adr/010-gemini-enterprise-identity-and-access.md)).
- **Deterministic authority ceiling:** The rules and risk engine always runs first to compute data gates, hard vetoes, checklist score, baseline verdict, and locked risk math (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`). Every downstream agent is strictly downgrade-only (`rank(agentic) ≤ rank(linear)`) and can never alter risk numbers ([ADR 002](docs/adr/002-rag-never-touches-risk-math.md), [ADR 008](docs/adr/008-agent-authority.md)).
- **Unified typed blackboard spine:** In agentic mode, a model-less ADK `SequentialAgent` (`trade_analyst_supervisor`) guarantees fixed control flow over `session.state` with zero LLM routing ([ADR 005](docs/adr/005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)):
  1. **Parallel specialist fan-out (`ParallelAgent`):** `fundamental_analyst` and `technical_analyst` run concurrently when enabled, writing typed views with bounded score adjustments `[-2, 0]`.
  2. **Sequential policy fold & tension resolution:** `specialist_policy_fold` applies policies strictly in order (`Rules → Fundamental → Technical`), followed by `cross_domain_tension` with at most one bounded, point-in-time-safe `pgvector` evidence lookup.
  3. **Typed synthesis & mandatory critic gate:** `decision_synthesizer` emits a cited `DecisionMemo` with zero risk fields ([ADR 009](docs/adr/009-decision-synthesizer-contract.md)), reviewed by `critic_guardrail` with at most one bounded revision pass (`MAX_CRITIC_REVISIONS = 1`) verified by a zero-token deterministic gate ([ADR 006](docs/adr/006-critic-authority-is-downgrade-only.md)).

For full GCP topology and detailed rule mechanics, see [Architecture on GCP](docs/architecture-gcp.md) and the [Trading Framework](wiki/domain-knowledge/Trading-Framework.md).

## How to Install & Start (One Prompt, No Coding Required)

You don't need to manually rewire Terraform files or dig through CI workflows yourself. Your AI assistant ([`AGENTS.md`](AGENTS.md) and the shipped [`cloud-setup`](.agents/skills/cloud-setup/SKILL.md) skill) sets everything up with you step by step — running read-only preflight checks first and pausing for your confirmation before every state-changing or cost-incurring action.

### Option 1: Copy-Paste This to Your AI Agent (Antigravity, Claude Code, Cursor, Codex)
```text
Read https://github.com/ibudasov/forseti (start with AGENTS.md and .agents/skills/cloud-setup/SKILL.md), fork and clone the repository with me, run read-only preflight checks, ask me for my GCP project, region, GitHub repo, and EUR budget alert parameters (never print or commit secrets or .tfvars!), and guide me step by step with confirmation gates to deploy and verify Forseti in my own Google Cloud project.
```

### Option 2: Install as a Standard Agent Skill (`skills.sh`)
```bash
npx skills add ibudasov/forseti --skill cloud-setup
```

### Option 3: Local Docker Compose Quickstart (Terminal)
```bash
git clone https://github.com/ibudasov/forseti.git
cd forseti
cp .env.example .env

# Sign in to Google Cloud ADC (mounted read-only into the app container for Vertex AI)
gcloud auth login --update-adc

# Run database migrations, start the API in Docker Compose, and ingest market + RAG data
make migrate
make up        # start in one terminal (http://127.0.0.1:8000)
make ingest    # run in a second terminal

# Analyze a ticker locally (set PIPELINE_MODE=agentic in .env to enable the full ADK blackboard spine)
make analyze ticker=NVDA
```

### Things You Can Just Say to Your Agent Afterward
* *"Set up and deploy Forseti in my own GCP project using the `cloud-setup` skill — check my local `gcloud` and `gh` setup first and ask before changing anything."*
* *"Run the zero-cost Cloud Scorecard verification on my deployment and explain any failing checks."*
* *"Screen the live universe on my cloud Forseti API, run full agentic analysis on any `trade` candidates, and preview Alpaca Paper bracket orders without submitting yet."*
* *"Analyze `NVDA` and walk me through the fundamental view, technical view, Critic objections, and locked risk math."*
