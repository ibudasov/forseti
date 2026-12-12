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

![Forseti End-to-End Agentic Architecture](docs/assets/agentic-flow.svg)

- **Conversational boundary:** Authorized users access Forseti via **Gemini Enterprise** and the managed **ADK `LlmAgent`** (`forseti-conversational-agent` on Vertex AI Agent Engine), which calls private `forseti-api` over ID-token-authenticated HTTPS with verbatim output guardrails and zero direct database or secret access ([ADR 010](docs/adr/010-gemini-enterprise-identity-and-access.md)).
- **Deterministic authority ceiling:** The rules and risk engine always runs first to compute data gates, hard vetoes, checklist score, baseline verdict, and locked risk math (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`). Every downstream agent is strictly downgrade-only (`rank(agentic) ≤ rank(linear)`) and can never alter risk numbers ([ADR 002](docs/adr/002-rag-never-touches-risk-math.md), [ADR 008](docs/adr/008-agent-authority.md)).
- **Unified typed blackboard spine:** In agentic mode, a model-less ADK `SequentialAgent` (`trade_analyst_supervisor`) guarantees fixed control flow over `session.state` with zero LLM routing ([ADR 005](docs/adr/005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)):
  1. **Parallel specialist fan-out (`ParallelAgent`):** `fundamental_analyst` and `technical_analyst` run concurrently when enabled, writing typed views with bounded score adjustments `[-2, 0]`.
  2. **Sequential policy fold & tension resolution:** `specialist_policy_fold` applies policies strictly in order (`Rules → Fundamental → Technical`), followed by `cross_domain_tension` with at most one bounded, point-in-time-safe `pgvector` evidence lookup.
  3. **Typed synthesis & mandatory critic gate:** `decision_synthesizer` emits a cited `DecisionMemo` with zero risk fields ([ADR 009](docs/adr/009-decision-synthesizer-contract.md)), reviewed by `critic_guardrail` with at most one bounded revision pass (`MAX_CRITIC_REVISIONS = 1`) verified by a zero-token deterministic gate ([ADR 006](docs/adr/006-critic-authority-is-downgrade-only.md)).

For full GCP topology and detailed rule mechanics, see [Architecture on GCP](docs/architecture-gcp.md) and the [Trading Framework](wiki/domain-knowledge/Trading-Framework.md).
