Goal: turn the Technical Analyst from a free-text ADK agent into a typed, validated, policy-bounded specialist, mirroring the Fundamental Analyst pipeline. Tracked in [Epic #101](https://github.com/ibudasov/forseti/issues/101).

> 📐 Authority: downgrade-only. Adjustment range \[-2, 0\]. The model never computes indicators, only cites deterministic facts by metric\_id. Default mode off.

## Why

- No contract: output is free text and can't be validated or tested
- The Critic never sees a technical view (always "absent")
- It can misquote RSI/SMA values undetected

## Target pipeline

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    IN(["<b>Inputs</b><br/>bars · features · VIX · earnings"])
    DTA("<b>DeterministicTechnicalAnalysis</b><br/>Deterministic baseline")
    REQ("<b>TechnicalAnalysisRequest</b><br/>Hashed, derived facts")
    TA("<b>TechnicalAnalyst.assess()</b><br/>Gemini JSON · validation · fallback")
    POL("<b>apply_technical_policy()</b><br/>Downgrade-only · off / shadow / enforced")
    EFF("<b>TechnicalAgentEffect</b><br/>Typed effect")
    OUT(["<b>Critic + Decision Synthesizer</b><br/>Downstream consumers"])

    IN --> DTA --> REQ --> TA --> POL --> EFF --> OUT

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class IN slate
    class DTA,REQ,POL,EFF blue
    class TA,OUT purple
```

## Roadmap

| Step | Issue | Delivers | Depends on |
| --- | --- | --- | --- |
| TA-1 | [#102](https://github.com/ibudasov/forseti/issues/102) | Deterministic technical baseline contract + ADR 007 | — |
| TA-2 | [#103](https://github.com/ibudasov/forseti/issues/103) | Context builder with \~25 derived, citable facts | TA-1 |
| TA-3 | [#104](https://github.com/ibudasov/forseti/issues/104) | Assessment schema + LLM service, numeric-claim validation | TA-2 |
| TA-4 | [#105](https://github.com/ibudasov/forseti/issues/105) | Policy, TECHNICAL\_AGENT\_MODE, migration, API + trace | TA-3 |
| TA-5 | [#106](https://github.com/ibudasov/forseti/issues/106) | Typed view to Critic/Synthesizer, no duplicate LLM call | TA-4 |
| TA-6 | [#107](https://github.com/ibudasov/forseti/issues/107) | Golden cases, offline/live eval, CI gate | TA-3/TA-4 |
| TA-7 | [#108](https://github.com/ibudasov/forseti/issues/108) | Shadow rollout, backtest, promotion go/no-go | TA-5, TA-6 |

## Open points

- Fundamental policy can currently promote decisions in enforced mode, which conflicts with the README "downgrade-only" rule; documented in TA-1, not changed
- TA-6 live and TA-7 need working GCP ADC and ingested market data (blocker carried over from the trust epic)

---

_Migrated from Notion on 2026-11-12._
