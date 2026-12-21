# The Sequential Pipeline Pattern (with Bounded Evaluator–Optimizer)

## Part 1: Conceptual & Academic Foundation

### Overview

The **Sequential Pipeline pattern** (also known as **Pipes and Filters** in classical software architecture, or **Prompt Chaining / Sequential Workflow** in LLM agent systems) decomposes a complex task into a **fixed, ordered sequence of stages**. Each stage performs a single, well-defined transformation and passes its output downstream until the final artifact is produced.

When paired with a terminal verification stage that can send the draft back for a bounded number of fixes, it forms a **Sequential Pipeline with a Bounded Evaluator–Optimizer (Generate-and-Review) loop**.

### Historical & Architectural Roots

- **1970s — Unix Pipelines:** Doug McIlroy's pipe-and-filter philosophy: compose small, single-purpose programs in a linear stream where each stage transforms data without knowing the internals of adjacent stages.
- **1996 — Architectural Formalization:** Mary Shaw & David Garlan (*Software Architecture: Perspectives on an Emerging Discipline*) and Buschmann et al. (*Pattern-Oriented Software Architecture, Volume 1*) formalized **Pipes and Filters** as a canonical architectural style for deterministic, staged data transformation.
- **2020s — Agentic Workflows:** In multi-agent LLM engineering (e.g., Anthropic's *Building Effective Agents* and Google ADK's *Workflow Agents*), deterministic sequential pipelines are recommended whenever task decomposition is known upfront—reserving dynamic LLM routing for genuinely open-ended tasks—and are frequently combined with an **Evaluator–Optimizer** tail to enforce quality and safety invariants.

---

### Core Components

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 50}}}%%
flowchart LR
    IN(["<b>Input</b>"])
    S1("<b>Stage 1</b><br/>Deterministic · Specialist")
    S2("<b>Stage 2</b><br/>Specialist")
    S3("<b>Stage 3</b><br/>Synthesizer · Generator")
    EV("<b>Stage 4</b><br/>Evaluator · Critic")
    OUT(["<b>Output</b>"])

    IN --> S1
    S1 --> S2
    S2 --> S3
    S3 --> EV
    EV -.->|"Revision requested<br/>(bounded, ≤ N)"| S3
    EV -->|"Accepted / Finalized"| OUT

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95

    class IN,OUT slate
    class S1 blue
    class S2,S3,EV purple
```

1. **Deterministic Spine (Control Flow):**
   A static, code-defined execution order. Control does *not* depend on a model choosing which agent to invoke next; every stage runs in a guaranteed sequence.
2. **Stages / Filters (Specialists):**
   Independent processing units with narrow responsibilities and explicit input/output contracts. Stages may mix deterministic code (rules, math, retrieval) and probabilistic LLM calls.
3. **Data Carrier (Pipes or Accumulating Context):**
   - *Strict pipe:* Stage $i$ consumes only the output of stage $i-1$.
   - *Accumulating shared state (context carrier):* Each stage writes its typed output to a named slot in a shared session/context object so later stages (such as a Synthesizer or Evaluator) can inspect *all* upstream outputs, not just the immediately preceding one.
4. **Bounded Evaluator–Optimizer Tail (Optional):**
   A mandatory terminal stage evaluates the generated draft against deterministic rules and/or semantic checks. If defects are found, it emits structured feedback and triggers at most $N$ revision passes (typically $N = 1$) before committing the final output.

---

### Properties, Strengths, and Limitations

| Dimension | Characteristics |
| :--- | :--- |
| **Predictability & Auditability** | Execution order is fixed by construction; traces, latency budgets, and token costs have tight, predictable upper bounds. |
| **Mandatory Guardrails** | Terminal review stages (critics, policy checks, schema validators) cannot be bypassed or forgotten by a routing model. |
| **Testability & Replay** | Deterministic control flow makes unit testing, golden-case evaluation, and cassette/fixture replay straightforward. |
| **Coupling** | Low implementation coupling between stages, moderate structural coupling to the fixed stage order. |
| **Rigidity (Trade-off)** | Cannot opportunistically reorder steps, skip irrelevant branches dynamically (unless explicit guards are coded), or recruit unanticipated specialists at runtime. |
| **Latency (Trade-off)** | Independent stages executed strictly in series incur additive latency unless split into a parallel fan-out/fan-in sub-stage. |

For a comparison with state-driven, opportunistic orchestration, see [Blackboard Pattern](Blackboard-Pattern).

---

## Part 2: How It Maps to Forseti

Forseti's agentic analysis workflow implements a **Deterministic Sequential Pipeline** with an **accumulating shared state** and a **bounded 1-step Evaluator–Optimizer revision loop** at the end.

### End-to-End Execution Flow in Forseti

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 45}}}%%
flowchart TB
    REQ(["<b>AnalyzeRequest</b><br/>Ticker / reference"])

    subgraph DET_STAGES["Deterministic Baseline"]
        direction TB
        R("<b>Stage 0 · Input Resolver</b><br/>Deterministic")
        DET("<b>Stage 1 · Deterministic Pipeline</b><br/>Vetoes · Checklist · Risk Math")
        R --> DET
    end

    subgraph LLM_STAGES["ADK Sequential Spine"]
        direction TB
        FA("<b>Stage 2 · Fundamental Analyst</b><br/>Typed assessment + policy")
        TA("<b>Stage 3 · Technical Analyst</b><br/>Typed assessment + policy")
        DS("<b>Stage 4 · Decision Synthesizer</b><br/>Typed memo + downgrade-only guardrail")
        CR("<b>Stage 5 · Critic / Guardrail</b><br/>Deterministic rules + LLM critique + policy")
        FA --> TA
        TA --> DS
        DS --> CR
        CR -.->|"revisions_requested == 1<br/>(MAX_CRITIC_REVISIONS = 1)"| DS
    end

    RES(["<b>AnalyzeResponse</b><br/>+ AnalysisTrace"])

    REQ --> R
    DET --> FA
    CR -->|"Finalized"| RES

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95

    class REQ,RES slate
    class R,DET blue
    class FA,TA,DS,CR purple

    style DET_STAGES fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style LLM_STAGES fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
```

### Component-to-Code Mapping

| Pattern Concept | Forseti Implementation | Location |
| :--- | :--- | :--- |
| **Deterministic Spine (Outer)** | `AgenticAnalysisWorkflow.analyze()` orchestrates ticker resolution, deterministic baseline, specialist policy runs, typed synthesis, and ADK execution in fixed order. | `agents/orchestration/workflow.py` |
| **Deterministic Spine (Inner ADK)** | `SequentialAgent` (`trade_analyst_supervisor`) executing `SPECIALIST_ORDER = (fundamental_analyst, technical_analyst, decision_synthesizer, critic_guardrail)`. Carries no model, prompt, or tools—pure control flow. | `agents/orchestration/registry.py` (`build_root_agent`) |
| **Accumulating Shared State** | Shared `AnalyzeResponse` (mutated under strict downgrade-only rules) plus ADK session `state_delta` keys: `fundamental_view`, `technical_view`, `draft_recommendation`, `critique`. | `agents/orchestration/registry.py`, `agents/orchestration/blackboard.py` |
| **Stage 0–1 (Deterministic Filters)** | `resolve_ticker()` and `analyze_request()` compute hard vetoes, checklist score, baseline decision, and immutable risk levels (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`). | `agents/tools/ticker_resolver.py`, `app/services/analyzer.py` |
| **Stage 2–3 (Specialist Filters)** | `FundamentalAnalyst` + `apply_fundamental_policy()` and `TechnicalAnalyst` + `apply_technical_policy()`. Executed via `ParallelAgent` (`specialist_fan_out`) and folded into ADK state by `BlackboardFundamentalAgent`, `BlackboardTechnicalAgent`, and `BlackboardPolicyFoldAgent`. | `app/services/fundamental_analyst.py`, `app/services/technical_analyst.py`, `agents/orchestration/blackboard.py` |
| **Stage 4 (Generator / Synthesizer)** | `DecisionSynthesizer` produces a typed, cited `DecisionMemo`, orchestrated on the blackboard by `BlackboardSynthesizerAgent`, guarded by `validate_risk_output()` and `apply_downgrade_only_transition()`. | `app/services/decision_synthesizer.py`, `agents/orchestration/blackboard.py` |
| **Stage 5 (Evaluator + Bounded Loop)** | `evaluate_deterministic_objections()` + `Critic` + `apply_critic_policy()`. When `effect.revisions_requested == 1`, `_apply_bounded_revision()` triggers at most one revision (`MAX_CRITIC_REVISIONS = 1`) through `DecisionSynthesizer`. | `app/services/critic.py`, `app/services/critic_rules.py`, `app/services/critic_policy.py`, `agents/orchestration/workflow.py` |
| **Decoupled Specialists** | All LLM specialists set `disallow_transfer_to_parent=True`, `disallow_transfer_to_peers=True`, and `NO_TOOLS_TEXT` so no specialist can hijack control flow. | `agents/orchestration/registry.py` |

---

### Why Forseti Uses This Pattern

Forseti's orchestration design is backed by a series of Architecture Decision Records:

1. **Structural Guarantee Over Prompt Compliance ([ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer)):**
   An earlier prototype used an LLM-routed **Supervisor** (`LlmAgent` with `transfer_to_agent`). Because execution order was probabilistic, the model could hallucinate invalid transfers or skip the terminal Critic. Replacing the supervisor with a model-less `SequentialAgent` guarantees by construction that every stage runs in order and `critic_guardrail` always executes last.
2. **Downgrade-Only Authority & Immutable Risk Math ([ADR 002](002-rag-never-touches-risk-math), [ADR 006](006-critic-authority-is-downgrade-only), [ADR 007](007-technical-analyst-authority-is-downgrade-only), [ADR 008](008-agent-authority)):**
   Each downstream stage can only preserve or *downgrade* the deterministic baseline decision and confidence—never upgrade them and never alter trade math. A sequential pipeline with explicit policy gates between stages makes these monotonic invariants simple to enforce and verify.
3. **Typed Contracts & Replayable Trust ([ADR 009](009-decision-synthesizer-contract)):**
   Because the stage sequence is fixed, offline cassette runners (`agents/orchestration/cassette_runner.py`), golden-case tests, and trust invariants (`tests/test_trust_invariants.py`) can deterministically verify every stage transition and revision path.

---

### Architectural Nuances in Forseti's Current Implementation

- **Shared-State Passing Without Opportunistic Control:** Writing views to ADK session state keys (`fundamental_view`, `technical_view`, `draft_recommendation`, `critique`) gives downstream stages blackboard-like *visibility* into all upstream artifacts, while keeping *control flow* strictly sequential.
- **Unified Blackboard Execution (Typed `BaseAgent` Topology):** When specialist modes (`FUNDAMENTAL_AGENT_MODE`, `TECHNICAL_AGENT_MODE`, `CRITIC_MODE`) are enabled, `BlackboardFundamentalAgent`, `BlackboardTechnicalAgent`, `BlackboardPolicyFoldAgent`, `CrossDomainTensionAgent`, `BlackboardSynthesizerAgent`, and `BlackboardCriticAgent` execute inside the deterministic ADK spine and emit validated results into `session.state` so the trace recorder sees a single unified trajectory (see [Blackboard Pattern](Blackboard-Pattern)).
- **Bounded Revision Outside the ADK Graph:** Because ADK's `SequentialAgent` is strictly linear, the bounded 1-step Critic → Synthesizer revision loop (`MAX_CRITIC_REVISIONS = 1`) is orchestrated by `_record_critic_policy_step()` inside `workflow.py` when the `critic_guardrail` event is observed.
- **Future Evolution Path:** Because `FundamentalAnalyst` and `TechnicalAnalyst` operate on largely independent inputs, the pipeline could introduce a parallel fan-out/fan-in stage—or evolve toward a deterministic-controller [Blackboard Pattern](Blackboard-Pattern)—without sacrificing Forseti's downgrade-only or replayability invariants.

---

## Key References

- Shaw, M., & Garlan, D. (1996). *Software Architecture: Perspectives on an Emerging Discipline*. Prentice Hall.
- Buschmann, F., Meunier, R., Rohnert, H., Sommerlad, P., & Stal, M. (1996). *Pattern-Oriented Software Architecture, Volume 1: A System of Patterns* (Chapter: Pipes and Filters). Wiley.
- Anthropic (2024). *Building Effective Agents* — Prompt Chaining and Evaluator–Optimizer workflows.
- Google ADK Documentation — *Workflow Agents (`SequentialAgent`)*.
- Forseti ADRs: [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer), [ADR 006](006-critic-authority-is-downgrade-only), [ADR 007](007-technical-analyst-authority-is-downgrade-only), [ADR 008](008-agent-authority), [ADR 009](009-decision-synthesizer-contract).
