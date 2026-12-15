# The Hierarchical / Supervisor Pattern (Orchestrator–Workers)

## Part 1: Conceptual & Academic Foundation

### Overview

The **Supervisor pattern** (also called **Hierarchical Multi-Agent Orchestration**, **Orchestrator–Workers**, or **Hub-and-Spoke Delegation**) organizes a multi-agent system around a central **Supervisor** (Coordinator / Manager) agent that receives the top-level goal, decides which **Specialist Worker** agents or tools to invoke, delegates subtasks to them, inspects their results, and synthesizes the final response.

Unlike a [Sequential Pipeline](Sequential-Pipeline-Pattern) (where order is fixed in code) or a [Blackboard](Blackboard-Pattern) (where specialists coordinate indirectly through shared state), control flow in the Supervisor pattern is **centralized and dynamically decided by the Supervisor at runtime**.

### Historical & Architectural Roots

- **1980 — Contract Net Protocol:** Reid G. Smith formalized manager–contractor task decomposition in distributed AI, where a manager node breaks down a problem, delegates subtasks to capable worker nodes, and integrates their returned results.
- **1990s — Master–Worker Pattern:** Formalized in parallel and distributed software architecture (e.g., Buschmann et al., *POSA1*) as a clean separation between coordination/decomposition (Master) and execution (Workers).
- **2020s — LLM Agent Orchestration:** Widely adopted across modern LLM agent frameworks (Anthropic's *Orchestrator–Workers* pattern, Google ADK's `LlmAgent` with `sub_agents` / `transfer_to_agent`, LangGraph Supervisor, AutoGen, and OpenAI Agents SDK handoffs) for tasks where subtasks cannot be fully predicted in advance.

---

### Core Components

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart TB
    USER(["<b>User / Goal</b><br/>Top-level request"])
    SUP("<b>Supervisor Agent</b><br/>LLM Router · Planner")
    T("<b>Shared Tools</b><br/>Deterministic functions")
    OUT(["<b>Synthesized Response</b><br/>Final output"])

    subgraph WORKERS["Specialist Workers"]
        direction LR
        W1("<b>Specialist Worker A</b><br/>Sub-agent")
        W2("<b>Specialist Worker B</b><br/>Sub-agent")
        W3("<b>Specialist Worker C</b><br/>Sub-agent")
    end

    USER --> SUP
    SUP <-->|"Tool call"| T
    SUP <-->|"Delegate / Transfer"| W1
    SUP <-->|"Delegate / Transfer"| W2
    SUP <-->|"Delegate / Transfer"| W3
    SUP --> OUT

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95

    class USER,OUT slate
    class T blue
    class SUP,W1,W2,W3 purple

    style WORKERS fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
```

1. **Supervisor (Orchestrator / Root Agent):**
   Holds the high-level objective, routing prompt, and awareness of every worker's role and description. At each turn, it decides whether to call a tool, delegate to a worker, ask a worker to retry, or conclude with a final answer.
2. **Specialist Workers (Sub-Agents):**
   Domain-specific agents with focused instructions (and optionally dedicated tools). Workers execute narrow subtasks and return findings or control back to the supervisor.
3. **Delegation Mechanism:**
   Implementations typically use one of two mechanics:
   - **Agent-as-Tool (Call–Return):** Workers are wrapped as callable functions. The supervisor issues a structured call, receives the worker's output as a tool result, and *always* retains control.
   - **Control Transfer / Handoff (e.g., `transfer_to_agent`):** Execution control transfers to the chosen sub-agent, which appends to the shared conversation and transfers control back to the supervisor (or onward to a peer).

---

### Execution Lifecycle

1. **Receive Goal:** The supervisor receives the user request or task specification.
2. **Plan & Route:** The supervisor inspects its instructions, worker descriptions, and conversation history to pick the next action (tool call, worker delegation, or termination).
3. **Delegate:** The selected worker executes its subtask using the delegated context.
4. **Observe & Re-plan:** Control returns to the supervisor, which evaluates whether the result is sufficient, whether another specialist is needed, or whether a follow-up/retry is required.
5. **Synthesize & Finish:** Once satisfied, the supervisor (or a designated synthesis worker) produces the final output.

---

### Strengths, Failure Modes, and Trade-offs

#### Strengths
- **Dynamic decomposition:** Excels when the required subtasks depend on the input and cannot be hardcoded upfront (e.g., open-ended coding, research, or multi-turn conversational assistants).
- **Single point of accountability:** One orchestrator owns planning, retries, and final synthesis.
- **Natural conversational fit:** Easy to integrate with multi-turn user interaction, clarifying questions, and adaptive tool use.

#### Common Failure Modes (Especially with LLM Supervisors)
- **Probabilistic ordering & skipped guardrails:** Because routing depends on LLM judgment, the supervisor may invoke specialists out of order or **skip mandatory terminal checks** (such as a critic or compliance guardrail).
- **Transfer / tool-call hallucinations:** When handoff primitives (like `transfer_to_agent`) are exposed to workers or mixed with function tools, models can invent non-existent tool names, invoke agent names as functions, or transfer to themselves.
- **Supervisor bottleneck & token inflation:** Every decision round-trips through the supervisor, adding latency, token overhead, and a single point of failure.
- **Weaker reproducibility:** Non-deterministic routing makes regression testing, golden-case evaluation, and offline replay harder than in deterministic graphs.

#### Comparison with Adjacent Patterns

| Dimension | Supervisor (LLM-Routed) | [Sequential Pipeline](Sequential-Pipeline-Pattern) | [Blackboard](Blackboard-Pattern) |
| :--- | :--- | :--- | :--- |
| **Who chooses what runs next?** | Supervisor LLM at runtime | Fixed code / static graph | Controller inspecting shared state |
| **Ordering guarantee** | Probabilistic (prompt-driven) | Guaranteed by construction | Rule- or agenda-driven |
| **Mandatory guardrail safety** | Risk of being skipped | Guaranteed to run | Enforced by controller / write-gate |
| **Best fit** | Open-ended, input-dependent tasks | Known, fixed multi-stage workflows | Iterative, multi-disciplinary state refinement |

---

## Part 2: Relation to Forseti

Forseti **originally started its agentic layer using the Hierarchical / Supervisor pattern** before migrating to a deterministic [Sequential Pipeline](Sequential-Pipeline-Pattern).

### How Forseti Initially Implemented It (Aug 10 – Oct 7, 2026)

When the agentic workflow was introduced in **Issue `#17`** (commit `05280fae`, Aug 10, 2026) and wired into a runnable workflow in **Issue `#20`** (commit `8a8d6921`, Aug 13, 2026), [ADR 003](003-adk-vs-langgraph) explicitly selected Google ADK for its *"first-class supervisor + specialist topology"*.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart TB
    SUP("<b>trade_analyst_supervisor</b><br/>LlmAgent · Gemini")
    TOOLS("<b>5 Deterministic Tools</b><br/>input_resolver · structured_data_collector<br/>retriever · risk_manager · rules_engine")

    subgraph SPECS["Specialist Sub-Agents (LlmAgent)"]
        direction LR
        FA("<b>fundamental_analyst</b><br/>LlmAgent")
        TA("<b>technical_analyst</b><br/>LlmAgent")
        DS("<b>decision_synthesizer</b><br/>LlmAgent")
        CR("<b>critic_guardrail</b><br/>LlmAgent")
    end

    SUP <-->|"FunctionTool calls"| TOOLS
    SUP <-->|"transfer_to_agent"| FA
    SUP <-->|"transfer_to_agent"| TA
    SUP <-->|"transfer_to_agent"| DS
    SUP <-->|"transfer_to_agent"| CR

    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95

    class TOOLS blue
    class SUP,FA,TA,DS,CR purple

    style SPECS fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
```

In that initial design (`agents/orchestration/registry.py` at `05280fae`):
- `build_root_agent()` constructed an **`LlmAgent`** named `trade_analyst_supervisor` with a Gemini model, all 5 deterministic `FunctionTool`s, and all 4 specialist `sub_agents`.
- The supervisor's instruction described the intended workflow in prose and relied on the LLM to invoke tools and delegate to specialists via `transfer_to_agent`.
- Specialists had no `output_key` session state slots and no `disallow_transfer_*` guards; context flowed through the shared ADK conversation history.

### Why Forseti Migrated Away From It

1. **Real tracing exposed runtime routing behavior (Issue `#22`, Sep 6–9, 2026):**
   Commits `0a1cdb43` and `08164136` replaced the initial fabricated trace steps (`_initial_steps`) with real observational ADK event tracing, making the supervisor's actual delegation behavior visible.
2. **Hallucinated transfers on leaf specialists (commit `26664695`, Sep 25, 2026):**
   Because ADK exposed `transfer_to_agent` to tool-less leaf specialists, models hallucinated function calls (calling specialist names as tools or transferring to themselves). Commit `26664695` patched this with `disallow_transfer_to_parent=True`, `disallow_transfer_to_peers=True`, and `NO_TOOLS_TEXT`, while adding explicit `transfer_to_agent` instructions to the supervisor.
3. **Structural mismatch with a fixed, guardrail-gated workflow (Issue `#84` → PR `#91`, Oct 7, 2026):**
   As recorded in [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer), Forseti's analysis order is fixed (`Fundamental → Technical → Synthesizer → Critic`), and `critic_guardrail` is a **mandatory terminal guardrail**. Leaving execution order to an LLM supervisor meant the model could reorder stages or skip the Critic entirely. Issue `#84` replaced the `LlmAgent` supervisor with a model-less `SequentialAgent` spine and frozen `output_key` session state.

### Remaining Footprint & Future Applicability in Forseti

- **Legacy naming kept for compatibility:** `ROOT_AGENT_NAME` in `agents/orchestration/registry.py` is still `"trade_analyst_supervisor"` so trace parsers, replay cassettes, and observability queries remain backward-compatible.
- **Defensive flags retained:** `disallow_transfer_to_parent=True` and `disallow_transfer_to_peers=True` remain on every specialist as belt-and-braces protection.
- **Where the Supervisor pattern *does* fit the roadmap:** While the core analysis engine (`POST /analyze`) requires deterministic control flow, the planned **Week 11 conversational agent on Vertex AI Agent Engine** ([Roadmap](Roadmap)) is a natural fit for a thin Supervisor/Router agent—handling open-ended user questions in chat and dynamically delegating to Forseti's typed API tools (`analyze_ticker`, `get_ticker`, `list_universe`).

---

## Key References

- Smith, R. G. (1980). *The Contract Net Protocol: High-Level Communication and Control in a Distributed Problem Solver*. IEEE Transactions on Computers, C-29(12), 1104–1113.
- Buschmann, F., Meunier, R., Rohnert, H., Sommerlad, P., & Stal, M. (1996). *Pattern-Oriented Software Architecture, Volume 1: A System of Patterns* (Chapter: Master–Worker). Wiley.
- Anthropic (2024). *Building Effective Agents* — Orchestrator–Workers workflow.
- Google ADK Documentation — *Multi-Agent Systems (`LlmAgent`, `sub_agents`, `transfer_to_agent`)*.
- Forseti history & ADRs: [ADR 003](003-adk-vs-langgraph), [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer), Issues `#17`, `#20`, `#22`, `#84`, and commits `05280fae`, `8a8d6921`, `26664695`, `112d6ceb`.
