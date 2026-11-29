# ADR 005 — Deterministic sequential spine instead of LLM-routed agent transfer

## Status

Accepted.

In `#243`, Forseti retired the legacy `LlmAgent` builders, instruction-templated
`output_key` slots, and `Typed*ViewAgent` wrappers, making the typed `BaseAgent`
blackboard spine the sole orchestration path.

## Context

The first version of the ADK orchestration used an `LlmAgent` root supervisor
with specialist sub-agents and prompt text telling the model when to call
`transfer_to_agent`. That design left execution order to model judgement even
though the workflow is a fixed pipeline: Fundamental Analyst → Technical
Analyst → Decision Synthesizer → Critic/Guardrail.

This showed the failure mode behind the 2666469 hallucination symptom: the
model could invent or misuse transfer behaviour instead of reliably following a
fixed sequence. Prompt edits can reduce that risk, but they cannot remove it.

The roadmap also treats the Critic/Guardrail as a mandatory terminal stage. A
guardrail that can be skipped by the same supervisor model it is supposed to
check is worse than no guardrail, because it creates false confidence that a
review step happened when it may not have.

Google ADK guidance for generate-and-review workflows is to model fixed
multi-step pipelines explicitly in the agent graph rather than hoping prompt
instructions force the model to visit each stage in order.

## Decision

Replace the LLM-routed root supervisor with an ADK `SequentialAgent` named
`trade_analyst_supervisor`.

The sequential spine runs these specialists in a fixed order:

1. `fundamental_analyst`
2. `technical_analyst`
3. `decision_synthesizer`
4. `critic_guardrail`

The root sequential agent carries no model, no instruction, and no tools. It
exists only to encode control flow. Each specialist writes its output into ADK
session state via a stable `output_key`, and downstream specialists read those
state values through instruction templating.

## Consequences

- Specialist execution order is guaranteed by construction rather than by model
  compliance with prompt text.
- `critic_guardrail` always runs last in the agent layer and can no longer be
  skipped by supervisor output.
- Agent names stay unchanged, so trace parsing, skip-reason reporting, replay
  fixtures, and observability code continue to key off the same identifiers.
- The change is limited to orchestration. Deterministic tools, rules, and risk
  math remain unchanged.

## Rejected alternative

Keep the root as an `LlmAgent` and keep patching the supervisor prompt.

Rejected because the problem is structural, not editorial. As long as the root
model decides whether and when to transfer, the ordering contract remains
probabilistic, and the guardrail remains skippable.

## Addendum (#217 / #214–#216): Typed Blackboard Spine & Parallel Specialist Fan-Out

The root `SequentialAgent` (`trade_analyst_supervisor`) now orchestrates typed
ADK `BaseAgent` blackboard nodes (`agents/orchestration/blackboard.py`) that
read and write validated Pydantic artifacts on `session.state`:

1. `specialist_fan_out` (`ParallelAgent`) runs `fundamental_analyst` and
   `technical_analyst` concurrently when both are enabled, followed by
   `specialist_policy_fold` which folds policies strictly sequentially
   (`Rules -> Fundamental -> Technical`) and preserves `SPECIALIST_ORDER` trace
   steps and `context_hash` determinism.
2. `cross_domain_tension` detects specialist conflicts and performs at most one
   bounded, point-in-time-safe `pgvector` evidence lookup.
3. `decision_synthesizer` synthesizes the typed memo from `session.state`.
4. `critic_guardrail` runs as a single-call typed node (zero tokens when
   `CRITIC_MODE=off`, max 1 Critic LLM call when `shadow`/`enforced`, zero
   redundant ADK tokens) with bounded `revise` routing (`MAX_CRITIC_REVISIONS = 1`)
   and a mandatory zero-token post-revision `evaluate_deterministic_objections`
   gate.

## Addendum (#243): Unified Typed Blackboard Spine, `*_MODE=off` Semantics & `adk-web`

- **Single `BaseAgent` spine with zero `LlmAgent` slots**:
  `build_specialist_agents`, `build_root_agent`, and `build_agent_registry`
  (`agents/orchestration/registry.py`) unconditionally construct the six
  `Blackboard*Agent` nodes (`BlackboardFundamentalAgent`,
  `BlackboardTechnicalAgent`, `BlackboardPolicyFoldAgent`,
  `CrossDomainTensionAgent`, `BlackboardSynthesizerAgent`,
  `BlackboardCriticAgent` in `agents/orchestration/blackboard.py`) across all 27
  combinations of `(FUNDAMENTAL_AGENT_MODE, TECHNICAL_AGENT_MODE, CRITIC_MODE)`
  with zero `LlmAgent` slots.
- **Conditional `specialist_fan_out`**: `build_root_agent` wraps
  `fundamental_analyst` and `technical_analyst` in `specialist_fan_out`
  (`ParallelAgent`) if and only if both effective specialist modes are
  non-`"off"`; otherwise `fundamental_analyst` and `technical_analyst` run
  sequentially directly under `trade_analyst_supervisor` (`SequentialAgent`).
- **Consistent `*_MODE=off` `0`-LLM / `0`-token semantics**:
  - `FUNDAMENTAL_AGENT_MODE=off`: `BlackboardFundamentalAgent` writes
    `NEUTRAL_FUNDAMENTAL_VIEW` (`status="absent"`) to `fundamental_view` with
    `0` LLM calls and `0` tokens.
  - `TECHNICAL_AGENT_MODE=off`: `BlackboardTechnicalAgent` writes
    `NEUTRAL_TECHNICAL_VIEW` (`status="absent"`) to `technical_view` with `0`
    LLM calls and `0` tokens.
  - `CrossDomainTensionAgent` calls `resolve_embedding_client()` only when both
    specialists produced assessments (`fundamental_res is not None and
    technical_res is not None`).
  - `CRITIC_MODE=off`: `BlackboardCriticAgent` writes
    `{"status": "skipped", "reason": "critic_mode_off"}` (`critic_revision_count=0`)
    with `0` LLM calls and `0` tokens.
- **Legacy wrapper & builder retirement**: Deleted legacy `LlmAgent` builders,
  `NO_TOOLS_TEXT`, `_is_blackboard_active`, instruction-templated `output_key`
  slots, and `TypedAnalystViewAgent`, `TypedTechnicalViewAgent`,
  `TypedDecisionMemoAgent`, and `TypedCriticViewAgent` from
  `agents/orchestration/typed_view_agent.py` (which retains only
  `render_fundamental_view`, `render_technical_view`, `NEUTRAL_FUNDAMENTAL_VIEW`,
  and `NEUTRAL_TECHNICAL_VIEW`).
- **`make adk-web` & post-revision gate**: `agents/adk_app/agent.py::build_adk_root_agent`
  serves `trade_analyst_supervisor` directly with lazy embedding initialization
  and zero `LlmAgent` slots, while bounded revisions (`MAX_CRITIC_REVISIONS = 1`)
  remain gated by `evaluate_deterministic_objections` and
  `evaluate_post_revision_policy`.
