# ADR 008 — Deterministic rules set the ceiling for every agent

## Status

Accepted. The owner selected **Option A: Fundamental is downgrade-only** in
[LE-2 (#112)](https://github.com/ibudasov/forseti/issues/112).
This resolves the Fundamental promotion question recorded in
[ADR 007](007-technical-analyst-authority-is-downgrade-only.md) and extends the
bounded authority in [ADR 006](006-critic-authority-is-downgrade-only.md)
consistently to every agent.

## Context

The README and trust invariants promised downgrade-only agent decisions, but
the Fundamental Analyst could propose positive score adjustments. In enforced
mode those adjustments could promote a decision, including creating a trade
and recomputing risk numbers. A risk gate on that path did not make the
authority model consistent.

## Decision

Deterministic rules and the risk engine own the baseline. Every agent may
preserve or lower that ceiling, never raise it.

| Stage | Can downgrade | Can promote | Can change risk numbers |
| --- | --- | --- | --- |
| Rules / risk engine | Yes | Yes (deterministic recomputation only) | Yes |
| Fundamental Analyst | Yes (score adjustment `[-2, 0]`) | No | No |
| Technical Analyst | Yes (score adjustment `[-2, 0]`) | No | No |
| Critic / Guardrail | Yes (decision and bounded confidence penalty) | No | No |
| Decision Synthesizer | Revision only (with cited `key_risks` on Critic-routed revision); initial synthesis is explanation-only (`allowed_decisions = [baseline_decision]`) | No | No |

Clearing trade fields when a deterministic policy downgrades to a non-trade
is permitted; inventing, changing, or recomputing numeric risk values or time
stops is not. Technical policy already clears these fields on downgrade.
The Fundamental Analyst does not directly set confidence or decision labels:
its deterministic policy maps the bounded score adjustment to a decision
capped at the incoming baseline.

The finalizer order remains Rules -> Fundamental -> Technical ->
Synthesizer -> Critic. Each transition is bounded by its incoming decision,
not merely by the original rules decision, so a downstream stage cannot undo
an earlier downgrade.

### Fundamental enforcement

- `FundamentalAnalysisRequest.allowed_adjustment_max` is fixed at `0`.
- The analyst may describe positive evidence and return a positive signal,
  but must propose adjustment `0` for it.
- The analyst validator rejects out-of-range outputs. Independently, the
  policy rejects positive adjustments with `promotion_not_allowed`, records
  the raw proposal, and applies adjustment `0`.
- Counterfactual and enforced decisions never outrank their baseline, even
  if checklist scores would otherwise imply a higher decision.
- The workflow applies only downgrade-only transitions. The promotion,
  risk-recompute, and `risk_gate_rejected_promotion` paths are removed.
- Prompt version `fundamental-analyst.v2` and policy version `2.0` distinguish
  this authority model from historical runs. Offline fixtures carry the new
  prompt version, bounds, and recomputed context hashes.

`off` skips the specialist; `shadow` records a bounded counterfactual without
changing the response; `enforced` applies only bounded downgrades. Failures
and rejected model outputs preserve the incoming baseline.

### Typed Fundamental view addendum

> **Superseded in `#243` (off-mode sentence below):** `FUNDAMENTAL_AGENT_MODE=off`
> no longer retains a legacy narrative specialist; see the `#243` addendum below.

In `shadow` and `enforced` modes, the validated assessment already produced
for policy is the single Fundamental interpretation for the run. The ADK
`fundamental_analyst` slot serializes that assessment, including its citations,
to `fundamental_view` without making another model call. `off` ~~retains the
legacy narrative specialist~~ _(superseded in `#243`: `BlackboardFundamentalAgent`
emits `NEUTRAL_FUNDAMENTAL_VIEW` with `0` LLM calls and `0` tokens)_. The
typed-view trace event must report zero tokens; the upstream assessment trace
retains usage for the single model call.

### Unified Blackboard, Parallel Fan-Out & Cross-Domain Tension addendum (#217)

- **Parallel specialist fan-out (#214)**: Fundamental and Technical context
  building and LLM assessments execute concurrently when both are enabled,
  within bounded DB pool limits, while policy folding remains strictly
  sequential (`Rules -> Fundamental -> Technical -> Synthesizer -> Critic`),
  preserving identical downgrade-only ceilings and `context_hash` values.
- **Cross-domain tension lookup (#215)**: When completed Fundamental and
  Technical views conflict, at most one point-in-time-safe `pgvector` lookup
  supplies deduplicated supplemental evidence chunks to synthesis and critique.
  Supplemental evidence never relaxes downgrade-only ceilings or alters ADR 002
  risk math.
- **Single-call Critic & post-revision gate (#213, #216)**: `critic_guardrail`
  executes at most one Critic LLM call (zero when `off`) and every bounded
  revision (`MAX_CRITIC_REVISIONS = 1`) passes through zero-token
  `evaluate_deterministic_objections` before finalizing.

### Legacy narrative & synthesizer fallback retirement (#243)

- **Zero-LLM `*_MODE=off` execution & wrapper deletion**:
  `FUNDAMENTAL_AGENT_MODE=off`, `TECHNICAL_AGENT_MODE=off`, and `CRITIC_MODE=off`
  all execute `Blackboard*Agent` nodes with `0` LLM calls and `0` tokens
  (`NEUTRAL_FUNDAMENTAL_VIEW`, `NEUTRAL_TECHNICAL_VIEW`, or
  `{"status": "skipped", "reason": "critic_mode_off"}`). `TypedAnalystViewAgent`,
  `TypedTechnicalViewAgent`, `TypedDecisionMemoAgent`, `TypedCriticViewAgent`,
  and legacy `LlmAgent` builders are deleted.
- **Sole synthesizer contract & retired legacy fallbacks**: Legacy narrative
  specialist and plain-text synthesizer fallback paths
  (`parse_legacy_synthesis`, `unparsable_synthesis`,
  `_build_legacy_revision_prompt`, `_call_gemini_legacy_revision`) are retired;
  `DecisionSynthesizer` is the sole synthesizer contract.
- **Verified downgrade-only transition & policy chain**: Across `Rules ->
  Fundamental -> Technical -> Synthesizer -> Critic`, authority remains strictly
  downgrade-only via:
  - `app/services/fundamental_policy.py::apply_fundamental_policy` +
    `agents/orchestration/blackboard.py::apply_downgrade_only_transition`;
  - `app/services/technical_policy.py::apply_technical_policy` +
    `agents/orchestration/blackboard.py::apply_technical_effect_to_response`;
  - `BlackboardSynthesizerAgent` (`DecisionSynthesizer.synthesize` +
    `apply_downgrade_only_transition`);
  - `app/services/critic_policy.py::apply_critic_policy` +
    `apply_downgrade_only_transition`, with bounded revisions
    (`MAX_CRITIC_REVISIONS = 1`) verified through
    `app/services/critic_rules.py::evaluate_deterministic_objections` and
    `app/services/critic_policy.py::evaluate_post_revision_policy`.

### Explanation-Only Initial Synthesis & Effect Attribution addendum (#328)

- **Explanation-only initial synthesis**: `build_synthesis_request` locks
  `allowed_decisions = [response.decision]` during initial synthesis so the
  Decision Synthesizer explains the deterministic/specialist policy outcome
  without unilaterally downgrading `trade -> watchlist/no_trade`. Decision
  downgrades during synthesis are permitted only on Critic-routed revisions
  (`allowed_decisions = _decisions_up_to(response.decision)` unless bounded at
  Critic's `proposed_decision`) and must cite at least one valid risk item in
  `key_risks`.
- **Accurate layer attribution (`critic_effect` vs `synthesizer_effect`)**:
  `BlackboardCriticAgent` measures `critic_effect.baseline_decision`,
  `baseline_confidence`, and `decision_changed` against the incoming
  post-synthesizer draft (`pre_critic_baseline`), while keeping
  `BASELINE_DRAFT_KEY` (`policy_baseline`) for deterministic risk-equality and
  upgrade guardrails. `SynthesizerEffect` records `baseline_decision`,
  `decision_changed`, and `downgrade_reason_codes`, and `AGENT_MODEL_TEMPERATURE`
  defaults to `0.0` for run-to-run consistency.

## Validation

The trust invariant remains `rank(agentic) <= rank(linear)`, with
`no_trade < watchlist < trade`, and confidence never increases. Fundamental
effect checks also reject positive applied adjustments and promotions in
shadow counterfactuals, even if a later agent masks them with a downgrade.

Offline regression tests replay every golden case across all 27 combinations
of Fundamental, Technical, and Critic modes. They exercise negative, neutral,
and attempted-positive Fundamental adjustments and verify decision ceilings,
confidence limits, risk ownership, and trace effects.

## Rejected alternative

Bounded promotion (Option B) would require a documented exception to the trust
invariant, a separate lift allowance, promotion tracing, and risk recalculation.
It is rejected in favor of one auditable authority rule for all agents.
