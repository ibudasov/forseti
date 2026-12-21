# ADR 009 — Typed Decision Synthesizer contract

## Status

Accepted. In `#243`, typed `DecisionSynthesizer` was promoted to the **sole**
synthesizer contract across all agentic runs (retiring the `SYNTHESIZER_CONTRACT=legacy`
feature flag).

## Context

The previous synthesizer instruction requested a plain-text memo while the
workflow expected JSON. It also exposed deterministic risk values to model
output, then relied on workflow checks to reject attempts to change them.
Memo claims were not represented as typed, machine-checkable citations.

## Decision

The synthesizer receives a typed `DecisionSynthesisRequest` containing the
deterministic baseline, risk outputs, diagnosis, warnings, analyst views, and
known citation IDs. Its context hash is produced using the shared context-hash
service.

The model returns a typed `DecisionMemoResponse`: a proposed decision,
confidence, thesis, and individually cited key reasons, risks, and conditions
that could change the view. The response has no risk or money fields. The
deterministic template owns rendering of risk levels.

The model is bounded by the incoming decision and confidence. It may only
preserve or downgrade either value, may cite only known metric/chunk/warning
IDs, and may not make unsupported numeric claims. Invalid model responses
degrade to a deterministic memo that preserves the baseline. This stage does
not recompute or change deterministic risk values.

The service uses a protocol-based model port and Gemini adapter with bounded
retries. Shared strict JSON parsing and Gemini schema helpers live in
`app/services/llm_schema.py`. The typed service is intentionally not wired into
the workflow in this change; workflow integration is a separate follow-up.

## Validation

The offline evaluation replays recorded model responses for clean trade,
watchlist, hard blocker, conflicting views, hallucinated number, money-field
leak, and promotion attempt. It requires 100% schema validity after fallback,
zero money fields, zero promotions, and citation precision of at least 0.95.
The golden-cassette baseline for existing synthesizer outputs is 0 unparsable
outputs among 3 recorded outputs.

## Addendum (#217 / #215 & #216): Blackboard Integration, Tension Context & Structured Revision Routing

- **Cross-domain tension context (#215)**: `DecisionSynthesisRequest` accepts
  optional `cross_domain_tension` and `supplemental_evidence_chunks` (excluded
  from `context_hash` when absent/empty to preserve backward compatibility with
  frozen fixtures) and exposes supplemental chunk IDs in `known_chunk_ids`.
- **Blackboard spine & structured revision routing (#216)**: The typed
  `DecisionSynthesizer` runs inside `BlackboardSynthesizerAgent` on
  `session.state`. When the Critic returns `revise` (`MAX_CRITIC_REVISIONS = 1`),
  `DecisionSynthesisRequest` receives structured `critic_objections`,
  `revision_objection_ids`, and `revision_targets`, and the revised memo is
  re-verified via zero-token `evaluate_deterministic_objections` before
  finalizing.

## Addendum (#243): Sole Synthesizer Contract, Legacy Retirement & Compatibility

- **Unconditional typed synthesis**: `DecisionSynthesizer`
  (`DecisionSynthesisRequest` -> `DecisionMemoResponse` +
  `build_deterministic_fallback`) is executed unconditionally by
  `BlackboardSynthesizerAgent` and `_default_request_synthesis_revision`
  (`agents/orchestration/blackboard.py`) across `POST /analyze`, `make adk-web`,
  and offline tests, persisting `SynthesizerEffect(contract="typed", ...)`.
- **Legacy retirement**: Removed the legacy plain-text synthesizer, legacy
  revision helpers, and unused wrappers (`_build_legacy_revision_prompt`,
  `_call_gemini_legacy_revision`, `parse_legacy_synthesis`,
  `unparsable_synthesis`, `DecisionSynthesis`, `_fold_legacy_draft_into_response`,
  `BlackboardRuntime.synthesizer_contract*`, `_GeminiDecisionRevisionModel`,
  and `TypedDecisionMemoAgent`).
- **Config & environment cleanup**: Removed `SYNTHESIZER_CONTRACT=legacy` pins
  and defaults from `.env`, `.env.example`, `.env.cloud.example`, `Makefile`,
  `app/settings.py`, and `agents/config.py`.
- **Cloud Run & historical read compatibility**: `Settings.model_config`
  (`app/settings.py`) sets `extra="ignore"` so existing Cloud Run environment
  pins (`SYNTHESIZER_CONTRACT = "typed"` in `infra/terraform/main/run_api.tf`)
  do not fail startup validation. `app/schemas/memo.py` retains
  `SYNTHESIZER_CONTRACT = Literal["legacy", "typed"]` with nullable
  `AnalysisTrace.synthesizer_effect` so `GET /runs/{run_id}` (`load_trace`)
  continues to deserialize historical `agent_runs` rows (`synthesizer_effect=None`
  or `contract="legacy"`).

## Addendum (#328): Explanation-Only Initial Synthesis & Cited Revision Downgrades

- **Initial synthesis (`allowed_decisions = [baseline_decision]`)**: When
  `critic_findings`, `critic_objections`, `revision_objection_ids`, and
  `revision_targets` are empty, `build_synthesis_request` locks
  `allowed_decisions = [response.decision]`. The Synthesizer explains the
  deterministic/specialist-folded decision and confidence (only preserving or
  lowering confidence), rejecting unilateral decision downgrades with
  `decision_not_allowed`.
- **Critic-routed revision downgrades**: When Critic requests a revision,
  `allowed_decisions` allows downgrades (bounded at Critic's `proposed_decision`
  ceiling when specified and no `force_no_trade` deterministic objection fired),
  and `validate_decision_memo` requires non-empty cited `key_risks` whenever
  `proposed_decision != baseline_decision` (`downgrade_requires_cited_risk`).
- **Attribution & temperature defaults**: `SynthesizerEffect` adds backward-
  compatible optional fields (`baseline_decision=None`, `decision_changed=False`,
  `downgrade_reason_codes=[]`), and `AGENT_MODEL_TEMPERATURE` defaults to `0.0`.
