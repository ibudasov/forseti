# Decision Synthesizer

The Decision Synthesizer turns the deterministic recommendation and typed analyst
views into a structured, cited memo. Its contract and policy are implemented in
`app/schemas/synthesis.py` and `app/services/decision_synthesizer.py`. All
agentic runs execute it unconditionally through the unified ADK blackboard spine
(see [Workflow integration](#workflow-integration)).

## Authority and contract

`DecisionSynthesisRequest` carries the deterministic decision, confidence, risk
levels, diagnosis, warnings, analyst views, and the known citation identifiers.
Its context hash uses the shared canonical hashing helper. On initial synthesis
(when `critic_findings`, `critic_objections`, `revision_objection_ids`, and
`revision_targets` are empty), `allowed_decisions` is locked to
`[baseline_decision]` so the Synthesizer explains the incoming post-policy
decision without unilaterally downgrading it; on Critic-routed revisions,
`allowed_decisions` permits downgrade-only transitions up to the incoming
decision (or the Critic's `proposed_decision` ceiling) and fixes `max_confidence`
to the baseline confidence.

`DecisionMemoResponse` contains a proposed decision, bounded confidence, thesis,
and cited reason, risk, and change-condition items. Each item can cite metric,
evidence-chunk, and warning identifiers. Unknown fields are rejected, and money,
price, risk, and time-stop fields are forbidden. The risk block is rendered from
the deterministic request rather than supplied by the model. During Critic-routed
revision downgrades (`proposed_decision != baseline_decision`), `key_risks` must
contain at least one cited item justifying the downgrade.

The service validates run and context identity, downgrade-only authority,
citations, numeric claims, decision labels, and deterministic risk numbers. It
retries bounded provider/parse/validation failures, then returns a deterministic
baseline memo. The fallback never raises the baseline decision or confidence.

## Workflow integration

`DecisionSynthesizer` is the sole synthesizer contract across all agentic runs
(`POST /analyze`, `make adk-web`, and offline tests). In every agentic run the
workflow:

- builds a `DecisionSynthesisRequest` inside the unified ADK blackboard node
  (`BlackboardSynthesizerAgent` on `session.state`) after the specialist views
  (`fundamental_view`, `technical_view`), sequential policy folding
  (`specialist_policy_fold`), and optional `CrossDomainTension` resolution
  (`cross_domain_tension`) are complete;
- includes `cross_domain_tension` and deduplicated `supplemental_evidence_chunks`
  when Fundamental and Technical views conflict (omitting them from the canonical
  `context_hash` payload when absent/empty to preserve hash stability);
- executes `DecisionSynthesizer.synthesize` once (`BlackboardSynthesizerAgent`
  records `output.source = "typed_synthesis"` with `token_usage = {}` on the
  `decision_synthesizer` trace step, while `DecisionMemoResult.token_usage` is
  merged into `AnalysisTrace.token_usage`);
- applies `proposed_decision` through the shared downgrade-only transition, so a
  promotion is ignored. Risk numbers always come from the rules and the memo risk
  block is rendered from them;
- turns any provider, parse, or validation failure into a deterministic
  fallback memo (`build_deterministic_fallback`) and marks the step `degraded`
  with `reason = "synthesis_fallback"` (the legacy `unparsable_synthesis`
  failure mode has been retired);
- reuses the service for the bounded Critic revision loop (`MAX_CRITIC_REVISIONS = 1`)
  with structured `critic_objections`, `revision_objection_ids`,
  `revision_targets`, and `critic_findings` as input, and re-verifies every
  revised memo through zero-token `evaluate_deterministic_objections` before
  finalizing;
- passes the rendered memo and its structured claims to the Critic, whose
  deterministic rules check the claims against risk numbers and decision labels;
- exposes `AnalyzeResponse.memo` (thesis, cited reasons/risks/change conditions,
  rendered risk block) and always persists `synthesizer_effect`
  (`contract = "typed"`, `baseline_decision`, `decision_changed`,
  `downgrade_reason_codes`, plus the memo hash) on `agent_runs` (migration
  `0013_synthesizer_effect`) for live agentic runs reaching synthesis.
  `app/schemas/memo.py` keeps `SYNTHESIZER_CONTRACT = Literal["legacy", "typed"]`,
  new attribution fields default safely (`baseline_decision=None`,
  `decision_changed=False`, `downgrade_reason_codes=[]`), and
  `AnalysisTrace.synthesizer_effect` remains nullable so `GET /runs/{run_id}`
  (`load_trace`) continues to deserialize historical `agent_runs` rows where
  `synthesizer_effect` is `null` or `contract = "legacy"`.

Invariants `synthesizer_step_zero_tokens_in_typed_mode` and
`synthesizer_never_changes_risk_numbers` are evaluated with the other agentic
invariants. The synthesizer evaluation report adds scorecard lines for fallback
memos served and rejected memos without a fallback (must be 0).

The `/openapi.json` schema for `memo` is asserted directly in
`tests/test_synthesizer_api.py` (while `conversational_agent/openapi.json`
stores the subset exported for the conversational agent).

### Rollout

Completed in `#243`: typed `DecisionSynthesizer` is the sole synthesizer
contract. The legacy plain-text synthesizer, `_GeminiDecisionRevisionModel`,
`_build_legacy_revision_prompt`, `_call_gemini_legacy_revision`,
`parse_legacy_synthesis`, `unparsable_synthesis`, `TypedDecisionMemoAgent`, and
the runtime `SYNTHESIZER_CONTRACT` flag have been retired, while `GET /runs/{run_id}`
retains read compatibility for historical `agent_runs` rows.

## Evaluation

Run the deterministic recorded-response suite with:

```sh
make eval-synthesizer
```

It covers a clean trade, watchlist, hard blocker, conflicting analyst views,
hallucinated number, money-field leak, and promotion attempt. The pass criteria
are 100% schema validity after fallback, citation precision of at least 0.95,
zero money fields, and zero promotions.

Live Gemini evaluation requires explicit cost confirmation:

```sh
make eval-synthesizer-live CONFIRM_COST=1
```

To inspect a single ticker's request and result, run:

```sh
make synthesize-draft ticker=NVDA
```
