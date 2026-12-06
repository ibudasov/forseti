# Agent trace semantics

`POST /analyze?include_trace=true` and `GET /runs/{run_id}` return an `AnalysisTrace` that records what actually happened during the run.
When Cloud Trace export is enabled, `AnalysisTrace.trace_id` is the OpenTelemetry
trace identifier that links the persisted run to its request span. It is nullable
for runs created without an active tracing provider.

`AnalysisTrace` and the `agent_runs` table also persist three optional,
nullable, indexed correlation fields added by expand-only migration
`0016_agent_run_session`:

- `session_id` (`VARCHAR(128)`, `ix_agent_runs_session_id`) — sanitized opaque session identifier from `X-Forseti-Session-Id`
- `caller_channel` (`VARCHAR(64)`, `ix_agent_runs_caller_channel`) — validated lowercase ASCII channel slug from `X-Forseti-Caller-Channel` (e.g., `adk_agent_engine`)
- `actor_ref` (`VARCHAR(128)`, `ix_agent_runs_actor_ref`) — pseudonymous actor identifier from `X-Forseti-Actor-Ref` (`actor_<24-hex>`, never raw emails or tokens)

Legacy `agent_runs` rows created prior to `0016_agent_run_session` (or direct API
calls without correlation headers) keep `NULL` in these columns and deserialize
to `None` cleanly on `GET /runs/{run_id}`. See [`observability.md`](observability.md)
and [`gemini-enterprise.md`](gemini-enterprise.md) for header validation and
Cloud Trace / Cloud Audit Log correlation.

## Step statuses

`TraceStep.status` is one of:

- `completed` — step/event was observed and succeeded
- `degraded` — step/event was observed but produced a degraded result
- `failed` — step failed and run crashed or could not continue
- `skipped` — step did not happen

For `degraded`, `failed`, and `skipped`, `TraceStep.output.reason` is always present.

## Reason codes

Live post-`#243` runs emit:

- `retriever_tool_unavailable`
- `agent_narration_degraded`
- `assessment_invalid`
- `synthesis_fallback`
- `missing_typed_synthesis`
- `critic_revision_failed`
- `adk_runner_exception`
- `fundamental_analyst_never_reached`
- `technical_analyst_never_reached`
- `decision_synthesizer_never_reached`
- `critic_never_reached`
- `critic_mode_off`

Historical `agent_runs` / `agent_run_steps` rows read via `GET /runs/{run_id}`
(`load_trace`) may also contain retired legacy reason codes such as
`unparsable_synthesis` or `guardrail_rejected`, which are no longer emitted by
live runs.

## Trace-level observability fields

- `entered_agent_layer` — `true` only when at least one ADK event was observed
- `adk_event_count` — number of observed ADK events
- `observed_agents` — ADK event authors in first-seen order
- `fundamental_agent_effect` — persisted summary of the fundamental analyst guardrail outcome
- `technical_agent_effect` — persisted summary of the technical analyst guardrail outcome; always
  downgrade-only relative to the post-fundamental decision it was computed against (see
  [`docs/critic-guardrail.md`](critic-guardrail.md) for the full composition order)
- `critic_effect` — persisted summary of the critic guardrail outcome, including objections, decisions, and revisions
- `synthesizer_effect` — persisted summary of the typed Decision Synthesizer outcome (`contract="typed"`,
  `prompt_version`, `fallback_used`, `proposed_decision`, `final_decision`,
  `validation_failures`, `memo_hash`); always emitted on live agentic runs that
  reach synthesis, and nullable/omitted only for linear runs, pre-synthesis
  failures, or historical legacy rows deserialized via `GET /runs/{run_id}`
  (`app/schemas/memo.py` keeps `SYNTHESIZER_CONTRACT = Literal["legacy", "typed"]`).
  The `decision_synthesizer` step always records `output.source = "typed_synthesis"`
  and `token_usage = {}`, while `DecisionSynthesizer` token usage is merged into
  `AnalysisTrace.token_usage`

## Output truncation

Any string nested in `TraceStep.output` is truncated to 20,000 chars and suffixed with `…[truncated]`.

## `fundamental_analyst` step

When `FUNDAMENTAL_AGENT_MODE` is `off`, `BlackboardFundamentalAgent` executes
with `0` LLM calls and `0` tokens, writes `NEUTRAL_FUNDAMENTAL_VIEW`
(`status = "absent"`) to `session.state["fundamental_view"]`, and records one
`TraceStep` (`agent_name = "fundamental_analyst"`, `status = "completed"`,
`output = {"text": "<json of NEUTRAL_FUNDAMENTAL_VIEW>"}`, `token_usage = {}`)
with no `fundamental_context_builder` step.

When the mode is `shadow` or `enforced`, the Fundamental Analyst executes as a
typed ADK `BaseAgent` blackboard node (`BlackboardFundamentalAgent`) that runs
one validated `FundamentalAnalyst().assess(...)` call and writes typed
artifacts (`fundamental_request`, `fundamental_assessment`, `fundamental_view`)
to `session.state`:

- When both `FUNDAMENTAL_AGENT_MODE` and `TECHNICAL_AGENT_MODE` are non-`off`,
  the ADK spine fans out `fundamental_analyst` and `technical_analyst`
  concurrently inside `specialist_fan_out` (`ParallelAgent`), then folds
  policies sequentially in `specialist_policy_fold`
  (`Rules -> Fundamental -> Technical`) so `fundamental_agent_effect`,
  `technical_agent_effect`, `context_hash`, and `SPECIALIST_ORDER` trace steps
  remain deterministic regardless of completion order.
- The workflow records `fundamental_context_builder` (`completed`), the typed
  assessment step (`fundamental_analyst`, `completed` or `degraded` with
  `reason = "assessment_invalid"`, carrying `fund_res.token_usage`), and the
  ADK blackboard view step (`fundamental_analyst`,
  `output.source == "typed_assessment"`, `token_usage == {}`).
- The view step fields mirror `render_fundamental_view` (`status`,
  `overall_signal`, `proposed_score_adjustment`, `evidence_coverage`,
  `findings` with `metric_ids` and `chunk_ids`, `missing_information`, `summary`).
- Downstream nodes (`cross_domain_tension`, `decision_synthesizer`, and
  `critic_guardrail`) read this validated view from `session.state`.

## `technical_analyst` step

When `TECHNICAL_AGENT_MODE` is `off`, `BlackboardTechnicalAgent` executes with
`0` LLM calls and `0` tokens, writes `NEUTRAL_TECHNICAL_VIEW`
(`status = "absent"`) to `session.state["technical_view"]`, and records one
`TraceStep` (`agent_name = "technical_analyst"`, `status = "completed"`,
`output = {"text": "<json of NEUTRAL_TECHNICAL_VIEW>"}`, `token_usage = {}`)
with no `technical_context_builder` step.

When `TECHNICAL_AGENT_MODE` is `shadow` or `enforced`, the step is produced by
the typed ADK `BaseAgent` node (`BlackboardTechnicalAgent`), which runs one
validated `TechnicalAnalyst().assess(...)` call and writes `technical_request`,
`technical_assessment`, and `technical_view` to `session.state`:

- When both specialists are non-`off`, `technical_analyst` builds its context and
  runs its assessment concurrently with `fundamental_analyst` under
  `specialist_fan_out`, while policy folding remains strictly sequential after
  the join.
- The workflow records `technical_context_builder` (`completed`), the typed
  assessment step (`technical_analyst`, `completed` or `degraded` with
  `reason = "assessment_invalid"`, carrying `tech_res.token_usage`), and the
  ADK blackboard view step (`technical_analyst`,
  `output.source == "typed_assessment"`, `token_usage == {}`).
- The view step fields (`status`, `overall_signal`, `trend_state`,
  `momentum_state`, `proposed_score_adjustment`, `findings`, `summary`) mirror
  the rendered `TechnicalAssessmentResult`.
- `SPECIALIST_ORDER` and `observed_agents` remain deterministic; the agent
  emits its structured view to `technical_view` on `session.state`.

See [`docs/technical-analyst.md`](technical-analyst.md) for how this typed
view also reaches `cross_domain_tension`, the Decision Synthesizer, and the
Critic.

## `cross_domain_tension` step

When both Fundamental and Technical assessments complete and conflict (opposite
polarity, `signal_conflict`, or a high-materiality technical `risk_flag`
against a positive fundamental view), the `cross_domain_tension` blackboard
node emits a typed `CrossDomainTension` artifact on `session.state` and runs at
most one point-in-time-safe (`published_at <= snapshot_at`) `pgvector` evidence
lookup, deduplicated against `FundamentalAnalysisRequest.evidence_chunks`. Both
the tension object and supplemental chunks flow into `decision_synthesizer` and
`critic_guardrail` without altering ADR 002 risk math or ADR 008 ceilings.
When no tension is detected (`tension is None`), no `cross_domain_tension`
`TraceStep` is recorded; `CrossDomainTensionAgent` also skips resolving an
embedding client unless both specialists produced assessments.

## `critic_guardrail` step

Agentic runs always include a `critic_guardrail` step after `decision_synthesizer`.
The ADK slot is backed by the typed `BaseAgent` node (`BlackboardCriticAgent`):

- `status=completed` — critique ran and passed validation
- `status=degraded` — critique ran but the validation or revision path degraded
- `status=skipped` — critique was intentionally bypassed (`CRITIC_MODE=off`
  sets `session.state["critique"] = {"status": "skipped", "reason": "critic_mode_off"}`
  and `critic_revision_count = 0`, recording
  `TraceStep(status="skipped", output={"reason": "critic_mode_off"}, token_usage={})`
  with zero LLM calls)

In `shadow` or `enforced` mode, at most one `Critic().review()` LLM call
executes per run, and the ADK view step carries zero redundant ADK tokens
(`adk_token_usage == {}`), enforced by `check_critic_step_zero_redundant_tokens`
in `app/trust/invariants.py`.

For schema validation failures, the trace `detail` includes sanitized field paths
and validation error types (for example, `verdict:literal_error`). It does not
include the model's raw response.

Known skip reasons:

- `critic_mode_off`
- `critic_never_reached`

The step `output` is a compact summary of the critic result:

- `source` (`"typed_critic_view"`)
- `adk_token_usage` (`{}`)
- `status`
- `verdict`
- `objection_counts_by_severity`
- `objections`
- `baseline_decision`
- `final_decision`
- `accepted`
- `reason_codes`
- `revision_objection_ids` and `revision_targets` (included when a bounded
  revision ran or was rejected)

When `status="skipped"` (`CRITIC_MODE=off`), `output` is `{"reason": "critic_mode_off"}`.

If the critic requests and receives one bounded revision (`MAX_CRITIC_REVISIONS = 1`),
structured `revision_objection_ids` / `revision_targets` are routed to the
Decision Synthesizer, the `decision_synthesizer` step keeps the original
sequence position and exposes `retries=1`, and the revised memo is re-verified
via zero-token `evaluate_deterministic_objections` before finalizing (no second
Critic LLM call).

## SQL quick check

```sql
SELECT sequence, agent_name, status, tool_calls, output->>'reason' AS reason
FROM agent_run_steps
WHERE run_id = '<run_id>'
ORDER BY sequence;

SELECT run_id, trace_id, session_id, caller_channel, actor_ref,
       entered_agent_layer, adk_event_count, observed_agents
FROM agent_runs
WHERE run_id = '<run_id>';

SELECT run_id, ticker, final_decision, trace_id, caller_channel, actor_ref, created_at
FROM agent_runs
WHERE session_id = '<session_id>'
ORDER BY created_at DESC;
```
