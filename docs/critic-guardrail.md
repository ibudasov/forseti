# Critic guardrail

The Critic is the last agentic step. It may downgrade confidence, downgrade the
final decision, or request one bounded rewrite of the memo, but it may never
invent risk numbers or upgrade the deterministic baseline.

## Composition order

The agentic pipeline applies guardrails in a fixed sequence, each one working
from the decision the previous stage produced:

`deterministic -> fundamental -> technical -> synthesizer -> critic`

- The deterministic checklist score and decision are the starting baseline.
- When both Fundamental and Technical specialists are enabled, their context
  building and LLM assessments run concurrently (`specialist_fan_out`), but
  policy folding always executes sequentially (`specialist_policy_fold`:
  `Rules -> Fundamental -> Technical`) so effects, decisions, and
  `context_hash` values are deterministic regardless of completion order.
- The fundamental policy (`app/services/fundamental_policy.py`) is strictly
  downgrade-only (see [ADR 008](adr/008-agent-authority.md)).
- The technical policy (`app/services/technical_policy.py`) is strictly
  downgrade-only: its proposed adjustments are always `<= 0`, and its
  counterfactual decision can never rank above whatever decision the
  fundamental stage left behind, even in `enforced` mode. When it does
  downgrade a trade, it clears the trade-only fields the same way the
  analyzer does for non-trade decisions and recomputes confidence with the
  analyzer's formula, taking `min(current, recomputed)` — it never recomputes
  risk.
- If completed Fundamental and Technical views conflict (`polarity_conflict`,
  `signal_conflict`, or high-materiality `technical_risk_flag`), a bounded
  `CrossDomainTension` resolution performs at most one point-in-time-safe
  (`published_at <= snapshot_at`) `pgvector` evidence lookup deduplicated
  against `FundamentalAnalysisRequest.evidence_chunks` and passes the tension
  and supplemental chunks into `DecisionSynthesisRequest` and `CritiqueRequest`.
- The Critic runs last on the unified ADK blackboard (`BlackboardCriticAgent`),
  executing at most one Critic LLM call per run in `shadow`/`enforced` modes and
  zero LLM calls / zero tokens when `CRITIC_MODE=off` (enforced by
  `check_critic_step_zero_redundant_tokens` in `app/trust/invariants.py`).

## What the Critic checks

The deterministic layer in `app/services/critic_rules.py` emits eight objection
families before the model verdict is considered:

| Rule | Trigger | Category | Default effect |
| --- | --- | --- | --- |
| `risk_number_mismatch` | Draft money field differs from the deterministic baseline | `risk_number_mismatch` | Restore baseline decision and confidence |
| `decision_upgrade` | Draft outranks the deterministic baseline | `internal_inconsistency` | Restore baseline decision and confidence |
| `stale_or_incomplete_data` | Hard-blocker warning such as `stale_price_data` | `stale_or_incomplete_data` | Cap at `watchlist` |
| `analyst_contradiction` | Fundamental analyst is negative on a trade, or analysts point in opposite directions | `analyst_contradiction` | Cap at `watchlist` and apply the contradiction penalty |
| `analyst_signal_conflict` | One completed analyst view (fundamental or technical) signals `strong_positive`/`positive` and another signals `strong_negative` on a `trade` draft | `analyst_contradiction` | Confidence penalty only (medium severity) |
| `technical_risk_flag_on_trade` | The technical view has a high-materiality `risk_flags` finding and the draft is `trade` | `analyst_contradiction` | Confidence penalty only (medium severity) |
| `missing_trade_field` | Trade draft has a missing risk field | `internal_inconsistency` | Force `no_trade` |
| `unsupported_claim` | Medium/high material finding has no metric or chunk citation | `unsupported_claim` | Confidence penalty only |

`analyst_signal_conflict` and `technical_risk_flag_on_trade` are both
medium-severity, downgrade-only rules: they add to the generic confidence
penalty (see "Precedence" below) but never cap the decision by themselves.
Note that `analyst_signal_conflict` can co-fire with the pre-existing
`analyst_contradiction` rule above whenever the same pair of views also
qualifies as "opposite polarity" — this is expected, not a bug.

## How the technical view reaches the Critic

Since TA-5, `CritiqueRequest.analyst_views` is built from
`app/services/critique_context.py::build_analyst_views(fundamental=...,
technical=...)`. Both the fundamental and technical findings are normalised
into one shared `AnalystFinding` shape (`app/schemas/critique.py`), tagged with
`source_agent` (`"fundamental_analyst"` or `"technical_analyst"`) and `origin`
(`"finding"`, `"contradiction"`, or `"risk_flag"`). The technical view merges
`findings + contradictions + risk_flags`; technical findings never have
`chunk_ids` (only `metric_ids`). `CritiqueRequest.schema_version` was bumped
from `"1.0"` to `"1.1"` for this change — `CritiqueResponse.schema_version`
is unaffected and stays `"1.0"`.

When `TECHNICAL_AGENT_MODE` is `off`, `technical` is `None` and the technical
view is the absent placeholder (`status="absent"`), exactly as before. See
[`docs/technical-analyst.md`](technical-analyst.md) for how the typed view
also reaches the Decision Synthesizer and the ADK trace.


## Precedence

`app/services/critic_policy.py` applies deterministic actions in a fixed order.
The first matching action wins:

| Priority | Condition | Action |
| --- | --- | --- |
| 1 | `risk_number_mismatch` | Restore deterministic baseline |
| 2 | `decision_upgrade` | Restore deterministic baseline |
| 3 | `missing_trade_field` | Force `no_trade` |
| 4 | `stale_or_incomplete_data` | Cap at `watchlist` |
| 5 | `analyst_contradiction` | Cap at `watchlist` + contradiction penalty |
| 6 | Accepted model verdict when mode is not `off` | Apply downgrade-only reject/revise logic |

Medium-severity objections add `0.05` confidence penalty each, clamped by the
request's `max_confidence_penalty`. The model can propose an additional penalty,
but it can never set a target confidence.

## Authority limits

- downgrade-only: `trade -> watchlist -> no_trade`
- deterministic rules fail closed and outrank the model
- the model fails open: invalid/failed critique output records
  `assessment_invalid` and preserves the deterministic answer
- money fields (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`,
  `position_size_eur`) are never rewritten by the Critic
- at most one bounded revision is allowed (`MAX_CRITIC_REVISIONS = 1`)

## Modes

| Mode | Workflow behavior |
| --- | --- |
| `off` | The workflow skips the Critic entirely and returns the current response unchanged. |
| `shadow` | The workflow runs the Critic, persists `critic_effect`, and records the trace step, but does not mutate the API response. |
| `enforced` | The workflow runs the Critic and applies allowed downgrades or one bounded revision. |

The application default remains `CRITIC_MODE=off`.

## Revision loop bound

A `revise` verdict sets `revisions_requested=1` and routes structured objection
references (`revision_objection_ids` and optional `revision_targets`) together
with the merged `critic_objections` to the Decision Synthesizer. The workflow
can call the Decision Synthesizer at most one extra time
(`MAX_CRITIC_REVISIONS = 1`), never more.

Every revised memo is re-verified through the zero-token deterministic gate
(`evaluate_deterministic_objections` + `evaluate_post_revision_policy`) before
finalizing — without making a second Critic LLM call. If the revised draft
introduces a risk-number mismatch, decision upgrade, or memo-claim mismatch,
the deterministic gate rejects or downgrades it fail-closed and preserves
deterministic `RISK_FIELDS`. If the rewrite itself fails, the run keeps the
first draft and adds the warning `critic_revision_failed`.

## Reason codes

The persisted `critic_effect.reason_codes` field may contain these policy codes:

- `guardrail_rejected: risk_number_mismatch`
- `guardrail_rejected: decision_upgrade_attempt`
- `guardrail_rejected: memo_claim_mismatch`
- `guardrail_forced_no_trade`
- `guardrail_capped_watchlist`
- `guardrail_analyst_contradiction`
- `guardrail_confidence_penalty`
- `assessment_invalid`
- `critic_requested_revision`
- `critic_reject_forced_no_trade`
- `critic_reject_applied`
- `critic_reject_invalid_proposed_decision`

Validation failures from the model layer are preserved alongside those codes,
for example `provider_error:timeout`, `unknown_chunk_citation`, or
`unknown_metric_citation`.

## Warning strings

The workflow warning string that matters operationally for Critic revisions is:

- `critic_revision_failed` — the bounded rewrite could not be parsed, failed
  validation, or was rejected by the deterministic post-revision gate

Guardrail rejections (`guardrail_rejected: risk_number_mismatch`,
`guardrail_rejected: decision_upgrade_attempt`,
`guardrail_rejected: memo_claim_mismatch`) are persisted in
`critic_effect.reason_codes` (listed above), while `DecisionSynthesizer`
failures fall back deterministically with `synthesis_fallback` on the
`decision_synthesizer` trace step rather than emitting a legacy
`guardrail_rejected` workflow warning.

## Reading `critic_effect`

`critic_effect` is persisted on the run and exposed by the API. It records the
mode, acceptance status, objection counts, deterministic/model objection IDs,
baseline decision, final decision, confidence penalty, revision counts, and
version stamp. For the trace-step summary fields and SQL examples, see
[`docs/agent-trace.md`](agent-trace.md).
