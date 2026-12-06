# Observability

## Signals

- **Cloud Logging** stores structured application logs. Locally, logs remain
  plain text; set `LOG_FORMAT=json` to use the cloud payload format.
- **Cloud Trace** receives request, analysis, ADK agent/model, SQLAlchemy, and
  outbound `requests` spans when `OTEL_TRACES_EXPORTER=gcp`. Tracing setup is a
  no-op when no exporter is selected.
- **Cloud Monitoring** contains the `Forseti` dashboard, log-based analysis
  metrics, and alert policies. The dashboard covers Cloud Run, Cloud SQL, job
  executions, decisions, cost, latency, confidence, agent degradation, and
  downgrades.

Prompt, response, and tool content capture is disabled in the cloud runtime
through ADK's `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` and
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT` settings.

## From an alert to an AgentRun

1. Open the alert in **Monitoring → Alerting** and follow its linked metric or
   log filter. Search Cloud Logging for the matching `run_id` and ticker.
2. Open the log entry's trace link in **Trace Explorer**. The API request span
   contains `forseti.run_id`, `ticker`, `forseti.pipeline`, agent modes, final
   decision, degraded-state attributes, and — when propagated by a caller such
   as `forseti-conversational-agent` — `forseti.session_id`,
   `forseti.caller_channel`, and `forseti.actor_ref`. The `forseti.analysis`
   child span groups the workflow's agent, model, SQL, and outbound HTTP spans.
3. Use the `run_id` to inspect `GET /runs/{run_id}` or query
   `agent_runs` and `agent_run_steps`. The response includes the OpenTelemetry
   `trace_id`, `session_id`, `caller_channel`, and `actor_ref` (`trace_id` is
   distinct from `run_id` and links the persisted record to Cloud Trace). Older
   runs can have null values for these correlation fields.

### Caller correlation headers (privacy-preserving)

- `X-Forseti-Session-Id` → `forseti.session_id` span attribute, `session_id` log field, and `agent_runs.session_id`.
- `X-Forseti-Caller-Channel` → `forseti.caller_channel` span attribute, `caller_channel` log field, and `agent_runs.caller_channel` (validated lowercase ASCII slug, e.g., `adk_agent_engine` when `GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY=true` or explicit `FORSETI_CALLER_CHANNEL`).
- `X-Forseti-Actor-Ref` → `forseti.actor_ref` span attribute, `actor_ref` log field, and `agent_runs.actor_ref`. `conversational_agent/headers.py` (`derive_opaque_actor_ref`) hashes raw user identifiers into an opaque `actor_<24-hex>` token (SHA-256 prefix) and rejects secret/JWT-like inputs; server-side `SessionContextMiddleware` rejects `@`, whitespace, control characters, JWTs, and token/secret patterns so raw emails and credentials never enter spans, logs, or `agent_runs`.

The `analysis_completed` structured event is emitted once per completed run.
Its `cost_usd`, cost status, and `pricing_version` come from the trace cost
estimate persisted on the same `agent_runs` row; observability does not price
usage a second time. Agent degradation and downgrade details are included in
that event, with separate per-agent events for the corresponding log-based
metrics.

The `gcp6.email-channel` scorecard check lists notification channels with
`gcloud beta monitoring channels list --project <project> --format=json` and
requires the enabled `Forseti owner email` channel. The check never includes
the configured email address in its result. `gcp6.recent-traces` checks the
latest five `analysis_completed` logs from the last seven days: it is pending
when there are no completions, fails if any sampled completion lacks a Cloud
Trace identifier, and passes when all sampled completions have one. This keeps
an idle owner-only `/analyze` endpoint from producing a trace-coverage failure.

## Metrics and alerts

Log-based metric names use the `forseti/` prefix. `analysis_count` has decision,
pipeline, and cost-status labels; latency, cost, and confidence are
distributions. Degradation metrics label agent and reason, while downgrade
metrics label the agent. `daily_refresh_status` is defined for the refresh workflow added by GCP-5 and
distinguishes success from failure.

Gemini Enterprise and Discovery Engine observability adds:

- `forseti/gemini_enterprise_error_count` (`DELTA` / `INT64`): counts
  `protoPayload.serviceName="discoveryengine.googleapis.com" AND severity>=ERROR`
  from private Cloud Audit Logs (`infra/terraform/bootstrap/audit.tf`).
- `forseti/gemini_enterprise_session_count` (`DELTA` / `INT64`, label
  `caller_channel`): counts `analysis_completed` structured events with a
  non-empty `jsonPayload.caller_channel`.
- `Forseti Gemini Enterprise logged an error`: alert policy firing on
  `logging.googleapis.com/user/forseti/gemini_enterprise_error_count`
  (`resource.type="audited_resource"`, threshold `> 0`) to the owner email
  notification channel.
- Dashboard widgets in `infra/terraform/dashboards/forseti.json`: `Gemini Enterprise sessions by channel` and `Gemini Enterprise errors`.

See [`gemini-enterprise.md`](gemini-enterprise.md) for the end-to-end audit
walkthrough and the six `gemini-enterprise.*` Cloud Scorecard checks.

The email alert channel notifies the configured owner for refresh failures or
missing refreshes, API 5xx responses, Cloud SQL disk/connections thresholds,
daily LLM cost over the configured USD threshold, and runs without priced
model usage. The missing-refresh alert is a threshold condition over a 25h
window (the maximum for log-based metrics; `condition_absent` stops at 23h30m,
shorter than the 24h job cadence, and fired before every run). It counts
`success` and `market_closed` `daily_refresh_status` events and opens when none
arrive, treating missing data as a breach. Cloud Scheduler therefore runs the
job **every day** at 18:30 New York time; weekends and holidays emit a cheap
`market_closed` heartbeat. Known limitation: on the November daylight-saving
fall-back Sunday, consecutive 18:30 ET runs are 25h apart in UTC, so one
false alert per year is possible; it clears at the next run.

The daily LLM cost alert keeps the `analysis_cost_usd` distribution metric and
uses MQL's `sum_from()` to extract each distribution's total cost. It sums those
costs across all Cloud Run revisions over a rolling 24-hour window, evaluated
every minute, and triggers when the total exceeds the configured USD threshold.
The window does not reset at UTC midnight. The metric unit is the UCUM annotation
`{USD}`; a bare `USD` is rejected by Monitoring's MQL alert validation.

For detailed persisted step semantics and SQL checks, see
[`agent-trace.md`](agent-trace.md).
