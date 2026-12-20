# Runbook

All commands assume project `forseti-505116`, region `europe-west4`. Cloud
writes go through the pipeline unless a section says "owner".

## Bootstrap from zero (owner)

Follow [`docs/gcp-access.md`](gcp-access.md#owner-bootstrap-in-a-codespace):
`make gcloud-login`, `make gh-login`, copy the tfvars example, run
`make tf-bootstrap` twice (second run: no changes), `make cloud-logout`.
Merge to `main` and approve the `gcp-infra` apply, then let Deploy run.

## Deploy and roll back

Merging to `main` builds the image, runs housekeeping (migrations), then
deploys `forseti-api` with no traffic, smoke-tests it and shifts traffic. To
roll back by hand (owner):

```bash
gcloud run revisions list --service forseti-api --region europe-west4
gcloud run services update-traffic forseti-api --region europe-west4 --to-revisions=<rev>=100
```

## Kill switch

Agents are enforced from day one. Normal path: open a PR changing
`agent_modes` (`off`, `shadow` or `enforced` per agent) and approve the
`gcp-infra` apply.

Emergency path (owner credentials; creates a new revision within seconds):

```bash
gcloud run services update forseti-api --region europe-west4 --update-env-vars CRITIC_MODE=shadow
```

Use `FUNDAMENTAL_AGENT_MODE` or `TECHNICAL_AGENT_MODE` for the other agents.
`PIPELINE_MODE=linear` is the full fallback to deterministic-only. Afterwards
open a PR that makes `agent_modes` match, otherwise the drift check fails.

## Approving an infrastructure apply

In the plan comment or run summary check that: only expected resources change;
nothing is destroyed or replaced unexpectedly (Cloud SQL, secrets); no IAM or
identity change appears (those belong to bootstrap); the SHA is the PR head.
Approve the `gcp-infra` deployment immediately after merging a workload PR so
`main` does not advance while the run waits in the `terraform-main` concurrency
group. If a newer commit reaches `main` before an older `Infrastructure` run is
approved, cancel the older superseded run first so the latest run can proceed.

## Migration policy

Migrations are Alembic revisions applied by the `forseti-housekeeping` job
before each deployment, so a migration must be compatible with the previous
API revision (expand, then contract in a later release). See
[`docs/database.md`](database.md).

## Rotating secrets (owner)

- Database passwords: set a new password on the Cloud SQL user, add a new
  Secret Manager version for the matching secret, redeploy the API and jobs so
  they read `latest`, then disable the old secret version.
- Alpha Vantage key: add a new version of `forseti-alpha-vantage-api-key`,
  redeploy, disable the old version.

## Refresh missing alert

"Forseti daily refresh missing" means no `success` or `market_closed`
`daily_refresh_status` event in 25h. Triage (read-only):

```bash
gcloud run jobs executions list --job forseti-daily-refresh --region europe-west4 --limit 5
gcloud logging read 'resource.type="cloud_run_job" AND jsonPayload.event="daily_refresh_status"' --freshness=3d --limit 5 --format="table(timestamp,jsonPayload.status)"
```

If the scheduler did not trigger the job, check `forseti-daily-refresh` in Cloud
Scheduler is enabled. Otherwise comment `/rerun-refresh` on #121. The only
expected false positive is the November daylight-saving fall-back Sunday, when
18:30 ET runs are 25h apart in UTC; it clears at the next run.

## Re-running or backfilling the refresh

Routine reruns (respecting the `XNYS` trading calendar) are triggered by
commenting `/rerun-refresh` on tracking issue #121, which runs
`.github/workflows/ops.yml` (`rerun_refresh`) as `forseti-ops` (`GCP_OPS_SA`)
and executes `forseti-daily-refresh` without `--force`. For a forced
backfill on a non-trading day or local run against the Cloud SQL proxy, see
[`docs/data-refresh.md`](data-refresh.md):

```bash
gcloud run jobs execute forseti-daily-refresh --region europe-west4 --args="--force"
```

## Restoring a Cloud SQL backup (owner)

```bash
gcloud sql backups list --instance <instance>
gcloud sql instances create <temporary-instance> ...   # restore into a temporary instance first
gcloud sql backups restore <backup-id> --restore-instance <temporary-instance> --backup-instance <instance>
```

Verify the data, then delete the temporary instance. Restoring over the live
instance is a last resort.

## Scaling

The API runs 0–2 instances, 1 vCPU / 1 GiB, concurrency 4, with
`DB_POOL_SIZE=3` and `DB_MAX_OVERFLOW=2`. Change these in
`infra/terraform/main/run_api.tf` through a PR; keep
instances × (pool + overflow) below the Cloud SQL connection limit.

## Tear-down (owner)

Cloud SQL has deletion protection. To remove the Cloud Run service, jobs and
scheduler for the reproducibility drill, use owner credentials:
`terraform destroy -target=google_cloud_run_v2_service.api -target=google_cloud_run_v2_job.housekeeping -target=google_cloud_run_v2_job.trust_check -target=google_cloud_run_v2_job.daily_refresh -target=google_cloud_scheduler_job.daily_refresh`
in `infra/terraform/main`. The pipeline recreates them with an approved apply.
Destroying the database requires disabling deletion protection in a PR first.

## Revoking pipeline access and the emergency stop (owner)

Remove a grant in `identities.json` (PR, then `make tf-bootstrap`). To stop
every pipeline at once, disable the federation provider:

```bash
gcloud iam workload-identity-pools providers update-oidc github \
  --workload-identity-pool=github --location=global \
  --project=forseti-505116 --disabled
```

## Gemini Enterprise operations

Governance, identity boundaries, and scorecard checks are documented in
[`docs/gemini-enterprise.md`](gemini-enterprise.md).

### Disabling or unpublishing agent access

- **Declarative path (recommended):** Open a PR setting
  `gemini_enterprise_enabled = false` in `infra/terraform/main/` (and clear
  repository variable `GEMINI_ENTERPRISE_ENGINE_ID` so `.github/workflows/deploy.yml`
  skips `register-gemini-enterprise`), then approve the `gcp-infra` apply.
- **Immediate unpublish via Discovery Engine `v1alpha` REST API (owner):**
  Remove or unlink the assistant agent without destroying the Reasoning Engine:

```bash
# List registered agents on default_assistant (use eu- prefix for location=eu)
curl --silent --show-error --fail \
  -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  "https://eu-discoveryengine.googleapis.com/v1alpha/projects/forseti-505116/locations/eu/collections/default_collection/engines/<engine_id>/assistants/default_assistant/agents"

# Unpublish the registered agent immediately (DELETE)
curl --silent --show-error --fail -X DELETE \
  -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  "https://eu-discoveryengine.googleapis.com/v1alpha/projects/forseti-505116/locations/eu/collections/default_collection/engines/<engine_id>/assistants/default_assistant/agents/<agent_id>"
```

  To update metadata or re-point the Reasoning Engine cleanly from CI/local
  tooling instead of deleting, re-run `python -m scripts.register_gemini_enterprise`
  (which issues `PATCH ...?updateMask=displayName,description,adkAgentDefinition`).

### Revoking user or group IAM grants

- **Owner / authorized group access (`roles/discoveryengine.agentspaceUser`):**
  Remove or clear `gemini_enterprise_authorized_group` in Terraform `main/`
  (or set `gemini_enterprise_enabled = false` to remove both
  `google_discovery_engine_search_engine_iam_member.owner` and
  `google_discovery_engine_search_engine_iam_member.authorized_group`) and approve
  `gcp-infra`. Do **not** grant `allUsers`, `allAuthenticatedUsers`, or
  `domain:*`.
- **Emergency direct IAM removal (owner):**

```bash
curl --silent --show-error --fail -X POST \
  -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" \
  -d '{}' \
  "https://eu-discoveryengine.googleapis.com/v1alpha/projects/forseti-505116/locations/eu/collections/default_collection/engines/<engine_id>:getIamPolicy"
```

  Inspect the `bindings` and submit a reviewed Terraform PR (or owner
  `:setIamPolicy` during an active incident, followed by a matching Terraform PR
  so drift checks stay clean).

### Emergency stop for Agent Engine / WIF / service accounts (owner)

1. **Stop CI/CD registration and deployments immediately:** disable the GitHub
   WIF provider (`gcloud iam workload-identity-pools providers update-oidc github ... --disabled` above).
2. **Cut Discovery Engine → Agent Engine invocation:** remove the
   `google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent` binding
   (`roles/aiplatform.user` for `service-<PROJECT_NUMBER_REDACTED>@gcp-sa-discoveryengine.iam.gserviceaccount.com`)
   or set `agent_engine_resource_name = ""` / `gemini_enterprise_enabled = false` via `gcp-infra`.
3. **Cut Agent Engine → `forseti-api` invocation:** remove
   `forseti-conversational-agent` from `service/forseti-api` (`run.invoker`) in
   `infra/terraform/bootstrap/identities.json` and run `make tf-bootstrap`
   (or temporarily remove its `roles/run.invoker` IAM binding on `forseti-api`
   during an incident, then reconcile via `make tf-bootstrap`).

### Redacted audit-triage commands (read-only)

Never print access tokens or publish raw audit logs containing user emails or
project numbers. Filter to the specific window and redact any sensitive fields
before sharing summaries:

```bash
# 1. Discovery Engine Admin Activity & Data Access logs (private project audit logs)
gcloud logging read \
  'protoPayload.serviceName="discoveryengine.googleapis.com" AND severity>=NOTICE' \
  --project=forseti-505116 --freshness=1d --limit=20 \
  --format='table(timestamp,severity,protoPayload.methodName,protoPayload.status.code)'

# 2. Discovery Engine error events (backs forseti/gemini_enterprise_error_count)
gcloud logging read \
  'protoPayload.serviceName="discoveryengine.googleapis.com" AND severity>=ERROR' \
  --project=forseti-505116 --freshness=7d --limit=20 \
  --format='table(timestamp,protoPayload.methodName,protoPayload.status.message)'

# 3. Correlate channel-tagged API runs by session_id / caller_channel / trace
gcloud logging read \
  'jsonPayload.event="analysis_completed" AND jsonPayload.caller_channel!=""' \
  --project=forseti-505116 --freshness=7d --limit=10 \
  --format='table(timestamp,jsonPayload.run_id,jsonPayload.session_id,jsonPayload.caller_channel,jsonPayload.actor_ref,trace)'

# 4. Narrow to a specific opaque session_id
gcloud logging read \
  'jsonPayload.session_id="<session_id>"' \
  --project=forseti-505116 --freshness=7d --limit=20 \
  --format='table(timestamp,severity,jsonPayload.event,jsonPayload.run_id,jsonPayload.caller_channel,trace)'
```

Use the returned `run_id` with `GET /runs/{run_id}` (or SQL on `agent_runs`) and
open `trace` in Cloud Trace (`forseti.session_id`, `forseti.caller_channel`,
`forseti.actor_ref`).

## Monthly cost check

Open the billing report for the project, compare each line with the cost table
in [`architecture-gcp.md`](architecture-gcp.md), check the daily LLM cost alert
history and update the table.

## Scorecard authentication

`/verify` and `/verify full` on any open issue or pull request must be the entire
comment; `.github/workflows/cloud-scorecard.yml` (**Cloud Scorecard**)
authenticates as `forseti-verifier` (`GCP_VERIFIER_SA`), mints its Cloud Run ID
token with the auth action, and masks/never prints the service URL or token
(manual `workflow_dispatch` supports `full`, `confirm_cost=yes`, and optional
`issue_number` defaulting to `''` for `$GITHUB_STEP_SUMMARY`-only unless
specified). `/rerun-refresh` on `#121` must likewise be the entire comment;
`.github/workflows/ops.yml` (**Ops**) executes `forseti-daily-refresh` as
`forseti-ops` (`GCP_OPS_SA`). A paid run also needs the main-layer apply that
creates the artifacts bucket and grants `run.jobsExecutorWithOverrides` on
`forseti-trust-check`. See [`docs/gcp-access.md`](gcp-access.md).

## Reproducibility drill (owner)

1. From a fresh clone and following only this runbook, run the tear-down
   command above.
2. Approve the pipeline's apply, then let Deploy redeploy.
3. Post `/verify full` on `#121` (or an open tracking issue/PR); smoke tests and
   the scorecard must pass and the next drift check must be clean.
4. Optional: restore last night's backup into a temporary instance, then delete it.

## Post-epic deployment live evaluation checklist

After merging an epic to `main` and confirming `Build-n-test`, `Sync Wiki` (when docs changed), `Deploy`, and the automatic `Cloud Scorecard` (`cloud-scorecard.yml`) are all green on the merge commit, run the cost-confirmed live verification pass against the newly deployed Cloud Run revision:

1. **Cloud Release Eval (`component` + `system`):** Comment `/release-eval` on the epic issue (or dispatch `release-eval.yml` on `main` with `confirm_cost=yes` and `suite=all`) and confirm zero regressions.
2. **Cloud Release Eval (`calibration`):** Dispatch `gh workflow run release-eval.yml --ref main -f confirm_cost=yes -f suite=calibration` and confirm judge calibration passes.
3. **Cloud Trust & Live Demo:** Comment `/verify full` on any open issue or PR (such as the epic issue or `#121`), or dispatch `cloud-scorecard.yml` with `full=true` and `confirm_cost=yes`, and confirm `exit.cloud-trust` (`0` invariant violations, `0` unparsable synthesis) and `exit.demo` pass on the latest revision.
4. **Live Paper-Trade Dry-Run (`Ops`):** For epics touching trading, risk, sizing, portfolio governance, screening, or API endpoints, dispatch `gh workflow run ops.yml --ref main -f run_paper_trade=true -f paper_trade_execute=false` (`forseti-ops` / `GCP_OPS_SA`) and inspect the redacted step summary (zero orders submitted).
5. **Local Docker Compose live model evals (with GCP ADC):** Run `make eval-fundamental-agent-live CONFIRM_COST=yes`, `make eval-critic-live CONFIRM_COST=yes`, `make eval-technical-agent-live CONFIRM_COST=yes`, and `make eval-synthesizer-live CONFIRM_COST=1` against the merged tree.
6. **Close out with evidence:** Tick validation boxes on the epic issue only with direct links to the PR, CI runs, Cloud Scorecard, and Release Eval report.

