# GCP access and Terraform operations

Coding agents change code through PRs. They may perform read-only `gcloud`
diagnostics through an existing owner-authorized session, preferably using a
least-privilege read-only identity. They never ask for credentials or
service-account keys, or change authentication configuration. Offline PR
checks validate configuration; the owner bootstraps identities, merges reviewed
workloads, then approves the `gcp-infra` apply. CI cloud access uses short-lived
GitHub OIDC credentials.

## Read-only agent diagnostics

Start with the scorecard on #121. When it lacks the detail needed to diagnose
a failure, agents may list/describe resources and read relevant Cloud Logging
entries with `gcloud`, using authentication already configured by the owner.
This permission is for interactive diagnosis only: tests and PR-triggered CI
must remain offline.

Agents must not change cloud resources, IAM, secrets or authentication
configuration, run `terraform apply`, print access/identity tokens, read secret
values or application table data, or request credentials. If no authorized
session exists, use the scorecard and GitHub workflow evidence or ask for a
redacted error excerpt; do not initiate login or impersonation setup.

Private log entries may contain credentials, personal data and infrastructure
identifiers. Query only the entries needed for the failure, do not publish raw
logs, and redact sensitive details from diagnostic summaries, commits, issues
and PRs. Cloud writes still go through reviewed PRs and the existing owner
approval gates.

## Layers and state

`infra/terraform/bootstrap` owns APIs, identities, federation, GitHub settings,
the budget and the state bucket. **Only the owner applies this layer.**
`infra/terraform/main` owns workloads, starting with Artifact Registry.
CI can apply workloads but cannot change project IAM, create identities or
keys, enable APIs or administer billing.

The versioned `forseti-505116-tfstate` bucket in `europe-west4` has uniform
access, public access prevention, destruction protection and an authoritative
IAM policy without default project-viewer bindings. The owner has bucket
administration. CI reads/writes only objects under `main/`; only the owner
can read `bootstrap/` state. The GCS backend also needs bucket metadata and
object listing to discover workspaces: CI can see object **names**, not the
contents of bootstrap state. The apply identity's project storage-admin grant
explicitly excludes this bucket and all its objects.

State contains sensitive values despite Terraform's `sensitive` display
redaction. Never commit state, saved plans, credentials, real tfvars or
provider debug logs, and never upload plans as workflow artifacts.

## Identities and grants

`infra/terraform/bootstrap/identities.json` is the source of truth consumed by
both layers, this generated documentation, and future live IAM verification
(#133). Run `make iam-doc` after editing it; CI rejects stale tables.

<!-- BEGIN GENERATED IAM -->
| Identity | Purpose | Project roles | May act as | Workflow |
|---|---|---|---|---|
| `forseti-api` | Cloud Run API | aiplatform.user, cloudsql.client, cloudtrace.agent, logging.logWriter, monitoring.metricWriter | None | Runtime only |
| `forseti-jobs` | Cloud Run data jobs | aiplatform.user, cloudsql.client, cloudtrace.agent, logging.logWriter, monitoring.metricWriter | None | Runtime only |
| `forseti-housekeeping` | Database housekeeping; exclusive reader of owner DB secrets (GCP-3b) | cloudsql.client, logging.logWriter | None | Runtime only |
| `forseti-scheduler` | Cloud Scheduler; invokes daily refresh job (GCP-5) | None | None | Runtime only |
| `forseti-conversational-agent` | Vertex AI Agent Engine conversational agent; invokes private Cloud Run API only | aiplatform.user, cloudtrace.agent, logging.logWriter | None | Runtime only |
| `forseti-tf-plan` | Read-only infrastructure plans and drift checks | viewer, iam.securityReviewer, discoveryengine.viewer | None | infra.yml on main; no environment |
| `forseti-tf-apply` | Approved infrastructure applies; no identity or billing administration | run.admin, cloudsql.admin, secretmanager.admin, artifactregistry.admin, cloudscheduler.admin, monitoring.editor, logging.configWriter, discoveryengine.admin, aiplatform.admin, storage.admin (exclude_state_bucket) | forseti-api, forseti-jobs, forseti-housekeeping, forseti-scheduler | infra.yml on main; gcp-infra |
| `forseti-deployer` | Deploy application images and conversational agent from main | run.developer, artifactregistry.writer, aiplatform.user, discoveryengine.editor | forseti-api, forseti-jobs, forseti-housekeeping, forseti-conversational-agent | deploy.yml on main; gcp-dev |
| `forseti-verifier` | Read-only verification; may execute the trust job with CONFIRM_COST; no secret values or table data | run.viewer, cloudsql.viewer, secretmanager.viewer, iam.securityReviewer, iam.workloadIdentityPoolViewer, logging.viewer, monitoring.viewer, cloudtrace.user, cloudscheduler.viewer, artifactregistry.reader, aiplatform.viewer, discoveryengine.viewer, serviceusage.serviceUsageViewer | None | cloud-scorecard.yml on main; no environment |
| `forseti-ops` | Operational workflows (paper trading, daily-refresh rerun, live conversational eval); invokes private API, daily-refresh job, and Vertex AI | aiplatform.user, run.viewer | None | ops.yml on main; no environment |
| `forseti-release-eval` | Owner-triggered release-eval workflow; Vertex AI LLM judges and Cloud Run eval job execution | aiplatform.user, run.viewer, logging.viewer | None | release-eval.yml on main; no environment |

| State identity | Role | Object prefix |
|---|---|---|
| owner | storage.admin | All |
| CI state identities | storage.legacyBucketReader | Bucket metadata/object names only |
| forseti-tf-plan | storage.objectViewer | `main/` |
| forseti-tf-apply | storage.objectAdmin | `main/` |

| Resource kind | Resource | Member | Role |
|---|---|---|---|
| secret | forseti-database-url | forseti-api | secretmanager.secretAccessor |
| secret | forseti-database-url | forseti-jobs | secretmanager.secretAccessor |
| secret | forseti-alpha-vantage-api-key | forseti-api | secretmanager.secretAccessor |
| secret | forseti-alpha-vantage-api-key | forseti-jobs | secretmanager.secretAccessor |
| secret | forseti-owner-database-url | forseti-housekeeping | secretmanager.secretAccessor |
| secret | forseti-app-db-password | forseti-housekeeping | secretmanager.secretAccessor |
| service | forseti-api | owner | run.invoker |
| service | forseti-api | forseti-deployer | run.invoker |
| service | forseti-api | forseti-verifier | run.invoker |
| service | forseti-api | forseti-ops | run.invoker |
| service | forseti-api | forseti-conversational-agent | run.invoker |
| job | forseti-trust-check | forseti-verifier | run.jobsExecutorWithOverrides |
| job | forseti-release-eval | forseti-release-eval | run.jobsExecutorWithOverrides |
| job | forseti-daily-refresh | forseti-scheduler | run.invoker |
| job | forseti-daily-refresh | forseti-ops | run.invoker |
| bucket | forseti-505116-artifacts | forseti-jobs | storage.objectUser |
| bucket | forseti-505116-artifacts | forseti-verifier | storage.legacyBucketReader |
| bucket | forseti-505116-artifacts | forseti-verifier | storage.objectViewer |
| bucket | forseti-505116-artifacts | forseti-release-eval | storage.legacyBucketReader |
| bucket | forseti-505116-artifacts | forseti-release-eval | storage.objectViewer |
| bucket | forseti-505116-agent-engine-staging | forseti-deployer | storage.legacyBucketReader |
| bucket | forseti-505116-agent-engine-staging | forseti-deployer | storage.objectUser |
| bucket | forseti-505116-agent-engine-staging | forseti-conversational-agent | storage.objectViewer |
| bucket | forseti-505116-agent-engine-staging | forseti-verifier | storage.legacyBucketReader |
<!-- END GENERATED IAM -->

Resource grants are initially empty because the later secrets, services,
jobs and buckets do not exist yet. To add one, declare the resource in
`main/`, register its Terraform ID in the corresponding map in `access.tf`,
and add `{kind, resource, member, role}` to `resource_grants`. Supported kinds
are `secret`, `service`, `job` and `bucket`; unknown resources fail planning.
Members are service-account IDs or `owner`, resolved from the sensitive
`owner_email`. Do not add full resource-wide IAM policies to `main/`. A
role-specific binding may be authoritative for its single role when it does
not overlap a member resource for that role.

To add an identity, edit the manifest, regenerate docs, review the PR, and
have the owner run bootstrap again. Project roles, conditional roles, act-as
targets and workflow impersonation all originate in that manifest.
Only `exclude_state_bucket` is supported for conditional project grants.
Remove grants through the same review/bootstrap process to revoke access.

Database roles and owner-secret isolation: see
[roles and privileges](database.md#roles-and-privileges). Only `forseti-housekeeping`
reads the owner secrets, and only `forseti-deployer` and the owner can run the job.

## Federation and GitHub settings

Pool/provider: `github/github`. The provider admits only immutable repository
ID `1323914036` and owner ID `3657892`. Each service-account binding uses a
composite `attribute.pipeline`, calculated from the exact workflow path
**at `refs/heads/main`**, ref, subject (including environment) and event.
Subjects use GitHub's immutable `repo:OWNER@OWNER_ID/REPO@REPO_ID` prefix.
Other branches, workflows, environments and PR events map to `denied`.
There are no account keys. Workflow/ref/environment claims are also mapped
individually for inspection.

`gcp-infra` requires the owner's review and accepts only `main`.
`gcp-dev` accepts only `main` without an extra reviewer: merging is its gate.
The owner may approve their own infrastructure deployment; otherwise a
single-owner project would deadlock.

Bootstrap configures these repository variables:
`GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_TF_PLAN_SA`,
`GCP_TF_APPLY_SA`, `GCP_DEPLOYER_SA`, `GCP_VERIFIER_SA`, `GCP_OPS_SA`,
`GCP_RELEASE_EVAL_SA`, `GCP_ARTIFACT_REPO`, `TF_STATE_BUCKET`.
It also configures the masked repository secret `OWNER_EMAIL`, passed to
workload plans/applies as `TF_VAR_owner_email`.

Before approving any Copilot workflow run, inspect changes to
`.github/workflows/` and keep GitHub's default approval requirement for
Copilot-authored PRs. Approving a workflow is a separate decision from
approving its eventual infrastructure apply.

Emergency stop (owner only):

```bash
gcloud iam workload-identity-pools providers update-oidc github \
  --workload-identity-pool=github --location=global \
  --project=forseti-505116 --disabled
```

This blocks new federated credentials; already issued access tokens can
remain valid until expiry. Re-enable deliberately with `--no-disabled`.

## Owner bootstrap in a Codespace

1. Create a Codespace on `main` after #145, or update an existing Codespace
   and run **Codespaces: Rebuild Container**. Check out the infrastructure
   PR with `gh pr checkout NUMBER`. Verify `gcloud --version`,
   `docker --version` and `docker compose version`.
2. Run `make gcloud-login`, then `make gh-login`. Use the owner's account
   with project and billing-budget administration. The Google login writes
   both CLI and application-default credentials (ADC). Never let an agent
   execute commands while those credentials are present.
3. Copy and edit the ignored owner input file:
   `cp infra/terraform/bootstrap/terraform.tfvars.example infra/terraform/bootstrap/terraform.tfvars`.
   Set your email and billing account ID (`gcloud billing accounts list`).
   The EUR budget assumes the billing account uses EUR; verify this first.
   The budget is an alert, **not a hard spending cap**. Its email channel
   may need confirmation; verify receipt/verification in Cloud Monitoring.
4. Run `make tf-bootstrap` and review/confirm the interactive apply.
   Preflight checks ADC validity, the owner's GitHub identity, repository
   administration and access to environments, secrets and variables before
   Terraform starts. The first run uses local state, then migrates it into
   the bucket under `bootstrap/` and removes the local state and backup
   **only after successful migration**. Interrupted runs keep recovery data;
   rerun the same command. A fresh checkout detects the existing bucket
   and reconnects to remote state. Do not delete the bucket or backend file
   as a way to resolve initialization errors.
   The command also initializes the empty `main/` state as owner without
   applying workloads. GCS creates/locks state on first access even for a
   later `-lock=false` plan; doing this now keeps the planner strictly
   read-only from its very first cloud plan.
5. Run `make tf-bootstrap` again: expect **No changes**. Verify the budget
   and email channel, GitHub environments, variables and secret.
6. Run `make cloud-logout`. If you supplied `TF_GITHUB_TOKEN`, also
   `unset TF_GITHUB_TOKEN` in your shell. Logout cannot unset a parent-shell
   environment variable. Verify `gcloud auth list` has no accounts and the
   ADC file is gone before allowing an agent into the Codespace.
7. Re-run offline PR checks, review and merge. The initial workflow must
   first reach `main` before GitHub offers its manual-dispatch controls.
   Approve the pending `gcp-infra` apply to create Artifact Registry.

The Codespace's built-in `GITHUB_TOKEN`/`GH_TOKEN` cannot administer these
settings. `make gh-login` removes both from the login subprocess and disables
interactive setup prompts, so Git credential helpers are not reconfigured.
The web device-code flow still prints sign-in instructions. Bootstrap likewise ignores both variables, using
`TF_GITHUB_TOKEN` if supplied or the owner's stored `gh auth token`.
Prefer the web login with classic `repo` scope. Alternatively use a short-lived
fine-grained token limited to this repository with **Administration, Secrets
and Variables: read/write**, and Metadata: read. GitHub does not expose a
complete fine-grained token permission introspection API: non-mutating
preflight verifies identity/admin and endpoint read access, but the owner
must verify the token's **write** permissions when creating it.
Tokens go only in subprocess environment, never command-line arguments,
Terraform variables, state or committed files.

Other local commands use the pinned Terraform Docker image:
`make tf-fmt`, `make tf-validate dir=bootstrap`, `make tf-validate dir=main`,
`make tf-init dir=main`, and `make tf-plan dir=main`.
Only owner commands mount `~/.config/gcloud`; offline `make infra-check`
does not mount credentials. There is deliberately no workload apply target.
Terraform/provider/TFLint images and provider packages must be downloaded
before checks can run; "offline" means no live cloud calls or cloud credentials,
not an air-gapped dependency installation.

## Infrastructure workflow

PRs run formatting, backend-disabled initialization, validation, TFLint,
policy checks, IAM-doc freshness and offline tooling tests. They do not
authenticate to GCP, plan against live resources, or post cloud plan comments.
This intentionally replaces #124's original automatic PR-plan requirement
per the owner's decision in that issue.

After bootstrap and after the workflow exists on `main`, use
**Actions → Infrastructure → Run workflow**, select branch `main`, operation
`plan`, and optionally enter a same-repository PR number. Without a PR number
it plans `main`; with one it checks out the PR's exact head commit and updates
one plan comment. Forks are rejected. This is deliberate execution of PR
code with a read-only cloud identity: review it before dispatching.
Re-dispatch after every change; a comment is evidence for its recorded SHA,
not necessarily the current PR head.

Pushes changing workloads on `main`, or a manual `apply`, first run a read-only
`plan-apply` job (`forseti-tf-plan`) that writes a concise plan summary and a
link to the expandable full plan in the workflow run summary. After that
preview succeeds, `apply` waits for approval in `gcp-infra`, then plans and
applies **the same saved plan**, including plans that delete or replace
resources.
Apply concurrency is `terraform-main`, with cancellation disabled. Because
`cancel-in-progress: false` holds the `terraform-main` slot while an `apply`
job waits for `gcp-infra` review, approve or reject a pending `gcp-infra`
deployment before merging another infrastructure PR to `main` (or cancel a
superseded run so the latest `main` run can acquire the lock).
Saved plans and error captures remain runner-local and are removed on exit.
No plan artifacts are uploaded. The nightly drift check fails on any
non-empty plan; inspect its run summary and open a corrective PR rather
than changing the console by hand.

## Scorecard and ops commands

For routine verification and agents without an authorized local session,
`.github/workflows/cloud-scorecard.yml` checks the cloud. It authenticates as
`forseti-verifier` (`GCP_VERIFIER_SA`; read-only project roles; no secret
values or table data), always writes the redacted Markdown to the workflow job
summary, and creates or edits **one** comment (found by the hidden marker
`<!-- forseti-scorecard -->`) when running on schedule/post-Deploy (`#121`),
on `/verify` comments (the target open issue or pull request), or on
`workflow_dispatch` with an explicit `issue_number`. Everything is redacted
first: no URLs, emails, project numbers or long identifiers are printed or
posted, because the repository is public.

| Trigger | What it does | Who | Cost |
|---|---|---|---|
| nightly schedule, after the Deploy workflow | free checks (step summary + `#121`) | automatic | none |
| `workflow_dispatch` | free checks, or `full=true` with `confirm_cost=yes` (step summary; optional `issue_number` comment) | owner | none / a few cents per run |
| `/verify` comment on an open issue or PR | free checks (step summary + target thread) | repository owner only | none |
| `/verify full` comment on an open issue or PR | free and `paid` checks (demo and trust, #129; step summary + target thread) | repository owner only | a few cents per run |

Comments must match `/verify` or `/verify full` exactly on an open issue or
pull request; other authors, closed threads, and other bodies are ignored (the
job is skipped). The runner reacts 👀 on the command, then 🚀 on success or
😕 on failure. Statuses: ✅ pass, ❌ exists but is wrong, ⏳ resource not
created yet (milestone not started), ➖ skipped (paid check on `/verify`).

The private API checks need an ID token. Workload Identity Federation writes
external-account credentials, and `gcloud auth print-identity-token` cannot
mint an ID token from those. The scorecard workflow therefore resolves the
service URL, masks it, and has `google-github-actions/auth` mint an ID token
for `forseti-verifier` with that audience. The token is passed only to the
check step as `SCORECARD_ID_TOKEN`. It is not printed. Local owner runs still
fall back to `gcloud auth print-identity-token`. The token lasts one hour,
which covers the trust-job poll plus the demo check.

Operational jobs (`conversational_eval`, `rerun_refresh`, `paper_trade`)
remain in `.github/workflows/ops.yml`, which authenticates separately as
`forseti-ops` (`GCP_OPS_SA`). That identity holds only `aiplatform.user` and
`run.viewer` plus `run.invoker` on `forseti-api` and `forseti-daily-refresh`,
keeping `ops.yml` isolated from `forseti-verifier`'s project-wide viewer roles
and `forseti-trust-check` override execution.

`roles/run.invoker` can execute a job but cannot pass `--update-env-vars`.
`forseti-verifier` therefore holds `roles/run.jobsExecutorWithOverrides` on
`forseti-trust-check` only, so `/verify full` can pass `CONFIRM_COST=yes`
without putting that variable in the job definition. Job and bucket grants are
applied by the main layer (`access.tf`), not by bootstrap.

Checks live in `scripts/cloud_scorecard/` (not `scripts/scorecard/`, which is
the product scorecard in `scripts/scorecard.py`). Each has an id, group, cost
flag and a function returning a status plus a short detail. Unit tests replay
fake `gcloud` JSON from `tests/fixtures/cloud_scorecard/`. GCP-3 verifies the
Cloud SQL instance, network, deletion protection and backups, application
database and user inventory (`gcp3.database-users` checks that the `forseti`
database is present and that the returned user inventory matches the expected
role categories: `forseti_owner`, `forseti_app`, and platform-default
`postgres`, without inferring creation provenance or verifying SQL privilege
boundaries), and the existence of enabled versions for its four secrets.
It does not read secret values; accessor grants are covered by
`gcp2.resource-grants`. GCP-5 remains planned until its refresh job and reports
bucket are implemented. A new cloud resource ships its checks, its group's
`later_groups.py` placeholder is replaced, and its grants are added to
`identities.json` (the verifier needs `run.invoker` on services it calls, and
`run.jobsExecutorWithOverrides` on a job it executes with overrides).

Agents start with the scorecard comment and may use the read-only diagnostics
described above when more detail is needed. An assistant acting with the
owner's GitHub account can post `/verify`. Tick a Validation box only with a
link to evidence: a CI run, a PR plan comment or the scorecard.

Changing the workflow events in `identities.json` requires the owner to run
`make tf-bootstrap` so the federation condition admits them.

## Live acceptance checklist (owner only)

Offline checks cannot establish any of the following. Record actual observed
outputs in the PR/issue after running them, without publishing private data:

- Second bootstrap reports no changes.
- Environment reviewer/branch rules, variables and masked email secret exist.
- Manual PR plan creates/updates a comment for the expected SHA.
- Merge waits for approval; approval creates the registry; drift is green.
- Dispatching privileged workflows from a test branch cannot impersonate
  apply/deployer/verifier; the planner cannot write a disposable resource.
- No user-managed account keys exist; live IAM matches the manifest (#133).
- EUR budget and verified owner notification channel are present.
- No state, real tfvars, tokens, private emails or billing IDs appear in git,
  workflow summaries or artifacts.
