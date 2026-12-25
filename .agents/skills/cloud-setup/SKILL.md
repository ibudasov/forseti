---
name: cloud-setup
description: >-
  Use this skill when the user asks to set up, bootstrap, configure, deploy, or
  verify Forseti in their own GCP project and GitHub repository. Guides the user
  through read-only preflight discovery, fork parameterization, owner Terraform
  bootstrap, CI/CD workload deployment, Secret Manager population, initial data
  ingestion, and Cloud Scorecard verification with explicit confirmation gates.
---

# Forseti Cloud Setup Runbook

Guide the user step by step to deploy and verify Forseti in their own Google
Cloud project and GitHub repository using the repository's two-layer Terraform
architecture, GitHub Actions OIDC pipelines, Docker Compose tooling, and Cloud
Scorecard.

Read the supporting reference files as needed:
- Complete parameterization inventory and fork edit checklist:
  [parameterization-matrix.md](./references/parameterization-matrix.md)
- Offline/cloud verification commands, Vertex AI preflight, troubleshooting,
  and rollback/teardown:
  [verification-and-troubleshooting.md](./references/verification-and-troubleshooting.md)

## Global Guardrails (Non-Negotiable)

1. **Secrets and PII redaction**: Never print API keys, tokens, passwords,
   billing account IDs, ADC JSON, `.tfvars`, `.tfstate`, or private Cloud Run
   URLs (`*.a.run.app`).
2. **Git safety**: Never commit local environment files, `terraform.tfvars`,
   state files, saved `.tfplan` files, or `backend.generated.tf` (all
   gitignored in `.gitignore`).
3. **Explicit confirmation gates**: Perform read-only discovery first, then
   present exact planned edits, commands, or cloud actions and wait for explicit
   user confirmation before every state-changing step (file edits, logins,
   `make tf-bootstrap`, Secret Manager writes, git push, workflow dispatch,
   `gcp-infra` environment approval, or paid verification runs).
4. **Docker Compose first (`AGENTS.md`)**: Run repository linting, typechecking,
   tests, and offline Terraform/policy checks via `Makefile` targets / Docker
   Compose, not bare host Python.

---

## Phase 0: Preflight Discovery & Parameter Gathering (Read-Only)

Run read-only checks to inspect the local environment and existing auth state:

```bash
git remote -v
docker --version && docker compose version
gcloud --version && gh --version && python3 --version
gcloud auth list
env -u GITHUB_TOKEN -u GH_TOKEN gh auth status || true
```

Check presence only (do not print contents) of local config and ADC:
- Local .env file (`test -f .env && echo present || echo missing`)
- Owner bootstrap variables (`test -f infra/terraform/bootstrap/terraform.tfvars && echo present || echo missing`)
- Application Default Credentials (`test -f "$HOME/.config/gcloud/application_default_credentials.json" && echo present || echo missing`)

Verify GitHub repository prerequisites for `infra/terraform/bootstrap/github.tf`:
- **Visibility / plan**: The repository must be **public** OR on **GitHub Pro /
  Team / Enterprise** if private. Free private repositories return HTTP 403/422
  when creating GitHub Environments with required reviewers and custom branch
  policies.
- **Personal repository ownership**: `data "github_user" "owner"` in
  `infra/terraform/bootstrap/github.tf` expects a personal user-owned
  repository (`<OWNER>/<REPO>`). GitHub Organization-owned repos require
  adapting `github.tf` before bootstrap.

Collect and confirm all required user parameters (if `gh` is authenticated,
resolve `<GITHUB_OWNER_ID>` and `<GITHUB_REPO_ID>` read-only):

```bash
gh api repos/<OWNER>/<REPO> --jq '{id: .id, full_name: .full_name, private: .private}'
gh api users/<OWNER> --jq '{id: .id, login: .login}'
```

Parameters to record (see [parameterization-matrix.md](./references/parameterization-matrix.md)):
1. `<PROJECT_ID>` — globally unique GCP project ID (lowercase alphanumeric + hyphens).
2. `<REGION>` — GCP region (`europe-west4` recommended for full Cloud Scorecard and regex compatibility).
3. `<OWNER_EMAIL>` — owner Google account email (used for budget alerts, state bucket owner IAM, and `OWNER_EMAIL` GitHub secret).
4. `<BILLING_ACCOUNT_ID>` — active GCP billing account ID (`gcloud billing accounts list`; verify EUR currency or update `infra/terraform/bootstrap/budget.tf`).
5. `<MONTHLY_BUDGET_EUR>` — positive whole-number EUR alert threshold (default `30`; alert only, not a hard cap).
6. `<OWNER>/<REPO>`, `<GITHUB_OWNER_ID>`, `<GITHUB_REPO_ID>` — target GitHub repository metadata.
7. `<EDGAR_USER_AGENT>` — SEC EDGAR contact string (`AppName/0.1 (user@domain)`).
8. `<TRACKING_ISSUE_NUMBER>` — open issue number in the user's repo for automated Cloud Scorecard comments (or `""` for step-summary-only).
9. Optional: Alpha Vantage API key and Alpaca Paper API keys (`ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_API_SECRET`).

**Confirmation gate**: Summarize the collected non-sensitive parameters
(masking email and billing ID) and ask the user to confirm before editing files
in Phase 1.

---

## Phase 1: Fork Parameterization & Offline Validation

**Confirmation gate**: Present the exact list of files to create or update and
wait for user approval before modifying anything:

1. **Local runtime env**: Copy `.env.example` to your untracked local env file
   and set `VERTEX_AI_PROJECT`, `GOOGLE_CLOUD_PROJECT`,
   `GOOGLE_CLOUD_QUOTA_PROJECT`, `VERTEX_AI_LOCATION`, `GOOGLE_CLOUD_LOCATION`,
   `EDGAR_USER_AGENT`, and optional broker/provider keys.
   ```bash
   cp .env.example .env
   ```
   *(Note: `Makefile` `test` loads your local .env via `--env-from-file`, so
   `tests/test_settings.py` will fail locally if your .env overrides
   `EDGAR_USER_AGENT` or `VERTEX_AI_LOCATION` unless `app/settings.py` and
   `tests/test_settings.py` are updated to match your fork.)*
2. **Bootstrap Terraform defaults & IAM manifest**:
   - Update `project_id`, `region` (if changed), `github_repository`,
     `github_repository_id`, and `github_owner_id` defaults in
     `infra/terraform/bootstrap/variables.tf` (or override them in the
     `variables {}` block of `infra/terraform/bootstrap/tests/foundation.tftest.hcl`)
     **before** `make infra-check`: `foundation.tftest.hcl` only sets
     `owner_email` and `billing_account_id` and reads all other inputs from
     `infra/terraform/bootstrap/variables.tf` because `terraform.tfvars` does
     not exist in Phase 1 or CI.
   - Update the bucket names in `infra/terraform/bootstrap/identities.json` from
     the upstream project prefix to `<PROJECT_ID>-artifacts` and
     `<PROJECT_ID>-agent-engine-staging`, then regenerate `docs/gcp-access.md`:
     ```bash
     make iam-doc
     ```
3. **Workload Terraform variables (critical for CI & `make infra-check`)**:
   Update the `project_id`, `region` (if changed), and `edgar_user_agent`
   defaults directly in `infra/terraform/main/variables.tf`. `.github/workflows/infra.yml`
   passes `TF_VAR_owner_email` from `OWNER_EMAIL` without `TF_VAR_project_id` or
   `TF_VAR_region`; passing those in `.github/workflows/infra.yml` may be done
   **in addition**, never as a substitute for updating
   `infra/terraform/main/variables.tf` (otherwise `make infra-check` fails
   `infra/terraform/main/access.tf` and `infra/terraform/main/tests/workloads.tftest.hcl`).
4. **Owner CLI helper**: Update `scripts/terraform_cli.py` with your
   `repos/<OWNER>/<REPO>` API endpoints, owner login check, and fallback
   `project_id` before running `make tf-bootstrap`.
5. **Tracking issue & operational defaults (required)**:
   Update hardcoded tracking issue `121` in `.github/workflows/cloud-scorecard.yml`
   to `<TRACKING_ISSUE_NUMBER>` (or `""` for `$GITHUB_STEP_SUMMARY`-only) so
   scheduled and post-deploy runs do not fail with HTTP 404. Also update `121`
   in `.github/workflows/ops.yml` (if using `/rerun-refresh`) **and** in
   `tests/test_cloud_scorecard.py` (lines 1670 and 1839–1851) so `make test` and
   CI `Build-n-test` (`.github/workflows/test.yml`, required by `deploy.yml`
   `deployment-gate`) pass. Update `Makefile` convenience defaults
   (`cloud-proxy`, `gcloud-login`, `CLOUD_SQL_INSTANCE`, `cloud-db-shell`) if
   desired.
6. **Offline Terraform & Python test fixtures**: Update hardcoded repo/owner/ID,
   bucket, and region assertions in
   `infra/terraform/bootstrap/tests/foundation.tftest.hcl`,
   `infra/terraform/main/tests/workloads.tftest.hcl`, and
   `tests/test_terraform.py` (exact items listed in
   [parameterization-matrix.md](./references/parameterization-matrix.md)).

Run all offline verification gates inside Docker Compose and confirm they pass:

```bash
make infra-check test-infra
make check test
```

---

## Phase 2: GCP Project Prerequisites & Owner Authentication

Before authenticating, verify that `<PROJECT_ID>` already exists in GCP with
billing linked (`gcloud billing projects describe <PROJECT_ID>`) and that
Phase 0 GitHub plan and personal-repo checks are satisfied.

**Confirmation gate**: Ask the user to confirm before running interactive
owner logins:

```bash
gcloud config set project <PROJECT_ID>
gcloud auth login --update-adc --no-launch-browser
make gh-login
```

Verify that `$HOME/.config/gcloud/application_default_credentials.json` is now
a non-empty file before running Docker-based Terraform or Compose commands (if
missing, Docker creates an empty directory at that mount path and auth fails).

---

## Phase 3: Owner Bootstrap (`infra/terraform/bootstrap`)

**Confirmation gate**: Ask the user to confirm creating the gitignored
`terraform.tfvars` file inside `infra/terraform/bootstrap/` from
`infra/terraform/bootstrap/terraform.tfvars.example`:

```bash
cp infra/terraform/bootstrap/terraform.tfvars.example infra/terraform/bootstrap/terraform.tfvars
```

Populate `project_id`, `region`, `owner_email`, `billing_account_id`,
`monthly_budget_eur`, `github_repository`, `github_repository_id`, and
`github_owner_id` in that file.

Explain what `make tf-bootstrap` provisions:
- 17 GCP APIs (`infra/terraform/bootstrap/apis.tf`)
- Versioned state bucket `<PROJECT_ID>-tfstate` (`infra/terraform/bootstrap/state.tf`)
- 11 service accounts and project/conditional IAM bindings (`infra/terraform/bootstrap/identities.tf`)
- GitHub OIDC Workload Identity Pool and Provider (`infra/terraform/bootstrap/github_oidc.tf`)
- Data Access audit logs for `discoveryengine.googleapis.com` and `aiplatform.googleapis.com` (`infra/terraform/bootstrap/audit.tf`)
- EUR billing budget and email monitoring channel (`infra/terraform/bootstrap/budget.tf`)
- GitHub environments (`gcp-infra` with owner reviewer, `gcp-dev`), 11 repository variables, and `OWNER_EMAIL` secret (`infra/terraform/bootstrap/github.tf`)
- Migration of bootstrap state to GCS (`backend.generated.tf`) and initialization of empty `main/` state so CI planners stay strictly read-only.

**Confirmation gate**: Run `make tf-bootstrap` (the user reviews the interactive
plan and confirms apply), then run it a second time to verify `No changes`:

```bash
make tf-bootstrap
make tf-bootstrap
```

Ask the user to check their email and verify the Cloud Monitoring notification
channel if prompted by GCP.

**Credential hygiene (`docs/gcp-access.md`)**: Instruct the user to run
`make cloud-logout` (and `unset TF_GITHUB_TOKEN` if set) before handing the
workspace back to an unattended agent. Note that Phases 5–7 `gcloud` and `gh`
CLI commands must run from the user's own authenticated session—prefer
`gcloud config set project <PROJECT_ID>` + `gcloud auth login --update-adc --no-launch-browser`
(note `make gcloud-login` targets `forseti-505116` unless `Makefile` was
updated) and `make gh-login`, followed by `make cloud-logout` at the end of
Phase 7—or via the GitHub Actions web UI.

---

## Phase 4: Workload Infrastructure (`infra/terraform/main`) via CI

**Confirmation gate**: Run `git status` to verify no untracked secrets, .env,
`*.tfvars`, `*.tfstate*`, or `backend.generated.tf` will be staged, then ask the
user to confirm committing and pushing Phase 1 changes to `main`.

Explain the CI workflow sequence:
- `.github/workflows/test.yml` (`Build-n-test`) runs offline checks in
  `environment: pipeline` and must succeed on `main` for `.github/workflows/deploy.yml`.
- `.github/workflows/infra.yml` runs `checks` -> `plan-apply` (posts summary and
  full plan in `$GITHUB_STEP_SUMMARY`) -> pauses for owner approval in
  `gcp-infra` (`terraform-main` concurrency with `cancel-in-progress: false`).
  There is intentionally no local workload apply target; workloads apply in CI.

**Confirmation gate**: Ask the user to review the `plan-apply` output in GitHub
Actions and explicitly approve the `gcp-infra` deployment to create Artifact
Registry, Cloud SQL (`forseti-pg`), Secret Manager secrets
(`infra/terraform/main/secrets.tf`), GCS buckets, `forseti-api`, the 4 Cloud
Run jobs, Cloud Scheduler, Cloud Monitoring alerts/dashboard, and resource IAM
grants.

**First-deploy sequencing note**: `infra/terraform/main/secrets.tf` creates
`forseti-alpha-vantage-api-key` as an empty Secret Manager shell, while
`infra/terraform/main/run_api.tf` and `infra/terraform/main/run_jobs.tf` mount
`forseti-alpha-vantage-api-key` with `version = "latest"`. On a brand-new
project with zero versions on that secret, `.github/workflows/infra.yml` `apply`
itself may fail creating the initial `forseti-api` service or
`forseti-daily-refresh` job revision after creating the secret shell. If that
occurs:
1. Run the Phase 5 `gcloud secrets versions add forseti-alpha-vantage-api-key ...`
   command immediately once the secret shell exists.
2. Re-run `.github/workflows/infra.yml` (`workflow_dispatch`, `operation=apply`)
   and approve `gcp-infra` so all workload resources finish cleanly.
3. Proceed to Phase 5 (`.github/workflows/deploy.yml`, which is also
   auto-triggered once `Infrastructure` completes).

---

## Phase 5: Secret Population & Application Deploy (`.github/workflows/deploy.yml`)

**Confirmation gate**: Ask the user to confirm before adding a Secret Manager
version for `forseti-alpha-vantage-api-key` (provide an Alpha Vantage key, or
a placeholder string if relying on `EARNINGS_FALLBACK_ENABLED=true`, so
`forseti-api` `version: latest` mount and `gcp3.secrets` checks pass):

```bash
printf '%s' "$ALPHA_VANTAGE_KEY" | gcloud secrets versions add forseti-alpha-vantage-api-key --data-file=- --project=<PROJECT_ID>
```

Optionally configure `ALPACA_PAPER_API_KEY` and `ALPACA_PAPER_API_SECRET`
GitHub repository secrets if using `.github/workflows/ops.yml` or
`.github/workflows/take-profit.yml`.

Confirm `.github/workflows/test.yml` (`Build-n-test`) succeeded on `main` (in
`.github/workflows/deploy.yml`, `deployment-gate` defers if `Build-n-test` has
not succeeded for the commit or if no earlier `main` build exists). Monitor the
auto-triggered run or, with user confirmation, dispatch manually:

```bash
gh workflow run deploy.yml --ref main
```

This builds and pushes the container image to Artifact Registry, updates and
executes `forseti-housekeeping` (creates `vector` extension, runs Alembic
migrations, creates `forseti_app` role), deploys `forseti-api`, smoke-tests
`/live`, `/health`, and `/ticker/NVDA`, and deploys `forseti-conversational-agent`
to Vertex AI Agent Engine.

---

## Phase 6: Initial Data Ingestion & Optional Gemini Enterprise

**Confirmation gate**: Run an initial `forseti-daily-refresh` execution (pass
`--args="--force"` on non-trading days, or use `/rerun-refresh` on your
tracking issue on trading days):

```bash
gcloud run jobs execute forseti-daily-refresh --region <REGION> --project <PROJECT_ID> --args="--force" --wait
```

**Optional opt-in: Gemini Enterprise (`docs/gemini-enterprise.md`)**:
Keep `gemini_enterprise_enabled = false` unless the user explicitly opts in and
has a GCP Organization / Cloud Identity / Google Workspace tenant plus seat-SKU
budget above the default `€30/month` alert. When opting in:
1. Set `gemini_enterprise_enabled = true` and `agent_engine_resource_name` in
   `infra/terraform/main/variables.tf` (via PR/commit to `main`), then approve
   `gcp-infra` in `.github/workflows/infra.yml`.
2. Set GitHub repository variable `GEMINI_ENTERPRISE_ENGINE_ID` (and optional
   `GEMINI_ENTERPRISE_LOCATION`, default `eu`).
3. Re-run `.github/workflows/deploy.yml` so `register-gemini-enterprise`
   registers the agent.

---

## Phase 7: End-to-End Verification & Cleanup

**Confirmation gate (free checks)**: Run the zero-cost Cloud Scorecard via
`workflow_dispatch` (or comment `/verify` on your tracking issue) and inspect
`$GITHUB_STEP_SUMMARY` / the scorecard comment across `GCP-2`, `GCP-3`, `GCP-3b`,
`GCP-4`, `GCP-5`, `GCP-6`, `Agent Engine`, `Release Eval`, and `Exit criteria`:

```bash
gh workflow run cloud-scorecard.yml --ref main
```

**Confirmation gate (optional paid / dry-run checks)**: Only after explicit
user cost confirmation, run full paid checks (`forseti-trust-check` + 3 demo
analyses) or an operational dry-run:

```bash
gh workflow run cloud-scorecard.yml --ref main -f full=true -f confirm_cost=yes
gh workflow run ops.yml --ref main -f run_paper_trade=true -f paper_trade_execute=false
```

Optional local private API check through the authenticating Cloud Run proxy (start
the proxy in a separate terminal or background process before running `curl`):

```bash
gcloud run services proxy forseti-api --region <REGION> --project <PROJECT_ID> --port 8080
```

In another terminal:

```bash
curl --silent --show-error --fail http://127.0.0.1:8080/health
curl --silent --show-error --fail http://127.0.0.1:8080/diagnostics/universe
```

**Final hygiene check**: Verify `git status` shows no untracked secrets or
`terraform.tfvars`, and run `make cloud-logout` (plus `unset TF_GITHUB_TOKEN`)
if owner credentials are still active locally.
