# Parameterization Matrix & Fork Edit Checklist

This reference documents every deployment-specific identifier in Forseti,
where it is configured or asserted in the repository, and what must be updated
to deploy into your own GCP project and GitHub repository.

> **Privacy rule**: Never copy personal emails, billing account IDs, or
> personal `EDGAR_USER_AGENT` values from example files into commits, docs, or
> public issues.

---

## 1. Deployment Parameter Inventory

| Parameter | Upstream / Default Value | Where Configured or Asserted | User Parameterization |
|---|---|---|---|
| **GCP Project ID** | `forseti-505116` | `infra/terraform/bootstrap/variables.tf`, `infra/terraform/bootstrap/terraform.tfvars.example`, `infra/terraform/main/variables.tf` (**critical:** `.github/workflows/infra.yml` does not pass `TF_VAR_project_id`), `infra/terraform/main/terraform.tfvars.example`, `infra/terraform/bootstrap/identities.json` (bucket names), `scripts/terraform_cli.py`, `Makefile` (`cloud-proxy`, `gcloud-login`, `CLOUD_SQL_INSTANCE`, `cloud-db-shell`), `.env.example`, `infra/terraform/bootstrap/tests/foundation.tftest.hcl`, `infra/terraform/main/tests/workloads.tftest.hcl`, `tests/test_terraform.py` | `<PROJECT_ID>` (globally unique, lowercase alphanumeric + hyphens). Update `project_id` defaults in **both** `infra/terraform/bootstrap/variables.tf` (required for `make infra-check` / `foundation.tftest.hcl`, or override in `foundation.tftest.hcl` `variables {}`) and `infra/terraform/main/variables.tf` (required for `make infra-check` and CI `infra.yml`), plus bootstrap `terraform.tfvars`, `infra/terraform/bootstrap/identities.json` + `make iam-doc`, `scripts/terraform_cli.py`, local .env, and matching test fixtures. |
| **GCP Region** | `europe-west4` | `infra/terraform/bootstrap/variables.tf`, `infra/terraform/main/variables.tf` (`region` and `agent_engine_resource_name` regex), `infra/terraform/main/tests/workloads.tftest.hcl`, `app/settings.py`, `app/rag/synthesis.py`, `.env.example`, `.env.cloud.example`, `tests/test_settings.py`, `Makefile`, `scripts/deploy_conversational_agent.py`, `scripts/register_gemini_enterprise.py`, `scripts/cloud_scorecard/agent_engine.py`, `scripts/cloud_scorecard/gcp3.py`, `scripts/cloud_scorecard/gemini_enterprise.py` | Recommend `<REGION> = europe-west4` for frictionless compatibility with scorecard checks and regex validators. If choosing another region, update all listed files accordingly (including `infra/terraform/bootstrap/variables.tf` and `infra/terraform/main/variables.tf`). |
| **GCS State & Artifact Buckets** | `<project_id>-tfstate`, `<project_id>-artifacts`, `<project_id>-agent-engine-staging` | `infra/terraform/bootstrap/state.tf`, `scripts/terraform_cli.py`, `infra/terraform/main/storage.tf`, `infra/terraform/main/access.tf`, `infra/terraform/bootstrap/identities.json`, `infra/terraform/bootstrap/tests/foundation.tftest.hcl`, `tests/test_terraform.py` | Update bucket names in `infra/terraform/bootstrap/identities.json` to `<PROJECT_ID>-artifacts` and `<PROJECT_ID>-agent-engine-staging`, run `make iam-doc`, and update bucket assertions in `foundation.tftest.hcl` and `tests/test_terraform.py`. |
| **GitHub Repo & IDs** | `ibudasov/forseti`, repo ID `1323914036`, owner ID `3657892` | `infra/terraform/bootstrap/variables.tf`, `infra/terraform/bootstrap/github.tf` (`data "github_user" "owner"` assumes personal user-owned repo), `scripts/terraform_cli.py`, `infra/terraform/bootstrap/tests/foundation.tftest.hcl`, `tests/test_terraform.py` | Set `github_repository`, `github_repository_id`, and `github_owner_id` in **both** `infra/terraform/bootstrap/variables.tf` (required for `make infra-check` / `foundation.tftest.hcl`, or override in `foundation.tftest.hcl` `variables {}`) and bootstrap `terraform.tfvars`. Update `scripts/terraform_cli.py`, `foundation.tftest.hcl`, and `tests/test_terraform.py`. |
| **Owner Email & Billing Account** | Example values in `*.tfvars.example` | `infra/terraform/bootstrap/terraform.tfvars.example`, `infra/terraform/main/terraform.tfvars.example`, `infra/terraform/bootstrap/budget.tf` | Supply your own `<OWNER_EMAIL>` and `<BILLING_ACCOUNT_ID>` (`gcloud billing accounts list`; verify EUR currency or update `currency_code` in `budget.tf`) in gitignored `terraform.tfvars`. |
| **Monthly Budget** | `30` EUR | `infra/terraform/bootstrap/variables.tf`, `infra/terraform/bootstrap/budget.tf` | Positive whole-number EUR in bootstrap `terraform.tfvars` (alert only, not a hard spending cap). |
| **SEC EDGAR User-Agent** | Default contact in `main/variables.tf`, `.env.example`, `app/settings.py` | `infra/terraform/main/variables.tf` (`edgar_user_agent`), `.env.example` (`EDGAR_USER_AGENT`), `app/settings.py`, `tests/test_settings.py` | Replace with your real contact string `AppName/0.1 (user@domain)` in `infra/terraform/main/variables.tf` (for CI `infra.yml`), `app/settings.py` + `tests/test_settings.py` (if overriding in local .env for `make test`), and your local .env. |
| **Tracking Issue Number** | `121` | `.github/workflows/cloud-scorecard.yml` (schedule and post-`Deploy` default `issue_number="121"`), `.github/workflows/ops.yml` (`/rerun-refresh` comment trigger & target issue), `tests/test_cloud_scorecard.py` (lines 1670 and 1839–1851) | **Required for green automated scorecard runs and `make test`**: update `121` in `.github/workflows/cloud-scorecard.yml` to an open issue number in your repo (or `""` for `$GITHUB_STEP_SUMMARY`-only), update `.github/workflows/ops.yml` if using `/rerun-refresh`, and update `tests/test_cloud_scorecard.py` (lines 1670 and 1839–1851). |
| **Model IDs & Pricing** | `gemini-2.5-flash-lite`, `text-embedding-004`, `gemini-4-hydrogen`, `gemini-4-neon` | `.env.example`, `infra/terraform/main/variables.tf`, `app/settings.py`, `app/pricing/catalog.json` | Verify regional Vertex AI model lifecycle per `docs/vertex-ai-cloud-validation.md` (`EMBEDDING_DIM=768`). |
| **External API / Broker Keys** | Empty by default | Secret Manager `forseti-alpha-vantage-api-key`; GitHub secrets `ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_API_SECRET`, `ALPACA_LIVE_*` | Populate `forseti-alpha-vantage-api-key` in Secret Manager (or placeholder if using `EARNINGS_FALLBACK_ENABLED=true`). Add optional Alpaca secrets in GitHub. |

---

## 2. GitHub Environments, Variables, and Secrets

### Managed Automatically by `make tf-bootstrap` (`infra/terraform/bootstrap/github.tf`)
- **Environments**:
  - `gcp-infra`: requires owner reviewer approval; restricted to `main` branch.
  - `gcp-dev`: restricted to `main` branch (no extra reviewer; merging to `main` is the gate).
- **Repository Variables (11)**:
  `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_TF_PLAN_SA`,
  `GCP_TF_APPLY_SA`, `GCP_DEPLOYER_SA`, `GCP_VERIFIER_SA`, `GCP_OPS_SA`,
  `GCP_RELEASE_EVAL_SA`, `GCP_ARTIFACT_REPO`, `TF_STATE_BUCKET`.
- **Repository Secret (1)**:
  `OWNER_EMAIL` (consumed by `.github/workflows/infra.yml` as `TF_VAR_owner_email`, and fallback in `.github/workflows/deploy.yml`).

### Optional Manual GitHub Variables & Secrets
- **Gemini Enterprise** (`.github/workflows/deploy.yml`, `.github/workflows/cloud-scorecard.yml`):
  - Variable `GEMINI_ENTERPRISE_ENGINE_ID` (enables `register-gemini-enterprise` when non-empty)
  - Variable `GEMINI_ENTERPRISE_LOCATION` (`eu`, `us`, or `global`; defaults to `eu`)
  - Secret `GEMINI_ENTERPRISE_ALLOWED_PRINCIPALS` (falls back to `user:<OWNER_EMAIL>`)
- **Alpaca Paper / Live Trading** (`.github/workflows/ops.yml`, `.github/workflows/take-profit.yml`):
  - Repository secrets `ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_API_SECRET`
  - Optional `live` environment secrets `ALPACA_LIVE_API_KEY`, `ALPACA_LIVE_API_SECRET` (or `ALPACA_API_KEY` / `ALPACA_API_SECRET`) for `take-profit.yml`
- **CI Test Optional** (`.github/workflows/test.yml`):
  - Environment `pipeline` optional secret `ALPHA_VANTAGE_API_KEY`

---

## 3. GCP Secret Manager Inventory (`infra/terraform/main/secrets.tf`)

| Secret ID | Populated By | Accessors (`identities.json`) | Rotation |
|---|---|---|---|
| `forseti-database-url` | Terraform `ephemeral "random_password"` (`secret_data_wo`) | `forseti-api`, `forseti-jobs` | Bump `credentials_version` in `infra/terraform/main/variables.tf`, apply `gcp-infra`, then re-run `deploy.yml` (`forseti-housekeeping`). |
| `forseti-owner-database-url` | Terraform `ephemeral "random_password"` (`secret_data_wo`) | `forseti-housekeeping` | Same `credentials_version` bump. |
| `forseti-app-db-password` | Terraform `ephemeral "random_password"` (`secret_data_wo`) | `forseti-housekeeping` | Same `credentials_version` bump. |
| `forseti-alpha-vantage-api-key` | **Owner manually** via `gcloud secrets versions add` | `forseti-api`, `forseti-jobs` | Add new Secret Manager version and redeploy (`deploy.yml`). |

Note: `gcp3.secrets` in `scripts/cloud_scorecard/gcp3.py` requires an enabled
version on all 4 secrets, and `forseti-api` fails container startup if
`forseti-alpha-vantage-api-key` (`version: latest`) has no version.

---

## 4. Exact Fork File-Edit Checklist

1. **`infra/terraform/bootstrap/variables.tf`, `infra/terraform/bootstrap/identities.json` & `docs/gcp-access.md`**:
   - Update `project_id`, `region` (if changed), `github_repository`, `github_repository_id`, and `github_owner_id` defaults in `infra/terraform/bootstrap/variables.tf` (or override them in `infra/terraform/bootstrap/tests/foundation.tftest.hcl`'s `variables {}` block) **before** `make infra-check`.
   - Update `forseti-505116-artifacts` -> `<PROJECT_ID>-artifacts` and `forseti-505116-agent-engine-staging` -> `<PROJECT_ID>-agent-engine-staging` in `infra/terraform/bootstrap/identities.json`.
   - Regenerate `docs/gcp-access.md` with `make iam-doc` (CI enforces freshness).
2. **`infra/terraform/main/variables.tf` (required; `.github/workflows/infra.yml` optional addition only)**:
   - Update `project_id`, `region` (if changed), and `edgar_user_agent` defaults directly in `infra/terraform/main/variables.tf` (required so `make infra-check`, `infra/terraform/main/access.tf`, and `infra/terraform/main/tests/workloads.tftest.hcl` pass; passing `TF_VAR_project_id` / `TF_VAR_region` in `.github/workflows/infra.yml` may be done *in addition*, never as a substitute).
   - Note: `infra/terraform/main/variables.tf` also validates `agent_engine_resource_name` against `europe-west4`.
3. **`scripts/terraform_cli.py`**:
   - Replace `repos/ibudasov/forseti` (4 endpoints in `github_preflight`) with `repos/<OWNER>/<REPO>`.
   - Replace `owner.lower() != "ibudasov"` with your `<OWNER>` login.
   - Update the fallback `"forseti-505116"` in `state_bucket()` to `<PROJECT_ID>`.
4. **`.github/workflows/cloud-scorecard.yml`, `.github/workflows/ops.yml` & `tests/test_cloud_scorecard.py`**:
   - In `.github/workflows/cloud-scorecard.yml`, update `issue_number="121"` (for `schedule` and `workflow_run`) to `<TRACKING_ISSUE_NUMBER>` or `""`.
   - In `.github/workflows/ops.yml`, update `github.event.issue.number == 121` and `SCORECARD_ISSUE: '121'` if using `/rerun-refresh`.
   - Update `121` in `tests/test_cloud_scorecard.py` (lines 1670 and 1839–1851) to match so `make test` and CI `Build-n-test` (`.github/workflows/test.yml`, required by `deploy.yml` `deployment-gate`) pass.
5. **Test fixtures (`make infra-check` and `make test-infra`)**:
   - `infra/terraform/bootstrap/tests/foundation.tftest.hcl`: update `override_data` owner ID (`data.github_user.owner`), `forseti-505116-artifacts`, `forseti-505116-agent-engine-staging`, `forseti-505116-tfstate`, and `repo:<OWNER>@<OWNER_ID>/<REPO>@<REPO_ID>:...` subject assertions (and `variables {}` if not updating `bootstrap/variables.tf` defaults).
   - `infra/terraform/main/tests/workloads.tftest.hcl`: update `forseti-api@<PROJECT_ID>.iam.gserviceaccount.com`, `google_cloud_run_v2_service.api.location` (if region changed), and `agent_engine_resource_name` test variable.
   - `tests/test_terraform.py`: update `STUB_LOGIN`, `repos/<OWNER>/<REPO>`, `<PROJECT_ID>-tfstate`, `<PROJECT_ID>-artifacts`, and `<PROJECT_ID>-agent-engine-staging` assertions so `make test-infra` passes.
   - `tests/test_settings.py` (and `app/settings.py`): if local .env overrides `EDGAR_USER_AGENT` or `VERTEX_AI_LOCATION`, update matching defaults/assertions so `make test` passes locally (`Makefile` loads your local .env via `--env-from-file`).
6. **`Makefile` (optional local convenience)**:
   - Update project/region defaults in `cloud-proxy`, `gcloud-login`, `CLOUD_SQL_INSTANCE`, and `cloud-db-shell`.
