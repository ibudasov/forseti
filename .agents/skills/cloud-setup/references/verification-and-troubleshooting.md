# Verification, Diagnostics & Troubleshooting

Use this reference to validate offline configuration, verify live cloud
deployments with Cloud Scorecard, preflight Vertex AI models, diagnose common
setup failures, and execute safe rollbacks or teardown.

---

## 1. Offline Verification Gates (Docker Compose)

Run all repository verification through `Makefile` targets:

```bash
make infra-check        # actionlint, terraform fmt/init/validate/test, tflint, policy, iam_doc --check
make test-infra         # pytest tests/test_terraform.py (owner tooling, policy, IAM/doc boundaries)
make doc-coverage       # verify docs/architecture-gcp.md mentions all declared main/ resources
make check              # flake8 (make lint) + mypy (make typecheck)
make test               # full pytest suite with --cov-fail-under=70
```

Additional offline agent and product scorecard gates run in `.github/workflows/test.yml`:

```bash
make eval-fundamental-agent
make eval-critic
make eval-technical-agent
make eval-synthesizer
make scorecard
```

---

## 2. Cloud Scorecard Verification (`scripts/cloud_scorecard/`)

`.github/workflows/cloud-scorecard.yml` authenticates via WIF as
`forseti-verifier` (`GCP_VERIFIER_SA`) and executes `scripts/cloud_scorecard/__main__.py`
against the 10 groups registered in `scripts/cloud_scorecard/registry.py`:

| Group | Source Module | What It Checks |
|---|---|---|
| `GCP-2` | `scripts/cloud_scorecard/gcp2.py` | 11 service accounts, project/conditional roles, WIF, Artifact Registry cleanup policies, resource grants, drift |
| `GCP-3` | `scripts/cloud_scorecard/gcp3.py` | Cloud SQL `forseti-pg` (`POSTGRES_15`, `db-f1-micro`, `ZONAL`), `ENCRYPTED_ONLY`, backups/deletion protection, DB & user inventory, 4 enabled secrets |
| `GCP-3b` | `scripts/cloud_scorecard/gcp3b.py` | `forseti-housekeeping` job config, exclusive owner-secret grants, runtime secret isolation |
| `GCP-4` | `scripts/cloud_scorecard/gcp4.py` | Private `forseti-api` access, enforced runtime env vars, 100% traffic revision, `/live` + `/health` |
| `GCP-5` | `scripts/cloud_scorecard/gcp5.py` | `forseti-daily-refresh` job, Cloud Scheduler (`30 18 * * *` `America/New_York`), freshness, universe coverage, artifacts bucket |
| `GCP-6` | `scripts/cloud_scorecard/gcp6.py` | Log-based metrics, `Forseti` dashboard, alert policies, trace coverage |
| `Agent Engine` | `scripts/cloud_scorecard/agent_engine.py` | Active `forseti-conversational-agent` in `europe-west4`, SA, API invoker, staging bucket, privilege boundaries |
| `Gemini Enterprise` | `scripts/cloud_scorecard/gemini_enterprise.py` | `discoveryengine.googleapis.com` API, registration, IAM access control (no public principals), audit/observability, session linkage |
| `Release Eval` | `scripts/cloud_scorecard/release_eval.py` | `forseti-release-eval` job config, IAM boundaries, latest report |
| `Exit criteria` | `scripts/cloud_scorecard/exit_criteria.py` | Stable private agents, reproducibility, doc coverage, plus **paid** `exit.cloud-trust` (`forseti-trust-check`) and `exit.demo` (3 tickers) |

Status legend:
- `✅` Pass
- `❌` Exists or checked but fails policy/expectation
- `⏳` Resource not created yet (milestone pending)
- `➖` Skipped (paid check omitted unless `/verify full` or `full=true` + `confirm_cost=yes`)

---

## 3. Vertex AI & Embedding Preflight (`docs/vertex-ai-cloud-validation.md`)

Once `aiplatform.googleapis.com` and billing are active, confirm regional model
availability and `EMBEDDING_DIM=768` before running live ingestion/analysis:

```bash
PROJECT_ID=<PROJECT_ID>
REGION=<REGION>
GEMINI_MODEL=gemini-2.5-flash-lite
EMBEDDING_MODEL=text-embedding-004

curl -sS -X POST \
  --oauth2-bearer "$(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" \
  "https://${REGION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${REGION}/publishers/google/models/${GEMINI_MODEL}:generateContent" \
  -d '{"contents":[{"role":"user","parts":[{"text":"pre-flight check"}]}]}'

curl -sS -X POST \
  --oauth2-bearer "$(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" \
  "https://${REGION}-aiplatform.googleapis.com/v1/projects/${PROJECT_ID}/locations/${REGION}/publishers/google/models/${EMBEDDING_MODEL}:predict" \
  -d '{"instances":[{"content":"pre-flight check"}],"parameters":{"outputDimensionality":768}}'
```

Verify the embedding vector length is `768` (`document_chunk.embedding` in
`app/settings.py`). For local Docker Compose runs against Vertex AI, ensure
`GOOGLE_CLOUD_QUOTA_PROJECT=<PROJECT_ID>` is set in your local .env and that
`$HOME/.config/gcloud/application_default_credentials.json` exists as a file
before starting containers (`docker-compose.yml` mounts it read-only).

---

## 4. Private API & Cloud SQL Diagnostics (Owner Session)

Start the authenticating Cloud Run proxy in a separate terminal or background
process before sending `curl` requests:

```bash
gcloud run services proxy forseti-api --region <REGION> --project <PROJECT_ID> --port 8080
```

Verify core endpoints from another terminal (`app/main.py`):

```bash
curl --silent --show-error --fail http://127.0.0.1:8080/livez
curl --silent --show-error --fail http://127.0.0.1:8080/healthz
curl --silent --show-error --fail http://127.0.0.1:8080/diagnostics/universe
curl --silent --show-error --fail http://127.0.0.1:8080/screening
curl --silent --show-error --fail -X POST http://127.0.0.1:8080/analyze?include_trace=true \
  -H 'content-type: application/json' -d '{"ticker":"NVDA"}'
```

Connect to Cloud SQL as `forseti_owner` (`docs/database.md`):

```bash
make cloudsql-proxy   # terminal 1 (override CLOUD_SQL_INSTANCE=<PROJECT_ID>:<REGION>:forseti-pg if Makefile default was not edited)
make cloud-db-shell   # terminal 2
```

---

## 5. Common Setup Failure Modes & Fixes

| Symptom | Cause | Resolution |
|---|---|---|
| `github.tf` returns HTTP 403/422 creating `gcp-infra` / `gcp-dev` | Free private repo or Org-owned repo (`data "github_user" "owner"`) | Make the repo public or upgrade to GitHub Pro/Team/Enterprise; adapt `infra/terraform/bootstrap/github.tf` if Org-owned. |
| `make tf-bootstrap` fails in `github_preflight` | `scripts/terraform_cli.py` still checks `ibudasov/forseti` | Update `repos/<OWNER>/<REPO>` and owner login check in `scripts/terraform_cli.py`, or run `make gh-login` with `repo` scope. |
| `billing.budget` fails or wrong currency | `infra/terraform/bootstrap/budget.tf` assumes `EUR` | Verify billing account currency or update `currency_code` in `budget.tf`. |
| `make gcloud-login` sets the wrong GCP project | `Makefile` `gcloud-login` targets `forseti-505116` by default | Run `gcloud config set project <PROJECT_ID>` + `gcloud auth login --update-adc --no-launch-browser` directly, or update `Makefile`. |
| `tests/test_settings.py` fails locally under `make test` | `Makefile` `test` loads local .env via `--env-from-file`, overriding `EDGAR_USER_AGENT` or `VERTEX_AI_LOCATION` | Update `app/settings.py` and `tests/test_settings.py` to match your fork defaults, or test against `.env.example` defaults locally. |
| First `infra.yml` `apply` or auto-triggered `deploy.yml` fails on `forseti-api` / `forseti-daily-refresh` | `forseti-alpha-vantage-api-key` shell (`secrets.tf`) has no enabled version for `version = "latest"` (`run_api.tf`, `run_jobs.tf`) | Add a version via `gcloud secrets versions add forseti-alpha-vantage-api-key --data-file=- --project=<PROJECT_ID>`, re-run `infra.yml` (`workflow_dispatch`, `operation=apply`), then run `deploy.yml`. |
| `deploy.yml` `deployment-gate` sets `should_deploy=false` | `Build-n-test` (`.github/workflows/test.yml`) has not succeeded on `main` yet | Wait for `Build-n-test` on `main` to succeed, then manually run `gh workflow run deploy.yml --ref main`. |
| `infra.yml` `apply` blocked waiting in `terraform-main` | `cancel-in-progress: false` holds lock on an older pending `gcp-infra` run | Approve, reject, or cancel the older superseded run in GitHub Actions first. |
| Automated `cloud-scorecard.yml` fails in `Publish the scorecard` | Hardcoded `issue_number="121"` does not exist in your fork | Update `121` in `.github/workflows/cloud-scorecard.yml` to your open tracking issue number or `""`. |
| Docker Compose fails with ADC directory error | `$HOME/.config/gcloud/application_default_credentials.json` missing before `docker compose` created a directory | Remove the empty directory, run `make gcloud-login`, verify ADC is a regular file, and recreate containers. |
| `gcp5.freshness` / `gcp5.universe-coverage` pending or failing | Initial `forseti-daily-refresh` has not run yet | Execute `gcloud run jobs execute forseti-daily-refresh --region <REGION> --project <PROJECT_ID> --args="--force" --wait`. |

---

## 6. Rollback, Emergency Stop & Teardown (`docs/runbook.md`, `docs/gcp-access.md`)

- **Disable CI WIF federation immediately (owner)**:
  ```bash
  gcloud iam workload-identity-pools providers update-oidc github \
    --workload-identity-pool=github --location=global \
    --project=<PROJECT_ID> --disabled
  ```
- **Cloud Run traffic rollback (owner)**:
  ```bash
  gcloud run revisions list --service forseti-api --region <REGION> --project <PROJECT_ID>
  gcloud run services update-traffic forseti-api --region <REGION> --project <PROJECT_ID> --to-revisions=<REVISION>=100
  ```
- **Agent kill switch**: Prefer opening a PR changing `agent_modes` in
  `infra/terraform/main/variables.tf` (`off`, `shadow`, or `enforced`). Emergency
  owner override: `gcloud run services update forseti-api --region <REGION> --project <PROJECT_ID> --update-env-vars CRITIC_MODE=shadow`
  (or `PIPELINE_MODE=linear`), followed by a matching PR so nightly drift stays green.
- **Teardown**: Cloud SQL `forseti-pg` (`infra/terraform/main/sql.tf`) and state
  bucket `<PROJECT_ID>-tfstate` (`infra/terraform/bootstrap/state.tf`) enable
  deletion protection. Destroy stateless workloads first if needed, and only
  disable `deletion_protection` deliberately when decommissioning the database.
