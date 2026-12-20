# Gemini Enterprise Governance, Operations, & Marketplace Path

Forseti integrates with **Gemini Enterprise** (Google Cloud Discovery Engine) as a governed enterprise conversational surface on top of the Vertex AI Agent Engine runtime (`forseti-conversational-agent` in `europe-west4`) and the private Cloud Run API (`forseti-api`).

This document defines the enforced access-control and data-scope model, summarizes the identity and delegation policy from [ADR 010](adr/010-gemini-enterprise-identity-and-access.md), walks operators through end-to-end audit correlation, documents the six Cloud Scorecard checks and owner-gated external pre-flight prerequisites, and outlines the **future (unimplemented)** commercial path for Google Cloud Agent Marketplace.

---

## 1. Access-control and data-scope model

### Who can discover and invoke the agent

- **Authorized principals only:** Discovery and invocation on the Gemini Enterprise search engine (`google_discovery_engine_search_engine.forseti`) are granted exclusively via `roles/discoveryengine.agentspaceUser`:
  - Owner principal (`google_discovery_engine_search_engine_iam_member.owner`): `user:<owner_email>` (sourced from sensitive `var.owner_email`).
  - Optional dedicated group (`google_discovery_engine_search_engine_iam_member.authorized_group`): `group:<authorized_group>` (when `var.gemini_enterprise_authorized_group` is non-empty).
- **Zero public or domain-wide access:** `allUsers`, `allAuthenticatedUsers`, and `domain:*` are strictly prohibited across Terraform (`infra/terraform/main/variables.tf`, `infra/terraform/main/gemini_enterprise.tf`), `infra/terraform/bootstrap/identities.json`, `scripts/register_gemini_enterprise.py`, and Cloud Scorecard checks (`scripts/cloud_scorecard/gemini_enterprise.py`).
- **Placeholder context store (`NO_CONTENT`):** `google_discovery_engine_data_store.forseti_placeholder` is provisioned with `content_config = "NO_CONTENT"` and `SOLUTION_TYPE_SEARCH`. Enterprise document indexing and `pgvector` evidence retrieval remain inside private `forseti-api` and Cloud SQL ([ADR 001](adr/001-pgvector-first.md)).

### Private API boundary and zero lateral data access

- **Private HTTPS ID-token boundary:** The conversational agent (`forseti-conversational-agent` on Vertex AI Agent Engine) interacts with Forseti **only** over HTTPS against the private `forseti-api` Cloud Run endpoint (`FORSETI_API_AUTH_MODE=gcp_id_token`, `roles/run.invoker`), using the OpenAPI-derived toolset (`analyze_ticker`, `get_ticker`, `get_ticker_evidence`, `get_run`, `run_screening`, `list_universe`).
- **Zero direct backend access:** `forseti-conversational-agent` holds **zero** Cloud SQL, Secret Manager, Discovery Engine, or raw `forseti-505116-artifacts` bucket grants (only `aiplatform.user`, `cloudtrace.agent`, `logging.logWriter`, `run.invoker` on `forseti-api`, and `storage.objectViewer` on `forseti-505116-agent-engine-staging`).
- **Deterministic & downgrade-only invariants preserved:**
  - Per [ADR 002](adr/002-rag-never-touches-risk-math.md), all entry/stop-loss/take-profit/position-size math stays deterministic inside `forseti-api`; neither Gemini Enterprise nor the conversational ADK layer can modify risk numbers.
  - Per [ADR 005](adr/005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)–[ADR 009](adr/009-decision-synthesizer-contract.md), specialist agents and the Critic remain strictly sequential and downgrade-only inside `forseti-api`.

---

## 2. Agent identity and delegation policy

Per [ADR 010](adr/010-gemini-enterprise-identity-and-access.md), Forseti enforces a strict non-delegated trust chain across three distinct identity boundaries:

| Hop | Caller identity | Target resource | Mechanism & role | Delegation |
|---|---|---|---|---|
| 1. Enterprise user → Gemini Enterprise | `user:<owner_email>` or `group:<authorized_group>` | Discovery Engine (`forseti-enterprise`, multi-region `eu` / `us` / `global`) | `roles/discoveryengine.agentspaceUser` | Authenticated at Gemini Enterprise surface |
| 2. Gemini Enterprise → Agent Engine | `service-<PROJECT_NUMBER_REDACTED>@gcp-sa-discoveryengine.iam.gserviceaccount.com` | Vertex AI Reasoning Engine (`europe-west4`, `forseti-conversational-agent`) | `roles/aiplatform.user` via `google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent` | Google-managed service agent (cross-location `eu` → `europe-west4` bridge) |
| 3. Agent Engine → `forseti-api` | `forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com` | Cloud Run `forseti-api` (`europe-west4`) | `FORSETI_API_AUTH_MODE=gcp_id_token`, `roles/run.invoker` | **Non-delegated** service-account ID token; no end-user OAuth token forwarding |

### Why per-user OAuth delegation to `forseti-api` is rejected

`forseti-api` uses service-level `roles/run.invoker` IAM and does not implement per-user Postgres ACLs. Forwarding end-user OAuth tokens across Cloud Run would violate the single private API contract and risk bypassing the deterministic/downgrade-only boundaries of [ADR 002](adr/002-rag-never-touches-risk-math.md) and [ADR 008](adr/008-agent-authority.md). End-user attribution for audit and troubleshooting is handled instead through pseudonymous correlation headers and private Cloud Audit Logs.

### Separation of duties for CI and verification

As defined in `infra/terraform/bootstrap/identities.json` (see [`docs/gcp-access.md`](gcp-access.md)):

- `forseti-tf-plan`: `discoveryengine.viewer` (read-only plan and drift checks).
- `forseti-tf-apply`: `discoveryengine.admin`, `aiplatform.admin` (creates gated Discovery Engine resources and IAM member bindings in `infra/terraform/main/`).
- `forseti-deployer`: `discoveryengine.editor` (runs `scripts/register_gemini_enterprise.py` in `.github/workflows/deploy.yml` to reconcile `assistants/default_assistant/agents` via `v1alpha` REST and verify `:getIamPolicy` read-only; cannot call `:setIamPolicy`).
- `forseti-verifier`: `discoveryengine.viewer`, `serviceusage.serviceUsageViewer` (read-only Cloud Scorecard checks in `.github/workflows/cloud-scorecard.yml`).

---

## 3. Audit and observability walkthrough

End-to-end auditability connects an enterprise user's prompt in Gemini Enterprise to the persisted `AgentRun` record in Postgres without storing raw PII, credentials, or prompt/response bodies in spans, application logs, or public scorecards.

### Privacy and content-capture invariants

- **No message content in spans:** `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` and `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT` remain enforced on the runtime.
- **No raw PII or tokens in correlation headers:** `conversational_agent/headers.py` derives `X-Forseti-Actor-Ref` via `derive_opaque_actor_ref` (`actor_<24-hex>`, truncated SHA-256 of the caller's session/user identifier) and rejects secret/JWT-like values. Server-side `SessionContextMiddleware` (`app/observability/tracing.py`) rejects `@`, whitespace, control characters, JWTs, and token/secret patterns on `X-Forseti-Session-Id`, `X-Forseti-Caller-Channel`, and `X-Forseti-Actor-Ref`.

### Step-by-step operator trace walkthrough

1. **Private GCP Cloud Audit Logs (who called Gemini Enterprise and when):**
   - `infra/terraform/bootstrap/audit.tf` enables `ADMIN_READ`, `DATA_READ`, and `DATA_WRITE` Data Access audit logs (alongside always-on Admin Activity logs) for `discoveryengine.googleapis.com` and `aiplatform.googleapis.com`.
   - Operators with private project log access inspect `cloudaudit.googleapis.com/data_access` or `activity` for `protoPayload.serviceName="discoveryengine.googleapis.com"` to verify the authenticated caller principal and timestamp inside GCP. Never publish raw audit logs publicly.
2. **Cloud Trace and structured Cloud Logging (`analysis_completed`):**
   - `conversational_agent/headers.py` injects W3C `traceparent`/`tracestate`, `X-Cloud-Trace-Context`, `X-Forseti-Session-Id`, `X-Forseti-Caller-Channel` (e.g., `adk_agent_engine` or configured `FORSETI_CALLER_CHANNEL` slug), and `X-Forseti-Actor-Ref` (`actor_<24-hex>`).
   - `SessionContextMiddleware` binds those values into `ContextVar`s and attaches `forseti.session_id`, `forseti.caller_channel`, and `forseti.actor_ref` onto the request and `forseti.analysis` spans.
   - `JsonFormatter` (`app/observability/logging.py`) emits `session_id`, `caller_channel`, `actor_ref`, `run_id`, and `logging.googleapis.com/trace` on the `analysis_completed` JSON log event.
   - See [`docs/runbook.md`](runbook.md#gemini-enterprise-operations) for redacted `gcloud logging read` triage commands and [`docs/observability.md`](observability.md) for metric/alert details.
3. **Persisted `AgentRun` (`GET /runs/{run_id}` and Postgres):**
   - `AgenticAnalysisWorkflow` (`agents/orchestration/workflow.py`) persists `trace_id`, `session_id`, `caller_channel`, and `actor_ref` on `agent_runs` (expand-only migration `0016_agent_run_session`).
   - Query `GET /runs/{run_id}` (or run the SQL check in [`docs/agent-trace.md`](agent-trace.md#sql-quick-check)) to link `run_id` ↔ `trace_id` ↔ `session_id` ↔ `caller_channel` ↔ `actor_ref`. Legacy rows created prior to migration `0016_agent_run_session` return `null` cleanly for these fields.

---

## 4. Cloud Scorecard checks and external pre-flight status

### Cloud Scorecard checks (`scripts/cloud_scorecard/gemini_enterprise.py`)

Six read-only, zero-cost (`Cost.FREE`) checks run in `.github/workflows/cloud-scorecard.yml` under group `Gemini Enterprise`, publish redacted results to `$GITHUB_STEP_SUMMARY`, and optionally post to `#121` (or the targeted open issue/PR):

| Check ID | What it verifies | Pre-activation state |
|---|---|---|
| `gemini-enterprise.api-enabled` | `discoveryengine.googleapis.com` is enabled on `forseti-505116` | `PENDING` until owner runs `make tf-bootstrap` |
| `gemini-enterprise.registration` | Engine exists in `GEMINI_ENTERPRISE_LOCATION` (default `eu`) and `assistants/default_assistant/agents` links active `forseti-conversational-agent` to its `europe-west4` Reasoning Engine | `PENDING` while `gemini_enterprise_enabled = false` |
| `gemini-enterprise.access-control` | Engine IAM policy (`:getIamPolicy`) has ≥ 1 authorized `user:`/`group:` principal in `agentspaceUser`/`user`/`viewer` and zero `allUsers`, `allAuthenticatedUsers`, `domain:*`, or non-managed `serviceAccount:` principals (reports counts only, zero raw emails) | `PENDING` until engine exists |
| `gemini-enterprise.privilege-boundary` | `forseti-conversational-agent` holds zero `discoveryengine.*`, `cloudsql.*`, `secretmanager.*`, `storage.*`, or `run.*` project roles in `identities.json` and live project IAM, and zero Secret Manager / `artifacts` bucket grants | `PASS` once project IAM is readable |
| `gemini-enterprise.observability` | Log-based metrics `forseti/gemini_enterprise_error_count` & `forseti/gemini_enterprise_session_count`, alert policy `Forseti Gemini Enterprise logged an error`, and `discoveryengine.googleapis.com` `auditConfigs` (`ADMIN_READ`, `DATA_READ`, `DATA_WRITE`) are all enabled | `FAIL` until `make tf-bootstrap` + `gcp-infra` apply |
| `gemini-enterprise.session-linkage` | Recent `analysis_completed` logs with non-empty `caller_channel` (last 7 days) carry Cloud Trace `trace` + `jsonPayload.session_id` (and match `GET /runs/{run_id}` when `SCORECARD_ID_TOKEN` is set) | `PENDING` until channel-tagged runs occur |

### Owner-gated external pre-flight prerequisites

Verified read-only state on `forseti-505116` leaves live Discovery Engine provisioning **opt-in** (`var.gemini_enterprise_enabled = false` in `infra/terraform/main/variables.tf`; `vars.GEMINI_ENTERPRISE_ENGINE_ID != ''` in `.github/workflows/deploy.yml`) until the owner resolves these external gates:

1. **GCP Organization / Cloud Identity / Google Workspace tenant:** `forseti-505116` is currently a standalone project with no GCP Organization parent and no Cloud Identity / Workspace tenant. Provisioning an Org/tenant is an owner-only administrative step outside repository CI.
2. **Gemini Enterprise seat SKU vs. `€30/month` budget (`infra/terraform/bootstrap/budget.tf`):** `budget.tf` sets `monthly_budget_eur = 30` (Nov 2026 MTD actual baseline: `~€7.60/month`). Standalone Gemini Enterprise seats (`Business` ~$21/user/mo, `Standard` ~$30/user/mo, `Plus` ~$50/user/mo) consume or exceed the entire `€30/month` budget alert threshold. Keep `monthly_budget_eur = 30` unless the owner explicitly approves a seat-SKU budget increase.
3. **Owner bootstrap apply (`make tf-bootstrap`):** Required locally by the owner to enable `discoveryengine.googleapis.com`, apply `infra/terraform/bootstrap/audit.tf`, and apply updated `identities.json` roles.
4. **Workload activation (`gcp-infra` + `deploy.yml`):** Once tenant/SKU/bootstrap are ready, set `gemini_enterprise_enabled = true` (and `agent_engine_resource_name`) for the `gcp-infra` Terraform apply, and configure repository variable `GEMINI_ENTERPRISE_ENGINE_ID` (and optional `GEMINI_ENTERPRISE_LOCATION`, default `eu`) for `.github/workflows/deploy.yml`.

---

## 5. Future Agent Marketplace commercial path (docs-only)

> **Status:** Documentation only. No live Google Cloud Agent Marketplace resources, billing hooks, or multi-tenant isolation mechanisms are implemented in Epic #275.

Publishing Forseti externally through **Google Cloud Agent Marketplace** is a commercial and architectural milestone distinct from single-owner/intranet Gemini Enterprise deployment:

### 5.1 Partner onboarding prerequisites

1. **Cloud Identity / Google Workspace Organization:** Attach the producer GCP project(s) to an Organization domain with verified business identity.
2. **Google Cloud Partner Advantage & Cloud Marketplace Producer Portal:** Enroll in Partner Advantage, complete Marketplace Producer onboarding (tax/payout profiles, Producer Portal access, and billing account linkage), and pass Google Cloud partner verification.
3. **Dedicated production vs. development projects:** Separate the single-owner `forseti-505116` development environment from a dedicated commercial producer project and customer-facing runtime project(s).

### 5.2 Listing, security, and compliance artifacts

- **Marketplace listing package:** Product overview, supported US-equity swing-trade research scope, architecture diagram, clear financial-research disclaimer ("decision-support research only, not personalized investment advice or autonomous brokerage execution"), and customer onboarding instructions.
- **Security & privacy review artifacts:**
  - Data-flow and non-delegation specification (no storage of customer prompts/responses in OTel spans; `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`, `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`).
  - Explicit **EU vs. US data residency** disclosure (Discovery Engine `eu` multi-region + `europe-west4` Cloud Run / Agent Engine / Cloud SQL, vs. US SEC EDGAR / Alpha Vantage upstream data fetches).
  - Terms of Service, Privacy Policy, Data Processing Addendum (DPA), and vulnerability disclosure / incident response SLA.

### 5.3 Pricing and metering alignment (`app/pricing/catalog.json`)

Forseti already tracks per-run token and character consumption against a versioned, pinned pricing catalog in `app/pricing/catalog.json` (`version: "2026-12-16"`, persisted on `agent_runs.pricing_version`, `agent_runs.cost_usd`, and `agent_runs.cost_breakdown`):

| Catalog model (`app/pricing/catalog.json`) | Unit | Input | Output | Cached input |
|---|---|---|---|---|
| `gemini-2.0-flash-001` | `per_million_tokens` | `$0.10` | `$0.40` | `$0.025` |
| `gemini-2.5-flash-lite` | `per_million_tokens` | `$0.10` | `$0.40` | `$0.01` |
| `gemini-2.5-flash` | `per_million_tokens` | `$0.30` | `$2.50` | `$0.075` |
| `gemini-2.5-pro` (`<= 200k` / `> 200k` long context) | `per_million_tokens` | `$1.25` / `$2.50` | `$10.00` / `$15.00` | `$0.31` / `$0.625` |
| `gemini-3.5-flash-lite` | `per_million_tokens` | `$0.30` | `$2.50` | `$0.03` |
| `gemini-3.8-flash` (EU regional intro) | `per_million_tokens` | `$0.825` | `$4.125` | `$0.0825` |
| `gemini-4-hydrogen` (EU multi-region) | `per_million_tokens` | `$1.65` | `$8.25` | `$0.0825` |
| `gemini-4-neon` (EU multi-region) | `per_million_tokens` | `$3.30` | `$16.50` | `$0.165` |
| `gemini-4-carbon` (EU multi-region) | `per_million_tokens` | `$4.40` | `$22.00` | `$0.22` |
| `text-embedding-004` | `per_million_characters` | `$0.025` | `$0.0` | `$0.0` |

Before commercial launch, map Marketplace billing dimensions to this metering foundation:

- **Tiered subscription / per-seat packaging** (covering base platform, scheduled market-data ingestion, and Gemini Enterprise integration overhead) plus **usage-based metering** (or included monthly run allowances) aligned with `agent_runs.cost_usd` and `cost_status = "priced"`.
- **Unpriced-run protection:** Existing `Forseti analysis has unpriced model usage` alerts prevent silent margin leakage when model IDs change; commercial billing must require `cost_status == "priced"` and emit Cloud Marketplace Service Control usage reports per tenant/subscription ID.

### 5.4 SLA, availability, and support terms

- **Current baseline limit:** `forseti_pg` currently runs on single-region zonal Cloud SQL `db-f1-micro` in `europe-west4` with **no HA, no PITR, and no multi-region failover**, and `forseti-api` scales to zero (`min_instances = 0`, cold starts on idle).
- **Commercial SLA prerequisites:**
  - Upgrade Cloud SQL to regional High Availability (`REGIONAL`), enable Point-in-Time Recovery (PITR), and configure automated cross-region backup retention.
  - Set `min_instances >= 1` on `forseti-api` (or configure warm concurrency) to eliminate cold-start latency spikes.
  - Publish tiered support hours, incident response targets (P1–P4), maintenance windows around `XNYS` market hours, and an external status page.

### 5.5 Multi-tenant isolation gaps to close before commercial launch

The current codebase assumes a **single-owner** tenant:

1. **Tenant-scoped database schema and authorization:** `security`, `recommendation`, `agent_runs`, `agent_run_steps`, and `document_chunk` have no `tenant_id` column, row-level security (RLS), or per-tenant ACLs in `forseti-api`. Commercial multi-tenancy requires either tenant-scoped RLS + authenticated tenant claims (`tenant_id` bound from Marketplace entitlement/identity) or dedicated per-customer VPC/DB deployments.
2. **Per-tenant quota, rate limiting, and cost caps:** `daily_llm_cost_threshold_usd` is currently a single global project threshold. Multi-tenant operation requires per-tenant rate limits, token/run budgets, and usage attribution by `tenant_id` alongside `actor_ref`.
3. **Custom portfolio / risk-profile isolation:** `AnalyzeRequest` accepts per-request `account_size_eur`, `risk_percentage`, and `max_position_size_eur`, but shared screening/watchlist outputs and RAG corpora must isolate any customer-uploaded notes or proprietary documents from the shared SEC/public market corpus.
4. **Tenant-scoped audit & incident isolation:** Private audit logs, Cloud Trace filters, and `/runs/{run_id}` lookups must enforce strict tenant authorization so one customer can never read another customer's `run_id` or trace metadata.
