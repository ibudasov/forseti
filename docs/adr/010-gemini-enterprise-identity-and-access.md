# ADR 010 — Gemini Enterprise identity, licensing, and access-control architecture

**Status:** Accepted (pre-flight architecture record for Epic #275 / M1–M6)  
**Date:** 2026-12-05

## Context

Forseti currently serves a single-owner private equity research API (`forseti-api` on Cloud Run in `europe-west4`) backed by zonal Cloud SQL (`pgvector`, [ADR 001](001-pgvector-first.md)), a deterministic rules and risk engine ([ADR 002](002-rag-never-touches-risk-math.md), [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md)–[009](009-decision-synthesizer-contract.md)), and a conversational Google ADK agent (`forseti-conversational-agent`) deployed on Vertex AI Agent Engine in `europe-west4`.

Epic #275 integrates Forseti with **Gemini Enterprise** (Discovery Engine) for governed enterprise assistant discovery, access control, reproducible CI/CD registration, cross-boundary audit correlation, scorecard verification, and operational documentation. Before implementing infrastructure (`M2`), registration (`M3`), audit linkage (`M4`), scorecard checks (`M5`), and governance docs (`M6`), a read-only pre-flight inspection of `forseti-505116`, `infra/terraform/`, and `hashicorp/google` `8.9.0` (`>= 8.0, < 9.0`) identified five architectural and external-prerequisite decisions that must be resolved explicitly:

1. **Tenant, SKU/licensing, and `€30/month` budget fit:**
   - Verified read-only project state: `forseti-505116` is `ACTIVE` with **no GCP Organization parent** (standalone consumer GCP project without Google Workspace or Cloud Identity).
   - `discoveryengine.googleapis.com` is currently **disabled** on `forseti-505116` (pending owner `make tf-bootstrap`), whereas `aiplatform.googleapis.com` is enabled and `forseti-conversational-agent` is `ACTIVE` on Vertex AI Agent Engine in `europe-west4`.
   - `infra/terraform/bootstrap/budget.tf` sets an alert budget of `monthly_budget_eur = 30` (actual baseline is `~€7.60/month`, Nov 2026 MTD). Standalone Gemini Enterprise seat SKUs (`Business` ~$21/user/month, `Standard` ~$30/user/month, `Plus` ~$50/user/month) consume or exceed the entire `€30/month` budget on a single seat and require a Google Workspace or Cloud Identity tenant.
2. **Terraform provider coverage vs. Discovery Engine REST API:**
   - `hashicorp/google` `8.9.0` supports `google_discovery_engine_data_store`, `google_discovery_engine_search_engine`, `google_discovery_engine_search_engine_iam_member`, `google_vertex_ai_reasoning_engine_iam_member`, and `google_project_iam_audit_config` (restricted to `infra/terraform/bootstrap/` by `scripts/check_terraform_policy.py`).
   - Discovery Engine auto-provisions `default_assistant` when a search engine is created (declaring `google_discovery_engine_assistant.default` without pre-import fails `terraform apply` with `AlreadyExists`), and `google_discovery_engine_acl_config` requires a Cloud Identity/Workspace/Workforce Pool `idp_config` that `forseti-505116` does not have.
   - `hashicorp/google` `8.9.0` has **no resource** to register or link an ADK Reasoning Engine into a Gemini Enterprise assistant (`assistants/default_assistant/agents`).
3. **Identity delegation and privilege boundaries:**
   - Whether Gemini Enterprise end-user identities should be delegated to `forseti-api` or remain strictly behind the non-delegated `forseti-conversational-agent` service account.
4. **Scope boundaries:**
   - Whether single-region zonal Cloud SQL, `pgvector`, coded ADK agents, MCP, or commercial Agent Marketplace publishing are changed by this epic.
5. **Audit-linkage and privacy/redaction contract:**
   - How enterprise user requests through Gemini Enterprise and Agent Engine are correlated with `AgentRun` rows in Postgres without leaking PII, credentials, or prompt/response content.

## Decision

### 1. Tenant, SKU/Licensing, and `€30/month` Budget Gate

- **Keep `monthly_budget_eur = 30` unchanged** in `infra/terraform/bootstrap/budget.tf` during M1–M6. Do not silently raise the budget or provision billable enterprise seats without explicit owner approval.
- **Document the Google Workspace / Cloud Identity tenant and seat-SKU cost as an explicit owner-gated external blocker** (see [External blockers & owner actions](#external-blockers--owner-actions)).
- **Gate live Discovery Engine provisioning and registration behind opt-in switches:**
  - `infra/terraform/main/` introduces `var.gemini_enterprise_enabled` with **`default = false`**. When `false`, zero billable Discovery Engine resources are created and existing `infra.yml` plans/applies remain unaffected.
  - `.github/workflows/deploy.yml` gates the live `register-gemini-enterprise` job on `vars.GEMINI_ENTERPRISE_ENGINE_ID != ''`, keeping `Deploy` on `main` green while ready for single-flag activation once the owner provisions a Cloud Identity / Workspace Org and approves the SKU cost.

### 2. Hybrid Registration Mechanism (Terraform + `v1alpha` REST Script)

Forseti splits declarative infrastructure from assistant-agent registration across two complementary layers:

- **Terraform (`infra/terraform/bootstrap/` and `infra/terraform/main/`):**
  - `bootstrap/apis.tf`: enables `discoveryengine.googleapis.com`.
  - `bootstrap/audit.tf`: configures `google_project_iam_audit_config` for `discoveryengine.googleapis.com` and `aiplatform.googleapis.com` (`ADMIN_READ`, `DATA_READ`, `DATA_WRITE`).
  - `bootstrap/identities.json`: defines least-privilege Discovery Engine roles for CI and verification identities (`forseti-tf-plan`, `forseti-tf-apply`, `forseti-deployer`, `forseti-verifier`) while preserving `forseti-conversational-agent` unchanged.
  - `main/gemini_enterprise.tf` (gated by `var.gemini_enterprise_enabled`): declares `google_discovery_engine_data_store.forseti_placeholder` (`NO_CONTENT`, `SOLUTION_TYPE_SEARCH`), `google_discovery_engine_search_engine.forseti` (`APP_TYPE_INTRANET`, `SEARCH_TIER_ENTERPRISE`, `SEARCH_ADD_ON_LLM`), `google_discovery_engine_search_engine_iam_member` bindings, and `google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent`. `google_discovery_engine_assistant.default` and `google_discovery_engine_acl_config` are intentionally omitted.
- **Idempotent CI registration script (`scripts/register_gemini_enterprise.py` in `.github/workflows/deploy.yml`):**
  - Uses Python stdlib only (no new PyPI dependencies) to call the regional `discoveryengine.googleapis.com/v1alpha` endpoint (`https://{prefix}discoveryengine.googleapis.com/v1alpha`, where `eu -> "eu-"`, `us -> "us-"`, `global -> ""`).
  - Verifies `assistants/default_assistant` exists, reconciles `projects/{project}/locations/{location}/collections/default_collection/engines/{engine_id}/assistants/default_assistant/agents` via `GET` + `POST ?agentId=...` or `PATCH` linking `adkAgentDefinition.provisionedReasoningEngine.reasoningEngine` to the active `forseti-conversational-agent` Reasoning Engine, and performs read-only `:getIamPolicy` verification (never calling `:setIamPolicy`).
- **Location bridging (`eu` -> `europe-west4`):**
  - Discovery Engine operates only in multi-regions (`eu`, `us`, `global`). Forseti defaults `gemini_enterprise_location` to `"eu"` (with `"global"` supported as fallback) to preserve EU data residency while bridging cross-location to the existing Vertex AI Agent Engine Reasoning Engine in `europe-west4` (`projects/{project}/locations/europe-west4/reasoningEngines/{id}`).

### 3. Identity, Non-Delegation, and Access Control

- **Non-delegated service-to-service invocation (`forseti-conversational-agent` -> `forseti-api`):**
  - Preserve `FORSETI_API_AUTH_MODE=gcp_id_token` using the `forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com` service account with `roles/run.invoker` on `forseti-api`.
  - Per-user OAuth token delegation from Gemini Enterprise to Cloud Run is **rejected**: `forseti-api` has no per-user ACLs, and [ADR 002](002-rag-never-touches-risk-math.md), [ADR 005](005-deterministic-sequential-spine-instead-of-llm-routed-agent-transfer.md), and [ADR 008](008-agent-authority.md) require all Cloud SQL reads, deterministic rules, risk math, and specialist/critic execution to stay strictly bounded behind the private API contract.
- **Zero lateral data access for the conversational runtime:**
  - `forseti-conversational-agent` retains its exact `project_roles` (`aiplatform.user`, `cloudtrace.agent`, `logging.logWriter`) and resource grants (`run.invoker` on `forseti-api`, `storage.objectViewer` on `forseti-505116-agent-engine-staging`), with **zero** Cloud SQL, Secret Manager, Discovery Engine, or raw `forseti-505116-artifacts` grants.
- **Discovery Engine -> Agent Engine trust:**
  - The Google-managed Discovery Engine service agent (`service-<PROJECT_NUMBER_REDACTED>@gcp-sa-discoveryengine.iam.gserviceaccount.com`) is granted `roles/aiplatform.user` scoped exclusively to the Reasoning Engine resource via `google_vertex_ai_reasoning_engine_iam_member`.
- **End-user access restriction (zero public principals):**
  - Gemini Enterprise discovery and invocation (`roles/discoveryengine.agentspaceUser`) are restricted solely to `user:<owner_email>` (injected from sensitive `var.owner_email` / masked `OWNER_EMAIL`) and an optional dedicated Google group (`group:<authorized_group>`).
  - `allUsers`, `allAuthenticatedUsers`, and `domain:*` are strictly prohibited across Terraform, `identities.json`, `scripts/register_gemini_enterprise.py`, and cloud scorecard checks.
- **CI and verifier separation of duties (`identities.json`):**
  - `forseti-tf-plan`: adds `discoveryengine.viewer` (read-only plan/drift).
  - `forseti-tf-apply`: adds `discoveryengine.admin` and `aiplatform.admin` (workload resource and IAM member management in `main/`).
  - `forseti-deployer`: adds `discoveryengine.editor` (registers/updates assistant agents via `v1alpha`, cannot mutate engine IAM policies).
  - `forseti-verifier`: adds `discoveryengine.viewer` and `serviceusage.serviceUsageViewer` (read-only scorecard checks; remains non-mutating).

### 4. Explicit Scope Boundaries

- **Single-region zonal Cloud SQL unchanged:** `forseti_pg` (`db-f1-micro` in `europe-west4`) remains unchanged (no Cloud SQL HA, PITR, or multi-region failover).
- **`pgvector` unchanged ([ADR 001](001-pgvector-first.md)):** Postgres `pgvector` remains the sole vector store; no migration to Vertex AI Vector Search or Discovery Engine chunk indexing.
- **Managed Agents deferred ([ADR 004](004-managed-agents-evaluation.md)):** Coded Google ADK agents remain the runtime; Managed Agents in the Gemini API remain out of scope.
- **MCP out of scope:** No Model Context Protocol server or client exposure is introduced.
- **Agent Marketplace docs-only:** Commercial publishing, billing, and external distribution via Google Cloud Agent Marketplace are documented only in M6 (`docs/gemini-enterprise.md`) with zero live Marketplace resources or billing hooks.

### 5. Audit-Linkage and Redaction Contract

End-to-end auditability across Gemini Enterprise, Agent Engine, and Cloud Run combines three layers without exposing PII or secrets:

1. **Private GCP Cloud Audit Logs (`infra/terraform/bootstrap/audit.tf`):**
   - `Admin Activity` (always on) plus explicit `Data Access` (`ADMIN_READ`, `DATA_READ`, `DATA_WRITE`) via `google_project_iam_audit_config` for `discoveryengine.googleapis.com` and `aiplatform.googleapis.com` record the authenticated GCP caller, operation, and timestamp inside private project audit logs only.
2. **Cloud Trace & structured Cloud Logging:**
   - Request and `forseti.analysis` spans carry `trace_id`, `forseti.session_id`, `forseti.caller_channel`, and `forseti.actor_ref`; `analysis_completed` JSON logs emit matching `session_id`, `caller_channel`, and `actor_ref` fields for Cloud Monitoring metrics and alert correlation.
3. **`AgentRun` persistence (`app/db/models.py`, `GET /runs/{run_id}`):**
   - Expand-only migration adds nullable, indexed `session_id` (`String(128)`), `caller_channel` (`String(64)`), and `actor_ref` (`String(128)`) columns to `agent_runs` and `AnalysisTrace`.
   - `conversational_agent/headers.py` propagates validated `X-Forseti-Session-Id`, `X-Forseti-Caller-Channel` (lowercase slug allowlist, e.g. `adk_agent_engine` / `gemini_enterprise`), and `X-Forseti-Actor-Ref`.
4. **Strict privacy and redaction invariant:**
   - Raw email addresses, JWTs, OAuth/ID tokens, API keys, and prompt/response payloads **never** appear in `X-Forseti-*` headers, `AgentRun` rows, Cloud Trace spans (`ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`, `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`), or public `/verify` scorecard output.
   - `conversational_agent/headers.py` hashes raw user identifiers into an opaque pseudonymous reference (`actor_<24-hex>`, derived from SHA-256) before emitting `X-Forseti-Actor-Ref`, and server-side header validation rejects `@`, whitespace, control characters, JWTs, and secret-like values.

## Consequences

- **Safe incremental delivery:** M2–M5 can be implemented, tested offline in Docker Compose, and merged to `main` without breaking CI/CD, creating unexpected charges, or mutating live IAM.
- **Unchanged trust & risk boundaries:** All deterministic rules, risk sizing, `pgvector` retrieval, and downgrade-only specialist/critic policies remain encapsulated inside private `forseti-api`.
- **Two-part operational surface:** Assistant registration lives in a CI REST step (`scripts/register_gemini_enterprise.py`) rather than Terraform until `hashicorp/google` adds native assistant-agent support.
- **Clear audit trail with privacy preserved:** Operators can trace an alert or `AgentRun` (`run_id` -> `trace_id` -> `session_id` / `caller_channel` / opaque `actor_ref` -> private GCP Cloud Audit Logs) without storing raw user PII in application tables or public telemetry.

## Rejected alternatives

### 1. Delegate per-user Gemini Enterprise OAuth tokens directly to `forseti-api`

Rejected because `forseti-api` enforces service-level `roles/run.invoker` without per-user database ACLs, and delegating end-user credentials across the deterministic risk/DB boundary weakens the isolation established in [ADR 002](002-rag-never-touches-risk-math.md) and [ADR 008](008-agent-authority.md).

### 2. Enable Gemini Enterprise unconditionally in Terraform and raise `monthly_budget_eur` automatically

Rejected because `forseti-505116` currently lacks a GCP Organization / Google Workspace / Cloud Identity tenant, and even a single Gemini Enterprise seat SKU (`~$21–$50/user/month`) consumes or exceeds the owner's `€30/month` budget (`~€7.60/month` current baseline).

### 3. Wait for native Terraform support or manage assistant registration manually in Cloud Console

Rejected because `hashicorp/google` `8.9.0` lacks an assistant-agent resource, while manual Cloud Console registration violates the repository's reproducibility invariant (`exit.reproducible`). An idempotent `v1alpha` REST script driven by `deploy.yml` keeps registration declarative and verifiable.

### 4. Store raw user emails in `AgentRun` or Cloud Trace spans for audit correlation

Rejected because `AgentRun` is exposed via `GET /runs/{run_id}` and trace/log fields may be inspected during diagnostics; raw emails or tokens in application tables or spans risk PII/credential leakage. An opaque `actor_<24-hex>` hash combined with private GCP Cloud Audit Logs satisfies audit correlation safely.

## External blockers & owner actions

Live Gemini Enterprise activation on `forseti-505116` is gated on the following owner actions (never executed autonomously by coding agents):

1. **Tenant prerequisite:** Provision a Google Workspace or Cloud Identity tenant and attach `forseti-505116` to a GCP Organization parent (currently absent).
2. **SKU & budget approval:** Select a Gemini Enterprise seat tier (`Business` / `Standard` / `Plus`) and explicitly update `monthly_budget_eur` in `infra/terraform/bootstrap/budget.tf` if the selected seat cost exceeds `€30/month`.
3. **Owner bootstrap apply:** After M2 merges, run `make tf-bootstrap` locally as owner to enable `discoveryengine.googleapis.com`, apply `bootstrap/audit.tf`, and update WIF/IAM grants from `identities.json`.
4. **Activation configuration:** When ready to provision live resources, set `gemini_enterprise_enabled = true` (and `agent_engine_resource_name`) for the `gcp-infra` apply, and set repository variable `GEMINI_ENTERPRISE_ENGINE_ID` (and optional `GEMINI_ENTERPRISE_LOCATION`, default `eu`) for `.github/workflows/deploy.yml`.
