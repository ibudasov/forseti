# Forseti on GCP: architecture

Project `forseti-505116`, region `europe-west4`. Everything is private: the API
has no public invoker, identities use short-lived credentials, and all
infrastructure is Terraform applied through reviewed pipelines.

## Runtime & Observability Topology

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph CALLERS["Callers & Conversational Layer"]
        direction TB
        Owner(["<b>Owner / Verifier / Ops</b><br/>Direct CLI · Scorecard · Ops"])
        AuthorizedUser(["<b>Authorized User / Group</b><br/>Enterprise Identity"])
        GeminiEnt("<b>Gemini Enterprise</b><br/>Discovery Engine (eu)")
        AgentEngine("<b>Vertex AI Agent Engine</b><br/>forseti-conversational-agent")
        AuthorizedUser -->|"agentspaceUser"| GeminiEnt
        GeminiEnt -->|"aiplatform.user"| AgentEngine
    end

    subgraph RUNTIME["Private Runtime · Cloud Run"]
        direction TB
        API("<b>forseti-api</b><br/>Cloud Run Service")
    end

    subgraph DATA["Data & Models"]
        direction TB
        SQL[("<b>Cloud SQL</b><br/>Postgres 15 + pgvector")]
        Vertex("<b>Vertex AI Gemini</b><br/>Models & Embeddings")
    end

    subgraph OBS["Observability & Alerting"]
        direction TB
        Trace("<b>Cloud Trace / Logging</b><br/>Distributed Traces")
        AuditLogs("<b>Cloud Audit Logs</b><br/>Discovery Engine Audit")
        Logs("<b>Log-based Metrics</b><br/>Latency · Cost · Errors")
        Monitoring("<b>Cloud Monitoring</b><br/>Dashboard + Alerts")
        AuditLogs --> Logs
        Logs --> Monitoring
    end

    Owner -->|"ID token"| API
    AgentEngine -->|"ID token"| API

    API --> SQL
    API --> Vertex
    API --> Trace
    API --> Logs

    GeminiEnt -.-> AuditLogs
    AgentEngine -.-> Trace
    AgentEngine -.-> Logs

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class Owner,AuthorizedUser,Trace,AuditLogs,Logs,Monitoring slate
    class GeminiEnt,API blue
    class AgentEngine,Vertex purple
    class SQL green

    style CALLERS fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style RUNTIME fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style DATA    fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style OBS     fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## Jobs, Secrets & CI/CD Topology

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph TRIGGERS["Triggers, Secrets & CI/CD"]
        direction TB
        Scheduler(["<b>Cloud Scheduler</b><br/>Daily Refresh Trigger"])
        Secrets("<b>Secret Manager</b><br/>DB URLs · API Keys")
        Deploy(["<b>GitHub Actions</b><br/>deploy · infra · cloud-scorecard · ops"])
    end

    subgraph JOBS["Cloud Run Jobs"]
        direction TB
        Refresh("<b>forseti-daily-refresh</b><br/>Market Data + RAG Ingest")
        Trust("<b>forseti-trust-check</b><br/>Coverage & Trust Audit")
        Housekeeping("<b>forseti-housekeeping</b><br/>Migrations & DB Roles")
    end

    subgraph TARGETS["Storage, Models & Services"]
        direction TB
        GCS[("<b>GCS Artifacts Bucket</b><br/>Raw Docs & Reports")]
        Vertex2("<b>Vertex AI Gemini</b><br/>Embeddings & Judges")
        SQL2[("<b>Cloud SQL</b><br/>Postgres 15 + pgvector")]
        API2("<b>forseti-api</b><br/>Cloud Run Service")
        StagingGCS[("<b>GCS Staging Bucket</b><br/>Agent Engine Bundles")]
        GeminiEnt2("<b>Gemini Enterprise</b><br/>Discovery Engine (eu)")
    end

    Scheduler -.->|"GCP-5"| Refresh
    Secrets --> Housekeeping
    Secrets --> API2

    Refresh --> SQL2
    Trust --> GCS
    Trust --> Vertex2
    Trust --> SQL2
    Housekeeping -->|"migrations"| SQL2

    Deploy -->|"OIDC federation"| API2
    Deploy -->|"staging bundle"| StagingGCS
    Deploy -->|"v1alpha registration"| GeminiEnt2

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class Scheduler,Deploy,Secrets slate
    class Refresh,Trust,Housekeeping,API2,GeminiEnt2 blue
    class Vertex2 purple
    class GCS,SQL2,StagingGCS green

    style TRIGGERS fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style JOBS     fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style TARGETS  fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## Components and reasoning

| Component | Choice | Why |
|---|---|---|
| API | Cloud Run service `forseti-api`, 1 vCPU / 1 GiB, 0–2 instances, concurrency 4 | Scale-to-zero keeps cost near nothing for a single-user system. The deterministic spine (ADR 005) and Cloud SQL boundary stay in Cloud Run, while the conversational ADK agent runs separately on Vertex AI Agent Engine and calls `forseti-api` over ID-token-authenticated HTTPS. |
| Conversational Agent | Vertex AI Agent Engine (`europe-west4`) as `forseti-conversational-agent` | Hosts the managed ADK conversational session loop using only the private `forseti-api` contract, with zero direct access to Cloud SQL, Secret Manager, or raw artifacts. |
| Gemini Enterprise | Discovery Engine (`eu` multi-region, gated by `var.gemini_enterprise_enabled`) + `v1alpha` REST registration | Exposes `forseti-conversational-agent` in an enterprise assistant catalogue with `NO_CONTENT` placeholder context store, `roles/discoveryengine.agentspaceUser` restricted to `user:<owner_email>` / optional `group:<authorized_group>`, cross-location bridging (`eu` → `europe-west4`), and non-delegated `forseti-api` access ([ADR 010](adr/010-gemini-enterprise-identity-and-access.md), [`docs/gemini-enterprise.md`](gemini-enterprise.md)). |
| Database | Cloud SQL Postgres 15, `db-f1-micro`, zonal | Cheapest tier that supports pgvector (ADR 001). Data is reproducible from ingestion, so HA is not worth its cost yet. |
| Jobs | Cloud Run jobs `forseti-housekeeping`, `forseti-trust-check`, `forseti-release-eval`, and `forseti-daily-refresh` | Same image as the API; `forseti-daily-refresh` runs daily after the post-close schedule (gen2, 2 GiB, 3600s, 1 retry; non-trading days only log a heartbeat) and archives raw inputs to GCS; `forseti-release-eval` runs on-demand system LLM judges (`scripts.cloud_system_judges`) against recent Cloud SQL runs when executed with `CONFIRM_COST=yes`. |
| Models | Vertex AI Gemini through the `forseti-api`/`forseti-jobs` identities | No API keys; billed to the project. |
| Observability | Logging, Trace, log-based metrics, dashboard, alerts | See `docs/observability.md`. |

## Request flow

1. Caller sends `POST /analyze` with an ID token; Cloud Run checks `run.invoker`.
2. The API reads market, fundamental and RAG data from Cloud SQL and runs the
   deterministic spine, which produces the entry/stop/take-profit/size.
3. Enforced agents (fundamental, technical, critic) and the typed decision
   synthesizer can only **downgrade** the decision (ADR 006–009). Risk numbers
   are never recomputed.
4. The run is persisted (`GET /runs/{run_id}`), a trace is exported to Cloud
   Trace, and a structured `analysis_completed` log feeds the metrics.

## Daily refresh flow

Cloud Scheduler triggers `forseti-daily-refresh` daily at `30 18 * * *` (`America/New_York`)
as `forseti-scheduler`. The job gates on the `XNYS` trading calendar, ingests
structured market data and RAG documents into Cloud SQL, archives raw documents
under `/mnt/artifacts/raw` (`gs://forseti-505116-artifacts/raw/`), writes
`${REPORT_DIR}/ingest/YYYY-MM-DD.json` and `coverage-latest.json`, and logs
`daily_refresh_status` for the alerts. See [`docs/data-refresh.md`](data-refresh.md).

## Identity and IAM

The identity matrix, resource grants and federation rules are generated from
`infra/terraform/bootstrap/identities.json`; see
[`docs/gcp-access.md`](gcp-access.md#identities-and-grants). They are not
copied here.

## Secrets and data

| Data | Where | Notes |
|---|---|---|
| Application data, runs, traces, vectors | Cloud SQL | Encrypted-only connections, no authorized networks |
| Database URL, Alpha Vantage key, owner DB URL, app DB password | Secret Manager | Mounted as env vars; only the named identities can read them |
| Terraform state | `forseti-505116-tfstate` bucket | Never in git |
| Trust and evaluation reports | `gs://forseti-505116-artifacts/reports/` | Written by `forseti-trust-check` and `forseti-release-eval`; `reports/` expires after 180 days |
| Agent Engine staging bundles | `gs://forseti-505116-agent-engine-staging/` | Written by `forseti-deployer`; read by `forseti-conversational-agent`; versioned with archived-version pruning |
| Container images | Artifact Registry | Cleanup policies enforced |

## Deployed Terraform resources

Every resource in `infra/terraform/main` must be mentioned here; the nightly
`doc-coverage` job in `infra.yml` fails otherwise.

| Terraform resource | Purpose |
|---|---|
| `google_cloud_run_v2_service.api` | The private API |
| `google_cloud_run_v2_job.housekeeping` | Migrations, roles, extensions |
| `google_cloud_run_v2_job.trust_check` | On-demand cloud trust check |
| `google_cloud_run_v2_job.release_eval` | On-demand release-eval system LLM judges job |
| `google_cloud_run_v2_job.daily_refresh` | Scheduled daily market-data and RAG refresh |
| `google_cloud_scheduler_job.daily_refresh` | Daily trigger for `forseti-daily-refresh` (heartbeat-only on non-trading days) |
| `google_cloud_run_v2_service_iam_member.grants` | API invokers |
| `google_cloud_run_v2_job_iam_member.grants` | Job invokers and override executors (verifier runs trust check; ops runs daily refresh; release-eval workflow runs system judges) |
| `google_cloud_run_v2_job_iam_binding.trust_check_invoker` | Prevents the broader job invoker role |
| `google_cloud_run_v2_job_iam_binding.release_eval_invoker` | Prevents the broader job invoker role on `forseti-release-eval` |
| `google_storage_bucket.artifacts` | Private artifacts bucket for trust reports |
| `google_storage_bucket.agent_engine_staging` | Private staging bucket for Vertex AI Agent Engine bundles |
| `google_storage_bucket_iam_member.grants` | Bucket object access grants |
| `google_sql_database_instance.forseti_pg` | Postgres instance |
| `google_sql_database.forseti` | Application database |
| `google_sql_user.forseti_owner` | Owner database role used by housekeeping |
| `google_secret_manager_secret.database_url` | Application connection string |
| `google_secret_manager_secret_version.database_url` | Its value |
| `google_secret_manager_secret.owner_database_url` | Owner connection string |
| `google_secret_manager_secret_version.owner_database_url` | Its value |
| `google_secret_manager_secret.app_db_password` | Application role password |
| `google_secret_manager_secret_version.app_db_password` | Its value |
| `google_secret_manager_secret.alpha_vantage_api_key` | Market data key |
| `google_secret_manager_secret_iam_member.grants` | Secret accessors |
| `google_artifact_registry_repository.forseti` | Docker images |
| `google_monitoring_dashboard.forseti` | Forseti dashboard |
| `google_monitoring_notification_channel.owner_email` | Alert email |
| `google_monitoring_alert_policy.api_5xx` | API 5xx alert |
| `google_monitoring_alert_policy.daily_llm_cost` | Daily model cost alert |
| `google_monitoring_alert_policy.refresh_failed` | Failed refresh alert |
| `google_monitoring_alert_policy.refresh_missing` | Missing refresh alert |
| `google_monitoring_alert_policy.sql_connections` | Cloud SQL connection alert |
| `google_monitoring_alert_policy.sql_disk` | Cloud SQL disk alert |
| `google_monitoring_alert_policy.unpriced_run` | Unpriced model usage alert |
| `google_monitoring_alert_policy.agent_engine_errors` | Agent Engine error log alert |
| `google_monitoring_alert_policy.agent_engine_5xx` | Agent Engine 5xx alert |
| `google_monitoring_alert_policy.gemini_enterprise_errors` | Gemini Enterprise error log alert |
| `google_logging_metric.analysis_count` | Analyses by decision and cost status |
| `google_logging_metric.analysis_latency_ms` | Analysis latency |
| `google_logging_metric.analysis_cost_usd` | Analysis cost |
| `google_logging_metric.analysis_confidence` | Confidence distribution |
| `google_logging_metric.analysis_degraded_count` | Degraded analyses |
| `google_logging_metric.agent_degraded_count` | Degraded agents |
| `google_logging_metric.agent_downgrade_count` | Downgrades per agent |
| `google_logging_metric.daily_refresh_status` | Refresh outcome |
| `google_logging_metric.agent_engine_error_count` | Agent Engine error log count |
| `google_logging_metric.gemini_enterprise_error_count` | Gemini Enterprise error log count |
| `google_logging_metric.gemini_enterprise_session_count` | Analyses by caller channel |
| `google_discovery_engine_data_store.forseti_placeholder` | Placeholder no-content Discovery Engine data store for Gemini Enterprise (gated) |
| `google_discovery_engine_search_engine.forseti` | Gemini Enterprise search engine / assistant host (gated) |
| `google_discovery_engine_search_engine_iam_member.owner` | Owner `agentspaceUser` grant on the Gemini Enterprise engine (gated) |
| `google_discovery_engine_search_engine_iam_member.authorized_group` | Optional authorized Google group `agentspaceUser` grant on the Gemini Enterprise engine (gated) |
| `google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent` | Discovery Engine service agent `aiplatform.user` grant on the Reasoning Engine (gated) |

## Cost

Actuals come from the monthly billing report (see the runbook's monthly cost
check); recorded for November 2026 MTD as of `2026-11-24` against the `€30`
monthly budget (`Forseti monthly budget`).

| Item | Expected driver | Actual (EUR / month) |
|---|---|---|
| Cloud SQL `db-f1-micro` | Always-on instance and storage | `€7.12` (Nov 2026 MTD) |
| Cloud Run API and jobs | Request time only, scale to zero | `€0.00` (`€0.17` usage, `-€0.17` free-tier savings) |
| Vertex AI Gemini | Per analysis; alert on daily cost | `€0.24` (Nov 2026 MTD) |
| Artifact Registry, Cloud Storage, Secret Manager, logging | Storage and volume | `€0.24` (`€0.21` Artifact Registry + `€0.03` Cloud Storage) |
| **Total** | **All GCP services** | **`€7.60`** (`25.3%` of `€30.00` budget) |

The budget in bootstrap alerts but does not cap spending.

## Known limits

- Single region (`europe-west4`); no failover.
- Cloud SQL is zonal without an SLA, no HA and no point-in-time recovery.
- Cold starts: min instances is 0, so the first request after idle is slow.

## Next steps

- **Week 12 / Epic #275 repository implementation complete:** ADR 010, gated Discovery Engine Terraform + audit config, idempotent `v1alpha` CI registration (`scripts/register_gemini_enterprise.py`), cross-boundary session/channel/actor correlation + Cloud Monitoring metrics/alerting, six `gemini-enterprise.*` Cloud Scorecard checks, and governance/runbook/Agent Marketplace path docs (`docs/gemini-enterprise.md`) are in place.
- **Owner-gated external activation prerequisites:** Live Gemini Enterprise provisioning on `forseti-505116` remains opt-in (`gemini_enterprise_enabled = false`, `GEMINI_ENTERPRISE_ENGINE_ID` unset) until the owner provisions a GCP Organization / Cloud Identity or Google Workspace tenant, approves a seat SKU against the `€30/month` budget (`infra/terraform/bootstrap/budget.tf`), runs `make tf-bootstrap`, and enables `gemini_enterprise_enabled = true` + `GEMINI_ENTERPRISE_ENGINE_ID`.
