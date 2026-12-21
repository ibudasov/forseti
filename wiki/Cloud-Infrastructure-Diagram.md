# Forseti Cloud Infrastructure Diagram

Google Cloud architecture of Forseti (`forseti-505116`, primary region `europe-west4`), derived directly from `infra/terraform/bootstrap/`, `infra/terraform/main/`, `infra/terraform/bootstrap/identities.json`, and `.github/workflows/`. It is split into four focused views: request path, data & jobs, CI/CD & identity, and observability.

## Architecture at a Glance

| Plane | Scope | Key Components & Boundaries |
| --- | --- | --- |
| **External Clients & Data** | Outside GCP | Owner (`gcloud run services proxy` + ID token), opt-in Authorized Users/Group (`agentspaceUser`), SEC EDGAR / Yahoo Finance / Alpha Vantage data feeds, and opt-in Alpaca Paper → TradingView bracket orders. |
| **Gemini Enterprise (Opt-in)** | Multi-region `eu` | Gated Discovery Engine (`forseti-enterprise`, `gemini_enterprise_enabled = false`) with `NO_CONTENT` placeholder store and cross-location `eu` → `europe-west4` service-agent bridge ([ADR 010](010-gemini-enterprise-identity-and-access)). |
| **Runtime, AI & Data** | Region `europe-west4` | Isolated Vertex AI Agent Engine (`forseti-conversational-agent`), private scale-to-zero Cloud Run API (`forseti-api`), Vertex AI Gemini + embeddings (`gemini-2.5-flash-lite`, `text-embedding-004`), Cloud Scheduler (`30 18 * * *` ET), three Cloud Run Jobs (`forseti-daily-refresh`, `forseti-trust-check`, `forseti-housekeeping`), Cloud SQL PostgreSQL 15 + `pgvector` (`forseti-pg`), Cloud Storage (`artifacts`, `agent-engine-staging`, `tfstate`), and Artifact Registry (`forseti`). |
| **Security, Identity & CI/CD** | Project / Global | Keyless GitHub Actions OIDC (`infra.yml`, `deploy.yml`, `cloud-scorecard.yml`, `ops.yml`, `release-eval.yml`) via Workload Identity Federation (`github` pool), 11 least-privilege service accounts in `identities.json`, Secret Manager env mounts, and local owner-only `make tf-bootstrap`. |
| **Observability & Cost Control** | Project / Global | Cloud Trace (OTel, `NO_CONTENT`), Cloud Logging (11 `forseti/*` log-based metrics) + Data Access Audit Logs (`aiplatform`, `discoveryengine`), Cloud Monitoring (`Forseti` dashboard + 10 alert policies), and a `€30/month` Billing Budget notifying the owner by email. |

## Request & Identity Path

Zero public ingress: every caller presents a short-lived Google ID token, and the Gemini Enterprise surface is opt-in (`gemini_enterprise_enabled = false`).

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph CLIENTS["External Clients"]
        direction TB
        USERS(["<b>Authorized Users</b><br/>Opt-in · owner user · auth group"])
        OWNER(["<b>Owner / Operator</b><br/>gcloud run services proxy"])
    end

    subgraph GCP["Google Cloud · forseti-505116"]
        direction LR
        subgraph EU["Multi-region eu · gated"]
            GE("<b>Gemini Enterprise</b><br/>forseti-enterprise · APP_TYPE_INTRANET<br/>NO_CONTENT placeholder data store")
        end
        subgraph EW4["Region europe-west4 · runtime, AI & data"]
            direction LR
            AE("<b>Vertex AI Agent Engine</b><br/>forseti-conversational-agent<br/>Isolated · ADK OpenAPI toolset")
            API("<b>Cloud Run · forseti-api</b><br/>Private · scale 0–2 · 1 vCPU / 1 GiB<br/>Deterministic spine + downgrade-only agents")
            GEMINI("<b>Vertex AI Gemini & Embeddings</b><br/>gemini-2.5-flash-lite · text-embedding-004")
            SQL[("<b>Cloud SQL · forseti-pg</b><br/>PostgreSQL 15 + pgvector · zonal")]
        end
    end

    USERS -.->|"agentspaceUser"| GE
    GE -.->|"aiplatform.user<br/>eu → europe-west4"| AE
    AE -->|"HTTPS + ID token<br/>non-delegated"| API
    OWNER -->|"ID token · run.invoker"| API
    API -->|"Gemini calls"| GEMINI
    API -->|"Unix socket /cloudsql<br/>forseti_app"| SQL

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class USERS,OWNER slate
    class GE,API blue
    class AE,GEMINI purple
    class SQL green

    style CLIENTS fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style GCP     fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style EU      fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style EW4     fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
```

## Data Ingestion & Jobs

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph EXT["External Data"]
        direction TB
        EDGAR(["<b>SEC EDGAR</b><br/>10-K · 10-Q · 8-K / 6-K"])
        MKT(["<b>Yahoo Finance & Alpha Vantage</b><br/>OHLCV · VIX · news · earnings"])
    end

    subgraph EW4["Region europe-west4"]
        direction LR
        SCHED(["<b>Cloud Scheduler</b><br/>Daily 18:30 America/New_York<br/>market_closed heartbeat on holidays"])
        subgraph JOBS["Cloud Run Jobs · shared API image"]
            direction TB
            REFRESH("<b>forseti-daily-refresh</b><br/>XNYS gate · structured + RAG ingest<br/>2 GiB · 3600s · SA forseti-jobs")
            TRUST("<b>forseti-trust-check</b><br/>On-demand /verify full<br/>CONFIRM_COST=yes · SA forseti-jobs")
            HOUSE("<b>forseti-housekeeping</b><br/>DDL migrations · pgvector · forseti_app role<br/>SA forseti-housekeeping")
        end
        subgraph STORES["Data Stores"]
            direction TB
            SQL[("<b>Cloud SQL · forseti-pg</b><br/>OHLCV · features · RAG vectors · runs<br/>7 daily backups · ENCRYPTED_ONLY")]
            GCS[("<b>GCS · artifacts bucket</b><br/>raw/ archives · reports/ · 180d TTL")]
        end
        GEMINI("<b>Vertex AI</b><br/>Embeddings · Gemini judges")
    end

    EDGAR -->|"HTTPS"| REFRESH
    MKT -->|"HTTPS"| REFRESH
    SCHED -->|"OAuth POST<br/>SA forseti-scheduler"| REFRESH
    REFRESH -->|"forseti_app"| SQL
    TRUST -->|"forseti_app"| SQL
    HOUSE -.->|"DDL / SQL<br/>forseti_owner"| SQL
    REFRESH -->|"GCS mount"| GCS
    TRUST -->|"reports"| GCS
    REFRESH -.->|"embeddings"| GEMINI
    TRUST -.->|"judges"| GEMINI

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class EDGAR,MKT,SCHED slate
    class REFRESH,TRUST,HOUSE blue
    class GEMINI purple
    class SQL,GCS green

    style EXT    fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style EW4    fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style JOBS   fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style STORES fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## CI/CD, Identity & Secrets

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph CICD["CI/CD & IaC Control Plane"]
        direction TB
        INFRA(["<b>infra.yml</b><br/>tf-plan · tf-apply (gcp-infra)<br/>PR plans + nightly drift"])
        DEPLOY(["<b>deploy.yml</b><br/>forseti-deployer (gcp-dev)"])
        SCORE(["<b>cloud-scorecard.yml · ops.yml</b><br/>forseti-verifier · forseti-ops"])
        BOOT(["<b>Owner Bootstrap (local)</b><br/>make tf-bootstrap · owner-only"])
    end

    subgraph SEC["Security, Identity & Secrets · project scope"]
        direction TB
        WIF("<b>IAM & Workload Identity Federation</b><br/>WIF pool github · repo/main/env-pinned<br/>identities.json · no static keys")
        SM("<b>Secret Manager</b><br/>Cloud Run env mounts · least privilege")
    end

    subgraph TARGETS["Deploy Targets · europe-west4"]
        direction TB
        AR[("<b>Artifact Registry · forseti</b><br/>Docker · keep 10 · purge untagged after 7d")]
        RUNTIME("<b>Cloud Run</b><br/>forseti-api · jobs · housekeeping")
        STAGE[("<b>GCS · staging & tfstate</b><br/>Agent Engine bundles · TF state")]
        AE("<b>Agent Engine & Gemini Enterprise</b><br/>v1alpha registration")
    end

    ALPACA(["<b>Alpaca Paper</b><br/>Opt-in · bracket orders → TradingView"])

    INFRA -.->|"keyless OIDC"| WIF
    DEPLOY -.->|"keyless OIDC"| WIF
    SCORE -.->|"keyless OIDC"| WIF
    BOOT -->|"APIs · SAs · WIF pool · budget"| WIF
    WIF -->|"short-lived SA tokens"| RUNTIME
    DEPLOY -->|"image push"| AR
    AR --> RUNTIME
    DEPLOY -->|"staging bundle"| STAGE
    DEPLOY -->|"register"| AE
    INFRA -->|"state"| STAGE
    SM -.->|"secret env mounts"| RUNTIME
    SCORE -.->|"paper-trade · opt-in"| ALPACA

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class INFRA,DEPLOY,SCORE,BOOT,ALPACA slate
    class WIF,SM,RUNTIME blue
    class AE purple
    class AR,STAGE green

    style CICD    fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style SEC     fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
    style TARGETS fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
```

- **Identities** (`identities.json` is the single source of truth): 5 runtime SAs (`api`, `jobs`, `housekeeping`, `scheduler`, `conversational-agent`) and 4 CI/CD SAs (`tf-plan`, `tf-apply`, `deployer`, `verifier`). Bootstrap IAM and WIF are applied locally, by the owner only.
- **Secret mounts:** `forseti-database-url` and `alpha-vantage-api-key` go to the API and jobs. `forseti-owner-database-url` and `app-db-password` go to `forseti-housekeeping` only. The conversational agent and verifier have no secret access. Terraform uses write-only ephemeral credentials (`credentials_version`).

## Observability, Audit & Cost

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart LR
    subgraph SOURCES["Telemetry Sources"]
        direction TB
        API("<b>forseti-api</b><br/>Cloud Run service")
        JOBS("<b>Cloud Run Jobs</b><br/>refresh · trust-check · housekeeping")
        AE("<b>Vertex AI Agent Engine</b><br/>forseti-conversational-agent")
        GE("<b>Gemini Enterprise</b><br/>Discovery Engine (eu)")
    end

    subgraph OBS["Observability, Audit & Cost · project scope"]
        direction TB
        TRACE("<b>Cloud Trace</b><br/>OTel · NO_CONTENT · session_id / actor_ref")
        LOGS("<b>Cloud Logging & Audit Logs</b><br/>11 forseti log-based metrics<br/>Data Access audit: aiplatform · discoveryengine")
        MON("<b>Cloud Monitoring</b><br/>Forseti dashboard · 10 alert policies")
        BUDGET("<b>Billing Budget</b><br/>€30/month · 50 / 90 / 100%")
    end

    OWNER(["<b>Owner</b><br/>Email alerts"])

    API -->|"OTel traces"| TRACE
    API -->|"structured JSON logs"| LOGS
    JOBS -->|"structured JSON logs"| LOGS
    AE -.-> TRACE
    AE -.-> LOGS
    GE -.->|"audit"| LOGS
    LOGS -->|"log-based metrics"| MON
    MON -->|"alerts"| OWNER
    BUDGET -->|"budget alerts"| OWNER

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class TRACE,LOGS,MON,BUDGET,OWNER slate
    class API,JOBS,GE blue
    class AE purple

    style SOURCES fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style OBS     fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
```

## Trust Boundaries

Verified nightly by the Cloud Scorecard ([#121](https://github.com/ibudasov/forseti/issues/121)):

- No public invokers (`allUsers` / `allAuthenticatedUsers` banned). The owner reaches `forseti-api` only through `gcloud run services proxy` with a short-lived ID token.
- Risk math is deterministic, and the LLM agents can only downgrade a verdict.
- Agent Engine → API is a non-delegated ID-token boundary. The conversational agent has no Cloud SQL, Secret Manager, or artifacts grants.
- Correlation headers are redacted (`actor_<24-hex>`, `NO_CONTENT`).
- A €30/month billing budget alerts the owner (Nov '26 actual: ~€7.60).

## Related Documentation

- [GCP Architecture](architecture-gcp) — component rationale, Terraform resource inventory, and monthly cost actuals
- [GCP Access & Terraform](gcp-access) — generated IAM matrix, resource grants, and WIF federation rules
- [Gemini Enterprise Governance](gemini-enterprise) — access control, non-delegated identity chain, and activation gates
- [Observability](observability) — Cloud Trace correlation, log-based metrics, and alert policies
- [Week 10: GCP Deployment Decisions](Week-10-GCP-Deployment-Decisions) — original architectural decisions and milestones
- [Dataflow Diagram](Dataflow-Diagram) — application-level data flow diagram
