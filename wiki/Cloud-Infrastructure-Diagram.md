# Forseti Cloud Infrastructure Diagram

Google Cloud architecture diagram of Forseti (`forseti-505116`, primary region `europe-west4`), derived directly from `infra/terraform/bootstrap/`, `infra/terraform/main/`, `infra/terraform/bootstrap/identities.json`, and `.github/workflows/`.

![Forseti — Google Cloud Infrastructure Architecture](assets/gcp-cloud-infrastructure.svg)

[Open full-resolution SVG](assets/gcp-cloud-infrastructure.svg)

## Architecture at a Glance

| Plane | Scope | Key Components & Boundaries |
| --- | --- | --- |
| **External Clients & Data** | Outside GCP | Owner (`gcloud run services proxy` + ID token), opt-in Authorized Users/Group (`agentspaceUser`), SEC EDGAR / Yahoo Finance / Alpha Vantage data feeds, and opt-in Alpaca Paper → TradingView bracket orders. |
| **Gemini Enterprise (Opt-in)** | Multi-region `eu` | Gated Discovery Engine (`forseti-enterprise`, `gemini_enterprise_enabled = false`) with `NO_CONTENT` placeholder store and cross-location `eu` → `europe-west4` service-agent bridge ([ADR 010](010-gemini-enterprise-identity-and-access)). |
| **Runtime, AI & Data** | Region `europe-west4` | Isolated Vertex AI Agent Engine (`forseti-conversational-agent`), private scale-to-zero Cloud Run API (`forseti-api`), Vertex AI Gemini + embeddings (`gemini-2.5-flash-lite`, `text-embedding-004`), Cloud Scheduler (`30 18 * * *` ET), three Cloud Run Jobs (`forseti-daily-refresh`, `forseti-trust-check`, `forseti-housekeeping`), Cloud SQL PostgreSQL 15 + `pgvector` (`forseti-pg`), Cloud Storage (`artifacts`, `agent-engine-staging`, `tfstate`), and Artifact Registry (`forseti`). |
| **Security, Identity & CI/CD** | Project / Global | Keyless GitHub Actions OIDC (`infra.yml`, `deploy.yml`, `cloud-scorecard.yml`, `ops.yml`, `release-eval.yml`) via Workload Identity Federation (`github` pool), 11 least-privilege service accounts in `identities.json`, Secret Manager env mounts, and local owner-only `make tf-bootstrap`. |
| **Observability & Cost Control** | Project / Global | Cloud Trace (OTel, `NO_CONTENT`), Cloud Logging (11 `forseti/*` log-based metrics) + Data Access Audit Logs (`aiplatform`, `discoveryengine`), Cloud Monitoring (`Forseti` dashboard + 10 alert policies), and a `€30/month` Billing Budget notifying the owner by email. |

## Related Documentation

- [GCP Architecture](architecture-gcp) — component rationale, Terraform resource inventory, and monthly cost actuals
- [GCP Access & Terraform](gcp-access) — generated IAM matrix, resource grants, and WIF federation rules
- [Gemini Enterprise Governance](gemini-enterprise) — access control, non-delegated identity chain, and activation gates
- [Observability](observability) — Cloud Trace correlation, log-based metrics, and alert policies
- [Week 10: GCP Deployment Decisions](Week-10-GCP-Deployment-Decisions) — original architectural decisions and milestones
- [Dataflow Diagram](Dataflow-Diagram) — application-level data flow diagram
