# On-demand release-eval system judges job: evaluates recent Cloud SQL agent runs
# with LLM judges Panel A-D. It refuses to run unless CONFIRM_COST=yes is passed
# at execution time, so it can never spend model budget by accident. Reports go
# to the artifacts bucket through a GCS volume; forseti-release-eval holds
# run.jobsExecutorWithOverrides on this job to pass CONFIRM_COST=yes.
locals {
  release_eval_environment = merge(local.api_environment, {
    OTEL_SERVICE_NAME         = "forseti-release-eval"
    SYSTEM_JUDGES_REPORT_PATH = "/gcs/reports/release-eval/system-judges-latest.json"
  })
}

resource "google_cloud_run_v2_job" "release_eval" {
  name                = "forseti-release-eval"
  location            = var.region
  deletion_protection = false

  template {
    task_count = 1

    template {
      service_account = local.jobs_service_account
      max_retries     = 0
      timeout         = "1800s"

      containers {
        image   = var.housekeeping_bootstrap_image
        command = ["python", "-m", "scripts.cloud_system_judges"]

        resources {
          limits = {
            cpu    = "1"
            memory = "1Gi"
          }
        }

        dynamic "env" {
          for_each = local.release_eval_environment
          content {
            name  = env.key
            value = env.value
          }
        }

        env {
          name = "DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.database_url.secret_id
              version = "latest"
            }
          }
        }

        # Match the API-returned alphabetical order for both mounts and volumes.
        volume_mounts {
          name       = "artifacts"
          mount_path = "/gcs"
        }
        volume_mounts {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
      }

      volumes {
        name = "artifacts"
        gcs {
          bucket    = google_storage_bucket.artifacts.name
          read_only = false
        }
      }
      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.forseti_pg.connection_name]
        }
      }
    }
  }

  # CD owns the image (same image as the API); Terraform only creates the job.
  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].template[0].containers[0].image,
    ]
  }
}
