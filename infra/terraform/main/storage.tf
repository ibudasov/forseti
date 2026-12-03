# Trust reports. Daily-refresh raw documents stay with GCP-5; this bucket exists
# now because forseti-trust-check mounts it at /gcs.
resource "google_storage_bucket" "artifacts" {
  name                        = "${var.project_id}-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  # Match the API default so a missing block does not become perpetual drift.
  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  lifecycle_rule {
    condition {
      age            = 180
      matches_prefix = ["reports/"]
    }
    action {
      type = "Delete"
    }
  }
}

# Staging bucket for Vertex AI Agent Engine deployment bundles.
resource "google_storage_bucket" "agent_engine_staging" {
  name                        = "${var.project_id}-agent-engine-staging"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  versioning {
    enabled = true
  }

  # Match the API default so a missing block does not become perpetual drift.
  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  lifecycle_rule {
    condition {
      num_newer_versions         = 3
      with_state                 = "ARCHIVED"
      days_since_noncurrent_time = 30
    }
    action {
      type = "Delete"
    }
  }
}
