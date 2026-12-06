output "artifact_registry_repo" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.forseti.repository_id}"
}

output "cloud_sql_connection_name" {
  value = google_sql_database_instance.forseti_pg.connection_name
}

output "agent_engine_staging_bucket" {
  value = google_storage_bucket.agent_engine_staging.name
}

output "gemini_enterprise_engine_id" {
  value = var.gemini_enterprise_enabled ? google_discovery_engine_search_engine.forseti[0].engine_id : null
}

output "gemini_enterprise_location" {
  value = var.gemini_enterprise_enabled ? var.gemini_enterprise_location : null
}
