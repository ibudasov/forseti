# Gemini Enterprise (Discovery Engine) resources, gated on var.gemini_enterprise_enabled
# until the Cloud Identity / Workspace tenant and seat-SKU budget gate (ADR 010) are resolved.
data "google_project" "current" {}

resource "google_discovery_engine_data_store" "forseti_placeholder" {
  count             = var.gemini_enterprise_enabled ? 1 : 0
  project           = var.project_id
  location          = var.gemini_enterprise_location
  data_store_id     = "${var.gemini_enterprise_engine_id}-ds"
  display_name      = "${var.gemini_enterprise_display_name} Context"
  industry_vertical = "GENERIC"
  content_config    = "NO_CONTENT"
  solution_types    = ["SOLUTION_TYPE_SEARCH"]
}

resource "google_discovery_engine_search_engine" "forseti" {
  count             = var.gemini_enterprise_enabled ? 1 : 0
  project           = var.project_id
  engine_id         = var.gemini_enterprise_engine_id
  collection_id     = "default_collection"
  location          = var.gemini_enterprise_location
  display_name      = var.gemini_enterprise_display_name
  app_type          = "APP_TYPE_INTRANET"
  data_store_ids    = [google_discovery_engine_data_store.forseti_placeholder[0].data_store_id]
  industry_vertical = "GENERIC"

  search_engine_config {
    search_tier    = "SEARCH_TIER_ENTERPRISE"
    search_add_ons = ["SEARCH_ADD_ON_LLM"]
  }
}

resource "google_discovery_engine_search_engine_iam_member" "owner" {
  count         = var.gemini_enterprise_enabled ? 1 : 0
  project       = var.project_id
  location      = var.gemini_enterprise_location
  collection_id = "default_collection"
  engine_id     = google_discovery_engine_search_engine.forseti[0].engine_id
  role          = "roles/discoveryengine.agentspaceUser"
  member        = "user:${var.owner_email}"
}

resource "google_discovery_engine_search_engine_iam_member" "authorized_group" {
  count         = var.gemini_enterprise_enabled && var.gemini_enterprise_authorized_group != "" ? 1 : 0
  project       = var.project_id
  location      = var.gemini_enterprise_location
  collection_id = "default_collection"
  engine_id     = google_discovery_engine_search_engine.forseti[0].engine_id
  role          = "roles/discoveryengine.agentspaceUser"
  member        = "group:${var.gemini_enterprise_authorized_group}"
}

resource "google_vertex_ai_reasoning_engine_iam_member" "discovery_engine_agent" {
  count            = var.gemini_enterprise_enabled && var.agent_engine_resource_name != "" ? 1 : 0
  project          = var.project_id
  region           = var.region
  reasoning_engine = var.agent_engine_resource_name
  role             = "roles/aiplatform.user"
  member           = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-discoveryengine.iam.gserviceaccount.com"
}
