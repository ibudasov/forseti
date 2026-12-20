mock_provider "google" {}
mock_provider "random" {}

variables {
  owner_email = "owner@example.invalid"
}

run "workload_plan" {
  command = plan

  assert {
    condition = (
      google_artifact_registry_repository.forseti.format == "DOCKER" &&
      !google_artifact_registry_repository.forseti.cleanup_policy_dry_run &&
      length(google_artifact_registry_repository.forseti.cleanup_policies) == 2
    )
    error_message = "The Docker registry must enforce both cleanup policies."
  }
  assert {
    condition = (
      length(google_secret_manager_secret_iam_member.grants) == 6 &&
      length(google_cloud_run_v2_service_iam_member.grants) == 5 &&
      length(google_cloud_run_v2_job_iam_member.grants) == 4 &&
      length(google_storage_bucket_iam_member.grants) == 9
    )
    error_message = "Secret accessors, private API invokers, job invokers/executors and bucket grants must match identities.json."
  }
  assert {
    condition = toset([
      for grant in local.resource_grants :
      grant.member
      if grant.kind == "job" && grant.resource == "forseti-daily-refresh" && grant.role == "run.invoker"
    ]) == toset(["forseti-scheduler", "forseti-ops"])
    error_message = "Only the scheduler and ops workflow identity may invoke the daily-refresh job."
  }
  assert {
    condition = (
      google_cloud_run_v2_job.daily_refresh.name == "forseti-daily-refresh" &&
      google_cloud_run_v2_job.daily_refresh.template[0].template[0].max_retries == 1 &&
      google_cloud_run_v2_job.daily_refresh.template[0].template[0].timeout == "3600s" &&
      google_cloud_scheduler_job.daily_refresh.schedule == "30 18 * * *" &&
      google_cloud_scheduler_job.daily_refresh.time_zone == "America/New_York"
    )
    error_message = "The daily-refresh job and Cloud Scheduler must match the GCP-5 specification."
  }
  assert {
    condition = toset([
      for grant in local.resource_grants :
      grant.member
      if grant.kind == "service" && grant.resource == "forseti-api" && grant.role == "run.invoker"
    ]) == toset(["owner", "forseti-deployer", "forseti-verifier", "forseti-ops", "forseti-conversational-agent"])
    error_message = "Only the owner, deployer, verifier, ops and conversational agent may invoke the private API."
  }
  assert {
    condition = toset([
      for grant in local.resource_grants :
      grant.member
      if grant.kind == "job" && grant.resource == "forseti-trust-check" && grant.role == "run.jobsExecutorWithOverrides"
    ]) == toset(["forseti-verifier"])
    error_message = "Only the verifier may execute the trust-check job, and only with overrides so CONFIRM_COST stays out of the job."
  }
  assert {
    condition = (
      google_cloud_run_v2_job_iam_binding.trust_check_invoker.role == "roles/run.invoker" &&
      length(google_cloud_run_v2_job_iam_binding.trust_check_invoker.members) == 0
    )
    error_message = "The trust-check job must not grant the broader run.invoker role."
  }
  assert {
    condition = toset([
      for grant in local.resource_grants :
      grant.member
      if grant.kind == "job" && grant.resource == "forseti-release-eval" && grant.role == "run.jobsExecutorWithOverrides"
    ]) == toset(["forseti-release-eval"])
    error_message = "Only forseti-release-eval may execute the release-eval job with overrides so CONFIRM_COST stays out of the job."
  }
  assert {
    condition = (
      google_cloud_run_v2_job_iam_binding.release_eval_invoker.role == "roles/run.invoker" &&
      length(google_cloud_run_v2_job_iam_binding.release_eval_invoker.members) == 0
    )
    error_message = "The release-eval job must not grant the broader run.invoker role."
  }
  assert {
    condition = (
      google_cloud_run_v2_job.release_eval.name == "forseti-release-eval" &&
      google_cloud_run_v2_job.release_eval.template[0].task_count == 1 &&
      google_cloud_run_v2_job.release_eval.template[0].template[0].max_retries == 0 &&
      google_cloud_run_v2_job.release_eval.template[0].template[0].timeout == "1800s" &&
      startswith(google_cloud_run_v2_job.release_eval.template[0].template[0].service_account, "forseti-jobs@") &&
      tolist(google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].command) == tolist(["python", "-m", "scripts.cloud_system_judges"]) &&
      !contains([for value in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].env : value.name], "CONFIRM_COST") &&
      contains([for value in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].env : value.name == "OTEL_SERVICE_NAME" && value.value == "forseti-release-eval"], true) &&
      contains([for value in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].env : value.name == "SYSTEM_JUDGES_REPORT_PATH" && value.value == "/gcs/reports/release-eval/system-judges-latest.json"], true) &&
      contains([for value in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].env : value.name == "DATABASE_URL" && value.value_source[0].secret_key_ref[0].secret == "forseti-database-url"], true) &&
      tolist([for volume in google_cloud_run_v2_job.release_eval.template[0].template[0].volumes : volume.name]) ==
      sort([for volume in google_cloud_run_v2_job.release_eval.template[0].template[0].volumes : volume.name]) &&
      [for mount in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].volume_mounts : mount.name] ==
      [for volume in google_cloud_run_v2_job.release_eval.template[0].template[0].volumes : volume.name] &&
      { for mount in google_cloud_run_v2_job.release_eval.template[0].template[0].containers[0].volume_mounts : mount.name => mount.mount_path } ==
      { artifacts = "/gcs", cloudsql = "/cloudsql" } &&
      length(google_cloud_run_v2_job.release_eval.template[0].template[0].volumes[0].gcs) == 1 &&
      google_cloud_run_v2_job.release_eval.template[0].template[0].volumes[0].gcs[0].bucket == google_storage_bucket.artifacts.name &&
      length(google_cloud_run_v2_job.release_eval.template[0].template[0].volumes[1].cloud_sql_instance) == 1
    )
    error_message = "The release-eval job must run as forseti-jobs with alphabetical /gcs and /cloudsql mounts and must not pre-approve its own cost."
  }
  assert {
    condition = (
      google_cloud_run_v2_service.api.name == "forseti-api" &&
      google_cloud_run_v2_service.api.location == "europe-west4" &&
      google_cloud_run_v2_service.api.template[0].max_instance_request_concurrency == 4 &&
      google_cloud_run_v2_service.api.template[0].timeout == "300s" &&
      google_cloud_run_v2_service.api.template[0].service_account == "forseti-api@forseti-505116.iam.gserviceaccount.com" &&
      google_cloud_run_v2_service.api.template[0].scaling[0].min_instance_count == 0 &&
      google_cloud_run_v2_service.api.template[0].scaling[0].max_instance_count == 2 &&
      google_cloud_run_v2_service.api.template[0].containers[0].resources[0].limits["cpu"] == "1" &&
      google_cloud_run_v2_service.api.template[0].containers[0].resources[0].limits["memory"] == "1Gi" &&
      google_cloud_run_v2_service.api.template[0].containers[0].resources[0].cpu_idle &&
      google_cloud_run_v2_service.api.template[0].containers[0].resources[0].startup_cpu_boost
    )
    error_message = "The API must use its dedicated identity, request-based 1-vCPU sizing and bounded scaling."
  }
  assert {
    condition = (
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "DATABASE_URL" && value.value_source[0].secret_key_ref[0].secret == "forseti-database-url"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "ALPHA_VANTAGE_API_KEY" && value.value_source[0].secret_key_ref[0].secret == "forseti-alpha-vantage-api-key"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "FUNDAMENTAL_AGENT_MODE" && value.value == "enforced"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "TECHNICAL_AGENT_MODE" && value.value == "enforced"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "CRITIC_MODE" && value.value == "enforced"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "SYNTHESIZER_CONTRACT" && value.value == "typed"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "ALLOW_PIPELINE_OVERRIDE" && value.value == "false"], true) &&
      contains([for value in google_cloud_run_v2_service.api.template[0].containers[0].env : value.name == "DEBUG_LLM_IO" && value.value == "false"], true)
    )
    error_message = "The API must use secret references and secure, enforced agent runtime settings."
  }
  assert {
    condition = (
      google_cloud_run_v2_service.api.template[0].containers[0].startup_probe[0].http_get[0].path == "/livez" &&
      google_cloud_run_v2_service.api.template[0].containers[0].liveness_probe[0].http_get[0].path == "/livez" &&
      length(google_cloud_run_v2_service.api.template[0].volumes[0].cloud_sql_instance[0].instances) == 1 &&
      google_cloud_run_v2_service.api.template[0].containers[0].volume_mounts[0].mount_path == "/cloudsql"
    )
    error_message = "The API probes must use /livez and Cloud SQL must be mounted at /cloudsql."
  }
  assert {
    condition = (
      google_cloud_run_v2_job.housekeeping.name == "forseti-housekeeping" &&
      google_cloud_run_v2_job.housekeeping.template[0].task_count == 1 &&
      google_cloud_run_v2_job.housekeeping.template[0].template[0].max_retries == 0 &&
      google_cloud_run_v2_job.housekeeping.template[0].template[0].timeout == "900s" &&
      startswith(google_cloud_run_v2_job.housekeeping.template[0].template[0].service_account, "forseti-housekeeping@")
    )
    error_message = "The housekeeping job must run as forseti-housekeeping with one task, no retries and a 900 s timeout."
  }
  assert {
    condition = (
      google_cloud_run_v2_job.trust_check.name == "forseti-trust-check" &&
      google_cloud_run_v2_job.trust_check.template[0].template[0].max_retries == 0 &&
      startswith(google_cloud_run_v2_job.trust_check.template[0].template[0].service_account, "forseti-jobs@") &&
      !contains([for value in google_cloud_run_v2_job.trust_check.template[0].template[0].containers[0].env : value.name], "CONFIRM_COST") &&
      contains([for value in google_cloud_run_v2_job.trust_check.template[0].template[0].containers[0].env : value.name == "CRITIC_MODE" && value.value == "enforced"], true)
    )
    error_message = "The trust-check job must run as forseti-jobs with enforced agents and must not pre-approve its own cost."
  }
  assert {
    condition = (
      tolist([for volume in google_cloud_run_v2_job.trust_check.template[0].template[0].volumes : volume.name]) ==
      sort([for volume in google_cloud_run_v2_job.trust_check.template[0].template[0].volumes : volume.name]) &&
      [for mount in google_cloud_run_v2_job.trust_check.template[0].template[0].containers[0].volume_mounts : mount.name] ==
      [for volume in google_cloud_run_v2_job.trust_check.template[0].template[0].volumes : volume.name] &&
      { for mount in google_cloud_run_v2_job.trust_check.template[0].template[0].containers[0].volume_mounts : mount.name => mount.mount_path } ==
      { artifacts = "/gcs", cloudsql = "/cloudsql" } &&
      length(google_cloud_run_v2_job.trust_check.template[0].template[0].volumes[0].gcs) == 1 &&
      google_cloud_run_v2_job.trust_check.template[0].template[0].volumes[0].gcs[0].bucket == google_storage_bucket.artifacts.name &&
      length(google_cloud_run_v2_job.trust_check.template[0].template[0].volumes[1].cloud_sql_instance) == 1 &&
      google_storage_bucket.artifacts.name == "${var.project_id}-artifacts" &&
      google_storage_bucket.artifacts.uniform_bucket_level_access &&
      google_storage_bucket.artifacts.public_access_prevention == "enforced" &&
      !google_storage_bucket.artifacts.force_destroy &&
      google_storage_bucket.artifacts.soft_delete_policy[0].retention_duration_seconds == 604800 &&
      length(google_storage_bucket.artifacts.lifecycle_rule) == 1 &&
      one([for rule in google_storage_bucket.artifacts.lifecycle_rule : one(rule.condition).age]) == 180 &&
      one([for rule in google_storage_bucket.artifacts.lifecycle_rule : one(rule.action).type]) == "Delete" &&
      one(flatten([for rule in google_storage_bucket.artifacts.lifecycle_rule : one(rule.condition).matches_prefix])) == "reports/"
    )
    error_message = "Trust-check volumes must keep API-returned order and mount the private artifacts bucket."
  }
  assert {
    condition = (
      google_sql_database_instance.forseti_pg.database_version == "POSTGRES_15" &&
      google_sql_database_instance.forseti_pg.deletion_protection &&
      google_sql_database_instance.forseti_pg.settings[0].tier == "db-f1-micro" &&
      google_sql_database_instance.forseti_pg.settings[0].availability_type == "ZONAL" &&
      google_sql_database_instance.forseti_pg.settings[0].deletion_protection_enabled &&
      !google_sql_database_instance.forseti_pg.settings[0].backup_configuration[0].point_in_time_recovery_enabled &&
      google_sql_database_instance.forseti_pg.settings[0].ip_configuration[0].ssl_mode == "ENCRYPTED_ONLY" &&
      length(google_sql_database_instance.forseti_pg.settings[0].ip_configuration[0].authorized_networks) == 0
    )
    error_message = "Cloud SQL must be the cheapest zonal tier, encrypted-only, with no authorized networks."
  }
  assert {
    condition = (
      google_storage_bucket.agent_engine_staging.name == "${var.project_id}-agent-engine-staging" &&
      google_storage_bucket.agent_engine_staging.location == var.region &&
      google_storage_bucket.agent_engine_staging.uniform_bucket_level_access &&
      google_storage_bucket.agent_engine_staging.public_access_prevention == "enforced" &&
      !google_storage_bucket.agent_engine_staging.force_destroy &&
      google_storage_bucket.agent_engine_staging.versioning[0].enabled &&
      google_storage_bucket.agent_engine_staging.soft_delete_policy[0].retention_duration_seconds == 604800 &&
      length(google_storage_bucket.agent_engine_staging.lifecycle_rule) == 1 &&
      one([for rule in google_storage_bucket.agent_engine_staging.lifecycle_rule : one(rule.condition).with_state]) == "ARCHIVED" &&
      one([for rule in google_storage_bucket.agent_engine_staging.lifecycle_rule : one(rule.action).type]) == "Delete"
    )
    error_message = "The Agent Engine staging bucket must be private, regional, versioned and prune archived versions."
  }
  assert {
    condition = (
      toset([
        for grant in local.resource_grants :
        "${grant.member}/${grant.role}"
        if grant.kind == "bucket" && grant.resource == "${var.project_id}-agent-engine-staging"
        ]) == toset([
        "forseti-deployer/storage.legacyBucketReader",
        "forseti-deployer/storage.objectUser",
        "forseti-conversational-agent/storage.objectViewer",
        "forseti-verifier/storage.legacyBucketReader"
      ]) &&
      length([
        for grant in local.resource_grants : grant
        if grant.member == "forseti-conversational-agent" && (
          grant.kind == "secret" ||
          grant.kind == "job" ||
          grant.resource == "${var.project_id}-artifacts"
        )
      ]) == 0 &&
      local.identities.service_accounts["forseti-conversational-agent"].workflow == null &&
      length([
        for role in local.identities.service_accounts["forseti-conversational-agent"].project_roles : role
        if startswith(role, "cloudsql.") || startswith(role, "secretmanager.") || startswith(role, "storage.")
      ]) == 0
    )
    error_message = "Staging bucket grants must follow least privilege and forseti-conversational-agent must have zero secret, job, Cloud SQL or raw artifacts grants."
  }
  assert {
    condition = (
      google_logging_metric.agent_engine_error_count.metric_descriptor[0].metric_kind == "DELTA" &&
      google_logging_metric.agent_engine_error_count.metric_descriptor[0].value_type == "INT64" &&
      google_monitoring_alert_policy.agent_engine_errors.enabled &&
      length(google_monitoring_alert_policy.agent_engine_errors.notification_channels) == 1 &&
      google_monitoring_alert_policy.agent_engine_5xx.enabled &&
      length(google_monitoring_alert_policy.agent_engine_5xx.notification_channels) == 1
    )
    error_message = "Agent Engine error and 5xx alerts must be enabled and routed to the owner notification channel."
  }
}

run "daily_cost_threshold" {
  command = plan

  variables {
    daily_llm_cost_threshold_usd = 7.5
  }

  assert {
    condition = (
      google_logging_metric.analysis_cost_usd.metric_descriptor[0].unit == "{USD}" &&
      google_monitoring_alert_policy.daily_llm_cost.enabled &&
      length(google_monitoring_alert_policy.daily_llm_cost.notification_channels) == 1 &&
      trimspace(google_monitoring_alert_policy.daily_llm_cost.conditions[0].condition_monitoring_query_language[0].query) == trimspace(<<-EOT
        fetch cloud_run_revision
        | metric 'logging.googleapis.com/user/forseti/analysis_cost_usd'
        | group_by [], sliding(1d), [daily_cost_usd: sum(sum_from(value.analysis_cost_usd))]
        | every 1m
        | condition val() > 7.5
      EOT
      )
    )
    error_message = "The cost policy must render the API-validated rolling-total query with the configured threshold and notification channel."
  }
}

run "gemini_enterprise_enabled_plan" {
  command = plan

  override_data {
    target = data.google_project.current
    values = {
      number = "123456789012"
    }
  }

  variables {
    gemini_enterprise_enabled          = true
    gemini_enterprise_authorized_group = "research-analysts@example.invalid"
    agent_engine_resource_name         = "projects/forseti-505116/locations/europe-west4/reasoningEngines/1234567890"
  }

  assert {
    condition = (
      length(google_discovery_engine_data_store.forseti_placeholder) == 1 &&
      google_discovery_engine_data_store.forseti_placeholder[0].data_store_id == "forseti-enterprise-ds" &&
      google_discovery_engine_data_store.forseti_placeholder[0].display_name == "Forseti Equity Research Context" &&
      google_discovery_engine_data_store.forseti_placeholder[0].content_config == "NO_CONTENT" &&
      length(google_discovery_engine_search_engine.forseti) == 1 &&
      google_discovery_engine_search_engine.forseti[0].display_name == "Forseti Equity Research" &&
      google_discovery_engine_search_engine.forseti[0].app_type == "APP_TYPE_INTRANET" &&
      output.gemini_enterprise_engine_id == "forseti-enterprise" &&
      output.gemini_enterprise_location == "eu"
    )
    error_message = "Enabled Gemini Enterprise plan must configure the placeholder data store and intranet search engine."
  }

  assert {
    condition = (
      length(google_discovery_engine_search_engine_iam_member.owner) == 1 &&
      google_discovery_engine_search_engine_iam_member.owner[0].role == "roles/discoveryengine.agentspaceUser" &&
      google_discovery_engine_search_engine_iam_member.owner[0].member == "user:owner@example.invalid" &&
      length(google_discovery_engine_search_engine_iam_member.authorized_group) == 1 &&
      google_discovery_engine_search_engine_iam_member.authorized_group[0].role == "roles/discoveryengine.agentspaceUser" &&
      google_discovery_engine_search_engine_iam_member.authorized_group[0].member == "group:research-analysts@example.invalid" &&
      !contains([
        google_discovery_engine_search_engine_iam_member.owner[0].member,
        google_discovery_engine_search_engine_iam_member.authorized_group[0].member,
      ], "allUsers") &&
      !contains([
        google_discovery_engine_search_engine_iam_member.owner[0].member,
        google_discovery_engine_search_engine_iam_member.authorized_group[0].member,
      ], "allAuthenticatedUsers")
    )
    error_message = "Gemini Enterprise engine access must be restricted to the owner and authorized group, with zero public principals."
  }

  assert {
    condition = (
      length(google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent) == 1 &&
      google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent[0].role == "roles/aiplatform.user" &&
      google_vertex_ai_reasoning_engine_iam_member.discovery_engine_agent[0].member == "serviceAccount:service-123456789012@gcp-sa-discoveryengine.iam.gserviceaccount.com"
    )
    error_message = "Discovery Engine service agent must receive roles/aiplatform.user on the Reasoning Engine."
  }
}

run "gemini_enterprise_rejects_public_group" {
  command = plan

  variables {
    gemini_enterprise_enabled          = true
    gemini_enterprise_authorized_group = "allUsers"
  }

  expect_failures = [
    var.gemini_enterprise_authorized_group,
  ]
}
