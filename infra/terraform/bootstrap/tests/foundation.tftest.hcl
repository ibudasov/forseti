mock_provider "google" {}
mock_provider "github" {}
mock_provider "random" {}

override_data {
  target = data.github_user.owner
  values = {
    id = "3657892"
  }
}

variables {
  owner_email        = "owner@example.invalid"
  billing_account_id = "000000-000000-000000"
}

run "foundation_plan" {
  command = plan

  assert {
    condition = (
      google_storage_bucket.state.uniform_bucket_level_access &&
      google_storage_bucket.state.public_access_prevention == "enforced" &&
      google_storage_bucket.state.versioning[0].enabled &&
      !google_storage_bucket.state.force_destroy
    )
    error_message = "State storage must remain private, versioned and protected."
  }
  assert {
    condition = (
      length(google_service_account.accounts) == 11 &&
      length(google_service_account_iam_member.federation) == 6 &&
      !contains(keys(google_service_account_iam_member.federation), "forseti-api") &&
      !contains(keys(google_service_account_iam_member.federation), "forseti-conversational-agent")
    )
    error_message = "Only CI identities, not runtime identities, may be federated."
  }
  assert {
    condition = (
      local.accounts["forseti-conversational-agent"].workflow == null &&
      length(local.accounts["forseti-conversational-agent"].act_as) == 0 &&
      toset(local.accounts["forseti-conversational-agent"].project_roles) == toset(["aiplatform.user", "cloudtrace.agent", "logging.logWriter"]) &&
      contains(keys(google_project_iam_member.project_roles), "forseti-conversational-agent/aiplatform.user") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-conversational-agent/cloudtrace.agent") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-conversational-agent/logging.logWriter") &&
      length([
        for role in local.accounts["forseti-conversational-agent"].project_roles : role
        if startswith(role, "cloudsql.") || startswith(role, "secretmanager.") || startswith(role, "storage.") || startswith(role, "run.") || startswith(role, "discoveryengine.")
      ]) == 0
    )
    error_message = "The conversational agent identity must stay non-federated with only aiplatform.user, cloudtrace.agent and logging.logWriter."
  }
  assert {
    condition = (
      length([
        for grant in local.identities.resource_grants : grant
        if grant.member == "forseti-conversational-agent" && (grant.kind == "secret" || grant.kind == "job" || grant.resource == "forseti-505116-artifacts")
      ]) == 0 &&
      toset([
        for grant in local.identities.resource_grants :
        "${grant.kind}/${grant.resource}/${grant.role}"
        if grant.member == "forseti-conversational-agent"
        ]) == toset([
        "service/forseti-api/run.invoker",
        "bucket/forseti-505116-agent-engine-staging/storage.objectViewer"
      ])
    )
    error_message = "The conversational agent may only invoke forseti-api and read staging artifacts; secrets, jobs and raw artifacts are forbidden."
  }
  assert {
    condition = (
      contains(keys(google_project_iam_member.project_roles), "forseti-deployer/aiplatform.user") &&
      contains(keys(google_service_account_iam_member.act_as), "forseti-deployer/forseti-conversational-agent") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-verifier/aiplatform.viewer")
    )
    error_message = "The deployer must deploy Agent Engine as forseti-conversational-agent and the verifier must hold read-only aiplatform.viewer."
  }
  assert {
    condition = (
      contains(keys(google_project_service.apis), "discoveryengine.googleapis.com") &&
      length(google_project_service.apis) == 17 &&
      google_project_iam_audit_config.discoveryengine.service == "discoveryengine.googleapis.com" &&
      toset([for cfg in google_project_iam_audit_config.discoveryengine.audit_log_config : cfg.log_type]) == toset(["ADMIN_READ", "DATA_READ", "DATA_WRITE"]) &&
      google_project_iam_audit_config.aiplatform.service == "aiplatform.googleapis.com" &&
      toset([for cfg in google_project_iam_audit_config.aiplatform.audit_log_config : cfg.log_type]) == toset(["ADMIN_READ", "DATA_READ", "DATA_WRITE"])
    )
    error_message = "Bootstrap must enable discoveryengine.googleapis.com and configure ADMIN_READ, DATA_READ, and DATA_WRITE audit logs for discoveryengine and aiplatform."
  }
  assert {
    condition = (
      contains(keys(google_project_iam_member.project_roles), "forseti-deployer/discoveryengine.editor") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-tf-apply/discoveryengine.admin") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-tf-apply/aiplatform.admin") &&
      [
        for role in local.accounts["forseti-tf-plan"].project_roles : role
        if startswith(role, "discoveryengine.")
      ] == ["discoveryengine.viewer"] &&
      [
        for role in local.accounts["forseti-verifier"].project_roles : role
        if startswith(role, "discoveryengine.")
      ] == ["discoveryengine.viewer"] &&
      contains(keys(google_project_iam_member.project_roles), "forseti-verifier/serviceusage.serviceUsageViewer")
    )
    error_message = "Discovery Engine roles must preserve least privilege across deployer, apply, plan, and verifier identities."
  }
  assert {
    condition = alltrue([
      for name, subject in {
        forseti-tf-apply     = "repo:ibudasov@3657892/forseti@1323914036:environment:gcp-infra"
        forseti-deployer     = "repo:ibudasov@3657892/forseti@1323914036:environment:gcp-dev"
        forseti-tf-plan      = "repo:ibudasov@3657892/forseti@1323914036:ref:refs/heads/main"
        forseti-verifier     = "repo:ibudasov@3657892/forseti@1323914036:ref:refs/heads/main"
        forseti-ops          = "repo:ibudasov@3657892/forseti@1323914036:ref:refs/heads/main"
        forseti-release-eval = "repo:ibudasov@3657892/forseti@1323914036:ref:refs/heads/main"
      } :
      strcontains(local.workflow_conditions[name], "assertion.sub == '${subject}'") &&
      strcontains(google_iam_workload_identity_pool_provider.github.attribute_mapping["attribute.pipeline"], local.workflow_conditions[name])
    ])
    error_message = "Federation must match immutable GitHub subjects for both environment and branch workflows."
  }
  assert {
    condition = (
      local.federated_accounts["forseti-deployer"].workflow.file == "deploy.yml" &&
      local.federated_accounts["forseti-deployer"].workflow.environment == "gcp-dev" &&
      toset(local.federated_accounts["forseti-deployer"].workflow.events) == toset(["workflow_run", "workflow_dispatch"])
    )
    error_message = "Only deploy.yml workflow runs and main-branch manual dispatches may impersonate forseti-deployer."
  }
  assert {
    condition = (
      local.federated_accounts["forseti-tf-plan"].workflow.file == "infra.yml" &&
      local.federated_accounts["forseti-tf-plan"].workflow.environment == null &&
      toset(local.federated_accounts["forseti-tf-plan"].workflow.events) == toset(["push", "workflow_dispatch", "schedule"])
    )
    error_message = "Only infra.yml push, manual dispatch, and schedule runs on main may impersonate forseti-tf-plan."
  }
  assert {
    condition = (
      local.federated_accounts["forseti-release-eval"].workflow.file == "release-eval.yml" &&
      local.federated_accounts["forseti-release-eval"].workflow.environment == null &&
      toset(local.federated_accounts["forseti-release-eval"].workflow.events) == toset(["workflow_dispatch", "issue_comment", "schedule"]) &&
      length(local.accounts["forseti-release-eval"].act_as) == 0 &&
      contains(keys(google_project_iam_member.project_roles), "forseti-release-eval/aiplatform.user") &&
      toset(local.accounts["forseti-release-eval"].project_roles) == toset(["aiplatform.user", "run.viewer", "logging.viewer"]) &&
      length([
        for role in local.accounts["forseti-release-eval"].project_roles : role
        if strcontains(role, "admin") || strcontains(role, "developer") || strcontains(role, "editor") || strcontains(role, "writer") || startswith(role, "secretmanager.") || startswith(role, "cloudsql.") || startswith(role, "storage.")
      ]) == 0 &&
      contains(keys(google_service_account.accounts), "forseti-release-eval") &&
      contains(keys(github_actions_variable.configuration), "GCP_RELEASE_EVAL_SA")
    )
    error_message = "forseti-release-eval must stay bound to release-eval.yml on main with least-privilege Vertex AI judge and Cloud Run viewer roles."
  }
  assert {
    condition = (
      local.federated_accounts["forseti-verifier"].workflow.file == "cloud-scorecard.yml" &&
      local.federated_accounts["forseti-verifier"].workflow.environment == null &&
      toset(local.federated_accounts["forseti-verifier"].workflow.events) == toset(["workflow_dispatch", "schedule", "workflow_run", "issue_comment"]) &&
      length(local.accounts["forseti-verifier"].act_as) == 0 &&
      contains(keys(github_actions_variable.configuration), "GCP_VERIFIER_SA")
    )
    error_message = "forseti-verifier must be bound exclusively to cloud-scorecard.yml on main with its four verification events."
  }
  assert {
    condition = (
      local.federated_accounts["forseti-ops"].workflow.file == "ops.yml" &&
      local.federated_accounts["forseti-ops"].workflow.environment == null &&
      toset(local.federated_accounts["forseti-ops"].workflow.events) == toset(["workflow_dispatch", "schedule", "issue_comment"]) &&
      length(local.accounts["forseti-ops"].act_as) == 0 &&
      toset(local.accounts["forseti-ops"].project_roles) == toset(["aiplatform.user", "run.viewer"]) &&
      contains(keys(google_project_iam_member.project_roles), "forseti-ops/aiplatform.user") &&
      contains(keys(google_project_iam_member.project_roles), "forseti-ops/run.viewer") &&
      length([
        for role in local.accounts["forseti-ops"].project_roles : role
        if strcontains(role, "admin") || strcontains(role, "developer") || strcontains(role, "editor") || strcontains(role, "writer") || startswith(role, "secretmanager.") || startswith(role, "cloudsql.") || startswith(role, "storage.")
      ]) == 0 &&
      contains(keys(google_service_account.accounts), "forseti-ops") &&
      contains(keys(github_actions_variable.configuration), "GCP_OPS_SA")
    )
    error_message = "forseti-ops must stay bound to ops.yml on main with least-privilege aiplatform.user and run.viewer roles."
  }
  assert {
    condition = alltrue([
      for grant in google_project_iam_member.storage_except_state :
      strcontains(grant.condition[0].expression, "!resource.name.startsWith('projects/_/buckets/forseti-505116-tfstate')")
    ])
    error_message = "Workload storage administration must exclude Terraform state."
  }
  assert {
    condition = (
      github_repository_environment.infra.reviewers[0].users != null &&
      github_repository_environment_deployment_policy.infra.branch_pattern == "main" &&
      github_repository_environment_deployment_policy.dev.branch_pattern == "main"
    )
    error_message = "Infrastructure requires owner approval and both environments must restrict deployments to main."
  }
}
