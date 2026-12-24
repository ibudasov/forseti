"""Offline tests for the live cloud scorecard, driven by recorded gcloud JSON."""
from __future__ import annotations

import http.client
import io
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
import yaml

from scripts.cloud_scorecard import (
    agent_engine,
    environment as scorecard_env,
    exit_criteria,
    gcp2,
    gcp3,
    gcp3b,
    gcp4,
    gcp5,
    gcp6,
    gemini_enterprise,
    release_eval,
)
from scripts.cloud_scorecard.environment import (
    CloudQueryError,
    Environment,
    query_discovery_engine,
    query_gcloud,
    query_vertex_ai,
)
from scripts.cloud_scorecard import __main__ as scorecard_main
from scripts.cloud_scorecard.__main__ import current_revision
from scripts.cloud_scorecard.model import Check, CheckReport, Cost, Outcome, Status
from scripts.cloud_scorecard.redaction import LONG_IDENTIFIER, redact
from scripts.cloud_scorecard.registry import ALL_CHECKS, GROUPS, run_check, run_checks
from scripts.cloud_scorecard.render import render_markdown

FIXTURES = Path(__file__).parent / "fixtures" / "cloud_scorecard"
PROJECT = "forseti-test"


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text())


class RecordedQueries:
    """Answers queries by argument prefix; an unrecorded query fails the test."""

    def __init__(self, routes: Dict[Tuple[str, ...], Any]) -> None:
        self.routes = routes
        self.calls = []

    def __call__(self, arguments: Sequence[str]) -> Any:
        self.calls.append(tuple(arguments))
        for prefix, response in self.routes.items():
            if tuple(arguments[: len(prefix)]) == prefix:
                return response
        raise AssertionError(f"unrecorded query: {list(arguments)}")


def environment(
    gcloud: Dict[Tuple[str, ...], Any],
    github: Dict[Tuple[str, ...], Any] | None = None,
    vertex_ai: Dict[Tuple[str, ...], Any] | None = None,
    manifest: Dict[str, Any] | None = None,
    discovery_engine: Dict[Tuple[str, ...], Any] | None = None,
) -> Environment:
    return Environment(
        project=PROJECT,
        region="europe-west4",
        repository="example/repo",
        repository_id="111",
        owner_id="222",
        manifest=fixture("manifest") if manifest is None else manifest,
        gcloud=RecordedQueries(gcloud),
        github=RecordedQueries(github or {}),
        vertex_ai=RecordedQueries(vertex_ai or {}),
        discovery_engine=RecordedQueries(discovery_engine or {}),
    )


SERVICE_ACCOUNTS = ("iam", "service-accounts", "list")
PROJECT_POLICY = ("projects", "get-iam-policy")
KEYS = ("iam", "service-accounts", "keys", "list")
PROVIDER = ("iam", "workload-identity-pools", "providers", "describe")
REPOSITORY = ("artifacts", "repositories", "describe")
SECRET_POLICY = ("secrets", "get-iam-policy")
BUCKET_POLICY = ("storage", "buckets", "get-iam-policy")
JOBS = ("run", "jobs")
API_SERVICE = ("run", "services", "describe", "forseti-api")
DEPLOYER = "serviceAccount:forseti-deployer@forseti-test.iam.gserviceaccount.com"
HOUSEKEEPING = "serviceAccount:forseti-housekeeping@forseti-test.iam.gserviceaccount.com"
DRIFT = ("repos/example/repo/actions/workflows/infra.yml/runs",)
SQL_INSTANCE = ("sql", "instances", "describe", "forseti-pg")
SQL_DATABASES = ("sql", "databases", "list")
SQL_USERS = ("sql", "users", "list")
SECRET_DESCRIBE = ("secrets", "describe")
SECRET_VERSIONS = ("secrets", "versions", "list")


def drift_environment(name: str) -> Environment:
    path = "repos/example/repo/actions/workflows/infra.yml/runs?event=schedule&branch=main&status=completed&per_page=1"
    return environment({}, {(path,): fixture(name)})


def cloud_sql_instance() -> dict:
    return {
        "state": "RUNNABLE",
        "region": "europe-west4",
        "databaseVersion": "POSTGRES_15",
        "settings": {
            "tier": "db-f1-micro",
            "availabilityType": "ZONAL",
            "edition": "ENTERPRISE",
            "deletionProtectionEnabled": True,
            "ipConfiguration": {"authorizedNetworks": [], "sslMode": "ENCRYPTED_ONLY"},
            "backupConfiguration": {
                "enabled": True,
                "startTime": "02:00",
                "pointInTimeRecoveryEnabled": False,
                "backupRetentionSettings": {"retainedBackups": 7},
            },
        },
    }


def secret_routes(missing=(), without_enabled_versions=()):
    routes = {}
    for secret in gcp3.SECRETS:
        description = None if secret in missing else {}
        routes[(*SECRET_DESCRIBE, secret)] = description
        if description is not None:
            versions = [] if secret in without_enabled_versions else [{"state": "ENABLED"}]
            routes[(*SECRET_VERSIONS, secret)] = versions
    return routes


class TestGcloudQueryErrors:
    def test_not_found_404_is_a_missing_resource(self, monkeypatch):
        result = subprocess.CompletedProcess(
            args=["gcloud"],
            returncode=1,
            stdout="",
            stderr="ERROR: (gcloud.storage.buckets.get-iam-policy) [bucket] not found: 404.",
        )
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)

        assert query_gcloud(["storage", "buckets", "get-iam-policy", "gs://artifacts"]) is None

    @pytest.mark.parametrize(
        ("stderr", "expected_error"),
        [
            ("ERROR: PERMISSION_DENIED: private resource", "gcloud access denied"),
            ("ERROR: private unexpected failure", "gcloud query failed"),
        ],
    )
    def test_other_query_errors_remain_sanitized_failures(self, monkeypatch, stderr, expected_error):
        result = subprocess.CompletedProcess(
            args=["gcloud"],
            returncode=1,
            stdout="",
            stderr=stderr,
        )
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)

        with pytest.raises(CloudQueryError) as error:
            query_gcloud(["storage", "buckets", "get-iam-policy", "gs://artifacts"])

        assert str(error.value) == expected_error
        assert stderr not in str(error.value)


class TestGcp3:
    def test_instance_passes_and_reports_only_counts(self):
        outcome = gcp3.check_instance(environment({SQL_INSTANCE: cloud_sql_instance()}))

        assert outcome.status is Status.PASS
        assert outcome.detail == "1 instance matches policy"

    def test_instance_fails_on_mismatched_settings(self):
        instance = cloud_sql_instance()
        instance["settings"]["tier"] = "unexpected-tier"

        outcome = gcp3.check_instance(environment({SQL_INSTANCE: instance}))

        assert outcome.status is Status.FAIL
        assert outcome.detail == "1 instance settings differ from policy"
        assert "unexpected-tier" not in outcome.detail

    def test_instance_is_pending_when_missing(self):
        outcome = gcp3.check_instance(environment({SQL_INSTANCE: None}))

        assert outcome.status is Status.PENDING

    def test_network_passes_with_no_authorized_networks(self):
        outcome = gcp3.check_network(environment({SQL_INSTANCE: cloud_sql_instance()}))

        assert outcome.status is Status.PASS
        assert outcome.detail == "2 network settings match policy"

    def test_network_fails_for_authorized_networks_or_non_enforced_ssl(self):
        instance = cloud_sql_instance()
        instance["settings"]["ipConfiguration"].update(
            authorizedNetworks=[{"value": "192.0.2.1"}], sslMode="ALLOW_UNENCRYPTED_AND_ENCRYPTED"
        )

        outcome = gcp3.check_network(environment({SQL_INSTANCE: instance}))

        assert outcome.status is Status.FAIL
        assert outcome.detail == "2 network settings differ from policy"
        assert "192.0.2.1" not in outcome.detail

    def test_network_is_pending_when_instance_is_missing(self):
        assert gcp3.check_network(environment({SQL_INSTANCE: None})).status is Status.PENDING

    def test_protection_and_backups_pass(self):
        outcome = gcp3.check_protection_backups(environment({SQL_INSTANCE: cloud_sql_instance()}))

        assert outcome.status is Status.PASS
        assert outcome.detail == "5 protection and backup settings match policy"

    def test_protection_and_backups_fail_when_api_deletion_protection_is_disabled(self):
        instance = cloud_sql_instance()
        instance["settings"]["deletionProtectionEnabled"] = False

        outcome = gcp3.check_protection_backups(environment({SQL_INSTANCE: instance}))

        assert outcome.status is Status.FAIL
        assert outcome.detail == "1 protection or backup settings differ from policy"

    def test_protection_and_backups_fail_on_mismatched_settings(self):
        instance = cloud_sql_instance()
        instance["settings"]["backupConfiguration"]["enabled"] = False

        outcome = gcp3.check_protection_backups(environment({SQL_INSTANCE: instance}))

        assert outcome.status is Status.FAIL
        assert outcome.detail == "1 protection or backup settings differ from policy"

    def test_protection_and_backups_are_pending_when_instance_is_missing(self):
        assert gcp3.check_protection_backups(environment({SQL_INSTANCE: None})).status is Status.PENDING

    def test_database_and_user_inventory_pass_for_expected_categories(self):
        env = environment({
            SQL_DATABASES: fixture("sql_databases"),
            SQL_USERS: fixture("sql_users"),
        })

        outcome = gcp3.check_database_users(env)

        assert outcome.status is Status.PASS
        assert outcome.detail == (
            "application database present and 3 user inventory roles match policy "
            "(database_present=true, user_inventory_match=true)"
        )
        assert "API-created" not in outcome.detail
        for name in ("forseti", "forseti_owner", "forseti_app", "postgres"):
            assert name not in outcome.detail

    def test_database_users_fail_if_application_database_is_missing(self):
        env = environment({
            SQL_DATABASES: [{"name": "postgres"}],
            SQL_USERS: fixture("sql_users"),
        })

        outcome = gcp3.check_database_users(env)

        assert outcome.status is Status.FAIL
        assert outcome.detail == (
            "1 database or user settings differ; "
            "database_present=false, user_inventory_match=true, database_count=1, user_count=3"
        )
        assert "postgres" not in outcome.detail
        assert "forseti" not in outcome.detail

    @pytest.mark.parametrize("missing_role", ["forseti_owner", "forseti_app", "postgres"])
    def test_database_users_fail_if_any_required_role_is_missing(self, missing_role):
        users = [user for user in fixture("sql_users") if user["name"] != missing_role]
        env = environment({
            SQL_DATABASES: fixture("sql_databases"),
            SQL_USERS: users,
        })

        outcome = gcp3.check_database_users(env)

        assert outcome.status is Status.FAIL
        assert outcome.detail == (
            "1 database or user settings differ; "
            "database_present=true, user_inventory_match=false, database_count=2, user_count=2"
        )
        assert missing_role not in outcome.detail

    def test_database_users_fail_if_an_unexpected_extra_user_exists(self):
        env = environment({
            SQL_DATABASES: fixture("sql_databases"),
            SQL_USERS: [*fixture("sql_users"), {"name": "unexpected-user"}],
        })

        outcome = gcp3.check_database_users(env)

        assert outcome.status is Status.FAIL
        assert outcome.detail == (
            "1 database or user settings differ; "
            "database_present=true, user_inventory_match=false, database_count=2, user_count=4"
        )
        assert "unexpected-user" not in outcome.detail

    def test_database_users_fail_when_both_database_and_users_differ(self):
        env = environment({
            SQL_DATABASES: [{"name": "other"}],
            SQL_USERS: [{"name": "forseti_owner"}, {"name": "unexpected-user"}],
        })

        outcome = gcp3.check_database_users(env)

        assert outcome.status is Status.FAIL
        assert outcome.detail == (
            "2 database or user settings differ; "
            "database_present=false, user_inventory_match=false, database_count=1, user_count=2"
        )
        assert "unexpected-user" not in outcome.detail
        assert "other" not in outcome.detail

    def test_database_users_are_pending_when_queries_are_not_available(self):
        outcome = gcp3.check_database_users(environment({SQL_DATABASES: None, SQL_USERS: []}))

        assert outcome.status is Status.PENDING

    def test_secrets_pass_when_each_has_an_enabled_version(self):
        outcome = gcp3.check_secrets(environment(secret_routes()))

        assert outcome.status is Status.PASS
        assert outcome.detail == "4 secrets have enabled versions"

    def test_secrets_fail_when_an_existing_secret_has_no_enabled_version(self):
        missing_version_secret = gcp3.SECRETS[0]
        outcome = gcp3.check_secrets(environment(secret_routes(without_enabled_versions=(missing_version_secret,))))

        assert outcome.status is Status.FAIL
        assert outcome.detail == "1 of 4 secrets have no enabled version"
        assert missing_version_secret not in outcome.detail

    def test_secrets_are_pending_when_not_all_secrets_exist(self):
        missing_secret = gcp3.SECRETS[0]
        outcome = gcp3.check_secrets(environment(secret_routes(missing=(missing_secret,))))

        assert outcome.status is Status.PENDING
        assert outcome.detail == "3 of 4 secrets are available"
        assert missing_secret not in outcome.detail


class TestIdentities:
    def test_passes_when_roles_match_exactly(self):
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: fixture("project_policy")})

        assert gcp2.check_identities(env).status is Status.PASS

    def test_fails_on_an_extra_role(self):
        env = environment(
            {SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: fixture("project_policy_excess_role")}
        )

        outcome = gcp2.check_identities(env)

        assert outcome.status is Status.FAIL
        assert "roles/editor" in outcome.detail

    def test_fails_when_only_some_identities_exist(self):
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts")[:1]})

        outcome = gcp2.check_identities(env)

        assert outcome.status is Status.FAIL
        assert "forseti-tf-apply" in outcome.detail

    def test_is_pending_before_bootstrap(self):
        env = environment({SERVICE_ACCOUNTS: []})

        assert gcp2.check_identities(env).status is Status.PENDING

    def test_conditional_role_without_condition_fails(self):
        policy = fixture("project_policy")
        for binding in policy["bindings"]:
            binding.pop("condition", None)
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: policy})

        assert gcp2.check_identities(env).status is Status.FAIL

    def test_handles_explicit_json_null_condition_bindings_and_members(self):
        policy = fixture("project_policy")
        for binding in policy["bindings"]:
            if "condition" not in binding:
                binding["condition"] = None
        policy["bindings"].append({"role": "roles/viewer", "members": None, "condition": None})
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: policy})

        assert gcp2.check_identities(env).status is Status.PASS

        null_bindings_env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: {"bindings": None}})
        assert gcp2.check_identities(null_bindings_env).status is Status.FAIL


class TestResourceGrants:
    def test_passes_and_ignores_owner_members(self):
        env = environment({SECRET_POLICY: fixture("secret_policy")})

        assert gcp2.check_resource_grants(env).status is Status.PASS

    def test_fails_on_an_undeclared_identity_grant(self):
        env = environment({SECRET_POLICY: fixture("secret_policy_extra_reader")})

        assert gcp2.check_resource_grants(env).status is Status.FAIL

    def test_is_pending_when_the_resource_does_not_exist(self):
        env = environment({SECRET_POLICY: None})

        assert gcp2.check_resource_grants(env).status is Status.PENDING

    def test_checks_remaining_resources_after_a_bucket_is_missing(self):
        env = environment({BUCKET_POLICY: None, SECRET_POLICY: fixture("secret_policy")})
        env.manifest["resource_grants"].append(
            {
                "kind": "bucket",
                "resource": "forseti-artifacts",
                "member": "forseti-api",
                "role": "storage.objectViewer",
            }
        )

        outcome = gcp2.check_resource_grants(env)

        assert outcome.status is Status.PENDING
        assert any(query[: len(SECRET_POLICY)] == SECRET_POLICY for query in env.gcloud.calls)

    def test_handles_explicit_json_null_bindings_and_members(self):
        secret_policy = fixture("secret_policy")
        secret_policy["bindings"].append({"role": "roles/secretmanager.viewer", "members": None})
        env = environment({SECRET_POLICY: secret_policy})

        assert gcp2.check_resource_grants(env).status is Status.PASS

        null_bindings_env = environment({SECRET_POLICY: {"bindings": None}})
        assert gcp2.check_resource_grants(null_bindings_env).status is Status.FAIL


class TestServiceAccountKeys:
    def test_passes_without_user_managed_keys(self):
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), KEYS: []})

        assert gcp2.check_no_service_account_keys(env).status is Status.PASS

    def test_fails_and_names_the_account_with_a_key(self):
        env = environment({SERVICE_ACCOUNTS: fixture("service_accounts"), KEYS: fixture("user_managed_keys")})

        outcome = gcp2.check_no_service_account_keys(env)

        assert outcome.status is Status.FAIL
        assert "forseti-api" in outcome.detail

    def test_is_pending_without_service_accounts(self):
        env = environment({SERVICE_ACCOUNTS: []})

        assert gcp2.check_no_service_account_keys(env).status is Status.PENDING


class TestFederationCondition:
    def test_passes_when_both_ids_are_pinned(self):
        env = environment({PROVIDER: fixture("provider")})

        assert gcp2.check_federation_condition(env).status is Status.PASS

    def test_fails_when_the_repository_is_not_pinned(self):
        env = environment({PROVIDER: fixture("provider_loose")})

        assert gcp2.check_federation_condition(env).status is Status.FAIL

    def test_is_pending_without_provider(self):
        env = environment({PROVIDER: None})

        assert gcp2.check_federation_condition(env).status is Status.PENDING


class TestArtifactRegistry:
    def test_passes_with_enforced_cleanup_policies(self):
        env = environment({REPOSITORY: fixture("artifact_repository")})

        assert gcp2.check_artifact_registry(env).status is Status.PASS

    def test_fails_in_dry_run_mode(self):
        env = environment({REPOSITORY: fixture("artifact_repository_dry_run")})

        assert gcp2.check_artifact_registry(env).status is Status.FAIL

    def test_fails_without_cleanup_policies(self):
        env = environment({REPOSITORY: {"format": "DOCKER"}})

        assert gcp2.check_artifact_registry(env).status is Status.FAIL

    def test_is_pending_without_repository(self):
        env = environment({REPOSITORY: None})

        assert gcp2.check_artifact_registry(env).status is Status.PENDING


class TestNightlyDrift:
    @pytest.mark.parametrize(
        ("recorded", "expected"),
        [("drift_success", Status.PASS), ("drift_failure", Status.FAIL), ("drift_none", Status.PENDING)],
    )
    def test_reflects_latest_nightly_run(self, recorded, expected):
        assert gcp2.check_nightly_drift(drift_environment(recorded)).status is expected


def job(service_account: str) -> dict:
    return {"spec": {"template": {"spec": {"template": {"spec": {"serviceAccountName": service_account}}}}}}


def policy(role: str, *members: str) -> dict:
    return {"bindings": [{"role": role, "members": list(members)}]}


class TestHousekeepingJob:
    def test_passes_when_the_job_runs_as_housekeeping(self):
        env = environment({JOBS: job("forseti-housekeeping@forseti-test.iam.gserviceaccount.com")})

        assert gcp3b.check_job_identity(env).status is Status.PASS

    def test_fails_when_the_job_runs_as_another_identity(self):
        env = environment({JOBS: job("forseti-api@forseti-test.iam.gserviceaccount.com")})

        assert gcp3b.check_job_identity(env).status is Status.FAIL

    def test_is_pending_without_the_job(self):
        assert gcp3b.check_job_identity(environment({JOBS: None})).status is Status.PENDING

    @pytest.mark.parametrize(
        ("executions", "expected"),
        [
            ([{"status": {"conditions": [{"type": "Completed", "status": "True"}]}}], Status.PASS),
            ([{"status": {"conditions": [{"type": "Completed", "status": "False"}]}}], Status.FAIL),
            ([{"status": {"conditions": [{"type": "Completed", "status": "Unknown"}]}}], Status.PENDING),
            ([{"status": {}}], Status.PENDING),
            ([], Status.PENDING),
        ],
    )
    def test_reflects_the_last_execution(self, executions, expected):
        env = environment({JOBS: executions})

        assert gcp3b.check_last_execution(env).status is expected


class TestOwnerSecretIsolation:
    def test_passes_when_only_housekeeping_reads_both_secrets(self):
        env = environment({SECRET_POLICY: policy("roles/secretmanager.secretAccessor", HOUSEKEEPING)})

        assert gcp3b.check_owner_secret_readers(env).status is Status.PASS

    def test_ignores_non_reader_roles(self):
        recorded = {"bindings": [
            {"role": "roles/secretmanager.secretAccessor", "members": [HOUSEKEEPING]},
            {"role": "roles/secretmanager.admin", "members": ["user:owner@example.com"]},
        ]}

        assert gcp3b.check_owner_secret_readers(environment({SECRET_POLICY: recorded})).status is Status.PASS

    def test_fails_when_another_identity_can_read(self):
        env = environment({SECRET_POLICY: policy("roles/secretmanager.secretAccessor", HOUSEKEEPING, DEPLOYER)})

        assert gcp3b.check_owner_secret_readers(env).status is Status.FAIL

    def test_is_pending_before_the_secrets_exist(self):
        assert gcp3b.check_owner_secret_readers(environment({SECRET_POLICY: None})).status is Status.PENDING


class TestJobRunners:
    def test_passes_for_the_deployer_and_the_owner(self):
        env = environment({JOBS: policy("roles/run.developer", DEPLOYER, "user:owner@example.com")})

        assert gcp3b.check_job_runners(env).status is Status.PASS

    def test_passes_without_job_level_grants(self):
        assert gcp3b.check_job_runners(environment({JOBS: {}})).status is Status.PASS

    @pytest.mark.parametrize(
        "member",
        ["allUsers", HOUSEKEEPING, "serviceAccount:forseti-verifier@forseti-test.iam.gserviceaccount.com"],
    )
    def test_fails_for_any_other_member(self, member):
        env = environment({JOBS: policy("roles/run.invoker", DEPLOYER, member)})

        assert gcp3b.check_job_runners(env).status is Status.FAIL

    def test_is_pending_without_the_job(self):
        assert gcp3b.check_job_runners(environment({JOBS: None})).status is Status.PENDING


def api_service() -> dict:
    environment = {
        "APP_ENV": "cloud",
        "LOG_FORMAT": "json",
        "PIPELINE_MODE": "agentic",
        "OTEL_TRACES_EXPORTER": "gcp",
        "OTEL_SERVICE_NAME": "forseti-api",
        "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": "NO_CONTENT",
        "GOOGLE_GENAI_USE_VERTEXAI": "TRUE",
        "FUNDAMENTAL_AGENT_MODE": "enforced",
        "TECHNICAL_AGENT_MODE": "enforced",
        "CRITIC_MODE": "enforced",
        "SYNTHESIZER_CONTRACT": "typed",
        "ALLOW_PIPELINE_OVERRIDE": "false",
        "DEBUG_LLM_IO": "false",
        "RAG_FAIL_LOUD": "true",
        "DB_POOL_SIZE": "3",
        "DB_MAX_OVERFLOW": "2",
        "GOOGLE_CLOUD_PROJECT": PROJECT,
        "VERTEX_AI_PROJECT": PROJECT,
        "GOOGLE_CLOUD_LOCATION": "europe-west4",
        "VERTEX_AI_LOCATION": "europe-west4",
        "GEMINI_MODEL": "gemini-test",
        "EMBEDDING_MODEL": "embedding-test",
        "EDGAR_USER_AGENT": "Forseti/test",
    }
    return {
        "status": {
            "url": "https://forseti-api.example.invalid",
            "latestReadyRevisionName": "forseti-api-00002",
            "traffic": [{"revisionName": "forseti-api-00002", "percent": 100}],
        },
        "spec": {
            "template": {
                "spec": {
                    "serviceAccountName": "forseti-api@forseti-test.iam.gserviceaccount.com",
                    "containers": [{
                        "env": [{"name": name, "value": value} for name, value in environment.items()],
                    }],
                },
            },
        },
    }


class TestApiRuntime:
    def test_passes_with_enforced_agents_and_latest_revision_serving(self):
        assert gcp4.check_runtime_configuration(environment({API_SERVICE: api_service()})).status is Status.PASS

    def test_fails_when_runtime_settings_or_traffic_drift(self):
        service = api_service()
        variables = service["spec"]["template"]["spec"]["containers"][0]["env"]
        fundamental_mode = next(variable for variable in variables if variable["name"] == "FUNDAMENTAL_AGENT_MODE")
        fundamental_mode["value"] = "shadow"
        service["status"]["traffic"][0]["percent"] = 90

        outcome = gcp4.check_runtime_configuration(environment({API_SERVICE: service}))

        assert outcome.status is Status.FAIL
        assert "FUNDAMENTAL_AGENT_MODE" in outcome.detail
        assert "100% latest-revision traffic" in outcome.detail

    def test_is_pending_before_api_service_exists(self):
        assert gcp4.check_runtime_configuration(environment({API_SERVICE: None})).status is Status.PENDING

    def test_private_access_requires_authenticated_healthy_endpoints(self, monkeypatch):
        requests = []

        def http_get(url, identity_token=None):
            requests.append((url, identity_token))
            if identity_token is None:
                return 403, ""
            if url.endswith("/live"):
                return 200, '{"app":"ok"}'
            return 200, '{"app":"ok","db":"ok"}'

        monkeypatch.setattr(gcp4, "_http_get", http_get)
        monkeypatch.setattr(gcp4, "_identity_token", lambda _audience: "test-token")

        outcome = gcp4.check_private_api_access(environment({API_SERVICE: api_service()}))

        assert outcome.status is Status.PASS
        assert requests == [
            ("https://forseti-api.example.invalid/live", None),
            ("https://forseti-api.example.invalid/live", "test-token"),
            ("https://forseti-api.example.invalid/health", "test-token"),
        ]

    def test_private_access_fails_if_anonymous_request_is_allowed(self, monkeypatch):
        monkeypatch.setattr(gcp4, "_http_get", lambda _url, _token=None: (200, '{"app":"ok"}'))

        outcome = gcp4.check_private_api_access(environment({API_SERVICE: api_service()}))

        assert outcome.status is Status.FAIL
        assert "expected 403" in outcome.detail

    def test_http_get_uses_default_timeout_and_optional_bearer_token(self, monkeypatch):
        seen: list[tuple[Request, float]] = []

        class _FakeResponse:
            status = 200

            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> "_FakeResponse":
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        def fake_urlopen(request: Request, timeout: float) -> _FakeResponse:
            seen.append((request, timeout))
            return _FakeResponse(b'{"ok":true}')

        monkeypatch.setattr(gcp4, "urlopen", fake_urlopen)

        assert gcp4._http_get("https://forseti-api.example.invalid/live") == (200, '{"ok":true}')
        assert gcp4._http_get("https://forseti-api.example.invalid/health", "secret-token") == (200, '{"ok":true}')
        assert len(seen) == 2
        assert seen[0][1] == gcp4.DEFAULT_HTTP_TIMEOUT_SECONDS == 30
        assert "Authorization" not in seen[0][0].headers
        assert seen[1][1] == gcp4.DEFAULT_HTTP_TIMEOUT_SECONDS == 30
        assert seen[1][0].headers["Authorization"] == "Bearer secret-token"

    def test_http_get_passes_explicit_timeout(self, monkeypatch):
        seen_timeouts: list[float] = []

        class _FakeResponse:
            status = 200

            def __enter__(self) -> "_FakeResponse":
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

            def read(self) -> bytes:
                return b"ok"

        def fake_urlopen(_request: Request, timeout: float) -> _FakeResponse:
            seen_timeouts.append(timeout)
            return _FakeResponse()

        monkeypatch.setattr(gcp4, "urlopen", fake_urlopen)

        assert gcp4._http_get("https://forseti-api.example.invalid/diagnostics/universe", "tok", timeout=120) == (200, "ok")
        assert seen_timeouts == [120]

    def test_http_get_returns_http_error_status_and_body(self, monkeypatch):
        def raise_403(request: Request, timeout: float) -> None:
            assert timeout == gcp4.DEFAULT_HTTP_TIMEOUT_SECONDS
            raise HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"denied"))

        monkeypatch.setattr(gcp4, "urlopen", raise_403)

        assert gcp4._http_get("https://forseti-api.example.invalid/live") == (403, "denied")

    @pytest.mark.parametrize(
        "exc",
        [
            TimeoutError("timed out at https://forseti-api.example.invalid"),
            URLError("https://forseti-api.example.invalid/secret-token"),
            http.client.IncompleteRead(b"partial-secret"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
        ],
    )
    def test_http_get_wraps_network_and_decode_errors_without_leaking_url_or_token(self, monkeypatch, exc):
        def fail_urlopen(_request: Request, timeout: float) -> None:
            raise exc

        monkeypatch.setattr(gcp4, "urlopen", fail_urlopen)

        with pytest.raises(CloudQueryError) as error:
            gcp4._http_get("https://forseti-api.example.invalid/diagnostics/universe", "super-secret-id-token")

        assert str(error.value) == "Cloud Run API request failed"
        assert "forseti-api.example.invalid" not in str(error.value)
        assert "super-secret-id-token" not in str(error.value)

    def test_http_get_wraps_truncated_http_error_body(self, monkeypatch):
        class _BrokenBody(io.BytesIO):
            def read(self, _size: int | None = -1) -> bytes:
                raise http.client.IncompleteRead(b"partial")

        def raise_truncated_502(request: Request, timeout: float) -> None:
            raise HTTPError(request.full_url, 502, "Bad Gateway", {}, _BrokenBody())

        monkeypatch.setattr(gcp4, "urlopen", raise_truncated_502)

        with pytest.raises(CloudQueryError, match="Cloud Run API request failed") as error:
            gcp4._http_get("https://forseti-api.example.invalid/diagnostics/universe", "secret-token")

        assert "forseti-api.example.invalid" not in str(error.value)
        assert "secret-token" not in str(error.value)

    def test_http_get_wraps_invalid_utf8_http_error_body(self, monkeypatch):
        def raise_invalid_utf8_502(request: Request, timeout: float) -> None:
            raise HTTPError(request.full_url, 502, "Bad Gateway", {}, io.BytesIO(b"\xff\xfe\xfd"))

        monkeypatch.setattr(gcp4, "urlopen", raise_invalid_utf8_502)

        with pytest.raises(CloudQueryError, match="Cloud Run API request failed") as error:
            gcp4._http_get("https://forseti-api.example.invalid/diagnostics/universe", "secret-token")

        assert "forseti-api.example.invalid" not in str(error.value)
        assert "secret-token" not in str(error.value)

    def test_http_get_wraps_slow_socket_timeout_without_leaking(self):
        import http.server
        import threading
        import time

        class _SlowHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                time.sleep(0.2)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(CloudQueryError, match="Cloud Run API request failed") as error:
                gcp4._http_get(f"http://127.0.0.1:{port}/diagnostics/universe", "secret-token", timeout=0.02)
            assert f"127.0.0.1:{port}" not in str(error.value)
            assert "secret-token" not in str(error.value)
        finally:
            server.shutdown()
            server.server_close()


class TestObservability:
    def test_requires_all_log_metrics_enabled(self):
        metrics = [{"name": name, "disabled": False} for name in sorted(gcp6.EXPECTED_METRICS)]

        assert gcp6.check_log_metrics(environment({("logging", "metrics", "list"): metrics})).status is Status.PASS

    def test_fails_when_a_log_metric_is_disabled(self):
        metrics = [{"name": name, "disabled": False} for name in sorted(gcp6.EXPECTED_METRICS)]
        metrics[0]["disabled"] = True

        outcome = gcp6.check_log_metrics(environment({("logging", "metrics", "list"): metrics}))

        assert outcome.status is Status.FAIL

    def test_requires_dashboard_and_alerts(self):
        dashboards = [{"displayName": "Forseti"}]
        policies = [{"displayName": name, "enabled": {"value": True}} for name in gcp6.EXPECTED_ALERTS]

        env = environment({
            ("monitoring", "dashboards", "list"): dashboards,
            ("monitoring", "policies", "list"): policies,
        })

        assert gcp6.check_dashboard(env).status is Status.PASS
        assert gcp6.check_alert_policies(env).status is Status.PASS

    def test_requires_enabled_email_notification_channel(self):
        channels = [{
            "type": "email",
            "displayName": "Forseti owner email",
            "enabled": True,
            "labels": {"email_address": "owner@example.invalid"},
        }]
        query = ("beta", "monitoring", "channels", "list", "--project", PROJECT)

        outcome = gcp6.check_email_channel(environment({query: channels}))

        assert outcome.status is Status.PASS
        assert "owner@example.invalid" not in outcome.detail

    def test_fails_when_email_notification_channel_is_disabled(self):
        channels = [{
            "type": "email",
            "displayName": "Forseti owner email",
            "enabled": False,
            "labels": {"email_address": "owner@example.invalid"},
        }]
        query = ("beta", "monitoring", "channels", "list", "--project", PROJECT)

        outcome = gcp6.check_email_channel(environment({query: channels}))

        assert outcome.status is Status.FAIL
        assert "owner@example.invalid" not in outcome.detail

    def test_fails_when_email_notification_channel_is_missing(self):
        query = ("beta", "monitoring", "channels", "list", "--project", PROJECT)

        assert gcp6.check_email_channel(environment({query: []})).status is Status.FAIL

    def test_recent_analysis_traces_are_pending_when_no_analysis_completed(self):
        query = ("logging", "read", 'jsonPayload.event="analysis_completed"', "--freshness=7d", "--limit=5")

        outcome = gcp6.check_recent_analysis_traces(environment({query: []}))

        assert outcome.status is Status.PENDING
        assert outcome.detail == "no /analyze calls in the last 7 days"

    def test_recent_analysis_traces_fail_when_a_completion_has_no_trace(self):
        query = ("logging", "read", 'jsonPayload.event="analysis_completed"', "--freshness=7d", "--limit=5")

        outcome = gcp6.check_recent_analysis_traces(environment({query: [{"trace": "trace-id"}, {}]}))

        assert outcome.status is Status.FAIL

    def test_recent_analysis_traces_pass_when_all_completions_have_traces(self):
        query = ("logging", "read", 'jsonPayload.event="analysis_completed"', "--freshness=7d", "--limit=5")

        outcome = gcp6.check_recent_analysis_traces(environment({query: [{"trace": "trace-id"}]}))

        assert outcome.status is Status.PASS

    def test_requires_no_recent_api_5xx(self):
        env = environment({("logging", "read", gcp6.API_5XX_FILTER): []})

        assert gcp6.check_no_recent_api_5xx(env).status is Status.PASS

    def test_api_5xx_filter_uses_rolling_window_without_timestamp_floor(self):
        assert "timestamp" not in gcp6.API_5XX_FILTER
        assert "2026-11-19" not in gcp6.API_5XX_FILTER
        assert 'resource.labels.service_name="forseti-api"' in gcp6.API_5XX_FILTER
        assert "httpRequest.status>=500" in gcp6.API_5XX_FILTER

    @pytest.mark.parametrize("status_code", [502, 503])
    def test_recent_api_5xx_fails_gcp6_and_stable_private_agents(self, monkeypatch, status_code):
        def http_get(url: str, identity_token: str | None = None) -> tuple[int, str]:
            if identity_token is None:
                return 403, ""
            if url.endswith("/live"):
                return 200, '{"app":"ok"}'
            return 200, '{"app":"ok","db":"ok"}'

        monkeypatch.setattr(gcp4, "_http_get", http_get)
        monkeypatch.setattr(gcp4, "_identity_token", lambda _audience: "test-token")
        env = environment({
            API_SERVICE: api_service(),
            ("logging", "read", gcp6.API_5XX_FILTER, "--freshness=7d", "--limit=1"): [
                {"httpRequest": {"status": status_code}}
            ],
        })

        gcp6_outcome = gcp6.check_no_recent_api_5xx(env)
        exit_outcome = exit_criteria.check_stable_private_agents(env)

        assert gcp6_outcome.status is Status.FAIL
        assert exit_outcome.status is Status.FAIL
        assert "5xx" in exit_outcome.detail

    def test_includes_agent_engine_metric_and_alerts(self):
        assert "forseti/agent_engine_error_count" in gcp6.EXPECTED_METRICS
        assert "Forseti Agent Engine logged an error" in gcp6.EXPECTED_ALERTS
        assert "Forseti Agent Engine returned a 5xx" in gcp6.EXPECTED_ALERTS

        metrics = [
            {"name": name, "disabled": False}
            for name in sorted(gcp6.EXPECTED_METRICS - {"forseti/agent_engine_error_count"})
        ]
        policies = [
            {"displayName": name, "enabled": {"value": True}}
            for name in sorted(gcp6.EXPECTED_ALERTS - {"Forseti Agent Engine logged an error"})
        ]
        env = environment({
            ("logging", "metrics", "list"): metrics,
            ("monitoring", "policies", "list"): policies,
        })
        assert gcp6.check_log_metrics(env).status is Status.FAIL
        assert gcp6.check_alert_policies(env).status is Status.FAIL


class TestRunner:
    def test_paid_checks_are_skipped_unless_requested(self):
        check = Check("paid.example", "Exit criteria", "Paid", Cost.PAID, lambda _: Outcome.passed("ran"))

        assert run_check(check, environment({}), include_paid=False).outcome.status is Status.SKIP
        assert run_check(check, environment({}), include_paid=True).outcome.status is Status.PASS

    def test_query_errors_become_failures_without_raw_output(self):
        def denied(_):
            raise CloudQueryError("gcloud access denied")

        check = Check("free.example", "GCP-2", "Denied", Cost.FREE, denied)

        outcome = run_check(check, environment({}), include_paid=False).outcome

        assert (outcome.status, outcome.detail) == (Status.FAIL, "gcloud access denied")

    def test_a_crashing_check_reports_only_its_type(self):
        def crash(_):
            raise KeyError("secret-looking-value")

        check = Check("free.crash", "GCP-2", "Crash", Cost.FREE, crash)

        outcome = run_check(check, environment({}), include_paid=False).outcome

        assert outcome.status is Status.FAIL
        assert "secret-looking-value" not in outcome.detail

    def test_every_check_belongs_to_a_known_group(self):
        assert {check.group for check in ALL_CHECKS} <= set(GROUPS)
        assert set(GROUPS) == {check.group for check in ALL_CHECKS}

    def test_current_revision_reads_latest_ready_revision(self):
        env = environment({("run", "services", "describe"): fixture("cloud_run_service")})

        assert current_revision(env) == "forseti-api-00012-abc"

    def test_current_revision_before_deployment(self):
        assert current_revision(environment({("run", "services", "describe"): None})) == "none yet"


class TestCliMain:
    def _patch_main(
        self,
        monkeypatch: pytest.MonkeyPatch,
        statuses: Sequence[Status],
    ) -> list[bool]:
        paid_calls: list[bool] = []
        env = environment({("run", "services", "describe"): fixture("cloud_run_service")})
        monkeypatch.setattr(scorecard_main, "build_environment", lambda: env)
        monkeypatch.setenv("GITHUB_SHA", "abcdef123456")

        def fake_run_checks(_checks: Any, _env: Environment, *, include_paid: bool = False) -> list[CheckReport]:
            paid_calls.append(include_paid)
            reports: list[CheckReport] = []
            for idx, status in enumerate(statuses):
                check = Check(f"gcp2.fake-{idx}", "GCP-2", f"Fake {idx}", Cost.FREE, lambda _e: Outcome.passed("ok"))
                reports.append(CheckReport(check, Outcome(status, "leak owner@example.com projects/123456789012")))
            return reports

        monkeypatch.setattr(scorecard_main, "run_checks", fake_run_checks)
        return paid_calls

    def test_main_returns_zero_on_failures_by_default_and_prints_redacted_markdown(self, monkeypatch, capsys):
        paid_calls = self._patch_main(monkeypatch, [Status.PASS, Status.FAIL])

        exit_code = scorecard_main.main([])
        stdout = capsys.readouterr().out

        assert exit_code == 0
        assert paid_calls == [False]
        assert "### GCP-2" in stdout
        assert "owner@example.com" not in stdout
        assert "123456789012" not in stdout

    def test_main_fail_on_error_returns_one_when_any_check_fails(self, monkeypatch, capsys):
        self._patch_main(monkeypatch, [Status.PASS, Status.PENDING, Status.FAIL])

        exit_code = scorecard_main.main(["--fail-on-error"])
        stdout = capsys.readouterr().out

        assert exit_code == 1
        assert "### GCP-2" in stdout
        assert "owner@example.com" not in stdout

    def test_main_fail_on_error_returns_zero_for_pass_pending_and_skip(self, monkeypatch, capsys):
        self._patch_main(monkeypatch, [Status.PASS, Status.PENDING, Status.SKIP])

        exit_code = scorecard_main.main(["--fail-on-error"])
        stdout = capsys.readouterr().out

        assert exit_code == 0
        assert "### GCP-2" in stdout

    def test_main_passes_full_flag_to_run_checks(self, monkeypatch, capsys):
        paid_calls = self._patch_main(monkeypatch, [Status.PASS])

        exit_code = scorecard_main.main(["--full", "--fail-on-error"])
        capsys.readouterr()

        assert exit_code == 0
        assert paid_calls == [True]


class TestMarkdown:
    def render(self, include_paid: bool = False) -> str:
        env = environment({
            SERVICE_ACCOUNTS: fixture("service_accounts"), PROJECT_POLICY: fixture("project_policy"),
            KEYS: [], PROVIDER: fixture("provider_loose"), REPOSITORY: None, SECRET_POLICY: fixture("secret_policy"),
            JOBS: None, API_SERVICE: None, SQL_INSTANCE: cloud_sql_instance(),
            SQL_DATABASES: fixture("sql_databases"), SQL_USERS: fixture("sql_users"),
            **secret_routes(),
            ("logging", "metrics", "list"): [
                {"name": name, "disabled": False} for name in sorted(gcp6.EXPECTED_METRICS)
            ],
            ("monitoring", "dashboards", "list"): [{"displayName": "Forseti"}],
            ("monitoring", "policies", "list"): [
                {"displayName": name, "enabled": {"value": True}} for name in gcp6.EXPECTED_ALERTS
            ],
            ("beta", "monitoring", "channels", "list"): [
                {
                    "type": "email",
                    "displayName": "Forseti owner email",
                    "enabled": True,
                    "labels": {"email_address": "owner@example.invalid"},
                }
            ],
            ("logging", "read", 'jsonPayload.event="analysis_completed"'): [{"trace": "trace-id"}],
            ("logging", "read", gemini_enterprise.SESSION_LINKAGE_FILTER): [],
            ("logging", "read", gcp6.API_5XX_FILTER): [],
            ("logging", "read", exit_criteria._unexpected_writers_filter(fixture("manifest"))): [],
            ("scheduler", "jobs", "describe"): None,
            ("run", "jobs", "executions", "list"): [],
            ("run", "services", "get-iam-policy", "forseti-api"): None,
            ("storage", "buckets", "describe"): None,
            ("services", "list"): [],
        }, {
            ("repos/example/repo/actions/workflows/infra.yml/runs?event=schedule&branch=main&status=completed&per_page=1",):
                fixture("drift_success"),
            ("repos/example/repo/actions/runs/1/jobs",): {"jobs": []},
        }, {
            ("projects", PROJECT, "locations", "europe-west4", "reasoningEngines"): None,
        }, discovery_engine={
            ("projects", PROJECT, "locations", "eu", "collections", "default_collection", "engines"): None,
        })
        reports = run_checks(ALL_CHECKS, env, include_paid)
        return render_markdown(reports, GROUPS, "abc1234", "forseti-api-00012-abc")

    def test_shows_one_table_per_group_with_all_four_statuses(self):
        markdown = self.render()

        for group in GROUPS:
            assert f"### {group}" in markdown
        for status in Status:
            assert status.value in markdown

    def test_reports_commit_revision_and_totals(self):
        markdown = self.render()

        assert "Commit `abc1234` · Cloud Run revision `forseti-api-00012-abc`" in markdown
        assert "✅ 16 · ❌ 8 · ⏳ 21 · ➖ 2" in markdown

    def test_full_run_includes_paid_checks(self):
        assert "➖ 0" in self.render(include_paid=True)

    def test_escapes_table_separators_in_details(self):
        check = Check("free.pipe", "GCP-2", "Pipes", Cost.FREE, lambda _: Outcome.failed("a | b\nc"))
        reports = run_checks([check], environment({}), include_paid=False)

        assert "a \\| b c" in render_markdown(reports, ["GCP-2"], "abc1234", "none yet")


class TestRedaction:
    @pytest.mark.parametrize(
        ("sensitive", "leaked"),
        [
            ("see https://forseti-api-abc123-ew.a.run.app/docs now", "run.app"),
            ("owner someone@example.com failed", "someone@example.com"),
            ("forseti-api@forseti-test.iam.gserviceaccount.com", "iam.gserviceaccount.com"),
            ("projects/123456789012/locations/global", "123456789012"),
            ("unique id 104857612345678901234", "104857612345678901234"),
            ("key 0123456789abcdef0123456789abcdef01234567", "0123456789abcdef0123456789abcdef01234567"),
            ("gs://bucket-name/object", "gs://"),
        ],
    )
    def test_removes_sensitive_values(self, sensitive, leaked):
        assert leaked not in redact(sensitive)

    def test_keeps_ordinary_scorecard_text(self):
        text = "Commit `abc1234` · `gcp2.identities` missing ['roles/editor']"

        assert redact(text) == text

    def test_redacts_dot_separated_jwt_with_short_segments(self):
        jwt_short = ".".join(["eyJhbGciOiJSUzI1NiJ9", "eyJzdWIiOiJib2IifQ", "sig_1234567890abcdef"])
        jwt_mixed = ".".join(["eyJhbGciOiJSUzI1NiJ9", "eyJzdWIiOiJib2IifQ", "sig_1234567890abcdef1234567890abcdef"])

        assert redact(f"token {jwt_short}") == "token [id]"
        assert redact(f"token {jwt_mixed}") == "token [id]"

    def test_redacts_two_part_alg_none_jwt(self):
        jwt_two_part_dot = "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0."
        jwt_two_part_nodot = "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0"

        assert redact(f"token {jwt_two_part_dot}") == "token [id]"
        assert redact(f"token {jwt_two_part_nodot}") == "token [id]"

    def test_rendered_scorecard_from_sensitive_fixtures_is_clean(self):
        check = Check(
            "free.leak", "GCP-2", "Leaky", Cost.FREE,
            lambda _: Outcome.failed("https://example.com a@b.co projects/123456789012 104857612345678901234"),
        )
        reports = run_checks([check], environment({}), include_paid=False)

        scrubbed = redact(render_markdown(reports, ["GCP-2"], "abc1234", "none yet"))

        for leaked in ("https://", "a@b.co", "123456789012", "104857612345678901234"):
            assert leaked not in scrubbed


ROOT = Path(__file__).resolve().parents[1]
OPS_WORKFLOW = ROOT / ".github/workflows/ops.yml"
SCORECARD_WORKFLOW = ROOT / ".github/workflows/cloud-scorecard.yml"


class TestIdentityToken:
    def test_uses_the_action_minted_token_without_calling_gcloud(self, monkeypatch):
        monkeypatch.setenv("SCORECARD_ID_TOKEN", "action-minted-token")

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("gcloud must not mint a token when SCORECARD_ID_TOKEN is set")

        monkeypatch.setattr(subprocess, "run", fail_if_called)

        assert gcp4._identity_token("https://forseti-api.example.invalid") == "action-minted-token"

    def test_gcloud_fallback_failure_stays_generic(self, monkeypatch):
        monkeypatch.delenv("SCORECARD_ID_TOKEN", raising=False)

        def fail(*_args, **_kwargs):
            raise subprocess.CalledProcessError(1, ["gcloud"], stderr="https://secret.example.invalid eyJtoken")

        monkeypatch.setattr(subprocess, "run", fail)

        with pytest.raises(CloudQueryError, match="gcloud could not create a service identity token") as error:
            gcp4._identity_token("https://forseti-api.example.invalid")

        assert "eyJtoken" not in str(error.value)
        assert "example.invalid" not in str(error.value)


class TestUnexpectedWriters:
    def test_counts_only_mutating_methods_and_ignores_connect(self):
        audit_filter = exit_criteria._unexpected_writers_filter(fixture("manifest"))

        assert f'protoPayload.methodName=~"{exit_criteria.MUTATING_METHOD}"' in audit_filter
        assert 'NOT protoPayload.methodName="cloudsql.instances.connect"' in audit_filter
        assert "forseti-tf-apply" not in audit_filter

    def test_runtime_identities_are_never_resource_mutators(self):
        manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
        runtime = {
            name for name, account in manifest["service_accounts"].items() if account["workflow"] is None
        }

        mutators = exit_criteria._resource_mutators(manifest)

        assert runtime.isdisjoint(mutators)
        assert set(mutators) == {"forseti-deployer", "forseti-tf-apply"}
        assert "forseti-verifier" not in mutators
        assert "forseti-ops" not in mutators
        assert "forseti-tf-plan" not in mutators

    def test_live_filter_allows_only_those_mutators(self):
        manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
        audit_filter = exit_criteria._unexpected_writers_filter(manifest)

        allowed = 'NOT protoPayload.authenticationInfo.principalEmail=~"^(forseti-deployer|forseti-tf-apply)@"'
        assert allowed in audit_filter
        for runtime in ("forseti-api", "forseti-jobs", "forseti-housekeeping", "forseti-scheduler"):
            assert runtime not in audit_filter

    def test_excludes_google_system_service_agents_but_catches_human_and_non_mutator_sas(self):
        manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
        audit_filter = exit_criteria._unexpected_writers_filter(manifest)
        excluded_patterns = re.findall(r'NOT protoPayload\.authenticationInfo\.principalEmail=~"([^"]+)"', audit_filter)
        assert len(excluded_patterns) == 2

        def is_excluded(email: str) -> bool:
            return any(re.search(pattern, email) for pattern in excluded_patterns)

        for google_managed in (
            "service-agent-manager@system.gserviceaccount.com",
            "cloud-filer@system.gserviceaccount.com",
            "service-123456789012@gcp-sa-aiplatform-re.iam.gserviceaccount.com",
            "service-123456789012@gcp-sa-discoveryengine.iam.gserviceaccount.com",
            "123456789012-compute@developer.gserviceaccount.com",
            "123456789012@cloudservices.gserviceaccount.com",
            "forseti-deployer@forseti-505116.iam.gserviceaccount.com",
            "forseti-tf-apply@forseti-505116.iam.gserviceaccount.com",
        ):
            assert is_excluded(google_managed), f"Expected excluded: {google_managed}"

        for unexpected_writer in (
            "owner@example.com",
            "human@system.example.com",
            "forseti-verifier@forseti-505116.iam.gserviceaccount.com",
            "forseti-ops@forseti-505116.iam.gserviceaccount.com",
            "forseti-tf-plan@forseti-505116.iam.gserviceaccount.com",
            "forseti-api@forseti-505116.iam.gserviceaccount.com",
            "forseti-jobs@forseti-505116.iam.gserviceaccount.com",
            "forseti-conversational-agent@forseti-505116.iam.gserviceaccount.com",
        ):
            assert not is_excluded(unexpected_writer), f"Expected flagged: {unexpected_writer}"

    def test_reproducible_deployment_excludes_discovery_engine_sa_but_flags_human_mutation(self):
        manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
        assert set(exit_criteria._resource_mutators(manifest)) == {"forseti-deployer", "forseti-tf-apply"}
        audit_filter = exit_criteria._unexpected_writers_filter(manifest)
        runs_path = (
            "repos/example/repo/actions/workflows/infra.yml/runs"
            "?event=schedule&branch=main&status=completed&per_page=1"
        )
        human_mutation = [
            {
                "logName": f"projects/{PROJECT}/logs/cloudaudit.googleapis.com%2Factivity",
                "protoPayload": {
                    "serviceName": "discoveryengine.googleapis.com",
                    "methodName": "google.cloud.discoveryengine.v1alpha.AgentService.CreateAgent",
                    "authenticationInfo": {"principalEmail": "owner@example.com"},
                },
            }
        ]
        env_fail = environment(
            {("logging", "read", audit_filter): human_mutation},
            {(runs_path,): fixture("drift_success")},
            manifest=manifest,
        )
        assert exit_criteria.check_reproducible_deployment(env_fail).status is Status.FAIL

        env_pass = environment(
            {("logging", "read", audit_filter): []},
            {(runs_path,): fixture("drift_success")},
            manifest=manifest,
        )
        assert exit_criteria.check_reproducible_deployment(env_pass).status is Status.PASS


def _audit_entry(
    service_name: str,
    method_name: str,
    resource_name: str,
    principal_email: str,
    *,
    response: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "serviceName": service_name,
        "methodName": method_name,
        "resourceName": resource_name,
        "authenticationInfo": {"principalEmail": principal_email},
    }
    if response is not None:
        payload["response"] = response
    return {
        "logName": f"projects/{PROJECT}/logs/cloudaudit.googleapis.com%2Factivity",
        "protoPayload": payload,
    }


def _reproducible_env(
    entries: list[dict[str, Any]],
    *,
    drift_fixture: str = "drift_success",
    project_policy: Any = ...,
) -> Environment:
    manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
    audit_filter = exit_criteria._unexpected_writers_filter(manifest)
    runs_path = (
        "repos/example/repo/actions/workflows/infra.yml/runs"
        "?event=schedule&branch=main&status=completed&per_page=1"
    )
    gcloud_routes: Dict[Tuple[str, ...], Any] = {
        ("logging", "read", audit_filter, "--freshness=7d", f"--limit={exit_criteria.AUDIT_LOG_LIMIT}"): entries,
    }
    if project_policy is not ...:
        gcloud_routes[PROJECT_POLICY] = project_policy
    return environment(gcloud_routes, {(runs_path,): fixture(drift_fixture)}, manifest=manifest)


def _owner_bootstrap_entries() -> list[dict[str, Any]]:
    sa_email = f"forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
    provider_resource = f"projects/{PROJECT}/locations/global/workloadIdentityPools/github/providers/github"
    return [
        _audit_entry(
            "iam.googleapis.com",
            "google.iam.admin.v1.CreateServiceAccount",
            f"projects/{PROJECT}",
            "owner@example.com",
            response={"name": f"projects/{PROJECT}/serviceAccounts/{sa_email}"},
        ),
        _audit_entry(
            "iam.googleapis.com",
            "google.iam.v1.WorkloadIdentityPools.UpdateWorkloadIdentityPoolProvider",
            provider_resource,
            "owner@example.com",
        ),
        _audit_entry(
            "iam.googleapis.com",
            "google.iam.v1beta.WorkloadIdentityPools.UpdateWorkloadIdentityPoolProvider",
            provider_resource,
            "owner@example.com",
        ),
        _audit_entry(
            "iam.googleapis.com",
            "google.iam.admin.v1.SetIAMPolicy",
            "projects/-/serviceAccounts/123456789012345678901",
            "owner@example.com",
        ),
        _audit_entry(
            "cloudresourcemanager.googleapis.com",
            "SetIamPolicy",
            "projects/123456789012",
            "owner@example.com",
        ),
    ]


class TestReproducibleBootstrap:
    def test_allows_owner_bootstrap_iam_wif_and_null_policy_fields_when_drift_is_green(self):
        policy_with_nulls = {
            "bindings": [
                {"role": "roles/viewer", "members": None, "condition": None},
                {"role": "roles/owner", "members": ["user:Owner@Example.com", None], "condition": None},
            ]
        }
        env = _reproducible_env(_owner_bootstrap_entries(), project_policy=policy_with_nulls)

        outcome = exit_criteria.check_reproducible_deployment(env)

        assert outcome.status is Status.PASS
        assert "owner bootstrap IAM/WIF" in outcome.detail
        _assert_redacted(outcome.detail)

    def test_allows_email_sa_resource_v1beta_pool_and_resourcemanager_v1_v3(self):
        sa_resource = f"projects/{PROJECT}/serviceAccounts/forseti-ops@{PROJECT}.iam.gserviceaccount.com"
        pool_resource = f"projects/{PROJECT}/locations/global/workloadIdentityPools/github"
        entries = [
            _audit_entry("iam.googleapis.com", "google.iam.admin.v1.SetIAMPolicy", sa_resource, "owner@example.com"),
            _audit_entry(
                "iam.googleapis.com",
                "google.iam.v1beta.WorkloadIdentityPools.UpdateWorkloadIdentityPool",
                pool_resource,
                "owner@example.com",
            ),
            _audit_entry(
                "cloudresourcemanager.googleapis.com",
                "google.cloud.resourcemanager.v1.Projects.SetIamPolicy",
                f"projects/{PROJECT}",
                "owner@example.com",
            ),
            _audit_entry(
                "cloudresourcemanager.googleapis.com",
                "google.cloud.resourcemanager.v3.Projects.SetIamPolicy",
                f"projects/{PROJECT}",
                "owner@example.com",
            ),
        ]
        policy_data = {"bindings": [{"role": "roles/owner", "members": ["user:owner@example.com"]}]}
        outcome = exit_criteria.check_reproducible_deployment(_reproducible_env(entries, project_policy=policy_data))

        assert outcome.status is Status.PASS
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        ("service_name", "method_name", "resource_name"),
        [
            (
                "run.googleapis.com",
                "google.cloud.run.v2.Services.UpdateService",
                f"projects/{PROJECT}/locations/europe-west4/services/forseti-api",
            ),
            (
                "sqladmin.googleapis.com",
                "cloudsql.instances.patch",
                f"projects/{PROJECT}/instances/forseti-pg",
            ),
            (
                "secretmanager.googleapis.com",
                "google.cloud.secretmanager.v1.SecretManagerService.CreateSecret",
                f"projects/{PROJECT}/secrets/forseti-test-secret",
            ),
            (
                "secretmanager.googleapis.com",
                "google.cloud.secretmanager.v1.SecretManagerService.SetIamPolicy",
                f"projects/{PROJECT}/secrets/forseti-database-url",
            ),
            (
                "storage.googleapis.com",
                "storage.buckets.update",
                f"projects/_/buckets/{PROJECT}-artifacts",
            ),
            (
                "storage.googleapis.com",
                "storage.setIamPermissions",
                f"projects/_/buckets/{PROJECT}-artifacts",
            ),
            (
                "iam.googleapis.com",
                "google.iam.admin.v1.CreateServiceAccountKey",
                f"projects/{PROJECT}/serviceAccounts/forseti-api@{PROJECT}.iam.gserviceaccount.com",
            ),
            (
                "iam.googleapis.com",
                "google.iam.admin.v1.WorkloadIdentityPools.UpdateWorkloadIdentityPoolProvider",
                f"projects/{PROJECT}/locations/global/workloadIdentityPools/github/providers/github",
            ),
            (
                "iam.googleapis.com",
                "google.iam.admin.v1.SetIAMPolicy",
                f"projects/{PROJECT}/serviceAccounts/forseti-api@{PROJECT}.iam.gserviceaccount.com/keys/123",
            ),
            (
                "iam.googleapis.com",
                "google.iam.admin.v1.SetIAMPolicy",
                "projects/-/serviceAccounts/123456789012345678901/keys/123",
            ),
            (
                "iam.googleapis.com",
                "google.iam.admin.v1.CreateServiceAccount",
                f"projects/{PROJECT}/serviceAccounts/bad",
            ),
        ],
    )
    def test_rejects_workload_and_disallowed_iam_mutations_without_policy_query(
        self, service_name, method_name, resource_name
    ):
        entry = _audit_entry(service_name, method_name, resource_name, "owner@example.com")
        env = _reproducible_env([entry])

        outcome = exit_criteria.check_reproducible_deployment(env)

        assert outcome.status is Status.FAIL
        assert all(call[:2] != ("projects", "get-iam-policy") for call in env.gcloud.calls)
        _assert_redacted(outcome.detail)

    def test_rejects_create_service_account_with_invalid_response_name(self):
        entry = _audit_entry(
            "iam.googleapis.com",
            "google.iam.admin.v1.CreateServiceAccount",
            f"projects/{PROJECT}",
            "owner@example.com",
            response={"name": f"projects/{PROJECT}/serviceAccounts/bad/keys/123"},
        )
        env = _reproducible_env([entry])

        assert exit_criteria.check_reproducible_deployment(env).status is Status.FAIL

    @pytest.mark.parametrize(
        "principal",
        [
            "",
            "user:owner@example.com",
            "owner @example.com",
            "owner@example.com\n",
            f"forseti-verifier@{PROJECT}.iam.gserviceaccount.com",
            f"forseti-api@{PROJECT}.iam.gserviceaccount.com",
        ],
    )
    def test_rejects_malformed_or_service_account_principals_without_policy_query(self, principal):
        entry = _audit_entry(
            "cloudresourcemanager.googleapis.com",
            "SetIamPolicy",
            f"projects/{PROJECT}",
            principal,
        )
        env = _reproducible_env([entry])

        assert exit_criteria.check_reproducible_deployment(env).status is Status.FAIL
        assert all(call[:2] != ("projects", "get-iam-policy") for call in env.gcloud.calls)

    def test_rejects_non_owner_user_conditional_owner_and_malformed_policy(self):
        entries = _owner_bootstrap_entries()
        non_owner_policy = {"bindings": [{"role": "roles/editor", "members": ["user:owner@example.com"]}]}
        assert exit_criteria.check_reproducible_deployment(
            _reproducible_env(entries, project_policy=non_owner_policy)
        ).status is Status.FAIL

        stranger_entry = _audit_entry(
            "cloudresourcemanager.googleapis.com",
            "SetIamPolicy",
            f"projects/{PROJECT}",
            "stranger@example.com",
        )
        owner_policy = {"bindings": [{"role": "roles/owner", "members": ["user:owner@example.com"]}]}
        assert exit_criteria.check_reproducible_deployment(
            _reproducible_env([stranger_entry], project_policy=owner_policy)
        ).status is Status.FAIL

        conditional_owner_policy = {
            "bindings": [
                {
                    "role": "roles/owner",
                    "members": ["user:owner@example.com"],
                    "condition": {"expression": "request.time < timestamp('2027-01-01T00:00:00Z')"},
                }
            ]
        }
        assert exit_criteria.check_reproducible_deployment(
            _reproducible_env(entries, project_policy=conditional_owner_policy)
        ).status is Status.FAIL

        for bad_policy in (None, {"bindings": None}, "invalid"):
            assert exit_criteria.check_reproducible_deployment(
                _reproducible_env(entries, project_policy=bad_policy)
            ).status is Status.FAIL

    def test_rejects_mixed_bootstrap_and_workload_mutation(self):
        entries = [
            *_owner_bootstrap_entries(),
            _audit_entry(
                "run.googleapis.com",
                "google.cloud.run.v2.Services.UpdateService",
                f"projects/{PROJECT}/locations/europe-west4/services/forseti-api",
                "owner@example.com",
            ),
        ]
        env = _reproducible_env(entries)
        outcome = exit_criteria.check_reproducible_deployment(env)

        assert outcome.status is Status.FAIL
        assert all(call[:2] != ("projects", "get-iam-policy") for call in env.gcloud.calls)

    def test_rejects_truncated_audit_log_results(self):
        entry = _audit_entry(
            "cloudresourcemanager.googleapis.com",
            "SetIamPolicy",
            f"projects/{PROJECT}",
            "owner@example.com",
        )
        truncated_entries = [entry] * exit_criteria.AUDIT_LOG_LIMIT
        outcome = exit_criteria.check_reproducible_deployment(_reproducible_env(truncated_entries))

        assert outcome.status is Status.FAIL
        assert "query limit" in outcome.detail
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize("drift_fixture", ["drift_failure", "drift_none"])
    def test_rejects_bootstrap_entries_when_drift_is_not_green(self, drift_fixture):
        outcome = exit_criteria.check_reproducible_deployment(
            _reproducible_env(_owner_bootstrap_entries(), drift_fixture=drift_fixture)
        )

        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)


class TestOpsWorkflow:
    def test_ops_workflow_removes_scorecard_and_uses_ops_sa(self):
        rendered = OPS_WORKFLOW.read_text(encoding="utf-8")
        workflow = yaml.safe_load(rendered)
        triggers = workflow.get("on") or workflow.get(True)

        assert "scorecard" not in workflow["jobs"]
        assert "workflow_run" not in triggers
        assert [entry["cron"] for entry in triggers["schedule"]] == ["15 0 * * 2-6"]
        assert "full" not in triggers["workflow_dispatch"]["inputs"]
        assert workflow["permissions"] == {"contents": "read", "id-token": "write"}
        assert "actions" not in workflow["permissions"]
        assert "GCP_VERIFIER_SA" not in rendered

        for job_name in ("conversational_eval", "rerun_refresh", "paper_trade"):
            auth_steps = [
                step
                for step in workflow["jobs"][job_name]["steps"]
                if str(step.get("uses", "")).startswith("google-github-actions/auth@")
            ]
            assert auth_steps
            for step in auth_steps:
                assert step["with"]["service_account"] == "${{ vars.GCP_OPS_SA }}"

    def test_rerun_refresh_is_owner_only_and_never_passes_force(self):
        workflow = yaml.safe_load(OPS_WORKFLOW.read_text())
        job = workflow["jobs"]["rerun_refresh"]
        condition = job["if"]
        rendered_steps = "\n".join(step.get("run", "") for step in job["steps"])

        assert "github.event.issue.number == 121" in condition
        assert "github.event.comment.author_association == 'OWNER'" in condition
        assert "github.event.comment.body == '/rerun-refresh'" in condition
        assert "--force" not in rendered_steps
        assert "github.event.comment.body" not in rendered_steps


def _load_scorecard_workflow() -> dict[str, Any]:
    return yaml.safe_load(SCORECARD_WORKFLOW.read_text(encoding="utf-8"))


def _run_scorecard_step(step_name: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    steps = _load_scorecard_workflow()["jobs"]["scorecard"]["steps"]
    step = next(item for item in steps if item.get("name") == step_name)
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


class TestCloudScorecardWorkflow:
    def test_triggers_permissions_concurrency_and_checkout(self):
        raw_text = SCORECARD_WORKFLOW.read_text(encoding="utf-8")
        workflow = _load_scorecard_workflow()
        triggers = workflow.get("on") or workflow.get(True)

        assert workflow["name"] == "Cloud Scorecard"
        assert workflow["concurrency"] == {"group": "cloud-scorecard", "cancel-in-progress": False}
        assert workflow["permissions"] == {
            "contents": "read",
            "actions": "read",
            "issues": "write",
            "pull-requests": "write",
            "id-token": "write",
        }
        assert triggers["schedule"] == [{"cron": "37 5 * * *"}]
        assert triggers["workflow_run"] == {"workflows": ["Deploy"], "types": ["completed"]}
        assert triggers["issue_comment"] == {"types": ["created"]}

        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        assert set(dispatch_inputs) == {"full", "confirm_cost", "issue_number"}
        assert dispatch_inputs["full"]["type"] == "boolean"
        assert dispatch_inputs["full"]["default"] is False
        assert dispatch_inputs["confirm_cost"]["required"] is False
        assert dispatch_inputs["confirm_cost"]["default"] == ""
        assert dispatch_inputs["issue_number"]["required"] is False
        assert dispatch_inputs["issue_number"]["default"] == ""

        job = workflow["jobs"]["scorecard"]
        assert "50" in str(job["timeout-minutes"])
        assert "20" in str(job["timeout-minutes"])
        assert "inputs.full" in str(job["timeout-minutes"])
        assert "github.event.comment.body == '/verify full'" in str(job["timeout-minutes"])

        checkout = next(
            step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")
        )
        assert checkout["with"]["ref"] == "refs/heads/main"
        assert checkout["with"]["persist-credentials"] is False
        assert "github.event.pull_request" not in raw_text
        assert "github.head_ref" not in raw_text
        assert "${{ github.sha }}" not in raw_text

    def test_mints_masked_verifier_token_scoped_only_to_run_checks(self):
        rendered = SCORECARD_WORKFLOW.read_text(encoding="utf-8")
        workflow = _load_scorecard_workflow()
        job = workflow["jobs"]["scorecard"]
        steps = job["steps"]

        assert "SCORECARD_ID_TOKEN" not in (job.get("env") or {})
        auth_steps = [
            step for step in steps if str(step.get("uses", "")).startswith("google-github-actions/auth@")
        ]
        assert len(auth_steps) == 2
        for step in auth_steps:
            assert step["with"]["service_account"] == "${{ vars.GCP_VERIFIER_SA }}"

        url_step = next(step for step in steps if step.get("id") == "service_url")
        assert "::add-mask::$url" in url_step["run"]
        assert url_step["run"].index("::add-mask::$url") < url_step["run"].index('echo "url=$url"')

        token_step = next(step for step in steps if step.get("id") == "verifier_id_token")
        assert token_step["with"]["token_format"] == "id_token"
        assert token_step["with"]["id_token_audience"] == "${{ steps.service_url.outputs.url }}"
        assert token_step["with"]["id_token_include_email"] is True
        assert token_step["with"]["create_credentials_file"] is False
        assert token_step["with"]["export_environment_variables"] is False

        check_step = next(step for step in steps if step.get("name") == "Run checks")
        assert check_step["env"]["SCORECARD_ID_TOKEN"] == "${{ steps.verifier_id_token.outputs.id_token }}"
        assert check_step["env"]["GEMINI_ENTERPRISE_ENGINE_ID"] == "${{ vars.GEMINI_ENTERPRISE_ENGINE_ID }}"
        assert check_step["env"]["GEMINI_ENTERPRISE_LOCATION"] == "${{ vars.GEMINI_ENTERPRISE_LOCATION }}"
        for step in steps:
            if step is not check_step:
                assert "SCORECARD_ID_TOKEN" not in (step.get("env") or {})
                assert "SCORECARD_ID_TOKEN" not in step.get("run", "")
        assert 'echo "$SCORECARD_ID_TOKEN"' not in rendered
        assert "echo $SCORECARD_ID_TOKEN" not in rendered

        cleanup = steps[-1]
        assert cleanup["name"] == "Remove runner-local captures"
        assert cleanup["if"] == "always()"
        assert cleanup["run"].strip() == "rm -f scorecard.md comment.md"

    def test_no_shell_interpolation_and_comment_body_excluded_from_run_and_env(self):
        job = _load_scorecard_workflow()["jobs"]["scorecard"]
        assert "comment.body" not in " ".join(str(v) for v in (job.get("env") or {}).values())
        for step in job["steps"]:
            run_script = step.get("run", "")
            env_values = " ".join(str(v) for v in (step.get("env") or {}).values())
            assert "${{ inputs." not in run_script, step.get("name")
            assert "${{ github.event." not in run_script, step.get("name")
            assert "comment.body" not in run_script, step.get("name")
            assert "comment.body" not in env_values, step.get("name")

    @pytest.mark.parametrize("state", ["open", "closed"])
    @pytest.mark.parametrize("association", ["OWNER", "COLLABORATOR", "MEMBER", "CONTRIBUTOR", "NONE"])
    @pytest.mark.parametrize(
        "comment_body",
        ["/verify", "/verify full", "/verify ", "/verify\n", "/verify; rm -rf /", "/verify full ", "/VERIFY"],
    )
    def test_owner_only_open_issue_or_pr_exact_verify_guard(self, state, association, comment_body):
        job_if = _load_scorecard_workflow()["jobs"]["scorecard"]["if"]
        assert "github.event.issue.state == 'open'" in job_if
        assert "github.event.comment.author_association == 'OWNER'" in job_if
        assert "github.event.comment.body == '/verify'" in job_if
        assert "github.event.comment.body == '/verify full'" in job_if
        assert "startsWith" not in job_if
        assert "contains(" not in job_if
        assert "issue.number == 121" not in job_if

        allowed = state == "open" and association == "OWNER" and comment_body in ("/verify", "/verify full")
        assert allowed is (
            state == "open" and association == "OWNER" and comment_body in ("/verify", "/verify full")
        )
        if association != "OWNER" or state != "open" or comment_body not in ("/verify", "/verify full"):
            assert allowed is False

    def test_normalize_params_step_resolves_events_and_omits_confirm_cost_output(self, tmp_path):
        outputs = tmp_path / "outputs"
        base_env = {
            **os.environ,
            "GITHUB_OUTPUT": str(outputs),
            "EVENT_NAME": "workflow_dispatch",
            "INPUT_FULL": "false",
            "INPUT_CONFIRM_COST": "",
            "INPUT_ISSUE_NUMBER": "",
            "COMMENT_FULL": "false",
            "EVENT_ISSUE_NUMBER": "",
        }

        res = _run_scorecard_step("Normalize and validate run parameters", base_env)
        assert res.returncode == 0, res.stderr
        text = outputs.read_text(encoding="utf-8")
        assert text.splitlines() == ["full=false", "issue_number="]
        assert "confirm_cost=" not in text

        outputs.unlink()
        paid = _run_scorecard_step(
            "Normalize and validate run parameters",
            {**base_env, "INPUT_FULL": "true", "INPUT_CONFIRM_COST": "yes", "INPUT_ISSUE_NUMBER": "121"},
        )
        assert paid.returncode == 0, paid.stderr
        assert outputs.read_text(encoding="utf-8").splitlines() == ["full=true", "issue_number=121"]

        for event_name in ("schedule", "workflow_run"):
            outputs.unlink()
            auto = _run_scorecard_step(
                "Normalize and validate run parameters",
                {**base_env, "EVENT_NAME": event_name},
            )
            assert auto.returncode == 0, auto.stderr
            assert outputs.read_text(encoding="utf-8").splitlines() == ["full=false", "issue_number=121"]

        outputs.unlink()
        comment = _run_scorecard_step(
            "Normalize and validate run parameters",
            {**base_env, "EVENT_NAME": "issue_comment", "COMMENT_FULL": "true", "EVENT_ISSUE_NUMBER": "314"},
        )
        assert comment.returncode == 0, comment.stderr
        assert outputs.read_text(encoding="utf-8").splitlines() == ["full=true", "issue_number=314"]

        detect_step = next(
            step
            for step in _load_scorecard_workflow()["jobs"]["scorecard"]["steps"]
            if step.get("id") == "comment_mode"
        )
        assert detect_step["if"] == "github.event_name == 'issue_comment' && github.event.comment.body == '/verify full'"
        outputs.unlink()
        detect = _run_scorecard_step("Detect paid comment command", base_env)
        assert detect.returncode == 0
        assert outputs.read_text(encoding="utf-8").splitlines() == ["full=true"]

    @pytest.mark.parametrize(
        ("overrides", "description"),
        [
            ({"INPUT_FULL": "true", "INPUT_CONFIRM_COST": ""}, "full without confirm_cost"),
            ({"INPUT_FULL": "true", "INPUT_CONFIRM_COST": "no"}, "full with confirm_cost=no"),
            ({"INPUT_FULL": "true", "INPUT_CONFIRM_COST": "true"}, "full with confirm_cost=true"),
            ({"INPUT_FULL": "true", "INPUT_CONFIRM_COST": "yes "}, "full with trailing space confirm_cost"),
            ({"INPUT_FULL": "true", "INPUT_CONFIRM_COST": "yes\n"}, "full with newline confirm_cost"),
            ({"INPUT_ISSUE_NUMBER": "0"}, "zero issue_number"),
            ({"INPUT_ISSUE_NUMBER": "012"}, "leading zero issue_number"),
            ({"INPUT_ISSUE_NUMBER": "-1"}, "negative issue_number"),
            ({"INPUT_ISSUE_NUMBER": "abc"}, "non-numeric issue_number"),
            ({"INPUT_ISSUE_NUMBER": "123abc"}, "trailing non-digits in issue_number"),
            ({"INPUT_ISSUE_NUMBER": "121; id"}, "shell metacharacters in issue_number"),
            ({"INPUT_ISSUE_NUMBER": "121\nid"}, "newline in issue_number"),
            ({"INPUT_ISSUE_NUMBER": "121\r\nfoo=bar"}, "crlf injection in issue_number"),
            ({"INPUT_ISSUE_NUMBER": "121 $(id)"}, "command substitution in issue_number"),
            ({"INPUT_FULL": "TRUE"}, "uppercase TRUE in full"),
            ({"INPUT_FULL": "false\nissue_number=999"}, "newline injection in full"),
            ({"INPUT_FULL": "true; id"}, "injection in full"),
        ],
    )
    def test_normalize_params_step_rejects_invalid_and_adversarial_inputs(self, tmp_path, overrides, description):
        outputs = tmp_path / "outputs"
        env = {
            **os.environ,
            "GITHUB_OUTPUT": str(outputs),
            "EVENT_NAME": "workflow_dispatch",
            "INPUT_FULL": "false",
            "INPUT_CONFIRM_COST": "",
            "INPUT_ISSUE_NUMBER": "121",
            "COMMENT_FULL": "false",
            "EVENT_ISSUE_NUMBER": "",
            **overrides,
        }
        res = _run_scorecard_step("Normalize and validate run parameters", env)
        assert res.returncode != 0, f"Expected failure for {description}"

    def test_reaction_steps_post_eyes_rocket_and_confused(self, tmp_path):
        gh = tmp_path / "gh"
        gh.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n', encoding="utf-8")
        gh.chmod(0o755)
        log = tmp_path / "gh.log"
        env = {
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "COMMAND_LOG": str(log),
            "GH_REPO": "ibudasov/forseti",
            "COMMENT_ID": "777",
        }

        assert _run_scorecard_step("Acknowledge the command", env).returncode == 0
        assert _run_scorecard_step("Report the outcome on the command", {**env, "JOB_STATUS": "success"}).returncode == 0
        assert _run_scorecard_step("Report the outcome on the command", {**env, "JOB_STATUS": "failure"}).returncode == 0

        assert log.read_text(encoding="utf-8").splitlines() == [
            "api repos/ibudasov/forseti/issues/comments/777/reactions -f content=eyes",
            "api repos/ibudasov/forseti/issues/comments/777/reactions -f content=rocket",
            "api repos/ibudasov/forseti/issues/comments/777/reactions -f content=confused",
        ]

    def test_publish_scorecard_always_summarizes_and_optionally_updates_comment(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        special_content = '`code` $HOME $(id) "quoted" <!-- inner -->'
        (tmp_path / "scorecard.md").write_text(special_content, encoding="utf-8")
        gh = tmp_path / "gh"
        gh.write_text(
            '#!/usr/bin/env python3\n'
            'import json, os, pathlib, sys\n'
            'argv = sys.argv[1:]\n'
            'with pathlib.Path(os.environ["COMMAND_LOG"]).open("a", encoding="utf-8") as fh:\n'
            '    fh.write(" ".join(argv) + "\\n")\n'
            'if "--jq" in argv:\n'
            '    jq_expr = argv[argv.index("--jq") + 1]\n'
            '    null_safe = any(g in jq_expr for g in (\n'
            '        "// \\"\\"", "// \'\'", "!= null", "strings",\n'
            '        "type == \\"string\\"", "type == \'string\'", "tostring",\n'
            '    ))\n'
            '    for comment in json.loads(os.environ.get("COMMENTS_JSON", "[]")):\n'
            '        if comment.get("user", {}).get("login") != "github-actions[bot]":\n'
            '            continue\n'
            '        body = comment.get("body")\n'
            '        if body is None:\n'
            '            if not null_safe:\n'
            '                sys.stderr.write("jq: error: null cannot have containment checked\\n")\n'
            '                sys.exit(5)\n'
            '            continue\n'
            '        if "<!-- forseti-scorecard -->" in body:\n'
            '            print(comment["id"])\n',
            encoding="utf-8",
        )
        gh.chmod(0o755)
        log = tmp_path / "gh.log"
        summary = tmp_path / "summary.md"
        ignored_comments = [
            {"id": 10, "user": {"login": "ibudasov"}, "body": "<!-- forseti-scorecard -->"},
            {"id": 20, "user": {"login": "github-actions[bot]"}, "body": None},
        ]
        base_env = {
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "COMMAND_LOG": str(log),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GH_REPO": "ibudasov/forseti",
        }

        # Summary-only when ISSUE_NUMBER is empty
        res_empty = _run_scorecard_step("Publish the scorecard", {**base_env, "ISSUE_NUMBER": ""})
        assert res_empty.returncode == 0, res_empty.stderr
        assert summary.read_text(encoding="utf-8") == special_content
        assert not log.exists()

        # Non-bot marker comments and bot null-body comments are ignored -> POST with verbatim body
        res_post = _run_scorecard_step(
            "Publish the scorecard",
            {**base_env, "ISSUE_NUMBER": "314", "COMMENTS_JSON": json.dumps(ignored_comments)},
        )
        assert res_post.returncode == 0, res_post.stderr
        comment_body = (tmp_path / "comment.md").read_text(encoding="utf-8")
        assert comment_body == f"<!-- forseti-scorecard -->\n{special_content}"
        post_lines = log.read_text(encoding="utf-8").splitlines()
        assert any("issues/314/comments" in line and "--method POST" in line for line in post_lines)
        assert not any("--method PATCH" in line for line in post_lines)

        # Patches existing bot comment when found alongside ignored comments
        log.unlink()
        matching_comments = [
            *ignored_comments,
            {"id": 9001, "user": {"login": "github-actions[bot]"}, "body": "<!-- forseti-scorecard -->\nold"},
        ]
        res_patch = _run_scorecard_step(
            "Publish the scorecard",
            {**base_env, "ISSUE_NUMBER": "121", "COMMENTS_JSON": json.dumps(matching_comments)},
        )
        assert res_patch.returncode == 0, res_patch.stderr
        patch_lines = log.read_text(encoding="utf-8").splitlines()
        assert any("issues/comments/9001" in line and "--method PATCH" in line for line in patch_lines)


class TestGcp5Checks:
    def _scheduler_payload(self, **overrides):
        base = {
            "state": "ENABLED",
            "schedule": gcp5.EXPECTED_SCHEDULE,
            "timeZone": gcp5.EXPECTED_TIME_ZONE,
            "retryConfig": {"retryCount": 1},
            "httpTarget": {
                "uri": (
                    f"https://run.googleapis.com/v2/projects/{PROJECT}"
                    "/locations/europe-west4/jobs/forseti-daily-refresh:run"
                ),
                "oauthToken": {"serviceAccountEmail": f"forseti-scheduler@{PROJECT}.iam.gserviceaccount.com"},
            },
        }
        base.update(overrides)
        return base

    def _job_payload(self):
        return {
            "spec": {
                "template": {
                    "spec": {
                        "template": {
                            "spec": {
                                "serviceAccountName": f"forseti-jobs@{PROJECT}.iam.gserviceaccount.com",
                                "containers": [
                                    {
                                        "env": [{"name": k, "value": v} for k, v in gcp5.EXPECTED_ENV.items()],
                                        "volumeMounts": [
                                            {"name": "artifacts", "mountPath": "/mnt/artifacts"},
                                            {"name": "cloudsql", "mountPath": "/cloudsql"},
                                        ],
                                    }
                                ],
                                "volumes": [
                                    {"name": "artifacts", "gcs": {"bucket": f"{PROJECT}-artifacts"}},
                                    {"name": "cloudsql"},
                                ],
                            }
                        }
                    }
                }
            }
        }

    def test_registry_has_no_planned_placeholders(self):
        assert all(not check.identifier.endswith(".planned") for check in ALL_CHECKS)
        assert any(check.group == "GCP-5" for check in ALL_CHECKS)

    def test_scheduler_check_pending_pass_and_fail(self):
        missing = environment({("scheduler", "jobs", "describe"): None})
        assert gcp5.check_scheduler(missing).status is Status.PENDING
        valid = environment({("scheduler", "jobs", "describe"): self._scheduler_payload()})
        assert gcp5.check_scheduler(valid).status is Status.PASS
        paused = self._scheduler_payload(state="PAUSED")
        assert gcp5.check_scheduler(environment({("scheduler", "jobs", "describe"): paused})).status is Status.FAIL

    def test_job_check_pass_and_fail(self):
        assert gcp5.check_job(environment({("run", "jobs", "describe"): self._job_payload()})).status is Status.PASS
        broken = self._job_payload()
        broken["spec"]["template"]["spec"]["template"]["spec"]["serviceAccountName"] = "wrong@example.com"
        assert gcp5.check_job(environment({("run", "jobs", "describe"): broken})).status is Status.FAIL

        cloud_run_annotated = self._job_payload()
        cloud_run_annotated["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
            {"name": "artifacts", "mountPath": "/mnt/artifacts"},
        ]
        cloud_run_annotated["spec"]["template"]["metadata"] = {
            "annotations": {"run.googleapis.com/cloudsql-instances": f"{PROJECT}:europe-west4:forseti-pg"}
        }
        assert gcp5.check_job(environment({("run", "jobs", "describe"): cloud_run_annotated})).status is Status.PASS

    @pytest.mark.parametrize(
        "artifacts_volume",
        [
            {"name": "artifacts", "emptyDir": {}},
            {"name": "artifacts", "gcs": None, "csi": None},
            {"name": "artifacts", "csi": {"volumeAttributes": None}},
            {"name": "artifacts", "gcs": {"bucket": "wrong-bucket"}},
            {"name": "artifacts", "csi": {"volumeAttributes": {"bucketName": "wrong-bucket"}}},
        ],
    )
    def test_job_check_fails_when_artifacts_mount_has_missing_or_wrong_bucket(self, artifacts_volume):
        broken = self._job_payload()
        broken["spec"]["template"]["spec"]["template"]["spec"]["volumes"][0] = artifacts_volume

        outcome = gcp5.check_job(environment({("run", "jobs", "describe"): broken}))

        assert outcome.status is Status.FAIL
        assert "wrong artifacts bucket mount" in outcome.detail

    def test_scheduled_runs_distinguishes_manual_from_scheduled_provenance(self):
        verifier_sa = f"forseti-verifier@{PROJECT}.iam.gserviceaccount.com"
        scheduler_sa = f"forseti-scheduler@{PROJECT}.iam.gserviceaccount.com"
        manual_exec = {
            "metadata": {"name": "exec-manual", "annotations": {"run.googleapis.com/creator": verifier_sa}},
            "status": {"conditions": [{"type": "Completed", "status": "True"}]},
        }
        sched_exec_1 = {
            "metadata": {"name": "exec-sched-1", "annotations": {"run.googleapis.com/creator": scheduler_sa}},
            "status": {"conditions": [{"type": "Completed", "status": "True"}]},
        }
        sched_exec_2 = {
            "metadata": {"name": "exec-sched-2", "annotations": {"run.googleapis.com/creator": scheduler_sa}},
            "status": {"conditions": [{"type": "Completed", "status": "True"}]},
        }

        only_manual_env = environment({
            ("run", "jobs", "executions", "list"): [manual_exec, manual_exec],
            ("logging", "read"): [],
        })
        assert gcp5.check_scheduled_runs(only_manual_env).status is Status.PENDING

        both_sched_env = environment({
            ("run", "jobs", "executions", "list"): [manual_exec, sched_exec_1, sched_exec_2],
            ("logging", "read"): [],
        })
        assert gcp5.check_scheduled_runs(both_sched_env).status is Status.PASS

    def test_freshness_accounts_for_weekends_and_stale_weekdays(self):
        from datetime import datetime as dt, timezone as tz

        scheduler_sa = f"forseti-scheduler@{PROJECT}.iam.gserviceaccount.com"
        friday_run = {
            "metadata": {"name": "exec-fri", "annotations": {"run.googleapis.com/creator": scheduler_sa}},
            "status": {
                "completionTime": "2026-11-20T23:35:00+00:00",  # Friday 18:35 ET
                "conditions": [{"type": "Completed", "status": "True"}],
            },
        }
        env = environment({
            ("run", "jobs", "executions", "list"): [friday_run],
            ("logging", "read"): [],
        })

        # Sunday 2026-11-22 20:00 UTC (>44h after Friday run, before Monday 18:30 ET) -> PASS
        sunday_now = dt(2026, 11, 22, 20, 0, tzinfo=tz.utc)
        assert gcp5.check_freshness(env, now=sunday_now).status is Status.PASS

        # Tuesday 2026-11-24 15:00 UTC (missed Monday 18:30 ET run) -> FAIL
        tuesday_now = dt(2026, 11, 24, 15, 0, tzinfo=tz.utc)
        assert gcp5.check_freshness(env, now=tuesday_now).status is Status.FAIL

    def test_weekend_heartbeats_do_not_mask_failed_trading_day_run(self):
        from datetime import datetime as dt, timezone as tz

        scheduler_sa = f"forseti-scheduler@{PROJECT}.iam.gserviceaccount.com"

        def execution(name: str, completed: str, ok: bool) -> dict:
            return {
                "metadata": {"name": name, "annotations": {"run.googleapis.com/creator": scheduler_sa}},
                "status": {
                    "completionTime": completed,
                    "conditions": [{"type": "Completed", "status": "True" if ok else "False"}],
                },
            }

        thursday = execution("thu", "2026-11-19T23:35:00+00:00", True)
        friday_failed = execution("fri", "2026-11-20T23:35:00+00:00", False)
        saturday = execution("sat", "2026-11-21T23:31:00+00:00", True)
        sunday = execution("sun", "2026-11-22T23:31:00+00:00", True)
        env = environment({
            (
                "run", "jobs", "executions", "list"
            ): [sunday, saturday, friday_failed, thursday],
            ("logging", "read"): [],
        })
        # Saturday/Sunday market_closed successes are ignored; Friday's failure surfaces.
        assert gcp5.check_scheduled_runs(env).status is Status.FAIL

        healthy = environment({
            ("run", "jobs", "executions", "list"): [
                sunday, saturday, execution("fri-ok", "2026-11-20T23:35:00+00:00", True), thursday,
            ],
            ("logging", "read"): [],
        })
        assert gcp5.check_scheduled_runs(healthy).status is Status.PASS
        sunday_now = dt(2026, 11, 22, 20, 0, tzinfo=tz.utc)
        assert gcp5.check_freshness(healthy, now=sunday_now).status is Status.PASS

        # Only weekend heartbeats after a failed Friday: freshness must not treat them as coverage.
        only_weekend = environment({
            ("run", "jobs", "executions", "list"): [sunday, saturday],
            ("logging", "read"): [],
        })
        monday_now = dt(2026, 11, 24, 15, 0, tzinfo=tz.utc)
        assert gcp5.check_freshness(only_weekend, now=monday_now).status is not Status.PASS

    def test_artifacts_bucket_check(self):
        bucket = {
            "iamConfiguration": {
                "uniformBucketLevelAccess": {"enabled": True},
                "publicAccessPrevention": "enforced",
            },
            "lifecycle": {
                "rule": [{"action": {"type": "Delete"}, "condition": {"age": 180, "matchesPrefix": ["reports/"]}}]
            },
        }
        env_ok = environment({
            ("storage", "buckets", "describe"): bucket,
            ("storage", "objects", "describe"): {"name": "reports/ingest/coverage-latest.json"},
        })
        assert gcp5.check_artifacts_bucket(env_ok).status is Status.PASS

        env_missing_report = environment({
            ("storage", "buckets", "describe"): bucket,
            ("storage", "objects", "describe"): None,
        })
        assert gcp5.check_artifacts_bucket(env_missing_report).status is Status.PENDING

        snake_case_bucket = {
            "uniform_bucket_level_access": True,
            "public_access_prevention": "enforced",
            "lifecycle_config": {
                "rule": [{"action": {"type": "Delete"}, "condition": {"age": 180, "matchesPrefix": ["reports/"]}}]
            },
        }
        env_snake = environment({
            ("storage", "buckets", "describe"): snake_case_bucket,
            ("storage", "objects", "describe"): {"name": "reports/ingest/coverage-latest.json"},
        })
        assert gcp5.check_artifacts_bucket(env_snake).status is Status.PASS

    def test_universe_coverage_reports_live_counts_from_api(self, monkeypatch):
        payload = {
            "universe_size": 20,
            "coverage": {
                "tickers_with_200_bars": 18,
                "tickers_with_fundamentals": 16,
                "tickers_with_earnings_events": 14,
                "tickers_with_document_chunks": 12,
                "latest_macro_daily_date": "2026-11-20",
            },
            "blocked_by": {"passed": 3},
        }
        seen_timeouts: list[float | None] = []

        def fake_http_get(url: str, token: str | None = None, timeout: float | None = None) -> tuple[int, str]:
            seen_timeouts.append(timeout)
            return 200, json.dumps(payload)

        monkeypatch.setattr(gcp4, "_identity_token", lambda audience: "token")
        monkeypatch.setattr(gcp4, "_http_get", fake_http_get)

        outcome = gcp5.check_universe_coverage(environment({API_SERVICE: api_service()}))

        assert seen_timeouts == [gcp5.UNIVERSE_DIAGNOSTICS_TIMEOUT_SECONDS]
        assert outcome.status is Status.PASS
        assert "universe=20" in outcome.detail
        assert "200+ bars=18/20" in outcome.detail
        assert "trade-passed=3" in outcome.detail
        assert "macro=2026-11-20" in outcome.detail

    def test_universe_coverage_fails_when_no_tickers_have_200_bars(self, monkeypatch):
        payload = {
            "universe_size": 10,
            "coverage": {"tickers_with_200_bars": 0},
            "blocked_by": {"passed": 0},
        }
        seen_timeouts: list[float | None] = []

        def fake_http_get(url: str, token: str | None = None, timeout: float | None = None) -> tuple[int, str]:
            seen_timeouts.append(timeout)
            return 200, json.dumps(payload)

        monkeypatch.setattr(gcp4, "_identity_token", lambda audience: "token")
        monkeypatch.setattr(gcp4, "_http_get", fake_http_get)

        outcome = gcp5.check_universe_coverage(environment({API_SERVICE: api_service()}))

        assert seen_timeouts == [gcp5.UNIVERSE_DIAGNOSTICS_TIMEOUT_SECONDS]
        assert outcome.status is Status.FAIL
        assert "no tickers have 200+ price bars" in outcome.detail

    def test_universe_coverage_pending_when_service_missing(self):
        assert gcp5.check_universe_coverage(environment({API_SERVICE: None})).status is Status.PENDING

    def test_universe_coverage_propagates_cloud_query_error_on_timeout_or_failure(self, monkeypatch):
        monkeypatch.setattr(gcp4, "_identity_token", lambda audience: "token")

        def fail_http_get(url: str, token: str | None = None, timeout: float | None = None) -> tuple[int, str]:
            assert timeout == gcp5.UNIVERSE_DIAGNOSTICS_TIMEOUT_SECONDS
            raise CloudQueryError("Cloud Run API request failed")

        monkeypatch.setattr(gcp4, "_http_get", fail_http_get)

        with pytest.raises(CloudQueryError, match="Cloud Run API request failed"):
            gcp5.check_universe_coverage(environment({API_SERVICE: api_service()}))

    @pytest.mark.parametrize(
        ("response", "expected_fragment"),
        [
            ((503, "unavailable"), "returned HTTP 503"),
            ((200, "{not json"), "was not valid JSON"),
            ((200, "[]"), "was not a JSON object"),
            ((200, "null"), "was not a JSON object"),
            ((200, '"ok"'), "was not a JSON object"),
            (
                (200, json.dumps({"universe_size": 0, "coverage": {}, "blocked_by": {}})),
                "active universe is empty",
            ),
        ],
    )
    def test_universe_coverage_fails_on_invalid_or_empty_responses(self, monkeypatch, response, expected_fragment):
        monkeypatch.setattr(gcp4, "_identity_token", lambda audience: "token")
        monkeypatch.setattr(gcp4, "_http_get", lambda _url, _token=None, timeout=None: response)

        outcome = gcp5.check_universe_coverage(environment({API_SERVICE: api_service()}))

        assert outcome.status is Status.FAIL
        assert expected_fragment in outcome.detail


REASONING_ENGINES = ("projects", PROJECT, "locations", "europe-west4", "reasoningEngines")
API_POLICY = ("run", "services", "get-iam-policy", "forseti-api")
ARTIFACTS_POLICY = ("storage", "buckets", "get-iam-policy", f"gs://{PROJECT}-artifacts")
STAGING_BUCKET = ("storage", "buckets", "describe", f"gs://{PROJECT}-agent-engine-staging")


def _assert_redacted(detail: str) -> None:
    assert redact(detail) == detail
    for forbidden in ("@", ".iam.gserviceaccount.com", "123456789012", "gs://", "https://", "http://"):
        assert forbidden not in detail
    assert not LONG_IDENTIFIER.search(detail)


def _agent_engine_environment(
    *,
    gcloud_overrides: Dict[Tuple[str, ...], Any] | None = None,
    vertex_ai_overrides: Dict[Tuple[str, ...], Any] | None = None,
    manifest_overrides: Dict[str, Any] | None = None,
) -> Environment:
    manifest = fixture("agent_engine_manifest")
    if manifest_overrides:
        manifest.update(manifest_overrides)
    gcloud_routes: Dict[Tuple[str, ...], Any] = {
        API_POLICY: fixture("agent_engine_api_policy"),
        PROJECT_POLICY: fixture("agent_engine_project_policy"),
        SECRET_POLICY: fixture("secret_policy"),
        ARTIFACTS_POLICY: fixture("agent_engine_artifacts_policy"),
        STAGING_BUCKET: fixture("agent_engine_staging_bucket"),
    }
    if gcloud_overrides:
        gcloud_routes = {
            **gcloud_overrides,
            **{k: v for k, v in gcloud_routes.items() if k not in gcloud_overrides},
        }
    vertex_routes: Dict[Tuple[str, ...], Any] = {
        REASONING_ENGINES: fixture("agent_engine_reasoning_engines"),
    }
    if vertex_ai_overrides:
        vertex_routes = {
            **vertex_ai_overrides,
            **{k: v for k, v in vertex_routes.items() if k not in vertex_ai_overrides},
        }
    return environment(gcloud_routes, vertex_ai=vertex_routes, manifest=manifest)


class _FakeHttpResponse:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._body


class TestVertexAiQuery:
    def test_paginates_and_sends_bearer_token(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-access-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        requests_seen: list[Request] = []
        pages = [
            json.dumps({
                "reasoningEngines": [{"displayName": "first"}],
                "nextPageToken": "page-2",
            }),
            json.dumps({
                "reasoningEngines": [{"displayName": "second"}],
            }),
        ]

        def fake_urlopen(request: Request, timeout: int = 120) -> _FakeHttpResponse:
            assert timeout == scorecard_env.QUERY_TIMEOUT_SECONDS
            requests_seen.append(request)
            return _FakeHttpResponse(pages[len(requests_seen) - 1])

        monkeypatch.setattr(scorecard_env, "urlopen", fake_urlopen)

        payload = query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert payload == {"reasoningEngines": [{"displayName": "first"}, {"displayName": "second"}]}
        assert len(requests_seen) == 2
        assert requests_seen[0].full_url == (
            f"https://europe-west4-aiplatform.googleapis.com/v1/projects/{PROJECT}"
            "/locations/europe-west4/reasoningEngines?pageSize=100"
        )
        assert requests_seen[1].full_url.endswith("pageSize=100&pageToken=page-2")
        assert requests_seen[0].headers["Authorization"] == "Bearer secret-access-token"

    def test_404_returns_none(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-access-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)

        def raise_404(request: Request, timeout: int = 120) -> None:
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"missing"))

        monkeypatch.setattr(scorecard_env, "urlopen", raise_404)

        assert query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"]) is None

    @pytest.mark.parametrize(
        ("exc_factory", "expected_message"),
        [
            (
                lambda req: HTTPError(
                    req.full_url, 403, "Forbidden", {}, io.BytesIO(b"secret-body"),
                ),
                "Vertex AI access denied",
            ),
            (
                lambda req: HTTPError(
                    req.full_url, 500, "Server Error", {}, io.BytesIO(b"internal-detail"),
                ),
                "Vertex AI query failed",
            ),
            (lambda _req: URLError("https://private.invalid/secret-token"), "Vertex AI query failed"),
            (lambda _req: TimeoutError("timed out at https://private.invalid"), "Vertex AI query failed"),
        ],
    )
    def test_http_and_network_errors_are_sanitized(self, monkeypatch, exc_factory, expected_message):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="ya29.super-secret-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)

        def fail_urlopen(request: Request, timeout: int = 120) -> None:
            raise exc_factory(request)

        monkeypatch.setattr(scorecard_env, "urlopen", fail_urlopen)

        with pytest.raises(CloudQueryError) as error:
            query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert str(error.value) == expected_message
        for leaked in ("ya29.super-secret-token", "https://", "aiplatform.googleapis.com", "secret-body"):
            assert leaked not in str(error.value)

    def test_invalid_json_raises_sanitized_error(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="ya29.token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        monkeypatch.setattr(scorecard_env, "urlopen", lambda *_a, **_kw: _FakeHttpResponse("{bad json"))

        with pytest.raises(CloudQueryError, match="Vertex AI query failed") as error:
            query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert "ya29.token" not in str(error.value)

    @pytest.mark.parametrize(
        ("returncode", "stdout", "stderr", "expected_message"),
        [
            (1, "", "PERMISSION_DENIED for secret-sa@example.com", "Vertex AI access denied"),
            (1, "", "ERROR: token failure https://secret.invalid", "gcloud could not create an access token"),
            (0, "   \n", "", "gcloud returned an empty access token"),
        ],
    )
    def test_token_errors_never_leak_stderr(self, monkeypatch, returncode, stdout, stderr, expected_message):
        result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=returncode, stdout=stdout, stderr=stderr,
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: result)

        with pytest.raises(CloudQueryError) as error:
            query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert str(error.value) == expected_message
        assert "secret-sa@example.com" not in str(error.value)
        assert "https://" not in str(error.value)

    def test_missing_location_segment_raises_sanitized_error(self):
        with pytest.raises(CloudQueryError, match="Vertex AI query failed"):
            query_vertex_ai(["projects", PROJECT, "reasoningEngines"])

    def test_sparse_first_page_merges_subsequent_reasoning_engines(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-access-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        pages = [
            json.dumps({"nextPageToken": "p2"}),
            json.dumps({"reasoningEngines": [{"displayName": "forseti-conversational-agent"}]}),
        ]
        call_count = 0

        def fake_urlopen(_request: Request, timeout: int = 120) -> _FakeHttpResponse:
            nonlocal call_count
            response = _FakeHttpResponse(pages[call_count])
            call_count += 1
            return response

        monkeypatch.setattr(scorecard_env, "urlopen", fake_urlopen)

        payload = query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert payload == {"reasoningEngines": [{"displayName": "forseti-conversational-agent"}]}

    def test_incomplete_read_raises_sanitized_error(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="ya29.secret-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)

        class _IncompleteResponse(_FakeHttpResponse):
            def read(self) -> bytes:
                raise http.client.IncompleteRead(b"partial-secret-payload")

        monkeypatch.setattr(scorecard_env, "urlopen", lambda *_a, **_kw: _IncompleteResponse(""))

        with pytest.raises(CloudQueryError) as error:
            query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

        assert str(error.value) == "Vertex AI query failed"
        assert "partial-secret-payload" not in str(error.value)
        assert "ya29.secret-token" not in str(error.value)

    @pytest.mark.parametrize(
        "bad_project",
        ["bad project\n", "bad/project", "", "bad?x=1", ".."],
    )
    def test_invalid_path_segment_raises_sanitized_error(self, monkeypatch, bad_project):
        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("token or network must not be called for invalid path segments")

        monkeypatch.setattr(subprocess, "run", fail_if_called)

        with pytest.raises(CloudQueryError) as error:
            query_vertex_ai(["projects", bad_project, "locations", "europe-west4", "reasoningEngines"])

        assert str(error.value) == "Vertex AI query failed"
        assert bad_project not in str(error.value) or bad_project == ""


class TestAgentEngine:
    def test_happy_path_passes_all_agent_engine_checks(self):
        env = _agent_engine_environment()

        for check in agent_engine.CHECKS:
            outcome = check.run(env)
            assert outcome.status is Status.PASS, f"{check.identifier} failed: {outcome.detail}"
            _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        "payload",
        [
            None,
            {"reasoningEngines": []},
            "fixture:agent_engine_reasoning_engines_missing",
        ],
    )
    def test_missing_agent_engine_fails_with_redacted_detail(self, payload):
        resolved = fixture("agent_engine_reasoning_engines_missing") if isinstance(payload, str) else payload
        env = _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: resolved})

        outcome = agent_engine.check_deployment(env)

        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)

    def test_duplicate_or_misconfigured_deployment_fails(self):
        one = fixture("agent_engine_reasoning_engines")["reasoningEngines"][0]
        dup_env = _agent_engine_environment(
            vertex_ai_overrides={REASONING_ENGINES: {"reasoningEngines": [one, one]}},
        )
        assert agent_engine.check_deployment(dup_env).status is Status.FAIL

        wrong_loc = {
            "reasoningEngines": [{
                **one,
                "name": "projects/123456789012/locations/us-central1/reasoningEngines/9876543210987654321",
            }],
        }
        wrong_loc_outcome = agent_engine.check_deployment(
            _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: wrong_loc}),
        )
        assert wrong_loc_outcome.status is Status.FAIL
        _assert_redacted(wrong_loc_outcome.detail)

        inactive = {"reasoningEngines": [{**one, "state": "FAILED"}]}
        assert agent_engine.check_deployment(
            _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: inactive}),
        ).status is Status.FAIL

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "agent_engine_reasoning_engines_wrong_sa",
            "agent_engine_reasoning_engines_default_sa",
            "agent_engine_reasoning_engines_missing",
        ],
    )
    def test_wrong_or_missing_service_account_fails_with_redaction(self, fixture_name):
        env = _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: fixture(fixture_name)})

        outcome = agent_engine.check_service_account(env)

        assert outcome.status is Status.FAIL
        assert "forseti-api" not in outcome.detail
        assert "gcp-sa-aiplatform-re" not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_mismatched_effective_identity_fails(self):
        payload = fixture("agent_engine_reasoning_engines")
        payload["reasoningEngines"][0]["spec"]["effectiveIdentity"] = (
            "wrong@forseti-test.iam.gserviceaccount.com"
        )
        env = _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: payload})

        outcome = agent_engine.check_service_account(env)

        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        "api_policy",
        [
            None,
            {"bindings": None},
            {"bindings": [{"role": "roles/run.invoker", "members": None}]},
            "fixture:agent_engine_api_policy_missing_invoker",
            {
                "bindings": [{
                    "role": "roles/run.invoker",
                    "members": [f"serviceAccount:forseti-conversational-agent@{PROJECT}.iam.gserviceaccount.com"],
                    "condition": {"title": "temp", "expression": "true"},
                }],
            },
        ],
    )
    def test_missing_or_conditional_run_invoker_fails_with_redaction(self, api_policy):
        resolved = fixture("agent_engine_api_policy_missing_invoker") if isinstance(api_policy, str) else api_policy
        env = _agent_engine_environment(gcloud_overrides={API_POLICY: resolved})

        outcome = agent_engine.check_api_invoker(env)

        assert outcome.status is Status.FAIL
        assert "owner@example.com" not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_privilege_boundary_rejects_forbidden_project_roles(self):
        env = _agent_engine_environment(
            gcloud_overrides={PROJECT_POLICY: fixture("agent_engine_project_policy_forbidden")},
        )

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        assert "cloudsql" in outcome.detail
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        "forbidden_role",
        [
            "roles/secretmanager.secretAccessor",
            "roles/storage.objectViewer",
            "roles/run.developer",
            "roles/editor",
        ],
    )
    def test_privilege_boundary_rejects_other_forbidden_project_roles(self, forbidden_role):
        policy_data = fixture("agent_engine_project_policy")
        policy_data["bindings"].append({
            "role": forbidden_role,
            "members": [f"serviceAccount:forseti-conversational-agent@{PROJECT}.iam.gserviceaccount.com"],
        })
        env = _agent_engine_environment(gcloud_overrides={PROJECT_POLICY: policy_data})

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)

    def test_privilege_boundary_rejects_secret_manager_grant_even_when_project_policy_none(self):
        env = _agent_engine_environment(
            gcloud_overrides={
                PROJECT_POLICY: None,
                (*SECRET_POLICY, gcp3.SECRETS[0]): fixture("agent_engine_secret_policy_forbidden"),
                ARTIFACTS_POLICY: None,
            },
        )

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        assert gcp3.SECRETS[0] not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_privilege_boundary_rejects_artifacts_bucket_grant_even_when_secrets_none(self):
        env = _agent_engine_environment(
            gcloud_overrides={
                PROJECT_POLICY: None,
                SECRET_POLICY: None,
                ARTIFACTS_POLICY: fixture("agent_engine_artifacts_policy_forbidden"),
            },
        )

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        assert f"{PROJECT}-artifacts" not in outcome.detail
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("workflow", {"file": "deploy.yml"}),
            ("act_as", ["forseti-api"]),
            ("project_roles", ["aiplatform.user", "cloudsql.client"]),
            ("project_roles", ["aiplatform.user", "secretmanager.secretAccessor"]),
            ("project_roles", ["aiplatform.user", "storage.objectViewer"]),
            ("conditional_project_roles", [{"role": "storage.admin", "condition": "x"}]),
        ],
    )
    def test_privilege_boundary_rejects_manifest_role_violations(self, field, value):
        manifest = fixture("agent_engine_manifest")
        manifest["service_accounts"]["forseti-conversational-agent"][field] = value
        env = _agent_engine_environment(manifest_overrides=manifest)

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        "grant",
        [
            {
                "kind": "secret",
                "resource": "forseti-database-url",
                "member": "forseti-conversational-agent",
                "role": "secretmanager.secretAccessor",
            },
            {
                "kind": "bucket",
                "resource": f"{PROJECT}-artifacts",
                "member": "forseti-conversational-agent",
                "role": "storage.objectViewer",
            },
            {
                "kind": "job",
                "resource": "forseti-daily-refresh",
                "member": "forseti-conversational-agent",
                "role": "run.invoker",
            },
        ],
    )
    def test_privilege_boundary_rejects_manifest_resource_grants(self, grant):
        manifest = fixture("agent_engine_manifest")
        manifest["resource_grants"].append(grant)
        env = _agent_engine_environment(manifest_overrides=manifest)

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        assert grant["resource"] not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_privilege_boundary_rejects_manifest_state_grants(self):
        manifest = fixture("agent_engine_manifest")
        manifest["state_grants"] = [
            {
                "member": "forseti-conversational-agent",
                "role": "storage.objectViewer",
                "prefix": "main/",
            }
        ]
        env = _agent_engine_environment(manifest_overrides=manifest)

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.FAIL
        assert "state bucket" in outcome.detail
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        "policy_payload",
        [
            {"bindings": None},
            {"bindings": [{"role": "roles/aiplatform.user", "members": None}]},
        ],
    )
    def test_privilege_boundary_handles_null_bindings_and_members(self, policy_payload):
        env = _agent_engine_environment(
            gcloud_overrides={
                PROJECT_POLICY: policy_payload,
                SECRET_POLICY: policy_payload,
                ARTIFACTS_POLICY: policy_payload,
            },
        )

        outcome = agent_engine.check_privilege_boundary(env)

        assert outcome.status is Status.PASS
        _assert_redacted(outcome.detail)

    def test_staging_bucket_pending_pass_and_fail(self):
        pending = agent_engine.check_staging_bucket(
            _agent_engine_environment(gcloud_overrides={STAGING_BUCKET: None}),
        )
        assert pending.status is Status.PENDING
        _assert_redacted(pending.detail)

        snake_bucket = {
            "location": "europe-west4",
            "uniform_bucket_level_access": True,
            "public_access_prevention": "enforced",
            "versioning_enabled": True,
            "lifecycle_config": {
                "rule": [{
                    "action": {"type": "Delete"},
                    "condition": {"num_newer_versions": 3, "days_since_noncurrent_time": 30, "isLive": False},
                }],
            },
        }
        passed = agent_engine.check_staging_bucket(
            _agent_engine_environment(gcloud_overrides={STAGING_BUCKET: snake_bucket}),
        )
        assert passed.status is Status.PASS
        _assert_redacted(passed.detail)

        failed = agent_engine.check_staging_bucket(
            _agent_engine_environment(
                gcloud_overrides={STAGING_BUCKET: fixture("agent_engine_staging_bucket_misconfigured")},
            ),
        )
        assert failed.status is Status.FAIL
        _assert_redacted(failed.detail)

    def test_end_to_end_markdown_redacts_negative_agent_engine_outcomes(self):
        env = _agent_engine_environment(
            vertex_ai_overrides={REASONING_ENGINES: fixture("agent_engine_reasoning_engines_wrong_sa")},
            gcloud_overrides={
                API_POLICY: fixture("agent_engine_api_policy_missing_invoker"),
                PROJECT_POLICY: fixture("agent_engine_project_policy_forbidden"),
                (*SECRET_POLICY, gcp3.SECRETS[0]): fixture("agent_engine_secret_policy_forbidden"),
                ARTIFACTS_POLICY: fixture("agent_engine_artifacts_policy_forbidden"),
                STAGING_BUCKET: fixture("agent_engine_staging_bucket_misconfigured"),
            },
        )
        reports = run_checks(agent_engine.CHECKS, env, include_paid=False)
        markdown = redact(render_markdown(reports, [agent_engine.GROUP], "abc1234", "forseti-api-00012-abc"))

        assert "### Agent Engine" in markdown
        assert "✅ 1 · ❌ 4 · ⏳ 0 · ➖ 0" in markdown
        for leaked in (
            "@",
            ".iam.gserviceaccount.com",
            "123456789012",
            "9876543210987654321",
            "gs://",
            "https://",
        ):
            assert leaked not in markdown

    def test_staging_bucket_handles_json_null_subobjects_without_crashing(self):
        null_subobjects_bucket = {
            "location": "europe-west4",
            "iamConfiguration": None,
            "uniformBucketLevelAccess": None,
            "versioning": None,
            "lifecycle": None,
            "lifecycle_config": None,
        }
        outcome = agent_engine.check_staging_bucket(
            _agent_engine_environment(gcloud_overrides={STAGING_BUCKET: null_subobjects_bucket}),
        )
        assert outcome.status is Status.FAIL
        _assert_redacted(outcome.detail)

        null_rule_bucket = {
            "location": "europe-west4",
            "iamConfiguration": {"uniformBucketLevelAccess": None, "publicAccessPrevention": "enforced"},
            "uniform_bucket_level_access": True,
            "versioning": {"enabled": True},
            "lifecycle": {"rule": [{"action": None, "condition": None}]},
        }
        outcome_rule = agent_engine.check_staging_bucket(
            _agent_engine_environment(gcloud_overrides={STAGING_BUCKET: null_rule_bucket}),
        )
        assert outcome_rule.status is Status.FAIL
        assert "missing ARCHIVED noncurrent-version Delete lifecycle rule" in outcome_rule.detail
        _assert_redacted(outcome_rule.detail)

        non_delete_rule_bucket = {
            "location": "europe-west4",
            "uniform_bucket_level_access": True,
            "public_access_prevention": "enforced",
            "versioning_enabled": True,
            "lifecycle": {"rule": [{"action": {"type": "SetStorageClass"}, "condition": {"age": 30}}]},
        }
        assert (
            agent_engine.check_staging_bucket(
                _agent_engine_environment(gcloud_overrides={STAGING_BUCKET: non_delete_rule_bucket}),
            ).status
            is Status.FAIL
        )

    def test_privilege_boundary_allows_explicit_null_condition_in_project_policy(self):
        policy_with_null_condition = {
            "bindings": [
                {
                    "role": "roles/aiplatform.user",
                    "members": [f"serviceAccount:forseti-conversational-agent@{PROJECT}.iam.gserviceaccount.com"],
                    "condition": None,
                },
                {
                    "role": "roles/cloudtrace.agent",
                    "members": [f"serviceAccount:forseti-conversational-agent@{PROJECT}.iam.gserviceaccount.com"],
                    "condition": None,
                },
                {
                    "role": "roles/logging.logWriter",
                    "members": [f"serviceAccount:forseti-conversational-agent@{PROJECT}.iam.gserviceaccount.com"],
                    "condition": None,
                },
            ]
        }
        outcome = agent_engine.check_privilege_boundary(
            _agent_engine_environment(gcloud_overrides={PROJECT_POLICY: policy_with_null_condition}),
        )
        assert outcome.status is Status.PASS
        _assert_redacted(outcome.detail)

    def test_agent_engine_uncovered_branches_region_list_spec_grants_and_pending(self):
        one = fixture("agent_engine_reasoning_engines")["reasoningEngines"][0]
        # List response + non-dict response
        list_env = _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: [one]})
        assert agent_engine.check_deployment(list_env).status is Status.PASS
        bad_env = _agent_engine_environment(vertex_ai_overrides={REASONING_ENGINES: "unexpected"})
        assert agent_engine.check_deployment(bad_env).status is Status.FAIL

        # Region mismatch
        wrong_region_env = Environment(
            project=PROJECT,
            region="us-central1",
            repository="example/repo",
            repository_id="111",
            owner_id="222",
            manifest=fixture("agent_engine_manifest"),
            gcloud=RecordedQueries({}),
            github=RecordedQueries({}),
            vertex_ai=RecordedQueries({}),
        )
        assert agent_engine.check_deployment(wrong_region_env).status is Status.FAIL

        # Missing/non-mapping spec on service account check
        no_spec_env = _agent_engine_environment(
            vertex_ai_overrides={REASONING_ENGINES: {"reasoningEngines": [{"displayName": agent_engine.DISPLAY_NAME}]}},
        )
        assert agent_engine.check_service_account(no_spec_env).status is Status.FAIL

        # Manifest unexpected resource kind + non-prefixed unexpected role
        manifest = fixture("agent_engine_manifest")
        manifest["service_accounts"]["forseti-conversational-agent"]["project_roles"].append("viewer")
        manifest["resource_grants"].append({
            "kind": "topic",
            "resource": "forseti-topic",
            "member": "forseti-conversational-agent",
            "role": "pubsub.publisher",
        })
        manifest_outcome = agent_engine.check_privilege_boundary(
            _agent_engine_environment(manifest_overrides=manifest),
        )
        assert manifest_outcome.status is Status.FAIL
        assert "unexpected project role" in manifest_outcome.detail
        assert "unexpected resource" in manifest_outcome.detail

        # Pending when project IAM policy is unavailable and secret/artifact policies are clean
        pending_env = _agent_engine_environment(
            gcloud_overrides={
                PROJECT_POLICY: None,
                SECRET_POLICY: {"bindings": []},
                ARTIFACTS_POLICY: {"bindings": []},
            },
        )
        assert agent_engine.check_privilege_boundary(pending_env).status is Status.PENDING


class TestScorecardEnvironmentEdgeCases:
    def test_query_gcloud_and_query_github_parse_stdout(self, monkeypatch):
        ok_proc = subprocess.CompletedProcess(args=["gcloud"], returncode=0, stdout='{"ok": true}', stderr="")
        monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: ok_proc)
        assert query_gcloud(["projects", "list"]) == {"ok": True}
        assert scorecard_env.query_github(["user"]) == {"ok": True}

    def test_vertex_ai_invalid_region_and_non_dict_and_repeated_page_token(self, monkeypatch):
        with pytest.raises(CloudQueryError, match="Vertex AI query failed"):
            query_vertex_ai(["projects", PROJECT, "locations", "BAD_REGION", "reasoningEngines"])

        token_proc = subprocess.CompletedProcess(args=["gcloud"], returncode=0, stdout="tok\n", stderr="")
        monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: token_proc)
        monkeypatch.setattr(scorecard_env, "_vertex_ai_get", lambda *_a, **_kw: [{"displayName": "x"}])
        assert query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"]) == [
            {"displayName": "x"}
        ]

        monkeypatch.setattr(
            scorecard_env, "_vertex_ai_get", lambda *_a, **_kw: {"reasoningEngines": [], "nextPageToken": "loop"}
        )
        with pytest.raises(CloudQueryError, match="Vertex AI query failed"):
            query_vertex_ai(["projects", PROJECT, "locations", "europe-west4", "reasoningEngines"])

    def test_access_token_subprocess_error_sanitized(self, monkeypatch):
        def raise_os_error(*_a, **_kw):
            raise OSError("secret-binary-path")

        monkeypatch.setattr(subprocess, "run", raise_os_error)
        with pytest.raises(CloudQueryError, match="gcloud could not create an access token") as exc:
            scorecard_env._access_token()
        assert "secret-binary-path" not in str(exc.value)


DISCOVERY_ENGINES = ("projects", PROJECT, "locations", "eu", "collections", "default_collection", "engines")
DISCOVERY_AGENTS = (*DISCOVERY_ENGINES, "forseti-enterprise", "assistants", "default_assistant", "agents")
DISCOVERY_IAM = (*DISCOVERY_ENGINES, "forseti-enterprise:getIamPolicy")
SERVICES_LIST = ("services", "list")
LOGGING_METRICS = ("logging", "metrics", "list")
MONITORING_POLICIES = ("monitoring", "policies", "list")
SESSION_LOGS = ("logging", "read", gemini_enterprise.SESSION_LINKAGE_FILTER)


def _gemini_enterprise_environment(
    *,
    gcloud_overrides: Dict[Tuple[str, ...], Any] | None = None,
    vertex_ai_overrides: Dict[Tuple[str, ...], Any] | None = None,
    discovery_overrides: Dict[Tuple[str, ...], Any] | None = None,
    manifest_overrides: Dict[str, Any] | None = None,
) -> Environment:
    manifest = fixture("agent_engine_manifest")
    if manifest_overrides:
        manifest.update(manifest_overrides)
    gcloud_routes: Dict[Tuple[str, ...], Any] = {
        SERVICES_LIST: fixture("gemini_enterprise_services_enabled"),
        PROJECT_POLICY: fixture("gemini_enterprise_project_policy"),
        SECRET_POLICY: fixture("secret_policy"),
        ARTIFACTS_POLICY: fixture("agent_engine_artifacts_policy"),
        LOGGING_METRICS: fixture("gemini_enterprise_metrics"),
        MONITORING_POLICIES: fixture("gemini_enterprise_alerts"),
        SESSION_LOGS: fixture("gemini_enterprise_session_logs"),
    }
    if gcloud_overrides:
        gcloud_routes = {
            **gcloud_overrides,
            **{k: v for k, v in gcloud_routes.items() if k not in gcloud_overrides},
        }
    vertex_routes: Dict[Tuple[str, ...], Any] = {
        REASONING_ENGINES: fixture("agent_engine_reasoning_engines"),
    }
    if vertex_ai_overrides:
        vertex_routes = {
            **vertex_ai_overrides,
            **{k: v for k, v in vertex_routes.items() if k not in vertex_ai_overrides},
        }
    discovery_routes: Dict[Tuple[str, ...], Any] = {
        DISCOVERY_AGENTS: fixture("gemini_enterprise_agents"),
        DISCOVERY_IAM: fixture("gemini_enterprise_iam_policy"),
        DISCOVERY_ENGINES: fixture("gemini_enterprise_engines"),
    }
    if discovery_overrides:
        discovery_routes = {
            **discovery_overrides,
            **{k: v for k, v in discovery_routes.items() if k not in discovery_overrides},
        }
    return environment(
        gcloud_routes,
        vertex_ai=vertex_routes,
        manifest=manifest,
        discovery_engine=discovery_routes,
    )


class TestDiscoveryEngineQuery:
    @pytest.mark.parametrize(
        ("location", "expected_host"),
        [
            ("global", "discoveryengine.googleapis.com"),
            ("us", "us-discoveryengine.googleapis.com"),
            ("eu", "eu-discoveryengine.googleapis.com"),
        ],
    )
    def test_paginates_get_and_maps_location_prefix(self, monkeypatch, location, expected_host):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-de-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        requests_seen: list[Request] = []
        pages = [
            json.dumps({"engines": [{"name": "e1"}], "nextPageToken": "p2"}),
            json.dumps({"engines": [{"name": "e2"}]}),
        ]

        def fake_urlopen(request: Request, timeout: int = 120) -> _FakeHttpResponse:
            assert timeout == scorecard_env.QUERY_TIMEOUT_SECONDS
            requests_seen.append(request)
            return _FakeHttpResponse(pages[len(requests_seen) - 1])

        monkeypatch.setattr(scorecard_env, "urlopen", fake_urlopen)

        payload = query_discovery_engine(["projects", PROJECT, "locations", location, "engines"])

        assert payload == {"engines": [{"name": "e1"}, {"name": "e2"}]}
        assert len(requests_seen) == 2
        assert requests_seen[0].get_method() == "GET"
        assert requests_seen[0].full_url == (
            f"https://{expected_host}/v1alpha/projects/{PROJECT}/locations/{location}/engines?pageSize=100"
        )
        assert requests_seen[1].full_url.endswith("pageSize=100&pageToken=p2")
        assert requests_seen[0].headers["Authorization"] == "Bearer secret-de-token"

    def test_post_permitted_strictly_for_get_iam_policy(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-de-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        requests_seen: list[Request] = []

        def fake_urlopen(request: Request, timeout: int = 120) -> _FakeHttpResponse:
            assert timeout == scorecard_env.QUERY_TIMEOUT_SECONDS
            requests_seen.append(request)
            return _FakeHttpResponse('{"bindings": []}')

        monkeypatch.setattr(scorecard_env, "urlopen", fake_urlopen)

        payload = query_discovery_engine(
            ["projects", PROJECT, "locations", "eu", "collections", "default_collection", "engines", "e1:getIamPolicy"]
        )

        assert payload == {"bindings": []}
        assert len(requests_seen) == 1
        assert requests_seen[0].get_method() == "POST"
        assert requests_seen[0].data == b"{}"
        assert requests_seen[0].full_url == (
            f"https://eu-discoveryengine.googleapis.com/v1alpha/projects/{PROJECT}"
            "/locations/eu/collections/default_collection/engines/e1:getIamPolicy"
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            ["projects", PROJECT, "locations", "eu", "engines", "e1:setIamPolicy"],
            ["projects", PROJECT, "locations", "eu", "engines", "e1:predict"],
            ["projects", PROJECT, "locations", "eu", "engines", "e1:getIamPolicy", "extra"],
            ["projects", PROJECT, "locations", "eu", "engines", ":getIamPolicy"],
            ["projects", "..", "locations", "eu", "engines"],
            ["projects", PROJECT, "locations", "europe-west4", "engines"],
            ["projects", PROJECT, "engines"],
            [],
        ],
    )
    def test_rejects_mutating_suffixes_and_invalid_paths_before_token_or_network(self, monkeypatch, arguments):
        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("token or network must not be called for invalid Discovery Engine paths")

        monkeypatch.setattr(subprocess, "run", fail_if_called)

        with pytest.raises(CloudQueryError, match="Discovery Engine query failed"):
            query_discovery_engine(arguments)

    def test_404_returns_none_and_errors_are_sanitized(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="ya29.secret-de-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)

        def raise_404(request: Request, timeout: int = 120) -> None:
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"missing"))

        monkeypatch.setattr(scorecard_env, "urlopen", raise_404)
        assert query_discovery_engine(["projects", PROJECT, "locations", "eu", "engines"]) is None

        def raise_403(request: Request, timeout: int = 120) -> None:
            raise HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"secret-body"))

        monkeypatch.setattr(scorecard_env, "urlopen", raise_403)
        with pytest.raises(CloudQueryError, match="Discovery Engine access denied") as denied:
            query_discovery_engine(["projects", PROJECT, "locations", "eu", "engines"])
        assert "ya29.secret-de-token" not in str(denied.value)
        assert "secret-body" not in str(denied.value)

        monkeypatch.setattr(scorecard_env, "urlopen", lambda *_a, **_kw: _FakeHttpResponse("{bad json"))
        with pytest.raises(CloudQueryError, match="Discovery Engine query failed") as bad_json:
            query_discovery_engine(["projects", PROJECT, "locations", "eu", "engines"])
        assert "ya29.secret-de-token" not in str(bad_json.value)

    def test_partial_paginated_response_404_on_next_page_raises_query_error(self, monkeypatch):
        token_result = subprocess.CompletedProcess(
            args=["gcloud"], returncode=0, stdout="secret-de-token\n", stderr="",
        )
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: token_result)
        calls = 0

        def fake_urlopen(request: Request, timeout: int = 120) -> _FakeHttpResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return _FakeHttpResponse(json.dumps({"engines": [{"name": "e1"}], "nextPageToken": "p2"}))
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b""))

        monkeypatch.setattr(scorecard_env, "urlopen", fake_urlopen)

        with pytest.raises(CloudQueryError, match="Discovery Engine query failed"):
            query_discovery_engine(["projects", PROJECT, "locations", "eu", "engines"])


class TestGeminiEnterprise:
    def test_happy_path_passes_all_gemini_enterprise_checks(self):
        env = _gemini_enterprise_environment()

        for check in gemini_enterprise.CHECKS:
            outcome = check.run(env)
            assert outcome.status is Status.PASS, f"{check.identifier} failed: {outcome.detail}"
            _assert_redacted(outcome.detail)

    def test_api_enabled_pending_pass_and_query_error(self):
        assert gemini_enterprise.check_api_enabled(
            _gemini_enterprise_environment(gcloud_overrides={SERVICES_LIST: []}),
        ).status is Status.PENDING
        assert gemini_enterprise.check_api_enabled(
            _gemini_enterprise_environment(gcloud_overrides={SERVICES_LIST: None}),
        ).status is Status.PENDING
        assert gemini_enterprise.check_api_enabled(_gemini_enterprise_environment()).status is Status.PASS

        def fail_query(_args: Sequence[str]) -> Any:
            raise CloudQueryError("gcloud access denied")

        check = next(c for c in gemini_enterprise.CHECKS if c.identifier == "gemini-enterprise.api-enabled")
        env = Environment(
            project=PROJECT,
            region="europe-west4",
            repository="example/repo",
            repository_id="111",
            owner_id="222",
            manifest=fixture("agent_engine_manifest"),
            gcloud=fail_query,
            github=RecordedQueries({}),
        )
        assert run_check(check, env, include_paid=False).outcome.status is Status.FAIL

    def test_registration_pending_and_failure_modes(self, monkeypatch):
        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_ENGINES: None}),
        ).status is Status.PENDING
        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_ENGINES: {"engines": []}}),
        ).status is Status.PENDING

        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_AGENTS: {"agents": []}}),
        ).status is Status.FAIL
        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(
                discovery_overrides={DISCOVERY_AGENTS: fixture("gemini_enterprise_agents_wrong_target")},
            ),
        ).status is Status.FAIL

        dup_agents = fixture("gemini_enterprise_agents")["agents"] * 2
        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_AGENTS: {"agents": dup_agents}}),
        ).status is Status.FAIL

        inactive_agent = fixture("gemini_enterprise_agents")
        inactive_agent["agents"][0]["state"] = "DISABLED"
        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_AGENTS: inactive_agent}),
        ).status is Status.FAIL

        assert gemini_enterprise.check_registration(
            _gemini_enterprise_environment(vertex_ai_overrides={REASONING_ENGINES: None}),
        ).status is Status.FAIL

        monkeypatch.setenv("GEMINI_ENTERPRISE_LOCATION", "global")
        global_engines = ("projects", PROJECT, "locations", "global", "collections", "default_collection", "engines")
        global_agents = (*global_engines, "forseti-enterprise", "assistants", "default_assistant", "agents")
        global_env = _gemini_enterprise_environment(
            discovery_overrides={
                global_agents: fixture("gemini_enterprise_agents"),
                global_engines: fixture("gemini_enterprise_engines"),
            },
        )
        assert gemini_enterprise.check_registration(global_env).status is Status.PASS

    def test_access_control_pending_pass_and_rejects_public_or_unexpected_principals(self):
        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_ENGINES: None}),
        ).status is Status.PENDING

        ok = gemini_enterprise.check_access_control(_gemini_enterprise_environment())
        assert ok.status is Status.PASS
        assert "1 user and 1 group principal(s)" in ok.detail
        _assert_redacted(ok.detail)

        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(
                discovery_overrides={DISCOVERY_IAM: fixture("gemini_enterprise_iam_policy_public")},
            ),
        ).status is Status.FAIL
        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(
                discovery_overrides={DISCOVERY_IAM: fixture("gemini_enterprise_iam_policy_unexpected_sa")},
            ),
        ).status is Status.FAIL

        all_auth_policy = {
            "bindings": [{"role": "roles/discoveryengine.agentspaceUser", "members": ["allAuthenticatedUsers"]}]
        }
        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_IAM: all_auth_policy}),
        ).status is Status.FAIL

        domain_policy = {
            "bindings": [{"role": "roles/discoveryengine.viewer", "members": ["domain:example.com"]}]
        }
        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_IAM: domain_policy}),
        ).status is Status.FAIL

        empty_policy = {"bindings": []}
        assert gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_IAM: empty_policy}),
        ).status is Status.FAIL

    @pytest.mark.parametrize(
        "public_member",
        ["allusers", "ALLUSERS", "AllAuthenticatedUsers", "DOMAIN:example.com"],
    )
    def test_access_control_rejects_case_variant_public_principals_on_any_role(self, public_member):
        policy_data = {
            "bindings": [
                {"role": "roles/discoveryengine.agentspaceUser", "members": ["user:owner@example.invalid"]},
                {"role": "roles/discoveryengine.admin", "members": [public_member]},
            ]
        }
        outcome = gemini_enterprise.check_access_control(
            _gemini_enterprise_environment(discovery_overrides={DISCOVERY_IAM: policy_data}),
        )
        assert outcome.status is Status.FAIL
        assert "forbidden public or domain principal" in outcome.detail
        _assert_redacted(outcome.detail)

    def test_privilege_boundary_rejects_discovery_engine_and_data_grants(self):
        forbidden = gemini_enterprise.check_privilege_boundary(
            _gemini_enterprise_environment(
                gcloud_overrides={PROJECT_POLICY: fixture("gemini_enterprise_project_policy_forbidden")},
            ),
        )
        assert forbidden.status is Status.FAIL
        assert "discoveryengine" in forbidden.detail
        _assert_redacted(forbidden.detail)

        manifest = fixture("agent_engine_manifest")
        manifest["service_accounts"]["forseti-conversational-agent"]["project_roles"].append("discoveryengine.viewer")
        manifest_fail = gemini_enterprise.check_privilege_boundary(
            _gemini_enterprise_environment(manifest_overrides=manifest),
        )
        assert manifest_fail.status is Status.FAIL
        assert "discoveryengine" in manifest_fail.detail
        _assert_redacted(manifest_fail.detail)

        pending = gemini_enterprise.check_privilege_boundary(
            _gemini_enterprise_environment(gcloud_overrides={PROJECT_POLICY: None}),
        )
        assert pending.status is Status.PENDING

    def test_observability_checks_metrics_alert_and_audit_config(self):
        assert gemini_enterprise.check_observability(_gemini_enterprise_environment()).status is Status.PASS

        disabled_metric = fixture("gemini_enterprise_metrics")
        disabled_metric[0]["disabled"] = True
        assert gemini_enterprise.check_observability(
            _gemini_enterprise_environment(gcloud_overrides={LOGGING_METRICS: disabled_metric}),
        ).status is Status.FAIL

        disabled_alert = fixture("gemini_enterprise_alerts")
        disabled_alert[0]["enabled"] = {"value": False}
        assert gemini_enterprise.check_observability(
            _gemini_enterprise_environment(gcloud_overrides={MONITORING_POLICIES: disabled_alert}),
        ).status is Status.FAIL

        incomplete_audit = fixture("gemini_enterprise_project_policy")
        incomplete_audit["auditConfigs"][0]["auditLogConfigs"].pop()
        assert gemini_enterprise.check_observability(
            _gemini_enterprise_environment(gcloud_overrides={PROJECT_POLICY: incomplete_audit}),
        ).status is Status.FAIL

        exempted_audit = fixture("gemini_enterprise_project_policy")
        exempted_audit["auditConfigs"][0]["auditLogConfigs"][0]["exemptedMembers"] = ["user:exempt@example.invalid"]
        assert gemini_enterprise.check_observability(
            _gemini_enterprise_environment(gcloud_overrides={PROJECT_POLICY: exempted_audit}),
        ).status is Status.FAIL

    def test_session_linkage_pending_fail_pass_and_optional_runs_verification(self, monkeypatch):
        assert gemini_enterprise.check_session_linkage(
            _gemini_enterprise_environment(gcloud_overrides={SESSION_LOGS: []}),
        ).status is Status.PENDING

        assert gemini_enterprise.check_session_linkage(
            _gemini_enterprise_environment(
                gcloud_overrides={SESSION_LOGS: fixture("gemini_enterprise_session_logs_missing")},
            ),
        ).status is Status.FAIL

        monkeypatch.delenv("SCORECARD_ID_TOKEN", raising=False)
        assert gemini_enterprise.check_session_linkage(_gemini_enterprise_environment()).status is Status.PASS

        monkeypatch.setenv("SCORECARD_ID_TOKEN", "verifier-token")
        monkeypatch.setattr(
            gcp4,
            "_http_get",
            lambda _url, _tok=None: (
                200,
                json.dumps({"session_id": "ge-session-001", "caller_channel": "gemini_enterprise"}),
            ),
        )
        assert gemini_enterprise.check_session_linkage(
            _gemini_enterprise_environment(gcloud_overrides={API_SERVICE: api_service()}),
        ).status is Status.PASS

        monkeypatch.setattr(
            gcp4,
            "_http_get",
            lambda _url, _tok=None: (
                200,
                json.dumps({"session_id": "wrong-session", "caller_channel": "gemini_enterprise"}),
            ),
        )
        assert gemini_enterprise.check_session_linkage(
            _gemini_enterprise_environment(gcloud_overrides={API_SERVICE: api_service()}),
        ).status is Status.FAIL

    def test_end_to_end_markdown_redacts_gemini_enterprise_outcomes(self):
        env = _gemini_enterprise_environment(
            discovery_overrides={
                DISCOVERY_AGENTS: fixture("gemini_enterprise_agents_wrong_target"),
                DISCOVERY_IAM: fixture("gemini_enterprise_iam_policy_public"),
                DISCOVERY_ENGINES: fixture("gemini_enterprise_engines"),
            },
            gcloud_overrides={
                PROJECT_POLICY: fixture("gemini_enterprise_project_policy_forbidden"),
                SESSION_LOGS: fixture("gemini_enterprise_session_logs_missing"),
            },
        )
        reports = run_checks(gemini_enterprise.CHECKS, env, include_paid=False)
        markdown = redact(render_markdown(reports, [gemini_enterprise.GROUP], "abc1234", "forseti-api-00012-abc"))

        assert "### Gemini Enterprise" in markdown
        assert "✅ 2 · ❌ 4 · ⏳ 0 · ➖ 0" in markdown
        for leaked in ("@", ".iam.gserviceaccount.com", "123456789012", "9876543210987654321", "gs://", "https://"):
            assert leaked not in markdown


RELEASE_EVAL_JOB_DESCRIBE = ("run", "jobs", "describe", "forseti-release-eval")
RELEASE_EVAL_JOB_POLICY = ("run", "jobs", "get-iam-policy", "forseti-release-eval")


def _release_eval_environment(
    *,
    gcloud_overrides: Dict[Tuple[str, ...], Any] | None = None,
) -> Environment:
    sa_email = f"forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
    sa_member = f"serviceAccount:{sa_email}"
    gcloud_routes: Dict[Tuple[str, ...], Any] = {
        RELEASE_EVAL_JOB_DESCRIBE: fixture("release_eval_job"),
        SERVICE_ACCOUNTS: [*fixture("service_accounts"), {"email": sa_email}],
        RELEASE_EVAL_JOB_POLICY: {
            "bindings": [
                {"role": "roles/run.jobsExecutorWithOverrides", "members": [sa_member]},
                {"role": "roles/run.invoker", "members": []},
            ]
        },
        PROJECT_POLICY: {
            "bindings": [
                {"role": "roles/aiplatform.user", "members": [sa_member]},
                {"role": "roles/run.viewer", "members": [sa_member]},
                {"role": "roles/logging.viewer", "members": [sa_member]},
            ]
        },
    }
    if gcloud_overrides:
        gcloud_routes = {
            **gcloud_overrides,
            **{k: v for k, v in gcloud_routes.items() if k not in gcloud_overrides},
        }
    return environment(gcloud_routes)


class TestReleaseEval:
    def test_happy_path_passes_all_release_eval_checks(self):
        env = _release_eval_environment()

        for check in release_eval.CHECKS:
            outcome = check.run(env)
            assert outcome.status is Status.PASS, f"{check.identifier} failed: {outcome.detail}"
            _assert_redacted(outcome.detail)

    def test_job_pending_when_missing(self):
        outcome = release_eval.check_job(_release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: None}))

        assert outcome.status is Status.PENDING
        _assert_redacted(outcome.detail)

    def test_job_misconfigured_fixture_fails_with_redacted_detail(self):
        outcome = release_eval.check_job(
            _release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: fixture("release_eval_job_misconfigured")})
        )

        assert outcome.status is Status.FAIL
        for expected in (
            "unexpected service account",
            "static CONFIRM_COST must not be set",
            "SYSTEM_JUDGES_REPORT_PATH",
            "wrong artifacts bucket mount",
            "missing /cloudsql mount",
        ):
            assert expected in outcome.detail
        _assert_redacted(outcome.detail)

    def test_job_accepts_csi_bucket_and_cloudsql_annotation(self):
        job_payload = fixture("release_eval_job")
        spec = job_payload["spec"]["template"]["spec"]["template"]["spec"]
        spec["containers"][0]["volumeMounts"] = [{"name": "artifacts", "mountPath": "/gcs"}]
        spec["volumes"] = [{"name": "artifacts", "csi": {"volumeAttributes": {"bucketName": f"{PROJECT}-artifacts"}}}]
        job_payload["spec"]["template"]["metadata"] = {
            "annotations": {"run.googleapis.com/cloudsql-instances": f"{PROJECT}:europe-west4:forseti-pg"}
        }

        outcome = release_eval.check_job(_release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: job_payload}))

        assert outcome.status is Status.PASS
        _assert_redacted(outcome.detail)

    def test_iam_pending_when_sa_job_policy_or_project_policy_missing(self):
        assert (
            release_eval.check_iam(
                _release_eval_environment(gcloud_overrides={SERVICE_ACCOUNTS: fixture("service_accounts")})
            ).status
            is Status.PENDING
        )
        assert (
            release_eval.check_iam(_release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_POLICY: None})).status
            is Status.PENDING
        )
        assert (
            release_eval.check_iam(_release_eval_environment(gcloud_overrides={PROJECT_POLICY: None})).status
            is Status.PENDING
        )

    @pytest.mark.parametrize(
        ("project_role", "expected_fragment"),
        [
            ("roles/aiplatform.viewer", "lacks unconditional roles/aiplatform.user"),
            ("roles/run.developer", "holds forbidden mutating or data-plane role"),
            ("roles/secretmanager.secretAccessor", "holds forbidden mutating or data-plane role"),
        ],
    )
    def test_iam_fails_on_project_role_violations(self, project_role, expected_fragment):
        sa_member = f"serviceAccount:forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
        job_bindings = [{"role": "roles/run.jobsExecutorWithOverrides", "members": [sa_member]}]
        outcome = release_eval.check_iam(
            _release_eval_environment(
                gcloud_overrides={
                    PROJECT_POLICY: {"bindings": [{"role": project_role, "members": [sa_member]}]},
                    RELEASE_EVAL_JOB_POLICY: {"bindings": job_bindings},
                }
            )
        )

        assert outcome.status is Status.FAIL
        assert expected_fragment in outcome.detail
        _assert_redacted(outcome.detail)

    def test_iam_fails_when_override_executor_missing_or_run_invoker_nonempty(self):
        sa_member = f"serviceAccount:forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
        outcome = release_eval.check_iam(
            _release_eval_environment(
                gcloud_overrides={
                    RELEASE_EVAL_JOB_POLICY: {
                        "bindings": [
                            {"role": "roles/run.invoker", "members": [sa_member]},
                        ]
                    }
                }
            )
        )

        assert outcome.status is Status.FAIL
        assert "lacks roles/run.jobsExecutorWithOverrides" in outcome.detail
        assert "must have zero members on roles/run.invoker" in outcome.detail
        _assert_redacted(outcome.detail)

    @pytest.mark.parametrize(
        ("bad_sa", "expected_fragment"),
        [
            (f"forseti-verifier@{PROJECT}.iam.gserviceaccount.com", "unexpected service account"),
            ("123456789012-compute@developer.gserviceaccount.com", "unexpected service account"),
        ],
    )
    def test_job_rejects_wrong_service_accounts_and_redacts_details(self, bad_sa, expected_fragment):
        job_payload = fixture("release_eval_job")
        spec = job_payload["spec"]["template"]["spec"]["template"]["spec"]
        spec["serviceAccountName"] = bad_sa

        outcome = release_eval.check_job(
            _release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: job_payload})
        )

        assert outcome.status is Status.FAIL
        assert expected_fragment in outcome.detail
        assert bad_sa not in outcome.detail
        assert "123456789012" not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_job_rejects_static_confirm_cost_and_missing_mounts_individually(self):
        with_confirm = fixture("release_eval_job")
        with_confirm["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]["env"].append(
            {"name": "CONFIRM_COST", "value": "yes"}
        )
        res_cost = release_eval.check_job(
            _release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: with_confirm})
        )
        assert res_cost.status is Status.FAIL
        assert "static CONFIRM_COST must not be set" in res_cost.detail

        no_sql = fixture("release_eval_job")
        no_sql["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
            {"name": "artifacts", "mountPath": "/gcs"}
        ]
        res_sql = release_eval.check_job(
            _release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: no_sql})
        )
        assert res_sql.status is Status.FAIL
        assert "missing /cloudsql mount" in res_sql.detail

        no_gcs = fixture("release_eval_job")
        no_gcs["spec"]["template"]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"] = [
            {"name": "cloudsql", "mountPath": "/cloudsql"}
        ]
        res_gcs = release_eval.check_job(
            _release_eval_environment(gcloud_overrides={RELEASE_EVAL_JOB_DESCRIBE: no_gcs})
        )
        assert res_gcs.status is Status.FAIL
        assert "missing /gcs mount" in res_gcs.detail

    @pytest.mark.parametrize("invoker_member", ["allUsers", "allAuthenticatedUsers", "user:attacker@example.com"])
    def test_iam_rejects_public_or_extra_run_invoker_members(self, invoker_member):
        sa_member = f"serviceAccount:forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
        outcome = release_eval.check_iam(
            _release_eval_environment(
                gcloud_overrides={
                    RELEASE_EVAL_JOB_POLICY: {
                        "bindings": [
                            {"role": "roles/run.jobsExecutorWithOverrides", "members": [sa_member]},
                            {"role": "roles/run.invoker", "members": [invoker_member]},
                        ]
                    }
                }
            )
        )

        assert outcome.status is Status.FAIL
        assert "must have zero members on roles/run.invoker" in outcome.detail
        assert invoker_member not in outcome.detail
        _assert_redacted(outcome.detail)

    def test_iam_rejects_conditional_bindings_and_checks_mutators(self):
        sa_member = f"serviceAccount:forseti-release-eval@{PROJECT}.iam.gserviceaccount.com"
        outcome = release_eval.check_iam(
            _release_eval_environment(
                gcloud_overrides={
                    PROJECT_POLICY: {
                        "bindings": [
                            {"role": "roles/aiplatform.user", "members": [sa_member], "condition": {"expression": "true"}}
                        ]
                    },
                    RELEASE_EVAL_JOB_POLICY: {
                        "bindings": [
                            {
                                "role": "roles/run.jobsExecutorWithOverrides",
                                "members": [sa_member],
                                "condition": {"expression": "true"},
                            }
                        ]
                    },
                }
            )
        )

        assert outcome.status is Status.FAIL
        assert "lacks unconditional roles/aiplatform.user" in outcome.detail
        assert "lacks roles/run.jobsExecutorWithOverrides" in outcome.detail
        _assert_redacted(outcome.detail)

        repo_manifest = json.loads((ROOT / "infra/terraform/bootstrap/identities.json").read_text())
        assert "forseti-release-eval" not in exit_criteria._resource_mutators(repo_manifest)
