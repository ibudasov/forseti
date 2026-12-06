"""Everything a check may read: manifest, identifiers and read-only JSON sources."""
from __future__ import annotations

import http.client
import json
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

JsonQuery = Callable[[Sequence[str]], Any]

NOT_FOUND_MARKERS = ("NOT_FOUND", "was not found", "does not exist", "HTTPError 404", "not found: 404")
ACCESS_DENIED_MARKERS = ("PERMISSION_DENIED", "HTTPError 403")
QUERY_TIMEOUT_SECONDS = 120
REGION_PATTERN = re.compile(r"^[a-z0-9-]+$")
PATH_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
DISCOVERY_ENGINE_LOCATIONS = {"global": "", "us": "us-", "eu": "eu-"}
GET_IAM_POLICY_SUFFIX = ":getIamPolicy"


class CloudQueryError(Exception):
    """A read failed. The message is deliberately generic: raw tool output may hold private values."""


def _run_json(command: Sequence[str], tool: str) -> Any:
    completed = subprocess.run(
        command, capture_output=True, text=True, timeout=QUERY_TIMEOUT_SECONDS, check=False,
    )
    if completed.returncode == 0:
        return json.loads(completed.stdout or "null")
    if any(marker in completed.stderr for marker in NOT_FOUND_MARKERS):
        return None
    if any(marker in completed.stderr for marker in ACCESS_DENIED_MARKERS):
        raise CloudQueryError(f"{tool} access denied")
    raise CloudQueryError(f"{tool} query failed")


def query_gcloud(arguments: Sequence[str]) -> Any:
    """Run a read-only gcloud command. Returns None when the resource does not exist."""
    return _run_json(["gcloud", *arguments, "--format=json"], "gcloud")


def query_github(arguments: Sequence[str]) -> Any:
    """Read one GitHub REST path through the gh CLI."""
    return _run_json(["gh", "api", *arguments], "GitHub")


def _vertex_ai_region_and_path(arguments: Sequence[str]) -> tuple[str, str]:
    segments = [str(part) for part in arguments]
    if not segments or any(
        not PATH_SEGMENT_PATTERN.fullmatch(segment) or segment in {".", ".."}
        for segment in segments
    ):
        raise CloudQueryError("Vertex AI query failed")
    for idx, segment in enumerate(segments):
        if segment == "locations" and idx + 1 < len(segments):
            region = segments[idx + 1]
            if REGION_PATTERN.fullmatch(region):
                return region, "/".join(segments)
            break
    raise CloudQueryError("Vertex AI query failed")


def _access_token(access_denied_message: str = "Vertex AI access denied") -> str:
    try:
        completed = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=QUERY_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise CloudQueryError("gcloud could not create an access token") from error
    if completed.returncode != 0:
        if any(marker in completed.stderr for marker in ACCESS_DENIED_MARKERS):
            raise CloudQueryError(access_denied_message)
        raise CloudQueryError("gcloud could not create an access token")
    token = completed.stdout.strip()
    if not token:
        raise CloudQueryError("gcloud returned an empty access token")
    return token


def _rest_json_request(
    url: str,
    token: str,
    *,
    service_label: str,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
) -> Any:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    data: bytes | None = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=QUERY_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as error:
        if error.code == 404:
            return None
        if error.code == 403:
            raise CloudQueryError(f"{service_label} access denied") from error
        raise CloudQueryError(f"{service_label} query failed") from error
    except (http.client.HTTPException, OSError, URLError, TimeoutError, UnicodeDecodeError, ValueError) as error:
        raise CloudQueryError(f"{service_label} query failed") from error
    try:
        return json.loads(raw or "null")
    except json.JSONDecodeError as error:
        raise CloudQueryError(f"{service_label} query failed") from error


def _vertex_ai_get(url: str, token: str) -> Any:
    return _rest_json_request(url, token, service_label="Vertex AI")


def _discovery_engine_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    body: Mapping[str, Any] | None = None,
) -> Any:
    return _rest_json_request(url, token, service_label="Discovery Engine", method=method, body=body)


def _valid_path_segment(segment: str) -> bool:
    return bool(segment) and segment not in {".", ".."} and bool(PATH_SEGMENT_PATTERN.fullmatch(segment))


def _discovery_engine_location_and_path(arguments: Sequence[str]) -> tuple[str, str, bool]:
    segments = [str(part) for part in arguments]
    if not segments:
        raise CloudQueryError("Discovery Engine query failed")
    is_get_iam_policy = False
    last_index = len(segments) - 1
    for idx, segment in enumerate(segments):
        if idx == last_index and segment.endswith(GET_IAM_POLICY_SUFFIX):
            base = segment[: -len(GET_IAM_POLICY_SUFFIX)]
            if not _valid_path_segment(base):
                raise CloudQueryError("Discovery Engine query failed")
            is_get_iam_policy = True
        elif not _valid_path_segment(segment):
            raise CloudQueryError("Discovery Engine query failed")
    for idx, segment in enumerate(segments):
        if segment == "locations" and idx + 1 < len(segments):
            location = segments[idx + 1]
            if location in DISCOVERY_ENGINE_LOCATIONS:
                return DISCOVERY_ENGINE_LOCATIONS[location], "/".join(segments), is_get_iam_policy
            break
    raise CloudQueryError("Discovery Engine query failed")


def _merge_paginated_payload(combined: dict[str, Any] | None, payload: dict[str, Any]) -> dict[str, Any]:
    if combined is None:
        return dict(payload)
    for key, value in payload.items():
        if isinstance(value, list):
            existing = combined.get(key)
            if isinstance(existing, list):
                combined[key] = [*existing, *value]
            elif existing is None:
                combined[key] = list(value)
    return combined


def _paginated_rest_get(
    base_url: str,
    token: str,
    fetcher: Callable[[str, str], Any],
    service_label: str,
) -> Any:
    page_token: str | None = None
    seen_tokens: set[str] = set()
    combined: dict[str, Any] | None = None
    while True:
        params = {"pageSize": "100"}
        if page_token:
            params["pageToken"] = page_token
        payload = fetcher(f"{base_url}?{urlencode(params)}", token)
        if payload is None:
            if page_token is not None or combined is not None:
                raise CloudQueryError(f"{service_label} query failed")
            return None
        if not isinstance(payload, dict):
            return payload
        combined = _merge_paginated_payload(combined, payload)
        next_token = payload.get("nextPageToken")
        if not next_token:
            combined.pop("nextPageToken", None)
            return combined
        page_token = str(next_token)
        if page_token in seen_tokens:
            raise CloudQueryError(f"{service_label} query failed")
        seen_tokens.add(page_token)


def query_vertex_ai(arguments: Sequence[str]) -> Any:
    """Run a read-only Vertex AI v1 REST GET query. Returns None when the resource does not exist."""
    region, path = _vertex_ai_region_and_path(arguments)
    token = _access_token()
    base_url = f"https://{region}-aiplatform.googleapis.com/v1/{path}"
    return _paginated_rest_get(base_url, token, _vertex_ai_get, "Vertex AI")


def query_discovery_engine(arguments: Sequence[str]) -> Any:
    """Run a read-only Discovery Engine v1alpha REST query (GET, or POST strictly for :getIamPolicy)."""
    prefix, path, is_get_iam_policy = _discovery_engine_location_and_path(arguments)
    token = _access_token(access_denied_message="Discovery Engine access denied")
    base_url = f"https://{prefix}discoveryengine.googleapis.com/v1alpha/{path}"
    if is_get_iam_policy:
        return _discovery_engine_request(base_url, token, method="POST", body={})
    return _paginated_rest_get(base_url, token, _discovery_engine_request, "Discovery Engine")


@dataclass(frozen=True)
class Environment:
    project: str
    region: str
    repository: str
    repository_id: str
    owner_id: str
    manifest: Mapping[str, Any]
    gcloud: JsonQuery
    github: JsonQuery
    vertex_ai: JsonQuery = query_vertex_ai
    discovery_engine: JsonQuery = query_discovery_engine

    def service_account_email(self, name: str) -> str:
        return f"{name}@{self.project}.iam.gserviceaccount.com"
