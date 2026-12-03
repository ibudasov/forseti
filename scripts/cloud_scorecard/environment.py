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


def _access_token() -> str:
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
            raise CloudQueryError("Vertex AI access denied")
        raise CloudQueryError("gcloud could not create an access token")
    token = completed.stdout.strip()
    if not token:
        raise CloudQueryError("gcloud returned an empty access token")
    return token


def _vertex_ai_get(url: str, token: str) -> Any:
    request = Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urlopen(request, timeout=QUERY_TIMEOUT_SECONDS) as response:
            raw = response.read().decode("utf-8")
    except HTTPError as error:
        if error.code == 404:
            return None
        if error.code == 403:
            raise CloudQueryError("Vertex AI access denied") from error
        raise CloudQueryError("Vertex AI query failed") from error
    except (http.client.HTTPException, OSError, URLError, TimeoutError, UnicodeDecodeError, ValueError) as error:
        raise CloudQueryError("Vertex AI query failed") from error
    try:
        return json.loads(raw or "null")
    except json.JSONDecodeError as error:
        raise CloudQueryError("Vertex AI query failed") from error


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


def query_vertex_ai(arguments: Sequence[str]) -> Any:
    """Run a read-only Vertex AI v1 REST GET query. Returns None when the resource does not exist."""
    region, path = _vertex_ai_region_and_path(arguments)
    token = _access_token()
    base_url = f"https://{region}-aiplatform.googleapis.com/v1/{path}"
    page_token: str | None = None
    seen_tokens: set[str] = set()
    combined: dict[str, Any] | None = None
    while True:
        params = {"pageSize": "100"}
        if page_token:
            params["pageToken"] = page_token
        payload = _vertex_ai_get(f"{base_url}?{urlencode(params)}", token)
        if payload is None:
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
            raise CloudQueryError("Vertex AI query failed")
        seen_tokens.add(page_token)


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

    def service_account_email(self, name: str) -> str:
        return f"{name}@{self.project}.iam.gserviceaccount.com"
