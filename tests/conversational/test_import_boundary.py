"""Offline import-boundary, dependency, and naming-hygiene tests for conversational_agent."""
from __future__ import annotations

import ast
from importlib.metadata import version as package_version
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PACKAGE_DIR = REPO_ROOT / "conversational_agent"
TESTS_DIR = REPO_ROOT / "tests" / "conversational"
FORBIDDEN_TOP_MODULES = frozenset(
    {
        "app",
        "agents",
        "sqlalchemy",
        "psycopg2",
        "yfinance",
        "pandas",
        "alembic",
        "pgvector",
    }
)
FORBIDDEN_REQUIREMENTS = (
    "sqlalchemy",
    "psycopg2",
    "yfinance",
    "pandas",
    "alembic",
    "pgvector",
)
WEEK_PATTERN = re.compile(r"\bweek\s*\d+\b", re.IGNORECASE)


def _iter_imported_top_modules(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((alias.name.split(".")[0], node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append((node.module.split(".")[0], node.lineno))
    return imports


def test_conversational_agent_has_zero_forbidden_imports():
    py_files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert py_files, "Expected Python modules under conversational_agent/"

    violations: list[str] = []
    for py_file in py_files:
        for top_module, lineno in _iter_imported_top_modules(py_file):
            if top_module in FORBIDDEN_TOP_MODULES:
                rel = py_file.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{lineno} imports forbidden module {top_module!r}")

    assert not violations, f"Import boundary violations: {violations}"


REQUIRED_TELEMETRY_REQUIREMENTS = (
    "opentelemetry-api==",
    "opentelemetry-sdk==",
    "opentelemetry-exporter-otlp-proto-http==",
    "opentelemetry-instrumentation-google-genai==",
    "opentelemetry-instrumentation-httpx==",
    "opentelemetry-instrumentation-grpc==",
)


def test_conversational_agent_requirements_are_minimal():
    req_path = PACKAGE_DIR / "requirements.txt"
    assert req_path.exists(), "conversational_agent/requirements.txt must exist"
    content = req_path.read_text(encoding="utf-8").lower()
    adk_version = package_version("google-adk").lower()
    assert f"google-adk=={adk_version}" in content
    for forbidden in FORBIDDEN_REQUIREMENTS:
        assert forbidden not in content, f"Forbidden dependency {forbidden!r} found in requirements.txt"


def test_conversational_agent_requirements_include_agent_engine_telemetry():
    req_path = PACKAGE_DIR / "requirements.txt"
    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for prefix in REQUIRED_TELEMETRY_REQUIREMENTS:
        assert any(line.startswith(prefix) for line in lines), (
            f"Missing required Agent Engine telemetry pin {prefix!r} in conversational_agent/requirements.txt"
        )
    versions = {line.split("==", 1)[0]: line.split("==", 1)[1] for line in lines if "==" in line}
    assert versions["opentelemetry-sdk"] == versions["opentelemetry-api"]
    assert versions["opentelemetry-exporter-otlp-proto-http"] == versions["opentelemetry-api"]


def test_no_roadmap_week_numbers_in_conversational_package_or_tests():
    files = [*sorted(PACKAGE_DIR.rglob("*.py")), *sorted(TESTS_DIR.rglob("*.py"))]
    matches: list[str] = []
    for path in files:
        if path.name == "test_import_boundary.py":
            continue
        text = path.read_text(encoding="utf-8")
        if WEEK_PATTERN.search(text):
            matches.append(str(path.relative_to(REPO_ROOT)))
    assert not matches, f"Roadmap week references are forbidden: {matches}"
