"""Scrub anything that must not appear in a public comment or job log."""
from __future__ import annotations

import re

URL: re.Pattern[str] = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
EMAIL: re.Pattern[str] = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PROJECT_NUMBER: re.Pattern[str] = re.compile(r"(projects/)\d+")
LONG_NUMBER: re.Pattern[str] = re.compile(r"\b\d{9,}\b")
JWT: re.Pattern[str] = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
LONG_IDENTIFIER: re.Pattern[str] = re.compile(r"\b[A-Za-z0-9_-]{32,}\b")

__all__ = [
    "URL",
    "EMAIL",
    "PROJECT_NUMBER",
    "LONG_NUMBER",
    "JWT",
    "LONG_IDENTIFIER",
    "redact",
]


def redact(text: str) -> str:
    """Replace URLs, emails, project numbers, JWTs and long identifiers with placeholders."""
    scrubbed = URL.sub("[url]", text)
    scrubbed = EMAIL.sub("[email]", scrubbed)
    scrubbed = PROJECT_NUMBER.sub(r"\1[project-number]", scrubbed)
    scrubbed = LONG_NUMBER.sub("[id]", scrubbed)
    scrubbed = JWT.sub("[id]", scrubbed)
    return LONG_IDENTIFIER.sub("[id]", scrubbed)
