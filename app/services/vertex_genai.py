"""Unified google-genai Vertex AI structured-JSON client for Critic and LLM Judges.

Replaces the deprecated ``vertexai.generative_models`` module for newer Gemini 3.x / 4.x
models:
- Routes Gemini 4 models (which are deployed on ``eu`` / ``us`` / ``global`` multi-region
  endpoints rather than single regions like ``europe-west4``) to the matching data-residency
  multi-region (``europe-*`` -> ``eu``, ``us-*`` -> ``us``, otherwise ``global``).
- Omits legacy sampling parameters (``temperature``) on Gemini 3.x / 4.x models where they
  are unsupported or ignored, and sets ``thinking_config.thinking_level`` instead.
- Preserves ``temperature`` for legacy Gemini 2.x models.
"""
from __future__ import annotations

from typing import Any

from app.services.llm_schema import gemini_token_usage

_GEMINI_4_MULTI_REGIONS = frozenset({"global", "eu", "us"})


def resolve_vertex_location(model_name: str, vertex_location: str) -> str:
    """Resolve the Vertex AI endpoint location compatible with ``model_name``."""
    location = vertex_location.strip()
    if model_name.strip().lower().startswith("gemini-4-"):
        if location in _GEMINI_4_MULTI_REGIONS:
            return location
        if location.startswith("europe-"):
            return "eu"
        if location.startswith("us-"):
            return "us"
        return "global"
    return location


def uses_thinking_level_only(model_name: str) -> bool:
    """Return True when the model uses ``thinking_level`` and drops legacy ``temperature``."""
    return model_name.strip().lower().startswith(("gemini-3", "gemini-4"))


def generate_structured_json(
    *,
    model_name: str,
    prompt: str,
    vertex_project: str,
    vertex_location: str,
    response_schema: dict[str, Any] | None = None,
    temperature: float | None = 0.0,
    thinking_level: str | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, dict[str, int]]:
    """Call Vertex AI via ``google-genai`` and return ``(json_text, token_usage)``."""
    from google import genai
    from google.genai import types

    resolved_location = resolve_vertex_location(model_name, vertex_location)
    config_kwargs: dict[str, Any] = {
        "response_mime_type": "application/json",
    }
    if response_schema is not None:
        config_kwargs["response_schema"] = response_schema
    if uses_thinking_level_only(model_name):
        if thinking_level and thinking_level.strip():
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level.strip().upper())
            )
    elif temperature is not None:
        config_kwargs["temperature"] = temperature

    config = types.GenerateContentConfig(**config_kwargs)
    client_kwargs: dict[str, Any] = {
        "enterprise": True,
        "project": vertex_project,
        "location": resolved_location,
    }
    if timeout_seconds is not None and timeout_seconds > 0:
        client_kwargs["http_options"] = types.HttpOptions(timeout=int(timeout_seconds * 1000))
    with genai.Client(**client_kwargs) as client:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
    text = response.text
    if text is None or not text.strip():
        raise RuntimeError("empty_model_response")
    return text, gemini_token_usage(response)
