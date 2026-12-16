"""Prices one analysis run: every trace step with its own model plus embeddings."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from app.schemas.analyze import TraceStep
from app.services.cost_model import (
    CHARACTER_USAGE_FIELD,
    CostEstimate,
    UsageLine,
    price_lines,
)
from app.settings import Settings, get_settings

UNATTRIBUTED_STEP = "unattributed_model_calls"
EMBEDDING_STEP = "query_embeddings"
SYNTHESIZER_STEP = "decision_synthesizer"


def model_for_agent(agent_name: str, settings: Settings) -> str:
    """Return the Gemini model an agent runs on."""
    if agent_name == "critic_guardrail":
        return settings.CRITIC_MODEL
    if agent_name == SYNTHESIZER_STEP:
        return settings.SYNTHESIZER_MODEL
    return settings.GEMINI_MODEL


def price_trace(
    steps: Sequence[TraceStep],
    total_token_usage: Mapping[str, int],
    *,
    embedding_model: str | None = None,
    embedding_characters: int = 0,
    synthesizer_token_usage: Mapping[str, int] | None = None,
    settings: Settings | None = None,
) -> tuple[CostEstimate, dict[str, Any]]:
    """Return the run's cost estimate and the JSON-ready per-step breakdown."""
    configured_settings = settings or get_settings()
    lines = [
        UsageLine(
            f"{step.sequence}:{step.agent_name}",
            model_for_agent(step.agent_name, configured_settings),
            step.token_usage,
        )
        for step in steps
    ]
    has_synthesizer_usage = bool(synthesizer_token_usage and any(synthesizer_token_usage.values()))
    if has_synthesizer_usage and synthesizer_token_usage is not None:
        lines.append(
            UsageLine(SYNTHESIZER_STEP, configured_settings.SYNTHESIZER_MODEL, synthesizer_token_usage)
        )
    unattributed = _unattributed_usage(
        steps,
        total_token_usage,
        extra_attributed=synthesizer_token_usage if has_synthesizer_usage else None,
    )
    if unattributed:
        lines.append(
            UsageLine(UNATTRIBUTED_STEP, configured_settings.GEMINI_MODEL, unattributed)
        )
    if embedding_model is not None and embedding_characters:
        lines.append(
            UsageLine(EMBEDDING_STEP, embedding_model, {CHARACTER_USAGE_FIELD: embedding_characters})
        )
    report = price_lines(lines, settings=configured_settings)
    breakdown = {
        "status": report.estimate.status,
        "unpriced_models": list(report.estimate.unpriced_models),
        "lines": list(report.breakdown),
    }
    return report.estimate, breakdown


def _add_usage(attributed: dict[str, int], usage: Mapping[str, int]) -> None:
    for field_name, value in usage.items():
        attributed[field_name] = attributed.get(field_name, 0) + value


def _unattributed_usage(
    steps: Sequence[TraceStep],
    total_token_usage: Mapping[str, int],
    *,
    extra_attributed: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Usage in the run total that no trace step reports (typed services, revision loop)."""
    attributed: dict[str, int] = {}
    for step in steps:
        _add_usage(attributed, step.token_usage)
    if extra_attributed:
        _add_usage(attributed, extra_attributed)
    remainder = {
        field_name: total - attributed.get(field_name, 0)
        for field_name, total in total_token_usage.items()
    }
    return {field_name: value for field_name, value in remainder.items() if value > 0}
