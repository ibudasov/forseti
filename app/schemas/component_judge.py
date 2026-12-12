from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

COMPONENT_JUDGE_SCHEMA_VERSION: Literal["1.0"] = "1.0"
COMPONENT_JUDGE_PROMPT_VERSION: Literal["component-judge.v1"] = "component-judge.v1"

ComponentFailureMode = Literal[
    "none",
    "ungrounded_claim",
    "overstated_magnitude_or_certainty",
    "direction_mismatch",
    "wrong_attribution",
    "stale_or_irrelevant_citation",
    "other",
]
ComponentEntailment = Literal["supported", "overstated", "unsupported"]
ComponentClaimBucket = Literal["finding", "contradiction", "material_red_flag"]


class ComponentJudgeVerdict(BaseModel):
    """Reasoning-first LLM verdict for a single CitedFinding.

    Passed directly to ``inline_response_schema`` for Vertex AI structured output,
    so all fields must remain non-Optional concrete types.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cited_evidence_quotes: list[str]
    reasoning: str
    entailment: ComponentEntailment
    direction_consistent: bool
    failure_mode: ComponentFailureMode

    @field_validator("reasoning")
    @classmethod
    def _validate_reasoning_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ComponentJudgeVerdict reasoning must not be empty.")
        return value


class ComponentJudgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    finding_id: str
    category: str
    direction: Literal["positive", "negative", "mixed"]
    materiality: Literal["low", "medium", "high"]
    claim: str
    metric_ids: list[str]
    chunk_ids: list[int]
    resolved_chunks: list[dict[str, object]]
    resolved_metrics: list[dict[str, object]]
    unresolved_metric_ids: list[str]
    unresolved_chunk_ids: list[int]


class ComponentFindingJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    run_id: str
    ticker: str
    finding_id: str
    claim_bucket: ComponentClaimBucket
    category: str
    direction: str
    materiality: str
    claim: str
    metric_ids: list[str]
    chunk_ids: list[int]
    unresolved_metric_ids: list[str]
    unresolved_chunk_ids: list[int]
    verdict: ComponentJudgeVerdict | None = None
    error: str | None = None
    short_circuited: bool = False
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


class ComponentJudgeVersionStamp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_model_name: str
    judge_prompt_version: str
    judge_schema_version: str


class ComponentJudgeMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_count: int
    evaluated_case_count: int
    claim_count: int
    evaluated_claim_count: int
    failed_judge_count: int
    semantic_faithfulness_rate: float
    overstatement_rate: float
    semantic_unsupported_rate: float
    direction_mismatch_rate: float
    failure_mode_counts: dict[str, int]
    token_usage: dict[str, float | None]


class ComponentJudgeReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    versions: ComponentJudgeVersionStamp
    metrics: ComponentJudgeMetrics
    findings: list[ComponentFindingJudgment]
    failures: list[str]
