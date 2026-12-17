"""Strict schemas for system-level LLM Judge projections, verdicts, and reports."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SYSTEM_JUDGES_SCHEMA_VERSION: Literal["1.0"] = "1.0"
SYSTEM_JUDGES_PROMPT_VERSION: Literal["system-judges.v1"] = "system-judges.v1"

MemoDecision = Literal["trade", "watchlist", "no_trade"]
JudgeAFailureMode = Literal[
    "none",
    "dropped_high_risk",
    "softened_materiality",
    "phantom_claim",
    "other",
]
JudgeBFailureMode = Literal[
    "none",
    "conflict_ignored",
    "unjustified_resolution",
    "missing_change_condition",
    "other",
]
JudgeCFailureMode = Literal[
    "none",
    "verdict_evidence_contradiction",
    "tone_confidence_mismatch",
    "other",
]
JudgeDPreferred = Literal["option_a", "option_b", "tie"]
JudgeDWinner = Literal["post_critic", "pre_critic", "tie", "inconsistent"]


def _require_non_empty(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty.")
    return value


class SpecialistViewProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_name: str
    status: str
    overall_signal: str
    findings: list[dict[str, object]] = Field(default_factory=list)
    summary: str = ""


class TensionProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    conflict_type: str
    fundamental_signal: str
    technical_signal: str
    technical_trend_state: str = "unknown"
    technical_momentum_state: str = "unknown"
    technical_risk_flag_categories: list[str] = Field(default_factory=list)
    supplemental_chunk_ids: list[int] = Field(default_factory=list)
    supplemental_evidence_chunks: list[dict[str, object]] = Field(default_factory=list)
    date_window_days: int = 0
    retrieval_query: str
    summary: str


class MemoProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: MemoDecision
    confidence: float | None = None
    thesis: str
    key_reasons: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    what_would_change: list[str] = Field(default_factory=list)
    rendered_text: str = ""


class CritiqueObjectionProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    objection_id: str
    category: str
    severity: str
    source: str
    claim: str


class SystemRunProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    ticker: str
    as_of_date: str | None = None
    baseline_decision: str | None = None
    final_decision: str | None = None
    deterministic_warning_codes: list[str] = Field(default_factory=list)
    deterministic_reasons: list[str] = Field(default_factory=list)
    deterministic_diagnosis: dict[str, object] | None = None
    analyst_views: list[SpecialistViewProjection] = Field(default_factory=list)
    cross_domain_tension: TensionProjection | None = None
    pre_critic_memo: MemoProjection | None = None
    post_critic_memo: MemoProjection | None = None
    final_memo: MemoProjection | None = None
    critic_verdict: str | None = None
    critic_objections: list[CritiqueObjectionProjection] = Field(default_factory=list)
    revision_performed: bool = False
    revision_objection_ids: list[str] = Field(default_factory=list)


class JudgeASynthesisFidelityVerdict(BaseModel):
    """Reasoning-first Gemini verdict schema for Judge A (synthesis fidelity)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_quotes: list[str]
    reasoning: str
    all_high_risks_preserved: bool
    materiality_not_softened: bool
    no_phantom_claims: bool
    failure_mode: JudgeAFailureMode

    @field_validator("reasoning")
    @classmethod
    def _validate_reasoning(cls, value: str) -> str:
        return _require_non_empty(value, "reasoning")


class JudgeBConflictResolutionVerdict(BaseModel):
    """Reasoning-first Gemini verdict schema for Judge B (cross-domain tension resolution)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_quotes: list[str]
    reasoning: str
    conflict_acknowledged: bool
    resolution_justified: bool
    change_condition_targeted: bool
    failure_mode: JudgeBFailureMode

    @field_validator("reasoning")
    @classmethod
    def _validate_reasoning(cls, value: str) -> str:
        return _require_non_empty(value, "reasoning")


class JudgeCCoherenceVerdict(BaseModel):
    """Reasoning-first Gemini verdict schema for Judge C (coherence and tone alignment)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_quotes: list[str]
    reasoning: str
    verdict_follows_from_evidence: bool
    tone_matches_confidence: bool
    failure_mode: JudgeCFailureMode

    @field_validator("reasoning")
    @classmethod
    def _validate_reasoning(cls, value: str) -> str:
        return _require_non_empty(value, "reasoning")


class JudgeDRevisionPairwiseVerdict(BaseModel):
    """Reasoning-first Gemini verdict schema for single-pass Judge D pairwise comparison."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_quotes: list[str]
    reasoning: str
    preferred: JudgeDPreferred
    objections_substantively_resolved: bool
    regression_introduced: bool

    @field_validator("reasoning")
    @classmethod
    def _validate_reasoning(cls, value: str) -> str:
        return _require_non_empty(value, "reasoning")


class JudgeDPositionSwappedResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    forward_preferred: JudgeDPreferred
    swapped_preferred: JudgeDPreferred
    position_consistent: bool
    winner: JudgeDWinner
    objections_substantively_resolved: bool
    regression_introduced: bool
    reasoning: str
    token_usage: dict[str, int] = Field(default_factory=dict)


class SystemJudgesVersionStamp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_model_name: str
    judge_prompt_version: str
    judge_schema_version: str


class SystemRunJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    ticker: str
    as_of_date: str | None = None
    judge_a: JudgeASynthesisFidelityVerdict | None = None
    judge_b: JudgeBConflictResolutionVerdict | None = None
    judge_c: JudgeCCoherenceVerdict | None = None
    judge_d: JudgeDPositionSwappedResult | None = None
    judge_errors: dict[str, str] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0


class SystemJudgesMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_count: int
    evaluated_run_count: int
    failed_judge_count: int
    judge_a_count: int
    judge_b_count: int
    judge_c_count: int
    judge_d_count: int
    judge_a_pass_rate: float | None = None
    judge_b_pass_rate: float | None = None
    judge_c_pass_rate: float | None = None
    judge_d_consistency_rate: float | None = None
    post_critic_win_rate: float | None = None
    regression_rate: float | None = None
    overall_system_pass_rate: float | None = None
    token_usage: dict[str, float | None] = Field(default_factory=dict)


class SystemJudgesReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    versions: SystemJudgesVersionStamp
    metrics: SystemJudgesMetrics
    runs: list[SystemRunJudgment] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
