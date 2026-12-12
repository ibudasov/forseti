"""Frozen schemas for release-eval baseline diffing and aggregated reports."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.services.cost_model import CostStatus

RELEASE_EVAL_SCHEMA_VERSION: Literal["1.0"] = "1.0"

MetricDirection = Literal["higher_is_better", "lower_is_better", "neutral"]
MetricDiffStatus = Literal[
    "improved",
    "within_noise_band",
    "regression",
    "not_run",
    "no_runs_in_window",
]
ReleaseEvalSuite = Literal["component", "system", "calibration"]
ReleaseEvalVerdict = Literal["PASS", "FAIL"]


class BaselineMetricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    direction: MetricDirection
    noise_tolerance: float = Field(ge=0.0, default=0.03)


class ReleaseEvalBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = RELEASE_EVAL_SCHEMA_VERSION
    metrics: dict[str, BaselineMetricSpec]


class MetricComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: str
    suite: Literal["component", "system"]
    direction: MetricDirection
    baseline: float
    current: float | None = None
    delta: float | None = None
    noise_tolerance: float = Field(ge=0.0)
    status: MetricDiffStatus


class ReleaseEvalJudgeVersions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component: dict[str, str] | None = None
    system: dict[str, str] | None = None
    calibration_component: dict[str, str] | None = None
    calibration_system: dict[str, str] | None = None


class ReleaseEvalCostSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_prompt_tokens: int = Field(ge=0)
    total_candidates_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float | None = None
    cost_status: CostStatus
    formatted_cost_usd: str


class CalibrationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    sample_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    failed_judge_count: int = Field(ge=0)
    bad_claim_recall: float
    precision: float
    cohens_kappa: float
    judge_d_position_swap_consistency_rate: float | None = None
    failures: list[str] = Field(default_factory=list)


class FlaggedCaseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: ReleaseEvalSuite
    identifier: str
    ticker: str | None = None
    failure_mode: str
    details: str
    reasoning: str


class ReleaseEvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = RELEASE_EVAL_SCHEMA_VERSION
    verdict: ReleaseEvalVerdict
    suites_included: list[ReleaseEvalSuite]
    versions: ReleaseEvalJudgeVersions
    cost: ReleaseEvalCostSummary
    comparisons: list[MetricComparison] = Field(default_factory=list)
    calibration: CalibrationSummary | None = None
    flagged_cases: list[FlaggedCaseSummary] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
