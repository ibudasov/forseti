"""Frozen schemas for Judge Calibration corpus, metrics, and pass/fail gates."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.component_judge import ComponentEntailment
from app.schemas.fundamentals import CitedFinding, FundamentalAnalysisRequest
from app.schemas.system_judges import SystemRunProjection
from app.services.cost_model import CostStatus

CALIBRATION_SCHEMA_VERSION: Literal["1.0"] = "1.0"
MIN_BAD_CLAIM_RECALL = 0.85
MIN_COHENS_KAPPA = 0.75

ComponentSampleSource = Literal["human_shadow", "frozen_eval", "synthetic_mutation"]
SystemSampleSource = Literal["human_shadow", "synthetic_mutation"]
SystemJudgeId = Literal["A", "B", "C", "D"]
CalibrationJudgeKey = Literal["component", "system_A", "system_B", "system_C", "system_D"]


class ComponentCalibrationSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    source: ComponentSampleSource
    mutation_type: str
    case_id: str
    request: FundamentalAnalysisRequest
    finding: CitedFinding
    expected_is_bad: bool
    expected_entailment: ComponentEntailment
    expected_direction_consistent: bool

    @model_validator(mode="after")
    def _validate_consistency(self) -> "ComponentCalibrationSample":
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be empty.")
        computed_bad = (self.expected_entailment != "supported") or (
            not self.expected_direction_consistent
        )
        if self.expected_is_bad != computed_bad:
            raise ValueError(
                "expected_is_bad must equal (expected_entailment != 'supported' or not expected_direction_consistent)."
            )
        return self


class SystemCalibrationSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    source: SystemSampleSource
    mutation_type: str
    judge_id: SystemJudgeId
    projection: SystemRunProjection
    expected_is_failure: bool

    @model_validator(mode="after")
    def _validate_sample(self) -> "SystemCalibrationSample":
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be empty.")
        if self.judge_id == "B" and self.projection.cross_domain_tension is None:
            raise ValueError("Judge B calibration sample requires cross_domain_tension.")
        if self.judge_id == "D" and not (
            self.projection.revision_performed
            and self.projection.pre_critic_memo is not None
            and self.projection.post_critic_memo is not None
        ):
            raise ValueError(
                "Judge D calibration sample requires revision_performed with pre_critic_memo and post_critic_memo."
            )
        return self


class CalibrationCorpus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = CALIBRATION_SCHEMA_VERSION
    description: str = ""
    component_samples: list[ComponentCalibrationSample] = Field(default_factory=list)
    system_samples: list[SystemCalibrationSample] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> "CalibrationCorpus":
        component_ids = [sample.sample_id for sample in self.component_samples]
        if len(component_ids) != len(set(component_ids)):
            raise ValueError("Duplicate sample_id in component_samples.")
        system_ids = [sample.sample_id for sample in self.system_samples]
        if len(system_ids) != len(set(system_ids)):
            raise ValueError("Duplicate sample_id in system_samples.")
        return self


class ConfusionMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    tn: int = Field(ge=0)
    fn: int = Field(ge=0)


class PerJudgeCalibrationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_key: CalibrationJudgeKey
    sample_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    confusion_matrix: ConfusionMatrix
    bad_claim_recall: float
    precision: float
    cohens_kappa: float
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)


class JudgeLevelVersionStamp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_model_name: str
    judge_prompt_version: str
    judge_schema_version: str


class CalibrationVersionStamps(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component: JudgeLevelVersionStamp
    system: JudgeLevelVersionStamp


class CalibrationGateResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    min_bad_claim_recall: float = MIN_BAD_CLAIM_RECALL
    min_cohens_kappa: float = MIN_COHENS_KAPPA
    failures: list[str] = Field(default_factory=list)


class CalibrationSampleOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str
    judge_key: CalibrationJudgeKey
    source: str
    mutation_type: str
    expected_is_bad: bool
    predicted_is_bad: bool | None = None
    correct: bool | None = None
    failure_mode: str | None = None
    position_consistent: bool | None = None
    reasoning: str = ""
    error: str | None = None
    token_usage: dict[str, int] = Field(default_factory=dict)


class CalibrationMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_count: int = Field(ge=0)
    evaluated_count: int = Field(ge=0)
    failed_judge_count: int = Field(ge=0)
    confusion_matrix: ConfusionMatrix
    bad_claim_recall: float
    precision: float
    cohens_kappa: float
    per_judge: dict[str, PerJudgeCalibrationMetrics] = Field(default_factory=dict)
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)
    judge_d_position_swap_consistency_rate: float | None = None
    token_usage: dict[str, float | None] = Field(default_factory=dict)
    estimated_cost_usd: float | None = None
    cost_status: CostStatus = "priced"


class CalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = CALIBRATION_SCHEMA_VERSION
    versions: CalibrationVersionStamps
    metrics: CalibrationMetrics
    gate: CalibrationGateResult
    samples: list[CalibrationSampleOutcome] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)

    @property
    def per_judge(self) -> dict[str, PerJudgeCalibrationMetrics]:
        return self.metrics.per_judge

    @property
    def overall(self) -> CalibrationMetrics:
        return self.metrics

    @property
    def failure_mode_counts(self) -> dict[str, int]:
        return self.metrics.failure_mode_counts

    @property
    def judge_d_position_swap_consistency_rate(self) -> float | None:
        return self.metrics.judge_d_position_swap_consistency_rate

    @property
    def token_usage(self) -> dict[str, float | None]:
        return self.metrics.token_usage

    @property
    def estimated_cost_usd(self) -> float | None:
        return self.metrics.estimated_cost_usd
