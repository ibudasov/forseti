from __future__ import annotations

from typing import Any, Literal, Optional, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

SYNTHESIZER_CONTRACT = Literal["legacy", "typed"]
MEMO_DECISION = Literal["trade", "watchlist", "no_trade"]


class DecisionMemoItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim: str
    metric_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[int] = Field(default_factory=list)
    warning_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_claim(self) -> "DecisionMemoItem":
        if not self.claim.strip():
            raise ValueError("Memo claims must not be empty.")
        return self


class DecisionMemo(BaseModel):
    """Validated, cited memo exposed to API users; the risk block is rendered from rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thesis: str
    key_reasons: list[DecisionMemoItem] = Field(default_factory=list)
    key_risks: list[DecisionMemoItem] = Field(default_factory=list)
    what_would_change: list[DecisionMemoItem] = Field(default_factory=list)
    risk_block: str


class SynthesizerEffect(BaseModel):
    """Persisted outcome of the typed Decision Synthesizer for one agent run."""

    model_config = ConfigDict(extra="forbid")

    contract: SYNTHESIZER_CONTRACT
    prompt_version: str
    fallback_used: bool
    baseline_decision: Optional[MEMO_DECISION] = None
    proposed_decision: MEMO_DECISION
    final_decision: MEMO_DECISION
    decision_changed: bool = False
    downgrade_reason_codes: list[str] = Field(default_factory=list)
    validation_failures: list[str] = Field(default_factory=list)
    memo_hash: str

    @model_serializer(mode="wrap")
    def _serialize_preserving_legacy_defaults(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if (
            self.contract == "legacy"
            and self.baseline_decision is None
            and not self.decision_changed
            and not self.downgrade_reason_codes
        ):
            data.pop("baseline_decision", None)
            data.pop("decision_changed", None)
            data.pop("downgrade_reason_codes", None)
        return data

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        core_schema: CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        stripped = dict(core_schema)
        stripped.pop("serialization", None)
        return handler(cast(CoreSchema, stripped))
