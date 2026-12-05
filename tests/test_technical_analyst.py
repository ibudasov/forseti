from __future__ import annotations

import json
import sys
import types
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from app.domain.technicals import DeterministicTechnicalAnalysis, TechnicalMetricRef, TechnicalRuleResult
from app.schemas.technicals import (
    TechnicalAnalysisRequest,
    TechnicalAssessmentResponse,
    TechnicalContextCoverage,
    TechnicalFact,
)
from app.services.technical_analyst import (
    GeminiTechnicalModel,
    ModelOutput,
    RetryableModelError,
    TechnicalAnalyst,
    _technical_response_schema,
    build_technical_analyst_prompt,
)


class _FakeModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.model_name = "fake-gemini"

    def generate(self, prompt: str) -> ModelOutput:
        self.prompts.append(prompt)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return ModelOutput(text=output, token_usage={"total_token_count": 9})


class _AssertNeverCalledModel:
    model_name = "never-called"

    def generate(self, prompt: str) -> ModelOutput:
        del prompt
        raise AssertionError("model must not be called when coverage is insufficient")


def test_gemini_model_enforces_technical_response_schema(monkeypatch):
    request = _request()
    captured_config = {}
    fake_vertexai = types.ModuleType("vertexai")
    fake_vertexai.init = lambda **kwargs: None
    fake_generative_models = types.ModuleType("vertexai.generative_models")

    class _FakeGemini:
        def __init__(self, model_name):
            del model_name

        def generate_content(self, prompt, generation_config):
            del prompt
            captured_config.update(generation_config)
            return types.SimpleNamespace(text=_response_json(request), usage_metadata=None)

    class _FakeGenerationConfig:
        @classmethod
        def from_dict(cls, config):
            return config

    fake_generative_models.GenerativeModel = _FakeGemini
    fake_generative_models.GenerationConfig = _FakeGenerationConfig
    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.generative_models", fake_generative_models)
    model = GeminiTechnicalModel(
        model_name="fake-gemini",
        vertex_project="project",
        vertex_location="region",
        temperature=0.2,
    )

    model.generate("prompt")

    assert captured_config["response_mime_type"] == "application/json"
    assert captured_config["response_schema"] == _technical_response_schema()
    assert "$defs" not in captured_config["response_schema"]
    assert "$ref" not in json.dumps(captured_config["response_schema"])
    assert "additionalProperties" not in json.dumps(captured_config["response_schema"])
    assert '"const"' not in json.dumps(captured_config["response_schema"])


def test_valid_assessment_is_accepted():
    request = _request()
    analyst = TechnicalAnalyst(model_port=_FakeModel([_response_json(request)]), max_retries=0)

    result = analyst.assess(request)

    assert isinstance(result.response, TechnicalAssessmentResponse)
    assert result.validation.accepted is True
    assert result.response.status == "completed"
    assert result.response.proposed_score_adjustment == -1
    assert result.token_usage == {"total_token_count": 9}
    assert result.latency_ms >= 0


def test_unknown_metric_citation_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["risk_flags"][0]["metric_ids"] = ["unknown_metric:2026-09-08"]
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert "unknown_metric_citation" in result.validation.reason_codes
    assert result.response.status == "failed"
    assert result.response.proposed_score_adjustment == 0


def test_material_uncited_finding_fails_schema_validation():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["risk_flags"][0]["metric_ids"] = []
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["schema_validation_failed"]


def test_uncited_numeric_claim_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["risk_flags"][0]["claim"] = "RSI has dropped sharply to 72.3, a fabricated reading."
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["uncited_numeric_claim"]


def test_claim_numbers_accept_fraction_or_percent_form_of_pct_facts():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["risk_flags"][0]["claim"] = "Price is 0.0523 below the 50-day SMA, near swing_low_20 at 100.50."
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is True


def test_negative_adjustment_without_support_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["risk_flags"] = []
    payload["overall_signal"] = "neutral"
    payload["summary"] = "No supporting evidence despite a negative adjustment."
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["negative_adjustment_without_support"]


def test_out_of_range_adjustment_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["proposed_score_adjustment"] = -3
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["adjustment_out_of_bounds"]


def test_duplicate_finding_ids_are_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["contradictions"] = [dict(payload["risk_flags"][0])]
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["schema_validation_failed"]


def test_forbidden_risk_field_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["stop_loss"] = 1.0
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["forbidden_response_field:stop_loss"]


def test_run_id_and_context_hash_mismatches_are_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["run_id"] = "other-run"
    payload["context_hash"] = "other-hash"
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["run_id_mismatch", "context_hash_mismatch"]


def test_malformed_json_retries_once_then_succeeds():
    request = _request()
    analyst = TechnicalAnalyst(
        model_port=_FakeModel(["not json", _response_json(request)]),
        max_retries=1,
    )

    result = analyst.assess(request)

    assert result.validation.accepted is True
    assert result.response.proposed_score_adjustment == -1


def test_malformed_json_without_retry_falls_back_to_neutral():
    request = _request()
    analyst = TechnicalAnalyst(model_port=_FakeModel(["not json"]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["malformed_json"]
    assert result.response.status == "failed"


def test_schema_violation_is_rejected():
    request = _request()
    payload = json.loads(_response_json(request))
    del payload["summary"]
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["schema_validation_failed"]


def test_retryable_model_failure_falls_back_to_neutral():
    request = _request()
    analyst = TechnicalAnalyst(
        model_port=_FakeModel([RetryableModelError("timeout"), RetryableModelError("timeout")]),
        max_retries=1,
    )

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["provider_error:timeout"]
    assert result.response.status == "failed"


def test_prompt_includes_guardrails_and_request_payload():
    request = _request()
    prompt = build_technical_analyst_prompt(request)

    assert "Never compute new indicator values" in prompt
    assert "Never output markdown" in prompt
    assert '"agent_name": "technical_analyst"' in prompt
    assert request.context_hash in prompt
    assert "downgrade-only" in prompt
    assert "days_since_sma_cross" in prompt
    assert "days_to_earnings" in prompt
    assert "Copy metric_id strings verbatim" in prompt
    assert "State fact values directly" in prompt
    assert "request.deterministic_result.rule_results" in prompt


@pytest.mark.parametrize(
    "optional_missing",
    [
        ["days_since_sma_cross"],
        ["days_to_earnings"],
        ["days_since_sma_cross", "days_to_earnings"],
    ],
)
def test_optional_missing_facts_do_not_short_circuit(optional_missing):
    request = _request(coverage_kwargs={"required_facts_missing": optional_missing})
    analyst = TechnicalAnalyst(model_port=_FakeModel([_response_json(request)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is True
    assert result.response.status == "completed"
    assert "insufficient_coverage" not in result.validation.reason_codes


def test_validation_failure_retries_when_max_retries_positive():
    request = _request()
    bad_payload = json.loads(_response_json(request))
    bad_payload["risk_flags"][0]["metric_ids"] = ["unknown_metric:2026-09-08"]
    analyst = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(bad_payload), _response_json(request)]),
        max_retries=1,
    )

    result = analyst.assess(request)

    assert result.validation.accepted is True
    assert result.response.status == "completed"
    assert result.response.proposed_score_adjustment == -1


@pytest.mark.parametrize(
    "coverage_kwargs",
    [
        {"required_facts_missing": ["dist_sma50_pct"]},
        {"bars_stale": True},
    ],
)
def test_insufficient_coverage_short_circuits_without_calling_model(coverage_kwargs):
    request = _request(coverage_kwargs=coverage_kwargs)
    analyst = TechnicalAnalyst(model_port=_AssertNeverCalledModel(), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is False
    assert result.validation.reason_codes == ["insufficient_coverage"]
    assert result.response.status == "insufficient_data"
    assert result.response.proposed_score_adjustment == 0
    assert result.response.trend_state == "unknown"
    assert result.response.momentum_state == "unknown"


def test_raw_output_is_truncated_to_four_thousand_characters():
    request = _request()
    payload = json.loads(_response_json(request))
    payload["summary"] = "x" * 5000
    raw_output = json.dumps(payload)
    analyst = TechnicalAnalyst(model_port=_FakeModel([raw_output]), max_retries=0)

    result = analyst.assess(request)

    assert len(result.raw_output) == 4001
    assert result.raw_output.endswith("…")
    assert len(raw_output) > 4000


def test_comma_thousands_and_realistic_rounding_pass_validation():
    facts = [
        TechnicalFact(
            metric_id="swing_low_20:2026-09-08",
            name="swing_low_20",
            value=Decimal("1250.50"),
            unit="price",
            derivation="min(low) over 20 bars",
        ),
        TechnicalFact(
            metric_id="dist_sma50_pct:2026-09-08",
            name="dist_sma50_pct",
            value=Decimal("0.0234"),
            unit="pct",
            derivation="(close - sma_50) / sma_50",
        ),
        TechnicalFact(
            metric_id="rsi_14_5d_change:2026-09-08",
            name="rsi_14_5d_change",
            value=Decimal("1.2345"),
            unit="rsi_points",
            derivation="rsi_14_t - rsi_14_t-5",
        ),
    ]
    request = _request().model_copy(update={"facts": facts})
    payload = json.loads(_response_json(request))
    payload["risk_flags"][0]["metric_ids"] = [
        "swing_low_20:2026-09-08",
        "dist_sma50_pct:2026-09-08",
        "rsi_14_5d_change:2026-09-08",
    ]
    payload["risk_flags"][0]["claim"] = (
        "Price is 2.3% above the 50-day SMA near swing_low_20 at 1,250.50 with 5d RSI change of 1.23."
    )
    analyst = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0)

    result = analyst.assess(request)

    assert result.validation.accepted is True


def test_unsigned_percentage_matches_negative_pct_only_with_downward_wording():
    facts = [
        TechnicalFact(
            metric_id="dist_sma50_pct:2026-09-08",
            name="dist_sma50_pct",
            value=Decimal("-0.0523"),
            unit="pct",
            derivation="(close - sma_50) / sma_50",
        ),
    ]
    neg_request = _request().model_copy(update={"facts": facts})

    # Unsigned magnitude + downward wording -> accepted
    payload_down = json.loads(_response_json(neg_request))
    payload_down["risk_flags"][0]["metric_ids"] = ["dist_sma50_pct:2026-09-08"]
    payload_down["risk_flags"][0]["claim"] = "Price is 5.23% below the 50-day SMA."
    assert TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload_down)]), max_retries=0).assess(
        neg_request
    ).validation.accepted is True

    # Unsigned magnitude WITHOUT downward wording -> rejected
    payload_up = json.loads(_response_json(neg_request))
    payload_up["risk_flags"][0]["metric_ids"] = ["dist_sma50_pct:2026-09-08"]
    payload_up["risk_flags"][0]["claim"] = "Price is 5.23% above the 50-day SMA."
    res_up = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload_up)]), max_retries=0).assess(
        neg_request
    )
    assert res_up.validation.accepted is False
    assert res_up.validation.reason_codes == ["uncited_numeric_claim"]

    # Wrong-sign negative claim against positive pct fact -> rejected
    pos_request = _request()
    payload_wrong_sign = json.loads(_response_json(pos_request))
    payload_wrong_sign["risk_flags"][0]["metric_ids"] = ["dist_sma50_pct:2026-09-08"]
    payload_wrong_sign["risk_flags"][0]["claim"] = "Price is -5.23% below the 50-day SMA."
    res_wrong = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(payload_wrong_sign)]), max_retries=0
    ).assess(pos_request)
    assert res_wrong.validation.accepted is False
    assert res_wrong.validation.reason_codes == ["uncited_numeric_claim"]


def test_failed_fallback_does_not_emit_misleading_missing_information():
    request = _request()
    res_err = TechnicalAnalyst(
        model_port=_FakeModel([RetryableModelError("timeout")]), max_retries=0
    ).assess(request)
    assert res_err.response.status == "failed"
    assert res_err.response.missing_information == []

    res_json = TechnicalAnalyst(model_port=_FakeModel(["not json"]), max_retries=0).assess(request)
    assert res_json.response.status == "failed"
    assert res_json.response.missing_information == []

    insufficient_req = _request(coverage_kwargs={"required_facts_missing": ["dist_sma50_pct"]})
    res_insuff = TechnicalAnalyst(model_port=_AssertNeverCalledModel(), max_retries=0).assess(
        insufficient_req
    )
    assert res_insuff.response.status == "insufficient_data"
    assert res_insuff.response.missing_information == ["fact:dist_sma50_pct"]


def _request(
    *,
    coverage_kwargs: dict | None = None,
) -> TechnicalAnalysisRequest:
    facts = [
        TechnicalFact(
            metric_id="dist_sma50_pct:2026-09-08",
            name="dist_sma50_pct",
            value=Decimal("0.0523"),
            unit="pct",
            derivation="(close - sma_50) / sma_50",
        ),
        TechnicalFact(
            metric_id="swing_low_20:2026-09-08",
            name="swing_low_20",
            value=Decimal("100.50"),
            unit="price",
            derivation="min(low) over the last 20 bars",
        ),
    ]
    coverage_fields = {
        "bar_count": 200,
        "required_facts_missing": [],
        "latest_bar_date": date(2026, 9, 8),
        "bars_stale": False,
        "series_truncated": False,
    }
    coverage_fields.update(coverage_kwargs or {})
    return TechnicalAnalysisRequest(
        run_id="run-1",
        context_hash="ctx-hash",
        ticker="NVDA",
        sector="ai",
        snapshot_at=datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc),
        as_of_date=date(2026, 9, 8),
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 9, 8),
            score=1,
            maximum_score=5,
            rule_results=[
                TechnicalRuleResult(
                    rule_id="rsi_healthy",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    metric_ids=["rsi_14:2026-09-08"],
                    explanation="rsi_14 55.00 within healthy range",
                )
            ],
            warnings=[],
            metrics=[
                TechnicalMetricRef(
                    metric_id="rsi_14:2026-09-08",
                    metric_name="rsi_14",
                    value=Decimal("55.00"),
                    unit="rsi_points",
                    as_of_date=date(2026, 9, 8),
                )
            ],
        ),
        facts=facts,
        series=[],
        coverage=TechnicalContextCoverage(**coverage_fields),
    )


def _response_json(request: TechnicalAnalysisRequest) -> str:
    return json.dumps(
        {
            "schema_version": "1.0",
            "run_id": request.run_id,
            "context_hash": request.context_hash,
            "agent_name": "technical_analyst",
            "status": "completed",
            "overall_signal": "negative",
            "trend_state": "range",
            "momentum_state": "weakening",
            "proposed_score_adjustment": -1,
            "findings": [],
            "contradictions": [],
            "risk_flags": [
                {
                    "finding_id": "risk-1",
                    "category": "support_resistance",
                    "direction": "negative",
                    "materiality": "high",
                    "claim": "Price is 5.23% below the 50-day SMA, near swing_low_20 at 100.50.",
                    "metric_ids": ["dist_sma50_pct:2026-09-08", "swing_low_20:2026-09-08"],
                }
            ],
            "missing_information": [],
            "summary": "Momentum is weakening near a key support level.",
        }
    )


def test_percent_claims_do_not_match_raw_fraction_tolerance():
    request_5pct = _request()
    payload_100x = json.loads(_response_json(request_5pct))
    payload_100x["risk_flags"][0]["metric_ids"] = ["dist_sma50_pct:2026-09-08"]
    payload_100x["risk_flags"][0]["claim"] = "Price is 0.05% above the 50-day SMA."
    res_100x = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload_100x)]), max_retries=0).assess(request_5pct)
    assert res_100x.validation.accepted is False
    assert res_100x.validation.reason_codes == ["uncited_numeric_claim"]

    small_fact = TechnicalFact(
        metric_id="dist_sma50_pct:2026-09-08",
        name="dist_sma50_pct",
        value=Decimal("0.0050"),
        unit="pct",
        derivation="(close - sma_50) / sma_50",
    )
    request_small_pos = request_5pct.model_copy(update={"facts": [small_fact]})
    payload_wrong_sign = json.loads(_response_json(request_small_pos))
    payload_wrong_sign["risk_flags"][0]["metric_ids"] = ["dist_sma50_pct:2026-09-08"]
    payload_wrong_sign["risk_flags"][0]["claim"] = "Price is -0.005% below the 50-day SMA."
    res_wrong_sign = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(payload_wrong_sign)]), max_retries=0
    ).assess(request_small_pos)
    assert res_wrong_sign.validation.accepted is False
    assert res_wrong_sign.validation.reason_codes == ["uncited_numeric_claim"]


def test_claim_numbers_accept_thresholds_from_cited_deterministic_rule():
    request = _volume_trend_request()
    payload = json.loads(_response_json(request))
    payload["overall_signal"] = "neutral"
    payload["trend_state"] = "uptrend"
    payload["momentum_state"] = "stable"
    payload["proposed_score_adjustment"] = 0
    payload["risk_flags"] = []
    payload["findings"] = [
        {
            "finding_id": "finding-1",
            "category": "volume_confirmation",
            "direction": "positive",
            "materiality": "medium",
            "claim": "The volume trend of 1.0750 is greater than 1.0, suggesting positive volume confirmation.",
            "metric_ids": ["volume_trend:2026-12-04"],
        }
    ]
    payload["summary"] = "Volume trend confirms the move."

    result = TechnicalAnalyst(model_port=_FakeModel([json.dumps(payload)]), max_retries=0).assess(request)

    assert result.validation.accepted is True
    assert result.validation.reason_codes == []
    assert result.response.status == "completed"


def test_fabricated_or_uncited_rule_thresholds_are_rejected():
    request = _volume_trend_request()

    fabricated_payload = json.loads(_response_json(request))
    fabricated_payload["risk_flags"][0]["metric_ids"] = ["volume_trend:2026-12-04"]
    fabricated_payload["risk_flags"][0]["claim"] = (
        "The volume trend of 1.0750 is greater than 1.0, while RSI is 72.3."
    )
    fabricated_result = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(fabricated_payload)]), max_retries=0
    ).assess(request)
    assert fabricated_result.validation.accepted is False
    assert fabricated_result.validation.reason_codes == ["uncited_numeric_claim"]

    uncited_rule_payload = json.loads(_response_json(request))
    uncited_rule_payload["risk_flags"][0]["metric_ids"] = ["rsi_14:2026-12-04"]
    uncited_rule_payload["risk_flags"][0]["claim"] = (
        "RSI is 55.00 while volume trend remains above 1.0."
    )
    uncited_rule_result = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(uncited_rule_payload)]), max_retries=0
    ).assess(request)
    assert uncited_rule_result.validation.accepted is False
    assert uncited_rule_result.validation.reason_codes == ["uncited_numeric_claim"]

    uncited_vix_payload = json.loads(_response_json(request))
    uncited_vix_payload["risk_flags"][0]["metric_ids"] = ["rsi_14:2026-12-04"]
    uncited_vix_payload["risk_flags"][0]["claim"] = (
        "RSI is 55.00, well below the 25.0 calm threshold."
    )
    uncited_vix_result = TechnicalAnalyst(
        model_port=_FakeModel([json.dumps(uncited_vix_payload)]), max_retries=0
    ).assess(request)
    assert uncited_vix_result.validation.accepted is False
    assert uncited_vix_result.validation.reason_codes == ["uncited_numeric_claim"]


def test_validation_failure_retry_includes_feedback_in_subsequent_prompt():
    request = _request()
    bad_payload = json.loads(_response_json(request))
    bad_payload["risk_flags"][0]["claim"] = "RSI has dropped sharply to 72.3, a fabricated reading."
    model = _FakeModel([json.dumps(bad_payload), _response_json(request)])
    analyst = TechnicalAnalyst(model_port=model, max_retries=1)

    result = analyst.assess(request)

    assert result.validation.accepted is True
    assert len(model.prompts) == 2
    assert "Previous attempt failed validation" not in model.prompts[0]
    assert "Previous attempt failed validation with reason_codes: uncited_numeric_claim" in model.prompts[1]


def test_parse_failure_retry_includes_feedback_in_subsequent_prompt():
    request = _request()
    model = _FakeModel(["not json", _response_json(request)])
    analyst = TechnicalAnalyst(model_port=model, max_retries=1)

    result = analyst.assess(request)

    assert result.validation.accepted is True
    assert len(model.prompts) == 2
    assert "Previous attempt failed validation" not in model.prompts[0]
    assert "Previous attempt failed validation with reason_codes: malformed_json" in model.prompts[1]


def _volume_trend_request() -> TechnicalAnalysisRequest:
    as_of = date(2026, 12, 4)
    facts = [
        TechnicalFact(
            metric_id="volume_trend:2026-12-04",
            name="volume_trend",
            value=Decimal("1.075000"),
            unit="ratio",
            derivation="volume_t / sma_20_volume",
        ),
        TechnicalFact(
            metric_id="rsi_14:2026-12-04",
            name="rsi_14",
            value=Decimal("55.00"),
            unit="rsi_points",
            derivation="Wilder RSI-14",
        ),
    ]
    return TechnicalAnalysisRequest(
        run_id="run-msft-1",
        context_hash="ctx-msft-1",
        ticker="MSFT",
        sector="software",
        snapshot_at=datetime(2026, 12, 4, 21, 0, 0, tzinfo=timezone.utc),
        as_of_date=as_of,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="MSFT",
            as_of_date=as_of,
            score=2,
            maximum_score=5,
            rule_results=[
                TechnicalRuleResult(
                    rule_id="volume_trend",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    metric_ids=["volume_trend:2026-12-04"],
                    explanation="volume_trend: 1.0750 > 1.0",
                ),
                TechnicalRuleResult(
                    rule_id="vix_calm",
                    status="passed",
                    points_awarded=1,
                    points_available=1,
                    metric_ids=["vix_close:2026-12-04"],
                    explanation="vix: 18.20 < 25 calm threshold",
                ),
            ],
            warnings=[],
            metrics=[
                TechnicalMetricRef(
                    metric_id="volume_trend:2026-12-04",
                    metric_name="volume_trend",
                    value=Decimal("1.075000"),
                    unit="ratio",
                    as_of_date=as_of,
                ),
                TechnicalMetricRef(
                    metric_id="rsi_14:2026-12-04",
                    metric_name="rsi_14",
                    value=Decimal("55.00"),
                    unit="rsi_points",
                    as_of_date=as_of,
                ),
                TechnicalMetricRef(
                    metric_id="vix_close:2026-12-04",
                    metric_name="vix_close",
                    value=Decimal("18.20"),
                    unit="index_points",
                    as_of_date=as_of,
                ),
            ],
        ),
        facts=facts,
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=260,
            required_facts_missing=[],
            latest_bar_date=as_of,
            bars_stale=False,
            series_truncated=False,
        ),
    )
