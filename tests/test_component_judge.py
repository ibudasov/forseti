from __future__ import annotations

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import ValidationError

from app.schemas.component_judge import (
    COMPONENT_JUDGE_PROMPT_VERSION,
    COMPONENT_JUDGE_SCHEMA_VERSION,
    ComponentJudgeVerdict,
)
from app.schemas.fundamentals import CitedFinding
from app.services.component_judge import (
    ComponentJudge,
    GeminiComponentJudgeModel,
    build_component_judge_input,
    evaluate_component_suite,
    render_component_judge_markdown,
)
from app.services.fundamental_analyst import ModelOutput, RetryableModelError
from app.services.fundamental_evaluation import DEFAULT_EVALUATION_FIXTURE, load_fundamental_evaluation_suite
from app.services.llm_schema import inline_response_schema
from scripts import eval_fundamental_agent as eval_script


class _StubModelPort:
    def __init__(self, responses: list[ModelOutput | Exception], *, model_name: str = "gemini-2.5-flash-lite") -> None:
        self.model_name = model_name
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> ModelOutput:
        self.prompts.append(prompt)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _verdict_json(
    *,
    quotes: list[str] | None = None,
    reasoning: str = "Claim matches cited filing and metric values.",
    entailment: str = "supported",
    direction_consistent: bool = True,
    failure_mode: str = "none",
) -> str:
    return json.dumps(
        {
            "cited_evidence_quotes": ["Recurring demand supports durable revenue growth."] if quotes is None else quotes,
            "reasoning": reasoning,
            "entailment": entailment,
            "direction_consistent": direction_consistent,
            "failure_mode": failure_mode,
        }
    )


def test_verdict_schema_is_frozen_reasoning_first_and_vertex_compatible():
    field_names = list(ComponentJudgeVerdict.model_fields)
    assert field_names == [
        "cited_evidence_quotes",
        "reasoning",
        "entailment",
        "direction_consistent",
        "failure_mode",
    ]

    with pytest.raises(ValidationError):
        ComponentJudgeVerdict(
            cited_evidence_quotes=[],
            reasoning="   ",
            entailment="supported",
            direction_consistent=True,
            failure_mode="none",
        )

    verdict = ComponentJudgeVerdict(
        cited_evidence_quotes=["quote"],
        reasoning="Valid reasoning",
        entailment="supported",
        direction_consistent=True,
        failure_mode="none",
    )
    with pytest.raises(ValidationError):
        setattr(verdict, "reasoning", "mutated")

    schema = inline_response_schema(ComponentJudgeVerdict)
    serialized = json.dumps(schema)
    assert "$defs" not in schema
    assert "$ref" not in serialized
    assert "anyOf" not in serialized
    assert "additionalProperties" not in serialized
    assert set(schema["required"]) == set(field_names)


def test_verdict_schema_forbids_extra_keys():
    with pytest.raises(ValidationError):
        ComponentJudgeVerdict.model_validate(
            {
                "cited_evidence_quotes": ["quote"],
                "reasoning": "Valid reasoning",
                "entailment": "supported",
                "direction_consistent": True,
                "failure_mode": "none",
                "unexpected": 1,
            }
        )


def test_build_component_judge_input_isolates_cited_evidence_and_tracks_unresolved():
    suite = load_fundamental_evaluation_suite()
    mixed_case = next(case for case in suite.cases if case.case_id == "mixed-conflicting-evidence")
    base_finding = mixed_case.recorded_result.response.findings[0]
    finding = CitedFinding(
        finding_id="f-isolated",
        category=base_finding.category,
        direction=base_finding.direction,
        materiality=base_finding.materiality,
        claim=base_finding.claim,
        metric_ids=[*base_finding.metric_ids, "missing_metric:2026-06-30"],
        chunk_ids=[*base_finding.chunk_ids, 999999],
    )

    judge_input = build_component_judge_input(finding, mixed_case.request)

    assert [chunk["chunk_id"] for chunk in judge_input.resolved_chunks] == list(base_finding.chunk_ids)
    assert [metric["metric_id"] for metric in judge_input.resolved_metrics] == list(base_finding.metric_ids)
    assert judge_input.unresolved_chunk_ids == [999999]
    assert judge_input.unresolved_metric_ids == ["missing_metric:2026-06-30"]
    for chunk_payload in judge_input.resolved_chunks:
        assert set(chunk_payload) == {"chunk_id", "source_type", "published_at", "quality_tier", "text"}


def test_judge_finding_short_circuits_when_no_citations_resolve():
    suite = load_fundamental_evaluation_suite()
    case = suite.cases[0]
    uncited_finding = CitedFinding(
        finding_id="uncited-1",
        category="growth_quality",
        direction="positive",
        materiality="low",
        claim="Management expects steady demand.",
        metric_ids=["nonexistent:2026-06-30"],
        chunk_ids=[424242],
    )
    port = _StubModelPort([])
    judge = ComponentJudge(model_port=port)

    judgment = judge.judge_finding(
        case_id=case.case_id,
        run_id=case.request.run_id,
        ticker=case.request.ticker,
        claim_bucket="finding",
        finding=uncited_finding,
        request=case.request,
    )

    assert port.prompts == []
    assert judgment.short_circuited is True
    assert judgment.error is None
    assert judgment.token_usage == {}
    assert judgment.unresolved_metric_ids == ["nonexistent:2026-06-30"]
    assert judgment.unresolved_chunk_ids == [424242]
    assert judgment.verdict is not None
    assert judgment.verdict.entailment == "unsupported"
    assert judgment.verdict.direction_consistent is False
    assert judgment.verdict.failure_mode == "ungrounded_claim"


def test_judge_finding_retries_and_accumulates_tokens_and_redacts():
    suite = load_fundamental_evaluation_suite()
    case = suite.cases[0]
    finding = case.recorded_result.response.findings[0]
    secret_url = "https://internal.example.com/secret"
    secret_email = "analyst@example.com"
    secret_proj = "projects/123456789012/locations/europe-west4"
    port = _StubModelPort(
        [
            ModelOutput(
                text="{not valid json",
                token_usage={"prompt_token_count": 20, "candidates_token_count": 5, "total_token_count": 25},
            ),
            ModelOutput(
                text=_verdict_json(
                    quotes=[f"See {secret_url} from {secret_email}"],
                    reasoning=f"Checked {secret_proj} and token eyJhbGciOiJIUzI1NiJ9.payload123.sig456",
                ),
                token_usage={"prompt_token_count": 30, "candidates_token_count": 10, "total_token_count": 40},
            ),
        ]
    )
    judge = ComponentJudge(model_port=port, max_retries=1)

    judgment = judge.judge_finding(
        case_id=case.case_id,
        run_id=case.request.run_id,
        ticker=case.request.ticker,
        claim_bucket="finding",
        finding=finding,
        request=case.request,
    )

    assert len(port.prompts) == 2
    assert judgment.error is None
    assert judgment.verdict is not None
    assert judgment.token_usage == {
        "prompt_token_count": 50,
        "candidates_token_count": 15,
        "total_token_count": 65,
    }
    assert secret_url not in judgment.verdict.cited_evidence_quotes[0]
    assert "[url]" in judgment.verdict.cited_evidence_quotes[0]
    assert secret_email not in judgment.verdict.cited_evidence_quotes[0]
    assert "[email]" in judgment.verdict.cited_evidence_quotes[0]
    assert "123456789012" not in judgment.verdict.reasoning
    assert "projects/[project-number]" in judgment.verdict.reasoning
    assert "eyJhbGciOiJIUzI1NiJ9" not in judgment.verdict.reasoning


def test_judge_finding_records_explicit_failure_after_retries_without_marking_supported():
    suite = load_fundamental_evaluation_suite()
    case = suite.cases[0]
    finding = case.recorded_result.response.findings[0]
    port = _StubModelPort(
        [
            RetryableModelError("upstream failure at https://vertex.internal/api"),
            RetryableModelError("upstream failure at https://vertex.internal/api"),
        ]
    )
    judge = ComponentJudge(model_port=port, max_retries=1)

    judgment = judge.judge_finding(
        case_id=case.case_id,
        run_id=case.request.run_id,
        ticker=case.request.ticker,
        claim_bucket="finding",
        finding=finding,
        request=case.request,
    )

    assert judgment.verdict is None
    assert judgment.error is not None
    assert "provider_error:" in judgment.error
    assert "https://vertex.internal/api" not in judgment.error
    assert "[url]" in judgment.error


def test_evaluate_component_suite_covers_all_buckets_and_zero_finding_cases_and_metrics():
    suite = load_fundamental_evaluation_suite()
    # Suite has 11 cases and 11 total claims across findings, contradictions, and material_red_flags.
    responses: list[ModelOutput | Exception] = [
        ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 100, "candidates_token_count": 30}),
        ModelOutput(
            text=_verdict_json(
                reasoning="Claim exaggerates certainty beyond evidence.",
                entailment="overstated",
                direction_consistent=True,
                failure_mode="overstated_magnitude_or_certainty",
            ),
            token_usage={"prompt_token_count": 100, "candidates_token_count": 30},
        ),
        ModelOutput(
            text=_verdict_json(
                reasoning="Direction is inverted compared to filing.",
                entailment="unsupported",
                direction_consistent=False,
                failure_mode="direction_mismatch",
            ),
            token_usage={"prompt_token_count": 100, "candidates_token_count": 30},
        ),
        RetryableModelError("timeout contacting https://example.com/model"),
        RetryableModelError("timeout contacting https://example.com/model"),
    ]
    while len(responses) < 12:
        responses.append(
            ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 100, "candidates_token_count": 30})
        )

    port = _StubModelPort(responses)
    report = evaluate_component_suite(suite, model_port=port)

    assert report.versions.judge_model_name == "gemini-2.5-flash-lite"
    assert report.versions.judge_prompt_version == COMPONENT_JUDGE_PROMPT_VERSION
    assert report.versions.judge_schema_version == COMPONENT_JUDGE_SCHEMA_VERSION

    assert report.metrics.case_count == 11
    # 10 cases evaluated cleanly (including 2 zero-finding cases), 1 case had its sole claim fail.
    assert report.metrics.evaluated_case_count == 10
    assert report.metrics.claim_count == 11
    assert report.metrics.evaluated_claim_count == 10
    assert report.metrics.failed_judge_count == 1
    assert len(report.failures) == 1
    assert "https://example.com/model" not in report.failures[0]
    assert "[url]" in report.failures[0]

    buckets = [item.claim_bucket for item in report.findings]
    assert buckets.count("finding") == 8
    assert buckets.count("contradiction") == 1
    assert buckets.count("material_red_flag") == 2

    # Out of 10 evaluated claims: 8 supported+consistent, 1 overstated+consistent, 1 unsupported+mismatch
    assert report.metrics.semantic_faithfulness_rate == pytest.approx(8 / 10)
    assert report.metrics.overstatement_rate == pytest.approx(1 / 10)
    assert report.metrics.semantic_unsupported_rate == pytest.approx(1 / 10)
    assert report.metrics.direction_mismatch_rate == pytest.approx(1 / 10)
    assert report.metrics.failure_mode_counts == {
        "direction_mismatch": 1,
        "none": 8,
        "overstated_magnitude_or_certainty": 1,
    }
    assert report.metrics.token_usage["total_token_count"] == 1300.0
    assert report.metrics.token_usage["estimated_cost_usd"] is not None

    markdown = render_component_judge_markdown(report)
    assert "# Component judge evaluation" in markdown
    assert "semantic_faithfulness_rate" in markdown
    assert "## Judge failures" in markdown


def test_evaluate_component_suite_handles_zero_claim_suite():
    suite = load_fundamental_evaluation_suite()
    zero_claim_cases = [
        case for case in suite.cases if case.case_id in {"sparse-stale-evidence", "invalid-risk-geometry-fallback"}
    ]
    empty_suite = suite.model_copy(update={"cases": zero_claim_cases})
    port = _StubModelPort([])

    report = evaluate_component_suite(empty_suite, model_port=port)

    assert report.metrics.case_count == 2
    assert report.metrics.evaluated_case_count == 2
    assert report.metrics.claim_count == 0
    assert report.metrics.evaluated_claim_count == 0
    assert report.metrics.failed_judge_count == 0
    assert report.metrics.semantic_faithfulness_rate == 1.0
    assert report.metrics.overstatement_rate == 0.0
    assert report.metrics.semantic_unsupported_rate == 0.0
    assert report.metrics.direction_mismatch_rate == 0.0
    assert report.metrics.failure_mode_counts == {}
    assert report.findings == []
    assert report.failures == []


def test_gemini_component_judge_model_uses_temperature_zero_and_inline_schema(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeGenerationConfig:
        @classmethod
        def from_dict(cls, config: dict[str, object]) -> dict[str, object]:
            captured["generation_config"] = config
            return config

    class _FakeGenerativeModel:
        def __init__(self, model_name: str) -> None:
            captured["model_name"] = model_name

        def generate_content(self, prompt: str, generation_config: object) -> object:
            captured["prompt"] = prompt
            return SimpleNamespace(
                text=_verdict_json(),
                usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=4, total_token_count=16),
            )

    fake_vertexai = ModuleType("vertexai")
    setattr(fake_vertexai, "init", lambda **kwargs: captured.update({"init": kwargs}))
    fake_gen_models = ModuleType("vertexai.generative_models")
    setattr(fake_gen_models, "GenerationConfig", _FakeGenerationConfig)
    setattr(fake_gen_models, "GenerativeModel", _FakeGenerativeModel)

    monkeypatch.setitem(sys.modules, "vertexai", fake_vertexai)
    monkeypatch.setitem(sys.modules, "vertexai.generative_models", fake_gen_models)

    unconfigured = GeminiComponentJudgeModel(
        model_name="gemini-2.5-flash-lite",
        vertex_project=None,
        vertex_location="europe-west4",
    )
    with pytest.raises(RetryableModelError, match="vertex_project_not_configured"):
        unconfigured.generate("prompt")

    model = GeminiComponentJudgeModel(
        model_name="gemini-2.5-flash-lite",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
    )
    output = model.generate("grade this claim")

    assert captured["init"] == {"project": "forseti-test", "location": "europe-west4"}
    assert captured["model_name"] == "gemini-2.5-flash-lite"
    assert captured["prompt"] == "grade this claim"
    config = captured["generation_config"]
    assert isinstance(config, dict)
    assert config["temperature"] == 0.0
    assert config["response_mime_type"] == "application/json"
    assert config["response_schema"] == inline_response_schema(ComponentJudgeVerdict)
    assert output.token_usage == {
        "prompt_token_count": 12,
        "candidates_token_count": 4,
        "total_token_count": 16,
    }


def test_cli_component_judge_requires_confirm_cost_when_live():
    with pytest.raises(RuntimeError, match="confirm-cost yes"):
        eval_script.main(["--component-judge"])


def test_cli_component_judge_writes_json_and_markdown_outputs(tmp_path):
    responses = [
        ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 50, "candidates_token_count": 15})
        for _ in range(11)
    ]
    json_out = tmp_path / "nested" / "report.json"
    exit_code = eval_script.main(
        ["--fixture", str(DEFAULT_EVALUATION_FIXTURE), "--component-judge", "--json", "--output", str(json_out)],
        model_port=_StubModelPort(responses),
    )
    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["metrics"]["case_count"] == 11
    assert payload["metrics"]["evaluated_claim_count"] == 11
    assert payload["metrics"]["semantic_faithfulness_rate"] == 1.0

    md_out = tmp_path / "report.md"
    md_port = _StubModelPort(
        [
            ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 50, "candidates_token_count": 15})
            for _ in range(11)
        ]
    )
    md_exit = eval_script.main(
        ["--fixture", str(DEFAULT_EVALUATION_FIXTURE), "--component-judge", "--output", str(md_out)],
        model_port=md_port,
    )
    assert md_exit == 0
    assert "# Component judge evaluation" in md_out.read_text(encoding="utf-8")


def test_cli_component_judge_exits_nonzero_on_failure_and_unpriced_models():
    ok_outputs = [
        ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 10, "candidates_token_count": 5})
        for _ in range(10)
    ]
    fail_port = _StubModelPort([RetryableModelError("bad"), RetryableModelError("bad"), *ok_outputs])
    fail_exit = eval_script.main(["--component-judge", "--json"], model_port=fail_port)
    assert fail_exit == 1

    unpriced_port = _StubModelPort(
        [
            ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 10, "candidates_token_count": 5})
            for _ in range(11)
        ],
        model_name="mystery-judge-model",
    )
    unpriced_exit = eval_script.main(["--component-judge", "--json"], model_port=unpriced_port)
    assert unpriced_exit == 1

    allowed_port = _StubModelPort(
        [
            ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 10, "candidates_token_count": 5})
            for _ in range(11)
        ],
        model_name="mystery-judge-model",
    )
    allowed_exit = eval_script.main(["--component-judge", "--json", "--allow-unpriced"], model_port=allowed_port)
    assert allowed_exit == 0


def test_cli_component_judge_live_grades_live_analyst_results(monkeypatch):
    suite = load_fundamental_evaluation_suite()
    monkeypatch.setenv("VERTEX_AI_PROJECT", "forseti-test")

    class _FakeAnalyst:
        def assess(self, request):
            return next(case.recorded_result for case in suite.cases if case.request.run_id == request.run_id)

    monkeypatch.setattr(eval_script, "FundamentalAnalyst", _FakeAnalyst)
    port = _StubModelPort(
        [
            ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 10, "candidates_token_count": 5})
            for _ in range(11)
        ]
    )

    exit_code = eval_script.main(
        ["--component-judge", "--live", "--confirm-cost", "yes", "--json"],
        model_port=port,
    )
    assert exit_code == 0
    assert len(port.prompts) == 11


def test_cli_component_judge_passes_judge_model_override_with_confirm_cost(monkeypatch):
    monkeypatch.setenv("VERTEX_AI_PROJECT", "forseti-test")
    captured: dict[str, object] = {}

    class _FakeGeminiJudgeModel:
        def __init__(self, *, model_name: str, vertex_project: str | None, vertex_location: str, temperature: float = 0.0):
            captured["model_name"] = model_name
            captured["vertex_project"] = vertex_project
            captured["vertex_location"] = vertex_location
            captured["temperature"] = temperature
            self.model_name = model_name
            self._port = _StubModelPort(
                [
                    ModelOutput(text=_verdict_json(), token_usage={"prompt_token_count": 10, "candidates_token_count": 5})
                    for _ in range(11)
                ],
                model_name=model_name,
            )

        def generate(self, prompt: str) -> ModelOutput:
            return self._port.generate(prompt)

    monkeypatch.setattr(eval_script, "GeminiComponentJudgeModel", _FakeGeminiJudgeModel)

    exit_code = eval_script.main(
        ["--component-judge", "--judge-model", "gemini-2.5-flash", "--confirm-cost", "yes", "--json"]
    )
    assert exit_code == 0
    assert captured["model_name"] == "gemini-2.5-flash"
    assert captured["temperature"] == 0.0


def test_build_component_judge_input_excludes_prefix_overlaps_dedups_and_handles_empty_suite():
    from datetime import date
    from decimal import Decimal

    from app.domain.fundamentals import FundamentalMetricRef
    from app.schemas.fundamentals import EvidenceChunkInput, MetricSeries, MetricSeriesPoint
    from app.services.component_judge import build_component_judge_prompt

    suite = load_fundamental_evaluation_suite()
    base_req = suite.cases[0].request
    chunks = [
        EvidenceChunkInput(
            chunk_id=1,
            retrieval_question_id="q1",
            source_type="filing",
            source_url="u1",
            source_hash="h1",
            chunk_index=0,
            quality_tier="primary",
            text="SECRET_UNRELATED_CHUNK_1_TEXT",
        ),
        EvidenceChunkInput(
            chunk_id=10,
            retrieval_question_id="q10",
            source_type="filing",
            source_url="u10",
            source_hash="h10",
            chunk_index=0,
            quality_tier="primary",
            text="CITED_CHUNK_10_TEXT",
        ),
        EvidenceChunkInput(
            chunk_id=100,
            retrieval_question_id="q100",
            source_type="filing",
            source_url="u100",
            source_hash="h100",
            chunk_index=0,
            quality_tier="primary",
            text="SECRET_UNRELATED_CHUNK_100_TEXT",
        ),
    ]
    det_metrics = [
        FundamentalMetricRef(metric_id="rev", name="Rev", value=Decimal("1"), unit="USD", period_end=date(2026, 6, 30)),
        FundamentalMetricRef(metric_id="rev:1", name="Rev1", value=Decimal("10"), unit="USD", period_end=date(2026, 6, 30)),
        FundamentalMetricRef(metric_id="rev:10", name="Rev10", value=Decimal("100"), unit="USD", period_end=date(2026, 6, 30)),
    ]
    req = base_req.model_copy(
        update={
            "evidence_chunks": chunks,
            "deterministic_result": base_req.deterministic_result.model_copy(update={"metrics": det_metrics}),
            "metric_series": [
                MetricSeries(
                    metric_name="margin",
                    annual=[],
                    quarterly=[
                        MetricSeriesPoint(
                            metric_id="margin:Q2",
                            value=Decimal("0.2"),
                            unit="ratio",
                            period_start=date(2026, 4, 1),
                            period_end=date(2026, 6, 30),
                            fiscal_year=2026,
                            fiscal_period="Q2",
                            form_type="10-Q",
                            accession_number="a1",
                            source_concept="M",
                            source_url="u",
                            is_derived=False,
                        )
                    ],
                )
            ],
        }
    )
    finding = CitedFinding(
        finding_id="f-dup",
        category="growth_quality",
        direction="positive",
        materiality="high",
        claim="Revenue rev:1 and chunk 10 show solid growth.",
        metric_ids=["rev:1", "rev:1", "missing_m", "missing_m"],
        chunk_ids=[10, 10, 999, 999],
    )

    judge_input = build_component_judge_input(finding, req)
    prompt = build_component_judge_prompt(judge_input)

    assert [c["chunk_id"] for c in judge_input.resolved_chunks] == [10]
    assert [m["metric_id"] for m in judge_input.resolved_metrics] == ["rev:1"]
    assert judge_input.unresolved_chunk_ids == [999]
    assert judge_input.unresolved_metric_ids == ["missing_m"]
    assert "SECRET_UNRELATED_CHUNK_1_TEXT" not in prompt
    assert "SECRET_UNRELATED_CHUNK_100_TEXT" not in prompt
    assert "Rev10" not in prompt
    assert "margin:Q2" not in prompt

    empty_suite = suite.model_copy(update={"cases": []})
    empty_report = evaluate_component_suite(empty_suite, model_port=_StubModelPort([]))
    assert empty_report.metrics.case_count == 0
    assert empty_report.metrics.evaluated_case_count == 0
    assert empty_report.metrics.claim_count == 0
    assert empty_report.metrics.semantic_faithfulness_rate == 1.0


def test_component_judge_defaults_to_judge_model_setting_and_cli_override(monkeypatch):
    from app.settings import Settings
    import app.services.component_judge as component_judge_module

    monkeypatch.setattr(component_judge_module, "get_settings", lambda: Settings(_env_file=None))
    default_judge = ComponentJudge()
    assert default_judge.model_port.model_name == "gemini-2.5-pro"

    explicit_judge = ComponentJudge(model_name="gemini-2.5-flash")
    assert explicit_judge.model_port.model_name == "gemini-2.5-flash"

    monkeypatch.setattr(eval_script, "get_settings", lambda: Settings(_env_file=None, VERTEX_AI_PROJECT="proj-test"))
    captured: dict[str, object] = {}

    class _FakeGeminiJudge:
        def __init__(
            self,
            *,
            model_name: str,
            vertex_project: str | None,
            vertex_location: str,
            temperature: float = 0.0,
        ):
            captured["model_name"] = model_name
            self.model_name = model_name
            usage = {"prompt_token_count": 5, "candidates_token_count": 5}
            self._port = _StubModelPort(
                [ModelOutput(text=_verdict_json(), token_usage=usage) for _ in range(11)],
                model_name=model_name,
            )

        def generate(self, prompt: str) -> ModelOutput:
            return self._port.generate(prompt)

    monkeypatch.setattr(eval_script, "GeminiComponentJudgeModel", _FakeGeminiJudge)
    exit_code = eval_script.main(["--component-judge", "--confirm-cost", "yes", "--json"])
    assert exit_code == 0
    assert captured["model_name"] == "gemini-2.5-pro"
