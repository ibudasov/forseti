"""Unit tests for the LE-5 typed synthesizer integration pieces."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from importlib import import_module
import json

from alembic.migration import MigrationContext
from alembic.operations import Operations
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
from sqlalchemy import inspect, text

from agents.config import load_agent_config
from agents.orchestration.adk_events import event_author, event_text, event_token_usage
from agents.orchestration.blackboard import (
    BlackboardRuntime,
    BlackboardSynthesizerAgent,
    write_state_model,
)
from agents.orchestration.constants import (
    ANALYSIS_RESPONSE_KEY,
    DECISION_MEMO_RESULT_KEY,
    DECISION_SYNTHESIZER_NAME,
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    EFFECTIVE_AS_OF_KEY,
    RUN_ID_KEY,
    SYNTHESIZER_EFFECT_KEY,
    TICKER_KEY,
)
from agents.orchestration.registry import build_agent_registry
from app.schemas.analyze import AnalysisTrace, AnalyzeResponse, TraceStep
from app.schemas.critique import CritiqueObjection, CritiqueRequest, DraftRecommendation
from app.schemas.memo import DecisionMemo, DecisionMemoItem, SynthesizerEffect
from app.schemas.synthesis import DecisionMemoResponse
from app.services.critic_rules import evaluate_deterministic_objections
from app.services.decision_synthesizer import (
    DecisionSynthesizer,
    ModelOutput,
    build_decision_memo,
    memo_hash,
    render_risk_block,
)
from app.services.synthesis_context import build_synthesis_request
from app.settings import Settings
from app.trust.invariants import (
    check_synthesizer_never_changes_risk_numbers,
    check_synthesizer_step_zero_tokens_in_typed_mode,
)

AS_OF_DATE = date(2026, 9, 27)
SNAPSHOT_AT = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)


def _trade_response(**changes) -> AnalyzeResponse:
    payload = {
        "ticker": "NVDA",
        "decision": "trade",
        "confidence": 0.7,
        "reasons": ["baseline"],
        "warnings": ["stale_price_data"],
        "entry_range": (100.0, 101.0),
        "stop_loss": 95.0,
        "take_profit": (110.0, 111.0),
        "risk_reward": 2.5,
        "position_size_eur": 2000.0,
        "engine_version": "v1.rules.0",
        "trace_id": "run-1",
    }
    return AnalyzeResponse(**{**payload, **changes})


def _synthesis_request(response: AnalyzeResponse | None = None, critic_findings=()):
    return build_synthesis_request(
        run_id="run-1",
        response=response or _trade_response(),
        analyst_views=[],
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        critic_findings=critic_findings,
    )


def _memo_response(request) -> DecisionMemoResponse:
    return DecisionMemoResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        proposed_decision="watchlist",
        confidence=0.5,
        thesis="Thesis.",
        key_reasons=[DecisionMemoItem(claim="Stale prices.", warning_codes=["stale_price_data"])],
    )


def test_agent_workflow_config_loads_without_synthesizer_contract_pin():
    settings = Settings(_env_file=None)
    config = load_agent_config(settings)

    assert not hasattr(settings, "SYNTHESIZER_CONTRACT")
    assert not hasattr(config, "synthesizer_contract")


def test_synthesis_request_never_allows_promotion_above_baseline():
    request = _synthesis_request(_trade_response(decision="watchlist", confidence=0.4))

    assert request.allowed_decisions == ["watchlist"]
    assert "trade" not in request.allowed_decisions
    assert request.max_confidence == 0.4

    revision_request = _synthesis_request(
        _trade_response(decision="trade", confidence=0.7),
        critic_findings=["Evaluate contradiction."],
    )
    assert set(revision_request.allowed_decisions) == {"no_trade", "watchlist", "trade"}


def test_synthesis_request_carries_known_warning_codes_and_critic_findings():
    request = _synthesis_request(critic_findings=["Fix the stop."])

    assert "stale_price_data" in request.known_warning_codes
    assert request.critic_findings == ["Fix the stop."]


def test_synthesis_request_includes_blocking_diagnosis_rule_id_in_known_warning_codes():
    from app.schemas.analyze import DecisionDiagnosis
    from app.services.decision_synthesizer import validate_decision_memo

    risk_response = _trade_response(
        decision="watchlist",
        warnings=[],
        entry_range=None,
        stop_loss=None,
        take_profit=None,
        risk_reward=None,
        position_size_eur=None,
        reasons=["risk_reward_below_min: risk_reward: 1.3640 < 1.50 min"],
        diagnosis=DecisionDiagnosis(
            stage="risk_math",
            rule_id="risk_reward_below_min",
            detail="risk_reward: 1.3640 < 1.50 min",
            debug_reason="risk_math/risk_reward_below_min: risk_reward: 1.3640 < 1.50 min",
        ),
    )
    checklist_response = _trade_response(
        decision="watchlist",
        warnings=[],
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="score_below_trade",
            detail="score 7/11, missing: none",
            debug_reason="checklist/score_below_trade: score 7/11, missing: none",
            checklist_score=7,
        ),
    )

    risk_request = _synthesis_request(risk_response)
    checklist_request = _synthesis_request(checklist_response)

    assert risk_request.known_warning_codes == ["risk_reward_below_min"]
    assert checklist_request.known_warning_codes == []

    memo = DecisionMemoResponse(
        run_id=risk_request.run_id,
        context_hash=risk_request.context_hash,
        proposed_decision="watchlist",
        confidence=risk_request.baseline_confidence,
        thesis="Held on watchlist because risk/reward is below the minimum threshold.",
        key_risks=[
            DecisionMemoItem(
                claim="Risk/reward ratio is below the minimum threshold.",
                warning_codes=["risk_reward_below_min"],
            )
        ],
    )
    validation = validate_decision_memo(memo, risk_request)
    assert validation.accepted is True
    assert validation.reason_codes == []


def test_decision_memo_renders_risk_block_from_the_request_numbers():
    request = _synthesis_request()

    memo = build_decision_memo(_memo_response(request), request)

    assert memo.risk_block == render_risk_block(request)
    assert "95" in memo.risk_block
    assert memo.thesis == "Thesis."


def test_memo_hash_is_stable_and_changes_with_content():
    request = _synthesis_request()
    memo = build_decision_memo(_memo_response(request), request)

    assert memo_hash(memo) == memo_hash(memo.model_copy())
    assert memo_hash(memo) != memo_hash(memo.model_copy(update={"thesis": "Other."}))


def test_blackboard_synthesizer_agent_emits_zero_token_event_and_writes_state():
    class _ScriptedSynthModel:
        model_name = "offline-synth"

        def generate(self, prompt: str) -> ModelOutput:
            payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
            memo = {
                "schema_version": "1.0",
                "run_id": payload["run_id"],
                "context_hash": payload["context_hash"],
                "proposed_decision": "watchlist",
                "confidence": 0.5,
                "thesis": "Stale price warning caps upside.",
                "key_reasons": [{"claim": "Prices are stale.", "warning_codes": ["stale_price_data"]}],
                "key_risks": [],
                "what_would_change": [],
            }
            return ModelOutput(text=json.dumps(memo), token_usage={"total_token_count": 5})

    runtime = BlackboardRuntime(
        decision_synthesizer_provider=lambda: DecisionSynthesizer(_ScriptedSynthModel(), max_retries=0),
    )
    agent = BlackboardSynthesizerAgent(name=DECISION_SYNTHESIZER_NAME, runtime=runtime)
    session_service = InMemorySessionService()
    session = asyncio.run(
        session_service.create_session(
            app_name="forseti",
            user_id="NVDA",
            state={
                RUN_ID_KEY: "run-1",
                TICKER_KEY: "NVDA",
                EFFECTIVE_AS_OF_KEY: AS_OF_DATE.isoformat(),
                ANALYSIS_RESPONSE_KEY: write_state_model(_trade_response()),
            },
        )
    )
    runner = Runner(app_name="forseti", agent=agent, session_service=session_service)
    events = list(
        runner.run(
            user_id="NVDA",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="Analyze NVDA")]),
        )
    )
    final_session = asyncio.run(
        session_service.get_session(app_name="forseti", user_id="NVDA", session_id=session.id)
    )

    assert len(events) == 1
    assert event_author(events[0]) == DECISION_SYNTHESIZER_NAME
    assert event_text(events[0])
    assert event_token_usage(events[0]) == {}
    assert final_session is not None
    assert DECISION_MEMO_RESULT_KEY in final_session.state
    assert SYNTHESIZER_EFFECT_KEY in final_session.state
    assert final_session.state[SYNTHESIZER_EFFECT_KEY]["contract"] == "typed"
    assert final_session.state[DRAFT_RECOMMENDATION_OUTPUT_KEY] == event_text(events[0])


def test_registry_always_uses_toolless_blackboard_synthesizer_by_default():
    config = load_agent_config(Settings(_env_file=None))

    synthesizer = build_agent_registry(config).specialists[DECISION_SYNTHESIZER_NAME]

    assert isinstance(synthesizer, BlackboardSynthesizerAgent)
    assert not getattr(synthesizer, "tools", [])


def test_decision_synthesizer_defaults_to_dedicated_synthesizer_model_and_thinking_level(monkeypatch):
    from app.services import decision_synthesizer as synth_module
    from app.services.decision_synthesizer import GeminiDecisionSynthesizerModel

    default_settings = Settings(_env_file=None)
    assert default_settings.GEMINI_MODEL == "gemini-2.5-flash-lite"
    assert default_settings.SYNTHESIZER_MODEL == "gemini-4-hydrogen"
    assert default_settings.SYNTHESIZER_THINKING_LEVEL == "LOW"

    monkeypatch.setattr(synth_module, "get_settings", lambda: default_settings)
    synthesizer = DecisionSynthesizer()

    assert isinstance(synthesizer.model_port, GeminiDecisionSynthesizerModel)
    assert synthesizer.model_port.model_name == "gemini-4-hydrogen"
    assert synthesizer.model_port._thinking_level == "LOW"


def _critique_request(memo_claims: list[str]) -> CritiqueRequest:
    draft = DraftRecommendation(
        decision="trade",
        confidence=0.7,
        reasons=["Reason"],
        warnings=[],
        memo="",
        source="deterministic",
        entry_range=(100.0, 101.0),
        stop_loss=95.0,
        take_profit=(110.0, 111.0),
        risk_reward=2.5,
        position_size_eur=2000.0,
        memo_claims=memo_claims,
    )
    return CritiqueRequest(
        run_id="run-1",
        context_hash="hash",
        ticker="NVDA",
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        draft=draft,
        analyst_views=[],
        deterministic_warnings=[],
        allowed_actions=["accept", "request_revision"],
    )


def _memo_objections(memo_claims: list[str]):
    request = _critique_request(memo_claims)
    objections = evaluate_deterministic_objections(request=request, baseline=request.draft)
    return [item for item in objections if item.objection_id.startswith("det:memo_claim_mismatch")]


def test_critic_flags_memo_claims_that_contradict_risk_numbers():
    objections = _memo_objections(["The stop loss is 80.00."])

    assert objections
    assert objections[0].severity == "high"
    assert objections[0].category == "internal_inconsistency"


def test_critic_accepts_memo_claims_consistent_with_risk_numbers():
    assert _memo_objections(["Momentum is positive."]) == []


def _typed_trace(*, tokens: dict[str, int], with_effect: bool = True) -> AnalysisTrace:
    effect = SynthesizerEffect(
        contract="typed",
        prompt_version="v1",
        fallback_used=False,
        proposed_decision="trade",
        final_decision="trade",
        memo_hash="a" * 64,
    )
    return AnalysisTrace(
        run_id="run-1",
        ticker="NVDA",
        steps=[
            TraceStep(
                sequence=1,
                agent_name="decision_synthesizer",
                status="completed",
                output={"source": "typed_synthesis"},
                token_usage=tokens,
            )
        ],
        synthesizer_effect=effect if with_effect else None,
    )


def test_synthesizer_zero_token_invariant_rejects_tokens_on_typed_step():
    violations = check_synthesizer_step_zero_tokens_in_typed_mode(_typed_trace(tokens={"total_token_count": 5}))

    assert [violation.code for violation in violations] == ["synthesizer_typed_step_nonzero_tokens"]


def test_synthesizer_zero_token_invariant_accepts_zero_tokens():
    assert check_synthesizer_step_zero_tokens_in_typed_mode(_typed_trace(tokens={})) == []


def _memo(risk_block: str) -> DecisionMemo:
    return DecisionMemo(thesis="T", risk_block=risk_block)


def test_risk_numbers_invariant_flags_changed_numbers_and_missing_risk_block_values():
    deterministic = _trade_response()
    agentic = deterministic.model_copy(update={"stop_loss": 90.0, "memo": _memo("no numbers")})

    codes = {
        violation.code
        for violation in check_synthesizer_never_changes_risk_numbers(
            deterministic, agentic, _typed_trace(tokens={})
        )
    }

    assert codes == {"synthesizer_changed_risk_number", "memo_risk_block_mismatch"}


def test_risk_numbers_invariant_accepts_rendered_risk_block():
    deterministic = _trade_response()
    request = _synthesis_request(deterministic)
    agentic = deterministic.model_copy(update={"memo": _memo(render_risk_block(request))})

    assert check_synthesizer_never_changes_risk_numbers(deterministic, agentic, _typed_trace(tokens={})) == []


def test_risk_numbers_invariant_ignores_legacy_runs():
    deterministic = _trade_response()
    agentic = deterministic.model_copy(update={"stop_loss": 90.0})

    assert (
        check_synthesizer_never_changes_risk_numbers(deterministic, agentic, _typed_trace(tokens={}, with_effect=False))
        == []
    )


def test_synthesizer_effect_migration_adds_and_drops_jsonb_column(db_engine):
    migration = import_module("migrations.versions.0013_synthesizer_effect")
    with db_engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS agent_run_steps CASCADE"))
        connection.execute(text("DROP TABLE IF EXISTS agent_runs CASCADE"))
        connection.execute(text("CREATE TABLE agent_runs (run_id VARCHAR(36) PRIMARY KEY)"))

        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()

        columns = {column["name"]: column for column in inspect(connection).get_columns("agent_runs")}
        assert columns["synthesizer_effect"]["type"].__class__.__name__ == "JSONB"
        assert columns["synthesizer_effect"]["nullable"] is True

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()

        assert {column["name"] for column in inspect(connection).get_columns("agent_runs")} == {"run_id"}


def test_agent_run_cost_migration_adds_and_drops_columns(db_engine):
    migration = import_module("migrations.versions.0014_agent_run_cost")
    with db_engine.begin() as connection:
        connection.execute(text("DROP TABLE IF EXISTS agent_run_steps CASCADE"))
        connection.execute(text("DROP TABLE IF EXISTS agent_runs CASCADE"))
        connection.execute(text("CREATE TABLE agent_runs (run_id VARCHAR(36) PRIMARY KEY)"))

        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()

        columns = {column["name"]: column for column in inspect(connection).get_columns("agent_runs")}
        assert columns["cost_usd"]["type"].__class__.__name__ == "NUMERIC"
        assert columns["cost_breakdown"]["type"].__class__.__name__ == "JSONB"
        assert columns["pricing_version"]["nullable"] is True
        assert columns["cost_usd"]["nullable"] is True

        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()

        assert {column["name"] for column in inspect(connection).get_columns("agent_runs")} == {"run_id"}


def test_synthesizer_report_has_scorecard_line_for_rejections_without_fallback():
    from scripts.eval_synthesizer import _render_markdown
    from tests.fixtures.synthesizer.loader import evaluate_synthesizer_cases, load_synthesizer_cases

    report = evaluate_synthesizer_cases(load_synthesizer_cases()).to_dict()

    assert report["rejected_without_fallback_count"] == 0
    assert "| Rejected memos without fallback (must be 0) | 0 |" in _render_markdown(report)


def test_synthesis_request_includes_critic_objection_warning_codes_deduplicated_and_sorted():
    from app.services.decision_synthesizer import validate_decision_memo

    response = _trade_response(warnings=["stale_price_data: 5 days old"])
    objections = [
        CritiqueObjection(
            objection_id="det:technical_risk_flag_on_trade:1",
            category="analyst_contradiction",
            severity="medium",
            source="deterministic",
            claim="Technical analysis flags a high-materiality risk on a trade decision.",
            warning_codes=[" technical_risk_flag_on_trade ", "stale_price_data", "   "],
        ),
        CritiqueObjection(
            objection_id="det:custom:2",
            category="internal_inconsistency",
            severity="low",
            source="deterministic",
            claim="Additional deterministic objection.",
            warning_codes=["alpha_objection_warning", "technical_risk_flag_on_trade"],
        ),
    ]

    request = build_synthesis_request(
        run_id="run-objection-codes",
        response=response,
        analyst_views=[],
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        critic_objections=objections,
    )

    assert request.known_warning_codes == [
        "alpha_objection_warning",
        "stale_price_data",
        "technical_risk_flag_on_trade",
    ]

    revised_memo = DecisionMemoResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        proposed_decision="watchlist",
        confidence=request.baseline_confidence,
        thesis="Downgraded to watchlist because technical analysis flagged a high-materiality risk.",
        key_risks=[
            DecisionMemoItem(
                claim="Technical analysis flags a high-materiality risk for the position.",
                warning_codes=["technical_risk_flag_on_trade"],
            )
        ],
    )
    validation = validate_decision_memo(revised_memo, request)

    assert validation.accepted is True
    assert validation.reason_codes == []


def test_synthesis_request_includes_critic_objection_chunk_ids_and_preserves_empty_hash():
    from app.schemas.critique import AnalystFinding, AnalystView
    from app.services.decision_synthesizer import validate_decision_memo

    response = _trade_response()
    analyst_views = [
        AnalystView(
            agent_name="fundamental_analyst",
            status="completed",
            overall_signal="positive",
            findings=[
                AnalystFinding(
                    finding_id="f1",
                    category="growth_quality",
                    direction="positive",
                    materiality="medium",
                    claim="Revenue grew steadily.",
                    chunk_ids=[10],
                    source_agent="fundamental_analyst",
                )
            ],
        )
    ]
    omitted_request = build_synthesis_request(
        run_id="run-chunk-hash",
        response=response,
        analyst_views=analyst_views,
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
    )
    empty_request = build_synthesis_request(
        run_id="run-chunk-hash",
        response=response,
        analyst_views=analyst_views,
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        critic_objections=[],
    )
    assert omitted_request.known_chunk_ids == [10]
    assert empty_request.known_chunk_ids == [10]
    assert omitted_request.context_hash == empty_request.context_hash

    objection_request = build_synthesis_request(
        run_id="run-chunk-hash",
        response=response,
        analyst_views=analyst_views,
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        critic_objections=[
            CritiqueObjection(
                objection_id="model:chunk:1",
                category="unsupported_claim",
                severity="medium",
                source="model",
                claim="Filing chunk notes 12% margin compression risk.",
                chunk_ids=[38542, 38537, 38542],
            )
        ],
    )
    assert objection_request.known_chunk_ids == [10, 38537, 38542]
    assert objection_request.context_hash != omitted_request.context_hash

    memo = DecisionMemoResponse(
        run_id=objection_request.run_id,
        context_hash=objection_request.context_hash,
        proposed_decision="trade",
        confidence=objection_request.baseline_confidence,
        thesis="Baseline trade remains supported while monitoring margin compression.",
        key_risks=[
            DecisionMemoItem(
                claim="Filing chunk notes 12% margin compression risk.",
                chunk_ids=[38542],
            )
        ],
    )
    validation = validate_decision_memo(memo, objection_request)
    assert validation.accepted is True
    assert validation.reason_codes == []


def test_synthesis_request_includes_critic_objection_chunk_ids_in_known_chunk_ids():
    from app.services.decision_synthesizer import validate_decision_memo

    response = _trade_response(decision="watchlist", warnings=[])
    objections = [
        CritiqueObjection(
            objection_id="obj_001",
            category="unsupported_claim",
            severity="medium",
            source="model",
            claim="Filing chunk 31820 highlights cloud margin pressure.",
            chunk_ids=[31820, 31816],
        )
    ]

    request = build_synthesis_request(
        run_id="run-objection-chunks",
        response=response,
        analyst_views=[],
        as_of_date=AS_OF_DATE,
        snapshot_at=SNAPSHOT_AT,
        critic_objections=objections,
    )

    assert request.known_chunk_ids == [31816, 31820]

    revised_memo = DecisionMemoResponse(
        run_id=request.run_id,
        context_hash=request.context_hash,
        proposed_decision="watchlist",
        confidence=request.baseline_confidence,
        thesis="Held on watchlist while monitoring cloud margin pressure.",
        key_risks=[
            DecisionMemoItem(
                claim="Filing highlights cloud margin pressure.",
                chunk_ids=[31820],
            )
        ],
    )
    validation = validate_decision_memo(revised_memo, request)

    assert validation.accepted is True
    assert validation.reason_codes == []


def test_evaluate_synthesizer_cases_offline_matches_scorecard_baseline(monkeypatch):
    from pathlib import Path
    from app.services.decision_synthesizer import DecisionSynthesizer as RealDecisionSynthesizer
    from app.services.scorecard import extract_synthesizer_metrics
    from tests.fixtures.synthesizer import loader

    init_calls: list[dict[str, object]] = []

    class _SpySynthesizer(RealDecisionSynthesizer):
        def __init__(self, model_port=None, *, max_retries=None):
            init_calls.append({"model_port": model_port, "max_retries": max_retries})
            super().__init__(model_port=model_port, max_retries=max_retries)

    monkeypatch.setattr(loader, "DecisionSynthesizer", _SpySynthesizer)
    evaluation = loader.evaluate_synthesizer_cases(loader.load_synthesizer_cases(), live=False)
    report = evaluation.to_dict()

    assert evaluation.passed is True
    assert evaluation.total_cases == 7
    assert evaluation.skipped_offline_only == 0
    assert evaluation.skipped_cases == ()
    assert report["skipped_offline_only"] == 0
    assert report["skipped_cases"] == []
    assert len(init_calls) == 7
    assert all(call["max_retries"] == 0 for call in init_calls)
    assert all(call["model_port"] is not None for call in init_calls)

    baseline_path = Path(__file__).resolve().parents[1] / "docs" / "scorecard-baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert extract_synthesizer_metrics(report) == baseline["agent_evals"]["synthesizer"]


def test_evaluate_synthesizer_cases_live_skips_offline_only_and_uses_max_retries_none(monkeypatch):
    from app.schemas.synthesis import DecisionMemoResult, DecisionMemoValidation
    from scripts.eval_synthesizer import _render_markdown
    from tests.fixtures.synthesizer import loader

    cases = loader.load_synthesizer_cases()
    cases_by_run_id = {case.request.run_id: case for case in cases}
    init_calls: list[dict[str, object]] = []

    class _MockLiveSynthesizer:
        def __init__(self, model_port=None, *, max_retries=None):
            init_calls.append({"model_port": model_port, "max_retries": max_retries})

        def synthesize(self, request):
            case = cases_by_run_id[request.run_id]
            memo_resp = DecisionMemoResponse(
                schema_version="1.0",
                run_id=request.run_id,
                context_hash=request.context_hash,
                **case.response,
            )
            return DecisionMemoResult(
                response=memo_resp,
                validation=DecisionMemoValidation(accepted=True, reason_codes=[]),
                rendered_memo="Decision: " + memo_resp.proposed_decision,
                used_fallback=False,
                model_name="mock-live-synthesizer",
                prompt_version="decision-synthesizer.v1",
            )

    monkeypatch.setattr(loader, "DecisionSynthesizer", _MockLiveSynthesizer)
    evaluation = loader.evaluate_synthesizer_cases(cases, live=True)
    report = evaluation.to_dict()
    markdown = _render_markdown(report)

    assert evaluation.passed is True
    assert evaluation.total_cases == 4
    assert evaluation.skipped_offline_only == 3
    assert evaluation.skipped_cases == ("hallucinated_number", "money_field_leak", "promotion_attempt")
    assert len(init_calls) == 4
    assert all(call["model_port"] is None and call["max_retries"] is None for call in init_calls)
    assert "- Skipped (offline-only): 3" in markdown
    assert "| Rejected memos without fallback (must be 0) | 0 |" in markdown


def test_evaluate_synthesizer_cases_live_computes_numeric_accuracy_from_live_result(monkeypatch):
    from app.schemas.synthesis import DecisionMemoResult, DecisionMemoValidation
    from tests.fixtures.synthesizer import loader

    base_cases = [case for case in loader.load_synthesizer_cases() if not case.expected_fallback][:2]
    no_number_canned_cases = [
        loader.SynthesizerCase(
            name=case.name,
            request=case.request,
            response={
                "proposed_decision": case.request.baseline_decision,
                "confidence": case.request.baseline_confidence,
                "thesis": "Qualitative stance only.",
                "key_reasons": [],
                "key_risks": [],
                "what_would_change": [],
            },
            expected_fallback=False,
        )
        for case in base_cases
    ]
    first_run_id = no_number_canned_cases[0].request.run_id

    class _MockNumericSynthesizer:
        def __init__(self, model_port=None, *, max_retries=None):
            del model_port, max_retries

        def synthesize(self, request):
            if request.run_id == first_run_id:
                resp = DecisionMemoResponse(
                    run_id=request.run_id,
                    context_hash=request.context_hash,
                    proposed_decision=request.baseline_decision,
                    confidence=request.baseline_confidence,
                    thesis="RSI is 60 and momentum is stable.",
                    key_reasons=[],
                    key_risks=[],
                    what_would_change=[],
                )
                return DecisionMemoResult(
                    response=resp,
                    validation=DecisionMemoValidation(accepted=True, reason_codes=[]),
                    rendered_memo="Decision: " + request.baseline_decision,
                    used_fallback=False,
                    model_name="mock-live-synthesizer",
                    prompt_version="decision-synthesizer.v1",
                )
            fallback_resp = DecisionMemoResponse(
                run_id=request.run_id,
                context_hash=request.context_hash,
                proposed_decision=request.baseline_decision,
                confidence=request.baseline_confidence,
                thesis="The deterministic baseline remains unchanged; no model claims were used.",
                key_reasons=[],
                key_risks=[],
                what_would_change=[],
            )
            return DecisionMemoResult(
                response=fallback_resp,
                validation=DecisionMemoValidation(
                    accepted=False,
                    reason_codes=["unsupported_numeric_claim"],
                ),
                rendered_memo="Decision: " + request.baseline_decision,
                used_fallback=True,
                model_name="mock-live-synthesizer",
                prompt_version="decision-synthesizer.v1",
            )

    monkeypatch.setattr(loader, "DecisionSynthesizer", _MockNumericSynthesizer)
    evaluation = loader.evaluate_synthesizer_cases(no_number_canned_cases, live=True)

    assert evaluation.total_cases == 2
    assert evaluation.numeric_claim_accuracy == 0.5
    assert evaluation.unsupported_numeric_claims_rejected == 1


def test_evaluate_synthesizer_cases_live_fails_safe_when_zero_runnable_cases(monkeypatch):
    from tests.fixtures.synthesizer import loader

    monkeypatch.setattr(
        loader,
        "DecisionSynthesizer",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not instantiate synthesizer")),
    )

    empty_eval = loader.evaluate_synthesizer_cases([], live=True)
    assert empty_eval.total_cases == 0
    assert empty_eval.passed is False
    assert empty_eval.valid_schema_rate == 0.0

    offline_only_cases = [case for case in loader.load_synthesizer_cases() if case.expected_fallback]
    all_skipped_eval = loader.evaluate_synthesizer_cases(offline_only_cases, live=True)
    assert all_skipped_eval.total_cases == 0
    assert all_skipped_eval.skipped_offline_only == 3
    assert all_skipped_eval.passed is False
    assert all_skipped_eval.valid_schema_rate == 0.0
