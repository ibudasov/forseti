import asyncio
from datetime import date, datetime, timezone
from decimal import Decimal
import itertools
import json
from types import SimpleNamespace

from google.adk.agents import LlmAgent, ParallelAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
import pytest

from agents.adk_app.agent import build_adk_root_agent, root_agent
from agents.config import load_agent_config
from agents.orchestration.adk_events import event_author, event_token_usage
from agents.orchestration.blackboard import (
    ANALYSIS_RESPONSE_KEY,
    CRITIC_EFFECT_KEY,
    CRITIQUE_OUTPUT_KEY,
    CRITIQUE_REQUEST_KEY,
    CRITIQUE_RESULT_KEY,
    CROSS_DOMAIN_TENSION_KEY,
    DECISION_MEMO_RESULT_KEY,
    DECISION_SYNTHESIS_REQUEST_KEY,
    DETERMINISTIC_RESPONSE_KEY,
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    EFFECTIVE_AS_OF_KEY,
    FUNDAMENTAL_ASSESSMENT_KEY,
    FUNDAMENTAL_EFFECT_KEY,
    FUNDAMENTAL_REQUEST_KEY,
    FUNDAMENTAL_VIEW_OUTPUT_KEY,
    RUN_ID_KEY,
    SYNTHESIZER_EFFECT_KEY,
    TECHNICAL_ASSESSMENT_KEY,
    TECHNICAL_EFFECT_KEY,
    TECHNICAL_REQUEST_KEY,
    TECHNICAL_VIEW_OUTPUT_KEY,
    TICKER_KEY,
    BlackboardRuntime,
)
from agents.orchestration.constants import (
    CRITIC_NAME,
    CROSS_DOMAIN_TENSION_NAME,
    DECISION_SYNTHESIZER_NAME,
    FUNDAMENTAL_ANALYST_NAME,
    SPECIALIST_FAN_OUT_NAME,
    SPECIALIST_POLICY_FOLD_NAME,
    TECHNICAL_ANALYST_NAME,
)
from agents.orchestration.registry import build_agent_registry
from app.domain.fundamentals import DeterministicFundamentalAnalysis
from app.domain.technicals import DeterministicTechnicalAnalysis
from app.schemas.analyze import AnalyzeResponse, DecisionDiagnosis
from app.schemas.critique import CritiqueRequest, CritiqueResponse, CritiqueResult, CritiqueValidation
from app.schemas.fundamentals import (
    CitedFinding,
    EvidenceChunkInput,
    EvidenceQuestionCoverage,
    FundamentalAnalysisRequest,
    FundamentalAssessmentResponse,
    FundamentalAssessmentResult,
    FundamentalAssessmentValidation,
    FundamentalContextCoverage,
)
from app.schemas.technicals import (
    TechnicalAnalysisRequest,
    TechnicalAssessmentResponse,
    TechnicalAssessmentResult,
    TechnicalAssessmentValidation,
    TechnicalContextCoverage,
    TechnicalFinding,
)
from app.services.critique_context import build_critique_request
from app.services.cross_domain_tension import CrossDomainTensionResolution
from app.services.decision_synthesizer import DecisionSynthesizer, ModelOutput
from app.settings import Settings, get_settings


def _walk_agents(agent):
    yield agent
    for child in getattr(agent, "sub_agents", None) or ():
        yield from _walk_agents(child)


def test_adk_app_exposes_trade_supervisor():
    expected_root_agent = build_agent_registry(load_agent_config()).root_agent

    assert expected_root_agent is not None
    assert root_agent is not None
    assert root_agent.name == expected_root_agent.name
    assert [agent.name for agent in root_agent.sub_agents] == [
        agent.name for agent in expected_root_agent.sub_agents
    ]
    assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(root_agent))

    adk_default = build_adk_root_agent(load_agent_config(Settings(_env_file=None)))
    assert adk_default is not None
    assert [agent.name for agent in adk_default.sub_agents] == [
        FUNDAMENTAL_ANALYST_NAME,
        TECHNICAL_ANALYST_NAME,
        SPECIALIST_POLICY_FOLD_NAME,
        CROSS_DOMAIN_TENSION_NAME,
        DECISION_SYNTHESIZER_NAME,
        CRITIC_NAME,
    ]
    assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(adk_default))


def test_build_adk_root_agent_runs_typed_blackboard_spine_on_session_state(monkeypatch):
    import socket

    def _reject_network(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject_network)

    as_of = date(2026, 9, 8)
    snapshot = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)
    baseline = AnalyzeResponse(
        ticker="NVDA",
        decision="trade",
        confidence=0.8,
        reasons=["Strong deterministic checklist"],
        warnings=[],
        entry_range=(100.0, 102.0),
        stop_loss=95.0,
        take_profit=(112.0, 118.0),
        risk_reward=2.5,
        position_size_eur=1000.0,
        engine_version="v1.rules.0",
        trace_id="baseline",
        diagnosis=DecisionDiagnosis(
            stage="checklist",
            rule_id="checklist_passed",
            detail="score 8/11",
            checklist_score=8,
            debug_reason="checklist/checklist_passed: score 8/11",
        ),
    )
    fund_req = FundamentalAnalysisRequest(
        run_id="run-adk",
        context_hash="fund-hash",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 6, 30),
            score=0,
            maximum_score=6,
            rule_results=[],
            warnings=[],
            metrics=[],
        ),
        metric_series=[],
        evidence_chunks=[
            EvidenceChunkInput(
                chunk_id=10,
                retrieval_question_id="growth",
                source_type="filing_business",
                source_url="https://example.com/10",
                source_hash="hash-10",
                chunk_index=0,
                quality_tier="primary",
                text="Demand strong.",
            )
        ],
        coverage=FundamentalContextCoverage(
            required_metrics_present=[],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=["filing_business"],
            source_types_missing=[],
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=1,
            selected_character_count=14,
            question_coverage=[
                EvidenceQuestionCoverage(
                    question_id="growth",
                    chunk_ids=[10],
                    source_types=["filing_business"],
                    truncated=False,
                )
            ],
        ),
    )
    fund_res = FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id="run-adk",
            context_hash="fund-hash",
            status="completed",
            overall_signal="positive",
            proposed_score_adjustment=0,
            findings=[
                CitedFinding(
                    finding_id="f1",
                    category="growth_quality",
                    direction="positive",
                    materiality="medium",
                    claim="Demand strong.",
                    chunk_ids=[10],
                )
            ],
            evidence_coverage=1.0,
            summary="Positive fundamentals.",
        ),
        validation=FundamentalAssessmentValidation(accepted=True),
        model_name="offline-fund",
        prompt_version="v1",
    )
    tech_req = TechnicalAnalysisRequest(
        run_id="run-adk",
        context_hash="tech-hash",
        ticker="NVDA",
        sector="ai",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=as_of,
            score=0,
            maximum_score=5,
            rule_results=[],
            metrics=[],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=120,
            required_facts_missing=[],
            latest_bar_date=as_of,
            bars_stale=False,
            series_truncated=False,
        ),
    )
    tech_res = TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id="run-adk",
            context_hash="tech-hash",
            status="completed",
            overall_signal="positive",
            trend_state="uptrend",
            momentum_state="strengthening",
            proposed_score_adjustment=0,
            findings=[
                TechnicalFinding(
                    finding_id="t1",
                    category="trend",
                    direction="positive",
                    materiality="low",
                    claim="Uptrend intact.",
                    metric_ids=[],
                )
            ],
            summary="Positive technicals.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        model_name="offline-tech",
        prompt_version="v1",
    )

    class _ScriptedSynthModel:
        model_name = "offline-synth"

        def generate(self, prompt: str) -> ModelOutput:
            payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
            return ModelOutput(
                text=json.dumps(
                    {
                        "schema_version": "1.0",
                        "run_id": payload["run_id"],
                        "context_hash": payload["context_hash"],
                        "proposed_decision": "trade",
                        "confidence": 0.78,
                        "thesis": "Both analysts support trade.",
                        "key_reasons": [],
                        "key_risks": [],
                        "what_would_change": [],
                    }
                ),
                token_usage={"total_token_count": 5},
            )

    runtime = BlackboardRuntime(
        fundamental_mode="enforced",
        embedding_client_provider=lambda: None,
        technical_mode="enforced",
        critic_mode="enforced",
        analyze_request_fn=lambda req, engine=None: baseline.model_copy(deep=True),
        build_fundamental_request_fn=lambda *a, **k: fund_req,
        fundamental_analyst_factory=lambda: SimpleNamespace(assess=lambda req: fund_res),
        build_technical_request_fn=lambda *a, **k: tech_req,
        technical_analyst_factory=lambda: SimpleNamespace(assess=lambda req: tech_res),
        resolve_tension_fn=lambda **k: CrossDomainTensionResolution(tension=None, supplemental_chunks=[]),
        decision_synthesizer_provider=lambda: DecisionSynthesizer(_ScriptedSynthModel(), max_retries=0),
        build_critique_request_fn=lambda *a, **k: build_critique_request(
            *a,
            **{key: value for key, value in k.items() if key != "fundamental_request"},
            fundamental_request=fund_req,
        ),
        evaluate_deterministic_objections_fn=lambda **k: [],
        review_critique_fn=lambda req: CritiqueResult(
            response=CritiqueResponse(
                run_id=req.run_id,
                context_hash=req.context_hash,
                status="completed",
                verdict="accept",
                summary="Clean draft.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        ),
    )
    config = load_agent_config(
        Settings(
            _env_file=None,
            PIPELINE_MODE="agentic",
            FUNDAMENTAL_AGENT_MODE="enforced",
            TECHNICAL_AGENT_MODE="enforced",
            CRITIC_MODE="enforced",
        )
    )
    adk_root = build_adk_root_agent(config, blackboard_runtime=runtime)
    assert adk_root is not None
    assert isinstance(adk_root.sub_agents[0], ParallelAgent)
    assert adk_root.sub_agents[0].name == SPECIALIST_FAN_OUT_NAME

    session_service = InMemorySessionService()
    session = asyncio.run(session_service.create_session(app_name="forseti", user_id="NVDA"))
    runner = Runner(app_name="forseti", agent=adk_root, session_service=session_service)
    list(
        runner.run(
            user_id="NVDA",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="Analyze ticker NVDA")]),
        )
    )
    final_session = asyncio.run(session_service.get_session(app_name="forseti", user_id="NVDA", session_id=session.id))
    assert final_session is not None
    state = final_session.state
    for key in (
        FUNDAMENTAL_VIEW_OUTPUT_KEY,
        FUNDAMENTAL_REQUEST_KEY,
        FUNDAMENTAL_ASSESSMENT_KEY,
        FUNDAMENTAL_EFFECT_KEY,
        TECHNICAL_VIEW_OUTPUT_KEY,
        TECHNICAL_REQUEST_KEY,
        TECHNICAL_ASSESSMENT_KEY,
        TECHNICAL_EFFECT_KEY,
        CROSS_DOMAIN_TENSION_KEY,
        DECISION_SYNTHESIS_REQUEST_KEY,
        DECISION_MEMO_RESULT_KEY,
        SYNTHESIZER_EFFECT_KEY,
        DRAFT_RECOMMENDATION_OUTPUT_KEY,
        CRITIQUE_REQUEST_KEY,
        CRITIQUE_RESULT_KEY,
        CRITIC_EFFECT_KEY,
        CRITIQUE_OUTPUT_KEY,
        ANALYSIS_RESPONSE_KEY,
    ):
        assert key in state
    assert state[ANALYSIS_RESPONSE_KEY]["decision"] == "trade"
    assert Decimal(str(state[ANALYSIS_RESPONSE_KEY]["stop_loss"])) == Decimal("95.0")


class _ScriptedOfflineSynthModel:
    model_name = "offline-synth"

    def generate(self, prompt: str) -> ModelOutput:
        payload = json.loads(prompt.split("DecisionSynthesisRequest:\n", 1)[1])
        return ModelOutput(
            text=json.dumps(
                {
                    "schema_version": "1.0",
                    "run_id": payload["run_id"],
                    "context_hash": payload["context_hash"],
                    "proposed_decision": "watchlist",
                    "confidence": 0.6,
                    "thesis": "Baseline watchlist.",
                    "key_reasons": [],
                    "key_risks": [],
                    "what_would_change": [],
                }
            ),
            token_usage={},
        )


def _off_mode_fixtures():
    as_of = date(2026, 9, 8)
    snapshot = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)
    baseline = AnalyzeResponse(
        ticker="NVDA",
        decision="watchlist",
        confidence=0.6,
        reasons=["Checklist baseline"],
        warnings=[],
        engine_version="v1.rules.0",
        trace_id="baseline",
    )
    fund_req = FundamentalAnalysisRequest(
        run_id="run-off",
        context_hash="fund-hash",
        ticker="NVDA",
        company_name="NVIDIA",
        sector="ai",
        currency="USD",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicFundamentalAnalysis(
            ticker="NVDA",
            as_of_date=date(2026, 6, 30),
            score=0,
            maximum_score=6,
            rule_results=[],
            warnings=[],
            metrics=[],
        ),
        metric_series=[],
        evidence_chunks=[],
        coverage=FundamentalContextCoverage(
            required_metrics_present=[],
            required_metrics_missing=[],
            annual_period_counts={},
            quarterly_period_counts={},
            source_types_present=[],
            source_types_missing=[],
            evidence_stale=False,
            evidence_truncated=False,
            metric_series_truncated=False,
            selected_chunk_count=0,
            selected_character_count=0,
            question_coverage=[],
        ),
    )
    fund_res = FundamentalAssessmentResult(
        response=FundamentalAssessmentResponse(
            run_id="run-off",
            context_hash="fund-hash",
            status="completed",
            overall_signal="neutral",
            proposed_score_adjustment=0,
            findings=[],
            evidence_coverage=0.0,
            summary="Neutral fundamentals.",
        ),
        validation=FundamentalAssessmentValidation(accepted=True),
        model_name="offline-fund",
        prompt_version="v1",
    )
    tech_req = TechnicalAnalysisRequest(
        run_id="run-off",
        context_hash="tech-hash",
        ticker="NVDA",
        sector="ai",
        snapshot_at=snapshot,
        as_of_date=as_of,
        deterministic_result=DeterministicTechnicalAnalysis(
            ticker="NVDA",
            as_of_date=as_of,
            score=0,
            maximum_score=5,
            rule_results=[],
            metrics=[],
        ),
        facts=[],
        series=[],
        coverage=TechnicalContextCoverage(
            bar_count=120,
            required_facts_missing=[],
            latest_bar_date=as_of,
            bars_stale=False,
            series_truncated=False,
        ),
    )
    tech_res = TechnicalAssessmentResult(
        response=TechnicalAssessmentResponse(
            run_id="run-off",
            context_hash="tech-hash",
            status="completed",
            overall_signal="neutral",
            trend_state="range",
            momentum_state="stable",
            proposed_score_adjustment=0,
            findings=[],
            summary="Neutral technicals.",
        ),
        validation=TechnicalAssessmentValidation(accepted=True),
        model_name="offline-tech",
        prompt_version="v1",
    )
    return baseline, fund_req, fund_res, tech_req, tech_res


def _assert_not_off(mode: str, message: str) -> None:
    if mode == "off":
        raise AssertionError(message)


def _build_off_mode_runtime(fundamental_mode: str, technical_mode: str, critic_mode: str):
    baseline, fund_req, fund_res, tech_req, tech_res = _off_mode_fixtures()
    calls = {"fund": 0, "tech": 0, "critic": 0}

    def _build_fund(*_args, **_kwargs):
        _assert_not_off(fundamental_mode, "Fundamental context builder must not run when off.")
        return fund_req

    def _assess_fund(_req):
        calls["fund"] += 1
        _assert_not_off(fundamental_mode, "FundamentalAnalyst must not run when off.")
        return fund_res

    def _build_tech(*_args, **_kwargs):
        _assert_not_off(technical_mode, "Technical context builder must not run when off.")
        return tech_req

    def _assess_tech(_req):
        calls["tech"] += 1
        _assert_not_off(technical_mode, "TechnicalAnalyst must not run when off.")
        return tech_res

    def _review_critic(req):
        calls["critic"] += 1
        _assert_not_off(critic_mode, "Critic must not run when off.")
        return CritiqueResult(
            response=CritiqueResponse(
                run_id=req.run_id,
                context_hash=req.context_hash,
                status="completed",
                verdict="accept",
                summary="Clean draft.",
            ),
            validation=CritiqueValidation(accepted=True),
            model_name="offline-critic",
            prompt_version="critic-guardrail.v1",
        )

    runtime = BlackboardRuntime(
        fundamental_mode=fundamental_mode,
        technical_mode=technical_mode,
        critic_mode=critic_mode,
        embedding_client_provider=lambda: None,
        analyze_request_fn=lambda req, engine=None: baseline.model_copy(deep=True),
        build_fundamental_request_fn=_build_fund,
        fundamental_analyst_factory=lambda: SimpleNamespace(assess=_assess_fund),
        build_technical_request_fn=_build_tech,
        technical_analyst_factory=lambda: SimpleNamespace(assess=_assess_tech),
        resolve_tension_fn=lambda **k: CrossDomainTensionResolution(tension=None, supplemental_chunks=[]),
        decision_synthesizer_provider=lambda: DecisionSynthesizer(_ScriptedOfflineSynthModel(), max_retries=0),
        build_critique_request_fn=lambda *a, **k: CritiqueRequest(
            run_id="run-off",
            context_hash="crit-hash",
            ticker="NVDA",
            as_of_date=date(2026, 9, 8),
            snapshot_at=datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc),
            draft=k["draft"],
            analyst_views=[],
            evidence_chunks=[],
            deterministic_warnings=[],
            allowed_actions=[
                "accept",
                "downgrade_confidence",
                "downgrade_decision",
                "force_no_trade",
                "request_revision",
            ],
        ),
        evaluate_deterministic_objections_fn=lambda **k: [],
        review_critique_fn=_review_critic,
    )
    return runtime, calls


def _assert_zero_tokens_for_author(events, author: str) -> None:
    assert all(event_token_usage(ev) == {} for ev in events if event_author(ev) == author)


@pytest.mark.parametrize(
    ("fundamental_mode", "technical_mode", "critic_mode"),
    list(itertools.product(("off", "enforced"), repeat=3)),
)
def test_all_off_mode_combinations_execute_zero_llm_calls_and_zero_tokens_via_real_adk_runner(
    monkeypatch,
    fundamental_mode,
    technical_mode,
    critic_mode,
):
    import socket

    def _reject_network(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject_network)

    runtime, calls = _build_off_mode_runtime(fundamental_mode, technical_mode, critic_mode)
    config = load_agent_config(
        Settings(
            _env_file=None,
            PIPELINE_MODE="agentic",
            FUNDAMENTAL_AGENT_MODE=fundamental_mode,
            TECHNICAL_AGENT_MODE=technical_mode,
            CRITIC_MODE=critic_mode,
        )
    )
    adk_root = build_adk_root_agent(config, blackboard_runtime=runtime)
    assert adk_root is not None
    assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(adk_root))

    session_service = InMemorySessionService()
    session = asyncio.run(session_service.create_session(app_name="forseti", user_id="NVDA"))
    runner = Runner(app_name="forseti", agent=adk_root, session_service=session_service)
    events = list(
        runner.run(
            user_id="NVDA",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part(text="Analyze ticker NVDA")]),
        )
    )
    final_session = asyncio.run(session_service.get_session(app_name="forseti", user_id="NVDA", session_id=session.id))
    assert final_session is not None

    if fundamental_mode == "off":
        assert calls["fund"] == 0
        _assert_zero_tokens_for_author(events, FUNDAMENTAL_ANALYST_NAME)
    if technical_mode == "off":
        assert calls["tech"] == 0
        _assert_zero_tokens_for_author(events, TECHNICAL_ANALYST_NAME)
    if critic_mode == "off":
        assert calls["critic"] == 0
        _assert_zero_tokens_for_author(events, CRITIC_NAME)
        assert final_session.state[CRITIQUE_OUTPUT_KEY] == {"status": "skipped", "reason": "critic_mode_off"}
    if fundamental_mode == "off" and technical_mode == "off" and critic_mode == "off":
        total_tokens = sum(
            sum(event_token_usage(ev).values())
            for ev in events
            if event_author(ev) in {FUNDAMENTAL_ANALYST_NAME, TECHNICAL_ANALYST_NAME, CRITIC_NAME}
        )
        assert total_tokens == 0


def test_build_adk_root_agent_with_vertex_project_and_off_specialists_makes_zero_embedding_calls(monkeypatch):
    import socket

    import app.rag.embedding as embedding_module

    def _reject_network(*_args, **_kwargs):
        raise AssertionError("Live network calls are forbidden.")

    monkeypatch.setattr(socket.socket, "connect", _reject_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _reject_network)
    monkeypatch.setenv("VERTEX_AI_PROJECT", "dummy-gcp-project")
    get_settings.cache_clear()

    resolve_calls = 0
    configured_embedder_calls = 0
    orig_resolve = BlackboardRuntime.resolve_embedding_client
    orig_build_embedder = embedding_module.build_configured_embedding_client

    def _spied_resolve(self):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(self)

    def _spied_build_embedder():
        nonlocal configured_embedder_calls
        configured_embedder_calls += 1
        return orig_build_embedder()

    monkeypatch.setattr(BlackboardRuntime, "resolve_embedding_client", _spied_resolve)
    monkeypatch.setattr(embedding_module, "build_configured_embedding_client", _spied_build_embedder)
    monkeypatch.setattr(
        BlackboardRuntime,
        "get_synthesizer",
        lambda self: DecisionSynthesizer(_ScriptedOfflineSynthModel(), max_retries=0),
    )

    try:
        settings = Settings(
            _env_file=None,
            PIPELINE_MODE="agentic",
            FUNDAMENTAL_AGENT_MODE="off",
            TECHNICAL_AGENT_MODE="off",
            CRITIC_MODE="off",
            VERTEX_AI_PROJECT="dummy-gcp-project",
            AGENT_MAX_RETRIES=0,
        )
        adk_root = build_adk_root_agent(settings=settings)
        assert adk_root is not None
        assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(adk_root))

        baseline, *_ = _off_mode_fixtures()
        seeded_state = {
            TICKER_KEY: "NVDA",
            RUN_ID_KEY: "run-vertex-off",
            EFFECTIVE_AS_OF_KEY: "2026-09-08",
            DETERMINISTIC_RESPONSE_KEY: baseline.model_dump(mode="json"),
            ANALYSIS_RESPONSE_KEY: baseline.model_dump(mode="json"),
        }
        session_service = InMemorySessionService()
        session = asyncio.run(
            session_service.create_session(app_name="forseti", user_id="NVDA", state=seeded_state)
        )
        runner = Runner(app_name="forseti", agent=adk_root, session_service=session_service)
        events = list(
            runner.run(
                user_id="NVDA",
                session_id=session.id,
                new_message=Content(role="user", parts=[Part(text="Analyze ticker NVDA")]),
            )
        )
        final_session = asyncio.run(
            session_service.get_session(app_name="forseti", user_id="NVDA", session_id=session.id)
        )
        assert final_session is not None
        assert resolve_calls == 0
        assert configured_embedder_calls == 0
        assert any(event_author(ev) == CROSS_DOMAIN_TENSION_NAME for ev in events)
        assert final_session.state[CROSS_DOMAIN_TENSION_KEY] is None
        assert final_session.state[CRITIQUE_OUTPUT_KEY] == {"status": "skipped", "reason": "critic_mode_off"}
    finally:
        get_settings.cache_clear()
