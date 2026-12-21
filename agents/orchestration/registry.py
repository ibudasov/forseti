"""Agent registry: wires deterministic tools and LLM specialists into the
Trade Analyst Supervisor root agent described in the agentic workflow plan.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Dict, Literal, Optional

from google.adk.agents import BaseAgent, ParallelAgent, SequentialAgent
from google.adk.tools import FunctionTool

from agents.config import AgentWorkflowConfig
from agents.orchestration.blackboard import (
    BlackboardCriticAgent,
    BlackboardFundamentalAgent,
    BlackboardPolicyFoldAgent,
    BlackboardRuntime,
    BlackboardSynthesizerAgent,
    BlackboardTechnicalAgent,
    CrossDomainTensionAgent,
)
from agents.orchestration.constants import (
    ANALYSIS_RESPONSE_KEY,
    BASELINE_DRAFT_KEY,
    CRITIC_EFFECT_KEY,
    CRITIC_NAME,
    CRITIC_REVISION_COUNT_KEY,
    CRITIQUE_OUTPUT_KEY,
    CRITIQUE_REQUEST_KEY,
    CRITIQUE_RESULT_KEY,
    CROSS_DOMAIN_TENSION_KEY,
    CROSS_DOMAIN_TENSION_NAME,
    DECISION_MEMO_RESULT_KEY,
    DECISION_SYNTHESIS_REQUEST_KEY,
    DECISION_SYNTHESIZER_NAME,
    DETERMINISTIC_OBJECTIONS_KEY,
    DETERMINISTIC_RESPONSE_KEY,
    DRAFT_RECOMMENDATION_OUTPUT_KEY,
    FUNDAMENTAL_ANALYST_NAME,
    FUNDAMENTAL_ASSESSMENT_KEY,
    FUNDAMENTAL_EFFECT_KEY,
    FUNDAMENTAL_REQUEST_KEY,
    FUNDAMENTAL_VIEW_OUTPUT_KEY,
    POST_REVISION_OBJECTIONS_KEY,
    ROOT_AGENT_NAME,
    SPECIALIST_FAN_OUT_NAME,
    SPECIALIST_ORDER,
    SPECIALIST_POLICY_FOLD_NAME,
    SUPPLEMENTAL_EVIDENCE_CHUNKS_KEY,
    SYNTHESIZER_EFFECT_KEY,
    TECHNICAL_ANALYST_NAME,
    TECHNICAL_ASSESSMENT_KEY,
    TECHNICAL_EFFECT_KEY,
    TECHNICAL_REQUEST_KEY,
    TECHNICAL_VIEW_OUTPUT_KEY,
)
from agents.tools.data_collector import build_structured_data_collector_tool
from agents.tools.retrieval import build_retriever_tool
from agents.tools.risk_engine import build_risk_manager_tool
from agents.tools.rules_engine import build_rules_engine_tool
from agents.tools.ticker_resolver import resolve_ticker
from app.services.risk import RiskConfig
from app.settings import get_settings

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from app.rag.embedding import EmbeddingClient

INPUT_RESOLVER_TOOL_NAME = "input_resolver"
STRUCTURED_DATA_COLLECTOR_TOOL_NAME = "structured_data_collector"
RETRIEVER_TOOL_NAME = "retriever"
RISK_MANAGER_TOOL_NAME = "risk_manager"

__all__ = [
    "ANALYSIS_RESPONSE_KEY",
    "AgentRegistry",
    "BASELINE_DRAFT_KEY",
    "CRITIC_EFFECT_KEY",
    "CRITIC_NAME",
    "CRITIC_REVISION_COUNT_KEY",
    "CRITIQUE_OUTPUT_KEY",
    "CRITIQUE_REQUEST_KEY",
    "CRITIQUE_RESULT_KEY",
    "CROSS_DOMAIN_TENSION_KEY",
    "CROSS_DOMAIN_TENSION_NAME",
    "DECISION_MEMO_RESULT_KEY",
    "DECISION_SYNTHESIS_REQUEST_KEY",
    "DECISION_SYNTHESIZER_NAME",
    "DETERMINISTIC_OBJECTIONS_KEY",
    "DETERMINISTIC_RESPONSE_KEY",
    "DRAFT_RECOMMENDATION_OUTPUT_KEY",
    "FUNDAMENTAL_ANALYST_NAME",
    "FUNDAMENTAL_ASSESSMENT_KEY",
    "FUNDAMENTAL_EFFECT_KEY",
    "FUNDAMENTAL_REQUEST_KEY",
    "FUNDAMENTAL_VIEW_OUTPUT_KEY",
    "INPUT_RESOLVER_TOOL_NAME",
    "POST_REVISION_OBJECTIONS_KEY",
    "RETRIEVER_TOOL_NAME",
    "RISK_MANAGER_TOOL_NAME",
    "ROOT_AGENT_NAME",
    "SPECIALIST_FAN_OUT_NAME",
    "SPECIALIST_ORDER",
    "SPECIALIST_POLICY_FOLD_NAME",
    "STRUCTURED_DATA_COLLECTOR_TOOL_NAME",
    "SUPPLEMENTAL_EVIDENCE_CHUNKS_KEY",
    "SYNTHESIZER_EFFECT_KEY",
    "TECHNICAL_ANALYST_NAME",
    "TECHNICAL_ASSESSMENT_KEY",
    "TECHNICAL_EFFECT_KEY",
    "TECHNICAL_REQUEST_KEY",
    "TECHNICAL_VIEW_OUTPUT_KEY",
    "build_agent_registry",
    "build_deterministic_tools",
    "build_root_agent",
    "build_specialist_agents",
]


@dataclass(frozen=True)
class AgentRegistry:
    """All constructed agents and tools for a single agentic workflow run."""

    tools: Dict[str, FunctionTool] = field(default_factory=dict)
    specialists: Dict[str, BaseAgent] = field(default_factory=dict)
    root_agent: Optional[BaseAgent] = None


def _default_risk_config() -> RiskConfig:
    settings = get_settings()
    raw_max_pos = getattr(settings, "MAX_POSITION_SIZE_EUR", None)
    raw_phase1_cap = getattr(settings, "PHASE1_MAX_RISK_EUR", 1000.0)
    return RiskConfig(
        capital_eur=Decimal(str(settings.ACCOUNT_CAPITAL_EUR)),
        risk_per_trade_pct=Decimal(str(settings.RISK_PER_TRADE_PCT)),
        max_position_size_eur=Decimal(str(raw_max_pos)) if raw_max_pos is not None else None,
        max_risk_per_trade_eur=Decimal(str(raw_phase1_cap)) if raw_phase1_cap is not None else None,
        eur_usd=None,
        tp1_policy=getattr(settings, "TP1_POLICY", "r_multiple"),
        tp1_r_multiple=Decimal(str(getattr(settings, "TP1_R_MULTIPLE", 1.5))),
        tp2_r_multiple=Decimal(str(getattr(settings, "TP2_R_MULTIPLE", 2.0))),
        risk_reward_min=Decimal(str(getattr(settings, "RISK_REWARD_MIN", 1.5))),
    )


def build_deterministic_tools(
    engine: Optional["Engine"] = None,
    embedding_client: Optional["EmbeddingClient"] = None,
    risk_config: Optional[RiskConfig] = None,
    today: Optional[date] = None,
) -> Dict[str, FunctionTool]:
    """Build the deterministic tool-agents (Input Resolver, Structured Data
    Collector, Retriever, Risk Manager) as ADK `FunctionTool`s.

    `embedding_client` is optional so the registry can be constructed (e.g.
    for tests or the linear pipeline) without a live Vertex AI connection;
    the retriever tool is simply omitted in that case.
    """
    tools: Dict[str, FunctionTool] = {
        INPUT_RESOLVER_TOOL_NAME: FunctionTool(resolve_ticker),
        STRUCTURED_DATA_COLLECTOR_TOOL_NAME: FunctionTool(
            build_structured_data_collector_tool(engine=engine, today=today)
        ),
        RISK_MANAGER_TOOL_NAME: FunctionTool(
            build_risk_manager_tool(
                risk_config or _default_risk_config(),
                engine=engine,
                as_of_date=today,
            )
        ),
    }

    if embedding_client is not None:
        published_before = (
            datetime.combine(today, dt_time.max, tzinfo=timezone.utc) if today is not None else None
        )
        tools[RETRIEVER_TOOL_NAME] = FunctionTool(
            build_retriever_tool(
                embedding_client,
                engine=engine,
                published_before=published_before,
            )
        )

    # Rules engine backs the Decision Synthesizer/Critic rather than being a
    # standalone agent row, but it is exposed as a tool for reuse.
    tools["rules_engine"] = FunctionTool(build_rules_engine_tool(engine=engine, today=today))

    return tools


def _build_blackboard_specialists(*, runtime: BlackboardRuntime) -> Dict[str, BaseAgent]:
    return {
        FUNDAMENTAL_ANALYST_NAME: BlackboardFundamentalAgent(
            name=FUNDAMENTAL_ANALYST_NAME,
            description="Executes FundamentalAnalyst and stores typed artifacts on session.state.",
            runtime=runtime,
        ),
        TECHNICAL_ANALYST_NAME: BlackboardTechnicalAgent(
            name=TECHNICAL_ANALYST_NAME,
            description="Executes TechnicalAnalyst and stores typed artifacts on session.state.",
            runtime=runtime,
        ),
        SPECIALIST_POLICY_FOLD_NAME: BlackboardPolicyFoldAgent(
            name=SPECIALIST_POLICY_FOLD_NAME,
            description="Folds specialist policies sequentially onto session.state.",
            runtime=runtime,
        ),
        CROSS_DOMAIN_TENSION_NAME: CrossDomainTensionAgent(
            name=CROSS_DOMAIN_TENSION_NAME,
            description="Resolves CrossDomainTension and optional supplemental evidence onto session.state.",
            runtime=runtime,
        ),
        DECISION_SYNTHESIZER_NAME: BlackboardSynthesizerAgent(
            name=DECISION_SYNTHESIZER_NAME,
            description="Synthesizes typed DecisionMemo onto session.state.",
            runtime=runtime,
        ),
        CRITIC_NAME: BlackboardCriticAgent(
            name=CRITIC_NAME,
            description="Runs single-call Critic, routed revision, and deterministic post-revision gate.",
            runtime=runtime,
        ),
    }


def build_specialist_agents(
    config: AgentWorkflowConfig,
    tools: Optional[Dict[str, FunctionTool]] = None,
    *,
    critic_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    fundamental_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    technical_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    blackboard_runtime: Optional[BlackboardRuntime] = None,
) -> Dict[str, BaseAgent]:
    """Build the unified typed blackboard specialist agents."""
    del tools
    eff_fund = fundamental_mode if fundamental_mode is not None else config.fundamental_agent_mode
    eff_tech = technical_mode if technical_mode is not None else config.technical_agent_mode
    eff_critic = critic_mode if critic_mode is not None else config.critic_mode
    runtime = blackboard_runtime or BlackboardRuntime(
        fundamental_mode=eff_fund,
        technical_mode=eff_tech,
        critic_mode=eff_critic,
        config=config,
    )
    return _build_blackboard_specialists(runtime=runtime)


def build_root_agent(
    specialists: Dict[str, BaseAgent],
    *,
    fundamental_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    technical_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
) -> SequentialAgent:
    """Build the Trade Analyst Supervisor root agent as fixed control flow."""
    fund_agent = specialists.get(FUNDAMENTAL_ANALYST_NAME)
    runtime = getattr(fund_agent, "runtime", None)
    if runtime is not None:
        if fundamental_mode is None:
            fundamental_mode = runtime.current_fundamental_mode()
        if technical_mode is None:
            technical_mode = runtime.current_technical_mode()
    both_enabled = (
        fundamental_mode is not None
        and fundamental_mode != "off"
        and technical_mode is not None
        and technical_mode != "off"
    )

    specialist_stage: list[BaseAgent]
    if both_enabled:
        specialist_stage = [
            ParallelAgent(
                name=SPECIALIST_FAN_OUT_NAME,
                description="Runs FundamentalAnalyst and TechnicalAnalyst concurrently.",
                sub_agents=[
                    specialists[FUNDAMENTAL_ANALYST_NAME],
                    specialists[TECHNICAL_ANALYST_NAME],
                ],
            )
        ]
    else:
        specialist_stage = [
            specialists[FUNDAMENTAL_ANALYST_NAME],
            specialists[TECHNICAL_ANALYST_NAME],
        ]

    sub_agents = [
        *specialist_stage,
        specialists[SPECIALIST_POLICY_FOLD_NAME],
        specialists[CROSS_DOMAIN_TENSION_NAME],
        specialists[DECISION_SYNTHESIZER_NAME],
        specialists[CRITIC_NAME],
    ]
    return SequentialAgent(
        name=ROOT_AGENT_NAME,
        description="Orchestrates the unified typed blackboard trade analysis workflow.",
        sub_agents=sub_agents,
    )


def build_agent_registry(
    config: AgentWorkflowConfig,
    engine: Optional["Engine"] = None,
    embedding_client: Optional["EmbeddingClient"] = None,
    risk_config: Optional[RiskConfig] = None,
    today: Optional[date] = None,
    critic_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    fundamental_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    technical_mode: Optional[Literal["off", "shadow", "enforced"]] = None,
    blackboard_runtime: Optional[BlackboardRuntime] = None,
) -> AgentRegistry:
    """Build the full agent registry for a single agentic workflow run.

    Pure configuration/object construction: no network call is made.
    """
    tools = build_deterministic_tools(
        engine=engine, embedding_client=embedding_client, risk_config=risk_config, today=today
    )
    eff_fund = fundamental_mode if fundamental_mode is not None else config.fundamental_agent_mode
    eff_tech = technical_mode if technical_mode is not None else config.technical_agent_mode
    eff_critic = critic_mode if critic_mode is not None else config.critic_mode
    runtime = blackboard_runtime or BlackboardRuntime(
        engine=engine,
        embedding_client=embedding_client,
        fundamental_mode=eff_fund,
        technical_mode=eff_tech,
        critic_mode=eff_critic,
        config=config,
    )
    specialists = build_specialist_agents(
        config,
        tools,
        critic_mode=eff_critic,
        fundamental_mode=eff_fund,
        technical_mode=eff_tech,
        blackboard_runtime=runtime,
    )
    root_agent = build_root_agent(
        specialists,
        fundamental_mode=eff_fund,
        technical_mode=eff_tech,
    )
    return AgentRegistry(tools=tools, specialists=specialists, root_agent=root_agent)
