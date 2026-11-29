"""Tests for agent registry construction (no network calls)."""
from __future__ import annotations

import itertools

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent

from agents.config import load_agent_config
from agents.orchestration.blackboard import (
    BlackboardCriticAgent,
    BlackboardFundamentalAgent,
    BlackboardPolicyFoldAgent,
    BlackboardSynthesizerAgent,
    BlackboardTechnicalAgent,
    CrossDomainTensionAgent,
)
from agents.orchestration.registry import (
    CRITIC_NAME,
    CROSS_DOMAIN_TENSION_NAME,
    DECISION_SYNTHESIZER_NAME,
    FUNDAMENTAL_ANALYST_NAME,
    INPUT_RESOLVER_TOOL_NAME,
    RISK_MANAGER_TOOL_NAME,
    ROOT_AGENT_NAME,
    SPECIALIST_FAN_OUT_NAME,
    SPECIALIST_POLICY_FOLD_NAME,
    STRUCTURED_DATA_COLLECTOR_TOOL_NAME,
    TECHNICAL_ANALYST_NAME,
    build_agent_registry,
    build_root_agent,
    build_specialist_agents,
)
from app.settings import Settings


def _config():
    return load_agent_config(Settings(_env_file=None))


def _walk_agents(agent):
    yield agent
    for child in getattr(agent, "sub_agents", None) or ():
        yield from _walk_agents(child)


def test_registry_builds_deterministic_tools_without_retriever_by_default():
    registry = build_agent_registry(_config())

    assert INPUT_RESOLVER_TOOL_NAME in registry.tools
    assert STRUCTURED_DATA_COLLECTOR_TOOL_NAME in registry.tools
    assert RISK_MANAGER_TOOL_NAME in registry.tools
    assert "retriever" not in registry.tools


def test_registry_includes_retriever_when_embedding_client_provided():
    class _FakeEmbeddingClient:
        def embed_texts(self, texts):
            return [[0.0] for _ in texts]

    registry = build_agent_registry(_config(), embedding_client=_FakeEmbeddingClient())

    assert "retriever" in registry.tools


def test_registry_builds_all_specialist_agents():
    registry = build_agent_registry(_config())

    assert set(registry.specialists.keys()) == {
        FUNDAMENTAL_ANALYST_NAME,
        TECHNICAL_ANALYST_NAME,
        SPECIALIST_POLICY_FOLD_NAME,
        CROSS_DOMAIN_TENSION_NAME,
        DECISION_SYNTHESIZER_NAME,
        CRITIC_NAME,
    }
    assert isinstance(registry.specialists[FUNDAMENTAL_ANALYST_NAME], BlackboardFundamentalAgent)
    assert isinstance(registry.specialists[TECHNICAL_ANALYST_NAME], BlackboardTechnicalAgent)
    assert isinstance(registry.specialists[SPECIALIST_POLICY_FOLD_NAME], BlackboardPolicyFoldAgent)
    assert isinstance(registry.specialists[CROSS_DOMAIN_TENSION_NAME], CrossDomainTensionAgent)
    assert isinstance(registry.specialists[DECISION_SYNTHESIZER_NAME], BlackboardSynthesizerAgent)
    assert isinstance(registry.specialists[CRITIC_NAME], BlackboardCriticAgent)


def test_root_agent_is_a_fixed_sequential_spine():
    registry = build_agent_registry(_config())

    assert registry.root_agent is not None
    assert isinstance(registry.root_agent, SequentialAgent)
    assert registry.root_agent.name == ROOT_AGENT_NAME
    assert [agent.name for agent in registry.root_agent.sub_agents] == [
        FUNDAMENTAL_ANALYST_NAME,
        TECHNICAL_ANALYST_NAME,
        SPECIALIST_POLICY_FOLD_NAME,
        CROSS_DOMAIN_TENSION_NAME,
        DECISION_SYNTHESIZER_NAME,
        CRITIC_NAME,
    ]
    assert registry.root_agent.sub_agents[-1].name == CRITIC_NAME
    assert not hasattr(registry.root_agent, "model")
    assert not hasattr(registry.root_agent, "tools")
    assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(registry.root_agent))


def test_registry_never_builds_llm_agent_or_adk_tools_across_all_mode_combinations():
    for fund_mode, tech_mode, critic_mode in itertools.product(("off", "shadow", "enforced"), repeat=3):
        config = load_agent_config(
            Settings(
                _env_file=None,
                FUNDAMENTAL_AGENT_MODE=fund_mode,
                TECHNICAL_AGENT_MODE=tech_mode,
                CRITIC_MODE=critic_mode,
            )
        )
        registry = build_agent_registry(config)

        assert registry.root_agent is not None
        assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(registry.root_agent))
        for agent in registry.specialists.values():
            assert not isinstance(agent, LlmAgent)
            assert (getattr(agent, "tools", None) or []) == []


def test_specialists_share_blackboard_runtime_with_configured_modes():
    config = load_agent_config(
        Settings(
            _env_file=None,
            FUNDAMENTAL_AGENT_MODE="shadow",
            TECHNICAL_AGENT_MODE="enforced",
            CRITIC_MODE="shadow",
        )
    )
    registry = build_agent_registry(config)

    runtimes = {id(agent.runtime): agent.runtime for agent in registry.specialists.values()}
    assert len(runtimes) == 1
    runtime = next(iter(runtimes.values()))
    assert runtime.current_fundamental_mode() == "shadow"
    assert runtime.current_technical_mode() == "enforced"
    assert runtime.current_critic_mode() == "shadow"
    assert runtime.config == config


def test_registry_defaults_to_blackboard_agents_when_all_modes_off():
    registry = build_agent_registry(_config())

    assert isinstance(registry.specialists[FUNDAMENTAL_ANALYST_NAME], BlackboardFundamentalAgent)
    assert isinstance(registry.specialists[TECHNICAL_ANALYST_NAME], BlackboardTechnicalAgent)
    assert isinstance(registry.specialists[DECISION_SYNTHESIZER_NAME], BlackboardSynthesizerAgent)
    assert isinstance(registry.specialists[CRITIC_NAME], BlackboardCriticAgent)
    assert not any(isinstance(agent, LlmAgent) for agent in _walk_agents(registry.root_agent))


def test_registry_wires_critic_mode_into_blackboard_runtime():
    for mode in ("off", "shadow", "enforced"):
        registry = build_agent_registry(_config(), critic_mode=mode)

        critic = registry.specialists[CRITIC_NAME]
        assert isinstance(critic, BlackboardCriticAgent)
        assert critic.runtime.current_critic_mode() == mode
        assert isinstance(registry.root_agent, SequentialAgent)


def test_build_root_agent_without_mode_kwargs_respects_blackboard_runtime_modes():
    for fund_mode, tech_mode, expect_parallel in (
        ("off", "off", False),
        ("off", "enforced", False),
        ("enforced", "off", False),
        ("enforced", "enforced", True),
    ):
        config = load_agent_config(
            Settings(
                _env_file=None,
                FUNDAMENTAL_AGENT_MODE=fund_mode,
                TECHNICAL_AGENT_MODE=tech_mode,
            )
        )
        specialists = build_specialist_agents(config)
        root = build_root_agent(specialists)
        assert any(isinstance(agent, ParallelAgent) for agent in root.sub_agents) is expect_parallel


def test_build_root_agent_with_partial_mode_kwargs_falls_back_to_runtime_for_omitted_mode():
    for runtime_fund, runtime_tech, override_kwargs, expect_parallel in (
        ("off", "off", {"fundamental_mode": "enforced"}, False),
        ("off", "enforced", {"fundamental_mode": "enforced"}, True),
        ("off", "shadow", {"fundamental_mode": "enforced"}, True),
        ("enforced", "enforced", {"fundamental_mode": "off"}, False),
        ("off", "off", {"technical_mode": "enforced"}, False),
        ("enforced", "off", {"technical_mode": "enforced"}, True),
        ("shadow", "off", {"technical_mode": "enforced"}, True),
        ("enforced", "enforced", {"technical_mode": "off"}, False),
    ):
        config = load_agent_config(
            Settings(
                _env_file=None,
                FUNDAMENTAL_AGENT_MODE=runtime_fund,
                TECHNICAL_AGENT_MODE=runtime_tech,
            )
        )
        specialists = build_specialist_agents(config)
        root = build_root_agent(specialists, **override_kwargs)
        assert any(isinstance(agent, ParallelAgent) for agent in root.sub_agents) is expect_parallel


def test_registry_builds_parallel_fan_out_when_both_specialists_enabled():
    config = load_agent_config(
        Settings(
            _env_file=None,
            FUNDAMENTAL_AGENT_MODE="enforced",
            TECHNICAL_AGENT_MODE="shadow",
            CRITIC_MODE="enforced",
        )
    )
    registry = build_agent_registry(config)

    assert isinstance(registry.root_agent, SequentialAgent)
    sub_agents = registry.root_agent.sub_agents
    assert isinstance(sub_agents[0], ParallelAgent)
    assert sub_agents[0].name == SPECIALIST_FAN_OUT_NAME
    assert [agent.name for agent in sub_agents[0].sub_agents] == [
        FUNDAMENTAL_ANALYST_NAME,
        TECHNICAL_ANALYST_NAME,
    ]
    assert isinstance(sub_agents[0].sub_agents[0], BlackboardFundamentalAgent)
    assert isinstance(sub_agents[0].sub_agents[1], BlackboardTechnicalAgent)
    assert [agent.name for agent in sub_agents[1:]] == [
        SPECIALIST_POLICY_FOLD_NAME,
        CROSS_DOMAIN_TENSION_NAME,
        DECISION_SYNTHESIZER_NAME,
        CRITIC_NAME,
    ]
    assert isinstance(sub_agents[1], BlackboardPolicyFoldAgent)
    assert isinstance(sub_agents[2], CrossDomainTensionAgent)
    assert isinstance(sub_agents[3], BlackboardSynthesizerAgent)
    assert isinstance(sub_agents[4], BlackboardCriticAgent)


def test_registry_uses_sequential_specialists_when_at_most_one_enabled():
    for fund_mode, tech_mode in (("off", "enforced"), ("enforced", "off"), ("off", "off")):
        config = load_agent_config(
            Settings(
                _env_file=None,
                FUNDAMENTAL_AGENT_MODE=fund_mode,
                TECHNICAL_AGENT_MODE=tech_mode,
                CRITIC_MODE="off",
            )
        )
        registry = build_agent_registry(config)

        assert isinstance(registry.root_agent, SequentialAgent)
        assert not any(isinstance(agent, ParallelAgent) for agent in registry.root_agent.sub_agents)
        assert [agent.name for agent in registry.root_agent.sub_agents] == [
            FUNDAMENTAL_ANALYST_NAME,
            TECHNICAL_ANALYST_NAME,
            SPECIALIST_POLICY_FOLD_NAME,
            CROSS_DOMAIN_TENSION_NAME,
            DECISION_SYNTHESIZER_NAME,
            CRITIC_NAME,
        ]
        assert isinstance(registry.specialists[FUNDAMENTAL_ANALYST_NAME], BlackboardFundamentalAgent)
        assert isinstance(registry.specialists[TECHNICAL_ANALYST_NAME], BlackboardTechnicalAgent)
        assert isinstance(registry.specialists[DECISION_SYNTHESIZER_NAME], BlackboardSynthesizerAgent)
        assert isinstance(registry.specialists[CRITIC_NAME], BlackboardCriticAgent)
        assert not any(isinstance(agent, LlmAgent) for agent in registry.specialists.values())
