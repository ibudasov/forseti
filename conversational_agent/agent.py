"""ADK root agent entrypoint for the Forseti conversational assistant."""
from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools.openapi_tool import OpenAPIToolset
from google.genai import types

from conversational_agent.config import (
    ConversationalAgentConfig,
    load_config,
    load_openapi_spec,
)
from conversational_agent.guardrails import after_model_callback, after_tool_callback
from conversational_agent.headers import TokenFetcher, build_header_provider
from conversational_agent.prompts import SYSTEM_INSTRUCTION

AGENT_NAME = "forseti_conversational_agent"
AGENT_DESCRIPTION = (
    "API-grounded Forseti conversational assistant for universe discovery, "
    "ticker analysis, evidence lookup, run inspection, and universe screening."
)


def build_openapi_toolset(
    config: ConversationalAgentConfig,
    *,
    token_fetcher: TokenFetcher | None = None,
) -> OpenAPIToolset:
    """Build an OpenAPIToolset from the local OpenAPI snapshot with in-memory server injection."""
    spec_dict = load_openapi_spec(
        config.forseti_api_base_url,
        spec_path=config.openapi_spec_path,
    )
    return OpenAPIToolset(
        spec_dict=spec_dict,
        header_provider=build_header_provider(config, token_fetcher=token_fetcher),
        allow_private_network_access=config.allow_private_network_access,
    )


def build_root_agent(
    config: ConversationalAgentConfig | None = None,
    *,
    toolset: Any = None,
    token_fetcher: TokenFetcher | None = None,
) -> LlmAgent:
    """Construct the Forseti conversational LlmAgent without making import-time network calls."""
    resolved_config = config or load_config()
    resolved_toolset = toolset if toolset is not None else build_openapi_toolset(
        resolved_config,
        token_fetcher=token_fetcher,
    )
    return LlmAgent(
        name=AGENT_NAME,
        model=resolved_config.model_name,
        description=AGENT_DESCRIPTION,
        instruction=SYSTEM_INSTRUCTION,
        tools=[resolved_toolset],
        generate_content_config=types.GenerateContentConfig(temperature=0.0),
        after_tool_callback=after_tool_callback,
        after_model_callback=after_model_callback,
    )


root_agent = build_root_agent()
