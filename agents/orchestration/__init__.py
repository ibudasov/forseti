"""Builds the ADK agent registry: deterministic tools + typed blackboard
agents under the Trade Analyst Supervisor root agent.

Construction here never performs a network call: building `FunctionTool`
and typed `BaseAgent` blackboard nodes only assembles configuration, it does
not invoke a model or an external service.
"""
