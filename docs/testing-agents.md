# Testing agents

Agent behavior is tested in five layers:

| Layer | Catches |
| --- | --- |
| Tool adapters | Wiring, schemas, and deterministic tool results |
| Single agent | Prompt boundaries and one-agent behavior with a stubbed model |
| Trajectories | Transfer order, tool calls, failures, and guardrails |
| Golden cases | Regressions against recorded, representative runs |
| Live evaluation | Model quality and behavior against changing services |

Trajectory tests stay offline by replacing the ADK runner with a script against
the unified blackboard spine (`tests/agents/test_trajectories.py`):

```python
script = [
    Turn("specialist_policy_fold"),
    Turn("decision_synthesizer"),
    Turn("critic_guardrail"),
]
workflow = AgenticAnalysisWorkflow(
    config,
    engine=engine,
    runner_factory=scripted_runner(script),
)
response = workflow.analyze("NVDA")
assert_step_order(response.trace, ["decision_synthesizer", "critic_guardrail"])
```

Assert trajectory and deterministic numbers, not model prose. The scripted runner
does not make network calls or require credentials.

Golden cases live in `tests/fixtures/golden/<case-name>/` and freeze both the
deterministic database inputs and the normalized `003-event-*.json` ADK event
cassette used for offline replay. Re-run one recorded trace without credentials
or network access with `make replay RUN_ID=<trace run id>`.
