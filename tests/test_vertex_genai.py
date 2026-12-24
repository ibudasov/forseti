from __future__ import annotations

from types import SimpleNamespace

import pytest
from google import genai
from google.genai import types

from app.services.vertex_genai import (
    generate_structured_json,
    resolve_vertex_location,
    uses_thinking_level_only,
)


@pytest.mark.parametrize(
    ("model_name", "vertex_location", "expected"),
    [
        ("gemini-4-hydrogen", "europe-west4", "global"),
        ("gemini-4-neon", "europe-west1", "global"),
        ("gemini-4-neon", "us-central1", "global"),
        ("gemini-4-neon", "asia-northeast1", "global"),
        ("gemini-4-neon", "global", "global"),
        ("gemini-4-neon", "eu", "eu"),
        ("gemini-4-neon", "us", "us"),
        ("gemini-3.8-flash", "europe-west4", "europe-west4"),
        ("gemini-2.5-flash-lite", "europe-west4", "europe-west4"),
    ],
)
def test_resolve_vertex_location(model_name: str, vertex_location: str, expected: str):
    assert resolve_vertex_location(model_name, vertex_location) == expected


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("gemini-4-hydrogen", True),
        ("gemini-4-neon", True),
        ("gemini-3.8-flash", True),
        ("gemini-3.5-flash-lite", True),
        ("gemini-2.5-flash-lite", False),
        ("gemini-2.0-flash-001", False),
    ],
)
def test_uses_thinking_level_only(model_name: str, expected: bool):
    assert uses_thinking_level_only(model_name) is expected


def test_generate_structured_json_routes_gemini_4_to_global_with_thinking_level(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                text='{"ok": true}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=20,
                    candidates_token_count=5,
                    thoughts_token_count=15,
                    total_token_count=40,
                ),
            )

    class _FakeClient:
        def __init__(self, *, enterprise: bool, project: str, location: str):
            captured["client_init"] = {
                "enterprise": enterprise,
                "project": project,
                "location": location,
            }
            self.models = _FakeModels()

        def __enter__(self):
            captured["entered"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            captured["exited"] = True
            return False

    monkeypatch.setattr(genai, "Client", _FakeClient)

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    text, usage = generate_structured_json(
        model_name="gemini-4-neon",
        prompt="grade this",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        response_schema=schema,
        temperature=0.0,
        thinking_level="medium",
    )

    assert text == '{"ok": true}'
    assert usage == {
        "prompt_token_count": 20,
        "candidates_token_count": 5,
        "thoughts_token_count": 15,
        "total_token_count": 40,
    }
    assert captured["client_init"] == {
        "enterprise": True,
        "project": "forseti-test",
        "location": "global",
    }
    assert captured["entered"] is True
    assert captured["exited"] is True
    config = captured["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.temperature is None
    assert config.response_mime_type == "application/json"
    assert config.response_schema == schema
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM


def test_generate_structured_json_honors_explicit_multi_region_override(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            del model, contents, config
            return SimpleNamespace(text='{"ok": true}', usage_metadata=None)

    class _FakeClient:
        def __init__(self, *, enterprise: bool, project: str, location: str):
            del enterprise, project
            captured["location"] = location
            self.models = _FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(genai, "Client", _FakeClient)

    text, usage = generate_structured_json(
        model_name="gemini-4-neon",
        prompt="grade this",
        vertex_project="forseti-test",
        vertex_location="eu",
    )
    assert text == '{"ok": true}'
    assert usage == {}
    assert captured["location"] == "eu"


def test_generate_structured_json_keeps_temperature_for_legacy_gemini_2_and_rejects_empty(monkeypatch):
    captured: dict[str, object] = {}
    responses = [
        SimpleNamespace(
            text='{"ok": true}',
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=2, total_token_count=12),
        ),
        SimpleNamespace(text="   ", usage_metadata=None),
    ]

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            captured["model"] = model
            captured["config"] = config
            return responses.pop(0)

    class _FakeClient:
        def __init__(self, *, enterprise: bool, project: str, location: str):
            captured["location"] = location
            self.models = _FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(genai, "Client", _FakeClient)

    text, usage = generate_structured_json(
        model_name="gemini-2.5-flash-lite",
        prompt="legacy prompt",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.2,
        thinking_level="LOW",
    )
    assert text == '{"ok": true}'
    assert usage == {"prompt_token_count": 10, "candidates_token_count": 2, "total_token_count": 12}
    assert captured["location"] == "europe-west4"
    config = captured["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.temperature == 0.2
    assert config.thinking_config is None

    with pytest.raises(RuntimeError, match="empty_model_response"):
        generate_structured_json(
            model_name="gemini-4-hydrogen",
            prompt="empty",
            vertex_project="forseti-test",
            vertex_location="europe-west4",
        )


def test_critic_and_system_judge_models_delegate_to_google_genai(monkeypatch):
    import app.services.critic as critic_module
    import app.services.system_judges as system_judges_module
    from app.services.critic import GeminiCriticModel, RetryableModelError as CriticRetryableError
    from app.services.system_judges import GeminiSystemJudgeModel, RetryableModelError as JudgeRetryableError

    calls: list[dict[str, object]] = []

    def _fake_generate(**kwargs: object) -> tuple[str, dict[str, int]]:
        calls.append(dict(kwargs))
        return '{"ok": true}', {"prompt_token_count": 7, "candidates_token_count": 3, "total_token_count": 10}

    monkeypatch.setattr(critic_module, "generate_structured_json", _fake_generate)
    monkeypatch.setattr(system_judges_module, "generate_structured_json", _fake_generate)

    critic_model = GeminiCriticModel(
        model_name="gemini-4-hydrogen",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.2,
        thinking_level="LOW",
    )
    critic_out = critic_model.generate("critique prompt")
    assert critic_out.text == '{"ok": true}'
    assert calls[-1]["model_name"] == "gemini-4-hydrogen"
    assert calls[-1]["thinking_level"] == "LOW"
    assert calls[-1]["timeout_seconds"] == 60.0

    custom_critic = GeminiCriticModel(
        model_name="gemini-4-hydrogen",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.2,
        thinking_level="LOW",
        timeout_seconds=45.0,
    )
    custom_critic.generate("critique prompt")
    assert calls[-1]["timeout_seconds"] == 45.0

    judge_model = GeminiSystemJudgeModel(
        model_name="gemini-4-neon",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.0,
        thinking_level="MEDIUM",
    )
    judge_out = judge_model.generate("judge prompt", response_schema={"type": "object"})
    assert judge_out.text == '{"ok": true}'
    assert calls[-1]["model_name"] == "gemini-4-neon"
    assert calls[-1]["thinking_level"] == "MEDIUM"
    assert calls[-1]["response_schema"] == {"type": "object"}

    def _boom(**kwargs: object) -> tuple[str, dict[str, int]]:
        raise RuntimeError("transient_error")

    monkeypatch.setattr(critic_module, "generate_structured_json", _boom)
    monkeypatch.setattr(system_judges_module, "generate_structured_json", _boom)
    with pytest.raises(CriticRetryableError, match="transient_error"):
        critic_model.generate("critique prompt")
    with pytest.raises(JudgeRetryableError, match="transient_error"):
        judge_model.generate("judge prompt")


def test_decision_synthesizer_model_delegates_to_google_genai(monkeypatch):
    import app.services.decision_synthesizer as synth_module
    from app.services.decision_synthesizer import (
        GeminiDecisionSynthesizerModel,
        RetryableModelError as SynthRetryableError,
    )

    calls: list[dict[str, object]] = []

    def _fake_generate(**kwargs: object) -> tuple[str, dict[str, int]]:
        calls.append(dict(kwargs))
        return '{"ok": true}', {"prompt_token_count": 9, "candidates_token_count": 4, "total_token_count": 13}

    monkeypatch.setattr(synth_module, "generate_structured_json", _fake_generate)

    synth_model = GeminiDecisionSynthesizerModel(
        model_name="gemini-4-hydrogen",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.2,
        thinking_level="LOW",
    )
    synth_out = synth_model.generate("synth prompt")
    assert synth_out.text == '{"ok": true}'
    assert synth_out.token_usage == {"prompt_token_count": 9, "candidates_token_count": 4, "total_token_count": 13}
    assert calls[-1]["model_name"] == "gemini-4-hydrogen"
    assert calls[-1]["thinking_level"] == "LOW"
    assert calls[-1]["timeout_seconds"] == 60.0
    assert calls[-1]["response_schema"] == synth_module._response_schema()

    custom_synth = GeminiDecisionSynthesizerModel(
        model_name="gemini-4-hydrogen",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        temperature=0.2,
        thinking_level="LOW",
        timeout_seconds=50.0,
    )
    custom_synth.generate("synth prompt")
    assert calls[-1]["timeout_seconds"] == 50.0

    def _boom(**kwargs: object) -> tuple[str, dict[str, int]]:
        del kwargs
        raise RuntimeError("transient_error")

    monkeypatch.setattr(synth_module, "generate_structured_json", _boom)
    with pytest.raises(SynthRetryableError, match="transient_error"):
        synth_model.generate("synth prompt")


def test_generate_structured_json_passes_http_timeout_milliseconds(monkeypatch):
    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: types.GenerateContentConfig):
            return SimpleNamespace(text='{"ok": true}', usage_metadata=None)

    class _FakeClient:
        def __init__(self, **kwargs: object):
            captured["kwargs"] = kwargs
            self.models = _FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(genai, "Client", _FakeClient)

    text, _ = generate_structured_json(
        model_name="gemini-4-neon",
        prompt="timeout check",
        vertex_project="forseti-test",
        vertex_location="europe-west4",
        timeout_seconds=180.0,
    )

    assert text == '{"ok": true}'
    http_options = captured["kwargs"]["http_options"]
    assert isinstance(http_options, types.HttpOptions)
    assert http_options.timeout == 180000
