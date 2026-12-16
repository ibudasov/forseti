"""Tests for app.settings: RAG_FAIL_LOUD flag parsing."""
from __future__ import annotations

import pytest

from agents.orchestration.workflow import _critic_mode
from app.settings import Settings, get_settings, validate_runtime_settings


def test_rag_fail_loud_defaults_to_false():
    settings = Settings(_env_file=None)
    assert settings.RAG_FAIL_LOUD is False


def test_edgar_user_agent_defaults_to_canonical_identity():
    settings = Settings(_env_file=None)
    assert settings.EDGAR_USER_AGENT == "Forseti/0.1 (gazer-flair9o@icloud.com)"


def test_rag_fail_loud_env_var_parses_to_true(monkeypatch):
    monkeypatch.setenv("RAG_FAIL_LOUD", "true")
    settings = Settings(_env_file=None)
    assert settings.RAG_FAIL_LOUD is True


def test_pipeline_override_defaults_to_false():
    settings = Settings(_env_file=None)
    assert settings.ALLOW_PIPELINE_OVERRIDE is False


def test_vertex_ai_location_defaults_to_europe_west4():
    settings = Settings(_env_file=None)
    assert settings.VERTEX_AI_LOCATION == "europe-west4"


def test_fundamental_agent_mode_defaults_to_off():
    settings = Settings(_env_file=None)
    assert settings.FUNDAMENTAL_AGENT_MODE == "off"


def test_critic_mode_defaults_to_off():
    settings = Settings(_env_file=None)
    assert settings.CRITIC_MODE == "off"


def test_invalid_critic_mode_is_rejected(monkeypatch):
    monkeypatch.setenv("CRITIC_MODE", "invalid")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="CRITIC_MODE must be one of"):
        _critic_mode()
    get_settings.cache_clear()


def test_pipeline_override_env_var_parses_to_true(monkeypatch):
    monkeypatch.setenv("ALLOW_PIPELINE_OVERRIDE", "true")
    settings = Settings(_env_file=None)
    assert settings.ALLOW_PIPELINE_OVERRIDE is True


def test_llm_io_debug_capture_defaults_off():
    settings = Settings(_env_file=None)
    assert settings.DEBUG_LLM_IO is False
    assert settings.DEBUG_LLM_IO_DIR == "/tmp/forseti-llm-io"


def test_earnings_transcript_template_defaults_to_none(monkeypatch):
    monkeypatch.delenv("EARNINGS_TRANSCRIPT_URL_TEMPLATE", raising=False)
    settings = Settings(_env_file=None)
    assert settings.EARNINGS_TRANSCRIPT_URL_TEMPLATE is None


def test_earnings_transcript_template_reads_env_var(monkeypatch):
    monkeypatch.setenv("EARNINGS_TRANSCRIPT_URL_TEMPLATE", "https://example.com/{ticker}")
    settings = Settings(_env_file=None)
    assert settings.EARNINGS_TRANSCRIPT_URL_TEMPLATE == "https://example.com/{ticker}"


def test_model_pricing_override_is_empty_by_default():
    settings = Settings(_env_file=None)

    assert settings.MODEL_PRICING_USD_PER_MILLION == {}


@pytest.mark.parametrize("contract", ["typed", "legacy", "unexpected"])
def test_settings_ignores_synthesizer_contract_in_env(monkeypatch, contract):
    monkeypatch.setenv("SYNTHESIZER_CONTRACT", contract)

    settings = Settings(_env_file=None)

    assert not hasattr(settings, "SYNTHESIZER_CONTRACT")
    cloud_settings = Settings(
        _env_file=None,
        APP_ENV="cloud",
        DATABASE_URL="postgresql://cloud-db/forseti",
        GOOGLE_CLOUD_PROJECT="test-project",
        VERTEX_AI_PROJECT="test-project",
        RAG_FAIL_LOUD=True,
        DEBUG_LLM_IO=False,
        ALLOW_PIPELINE_OVERRIDE=False,
        PIPELINE_MODE="agentic",
    )
    validate_runtime_settings(cloud_settings)


def test_earnings_fallback_enabled_defaults_to_true(monkeypatch):
    monkeypatch.delenv("EARNINGS_FALLBACK_ENABLED", raising=False)
    settings = Settings(_env_file=None)
    assert settings.EARNINGS_FALLBACK_ENABLED is True


def test_earnings_fallback_enabled_reads_env_override(monkeypatch):
    monkeypatch.setenv("EARNINGS_FALLBACK_ENABLED", "false")
    settings = Settings(_env_file=None)
    assert settings.EARNINGS_FALLBACK_ENABLED is False


def test_alpha_vantage_api_key_reads_from_dotenv_when_env_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text("ALPHA_VANTAGE_API_KEY=from-dotenv-key\n", encoding="utf-8")

    settings = Settings(_env_file=dotenv)

    assert settings.ALPHA_VANTAGE_API_KEY == "from-dotenv-key"


def test_backtest_require_auth_defaults_to_false(monkeypatch):
    monkeypatch.delenv("BACKTEST_REQUIRE_AUTH", raising=False)
    settings = Settings(_env_file=None)
    assert settings.BACKTEST_REQUIRE_AUTH is False


def test_backtest_require_auth_parses_env_override(monkeypatch):
    monkeypatch.setenv("BACKTEST_REQUIRE_AUTH", "true")
    settings = Settings(_env_file=None)
    assert settings.BACKTEST_REQUIRE_AUTH is True
