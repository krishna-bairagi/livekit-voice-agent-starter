"""Tests for Pydantic v2 voice agent configuration and validation rules."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from voice_agent.config import (
    AgentSettings,
    LiveKitConfig,
    LLMConfig,
    SessionPolicy,
    STTConfig,
    TTSConfig,
    VADConfig,
)


def test_offline_defaults_require_no_api_keys() -> None:
    settings = AgentSettings.offline_defaults(workflow="technical_interview")
    assert settings.stt.provider == "mock"
    assert settings.llm.provider == "rule_based"
    assert settings.tts.provider == "mock"
    assert settings.stt.require_api_key() == ""
    assert settings.llm.require_api_key() == ""
    assert settings.tts.require_api_key() == ""


def test_cloud_providers_require_api_keys() -> None:
    with pytest.raises(ValueError, match="DEEPGRAM_API_KEY"):
        STTConfig(provider="deepgram").require_api_key()

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        LLMConfig(provider="gemini").require_api_key()

    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        TTSConfig(provider="elevenlabs").require_api_key()


def test_tts_sample_rate_validation() -> None:
    cfg = TTSConfig(provider="elevenlabs", sample_rate_hz=24000, api_key=SecretStr("sk-test"))
    assert cfg.require_api_key() == "sk-test"

    with pytest.raises(ValidationError, match="sample_rate_hz"):
        TTSConfig(sample_rate_hz=12345)


def test_livekit_url_and_credential_validation() -> None:
    with pytest.raises(ValidationError, match="ws://"):
        LiveKitConfig(url="ftp://invalid-host")

    cfg = LiveKitConfig(url="wss://demo.livekit.cloud")
    with pytest.raises(ValueError, match="LIVEKIT_API_KEY"):
        cfg.validate_credentials()

    valid = LiveKitConfig(
        url="wss://demo.livekit.cloud",
        api_key=SecretStr("APIkey"),
        api_secret=SecretStr("secret"),
    )
    valid.validate_credentials()


def test_vad_timing_order_validation() -> None:
    valid = VADConfig(min_speech_duration_ms=150, min_silence_duration_ms=400)
    assert valid.min_silence_duration_ms == 400

    with pytest.raises(ValidationError, match="min_silence_duration_ms"):
        VADConfig(min_speech_duration_ms=500, min_silence_duration_ms=200)


def test_from_env_hydrates_standard_keys_and_redacts_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_STT__PROVIDER", "deepgram")
    monkeypatch.setenv("VOICE_AGENT_LLM__PROVIDER", "gemini")
    monkeypatch.setenv("VOICE_AGENT_TTS__PROVIDER", "elevenlabs")

    env = {
        "LIVEKIT_URL": "wss://prod.livekit.cloud",
        "LIVEKIT_API_KEY": "lk-key-123",
        "LIVEKIT_API_SECRET": "lk-secret-456",
        "DEEPGRAM_API_KEY": "dg-secret",
        "GEMINI_API_KEY": "gm-secret",
        "ELEVENLABS_API_KEY": "el-secret",
    }
    settings = AgentSettings.from_env(env=env)
    assert settings.livekit.url == "wss://prod.livekit.cloud"
    assert settings.stt.require_api_key() == "dg-secret"
    assert settings.llm.require_api_key() == "gm-secret"
    assert settings.tts.require_api_key() == "el-secret"

    redacted = settings.redacted_summary()
    assert redacted["stt"]["api_key"] == "**********"
    assert redacted["llm"]["api_key"] == "**********"
    assert redacted["tts"]["api_key"] == "**********"


def test_session_policy_bounds() -> None:
    policy = SessionPolicy(allow_barge_in=True, barge_in_min_words=3, e2e_latency_budget_ms=900.0)
    assert policy.barge_in_min_words == 3
    with pytest.raises(ValidationError):
        SessionPolicy(barge_in_min_words=0)
