"""Pydantic v2 configuration models for real-time Voice AI pipelines."""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

STTProviderName = Literal["deepgram", "whisper", "mock"]
LLMProviderName = Literal["gemini", "openai", "rule_based"]
TTSProviderName = Literal["elevenlabs", "cartesia", "mock"]
WorkflowName = Literal["technical_interview", "customer_support"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

SUPPORTED_SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)


class STTConfig(BaseModel):
    """Speech-to-Text (ASR) provider configuration."""

    provider: STTProviderName = "mock"
    model: str = Field(default="nova-2", min_length=1)
    language: str = Field(default="en-US", min_length=2)
    interim_results: bool = True
    punctuate: bool = True
    endpointing_ms: int = Field(default=300, ge=50, le=5000)
    api_key: SecretStr | None = None

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("language cannot be empty")
        return cleaned

    def require_api_key(self) -> str:
        """Return raw API key or raise a clear configuration error for cloud providers."""
        if self.provider == "mock":
            return ""
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ValueError(
                f"STT provider '{self.provider}' requires an API key. "
                "Set DEEPGRAM_API_KEY / OPENAI_API_KEY or VOICE_AGENT_STT__API_KEY."
            )
        return self.api_key.get_secret_value()


class LLMConfig(BaseModel):
    """Large Language Model provider configuration."""

    provider: LLMProviderName = "rule_based"
    model: str = Field(default="gemini-2.5-flash", min_length=1)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=300, ge=16, le=4096)
    system_prompt: str = Field(
        default=(
            "You are a concise, natural real-time voice AI assistant. "
            "Keep spoken responses clear, structured, and under 3 sentences per turn."
        )
    )
    api_key: SecretStr | None = None

    def require_api_key(self) -> str:
        """Return raw API key or raise a clear configuration error for cloud providers."""
        if self.provider == "rule_based":
            return ""
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ValueError(
                f"LLM provider '{self.provider}' requires an API key. "
                "Set GEMINI_API_KEY / OPENAI_API_KEY or VOICE_AGENT_LLM__API_KEY."
            )
        return self.api_key.get_secret_value()


class TTSConfig(BaseModel):
    """Text-to-Speech (TTS) provider configuration."""

    provider: TTSProviderName = "mock"
    model: str = Field(default="eleven_turbo_v2_5", min_length=1)
    voice_id: str = Field(default="21m00Tcm4TlvDq8ikWAM", min_length=1)
    sample_rate_hz: int = Field(default=24000)
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    optimize_streaming_latency: int = Field(default=3, ge=0, le=4)
    api_key: SecretStr | None = None

    @field_validator("sample_rate_hz")
    @classmethod
    def validate_sample_rate(cls, value: int) -> int:
        if value not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                f"sample_rate_hz must be one of {SUPPORTED_SAMPLE_RATES}, got {value}"
            )
        return value

    def require_api_key(self) -> str:
        """Return raw API key or raise a clear configuration error for cloud providers."""
        if self.provider == "mock":
            return ""
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            raise ValueError(
                f"TTS provider '{self.provider}' requires an API key. "
                "Set ELEVENLABS_API_KEY / CARTESIA_API_KEY or VOICE_AGENT_TTS__API_KEY."
            )
        return self.api_key.get_secret_value()


class LiveKitConfig(BaseModel):
    """LiveKit WebRTC transport and worker configuration."""

    url: str = Field(default="wss://localhost:7880")
    api_key: SecretStr | None = None
    api_secret: SecretStr | None = None
    room_prefix: str = Field(default="voice-agent-", min_length=1)
    agent_name: str = Field(default="voice-agent-worker", min_length=1)
    auto_subscribe_audio: bool = True

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith(("ws://", "wss://", "http://", "https://")):
            raise ValueError(
                "LiveKit url must start with ws://, wss://, http://, or https://"
            )
        return cleaned

    def validate_credentials(self) -> None:
        """Ensure LiveKit credentials are populated before connecting to a room."""
        missing: list[str] = []
        if self.api_key is None or not self.api_key.get_secret_value().strip():
            missing.append("LIVEKIT_API_KEY")
        if self.api_secret is None or not self.api_secret.get_secret_value().strip():
            missing.append("LIVEKIT_API_SECRET")
        if missing:
            raise ValueError(
                f"Missing required LiveKit credentials: {', '.join(missing)}"
            )


class VADConfig(BaseModel):
    """Voice Activity Detection (VAD) tuning parameters."""

    min_speech_duration_ms: int = Field(default=120, ge=20, le=2000)
    min_silence_duration_ms: int = Field(default=450, ge=100, le=5000)
    activation_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    padding_ms: int = Field(default=150, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_timing_order(self) -> VADConfig:
        if self.min_silence_duration_ms < self.min_speech_duration_ms:
            raise ValueError(
                "min_silence_duration_ms must be >= min_speech_duration_ms "
                "to prevent premature turn cutoffs"
            )
        return self


class SessionPolicy(BaseModel):
    """Conversational turn-taking, barge-in, and latency SLA policy."""

    allow_barge_in: bool = True
    barge_in_min_words: int = Field(default=2, ge=1, le=20)
    barge_in_min_speech_ms: int = Field(default=250, ge=50, le=3000)
    turn_timeout_s: float = Field(default=15.0, gt=0.5, le=120.0)
    max_idle_reprompts: int = Field(default=2, ge=0, le=10)
    max_turns: int = Field(default=20, ge=1, le=200)
    e2e_latency_budget_ms: float = Field(default=1200.0, gt=50.0, le=10000.0)


class AgentSettings(BaseSettings):
    """Top-level configuration aggregating transport, voice providers, and session policy."""

    model_config = SettingsConfigDict(
        env_prefix="VOICE_AGENT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    workflow: WorkflowName = "technical_interview"
    log_level: LogLevel = "INFO"
    stt: STTConfig = Field(default_factory=STTConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    livekit: LiveKitConfig = Field(default_factory=LiveKitConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    policy: SessionPolicy = Field(default_factory=SessionPolicy)

    @classmethod
    def offline_defaults(cls, workflow: WorkflowName = "technical_interview") -> AgentSettings:
        """Create a zero-API-key configuration for local simulation and deterministic testing."""
        return cls(
            workflow=workflow,
            stt=STTConfig(provider="mock", model="mock-asr"),
            llm=LLMConfig(provider="rule_based", model="rule-based-v1"),
            tts=TTSConfig(provider="mock", model="mock-tts"),
        )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> AgentSettings:
        """Load settings and hydrate standard provider environment variables if unset."""
        source = os.environ if env is None else env
        settings = cls()

        # Hydrate standard LiveKit variables
        if lk_url := source.get("LIVEKIT_URL"):
            settings.livekit.url = lk_url
        if lk_key := source.get("LIVEKIT_API_KEY"):
            settings.livekit.api_key = SecretStr(lk_key)
        if lk_secret := source.get("LIVEKIT_API_SECRET"):
            settings.livekit.api_secret = SecretStr(lk_secret)

        # Hydrate provider API keys when not explicitly supplied via nested env vars
        stt_env_map = {"deepgram": "DEEPGRAM_API_KEY", "whisper": "OPENAI_API_KEY"}
        if settings.stt.api_key is None and (
            key := source.get(stt_env_map.get(settings.stt.provider, ""))
        ):
            settings.stt.api_key = SecretStr(key)

        llm_env_map = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
        if settings.llm.api_key is None and (
            key := source.get(llm_env_map.get(settings.llm.provider, ""))
        ):
            settings.llm.api_key = SecretStr(key)

        tts_env_map = {"elevenlabs": "ELEVENLABS_API_KEY", "cartesia": "CARTESIA_API_KEY"}
        if settings.tts.api_key is None and (
            key := source.get(tts_env_map.get(settings.tts.provider, ""))
        ):
            settings.tts.api_key = SecretStr(key)

        return settings

    def redacted_summary(self) -> dict[str, Any]:
        """Return a safe, loggable dictionary with secret fields masked."""
        return self.model_dump(mode="json")
