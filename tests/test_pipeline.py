"""Async tests for the streaming VoicePipeline, provider factories, and barge-in cancellation."""

from __future__ import annotations

import asyncio

import pytest

from voice_agent.config import AgentSettings, LLMConfig, STTConfig, TTSConfig
from voice_agent.pipeline import (
    CartesiaTTSAdapter,
    DeepgramASRAdapter,
    ElevenLabsTTSAdapter,
    GeminiLLMAdapter,
    MockASR,
    MockTTS,
    OpenAILLMAdapter,
    RuleBasedLLM,
    VoicePipeline,
    WhisperASRAdapter,
    build_asr,
    build_llm,
    build_tts,
)


def test_provider_factories_resolve_all_adapters() -> None:
    assert isinstance(build_asr(STTConfig(provider="mock")), MockASR)
    assert isinstance(build_asr(STTConfig(provider="deepgram")), DeepgramASRAdapter)
    assert isinstance(build_asr(STTConfig(provider="whisper")), WhisperASRAdapter)

    assert isinstance(build_llm(LLMConfig(provider="rule_based")), RuleBasedLLM)
    assert isinstance(build_llm(LLMConfig(provider="gemini")), GeminiLLMAdapter)
    assert isinstance(build_llm(LLMConfig(provider="openai")), OpenAILLMAdapter)

    assert isinstance(build_tts(TTSConfig(provider="mock")), MockTTS)
    assert isinstance(build_tts(TTSConfig(provider="elevenlabs")), ElevenLabsTTSAdapter)
    assert isinstance(build_tts(TTSConfig(provider="cartesia")), CartesiaTTSAdapter)


@pytest.mark.asyncio
async def test_voice_pipeline_end_to_end_streaming_interview() -> None:
    settings = AgentSettings.offline_defaults(workflow="technical_interview")
    pipeline = VoicePipeline(
        settings=settings,
        asr=MockASR(latency_ms=2.0),
        llm=RuleBasedLLM(ttft_ms=2.0, chunk_delay_ms=1.0),
        tts=MockTTS(ttfb_ms=2.0, chunk_delay_ms=1.0),
        session_id="pipe-e2e",
    )

    opening = await pipeline.start_session()
    assert opening.stage == "GREETING"
    assert opening.audio_bytes > 0
    assert opening.audio_chunk_count >= 1

    turns = [
        b"Hi, I'm Elena. I build low-latency Python streaming services.",
        (
            "We combine streaming ASR endpointing, async LLM streaming, Redis cache, "
            "and backpressure queues to protect P99 latency tradeoffs."
        ),
        (
            "On barge-in we cancel active TTS tasks immediately and use circuit "
            "breakers with fallback models."
        ),
        (
            "I owned a critical production incident, collaborated with the team, "
            "and wrote a postmortem that cut MTTR."
        ),
        "How do you benchmark voice latency regressions?",
    ]
    last_result = opening
    for utterance in turns:
        last_result = await pipeline.run_turn(utterance, vad_end_ms=200.0)
        assert last_result.audio_bytes > 0
        assert last_result.metrics.e2e_latency_ms is not None
        assert last_result.metrics.e2e_latency_ms > 200.0

    assert last_result.should_end_session is True
    report, summary = pipeline.finish_session()
    assert report.completed is True
    assert report.overall_score >= 70.0
    assert summary.total_turns == 6  # opening + 5 user turns
    assert summary.e2e_latency.p50_ms > 0.0
    assert summary.e2e_latency.p90_ms >= summary.e2e_latency.p50_ms


@pytest.mark.asyncio
async def test_pipeline_mid_stream_barge_in_cancellation_and_recovery() -> None:
    settings = AgentSettings.offline_defaults(workflow="technical_interview")
    pipeline = VoicePipeline(
        settings=settings,
        asr=MockASR(latency_ms=1.0),
        llm=RuleBasedLLM(ttft_ms=1.0, chunk_delay_ms=2.0, words_per_chunk=3),
        tts=MockTTS(ttfb_ms=1.0, chunk_delay_ms=2.0),
        session_id="pipe-barge",
    )
    await pipeline.start_session()

    interrupted = await pipeline.run_turn(
        "Hi, I'm Kabir, building distributed audio systems.",
        vad_end_ms=150.0,
        simulate_barge_in_after_chunks=2,
    )
    assert interrupted.was_interrupted is True
    assert interrupted.audio_chunk_count == 2
    assert interrupted.metrics.barge_in_count == 1
    assert interrupted.should_end_session is False

    recovered = await pipeline.interrupt_and_respond(
        (
            "Actually let me jump right into our streaming WebRTC caching "
            "architecture and latency tradeoffs."
        ),
        interrupted_text_override=interrupted.assistant_text,
    )
    assert recovered.was_interrupted is False
    assert recovered.assistant_text.startswith("Go right ahead")

    report, summary = pipeline.finish_session()
    assert report.barge_in_recoveries == 1
    assert summary.total_barge_ins == 1
    assert summary.interrupted_turns == 1


@pytest.mark.asyncio
async def test_live_concurrent_cancel_active_turn_aborts_slow_tts() -> None:
    settings = AgentSettings.offline_defaults(workflow="customer_support")
    pipeline = VoicePipeline(
        settings=settings,
        asr=MockASR(latency_ms=1.0),
        llm=RuleBasedLLM(ttft_ms=1.0, chunk_delay_ms=25.0, words_per_chunk=2),
        tts=MockTTS(ttfb_ms=1.0, chunk_delay_ms=25.0),
        session_id="pipe-live-cancel",
    )
    await pipeline.start_session()

    slow_turn_task = asyncio.create_task(
        pipeline.run_turn("My audio keeps dropping on WebRTC rooms.", vad_end_ms=100.0)
    )
    # Wait briefly until assistant starts speaking, then trigger live barge-in cancellation
    await asyncio.sleep(0.04)
    spoken_prefix = await pipeline.cancel_active_turn()
    slow_result = await slow_turn_task

    assert slow_result.was_interrupted is True
    assert isinstance(spoken_prefix, str)
    assert pipeline.is_speaking is False
