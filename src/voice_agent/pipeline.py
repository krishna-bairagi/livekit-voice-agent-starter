"""Streaming real-time voice pipeline (ASR -> Dialogue -> LLM -> TTS) with barge-in."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from voice_agent.config import AgentSettings, LLMConfig, STTConfig, TTSConfig
from voice_agent.dialogue import DialogueDirective, DialogueManager, EvaluationReport
from voice_agent.telemetry import SessionSummary, SessionTelemetry, TurnMetrics


class TranscriptResult(BaseModel):
    """Normalized output returned by an ASR provider."""

    text: str
    is_final: bool = True
    confidence: float = Field(default=0.98, ge=0.0, le=1.0)
    provider: str = "mock"
    latency_ms: float = Field(default=0.0, ge=0.0)


class AudioChunk(BaseModel):
    """Synthesized PCM/encoded audio chunk emitted by a streaming TTS provider."""

    sequence: int = Field(ge=0)
    data: bytes
    sample_rate_hz: int = 24000
    text_segment: str = ""
    is_final: bool = False


class PipelineTurnResult(BaseModel):
    """Complete result of executing one real-time voice turn."""

    turn_index: int
    stage: str
    previous_stage: str
    user_text: str
    assistant_text: str
    audio_bytes: int
    audio_chunk_count: int
    was_interrupted: bool = False
    should_end_session: bool = False
    follow_up_reason: str | None = None
    metrics: TurnMetrics


@runtime_checkable
class ASRProvider(Protocol):
    """Streaming or batch speech-to-text provider interface."""

    async def transcribe(self, audio_or_text: bytes | str) -> TranscriptResult:
        """Convert audio bytes (or simulated text payload) to a final transcript."""


@runtime_checkable
class LLMProvider(Protocol):
    """Streaming conversational LLM interface."""

    async def stream_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        directive: DialogueDirective | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental text chunks for low-latency TTS streaming."""


@runtime_checkable
class TTSProvider(Protocol):
    """Streaming text-to-speech synthesizer interface."""

    async def synthesize_stream(
        self,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        """Consume incremental text chunks and yield audio chunks."""


# ---------------------------------------------------------------------------
# Zero-key offline providers for deterministic simulation & automated testing
# ---------------------------------------------------------------------------


class MockASR:
    """Offline ASR adapter decoding UTF-8 simulated audio payloads with configurable latency."""

    def __init__(self, latency_ms: float = 18.0) -> None:
        self.latency_ms = max(0.0, latency_ms)

    async def transcribe(self, audio_or_text: bytes | str) -> TranscriptResult:
        started = time.perf_counter()
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)
        text = (
            audio_or_text.decode("utf-8", errors="ignore")
            if isinstance(audio_or_text, bytes)
            else audio_or_text
        ).strip()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return TranscriptResult(
            text=text,
            is_final=True,
            confidence=0.99 if text else 0.0,
            provider="mock",
            latency_ms=elapsed_ms,
        )


class RuleBasedLLM:
    """Offline streaming LLM driven by DialogueDirective with realistic chunk pacing."""

    def __init__(
        self,
        ttft_ms: float = 25.0,
        chunk_delay_ms: float = 6.0,
        words_per_chunk: int = 4,
    ) -> None:
        self.ttft_ms = max(0.0, ttft_ms)
        self.chunk_delay_ms = max(0.0, chunk_delay_ms)
        self.words_per_chunk = max(1, words_per_chunk)

    async def stream_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        directive: DialogueDirective | None = None,
    ) -> AsyncIterator[str]:
        del system_prompt
        if self.ttft_ms > 0:
            await asyncio.sleep(self.ttft_ms / 1000.0)

        if directive is not None and directive.suggested_response:
            response = directive.suggested_response
        elif messages:
            response = f"Thanks for sharing that. You mentioned: {messages[-1]['content']}"
        else:
            response = "Hello! How can I help you today?"

        words = response.split()
        for idx in range(0, len(words), self.words_per_chunk):
            segment = " ".join(words[idx : idx + self.words_per_chunk])
            if idx > 0 and self.chunk_delay_ms > 0:
                await asyncio.sleep(self.chunk_delay_ms / 1000.0)
            yield segment + (" " if idx + self.words_per_chunk < len(words) else "")


class MockTTS:
    """Offline streaming TTS emitting synthetic PCM-like audio frames per text chunk."""

    def __init__(
        self,
        ttfb_ms: float = 20.0,
        chunk_delay_ms: float = 4.0,
        sample_rate_hz: int = 24000,
    ) -> None:
        self.ttfb_ms = max(0.0, ttfb_ms)
        self.chunk_delay_ms = max(0.0, chunk_delay_ms)
        self.sample_rate_hz = sample_rate_hz

    async def synthesize_stream(
        self,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        sequence = 0
        async for chunk in text_chunks:
            if not chunk:
                continue
            delay_ms = self.ttfb_ms if sequence == 0 else self.chunk_delay_ms
            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)
            # Generate deterministic synthetic PCM payload proportional to text length
            frame_bytes = (chunk.encode("utf-8") * 4)[:512]
            yield AudioChunk(
                sequence=sequence,
                data=frame_bytes,
                sample_rate_hz=self.sample_rate_hz,
                text_segment=chunk,
                is_final=False,
            )
            sequence += 1


# ---------------------------------------------------------------------------
# Cloud provider adapters (Deepgram, Whisper, Gemini, OpenAI, ElevenLabs, Cartesia)
# ---------------------------------------------------------------------------


class DeepgramASRAdapter:
    """HTTP adapter for Deepgram Nova speech-to-text API."""

    def __init__(self, config: STTConfig, timeout_s: float = 15.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def transcribe(self, audio_or_text: bytes | str) -> TranscriptResult:
        api_key = self.config.require_api_key()
        payload = (
            audio_or_text.encode("utf-8") if isinstance(audio_or_text, str) else audio_or_text
        )
        started = time.perf_counter()
        url = "https://api.deepgram.com/v1/listen"
        params = {
            "model": self.config.model,
            "language": self.config.language,
            "punctuate": str(self.config.punctuate).lower(),
            "endpointing": str(self.config.endpointing_ms),
        }
        headers = {
            "Authorization": f"Token {api_key}",
            "Content-Type": "audio/wav",
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(url, params=params, headers=headers, content=payload)
            response.raise_for_status()
            data = response.json()

        alternatives = (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])
        )
        best = alternatives[0] if alternatives else {}
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return TranscriptResult(
            text=str(best.get("transcript", "")).strip(),
            is_final=True,
            confidence=float(best.get("confidence", 0.95)),
            provider="deepgram",
            latency_ms=elapsed_ms,
        )


class WhisperASRAdapter:
    """HTTP adapter for OpenAI Whisper audio transcriptions API."""

    def __init__(self, config: STTConfig, timeout_s: float = 20.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def transcribe(self, audio_or_text: bytes | str) -> TranscriptResult:
        api_key = self.config.require_api_key()
        payload = (
            audio_or_text.encode("utf-8") if isinstance(audio_or_text, str) else audio_or_text
        )
        started = time.perf_counter()
        headers = {"Authorization": f"Bearer {api_key}"}
        files = {"file": ("turn.wav", payload, "audio/wav")}
        data = {
            "model": self.config.model if "whisper" in self.config.model else "whisper-1",
            "language": self.config.language.split("-")[0],
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            response = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                files=files,
                data=data,
            )
            response.raise_for_status()
            body = response.json()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return TranscriptResult(
            text=str(body.get("text", "")).strip(),
            is_final=True,
            confidence=0.95,
            provider="whisper",
            latency_ms=elapsed_ms,
        )


class GeminiLLMAdapter:
    """Streaming adapter for Google Gemini generateContent SSE endpoint."""

    def __init__(self, config: LLMConfig, timeout_s: float = 30.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def stream_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        directive: DialogueDirective | None = None,
    ) -> AsyncIterator[str]:
        api_key = self.config.require_api_key()
        instruction = system_prompt
        if directive is not None:
            instruction = (
                f"{system_prompt}\nStage: {directive.stage}. {directive.system_instruction}"
            )

        contents = [
            {
                "role": "model" if msg["role"] == "assistant" else "user",
                "parts": [{"text": msg["content"]}],
            }
            for msg in messages
        ]
        body = {
            "system_instruction": {"parts": [{"text": instruction}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
            },
        }
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.model}:streamGenerateContent"
        )
        async with (
            httpx.AsyncClient(timeout=self.timeout_s) as client,
            client.stream("POST", url, params={"alt": "sse", "key": api_key}, json=body) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if not raw:
                    continue
                chunk = json.loads(raw)
                for candidate in chunk.get("candidates", []):
                    for part in candidate.get("content", {}).get("parts", []):
                        if text := part.get("text"):
                            yield text


class OpenAILLMAdapter:
    """Streaming adapter for OpenAI Chat Completions SSE endpoint."""

    def __init__(self, config: LLMConfig, timeout_s: float = 30.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def stream_response(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        directive: DialogueDirective | None = None,
    ) -> AsyncIterator[str]:
        api_key = self.config.require_api_key()
        instruction = system_prompt
        if directive is not None:
            instruction = (
                f"{system_prompt}\nStage: {directive.stage}. {directive.system_instruction}"
            )

        chat_messages = [{"role": "system", "content": instruction}, *messages]
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
            "messages": chat_messages,
        }
        headers = {"Authorization": f"Bearer {api_key}"}
        async with (
            httpx.AsyncClient(timeout=self.timeout_s) as client,
            client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            ) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                event = json.loads(raw)
                delta = event.get("choices", [{}])[0].get("delta", {})
                if token := delta.get("content"):
                    yield token


class ElevenLabsTTSAdapter:
    """Streaming adapter for ElevenLabs low-latency Text-to-Speech API."""

    def __init__(self, config: TTSConfig, timeout_s: float = 30.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def synthesize_stream(
        self,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        api_key = self.config.require_api_key()
        full_text = "".join([chunk async for chunk in text_chunks]).strip()
        if not full_text:
            return

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.config.voice_id}/stream"
        headers = {
            "xi-api-key": api_key,
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        }
        payload = {
            "text": full_text,
            "model_id": self.config.model,
            "voice_settings": {
                "stability": self.config.stability,
                "similarity_boost": self.config.similarity_boost,
            },
        }
        params = {"optimize_streaming_latency": self.config.optimize_streaming_latency}
        sequence = 0
        async with (
            httpx.AsyncClient(timeout=self.timeout_s) as client,
            client.stream("POST", url, params=params, headers=headers, json=payload) as resp,
        ):
            resp.raise_for_status()
            async for audio_bytes in resp.aiter_bytes(chunk_size=4096):
                if audio_bytes:
                    yield AudioChunk(
                        sequence=sequence,
                        data=audio_bytes,
                        sample_rate_hz=self.config.sample_rate_hz,
                        text_segment=full_text if sequence == 0 else "",
                    )
                    sequence += 1


class CartesiaTTSAdapter:
    """Streaming adapter for Cartesia Sonic low-latency TTS API."""

    def __init__(self, config: TTSConfig, timeout_s: float = 30.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    async def synthesize_stream(
        self,
        text_chunks: AsyncIterator[str],
    ) -> AsyncIterator[AudioChunk]:
        api_key = self.config.require_api_key()
        full_text = "".join([chunk async for chunk in text_chunks]).strip()
        if not full_text:
            return

        headers = {
            "X-API-Key": api_key,
            "Cartesia-Version": "2024-06-10",
            "Content-Type": "application/json",
        }
        payload = {
            "model_id": self.config.model,
            "transcript": full_text,
            "voice": {"mode": "id", "id": self.config.voice_id},
            "output_format": {
                "container": "raw",
                "encoding": "pcm_s16le",
                "sample_rate": self.config.sample_rate_hz,
            },
        }
        sequence = 0
        async with (
            httpx.AsyncClient(timeout=self.timeout_s) as client,
            client.stream(
                "POST",
                "https://api.cartesia.ai/tts/bytes",
                headers=headers,
                json=payload,
            ) as resp,
        ):
            resp.raise_for_status()
            async for audio_bytes in resp.aiter_bytes(chunk_size=4096):
                if audio_bytes:
                    yield AudioChunk(
                        sequence=sequence,
                        data=audio_bytes,
                        sample_rate_hz=self.config.sample_rate_hz,
                        text_segment=full_text if sequence == 0 else "",
                    )
                    sequence += 1


def build_asr(config: STTConfig) -> ASRProvider:
    """Create an ASR provider instance from STTConfig."""
    if config.provider == "mock":
        return MockASR()
    if config.provider == "deepgram":
        return DeepgramASRAdapter(config)
    if config.provider == "whisper":
        return WhisperASRAdapter(config)
    raise ValueError(f"Unsupported STT provider: {config.provider}")


def build_llm(config: LLMConfig) -> LLMProvider:
    """Create an LLM provider instance from LLMConfig."""
    if config.provider == "rule_based":
        return RuleBasedLLM()
    if config.provider == "gemini":
        return GeminiLLMAdapter(config)
    if config.provider == "openai":
        return OpenAILLMAdapter(config)
    raise ValueError(f"Unsupported LLM provider: {config.provider}")


def build_tts(config: TTSConfig) -> TTSProvider:
    """Create a TTS provider instance from TTSConfig."""
    if config.provider == "mock":
        return MockTTS(sample_rate_hz=config.sample_rate_hz)
    if config.provider == "elevenlabs":
        return ElevenLabsTTSAdapter(config)
    if config.provider == "cartesia":
        return CartesiaTTSAdapter(config)
    raise ValueError(f"Unsupported TTS provider: {config.provider}")


# ---------------------------------------------------------------------------
# Streaming VoicePipeline orchestrator with true async barge-in cancellation
# ---------------------------------------------------------------------------


class VoicePipeline:
    """Real-time ASR -> DialogueManager -> LLM -> TTS streaming pipeline."""

    def __init__(
        self,
        settings: AgentSettings,
        *,
        asr: ASRProvider | None = None,
        llm: LLMProvider | None = None,
        tts: TTSProvider | None = None,
        dialogue: DialogueManager | None = None,
        telemetry: SessionTelemetry | None = None,
        session_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.session_id = session_id or f"session-{uuid.uuid4().hex[:8]}"
        self.asr: ASRProvider = asr or build_asr(settings.stt)
        self.llm: LLMProvider = llm or build_llm(settings.llm)
        self.tts: TTSProvider = tts or build_tts(settings.tts)
        self.dialogue = dialogue or DialogueManager(
            session_id=self.session_id,
            workflow=settings.workflow,
        )
        self.telemetry = telemetry or SessionTelemetry(
            session_id=self.session_id,
            e2e_budget_ms=settings.policy.e2e_latency_budget_ms,
        )

        self._turn_counter: int = 0
        self._active_speech_task: asyncio.Task[tuple[str, int, int]] | None = None
        self._partial_spoken_segments: list[str] = []

    @property
    def is_speaking(self) -> bool:
        return self._active_speech_task is not None and not self._active_speech_task.done()

    async def start_session(self) -> PipelineTurnResult:
        """Synthesize and emit the workflow's opening greeting."""
        opening = self.dialogue.opening_prompt()
        timer = self.telemetry.start_turn(turn_index=0, stage=self.dialogue.state.stage)
        timer.mark_vad_end(0.0)
        timer.mark_stt_final(0.0)
        timer.mark_llm_first_token(0.0)

        async def _single_chunk() -> AsyncIterator[str]:
            yield opening

        audio_bytes = 0
        chunk_count = 0
        first_audio = True
        async for chunk in self.tts.synthesize_stream(_single_chunk()):
            if first_audio:
                timer.mark_tts_first_byte()
                first_audio = False
            audio_bytes += len(chunk.data)
            chunk_count += 1

        if first_audio:
            timer.mark_tts_first_byte(0.0)

        metrics = timer.build_metrics(user_chars=0, assistant_chars=len(opening))
        self.telemetry.record(metrics)
        self._turn_counter += 1

        return PipelineTurnResult(
            turn_index=0,
            stage=self.dialogue.state.stage,
            previous_stage=self.dialogue.state.stage,
            user_text="",
            assistant_text=opening,
            audio_bytes=audio_bytes,
            audio_chunk_count=chunk_count,
            was_interrupted=False,
            should_end_session=False,
            follow_up_reason="session_opening",
            metrics=metrics,
        )

    async def cancel_active_turn(self) -> str:
        """Cancel in-flight LLM/TTS generation for barge-in and return spoken prefix."""
        if self._active_speech_task is not None and not self._active_speech_task.done():
            self._active_speech_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_speech_task
        spoken_prefix = "".join(self._partial_spoken_segments).strip()
        self._partial_spoken_segments.clear()
        self._active_speech_task = None
        return spoken_prefix

    async def run_turn(
        self,
        audio_or_text: bytes | str,
        *,
        vad_end_ms: float | None = None,
        interrupted_assistant_text: str | None = None,
        simulate_barge_in_after_chunks: int | None = None,
    ) -> PipelineTurnResult:
        """Execute a complete streaming ASR -> Dialogue -> LLM -> TTS turn.

        If `simulate_barge_in_after_chunks` is set and barge-in is enabled in policy,
        the streaming TTS task cancels after emitting N audio chunks so callers can
        test real mid-stream cancellation and recovery.
        """
        turn_index = self._turn_counter
        self._turn_counter += 1

        # If assistant is currently speaking, cancel active speech first (live barge-in)
        if self.is_speaking and self.settings.policy.allow_barge_in:
            interrupted_prefix = await self.cancel_active_turn()
            interrupted_assistant_text = interrupted_assistant_text or interrupted_prefix

        timer = self.telemetry.start_turn(turn_index=turn_index, stage=self.dialogue.state.stage)
        effective_vad_ms = (
            vad_end_ms
            if vad_end_ms is not None
            else float(self.settings.vad.min_silence_duration_ms)
        )
        timer.mark_vad_end(effective_vad_ms)

        # 1. ASR Transcription
        transcript = await self.asr.transcribe(audio_or_text)
        timer.mark_stt_final(transcript.latency_ms if transcript.latency_ms > 0 else None)

        # 2. Dialogue State Transition
        directive = self.dialogue.process_user_turn(
            transcript.text,
            interrupted_assistant_text=interrupted_assistant_text,
        )
        timer.stage = directive.stage

        # 3. Streaming LLM -> Streaming TTS with cooperative cancellation
        self._partial_spoken_segments = []
        llm_first_token_recorded = False
        tts_first_byte_recorded = False
        was_interrupted = False

        async def _llm_token_stream() -> AsyncIterator[str]:
            nonlocal llm_first_token_recorded
            messages = self.dialogue.state.to_llm_messages()
            async for token in self.llm.stream_response(
                messages=messages,
                system_prompt=self.settings.llm.system_prompt,
                directive=directive,
            ):
                if not llm_first_token_recorded:
                    timer.mark_llm_first_token()
                    llm_first_token_recorded = True
                yield token

        async def _consume_tts_stream() -> tuple[str, int, int]:
            nonlocal tts_first_byte_recorded
            total_audio_bytes = 0
            total_chunks = 0
            async for audio_chunk in self.tts.synthesize_stream(_llm_token_stream()):
                if not tts_first_byte_recorded:
                    timer.mark_tts_first_byte()
                    tts_first_byte_recorded = True
                if audio_chunk.text_segment:
                    self._partial_spoken_segments.append(audio_chunk.text_segment)
                total_audio_bytes += len(audio_chunk.data)
                total_chunks += 1
                if (
                    simulate_barge_in_after_chunks is not None
                    and self.settings.policy.allow_barge_in
                    and total_chunks >= simulate_barge_in_after_chunks
                ):
                    raise asyncio.CancelledError("Simulated user barge-in mid-stream")
            spoken_text = "".join(self._partial_spoken_segments).strip()
            return spoken_text, total_audio_bytes, total_chunks

        self._active_speech_task = asyncio.create_task(_consume_tts_stream())
        audio_bytes = 0
        chunk_count = 0
        try:
            assistant_text, audio_bytes, chunk_count = await self._active_speech_task
        except asyncio.CancelledError:
            was_interrupted = True
            assistant_text = "".join(self._partial_spoken_segments).strip()
            chunk_count = len(self._partial_spoken_segments)
            audio_bytes = sum(len(seg.encode("utf-8")) for seg in self._partial_spoken_segments)
        finally:
            self._active_speech_task = None

        if not llm_first_token_recorded:
            timer.mark_llm_first_token(0.0)
        if not tts_first_byte_recorded:
            timer.mark_tts_first_byte(0.0)

        if not was_interrupted:
            self.dialogue.record_assistant_turn(assistant_text, interrupted=False)

        barge_in_increment = 1 if was_interrupted else 0
        metrics = timer.build_metrics(
            barge_in_count=barge_in_increment,
            was_interrupted=was_interrupted,
            user_chars=len(transcript.text),
            assistant_chars=len(assistant_text),
        )
        self.telemetry.record(metrics)

        return PipelineTurnResult(
            turn_index=turn_index,
            stage=directive.stage,
            previous_stage=directive.previous_stage,
            user_text=transcript.text,
            assistant_text=assistant_text,
            audio_bytes=audio_bytes,
            audio_chunk_count=chunk_count,
            was_interrupted=was_interrupted,
            should_end_session=directive.should_end_session and not was_interrupted,
            follow_up_reason=directive.follow_up_reason,
            metrics=metrics,
        )

    async def interrupt_and_respond(
        self,
        interrupt_input: bytes | str,
        *,
        interrupted_text_override: str | None = None,
    ) -> PipelineTurnResult:
        """Cancel active speech (if any) and process an interrupting user turn."""
        if not self.settings.policy.allow_barge_in:
            return await self.run_turn(interrupt_input)

        spoken_prefix = await self.cancel_active_turn()
        interrupted_text = (
            interrupted_text_override if interrupted_text_override is not None else spoken_prefix
        )
        return await self.run_turn(
            interrupt_input,
            interrupted_assistant_text=interrupted_text,
        )

    def finish_session(self) -> tuple[EvaluationReport, SessionSummary]:
        """Return the final structured rubric report and session latency telemetry."""
        return self.dialogue.generate_report(), self.telemetry.summary()
