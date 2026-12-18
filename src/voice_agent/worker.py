"""LiveKit Agents worker adapter bridging WebRTC rooms to VoicePipeline."""

from __future__ import annotations

import importlib.util
import json
import logging
from typing import Any

from voice_agent.config import AgentSettings
from voice_agent.pipeline import VoicePipeline

logger = logging.getLogger(__name__)

def _is_livekit_available() -> bool:
    try:
        return importlib.util.find_spec("livekit.agents") is not None
    except ModuleNotFoundError:
        return False


LIVEKIT_AVAILABLE: bool = _is_livekit_available()


class LiveKitVoiceWorker:
    """Production LiveKit Agents worker wrapping VoicePipeline and SessionTelemetry.

    Works cleanly with optional `livekit-agents` installation: core configuration,
    worker metadata inspection, and room session orchestration can be tested
    deterministically without downloading heavyweight native audio runtimes.
    """

    def __init__(self, settings: AgentSettings) -> None:
        self.settings = settings

    def build_worker_spec(self) -> dict[str, Any]:
        """Return a structured manifest describing the LiveKit worker & plugins."""
        return {
            "agent_name": self.settings.livekit.agent_name,
            "livekit_url": self.settings.livekit.url,
            "workflow": self.settings.workflow,
            "livekit_sdk_installed": LIVEKIT_AVAILABLE,
            "plugins": {
                "stt": {
                    "provider": self.settings.stt.provider,
                    "model": self.settings.stt.model,
                    "endpointing_ms": self.settings.stt.endpointing_ms,
                },
                "llm": {
                    "provider": self.settings.llm.provider,
                    "model": self.settings.llm.model,
                },
                "tts": {
                    "provider": self.settings.tts.provider,
                    "model": self.settings.tts.model,
                    "voice_id": self.settings.tts.voice_id,
                    "sample_rate_hz": self.settings.tts.sample_rate_hz,
                },
                "vad": self.settings.vad.model_dump(),
            },
            "policy": self.settings.policy.model_dump(),
        }

    def create_pipeline(self, session_id: str) -> VoicePipeline:
        """Instantiate an isolated per-room VoicePipeline."""
        return VoicePipeline(settings=self.settings, session_id=session_id)

    async def publish_session_artifacts(
        self,
        room: Any,
        pipeline: VoicePipeline,
    ) -> dict[str, Any]:
        """Publish evaluation rubric and P50/P90 telemetry over the LiveKit data channel."""
        report, telemetry = pipeline.finish_session()
        payload = {
            "type": "voice_agent.session_summary",
            "session_id": pipeline.session_id,
            "evaluation": report.model_dump(mode="json"),
            "telemetry": telemetry.model_dump(mode="json"),
        }
        local_participant = getattr(room, "local_participant", None)
        if local_participant is not None and hasattr(local_participant, "publish_data"):
            encoded = json.dumps(payload).encode("utf-8")
            await local_participant.publish_data(encoded, reliable=True)
        return payload

    async def entrypoint(self, ctx: Any) -> dict[str, Any]:
        """LiveKit JobContext async entrypoint invoked for each incoming room job."""
        room_name = getattr(getattr(ctx, "room", None), "name", "unknown-room")
        logger.info(
            "Joining LiveKit room '%s' with workflow '%s'",
            room_name,
            self.settings.workflow,
        )

        if hasattr(ctx, "connect"):
            await ctx.connect()

        pipeline = self.create_pipeline(session_id=f"lk-{room_name}")

        if LIVEKIT_AVAILABLE and hasattr(ctx, "room"):
            await self._run_livekit_agent_session(ctx, pipeline)
        else:
            # Graceful fallback for unit tests / mock JobContext harnesses
            await pipeline.start_session()

        return await self.publish_session_artifacts(getattr(ctx, "room", None), pipeline)

    async def _run_livekit_agent_session(self, ctx: Any, pipeline: VoicePipeline) -> None:
        """Wire `livekit.agents.AgentSession` to DialogueManager & SessionTelemetry."""
        from livekit.agents import Agent, AgentSession  # type: ignore[import-not-found]

        agent = Agent(instructions=self.settings.llm.system_prompt)
        session = AgentSession(
            allow_interruptions=self.settings.policy.allow_barge_in,
            min_interruption_words=self.settings.policy.barge_in_min_words,
            min_interruption_duration=self.settings.policy.barge_in_min_speech_ms / 1000.0,
        )

        @session.on("user_input_transcribed")
        def _on_transcript(event: Any) -> None:
            if getattr(event, "is_final", False) and getattr(event, "transcript", ""):
                pipeline.dialogue.process_user_turn(event.transcript)

        @session.on("agent_false_interruption")
        def _on_interruption(_event: Any) -> None:
            pipeline.telemetry.record_barge_in()

        await session.start(room=ctx.room, agent=agent)
        opening = pipeline.dialogue.opening_prompt()
        await session.say(opening, allow_interruptions=self.settings.policy.allow_barge_in)

    def run(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Validate credentials and launch the LiveKit worker CLI loop."""
        spec = self.build_worker_spec()
        if dry_run:
            return spec

        self.settings.livekit.validate_credentials()
        if not LIVEKIT_AVAILABLE:
            raise RuntimeError(
                "livekit-agents is not installed. Install optional LiveKit dependencies with:\n"
                "  uv pip install 'livekit-voice-agent-starter[livekit]'\n"
                "Or run local zero-key simulations via: voice-agent simulate"
            )

        from livekit.agents import WorkerOptions, cli  # type: ignore[import-not-found]

        cli.run_app(
            WorkerOptions(
                entrypoint_fnc=self.entrypoint,
                agent_name=self.settings.livekit.agent_name,
            )
        )
        return spec
