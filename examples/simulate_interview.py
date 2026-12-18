"""Standalone zero-API-key example running a full simulated technical voice interview."""

from __future__ import annotations

import asyncio

from voice_agent.config import AgentSettings
from voice_agent.pipeline import VoicePipeline


async def main() -> None:
    settings = AgentSettings.offline_defaults(workflow="technical_interview")
    pipeline = VoicePipeline(settings=settings, session_id="demo-interview-001")

    opening = await pipeline.start_session()
    print(f"[{opening.stage}] Agent: {opening.assistant_text}\n")

    candidate_responses = [
        (
            "Hi, I'm Alex. I've built distributed Python microservices "
            "and real-time audio pipelines."
        ),
        (
            "For streaming voice latency, I pair Deepgram endpointing with async LLM "
            "token streaming and ElevenLabs streaming TTS, backed by Redis caching "
            "and backpressure queues."
        ),
        (
            "If an upstream LLM stalls, we isolate failures using circuit breakers, "
            "strict timeout budgets, and a lightweight fallback model so P99 stays under SLA."
        ),
        (
            "During a production incident on our ingestion service, I led the on-call triage, "
            "shipped automated retries, and ran a postmortem that cut alert noise in half."
        ),
        "How does the team evaluate end-to-end voice latency regressions in CI?",
    ]

    for idx, text in enumerate(candidate_responses):
        if idx == 1:
            # Simulate a live user barge-in mid-sentence after 2 audio chunks
            partial = await pipeline.run_turn(text, simulate_barge_in_after_chunks=2)
            print(f"[{partial.previous_stage}] Candidate: {text}")
            print(f"[{partial.stage}] Agent (interrupted): {partial.assistant_text}...")

            barge_in_text = (
                "One quick addition—we also measure VAD, STT, LLM TTFT, and TTS TTFB separately."
            )
            recovered = await pipeline.interrupt_and_respond(
                barge_in_text,
                interrupted_text_override=partial.assistant_text,
            )
            print(f"[{recovered.previous_stage}] Candidate (barge-in): {barge_in_text}")
            print(f"[{recovered.stage}] Agent: {recovered.assistant_text}\n")
        else:
            turn = await pipeline.run_turn(text)
            print(f"[{turn.previous_stage}] Candidate: {text}")
            print(f"[{turn.stage}] Agent: {turn.assistant_text}\n")
            if turn.should_end_session:
                break

    report, _summary = pipeline.finish_session()
    print(pipeline.telemetry.format_report())
    print(
        f"\nEvaluation Result: {report.overall_score:.1f}/100 "
        f"| Recommendation: {report.recommendation} "
        f"| Completed: {report.completed}"
    )


if __name__ == "__main__":
    asyncio.run(main())
