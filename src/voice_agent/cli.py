"""CLI for local multi-turn voice simulation, config verification, and LiveKit worker launch."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence

from voice_agent.config import AgentSettings, WorkflowName
from voice_agent.pipeline import VoicePipeline
from voice_agent.worker import LiveKitVoiceWorker

SCRIPTED_TRANSCRIPTS: dict[WorkflowName, list[str]] = {
    "technical_interview": [
        (
            "Hi, I'm Priya. I've spent five years building low-latency streaming APIs "
            "and distributed WebRTC backends in Python and Go."
        ),
        (
            "I would run streaming ASR with endpointing around 300 milliseconds, pipeline "
            "token chunks straight into TTS to minimize TTFT and TTFB, and use Redis plus "
            "backpressure queues so latency stays predictable under traffic bursts."
        ),
        (
            "To keep end-to-end latency under one second with barge-in, I cancel active "
            "LLM and TTS tasks immediately on VAD speech onset and track P95 and P99 "
            "latency budgets with fallback models if a provider stalls."
        ),
        (
            "Last quarter I owned a major on-call incident when our audio relay degraded. "
            "I coordinated the team, shipped circuit breakers and automated failover, and "
            "ran a blameless postmortem that reduced P99 recovery time by sixty percent."
        ),
        (
            "What does your observability and evaluation stack look like for monitoring "
            "voice agent quality in production?"
        ),
    ],
    "customer_support": [
        "Hi, we're getting choppy audio and random WebRTC disconnects in our voice rooms.",
        "It seems to happen mostly on our US-West browser clients during peak afternoon traffic.",
        (
            "I enabled ICE restart and switched to the regional edge—yes, the audio "
            "stabilized right away and works great now!"
        ),
        "No, that's everything I needed. Thanks for the quick help!",
    ],
}


async def run_scripted_simulation(
    workflow: WorkflowName = "technical_interview",
    *,
    with_barge_in: bool = True,
    transcript: Sequence[str] | None = None,
    as_json: bool = False,
) -> int:
    """Execute a complete zero-key voice session and print metrics + evaluation report."""
    settings = AgentSettings.offline_defaults(workflow=workflow)
    pipeline = VoicePipeline(settings=settings)
    utterances = list(transcript or SCRIPTED_TRANSCRIPTS[workflow])

    turn_logs: list[dict[str, object]] = []
    opening = await pipeline.start_session()
    turn_logs.append(
        {
            "turn": opening.turn_index,
            "stage": opening.stage,
            "assistant": opening.assistant_text,
            "e2e_ms": opening.metrics.e2e_latency_ms,
        }
    )

    if not as_json:
        print(f"\n=== LiveKit Voice Agent Simulator ({workflow}) ===\n")
        print(f"[{opening.stage}] Agent: {opening.assistant_text}\n")

    for idx, utterance in enumerate(utterances):
        if with_barge_in and idx == 1:
            # Demonstrate mid-stream TTS cancellation followed by immediate barge-in recovery
            interrupted_turn = await pipeline.run_turn(
                utterance,
                simulate_barge_in_after_chunks=2,
            )
            if not as_json:
                print(f"[{interrupted_turn.previous_stage}] User:  {utterance}")
                print(
                    f"[{interrupted_turn.stage}] Agent (interrupted after "
                    f"{interrupted_turn.audio_chunk_count} chunks): "
                    f"{interrupted_turn.assistant_text}..."
                )
            barge_utterance = (
                "Actually, let me also add that we enforce strict circuit breakers and "
                "metrics for P99 latency and graceful degradation."
                if workflow == "technical_interview"
                else (
                    "Wait, one quick detail: it's specifically Safari and Chrome "
                    "clients in US-West."
                )
            )
            result = await pipeline.interrupt_and_respond(
                barge_utterance,
                interrupted_text_override=interrupted_turn.assistant_text,
            )
            if not as_json:
                print(f"[{result.previous_stage}] User (barge-in): {barge_utterance}")
                print(
                    f"[{result.stage}] Agent: {result.assistant_text}\n"
                    f"  -> Turn E2E: {result.metrics.e2e_latency_ms:.1f} ms "
                    f"(STT={result.metrics.stt_final_ms:.1f}ms, "
                    f"LLM_TTFT={result.metrics.llm_ttft_ms:.1f}ms, "
                    f"TTS_TTFB={result.metrics.tts_ttfb_ms:.1f}ms)\n"
                )
        else:
            result = await pipeline.run_turn(utterance)
            if not as_json:
                print(f"[{result.previous_stage}] User:  {utterance}")
                print(
                    f"[{result.stage}] Agent: {result.assistant_text}\n"
                    f"  -> Turn E2E: {result.metrics.e2e_latency_ms:.1f} ms "
                    f"(STT={result.metrics.stt_final_ms:.1f}ms, "
                    f"LLM_TTFT={result.metrics.llm_ttft_ms:.1f}ms, "
                    f"TTS_TTFB={result.metrics.tts_ttfb_ms:.1f}ms)\n"
                )

        turn_logs.append(
            {
                "turn": result.turn_index,
                "stage": result.stage,
                "user": result.user_text,
                "assistant": result.assistant_text,
                "e2e_ms": result.metrics.e2e_latency_ms,
                "interrupted": result.was_interrupted,
            }
        )
        if result.should_end_session:
            break

    report, summary = pipeline.finish_session()

    if as_json:
        output = {
            "session_id": pipeline.session_id,
            "workflow": workflow,
            "turns": turn_logs,
            "telemetry": summary.model_dump(mode="json"),
            "evaluation": report.model_dump(mode="json"),
        }
        print(json.dumps(output, indent=2))
    else:
        print(pipeline.telemetry.format_report())
        print("\nStructured Evaluation Report:")
        print(
            f"  Workflow:       {report.workflow}\n"
            f"  Completed:      {report.completed}\n"
            f"  Overall Score:  {report.overall_score:.1f} / 100\n"
            f"  Recommendation: {report.recommendation}\n"
            f"  Barge-ins:      {report.barge_in_recoveries}"
        )
        for criterion in report.criteria:
            print(
                f"  - {criterion.name}: {criterion.score:.2f}/{criterion.max_score:.1f} "
                f"({criterion.notes})"
            )
        print()

    return 0


async def run_interactive_simulation(workflow: WorkflowName = "technical_interview") -> int:
    """Interactive terminal REPL simulating a live multi-turn voice call."""
    settings = AgentSettings.offline_defaults(workflow=workflow)
    pipeline = VoicePipeline(settings=settings)
    opening = await pipeline.start_session()

    print(f"\n=== Interactive Voice Agent Simulator ({workflow}) ===")
    print("Type your utterance and press Enter. Prefix with '/barge ' to simulate barge-in.")
    print("Type '/quit' to end early and view telemetry + rubric evaluation.\n")
    print(f"[{opening.stage}] Agent: {opening.assistant_text}\n")

    while True:
        try:
            raw = (await asyncio.to_thread(input, "You> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        if raw.lower() in {"/quit", "/exit", "quit"}:
            break

        if raw.startswith("/barge "):
            utterance = raw[len("/barge ") :].strip()
            result = await pipeline.interrupt_and_respond(
                utterance,
                interrupted_text_override="Let me finish explaining—",
            )
        else:
            result = await pipeline.run_turn(raw)

        print(
            f"\n[{result.stage}] Agent: {result.assistant_text}\n"
            f"  -> E2E: {result.metrics.e2e_latency_ms:.1f} ms\n"
        )
        if result.should_end_session:
            break

    report, _ = pipeline.finish_session()
    print(pipeline.telemetry.format_report())
    print(
        f"\nEvaluation: {report.overall_score:.1f}/100 ({report.recommendation}) "
        f"| Completed: {report.completed}\n"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-agent",
        description="LiveKit Voice Agent Starter CLI (simulate, check-config, worker).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sim_parser = subparsers.add_parser(
        "simulate",
        help="Run a zero-key local voice conversation simulation with latency telemetry.",
    )
    sim_parser.add_argument(
        "--workflow",
        choices=["technical_interview", "customer_support"],
        default="technical_interview",
        help="Conversational workflow to simulate.",
    )
    sim_parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive terminal turn-by-turn mode instead of scripted transcript.",
    )
    sim_parser.add_argument(
        "--no-barge-in",
        action="store_true",
        help="Disable scripted mid-stream barge-in demonstration.",
    )
    sim_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    worker_parser = subparsers.add_parser(
        "worker",
        help="Start the LiveKit Agents worker (or inspect spec with --dry-run).",
    )
    worker_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print worker spec without connecting to LiveKit.",
    )

    subparsers.add_parser(
        "check-config",
        help="Load and validate environment configuration with secrets redacted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "simulate":
        if args.interactive:
            return asyncio.run(run_interactive_simulation(workflow=args.workflow))
        return asyncio.run(
            run_scripted_simulation(
                workflow=args.workflow,
                with_barge_in=not args.no_barge_in,
                as_json=args.as_json,
            )
        )

    if args.command == "check-config":
        settings = AgentSettings.from_env()
        print(json.dumps(settings.redacted_summary(), indent=2))
        return 0

    if args.command == "worker":
        settings = AgentSettings.from_env()
        worker = LiveKitVoiceWorker(settings)
        spec = worker.run(dry_run=args.dry_run)
        if args.dry_run:
            print(json.dumps(spec, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
