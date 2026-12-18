"""Tests for multi-stage dialogue state machines, barge-in recovery, and rubric scoring."""

from __future__ import annotations

from voice_agent.dialogue import (
    DialogueManager,
    InterviewStage,
    SupportStage,
)


def test_technical_interview_full_stage_progression_and_rubric() -> None:
    manager = DialogueManager(session_id="int-001", workflow="technical_interview")
    opening = manager.opening_prompt()
    assert "screening" in opening.lower()
    assert manager.state.stage == InterviewStage.GREETING

    d1 = manager.process_user_turn(
        "Hi, I'm Maya. I've been building streaming Python services and WebRTC gateways."
    )
    assert d1.previous_stage == InterviewStage.GREETING
    assert d1.stage == InterviewStage.TECHNICAL_QA
    assert manager.state.participant_name == "Maya"

    d2 = manager.process_user_turn(
        "I use streaming ASR, async LLM token streaming, Redis caching, and backpressure queues "
        "to balance latency and throughput tradeoffs."
    )
    assert d2.stage == InterviewStage.TECHNICAL_QA
    assert d2.follow_up_reason == "streaming_latency_probe"

    d3 = manager.process_user_turn(
        "We cancel active TTS tasks on barge-in, isolate failures with circuit breakers, "
        "and track P99 latency metrics with a fast fallback model."
    )
    assert d3.stage == InterviewStage.BEHAVIORAL_QA

    d4 = manager.process_user_turn(
        "I owned an on-call production incident, coordinated the team, shipped retry limits, "
        "and led a postmortem that reduced incident recovery time."
    )
    assert d4.stage == InterviewStage.WRAP_UP

    d5 = manager.process_user_turn("What does the voice platform roadmap look like?")
    assert d5.stage == InterviewStage.COMPLETED
    assert d5.should_end_session is True

    report = manager.generate_report()
    assert report.completed is True
    assert report.workflow == "technical_interview"
    assert report.overall_score >= 70.0
    assert report.recommendation in {"strong_yes", "yes"}
    assert len(report.criteria) == 4


def test_technical_interview_short_answer_triggers_depth_probe() -> None:
    manager = DialogueManager(session_id="int-short", workflow="technical_interview")
    manager.opening_prompt()
    manager.process_user_turn("Hi, I'm Sam.")
    directive = manager.process_user_turn("I would just use a queue.")
    assert directive.stage == InterviewStage.TECHNICAL_QA
    assert directive.follow_up_reason == "short_answer_depth_probe"
    assert "bottleneck" in directive.suggested_response.lower()


def test_barge_in_recovery_preserves_state_and_records_interrupted_turn() -> None:
    manager = DialogueManager(session_id="int-barge", workflow="technical_interview")
    manager.opening_prompt()
    manager.process_user_turn("Hello, I'm Rohan, a backend engineer.")

    directive = manager.process_user_turn(
        "Wait—before moving on, we also use Kafka and Redis replicas for failover.",
        interrupted_assistant_text="Great, let's dive into a technical scenario—",
    )
    assert directive.is_barge_in_recovery is True
    assert manager.state.barge_in_count == 1
    assert manager.state.last_interrupted_text == "Great, let's dive into a technical scenario—"
    interrupted_turns = [t for t in manager.state.history if t.interrupted]
    assert len(interrupted_turns) == 1
    assert directive.suggested_response.startswith("Go right ahead")


def test_customer_support_resolved_flow() -> None:
    manager = DialogueManager(session_id="sup-001", workflow="customer_support")
    manager.opening_prompt()
    assert manager.state.stage == SupportStage.GREETING

    d1 = manager.process_user_turn("Our WebRTC calls have choppy audio and disconnects.")
    assert d1.stage == SupportStage.ISSUE_TRIAGE
    assert manager.state.metadata["issue_category"] == "audio_connectivity"

    d2 = manager.process_user_turn("Mostly Chrome users in us-west.")
    assert d2.stage == SupportStage.TROUBLESHOOTING

    d3 = manager.process_user_turn("Yes, ICE restart fixed it—audio stabilized right away!")
    assert d3.stage == SupportStage.RESOLUTION_CONFIRM
    assert manager.state.metadata["resolved"] is True

    d4 = manager.process_user_turn("Nothing else, thank you!")
    assert d4.stage == SupportStage.COMPLETED
    assert d4.should_end_session is True

    report = manager.generate_report()
    assert report.completed is True
    assert report.recommendation == "resolved"
    assert report.overall_score >= 85.0


def test_customer_support_escalation_flow() -> None:
    manager = DialogueManager(session_id="sup-esc", workflow="customer_support")
    manager.opening_prompt()
    manager.process_user_turn("I have a duplicate charge on my billing invoice.")
    manager.process_user_turn("It happened yesterday on our team subscription.")
    d3 = manager.process_user_turn("Still not showing up on my portal.")
    assert d3.follow_up_reason == "prepare_escalation"
    manager.process_user_turn("Yes, please email updates.")

    report = manager.generate_report()
    assert report.completed is True
    assert report.recommendation == "escalated"
