"""Structured multi-stage dialogue state machine with barge-in recovery and rubric scoring."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

WorkflowKind = Literal["technical_interview", "customer_support"]
SpeakerRole = Literal["user", "assistant", "system"]
Recommendation = Literal["strong_yes", "yes", "lean_no", "no", "resolved", "escalated"]


class InterviewStage(StrEnum):
    """Lifecycle stages for an autonomous technical screening interview."""

    GREETING = "GREETING"
    TECHNICAL_QA = "TECHNICAL_QA"
    BEHAVIORAL_QA = "BEHAVIORAL_QA"
    WRAP_UP = "WRAP_UP"
    COMPLETED = "COMPLETED"


class SupportStage(StrEnum):
    """Lifecycle stages for a structured voice customer support workflow."""

    GREETING = "GREETING"
    ISSUE_TRIAGE = "ISSUE_TRIAGE"
    TROUBLESHOOTING = "TROUBLESHOOTING"
    RESOLUTION_CONFIRM = "RESOLUTION_CONFIRM"
    COMPLETED = "COMPLETED"


class DialogueTurn(BaseModel):
    """Single utterance recorded in conversational history."""

    turn_index: int = Field(ge=0)
    speaker: SpeakerRole
    stage: str
    text: str
    interrupted: bool = False
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RubricCriterion(BaseModel):
    """Evaluated dimension in a structured post-session rubric report."""

    name: str
    score: float = Field(ge=0.0, le=5.0)
    max_score: float = Field(default=5.0, gt=0.0)
    evidence: list[str] = Field(default_factory=list)
    notes: str = ""


class EvaluationReport(BaseModel):
    """Structured post-call evaluation report generated from dialogue state."""

    session_id: str
    workflow: WorkflowKind
    completed: bool
    overall_score: float = Field(ge=0.0, le=100.0)
    recommendation: Recommendation
    criteria: list[RubricCriterion] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    areas_for_improvement: list[str] = Field(default_factory=list)
    barge_in_recoveries: int = Field(default=0, ge=0)
    total_user_turns: int = Field(default=0, ge=0)


class DialogueDirective(BaseModel):
    """Structured guidance produced by the dialogue state machine for each turn."""

    stage: str
    previous_stage: str
    system_instruction: str
    suggested_response: str
    should_end_session: bool = False
    is_barge_in_recovery: bool = False
    follow_up_reason: str | None = None


class DialogueState(BaseModel):
    """Mutable session state tracked across multi-turn voice exchanges."""

    session_id: str
    workflow: WorkflowKind
    stage: str
    stage_turns: dict[str, int] = Field(default_factory=dict)
    total_turns: int = 0
    history: list[DialogueTurn] = Field(default_factory=list)
    asked_questions: list[str] = Field(default_factory=list)
    barge_in_count: int = 0
    last_interrupted_text: str | None = None
    participant_name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def user_turns_in_stage(self, stage: str) -> list[DialogueTurn]:
        return [t for t in self.history if t.speaker == "user" and t.stage == stage]

    def all_user_turns(self) -> list[DialogueTurn]:
        return [t for t in self.history if t.speaker == "user"]

    def to_llm_messages(self, max_recent: int = 12) -> list[dict[str, str]]:
        recent = self.history[-max_recent:]
        return [{"role": turn.speaker, "content": turn.text} for turn in recent]


def _extract_name(utterance: str) -> str | None:
    """Extract a participant's first name from introductory utterances."""
    patterns = [
        r"(?:i am|i'm|this is|my name is)\s+([A-Z][a-z]+)",
        r"(?:hey|hi|hello),?\s+(?:i'm|i am)\s+([A-Z][a-z]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, utterance, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            if candidate.lower() not in {"ready", "good", "fine", "great", "calling", "here"}:
                return candidate.capitalize()
    return None


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> list[str]:
    lowered = text.lower()
    return [kw for kw in keywords if kw in lowered]


class DialogueWorkflow(ABC):
    """Pluggable workflow strategy defining stages, follow-ups, and evaluation."""

    workflow_kind: WorkflowKind

    @abstractmethod
    def initial_stage(self) -> str:
        """Return the starting stage for a new session."""

    @abstractmethod
    def opening_prompt(self) -> str:
        """Return the agent's initial greeting utterance."""

    @abstractmethod
    def next_directive(
        self,
        state: DialogueState,
        user_utterance: str,
        *,
        is_barge_in: bool = False,
        interrupted_text: str | None = None,
    ) -> DialogueDirective:
        """Advance state and produce a turn directive given the latest user input."""

    @abstractmethod
    def evaluate(self, state: DialogueState) -> EvaluationReport:
        """Produce a structured rubric evaluation report from the completed session."""


class TechnicalInterviewWorkflow(DialogueWorkflow):
    """Autonomous voice technical screening workflow.

    Flow: GREETING -> TECHNICAL_QA -> BEHAVIORAL_QA -> WRAP_UP -> COMPLETED.
    """

    workflow_kind: WorkflowKind = "technical_interview"

    _TECH_KEYWORDS = (
        "latency",
        "cache",
        "caching",
        "redis",
        "queue",
        "kafka",
        "async",
        "websocket",
        "webrtc",
        "backpressure",
        "sharding",
        "retry",
        "circuit breaker",
        "observability",
        "metrics",
        "p95",
        "p99",
        "throughput",
        "tradeoff",
        "trade-off",
        "consistency",
        "replica",
        "streaming",
        "index",
        "database",
    )
    _TRADEOFF_KEYWORDS = (
        "tradeoff",
        "trade-off",
        "instead",
        "balance",
        "cost",
        "complexity",
        "bottleneck",
        "fallback",
        "failure",
        "degrade",
    )
    _BEHAVIORAL_KEYWORDS = (
        "team",
        "incident",
        "on-call",
        "stakeholder",
        "mentor",
        "conflict",
        "postmortem",
        "ownership",
        "shipped",
        "measured",
        "reduced",
        "improved",
        "learned",
        "prioritize",
    )

    def __init__(
        self,
        role_title: str = "Senior Backend & Voice AI Engineer",
        technical_questions_target: int = 2,
        behavioral_questions_target: int = 1,
    ) -> None:
        self.role_title = role_title
        self.technical_questions_target = max(1, technical_questions_target)
        self.behavioral_questions_target = max(1, behavioral_questions_target)

    def initial_stage(self) -> str:
        return InterviewStage.GREETING.value

    def opening_prompt(self) -> str:
        return (
            f"Hi! Thanks for joining today's screening for the {self.role_title} role. "
            "Could you introduce yourself briefly and share what kind of systems you've "
            "been building recently?"
        )

    def _select_technical_followup(self, utterance: str, asked: list[str]) -> tuple[str, str]:
        lowered = utterance.lower()
        word_count = len(utterance.split())

        if word_count < 12 and "probe_concrete_depth" not in asked:
            asked.append("probe_concrete_depth")
            return (
                "Thanks for the overview. Could you go a bit deeper into one concrete "
                "bottleneck you diagnosed and the exact tradeoff you made to fix it?",
                "short_answer_depth_probe",
            )

        if (
            any(k in lowered for k in ("stream", "voice", "webrtc", "audio", "realtime", "latency"))
            and "probe_barge_in_latency" not in asked
        ):
            asked.append("probe_barge_in_latency")
            return (
                "Great context on streaming latency. How would you keep end-to-end voice "
                "turn latency under one second while handling barge-in cancellations cleanly?",
                "streaming_latency_probe",
            )

        if (
            any(k in lowered for k in ("cache", "redis", "database", "queue", "kafka", "scale"))
            and "probe_failure_modes" not in asked
        ):
            asked.append("probe_failure_modes")
            return (
                "Makes sense. What happens in that architecture if a downstream dependency "
                "stalls or spikes in P99 latency—how do you isolate failures and protect SLAs?",
                "failure_mode_probe",
            )

        if "probe_observability" not in asked:
            asked.append("probe_observability")
            return (
                "How do you instrument observability and automated regression testing so "
                "latency or accuracy regressions get caught before reaching production?",
                "observability_probe",
            )

        asked.append("probe_tradeoff_summary")
        return (
            "If you had to redesign that system from scratch today, what is the biggest "
            "architectural tradeoff you would make differently?",
            "redesign_tradeoff_probe",
        )

    def _barge_in_prefix(self, is_barge_in: bool) -> str:
        return "Go right ahead—good point. " if is_barge_in else ""

    def next_directive(
        self,
        state: DialogueState,
        user_utterance: str,
        *,
        is_barge_in: bool = False,
        interrupted_text: str | None = None,
    ) -> DialogueDirective:
        previous_stage = state.stage
        if state.participant_name is None and (name := _extract_name(user_utterance)):
            state.participant_name = name

        prefix = self._barge_in_prefix(is_barge_in)
        name_greeting = f"{state.participant_name}, " if state.participant_name else ""

        if previous_stage == InterviewStage.GREETING:
            state.stage = InterviewStage.TECHNICAL_QA.value
            name_suffix = f", {state.participant_name}" if state.participant_name else ""
            question = (
                f"{prefix}Nice to meet you{name_suffix}. "
                "Let's dive into a technical scenario: suppose you are designing a real-time "
                "voice AI pipeline with streaming ASR, LLM, and TTS. How would you architect "
                "it to minimize tail latency and handle sudden traffic bursts?"
            )
            state.asked_questions.append("initial_architecture")
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction=(
                    "Transition from greeting to technical deep dive. Acknowledge the candidate "
                    "briefly and ask one focused real-time architecture question."
                ),
                suggested_response=question,
                is_barge_in_recovery=is_barge_in,
                follow_up_reason="transition_to_technical_qa",
            )

        if previous_stage == InterviewStage.TECHNICAL_QA:
            tech_turns = state.stage_turns.get(InterviewStage.TECHNICAL_QA.value, 0)
            if tech_turns < self.technical_questions_target:
                followup, reason = self._select_technical_followup(
                    user_utterance, state.asked_questions
                )
                return DialogueDirective(
                    stage=state.stage,
                    previous_stage=previous_stage,
                    system_instruction=(
                        "Stay in TECHNICAL_QA. Probe deeper based on what the candidate just "
                        "said without repeating prior questions."
                    ),
                    suggested_response=f"{prefix}{followup}",
                    is_barge_in_recovery=is_barge_in,
                    follow_up_reason=reason,
                )

            state.stage = InterviewStage.BEHAVIORAL_QA.value
            behavioral_q = (
                f"{prefix}That's a thorough technical breakdown, {name_greeting}thank you. "
                "Shifting to collaboration and ownership: tell me about a high-stakes "
                "production incident or tough engineering disagreement you owned, and what "
                "changed afterward?"
            )
            state.asked_questions.append("behavioral_incident")
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction=(
                    "Transition to BEHAVIORAL_QA. Ask one concise question about engineering "
                    "ownership, incident resolution, or cross-team decision-making."
                ),
                suggested_response=behavioral_q,
                is_barge_in_recovery=is_barge_in,
                follow_up_reason="transition_to_behavioral_qa",
            )

        if previous_stage == InterviewStage.BEHAVIORAL_QA:
            beh_turns = state.stage_turns.get(InterviewStage.BEHAVIORAL_QA.value, 0)
            if beh_turns < self.behavioral_questions_target:
                return DialogueDirective(
                    stage=state.stage,
                    previous_stage=previous_stage,
                    system_instruction=(
                        "Ask one follow-up in BEHAVIORAL_QA focused on measurable impact and "
                        "what the candidate learned."
                    ),
                    suggested_response=(
                        f"{prefix}How did you measure whether the follow-up changes prevented "
                        "similar issues for the team?"
                    ),
                    is_barge_in_recovery=is_barge_in,
                    follow_up_reason="behavioral_impact_probe",
                )

            state.stage = InterviewStage.WRAP_UP.value
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction=(
                    "Transition to WRAP_UP. Thank the candidate and invite any final questions "
                    "about the team or role."
                ),
                suggested_response=(
                    f"{prefix}Thanks for sharing that example. We're near the end of our "
                    "screening—what questions do you have for me about the engineering team "
                    "or our voice platform?"
                ),
                is_barge_in_recovery=is_barge_in,
                follow_up_reason="transition_to_wrap_up",
            )

        if previous_stage == InterviewStage.WRAP_UP:
            state.stage = InterviewStage.COMPLETED.value
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction=(
                    "Answer the candidate's closing question briefly and conclude the interview."
                ),
                suggested_response=(
                    f"{prefix}Great question—the team iterates fast on low-latency WebRTC voice "
                    "pipelines with strong observability and on-call automation. Thanks so much "
                    "for your time today, and we'll follow up shortly with next steps!"
                ),
                should_end_session=True,
                is_barge_in_recovery=is_barge_in,
                follow_up_reason="complete_interview",
            )

        return DialogueDirective(
            stage=InterviewStage.COMPLETED.value,
            previous_stage=previous_stage,
            system_instruction="The interview is already complete. Close politely.",
            suggested_response="Thanks again for joining today's screening. Goodbye!",
            should_end_session=True,
            is_barge_in_recovery=is_barge_in,
            follow_up_reason="already_completed",
        )

    def evaluate(self, state: DialogueState) -> EvaluationReport:
        user_turns = state.all_user_turns()
        all_user_text = " ".join(t.text for t in user_turns)
        tech_turns = state.user_turns_in_stage(InterviewStage.TECHNICAL_QA.value)
        tech_text = " ".join(t.text for t in tech_turns) or all_user_text
        beh_turns = state.user_turns_in_stage(InterviewStage.BEHAVIORAL_QA.value)
        beh_text = " ".join(t.text for t in beh_turns) or all_user_text

        tech_hits = _count_keyword_hits(tech_text, self._TECH_KEYWORDS)
        tradeoff_hits = _count_keyword_hits(tech_text, self._TRADEOFF_KEYWORDS)
        beh_hits = _count_keyword_hits(beh_text, self._BEHAVIORAL_KEYWORDS)

        avg_words = (
            sum(len(t.text.split()) for t in user_turns) / len(user_turns) if user_turns else 0.0
        )

        # Deterministic rubric scoring (0.0 .. 5.0 per criterion)
        tech_score = min(5.0, round(1.5 + len(set(tech_hits)) * 0.6, 2)) if user_turns else 0.0
        design_bonus = 0.8 if len(tech_turns) >= 2 else 0.0
        design_score = (
            min(5.0, round(1.5 + len(set(tradeoff_hits)) * 0.9 + design_bonus, 2))
            if user_turns
            else 0.0
        )
        turn_bonus = 0.5 if len(user_turns) >= 4 else 0.0
        comm_score = (
            min(5.0, round(1.8 + min(avg_words / 12.0, 2.7) + turn_bonus, 2))
            if user_turns
            else 0.0
        )
        beh_score = (
            min(5.0, round(1.5 + len(set(beh_hits)) * 0.8 + (0.7 if beh_turns else 0.0), 2))
            if user_turns
            else 0.0
        )

        criteria = [
            RubricCriterion(
                name="Technical Depth",
                score=tech_score,
                evidence=sorted(set(tech_hits))[:6],
                notes=(
                    "Demonstrated concrete systems terminology and streaming awareness."
                    if tech_score >= 3.5
                    else "Limited technical specifics observed; probe deeper in follow-up."
                ),
            ),
            RubricCriterion(
                name="System Design & Tradeoffs",
                score=design_score,
                evidence=sorted(set(tradeoff_hits))[:6],
                notes=(
                    "Articulated failure modes, resilience, and engineering tradeoffs."
                    if design_score >= 3.5
                    else "Could expand more on failure isolation and architectural tradeoffs."
                ),
            ),
            RubricCriterion(
                name="Communication Clarity",
                score=comm_score,
                evidence=[f"avg_words_per_turn={avg_words:.1f}", f"user_turns={len(user_turns)}"],
                notes=(
                    "Structured, well-paced voice responses suited for live collaboration."
                    if comm_score >= 3.5
                    else "Responses were brief or sparse across turns."
                ),
            ),
            RubricCriterion(
                name="Behavioral & Ownership",
                score=beh_score,
                evidence=sorted(set(beh_hits))[:6],
                notes=(
                    "Clear ownership and measurable post-incident or team outcomes."
                    if beh_score >= 3.5
                    else "Limited behavioral evidence collected during screening."
                ),
            ),
        ]

        overall_score = round((sum(c.score for c in criteria) / (len(criteria) * 5.0)) * 100.0, 1)
        completed = state.stage == InterviewStage.COMPLETED.value

        if overall_score >= 82.0:
            recommendation: Recommendation = "strong_yes"
        elif overall_score >= 68.0:
            recommendation = "yes"
        elif overall_score >= 52.0:
            recommendation = "lean_no"
        else:
            recommendation = "no"

        strengths = [c.name for c in criteria if c.score >= 3.8]
        improvements = [c.name for c in criteria if c.score < 3.5]

        return EvaluationReport(
            session_id=state.session_id,
            workflow=self.workflow_kind,
            completed=completed,
            overall_score=overall_score,
            recommendation=recommendation,
            criteria=criteria,
            strengths=strengths,
            areas_for_improvement=improvements,
            barge_in_recoveries=state.barge_in_count,
            total_user_turns=len(user_turns),
        )


class CustomerSupportWorkflow(DialogueWorkflow):
    """Structured voice customer support workflow.

    Flow: GREETING -> ISSUE_TRIAGE -> TROUBLESHOOTING -> RESOLUTION_CONFIRM -> COMPLETED.
    """

    workflow_kind: WorkflowKind = "customer_support"

    _CATEGORY_KEYWORDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "billing": ("charge", "invoice", "refund", "billing", "subscription", "card", "payment"),
        "audio_connectivity": (
            "audio",
            "mic",
            "microphone",
            "disconnect",
            "latency",
            "choppy",
            "webrtc",
            "call",
        ),
        "account_auth": ("login", "password", "token", "api key", "2fa", "locked", "access"),
    }

    def initial_stage(self) -> str:
        return SupportStage.GREETING.value

    def opening_prompt(self) -> str:
        return (
            "Hello, you've reached Voice Platform Support. How can I help you today?"
        )

    def _classify_issue(self, utterance: str) -> str:
        lowered = utterance.lower()
        for category, keywords in self._CATEGORY_KEYWORDS.items():
            if any(kw in lowered for kw in keywords):
                return category
        return "general"

    def next_directive(
        self,
        state: DialogueState,
        user_utterance: str,
        *,
        is_barge_in: bool = False,
        interrupted_text: str | None = None,
    ) -> DialogueDirective:
        previous_stage = state.stage
        prefix = "Got it, thanks for jumping in. " if is_barge_in else ""

        if previous_stage == SupportStage.GREETING:
            category = self._classify_issue(user_utterance)
            state.metadata["issue_category"] = category
            state.stage = SupportStage.ISSUE_TRIAGE.value
            triage_prompts = {
                "billing": (
                    "I can help with your billing question. Could you share the approximate "
                    "invoice date or whether this is for an unexpected charge or plan change?"
                ),
                "audio_connectivity": (
                    "Sorry to hear about the audio connectivity trouble. Are you seeing packet "
                    "loss or disconnects across all rooms, or only on a specific region or browser?"
                ),
                "account_auth": (
                    "I'll help get your account access sorted out. Are you seeing an invalid "
                    "API key error or a workspace login lock?"
                ),
                "general": (
                    "I'd be happy to help with that. Could you share any error message or "
                    "timestamp from when the issue started?"
                ),
            }
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction=(
                    f"Issue triaged as '{category}'. Gather one concise clarifying detail."
                ),
                suggested_response=f"{prefix}{triage_prompts[category]}",
                is_barge_in_recovery=is_barge_in,
                follow_up_reason=f"triage_{category}",
            )

        if previous_stage == SupportStage.ISSUE_TRIAGE:
            category = state.metadata.get("issue_category", "general")
            state.stage = SupportStage.TROUBLESHOOTING.value
            remediation_prompts = {
                "billing": (
                    "Thanks for confirming. I've flagged the duplicate invoice for automated "
                    "credit review and refreshed your billing webhook status. Could you check "
                    "if your billing portal now shows the pending credit?"
                ),
                "audio_connectivity": (
                    "That points to a stale TURN relay route. Try reconnecting with ICE restart "
                    "enabled or switching to the nearest regional edge—let me know if audio "
                    "stabilizes right away."
                ),
                "account_auth": (
                    "Please rotate the workspace token in Settings -> API Keys and retry with "
                    "the new key prefix. Let me know once you've tested a quick health check."
                ),
                "general": (
                    "Let's run a quick check: restart the worker with debug logging enabled and "
                    "verify the room health endpoint returns 200 OK. Did that clear the error?"
                ),
            }
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction="Provide one actionable troubleshooting step.",
                suggested_response=f"{prefix}{remediation_prompts[category]}",
                is_barge_in_recovery=is_barge_in,
                follow_up_reason=f"troubleshoot_{category}",
            )

        if previous_stage == SupportStage.TROUBLESHOOTING:
            if is_barge_in:
                category = state.metadata.get("issue_category", "general")
                return DialogueDirective(
                    stage=state.stage,
                    previous_stage=previous_stage,
                    system_instruction=(
                        "Acknowledge the caller's added detail during troubleshooting and "
                        "reconfirm the concrete remediation step."
                    ),
                    suggested_response=(
                        f"{prefix}Thanks for that extra context. Please go ahead and test "
                        "the ICE restart and regional edge switch on those browsers, and "
                        "let me know if audio stabilizes."
                    ),
                    is_barge_in_recovery=True,
                    follow_up_reason=f"troubleshoot_barge_in_{category}",
                )
            lowered = user_utterance.lower()
            resolved_signals = ("works", "fixed", "resolved", "yes", "great", "stabilized", "good")
            if any(sig in lowered for sig in resolved_signals):
                state.metadata["resolved"] = True
                state.stage = SupportStage.RESOLUTION_CONFIRM.value
                return DialogueDirective(
                    stage=state.stage,
                    previous_stage=previous_stage,
                    system_instruction="Confirm resolution and ask if anything else is needed.",
                    suggested_response=(
                        f"{prefix}Glad to hear that fixed it! Is there anything else I can "
                        "assist you with before we wrap up?"
                    ),
                    is_barge_in_recovery=is_barge_in,
                    follow_up_reason="confirm_resolution",
                )

            state.metadata["resolved"] = False
            state.stage = SupportStage.RESOLUTION_CONFIRM.value
            return DialogueDirective(
                stage=state.stage,
                previous_stage=previous_stage,
                system_instruction="Prepare clean escalation to Tier-2 support with context.",
                suggested_response=(
                    f"{prefix}Since that didn't clear it immediately, I'm attaching your "
                    "session diagnostics to a priority Tier-2 ticket. Would you like updates "
                    "sent to your account email?"
                ),
                is_barge_in_recovery=is_barge_in,
                follow_up_reason="prepare_escalation",
            )

        state.stage = SupportStage.COMPLETED.value
        resolved = bool(state.metadata.get("resolved", False))
        closing = (
            "Awesome—thanks for calling Voice Platform Support, and have a great day!"
            if resolved
            else "Your priority escalation ticket is logged and an engineer will follow up "
            "shortly. Thanks for reaching out!"
        )
        return DialogueDirective(
            stage=state.stage,
            previous_stage=previous_stage,
            system_instruction="Close the support call politely.",
            suggested_response=f"{prefix}{closing}",
            should_end_session=True,
            is_barge_in_recovery=is_barge_in,
            follow_up_reason="complete_support",
        )

    def evaluate(self, state: DialogueState) -> EvaluationReport:
        user_turns = state.all_user_turns()
        category = state.metadata.get("issue_category", "unknown")
        resolved = bool(state.metadata.get("resolved", False))
        completed = state.stage == SupportStage.COMPLETED.value

        triage_score = 4.5 if category != "unknown" else 1.5
        troubleshoot_score = 4.5 if len(user_turns) >= 2 else 2.0
        resolution_score = 4.8 if resolved else (3.5 if completed else 2.0)

        criteria = [
            RubricCriterion(
                name="Issue Identification",
                score=triage_score,
                evidence=[f"category={category}"],
                notes="Classified caller issue cleanly during triage.",
            ),
            RubricCriterion(
                name="Troubleshooting Execution",
                score=troubleshoot_score,
                evidence=[f"user_turns={len(user_turns)}"],
                notes="Delivered targeted remediation steps.",
            ),
            RubricCriterion(
                name="Resolution & Handoff Clarity",
                score=resolution_score,
                evidence=[f"resolved={resolved}", f"completed={completed}"],
                notes=(
                    "Issue resolved during call."
                    if resolved
                    else "Escalated cleanly with diagnostics."
                ),
            ),
        ]

        overall = round((sum(c.score for c in criteria) / (len(criteria) * 5.0)) * 100.0, 1)
        recommendation: Recommendation = "resolved" if resolved else "escalated"

        return EvaluationReport(
            session_id=state.session_id,
            workflow=self.workflow_kind,
            completed=completed,
            overall_score=overall,
            recommendation=recommendation,
            criteria=criteria,
            strengths=[c.name for c in criteria if c.score >= 4.0],
            areas_for_improvement=[c.name for c in criteria if c.score < 3.5],
            barge_in_recoveries=state.barge_in_count,
            total_user_turns=len(user_turns),
        )


def build_workflow(workflow: WorkflowKind) -> DialogueWorkflow:
    """Instantiate a built-in dialogue workflow by name."""
    if workflow == "technical_interview":
        return TechnicalInterviewWorkflow()
    if workflow == "customer_support":
        return CustomerSupportWorkflow()
    raise ValueError(f"Unsupported workflow: {workflow}")


class DialogueManager:
    """Stateful orchestrator managing stage transitions, history, barge-ins, and evaluation."""

    def __init__(
        self,
        session_id: str,
        workflow: DialogueWorkflow | WorkflowKind = "technical_interview",
    ) -> None:
        self.workflow: DialogueWorkflow = (
            build_workflow(workflow) if isinstance(workflow, str) else workflow
        )
        self.state = DialogueState(
            session_id=session_id,
            workflow=self.workflow.workflow_kind,
            stage=self.workflow.initial_stage(),
        )

    def opening_prompt(self) -> str:
        prompt = self.workflow.opening_prompt()
        self.record_assistant_turn(prompt)
        return prompt

    def record_assistant_turn(self, text: str, *, interrupted: bool = False) -> DialogueTurn:
        turn = DialogueTurn(
            turn_index=self.state.total_turns,
            speaker="assistant",
            stage=self.state.stage,
            text=text.strip(),
            interrupted=interrupted,
        )
        self.state.history.append(turn)
        self.state.total_turns += 1
        return turn

    def process_user_turn(
        self,
        user_utterance: str,
        *,
        interrupted_assistant_text: str | None = None,
    ) -> DialogueDirective:
        """Record user speech (including optional barge-in context) and return next directive."""
        cleaned = user_utterance.strip()
        is_barge_in = interrupted_assistant_text is not None

        if is_barge_in:
            self.state.barge_in_count += 1
            self.state.last_interrupted_text = interrupted_assistant_text
            if interrupted_assistant_text:
                self.record_assistant_turn(interrupted_assistant_text, interrupted=True)

        current_stage = self.state.stage
        user_turn = DialogueTurn(
            turn_index=self.state.total_turns,
            speaker="user",
            stage=current_stage,
            text=cleaned,
            interrupted=False,
        )
        self.state.history.append(user_turn)
        self.state.total_turns += 1
        # A barge-in clarification augments the current stage without burning a stage slot
        if not is_barge_in:
            self.state.stage_turns[current_stage] = (
                self.state.stage_turns.get(current_stage, 0) + 1
            )

        return self.workflow.next_directive(
            self.state,
            cleaned,
            is_barge_in=is_barge_in,
            interrupted_text=interrupted_assistant_text,
        )

    def generate_report(self) -> EvaluationReport:
        """Evaluate the conversation and return a structured rubric report."""
        return self.workflow.evaluate(self.state)
