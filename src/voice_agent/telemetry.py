"""Real-time turn-level voice latency telemetry and P50/P90 session aggregation."""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime

from pydantic import BaseModel, Field, model_validator


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile (0..100) without external dependencies."""
    if not values:
        return 0.0
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be between 0 and 100, got {percentile}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return round(ordered[lower_idx], 3)
    fraction = rank - lower_idx
    interpolated = ordered[lower_idx] + (ordered[upper_idx] - ordered[lower_idx]) * fraction
    return round(interpolated, 3)


class TurnMetrics(BaseModel):
    """Latency breakdown for a single conversational voice turn."""

    turn_index: int = Field(ge=0)
    stage: str = Field(default="unknown")
    vad_end_ms: float = Field(ge=0.0, description="VAD speech-end endpointing delay in ms.")
    stt_final_ms: float = Field(ge=0.0, description="ASR final transcript latency in ms.")
    llm_ttft_ms: float = Field(ge=0.0, description="LLM time-to-first-token in ms.")
    tts_ttfb_ms: float = Field(ge=0.0, description="TTS time-to-first-audio-byte in ms.")
    e2e_latency_ms: float | None = Field(
        default=None,
        ge=0.0,
        description="Total speech-end to first-audio-byte latency in ms.",
    )
    barge_in_count: int = Field(default=0, ge=0)
    was_interrupted: bool = False
    user_chars: int = Field(default=0, ge=0)
    assistant_chars: int = Field(default=0, ge=0)
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def populate_e2e_latency(self) -> TurnMetrics:
        if self.e2e_latency_ms is None:
            self.e2e_latency_ms = round(
                self.vad_end_ms + self.stt_final_ms + self.llm_ttft_ms + self.tts_ttfb_ms,
                3,
            )
        else:
            self.e2e_latency_ms = round(self.e2e_latency_ms, 3)
        return self


class LatencySummary(BaseModel):
    """Aggregate distribution statistics for a latency series."""

    count: int = Field(ge=0)
    mean_ms: float = Field(ge=0.0)
    p50_ms: float = Field(ge=0.0)
    p90_ms: float = Field(ge=0.0)
    min_ms: float = Field(ge=0.0)
    max_ms: float = Field(ge=0.0)

    @classmethod
    def from_samples(cls, samples: list[float]) -> LatencySummary:
        if not samples:
            return cls(count=0, mean_ms=0.0, p50_ms=0.0, p90_ms=0.0, min_ms=0.0, max_ms=0.0)
        return cls(
            count=len(samples),
            mean_ms=round(sum(samples) / len(samples), 3),
            p50_ms=compute_percentile(samples, 50.0),
            p90_ms=compute_percentile(samples, 90.0),
            min_ms=round(min(samples), 3),
            max_ms=round(max(samples), 3),
        )


class SessionSummary(BaseModel):
    """Aggregated telemetry across all turns in a voice session."""

    session_id: str
    total_turns: int
    total_barge_ins: int
    interrupted_turns: int
    e2e_budget_ms: float
    budget_violations: int
    vad_end: LatencySummary
    stt_final: LatencySummary
    llm_ttft: LatencySummary
    tts_ttfb: LatencySummary
    e2e_latency: LatencySummary


class TurnTimer:
    """Monotonic per-turn stopwatch for measuring real-time voice stage latencies."""

    def __init__(self, turn_index: int, stage: str) -> None:
        self.turn_index = turn_index
        self.stage = stage
        self._start = time.perf_counter()
        self._vad_end_ms: float = 0.0
        self._stt_final_ms: float = 0.0
        self._llm_ttft_ms: float = 0.0
        self._tts_ttfb_ms: float = 0.0
        self._last_mark = self._start

    def mark_vad_end(self, explicit_ms: float | None = None) -> float:
        now = time.perf_counter()
        self._vad_end_ms = (
            round(explicit_ms, 3)
            if explicit_ms is not None
            else round((now - self._last_mark) * 1000.0, 3)
        )
        self._last_mark = now
        return self._vad_end_ms

    def mark_stt_final(self, explicit_ms: float | None = None) -> float:
        now = time.perf_counter()
        self._stt_final_ms = (
            round(explicit_ms, 3)
            if explicit_ms is not None
            else round((now - self._last_mark) * 1000.0, 3)
        )
        self._last_mark = now
        return self._stt_final_ms

    def mark_llm_first_token(self, explicit_ms: float | None = None) -> float:
        now = time.perf_counter()
        self._llm_ttft_ms = (
            round(explicit_ms, 3)
            if explicit_ms is not None
            else round((now - self._last_mark) * 1000.0, 3)
        )
        self._last_mark = now
        return self._llm_ttft_ms

    def mark_tts_first_byte(self, explicit_ms: float | None = None) -> float:
        now = time.perf_counter()
        self._tts_ttfb_ms = (
            round(explicit_ms, 3)
            if explicit_ms is not None
            else round((now - self._last_mark) * 1000.0, 3)
        )
        self._last_mark = now
        return self._tts_ttfb_ms

    def build_metrics(
        self,
        *,
        barge_in_count: int = 0,
        was_interrupted: bool = False,
        user_chars: int = 0,
        assistant_chars: int = 0,
        explicit_e2e_ms: float | None = None,
    ) -> TurnMetrics:
        return TurnMetrics(
            turn_index=self.turn_index,
            stage=self.stage,
            vad_end_ms=self._vad_end_ms,
            stt_final_ms=self._stt_final_ms,
            llm_ttft_ms=self._llm_ttft_ms,
            tts_ttfb_ms=self._tts_ttfb_ms,
            e2e_latency_ms=explicit_e2e_ms,
            barge_in_count=barge_in_count,
            was_interrupted=was_interrupted,
            user_chars=user_chars,
            assistant_chars=assistant_chars,
        )


class SessionTelemetry:
    """Collects turn-level voice metrics and computes P50/P90/mean session summaries."""

    def __init__(self, session_id: str, e2e_budget_ms: float = 1200.0) -> None:
        self.session_id = session_id
        self.e2e_budget_ms = e2e_budget_ms
        self._turns: list[TurnMetrics] = []
        self._unattached_barge_ins: int = 0

    @property
    def turns(self) -> list[TurnMetrics]:
        return list(self._turns)

    def start_turn(self, turn_index: int, stage: str) -> TurnTimer:
        return TurnTimer(turn_index=turn_index, stage=stage)

    def record(self, metrics: TurnMetrics) -> TurnMetrics:
        self._turns.append(metrics)
        return metrics

    def record_barge_in(self, turn_index: int | None = None) -> None:
        """Increment barge-in counter on a specific turn or at session level."""
        if turn_index is not None:
            for turn in reversed(self._turns):
                if turn.turn_index == turn_index:
                    turn.barge_in_count += 1
                    turn.was_interrupted = True
                    return
        self._unattached_barge_ins += 1

    def summary(self) -> SessionSummary:
        vad_samples = [t.vad_end_ms for t in self._turns]
        stt_samples = [t.stt_final_ms for t in self._turns]
        llm_samples = [t.llm_ttft_ms for t in self._turns]
        tts_samples = [t.tts_ttfb_ms for t in self._turns]
        e2e_samples = [t.e2e_latency_ms or 0.0 for t in self._turns]

        total_barge_ins = sum(t.barge_in_count for t in self._turns) + self._unattached_barge_ins
        interrupted_turns = sum(1 for t in self._turns if t.was_interrupted)
        budget_violations = sum(1 for latency in e2e_samples if latency > self.e2e_budget_ms)

        return SessionSummary(
            session_id=self.session_id,
            total_turns=len(self._turns),
            total_barge_ins=total_barge_ins,
            interrupted_turns=interrupted_turns,
            e2e_budget_ms=self.e2e_budget_ms,
            budget_violations=budget_violations,
            vad_end=LatencySummary.from_samples(vad_samples),
            stt_final=LatencySummary.from_samples(stt_samples),
            llm_ttft=LatencySummary.from_samples(llm_samples),
            tts_ttfb=LatencySummary.from_samples(tts_samples),
            e2e_latency=LatencySummary.from_samples(e2e_samples),
        )

    def format_report(self) -> str:
        """Format a human-readable latency summary table for CLI and logs."""
        stats = self.summary()
        rows = [
            ("VAD Endpointing", stats.vad_end),
            ("STT Final", stats.stt_final),
            ("LLM TTFT", stats.llm_ttft),
            ("TTS TTFB", stats.tts_ttfb),
            ("End-to-End", stats.e2e_latency),
        ]
        lines = [
            f"Session Telemetry [{stats.session_id}]",
            f"Turns: {stats.total_turns} | Barge-ins: {stats.total_barge_ins} "
            f"| SLA Budget: {stats.e2e_budget_ms:.0f} ms "
            f"| Violations: {stats.budget_violations}",
            "-" * 68,
            f"{'Metric':<18} {'Mean (ms)':>10} {'P50 (ms)':>10} {'P90 (ms)':>10} {'Max (ms)':>10}",
            "-" * 68,
        ]
        for label, item in rows:
            lines.append(
                f"{label:<18} {item.mean_ms:>10.2f} {item.p50_ms:>10.2f} "
                f"{item.p90_ms:>10.2f} {item.max_ms:>10.2f}"
            )
        lines.append("-" * 68)
        return "\n".join(lines)
