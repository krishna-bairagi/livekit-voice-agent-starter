"""Tests for turn-level latency metrics and P50/P90 session telemetry aggregation."""

from __future__ import annotations

import pytest

from voice_agent.telemetry import SessionTelemetry, TurnMetrics, compute_percentile


def test_compute_percentile_interpolates_accurately() -> None:
    samples = [100.0, 200.0, 300.0, 400.0, 500.0]
    assert compute_percentile(samples, 50.0) == 300.0
    assert compute_percentile(samples, 90.0) == 460.0
    assert compute_percentile(samples, 0.0) == 100.0
    assert compute_percentile(samples, 100.0) == 500.0
    assert compute_percentile([], 50.0) == 0.0

    with pytest.raises(ValueError, match="percentile"):
        compute_percentile(samples, 105.0)


def test_turn_metrics_auto_computes_e2e_latency() -> None:
    metrics = TurnMetrics(
        turn_index=1,
        stage="TECHNICAL_QA",
        vad_end_ms=300.0,
        stt_final_ms=120.5,
        llm_ttft_ms=210.25,
        tts_ttfb_ms=140.25,
    )
    assert metrics.e2e_latency_ms == 771.0


def test_session_telemetry_aggregates_p50_p90_and_sla_violations() -> None:
    telemetry = SessionTelemetry(session_id="sess-latency", e2e_budget_ms=900.0)
    latencies = [
        (300.0, 100.0, 150.0, 100.0),  # 650
        (300.0, 110.0, 180.0, 110.0),  # 700
        (300.0, 120.0, 200.0, 130.0),  # 750
        (300.0, 150.0, 250.0, 150.0),  # 850
        (300.0, 200.0, 400.0, 250.0),  # 1150 -> SLA violation
    ]
    for idx, (vad, stt, llm, tts) in enumerate(latencies):
        telemetry.record(
            TurnMetrics(
                turn_index=idx,
                stage="TECHNICAL_QA",
                vad_end_ms=vad,
                stt_final_ms=stt,
                llm_ttft_ms=llm,
                tts_ttfb_ms=tts,
                barge_in_count=1 if idx == 2 else 0,
                was_interrupted=(idx == 2),
            )
        )
    telemetry.record_barge_in(turn_index=3)

    summary = telemetry.summary()
    assert summary.total_turns == 5
    assert summary.total_barge_ins == 2
    assert summary.interrupted_turns == 2
    assert summary.budget_violations == 1
    assert summary.e2e_latency.mean_ms == 820.0
    assert summary.e2e_latency.p50_ms == 750.0
    assert summary.e2e_latency.p90_ms == 1030.0

    report_text = telemetry.format_report()
    assert "sess-latency" in report_text
    assert "End-to-End" in report_text
    assert "Violations: 1" in report_text


def test_turn_timer_emits_valid_metrics() -> None:
    telemetry = SessionTelemetry(session_id="sess-timer")
    timer = telemetry.start_turn(turn_index=0, stage="GREETING")
    timer.mark_vad_end(250.0)
    timer.mark_stt_final(90.0)
    timer.mark_llm_first_token(140.0)
    timer.mark_tts_first_byte(80.0)
    metrics = timer.build_metrics(user_chars=42, assistant_chars=96)
    assert metrics.e2e_latency_ms == 560.0
    assert metrics.user_chars == 42
    assert metrics.assistant_chars == 96
