# LiveKit Voice Agent Starter

[![CI](https://github.com/krishna-bairagi/livekit-voice-agent-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/livekit-voice-agent-starter/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, production-grade starter for **real-time Voice AI agents (`ASR -> LLM -> TTS`)** built around **LiveKit WebRTC**, structured multi-turn dialogue state machines, mid-stream barge-in cancellation, rubric evaluation, and turn-level latency telemetry (`VAD -> STT -> LLM TTFT -> TTS TTFB -> E2E`).

Run full multi-turn simulated voice conversations locally with **zero API keys**, then plug in **LiveKit Cloud + Deepgram/Whisper + Gemini/OpenAI + ElevenLabs/Cartesia** for production WebRTC deployments.

---

## Real-Time Voice Pipeline Architecture

```mermaid
flowchart LR
    User["Caller Audio (WebRTC / Mic)"] --> VAD["Silero VAD\n(Endpointing & Speech Onset)"]
    VAD -->|"Audio Frames"| ASR["Streaming ASR\n(Deepgram Nova / Whisper / Mock)"]
    VAD -.->|"Speech Onset While Speaking\n(Barge-In Trigger)"| Cancel["Async Task Cancellation\n(Abort LLM + TTS Stream)"]
    ASR -->|"Final Transcript"| DM["Dialogue State Machine\n(Multi-Stage Flow + Barge-In Recovery)"]
    Cancel -.->|"Partial Spoken Prefix"| DM
    DM -->|"Stage Directive & Context"| LLM["Streaming LLM\n(Gemini / OpenAI / Rule-Based)"]
    LLM -->|"Incremental Text Chunks"| TTS["Streaming TTS\n(ElevenLabs / Cartesia / Mock)"]
    TTS -->|"Audio Frames (24 kHz)"| Out["LiveKit Room Audio Track"]

    VAD -.->|"vad_end_ms"| Tel["SessionTelemetry\n(P50 / P90 / SLA Budget)"]
    ASR -.->|"stt_final_ms"| Tel
    LLM -.->|"llm_ttft_ms"| Tel
    TTS -.->|"tts_ttfb_ms"| Tel
    DM -->|"Session Complete"| Eval["Structured EvaluationReport\n(Rubric Scoring)"]
```

---

## Key Capabilities

- **Modular Provider Abstractions (`src/voice_agent/pipeline.py`)**: Clean `ASRProvider`, `LLMProvider`, and `TTSProvider` protocols with offline mocks (`MockASR`, `RuleBasedLLM`, `MockTTS`) and production adapters (`DeepgramASRAdapter`, `WhisperASRAdapter`, `GeminiLLMAdapter`, `OpenAILLMAdapter`, `ElevenLabsTTSAdapter`, `CartesiaTTSAdapter`).
- **Typed Pydantic v2 Configuration (`src/voice_agent/config.py`)**: Validated `STTConfig`, `LLMConfig`, `TTSConfig`, `LiveKitConfig`, `VADConfig`, and `SessionPolicy` (barge-in thresholds, timeouts, and E2E latency SLA budgets) with `SecretStr` redaction.
- **Structured Multi-Stage Dialogue Engine (`src/voice_agent/dialogue.py`)**:
  - **Technical Screening Interview**: `GREETING -> TECHNICAL_QA -> BEHAVIORAL_QA -> WRAP_UP -> COMPLETED` with dynamic follow-up probing, barge-in acknowledgement, and 4-dimension rubric scoring (`EvaluationReport`).
  - **Customer Support Triage**: `GREETING -> ISSUE_TRIAGE -> TROUBLESHOOTING -> RESOLUTION_CONFIRM -> COMPLETED` with issue classification, guided remediation, and escalation handoff.
- **Real-Time Latency Telemetry (`src/voice_agent/telemetry.py`)**: Tracks `vad_end_ms`, `stt_final_ms`, `llm_ttft_ms`, `tts_ttfb_ms`, `e2e_latency_ms`, and `barge_in_count` per turn, and computes session-wide **Mean / P50 / P90 / Max** latencies plus SLA budget violation counts.
- **True Async Barge-In Cancellation**: Cancels in-flight streaming LLM/TTS tasks mid-generation, captures the spoken prefix, and hands recovery context straight into `DialogueManager`.
- **LiveKit Agents Worker (`src/voice_agent/worker.py`)**: Bridges LiveKit `JobContext` / `AgentSession` to `VoicePipeline` and publishes post-call evaluation + telemetry JSON over the LiveKit data channel.

---

## Project Structure

```text
livekit-voice-agent-starter/
├── src/voice_agent/
│   ├── config.py       # Pydantic v2 provider, LiveKit, VAD, and barge-in policy settings
│   ├── telemetry.py    # TurnMetrics, TurnTimer, SessionTelemetry (P50/P90/mean)
│   ├── dialogue.py     # Multi-stage workflows, dynamic follow-ups, rubric evaluation
│   ├── pipeline.py     # Streaming ASR -> LLM -> TTS pipeline + async barge-in cancellation
│   ├── worker.py       # LiveKit Agents worker adapter & data-channel artifact publishing
│   └── cli.py          # Local voice simulator, config validator, and worker CLI
├── examples/
│   └── simulate_interview.py
├── tests/              # Comprehensive unit & async integration test suite
├── Dockerfile
├── pyproject.toml
└── .env.example
```

---

## Quickstart (Zero API Keys)

```bash
git clone https://github.com/krishna-bairagi/livekit-voice-agent-starter.git
cd livekit-voice-agent-starter

# Create virtual environment with uv (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run a full simulated technical screening interview (with mid-stream barge-in!)
.venv/bin/voice-agent simulate --workflow technical_interview

# Or simulate the customer support flow with machine-readable JSON output
.venv/bin/voice-agent simulate --workflow customer_support --json

# Or talk turn-by-turn interactively in your terminal (use '/barge <text>' to interrupt)
.venv/bin/voice-agent simulate --interactive

# Or run the standalone Python example
.venv/bin/python examples/simulate_interview.py
```

---

## LiveKit Production Deployment

1. **Install optional LiveKit runtime plugins**:
   ```bash
   uv pip install --python .venv/bin/python -e ".[livekit]"
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Fill in LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET,
   # DEEPGRAM_API_KEY, GEMINI_API_KEY (or OPENAI_API_KEY), and ELEVENLABS_API_KEY
   ```

3. **Verify configuration (secrets automatically masked)**:
   ```bash
   .venv/bin/voice-agent check-config
   .venv/bin/voice-agent worker --dry-run
   ```

4. **Start the LiveKit Voice Worker**:
   ```bash
   .venv/bin/voice-agent worker
   ```

5. **Docker build & run**:
   ```bash
   docker build --build-arg INSTALL_LIVEKIT=true -t livekit-voice-agent .
   docker run --rm --env-file .env livekit-voice-agent
   ```

---

## Running Tests & Linting

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests examples
```

---

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).
