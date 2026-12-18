"""Tests for LiveKitVoiceWorker integration and CLI subcommands."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import SecretStr

from voice_agent.cli import main as cli_main
from voice_agent.config import AgentSettings, LiveKitConfig
from voice_agent.worker import LIVEKIT_AVAILABLE, LiveKitVoiceWorker


@dataclass
class _DummyLocalParticipant:
    published: list[bytes] = field(default_factory=list)

    async def publish_data(self, payload: bytes, *, reliable: bool = True) -> None:
        assert reliable is True
        self.published.append(payload)


@dataclass
class _DummyRoom:
    name: str = "interview-room-42"
    local_participant: _DummyLocalParticipant = field(default_factory=_DummyLocalParticipant)


@dataclass
class _DummyJobContext:
    room: _DummyRoom = field(default_factory=_DummyRoom)
    connected: bool = False

    async def connect(self) -> None:
        self.connected = True


def test_worker_build_spec_and_dry_run() -> None:
    settings = AgentSettings.offline_defaults(workflow="technical_interview")
    worker = LiveKitVoiceWorker(settings)
    spec = worker.run(dry_run=True)

    assert spec["agent_name"] == settings.livekit.agent_name
    assert spec["workflow"] == "technical_interview"
    assert spec["plugins"]["stt"]["provider"] == "mock"
    assert spec["policy"]["allow_barge_in"] is True


def test_worker_run_without_credentials_raises() -> None:
    settings = AgentSettings.offline_defaults()
    worker = LiveKitVoiceWorker(settings)
    with pytest.raises(ValueError, match="LIVEKIT_API_KEY"):
        worker.run(dry_run=False)


def test_worker_run_without_sdk_gives_clear_install_hint() -> None:
    if LIVEKIT_AVAILABLE:
        pytest.skip("livekit-agents is installed in this environment")
    settings = AgentSettings.offline_defaults()
    settings.livekit = LiveKitConfig(
        url="wss://demo.livekit.cloud",
        api_key=SecretStr("key"),
        api_secret=SecretStr("secret"),
    )
    worker = LiveKitVoiceWorker(settings)
    with pytest.raises(RuntimeError, match="livekit-voice-agent-starter\\[livekit\\]"):
        worker.run(dry_run=False)


@pytest.mark.asyncio
async def test_worker_entrypoint_publishes_session_artifacts() -> None:
    settings = AgentSettings.offline_defaults(workflow="customer_support")
    worker = LiveKitVoiceWorker(settings)
    ctx = _DummyJobContext()

    payload: dict[str, Any] = await worker.entrypoint(ctx)
    assert ctx.connected is True
    assert payload["type"] == "voice_agent.session_summary"
    assert payload["session_id"] == "lk-interview-room-42"
    assert len(ctx.room.local_participant.published) == 1

    decoded = json.loads(ctx.room.local_participant.published[0].decode("utf-8"))
    assert decoded["evaluation"]["workflow"] == "customer_support"
    assert decoded["telemetry"]["total_turns"] >= 1


def test_cli_simulate_json_output_and_check_config(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["simulate", "--workflow", "technical_interview", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["workflow"] == "technical_interview"
    assert data["evaluation"]["completed"] is True
    assert data["telemetry"]["total_turns"] >= 5

    exit_code_cfg = cli_main(["check-config"])
    assert exit_code_cfg == 0
    cfg_data = json.loads(capsys.readouterr().out)
    assert "stt" in cfg_data
    assert "policy" in cfg_data

    exit_code_worker = cli_main(["worker", "--dry-run"])
    assert exit_code_worker == 0
    worker_spec = json.loads(capsys.readouterr().out)
    assert "plugins" in worker_spec
