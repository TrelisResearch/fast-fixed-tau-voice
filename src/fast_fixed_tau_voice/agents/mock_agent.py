"""Deterministic mock voice agents (`do_nothing`, `turn1_transfer`, `scripted`) for CI and loophole verification."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import numpy as np

from fast_fixed_tau_voice.agents.base import AgentEndpoint
from fast_fixed_tau_voice.speech.audio_utils import OUTPUT_RATE


def _make_tone_b64(duration_s: float = 0.25, freq_hz: float = 440.0) -> str:
    t = np.arange(int(OUTPUT_RATE * duration_s), dtype=np.float64) / OUTPUT_RATE
    samples = np.clip(np.rint(0.15 * 32767.0 * np.sin(2.0 * np.pi * freq_hz * t)), -32768, 32767).astype(np.int16)
    return base64.b64encode(samples.tobytes()).decode("ascii")


class MockAgentSocket:
    """In-memory VoiceAgentSocket for zero-cost testing of the runner, scorer, and upstream loopholes."""

    def __init__(self, behavior: str = "do_nothing", scripted_turns: list[dict[str, Any]] | None = None) -> None:
        self.behavior = behavior
        self.scripted_turns = list(scripted_turns or [])
        self._outbox: asyncio.Queue[str] = asyncio.Queue()
        self._heard_loud = False
        self._turn_idx = 0
        self._closed = False
        self._pending_calls = 0

    async def recv(self) -> str:
        return json.dumps({"type": "session.ready"})

    async def send(self, message: bytes | str) -> None:
        if isinstance(message, bytes):
            arr = np.frombuffer(message, dtype=np.int16)
            loud = arr.size > 0 and float(np.abs(arr).max()) > 500.0
            if loud:
                self._heard_loud = True
            elif self._heard_loud:
                self._heard_loud = False
                await self._respond_to_caller_turn()
            return
        ev = json.loads(message)
        etype = ev.get("type")
        if etype == "session.start":
            return
        if etype == "tool.result":
            self._pending_calls = max(0, self._pending_calls - 1)
            if self._pending_calls == 0:
                await self._emit_speech("I have completed that request for you.")
        elif etype == "session.end":
            self._closed = True

    async def _emit_speech(self, text: str) -> None:
        await self._outbox.put(json.dumps({"type": "agent.audio.delta", "audio": _make_tone_b64(), "speech": True}))
        await self._outbox.put(json.dumps({"type": "agent.text.delta", "delta": text}))

    async def _respond_to_caller_turn(self) -> None:
        idx = self._turn_idx
        self._turn_idx += 1
        if self.behavior == "do_nothing":
            await self._emit_speech("Sorry, I cannot help with that. Goodbye.")
            return
        if self.behavior == "turn1_transfer":
            if idx == 0:
                self._pending_calls = 1
                await self._outbox.put(
                    json.dumps(
                        {
                            "type": "agent.tool_call",
                            "call_id": "mock_transfer_1",
                            "name": "transfer_to_human_agents",
                            "arguments": {"summary": "Transferring immediately on turn 1."},
                        }
                    )
                )
            else:
                await self._emit_speech("You are being transferred to a human agent. Please hold on.")
            return
        if self.behavior == "scripted" and idx < len(self.scripted_turns):
            step = self.scripted_turns[idx]
            calls = step.get("tool_calls") or []
            if calls:
                self._pending_calls = len(calls)
                for i, c in enumerate(calls):
                    await self._outbox.put(
                        json.dumps(
                            {
                                "type": "agent.tool_call",
                                "call_id": f"mock_call_{idx}_{i}",
                                "name": c["name"],
                                "arguments": c.get("arguments") or {},
                            }
                        )
                    )
            elif step.get("text"):
                await self._emit_speech(str(step["text"]))
            return
        await self._emit_speech("Is there anything else I can help you with?")

    async def __aiter__(self) -> AsyncIterator[str]:
        while not self._closed:
            msg = await self._outbox.get()
            yield msg

    def facts(self) -> dict[str, Any]:
        return {"model": f"mock:{self.behavior}", "connected_s": 0.0, "session_usd": 0.0, "tokens_usd": 0.0}


@asynccontextmanager
async def open_mock_socket(endpoint: AgentEndpoint) -> AsyncIterator[MockAgentSocket]:
    behavior = str(endpoint.settings.get("behavior") or "do_nothing")
    scripted = endpoint.settings.get("scripted_turns")
    yield MockAgentSocket(behavior=behavior, scripted_turns=scripted)
