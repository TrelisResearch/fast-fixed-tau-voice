"""Common WebSocket voice-agent adapter protocol, resampler, interruption detector, and cost accounting."""

from __future__ import annotations

import base64
import json
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fast_fixed_tau_voice.speech.audio_utils import INPUT_RATE, OUTPUT_RATE, level_dbfs

SPEECH_DBFS = -40.0
STOP_S = 0.4
STOPS_WITHIN_S = 3.0


class Rejected(RuntimeError):
    """The endpoint permanently rejected the session configuration or credentials."""


@dataclass(frozen=True)
class AgentEndpoint:
    name: str
    url: str
    label: str
    voice: str | None = None
    concurrency: int = 8
    handshake_stagger_s: float = 0.0
    settings: Mapping[str, Any] = field(default_factory=dict)


AgentOpener = Callable[[AgentEndpoint], AbstractAsyncContextManager[Any]]


@asynccontextmanager
async def connect_ws(url: str, **options: Any) -> AsyncIterator[Any]:
    import websockets

    try:
        async with websockets.connect(url, max_size=None, **options) as ws:
            yield ws
    except websockets.WebSocketException as exc:
        raise ConnectionError(f"{type(exc).__name__}: {exc}") from exc


class Upsampler:
    """Polyphase 16 kHz -> 24 kHz frame-by-frame upsampler (Kaiser-windowed sinc)."""

    TAPS = 97

    def __init__(self) -> None:
        at = np.arange(self.TAPS) - self.TAPS // 2
        kernel = np.sinc(at * 2 * 7600 / (3 * INPUT_RATE)) * np.kaiser(self.TAPS, 6.0)
        self.kernel = 3 * kernel / kernel.sum()
        self.tail = np.zeros(self.TAPS - 1)

    def __call__(self, frame: bytes) -> bytes:
        samples = np.frombuffer(frame, dtype=np.int16)
        spread = np.zeros(3 * samples.size)
        spread[::3] = samples
        line = np.concatenate([self.tail, spread])
        self.tail = line[-(self.TAPS - 1) :]
        out = np.convolve(line, self.kernel, "valid")[::2]
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()


class StopFinder:
    """Detects acoustic barge-ins for full-duplex endpoints that do not emit explicit pause events."""

    def __init__(self) -> None:
        self.caller_at = self.caller_began = -1e9
        self.agent_at = -1e9
        self.over_agent = False

    def caller(self, frame: bytes, now: float) -> None:
        if level_dbfs(frame) > SPEECH_DBFS:
            if now - self.caller_at > STOP_S:
                self.caller_began, self.over_agent = now, now - self.agent_at < STOP_S
            self.caller_at = now

    def agent(self, audio_b64: str, played_from: float, now: float) -> list[dict[str, Any]]:
        if level_dbfs(base64.b64decode(audio_b64)) > SPEECH_DBFS:
            self.agent_at = played_from
        if not self.over_agent or now - self.agent_at < STOP_S:
            return []
        self.over_agent = False
        if self.agent_at - self.caller_began < STOPS_WITHIN_S:
            return [{"type": "agent.speech.pause", "reason": "barge_in"}]
        return []


def parsed_json(arguments: Any) -> Any:
    try:
        return json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return arguments


def responses_tokens(usage: Mapping[str, Any] | None) -> dict[str, int] | None:
    if not usage:
        return None
    details = usage.get("input_tokens_details") or {}
    cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    tokens = {
        "input": max(0, int(usage.get("input_tokens", 0)) - int(cached) - int(written)),
        "cached": int(cached),
        "output": int(usage.get("output_tokens", 0)),
    }
    if written:
        tokens["cache_write"] = int(written)
    return tokens


class VendorSocket:
    """Translates a vendor's native live WebSocket events into the unified fast-fixed-tau-voice event bus.

    Unified protocol:
      Client -> Agent:
        - binary PCM int16 mono 16 kHz audio frames
        - JSON {"type": "session.start", "system_prompt": ..., "tools": [...], "voice_preset": ...}
        - JSON {"type": "tool.result", "call_id": ..., "content": ...}
      Agent -> Client:
        - JSON {"type": "session.ready"} (or {"type": "ready"})
        - JSON {"type": "agent.audio.delta", "audio": "<b64 pcm16 24kHz>", "speech": bool?}
        - JSON {"type": "agent.text.delta", "delta": "..."}
        - JSON {"type": "user.text.delta", "delta": "..."}
        - JSON {"type": "agent.speech.pause", "reason": "barge_in"}
        - JSON {"type": "agent.tool_call", "call_id": ..., "name": ..., "arguments": {...}}
        - JSON {"type": "error", "code": ..., "message": ...}
    """

    usd_per_minute: float = 0.0
    usd_per_million: Mapping[str, float] = {}
    unlogged: Sequence[str] = ()

    def __init__(self, ws: Any, key: str, settings: Mapping[str, Any]) -> None:
        self.ws = ws
        self.key = key
        self.settings = settings
        self.began = time.monotonic()
        self.session: dict[str, Any] = {}
        self.log: list[dict[str, Any]] = []
        self.played_to = 0.0
        self.unanswered: set[str] = set()
        self.calls_in_step = False
        self.step_closed = False
        self.tokens: Counter[str] = Counter()
        self.steps = 0
        self.steps_without_usage = 0

    async def start(self, event: Mapping[str, Any]) -> None:
        raise NotImplementedError

    async def hear(self, frame: bytes) -> None:
        raise NotImplementedError

    async def answer(self, call_id: str, result: Any) -> None:
        raise NotImplementedError

    async def go_on(self) -> None:
        return None

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        raise NotImplementedError

    def unwrap(self, event: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
        return str(event.get("type", "")), event

    def now(self) -> float:
        return time.monotonic() - self.began

    async def recv(self) -> str:
        return json.dumps({"type": "session.ready"})

    async def send(self, message: bytes | str) -> None:
        if isinstance(message, bytes):
            await self.hear(message)
            return
        event = json.loads(message)
        etype = event.get("type")
        if etype == "session.start":
            self.began = time.monotonic()
            await self.start(event)
        elif etype == "tool.result":
            await self.answer(event["call_id"], event["content"])
            self.unanswered.discard(event["call_id"])
            await self.carry_on()
        elif etype == "session.end":
            return
        else:
            raise ValueError(f"Unsupported unified event type: {etype}")

    async def opened(self, wanted: str) -> Mapping[str, Any]:
        kind, message = self.unwrap(json.loads(await self.ws.recv()))
        if kind == wanted:
            self.note(kind, message)
            return message
        error = message.get("error", {}) if isinstance(message.get("error"), dict) else {}
        name = str(error.get("type") or error.get("code") or kind)
        reason = f"{name}: {error.get('message') or message}".replace(self.key, "(key)")
        low = reason.lower()
        transient = any(tok in low for tok in ("overloaded", "not ready", "try again", "rate limit", "temporarily"))
        raise (Rejected if "invalid" in name.lower() and not transient else ConnectionError)(reason)

    async def carry_on(self) -> None:
        if self.step_closed and not self.unanswered:
            self.step_closed = False
            await self.go_on()

    async def __aiter__(self) -> AsyncIterator[str]:
        while True:
            raw = await self.ws.recv()
            kind, message = self.unwrap(json.loads(raw))
            if kind not in self.unlogged:
                self.note(kind, message)
            for mapped in self.take(kind, message, self.now()):
                yield json.dumps(mapped)
            await self.carry_on()

    def note(self, kind: str, message: Mapping[str, Any]) -> None:
        self.log.append({"at": round(self.now(), 3), "type": kind})

    def play(self, audio_b64: str, now: float) -> dict[str, Any]:
        self.played_to = max(self.played_to, now) + len(base64.b64decode(audio_b64)) / 2 / OUTPUT_RATE
        return {"type": "agent.audio.delta", "audio": audio_b64}

    def tool_call(self, call_id: str, name: str, arguments: Any) -> dict[str, Any]:
        self.unanswered.add(call_id)
        return {"type": "agent.tool_call", "call_id": call_id, "name": name, "arguments": parsed_json(arguments)}

    def count(self, tokens: Mapping[str, int] | None) -> None:
        self.steps += 1
        if tokens is None:
            self.steps_without_usage += 1
        else:
            self.tokens.update(tokens)

    def facts(self) -> dict[str, Any]:
        connected = self.now()
        return {
            **self.session,
            "connected_s": round(connected, 2),
            "steps": self.steps,
            "steps_without_usage": self.steps_without_usage,
            "tokens": dict(self.tokens),
            "session_usd": round(connected / 60.0 * self.usd_per_minute, 6),
            "tokens_usd": round(
                sum(n * self.usd_per_million.get(k, 0.0) for k, n in self.tokens.items()) / 1e6, 6
            ),
        }
