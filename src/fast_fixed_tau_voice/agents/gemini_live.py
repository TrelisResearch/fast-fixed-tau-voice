"""Google Gemini Live (`gemini-live-1`) and Gemini Live Duplex (`gemini-live-duplex-1`) adapters."""

from __future__ import annotations

import base64
import json
import os
from collections import Counter
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fast_fixed_tau_voice.agents.base import (
    SPEECH_DBFS,
    AgentEndpoint,
    StopFinder,
    VendorSocket,
    connect_ws,
)
from fast_fixed_tau_voice.speech.audio_utils import INPUT_RATE, level_dbfs

GEMINI_LIVE_URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
_AUDIO_IN = {"input_stream": f"audio/pcm;rate={INPUT_RATE}"}

GEMINI_SYSTEMS: dict[str, dict[str, Any]] = {
    "gemini-live": {
        "model": "gemini-live-1",
        "thinking_level": "low",
        "audio_config": {**_AUDIO_IN, "vad_mode": "auto"},
    },
    "gemini-live-duplex": {
        "model": "gemini-live-duplex-1",
        "thinking_level": "medium",
        "audio_config": _AUDIO_IN,
    },
}


def _resolve_gemini_key() -> str:
    for name in ("GEMINI_DIRECT_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    try:
        from services.provider_keys import direct_api_key  # type: ignore[import-not-found]

        return str(direct_api_key("gemini")).strip()
    except Exception:
        pass
    raise RuntimeError("Missing Gemini API key. Set GEMINI_API_KEY or GEMINI_DIRECT_API_KEY.")


def _gemini_tokens(usage: Mapping[str, Any]) -> Counter[str]:
    used: Counter[str] = Counter(output_text=int(usage.get("total_thought_tokens", 0)))
    for part in usage.get("output_tokens_by_modality", []):
        used[f"output_{part['modality']}"] += int(part["tokens"])
    for part in usage.get("input_tokens_by_modality", []):
        used[f"input_{part['modality']}"] += int(part["tokens"])
    for part in usage.get("cached_tokens_by_modality", []):
        used[f"cached_{part['modality']}"] += int(part["tokens"])
        used[f"input_{part['modality']}"] = max(0, used[f"input_{part['modality']}"] - int(part["tokens"]))
    return used


class GeminiLiveSocket(VendorSocket):
    usd_per_minute = 0.0
    usd_per_million = {
        "input_text": 0.75,
        "input_audio": 3.0,
        "cached_text": 0.0375,
        "cached_audio": 0.15,
        "output_text": 4.5,
        "output_audio": 12.0,
    }
    unlogged = ("output.audio.append", "output.transcript.delta", "step.start", "step.delta", "step.stop")

    def __init__(self, ws: Any, key: str, settings: Mapping[str, Any] = GEMINI_SYSTEMS["gemini-live"]) -> None:
        super().__init__(ws, key, settings)
        self.names: dict[str, str] = {}
        self.caller_words: dict[str, str] = {}
        self.new_reply = False

    def unwrap(self, event: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
        return str(event.get("event_type", "")), event

    async def start(self, event: Mapping[str, Any]) -> None:
        voice = (
            {"speech_config": [{"voice": event["voice_preset"], "language": "en-US"}]}
            if event.get("voice_preset")
            else {}
        )
        tools_payload = [
            {"type": "function", **tool["function"]} if "function" in tool else tool
            for tool in (event.get("tools") or [])
        ]
        await self.ws.send(
            json.dumps(
                {
                    "event_type": "interaction.create",
                    "model": self.settings["model"],
                    "store": False,
                    "system_instruction": event["system_prompt"],
                    "tools": tools_payload,
                    "generation_config": {
                        "thinking_level": self.settings["thinking_level"],
                        **voice,
                        "audio_config": self.settings["audio_config"],
                    },
                }
            )
        )
        await self.opened("interaction.created")
        self.session = {"voice": event.get("voice_preset"), "model": self.settings["model"]}

    async def hear(self, frame: bytes) -> None:
        await self.ws.send(
            json.dumps({"event_type": "input.audio.append", "data": base64.b64encode(frame).decode("ascii")})
        )

    async def answer(self, call_id: str, result: Any) -> None:
        is_err = (isinstance(result, dict) and "error" in result) or (
            isinstance(result, str) and result.startswith("Error:")
        )
        payload = result if isinstance(result, dict) else {"result": result}
        await self.ws.send(
            json.dumps(
                {
                    "event_type": "function_result",
                    "call_id": call_id,
                    "name": self.names.get(call_id, ""),
                    "is_error": is_err,
                    "result": payload,
                },
                ensure_ascii=False,
                default=str,
            )
        )

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        if kind == "output.audio.append" and message.get("data"):
            return [self.play(message["data"], now)]
        if kind == "output.transcript.start":
            if message.get("source") == "user":
                self.caller_words[message["transcript_id"]] = ""
            else:
                self.new_reply = True
        elif kind == "output.transcript.delta" and message.get("transcription_type") != "interim" and message.get("text"):
            tid = message.get("transcript_id")
            if tid in self.caller_words:
                self.caller_words[tid] += message["text"]
                return []
            gap, self.new_reply = (" " if self.new_reply else ""), False
            return [{"type": "agent.text.delta", "delta": gap + message["text"]}]
        elif kind == "output.transcript.stop" and message.get("transcript_id") in self.caller_words:
            return [{"type": "user.text.delta", "delta": self.caller_words.pop(message["transcript_id"])}]
        elif kind == "output.interrupted":
            interrupted, self.played_to = now < self.played_to, min(self.played_to, now)
            return [{"type": "agent.speech.pause", "reason": "barge_in"}] if interrupted else []
        elif kind == "function_call":
            self.names[message["call_id"]] = message["name"]
            return [self.tool_call(message["call_id"], message["name"], message.get("arguments") or {})]
        elif kind == "interaction.status_update" and message.get("usage"):
            self.steps += 1
            self.tokens = _gemini_tokens(message["usage"])
        elif kind == "error":
            err = message.get("error", {}) if isinstance(message.get("error"), dict) else {}
            return [{"type": "error", "code": err.get("code"), "message": err.get("message")}]
        return []


class GeminiDuplexSocket(GeminiLiveSocket):
    usd_per_minute = 0.09
    usd_per_million = {"input_text": 1.5, "cached_text": 0.075, "output_text": 7.5}

    def __init__(self, ws: Any, key: str, settings: Mapping[str, Any] = GEMINI_SYSTEMS["gemini-live-duplex"]) -> None:
        super().__init__(ws, key, settings)
        self.stops = StopFinder()

    async def hear(self, frame: bytes) -> None:
        self.stops.caller(frame, self.now())
        await super().hear(frame)

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        if kind != "output.audio.append" or not message.get("data"):
            return super().take(kind, message, now)
        stopped = self.stops.agent(message["data"], max(self.played_to, now), now)
        speech = level_dbfs(base64.b64decode(message["data"])) > SPEECH_DBFS
        return [{**self.play(message["data"], now), "speech": speech}, *stopped]


@asynccontextmanager
async def open_gemini_socket(endpoint: AgentEndpoint) -> AsyncIterator[GeminiLiveSocket]:
    key = _resolve_gemini_key()
    async with connect_ws(endpoint.url, open_timeout=30, additional_headers={"x-goog-api-key": key}) as ws:
        cls = GeminiDuplexSocket if endpoint.settings.get("model") == "gemini-live-duplex-1" else GeminiLiveSocket
        yield cls(ws, key, endpoint.settings)
