"""OpenAI GPT-Live (`gpt-live-1.2`) adapter with Luna / Terra / Astra reasoner presets."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fast_fixed_tau_voice.agents.base import (
    AgentEndpoint,
    StopFinder,
    Upsampler,
    VendorSocket,
    connect_ws,
    responses_tokens,
)
from fast_fixed_tau_voice.speech.audio_utils import OUTPUT_RATE

GPT_LIVE_URL = "wss://api.openai.com/v1/live/sessions"
GPT_LIVE_MODEL = "gpt-live-1.2"
HEARD_AFTER_S = 0.6

GPT_LIVE_REASONERS: dict[str, dict[str, Any]] = {
    "gpt-live": {"model": "gpt-6-luna", "reasoning": {"effort": "low"}},
    "gpt-live-luna": {"model": "gpt-6-luna", "reasoning": {"effort": "low"}},
    "gpt-live-terra": {"model": "gpt-6.1-terra", "reasoning": {"effort": "low"}},
    "gpt-live-astra": {"model": "gpt-6.3-astra", "reasoning": {"effort": "medium"}},
}

GPT_LIVE_SYSTEMS: dict[str, dict[str, Any]] = {
    name: {
        "model": GPT_LIVE_MODEL,
        "delegation": "responses",
        "reasoner": reasoner,
        "speech_eagerness": "medium",
    }
    for name, reasoner in GPT_LIVE_REASONERS.items()
}

_USD_PER_MILLION: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cache_write": 0.125, "cached": 0.01, "output": 0.50},
    "gpt-6.1-terra": {"input": 1.00, "cache_write": 1.25, "cached": 0.05, "output": 5.00},
    "gpt-6.3-astra": {"input": 8.00, "cache_write": 10.00, "cached": 0.40, "output": 40.00},
}


def _resolve_openai_key() -> str:
    for name in ("OPENAI_DIRECT_API_KEY", "OPENAI_API_KEY"):
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    try:
        from services.provider_keys import direct_api_key  # type: ignore[import-not-found]

        return str(direct_api_key("openai")).strip()
    except Exception:
        pass
    raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or OPENAI_DIRECT_API_KEY.")


class GptLiveSocket(VendorSocket):
    usd_per_minute = 0.05
    unlogged = (
        "session.output_audio.delta",
        "session.output_transcript.delta",
        "session.input_transcript.delta",
        "session.usage.updated",
        "session.thinking.appended",
    )

    def __init__(self, ws: Any, key: str, settings: Mapping[str, Any] = GPT_LIVE_SYSTEMS["gpt-live"]) -> None:
        super().__init__(ws, key, settings)
        self.reasoner = settings["reasoner"]
        self.usd_per_million = _USD_PER_MILLION.get(self.reasoner["model"], {})
        self.upsample = Upsampler()
        self.stops = StopFinder()
        self.said = ""
        self.heard = ""
        self.heard_at = 0.0

    async def start(self, event: Mapping[str, Any]) -> None:
        tools = [
            {"type": "function", **tool["function"], "strict": False} if "function" in tool else {**tool, "strict": False}
            for tool in (event.get("tools") or [])
        ]
        audio: dict[str, Any] = {"format": {"type": "audio/pcm", "rate": OUTPUT_RATE}}
        if event.get("voice_preset"):
            audio["output"] = {"voice": event["voice_preset"]}
        await self.ws.send(
            json.dumps(
                {
                    "type": "session.start",
                    "session": {
                        "model": self.settings.get("model", GPT_LIVE_MODEL),
                        "instructions": event["system_prompt"],
                        "audio": audio,
                        "speech_eagerness": self.settings.get("speech_eagerness", "medium"),
                        "delegation": {
                            "type": "responses",
                            "responses": {
                                **self.reasoner,
                                "instructions": event["system_prompt"],
                                "tools": tools,
                            },
                        },
                    },
                }
            )
        )
        session = (await self.opened("session.started")).get("session") or {}
        self.session = {
            "voice": ((session.get("audio") or {}).get("output") or {}).get("voice"),
            "model": self.settings.get("model", GPT_LIVE_MODEL),
            "reasoner": self.reasoner["model"],
        }

    async def hear(self, frame: bytes) -> None:
        self.stops.caller(frame, self.now())
        await self.ws.send(
            json.dumps(
                {
                    "type": "session.input_audio.append",
                    "audio": base64.b64encode(self.upsample(frame)).decode("ascii"),
                }
            )
        )

    async def answer(self, call_id: str, result: Any) -> None:
        out_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        await self.ws.send(
            json.dumps(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": out_str,
                    },
                }
            )
        )

    async def go_on(self) -> None:
        await self.ws.send(json.dumps({"type": "response.create"}))

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        events = self._flush_caller_words(now)
        if kind == "session.output_audio.delta":
            stopped = self.stops.agent(message["delta"], max(self.played_to, now), now)
            return [*events, self.play(message["delta"], now), *stopped]
        if kind == "session.output_transcript.delta":
            delta = message.get("delta") or ""
            gap = " " if self.said.endswith((".", "!", "?")) and delta[:1].isalpha() else ""
            self.said = delta
            return [*events, {"type": "agent.text.delta", "delta": gap + delta}]
        if kind == "session.input_transcript.delta":
            self.heard += str(message.get("delta") or "")
            self.heard_at = now
        elif kind == "response.event":
            return events + self._backend(message.get("event") or {})
        elif kind == "error":
            err = message.get("error", {}) if isinstance(message.get("error"), dict) else {}
            return [*events, {"type": "error", "code": err.get("code") or err.get("type"), "message": err.get("message")}]
        return events

    def _backend(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        etype = event.get("type")
        item = event.get("item") or {}
        if etype == "response.output_item.done" and item.get("type") == "function_call":
            self.calls_in_step = True
            return [self.tool_call(item["call_id"], item["name"], item.get("arguments") or "{}")]
        if etype in ("response.completed", "response.failed", "response.incomplete"):
            self.count(responses_tokens((event.get("response") or {}).get("usage")))
            self.step_closed = self.calls_in_step and etype == "response.completed"
            self.calls_in_step = False
            if not self.step_closed:
                self.unanswered.clear()
        return []

    def _flush_caller_words(self, now: float) -> list[dict[str, Any]]:
        if not self.heard or now - self.heard_at < HEARD_AFTER_S:
            return []
        words, self.heard = self.heard, ""
        return [{"type": "user.text.delta", "delta": words}]


@asynccontextmanager
async def open_gpt_live_socket(endpoint: AgentEndpoint) -> AsyncIterator[GptLiveSocket]:
    key = _resolve_openai_key()
    async with connect_ws(endpoint.url, open_timeout=30, additional_headers={"Authorization": f"Bearer {key}"}) as ws:
        yield GptLiveSocket(ws, key, endpoint.settings)
