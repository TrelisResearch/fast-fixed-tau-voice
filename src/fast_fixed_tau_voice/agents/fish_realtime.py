"""Fish Audio Realtime (`realtime-1-mini`) full-duplex speech-to-speech adapter."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fast_fixed_tau_voice.agents.base import (
    AgentEndpoint,
    Rejected,
    StopFinder,
    Upsampler,
    VendorSocket,
    connect_ws,
    responses_tokens,
)
from fast_fixed_tau_voice.speech.audio_utils import OUTPUT_RATE

FISH_REALTIME_MODEL = "realtime-1-mini"
FISH_REALTIME_URL = f"wss://api.fish.audio/v1/realtime?model={FISH_REALTIME_MODEL}"

FISH_REALTIME_SYSTEMS: dict[str, dict[str, Any]] = {
    "fish-realtime": {
        "model": FISH_REALTIME_MODEL,
    },
}


def _resolve_fish_key() -> str:
    for name in ("FISH_API_KEY", "FISH_AUDIO_API_KEY"):
        val = (os.environ.get(name) or "").strip()
        if val:
            return val
    raise RuntimeError("Missing Fish Audio API key. Set FISH_API_KEY (or FISH_AUDIO_API_KEY).")


class FishRealtimeSocket(VendorSocket):
    """Translates Fish Audio's OpenAI Realtime (GA) WebSocket protocol into the unified event bus."""

    usd_per_minute = 0.0
    unlogged = (
        "response.output_audio.delta",
        "response.audio.delta",
        "response.output_audio_transcript.delta",
        "response.audio_transcript.delta",
        "response.output_text.delta",
    )

    def __init__(
        self,
        ws: Any,
        key: str,
        settings: Mapping[str, Any] = FISH_REALTIME_SYSTEMS["fish-realtime"],
    ) -> None:
        super().__init__(ws, key, settings)
        self.upsample = Upsampler()
        self.stops = StopFinder()
        self._said = ""
        self._emitted_calls: set[str] = set()

    async def _wait_for(self, wanted: str) -> Mapping[str, Any]:
        while True:
            kind, message = self.unwrap(json.loads(await self.ws.recv()))
            if kind == wanted:
                self.note(kind, message)
                return message
            if kind == "error":
                error = message.get("error", {}) if isinstance(message.get("error"), dict) else {}
                name = str(error.get("type") or error.get("code") or kind)
                reason = f"{name}: {error.get('message') or message}".replace(self.key, "(key)")
                low = reason.lower()
                transient = any(tok in low for tok in ("overloaded", "not ready", "try again", "rate limit", "temporarily"))
                raise (Rejected if "invalid" in name.lower() and not transient else ConnectionError)(reason)

    async def start(self, event: Mapping[str, Any]) -> None:
        created = await self.opened("session.created")
        created_session = created.get("session") if isinstance(created.get("session"), dict) else {}

        tools = [
            {"type": "function", **tool["function"]} if "function" in tool else dict(tool)
            for tool in (event.get("tools") or [])
        ]
        output_audio: dict[str, Any] = {"format": {"type": "audio/pcm", "rate": OUTPUT_RATE}}
        voice = event.get("voice_preset") or self.settings.get("voice")
        if voice:
            output_audio["voice"] = voice

        session_cfg: dict[str, Any] = {
            "type": "realtime",
            "instructions": event["system_prompt"],
            "output_modalities": ["audio"],
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": OUTPUT_RATE}},
                "output": output_audio,
            },
        }
        if tools:
            session_cfg["tools"] = tools

        await self.ws.send(json.dumps({"type": "session.update", "session": session_cfg}))
        updated = await self._wait_for("session.updated")
        updated_session = updated.get("session") if isinstance(updated.get("session"), dict) else {}
        self.session = {
            "session_id": updated_session.get("id") or created_session.get("id"),
            "model": updated_session.get("model") or self.settings.get("model", FISH_REALTIME_MODEL),
            "voice": voice or (((updated_session.get("audio") or {}).get("output") or {}).get("voice")),
        }

    async def hear(self, frame: bytes) -> None:
        self.stops.caller(frame, self.now())
        await self.ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(self.upsample(frame)).decode("ascii"),
                }
            )
        )

    async def answer(self, call_id: str, result: Any) -> None:
        out_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        await self.ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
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
        if kind in ("response.output_audio.delta", "response.audio.delta") and message.get("delta"):
            stopped = self.stops.agent(message["delta"], max(self.played_to, now), now)
            return [self.play(message["delta"], now), *stopped]

        if kind in (
            "response.output_audio_transcript.delta",
            "response.audio_transcript.delta",
            "response.output_text.delta",
        ):
            delta = str(message.get("delta") or "")
            if not delta:
                return []
            gap = " " if self._said.endswith((".", "!", "?")) and delta[:1].isalpha() else ""
            self._said = delta
            return [{"type": "agent.text.delta", "delta": gap + delta}]

        if kind == "conversation.item.input_audio_transcription.completed":
            transcript = str(message.get("transcript") or "")
            return [{"type": "user.text.delta", "delta": transcript}] if transcript else []

        if kind == "input_audio_buffer.speech_started":
            interrupted = now < self.played_to
            self.played_to = min(self.played_to, now)
            return [{"type": "agent.speech.pause", "reason": "barge_in"}] if interrupted else []

        if kind == "response.function_call_arguments.done":
            call_id = str(message.get("call_id") or "")
            if call_id and call_id not in self._emitted_calls:
                self._emitted_calls.add(call_id)
                self.calls_in_step = True
                return [self.tool_call(call_id, str(message.get("name") or ""), message.get("arguments") or "{}")]
            return []

        if kind == "response.output_item.done":
            item = message.get("item") if isinstance(message.get("item"), dict) else {}
            if item.get("type") == "function_call":
                call_id = str(item.get("call_id") or "")
                if call_id and call_id not in self._emitted_calls:
                    self._emitted_calls.add(call_id)
                    self.calls_in_step = True
                    return [self.tool_call(call_id, str(item.get("name") or ""), item.get("arguments") or "{}")]
            return []

        if kind == "response.done":
            response = message.get("response") if isinstance(message.get("response"), dict) else {}
            status = str(response.get("status") or "completed")
            self.count(responses_tokens(response.get("usage")))
            self.step_closed = self.calls_in_step and status == "completed"
            self.calls_in_step = False
            if not self.step_closed:
                self.unanswered.clear()
            if status == "failed":
                details = response.get("status_details") if isinstance(response.get("status_details"), dict) else {}
                err = details.get("error") if isinstance(details.get("error"), dict) else {}
                return [
                    {
                        "type": "error",
                        "code": err.get("code") or err.get("type") or "response_failed",
                        "message": err.get("message") or "Fish Realtime response failed",
                    }
                ]
            return []

        if kind == "error":
            err = message.get("error") if isinstance(message.get("error"), dict) else {}
            return [
                {
                    "type": "error",
                    "code": err.get("code") or err.get("type"),
                    "message": err.get("message") or str(message),
                }
            ]

        return []


@asynccontextmanager
async def open_fish_realtime_socket(endpoint: AgentEndpoint) -> AsyncIterator[FishRealtimeSocket]:
    key = _resolve_fish_key()
    async with connect_ws(
        endpoint.url,
        open_timeout=30,
        additional_headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        yield FishRealtimeSocket(ws, key, endpoint.settings)
