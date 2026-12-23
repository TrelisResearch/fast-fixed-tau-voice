"""Rime Prism (`prism`) full-duplex speech-to-speech voice agent adapter."""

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
    VendorSocket,
    connect_ws,
    responses_tokens,
)

RIME_PRISM_URL = "wss://prism.api.rime.ai/v1/realtime"

RIME_PRISM_SYSTEMS: dict[str, dict[str, Any]] = {
    "rime-prism": {
        "model": "prism",
        "voice": "astra",
    },
}

_NONFATAL_PRISM_ERRORS = frozenset(
    {
        "truncate_not_current",
        "tool_continuation_unavailable",
        "response_superseded",
        "nudge_superseded",
        "no_audio",
    }
)


def _resolve_rime_key() -> str:
    key = (os.environ.get("RIME_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Missing Rime API key. Set RIME_API_KEY.")
    return key


class RimePrismSocket(VendorSocket):
    """Translates Rime Prism's native S2S WebSocket protocol into the unified event bus.

    Prism accepts continuous 16 kHz mono PCM16 via `input_audio_buffer.append`, streams
    24 kHz mono PCM16 replies via `response.audio.delta`, and uses `prism_cause:
    tool_continuation` + `prism_parent_response_id` on `response.create` after all tool
    calls for a completed response have been answered.
    """

    usd_per_minute = 0.08
    unlogged = ("response.audio.delta", "response.audio_transcript.delta")

    def __init__(
        self,
        ws: Any,
        key: str,
        settings: Mapping[str, Any] = RIME_PRISM_SYSTEMS["rime-prism"],
    ) -> None:
        super().__init__(ws, key, settings)
        self._event_seq = 0
        self._requests: dict[str, str] = {}
        self._response_calls: dict[str, set[str]] = {}
        self._completed_responses: list[str] = []
        self._stretch_responses: set[str] = set()
        self._barged_responses: set[str] = set()
        self._new_stretch = True
        self._has_replied = False

    async def _send_event(self, payload: Mapping[str, Any], operation: str | None = None) -> None:
        self._event_seq += 1
        event_id = f"rime-{self._event_seq}"
        if operation:
            self._requests[event_id] = operation
        await self.ws.send(json.dumps({**payload, "event_id": event_id}))

    async def start(self, event: Mapping[str, Any]) -> None:
        created = await self.opened("session.created")
        created_session = created.get("session") if isinstance(created.get("session"), dict) else {}

        tools = [
            {"type": "function", **tool["function"]} if "function" in tool else dict(tool)
            for tool in (event.get("tools") or [])
        ]
        voice = event.get("voice_preset") or self.settings.get("voice", "astra")
        session_cfg: dict[str, Any] = {
            "voice": voice,
            "instructions": event["system_prompt"],
            "tools": tools,
        }
        await self._send_event({"type": "session.update", "session": session_cfg}, "setup")

        while True:
            kind, message = self.unwrap(json.loads(await self.ws.recv()))
            if kind == "session.updated":
                self._requests.pop(str(message.get("prism_request_event_id") or ""), None)
                self.note(kind, message)
                updated_session = message.get("session") if isinstance(message.get("session"), dict) else {}
                self.session = {
                    "session_id": updated_session.get("id") or created_session.get("id"),
                    "model": updated_session.get("model") or self.settings.get("model", "prism"),
                    "version": updated_session.get("version"),
                    "voice": updated_session.get("voice") or voice,
                }
                break
            if kind == "error":
                err = message.get("error") if isinstance(message.get("error"), dict) else {}
                code = str(err.get("code") or err.get("type") or "error")
                reason = f"{code}: {err.get('message') or message}".replace(self.key, "(key)")
                low = reason.lower()
                transient = any(tok in low for tok in ("overloaded", "not ready", "try again", "rate limit", "temporarily"))
                raise (Rejected if "invalid" in low and not transient else ConnectionError)(reason)

    async def hear(self, frame: bytes) -> None:
        await self._send_event(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(frame).decode("ascii"),
            }
        )

    async def answer(self, call_id: str, result: Any) -> None:
        if call_id not in self.unanswered:
            return
        out_str = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        await self._send_event(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": out_str,
                },
            },
            "result",
        )

    async def carry_on(self) -> None:
        for rid in list(self._completed_responses):
            pending_for_rid = self._response_calls.get(rid, set()) & self.unanswered
            if not pending_for_rid:
                self._completed_responses.remove(rid)
                self._response_calls.pop(rid, None)
                await self._send_event(
                    {
                        "type": "response.create",
                        "response": {
                            "metadata": {
                                "prism_cause": "tool_continuation",
                                "prism_parent_response_id": rid,
                            }
                        },
                    },
                    "continuation",
                )

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        if kind != "error":
            req_id = message.get("prism_request_event_id")
            if req_id:
                self._requests.pop(str(req_id), None)

        if kind == "prism.typed_input.ready":
            self._new_stretch = True
            return []

        if kind == "response.created":
            if self._new_stretch:
                self._stretch_responses.clear()
                self._new_stretch = False
            resp = message.get("response") if isinstance(message.get("response"), dict) else {}
            rid = str(resp.get("id") or "")
            if rid:
                self._stretch_responses.add(rid)
            return []

        if kind == "input_audio_buffer.speech_started":
            self._barged_responses.update(self._stretch_responses)
            interrupted = now < self.played_to
            self.played_to = min(self.played_to, now)
            return [{"type": "agent.speech.pause", "reason": "barge_in"}] if interrupted else []

        if kind == "response.audio.delta" and message.get("delta"):
            rid = str(message.get("response_id") or "")
            if rid and rid in self._barged_responses:
                return []
            return [self.play(message["delta"], now)]

        if kind == "response.text.done":
            text = str(message.get("text") or "")
            if not text:
                return []
            gap = " " if self._has_replied else ""
            self._has_replied = True
            return [{"type": "agent.text.delta", "delta": gap + text}]

        if kind == "conversation.item.input_audio_transcription.completed":
            transcript = str(message.get("transcript") or "")
            return [{"type": "user.text.delta", "delta": transcript}] if transcript else []

        if kind == "response.function_call_arguments.done":
            rid = str(message.get("response_id") or "")
            call_id = str(message.get("call_id") or "")
            if not call_id:
                return []
            if rid:
                self._response_calls.setdefault(rid, set()).add(call_id)
            return [self.tool_call(call_id, str(message.get("name") or ""), message.get("arguments") or "{}")]

        if kind == "response.done":
            response = message.get("response") if isinstance(message.get("response"), dict) else {}
            rid = str(response.get("id") or "")
            status = str(response.get("status") or "completed")
            self.count(responses_tokens(response.get("usage")))
            if status == "completed":
                if rid and rid in self._response_calls and rid not in self._completed_responses:
                    self._completed_responses.append(rid)
                return []
            calls = self._response_calls.pop(rid, set())
            self.unanswered.difference_update(calls)
            if status != "cancelled":
                return [
                    {
                        "type": "error",
                        "code": f"response_{status}",
                        "message": f"Rime Prism response ended with status={status}",
                    }
                ]
            return []

        if kind == "error":
            err = message.get("error") if isinstance(message.get("error"), dict) else {}
            code = str(err.get("code") or err.get("type") or "")
            scope = str(err.get("scope") or "")
            op = self._requests.pop(str(err.get("event_id") or ""), None)
            if scope != "session" and op not in {"setup", "result"}:
                if code in _NONFATAL_PRISM_ERRORS or scope in {"utterance", "tool_roundtrip"}:
                    return []
            return [
                {
                    "type": "error",
                    "code": code or "rime_prism_error",
                    "message": str(err.get("message") or message),
                }
            ]

        return []


@asynccontextmanager
async def open_rime_prism_socket(endpoint: AgentEndpoint) -> AsyncIterator[RimePrismSocket]:
    key = _resolve_rime_key()
    async with connect_ws(
        endpoint.url,
        open_timeout=20,
        additional_headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        yield RimePrismSocket(ws, key, endpoint.settings)
