"""Phonic Speech-to-Speech (`phonic-1`) full-duplex voice agent adapter."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Any

from fast_fixed_tau_voice.agents.base import (
    AgentEndpoint,
    Rejected,
    Upsampler,
    VendorSocket,
    connect_ws,
)

PHONIC_STS_URL = "wss://api.phonic.ai/v1/sts/ws"
PHONIC_TOOL_OUTPUT_CHARS = 16_000
PHONIC_TOOL_TIMEOUT_MS = 5_000

PHONIC_SYSTEMS: dict[str, dict[str, Any]] = {
    "phonic": {
        "model": "phonic-1",
        "voice": "sabrina",
        "intelligence_level": "standard",
    },
}


def _resolve_phonic_key() -> str:
    key = (os.environ.get("PHONIC_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Missing Phonic API key. Set PHONIC_API_KEY.")
    return key


def _make_nullable(prop_schema: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(prop_schema)
    if "anyOf" in out:
        if not any(isinstance(opt, dict) and opt.get("type") == "null" for opt in out["anyOf"]):
            out["anyOf"] = [*out["anyOf"], {"type": "null"}]
        return out
    ptype = out.get("type")
    if isinstance(ptype, list):
        if "null" not in ptype:
            out["type"] = [*ptype, "null"]
        return out
    if isinstance(ptype, str):
        out["type"] = [ptype, "null"]
        return out
    return {"anyOf": [out, {"type": "null"}]}


def phonic_strict_schema(schema: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Convert an OpenAI JSON Schema into Phonic's strict object schema.

    Phonic `custom_websocket` tools require `strict: true`, `additionalProperties: false`,
    and every property listed in `required`. Originally optional properties are wrapped as
    nullable so all tau2-bench tools remain accepted; their top-level names are returned so
    the adapter can strip `None` arguments before invoking the domain environment.
    """
    node = deepcopy(dict(schema))
    optional_top: set[str] = set()

    def _normalize(sub: dict[str, Any], *, is_root: bool = False) -> dict[str, Any]:
        stype = sub.get("type")
        if stype == "object" or "properties" in sub:
            sub["type"] = "object"
            props = sub.get("properties") if isinstance(sub.get("properties"), dict) else {}
            orig_required = set(sub.get("required") or [])
            new_props: dict[str, Any] = {}
            for key, child in props.items():
                norm_child = _normalize(dict(child) if isinstance(child, dict) else {"type": "string"})
                if key not in orig_required:
                    if is_root:
                        optional_top.add(key)
                    norm_child = _make_nullable(norm_child)
                new_props[key] = norm_child
            sub["properties"] = new_props
            sub["required"] = list(new_props.keys())
            sub["additionalProperties"] = False
        elif stype == "array":
            items = sub.get("items")
            sub["items"] = _normalize(dict(items) if isinstance(items, dict) else {"type": "string"})
        elif "anyOf" in sub and isinstance(sub["anyOf"], list):
            sub["anyOf"] = [
                _normalize(dict(opt)) if isinstance(opt, dict) and opt.get("type") != "null" else opt
                for opt in sub["anyOf"]
            ]
        return sub

    return _normalize(node, is_root=True), optional_top


class PhonicSocket(VendorSocket):
    """Translates Phonic's STS WebSocket protocol (`pcm_16000` in/out) into the unified event bus."""

    usd_per_minute = 0.07
    unlogged = ("audio_chunk", "input_text")

    def __init__(
        self,
        ws: Any,
        key: str,
        settings: Mapping[str, Any] = PHONIC_SYSTEMS["phonic"],
    ) -> None:
        super().__init__(ws, key, settings)
        self.out_upsample = Upsampler()
        self._seen_calls: set[str] = set()
        self._cancelled_calls: set[str] = set()
        self._optional_params: dict[str, set[str]] = {}
        self._speech_started_events = False
        self._new_reply = True
        self._has_replied = False
        self._new_input = True

    async def start(self, event: Mapping[str, Any]) -> None:
        tools_payload: list[dict[str, Any]] = []
        self._optional_params.clear()
        for raw_tool in event.get("tools") or []:
            fn = raw_tool["function"] if "function" in raw_tool else raw_tool
            name = str(fn["name"])
            params = fn.get("parameters") or {"type": "object", "properties": {}, "required": []}
            strict_params, opt_keys = phonic_strict_schema(params)
            self._optional_params[name] = opt_keys
            tools_payload.append(
                {
                    "type": "custom_websocket",
                    "execution_mode": "sync",
                    "tool_call_output_timeout_ms": int(
                        self.settings.get("tool_call_output_timeout_ms", PHONIC_TOOL_TIMEOUT_MS)
                    ),
                    "allow_tool_chaining": True,
                    "require_speech_before_tool_call": False,
                    "wait_for_speech_before_tool_call": False,
                    "forbid_speech_after_tool_call": False,
                    "forbid_tool_call_after_speech": False,
                    "wait_for_response": False,
                    "uninterruptible": False,
                    "can_run_during_user_speech": False,
                    "tool_schema": {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": str(fn.get("description") or ""),
                            "parameters": strict_params,
                            "strict": True,
                        },
                    },
                }
            )

        voice = event.get("voice_preset") or self.settings.get("voice", "sabrina")
        model = str(self.settings.get("model", "phonic-1"))
        config_msg: dict[str, Any] = {
            "type": "config",
            "model": model,
            "voice_id": voice,
            "system_prompt": event["system_prompt"],
            "input_format": "pcm_16000",
            "output_format": "pcm_16000",
            "intelligence_level": str(self.settings.get("intelligence_level", "standard")),
            "generate_welcome_message": False,
            "welcome_message": None,
            "is_welcome_message_interruptible": True,
            "no_input_poke_sec": None,
            "no_input_end_conversation_sec": 600,
            "tools": tools_payload,
        }
        await self.ws.send(json.dumps(config_msg))

        conversation_id: str | None = None
        while True:
            kind, message = self.unwrap(json.loads(await self.ws.recv()))
            if kind == "conversation_created":
                conversation_id = str(message.get("conversation_id") or "") or None
                self.note(kind, message)
            elif kind == "ready_to_start_conversation":
                self.note(kind, message)
                break
            elif kind == "error":
                err = message.get("error") if isinstance(message.get("error"), dict) else {}
                code = str(err.get("code") or message.get("code") or "error")
                reason = f"{code}: {err.get('message') or message.get('message') or message}".replace(self.key, "(key)")
                low = reason.lower()
                transient = any(tok in low for tok in ("overloaded", "not ready", "try again", "rate limit", "temporarily"))
                raise (Rejected if "invalid" in low and not transient else ConnectionError)(reason)

        self.session = {
            "conversation_id": conversation_id,
            "model": model,
            "voice": voice,
        }

    async def hear(self, frame: bytes) -> None:
        await self.ws.send(
            json.dumps(
                {
                    "type": "audio_chunk",
                    "audio": base64.b64encode(frame).decode("ascii"),
                }
            )
        )

    async def answer(self, call_id: str, result: Any) -> None:
        if call_id in self._cancelled_calls:
            return
        payload: Any = result
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        if len(serialized) > PHONIC_TOOL_OUTPUT_CHARS:
            max_chars = PHONIC_TOOL_OUTPUT_CHARS - 64
            payload = {"truncated": True, "preview": serialized[:max_chars]}
        await self.ws.send(
            json.dumps(
                {
                    "type": "tool_call_output",
                    "tool_call_id": call_id,
                    "output": payload,
                },
                ensure_ascii=False,
                default=str,
            )
        )

    def take(self, kind: str, message: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        if kind == "conversation_created":
            cid = message.get("conversation_id")
            if cid:
                self.session["conversation_id"] = cid
            return []

        if kind == "audio_chunk":
            events: list[dict[str, Any]] = []
            audio_b64 = message.get("audio")
            if audio_b64:
                pcm_16k = base64.b64decode(audio_b64)
                pcm_24k = self.out_upsample(pcm_16k)
                b64_24k = base64.b64encode(pcm_24k).decode("ascii")
                events.append(self.play(b64_24k, now))
            text = str(message.get("text") or "")
            if text:
                gap = " " if self._new_reply and self._has_replied else ""
                self._new_reply = False
                self._has_replied = True
                events.append({"type": "agent.text.delta", "delta": gap + text})
            return events

        if kind in ("user_started_speaking", "interrupted_response"):
            self._speech_started_events = True
            self._new_reply = True
            self._new_input = True
            self.out_upsample = Upsampler()
            interrupted = now < self.played_to
            self.played_to = min(self.played_to, now)
            return [{"type": "agent.speech.pause", "reason": "barge_in"}] if interrupted else []

        if kind == "input_text":
            text = str(message.get("text") or "")
            if not text:
                return []
            if not self._speech_started_events:
                self._new_input = self._new_input or not self._new_reply
                self._new_reply = True
            delta = ("" if self._new_input else " ") + text
            self._new_input = False
            return [{"type": "user.text.delta", "delta": delta}]

        if kind == "tool_call":
            call_id = str(message.get("tool_call_id") or "")
            if not call_id or call_id in self._seen_calls:
                return []
            self._seen_calls.add(call_id)
            tool_name = str(message.get("tool_name") or "")
            raw_params = message.get("parameters")
            params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
            opt_keys = self._optional_params.get(tool_name, set())
            cleaned = {k: v for k, v in params.items() if not (k in opt_keys and v is None)}
            return [self.tool_call(call_id, tool_name, cleaned)]

        if kind == "tool_call_interrupted":
            call_id = str(message.get("tool_call_id") or "")
            if call_id:
                self._cancelled_calls.add(call_id)
                self.unanswered.discard(call_id)
            return []

        if kind == "tool_call_output_processed":
            return []

        if kind == "assistant_ended_conversation":
            return [
                {
                    "type": "error",
                    "code": "assistant_ended_conversation",
                    "message": "Phonic ended the conversation",
                }
            ]

        if kind == "error":
            err = message.get("error") if isinstance(message.get("error"), dict) else {}
            return [
                {
                    "type": "error",
                    "code": err.get("code") or message.get("code") or "phonic_error",
                    "message": err.get("message") or message.get("message") or str(message),
                }
            ]

        return []


@asynccontextmanager
async def open_phonic_socket(endpoint: AgentEndpoint) -> AsyncIterator[PhonicSocket]:
    key = _resolve_phonic_key()
    async with connect_ws(
        endpoint.url,
        open_timeout=25,
        happy_eyeballs_delay=0.25,
        additional_headers={"Authorization": f"Bearer {key}"},
    ) as ws:
        yield PhonicSocket(ws, key, endpoint.settings)
