"""Unit tests for audio utilities, telephony filter, StopFinder, Upsampler, and adapter event translation."""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np
import pytest

from fast_fixed_tau_voice.agents.base import StopFinder, Upsampler
from fast_fixed_tau_voice.agents.fish_realtime import FISH_REALTIME_URL, FishRealtimeSocket
from fast_fixed_tau_voice.agents.gemini_live import GeminiDuplexSocket, GeminiLiveSocket
from fast_fixed_tau_voice.agents.gpt_live import GptLiveSocket
from fast_fixed_tau_voice.agents.phonic import (
    PHONIC_STS_URL,
    PHONIC_TOOL_OUTPUT_CHARS,
    PhonicSocket,
    phonic_strict_schema,
)
from fast_fixed_tau_voice.agents.rime_prism import RIME_PRISM_URL, RimePrismSocket
from fast_fixed_tau_voice.runner.engine import resolve_agent_preset
from fast_fixed_tau_voice.speech.audio_utils import (
    INPUT_RATE,
    OUTPUT_RATE,
    apply_telephony_8k_filter,
    format_for_tts,
    level_dbfs,
    pcm16_to_wav_bytes,
    resample_pcm16,
    save_dual_channel_wav,
    wav_bytes_to_pcm16,
)


def test_format_for_tts_codes_and_ids() -> None:
    assert format_for_tts("Order #W2378156") == "Order W, 2 3 7 8 1 5 6"
    assert format_for_tts("Check EUJUY6 and 4OG6T3.") == "Check E, U, J, U, Y, 6 and 4, O, G, 6, T, 3."
    assert format_for_tts("My ID is lucas_brown_4047.") == "My ID is lucas, underscore, brown, underscore, 4 0 4 7."
    # Emails, currency, and dates must stay intact
    assert format_for_tts("Email mia.garcia2723@example.com on 04/17/1979 for $1,166.98.") == (
        "Email mia.garcia2723@example.com on 04/17/1979 for $1,166.98."
    )


def test_wav_roundtrip_and_resampling(tmp_path) -> None:
    t = np.arange(INPUT_RATE // 2, dtype=np.float64) / INPUT_RATE
    sine = np.clip(np.rint(0.3 * 32767.0 * np.sin(2.0 * np.pi * 440.0 * t)), -32768, 32767).astype(np.int16)
    wav = pcm16_to_wav_bytes(sine, INPUT_RATE)
    decoded, sr = wav_bytes_to_pcm16(wav)
    assert sr == INPUT_RATE
    assert np.array_equal(sine, decoded)

    up = resample_pcm16(sine, INPUT_RATE, OUTPUT_RATE)
    assert abs(up.size - OUTPUT_RATE // 2) <= 2
    assert level_dbfs(up) > -20.0

    pstn = apply_telephony_8k_filter(sine, snr_db=25.0, seed=42)
    assert pstn.size == sine.size

    stereo_path = tmp_path / "dual.wav"
    save_dual_channel_wav(stereo_path, sine, up)
    assert stereo_path.is_file() and stereo_path.stat().st_size > 1000


def test_upsampler_40ms_frames() -> None:
    up = Upsampler()
    frame_16k = np.zeros(640, dtype=np.int16).tobytes()
    out_24k = up(frame_16k)
    assert len(out_24k) == 960 * 2  # 40 ms @ 24 kHz int16


def test_stop_finder_detects_barge_in() -> None:
    sf = StopFinder()
    loud = np.full(640, 12000, dtype=np.int16).tobytes()
    quiet = np.zeros(960, dtype=np.int16).tobytes()
    loud_b64 = base64.b64encode(loud).decode("ascii")
    quiet_b64 = base64.b64encode(quiet).decode("ascii")

    # Agent speaking at t=1.0
    assert sf.agent(loud_b64, 1.0, 1.0) == []
    # Caller barges in at t=1.2
    sf.caller(loud, 1.2)
    # Agent stops speaking and is quiet by t=1.7 (>0.4s silence)
    events = sf.agent(quiet_b64, 1.7, 1.7)
    assert events == [{"type": "agent.speech.pause", "reason": "barge_in"}]


def test_gemini_and_gpt_event_translation() -> None:
    gs = GeminiLiveSocket(ws=None, key="test-key")
    evs = gs.take("function_call", {"call_id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}}, 1.0)
    assert evs == [{"type": "agent.tool_call", "call_id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1"}}]
    assert gs.names["c1"] == "get_order_details"

    gds = GeminiDuplexSocket(ws=None, key="test-key")
    quiet_b64 = base64.b64encode(np.zeros(960, dtype=np.int16).tobytes()).decode("ascii")
    out = gds.take("output.audio.append", {"data": quiet_b64}, 0.5)
    assert out[0]["type"] == "agent.audio.delta"
    assert out[0]["speech"] is False

    gpt = GptLiveSocket(ws=None, key="test-key")
    evs2 = gpt.take(
        "response.event",
        {
            "event": {
                "type": "response.output_item.done",
                "item": {"type": "function_call", "call_id": "fc_1", "name": "get_user_details", "arguments": '{"user_id":"u1"}'},
            }
        },
        1.2,
    )
    assert evs2[0]["type"] == "agent.tool_call"
    assert evs2[0]["arguments"] == {"user_id": "u1"}


class _FakeWS:
    def __init__(self, incoming: list[dict]) -> None:
        self._incoming = [json.dumps(m) for m in incoming]
        self.sent: list[dict] = []

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))

    async def recv(self) -> str:
        if not self._incoming:
            raise EOFError("no more scripted frames")
        return self._incoming.pop(0)


def test_duplex_preset_resolution() -> None:
    for alias, expected_name, expected_url in (
        ("fish", "fish-realtime", FISH_REALTIME_URL),
        ("fish-audio", "fish-realtime", FISH_REALTIME_URL),
        ("fish-realtime", "fish-realtime", FISH_REALTIME_URL),
        ("phonic", "phonic", PHONIC_STS_URL),
        ("phonic-1", "phonic", PHONIC_STS_URL),
        ("rime", "rime-prism", RIME_PRISM_URL),
        ("rime-prism", "rime-prism", RIME_PRISM_URL),
        ("prism", "rime-prism", RIME_PRISM_URL),
    ):
        ep, opener = resolve_agent_preset(alias, concurrency=6, voice="custom_v")
        assert ep.name == expected_name
        assert ep.url == expected_url
        assert ep.concurrency == 6
        assert ep.voice == "custom_v"
        assert callable(opener)


def test_fish_realtime_socket_contract() -> None:
    async def _run() -> None:
        ws = _FakeWS(
            [
                {"type": "session.created", "session": {"id": "sess_fish_1"}},
                {"type": "session.updated", "session": {"id": "sess_fish_1", "model": "realtime-1-mini"}},
            ]
        )
        sock = FishRealtimeSocket(ws=ws, key="fk_test")
        await sock.send(
            json.dumps(
                {
                    "type": "session.start",
                    "system_prompt": "Be concise.",
                    "voice_preset": "v1",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_order",
                                "description": "Lookup order",
                                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                            },
                        }
                    ],
                }
            )
        )
        assert ws.sent[0]["type"] == "session.update"
        assert ws.sent[0]["session"]["type"] == "realtime"
        assert ws.sent[0]["session"]["tools"][0]["name"] == "get_order"
        assert sock.session["model"] == "realtime-1-mini"

        # 40 ms @ 16 kHz -> upsampled to 40 ms @ 24 kHz (960 int16 samples = 1920 bytes)
        await sock.send(np.zeros(640, dtype=np.int16).tobytes())
        assert ws.sent[1]["type"] == "input_audio_buffer.append"
        assert len(base64.b64decode(ws.sent[1]["audio"])) == 960 * 2

        # Audio delta + barge-in
        chunk_24k = base64.b64encode(np.full(960, 4000, dtype=np.int16).tobytes()).decode("ascii")
        audio_evs = sock.take("response.output_audio.delta", {"delta": chunk_24k}, 1.0)
        assert audio_evs[0]["type"] == "agent.audio.delta"
        barge_evs = sock.take("input_audio_buffer.speech_started", {}, 1.01)
        assert barge_evs == [{"type": "agent.speech.pause", "reason": "barge_in"}]

        # Tool call dedupe across function_call_arguments.done + output_item.done, then continuation after response.done
        tc_evs = sock.take(
            "response.function_call_arguments.done",
            {"call_id": "fc_fish", "name": "get_order", "arguments": '{"id":"#W1"}'},
            2.0,
        )
        assert tc_evs == [{"type": "agent.tool_call", "call_id": "fc_fish", "name": "get_order", "arguments": {"id": "#W1"}}]
        dup_evs = sock.take(
            "response.output_item.done",
            {"item": {"type": "function_call", "call_id": "fc_fish", "name": "get_order", "arguments": '{"id":"#W1"}'}},
            2.05,
        )
        assert dup_evs == []
        sock.take("response.done", {"response": {"status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5}}}, 2.1)
        assert sock.step_closed is True

        await sock.send(json.dumps({"type": "tool.result", "call_id": "fc_fish", "content": {"status": "delivered"}}))
        assert ws.sent[2]["type"] == "conversation.item.create"
        assert ws.sent[2]["item"]["call_id"] == "fc_fish"
        assert ws.sent[3] == {"type": "response.create"}

    asyncio.run(_run())


def test_phonic_socket_and_strict_schema_contract() -> None:
    strict, opt_keys = phonic_strict_schema(
        {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["order_id"],
        }
    )
    assert strict["additionalProperties"] is False
    assert set(strict["required"]) == {"order_id", "reason"}
    assert strict["properties"]["reason"]["type"] == ["string", "null"]
    assert opt_keys == {"reason"}

    async def _run() -> None:
        ws = _FakeWS(
            [
                {"type": "conversation_created", "conversation_id": "conv_phonic_1"},
                {"type": "ready_to_start_conversation"},
            ]
        )
        sock = PhonicSocket(ws=ws, key="pk_test")
        await sock.send(
            json.dumps(
                {
                    "type": "session.start",
                    "system_prompt": "Help the caller.",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "cancel_order",
                                "description": "Cancel an order",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"order_id": {"type": "string"}, "note": {"type": "string"}},
                                    "required": ["order_id"],
                                },
                            },
                        }
                    ],
                }
            )
        )
        assert ws.sent[0]["type"] == "config"
        assert ws.sent[0]["input_format"] == "pcm_16000"
        assert ws.sent[0]["output_format"] == "pcm_16000"
        assert ws.sent[0]["tools"][0]["type"] == "custom_websocket"
        assert ws.sent[0]["tools"][0]["tool_schema"]["function"]["strict"] is True
        assert sock.session["conversation_id"] == "conv_phonic_1"

        # 16 kHz input passthrough
        frame_16k = np.zeros(640, dtype=np.int16).tobytes()
        await sock.send(frame_16k)
        assert ws.sent[1]["type"] == "audio_chunk"
        assert len(base64.b64decode(ws.sent[1]["audio"])) == 640 * 2

        # 16 kHz Phonic audio_chunk -> upsampled 24 kHz agent.audio.delta + text delta
        chunk_16k = base64.b64encode(np.full(640, 3000, dtype=np.int16).tobytes()).decode("ascii")
        evs = sock.take("audio_chunk", {"audio": chunk_16k, "text": "Hello there."}, 1.0)
        assert evs[0]["type"] == "agent.audio.delta"
        assert len(base64.b64decode(evs[0]["audio"])) == 960 * 2
        assert evs[1] == {"type": "agent.text.delta", "delta": "Hello there."}

        # Barge-in + word-by-word input_text joining
        assert sock.take("user_started_speaking", {}, 1.01) == [{"type": "agent.speech.pause", "reason": "barge_in"}]
        assert sock.take("input_text", {"text": "Cancel"}, 1.05) == [{"type": "user.text.delta", "delta": "Cancel"}]
        assert sock.take("input_text", {"text": "please"}, 1.08) == [{"type": "user.text.delta", "delta": " please"}]

        # Tool call strips None optional param, deduplicates, and sends tool_call_output
        tc = sock.take(
            "tool_call",
            {"tool_call_id": "tc_1", "tool_name": "cancel_order", "parameters": {"order_id": "#W1", "note": None}},
            2.0,
        )
        assert tc == [{"type": "agent.tool_call", "call_id": "tc_1", "name": "cancel_order", "arguments": {"order_id": "#W1"}}]
        assert sock.take("tool_call", {"tool_call_id": "tc_1", "tool_name": "cancel_order", "parameters": {}}, 2.01) == []

        huge_result = {"blob": "x" * (PHONIC_TOOL_OUTPUT_CHARS + 500)}
        await sock.send(json.dumps({"type": "tool.result", "call_id": "tc_1", "content": huge_result}))
        assert ws.sent[2]["type"] == "tool_call_output"
        assert ws.sent[2]["tool_call_id"] == "tc_1"
        assert ws.sent[2]["output"]["truncated"] is True
        assert len(json.dumps(ws.sent[2]["output"])) <= PHONIC_TOOL_OUTPUT_CHARS

        # Interrupted tool call suppresses late tool.result send
        sock.take("tool_call", {"tool_call_id": "tc_2", "tool_name": "cancel_order", "parameters": {"order_id": "#W2"}}, 3.0)
        assert sock.take("tool_call_interrupted", {"tool_call_id": "tc_2"}, 3.05) == []
        await sock.send(json.dumps({"type": "tool.result", "call_id": "tc_2", "content": {"ok": True}}))
        assert len(ws.sent) == 3

    asyncio.run(_run())


def test_rime_prism_socket_contract() -> None:
    async def _run() -> None:
        ws = _FakeWS(
            [
                {"type": "session.created", "session": {"id": "sess_prism_1"}},
                {
                    "type": "session.updated",
                    "prism_request_event_id": "rime-1",
                    "session": {"id": "sess_prism_1", "model": "prism", "version": "20261027c", "voice": "astra"},
                },
            ]
        )
        sock = RimePrismSocket(ws=ws, key="rk_test")
        await sock.send(
            json.dumps(
                {
                    "type": "session.start",
                    "system_prompt": "Resolve issues.",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup_flight",
                                "description": "Find flight",
                                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                            },
                        }
                    ],
                }
            )
        )
        assert ws.sent[0]["type"] == "session.update"
        assert ws.sent[0]["event_id"] == "rime-1"
        assert ws.sent[0]["session"]["voice"] == "astra"
        assert sock.session["version"] == "20261027c"

        # 16 kHz PCM passthrough
        await sock.send(np.zeros(640, dtype=np.int16).tobytes())
        assert ws.sent[1]["type"] == "input_audio_buffer.append"
        assert len(base64.b64decode(ws.sent[1]["audio"])) == 640 * 2

        # 24 kHz reply audio, then barge-in drops late chunks from barged response
        sock.take("response.created", {"response": {"id": "resp_1"}}, 1.0)
        chunk_24k = base64.b64encode(np.full(960, 5000, dtype=np.int16).tobytes()).decode("ascii")
        assert sock.take("response.audio.delta", {"response_id": "resp_1", "delta": chunk_24k}, 1.0)[0]["type"] == "agent.audio.delta"
        assert sock.take("input_audio_buffer.speech_started", {}, 1.01) == [{"type": "agent.speech.pause", "reason": "barge_in"}]
        assert sock.take("response.audio.delta", {"response_id": "resp_1", "delta": chunk_24k}, 1.02) == []

        # Tool call -> response.done completed -> tool.result -> prism tool_continuation
        sock.take("prism.typed_input.ready", {}, 2.0)
        sock.take("response.created", {"response": {"id": "resp_2"}}, 2.0)
        tc = sock.take(
            "response.function_call_arguments.done",
            {"response_id": "resp_2", "call_id": "c_prism", "name": "lookup_flight", "arguments": '{"id":"HAT100"}'},
            2.1,
        )
        assert tc == [{"type": "agent.tool_call", "call_id": "c_prism", "name": "lookup_flight", "arguments": {"id": "HAT100"}}]
        sock.take("response.done", {"response": {"id": "resp_2", "status": "completed"}}, 2.15)
        await sock.send(json.dumps({"type": "tool.result", "call_id": "c_prism", "content": {"flight": "HAT100"}}))
        assert ws.sent[2]["type"] == "conversation.item.create"
        assert ws.sent[2]["item"]["call_id"] == "c_prism"
        assert ws.sent[3]["type"] == "response.create"
        assert ws.sent[3]["response"]["metadata"] == {
            "prism_cause": "tool_continuation",
            "prism_parent_response_id": "resp_2",
        }

        # Cancelled response invalidates pending call and emits no error; nonfatal Prism error is ignored
        sock.take(
            "response.function_call_arguments.done",
            {"response_id": "resp_3", "call_id": "c_cancel", "name": "lookup_flight", "arguments": '{"id":"HAT200"}'},
            3.0,
        )
        assert sock.take("response.done", {"response": {"id": "resp_3", "status": "cancelled"}}, 3.05) == []
        assert "c_cancel" not in sock.unanswered
        assert sock.take("error", {"error": {"code": "no_audio", "scope": "utterance"}}, 3.1) == []
        fatal = sock.take("error", {"error": {"code": "session_limit", "scope": "session", "message": "cap hit"}}, 3.2)
        assert fatal == [{"type": "error", "code": "session_limit", "message": "cap hit"}]

    asyncio.run(_run())


def test_missing_provider_keys_fail_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("FISH_API_KEY", "FISH_AUDIO_API_KEY", "PHONIC_API_KEY", "RIME_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    async def _check(alias: str, expected_env: str) -> None:
        ep, opener = resolve_agent_preset(alias)
        with pytest.raises(RuntimeError, match=expected_env):
            async with opener(ep):
                pass

    asyncio.run(_check("fish-realtime", "FISH_API_KEY"))
    asyncio.run(_check("phonic", "PHONIC_API_KEY"))
    asyncio.run(_check("rime-prism", "RIME_API_KEY"))
