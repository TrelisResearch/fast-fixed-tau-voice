"""Unit tests for audio utilities, telephony filter, StopFinder, Upsampler, and adapter event translation."""

from __future__ import annotations

import base64

import numpy as np

from fast_fixed_tau_voice.agents.base import StopFinder, Upsampler
from fast_fixed_tau_voice.agents.gemini_live import GeminiDuplexSocket, GeminiLiveSocket
from fast_fixed_tau_voice.agents.gpt_live import GptLiveSocket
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
