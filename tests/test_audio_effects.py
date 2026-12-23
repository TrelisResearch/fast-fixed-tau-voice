"""Unit tests for Sierra `regular` vs `control` acoustic channel simulation & self-judge warning."""

from __future__ import annotations

import numpy as np

from fast_fixed_tau_voice.speech.audio_effects import (
    PRESET_CONTROL,
    PRESET_REGULAR,
    REGULAR_ENGLISH_VOICES,
    CallAudioChannel,
    sample_call_profile,
)
from fast_fixed_tau_voice.speech.audio_utils import INPUT_RATE


def test_sample_call_profile_deterministic_and_rotates_accents() -> None:
    p1 = sample_call_profile("retail", "10", preset=PRESET_REGULAR, trial_index=0)
    p2 = sample_call_profile("retail", "10", preset=PRESET_REGULAR, trial_index=0)
    assert p1 == p2
    assert p1.telephony_8k is True
    assert p1.env_preset in ("indoor", "outdoor")
    assert p1.bg_noise_name is not None

    voices = {sample_call_profile("retail", str(i), preset=PRESET_REGULAR).caller_voice for i in range(40)}
    assert len(voices) >= 6
    assert voices.issubset(set(REGULAR_ENGLISH_VOICES))

    ctrl = sample_call_profile("retail", "10", preset=PRESET_CONTROL)
    assert ctrl.telephony_8k is False
    assert ctrl.bg_noise_name is None


def test_regular_audio_channel_streams_cleanly_with_noise_bursts_drops_and_telephony() -> None:
    profile = sample_call_profile("airline", "7", preset=PRESET_REGULAR)
    # 5 seconds of synthetic continuous noise + 0.5 s burst + 0.4 s backchannel
    rng = np.random.default_rng(123)
    bg = (rng.normal(0.0, 2000.0, size=INPUT_RATE * 5)).astype(np.int16)
    burst = (rng.normal(0.0, 4000.0, size=INPUT_RATE // 2)).astype(np.int16)
    bc = (np.sin(2 * np.pi * 400 * np.arange(INPUT_RATE // 3) / INPUT_RATE) * 8000).astype(np.int16)
    side = (np.sin(2 * np.pi * 550 * np.arange(INPUT_RATE // 2) / INPUT_RATE) * 8000).astype(np.int16)

    ch = CallAudioChannel(
        profile,
        bg_noise_pcm=bg,
        burst_clips=[burst],
        side_speech_clips=[side],
        backchannel_clips=[bc],
    )
    frame_len = 640  # 40 ms @ 16 kHz
    speech_frame = (np.sin(2 * np.pi * 600 * np.arange(frame_len) / INPUT_RATE) * 6000).astype(np.int16)
    silence = np.zeros(frame_len, dtype=np.int16)

    # Stream 250 frames = 10 seconds (mix of speech and silence while agent talks)
    out_frames = []
    ch.notify_new_caller_utterance()
    for i in range(250):
        is_caller = i < 50
        out = ch.process_frame(
            speech_frame if is_caller else silence,
            caller_is_speaking=is_caller,
            agent_speaking_s=4.0 if not is_caller else 0.0,
        )
        assert out.dtype == np.int16
        assert out.size == frame_len
        out_frames.append(out)

    # Silence frames in `regular` preset must carry continuous background noise (not dead zero!)
    tail = np.concatenate(out_frames[100:])
    assert float(np.std(tail.astype(np.float64))) > 50.0


def test_control_preset_is_exact_passthrough() -> None:
    profile = sample_call_profile("retail", "1", preset=PRESET_CONTROL)
    ch = CallAudioChannel(profile)
    frame = np.arange(-320, 320, dtype=np.int16)
    out = ch.process_frame(frame, caller_is_speaking=True, agent_speaking_s=0.0)
    assert np.array_equal(out, frame)
