"""Sierra tau2-bench `regular` vs `control` acoustic channel & persona simulation (zero ElevenLabs).

Implements upstream `src/tau2/voice_config.py` and `src/tau2/user_simulation_voice_presets.py` defaults
in pure NumPy for deterministic, zero-click 40 ms real-time frame streaming:
- 8 kHz G.711 mu-law telephony (stateful 300-3400 Hz Butterworth bandpass + mu-law companding)
- Continuous background noise (15 dB SNR +/- 3 dB sinusoidal drift) from Sierra's 4 verified continuous WAVs
- Burst noise (1.0 events/min, -5 to +10 dB SNR) from Sierra's 5 verified burst WAVs
- Gilbert-Elliott frame drops (1% rate, 100-150 ms bursts) and dynamic muffling (20% chance, 1500 Hz, 500 ms)
- Multi-accent English caller voice rotation (10 Trelis voices across 7 accents)
- Pre-cached overlaid non-directed side speech (0.7/min) and listening backchannels during long agent turns
- Caller verbosity personas (`terse`, `regular`, `verbose`)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from fast_fixed_tau_voice.speech.audio_utils import INPUT_RATE

PRESET_REGULAR = "regular"
PRESET_CONTROL = "control"
SUPPORTED_PRESETS = (PRESET_REGULAR, PRESET_CONTROL)

# Built-in Trelis streaming-text-to-speech-1 English voices across 7 accents (US, UK, IE, AU, CA, IN, ZA)
REGULAR_ENGLISH_VOICES: tuple[str, ...] = (
    "en-us-female",
    "en-us-male",
    "en-gb-female",
    "en-gb-male",
    "en-ie-female",
    "en-ie-male",
    "en-au-female",
    "en-ca-male",
    "en-in-male",
    "en-za-male",
)
CONTROL_ENGLISH_VOICES: tuple[str, ...] = ("en-us-female", "en-us-male")

# Exact Sierra voice_config.py non-directed ambient phrases (lines 105-116)
NON_DIRECTED_PHRASES: tuple[str, ...] = (
    "Not now.",
    "Hold on a second.",
    "I'm on the phone.",
    "Just a minute.",
    "I don't know.",
    "Give me a moment.",
    "One second.",
    "I'll be right with you.",
    "Can you wait?",
    "Shh, quiet.",
)

BACKCHANNEL_PHRASES: tuple[str, ...] = (
    "Mm-hmm.",
    "Yeah.",
    "Okay.",
    "Right.",
    "Uh-huh.",
)

ENVIRONMENT_PRESETS: dict[str, dict[str, tuple[str, ...]]] = {
    "indoor": {
        "continuous": (
            "people_talking.wav",
            "medium_size_room_tv_news_iphone_mic.wav",
        ),
        "bursts": (
            "ringing_phone.wav",
            "dog_bark.wav",
        ),
    },
    "outdoor": {
        "continuous": (
            "busy_street_iphone_mic.wav",
            "street_and_metro_station_iphone_mic.wav",
        ),
        "bursts": (
            "car_horn.wav",
            "engine_idling.wav",
            "siren.wav",
        ),
    },
}

VERBOSITY_INSTRUCTIONS: dict[str, str] = {
    "terse": "Speaking style: Be brief and direct — answer in short phrases or one crisp sentence.",
    "regular": "Speaking style: Speak naturally in 1 to 2 conversational sentences per turn.",
    "verbose": "Speaking style: Be conversational and slightly chatty (2 to 3 natural sentences per turn), while staying focused on your goals.",
}

# Upstream voice_config.py constants
SNR_SPEECH_REFERENCE_RMS = 3000.0
NOISE_SNR_DB = 15.0
NOISE_SNR_DRIFT_DB = 3.0
NOISE_VARIATION_SPEED_HZ = 0.05  # slow drift period ~20 s
BURST_EVENTS_PER_MIN = 1.0
BURST_SNR_RANGE_DB = (-5.0, 10.0)
SIDE_SPEECH_EVENTS_PER_MIN = 0.7
BACKCHANNEL_MIN_AGENT_S = 3.0
BACKCHANNEL_POISSON_RATE_HZ = 1.0 / 10.0
BACKCHANNEL_COOLDOWN_S = 10.0
FRAME_DROP_RATE = 0.01
FRAME_DROP_MIN_S = 0.10
FRAME_DROP_MAX_S = 0.16
MUFFLE_PROBABILITY = 0.20
MUFFLE_DURATION_S = 0.50


@dataclass(frozen=True)
class CallAudioProfile:
    preset: str
    seed: int
    caller_voice: str
    verbosity: str
    env_preset: str | None = None
    bg_noise_name: str | None = None
    burst_names: tuple[str, ...] = ()
    telephony_8k: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "seed": self.seed,
            "caller_voice": self.caller_voice,
            "verbosity": self.verbosity,
            "env_preset": self.env_preset,
            "bg_noise_name": self.bg_noise_name,
            "burst_names": list(self.burst_names),
            "telephony_8k": self.telephony_8k,
        }


def _stable_seed(domain: str, task_id: str, preset: str, trial_index: int) -> int:
    digest = hashlib.sha256(f"{domain}|{task_id}|{preset}|{trial_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def sample_call_profile(
    domain: str,
    task_id: str,
    *,
    preset: str = PRESET_REGULAR,
    trial_index: int = 0,
    explicit_voice: str | None = None,
    channel_override: str | None = None,
) -> CallAudioProfile:
    """Deterministically sample voice, accent, verbosity, and noise environment for a task."""
    if preset not in SUPPORTED_PRESETS:
        raise ValueError(f"Unsupported preset '{preset}'. Expected one of {SUPPORTED_PRESETS}.")
    seed = _stable_seed(domain, task_id, preset, trial_index)
    rng = np.random.default_rng(seed)

    if preset == PRESET_CONTROL:
        voice = explicit_voice or CONTROL_ENGLISH_VOICES[int(rng.integers(0, len(CONTROL_ENGLISH_VOICES)))]
        telephony = channel_override == "telephony-8k"
        return CallAudioProfile(
            preset=PRESET_CONTROL,
            seed=seed,
            caller_voice=voice,
            verbosity="regular",
            env_preset=None,
            bg_noise_name=None,
            burst_names=(),
            telephony_8k=telephony,
        )

    # PRESET_REGULAR: full Sierra voice-v2 acoustic + accent + verbosity diversity
    voice = explicit_voice or REGULAR_ENGLISH_VOICES[int(rng.integers(0, len(REGULAR_ENGLISH_VOICES)))]
    verb_keys = ("terse", "regular", "verbose")
    verbosity = verb_keys[int(rng.integers(0, len(verb_keys)))]
    env_name = "indoor" if int(rng.integers(0, 2)) == 0 else "outdoor"
    env_cfg = ENVIRONMENT_PRESETS[env_name]
    bg_name = env_cfg["continuous"][int(rng.integers(0, len(env_cfg["continuous"])))]
    telephony = channel_override != "clean-16k"
    return CallAudioProfile(
        preset=PRESET_REGULAR,
        seed=seed,
        caller_voice=voice,
        verbosity=verbosity,
        env_preset=env_name,
        bg_noise_name=bg_name,
        burst_names=env_cfg["bursts"],
        telephony_8k=telephony,
    )


class _Biquad:
    """Stateful 2nd-order IIR filter (direct-form-II transposed) for click-free streaming across 40 ms frames."""

    def __init__(self, b0: float, b1: float, b2: float, a1: float, a2: float) -> None:
        self.b0, self.b1, self.b2 = b0, b1, b2
        self.a1, self.a2 = a1, a2
        self.z1 = 0.0
        self.z2 = 0.0

    @classmethod
    def lowpass(cls, cutoff_hz: float, sample_rate: float = INPUT_RATE, q: float = 0.70710678) -> _Biquad:
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        b0 = (1.0 - cos_w0) * 0.5 / a0
        b1 = (1.0 - cos_w0) / a0
        b2 = b0
        a1 = (-2.0 * cos_w0) / a0
        a2 = (1.0 - alpha) / a0
        return cls(b0, b1, b2, a1, a2)

    @classmethod
    def highpass(cls, cutoff_hz: float, sample_rate: float = INPUT_RATE, q: float = 0.70710678) -> _Biquad:
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * q)
        a0 = 1.0 + alpha
        b0 = (1.0 + cos_w0) * 0.5 / a0
        b1 = -(1.0 + cos_w0) / a0
        b2 = b0
        a1 = (-2.0 * cos_w0) / a0
        a2 = (1.0 - alpha) / a0
        return cls(b0, b1, b2, a1, a2)

    def process(self, x: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        z1, z2 = self.z1, self.z2
        out = np.empty(x.size, dtype=np.float64)
        for i in range(x.size):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            out[i] = yi
        self.z1, self.z2 = z1, z2
        return out


def _rms(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))


def _ulaw_quantize_16k(x: np.ndarray) -> np.ndarray:
    """Apply 8 kHz downsampling + G.711 mu-law quantization + 16 kHz linear interpolation."""
    if x.size < 2:
        return x
    # Decimate 2:1 (16k -> 8k) after telephony 3400 Hz LPF already removed >4 kHz energy
    x8 = x[::2]
    mu = 255.0
    norm = np.clip(x8 / 32768.0, -1.0, 1.0)
    enc = np.sign(norm) * np.log1p(mu * np.abs(norm)) / np.log1p(mu)
    q = np.round(enc * 127.0) / 127.0
    dec = np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0) * 32768.0
    # Upsample 1:2 back to 16 kHz with linear interpolation
    out = np.empty(x.size, dtype=np.float64)
    out[0::2] = dec[: (x.size + 1) // 2]
    if dec.size > 1:
        mid = 0.5 * (dec[:-1] + dec[1:])
        n_odd = x.size // 2
        out[1 : 1 + 2 * min(n_odd, mid.size) : 2] = mid[:n_odd]
        if n_odd > mid.size:
            out[-1] = dec[-1]
    else:
        out[1::2] = dec[0]
    return out


class CallAudioChannel:
    """Stateful real-time outbound audio processor for one live voice call (40 ms frames at 16 kHz)."""

    def __init__(
        self,
        profile: CallAudioProfile,
        *,
        bg_noise_pcm: np.ndarray | None = None,
        burst_clips: list[np.ndarray] | None = None,
        side_speech_clips: list[np.ndarray] | None = None,
        backchannel_clips: list[np.ndarray] | None = None,
    ) -> None:
        self.profile = profile
        self.rng = np.random.default_rng(profile.seed + 17)
        self.enabled_effects = profile.preset == PRESET_REGULAR

        # Pre-normalize continuous noise so gain = 10^(-snr/20) * SNR_SPEECH_REFERENCE_RMS
        self._bg_noise: np.ndarray | None = None
        self._bg_pos = 0
        if self.enabled_effects and bg_noise_pcm is not None and bg_noise_pcm.size > 0:
            r = max(_rms(bg_noise_pcm), 1e-6)
            self._bg_noise = bg_noise_pcm.astype(np.float64) / r
            self._bg_pos = int(self.rng.integers(0, self._bg_noise.size))

        self._burst_clips: list[np.ndarray] = []
        if self.enabled_effects and burst_clips:
            for c in burst_clips:
                r = _rms(c)
                if r >= 100.0:
                    self._burst_clips.append(c.astype(np.float64) / r)

        self._side_clips: list[np.ndarray] = [
            c.astype(np.float64) for c in (side_speech_clips or []) if c.size > 0
        ]
        self._bc_clips: list[np.ndarray] = [
            c.astype(np.float64) for c in (backchannel_clips or []) if c.size > 0
        ]

        # Active overlay queues: list of (samples_float64, cursor, gain)
        self._active_overlays: list[list[Any]] = []
        self._drop_remaining_samples = 0
        self._muffle_remaining_samples = 0
        self._total_samples = 0
        self._last_bc_s = -100.0

        # Stateful filters (click-free across 40 ms frames)
        self._hpf_300 = _Biquad.highpass(300.0, INPUT_RATE)
        self._lpf_3400 = _Biquad.lowpass(3400.0, INPUT_RATE)
        self._lpf_muffle = _Biquad.lowpass(1500.0, INPUT_RATE)

        # Telemetry counters
        self.burst_events = 0
        self.side_speech_events = 0
        self.backchannels_sent = 0
        self.frame_drop_events = 0
        self.muffle_events = 0

    def notify_new_caller_utterance(self) -> None:
        """Called when the caller begins speaking a new utterance (rolls 20% dynamic muffling chance)."""
        if self.enabled_effects and float(self.rng.random()) < MUFFLE_PROBABILITY:
            self._muffle_remaining_samples = int(MUFFLE_DURATION_S * INPUT_RATE)
            self.muffle_events += 1

    def _pull_bg(self, n: int) -> np.ndarray:
        assert self._bg_noise is not None
        out = np.empty(n, dtype=np.float64)
        rem = n
        dst = 0
        size = self._bg_noise.size
        while rem > 0:
            take = min(rem, size - self._bg_pos)
            out[dst : dst + take] = self._bg_noise[self._bg_pos : self._bg_pos + take]
            self._bg_pos = (self._bg_pos + take) % size
            dst += take
            rem -= take
        return out

    def process_frame(
        self,
        frame_16k: np.ndarray,
        *,
        caller_is_speaking: bool = False,
        agent_speaking_s: float = 0.0,
    ) -> np.ndarray:
        """Transform one 40 ms mono int16 frame before sending over the agent WebSocket."""
        n = frame_16k.size
        if n == 0:
            return frame_16k

        # Control preset without telephony: exact pass-through
        if not self.enabled_effects and not self.profile.telephony_8k:
            self._total_samples += n
            return frame_16k

        frame_s = n / float(INPUT_RATE)
        now_s = self._total_samples / float(INPUT_RATE)
        self._total_samples += n
        x = frame_16k.astype(np.float64)

        if self.enabled_effects:
            # 1. Dynamic muffling on active caller speech (1500 Hz lowpass for 500 ms)
            if caller_is_speaking and self._muffle_remaining_samples > 0:
                take = min(n, self._muffle_remaining_samples)
                muffled = self._lpf_muffle.process(x[:take])
                x[:take] = muffled
                self._muffle_remaining_samples -= take

            # 2. Continuous background noise (15 dB SNR +/- 3 dB sinusoidal drift)
            if self._bg_noise is not None:
                snr_db = NOISE_SNR_DB + NOISE_SNR_DRIFT_DB * math.sin(2.0 * math.pi * NOISE_VARIATION_SPEED_HZ * now_s)
                noise_rms = SNR_SPEECH_REFERENCE_RMS * (10.0 ** (-snr_db / 20.0))
                x = x + self._pull_bg(n) * noise_rms

            # 3. Burst noise (1.0/min, -5 to +10 dB SNR)
            if self._burst_clips and float(self.rng.random()) < (BURST_EVENTS_PER_MIN / 60.0) * frame_s:
                clip = self._burst_clips[int(self.rng.integers(0, len(self._burst_clips)))]
                snr_db = float(self.rng.uniform(BURST_SNR_RANGE_DB[0], BURST_SNR_RANGE_DB[1]))
                gain = SNR_SPEECH_REFERENCE_RMS * (10.0 ** (-snr_db / 20.0))
                self._active_overlays.append([clip, 0, gain])
                self.burst_events += 1

            # 4. Non-directed side speech (0.7/min) when caller is not actively speaking a main turn
            if (
                not caller_is_speaking
                and self._side_clips
                and not self._active_overlays
                and now_s >= 4.0
                and float(self.rng.random()) < (SIDE_SPEECH_EVENTS_PER_MIN / 60.0) * frame_s
            ):
                clip = self._side_clips[int(self.rng.integers(0, len(self._side_clips)))]
                # Slightly softer (-4 dB) as if speaking slightly off-axis / to someone nearby
                self._active_overlays.append([clip, 0, 0.63])
                self.side_speech_events += 1

            # 5. Listening backchannels while agent has been speaking >= 3.0 s
            if (
                not caller_is_speaking
                and self._bc_clips
                and agent_speaking_s >= BACKCHANNEL_MIN_AGENT_S
                and (now_s - self._last_bc_s) >= BACKCHANNEL_COOLDOWN_S
                and float(self.rng.random()) < BACKCHANNEL_POISSON_RATE_HZ * frame_s
            ):
                clip = self._bc_clips[int(self.rng.integers(0, len(self._bc_clips)))]
                self._active_overlays.append([clip, 0, 0.85])
                self._last_bc_s = now_s
                self.backchannels_sent += 1

            # Mix active overlays
            if self._active_overlays:
                still_active: list[list[Any]] = []
                for ov in self._active_overlays:
                    clip, pos, gain = ov
                    take = min(n, clip.size - pos)
                    if take > 0:
                        x[:take] += clip[pos : pos + take] * gain
                        pos += take
                    if pos < clip.size:
                        ov[1] = pos
                        still_active.append(ov)
                self._active_overlays = still_active

            # 6. Gilbert-Elliott frame drops (~1% drop rate in 100-160 ms bursts)
            if self._drop_remaining_samples > 0:
                take = min(n, self._drop_remaining_samples)
                x[:take] = 0.0
                self._drop_remaining_samples -= take
            else:
                avg_burst_s = 0.5 * (FRAME_DROP_MIN_S + FRAME_DROP_MAX_S)
                start_prob = (FRAME_DROP_RATE / avg_burst_s) * frame_s
                if float(self.rng.random()) < start_prob:
                    dur_s = float(self.rng.uniform(FRAME_DROP_MIN_S, FRAME_DROP_MAX_S))
                    self._drop_remaining_samples = int(dur_s * INPUT_RATE)
                    take = min(n, self._drop_remaining_samples)
                    x[:take] = 0.0
                    self._drop_remaining_samples -= take
                    self.frame_drop_events += 1

        # 7. Telephony 8 kHz bandpass (300-3400 Hz) + G.711 mu-law quantization
        if self.profile.telephony_8k:
            x = self._hpf_300.process(x)
            x = self._lpf_3400.process(x)
            x = _ulaw_quantize_16k(x * 0.9)

        return np.clip(np.rint(x), -32768, 32767).astype(np.int16)

    def stats(self) -> dict[str, Any]:
        return {
            **self.profile.to_dict(),
            "burst_events": self.burst_events,
            "side_speech_events": self.side_speech_events,
            "backchannels_sent": self.backchannels_sent,
            "frame_drop_events": self.frame_drop_events,
            "muffle_events": self.muffle_events,
        }


async def prepare_regular_overlay_clips(
    speech_backend: Any,
    voice: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Pre-synthesize (and disk-cache) non-directed side speech and backchannel clips for `voice`."""
    # Sample 4 deterministic side-speech phrases + 3 backchannels per voice (cached on disk by SHA-256!)
    side_clips: list[np.ndarray] = []
    for phrase in NON_DIRECTED_PHRASES[:4]:
        pcm = await speech_backend.synthesize_16k(phrase, voice=voice)
        if pcm.size > 0:
            side_clips.append(pcm)
    bc_clips: list[np.ndarray] = []
    for phrase in BACKCHANNEL_PHRASES[:3]:
        pcm = await speech_backend.synthesize_16k(phrase, voice=voice)
        if pcm.size > 0:
            bc_clips.append(pcm)
    return side_clips, bc_clips
