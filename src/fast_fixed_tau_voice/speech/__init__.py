"""Speech backends (Trelis API default and Apache-2.0 local GPU server)."""

from fast_fixed_tau_voice.speech.audio_utils import (
    INPUT_RATE,
    OUTPUT_RATE,
    apply_telephony_8k_filter,
    level_dbfs,
    pcm16_to_wav_bytes,
    pcm_sha256,
    read_wav_pcm16,
    resample_pcm16,
    save_dual_channel_wav,
    wav_bytes_to_pcm16,
)
from fast_fixed_tau_voice.speech.local_speech import LocalSpeechBackend
from fast_fixed_tau_voice.speech.trelis_speech import SpeechBackend, TrelisSpeechBackend

__all__ = [
    "INPUT_RATE",
    "OUTPUT_RATE",
    "LocalSpeechBackend",
    "SpeechBackend",
    "TrelisSpeechBackend",
    "apply_telephony_8k_filter",
    "level_dbfs",
    "pcm16_to_wav_bytes",
    "pcm_sha256",
    "read_wav_pcm16",
    "resample_pcm16",
    "save_dual_channel_wav",
    "wav_bytes_to_pcm16",
]
