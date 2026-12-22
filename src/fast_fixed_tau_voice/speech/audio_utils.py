"""Pure-NumPy audio utilities: resampling, WAV encoding/decoding, dBFS, SHA-256, and optional telephony filter."""

from __future__ import annotations

import hashlib
import io
import os
import re
import uuid
import wave
from pathlib import Path

import numpy as np

INPUT_RATE = 16_000
OUTPUT_RATE = 24_000


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via temp file + os.replace so concurrent workers never read partial WAVs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def pcm_sha256(pcm: bytes | np.ndarray) -> str:
    raw = pcm.astype(np.int16, copy=False).tobytes() if isinstance(pcm, np.ndarray) else pcm
    return hashlib.sha256(raw).hexdigest()


def format_for_tts(text: str) -> str:
    """Format dense alphanumeric codes and underscore IDs for clear spoken TTS pronunciation.

    Leaves emails, currency ($1,166.98), dates (04/17/1979), phone numbers, and normal prose untouched
    (which Trelis streaming-text-to-speech-1-en already pronounces verbatim), while spacing out
    dense order/reservation codes (e.g. '#W2378156' -> 'W, 2 3 7 8 1 5 6', 'EUJUY6' -> 'E, U, J, U, Y, 6')
    and underscore IDs (e.g. 'lucas_brown_4047' -> 'lucas, underscore, brown, underscore, 4 0 4 7').
    """
    if not text:
        return ""

    # 1. Underscore user IDs like `lucas_brown_4047` -> `lucas, underscore, brown, underscore, 4 0 4 7`
    def _repl_uid(m: re.Match[str]) -> str:
        parts = m.group(0).split("_")
        spoken_parts = [" ".join(p) if p.isdigit() and len(p) >= 3 else p for p in parts]
        return ", underscore, ".join(spoken_parts)

    out = re.sub(r"(?<![@\w])[a-zA-Z]+(?:_[a-zA-Z0-9]+)+(?![@\w])", _repl_uid, text)

    # 2. Order IDs like `#W2378156` or `W2378156` -> `W, 2 3 7 8 1 5 6`
    def _repl_order(m: re.Match[str]) -> str:
        prefix = m.group(1)
        digits = " ".join(m.group(2))
        return f"{prefix}, {digits}"

    out = re.sub(r"#?([A-Z])(\d{5,})\b", _repl_order, out)

    # 3. Dense 5-10 char uppercase alphanumeric reservation/reference codes containing BOTH letters and digits
    #    (e.g. `EUJUY6`, `XEHM4B`, `4OG6T3`, `MSJ4OA`, `KC18K6`) -> `E, U, J, U, Y, 6`
    def _repl_code(m: re.Match[str]) -> str:
        tok = m.group(0)
        if any(c.isdigit() for c in tok) and any(c.isupper() for c in tok):
            return ", ".join(tok)
        return tok

    out = re.sub(r"(?<![@\w/-])\b[A-Z0-9]{5,10}\b(?![@\w/-]|\.\w)", _repl_code, out)
    return out


def level_dbfs(pcm: bytes | np.ndarray) -> float:
    arr = np.frombuffer(pcm, dtype=np.int16) if isinstance(pcm, (bytes, bytearray)) else pcm
    if arr.size == 0:
        return -120.0
    peak = float(np.abs(arr.astype(np.float32)).max()) / 32768.0
    return float(20.0 * np.log10(max(peak, 1e-9)))


def trim_silence_pcm16(
    pcm: np.ndarray,
    *,
    sample_rate: int = OUTPUT_RATE,
    threshold_dbfs: float = -42.0,
    pad_s: float = 0.2,
) -> np.ndarray:
    """Trim leading and trailing silence so ASR only processes active speech (faster & cheaper)."""
    if pcm.size == 0:
        return pcm
    thresh = int(32768.0 * (10.0 ** (threshold_dbfs / 20.0)))
    idx = np.flatnonzero(np.abs(pcm.astype(np.int32)) > thresh)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int16)
    pad = int(pad_s * sample_rate)
    start = max(0, int(idx[0]) - pad)
    end = min(pcm.size, int(idx[-1]) + 1 + pad)
    return pcm[start:end]


def resample_pcm16(pcm: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """High-quality linear/polyphase resampling of mono int16 PCM."""
    if src_rate == dst_rate or pcm.size == 0:
        return pcm.astype(np.int16, copy=False)
    x = pcm.astype(np.float64)
    # Apply simple windowed-sinc anti-aliasing lowpass when downsampling
    if dst_rate < src_rate:
        cutoff = 0.45 * (dst_rate / src_rate)
        taps = 33
        n = np.arange(taps) - (taps - 1) / 2.0
        h = np.sinc(2.0 * cutoff * n) * np.hamming(taps)
        h /= h.sum()
        x = np.convolve(x, h, mode="same")
    dst_len = max(1, int(round(x.size * dst_rate / src_rate)))
    src_pos = np.linspace(0.0, max(0, x.size - 1), num=dst_len, dtype=np.float64)
    out = np.interp(src_pos, np.arange(x.size, dtype=np.float64), x)
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


def apply_telephony_8k_filter(pcm_16k: np.ndarray, *, snr_db: float | None = None, seed: int = 0) -> np.ndarray:
    """Optional PSTN telephony stress filter: 16 kHz -> 8 kHz μ-law companding -> 16 kHz."""
    if pcm_16k.size == 0:
        return pcm_16k
    pcm_8k = resample_pcm16(pcm_16k, INPUT_RATE, 8_000)
    # G.711 μ-law quantization (mu = 255)
    mu = 255.0
    norm = np.clip(pcm_8k.astype(np.float64) / 32768.0, -1.0, 1.0)
    encoded = np.sign(norm) * np.log1p(mu * np.abs(norm)) / np.log1p(mu)
    quantized = np.round(encoded * 127.0) / 127.0
    decoded = np.sign(quantized) * (1.0 / mu) * ((1.0 + mu) ** np.abs(quantized) - 1.0)
    out_8k = np.clip(np.rint(decoded * 32768.0), -32768, 32767).astype(np.int16)
    out_16k = resample_pcm16(out_8k, 8_000, INPUT_RATE)
    if snr_db is not None and out_16k.size > 0:
        rng = np.random.default_rng(seed)
        sig_power = float(np.mean(out_16k.astype(np.float64) ** 2)) + 1e-6
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=out_16k.size)
        out_16k = np.clip(np.rint(out_16k.astype(np.float64) + noise), -32768, 32767).astype(np.int16)
    return out_16k


def pcm16_to_wav_bytes(pcm: np.ndarray | bytes, sample_rate: int = INPUT_RATE, channels: int = 1) -> bytes:
    raw = pcm.astype(np.int16, copy=False).tobytes() if isinstance(pcm, np.ndarray) else pcm
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def wav_bytes_to_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit")
    arr = np.frombuffer(frames, dtype=np.int16)
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1).astype(np.int16)
    return arr.copy(), sr


def read_wav_pcm16(path: Path) -> tuple[np.ndarray, int]:
    return wav_bytes_to_pcm16(path.read_bytes())


def save_dual_channel_wav(
    path: Path,
    caller_16k: np.ndarray,
    agent_24k: np.ndarray,
    *,
    sample_rate: int = INPUT_RATE,
) -> None:
    """Save stereo WAV (L=caller, R=agent) at `sample_rate` for human listening and audit inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    left = caller_16k.astype(np.int16, copy=False)
    right = resample_pcm16(agent_24k, OUTPUT_RATE, sample_rate)
    length = max(left.size, right.size)
    if length == 0:
        length = 1
    stereo = np.zeros((length, 2), dtype=np.int16)
    if left.size:
        stereo[: left.size, 0] = left
    if right.size:
        stereo[: right.size, 1] = right
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())
