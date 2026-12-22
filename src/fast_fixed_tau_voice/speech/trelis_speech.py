"""Trelis API speech backend (TTS + ASR) with content-hashed disk cache and zero ElevenLabs dependency.

Defaults to Trelis's always-on English speech services:
- TTS: `POST /v1/audio/speech` (`streaming-text-to-speech-1-en`, 24 kHz native -> resampled to 16 kHz PCM)
- ASR: `POST /v1/audio/transcriptions` (`streaming-transcription-1` or `single-speaker-transcription-1`, sync)

Also includes a `MockSpeechBackend` for zero-cost offline CI runs with `MockAgentSocket`.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np

from fast_fixed_tau_voice.speech.audio_utils import (
    INPUT_RATE,
    apply_telephony_8k_filter,
    atomic_write_bytes,
    format_for_tts,
    pcm16_to_wav_bytes,
    resample_pcm16,
    wav_bytes_to_pcm16,
)
from fast_fixed_tau_voice.upstream import DEFAULT_CACHE_ROOT


class SpeechBackend(Protocol):
    async def synthesize_16k(self, text: str, *, voice: str | None = None) -> np.ndarray: ...
    async def transcribe(self, pcm: np.ndarray, *, sample_rate: int = 24_000) -> str: ...
    async def aclose(self) -> None: ...
    def stats(self) -> dict[str, Any]: ...


class TrelisSpeechBackend:
    """High-concurrency async Trelis API TTS + ASR client with persistent disk caching."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        tts_model: str = "streaming-text-to-speech-1-en",
        asr_model: str = "streaming-transcription-1",
        voice: str | None = None,
        channel: str = "clean-16k",
        cache_dir: Path | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = (
            api_key or os.environ.get("TRELIS_API_KEY") or os.environ.get("TRELIS_COM_API_KEY") or ""
        ).strip()
        if not self.api_key:
            raise RuntimeError("Missing TRELIS_API_KEY. Set TRELIS_API_KEY or use --speech-backend local.")
        self.base_url = (base_url or os.environ.get("TRELIS_API_BASE_URL") or "https://api.trelis.com").rstrip("/")
        self.tts_model = tts_model
        self.asr_model = asr_model
        self.voice = voice
        self.channel = channel
        self.max_retries = max_retries
        self.cache_dir = (cache_dir or (DEFAULT_CACHE_ROOT / "tts_cache")).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {self.api_key}"},
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
        )
        self.tts_calls = 0
        self.tts_cache_hits = 0
        self.tts_audio_s = 0.0
        self.asr_calls = 0
        self.asr_audio_s = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    def _cache_path(self, text: str, voice: str | None) -> Path:
        key = hashlib.sha256(
            f"trelis|{self.tts_model}|{voice or ''}|{self.channel}|{text}".encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.wav"

    async def synthesize_16k(self, text: str, *, voice: str | None = None) -> np.ndarray:
        cleaned = format_for_tts(text.strip())
        if not cleaned:
            return np.zeros(0, dtype=np.int16)
        v = voice or self.voice
        cpath = self._cache_path(cleaned, v)
        if cpath.is_file():
            try:
                pcm, sr = wav_bytes_to_pcm16(cpath.read_bytes())
                self.tts_cache_hits += 1
                return resample_pcm16(pcm, sr, INPUT_RATE)
            except Exception:
                # Corrupted or incomplete cached WAV: regenerate atomically below.
                pass

        payload: dict[str, Any] = {
            "model": self.tts_model,
            "text": cleaned,
            "response_format": "wav",
        }
        if v:
            payload["voice"] = v

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await self._client.post(f"{self.base_url}/v1/audio/speech", json=payload)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable TTS status {resp.status_code}: {resp.text[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                pcm, sr = wav_bytes_to_pcm16(resp.content)
                pcm_16k = resample_pcm16(pcm, sr, INPUT_RATE)
                if self.channel == "telephony-8k":
                    pcm_16k = apply_telephony_8k_filter(pcm_16k)
                self.tts_calls += 1
                self.tts_audio_s += pcm_16k.size / float(INPUT_RATE)
                atomic_write_bytes(cpath, pcm16_to_wav_bytes(pcm_16k, INPUT_RATE))
                return pcm_16k
            except (TimeoutError, httpx.HTTPError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(10.0, 0.75 * (2 ** (attempt - 1))))
                    continue
                break
        raise RuntimeError(f"Trelis TTS failed after {self.max_retries} attempts: {last_exc}") from last_exc

    async def transcribe(self, pcm: np.ndarray, *, sample_rate: int = 24_000) -> str:
        if pcm.size == 0:
            return ""
        pcm_16k = resample_pcm16(pcm, sample_rate, INPUT_RATE)
        dur_s = pcm_16k.size / float(INPUT_RATE)
        if dur_s < 0.08:
            return ""
        wav = pcm16_to_wav_bytes(pcm_16k, INPUT_RATE)

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = await self._client.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    data={"model": self.asr_model, "response_format": "json"},
                    files={"file": ("turn.wav", wav, "audio/wav")},
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Retryable ASR status {resp.status_code}: {resp.text[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                if resp.status_code == 202 and data.get("status_url"):
                    data = await self._poll_transcription_job(str(data["status_url"]))
                self.asr_calls += 1
                self.asr_audio_s += dur_s
                return str(data.get("text") or "").strip()
            except (TimeoutError, httpx.HTTPError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(min(10.0, 0.75 * (2 ** (attempt - 1))))
                    continue
                break
        raise RuntimeError(f"Trelis ASR failed after {self.max_retries} attempts: {last_exc}") from last_exc

    async def _poll_transcription_job(self, status_url: str, *, max_wait_s: float = 120.0) -> dict[str, Any]:
        waited = 0.0
        while waited < max_wait_s:
            r = await self._client.get(status_url)
            r.raise_for_status()
            job = r.json()
            st = job.get("status")
            if st == "completed":
                art = next((a for a in (job.get("artifacts") or []) if a.get("name") == "transcript.json"), None)
                if art and art.get("api_url"):
                    tr = await self._client.get(str(art["api_url"]), follow_redirects=True)
                    tr.raise_for_status()
                    return tr.json()
                return job
            if st == "failed":
                raise RuntimeError(f"Async transcription job failed: {job.get('error')}")
            await asyncio.sleep(1.5)
            waited += 1.5
        raise TimeoutError(f"Async transcription job timed out after {max_wait_s}s")

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "trelis",
            "base_url": self.base_url,
            "tts_model": self.tts_model,
            "asr_model": self.asr_model,
            "tts_calls": self.tts_calls,
            "tts_cache_hits": self.tts_cache_hits,
            "tts_audio_s": round(self.tts_audio_s, 2),
            "asr_calls": self.asr_calls,
            "asr_audio_s": round(self.asr_audio_s, 2),
        }


class MockSpeechBackend:
    """Zero-network deterministic speech backend for fast offline CI tests."""

    def __init__(self) -> None:
        self.tts_calls = 0
        self.asr_calls = 0

    async def synthesize_16k(self, text: str, *, voice: str | None = None) -> np.ndarray:
        self.tts_calls += 1
        # 160 ms 300 Hz tone so voice-activity detectors see audible speech
        n = int(INPUT_RATE * 0.16)
        t = np.arange(n, dtype=np.float64) / INPUT_RATE
        return np.clip(np.rint(0.2 * 32767.0 * np.sin(2.0 * np.pi * 300.0 * t)), -32768, 32767).astype(np.int16)

    async def transcribe(self, pcm: np.ndarray, *, sample_rate: int = 24_000) -> str:
        self.asr_calls += 1
        return ""

    async def aclose(self) -> None:
        return None

    def stats(self) -> dict[str, Any]:
        return {"backend": "mock", "tts_calls": self.tts_calls, "asr_calls": self.asr_calls}
