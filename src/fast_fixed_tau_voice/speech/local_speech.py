"""Local Apache-2.0 GPU speech client and optional FastAPI server launcher.

Supports running `fast-fixed-tau-voice` 100% locally with zero hosted speech API dependencies using
Trelis Apache-2.0 weights (`Trelis/streaming-text-to-speech-1-en` and `Trelis/streaming-transcription-1`)
or any OpenAI-compatible `/v1/audio/speech` + `/v1/audio/transcriptions` server (e.g. Kokoro, Speaches, vLLM).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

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


class LocalSpeechBackend:
    """OpenAI-compatible speech client targeting a local GPU TTS + ASR server."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        tts_url: str | None = None,
        asr_url: str | None = None,
        tts_model: str = "Trelis/streaming-text-to-speech-1-en",
        asr_model: str = "Trelis/streaming-transcription-1",
        voice: str = "default",
        api_key: str | None = None,
        channel: str = "clean-16k",
        cache_dir: Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        root = (base_url or os.environ.get("FAST_FIXED_TAU_LOCAL_SPEECH_URL") or "http://127.0.0.1:8100").rstrip("/")
        self.tts_endpoint = tts_url or f"{root}/v1/audio/speech"
        self.asr_endpoint = asr_url or f"{root}/v1/audio/transcriptions"
        self.tts_model = tts_model
        self.asr_model = asr_model
        self.voice = voice
        self.api_key = api_key or os.environ.get("FAST_FIXED_TAU_LOCAL_SPEECH_API_KEY") or ""
        self.channel = channel
        self.cache_dir = (cache_dir or (DEFAULT_CACHE_ROOT / "tts_cache")).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout_s, headers=headers)
        self.tts_calls = 0
        self.tts_cache_hits = 0
        self.asr_calls = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    def _cache_path(self, text: str, voice: str) -> Path:
        key = hashlib.sha256(f"local|{self.tts_model}|{voice}|{self.channel}|{text}".encode()).hexdigest()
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
                pass

        resp = await self._client.post(
            self.tts_endpoint,
            json={
                "model": self.tts_model,
                "input": cleaned,
                "text": cleaned,
                "voice": v,
                "response_format": "wav",
            },
        )
        resp.raise_for_status()
        self.tts_calls += 1
        pcm, sr = wav_bytes_to_pcm16(resp.content)
        pcm_16k = resample_pcm16(pcm, sr, INPUT_RATE)
        if self.channel == "telephony-8k":
            pcm_16k = apply_telephony_8k_filter(pcm_16k)
        atomic_write_bytes(cpath, pcm16_to_wav_bytes(pcm_16k, INPUT_RATE))
        return pcm_16k

    async def transcribe(self, pcm: np.ndarray, *, sample_rate: int = 24_000) -> str:
        if pcm.size == 0:
            return ""
        pcm_16k = resample_pcm16(pcm, sample_rate, INPUT_RATE)
        wav = pcm16_to_wav_bytes(pcm_16k, INPUT_RATE)
        resp = await self._client.post(
            self.asr_endpoint,
            data={"model": self.asr_model, "response_format": "json"},
            files={"file": ("turn.wav", wav, "audio/wav")},
        )
        resp.raise_for_status()
        self.asr_calls += 1
        data = resp.json()
        return str(data.get("text") or "").strip()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "local",
            "tts_endpoint": self.tts_endpoint,
            "asr_endpoint": self.asr_endpoint,
            "tts_model": self.tts_model,
            "asr_model": self.asr_model,
            "tts_calls": self.tts_calls,
            "tts_cache_hits": self.tts_cache_hits,
            "asr_calls": self.asr_calls,
        }


def run_local_speech_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8100,
    tts_model: str = "Trelis/streaming-text-to-speech-1-en",
    asr_model: str = "Trelis/streaming-transcription-1",
) -> None:
    """Launch a local OpenAI-compatible FastAPI server hosting Apache-2.0 Trelis TTS & ASR weights.

    Requires `uv sync --extra local` (FastAPI, uvicorn, torch, transformers/soundfile) and a CUDA GPU.
    """
    try:
        import uvicorn
        from fastapi import FastAPI, File, Form, UploadFile
        from fastapi.responses import Response
    except ImportError as exc:
        raise SystemExit(
            "Local speech server requires optional dependencies. Install with: uv sync --extra local"
        ) from exc

    app = FastAPI(title="fast-fixed-tau-voice Local Apache-2.0 Speech Server")
    state: dict[str, Any] = {}

    def _load_models() -> None:
        if state.get("loaded"):
            return
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Install `transformers` and `accelerate` (or point --local-speech-url to your existing "
                "vLLM / Speaches / Kokoro OpenAI-compatible audio server)."
            ) from exc
        state["asr"] = pipeline("automatic-speech-recognition", model=asr_model, device_map="auto")
        state["tts"] = pipeline("text-to-speech", model=tts_model, device_map="auto")
        state["loaded"] = True

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "tts_model": tts_model, "asr_model": asr_model, "loaded": bool(state.get("loaded"))}

    @app.post("/v1/audio/speech")
    async def speech(body: dict[str, Any]) -> Response:
        _load_models()
        text = str(body.get("input") or body.get("text") or "").strip()
        out = state["tts"](text)
        audio = np.asarray(out["audio"], dtype=np.float32).squeeze()
        sr = int(out["sampling_rate"])
        pcm = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype(np.int16)
        return Response(content=pcm16_to_wav_bytes(pcm, sr), media_type="audio/wav")

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),  # noqa: B008
        model: str = Form(default=asr_model),  # noqa: B008
    ) -> dict[str, Any]:
        _load_models()
        raw = await file.read()
        pcm, sr = wav_bytes_to_pcm16(raw)
        audio_f32 = pcm.astype(np.float32) / 32768.0
        res = state["asr"]({"array": audio_f32, "sampling_rate": sr})
        return {"text": str(res.get("text") or "").strip(), "model": model}

    uvicorn.run(app, host=host, port=port)
