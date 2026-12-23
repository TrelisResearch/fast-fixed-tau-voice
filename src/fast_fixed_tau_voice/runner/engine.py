"""High-concurrency async voice runner: LPT scheduling, pre-cached Turn-1 audio, blind caller hearing, JSONL resume."""

from __future__ import annotations

import asyncio
import base64
import datetime
import decimal
import enum
import fcntl
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fast_fixed_tau_voice.agents.base import AgentEndpoint, AgentOpener, Rejected
from fast_fixed_tau_voice.agents.fish_realtime import (
    FISH_REALTIME_SYSTEMS,
    FISH_REALTIME_URL,
    open_fish_realtime_socket,
)
from fast_fixed_tau_voice.agents.gemini_live import GEMINI_LIVE_URL, GEMINI_SYSTEMS, open_gemini_socket
from fast_fixed_tau_voice.agents.gpt_live import GPT_LIVE_SYSTEMS, GPT_LIVE_URL, open_gpt_live_socket
from fast_fixed_tau_voice.agents.mock_agent import open_mock_socket
from fast_fixed_tau_voice.agents.phonic import PHONIC_STS_URL, PHONIC_SYSTEMS, open_phonic_socket
from fast_fixed_tau_voice.agents.rime_prism import RIME_PRISM_SYSTEMS, RIME_PRISM_URL, open_rime_prism_socket
from fast_fixed_tau_voice.agents.trelis_cascade import TRELIS_CASCADE_URL, open_trelis_cascade_socket
from fast_fixed_tau_voice.patches.patch_engine import PatchedTask, apply_db_patches
from fast_fixed_tau_voice.scoring.evaluator import _apply_initial_state
from fast_fixed_tau_voice.simulator.caller import BlindCallerSimulator
from fast_fixed_tau_voice.simulator.llm_client import ChatLLMClient
from fast_fixed_tau_voice.speech.audio_effects import (
    PRESET_REGULAR,
    VERBOSITY_INSTRUCTIONS,
    CallAudioChannel,
    prepare_regular_overlay_clips,
    sample_call_profile,
)
from fast_fixed_tau_voice.speech.audio_utils import (
    INPUT_RATE,
    OUTPUT_RATE,
    level_dbfs,
    pcm_sha256,
    save_dual_channel_wav,
    trim_silence_pcm16,
)
from fast_fixed_tau_voice.speech.trelis_speech import MockSpeechBackend, SpeechBackend
from fast_fixed_tau_voice.upstream import create_domain_environment, export_openai_tools, load_upstream_noise_assets

FRAME_SAMPLES = INPUT_RATE // 25  # 640 samples = 40 ms
FRAME_S = FRAME_SAMPLES / float(INPUT_RATE)
AUDIBLE_DBFS = -42.0

AGENT_VOICE_INSTRUCTIONS = (
    "You are a customer service agent on a live phone call. Everything you say is heard as spoken audio. "
    "Speak naturally and concisely in plain English without markdown, bullet points, or stage directions. "
    "Follow the domain policy strictly, verify required details, use the provided tools to look up or update "
    "records, and confirm before irreversible actions as required by policy."
)


@dataclass(frozen=True)
class CallLimits:
    lead_silence_s: float = 1.4
    eot_silence_s: float = 2.0
    tool_grace_s: float = 12.0
    no_reply_timeout_s: float = 12.0
    max_turn_s: float = 45.0
    max_call_s: float = 240.0
    max_turns: int = 24
    max_attempts: int = 3
    clock_mode: str = "realtime"  # "realtime" or "fast" (for local/mock testing)


@dataclass(frozen=True)
class RunConfig:
    domain: str
    out_dir: Path
    agent_endpoint: AgentEndpoint
    agent_opener: AgentOpener
    caller_model: str
    speech_backend: SpeechBackend
    limits: CallLimits = CallLimits()
    upstream_dir: Path | None = None
    save_audio: bool = True
    banking_retrieval: str = "bm25"
    preset: str = PRESET_REGULAR
    trial_index: int = 0
    caller_voice: str | None = None
    channel_override: str | None = None


def resolve_agent_preset(
    agent_name: str,
    *,
    concurrency: int | None = None,
    voice: str | None = None,
    ws_url: str | None = None,
) -> tuple[AgentEndpoint, AgentOpener]:
    """Map a short preset name (`cascade`, `gemini-live`, `gemini-live-duplex`, `gpt-live-*`, `mock-*`) to an adapter."""
    norm = agent_name.strip().lower()
    if norm in ("cascade", "trelis-cascade", "trelis"):
        ep = AgentEndpoint(
            name="trelis-cascade",
            url=ws_url or TRELIS_CASCADE_URL,
            label="Trelis Cascade (WS /v1/duplex/speech?model=cascade)",
            voice=voice,
            concurrency=concurrency or 16,
            handshake_stagger_s=0.1,
            settings={"model": "cascade"},
        )
        return ep, open_trelis_cascade_socket

    if norm in ("gemini-live", "gemini-live-1"):
        ep = AgentEndpoint(
            name="gemini-live-1",
            url=ws_url or GEMINI_LIVE_URL,
            label="Google Gemini Live (gemini-live-1)",
            voice=voice,
            concurrency=concurrency or 36,
            handshake_stagger_s=0.1,
            settings=GEMINI_SYSTEMS["gemini-live"],
        )
        return ep, open_gemini_socket

    if norm in ("gemini-live-duplex", "gemini-live-duplex-1", "gemini-duplex"):
        ep = AgentEndpoint(
            name="gemini-live-duplex-1",
            url=ws_url or GEMINI_LIVE_URL,
            label="Google Gemini Live Duplex (gemini-live-duplex-1)",
            voice=voice,
            concurrency=concurrency or 24,
            handshake_stagger_s=1.35,  # Respect Google's 50 new Duplex sessions/min cap
            settings=GEMINI_SYSTEMS["gemini-live-duplex"],
        )
        return ep, open_gemini_socket

    if norm in GPT_LIVE_SYSTEMS or norm in ("gpt-live-1.2",):
        key = "gpt-live" if norm == "gpt-live-1.2" else norm
        ep = AgentEndpoint(
            name=key,
            url=ws_url or GPT_LIVE_URL,
            label=f"OpenAI GPT-Live 1.2 ({GPT_LIVE_SYSTEMS[key]['reasoner']['model']})",
            voice=voice,
            concurrency=concurrency or 36,
            handshake_stagger_s=0.1,
            settings=GPT_LIVE_SYSTEMS[key],
        )
        return ep, open_gpt_live_socket

    if norm in ("fish", "fish-audio", "fish-realtime", "realtime-1-mini"):
        ep = AgentEndpoint(
            name="fish-realtime",
            url=ws_url or FISH_REALTIME_URL,
            label="Fish Audio Realtime (realtime-1-mini)",
            voice=voice,
            concurrency=concurrency or 16,
            handshake_stagger_s=0.1,
            settings=FISH_REALTIME_SYSTEMS["fish-realtime"],
        )
        return ep, open_fish_realtime_socket

    if norm in ("phonic", "phonic-1"):
        ep = AgentEndpoint(
            name="phonic",
            url=ws_url or PHONIC_STS_URL,
            label="Phonic STS (phonic-1)",
            voice=voice,
            concurrency=concurrency or 8,
            handshake_stagger_s=0.2,
            settings=PHONIC_SYSTEMS["phonic"],
        )
        return ep, open_phonic_socket

    if norm in ("rime", "rime-prism", "prism"):
        ep = AgentEndpoint(
            name="rime-prism",
            url=ws_url or RIME_PRISM_URL,
            label="Rime Prism (prism)",
            voice=voice,
            concurrency=concurrency or 8,
            handshake_stagger_s=0.2,
            settings=RIME_PRISM_SYSTEMS["rime-prism"],
        )
        return ep, open_rime_prism_socket

    if norm in ("mock-do-nothing", "mock-turn1-transfer", "mock-scripted"):
        behavior = norm.replace("mock-", "").replace("-", "_")
        ep = AgentEndpoint(
            name=norm,
            url="mock://local",
            label=f"Mock Agent ({behavior})",
            concurrency=concurrency or 16,
            settings={"behavior": behavior},
        )
        return ep, open_mock_socket

    raise ValueError(
        f"Unknown agent preset '{agent_name}'. Choose from: cascade, gemini-live, gemini-live-duplex, "
        "gpt-live, gpt-live-luna, gpt-live-terra, gpt-live-astra, fish-realtime, phonic, rime-prism, "
        "mock-do-nothing, mock-turn1-transfer."
    )


def _to_jsonable(val: Any) -> Any:
    """Convert Pydantic models, dates, enums, and nested structures into plain JSON-serializable objects."""
    if hasattr(val, "model_dump"):
        return _to_jsonable(val.model_dump(mode="json"))
    if isinstance(val, (datetime.datetime, datetime.date)):
        return val.isoformat()
    if isinstance(val, enum.Enum):
        return val.value
    if isinstance(val, decimal.Decimal):
        return float(val)
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_to_jsonable(v) for v in val]
    return val


class _LiveVoiceCall:
    """Manages audio framing, tool execution, and turn synchronization for one live voice call."""

    def __init__(
        self,
        ws: Any,
        env: Any,
        limits: CallLimits,
        *,
        audio_channel: CallAudioChannel | None = None,
    ) -> None:
        self.ws = ws
        self.env = env
        self.limits = limits
        self.audio_channel = audio_channel
        self.started = time.monotonic()
        self.caller_queue: list[np.ndarray] = []
        self.caller_sent_chunks: list[np.ndarray] = []
        self.sent_frames = 0
        self.agent_audio: list[tuple[int, np.ndarray]] = []
        self.played_to = 0.0
        self.agent_sounds: list[tuple[float, float]] = []
        self.endpoint_text: list[tuple[float, str]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.pending_tools = 0
        self.transferred = False
        self.barge_ins: list[float] = []
        self.closed_error: str | None = None
        self.fatal_exc: BaseException | None = None
        self._agent_turn_speech_start: float | None = None

    def now(self) -> float:
        return time.monotonic() - self.started

    def _current_agent_speaking_s(self, now: float) -> float:
        if not self.agent_sounds:
            return 0.0
        last_start, last_end = self.agent_sounds[-1]
        if now <= last_end + 0.3:
            if self._agent_turn_speech_start is None:
                self._agent_turn_speech_start = last_start
            return max(0.0, now - self._agent_turn_speech_start)
        self._agent_turn_speech_start = None
        return 0.0

    async def speak_loop(self) -> None:
        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        fast = self.limits.clock_mode == "fast"
        try:
            next_due = self.now()
            while True:
                if not fast:
                    now = self.now()
                    # Never burst faster than ~1.12x real-time (OpenAI GPT-Live rejects bursts > 1.2x).
                    next_due = max(next_due + FRAME_S, now + FRAME_S * 0.88) if next_due + FRAME_S < now else next_due + FRAME_S
                    wait = next_due - now
                    if wait > 0:
                        await asyncio.sleep(wait)
                else:
                    await asyncio.sleep(0.002)
                caller_speaking = bool(self.caller_queue)
                raw_frame = self.caller_queue.pop(0) if caller_speaking else silence
                if self.audio_channel is not None:
                    frame = self.audio_channel.process_frame(
                        raw_frame,
                        caller_is_speaking=caller_speaking,
                        agent_speaking_s=self._current_agent_speaking_s(self.now()),
                    )
                else:
                    frame = raw_frame
                self.caller_sent_chunks.append(frame)
                self.sent_frames += 1
                await self.ws.send(frame.tobytes())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fatal_exc = exc
            self.closed_error = f"speak_loop failed: {type(exc).__name__}: {exc}"

    async def listen_loop(self) -> None:
        try:
            async for raw in self.ws:
                ev = json.loads(raw) if isinstance(raw, str) else json.loads(raw.decode("utf-8"))
                await self._handle_event(ev, self.now())
            self.closed_error = "Endpoint closed WebSocket before call ended."
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fatal_exc = exc
            self.closed_error = f"listen_loop failed: {type(exc).__name__}: {exc}"

    async def _handle_event(self, event: dict[str, Any], now: float) -> None:
        etype = event.get("type")
        if etype == "agent.audio.delta":
            pcm_bytes = base64.b64decode(event["audio"])
            samples = np.frombuffer(pcm_bytes, dtype=np.int16)
            start = max(self.played_to, now)
            self.played_to = start + samples.size / float(OUTPUT_RATE)
            self.agent_audio.append((int(start * OUTPUT_RATE), samples))
            is_speech = event.get("speech")
            if is_speech is None:
                is_speech = level_dbfs(samples) > AUDIBLE_DBFS
            if is_speech:
                self.agent_sounds.append((start, self.played_to))
        elif etype == "agent.text.delta":
            self.endpoint_text.append((max(now, self.played_to), str(event.get("delta") or "")))
        elif etype == "agent.speech.pause" and event.get("reason") == "barge_in":
            self.barge_ins.append(now)
            cut = int(now * OUTPUT_RATE)
            self.agent_audio = [(at, s[: cut - at]) for at, s in self.agent_audio if at < cut]
            self.agent_sounds = [(a, min(b, now)) for a, b in self.agent_sounds if a < now]
            self.played_to = min(self.played_to, now)
        elif etype == "agent.tool_call":
            self.pending_tools += 1
            name = str(event.get("name") or "")
            args = event.get("arguments")
            if not isinstance(args, dict):
                args = {}
            call_id = str(event.get("call_id") or f"call_{len(self.tool_calls)}")
            try:
                raw_res = self.env.use_tool(name, **args)
                if hasattr(self.env, "sync_tools"):
                    self.env.sync_tools()
                res = _to_jsonable(raw_res)
            except Exception as exc:
                res = f"Error: {exc}"
            if name == "transfer_to_human_agents":
                self.transferred = True
            self.tool_calls.append(
                {
                    "requestor": "assistant",
                    "name": name,
                    "arguments": args,
                    "result": res,
                    "at_s": round(now, 3),
                }
            )
            self.pending_tools = max(0, self.pending_tools - 1)
            await self.ws.send(
                json.dumps({"type": "tool.result", "call_id": call_id, "content": res}, ensure_ascii=False, default=str)
            )
        elif etype == "error":
            detail = event.get("detail") or event.get("message") or event.get("code") or "unknown error"
            raise ConnectionError(f"Voice endpoint error: {detail}")

    async def play_caller_pcm(self, pcm_16k: np.ndarray) -> tuple[float, float]:
        start = self.now()
        self._agent_turn_speech_start = None
        if pcm_16k.size > 0:
            if self.audio_channel is not None:
                self.audio_channel.notify_new_caller_utterance()
            pad = (-pcm_16k.size) % FRAME_SAMPLES
            padded = np.pad(pcm_16k, (0, pad)) if pad else pcm_16k
            frames = padded.reshape(-1, FRAME_SAMPLES)
            self.caller_queue.extend(frames)
            while self.caller_queue:
                if self.fatal_exc is not None:
                    raise self.fatal_exc
                await asyncio.sleep(0.005 if self.limits.clock_mode == "fast" else 0.015)
            # Send 2 trailing silence frames so mock/VAD detects speech end cleanly
            if self.limits.clock_mode == "fast":
                await asyncio.sleep(0.01)
        end = self.now()
        return start, end

    def first_agent_sound_after(self, since_s: float) -> float | None:
        starts = [s for s, e in self.agent_sounds if e > since_s and s >= since_s - 0.05]
        return min(starts) if starts else None

    async def wait_for_agent_reply(self, turn_start: float, caller_end: float) -> str:
        fast = self.limits.clock_mode == "fast"
        eot_s = 0.08 if fast else self.limits.eot_silence_s
        no_reply_s = 0.5 if fast else self.limits.no_reply_timeout_s
        tool_grace_s = 0.5 if fast else self.limits.tool_grace_s
        max_turn_s = 3.0 if fast else self.limits.max_turn_s
        poll_s = 0.005 if fast else 0.04

        while True:
            if self.fatal_exc is not None:
                raise self.fatal_exc
            if self.closed_error:
                return "closed"
            now = self.now()
            if now - caller_end >= max_turn_s:
                return "turn_timeout"
            if now >= self.limits.max_call_s:
                return "call_timeout"
            if self.pending_tools > 0:
                await asyncio.sleep(poll_s)
                continue

            turn_sounds = [end for _, end in self.agent_sounds if end > caller_end]
            last_tool_at = max(
                (c["at_s"] for c in self.tool_calls if c["at_s"] >= turn_start),
                default=None,
            )
            if turn_sounds:
                last_sound_end = max(turn_sounds)
                # Wait if a tool just finished after the last speech (agent still needs to speak result)
                if last_tool_at is not None and last_tool_at > last_sound_end:
                    if now - last_tool_at >= tool_grace_s:
                        return "ended"
                elif now - last_sound_end >= eot_s:
                    return "ended"
            else:
                if last_tool_at is not None:
                    if now - last_tool_at >= tool_grace_s:
                        return "no_reply_after_tool"
                elif now - caller_end >= no_reply_s:
                    return "no_reply"
            await asyncio.sleep(poll_s)

    def slice_agent_pcm(self, start_s: float, end_s: float) -> np.ndarray:
        first = max(0, int(start_s * OUTPUT_RATE))
        last = max(first, int(end_s * OUTPUT_RATE))
        track = np.zeros(last - first, dtype=np.int16)
        for at, samples in self.agent_audio:
            s0 = max(0, first - at)
            s1 = min(samples.size, last - at)
            if s1 > s0:
                dst = max(0, at - first)
                track[dst : dst + (s1 - s0)] = samples[s0:s1]
        return track

    def endpoint_text_between(self, start_s: float, end_s: float) -> str:
        return " ".join("".join(txt for at, txt in self.endpoint_text if start_s <= at < end_s).split())

    def full_caller_pcm_16k(self) -> np.ndarray:
        if not self.caller_sent_chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(self.caller_sent_chunks)

    def full_agent_pcm_24k(self) -> np.ndarray:
        end_s = max(self.now(), self.played_to)
        return self.slice_agent_pcm(0.0, end_s)


def _build_agent_system_prompt(env: Any, pt: PatchedTask) -> str:
    policy = str(getattr(env, "policy", "") or "").strip()
    opener = pt.task.get("agent_opener")
    parts = [AGENT_VOICE_INSTRUCTIONS]
    if opener:
        parts.append(f"Opening line when answering the call: {opener}")
    if policy:
        parts.append(f"=== DOMAIN POLICY ===\n{policy}")
    return "\n\n".join(parts)


async def _run_single_call(
    pt: PatchedTask,
    cfg: RunConfig,
    caller_llm: ChatLLMClient,
    stagger_lock: asyncio.Lock,
    last_open_ref: list[float],
) -> dict[str, Any]:
    env = create_domain_environment(
        pt.domain,
        upstream_dir=cfg.upstream_dir,
        fast_fixed_mode=(pt.mode == "fast_fixed"),
        banking_retrieval=cfg.banking_retrieval,
    )
    _apply_initial_state(env, pt.task)
    if pt.mode == "fast_fixed" and pt.db_patches:
        apply_db_patches(env, pt.db_patches)

    assistant_tools = export_openai_tools(env, requestor="assistant")
    user_tools = export_openai_tools(env, requestor="user")
    system_prompt = _build_agent_system_prompt(env, pt)

    def _exec_user_tool(name: str, args: dict[str, Any]) -> Any:
        res = env.use_user_tool(name, **args)
        if hasattr(env, "sync_tools"):
            env.sync_tools()
        return _to_jsonable(res)

    profile = sample_call_profile(
        pt.domain,
        pt.task_id,
        preset=cfg.preset,
        trial_index=cfg.trial_index,
        explicit_voice=cfg.caller_voice,
        channel_override=cfg.channel_override,
    )
    bg_noise_pcm: np.ndarray | None = None
    burst_clips: list[np.ndarray] = []
    side_clips: list[np.ndarray] = []
    bc_clips: list[np.ndarray] = []
    if profile.preset == PRESET_REGULAR and not isinstance(cfg.speech_backend, MockSpeechBackend):
        noise_assets = load_upstream_noise_assets(cfg.upstream_dir)
        if profile.bg_noise_name:
            bg_noise_pcm = noise_assets["continuous"].get(profile.bg_noise_name)
        burst_clips = [
            noise_assets["bursts"][b]
            for b in profile.burst_names
            if b in noise_assets["bursts"]
        ]
        side_clips, bc_clips = await prepare_regular_overlay_clips(
            cfg.speech_backend,
            profile.caller_voice,
        )
    audio_channel = CallAudioChannel(
        profile,
        bg_noise_pcm=bg_noise_pcm,
        burst_clips=burst_clips,
        side_speech_clips=side_clips,
        backchannel_clips=bc_clips,
    )

    caller = BlindCallerSimulator(
        pt,
        caller_llm,
        user_tools_schema=user_tools,
        execute_user_tool=_exec_user_tool if user_tools else None,
        reasoning_effort="low",
        verbosity_instruction=VERBOSITY_INSTRUCTIONS.get(profile.verbosity) if profile.preset == PRESET_REGULAR else None,
    )

    # Pre-synthesize a quiet-line opening turn BEFORE starting the paid agent WebSocket clock!
    pre_opening_step = None
    pre_opening_pcm = np.zeros(0, dtype=np.int16)
    if not pt.task.get("agent_opener"):
        pre_opening_step = await caller.opening_turn(agent_greeting="")
        if pre_opening_step.utterance:
            pre_opening_pcm = await cfg.speech_backend.synthesize_16k(
                pre_opening_step.utterance, voice=profile.caller_voice
            )

    # Stagger session handshakes when provider enforces new-sessions-per-minute limits (e.g. Gemini Duplex)
    if cfg.agent_endpoint.handshake_stagger_s > 0:
        async with stagger_lock:
            wait = cfg.agent_endpoint.handshake_stagger_s - (time.monotonic() - last_open_ref[0])
            if wait > 0:
                await asyncio.sleep(wait)
            last_open_ref[0] = time.monotonic()

    turns: list[dict[str, Any]] = []
    all_tool_calls: list[dict[str, Any]] = []
    stop_reason = "completed"
    session_facts: dict[str, Any] = {}
    audio_relpath: str | None = None
    audio_sha256: str | None = None

    async with cfg.agent_opener(cfg.agent_endpoint) as ws:
        first_msg = json.loads(await ws.recv())
        if first_msg.get("type") == "error":
            raise ConnectionError(f"Agent refused call on connect: {first_msg}")

        start_payload: dict[str, Any] = {
            "type": "session.start",
            "system_prompt": system_prompt,
            "tools": assistant_tools,
        }
        if cfg.agent_endpoint.voice:
            start_payload["voice_preset"] = cfg.agent_endpoint.voice
        await ws.send(json.dumps(start_payload))

        live = _LiveVoiceCall(ws, env, cfg.limits, audio_channel=audio_channel)
        speak_task = asyncio.create_task(live.speak_loop())
        listen_task = asyncio.create_task(live.listen_loop())
        response_latencies_ms: list[float] = []

        try:
            # Wait briefly to see if the agent greets first
            lead_s = 0.03 if cfg.limits.clock_mode == "fast" else cfg.limits.lead_silence_s
            await asyncio.sleep(lead_s)
            greeting_text = ""
            if live.agent_sounds:
                await live.wait_for_agent_reply(0.0, 0.0)
                greet_end = live.now()
                greet_pcm = live.slice_agent_pcm(0.0, greet_end)
                greeting_text = await _blind_transcribe(
                    cfg.speech_backend, greet_pcm, live.endpoint_text_between(0.0, greet_end)
                )
                turns.append(
                    {
                        "turn": 0,
                        "role": "assistant",
                        "text": greeting_text,
                        "endpoint_text": live.endpoint_text_between(0.0, greet_end),
                        "start_s": 0.0,
                        "end_s": round(greet_end, 3),
                        "tool_calls": [],
                    }
                )

            # Decide Turn 1 caller utterance
            if greeting_text and pre_opening_step is None:
                step = await caller.opening_turn(agent_greeting=greeting_text)
                caller_pcm = (
                    await cfg.speech_backend.synthesize_16k(step.utterance, voice=profile.caller_voice)
                    if step.utterance
                    else np.zeros(0, dtype=np.int16)
                )
            elif pre_opening_step is not None:
                step = pre_opening_step
                caller_pcm = pre_opening_pcm
            else:
                step = await caller.opening_turn(agent_greeting="")
                caller_pcm = (
                    await cfg.speech_backend.synthesize_16k(step.utterance, voice=profile.caller_voice)
                    if step.utterance
                    else np.zeros(0, dtype=np.int16)
                )

            recorded_assistant_call_count = 0
            for turn_idx in range(1, cfg.limits.max_turns + 1):
                if live.now() >= cfg.limits.max_call_s:
                    stop_reason = "max_call_s"
                    break

                # Record any user-side tool calls made before this utterance
                for utc in step.user_tool_calls:
                    all_tool_calls.append(utc)

                if step.utterance:
                    t_start, caller_end = await live.play_caller_pcm(caller_pcm)
                    turns.append(
                        {
                            "turn": turn_idx,
                            "role": "user",
                            "text": step.utterance,
                            "start_s": round(t_start, 3),
                            "end_s": round(caller_end, 3),
                            "tool_calls": step.user_tool_calls,
                            "completed_goals": step.completed_goals,
                            "pending_goals": step.pending_goals,
                        }
                    )
                else:
                    t_start = caller_end = live.now()

                if step.done:
                    stop_reason = step.stop_reason or "caller_done"
                    break

                reply_outcome = await live.wait_for_agent_reply(t_start, caller_end)
                reply_end = live.now()
                first_sound_s = live.first_agent_sound_after(caller_end)
                resp_ms = (
                    round(max(0.0, (first_sound_s - caller_end) * 1000.0), 1)
                    if first_sound_s is not None
                    else None
                )
                if resp_ms is not None:
                    response_latencies_ms.append(resp_ms)

                new_agent_calls = live.tool_calls[recorded_assistant_call_count:]
                recorded_assistant_call_count = len(live.tool_calls)
                all_tool_calls.extend(new_agent_calls)

                turn_pcm = live.slice_agent_pcm(caller_end, reply_end)
                ep_text = live.endpoint_text_between(caller_end, reply_end)
                blind_text = await _blind_transcribe(cfg.speech_backend, turn_pcm, ep_text)

                turns.append(
                    {
                        "turn": turn_idx,
                        "role": "assistant",
                        "text": blind_text,
                        "endpoint_text": ep_text,
                        "start_s": round(caller_end, 3),
                        "end_s": round(reply_end, 3),
                        "response_ms": resp_ms,
                        "outcome": reply_outcome,
                        "tool_calls": new_agent_calls,
                    }
                )

                if live.transferred:
                    stop_reason = "transferred_to_human"
                    break
                if reply_outcome in ("closed", "call_timeout"):
                    stop_reason = reply_outcome
                    break

                # Generate caller's blind response from ASR text ONLY
                step = await caller.reply_to_agent(blind_text)
                caller_pcm = (
                    await cfg.speech_backend.synthesize_16k(step.utterance, voice=profile.caller_voice)
                    if step.utterance
                    else np.zeros(0, dtype=np.int16)
                )
            else:
                stop_reason = "max_turns"

            wall_s = round(live.now(), 2)
            if cfg.save_audio:
                safe_tid = "".join(c if c.isalnum() or c in "-_" else "_" for c in pt.task_id)[:80]
                audio_relpath = f"audio/{pt.domain}__{safe_tid}.wav"
                full_caller = live.full_caller_pcm_16k()
                full_agent = live.full_agent_pcm_24k()
                save_dual_channel_wav(cfg.out_dir / audio_relpath, full_caller, full_agent)
                audio_sha256 = pcm_sha256(full_agent)
        finally:
            speak_task.cancel()
            listen_task.cancel()
            await asyncio.gather(speak_task, listen_task, return_exceptions=True)
            if hasattr(ws, "facts"):
                session_facts = ws.facts()

    agent_transcript = " ".join(
        t["text"] for t in turns if t.get("role") == "assistant" and t.get("text")
    ).strip()
    sorted_lats = sorted(response_latencies_ms)
    median_resp_ms = (
        round(sorted_lats[len(sorted_lats) // 2], 1) if sorted_lats else None
    )
    p90_resp_ms = (
        round(sorted_lats[int(0.9 * (len(sorted_lats) - 1))], 1) if sorted_lats else None
    )

    return {
        "domain": pt.domain,
        "task_id": pt.task_id,
        "mode": pt.mode,
        "preset": cfg.preset,
        "trial_index": cfg.trial_index,
        "agent": cfg.agent_endpoint.name,
        "agent_label": cfg.agent_endpoint.label,
        "caller_model": caller_llm.model_id,
        "stop_reason": stop_reason,
        "wall_s": wall_s,
        "turn_count": sum(1 for t in turns if t.get("role") == "user"),
        "median_response_ms": median_resp_ms,
        "p90_response_ms": p90_resp_ms,
        "response_latencies_ms": response_latencies_ms,
        "audio_effects": audio_channel.stats(),
        "agent_transcript": agent_transcript,
        "turns": turns,
        "tool_calls": all_tool_calls,
        "barge_ins": len(live.barge_ins),
        "simulator_fault": caller.simulator_fault,
        "simulator_fault_reason": caller.simulator_fault_reason,
        "audio_wav": audio_relpath,
        "agent_audio_pcm_sha256": audio_sha256,
        "session_facts": session_facts,
    }


async def _blind_transcribe(speech: SpeechBackend, turn_pcm_24k: np.ndarray, endpoint_text: str) -> str:
    """Blind audio-only hearing: transcribe agent audio via independent ASR.

    Only falls back to `endpoint_text` when running under `MockSpeechBackend` in offline CI tests.
    """
    if isinstance(speech, MockSpeechBackend):
        return endpoint_text
    trimmed = trim_silence_pcm16(turn_pcm_24k, sample_rate=OUTPUT_RATE, threshold_dbfs=AUDIBLE_DBFS)
    if trimmed.size == 0:
        return ""
    return await speech.transcribe(trimmed, sample_rate=OUTPUT_RATE)


DOMAIN_DEFAULT_MAX_CALL_S: dict[str, float] = {
    "retail": 420.0,
    "airline": 420.0,
    "telecom": 420.0,
    "banking_knowledge": 420.0,
    "intake": 300.0,
}


@contextmanager
def _exclusive_out_lock(out_dir: Path) -> Any:
    """Prevent two concurrent benchmark processes from writing to the same output directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".hold.lock"
    with lock_path.open("w", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another fast-fixed-tau-voice process is already writing to {out_dir}") from exc
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


async def hold_benchmark(
    tasks: list[PatchedTask],
    cfg: RunConfig,
    *,
    caller_llm: ChatLLMClient | None = None,
    progress_cb: Any | None = None,
) -> list[dict[str, Any]]:
    """Run all selected tasks concurrently (in LPT order) with directory locking, resilient JSONL resume, and retries."""
    with _exclusive_out_lock(cfg.out_dir):
        calls_path = cfg.out_dir / "calls.jsonl"
        retries_path = cfg.out_dir / "retries.jsonl"

        existing: dict[str, dict[str, Any]] = {}
        if calls_path.is_file():
            for line in calls_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if isinstance(rec, dict) and "task_id" in rec:
                        existing[str(rec["task_id"])] = rec
                except json.JSONDecodeError:
                    # Tolerate a truncated trailing line after an abrupt SIGKILL.
                    continue

        owns_llm = caller_llm is None
        llm = caller_llm or ChatLLMClient(cfg.caller_model)
        sem = asyncio.Semaphore(max(1, cfg.agent_endpoint.concurrency))
        stagger_lock = asyncio.Lock()
        last_open_ref = [0.0]
        write_lock = asyncio.Lock()

        try:
            async def _run_one(pt: PatchedTask) -> None:
                if pt.task_id in existing:
                    if progress_cb:
                        progress_cb(pt.task_id, "cached", existing[pt.task_id])
                    return
                async with sem:
                    last_exc: Exception | None = None
                    slot_busy_waits = 0
                    attempt = 0
                    while attempt < cfg.limits.max_attempts:
                        try:
                            rec = await _run_single_call(pt, cfg, llm, stagger_lock, last_open_ref)
                            async with write_lock:
                                existing[pt.task_id] = rec
                                with calls_path.open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                            if progress_cb:
                                progress_cb(pt.task_id, "done", rec)
                            return
                        except Rejected:
                            raise
                        except Exception as exc:
                            msg_low = str(exc).lower()
                            is_slot_busy = (
                                "already have" in msg_low
                                or "call slots are busy" in msg_low
                                or "1013" in msg_low
                                or "429" in msg_low
                            )
                            if is_slot_busy and slot_busy_waits < 24:
                                slot_busy_waits += 1
                                await asyncio.sleep(min(20.0, 3.0 + slot_busy_waits))
                                continue
                            attempt += 1
                            last_exc = exc
                            async with write_lock:
                                with retries_path.open("a", encoding="utf-8") as fh:
                                    fh.write(
                                        json.dumps(
                                            {
                                                "task_id": pt.task_id,
                                                "attempt": attempt,
                                                "error": f"{type(exc).__name__}: {exc}",
                                            }
                                        )
                                        + "\n"
                                    )
                            if attempt < cfg.limits.max_attempts:
                                await asyncio.sleep(min(15.0, 2.0 * attempt))
                    raise RuntimeError(
                        f"Task {pt.domain}:{pt.task_id} failed after {cfg.limits.max_attempts} attempts: {last_exc}"
                    )

            outcomes = await asyncio.gather(*(_run_one(pt) for pt in tasks), return_exceptions=True)
            failures = [exc for exc in outcomes if isinstance(exc, BaseException)]
            if failures:
                raise failures[0]
        finally:
            if owns_llm:
                await llm.aclose()

        return [existing[pt.task_id] for pt in tasks if pt.task_id in existing]
