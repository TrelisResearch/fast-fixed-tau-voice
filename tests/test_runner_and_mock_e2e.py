"""End-to-end offline runner + scorer smoke test using MockAgentSocket and MockSpeechBackend."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fast_fixed_tau_voice.patches.patch_engine import load_tasks
from fast_fixed_tau_voice.runner.engine import CallLimits, RunConfig, hold_benchmark, resolve_agent_preset
from fast_fixed_tau_voice.scoring.evaluator import evaluate_calls_batch
from fast_fixed_tau_voice.speech.trelis_speech import MockSpeechBackend
from fast_fixed_tau_voice.upstream import resolve_upstream_dir


def _has_upstream() -> bool:
    try:
        resolve_upstream_dir(auto_fetch=False)
        return True
    except FileNotFoundError:
        return False


class _StubCallerLLM:
    model_id = "stub:caller"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        if self.calls == 1:
            payload = {"utterance": "Hi, I need help with my reservation.", "done": False, "pending_goals": ["help"]}
        else:
            payload = {"utterance": "Okay, thank you, goodbye.", "done": True, "stop_reason": "refused_unresolvable"}
        return {"content": json.dumps(payload), "tool_calls": [], "finish_reason": "stop", "usage": None}

    async def aclose(self) -> None:
        return None


@pytest.mark.skipif(not _has_upstream(), reason="Requires pinned tau2-bench checkout")
@pytest.mark.asyncio
async def test_e2e_mock_runner_and_resume(tmp_path) -> None:
    tasks = load_tasks("airline", mode="fast_fixed", split="voice-clean", task_ids=["0", "1"])
    ep, opener = resolve_agent_preset("mock-do-nothing", concurrency=2)
    cfg = RunConfig(
        domain="airline",
        out_dir=tmp_path,
        agent_endpoint=ep,
        agent_opener=opener,
        caller_model="stub:caller",
        speech_backend=MockSpeechBackend(),
        limits=CallLimits(clock_mode="fast", max_turns=4),
        save_audio=True,
    )
    llm = _StubCallerLLM()
    records = await hold_benchmark(tasks, cfg, caller_llm=llm)
    assert len(records) == 2
    assert (tmp_path / "calls.jsonl").is_file()
    for rec in records:
        assert rec["audio_wav"] is not None
        assert (tmp_path / rec["audio_wav"]).is_file()

    # Re-running into the same folder must resume cleanly without invoking LLM again
    prev_calls = llm.calls
    records2 = await hold_benchmark(tasks, cfg, caller_llm=llm)
    assert len(records2) == 2
    assert llm.calls == prev_calls

    # Scoring in upstream-compat mode lets mock-do-nothing pass Airline 0 & 1!
    up_tasks = {t.task_id: t for t in load_tasks("airline", mode="upstream", split="upstream-compat", task_ids=["0", "1"])}
    up_scores = await evaluate_calls_batch(up_tasks, records, judge_client=None)
    assert all(s.passed for s in up_scores)
