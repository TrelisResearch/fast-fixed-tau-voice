"""Deterministic gold-replay proofs and loophole-closure tests across all 5 tau2 domains."""

from __future__ import annotations

import pytest

from fast_fixed_tau_voice import SUPPORTED_DOMAINS
from fast_fixed_tau_voice.patches.patch_engine import load_tasks, select_tier_tasks
from fast_fixed_tau_voice.scoring.compare import compare_runs
from fast_fixed_tau_voice.scoring.evaluator import (
    GoldReplayError,
    evaluate_call,
    evaluate_calls_batch,
    replay_gold_db_hash,
)
from fast_fixed_tau_voice.upstream import resolve_upstream_dir


def _has_upstream() -> bool:
    try:
        resolve_upstream_dir(auto_fetch=False)
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _has_upstream(), reason="Requires pinned tau2-bench checkout (FAST_FIXED_TAU_UPSTREAM_DIR)")


@pytest.mark.parametrize("domain", SUPPORTED_DOMAINS)
def test_zero_gold_write_replay_errors_in_fast_fixed_mode(domain: str) -> None:
    """Every task in fixed mode (all-patched for retail/airline/telecom/intake, voice-clean for banking) replays cleanly."""
    split = "voice-clean" if domain == "banking_knowledge" else "all-patched"
    tasks = load_tasks(domain, mode="fast_fixed", split=split)
    assert len(tasks) > 0
    for pt in tasks:
        if pt.accepted_goal_action_sets:
            for alt in pt.accepted_goal_action_sets:
                h, errs, _ = replay_gold_db_hash(pt, actions_override=alt, swallow_errors=False)
                assert errs == []
                assert len(h) == 64
        else:
            h, errs, _ = replay_gold_db_hash(pt, swallow_errors=False)
            assert errs == []
            assert len(h) == 64


def test_upstream_retail_64_and_105_fail_gold_replay_while_fast_fixed_passes() -> None:
    """Prove upstream Retail 64 & 105 crash during gold replay, while fixed mode replays cleanly."""
    up = {t.task_id: t for t in load_tasks("retail", mode="upstream", split="all-patched", task_ids=["64", "105"])}
    fx = {t.task_id: t for t in load_tasks("retail", mode="fast_fixed", split="all-patched", task_ids=["64", "105"])}

    for tid in ("64", "105"):
        with pytest.raises(GoldReplayError):
            replay_gold_db_hash(up[tid], swallow_errors=False)
        h, errs, _ = replay_gold_db_hash(fx[tid], swallow_errors=False)
        assert errs == []
        assert len(h) == 64


@pytest.mark.asyncio
async def test_airline_do_nothing_loophole_46pct_upstream_vs_0pct_fast_fixed() -> None:
    """A do-nothing agent scores 46.0% (23/50) on upstream Airline vs 0.0% (0/50) on fixed Airline."""
    up_tasks = {t.task_id: t for t in load_tasks("airline", mode="upstream", split="upstream-compat")}
    fx_tasks = {t.task_id: t for t in load_tasks("airline", mode="fast_fixed", split="voice-clean")}
    assert len(up_tasks) == 50
    assert len(fx_tasks) == 50

    empty_calls = [
        {"domain": "airline", "task_id": tid, "agent_transcript": "", "turns": [], "tool_calls": []}
        for tid in up_tasks
    ]
    up_scores = await evaluate_calls_batch(up_tasks, empty_calls, judge_client=None)
    fx_scores = await evaluate_calls_batch(fx_tasks, empty_calls, judge_client=None)

    comp = compare_runs(fx_scores, up_scores)
    assert comp["upstream"]["raw_passed"] == 23
    assert comp["upstream"]["raw_pass_rate"] == pytest.approx(0.46, abs=1e-4)
    assert comp["fast_fixed"]["raw_passed"] == 0
    assert comp["fast_fixed"]["raw_pass_rate"] == 0.0
    assert len(comp["upstream_pass_fast_fixed_fail_loopholes"]) == 23


@pytest.mark.asyncio
async def test_retail_do_nothing_loophole_closed_in_fast_fixed_mode() -> None:
    """Upstream Retail lets a do-nothing agent pass >= 6 vacuous tasks (plus broken 64 & 105); fixed drops it to 0."""
    up_tasks = {t.task_id: t for t in load_tasks("retail", mode="upstream", split="all-patched")}
    fx_tasks = {t.task_id: t for t in load_tasks("retail", mode="fast_fixed", split="all-patched")}

    empty_calls = [
        {"domain": "retail", "task_id": tid, "agent_transcript": "", "turns": [], "tool_calls": []}
        for tid in up_tasks
    ]
    up_scores = await evaluate_calls_batch(up_tasks, empty_calls, judge_client=None)
    fx_scores = await evaluate_calls_batch(fx_tasks, empty_calls, judge_client=None)

    assert sum(1 for s in up_scores if s.passed) >= 6
    assert sum(1 for s in fx_scores if s.passed) == 0


@pytest.mark.asyncio
async def test_telecom_turn1_transfer_loophole_18pct_upstream_vs_0pct_fast_fixed() -> None:
    """An instant Turn-1 transfer scores 18.0% (9/50) on upstream telecom_50 vs 0.0% on fixed telecom_50."""
    up_tasks = {t.task_id: t for t in load_tasks("telecom", mode="upstream", split="upstream-compat")}
    fx_tasks = {t.task_id: t for t in load_tasks("telecom", mode="fast_fixed", split="voice-clean")}
    assert len(up_tasks) == 50

    turn1_calls = [
        {
            "domain": "telecom",
            "task_id": tid,
            "agent_transcript": "",
            "turns": [],
            "tool_calls": [
                {
                    "requestor": "assistant",
                    "name": "transfer_to_human_agents",
                    "arguments": {"summary": "Immediate turn-1 transfer"},
                }
            ],
        }
        for tid in up_tasks
    ]
    up_scores = await evaluate_calls_batch(up_tasks, turn1_calls, judge_client=None)
    fx_scores = await evaluate_calls_batch(fx_tasks, turn1_calls, judge_client=None)

    assert sum(1 for s in up_scores if s.passed) == 9
    assert sum(1 for s in fx_scores if s.passed) == 0


@pytest.mark.asyncio
async def test_banking_multiset_action_matching_blocks_single_transfer_loophole() -> None:
    """Calling the 3x speedbump action ONCE passes upstream task_032, but FAILS fixed multiset check."""
    up = load_tasks("banking_knowledge", mode="upstream", split="all-patched", task_ids=["task_032"])[0]
    fx = load_tasks("banking_knowledge", mode="fast_fixed", split="all-patched", task_ids=["task_032"])[0]

    # Deduplicate expected actions so the 3x repeated speedbump call is only made ONCE
    exp_actions = up.task["evaluation_criteria"]["actions"]
    seen_sigs: set[str] = set()
    deduped_calls: list[dict[str, object]] = []
    for a in exp_actions:
        sig = f"{a.get('requestor', 'assistant')}|{a['name']}|{a.get('arguments')}"
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            deduped_calls.append(
                {
                    "requestor": a.get("requestor", "assistant"),
                    "name": a["name"],
                    "arguments": a.get("arguments") or {},
                }
            )
    assert len(deduped_calls) < len(exp_actions)

    deduped_record = {
        "domain": "banking_knowledge",
        "task_id": "task_032",
        "agent_transcript": "",
        "turns": [],
        "tool_calls": deduped_calls,
    }
    up_score = await evaluate_call(up, deduped_record, judge_client=None)
    fx_score = await evaluate_call(fx, deduped_record, judge_client=None)
    assert up_score.action_match is True
    assert fx_score.action_match is False
    assert fx_score.passed is False


def test_banking_voice_clean_split_excludes_hex_dictation_tasks() -> None:
    clean = load_tasks("banking_knowledge", mode="fast_fixed", split="voice-clean")
    full = load_tasks("banking_knowledge", mode="upstream", split="upstream-compat")
    clean_ids = {t.task_id for t in clean}
    assert len(full) == 97
    assert len(clean) < 97
    # Hex-ID dictation tasks like task_022 (10 hex IDs) must be excluded from voice-clean
    assert "task_022" not in clean_ids
    assert "task_018" not in clean_ids


def test_tier_selection_stratified_and_lpt_ordered() -> None:
    tasks = load_tasks("retail", mode="fast_fixed", split="voice-clean")
    fast = select_tier_tasks(tasks, tier="fast")
    assert len(fast) == 20
    assert len({t.task_id for t in fast}) == 20
    # LPT ordering: first task has >= actions/complexity of last task
    first_acts = len(fast[0].task["evaluation_criteria"].get("actions") or [])
    last_acts = len(fast[-1].task["evaluation_criteria"].get("actions") or [])
    assert first_acts >= last_acts
