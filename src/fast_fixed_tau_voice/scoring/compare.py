"""Summary aggregation, 95% Wilson confidence intervals, and fast_fixed vs upstream comparison."""

from __future__ import annotations

import math
from typing import Any

from fast_fixed_tau_voice.scoring.evaluator import ScoreRecord


def wilson_ci_95(successes: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def summarize_scores(records: list[ScoreRecord]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "total": 0,
            "raw_passed": 0,
            "raw_pass_rate": 0.0,
            "raw_ci95": [0.0, 0.0],
            "simulator_faults": 0,
            "simulator_fault_rate": 0.0,
            "clean_total": 0,
            "clean_passed": 0,
            "clean_pass_rate": 0.0,
            "clean_ci95": [0.0, 0.0],
            "gold_replay_errors": 0,
        }

    raw_passed = sum(1 for r in records if r.passed)
    sim_faults = sum(1 for r in records if r.simulator_fault)
    clean_recs = [r for r in records if not r.simulator_fault]
    clean_passed = sum(1 for r in clean_recs if r.passed)
    gold_errs = sum(1 for r in records if r.gold_replay_error)

    return {
        "total": total,
        "raw_passed": raw_passed,
        "raw_pass_rate": round(raw_passed / total, 4),
        "raw_ci95": list(wilson_ci_95(raw_passed, total)),
        "simulator_faults": sim_faults,
        "simulator_fault_rate": round(sim_faults / total, 4),
        "clean_total": len(clean_recs),
        "clean_passed": clean_passed,
        "clean_pass_rate": round(clean_passed / len(clean_recs), 4) if clean_recs else 0.0,
        "clean_ci95": list(wilson_ci_95(clean_passed, len(clean_recs))),
        "gold_replay_errors": gold_errs,
    }


def compare_runs(fast_fixed_records: list[ScoreRecord], upstream_records: list[ScoreRecord]) -> dict[str, Any]:
    """Compare fast-fixed-tau-voice vs upstream-compat scores on the exact same saved calls."""
    fast_fixed_by_id = {r.task_id: r for r in fast_fixed_records}
    up_by_id = {r.task_id: r for r in upstream_records}
    common_ids = sorted(set(fast_fixed_by_id) & set(up_by_id))

    loophole_caught: list[str] = []  # upstream PASS, fixed FAIL
    false_fail_rescued: list[str] = []  # upstream FAIL, fixed PASS
    both_pass: list[str] = []
    both_fail: list[str] = []

    for tid in common_ids:
        f_ok = fast_fixed_by_id[tid].passed
        u_ok = up_by_id[tid].passed
        if u_ok and not f_ok:
            loophole_caught.append(tid)
        elif f_ok and not u_ok:
            false_fail_rescued.append(tid)
        elif f_ok and u_ok:
            both_pass.append(tid)
        else:
            both_fail.append(tid)

    fast_fixed_summary = summarize_scores([fast_fixed_by_id[t] for t in common_ids])
    upstream_summary = summarize_scores([up_by_id[t] for t in common_ids])
    delta = round(fast_fixed_summary["raw_pass_rate"] - upstream_summary["raw_pass_rate"], 4)

    return {
        "compared_tasks": len(common_ids),
        "fast_fixed": fast_fixed_summary,
        "upstream": upstream_summary,
        "pass_rate_delta": delta,
        "upstream_pass_fast_fixed_fail_loopholes": loophole_caught,
        "upstream_fail_fast_fixed_pass_rescued": false_fail_rescued,
        "both_pass_count": len(both_pass),
        "both_fail_count": len(both_fail),
    }
