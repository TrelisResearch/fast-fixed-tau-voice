"""Voice-aware normalizer, zero-loophole fixed evaluator, and upstream comparator."""

from fast_fixed_tau_voice.scoring.compare import compare_runs, summarize_scores
from fast_fixed_tau_voice.scoring.evaluator import (
    GoldReplayError,
    ScoreRecord,
    evaluate_call,
    evaluate_calls_batch,
    replay_gold_db_hash,
)
from fast_fixed_tau_voice.scoring.normalizer import (
    canonicalize_for_voice,
    communicate_info_matches,
    normalize_alphanumeric_code,
)

__all__ = [
    "GoldReplayError",
    "ScoreRecord",
    "canonicalize_for_voice",
    "communicate_info_matches",
    "compare_runs",
    "evaluate_call",
    "evaluate_calls_batch",
    "normalize_alphanumeric_code",
    "replay_gold_db_hash",
    "summarize_scores",
]
