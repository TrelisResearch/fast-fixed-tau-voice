"""Unit tests for voice-aware spoken-form normalizer and evaluator helpers."""

from __future__ import annotations

from fast_fixed_tau_voice.scoring.compare import wilson_ci_95
from fast_fixed_tau_voice.scoring.evaluator import _check_actions, _check_prerequisites
from fast_fixed_tau_voice.scoring.normalizer import (
    canonicalize_for_voice,
    communicate_info_matches,
    normalize_alphanumeric_code,
)


def test_normalizer_spoken_numbers_and_currency() -> None:
    assert communicate_info_matches("708", "Your remaining upcoming flights total seven hundred and eight dollars.")
    assert communicate_info_matches("$1,628", "The total comes to one thousand six hundred twenty eight dollars.")
    assert communicate_info_matches("481.50", "The camera costs four hundred eighty-one dollars and fifty cents.")
    assert communicate_info_matches("481.50", "The most expensive item is the action camera at $481 and 50 cents.")
    assert communicate_info_matches("1166.98", "The total is $1,166. And 98 cents.")
    assert communicate_info_matches("9.89", "The price difference is nine dollars and eighty-nine cents.")
    assert communicate_info_matches("242.92", "The new earbuds are $242.92.")
    # Word-bounded short numbers must NOT falsely match inside larger numbers!
    assert not communicate_info_matches("4", "The camera costs 481.50 dollars.")
    assert communicate_info_matches("4", "You can bring four checked bags.")


def test_normalizer_spelled_tracking_and_codes() -> None:
    assert communicate_info_matches(
        "746342064230",
        "Your tracking number is seven four six three four two zero six four two three zero.",
    )
    assert communicate_info_matches("746342064230", "The tracking number is 746-342-064-230.")
    assert normalize_alphanumeric_code("L8T 4B0G") == normalize_alphanumeric_code("L8T4B0G")
    assert normalize_alphanumeric_code("#W548-1803") == "W5481803"


def test_normalizer_spoken_email() -> None:
    norm = canonicalize_for_voice("My email is mia dot garcia at example dot com")
    assert "mia.garcia@example.com" in norm


def test_multiset_action_evaluator_consumes_matches() -> None:
    expected = [
        {"name": "transfer_to_human_agents", "arguments": {}, "compare_args": []},
        {"name": "transfer_to_human_agents", "arguments": {}, "compare_args": []},
        {"name": "transfer_to_human_agents", "arguments": {}, "compare_args": []},
    ]
    one_call = [{"name": "transfer_to_human_agents", "arguments": {"summary": "once"}}]
    three_calls = [dict(one_call[0]) for _ in range(3)]

    assert _check_actions(expected, one_call, multiset=False)[0] is True  # Upstream bug
    assert _check_actions(expected, one_call, multiset=True)[0] is False  # Fixed multiset
    assert _check_actions(expected, three_calls, multiset=True)[0] is True


def test_prerequisite_check_enforces_order_before_transfer() -> None:
    prereqs = [["check_sim_status", "check_status_bar"]]
    # Transfer BEFORE check_sim_status -> fails!
    bad_trace = [
        {"name": "transfer_to_human_agents"},
        {"name": "check_sim_status"},
    ]
    good_trace = [
        {"name": "check_sim_status"},
        {"name": "transfer_to_human_agents"},
    ]
    assert _check_prerequisites(prereqs, bad_trace)[0] is False
    assert _check_prerequisites(prereqs, good_trace)[0] is True


def test_wilson_ci_95_bounds() -> None:
    lo, hi = wilson_ci_95(26, 30)
    assert 0.69 <= lo <= 0.71
    assert 0.94 <= hi <= 0.96
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_nl_judge_retries_on_truncated_thinking_and_never_silently_defaults_false() -> None:
    import asyncio

    import pytest

    from fast_fixed_tau_voice.scoring.evaluator import _judge_single_assertion

    calls: list[int] = []

    class TruncatingThenValidClient:
        async def complete_json(self, *, messages, reasoning_effort=None, max_tokens=1024):
            calls.append(max_tokens)
            if len(calls) == 1:
                return {"content": "", "json": {}, "finish_reason": "length", "usage": {"completion_tokens": 0}}
            return {
                "content": '{"met": true, "justification": "Verified."}',
                "json": {"met": True, "justification": "Verified."},
                "finish_reason": "stop",
                "usage": {"completion_tokens": 20},
            }

    res = asyncio.run(
        _judge_single_assertion(TruncatingThenValidClient(), "Agent confirmed order.", "USER: hi\nAGENT: ok")
    )
    assert res["met"] is True
    assert calls == [4096, 8192]

    class AlwaysEmptyClient:
        async def complete_json(self, *, messages, reasoning_effort=None, max_tokens=1024):
            return {"content": "", "json": {}, "finish_reason": "length", "usage": {"completion_tokens": 0}}

    with pytest.raises(RuntimeError, match="failed to return a boolean 'met' field"):
        asyncio.run(
            _judge_single_assertion(AlwaysEmptyClient(), "Agent confirmed order.", "USER: hi\nAGENT: ok")
        )
