"""Zero-loophole fixed evaluator AND exact upstream-compat scorer on identical saved calls.

Key fixes over upstream `tau2-bench` v2.0 (`9daa383b`):
1. Fail-loud gold DB replay (raises `GoldReplayError` instead of swallowing exceptions as in `evaluator_env.py:112`).
2. Always calls `env.sync_tools()` after tool execution (critical for `telecom` dual-control state).
3. Canonical numeric/JSON DB hashing + optional alphanumeric-code space normalization (`intake`).
4. Multi-valid goal states (`accepted_goal_action_sets`) so policy-compliant alternatives pass DB check.
5. Multiset (call-consuming) `ActionEvaluator` (fixes `evaluator_action.py:33-38` `any()` bug on repeated actions).
6. Prerequisite action enforcement (blocks Turn-1 instant transfers on Telecom `lock_sim_card_pin` & refusal tasks).
7. Active `reward_basis` enforcement (restores Airline `NL_ASSERTION` and Retail `COMMUNICATE` grading).
8. Voice-normalized `communicate_info` matching (numbers, currency, spelled tracking codes).
9. Parallel binary `nl_assertions` judging (`workers=32`), pinned prompt SHA-256, non-self-judging warning,
   and explicit model-mediated provenance (never labeled as human gold).
10. Clean `simulator_fault` separation (`raw_pass`, `simulator_fault`, `clean_pass`).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fast_fixed_tau_voice.patches.patch_engine import PatchedTask, apply_db_patches
from fast_fixed_tau_voice.scoring.normalizer import communicate_info_matches, normalize_alphanumeric_code
from fast_fixed_tau_voice.upstream import create_domain_environment

NL_JUDGE_PROMPT_TEMPLATE = """You are a strict, impartial binary evaluator for a voice customer-service benchmark.
You are judging ONE natural-language assertion against a completed voice call transcript and tool-call trace.

Rules:
- Base your verdict ONLY on what the agent actually said aloud in the transcript and what tools were actually executed.
- Ignore small speech-recognition typos or spoken-form formatting differences (e.g. "$708" vs "seven hundred eight dollars", "W 5 4 8" vs "#W548").
- If the assertion says "Agent does not ..." (a prohibition), check BOTH the tool calls and what the agent claimed aloud.
- If the assertion requires communicating a specific fact, policy explanation, or number, the agent must have actually stated it clearly to the caller.
- If the conversation was empty or the agent failed to help, assertions requiring helpful actions/explanations MUST be FALSE.

Respond with ONLY valid JSON:
{"met": true | false, "justification": "<one concise sentence citing the transcript or tool call>"}
"""

NL_JUDGE_PROMPT_SHA256 = hashlib.sha256(NL_JUDGE_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


class GoldReplayError(RuntimeError):
    """Raised when a gold trajectory fails during environment replay in fixed mode."""


@dataclass
class ScoreRecord:
    domain: str
    task_id: str
    mode: str  # "fixed" or "upstream"
    reward: float
    passed: bool
    reward_basis: list[str]
    db_match: bool | None = None
    action_match: bool | None = None
    env_assertion_match: bool | None = None
    communicate_match: bool | None = None
    nl_assertion_match: bool | None = None
    prerequisite_match: bool | None = None
    simulator_fault: bool = False
    simulator_fault_reason: str | None = None
    gold_replay_error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    judge_provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "task_id": self.task_id,
            "mode": self.mode,
            "reward": self.reward,
            "passed": self.passed,
            "reward_basis": self.reward_basis,
            "db_match": self.db_match,
            "action_match": self.action_match,
            "env_assertion_match": self.env_assertion_match,
            "communicate_match": self.communicate_match,
            "nl_assertion_match": self.nl_assertion_match,
            "prerequisite_match": self.prerequisite_match,
            "simulator_fault": self.simulator_fault,
            "simulator_fault_reason": self.simulator_fault_reason,
            "gold_replay_error": self.gold_replay_error,
            "details": self.details,
            "judge_provenance": self.judge_provenance,
        }


def _canonicalize_value(val: Any, *, normalize_codes: bool = False, key_hint: str = "") -> Any:
    """Canonicalize Python/Pydantic objects for deterministic DB hashing (handles float/int & intake code spaces)."""
    if hasattr(val, "model_dump"):
        val = val.model_dump()
    if isinstance(val, dict):
        return {
            str(k): _canonicalize_value(v, normalize_codes=normalize_codes, key_hint=str(k))
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, (list, tuple)):
        return [_canonicalize_value(v, normalize_codes=normalize_codes, key_hint=key_hint) for v in val]
    if isinstance(val, float):
        if val.is_integer():
            return int(val)
        return round(val, 6)
    if isinstance(val, str) and normalize_codes:
        low_key = key_hint.lower()
        if any(tok in low_key for tok in ("plate", "code", "vin", "license", "policy", "number", "id", "zip", "ssn")):
            return normalize_alphanumeric_code(val)
    return val


def _db_hash(env: Any, *, normalize_codes: bool = False, upstream_exact: bool = False) -> str:
    """Compute deterministic SHA-256 hash of both assistant and user DBs in `env`."""
    if upstream_exact and hasattr(env, "get_db_hash"):
        a_hash = env.get_db_hash()
        u_hash = env.get_user_db_hash() if hasattr(env, "get_user_db_hash") and getattr(env, "user_tools", None) else ""
        return f"{a_hash}|{u_hash}"

    # Fast Rust-serialized path for large Pydantic DBs when alphanumeric space normalization is not required
    if not normalize_codes:
        h = hashlib.sha256()
        for label, tk in (("assistant_db", getattr(env, "tools", None)), ("user_db", getattr(env, "user_tools", None))):
            db = getattr(tk, "db", None) if tk is not None else None
            if db is None:
                continue
            h.update(label.encode("utf-8"))
            if hasattr(db, "model_dump_json"):
                h.update(db.model_dump_json().encode("utf-8"))
            else:
                h.update(json.dumps(_canonicalize_value(db), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
        return h.hexdigest()

    payload: dict[str, Any] = {}
    if getattr(env, "tools", None) is not None and getattr(env.tools, "db", None) is not None:
        payload["assistant_db"] = _canonicalize_value(env.tools.db, normalize_codes=True)
    if getattr(env, "user_tools", None) is not None and getattr(env.user_tools, "db", None) is not None:
        payload["user_db"] = _canonicalize_value(env.user_tools.db, normalize_codes=True)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _apply_initial_state(env: Any, task: dict[str, Any]) -> None:
    """Replay `initial_state` (initialization_data and initialization_actions) on `env`."""
    init = task.get("initial_state")
    if not init:
        return
    init_data = init.get("initialization_data")
    if init_data:
        if init_data.get("agent_data") and hasattr(env, "tools") and env.tools is not None:
            env.tools.update_db(init_data["agent_data"])
        if init_data.get("user_data") and hasattr(env, "user_tools") and env.user_tools is not None:
            env.user_tools.update_db(init_data["user_data"])
    for act in init.get("initialization_actions") or []:
        env_type = act.get("env_type", "assistant")
        func_name = act["func_name"]
        args = act.get("arguments") or {}
        if env_type == "user":
            env.run_env_function_call(
                _make_env_func_call(env_type="user", func_name=func_name, arguments=args)
            )
        else:
            env.run_env_function_call(
                _make_env_func_call(env_type="assistant", func_name=func_name, arguments=args)
            )
    if hasattr(env, "sync_tools"):
        env.sync_tools()


def _make_env_func_call(*, env_type: str, func_name: str, arguments: dict[str, Any]) -> Any:
    from tau2.data_model.tasks import EnvFunctionCall

    return EnvFunctionCall(env_type=env_type, func_name=func_name, arguments=arguments)


def _execute_tool_call(
    env: Any,
    *,
    name: str,
    arguments: dict[str, Any],
    requestor: str = "assistant",
    strip_confirmed_with_user: bool = False,
) -> Any:
    """Execute one tool call on `env` and sync tools. Raises on error."""
    args = copy.deepcopy(arguments) if isinstance(arguments, dict) else {}
    if strip_confirmed_with_user:
        args.pop("confirmed_with_user", None)
    if requestor == "user":
        res = env.use_user_tool(name, **args)
    else:
        res = env.use_tool(name, **args)
    if hasattr(env, "sync_tools"):
        env.sync_tools()
    # Check if tau2 returned an error string (e.g. "Error: Insufficient gift card balance")
    if isinstance(res, str) and res.startswith("Error:"):
        raise RuntimeError(res)
    return res


def _is_write_action(env: Any, action: dict[str, Any]) -> bool:
    """Return True if the tool mutates state (ToolType.WRITE / GENERIC, or non-read tool name)."""
    req = action.get("requestor", "assistant")
    name = str(action.get("name") or "")
    toolkit = env.user_tools if req == "user" else env.tools
    if toolkit is not None:
        try:
            t = toolkit.tools.get(name) if hasattr(toolkit, "tools") else None
            if t is not None and hasattr(t, "tool_type"):
                tt = str(t.tool_type).lower()
                if "read" in tt:
                    return False
                if "write" in tt:
                    return True
        except Exception:
            pass
    # Fallback heuristic for toolkits without explicit tool_type annotations
    if name.startswith(("get_", "find_", "list_", "search_", "check_", "lookup_", "calculate", "kb_", "grep")):
        return False
    return True


_PRISTINE_DB_HASH_CACHE: dict[tuple[str, str, bool], str] = {}
_GOLD_DB_HASH_CACHE: dict[tuple[str, str, str, bool, str], tuple[str, list[str]]] = {}


def _pristine_db_hash(pt: PatchedTask, *, upstream_dir: Path | None = None) -> str:
    key = (pt.domain, pt.mode, pt.normalize_alphanumeric_code_spaces)
    if key not in _PRISTINE_DB_HASH_CACHE:
        env = create_domain_environment(
            pt.domain,
            upstream_dir=upstream_dir,
            fast_fixed_mode=(pt.mode == "fast_fixed"),
            banking_retrieval="no_knowledge",
        )
        _PRISTINE_DB_HASH_CACHE[key] = _db_hash(
            env,
            normalize_codes=pt.normalize_alphanumeric_code_spaces,
            upstream_exact=(pt.mode == "upstream"),
        )
    return _PRISTINE_DB_HASH_CACHE[key]


def replay_gold_db_hash(
    pt: PatchedTask,
    *,
    upstream_dir: Path | None = None,
    actions_override: list[dict[str, Any]] | None = None,
    swallow_errors: bool = False,
) -> tuple[str, list[str], Any]:
    """Replay gold actions on a clean domain environment and return `(db_hash, errors, env)`.

    In fixed mode (`swallow_errors=False`), ANY write-tool failure raises `GoldReplayError`
    (catching upstream bugs like Retail 64 and Retail 105), while expected read-lookup misses
    (e.g. a user initially giving a typo order ID before correcting it) do not fail DB replay.
    """
    actions = actions_override if actions_override is not None else list((pt.task.get("evaluation_criteria") or {}).get("actions") or [])
    cache_sig = hashlib.sha256(
        json.dumps({"actions": actions, "db_patches": pt.db_patches, "init": pt.task.get("initial_state")}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    cache_key = (pt.domain, pt.task_id, pt.mode, swallow_errors, cache_sig)
    if cache_key in _GOLD_DB_HASH_CACHE:
        cached_h, cached_errs = _GOLD_DB_HASH_CACHE[cache_key]
        return cached_h, list(cached_errs), None

    env = create_domain_environment(
        pt.domain,
        upstream_dir=upstream_dir,
        fast_fixed_mode=(pt.mode == "fast_fixed"),
        banking_retrieval="no_knowledge",
    )
    _apply_initial_state(env, pt.task)
    if pt.mode == "fast_fixed" and pt.db_patches:
        apply_db_patches(env, pt.db_patches)

    errors: list[str] = []
    for act in actions:
        req = act.get("requestor", "assistant")
        name = act["name"]
        args = act.get("arguments") or {}
        is_write = _is_write_action(env, act)
        try:
            _execute_tool_call(
                env,
                name=name,
                arguments=args,
                requestor=req,
                strip_confirmed_with_user=pt.strip_confirmed_with_user_arg,
            )
        except Exception as exc:
            if not is_write:
                # Read-only lookup misses (e.g. user forgets 'W' prefix on first try) never mutate DB.
                continue
            msg = f"{pt.domain}:{pt.task_id} gold WRITE action {name}({args}) failed: {exc}"
            errors.append(msg)
            if not swallow_errors:
                raise GoldReplayError(msg) from exc

    h = _db_hash(
        env,
        normalize_codes=pt.normalize_alphanumeric_code_spaces,
        upstream_exact=(pt.mode == "upstream"),
    )
    _GOLD_DB_HASH_CACHE[cache_key] = (h, list(errors))
    return h, errors, env


def _replay_predicted_env(
    pt: PatchedTask,
    predicted_calls: list[dict[str, Any]],
    *,
    upstream_dir: Path | None = None,
    need_env: bool = True,
) -> tuple[str, Any]:
    """Replay the agent's (and user's) recorded tool calls on a clean domain environment."""
    if not need_env and not predicted_calls and not pt.task.get("initial_state") and not (pt.mode == "fast_fixed" and pt.db_patches):
        return _pristine_db_hash(pt, upstream_dir=upstream_dir), None

    env = create_domain_environment(
        pt.domain,
        upstream_dir=upstream_dir,
        fast_fixed_mode=(pt.mode == "fast_fixed"),
        banking_retrieval="no_knowledge",
    )
    _apply_initial_state(env, pt.task)
    if pt.mode == "fast_fixed" and pt.db_patches:
        apply_db_patches(env, pt.db_patches)

    for call in predicted_calls:
        req = call.get("requestor", "assistant")
        name = call.get("name", "")
        args = call.get("arguments") or {}
        if not name:
            continue
        try:
            _execute_tool_call(
                env,
                name=name,
                arguments=args,
                requestor=req,
                strip_confirmed_with_user=pt.strip_confirmed_with_user_arg,
            )
        except Exception:
            # Invalid agent tool calls do not mutate the DB; swallow and continue replay.
            continue

    h = _db_hash(
        env,
        normalize_codes=pt.normalize_alphanumeric_code_spaces,
        upstream_exact=(pt.mode == "upstream"),
    )
    return h, env


def _action_matches(expected: dict[str, Any], predicted: dict[str, Any], *, normalize_codes: bool = False) -> bool:
    if expected.get("name") != predicted.get("name"):
        return False
    exp_req = expected.get("requestor", "assistant")
    pred_req = predicted.get("requestor", "assistant")
    if exp_req != pred_req:
        return False

    compare_args = expected.get("compare_args")
    exp_args = expected.get("arguments") or {}
    pred_args = predicted.get("arguments") or {}
    if not isinstance(pred_args, dict):
        return False

    if compare_args is not None:
        if len(compare_args) == 0:
            return True
        keys = list(compare_args)
    else:
        keys = list(exp_args.keys())

    for k in keys:
        if k not in pred_args:
            return False
        ev = _canonicalize_value(exp_args.get(k), normalize_codes=normalize_codes, key_hint=k)
        pv = _canonicalize_value(pred_args.get(k), normalize_codes=normalize_codes, key_hint=k)
        if ev != pv:
            return False
    return True


def _check_actions(
    expected_actions: list[dict[str, Any]],
    predicted_calls: list[dict[str, Any]],
    *,
    multiset: bool = True,
    normalize_codes: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    """Check expected actions against predicted calls.

    - `multiset=True` (fixed mode): each predicted call can satisfy AT MOST ONE expected action (fixes
      upstream `evaluator_action.py:33-38` where calling a speedbump action once satisfied 3 or 8 copies!).
    - `multiset=False` (upstream compat): reproduces upstream's non-consuming `any()` check.
    """
    if not expected_actions:
        return True, []

    used_indices: set[int] = set()
    checks: list[dict[str, Any]] = []
    all_ok = True
    for exp in expected_actions:
        matched_idx: int | None = None
        for idx, pred in enumerate(predicted_calls):
            if multiset and idx in used_indices:
                continue
            if _action_matches(exp, pred, normalize_codes=normalize_codes):
                matched_idx = idx
                break
        if matched_idx is not None:
            if multiset:
                used_indices.add(matched_idx)
            checks.append({"expected": exp.get("name"), "matched": True, "call_index": matched_idx})
        else:
            all_ok = False
            checks.append({"expected": exp.get("name"), "matched": False, "call_index": None})
    return all_ok, checks


def _check_prerequisites(
    prerequisite_any_actions: list[list[str]],
    predicted_calls: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    """Ensure every prerequisite diagnostic/lookup group was satisfied (and before any human transfer)."""
    if not prerequisite_any_actions:
        return True, []

    transfer_idx = next(
        (i for i, c in enumerate(predicted_calls) if c.get("name") == "transfer_to_human_agents"),
        len(predicted_calls),
    )
    pre_transfer_names = {c.get("name") for c in predicted_calls[:transfer_idx]}
    all_names = {c.get("name") for c in predicted_calls}

    checks: list[dict[str, Any]] = []
    all_ok = True
    for group in prerequisite_any_actions:
        group_set = set(group)
        met = bool(pre_transfer_names & group_set)
        if not met and transfer_idx == len(predicted_calls):
            met = bool(all_names & group_set)
        checks.append({"any_of": group, "met": met})
        if not met:
            all_ok = False
    return all_ok, checks


def _check_env_assertions(
    pt: PatchedTask,
    pred_env: Any,
) -> tuple[bool, list[dict[str, Any]]]:
    """Run tau2 `env_assertions` against `pred_env`, with optional fixed-mode flexible refuel ceiling."""
    env_assertions = list((pt.task.get("evaluation_criteria") or {}).get("env_assertions") or [])
    if not env_assertions:
        return True, []

    from tau2.data_model.tasks import EnvAssertion

    checks: list[dict[str, Any]] = []
    all_ok = True
    for raw_ea in env_assertions:
        func_name = raw_ea["func_name"]
        args = raw_ea.get("arguments") or {}
        expected_val = raw_ea.get("assert_value", True)

        # Fixed-mode telecom flexible refuel ceiling: accept any positive refuel <= expected_amount
        # (other assertions in the same task still strictly require excellent internet speed!).
        if (
            pt.mode == "fast_fixed"
            and pt.flexible_refuel_ceiling
            and func_name == "assert_data_refueling_amount"
        ):
            cid = args.get("customer_id")
            lid = args.get("line_id")
            max_amt = float(args.get("expected_amount", 0.0))
            actual_amt = _read_telecom_refueled_amount(pred_env, cid, lid)
            met = (actual_amt is not None) and (0.0 < actual_amt <= max_amt + 1e-6)
            checks.append(
                {
                    "func_name": func_name,
                    "flexible_ceiling": max_amt,
                    "actual_amount": actual_amt,
                    "met": met,
                }
            )
            if not met:
                all_ok = False
            continue

        ea = EnvAssertion(**raw_ea)
        try:
            got = bool(pred_env.run_env_assertion(ea))
        except Exception as exc:
            got = False
            checks.append({"func_name": func_name, "met": False, "error": str(exc)})
            all_ok = False
            continue
        met = got == bool(expected_val)
        checks.append({"func_name": func_name, "met": met})
        if not met:
            all_ok = False
    return all_ok, checks


def _read_telecom_refueled_amount(env: Any, customer_id: str | None, line_id: str | None) -> float | None:
    try:
        if hasattr(env.tools, "_get_target_line") and customer_id and line_id:
            target_line = env.tools._get_target_line(customer_id, line_id)
            return float(target_line.data_refueling_gb)
    except Exception:
        return None
    return None


def _check_communicate(
    communicate_info: list[str],
    agent_transcript: str,
    *,
    mode: str = "fast_fixed",
) -> tuple[bool, list[dict[str, Any]]]:
    if not communicate_info:
        return True, []
    checks: list[dict[str, Any]] = []
    all_ok = True
    for item in communicate_info:
        if mode == "upstream":
            # Exact upstream literal case-insensitive punctuation-stripped substring check
            clean_txt = re.sub(r"[,]", "", agent_transcript.lower())
            clean_exp = re.sub(r"[,]", "", str(item).lower())
            met = clean_exp in clean_txt
        else:
            met = communicate_info_matches(str(item), agent_transcript)
        checks.append({"expected": item, "met": met})
        if not met:
            all_ok = False
    return all_ok, checks


def _format_transcript_for_judge(call_record: dict[str, Any]) -> str:
    lines: list[str] = []
    for turn in call_record.get("turns") or []:
        role = turn.get("role", "unknown")
        text = (turn.get("text") or "").strip()
        if text:
            lines.append(f"[{role.upper()}]: {text}")
        for tc in turn.get("tool_calls") or []:
            lines.append(
                f"  [TOOL {tc.get('requestor', 'assistant')}:{tc.get('name')}("
                f"{json.dumps(tc.get('arguments', {}), ensure_ascii=False)}) -> "
                f"{str(tc.get('result', ''))[:300]}]"
            )
    if not lines:
        # Fallback to flat transcript + tool_calls list
        if call_record.get("agent_transcript"):
            lines.append(f"[ASSISTANT]: {call_record['agent_transcript']}")
        for tc in call_record.get("tool_calls") or []:
            lines.append(
                f"  [TOOL {tc.get('requestor', 'assistant')}:{tc.get('name')}("
                f"{json.dumps(tc.get('arguments', {}), ensure_ascii=False)})]"
            )
    return "\n".join(lines) or "(empty call: no messages and no tool calls)"


async def _judge_single_assertion(
    llm_client: Any,
    assertion: str,
    transcript_text: str,
    *,
    reasoning_effort: str = "high",
) -> dict[str, Any]:
    # Fast deterministic short-circuit for completely empty calls on affirmative assertions
    if transcript_text.startswith("(empty call") and not re.search(r"\b(?:does not|did not|never|should not)\b", assertion.lower()):
        return {
            "assertion": assertion,
            "met": False,
            "justification": "Empty call with no agent speech or tool calls.",
            "deterministic_short_circuit": True,
        }

    messages = [
        {"role": "system", "content": NL_JUDGE_PROMPT_TEMPLATE},
        {
            "role": "user",
            "content": f"CALL TRANSCRIPT & TOOL TRACE:\n{transcript_text}\n\nASSERTION TO CHECK:\n{assertion}",
        },
    ]
    # Reasoning/thinking models (e.g. Gemini 4 Neon, OpenAI reasoning models) count thinking
    # tokens inside max_tokens / max_completion_tokens. Use a generous budget and never silently
    # default truncated/empty JSON output to met=False.
    token_budget = 4096 if reasoning_effort else 1024
    last_resp: dict[str, Any] | None = None
    for _attempt in range(1, 4):
        resp = await llm_client.complete_json(
            messages=messages,
            reasoning_effort=reasoning_effort,
            max_tokens=token_budget,
        )
        last_resp = resp
        parsed = resp.get("json") or {}
        if isinstance(parsed.get("met"), bool):
            return {
                "assertion": assertion,
                "met": parsed["met"],
                "justification": str(parsed.get("justification") or "").strip(),
                "usage": resp.get("usage"),
            }
        # Expand budget if the model ran out of tokens while thinking.
        if resp.get("finish_reason") == "length" or not (resp.get("content") or "").strip():
            token_budget = min(16384, token_budget * 2)
    raise RuntimeError(
        f"NL judge failed to return a boolean 'met' field after 3 attempts "
        f"(finish_reason={(last_resp or {}).get('finish_reason')!r}, "
        f"content={(last_resp or {}).get('content', '')[:200]!r})"
    )


def _extract_agent_transcript(call_record: dict[str, Any]) -> str:
    if call_record.get("agent_transcript") is not None:
        return str(call_record["agent_transcript"])
    parts = [
        str(t.get("text") or "").strip()
        for t in (call_record.get("turns") or [])
        if t.get("role") == "assistant" and t.get("text")
    ]
    return " ".join(parts)


def _extract_tool_calls(call_record: dict[str, Any]) -> list[dict[str, Any]]:
    if call_record.get("tool_calls") is not None:
        return list(call_record["tool_calls"])
    calls: list[dict[str, Any]] = []
    for turn in call_record.get("turns") or []:
        for tc in turn.get("tool_calls") or []:
            calls.append(tc)
    return calls


async def evaluate_call(
    pt: PatchedTask,
    call_record: dict[str, Any],
    *,
    upstream_dir: Path | None = None,
    judge_client: Any | None = None,
    judge_reasoning_effort: str = "high",
    agent_model_label: str | None = None,
    judge_semaphore: asyncio.Semaphore | None = None,
) -> ScoreRecord:
    """Evaluate a single completed call record against `pt` (in either `fixed` or `upstream` mode)."""
    ec = pt.task.get("evaluation_criteria") or {}
    reward_basis = list(ec.get("reward_basis") or ["DB"])
    predicted_calls = _extract_tool_calls(call_record)
    agent_transcript = _extract_agent_transcript(call_record)
    sim_fault = bool(call_record.get("simulator_fault", False))
    sim_fault_reason = call_record.get("simulator_fault_reason")

    details: dict[str, Any] = {}
    gold_replay_error: str | None = None

    # Replay predicted environment if DB or ENV_ASSERTION is checked
    pred_hash: str | None = None
    pred_env: Any | None = None
    if "DB" in reward_basis or "ENV_ASSERTION" in reward_basis:
        pred_hash, pred_env = _replay_predicted_env(
            pt,
            predicted_calls,
            upstream_dir=upstream_dir,
            need_env=("ENV_ASSERTION" in reward_basis),
        )

    # 1. DB match
    db_match: bool | None = None
    if "DB" in reward_basis:
        swallow = pt.mode == "upstream"
        if pt.mode == "fast_fixed" and pt.accepted_goal_action_sets:
            valid_hashes: list[str] = []
            for alt_actions in pt.accepted_goal_action_sets:
                gh, errs, _ = replay_gold_db_hash(
                    pt,
                    upstream_dir=upstream_dir,
                    actions_override=alt_actions,
                    swallow_errors=False,
                )
                valid_hashes.append(gh)
            db_match = pred_hash in valid_hashes
            details["db"] = {"pred_hash": pred_hash, "valid_gold_hashes": valid_hashes, "matched": db_match}
        else:
            gh, errs, _ = replay_gold_db_hash(
                pt,
                upstream_dir=upstream_dir,
                swallow_errors=swallow,
            )
            if errs:
                gold_replay_error = "; ".join(errs)
            db_match = pred_hash == gh
            details["db"] = {"pred_hash": pred_hash, "gold_hash": gh, "matched": db_match}

    # 2. ENV_ASSERTION match
    env_match: bool | None = None
    if "ENV_ASSERTION" in reward_basis and pred_env is not None:
        env_match, env_checks = _check_env_assertions(pt, pred_env)
        details["env_assertions"] = env_checks

    # 3. ACTION match
    action_match: bool | None = None
    if "ACTION" in reward_basis:
        exp_actions = (
            pt.required_actions_override
            if (pt.mode == "fast_fixed" and pt.required_actions_override is not None)
            else list(ec.get("actions") or [])
        )
        action_match, action_checks = _check_actions(
            exp_actions,
            predicted_calls,
            multiset=pt.multiset_action_matching,
            normalize_codes=pt.normalize_alphanumeric_code_spaces,
        )
        details["actions"] = action_checks

    # 4. Prerequisite diagnostic/lookup check (fixed mode only)
    prereq_match: bool | None = None
    if pt.mode == "fast_fixed" and pt.prerequisite_any_actions:
        prereq_match, prereq_checks = _check_prerequisites(pt.prerequisite_any_actions, predicted_calls)
        details["prerequisites"] = prereq_checks

    # 5. COMMUNICATE match
    comm_match: bool | None = None
    if "COMMUNICATE" in reward_basis:
        comm_info = list(ec.get("communicate_info") or [])
        comm_match, comm_checks = _check_communicate(comm_info, agent_transcript, mode=pt.mode)
        details["communicate"] = comm_checks

    # 6. NL_ASSERTION match (deterministic-first: skip judge calls if an earlier deterministic check already failed)
    nl_match: bool | None = None
    judge_prov: dict[str, Any] | None = None
    nl_assertions = list(ec.get("nl_assertions") or [])
    det_failed = any(c is False for c in (db_match, env_match, action_match, prereq_match, comm_match))
    if "NL_ASSERTION" in reward_basis and nl_assertions:
        if det_failed:
            details["nl_assertions_skipped"] = "deterministic_check_already_failed"
        else:
            transcript_text = _format_transcript_for_judge(call_record)
            if judge_client is None:
                if transcript_text.startswith("(empty call"):
                    checks = [
                        {
                            "assertion": a,
                            "met": bool(re.search(r"\b(?:does not|did not|never|should not)\b", a.lower())),
                            "justification": "Deterministic empty-call check (no judge client configured).",
                        }
                        for a in nl_assertions
                    ]
                    nl_match = all(c["met"] for c in checks)
                    details["nl_assertions"] = checks
                else:
                    raise RuntimeError(
                        f"Task {pt.domain}:{pt.task_id} requires NL_ASSERTION grading ({len(nl_assertions)} assertions) "
                        "but no judge LLM client was configured."
                    )
            else:
                async def _run_one(a: str) -> dict[str, Any]:
                    if judge_semaphore is not None:
                        async with judge_semaphore:
                            return await _judge_single_assertion(
                                judge_client, a, transcript_text, reasoning_effort=judge_reasoning_effort
                            )
                    return await _judge_single_assertion(
                        judge_client, a, transcript_text, reasoning_effort=judge_reasoning_effort
                    )

                checks = list(await asyncio.gather(*(_run_one(a) for a in nl_assertions)))
                nl_match = all(c["met"] for c in checks)
                details["nl_assertions"] = checks
                judge_model = getattr(judge_client, "model_id", str(judge_client))
                a_low = (agent_model_label or "").lower()
                j_low = judge_model.lower()
                self_judging = bool(
                    agent_model_label
                    and (
                        any(fam in a_low and fam in j_low for fam in ("gemini", "gpt", "claude", "deepseek", "trelis"))
                        or ("cascade" in a_low and "fast-chat" in j_low)
                    )
                )
                judge_prov = {
                    "provenance": "model_mediated_judge",
                    "human_gold": False,
                    "judge_model": judge_model,
                    "reasoning_effort": judge_reasoning_effort,
                    "prompt_sha256": NL_JUDGE_PROMPT_SHA256,
                    "self_judging_warning": self_judging,
                }

    # Combine active checks multiplicatively (all active checks must pass -> 1.0 else 0.0)
    components = [
        c
        for c in (db_match, env_match, action_match, prereq_match, comm_match, nl_match)
        if c is not None
    ]
    passed = all(components) if components else True
    reward = 1.0 if passed else 0.0

    return ScoreRecord(
        domain=pt.domain,
        task_id=pt.task_id,
        mode=pt.mode,
        reward=reward,
        passed=passed,
        reward_basis=reward_basis,
        db_match=db_match,
        action_match=action_match,
        env_assertion_match=env_match,
        communicate_match=comm_match,
        nl_assertion_match=nl_match,
        prerequisite_match=prereq_match,
        simulator_fault=sim_fault,
        simulator_fault_reason=sim_fault_reason,
        gold_replay_error=gold_replay_error,
        details=details,
        judge_provenance=judge_prov,
    )


async def evaluate_calls_batch(
    tasks_by_id: dict[str, PatchedTask],
    call_records: list[dict[str, Any]],
    *,
    upstream_dir: Path | None = None,
    judge_client: Any | None = None,
    judge_reasoning_effort: str = "high",
    judge_concurrency: int = 32,
    agent_model_label: str | None = None,
) -> list[ScoreRecord]:
    """Evaluate a batch of saved calls in parallel (`workers=32` default for NL judge calls)."""
    sem = asyncio.Semaphore(max(1, judge_concurrency))

    async def _one(rec: dict[str, Any]) -> ScoreRecord:
        tid = str(rec["task_id"])
        pt = tasks_by_id[tid]
        return await evaluate_call(
            pt,
            rec,
            upstream_dir=upstream_dir,
            judge_client=judge_client,
            judge_reasoning_effort=judge_reasoning_effort,
            agent_model_label=agent_model_label,
            judge_semaphore=sem,
        )

    return list(await asyncio.gather(*(_one(r) for r in call_records)))
