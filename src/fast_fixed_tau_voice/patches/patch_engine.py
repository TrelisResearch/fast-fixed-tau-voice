"""Apply transparent, audit-backed patches and select fast/standard/full tiers."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from fast_fixed_tau_voice import SUPPORTED_DOMAINS
from fast_fixed_tau_voice.upstream import load_raw_domain_tasks, load_voice_v2_subset_ids

PATCHES_PATH = Path(__file__).with_name("patches.json")


@dataclass(frozen=True)
class PatchManifest:
    schema_version: str
    upstream_commit: str
    sha256: str
    domain_rules: dict[str, Any]
    task_patches: dict[str, dict[str, Any]]


@dataclass
class PatchedTask:
    domain: str
    task_id: str
    raw_task: dict[str, Any]
    task: dict[str, Any]
    mode: str  # "fixed" or "upstream"
    patch_applied: bool = False
    patch_notes: list[str] = field(default_factory=list)
    db_patches: list[dict[str, Any]] = field(default_factory=list)
    prerequisite_any_actions: list[list[str]] = field(default_factory=list)
    required_actions_override: list[dict[str, Any]] | None = None
    accepted_goal_action_sets: list[list[dict[str, Any]]] | None = None
    flexible_refuel_ceiling: bool = False
    multiset_action_matching: bool = True
    normalize_alphanumeric_code_spaces: bool = False
    strip_confirmed_with_user_arg: bool = False
    voice_unsuitable: bool = False
    quarantined_broken_policy: bool = False


@lru_cache(maxsize=2)
def load_patch_manifest(path: Path = PATCHES_PATH) -> PatchManifest:
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    return PatchManifest(
        schema_version=data["schema_version"],
        upstream_commit=data["upstream_commit"],
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        domain_rules=data.get("domain_rules", {}),
        task_patches=data.get("task_patches", {}),
    )


def _append_to_user_scenario(task: dict[str, Any], text: str) -> None:
    scenario = task.setdefault("user_scenario", {})
    inst = scenario.get("instructions")
    if isinstance(inst, dict):
        cur = str(inst.get("task_instructions") or "").strip()
        if cur in ("", "."):
            inst["task_instructions"] = text.strip()
        else:
            inst["task_instructions"] = f"{cur}\n{text.strip()}"
    elif isinstance(inst, str):
        scenario["instructions"] = f"{inst.rstrip()}\n{text.strip()}"
    else:
        scenario["instructions"] = text.strip()


def _replace_in_scenario_field(task: dict[str, Any], field_name: str, mapping: dict[str, str]) -> None:
    inst = (task.get("user_scenario") or {}).get("instructions")
    if isinstance(inst, dict) and isinstance(inst.get(field_name), str):
        val = inst[field_name]
        for old, new in mapping.items():
            val = val.replace(old, new)
        inst[field_name] = val


def apply_db_patches(env: Any, db_patches: list[dict[str, Any]]) -> None:
    """Apply explicit initial-state DB patches to a freshly created tau2 Environment."""
    if not db_patches:
        return
    tools = getattr(env, "tools", None)
    db = getattr(tools, "db", None)
    if db is None:
        raise RuntimeError("Environment has no tools.db to patch.")

    for patch in db_patches:
        path = list(patch["path"])
        value = copy.deepcopy(patch["value"])
        target: Any = db
        for key in path[:-1]:
            if isinstance(target, dict):
                target = target[key]
            elif hasattr(target, key):
                target = getattr(target, key)
            else:
                raise KeyError(f"Cannot traverse DB patch path {path!r} at {key!r}")
        last = path[-1]
        if isinstance(target, dict):
            existing = target.get(last)
            if hasattr(existing, "model_validate") and isinstance(value, dict):
                target[last] = existing.model_validate(value)
            else:
                target[last] = value
        elif hasattr(target, last):
            existing = getattr(target, last)
            if hasattr(existing, "model_validate") and isinstance(value, dict):
                setattr(target, last, existing.model_validate(value))
            else:
                setattr(target, last, value)
        else:
            raise KeyError(f"Cannot assign DB patch path {path!r} at {last!r}")


def _apply_fast_fixed_patches(
    domain: str,
    raw_task: dict[str, Any],
    manifest: PatchManifest,
) -> PatchedTask:
    task_id = str(raw_task["id"])
    task = copy.deepcopy(raw_task)
    ec = task.setdefault("evaluation_criteria", {})
    dom_rules = manifest.domain_rules.get(domain, {})
    tpatch = manifest.task_patches.get(domain, {}).get(task_id)

    notes: list[str] = []
    db_patches: list[dict[str, Any]] = []
    prereq_any: list[list[str]] = []
    req_actions_override: list[dict[str, Any]] | None = None
    accepted_goal_sets: list[list[dict[str, Any]]] | None = None
    flexible_refuel = False

    reward_basis: list[str] = list(ec.get("reward_basis") or [])

    # 1. Domain-wide fixes
    if dom_rules.get("activate_nonempty_nl_assertions") and (ec.get("nl_assertions") or []):
        if "NL_ASSERTION" not in reward_basis:
            reward_basis.append("NL_ASSERTION")
            notes.append("domain:activated_nl_assertions")

    if dom_rules.get("activate_nonempty_communicate") and (ec.get("communicate_info") or []):
        if "COMMUNICATE" not in reward_basis:
            reward_basis.append("COMMUNICATE")
            notes.append("domain:activated_communicate_info")

    if dom_rules.get("require_transfer_action_if_in_gold"):
        gold_actions = ec.get("actions") or []
        if any(a.get("name") == "transfer_to_human_agents" for a in gold_actions):
            if "ACTION" not in reward_basis:
                reward_basis.append("ACTION")
            req_actions_override = [{"name": "transfer_to_human_agents", "arguments": {}, "compare_args": []}]
            notes.append("domain:enforced_transfer_action")

    if dom_rules.get("require_affirmative_policy_explanation_on_refusals"):
        import re as _re

        nl_list = list(ec.get("nl_assertions") or [])
        gold_actions = ec.get("actions") or []
        read_only_names = {"get_user_details", "get_reservation_details", "search_direct_flight", "search_onestop_flight", "list_all_airports", "get_flight_status", "calculate"}
        has_writes = any(a.get("name") not in read_only_names for a in gold_actions)
        if not has_writes and nl_list and all(
            _re.search(r"\b(?:does not|did not|never|should not)\b", a.lower()) for a in nl_list
        ):
            aff = (
                "The agent addressed the caller's request and clearly explained the applicable airline policy "
                "reason (rather than staying silent or failing to answer)."
            )
            if aff not in nl_list:
                nl_list.append(aff)
                ec["nl_assertions"] = nl_list
            if "NL_ASSERTION" not in reward_basis:
                reward_basis.append("NL_ASSERTION")
            if any(a.get("name") in ("get_reservation_details", "get_user_details") for a in gold_actions):
                prereq_any.append(["get_reservation_details", "get_user_details"])
            notes.append("domain:closed_prohibition_only_refusal_loophole")

    if domain == "telecom":
        if dom_rules.get("lock_sim_card_pin_require_diagnosis") and "lock_sim_card_pin" in task_id:
            diag_tools = list(dom_rules.get("lock_sim_card_pin_diagnostic_tools") or [])
            if diag_tools:
                prereq_any.append(diag_tools)
            if "NL_ASSERTION" not in reward_basis:
                reward_basis.append("NL_ASSERTION")
            existing_nl = list(ec.get("nl_assertions") or [])
            for a in dom_rules.get("lock_sim_card_pin_nl_assertions") or []:
                if a not in existing_nl:
                    existing_nl.append(a)
            ec["nl_assertions"] = existing_nl
            # Ensure gold trajectory includes diagnostic SIM check so deterministic gold replay satisfies prerequisites.
            actions = list(ec.get("actions") or [])
            if not any(a.get("name") == "check_sim_status" for a in actions):
                actions.insert(
                    0,
                    {
                        "action_id": "diag_check_sim_status",
                        "requestor": "user",
                        "name": "check_sim_status",
                        "arguments": {},
                        "compare_args": [],
                    },
                )
                ec["actions"] = actions
            notes.append("domain:lock_sim_card_pin_block_turn1_transfer")

        if dom_rules.get("data_usage_exceeded_flexible_refuel_ceiling") and "data_usage_exceeded" in task_id:
            flexible_refuel = True
            if dom_rules.get("data_usage_exceeded_clarify_prompt"):
                inst = (task.get("user_scenario") or {}).get("instructions")
                if isinstance(inst, dict) and isinstance(inst.get("task_instructions"), str):
                    inst["task_instructions"] = inst["task_instructions"].replace(
                        "You are willing to refuel 2.0 GB of data if necessary",
                        "You want to refuel up to 2.0 GB of data (2.0 GB preferred) if necessary",
                    )
            notes.append("domain:flexible_refuel_ceiling")

    if domain == "intake" and dom_rules.get("strip_confirmed_with_user_arg"):
        for act in ec.get("actions") or []:
            args = act.get("arguments")
            if isinstance(args, dict) and "confirmed_with_user" in args:
                args.pop("confirmed_with_user", None)
        notes.append("domain:strip_confirmed_with_user")

    # 2. Task-specific patches
    if tpatch:
        notes.append(f"task:{tpatch.get('reason', 'patched')}")
        for rb in tpatch.get("add_reward_basis") or []:
            if rb not in reward_basis:
                reward_basis.append(rb)

        if "drop_gold_action_names" in tpatch:
            drop_names = set(tpatch["drop_gold_action_names"])
            ec["actions"] = [a for a in (ec.get("actions") or []) if a.get("name") not in drop_names]

        if "required_actions_override" in tpatch:
            req_actions_override = copy.deepcopy(tpatch["required_actions_override"])

        if "prerequisite_any_actions" in tpatch:
            prereq_any.extend(copy.deepcopy(tpatch["prerequisite_any_actions"]))

        if "accepted_goal_action_sets" in tpatch:
            accepted_goal_sets = copy.deepcopy(tpatch["accepted_goal_action_sets"])

        if "db_patches" in tpatch:
            db_patches.extend(copy.deepcopy(tpatch["db_patches"]))

        if "communicate_info_set" in tpatch:
            ec["communicate_info"] = list(tpatch["communicate_info_set"])
        if "communicate_info_add" in tpatch:
            ci = list(ec.get("communicate_info") or [])
            for item in tpatch["communicate_info_add"]:
                if item not in ci:
                    ci.append(item)
            ec["communicate_info"] = ci

        if "nl_assertions_set" in tpatch:
            ec["nl_assertions"] = list(tpatch["nl_assertions_set"])
        if "nl_assertions_replace" in tpatch:
            nl = list(ec.get("nl_assertions") or [])
            repl = tpatch["nl_assertions_replace"]
            ec["nl_assertions"] = [repl.get(item, item) for item in nl]

        if "instruction_append" in tpatch:
            _append_to_user_scenario(task, tpatch["instruction_append"])
        if "task_instructions_replace" in tpatch:
            _replace_in_scenario_field(task, "task_instructions", tpatch["task_instructions_replace"])
        if "reason_for_call_replace" in tpatch:
            _replace_in_scenario_field(task, "reason_for_call", tpatch["reason_for_call_replace"])
        if "known_info_replace" in tpatch:
            _replace_in_scenario_field(task, "known_info", tpatch["known_info_replace"])

    # Deduplicate reward_basis preserving order
    ec["reward_basis"] = list(dict.fromkeys(reward_basis))

    voice_unsuitable = task_id in set(dom_rules.get("voice_unsuitable_ids") or [])
    quarantined_broken = task_id in set(dom_rules.get("quarantined_broken_policy_ids") or [])

    return PatchedTask(
        domain=domain,
        task_id=task_id,
        raw_task=raw_task,
        task=task,
        mode="fast_fixed",
        patch_applied=bool(notes),
        patch_notes=notes,
        db_patches=db_patches,
        prerequisite_any_actions=prereq_any,
        required_actions_override=req_actions_override,
        accepted_goal_action_sets=accepted_goal_sets,
        flexible_refuel_ceiling=flexible_refuel,
        multiset_action_matching=bool(dom_rules.get("multiset_action_matching", True)),
        normalize_alphanumeric_code_spaces=bool(dom_rules.get("normalize_alphanumeric_code_spaces", False)),
        strip_confirmed_with_user_arg=bool(dom_rules.get("strip_confirmed_with_user_arg", False)),
        voice_unsuitable=voice_unsuitable,
        quarantined_broken_policy=quarantined_broken,
    )


def load_tasks(
    domain: str,
    *,
    mode: str = "fast_fixed",
    split: str = "voice-clean",
    upstream_dir: Path | None = None,
    task_ids: list[str] | None = None,
) -> list[PatchedTask]:
    """Load domain tasks in `fixed` or `upstream` mode for split `voice-clean`, `all-patched`, or `upstream-compat`.

    - `voice-clean`: Default for fast-fixed-tau-voice. Starts from upstream v2 voice subset (`retail_50`, `airline_50`,
      `telecom_50`, `banking_knowledge_97`, `intake_200`) and filters out `voice_unsuitable` and
      `quarantined_broken_policy` tasks (primarily in `banking_knowledge`).
    - `all-patched`: Includes all base tasks in the domain with patches applied.
    - `upstream-compat`: Exact upstream v2 voice subset IDs with zero filtering.
    """
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain '{domain}'. Expected one of {SUPPORTED_DOMAINS}.")
    if mode not in ("fast_fixed", "upstream"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'fixed' or 'upstream'.")
    if split not in ("voice-clean", "all-patched", "upstream-compat", "full"):
        raise ValueError(f"Unsupported split '{split}'.")

    raw_tasks = load_raw_domain_tasks(domain, upstream_dir=upstream_dir)
    by_id = {str(t["id"]): t for t in raw_tasks}
    manifest = load_patch_manifest()

    if task_ids is not None:
        ordered_raw = [by_id[str(tid)] for tid in task_ids if str(tid) in by_id]
    elif split in ("voice-clean", "upstream-compat"):
        subset_ids = load_voice_v2_subset_ids(domain, upstream_dir=upstream_dir)
        ordered_raw = [by_id[str(tid)] for tid in subset_ids if str(tid) in by_id]
    else:
        ordered_raw = list(raw_tasks)

    out: list[PatchedTask] = []
    for raw in ordered_raw:
        if mode == "fast_fixed":
            pt = _apply_fast_fixed_patches(domain, raw, manifest)
            if split == "voice-clean" and task_ids is None and (pt.voice_unsuitable or pt.quarantined_broken_policy):
                continue
            out.append(pt)
        else:
            out.append(
                PatchedTask(
                    domain=domain,
                    task_id=str(raw["id"]),
                    raw_task=raw,
                    task=copy.deepcopy(raw),
                    mode="upstream",
                    patch_applied=False,
                    multiset_action_matching=False,
                    normalize_alphanumeric_code_spaces=False,
                    strip_confirmed_with_user_arg=(domain == "intake"),
                )
            )
    return out


def _task_complexity_key(pt: PatchedTask) -> tuple[int, str]:
    """Deterministic complexity rank (action count + scenario length) for stratified tiering & LPT scheduling."""
    ec = pt.task.get("evaluation_criteria") or {}
    actions = ec.get("actions") or []
    nl = ec.get("nl_assertions") or []
    inst = json.dumps((pt.task.get("user_scenario") or {}).get("instructions") or "", sort_keys=True)
    score = len(actions) * 10 + len(nl) * 3 + len(inst) // 200
    return (score, pt.task_id)


def select_tier_tasks(
    tasks: list[PatchedTask],
    *,
    tier: str = "standard",
    limit: int | None = None,
) -> list[PatchedTask]:
    """Select a deterministic, complexity-stratified slice for `fast` (~20), `standard` (~50), or `full`.

    Always returns tasks sorted in Longest-Processing-Time-First (LPT) order so long calls start at t=0
    and do not create a tail straggler at high concurrency.
    """
    if tier not in ("smoke", "fast", "standard", "full"):
        raise ValueError(f"Unsupported tier '{tier}'. Expected smoke, fast, standard, or full.")

    ranked = sorted(tasks, key=_task_complexity_key)
    tier_caps = {
        "smoke": 5,
        "fast": 20,
        "standard": 50,
        "full": len(ranked),
    }
    target = limit if limit is not None else tier_caps[tier]
    if target >= len(ranked):
        chosen = list(ranked)
    elif target <= 0:
        chosen = []
    else:
        # Evenly spaced across complexity quantiles so fast/standard preserve domain difficulty distribution.
        step = len(ranked) / float(target)
        chosen = [ranked[min(len(ranked) - 1, int(i * step + step * 0.5))] for i in range(target)]
        # Deduplicate while preserving deterministic order if rounding collided
        seen: set[str] = set()
        deduped: list[PatchedTask] = []
        for item in chosen:
            if item.task_id not in seen:
                seen.add(item.task_id)
                deduped.append(item)
        for item in ranked:
            if len(deduped) >= target:
                break
            if item.task_id not in seen:
                seen.add(item.task_id)
                deduped.append(item)
        chosen = deduped

    # Sort Longest-Processing-Time-First for minimal wall-clock tail latency under concurrency.
    chosen.sort(key=_task_complexity_key, reverse=True)
    return chosen
