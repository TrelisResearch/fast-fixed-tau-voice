"""Command-line interface for fast-fixed-tau-voice."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from fast_fixed_tau_voice import SUPPORTED_DOMAINS, UPSTREAM_TAU2_COMMIT, __version__
from fast_fixed_tau_voice.patches.patch_engine import (
    BENCHMARK_SUITES,
    load_patch_manifest,
    load_tasks,
    select_tier_tasks,
)
from fast_fixed_tau_voice.runner.engine import (
    DOMAIN_DEFAULT_MAX_CALL_S,
    CallLimits,
    RunConfig,
    hold_benchmark,
    resolve_agent_preset,
)
from fast_fixed_tau_voice.scoring.compare import compare_runs, summarize_scores
from fast_fixed_tau_voice.scoring.evaluator import evaluate_calls_batch, replay_gold_db_hash
from fast_fixed_tau_voice.simulator.llm_client import ChatLLMClient
from fast_fixed_tau_voice.speech.audio_effects import PRESET_REGULAR, SUPPORTED_PRESETS
from fast_fixed_tau_voice.speech.local_speech import LocalSpeechBackend, run_local_speech_server
from fast_fixed_tau_voice.speech.trelis_speech import MockSpeechBackend, SpeechBackend, TrelisSpeechBackend
from fast_fixed_tau_voice.upstream import fetch_upstream_tau2, resolve_upstream_dir

console = Console()


def _make_speech_backend(args: argparse.Namespace) -> SpeechBackend:
    backend = getattr(args, "speech_backend", "trelis")
    # Speech backend always synthesizes clean 16 kHz PCM into disk cache;
    # CallAudioChannel applies telephony/noise effects in real time per call preset.
    if backend == "trelis":
        return TrelisSpeechBackend(
            tts_model=getattr(args, "tts_model", "streaming-text-to-speech-1"),
            asr_model=getattr(args, "asr_model", "streaming-transcription-1"),
            voice=getattr(args, "caller_voice", None),
            channel="clean-16k",
        )
    if backend == "local":
        return LocalSpeechBackend(
            base_url=getattr(args, "local_speech_url", None),
            channel="clean-16k",
        )
    if backend == "mock":
        return MockSpeechBackend()
    raise ValueError(f"Unknown speech backend: {backend}")


def _cmd_fetch(args: argparse.Namespace) -> int:
    dest = fetch_upstream_tau2(target_dir=Path(args.dir).expanduser() if args.dir else None)
    console.print(f"[green]Fetched pinned tau2-bench ({UPSTREAM_TAU2_COMMIT[:10]}) into:[/green] {dest}")
    return 0


def _cmd_audit_check(args: argparse.Namespace) -> int:
    """Verify deterministic gold-trajectory replay across all requested domains (0 errors in fixed mode)."""
    domains = list(SUPPORTED_DOMAINS) if args.domain == "all" else [args.domain]
    upstream_dir = resolve_upstream_dir(auto_fetch=True)
    manifest = load_patch_manifest()

    table = Table(title=f"fast-fixed-tau-voice Audit Replay Check (patches v{manifest.schema_version})")
    table.add_column("Domain")
    table.add_column("Split")
    table.add_column("Tasks", justify="right")
    table.add_column("Patched", justify="right")
    table.add_column("Fast-Fixed Gold Errors", justify="right")
    table.add_column("Upstream Gold Errors", justify="right")

    total_fast_fixed_errs = 0
    for dom in domains:
        fast_fixed_tasks = load_tasks(dom, mode="fast_fixed", split=args.split, upstream_dir=upstream_dir)
        up_tasks = load_tasks(dom, mode="upstream", split=args.split, upstream_dir=upstream_dir)
        f_errs = 0
        for pt in fast_fixed_tasks:
            try:
                replay_gold_db_hash(pt, upstream_dir=upstream_dir, swallow_errors=False)
            except Exception as exc:
                f_errs += 1
                console.print(f"[red]FAST-FIXED GOLD FAIL {dom}:{pt.task_id}:[/red] {exc}")
        u_errs = 0
        for pt in up_tasks:
            _, errs, _ = replay_gold_db_hash(pt, upstream_dir=upstream_dir, swallow_errors=True)
            if errs:
                u_errs += 1
        total_fast_fixed_errs += f_errs
        patched_n = sum(1 for t in fast_fixed_tasks if t.patch_applied)
        table.add_row(dom, args.split, str(len(fast_fixed_tasks)), str(patched_n), str(f_errs), str(u_errs))

    console.print(table)
    return 0 if total_fast_fixed_errs == 0 else 1


def _resolve_target_domains(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Return list of (domain, split) pairs from --domain or --suite (defaults to voice-v2)."""
    if getattr(args, "domain", None):
        return [(args.domain, getattr(args, "split", None) or "v2-subset")]
    suite = getattr(args, "suite", None) or "voice-v2"
    if suite not in BENCHMARK_SUITES:
        raise ValueError(f"Unsupported suite '{suite}'. Expected one of {tuple(BENCHMARK_SUITES)}.")
    explicit_split = getattr(args, "split", None)
    return [(dom, explicit_split or default_split) for dom, default_split in BENCHMARK_SUITES[suite]]


async def _run_hold_single_domain(
    args: argparse.Namespace,
    *,
    domain: str,
    split: str,
    out_dir: Path,
    trial_index: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    upstream_dir = resolve_upstream_dir(auto_fetch=True)
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    all_tasks = load_tasks(
        domain,
        mode=args.mode,
        split=split,
        upstream_dir=upstream_dir,
        task_ids=task_ids,
        include_quarantined=bool(getattr(args, "include_quarantined", False)),
    )
    selected = select_tier_tasks(all_tasks, tier="full", limit=args.limit)
    ep, opener = resolve_agent_preset(
        args.agent,
        concurrency=args.concurrency,
        voice=args.agent_voice,
        ws_url=args.agent_url,
    )
    speech = _make_speech_backend(args)
    max_call_s = args.max_call_s if args.max_call_s is not None else DOMAIN_DEFAULT_MAX_CALL_S.get(domain, 420.0)
    limits = CallLimits(
        max_call_s=max_call_s,
        max_turns=args.max_turns,
        clock_mode=args.clock,
    )
    out_dir = out_dir.expanduser().resolve()
    preset = getattr(args, "preset", PRESET_REGULAR)
    cfg = RunConfig(
        domain=domain,
        out_dir=out_dir,
        agent_endpoint=ep,
        agent_opener=opener,
        caller_model=args.caller_model,
        speech_backend=speech,
        limits=limits,
        upstream_dir=upstream_dir,
        save_audio=not args.no_audio,
        preset=preset,
        trial_index=trial_index,
        caller_voice=getattr(args, "caller_voice", None),
        channel_override=getattr(args, "channel", None),
    )

    t0 = time.monotonic()
    completed = 0

    def _on_progress(tid: str, status: str, rec: dict[str, Any]) -> None:
        nonlocal completed
        completed += 1
        console.print(
            f"[{completed}/{len(selected)}] {domain}:{tid} ({status}) "
            f"turns={rec.get('turn_count')} wall={rec.get('wall_s')}s stop={rec.get('stop_reason')}"
        )

    caller_llm = ChatLLMClient(args.caller_model)
    try:
        records = await hold_benchmark(selected, cfg, caller_llm=caller_llm, progress_cb=_on_progress)
        meta = {
            "version": __version__,
            "upstream_commit": UPSTREAM_TAU2_COMMIT,
            "patch_manifest_sha256": load_patch_manifest().sha256,
            "domain": domain,
            "suite": getattr(args, "suite", None),
            "preset": preset,
            "trial_index": trial_index,
            "mode": args.mode,
            "split": split,
            "tasks_count": len(selected),
            "agent": ep.name,
            "agent_label": ep.label,
            "concurrency": ep.concurrency,
            "caller_model": args.caller_model,
            "caller_usage": {
                "calls": caller_llm.usage_totals.calls,
                "input_tokens": caller_llm.usage_totals.input_tokens,
                "cached_tokens": caller_llm.usage_totals.cached_tokens,
                "output_tokens": caller_llm.usage_totals.output_tokens,
            },
            "speech_stats": speech.stats(),
            "wall_s": round(time.monotonic() - t0, 2),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return records, meta
    finally:
        await speech.aclose()
        await caller_llm.aclose()


async def _run_hold(args: argparse.Namespace) -> list[Path]:
    targets = _resolve_target_domains(args)
    trials = max(1, int(getattr(args, "trials", 1) or 1))
    base_out = Path(args.out).expanduser().resolve()
    run_dirs: list[Path] = []
    for trial_idx in range(trials):
        trial_root = base_out if trials == 1 else (base_out / f"trial_{trial_idx}")
        if len(targets) == 1:
            dom, spl = targets[0]
            await _run_hold_single_domain(args, domain=dom, split=spl, out_dir=trial_root, trial_index=trial_idx)
            run_dirs.append(trial_root)
        else:
            for dom, spl in targets:
                sub_dir = trial_root / dom
                console.print(f"[bold cyan]=== Holding {dom} ({spl}, preset={args.preset}, trial={trial_idx}) -> {sub_dir} ===[/bold cyan]")
                await _run_hold_single_domain(args, domain=dom, split=spl, out_dir=sub_dir, trial_index=trial_idx)
                run_dirs.append(sub_dir)
    return run_dirs


async def _run_mark(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir).expanduser().resolve()
    calls_path = run_dir / "calls.jsonl"
    if not calls_path.is_file():
        raise FileNotFoundError(f"No calls.jsonl found in {run_dir}")
    call_records = [
        json.loads(line)
        for line in calls_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not call_records:
        raise RuntimeError(f"No call records in {calls_path}")

    domain = args.domain or str(call_records[0]["domain"])
    agent_label = str(call_records[0].get("agent_label") or call_records[0].get("agent") or "")
    upstream_dir = resolve_upstream_dir(auto_fetch=True)
    tids = [str(r["task_id"]) for r in call_records]

    judge_client = ChatLLMClient(args.judge_model) if args.judge_model and args.judge_model != "none" else None
    try:
        modes = ["fast_fixed", "upstream"] if args.compat == "both" else [args.compat]
        results_by_mode: dict[str, Any] = {}
        raw_scores: dict[str, list[Any]] = {}

        for m in modes:
            tasks = load_tasks(domain, mode=m, split="upstream-compat", upstream_dir=upstream_dir, task_ids=tids)
            tasks_by_id = {t.task_id: t for t in tasks}
            scores = await evaluate_calls_batch(
                tasks_by_id,
                call_records,
                upstream_dir=upstream_dir,
                judge_client=judge_client,
                judge_reasoning_effort=args.judge_reasoning,
                judge_concurrency=args.judge_workers,
                agent_model_label=agent_label,
            )
            raw_scores[m] = scores
            summary = summarize_scores(scores)
            results_by_mode[m] = summary
            out_suffix = f"_{args.tag}" if getattr(args, "tag", None) else ""
            out_file = run_dir / f"scores_{m}{out_suffix}.jsonl"
            out_file.write_text(
                "".join(json.dumps(s.to_dict(), ensure_ascii=False) + "\n" for s in scores),
                encoding="utf-8",
            )

        all_lats = [
            float(ms)
            for r in call_records
            for ms in (r.get("response_latencies_ms") or [])
            if isinstance(ms, (int, float))
        ]
        all_lats.sort()
        self_judge_flagged = any(
            bool((s.judge_provenance or {}).get("self_judging_warning"))
            for s in raw_scores.get("fast_fixed", [])
        )
        if self_judge_flagged:
            console.print(
                f"[yellow]WARNING: Judge '{args.judge_model}' shares a model family with agent '{agent_label}'. "
                "Cross-check published leaderboards with an independent out-of-family judge (--tag).[/yellow]"
            )

        report: dict[str, Any] = {
            "domain": domain,
            "agent": agent_label,
            "judge_model": args.judge_model,
            "judge_reasoning": args.judge_reasoning,
            "self_judging_warning": self_judge_flagged,
            "median_response_ms": round(all_lats[len(all_lats) // 2], 1) if all_lats else None,
            "p90_response_ms": round(all_lats[int(0.9 * (len(all_lats) - 1))], 1) if all_lats else None,
            "summaries": results_by_mode,
        }
        if "fast_fixed" in raw_scores and "upstream" in raw_scores:
            report["comparison"] = compare_runs(raw_scores["fast_fixed"], raw_scores["upstream"])

        if judge_client is not None:
            report["judge_usage"] = {
                "calls": judge_client.usage_totals.calls,
                "input_tokens": judge_client.usage_totals.input_tokens,
                "cached_tokens": judge_client.usage_totals.cached_tokens,
                "output_tokens": judge_client.usage_totals.output_tokens,
            }
        summary_name = f"score_summary_{args.tag}.json" if getattr(args, "tag", None) else "score_summary.json"
        (run_dir / summary_name).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        console.print_json(json.dumps(report, indent=2))
        return report
    finally:
        if judge_client is not None:
            await judge_client.aclose()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fast-fixed-tau-voice",
        description="Fast, high-concurrency, ElevenLabs-free voice benchmark and zero-loophole scorer for tau2-bench.",
    )
    p.add_argument("--version", action="version", version=f"fast-fixed-tau-voice {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fetch", help="Sparse-checkout pinned upstream tau2-bench data (~25 MB).")
    pf.add_argument("--dir", default=None, help="Optional destination directory.")

    pa = sub.add_parser("audit-check", help="Deterministically replay gold trajectories across domains.")
    pa.add_argument("--domain", default="all", choices=["all", *SUPPORTED_DOMAINS])
    pa.add_argument(
        "--split",
        default="v2-subset",
        choices=["v2-subset", "full", "upstream-compat", "voice-clean", "all-patched"],
    )

    def _add_hold_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--suite",
            default="voice-v2",
            choices=list(BENCHMARK_SUITES),
            help="Sierra benchmark suite: voice-v2 (150: retail/airline/telecom 50 each), voice-v1 (278), banking (57 clean / 97 total), entity (200).",
        )
        sp.add_argument("--domain", default=None, choices=list(SUPPORTED_DOMAINS), help="Run a single domain instead of a full suite.")
        sp.add_argument(
            "--agent",
            required=True,
            help="cascade | gemini-live | gemini-live-duplex | gpt-live | gpt-live-terra | gpt-live-astra | fish-realtime | phonic | rime-prism | mock-*",
        )
        sp.add_argument("--out", required=True, help="Output directory for calls.jsonl, WAVs, and score summaries.")
        sp.add_argument("--limit", type=int, default=None, help="Optional stratified pilot cap per domain (omit to run the full suite).")
        sp.add_argument("--tasks", default=None, help="Comma-separated explicit task IDs.")
        sp.add_argument(
            "--split",
            default=None,
            choices=["v2-subset", "full", "upstream-compat", "voice-clean", "all-patched"],
            help="Override task split (defaults to suite definition).",
        )
        sp.add_argument(
            "--include-quarantined",
            action="store_true",
            help="Include the 40 voice-unsuitable / broken-policy banking_knowledge tasks.",
        )
        sp.add_argument("--mode", default="fast_fixed", choices=["fast_fixed", "upstream"])
        sp.add_argument("--concurrency", type=int, default=None, help="Concurrent live calls (defaults: 36 Gemini/GPT, 24 Duplex, 16 Cascade).")
        sp.add_argument("--caller-model", default="trelis:fast-chat", help="Caller LLM spec (trelis:fast-chat, openrouter:..., openai:..., gemini:..., local:...).")
        sp.add_argument("--speech-backend", default="trelis", choices=["trelis", "local", "mock"])
        sp.add_argument("--local-speech-url", default=None, help="OpenAI-compatible local speech server URL.")
        sp.add_argument("--tts-model", default="streaming-text-to-speech-1")
        sp.add_argument("--asr-model", default="streaming-transcription-1")
        sp.add_argument("--caller-voice", default=None)
        sp.add_argument("--agent-voice", default=None)
        sp.add_argument("--agent-url", default=None)
        sp.add_argument(
            "--preset",
            default=PRESET_REGULAR,
            choices=list(SUPPORTED_PRESETS),
            help="Acoustic/persona preset: regular (default: 8 kHz mu-law telephony + Sierra background/burst noise + 1%% frame drops + muffling + multi-accent voices + side speech/backchannels) or control (clean 16 kHz).",
        )
        sp.add_argument("--trials", type=int, default=1, help="Number of trials per task for pass^k reliability (default: 1).")
        sp.add_argument("--channel", default=None, choices=["clean-16k", "telephony-8k"], help="Optional low-level channel override.")
        sp.add_argument("--max-call-s", type=float, default=None, help="Per-call cap in seconds (defaults: 420s retail/airline/telecom/banking, 300s intake).")
        sp.add_argument("--max-turns", type=int, default=24)
        sp.add_argument("--clock", default="realtime", choices=["realtime", "fast"])
        sp.add_argument("--no-audio", action="store_true", help="Skip saving stereo WAV recordings.")

    ph = sub.add_parser("hold", help="Hold live voice calls and save calls.jsonl + dual-channel WAVs.")
    _add_hold_args(ph)

    pm = sub.add_parser("mark", help="Score saved calls in fixed mode, upstream-compat mode, or both.")
    pm.add_argument("run_dir", help="Folder containing calls.jsonl.")
    pm.add_argument("--domain", default=None, choices=list(SUPPORTED_DOMAINS))
    pm.add_argument("--compat", default="both", choices=["fast_fixed", "upstream", "both"])
    pm.add_argument("--judge-model", default="trelis:fast-chat", help="Judge LLM spec (or 'none' for deterministic-only).")
    pm.add_argument("--judge-reasoning", default="high", choices=["low", "medium", "high"])
    pm.add_argument("--judge-workers", type=int, default=32)
    pm.add_argument("--tag", default=None, help="Optional output suffix (e.g. --tag neon) for cross-family dual-judging.")

    pr = sub.add_parser("run", help="Hold calls AND immediately mark in both fixed and upstream-compat modes.")
    _add_hold_args(pr)
    pr.add_argument("--compat", default="both", choices=["fast_fixed", "upstream", "both"])
    pr.add_argument("--judge-model", default="trelis:fast-chat")
    pr.add_argument("--judge-reasoning", default="high", choices=["low", "medium", "high"])
    pr.add_argument("--judge-workers", type=int, default=32)

    pl = sub.add_parser("local-server", help="Start local Apache-2.0 GPU FastAPI server for Trelis TTS & ASR.")
    pl.add_argument("--host", default="127.0.0.1")
    pl.add_argument("--port", type=int, default=8100)
    pl.add_argument("--tts-model", default="Trelis/streaming-text-to-speech-1")
    pl.add_argument("--asr-model", default="Trelis/streaming-transcription-1")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        return _cmd_fetch(args)
    if args.cmd == "audit-check":
        return _cmd_audit_check(args)
    if args.cmd == "hold":
        asyncio.run(_run_hold(args))
        return 0
    if args.cmd == "mark":
        asyncio.run(_run_mark(args))
        return 0
    if args.cmd == "run":
        run_dirs = asyncio.run(_run_hold(args))
        for rd in run_dirs:
            args.run_dir = str(rd)
            args.domain = None
            asyncio.run(_run_mark(args))
        return 0
    if args.cmd == "local-server":
        run_local_speech_server(
            host=args.host,
            port=args.port,
            tts_model=args.tts_model,
            asr_model=args.asr_model,
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
