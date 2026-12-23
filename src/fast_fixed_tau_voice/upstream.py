"""Isolated loader and sparse-fetcher for pinned upstream `sierra-research/tau2-bench`.

Loads only the MIT-licensed domain toolkits, databases, policies, and task manifests without
importing upstream's heavy voice/ElevenLabs/Deepgram/LiteLLM/PyAudio stack.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path
from typing import Any

from fast_fixed_tau_voice import SUPPORTED_DOMAINS, UPSTREAM_TAU2_COMMIT

DEFAULT_CACHE_ROOT = Path(os.environ.get("FAST_FIXED_TAU_CACHE_DIR", Path.home() / ".cache" / "fast-fixed-tau-voice"))
UPSTREAM_REPO_URL = "https://github.com/sierra-research/tau2-bench.git"

_SPARSE_PATHS = [
    "LICENSE",
    "src/tau2/domains",
    "src/tau2/environment",
    "src/tau2/data_model",
    "src/tau2/knowledge",
    "src/tau2/utils",
    "src/tau2/config.py",
    "src/tau2/voice_config.py",
    "src/tau2/registry.py",
    "data/tau2/domains",
    "data/tau2/task_subsets",
    "data/tau2/multilingual/en",
    "data/tau2/benchmarks",
    "data/voice/background_noise_audio_pcm_mono_verified",
]


def resolve_upstream_dir(*, auto_fetch: bool = False) -> Path:
    """Locate a pinned `tau2-bench` checkout via env var, local cache, or sparse git clone."""
    env_override = os.environ.get("FAST_FIXED_TAU_UPSTREAM_DIR") or os.environ.get("TAU2_UPSTREAM_DIR")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if (p / "data" / "tau2" / "domains").is_dir() and (p / "src" / "tau2").is_dir():
            return p
        raise FileNotFoundError(f"FAST_FIXED_TAU_UPSTREAM_DIR does not look like a tau2-bench checkout: {p}")

    cached = DEFAULT_CACHE_ROOT / f"tau2-bench-{UPSTREAM_TAU2_COMMIT[:8]}"
    if (cached / "data" / "tau2" / "domains").is_dir() and (cached / "src" / "tau2").is_dir():
        return cached

    if not auto_fetch:
        raise FileNotFoundError(
            f"Upstream tau2-bench data not found at {cached}. "
            "Run `fast-fixed-tau-voice fetch` or set FAST_FIXED_TAU_UPSTREAM_DIR."
        )
    return fetch_upstream_tau2(target_dir=cached)


def fetch_upstream_tau2(*, target_dir: Path | None = None, commit: str = UPSTREAM_TAU2_COMMIT) -> Path:
    """Perform a minimal sparse checkout of pinned `sierra-research/tau2-bench` (~25 MB)."""
    dest = target_dir or (DEFAULT_CACHE_ROOT / f"tau2-bench-{commit[:8]}")
    if (dest / "data" / "tau2" / "domains").is_dir() and (dest / "src" / "tau2").is_dir():
        noise_dir = dest / "data" / "voice" / "background_noise_audio_pcm_mono_verified"
        if not noise_dir.is_dir() and (dest / ".git").exists():
            subprocess.run(
                ["git", "-C", str(dest), "sparse-checkout", "add", "data/voice/background_noise_audio_pcm_mono_verified"],
                check=True,
            )
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "--filter=blob:none",
            "--no-checkout",
            "--depth=1",
            UPSTREAM_REPO_URL,
            str(dest),
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "init", "--cone"], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *_SPARSE_PATHS], check=True)
    # Try pinned commit first; fall back to shallow fetch of that exact commit if HEAD moved.
    res = subprocess.run(["git", "-C", str(dest), "checkout", commit], capture_output=True, text=True)
    if res.returncode != 0:
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth=1", "origin", commit], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", commit], check=True)
    return dest


_BOOTSTRAPPED_DIR: Path | None = None


def ensure_tau2_importable(upstream_dir: Path | None = None) -> Path:
    """Make upstream `tau2.domains.*` and `tau2.environment.*` importable without `tau2.runner` or voice deps."""
    global _BOOTSTRAPPED_DIR
    root = upstream_dir or resolve_upstream_dir(auto_fetch=True)
    if _BOOTSTRAPPED_DIR == root and "tau2.environment.environment" in sys.modules:
        return root

    src_dir = str(root / "src")
    if src_dir not in sys.modules and src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    os.environ["TAU2_DATA_DIR"] = str(root / "data")
    try:
        from loguru import logger as _tau2_logger

        _tau2_logger.disable("tau2")
    except Exception:
        pass

    # Stub top-level `tau2` package so importing `tau2.domains.*` never pulls `tau2.runner` / `litellm` / `elevenlabs`.
    if "tau2" not in sys.modules:
        pkg = types.ModuleType("tau2")
        pkg.__path__ = [str(root / "src" / "tau2")]
        sys.modules["tau2"] = pkg

    # Stub optional `litellm` only if absent so pure-Python domain environments never fail on stray utility imports.
    if "litellm" not in sys.modules:
        try:
            import litellm  # noqa: F401
        except ImportError:
            fake_litellm = types.ModuleType("litellm")
            fake_litellm.completion = None
            sys.modules["litellm"] = fake_litellm

    _BOOTSTRAPPED_DIR = root
    return root


def _scrub_banking_credit_score_dollars(text: str) -> str:
    """Fix the 9 upstream banking KB docs that prefix FICO credit scores with '$' (e.g. '$720' -> '720')."""
    return re.sub(
        r"((?:credit score|fico)[^\n$]{0,40}?)\$(\d{3}\b)",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )


_TEMPLATE_CACHE: dict[str, tuple[Any, str]] = {}


def create_domain_environment(
    domain: str,
    *,
    upstream_dir: Path | None = None,
    fast_fixed_mode: bool = True,
    banking_retrieval: str = "bm25",
) -> Any:
    """Construct a fresh, isolated upstream domain Environment for `domain`."""
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain '{domain}'. Expected one of {SUPPORTED_DOMAINS}.")
    root = ensure_tau2_importable(upstream_dir)

    if domain == "retail":
        from tau2.domains.retail.environment import get_environment

        cache_key = f"retail:{root}"
        if cache_key not in _TEMPLATE_CACHE:
            tmpl = get_environment()
            _TEMPLATE_CACHE[cache_key] = (tmpl.tools.db, tmpl.policy)
        db_tmpl, pol = _TEMPLATE_CACHE[cache_key]
        return get_environment(db=db_tmpl.model_copy(deep=True), policy=pol)
    if domain == "airline":
        from tau2.domains.airline.environment import get_environment

        return get_environment()
    if domain == "telecom":
        from tau2.domains.telecom.environment import get_environment

        env = get_environment()
        if fast_fixed_mode and isinstance(env.policy, str):
            # Fix Step 3.6 workflow omission of post-APN-reset reboot (matches Step 1.3 and gold reboot_device).
            old = (
                "If MMSC URL is missing:\n"
                "  1. Ask them to reset APN settings\n"
                "  2. Have them try sending MMS again"
            )
            new = (
                "If MMSC URL is missing:\n"
                "  1. Ask them to reset APN settings and then restart their device for the reset to take effect\n"
                "  2. Have them try sending MMS again"
            )
            if old in env.policy:
                env.policy = env.policy.replace(old, new)
        return env
    if domain == "banking_knowledge":
        from tau2.domains.banking_knowledge.environment import get_environment

        env = get_environment(retrieval_variant=banking_retrieval)
        if fast_fixed_mode and hasattr(env, "tools") and env.tools is not None:
            # Scrub erroneous '$' prefixes on credit scores in loaded KB documents so voice agents don't speak dollars.
            kb = getattr(env.tools, "kb", None) or getattr(env.tools, "knowledge_base", None)
            if kb is not None and hasattr(kb, "documents"):
                docs = kb.documents
                if isinstance(docs, dict):
                    for doc in docs.values():
                        if hasattr(doc, "content") and isinstance(doc.content, str):
                            doc.content = _scrub_banking_credit_score_dollars(doc.content)
                        elif isinstance(doc, dict) and isinstance(doc.get("content"), str):
                            doc["content"] = _scrub_banking_credit_score_dollars(doc["content"])
        return env
    if domain == "intake":
        from tau2.domains.intake.environment import get_environment

        env = get_environment()
        if fast_fixed_mode and isinstance(env.policy, str):
            env.policy = (
                env.policy.rstrip()
                + "\n\nWhen collecting alphanumeric codes (such as license plates or reference codes), "
                "confirm whether there are any spaces or hyphens, and record values cleanly."
            )
        return env
    raise ValueError(f"Unhandled domain: {domain}")


def export_openai_tools(env: Any, *, requestor: str = "assistant") -> list[dict[str, Any]]:
    """Extract OpenAI function-calling tool definitions from a tau2 Environment."""
    if requestor == "user":
        if getattr(env, "user_tools", None) is None:
            return []
        try:
            tools = env.get_user_tools()
        except ValueError:
            return []
    else:
        if getattr(env, "tools", None) is None:
            return []
        try:
            tools = env.get_tools()
        except ValueError:
            return []
    if not tools:
        return []
    return [tool.openai_schema for tool in tools]


@lru_cache(maxsize=16)
def load_raw_domain_tasks(domain: str, upstream_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load raw upstream JSON task dictionaries for `domain` (base split for telecom)."""
    root = upstream_dir or resolve_upstream_dir(auto_fetch=True)
    dom_dir = root / "data" / "tau2" / "domains" / domain
    raw = json.loads((dom_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = raw["tasks"] if isinstance(raw, dict) else raw
    if domain == "telecom":
        base_ids = set(json.loads((dom_dir / "split_tasks.json").read_text(encoding="utf-8"))["base"])
        tasks = [t for t in tasks if t["id"] in base_ids]
    return tasks


@lru_cache(maxsize=16)
def load_voice_v2_subset_ids(domain: str, upstream_dir: Path | None = None) -> list[str]:
    """Load upstream frozen subset IDs (e.g. `retail_50`, `airline_50`, `telecom_50`, `banking_knowledge_97`, `intake_200`)."""
    root = upstream_dir or resolve_upstream_dir(auto_fetch=True)
    subset_map = {
        "retail": "retail_50.json",
        "airline": "airline_50.json",
        "telecom": "telecom_50.json",
        "banking_knowledge": "banking_knowledge_97.json",
        "intake": "intake_200.json",
    }
    p = root / "data" / "tau2" / "task_subsets" / subset_map[domain]
    raw = json.loads(p.read_text(encoding="utf-8"))
    return list(raw["task_ids"] if isinstance(raw, dict) else raw)


@lru_cache(maxsize=4)
def load_upstream_noise_assets(upstream_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load Sierra's 9 verified continuous & burst noise WAVs resampled to 16 kHz mono int16."""
    from fast_fixed_tau_voice.speech.audio_utils import INPUT_RATE, read_wav_pcm16, resample_pcm16

    root = upstream_dir or resolve_upstream_dir(auto_fetch=True)
    base = root / "data" / "voice" / "background_noise_audio_pcm_mono_verified"
    if not base.is_dir():
        fetch_upstream_tau2(target_dir=root)
    assets: dict[str, dict[str, Any]] = {"continuous": {}, "bursts": {}}
    for sub in ("continuous", "bursts"):
        sub_dir = base / sub
        if not sub_dir.is_dir():
            continue
        for wav_path in sorted(sub_dir.glob("*.wav")):
            pcm, sr = read_wav_pcm16(wav_path)
            assets[sub][wav_path.name] = resample_pcm16(pcm, sr, INPUT_RATE)
    return assets
