# Fast Fixed TauBench (`fast-fixed-tau-voice`)

Fast, high-concurrency, ElevenLabs-free voice benchmark runner and zero-loophole scorer for Sierra's `tau2-bench` (v2.0, commit `9daa383b`, covering all 5 domains: `retail`, `airline`, `telecom`, `banking_knowledge`, and `intake`).

Built by Trelis Research under the Apache-2.0 license, with transparent MIT attribution to `sierra-research/tau2-bench` (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Why `fast-fixed-tau-voice`?

Running upstream `tau2-bench` in voice mode is slow, throttled by hardcoded ElevenLabs TTS concurrency, and distorted by severe scoring loopholes we verified deterministically across all 575 upstream tasks:

| Domain | Upstream `tau2-bench` v2.0 Bug | What `fast-fixed-tau-voice` Fixes |
| --- | --- | --- |
| **Airline** (`50` tasks) | `evaluator.py:261` drops `nl_assertions` on all 50 tasks (`reward_basis` omits `NL_ASSERTION`). **A do-nothing agent scores 46.0% (`23/50`).** Plus broken gold math/dates on tasks `7, 33, 37, 38, 39, 44`. | Activates `NL_ASSERTION` + required transfer checks (do-nothing drops to **0.0%**), fixes `$1,628 -> $708` on Task `7`, disambiguates Tasks `33, 37, 38, 39, 44`. |
| **Retail** (`114` / `50` tasks) | `evaluator_env.py:112` swallows gold replay exceptions: **Tasks `64` and `105` throw during gold replay** (both in `retail_50`!), `6` tasks pass with zero work (do-nothing scores **5.3%+**), and `3` tasks (`30, 31, 32`) never grade their tracking number. | Fail-loud gold replay (**0 errors across all 575 tasks**), fixes Tasks `64` and `105`, closes all 6 vacuous tasks (`10, 12, 25, 50, 57, 65`), activates tracking-number checks (`30, 31, 32`), adds multi-valid goal DB matching (`38, 64, 91`). |
| **Telecom** (`114` / `50` tasks) | All `lock_sim_card_pin` tasks (`9/50` in `telecom_50`, `18/114` base) check only `no_service` (already true at t=0) + `transfer_to_human_agents` with empty args: **an instant Turn-1 transfer scores 18.0%.** `data_usage_exceeded` (`20/50`) ambiguously says "willing to refuel 2.0 GB" while strictly requiring `== 2.0`. Workflow Step 3.6 omits post-APN reboot. | Blocks Turn-1 transfers via diagnostic prerequisite + NL assertions (**0.0%** for Turn-1 transfer), clarifies and accepts flexible refuel ceiling `<= 2.0 GB` when excellent speed is restored, patches Step 3.6 reboot guidance. |
| **Banking Knowledge** (`97` tasks) | `evaluator_action.py:33-38` checks `any(match)` without consuming matched calls (1 transfer passes 3x on `task_032` and 8x on `task_034`). `21` tasks force dictating 10-16 char random hex IDs aloud. `9` KB docs prefix FICO credit scores with `$`. | Multiset (call-consuming) `ActionEvaluator`, scrubs `$` credit-score prefixes, patches missing verification fields (`task_010, 036, 058, 062, 098`), separates `--split voice-clean` from hex-dictation & policy-broken tasks (while keeping `--split upstream-compat` for exact upstream comparison). |
| **Intake** (`200` tasks) | Cleanest domain; only needs `confirmed_with_user` stripping on gold replay and whitespace-tolerant code matching (`"L8T 4B0G"` == `"L8T4B0G"`). | Strips `confirmed_with_user`, normalizes alphanumeric code whitespace/hyphens in DB hashing, adds spoken-space policy note. |

Every fix lives transparently in [src/fast_fixed_tau_voice/patches/patches.json](src/fast_fixed_tau_voice/patches/patches.json). Running `fast-fixed-tau-voice mark <run_dir> --compat both` scores the **exact same saved calls** under both `fast_fixed` and raw `upstream` scoring side-by-side.

## Quickstart (One Key: `TRELIS_API_KEY`)

```bash
git clone https://github.com/TrelisResearch/fast-fixed-tau-voice.git
cd fast-fixed-tau-voice
uv sync

# 1. Fetch pinned upstream tau2-bench data (~25 MB sparse clone)
uv run fast-fixed-tau-voice fetch

# 2. Verify zero gold-replay errors across all 5 domains
uv run fast-fixed-tau-voice audit-check

# 3. Run a fast 20-task benchmark (~2-3 minutes at C=20) with one API key
export TRELIS_API_KEY="tk_live_..."
export GEMINI_API_KEY="..."   # or OPENAI_API_KEY for gpt-live-*

uv run fast-fixed-tau-voice run \
  --domain retail \
  --agent gemini-live \
  --tier fast \
  --concurrency 20 \
  --caller-model trelis:fast-chat \
  --judge-model trelis:fast-chat \
  --out runs/retail_gemini_live
```

## Bring Your Own LLM (OpenRouter / OpenAI / Gemini / Local vLLM)

You can swap the caller simulator and NL-assertion judge independently via `--caller-model` and `--judge-model`:

- **Single-key Trelis API (default):** `trelis:fast-chat` (`TRELIS_API_KEY`, supports `reasoning_effort=low` for caller and `high` for judge).
- **OpenRouter:** `openrouter:deepseek/deepseek-v3.2` or `openrouter:openai/gpt-4.1-mini` (`OPENROUTER_API_KEY`).
- **OpenAI Direct:** `openai:gpt-6-luna` / `openai:gpt-6.1-terra` (`OPENAI_API_KEY`).
- **Google Gemini Direct:** `gemini:gemini-2.5-flash` / `gemini:gemini-4-neon` (`GEMINI_API_KEY`).
- **Local vLLM / Ollama:** `local:Qwen/Qwen3-30B-A3B@http://127.0.0.1:8000/v1`.

## Running 100% Locally with Apache-2.0 Trelis Speech Weights

To run without any hosted speech API, host Trelis's Apache-2.0 English TTS and ASR models (`Trelis/streaming-text-to-speech-1-en` and `Trelis/streaming-transcription-1`) on your own GPU (or point at any OpenAI-compatible `/v1/audio/speech` + `/v1/audio/transcriptions` server):

```bash
uv sync --extra local

# Terminal 1: launch local Apache-2.0 GPU speech server
uv run fast-fixed-tau-voice local-server --port 8100

# Terminal 2: run fast-fixed-tau-voice against your local speech + local LLM servers
uv run fast-fixed-tau-voice run \
  --domain airline \
  --agent cascade \
  --tier fast \
  --speech-backend local \
  --local-speech-url http://127.0.0.1:8100 \
  --caller-model local:your-model@http://127.0.0.1:8000/v1 \
  --judge-model local:your-model@http://127.0.0.1:8000/v1 \
  --out runs/airline_local
```

## Supported Voice Agent Adapters

| `--agent` | Endpoint | Default Concurrency |
| --- | --- | --- |
| `cascade` | `WS wss://api.trelis.com/v1/duplex/speech?model=cascade` | `5` |
| `gemini-live` | `gemini-live-1` (Live Interactions API) | `20` |
| `gemini-live-duplex` | `gemini-live-duplex-1` (staggered 1.35 s opens for Google's 50/min cap) | `8` |
| `gpt-live` / `gpt-live-luna` | `gpt-live-1.2` + `gpt-6-luna` reasoner | `20` |
| `gpt-live-terra` | `gpt-live-1.2` + `gpt-6.1-terra` reasoner | `20` |
| `gpt-live-astra` | `gpt-live-1.2` + `gpt-6.3-astra` reasoner | `20` |
| `mock-do-nothing` / `mock-turn1-transfer` | In-memory deterministic mocks for CI and loophole checks | `16` |

## Speed Tiers and Reproducibility

- `--tier fast`: 20 complexity-stratified tasks per domain (~2-3 min wall clock at `C=20`).
- `--tier standard`: 50 tasks matching upstream's v2 voice subset size (~4-5 min at `C=20`).
- `--tier full`: every task in the chosen split (`--split voice-clean`, `all-patched`, or `upstream-compat`).
- Tasks are scheduled Longest-Processing-Time-First (LPT), Turn-1 caller TTS is pre-synthesized before opening billed agent WebSockets and cached by content SHA-256, callers only hear blind ASR of the agent's audio, and all completed calls stream to `calls.jsonl` with full resume support plus dual-channel stereo WAVs (`L=caller, R=agent`).

## Provenance Note

Deterministic DB state, multiset action, environment assertion, prerequisite diagnostic, and voice-normalized `communicate_info` checks are exact code checks. `NL_ASSERTION` checks use a pinned binary LLM judge (`provenance: "model_mediated_judge"`, `human_gold: false`) and warn automatically if the judge shares a model family with the evaluated agent.

## Future Reproducibility Roadmap (API Model Pinning)

Intended optimal solution for long-term benchmark reproducibility: expose immutable, version-pinned model identifiers on the API side (for caller LLM, judge LLM, TTS, ASR, and voice-agent snapshots) so historical runs remain reproducible without silent upstream weight, voice, or prompt drift. Until dated/immutable API snapshots are available, `run_meta.json` records the upstream `tau2-bench` commit SHA, `patches.json` SHA-256, judge prompt SHA-256, and resolved model IDs returned by each endpoint.
