# Fast Fixed TauBench (`fast-fixed-tau-voice`)

Fast, high-concurrency, ElevenLabs-free voice benchmark runner and zero-loophole scorer for Sierra's `tau2-bench` (v2.0, commit `9daa383b`, covering all 5 domains: `retail`, `airline`, `telecom`, `banking_knowledge`, and `intake`).

Built by Trelis Research under the Apache-2.0 license, with transparent MIT attribution to `sierra-research/tau2-bench` (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Why `fast-fixed-tau-voice`?

Running upstream `tau2-bench` in voice mode is slow, throttled by ElevenLabs concurrency caps (typically 3 to 10 simultaneous requests and roughly `$35` to `$60+` just for the ElevenLabs + GPT-4.1 caller/judge harness over 1.5 to 4+ hours), and distorted by severe scoring loopholes we verified deterministically across all 575 upstream tasks:

| Domain | Upstream `tau2-bench` v2.0 Bug | What `fast-fixed-tau-voice` Fixes |
| --- | --- | --- |
| **Airline** (`50` tasks) | `evaluator.py:261` drops `nl_assertions` on all 50 tasks (`reward_basis` omits `NL_ASSERTION`). **A do-nothing agent scores 46.0% (`23/50`).** Plus broken gold math/dates and multi-valid-path ambiguities on tasks `7, 19, 29, 33, 37, 38, 39, 44`. | Activates `NL_ASSERTION` + required transfer checks (do-nothing drops to **0.0%**), fixes `$1,628 -> $708` on Task `7`, disambiguates Tasks `19, 29, 33, 37, 38, 39, 44`. |
| **Retail** (`114` / `50` tasks) | `evaluator_env.py:112` swallows gold replay exceptions: **Tasks `64` and `105` throw during gold replay** (both in `retail_50`), `6` tasks pass with zero work (do-nothing scores **5.3%+**), and `3` tasks (`30, 31, 32`) never grade their tracking number. | Fail-loud gold replay (**0 errors across all 575 tasks**), fixes Tasks `64` and `105`, closes all 6 vacuous tasks (`10, 12, 25, 50, 57, 65`), activates tracking-number checks (`30, 31, 32`), adds multi-valid goal DB matching (`38, 64, 91`). |
| **Telecom** (`114` / `50` tasks) | All `lock_sim_card_pin` tasks (`9/50` in `telecom_50`, `18/114` base) check only `no_service` (already true at t=0) + `transfer_to_human_agents` with empty args: **an instant Turn-1 transfer scores 18.0%.** `data_usage_exceeded` (`20/50`) ambiguously says "willing to refuel 2.0 GB" while strictly requiring `== 2.0`. Workflow Step 3.6 omits post-APN reboot. | Blocks Turn-1 transfers via diagnostic prerequisite + NL assertions (**0.0%** for Turn-1 transfer), clarifies and accepts flexible refuel ceiling `<= 2.0 GB` when excellent speed is restored, patches Step 3.6 reboot guidance. |
| **Banking Knowledge** (`97` tasks) | `evaluator_action.py:33-38` checks `any(match)` without consuming matched calls (1 transfer passes 3x on `task_032` and 8x on `task_034`). `21` tasks force dictating 10-16 char random hex IDs aloud; `19` have broken policies. `9` KB docs prefix FICO credit scores with `$`. | Multiset (call-consuming) `ActionEvaluator`, scrubs `$` credit-score prefixes, patches all remaining severe tasks (`task_008` through `task_102`, including multi-valid goal states on `task_056, 063, 071`), excludes the 40 quarantined hex-dictation / broken-policy tasks by default (`--include-quarantined` includes all 97). |
| **Intake** (`200` tasks) | Cleanest domain; only needs `confirmed_with_user` stripping on gold replay and whitespace-tolerant code matching (`"L8T 4B0G"` == `"L8T4B0G"`). | Strips `confirmed_with_user`, normalizes alphanumeric code whitespace/hyphens in DB hashing, adds spoken-space policy note. |

Every fix lives transparently in [src/fast_fixed_tau_voice/patches/patches.json](src/fast_fixed_tau_voice/patches/patches.json). Running `fast-fixed-tau-voice mark <run_dir> --compat both` scores the **exact same saved calls** under both `fast_fixed` and raw `upstream` scoring side-by-side.

## What Runs in Each Slot (Full Transparency and Zero Data Retention)

With a single `TRELIS_API_KEY`, `api.trelis.com` powers the entire caller and judging harness at roughly **`$1.50` total for all 150 tasks** (around `$0.01/call` for the harness, or `< $10` total even including evaluating Trelis Cascade) in **15 to 30 minutes** at `C=24-36`:

- **Caller LLM (`--caller-model`):** defaults to `trelis:fast-chat` (**DeepSeek V4.1 Flash**, `reasoning_effort=low`), hosted through **`api.trelis.com` with Zero Data Retention (ZDR)** (prompts, transcripts, audio, and tool outputs are never logged or retained, unlike non-ZDR consumer endpoints).
- **Caller TTS (`--speech-backend trelis`):** defaults to `streaming-text-to-speech-1` (Apache-2.0 weights at `Trelis/streaming-text-to-speech-1`), rotating across 10 voices / 7 English accents (`US`, `UK`, `IE`, `AU`, `CA`, `IN`, `ZA`) with Turn-1 SHA-256 disk caching.
- **Blind Caller Hearing (`--speech-backend trelis`):** defaults to `streaming-transcription-1` (Apache-2.0 weights at `Trelis/streaming-transcription-1`). The caller simulator never reads the agent's text channel.
- **NL-Assertion Judge (`--judge-model`):** defaults to `trelis:fast-chat` (**DeepSeek V4.1 Flash**, `reasoning_effort=high`, ZDR). Cross-family verification against `gemini:gemini-4-neon` across all **1,200 live calls** below achieved **`99.08%` exact agreement (`1,189/1,200`, Cohen's kappa = `0.972`)** with zero ranking changes and zero empty outputs.

## Benchmark Results (`--suite voice-v2`, 150 Tasks, 1,200 Live Calls)

All 1,200 calls ran with a `420 s` per-call cap, blind `streaming-transcription-1` caller hearing, `streaming-text-to-speech-1` caller audio, `trelis:fast-chat` (DeepSeek V4.1 Flash) caller and primary judge, `gemini:gemini-4-neon` independent cross-check judge, **`0/1,200` simulator faults**, and **`0` gold replay errors**.

### 1. Default `--preset regular` (8 kHz G.711 mu-law Noisy Telephony, 600 Calls)

Matches Sierra's `regular` noisy telephony preset: 8 kHz G.711 mu-law bandpass (`300-3400 Hz`), Sierra's 9 verified continuous and burst noise WAVs (`15 dB +/- 3 dB` drift), `1%` Gilbert-Elliott frame drops, `20%` dynamic muffling, 10-voice / 7-accent rotation, overlaid non-directed side speech and listening backchannels, and caller verbosity personas (`terse`, `regular`, `verbose`).

| Voice Agent (Config) | `fast_fixed` (`150` tasks) | 95% Wilson CI | `gemini-4-neon` Cross-Judge | `upstream` Ref (`150`) | Retail (`50`) | Airline (`50`) | Telecom (`50`) | Median Latency | Mean Cost / Call |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini Live Duplex 1** (`medium`) | **86.0%** (`129/150`) | `[79.5%, 90.7%]` | `86.7%` (`130/150`) | `92.0%` | `88.0%` | `84.0%` | `86.0%` | `1,172 ms` | `$0.42` |
| **Gemini Live 1** (`low`) | **79.3%** (`119/150`) | `[72.2%, 85.0%]` | `79.3%` (`119/150`) | `86.0%` | `84.0%` | `70.0%` | `84.0%` | `950 ms` | `$0.26` |
| **GPT-Live 1.2 (Terra)** (`low`) | **71.3%** (`107/150`) | `[63.6%, 78.0%]` | `72.7%` (`109/150`) | `78.7%` | `74.0%` | `62.0%` | `78.0%` | `1,862 ms` | `$0.18` |
| **Trelis Cascade** (`cascade`) | **70.7%** (`106/150`) | `[62.9%, 77.4%]` | `69.3%` (`104/150`) | `78.7%` | `54.0%` | `76.0%` | `82.0%` | **`925 ms`** | **`$0.05`** |

Note: Under `--preset regular`, `Gemini Live 1` scores `86.0%` on the unmodified `upstream` scorer (within `2.0 pp` of Google's published `88.0%` headline, well inside the `+/- 5.5 pp` 95% CI), validating acoustic parity with Sierra's noisy telephony suite. Every model drops consistently by `5.3` to `8.0 pp` from `upstream` to `fast_fixed` as loopholes are closed.

### 2. Clean `--preset control` (16 kHz Clean Audio, 600 Calls)

Isolates reasoning and tool-calling quality from 8 kHz telephony noise and background talkers:

| Voice Agent (Config) | `fast_fixed` (`150` tasks) | 95% Wilson CI | `gemini-4-neon` Cross-Judge | `upstream` Ref (`150`) | Retail (`50`) | Airline (`50`) | Telecom (`50`) | Clean -> Noisy Delta |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini Live Duplex 1** (`medium`) | **86.7%** (`130/150`) | `[80.3%, 91.2%]` | `86.0%` (`129/150`) | `90.0%` | `86.0%` | `78.0%` | `96.0%` | `-0.7 pp` |
| **Gemini Live 1** (`low`) | **86.7%** (`130/150`) | `[80.3%, 91.2%]` | `86.7%` (`130/150`) | `92.7%` | `84.0%` | `82.0%` | `94.0%` | `-7.3 pp` |
| **Trelis Cascade** (`cascade`) | **80.0%** (`120/150`) | `[72.9%, 85.6%]` | `80.0%` (`120/150`) | `84.7%` | `76.0%` | `78.0%` | `86.0%` | `-9.3 pp` |
| **GPT-Live 1.2 (Terra)** (`low`) | **73.3%** (`110/150`) | `[65.7%, 79.8%]` | `74.0%` (`111/150`) | `82.7%` | `72.0%` | `68.0%` | `80.0%` | `-2.0 pp` |

## Quickstart (One Key: `TRELIS_API_KEY`)

```bash
git clone https://github.com/TrelisResearch/fast-fixed-tau-voice.git
cd fast-fixed-tau-voice
uv sync

# 1. Fetch pinned upstream tau2-bench data + Sierra's verified noise WAVs (~40 MB sparse clone)
uv run fast-fixed-tau-voice fetch

# 2. Verify zero gold-replay errors across all 5 domains
uv run fast-fixed-tau-voice audit-check

# 3. Run the 150-task voice-v2 suite (~15-30 min at high concurrency, ~$1.50 harness cost on ZDR Trelis API)
export TRELIS_API_KEY="tk_live_..."
export GEMINI_API_KEY="..."   # or OPENAI_API_KEY for gpt-live-*

uv run fast-fixed-tau-voice run \
  --suite voice-v2 \
  --preset regular \
  --agent gemini-live \
  --caller-model trelis:fast-chat \
  --judge-model trelis:fast-chat \
  --out runs/voice_v2_regular_gemini_live
```

Useful flags:
- `--preset regular` (default, Sierra noisy 8 kHz telephony) or `--preset control` (clean 16 kHz audio).
- `--domain retail` to run a single domain, `--limit 10` for a complexity-stratified pilot, or `--trials 3` for `pass^k` reliability.
- `fast-fixed-tau-voice mark <run_dir> --compat both --judge-model gemini:gemini-4-neon --tag neon` to re-score saved calls with an independent second judge without overwriting primary scores.

## Bring Your Own LLM (OpenRouter / OpenAI / Gemini / Local)

You can swap the caller simulator and NL-assertion judge independently via `--caller-model` and `--judge-model`:

- **Single-key Trelis API (default, ZDR):** `trelis:fast-chat` (`TRELIS_API_KEY`, backed by **DeepSeek V4.1 Flash** with Zero Data Retention; supports `reasoning_effort=low` for caller and `high` for judge).
- **OpenRouter:** `openrouter:deepseek/deepseek-v4.1-flash` or `openrouter:google/gemini-4-neon` (`OPENROUTER_API_KEY`).
- **OpenAI Direct:** `openai:gpt-6.1-terra` or `openai:gpt-6-luna` (`OPENAI_API_KEY`).
- **Google Gemini Direct:** `gemini:gemini-4-neon` (`GEMINI_API_KEY`).
- **Local OpenAI-compatible server (vLLM / Ollama / SGLang):** `local:Qwen/Qwen3-30B-A3B@http://127.0.0.1:8000/v1`.

## Running 100% Locally with Apache-2.0 Trelis Speech Weights

To run without any hosted speech API, self-host Trelis's Apache-2.0 streaming TTS and ASR models (`Trelis/streaming-text-to-speech-1` and `Trelis/streaming-transcription-1`) on your own GPU (or point at any OpenAI-compatible `/v1/audio/speech` + `/v1/audio/transcriptions` server):

```bash
uv sync --extra local

# Terminal 1: launch local Apache-2.0 GPU speech server
uv run fast-fixed-tau-voice local-server --port 8100

# Terminal 2: run fast-fixed-tau-voice against your local speech + local LLM servers
uv run fast-fixed-tau-voice run \
  --domain airline \
  --preset regular \
  --agent cascade \
  --speech-backend local \
  --local-speech-url http://127.0.0.1:8100 \
  --caller-model local:your-model@http://127.0.0.1:8000/v1 \
  --judge-model local:your-model@http://127.0.0.1:8000/v1 \
  --out runs/airline_local
```

## Supported Voice Agent Adapters

| `--agent` | Endpoint / Model | API Key Env | Default Concurrency |
| --- | --- | --- | --- |
| `cascade` | `wss://api.trelis.com/v1/duplex/speech?model=cascade` (ZDR) | `TRELIS_API_KEY` | `16` (up to `32` on top-up tiers; auto-backs off on lower caps) |
| `gemini-live` | `gemini-live-1` (Live Interactions API) | `GEMINI_API_KEY` | `36` |
| `gemini-live-duplex` | `gemini-live-duplex-1` (staggered 1.35 s opens for Google's 50/min cap) | `GEMINI_API_KEY` | `24` |
| `gpt-live` / `gpt-live-luna` | `gpt-live-1.2` + `gpt-6-luna` reasoner | `OPENAI_API_KEY` | `36` |
| `gpt-live-terra` | `gpt-live-1.2` + `gpt-6.1-terra` reasoner | `OPENAI_API_KEY` | `36` |
| `gpt-live-astra` | `gpt-live-1.2` + `gpt-6.3-astra` reasoner | `OPENAI_API_KEY` | `36` |
| `fish-realtime` (`fish`, `fish-audio`) | `wss://api.fish.audio/v1/realtime?model=realtime-1-mini` (OpenAI Realtime GA) | `FISH_API_KEY` | `16` |
| `phonic` (`phonic-1`) | `wss://api.phonic.ai/v1/sts/ws` (`phonic-1`, `pcm_16000` in/out, strict WS tools) | `PHONIC_API_KEY` | `8` |
| `rime-prism` (`rime`, `prism`) | `wss://prism.api.rime.ai/v1/realtime` (`prism`, 16 kHz in / 24 kHz out) | `RIME_API_KEY` | `8` |
| `mock-do-nothing` / `mock-turn1-transfer` | In-memory deterministic mocks for CI and loophole checks | None | `16` |

## Official Sierra Benchmark Suites and Parallel Speed

- `--suite voice-v2` (default): **150 tasks** (`retail_50` + `airline_50` + `telecom_50`), matching Sierra's `data/tau2/benchmarks/voice.json` (~15 to 30 min wall clock at `C=24-36`).
- `--suite voice-v1`: **278 tasks** (`retail_114` + `airline_50` + `telecom_114`), matching `data/tau2/benchmarks/voice-v1.json`.
- `--suite banking`: **57 voice-suitable tasks** from `banking_knowledge_97` (add `--include-quarantined` for all 97, matching `data/tau2/benchmarks/banking.json`).
- `--suite entity`: **200 tasks** (`intake_200`), matching `data/tau2/benchmarks/entity.json`.
- Add `--limit N` for a complexity-stratified pilot slice per domain.
- Tasks are scheduled Longest-Processing-Time-First (LPT), Turn-1 caller TTS is pre-synthesized before opening billed agent WebSockets and cached by content SHA-256, callers only hear blind ASR of the agent's audio, and all completed calls stream to `calls.jsonl` with full resume support plus optional dual-channel stereo WAVs (`L=caller, R=agent`).

## Provenance Note

Deterministic DB state, multiset action, environment assertion, prerequisite diagnostic, and voice-normalized `communicate_info` checks are exact code checks. `NL_ASSERTION` checks use a pinned binary LLM judge (`provenance: "model_mediated_judge"`, `human_gold: false`) with automatic thinking-token budget retries and warn automatically if the judge shares a model family with the evaluated agent.

## Future Reproducibility Roadmap (API Model Pinning)

Intended optimal solution for long-term benchmark reproducibility: expose immutable, version-pinned model identifiers on the API side (for caller LLM, judge LLM, TTS, ASR, and voice-agent snapshots) so historical runs remain reproducible without silent upstream weight, voice, or prompt drift. Until dated/immutable API snapshots are available, `run_meta.json` records the upstream `tau2-bench` commit SHA, `patches.json` SHA-256, judge prompt SHA-256, and resolved model IDs returned by each endpoint.
