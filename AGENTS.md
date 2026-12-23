# Fast Fixed TauBench (`fast-fixed-tau-voice`) Agent Instructions

Public Apache-2.0 voice benchmark runner and zero-loophole scorer for Sierra's `tau2-bench` v2.0 (`sierra-research/tau2-bench`, pinned commit `9daa383b5fe51615248e320759c86a9e100ba5fa`), covering all 5 domains (`retail`, `airline`, `telecom`, `banking_knowledge`, `intake`).

Fleet rules: read `/home/user/factory/fleet/rules.md` before starting work.

## Commands

- `uv sync --extra dev`: install runtime and test dependencies.
- `uv run fast-fixed-tau-voice fetch`: sparse-checkout pinned upstream `tau2-bench` data (~40 MB in `~/.cache/fast-fixed-tau-voice`, including Sierra's verified background/burst noise WAVs).
- `uv run fast-fixed-tau-voice audit-check`: verify 0 gold WRITE replay errors across all 5 domains.
- `uv run pytest -q && uv run ruff check src tests`: run full test suite (33 tests including loophole proofs, audio effects, duplex adapter contracts, and judge truncation guards) and lint before every PR.

## Standing rules

- **Public repo hygiene (`TrelisResearch`):** never commit internal Trelis model/engine names, hosting providers, GPU SKUs, VRAM, batching, COGS, private corpora, API keys, or customer PII.
- **Transparent patching:** every deviation from upstream `tau2-bench` v2.0 lives in `src/fast_fixed_tau_voice/patches/patches.json` and is bypassable via `--compat upstream` on identical saved calls.
- **No silent gold replay failures:** gold WRITE tool failures must always raise `GoldReplayError` in `fast_fixed` mode; never swallow write exceptions.
- **Audio-only blind caller:** in live runs, the simulated caller must only read independent ASR transcripts of agent audio (never endpoint text), and `NL_ASSERTION` verdicts must always record `provenance: "model_mediated_judge"` and `human_gold: false`.
- **Reproducibility roadmap:** keep the pinned upstream commit SHA, `patches.json` SHA-256, and judge prompt SHA-256 in `run_meta.json`; immutable API-side model version pinning is parked as the intended future upgrade.
- **Pull requests:** open a PR for changes, use Conventional Commit titles, and write plainly without em dashes.
