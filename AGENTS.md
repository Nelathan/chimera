# Chimera Repository Instructions

## Operating Rules

- Use `uv` for environment management and command execution.
- Target Python `3.14.3` unless a source dependency forces a change.
- Prefer mechanistic tools over large frameworks.
- Tinygrad is the default implementation substrate because it is small enough to read end to end and modify confidently.
- Do not pull in PyTorch-style framework machinery unless there is a clear concrete benefit that outweighs the loss of legibility and control.
- Optimize for correctness and clear architecture first. Performance work comes later.
- This repo is a research testbed, not production code. Do not add defensive fallbacks for impossible states; verify assumptions instead.
- Assume the eventual target is one NVIDIA RTX 4070 Super with 12GB VRAM. Keep the architecture single-device and simple.
- Prefer clean, legible testbed values over awkward parameter-matching carryovers when the earlier values were only guides.
- Re-discuss any off-flavor assumption instead of preserving it just because it appeared in an earlier draft.

## Workflow

- Work in small vertical slices.
- After each slice, run the smallest verification that proves it works.
- Record progress, decisions, and open questions in `docs/NOTES.md`.
- The test suite should default to CPU, not METAL. Tests validate correctness and regressions, not Apple-specific kernel behavior.
- On the local 10-core M1 Pro, prefer `uv run pytest -n 8` for full-suite runs. This is currently faster than `-n 4`, serial METAL, or serial CPU.
- Only stop to ask the user at major crossroads:
  - when a paper or repo link is required for faithful implementation,
  - when a design choice materially affects later architecture,
  - when local verification is blocked.

## Commit Policy

- Commit only at verified architectural milestones, not at every edit.
- Prefer one commit per small runnable slice.
- Before each commit, run the relevant tests and `ruff`.
- Preferred milestone order:
  1. foundation
  2. attnres core
  3. mamba3 siso core
  4. mamba3 block
  5. ffn plus layer shell
  6. proxy forward
  7. ce train stub
  8. proxy overfit
  9. data pipeline
  10. first real run

## Checkpoint Policy

- Do not assume model checkpoints are required just because training exists.
- Prefer keeping exact config, code revision, metrics, and eval outputs first.
- Add saved training checkpoints only when they are needed for resume, ablation branching, or artifact retention.
- If training checkpoints are enabled later, keep the policy minimal: `step 0`, early sanity checkpoint, fixed interval checkpoints, `latest`, and `best_val`.

## Packaging

- When a package or module boundary feels finalized, plan a compaction pass.
- Compaction means: remove temporary scaffolding, collapse low-value wrappers, tighten public interfaces, and keep only the clean testbed surface.
- Remind the user to do a compaction pass when a package stabilizes.

## Context Compaction

- Periodically compact chat context during long implementation runs.
- Context compaction means reducing the active working state to:
  - current decisions,
  - current open questions,
  - current next steps,
  - discarded assumptions that should not quietly return.
- Trigger context compaction when the thread accumulates many provisional decisions, when a milestone completes, or before starting a new subsystem.

## Source Grounding

- Before implementing architecture-sensitive components, ask the user for the relevant paper and repo links.
- Prefer the provided primary sources over memory.
- If the spec and source disagree, document the conflict in `docs/NOTES.md` and ask before locking behavior.
- Keep external references pinned under `references/` as git submodules whenever the source is a repo.
- Keep local paper sources extracted under `papers/` so they are grep-able.

## Current Grounding

- `references/attention-residuals`: AttnRes reference repo and paper mirror.
- `references/nanochat`: training pipeline reference to adapt from, not copy wholesale.
- `references/flashoptim`: optimizer reference for later integration on the CUDA machine.
- `references/mamba`: Mamba-3 code reference, pinned to the `mamba3-release` branch.
- `references/ml-cross-entropy`: primary Cut Cross-Entropy reference for the later CUDA CE path.
- `references/cut-cross-entropy-unsloth`: divergent Cut Cross-Entropy fork to compare before choosing an eventual integration path.
- `papers/attnres`: extracted AttnRes paper source.
- `papers/mamba3`: extracted Mamba-3 paper source.
- `karpathy/tinystories-gpt4-clean`: canonical real-training corpus and canonical tokenizer-training corpus for real vocab sizes.

## Tokenizer Policy

- Tokenizer training should happen once per vocab size, then be stored and reloaded on demand.
- Cache tokenizer artifacts under a stable repo-local root keyed by vocab size.
- Do not let toy verification corpora define the canonical tokenizer for real training vocab sizes.
- For actual loss training and canonical tokenizer creation, use `karpathy/tinystories-gpt4-clean`.

## Observability

- Use Trackio for real TinyStories runs and ablations.
- Do not wire Trackio into toy local-text runs or the test suite.
- Keep observability optional at the dependency level and the code level.
- Trackio is the recommended observability extra for real TinyStories runs and ablations, but it should not be part of the base install.
- The real TinyStories run CLI should use an `auto` tracker mode: prefer Trackio when installed, otherwise stay untracked.

## Current Priorities

1. Keep the repository runnable with `uv`.
2. Keep configs aligned with `docs/SPEC.md`.
3. Land one feature at a time with a smoke test or unit test.
4. Defer fused kernels and hardware-specific tuning until the baseline model is correct.
5. Prefer clean FFN widths for the current baseline: full `d_ff=2048`, proxy `d_ff=512`.
