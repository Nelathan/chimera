# Notes

## 2026-03-19

### Completed

- Read and indexed `docs/SPEC.md`.
- Created the initial `uv` + tinygrad project scaffold.
- Added config objects for the full and proxy model shapes described in the spec.
- Added a tinygrad smoke CLI and baseline tests.
- Added repo-local `AGENTS.md` with the working rules for incremental development.
- Added pinned reference submodules for AttnRes, nanochat, and FlashOptim.
- Added the Mamba code reference as a pinned submodule on the `mamba3-release` branch.
- Extracted local AttnRes and Mamba-3 paper sources into grep-able directories.
- Implemented the first grounded architecture primitive: Block AttnRes depth routing.
- Implemented the AttnRes block-state lifecycle used by the spec: `blocks`, optional `partial_block`, and boundary commit.
- Added `docs/SOURCES.md` so external grounding stays explicit and pinned.
- Updated the FFN plan from the placeholder `SwiGLU` assumption to clean `ReLU^2` widths for the CE-first short-training baseline: full `2048`, proxy `512`.
- Implemented a tinygrad Mamba-3 SISO recurrence core with rotary angle state, trapezoidal update terms, optional `D`/`Z`, and recurrent state carry.
- Added deterministic tests for the SISO recurrence, including chunked-state equivalence.
- Wrapped the recurrence core in a learnable tinygrad Mamba-3 SISO block with grounded `in_proj`, `dt_bias`, `B/C` norms, biases, and `out_proj`.
- Added block-level tests for shape correctness and chunked forward equivalence.
- Implemented the first AttnRes-driven layer shell: `AttnRes -> Mamba-3 SISO -> AttnRes -> ReLU^2 FFN`.
- Added layer-level tests for FFN shape, partial block accumulation, commit behavior, and mixer-state threading.
- Implemented a minimal Mamba-only proxy forward stack with token embedding, repeated verified layers, final norm, tied LM head, and CE loss.
- Implemented a one-step CE train utility and verified that parameters update on a dummy batch.
- Grounded the tokenizer plan on nanochat's vocab generator path (`RustBPETokenizer` plus `tok_train.py`) and locked the proxy vocab target to 16k.
- Adapted the nanochat RustBPE tokenizer path into this repo with a minimal tokenizer CLI and local next-token batch builder.
- Verified a tiny local data loop: train tokenizer on toy text, build token batches, run the current CE train step end to end.
- Added a deterministic local training loop and verified that a tiny one-layer model can reduce loss on a repeated toy corpus.
- Ran the first package-compaction pass: consolidated repeated test configs into shared helpers and trimmed stale planning entries from the notes.
- Integrated the first attention baseline into the stack: plain causal GQA with NoPE now powers `conv_attn` layer slots.
- Verified mixed Mamba/GQA layer stacks in the model path without enabling conv gating yet.
- Made the attention path ablation-ready: `conv_attn.variant` now selects either baseline `gqa` or optional `conv_gated_gqa`.
- Implemented the first unfused conv-gated attention path as a testable variant on top of the plain GQA baseline.
- Added a minimal local CE evaluation path so short runs can be tracked by config plus eval outputs instead of routine checkpoint retention.
- Promoted the attention ablation to named configs: baseline `proxy`/`full` keep `gqa`, while `proxy-conv-gated` and `full-conv-gated` select the conv-gated variant without code edits.
- Added a local text-run entrypoint that trains a tokenizer, runs short CE training, and emits a compact config + eval report for baseline or ablation configs.
- Switched tokenizer handling to a cache-by-vocab workflow: train once when missing, then reload on demand.
- Locked the canonical real-training corpus and canonical real-tokenizer-training corpus to `karpathy/tinystories-gpt4-clean`.
- Enabled `pytest-xdist` in the dev environment and verified that `uv run pytest -n 4` is stable and faster on the local 10-core M1 Pro than serial full-suite runs.
- Switched the test harness to CPU by default via `tests/conftest.py`. On the local M1 Pro, serial CPU is slower than serial METAL, but CPU plus `pytest -n 8` is the fastest measured full-suite mode so far and avoids tying correctness tests to METAL behavior.
- Added a TinyStories data module backed by Hugging Face snapshot download plus local Parquet iteration, with the dataset card row splits baked in: `test=0..9999`, `val=10000..19999`, `train=20000..end`.
- Added a canonical TinyStories tokenizer path so real tokenizer artifacts live under a dedicated cache root instead of the generic local-text cache.
- Added `chimera-prepare-tinystories` to snapshot the dataset and optionally ensure the canonical TinyStories tokenizer for a target vocab size.
- Added the first actual TinyStories CE run path with train/eval split selection and config + metrics JSON output.
- Added shared run-report persistence under `artifacts/reports`, including git commit and UTC creation time, so baseline and ablation runs accumulate comparable artifacts without checkpoint-heavy training state.
- Chose Trackio as the first-class observability backend for real TinyStories runs and ablations. Toy local-text runs and tests stay untracked.
- Adjusted the Trackio dependency plan after measuring its transitive footprint: it should be an optional extra, not part of the base install, while still remaining the recommended backend for real runs.
- Adjusted the real TinyStories run CLI to `--tracker auto`: use Trackio when installed, otherwise stay untracked without breaking the base environment.
- Added report index helpers plus `chimera-report-index` and `chimera-report-compare` so saved baseline and ablation runs can be listed and compared directly from persisted artifacts.
- Ran the first compaction pass on the experiment surface: local-text and TinyStories runs now share one internal stream-runner for train/eval/tracker lifecycle instead of duplicating that flow.
- Continued the package-compaction pass on the run CLI surface: report/tracker argument wiring now lives in a shared helper instead of being duplicated across local-text and TinyStories CLIs.
- Added cached TinyStories token streams per split and tokenizer vocab, so real runs no longer need to re-encode documents every time once the split cache exists.
- Captured FlashOptim as a 4070-path idea source rather than a current dependency target. High-value ideas to revisit later:
  - quantized optimizer states,
  - error-corrected low-precision master weights,
  - configurable master-weight precision,
  - fused optimizer updates,
  - gradient release,
  - compressed checkpoints,
  - FP32 reconstruction/export,
  - standard decoupled decay vs fully LR-decoupled decay,
  - mixed-precision casting policy,
  - distributed/checkpoint interoperability discipline.
- Decision: keep the current tinygrad CE baseline simple, but preserve the full FlashOptim idea suite in notes for the later single-4070 memory-efficiency phase.
- Added periodic TinyStories eval snapshots plus `loss`, `perplexity`, and `bpb` reporting, matching the intended nanochat-style short-run visibility.
- Added a simple warmup-stable-decay learning-rate schedule to the local CE loop and threaded it through the TinyStories experiment path.
- Extended the TinyStories run CLI so real runs can configure `eval_every`, `warmup_steps`, `stable_steps`, `decay_steps`, and `min_lr_scale` without code edits.
- Added eval-only graph breaks in the deep model stack so the real proxy config can realize loss/eval on tinygrad without hitting `graph_rewrite (stack too big)`.
- Fixed TinyStories token-stream caching so capped local runs (`max_train_docs`, `max_eval_docs`) get their own cached streams instead of silently reusing the full-split cache.
- Added live stdout progress for real TinyStories runs without requiring Trackio. `chimera-run-tinystories` now reports periodic step loss and eval `loss/ppl/bpb` on stdout.
- Added timing breakdowns to TinyStories run reports so saved artifacts now include setup, train, periodic eval, final eval, and total wall time.
- Added a dedicated one-step TinyStories profiler (`chimera-profile-tinystories`) plus internal forward/train-step profiling helpers.
- First targeted proxy-dimension single-layer profile on the M1 strongly suggests the Mamba path is the dominant local bottleneck, not the plain GQA path:
  - single `mamba` layer forward: about `0.85s`,
  - single `conv_attn` layer forward: about `0.23s`,
  - single `mamba` layer profiled train step: about `12.7s`,
  - single `conv_attn` layer profiled train step: about `1.86s`.
- Working interpretation: on this stack, Mamba is the first path worth optimizing or simplifying. Plain GQA is not the main local problem yet.
- Applied the first cheap Mamba scan cleanup: move head expansion, biasing, angle delta, and transition coefficient computation out of the inner token loop, and remove redundant `float32` casts inside the prepared recurrent step.
- Measured effect on the proxy-dimension single-layer Mamba profile on the M1:
  - train-step total improved from about `12.15s` to about `11.40s`,
  - backward improved from about `11.51s` to about `10.75s`.
- Interpretation: the duplicated inner-loop graph work was real, but backward through the unrolled Mamba scan is still the dominant cost by far. The next meaningful speedups will require more structural changes than simple local cleanup.
- Platform policy clarification:
  - there will not be separate architecture-specific code paths,
  - development may happen on the M1 in parallel, but the only real target is a single RTX 4070 Super on Linux,
  - expected target environment is Fedora Linux with current RPM Fusion NVIDIA drivers.
- Framework decision for now:
  - do not migrate to PyTorch + Triton just because the M1 is slow,
  - keep the model stack tinygrad-first,
  - treat custom hot-path kernels as the first escalation path,
  - only consider broader framework migration if the 4070 path shows that the required fused scan/hot kernels are not realistic to implement or maintain in tinygrad.
- Current working interpretation:
  - the main gap vs the CUDA Mamba reference is likely fused / parallel scan style execution, not merely Python overhead,
  - M1 timing is useful for finding structural bottlenecks, but not for throughput benchmarking.

### Verified

- `uv python install 3.14.3`
- `uv sync`
- `uv run chimera-smoke --config proxy`
- `uv run pytest`
- `uv run pytest -n 4`
- `uv run pytest -n 8`
- `uv run ruff check`
- `/usr/bin/time -p uv run pytest`
- `/usr/bin/time -p uv run pytest -n 4`
- `/usr/bin/time -p uv run pytest -n 8`
- Smoke path currently runs on tinygrad `METAL` on the local M1 Pro machine.
- `git submodule update --init --recursive`
- `uv run pytest tests/test_attn_res.py`
- `uv run pytest`
- `uv run pytest tests/test_mamba3_siso.py`
- `uv run pytest tests/test_mamba3_block.py`
- `uv run pytest tests/test_layer.py`
- `uv run pytest tests/test_model.py`
- `uv run pytest tests/test_train.py`
- `uv run pytest tests/test_tokenizer.py tests/test_data_loop.py`
- `uv run pytest tests/test_local_loop.py`
- `uv run pytest tests/test_local_loop.py tests/test_tinystories_experiment.py tests/test_tinystories_run_cli.py`
- `uv run pytest tests/test_tinystories.py tests/test_tinystories_experiment.py tests/test_tinystories_run_cli.py tests/test_local_loop.py tests/test_model.py`
- `uv run pytest tests/test_local_loop.py tests/test_tinystories_experiment.py tests/test_tinystories_run_cli.py`
- `uv run pytest tests/test_profile.py tests/test_profile_tinystories_cli.py`
- `uv run pytest -n 8`
- `uv run ruff check`
- `uv run chimera-run-tinystories --config proxy --steps 1 --batch-size 1 --seq-len 4 --eval-batches 1 --eval-every 1 --max-train-docs 32 --max-eval-docs 8`
- `uv run chimera-profile-tinystories --config proxy --batch-size 1 --seq-len 4 --tokenizer-vocab-size 16000 --max-train-docs 32`
- `uv run python - <<'PY' ...` targeted proxy single-layer profile showing `mamba` materially slower than `conv_attn`
- `uv run pytest tests/test_gqa_attention.py`
- `uv run pytest tests/test_gqa_attention.py tests/test_model.py`
- `uv run pytest tests/test_local_loop.py`

### Open Questions

- Need to confirm whether tinygrad `0.12.0` stays sufficient, or whether we should pin to a repo commit once real model kernels start landing.
- FlashOptim is CUDA-only and PyTorch-based, so its integration will be conceptual until we reach the single-4070 training path.
- HarMax is explicitly deferred until the cross-entropy baseline is running end to end.
- MIMO is intentionally deferred until we have early CE results and more confidence that the upstream `mamba3-release` implementation has settled.
- The attention path should start with plain GQA, then add the conv-gated modulation later as an explicit second step.
- The proxy model should use a 16k vocab, not 50k.
- The current learnable tinygrad Mamba path disables rotary angle wrapping during training because tinygrad backward does not currently support the `floor`/`trunc` path cleanly. The wrapped reference path is still tested at the low level.
- Decision: keep rotary angle accumulation unwrapped for now in the learnable/training path. Current proxy contexts are short enough that this should be stable enough for early CE results.
- Later TODO: test whether a better bounded-phase implementation is worth it. Candidates:
  - straight-through wrapped forward,
  - storing phase as `(cos, sin)` state instead of raw angles.
- For fast and low-VRAM CE softmax on the eventual CUDA path, consider Cut Cross-Entropy first. Grounding refs are Apple's original repo and the divergent Unsloth fork.
- For attention, start with plain GQA and consider FlashAttention-2-style techniques, but do not assume tinygrad will infer them automatically. The old tinygrad discussion #1505 explicitly said no in 2023; current behavior should be verified against the current tinygrad repo/tests when we begin the attention implementation.
- Decision: the first attention baseline should be plain causal GQA with NoPE. RoPE can be added later as an explicit experiment instead of being coupled to the initial attention bring-up.
- Toy local verification loops may use inline corpora, but they must not define the canonical tokenizer for real training vocab sizes.
- Local text experiments now default to a separate `artifacts/tokenizers/local-text` root so they cannot accidentally populate the canonical TinyStories tokenizer cache.
- Observability policy: Trackio belongs on real TinyStories runs and ablations, not on toy local runs or correctness tests.
- Dependency policy: Trackio is recommended, but optional. Base installs should stay lean.

### Current Next Step

- Move to the Fedora + 4070 environment, re-run the current TinyStories baseline and profiling commands there, and decide whether the next escalation is custom tinygrad kernels for the Mamba hot path.

### TODOs

- Revisit MIMO only after we have baseline training results and a clear need for the extra complexity.
- When revisiting MIMO, re-check the upstream `references/mamba` branch for API or kernel changes before porting.
- Test whether a bounded-phase rotary variant is better or more stable than the current no-wrap training path.
