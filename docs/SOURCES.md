# Sources

## Repositories

- `references/attention-residuals`
  - Remote: `git@github.com:MoonshotAI/Attention-Residuals.git`
  - Pinned commit: `85e22310fe5ee860b4a023de312d791de8a5a5e6`
  - Use: AttnRes behavior and paper-backed pseudocode.
  - Note: this repo is effectively a paper/artifact repo, not a full training codebase.
- `references/nanochat`
  - Remote: `git@github.com:karpathy/nanochat.git`
  - Pinned commit: `5019accc5bc75400c33148253adfa25dc57c153b`
  - Use: training pipeline structure to adapt to tinygrad.
- `references/flashoptim`
  - Remote: `https://github.com/databricks/flashoptim.git`
  - Pinned commit: `8b2d966e0329ed2b0c22c3782cae3989c0ccb03b`
  - Use: optimizer design reference only. Current code remains tinygrad-first.
- `references/mamba`
  - Remote: `git@github.com:state-spaces/mamba.git`
  - Branch: `mamba3-release`
  - Pinned commit: `a9de1f53709f45efb6a5fb8f698af3b686e36cc1`
  - Use: primary code reference for Mamba-3 structure and recurrence details.
  - Key files:
    - `mamba_ssm/modules/mamba3.py`
    - `tests/ops/triton/test_mamba3_siso.py`
    - `tests/ops/tilelang/test_mamba3_mimo.py`
- `references/ml-cross-entropy`
  - Remote: `git@github.com:apple/ml-cross-entropy.git`
  - Pinned commit: `b7a02791b234e187b524fb1dba6a812d521b203a`
  - Use: primary reference for Cut Cross-Entropy on the eventual CUDA CE path.
- `references/cut-cross-entropy-unsloth`
  - Remote: `git@github.com:unslothai/cut-cross-entropy.git`
  - Pinned commit: `65643289d657d07f34ed57f8038c0ada205523e6`
  - Use: divergent fork to compare API and implementation choices against Apple’s original repo.

## Papers

- `papers/attnres`
  - Source tarball: `papers/arXiv-2603.15031v1.tar.gz`
  - Use: primary AttnRes paper source.
- `papers/mamba3`
  - Source tarball: `papers/arXiv-2603.15569v1.tar.gz`
  - Use: primary Mamba-3 paper source.

## Datasets

- `karpathy/tinystories-gpt4-clean`
  - Source: <https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean>
  - Use: canonical real-training and real-tokenizer-training dataset for the current CE baseline.
  - Note: toy local verification loops may still use tiny inline corpora, but they should not define the canonical 16k tokenizer artifact.

## Discussion References

- tinygrad flash attention discussion:
  - [GitHub discussion #1505](https://github.com/tinygrad/tinygrad/discussions/1505)
  - Use: historical baseline for what tinygrad did not fuse automatically in 2023.
  - Current status should be re-verified against the current tinygrad repo/tests before implementing GQA attention.

## Tooling References

- Trackio
  - Source: <https://huggingface.co/docs/trackio/en/index>
  - Use: lightweight observability backend for real run logging and metric tracking.

## Working Rules

- Re-check these sources before implementing architecture-sensitive behavior.
- Record any spec-vs-source mismatch in `docs/NOTES.md`.
- Treat `nanochat` as pipeline inspiration, not a template to mirror mechanically.
