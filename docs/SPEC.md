# Chimera: Mamba-3 × Conv-Gated Attention Hybrid

**d_model=512 · 64 layers · ~274M params**
**Proxy: d=128, 32 layers · μP transfer**

---

## 1. Design Thesis

Four orthogonal bets:

1. **Mamba-3 SSM** (48 layers): Trapezoidal discretization + complex dynamics via
   data-dependent RoPE on B,C + MIMO formulation. Handles sequential compression,
   implicit positional encoding, state tracking.

2. **Conv-Gated Attention** (16 layers): Full causal attention with multiplicative
   gate from block-local convolution. The (q, k, block_context) trilinear
   interaction is mediated through a sigmoid gate. Block=8 tokens, 4 channels,
   tile-aligned with FlashAttention. 1.5× attention cost. 1 KV head.

3. **Extended AttnRes with conv-compressed depth sources**: The published AttnRes
   mechanism — depth-wise softmax selection over block representations, firing
   twice per layer (before attention, before MLP), fully replacing the residual
   stream — extended with learned conv-compressed representations of completed
   blocks. Gives the model richer depth retrieval without increasing cache cost.

4. **HarMax loss** (independent track): Harmonic distance metric learning replacing
   CE. Tested in parallel on proxy. No warm-start from CE.

Optimizer: FlashAdamW (7 bytes/param, 24-bit master weights, companded int8 states).

---

## 2. Layer Topology

### 2.1 Canonical Block

```
[Mamba-3, Mamba-3, Mamba-3, ConvGateAttn]  ×  16 = 64 layers
  L4i+0    L4i+1    L4i+2      L4i+3
```

48 Mamba-3 + 16 ConvGateAttn. 3:1 ratio (Jamba validated).

### 2.2 Positional Encoding

| Layer type | Mechanism | Rationale |
|---|---|---|
| Mamba-3 (48L) | Data-dependent RoPE on B,C | Complex dynamics recovery (Prop. 3) |
| ConvGateAttn (16L) | Standard RoPE on Q,K | Full causal attention needs relative position |

Mamba-3's "RoPE" is the discretization of complex state transitions as real
rotations — structurally independent from standard transformer RoPE.

---

## 3. Mamba-3 Block (48 layers)

### 3.1 Recurrence (Trapezoidal Discretization)

```
h_t = A_t · h_{t-1} + β_t · B_t · x_t + γ_t · B_{t-1} · x_{t-1}
```

β_t, γ_t: data-dependent coefficients from generalized trapezoidal rule.
2nd-order discretization (vs Mamba-2's Euler). Creates implicit conv-2
via dependency on previous timestep input.

### 3.2 Complex Dynamics Recovery

```
B_rot = R(θ_t) · B_t       C_rot = R(θ_t) · C_t
```

Rotation matrices on B,C projections recover oscillatory state tracking
(parity, modular arithmetic) without 4× complex-valued overhead.
Mamba-2 catastrophically fails these tasks; Mamba-3 achieves 100% on parity.

### 3.3 MIMO Formulation

```
H_t = A_t · H_{t-1} + B_t · X_t     (matmul, not outer product)
```

Input projected to matrix X_t ∈ R^{p×r}. Pushes decode from memory-bound
(~2.5 FLOPs/byte SISO) to compute-bound (~10+ FLOPs/byte at rank 4).

### 3.4 Config

```
inner_dim  = 1024       (expansion e=2)
state_dim  = 64
n_heads    = 16         (head_dim = 64)
MIMO_rank  = 4          (ablate 2,4,8 on proxy)
```

Params per layer: ~2.1M (excluding FFN).

NOTE: Check state-spaces/mamba repo for exact Mamba-3 block structure.
Trapezoidal discretization may modify or subsume the conv1d from Mamba-1/2.

---

## 4. Conv-Gated Attention Block (16 layers)

### 4.1 Core Mechanism

Full causal attention where each (q_i, k_j) score is multiplicatively gated
by how q_i resonates with j's block-local context. A sigmoid-mediated
trilinear interaction: q × k × block_context.

### 4.2 Sequence-Level Block Convolution

Sequence divided into non-overlapping blocks of 8 tokens:

```
block_input:   [8, d]
conv_weight:   [4, 8] per head       (4 channels from 8 positions)
block_K_out:   [4, head_dim]         (shared by all 8 tokens in block)
block_V_out:   [4, head_dim]
```

Block-causal masking: query at position i attends only to conv blocks that
are strictly completed (all 8 positions < i). Per-position K handles
within-block causal attention normally.

### 4.3 Gate Precomputation

```
B_flat = B_K.reshape(n/2, head_dim)       (n/8 blocks × 4 channels)
G_all  = sigmoid(Q @ B_flat.T)            → [n, n/2]   (0.5× of std attn)
```

Precomputed once before the main flash attention loop.

### 4.4 Flash Attention Inner Loop (tile-aligned)

BLOCK_N = 64. Each tile = 64/8 = 8 conv blocks × 4 channels = 32 gate values.
32 is multiple of 8 → native bf16 tensor core alignment.

```python
S = Q_tile @ K_tile.T                         # [BLOCK_M, 64]
g = G_slice[:, offset:offset+32]              # [BLOCK_M, 32] contiguous
g = g.reshape(BLOCK_M, 8, 4).sum(-1)          # [BLOCK_M, 8]  one reduction
g = g.repeat_interleave(8, dim=-1)            # [BLOCK_M, 64] register op
S = S * (1.0 + g)                             # gate modulation
```

Reshape is a view (free). Sum over 4 channels is vectorized. repeat_interleave
is register-level. Everything stays in SRAM during flash attention tiling.

### 4.5 Value Accumulation

Each attended position j contributes:
```
v_eff_j = v_j + Σ_c  g_{i,block(j),c} · v_block_{j//8, c}
```

Same aligned indexing as key gate.

### 4.6 Cost

| Component | Size | Relative to std attn |
|---|---|---|
| Standard Q × K | [n, n] | 1.0× |
| Gate Q × B_flat | [n, n/2] | 0.5× |
| Gate modulation | register ops | ~0× |
| **Total** | | **~1.5×** |

### 4.7 Config

```
n_q_heads  = 8        n_kv_heads = 1        head_dim = 64
conv_block = 8        conv_chan   = 4
```

QK-Norm: RMSNorm independently on Q and K, learned temperature τ per head.
Non-negotiable at depth 64.

Params per layer: ~590K (excluding FFN).

---

## 5. Extended AttnRes with Conv-Compressed Sources

### 5.1 How Published AttnRes Actually Works

AttnRes fully replaces the residual stream. There is no `x + f(x)`. The
mechanism fires **twice per transformer layer** — before attention and before
MLP. Each sublayer gets its own pseudo-query vector.

Per-sublayer flow:

```python
# 1. SELECT: AttnRes constructs this sublayer's input from depth sources
V = stack(blocks + [partial_block])       # [N+1, B, T, D]
K = RMSNorm(V)
logits = einsum('d, n b t d -> n b t', w_l, K)   # w_l: learned pseudo-query
h = einsum('n b t, n b t d -> b t d', softmax(logits, dim=0), V)

# 2. TRANSFORM: sublayer processes the selected input
delta = sublayer(LayerNorm(h))

# 3. ACCUMULATE: delta goes into current block's running sum
partial_block = partial_block + delta

# 4. BOUNDARY: at block boundary, save and reset
if at_boundary:
    blocks.append(partial_block)
    partial_block = None   # next delta starts fresh accumulation
```

Key details:
- `blocks` starts with [token_embedding]
- `partial_block` accumulates sublayer DELTAS, not residual states
- `h` is freshly constructed by AttnRes at every sublayer — no residual growth
- 64 transformer layers × 2 sublayers = 128 pseudo-query vectors total
- Block boundary every ~8 sublayer pairs (configurable)

### 5.2 Our Extension: Conv-Compressed Sources

Published AttnRes keeps raw accumulated sums as block representations.
We extend this: completed block reps are passed through a learned conv
that produces C compressed channels. These channels are added to the
`blocks` list as additional depth sources. The AttnRes mechanism is
completely unchanged — it just sees more entries to select from.

```python
# At block boundary:
blocks.append(partial_block)               # raw sum (standard AttnRes)

# Extension: compress into C channels, add as extra sources
channels = depth_conv(partial_block, block_position)  # [C, B, T, D]
compressed_blocks.extend(channels)

# Sources available to subsequent layers:
# [embedding, comp_ch0_blk0, comp_ch1_blk0, ...,   ← compressed old blocks
#  raw_recent_block,                                 ← most recent raw sum
#  partial_block]                                    ← current accumulation
```

The pseudo-query doesn't know whether a source is raw or compressed.
It dots against the RMSNorm'd representation and softmax decides.

### 5.3 Depth Conv

Each block position has specialized conv weights. The conv compressing
layers 0-7 (block 0) is different from layers 8-15 (block 1). This is
the right inductive bias: early blocks produce fundamentally different
representations from late blocks.

The conv operates on the single block sum vector (not individual layer
outputs — those aren't retained in AttnRes):

```
input:   block_sum ∈ R^d         (accumulated sublayer deltas)
weights: W_b ∈ R^{C × d}         (per block position b)
output:  C vectors ∈ R^d          (C different learned views)
```

This is C learned linear projections of the block sum. Each projection
extracts a different "view" — one might capture content character, another
transformation magnitude, etc. The specialization emerges from training.

Params: C × d per block position. At C=2, d=512, 8 block positions:
8 × 2 × 512 = 8K params. Negligible.

### 5.4 Ablation Ladder

Each step tests exactly one question:

| Config | Test | Sources per completed block |
|---|---|---|
| Baseline | Published AttnRes (raw sums only) | 1 |
| 8×1 | Is a learned projection better than raw sum? | 1 (but learned) |
| 8×2 | Do distinct views help? | 2 |
| 8×3 | Diminishing returns? | 3 |

Start with **8×2**. If 8×1 matches 8×2 on proxy, the extra channel wasn't
needed. If 8×3 clearly beats 8×2, we underestimated information diversity.

### 5.5 Cache Budget (8×2 config, 8 blocks at 64 layers)

| Component | Per token (bf16) | batch=8, seq=2048 |
|---|---|---|
| 7 completed blocks × 2 compressed channels | 14KB | 230MB |
| Most recent completed block (raw) | 1KB | 16MB |
| Current partial_block | 1KB | 16MB |
| Token embedding | 1KB | 16MB |
| **Total** | **~17KB** | **~280MB** |

Compared to Full AttnRes (~2GB) and standard Block AttnRes (~256MB).
Comparable cache cost to published Block AttnRes but with richer sources
and no block boundary artifacts from dumb summation.

---

## 6. ReLU^2 FFN (all 64 layers)

```
d_ff = 2048
FFN(x) = down_proj( ReLU(up_proj(x))² )
```

We use `ReLU^2` instead of SwiGLU for the early testbed baseline. Reason:
this repo is optimized for getting short-run CE results quickly, not for
matching an 8T-token compute regime. Width is chosen as a clean testbed value,
not by forcing parity with an earlier placeholder guess.

Params per layer: ~2.10M. Same for both Mamba and attention layers.

---

## 7. Layer Template

Both layer types share the same outer skeleton. AttnRes fires before each
sublayer. There is no residual connection — AttnRes IS the information routing.

```python
# Before attention sublayer:
h = attn_res(blocks, partial_block, w_attn_l, norm_attn_l)
attn_out = attention(attn_norm(h))        # or mamba(attn_norm(h))
partial_block = partial_block + attn_out if partial_block is not None else attn_out

# Before MLP sublayer:
h = attn_res(blocks, partial_block, w_mlp_l, norm_mlp_l)
mlp_out = relu2_ffn(mlp_norm(h))
partial_block = partial_block + mlp_out

# At block boundary:
blocks.append(partial_block)
compressed_blocks.extend(depth_conv(partial_block, block_id))
partial_block = None
```

---

## 8. Stability Stack

| Technique | Where |
|---|---|
| Pre-RMSNorm | Before every sublayer |
| QK-Norm + learned τ | ConvGateAttn layers |
| AttnRes depth selection | All sublayers (replaces residual stream entirely) |
| z-loss λ=1e-4 (CE track only) | Output logits |
| Global grad clip = 1.0 | Training |
| FlashAdamW (7 bytes/param) | Optimizer |
| μP init | All layers |
| Embedding/output weight tying (optional) | Use if it stays simple |

Note: no learned residual scalars (DeepScale/DeepNorm) needed. AttnRes solves
the PreNorm dilution problem that those techniques were patching.

---

## 9. Parameter Budget

| Component | Count | Params/unit | Total |
|---|---|---|---|
| Mamba-3 mixer | 48 | ~2.1M | 100.8M |
| ConvGateAttn | 16 | ~0.59M | 9.4M |
| ReLU^2 FFN | 64 | ~2.10M | 134.2M |
| Embedding / LM head | 1-2 | ~25.6M each if untied | TBD by simplicity |
| AttnRes pseudo-queries | 128 | 512 | 0.07M |
| AttnRes RMSNorms | 128 | 512 | 0.07M |
| Depth conv weights | 8 blocks | 2×512 | 0.008M |
| Layer RMSNorms | 128 | 512 | 0.07M |
| **Total** | | | **~270M** |

### Training Memory (FlashAdamW)

| Component | Size |
|---|---|
| Params (bf16) | 548MB |
| Master weight correction (int8) | 274MB |
| Optimizer states (int8 companded) | 548MB |
| Gradients (bf16) | 548MB |
| Activations (batch=8, seq=2048, grad ckpt) | ~3-4GB |
| Depth cache (8×2 config) | ~280MB |
| **Total** | **~5.5-6.5GB** |

Fits 12GB VRAM. Room for batch=16 or seq=4096.

---

## 10. Proxy Model (128d, 32L)

```
d_model     = 128
layers      = 32         (24 Mamba-3 + 8 ConvGateAttn, 3:1)
d_ff        = 512
n_q_heads   = 4          n_kv_heads = 1       head_dim = 32
state_dim   = 16         MIMO_rank  = 2
conv_block  = 8          conv_chan   = 4       (sequence-level gate)
depth_block = 8          depth_chan  = 2       (depth cache compression)
AttnRes block size = 8   (4 transformer layers × 2 sublayers)
vocab       = 16K
```

~17M params.

Two independent tracks on identical data and hyperparameters:
- **Track A**: CE + z-loss (λ=1e-4)
- **Track B**: HarMax

Expectation for the deferred HarMax track: slower convergence, better grokking,
sharper phase transition at low d where embedding geometry is tight. Log at
every checkpoint: isotropy, nearest-neighbor structure, loss landscape.

---

## 11. Execution Plan

### Month 1: Foundation + Proxy

**Week 1-2: Infrastructure**
- [ ] Training codebase (nanoGPT-scale, PyTorch)
- [ ] Mamba-3 block from state-spaces/mamba repo
  - Verify trapezoidal, complex dynamics, MIMO
  - Determine conv1d status
- [ ] ConvGateAttn block (unfused)
  - Block conv [8→4 channels], gate precompute, modulated attention
- [ ] AttnRes implementation matching published code exactly
  - Fires before attn AND before MLP (128 pseudo-queries for 64 layers)
  - partial_block accumulates deltas, blocks list grows at boundaries
- [ ] Conv-compressed depth sources extension
  - Per-block-position specialized projections
  - Insert compressed channels into blocks list
- [ ] FlashAdamW integration
- [ ] Data pipeline: FineWeb-Edu subset, 16K tokenizer for proxy

**Week 3: Proxy Training — Two Tracks**
- [ ] Track A: CE + z-loss on proxy (128d/32L)
- [ ] Track B: HarMax on proxy (128d/32L)
- [ ] Ablations:
  - Depth compression: baseline (raw sums) vs 8×1 vs 8×2 vs 8×3
  - MIMO rank: 2 vs 4 vs 8
  - Sequence conv gate: with vs without (standard 1-KV-head GQA baseline)
- [ ] Logging:
  - AttnRes α heatmaps per sublayer (which depth sources get weight?)
  - Depth conv channel activation patterns (specialization?)
  - Gradient norms per layer
  - HarMax: embedding isotropy, nearest-neighbor accuracy, grokking detection

**Week 4: μP Validation + Lock**
- [ ] Proxy at 3 widths (64, 128, 256) with same hyperparams
- [ ] Verify μP transfer
- [ ] Lock all hyperparameters for full model

### Month 2: Full Model — Both Tracks

**Week 5-6: Scale to 512d/64L**
- [ ] Track A: CE + z-loss, ~48h run
- [ ] Track B: HarMax, ~48h run
- [ ] Evaluate: HellaSwag, ARC, PIQA, WinoGrande, BoolQ

**Week 7-8: Analysis + Targeted Ablations**
- [ ] Track A vs Track B at scale
- [ ] Depth compression analysis: do compressed channels retain useful signal?
- [ ] Conv gate analysis: channel specialization patterns
- [ ] RoPE ablation: all-RoPE vs NoPE on last N attention layers

### Month 3: Optimization

**Week 9-10: Fused Triton kernel for ConvGateAttn**
- [ ] Fuse: block conv + gate precompute + flash attention inner loop
- [ ] Target: match 1.5× theoretical cost in wall-clock time
- [ ] Profile on 4070 Super

**Week 11-12: Best-config final run + write-up**

### Month 4: Extensions

- [ ] Depth-SSM residual experiment (see §13.1)
- [ ] SubTrack++ if embedding dynamics warrant it
- [ ] Longer context (4096, 8192)
- [ ] Differential attention on ConvGateAttn layers

---

## 12. Open Questions

| # | Question | When | How |
|---|---|---|---|
| 1 | Mamba-3 conv1d: present or subsumed? | M1W1 | Read released code |
| 2 | Optimal MIMO rank on 4070 Super? | M1W3 | Proxy profiling |
| 3 | Does 8×1 learned projection beat raw sum? | M1W3 | Ablation ladder |
| 4 | HarMax convergence dynamics at 128d? | M1W3 | Track B analysis |
| 5 | Does HarMax advantage survive 512d? | M2W7 | Track comparison |
| 6 | Fused Triton kernel speedup on Ada? | M3W9 | Implementation |
| 7 | RoPE vs NoPE on late attention layers? | M2W8 | Ablation |

---

## 13. Parked Ideas

### 13.1 Depth-SSM Residual ("the crochet")

Replace the partial_block accumulation with a small SSM (state 2-4× d_model).
AttnRes-inspired pseudo-query reads from SSM state projection. Layer delta feeds
back into SSM state. Shared recurrence across all layers.

If the full model's residual function is fundamentally the same operation at
every layer, only a single feed-forward state is needed. The SSM compresses
depth history the way Mamba compresses sequence history.

Risk: gradient flow through depth-wise recurrence is untested. Beautiful
symmetry (same architecture pattern on both sequence and depth axes) but
another untested variable alongside HarMax.

Park until core architecture validates. Test on proxy in month 4.

### 13.2 Fibonacci Source Selection

Each layer attends to depth sources at Fibonacci distances: i-1, i-2, i-3,
i-5, i-8, i-13... Beautiful local-biased logarithmic reach into depth.
Doesn't solve cache cost (all outputs must stay alive). Could layer over
conv-compressed sources as a selection mask. Revisit if depth heatmaps
suggest non-uniform access patterns beyond what learned pseudo-queries
capture.

---

## 14. Architecture at a Glance

```
INPUT → Embedding (50K × 512, optionally tied with LM head)
    │
    │  blocks = [embedding]
    │  partial_block = None
    │
    │  For each of 64 layers, each sublayer (mixer + FFN):
    │
    │    ┌─ AttnRes ────────────────────────────────────────┐
    │    │ sources = blocks + [partial_block]                │
    │    │ K = RMSNorm(sources)                              │
    │    │ α = softmax(w_l · K)                              │
    │    │ h = α-weighted mix of sources                     │
    │    └──────────────────────────────────────────────────┘
    │         │
    │         ▼
    │    delta = sublayer(norm(h))        Mixer or FFN
    │    partial_block += delta
    │
    │    At block boundary (every 8 layers):
    │      blocks.append(partial_block)
    │      blocks.extend(depth_conv(partial_block, block_id))   ← our extension
    │      partial_block = None
    │
    └→ final_h = attn_res(blocks, partial_block, ...)
       → RMSNorm → LM Head → CE+z-loss (A) / HarMax (B)


ConvGateAttn detail (sequence dimension):
    Standard full-causal Q×K attention (1 KV head, 8 Q heads)
    × sigmoid gate from block-8 conv producing 4 channels
    = 1.5× cost, tile-aligned with BLOCK_N=64

    Per flash attention tile:
    S = Q_tile @ K_tile.T                        [BLOCK_M, 64]
    g = gate_slice.reshape(M, 8, 4).sum(-1)      [BLOCK_M, 8]
    g = g.repeat_interleave(8, dim=-1)            [BLOCK_M, 64]
    S = S * (1.0 + g)
```
