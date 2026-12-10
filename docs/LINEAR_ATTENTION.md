# Linear attention and state space kernels

First written 2026-11-24. Code: `src/truestar/linattn/`. Pain ledger row P53.
Tests: `tests/test_linattn.py`. Numbers: `scripts/bench_linattn.py`, `scripts/linattn_fingerprint.py`.

Mamba 2, Gated DeltaNet (Qwen3 Next, Qwen3.5), Kimi Delta Attention (Kimi Linear) and lightning
attention replace softmax attention with a recurrence over a matrix state. Libraries run it in
chunks: inside a chunk everything is a matrix product and only the state crosses chunk borders.
The chunked form is exact in real arithmetic for any chunk size, but libraries pick 64 or 16 and get
different bits, and nobody reports how the rounding grows along the chain of chunks. Truestar runs
the chunked form as its own kernels, with the chunk size as an explicit reduction order parameter,
checks every new call signature against a float64 sequential recurrence, and measures both.

## 1. The recurrence

Per batch, head and step t: query and key of width dk, value of width dv, state S of shape [dk, dv].

| part | definition |
|---|---|
| decay | `D_t = diag(exp(g_t))`, `g_t <= 0`; `g` is one value per head (`scalar`), one per key channel (`channel`) or absent (`none`) |
| rule `add` | `S_t = D_t S_{t-1} + k_t v_t^T` |
| rule `delta` | `S_t = (I - beta_t k_t k_t^T) D_t S_{t-1} + beta_t k_t v_t^T` |
| output | `o_t = scale * S_t^T q_t` |

| layer | rule | decay | mapping |
|---|---|---|---|
| Mamba 2 SSD (Mamba 2, Falcon H1, Nemotron H, Bamba, Zamba 2) | add | scalar | q = C, k = B, v = dt x, g = dt A (the D skip and gate stay outside) |
| Gated DeltaNet (Qwen3 Next, Qwen3.5) | delta | scalar | g = the per head log decay, beta = the write strength |
| Kimi Delta Attention (Kimi Linear) | delta | channel | g per key channel |
| gated linear attention | add | channel | |
| lightning attention, retention | add | scalar | a fixed per head decay |
| DeltaNet, plain linear attention | delta or add | none | |

Shapes follow the models' code: q, k `[B, T, H, dk]`, v `[B, T, H, dv]`, g `[B, T, H]` or
`[B, T, H, dk]`, beta `[B, T, H]`, initial and final state `[B, H, dk, dv]`.

```python
import torch
from truestar.linattn import linear_attention

B, T, H, dk, dv = 2, 16, 2, 8, 8
q, k = torch.randn(B, T, H, dk), torch.nn.functional.normalize(torch.randn(B, T, H, dk), dim=-1)
v, g, beta = torch.randn(B, T, H, dv), -torch.rand(B, T, H), torch.rand(B, T, H)
o = linear_attention(q, k, v, g, beta, rule="delta")                       # Gated DeltaNet
o, state = linear_attention(q, k, v, g, rule="add", output_final_state=True)  # Mamba 2 SSD
```

## 2. Chunk size invariance, the proof

Cut the sequence into chunks of C steps (the last one padded with `k = v = 0`, `g = 0`, which leaves
the state unchanged and adds outputs that are cut off). Inside a chunk let `c_i = g_1 + ... + g_i`
(per head or per channel) and S the state before the chunk.

1. **Decay.** Unrolling `S_i = D_i S_{i-1} + k_i u_i^T` for i steps gives
   `S_i = e^{c_i} S + sum_{j <= i} (e^{c_i - c_j} * k_j) u_j^T`, where `*` scales the key's channels.
   This is the add rule with `u = v`, by induction on i. Every factor `e^{c_i - c_j}` with `j <= i`
   is at most 1 because every g is at most 0, and it is formed only where `j <= i`, so nothing
   overflows (a decay of -30 per step is tested).
2. **Output.** `o_i = scale * ((q_i * e^{c_i})^T S + sum_{j <= i} A_ij u_j)` with
   `A_ij = sum_d q_id k_jd e^{c_id - c_jd}`.
3. **Delta rule.** `S_i = (I - beta_i k_i k_i^T) D_i S_{i-1} + beta_i k_i v_i^T` equals
   `D_i S_{i-1} + k_i u_i^T` with the pseudo value `u_i = beta_i (v_i - (D_i S_{i-1})^T k_i)`. Using
   step 1 for `D_i S_{i-1}` (the sum stops at `j < i`) gives, for all i of the chunk at once,
   `(I + M) U = diag(beta) (V - Kc S)` with `M_ij = beta_i sum_d k_id k_jd e^{c_id - c_jd}` for `j < i`
   (zero otherwise) and `Kc_i = k_i * e^{c_i}`. `I + M` is unit lower triangular, so it is always
   invertible, and `U = Wv - Wk S` with `Wv = (I + M)^{-1} diag(beta) V` and
   `Wk = (I + M)^{-1} diag(beta) Kc`, which depend only on the chunk's own inputs.
4. **Next state.** Step 1 at `i = C`: `S' = e^{c_C} S + sum_j (k_j * e^{c_C - c_j}) u_j^T`.

Each step is an identity in real arithmetic, so one chunk step of length C equals C single steps,
and a chunking of any size is a composition of exact chunk steps: the outputs and the final state
are the same for every C, including C = 1 (the recurrence itself) and C >= T (one chunk). In float
arithmetic the products are summed in another order for each C, which is the only difference.

Measured (tests/test_linattn.py, float64, both rules, all three decay kinds, an initial state, 101
steps): every chunk size in 1, 2, 3, 7, 16, 64, 100, 128 equals the recurrence within 1e-13 of the
largest value; the measured spread was 2.6e-16 to 3.5e-15. Gradients for q, k, v, g, beta and the
initial state agree within 1e-11 (both rules, all decay kinds).

## 3. What finite precision does, measured

RTX 5070 Ti, strict float32 dots, B 2, T 2048, H 4, dk = dv = 128, scalar decay, per element error
(the kernel layer's measure, docs/KERNEL_IR.md section 7) against the float64 recurrence:

| rule, dtype | vs float64, chunk 16 / 32 / 64 | chunk pairs 16-32 / 16-64 / 32-64 | elements that differ between chunk sizes |
|---|---|---|---|
| add, float32 | 1.22e-6 / 1.39e-6 / 2.29e-6 | 1.43e-6 / 2.27e-6 / 1.51e-6 | 71% / 82% / 62% |
| delta, float32 | 1.41e-6 / 1.66e-6 / 2.14e-6 | 1.64e-6 / 2.03e-6 / 1.72e-6 | 74% / 84% / 66% |
| add, bfloat16 in and out | 3.89e-3 for all three | 5.5e-3 | under 1% (the output rounding hides most) |
| delta, bfloat16 in and out | 3.89e-3 for all three | 5.1e-3 to 6.3e-3 | under 1% |

So two libraries that pick chunk 16 and chunk 64 get other bits in most elements, about 2e-6 apart
in float32, which is the size of each one's own error against float64. Smaller chunks were closer
to float64 in every case measured. In float64 the chunked form differs from the sequential scan by
6.4e-16 to 8.0e-16 for chunk 1 to 128.

**Error along the chunk chain** (`chain_error`, T 16384, 1024 chunks of 16, float32, B 1, H 2,
dk = dv = 64): worst error per chunk, the least squares slope over the chunk index and the ratio of
the last quarter to the first quarter.

| rule | decay per step | worst | slope per chunk | last / first quarter | code |
|---|---|---|---|---|---|
| add | none | 1.0e-5 | 6.4e-9 | 7.0 | TS1062 |
| add | up to 0.01 | 1.1e-6 | 1.7e-11 | 1.02 | |
| add | up to 0.3 | 1.1e-6 | 1.9e-14 | 1.01 | |
| delta | none | 1.2e-6 | 1.5e-11 | 1.02 | |
| delta | up to 0.01 | 1.1e-6 | 7.2e-12 | 1.01 | |
| delta | up to 0.3 | 1.2e-6 | 6.2e-12 | 1.01 | |

Plain linear attention without decay is the one case that grows: its state is a sum of T outer
products with nothing forgetting the old rounding, so the error rises steadily along the chain
(7x over 16384 steps). Any decay, or the delta rule (which overwrites rather than adds), keeps the
error flat. `chain_error` reports TS1062 when the last quarter is above 4x the first.

## 4. The kernels

`triton_kernels.py`, two Triton kernels, both written from section 2:

* `_la_prep` (delta rule), one program per chunk and head: `M`, the inverse of `I + M` by forward
  substitution in registers, `Wk` and `Wv` stored as float32. All chunks run in parallel.
* `_la_fwd`, one program per block of value columns and head: walks the chunks in order, keeps its
  `[dk, BV]` slice of the state in float32 registers, and per chunk does five dots. The decays are
  applied as row scales after the dots, so q and k are the only key width operands (this halved the
  shared memory of the dk 128 case and made it compile).

Per key channel decay (gated linear attention, Kimi Delta Attention) runs the same two kernels since
2026-11-25 (`CHANNEL`): the intra chunk scores `A_ij = sum_d q_id k_jd exp(c_id - c_jd)` are not one
dot any more, so they are built one row i at a time from `k * exp(c_i - c)` masked to `j <= i` and
reduced over the key channels (every exponent is at most 0, so no overflow however strong the decay);
the prep kernel's `M` likewise with `j < i`; `q` takes `exp(c)` and `k` takes `exp(c_C - c)` as
elementwise scales before their dots, and the state decays per key row. Same deterministic config
(chunk 16, dims only), no atomics. Checked against float64 (tests/test_linattn.py,
`test_channel_decay_triton_*`: dk 16 to 128, decays down to -13 per step and channel, errors under
5e-6, bitwise run to run and row alone against in a batch; gradients through the chunked form).

Measured (`scripts/bench_linattn_channel.py`, `results/linattn_channel/bench_5070ti.json`, RTX 5070
Ti at 99% utilization from other jobs before and after, so absolute times carry noise; the two forms
interleave in 5 rounds; float32, forward, deterministic):

| shape (B, T, H, dk, dv), rule | chunked PyTorch ms | Triton ms | speedup | first call error vs float64 |
|---|---|---|---|---|
| GLA 1.3B like (1, 4096, 4, 256, 256), add | 460.6 | 22.0 | 20.9x | 1.6e-6 |
| GLA (4, 2048, 16, 64, 64), add | 301.5 | 1.62 | 186x | 7.6e-7 |
| KDA, Kimi Linear layer (1, 4096, 32, 128, 128), delta | 569.8 | 50.6 | 11.3x | 1.2e-6 |
| KDA (4, 2048, 16, 64, 64), delta | 218.7 | 4.43 | 49.4x | 1.0e-6 |

The per row score build costs C exps per key channel and row (as the PyTorch form's pair tensor
does) without materializing the `[C, C, dk]` tensor; it is the slow part of the channel kernel, and
a sub chunked tensor core form (as fla does) is the next step if a layer needs it.
`linear_attention(impl=None)` picks the kernels when they run the call and says what it ran in
`last_call()`; `impl="triton"` refuses the rest with TS1061, never a quiet switch.

**Launch config** (`triton_kernels.config`) depends on the call's dims only: chunk 16, 32 value
columns per program, 4 warps for a key width up to 64 and 8 for 128. The prep kernel always uses 4
warps. Measured on the RTX 5070 Ti over chunk 16, 32, 64, value blocks 16, 32, 64 and 4 or 8 warps
at T 4096 (add and delta, dk 64 and 128, B * H 8 and 32): the pinned config was the fastest of the
18 in 4 of 8 cases and within 1.05x to 1.71x in the others (worst: add, dk 128, B * H 8, 2.37 ms
against 1.39 ms for 16 columns). Chunk 64 with 64 columns was 11x to 21x slower than the fastest
config (the strict float32 dots spill registers). The GPU was shared with other runs during the
sweep, so single entries carry noise.

## 5. Determinism

* No atomics, no split along the sequence: every output element and state entry is computed by one
  program in a fixed order.
* The value block and the forward kernel's warp count do not change the bits (tested over 3 x 2
  configs, both rules). The prep kernel's warp count does (it sets the order of the substitution's
  reductions), so it is fixed in every mode.
* The chunk size changes the bits (section 3). `deterministic=True` (or None, following
  `torch.are_deterministic_algorithms_enabled()`) pins it to 16 and refuses another with TS1063.
* Since nothing reads the SM count, a row's result is independent of the GPU size, the batch it is
  in and the run. Measured 2026-11-24 with `scripts/linattn_fingerprint.py` (4 cases: SSD and
  Gated DeltaNet at T 4096 and 1000, ragged shapes, with and without decay): the outputs and final
  states were bitwise equal on an RTX 5070 Ti (70 SMs) and an RTX 5060 Laptop GPU (26 SMs), same
  Triton 3.7.1 and torch 2.11. A row alone and in a batch of 3, three simulated SM counts and two
  runs are bitwise equal in the tests. Other GPU architectures compile the same source to other
  instructions and are not covered (docs/CROSS_CHIP.md).

## 6. Verification and gradients

* Forward: the first call per shape, dtype, rule, decay kind and launch config runs the float64
  sequential recurrence on the same device and compares the output and the final state per element
  with the reduction floor. Tolerance: the kernel layer's base for the output dtype (float32 for
  float32 and float64 inputs, since the kernels compute in float32), TF32 when allowed, times
  `max(1, log2(T * dk * C) / 4)`. A mismatch raises `LinAttnMismatchError` (TS1060); a test
  perturbs one element of one step by 1e-3 of the largest output and is caught, and one breaks the
  chunked form by 0.1% on the last step and is caught. Measured errors were 4e-7 to 2.1e-6 in
  float32, against tolerances near 1e-4.
* Backward: the autograd gradient of the chunked PyTorch form at the same chunk size (state in
  float32, float64 for float64 inputs). There is no fused backward kernel yet. In float64 these
  gradients equal the recurrence's (section 2). `check_gradients` compares the op's gradients for
  every input with the float64 recurrence's; on CUDA in float32 both rules pass.

## 7. Speed

RTX 5070 Ti, float32 inputs, forward, median ms (triton.testing.do_bench), every Truestar row
checked against float64 first. Sequential is the recurrence one step at a time in float32 on the
GPU (the models' own slow path). Eager chunked is `chunked.py` with chunk 64, written from the math.

| shape (B, T, H, dk, dv) | sequential | eager chunked | Truestar, strict float32 | Truestar, TF32 dots |
|---|---|---|---|---|
| Mamba 2 2.7B layer, SSD (1, 4096, 80, 128, 64) | 437 | 9.97 | 6.13 (71x, 1.6x) | 3.47 |
| Qwen3 Next layer, Gated DeltaNet (1, 4096, 32, 128, 128) | 632 | 12.1 | 5.38 (117x, 2.3x) | 3.17 |
| Gated DeltaNet (4, 2048, 16, 64, 64) | 440 | 7.01 | 0.76 (580x, 9.2x) | 0.66 |
| SSD (4, 2048, 16, 64, 64) | 296 | 7.28 | 0.47 (629x, 15.5x) | 0.38 |

In brackets: times faster than sequential and than eager chunked. The GPU was shared with other
agents' jobs during these runs, which only ever adds time, so each entry is the minimum of three
runs of the script (single runs were up to 15x slower in a row another job hit). The strict float32 rows are the deterministic config; TF32 dots are opt in (`allow_tf32=True`) and
checked against the TF32 tolerance. The single sequence layers with dk 128 are bound by the FMA
dots of strict float32; float16 and bfloat16 tensor core dots are not used yet.

## 7b. Metal (Apple GPUs)

`metal_kernels.py` has the same two kernel split for MPS tensors, written in Metal from section 2:
`la_prep` (delta rule) per chunk and head, and `la_fwd` per block of value columns and head, the
state slice in threadgroup memory, chunk 16, every sum a serial loop in index order by one thread.
`linear_attention(impl=None)` picks them for MPS tensors with no or scalar decay and dk up to 128
(dv up to 256); `impl="metal"` refuses the rest with TS1061. 16 bit inputs are widened to float32
on the device. The gradient is the chunked form's, as for the Triton kernels.

Before 2026-11-25 every MPS call failed: the first call check ran the float64 recurrence on the
inputs' device, which has no float64. The check now copies to the CPU first (in two steps: MPS
`to("cpu", torch.float64)` in one call returns zeros on torch 2.14, docs/METAL.md).

Mac mini M2 (10 core GPU, torch 2.14.1), forward, float32, median ms over 30 calls after warmup,
every Metal row checked against float64 first (errors 3.6e-7 to 1.2e-6):

| rule, decay, (B, T, H, dk = dv) | chunked form on MPS | Metal kernels | chunked form on the M2 CPU |
|---|---|---|---|
| add, none, (1, 1024, 8, 64) | 6.88 | 2.19 (3.1x) | 5.18 |
| add, none, (2, 4096, 8, 64) | 42.4 | 8.73 (4.9x) | 47.5 |
| add, scalar, (1, 1024, 8, 64) | 7.15 | 2.50 (2.9x) | 5.14 |
| add, scalar, (2, 4096, 8, 64) | 42.4 | 12.8 (3.3x) | 47.2 |
| delta, none, (1, 1024, 8, 64) | 30.4 | 2.47 (12.3x) | 10.7 |
| delta, none, (2, 4096, 8, 64) | 268.6 | 16.5 (16.3x) | 86.1 |

The value block width (16 columns, the fastest of 8, 16, 32 and 64 measured) does not change the
bits (tested at 4, 16 and 64); the outputs repeat bit for bit run to run, and a batch entry alone
has the same bits as in a batch of 3 (tests/test_linattn.py). No SIMD group matrices yet.

## 8. Importer hook (refusal by name)

`truestar.linattn.refusal_lifted(kind, class_name)` is True when `coverage.LAYERS` maps the class to
a rule this package verifies and the importer registered a lowering for it. Since P60 the lowerings
of section 10 are registered, so it is True for `Mamba2Mixer`, `FalconH1Mixer`, `BambaMixer`,
`Zamba2MambaMixer` and `Qwen3_5GatedDeltaNet`, and False for every other class.

## 9. Limits (2026-11-24)

* Per key channel decay runs the Triton kernels since 2026-11-25 (section 4) with a per row score
  build (CUDA cores, not tensor cores); no Metal kernel for it.
* 16 bit tensor core dots for `q k^T` (the one dot whose operands are the 16 bit inputs, exact
  products in float32) were tried on 2026-11-25 and not shipped: bfloat16 and float16 inputs at the
  four speed shapes of section 7 ran 0.92x to 1.03x of the float32 dot (RTX 5070 Ti, shared), with
  the same errors; the kernel is bound by its sequential state dots, which take the float32 state.
* No fused backward: gradients come from autograd through the chunked PyTorch form.
* Head dims up to 256; dk 256 was not measured for speed.
* Mamba 3's complex valued state and MIMO recurrence are not covered.
* No importer lowering of the Hugging Face modules yet (section 8): models are still refused.

## 10. Importer lowering of Hugging Face layers (P60, 2026-11-24)

Code: `src/truestar/ir/hf_linattn.py` (the lowerings), `src/truestar/ir/linattn_ops.py` (the IR
ops), `src/truestar/linattn/torch_op.py` (`torch.ops.truestar.linear_attention`). Tests:
tests/test_hf_models.py, the `linear_attention` cases of tests/test_autodiff.py, test_forward.py and
test_batched.py. Numbers: `scripts/bench_linattn_import.py`, saved in `results/linattn_import/`.

In transformers 5 every Mamba 2 SSD layer calls the module function `mamba2_chunk_scan` and every
Gated DeltaNet layer `torch_chunk_gated_delta_rule`. `import_module` and `export.export` replace that
function during torch.export only (`hf_linattn.lowered`) by one written from the same definition:
the time step softplus and clamp, the group repeat of B and C, the D skip, the head repeat and l2
norm of q and k and the float32 casts are transformers' own torch ops in the same order, and the
recurrence is `torch.ops.truestar.linear_attention` (SSD: rule add, q = C, k = B, v = dt x,
g = dt A; Gated DeltaNet: rule delta, scale 1/sqrt(dk)). The importer turns it into the IR op
`linear_attention`: reference the float64 sequential recurrence, reverse rule
`linear_attention_vjp` and forward rule `linear_attention_jvp` (references: autograd and forward AD
through the float64 recurrence), batching by the exact per element loop, compiled as a library step
that runs section 4's kernels on CUDA and the chunked form on the CPU, checked on its first call.

Still refused, with the reason in the message: a class with no lowering (lightning attention,
mLSTM, the layers of Qwen3.5 MoE and Granite 4 hybrids; Kimi Delta Attention, Qwen3 Next and
Nemotron H are lowered since 2026-11-28), a transformers without the module function (4.48) and a
program exported without the lowering. A call with an initial recurrent state or a final state
request (generation with a cache) was refused with TS1150 until 2026-11-28 and is lowered since
(section 13), Kimi Delta Attention's since 2026-12-08 (section 17).

Measured, transformers 5.24.0 (from a local wheel on the ts env), torch 2.11, CPU, test configs of
`testing_hf.LOWERED_2026`:

| family | before | layers lowered | fp64 vs eager PyTorch | grad vs torch.autograd |
|---|---|---|---|---|
| Mamba 2 | refused TS942 | 2 | 6.4e-16 | 5.4e-16 |
| Falcon H1 | refused TS942 | 2 | 4.1e-16 | 1.9e-16 |
| Qwen3.5 | refused TS941 | 1 | 3.1e-16 | 4.7e-16 |
| Bamba | refused TS942 | 1 | 4.3e-16 | 3.4e-16 |
| Zamba 2 | refused TS942 | 2 | 4.6e-16 | 3.3e-16 |

All five compile on the CPU in float32 with no float64 fallback and export a verified artifact.

Speed, forward, float32, batch 4, 256 tokens, the test model, median of 10 calls after the checked
first call; eager is transformers' own PyTorch path (mamba_ssm, causal_conv1d and fla are not
installed, so this is not transformers' fastest mode), TF32 off on both sides. CUDA: RTX 5070 Ti,
0% utilization before and after the run (the GPU is shared, so single numbers carry noise).

| family | CPU eager / Truestar ms | CPU speedup | CUDA eager / Truestar ms | CUDA speedup |
|---|---|---|---|---|
| Mamba 2 | 4.71 / 11.94 | 0.39x | 2.60 / 2.21 | 1.18x |
| Falcon H1 | 409.0 / 165.1 | 2.48x | 17.5 / 25.0 | 0.70x |
| Qwen3.5 | 4.78 / 18.36 | 0.26x | 3.67 / 7.14 | 0.51x |
| Bamba | 4.60 / 18.12 | 0.25x | 2.87 / 6.24 | 0.46x |
| Zamba 2 | 6.89 / 21.18 | 0.33x | 3.61 / 8.03 | 0.45x |

So the lowering closes the coverage gap but is not a speed win at these tiny widths (32 wide
models, the whole program is a few ms of small kernels, and the per call overhead of the compiled
executor dominates); Falcon H1's default layer (128 heads, state 256) is the one large recurrence,
2.5x faster than transformers on the CPU. Larger layers are measured in section 7.

**Remeasured 2026-11-25 after the automatic CUDA graph** (docs/COMPILER.md, Automatic graphs: an
ordinary compiled call is replayed from a verified CUDA graph from its second call):
`scripts/bench_linattn_import.py --device cuda --skip-accuracy`, one Modal NVIDIA L4, torch 2.11.0,
transformers 5.24.1, same shapes (batch 4, 256 tokens, float32, TF32 off), median of 10 calls:

| family | CUDA eager / Truestar ms (L4) | CUDA speedup |
|---|---|---|
| Mamba 2 | 5.41 / 0.389 | 13.9x |
| Falcon H1 | 44.95 / 29.33 | 1.53x |
| Qwen3.5 | 6.75 / 0.530 | 12.7x |
| Bamba | 5.65 / 0.527 | 10.7x |
| Zamba 2 | 7.46 / 0.601 | 12.4x |

The CUDA gap of the table above was the compiled executor's per launch host cost, which the
automatic graph removes; the linear attention kernels were never the slow part. The eager side runs
without graphs (transformers' own PyTorch path, no mamba_ssm, causal_conv1d or fla), so these numbers
compare a graphed program against an ungraphed eager model. Falcon H1 is GPU bound at its default
layer size.

The CPU gap was profiled (`scripts/profile_decodeperf.py --cases linattn --device cpu`, the desktop
CPU, same shapes): Mamba 2 4.64 ms eager against 8.84 ms compiled, Qwen3.5 5.39 against 16.0 ms.
About half of Mamba 2's compiled call is the chunked PyTorch form of the recurrence (2.5 ms per layer:
16 chunks of 16 steps, a Python loop of small matrix products) and the rest is 35 generated CPU
kernels of about 0.1 ms each; Qwen3.5 is dominated by its 51 CPU kernels. A larger CPU chunk would
cut the loop but changes the bits of every CPU linear attention program (the chunk is part of the
summation order, section 4), so it was not changed here; nor were the CPU kernels. Not shipped.

**Batched chunk form on the CPU (2026-11-25).** Only the state is sequential. `chunked` now runs
every product that does not need the state of its own chunk once for all chunks as one batched
product: rule `add` keeps no product in the chunk loop (the state update `exp(c_C) S + K^T V` is an
elementwise multiply add on a batched `K^T V`), rule `delta` keeps 2 of 4 (`Wk S` and `K^T U`), and
the outputs `q S + A U` are one batched product after the loop. The chunk (16) and every operation
are those of the plain loop, in the loop's order, with the same per matrix shapes and layouts (a
column major `U` piece stays column major in the stack). The bits are the loop's: the BLAS chooses
its batched kernel by the batch count too, and for some shapes (float64 with a 256 wide key at
chunk 16) the batched product rounds differently, so equality is never assumed. The first call of
each signature (shapes, strides, dtypes, rule, chunk, thread count) runs both forms and compares
them bit for bit; a signature that matched runs the batched form afterwards, one that did not keeps
the loop. Calls under autograd run the loop, so gradients are unchanged. Measured on 216 cases
(both rules, three decays, float32, float64 and bfloat16, six shapes, chunks 16 and 64): 210 bitwise
equal, the 6 others are the float64 dk 256 chunk 16 cases, which keep the loop. Tests:
`test_batched_chunk_form_*` and `test_tracked_calls_run_the_loop` in tests/test_linattn.py.

Measured with `scripts/bench_linattn_cpu_ab.py` (the desktop CPU, 12 threads, shared with other
jobs; eager, loop and batched interleaved in 15 rounds, best of 3 per round, median over rounds;
batch 4, 256 tokens, float32, `results/linattn_import/cpu_ab.json`); the compiled outputs of both
arms are bitwise equal in every family:

| family | eager ms | compiled, loop ms | compiled, batched ms | gain | against eager |
|---|---|---|---|---|---|
| Mamba 2 | 7.30 | 10.09 | 7.41 | 1.36x | 0.98x |
| Qwen3.5 | 8.28 | 17.94 | 17.14 | 1.05x | 0.48x |
| Bamba | 6.64 | 15.08 | 13.24 | 1.14x | 0.50x |
| Zamba 2 | 9.51 | 18.82 | 15.94 | 1.18x | 0.60x |
| Falcon H1 | 432.9 | 223.6 | 197.3 | 1.13x | 2.19x |

Mamba 2 on the CPU is now at parity with eager (it was 0.39x to 0.53x); the rest of its compiled
call and most of Qwen3.5's is the generated CPU kernels (about 0.1 ms each), not the recurrence.
Not tried: a numba kernel for the chunk loop (its own summation order would change the bits).

Gaps found (not fixed here):

* Falcon H1 on CUDA at the test shape (batch 3, 6 tokens): the Triton kernel's own float64 check
  refuses (TS1060): state width 256 with per step decays down to -12.8, the float32 state is
  1.2e-4 off float64 against a tolerance of 7.3e-5. In isolation (dk 256, decays to -13) the kernel's
  state error is 3.8e-5 against 1.1e-5 for the chunked form, so the kernel's decay arithmetic loses
  more at strong decay (hypothesis, not proven: the exponent is a difference of two large float32
  running sums). The test expected the loud refusal (`testing_hf.LOWERED_CUDA_GAPS`). Fixed and proven on
  2026-11-30, section 15 (the hypothesis was right).
* Two in place writes through one view (Qwen3.5's rotary sections) import exactly now, but the
  compiled CPU program of a small module with that pattern is refused by its first call check; the
  Qwen3.5 model itself passes its checks on CPU and CUDA.
* A `slice_scatter` with a step other than 1 is a kernel only when it writes one entry; the real
  Qwen3.5 rotary sections (11 entries) fall back to the float64 reference for that op.

## 11. Decode step kernel and the hybrid model gap, 2026-11-27 (L4 numbers partly pending)

The premise that the imported hybrid families run 0.45x to 0.70x of transformers eager on CUDA (the
section 10 table measured before the automatic CUDA graph) is out of date. A Modal L4 smoke run on
2026-11-27 (`scripts/bench_linattn_gap.py`, 3 rounds of 2 calls, so not a valid median under the
benchmark rules; transformers 5.24.1, torch 2.11, fla-core 0.6.0 installed, TF32 off in torch) gave,
batch 4, 256 tokens, float32, forward:

| family | transformers eager ms | Truestar ms | speedup | Truestar bitwise run to run |
|---|---|---|---|---|
| Mamba 2 (pure PyTorch eager, no mamba_ssm) | 5.70 | 0.309 | 18.4x | yes |
| Qwen3.5 (eager calls fla's chunk kernel, since fla is installed) | 5.88 | 0.511 | 11.5x | yes |

The other families, the torch.compile max autotune baseline and the 20 round medians are pending
(Modal credit exhausted on 2026-11-27 before the full run).

Op level, same smoke run (CUDA graph replay, microseconds; error = largest error against the float64
recurrence relative to its largest value; fla's float32 dots are TF32):

| shape (B, T, H, dk, dv), rule | Truestar strict | Truestar TF32 | fla | error Truestar / Truestar TF32 / fla |
|---|---|---|---|---|
| Qwen3.5 zoo layer prefill (4, 256, 4, 8, 8), delta | 46.4 | 44.7 | 76.2 | 2.2e-7 / 1.5e-3 / 1.6e-3 |
| Qwen3.5 class prefill (2, 2048, 16, 128, 128), delta | 5602 | 3175 | 2707 | 5.2e-7 / 1.9e-3 / 1.9e-3 |
| Qwen3.5 zoo layer decode, chunk kernels (4, 1, 4, 8, 8) | 27.1 | 26.2 | 18.4 | 7.7e-8 / 1.7e-3 / not comparable |
| Qwen3.5 class decode, chunk kernels (2, 1, 16, 128, 128) | 51.3 | 43.3 | 23.7 | 3.9e-7 / 1.3e-3 / not comparable |

(The smoke run passed beta to fla's fused recurrent kernel positionally, where fla 0.6 takes `gk`, so
its decode errors are not comparable; the script now passes keywords.) So Truestar wins the zoo
shapes and loses to fla at the realistic Gated DeltaNet width: 1.17x slower with TF32 dots, 2.07x
slower in strict float32 (fla has no strict float32 mode), and 1.5x to 2.2x slower on one token
decode, where the chunk kernels pad the token to a chunk of 16 and the delta rule launches two
kernels.

What was added:

* `_la_step` (triton_kernels.py): the recurrence one step at a time, one launch, the state slice in
  float32 registers, every sum over the key width in one fixed order set by the dims and warps.
  Checked against float64 on its first call like the chunk kernels; tests
  `test_decode_step_kernel_matches_float64_and_is_bitwise_stable` (both rules, three decays, three
  shapes, decays down to -3 per step, errors under 1e-5, bitwise run to run and for a row alone
  against in a batch), `test_decode_steps_chain_like_one_long_call` (40 chained steps against the
  float64 recurrence of all 40) and `test_decode_step_gradients_against_float64`. It is OFF by default
  (`STEP_MAX_T = 0`): its speed against the chunk kernels has not been measured on an idle GPU, and a
  run on the busy desktop GPU (99% used by other jobs, numbers not valid) did not show a win. Not
  shipped as the default until measured.
* `linear_attention` skips the autograd node when no input needs a gradient (same kernels, same bits,
  less host time per call).

Model level decode of an imported hybrid was open here (no transformers model with a cache was
imported, so the recurrent state path had no end to end caller); section 13 closes it.

Commands for the pending rows (an idle L4, inside a quiet window):

    python scripts/bench_linattn_gap.py --part all --rounds 20 --inner 5 --warm 0.5 --model-nofla --out results/linattn_import/gap_l4.json
    python scripts/bench_linattn_decode_ab.py --rounds 20

## 12. Two pass prefill, 2026-11-28 (verified, speed not measured yet)

Why: at the Gated DeltaNet width of section 11 the one pass kernel `_la_fwd` runs 128 programs
(4 blocks of value columns times 32 batch and head pairs), each walking 128 chunks with five dots
per chunk, so most of the GPU waits on a chain that is five dots long per chunk. Only two of the
five dots need the state of the chunk before.

What was added (`triton_kernels.py`, `linear_attention(..., passes=2, carry=...)`):

* `_la_carry`, pass 1, one launch, one program per (block of value columns, batch and head), the
  chunks in the fixed order 0, 1, 2, ...: per chunk the pseudo values `U = Wv - Wk S` (delta rule;
  written over `Wv` in the scratch buffer) and the next state `S' = exp(c_C) S + (k * exp(c_C - c))^T U`.
  Nothing else is sequential.
* `_la_emit`, pass 2, one program per (chunk, block of value columns, batch and head), every chunk
  at once: the intra chunk scores `A`, then `o = scale ((q * exp(c)) S + A U)`. No program of this
  pass reads what another one writes.
* What pass 1 leaves of the state for pass 2 is the `carry`. `"state"`: the state entering every
  chunk, `4 B H ceil(T / C) dk dv` bytes (256 MiB at B 2, T 2048, H 16, dk = dv = 128, chunk 16),
  and pass 1 is two dots per chunk. `"proj"`: the query projection `(q * exp(c)) S`, a buffer of
  the output's size in float32 (32 MiB at that shape), and pass 1 is three dots per chunk. The
  default is `"proj"`: its memory does not grow with `dk`, and no call is refused for its size.
  `"state"` runs when a call names it and is refused (TS1061) above `STATE_SCRATCH_MAX` (1 GiB).
  The carry is never picked from the batch or the length, so the bits depend on the inputs only.
* The delta rule's `_la_prep` is unchanged and runs first, as before.

Bits (tests/test_linattn.py, `test_two_pass_*`, RTX 5070 Ti, Triton 3.7.1):

* Every dot of the two pass kernels has the shape and operands of the same dot in `_la_fwd`, and
  the results are the same bits: with no decay and with a per head decay the output and the final
  state of `passes=2` equal `passes=1` bit for bit, in strict float32 for float32, float16 and
  bfloat16 inputs and with TF32 dots for float32 inputs, both rules, at key widths 48, 64 and 128
  (the per head decay also at 4, 8, 17 and 256 in strict float32). The two carries give the same
  bits there too.
* With a per key channel decay the sums over the chunk and the key channels (`tl.cumsum`, `tl.sum`)
  run in the layout Triton gives each kernel, so the two pass outputs equal the one pass outputs
  to rounding, not to the bit (largest difference 1.7e-7 of the largest output at dk = dv = 64 and
  128), and at key widths 4, 8 and 17 with the add rule the two carries differ from each other in
  the last place as well. Each kernel and carry is bitwise stable on its own (run to run, a row
  alone against in a batch), and all agree with float64 alike.
* The value blocks and warps of both passes (`TILES`) do not change the bits (six tiles, dk = dv =
  64 and 128, per head and per channel decay).
* Run to run, a row alone against in a batch, the batch cut into parts, and three simulated SM
  counts: bitwise equal. `deterministic=True` pins chunk 16 and refuses another (TS1063).
* Chunk sizes 16, 32 and 64 agree with float64 and with each other to under 2e-5 per element, and
  the error does not grow over 4096 steps (same bounds as the one pass tests).

Against float64 at the section 11 shape (2, 2048, 16, 128, 128), delta rule, largest error relative
to the largest reference value (`scripts/bench_linattn_prefill.py --dry`, which times nothing):
5.2e-7 strict float32 and 1.9e-3 with TF32 dots for float32 inputs, the one pass kernel's numbers to
every digit; bfloat16 inputs 2.0e-3 strict (the rounding of the 16 bit output) and 2.8e-3 with TF32;
float16 inputs 2.5e-4 and 1.4e-3. The first call check, its tolerance and the gradient (autograd
through the chunked form) are those of section 6. A strict call no longer marks the TF32 call of
the same shapes as checked (the dot precision is part of the check's signature since this change).

Status: **off by default** (`TWO_PASS_MIN_T = 0`). The desktop GPU was at 99% from other jobs on
2026-11-28 and no Modal credit was left, so no time was measured, and nothing here claims the two
pass kernels are faster. `TILES` holds the one pass kernel's measured tile (32 value columns, 4
warps up to a key width of 64, 8 above) for both passes as a starting point, not a tuned choice:
the sweep below picks the tiles for dk = dv = 64 and 128, strict and TF32. If the A/B shows a win,
set `TWO_PASS_MIN_T` (calls of at least that many steps then run two passes; for no decay and a per
head decay that changes no bits).

Commands for the quiet window (idle GPU; on the desktop under an exclusive GPU lock; fla-core 0.6.0
installed for the fla arm, else that arm is skipped and says so):

    python scripts/bench_linattn_prefill.py --rounds 20 --inner 5 --warm 0.5 --out results/linattn_prefill/ab.json
    python scripts/bench_linattn_prefill.py --sweep --shapes gdn_real,gdn_64,ssd_real,ssd_64 --rounds 20 --inner 5 --warm 0.25 --out results/linattn_prefill/sweep.json
    python scripts/bench_linattn_gap.py --part op --shapes gdn_real,ssd_real,gdn_zoo,ssd_zoo --rounds 20 --inner 5 --warm 0.5 --out results/linattn_import/gap_op_2pass.json
    python scripts/bench_linattn_decode_ab.py --rounds 20

The first prints, per shape and input dtype, the one pass kernel, both carries (strict and TF32)
and fla, each as the whole call and replayed from a CUDA graph, with the error against float64, a
bitwise repeat and the roofline numbers. `--dry` runs every arm and check once and times nothing.

Limits and notes:

* A value that is not finite (nan, inf) at step t makes step t's outputs of that value column not
  finite, and also the earlier steps of the same chunk (the masked scores multiply it by zero). No
  other value column and no earlier chunk is touched. The one pass kernel and the chunked PyTorch
  form behave the same; the sequential recurrence does not reach back.
* The scratch buffers are indexed with 32 bit offsets. A call whose buffers would pass 2^31
  elements is refused (TS1061) in both the one pass and the two pass path; before this change the
  one pass delta path had no such check.
* No fused backward, as before.

### Design note: a recurrent state cache in the importer

Built on 2026-11-28, see section 13 (the four steps of the note as written before: a second
PyTorch op, an IR op with two results, the Mamba 2 state transpose, and a caller that exports the
model with its cache as inputs and outputs).

## 13. Decoding with a recurrent state: imported hybrids generate token by token, 2026-11-28

Code: `src/truestar/ir/hf_cache.py` (the cached import and the decoder), `src/truestar/ir/hf_linattn.py`
(the cached lowerings), `src/truestar/ir/linattn_ops.py` and `src/truestar/linattn/torch_op.py` (the
op with a state). Tests: tests/test_hf_cache.py, the `state` tests at the end of tests/test_linattn.py,
the `linear_attention_state` cases of tests/test_autodiff.py, test_forward.py and test_batched.py.

Before this, nothing imported a transformers model run with a cache, so an imported Mamba 2,
Qwen3.5, Bamba, Zamba 2 or Falcon H1 could only recompute the whole sequence for every new token,
and the kernels' `initial_state` and final state had no caller above the op.

```python
from truestar.ir import hf_cache
dec = hf_cache.import_decoder(model, example_ids)      # a transformers causal LM, ids [B >= 2, T]
dec.compile("cuda", "float32")                          # or leave it: the float64 reference runs
tokens = dec.generate(prompt_ids, max_new_tokens=64)    # greedy, the prompt once, then one token per step
logits, states = dec.run_prefill(prompt_ids)            # or drive it yourself
logits, states = dec.run_step(next_ids, states)
```

**The op.** `torch.ops.truestar.linear_attention_state(q, k, v, g, beta, s0, rule, scale)` returns
`(o, S)`: the recurrence of section 1 started from `s0` (None: zeros; it enters before the first
step's decay) and the state after the last step, `[B, H, dk, dv]` in float32 (float64 for float64
operands). The IR op `linear_attention_state` defines two values:

| part | what it is |
|---|---|
| shape rule | `o` has v's type, `S` is `[B, H, dk, dv]`; an `s0` of another shape or dtype is refused |
| reference | the float64 sequential recurrence, which returns both |
| reverse mode | `linear_attention_state_vjp(q, k, v, g, beta, s0, do, dS) wrt=i`, i from 0 to 5 (5 is the state); either cotangent may be absent, so a program that reads only the state still differentiates. The pass hands an op with several differentiable results one cotangent per result (`autodiff.MULTI_RULES`, the path control flow already used) |
| forward mode | `linear_attention_state_jvp`, 6 operands and 6 tangents, the tangents of `o` and `S` |
| batching | the exact per element loop, as for `linear_attention` |
| compiled | library steps (compiler/runtime.py): the Triton kernels with their initial and final state on CUDA, the chunked form on the CPU, autograd and forward AD through the chunked form at chunk 16 for the derivative ops. The first run check covers both results at the op's own tolerance |

**The lowerings.** A layer with a cache makes three kinds of calls, and each is one
`linear_attention_state`:

* the prompt: `mamba2_chunk_scan(..., return_final_states=True)` or
  `torch_chunk_gated_delta_rule(..., output_final_state=True)`, no initial state;
* more than one token from a state: the same functions with `initial_states` / `initial_state`;
* one token from a state: `mamba2_selective_state_update` (which writes the new state into its
  argument) or `torch_recurrent_gated_delta_rule`. These two are replaced during export as well,
  so a decode step is the same verified recurrence with T = 1 and not a second formula.

Mamba 2 keeps its state as `[B, H, head_dim, state_size]`, the transpose of the op's
`[B, H, dk = state_size, dv = head_dim]`; the lowering transposes on the way in and out. Its state
enters before the first step's decay exactly as `s0` does (confirmed against transformers' own
cached forward in float64, table below). The one token SSD function takes dt as
`[B, H, head_dim]` and A as `[H, head_dim, state_size]`, one value per head expanded; the lowering
reads the per head log decay at channel 0 and refuses another layout (TS1150). Gated DeltaNet's
state is the op's layout already.

**The caller.** transformers' cache is a Python object, which torch.export does not take as an
input. `hf_cache` exports two modules around the model's own forward with `use_cache=True`:

* `prefill(ids [B, T]) -> (logits, *states)`;
* `step(ids [B, 1], *states) -> (logits, *states)`, with a `DynamicCache` rebuilt from the state
  tensors before the call and read back after it.

The states are the cache's tensors in a fixed order (`CachedDecoder.slots`): per layer the keys and
values of an attention layer, the convolution state (the last `conv_kernel` inputs of the causal
convolution) and the recurrent state. B is symbolic in both programs, T in the prefill, and the KV
length S in the step (keys and values come back one token longer), so one step program serves
every position, batch and cache length. Positions come from S inside the program (`arange(1) + S`).
Nothing in this is special to the recurrent layers: Llama, GPT 2 and Qwen3 (attention only) import
the same way with their keys and values as the states (3.0e-16 to 4.0e-16 against transformers'
cached forward in float64; `test_plain_attention_decoders_import_with_their_kv_cache`).

What the importer needed for this, each usable on its own:

* a slice with symbolic bounds (`x[..., -k:]` of a dim of T, the first T of T + k - 1, the last T)
  as a read at computed positions, taken only when torch.export proved the length the bounds
  give for every size in the dim's range (no clamping);
* a symbolic size as a number next to a tensor (`arange(T) + S`), as `dim_scalar`;
* negation of a symbolic size, and the dynamic shapes of a `*args` parameter;
* the fake kernels of both PyTorch ops no longer use `empty_like` (its stride rules put guards on a
  symbolic T that torch.export cannot prove; the forward without a cache now exports with a
  symbolic T too);
* `repeat_kv` (the grouped KV head repeat) is, during these exports only, the read of head
  `i // n_rep` it is documented to equal: its `expand` and `reshape` ask torch.export a question
  about strides that it cannot answer for a symbolic length.

**Measured** (transformers 5.24.0, torch 2.11, the desktop CPU, the configs of
`testing_hf.LOWERED_2026`; tests/test_hf_cache.py asserts every row):

float64, the reference of the two programs against transformers' own cached forward called as
`generate` calls it (batch 3, a prompt of 5, then 6 single token steps; the import saw batch 2 and 6
tokens), largest error relative to the largest reference value:

| family | state tensors (recurrent, convolution, keys and values) | logits | every state tensor |
|---|---|---|---|
| Mamba 2 | 2, 2, 0 | 5.8e-16 | 1.3e-15 |
| Falcon H1 | 2, 2, 4 | 3.6e-16 | 5.5e-16 |
| Qwen3.5 | 1, 1, 2 | 4.5e-16 | 3.5e-16 |
| Bamba | 1, 1, 2 | 3.8e-16 | 3.2e-16 |
| Zamba 2 | 2, 2, 2 | 3.9e-16 | 5.5e-16 |

float32, compiled for the CPU, greedy decoding of 12 new tokens after a prompt of 7 at batch 3
against `model.generate(..., use_cache=True)` in float32 (no end of sequence stop):

| family | tokens equal | largest logit difference | smallest gap between the top two logits | second decode, same bits | a row alone, same tokens |
|---|---|---|---|---|---|
| Mamba 2 | 36 of 36 | 7.7e-7 | 1.3e-2 | yes | yes |
| Falcon H1 | 36 of 36 | 6.2e-8 | 1.6e-4 | yes | yes |
| Qwen3.5 | 36 of 36 | 4.6e-8 | 2.7e-4 | yes | yes |
| Bamba | 36 of 36 | 6.0e-8 | 1.3e-3 | yes | yes |
| Zamba 2 | 36 of 36 | 7.5e-8 | 1.3e-3 | yes | yes |

The gap is at least 2600 times the difference in every family, so equal tokens is a real check and
not a tie broken by luck; the test asserts a factor of 4. No step of either program falls back to
the float64 reference. CUDA: the same check exists
(`test_compiled_cuda_decode_equals_transformers_cached_generate_token_for_token`, with Falcon H1
expected to be refused by TS1060 as in section 10, and `test_state_op_compiled_on_cuda_runs_the_kernels_and_chains`
for the op on the Triton kernels) but had not run when this was written: the desktop GPU's lock
queue did not reach it on 2026-11-28. Nothing here claims a CUDA result. The command:

    python -m pytest -q -n 1 tests/test_hf_cache.py tests/test_linattn.py -k "compiled_cuda or state_op_compiled_on_cuda"

A real checkpoint, `scripts/linattn_decode_checkpoint.py` on tiiuae/Falcon-H1-Tiny-90M-Instruct
(91.1 M parameters, 24 layers, each a Mamba 2 SSD mixer of 24 heads with state 64 next to grouped
query attention with 8 heads on 2 KV heads; 96 state tensors; the folder is local, nothing is
downloaded by Truestar):

| check | result |
|---|---|
| float64, prefill and 3 steps against transformers' cached forward, logits and all 96 states | 6.5e-15 |
| float32 on the CPU, 24 new tokens against `generate` | equal, token for token |
| largest logit difference, smallest top two gap | 5.0e-5, 4.7e-2 |
| second decode | same bits |
| the text both produce after "The capital of France is Paris. The capital of Italy is" | " Rome, and the capital of Spain is Madrid." and on |
| import, then compile and first (checked) decode | 40 s, 139 s (one linear_attention_state op per layer in each program, no fallback) |

**Found on the way.**

* `generate` passes `position_ids` to every model whose forward takes them, and Bamba's forward
  numbers the tokens of a call from 0 when they are missing. A cached call written by hand without
  them (`model(input_ids=next, cache=cache)`) therefore rotates the new token as position 0 and is
  7.7e-4 off Bamba's own forward without a cache on the test model, while `generate` is right. The
  two programs call the model as `generate` does (positions counted from the KV length), so the
  import follows `generate`, not the bare call. The other four families give the same result
  either way.
* torch.export could not export any of the five families with a symbolic sequence length before
  this change (the fake kernel's `empty_like` and `repeat_kv`, see above), cache or no cache.
* The recurrent state of the Falcon H1, Zamba 2 and Bamba test models moves the next token's
  logits by only 2.0e-8 to 1.8e-7 when it is zeroed (their SSD layers write little into the
  residual stream at these sizes), so the tests compare every state tensor with transformers'
  cache directly and do not rely on the logits alone.

**Limits.**

* The prefill program takes prompts of at least the widest convolution state (4 tokens for every
  family here): the cache pads a shorter prompt in a Python branch on the length, which one program
  with a symbolic T cannot hold. `import_decoder` says so for a short example, and the program's
  dim range refuses a short prompt.
* The step program is one token per row. More than one token from a state (a second prompt
  chunk) is lowered and checked at the function level, but no program is exported for it.
* Caches whose layers hold more than these tensors (sliding window, static, quantized, offloaded,
  recorded past) are refused by name (TS1150).
* `generate` is greedy (argmax, the first maximum on a tie). Sampling ops exist in the IR
  (docs/LLM.md) but are not wired in here.
* The KV cache grows by concatenation, as transformers' `DynamicCache` does: every step copies the
  keys and values. The fixed capacity and paged caches of docs/LLM.md are not used by this path.
* Falcon H1 on CUDA: refused by the kernel's own check (TS1060) until 2026-11-30; section 15 fixed the cause.
* Every new KV length is a new shape for the attention kernels of the step program, checked on
  first sight; a decode over lengths already seen skips those checks.
* Speed is not measured (the GPU was busy on 2026-11-28). A rough look on the shared desktop CPU,
  not a measurement: at the 32 wide test configs a warm decode of 32 tokens took about twice as
  long as transformers eager (0.11 s against 0.06 s for Mamba 2, 0.12 s against 0.05 s for
  Qwen3.5), in line with the CPU rows of section 10 (the per call cost of about 0.1 ms per
  generated CPU kernel dominates models this small). The command, for an idle GPU:

      python scripts/bench_linattn_decode_model.py --device cuda --rounds 20 --new 64 --out results/linattn_import/decode_model.json

  It decodes the same prompt with transformers' cached `generate` (eager, and the same cached loop
  under torch.compile max autotune, reported as failed with the reason where that does not
  compile), with the import without a cache recomputing the whole sequence for every token (the
  only way before this section; for the families with attention that arm is refused today, since
  their mask code takes a `diff` over the symbolic length) and with the imported decoder,
  interleaved in a shuffled order. It checks equal tokens and a bitwise repeat before it times
  anything, and prints the median and spread of tokens per second for each arm. `--step-kernel`
  also times the one step kernel of section 11 (`STEP_MAX_T = 1`), `--wide` adds a Mamba 2 and a
  Qwen3.5 model of a realistic layer width, `--dry` runs every arm and check once and times
  nothing (run on the desktop CPU on 2026-11-28 for Mamba 2 and Qwen3.5: tokens equal, bitwise
  repeat).

## 14. The short convolution as one op, and Qwen3 Next generating with a cache, 2026-11-30

Code: `src/truestar/linattn/conv_state.py` (definition, CPU form, bound), `src/truestar/linattn/conv_triton.py`
(the CUDA kernel), `src/truestar/ir/conv_state_ops.py` (the IR op and its rules),
`torch.ops.truestar.causal_conv_state` in `src/truestar/linattn/torch_op.py`, the lowerings in
`src/truestar/ir/hf_linattn.py`. Tests: tests/test_conv_state.py, the `causal_conv_state` cases of
tests/test_autodiff.py, test_forward.py and test_batched.py, tests/test_hf_cache.py, tests/test_hf_models.py.

**The op.** Every Mamba 2 SSD, Gated DeltaNet and Kimi Delta Attention layer runs a depthwise causal
convolution of kernel K (4 in every family here) before its recurrence, and with a cache it carries
the last inputs from call to call. transformers writes that as a pad or a cat, a conv1d, a slice, a
SiLU and a copy of the tail into the cache, three ways (no cache; a prompt or chunk through the
cache's `update_conv_state`; one token through `causal_conv1d_update`). Truestar has one definition:

    z = [s0 | x]          s0 [B, C, width] (absent: zeros), x [B, C, T]
    y[b, c, t] = act(bias[c] + sum_j w[c, j] z[b, c, width - (K - 1) + t + j])
    S = z[:, :, T:]       the state for the next call

`causal_conv_state(x, s0, w, b) width= activation=` defines y and S. Reference: the definition in
float64. Reverse mode `causal_conv_state_vjp(..., dy, dS) wrt=i` and forward mode
`causal_conv_state_jvp` with float64 autograd references, batching by the exact per element loop.
Compiled as a library step: on CUDA a Triton kernel written for it (one program per block of
channels, block of steps and batch row; the K taps multiplied and added in tap order, then the
bias and SiLU; the step block 0 programs write the state), on the CPU the same order in PyTorch
with its own SiLU (below). No value is summed across programs or rows, so both are bitwise run to
run and a row alone equals the row in a batch (tested). A call without steps (T = 0) is refused.

**The bound.** The first call check compares y with the float64 definition at
`1.1 gamma_(K+1) + 4 u` per element over `M = sum_j |w_j z_j| + |bias|` (the products, adds and
bias give `gamma_(K+1) M` before the activation, SiLU's slope is at most 1.1, its own evaluation
adds at most 4 u |y|), rounded up to whole u: 10 u = 6.0e-7 in float32 at K = 4, 34 times tighter
than the base float32 tolerance. The denominator is each element's own M: there is no floor at a
fraction of rms(y), so a channel whose terms are small is held to its own bound (a channel at 1e-4
of the others, 100 times the bound off, is refused; tested). The state is a copy and is compared
bit for bit: a bar of 0 never falls back to the term magnitude or the derived tolerance of the
region check (since review 03, which found a one ulp state accepted there; tested with one element
one ulp off and every element one ulp up). That rule holds for every output with a bar of 0.
The bar takes the dtype the node computes in, read from the tensor the step produced: a float32
island of a bfloat16 mixed program is held to the float32 bound, not to the program's bfloat16 one
(the op's reference returns its operands' dtype, so the declared precision evaluation of a mixed
program runs it). The derivative ops have derived bounds too: each cotangent or tangent element is
a sum of L products carrying SiLU's slope, so it is within (gamma_(L+2) + 12 u) times its term
magnitude (the same derivative of the identity convolution on absolute values, each cotangent
weighted by |slope| + 0.5 M for the slope's own error); L = K + 1 for the cotangents of x and s0,
2 K + 1 for the tangent of y, B T + 1 for the cotangents of w and b; the tangent of the state is a
copy, exact. Measured on random data the first three sit 7 to 17 times under their bound (a plant
of 10 times the rounding is refused, tested). The bars of the w and b cotangents are worst case
bounds over B T terms: measured on random data they sit 50 to 470 times above the rounding, still 8
to 70 times tighter than the base bar they had before (approved under rule 19 as derived worst case
bounds; a result off by 1.5 times the bar is refused and one off by 0.5 times it accepted, tested on
the CPU and CUDA).
On the CPU the SiLU of the fixed order form does not use torch's exp: torch runs a vectorized body
and a scalar tail that can differ in the last bit, so an element's bits would depend on where it
sits (a prompt of 12 steps differed from 5 steps then 7 single steps). `conv_state.exp` is built from
round, multiply, add and ldexp only (within 2 u) and is the same bits anywhere; a prompt cut into
steps is bitwise the one long call (tested). exp(-inf) is 0, exp(+inf) inf, NaN stays NaN, and the
scale 2^n goes in two exact halves so float32 exp(88.7) = 3.3e38 stays finite (one 2^128 would not). Measured on 5 shapes: the CPU form 2.1 to 3.9 u, the
Triton kernel 2.3 to 4.9 u, against the 9 to 10 u bound; a planted error of 10 times the measured
rounding is refused on the CPU and on CUDA, and so is a state off by one part in a million.

**The lowerings.** `hf_linattn.lowered` replaces `causal_conv1d_fn` and `causal_conv1d_update` in
every lowered layer's module and, during the export only, `LinearAttentionLayer.update_conv_state`:
the cache's update then records which state the next convolution of that tensor starts from, and the
convolution writes the new state as the op's second result. An update no convolution consumes is
refused (TS1150) at the end of the export. Each SSD, Gated DeltaNet or KDA layer is now one
`causal_conv_state` and one `linear_attention_state` (or `linear_attention`) op in every program; no
conv1d, pad or state copy of the plain chain is left (asserted in tests/test_hf_cache.py and
test_hf_models.py).

**Qwen3 Next with a cache.** Its one token `torch_recurrent_gated_delta_rule` is lowered too
(`STEP_SPECS`), so `hf_cache.import_decoder` takes it: Gated DeltaNet with 32 value heads on 16 key
heads, gated full attention with a quarter of the head rotated, zero centered RMSNorm (`1 + w`; the
test config draws w at random, since it starts at 0), routed experts with a gated shared expert.
`testing_hf.CACHED_2026` adds it to every test of tests/test_hf_cache.py. `testing_hf.QWEN3_NEXT_CLASS`
is the real layer widths (hidden 2048, 3 Gated DeltaNet layers of 16 x 128 keys and 32 x 128 values,
1 attention layer of 16 heads on 2 KV heads of 256, experts of 512) with 8 experts and a vocabulary
of 8192 to fit a test box; `scripts/qwen3_next_class_check.py` checks it (float64 against
transformers' cached forward, then compiled greedy decode token for token).

**Measured** (PC RTX 5070 Ti by day, clock lock not verified: PROVISIONAL; 2026-11-30,
commit 37e06907):

| row | best baseline | Truestar | ratio |
|---|---|---|---|
| conv, prompt B1 T512, 8192 channels | 166.2 us (torch.compile max autotune chain) | 42.5 us | 3.91x |
| conv, one token B1 | 62.3 us (eager chain) | 13.3 us | 4.67x |
| conv, one token B8 | 60.8 us (eager chain) | 14.1 us | 4.30x |
| Qwen3 Next class decode B1, 64 tokens | 114.7 tok/s (transformers eager cached) | 160.9 tok/s | 1.40x |
| Qwen3 Next class decode B8 | 535.7 tok/s | 1033.8 tok/s | 1.93x |

torch.compile max autotune fails on Qwen3 Next's cached forward (a CUDA graph output overwritten by
the next run); its no CUDA graphs mode is the baseline still to time (queued after the bench freeze).
The one token conv rows are host bound: Truestar's old plain chain was 13.2 and 12.4 us there.

## 15. Anchored decode: the sampler's outputs are the trainer's bits, and float64 running sums, 2026-11-30

Code: `src/truestar/linattn/anchored.py`, `triton_kernels.py` (`_la_prep`, `_la_fwd`, `_cum`, `_rows`).
Tests: tests/test_linattn_anchored.py.

**The problem.** A trainer computes log probabilities with one `linear_attention` call over the whole
sequence, chunks of 16 counted from token 0. A sampler that decodes token by token (the step kernel, or
the chunk kernels on a one token call from the last state) computes the same recurrence in another order,
so its logits differ from the trainer's in the last bits, and an RL loss sees two policies.

**The design.** Keep the chunks where the whole call has them. Per layer and row the decode state is the
state at the last chunk boundary, the inputs of the r < 16 tokens since it (the tail, float32: every
float32, bfloat16 and float16 input converts to float32 exactly, and the kernels compute in float32) and
r. A call with T new tokens per row runs the chunk kernel on tail + new rows from the boundary state:

* row i of a chunk depends only on rows 0..i of that chunk (every masked score is an exact zero, and the
  forward substitution of the delta rule reads rows j < i only), so the new rows get exactly the whole
  call's bits;
* every chunk the call completes is folded into the boundary state by the chunk kernel's own update, and
  the kernel writes the rows after the last full chunk into the other of two tail buffers, with the new r
  (no host work per step);
* `anchored_final_state` folds the tail as a padded last chunk, which is how the whole call ends, so it
  is the whole call's final state bit for bit.

**One binary.** The whole call and the anchored call run the same compiled `_la_prep` and `_la_fwd`:
the initial state, final state and anchored switches are runtime values, and T, the chunk count, every
stride and every pointer alignment are not specialized (`do_not_specialize`,
`do_not_specialize_on_alignment`). Otherwise a one token call (T = 1, or an odd stride on a size 1
dim) would compile another binary, and Triton picks the layouts of loads, sums and scans per binary,
and with them the order of `tl.sum` and `tl.cumsum`.

**API.**

```python
from truestar.linattn import AnchoredState, anchored_step, anchored_final_state
st = AnchoredState(B, H, dk, dv, rule="delta", decay="scalar", device="cuda")   # initial_state=, allow_tf32=
o = anchored_step(st, q, k, v, g, beta)          # the prompt [B, P, H, d]: the trainer's rows 0..P-1
o = anchored_step(st, q1, k1, v1, g1, beta1)     # each next token [B, 1, H, d], or a piece of any length
S = anchored_final_state(st)                     # the whole call's final state
st2 = AnchoredState.cat([st_a, st_b]); st3 = st.select([2, 0])   # regroup rows; each keeps its bits
```

Rows of a batch may sit at different positions (one r per row, read inside the kernel). The first call
per signature is checked against the float64 recurrence (TS1060) like every linear attention call. No
gradient (it samples); a trainer that left pads moves the anchors and loses the equality, so pad on the
right. Equality is against `linear_attention(..., impl="triton", passes=1)` at the same chunk, dot
precision and initial state; the two pass prefill gives the same bits with no decay and a per head decay
(section 12), not with a per key channel decay.

**Proof** (tests/test_linattn_anchored.py, the raw bits compared, so -0.0 and 0.0 count as different):
both rules, the three decay kinds, float32, bfloat16 and float16 inputs, splits 7+1+1+..., 16+1+...,
1+1+..., 5+20+1+... and 3+16+13+1+7 of 40 tokens: every output, every boundary state and the final
state equal the whole call's. At real widths (dk = dv = 128, 64; dk 256 with dv 64) with strict and TF32
dots and decays down to -13 per step: equal. Rows at positions 3, 21 and 16 decoding together (single
tokens, then a piece of 9): each row equals its own whole call; a row alone and in a reordered batch give
the same bits. The check is not vacuous: chunks anchored one token later, and the step kernel, both agree
with float64 to 1e-5 and are caught as different bits. RTX 5060 Laptop (sm_120), commit 0eee022d.

**Float64 running sums (Falcon H1 on CUDA).** The Falcon H1 test model's SSD layers (128 heads, state 256,
value 8) have per step log decays from -1.1 down to -193 (captured from its cached decode), so a chunk's
running sums reach about -1300, where a float32 ulp is 1.2e-4. The kernels formed them with a float32
`tl.cumsum`, a scan tree: the running sum at row 15 (after zero padded rows) and at the last real row
come out of different branches and differ by an ulp, so the weight `exp(c_last - c_j)` of the step that
dominates every strongly decaying head was 1 +- 1.2e-4 instead of exactly 1, and the kernel's own first
call check refused the program (TS1060). The PyTorch chunked form sums sequentially (adding exact zeros
keeps the value) and passed. Now `_cum` forms the running sums in float64 and splits them into float32
`hi + lo`; a difference is `(hi_i - hi_j) + (lo_i - lo_j)` (the first subtraction rounds at the size of
the difference, not of the sums) and `exp(c) = exp(hi) * exp(lo)`. All four kernels (prep, one pass, both
passes of the two pass prefill) and both decay kinds use it, so the two pass prefill keeps the one pass
bits. No tolerance changed. Measured on an RTX 5060 Laptop (`test_falcon_h1_strong_decays_pass_the_float64_check`,
B 3, 16 heads, dk 256, dv 8, T 7): final state 6.1e-5 off float64 before (base 5be9cd9a), under 1e-5
after; the Falcon H1 CUDA forward program (tests/test_hf_models.py) and prefill now pass their checks.
`testing_hf.LOWERED_CUDA_GAPS` is empty. The CUDA cached decode then stops at another kernel of the step
program, a float64 declared `in_proj` linear times `mup_vector` (3 rows) that comes back 4.3e-7 off its
float64 reference against 1.25e-9 (`testing_hf.LOWERED_CUDA_DECODE_GAPS`): a compiler gap, not this one.

**Speed, 2026-11-30 (RTX 5070 Ti by day, PROVISIONAL: shared GPU, not the locked bench pass).**
Decode of one token from a state, CUDA graph replay, one round of the smoke (`scripts/bench_linattn_decode_ab.py`,
fla-core 0.6.0 from a private folder as a baseline only):

| us | fla fused recurrent | step kernel | anchored (bitwise) | chunk path (default) | torch.compile max-autotune, one step |
|---|---|---|---|---|---|
| Gated DeltaNet (2, 16 heads, 128, 128) | 8.26 | 8.66 | 58.1 | 56.3 | 83.4 |
| SSD (2, 32 heads, 128, 64) | 10.68 | 7.62 | 45.1 | 44.8 | 63.3 |

The anchored decode costs one chunk of the chunk kernel per call (the bitwise contract is the chunk kernel's
16 row tiles), about the cost of today's default decode and 5x to 7x the step kernel or fla. The step kernel is
a TIE with fla at the Gated DeltaNet width and 1.4x faster at the SSD width, but its bits differ from the
chunk path, so it stays off by default (a decision for the owner: speed or the trainer's bits per call site).

TF32 tiles: `config(..., allow_tf32=True)` now runs 16 value columns on 2 warps at key widths 64 and 128 with no
decay or a per head decay (a per key channel decay keeps its tile: there the tile sets the order of the channel sums)
(`TF32_TILES`). One pass prefill, T 2048, every tile the same bits: Gated DeltaNet (2, 16, 128, 128) 2.48 ms
with the old tile against 1.22 ms, SSD (2, 32, 128, 64) 1.50 against 0.77 ms, (4, 16, 64, 64) delta 1.08
against 0.87 ms. Strict float32 kept its tiles (the fastest of 12). At the default strict tile of key width 128
the forward kernel uses 255 registers and spills about 265 (`n_spills`), which is what holds the strict rows
back; splitting the key width of the dots into two halves chained through the accumulator is the next design.

The locked bench pass commands (benchmarks are frozen until then):

    PYTHONPATH="src;<cache>/fla_pkgs" python scripts/bench_linattn_decode_ab.py --rounds 20 --compile
    PYTHONPATH="src;<cache>/fla_pkgs" python scripts/bench_linattn_prefill.py --rounds 20 --inner 5 --warm 0.5 --compile --out results/linattn_prefill/ab.json
    PYTHONPATH="src;<cache>/fla_pkgs" python scripts/bench_linattn_prefill.py --sweep --shapes gdn_real,gdn_64,ssd_real,ssd_64 --rounds 20 --inner 5 --warm 0.25 --out results/linattn_prefill/sweep.json

## 15. Decode modes: fast by default, the trainer's bits on request, 2026-12-01

`truestar.linattn.decode_mode()` is `"fast"` unless the call passes `decode=` or the switch
`TRUESTAR_LINATTN_DECODE` says otherwise (for a block: `truestar.options(linattn_decode="trainer")`).

| mode | a call of one token from a state | `LinAttnDecoder` | bits |
|---|---|---|---|
| fast (default) | the one step kernel `_la_step` (`STEP_MAX_T = 1`; the chunked form on the CPU) | the running state, the same calls | deterministic, batch invariant, not the whole sequence call's |
| trainer | the chunk kernels (as before 2026-12-01) | the anchored decode (section 15) | bitwise the whole sequence call's |

A policy invariant executor or an RL sampler builds its decoders inside
`truestar.options(linattn_decode="trainer")` (or passes `mode="trainer"`); plain generation keeps the
default. The mode is part of the compile cache key.

Why the step kernel is the default: tests/test_linattn_decode_mode.py compares raw bits, both rules,
the three decay kinds, float32 / bfloat16 / float16, on CUDA (the step kernel) and the CPU (the chunked
form): a call repeated gives the same bits, and a row alone gives the bits of the same row inside
batches of 2, 5 and 8 at the first, middle and last position. Its speed: PROVISIONAL rows of section 15
(a TIE with fla at the Gated DeltaNet width, 1.4x faster at the SSD width, 5x to 7x faster than the
chunk path). The same file proves the flag routes: in trainer mode the decoder's outputs equal the whole
call bit for bit, in fast mode they differ (and agree with float64 to 1e-5).

## 16. Imported hybrids on the anchored decode: sampled logits are the trainer's, 2026-12-01

`truestar.ir.hf_cache.import_decoder(model, ids, decode="trainer")` (default: `decode_mode()`) imports a
Hugging Face hybrid or SSM decoder (Qwen3 Next, Qwen3.5, Mamba 2 and the other cached families of
section 13) with every recurrent layer as the IR op `linear_attention_anchored(q, k, v, g, beta, sb,
tail, n)`, four results `(o, sb', tail', n')`: the anchored decode of section 15 as a pure function
(`truestar.linattn.anchored.anchored_call`). The cache then carries, per recurrent layer, the state at
the last chunk boundary in transformers' recurrent slot and two more tensors, `tail` ([B, H, 16, TW]
float32 in the chunk kernels' own row layout, `tail_shape(dk, dv)`) and `count` (int32 [B], the tokens
since the boundary). The prompt starts every layer from zeros; each step adds one token.

* Reference (float64): the sequential recurrence of the tail and the new rows from the boundary state,
  split after the last full chunk; the new tail and count are exact copies (tests/test_hf_anchored.py:
  the programs equal transformers' own cached forward under 1e-10 while the decode crosses a boundary).
* CUDA: the chunk kernels' anchored launch, so each step's outputs are bitwise the rows the whole
  sequence call gives. CPU: the chunked form at chunk 16 (correct to rounding, not bitwise).
* `hf_cache.import_trainer(model, ids)` imports the trainer's forward (whole sequence, no cache). With
  `CachedDecoder.compile(device, dtype, policy_invariant=True)` and the trainer program on
  `CompiledExecutor(device, dtype, policy_invariant=True)`, every sampled token's logits are raw bit equal
  to the trainer's (test_sampled_logits_are_bitwise_the_trainers_on_cuda, prompts of 7 and 20 tokens,
  12 new tokens), Qwen3.5, Qwen3.5 MoE and Qwen3 Next included (their full attention layers sum each key
  block in one fixed order under policy_invariant). A policy invariant executor runs every plain linear attention call in decode mode
  "trainer" (compiler/runtime.py), and a policy invariant compile of a decoder imported in decode mode
  "fast" is refused with TS1875 (its steps sum from the running state, in another order).
* `scripts/rl_bitwise_demo.py --hybrid qwen3_next,qwen3_5,mamba2` prints the per family rows (no timings).

## 17. Kimi Delta Attention with a state: Kimi Linear and Ling 3 generate with a cache, 2026-12-08 (row 05-21)

Kimi Delta Attention (Kimi Linear, GLM 5 next, Bailing Hybrid's Ling 3.0 and 3.1) is the delta rule
with one log decay per key channel. Its chunked transformers function (`chunk_kimi_delta_attention`)
was lowered for a call without a cache only: an initial state or a final state request was refused
with TS1150, and the token by token function (`recurrent_kimi_delta_attention`, called for one token
from a state and for the last tokens of a prompt whose intermediate states a cache keeps) was not
lowered at all. Both are now `linear_attention_state` with the channel decay (`hf_linattn.kda_chunk`,
`hf_linattn.kda_step`); the state is transformers' own `[B, H, dk, dv]` in float32 and enters before
the first step's decay, as for Gated DeltaNet. A decay that is not `[B, T, H, dk]` is refused with
TS1150, never read as a scalar decay.

Measured (CPU, float64, transformers 5.25.1; tests/test_hf_cache.py,
`test_kimi_delta_lowerings_with_a_state_equal_transformers_functions`): both functions against the
lowerings at 6 tokens (chunk 4), 1 token and 3 tokens, from a random state and from zeros, output and
final state under 1e-12; a zero state planted in the lowering moves the output above 1e-3.

`testing_hf.CACHED_2026` now holds Kimi Linear and Bailing Hybrid, so every test of section 13 and
section 16 runs for them: the prefill and step programs against transformers' cached forward under
1e-10, one state op per recurrent layer in both programs, the stale recurrent, convolution and key
states, the float64 reference decode against transformers' `generate`, the compiled CPU decode token
for token, and the anchored programs. The CUDA cases of those files are owed (DONE_05_21.md).
