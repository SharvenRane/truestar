# Cross vendor bits: the same answer on AMD and NVIDIA

Written 2026-11-29.

One combination of existing options gives the same bits on an NVIDIA and an AMD GPU for the kernel
case matrix (`kernel/rocm_cases.py`: pointwise, softmax, row sums, linear layers in float32, TF32,
float16 and bfloat16, attention, convolution, pooling):

```python
from truestar import kernel as K

fn = K.compile(k, "cuda", deterministic=True, math="round_once", order_free=True,
               portable_tensor_cores=True)      # "cuda" also means the AMD GPU on a ROCm torch
```

NVIDIA GPUs need sm_80 or newer: below that (a Tesla T4 is sm_75) the mode refuses with TS1331 before it
compiles anything (docs/PORTABLE_TC.md), and the deterministic mode alone gives other bits than the
other vendor.

What each part removes:

| source of different bits | fix | where |
|---|---|---|
| exp, sigmoid, tanh, erf, log, rsqrt of the vendor's math library | each evaluated in float64 by Truestar's own correctly rounded sequence, rounded once | `math="round_once"`, docs/ROUND_ONCE.md |
| the reduction tree of a row sum (warp 32 against wave 32 or 64, layouts) | order free sum: integer total on a grid anchored at the row's largest exponent | `order_free=True`, docs/ORDER_FREE_SUM.md |
| tensor core and WMMA rounding of float16, bfloat16 and TF32 dots | exact integer blocks on int8 matrix instructions, rounded in a fixed order in float32 | `portable_tensor_cores=True`, docs/PORTABLE_TC.md; on AMD every K block uses the int8 engine |
| the online softmax of attention (exp, row sum, 1 / l) | `_ro_exp`, an exact fixed point row sum per key block (`_ts_psum`, grid 2**-40, int64), every multiply add spelled as `tl.fma`, `div_rn` | `math="round_once"` on the attention loop shape (was TS1093 until this change) |
| float32 to float16 or bfloat16 conversion | nearest even on the bits (`_ts_to_f16`, `_ts_to_bf16`): the 780M rounded a float32 exactly halfway between two float16 values toward zero | every store and cast in round once kernels |
| launch configs that change the rounding (K block of an exact block, key block of attention) | pinned; the AMD relief ladder (TS886) no longer halves BK or an attention's BN in this mode | `triton_backend.bits_pinned`, `rocm.relief_ladder` |
| TF32 on an AMD arch without xf32 | TF32 rounding done in software by the exact blocks, so TF32 means TF32 everywhere | `rocm.kernel_opts` keeps `allow_tf32` with portable tensor cores |

float32 contractions and convolutions already gave the same bits on both GPUs in deterministic mode
(the FMA dot sums in increasing K order on both); the mode keeps them as they are.

## Measured (2026-11-29, a laptop: RTX 5060 Laptop sm_120 and Radeon 780M gfx1103)

`scripts/xvendor_bits.py run` on each GPU (Triton 3.7.1; torch 2.11.0+cu128 on the 5060, 2.15.0 with
ROCm 10.2 on the 780M), then `scripts/xvendor_bits.py compare`. Inputs are portable draws with
recorded hashes.

| case | deterministic only: equal | cross vendor mode: equal | bits (both GPUs) | error vs float64 |
|---|---|---|---|---|
| pointwise_float32 | no | yes | 777ec631a916bc0f | 6.71e-08 |
| softmax_float32 | no | yes | a95e472f6cebfa50 | 3.17e-08 |
| pointwise_float16 | yes | yes | b95fd4a6d67895d8 | 4.31e-04 |
| softmax_float16 | no | yes | 88d2057ff023e14a | 3.39e-04 |
| row_sum_16384_float32 | no | yes | f46d7154af1050f0 | 3.61e-08 |
| linear_1024_float32 | yes | yes | 0371dc7e79afbe6f | 1.24e-06 |
| linear_1024_tf32 | no | yes | 9120a8b80586ae87 | 3.04e-04 |
| linear_1024_float16 | no | yes | 20510cf1b0bcead6 | 3.91e-04 |
| linear_1024_bfloat16 | no | yes | 8857b5e50b89fb09 | 3.14e-03 |
| linear_4096_float16 | no | yes | 84dab14271fae0aa | 3.30e-04 |
| linear_m16_k8192_float32 | yes | yes | 4373b2581b085f4c | 4.39e-07 |
| linear_m16_k8192_float32_det | yes | yes | 4373b2581b085f4c | 4.39e-07 |
| attention_causal_d64_float16 | no | yes | 8d05005cb4d6131b | 3.78e-04 |
| attention_causal_d128_float16 | no | yes | 8aa288200889eb8e | 2.93e-04 |
| attention_d64_float32 | no | yes | 0862cbff0b2e0be2 | 1.62e-06 |
| conv3x3_float16 | no | yes | 305e9692ca46e86f | 2.69e-04 |
| conv3x3_float32 | yes | yes | 3fcbd2ba1e3de4e8 | 9.78e-07 |
| conv3x3_s2_float16 | no | yes | c3a21278030ab8da | 2.68e-04 |
| maxpool3x3_s2_float32 | yes | yes | 80bd2b52b2829ffa | 0.00e+00 |
| **total** | **6 of 19** | **19 of 19** | | |

Every case is also equal run to run on each GPU, and its error against the float64 reference (last column, max abs error over max abs reference) is the same size as in deterministic mode. The 11-28 run (other inputs, 5070 Ti against 780M) had the same 6 of 19 in deterministic mode. Files: [xvendor_rtx5060.json](cross_chip/xvendor_rtx5060.json), [xvendor_radeon780m.json](cross_chip/xvendor_radeon780m.json).

## Small compiled programs (compile_program(same_bits=True), 2026-11-29)

The day one MLP and two layer causal transformer (src/truestar/dayone.py) with portable weights and inputs, batch 8, through `scripts/xvendor_programs.py` on the same two GPUs in one window. Bits: deterministic only, 1 of 6 programs equal across the vendors; same_bits, **6 of 6**, each equal run to run, 0 fallbacks. Time: median of 20 calls at batch 32, ms, one warm process per GPU.

| program | det equal | same_bits equal | 5060 det / same_bits / eager | 5060 same_bits over det | 780M det / same_bits / eager | 780M same_bits over det |
|---|---|---|---|---|---|---|
| mlp_float32 | no | yes | 0.0382 / 0.136 / 0.1272 | 3.6x | 0.4572 / 0.6984 / 0.4147 | 1.5x |
| mlp_float16 | no | yes | 0.0379 / 0.1364 / 0.1261 | 3.6x | 0.2156 / 2.4209 / 0.506 | 11.2x |
| mlp_bfloat16 | yes | yes | 0.0427 / 0.1175 / 0.1327 | 2.8x | 0.241 / 2.5156 / 0.5361 | 10.4x |
| transformer_float32 | no | yes | 0.1825 / 3.3758 / 0.5771 | 18.5x | 2.8361 / 7.311 / 5.1523 | 2.6x |
| transformer_float16 | no | yes | 0.1175 / 3.2476 / 0.6074 | 27.6x | 0.9208 / 9.7758 / 2.8347 | 10.6x |
| transformer_bfloat16 | no | yes | 0.1236 / 3.2294 / 0.5753 | 26.1x | 0.9817 / 9.3192 / 2.7991 | 9.5x |

The MLP costs 2.8x to 3.6x on the 5060 and 1.5x (float32) to 11x (half precision: the int8 exact blocks against WMMA) on the 780M. The window held the TruestarAMD slot, which the test runner yields to; the numbers are one run of 20 calls, not a gated bench. The transformer costs 2.6x to 27.6x: its attention evaluates exp in float64 per score, and both GPUs run float64 at a small fraction of their float32 rate. Since 0.3.1 exp and log are certified float32 pairs with the same bits (docs/ROUND_ONCE.md, "Certified float32 pairs"): round once attention 2.6x to 3.3x faster on an RTX 5070 Ti, but this transformer only 1.04x to 1.16x, and 1.12x to 1.16x with erf and tanh as pairs too (RTX 5060 Laptop): its same bits cost is mostly not in the transcendental functions; where it is has not been profiled yet. The bfloat16 MLP gives the same bits in both arms here, since its outputs keep 8 bits and the vendors differ below them. Files: [xvendor_programs_rtx5060.json](cross_chip/xvendor_programs_rtx5060.json), [xvendor_programs_radeon780m.json](cross_chip/xvendor_programs_radeon780m.json).

## Cost

Round once functions are float64 sequences (6x to 77x a native function, docs/ROUND_ONCE.md), order
free sums 1.2x to 2x per sum, exact blocks 1.0x to 7.8x a plain tensor core dot (docs/PORTABLE_TC.md).
The mode is opt in and meant for results that must be reproduced on another vendor's GPU, not for
the fastest run.

## Limits

* Proven on one NVIDIA and one AMD GPU (consumer Blackwell and RDNA3). MI300X (CDNA3, wave64, MFMA)
  compiles in this mode (tests/test_xvendor.py) and has not run. On CDNA a float32 `tl.dot` may use
  MFMA float32 instructions whose internal order is not the FMA chain: the float32 contraction rows
  must be checked on the first MI300X run (the runbook is not in this repository).
* Every AMD block runs on the int8 engine, which costs up to 11x on the 780M. The CDNA3 FP16 and BF16
  MFMA rule is now encoded and satisfies the window lemma for the fp16 engine, but the route leaves
  the int8 engine only with a confirming MI300X probe record and an owner switch, neither of which
  exists; RDNA3 (the 780M) has no public model and refuses (TS1334). docs/TENSOR_CORE_MODELS.md
  section 7.
* The same Triton version on both sides (3.7.1 here). Another Triton may change code generation.
* Metal and the CPU backends have round once math and order free sums, but no portable tensor
  cores and no round once attention.
* RoPE decoders compile in this mode since round once cos and sin exist (0.7, ROADMAP 05-27a,
  docs/ROUND_ONCE.md "cos and sin"); their angles must stay within |x| <= 2^24 (the result is the
  canonical NaN beyond). No RoPE program has run on the 780M yet (ROADMAP 04-30 and 05-27).
* The CPU definition (`scripts/xvendor_sim.py`) covers the tile, window and half precision linear
  cases, not attention or convolution.
