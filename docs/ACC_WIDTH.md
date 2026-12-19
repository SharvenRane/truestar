# The narrowest exact accumulator: range contracts

Author: Sharven Rane
Date: 2026-12-05

Code: `src/truestar/kernel/accwidth.py`. Tests: `tests/test_accwidth.py` (CPU),
`tests/test_accwidth_gpu.py` (CUDA, owed: OWED_GPU.md). Proof: T10 in [PROOFS.md](PROOFS.md)
(`proofs/lean/TruestarProofs/AccWidth.lean`). Measurement: `scripts/accwidth_measure.py`.

## Why

Several exact paths multiply small integers (int8 codes, 7 bit digits, CRT residues) and add the
products in an integer register. Integer addition is exact and independent of the order only while
the sum fits the register; past that, two's complement wraps without a sign. Until now the width of
each such register was picked from the worst case of the operand dtype (`K * 127**2 < 2**31`), or
int64 was used throughout. One consequence was found while mapping the sites: the int8 W8A8 kernel
(`quant.kernels.matmul_i8`) accumulates in int32 with a comment saying `127 * 127 * K < 2^31`, and
nothing checked it, so a contraction longer than 133,143 columns could have wrapped silently.

## The contract

A range contract decides the width before the call, from two facts:

* the weight side is certified once per weight tensor (at load): per output channel the L1 norm
  `sum_k |w_nk|`, and for a K walk in chunks the largest L1 norm of any window of `L` consecutive
  columns;
* the activation side is declared, `|a_k| <= A`, and checked on every call. For int8 activations
  the dtype is the bound (`A = 128`, so -128 is covered) and the check costs nothing.

The triangle inequality bounds every partial sum the hardware can form inside a chunk, whatever the
order, the tile or the grouping: `|sum_{k in S} a_k w_k| <= A * sum_{k in C} |w_k|` for any subset S
of the chunk C. So:

| plan width | condition | what runs |
|---|---|---|
| `int32` | `A * max_n L1_n <= 2**31 - 1` | one int32 accumulator over the whole K |
| `int32_chunks` | a single product fits, the whole K does not | chunks of the largest certified length `L` (a multiple of `align`), each an int32 sum, added in int64 |
| `int64` | a single product can exceed int32 | one int64 accumulator |
| refused, TS1341 | `A * max_n L1_n > 2**63 - 1`, or a fixed int32 kernel would need more | nothing |

Every width returns the same exact integer, so no bit computed from it changes. The plan is a small
record (`AccPlan`: K, channels, the declared bound, the largest L1 norm, the width, the chunk and the
chunk count, how many channels fit int32 alone, a fingerprint of the certified weight) whose
`as_dict()` a report can show.

```python
import numpy as np
from truestar.kernel import accwidth as W

w = np.random.default_rng(0).integers(-127, 128, (64, 4096))   # int8 codes [N, K]
cw = W.certify_weight(w, W.INT8_MAG)  # once per weight tensor: the plan and a copy of w
plan = cw.plan
print(plan.width, plan.chunks, plan.l1_max, round(plan.headroom_bits, 2))   # int32 1 266273 5.98
a = np.random.default_rng(1).integers(-128, 128, (8, 4096))
y = W.contract(a, cw)                 # exact a @ w.T as int64, computed in int32
print(W.certify(w, 32768, align=64).chunks)   # int16 activations: 5 chunks of 896 columns
```

`contract` is the CPU form: torch int32 or int64 matmuls in the width the plan chose. It takes the
`CertifiedWeight` that `certify_weight` returned (the plan and a copy of the weight taken when it was
certified), so a weight changed later cannot run under a plan certified for another. A static plan
(`static_plan(k, act_bound, weight_bound)`) is the same rule when both sides are known only by
bounds, as for digits; then both operands are checked per call.

### The sticky overflow flag and the refusal

The per call check goes through an `OverflowFlag`: one int32 word, bit 0 set when an operand is
above its declared bound. It is sticky: once set it stays set until `reset()`, and `check()` raises
`AccumulatorRangeError` (TS1340) every time it is called while set. On the CPU every guarded call
notes and checks at once, so the call is refused before any product is formed. A violated
assumption is never wrapped, never saturated and never clipped to the bound; Truestar keeps the
refusal (the owner decision on saturating clips in the 0.4 plan).

The device form is designed but not built: one int32 in device memory that a kernel ORs into
(`atomic_or`) when a tile sees an operand above its bound, read by the host once per step. It is
needed only by a GPU kernel whose narrow width rests on a declared bound that is not the dtype's own
range, and no kernel does that yet: the int8 W8A8 kernel's bound is the int8 dtype, the portable
tensor core digits and the CRT residues are bounded by construction.

| code | when |
|---|---|
| TS1340 | an operand is above the bound its accumulator was certified for (the flag is set) |
| TS1341 | no exact width holds the certified bound, or the int8 W8A8 kernel's int32 accumulator could wrap for this weight and this call's activations |

## What is proven

T10 in [PROOFS.md](PROOFS.md), Lean core only: the triangle inequality (`dot_abs_le`); the bound on
every partial sum of a chunk in any order (`partial_le`, over any reordered sublist of the chunk, `PartOf`); int32
wrapping addition along any reduction tree of a certified chunk returns the exact integer
(`chunk_int32_exact`); chunk totals added in int64 along any tree are exact within `2**63 - 1`
(`combine_int64_exact`). The instances check, with `decide`, the constants generated from the Python
source (`AccConstants.lean`): `INT32_MAX = 2**31 - 1`, `INT64_MAX = 2**63 - 1`, `INT8_MAG = 128`,
`CRT_MAX_K * 128 * 128 <= 2**31 - 1` (kernel/ozaki2.py) and `MAX_KB * 127 * 127 <= 2**31 - 1`
(kernel/tcexact.py), so `lake build` fails if one of them is weakened. Lean is not installed on the
box where T10 was written: the build of AccWidth.lean is owed (OWED_GPU.md lists it with the GPU
tests). `tests/test_lean_constants.py` checks the generated file and the same inequalities in Python
on every run.

Tested, not proven: that torch's CPU int32 matmul is a wrapping int32 sum (the boundary tests run a
weight set exactly at `2**31 - 1` and one past it through it, and the one past case wraps).

## Where an int64 accumulator or a K split was used

| site | before | now |
|---|---|---|
| `tcexact.emulate_block` (CPU twin of the portable tensor core mode) | int64 NumPy digit products | int32 under a static contract (`acc_plan`), every digit checked per call (TS1340); rows and columns holding inf or NaN get zero digits, since `ieee_special` replaces every output they touch; bits equal to the int64 path (tests) |
| `ozaki2.emulate` (CPU twin of the CRT matmul) | int64 NumPy residue GEMMs | int32 under a static contract (`residue_products`), residues checked per call; bits equal |
| `quant.kernels.matmul_i8` (int8 W8A8, Triton) | int32, K unchecked | per channel L1 norms of the codes certified at the first call and cached on the weight; a weight the int8 bound does not certify reads this call's max activation once, and the call is refused (TS1341) if the bound still does not fit; kernel unchanged |
| tcexact GPU int8 engine | int32, K block at most 128 | unchanged; its bound is the instance `tc_digit_k_ok` |
| ozaki2 CUDA residue GEMM | int32, K above 131,071 refused (TS1432) | unchanged; its bound is the instance `crt_k_ok`. Residues are data and spread over [-128, 127], so a data dependent bound would raise the K limit by about 2x at most, not done |
| `f64emu` sliced float64, Triton engine | int32 with a K split from the worst case `s * 127**2` (`_chunks`) | unchanged. Fewer chunks would add fewer float64 partials into C and change its bits: that is a committed bit change, so not done |
| `f64emu` sliced float64, `int_mm` engine | int32 per chunk of 133,120, summed in int64 | unchanged (CUDA only; the int64 sum is the exact combine the contract prescribes) |
| order free sums (`ordersum`, numba, Metal, Triton `osum`) | int64 total, at most `2**24 - 1` terms (TS1080) | unchanged: a single grid integer reaches `2**39`, so int32 cannot hold one term (measured below) |
| `intref` integer reference ops | float64, exact below `2**53`, asserted | unchanged |

## Measured

Weights: the 94M decoder of `scripts/bench_train_llama.py` (preset `94m`: d 1024, 6 layers, ffn
2816, vocab 8192, 93.86M parameters) with its seeded random init (normal, std 0.02), every linear
weight quantized to int8 per channel (`int8_dyn`). No trained checkpoint is on this box, so these are
the norms of random weights; the norms of a trained model are not measured.
`PYTHONPATH=src python scripts/accwidth_measure.py --json out.json`.

| layers (count, N x K) | channel L1 of the codes, min / median / max | mean abs code | int8 activations (A = 128) | int16 activations (A = 32768), contract | int16, dtype worst case |
|---|---|---|---|---|---|
| wq, wk, wv, wo (24, 1024 x 1024) | 18,217 / 30,526 / 40,747 | 29.5 to 29.8 | int32, 1 chunk, at least 8.69 bits headroom | int32, 1 chunk, 0.69 bits headroom | 2 chunks |
| gate, up (12, 2816 x 1024) | 18,645 / 30,536 / 40,169 | 29.6 to 29.8 | int32, 1 chunk, at least 8.71 bits | int32, 1 chunk | 2 chunks |
| down (6, 1024 x 2816) | 56,096 / 77,672 / 96,409 | 27.4 to 27.6 | int32, 1 chunk, at least 7.44 bits | 2 chunks of 1,792 to 1,920 columns | 6 chunks |
| head (1, 8192 x 1024) | 19,147 / 30,593 / 40,239 | 29.7 | int32, 1 chunk, 8.7 bits | int32, 1 chunk | 2 chunks |

For int8 activations every layer fits int32 over its whole K, as the dtype worst case already says
at these K; the contract's measured headroom (at least 7.44 bits) is what it adds. The certified
chunk matters where the activation bound is wider: with int16 activations the contract needs 2
chunks where the dtype worst case needs 6 (down) and 1 where it needs 2 (every other layer).

Order free row sums of the same model (2 x 128 tokens; the logits and the hidden state after each
block): the largest grid integer of every row is 2^38.65 to 2^39.0 and the row L1 2^46.1 to 2^49.1,
so no row fits int32 (0 of 256 per tensor) and int64 keeps at least 13.9 bits of headroom at 8,192
terms and 16 bits at 1,024.

Timings, CPU dev box only, not a ranking number (4 torch threads, torch 2.15 CPU, best of 3 or 5;
the int32 and int64 results compared equal in every row):

| case | int64 (ms) | int32 under the contract (ms) | ratio |
|---|---|---|---|
| int8 by int8 contraction, 64 x 1024 x 1024 (torch int64 against `contract`) | 49.3 | 5.4 | 9.2x |
| 64 x 1024 x 2816 | 145.1 | 14.7 | 9.9x |
| 64 x 2816 x 1024 | 135.0 | 14.7 | 9.2x |
| 512 x 1024 x 2816 | 1002.1 | 139.1 | 7.2x |
| tcexact digits and digit sums, 256 x 1024 x 256 (16 blocks of 64; NumPy int64 before) | 342.5 | 49.2 | 7.0x |
| CRT residue GEMMs, 128 x 2048 x 128, 7 moduli (NumPy int64 before) | 355.2 | 28.3 | 12.6x |

The first four rows time the primitive: Truestar has no CPU W8A8 inference path that used int64.
No GPU number was measured.

The same script on the L40S bench host's CPU (AWS g6e.2xlarge, 8 torch threads, GPU hidden, torch
2.15.0+cu132, 2026-12-16, dev record, [data/owed07/accwidth_l40shost.json](data/owed07/accwidth_l40shost.json)):
int32 under the contract against int64, results equal in every row: 64 x 1024 x 1024 4.76 against
95.88 ms (20.1x); 64 x 1024 x 2816 11.05 against 263.34 ms (23.8x); 64 x 2816 x 1024 11.71 against
263.52 ms (22.5x); 512 x 1024 x 2816 86.3 against 2103.0 ms (24.4x); tcexact digits 44.5 against
470.65 ms (10.6x); CRT residue GEMMs 23.13 against 527.87 ms (22.8x).

## Not done

* The device side sticky flag: no GPU kernel relies on a declared bound narrower than its dtype.
* Using the contract to cut the K split of the sliced float64 Triton engine: changes committed bits.
* Lifting TS1432 (CRT, K above 131,071) from residue norms: the residues are data, not a constant.
* Showing the plan in a compile report: `AccPlan.as_dict()` is the record; no report prints it yet.
