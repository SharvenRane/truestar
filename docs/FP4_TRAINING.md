# FP4 training (NVFP4 and MXFP4) with a derived error bar

`truestar.quant.fp4train` trains linear layers on 4 bit block scaled operands today, on any device:
the CPU, and CUDA GPUs without FP4 tensor cores (the RTX 5060 and 5070 Ti, sm_120). Compute is
emulated: every operand is decoded exactly and every block's dot product is exact in float64.
Real FP4 tensor core speed needs sm_100 (Blackwell data center parts); this module is the
correctness and recipe half, and its checks are the reference a native kernel will be held to.

```python
import torch
from truestar.quant import fp4train

class LM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.lm_head = torch.nn.Linear(64, 128), torch.nn.Linear(128, 100)

    def forward(self, x):
        return self.lm_head(torch.relu(self.up(x)))

model = LM()
fp4train.convert(model, "nvfp4", keep=("lm_head",), seed=0)   # or "mxfp4"; keep = layers left as they are
model(torch.randn(4, 64)).sum().backward()                     # up runs on FP4 operands, both ways
```

## The recipe

| GEMM | left operand | right operand | rounding |
|---|---|---|---|
| forward y = x W^T | x, 1 x G blocks along K | W, G x G tiles | nearest even |
| input gradient dX = dY W | dY, 1 x G along N | W^T: the forward's own codes and tile scales | dY keyed stochastic |
| weight gradient dW = dY^T X | H D dY^T, 1 x G along tokens | H D X^T, 1 x G along tokens | dY keyed stochastic, X nearest |

| recipe | element | block G | block scale | tensor scale |
|---|---|---|---|---|
| `nvfp4` | E2M1 (max 6) | 16 | E4M3 code of amax_b / 6 / t | t = fl32(amax / (448 * 6)) |
| `mxfp4` | E2M1 | 32 | E8M0, 2^(floor(log2 amax_b) - 2) | none |
| `fp8e` | E4M3 (max 448) | 32 | fl32(amax_b / 448) | none |

`fp8e` is the same recipe with an 8 bit element, so FP8 and FP4 compare like for like on any device;
on CUDA the FP8 tensor core linear (`quant/fp8train.py`) is the native FP8 row.

Where each rule comes from (checked against the primary sources on 11-30):

* NVIDIA, "Pretraining Large Language Models with NVFP4", arXiv 2509.25149 (v2, March 2026):
  16 x 16 random Hadamard transforms on the weight gradient inputs only, along the dot product
  dimension, with one random sign vector shared by all linear layers for the whole run (sections
  4.2, 4.3, appendix E.4); 2D 16 x 16 weight blocks so the forward and backward passes see one
  quantized weight, 1 x 16 blocks for activations and gradients (section 4.3); stochastic rounding
  on the gradients that feed the input and weight gradient GEMMs, round to nearest even for weights
  and activations (section 4.4); an E4M3 scale per 16 elements and an FP32 tensor scale built from
  6 * 448 / amax (appendix B); a small fraction of the last layers (under 15%) kept in BF16 or
  MXFP8 (section 4.1).
* OCP Microscaling Formats (MX) Specification v1.0, Table 1 (MXFP4: E2M1 elements, blocks of 32,
  E8M0 scale) and section 6.3 (X is the largest power of two at most the block amax divided by the
  largest power of two of the element type, 4 for E2M1; elements are V / X rounded ties to even and
  clamped to the max normal).

Truestar's own choices, not from those sources:

* Keyed stochastic rounding (`quant/sround.py`): the random bit of element i at step s is a function
  of (seed, layer, GEMM, step, i), so a step is bitwise reproducible and its draws are checkable.
  For a block scale that is not a power of two (nvfp4, fp8e) the rounded value is the float32
  quotient fl32(fl64(x / s)); for E8M0 it is x / 2^e, exactly.
* The Hadamard construction: H16 is the Sylvester matrix of +1 / -1 entries (unnormalized), D a
  diagonal of signs from Truestar's keyed generator (`hadamard_signs(seed)`), applied as a float64
  butterfly. (H D)^T (H D) = 16 I, so dW = (H D dY)^T (H D X) / 16 exactly in real arithmetic; the
  float32 rounding of the rotated operands is part of the bar.
* MXFP4 weights use 32 x 32 tiles (each 1 x 32 block of W and of W^T carries its tile's E8M0 scale,
  a valid MX encoding in both orientations).
* The NVFP4 tensor scale is applied as a division by the float32 decode scale amax / (448 * 6) (as
  `quant/formats.py` does for inference) rather than a multiplication by its rounded reciprocal.

## Exact emulation and bitwise results

Each block's partial dot product of element values is exact in float64 in any order: E2M1 products
are multiples of 1/4 of at most 36, and E4M3 products fit 41 bits over a block of 32. Partials are
multiplied by their two block scales (exact for the FP4 formats) and added block by block in a fixed
order, then multiplied by the NVFP4 tensor scales and rounded once to the output dtype. So:

* every step is bitwise reproducible (the recipe run below reruns NVFP4 and MXFP4 and compares the
  weights' bytes);
* for nvfp4 and mxfp4 a layer gives the same bits on the CPU and on CUDA
  (`test_cuda_matches_the_cpu_bit_for_bit`).

## The checks (first step of every new shape, per GEMM)

For every element of an operand, from the format's table and its block scale (never from the
quantizer's codes): w = the gap between the two format values around x / s, times s (zero for exact
or saturated elements); e = the error the rounding rule allows, the exact distance from x / s to the
nearest format value (times s) for round to nearest, and w for keyed stochastic rounding; d = the
deterministic rest (saturation, a zero block scale, the rounding of the quotient itself); r = d + e.

1. Element bar: |decoded - x| <= r for every element of both operands (plus 4 float64 roundings of
   |x|). Rigorous, with no assumption on how errors relate, and independent of K: an operand carrying
   10x its rounding is refused at K 4096 as at K 256. For a nearest rounded operand it is an exact
   check that every element took the nearest format value.
2. Kernel bar: the emulated GEMM against the float64 product of the operands it decoded,
   |y - ref_q| <= (u_out + 2^-24) |ref_q| + 2 gamma_64(K + nb + 4) S + floor_out, with S the product
   of absolute values. Rigorous; a correct step uses up to one output rounding of it (0.997 measured on the development PC, recipe row nvfp4_norht, column bar_ker);
   an output off by 4 roundings (2^-6 relative in bfloat16) is refused.
3. Format bar, the derived error bar: against the float64 product of the unquantized operands. For
   C = A B^T, with c_k the other operand's unquantized value:

       |C - ref| <= LAMBDA / 2 * sqrt( sum over stochastic operands of (w_k c_k)^2 )
                    + sum over nearest operands of e_k |c_k|
                    + sum_k ( d^A_k |b_k| + |a_k| d^B_k + r^A_k r^B_k ) + bias + kernel terms

   The square root term is Hoeffding's inequality for independent, bounded, zero mean errors. It is
   used only for the keyed stochastic operands, where the errors are independent by construction
   (each lies in an interval of width w); with LAMBDA 8 an output exceeds it with probability at
   most 2 exp(-32). Nearest rounding is deterministic: a repeated quotient errs the same way every
   time, so its term is the rigorous sum of e |c|. bias = 2^-32 sum w |c| covers the keyed
   rounding's bias bound. The bar is the smaller of this and the rigorous worst case (every error
   aligned), reported as `worst_ratio`. The forward GEMM (both operands nearest) is therefore
   rigorous with no model at all.
4. Quantizer: the keyed rounding codes of both gradient operands against the exact rational
   definition (`sround.round_python`) on their first 2048 elements, and on CUDA every code against
   the CPU integer path; the input gradient's W^T against the forward's weight values.

A failure raises `FP4TrainCheckError` naming the GEMM and the check. Later steps run unchecked. The
check runs once per (shape, dtypes, recipe, device): a shape checked on the CPU is checked again on
CUDA.

Review 03 (H1) history: before 40b2af30 the square root term also covered nearest rounded operands
(an independence model). On data where one value repeats across a block (quotient 2.25, always
rounding to 2) against a positive weight the errors line up and grow as K, and a correct NVFP4 step
was refused from K 4096 (format ratio 1.28 and 1.65 at the two largest K, measured on d16f325d);
the same old bar let a 10x quantizer error pass at K 4096. Both are tests now.

The stochastic rounding step is a persistent buffer (`sr_step`) in each layer's state_dict, so a run
resumed from a checkpoint draws exactly what an uninterrupted run draws
(`test_a_resumed_run_is_bitwise_equal_to_an_uninterrupted_one`).

## Measured (11-30, commit 40b2af30)

First step bars, a 128 x 64 layer at M = 96, CPU (forward / input gradient / weight gradient):

| recipe | format bar ratio | worst case ratio | element bar | kernel bar |
|---|---|---|---|---|
| nvfp4 | 0.348 / 0.362 / 0.309 | 0.348 / 0.276 / 0.223 | 1.000 (nearest is exact) | 0.98 to 0.99 |
| mxfp4 | 0.360 / 0.320 / 0.287 | 0.360 / 0.273 / 0.204 | 1.000 | 0.000 (exact in float32) |
| fp8e | 0.434 / 0.355 / 0.361 | 0.434 / 0.283 / 0.276 | 1.000 | 0.98 to 0.99 |

The format bar against K (nvfp4, random normal data, forward / input / weight gradient): K 128
0.348 / 0.315 / 0.357, K 1024 0.132 / 0.370 / 0.361, K 4096 0.062 / 0.364 / 0.411. The forward ratio
falls as 1 / sqrt(K) because its rigorous bar grows as K while random errors grow as sqrt(K); there
the element bar is what refuses a quantizer error. Rule 19: this format bar is looser than the
d16f325d one at large K (about 5x at K 4096), for maintainer review; it is the price of a bar that
never refuses a correct step.

Aligned repeated value (review 03 H1 case, forward / input / weight gradient):

| recipe | K 256 | K 1024 | K 4096 | K 16384 |
|---|---|---|---|---|
| nvfp4 | 0.626 / 0.608 / 0.462 | 0.533 / 0.718 / 0.525 | 0.491 / 0.738 / 0.549 | 0.483 / 0.815 / 0.540 |
| mxfp4 | 0.668 / 0.984 / 0.546 | 0.590 / 0.998 / 0.625 | 0.521 / 0.993 / 0.657 | 0.492 / 1.000 / 0.695 |

MXFP4's input gradient there is the equality case of the rigorous bound (every error the same sign
and size): 1.000 with the output rounding margin left over, as it must be.

Planted errors, every one refused on the first step and named (`tests/test_fp4train.py`):

* one GEMM's operand carrying 10x its own rounding (source moved by 9x its rounding before
  quantizing), each of the three GEMMs, each recipe: element bar; also at K 4096;
* a block scale read from the neighbouring block: element bar;
* gradient codes that always round away from zero (each within one step, so the element bar
  passes): format bar on the input gradient, while the keyed rule on the same data passes;
* a GEMM output off by 4 bfloat16 roundings (2^-6), each GEMM, each recipe: kernel bar;
* gradient codes rounded to nearest instead of the keyed rule: quantizer check;
* an input gradient W^T requantized instead of reusing the forward's tiles: weight transpose check.

Claims with a fail before / pass after test:

| claim | measured |
|---|---|
| 2D tiles: both passes read the same weight | 0 values differ with tiles; over 100 differ with 1 x G blocks (nvfp4 and mxfp4, varied magnitude weight) |
| keyed SR of gradients is unbiased | mean of 256 draws: mean abs error 0.0071 (nvfp4) and 0.0111 (mxfp4) vs 0.0726 and 0.0886 for nearest |
| the rotation is exact | (H D a)^T (H D b) = 16 a^T b bit for bit on integer data |
| the rotation lowers MXFP4 weight gradient error on heavy tails | Student t (2 dof), 6 seeds: relative error 0.199 with, 0.227 without |
| the bar has no false alarm | 12 first steps (3 shapes, heavy tails on half) per FP4 recipe, and the aligned repeated value case at K 256 to 16384, all at most 1 |
| a resumed run is bitwise equal | 3 steps, save, load, 3 more: the same weights as 6 steps straight |
| CPU and CUDA give the same bits | nvfp4 and mxfp4 layer outputs and both gradients equal, RTX 5060 Laptop |

Rotation default: ON for both formats (maintainer decision 11-30, the paper's recipe; the NVFP4
end to end difference below, 1.065 with and 1.059 without, is one run and within noise).

Not a claim: for NVFP4 the rotation did not lower the single step weight gradient error here
(Student t: 0.177 with, 0.153 without; sparse spikes: 0.218 with, 0.172 without). E4M3 block scales
of 16 elements already absorb an outlier; the paper's evidence for the rotation is end to end loss
at 12B scale, which this run cannot test.

End to end recipe (`scripts/fp4train_recipe.py`, 600 steps, batch 256, MLP 64 -> 256 -> 256 -> 16,
head in bfloat16, same batches per row; loss = 10 step mean; eval on 2048 held out samples), PC RTX
5070 Ti, CUDA, commit 40b2af30 (losses, accuracy and hashes identical to the RTX 5060 Laptop run on
55c0a788; only the format bar column moved with the review 03 bar):

| row | loss@0 | loss@150 | loss@300 | loss@599 | eval loss | eval acc | vs bf16 | first step format bar | reruns |
|---|---|---|---|---|---|---|---|---|---|
| bf16 | 2.768 | 0.781 | 0.791 | 0.723 | 0.697 | 0.743 | 1.000 | | |
| fp8 (FP8 tensor cores) | 2.768 | 0.786 | 0.793 | 0.725 | 0.700 | 0.744 | 1.004 | | |
| fp8e | 2.768 | 0.782 | 0.789 | 0.729 | 0.699 | 0.748 | 1.002 | 0.593 | |
| nvfp4 | 2.767 | 0.824 | 0.823 | 0.765 | 0.742 | 0.732 | 1.065 | 0.528 | bitwise equal |
| nvfp4, no rotation | 2.767 | 0.827 | 0.830 | 0.772 | 0.739 | 0.728 | 1.059 | 0.528 | |
| mxfp4 | 2.768 | 0.852 | 0.842 | 0.788 | 0.756 | 0.726 | 1.084 | 0.572 | bitwise equal |
| mxfp4, no rotation | 2.768 | 0.855 | 0.850 | 0.800 | 0.765 | 0.723 | 1.097 | 0.572 | |

CPU (16 core Linux server, 2 threads, commit 55c0a788): the same 600 step run passes the same conditions in `tests/test_fp4train_recipe.py` (every row learns, quantized rows within 1.5x of bf16, first step bars at most 1, NVFP4 and MXFP4 reruns bitwise equal); Linux server tests on this commit: 51 passed, 3 CUDA tests skipped.

Wall time (provisional, emulation): 12 to 19 s per FP4 row of 600 steps on either GPU, about 1 s bf16.
`python scripts/fp4_recipe.py --out r.json` runs the same rows and exits 0 on pass.

## MXFP4 rows as one exact int8 GEMM (opt in)

`fp4train.FP4TrainLinear(lin, "mxfp4", mx_int8=True)` (or `convert(model, "mxfp4", mx_int8=True)`)
computes each MXFP4 output whose two rows qualify as one int8 integer dot times one power of two,
and every other output on the float64 block path above. The outputs have the same bits as the
default path; the default (`mx_int8=False`) is unchanged. `quant/mxint8.py` holds the path
(`gemm_int8_rows`, `row_form`) and its derivation.

Why it is exact. An E2M1 value v is one of 0, 0.5, 1, 1.5, 2, 3, 4, 6 with a sign, so 2 v is an
integer c with |c| at most 12. In a row of K elements, block j has the E8M0 scale 2^E_j. Take E_min,
the smallest exponent over the row's live blocks (a nonzero scale and at least one nonzero element),
and the span s, the largest E_j minus E_min. Every element is then (c 2^(E_j - E_min)) 2^(E_min - 1),
one integer per element times one power of two per row. The integers fit int8 when 12 2^s is at most
127: s up to 3 gives at most 96, s = 4 gives 192. A dot of two such rows is the integer dot of their
int8 vectors times 2^(Ea_min + Eb_min - 2). Each product is at most 96 times 96 = 9216 in magnitude,
so an int32 accumulator holds K up to 232,992 (the largest whole number of blocks with 9216 K below
2^31); a longer K is split into such chunks added in int64.

Why it has today's bits. On two qualifying rows every term of today's block loop is an integer
multiple of u = 2^(Ea_min + Eb_min - 2), and every partial sum is at most 9216 K u in magnitude, far
below 2^53 u. So each float64 addition of today's loop is exact and returns the integer dot times u,
which is what the int8 path forms. Both then cast once to the output dtype. A zero result is +0.0 on
both paths.

Which rows take today's path: a span over 3, a NaN block scale (E8M0 code 255; today's path returns
NaN for every output of that row, and so does this one, by running today's path), and a scale that
is not an E8M0 value (not a power of two, infinite, negative, outside 2^-127 to 2^127). The
quantizer itself refuses NaN and Inf input, as before. A row of zero blocks qualifies. On the first
step of every shape the layer also runs today's GEMM and compares bits; a difference raises
`FP4TrainCheckError` with the bar "int8 row path" (a row form read one binade high is refused that
way in `tests/test_mxint8.py`). `int8_stats` on the layer counts the outputs each GEMM took on the
int8 path.

Engines: `torch._int_mm` (int8 times int8 into int32) on the CPU, a Triton `tl.dot` int8 kernel with
int32 accumulation on CUDA. Both are integer arithmetic. The CUDA tests are owed (OWED_GPU.md).
CUDA timing on the L40S (dev record, 2026-12-16, 1500 MHz lock, M = N = 512, K = 4096,
`scripts/mxfp4_int8_rows.py --device cuda --timing-only --reps 20`,
[data/owed07/int8rows_cuda_l40s.json](data/owed07/int8rows_cuda_l40s.json)): on normal operands every
output took the int8 path and the GEMM ran 2.39x faster than the float64 block path (2.1 ms against
5.1 ms); on Student t (2 degrees of freedom) operands 0.12% of outputs qualified and it ran 0.43x (12.0
ms against 5.1 ms). Bits equal to the float64 block path in both.

Tests (`tests/test_mxint8.py`, bit for bit against `fp4train.gemm`): every pair of E2M1 codes in a
two block row with the second block 0 to 5 binades above the first, at base exponents -127, -7 and
122 (4608 by 4608 outputs; exactly the rows of span 3 or less take the int8 path); random rows at
K 4096 with spans 0, 3, 4 and 7 into float32, bfloat16, float16 and float64; a span of exactly 3
(the int8 value 96) taken and exactly 4 refused; zero blocks and zero rows; the E8M0 extremes
(overflow to Inf and underflow to zero after the cast agree); NaN scales; K split into chunks; the
largest reachable int32 sum at K 232,992; operands of the repo's quantizer (nearest, keyed
stochastic, 32 x 32 weight tiles); three training steps with and without `mx_int8` give the same
outputs, gradients and weights.

Pass rate on synthetic data, quantized by `fp4train.quantize` (`scripts/mxfp4_int8_rows.py`,
M = N = 256): the fraction of rows that qualify for activations x (1 x 32 blocks), weights W (32 x 32
tiles) and gradients dY (keyed stochastic), and the fraction of outputs of x W^T and dY W^T on the
int8 path.

| data | K | rows x | rows W | rows dY | outputs x W^T | outputs dY W^T |
|---|---|---|---|---|---|---|
| Gaussian | 1024, 4096, 8192 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Laplace | 1024, 4096, 8192 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Student t, 4 dof | 1024 | 0.9609 | 1.0000 | 0.9609 | 0.9609 | 0.9609 |
| Student t, 4 dof | 4096 | 0.7344 | 1.0000 | 0.6797 | 0.7344 | 0.6797 |
| Student t, 4 dof | 8192 | 0.4570 | 1.0000 | 0.5312 | 0.4570 | 0.5312 |
| Student t, 2 dof | 1024 | 0.3125 | 0.8555 | 0.3203 | 0.2673 | 0.2740 |
| Student t, 2 dof | 4096 | 0.0117 | 0.3477 | 0.0156 | 0.0041 | 0.0054 |
| Student t, 2 dof | 8192 | 0.0000 | 0.0625 | 0.0000 | 0.0000 | 0.0000 |
| Gaussian x with 4 in 1024 channels 30x | 1024 | 0.0312 | 1.0000 | 1.0000 | 0.0312 | 1.0000 |
| the same | 4096, 8192 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 |

All 30 GEMMs had today's bits. A 1024 by 1024 layer at M 512 took every output of all three
training GEMMs on the int8 path on Gaussian data, and 0.959 of the forward outputs (all of both
gradient GEMMs) on Student t (4 dof) activations. The cited preprint reports 97.9% to 99.97% of
rows qualifying (arXiv 2611.00486, measured on Apple M5); that figure is not reproduced here, and
these synthetic rows show where it fails: one outlier channel 30 times the rest puts every
activation row out of span, and heavy tails do so more often as K grows. Real model activations
were not measured.

CPU timing, a 512 by 4096 times 4096 by 512 forward GEMM, median of 9 (CPU dev box only, not a
ranking number; Xeon 8488C, 4 threads, shared with other jobs): Gaussian data, every output on the
int8 path, 14.1 ms against 64.8 ms for the float64 block path (4.6x; over four runs the float64 path
took 31 to 80 ms and the int8 path 13.7 to 14.2 ms). Student t (2 dof), 0.12% of outputs on the
int8 path, 91.2 ms against 68.2 ms: the row form costs about a third more when almost no row
qualifies. No GPU timing exists.

## Not done here

* Native FP4 GEMMs (sm_100 tcgen05 block scaled MMA, or Triton `tl.dot_scaled` on sm_100): this
  module's kernel bar is what such a kernel must pass.
* The emulation's speed is not a claim: it runs float64 einsums and is for correctness and small
  recipe runs.
