# Round once elementwise math

Date: 2026-11-24

Round once math is an opt in mode in which `exp`, `log`, `tanh`, `erf`, `rsqrt` and `sigmoid` give
the same bits on every device, and those bits are the correctly rounded result. It is research item
1.7 of the November research list (idea from arXiv 2510.09180: correct rounding for the basic
operations is what makes results bit identical across hardware; no code or coefficients were taken
from it or from any math library).

```python
from truestar import kernel as K
from truestar.kernel import roundonce as R

y = R.tanh(x)                        # torch tensor in (float16, bfloat16, float32), same dtype out
y = R.erf(x, dtype=torch.float16)    # round once to another output format
fn = K.compile(kernel, "cuda", math="round_once")        # Triton; "cpu" (numba) and "metal" work the same
fn = graph.compile(outputs, "cuda", math="round_once")    # K.Graph passes it to every kernel
```

## Why

Native transcendental functions are not correctly rounded and are not the same across devices.
Measured over all 2^32 float32 inputs on this machine (torch 2.11, Windows, AMD Zen 5 CPU, RTX 5070
Ti), torch's CPU and CUDA float32 results differ in these many inputs:

| function | CPU vs CUDA bits differ | CPU max ulp | CUDA max ulp | CPU not correctly rounded | CUDA not correctly rounded |
|---|---|---|---|---|---|
| exp | 159,926,624 | 0.568 | 1.931 | 2,990,185 | 159,912,805 |
| log | 70,101,668 | 0.974 | 0.864 | 12,460,319 | 72,516,687 |
| tanh | 39,591,514 | 0.513 | 1.815 | 164,766 | 39,501,004 |
| erf | 351,232,384 | 0.784 | 1.037 | 120,059,490 | 370,931,198 |
| rsqrt | 700,499,800 | 1.490 | 1.514 | 556,013,448 | 463,314,104 |
| sigmoid | 53,794,175 | 2,097,151 (*) | 2,097,151 (*) | 170,335,222 | 187,336,683 |

(*) sigmoid of x below about -87.3: both return 0 where the true result is a float32 subnormal up
to 2^21 subnormal steps away. Away from that range the error is ordinary.

How it was measured (`scripts/roundonce_measure.py native`): every float32 bit pattern in chunks of
2^24, torch's own function on the CPU (22 threads) and on CUDA; bits compared with any NaN equal to
any NaN. The ulp error is measured against round once's float64 value without its exception table
(below), whose relative error is at most 9.6 times 2^-53 in the samples, so the ulp numbers are good
to about 1e-8 ulp. "Not correctly rounded" counts inputs whose result differs from the round once
result, which is the correctly rounded one (the exhaustive sweep below).

In float16 and bfloat16 (all 65,536 inputs each, against mpmath) native torch is mostly right, with
two exceptions: torch's CPU `erf` in half precision misses the correctly rounded result for 6,586
float16 and 28,690 bfloat16 inputs (CUDA: 0), and CPU and CUDA disagree on those same inputs. The
other native counts are 0 to 8 inputs per function and format.

## How it works

Each function is a fixed sequence of IEEE 754 float64 operations that are correctly rounded by the
standard (add, subtract, multiply, divide, square root, compare, select) or exact (floor, negate,
absolute value, sign bit, scaling by a power of two built from its bits, splitting a value into
mantissa and exponent). No fused multiply add anywhere. The float64 result is then rounded once to
the output format. Any device that runs the same sequence with IEEE float64 gets the same bits.

The algorithms, written for Truestar (constants derived in the module from exact rational
arithmetic with `fractions` and `decimal`: ln 2 by Python's decimal logarithm, pi by Machin's
formula, series coefficients as exact fractions rounded once to float64):

* **exp**: clamp to [-800, 800] (both limits are beyond float64's range, so they are exact), k =
  floor(x / ln 2 + 1/2), r = (x - k ln2_hi) - k ln2_lo with ln 2 split so that k ln2_hi is exact
  (32 significant bits), Taylor series of degree 13 for e^r on |r| <= ln2 / 2 (remainder below
  2^-57), then two exact power of two scalings 2^floor(k/2) and 2^(k - floor(k/2)).
* **log**: x = m 2^e with m in [1, 2) from the bits, m halved above sqrt 2, s = (m - 1)/(m + 1)
  (both exact for inputs of at most 24 bits), log m = 2 atanh(s) by its series to s^25 (|s| <=
  0.1716), result e ln2_hi + (e ln2_lo + log m).
* **tanh**: on a = |x| clamped at 20: below 1/2, E/(E + 2) with E = expm1(2a) by its Taylor series
  (20 terms); above, (1 - t)/(1 + t) with t = exp(-2a); the sign is copied from the sign bit, so
  tanh(-0) = -0.
* **erf**: on a = |x| below 4, erf(a) = 2/sqrt(pi) a e^(-a^2) sum_n (2a^2)^n / (2n+1)!!, a series
  with only positive terms (no cancellation), nested to 62 levels (tail below 2^-61 of the sum at
  a = 4); a^2 is exact for 24 bit inputs. For |x| >= 4 the result is +-1: erfc(4) = 1.5e-8 is below
  half an ulp of 1 in float32 (2^-25 = 3.0e-8), so every supported format rounds erf there to +-1.
  This is an analytic argument, not a sample.
* **sigmoid**: 1/(1 + exp(-x)). Near 0, sigmoid(x) = 1/2 + x/4 - x^3/48 + ...: for a float32 x the
  part A = 1/2 + x/4 is exact in float64 and is often exactly a float32 rounding midpoint, while the
  true value sits x^3/48 away, far below float64's resolution (the first sweep found 66 such
  inputs). For 2^-26 <= |x| < 2^-14 the result is A + c with c = -x^3/48, and when that sum rounds
  back to A it is moved one float64 ulp towards c, which puts it on the true value's side of every
  midpoint near A.
* **rsqrt**: 1 / sqrt(x), two correctly rounded operations.
* **sqrt** in round once kernels is the IEEE float32 square root (`tl.sqrt_rn`; on the CPU the
  float64 square root of the float32 value rounded to float32, which is the same thing). `neg`,
  `abs` and `not` are exact anyway.

Six float32 inputs have a float64 value closer to a float32 rounding midpoint than the algorithm's
error: five for log (0.0117943827, 9.4726362, 58037908, 1.2783784e23, 5.4983061e28) and one for
sigmoid (-0.0011178852). The exhaustive sweep found them and mpmath settled them; they are stored
with their exact answer in `roundonce.EXCEPTIONS` and selected by exact comparison. None of them is
a float16 or bfloat16 value.

Every NaN result of a Truestar elementwise kernel is the format's canonical quiet NaN (0x7FC00000 in
float32, 0x7E00 in float16, 0x7FC0 in bfloat16). Without that, NaN bits did differ: the cast of a
NaN from float64 to float16 kept payload bits on one device and not the other (all 2,046 float16 NaN inputs), and LLVM may
replace one NaN by another in a float select, so the Triton path sets the canonical NaN on the
integer bits.

The rule holds for elementwise kernels only. On the CPU executor the index steps (`gather`, `index_select`,
`embedding`, `index_copy`, `sort`, `topk`) and the layout ops keep a NaN's sign and payload, and so
do the `amax` and `amin` reductions, which return the first NaN of the slice (docs/SEMANTICS.md,
SEM-INDEXING-1 and SEM-AMAX-2).

### One description, three evaluators

The algorithm is written once against a small set of primitives (`where`, `eq`, `ne`, `div`,
`sqrt`, `floor`, `abs`, `signbit`, `pow2`, `frexp1`) and Python arithmetic. It runs as:

* the torch evaluator (`R.exp`, `R.value64`), on the CPU or a GPU, one tensor op per step;
* Triton source: `@triton.jit` helpers `_ro_exp` and so on, emitted into the kernel module by
  `K.compile(..., math="round_once")`. Those modules set `TS_FP_FUSION = False` and
  `triton_backend.prepare` launches them with `enable_fp_fusion=False`; with fusion on, a probe of
  `a*x + b` style float64 code differed from torch in 97 of 2^20 inputs, with it off in 0;
* numba source for the 'cpu' kernel backend (`fastmath=False`).
* Metal source for the 'metal' backend. Apple GPUs have no float64, so each float64 operation is
  a call into `kernel/softf64_metal.py`: IEEE binary64 on the 64 bit integer holding its bits (add,
  subtract, multiply by 32 bit limbs, divide by long division, square root digit by digit on a 128
  bit radicand, each rounded to nearest even with subnormal results; compare, floor, the exact
  float32 conversions). In round once mode Metal also routes `sqrt` through it, since Metal's
  precise float32 sqrt is not documented as correctly rounded. Nothing here depends on the GPU's
  float rounding or its subnormal flush (the M2 flushes float32 subnormals in arithmetic).

The kernel IR's float32 arithmetic around these functions is unchanged: a round once function takes
the kernel's float32 value, computes in float64 and returns the correctly rounded float32. A kernel
whose output is float16 or bfloat16 then rounds that float32 once more when it stores (see "What
does not work").

### Certified float32 pairs (Triton exp, log, erf and tanh, since 0.3.1)

The float64 sequences above run at the float64 rate, 1/64 of float32 on consumer GPUs, and attention
evaluates exp once per score. The Triton forms of exp and log (`roundonce.triton_source`) therefore
evaluate in float32 first and use the float64 sequence only where they cannot certify the answer:

* **The pair.** The value is computed as h + l, two float32 numbers, using only operations IEEE 754
  rounds correctly on every vendor (float32 + - *, fused multiply add `tl.fma`, `tl.math.div_rn`,
  floor, comparisons, selection) and integer bit steps. exp: k = floor(x / ln 2 + 1/2), r = x - k ln 2
  as a pair with ln 2 split in three float32 parts (the first of 16 bits, so k times it and the
  subtraction are exact), Taylor series to r^12 with the terms from r^7 on in plain float32 and
  the rest as pairs (error free products by fused multiply add, fast two sums), then 2^k as two
  exact scalings. log: x = m 2^e from the bits, m in [sqrt 2 / 2, sqrt 2], s = (m - 1)/(m + 1) as a
  pair (correctly rounded quotient, exact remainder by fused multiply add), log m = 2 s Q(s^2) with
  Q to z^9 (z^4 on in float32), plus e ln 2 by two sums.
  erf (GELU's exact form): below |x| = 0.75 the series 2/sqrt(pi) a sum (-1)^n a^(2n) / (n! (2n+1))
  to n = 14 (n = 8 on in float32); from 0.75 to 4 the Taylor series of degree 16 at the nearest
  of the centres 1.0, 1.5, ..., 4.0 (coefficients 0 to 8 as pairs, selected per element), with
  the coefficients derived at import from erf(c) (positive series) and Hermite polynomials times
  e^(-c^2) in decimal arithmetic; erf is +-1 from 4 on. tanh (GELU's tanh form): below 0.25 its
  series a sum tau_k a^(2k) from Bernoulli numbers (tau_0..tau_4 as pairs); from 0.25 to 10,
  (1 - E) / (1 + E) with E = e^(-2a) from the exp pair and a pair division; +-1 from 10 on.
  For erf and tanh, +-0 takes the float64 helper: its Triton form returns +0 for -0 (the
  exhaustive sweep found this one input), and the fast form keeps those bits.
* **The certificate.** If |l| + bound |h| is below half the float32 spacing on l's side of h (the
  spacing halves below a power of two), every value within the error bound of h + l rounds to h, so
  h is the correctly rounded float32, which is what the float64 sequence returns. bound is 2^-43
  for exp and 2^-42 for log, erf and tanh (`roundonce.FAST_BOUND`). These bounds are **measured**, not proven by
  hand: they are the largest pair error over all 2^32 inputs times a margin of at least 4.
  **The proof that the bits are equal is the exhaustive sweep below**, which is valid for the
  generated source and Triton version it ran with (IEEE float32 operations, no fused multiply add
  contraction: the module launches with `enable_fp_fusion=False`).
* **The fallback.** Any element outside the certified range (exp: x outside [-87, 88.5], where the
  result would be subnormal or near overflow; it returns +0 for x <= -104 and +inf for x >= 89
  directly; log: x not a positive normal float32, with log 1 = 0, log 0 = -inf and log inf = inf
  set directly), NaN, or not certified takes the float64 sequence. A block with at most
  `FALLBACK_SINGLES` (8) such elements evaluates the float64 sequence once per distinct input value
  (a loop over the smallest uncertified bit pattern left, its result written to every element with
  that input); a block with more runs it over the whole block, as before (0.3.0, 12-03: one
  uncertified erf input made a whole 128 x 64 GELU epilogue tile run float64 erf). Each element gets
  the float64 sequence's value on its own input on either path, and whether an element is certified
  depends on its input alone, so the bits never depend on the block, the path, the launch or the
  vendor. The exhaustive sweeps run every block through this code.

No intermediate of a certified element is a float32 subnormal, so a device that flushes float32
subnormals still gives the same bits; Triton's AMD backend keeps them anyway ("ieee" denormal mode).

**Proof, all 2^32 float32 inputs** (`tests/test_roundonce_fast.py::test_all_float32_inputs`,
named only with TRUESTAR_RO_EXHAUSTIVE=1): every bit pattern through the fast `_ro_exp` / `_ro_log`
and through the float64 helper, bits compared, plus the pair's error against the float64 value
(unpatched algorithm, a few 2^-53) at every certified range input. Each sweep is recorded in
`docs/data/roundonce_fast_sweep.json` with the SHA256 of the generated helper source (per Triton
dialect) and the Triton version; `test_sweep_record_matches_this_source` (a default test) fails when
the source or the installed Triton version has no 0 difference record, and the release checklist
reruns the sweep whenever Triton differs from the recorded versions.

| function | GPU | differences | certified range inputs | not certified | largest pair error | bound |
|---|---|---|---|---|---|---|
| exp | RTX 5060 Laptop | **0** of 2^32 | 2,237,595,650 | 1,549 (1 in 1.4 million) | 2^-46.07 | 2^-43 |
| log | RTX 5060 Laptop | **0** of 2^32 | 2,130,706,431 | 11,650 (1 in 183,000) | 2^-44.60 | 2^-42 |
| exp, log | RTX 5070 Ti | **0** and **0** | the same | 1,549 and 11,650 | 2^-46.07 and 2^-44.60 | the same |
| exp, log | Radeon 780M (ROCm, gfx1103) | **0** and **0** | the same | 1,549 and 11,650 | 2^-46.07 and 2^-44.60 | the same |
| erf | RTX 5060 Laptop and Radeon 780M | **0** on each | 704,643,072 | 3,610 (1 in 195,000) | 2^-45.50 | 2^-42 |
| tanh | RTX 5060 Laptop and Radeon 780M | **0** on each | 725,614,592 | 1,554 (1 in 467,000) | 2^-44.70 | 2^-42 |

The three GPUs certify exactly the same inputs and measure the same largest error, as they must:
the pair is IEEE float32 arithmetic. The same run on the 780M also passed the cross vendor tests
against the committed RTX 5060 hashes (tests/test_xvendor.py: cases, programs, causal float32
attention). Every float16 and bfloat16 input through a compiled kernel is checked too
(test_half_inputs_keep_the_canonical_nan): a first version returned 0x7FFFFFFF for every NaN
there on NVIDIA. The kernel adds a zero block after the function (its broadcast); that add folds
into the float64 helper's last step, a select whose NaN arm is a constant, but it ran on the GPU
after the fast form's branch, and an NVIDIA add returns 0x7FFFFFFF for a NaN. The fast form now
ends with the same select.

**Speed** (RTX 5070 Ti, clock locked 2392 MHz, through the GPU lock, two interleaved runs per arm,
before = 0.3.0 release head 91dcc840, after = this change; PROVISIONAL, a short A/B, not a gated
bench row; float32, ms, median; the output SHA256 is equal before and after in every row):

| case | before | after | speedup |
|---|---|---|---|
| round once exp kernel, 2^24 elements | 2.89 to 2.96 ms (5.7 G/s) | 0.199 ms (84.5 G/s; native 93.8) | 14.6x |
| round once log kernel, 2^24 elements | 2.73 to 3.07 ms | 0.208 to 0.211 ms | 13 to 15x |
| round once attention, 128 heads x 64 x 64, d 16 | 0.254 | 0.096 | 2.6x |
| round once attention, 32 x 1024 x 1024, d 64 | 9.96 to 10.54 | 3.07 to 3.44 | 3.1x |
| round once attention, 8 x 4096 x 4096, d 64 | 40.0 to 42.6 | 12.2 to 12.9 | 3.3x |
| same_bits day one transformer (scripts/xvendor_programs.py), batch 32, fp32 / fp16 / bf16 | 1.48 / 1.31 to 1.36 / 1.31 to 1.32 | 1.28 / 1.23 to 1.25 / 1.18 | 1.16x / 1.04 to 1.10x / 1.11x |

The whole day one transformer gains only 1.04x to 1.16x: at its size (batch 32, 64 tokens) the
attention exp was not the main cost. A G14 A/B in one process (RTX 5060 Laptop,
scripts/xvendor_programs.py, median of 20 calls, two interleaved runs per arm, PROVISIONAL) gives:
transformer float32 4.19 ms (float64 functions) -> 3.75 ms (exp and log pairs), 1.12x; float16
3.55 -> 3.10, 1.15x; bfloat16 3.56 -> 3.08, 1.16x; output SHA256 equal in every arm. The erf and tanh
pairs are not measured in this model yet (the A/B's arms with and without them shared one kernel
key), so their effect, and how much of the model's time the transcendental functions take, is open.

### Pitfalls found on the way

* **torch's CPU float64 sqrt is not correctly rounded** on this build (torch 2.11, Windows, AVX512):
  931 of 65,536 random inputs in [0, 1) differ from Python's `math.sqrt` (1.4 percent); CUDA and
  NumPy: 0. The CPU evaluator takes its square root from NumPy. `tests/test_roundonce.py` checks it.
* **torch on CUDA divides by a Python scalar as a multiply by its reciprocal**: `a / 3.0` differed
  from the correctly rounded quotient in 350,825 of 2^20 inputs. Every division here is tensor by
  tensor.
* **numba keeps `float(np.float32(x))` as float32**, so a following `math.sqrt` ran in float32:
  8,357 of the float16 inputs were off by one ulp in rsqrt until the argument became
  `np.float64(np.float32(x))`.
* **The kernel layer stores -0 as +0**: its broadcast adds a block of zeros (`v + tl.zeros`), which
  turns -0 into +0 in both math modes. The round once functions themselves return -0 for tanh(-0)
  and erf(-0) (the torch evaluator keeps it); kernel outputs do not. This is existing kernel layer
  behavior, not fixed here.

## What is proven and what is sampled

| claim | how | result |
|---|---|---|
| float16, all 65,536 inputs, each function: correctly rounded | exhaustive, against mpmath at 200 bits (2000 near a midpoint), rounded by integer arithmetic | 0 mismatches for all six functions, on the CPU and on CUDA |
| bfloat16, all 65,536 inputs, each function: correctly rounded | same | 0 mismatches for all six |
| float16 and bfloat16: CPU and CUDA give the same bits | exhaustive, raw bits | 0 differences |
| float32: float64 error of the algorithm | stratified sample: 160 random mantissas in each of the 255 exponents of both signs, plus 1,201 neighbours of each threshold (overflow, underflow, subnormal, branch points, 0, 1, sqrt 2), about 100,000 inputs per function, against mpmath | max relative error in units of 2^-53: exp 1.51, log 2.72, tanh 3.19, erf 9.64 (|x| < 4), rsqrt 1.49, sigmoid 2.00 |
| float32, all 2^32 inputs: correctly rounded | exhaustive sweep on CUDA, conditional on the error bound B = 16 times the sampled maximum (at least 2^-50): every input whose float64 value lies within B of a float32 rounding midpoint is flagged and checked against mpmath | 0 mismatches for all six after the six exceptions (table below) |
| float32: CPU and CUDA give the same bits | 2^28 random bit patterns per function, raw bits | 0 differences |
| float32: kernels give the torch evaluator's bits | Triton (CUDA) and numba (CPU) kernels with a float32 output, against the torch evaluator: all float16 inputs, all bfloat16 inputs, 2^22 random float32 inputs | 0 differences for all six, Triton vs numba also 0 |
| Apple M2 GPU (Metal, soft float64) gives the CPU evaluator's bits | the soft float64 operations against NumPy float64 on 200,484 operand pairs (edge values, random bit patterns, random normals); the kernels against `R.apply` on all float16 and bfloat16 inputs; then an exhaustive sweep: every one of the 2^32 float32 bit patterns per function through the Metal kernel against the torch CPU evaluator on the same Mac (`ro_sweep.py`, `<research>/mac_real/scripts/`) | 0 differences in every operation and for all six functions over all 2^32 inputs (NaN bits included, -0 and +0 equal); the round once sqrt equals torch's correctly rounded sqrt on 2^20 inputs |
| two machines give the same bits | `scripts/roundonce_hashes.py` on this desktop (Windows, Zen 5, RTX 5070 Ti, torch 2.11 cu128) and on a Modal L4 (Linux, its x86 CPU, torch 2.11 cu130): SHA256 of the torch CPU, torch CUDA and Triton kernel outputs over all float16, all bfloat16 and 2^22 seeded float32 inputs | 72 of 72 hashes equal (docs/data/roundonce_hashes_*.json) |

The float32 sweep in numbers (`scripts/roundonce_measure.py sweep`; "live" excludes NaN inputs,
results that are 0 or below 2^-1000 in float64, and erf at |x| >= 4):

| function | B in units of 2^-53 | live inputs | flagged | mismatches after the exceptions | GPU seconds |
|---|---|---|---|---|---|
| exp | 24.1 | 2,287,909,764 | 35 | 0 | 66.7 |
| log | 43.5 | 2,139,095,038 | 247 | 0 (5 before) | 41.4 |
| tanh | 51.1 | 4,278,190,080 | 36 | 0 | 29.9 |
| erf | 154.3 | 2,164,260,862 | 1,218 | 0 | 40.3 |
| rsqrt | 23.9 | 2,139,095,039 | 256 | 0 | 10.5 |
| sigmoid | 32.0 | 3,282,913,645 | 574 | 0 (66 before the small x path, 1 before the exception) | 24.1 |

So the float32 claim is: correctly rounded for every float32 input, provided the float64 error of
the algorithm stays below B at every input. That bound is measured on a sample, with a margin of 16,
not proven. A float64 error bound proven by hand per function would turn the sweep into a proof; it
is not done.

## Speed

`scripts/roundonce_measure.py speed`, RTX 5070 Ti, float32 in and out, billions of elements per
second (median of 5 rounds of 20 launches; this consumer GPU runs float64 at 1/64 of float32):

| function | n | torch native | Truestar default | Truestar round once | torch evaluator |
|---|---|---|---|---|---|
| exp | 2^24 | 93.8 | 92.5 | 7.47 | 0.52 |
| exp | 2^26 | 94.7 | 93.3 | 7.77 | |
| log | 2^26 | 94.0 | 92.4 | 7.53 | |
| tanh | 2^26 | 88.2 | 89.8 | 2.83 | |
| erf | 2^26 | 82.2 | 82.6 | 1.06 | |
| rsqrt | 2^26 | 95.0 | 87.0 | 14.98 | |
| sigmoid | 2^26 | 94.9 | 93.8 | 4.82 | |

These rows are the float64 sequences; since 0.3.1 the Triton exp and log are certified float32
pairs at about 0.9 of native speed ("Certified float32 pairs" above). Round once kernels are 6 (rsqrt) to 77 (erf) times slower than native here: native elementwise ops
are memory bound, the float64 sequences are compute bound at the 1/64 rate. On a GPU with full rate
float64 (data center parts) the gap is far smaller; not measured. The torch evaluator, one kernel
per step, is 10 to 70 times slower again and is meant for checking, not for speed. All numbers per
size are in docs/data/roundonce_results.json.

## What does not work, or was not done

* **Stores in float16 or bfloat16 round twice.** A kernel computes in float32, so a round once
  function's correctly rounded float32 is rounded again when stored as float16. Over all float16
  inputs that differs from the directly rounded result for exp 2, log 1, erf 2 and sigmoid 7 inputs
  (tanh and rsqrt 0; bfloat16 0 for all). The bits are still the same on every device; they are not
  always the correctly rounded float16. The torch evaluator rounds float64 directly to the output
  format and has no such case.
* **Refused, never silently native** (the codes are in docs/AGENT_INTERFACE.md): a backend other
  than Triton, numba and Metal (TS1089), an unknown `math` value (TS1090), float64 buffers or outputs and non float dtypes (TS1091), ops
  without a round once form such as cos and sin (TS1092), and a loop shape function without one
  (TS1093). Since 2026-11-29 the attention loop shape works: its online softmax uses `_ro_exp`, an
  exact fixed point row sum per key block, spelled fused multiply adds and IEEE `1 / l`, and every
  float16 or bfloat16 conversion of a round once kernel is done on the bits (docs/CROSS_VENDOR.md).
* **ROCm and other GPUs**: on a Radeon 780M the round once kernels of the case matrix give the same
  bits as an RTX 5060 (docs/CROSS_VENDOR.md, 2026-11-29). Other AMD GPUs were not run. The cross device evidence is two NVIDIA GPUs of different generations (Blackwell
  desktop, Ada L4), an Apple M2 GPU (exhaustive float32 sweep, above) and three CPUs on three
  operating systems.
* **Only these six functions.** cos, sin, pow, and the float32 arithmetic around them are not
  covered. Bitwise results for a whole model also need fixed reduction orders (research item 1.4);
  this item covers the elementwise functions only. Triton's float32 division is not checked here.
* **float32 correct rounding rests on a sampled error bound** (above), not on a hand proof.
* **No exhaustive CPU vs CUDA comparison of the round once float32 path**: 2^28 random inputs per
  function, not all 2^32 (the torch evaluator on the CPU would need about 30 minutes for all).

## Files

* `src/truestar/kernel/roundonce.py`: constants, algorithms, the three evaluators, refusals.
* `src/truestar/kernel/triton_backend.py`, `cpu_backend.py`, `compiler.py`, `graph.py`: the `math`
  option and code generation.
* `tests/test_roundonce.py`, `tests/roundonce_ref.py` (the mpmath reference).
* `scripts/roundonce_measure.py` (every number above), `scripts/roundonce_hashes.py` (machine
  comparison), docs/data/roundonce_results.json and docs/data/roundonce_hashes_*.json.
