# Round once elementwise math

Date: 2026-11-24

Round once math is an opt in mode in which `exp`, `log`, `tanh`, `erf`, `rsqrt` and `sigmoid` (and
since 0.4 `expm1`, since 0.7 `cos` and `sin`) give the same bits on every device, and those bits are the correctly rounded result. That is measured for
each function on its own; with round once math alone, a float32 kernel that fuses one of them with
further arithmetic, and layer norm, can differ between the CPU and CUDA by 1 ulp (see "What does not
work"); with `deterministic=True` as well (same bits mode) a fused kernel gives one answer on both (see
"Fused kernels in same bits mode"). It is research item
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
  for exp and 2^-42 for log, erf and tanh (`roundonce.FAST_BOUND`). These bounds were **measured**:
  the largest pair error over all 2^32 inputs times a margin of at least 4. Since 0.4 a derivation
  proves a smaller bound for each pair ("Derived bounds" below), so FAST_BOUND is now shown to be
  sufficient by an argument too, the certificate's own rounding included. The exhaustive sweep below
  stays as the regression test of the generated source and the Triton version it ran with (IEEE
  float32 operations, no fused multiply add contraction: the module launches with
  `enable_fp_fusion=False`), which the derivation, an analysis of IEEE semantics, does not cover.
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

Triton's AMD backend keeps float32 subnormals ("ieee" denormal mode), as NVIDIA does. A few certified
elements do have subnormal intermediates (the derivation found them, 0.4): exp of a subnormal x,
whose result is 1 either way, and the small error terms of the erf and tanh pairs near |x| = 2^-40.
A device that flushes float32 subnormals is not covered there.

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
attention exp was not the main cost. An A/B in one process (RTX 5060 Laptop,
scripts/xvendor_programs.py, median of 20 calls, two interleaved runs per arm, PROVISIONAL) gives:
transformer float32 4.19 ms (float64 functions) -> 3.75 ms (exp and log pairs), 1.12x; float16
3.55 -> 3.10, 1.15x; bfloat16 3.56 -> 3.08, 1.16x; output SHA256 equal in every arm. The erf and tanh
pairs are not measured in this model yet (the A/B's arms with and without them shared one kernel
key), so their effect, and how much of the model's time the transcendental functions take, is open.

### Derived bounds (0.4, opt in)

FAST_BOUND is measured. `kernel/pairbound.py` derives a bound for each pair instead: a forward error
analysis in exact rational arithmetic (`fractions`) of the generated pair source, over a partition
of the certified range. The result D bounds |h + l - f(x)| / |f(x)| for every float32 input of the
certified range. It is smaller than FAST_BOUND for all four default pairs, so the default
certificate is now covered by an argument and not only by the sweep, and a certificate with D
itself (`TRUESTAR_RO_BOUNDS=derived`) leaves 3.1 to 5.4 times fewer inputs to the float64
fallback. No proof tool was used or copied: the lemmas are the textbook
facts about IEEE 754 round to nearest, applied by hand in Python.

| function | derived D | FAST_BOUND (measured, default) | largest measured pair error (GPU sweep / CPU mirror sweep) | derived certificate constant (`DERIVED_CERT`) |
|---|---|---|---|---|
| exp | 2^-45.61 | 2^-43.00 | 2^-46.07 / 2^-46.07 | 2^-45.42 |
| log | 2^-43.69 | 2^-42.00 | 2^-44.60 / 2^-44.60 | 2^-43.68 |
| erf | 2^-44.66 | 2^-42.00 | 2^-45.50 / 2^-45.50 | 2^-44.42 |
| tanh | 2^-43.81 | 2^-42.00 | 2^-44.70 / 2^-44.70 | 2^-43.68 |
| rsqrt | 2^-44.63 | none (opt in) | 2^-45.89 / 2^-45.89 | 2^-44.42 |
| sigmoid | 2^-44.18 | none (opt in) | 2^-44.88 / 2^-44.88 | 2^-44.00 |

The measured error is against the float64 value of the unpatched algorithm, which is itself a few
2^-53 off; that is far below the gap between the two, the derived bound being 1.4 to 2.4 times the
largest measured error in every row. The CPU mirror sweep measures exactly the GPU's largest errors.

**How the derivation goes.** For each pair:

1. **Pieces.** The certified range is cut at the binades, at the runs of the exp reduction's
   integer k and of the erf centre index (both monotone in x, so a bisection on the mirror below
   finds the exact float32 boundaries), where e^r crosses 1 (and, for sigmoid, where 2^-k + e^r
   does), and each part into a few equal pieces: 181 pieces for log up to 1,595 for exp.
2. **Enclosures.** On a piece every intermediate float32 value is enclosed in a rational interval,
   and its distance to the ideal value (the same formula with exact operations, exact constants and
   the exact input) is bounded. A rounded float32 operation whose exact result has magnitude at
   most M adds at most half an ulp at M's float32 exponent, 2^(max(e(M), -126) - 24), or
   2^(e - 25) when M is the power of two 2^e itself (every smaller value has the lower exponent);
   the enclosure of a rounded value is snapped outward to float32 values, since round to nearest
   is monotone and keeps float32 values.
3. **Error free steps** add nothing only when the enclosures prove their condition: Sterbenz's
   subtraction (u = a - c in erf, f = m - 1 in log), k L1 exact (16 by 8 bits), x - k L1 exact
   (both on a grid of min(ulp(x), 2^-16), the result below 2^24 grid steps), the exact error of a
   product (fma(a, b, -RN(a b)), exact when ulp(a) ulp(b) is at least 2^-149), the exact remainder
   of a correctly rounded quotient (log's s, the tanh and sigmoid quotients), Knuth's two sum
   (always), Dekker's fast two sum (when the larger operand's exponent is at least the other's). A
   fast two sum the enclosures cannot show exact gets its rounding counted instead (erf: once,
   where a Taylor partial sum crosses 0 inside a piece).
4. **Pair steps.** (h, l) z + c is written in the source as an error free product, two rounded
   fused multiply adds, a two sum and a fast two sum. Their sum is (h + l) z + h zl + c_h + c_l
   plus four roundings, exactly, because the error free parts cancel; so the step's error is
   |V| err_z + err_V |z| + |l zl| + |c_h + c_l - c| plus those roundings (`pairbound.pair_step`).
   The other segments (exp's reduction and final correction, log's quotient, square and product,
   the tanh and sigmoid quotients, the rsqrt residual) have their identities written next to
   their code.
5. **Constants** against their true values: exact rationals for 1/n!, 1/(2n + 1), the small erf
   series and tanh's Bernoulli coefficients; for ln 2, 2/sqrt(pi) and the erf centre coefficients
   (erf(c) by its positive series with a geometric tail bound, the derivatives by Hermite
   polynomials times e^(-c^2)) an enclosure from pi by Machin's formula with its remainder and
   Python's correctly rounded decimal ln, exp and sqrt at 100 digits, widened by 10^5 decimal
   ulps. tests/test_pairbound.py checks each enclosure against mpmath at 400 bits.
6. **Truncation.** The Lagrange remainder (exp: |r|^13 / 13! e^|r|; the erf centres: |u|^17 / 17!
   times a bound of 2/sqrt(pi) H_16 e^(-x^2) on the piece, H_16 by interval evaluation), the first
   omitted term of an alternating series with decreasing terms (erf below 0.75), the tanh tail
   from |tau_k| < 3 (4/pi^2)^(k+1), the log tail z^10 / 21 / (1 - z), the rsqrt expansion tail
   |eps|^3 / (1 - |eps|).
7. **Argument reduction.** |k| |L1 + L2 + L3 - ln 2| plus the three roundings of the reduction.
8. **Relative.** The absolute bound divided by a rational lower bound of |f| on the piece
   (monotonicity and series lower bounds), at least 2^-70 everywhere.

**The certificate's own rounding** (`pairbound.certificate_covers`). `_ro_sure(h, l, B)` passes only
if RN(|l| + RN(|h| B)) < hs, hs the half spacing on l's side of h, a power of two. Round to nearest
is monotone and keeps hs, so |l| + RN(|h| B) < hs, and RN(|h| B) >= (1 - 2^-24) |h| B while |h| B is
normal (|h| >= 2^-70 on every certified range). With |h + l - f| <= D |f| and
|f| <= |h| (1 + 2^-24) / (1 - D), the condition D (1 + 2^-24) / (1 - D) <= B (1 - 2^-24) makes f lie
strictly inside the rounding interval of h on l's side; on the other side D |f| < 2^-26 |h| is
below the smaller half spacing, 2^-25 |h|. So h = RN32(f). DERIVED_CERT is the smallest float32 of
3 significant bits meeting the condition; FAST_BOUND meets it too, with room to spare.

**What this proves and what it does not.** Certified h is the correctly rounded float32 of f(x),
for every certified input, given IEEE float32 semantics (round to nearest even, gradual underflow,
an exact fused multiply add, a correctly rounded division and square root) and given that the
analysed text is the generated source: `pairbound.RECORDED` holds the SHA256 of each analysed
`_ro_<f>_pair` text and a default test fails when the generator changes it. That h is also the
float64 sequence's result still rests on the float64 sequence being correctly rounded, which is the
exhaustive sweep above, conditional on its sampled float64 bound; the CPU sweep below checks every
certified result against the float64 sequence directly. The derivation is a Python program, not a
machine checked proof (no Coq or other certificate). That the Triton compiler emits those IEEE
operations is what the GPU sweep records show, per source and Triton version. The roundings assume
gradual underflow: a device that flushes float32 subnormals is not covered for the inputs whose
error terms are subnormal (exp of a subnormal x, where h = 1 either way, and the erf and tanh pairs
near |x| = 2^-40).

**The mirror** (`kernel/pairmirror.py`). The derivation's piece boundaries and the CPU sweep run the
pairs on the CPU. The mirror restates nothing: it executes the Python text that
`roundonce.triton_source` generates, with `tl` and `libdevice` bound to NumPy operations of the
same IEEE semantics, so every constant and split parameter flows from the generator. `tl.fma` is
an exact float32 fused multiply add from float64 operations: the product of two float32 values is
exact in float64, the sum and its exact error come from a two sum, the sum is moved to the odd
neighbour when it is inexact (round to odd at 53 bits), and one rounding to float32 then equals the
direct rounding, since 53 >= 24 + 2 (checked against Fraction arithmetic on random, subnormal,
cancelling and signed zero operands, tests/test_pairmirror.py). The mirror of the whole fast
form gives the torch evaluator's bits on random and edge inputs for all six functions, and over the
certified ranges it certifies exactly the inputs the GPU sweeps certified (exp 1,549, log 11,650,
erf 3,610, tanh 1,554, the GPU table above) with the same largest errors. That the mirror is bitwise
equal to the Triton pair on a GPU is tested by `test_mirror_equals_the_triton_pair`, owed
(OWED_GPU.md).

**Inputs left to the fallback, all inputs of each certified range** (`scripts/roundonce_cpu_sweep.py`,
`docs/data/roundonce_cpu_sweep.json`; erf and tanh swept on x > 0 and doubled, the pair runs on |x|;
CPU dev box only, the seconds there are not a speed number):

| function | certified range inputs | not certified, FAST_BOUND (default) | not certified, derived | certified results that differ from the float64 sequence (either bound) | largest pair error |
|---|---|---|---|---|---|
| exp | 2,237,595,650 | 1,549 | 286 | 0 | 2^-46.07 |
| log | 2,130,706,431 | 11,650 | 3,681 | 0 | 2^-44.60 |
| erf | 704,643,072 | 3,610 | 858 | 0 | 2^-45.50 |
| tanh | 725,614,592 | 1,554 | 506 | 0 | 2^-44.70 |
| rsqrt | 2,130,706,432 | none (opt in) | 2,794 | 0 | 2^-45.89 |
| sigmoid | 2,024,669,185 | none (opt in) | 1,029 | 0 | 2^-44.88 |

GELU: the 0.3 profile found 4 uncertified erf inputs out of 524,288 in one GELU, enough to send whole
8,192 element tiles to the float64 sequence before the single value fallback. On synthetic GELU
inputs (pre activations normal with standard deviation 2, 16 draws of 524,288, the erf argument
x / sqrt 2 and the tanh form's argument, each a float32 computation) the mirror counts 3.31
uncertified erf inputs per draw with FAST_BOUND and 0.56 with the derived bound (53 and 9 in all),
and 3.38 and 1.25 for tanh (54 and 20): docs/data/gelu_uncertified.json, recomputed draw by draw by
tests/test_gelu_recount.py (recount of 2026-12-16; an earlier dev measurement with other draws gave
3.88 and 0.38, 4.25 and 1.19).
GPU speed A/B on the L40S (2026-12-16, 1500 MHz lock, `scripts/xvendor_programs.py run` through
`bench_run.py`, 5 rounds of 20, ms per batch of 32, `same_bits` mode; benchspec QUOTABLE files, one run each, not a v2 ranking row): default against
`TRUESTAR_RO_BOUNDS=derived TRUESTAR_RO_PAIRS=all`: MLP float32 0.0669 / 0.0684, float16 0.0811 /
0.0811, bfloat16 0.0804 / 0.0811; transformer float32 0.2632 / 0.2472, float16 0.2722 / 0.2562,
bfloat16 0.2651 / 0.2625. The output bits were the same in both modes for all six programs. So the
switches buy about 6% on the float32 and float16 transformer and nothing on the MLP; under the 1.15x
bar, not a case for making them the default on speed.
[data/owed07/xvp_default_l40s.json](data/owed07/xvp_default_l40s.json),
[data/owed07/xvp_derived_l40s.json](data/owed07/xvp_derived_l40s.json).

**Switches** (docs/SWITCHES.md). `TRUESTAR_RO_BOUNDS=derived` writes DERIVED_CERT into the certificates instead of FAST_BOUND. The pairs are unchanged; the
generated source, and so `fast_source_sha256` and the kernel cache key, change with the constant.
`TRUESTAR_RO_PAIRS=all` adds the rsqrt and sigmoid pairs below to the fast functions. Both are off
by default. `test_sweep_record_matches_this_source` requires an exhaustive GPU sweep record of the
generated source; docs/data/roundonce_fast_sweep.json holds 0 difference records of the opt in
sources (both switches set) on an A10G with Triton 3.8.0 and an L40S with Triton 3.6.0, and ROCm
sweeps of them are owed (OWED_GPU.md). Making the derived bound and the two pairs the default is
an owner decision. Another value of either variable is refused (TS1090).

**rsqrt and sigmoid pairs** (opt in, `roundonce._fast_triton_rsqrt`, `_fast_triton_sigmoid`), in
the style of the others: IEEE float32 operations, `tl.fma`, `tl.math.div_rn`, `tl.math.sqrt_rn`,
integer bit steps, the same certificate, single value fallback and canonical NaN ending.

* **rsqrt**: x = m 4^j from the bits (m in [1, 4)), y = RN(1 / RN(sqrt m)), eps = 1 - m y^2 from the
  error free square of y and two fused multiply adds, h + l = y + y eps (1/2 + 3 eps / 8) by a fast
  two sum, scaled by 2^-j exactly. Only positive normal finite x are certified: 0 (+inf, and -inf
  for -0), negative, subnormal, infinite and NaN inputs take the float64 helper.
* **sigmoid**: sigmoid(x) 2^k = 1 / (2^-k + e^(-x) 2^-k) with e^(-x) = (eh + el) 2^k from the exp
  pair: a two sum of 2^-k and eh, its error plus el rounded once, a pair quotient (exact remainder,
  one correction), scaled by 2^-k exactly. Certified for -87 <= x <= 32 (normal results); above 32
  the result is 1 (sigmoid(32) > 1 - 2^-25), at or below -104 it is +0 (sigmoid(x) < e^x < 2^-150).
  The float64 sequence's own special cases go to its helper: its small x path
  (2^-26 <= |x| < 2^-14) and its EXCEPTIONS input, besides subnormal results and NaN.

Over all 2^32 inputs the mirrored rsqrt and sigmoid fast forms (pair, certificate, special values,
fallback) give the float64 sequence's bits (numba evaluator), 0 differences (table above).

#### Narrow outputs

A kernel that stores a round once function's float32 result as float16 or bfloat16 writes
RN_n(RN32(f)) (the double rounding noted under "What does not work"; those bits stay as they are,
changing them is an owner decision). The value stored depends on RN32(f) only through which side of
the narrow format's decision points it falls: each narrow rounding midpoint, the overflow threshold
and the subnormal and zero edges, each widened to the float32 values rounding onto it, that is the
midpoint plus or minus half a float32 spacing. `pairmirror.narrow_certified` tests that without
listing them: f lies in [v - R, v + R] (v = h + l scaled, R from the bound), so RN32(f) lies in
[RN32(v - R), RN32(v + R)] and, both roundings being monotone, RN_n(RN32(f)) lies between the narrow
roundings of the two ends; when those are equal the stored value is certain and equals RN_n(h).
Over every input of every certified range (the CPU sweep above) with the derived bound, the inputs
it does not certify are:

| function | float16: not certified | bfloat16: not certified | float32: not certified (derived) |
|---|---|---|---|
| exp | 0 | 0 | 286 |
| log | 0 | 0 | 3,681 |
| erf | 0 | 0 | 858 |
| tanh | 0 | 0 | 506 |
| rsqrt | 1 | 0 | 2,794 |
| sigmoid | 0 | 0 | 1,029 |

and every narrow certified result equals the float64 sequence's float32 result rounded to the narrow
format (0 differences). So for a direct narrow store the pair alone decides every input of its
certified range but one: rsqrt of 0x587ffffe (2^50 (1 - 2^-24)), whose result lies just above 2^-25,
the float16 rounding point between 0 and the smallest subnormal; that input is not float32
certified either. This is not wired into code generation: the motivating kernels (GELU, SiLU, the
attention softmax) never store the function's value directly, it feeds more float32 arithmetic
first, so they need RN32(f) itself; a direct store of f(x) alone would need a use analysis that
triton_backend does not have (an expression may be shared by several outputs) and a float32 form
of the test for the GPU (the mirror's uses float64). A cheaper evaluation for narrow stores is
likewise not built.

### expm1 (0.4, 2026-12-07)

AdamW's bias correction 1 - b^t is computed as -expm1(t ln b) (train/optim.py), because 1 - exp
cancels for b = 0.999 and small t. Until 0.4 expm1 had no round once form, so every same_bits
(cross vendor) training program with Adam or AdamW stopped at TS1092 on every GPU, and no cross
vendor attestation of a training run could be recorded (scripts/attest_cross_machine.py).

* **expm1**: below |x| = 1/2, x times the series sum x^n / (n+1)!, n = 0..19 (the tanh series'
  coefficients; for x < 0 the terms alternate, but every Horner partial sum stays within 0.78 to 1.3
  times its leading coefficient, so nothing cancels); from 1/2 on, exp(x) - 1 with the exp sequence
  above, which loses at most a factor 2.6 (x >= 1/2) or 1.6 (x <= -1/2) of its relative error.
  -inf gives -1, +inf gives +inf, the sign of zero is kept. It has no float32 pair (every element
  runs the float64 sequence) and no 16 bit table (`halftable.TABLE_FUNCTIONS` keeps the six tabled
  functions; an expression holding expm1 is computed inline, with the same bits).
* Proof, the same as the other functions: float16 and bfloat16, all 65,536 inputs each, 0
  mismatches against mpmath; float32 sample of 100,223 inputs, maximum relative error 2.31 x 2^-53
  (at x = 0.500024); exhaustive float32 sweep on an RTX 5070 Ti with B = 4.1e-15: 52 inputs
  flagged, 0 mismatches against mpmath, so expm1 needs no exception (docs/data/roundonce_results.json,
  tests/test_roundonce_expm1.py). GPU records on the L40S and a second chip are owed.

### cos and sin (0.7, ROADMAP 05-27a, 2026-12-16)

The rotary tables of a RoPE decoder take cos and sin of position times frequency. Until 0.7 they
had no round once form, so a same_bits (cross vendor) program of any RoPE decoder stopped at TS1092,
`truestar rlpair --mode same_bits` included (docs/RL_PAIR.md).

* **Domain.** |x| <= `TRIG_MAX` = 2^24. A RoPE angle is a position times a frequency of at most 1, so
  this covers 16.7 million positions. Beyond it, and for +-inf and NaN, the result is the canonical
  NaN: the reduction below is exact only while k < 2^24, and no reduction for all float32 inputs
  (2/pi to about 150 bits times the significand) is written in this form yet.
* **Reduction.** k = floor(x 2/pi + 1/2); r = ((x - k P1) - k P2) - k P3, with pi/2 = P1 + P2 + P3
  to 2^-110, P1 and P2 of 29 significant bits each (derived from the module's own pi, an exact
  rational). k P1 and k P2 are exact products for k < 2^24, x - k P1 is exact (Sterbenz: the two lie
  within a factor 2 when k != 0), and the second subtraction is exact whenever r is small. The
  quadrant k mod 4 = k - 4 floor(k/4) is exact.
* **Series** on |r| <= pi/4 (plus a rounding of k): sin r = r + (r z) S(z), S the Taylor series to
  z^9 (r^21); cos r = (1 - z/2) + z^2 C(z), C to z^9 (r^22), with 1 - z/2 kept as its rounded value
  plus its exact rounding error, so cos keeps the digits of z/2 near 0. z = r^2. sin(-0) = -0, the
  sign of zero kept on the way in.
* **Proof** (`scripts/roundonce_measure.py trig`, on the CPU, 16 processes of an Intel Xeon Platinum 8488C machine, about 2 minutes
  per function; docs/data/roundonce_results.json, `trig_cpu_sweep`):

| function | sampled max error (2^-53) | B (2^-53) | live inputs | flagged | mismatches | float16 / bfloat16 exhaustive |
|---|---|---|---|---|---|---|
| cos | 2.85 (x = 1977.70) | 45.5 | 2,533,359,618 | 16,714 | 0 | 0 / 0 |
| sin | 2.66 (x = 10508.49) | 42.6 | 2,533,359,616 | 15,372 | 0 (2 before the exception) | 0 / 0 |

  Every float32 input with |x| <= 2^24, both signs, runs through the float64 sequence; flagged are
  those within B of a float32 rounding midpoint, plus every result below 2^-14 with |x| > 3/4 (x next
  to a nonzero multiple of pi/2, where the reduction cancels most), each checked against mpmath. The
  sample is 87,367 inputs (160 random mantissas per binade inside the domain, threshold neighbours,
  and 20,000 RoPE angles). The one exception pair is sin(+-9830.3984375) (`EXCEPTIONS`). As for the
  other functions, the float32 claim is conditional on the sampled bound, with a margin of 16 and the
  cancellation cases checked directly.
* **Evaluators.** The torch, numba (CPU kernels), Triton (CUDA and HIP) and Metal forms are generated
  from the same description, as for the others (tests/test_roundonce_trig.py: the numba kernel against
  torch on the CPU; Triton against the CPU on CUDA in the GPU tests). No float32 pair and no 16 bit
  table (cos and sin run the float64 sequence for every element).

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

### Fused kernels in same bits mode (0.6, 2026-12-09)

With `deterministic=True` as well (the referee's set `deterministic=True, math="round_once",
order_free=True`, and the cross vendor mode), a fused kernel gives one answer on the CPU and on the
GPU. The 'cpu' backend then computes as the Triton kernel does: every add, sub, mul, div, maximum and
minimum is one IEEE float32 operation (the float64 result of two float32 operands rounded once to
float32, which is the correctly rounded float32 result since 53 >= 2 x 24 + 2), every Python float
constant is the float32 it rounds to, a row length is a float32 and a reduction's value is a float32.
Every float output stores a NaN as the canonical quiet NaN on both backends: the Triton float32 store
selects 0x7FC00000 on the integer bits (`_ts_to_f32c`), the numba float32 store writes it on the
integer bits, and a numba float16 or bfloat16 output gets 0x7E00 or 0x7FC0 after torch's cast.

Why. Measured on an NVIDIA L4 against its host CPU before this rule (numba, torch 2.15.0, Triton
3.9.0): `sigmoid(x) - x / 3` in one float32 kernel differed in 353 of 2,368 elements (37 x 64) and
8,304 of 37,000 (37 x 1000), a float32 layer norm in 493 of 2,368, `(x * 0.1 + 0.3) * x + 1.7` in 798
of 2,368, while each operation alone agreed. Every difference was 1 ulp. The cause was the numba
kernel's arithmetic, not a contraction: its LLVM IR had `fdiv double` and `fsub double` and no
`contract`, `fast` or `reassoc` flag and no fused multiply add (numba compiles with fastmath off), and
the Triton PTX had `div.rn.f32` and `sub.rn.f32` and no `fma.rn.f32` (enable_fp_fusion=False). The
CPU result was the float64 value of the whole expression rounded once (0 of 2,368 differ from that),
the GPU result the float32 operations one at a time (0 of 2,368 differ from that): numba types a
float32 divided by a Python float, or anything with a float64 accumulator or a helper's value, as
float64 until the store (see "Which compositions can be tabled"). NaN bits differed too: the
Triton float32 store wrote 0x7FFFFFFF (an NVIDIA add or multiply of a NaN) where the CPU wrote
0x7FC00000, and the numba bfloat16 store wrote 0xFFFF where Triton wrote 0x7FC0.

Outside same bits mode nothing changes: the default mode, round_once alone and deterministic alone
keep their mixed float32 and float64 CPU arithmetic, their NaN stores and their cache keys
(`tests/test_same_bits_fused.py::test_default_and_round_once_alone_keep_their_programs`). The rule is
`cpu_backend.SAME_BITS_VERSION` in the key of every numba kernel of the mode, and `f32_nan_store` in
the key of its Triton kernels. Tests: a fused kernel equals its operations run as separate kernels on
the CPU and on the GPU (sigmoid minus a quotient, layer norm with and without weight and bias at
widths 64, 1000 and 4096), and eleven fused cases in float32, float16 and bfloat16 at widths 64 and
1000 on inputs with infinities, signed zeros, subnormals, huge values and NaNs of several payloads
give the same bits on the GPU as on the CPU, every NaN canonical.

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
| Apple M2 GPU (Metal, soft float64) gives the CPU evaluator's bits | the soft float64 operations against NumPy float64 on 200,484 operand pairs (edge values, random bit patterns, random normals); the kernels against `R.apply` on all float16 and bfloat16 inputs; then an exhaustive sweep: every one of the 2^32 float32 bit patterns per function through the Metal kernel against the torch CPU evaluator on the same Mac (`ro_sweep.py`, the unpublished research notes) | 0 differences in every operation and for all six functions over all 2^32 inputs (NaN bits included, -0 and +0 equal); the round once sqrt equals torch's correctly rounded sqrt on 2^20 inputs |
| certified float32 pairs (exp, log, erf, tanh; rsqrt, sigmoid opt in): h + l within D of f(x), so a certified h is RN32(f(x)) | derivation in exact rational arithmetic over every piece of the certified range (kernel/pairbound.py, "Derived bounds"), the certificate's own rounding included; not machine checked | D from 2^-45.61 (exp) to 2^-43.69 (log), below FAST_BOUND for all four default pairs |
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

## 16 bit input tables (opt in, 0.4)

A float16 or bfloat16 value has 65,536 bit patterns. When a round once function's input is such a
value, its result can be read from a table of 65,536 entries built once from the float64 sequence.
Each entry is the existing path evaluated at that input, so a lookup returns exactly the bits the
float64 sequence would. Tables are opt in; without `half_tables` nothing changes (the cache key of
a kernel without the option is the same as before; `scripts/kernel_diff.py compare 61a79c69`
found no default program affected and every generated kernel the same, the only additions being
the two new table source templates, which no default kernel uses).

```python
from truestar.kernel import halftable as H

t = H.function_table("erf", "float16", "float32")   # 65,536 entries, t.values, t.sha256
y = H.apply("erf", x16)                               # R.apply's bits for a float16 tensor
fn = K.compile(kernel, "cpu", math="round_once", half_tables=True)            # functions
fn = K.compile(kernel, "cuda", math="round_once", half_tables="expressions")  # GELU, SiLU
fn.half_tables     # the tables the kernel reads (kind, format, SHA256), or why it reads none
```

### Function tables

`function_table(name, input, output)` covers the six functions, the input formats float16 and
bfloat16, and these output formats:

| output | what the entry is | the same bits as |
|---|---|---|
| float32 | the correctly rounded float32 | the kernel helper `_ro_<name>` (numba, Triton), `R.apply(name, x, torch.float32)` |
| float16, bfloat16 | rounded once from float64 | `R.apply(name, x, dtype)` |
| float16_via_float32, bfloat16_via_float32 | the float32 result rounded again, NaN canonical | the store of a round once kernel with a half output (the twice rounded store under "What does not work", kept) |

The tables are built by the torch evaluator and cached per function, input and output format. The
SHA256 of every table's bits is recorded in `docs/data/halftables.json`
(`PYTHONPATH=src python -m truestar.kernel.halftable` prints it), and the float16 output table of
float16 inputs (and the bfloat16 one of bfloat16) has the hash `tests/test_roundonce.py` pins for
the mpmath proven result. The twice rounded tables differ from the directly rounded ones in exactly
the documented inputs: float16 exp 2, log 1, erf 2, sigmoid 7, tanh and rsqrt 0, bfloat16 0.

Found on the way, not changed: the 'cpu' backend stores a half output by torch's cast of the
float32 result, and torch 2.15 on this box casts a float32 NaN to the bfloat16 0xFFFF; Triton's
round once store writes the canonical 0x7FC0. So a 'cpu' round once kernel with a bfloat16 output
writes other NaN bits than the Triton one (every other bit is the same). The via tables hold the
canonical NaN; a kernel's store is not touched by tables, so each backend keeps its own NaN bits.
In same bits mode (with `deterministic=True`, "Fused kernels in same bits mode" above) the 'cpu'
half store writes the canonical NaN too.

### Which compositions can be tabled

A kernel computes the operations around a round once function in its own arithmetic, and that
arithmetic is not the same on every backend. Triton round once kernels compute in float32: each
constant is rounded to float32, each operation is one IEEE float32 operation, nothing is contracted.
The numba backend computes a float32 times a float32 in float32 but anything with a Python float
constant, or with a helper's result, in float64: GELU `0.5 * x * (1 + erf(x / sqrt 2))` of a float16
x is a float64 value there, rounded only by the store. Over all float16 inputs the 'cpu' kernel's
float32 GELU differs from the same expression evaluated one IEEE float32 operation at a time (the
Triton arithmetic, evaluated with torch float32 on the CPU, not run on Triton) for 9,028 of 63,489
inputs (bfloat16: 1,883 of 65,281). A table built from a float64 or mpmath GELU, or from one
backend's arithmetic, is therefore not another backend's kernel value. What is valid:

* **The node is a function of one 16 bit value.** Every leaf of the subexpression is the same
  float16 or bfloat16 value (a plain load of such a buffer, or `rnd_float16` / `rnd_bfloat16`) or a
  constant. No index, size, reduction or second value; no strided load (it may read its pad value,
  which need not be a 16 bit value).
* **The entry is the backend's own code for the node, at the backend's type.** numba: the code the
  cpu backend generates for the node, compiled alone (`fastmath=False`), its entries of the type
  numba infers for it, which is the type the kernel computes it in (float32 for SiLU, float64 for
  GELU). Triton: a builder kernel in the same module (`_ht_build<slot>`, launched with
  `enable_fp_fusion=False` like the kernel) runs the kernel's own generated lines over all 65,536
  inputs on the device and stores the float32 bits.
* **Every operation is deterministic given its operands.** IEEE + - * /, sqrt, the round once
  helpers, comparisons, selections, maximum and minimum, the 16 bit roundings. Then every entry that
  is a number is the inline value bit for bit: a number result of IEEE operations does not depend on
  where the code runs, and a NaN operand's payload can only reach a NaN result (comparisons and
  selections read no payload).
* **NaN entries are not used.** A NaN's sign and payload are where the inline code may differ by
  context (LLVM may commute the operands of an add of two NaNs; an NVIDIA add returns 0x7FFFFFFF).
  So an element whose expression entry is NaN is computed inline, as today: per element on the CPU,
  per block holding such an element on Triton. Function table NaN entries are used: the helper sets
  the canonical NaN itself, whatever the input's payload, and the Triton lookup ends with the
  helper's own NaN select (`_ht_fin`). Where the kernel stores a NaN as computed (a one axis CPU
  kernel with several outputs, SEM-ELEM-12) rather than as the canonical NaN, LLVM is free to give
  the inline fallback another NaN than the same line gives in the kernel without tables (it may
  replace one NaN by another in a float select, as above): that element is a NaN in both, its sign
  and payload are not specified.

`half_tables=True` (or "functions") tables a round once function applied directly to a 16 bit value
(`sigmoid(x)` in SiLU, not the `erf(x / sqrt 2)` in GELU, whose argument is not a 16 bit value).
`half_tables="expressions"` tables every largest subexpression of one 16 bit value that holds a
round once function and is a number (a comparison is not tabled; its operand is): the whole GELU,
both GELU forms, SiLU `x * sigmoid(x)` (in SwiGLU `silu(g) * u` the product with u is computed),
softplus, a select of one value.

**The gated multiply.** x * g(x) with the gate g = 0.5 (1 + erf(x / sqrt 2)) tabled and the multiply
done by the kernel gives today's bits too: the multiply is the kernel's own correctly rounded
operation on the same two operands. It is not exact in float32 in general: x has 11 (float16) or 8
(bfloat16) significant bits and g up to 24, so the product needs up to 35 or 32 bits. With g the
float32 gate, the float32 product is inexact for 34,448 of 63,488 finite float16 products (bfloat16:
6,496 of 65,280); it is exact in float64, which is the 'cpu' GELU's case. Exactness is not what makes
the bits equal; one IEEE multiply rounds the same way on every device. In "expressions" mode the
whole x * g(x) is one table, since it is itself a function of x, which saves the multiply and the
second read.

### In the kernel layer

Detection is in the IR (`halftable.sites`): a load of a float16 or bfloat16 buffer keeps its format
in the IR, and `rnd_float16` / `rnd_bfloat16` say so for a fused value, so no explicit API is needed.
In the kernel the index is the 16 bit pattern computed from the value's float32 bits (bfloat16: the
high half; float16: 13 fraction bits dropped and the exponent rebiased, a subnormal as |x| 2^24),
every NaN reading the canonical NaN's entry. The tables are kernel arguments: numba gets the arrays
after its size arguments (`TS_HALF_TABLES` of the generated module); a Triton elementwise or row
kernel gets each table's device address (`HT0`, `HT1`, after `ROWS` and `LANES`) and gathers from
global memory. Triton contraction, convolution, window and attention kernels compute the functions
inline and their `half_tables` note says so. Every kernel is still checked against float64 on its
first call.

Proof (CPU, this box; `tests/test_halftable.py`): every function table entry equals `R.apply` for
all 65,536 inputs of both formats and the three direct output formats; the via tables equal torch's
cast of the float32 result (NaN canonical); numba kernels with `half_tables=True` give the bits of
the same kernel without tables for all inputs, six functions, two input formats and three output
formats; with `"expressions"`, GELU, tanh GELU, SiLU, softplus and the gate, float32 and half
outputs (a NaN output a NaN in both, its payload not compared); and in context (a GELU times a float32 weight, SwiGLU, a rounding leaf, a row sum, a
contraction operand, with NaN and infinities), in both modes. The Triton tests are written and owed
on a GPU (OWED_GPU.md).

**Speed** (`scripts/halftable_speed.py`, CPU dev box only, not a ranking number: Xeon Platinum
8488C, 4 numba threads on a shared box, torch 2.15 CPU, numba 0.68.1; one elementwise kernel over
2^22 normal random values, float16 in and out, median of 15 interleaved calls, ms; the output SHA256
is equal in both arms of every row; dev measurement, result file not published yet):

| kernel | round once inline | with tables | speedup |
|---|---|---|---|
| erf | 139.8 | 1.60 | 87x |
| sigmoid | 42.4 | 1.15 | 37x |
| GELU (erf) | 143.1 | 3.11 | 46x |
| GELU (tanh) | 42.5 | 2.80 | 15x |
| SiLU | 43.1 | 2.57 | 17x |

bfloat16 gives 91x, 39x, 68x, 23x and 24x. The CPU float64 sequences are what tables replace here;
on a GPU the certified float32 pairs are already near native speed for exp, log, erf and tanh, so the
gain there is open: an A/B on the L40S is owed (OWED_GPU.md).

## What does not work, or was not done

* **Fused float32 kernels, CPU against CUDA.** Each function alone gives the same bits on the CPU
  (numba) and on CUDA (Triton), but a float32 kernel that fuses a round once function with further
  arithmetic (for example sigmoid(x) minus x / 3), and float32 layer norm, gave 1 ulp different bits
  on CUDA (L4 and A10G) than on the CPU on 8 to 28 percent of elements, in the referee's same bits
  mode. float16 and bfloat16 programs agreed at small widths (a float16 layer norm at width 1000 did
  not). GPU against GPU is not affected (docs/CROSS_VENDOR.md). Fixed in 0.6 for same bits mode
  (`deterministic=True` as well, "Fused kernels in same bits mode" above); round once math alone keeps
  this difference.
* **Canonical NaN in one fused kernel.** silu (h * sigmoid(h)) on -inf and NaN inputs stored
  0x7FFFFFFF in float32 on CUDA and 0xFFFF in bfloat16 on the CPU, not the canonical quiet NaN this
  page promises for elementwise kernels; finite and infinite results agree. Fixed in 0.6 for same bits
  mode (every float output stores the canonical NaN there); round once math alone keeps these NaN bits.
* **Stores in float16 or bfloat16 round twice.** A kernel computes in float32, so a round once
  function's correctly rounded float32 is rounded again when stored as float16. Over all float16
  inputs that differs from the directly rounded result for exp 2, log 1, erf 2 and sigmoid 7 inputs
  (tanh and rsqrt 0; bfloat16 0 for all). The bits are still the same on every device; they are not
  always the correctly rounded float16. The torch evaluator rounds float64 directly to the output
  format and has no such case.
* **Refused, never silently native** (the codes are in docs/AGENT_INTERFACE.md): a backend other
  than Triton, numba and Metal (TS1089), an unknown `math` value (TS1090), float64 buffers or outputs and non float dtypes (TS1091), ops
  without a round once form such as pow (TS1092), and a loop shape function without one
  (TS1093). Since 2026-11-29 the attention loop shape works: its online softmax uses `_ro_exp`, an
  exact fixed point row sum per key block, spelled fused multiply adds and IEEE `1 / l`, and every
  float16 or bfloat16 conversion of a round once kernel is done on the bits (docs/CROSS_VENDOR.md).
* **ROCm and other GPUs**: on a Radeon 780M the round once kernels of the case matrix give the same
  bits as an RTX 5060 (docs/CROSS_VENDOR.md, 2026-11-29). Other AMD GPUs were not run. The cross device evidence is two NVIDIA GPUs of different generations (Blackwell
  desktop, Ada L4), an Apple M2 GPU (exhaustive float32 sweep, above) and three CPUs on three
  operating systems.
* **16 bit input tables** cover float16 and bfloat16 inputs only (a float32 input has 2^32 values), the
  'cpu' and Triton backends (TS2041 elsewhere; Metal is not done), and on Triton elementwise and row
  kernels only. They keep the twice rounded half store: a table could hold the directly rounded float16
  of a whole kernel, but that changes committed kernel bits, an owner decision not taken.
* **Only these functions.** exp, log, tanh, erf, rsqrt, sigmoid, expm1, and since 0.7 cos and sin
  (for |x| <= 2^24, NaN beyond); pow and the float32 arithmetic around them are not covered. Bitwise results for a whole model also need fixed reduction orders (research item 1.4);
  this item covers the elementwise functions only. Triton's float32 division is not checked here.
* **float32 correct rounding of the float64 sequences rests on a sampled error bound** (above), not
  on a hand proof. The certified float32 pairs have a derived bound since 0.4 ("Derived bounds"),
  a Python program in exact arithmetic, not a machine checked proof; that the certified h is also
  the float64 sequence's result still rests on the sampled bound.
* **Narrow certificates are not used by code generation** ("Narrow outputs"): the kernels that
  motivate them feed the function's float32 value into more arithmetic.
* **No exhaustive CPU vs CUDA comparison of the round once float32 path**: 2^28 random inputs per
  function, not all 2^32 (the torch evaluator on the CPU would need about 30 minutes for all).

## Files

* `src/truestar/kernel/roundonce.py`: constants, algorithms, the three evaluators, refusals.
* `src/truestar/kernel/halftable.py`: 16 bit input tables (builder, detection, index helpers);
  `tests/test_halftable.py`, `docs/data/halftables.json`, `scripts/halftable_speed.py`.
* `src/truestar/kernel/triton_backend.py`, `cpu_backend.py`, `compiler.py`, `graph.py`: the `math`
  option and code generation.
* `src/truestar/kernel/pairmirror.py`: the generated Triton pairs executed by NumPy (exact float32
  fused multiply add), the CPU float64 sequence reference, the narrow certificate.
* `src/truestar/kernel/pairbound.py`: the derivation of the pair error bounds, `RECORDED`.
* `tests/test_roundonce.py`, `tests/roundonce_ref.py` (the mpmath reference), `tests/test_pairmirror.py`,
  `tests/test_pairbound.py`, `tests/test_roundonce_fast.py`.
* `scripts/roundonce_cpu_sweep.py` and docs/data/roundonce_cpu_sweep.json (the CPU sweep of the pairs).
* `tests/test_roundonce_trig.py` (cos and sin), `scripts/roundonce_trig_probe.py` (a quick mpmath probe).
* `scripts/roundonce_measure.py` (every number above), `scripts/roundonce_hashes.py` (machine
  comparison), docs/data/roundonce_results.json and docs/data/roundonce_hashes_*.json.
