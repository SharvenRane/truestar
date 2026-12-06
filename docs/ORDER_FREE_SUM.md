# Order free sums

> Note (2026-11-28): the Triton launches this document times now pass `enable_fp_fusion=False`. Their bits are rechecked by the GPU tests on the release branch; the timings below were measured before the pin and are not remeasured.

First written 2026-11-24. Code: `src/truestar/kernel/ordersum.py`, the `osum`
reduction of the kernel IR (`kernel/ir.py`, `kernel/triton_backend.py`, `kernel/cpu_backend.py`).
Research item 1.4 of `<research>/LIVE_RESEARCH_2026_11.md`.

## The problem

A float32 sum depends on the order of its additions. Truestar got bitwise equal results across GPUs
by pinning that order: no split K, fixed chunk sizes, reduction launch configs never tuned in
deterministic mode (docs/KERNEL_IR.md, determinism). So speed and determinism fought: the fastest
block size or warp count for a reduction could not be used, because it changed the bits.

## What an order free sum is

`K.order_free_sum(axis, body)` (IR op `osum`) is a float32 sum whose result has the same bits for
every order of the terms, every block size, split and SM count:

1. Anchor. `emax` is the largest biased exponent field among the row's finite terms (1 for a row of
   zeros or subnormals). Every finite term is below `2**(emax - 126)`. A maximum is exact, so the
   anchor does not depend on the order either.
2. Grid. The grid step is `2**L`, `L = emax - 126 - 39`: each term keeps 39 bits below the top of
   the row's range. A term becomes the integer `q = round_half_even(x / 2**L)`, `|q| < 2**39`.
3. Exact total. The q are added in int64. Integer addition is associative, and at most `2**24 - 1`
   terms of magnitude below `2**39` stay below `2**63`, so the total is exact in any order.
4. One rounding. The total is converted to float32 (round to nearest even) and scaled by `2**L`
   (exact, except a second rounding when the result is subnormal).

Special values are counted, so they are order free too: any NaN, or both infinities, gives NaN; any
+inf gives +inf; any -inf gives -inf. A zero total is +0.0, also when every term is -0.0 (IEEE would
give -0.0).

Error bound, proven: `|osum - exact| <= n * 2**(L - 1) + half an ulp of the result`, and `2**L <=
2 * max|x| * 2**-39`, so the grid error is at most `n * max|x| * 2**-39`. A float32 pairwise sum is
only guaranteed `log2(n) * 2**-24 * sum|x|`. `ordersum.error_bound` returns the first part per row.

The name. This is one 64 bit fixed point accumulator anchored at the row's top exponent (a single
exponent bin), not the multi bin scheme of the reproducible summation literature (Demmel and
Nguyen; NVIDIA CCCL's `gpu_to_gpu` level), which the research item cites. One bin is enough for
float32 terms because 39 bits of headroom below the top already beat a float32 sum by orders of
magnitude, and it costs one int64 add per term.

## Where it runs

| path | what |
|---|---|
| `ordersum.order_free_sum(x, dim)` | torch integer ops on any device; `chunks=` and `perm=` exist to show order freedom |
| `ordersum.order_free_sum_numpy` | an independent NumPy implementation of the same definition |
| `ordersum.order_free_sum_cuda(x, block, programs)` | a whole tensor sum: two Triton passes (anchor per program, int64 partial per program) and a finish kernel |
| kernel IR `osum` on `cuda` and `rocm` | the tile reduction shapes (`tile_single`, `tile_looped`) of the Triton backend; the term is turned into its grid integer with exact float steps (two power of two scales, truncation, half even correction), the special values with one or reduction |
| kernel IR `osum` on `cpu` | the numba backend rounds the body to float32, then the same integer steps |
| kernel IR `osum` on `metal` | the rows and loops shapes: anchor and int64 total per thread, combined by an integer tree in threadgroup memory; the term grid, the int64 to float32 rounding and the final scaling done on the bits (no float conversion or subnormal rule of the GPU involved) |
| float64 reference | an `osum` is a plain sum in float64. The two can differ by the grid error above, up to `n * 2**(L - 1)`: a row that cancels its large terms, [2^60, -2^60, 1], has osum 0 and float64 sum 1, and the first call check refuses such a program with `ProgramMismatchError` when the loss is over its tolerance (docs/SEMANTICS.md, SEM-OSUM-3) |

A compiled executor turns the rewrite on with `same_bits=True` (CUDA only, docs/CROSS_VENDOR.md) or
`policy_invariant=True` (every device, docs/ONPOLICY.md); both pass `order_free=True` to every
kernel (`Options.kernel_mode` in `compiler/lower.py`). `K.compile(k, backend, order_free=True)` rewrites every sum of a kernel that plans as a row
reduction (softmax denominators, norms, row sums, loss sums) into an `osum`. Contractions and
attention keep their sums: they run on tensor cores, where an integer accumulator per product is the
wrong trade (research item 1.4 says the same). The compiled kernel's `order_free` dict says which
way it went and why.

An order free tile kernel has the same bits for every launch config, so `bits_follow_config` is
False for it and it is tuned even with `deterministic=True` (the plain reductions keep their pinned
default config). A max or min next to the osum keeps that property: both are exact; the one value
that can still depend on the order is the sign of a zero maximum among +0 and -0 terms.

What "same bits on every chip" now means for these reductions: the sum itself is order free on any
device, since it uses only integer adds, comparisons, exact power of two scaling and one IEEE
conversion. The body's own bits must match too. Loads, products and additions of float32 values are
IEEE correctly rounded everywhere, but a body with exp or tanh inherits the vendor's math library
(research item 1.7), and the Triton compiler may contract `a * b + c` into a fused multiply add.

## Measured (2026-11-24)

Bitwise (tests/test_ordersum.py, all pass on the RTX 5070 Ti):

* the torch and NumPy definitions agree bit for bit on rows with Gaussian, wide exponent (2**-60 to
  2**60), subnormal, overflowing, cancelling, all -0.0, exact half and tie on the grid terms, and on
  NaN and infinity rows;
* the same bits after permuting the terms and cutting them into 1, 2, 3, 7, 64 or 599 partial sums;
* the Triton kernel equals the definition for every launch config tried (BR 1, 2, 4 with 2 to 8
  warps for rows up to 4096; BC 128, 1024, 4096 for looped rows of 9000), tuned and deterministic;
  the numba kernel equals it too; a dev sweep of 30 random edge case batches (rows of 7 to 30,000
  terms) gave 0 mismatches on CPU and CUDA;
* compiled softmax with `order_free=True`: equal bits over 3 launch configs; the plain softmax over
  the same configs differs;
* `order_free_sum_cuda` gives the same bits for 5 block and program counts (1 to 1000 programs) and
  after a random permutation of 16,777,215 terms, where `torch.sum` changed its bits.

Accuracy (256 rows of 4096 terms, error over the sum of absolute terms, worst row,
scripts/bench_order_free_sum.py): Gaussian 2.2e-9 (torch.sum on CUDA 8.1e-9), wide exponents 8.1e-9
(2.5e-8), cancelling halves 5.0e-15 (4.3e-9); every row within the proven bound.

Speed, RTX 5070 Ti, median of 100 calls, kernel IR, in us: default launch config / tuned with
`deterministic=True` (results/order_free_sum/bench.json, the last of four runs; another process
used the GPU during parts of the earlier three, and single figures moved by up to 2x between runs,
so the last column gives the range of the default config slowdown over all four):

| kernel, shape | plain sum | order free | slowdown (this run) | slowdown range, 4 runs |
|---|---|---|---|---|
| row sum 4096 x 1024 | 44.5 / 41.4 | 60.0 / 60.5 | 1.35x / 1.46x | 1.35x to 1.9x |
| row sum 1024 x 4096 | 37.7 / 39.8 | 61.2 / 61.8 | 1.62x / 1.56x | 1.3x to 2.4x |
| row sum 64 x 65536 (looped) | 58.6 / 59.2 | 116.6 / 75.3 | 1.99x / 1.27x | 1.7x to 2.0x |
| softmax 4096 x 1024 | 46.9 / 49.2 | 81.2 / 69.7 | 1.73x / 1.42x | 1.5x to 1.9x |
| softmax 1024 x 4096 | 65.9 / 51.1 | 78.5 / 78.4 | 1.19x / 1.53x | 1.2x to 1.7x |
| softmax 64 x 65536 (looped) | 108.8 / 119.3 | 188.4 / 96.5 | 1.73x / 0.81x | 1.4x to 1.7x |
| layer norm 4096 x 1024 | 59.1 / 70.3 | 118.3 / 63.1 | 2.00x / 0.90x | 1.5x to 2.9x |
| layer norm 1024 x 4096 | 54.0 / 42.1 | 116.5 / 121.0 | 2.16x / 2.87x | 2.2x to 5.0x |
| layer norm 64 x 65536 (looped) | 96.1 / 87.2 | 242.5 / 137.2 | 2.52x / 1.57x | 2.2x to 2.9x |

So one order free sum per row costs about 1.2x to 2x; a layer norm (two sums, the second over a
computed body, evaluated twice in looped rows) 1.5x to 5x. Because an order free kernel may be
tuned in deterministic mode, its tuned figure sometimes beats the pinned plain one (0.81x and 0.90x
above). Every plain row differed in its bits across the three launch configs tried; every order
free row was equal. The standalone whole tensor sum (`order_free_sum_cuda`, three launches) takes
73 us for 2**20 terms against 34 us for `torch.sum`, and 190 us against 89 us for 2**24 - 1 terms.
The torch integer op version takes 1.3 to 29 ms (many full size int64 temporaries): a reference,
not a fast path.

## Certify or fall back (CPU, opt in, since 0.4)

`certsum.certified_order_free_sum(x, dim)` (`src/truestar/kernel/certsum.py`) returns the bits of
`ordersum.order_free_sum(x, dim)` for every float32 input, but decides most rows without the
integer path. Plan item 3b; the ideas are order independent error bounds (Rump, BIT 1999) and the
filtered predicates of computational geometry: evaluate fast, bound the error, and recompute
exactly only when the bound cannot decide.

```python
import torch
from truestar.kernel import certsum

x = torch.randn(4096, 1024)
y, counts = certsum.certified_order_free_sum(x, 1, return_counts=True)
print(counts.as_dict())       # rows, certified, recounted, fallback, special, zero, fallback_rate
```

Why the order free sum is the right target. Its contract is a fixed function of the terms: each term
is rounded onto the row's grid `2**L` (the integer `q`), the integers add exactly to `T`, and `T` is
rounded once by the finish step `F`. So the result depends on `T` only, and `F` is a monotone step
function of `T`. The exact int8 block contraction (docs/PORTABLE_TC.md) does not fit: its K blocks
are added in float32 in a fixed order, several roundings, so an interval around the exact dot
product does not decide its bits. The round once attention row sum is attention code and was left
alone.

How a row is decided (the proof is in the module docstring):

1. One pass computes the largest magnitude bits (which also flags NaN and infinity), the float64
   sum `X~` of the terms and the float64 sum `A~` of their magnitudes. That loop is compiled with
   reassociation allowed, so it vectorizes: the bound below holds for every order of the additions,
   so the order does not matter.
2. The bound. For any order of float64 additions of `n` terms, the error is at most
   `(n - 1) u / (1 - (n - 1) u)` times the sum of magnitudes (`u = 2**-53`). The grid moves only
   terms whose exponent field is below `emax - 15`, each by at most half a grid step. The float64
   bound `B` adds both parts with a margin of `(1 + 2**-25)` so its own two roundings are covered;
   the first try counts every term as moved by the grid, and only if that fails a second pass counts
   the terms that really are (`recounted`).
3. The certificate. `T` lies in `[lo, hi]`, the grid units of `X~ - B` and `X~ + B`, each moved one
   float64 step outwards. The finish step applied to a real number is nondecreasing, so if `lo` and
   `hi` have the same sign and give the same float32 bits, every `T` between them does: those are the
   exact path's bits. Zero is never certified by the interval (the exact path returns +0.0 for
   `T = 0` and a signed result otherwise), the low branch (a total that rounds twice, through 24
   bits and then the subnormal grid) is covered because both roundings are monotone too.
4. Otherwise the row runs the exact integer path in the same compiled kernel and counts as
   `fallback`. Rows with NaN or infinity take the counts rule, rows of zeros give +0.0.

`certsum.TOTALS` keeps the counts over the process (`certsum.reset_counts()`). CPU only, numba
needed (the `cpu-kernels` extra; without it the call raises and `ordersum.order_free_sum` gives
the same bits). The default paths are unchanged: nothing calls the certified form unless asked.

**Bits** (tests/test_certsum.py): equal to the torch and NumPy definitions and to the kernel IR
`osum` on the CPU for every row of: all pairs of a 217 value domain with 3 bit significands
(zeros, subnormals, the low branch, ordinary values, values next to overflow, both signs), all
triples of every fourth value (55), hand built rows on and next to float32 ties, at the overflow tie,
through the subnormal double rounding, rows built by exact integer arithmetic to put `T` exactly on
a rounding midpoint and one grid step or a few float64 steps to either side, 16 randomized sets
(Gaussian, 2**-120 to 2**120 spread, cancelling halves, subnormals, coarse grid ties, near overflow,
random bit patterns with specials, heavy tail with zeros) and the hard rows of tests/test_ordersum.py.
Two tests show the bound is not padding: with the grid part removed, rows whose true sum is off a
midpoint only by terms the grid drops come out wrong; with the float64 part removed too, rows of
2**20 terms where the float64 pass rounds come out wrong. With the proven bound both are 0. A
longer sweep (`scripts/bench_certsum.py`) over 3,197,808 rows, 25,461 of them fallbacks: 0
mismatches.

**Fallback rate and time** (results/certsum/bench.json; CPU dev box only, not a ranking number:
an AWS x86 box shared with other jobs, 2 numba threads, median of 15 calls, ms):

| shape, data | fallback rate | exact path (same kernel) | certified | torch.sum (not order free) |
|---|---|---|---|---|
| 4096 x 1024 Gaussian | 0.07% | 2.18 | 0.54 | 0.27 |
| 1024 x 4096 Gaussian | 0.39% | 2.18 | 0.50 | 0.27 |
| 64 x 65536 Gaussian | 9.4% | 2.15 | 0.79 | 0.27 |
| 16384 x 128 Gaussian | 0.42% | 1.19 | 0.62 | 0.14 |
| 4096 x 1024 softmax terms | 0.34% | 2.21 | 0.54 | |
| 4096 x 1024 wide exponents (2**-60 to 2**60) | 6.2% | 2.22 | 0.70 | |
| 64 x 65536 wide exponents | 42% | 2.15 | 1.57 | |
| 4096 x 1024 cancelling halves | 100% | 2.18 | 2.81 | |
| 16384 x 128 cancelling halves | 100% | 1.19 | 1.92 | |

So on Gaussian and softmax rows the certified form is 1.9x to 4.4x faster than the exact integer path in the same
kernel, and 1.9x to 4.5x slower than a plain float32 `torch.sum`. Rows whose terms cancel almost
completely (in the median row the sum of magnitudes is 5 times 10**8 the result) never certify and cost 1.25x to 1.6x the exact
path, since they pay for the fast pass too. Long rows fall back more often: the float64 bound grows
with `n` while the result's ulp grows only with the sum. In the same runs the kernel IR `osum` on
the CPU took 36.7 to 37.0 ms for the 4 million term shapes and the torch definition 290 to 310 ms.

Not done: no Triton form. On the GPU the exact path is integer adds already, and the fast pass
needs float64 sums, which run at 1/64 of the float32 rate on consumer GPUs, so the trade that wins
on the CPU is not expected to win there (an expectation, not measured). The kernel IR's
`compile(order_free=True)` does not use the certified form either.

## Limits

* Rows of at most `2**24 - 1` terms (TS1080), float32 terms only (half precision terms widen to
  float32 exactly first).
* Not for contractions and attention: their sums stay ordered and pinned (docs/KERNEL_IR.md).
* On Metal (Mac mini M2, 2026-11-25) the osum equals the definition bit for bit on every hard row
  of the tests, subnormal terms and totals included, through a threadgroup per row and one thread
  per row. A body with arithmetic inherits the GPU's own float results, and the M2 flushes
  subnormal float32 arithmetic to zero (loads and stores keep subnormals; measured in
  `<research>/mac_real/ftz_probe.txt`), so rows of subnormal products differ from a CPU
  or CUDA run there; on rows of normal products the bits are the same.
* The body's own bits are not made portable here (exp, tanh: research item 1.7; FMA contraction).
* +0.0 for a total of -0.0 terms, a documented difference from IEEE.
* The two pass looped shape evaluates the body twice.
