# Projection checks of contractions

Author: Sharven Rane
Date: 2026-12-05

A compiled program is checked against float64 at its first call per signature (docs/COMPILER.md,
Verification; docs/KERNEL_IR.md section 7). For a large matmul, linear or convolution that check
is a second contraction in float64, three times over: the kernel's own first launch check, the
region check and the end to end reference. A projection compares `C r` with `A (B r)` for random
vectors `r` in `O(n^2)` products per probe instead of `O(n^3)`. This page states what the
projection can and cannot decide against Truestar's elementwise bar, the rounding bounds it uses,
and what it measured on a CPU.

The mode is opt in. The default (`TRUESTAR_VERIFY` unset or `first`) does not change: no step of it
reads the projection code, and `tests/test_gemm_project_executor.py` checks that every default
check still runs.

Set `TRUESTAR_VERIFY=first+project` in the environment, or pass `verify="project"`:

```python
import torch
from truestar.compiler import compile_program
from truestar.ir.core import Builder

b = Builder("lin")
x = b.input("x", torch.float32, (512, 1024))
w = b.input("w", torch.float32, (1024, 1024))
cp = compile_program(b.build([b.op("linear", x, w, None)]), "cpu", "float32", verify="project")
xs = [torch.randn(512, 1024), torch.randn(1024, 1024)]
cp(xs)                  # first call: the prefilter accepts, or defers to the float64 checks
cp(xs)                  # later call: the projection check
print(cp.projection)    # accepted 1, deferred 0, later_checks 1, ...
```

Then:

1. At the first call, a region that is one matmul, linear or conv2d (groups 1) with at least
   2**24 products runs its kernel with the kernel's first launch check held back, and the
   prefilter judges the output. Accepted: the held back check is marked done and the float64 region
   reference is skipped. Not accepted: the step runs again with the kernel's check and the region
   check, exactly as by default (a deferral). The end to end check and every other region are
   unchanged. `CompiledProgram.projection` counts accepts and deferrals and keeps the first 16
   reasons.
2. Every later call checks each matmul and linear by projection (TS2130 on a proven wrong element)
   and compares a digest of each value recomputed under `recompute=` with the digest of the stored
   value (TS2131).

Code: `truestar/kernel/gemmproject.py` (the math), `truestar/compiler/project.py` (the executor
mode). Bench: `scripts/gemm_project_bench.py`.

## Notation

`C` (M x N) is the computed output, `A` (M x K) and `B` (K x N) the operands as the kernel read
them, `b` the bias (zero when absent), `P = A B + 1 b^T` the exact result and `E = C - P` the error.
A conv2d is the same contraction read as an implicit GEMM: rows are the output positions
`(n, i, j)`, columns the output channels, and `K` is input channels times taps. `u = 2**-53`,
`gamma_n = n u / (1 - n u)`. `|X|` is the elementwise absolute value.

A probe is a column vector `r` restricted to a block `J` of at most 512 columns (`BLOCK`), 32
probes per block (`PROBES`), plus one all ones probe over every column. The residual of row `i`
is `s_i = (C r)_i - (A (B r))_i - b . r`; in exact arithmetic `s_i = sum_{j in J} E_ij r_j`.
The cost is `k (M N + K N) + k n_b M K` products for `n_b` blocks, about `k / 512 = 1/16` of the
`M N K` of the reference plus one pass over each operand.

## The check's own rounding

Every product below is evaluated in float64, in any order, with or without fused multiply adds.
The standard result for a sum of `n` products in any order is
`|fl(sum x_l y_l) - sum x_l y_l| <= gamma_n sum |x_l y_l|`. Applied to each step:

* `y = fl(C r)`: `|y - C r| <= gamma_N |C| |r|`.
* `w = fl(B r)`: `|w - B r| <= gamma_N |B| |r|`, so `|A w - A B r| <= gamma_N |A| |B| |r|`.
* `z1 = fl(A w)`: `|z1 - A w| <= gamma_K |A| |w| <= gamma_K (1 + gamma_N) |A| |B| |r|`.
* the bias dot `fl(b . r)` within `gamma_N |b| |r|`, and the three last roundings (`z1 + b . r`,
  `y - z`) within `u` times the values they round.

So `|s_computed - s_exact| <= eps` with

```
eps = (gamma_{N+1} + 2u) |C||r| + (gamma_{N+1} + gamma_{K+1} + gamma_{K+1} gamma_{N+1} + 4u) |A||B||r|
      + (gamma_{N+1} + 4u) |b||r| + (2K + 2N + 8) 2**-1074
```

The magnitudes are themselves float64 sums of nonnegative terms, which are at least
`(1 - gamma_n)` times the exact sum, so each is divided by `1 - gamma_n` (two factors for
`|A| (|B| |r|)`). The last term covers subnormal results (an absolute error of at most `2**-1074`
per operation). `eps` is multiplied by `1 + 2**-40`, which covers its own evaluation: a chain of
fewer than 2**10 roundings of relative size `u`. `tests/test_gemm_project.py` checks the bound on
integer valued operands, where the exact residual is 0 and every computed residual is the check's
own rounding.

## What a correct evaluation can leave (later calls)

Any evaluation that rounds each operand once by `u_in` (TF32: 2**-11, else 0), forms the K
products and K - 1 additions in any order, adds the bias and stores the output, each rounding at
most `u_w` (the unit of the stored dtype or of the accumulator, the larger), satisfies

```
|E_ij| <= c_w ((|A||B|)_ij + |b_j|),   c_w = (1 + u_in)^2 (1 + gamma_{K+2}(u_w)) - 1
```

(float32 at K = 1024: `c_w = 6.11e-5`). Split K partial sums, blocked tiles and tensor core
accumulation all fit this form; a Winograd or FFT convolution does not, so later calls do not check
conv2d.

The later call rule refuses when, and just when, `|s_i| - eps_i > c_w ((|A||B||r|)_i + |b| . |r|)` for some
row and probe. Since `|s_i| <= sum_j |E_ij| |r_j|`, a refusal proves some
`|E_ij| > c_w ((|A||B|)_ij + |b_j|)`: no correct evaluation can raise TS2130, whatever the probes.
The price is sensitivity: on zero mean data `|A||B|` is about `sqrt(K)` times `|C|`, so the check
sees faults of the size of the output, not faults at the bar.

How likely a fault is caught (estimates; the measurements below agree):

* One wrong entry `delta` at `(i, j)`, `j` in block `J`: the residual is `delta r_j` plus the
  correct rounding noise; the threshold is about `T = c_w sqrt(2/pi) sum_{l in J} (|A||B|)_il`
  (its mean over Gaussian probes). Each Gaussian probe misses with probability about
  `erf(T / (|delta| sqrt 2))`, and the all ones probe catches it for certain when
  `|delta| > c_w sum_l (|A||B|)_il`. With 32 probes and `delta = T` the miss is `0.683**32 = 5e-6`.
* A row scaled by `1 + 2**-10`: the residual of block `J` is `2**-10 sum_{j in J} C_ij r_j`. On
  zero mean data the terms cancel and the residual is 0.04 of the threshold: never caught. On
  nonnegative data `|A||B| = A B`, the all ones probe's residual is `2**-10 sum_j C_ij` against a
  threshold of `c_w sum_j C_ij`, caught whenever `2**-10 > c_w` (float32 up to K of about 16,000).
* A whole wrong output (another product of the same size): residuals of the size of
  `sqrt(|J|)` times the output against a threshold of `c_w` times `|A||B|`: caught on every trial.

## The prefilter (first call)

The bar of a contraction's checks is elementwise (`kernel/verify.py`): an element violates when
`|C_ij - R_ij| > tol max(|R_ij|, lo)`, `lo = max(min(f rms(R), max |R|), 1e-6)`, with `R` the
float64 reference. The prefilter stands for both the kernel's own check and the region check, so
it takes the stricter of the two: `tol` the smaller tolerance and `f = 2` (the kernel floor; the
region floor is 4). A projection mixes the `|J|` errors of a block into one number, so it cannot
prove an element within the bar. It accepts when every residual is far below what an
element over the bar would leave, and otherwise defer to the full check. It never raises.

Soundness. Let `theta = 1/4`, `rho = theta min(sqrt(N) rms(C), max |C|)` and `e64` the float64
reference's own error, at most `gamma_{K+2} max_i ((|A||B| 1)_i + |b| . 1)` (from the all ones
probe).

* Case A, every row has `||E_i||_2 <= rho`. Then `rms(E) <= rho / sqrt(N) <= theta rms(C)` and
  `max |E| <= rho <= theta max |C|`, so `rms(R) >= (1 - theta) rms(C) - e64` and
  `max |R| >= (1 - theta) max |C| - e64`. Every denominator of the bar is then at least
  `L = max((1 - theta) min(f rms(C), max |C|) - f e64, 1e-6)`, and an element over the bar has
  `|E_ij| > Delta = tol L - e64`. Its block's residual has `||E_iJ||_2 >= |E_ij| > Delta`.
* Case B, some row has `||E_i||_2 > rho`. Then one of its `n_b` blocks has
  `||E_iJ||_2 > rho / sqrt(n_b)`.

With `m = min(Delta, rho / sqrt(n_b))`, in both cases some block residual has deviation above `m`.

Gaussian probes (the default). `E` is fixed before the probes are drawn, so the exact residual of
a block is normal with standard deviation `sigma = ||E_iJ||_2` and
`P(|s| <= tau) = erf(tau / (sigma sqrt 2)) <= sqrt(2/pi) tau / sigma`. The prefilter accepts just
when `|s_computed| + eps <= tau` for every row and probe, which implies `|s_exact| <= tau`. Over k
independent probes, an output with an element over the bar is accepted with probability at most
`(sqrt(2/pi) tau / m)^k`. The threshold is chosen as `tau = m miss^(1/k) / sqrt(2/pi)`, so the
bound is `miss` (default `2**-32` per contraction, `MISS`); with k = 32, `tau = 0.627 m`.

Rademacher probes (`kind="rademacher"`, not used by the executor). In case A, fix every sign but
`r_j`: the two residuals differ by `2 |E_ij| > 2 Delta`, so when `tau < Delta` at most one of them
is within `tau`: at most 1/2 per probe. In case B the fourth moment of a Rademacher sum is at most
`3 sigma^4`, and the Paley Zygmund inequality gives `P(|s| <= tau) <= 1 - (1 - tau^2/sigma^2)^2 / 3`.
With `tau = m / 4` the per probe bound is 0.707, so `2**-32` needs about 64 probes against 32
Gaussian ones.

Assumptions, stated where the math needs them:

1. The fault does not depend on the probes. They are drawn from a seed read from `os.urandom`
   after the kernel ran. A fault that sees the probes is outside the model.
2. The probes are exact standard normals. torch's float64 normal sampler stands for them.
3. The bar is the one of `kernel/verify.py` compare. The region check's other rules (the term
   magnitude and derived bound rescues) accept more, never less, so they never turn an accept into a
   refusal. The kernel check's bias test (TS960, docs/BIAS.md) is not run on an accepted
   contraction: a kernel whose errors stay within the bar but lean one way is not refused there.
   The end to end check still runs on the program's outputs.
4. Any infinity or NaN in the operands or the output defers (the finiteness test is a sum, which
   also defers when finite values overflow it).

Why it defers on long rows: a block residual of a correct kernel is about `sqrt(|J|) e` for a
typical element error `e`, and the largest of `M n_b k` of them is about 4.5 deviations, so an
accept needs `e` near `Delta / (7 sqrt(|J|))`. Whole rows (`block=None`) at N = 4096 gave ratio
3.2 (largest residual over `tau`, deferred) where 512 column blocks gave 0.74 to 0.80 (accepted).
Float16 and bfloat16 bars sit 4x above their unit roundoff (2e-3 against 4.9e-4, 1.6e-2 against
3.9e-3), so expect those contractions to defer.

## Integer contractions: an exact check modulo a prime

An integer GEMM (int8 operands, int32 or int64 accumulation) is exact, so `C = A B` must hold
exactly. `exact_check_mod_p` draws `r` uniform in `[0, p)^N` with `p = 2**61 - 1` and compares
`C r` with `A (B r)` modulo `p` in int64 (16 bit limbs, partial sums below 2**53, each power of two
reduced with `2**61 = 1 mod p`). If `C` and `A B` differ modulo `p` in some row, that row's
difference is a nonzero linear form over the field of `p` elements, which vanishes on exactly
`p^(N-1)` of the `p^N` probes (the Schwartz Zippel bound for degree 1): a miss with probability at
most `1/p` per probe, `p**-2 = 2**-122` for the default 2 probes. A wrong integer that is congruent
modulo `p` needs a difference of at least `2**61 - 1`, which an int32 output cannot hold.

Where it applies: Truestar's integer GEMMs run on CUDA (the CRT matmul of docs/OZAKI2.md, the
sliced float64 matmul of docs/SLICED_F64.md and the W8A8 quantized linear). The CPU compiled
executor has no integer contraction step, so on a CPU the check is a library function, tested on
int8 products with int32 accumulation; wiring it into those GPU paths is owed.

## Recompute digests

Under `recompute=` (docs/MEMORY.md) a value dropped after the forward is computed again by the
same kernel binary on the same inputs, so it must have the same bits. The first call already
compares the two bit for bit (TS421) on a full copy. Under `first+project` every later call keeps a
digest instead of a copy: the sum of the value's 32 or 64 bit words and the sum of each word times
its position plus one, both modulo 2**64. A change of one word always changes the first sum; a
change of several words is missed when both sums cancel, and in no other case. It is a fault check, not a
cryptographic hash.

Not done: `ops.checkpoint` (frontend/checkpoint.py) recomputes through a `custom_grad` region whose
forward is compiled again and may fuse differently, so its recomputed bits are allowed to differ
from the forward's ("within rounding on compiled executors", docs/AUTODIFF.md). A bit compare there
would refuse correct programs.

## Measurements

CPU, 2 threads (NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2), torch with MKL; dev numbers (not the ranking machine). Five
rounds, minimum shown; each first call round starts from an empty kernel memory (a new process).
`scripts/gemm_project_bench.py cost`, `step` and `faults`.

One linear, 1024 x 4096 x 4096, float32:

| what | seconds |
|---|---|
| float32 matmul (torch) | 0.123 |
| float64 reference matmul (torch, MKL) | 0.295 |
| prefilter, 32 probes per 512 column block | 0.166 (accepted 5 of 5, ratio 0.74) |
| later call projection check | 0.194 |
| first call, default checks | 6.30 (kernel check 3.77, region 0.32, end to end 0.34) |
| first call, `first+project` | 1.30 (prefilter accepted, end to end 0.34) |
| later call, default | 0.83 |
| later call, `first+project` | 1.00 |

Against torch's MKL float64 matmul the projection saves 1.8x on this CPU: the products are 1/8 of
the reference, and the rest is widening and reading the operands. Against the checks it replaces
(kernel and region, 4.09 s) it is 25x, and the whole first call is 4.8x faster. The later call
check adds 20% to this call.

MLP training step (512, 2048, 2048, 512 with tanh, MSE, SGD with momentum, batch 1024; 8 regions
hold a contraction, 4 of them a contraction alone; the other 4 carry a fused epilogue and keep
the default checks):

| what | default | `first+project` |
|---|---|---|
| first call | 3.31 s (kernel 0.92, region 0.77, end to end 0.52) | 2.87 s (kernel 0.67, region 0.57, end to end 0.56) |
| contractions accepted, deferred | | 4, 0 |
| later call | 0.82 s | 0.98 s (4 projection checks a call) |
| outputs | | bit equal to the default at every call |

The step's first call is 13% faster: the error model and end to end runs and the fused regions
dominate it, as docs/VERIFY_COST.md measured. The later call checks add 20%.

Fault injection, 256 x 1024 x 1024 float32, 2000 trials per row (`faults --trials 2000`); one
probe per block (k = 1) where a miss rate must be observable, the defaults (k = 32) elsewhere:

| fault | data | check | predicted miss | observed miss |
|---|---|---|---|---|
| one entry, `delta = T/2` | Gaussian | later call, k = 1 | 0.955 | 0.950 |
| one entry, `delta = T` | Gaussian | later call, k = 1 | 0.683 | 0.666 |
| one entry, `delta = 2T` | Gaussian | later call, k = 1 | 0.383 | 0.385 |
| one entry 1.01x over the bar | Gaussian | prefilter, k = 1, target 1/4 | at most 0.25 | 0.061 |
| one entry 1.01x over the bar | nonnegative | prefilter, k = 1, target 1/4 | at most 0.25 | 0.128 |
| row scaled by 1 + 2**-10 | Gaussian | later call, k = 32 | 1.0 (residual 0.04 of the threshold) | 1.0 |
| row scaled by 1 + 2**-10 | nonnegative | later call, k = 32 | 0 (all ones probe at 16x the threshold) | 0 |
| row scaled by 1 + 2**-10 | both | prefilter, k = 32 | at most 2**-32 | 0 |
| whole wrong output | both | later call and prefilter, k = 32 | 0 | 0 |

Here `T = 15.6` on Gaussian data (output rms 32) and 6.4 on nonnegative data, so a single entry is
seen by the later call check when it is about half the output's size; the prefilter defers every
output with an element 1.01x over the bar (0.0032 on Gaussian data) in the default configuration.

## Limits

* Covered: regions that are one node. A matmul fused with its epilogue into one kernel group is
  checked by default. Batched matmuls with a matching batch, linear with any leading dimensions.
* The first call's end to end check is unchanged, and it is a float64 run of the whole program, so
  a program of one large GEMM still pays one float64 contraction.
* Later call checks do not cover conv2d (see above), steps that write over an input in place, or
  CUDA graph replays: `first+project` turns the automatic CUDA graph replay off, and the replays of
  an explicit `graphed()` program are not checked.
* A program verified under `first+project` is not stored in the compile cache: a record stands for
  the default checks.

* Not measured yet: the GPU rows (the resnet18 weight gradient GEMM, the first call of the 94M
  Llama step, the cost on CUDA, where float64 runs at 1/64 of the float32 rate on consumer cards).
