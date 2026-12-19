# Derived tolerances (`truestar.assert_derived_close`)

Pain R6 (research round 3): every test suite picks `atol` and `rtol` by hand. Too tight and it fails
correct code that sums in another order or uses TF32; too loose and it passes broken kernels.
`torch.testing.assert_close` has per dtype defaults that know nothing about the op (a 4096 long
reduction and an elementwise add get the same tolerance) or about the device policy.

```python
import torch
import truestar

def my_softmax(x):
    e = torch.exp(x - x.amax(-1, keepdim=True))
    return e / e.sum(-1, keepdim=True)

def my_ref(a, b):
    return a @ b

x, a, b = torch.randn(4, 32), torch.randn(8, 16), torch.randn(16, 4)
out = a @ b
truestar.assert_derived_close(lambda x: torch.softmax(x, -1), (x,), my_softmax(x))   # no rtol, no atol
rep = truestar.close_report(my_ref, (a, b), out)    # the same check, returning the report
print(rep.ok, rep.message())
```

With pytest, `pytest_plugins = ["truestar.pytest_plugin"]` gives the fixtures
`assert_derived_close` and `derived_close_report`.

## Method

The question a tolerance answers is how far from exact a correct implementation of `fn` can be on
these inputs in this precision. Truestar answers it per element, from `fn` itself
(`src/truestar/tolerance.py`):

1. **Reference.** `fn` in float64 on the inputs widened exactly, on the device of the output (a CUDA
   output gets its float64 reference on the GPU).
2. **Rounded run.** `fn` in float64 with every op result rounded to the working dtype, and the
   operands of matmuls and convolutions rounded to TF32 where the policy allows TF32. This is the
   run the backward check already uses (`gradcheck._rounding_mode`): what a correct kernel that
   rounds once per op computes.
3. **Error model runs** (8 by default). `fn` in float64 where each op result gets a random error of
   the size a correct kernel can make, propagated through the rest of `fn`:
   * arithmetic: one unit roundoff of the result, and none where the result of add, sub, mul, div,
     sqrt or square is representable in the working dtype (IEEE correctly rounds these, so a
     correct kernel returns such a result exactly: constant arithmetic such as the exponent
     `2 - 1` of a pow gradient stays exact; before 2026-11-25 it got noise, `pow(x < 0, 1 + noise)`
     was NaN and every error model run of a Llama step's gradients was NaN, so their sigma came out
     0 and correct steps were refused); transcendental functions: four (fast GPU math);
     `x * g(x)` activations (GELU, SiLU and others) also four unit roundoffs of `|x|`, since their
     usual formulas cancel where the output is tiny (PyTorch float32 GELU on the CPU is 3.7 u |x| off
     at x = -3.3);
   * matmul partial sums (matmul, bmm, addmm): u_acc times the running sums of a sequential order,
     checkpointed every 32 terms plus that chunk's absolute sum. That follows the data: about
     sqrt(K) times tighter than the classic `sqrt(K) u sum|x y|` on random signs, and as large as it
     when the running sum grows and then cancels. A tiled kernel holds the same running sums at its
     tile boundaries;
   * TF32 operands: `u_tf32 sqrt(sum (x y)^2)`; cuBLAS reduced precision split K (allowed by
     `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction`, on by default):
     `2 u sqrt(sum (x y)^2)`, measured on cuBLAS float16 GEMMs at K = 2048 and 8192, where outputs
     that cancel to near zero are thousands of ulps off float64;
   * sums, means and cumsums (terms one by one): the exact running sums, in two tiers: rigorous
     `u_acc sum_k |s_k|` (proved, T5 in docs/PROOFS.md), or, where a cheap test says rounding
     errors can be independent (enough spread, at most half of the terms repeating a value),
     Higham and Mary's `u_acc sqrt(sum_k s_k^2)` plus, in full, every term below one ulp of the
     running sum (round to nearest drops those with one sign: a sum of squares loses its small
     squares), never above the rigorous tier;
   * layer, group, instance (batch) and RMS norm: a stable algorithm (two pass or Welford) whose
     mean and sum of squared deviations carry that two tier sum error, propagated to first order
     through the subtraction, the variance and rsqrt; a one pass variance with a large mean
     (E[x^2] - E[x]^2) is outside it and fails, as it must (`kernelcases.ln_one_pass`);
   * softmax and norms in half types: float32 inside, one rounding to the output dtype;
   * convolutions, variance: their own rules;
   * data movement, selection, max and ReLU: exact.
   Each op's error size is computed once and reused by the other runs; the sums' and norms' rules
   are computed on a clean run (no error added), so their tier tests see the terms a correct
   kernel rounds from (a constant stays constant after the ops before it). The spread over the runs is a
   standard deviation `sigma` per element.

**Verdict.** An element passes when

    |out - ref| <= lambda sigma + |rounded - ref| + 1 ulp + 1e-3 u rms(ref)

where lambda is derived from the sample count and the output's size (`element_lambda`, 2026-11-25).
`sigma` is estimated from S = 8 zero mean runs, so `sigma_hat^2 / sigma^2` is `chi^2(S) / S` and a
correct element's error over `sigma_hat` is Student t with S degrees of freedom, whose tail is far
heavier than a normal one: `P(|t_8| > 8) = 4.4e-5`, so a million correct elements have about 40
over 8 sigma_hat. lambda is the two sided t quantile at `1e-3 / elements` (a correct output fails
with probability at most 1e-3, Bonferroni over its elements), never below 8: 8 up to about 40
elements, 13.3 at 1000, 19.0 at 16384, 31.0 at 786432, 35.1 at 2097152 (S = 8). Measured need: the
fair benchmark's encoder layer step had 2 of 786432 elements of `self_attn.in_proj_weight`'s
moments at 10 sigma_hat under the fixed 8, and the independent float32 evaluation (the reference
interpreter run by torch's float32 kernels) was over 8 at the same two elements by the same amount,
while every op's own float32 error was within 1.2 sigma of its rule (each op run once in float32
from rounded float64 inputs). The kernel check's verdict (`kernel/verify.py`) uses the same lambda.

and the output passes when its RMS error is at most 2 times the RMS of `sigma + ulp/2 + |rounded -
ref|`. So the rounded run itself always passes, a near tie the rounded run flips is allowed, and a
broad accuracy loss (float16 accumulation, TF32 where IEEE float32 was required) fails even when each
element alone is small. NaN and infinity must sit exactly where float64 has them, except where the
working dtype itself overflows in the rounded run (then a finite and an infinite answer both pass).
The compiler's first call kernel check (`compare_numpy`, `compare_torch` and `compare_chunked` in
`kernel/verify.py`) applies it too: an infinity passes where the float64 value has its sign and,
within the tolerance, is at least half an ulp past the largest value of the dtype the output is
stored in (3.4028235677973366e38 for float32, 65520 for float16); any other infinity where float64 is
finite is refused.

**Policy** (`truestar.tolerance.policy_for`): float16 and bfloat16 accumulate in float32; TF32
follows torch's flags on CUDA and is off on the CPU; `tf32=` and `accumulate=` override.

**Failure messages** name the elements over their bound, the worst one with its index, value and
float64 value, the error in ulps of the working dtype, whether it looks like reordering noise, where
the bad elements sit (a tail or head of a dim, a narrow index range, one index, a diagonal offset),
and a policy that would explain it when one does (float16 accumulation, TF32). Example:

```
output: 743 of 12288 elements beyond the derived bound; worst at [105, 34]: 0.347656 vs float64
0.432397 (error 0.301, 10.6x its bound, 16253 ulp of float16); ... Not reordering noise. The error is
consistent with float16 accumulation (the policy accumulates in float32).
```

**Efficiency.** The float64 runs are cached per input signature (16 entries). An entry holds the
very `fn` and input tensors it was derived for, so their memory cannot be reused by other tensors
while cached; an in place write bumps the version and misses. `truestar kernel` and
`verified_autotune` derive once and check many outputs against it.

## Measured (2026-11-24, `scripts/bench_tolerance.py --draws 5 --cuda`)

`truestar.kernelcases`: 36 CPU kernels whose bug shows on the example input (matmul, attention,
softmax, layer norm, row sums, elementwise; correct ones in other orders or policies, wrong ones with
tails, mask edges, float16 accumulation, racy lost updates, wrong epsilon, one pass variance, wrong
constants) plus 2 correct CUDA GEMMs (cuBLAS float16, float32 under TF32 flags), 5 input draws each:
105 correct runs, 85 wrong runs.

| checker | false fail | false pass |
|---|---|---|
| `truestar.assert_derived_close` | 0.0% (0) | 5.9% (5) |
| `torch.testing.assert_close`, reference in the same dtype | 32.4% (34) | 0.0% (0) |
| `torch.testing.assert_close`, float64 reference cast to the dtype | 23.8% (25) | 0.0% (0) |
| `allclose(rtol=1e-2, atol=1e-2)` (KernelBench) | 0.0% (0) | 28.2% (24) |

Correct candidates come closest to their bound at 0.46 of it per element and 0.40 of the RMS limit
(the TF32 GEMM). Median time per check 0.017 s, worst 1.1 s (attention at S=192 on CPU).

The 5 false passes are all `mm_scale_1e-3_fp16`, a constant off by 1e-3 in float16: one to two
float16 ulps, which is within what a correct float16 kernel that rounds twice shows. It is below the
resolution of the dtype by design. The torch default catches it only because it compares with a
reference computed by the same kernel order; the same setting false fails 32% of correct kernels
(blocked and split K float32 GEMMs, attention, an offset layer norm).

## `truestar check` scoring (whole tensor, element and slice)

`truestar check` scores each module output against the float64 reference with two fixed measures
(`src/truestar/compare.py`), and since 2026-11-30 judges every replayed leaf module that passes
them by the derived tolerance above as well (section "Derived bound on leaf modules" below). The
fixed measures:

* **Aggregate:** `||a - b|| / ||b||` over the tensor, against the module's threshold. The threshold
  is a fixed floor per precision (float32 1e-4, TF32 5e-3 for modules that run a matmul or a
  convolution, float16 5e-3, bfloat16 4e-2), raised to 10x the error a correct CPU run shows on the
  same module replayed alone. It is not derived per op. Divergent above
  `min(20 x threshold, max(0.1, 2 x threshold))`.
* **Local:** the worst element and the worst slice. Element i is measured as
  `|a_i - b_i| / max(|b_i|, rms(b))`. A slice is every index of every dim (a row, a column, a
  channel, a batch item); a slice of n elements is measured as its error norm over the norm of its
  reference values, each floored at `rms(b) * max(1/32, 1/sqrt(n))`. So a slice of small values is
  judged on its own scale once it holds enough elements for rounding noise to average out, and an
  element that cancelled to near zero in exact math is judged on the tensor's scale. The local limit
  is 8 x the threshold; divergent above `min(20 x limit, max(0.5, 2 x limit))`. The report names
  the slice: `own error 1.00e+00 at index 517 of dim 0 (1024 elements) vs local limit 3.2e-01
  (whole tensor 3.13e-02)`; the agent JSON has `local_err`, `local_limit`, `local_at` and
  `localized` on the blamed module.

Why both: one wrong row in 1024 is 1/sqrt(1024) = 0.031 aggregate, under the bfloat16 floor of 0.04,
and was reported OK before 2026-11-24 (float16: only suspect). Its local error is 1.

**Measured (2026-11-24, `scripts/bench_localized.py`, then `--old` for the scoring before).** Clean
set: 11 models (resnet18, mobilenet_v3_small, efficientnet_b0, convnext_tiny, vit_b_16, two small
transformers, the MLP, the two head model, a conv net with in place activations, a 1024 x 1024
layer with 32 small value channels) in float32, float16 and bfloat16 on CPU and CUDA (RTX 5070 Ti,
torch 2.11): 66 runs. Fault set: one row in 1024, one element, the last column and the small value
region of the 1024 x 1024 layer (completely wrong in float16 and bfloat16, 5% wrong in float32),
plus the existing scale, zero, NaN and rows faults on the MLP, each on CPU and CUDA: 50 runs.

| scoring | false fail (clean) | false pass (faults) |
|---|---|---|
| aggregate only (before) | 6 of 66 | 24 of 50 (every localized fault: 14 suspect at the right module, 4 suspect with no module blamed, 6 OK) |
| aggregate and local (now) | 6 of 66 | 0 of 50 |

The 6 clean failures are the same runs under both scorings: mobilenet_v3_small, efficientnet_b0
and convnext_tiny with random weights in float16, on both backends. Their activations shrink to
about 1e-7 at depth, below float16's smallest normal (6.1e-5), so they lose precision in float16 on
every device; the check reports that correctly and the local measure changes nothing there. On the
other 60 clean runs the largest local error is 0.14 of its local limit (vit_b_16, float16, CPU) and
the largest aggregate error 0.28 of its threshold.

Limits of the local measure: a slice is a full index of one dim, so a wrong tile (a block of rows
and columns) of small values in a large low precision tensor is seen only by the element measure,
on the tensor's scale; values below `rms / 32` are judged on that floor, so a bfloat16 region at
1/1000 of the tensor's scale can still be wrong unseen. Gradients (`truestar check --backward`) keep
the aggregate measure only (docs/GRAD_CHECK.md).

### Derived bound on leaf modules (TS017, 2026-11-30)

The fixed floors are far above what a correct kernel errs by: a bfloat16 Linear rounds each output
by at most 2^-8 of its value and the bfloat16 local limit is 0.32, so a row that is ten roundings
off passes them, and in float32 so does a row 500 roundings off. `src/truestar/checkbound.py` adds
the derived bound to every replayed module whose fixed verdict is OK, on eager torch backends that
are not simulated, in eval mode: every leaf, and every parent with ops of its own (a residual add, a
reshape and scale) whose children all passed; a parent's derivation covers its whole subtree from
its own inputs, so a bug in its own code is judged against everything a correct run of it can do.
A parent with a flagged child is not judged by the bound (the child is named), but it is still
replayed and judged by the fixed floors, so a divergence of its own is still named (TS010).

* the reference is the module in float64 on the very inputs the backend got (rounded to the model
  dtype, widened exactly), so an ill conditioned module (TS015) is not blamed;
* element: `|out - ref| <= lambda sigma + |rounded - ref| + 1 ulp`, the bound of `assert_derived_close`;
* slice: for every index of every dim, for every window of 32 contiguous elements of a 1-D output
  (aligned and shifted by 16, so a tail tile at any offset fills one), and for the whole output, the
  rms error over the rms of `max(sigma, ulp / 2)` is at most `max(2, lambda / sqrt(n))` for a slice
  of n elements;
* a module with an op that has no error model (`Tolerance.unknown_ops`) is not judged, and neither
  is a convolution on a GPU backend, or a parent with one inside: cuDNN picks transform algorithms
  (Winograd, FFT) whose error is
  spread over the output (a clean float16 conv on an RTX 5060 had 41 of 57600 elements up to 5x over
  the per element bound, 701 ulps), so the fixed floors alone judge it;
* over the bound is SUSPECT with TS017 (exit 1), never DIVERGENT; `TRUESTAR_CHECK_BOUND=off` skips it.

The error model of a CUDA backend is CUDA's: TF32 for matmuls and for convolutions each as
torch's own flag says (cuDNN's is on by default, the matmul one is not), and the reduced precision
split K of cuBLAS when torch allows it (on by default for float16 and bfloat16); the derivation
itself runs on the CPU.

**Measured (2026-11-30, CPU, torch 2.11, `tests/test_check_bound.py` and the probe it came from).**
A planted row (output row 5 of a 64 x 64 by 256 Linear) scaled by 1 + m x the measured rms rounding
of that Linear (float32 1.4e-7, float16 2.1e-4, bfloat16 1.7e-3):

| plant | float32 | float16 | bfloat16 |
|---|---|---|---|
| none (clean) | 0.06 | 0.23 | 0.23 |
| row 3x | 0.14 | 0.67 | 0.70 |
| row 10x | 0.40, not caught | 1.93, caught | 1.97, caught |
| row 30x | 1.20, caught | 5.8, caught | 5.8, caught |
| one element 30x | 0.06 | 0.74 | 0.81 |
| one element 100x | 0.21, not caught | 2.61, caught | 2.63, caught |

Numbers are the worst element or slice error over its limit (caught above 1). The fixed floors
alone miss every one of these plants. Also caught at 10 roundings in bfloat16 (tests in
tests/test_check_bound.py): a tail tile of 64 of 512 elements of a 1-D output, with alternating
signs so the lean test (TS961) stays quiet; a row of a parent's own residual add.

On CUDA (RTX 5060 laptop, torch 2.11, the same plant, 2026-11-30): with torch's default flags a
float16 or bfloat16 row is caught at 30x (10x: 0.69 and 0.71; 30x: 2.1), because those flags allow
cuBLAS to round every partial sum; with `allow_fp16_reduced_precision_reduction` and the bfloat16 one
off it is caught at 10x (1.9 and 1.96), as on the CPU. A float32 row is caught at 100x (30x: 0.94).
The clean models above stay inside their bound with either setting. Clean models (an MLP, a TransformerEncoderLayer, a conv net
with batch norm, LayerNorm, SiLU, Tanh and Softmax, resnet18) in float32, float16 and bfloat16:
every module inside its bound, the largest at 0.29 of it. Cost on resnet18 (2 x 3 x 64 x 64, CPU):
0.2 to 0.6 s check without the bound; 1.5 to 1.9 s with it on 69 modules (60 leaves, 8 blocks and
the model), 0.8 to 1.4 s when it judged the 60 leaves only.

Gap: in float32 the accumulation term of the error model (the chunked running sum bound of
`_partial_sum_sigma`) is about 25x the measured error of a K = 64 product, so a float32 row needs 30
roundings and a float32 element more than 100 to be caught; `test_row_ten_roundings_off_in_float32`
is a strict xfail that turns red when the model is tightened. That is the same bound the compiled
executor's kernel check reads.

### The reference stays float64 through the model's own casts (TS018, 2026-11-30)

A Hugging Face RMSNorm computes in `hidden_states.to(torch.float32)`; softmax takes
`dtype=torch.float32`; heads call `.float()`. In the float64 reference run those were downcasts, so
from there the reference was float32 math and shared a float32 backend's rounding (a float32 CPU
replay of such a norm measured an error of exactly 0). The reference run now goes through
`truestar.keep64.KeepFloat64`: an op that narrows a float64 input through a `dtype=` argument to a
dtype at least as precise as the model's (epsilon, largest finite value and smallest normal all covering it) gets float64 instead, and the report carries TS018 (info)
with the ops it kept. A cast less precise than the model's dtype (fake quantization, or float16 in a bfloat16 model, whose range is smaller) is kept as
written; an op that meets a float64 tensor and a narrower one gets both in float64 (exact; the HF
rotary `inv_freq.float() @ position_ids.float()`). Where the model's code needs a narrower dtype the
mode cannot widen it, and TS018 names each place: in place copies and in place ops into a narrower
tensor, `out=` buffers of a narrower dtype, and `view(dtype)` bit tricks, whose float64 input is
first rounded to the model's dtype (or the float of the view's size) so the bits mean what the
model meant. If the kept run raises, the float64 reference is rerun without keeping and TS018 says
so; only a reference that cannot run in float64 at all falls back to the model's dtype (TS003). `TRUESTAR_CHECK_KEEP64=off` restores the old behaviour.
PyTorch's own CPU float64 kernels are still the reference's arithmetic, so their bugs (a float64
`sqrt` that is not correctly rounded, docs/RANDOM.md) are inherited.

## Cross check against FPTaylor (2026-11-25)

`scripts/bound_crosscheck.py` checks the derived bounds above against FPTaylor (MIT,
github.com/soarlab/FPTaylor), a tool that computes a sound bound of |kernel - exact| over a box
of inputs. The corpus: exp, log, tanh, erf, rsqrt, sigmoid, SiLU, softplus, three GELU forms,
1 - exp(x) and -expm1(x), layer norm on rows of 4 (centered and with a large common offset),
softmax on rows of 4, dot products of 4 and 8 terms, and one AdamW step, each in float32, float16
and bfloat16. Each formula is written once (a small expression language in the script) and turned
into both the FPTaylor input, with one rounding per op in the precision that op runs in, and the
float64 evaluation the pointwise check uses. The op model is the one Truestar states: one unit
roundoff for arithmetic and square root, `TRANSCENDENTAL_ULPS` (4) unit roundoffs for exp, log,
tanh, rsqrt, expm1 and log1p, float32 inside reductions for half types.

Per formula and output it reports Truestar's largest `assert_derived_close` bound over a grid of the box
(about 4000 to 8000 points, corners included), FPTaylor's bound and their ratio, and two pointwise
checks against the first order worst case of the same op model (every op's error chosen against
the result, by autograd): the default 8 run bound, and a 64 run bound that removes the sampling
noise of the error model. Flags: `BELOW` (Truestar's largest bound under FPTaylor's: unsound),
`MODEL_BELOW` (the 64 run bound under the worst case at a point: a gap in the model), `OPBOUND_*`
(the same two for `truestar.opbounds` on softmax and dot products), `LOOSE` (over 100x FPTaylor),
`POINT_BELOW_SAMPLED` (informational, see below). Where FPTaylor fails or warns that its second
order term dominates (interval overestimation through exp and division), the box is bisected and
the max over the pieces kept. FPTaylor has no erf, so erf and erf GELU get the pointwise checks only.

`tests/test_bound_crosscheck.py` runs the comparison against cached FPTaylor results
(`tests/data/bound_crosscheck_fptaylor.json`, keyed by the hash of each FPTaylor input, so a change
to the corpus or the op model shows as stale) and needs no FPTaylor. Regenerate with
`--fptaylor <path> --write-fixture tests/data/bound_crosscheck_fptaylor.json`.

FPTaylor's bound is its optimizer's upper bound; it also reports a lower bound (an error its model
reaches in the box). A Truestar bound between the two is `*_FPT_GAP` (inconclusive, the gap is
FPTaylor's own slack), under both is a definite `BELOW`.

**Measured (2026-11-25, FPTaylor 0.9.4+dev at b5a77ca, OCaml 4.14.2, CPU server; about 50 min,
softmax in float32 alone 44 min over 13 box pieces).** 92 rows (formula, dtype, output):

| result | rows |
|---|---|
| Truestar `assert_derived_close` bound under FPTaylor's sound bound (`BELOW`, `REL_BELOW`) | 0 (the planted 1 - exp(x) against -expm1(x) rows are, as they must be) |
| ratio Truestar / FPTaylor | 3.8 to 104; elementwise 16 to 76, layer norm and softmax 9 to 18 in float32 and 48 to 104 in half types, dot products 11 to 24, AdamW 8 to 12 |
| over 100x (`LOOSE`) | 4: softmax outputs 0 and 3 in float16 and bfloat16 (101x to 104x) |
| 64 run bound under the pointwise first order worst case (`MODEL_BELOW`) | 0; lowest ratio 1.79 (AdamW parameter, float16) |
| 8 run bound under it at some grid points (`POINT_BELOW_SAMPLED`) | 7 rows, at most 4.9e-4 of the points, lowest ratio 0.81 |
| `truestar.opbounds` under FPTaylor or the pointwise worst case | 0 after the fix below; softmax float32 sits between FPTaylor's lower and upper bound (0.77x to 0.95x of the upper) and equals the first order worst case pointwise |
| FPTaylor could not bound | AdamW parameter update in float16 and bfloat16 (its Taylor form overflows, `num_of_float: inf`, on every piece) |

Findings:

* **Fixed, `opbounds.bound_softmax`:** it counted one exp error at `exp_ulps u` where the numerator
  and the denominator each carry `2 exp_ulps u` (one ulp is up to 2 u, as `bound_elementwise`
  has it). The first order worst case on a row of 4 was 1.4x over the old bound. Now
  `y (2 c' (1 - y) + gamma_{n-1} + u)` with `c' = 2 exp_ulps u`, equal to the first order worst
  case at every grid point (test: `tests/test_opbounds.py::test_softmax_bound_covers_both_exp_errors`).
* **Sampling, not a model gap:** the per element sigma is an RMS of 8 random error model runs, so
  at about 1 in 4000 to 1 in 2000 elements of a composed formula (sigmoid GELU, layer norm with an
  offset, the AdamW first moment) it falls low enough that the bound is under the worst case its
  own op model allows (0.81x at the lowest). With 64 runs every point clears it by 1.8x or more.
  Left as is: removing it costs 8x the derivation time, and a correct kernel would have to sit at
  its worst case on exactly those elements.
* **Loose in half types (fixed 2026-11-25, normlean):** softmax and layer norm in float16 and
  bfloat16 charged `TRANSCENDENTAL_ULPS` working dtype unit roundoffs per element, while the
  policy (and PyTorch) computes them in float32 and rounds once to the half type. They now charge
  `TRANSCENDENTAL_ULPS u_acc` plus one `u` of output rounding (`tolerance._out_round`; float32
  unchanged). At db59544 (after the gated GELU rule, which these numbers include) the half rows
  were 113x to 243x over FPTaylor (23 rows over 100x); now softmax 55x to 63x and layer norm 29x to
  60x, 3 rows over 100x (SiLU, untouched). No row under FPTaylor's sound bound or the pointwise
  worst case (`tests/test_bound_crosscheck.py`, cached fixture unchanged). Float32 layer norm moves
  from 22x to 36x to 24x to 41x with the new norm model below.
* The interval comparison alone cannot see a cancelling kernel judged by the bound of a stable one
  (1 - exp(x) against -expm1(x) is only 3.8x on absolute error); the relative and pointwise
  checks flag it.

## Operator local bounds for comparing two stacks (2026-11-24)

`truestar.opbounds` answers a narrower question than `assert_derived_close`: two stacks that are not bitwise
reproducible (two engines, two GPUs, two batch sizes) ran the same operator on the same inputs and
got different bits; is that rounding? Each operator is bounded on its own inputs, with no
propagation from earlier ones (research item 1.6; per operator bounds as in arXiv 2510.16028):

* worst case: `gamma_n u` times the sum of absolute terms, valid for any summation order;
* probable: Higham and Mary's probabilistic bound (SIAM J. Sci. Comput. 2019), which grows with
  `lam sqrt(n) u` instead of `n u`, with `lam` chosen from a stated confidence (default 0.999). It
  assumes independent, mean zero rounding errors, so it is labelled probable, never proven.

`bound_matmul` (with bias), `bound_sum` (and mean), `bound_softmax` (with the exp ulp bound) and
`bound_elementwise` (a stated ulp bound) return both per element; `compare(op, bound, a, b)` judges
`|a - b|` against twice each (both stacks within it of exact): `rounding`, `look_closer` (TS1098,
above probable, within worst case) or `not_rounding` (TS1099, above worst case). The accumulation
precision (`acc`) is declared by the caller because it is a property of the stack.

Measured (tests/test_opbounds.py, CPU): a float32 matmul (64 x 2048 x 48) summed in two orders is
`rounding` at 0.0032x of the pairwise probable bound and 0.0004x of the worst case (the probable
bound is 8x tighter there, and both are far above what two correct orders actually differ by). A 1% of the absolute sum fault on one element is `not_rounding`. A
stack with a float16 running accumulator compared to exact, under a declared float32 accumulation,
is flagged. 2000 reordered float32 sums of 4096 terms: none above the probable bound at 0.999.

Comparison only: nothing here changes a model's run, and the worst case bound stays the verdict that
counts. Not covered: layer norm, attention and convolution (they need their own rules), and inputs
that differ between the stacks (then the bounds do not apply).

## The compiled executor's first call checks (2026-11-25, P64)

The first call of a compiled program (`truestar.compiler`) is checked three ways against float64:
each kernel against the kernel IR's float64 reference, each region (the kernels covering a group of
IR ops) against those ops in float64, and the whole program end to end. Each check first applies a
fixed bar: `BASE_TOL` of the dtype for a kernel and a region (float32: 2e-5, relative to the
output's largest value), and `BASE_TOL x 4 x sqrt(kernels)` end to end. The bar knows nothing about
the computation, so it was both too tight and too loose: it refused correct float32 training steps
whose outputs are ill conditioned (11 of the fair benchmark's 12 training configs), and it passed
errors far larger than a correct step's (a wrong weight decay sign: 2.0e-5 off where the correct step
is 6.5e-8 off, both within the end to end bar of 5.3e-4).

**Over the bar, the derived bound decides.** An output over its fixed bar is judged again by the
bound this page derives (Method above), from the computation the check covers:

* **End to end** (`CompiledProgram._derived_verdict`): `fn` is the reference interpreter running
  the whole program in float64; the rounded run rounds every op result to the working dtype; the
  error model runs give every op result the error a correct kernel can make there, propagated
  through the rest of the program (through the backward and the optimizer of a training step).
  The output passes within `lambda sigma + |rounded - ref| + 1 ulp + 1e-3 u rms(ref)` per element and
  its RMS limit. Accepted outputs are listed in `cp.derived_accepts` and named by a TS784
  warning (a call that writes the caller's state logs them to `truestar.verify` instead), in every
  rule that reaches the bound ("bar" and "derived"), never silently.
* **Region** (`GroupCheck._within_derived`): the same, with `fn` the region's own IR ops from the
  region's inputs.
* **Kernel** (`kernel/verify.py check_outputs`, `kernel/compiler.py _derived_runs`): the kernel IR
  expression in float64 with every node rounded to float32 (`reference.RoundedEvaluator`), and 8
  error model runs with every node's result given a uniform relative error of one unit roundoff,
  four for transcendental functions (`reference.ErrorModelEvaluator`); the same verdict, with the
  ulp that of a 16 bit output's dtype (the store's rounding, which the rounded run stops short of:
  a kernel that rounds inside with `rnd` and then cancels, such as a fused rotary backward, is off
  from float64 by both roundings; 2026-11-28). Only for
  kernels that compute in float32 (float32, float16 and bfloat16 kernels: their math is float32); a
  float64 kernel keeps its fixed tolerance.
* **Kernel sums of computed terms** (`kernel/verify.py computed_sum_outputs`, `term_error_expr`,
  2026-12-01). A float32 sum whose terms are loads or one product of loads is judged by the sum
  bound of its additions alone. A sum whose terms are computed (an LSTM projection fused with its
  cell, `sigmoid(o) * tanh(c) * w`) also carries each term's own rounding, so it is held to the sum
  bound PLUS the sum over its terms of a worst case bound on each term's error, on top of the fixed
  tolerance and its rescues (which never lift it). The term bound is built as an IR expression and
  evaluated by the float64 reference: each node carries its operands' bounds through it (exactly for
  monotone functions, `|a| e_b + |b| e_a + e_a e_b` for a product, a guarded quotient rule) and adds
  its own rounding: `u` for IEEE add, sub, mul, div and sqrt, `2 TRANSCENDENTAL_ULPS u` for exp,
  sigmoid, tanh, log, erf, expm1, rsqrt, cos and sin, plus the `|x| u` that the `ex2(x log2 e)`
  argument rounding adds to exp (times `1 - sigmoid(x)` for sigmoid) and an absolute `8 u` for log.
  Exp and sigmoid also carry `|x|` times the relative error of log2 e
  rounded to float32 (0.22 u, one way), and sigmoid is bounded from its parts, `(1 - sigmoid(x))`
  times exp's bound plus the add's `u` plus Triton's approximate division (2 ulps, `4 u`); a probe at
  `x log2 e` just above 64 had tl.exp and tl.sigmoid 1.05x over the bound without them. Since
  CODEGEN 22 a float32 kernel's own exp forms `x log2 e` from a two part constant
  (`triton_backend.EXP_SOURCE`), so its argument is rounded once to nearest and no longer leans
  (the TS960 lean test refused a correct exp over x in [44.36, 44.6]); the bound keeps the
  constant's term for tl.sigmoid and backends that multiply by the float32 constant.
  No independence is assumed, so transcendental errors that lean one way are covered. Terms with a
  nested reduction or a selection on a rounded value keep the fixed tolerance; an element whose term
  bound is not finite (a divisor within its error) is judged by the fixed tolerance alone.

* **Cut at verified outputs** (`CompiledProgram._cut_verdict`). An output over its derived bound
  that is computed from other outputs which passed theirs is judged again from them: the part of
  the program between the program inputs, those outputs and this one runs in float64 with the
  compiled values of those outputs in place of their float64 ones, and the output must be within
  the bound derived for that part. The case it exists for: AdamW's first step moves each weight by
  about `-lr sign(g)`, so where a gradient entry is within its own error of 0 a correct execution
  may flip the update (2 lr). The error model runs draw normal errors around float64 and see such a
  flip only as often as it happens (5% per run for an entry 1.6 sigma from 0), so 8 runs leave its
  bound far too small: on the fair benchmark's resnet18 AdamW step the independent float32
  evaluation itself flipped one weight of `layer3.0.conv2` (10x its bound) and the compiled step
  flipped six, every one with a gradient (`exp_avg`, an output) within its derived bound. Given
  the compiled `exp_avg` and `exp_avg_sq`, the update is determined and the flip is checked
  exactly. Sound by composition: the moments are right by their bounds, the weight is what the
  program computes from them by this one. A wrong optimizer formula is in the part judged here
  (wrong decay sign, missing bias correction: still refused) and a wrong gradient fails at the
  moments. Accepted outputs are listed in `cp.derived_accepts` with `via_outputs`.
* **Where it runs.** On the outputs' CUDA device; when that runs out of memory, once more without
  keeping every op's sigma between runs (`derive(memo=False)`), then on the CPU. When no device can
  hold it, `cp.derived_unavailable` is set and the fixed bar is the verdict. Cost, measured as the
  whole first call (compile, launch tuning and every check, the derivation included) on an RTX 5070
  Ti, whose float64 runs at 1/64 rate: MLP 65 to 70 s, encoder layer 24 to 27 s, Llama style step
  50 to 54 s, resnet18 batch 32 1326 to 1339 s (its conv weight gradients sum 100352 terms each and
  the running sum rule walks them in chunks of 32; the derivation alone took 805 s in a separate
  run). Once, at the first call. The resnet18 derivation does not fit in 16 GB with the memo and
  falls back to running without it; its CPU fallback held about 20 GB of host memory.

Why this is a derivation and not a looser bar: a correct execution in the working precision rounds
every op result once (the rounded run) and its kernels may differ from correct rounding by the
error model's sizes; the bound is how far such executions are from float64 on these inputs. Where a
formula cancels (`1 - exp(x)` for a tiny x, AdamW's division by `sqrt(v) + eps` on its first step,
a momentum buffer of a gradient whose terms cancel) every correct float32 execution is far from
float64, the error model runs are too, and the bound is wide; where nothing cancels the bound is a
few ulps, tighter than the fixed bar. An output within the fixed bar is accepted as before (the
derivation runs only for outputs over it, so passing programs pay nothing).

**Strict for training loops.** `compile_program(..., end_to_end=...)`: `"bar"` is the rule above;
`"derived"` judges every float output by its derived bound alone, also one within the fixed bar; the
default `"auto"` is `"derived"` for a call that writes the caller's state in place (`update=` or
`donate=True`, as a training loop calls its step, the fair benchmark and `CompiledTrainStep`
included) and `"bar"` otherwise. Such a call's error is carried into every later step, and the
fixed bar is loose enough to pass a wrong optimizer (below), so a training step pays for the
derivation (about ten float64 runs of the program, once, at its first call) to be judged by its own
bound. The bar is kept for other programs only as a cheap first pass.

**Still caught** (`tests/test_trainverify.py`, a small MLP step, the wrong step's results put in
place of the compiled step's results at the first call `cp(inputs, update=upd)`, as a code
generator bug would make them; every one is refused by the default and passes when the results are
right): AdamW with its decoupled weight decay of the wrong sign (16333 of 16384 elements over their bound, worst 33x, RMS 106x its limit, in
`fc1.weight_new`; 2.0e-5 off, within the fixed bar of 5.3e-4, so `"bar"` alone passes
it), AdamW without `1 - b1^t`, without `sqrt(1 - b2^t)`, every gradient scaled by n / (n - 1) under
AdamW and under SGD, and every gradient rounded through float16 and back (a wrong cast) under AdamW
and under SGD (within the fixed bar too). A kernel computing `sqrt(exp(x) - 1)` where
`sqrt(1 - exp(-x))` was compiled is refused by the kernel check; the hand written `sqrt(1 - exp(x))`
itself passes and is not called a code generator bug.

Measured on the fair benchmark's 12 training configs and a Llama style full fine tune step: results/pc-trainverify/README.md.

### Order free sums: the proven bound of the osum (2026-12-09)

A kernel output that is exactly one float32 order free sum (`osum`, an order free kernel's row sum;
the term a load, or a product of two loads, under exact selections) is judged by the bound the osum
itself proves (docs/SEMANTICS.md SEM-OSUM-1, `ordersum.error_bound`), element by element, instead of
the fixed relative tolerance. For a row of n terms whose largest finite term has the biased exponent
field emax (at least 1), with L = emax - 165, A the float64 sum of the term sizes and R the float64
reference:

    |out - R| <= n 2^(L-1) + ulp32(max(|out|, |R|)) / 2 + 2^-149 + gamma A / (1 - gamma)
                 [+ 2^-24 A + n 2^-150 when the term is a product]

with gamma = (n - 1) 2^-53 / (1 - (n - 1) 2^-53), the worst case of the float64 reference's own sum in
any order. The first two terms are the osum's contract (one rounding per term onto the row's grid,
one rounding of the exact integer total); the gamma term is the reference's own error, and the
product term is the float32 rounding of a product before it is put on the grid. The bar scales
with the row's top term and its length, never with the result, so a row that cancels is judged by
the size of what it added. It is a worst case, so a correct osum is never refused by it, and it
is tighter than the fixed tolerance wherever the row does not cancel: an osum off by 1e-6
relative (inside the fixed 6e-5 at width 4096) is refused. No rescue (derived run, magnitude of the
terms) lifts it. A NaN, an infinity or a shape difference keeps the verdict of the size check. An
output that passes only through this bound (its error is over the fixed relative tolerance) is
never silent: the check warns once per kernel with TS212 (`verify.OsumCancellationWarning`), naming
the output, the row, the error, the bound, the condition number sum |t| / |sum| and the binned
(exact, still order free) sum as the way to get the exact result.

Why: a referee chain ending in the row sum of a layer norm output at width 4096 (rows that sum to
about 1e-6 from terms of size 1) was refused with "relative error 3.4e-4 > tolerance 6e-5" while
its osum was bit for bit the definition and its error a few percent of the bound above. The
magnitude rescue that judges a cancelling plain sum by its terms never ran for it: the magnitude
kernel is only built for a kernel with a plain `sum` (an order free kernel has only `osum`).
Refused by the new bar on the same rows (tests/test_osum_bar.py): one term dropped, one term
counted twice, a float32 sequential or torch sum in place of the osum, the grid cut to 30 or 24
bits. Measured numbers: local_agents/DONE_06_OSUMBAR.md.

## Slope tests of the bounds (2026-12-05)

`truestar bounds slopes` sweeps K from 2^4 to 2^16 for the worst case and probable bounds of
`truestar.opbounds` and for the running sum sigma of this page, on random and adversarial inputs,
and fits the log log slope: [VERIFIER_BOUNDS.md](VERIFIER_BOUNDS.md#slope-tests). The worst case
bound holds (slope 1.021 against 1); the running sum sigma does not hold on inputs whose every add
rounds the same way yet pass the independence test (slope 0.545, 56.9 sigma at K = 4096), an open
problem listed there.

## Limits

* `fn` is run in float64 and must mean the same function there. A function whose meaning depends on
  the input dtype (an explicit float16 cast inside it) is checked against what it computes in
  float64.
* Ops without an error rule are taken as four ulps elementwise, or as a plain reduction when they
  reduce; the report lists them (`notes`). Convolutions keep the classic `sqrt(K) u sum|x w|` bound
  (no running sum rule yet), so they are less sensitive than matmuls.
* The model is per op. A fused kernel that keeps wider intermediates is more accurate and passes; a
  kernel that is less accurate than one rounding per op (for example a float16 accumulator over
  more steps than split K uses) fails, which is the intended policy. A float16 accumulator over few
  steps (16 at K = 512) is within what PyTorch's default reduced precision reduction policy permits
  cuBLAS; set that flag to False to check the strict policy.
* Random sampling of the error model: 8 runs per derivation. The per element tolerance includes the
  rounded run and a ulp, and no correct kernel in the benchmark came within half of its bound.
