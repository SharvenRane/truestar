# Bounds a verifier can use: rounding models, slope tests, declared ranges

Author: Sharven Rane. Written 2026-12-05. Plan 0.4 item 16. Code: `src/truestar/roundmodel/`
(`export.py`, `evaluate.py`, `enclose.py`, `cli.py`), `src/truestar/slopecheck.py`,
`src/truestar/gemmbound.py`. Tests: `tests/test_roundmodel.py`, `tests/test_slopecheck.py`,
`tests/test_gemmbound.py`. Studies: `scripts/roundmodel_radius_study.py`,
`scripts/slopecheck_sweep.py`, results in `results/roundmodel/`.

Nothing on this page is a certification. It gives a verifier the arithmetic Truestar runs, checks
Truestar's own error bounds against measurements, and compares interval bounds under two models of
the arithmetic. Every number below was measured on the CPU dev box only; none is a ranking number.

## Why

Neural network verifiers prove properties of some arithmetic. Most assume real numbers, and the
float sound ones assume a generic float32 evaluation in an unknown order. Szász et al. (ICML 2025)
built networks that exploit the deployed float order to fool every verifier they tested, and a
mechanized float sound certification reports CIFAR-10 losing 27.22 points of certified rate to
float effects in one version (arXiv 2603.13334). Truestar fixes its summation orders and
accumulators, so it can publish them: which sums are exact, in which order and format the others
accumulate, and every point where a value is rounded. A proof against that description covers the
bits that run.

## The exported rounding model

```
truestar roundmodel examples/roundmodel_mlp.py -o mlp.rounding.json
truestar roundmodel examples/roundmodel_mlp.py -o mlp.rounding.json --format agent
```

The command compiles the model for Truestar's CPU executor in float32, exports its rounding model,
runs the independent evaluator on the example inputs and compares the bits with the compiled run.
Only when every output bit matches does it write `mlp.rounding.json`, `mlp.weights.json` and
`mlp.inputs.json` (bit exact hex values) and print the command that reruns the evaluation from those
files alone:

```
python -I src/truestar/roundmodel/evaluate.py mlp.rounding.json mlp.weights.json mlp.inputs.json
```

Exit codes: 0 written and verified; 1 the evaluation differs from the compiled bits (TS1961, a
Truestar bug, nothing written); 2 a usage error or an op without a published model (TS1960, nothing
written). The agent JSON follows docs/AGENT_INTERFACE.md (`schema_version` 1, `command`
`roundmodel`, `files`, `rounding_model`, `next_actions` with the evaluator command).

From Python:

```python
import torch
from truestar import ir, roundmodel
from truestar.compiler import compile_program

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)).eval()
x = torch.randn(4, 8)
prog = ir.import_module(net, (x,))
cp = compile_program(prog, "cpu", "float32")
doc = roundmodel.export_compiled(cp)              # the rounding model (a dict, JSON ready)
weights, inputs = roundmodel.weights_doc(prog), roundmodel.inputs_doc(prog, [x])
print(roundmodel.verify_export(doc, weights, inputs, cp([x])))    # {'linear_1': 0}: no bit differs
generic = roundmodel.generic_float32(doc)         # what a verifier assumes without the export
y = roundmodel.evaluate_torch(generic, weights, inputs)["linear_1"]
print(roundmodel.bit_differences(y, cp([x])[0]), "of", y.numel(), "outputs differ under generic float32")
```

### Schema, version 1

A document has `schema` `truestar.rounding_model`, `version` 1, `producer` (Truestar and torch
versions), `target` (backend, executor, dtype, the CPU product contract version), `formats`, the
`inputs`, `params` and `outputs` with shapes and formats, and `ops` in execution order. A tensors
document (`truestar.rounding_model.tensors`) holds each tensor's shape, format and bits.

* **Formats** are stated by their numbers, not by name: `precision` (significand bits with the
  hidden bit), `emin` and `emax`, gradual underflow. binary32 is (24, -126, 127), binary64
  (53, -1022, 1023). A verifier reads the numbers.
* **A rounding point** is `{"format": F, "mode": "nearest_even"}`, written R_F below: round the exact
  value once to F, ties to even, overflow to infinity. Version 1 defines only this mode.
* **Ops**: `linear`, `matmul`, `sum` (last dim), `add`, `sub`, `mul` (two tensors, broadcast), `reshape` (row major, exact),
  `relu` (max(x, +0), NaN kept, exact), `neg` (exact). Each names its `store` rounding; the
  arithmetic ones name their `rounding`; the contractions and sums name a `sum`.
* **Sum kinds**:
  * `sequential`: `acc = +0`, then `acc = R_acc(acc + term)` term by term in the stated `order`
    (`ascending`). `product` is `exact` (the product enters the add unrounded) or a rounding point.
  * `order_free` (kernel/ordersum.py): the anchor is the largest binary32 exponent field of the
    row's finite terms (at least 1), the grid step 2**L with `L = anchor - 126 - 39`, each term rounded
    to an integer multiple of 2**L (ties to even), an exact integer total, then
    R32(R32(total) * 2**L): the second rounding is exact unless the result is subnormal. A zero total
    is +0; NaN and infinities by count.
  * `exact_blocks` (kernel/tcexact.py, portable tensor cores): per K block of 64 (or 16, 32)
    columns, a power of two scale per operand row or column read from R32(max |v| * (1 + 2**-7)),
    three integer digits per value cut by exact steps, exact integer sums I_0, I_1, I_2 per digit
    weight, then s = R32(R32(R32(I_2) * 2**-7) + R32(I_1)), s = R32(R32(s * 2**-7) + R32(I_0)), the two
    scalings, and the blocks added in increasing K order by R32. TF32 operands are R_tf32 of the
    float32 inputs first.

The evaluator (`roundmodel/evaluate.py`) is the reference reading of the schema. It imports the
standard library only (a test parses its imports), holds every exact intermediate as a dyadic
rational (two Python integers, `m * 2**e`), and does every rounding itself from the format's numbers.
`roundmodel.validate(doc)` lists structural problems of a document.

### What is exported

The CPU executor (`compile_program(prog, "cpu", "float32")`, Truestar's numba kernels), whose
contract docs/BACKENDS.md and kernel/cpu_backend.py state:

| op | rounding model |
|---|---|
| linear | `sequential`, exact products of the float32 operands, binary32 accumulator from +0 (each add of an exact product rounded once: a fused multiply add), k ascending; under TRUESTAR_CPU_ACC=float64 a binary64 accumulator; the bias added by R64; the store R32: y = R32(R64(acc + b)) |
| matmul (2 dims) | the same without bias |
| sum over the last dim | `sequential` in binary64, then R32 |
| add, sub, mul | one R32 (numba computes some of these in float64 first; R32 of R64 of a binary32 sum, difference or product equals one R32, since 53 >= 2 * 24 + 2) |
| relu, neg, reshape | exact |

Refused with TS1960, naming the op: any other op (softmax, layer norm, GELU, convolution, data
movement), transcendental functions (the CPU executor calls the host math library, whose rounding is
not published), float16 and bfloat16 programs (their values are rounded outside the CPU kernels),
symbolic shapes, programs with fallbacks or library ops, and GPU targets. The order free and exact
block sums are GPU kernel modes (`same_bits` and `portable_tensor_cores` are refused on the CPU), so
they are exported only as one op documents (`roundmodel.single_op_model` with
`roundmodel.order_free_row_sum()` or `roundmodel.exact_blocks_sum()`) and checked against their
definitions.

### Measured (2026-12-05, CPU dev box only)

* ReLU MLPs compiled for the CPU executor, the standard library evaluator reading only the exported
  model, the weights and the inputs: every output bit equal at (16, 32, 32, 4) batch 64,
  (8, 300, 5) batch 1 and (24, 130, 17, 3) batch 7, and on a net with mul, sub, neg, add and a row
  sum. The generic float32 model of the same networks (float32 products and accumulation, same
  order) differs in **215 of 256**, 5 of 5 and 19 of 21 outputs. Run as `python -I` in a fresh
  process, the evaluator imported no torch, NumPy or Truestar module.
* An exporter that described a float32 accumulator instead (a monkeypatched descriptor) is caught
  by the self check as TS1961.
* `exact_blocks` descriptor against `tcexact.emulate_matmul` (the NumPy twin the GPU kernels equal):
  equal bits for float16, bfloat16 and TF32 operands, K = 16, 64, 70 and 100 with blocks of 16, 32
  and 64, a zero, a row 2**-20 below the others and float16 overflows to infinity (NaN payloads
  aside: NumPy's are not part of the model). Against the GPU kernel itself: owed (OWED_GPU.md).
* `order_free` descriptor against `ordersum.order_free_sum`: equal bits on rows of 1 to 3000 terms
  with wide exponents, zeros, all -0.0, subnormal terms and totals, ties on the grid, infinities of
  one and both signs and NaN.

## Slope tests

A bound checked one run at a time can be wrong and pass every run: if it grows like sqrt(K) where
the error grows like K, each run at the sizes tested is under it and a larger size breaks it. Code
verification in nuclear engineering checks a claimed order of growth by sweeping the size and
fitting the slope (BISON verification). `truestar.slopecheck` does that for every stated bound in
Truestar: at each K it records the ratio of the observed error (against an exact or float64
reference) to the bound, over many elements and draws, and fails (TS1962) when a ratio exceeds 1 or
when the least squares slope of log2(top ratio) against log2(K) exceeds 0.1, the top ratio being the
mean of the largest tenth of the ratios at that K (the single largest is too noisy to fit: a sweep
with two draws per K fitted +0.21 for a bound that fits -0.02 to -0.09 with sixteen).

```python
from truestar import slopecheck
r = slopecheck.slope_check("order_free_sum", "adversarial")
print(r.text())                     # ratio slope, observed and bound slopes, worst ratio, verdict
```

```
PYTHONPATH=src python scripts/slopecheck_sweep.py            # every tier, K = 16 .. 8192
PYTHONPATH=src python scripts/slopecheck_sweep.py --long     # K = 16 .. 262144
```

Tiers: `ordersum.error_bound` on the exact grid total and with half an ulp of the float32 result;
`opbounds.bound_sum` and `opbounds.bound_matmul`, worst case and probable, on a sequential float32
implementation and on torch's; the derived tolerance (`tolerance.derive(...).bound()`, the bound
behind `truestar check`'s TS017) on both; the CPU executor's contraction under its float32 contract
(the default from 0.3.1, tier `cpu_linear`), whose bound `gamma_K(2**-24) sum|x w| + (1 + gamma_K) K
2**-150` is stated in `slopecheck.cpu_linear_bound32` and measured on an exact fused multiply add
chain (`slopecheck.cpu_dot32`, checked bitwise against the compiled kernel), and under
`TRUESTAR_CPU_ACC=float64` (tier `cpu_linear_float64`), whose bound
`gamma_K(2**-53) sum|x w| (1 + 2**-24) + 2**-24 |y| + 2**-150` is stated in
`slopecheck.cpu_linear_bound`; and the per call GEMM enclosure below (`per_call_enclosure`). Input families: Gaussian, uniform positive, log uniform magnitudes over
2**-40 to 1 ("wide"), and for the order free sum an adversarial family whose every term sits 3/8 of a
grid step above a grid point, so every grid rounding has the same sign and the error is the bound's
own linear growth. The derived tolerance is fitted from K = 256 on (`Tier.fit_from`): below it the
bound's constant floor (one ulp, the rounded run) dominates and the ratio rises with K until the
sum's own term takes over; every K still gets the ratio check.

Measured, K = 16 to 262144 (65536 for the derived tolerance), `scripts/slopecheck_sweep.py --long`
with seed 0, `results/roundmodel/slopes_long.json` (the float32 contract's `cpu_linear` rows below:
`slopecheck.slope_check` with `ks=SLOW_KS`, seed 0, 2026-12-06): **every tier passes** (the slow test
`test_every_stated_bound_passes_its_long_sweep` repeats it with seed 1, and the fast sweep passed
with seeds 0 to 3). Selected rows (slopes of the worst error and of the bound at the same element
over the fitted range):

| tier, family, implementation | worst ratio | top ratio slope | error slope | bound slope |
|---|---|---|---|---|
| order_free_sum, adversarial | 0.75 | +0.004 | +1.004 | +1.000 |
| order_free_sum, wide | 0.311 | -0.498 | +0.515 | +1.046 |
| order_free_sum_result, positive | 0.99997 | -0.001 | +0.998 | +0.996 |
| opbounds_sum_probable, positive, sequential | 0.146 | -0.041 | +1.489 | +1.521 |
| opbounds_matmul_probable, positive, sequential | 0.177 | -0.027 | +1.486 | +1.545 |
| opbounds_matmul_worst, gaussian, torch | 0.138 | -1.359 | +0.595 | +2.020 |
| derived_tolerance, gaussian, sequential | 0.606 | +0.052 | +0.988 | +0.835 |
| derived_tolerance, positive, sequential | 0.563 | +0.047 | +1.454 | +1.429 |
| cpu_linear_float64, positive (the 0.3.0 contract) | 0.999 | +0.010 | +1.000 | +0.998 |
| cpu_linear, gaussian (float32 contract) | 0.142 | -1.000 | +1.007 | +2.010 |
| cpu_linear, positive (float32 contract) | 0.197 | -0.492 | +1.480 | +2.015 |

What the sweep says beyond pass: the adversarial order free rows meet `error_bound`'s linear growth
exactly (slope 1.004 against 1.000, at 3/4 of it), so the bound is tight in K; the probable bounds of
opbounds are nearly tight for positive sequential sums (top ratio slope -0.04), which is where their
independence assumption is closest to failing; the derived tolerance against a sequential float32
dot has a top ratio that still rises by about +0.05 per doubling of K up to 65536 (its worst ratio is
0.61 there), within the 0.1 limit but the closest of all tiers, so it is the first to watch if K
grows further; torch's own float32 matmul changes its summation order near K = 2048 and its error
falls relative to every bound from there.

Seeded wrong bounds (`tests/test_slopecheck.py`), each passing every single run of the K = 16 to
8192 sweep:

* `ordersum.error_bound` replaced by one that grows like sqrt(n) (equal to the true bound at n =
  8192, so above it on the whole sweep): every ratio at most 0.75, but the top ratio slope is
  **+0.508**: TS1962. Extending the sweep to 32768 and 131072 terms exceeds it, as the slope
  predicted.
* `opbounds.gamma_probable` with its sqrt(n) removed (equal at n = 8192): every ratio at most 0.081,
  top ratio slope **+0.449** on positive sequential sums: TS1962.

The sliced float64 reference (kernel/f64emu.py) needs CUDA, so its slope test is a GPU test
(OWED_GPU.md). Round once functions and the exact blocks have no K dependent bound to sweep (the
first are correctly rounded, the second exact per block, then a fixed number of roundings).

## Per call GEMM enclosure

Plan insert 16a. `truestar.gemmbound.enclose_matmul(a, b, c_hat, bias=None, model=...)` returns,
per element of a computed product `c_hat`, a radius r with |c_hat - (a @ b + bias)| <= r for the
exact real product, under a stated accumulation model. It costs one extra GEMM, fl(|A| |B|) in
float32 on the operands' device, run with float32 products forced (TF32 and bfloat16 passes off for
that call, the caller's setting restored); no float64 product is formed. The idea of bounding a
product's error with one more product of absolute values is Rump's (JCAM 2012); the bound here is
derived for Truestar's models, with underflow, in the module docstring. Opt in: nothing in
Truestar calls it, and no default path changes.

* `any_order_float32`: c_hat is a float32 sum of float32 products (rounded or fused) in any order
  or tree, with no Strassen like algorithm and no TF32 or lower precision products. With
  u = 2**-24, eta = 2**-149, n = K (plus one with a bias) and P_hat = fl(|A| |B| (+ |bias|)):
  r = gamma_n (P_hat + K eta / 2) / (1 - n u) + (1 + gamma_n) K eta / 2. The factor 1 / (1 - n u)
  and the K eta / 2 inside cover P_hat underestimating the exact |A| |B|.
* `cpu_executor_float32`: Truestar's CPU executor under its default contract (one float32
  accumulator, one fused multiply add per product in k order, a bias added with one more
  rounding): an `any_order_float32` sum with n = K (+ 1), so the radius above.
* `cpu_executor_float64`: Truestar's CPU executor under TRUESTAR_CPU_ACC=float64, the 0.3.0
  contract (exact products, binary64 accumulation, one rounding at the store):
  r = gamma_n(2**-53) (P_hat + K eta / 2) / (1 - n u) + u |c_hat| + eta / 2.
* `cpu_executor`: the contract in force in the calling process (`TRUESTAR_CPU_ACC`, read at the
  call); name the contract when `c_hat` came from another process.

The radius is evaluated in float64 with a final factor 1 + 2**-49 that covers its own roundings, and
`lo`, `hi` are moved outward by one float64 step. An infinite or NaN `c_hat` entry gets an infinite
or NaN radius, and n u >= 1/2 gets an infinite one. If `c_hat` came from TF32 products or another
precision, the model does not hold and nor does the radius.

```python
import torch
from truestar import gemmbound
a, b = torch.randn(64, 1024), torch.randn(1024, 32)
c = a @ b
enc = gemmbound.enclose_matmul(a, b, c)                 # any_order_float32
exact = a.double() @ b.double()                          # float64, not exact, close enough to look
print(float(enc.radius.max()), bool(enc.contains(exact).all()))
```

Measured (2026-12-05, CPU dev box only), `tests/test_gemmbound.py`, the exact error in rational
arithmetic:

* Gaussian, uniform positive and wide (2**-40 to 1) operands, K = 1, 7, 256 and 1000, with and
  without bias, for a sequential float32 dot and torch's matmul: no entry outside its radius.
* Adversarial rows (every add of the sequential dot rounds up): the error reaches 0.75 to 0.79 of the
  radius at every K from 16 to 262144, so the bound is sharp to that factor.
* Products near 2**-150: the radius holds, and without its K eta / 2 terms the error exceeds it.
* Truestar's CPU executor, a compiled (300 to 6) linear layer with bias: under
  `TRUESTAR_CPU_ACC=float64`, worst ratio 0.90 under `cpu_executor_float64`, whose radius the
  `any_order_float32` one exceeds about 6100 times (median); under the float32 default, inside
  `cpu_executor_float32` (the any order radius), and outside the float64 model's radius on some
  entry, so the float64 model must not be used for the default's bits (both in
  `test_the_cpu_executor_model_bounds_compiled_linear_layers`).

Against the bounds of the slope sweep (`per_call_enclosure` is a tier of `truestar.slopecheck`, swept
to K = 262144 with seed 0 in `results/roundmodel/slopes_long.json`, every row passes):

| comparison, Gaussian operands | K = 64 | 1024 | 8192 | 65536 |
|---|---|---|---|---|
| radius over `opbounds.bound_matmul` worst (float64 \|A\|\|B\|), largest | 1.000004 | 1.00006 | 1.0005 | 1.004 |
| radius over the probable bound (confidence 0.999), median | 1.65 | 5.9 | 15.7 | 42.2 |
| torch's error over the radius, largest | 0.015 | 5e-4 | 4e-5 | 1.7e-6 |

So the per call radius is the worst case bound opbounds states, made rigorous and computed in the
working precision for the price of one GEMM; it is not tighter. Where an error estimate is wanted,
the probable bound and the derived tolerance are smaller by about sqrt(K) and track the measured
errors much closer; where a guarantee is wanted, the radius is the one of the three that holds for
every input under its model (the adversarial rows meet it at 0.79, its slope test fits a top ratio
slope of -0.006 there). Slopes of the sweep: on random operands the error grows like sqrt(K) and the
radius like K (top ratio slopes -0.94 to -1.36); on adversarial rows both grow like K (-0.006); under
`cpu_executor_float64` the u |c_hat| term dominates and the ratio stays near 0.99 at every K; under
the float32 contract (`cpu_executor`) the error grows like sqrt(K) on Gaussian operands (top ratio
slope -1.007, worst ratio 0.138) and like K on adversarial rows (worst 0.793, slope -0.006).

Not done: a TF32 or float16 accumulation model, a blocked FMA model tighter than any order, and
the check on a GPU's own GEMM (owed, OWED_GPU.md).

## Declared ranges

With a declared input box, `roundmodel.enclose` bounds every output of a ReLU network under three
models of its arithmetic:

* `exported`: the arithmetic the rounding model states. Rounding to nearest is monotone, addition
  is monotone in each operand and x * w is monotone in x with the direction of w's sign, so a
  neuron with a sequential sum is a monotone function of each input with a known direction; its
  smallest and largest values over a box are its values at two corners, evaluated with exactly the
  model's roundings. For one layer this is the exact range of the bits that run (a test checks that
  the compiled run attains both ends); through more layers the usual interval looseness enters.
  Order free and exact block sums are refused here (TS1960): their grid follows the block maximum,
  so the result is not monotone in each term.
* `any_order_float32`: what a verifier must assume knowing only float32, any order, products rounded
  or fused: the exact real interval widened by gamma_{K+1}(2**-24) (|b| + sum |x w|) + 2 (K + 1)
  2**-150, then moved inward to float32 values. Exact rational arithmetic.
* `real`: exact real interval arithmetic with no rounding, for context: not sound for any float run.

The exported enclosure always lies inside the any order one, since each corner value is a run of
the network within the any order error of its exact value; so a radius proven under the exported
model is never smaller.

```python
import torch
from truestar import ir, roundmodel
from truestar.compiler import compile_program
from truestar.roundmodel import enclose, evaluate

torch.manual_seed(0)
net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)).eval()
x0 = torch.randn(1, 4)
prog = ir.import_module(net, (x0,))
cp = compile_program(prog, "cpu", "float32")
doc = roundmodel.export_compiled(cp)
params = evaluate.load_tensors(roundmodel.weights_doc(prog))
c = int(cp([x0])[0].argmax())
for mode in ("exported", "any_order_float32"):
    print(mode, enclose.certified_radius(doc, params, x0[0].tolist(), c, mode, eps_max=2.0, steps=20))
```

`certified_radius` returns the largest L infinity radius (by bisection) whose box the enclosure
proves the class for, or -1.0 when even the point itself is not proven. The name follows the
literature; it is a bound of this interval method under the stated model, not a certificate.

Measured (`scripts/roundmodel_radius_study.py`, `results/roundmodel/radius_study.json`): a ReLU MLP
(8, 24, 24, 3) trained on Gaussian clusters, 20 held out samples and 20 edge points (bisection
between two differently classified samples until the compiled run's class flips, median top two
margin 1.2e-6):

| points | proven at radius 0: exported / any order float32 / real | radius, any order over exported | radius, real over exported |
|---|---|---|---|
| 20 samples (median margin 17.9) | 20 / 20 / 20 | 0.99999 (mean; exported larger at all 20) | 1.00000002 |
| 20 edge points | 19 / **0** / 20 | no radius proven under any order | 1.79 (mean over 19) |

At the edge points the generic any order float32 bound cannot even prove the class of the run
itself, while the exported model proves it at 19 of 20 (the twentieth is an exact tie of the two top
logits in the run's bits, where no strict class exists). Real arithmetic "proves" all 20 and claims
radii 1.79 times larger on average: a class the run does not have at the tie, and boxes the run is
not shown to keep. Away from the edges the gain is small (radii about 1e-5 larger), which is what
the error sizes predict: the float32 error terms are around 1e-6 of the logits.

Not tied to `truestar range`: that command takes its box from calibration inputs and bounds values
in a target format to predict overflow, with interval rules over the full IR; the enclosure here
takes a declared box and models the exact roundings of the CPU executor for linear and ReLU layers
only. Sharing the box declaration between them is left for when both cover the same ops.

## Limits

* Not a certification and not a verifier. The enclosures are interval bounds under a stated model;
  their soundness for the run rests on the exported model matching the CPU executor, which is
  checked bit for bit on the inputs given (every `truestar roundmodel` run, and the tests), not
  proven for every input.
* Version 1 exports the CPU executor in float32 only, at static shapes, for linear, matmul (2
  dims), last dim sums, add, sub, mul, neg, reshape and ReLU. GPU programs are not exported: their float32
  contractions follow launch configs this exporter does not read. The exact block and order free
  descriptors are checked against their CPU definitions here and against the GPU kernel only in an
  owed GPU test.
* The model holds for the Truestar version in `producer` and the CPU product contract version in
  `target`; it is not a statement about any other executor or version.
* The any order float32 bound assumes no overflow; a corner evaluation that meets inf minus inf is
  refused.
* Slope tests are evidence over the swept sizes and families, not proofs; a tier is only as tested as
  its families (the order free tier on Gaussian rows has almost no grid error, so the wide and
  adversarial families carry it).
* All timings and measurements: CPU dev box only, not a ranking number.
