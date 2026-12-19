# Bounds a verifier can use

A neural network verifier proves a property for every input in a set, and a sound one also bounds
the float error of the arithmetic that runs. Without a stated rounding model it has to assume the
worst: any summation order and a float32 rounding at every product and add. Truestar's compiled CPU
executor fixes the order and the rounding of every op ([SEMANTICS.md](SEMANTICS.md)), so it can
publish them. This page covers four tools built on that:

* `truestar bounds export`: the per op rounding model of a compiled CPU program as versioned JSON,
  derived from the kernel IR that runs and cross checked against the SEMANTICS.md rule each entry
  names. NumPy re-executes the program from the JSON alone and gets the compiled bits.
* `truestar bounds certify`: interval bound propagation (IBP) of a ReLU network with the exact model
  against the generic float32 model, and a check that the compiled outputs lie inside the intervals.
* `truestar bounds slopes`: slope tests of the bounded tier claims (sweep K, fit the log log slope,
  compare with the claimed exponent).
* `truestar range --declare`: a proof of no overflow for every input in declared ranges, by the
  interval rules `truestar range` already uses.

Every command below runs on the CPU; the numbers were measured on 2026-12-05 (torch 2.15 CPU,
numba 0.68.1, NumPy 2.5.5) with [examples/bounds_mlp.py](../examples/bounds_mlp.py), a ReLU
classifier with 8 inputs, two hidden layers of 32 units and 4 outputs.

## Export the rounding model

```
truestar bounds export examples/bounds_mlp.py -o bounds_mlp.rounding.json
```

```
rounding model of Sequential on cpu (float32) written to bounds_mlp.rounding.json
  schema truestar.rounding_model 1, 3 steps, emulation exact
  rule checks: 5 consistent, 0 differ, 0 not checked
  step 0 linear + relu [SEM-LINEAR-4, SEM-RELU-2]: o0 = maximum(rnd32((sum64[a2](b0[a0, a2] *exact b1[a1, a2]) +64 b2[a1])), 0.0)
  step 1 linear + relu [SEM-LINEAR-4, SEM-RELU-2]: o0 = maximum(rnd32((sum64[a2](b0[a0, a2] *exact b1[a1, a2]) +64 b2[a1])), 0.0)
  step 2 linear [SEM-LINEAR-4]: o0 = rnd32((sum64[a2](b0[a0, a2] *exact b1[a1, a2]) +64 b2[a1]))
  replay from the file (NumPy): 32 of 32 elements bit equal to the compiled run (max 0 ulps)
```

Exit 0 written and replayed; 1 when the replay of an exact model differs from the compiled bits or
a derived entry contradicts its rule (TS2144, a Truestar bug); 2 for a usage error (TS020, TS021,
TS2143). Options: `--dtype float16|bfloat16` (the 16 bit CPU paths), `--policy-invariant` (order
free sums, SEM-OSUM-1), `--no-params` (constants by shape only), `--format agent` (one JSON document
on stdout). The file is 25 KB for this model, weights included. Python:

```python
from truestar.bounds import rounding_model, emulate
doc, cp = rounding_model(model, (x,))         # the dict that was written
ys = emulate(doc, [x.numpy()])                # NumPy only
```

### The document (schema `truestar.rounding_model`, version 1)

Top level: `device` (`cpu`), `dtype`, `rounding_mode` (round to nearest even at every listed point,
no fused multiply add, subnormals kept), `symbols` (the bound sizes), `kernel_contract` (the code
generator and product versions the model was derived from), `slots`, `inputs`, `outputs`, `steps`
and `emulation`: `exact` (the replay gives the compiled bits), `bounded` (a libm function is
involved; the replay is within a stated number of ulps) or `partial` (a step has no model).

* A **slot** is an input (`rounding`: cast to the executor dtype at the call, SEM-GEN-4), a constant
  (`data`: the stored values, base64) or a step value.
* A **kernel step** lists its `ops` (each IR op it covers with its rule ids and a `rule_checks`
  verdict per rule: `consistent`, `differs` with the reason, or `not_checked`), its `buffers`,
  `axes`, the expression `nodes` and its `outputs` (the `formula`, and the `store`: the roundings
  from the computed value to the stored dtype). Each node gives `holds` (the format the value is
  held in), `rounds` (the roundings applied at that node, in order), `math` (`ieee`, `exact`, `libm`
  with `ulps`, or `round_once`) and, for a reduction, `accumulator`, `start`, `order` and `terms`.
* The `summary` of a step lists every reduction, every rounding point with its count, and per
  output the narrowings after the last reduction, the facts the rule checks compare.
* A **layout step** (reshape, permute, expand, select, slice, cat) moves values without rounding.

Read step 0 above as: each term `x[a0, a2] * W[a1, a2]` is the exact float64 product, the terms are
added in index order from +0.0 in float64, the bias is added in float64, the sum is rounded once to
float32, then `max(., 0)`. That is SEM-LINEAR-4 and SEM-RELU-2, derived from the kernel IR, not
copied from the table: tests/test_bounds_export.py sets the accumulator of a 256 term linear layer
to float32 in the JSON and the replay then gives other bits on inputs from 1e-4 to 1e4.

### Measured replay

tests/test_bounds_export.py replays from the JSON text alone and compares bits with the compiled
program:

| program | float32 | float16 | bfloat16 |
|---|---|---|---|
| MLP 8, 16, 16, 4 (inputs scaled by 1, 1e3, 1e-3) | bit equal | bit equal | bit equal |
| two conv2d with ReLU, flatten, linear | bit equal | bit equal | bit equal |
| native function, symbolic batch (B = 5 and 9) | bit equal | | |
| softmax and layer norm with `--policy-invariant` (order free sums) | bit equal | | |
| `tanh` | within 2 ulps (`bounded`) | | |

The conv steps are three nested float64 sums (channel, kernel row, kernel column), checked against
SEM-CONV2D-5. A 16 bit output is rounded to float32 at the store and then to its format (the
double rounding the 16 bit CPU paths do), and the replay follows it.

## Certify a ReLU network

```
truestar bounds certify examples/bounds_mlp.py
```

Each row of `get_inputs()` is a centre. For a radius eps the input box is every float32 within eps
of the centre (L infinity). Per layer `y = round(W x + b)` with K inputs:

* **exact** (read from the export): the kernel's float64 sum `S` is within `gamma_(K+1)(2^-53)
  (|W| |x| + |b|)` of the real value, and the stored value is `rnd32(S)`. Round to nearest is
  monotone, so the interval's ends are rounded with the same `rnd32`: the float32 rounding is taken
  exactly, not as an error term.
* **generic**: any order, a float32 rounding at every product and add, an error of
  `gamma_(K+1)(2^-24) (|W| |x| + |b|)`.

Both evaluate their bounds in float64 with that evaluation's own error added and the ends moved
outward, so both are sound for every input in the box. Measured (8 centres):

| eps | mean output width, exact | mean output width, generic | generic / exact |
|---|---|---|---|
| 0 | 0 | 5.45e-4 | |
| 1e-4 | 0.0330204 | 0.033566 | 1.0165 |
| 1e-3 | 0.329628 | 0.330175 | 1.0017 |
| 1e-2 | 3.2933 | 3.29386 | 1.0002 |

At eps 0 the exact interval is a single float32 value for 100% of the outputs (the compiled value);
the generic one is 5.45e-4 wide. The rounding term is a fixed width, so its share falls as eps grows.
The largest certified radius per centre is larger with the exact model by 1.2e-5 to 3.9e-4 of the
radius. Near a decision boundary the fixed width decides: on the segment from centre 0 to centre 1,
at a fraction d of the segment before the predicted class changes,

| d | radius, exact | radius, generic |
|---|---|---|
| 1e-3 | 1.007e-4 | 9.903e-5 |
| 1e-4 | 1.012e-5 | 8.390e-6 |
| 1e-5 | 1.046e-6 | 0 (not certified) |
| 1e-6 | 1.301e-7 | 0 (not certified) |
| 1e-7 | 4.999e-8 | 0 (not certified) |

The soundness check runs the compiled program on every corner of every box (2^8 per box) plus 256
random points per box: 65556 outputs, 0 outside the exact intervals (and 0 outside the generic
ones); 4.1 s in total. Exit 0 when none is outside, 1 when one is (TS2145, a Truestar bug), 2 for a
network that is not a float32 chain of Linear and ReLU layers (TS2146). `--eps`, `--samples` and
`--json-out FILE` set the radii, the random points and a JSON copy.

## Slope tests

A bound claimed to grow like K^p can pass every run at the tested sizes and fail beyond them. The
slope test sweeps K, keeps the largest normalized error of a few trials per K, fits the least
squares slope of log2(error) on log2(K) and requires it to be at most p + 0.15; when the claim states
a bound it also requires the error to be below it at every K. Two input families: random terms, and
adversarial terms built so that every add of the running sum rounds the same way (the case that
defeats a square root bound).

```
truestar bounds slopes
```

K from 2^4 to 2^16 (to 2^12 for the tolerance claim), 6 trials, 5.9 s:

| claim | where it is stated | claimed | random | adversarial |
|---|---|---|---|---|
| float64 index order sum | SEM-SUM-3, SEM-MATMUL-4 | 1 | 0.499 | 1.018 |
| compiled CPU dot output, in float32 ulps | SEM-MATMUL-4 | 0 | -0.006 (max 0.492) | 0.003 (max 0.5) |
| order free sum, grid error | SEM-OSUM-1 | 1 | 0.474 | 1.006 |
| opbounds worst case, `gamma_n u sum|x|` | TOLERANCE.md | 1 | 0.507 | 1.021 |
| opbounds probable bound | TOLERANCE.md | 0.5 | 0.507 | **1.021**, over the bound at K = 1024 to 65536 |
| derived sum tolerance, error over sigma (judged at 8) | TOLERANCE.md | 0 | 0.015 (max 1.78) | **0.545**, 56.9 sigma at K = 4096 |
| round once exp, log, tanh, erf, sigmoid, rsqrt over the argument scale | ROUND_ONCE.md | 0 | -0.042 to 0.018 | -0.042 to 0.017 |

The round once sequences stay at 1.41 to 3.55 times 2^-53 at every scale (the claim is 9.6). Exit 1
with TS2147 for each slope over its claim. Python: `truestar.bounds.slope.slope_test(claim)` for one
claim, `claims()` for the list, `run_all()` for all.

### Findings

* The probable bound assumes independent, mean zero rounding errors. On the adversarial terms the
  error grows like K, as the assumption allows. This is a stated premise, not a bug: use the worst
  case bound when the inputs can be chosen.
* **Open problem.** `truestar.tolerance` takes its probabilistic tier where `_independent`
  and the repeat share say the step errors are independent. The adversarial terms (distinct values
  in [1, 2) whose spread is above one ulp of the running sum) pass both tests, and the error grows to
  56.9 sigma at K = 4096. As a consequence `truestar.close_report(lambda v: v.sum(), (x,), out)`
  reports a correct sequential float32 sum of 4096 such terms as not close (over the bound by 1.2x,
  2.7x and 5.6x at K = 256, 1024 and 4096). The independence test looks at the spread of the terms,
  not at the discarded bits of each add. tests/test_bounds_slope.py holds a strict xfail for it.

## Declared input ranges

`truestar range` measures peaks on calibration inputs. With `--declare`, it proves instead that no
float value leaves the target's range for every input in a declared box:

```
truestar range examples/bounds_mlp.py --target fp16 --declare examples/bounds_mlp.ranges.json
```

```
fp16: proved: all 5 float values stay within +-65504 for every input in the declared box (smallest margin 1.32 bits)
scope: every input in the declared box [[-100.0, 100.0]] at the shapes of the given inputs; ...
```

The declaration (`schema` `truestar.input_ranges`, `version` 1) gives `min` and `max` per input,
by `index` or by `name`:

```json
{"schema": "truestar.input_ranges", "version": 1,
 "inputs": [{"index": 0, "min": -100.0, "max": 100.0}]}
```

Python: `truestar.rangecheck.declared.prove_no_overflow(model, inputs, declare((-100, 100)),
target="fp16")`. The proof runs the interval rules of `rangecheck/interval.py` (the propagation the
static bounds of `truestar range` use) from the declared box, widens each op's interval by the
rounding the target can add (one unit roundoff of the format, plus `gamma_n` of float32 for an op
that sums n terms, plus 8 float32 unit roundoffs for a transcendental function) and, for a target
that runs composite ops decomposed (`webgpu-f16`), checks their intermediates too. Measured:

| model, target, declared range | result |
|---|---|
| bounds_mlp, fp16, [-100, 100] | proved, smallest margin 1.32 bits |
| bounds_mlp, fp16, [-1000, 1000] | TS2140 at linear (module 4, linear.py:134), bound 2.623e5, 2.00 bits over |
| range_model, fp16, [-1, 1] | TS2140 at add (module blocks.8, range_model.py:33), 0.10 bits over |
| layer norm, webgpu-f16, [-1000, 1000] | TS2140 at the (x - mean)^2 inside layer_norm |
| `1 / x`, fp16, [-1, 2] | TS2140 at reciprocal: the divisor's range holds 0 |
| `remainder(x, 0.7)`, fp16, [-1, 1] | TS2141: remainder has no interval rule, the values from it are not proved |

Exit 0 proved, 1 refused (TS2140, TS2141), 2 for an invalid declaration (TS2142: another schema, a
float input without a range, min above max, a non finite end).

**Proof scope**, stated in every result: every input in the declared box at the shapes of
`get_inputs()`; the weights as stored; each op's result within the op model above of its exact
value. Not covered: inputs outside the box, other shapes, NaN from invalid operations (0/0, the log
of a negative number), and a runtime whose kernels break the op model (a float16 accumulator).

## Limits

* The model states the CPU executor's float64 contraction contract (`TRUESTAR_CPU_ACC=float64`: exact
  products added to a float64 accumulator, rounded once at the store), the 0.3.0 one that the exact
  intervals of `certify` and the slope claims are written for. `rounding_model`, `truestar bounds` and
  the slope test's compiled dot compile and run under it (`truestar.bounds.rounding.float64_contract`);
  a program compiled under the float32 contract (the default since 0.3.1, one float32 fused multiply
  add per product) is refused with TS2143. Stating the float32 contract (an fma32 per term, its
  panel weight layouts, the matching intervals and slope tier) is not done yet.
* The rounding model is exported for the compiled CPU executor. The Triton kernels, the 16 bit GPU
  paths and the bits across GPU vendors are not exported yet (TS2143); they need measurements on
  GPU hosts that have not been made.
* Steps the compiled executor runs outside the kernel IR (library calls, gathers with data
  dependent indices) are marked `unsupported` and make the model `partial`.
* A libm transcendental is `bounded`, not exact: the model states its ulps, the replay with NumPy
  differs by up to that many (2 ulps measured for `tanh`, the test allows 4). The round once mode (ROUND_ONCE.md) is listed as
  such.
* `certify` handles chains of Linear and ReLU layers in float32. Other networks get the exported
  model for a verifier of their own.
* The slope fit allows 0.15 over the claimed exponent; a slope test samples inputs, so it can
  disprove a claim, not prove it.
* The declared range proof inherits the interval rules of `truestar range`, which bound each op on
  its own: correlated values (x - x) give loose bounds, so a refused range can still be safe. A
  refusal names the op and its bound, never claims an input that overflows; the proved results stand.
