# Checksums and tripwires on every call

Written 2026-12-07. Code: `src/truestar/kernel/checksums.py`. Tests: `tests/test_checksums.py`
(CPU), `tests/test_checksums_gpu.py` (GPU, owed: [OWED_GPU.md](../OWED_GPU.md)). Plan 0.4 insert
11b.

Opt in: `TRUESTAR_CHECKSUMS=gemm|tripwires|all` (default `off`). With the switch off nothing here
runs and every kernel, launch and output bit is that of the base commit.

Truestar checks each kernel once per process against a float64 reference (the first call check,
[VERIFY.md](VERIFY.md)). Later calls run the same verified binary, so a wrong result on a later call
can only come from a fault: a flipped bit in memory or a register, a defective unit, a race. This
page adds a cheap check of every later call that catches large faults of that kind. Each check has
a tolerance **derived** from a stated arithmetic premise, so under the premise a correct kernel can
never breach it, whatever its inputs, and a breach is a refusal (TS2310 to TS2312), not a warning.
No tolerance here was fitted to data.

| check | what it reads | breach |
|---|---|---|
| GEMM checksum (`gemm`) | A, B, C (and an added bias or residual) | TS2310 |
| softmax tripwire (`tripwires`) | the output rows | TS2311 |
| layer norm tripwire (`tripwires`) | the input and output rows, the weight and bias | TS2312 |

`all` runs both. The checks read inputs and outputs and never write them, so they cannot change a
bit they check (`test_kernel_layer_runs_the_checks_and_changes_no_bit`).

## 1. The premise P

Every judged kernel output was computed with:

* **sums and products**: products exact or rounded once; each addition, in any order, split, tree,
  binned or order free form (SEM-OSUM-1), fused or not, loses at most `U_ACC = 2^-23` relative.
  Round to nearest in float32 loses `2^-24`; a truncating adder with a 24 bit significand loses
  `2^-23`; a float64 or exact sum loses less. A float32 product below the normal range adds at most
  `2^-149` absolute.
* **division**: within `4 U_ACC` relative (a true division, or a multiply by a computed reciprocal
  of up to 2 ulps each).
* **rsqrt**: within `2^-19` relative (16 float32 ulps). SEMANTICS.md states 4 ulps for the CPU
  executor's float32 `rsqrt` and float64 for its layer norm; GPU single precision reciprocal square
  roots are within 2 ulps.
* **exp in a softmax**: the numerator and the sum read `exp` of the same computed argument; if they
  evaluate it separately, within `2^-19` of each other's exact value (plus `2^-148` absolute below
  the normal range). The accuracy of `exp` itself does not enter.
* **the store**: rounds to nearest to the output dtype, `u_out` = `2^-24` (float32), `2^-11`
  (float16), `2^-8` (bfloat16), and `eta_out` below the normal range.
* TF32 operands add their own rounding (`2^-10` each, truncation allowed) when the kernel was
  compiled with `allow_tf32`.

`gamma_n(u) = n u / (1 - n u)` bounds n roundings of unit u. Every bound is evaluated in float64 with
the check's own rounding errors added (`gamma_n(2^-53)` terms, each bound's computed value divided
by `1 - gamma` and the coefficients rounded up), so the comparison itself cannot produce a false
breach.

## 2. GEMM checksums

For `C = A B (+ R)` with A `(M, K)`, B `(K, N)` and R a bias row or a residual (0 without), P gives
per element, with `K' = K` (`K + 1` with an addend) and `g = gamma_(K'+1)(U_ACC)`:

```
|C_ij - s_ij| <= g (|A||B| + |R|)_ij + u_out |C_ij| + K' 2^-149 + eta_out,     s = A B + R exact
```

Sum over a row and use `sum_j (A B)_ij = (A (B e))_i`:

```
|sum_j C_ij - (A (B e))_i - (R e)_i| <= g P_i + u_out Q_i + N (K' 2^-149 + eta_out)
P = |A| (|B| e) + |R| e,      Q = |C| e
```

One extra product with a vector (`|B| e`, then `|A|` times it) gives P; the row's own sums are O(MK +
KN + MN), against O(MKN) for the GEMM. The float64 evaluation of `B e`, `A (B e)` and the row sum adds
at most `gamma_(N+K'+4)(2^-53) P + gamma_(N+1)(2^-53) Q`. The tolerance is

```
tau_i = [ (g + gp) / (1 - gp) P^_i + (u_out + gq) / (1 - gq) Q^_i + c0 ] (1 + 8 2^-53),
gp = gamma_(N+K'+4)(2^-53), gq = gamma_(N+1)(2^-53)
```

with `P^`, `Q^` the computed values (a sum of non negative terms is at least `1 - gamma` of its
computed value's true sum) and the coefficients rounded up. A breach is `|sum_j C_ij - rho_i| >
tau_i`. Column sums are the same with `(e^T A) B` and M for N; they run after a row breach, so that
one breached row and one breached column name the faulty element (`located`).

Non finite values: a row whose operands hold a NaN or an infinity is not judged (counted). A non
finite C element in a judged row is a breach exactly when the row's partial sums cannot reach the
overflow threshold (`(1 + g) P_i` below the output's largest value), since then no correct GEMM can
overflow there; otherwise the row is not judged. A real overflow (operands near 3e37) passes.

Kernels checked: a one output kernel whose expression is `sum_k a b` with plain axes
(`kernel/projcheck.gemm_form`, column panel weights included), or that plus one load over some of
its output axes, in either order and after a `round32` of the sum: a bias over the n axes or a
residual over all of them (`biased_gemm_form`).

### Soundness and tightness (tests/test_checksums.py)

* Five emulated kernels: sequential float32 with one rounding per fused multiply add, the same with
  every add **truncated** (the edge of P), products rounded then a pairwise tree, a 4 way split of K
  added in reverse, and torch's CPU GEMM. Inputs: normal, 40 binades of scale with mixed signs, a
  drift case where every truncated add loses almost a full unit the same way, large cancelling
  terms, and products below the normal range. Stores to float32, float16 and bfloat16, with and
  without a bias. No breach in any of them; on the drift case the ratio of difference to tolerance
  passes 0.3, so the `2^-23` per add bound is within about 2x of an error a real truncating kernel
  makes: the tolerance is not padding.
* `test_gemm_tolerance_is_the_derived_one`: an element moved so its row sum lands 2% past the
  tolerance breaches and is located; 2% inside, it does not.

### What it catches (CPU, measured 2026-12-07, a dev measurement)

A flip is caught when it moves an element by more than its row's tolerance, about `K 2^-23` times
the row's `|A||B|` sum. 64 x 1024 x 64 float32 GEMM of normal operands, 40 random elements per bit
(`test_gemm_detection_rate_by_mantissa_bit`):

| bit flipped | 30 to 23 (exponent) | 22 | 20 | 18 and below |
|---|---|---|---|---|
| caught | every flip that moves the element by more than 1e-3 of its row's absolute sum (`test_gemm_checksum_catches_exponent_bit_flips`, 32 x 256 x 24) | 62.5% | 2.5% | 0% |

This is the nature of a rigorous worst case bound: it is far above the typical rounding error, so it
sees exponent and high mantissa corruption, not ulp drift. A tighter statistical threshold would
make a breach mean "suspect", not "wrong"; it is not offered here.

## 3. Softmax tripwire

For a row of n terms, let `e_j` be the computed exponentials (of `s_j - max s`, any accuracy) and `S`
their computed sum. Non negative terms in any order: `S = (1 + t) sum_j e_j`, `|t| <= gamma =
gamma_(n+1)(U_ACC)`. The numerator reads `e'_j = e_j`, or another evaluation within `(1 +- x) / (1 -+
x)` of it plus `2^-148` (x = `2^-19`), and the quotient is within `1 +- 4 U_ACC`. So the computed
`q_j` sum to `1 / (1 + t)` times those factors, and the exponent's own error cancels. With the store:

```
lo = ((1 - 4u) ((1 - x)/(1 + x) / (1 + gamma) - a) - n eta_out) / (1 + u_out)
hi = ((1 + 4u) ((1 + x)/(1 - x) / (1 - gamma) + a) + n eta_out) / (1 - u_out),   a = n 2^-148 / (1 - x)
```

and every element is at most `top` (the same with `n eta_out` replaced by `eta_out`, since `e_j <=
S / (1 - gamma)`). The tripwire judges a row by:

* a NaN only in a whole row: a NaN, +inf or only -inf in the input makes the common sum NaN, so
  every element is NaN (such a row is not judged further); a NaN in a row that is not all NaN is a
  breach;
* otherwise every element finite, with a clear sign bit (no softmax gives -0.0 or a negative value),
  at most `top`, and the float64 row sum within `[lo, hi]` widened by its own `gamma_n(2^-53)`.

It reads the output only, so it also runs when the kernel wrote over its input. For n = 256, `hi - 1`
and `1 - lo` are below `2e-4`. Tested at the premise's edge (exp off by `0.999 x` either way,
division off by `0.999 4u` either way, a truncating sum) on rows of width 1 to 1000 with masks,
constant rows and scores spread over 30 standard deviations, stored in float32, float16 and
bfloat16: no breach. A row sum moved just past `hi` or below `lo` breaches; just inside, it does not.

Kernels checked: `exp(s - max_r s) / sum_r exp(s - max_r s)` along one output axis (`softmax_form`,
any `s`, so a temperature or a fused producer is fine). Softmax inside a fused attention kernel is not
a separate output and is not checked.

## 4. Layer norm tripwire

A layer norm row is short (its width), so the tripwire recomputes it in float64 from the input and
judges every element, which implies the mean 0 and variance 1 invariants. With A = mean `|x|`,
`mu` and `sigma^2` the exact mean and biased variance, P gives:

1. the computed mean: `|mu^ - mu| <= e_mu = gamma_(n+1)(u) A`;
2. the computed variance: `v^` in `[(1 - gamma_(n+4)) sigma^2, (1 + gamma_(n+4)) (sigma^2 + e_mu^2)]`
   (centred terms rounded once, squared once, summed, divided);
3. the computed `r^ = rsqrt(fl(v^ + eps))` in `[r^_lo, r^_hi]` with the `2^-19` rsqrt bound and one
   rounding of the add;
4. `z_j = fl(fl(x_j - mu^) r^)` against `t_j = (x_j - mu) / sqrt(sigma^2 + eps)`:
   `|z_j - t_j| <= |x_j - mu| rho + e_mu r^_hi (1 + u)^2` with `rho` the largest gap between
   `r^ (1 +- u)^2` and the true `r` over their intervals;
5. the affine `y_j = fl_out(fl(fl(z_j w_j) + b_j))`: at most `(2u + u^2) |w_j| |z_j| + u |b_j| +
   u_out |y_j| + eta_out` more.

The checker's own float64 mean, variance and recomputation `y^_j = (x_j - mu64) / sqrt(s2 + eps) w_j +
b_j` have their error bounds added the same way (with the true `sigma^2` in an interval around the
computed one), and the sum of all terms is multiplied by `1 + 2 gamma_(n+16)(2^-53)`. A breach is
`|y_j - y^_j|` above that bound, or a non finite `y_j` in a row whose input is finite (rows with a
non finite input are not judged).

Tested at the premise's edge (float32 step by step, sums forward or reversed and rounding to nearest
or truncating, rsqrt off by `0.999 2^-19` either way, with and without weight and bias, eps `1e-5`
and `1e-12`) on rows with a large offset and a tiny spread (1e4 plus 1e-3 noise, the cancelling
case), constant rows, spreads below `sqrt(eps)` and spreads of 1e5, stored in float32, float16 and
bfloat16: no breach. A flip of bit 21 to 30 of a float32 output element is caught in at least 60 of
64 draws (the rest move the element by less than 1e-4).

Kernels checked: `(x - mean) * rsqrt(var + eps) [* w] [+ b]` over the last axis where x is a plain
load of an input buffer (`layer_norm_form`). A layer norm whose input is fused from a producer
(`round32(tanh(...))`, a residual add) has no stored input to recompute from and is not checked.

## 5. In the kernel layer

With the switch on, a call of a verified kernel leaves the bound launch path (`_call_env`'s third
field, as `TRUESTAR_VERIFY_SAMPLE` does) and `CompiledKernel.__call__` / `call_into` run
`checksums.check_call` on every call its float64 check did not judge on that call (later calls, and
calls of a launch an equal kernel already verified). A launch that wrote over one of its inputs runs
the softmax tripwire only. A breach raises from the program call. `graphed()` refuses the switch
(TS800) and a CUDA graph capture raises TS2313: a replay would run no check.

`checksums.total()` counts per kind the calls checked, breaches, seconds and the largest ratio of
difference to tolerance; `checksums.coverage(cp)` lists a compiled program's kernels by what is
checked, and names the contractions that are not.

### Coverage (CPU executor, measured 2026-12-07)

The tiny Llama of scripts/bench_train_llama.py (`--preset tiny`, 2 layers):

| program | GEMM (plain) | GEMM plus bias or residual | softmax | contractions not checked |
|---|---|---|---|---|
| forward | 9 | 3 | 2 | 5: the two attention score kernels, the two SwiGLU kernels (an activation on two sums), the final norm fused with the last residual GEMM |
| AdamW training step | 44 | 0 | 2 | 2: the two attention score kernels |

### Cost (CPU, a dev measurement, not quotable)

`--preset small` forward on the PC's CPU, median of 9 calls each: 9.1 ms with the switch off, 22.4 ms
with `all` (6 GEMM checks of 0.62 ms each and 2 softmax checks per call; the rest is the slower
launch path a checked call takes). The check of a GEMM is O(MK + KN + MN) against the GEMM's O(MKN),
so its share falls as the GEMMs grow.

### Cost (GPU; dev measurements except the row marked QUOTABLE)

tests/test_checksums_gpu.py `test_cost_measurement`: one forward call of its toy model (layer norm, a GEMM with
bias, tanh, a GEMM, softmax) at batch 4096, median of 20 interleaved calls per mode. Overhead
is the time with `all` over the time with the switch off, minus 1.

| GPU (date, runs) | off, ms | all, ms | overhead |
|---|---|---|---|
| L40S at 1500 MHz (2026-12-07, 1 run) | 0.402 | 3.224 | 7.0 |
| A10G at 1710 MHz (2026-12-07, 1 run) | 0.398 | 5.278 | 12.3 |
| RTX 5070 Ti at 2392 MHz (2026-12-07, 3 runs, median) | 0.334 | 3.517 | 9.5 (9.4 to 10.6) |
| L40S at 1500 MHz (2026-12-16, 1 run, the test) | 0.322 | 3.364 | 9.5 |
| L40S at 1500 MHz (2026-12-16, `scripts/bench_check_cost.py` through `bench_run.py`, benchspec QUOTABLE, 5 rounds of 20, outputs bit equal to unchecked) | 0.300 | 3.383 | 10.3 |

The last row is the gate script's file, [data/owed07/check_cost_l40s.json](data/owed07/check_cost_l40s.json).

The checks' arithmetic is O(MK + KN + MN), but at this size each check also costs its own launches
and a host read of its verdict per checked kernel; how the overhead splits between those parts is
not measured. The cost is owed on a real model ([OWED_GPU.md](../OWED_GPU.md), "Checksums and tripwires").

## 6. What is not claimed

* The checks are run after the kernel, not fused into its epilogue: a fused form would need a second
  generated kernel per GEMM (a kernel set change, plan insert 10b's gate) to save one read of C.
* Large faults only: exponent and high mantissa bits (section 2's table). A fault below the derived
  tolerance passes; the live twin check ([LIVE.md](LIVE.md)) sees every bit.
* No statistical (tighter, "suspect") threshold: every breach here is a proof under P.
* P is a premise about the arithmetic of the kernels, stated above; a kernel that breaks it (a
  narrower accumulator, an exp in the numerator far from the one in the sum) can breach while
  correct. The first call check judges every kernel against float64 before any of this runs.
* Not measured yet: the GPU cost on a real model and a GPU fault drill (owed).
