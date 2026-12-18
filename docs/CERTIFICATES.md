# Error certificates of the verifier's bound constants

The checker's verdicts rest on a few derived error bounds: the accumulation allowance of a 16 bit
sum (`ACC_MARGIN`, `ACC_ULP`), the GEMM enclosure radius, the worst case operator bounds, the unit
roundoff tables, the exp term of the term bound, the interval rules of the magnitude rescue. Each
has a certificate in `proofs/certs/` (the wheel ships the same files as `truestar/certs/data`): a proof of the bound under a stated rounding model, written as
a list of elementary steps, which a small checker of ours (`src/truestar/certs/`) verifies with exact
rational arithmetic and then compares with the bound the running code uses. The idea is the one of
interval and rounding error provers such as Gappa: the proof is data, the checker is short, and the
lemmas it trusts are few and tested on their own. No code or names are taken from such tools.

```
truestar certs check                 # every certificate, exit 0 when all check
truestar certs check --id ts_exp     # one
truestar certs check --format agent  # one JSON document (docs/AGENT_INTERFACE.md, Error certificates)
```

`tests/test_certs.py` runs the whole set in the CPU suite, and `.github/workflows/ci.yml` runs
`truestar certs check` against the installed wheel. A change that lowers a certified constant (or
makes a formula smaller) fails both: TS222.

## What a certificate holds

A JSON file, schema `truestar.errcert` version 1:

* `claim`, `assumptions`, `basis`: the statement in words, the rounding model it assumes, the sources
  of the lemmas (the Lean theorems of docs/PROOFS.md where one applies).
* `grid`: the parameters the claim is checked at (K, a dtype case, a bias flag), as lists, integer
  ranges, powers of two, geometric runs (`geom`: points per octave) or unions of these. The claim is
  checked at every grid point, not between them.
* `cases`, `let`, `code`: per case values, derived values (exact expressions: `gamma(n, u)`, `pow2(k)`,
  `+ - * /`, integer powers, `min`, `max`, comparisons), constants read from the code.
* `model`: the computation. `exact` values; `round` (one rounding to `p` bits, to nearest or toward
  zero, or with a stated `unit`, optionally an absolute `eta` below the normal range); `sum_rounded`
  (a sum whose terms each pass through at most `n` roundings of unit `u`, any order, optionally
  nonnegative terms); `add`, `sub`, `mul` of named values (exact); `const` (a code float taken at its
  exact value, `ln2`, `log2e`, or an expression); `exp2`; `approx` (a value only a hypothesis bounds).
* `scales`: the nonnegative sizes bounds are written in (S = sum of |terms|, R = |ref|, X = |x|).
* `hypotheses` and `steps`: facts `["dist", a, b]` (`|a - b| <= bound`), `["abs", a]`,
  `["rel", a, b]` (`|a / b - 1| <= bound`), `["le", X]`, each with a bound: a polynomial over the
  scales with nonnegative coefficients, written as exact expressions. Hypotheses are trusted (a
  scale's definition, the rescue's premise, a vendor bound): each must say `why`, and one that states
  the conclusion itself is refused (TS221); a reviewer reads them with the assumptions.
* `conclusion`: the fact the proof ends with, the link to the code (`truestar.certs.links`), and how
  to compare (`dominate`: coefficient by coefficient; `max2`: the code allows `max(F1, F2)` and the
  checker finds `lam` in [0, 1] with the proof at most `lam F1 + (1 - lam) F2`).

## What the checker does

For every grid point it evaluates every expression exactly (`fractions.Fraction`; a decimal literal is
its decimal value, a code float its binary value), applies each step's rule to the facts the step
names, checks the rule's side conditions (`n u < 1`, `ln 2 Dmax <= 1`, matching names), and refuses a
step whose claimed bound is below what the rule gives (TS221). Because every coefficient is
nonnegative and every scale is at least zero, bounds are compared coefficient by coefficient and the
scales never need values. The link then builds the code's bound at that grid point by calling the
code (for the 16 bit rule it builds the IR kernel, calls `tolerance`, `_accumulation_ratio` and
`_own_sum_scale`, and evaluates the IR expression the code returns over Fractions) and the proof must
be at most it, after the float64 evaluation slack the code is responsible for (TS222).

The rules (`checker.RULES`), each a few lines:

| rule | lemma |
|---|---|
| `round` | `|fl(x) - x| <= u |x| (+ eta)`, u = 2^-p nearest, 2^(1-p) toward zero |
| `round_result` | `|fl(x) - x| <= u |fl(x)| (+ eta)` |
| `sum_any_order` | `|s_hat - s| <= gamma_n(u) S + (1 + gamma_n) count eta`, any order or tree (Lean T4 `tree_bound`, `pow_sub_one_le_gamma`) |
| `nonneg_lower` | a computed sum of nonnegative terms: `S <= (V + count eta) / (1 - n u)` |
| `triangle`, `abs_from`, `abs_add`, `abs_mul`, `abs_diff` | the triangle inequality and its forms |
| `add_dist`, `mul_dist` | `|(x + y) - (x2 + y2)|`, `|x y - x2 y2| <= |x2| d_y + |y2| d_x + d_x d_y` |
| `identity` | two exact definitions are the same polynomial in the model's atoms |
| `const` | distances and sizes of constants from exact enclosures (`ln 2` from its series with remainder) |
| `substitute` | replace one factor of a scale by an upper bound |
| `exp2_rel` | `|2^x / 2^y - 1| <= ln2 D (1 + ln2 Dmax)` from `e^t - 1 <= t + t^2` on [0, 1] |
| `rel_compose` | `r1 + r2 + r1 r2` |
| `rel_invert` | `|b / a - 1| <= r / (1 - r)` from `|a / b - 1| <= r < 1` |
| `rel_dist` | `|a - b| <= r G` from `|a / b - 1| <= r` and `|b| <= G` |

`tests/test_certs.py` checks the lemmas by brute force with exact rounding: `round` at every
midpoint and quarter point of formats with 2 to 8 bits (and that nearest rounding reaches `u` within
`1 + u`), `sum_any_order` on random terms, orders and trees in 5 and 8 bit formats, nearest and toward
zero (toward zero all positive sums reach more than a fifth of the bound), `nonneg_lower`, the sum
with underflowing products, `mul_dist`, `rel_invert` and `rel_dist` on 4000 random rationals, the exp inequality, every normal value of float16, bfloat16,
e4m3 (against torch) and E2M1, and the `_ts_exp` argument with every float32 operation rounded exactly
over 3006 arguments. It also plants wrong certificates (a step claiming less than its rule, a
conclusion below the proof, a failed side condition, a fact about the wrong value, a missing fact, a
chain that does not meet, an unknown rule, a code expression in a bound) and code changes
(`ACC_MARGIN` 1, `ACC_ULP` 2^-24, `SAFETY` 1, gemm constants of K - 1, `_LOG2E_REL` 0, a bfloat16 unit
of 2^-9, the magnitude rules halved, a removed constant, a pair constant lowered to its derived bound,
a derived bound raised to the constant, a pair source whose derivation was not rerun, a source that
charges another constant): each is refused.

## The certificates

| file | code bound | grid | points |
|---|---|---|---|
| acc16_sum_float16 | kernel/verify.py `ACC_MARGIN`, `ACC_ULP`, `_own_sum_scale` (05-37), float16 kernels | 4 dtype cases, K 1 to 62201 | 8508 |
| acc16_sum_bfloat16 | the same, bfloat16 kernels | 4 cases, K 1 to 565204 | 8712 |
| gemm_any_order | gemmbound `constants` (c1, c0) and `SAFETY`, any_order_float32 | K 1 to 8388606, bias | 1248 |
| gemm_cpu_f64 | the same, cpu_executor_float64 | K 1 to 8388606, bias | 1248 |
| opbounds_matmul | opbounds `bound_matmul` worst case (`worst_terms`) | 5 accumulators x 4 outputs, n 1 to 2^24, bias | 14560 |
| opbounds_sum | opbounds `bound_sum` worst case | 20 cases, n 1 to 2^24 | 7280 |
| opbounds_mean | opbounds `bound_sum(mean=True)` worst case | 20 cases, n 1 to 2^24 | 7280 |
| unit_roundoff | opbounds, errbudget, reference.U16 and verify._U unit roundoffs | 14 entries | 14 |
| ts_exp | kernel/verify.py exp term: `2 TRANSCENDENTAL_ULPS _U` and `(_U + _LOG2E_REL) |x|`, for `_ts_exp` (CODEGEN 22) | abs x <= 104 | 1 |
| ibp_sum | bounds/verifier.py `sum_error_coeffs` (`propagate`), exact and generic models | K 1 to 4194304 | 2 x 375 |
| magnitude_mul, magnitude_add, magnitude_sub | kernel/verify.py `_magnitude_of` rules of the K-04 rescue | 4 tolerances x 3 deviations | 12 each |
| ro_pairs | kernel/roundonce.py `_ro_sure(h, l, B)` of the round once float32 pairs: B = min(`FAST_BOUND`, `DERIVED_CERT`) covers the derived bound D of `pairbound.RECORDED` and the test's own rounding (row 04-01) | exp, log, erf, tanh, rsqrt, sigmoid | 6 |

The whole set checks in about 15 s on one CPU core.

### What the certificates found

* **opbounds worst case** (fixed 2026-12-09): `bound_matmul` and `bound_sum` added the output rounding
  as `u_out |y|`, but the store rounds the computed value, whose size is up to `|y| + gamma_n S`; the
  second order `u_out gamma_n S` was missing, so the "worst case any correct implementation stays
  inside" was below its own proof (a bfloat16 output of a float32 sum of 1000 terms: by `2^-8`
  relative of the gamma term). `opbounds.worst_terms` now gives `gamma (1 + u_out) S + u_out |y|` (and for
  a mean `u (1 + u_out) + u_out` on `|y|`, which also covers the rounding of the division: `gamma_n >=
  gamma_(n-1) (1 + u)`). The probable bound is unchanged.
* **Generic interval model of `truestar bounds certify`** (fixed 2026-12-09): the generic model
  (float32 products and adds in any order) had no term for products below the float32 normal range.
  Four products of 0.625 2^-149 (x = 0.625 2^-100, W = 2^-49) each round to 2^-149 and sum to 4 2^-149,
  outside the generic interval [2, 3] 2^-149 the code gave. `sum_error_coeffs` now adds
  `(1 + gamma_{K+1}) K 2^-150`; the exact model needs no such term (float32 products are exact in
  float64).
* **The 16 bit rule has a K ceiling.** The allowance is `tol max(|ref|, min(2 max(acc, K 2^-23) / tol, 1) S)`.
  While the factor is below 1 the certificate holds (the output's own rounding takes part `lam >= u_out /
  tol` of the `|ref|` side, the accumulation `gamma_(K-1)(2^-23)` the rest). Once `2 K 2^-23` passes
  `tol` the factor clips at 1 and the allowance is `tol S`, which is not a worst case bound: the
  certificate holds up to K = 62201 for float16 kernels and K = 565204 for bfloat16 kernels and not
  beyond (truncating float32 sums of more terms can in the worst case exceed the allowance). The
  grid stops there; the docstring's "worst case" applies up to those K.
* The exp coefficient `_U + _LOG2E_REL` (1.22 u) has room for `_ts_exp`: its argument error is at most
  1.4426953 u |x| in ex2 units, 1.0002 u |x| on exp, so the `_LOG2E_REL` part is needed only for
  backends that multiply by the float32 constant (as the code comment says).
* gemmbound's `SAFETY = 1 + 2^-49` covers the four (five for float64) float64 roundings of the radius,
  and c1, c0 are the proven constants rounded up: the certificate's proven bound is at most the code's
  at every grid point.

## Assumptions and what is not certified

Each certificate lists its rounding model. In common: no overflow; no value below the normal range
unless the model carries an `eta` for it; additions and multiplications follow the standard model
(round to nearest, or toward zero where stated). Not certified here:

* a matrix unit's aligned group accumulation (truestar.devsim.tensorcore): it is not the standard
  model, and `acc16_sum_*` covers adders that round each addition (the measured devsim worst is 0.174 K u, which
  is inside the allowance);
* the float64 evaluation of opbounds' bounds (it has no safety factor; the certificates check the
  formula);
* the monotone unary and division rules of the magnitude rescue (they are exact interval images, not
  polynomial bounds), and the statistical bounds (`checkbound`, the probable bounds, the error model
  runs of tolerance.py);
* the vendor bound of ex2 (`TRANSCENDENTAL_ULPS`) is a hypothesis of `ts_exp`, as it is of the
  tolerance;
* the derived pair bound D is a hypothesis of `ro_pairs`: kernel/pairbound.py derives it in exact
  rational arithmetic (its slow tests in tests/test_pairbound.py rerun the derivation), and the link
  refuses a pair source other than the one the derivation on record analysed (`pair_sha256`).

## Writing a certificate

Copy the nearest one, state the model, and add steps until the conclusion matches the link's fact.
Run `truestar certs check --id <id>`: the first failing step and grid point are named. Never lower a
claimed bound or move the grid to get green; a failure that is real is a finding about the code.
