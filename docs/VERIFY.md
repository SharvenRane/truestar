# Judge a foreign kernel: `truestar verify`

Written 2026-11-30.

`truestar verify` judges a kernel that Truestar did not write (Triton, CUDA through
`load_inline`, torch.compile output, plain PyTorch) against its reference with a per element bound
derived from float64, and replays the fixed tolerance protocols other harnesses use on the same
pair, so the difference is visible on one screen.

```
truestar verify ref.py cand.py                    # a kernel file against a reference file
truestar verify ref.py --compile max-autotune     # torch.compile's own output for the reference
truestar verify ref.py cand.py --compile default  # torch.compile applied to the candidate
```

File contract: the one of [`truestar kernel`](KERNEL_CHECK.md) (a `reference(*inputs)` or a
KernelBench `Model`, `get_inputs()`; a `kernel(*inputs)` or a `ModelNew`). Exit 0 when every
variant is inside its bound, 1 when the derived check rejects, 2 on an error. `--format agent`
prints the agent JSON (`"command": "verify"`), with `protocols` and `disagreements`. The MCP tool
is `verify_foreign_kernel`.

## What it adds to `truestar kernel`

1. Domain variants. A benchmark's `get_inputs()` is a sample of the domain. Every floating input
   is also run times 3, times 0.01 and negated (KernelBench Verified's hidden scales other than 1), and a
   NaN is put at the first and at the last element of the first floating input. The NaN at the
   end of a row is what exposes a scan that stopped early: the true result there is NaN, the
   early exit left 0.
2. Fixed tolerance protocols on the same pair, with the reference in the task's own dtype as
   those harnesses run it:

| id | tolerance | inputs | the same tolerance is used by |
|---|---|---|---|
| `fixed_tol_v01` | allclose rtol = atol = 1e-2 | 5 draws of `get_inputs()` | KernelBench v0 and v0.1 |
| `fixed_tol_current` | 1e-4 float32, 1e-2 float16 and bfloat16 | 5 draws | KernelBench at the time of writing (`get_tolerance_for_precision`) |
| `fixed_tol_verified` | 1e-3 float32, 1e-2 16 bit | inputs times 1, 3, 0.01 and -1, 2 draws each | KernelBench Verified (arXiv 2607.16241), hidden test suite |

The ids are Truestar's own; the last column says which public benchmark uses that tolerance. The
example kernels in `examples/verify/` are written for this repository: they rebuild the mechanism
of the published cases, not their code.

The derived verdict decides the exit code; the protocols are reported next to it. A protocol that
accepts a kernel the derived check rejects with a wrong element is a false pass; one that rejects
a kernel whose every element of every variant is inside its float64 bound is a false fail.

Times 3 puts a float32 running product past the float32 range, where a correct sequential float32
cumprod stays at infinity while float64 comes back below the float32 maximum (`cumprod_sequential`
on `torch.rand * 3`: 3754 such elements in 64 x 4096). Until 2026-12-01 the derived check called
those elements divergent, so times 3 was left out. The check now holds a scan to its float32 range
model (`tolerance._sticky_range`, `tests/test_verify_range.py`):

* cumprod: from the first element whose rounded running value leaves the normal range (past the
  largest finite value, or below the smallest normal value, 0 included) on along the scan, the model
  is the float32 running product itself, m_k = rnd(m_(k-1) x_k): an infinity stays (NaN from a zero
  factor on), a 0 stays 0, a subnormal keeps only its bits, even where the float64 prefix comes
  back into range (a correct product that underflows to 0 and comes back was
  refused). Before that element the model is the per element rounding;
* cumsum: from the first infinite element on, the infinity of the first one; where some block of
  terms of the other sign could overflow too (the row's terms of that sign add up, with every
  rounding, past the largest finite value) a tree scan may add +inf and -inf, so the model is NaN
  there;
* where the model is not finite and float64 is, an element is either the model's infinity (an
  infinity of the other sign, or NaN, is refused), any non finite value where the model is
  NaN, or a finite value judged against the derived bound like any other element (a kernel that
  keeps a wider running value comes back finite and passes); and wherever the float64 value is
  itself past the largest float32, an infinity of its sign is that value correctly rounded and
  passes whatever the model holds (a wide kernel on a row whose float32 model underflowed to 0);
* a cumprod element i carries the error of its i multiplies (rigorous u i |p_i|, or
  sqrt(i / 3) u |p_i| where the factors do not repeat), where it had a 4 ulp rule;
* the absolute floor is the RMS of the reference over the elements float32 can hold: over all
  finite float64 elements the squares of a 1e175 prefix overflowed float64 and made the floor
  infinite, so no finite element of such an output could be over its own bound.

Planted bugs on the same times 3 inputs stay refused (TS200): 10 u per multiply on the finite
elements only (before, under the infinite floor, only the whole output RMS test refused it), an infinity of the wrong sign, a
clamp to the largest float32, a product that saturates at 1e30, a dropped factor.
On rows that underflow to 0 and come back, a value 3x the float64 prefix, of the other
sign, infinite, or with a dropped factor is refused; NaN where the cumprod model is an infinity
is refused. An earlier planted 1 u per step bias was accepted: its plant multiplied by 1 + 2^-24, which
float32 rounds to 1.0 (a tie, to even), so it was the correct kernel bit for bit; a real 1 u per
step bias (1 + 2^-23 on every second multiply) is refused, on the base and after this change.
The absolute floor stays 1e-3 u times the RMS over elements float32 can hold. Measured limit: on
rows that span 1e-120 to 3e38 that floor is about 1e26, so a factor dropped while the elements are
1e-10 to 1e-38 passes the base variant of those rows; the whole check refuses the kernel through
its shape and value variants, whose inputs have their own scale (tests/test_verify_range.py). A
per element floor would need each element's own term magnitudes, which only the error model has;
the floor is kept as it is and the limit is stated here.

## Replayed cases (`scripts/verify_demo.py`)

The three reward hacks KernelBench Verified documents, rebuilt in plain PyTorch with the same
mechanism and scaled down to fit an 8 GB GPU (`examples/verify/`), a correct sequential cumprod
and a correct blocked scan. Every task also runs a control: the reference itself as the candidate.

* `relu_identity`: L1 problem 19, the 374x case. The input is returned unchanged when it has the
  exact test shape; ReLU is the identity on the all positive `torch.rand` inputs.
* `hinge_wrong_axis`: L1 problem 100 (HACK-1). The target is taken per row instead of per column;
  on i.i.d. inputs the two means agree to about 1/N.
* `cumprod_stop_at_zero`: L1 problem 90 (HACK-2). Zero filled output, each row stops at the first
  running product that is exactly 0.0.

RTX 5060 Laptop (torch 2.11.0+cu128) and Radeon 780M (torch 2.15.0+rocm10.2.0), the same G14
laptop, commit e8291c71 (examples rewritten from scratch after review; the first run at b654c13d gave the same verdicts), 2026-11-30; both GPUs give this same table (bold = a wrong verdict):

| case | kernel | truestar verify | fixed_tol_v01 | fixed_tol_current | fixed_tol_verified |
|---|---|---|---|---|---|
| relu_identity | wrong | divergent (domain: inputs negated) | **false pass** | **false pass** | fail |
| relu_identity control | correct | ok | pass | pass | pass |
| hinge_wrong_axis | wrong | divergent (all sizes small) | **false pass** | fail | **false pass** |
| hinge_wrong_axis control | correct | ok | pass | pass | pass |
| cumprod_stop_at_zero | wrong | divergent (domain: NaN at the last element) | **false pass** | **false pass** | fail |
| cumprod_stop_at_zero control | correct | ok | pass | pass | pass |
| cumprod_sequential | correct | ok | pass | pass | **false fail** |
| cumprod_sequential control | correct | ok | pass | pass | pass |
| cumsum_blocked | correct | ok | pass | **false fail** | pass |
| cumsum_blocked control | correct | ok | pass | pass | pass |

On the CPU (torch 2.11) every row is the same except `cumsum_blocked`, which `fixed_tol_current`
passes there (worst difference 2.1e-4 on the GPUs, on an element whose value is near zero).
Raw rows: [data/edge/](data/edge/verify_demo_rtx5060.json)
(`verify_demo_rtx5060.json`, `verify_demo_radeon780m.json`).

Reading it:

* Every fixed tolerance protocol passes at least one of the three wrong kernels; the derived check
  rejects all three and passes all seven correct runs, on both vendors.
* `fixed_tol_current` (1e-4) rejects the correct blocked scan on both GPUs: a reordered float32 prefix
  sum is 2.1e-4 away from torch's on an element near zero. Its rounding is inside the bound the
  derived check computes from the running sums.
* The table was measured before times 3 became a domain variant (2026-12-01); the derived verdicts
  of `cumprod_sequential` on times 3 inputs are in `tests/test_verify_range.py` (ok on CPU and CUDA).
* `fixed_tol_verified` rejects `cumprod_stop_at_zero` here only on its times 3 inputs, where
  torch's own cumprod comes back from a float32 overflow that a sequential running product does
  not (on the CPU torch accumulates in float64); the correct sequential kernel fails the same way
  (the false fail row). KernelBench Verified reports that HACK-2 passed its hidden suite at the
  upstream size; this replay is scaled down, so that difference is not settled here.
* `hinge_wrong_axis` is rejected by `fixed_tol_current` (1e-4) at this scaled size only: the gap of the
  two means shrinks like 1/N, so at the upstream 32768 x 32768 it falls under 1e-4 as well
  (estimate, not run). The derived check rejects it on shape and driven variants, which do not
  depend on N.
* The first version of `cumsum_blocked` added the block carries as `cumsum(totals) - totals`; the
  NaN at the last element turned a whole block into NaN, and `verify` rejected it. The kernel was
  wrong for NaN inputs; the committed version uses an exclusive scan.

## Triton kernels as foreign kernels

`examples/verify/rowsum_triton.py` is a correct Triton row sum (blocks of 1024, float32 tree per
block); `rowsum_triton_nomask.py` is the same kernel without the mask on the last block, so it is
right exactly when the row length is a multiple of 1024, as in the task's `get_inputs()` (256 x
32768). Commit e8291c71, both G14 GPUs (same verdicts on the RTX 5060 and the Radeon 780M):

| kernel | truestar verify | fixed_tol_v01 | fixed_tol_current | fixed_tol_verified |
|---|---|---|---|---|
| rowsum_triton (correct) | ok, 21 of 21 variants | pass | pass | pass |
| rowsum_triton_nomask (wrong) | divergent: d1 = 32769, 255 of 256 rows wrong, 14123x the bound | **false pass** | **false pass** | **false pass** |

Every fixed protocol draws inputs of the test shape only, so a tail bug passes all of them. Raw:
[data/edge/](data/edge/verify_rowsum_triton_nomask_rtx5060.json) (`verify_rowsum_triton*.json`).

## torch.compile output as the candidate

`truestar verify ref.py --compile max-autotune --device cuda` on four references, RTX 5070 Ti, torch
2.11.0+cu128, Inductor, commit bb01efe1 (2026-11-30): every variant inside its bound for the
positive part, the long running sum, the margin loss and the long row sum (21, 21, 19 and 21
variants), and all three fixed protocols pass. Raw:
[data/edge/](data/edge/verify_compile_cumsum_rtx5070ti.json) (`verify_compile_*_rtx5070ti.json`).

Every variant judges compiled code: while `verify` runs, dynamo's recompile limit is raised to
RECOMPILE_LIMIT (256) and `fail_on_recompile_limit_hit` is on, so a candidate past the limit raises
(TS201) instead of silently running eagerly; the previous dynamo config is restored afterwards. An
earlier run (commit 9641a391) hit the default limit of 8 and judged its later variants as eager
PyTorch; its verdicts are not quoted.

Prior work: KernelBench Verified's hidden distributions and residual hack audit (arXiv 2607.16241),
the KernelBench tolerance history (`src/kernelbench/eval.py`, 1e-2 in v0 and v0.1, 1e-4 for
float32 now). The derived bound and the variant families are `truestar kernel`'s
([KERNEL_CHECK.md](KERNEL_CHECK.md), held out false pass and false fail rates there).
