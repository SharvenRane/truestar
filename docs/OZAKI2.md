# Ozaki scheme II: exact matmuls from one int8 GEMM per modulus

> Note (2026-11-28, R1-4): the Triton launches this document times now pass `enable_fp_fusion=False`. Their bits are rechecked by the GPU tests on the release branch; the timings below were measured before the pin and are not remeasured.

Author: Sharven Rane
Date: 2026-11-25

Code: `src/truestar/kernel/ozaki2.py` (method, proofs, CUDA kernels, NumPy twin). Tests:
`tests/test_ozaki2.py` (CPU), `tests/test_ozaki2_gpu.py` (GPU). Measurements:
`scripts/ozaki2_bench.py`, `scripts/bench_sliced_f64.py`, results in `results/ozaki2/`.
Research item 7 of `<research>/LUMEN_MATH_FOUNDATIONS.md` section 10. Written from the
mathematics of Ozaki, Uchino and Imamura (arXiv 2504.08009, residue number system and the Chinese
remainder theorem); no code was taken from cuBLAS or any other implementation.

```python
from truestar.kernel import ozaki2 as O

C, info = O.crt_matmul_f64(a, b)          # float64 verification matmul, info.gemms = moduli
C, n = O.exact_matmul(a, b, torch.float64)  # correctly rounded (round once) a @ b, exact operands
S = O.portable_matmul(x, w, tf32=False)   # float16 / bfloat16 / TF32 in, float32 out, same bits everywhere
```
```
TRUESTAR_VERIFY_F64=crt    # the device reference sends large float64 contractions through it
```

## Method

Each row of A and column of B is scaled by a power of two read from its maximum and rounded to an
integer of `bits` bits. The exact integer product `X = sum_k xa_k xb_k` is computed modulo `n`
pairwise coprime moduli at most 256 (256, 255, 253, 251, 247, 241, 239, 233, ...): the operand
residues are signed int8 values, so each `X mod m_j` is one int8 tensor core GEMM with int32
accumulation, exact on any GPU (integer arithmetic). Garner's algorithm with balanced digits and an
exact Horner evaluation (one int64 up to 8 moduli, 30 bit limbs above) return `X`, which is rounded
once to float32 or float64 and scaled back by exact powers of two. The steps and their order are in
the module docstring.

**CRT exactness theorem (T8).** Balanced mixed radix digits map the `M = prod m_j` digit tuples one
to one onto `M` consecutive integers `[lo_n, hi_n]`, and distinct integers there have distinct
residues, so every `|X| <= R_n = min(-lo_n, hi_n)` is rebuilt exactly. `|X| <= K 2**(bitsa +
bitsb)` fixes `n`. `check_bounds()` asserts the numbers at import (interval length, int8 residues,
int32 GEMM sums for K up to 131071, int64 and limb headroom, Garner temporaries in int32); the CPU
tests rebuild 300 random integers per `n` and both ends of the range for n from 1 to 24, and show
that one past the range aliases.

The result is the correctly rounded value of the exact product of the scaled integer operands, a
function of the input values only: tile sizes, warps, the GEMM engine and the GPU generation do not
enter. Where the operands are exact at `bits` it is the correctly rounded exact dot product.

## Integer GEMMs

| what | digit scheme (Ozaki I) | CRT (Ozaki II) |
|---|---|---|
| portable mode, 21 bit operands (3 digits), K <= 6,500 | 6 per K block of 64 (9 for the full 3 x 3) | **7** for the whole K |
| portable mode, K from 6,500 to 131,071 | 6 per block | 8 |
| float64, 6 digits (41 bits), K = 4096 | 21 | 13 |
| float64, 8 digits (55 bits), K = 4096 | 36 | **16** |
| float64, 9 digits (62 bits), K = 4096 | 45 | 18 |
| float64, 10 digits, K = 4096 | 55 | 20 (62 bit cap) |

The count is linear in the bits instead of quadratic in the digits, so Ozaki II wins once there are
more than three digits. At the portable mode's 21 bits it needs one GEMM more than today's truncated
6, not fewer.

## Results (Modal, torch 2.11.0, Triton 3.7.1, 2026-11-25)

### Float64 verification matmul (shipped: `TRUESTAR_VERIFY_F64=crt`)

`crt_matmul_f64` starts at the modulus count that holds 55 bit operands (the rounding `2**-56` of the
sliced path's 8 digits) and checks every entry's proven bound against native float64's `gamma_K P`,
as the sliced path does; entries above it would be recomputed natively (none were). Square
matrices, ms per matmul, error over `|A||B|` against exact rational dot products (30 entries):

| GPU | n | operands | sliced GEMMs / ms | CRT GEMMs / ms | CRT speedup | native GPU float64 ms | error sliced / CRT / native GPU |
|---|---|---|---|---|---|---|---|
| L4 | 1024 | Gaussian | 36 / 4.47 | 16 / 2.72 | 1.64x | 5.33 | 7.9e-17 / 5.6e-18 / 1.3e-16 |
| L4 | 2048 | Gaussian | 36 / 26.9 | 16 / 15.6 | 1.73x | 43.2 | 5.0e-17 / 5.5e-18 / 1.7e-16 |
| L4 | 2048 | wide exponents | 45 / 29.7 | 16 / 15.7 | 1.89x | 43.1 | 1.3e-16 / 2.3e-16 / 1.0e-15 |
| L4 | 4096 | Gaussian | 36 / 178 | 16 / 85.7 | 2.07x | 333 | |
| L4 | 4096 | wide exponents | 45 / 205 | 16 / 86.3 | 2.37x | 333 | |
| A10G | 1024 | Gaussian | 36 / 4.41 | 16 / 2.95 | 1.49x | 5.79 | 5.9e-17 / 4.7e-18 / 8.0e-17 |
| A10G | 2048 | Gaussian | 36 / 19.9 | 16 / 11.2 | 1.78x | 42.5 | 3.0e-17 / 3.1e-18 / 1.6e-16 |
| A10G | 2048 | wide exponents | 45 / 22.9 | 16 / 11.3 | 2.03x | 42.4 | 8.0e-17 / 3.8e-16 / 1.4e-15 |
| A10G | 4096 | Gaussian | 36 / 117 | 16 / 63.4 | 1.85x | 329 | |
| A10G | 4096 | wide exponents | 45 / 130 | 16 / 60.5 | 2.15x | 329 | |
| H100 | 1024 | Gaussian | 36 / 2.34 | 16 / 1.32 | 1.77x | 0.06 | 6.8e-17 / 5.6e-18 / 1.4e-16 |
| H100 | 2048 | Gaussian | 36 / 7.33 | 16 / 2.92 | 2.51x | 0.30 | 9.7e-17 / 3.2e-18 / 1.1e-16 |
| H100 | 2048 | wide exponents | 45 / 8.71 | 16 / 2.89 | 3.01x | 0.30 | 1.2e-16 / 2.4e-16 / 1.1e-15 |
| H100 | 4096 | Gaussian | 36 / 45.8 | 16 / 11.9 | 3.86x | 2.22 | |
| H100 | 4096 | wide exponents | 45 / 55.3 | 16 / 12.2 | 4.53x | 2.25 | |

Verification of a 4096 cubed float32 matmul kernel (first call with the float64 check,
`TRUESTAR_VERIFY=all`), ms per call: L4 421 native, 222 sliced, **162 CRT**; A10G 381, 138, **107**;
H100 11.8 native, 46.8 sliced, 21.6 CRT (H100 has full rate float64, so native stays the right
choice there; neither emulation is the default).

Accuracy: on Gaussian operands the CRT result is about 10x more accurate than the sliced one (the
exact product of 56 bit operands, rounded once). On operands whose exponents spread over 2**-20 to
2**20 the sliced path is more accurate (1.3e-16 against 2.3e-16 on L4): it took 9 digits (63 bits)
there, the CRT path keeps 56 bits per row. Both stay below native GPU float64 (1.0e-15) and every
entry carries a proven bound at or below native's guarantee (worst bound ratio at most 0.33, 0
native recomputations, CPU spot check within bounds on every shape).

### Bits

* GPU kernels equal the NumPy twin bit for bit (float16, bfloat16, TF32 portable; float32 and
  float64 exact with multi limb reconstruction), and tile configs do not change the bits:
  `tests/test_ozaki2_gpu.py`, 20 cases, 41 passed with the CPU file on each of L4, A10G and H100.
* Equal to the existing exact paths where both are exact by definition: integer float16 matrices
  give the same bits as the digit portable path and as float64 (CPU and GPU); integer float64
  matrices give the same bits from the CRT matmul, the sliced matmul and CPU float64; operands
  exact at their bits give the correctly rounded exact dot product (checked against `fractions`
  through both the one int64 and the multi limb reconstruction, float32 and float64 outputs).

### Portable tensor core mode (not shipped)

The same kernels run the portable mode as `portable_matmul` (21 bit operands, 7 int8 GEMMs). Its
bits are a fixed function of the inputs, so they are equal on every GPU by construction, but it is
not faster, so the compiler option was not added and the fingerprint rows of the shipped portable
mode are unchanged (48 of 48, docs/PORTABLE_TC.md; no portable kernel was modified). Standalone,
best of 8 tile configs (`scripts/ozaki2_bench.py --parts gemmcfg`, float16, us), against the
compiled digit kernel of docs/PORTABLE_TC.md (which includes bias and relu):

| M x N x K | L4 CRT / digits / fp16 plain | A10G CRT / digits / fp16 plain | H100 CRT / digits / fp16 plain |
|---|---|---|---|
| 4096 x 4096 x 4096 | 9706 / 9799 / 1835 | 8704 / 9005 / 2125 | **1286 / 2061** / 184 |
| 2048 x 4096 x 1024 | 1756 / 1270 / 307 | 1317 / 1141 / 329 | 308 / 280 / 31 |
| 8192 x 1024 x 256 | 893 / 394 / 121 | 543 / 342 / 92 | 214 / 86 / 16 |
| 64 x 2048 x 2048 | 261 / 61 / 59 | 235 / 55 / 36 | 84 / 37 / 12 |

Only the largest shape on H100 gains (1.6x). Seven cuBLAS int8 GEMMs alone take 6.7 ms on L4 and
8.4 ms on A10G at 4096 cubed (int8 runs at about twice the fp16 rate there), so with one GEMM more
than the digit scheme the CRT form cannot beat it on these GPUs; on small shapes the operand
preparation and three launches dominate. A compiled "crt" mode measured during development (the library
form with bias and relu applied after the matmul, before the GEMM layout fix above) was 1.7x to 27x
slower than the digit kernel on L4 at every shape of scripts/bench_matmul.py, and was removed.

## Refusals

| code | when |
|---|---|
| TS1430 | not a CUDA tensor, ROCm, or a GPU below sm_80 |
| TS1431 | `exact_matmul` operands that need more than 62 bits per row or column to be exact |
| TS1432 | K above 131,071 (int32 residue sums) or more than 24 moduli |
| TS1433 | non finite operands (`exact_matmul`, `crt_matmul_f64`) |
| TS1434 | not M x K and K x N matrices, or an unsupported dtype |
| TS1435 | the first call's CPU float64 spot check disagrees beyond both proven bounds |

The device reference falls back to `torch.einsum` on any of them. TS1435 is a disagreement, not an
unsupported input: that fallback also warns (RuntimeWarning naming the code and the contraction)
and counts it in `sliced_stats['crt_mismatch']`, so a CRT matmul that is wrong on some device is
never hidden behind the slower native result.

## Limits

* Two operands with one contracted letter; batches loop in Python (as the sliced path).
* Subnormal results are scaled after the one rounding, so they can round twice (deterministic).
* `portable_matmul` gives NaN for every output whose row or column holds a NaN or an infinity.
* Not run on sm_120 or AMD; integer GEMMs make the bits independent of the GPU, measured on sm_86,
  sm_89 and sm_90.
* The f64 operand step loops over K twice per row; on full rate float64 GPUs (H100) native float64
  is faster than either emulation.
