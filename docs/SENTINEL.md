# Installed library sentinel (`truestar sentinel`)

`truestar selftest` checks Truestar's own kernels. `truestar sentinel` checks the libraries under
the user's PyTorch and JAX: cuBLAS, cuDNN and the flash attention kernels on CUDA; hipBLASLt,
MIOpen and AOTriton on ROCm; MKL or OpenBLAS and oneDNN on a CPU; XLA through JAX. The op classes
are the ones where silent wrong results in vendor libraries tend to be reported (GEMM tails and split
K, GEMV, strided batches, convolution algorithms, attention masks, long softmax rows, reductions).
The sentinel runs each on shapes that reach those paths, compares with float64 math on the CPU, and
names the op, dtype, shape and library versions of any result no correct implementation can
produce.

```
truestar sentinel                        # the CPU libraries; exit 0 pass, 1 a case failed, 2 no device
truestar sentinel --device cuda          # cuBLAS, cuDNN, flash kernels (hipBLASLt, MIOpen on ROCm)
truestar sentinel --device xla           # XLA on JAX's default backend
truestar sentinel --device cuda --every 3600          # periodic, until stopped
truestar sentinel --device cuda --record s.json       # keep the record
truestar sentinel --planted              # proof on this machine that the bounds catch real bugs
truestar sentinel --list                 # the cases, their shapes and the failure class each targets
```

In a process, `truestar.sentinel.Sentinel(device, interval=3600).start()` runs the same check in a
daemon thread and calls `on_fail(record)` (default: a RuntimeWarning with TS2501) on any failure;
`.check()` runs once now, `.last` holds the last record.

## Cases

Op classes: `gemm` (a tile tail shape M 129 K 1031 N 127, a GEMV M 1 K 4099, a split K shape M 16
K 8195 N 48), `bmm` (a strided batch with the second operand transposed), `conv2d` (odd channels
3x3, and 1x1 stride 2), `sdpa` (causal with S not a block multiple, D 128 with S one past a block
multiple), `softmax` (ragged minus infinity masks on rows of 4097), `sum` (rows of 100003). Each in
float32, float16 and bfloat16, and the GEMM tail shape again with TF32 on.

Inputs come from a seeded generator, so every machine draws the same values. The sentinel runs
every case under float32 accumulation the library promises: TF32 off (except the TF32 case) and
torch's reduced precision reductions off. The user's own settings are put back afterwards and
written into the record (`user_flags`).

## Bounds

A case fails (TS2501) when any element's error against float64 is over a bound that every correct
implementation meets under those settings:

* GEMM, batched GEMM and sums take integers in [-8, 8]. They are exact in float32, TF32, float16 and
  bfloat16, their products are exact, and every partial sum of these shapes stays below 2**24, so
  float32 accumulation in any order (split K, tiles, trees, FMA or not) is exact. The only allowed
  error is the rounding of the result to the output dtype.
* Convolution takes the same integers. Direct and implicit GEMM algorithms are exact on them;
  Winograd and FFT transform the operands, so the bound keeps the dot product term
  `gamma(K, 2**-24) * conv(|X|, |W|)` with a slack of 64.
* Softmax and attention take random values; their bounds count the float32 accumulation, a few ulps
  for exp and the division, the score error of attention amplified by exp, the rounding of the
  probabilities to a 16 bit dtype before the second product (a fused kernel may do it), and one output
  rounding.
* Every bound adds the subnormal floor of the output dtype (float32 kernels may flush subnormal
  results to zero; 16 bit results round to the subnormal grid). NaN or infinity where float64 is
  finite always fails.

A library that raises on a case is reported (TS2502), not hidden.

## Planted bugs

`truestar sentinel --planted` replaces library calls with wrong ones of kinds seen in real kernels:
a dropped K tail (GEMM, GEMV, split K, batched), a stale output tile, a convolution border row never
written, an off by one causal mask, attention scaled by 1/D for 1/sqrt(D), a softmax denominator
without one column, a reduction without its last partial block, one NaN. Each must be refused. How
far over the bound each lands on the measured machines: [CLAIMS.md](CLAIMS.md).

## Codes

| code | meaning | exit |
|---|---|---|
| TS2500 | the case is within its float64 bound | 0 |
| TS2501 | the library's result is outside the bound: op, dtype, shape, worst element, library versions | 1 |
| TS2502 | the library raised on the case | 1 |
| TS2503 | the device is not available here, JAX does not import for `xla`, or `--count` without `--every` | 2 |

## Reports stay local

The sentinel never sends anything. A finding holds what a plain reproduction needs (op, shape,
dtype, seed, library versions); whether to report it to the library's maintainers, and how, is the
user's decision.

## Measured

CPU results and the planted bug margins: [CLAIMS.md](CLAIMS.md), generated from
`results/sentinel/`. CUDA, ROCm and XLA: PENDING (no measured file yet). The bounds were derived for
those libraries but no run has checked them there for false alarms, so treat a GPU failure as a
lead to reproduce, until a measured file says the cases pass on that stack.
