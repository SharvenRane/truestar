# Changelog

All notable changes are listed here. Versions follow semantic versioning
(docs/QUALITY_BAR.md, never introduce #9). Numbers come from the dated status log in
[docs/QUALITY_BAR.md](docs/QUALITY_BAR.md).

## 0.3.1 (2026-12-07)

Speed figures for this release come from the official pass of 2026-12-07 on NVIDIA L40S GPUs (sm_89,
clock locked at 1500 MHz; the GEMM rows at 1200 MHz for TF32 and 900 MHz for half and float32, where
the card holds the lock under sustained GEMM load), Linux, PyTorch 2.11.0+cu128, Triton 3.6.0, CUDA
12.8, driver 620.70, development commit 97e40992, named in the raw files; it is not in the public
history, and its kernels are the ones this release ships. Every file is QUOTABLE; raw rows in
results/bench/2026-12-07_97e40992/. Ratio = the best baseline's time (peak memory for A2) over
Truestar's; WIN at 1.15x or more, LOSS under 0.95x.

| group | wins / ties / losses | 0.3.0 |
|---|---|---|
| S1 training step (MLP, transformer, Llama, resnet18) | 3 / 9 / 4 of 16 (losses: resnet18 only, 0.81x to 0.87x) | 0 / 4 / 12 |
| S2 resnet18 training, convolution backward, vision inference | 1 / 3 / 0 of 4 | 0 / 3 / 1 |
| S3 attention forward and backward, against deterministic SDPA | 49 / 1 / 0 of 50 | 45 / 1 / 4 |
| S4 decode attention and decode steps | 28 / 12 / 0 of 40 (geomean 1.46x) | 20 / 17 / 3 |
| S5 GEMM | 8 / 30 / 4 of 42 | 7 / 31 / 4 |
| S6 small batch launch | 9 / 0 / 0 of 9 | 7 / 2 / 0 |
| S7 CPU executor, against torch.compile on the same CPU (2 threads) | 1 / 1 / 2 of 4 | 0 / 0 / 4 |
| S8 mixture of experts (bfloat16, and float32 strict) | 16 / 7 / 1 of 24 | 16 / 7 / 1 |
| A1 cold compile and warm start | 8 / 0 / 0 of 8 | 4 / 0 / 4 |
| A2 peak memory | 16 / 1 / 0 of 17 | 15 / 2 / 0 |
| A8 data loader | 12 / 0 / 0 of 12 | 12 / 0 / 0 |

Read with: the S3 wins are against PyTorch's deterministic SDPA only; against its fastest, non
deterministic SDPA the bfloat16 and float16 rows are about 0.85x (geomean), mostly losses. The A1 cold
wins come from the prebuilt kernel library, which covers sm_89 with Triton 3.6.0 only; elsewhere a cold
start compiles as in 0.3.0, where all 4 cold rows lost. The largest A2 win (resnet18 at 224 px, batch
64, 30.9 MiB against 392 MiB) splits the batch, which trades time for memory.

On the project's internal 100 point scorecard (RANKING_0.3.0_FINAL method) this release scores 77.4
(0.3.0: 74.7): 31.3 measured, from the 11 benchmark groups above, worth 42 points (0.3.0: 28.6), and
46.1 judged for the 9 groups that have no benchmark, carried unchanged from 0.3.0 and not judged again.
No measured group is below its 0.3.0 rating. PyTorch 2.11 (83.0) and JAX (79.1) on the same scorecard
are judged estimates of 2026-11-28, not measured again; Truestar does not beat either overall.

### Summary

- **Declared CPU bit break.** The CPU executor's contractions (matmul, linear, attention,
  convolution) now accumulate in float32 with one fused multiply add per product, so their output
  bits differ from 0.3.0. `TRUESTAR_CPU_ACC=float64` gives the 0.3.0 bits back. The why, the rules
  and every changed golden are in "CPU output bits change in 0.3.1" below; the release hash table is
  under "Release bits".
- **Fixed: `update=` could return the wrong tensor (present since 0.3.0).** A program output could be
  left in the buffer of the tensor `update=` writes in place, and the final copy then overwrote it:
  `(x * 2, y + 1)` compiled with `update={0: 1}` returned `y + 1` twice.
- **Faster cold CPU start.** CPU compiles go to worker processes ahead of the first call, the float32
  matrix product kernels are compiled once instead of at every call site. On one Windows PC a cold
  `examples/quickstart.py` took about 31 s, where the development tree before this work took about
  160 s (details below).
- **Idle CPU compile workers retire after 30 s** (`TRUESTAR_CPU_COMPILE_IDLE`), so a process no longer
  keeps its idle workers (up to 8, about 300 MB each on Linux) for its whole life after its first
  CPU compile.
- Speed work on GPU training, decode, attention, memory and cold start, a CLI that answers
  `--version`, `--help`, `explain`, `codes` and `switches` without importing torch, and a per release
  hash record of a fixed CPU corpus. GPU kernels keep every output's bits unless a line below says
  otherwise.

### Benchmark method changes (declared)

These change how a bench row is timed, not what Truestar computes. A 0.3.1 row is comparable to a
0.3.0 row only with them in mind.

- Attention (S3, S4 decode): every Truestar attention side is also timed with `outputs="static"` (the
  output buffers reused across calls, as a captured graph does), next to the default side; the decode
  bench takes calls per sample from warm calls.
- Captured sides, Truestar and the baselines alike: a capture that the runtime invalidates during
  timing is retried once for each side; a second invalidation fails the row.
- CPU rows (S7) run under the float32 contract; the float64 contract stays measurable with
  `TRUESTAR_CPU_ACC=float64`.

### Fixed

- `update=` writes the caller's tensor in place only from an index_copy of it or an elementwise step,
  as documented. In 0.3.0 any step could leave another program output in the target's buffer, where
  the final copy then overwrote it (the example above). Buffer reuse stays for donated inputs and
  intermediates.
- An NVFP4 matmul below sm_90 is refused with TS1890 before Triton compiles anything; it used to fail
  inside Triton (a CompilationError on sm_86, an abort on sm_89). MXFP4 still runs.
- Memory planner: outputs stored in another dim order are planned in that order, the linear cross
  entropy workspace counts its small temporaries, and min cut recompute cuts again at the peak its
  first cut moves to. The planned peak matches the measured one again on the transformer and
  attention programs, and the recompute and min cut budgets fit, including cases that failed on
  0.3.0.
- Metal: an output stored in another dim order (the encoder layer's attention output viewed through a
  permute) took the strides of its logical shape; it now takes the stored order's strides.
- The kernel check's NaN poison reuses cached GPU blocks instead of growing the cache on every check;
  graphed() names the right input in its CPU input refusal; arithprofile raises its TS1106 refusal
  outside torch.compile's trace; the compile cache's hash memo and the compiled export executor no
  longer hold dropped programs and their weights.
- `truestar check`: an op with a complex result has no error model, so the derived bound skips it (a
  correct float32 rfft was reported SUSPECT at 4e-08).
- Distributed first step meeting: only the time the waiting rank actually watched counts as a peer's
  silence, so a host stall no longer reads as a dead peer.
- First run: generated CPU kernels no longer print numba's "cannot cache" warning (the first line of
  the quickstart on a fresh install); the TS020 model file message links an example instead of a
  folder a pip install does not have; `examples/train_replay.py` starts `runs/a` over on a rerun
  instead of stopping with a ValueError; one stderr line says when the shared CPU kernels build for
  the first time.

### Faster, same bits

- Cold GPU start: a library of Triton binaries built ahead of time for common layer configurations
  (sm_89, Triton 3.6.0) ships as package data (kernel/aotlib.py, `TRUESTAR_AOT=0` turns it off) and
  Lumen validations ship prebuilt; Triton compile workers and Lumen prebuild workers start during the
  compile; live CUDA graphs are tracked from import. `scripts/build_aot_library.py --check` and
  test_aotlib_current say when the library is stale. It is built with Triton line info off and keeps
  extern libraries by file name, so no build path ships (tests/test_aotlib_hygiene.py).
- Cold CPU start: the shared CPU kernels are one compiled function per kind and dtype form, built only
  when a program calls that form; generated kernels with row copies stay in numba's disk cache; a CPU
  program's first call hands its numba compiles to worker processes ahead of the call
  (kernel/cpu_procs.py, `TRUESTAR_CPU_COMPILE_WORKERS`; 0 or 1 compiles in the calling process). The
  float32 matrix product kernels (kernel/cpu_mm32.py) join the worker scheme, and their tile and per
  thread loops are compiled once and called instead of inlined at every site. On one Windows PC
  (fresh venv and caches, two runs each) a cold `examples/quickstart.py` took 32.2 s and 30.8 s,
  against 153.2 s and 174.0 s for the 0.3.1 development tree before this change; the warm run is
  unchanged at 6 to 7 s. A timing on one machine, not a bench row.
- The CPU compile workers exit after 30 s without a compile job (`TRUESTAR_CPU_COMPILE_IDLE`, 0 keeps
  them) and start again on the next compile.
- Transformer training (S1): K block tuning for full K slab half precision chains, gated by a bit for
  bit check against the default tile (`TRUESTAR_KBLOCK`); branched replay on by default
  (`TRUESTAR_BRANCHED_REPLAY`; a recording that fails falls back to the chain recording with a
  BranchedReplayFallback warning); a capture garbage collection fix; LayerNorm row joins on sm_86
  only; a one pass cross entropy gradient (`TRUESTAR_CE_GRAD_CAST`); an RMSNorm row sum over a 16 bit
  gradient in the kernel that reads it.
- resnet18 mixed precision training (S2): a pooled value is recomputed in its window readers instead
  of being stored in float32, and a float32 per channel value is recomputed from the 16 bit tensor
  (`TRUESTAR_FUSE_SKIP=winrecomp,chanrecomp` keeps the old plan); an optimizer update reading a native
  convolution weight gradient runs in the gradient step's last pass (`TRUESTAR_CONV_TAIL`).
- Lumen tap conv: Truestar's own PTX implicit GEMM convolution with the Triton tap conv's mma chain,
  for the measured resnet18 layers and their input gradients (`TRUESTAR_LUMEN_CONV`).
- Decode (S4): the split K merge runs in the main kernel (`TRUESTAR_SPLITK_MERGE`); sibling linears of
  up to 16 rows reading one input run as one linear over stacked weights (`TRUESTAR_SIBLING_LINEAR`);
  a faster static replay of graphed calls.
- Attention (S3): launch defaults only (float32 split product backward stages and key tile, forward
  query tile at head dim 64); the sums are unchanged.
- Memory (A2) and small batch (S6): a one output contraction kernel (the Lumen library slot too) may
  write its output over a residual its epilogue reads at the output's own index when that value dies
  there; a bound Lumen launch allocates its output in its own shape, so later in place writes over it
  are allowed; an in place library slot takes the same bound launch as an ordinary call.
- Row and epilogue fusions (`TRUESTAR_FUSE_SKIP` names each part), 1 x 1 downsample weights blocked at
  compile time on the CPU, and the attention backward's stored x3 scalings
  (`TRUESTAR_ATTENTION_X3_STORED`).
- The lean launch path calls Triton 3.8.0's C launch directly, as it does on 3.7.1, when a kernel has
  no scratch memory and Triton's sanitizer is off: a plain (no CUDA graph) training step makes fewer
  Python calls per launch there. Same kernels, same launch.
- The range check engine widens a parameter when a node first reads it and drops each value after its
  last reader; same outputs.

### Changed bits other than the CPU contract

- Float8 kernels on sm_89 widen their operands to float16 (exact) before the dot, because Triton's
  native Ada float8 dot accumulates at reduced precision. Float8 results on sm_89 change (toward the
  exact products); other GPUs are unchanged.
- The float64 CPU functions of 0.3.0 (kernel/cpu_math.py: exp, expm1, log, tanh, erf, sin, cos) stay
  Truestar's own, and the float32 vector paths added in 0.3.1 (cpu_vexp `gelu32`, `erf1p32`) use
  them, so no CPU kernel calls the C library's math. log and cos are rewritten from Truestar's own
  derivation (tools/fit_cpu_math.py fits their polynomials), so CPU results of log, cos, sin (through
  the cos kernel) and tanh (its small argument cut now derived, 2^-27) may differ from 0.3.0 by up to
  1 ulp on some inputs. The worst error of log drops from 0.83 to 0.54 ulp; cos, sin and tanh keep
  theirs. The four elementwise goldens that move are in the golden table below.

### Command line and agents

- `truestar --version`, `--help`, `explain`, `codes` and `switches` answer without importing torch; a
  bare `truestar` prints help with a place to start; a misspelt command gets "did you mean" and the
  failing command's own usage line; a carried TS code is kept (TS022 is no longer wrapped in TS021);
  a torch outside the declared range prints a warning.
- `truestar codes` is compact by default (filters by name, `--prefix`, `--search`; `--full` keeps the
  old document) and `explain` accepts `ts10`, `10` or a slug.
- New `truestar bugreport` writes versions, platform, set switches and the last error to a scrubbed
  Markdown file.
- MCP tools carry ToolAnnotations hints and a new `explain_code` tool; agent JSON gives each backend
  its notes and a parsed diagnosis, and a formula that loses its digits gets `rewrite_formula` as its
  first next action; paths inside the working directory print relative (`TRUESTAR_PATHS=absolute`
  keeps them absolute); skipped backends sharing a reason share one line. AGENTS.md and the MCP
  instructions present Truestar as a compiler and runtime first.

### Docs, records and tests

- Release bits: `scripts/release_bits.py`, docs/BITS_SCOPE.md, docs/release_bits/RECORDED.json and the
  release-bits workflow hash the outputs of a fixed CPU corpus of small compiled programs per release
  and fail CI on a difference not declared under "Release bits" in this file. It records what each
  release gave; it promises nothing about the next one.
- Cross chip evidence: the five GPU float32 rows of README and docs/CROSS_CHIP.md were measured on
  development code of 2026-11-24 that became 0.1.0 (not "0.2 code"), and the second run's Ampere GPU
  was an A10, not an A10G. Their raw fingerprint files are published in
  results/fingerprint_2026_11_24/. The rows whose raw files are not in this repository say so.
- Docs from a fresh install walk: the `cpu-kernels` extra for CPU users, the CUDA torch a bare pip
  install pulls on Linux, `--backends cuda` on a CPU machine, the first compiled call's one time
  build, Windows shells, and which examples exit 1 by design. Every public name has a docstring with
  an Example, and every code block in the docs runs as written.
- rng.py cites Acklam's published inverse normal algorithm without naming another project.
- Tests: the float16 resnet gradcheck test runs batch 4 at 64 x 64 (batch 2 at 32 x 32 left layer4 a
  1 x 1 map whose BatchNorm saw 2 values, and a float16 rounding near a ReLU tie flipped masks on
  some CI runners) and now also asserts that no issue code is raised; one kernel cache per test
  session, a host memory gate and host_memory marks on the largest tests; the TS780 stray reference
  test asks for the chain recording by name now that branched replay is the default; the attention
  x3 stored test skips only where the recompute baseline itself needs more shared memory than the
  GPU allows.

### Release bits

Differences of the release corpus (`scripts/release_bits.py check --set cpu`, docs/BITS_SCOPE.md)
from the recorded 0.3.0 hashes. Linux x86_64 and Windows amd64 give this tree the same 8 hashes. With
`TRUESTAR_CPU_ACC=float64` all 8 equal 0.3.0's.

- `causal_attention`, `conv_pool`, `layernorm_tanh`, `mlp_gelu`, `mlp_grad`, `rmsnorm_gated`, `softmax_head`: the CPU float32 accumulation contract (each case holds a matmul, linear, attention or convolution, now one fma32 per product in the flattened order; see below). `logsumexp_rows`, which has no contraction, keeps its 0.3.0 hash.

### Known issues

- On an A10G (sm_86), Lumen's norm, softmax and row reduction kernels (float32 and half) do not give
  the same bits as the Triton kernels they stand beside: 26 `bitwise_equal_to_triton` cases of
  tests/test_lumen_gpu.py fail, and its `test_routing_hook` routes 0 calls where it expects 2. The
  same cases fail the same way on 0.3.0 on the same GPU.
- The float8 tests are not skipped on GPUs below sm_89: tests/test_lpgemm.py,
  tests/test_fp8_block_tiny_scales.py, tests/test_quant_tiles.py and
  tests/test_quant.py::test_activation_quantizers_are_exact fail there with the TS1890 refusal (float8
  needs sm_89 or newer). The refusal is the intended behaviour; the tests lack the skip. Same on
  0.3.0.
- On hosts with under about 16 GB of free RAM, the first verified call of a resnet18 float16 AdamW
  step can be refused for host memory (TS1650): the process peaks near 15.8 GB during the float64
  check. Rerun, or free memory first. The step's outputs were bit identical in all 14 runs of the
  check; the memory cause is inferred, not reproduced on demand.
- tests/test_triton_procs.py: 2 tests fail on an A10G with Triton 3.8.0 (the compile workers' early
  sends); they fail the same way on 0.3.0.
- Under torch 2.11, tests/test_dtypes.py::test_cast_to_float8_rounds_to_its_grid and
  ::test_float8_inputs_widen_exactly_and_a_cast_rounds_to_the_grid fail: torch 2.11's float8_e4m3fn
  cast turns a finite value past the grid into NaN where other torch versions saturate to 448, and
  Truestar's cast follows torch's. The same two tests fail on 0.3.0 under torch 2.11 and pass on the
  CI torch (2.14.1). 0.4 gives the cast its own rule (saturate a finite value to 448 on every torch).
- With transformers 5.26.0, the CUDA tests of tests/test_hf_models.py for the MoE fixtures ergo,
  kolibri1_1 and qwen4_exp fail (9 cases): the import refuses an experts module with TS943 (an
  experts class with its own forward over the parent's), the export of one meets a float8 cast it
  cannot encode (TS2165), and the others find a different set of imported ops than they expect. The
  same 9 cases fail with the same messages on 0.3.0 on the same machine.
- tests/test_kernel_tune.py::test_tuning_picks_a_config_and_a_second_process_reuses_it fails under
  Triton 3.6.0 (the lean launch path is written for Triton 3.7.1); it fails the same way on 0.3.0.
- The ahead of time kernel library covers sm_89 with Triton 3.6.0 only; on other GPUs or Triton
  versions a cold process compiles its kernels as before (results are the same either way).

### CPU output bits change in 0.3.1, here is why

What changed. Every contraction of the compiled CPU executor (`CompiledExecutor("cpu")`, the numba
kernels: matmul, linear, bmm, a convolution window, attention scores and values, the training
step's dX and dW products) now keeps one float32 accumulator per output element, starting at +0.0,
and adds each product of its two float32 operands with exactly one fused multiply add,
`acc = fma(a, b, acc)`, rounded once to float32, in increasing order of the flattened reduction
index: k = 0 .. K-1 for a matmul, and for a convolution the input channel, kernel row and kernel
column taken as one index, lexicographically, into one accumulator (no partial sum per channel or
per kernel row). The float32 result goes to the epilogue (bias, activation) as before. In 0.3.0 the
same contractions added exact products into float64 accumulators (a convolution nested one float64
accumulator per level) and rounded to float32 once at the store. The rules are SEM-MATMUL-4 to 7,
SEM-LINEAR-4, SEM-ATTENTION-6, SEM-CONV2D-5 and SEM-CONV_TRANSPOSE2D-3 of docs/SEMANTICS.md; the
float32 register tiles (kernel/cpu_mm32.py, the `conv_f32_*` tiles of kernel/cpu_shared.py) keep
that order in each vector lane.

Why. The float64 contract runs at half the float32 FMA rate of the same cores, so every CPU row of
the S7 bench lost to torch eager. On 2026-12-06 the float32 contract was made the
default (docs/QUALITY_BAR.md, P81).

What stays. The bits are deterministic and the same at any thread count: the work is split
across threads by outputs, never within one sum. Every other sum (row sums, norms, variances, a sum of `x * y` over
axes both factors share, the order free sums) keeps its float64 accumulator. Each program's first
call float64 check is unchanged and passes (an attention block, the convs and linears of the tests
included). The float64 reference interpreter is unchanged.

How to get the 0.3.0 bits. Set `TRUESTAR_CPU_ACC=float64` before compiling (docs/SWITCHES.md): the
0.3.0 contract, its tiles and its kernel cache keys come back, and every 0.3.0 conformance golden
keeps its digest (recorded under the case id with `@float64` appended).

Bounds. `gemmbound.enclose_matmul` names both contracts: `cpu_executor_float32` (the any order
float32 radius) and `cpu_executor_float64`; `cpu_executor` follows `TRUESTAR_CPU_ACC` in the calling
process. `slopecheck`'s `cpu_linear` tier states gamma_K(2**-24) for the float32 contract and
`cpu_linear_float64` keeps gamma_K(2**-53). `truestar roundmodel` exports a binary32 accumulator
by default (docs/ROUNDING_MODEL.md).

Goldens that changed, regenerated by `python scripts/gen_conformance.py` and listed by
`python scripts/golden_changes.py v0.3.0 --check` (which fails on any changed golden without a
contraction, other than the four cpu_math cases of the log and cos rewrite; there is none).
tests/conformance/golden/test_sem_contractions.json changed with the contract, and
test_sem_elementwise.json in its four cpu_math cases only; the four other files are unchanged. Each
changed case is a contraction under the float32 contract or one of the cpu_math cases:

| file | case | old sha256 | new sha256 | why |
|---|---|---|---|---|
| test_sem_contractions.json | `attention/bool_mask` | `f7fe613b8a5a4fafc5f1eb50cd5d14d8f443976e0629a5d5a67f38d7056aad72` | `ae69bf46077d23638fbc52cb2f5e38f4bfd0901d0734e31d314252caae10c14e` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `attention/gqa_causal_window` | `7caec889b922088fd268367ed02693a4f9298179ccace1986455bd9c1f721b5b` | `96f3153fd9ef9251171c1a15c505f5fb03f2ac9a125421fea5b5510f7dd9b82f` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv2d/order_planted` | `-` | `da299f982933ebfafcaeb618103952ee876b065d141ee1fe080bd1cda89d7bd1` | new case: a contraction under the float32 contract |
| test_sem_contractions.json | `conv2d/pad1_nested` | `1a810535c83ac148262237e5a20da2b6d4f369e89064dc2398db02c9d06c0ca3` | `680819118d1d93a9ba96a2d8975fd45f043e799fdc0cbcbe0ce5f3c917231044` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv2d/stride_dilation_groups` | `b1f66dced5abdd6c522258d9f00704915a9216f08681c6dcc5d06145ad02780d` | `cf2a88fe99f219a53e7401c3fbd0683604128b3f17d93df8c6f7d067c38738fc` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `conv_transpose2d/s2_p1_op1` | `26133d1cea198f849a8c6a60bbe8a7447b520536635571f6f0299d528cdf1adc` | `5af17d4b1141a3e8b8d60fbf6a5403acf4a1bd3abebe042b62b5702d3feb611c` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `linear/bias` | `368233b89001540ac8c26f74d12a4d158c53ad36a211d78076fdb0dab99d0e82` | `ea3ab5ac69b819cf23b9921fca8a1fb1f6f217049c939e3e982606bf238a43ee` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/broadcast` | `11cc6a8ccefc191c35b2f7dcb3c522cca81c9cc8fc9bf19f25279236fbff6feb` | `a4932881502bac7451070b6e2a25b9544848bdd95f1837c94144f62b0bc6a4cf` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/m37_k300_n130` | `556e9b10a5564bb8f7d740c825cfc2293f1d04b95cf480c00f4fe37e6e945af8` | `ebf0b797c9d5b1e0324d70469659c2d88727c6ff5bb7b6cf4ed4797a05a3e65a` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_contractions.json | `matmul/specials` | `aa9497b125a833b67c58b4e277005347370a8dd73a2e413890c3ff4a6581677f` | `80e2b1dd91ced814bd67d3e510f2d6866503b4eac8e7e5568e55334e19ac8812` | a contraction under the float32 contract (one fma32 per product, flattened order) |
| test_sem_elementwise.json | `elementwise/cpu_math_cos` | `eb53435f28fa1ac932e87181d2de833a68009a6d4798c583f99489234b145c34` | `4e589b78eeb2e2ae2fa762d22d0d810280e02726d759d6ca01321707e73c7fb5` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_log` | `feb0c2c7b7eacd70494803b2e50898ac9056621ccd2532cba15c9555930130ba` | `79f79a8227b54bc597006fd80d70a6905430f6258d330a63da30fe55e21182b5` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_sin` | `c66fa808e35743810c6941fd9d7c2f96ccf5d6ed054081bd9dfbcb1282f0f936` | `2f37e0a3c08f1b1616afbd08efddf7c7dce57e504c071b05199a49e72b82f35e` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |
| test_sem_elementwise.json | `elementwise/cpu_math_tanh` | `b9493f63c820a24541bc069a2a9ae0014724b7dbef0141ee81a52352f52dea2a` | `6880c7fc213f11f37d63bd6389d8f11f9a9c2daa919ecca998395a5f66ee8332` | cpu_math log and cos rewritten from Truestar's own derivation (at most 1 ulp) |

New cases recorded under `TRUESTAR_CPU_ACC=float64`, each with the 0.3.0 digest of its case id without the suffix (`conv2d/order_planted@float64` is new with its case): `attention/bool_mask@float64`, `attention/gqa_causal_window@float64`, `conv2d/order_planted@float64`, `conv2d/pad1_nested@float64`, `conv2d/stride_dilation_groups@float64`, `conv_transpose2d/s2_p1_op1@float64`, `linear/bias@float64`, `matmul/broadcast@float64`, `matmul/m37_k300_n130@float64`, `matmul/specials@float64`.

## 0.3.0 (2026-12-06)

Speed figures for this release: the README "Measured" table, one row per official group (official
pass of 2026-12-06 on one NVIDIA L40S (sm_89), development commit 7b001cff, named in the raw files; it is not in the public history, and its src/ tree is the one tagged v0.3.0; raw rows in results/bench/2026-12-06_7b001cff/).
On the project's internal 100 point scorecard (RANKING_0.3.0_FINAL method) this release scores 74.7:
28.6 measured, from the 11 benchmark groups worth 42 points, and 46.1 judged, for the 9 groups that
have no benchmark (judged at 44.5 before this release). PyTorch 2.11 is at 83.0 on the same
scorecard; Truestar does not beat it overall. The README "Measured" section has the details.

### Migrating from 0.2

Checked against 0.2.1 from PyPI (tests/test_compat_021.py): every 0.2.1 tutorial page and the
quickstart run once the renames below are applied to their text (the command line part of the export
page also needs the TS1980 step below); every `.tsx` artifact and safetensors file 0.2.1 wrote loads.
No public name of `truestar`, no signature, default, CLI command or CLI flag was removed or changed,
except:

- Names taken from other projects are renamed to Truestar names. The old names are removed, not kept
  as second names: code that uses one stops with an AttributeError or ImportError (the AttributeError
  names the replacement). Rename them in your code:

  | 0.2 | 0.3 |
  |---|---|
  | `@truestar.function`, `truestar.frontend.function` | `@truestar.native`, `truestar.frontend.native` (same arguments) |
  | `truestar.assert_close(fn, inputs, out)` | `truestar.assert_derived_close(fn, inputs, out)` (same arguments; the pytest fixture was already `assert_derived_close`) |
  | `truestar.ir.vmap(program, ...)`, module `truestar.ir.vmap` | `truestar.ir.batched(program, ...)` (same arguments), module `truestar.ir.batching` |
  | `truestar.ir.jvp(program, wrt, of=None)`, `truestar.ir.forward.JVP_RULES`, `jvp_rule_table()` | `truestar.ir.pushforward(program, wrt, of=None)`, `PUSHFORWARD_RULES`, `pushforward_rule_table()` |
  | `truestar.ir.jacfwd(program, wrt, of=None)` | `truestar.ir.jacobian(program, wrt, of=None, mode="forward")` |
  | `truestar.ir.jacrev(program, wrt, of=None)` | `truestar.ir.jacobian(program, wrt, of=None, mode="reverse")` (`mode` is required) |
  | modules `truestar.kernelbench`, `truestar.kernelbench_triton` | `truestar.kernelcases`, `truestar.kernelcases_triton` (same contents) |
  | IR op `custom_vjp`, `truestar.ir.custom_vjp.inline_custom_vjp` / `has_custom_vjp` | IR op `custom_grad`, `truestar.ir.custom_grad.inline_custom_grad` / `has_custom_grad` |
  | min cut recompute module `truestar.compiler.remat`, `apply_remat`, `cp.remat_summary`; codes `remat_mincut_plan` (TS1110), `remat_offload_plan` (TS1111) | `truestar.compiler.mincut_offload`, `apply_recompute_plan`, `cp.recompute_summary`; `recompute_mincut_plan`, `recompute_offload_plan` (same TS numbers) |
  | artifact extension `.tsx`; `truestar export --to tsx`; conform runtimes `tsx:reference`, `tsx:cpu`, `tsx:cuda`; conform format name `tsx` | `.tstar`; `--to tstar` (still the default); `tstar:reference`, `tstar:cpu`, `tstar:cuda`; `tstar` |

  Files are unaffected: a `.tsx` artifact or checkpoint written by 0.2 loads unchanged (the reader
  goes by the file's contents, not its extension, and reads a 0.2 `custom_vjp` node as `custom_grad`).
  New files are named `.tstar` in every example and default; rename old files only if you like.

- Pickled files are no longer read by default (TS1980): `truestar run model.tstar x.pt` and weight loads of
  `.pt` / `.bin` refuse them. Convert once with `truestar convert-weights x.pt x.safetensors
  --allow-pickle`, or opt in per file with `--allow-pickle` / `allow_pickle=True` (read in a separate
  process), or read the tensors yourself with `torch.load(path, weights_only=True)` and pass them or
  save them as safetensors. Inputs and outputs in `.safetensors` need nothing (docs/SAFE_LOADING.md).
  This refusal is a safety default and stays.
- A run checkpoint written by 0.2 (`step.save`) does not resume exactly on 0.3 (TS764: another step
  program wrote it). Load its weights and restart the optimizer with `step.load(path, weights_only=True)`,
  or finish the run on 0.2.
- `truestar.rlkernels.rl_mode`, `KernelTrace`, `RLModeError`, `RLKernelError`, `KERNEL_OPS` and
  `available` are gone (see Removed): use `truestar.onpolicy` with `CompiledExecutor(policy_invariant=True)`.
- Compile and tune caches from 0.2 are not reused: the first call of each program compiles again.
- Outputs move once where "One time bit changes" below says so; regenerate stored digests.

### Known issues

- S1 LLM training step: 12 of 16 rows lose to the best baseline, down to 0.62x.
- S2 CNN training, convolution backward and vision inference: 1 of 4 rows lose to the best baseline, down to 0.88x.
- S3 attention forward and backward: 4 of 50 rows lose to the best baseline, down to 0.79x.
- S4 decode attention and decode steps: 3 of 40 rows lose to the best baseline, down to 0.87x.
- S5 GEMM: 4 of 42 rows lose to the best baseline, down to 0.79x.
- S7 CPU executor: 4 of 4 rows lose to the best baseline, down to 0.26x.
- S8 mixture of experts: 1 of 24 rows lose to the best baseline, down to 0.94x.
- A1 cold compile and warm start: 4 of 8 rows lose to the best baseline, down to 0.57x.
- A float32 contraction whose output has more than 2^31 elements (an 8 GB float32 output) is outside the Lumen GEMM's 32 bit offsets, so that weight runs on Triton instead and its bits differ from smaller batches of the same model.

### New in 0.3

- Exact decision certificates (`truestar.decisions`): top k, argmax, routing and sampling decisions whose float64 margin is too small to trust are named and adjudicated, with a sampled audit mode (docs/DECISIONS.md).
- Error budget profiler (`truestar.errbudget`): the lowest precision format per layer that keeps a model inside a stated error budget, certified at the full budget (docs/ERROR_BUDGET.md).
- `truestar verify`: judges a kernel Truestar did not write (Triton, CUDA, others) against float64 with derived bounds; first divergence finder, bits gate, evaluation certificates and a CUDA to ROCm migrate check (docs/VERIFY.md, docs/BISECT.md, docs/EVAL_CERT.md, docs/MIGRATE_CHECK.md).
- Training rewind, branch and exact replay (`truestar.trainreplay`, docs/TRAIN_REPLAY.md); upgrade packs that move a model to a new Truestar version without revalidating it from scratch (docs/CHANGE_PACK.md).
- CPU referee for verifiable inference (`truestar.referee`, docs/REFEREE.md) and a GPU health audit by replay against a CPU twin (`truestar.gpuaudit`, docs/GPU_AUDIT.md).
- Safe loading: pickle refused unless opted in (read in a separate process), safetensors and npz inputs, a float64 check after every load (docs/SAFE_LOADING.md); `truestar.fit(callbacks=...)` with ready tracking sinks (docs/TRACKING.md); run manifests.
- On policy RL: `CompiledExecutor(policy_invariant=True)` gives trainer and sampler logits that are bitwise equal (`truestar.onpolicy`, docs/ONPOLICY.md).
- FP4 training: NVFP4 and MXFP4 linear layers with derived error bars on any device, including GPUs without FP4 tensor cores (`truestar.quant.fp4train`, docs/FP4_TRAINING.md).
- Quantized checkpoints: GPTQ (2, 3, 4 and 8 bit), EXL2, bitsandbytes int8, HQQ and Marlin weights import into one affine format with its own CUDA kernel (codes packed along the row, grouped scales, integer zero points on the tensor cores); quantized MLA projections in the native decoder; QAT and an own bit plane writer (docs/QUANT.md).
- Context parallel causal attention training, bitwise at cp = 1, 2 and 4 (docs/CONTEXT_PARALLEL.md); MoE expert parallel with a deterministic combine.
- Hugging Face coverage: more of the top 80 architectures import, and traced import works without torch.export (docs/MODEL_COVERAGE.md); Qwen3 Next cached decode, bitwise anchored hybrid decode and Falcon H1 on CUDA; flow matching and DiT recipe with Wan and LTX import.
- Export: Hugging Face LLMs and Qwen3.5 to ONNX and LiteRT with device checks (docs/EXPORT.md).
- Decode: half precision K chunks, GEMV and SwiGLU split paths and split K decode; float32 attention by three float16 split products.
- TPU: `truestar.tpu`, a hand written JAX integer version of the 19 cross vendor test cases (18 of 19 equal the RTX 5060 and Radeon 780M bits on a Kaggle TPU v5e; Truestar programs do not compile to TPUs, docs/TPU_BACKEND.md). sm_100 and gfx950 compile targets (compiled, not run).
- Every plain raise in the user facing packages names a TS code with a fix text (docs/ERRORS.md).

### Models, import and export

- ONNX: the float64 reading of an exported model rounds a Cast to float16 as the reference runtime does, and the `triu`/`tril` lowering refuses a symbolic diagonal by name instead of taking a dead branch (tests/test_onnx_cast16.py, tests/test_onnx_band.py).
- ONNX export lowers `triu` and `tril` to `Trilu` (opset 14+), so HF decoders with a symbolic sequence length (Llama, Qwen2 causal masks) export instead of stopping with TS1412. New test `tests/test_onnx_band.py`.
- Export: truestar export --to onnx writes opset 23 (Attention, RMSNormalization, RotaryEmbedding) and 27 (LinearAttention, CausalConvWithState) when the program has that structure, keeps every symbolic dim, and exports native functions without torch.export; LiteRT covers transformer and Gated DeltaNet / Mamba 2 models; a written .tflite can be checked on a Qualcomm AI Hub phone (TS1783 to TS1785). Fixed: mean/sum in deploy writers reduced every axis. Needs onnx 1.22 and onnxruntime 1.32 for opset 23 and 27 (older installs get opset 17, TS1780).
- Export: LiteRT linear attention is one WHILE loop by default (recurrence="unroll" keeps the steps, all on a phone NPU); LiteRT token ids are int32 (the S24 NPU now runs the embedding); HF decoders export to ONNX with a symbolic sequence length; Qwen3.5 and Mamba2 convolutions are CausalConvWithState at opset 27.
- Import: traced import without torch.export: models with a Python branch on a tensor value (Longformer, Qwen3 Next on transformers 5.0) import, every value read into Python a checked decision (TS1771 to TS1775); fixed size strided views as gathers; nan_to_num; HF top 80 coverage 60 to 70 (94.3% to 98.0% of downloads).
- Qwen3 Next cached decode at batch 8 on a GPU no longer stops with a KeyError: the GPU reference keeps the inputs of the compared convolution state (tests/test_hf_cache_batch_decode.py).
- Swin on transformers 5: expanding to a new batch symbol keeps the layout, and the verify sum bound uses the full expected squared partial sum.
- EXL2 float16 decode with rotary embeddings no longer stops with a ProgramMismatchError: attention rounds a 16 bit q, k or v computed inside the kernel to its stored precision (tests/test_quant_exl2_rotary_round.py).
- Quantized checkpoints: MXFP4, MXFP8 and NVFP4 checkpoints (compressed tensors and ModelOpt layouts) are read byte for byte; the Kimi uint8 packed 4 bit layout was refused with TS464 and is now supported. `model.half()` and `.to(dtype)` keep quantized and MX weights on their device (docs/QUANT.md, tests/test_quant_mx_ckpt.py).
- Transformers 5.25: Ergo, Beam, Mistral Large 4, Muse Spark, LFM3 and Kolibri 1.1 import; hub kernel linear attention and its cache path lower; HF top 80 on transformers 5.25.1: 74 of 80 (docs/MODEL_COVERAGE.md). A mixture of experts forward the MoE lowering does not know is refused (TS943), and a replaced expert or block forward is checked against float64 in its static form before it is trusted (TS944, docs/MOE.md).
- torch 2.14: the text importer reads a value taken from a tensor whether torch writes it as item or, after a retrace, as _local_scalar_dense, and reads torch 2.14's sym_ite(b, 1, 0) as the bool to int cast it replaces (any other sym_ite is refused), so models with a checked tensor value import on torch 2.14.1 as on 2.11.
- Compatibility: gpt_oss, qwen3_next and siglip2_vision import, compile and export on transformers 4.57.6 and 5.0.0 too (the 0.2.1 per family floors are gone).
- Import: DeepSeek V4, GLM 5 next and Qwen4 exp import (token sparse indexers adjudicated like the DSA indexers, tested with planted exact ties); a boolean mask built from sizes and weights folds to constant positions with a run time check; the traced import keeps nonzero and x[mask] at the traced count with a run time check; HF top 80 coverage 73 (98.8% of downloads).
- Export: `causal_conv_state` (Qwen3.5, Mamba2 and hybrid convolutions) lowers to ONNX CausalConvWithState at opset 27 and to its exact decomposition below it and in LiteRT; CoreML and ExecuTorch writers reduce a mean over the dims it names.

### Training

- Training: a single device `train_step` without clipping by norm and without loss scaling computes its
  gradient norm and non finite flag with row values stored by the update kernels (390 instead of 546
  kernels for the small flow transformer step on CUDA; parameters and optimizer state are the same
  bits; the reported norm adds the same sums in another fixed order). The step program, and so its
  checkpoint hash, changes: a 0.2 checkpoint of such a step is refused (TS764), and the message says
  how to resume: load it with 0.2, or `step.load(path, weights_only=True)` to keep the weights and the
  step count with new optimizer state.
- Training: a `layer_norm` without weight and bias over one fixed size last dim keeps its forward whole
  in the reverse pass (the fused layer norm kernel, which multiplies by the reciprocal square root
  where the lowering divided by the square root) and its backward is one kernel (new IR op
  `norm_rows_grad`): the small flow transformer step on CUDA goes from 390 to 347 kernels. The float32
  bits of such norms move (deterministic, float64 first call check passes, reruns bitwise equal);
  norms with a weight or bias are unchanged.
- Convolution: opt in Winograd F(2x2,3x3) input gradient for float32 3x3 stride 1 (`TRUESTAR_CONV_WINOGRAD=1`, default off), checked against a bound derived from the Winograd order; non float32 operands take the direct kernel.
- Training: CPU planning joins scalar reductions into row bundles and refuses fusing a stored with an unstored value of one storage (resnet18 bf16 SGD plan 335 to 316 kernels). Same bits.
- Training: `nn.cross_entropy` without label smoothing is one op (`fused_cross_entropy`), and a
  `train_step` whose loss reads a linear head's logits takes the head and the loss as one
  `linear_cross_entropy` (rows in blocks, classes in ascending chunks): the step no longer holds the
  [N, C] log probabilities, gather's zero fill and scatter_add (3 x 393 MiB at vocab 50304 and
  2 x 1024 rows). One time bit change: the loss and the head's gradients are summed in another fixed
  order (float64 first call check passes; loss and gradients within 1e-5 of torch float64; reruns
  bitwise equal; a row's loss and dx do not depend on the batch). Without `ignore_index` the rows of
  target -100 are left out, as torch's default. The step program and its checkpoint hash change
  (TS764 says how to resume a 0.2 checkpoint). TRUESTAR_LINEAR_CROSS_ENTROPY=0 keeps the head apart.
- Training: in a native `train_step`, `nn.cross_entropy` (no label smoothing) after a linear head becomes one fused linear + cross entropy step; a target outside [0, C) is refused (TS504) as before.
- Training: a batch norm's input gradient and its first stage sums run as one row program per (batch, channel) on CUDA (TRUESTAR_FUSE_SKIP=normfold or foldinline leaves them apart), same bits; a weight copy written to its old block is no longer taken for an in place write during capture (TS780).

### Kernels, runtime and GPUs

- Same bits mode (`same_bits=True`) is faster with the same output bits: a round once function falls back to float64 per value instead of per tile, half and float32 contractions take deterministic mode's tile on the same K walk, and several order free sums of a one row program run side by side; same bits training over a dynamic batch no longer stops with a ShapeError. PROVISIONAL speed from a short A/B on an RTX 5060 Laptop, not yet measured by the clean bench: the day one transformer forward about 3x faster in float32 and 2x in float16, its graphed training step about 2x.
- Keyed token sampling (`truestar serve`, onpolicy draws and the top p mask) computes its weights with the round once exp instead of NumPy's, so the same logits and key give the same token on every CPU (before, a host whose exp rounded differently could pick another token). Flush to zero changes results below about -708 (docs/SERVE.md).
- Default mode: no timing chooses bits. The library side of a float32 contraction (Lumen GEMM or the Triton launch) is fixed by a route rule on shapes, strides and dtypes, never timed and never read from the tune cache, and it does not depend on the row count; launch config searches time only parameters that keep the summation order. Bits no longer depend on the tune cache (cold, warm, cleared, older or TRUESTAR_TUNE=off) or on the batch size, up to the 2^31 element output limit under Known issues (docs/KERNEL_IR.md, docs/LUMEN.md).
- Round once exp, log, erf and tanh: elements a float32 pair evaluation certifies are computed that way, only the rest take the float64 sequence; bits unchanged (exhaustive sweep over all 2^32 float32 inputs on an RTX 5060 and a Radeon 780M, recorded in docs/data/roundonce_fast_sweep.json and keyed by the generated source and Triton version; docs/ROUND_ONCE.md). PROVISIONAL speed from a short A/B, not yet measured by the clean bench: round once exp and log kernels about 13x to 15x, round once attention 2.6x to 3.3x on an RTX 5070 Ti.
- Real GPTQ checkpoints: the loader drops the all zero biases that some exporters write for quantized linears the native model has no bias for (listed in `info.ignored`); a nonzero or NaN bias is still refused with TS1393 (tests/test_quant_real_gptq.py).
- `no_host_sync` also refuses `tolist()`, `numpy()` and `numpy.asarray` of pinned bytes that an asynchronous copy in the block writes.
- `no_host_sync` refuses a host read of pinned memory that an asynchronous copy in the same block writes.
- Shared memory fit for forced launch configs: a forced config over the GPU's shared memory drops pipeline stages only (tile, key block and warps stay as asked, same bits), so float32 split KV decode with head dim 128 runs on sm_120 (101376 B) instead of stopping with TS700; the config source reads "forced, fitted to shared memory (same bits)" (tests/test_shared_fit.py).
- graphed(): the warm up host read screen no longer counts an asynchronous copy into pinned host memory as a host read, so programs that carry sentinel flags record as one CUDA graph again instead of stopping with TS800; every real host read is still refused (tests/test_graph_host_reads.py).
- Turing (sm_75, T4) attention: forward and backward pick tiles that fit the 64 KB shared memory of sm_75 and are checked by the float64 first call check like any other config; sm_80 and newer keep their tiles and bits (tests/test_xvendor.py). New tests `tests/test_sm75_tiles.py`, `tests/test_t4_refusals.py`; docs/CROSS_CHIP.md updated.
- Torch free runtime on NVIDIA plans attention with the NVIDIA tile: `target_limits` carries the vendor, so `TRUESTAR_ATTENTION_F32=ieee` attention gives the same bits through the native runtime as through the torch path; the NVIDIA AOT path records its vendor, and a TS890 relief keeps an attention's BM and warps (fewer stages only). New tests `tests/test_nvaot_vendor.py` and an attention case in `tests/test_runtime_native.py`.
- Torch free runtime: compiling and launching kernels through the native runtime no longer imports torch (`f32_products` moved to `truestar.kernel.f32products`, which imports only `os`; the float32 x3 planner plans first and reads the attention switch only for an attention plan). New test `tests/test_runtime_torchfree_imports.py` blocks torch and checks every function that ran.
- Kernels over tensors past 2**31 elements: a Triton launch whose tensors reach that far runs the wide form of its program, every index source (program index, tl.arange, unrolled term index) in int64, so offsets no longer wrap (before: a row sum over a (65537, 32768) half tensor read row 65536 at offset -2**31). Same program, same bits as the narrow form; narrow launches unchanged (CODEGEN 24).
- Lumen strict float32 GEMM: big square schedules (16 x 8 and 8 x 16 register blocks with one operand set, SgemmConfig.prefetch) and int4 128 row tiles for M >= 256, same bits as the defaults, built but off (gemm_f32.BIG_SQUARE, quant.kernels.W4_BIG) until the locked pass times them.
- MoE: on GPUs where Triton has no tensor core dots (NVIDIA below sm_80, e.g. T4) the routed experts take a spill free FMA tile rule (the tensor core tiles spilled 21 to 70 KB per thread there); same kernels, slot order and bits.
- Lumen strict float32: a one thread per column GEMV for 1 to 8 rows and 8 row schedules, tried by the autotune for decode batches; the same ORDER_FMA bits as every other schedule, each GEMV proved by its own validator.
- Graphs: `truestar.l2_persist(program)` keeps a persisting L2 window over a graphed program's weights for a block (previous limit restored on exit and on an exception; TS803 names a graph recorded before the block); `TRUESTAR_L2_PERSIST=1` does it per replay. Same bits either way.
- Graphs: every CUDA graph recording pauses Python's cyclic garbage collector (torch 2.11 no longer collects before a capture), so a dead graph freed mid recording can no longer invalidate it; this was the intermittent cudaErrorStreamCaptureInvalidated of automatic graph replay after other GPU work in one process.
- Kernels (CODEGEN 24): a launch over tensors past 2**31 elements runs the wide form of its program (int64 program indices, aranges and unrolled term indices; strides keep Triton's typing), the same program and the same bits; smaller launches are unchanged. Kernel caches rebuild once.
- Lumen: Lumen softmax is again bit equal to the Triton route and runs instead of falling back; outputs unchanged.
- FP8 quantizers on sm_89 (R21-H8): every float8 activation, group, training and tensor quantizer and the NVFP4 E4M3 block scale rounds its float32 quotient onto the E4M3 or E5M2 grid before the cast, so the codes are the format's rule on every GPU (Triton 3.7 casts through float16 below sm_90, which double rounded next to the float8 midpoints on an L40S); the grid rule equals torch's cast for every float32 up to the format's largest value, both signs, in a CPU sweep of the rule, and the kernels are checked in Triton's interpreter and on GPUs (docs/QUANT.md, tests/test_fp8_cast_route.py). Codes on sm_90 and newer are unchanged.
- FP8 and FP4 quantizers keep a NaN input NaN (the saturating clamp turned it into the code of the largest value); in NVFP4 a NaN input gives a NaN tensor scale and an infinite input a NaN block scale.
- Below sm_89 the float8 training quantizers and the fp8, int4 and nvfp4 KV cache decode are refused with TS1890 before anything compiles, like the other FP8 kernels (on an A10G a Triton CompilationError escaped); int8 KV caches run there.

### Distributed and multi node

- Multi node jobs detect a hung rank: a rank whose heartbeat beats but that does no work (no kernel compiled, no program called, no meeting reached) for `TRUESTAR_HANG_TIMEOUT` seconds (default 1800) ends the job with an error; ranks meet before every parallel step and the store marks each attempt (docs/PARALLEL.md, docs/SWITCHES.md).
- Multi node jobs: ranks meet before the first step and send heartbeats, each restart attempt claims its own store key, suspended Windows ranks count as gone, and a job wide hang deadline ends a stuck job with an error (docs/PARALLEL.md, docs/SWITCHES.md).
- Multi node launch: every rendezvous, store and subgroup wait carries the job's deadline (new `--attempt-timeout`), and ranks exit when their launcher dies, so an unreachable rank 0 ends the job with an error instead of hanging it (docs/PARALLEL.md).
- Distributed: the reference interpreter's compute dtype and cond hook are per thread (two first call checks at once in one process no longer share them); `reference.COMPUTE_DTYPE` is read only, set it with `reference.set_compute_dtype`. A data parallel replica holds one gradient copy through the update; automatic CUDA graphs skip calls whose planned working set is over 1 GB; a causal `nn.TransformerBlock` keeps attention whole and differentiates it with the fused attention gradient; `truestar launch` resumes from the newest checkpoint every replica finished (`launch.last_complete`). Same bits.

### Verification and tolerance

- End to end check: a compiled output over its float64 bar that is accepted because it lies within the bound derived from the program is now named with a TS784 warning (DerivedBoundAcceptWarning, listed in derived_accepts); none is accepted silently, and the docs no longer promise a refusal the derived bound overrides. Program chains (compile_program of a program that splits into parts) now forward every compile option to each part, among them end_to_end, accept_ill_conditioned, same_bits and memory_budget, which a chain dropped before.
- Kernel check range overflow report: the trace skips uninitialized memory, widens inputs before the op runs and names the first op past the float32 range, so a float32 range overflow is reported as TS210 on every GPU (it read TS200 on the RTX 5060).
- Kernel check range model: a float32 cumprod that underflows to 0 (or to subnormals) and whose float64 prefix comes back is held to the float32 running product from there on, so a correct sequential kernel is ok (was TS200); NaN is refused where the cumprod model is an infinity; a cumsum's model is NaN only in rows where a tree scan can overflow both ways (tests/test_verify_range.py).
- Signed zero in min and max follows IEEE 754-2019 (-0 < +0; docs/IR.md): `maximum`, `minimum`, `fmax`, `fmin`, `amax`, `amin` and `relu` give +0 (max) or -0 (min) on a +0 / -0 tie whatever the operand or lane order, in ir.run, the kernel backends, the compiled executor and the float64 references. Bits move for zero ties only (torch keeps an operand there); NaN rules unchanged. CUDA (Triton) kernels still return +0 for some -0 results: open, the CUDA legs are strict xfails.
- Kernel check (`truestar kernel`, `truestar verify`, `assert_derived_close`): a cumprod or cumsum whose float32 running value leaves the range is held to its float32 range model (the infinity stays along the rest of the scan; the candidate may give that infinity or a finite value within the bound, an infinity of the other sign is refused); a cumprod element carries the error of its multiplies (was a 4 ulp rule); the absolute floor is taken over the elements the working dtype can hold (it was infinite for outputs whose float64 squares overflow). `truestar verify` runs inputs times 3 as a domain variant again. A correct sequential float32 cumprod on `torch.rand * 3` inputs was divergent and is ok; planted bugs on those inputs stay refused (tests/test_verify_range.py).
- Derived tolerance: the probabilistic tier of round to nearest running sums (sums, norms, float32 matmuls without TF32) takes a step deviation of u / sqrt 3, the kernel check's sum model (bounds of sum dominated float32 outputs up to 1.7x tighter; rigorous tier, TF32 and 16 bit tensor core products unchanged). Context parallel attention: the backward is judged from its own inputs (saved o and lse); an error planted at 1.5x or 10x of its derived bound is refused on o, dq, dk and dv (on every CPU: relative to the bound, not the clean error).
- Checks: a top k route is judged per compared pair band and its indices must be distinct and inside the row; the float64 sigma divides by the sample count as an IEEE quotient on CUDA (host and device held sigma agree for any sample count); folded tile checks use seeded operands with the call's exact strides.
- Checks: the tighter sum bound now judges only sums whose terms round at most once (a load or a product of loads); a sum of computed terms (an LSTM projection fused with its cell) keeps the fixed tolerance and the derived run that rounds every node, as before. A correct CUDA LSTM with proj_size was refused. No bit change.
- Checks: a sum of computed terms is judged by a term error model again (each term's own rounding, exp and sigmoid with their range reduction at (4 + |x|) u), so correct kernels like exp(100 x) inside a sum are no longer refused; no bit change.
- `fingerprint compare`: TS743 (exit 1) is raised only for the claimed rows, deterministic float32 with TF32 off (and the portable arm), between two files of the same Truestar version and commit; deterministic half precision and TF32 rows and files of different Truestar code are listed as TS746 and the claim line reads not tested (docs/CROSS_CHIP.md).
- Benchmark harness (scripts/benchspec.py, docs/BENCHMARKING.md): quotability rules. A row is quotable only with every required baseline side; for attention that is torch's default SDPA dispatch choice, the deterministic baseline and autotuned flex attention, while FlashAttention 2 and forced SDPA backends are optional and read not available only for an ImportError or torch's "No available kernel" (any other failure keeps the row PROVISIONAL). A row's start is judged by its own gate preflight; decode block rows carry an eager CUDA graph side; the per case host cap is recorded per row (at most 20 GB).

### Memory, CPU and compiler

- Compiled CPU kernels called from several threads at once: Truestar asks numba for a thread safe threading layer (TBB, then OpenMP); where only the workqueue layer loads, which aborted the process when two threads launched parallel kernels together, those launches now run one at a time (each still parallel inside) and TS1835 says so. The bits are the same on every layer (docs/BACKENDS.md).
- Memory plan: before a contraction or attention step's first launch, while its config still waits for a tuning search, the plan holds the largest workspace of the search's candidates (an upper bound, with a note); it was left out (a never launched program planned 2 to 4.7 MB short at 1024 x 1024 and 4096 x 512). Exact once the config is chosen.
- Memory plan: a plan made before a launch at a new size reads the library duel when it is already decided (in the process or in the tune cache) and plans that side, so it no longer depends on which side the first launch picked; memory_plan(inputs) reads the inputs' alignment (no aligned copy bound for an aligned input), memory_plan(dims) keeps that bound.
- Compiler: a program's own float dtype comes from its weights (params of rank 1 or more); inputs count only in a program without weights. The Falcon H1 cached decode step of a float64 model reads float32 SSM states larger than its weights, so it was taken as a float32 program and every float64 value in it became a float64 island; its CUDA cached decode now runs (testing_hf.LOWERED_CUDA_DECODE_GAPS is empty). A float64 contraction on CUDA (a real float64 island) now dots float64 operands into a float64 accumulator with one program along K (CODEGEN 23): before, its operands were converted to float32 and its first call check refused it at about 1e-7 (tests/test_nominal_state.py).
- Memory plan: a CUDA linear the duel gives to the library slot (Lumen float32 GEMM) is planned at what its call allocates (split partials, the row order copy of a left factor without a 2D view, a reshaped non contiguous residual, aligned copies when a storage offset leaves an operand misaligned; a program input, whose offset the plan cannot know, gets its aligned copy planned as a bound), so the planned peak equals the measured one again for planned buffers and stays an upper bound for any input; the whole reservation stays the bound before the duel. Host memory guards (compiler/runtime.host_room and the float64 derivation) read the process cgroup cap, v2 or v1, and take the smaller of it and the system free memory (a job under tsrun --mem 8G no longer plans for the whole box); the cgroup's inactive file pages count as room, as MemAvailable counts them.
- CPU: float64 programs run their contractions (matmul, linear, attention scores) and their 1x1, 3x3, 5x5 and 7x7 convolutions on the shared register tiles with eight float64 lanes (multiply, then a separate add, each sum in the loop nest order), where they ran the plain numba loops before. Same bits as before (no fused multiply add); the CPU kernel cache key changes with the cpu_shared.py digest.
- First call memory: float64 check copies widen on the host, compile warm ups use one element stand ins, a streamed check that runs out of device memory retries at a quarter block size and then hands the kernel to the host check; tests/test_memory_rows.py measures steady and first call GPU peaks of six rows against eager. Values and bits unchanged.
- Memory: when the GPU has no room for a folded tile's bitwise check, the default tile runs and nothing is recorded, so a capped first call no longer fails (inference and AdamW telemetry rows).

### Fixed

- Eager `ops.topk` (outside a compiled function) now gives the native tie order, the first k of a
  stable sort (SEM-TOPK-6, BUG-IDX-2 closed); it called torch.topk, whose order among equal values
  changed with the torch build and thread count.
- A dropped compiled program stayed in memory: the compile cache's program hash memo held a strong
  reference to each Program (until 65 piled up), and the compiled export executor kept every loaded
  artifact's program in a module dict. Each reload of a model kept a copy of its weights (about 10 MB per
  reload of a 1.3M parameter model). Both now let the program go; a runner still compiles once.
- CPU kernel bits depended on the machine: the generated CPU kernels called the platform's C library
  for exp, expm1, log, tanh, erf, sin and cos (the Windows C library's erf(-5.855) is -1.0 where
  glibc's is -0.9999999999999999, and glibc versions differ among themselves), so the CPU goldens
  changed between Linux and Windows and between Linux machines. These are now Truestar's own float64
  functions (kernel/cpu_math.py: correctly rounded IEEE operations and exactly derived constants;
  exp 0.51 ulp, expm1, log, sin and cos 1 ulp, tanh and erf 2 ulp against mpmath), the same bits on
  every x86_64 and arm64 system, recorded in new goldens checked on Linux and Windows. The vector exp
  of the flat CPU loops now gives these bits and runs on every 64 bit x86 and arm machine, not only
  Linux with glibc. The CPU goldens `elementwise/unary_random`, `elementwise/chain` and
  `general/tanh_sum` moved once; GPU kernels are unchanged. The log constants the importer and the
  optimizer schedules fold (ln 2, ln 10, ln pi, ln of a decay base) now come from exact decimal
  arithmetic too.

- Training steps whose linear weight gradient has a left factor stored [K, M] with more than 256 rows
  (dW = dY^T X on the Lumen library slot) summed in another order from the second call on: the first
  call copied the factor to row order, later bound launches read it in place. Every call now makes the
  same copy, so calls give the same bits from the first call on (tests: a transposed activation keeps
  row order bits on every call, K 512 and 1024). Digests stored from the second or later call of such a
  step move once, to the first call's bits.
- CPU kernels: `contract32` (the float32 store from the register tiles) refuses an output that is not
  float32; a float16 or bfloat16 output would have run past its buffer.
- CPU kernels: a kernel body without a parallel loop of its own compiles serial, with no numba warning.
- A folded tile's bitwise check that does not fit in GPU memory beside the program runs a slice of the
  batch at a time instead of skipping the check.
- Benchmarks: peak memory (A2) joins the bench gate, with raw peak rounds per side, the best PyTorch
  baseline per row kind and TS420 refusals scored as losses (docs/BENCHMARKING.md, Memory); the MoE
  bench runs 5 rounds by default, so a default run can be QUOTABLE; float32 attention rows whose flex
  baseline cannot compile record it as not available, not as an error; inference launch rows time eager
  with CUDA graphs and torch.compile max-autotune; the cold compile bench waits for its own child
  processes' GPU load to drain.
- Attention backward (head dim 128, bfloat16 and float16, causal): causally masked pairs add exact
  zeros, so a NaN or infinity in K or V at a masked position no longer reaches the gradients
  (tests/test_attention_grad.py test_d128_causal_masked_positions_do_not_leak_nan).
- Kernel cache: a new program whose key matches an existing file gets a file of its own instead of
  replacing the existing one, so a load can no longer run another program's kernel.
- Dtypes: complex and uint16, uint32 and uint64 tensors were computed wrongly without a warning in
  native functions and the importer; they are now refused with TS2190, an unknown dtype name with
  TS2191 and a non float `quantize_weight` input with TS2192 (docs/DTYPES.md).
- H100 (sm_90): every float8 `tl.dot` passes `max_num_imprecise_acc=0`. Triton defaults it to 2^30 on
  sm_90 only, so the FP8 matmuls summed their whole K loop in the reduced precision float8 accumulator
  and failed their check (3x to 6x the bound); they now accumulate in float32. The PTX for sm_80, sm_89
  and sm_120 is unchanged.

### Also in 0.3.0, merged after the release candidate

- Data parallel training with integer gradient sums: `ExactDataParallel` encodes each gradient onto an
  int64 grid every rank shares, so the summed gradient does not depend on the world size, buckets or
  collective order (docs/DISTRIBUTED.md, which also states what has run on GPUs).
- Divergence debugger: `truestar splice` finds the layer whose own computation diverges between two
  recordings, writes a one op repro script, and NaN and Inf provenance names the op (forward or
  backward) that made a non finite value (docs/DEBUGGER.md).
- Scatter add follows one documented order rule on every backend (docs/SCATTER.md).
- Docs: a tested first ten minutes walkthrough (docs/FIRST_TEN_MINUTES.md), the model families with a
  passing test (docs/MODEL_ZOO.md), a task index (docs/TASKS.md), a generated CLI reference
  (docs/CLI.md), more API reference pages (docs/api/), a dtype matrix (docs/DTYPES.md), an export target
  matrix (docs/EXPORT_TARGETS.md) and per op semantics (docs/SEMANTICS.md).
- Errors: most remaining uncoded refusals in the user facing packages now carry a TS code and a fix.
- Transformers 5.25: the cache keyword change is handled; new model families import (docs/MODEL_ZOO.md).
- arm64 CPU and Apple GPUs: one NaN rule for CPU kernels on x86 and arm64, a float to integer cast with
  the same values on every platform, and Metal fixes for subnormal inputs of log, sqrt and rsqrt.

### Faster, same bits

- Convolution backward on the native kernels: each call is planned once per signature and launches the
  cached Triton binaries directly; layout copies are one launch and one workspace; per tap weight
  gradients read operands through their strides with per layer tiles; tables tuned on an L40S.
- Routed mixture of experts: the CUDA plan is a stable sort and one Triton launch instead of about twenty
  torch ops; strict float32 experts take contiguous weight copies from 512 rows per expert and smaller
  programs on small grids; the TS1180 check reads a pinned flag, so the host no longer waits for the
  expert kernels before queuing the backward.
- Lumen float32 GEMM: schedules for Ada GPUs (fragment pipeline, big square and raster schedules), the
  strict autotune times on the GPU and adds small M and deep K blocks, and the prebuild validates and
  assembles schedules in worker processes (`TRUESTAR_LUMEN_PREBUILD`, procs by default; up to 8 workers
  per process, no CUDA context in them) started off the calling thread, which shortens the cold first
  call.
- Attention backward: head dim 128 tiles sized for a 3 stage pipeline and a cached shared memory lookup.
- CUDA graphs: output slots in a pool of their own when outputs are most of the working set (no output
  copy per call); a graphed training step reads a batch the caller passes in the same memory without a
  copy; replays parse the verify mode once and check and key their inputs in one pass.
- Looped tile kernels run their sums, maxima and minima in one chunk loop; column reductions run 4 rows
  per program; batch norm backward reads its gradient once.
- CPU executor: register tiles for the backward matmuls of a linear layer (packed float64 column panels,
  operands widened once), float32 weight gradients stored straight from the tiles, and convolutions
  with 8 output channels in the vector lanes and pixel pair tiles without bound checks inside the input.
- Fused linear plus cross entropy and the fused weight gradient and optimizer kernels choose their own
  tiles.

### One time bit changes

- CPU kernels with a NaN operand: x86 and arm64 now follow one NaN rule, so a NaN result can carry the
  input NaN's payload where it was the default NaN before (two conformance goldens moved, NaN payloads
  only; every other bit equal). A float to integer cast of an out of range value, an infinity or a NaN
  gives the same integer on every platform (docs/SEMANTICS.md, SEM-CAST-2).

- Mixed precision (bfloat16 and float16 autocast) steps with convolutions: their convolution gradients
  now run Truestar's native implicit GEMM kernels (compiler/conv_bwd.py: 16 bit operands, float32
  accumulation, one rounding) instead of the kernel rule path, a different kernel with a different
  summation order. The bits of every 16 bit autocast step with convolutions change once against earlier
  builds on the same GPU, and in the default (non portable) mode these gradients are no longer equal
  across GPU models, which the old path gave by accident; use portable tensor cores or the same bits
  mode for that. TF32 stays off in a mixed program, and operands stored in two dtypes keep the kernel
  rule (docs/SWITCHES.md, docs/TRAINING.md).
- Float32 attention with TRUESTAR_ATTENTION_F32=ieee: the torch free runtime and NVIDIA ahead of time builds (kernel/nvaot.py) now plan the NVIDIA tile, as the torch path does; before, both took the AMD tile on NVIDIA, so their bits differed from the torch path. The bits of AOT float32 ieee attention builds change once.
- Block FP8 (`fp8_e4m3:b128`): each 128 wide K step is added as acc = fma(dot * sa, sb, acc), a multiply and one fused multiply add instead of two multiplies and an add; one time bit change of block FP8 outputs (two roundings per step instead of three; the two scales are never multiplied on their own, so tiny scales keep their precision).
- Policy invariant executor (`CompiledExecutor(policy_invariant=True)`): every row reduction sum (norms, a softmax written out by an imported model) is now order free, so its bits no longer follow the row length or block width; imported Qwen3.5 and Qwen3 Next sampler logits are bitwise the trainer's after short prompts too (was 9 of 16 tokens for an attention only Qwen3.5 after a prompt of 7). Policy invariant outputs may move once against earlier 0.3 builds.
- Policy invariant attention (`CompiledExecutor(policy_invariant=True)`, `truestar.onpolicy`): each key block's softmax weights are now added by the order free fixed point sum (as in round once mode), so the row sum no longer follows the layout Triton picks for a kernel; trainer and sampler logits are bitwise equal for sliding windows too (window 5, bf16, 1 of 472 sampler tokens differed). The bits of policy invariant attention outputs may move once against earlier 0.3 builds.
- Convolution weight gradients (native CUDA kernels, compiler/conv_bwd.py): the split of the sum over (image, pixel) is now chunks of m whole images with m from one image's shapes and the dtype (sample split), instead of S <= 64 equal chunks that cut through images. The number of chunks grows with the batch, so a large batch runs wide, and a float32 weight gradient is bitwise the left to right sum of the gradients of its groups of m images (docs/INVARIANCE.md). Partials above 64 MiB run in passes of a running sum with the same adds. BIT CHANGE, one time: a float32, TF32 or 16 bit weight gradient changes bits exactly when its (chunk count, chunk length) for that batch differs from the old wgrad_plan's, which is most layers not in WG_FIXED_CHUNK (resnet18 at batch 32: l1, l2, l3 3x3 and the stem); it keeps its bits where the two agree, i.e. every WG_FIXED_CHUNK layer and any layer that runs one chunk both before and after (resnet18 l4 3x3 layers at batch 32). The input gradient keeps its bits; TRUESTAR_NATIVE_CONV_GRAD=0 (kernel rules) is unchanged. Program and cache hashes change with the source.
- Dynamic image sizes: conv and max pool over a symbolic height and width are Truestar kernels, bitwise the static compile (they were library ops, and the bitwise promise did not hold for them); pooling to one cell and a mean over the last two dims import as one mean (bits of imported classifier heads change once); LSTM, GRU and RNN over a symbolic sequence length import as one loop; TS1760 refuses a fallback step under bitwise_static, and TS1423 names a library step.
- Bits change once, symbolic shapes: a mean or sum over a symbolic dim now has the bits of the program compiled with that dim fixed. The mean divides its sum once by the exact element count (it divided by each size in turn), a reduction over a symbolic outer dim and static inner dims is one merged axis when the product stays within 16384 terms over the whole declared range (as a static compile merges it), and on CUDA a reduction over at most 8 terms of a symbolic size adds them first to last, as the static kernel does. `compile_dynamic(bitwise_static=True)` refuses a range across the merge cap with TS1429.
- CPU executor: float32 contraction bits change once. Every product of two float32 values is now taken exactly in float64 (operands widened, one rounding in the float64 add), so results are closer to float64 (max error over sum |a b| 2.3e-16, was 8.2e-9); the summation order is the same as before, and runs stay bitwise deterministic across threads and batch sizes. Kernel cache keys carry `cpu_product=v1`.
- Dynamic image sizes, part 2: grouped and depthwise convs are proven bitwise the static compile over a symbolic size; avg_pool2d (each cell's divisor computed in the kernel, static bits unchanged), adaptive average pooling to more than one cell and ceil mode pooling (where torch never drops a last window) are Truestar kernels over a symbolic size; a mean over two or more dims that are not the last two imports as one mean over their product; LSTM with `proj_size` imports at a fixed and a symbolic length. Bits change once on the static path for adaptive pooling to more than one cell and for those means (float64 checked).
- Bits change once (CODEGEN 22): every default mode float32 kernel that computes exp forms x log2(e) with log2(e) in two float32 parts and fma (rounded to nearest, unbiased) before exp2 (_ts_exp), instead of tl.exp's product with log2(e) rounded to float32 (0.22 |x| u low), so its bits move once; deterministic, float64 first call check passes, and exp over a wide band (near x = 44 too) is no longer refused by the lean check.
- Bits change once, imported linear algebra: eigvalsh, svdvals and the other Jacobi based ops import as native IR loops with no 64 row cap; the Jacobi runs small angle rotations until each matrix converges (a per matrix stop test, a derived sweep cap, TS505 when one does not converge) and orders the result with an odd even min/max network, so their float32 bits move once (float64 first call check passes; a batch gives each matrix's bits alone). An antialiased resize of a value just cast from float64 resizes the float64 value and casts after.

### Removed

- rl_mode removed: Truestar does not run inside PyTorch; use CompiledExecutor(policy_invariant=True) (`truestar.onpolicy`, docs/ONPOLICY.md). `truestar.rlkernels.rl_mode`, `KernelTrace`, `RLModeError`, the RL kernels, `truestar rlpair --kernels rl` and `scripts/bench_rlkernels.py` are gone; `rlpair` stays as the outside check.

## 0.2.1

- Attention: float32 attention forward defaults (head dim up to 64, prefill), new fixed tiles for deterministic mode (tuning off), forward rises from 0.62x to about 0.90x of deterministic SDPA for full masks and from 0.46x to 0.65x to 0.81x for causal; default tuned mode is unchanged; AMD keeps its tile.
- Models: DeepSeek V3.2 and GLM 5.2 import (DSA indexer, ties adjudicated per sequence).
- Compatibility: rows confirmed on the 0.2.0 wheel.

## 0.2.0

- Model coverage: 58 of the 80 most downloaded Hugging Face architectures import and match float64 (93.1% of downloads, was 42 and 80.0%). New: Qwen 3.5 MoE (Gated DeltaNet), image placeholder count checks (`torch._check` of an `.item()`), MLA head widths and multimodal rotary splits; `aten.broadcast_to` lowers as expand; ops whose output size is a count of their input (`nonzero`, `masked_select`) import as a chain of compiled programs.
- Quantization: NF4 and compressed tensors int4 weights with their own kernel and a derived bar; quantized routed and shared MoE experts; FP8 training GEMMs (`quant.fp8train`) with fused quantizers, all three GEMMs checked against float64 on the first step of each shape.
- Same bits across vendors: `compile_program(same_bits=True)` gives whole programs the same bits on NVIDIA and AMD (an MLP and a 2 layer transformer in float32, float16 and bfloat16 matched bit for bit on an RTX 5060 and a Radeon 780M, 0 fallbacks); portable tensor cores now run on AMD integer matrix instructions; round once attention.
- Training step: the AdamW and SGD momentum update fused into the weight gradient GEMM epilogue (gated on fpstrict); every contraction takes a K walk fixed by K and the weight, so rows are batch invariant in the default mode; a small row count rule for strict float32 contractions.
- CPU executor: register tiled contractions and convolutions, same bits; shared kernels compiled once and disk cached.
- Distributed: `truestar launch` with restart and elastic rejoin; replicas meet after their first call checks and carry one verdict (`ReplicaRefused`); pipeline stages over NCCL equal the one GPU accumulated step bit for bit.
- Data: on a Ryzen CPU the loader matches or beats `torch.utils.data.DataLoader` in 11 of 12 cells (median 1.62x samples per second).
- Docs: every public name that takes arguments has an Args section; tested tutorials for first steps, loading data, training options, debugging a step, Hugging Face checkpoints and quantized checkpoints.
- Fixed: a near tie route, pool winner or argmax decision is replayed and adjudicated again in every program that holds a quantized linear; compiled `select_scatter` and `slice_scatter` keep a bool mask bool, so an invalid input raises TS505 instead of a TypeError.
- Verification: CPU kernel references in torch (resnet18 b2 CPU 17.6 to 0.7 s); convolution references in one block (resnet18 b32 kernel checks 3.65 to 0.91 s); region derived bounds work on CUDA (they crashed on a device mismatch and refused correct fused weight gradient + AdamW kernels); verifier crashes are reported as TS1655.
- CPU executor: shared contraction kernels and tiled loops, 8 to 19x faster than before (resnet18 b1 145 -> 11 ms on OVH), same bits; NaN results canonical; TRUESTAR_CPU_TILE=0 restores the old kernels.
- Native export: `export(native_fn, args, "m.tsx", weights=["p"])` writes a `.tsx` from the native function's own IR with no torch.export, checked bit for bit against the native program, in float64 against its source run eagerly (the example and a second size per symbol), and optionally bit for bit under a compiled executor with its first call verified; `truestar export --weights/--size` (docs/EXPORT.md, Native models).
- Data and checkpoints: `step.save_async`, `step.save_replica_async` and `fit(async_checkpoint=True)` write checkpoints on a writer thread (state copied first, same bytes as the synchronous save); `truestar.interop.save_sharded` writes Hugging Face style sharded safetensors with an index that `load_weights` and the `safetensors` package read (docs/DATA.md).
- Export: `dynamic_dims` reaches into nested arguments by path (`extras.mask`, `pair.0`) and takes ranges (`("T", 2, 512)`, `--dynamic x:1=T[2..512]`); artifacts carry a device probe (file format version 2, version 1 files still read) and `load(path, executor=..., verify_device=True)` or `truestar run --verify-device` checks the loading device against it; a reader test loads committed version 1 and 2 files (docs/EXPORT.md).
- compat-matrix.yml: dependency version matrix (Python 3.10 to 3.13 crossed with torch, numpy, transformers, numba, onnx and mcp, 24 CPU jobs) and docs/COMPATIBILITY.md.
- Fixed: first call float64 check reads the saturated float64 mask constant like the kernel (11 Hugging Face models failed their first CUDA call); float32 kernels keep constants below the float32 normal range as float32; TS1597 no longer fires with torch loaded; debug_print has forward, batching and finite difference rules; dynamic shape config reuse keeps the default K walk (bits independent of SM count).
- truestar kernel: strict float32 policy (TF32 is TS1301, divergent; cuDNN TF32 off during the check), bounded exceedance (1 per million, 1.5x cap, tile edges strict, every excused element named), task degeneracy check (TS1302); held out METR false pass 3/42 to 0/42, KernelBench 7/109 to 4/105.
### Added

* Lumen, Truestar's own kernel language: an E0 core and an E1 backend that emits PTX for tile
  kernels, with a benchmark gate and a strided lane fallback (docs/LUMEN.md).
* Lumen decode attention, opt in (`TRUESTAR_LUMEN_DECODE=1`): grouped query decode on mma.sync
  with an ordered split KV combine in one launch, bitwise run to run and batch invariant, checked
  on every compile by a translation validator; Triton stays the default (docs/LUMEN.md, section 12).
* Torch free runtime, phases D0 and D1: `import truestar` and the torch free entry points never
  import torch (D0); a tensor runtime with its own Tensor, a ctypes CUDA driver, an arena and pool,
  DLPack exchange and Triton launches without torch (D1, EXPERIMENTAL: see Known issues;
  docs/RUNTIME_NATIVE.md, codes TS1590 to TS1597).
* ONNX import into the Truestar IR (one way): 64 op types, symbolic dims kept, shape arithmetic
  folded (TS1490, TS1491).
* Optimizers and layers: Adafactor with factored slots, param_groups by path; top k accuracy,
  precision, recall, F1 and binary AUROC metrics; Conv2d dilation, Conv3d, 1D and 3D pooling and
  adaptive 2D pooling; forward hooks on truestar.nn layers (`nn.hook`, `nn.capture`);
  `ops.debug_print` from compiled code; `ops.checkpoint`, gradient checkpointing of straight line
  code whose backward recomputes the region (gradients bitwise equal in float64).
* Transformer training step: gradient norm and non finite check in two kernels per matrix,
  attention backward dq from stored score gradients, embedding gradient as a row scatter
  (docs/TRAINING.md).
* Compiled mixed precision: measured on four models in both 16 bit dtypes, 16 bit values
  recomputed by their readers instead of stored (docs/TRAINING.md).
* Dynamic shapes in float16 and bfloat16: deterministic attention spells out its fused multiply
  adds (docs/DYNAMIC_SHAPES.md).
* `derive` refuses a nondeterministic reference with `NondeterministicReferenceError` (audit H2).
* Fair benchmark harness (scripts/fairbench): torch, JAX and TensorFlow XLA runners, one process
  per row on an idle GPU. Originality and naming audit scripts.
* truestar.models: more mixture of experts families, yarn and longrope rotary scaling, padding
  masks, Gemma 3 text from multimodal folders.
* truestar serve: fused paged attention that reads only each row's slots, pools updated in place,
  one CUDA graph per row count (TS1510). LoRA training steps replay from a CUDA graph; int4 weights
  decode by exact arithmetic.
* Linear attention: Triton kernels for per key channel decay (GLA, Kimi Delta Attention); CPU
  batched chunk products that keep the loop's bits.
* `truestar kernel`: exact arithmetic equivalence of two kernels over a finite field (TS1570 to
  TS1572).
* Data loaders: shared memory batch transfer for process workers.
* Fused cross entropy forward: one kernel per row, no materialized log_softmax.
* Verification cost: the float64 reference frees dead values, the error model memo is capped, and
  an Ozaki scheme II float64 matmul runs on int8 GEMMs (docs/VERIFY_COST.md). Derived tolerances
  use a two tier running bound for norms and sums; Lean proof T5 (running error bound of a
  sequential sum).

### Changed

* Every Triton launch pins `enable_fp_fusion=False`, so the bits no longer depend on which
  multiplies the compiler fuses for a given block size. float32 sqrt and div use correctly rounded
  `sqrt_rn` and `div_rn`.
* Cold compile: every kernel's Triton compile is prefetched in one pool, with one search per conv
  shape (measured only on a busy GPU so far, docs/COMPILER.md; no number is claimed here until an
  idle rerun). The fusion pass keeps each kernel verdict per root, so fusing the mixed precision
  ResNet-18 training step takes 21 s instead of 78 s.
* The w8 quantized kernel uses one K block for every batch size bucket (batch invariance).
* Environment fingerprints record the Triton FP fusion setting.
* CI: every Action pinned by SHA, inputs passed through env, write permissions scoped to deploy
  jobs, Dependabot for Actions, a TestPyPI workflow (manual), a ruff config.

### Fixed

* `derive(memo=False)` and `TRUESTAR_VERIFY_MEMO_MB=0` no longer falsely fail a correct sum after
  an upstream op (held out KB level 2 task 65); the clean pass sigmas of sums and norms are always
  kept.
* The divergent cutoff is never below the threshold, so correct bfloat16 and float8 results are
  not DIVERGENT. The 0.1 cap is hard for thresholds up to 0.05; new warnings TS016 and TS189
  appear when a noise floor alone admits an error over the cap.
* The tolerance cache sees closure, default and global state of plain callables (stale
  reference, audit H1).
* The runtime and Lumen codes TS1590 to TS1597 and TS1600 to TS1611 are registered; a test checks
  every TS code named in src.
* A CRT float64 mismatch (TS1435) in the reference einsum now warns and is counted instead of
  being swallowed.
* truestar check: a NaN or Inf where the reference has a number is reported as an infinite error
  (null with `nonfinite_mismatch` in JSON), no longer as a relative error of 0.0e+00.
* truestar check: a dtype conversion (`x.to("cpu", torch.float64)`) is no longer read as a branch
  on the dtype, so a broken copy is compared op by op and named.
* truestar check: a module that only amplifies rounding is reported SUSPECT TS015, no longer
  DIVERGENT TS010 (a conditioning test over 3 seeds; the evidence is in the layer's
  `ill_conditioned` field).
* truestar check: the op drilldown handles sparse tensors (compared by their dense values); an op
  whose comparison still raises is skipped with a note instead of failing the drilldown.
* Torch free runtime: a CPU `Tensor.numpy()` view keeps its buffer alive (it could read a pool
  block reused by another tensor, or memory a DLPack producer or `from_numpy` source had freed);
  a pool block used on a side stream (`record_stream`, launch stream passed to `empty`) is not
  reused before that stream's work is done.
* serve: a failure while sampling or in a listener fails only that request (logged, its stream
  ends); a crashed step ends every stream instead of leaving HTTP streams waiting; a temperature
  as small as 5e-324 samples the top token instead of raising. Non streamed failed requests get
  HTTP 500.
* serve paged attention: positions and table entries are bounds checked (TS1510 on the CPU and in
  the float64 reference; on CUDA an out of range row reads nothing and comes out NaN).
* A CUDA graph recording that fails for any reason restores the `update=` inputs to what the
  verified call wrote; automatic graphs return that call's outputs.
* rng: the Triton kernel failed to compile for randint with `high - low == 1` (an int argument of
  1 became a constant).
* ONNX import: opset < 13 LogSoftmax over a flattened tail is refused (TS1491) like Softmax; it
  was imported with per axis semantics.
* Tolerance cache key includes parameter and buffer state and the training flag; derivation
  clones inputs before each run; DIVERGENT_CAP is a hard ceiling (a 20% bfloat16 error was
  SUSPECT).
* randint with high 0 and the rng span when high is None; Muon's adam_lr_scale probe; serve
  rejects a NaN or infinite temperature and survives a crashed step; a failed graph capture
  restores tensor state; nearest upsample index arithmetic matches ATen; vector_norm p=2 near zero;
  folded contractions kept off the few SM path; tensor core exact blocks propagate NaN.
* `div_rn` with an integer shape divisor in generated Triton code.
* Mixed precision programs: a float constant declared 32 bits or wider saturates to float32, not
  to the 16 bit working dtype.

### Known issues

* Lumen is opt in (`TRUESTAR_LUMEN=1`) and falls back to Triton (TS1610) on most kernels:
  contraction and attention are not built, and since every Triton launch pins
  `enable_fp_fusion=False` its benchmark gate (docs/LUMEN.md) needs a re measure on 0.2.
* The torch free native runtime (`truestar.runtime` tensors, allocators, DLPack, CUDA driver,
  Triton launcher) is experimental: nothing in the compiler or executor uses it yet and its API
  may change.

## 0.1.1 (2026-11-25)

- `truestar conform serving` now says which package it needs: it requires `safetensors`, available as
  the new `serving` extra (`pip install "truestar[serving]"`). 0.1.0 failed with a bare import error.
- Tests that need optional packages (transformers, safetensors, ai-edge-litert, flatbuffers) skip when
  those are absent, so the suite passes on a plain install.
- README: new header and badges.

## 0.1.0 (2026-11-25)

First public release, on PyPI 2026-11-25. Built 2026-11-23 to 2026-11-24.

### Also in the published 0.1.0 package

These entries sat under "Unreleased" when 0.1.0 was cut (and under 0.1.1 afterwards), but the code
is in the 0.1.0 wheel on PyPI.

* Lean 4 proofs under proofs/ of the exact tensor core window, fixed order determinism and the
  digit split, with a generator for the constants they use and a test that checks the generated
  constants match the code (skipped without lake).
* Training features: Lion, RMSprop and Adagrad as native optimizers for train_step; step,
  multistep, exponential, polynomial, cosine restarts, one cycle and warmup schedules; BCE (logits
  and probabilities), L1, smooth L1, Huber, NLL, KL divergence and cosine similarity losses with
  log1p and softplus; truestar.optim.EMA inside the compiled step; gradient clipping by value and
  by 1 or inf norm; Xavier, Kaiming and truncated normal initializers with per parameter rules;
  truestar.nn summary and parameter counts; truestar.value_and_grad with has_aux.
* Compiled mixed precision training: compile(..., mixed=True) and train_step under autocast keep
  float32 islands for master weights, optimizer state and the loss, judged end to end by bars
  derived for the declared precision (TS1480, near ties TS1481, ill conditioned outputs TS1482), and keyed
  stochastic rounding for bfloat16 weights; L4 measurements in docs/TRAINING.md.
* Multi GPU: the fixed order scatter sum by all to all is the default (rank order fold then all
  gather, ring all reduce bytes, bitwise equal to the gather fold), gradient sync uses persistent
  padded bucket buffers donated to the reduction with a multi tensor write back, the exact tree
  leaf runs as a Triton kernel on CUDA (bitwise equal to the torch leaf, 29x faster at 1024 cubed
  on an A10G), and scripts/dp_scaling.py compares against torch DDP, FSDP2 and tensor parallel at
  1, 2 and 4 GPUs (docs/PARALLEL.md).
* Decode speed: fused MLA latent attention is the default compiled MLA decode (a shape it does not
  take is TS1460), and 4 bit KV caches run inside the compiled decode.
* Training step speed: a fused attention backward op (attention_grad), and CUDA graph replay of
  training steps that index with embeddings, the indices checked on every replay; the profiled 94M
  decoder step in docs/TRAINING.md.
* Convolution training speed: conv training kernels read contiguous GEMM operands (run time
  weights and small images relaid by shared copy kernels, stride 2 input gradients split by output
  parity), the relu gradient uses a scalar zero and a global pool's gradient is an expand instead
  of two matmuls, and the fusion pass undoes split points it no longer needs; resnet18 batch 32
  strict float32 step 41.2 to 24.4 ms on an RTX 5070 Ti with the same bits on every call
  (docs/COMPILER.md); test_remat budgets recalibrated.
* Matmul and decode speed with the same bits: constant float32 linear weights are prepacked as [K,
  N] at compile time, strict float32 tiles on 48 to 69 SM GPUs, a 16 row unsplit decode tile,
  deterministic K chunks of 512 fixed by K alone for K above 1024 (kernel CODEGEN_VERSION 7, so
  cached kernels rebuild), grouped query heads in one tile for quantized decode, shape only chunks
  that split short contexts; tests/data/contraction_defaults_70sm.json regenerated.
* opbounds.bound_softmax soundness fix: both exp errors count at 2 u per ulp and the sum at gamma
  over n - 1 roundings. A bound cross check against FPTaylor (pointwise first order worst case on
  a small kernel corpus, optimizer lower bounds that separate a definite BELOW from its gap) with
  a cached fixture, so CI checks it without FPTaylor installed; results in docs/TOLERANCE.md.
* truestar kernel held out evaluation (docs/KERNEL_CHECK.md): false pass and false fail rates on
  KernelBench and METR kernels with the protocol written before any run; NaN handling (TS202, now
  a warning when every finite element is right) and nondeterminism are their own verdicts, the
  lean verdict is on by default (TS1300) with reduced precision the source asks for named apart
  (TS1301); the derived tolerance uses a running error bound as the sound tier and the
  probabilistic bound only where its assumption holds; a wrong integer output is reported, and out
  of memory in a check raises instead of skipping a variant.
* Training step verification: the first call's end to end check judges training steps by the error
  bound derived from the program (compile(..., end_to_end='auto'|'bar'|'derived')), graphed in
  place training steps included; a training verification benchmark with fair configs and a Llama
  step.
* Packaging and compiler fixes: sympy is a declared dependency, truestar mcp serves both the mcp
  1.x and 2.x SDK server APIs (the <2 pin is gone), the stray file 0 is removed; float64 islands
  start only where the model declares float64 (train step lr and step inputs stay float32);
  constant tables are stored in their declared dtype, so float32 programs holding one export.
* torch 2.15 graphs import: torch.clamp's gradient at its bounds follows the installed torch
  (measured from its autograd), aten._assert_async checked at import (TS860 when it depends on an
  input); pyproject declares the tested range torch>=2.8,<2.16 (2.8 is the compat matrix floor; 2.11 and 2.15 have full suite passes).
* Real Apple M2 results (docs/METAL.md section 5): Metal contraction and attention kernels, order
  free sums, round once math, linear attention and orderprobe on Metal; no combined float64 copy
  off a device (MPS gave silent zeros); truestar conform coreml judges placement and numerics of
  saved Core ML runs (TS1160 to TS1168, P61, docs/COREML.md).
* Portable tensor cores: compile(..., portable_tensor_cores=True) gives float16, bfloat16 and TF32
  dot products the same bits on Ampere, Ada, Hopper and Blackwell (A10G, L4 and H100 measured
  equal), 2.1x to 3.4x faster than float32 without tensor cores (TS1330 to TS1333,
  docs/PORTABLE_TC.md).
* truestar export --to onnx, litert, coreml and executorch: the written file is run and verified
  in its own runtime, Core ML included on macOS (TS1410 to TS1419, docs/EXPORT.md).
* truestar serve: an OpenAI compatible LLM server whose answers do not change with batching, the
  prefix cache or chunked prefill, with truestar serve --check (TS1400 to TS1409, docs/SERVE.md).
* LoRA and QLoRA fine tuning (truestar.lora, docs/LORA.md): adapters on a Llama decoder, adapter
  files, merges and quantized base weights checked by code (TS1370 to TS1377).
* truestar.data: deterministic, resumable loaders (array, folder and file sources, sharding,
  workers) and checkpoint format v2 with an exact resume of the loader position and RNG (TS1380 to
  TS1389, docs/DATA.md).
* Native from_pretrained: truestar.models loads local Hugging Face decoder checkpoints into
  Truestar modules without transformers (TS1390 to TS1397, docs/MODELS.md).
* Dynamic shapes: one compile per declared dim range, checks per bucket, optional proof of bitwise
  equality with the static compile (TS1420 to TS1427, docs/DYNAMIC_SHAPES.md).
* Persistent verified compile cache: a warm new process reuses the verified program record and is
  accepted only on the recorded kernel binaries and output bits (TS1350 to TS1354,
  docs/COMPILER.md).
* Mixture of experts: Mixtral, Qwen3 MoE, OLMoE and DeepSeek V3 import, compile and train
  (`truestar.moe`, docs/MOE.md); near tie router report (TS1180 to TS1184).
* Multi head latent attention (`truestar.mla`, docs/MLA.md): DeepSeek V3 imports (torch.empty as
  NaN), latent KV cache prefill and decode with an absorbed decode proven in float64, TS1200 to
  TS1203.
* `truestar conform llamacpp` judges an official llama.cpp build against float64 per format and
  setting (TS1310 to TS1319).
* `truestar conform vllm` and `sglang`: GPU serving engines against float64 and against themselves
  (TS1320 to TS1329).
* Ordinary compiled CUDA calls replay from a verified CUDA graph from the second call at a
  signature (opt out with `graphs="off"` or `TRUESTAR_GRAPHS=off`).
* Speculative decoding bitwise equal to greedy decoding (`truestar.specdec`, TS705, TS706).
* Float64 islands for rotary angles in float32 programs (`Cfg(rope_f64=True)`).
* `sim:hexagon`, fitted to real Snapdragon NPU outputs (TS1140, TS1141).
* Mamba 2 SSD and Gated DeltaNet families lowered at import onto `linear_attention` (TS1150).
* Text, retrieval, speech and vision language coverage; image generation, detection and
  segmentation coverage; torchvision detectors refused by name (TS1260).
* Tree tensor parallel for any tp = W * 2^a; unequal data parallel batches and uneven reduce
  scatters refused (TS1210, TS1211).
* `scripts/audit_codes.py`: audit table of every TS code (raised, documented, tested, message grade).
* Clearer refusals: TS020 (model file functions), TS021 (fingerprint compare, conform get_kwargs),
  TS1022 (rotation steps), TS680 (ranks mode), TS821 (process group backend), TS1080
  (order_free_sum_cuda on a non CUDA tensor).
* Docs: Switching to Truestar (docs/SWITCHING.md) and a cookbook of ten CPU recipes (docs/cookbook/,
  examples/cookbook/), each run by tests/test_cookbook.py.
* Fixed: `memory_plan()` on programs with a gather (cross entropy) raised AttributeError.
* Fixed: spurious NumPy RuntimeWarning from the kernel check when both sides hold the same infinity.
* Fixed: FutureWarning from `TreeSpec.children_specs` on every export with torch 2.11.
* `pip install "truestar[mcp]"` now installs mcp 1.x; with mcp 2.x present `truestar mcp` serves the
  builtin transport instead of crashing at start.
* Coverage refresh to transformers 5.24: 28 current families (Gemma 2, 3, 3n, 4, Qwen3, Phi-4 mini,
  SmolLM3, OLMo 2 and 3, Granite, Cohere 2, GLM 4 and others, plus current vision encoders) import,
  compile and train equal to torch; the ops they need (`diff`, `floor`, `bucketize`, `std`, string
  conv padding and more); mixture of experts, chunked linear attention and chunked SSM models are
  refused by name with TS940, TS941 and TS942 (docs/MODEL_COVERAGE.md).
* `truestar.linattn.linear_attention`: chunked linear attention and state space kernels (Mamba 2
  SSD, Gated DeltaNet, lightning attention; Kimi Delta Attention and gated linear attention in the
  chunked PyTorch form), checked against a float64 sequential recurrence, deterministic across SM
  counts, with `chunk_invariance` and `chain_error` reports; codes TS1060 to TS1063; `truestar codes`
  sorts four digit codes by number (docs/LINEAR_ATTENTION.md).
* `truestar.assert_close(fn, inputs, out)` and `truestar.close_report`: test assertions with a
  tolerance derived per element from float64, a correctly rounded run and an error model of the
  dtype and device policy; no rtol or atol. pytest fixtures in `truestar.pytest_plugin`
  (docs/TOLERANCE.md).
* `truestar kernel ref.py cand.py` and the MCP tool `verify_kernel`: a kernel against its reference
  over shape, value, stride, dtype and repeat variants; codes TS200 to TS206 (docs/KERNEL_CHECK.md).
* `@truestar.verified_autotune`: Triton autotuning that checks every config against float64 and
  removes wrong ones (TS207).
* `truestar check --backward`: a parent whose float16 gradients are off only through ReLU masks
  flipping at near ties is SUSPECT with code TS185 and next action `accept_near_tie`, instead of a
  false TS180.

### Commands

* `truestar check model.py`: runs a PyTorch model on every backend on the machine (CPU, CUDA, ROCm,
  MPS, XPU), compares each with a float64 CPU reference, replays every module alone with reference
  inputs, names the first divergent module and ATen op, and writes a repro that needs only PyTorch.
* `truestar check --backward`: the same per module replay for gradients, plus gradient norm drift
  over training steps.
* `truestar record` and `truestar diff --replay`: store every module call with an environment
  fingerprint, replay it after an upgrade and classify each change as divergence, precision change
  (for example TF32) or noise.
* `truestar invariance`: does a row's result depend on the rest of its batch, with the op and flag
  involved.
* `truestar port`: does a second implementation compute the same model, with a weight inferred
  module map.
* `truestar export` and `truestar run`: `.tsx` artifacts written only when they match PyTorch at two
  batch sizes; `truestar run --executor` picks the reference interpreter or the compiled executor.
* `truestar fix`: verified remedies for a blamed op, and `--int8` precision plans in simulation.
* `truestar rlpair`: RL trainer versus sampler logprob mismatch, blamed to a module and op.
* `truestar backends`, `truestar codes`, `truestar mcp` (an MCP server with a tool per command).

### For AI agents

* `--format agent`: one versioned JSON document (`schema_version` 1) with stable `TS` codes, the
  blamed file and line, and `next_actions` with shell commands. Codes are listed in
  docs/AGENT_INTERFACE.md and by `truestar codes`.

### Libraries

* `@truestar.function`: typed shapes, loops and branches compiled from Python source.
* `truestar.torch_op`: native functions registered as PyTorch custom ops with no C++ toolchain.
* A shape typed IR with a `torch.export` importer, a float64 reference interpreter and reverse mode
  autodiff; a training stack on that IR.
* A loop level kernel IR with fusion, Triton (GPU) and numba (CPU) code generation, launch config
  autotuning and per kernel verification against float64 (on the kernel's own GPU for large kernels).
* `truestar.compiler`: the tensor IR lowered onto those kernels, with a compile report that lists
  every fallback and library kernel.
* `truestar.runtime`: CUDA graph capture with bitwise replay checks. `truestar.diag`: the layer
  behind a CUDA OOM and the rank behind a distributed hang.

### Added in the release candidate polish

* Code TS022 (`optional_dependency_missing`): the CPU kernel paths name the `cpu-kernels` extra
  when numba is missing instead of failing with a raw `ModuleNotFoundError` from a generated file.
  Custom ops keep their documented fallback to the reference interpreter, with TS022 in the
  warning.
* numpy is a declared dependency (the kernel layer imports it; a clean install with only torch
  failed to import `truestar.compiler`).
* Package metadata for an index release (classifiers, project URLs, readme content type, version
  read from `truestar.__version__`), a docs site config (`mkdocs.yml`, `.readthedocs.yaml`, a
  manual Pages workflow). Nothing was published.

### Known limits

* Not on PyPI. Requires Python 3.10 or newer (3.10 and 3.12 run in CI) and PyTorch 2.1 or newer.
* Tested on Windows with CPU and an RTX 5070 Ti, Linux CPU in CI, a Tesla T4, and hosted macOS
  runners for MPS. ROCm, Intel XPU and physical Apple hardware are not tested.
* The checkers replay modules in eval mode; training mode batch norm and dropout are not covered.
* The compiled executor is slower than eager on the MLP and the transformer layer in the benchmark
  (strict float32 contractions against cuBLAS).
* Each doc ends with a Limits section.
