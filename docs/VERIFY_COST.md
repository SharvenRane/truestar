# Cost of float64 verification of a training step

Date: 2026-11-25

The first call of a compiled training step is verified against float64: region checks, an end to
end float64 reference, and the bound derived from the program (docs/TOLERANCE.md: the reference, a
run with every op rounded to the working dtype, and 8 error model runs). Before this change the
first call of a resnet18 step at batch 32 took 1326 s and about 20 GB of host memory on the RTX
5070 Ti, and a later run of the same benchmark was stopped by the host for low memory.

Bench: `scripts/verifycost_bench.py` (one config per process, phase times, peak host resident set
from a 50 ms watchdog that ends the run above `--max-rss-gb`, peak GPU memory).
`scripts/verifycost_remote.py` runs it on a rented GPU. Tests: `tests/test_verifycost.py`.

## Where the memory went

* The error model memo (`derive(memo=True)`) kept one sigma tensor per aten call of the first
  error model run for the other 7: every intermediate of the step, the conv taps included. The
  step's IR values alone are 9.3 GB of float64 at batch 32 (live peak 1.5 GB), the memo more. On
  a 16 GB GPU it ran out of memory, the derivation retried without the memo, then fell back to the
  CPU with the memo, which is where 20 minutes and 20 GB came from.
* The CPU reference interpreter kept every value of the program to the end (the device
  interpreter already freed a value after its last reader).

## What changed

1. **The CPU reference frees dead values** (`ir/reference.py _run`), as the device one does.
   `return_all=True` still keeps everything. Same bits (test).
2. **The memo is capped** (`tolerance._Memo`, `TRUESTAR_VERIFY_MEMO_MB`, default 1024, and on a
   CUDA device at most a quarter of its free memory). Only contractions and reductions are kept
   (matmul, conv, sum, norms, softmax, var): their sigma costs several times the op. An
   elementwise sigma is a multiple of `|out|` and is recomputed. Calls past the cap recompute their
   sigma in each run from that run's own inputs, the rule `memo=False` already applies everywhere.
   The derivation is the same error model; sigma changes only by the size of the noise (relative
   1e-7), checked against the uncapped memo in the test. One exception to the cap: the sigma of
   a sum or a norm comes from the clean pass (its tier test needs the exact terms), so it is kept
   past the budget and under `memo=False` too; recomputed from a perturbed run it would see a
   constant as independent terms and falsely fail a correct kernel (held out KB level 2 task 65).
3. **Chunked partial sums in one batched matmul** (`tolerance._partial_sum_sigma_blocked`): the
   K / 32 chunk products of the two tier accumulation bound were a Python loop of small matmuls
   (651 calls were half of the CPU derivation's time). Now a block of chunks is one batched matmul
   and the running sums one cumsum that starts from the previous block's last sum (the loop's order),
   at most `SIGMA_BLOCK_ELEMENTS` (2**24) products held at once. Equal to the loop within 1e-14
   relative (test, random and constant terms, padding, broadcast batch dims).
4. **Reference contractions take `TRUESTAR_VERIFY_F64`** (`ir/reference._contract`): conv taps,
   conv input gradients, 2D matmul and linear on CUDA go through `kernel.reference.einsum64`, so
   with `crt` (Ozaki scheme II, docs/OZAKI2.md) or `sliced` a large contraction of a plain float64
   run uses the integer tensor core matmul. Under the error model and rounding modes the einsum
   stays an aten op so the mode still sees one matmul. Opt in, default native: see Results.
5. **Repeat verification is skipped** by the existing program records of the compile cache
   (truestar.compile_cache): a second process making the same first call on the same inputs
   replays it and accepts the recorded bits (`compile_cache: hit`, 1.3 s for a small conv net,
   and every `graph` row of the fair benchmark after its `plain` row).

## Results

PC: RTX 5070 Ti (sm_120, float64 at 1/64 rate), shared with other jobs; the batch 8 and 32 rows ran
while it was idle. Server: a Linux CPU server, 8 threads, a 16 GB memory cap when these rows ran (the
server's jobs now run under an 8G cap; the 8.4 GB batch 32 row would not fit it, so it was not
rerun). Verify is the end to end phase (reference, derivation, cut verdicts), region checks listed
apart.

What the columns compare. The "before" PC figure, 1326 s, is the whole first call as
docs/TOLERANCE.md measured it: `compile_program`, launch tuning and every check together, on a
fresh cache (that run left no results file). The "after" rows come from
`results/verifycost/pc_after.jsonl`, which times the two apart: `compile_program` took 246 to 296 s
(`compile_s`: Triton compiles and the conv algorithm search of a fresh cache, measured before the
0.2 cold compile prefetch, so not the 10.6 s or 21 s of docs/history/COMPILER_LOG.md and the CHANGELOG), and
the first call after it 187 s at batch 32 AdamW (`first_call_s`). Like for like, the whole first
call went from 1326 s to 477 s (290 s compile plus 187 s first call); the float64 verification part
of it is the 87 s verify phase. The 87 s is not comparable to the 1326 s on its own.

| run | before | after |
|---|---|---|
| resnet18 b32 AdamW, PC GPU | 1326 s compile plus first call, about 20 GB host (CPU fallback), pass, 6 weights by the cut | 290 s compile + 187 s first call, **87 s verify** + 2.4 s regions, **3.2 GB host peak, 6.4 GB GPU**, pass, 7 by the cut |
| resnet18 b32 SGD, PC GPU | stopped by the host for low memory (no verdict on this base) | 267 s compile + 218 s first call, **132 s verify** + 5.9 s regions, **2.5 GB host, 5.7 GB GPU**, pass (0 derived accepts) |
| resnet18 b8 AdamW, PC GPU | not measured | 23 s verify, 2.9 GB host, 4.0 GB GPU, pass |
| resnet18 b2 AdamW, PC GPU | | 7.3 s verify, 2.9 GB host, 3.5 GB GPU, pass |
| resnet18 b2 AdamW, server CPU | 60.8 s verify, 11.1 GB peak, pass | 61.0 s verify, **5.6 GB**, pass |
| resnet18 b8 AdamW, server CPU | killed at 15 GB after 5.2 min | 301 s verify, **5.6 GB**, pass |
| resnet18 b32 AdamW, server CPU | killed at 15 GB after 17.5 min | 2556 s first call, 1602 s verify (8 error model runs of about 190 s each on 8 threads), **8.4 GB**, pass |

Per error model run at batch 32 on the GPU: about 10 s (ref 1.8 s, rounded run 2.3 s).

Verdicts: the 8 mlp and tel configs of the fair benchmark (AdamW and SGD, plain and graph) pass as
before with 0 derived accepts; resnet18 AdamW passes as before. Which weights go through the cut
verdict differs (6 against 7): the before run derived on the CPU and the after run on the GPU, whose
random streams differ. `tests/test_trainverify.py` (the injected bug refusals), `test_tolerance.py`
and `test_ozaki2.py`: 109 passed.

CRT for the reference contractions: not the default. Its threshold (`SLICED_MIN_WORK`, 2**30
multiply adds) is above every conv tap of resnet18 (largest 4.1e8), the weight gradient taps
contract three letters (not its form), and only the 2 plain runs of the 11 could use it; the
measured cost is the error model runs. On an H100 native float64 is faster anyway (docs/OZAKI2.md).

On a CPU only machine the step is now memory bounded (8.4 GB at batch 32, from more than 15 GB at
batch 8) but not fast: 27 minutes, nearly all of it the 8 error model runs (one normal draw per
element of every intermediate, about 190 s a run on 8 threads). The fast path is a CUDA device.

Not done: the Modal L4 before and after runs of batch 32 were lost (the local client's own timeout
ended both before they printed), so there is no dedicated GPU number; the PC rows above ran while
its GPU was idle.

## Memory bound (2026-11-28)

The 94M Llama step (`scripts/bench_train_llama.py --preset 94m`, batch 8) still did not fit: on the
PC its derivation ran out of GPU memory twice, fell back to the CPU and peaked at 29 GB of host
memory in 4091 s; on a 16 GB laptop the process died with an access violation inside the sigma of
a contraction. Two causes. The derivation held about ten float64 copies of the step's outputs
(weights and AdamW moments: 2.26 GB a copy at 94M): a widened master copy of the inputs, a copy
for each run, the reference, the rounded run, the rounded run's own inputs, the sum of squares, a
full second reference run, and two error model runs' outputs at once. And the sigma of a
contraction built several output sized temporaries for every chunk of 32 terms (the logits matmul
alone is 268 MB a temporary in float64).

What changed (`truestar/tolerance.py`):

1. **Sigma in blocks.** `_partial_sum_sigma` splits the output of a contraction into tiles (rows of
   x, columns of y) whose float64 working set stays within `TRUESTAR_VERIFY_BLOCK_MB` (default
   256); inside a tile the chunks run one by one with the running sum and both bounds updated in
   place. Row heavy sums and norms (`_running_sigma`) go through in row blocks the same way. The
   TF32 and split K terms reuse the sum of squares the tier test computes.
2. **Fewer held copies.** Each run gets fresh float64 inputs widened from the caller's (exact, so
   the same values), the rounded run's outputs are kept in the working dtype when that holds them
   exactly, the second reference run keeps only the places where it differs, each error model
   run is accumulated into its own output tensors and dropped, and sigma is computed in place. A
   CUDA derivation whose held tensors would take more than a quarter of the free device memory
   keeps them on the host (`TRUESTAR_VERIFY_OFFLOAD`, auto; the runs stay on the device and their
   outputs are used on the host with the same IEEE arithmetic).
3. **Noise drawn ahead.** On the CPU the normal draws (one serial mt19937 stream) are most of a
   derivation. Every error model run after the first draws the same shapes, so a second thread
   draws them ahead from the same generator, at most `TRUESTAR_VERIFY_PREFETCH_MB` (64) waiting;
   the generator state is saved before each draw and restored when a run leaves the plan, so the
   stream is exact. `TRUESTAR_VERIFY_NOISE=fast` (opt in) draws other numbers of the same
   distribution from counter keyed PCG64 streams on several threads: deterministic for a seed
   whatever the thread count, verdicts and errors the same on the cases below, worst ratios and
   counts of elements over their bound move with the noise.
4. **TS1650 instead of a fault.** `derive` refuses at once when the host cannot hold four float64
   copies of the outputs and one of the inputs, checks the host memory left after every large op
   result (`TRUESTAR_VERIFY_RESERVE_MB`, default 1024) and the process growth
   (`TRUESTAR_VERIFY_MEM_MB`, default no limit), and turns a failed CPU allocation into
   `VerifyMemoryError` ([TS1650] verify_out_of_memory). The compiled runtime lets it through: the
   first call says the derivation does not fit instead of faulting or deciding by the weaker fixed
   bar. A CUDA out of memory error still falls back to the CPU as before.

Verdicts: the default noise is the same stream, and on the 14 cases of the verdict comparison
(conv net AdamW and SGD steps with and without an injected wrong scale, the tiny Llama AdamW step
with and without a shifted moment, matmuls of random and constant terms, a float16 accumulation
fault, batched matmul, a linear layer missing its bias, sums of a constant and of random terms)
every verdict, error, worst index, count of bad elements, worst ratio, RMS ratio and sigma is
bitwise the same before and after, also with a block budget small enough to tile every
contraction and with the prefetch queue at one draw. Tests: `tests/test_verifymem.py`.

Measured on the PC CPU (8 threads, shared with other jobs), the step of
`bench_train_llama.Llama(512, 2 layers, ffn 1408, vocab 4096, seq 256)` at batch 4 (10.6M
parameters), derivation only:

| | before | after (exact noise) | after (fast noise) |
|---|---|---|---|
| derivation peak growth | 3.5 GB | 1.5 GB | 1.5 GB |
| error model run | 7.9 s | 6.9 s | 2.8 s |
| derivation | 70 s | 62 s | 34 s |

An error model run without any normal draws takes 1.5 s here: the serial generator is the
remaining cost of the exact stream on the CPU. The fast path for a big step is a CUDA device,
which the held tensors on the host now make fit.

The 94M step itself on the PC (RTX 5070 Ti 16 GB, under the GPU lock, GPU idle, exact noise):
`PYTHONPATH="src;scripts" python scripts/verifycost_bench.py --model llama --preset 94m --batch 8
--device cuda --max-rss-gb 16`.

| 94M Llama step, batch 8 | before | after |
|---|---|---|
| first call (compile, derivation, verdict) | 4091 s | 329 s |
| derivation | ran out of GPU memory twice, finished on the CPU | 262 s, on the GPU throughout |
| error model run | | 30 s |
| peak host memory | 29 GB | 11.7 GB |
| peak GPU memory | out of memory on 16 GB | 13.0 GB |
| verdict | pass | pass |

On the L40S (dev record, 2026-12-16, 1500 MHz lock, `TRUESTAR_VERIFY=first+project`,
`--device cuda --max-rss-gb 28`, [data/owed07/](data/owed07/verify_94m_l40s.json)), the first call and
how many projected kernels the first call accepts or defers to later calls (row 04-04):

| step, batch 8 | first call | derivation | peak host | projection: accepted / deferred | verdict |
|---|---|---|---|---|---|
| 94M Llama, AdamW | 317 s | 179 s (33 derives) | 11.1 GB (6.1 GB GPU) | 5 / 43 (48 later checks) | pass |
| resnet18, AdamW | 47 s | none | 3.5 GB (0.5 GB GPU) | 15 / 4 | pass |

A kernel is deferred when its largest residual on the first call is over the projection threshold
(on the 94M step every deferred linear sat at 3.6e-05 to 5.0e-05 against thresholds near 3.0e-05;
on resnet18 four late convolutions, 1.2x to 1.7x over); a deferred kernel is checked on later calls.

The live peak of torch's CPU allocator during the derivation of the small MLP step of
`tests/test_verifymem.py` (allocation and free events from the profiler, the same every run;
the resident set depends on the C heap): 12.1 float64 copies of the outputs before, 7.9 after.

## Out of commit on Windows (2026-11-28)

The SmolLM2-360M serve warm up and the 94M Llama step died on a 16 GB laptop with an access violation
(0xC0000005) at `c10.dll+0x8EC04`, inside `alloc_cpu`. The cause is the CPU allocator of torch
2.11.0+cu128 on Windows when the system is out of commit memory (RAM plus page file): for blocks of
16 to 200 MB it writes to a segment whose commit failed. With nothing but torch, under a job object
limit of 3 GB, copies of 16, 24, 32, 120 and 200 MB end the process (24 and 120 MB: traced to a
write fault at that same instruction);
copies of 1, 6, 400 and 800 MB raise `DefaultCPUAllocator: not enough memory`. The allocator also
commits about 1.4 times what is asked for blocks of 11 MB (1144 MB asked, 1604 MB committed).

* `kernel.verify.commit_guard` asks Windows what is left to commit (and the job limit of the
  process) before a float64 check copies or computes 4 MB or more on the host, and raises TS1650
  below `TRUESTAR_VERIFY_COMMIT_RESERVE_MB` (768): an error with the numbers, not a dead process.
* The reference interpreter widens or moves a parameter at its first reader and frees it after its
  last, on the CPU and on a device, so the float64 copy of a model is never held whole. Same bits.

Tests: tests/test_commit_guard.py (the first one exits with 0xC0000005 on the code before).

## Cold compile and first call verification (2026-11-28)

`scripts/profile_first_call.py` times every kernel layer check of a cold first call and its parts
(the float64 reference, the size compare, the derived and magnitude second measures, the lean
test); `scripts/bench_compile_cold.py --src name=path ...` runs several source trees interleaved,
one new process and one empty cache per round, under the GPU lock. Before = b0f3017.

What the profile found (RTX 5070 Ti under the GPU lock, idle, float32):

* **A convolution's reference ran in dozens of blocks.** The float64 reference of a kernel is
  evaluated in blocks so that no intermediate passes `GPU_CHUNK_ELEMENTS`. The size estimate
  (`reference._peak_elements`) counted, for the outer sums of a convolution's chain (channels and
  both taps), the iteration space of the inner sum with the out channels as well (batch x out
  channels x in channels x pixels x taps), although the interpreter evaluates the whole chain as one
  einsum of the gathered input and the weights (`Evaluator._chain`) and never builds it. At batch 32
  resnet18's 27 checked kernels ran 1816 gathers and 2217 einsums. The estimate now follows the
  chain to its product and counts its operands: one block per convolution. The reference is the
  same float64 math; blocks change only which outputs one einsum computes.
* **A CPU kernel's reference used NumPy for everything.** The NumPy gathers and einsums of a
  convolution run on one thread: resnet18 at batch 2 on the CPU spent 17.6 s of a 30 s first call in
  kernel references. A CPU kernel of at least `CPU_TORCH_MIN_WORK` (2**20) now takes the torch
  interpreter on the host (the one a CUDA kernel uses), with the NumPy chunk size and the Windows
  commit guard asked first (`kernel.verify.commit_guard`): 0.7 s for the same checks on 2 threads.
  `TRUESTAR_VERIFY_DEVICE=cpu` keeps its meaning (always NumPy); small kernels keep NumPy.

Results, medians of interleaved rounds (5 for inference, 3 for the training step), every round a
new process with empty Truestar and Triton caches; every tree and round bitwise equal:

| workload | first result before / after | verify before / after | of which kernel checks before / after |
|---|---|---|---|
| resnet18 inference, batch 32 (fair benchmark row) | 9.07 / 7.97 s | 4.67 / 1.96 s | 3.65 / 0.91 s |
| resnet18 AdamW step, batch 32 (fair benchmark row) | 67.2 / 65.4 s | 11.2 / 6.0 s | 9.6 / 4.4 s |
| MLP 1024-2048-2048-1000, batch 64 | 1.48 / 1.49 s | 0.15 / 0.15 s | |
| encoder layer d256, batch 8 | 1.29 / 1.29 s | 0.19 / 0.20 s | |
| Llama style decode step | 3.62 / 3.60 s | 0.18 / 0.17 s | |

Against the fair benchmark (FAIR_BENCH_2026_11, same models and batch, cold first result):
resnet18 inference torch.compile max-autotune 51.3 s, default 7.3 s, JAX 2.2 s; resnet18 train
max-autotune 153 s, default 37.8 s, JAX 5.2 s. Truestar's 37.2 s of that report (31.9 s of it
launch tuning) was before the 11-25 prefetch; at the same commit as "before" above it is 9.1 s.

The resnet18 AdamW step is still refused by its own first call check, before and after alike
(kernel `%4.conv1.weight_new`, the conv weight gradient of the stem): a verdict this work does not
touch. Its cold first result is 65 s, of which tuning searches 41 s (32 s of it Triton compiles of
181 candidates that the prefetch does not reach: the backward pass starts after a step the dry run
stops at) and verification 6 s. That is the next cut.

Tried and not shipped: Triton compiles in worker processes (Triton's front end, the AST walk, held
the GIL for 9.2 s of the batch 32 profile). The workers' binaries were not found under the key the
process computes, so every compile ran twice: resnet18 batch 32 first result 14.2 s against 8.0 s.
Removed.

## Projection checks (2026-12-05)

Plan 0.4 item 3. Code: `src/truestar/kernel/projcheck.py`, wired into `CompiledKernel.check` and the
kernel launch paths (`kernel/compiler.py`), the recompute loop (`compiler/runtime.py`) and
`train.Trainer`. Tests: `tests/test_projcheck.py`, `tests/test_checks_later.py`. Bench:
`scripts/projcheck_bench.py`, rows in `results/projcheck/`. Every switch below is off by default, and
with all of them off nothing runs and no bits change: the default first call verification is the one
described above, and every compiled program is checked against float64 on its first call in each
process.

### The rule

A projection of a GEMM's error `D = C - A B` onto a random vector r sees `D r`, a weighted sum of a
row's errors, never the largest one. Truestar's first call check judges every element (its bar, the
rounding bound of a float32 sum, and the sign test TS960). So a projection is only a prefilter: it
may accept a kernel only where an argument shows that every element would pass the full check, it
defers to the full float64 reference everywhere else, and it never refuses anything on its own.

**When the prefilter accepts** (`TRUESTAR_VERIFY_PROJECT=accept`), all of these hold, and only then:

1. The kernel is one plain contraction, `out[b, m, n] = sum_k a[...] b[...]`, every index a plain
   axis, no epilogue (the product half of a fused weight gradient update counts, as the full check
   splits it). Anything else defers with reason `not_gemm` (and is not counted).
2. TF32 is off for float32 operands (else `tf32`).
3. Every value of A and of B is finite and an integer multiple of a power of two, `2**ga` and
   `2**gb`.
4. The exact product needs at most `2**23` units of the grid `2**(ga+gb)` per element, bounded in
   O(n^2) as `min(max_i sum_k |A'_ik| max |B'|, max |A'| max_j sum_k |B'_kj|)` (`2**52` for a float64
   output), and the grid lies inside the output format (at or above `2**-149` for float32). Then
   every partial sum of every correct float32 accumulation, in any order, split or fused, and of the
   float64 reference, is an integer on the grid below `2**24` units: exact. Else `range` (short
   integers, too many of them) or `float` (general float data).
5. Every output value is finite and on that grid (else `mismatch`: the full check decides).
6. The exact modular check passes: `C' r == A' (B' r)` modulo `p = 2**61 - 1` for 2 vectors r drawn
   uniformly from the field by a seeded generator (`TRUESTAR_VERIFY_PROJECT_SEED`, mixed with the
   kernel name and shape); when the integers could reach `2**61` also modulo `2**31 - 1` with 4
   vectors.

**Stated miss probability.** If `C' != A'B'` and every `|D_ij| < p`, some row of D is a nonzero
linear form over the field, which vanishes for exactly a fraction `1/p` of uniform vectors; with t
independent vectors the chance that every one misses is at most `p**-t`: `2**-121.9` with the
defaults (`2**-124` for the second prime, which covers `|D_ij|` up to `2**92`; larger integers defer).
The bound holds for any fault that does not depend on r (a bug, not an adversary that reads the
seed). Measured with the prime 31: an off by one element was missed in 1/31 of 6200 seeded runs with
one vector and 1/961 with two, within 4.5 standard deviations (`test_miss_probability_measured_with_a_small_prime`).

**Why an accept means the full check passes.** Given `C' == A'B'`, C is the exact product and so is
the float64 reference; every element's error is 0, inside the elementwise bar, inside the sum
rounding bound (at least one ulp) and with nothing for the sign test to find. The tests run the full
check on every accepted case and it passes; on seeded faults (an off by one, a half, a sign flip, a
large element, a row) the prefilter never accepts and the verdict equals the full check's alone.

**Why a float GEMM never accepts.** (a) k projections of a row of N errors leave a null space of
dimension N minus k, so error rows exist with every projection 0 and an element as large as one
wants. (b) A randomized accept (dense Gaussian vector g: chance at most `sqrt(2/pi) tau / T` that a
row with an element over its bar T projects within tau) needs every element's bar, and the bar of a
float32 sum needs `(A**2)(B**2)`, a GEMM as costly as the reference. Its O(n^2) lower bound keeps
only the drift term `lambda (u / sqrt 3) sqrt(K / 3) |c_ij|`, which goes to 0 with the element. (c) The
sign test reads every element. Measured below: with the true bar the chance bound per vector is 0.01
to 5 on the median row; with the O(n^2) lower bound it is 6 to 29,000, above 1 on 58 of 64 resnet18
rows and on 99.6% or more of the rows of every Llama GEMM. So every float GEMM defers (reason
`float`), and the first call cost is cut only for integer valued GEMMs.

The integer path where an exact contraction is natural is the sliced float64 reference itself
(docs/SLICED_F64.md): with `TRUESTAR_VERIFY_PROJECT` not off, the `int_mm` engine's int64 sum of
each digit weight is checked by the same modular check, every entry covered (the existing 64 row CPU
comparison stays); a differing residue is confirmed by an exact int64 CPU product before TS1085 is
raised. The Triton engine adds the digit sums inside its kernel, so it is noted as not checked.

### Checks beyond the first call (opt in)

* `TRUESTAR_VERIFY_SAMPLE=rate` (0 to 1, default 0) and `TRUESTAR_VERIFY_SAMPLE_SEED`: a later
  call of a verified GEMM kernel is picked with that probability by a generator seeded with the seed
  and the kernel's key, and gets the float projection: `res = C R - A (B R)` with a block sign
  matrix R (`TRUESTAR_VERIFY_PROJECT_K` blocks, default 8). Two screens decide whether the call goes
  on to the full float64 check of that call: the worst case every correct GEMM satisfies in any order
  (`gamma_K(2**-23) |A||B||R| + u_out |C||R|` plus the float64 evaluation error of the projection) and,
  for float32 operands without TF32, lambda standard deviations of the random rounding model of the
  sum bound (computed in O(n^2) from `A**2 (B**2 |R|)` and `C**2 |R|`). A consistent call runs on; an
  inconsistent one runs the full check, which refuses a wrong result (`KernelMismatchError`) or
  passes it. `graphed()` refuses a replay while the switch is set (TS800), as for
  `TRUESTAR_VERIFY=all`.
* `TRUESTAR_RECOMPUTE_HASH=1`: a later call of a program with recompute steps (docs/MEMORY.md)
  keeps a sha256 of each value a recompute replaces, where a check run would copy it, hashes the
  recomputed value and refuses a difference (TS1950, `RecomputeHashMismatchError`, nothing
  returned). No copy is held, so the memory plan stands; the cost is reading each recomputed value
  twice, on the host. Without it a later call with a corrupted recompute returns wrong numbers
  (`test_recompute_hash_catches_a_corrupted_later_recompute` shows both).
* Checkpoint canaries: `Trainer.save(path, canary=batch)` runs the step once on the batch from the
  saved state without applying it and stores a sha256 of every output (the loss, the gradient norm,
  and each new param and optimizer state, so one per layer) with the batch, the learning rate and
  where it ran (executor, device, torch and Truestar versions). `Trainer.load(path,
  check_canary=True)` reruns it before restoring anything: other bits are TS1951 naming the outputs,
  a checkpoint without a canary or recorded elsewhere is TS1952 (bits are claimed only for the same
  executor, device and versions, so no comparison is made there rather than a false alarm). The
  `.tstar` checkpoint format already carries a sha256 per tensor for storage faults; the canary
  checks the computation, as a decoded picture hash checks a decoder.

The opt in `accept` mode skips a kernel's own float64 reference where it accepts; the program's
region and end to end float64 checks still run on that first call. Making any of these checks the
default is an owner decision ("Checking beyond the first call": opt in first, default only after the
overhead is measured on the ranking machine); none of them stands for a new process.

### Measured (CPU dev box only, not a ranking number)

Box F, a 16 core CPU shared with other jobs (load average 37 to 68 during these runs, NumPy's BLAS on
16 threads, torch on 4), 2026-12-05. `full f64` is the float64 product `A @ B` alone, the least the
kernel check's reference computes (its whole check also computes the squares' product and the sign
test). Projection times include both screens; `bare` is the residual `C R - A (B R)` alone. C is
torch's CPU float32 GEMM of the float32 operands. Rows: `results/projcheck/cpu*.jsonl`.

| GEMM (M x K x N) | full f64 s | projection k = 5 / 8 / 10, s | prefilter | stat screen | chance bound, true bar / O(n^2) bound (median row) | rows above 1 with the O(n^2) bound |
|---|---|---|---|---|---|---|
| resnet18 b32 stem weight gradient, 64 x 401,408 x 147 | 17.3 | 2.60 / 1.87 / 2.02 | defer (float) | 0.011 | 0.010 / 6.2 | 58 of 64 |
| resnet18 b8 stem weight gradient, 64 x 100,352 x 147 | 3.84 | 0.42 / 0.34 / 0.43 | defer (float) | 0.02 | 0.016 / 10 | 58 of 64 |
| the b8 stem shape with int8 values | 4.73 | 0.75 / 0.75 / 0.66 at k = 8 | defer (range) | | exact integer product checked by the modular check in 0.45 s, an off by one caught | |
| 64 x 4096 x 147 with int4 values | 0.18 | 0.10 / 0.12 / 0.12 | **accept (exact)**, miss `2**-122` | | modular check 0.045 s | |
| 94M Llama b8, block 0 q, k, v, o: forward, input and weight gradient (12 GEMMs, 4096 x 1024 x 1024 and 1024 x 4096 x 1024) | 0.06 to 0.18 | 0.11 to 0.46 at k = 8 | 12 defer (float) | 0.10 to 0.23 | 0.19 to 0.45 / 674 to 1,400 | 99.7% to 100% |
| 94M Llama b8, block 0 gate, up, down (9 GEMMs, with 2816) | 0.11 to 0.21 | 0.19 to 0.44 at k = 8 | 9 defer (float) | 0.12 to 0.22 | 0.23 to 0.84 / 723 to 5,850 | 99.6% to 100% |
| 94M Llama b8, head forward, input and weight gradient (vocab 8192) | 0.32 to 0.47 | 0.50 to 1.03 at k = 8 | 3 defer (float) | 0.10 to 0.20 | 1.0 to 5.0 / 446 to 29,000 | 99.6% to 100% |
| 94M Llama block 0 q forward, operands rounded to int8 values (K 1024) | 0.12 | 0.23 at k = 8 | **accept (exact)**, miss `2**-122` | | modular check 0.17 s, an off by one caught | |
| the same, int4 values | 0.07 | 0.16 at k = 8 | **accept (exact)**, miss `2**-122` | | modular check 0.20 s, an off by one caught | |

Accept and defer: all 27 float GEMMs deferred (reason `float`); 0 of 27 clean float GEMMs reached
the full check through the screens (largest statistical ratio 0.23, largest worst case ratio
`2.5e-4`); every integer valued GEMM whose exact product fits accepted (3 of 3, and the compiled
kernel below); int8 values at the stem's K (`100,352 * 127**2` units at batch 8, far past
`2**23`) are not exact in float32 and defer (`range`). The batch 32 integer rows did not finish on
the shared host (the process ended without output while 3 GB of the 30 GB were free) and are not
reported.

The bare residual against the float64 product, on Gaussian float64 operands, best of 3
(`scripts/projcheck_bench.py --bare`, `results/projcheck/cpu_bare.jsonl`): 0.11 s against 13.5 s on the
resnet18 stem shape (122x; an earlier run of the same code gave 0.14 s against 7.7 s, 55x: the float64
product of this skinny shape runs far below the BLAS peak on the loaded box, so the ratio moves with
the load; the plan's internal estimate was about 58x), 0.042 s against 0.102 s on a 4096 x 1024 x
1024 Llama shape (2.4x), 0.056 s against 0.56 s on the head shape (10x). The screens cost more than
the residual (they read `|A|`, `|B|`, `A**2` and `B**2`): 0.94 s, 0.31 s and 1.03 s there, so on this
CPU a screened projection of a Llama shape is slower than a float64 dgemm.
On a GPU whose float64 runs at 1/64 of float32 the balance differs; that measurement is owed on the
L40S (OWED_GPU.md).

Compiled CPU kernels (numba, `results/projcheck/cpu_shadow_kernels.jsonl`): a float 4096 x 1024 x
1024 GEMM under `shadow` spent 0.38 s in the prefilter (defer) and 0.50 s in the full check. An int4
valued 4096 x 1024 x 1000 GEMM: full check 0.90 s with the switch off; under `accept` the prefilter
accepted in 1.17 s and the full check did not run. On this box the exact modular check (NumPy limb
products) is slower than the float64 check it replaces at this size, so `accept` does not pay here.

One observation outside Truestar's kernels: on the head weight gradient, torch's CPU float32 GEMM
has an element 1.56 times the sum rounding bound the full check would hold a Truestar float32 sum
to (its blocked order is not the order that bound models); the Truestar kernels are not affected.
