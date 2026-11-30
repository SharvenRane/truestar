# Cost of float64 verification of a training step

Author: Sharven Rane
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
