# truestar serve: an LLM server whose answers do not change with batching

> History: the dated log this page held until 2026-11-28, kept as written (measurements, design notes, decisions). The current guide is [../SERVE.md](../SERVE.md). Numbers here are from their dates and may be superseded.

> Note (2026-11-28, R1-4): the Triton launches this document times now pass `enable_fp_fusion=False`. Their bits are rechecked by the GPU tests on the release branch; the timings below were measured before the pin and are not remeasured.

Author: Sharven Rane. First written 2026-11-24.

Code in `src/truestar/serve/` (model, engine, check, http, cli), tests in `tests/test_serve.py`,
GPU measurements by `scripts/bench_serve.py` (Modal L4). Codes TS1400 to TS1409.

## Why

vLLM 0.34.0 and SGLang 0.5.23 both give a request other bits when it is batched with other requests,
when its prefix comes from the prefix cache, and when its prompt is prefilled in chunks
(`truestar conform vllm/sglang`, docs/CONFORM_SERVING.md). Each change is small
and starts at a near tie, but greedy text changes, and a sampled request with a fixed seed is not
reproducible: the answer depends on who else was using the server. `truestar serve` is a small server
built so that cannot happen, and checks it bit for bit.

## What it is

```
truestar serve [--preset tiny|bench] [--device cpu|cuda|reference] [--port 8000] [--chunk N]
               [--no-prefix-cache] [--max-batch 32] [--max-rows 512]
truestar serve --check [--device cpu|cuda] [--format agent] [--json out.json]
```

* **Model.** A Llama style decoder (RMSNorm, rotary positions, grouped query attention, SwiGLU, untied
  head) built from a config in code with weights from NumPy's PCG64 generator: nothing is downloaded,
  and the weights are the same bits under every torch version. Presets: `tiny` (vocab 320, width 64,
  2 layers) and `bench` (vocab 8192, width 512, 4 layers, 8 query and 2 KV heads, MLP 1408; the decode
  benchmark's shape in docs/LLM.md). Tokens are UTF-8 bytes (ids 0 to 255); no tokenizer download.
* **One step program.** Every token is a row of a paged KV cache step,
  `step(ids [N,1], pos [N,1], slots [N,1], table [N,M], k_pool, v_pool)`, imported through
  `torch.export` with symbolic `N`, `M` and pool size, and compiled once by `compile_program` in
  float32 with `deterministic=True` (on `cuda`, or on `cpu` through numba), or run by the float64 IR
  interpreter (`--device reference`). A prefill is several rows of one sequence, a decode one row, so
  any mix of prefills, prefill chunks and decodes is one call. Each layer writes all rows' K and V into
  the pool before any row reads, so the rows of one prefill chunk see each other.
* **Continuous batching.** Each step takes one row for every running decode, then fills the token
  budget (`--max-rows`, and `--chunk` with chunked prefill) with prefill rows, first come first served.
  New requests join as soon as a sequence slot and their KV blocks are free; finished ones leave at
  once. The row count is padded to a power of two with rows that write to scratch slots, so the
  compiled program meets at most 10 row counts (all run once at start up, `Engine.warmup`).
* **KV blocks and the prefix cache.** A request reserves blocks for its prompt plus `max_tokens` at
  admission (no preemption). A full block is keyed by the chained hash of every token up to its end;
  a new request reuses the cached blocks of its prompt (leaving at least one prompt token to compute)
  and only computes the rest. A block nobody holds stays readable until it is reallocated, least
  recently released first.
* **Sampling.** Greedy is the first index of the largest logit. Sampled requests (temperature, top p)
  draw by inverse CDF with the uniform `uniform01(seed, i, 0)` for the request's i-th generated token:
  the IR `multinomial` scheme (docs/LLM.md, Sampling), keyed by the request's seed and the token index
  only, never by the batch slot, the step or the chip. Logprobs are a float64 log softmax of the float32
  logits by `logprobs_device` (engine.py): Truestar's round once exp and log (kernel/roundonce.py,
  no library exp) and a pairwise sum over the vocabulary padded to a power of two, the same operations
  in the same order on a CPU, a CUDA GPU and an AMD GPU, so equal logits give equal logprob bits on a
  CUDA server and a CPU one. On CUDA with Triton a step that reports logprobs runs it as one kernel
  (serve/logprob_kernel.py: greedy token, normalizer and top logprobs per row, one read back).
* **HTTP.** Standard library `ThreadingHTTPServer`. `POST /v1/completions` (prompt as text or token
  ids, `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `logprobs` 0 to 20, `stream`),
  `POST /v1/chat/completions` (`messages`, `max_tokens` or `max_completion_tokens`, `logprobs`,
  `top_logprobs`, `stream`; a plain `<|role|>` template), `GET /v1/models`, `GET /health`. Streaming is
  server sent events ending in `data: [DONE]`. `usage.prompt_tokens_details.cached_tokens` reports the
  prefix cache. A parameter the server does not implement is refused by name (TS1404) unless it has
  its default value (`n: 1`, `frequency_penalty: 0`, ...), never ignored. A sampled request without a
  seed gets one, returned as `truestar.seed` with TS1405, so it can be replayed exactly.

## Why the answers cannot change

A row's arithmetic does not depend on the other rows of its call:

1. **Matrix products per row.** In deterministic mode no contraction splits K, and without split K a
   row's result is bitwise independent of the row count and of the launch config (docs/KERNEL_IR.md,
   6b). Norms, rotary positions and the SwiGLU are elementwise or per row.
2. **Attention over the row's own slots, in a fixed order.** Since 2026-11-25 attention is one fused
   kernel (`truestar.serve.paged`, the IR op `paged_attention`): one program instance per (row, KV
   head) reads the row's blocks through its table row, block 0 to block `pos // block`, with an
   online softmax (running max, sum and weighted sum) whose loop count and block shapes depend on the
   row alone. Blocks past the position are not read; reading them would change no bit (an all masked
   block keeps the running max, scales by exp(0) = 1 and adds exact zeros), which is what the first
   design did by attending over all `M * block` slots of a fixed width table. Padding rows write
   only to scratch slots.
3. **The cache holds the same bits.** By 1 and 2, the K and V of a position are the same bits whether
   they were computed alone, batched, in a chunk, or by an earlier request that shared the prefix. So a
   cached block is exactly what the request would have computed, and so is every later row.
4. **Keyed draws.** The sampler sees the same logits and the same uniform, so it picks the same token.

Attention therefore costs what the row's own length costs, not `max_len`. The table is still
`M` blocks wide (one compiled shape per row count), but only the blocks a row needs are read.

## The guarantee test

`truestar serve --check` (and `tests/test_serve.py::test_guarantee_and_float64_on_cpu`, and on CUDA
`test_guarantee_on_cuda_and_cpu_agree`) runs two requests, one greedy and one sampled with a seed,
both 24 tokens with the top 3 logprobs, in six scenarios and compares tokens, logprobs and top
logprobs with `==` against the alone run:

| scenario | what changes |
|---|---|
| alone | nothing: the baseline |
| batched with 7 others | 3 requests arrive with it, 4 more join at steps 2, 4, 5 and 9 while it decodes; greedy and sampled, prompt lengths 2 to 40 |
| prefix cache on | an earlier request with the same 19 token prefix ran first; 16 tokens come from the cache |
| chunked prefill (5 tokens) | its prompt is prefilled 5 tokens per step |
| batched, chunked (3 tokens) | both |
| batched, prefix cache, chunked (3 tokens) | all three |

Then the float64 check: the same greedy request through the float64 reference server (the same step
program in the IR interpreter) must give the float32 server's tokens (a difference is accepted only at
a near tie, relative gap below 1e-3), and the reference server must equal a plain causal forward of the
whole text with no KV cache at all (tokens equal, logprobs within 1e-9).

Tests that prove the tests work:

* `test_a_batch_dependent_step_is_caught`: a step whose logits move by 1e-6 times the row count (what
  split K or a batch dependent kernel choice does elsewhere) fails the batched scenarios (TS1401) and
  passes the alone one.
* `test_a_prefix_cache_keyed_without_tokens_is_caught`: blocks keyed by position only (another
  prompt's block is reused) fail the prefix cache scenarios and not the chunked one.

## Results (2026-11-24)

Tests: `tests/test_serve.py` 11 passed and 1 skipped (CUDA) on the local CPU, 12 passed on a Modal L4 (8 min 45 s, the CPU compile under numba dominates).

Local CPU (numba executor, `tiny`): all 12 scenario runs bitwise, float64 check agrees (float32
logprob error 2.5e-6, reference against no cache 1.1e-14), 0 fallbacks.

Modal L4, torch 2.11 (`scripts/bench_serve.py --hf`, raw numbers in
`docs/data/serve/l4_2026-11-24.json`):

| check on cuda (`tiny`) | result |
|---|---|
| `serve --check`, compiled, deterministic | TS1400 and TS1408: all 12 runs bitwise; float64 greedy tokens equal, float32 logprob error 6.7e-6 |
| planted: the same step compiled with `deterministic=False` (split K allowed) | TS1401: 10 of 10 non alone runs differ, from the first token (batched, prefix cache, chunked all break) |
| planted: attention sized to the batch's widest sequence instead of the fixed `M` | TS1401: the prefix cache runs of the greedy request differ from the first token (on the numba CPU executor the same change stays bitwise: its sums run sequentially, so trailing zeros change nothing) |
| cuda against the numba cpu executor, the same two requests | tokens equal for greedy and for keyed sampling; logprobs not bitwise, largest difference 5.2e-6 |
| `bench` preset, 64 greedy tokens against a teacher forced float64 forward | tokens equal, logprob error 3.1e-5 |

Both planted rows are why the design has its two rules: deterministic mode, and the fixed table width.

Throughput, `bench` preset, B requests of 32 prompt tokens, 64 greedy tokens each, all submitted at
once, median of 3 runs after warm up. "Request 0" says whether the first request's tokens and
logprobs are the bits it got at batch 1.

| batch | method | tokens/s | ms per step | request 0 vs alone |
|---|---|---|---|---|
| 1 | truestar serve, compiled cuda, deterministic | 74 | 13.6 | bitwise |
| 1 | truestar serve scheduler, eager PyTorch step | 145 | 6.9 | bitwise |
| 1 | eager PyTorch generate (static batch, dense cache) | 179 | 5.6 | bitwise |
| 1 | Hugging Face `generate` (sdpa), same weights | 143 | 7.0 | bitwise |
| 8 | truestar serve, compiled cuda, deterministic | 494 | 16.2 | bitwise |
| 8 | truestar serve scheduler, eager PyTorch step | 959 | 8.4 | tokens equal, logprobs differ |
| 8 | eager PyTorch generate | 1362 | 5.9 | tokens equal, logprobs differ |
| 8 | Hugging Face `generate` | 1027 | 7.8 | tokens equal, logprobs differ |
| 32 | truestar serve, compiled cuda, deterministic | 1628 | 19.1 | bitwise |
| 32 | truestar serve scheduler, eager PyTorch step | 2624 | 11.8 | tokens equal, logprobs differ |
| 32 | eager PyTorch generate | 5626 | 5.7 | tokens equal, logprobs differ |
| 32 | Hugging Face `generate` | 4337 | 7.4 | tokens equal, logprobs differ |

Reading it:

* **The guarantee is the benefit, speed is the cost.** Only the compiled deterministic step keeps
  request 0's bits at batch 8 and 32. Every eager path, including Truestar's own scheduler with the eager
  step, changes the logprobs once the batch grows (TS1409 for the baselines), as vLLM and SGLang do.
* **It is slower, 2.4x at batch 1 and 3.5x at batch 32 against the eager generate loop.** Per step the
  compiled call costs 13.6 to 19 ms against 5.6 to 5.9 ms. Known parts: every row gathers its whole
  `max_len` cache per layer (the price of the fixed width), the gather and pool write are index library
  steps with device side index checks (docs/LLM.md, paged decode: 1 to 2 ms more per token than dense
  on a 5070 Ti), no split K for small M, each step returns new pools (value semantics, no in place
  update), and the host builds the rows in Python. The step was not profiled per kernel on the L4.
* vLLM numbers (docs/CONFORM_SERVING.md) are for context only: a different
  model and setup, not comparable to these rows.

## Speed (2026-11-25)

Profiled on the 5070 Ti and an L4. The first design's step, against eager PyTorch, lost time in: every
row gathering its whole `max_len` cache per layer (index_select of the pools, then a masked attention
over 128 slots), each call returning new pools (the auto graph copied both 11.8 MB pools in and new
ones out), the program's automatic graphs covering only 8 of the 10 row counts, and the host building
rows in Python lists and taking a float64 log softmax row by row (1.5 ms of a 4.2 ms step at batch 32
on the 5070 Ti). Changes:

* **Fused paged attention** (serve/paged.py, IR op `paged_attention`, TS1510): Triton on CUDA, numba on
  the CPU, a float64 reference in the IR interpreter; region checked on the first call like every
  library step; table entries and positions index checked on the device. The planted "attention sized to
  the batch's widest sequence" departure no longer changes any bit: the kernel never reads past a row's
  position.
* **Pools updated in place**: the pools are slot major `[P, L, HKV, HD]`, each layer writes at
  `slot * L + l` of the pools seen as one axis, and the runner calls `update={4: 1, 5: 2}`: the
  `index_copy` steps write only the new rows into the caller's pools (`last_update_inplace` on CUDA).
* **One CUDA graph per row count**: the CUDA runner replays `compiled.graphed(update=...)` (every row
  count, recorded after its verified first call, checked bitwise). A runner owns its pools, so engines
  sharing a runner run one at a time.
* **Vectorized host**: rows, slots and table rows as numpy columns, only the rows that sample are read
  back, and `logprobs_rows` takes the float64 log softmax of all of them at once. Every row runs the
  same elementwise operations and its own pairwise sum, so its bits equal the one row call
  (tests/test_serve_paged.py checks vocab 7, 320, 1000 and 8192; tests/test_serve_logprobs.py checks
  rows alone against rows in a batch, NumPy against torch, and CPU against CUDA).

Modal L4, `bench` preset, B requests of 32 prompt tokens and 64 greedy tokens, median of 5 runs, one
session (scripts/bench_serve.py):

| batch | truestar serve, 2026-11-25 | first design (same session) | eager PyTorch generate | ratio to eager |
|---|---|---|---|---|
| 1 | 1.57 ms per step, bitwise | 2.00 ms | 3.86 ms | 2.5x faster |
| 8 | 2.40 ms, bitwise | 2.84 ms | 4.05 ms | 1.7x faster |
| 32 | 4.92 ms, bitwise | 5.53 ms | 4.10 ms | 1.2x slower |

The guarantee holds: tests/test_serve.py 12 of 12 (CUDA included, the six scenarios bitwise for both
requests, float64 agreement), and request 0 is bitwise equal to its batch 1 run at batch 8 and 32. The
eager generate loop again changes request 0's logprobs at batch 8 and 32. The eager numbers moved
between sessions (5.6 to 5.9 ms on 11-24, 3.9 to 4.1 ms on 11-25), so compare within a row only. At
batch 32 the GPU work of a replayed step is about 0.9 ms on the 5070 Ti; the rest is host time
(Python scheduling, input copies, the index check read after each replay, sampling), the next place to
look.

## Real checkpoints (2026-11-27)

`truestar serve --model HuggingFaceTB/SmolLM2-360M` (a Hub id, downloaded with huggingface_hub, or a
local folder). `truestar.serve.pretrained.load` reads config.json and the safetensors files through
`truestar.models.from_pretrained` (the NumPy safetensors reader; every tensor is matched to the native
parameter tree and missing, unexpected and shape problems are listed at once, TS1392 to TS1395) in
float64, so BF16 weights widen exactly, and hands the leaves to the step model without a copy. No
transformers modeling code runs. The step model gained a tied head, q/k/v biases (Qwen 2) and
transformers' float32 rotary frequencies. A checkpoint that needs anything else (a rope scaling, sliding
windows, q/k norms, soft caps, an embedding scale, experts, latent attention, another activation or norm)
is refused from config.json alone with TS1530, every setting named. Text goes in and out through the
folder's tokenizer.json and the `tokenizers` library (TS1531 when missing); HTTP requests stop at the
checkpoint's end of text ids; streaming decodes the text so far, so a token that ends inside a multi byte
character is not cut. Without a checkpoint the presets keep byte tokens.

Host side of a step: greedy tokens are the first index of the largest logit taken on the device (an
exact comparison: the same index whatever the batch), and only rows that sample or ask for logprobs copy
their logits to the host and take the float64 log softmax (`Request.logprobs`; the HTTP server sets it
only when the request asks). Before, every row copied and log softmaxed its whole vocabulary every step.
A sequence's block table row is built once at admission and every row's slot is computed at once.

Modal L4, SmolLM2-360M (Apache 2.0; 32 layers, width 960, 15 query and 5 KV heads, vocab 49152, tied),
`scripts/bench_serve_real.py --check --profile`, raw numbers in `docs/data/serve/l4_2026-11-27_smollm2.json`:

| check | result |
|---|---|
| 5 text prompts, 48 greedy tokens each, served together, against transformers 4.48 float32 `generate` (sdpa) | 5 of 5 equal token for token (240 of 240 tokens) |
| each prompt alone against the batched run | 5 of 5 bitwise (tokens and logprobs) |
| import + compile of the step; warm up of the 10 row buckets (first call float64 region checks, graph recording) | 26.7 s; 408.8 s; 0 fallbacks |
| batch 32 decode step: wall time / replay of the step alone (CUDA events) | 20.3 ms / 18.1 ms |

The texts read as expected ("The capital of France is" gives " Paris. It is the largest city in
France ..."; the fibonacci prompt gives a correct recursive body).

Reading it. At batch 32 the host is now 2.2 ms of a 20.3 ms step (cProfile: 91% of the step is the wait
for the GPU), so for a real model the step is GPU bound. The replayed step reads 1.45 GB of float32
weights; at the L4's 300 GB/s that is 4.8 ms, so 18.1 ms is 27% of the bandwidth bound (the compute bound
at 32 rows, 23 GFLOP, is under 1 ms). The gap is in the compiled kernels (matrix products without split K
in deterministic mode, the per row attention): kernel work, not scheduling.

vLLM 0.34.0 installs and runs this model on Modal, float32 included (V1 engine, CUDA graphs; a 2 rep
probe, same prompts and lengths: 140 tokens/s at batch 1, 2364 at batch 32, time to first token 66 ms and
395 ms). The planned table, Truestar against vLLM (bfloat16 and float32), transformers generate at batch
1, 8 and 32 with 128 prompt and 128 output tokens, median of 20, is pending: the Modal credit ran out
during that run (`scripts/bench_serve_compare.py` runs it in one container when credit returns). The
batch 32 decode step alone suggests about 1580 tokens/s for Truestar against vLLM float32's 2364 end to
end, so Truestar is likely still slower at batch 32; that is an estimate, not a measurement.

## Batch 32 decode (2026-11-28)

At batch 32 the step was 1.6x to 1.9x slower than vLLM batch invariant and SGLang deterministic
on an L4 (docs/DETERMINISM_COST.md on wt/gapdet). Three changes in the kernels, none in the engine:

* **One tile on a frozen K walk** (docs/KERNEL_IR.md 6b): the step's matrix products walk K the
  same way at every row count of the step, up to `max_rows` (512 by default, decode rows and
  prefill chunk rows in one step), and take the same tile too (`FOLDED_TILE`), so a row's bits
  cannot follow the batch or a prompt prefilling next to it by construction. The row bucket tiles
  (32 rows as one tile over the weight) are off for these folded rows: other tiles changed their
  bits on an L4 and the bitwise evidence there is pending. The step timings on this page were
  measured with the bucket tiles and are not measured again yet. Before the review fix of 2026-11-28 (H3) the frozen
  walk stopped at 64 rows and a step of 128 rows took BK 16 where a step of 8 rows took BK 64.
  `TRUESTAR_FROZEN_WALK=0` (the tiles of before, for timing only) gives that up: do not serve with
  it. BK 64 above 64 rows has not been timed against the old tiles yet.
  tests/test_serve.py checks a greedy request alone against the same request while a 200 token
  prompt prefills in its steps, bitwise, on CUDA.
* **Decode step fusions** (docs/KERNEL_IR.md, Decode step fusions): the gate and up projections
  are one kernel (the twin contraction, on by default), so a layer is 12 Truestar kernels instead
  of 13. The RMSNorm prologue of the projections (10 kernels a layer) is opt in with
  `TRUESTAR_DECODE_FUSION=all` or `norm`: it was slower at every row count measured.
* **One CUDA graph per row bucket** was already there: the engine pads a step's rows to a power
  of two and the runner replays `compiled.graphed(update=...)`, one graph per padded row count,
  recorded after the verified first call. The tile is the same at every row count
  (tests/test_bucket_tiles.py).

Lumen E2 (`truestar.lumen.matmul`, wt/lumene2) was not used: it takes float16 and bfloat16
operands only and has no epilogue, and the step is strict float32 with residual and SwiGLU
epilogues; the decode products stay on Truestar's Triton kernels.

Correctness on the RTX 5070 Ti: tests/test_serve.py 12 of 12 with the changes (the six scenarios
bitwise for both requests, float64 agreement).

Measured 2026-11-28, RTX 5070 Ti under the GPU lock, bench preset (79 MB of float32 weights; its
step moves them at 125 to 139 GB/s of the card's 896, so this model measures kernel latency and
host work, not weight streaming):

| rows | replayed step before | replayed step now | eager PyTorch step |
|---|---|---|---|
| 1 | 747 us | 584 us | 2627 us |
| 8 | 751 us | 590 us | 2960 us |
| 32 | 997 us | 644 us | 3197 us |

(`scripts/profile_b32_step.py`: the CUDA graph of the step with its inputs on the GPU, median of 24
samples, tools interleaved; "before" is `TRUESTAR_FROZEN_WALK=0 TRUESTAR_DECODE_FUSION=0
TRUESTAR_NATIVE_INDEX_COPY=0` built in the same process.) An ungraphed step is 113 to 118 GPU
launches, 45 to 54 of them Truestar contractions that hold 80% of the GPU time; launch count did
not move the replayed time, the tiles did.

The engine around the step (`scripts/profile_serve_host.py`, 32 prompt and 64 greedy tokens,
measured before the tiles above reached 1 to 16 rows):

| batch | ms per engine step, logprobs | without logprobs | host syncs per step | GPU clock with logprobs |
|---|---|---|---|---|
| 1 | 1.089 | 0.937 | 4 and 2 | 2632 MHz |
| 8 | 1.535 | 0.974 | 4 and 2 | 1455 to 2767 MHz |
| 32 | 3.809 | 1.151 | 4 and 2 | 832 to 2242 MHz |

At batch 32, 2.7 ms of a 3.8 ms step is the host taking the float64 log softmax of 32 rows of
8192 logits, and while the host works the GPU clock falls to 832 MHz (2947 MHz when busy), which
slows the next step too. Without logprobs (`Request(logprobs=False)`, `bench_serve.py
--no-logprobs`; what a completion without `logprobs` asks for) the step is 1.15 ms, of which 0.63
ms is the GPU. So a batch 32 comparison with engines that return no logprobs must run without
them, and the logprob path itself is the next thing to move to the GPU.

**Superseded by the interleaved table at the end of this section** (these runs were not interleaved, took fewer than
20 samples, and count engine steps, 66 at batch 32 against 64 for eager). End to end with logprobs
(`scripts/bench_serve.py --batches 1,8,32 --rounds 7 --skip-check`, now and
before run back to back in one lock call; the eager generate row was 2.46, 2.43 and 2.62 ms in the
first run and 2.42, 2.44 and 2.62 ms in the second, so the two runs compare):

| batch | truestar serve before | now | eager PyTorch generate | now against eager |
|---|---|---|---|---|
| 1 | 1.13 ms per step | 0.90 ms | 2.46 ms | 2.7x faster |
| 8 | 1.55 ms | 1.33 ms | 2.43 ms | 1.8x faster |
| 32 | 4.42 ms | 3.72 ms | 2.62 ms | 1.4x slower |

Request 0 was bitwise equal to its batch 1 run in every Truestar row. The batch 32 row is still
behind with logprobs on, and all of the gap is the host log softmax: without logprobs the same
engine step measured 0.77, 0.89 and 1.12 ms at batch 1, 8 and 32 in the same lock call
(`scripts/profile_serve_host.py`), 2.3x faster than eager generate at batch 32.

Most of that gap is now closed without giving up the cross host promise. The logprob definition changed from
NumPy's exp and a sequential sum to `logprobs_device`: the round once exp and log and a pairwise sum,
the same operations on every device. The host form (`logprobs_rows`) runs the same operations
through NumPy up to 100000 logits and through torch on the CPU above, and greedy rows that record
their token's logprob take it on the GPU from 200000 logits per step (rows times vocabulary), reading
one float64 per row back instead of the row's logits. All three forms give the same bits; the tests
compare CPU and CUDA bytes for vocab 7 to 49152 and 1 to 32 rows. The device form costs about 1.6
ms per step whatever the rows (some sixty small float64 launches from Python), so batch 1 and 8
stay on the host.

**Superseded by the interleaved table at the end of this section** (these runs were not interleaved, took fewer than
20 samples, and count engine steps, 66 at batch 32 against 64 for eager). Its eager rows without logprobs
still computed the float64 log softmax, so they were not like for like. The same comparison after
that change (`bench_serve.py --batches 1,8,32 --rounds 9 --skip-check`,
this commit against d0121d8 with the decode switches off, both with and without `--no-logprobs`, all
four runs in one lock call; the GPU SM clock read 2392 MHz before and after every run, max 3090):

| batch | logprobs | truestar serve before | now | eager PyTorch generate | now against eager |
|---|---|---|---|---|---|
| 1 | no | 1.24 ms per step | 0.97 ms | 2.61 ms | 2.7x faster |
| 8 | no | 1.23 ms | 0.93 ms | 2.44 ms | 2.6x faster |
| 32 | no | 1.76 ms | 1.33 ms | 2.64 ms | 2.0x faster |
| 1 | yes | 1.38 ms | 1.26 ms | 2.49 ms | 2.0x faster |
| 8 | yes | 2.13 ms | 1.90 ms | 2.90 ms | 1.5x faster |
| 32 | yes | 5.95 ms | 2.80 ms | 2.96 ms | 1.06x faster |

The batch 32 "before" with logprobs is noisy: its eager
row read 4.40 ms in that run against 2.96 in the "now" run; the previous lock call (same script, one
commit earlier, clock 2947 MHz) gave before 4.28 ms, now 2.96 ms, eager 3.15 ms. Request 0 was
bitwise equal to its batch 1 run in every Truestar row. The engine step alone in the same lock call
(`scripts/profile_serve_host.py`): 1.27, 1.86 and 2.74 ms with logprobs and 0.90, 1.01 and 1.13 ms
without at batch 1, 8 and 32. What is left with logprobs at batch 32 is the host and the device form's
launch count.

**Superseded by the table after it** (before the one logprob kernel). Table of 2026-11-28 midday
(RTX 5070 Ti, one lock call, SM clock 2392 MHz in all 382 samples taken
during the timing). Before is d0121d8 with `TRUESTAR_FROZEN_WALK=0 TRUESTAR_DECODE_FUSION=0
TRUESTAR_NATIVE_INDEX_COPY=0`, now is 8c19455 with the defaults. One process per tree; the two take
turns and swap order every round, with one untimed run before each timed one. 24 samples per cell, 48
for eager (24 in each process, the same code). Bench preset, 32 prompt and 64 greedy tokens. Cells
are milliseconds per generated token position (wall time over 64), median with the first and third
quartile. Eager without logprobs computes no log softmax.
**The now column is commit 8c19455, not this tree.** There the folded rows of the step took the row
bucket tiles; here they take one tile at every row count (above), and that has not been timed.

| batch | logprobs | before | now | before over now | eager PyTorch generate | eager over now |
|---|---|---|---|---|---|---|
| 1 | no | 1.20 (1.16 to 1.25) | 0.96 (0.91 to 1.00) | 1.24x | 2.76 (2.62 to 3.49) | 2.86x |
| 8 | no | 1.29 (1.25 to 1.38) | 0.99 (0.95 to 1.06) | 1.30x | 2.89 (2.61 to 3.50) | 2.93x |
| 32 | no | 1.74 (1.68 to 1.79) | 1.19 (1.14 to 1.31) | 1.47x | 2.84 (2.77 to 3.50) | 2.39x |
| 1 | yes | 1.36 (1.31 to 1.40) | 1.24 (1.19 to 1.38) | 1.09x | 3.19 (2.65 to 3.48) | 2.56x |
| 8 | yes | 1.92 (1.86 to 1.97) | 2.15 (2.06 to 2.27) | **0.89x, slower** | 3.32 (2.65 to 3.86) | 1.55x |
| 32 | yes | 4.90 (4.51 to 5.14) | 3.17 (2.92 to 3.50) | 1.54x | 3.08 (2.83 to 3.69) | **0.97x, no lead** |

Batch 8 with logprobs is a regression: now lost all 24 pairs. Logprobs added 0.63 ms there before and
add 1.16 ms now, so the new host form costs more than the faster step gives back (inferred from the
two rows, not profiled). Batch 32 with logprobs is level with eager inside the noise, not ahead. The
eager rows are noisy (quartiles up to 1.2 ms apart) and their medians flatter the ratios: against
eager's first quartile the last column reads 2.71, 2.64, 2.34, 2.13, 1.24 and 0.89.

Checked before any timing: the tokens of every request equal a teacher forced float64 forward's
(largest logprob error 3.6e-5 in both trees), request 0 has its batch 1 bits in every Truestar cell,
before and now give the same tokens, and every timed run repeated its checked bits. Logprob bits
differ between before and now because the definition changed. Not measured: an L4, vLLM and SGLang.

The profile behind that regression (same design, 24 interleaved samples, ms per token position at
batch 8 with logprobs): the host log softmax took 0.43 ms before and 0.91 ms now, 0.48 of the 0.55 ms
the logprobs got dearer; at batch 32 the torch device form spent 1.73 ms issuing its small launches.
Both are gone: `serve/logprob_kernel.py` is one Triton kernel, one program per row, that takes the
greedy token (the first index of the largest logit), the logit there, the normalizer `L` (round once
exp of `d = x - max`, the balanced pairwise sum, round once log; the exp and log source is generated
from kernel/roundonce.py, fp fusion off) and the top logprobs in stable order, written as one float64
row that the host reads once. A sampled token's logprob is `(x - max) - L` on the host, the
definition's own two subtractions. Its bytes equal the host form's for vocab 1 to 50257, 1 to 33 rows,
top 0 to 20, ties, infinities, NaN rows, strided rows, float16 and bfloat16
(tests/test_serve_logprobs.py; `TRUESTAR_LOGPROB_KERNEL=0` keeps the older forms).

**Current table** (2026-11-28 afternoon, RTX 5070 Ti, one lock call, SM clock 2392 MHz in all 367
samples taken during the timing). Before is d0121d8 with the three switches off, now is 75306b0 with
the defaults; the design, presets and units are those of the table above (24 interleaved samples per
cell, 48 for eager, ms per generated token position, median with the first and third quartile; eager
without logprobs computes no log softmax).
**The now column is commit 75306b0 of wt/b32decode, not this tree.** There the folded rows of the
step took the row bucket tiles; here they take one tile at every row count (FOLDED_TILE), not timed yet.

| batch | logprobs | before | now | before over now | eager PyTorch generate | eager over now |
|---|---|---|---|---|---|---|
| 1 | no | 1.25 (1.21 to 1.32) | 1.00 (0.96 to 1.05) | 1.25x | 3.28 (2.69 to 3.43) | 3.29x |
| 8 | no | 1.33 (1.28 to 1.41) | 1.04 (0.99 to 1.08) | 1.28x | 3.25 (2.61 to 3.36) | 3.12x |
| 32 | no | 1.76 (1.72 to 1.83) | 1.26 (1.23 to 1.34) | 1.40x | 3.45 (2.97 to 3.64) | 2.73x |
| 1 | yes | 1.38 (1.31 to 1.45) | 1.11 (1.05 to 1.17) | 1.24x | 3.26 (2.75 to 3.41) | 2.92x |
| 8 | yes | 1.90 (1.85 to 1.92) | 1.18 (1.15 to 1.22) | 1.61x | 3.33 (2.82 to 3.45) | 2.82x |
| 32 | yes | 4.95 (4.83 to 5.06) | 1.44 (1.40 to 1.50) | 3.44x | 3.62 (3.01 to 3.83) | 2.52x |

Now won every one of the 24 pairs in every cell but batch 8 without logprobs (23 of 24). Logprobs
now add 0.11, 0.14 and 0.18 ms per token position at batch 1, 8 and 32 (0.13, 0.57 and 3.19 before).
The eager medians read 0.0 to 0.6 ms slower than in the midday run with the same code in both, so the
eager ratios carry that noise; against eager's first quartile the last column reads 2.70, 2.51, 2.36,
2.47, 2.38 and 2.10. The same checks passed before timing, and the logprob bits of every Truestar
cell equal those of the midday run's 8c19455 (the host and torch forms): the kernel changed the
speed, not one bit.

A model larger than the L2 cache, the SmolLM2-360M shape (random float32 weights, 1636 MB, vocab
49152, context 64; `scripts/profile_b32_step.py --preset smollm360 --variants 1,4 --rounds 5`, same
day, same lock rules, 21.6 GB of RAM free; the logprob change does not touch this step):

| rows | replayed step before | replayed step now | weight bandwidth now |
|---|---|---|---|
| 1 | 7794 us | 6297 us | 260 GB/s |
| 8 | 7914 us | 6422 us | 255 GB/s |
| 32 | 11459 us | 7677 us | 213 GB/s |

At this size the step streams weights at under a third of the card's 896 GB/s; the Truestar
contractions hold 5.5 to 6.6 ms of the 6.1 to 7.5 ms of GPU time.

A quick look end to end, on one idle GPU, before against after in two runs of the same script (not
interleaved, so not a source for a published table; the eager and Hugging Face rows of each run tie
the two together):

```
PYTHONPATH=src python scripts/bench_serve.py --batches 1,8,32 --rounds 21 --hf --json after.json
TRUESTAR_FROZEN_WALK=0 TRUESTAR_DECODE_FUSION=0 TRUESTAR_NATIVE_INDEX_COPY=0 PYTHONPATH=src python scripts/bench_serve.py --batches 1,8,32 --rounds 21 --hf --json before.json
```

and the same two with `--no-logprobs`. The step alone, every variant in one process:

```
PYTHONPATH=src python scripts/profile_b32_step.py --preset bench --variants 1,4 --steps 12
PYTHONPATH=src python scripts/profile_b32_step.py --preset smollm360 --variants 1,4 --rounds 5
PYTHONPATH=src python scripts/profile_serve_host.py --preset bench
```

## Limits

* Checkpoints: Llama style dense decoders only (Llama, Qwen 2, Mistral without sliding windows); others are
  refused by name (TS1530). The chat endpoint uses the plain `<|role|>` template, not the checkpoint's chat template.
* The first call checks of the 10 row buckets take about 7 minutes at start up for a 360M model.
* One request per completion (`n` 1), no beam search, penalties or logit bias (refused by name), no
  preemption (blocks for `max_tokens` are reserved at admission), no speculative decoding (not on
  main).
* The fused attention runs one program per (row, KV head), sequentially over the row's blocks: right
  for short contexts and decode batches; a long single prompt would want the blocks split over
  programs with a fixed merge order (not built).
* Across chips: the keyed draws are identical everywhere and the L4 and the numba CPU gave the same
  tokens, but float32 logits are not the same bits on different executors, so a sampled token can
  differ when its uniform falls within rounding of a CDF boundary, and logprobs differ in the last
  bits (5e-6 measured).
* Logprobs are of the raw model distribution, before temperature and top p.
