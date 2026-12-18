# Serving

`truestar serve` is an LLM server with continuous batching, a prefix cache and chunked prefill, whose
answers do not change with any of them: a request gives the same tokens and logprob bits alone, in a
batch of 32, from the cache or prefilled in chunks. This page is the current guide. The step by step
version is [tutorials/serve.md](tutorials/serve.md); the dated measurements and design notes are in
[history/SERVE_LOG.md](history/SERVE_LOG.md).

## Start it

```
truestar serve --device cpu                        # the tiny preset: random weights, byte tokens
truestar serve --model path/to/checkpoint --device cuda --port 8000
truestar serve --check --device cpu                # the guarantee, checked bit for bit, then exits
```

| flag | default | what it does |
|---|---|---|
| `--model` | none | a local folder (config.json, safetensors, tokenizer.json) or a Hub id; without it, `--preset` |
| `--preset` | `tiny` | `tiny` (vocab 320, width 64, 2 layers) or `bench` (vocab 8192, width 512, 4 layers) |
| `--device` | `cpu` | `cpu` (compiled through numba), `cuda`, or `reference` (the float64 interpreter) |
| `--host`, `--port` | 127.0.0.1, 8000 | where the HTTP server listens |
| `--max-len` | 512 | with `--model`: positions per sequence |
| `--max-batch` | 32 | running sequences at most |
| `--max-rows` | 512, or the largest decode bucket | rows per step (decode rows plus prefill rows) |
| `--decode-buckets` | none | row counts such as `1,8,32` to pad every step to (see Decode buckets); none pads to powers of two |
| `--chunk` | none | prefill tokens per step (chunked prefill); none prefills whole prompts |
| `--no-prefix-cache` | off | turn the prefix cache off |
| `--receipt-diff A B` | none | compare two serve receipts and exit (see Receipts) |

At start up every row count the engine can use runs once, so each compiled step program passes its
float64 check before the first request.

## The HTTP API

An OpenAI compatible subset:

* `POST /v1/completions`: `prompt` (text or token ids), `max_tokens`, `temperature`, `top_p`, `seed`,
  `stop`, `logprobs` (0 to 20), `stream`.
* `POST /v1/chat/completions`: `messages`, `max_tokens` or `max_completion_tokens`, `logprobs`,
  `top_logprobs`, `stream`; the template is a plain `<|role|>` one, not the checkpoint's own.
* `GET /v1/models`, `GET /health`.

Streaming is server sent events ending in `data: [DONE]`. `usage.prompt_tokens_details.cached_tokens`
reports the prefix cache. A sampled request without a seed gets one, returned as `truestar.seed`
(TS1405), so it can be replayed exactly. A parameter the server does not implement (`n` above 1,
penalties, `logit_bias`, beam search) is refused by name unless it has its default value, never
ignored (TS1404, HTTP 400).

Errors carry a code: TS1403 (the request does not fit the model length or the KV pool), TS1404 (a
field the server refuses, HTTP 400), TS1436 (an accepted request failed while it ran, HTTP 500, with
the cause), TS1437 (NaN or infinite logits for a sampled token). `truestar explain <code>` prints the
fix.

## In Python

```python
from truestar.serve import Engine, Request, StepRunner, TinyLM, config, encode

model = TinyLM(config("tiny"))
engine = Engine(model, runner=StepRunner(model, "reference"))   # "cpu" or "cuda" to compile
seq = engine.generate("Hello", max_tokens=8)
print(repr(engine.text(seq)), seq.finish, seq.logprobs[:2])

again = engine.submit(Request(encode("Hello"), max_tokens=8))  # the queue form, batched with others
engine.run_until_idle()
assert again.out == seq.out
```

`Engine(model, runner=..., max_batch=32, chunk=None, prefix_cache=True, max_rows=512, tokenizer=None, buckets=None)`.
`engine.generate(prompt, max_tokens, **request_fields)` runs one request to the end in this thread;
`engine.submit(Request(...))` queues it and `run_until_idle()` runs the queue; `engine.start()` runs a
background loop, which `truestar.serve.http.serve(engine, host, port)` uses. A real checkpoint:
`truestar.serve.pretrained.load(folder)` returns the model and its tokenizer.

## Why the answers do not change

1. **A row's matrix products do not depend on the other rows.** In deterministic mode no contraction
   splits K, and the step's products walk K the same way and take the same tile at every row count up
   to `max_rows`, so a row's bits cannot follow the batch.
2. **Attention reads only the row's own KV blocks, in a fixed order**, one program per row and KV
   head with an online softmax whose loop count depends on the row alone.
3. **The cache holds the same bits.** By 1 and 2, a position's K and V are the same bits computed
   alone, batched, in a chunk or by an earlier request with the same prefix, so a cached block is what
   the request would have computed.
4. **Sampling is keyed** by the request's seed and the token index only, never the batch slot, the
   step or the chip. Logprobs are a float64 log softmax computed with the same operations in the same
   order on a CPU, a CUDA GPU and an AMD GPU.

## Decode buckets

Off by default. Each step's rows are padded up to a row count of the step program, and every row count
the server meets is a new shape: one float64 first call check, and on CUDA one recorded graph. By
default that count is the next power of two, so a server with `--max-rows 512` meets ten row counts
and a decode batch of 17 computes 15 pad rows. `--decode-buckets 1,8,16,24,32` declares the row
counts instead: every step is padded to the smallest declared size that holds its rows, the warm up
runs each declared size once, and on CUDA each one is recorded as a graph once and replayed from then
on. The largest size is the rows per step (`--max-rows` defaults to it; any other value is refused
with TS1439), so a prompt longer than it needs `--chunk`.

```
truestar serve --device cpu --decode-buckets 1,8,32 --chunk 16
truestar serve --check --device cpu --decode-buckets 1,4,8
```

Why the bits do not move. No operation of the step reduces across rows (the matrix products, the
norms and the paged attention are all per row), and the pad rows are kept apart from the live ones in
both directions: a pad row writes its K and V only into scratch slots past the pool's blocks, which no
sequence's table names, and its own table names only scratch blocks, so it reads no live slot. Pad
rows hold token 0 at position 0. After the step the live rows are selected by their bucket positions
before any argmax, log softmax or top k, so nothing downstream reduces over a pad row. A live row
therefore gets the same logits bits in every bucket, wherever in the bucket it sits and whatever the
pad rows hold, which is what the unbucketed server gives it too.

That is checked, not assumed. In Python, `DecodeBuckets(sizes, pad=..., layout=...)`
(`truestar.serve.buckets`) also takes `pad="random"` (random pad tokens, positions and scratch blocks,
and the scratch slots filled with random values before every step) and `pad="nan"` (the same with
NaN in the scratch slots), and `layout="back"` or `"spread"` (live rows last, or at random positions
in a random order). `truestar serve --check --decode-buckets SIZES` adds a scenario per pad content
and layout, each batched with 7 others, and compares it with `==` against the unbucketed alone run
(TS1401 when anything differs). The tests (tests/test_serve_buckets.py) compare every live row's
logits bytes at every step across four bucket sets, the three pad contents and the three layouts,
and plant a reduction across the batch (adding 0 times the sum over rows) to show that the NaN pad
catches it while finite pads cannot.

Speed: `scripts/bench_decode_buckets.py` runs the same schedule (32 requests whose decode batch
shrinks from 32 to 1) bucketed and power of two padded, and reports whether the bits match, the warm
up time, the decode time per step and the pad rows computed. On the CPU dev box (tiny preset, buckets
1,2,4,8,12,16,20,24,28,32): the same bits, 142 pad rows against 410, 379 ms per step either way, and
a warm up of 4.4 s against 4.0 s for ten row counts against six (CPU dev box only, not a ranking
number: the CPU step time does not follow the row count at these sizes). The GPU A/B against the
unbucketed path, where the graphs and the pad rows matter, is owed to the L40S (OWED_GPU.md).

## The guarantee check

`truestar serve --check` runs a greedy and a sampled request (24 tokens, top 3 logprobs) alone,
batched with 7 others joining at different steps, with the prefix cache, with chunked prefill, and in
the combinations, and compares tokens, logprobs and top logprobs with `==` against the alone run
(TS1401 or TS1402 when anything differs). Then the float32 server's greedy tokens must equal the
float64 reference server's (a difference only at a near tie), and the reference server must equal a
plain forward of the whole text with no KV cache (TS1408). Exit codes: 0 holds, 1 a finding, 2 usage
error, the executor is unavailable (TS1407) or the check could not complete (TS1438).

## Receipts

Every finished request has a receipt: the conditions it was served under and, for each condition,
what [BITS_SCOPE.md](BITS_SCOPE.md) says happens to the output bits when that condition changes, with
the test or result file the page cites. A response carries it as `truestar.receipt` (in a stream, on
the last event before `[DONE]`); in Python it is `engine.receipt(seq)` or `seq.receipt()`. Building it
reads the output the engine already produced: the tokens and logprobs are the same bits with or
without it (tests/test_serve_receipt.py compares every step's logits bytes).

| field | what it holds |
|---|---|
| `conditions.batch` | the fewest and most live rows of the steps the request ran in |
| `conditions.decode_bucket` | the declared bucket sizes, pad and layout (null: powers of two) and the padded row counts of its steps |
| `conditions.table_width` | the block table widths of its steps |
| `conditions.prefix_cache` | whether the cache was on, and the prompt tokens taken from it |
| `conditions.chunked_prefill` | the chunk size (null: whole prompts) and the steps its prompt took |
| `conditions.tp_size` | tensor parallel size, 1: the server runs one device |
| `conditions.executor`, `dtype`, `deterministic` | the step runner: `cpu` or `cuda` compiled in float32, or the reference and eager executors |
| `conditions.gpu_model`, `vendor` | the GPU name and `sm_XY` capability and its vendor, null on the CPU |
| `conditions.kernel_set` | the kernel set ID of the install (`truestar switches --id`), its effective ID with the bit settings, the version |
| `identity` | sha256 of the weights and config, and of the request (prompt ids, limits, sampling, stops; a greedy request's seed is left out) |
| `output` | sha256 of the token ids, logprobs and top logprobs (float64 bytes) and the finish reason |
| `digest` | sha256 of the canonical JSON of `schema`, `conditions`, `identity` and `output` |
| `scope` | the scope column and, per condition, the verdict, row, column and cited files |
| `timing` | creation time, seconds from submit to finish and the steps it ran in; outside the digest |

The scope rule. The verdicts come from a table in the package (`truestar.serve.receipt_scope`) that
copies the cells of the scope table of BITS_SCOPE.md: `KEPT` where a cell says identical and links a
test or result file, `CHANGED` where it says the bits differ, and `NOT_MEASURED`, `DOES_NOT_APPLY` or
`NO_PROMISE` in the cell's own words. A test fails when a copied quote is no longer in its cell, a
cited file is missing, a verdict does not match its quote, or the page gains a row the table does not
place, so the receipt cannot claim more than the page. A request falls in a column of the page when it runs as
a compiled program in deterministic mode: the CPU column for `cpu`, the NVIDIA column for `cuda` on an
NVIDIA GPU. The reference and eager executors, `deterministic=False` and an AMD GPU outside the cross
vendor mode fall in none, and then every verdict is `NOT_MEASURED`. A condition no row names (TP size,
executor, dtype, deterministic mode) is `NOT_MEASURED` in every column.

What the page measures for serving today, on the CPU and NVIDIA columns: batch rows, decode buckets,
table width, prefix cache and chunked prefill `KEPT`; the GPU model `CHANGED` on NVIDIA (float32
attention differs between sm_75 and sm_120) and `DOES_NOT_APPLY` on the CPU; the vendor `DOES_NOT_APPLY`
(the server does not run the cross vendor mode); the kernel set `NO_PROMISE`.

Two receipts of one request are compared with

```text
truestar serve --receipt-diff a.json b.json --format agent
```

where each file is a receipt or a saved response body holding one. It lists every condition whose value
differs with its verdict and citation, and names the differing conditions that are not `KEPT` as the
explanation. Codes: TS2762 the output bits are equal (exit 0); TS2764 they differ and a condition
outside the measured scope explains it (exit 1); TS2763 they differ though every differing condition is
`KEPT`, or none differs, so a measured row did not hold (exit 1, worth a report); TS2765 the receipts
are of different weights or requests, TS2760 a file is not a receipt, TS2761 a receipt was edited
(exit 2). In Python: `truestar.serve.receipt.diff(a, b)`.

## Checkpoints

`--model` reads config.json and safetensors through `truestar.models.from_pretrained` in float64 (BF16
weights widen exactly) and hands the leaves to the step model; no transformers modeling code runs.
Supported: Llama style dense decoders (Llama, Qwen 2 with q, k and v biases, Mistral without sliding
windows), tied or untied heads. Anything else (rope scaling, sliding windows, q and k norms, soft
caps, experts, latent attention, another activation or norm) is refused from config.json alone with
TS1530, every setting named. Text goes through the folder's tokenizer.json (TS1531 when it is missing).

## Limits

* Llama style dense checkpoints only (TS1530 for the rest); the chat endpoint uses a plain template.
* Start up checks every row bucket against float64 once: minutes for a 360M model on a GPU. Decode
  buckets bound how many there are.
* One completion per request, no beam search, penalties or logit bias, no preemption (KV blocks for
  `max_tokens` are reserved at admission), no speculative decoding in the server.
* Attention runs one program per row and KV head over the row's blocks in order: right for decode
  and short prompts; a long single prompt would want the blocks split with a fixed merge order.
* Across chips, the keyed draws are identical, but float32 logits are not the same bits on different
  executors, so a sampled token can differ where its uniform falls within rounding of a CDF boundary,
  and logprobs differ in the last bits.
* Logprobs are of the raw model distribution, before temperature and top p.
* The sampling weights use a round once exp, so the same logits give the same token on every CPU. A
  process that turns on flush to zero (`torch.set_flush_denormal(True)` sets FTZ and DAZ) changes float64
  results in the subnormal range, which that exp reaches for arguments below about -708; such weights
  are far too small to change a token in practice.

Speed (the batch 32 decode against eager PyTorch and vLLM, real checkpoint runs on L4 and T4) and the
design history: [history/SERVE_LOG.md](history/SERVE_LOG.md).
