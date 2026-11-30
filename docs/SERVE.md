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
| `--max-rows` | 512 | rows per step (decode rows plus prefill rows) |
| `--chunk` | none | prefill tokens per step (chunked prefill); none prefills whole prompts |
| `--no-prefix-cache` | off | turn the prefix cache off |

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

`Engine(model, runner=..., max_batch=32, chunk=None, prefix_cache=True, max_rows=512, tokenizer=None)`.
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

## The guarantee check

`truestar serve --check` runs a greedy and a sampled request (24 tokens, top 3 logprobs) alone,
batched with 7 others joining at different steps, with the prefix cache, with chunked prefill, and in
the combinations, and compares tokens, logprobs and top logprobs with `==` against the alone run
(TS1401 or TS1402 when anything differs). Then the float32 server's greedy tokens must equal the
float64 reference server's (a difference only at a near tie), and the reference server must equal a
plain forward of the whole text with no KV cache (TS1408). Exit codes: 0 holds, 1 a finding, 2 usage
error, the executor is unavailable (TS1407) or the check could not complete (TS1438).

## Checkpoints

`--model` reads config.json and safetensors through `truestar.models.from_pretrained` in float64 (BF16
weights widen exactly) and hands the leaves to the step model; no transformers modeling code runs.
Supported: Llama style dense decoders (Llama, Qwen 2 with q, k and v biases, Mistral without sliding
windows), tied or untied heads. Anything else (rope scaling, sliding windows, q and k norms, soft
caps, experts, latent attention, another activation or norm) is refused from config.json alone with
TS1530, every setting named. Text goes through the folder's tokenizer.json (TS1531 when it is missing).

## Limits

* Llama style dense checkpoints only (TS1530 for the rest); the chat endpoint uses a plain template.
* Start up checks every row bucket against float64 once: minutes for a 360M model on a GPU.
* One completion per request, no beam search, penalties or logit bias, no preemption (KV blocks for
  `max_tokens` are reserved at admission), no speculative decoding in the server.
* Attention runs one program per row and KV head over the row's blocks in order: right for decode
  and short prompts; a long single prompt would want the blocks split with a fixed merge order.
* Across chips, the keyed draws are identical, but float32 logits are not the same bits on different
  executors, so a sampled token can differ where its uniform falls within rounding of a CDF boundary,
  and logprobs differ in the last bits.
* Logprobs are of the raw model distribution, before temperature and top p.

Speed (the batch 32 decode against eager PyTorch and vLLM, real checkpoint runs on L4 and T4) and the
design history: [history/SERVE_LOG.md](history/SERVE_LOG.md).
