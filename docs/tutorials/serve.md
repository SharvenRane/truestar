# Serve a model

`truestar.serve` is an LLM engine with continuous batching, a prefix cache and chunked prefill, whose
answers do not change with any of them: a request gives the same tokens and logprob bits alone, in a
batch, from the cache or in chunks. This page runs the engine in process, shows that guarantee, then
starts the HTTP server. Every block runs, in order, as one script on a CPU
(`tests/test_tutorials.py`).

## 1. An engine

The `tiny` preset is a Llama style decoder with random weights from a config (nothing is
downloaded) and byte tokens. `StepRunner` compiles the token step for the CPU in float32;
`warmup()` runs every row count the engine can use once, so each compiled program has passed its
float64 check before the first request.

```python
import json
import threading
import urllib.request

from truestar.serve import Engine, StepRunner, TinyLM, config

model = TinyLM(config("tiny"))
runner = StepRunner(model, "cpu")
engine = Engine(model, runner=runner)
engine.warmup()
print("step program verified against float64:", runner.compiled.verified)
```

## 2. Generate

```python
seq = engine.generate("Hello", max_tokens=12)
print(repr(engine.text(seq)), seq.finish, len(seq.out), "tokens")

sampled = engine.generate("Hello", max_tokens=12, temperature=0.8, seed=7)
again = engine.generate("Hello", max_tokens=12, temperature=0.8, seed=7)
assert again.out == sampled.out and again.logprobs == sampled.logprobs
```

A sampled request draws each token from a generator keyed by its seed and the token index only, so
the same request gives the same tokens on every run, chip and batch.

## 3. The same answer alone and in a batch

Submit several requests at once; the engine batches them into the same steps. The tokens and the
logprob bits of each are those it gets alone.

```python
from truestar.serve import Request, encode

long = "Once upon a time, in a small town by the sea,"   # several full KV blocks
prompts = [long, "The sky is", "1, 2, 3,", long]
seqs = [engine.submit(Request(encode(p), max_tokens=12)) for p in prompts]
engine.run_until_idle()
alone = engine.generate("The sky is", max_tokens=12)
assert seqs[1].out == alone.out and seqs[1].logprobs == alone.logprobs
assert seqs[0].out == seqs[3].out           # the repeat may reuse cached KV blocks: same tokens
print("batched equals alone: True; cached tokens of the repeat:", seqs[3].cached)
```

`truestar serve --check --device cpu` checks this guarantee across batching, the prefix cache and
chunked prefill on a fixed set of requests ([SERVE.md](../SERVE.md)).

## 4. Over HTTP

`serve` wraps an engine in an OpenAI compatible server: `POST /v1/completions`,
`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`.

```python
from truestar.serve.http import serve

srv = serve(engine, "127.0.0.1", 0)          # port 0: any free port
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/v1/completions"
body = {"model": "truestar-tiny", "prompt": "Hello", "max_tokens": 8, "logprobs": 1}
req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        answer = json.loads(r.read())
finally:
    srv.shutdown()
    engine.stop()
    srv.server_close()
print(answer["choices"][0]["text"].encode(), answer["usage"])
```

From a shell the same server is one command:

```
truestar serve --device cpu --port 8000          # the tiny preset
truestar serve --model path/to/checkpoint --device cuda
```

`--model` takes a local folder (config.json, safetensors, tokenizer.json) or a Hub id. A
checkpoint setting the step model does not implement is refused from config.json with TS1530,
naming every setting; `truestar explain TS1530` says what to do.

## Where next

* Real checkpoints, speed and the batch 32 decode numbers: [SERVE.md](../SERVE.md).
* Every name used here: [truestar.serve](../api/truestar_serve.md).
