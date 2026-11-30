# Load, decode and fine tune a Hugging Face checkpoint

This page takes a Hugging Face decoder folder (`config.json` and safetensors) through four steps:
load it as a native model, check its logits against transformers, decode with a KV cache, and fine
tune it with LoRA. Truestar reads the folder itself: transformers is used here only to make a small
folder and to compare against. Every block runs, in order, as one script on a CPU
(`tests/test_tutorials.py`).

For a real model, replace block 1 with the path of a folder you already have: a Hub id is never
downloaded by `from_pretrained` (TS1397), so fetch it first with the tool you like.

## 1. A checkpoint folder

A small Llama with random weights stands in for a download. `save_pretrained` writes the same files
a real checkpoint has.

```python
import os
import tempfile

import torch
from transformers import LlamaConfig, LlamaForCausalLM

V = 64
torch.manual_seed(0)
hf = LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                  tie_word_embeddings=False)).eval()
folder = tempfile.mkdtemp()
hf.save_pretrained(folder, safe_serialization=True)
print(sorted(os.listdir(folder)))
```

## 2. Load it

`from_pretrained` matches every tensor of the folder to the native model before it keeps anything: a
missing, unexpected or misshapen tensor refuses the whole load and lists every problem at once.
`CompiledExecutor("cpu", "float32")` compiles the model for the CPU; without an executor the model
runs on the float64 reference interpreter.

```python
import truestar
from truestar import Tensor, lora, models, nn, ops, optim
from truestar.compiler import CompiledExecutor

ex = CompiledExecutor("cpu", "float32")
lm = models.from_pretrained(folder, executor=ex)
print(f"{lm.info.family}: {lm.info.tensors} tensors, {lm.info.bytes} bytes, dtype {lm.info.dtype}")
```

## 3. Check the logits against transformers

The first call compiles the program and checks it against Truestar's float64 reference before the
result is used. The comparison with transformers is yours to make: the two float32 computations
differ only by rounding.

```python
ids = torch.randint(0, V, (2, 12), generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    want = hf(ids).logits
got = lm(ids)
rel = float((got - want).abs().max() / want.abs().max())
verified = all(cp.verified for cp in ex.programs if cp.max_error is not None)
print(f"largest difference to transformers, relative to the largest logit: {rel:.1e}; "
      f"compiled program verified against float64: {verified}")
assert rel < 1e-4 and verified
```

## 4. Decode

`generate` runs greedy decoding through a KV cache: the prompt in one step, then one token at a time,
each step runs a compiled program that is built once and reused for every batch size and position. The tokens are
the ones transformers picks, here by recomputing the whole sequence at each step.

```python
prompt = ids[:, :4]
out = lm.generate(prompt, 6)
ref = prompt
with torch.no_grad():
    for _ in range(6):
        ref = torch.cat([ref, hf(ref).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
print("generated:", out[0].tolist())
assert torch.equal(out, ref)
```

For text in and out, a server and many requests at once, see [serve.md](serve.md).

## 5. Fine tune with LoRA

The loaded model is a `truestar.nn` layer, `lm.model`, with its parameter tree `lm.params`.
`lora.wrap` adds adapters to the query and value projections; only the adapters train, and the base
tree is an input that is never updated. [finetune.md](finetune.md) explains each call.

```python
net, p = lm.model, lm.params
lw = lora.wrap(net, targets=("q_proj", "v_proj"), rank=4, alpha=8)
base = lw.prepare_base(p)
a = lw.init(seed=0)


@truestar.native
def loss(a: lw.spec, p: lw.base_spec, ids: Tensor["B", "T", "i64"], y: Tensor["B", "T", "i64"],
         training: bool = False) -> Tensor[()]:
    logits = lw(p, a, ids, training=training)
    return nn.cross_entropy(ops.reshape(logits, [-1, V]), ops.reshape(y, [-1]))


step = truestar.train_step(loss, optim.AdamW(lr=1e-2), params="a", static={"training": True}, executor="cpu")
ts = step.init(a)


def batch(seed, b=8, t=12):
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, V, (b, 1), generator=g)
    seq = (start + torch.arange(t + 1)) % V
    return seq[:, :-1], seq[:, 1:]


losses = []
for i in range(40):
    x, y = batch(i)
    ts, r = step(ts, base, x, y)
    losses.append(r.loss)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}; {step.verification()}")
assert losses[-1] < losses[0] and step.verification()["verified"]
```

## 6. Merge the adapters

The merge gives plain weights for the original model, so inference carries no adapters. It is
checked in float64 against the model with adapters.

```python
merged = lw.merge(base, ts.params)
x, _ = batch(99)
err = lora.verify_merge(lw, base, ts.params, x)
print(f"merged model against adapter model, float64 relative difference {err:.1e}")
tuned = net(merged, x)
print("tuned logits:", tuple(tuned.shape))
```

## Where next

* A quantized checkpoint (GPTQ or FP8 folders load as quantized layers, no dequantized copy):
  [QUANT.md](../QUANT.md) and [MODELS.md](../MODELS.md).
* Families the native loader reads, and what it refuses: [MODELS.md](../MODELS.md).
* Every name used here: [truestar.models](../api/truestar_models.md) and
  [truestar.lora](../api/truestar_lora.md).
