# Fine tune with LoRA

LoRA trains two small matrices beside chosen linear layers and leaves the base weights frozen. This
page builds a small Llama style decoder, wraps it with adapters, trains only the adapters, then
saves them, merges them into plain weights and checks the merge against float64. Every block runs,
in order, as one script on a CPU (`tests/test_tutorials.py`).

For a real checkpoint, replace the first block with `net, p = truestar.nn.llama.from_hf(hf_model)`
(a transformers Llama in memory) or `truestar.models.from_pretrained(folder)`; the rest is the same.

## 1. A base model

```python
import os
import tempfile

import torch

import truestar
from truestar import Tensor, lora, nn, ops, optim
from truestar.nn.llama import Llama

V, T = 64, 16
net = Llama(vocab=V, dim=32, depth=2, heads=4, kv_heads=2, ffn=64)
p = net.init(seed=0)                  # stands in for pretrained weights
```

## 2. Wrap it with adapters

`lora.wrap` rewrites the layer tree: each linear layer whose name matches a target gets adapters of
the given rank. `prepare_base` freezes the base tree (and quantizes it with `quant="int4:g64"` for
QLoRA). The adapters start with B at zero, so the wrapped model starts equal to the base model.

```python
lm = lora.wrap(net, targets=("q_proj", "v_proj"), rank=4, alpha=8)
base = lm.prepare_base(p)
a = lm.init(seed=0)
def numel(tree):
    return sum(numel(v) for v in tree.values()) if isinstance(tree, dict) else tree.numel()


n_adapter, n_base = numel(a), numel(base)
print(f"trained: {n_adapter} adapter values; frozen: {n_base} base values")
```

## 3. The loss and the step

The loss takes the adapters (`a`, trained) and the base (`p`, read only) as two trees.
`params="a"` tells `train_step` which one to differentiate and update.

```python
@truestar.native
def loss(a: lm.spec, p: lm.base_spec, ids: Tensor["B", "T", "i64"], y: Tensor["B", "T", "i64"],
         training: bool = False) -> Tensor[()]:
    logits = lm(p, a, ids, training=training)
    return nn.cross_entropy(ops.reshape(logits, [-1, V]), ops.reshape(y, [-1]))


step = truestar.train_step(loss, optim.AdamW(lr=1e-2), params="a", static={"training": True},
                           executor="cpu")
ts = step.init(a)
```

## 4. Train on a small task

The task: predict the token after each position in sequences that count upward modulo `V`.

```python
def batch(seed, b=8):
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, V, (b, 1), generator=g)
    seq = (start + torch.arange(T + 1)) % V
    return seq[:, :-1], seq[:, 1:]


losses = []
for i in range(30):
    ids, y = batch(i)
    ts, r = step(ts, base, ids, y)             # the base is an input, never updated
    losses.append(r.loss)
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}; {step.verification()}")
assert losses[-1] < losses[0] and step.verification()["verified"]
```

## 5. Save, merge, check

```python
tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "run.lora.safetensors")
lora.save_adapters(path, lm, ts.params)
again = lora.load_adapters(path, lm)           # TS1373 for another config or base layout
lora.assert_bitwise(again, ts.params)

merged = lm.merge(base, ts.params)             # plain weights for `net`: no adapters at inference
ids, _ = batch(99)
err = lora.verify_merge(lm, base, ts.params, ids)   # float64: merged model vs adapter model
print(f"merged model vs adapter model, float64 relative difference {err:.1e}")
logits = net(merged, ids)                      # the merged weights run in the plain model
```

## Where next

* QLoRA: `lora.wrap(net, ..., quant="int4:g64")` (also `int8`, `int4:g32`, `int4:g128`, `nvfp4`,
  `mxfp4`); numbers and limits in [LORA.md](../LORA.md).
* Serve the merged model: [serve.md](serve.md).
* Every name used here: [truestar.lora](../api/truestar_lora.md).
