# LoRA and QLoRA fine tuning

`truestar.lora` trains small adapter matrices beside chosen `nn.Linear` layers of a `truestar.nn`
model and leaves the base weights frozen. With `quant=` the frozen base is stored in one of
Truestar's weight formats (QLoRA). The training step differentiates and updates the adapter tree
only, so the optimizer slots and checkpoints hold adapters and nothing else. This page is the
current guide. The step by step version is [tutorials/finetune.md](tutorials/finetune.md); the
dated measurements and design notes are in [history/LORA_LOG.md](history/LORA_LOG.md); every name is
in [truestar.lora](api/truestar_lora.md).

## Which path

| You want | Use |
|---|---|
| Adapters on a float base | `lora.wrap(net, targets=..., rank=..., alpha=...)` |
| Adapters on a 4 bit or 8 bit base (less memory) | the same with `quant="int4:g64"` or another format of the table below |
| Every weight trained | not this module: `truestar.train_step(loss, optimizer, params="p")`, see [TRAINING.md](TRAINING.md) and [OPTIM.md](OPTIM.md) |
| A real checkpoint | `truestar.nn.llama.from_hf(hf_model)` or `truestar.models.from_pretrained(folder)`, then wrap the result (`lm.model` for the second), see [MODELS.md](MODELS.md) |
| Plain weights to serve | `lm.merge(base, adapters)`, then [SERVE.md](SERVE.md) |

## Wrap, train, merge

```python
import tempfile
import os

import torch

import truestar
from truestar import Tensor, lora, nn, ops, optim
from truestar.nn.llama import Llama

V = 64
net = Llama(vocab=V, dim=64, depth=1, heads=4, kv_heads=2, ffn=128, dtype="f64")
p = net.init(seed=0)                        # stands in for pretrained weights
lm = lora.wrap(net, targets=("q_proj", "v_proj"), rank=4, alpha=8.0, dropout=0.1)
base = lm.prepare_base(p)                   # the frozen tree (quantized when quant= is set)
a = lm.init(seed=0)                         # A keyed uniform, B zero: the model starts equal to the base


@truestar.native(seed=3)
def loss(a: lm.spec, p: lm.base_spec, ids: Tensor["B", "T", "i64"], y: Tensor["B", "T", "i64"],
         training: bool = False) -> Tensor["f64"]:
    logits = lm(p, a, ids, training=training)
    return nn.cross_entropy(ops.reshape(logits, [-1, V]), ops.reshape(y, [-1]))


ids = (torch.arange(16)[None, :] + torch.arange(4)[:, None]) % 8      # next token of a short cycle
y = torch.roll(ids, -1, 1)
step = truestar.train_step(loss, optim.AdamW(lr=3e-2), params="a", static={"training": True})
ts = step.init(a)
history = []
for _ in range(4):
    ts, r = step(ts, base, ids, y)          # the base is an input: never differentiated or updated
    history.append(r.loss)
assert history[-1] < history[0], history

merged = lm.merge(base, ts.params)          # plain weights for `net`
err = lora.verify_merge(lm, base, ts.params, ids)      # float64 check, TS1374 on failure
assert err < 1e-12, err
logits = net(merged, ids)                   # the merged weights run in the original model
assert logits.shape == (4, 16, V)

with tempfile.TemporaryDirectory() as d:
    path = lora.save_adapters(os.path.join(d, "run.lora.safetensors"), lm, ts.params)
    again = lora.load_adapters(path, lm)
    lora.assert_bitwise(ts.params, again)   # the file round trip is bit exact
```

`lm(p, a, x, training=False)` runs the model on the base tree `p` and the adapter tree `a`, eagerly
or inside a `truestar.native` function. The layer computes
`y = x W^T + b + (alpha / rank) dropout(x) A^T B^T`, with A uniform on +-1/sqrt(d_in) (drawn at a key
derived from the seed and the layer path) and B zero. Dropout is the keyed `ops.dropout`: its mask
depends on the step's key and the call site only, so it is the same on every chip and after a
resume. The training program has one random op per adapter, the evaluation program none. Two runs
from the same seed and batches give bit identical adapters (`lora.assert_bitwise`, TS1377).

## `lora.wrap`

```
lora.wrap(model, targets=("q_proj", "v_proj"), rank=8, alpha=16.0, dropout=0.0,
          quant=None, quant_skip=("lm_head",)) -> LoRAModel
```

| argument | meaning |
|---|---|
| `model` | a `truestar.nn` layer: `nn.Sequential`, `nn.llama.Llama`, the `model` of `models.from_pretrained`. The original config is not changed |
| `targets` | shell patterns matched against each Linear's dotted path (`l0.self_attn.q_proj`) and its last name (`q_proj`, `l1.*`, `*_proj`). A single string is one pattern |
| `rank` | adapter rank r, at least 1 |
| `alpha` | the update is `(alpha / rank) B A` |
| `dropout` | on the adapter input in training mode, in [0, 1) |
| `quant` | `None` keeps float base weights; otherwise one of the formats below, applied to every Linear not matched by `quant_skip` |
| `quant_skip` | patterns of Linears whose base weight stays float under `quant` |

In an `nn.Sequential` the layers are named by position (`"0"`, `"2"`). Wrapping a Sequential
adapts the named layers. Until the fix of 2026-11-28 (commit d54fc10c) a wrapped Sequential ran
its original layer list, so the adapters were never called and every adapter gradient was zero;
`tests/test_lora_sequential.py` and the `wrap` docstring example now check that they train.

The returned `LoRAModel` has `spec` and `base_spec` (annotations of the adapter and base trees, for
the native function's signature), `init(seed)`, `prepare_base(p)`, `merge(base, adapters)`,
`dequantized_base(base)`, `adapted` (path to adapted layer), `quantized`, `num_adapter_params()`
and `config()`. `lora.memory_report(lm, base, float_params)` returns the bytes a step carries for
LoRA and for full fine tuning of the float model.

## QLoRA formats

| `quant=` | base weight stored as | input block |
|---|---|---|
| `int8` | int8 codes, one scale per output row | none |
| `int4:g32`, `int4:g64`, `int4:g128` | two signed 4 bit codes per byte, scale per group of 32, 64 or 128 inputs | 32, 64, 128 |
| `nvfp4` | FP4 (E2M1) codes with E4M3 block scales and a tensor scale | 16 |
| `mxfp4` | FP4 (E2M1) codes with E8M0 block scales | 32 |

The formats are those of `truestar.quant.formats.quantize_weight` ([QUANT.md](QUANT.md)). The codes are
decoded inside the training program with ops that already have kernels, so QLoRA adds no new IR
op. A layer whose input size is not a multiple of the block is refused (TS1376) with the layer
named: pick a smaller group or list it in `quant_skip`.

```python
import torch

from truestar import lora
from truestar.nn.llama import Llama

net = Llama(vocab=64, dim=64, depth=1, heads=4, kv_heads=2, ffn=128, dtype="f64")
p = net.init(seed=0)
lm = lora.wrap(net, targets=("q_proj", "v_proj"), rank=4, alpha=8.0, quant="int4:g32")
base = lm.prepare_base(p)                       # base weights now hold codes and scales
assert lora.verify_decode(lm, base) == len(lm.quantized)    # in program decoder == the format, bit for bit
a = lm.init(seed=0)
ids = torch.arange(16)[None, :] % 64
merged = lm.merge(base, a)                      # decoded, so float again (not requantized)
assert lora.verify_merge(lm, base, a, ids) <= 1e-12
assert "w" in merged["l0"]["mlp"]["down_proj"]
```

## Adapter files

`lora.save_adapters(path, lm, adapters)` writes a safetensors file with the adapter tensors only,
named by tree path, and as metadata the LoRA configuration and a hash of the base model's
parameter layout. `lora.load_adapters(path, lm)` reads it back for a model with the same
configuration (targets, rank, alpha, dropout, quant) and base layout, and refuses anything else with
TS1373, naming what differs. `lora.check_adapters(lm, adapters)` lists every missing, extra or
misshapen leaf (TS1372); `merge` and `save_adapters` call it first.

## Verification helpers

| helper | checks | refuses with |
|---|---|---|
| `lora.verify_merge(lm, base, adapters, x, tol=1e-12)` | the merged plain model and the adapter model agree in float64 on `x`; returns the relative difference | TS1374 |
| `lora.verify_decode(lm, base)` | every quantized base weight, decoded as the program decodes it, equals the format's float64 dequantization bit for bit; returns the count | TS1375 |
| `lora.assert_bitwise(a, b)` | two adapter trees are bit identical, the first differing leaf is named | TS1377 |
| `lora.check_adapters(lm, adapters)` | an adapter tree fits the wrapped model | TS1372 |

Merge computes `W + (alpha / rank) B A` in float64 from the decoded base weight and rounds once to
the layer dtype (or to `dtype=` when given).

## Codes

| code | meaning |
|---|---|
| TS1370 | bad configuration: rank below 1, dropout outside [0, 1), or a model that is not a `truestar.nn` layer |
| TS1371 | no Linear matches `targets`; the message lists the Linear paths |
| TS1372 | an adapter tree does not fit the wrapped model |
| TS1373 | an adapter file was written for another configuration or base layout |
| TS1374 | the merged model differs from the adapter model beyond float64 rounding |
| TS1375 | the in program decoder of a quantized weight disagrees with the format |
| TS1376 | unsupported `quant`, or an input size that is not a multiple of the block |
| TS1377 | two runs from the same seed gave adapters that are not bit identical |

`truestar explain <code>` prints the cause and the fix; the full list is [ERRORS.md](ERRORS.md).

## Limits

* No DoRA, rsLoRA scaling, per layer rank or alpha, or embedding adapters. Dropout follows PEFT (on
  the adapter input only).
* `merge` returns float weights and does not requantize.
* QLoRA decodes every quantized weight into a float temporary on every step: the stored base
  shrinks, the per layer peak does not. A fused decode and matmul kernel is not built.
* `from_hf` is a one way importer for the native families of [MODELS.md](MODELS.md); what the
  native decoder does not implement is refused with its TS code. Imported IR programs
  (`ir.import_module`) are not rewritten with adapters: the native model is the path.
* The eager call `lm(p, a, x, training=True)` with dropout needs a key, like every eager random
  layer. Use a native function or `training=False`.
* The compiled step is slower than eager PyTorch on small models (kernel count and launch
  overhead). Measurements with dates, the CUDA graph work and the memory table are in
  [history/LORA_LOG.md](history/LORA_LOG.md); `scripts/bench_lora.py` reruns them.

Tests: `tests/test_lora.py` (checks against Hugging Face Llama in float64, and a planted error for
each check), `tests/test_train_graphs.py`.
