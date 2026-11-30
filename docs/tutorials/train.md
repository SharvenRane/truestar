# Train a model

A classifier from nothing to a checkpoint: data, model, loss, one compiled training step, a training
run, evaluation, a save and a resume. Every block runs, in order, as one script on a CPU
(`tests/test_tutorials.py`).

## 1. Data

`truestar.data.Loader` serves batches in an order fixed by the seed alone, so the run is the same on
every machine and with any number of workers.

```python
import os
import tempfile

import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.data import ArraySource, Loader

D, C = 20, 5
g = torch.Generator().manual_seed(0)
xs = torch.randn(1024, D, generator=g)
ys = (xs[:, :C] + 0.5 * xs[:, C:2 * C]).argmax(-1)
train = Loader(ArraySource(xs[:896], ys[:896]), 64, seed=0)
x_val, y_val = xs[896:], ys[896:]
```

## 2. Model and loss

A model is a layer config; its parameters are a tree you create with `net.init(seed)`. The loss is a
native function: Truestar translates its source to its IR, with the batch size `B` symbolic.
`training` is a compile time argument, so evaluation compiles to a program with no dropout op.

```python
net = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.GELU(),
                    nn.Linear(64, C))


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"], training: bool = False) -> Tensor[()]:
    return nn.cross_entropy(net(p, x, training=training), y)


@truestar.native
def accuracy(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.accuracy(net(p, x), y)
```

## 3. The training step

`train_step` builds forward, backward, gradient clipping and AdamW as one program. With
`executor="cpu"` it is compiled for the CPU in float32; on a GPU use `"cuda"` (or
`"cuda:bfloat16"`).

```python
epochs = 3
total = epochs * len(train)
opt = optim.AdamW(lr=optim.warmup_cosine(3e-3, warmup=10, total=total), weight_decay=0.01)
step = truestar.train_step(loss, opt, clip=1.0, static={"training": True}, executor="cpu")
ts = step.init(net.init(seed=0))       # TrainState: params, optimizer slots, step count
```

## 4. Train

`truestar.fit` runs the step over any iterable of batches. Each call of the step returns the new
state and a `StepResult` (`loss`, `grad_norm`, `lr`, `step`).

```python
history = []
for epoch in range(epochs):
    ts, h = truestar.fit(step, ts, train)
    history += h
    print(f"epoch {epoch}: loss {h[-1].loss:.3f}, lr {h[-1].lr:.2e}")

report = step.verification()
print("verified against float64:", report["verified"], "largest error", f"{report['max_error']:.1e}")
assert report["verified"] and history[-1].loss < history[0].loss
```

The first call of the compiled step ran next to Truestar's float64 reference; had they disagreed
beyond the tolerance derived for this program, the call would have raised instead of returning.

## 5. Evaluate

```python
acc = float(accuracy(ts.params, x_val, y_val))
print(f"validation accuracy {acc:.3f}")
assert acc > 0.6
```

## 6. Save, resume, and check the resume

`step.save` writes parameters, optimizer state and the step count. A resumed run takes exactly the
steps the uninterrupted run takes, bit for bit, because every input of a step (the learning rate,
the dropout key) is computed from the step count.

```python
tmp = tempfile.mkdtemp()
ckpt = os.path.join(tmp, "run.safetensors")
step.save(ckpt, ts)

more = [next(iter(Loader(ArraySource(xs[:896], ys[:896]), 64, seed=1)))] * 3
ts_a, _ = truestar.fit(step, ts, more)                    # the run, uninterrupted
ts_b, _ = truestar.fit(step, step.load(ckpt), more)       # the same steps after a reload
same = all(torch.equal(a, b) for a, b in zip(ts_a.params["0"].values(), ts_b.params["0"].values()))
print("resume equal to the uninterrupted run:", same)
assert same

nn.save_params(os.path.join(tmp, "weights.safetensors"), ts.params)   # the weights alone
```

## Where next

* Bigger models: `nn.TransformerBlock`, `nn.MultiHeadAttention`, and the decoder families in
  [truestar.models](../api/truestar_models.md).
* Mixed precision: `train_step(..., precision="bf16")` on CUDA ([TRAINING.md](../TRAINING.md)).
* Several GPUs or processes: [distributed.md](distributed.md).
* Every layer, loss and optimizer: [truestar.nn](../api/truestar_nn.md),
  [truestar.optim](../api/truestar_optim.md).
