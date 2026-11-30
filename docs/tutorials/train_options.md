# Clip, accumulate, schedule and resume

Four settings of `truestar.train_step` that a real run uses, each checked here: gradient clipping,
gradient accumulation, a warmup and cosine learning rate, and a resume that continues bit for bit.
Every block runs, in order, as one script on a CPU (`tests/test_tutorials.py`).

## 1. The model

```python
import os
import tempfile

import torch

import truestar
from truestar import Tensor, nn, optim

D, C = 8, 3
net = nn.Sequential(nn.Linear(D, 16), nn.GELU(), nn.Linear(16, C))


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


def batch(i, b=16):
    g = torch.Generator().manual_seed(i)
    x = torch.randn(b, D, generator=g)
    return x, x[:, :C].argmax(-1)
```

## 2. Clipping and a schedule

`clip=1.0` clips the global gradient norm inside the step program. A schedule object is passed as
`lr`; the step computes each rate from the step count, so it never recompiles and a resumed run gets
the same rates.

```python
sched = optim.warmup_cosine(peak=3e-2, warmup=5, total=40)
step = truestar.train_step(loss, optim.AdamW(lr=sched), clip=1.0)
ts = step.init(net.init(seed=0))
rates, norms = [], []
for i in range(10):
    ts, r = step(ts, *batch(i))
    rates.append(r.lr)
    norms.append(r.grad_norm)
print("lr during warmup:", [round(v, 4) for v in rates[:6]])
assert rates[0] < rates[4] and ts.step == 10
```

## 3. Accumulation

`accumulate=2` splits each call's batch into 2 micro batches and applies one update to their
average gradient, so a batch that does not fit in memory trains the same way.

```python
acc = truestar.train_step(loss, optim.AdamW(lr=1e-2), accumulate=2)
ts_a = acc.init(net.init(seed=0))
first = None
for i in range(8):
    ts_a, r = acc(ts_a, *batch(i, 16))
    first = r.loss if first is None else first
print(f"accumulate=2: loss {first:.3f} -> {r.loss:.3f}, {ts_a.step} updates")
assert r.loss < first and ts_a.step == 8
```

## 4. Save, resume, and get the same bits

`step.save` writes the parameters, the optimizer state and the step count; `step.load` reads them
back for the same program (another model, loss or setting is refused with TS764). Training on from
the loaded state gives exactly the weights an uninterrupted run reaches.

```python
full = step.init(net.init(seed=0))
for i in range(6):
    full, _ = step(full, *batch(i))

part = step.init(net.init(seed=0))
for i in range(3):
    part, _ = step(part, *batch(i))
path = step.save(os.path.join(tempfile.mkdtemp(), "run.safetensors"), part)
part = step.load(path)
for i in range(3, 6):
    part, _ = step(part, *batch(i))

assert part.step == full.step == 6
assert torch.equal(part.params["0"]["w"], full.params["0"]["w"])
print("resumed run equals the uninterrupted run, bit for bit")
```

## Where next

* Every option of `train_step`, what is checked and when: [TRAINING.md](../TRAINING.md).
* Resume with the data loader position: [data.md](data.md).
* Mixed precision (`precision="bf16"`, CUDA) and several devices: [TRAINING.md](../TRAINING.md) and [distributed.md](distributed.md).
