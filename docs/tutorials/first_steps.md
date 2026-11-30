# The first ten minutes: install, train, compile, export

From an empty folder to a trained model, checked against float64, saved as a file and run without
its source. The shell lines are not run by the tests; every Python block runs, in order, as one
script on a CPU (`tests/test_tutorials.py`). `examples/quickstart.py` is the same path with a server
call added; [GETTING_STARTED.md](../GETTING_STARTED.md) has the timed install.

## 1. Install

```
python -m venv .venv && source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ".[cpu-kernels]"                                 # from a checkout; numba compiles the CPU kernels
truestar switches                                            # prints what is set; you need nothing set
```

## 2. A model and a loss

Layers are configs and the parameters are a tree you hold. `@truestar.native` turns the function
into a program: it is translated from source, so shapes are checked before anything runs.

```python
import os
import tempfile

import torch

import truestar
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor

D, H, C, B = 16, 32, 4, 32
net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))


@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


def batches(n):
    for i in range(n):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(B, D, generator=g)
        yield x, x[:, :C].argmax(-1)
```

## 3. Train with a compiled step

`CompiledExecutor("cpu", "float32")` compiles forward, backward, clipping and AdamW into one
program. Its first call is compared with Truestar's float64 reference; a program that disagrees
is refused instead of returned.

```python
ex = CompiledExecutor("cpu", "float32")
step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor=ex)
ts, history = truestar.fit(step, step.init(net.init(seed=0)), batches(30))
print(f"loss {history[0].loss:.3f} -> {history[-1].loss:.3f}")
assert history[-1].loss < history[0].loss
```

## 4. See what was checked

```python
checked = [cp for cp in ex.programs if cp.max_error is not None]
print(f"{len(checked)} compiled program(s); largest error against float64: {max(cp.max_error for cp in checked):.1e}")
assert checked and all(cp.verified for cp in checked)
print(step.verification())
```

## 5. Export the trained model

`export` writes the `.tsx` file only after the program it holds matches the native program bit for
bit. The trained weights are inside the file.

```python
from truestar.export import export, load


@truestar.native
def predict(p: net.spec, x: Tensor["B", D]) -> Tensor["B", C]:
    return net(p, x)


path = os.path.join(tempfile.mkdtemp(), "classifier.tsx")
export(predict, (ts.params, torch.randn(2, D)), path, weights=["p"])
print("written:", os.path.getsize(path), "bytes")
```

## 6. Run the file

The runner needs no model class and no `torch.export`; it accepts another batch size than the example.

```python
x = torch.randn(7, D)
(out,) = load(path)(x)
assert torch.allclose(out, net(ts.params, x), atol=1e-5)
print("runner output matches the trained model at batch 7")
```

## Where next

* [train.md](train.md), [data.md](data.md) and [huggingface.md](huggingface.md) for real models.
* [train_options.md](train_options.md): clipping, accumulation, schedules and resume.
* [debug_step.md](debug_step.md): what a NaN looks like and how to find its op.
* An error code in a message: `truestar explain TS763`, or [ERRORS.md](../ERRORS.md).
