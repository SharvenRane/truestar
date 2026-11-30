# Porting from PyTorch

This page puts PyTorch code and the Truestar code that does the same job side by side, one task per
section. Every Python block on the page runs, top to bottom, as one script on a CPU in
`tests/test_tutorials.py`, so the code here is the code that works today. Each Truestar block is
followed by a check against the PyTorch block above it where the two can be compared.

[SWITCHING.md](SWITCHING.md) walks through one longer training loop and one inference script; the
[tutorials](tutorials/index.md) go task by task (train, fine tune, serve, distributed, export).
Every public name used here is in the [API reference](api/index.md).

## The map

| PyTorch | Truestar | note |
|---|---|---|
| `torch.nn.Module` subclass | a layer config from `truestar.nn`, or `@nn.layer` class | holds sizes, never tensors |
| `model.parameters()`, `state_dict()` | `p = net.init(seed=0)`: a nested dict you hold | same seed, same bits on every machine |
| `model(x)` | `net(p, x)` | eager, through PyTorch kernels |
| `torch.compile(model)` | `@truestar.native` function | compiled ahead of time from source; checked against float64 on its first call |
| `model.train()` / `model.eval()` | `training: bool` argument of the native function | two programs; the eval program has no dropout op |
| `loss.backward()`, `opt.step()`, `zero_grad()` | `step = truestar.train_step(loss, opt)`, `ts, r = step(ts, x, y)` | forward, backward, clipping and update in one program |
| `torch.optim.AdamW(model.parameters(), ...)` | `truestar.optim.AdamW(...)` | the state lives in the `TrainState` |
| `lr_scheduler.LambdaLR` | `lr=optim.warmup_cosine(...)` (any schedule object) | computed on the host per step; never recompiles |
| `clip_grad_norm_` | `train_step(..., clip=1.0)` | inside the step program |
| `torch.save(model.state_dict())` | `nn.save_params(path, p)` | plain safetensors with dotted names |
| `torch.save({"model", "opt"})` | `step.save(path, ts)` / `step.load(path)` | resumes bit for bit |
| `torch.utils.data.DataLoader` | `truestar.data.Loader` | the same batches on every machine and worker count |
| `torch.func.grad` | `truestar.grad(fn, wrt="p")` | the IR autodiff pass |
| `torch.autocast` | `train_step(..., precision="bf16")` | autocast of linear, matmul, conv and attention |
| `DistributedDataParallel` | `train_step(..., data_parallel=comm)` | [tutorials/distributed.md](tutorials/distributed.md) |
| `torch.export` / `torch.onnx.export` | `truestar.export.export(...)`, `truestar export` | refuses to write an artifact that did not verify |

Errors carry a code (`TS861`); `truestar explain TS861` prints what it means and the fix, and the
whole table is [ERRORS.md](ERRORS.md).

## 1. A model

PyTorch:

```python
import torch

torch.manual_seed(0)
D, H, C = 20, 64, 5
pt_model = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Linear(H, C))
x = torch.randn(32, D)
y = (x[:, :C] + 0.5 * x[:, C:2 * C]).argmax(-1)
pt_logits = pt_model(x)
```

Truestar: the layer is a config, the parameters are a tree you hold.

```python
import truestar
from truestar import Tensor, nn, optim

net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))
p = net.init(seed=0)                        # {"0": {"w", "b"}, "2": {"w", "b"}}
print(sorted(p), tuple(p["0"]["w"].shape))  # ['0', '2'] (64, 20): weight is [out, in], as in PyTorch
logits = net(p, x)                          # eager, through PyTorch kernels
```

The weight layout matches `torch.nn.Linear`, so trained PyTorch weights copy straight in:

```python
p_from_torch = {"0": {"w": pt_model[0].weight.detach(), "b": pt_model[0].bias.detach()},
                "2": {"w": pt_model[2].weight.detach(), "b": pt_model[2].bias.detach()}}
assert torch.allclose(net(p_from_torch, x), pt_logits, atol=1e-6)
```

For a model that already exists in PyTorch or Hugging Face, the importer brings the whole thing in
once (SWITCHING.md, section 4); `truestar.models.from_pretrained` reads decoder checkpoints
natively ([MODELS.md](MODELS.md)).

## 2. A custom layer

PyTorch:

```python
class PtResidual(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim)
        self.ff = torch.nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.ff(self.norm(x))
```

Truestar: `@nn.layer` makes a frozen config; `children()` names the sublayers and `forward` takes
the parameter tree first. The body is written with `truestar.ops` and plain Python on the config.

```python
@nn.layer
class Residual(nn.Layer):
    dim: int

    def children(self):
        return {"norm": nn.LayerNorm(self.dim), "ff": nn.Linear(self.dim, self.dim)}

    def forward(self, p, x):
        return x + self.ff(p["ff"], self.norm(p["norm"], x))


block = Residual(8)
pb = block.init(seed=1)
print(block(pb, torch.randn(2, 8)).shape)   # torch.Size([2, 8])
```

## 3. A forward pass, compiled

PyTorch: `torch.compile(pt_model)`. Truestar: a native function. Its arguments are typed: `net.spec`
for the parameter tree, `Tensor["B", D]` for a batch of any size `B`. A shape mistake is reported at
decoration time with the line, before any data exists.

```python
from truestar.compiler import CompiledExecutor

ex = CompiledExecutor("cpu", "float32")


@truestar.native(executor=ex)
def predict(p: net.spec, x: Tensor["B", D]) -> Tensor["B", "i64"]:
    return net(p, x).argmax(-1)


labels = predict(p_from_torch, x)
assert torch.equal(labels, pt_logits.argmax(-1))
print("verified against float64 on the first call:", ex.last.verified)
```

Without `executor=`, a native function runs on the float64 reference interpreter: exact, and slow.
Pass `CompiledExecutor("cpu")` or `CompiledExecutor("cuda")` for speed; the first call of each
compiled program is checked against that reference, and a program that disagrees is refused rather
than returned ([COMPILER.md](COMPILER.md)).

## 4. A training loop

PyTorch:

```python
opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-2)
for i in range(20):
    loss = torch.nn.functional.cross_entropy(pt_model(x), y)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pt_model.parameters(), 1.0)
    opt.step()
print("torch loss", float(loss))
```

Truestar: the loss is a native function; `train_step` builds forward, backward, clipping and AdamW
as one program; `fit` runs it over batches. The state (parameters, moments, step count) is an
explicit `TrainState`.

```python
@truestar.native
def loss_fn(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


step = truestar.train_step(loss_fn, optim.AdamW(lr=1e-2), clip=1.0, executor="cpu")
ts = step.init(net.init(seed=0))
ts, history = truestar.fit(step, ts, [(x, y)] * 20)
print("truestar loss", history[-1].loss, step.verification())
assert history[-1].loss < history[0].loss and step.verification()["verified"]
```

`executor="cpu"` is the compiled CPU executor in float32; `"cuda"`, `"cuda:bfloat16"` and so on
work the same way. Each `StepResult` in `history` has `loss`, `grad_norm`, `lr` and `step`.
`step.verification()` says whether the compiled programs passed their float64 check.

## 5. Evaluation mode and dropout

PyTorch flips a flag on the module. Truestar compiles two programs from one function, because
`training` is a static argument:

```python
net_d = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Dropout(0.2), nn.Linear(H, C))


@truestar.native
def loss_d(p: net_d.spec, x: Tensor["B", D], y: Tensor["B", "i64"], training: bool = False) -> Tensor[()]:
    return nn.cross_entropy(net_d(p, x, training=training), y)


step_d = truestar.train_step(loss_d, optim.AdamW(lr=1e-2), static={"training": True}, executor="cpu")
ts_d, _ = truestar.fit(step_d, step_d.init(net_d.init(seed=0)), [(x, y)] * 5)
eval_loss = float(loss_d(ts_d.params, x, y))    # training=False: no dropout op in this program
```

Dropout masks are keyed by the seed, the step and the call site, so step 5 draws the same mask after
a resume and on every chip ([RANDOM.md](RANDOM.md)).

## 6. Schedules

```python
sched = optim.warmup_cosine(3e-3, warmup=5, total=50)
print([round(sched(s), 5) for s in (0, 5, 49)])
opt_s = optim.AdamW(lr=sched, weight_decay=0.01)
```

A schedule is a function of the step number, evaluated on the host and passed into the step program
as an input, so changing the learning rate never recompiles. `optim` also has `warmup_linear`,
`step_decay`, `multistep`, `exponential`, `polynomial`, `cosine_restarts` and `one_cycle`.

## 7. Saving and loading

PyTorch:

```python
import os
import tempfile

tmp = tempfile.mkdtemp()
torch.save(pt_model.state_dict(), os.path.join(tmp, "model.pt"))
```

Truestar: parameters alone, or the whole training state.

```python
nn.save_params(os.path.join(tmp, "weights.safetensors"), ts.params)
p_loaded = nn.load_params(os.path.join(tmp, "weights.safetensors"))
assert torch.equal(p_loaded["0"]["w"], ts.params["0"]["w"])

step.save(os.path.join(tmp, "run.safetensors"), ts)          # params, optimizer slots, step count
ts_resumed = step.load(os.path.join(tmp, "run.safetensors"))
assert ts_resumed.step == ts.step
```

`save_params` writes plain safetensors with dotted names (`0.w`, `2.b`), readable by any
safetensors reader.

## 8. Data loading

PyTorch: `DataLoader(TensorDataset(xs, ys), batch_size=64, shuffle=True)`. Truestar:

```python
from truestar.data import ArraySource, Loader

xs = torch.randn(512, D)
ys = (xs[:, :C] + 0.5 * xs[:, C:2 * C]).argmax(-1)
loader = Loader(ArraySource(xs, ys), 64, seed=0)
first = next(iter(loader))
print(len(first), tuple(first[0].shape))      # 2 (64, 20)
ts2, hist2 = truestar.fit(step, step.init(net.init(seed=0)), loader)
print("one epoch,", len(hist2), "steps")
```

The order depends only on the seed, the epoch and the sample count, so every machine, worker count
and worker mode sees the same batches; `rank=` and `world=` shard it for data parallel training
([DATA.md](DATA.md)).

## 9. Gradients of any function

PyTorch: `torch.func.grad(f)(params, x)`. Truestar:

```python
value, g = truestar.grad(loss_fn, wrt="p")(p, x, y)
print(float(value), sorted(g))                 # the gradient tree has the structure of p
```

## 10. What changes in how you write code

* **Shapes are types.** `Tensor["B", 16]` names a symbolic batch and a fixed width; a mismatch is a
  `ShapeError` that names the op, the operands and the line.
* **No in place updates.** A layer returns new values; batch norm statistics come back as a second
  tree (`y, s2 = layer(p, s, x, training=True)`).
* **Python control flow on values compiles** (loops and branches are translated from source,
  [FRONTEND.md](FRONTEND.md)); a size that depends on data (`nonzero`, `masked_select`) is refused
  with a code, because the program needs fixed or symbolic shapes.
* **Environment switches are optional.** With none set you get the defaults the tests run;
  [SWITCHES.md](SWITCHES.md) lists them.
