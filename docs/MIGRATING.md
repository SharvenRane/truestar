# Migrating from PyTorch eager and torch.compile

This page is for a project that runs a PyTorch model eagerly or under `torch.compile` today and wants
the same model compiled by Truestar. It goes in the order a migration takes: check what you have,
compile the module you already have, open up the batch and sequence sizes, move the training step,
then map the `torch.compile` options you set. Every Python block on the page runs, top to bottom, as one
script on a CPU in `tests/test_tutorials.py`, so each block is code that works at this commit.

[PORTING.md](PORTING.md) is the call by call map from PyTorch to Truestar's own API, and
[SWITCHING.md](SWITCHING.md) rewrites one longer training loop natively. This page is the path for a
model you want to keep as it is first and rewrite later, or never.

## What changes and what does not

| under torch.compile | under Truestar |
|---|---|
| with default settings, a graph break runs the code it cannot trace in regular Python and compiles the parts around it | an import captures the whole forward or is refused with a TS code that names the op and your source line ([IR.md](IR.md)) |
| a new input shape may recompile | one compile per declared range of sizes ([DYNAMIC_SHAPES.md](DYNAMIC_SHAPES.md)); `compile_count` says how many; `compile_growing` compiles a new range, shape or Python branch on first use, each bitwise its static compile ([tutorial](tutorials/any_shape.md)) |
| the compiled result is trusted as it comes | the first call per shape signature is checked against a float64 reference interpreter before it returns ([cookbook](cookbook/verify_float64.md)) |
| a device to compile for | a device that cannot run is refused by name; outputs come back on the executor's device and never move to another one quietly ([COMPILER.md](COMPILER.md)) |
| an exception | a Truestar error carries a code such as `TS861` and ends with its fix and the full URL of that code's row in [ERRORS.md](ERRORS.md) |

The cost: the first call at a new shape signature runs the float64 check, so it is slower than the
calls after it. The measured numbers for that are in [COMPILER.md](COMPILER.md) (Compile behaviour,
Cold compile).

## 1. Check what torch.compile does to your model today

Before moving anything, compare the eager model and its `torch.compile` build with a float64 CPU
reference. `truestar.check` takes any `nn.Module`; a compiler joins the comparison as a backend
(`cpu+inductor`, `cuda+inductor`, [BACKENDS.md](BACKENDS.md)). Inductor on the CPU needs a C++
compiler on PATH; where there is none the backend is refused by name (TS001) and the block falls back
to the eager CPU check.

```python
import torch

import truestar

torch.manual_seed(0)
D, H, C = 20, 64, 5
model = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Linear(H, C)).eval()
x = torch.randn(32, D)

try:
    report = truestar.check(model, x, backends=["cpu", "cpu+inductor"])
except truestar.backends.BackendUnavailable as e:   # TS001: no C++ compiler for Inductor here
    print(str(e).splitlines()[0][:120])
    report = truestar.check(model, x, backends=["cpu"])
print(report.reference, report.status, [r.backend.name for r in report.results])
assert report.status == "ok"
```

`report.to_text()` names the first module and the ATen op that diverge when one does, and
`truestar check model.py --backends cpu,cuda,cuda+inductor` is the same from the shell
([GETTING_STARTED.md](GETTING_STARTED.md)).

## 2. Compile the module you have

`torch.compile(model)` becomes an import and a compile. `ir.import_module` turns the module into a
Truestar program once (through `torch.export`, so the whole forward is captured or the import is
refused), and `compile_program` compiles it for a device and dtype. The compiled program takes a list
of tensors and returns a list.

```python
from torch.export import Dim

from truestar import ir
from truestar.compiler import compile_program

batch = Dim("B", min=1, max=4096)
program = ir.import_module(model, (x,), dynamic_shapes=({0: batch},))
cp = compile_program(program, "cpu", "float32")      # "cuda" on a GPU; also "float16", "bfloat16"

for n in (1, 7, 300):                                # any batch in [1, 4096], one compile
    xb = torch.randn(n, D)
    out = cp([xb])[0]
    assert out.shape == (n, C)
    assert torch.allclose(out, model(xb), atol=1e-5)
assert cp.verified                                   # the first call was checked against float64
print(cp.report.counts())
```

`cp.report` lists what the program became: kernels, library steps and fallbacks
([COMPILER.md](COMPILER.md), Compile report). `compile_program(..., allow_fallback=False)` refuses a
program that needs a fallback step instead of running it, the strict form of `fullgraph=True`.

The program is a file you can keep. Saved once, it loads and runs with no PyTorch class in the
process ([SWITCHING.md](SWITCHING.md) section 4):

```python
import os
import tempfile

from truestar import export
from truestar.ir import serialize

path = os.path.join(tempfile.mkdtemp(prefix="truestar_migrate_"), "classifier.tstar")
serialize.save(program, path)
run = export.load(path, executor="cpu")              # compiled, checked on its first call
assert torch.allclose(run(x)[0], model(x), atol=1e-5)   # a list of outputs, as cp returns
```

## 3. Sizes that change: `dynamic=True` and `mark_dynamic`

Where `torch.compile(model, dynamic=True)` or `torch._dynamo.mark_dynamic(x, 1)` marks a size as
changing, Truestar takes the range up front. `compile_dynamic` compiles once for every size in the
range, and `prove` compiles the given shapes statically and compares the bits with the dynamic result
(TS1426 when they differ).

```python
from truestar.compiler.dynamic import compile_dynamic

layer = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)).eval()
seq = torch.randn(2, 8, 16)
dp = compile_dynamic(layer, (seq,), axes=[{1: "T"}], dims={"T": (2, 512)}, device="cpu")
for t in (3, 99, 512):                               # no recompile anywhere in [2, 512]
    s = torch.randn(2, t, 16)
    assert torch.allclose(dp([s])[0], layer(s), atol=1e-5)
dp.prove([(torch.randn(2, 37, 16),)])                # static compile of that shape, bits compared
```

A size the compiled program has to know is refused at import, not at the first wrong answer. A
linear algebra op needs a fixed matrix size, so `torch.linalg.inv` over a symbolic size is TS861. The
error names the op, the symbolic dim and your source line, and ends with its fix and the full URL of
the code's row:

```python
class Inverse(torch.nn.Module):
    def forward(self, a):
        return torch.linalg.inv(a)


a = torch.randn(4, 4) + 4 * torch.eye(4)
n = Dim("N", min=2, max=64)
try:
    ir.import_module(Inverse(), (a,), dynamic_shapes=({0: n, 1: n},))
except ir.core.UnsupportedOpError as e:
    message = str(e)
else:
    raise AssertionError("a symbolic matrix size was imported")
assert message.startswith("[TS861] aten.linalg_inv")
assert message.endswith("https://sharvenrane.github.io/truestar/ERRORS/#ts861")
print(message.splitlines()[-1][-110:])

fixed = compile_program(ir.import_module(Inverse(), (a,)), "cpu", "float32")   # a fixed size imports
assert torch.allclose(fixed([a])[0], torch.linalg.inv(a), atol=1e-5)
```

`truestar explain TS861` prints the same meaning and fix from the shell, with that URL on its
`docs:` line. As the last block does, a fixed size imports: drop the `dynamic_shapes` entry for that
dim and compile one program per size you serve.

## 4. A compiled training step

The usual compiled loop puts `torch.compile` on the model (or on the whole step) and keeps
`zero_grad`, `backward`, `step` in Python. In Truestar the step is one program: forward, loss,
backward, clipping and the optimizer update, with every piece of state in a `TrainState`. This is the
native form; [SWITCHING.md](SWITCHING.md) section 4 trains an imported program instead.

PyTorch:

```python
pt = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.GELU(), torch.nn.Linear(H, C))
opt = torch.optim.AdamW(pt.parameters(), lr=3e-3, weight_decay=0.01)
step_fn = pt   # torch.compile(pt) on a machine with a working compiler
y = (x[:, :C] + 0.5 * x[:, C:2 * C]).argmax(-1)
for _ in range(20):
    loss = torch.nn.functional.cross_entropy(step_fn(x), y)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pt.parameters(), 1.0)
    opt.step()
pt_final = loss.item()
```

Truestar:

```python
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor

net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))


@truestar.native
def loss_fn(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)


step = truestar.train_step(loss_fn, optim.AdamW(lr=3e-3, weight_decay=0.01), clip=1.0,
                           executor=CompiledExecutor("cpu", "float32"))
ts = step.init(net.init(seed=0))                     # params, optimizer slots, step count
first = None
for _ in range(20):
    ts, r = step(ts, x, y)
    first = float(r.loss) if first is None else first
print(f"truestar loss {first:.3f} -> {float(r.loss):.3f}; torch final {pt_final:.3f}")
assert float(r.loss) < first
```

The two runs start from different weights (torch's initializer and Truestar's keyed one), so the loss
values differ; both fall. To start from the same weights, copy them once: the layouts are torch's
([SWITCHING.md](SWITCHING.md) section 4). `step.save(path, ts)` and `step.load(path)` checkpoint the
whole state, and a resumed run continues the uninterrupted one bit for bit
([cookbook](cookbook/deterministic_training.md)).

## 5. torch.compile options and their counterparts

| torch.compile | Truestar | where |
|---|---|---|
| `torch.compile(model)` | `compile_program(ir.import_module(model, args), device, dtype)` | section 2 |
| `backend="inductor"` | the device of `compile_program` or `CompiledExecutor`: `"cuda"`, `"rocm"`, `"cpu"`, `"metal"` | [COMPILER.md](COMPILER.md) |
| `fullgraph=True` | always: the import captures the whole forward or refuses; `allow_fallback=False` also refuses fallback steps | [IR.md](IR.md) |
| `dynamic=True`, `mark_dynamic` | `dynamic_shapes=` on import, or `compile_dynamic(..., dims={"T": (lo, hi)})` | section 3 |
| recompiles, `TORCH_LOGS="recompiles"` | `CompiledExecutor.compile_count`, `cp.report` | [COMPILER.md](COMPILER.md) |
| `mode="reduce-overhead"` (CUDA graphs) | on by default for CUDA programs from the second call at a signature, checked bitwise against the ordinary call (TS801); `graphs="off"` turns it off | [COMPILER.md](COMPILER.md), Automatic graphs |
| `mode="max-autotune"` | launch configs are tuned on a kernel's first launch and stored on disk; `TRUESTAR_TUNE=off` skips the search | [COMPILER.md](COMPILER.md) |
| `TORCHINDUCTOR_CACHE_DIR` | `TRUESTAR_CACHE_DIR`; a cached record stands for the float64 check of a new process only through its sealed check receipt (TS1356; `TRUESTAR_RECHECK=1` checks again, TS1355) | [COMPILER.md](COMPILER.md), Compile cache |
| `torch.use_deterministic_algorithms(True)` | `deterministic=True` on `compile_program` or `CompiledExecutor` | [cookbook](cookbook/cross_gpu_bitwise.md) |
| `torch.backends.cuda.matmul.allow_tf32` | `allow_tf32=` (default: follows PyTorch's setting at every call) | [COMPILER.md](COMPILER.md) |
| `torch.autocast` around a compiled step | `train_step(..., precision="bf16")` | [PORTING.md](PORTING.md) |
| `torch.utils.checkpoint` | `memory_budget=` with `recompute=True` | [MEMORY.md](MEMORY.md) |
| `torch.export` then a converter | `truestar export model.py -o model.tstar` | [EXPORT.md](EXPORT.md) |

Environment switches are listed with what each does to the bits in [SWITCHES.md](SWITCHES.md); with
none set you get the defaults the tests run.

## Limits

* The importer goes through `torch.export`: Python control flow that depends on tensor values has to be
  expressible there, or written natively with `@truestar.native`, where `if` and `for` on tensors become
  IR control flow ([FRONTEND.md](FRONTEND.md)).
* What the importer covers is measured in [MODEL_COVERAGE.md](MODEL_COVERAGE.md); families it cannot
  import exactly are refused by name (TS940, TS941, TS942) instead of imported wrongly.
* Inductor as a `truestar.check` backend needs a working Inductor on that device (a C++ compiler on
  the CPU); without one it is refused with TS001, as section 1 shows.
