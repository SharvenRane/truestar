# Any shape, any branch

You end with one handle that serves a model at sizes nobody declared and through a Python `if` on a
tensor value that no example took, every result checked and bit for bit the result of compiling that
exact shape on its own. Every block runs, top to bottom, as one script on a CPU.

The tools under it are in [DYNAMIC_SHAPES.md](../DYNAMIC_SHAPES.md): `compile_dynamic` serves a declared
range and refuses a size outside it (TS1420); a traced import runs the branches its examples took and
refuses another (TS1771). `compile_growing` keeps both promises and compiles what is new on first use.

## 1. Sizes nobody declared

Start from one example. A new batch size compiles a range around it once; later sizes in that range
cost no compile.

```python
import torch
from truestar.compiler.growing import compile_growing

torch.manual_seed(0)
mlp = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)).eval()
gp = compile_growing(mlp, (torch.randn(4, 16),), device="cpu")
for b in (4, 7, 6, 3, 30, 1):
    y = gp([torch.randn(b, 16)])[0]
    assert y.shape == (b, 16)
print("ranges", [r for _, r in gp.segments], "static shapes", list(gp.statics))
```

7 starts a range [2, 8] that also takes 6 and 3; 30 grows [2, 32]; 1 is a size torch.export fixes,
so it compiles on its own. The example's own shape (4) stays the static compile it started with.

## 2. Past a declared range

Declare what you know; a size past it grows a segment next to it instead of being refused.

```python
from truestar.compiler.dynamic import DynamicShapeError, compile_dynamic

enc = torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True).eval()
x = torch.randn(2, 8, 32)
declared = compile_dynamic(enc, (x,), axes=[{1: "T"}], dims={"T": (2, 32)}, device="cpu")
try:
    declared([torch.randn(2, 40, 32)])
except DynamicShapeError as e:
    print("compile_dynamic:", e.code)                 # TS1420, refused
gp = compile_growing(enc, (x,), axes=[{1: "T"}], dims={"T": (2, 32)}, device="cpu")
for t in (8, 40, 64, 100):
    gp([torch.randn(2, t, 32)])
print(sorted(r["T"] for _, r in gp.segments))        # [(2, 32), (33, 64), (65, 128)]
```

## 3. A branch no example took

A Python `if` on a tensor value cannot be exported; the model is traced instead and the value it read
becomes a check. Here the first example has no mask set, so the masked branch is new on the second call:
it is traced then, compiled, and checked against float64 on its first run.

```python
class Gate(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, x, mask):
        h = self.a(x)
        if mask.any().item():
            return self.b(h) * mask.unsqueeze(-1)
        return torch.tanh(h)


gate = Gate().eval()
x = torch.randn(2, 3, 4)
off = torch.zeros(2, 3, dtype=torch.bool)
on = torch.tensor([[True, False, True], [False, False, True]])
gp = compile_growing(gate, (x, off), device="cpu")
y = gp([x, on])[0]
assert torch.allclose(y, gate(x, on), atol=1e-5)
print("branches traced on first use:", gp.stats.branches)
```

## 4. Check the promise

`prove` compiles each shape statically from scratch, taking the same branch, and compares every bit.

```python
rows = gp.prove([(x, on), (x, off), (torch.randn(5, 3, 4), torch.ones(5, 3, dtype=torch.bool))])
assert [r["differing"] for r in rows] == [0, 0, 0]
print(gp.stats)
```

`max_programs` (default 32) bounds what one handle compiles; past it a new shape is refused with
TS1420. `learn_branches=False` keeps the traced import's refusal (TS1771) instead of tracing.
