# Read a refused result

A compiled program's first call is checked against Truestar's float64 reference. When a result is
wrong it is not returned: the call raises `ProgramMismatchError`, which names the op, the value's
shape and dtype, the first element that is off with both numbers, how many elements are off, and what
to do next. This page plants a compiler bug, reads the error, and shows that the next call is checked
again. Every block runs, in order, as one script on a CPU (`tests/test_tutorials.py`).

## 1. A program and a planted bug

`triu` keeps the upper triangle of a matrix. The plant swaps its lowering rule for one that keeps the
first diagonal below as well: the kind of off by one a compiler bug makes.

```python
import torch

from truestar import ir
from truestar.compiler import compile_program, lower
from truestar.compiler.runtime import ProgramMismatchError

b = ir.Builder("upper")
x = b.input("x", torch.float32, (4, 5))
prog = b.build([b.op("triu", b.op("mul", x, x), diagonal=0)])
xv = torch.arange(1.0, 21.0).reshape(4, 5)

right_rule = lower.RULES["triu"]


def off_by_one(L, node):
    node.attrs["diagonal"] -= 1
    try:
        return right_rule(L, node)
    finally:
        node.attrs["diagonal"] += 1


lower.RULES["triu"] = off_by_one
cp = compile_program(prog, "cpu", "float32")
```

## 2. The call that refuses

```python
try:
    cp([xv])
except ProgramMismatchError as e:
    err = e
else:
    raise AssertionError("a wrong result was returned")
print(str(err))
```

The message reads, from the top: the program, device and dtype; the region and the kernel with every
op fused in it; the value's error against its bar; `op: triu`, found by compiling each op of the
kernel alone on the reference inputs; then

```
  where: %triu [4, 5] float32: first divergent element [1, 0] (row major): got 36, float64 0; 3 of 20 elements over the bar
  fix: nothing in your model: op triu is a Truestar compiler bug on these inputs. ...
```

## 3. The same facts as fields

```python
d = err.divergence
print(err.op, d["shape"], d["dtype"], d["first"], d["over"], "of", d["numel"])
assert err.op == "triu" and d["first"]["index"] == [1, 0]
assert d["first"]["got"] == 36.0 and d["first"]["want"] == 0.0 and d["over"] == 3
assert err.hint.startswith("fix: ")
```

`first` is the first element over the bar in row major order, `worst` the farthest one; `got` is the
device's number and `want` float64's. A NaN or infinity on one side only counts as over any bar, and
the hint then points at sentinels (`sentinels="nan,div"`), which name the first op that makes one.

## 4. Fix the rule and go on

A program that failed is never marked verified, so the next call is checked again.

```python
lower.RULES["triu"] = right_rule
cp = compile_program(prog, "cpu", "float32")
out = cp([xv])[0]
assert torch.equal(out, torch.triu(xv * xv))
print("verified:", out[1].tolist())
```

## Where next

* Where each step's time and error go: [profile.md](profile.md).
* A training step that goes NaN: [debug_step.md](debug_step.md).
* Every code and its fix: [ERRORS.md](../ERRORS.md); the checks: [COMPILER.md](../COMPILER.md).
