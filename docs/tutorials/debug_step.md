# Find the op behind a NaN

A step whose loss or gradient is not finite is not applied: it raises `NonFiniteStep` (TS763) and
names the first op whose result is not finite while its inputs were, with the line of your function
that made it. This page plants that failure and reads the report. Every block runs, in order, as one
script on a CPU (`tests/test_tutorials.py`).

## 1. A loss that can go wrong

The loss takes a square root of a value that a bad batch makes negative.

```python
import torch

import truestar
from truestar import Tensor, ops, optim
from truestar.fitting import NonFiniteStep


@truestar.native
def sqrt_loss(p: {"w": Tensor[3, 1, "f64"]}, x: Tensor["B", 3, "f64"]) -> Tensor["f64"]:
    return ops.sum(ops.sqrt(x @ p["w"]))


step = truestar.train_step(sqrt_loss, optim.SGD(lr=0.1))
ts = step.init({"w": torch.tensor([[1.0], [-2.0], [0.5]], dtype=torch.float64)})
```

## 2. The step that refuses

The batch `[1, 1, 1]` gives `1 - 2 + 0.5 = -0.5`, and `sqrt(-0.5)` is NaN.

```python
bad = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
try:
    step(ts, bad)
except NonFiniteStep as e:
    err = e
else:
    raise AssertionError("a non finite step was applied")
print(str(err))
assert err.code == "TS763" and "sqrt" in str(err)
assert ts.step == 0                      # the state from before the call is untouched
```

## 3. Read the report

`err.report` is the same finding as a dict, for a script that wants to act on it.

```python
print(sorted(err.report))
```

## 4. Fix the input and go on

```python
good = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float64)
ts, r = step(ts, good)
print("finite step:", r.loss, "step", ts.step)
assert ts.step == 1
```

`truestar explain TS763` prints the meaning and the next thing to try. With mixed precision and a
loss scaler (`precision="f16"`) such a step is skipped and the scale lowered instead of raising.

## Where next

* Every code and its fix: [ERRORS.md](../ERRORS.md). Debugging tools: [DIAGNOSTICS.md](../DIAGNOSTICS.md).
* [first_steps.md](first_steps.md) for the whole path.
