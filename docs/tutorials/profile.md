# Where time and error go

`truestar profile` times every step of a compiled program and, from the same run, says how far each
step's result is from Truestar's float64 reference. Time and precision are read off one table, step by
step, with the source line each step came from. Every block runs, in order, as one script on a CPU
(`tests/test_tutorials.py`); on a GPU the same calls time CUDA steps with events.

## 1. A small model, compiled

```python
import json

import torch

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import profile as P

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 8),
                            torch.nn.Softmax(-1)).eval()
x = torch.randn(32, 64)
prog = ir.import_module(model, (x,), name="small_mlp")
cp = compile_program(prog, "cpu", "float32")
```

## 2. Profile it

The first call compiles and checks every step against float64; it is reported apart and kept out of
the times. The calls after it are timed one step at a time.

```python
p = P.profile_program(cp, [x], iters=5, warmup=1)
print(P.to_text(p))
```

Each row is one step: its share of the time, milliseconds per call, the ops fused into it and their
source lines. The `err` column is the step's largest relative error against float64 on the first
call, and `of bar` is that error as a share of the bar the step is held to. A step near 100% is
where precision is tight; a step with `-` is not checked on its own (a library call, or a value only
the end to end verdict judges). When the first call was answered by the compile cache record of an
earlier verified call (TS1350), the errors are the ones that call measured, stored in the record.

## 3. The same numbers for a script or an agent

```python
for r in p["steps"]:
    e = r["error"]
    print(f"{r['step']:<28} {r['gpu_ms']:.4f} ms  " + (f"error {e['error']:.2e}, {100 * e['ratio']:.0f}% of its bar"
                                                     if e else "not checked alone"))
ranked = P.error_ranking(p)
assert ranked and ranked[0]["error"]["ratio"] <= 1.0      # every step passed its check
doc = P.to_agent(p)
assert doc["command"] == "profile" and "error" in doc["steps"][0]
print(json.dumps(doc["steps"][0]["error"]))
```

`error_ranking` lists the checked steps closest to their bar first. Read it next to the time table:
a slow step that is far from its bar is a candidate for a cheaper precision; a fast one near its bar
is not.

## 4. From the command line

```
truestar profile model.py --device cpu            # the table above
truestar profile model.py --format agent          # one JSON document, steps[].error included
```

`model.py` defines `get_model()` and `get_inputs()`. On CUDA the times are GPU event times
(docs/PROFILE.md explains how every launch is accounted for).

## Where next

* A result that is refused instead: [debug_mismatch.md](debug_mismatch.md).
* A training step that goes NaN: [debug_step.md](debug_step.md).
* How the bars are set: [TOLERANCE.md](../TOLERANCE.md). Profiling details: [PROFILE.md](../PROFILE.md).
