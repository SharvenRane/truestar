# Export and deploy

`truestar.export.export` turns a PyTorch model into a `.tstar` artifact and verifies it before it
writes anything: the imported program is run by Truestar's float64 reference and compared with the
model at the example batch size and a second one. An artifact that does not verify is not written.
The runner then executes the file with no model class, no `torch.export` and no source. Every block
runs, in order, as one script on a CPU (`tests/test_tutorials.py`).

## 1. Export

```python
import os
import subprocess
import sys
import tempfile

import torch

from truestar.export import export, load

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.ReLU(),
                            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 4)).eval()
tmp = tempfile.mkdtemp()
path = os.path.join(tmp, "model.tstar")
res = export(model, torch.randn(2, 3, 16, 16), path)
print(res.to_text())
```

Dim 0 of every input is symbolic (`B`) unless you pass `dynamic_batch=False`; more symbolic dims go
in `dynamic_dims={"x": {2: "H"}}`, and each symbol is verified at a second size.

## 2. Run the artifact

`load` returns a `Runner`. Called with tensors, it returns the list of outputs.

```python
runner = load(path)
x = torch.randn(7, 3, 16, 16)                   # another batch size than the example
(out,) = runner(x)
with torch.no_grad():
    want = model(x)
print("largest difference to the model:", float((out - want).abs().max()))
assert torch.allclose(out, want, atol=1e-5)
print(runner.signature())
```

## 3. In a fresh process, from the command line

The artifact carries its program and weights; nothing of the model's code is needed to run it.

```python
from truestar.interop.safeload import load_structured, save_structured

x_path, y_path = os.path.join(tmp, "x.safetensors"), os.path.join(tmp, "y.safetensors")
save_structured(x, x_path)                      # safetensors: Truestar never unpickles inputs by default
cli = [sys.executable, "-m", "truestar", "run", path, x_path, "-o", y_path]
subprocess.run(cli, check=True, capture_output=True)
saved = load_structured(y_path)
saved = saved[0] if isinstance(saved, (list, tuple)) else saved
assert torch.equal(saved, out)
info = subprocess.run([sys.executable, "-m", "truestar", "run", path, "--info"], capture_output=True, text=True)
print(info.stdout[:400])                        # signature, program hash, verification evidence
```

The same from a shell, for a model file that defines `get_model()` and `get_inputs()`:

```
truestar export model.py -o model.tstar
truestar run model.tstar inputs.safetensors -o outputs.safetensors
truestar run model.tstar --info
```

## 4. Deploy formats

`truestar export model.py -o model.onnx --to onnx` (also `litert`, `coreml`, `executorch`) writes a
deployment file and then checks that the target runtime computes the model, naming the converter
or the runtime when it does not ([EXPORT.md](../EXPORT.md)). `truestar conform` checks a file you
already deploy ([CONFORM.md](../CONFORM.md)).

## When export refuses

A refusal names a code and a fix: an op the IR cannot represent, a size that depends on data
(TS861), or an artifact that disagrees with the model. `truestar explain <code>` prints the fix;
[ERRORS.md](../ERRORS.md) lists them all. Limits (dynamic dims beyond dim 0 per op) are in
[EXPORT.md](../EXPORT.md).
