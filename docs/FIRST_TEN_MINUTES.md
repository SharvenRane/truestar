# The first ten minutes

Four steps on a CPU, top to bottom in one shell: install, check a model and a compiled function
against float64, check that a model gives the same bits twice, then find which of two layers a
bad build broke; an optional fifth step finds that layer by splicing. `tests/test_first_ten_minutes.py` runs every block of this page in order, from an
empty folder, and checks the exit code and the output lines shown under each block. It skips one block,
the install block (it installs the package itself; the test runs the checkout's `src` instead).

Measured once on a 32 vCPU Linux server on 2026-12-06 (Python 3.12, torch 2.15.0+cpu, numba
0.68.1, 2 numba threads, empty compile caches): the install took 30 s with the wheels already
downloaded, and steps 1 to 4 after it took 56 s, 86 s in all. The wheel download (300 MB, 210 MB
of it torch) is not counted.

The first compiled call on a machine (`python native.py` in step 2) also builds Truestar's shared
CPU kernels with numba, once; numba keeps them, and later runs load them in about 2 s. From a fresh
`pip install` on 2026-12-06 that first call took 119 s on a 64 vCPU Linux server and 96 s on a
Windows desktop (Python 3.12, torch 2.15.0+cpu, numba 0.68.1); it prints one line saying so while
it builds.

No clone is needed for steps 2 to 5: every block writes its own files. In an empty folder,
`pip install "truestar[cpu-kernels]"` (after the CPU torch line) replaces the clone and the last
install line. On Windows, activate the venv with `.venv\Scripts\activate`; the blocks are bash
(heredocs, `PYTHONPATH=badbuild cmd`), so run them in Git Bash or WSL, or save each file by hand and
set `$env:PYTHONPATH = "badbuild"` in PowerShell for the bad build steps (remove it afterwards with
`Remove-Item Env:PYTHONPATH`). Every block ran on Windows 11 with the outputs shown.

## 1. Install

```sh
git clone https://github.com/SharvenRane/truestar
cd truestar
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install ".[cpu-kernels]"
```

`cpu-kernels` adds numba, which compiles Truestar's CPU kernels. Truestar supports PyTorch 2.8 to
2.15 ([COMPATIBILITY.md](COMPATIBILITY.md)). Every later block runs from this folder.

```sh
truestar backends
```

```text
"name": "cpu",
```

The JSON lists the backends PyTorch can use here; on a machine without a GPU that is `cpu`.

## 2. Check a model and a compiled function against float64

A model file defines `get_model()` and `get_inputs()`. This one has two layers, `layer1`
(linear, tanh) and `layer2` (linear, GELU):

```sh
cat > toy.py <<'EOF'
import torch
from torch import nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Linear(16, 32), nn.Tanh())
        self.layer2 = nn.Sequential(nn.Linear(32, 4), nn.GELU())

    def forward(self, x):
        return self.layer2(self.layer1(x))


def get_model():
    torch.manual_seed(0)
    return Toy().eval()


def get_inputs():
    torch.manual_seed(1)
    return torch.randn(8, 16)
EOF
truestar check toy.py
```

```text
[OK] cpu: CPU
...
overall: OK
```

`truestar check` runs the model on every backend here and compares each module with a float64
CPU reference; exit 0 means every module is within its threshold.

A function written for Truestar itself is compiled to CPU kernels, and its first call is checked
against Truestar's float64 reference before the result is returned:

```sh
cat > native.py <<'EOF'
import torch

import truestar
from truestar import Tensor, ops
from truestar.compiler import CompiledExecutor

ex = CompiledExecutor("cpu", "float32")


@truestar.native(executor=ex)
def mlp(x: Tensor["B", 16], w1: Tensor[16, 64], w2: Tensor[64, 4]) -> Tensor["B", 4]:
    return ops.tanh(x @ w1) @ w2


g = torch.Generator().manual_seed(0)
x, w1, w2 = (torch.randn(8, 16, generator=g), torch.randn(16, 64, generator=g),
             torch.randn(64, 4, generator=g))
y = mlp(x, w1, w2)
cp = ex.programs[0]
print("output", tuple(y.shape), y.dtype)
print("verified against float64 on its first call:", cp.verified)
print(f"largest error {cp.max_error:.1e}")
EOF
python native.py
```

```text
output (8, 4) torch.float32
verified against float64 on its first call: True
```

The third line prints the largest error the check measured (2.7e-08 on the server above). More on
native functions: [FRONTEND.md](FRONTEND.md), [COMPILER.md](COMPILER.md).

## 3. The same bits, run after run

`truestar bits record` runs the model compiled by Truestar and stores the sha256 of its outputs;
`truestar bits check` runs it again and compares bit for bit (exit 1 when a bit changed):

```sh
truestar bits record toy.py -o BITS.json
truestar bits check BITS.json
```

```text
truestar bits: recorded BITS.json
truestar bits check: UNCHANGED
```

In CI, `bits check` fails a pull request that changes numerics unless the new fingerprint is
acknowledged in `BITS_ACK.txt` ([BISECT.md](BISECT.md)).

## 4. Find the layer a bad build broke

Record the good environment twice over: a dump of every module's output (`--engine eager --dump`)
and a recording of every module's inputs and outputs for replay:

```sh
truestar bits record toy.py -o EAGER.json --engine eager --dump
truestar record toy.py -o before.tsrec --backend cpu --ops all
```

```text
dump EAGER.safetensors
recorded 7 module calls
```

The stand in for a bad build is a `sitecustomize.py`, which Python imports at start up from any
folder on `PYTHONPATH`. It swaps float32 `torch.tanh` for a fast rational approximation, the kind
of change a new kernel library can bring; float64 is left exact:

```sh
mkdir -p badbuild
cat > badbuild/sitecustomize.py <<'EOF'
import torch

exact_tanh = torch.tanh


def tanh(x):
    if x.dtype != torch.float32:
        return exact_tanh(x)
    return x * (27 + x * x) / (27 + 9 * x * x)


torch.tanh = tanh
EOF
PYTHONPATH=badbuild truestar bits check BITS.json    # exits 1
```

```text
truestar bits check: CHANGED
```

The gate sees that the bits changed. To find where, replay the recording under the bad build:
every module runs alone on its recorded inputs.

```sh
PYTHONPATH=badbuild truestar diff before.tsrec --replay    # exits 1
```

```text
Verdict: DIVERGENT: a module's own result changed beyond what precision explains
First module whose own result changed: layer1.1#0 (Tanh)
...
(the recorded result is closer to exact)
...
Modules that own a change (first 1 of 1):
```

`layer1.1` is the tanh of `layer1`. `layer2` changed too, but only because its input did: the
replay counts it as inherited, and the float64 calibration says the recorded (good) result is the
closer one. `truestar firstdiff` gives the same answer from the dumps, without the model:

```sh
PYTHONPATH=badbuild truestar bits check EAGER.json    # exits 1
```

```text
truestar bits check: CHANGED
first tensor that differs: layer1.1.out0
```

```sh
truestar firstdiff EAGER.safetensors EAGER.current.safetensors    # exits 1
```

```text
truestar firstdiff: DIVERGENT: 1 of 7 tensors bit identical
first divergent: layer1.1.out0 (different) 256 of 256 elements differ
then layer1.out0
then layer2.0.out0
```

`bits check` saved the bad build's dump as `EAGER.current.safetensors`; `firstdiff` lists the tensors in
execution order and names the first one whose bits differ. Without the `PYTHONPATH` prefix the
same commands exit 0 again. More: [RECORD_DIFF.md](RECORD_DIFF.md) for `record` and `diff`,
[BISECT.md](BISECT.md) for `bits`, `firstdiff` and `bisect`.

## 5. Optional: splice the good run into the bad one

`truestar splice` asks the same question a third way. It replays the model under the bad build
and pastes in the good run's output of one layer at a time, from the recording of step 4, until
the output matches again; then it runs the suspect alone on the good input:

```sh
PYTHONPATH=badbuild truestar splice before.tsrec --backend cpu    # exits 1
```

```text
Verdict: DIVERGENT: first culprit is layer layer1.1 (Tanh)
Replays: 5 (4 model, 1 single layer)
[TS2110] layer layer1.1 (Tanh) diverges on its own
```

Five replays settle it, 2.5 s measured on a Linux server with 2 numba threads; the count grows
with the log of the number of layers. More: [DEBUGGER.md](DEBUGGER.md).

## Next

[GETTING_STARTED.md](GETTING_STARTED.md) has a check that blames a real numerical bug and writes a
repro, a verified training step with a server call and an export, and a table of every feature
with its example.
