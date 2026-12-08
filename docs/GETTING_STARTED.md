# Getting started

New here: [FIRST_TEN_MINUTES.md](FIRST_TEN_MINUTES.md) takes an empty machine through the install, a
model and a compiled function checked against float64, a same bits check and a bad build traced to
the layer it broke; `tests/test_first_ten_minutes.py` runs every block of it. This page goes on from
there. Every command on it runs on a CPU, from the repository root of that install, with the files
in `examples/`; `tests/test_examples.py` runs the same examples and checks their output. Without
installing, run `PYTHONPATH=src python -m truestar` wherever this page says `truestar`. On a GPU
machine install the torch build pytorch.org gives for it instead of the CPU wheel.

## Check a model

```
truestar check examples/cpu_check.py
truestar check examples/check_model.py --backends cpu
python .truestar/repro/cpu_norm_0/repro.py
```

A model file defines `get_model()` (an `nn.Module`) and `get_inputs()` (a tensor or a tuple of
forward arguments). The model in `cpu_check.py` is clean: the report ends with `overall: OK`, exit 0.
`check_model.py` has a layer norm that computes the variance as `mean(x * x) - mean(x) ** 2` on
inputs near 3000, which cancels to rounding error in float32. Its check exits 1 and blames the
module:

```
  TS010 first divergent module: norm#0 (OnePassNorm), own error 9.7e+01 vs threshold 1.0e-04
overall: DIVERGENT
```

The check also writes a script that reproduces the error with plain PyTorch; the third line runs it
and exits 1 (reproduced). Add `--format agent` for JSON ([AGENT_INTERFACE.md](AGENT_INTERFACE.md)).

## Train, serve and export

```
python examples/quickstart.py
```

```
train: 30 compiled steps, loss 1.446 -> 0.420
train: step program verified against float64 on its first call: True (largest error 4.1e-07)
serve: POST /v1/completions -> 8 tokens, finish_reason length, usage 13 tokens
serve: step program verified against float64: True; the same request again gives the same bits: True
export: verified .tstar written, no torch.export; the runner matches the trained model at batch 5: True
OK
```

1. **Train.** A small classifier in `truestar.nn` with a `@truestar.native` loss.
   `truestar.train_step` builds forward, backward, clipping and AdamW as one program compiled for
   the CPU in float32 and checked against float64 on its first call; `truestar.fit` runs 30 steps
   ([TRAINING.md](TRAINING.md)).
2. **Serve.** `truestar serve` starts in the same process on a free port (the `tiny` preset: random
   weights, a byte tokenizer, nothing downloaded) and answers one `POST /v1/completions` twice with
   the same tokens and logprob bits ([SERVE.md](SERVE.md)).
3. **Export.** `truestar.export.export` writes the trained model to a `.tstar` file after the
   program it holds matches the native program bit for bit; `load` runs the file at batch 5 with no
   model class ([EXPORT.md](EXPORT.md)).

The largest error in the second line was 2.4e-07 on one Linux server and 4.1e-07 on another (both
torch 2.15.0+cpu); every other line was the same on both. `tests/test_quickstart_install.py` times
the install and the quickstart from an empty venv: 29.2 s in all on 2026-11-29 (Python 3.12, torch
2.15.0+cpu).

## Features and their examples

Each row runs on a CPU; `tests/test_examples.py` runs every example in it. Exit 1 is the
expected finding for the examples built to have one: `check_model.py`, `backward_model.py`,
`invariance_model.py`, the port and kernel candidates, `range_model.py` (it overflows in fp16) and
the replay of step 45, the spike. Every other row exits 0.

| feature | command | example | doc |
|---|---|---|---|
| check a model on every backend | `truestar check examples/check_model.py --backends cpu` | [check_model.py](../examples/check_model.py), [cpu_check.py](../examples/cpu_check.py) | [AGENT_INTERFACE.md](AGENT_INTERFACE.md) |
| check the backward pass | `truestar check examples/backward_model.py --backward --backends cpu` | [backward_model.py](../examples/backward_model.py) | [GRAD_CHECK.md](GRAD_CHECK.md) |
| record, upgrade, diff | `truestar record examples/record_diff_model.py -o before.tsrec --backend cpu --ops all`, then `truestar diff before.tsrec --replay` | [record_diff_model.py](../examples/record_diff_model.py) | [RECORD_DIFF.md](RECORD_DIFF.md) |
| batch invariance | `truestar invariance examples/invariance_model.py --backends cpu` | [invariance_model.py](../examples/invariance_model.py) | [INVARIANCE.md](INVARIANCE.md) |
| check a port | `truestar port examples/port_reference.py examples/port_candidate.py` | [port_reference.py](../examples/port_reference.py), [port_candidate.py](../examples/port_candidate.py) | [PORT_CHECK.md](PORT_CHECK.md) |
| check a kernel | `truestar kernel examples/kernel_reference.py examples/kernel_candidate.py --device cpu` | [kernel_reference.py](../examples/kernel_reference.py), [kernel_candidate.py](../examples/kernel_candidate.py) | [KERNEL_CHECK.md](KERNEL_CHECK.md) |
| low precision range | `truestar range examples/range_model.py --target fp16` | [range_model.py](../examples/range_model.py) | [RANGE.md](RANGE.md) |
| export and run a `.tstar` | `truestar export examples/export_model.py -o small_cnn.tstar` | [export_model.py](../examples/export_model.py), [quickstart.py](../examples/quickstart.py) | [EXPORT.md](EXPORT.md) |
| native functions | `python examples/native_function.py` | [native_function.py](../examples/native_function.py) | [FRONTEND.md](FRONTEND.md) |
| compiled executor on the CPU | `python examples/compiled_native.py` | [compiled_native.py](../examples/compiled_native.py) | [COMPILER.md](COMPILER.md) |
| `nn`, `optim`, `train_step`, `fit` | `python examples/nn_mlp.py` | [nn_mlp.py](../examples/nn_mlp.py), [nn_cnn.py](../examples/nn_cnn.py), [nn_gpt.py](../examples/nn_gpt.py) | [NN.md](NN.md), [TRAINING.md](TRAINING.md) |
| serve | `python examples/quickstart.py` | [quickstart.py](../examples/quickstart.py) | [SERVE.md](SERVE.md) |
| custom ops | `python examples/custom_op.py` | [custom_op.py](../examples/custom_op.py) | [CUSTOM_OPS.md](CUSTOM_OPS.md) |
| parallel layouts (simulated ranks) | `truestar parallel examples/parallel_model.py --layout tp=2,dp=2,ga=2,sp=1` | [parallel_model.py](../examples/parallel_model.py) | [PARALLEL.md](PARALLEL.md) |
| loss spike replay | `python examples/spike_demo.py run_dir`, then `truestar replay run_dir --step 45` | [spike_demo.py](../examples/spike_demo.py) | [SPIKES.md](SPIKES.md) |
| keyed random numbers | `python examples/rng_keyed.py` | [rng_keyed.py](../examples/rng_keyed.py) | [RANDOM.md](RANDOM.md) |
| training replay | `python examples/train_replay.py` | [train_replay.py](../examples/train_replay.py) | [TRAIN_REPLAY.md](TRAIN_REPLAY.md) |
| change pack | `python examples/changepack_upgrade.py` | [changepack_upgrade.py](../examples/changepack_upgrade.py) | [CHANGE_PACK.md](CHANGE_PACK.md) |
| evaluation certificate | `truestar evalcert run examples/evalcert_mlp.py -o cert.json --device cpu --batch-sizes 1,3,8` | [evalcert_mlp.py](../examples/evalcert_mlp.py) | [EVAL_CERT.md](EVAL_CERT.md) |
| CPU referee | `python examples/referee_dispute.py` | [referee_dispute.py](../examples/referee_dispute.py) | [REFEREE.md](REFEREE.md) |

These need a GPU and have no CPU example: `truestar fingerprint` ([CROSS_CHIP.md](CROSS_CHIP.md)),
`truestar fix` on [fix_demo.py](../examples/fix_demo.py) ([FIX.md](FIX.md)), `truestar compile
--precision auto` on [precision_model.py](../examples/precision_model.py)
([PRECISION.md](PRECISION.md)), the CUDA fault in [fault_demo.py](../examples/fault_demo.py), and
`truestar conform vllm` ([CONFORM_SERVING.md](CONFORM_SERVING.md)).

## In a notebook (Colab or Kaggle)

One command, in the first cell. The notebook's own PyTorch (with CUDA) stays: pip installs
Truestar, plus numba when the image lacks it.

```
%pip install "truestar[cpu-kernels]"
```

Then a verified compiled training step, on the CPU and on the notebook's GPU:

```python
import torch, truestar
from truestar import Tensor, nn, optim
from truestar.compiler import CompiledExecutor

D, H, C, B = 16, 64, 4, 32
net = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, C))

@truestar.native
def loss(p: net.spec, x: Tensor["B", D], y: Tensor["B", "i64"]) -> Tensor[()]:
    return nn.cross_entropy(net(p, x), y)

def batches(n, device):
    for i in range(n):
        x = torch.randn(B, D, generator=torch.Generator().manual_seed(i))
        yield x.to(device), x[:, :C].argmax(-1).to(device)

for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
    ex = CompiledExecutor(device, "float32")
    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor=ex)
    state, hist = truestar.fit(step, step.init(net.init(seed=0)), batches(30, device))
    ran = [cp for cp in ex.programs if cp.max_error is not None]
    print(device, "verified against float64:", all(cp.verified for cp in ran),
          f"largest error {max(cp.max_error for cp in ran):.1e}",
          f"loss {hist[0].loss:.3f} -> {hist[-1].loss:.3f}")
```

Measured 2026-11-30 in a fresh Kaggle notebook (T4 GPU, Python 3.13.16, torch 2.11.0+cu130):
`pip install "truestar[cpu-kernels]"` took 4.3 s and left torch and numba untouched. The CPU step
verified with largest error 2.4e-07, the T4 step with 4.3e-07, both 1.446 -> 0.420, and a second
run gave the same bits on each device. The cell's opening run takes about 70 s there (kernel
compiles; later runs reuse the cache). Colab was not run. pip leaves the notebook's torch alone when
it is between 2.8 and 2.15 (`pip show torch`); with an older torch pip would upgrade it, so install
a supported torch from pytorch.org before Truestar.

## Next

* The [tutorials](tutorials/index.md): train, fine tune, Hugging Face checkpoints, serve,
  distributed, export.
* [PORTING.md](PORTING.md) for PyTorch users, [SWITCHING.md](SWITCHING.md) for a full training loop
  and inference script, [the cookbook](cookbook/index.md) for short recipes.
* [ERRORS.md](ERRORS.md) for any `TS` code (`truestar explain <code>`); [SWITCHES.md](SWITCHES.md)
  for every `TRUESTAR_*` switch. No environment variable is needed; settings change from Python with
  `truestar.options(verify="all")`.
* Agents and JSON: [AGENTS.md](../AGENTS.md). Every doc: [index.md](index.md).
