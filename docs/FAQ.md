# FAQ

Answers for a skeptical first reader. External sources were checked on 2026-11-24. Numbers come from
the dated status log in [QUALITY_BAR.md](QUALITY_BAR.md) or from the files in
[data/cross_chip/](data/cross_chip/); anything not measured yet says so.

## What is Truestar, in one paragraph?

A checker and a compiler for PyTorch models. `truestar check model.py` runs the model once in float64 on the CPU
as a reference, then replays every module alone on each backend (CPU float32, CUDA, MPS, or a
compiler or runtime such as Inductor, ONNX Runtime or TensorRT) with the reference inputs. It
reports the first module whose own error is over its threshold, the ATen op inside it, the line in
your code, and writes a repro script that needs only PyTorch. Truestar also compiles models itself
(an IR, a compiler and its own kernels): every compiled program is checked against float64 on its first
call per input shape signature (`TRUESTAR_VERIFY=all` checks every call), and the README feature table
says which parts are shipped, library or experimental.

## Why not just use torch.compile?

`torch.compile` makes a model faster. It does not tell you whether the answer is right, and it can
itself change the answer: PyTorch's issue tracker carries a `module: correctness (silent)` label,
and of the 1,062 issues with that label opened since 2025, 503 also carry `oncall: pt2` (counted in
the pain ledger, row P22). Truestar treats Inductor as one more backend to check:
`truestar check model.py --backends cuda+inductor`. See [BACKENDS.md](BACKENDS.md).

## Why not `torch.use_deterministic_algorithms(True)`?

It makes one GPU give the same bits run after run. It says nothing about whether those bits agree
with another GPU, another backend or the math. PyTorch's own reproducibility note says
"Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or
different platforms", and that results need not be reproducible "between CPU and GPU executions,
even when using identical seeds"
(https://docs.pytorch.org/docs/2.12/notes/randomness.html). NVIDIA's cuDNN documentation likewise
scopes its determinism to one GPU architecture and software version
(https://docs.nvidia.com/cudnn/operations/determinism.md). Determinism and correctness are
different questions; Truestar answers the second.

## Why not JAX?

JAX is a different framework, and switching frameworks is not a debugging step. It also does not
make results equal across chips: XLA's deterministic flags leave out nondeterministic ops, and its
autotuning picks kernels per GPU architecture (https://openxla.org/xla/determinism). Where JAX is
ahead, Truestar says so: JAX's keyed random numbers already give the same uniform bits on CPU, GPU
and TPU, and Truestar's keyed random ops follow the same idea ([RANDOM.md](RANDOM.md)). If you have
a Flax port of a PyTorch model, `truestar port reference.py jax:candidate.py` checks that the two
compute the same model ([PORT_ENGINES.md](PORT_ENGINES.md)).

## How is float64 a fair reference?

float64 carries 53 bits of mantissa against 24 for float32, 11 for float16 and 8 for bfloat16. The
rounding error a float64 run adds is about nine orders of magnitude below a float32 run's, so for
the question "is this float32 or float16 result right" the float64 result is the closest thing to
the exact answer that runs on any machine. It is also vendor neutral: every vendor checker we know
of uses its own CPU path as ground truth and covers one runtime; the float64 CPU path belongs to no
backend under test.

Where it is not fair, and what Truestar does about it:

* **Your model can downcast inside the reference.** `.float()`, `.to(torch.float32)` or
  `softmax(..., dtype=torch.float32)` round the float64 reference at that point, so it can share
  rounding with the float32 backend and hide its error. Truestar keeps such casts in float64 in the
  reference run and says so (TS018); an in place copy into a narrower tensor still rounds and is named.
* **The reference runs PyTorch's CPU float64 kernels**, so their bugs are inherited. The project
  found one itself: CPU float64 `sqrt` is not correctly rounded ([RANDOM.md](RANDOM.md)).
* **Some formulas lose their digits in float32 whatever the kernel does.** Catastrophic
  cancellation is real float32 behavior, and Truestar reports it as a divergence because the float32
  answer is wrong. A correctly rounded op is not blamed for it: the report says where the formula loses
  its digits (`aten.sub` in `examples/check_model.py`) and writes no single op repro. Since 0.2 a flagged module whose error is within 10x of what the exact
  float64 math shows when its inputs and weights move by one rounding of the arithmetic a correct
  kernel uses is reported SUSPECT with TS015 (ill conditioned), not DIVERGENT; the layer's
  `ill_conditioned` field carries the evidence. A module whose own error is more than that is still
  DIVERGENT.
* **Thresholds are not zero.** A module passes when the relative L2 error of its output is under a
  floor per dtype (float32 1e-4, float16 5e-3, bfloat16 4e-2, TF32 5e-3), raised, on a non CPU
  backend, to 10 times the error a correct CPU float32 run shows on that module when that is larger.
  The CPU backend itself gets the floor only (no noise floor: it is the run the floor is calibrated
  on). Because the measure is
  over the whole tensor, one wrong row in a large bfloat16 tensor can stay under the floor (1 bad
  row in 1024 gives about 0.031 against 0.04). A leaf module within the floors is also judged per
  element and per slice against the derived bound of a correct kernel (TS017).

On clean real architectures the result is clean: MobileNetV3, EfficientNet B0, ViT B/16, ResNet50
and BERT (random weights) report OK on CPU and an RTX 5070 Ti.

## Does Truestar give "the same answer on every chip"?

Not on every chip. That is the goal; the claim is narrower, and the README tagline no longer makes
the broad one (changed 2026-11-30). Two different things are easy to mix up:

1. **`truestar check`** does not need bitwise equality. It asks whether each backend is within a
   stated bound of float64, and names where it is not. That works on any backend PyTorch runs on.
2. **The compiled executor** gives bitwise equal outputs across GPUs only where it was measured:
   * float32, `deterministic=True`, TF32 off, PyTorch 2.11, Triton 3.7.1, measured on development code of 2026-11-24 that became 0.1.0 (0.3's float32 attention differs on the T4, so the end pass fingerprint rerun decides the 0.3 whole model rows): an RTX 5070 Ti and a Tesla
     T4 agreed on an MLP, a TransformerEncoderLayer and a Llama style decode step at batch 1, 7, 64
     and 256 (12 of 12 rows; eager PyTorch and torch.compile differed in every row), and a second
     run agreed across A10G, L4, L40S, H100 and an RTX 5060 laptop on the MLP and
     transformer float32 rows ([CROSS_CHIP](CROSS_CHIP.md));
   * float16, bfloat16 and TF32 split Ampere and Ada from Hopper and Blackwell, because the tensor
     cores align products differently; the opt in portable tensor cores give 48 of 48 such rows equal
     on A10G, L4 and H100 ([PORTABLE_TC](PORTABLE_TC.md));
   * across vendors, the cross vendor mode gave the same bits on an RTX 5060 and a Radeon 780M for 19
     of 19 kernel cases and 6 of 6 whole programs, at 1.5x to 27.6x the cost ([CROSS_VENDOR](CROSS_VENDOR.md)).

What it does not mean: not tested on AMD datacenter GPUs, Apple or Intel GPUs or TPUs, not across
PyTorch versions (only 2.11) or Triton versions (3.6.0 against 3.7.1 changed bits), not with tuned
configs in the default mode, and convolutions follow cuDNN's algorithm choice. The compiled output is
not bit equal to PyTorch's or to float64; it is checked against float64 within a bound.

## Does it find real bugs, or only planted ones?

So far the documented catches are injected faults and one unconfirmed finding. Injected faults
(scaled outputs, zeroed channels, NaN, faults in some rows only, a broken op below the module level)
are blamed on the right module and op, in small models and inside resnet18 and ViT. On GitHub hosted
macOS 26 runners, `truestar check` flagged every `nn.Linear` on MPS and a probe narrowed it to
`F.linear` with bias; macOS 15 with the same torch was clean. Those runners expose a paravirtual
GPU, so this is not confirmed on Apple hardware and has not been reported upstream. Rediscovering a
listed upstream bug on physical hardware is still open (pain ledger row P1).

## What does it cost?

Money: nothing. Apache 2.0, no account, no telemetry; nothing leaves the machine unless you share a
report.

Time and memory: one float64 forward pass on the CPU, one forward pass per backend, and one replay
per module per backend, plus memory to hold each module's reference inputs. Op tracing runs only
inside the first divergent module. Measured run times are pending a fair benchmark rerun; the
planted bug notebook ([planted_bug_check.ipynb](../examples/notebooks/planted_bug_check.ipynb))
runs end to end on a CPU.

## Which platforms does it support?

* Python 3.10 and 3.12 in CI (`.github/workflows/ci.yml`), on Linux and Windows, CPU only; the
  compatibility matrix covers Python 3.10 to 3.13. pyproject.toml allows `torch>=2.8,<2.16`
  ([COMPATIBILITY.md](COMPATIBILITY.md) lists the versions tested together).
* Hardware run: the list in the README's Limits section ([README](../README.md#limits)).
* Not tested: Intel XPU, AMD datacenter GPUs, TPUs running Truestar programs.
* `truestar check` itself needs no CUDA toolkit and no C++ compiler. Compiler and runtime backends
  (Inductor, ONNX Runtime, TensorRT) need their own packages and are never picked by default.

## Is it on PyPI?

Yes: `pip install truestar` after installing PyTorch (CHANGELOG.md: 0.1.0 went to PyPI on
2026-11-25). The examples come with a checkout.

## What is the license?

Apache 2.0, including its patent grant. Everything users depend on ships
under that license; there is no closed core.

## Why did names change in 0.3?

0.3 renamed the public names that were taken from other projects, so every name is Truestar's own.
The old names are removed, not kept as second names; using one raises an error that names its
replacement. The full list, with how to move code over, is in CHANGELOG.md under 0.3.0,
"Migrating from 0.2". Files written by 0.2 (`.tsx` artifacts and checkpoints) still load.
