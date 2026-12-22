<p align="center">
  <img alt="Truestar" src="https://raw.githubusercontent.com/SharvenRane/truestar/main/docs/assets/banner.png" width="100%">
</p>

<p align="center"><b>Truestar checks that your PyTorch model's compiled answer is right, against float64, and can reproduce it bit for bit on the GPUs it was measured on, an NVIDIA and an AMD GPU included.</b></p>

<p align="center">
  <a href="https://pypi.org/project/truestar/"><img alt="PyPI" src="https://img.shields.io/pypi/v/truestar?color=8A8F98&label=pypi&style=flat-square"></a>
  <a href="https://pypi.org/project/truestar/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/truestar?color=2B2F36&style=flat-square"></a>
  <a href="https://github.com/SharvenRane/truestar/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-5A5F68?style=flat-square"></a>
  <a href="https://github.com/SharvenRane/truestar/actions/workflows/install-check.yml"><img alt="Install check" src="https://github.com/SharvenRane/truestar/actions/workflows/install-check.yml/badge.svg"></a>
</p>

<p align="center">
  <a href="docs/FIRST_TEN_MINUTES.md">First ten minutes</a> &middot;
  <a href="#install">Install</a> &middot;
  <a href="#a-first-check">A first check</a> &middot;
  <a href="#whats-in-it">What's in it</a> &middot;
  <a href="#speed-measured-fairly">Speed</a> &middot;
  <a href="https://sharvenrane.github.io/truestar/">Docs site</a> &middot;
  <a href="docs/index.md">Docs</a> &middot;
  <a href="docs/TASKS.md">How do I</a> &middot;
  <a href="docs/api/index.md">API</a> &middot;
  <a href="docs/CLI.md">CLI</a> &middot;
  <a href="CHANGELOG.md">Changelog</a>
</p>

## A next generation framework for AI

Build, train, serve and deploy models whose answers are checked, and know where they change between
chips. Truestar is a complete machine learning framework: its own front end and typed IR, autodiff, a
kernel compiler, a training stack, multi GPU parallelism, a serving engine and export to phones and
laptops. What sets it apart is one rule applied everywhere: a result is only as good as its distance
from the exact answer, so every compiled program, training steps included, is checked against
float64 on its first call per shape signature. Where Truestar promises identical bits across
devices, it says exactly which devices, dtypes and versions were run (Correctness evidence below),
and claims nothing for the others.

This page describes Truestar 0.7.1 (`pip install truestar`); rows marked **0.2** are in every
release since 0.2.0, and each speed row names the release it was measured on. Every number here links to the doc it comes from, losses are listed
next to the wins, and speed numbers follow [one benchmark spec](docs/BENCHMARKING.md).

## Install

New here: [FIRST_TEN_MINUTES.md](docs/FIRST_TEN_MINUTES.md) goes from an empty machine to a
model checked against float64, a same bits check and a bad build traced to the layer it broke, on a
CPU; a test runs every block of it (86 s measured, wheel download not counted).

```
pip install truestar
```

Python 3.10 to 3.13 and PyTorch `>=2.8,<2.16` (the versions tested together are in
[COMPATIBILITY.md](docs/COMPATIBILITY.md)). Install PyTorch the way pytorch.org says for your machine
first; in a Colab or Kaggle notebook it is already there and `pip install` leaves it alone
([GETTING_STARTED.md](docs/GETTING_STARTED.md#in-a-notebook-colab-or-kaggle)). On Linux without
PyTorch, `pip install truestar` pulls the CUDA build of torch (a 5.4 GB venv, measured 2026-12-06);
on a CPU only machine run `pip install torch --index-url https://download.pytorch.org/whl/cpu`
first. The checkers are pure Python: no CUDA toolkit, no compiler. Compiled functions, `truestar
bits` and the examples that compile on the CPU need numba, so on a CPU start with the
`cpu-kernels` extra below; without it they stop with TS022 and that command.

```
pip install "truestar[cpu-kernels]"  # numba, for the compiler's CPU kernels
pip install "truestar[mcp]"          # official MCP SDK for `truestar mcp --impl sdk` (the default builtin server needs nothing)
pip install "truestar[onnx]"         # `truestar export --to onnx` and ONNX Runtime backends
pip install "truestar[litert]"       # `truestar export --to litert`
pip install "truestar[executorch]"   # `truestar export --to executorch` (must match your torch)
pip install "truestar[serving]"      # safetensors, for `truestar conform vllm` and `sglang`
```

GPU kernels are written in Triton. PyTorch's CUDA wheels for Linux bring Triton with them; on
Windows install the community `triton-windows` package in the version its README pairs with your
PyTorch. Without Triton the checkers still work; the compiled executor on `cuda` does not.

The examples come with a checkout:

```
git clone https://github.com/SharvenRane/truestar
cd truestar
pip install ".[cpu-kernels]"
python examples/quickstart.py          # a verified compiled training step, then a call to the server
truestar check examples/cpu_check.py
```

[GETTING_STARTED.md](docs/GETTING_STARTED.md) explains both and lists an example per feature, each
run on a CPU by the tests. No environment variable is needed; [SWITCHES.md](docs/SWITCHES.md) lists
every one.

## A first check

`examples/check_model.py` is a small net with a hand written layer norm that computes the variance
as `mean(x * x) - mean(x) ** 2`. Its inputs sit near 3000, where that subtraction loses every digit
in float32:

```
$ truestar check examples/check_model.py --backends cpu,cuda
truestar check: check_model (float32), reference CPU float64

[DIVERGENT] cpu: CPU  TS010 TS013
  note: op drilldown on norm#0: no single ATen op was confirmed wrong for its own inputs; the formula
    loses its digits at aten.sub.Tensor (op 5 of 10, amplification 9.1e+06), so the module's own math
    is what to change, not that op.
  final output: relative error 1.0e+02
  TS013 decisions: 2/8 predictions changed (0 near ties, 2 real)
  TS010 first divergent module: norm#0 (OnePassNorm), own error 9.7e+01 vs threshold 1.0e-04
  source: examples/check_model.py:17 (check_model.OnePassNorm)
  repro: python .truestar/repro/cpu_norm_0/repro.py
  modules over threshold: 1 of 3 checked
    DIVERGENT norm#0                                   own  9.7e+01  accumulated  9.7e+01  threshold 1.0e-04

[DIVERGENT] cuda: NVIDIA GeForce RTX 5070 Ti, CUDA 12.8  TS010 TS013
  note: op drilldown on norm#0: no single ATen op was confirmed wrong for its own inputs.
  final output: relative error 1.2e+02
  TS010 first divergent module: norm#0 (OnePassNorm), own error 1.5e+02 vs threshold 5.0e-03
  source: examples/check_model.py:17 (check_model.OnePassNorm)
  repro: python .truestar/repro/cuda_norm_0/repro.py
  ...

overall: DIVERGENT
```

Real output from 2026-11-24 (Windows, torch 2.11, RTX 5070 Ti; paths shortened, lines cut and
wrapped; the CPU part is from 2026-11-28). On a machine without a GPU leave out `--backends` (the
default is every backend there): naming `cuda` stops with TS001 and exit 2. The
run took 2.9 s and exits 1. Each generated `repro.py` needs only PyTorch and exits 1 while the
divergence is there.

The method: the model runs once in float64 on CPU as the reference. Every module is then replayed
alone on each backend with the reference inputs, so the error a module shows is its own and never
inherited. Thresholds are fixed floors per precision, raised on backends other than the CPU to 10x
the error a correct CPU run shows on the same module, and each output is judged by its whole tensor
error and by its worst element and slice; a leaf module within those floors is also judged per
element and per slice against the derived bound of a correct kernel on the same rounded inputs
(TS017), and the float64 reference stays float64 through the model's own casts (TS018)
([TOLERANCE](docs/TOLERANCE.md)). Inside the blamed module,
ATen ops are traced on both sides and the first op whose own error crosses its threshold is named.

A model file defines `get_model()` (an `nn.Module`), `get_inputs()` (a tensor or a tuple) and
optionally `get_kwargs()`. Exit codes: 0 clean, 1 a finding, 2 a usage error. From Python:

```python
import torch
import truestar

model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).eval()
inputs = torch.randn(8, 16)
report = truestar.check(model, inputs)          # every backend on this machine
print(report.to_text())
```

<a id="whats-in-it"></a>

## Everything you expect

Maturity words: **shipped** is a command or API in the released package with docs and tests;
**library** is tested Python API that may still change; **experimental** is opt in or partial;
**not run on hardware** means the code exists and its tests pass, but the device itself has not run
it. Each doc ends with a Limits section.

| area | what is there | maturity | docs |
|---|---|---|---|
| Write models | `@truestar.native`: a native front end with typed shapes, loops and branches compiled from Python source into a shape typed IR; reverse mode autodiff through `cond`, `loop` and `while`; `batched`, `pushforward`, `jacobian` (forward and reverse mode) as program transformations; `truestar.torch_op` registers native functions as PyTorch ops | library | [FRONTEND](docs/FRONTEND.md), [IR](docs/IR.md), [AUTODIFF](docs/AUTODIFF.md), [TRANSFORMS](docs/TRANSFORMS.md), [CUSTOM_OPS](docs/CUSTOM_OPS.md) |
| Compile | a loop level kernel IR with fusion, Triton (GPU) and numba (CPU) code generation, launch config autotuning, dynamic shape ranges and a persistent verified compile cache | library | [KERNEL_IR](docs/KERNEL_IR.md), [COMPILER](docs/COMPILER.md), [DYNAMIC_SHAPES](docs/DYNAMIC_SHAPES.md) |
| Lumen | Truestar's own kernel language: typed reductions and MMA semantics, a CPU spec emulator, tile kernels compiled to PTX **0.2** | experimental: opt in with `TRUESTAR_LUMEN=1`; contractions and attention still go to Triton | [LUMEN](docs/LUMEN.md) |
| Train | losses; SGD, Adam, AdamW, Muon, Lion, RMSprop, Adagrad and Adafactor **0.2**; schedules; compiled mixed precision (autocast policy and loss scaling); a compiled training step with CUDA graph replay; LoRA and QLoRA; deterministic resumable data loaders | library | [TRAINING](docs/TRAINING.md), [OPTIM](docs/OPTIM.md), [LORA](docs/LORA.md), [DATA](docs/DATA.md) |
| Multi GPU | data parallel, tensor parallel, sequence parallel, gradient accumulation and sharded state | library: run on 2 x T4, 4 x A10G in one machine, and data parallel over NCCL across 8 machines with one NVIDIA L4 each (NCCL over TCP sockets, no EFA): the parameters after 2 steps had one sha256 at W 1, 2, 4 and 8. At W 8 this network bound job ran at 0.81x of torch DDP. No NVLink measured, no machine with more than 4 GPUs | [PARALLEL](docs/PARALLEL.md), [TRAINING](docs/TRAINING.md), [DISTRIBUTED](docs/DISTRIBUTED.md) (integer gradient all reduce: same bits at W 1, 2, 4 and 8 gloo CPU ranks) |
| Runtime | CUDA graph capture with bitwise replay checks, graphed compiled programs, the layer behind a CUDA OOM and the rank behind a hang | library | [RUNTIME](docs/RUNTIME.md), [DIAGNOSTICS](docs/DIAGNOSTICS.md) |
| Native runtime | `import truestar` never imports torch; its own Tensor, a ctypes CUDA driver, an arena and pool, DLPack and Triton launches without torch **0.2** | EXPERIMENTAL: the compiler and executor do not use it yet, its API may change, and torch is still a dependency | [RUNTIME_NATIVE](docs/RUNTIME_NATIVE.md) |
| Models | mixture of experts, DeepSeek V3 latent attention, linear attention and state space kernels, speculative decoding bitwise equal to greedy | library | [MOE](docs/MOE.md), [MLA](docs/MLA.md), [LINEAR_ATTENTION](docs/LINEAR_ATTENTION.md), [SPEC_DECODE](docs/SPEC_DECODE.md) |
| Serve | `truestar serve`: an OpenAI compatible HTTP server (completions, chat, models) on a paged KV cache with continuous batching and chunked prefill, whose answers do not change with batching or the prefix cache, checked bit for bit | experimental: `--model` loads a local Hugging Face checkpoint folder (config.json, safetensors, tokenizer.json) or a Hub id; without it, small random weight presets with a byte tokenizer | [SERVE](docs/SERVE.md), [LLM](docs/LLM.md) |
| Deploy | `.tstar` artifacts written only when they match PyTorch at two batch sizes; `--to onnx`, `litert` and `executorch` files are run and verified when written; `--to coreml` writes the file | shipped; the Core ML runtime check needs a Mac | [EXPORT](docs/EXPORT.md) |
| Phone NPUs | hosted Snapdragon phones through Qualcomm AI Hub, judged against float64 | experimental: needs an AI Hub account | [QAIHUB](docs/QAIHUB.md), [NPU](docs/NPU.md) |
| Import | PyTorch through `torch.export`; ONNX (one way, 64 op types) **0.2**; local Hugging Face decoder checkpoints from their `config.json` and safetensors | library | [IR](docs/IR.md), [ONNX_IMPORT](docs/ONNX_IMPORT.md), [MODELS](docs/MODELS.md), [MODEL_ZOO](docs/MODEL_ZOO.md) (the tested families) |
| Check | `truestar check` and `--backward`, `record` and `diff`, `invariance`, `port`, `kernel`, `conform`, `range`, `fix`; agent JSON with stable `TS` codes | shipped | [GETTING_STARTED](docs/GETTING_STARTED.md), [KERNEL_CHECK](docs/KERNEL_CHECK.md) |
| Evidence | `truestar evidence m.tstar a.tsgold b.tsgold`: one self contained HTML report for a `.tstar` artifact from its conform bundles (hashes, float64 verdicts, same bits across machines, versions, the rerun command, an integrity manifest) | library | [EVIDENCE_REPORT](docs/EVIDENCE_REPORT.md) |
| Apple GPUs | a Metal backend for the compiled executor | library: run on a real Mac mini M2 (Metal tests 109 passed, 1 skipped) | [METAL](docs/METAL.md) |
| AMD GPUs | ROCm code paths for gfx942, gfx1100 and gfx1103; the cross vendor mode | library: run on a Radeon 780M laptop iGPU (gfx1103, RDNA3): 19 of 19 kernel cases and 6 of 6 small programs bitwise equal to an RTX 5060; gfx942 (MI300X) and gfx1100 compile only, not run | [ROCM](docs/ROCM.md), [CROSS_VENDOR](docs/CROSS_VENDOR.md) |
| TPUs | `truestar conform tpu` judges a fixed op battery from files written on the device; `truestar.tpu` is a hand written JAX integer version of the 19 cross vendor test cases | Truestar programs do not run on TPUs; the hand written JAX cases gave the RTX 5060 and Radeon 780M bits on XLA CPU (19 of 19) and on a Kaggle TPU v5e (18 of 19, the 19th a stale run) | [TPU](docs/TPU.md), [TPU_BACKEND](docs/TPU_BACKEND.md) |

A native program, with a loop over a symbolic length and a branch on tensor data, differentiated
through both:

```python
import torch
import truestar
from truestar import Tensor, ops

@truestar.native
def rnn_loss(params: {"wx": Tensor[4, 5], "wh": Tensor[5, 5]}, x: Tensor["B", "T", 4],
             y: Tensor["B", 5]) -> Tensor[()]:
    h = ops.zeros((x.shape[0], 5))
    for t in range(x.shape[1]):                 # a loop over a symbolic length
        h = ops.tanh(x[:, t] @ params["wx"] + h @ params["wh"])
    if h.mean() > 0:                            # a branch on tensor data
        h = h * 2.0
    return ((h - y) * (h - y)).mean()

params = {"wx": torch.randn(4, 5), "wh": torch.randn(5, 5) * 0.5}
x, y = torch.randn(3, 7, 4), torch.randn(3, 5)
loss, g = truestar.grad(rnn_loss, wrt="params")(params, x, y)   # g["wx"], g["wh"]
```

Any batch size and sequence length run the same compiled program.

## What Truestar adds

* Every compiled program, training steps included, is checked against float64 on its first call per shape signature ([COMPILER](docs/COMPILER.md)).
* Lumen, a kernel language whose generated code is checked against its declared numerics ([LUMEN](docs/LUMEN.md)).
* One checker for llama.cpp, vLLM, SGLang, Core ML and phone NPUs against float64, with per layer blame on the NPU and the faulty tensor named for llama.cpp ([CONFORM](docs/CONFORM.md), [CONFORM_LLAMACPP](docs/CONFORM_LLAMACPP.md), [CONFORM_SERVING](docs/CONFORM_SERVING.md), [COREML](docs/COREML.md), [NPU](docs/NPU.md)).
* It tells an ill conditioned formula from a broken chip: TS015 reports SUSPECT when the exact math itself amplifies one rounding that much ([FAQ](docs/FAQ.md), [TOLERANCE](docs/TOLERANCE.md)).

<a id="speed-measured-fairly"></a>

## Measured

Speed numbers follow [docs/BENCHMARKING.md](docs/BENCHMARKING.md): idle GPU, locked clock,
precision pinned on both sides, every baseline in its best mode (CUDA graphs, torch.compile
`max-autotune`, PyTorch SDPA with torch's default dispatch choice (not timed) and each backend forced
where it runs), interleaved rounds with the median ratio, Truestar as shipped with its first call
float64 check on, and raw rows published under [results/bench/](results/bench/). Attention is judged
against PyTorch's deterministic SDPA, because Truestar's attention is deterministic. PyTorch's flash
SDPA backend (FlashAttention 2 kernels) runs on this GPU and is not deterministic; against PyTorch's
fastest SDPA the 40 bfloat16 and float16 rows are 0.85x (geomean), with 33 of them losses (the backend
has no float32 kernel), so every attention win below is a win over the deterministic baseline only.

The rows below come from the official pass of 2026-12-08 on one NVIDIA L40S GPU, sm_89 (clock locked
at 1500 MHz, Linux, PyTorch 2.11.0+cu128, Triton 3.6.0, CUDA 12.8, driver 620.70, development commit
88005e21, named in the raw files; it is not in the public history, and its kernels are the ones 0.4.0
ships), every group with Truestar's first call float64 check on and the baselines in the same process. The
GEMM rows ran at a lower lock, TF32 at 1200 MHz and half and float32 at 900 MHz, where the card held
the locked clock under sustained GEMM load; the CPU rows ran with 2 threads. Only
files that `scripts/benchspec.py --check` rates QUOTABLE count; a group without one says so. Ratio =
the best baseline's time (or peak memory for A2) over Truestar's (above 1: Truestar better), WIN at
1.15x or more, LOSS under 0.95x. Raw rows and the per row table:
[results/bench/2026-12-08_88005e21/](results/bench/2026-12-08_88005e21/INDEX.md). The A1 row is the one
exception: the prebuilt kernel library at 88005e21 was stale (its cold rows built GEMM validations inside
the first call; that file gives cold 3 / 1 / 0, encoder cold 1.10x), so A1 was run again on the same GPU
at development commit 39bd9b29, which is 88005e21 with the library rebuilt and nothing else changed:
[results/bench/2026-12-08_88005e21/aotlib_39bd9b29/](results/bench/2026-12-08_88005e21/aotlib_39bd9b29/INDEX.md),
and once more from the installed 0.4.0 wheel (built at development commit 0dbf2d33, installed in a
fresh environment with no source checkout on the path; the library check found 0 misses), which the
A1 row quotes: [results/bench/2026-12-08_88005e21/wheel_0dbf2d33/](results/bench/2026-12-08_88005e21/wheel_0dbf2d33/INDEX.md). Every A1 verdict is the same in both runs.

0.4 is a correctness and features release, not a speed release: every group has the same wins, ties and
losses as 0.3.1 except S3 (the one tie became a win), S5 (one win became a tie, one loss became a tie)
and S8 (one tie became a win, the one loss became a tie).

| group | workload | best baseline per row | wins / ties / losses | ratio range (geomean) |
|---|---|---|---|---|
| S1 | LLM training step | eager, eager with CUDA graphs, torch.compile max-autotune | 3 / 9 / 4 of 16 rows (the 4 losses are resnet18, 0.80x to 0.86x) | 0.80x to 1.23x (geomean 1.03x) |
| S2 | resnet18 training, convolution backward, vision inference | eager with CUDA graphs, cuDNN, torch.compile max-autotune | 1 / 3 / 0 of 4 rows | 1.00x to 1.18x (geomean 1.09x) |
| S3 | attention forward and backward | PyTorch deterministic SDPA | 50 / 0 / 0 of 50 rows | 1.16x to 7.46x (geomean 2.05x) |
| S4 | decode attention and decode steps | eager with CUDA graphs, torch.compile reduce-overhead | 28 / 12 / 0 of 40 rows | 1.00x to 2.46x (geomean 1.46x) |
| S5 | GEMM | cuBLAS through torch.matmul, a Triton matmul, torch.compile max-autotune | 7 / 32 / 3 of 42 rows (losses: TF32 1024^3 0.81x and 2048^3 0.92x, float32 4096^3 0.92x, all against cuBLAS) | 0.81x to 1.86x (geomean 1.04x) |
| S6 | small batch launch | eager, torch.compile reduce-overhead | 9 / 0 / 0 of 9 rows | 1.19x to 1.78x (geomean 1.41x) |
| S7 | CPU executor | torch eager and torch.compile on the same CPU | 1 / 1 / 2 of 4 rows (losses: MLP forward 0.47x and MLP training 0.48x; decode 0.95x, a tie on the line) | 0.47x to 1.62x (geomean 0.77x) |
| S8 | mixture of experts, forward and training | Hugging Face eager, grouped_mm, torch.compile | 17 / 7 / 0 of 24 rows | 0.95x to 2.26x (geomean 1.36x) |
| A1 | cold compile and warm start | torch.compile default and max-autotune | 8 / 0 / 0 of 8 rows, measured on the installed 0.4.0 wheel: cold start 4 / 0 / 0 (1.92x to 3.04x, from the prebuilt kernel library, which covers sm_89 with Triton 3.6.0 only; elsewhere a cold start compiles as in 0.3.0, where all 4 cold rows lost), warm start 4 / 0 / 0 (1.30x to 2.01x) | 1.30x to 3.04x (geomean 1.91x) |
| A2 | peak memory only, time not judged (a TS420 refusal counts as a loss); 8 of the 16 wins split the batch into slices, which trades time for memory | eager under `torch.no_grad()`, eager, `torch.utils.checkpoint` per layer | 16 / 1 / 0 of 17 rows | 1.00x to 12.69x (geomean 2.71x) |
| A8 | data loader | torch DataLoader | 12 / 0 / 0 of 12 rows (image with no workers wins by 0.006: 1.156x against the 1.15x line) | 1.16x to 17.72x (geomean 4.59x) |

The S7 rows ran the CPU contract of 0.3.1 (contractions accumulate in float32 with one fused multiply
add per product; `TRUESTAR_CPU_ACC=float64` gives the 0.3.0 bits, CHANGELOG.md). torch.compile was the
best baseline in all 4 rows. Against 0.3.1 the two MLP rows are slower: Truestar took 10% (forward) and
14% (training) longer on the same rows, and decode moved from 1.05x to 0.95x. The A8 image row's
smaller margin comes from the baseline: the torch DataLoader ran 2.2x faster in this pass than in 0.3.1's
on the same row (86,210 against 39,580 samples/s), while Truestar's throughput was 2% lower (99,640 against 101,500).

No row of this pass was refused or failed to compile.

Overall score, stated plainly. On the project's internal 100 point scorecard (the
RANKING_0.3.0_FINAL method, 20 weighted groups, the numbers above from the NVIDIA L40S), 0.4.0 scores
77.4, the same as 0.3.1 (77.4). Only 31.3 of those points are measured (0.3.1: 31.3): they come from the
11 benchmark groups above, which are worth 42 points together. The other 9 groups (numerics, model
coverage, dtypes and quantization, distributed, hardware breadth, debugging, docs, export, stability;
58 points) are judged, not measured; their 46.1 is carried unchanged from 0.3.0 and was not judged
again. The PyTorch 2.11 (83.0) and JAX (79.1) totals this section quoted until 0.4.0 are withdrawn: they
were judged estimates of 2026-11-28, not measured, and in several measured groups the judged rival
values sit above the most the scorecard's measured formula can give any framework, so they were not on
the same scale as Truestar's measured points. No overall ranking against PyTorch or JAX is claimed, in
either direction, until both run in the same measured pass as Truestar.

The fair benchmark of 2026-11-24 (0.2 development code) that this section quoted until 0.2.1 is retired:
its matmul 4096^3 float32 tie with cuBLAS (0.99x) is contradicted by the locked pass of 2026-11-29, where
the large float32 squares were 0.78x to 0.94x of cuBLAS, and its attention row was never confirmed
with a profiler.

## Correctness evidence

* **Portable tensor cores.** Int8 digit blocks on the tensor cores give the same float16, bfloat16 and TF32 bits across NVIDIA generations: 48 of 48 half and TF32 fingerprint rows equal on A10G, L4 and H100 (raw files: [results/fingerprint_2026_11_24](results/fingerprint_2026_11_24/README.md)), exact by an argument proved in Lean 4 for any instruction shape, and checked through bit accurate models of A100, B200 and sm_120, which have not run it ([PORTABLE_TC](docs/PORTABLE_TC.md), [PROOFS](docs/PROOFS.md)). Exact integer digit splitting
  for portable bits is not new: Mojolearn's int15i64 profile (October 31, 2026) predates it (Prior art).
* **Parallel layouts.** Data and tensor parallel results are bitwise equal to one device adding the
  same pieces in rank order, measured on 4 x A10G for data parallel ([PARALLEL](docs/PARALLEL.md),
  [TRAINING](docs/TRAINING.md) Scaling against torch DDP). Megatron Core, CertiSum and TBIK give
  bitwise equality across layouts too (Prior art).
* **Same bits across GPUs, where measured (development code of 2026-11-24).** float32 with `deterministic=True` and TF32 off,
  PyTorch 2.11 and Triton 3.7.1: on development code of 2026-11-24 that became 0.1.0, compiled outputs were bitwise identical on an RTX 5070 Ti and a Tesla T4
  for an MLP, a TransformerEncoderLayer and a Llama style decode step at batch 1, 7, 64 and 256 (12
  of 12 rows; eager PyTorch and torch.compile differed in every row), and in a second run across A10, L4, L40S, H100 and an RTX 5060 laptop for the MLP and transformer float32
  rows (raw files: [results/fingerprint_2026_11_24](results/fingerprint_2026_11_24/README.md)). These rows were measured on development code of 2026-11-24 that became 0.1.0; 0.3's float32 attention differs on the T4, so the end pass fingerprint rerun decides the 0.3 whole model rows. Not the same without more work: float16, bfloat16 and TF32 split Ampere and Ada from Hopper
  and Blackwell (portable tensor cores close that, below), another Triton version changed bits, and
  convolutions follow cuDNN's choice. Across vendors, the cross vendor mode gave the same bits on an
  RTX 5060 and a Radeon 780M for 19 of 19 kernel cases and 6 of 6 whole programs, at 1.5x to 27.6x the
  cost; that pair is the whole cross vendor evidence. Not run: AMD datacenter GPUs, Apple and Intel
  GPUs, Truestar programs on TPUs, other PyTorch and Triton versions
  ([CROSS_CHIP](docs/CROSS_CHIP.md), [CROSS_VENDOR](docs/CROSS_VENDOR.md)).
* **Held out kernels.** `truestar kernel` on kernels written outside this project (KernelBench
  samples and METR's KernelBenchFiltered, Modal L4), third round results under the numerics policy
  (task scope, lean verdict on): false fails 3.6% on both sets against 35.1% and 38.1% for
  `torch.testing.assert_close`; false passes 6.4% (KernelBench, assert_close 9.2%) and 7.1% (METR,
  the same as assert_close). Under the strict rule false fails are 8.0% on both sets. Replaying the
  same results with the TF32 policy, degenerate tasks out and hand adjudication gives false passes
  of 3.8% (KernelBench) and 0.0% (METR). 54 kernels did not finish (memory, build or time)
  ([KERNEL_CHECK](docs/KERNEL_CHECK.md), [results/heldout_runs/](results/heldout_runs/)).
* **Real Apple hardware.** On a Mac mini M2 the copy `t.to("cpu", torch.float64)` from MPS returned
  all zeros with torch 2.14.1 and raised with 2.15.0 ([METAL](docs/METAL.md) section 5).

## Limits

* Hardware actually run: CPU and an RTX 5070 Ti on Windows, an RTX 5060 laptop GPU, Tesla T4 and
  Modal L4, A10G, L40S and H100 GPUs on Linux, Linux and Windows CPU in CI, and a Mac mini M2 (the
  full suite there still had 13 failures and 3 errors, [METAL](docs/METAL.md) section 5), and a
  Radeon 780M laptop iGPU for the cross vendor cases ([CROSS_VENDOR](docs/CROSS_VENDOR.md)). AMD
  datacenter GPUs, Intel GPUs and TPUs have not run Truestar programs; Apple GPUs have no cross
  vendor bits (no portable tensor cores or round once attention on Metal). The cross vendor evidence
  is 19 kernel cases and 6 small forward programs on one NVIDIA and one AMD consumer GPU, not
  training runs; the cross vendor mode costs 1.5x to 27.6x of the default mode.
* Speed: the losses above are real; the weakest groups of the official pass: S7 CPU executor (1 of 4 rows wins, 2 lose, and both MLP rows got slower than in 0.3.1); S1 training step (3 of 16 rows win, 4 lose, all of them resnet18). 0.4 did not move the overall score.
* Models imported for `truestar.train.Trainer` come in their eval form, so training mode batch norm
  and dropout are not expressible on that path ([TRAINING](docs/TRAINING.md)).
* Compiled kernels are verified on the first call per shape signature in each process: data
  dependent faults on later calls with the same shapes are not seen unless `TRUESTAR_VERIFY=all`.
* The checker's float64 reference keeps the model's own narrowing casts in float64 (TS018), but an
  in place copy into a narrower tensor still rounds it, and PyTorch CPU float64 kernel bugs are
  inherited. Gradients are judged by their whole tensor error only ([GRAD_CHECK](docs/GRAD_CHECK.md)).
* The derived bound of `truestar check` (TS017) catches a float16 or bfloat16 row ten roundings off
  on the CPU, and on CUDA once torch's reduced precision sums are off (30 with them on, the default);
  a float32 row needs about 30 on the CPU and 100 on CUDA, and convolutions on a GPU are judged by the
  fixed floors only ([TOLERANCE](docs/TOLERANCE.md)).
* `record` and `diff` were proven with injected changes and TF32 in one environment; two real torch
  versions have not been compared yet.
* macOS runs only in the CPU compatibility matrix workflow, and its last macOS results predate the
  torch 2.15 fix ([COMPATIBILITY.md](docs/COMPATIBILITY.md)); there is no macOS GPU path.

## For coding agents

`check`, `record`, `diff`, `invariance` and `port` take `--format agent` and print one versioned
JSON document with stable `TS` codes, the blamed file and line, and a `next_actions` list with
shell commands. `truestar mcp` exposes the same checks as MCP tools. Start with
[AGENTS.md](AGENTS.md); the schema is in [docs/AGENT_INTERFACE.md](docs/AGENT_INTERFACE.md).

## Why not torch.compile, deterministic algorithms or JAX

They make one platform fast or repeatable; Truestar asks whether the answer is right on every
platform, and treats Inductor, ONNX Runtime and TensorRT as backends to check. Details and sources:
[docs/FAQ.md](docs/FAQ.md).

## Prior art and credits

Truestar builds on, borrows ideas from, or is checked against:

* Batch invariant kernels: Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference" and
  [batch_invariant_ops](https://github.com/thinking-machines-lab/batch_invariant_ops); SGLang's
  [deterministic inference](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic); vLLM's
  [batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/) and its bitwise
  consistent trainer and sampler work.
* Same bits across hardware, earlier or alongside Truestar:
  [Gensyn RepOps](https://docs.gensyn.ai/tech/ree) (fixed K tile, own transcendentals, flush to
  zero; reproducible inference and training across NVIDIA GPUs, x86/ARM CPUs and Apple GPUs; kernels
  are proprietary, SDK wrapper MIT; OPEN-1B pretraining run, [arXiv 2609.17380](https://arxiv.org/abs/2609.17380));
  NVIDIA CCCL `gpu_to_gpu` ([CCCL Determinism](https://nvidia.github.io/cccl/unstable/cccl/determinism.html):
  cross NVIDIA architecture deterministic reductions for float/double sums via binned accumulator,
  +20% to 30% cost, compile time rejection for unsupported types);
  Microsoft RepDL ([arXiv 2510.09180](https://arxiv.org/abs/2510.09180),
  [github.com/microsoft/RepDL](https://github.com/microsoft/RepDL), MIT: bitwise reproducible
  training and inference across hardware through correct rounding and a fixed operation order, for
  a subset of PyTorch functions and modules);
  [Mojolearn](https://mojolearn.org/)
  (FP32 training and inference with identical bits across NVIDIA, AMD MI300X / MI325X, Apple M4 and
  CPUs, with a published verifier; arXiv submission September 2026, Zenodo DOI October 2026; its
  int15i64 integer profile, October 31, 2026, is prior art for Truestar's int8 digit tensor core blocks);
  CertiSum ([arXiv 2611.21584](https://arxiv.org/abs/2611.21584): certified exact MXFP4
  accumulation, bitwise training across MI350X and GB200); [Mantissa XIP](https://mantissa.network/whitepaper)
  (integer domain matmul, identical quantized logits across NVIDIA and AMD Vulkan); tritify
  ([arXiv 2611.13730](https://arxiv.org/abs/2611.13730): exact integer forward passes across CPU ISAs).
  Truestar builds on the same ideas as Gensyn RepOps, NVIDIA CCCL's cross architecture reductions,
  RepDL and Mojolearn: a fixed reduction order and portable math functions. Truestar adds a float64
  correctness check and portable half precision, and is not the first to give the same bits across
  vendors.
* Fast determinism within one deployment: Detent ([arXiv 2611.10611](https://arxiv.org/abs/2611.10611):
  batch invariant vLLM and SGLang at 1.04x to 1.17x latency), Unimatch
  ([arXiv 2611.37869](https://arxiv.org/abs/2611.37869): bitwise vLLM rollouts and Megatron Core
  logprobs at 0.98x to 1.04x step time), [Megatron Core's determinism mode](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/determinism/op-catalog.html)
  (bitwise across parallel layouts at about 2% cost at scale), vLLM's batch invariance and TBIK
  ([PMLR v306](https://proceedings.mlr.press/v306/zhang26ag.html): tensor parallel size invariant
  inference). Each is faster than Truestar's deterministic and cross vendor modes on its own
  ground; Truestar can check their outputs against float64 (`truestar conform`).
* Keyed, counter based random numbers: JAX's PRNG keys (Threefry) and the Philox and Threefry
  generators of Salmon et al., "Parallel random numbers: as easy as 1, 2, 3" (SC 2011). SplitMix64
  (Steele, Lea and Flood, 2014). Normal draws use Acklam's and Wichura's (AS241) published
  approximations.
* [Triton](https://github.com/triton-lang/triton), which generates Truestar's GPU kernels outside
  Lumen; the Triton fused attention tutorial and FlashAttention (Dao et al.) for the attention
  schedule.
* [ONNX Runtime](https://onnxruntime.ai/), TensorRT and Polygraphy, torch.compile and Inductor,
  FlexAttention, LiteRT, ExecuTorch and llama.cpp, all run or checked as backends and engines.
* Integer rounding conventions from gemmlowp, CMSIS-NN and TFLite, reproduced bit for bit by
  `truestar intref`.
* [DLPack](https://github.com/dmlc/dlpack) and [safetensors](https://github.com/huggingface/safetensors)
  for interop; numba for CPU kernels.
* Held out test data: [KernelBench](https://github.com/ScalingIntelligence/KernelBench) (MIT) and
  its kernelbench-samples dataset (Apache 2.0), stored with attribution in
  [tests/data/heldout/kernelbench/](tests/data/heldout/kernelbench/README.md); METR's
  KernelBenchFiltered is downloaded on demand and not redistributed.
* The evidence for the pain ledger: PyTorch's reproducibility notes, NVIDIA's cuDNN determinism
  notes, "Mind the Gap" (arXiv 2511.11601), KernelBench (Stanford) and HUD's YAKK, and the issue
  threads cited row by row in [docs/QUALITY_BAR.md](docs/QUALITY_BAR.md).

## License

Apache 2.0, see [LICENSE](LICENSE). No telemetry: nothing leaves the machine
unless you share a report. Security issues: see [SECURITY.md](SECURITY.md).
