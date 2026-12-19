# Compilers and runtimes as check backends

`truestar check` compares a model against a float64 CPU reference on every device it can find.
The same check runs a model through a compiler or a runtime: torch.compile with Inductor, ONNX
Runtime and TensorRT become backends in the same report, with the same module blame, op drilldown
and repro.

```
truestar check model.py --backends cuda,cuda+inductor,ort:cpu,ort:cuda,trt:fp32,trt:fp16
```

Code: `src/truestar/stacks.py` (discovery, runners, ONNX export, ORT placement),
`src/truestar/stackcheck.py` (verdict, localization, op drilldown), `src/truestar/stackrepro.py`
(repros). Tests: `tests/test_stacks.py`, models and injected faults in `tests/stack_models.py`.
Measurements: `scripts/stack_study.py`.

## Names

| backend | what runs |
|---|---|
| `cpu+inductor`, `cuda+inductor` | `torch.compile(model)` with Inductor, default mode, on that device; TF32 follows torch's flags |
| `rocm+inductor` | the same on an AMD GPU; needs a ROCm build of torch, refused with the reason otherwise (docs/ROCM.md) |
| `ort:cpu` | `torch.onnx.export` (dynamo exporter, the default), ONNX Runtime with the CPU provider |
| `ort:cuda` | same export, providers `[CUDA, CPU]` as users write them; ORT's `use_tf32` is read from the session |
| `trt:fp32` | same export, TensorRT engine with TF32 off (strict float32) |
| `trt:tf32` | TensorRT's defaults: float32 with TF32 on |
| `trt:fp16` | FP16 enabled, TF32 off; the tolerance is float16's |
| `metal` | Truestar's own compiler: `torch.export` into the Truestar IR, then the compiled executor with Metal kernels on the MPS device (docs/METAL.md); macOS only; ops without a kernel lowering are reported as TS400 |
| `webgpu` | the model exported to ONNX and run by ONNX Runtime's WebGPU execution provider in a worker process (docs/WEBGPU.md) |
| `winml:<ep>` | the same ONNX path on a Windows ML execution provider (section below) |

Stacks mix freely with devices in one `--backends` list. A stack that cannot run here is refused
with the reason (`trt:fp32: tensorrt is not installed`, `cpu+inductor: ... needs a C++ compiler
(cl from Visual Studio Build Tools) on PATH`), never skipped silently.

## How a stack is checked

**The verdict comes from the real engine.** The whole model is compiled the way a user compiles
it: default flags, the graph's own outputs, nothing marked for observation. Its output is compared
with the float64 reference. When it matches, the check ends there, so a clean model costs one
compile and one run on top of the reference.

Polygraphy, the usual TensorRT accuracy tool, checks per layer by marking every tensor as an
engine output (`--trt-outputs mark all`). A marked tensor must be written to memory, so TensorRT
cannot fuse through it, and the engine that gets checked is not the engine that ships. Truestar
never changes the engine it judges.

**Localization happens only after a mismatch, in separate engines, by descent over the module
tree.** Each child of the current module, in execution order, is compiled alone by the same stack
and fed its float64 reference inputs (cast to the model dtype), so its error is its own and not
inherited. The first child over threshold becomes the current module and the descent repeats. It
stops at a module whose children all match alone: that module is blamed. Cost: the children of
each module on the path to the fault, up to the first bad one, instead of one compile per module
(the Inductor fault below needed 9 module compiles in a model with 13 modules, the ORT fault 5).
Same module and input shapes share one engine, and TensorRT shares one builder and one timing
cache for the whole check (a small engine build drops from about 15 s to under 1 s here, and the
per module engines pick the tactics the whole engine timed).

If the whole model diverges but every top level module compiled alone matches, the fault needs
the modules compiled together, fusion across a module boundary, or lives in code between modules:
code TS402.

**Op drilldown, again in separate engines.** Each ATen op of the blamed module (traced in the
float64 reference) is compiled alone by the stack with its reference inputs; the first over
threshold is named. An op with several outputs that the stack cannot return (TensorRT's
LayerNormalization has no mean and rstd outputs) is retried returning its first output. The same
op is then run eagerly on the device, in the precision the stack computes in, and the report says
which side is at fault:

* eager matches: the fault is in the stack's code for this op (a miscompile);
* eager in float16 is wrong too, for `trt:fp16` on a float32 model: float16 cannot hold the op's
  values, keep it in float32;
* eager in the model dtype is wrong too: the device kernel is at fault.

**Inductor: from fused kernel to op.** Inductor writes the ATen ops each generated kernel came
from (`Original ATen: [...]`). Truestar reads that from the blamed module's compiled code and
names the kernel that computes the blamed op, for example `aten.sigmoid.default` in
`triton_poi_fused_add_addmm_mul_sigmoid_1 (aten.addmm, aten.sigmoid, aten.mul, aten.add)`. Dynamo's
recompile limit is raised and set to raise when hit, so no module quietly runs eager code while
counted as compiled; real graph breaks are reported (TS403) since the user's run has them too.

**ONNX Runtime: silent CPU fallback.** With `[CUDA, CPU]` providers, ORT places nodes the CUDA
provider lacks on the CPU and says nothing beyond a memcpy warning. The whole model session is
profiled once (one run) and every node's provider is read from the profile. Nodes on the CPU that
produce floating point data are reported with their ONNX node and the PyTorch module they came
from (TS400); integer shape arithmetic, which ORT keeps on the CPU on purpose, is not. When the
CUDA provider does not load at all (missing CUDA or cuDNN libraries), `get_providers()` lacks it
and the whole model ran on the CPU (TS401).

**Tolerances** are the eager check's: per dtype floors, never below 10x the error a correct CPU
run in the same precision shows on the same module or op. The precision is the one the stack
computes in (float16 for `trt:fp16`). For a stack below the model's precision, a CPU calibration
run that is itself off by more than the precision's floor is not trusted: it hit the same range
limit (float16 overflow), and using it would excuse the fault. TF32 tolerance applies only when the
stack runs TF32 and only to modules and ops with a matmul or convolution.

## Faults caught (scripts/stack_study.py faults)

Each row injects one real fault into one stack, or uses a model that hits a real limit of it. The
check names the module and op in one run.

| backend | fault | result | blamed module | blamed op | check s | compiles |
|---|---|---|---|---|---|---|
| cuda+inductor | Inductor's sigmoid lowering returns 1.05 x sigmoid | suspect TS011 | blocks.0#0 | aten.sigmoid.default in triton_poi_fused_add_addmm_mul_sigmoid_1 | 7.22 | 15 |
| ort:cpu | exporter translates gelu as the tanh approximation | suspect TS011 | act1#0 | aten.gelu.default | 4.76 | 7 |
| ort:cuda | Det has no CUDA kernel: silent CPU fallback | suspect TS400 | (node Det in module det) | - | 1.00 | 1 |
| trt:fp32 | LayerNorm layers forced to FP16 in an FP32 engine | divergent TS010 TS013 | norm#0 | aten.native_layer_norm.default | 16.44 | 5 |
| trt:fp16 | hand written RMSNorm, `x.pow(2)` overflows float16 | divergent TS010 TS013 | norm#0 | aten.pow.Tensor_Scalar | 11.48 | 4 |

Compiles include the whole model engine and the single op engines. The Inductor and ORT faults
are small (5% and 2e-4 relative) and land as suspect; the TensorRT ones change predictions.

## Overhead and false alarms (scripts/stack_study.py clean)

Random weights, torchvision resnet18 at batch 4 x 3 x 224 x 224 and a `TransformerEncoderLayer`
(width 256, 8 heads, batch first) at 4 x 64 x 256, float32, RTX 5070 Ti shared with other jobs.
`check` is the whole `truestar check` run; `stack alone` is export or `torch.compile`, engine
build and one run with the same code; both warm (each run twice, the second kept).

| model | backend | status | output rel err | check s | stack alone s | overhead s |
|---|---|---|---|---|---|---|
| resnet18 | cuda+inductor | ok | 3.5e-04 | 1.88 | 0.47 | +1.40 |
| resnet18 | ort:cpu | ok | 3.2e-07 | 3.85 | 1.43 | +2.42 |
| resnet18 | ort:cuda | ok | 4.5e-04 | 4.45 | 2.40 | +2.04 |
| resnet18 | trt:fp32 | ok | 4.6e-07 | 11.96 | 10.14 | +1.82 |
| resnet18 | trt:fp16 | ok | 1.2e-03 | 23.41 | 22.59 | +0.82 |
| TransformerEncoderLayer | cuda+inductor | ok | 1.2e-07 | 0.44 | 0.56 | -0.11 |
| TransformerEncoderLayer | ort:cpu | ok | 1.5e-07 | 1.49 | 1.26 | +0.23 |
| TransformerEncoderLayer | ort:cuda | ok | 9.7e-05 | 1.31 | 1.33 | -0.02 |
| TransformerEncoderLayer | trt:fp32 | ok | 1.2e-07 | 3.35 | 3.02 | +0.33 |
| TransformerEncoderLayer | trt:fp16 | ok | 4.8e-04 | 13.79 | 4.49 | +9.30 |

Zero false alarms in 10 runs. On a clean model the overhead is the float64 reference run and the
comparison: 0.8 s to 2.4 s on resnet18, under 0.4 s on the encoder layer. The +9.30 s row is
TensorRT build time varying on the shared GPU: rerun alone it measured 5.60 s against 5.29 s
(+0.30 s). Negative values are timing noise. The Inductor and ORT CUDA errors near 4e-4 on
resnet18 are TF32 convolutions (cuDNN TF32 is on by default in torch, `use_tf32` is on by default
in ORT CUDA) and are within the TF32 tolerance.

## Repros

A blamed module gets `repro.py` and a named op gets `op_repro.py`, each running the saved inputs
through the same stack (`python repro.py`) or eager PyTorch on CPU as the control (`python repro.py
eager`). They need PyTorch plus that stack. Test hooks set through `stack_options` (the injected
faults above) are not carried into the script; the report says so when they were set.

## Windows ML execution providers (`winml:<ep>`, research item 6.1, ledger P56)

`--backends winml:nvtrtx`, `winml:webgpu`, `winml:dml`, `winml:openvino`, `winml:qnn`,
`winml:vitisai`, `winml:amdgpu`, `winml:migraphx` (optionally `:<device index>` and `+key=value` EP
options). Each runs the shared ONNX path of the WebGPU backend (docs/WEBGPU.md): export, a plain
run twice, residency from a profiled run, per module taps (the in model error of every module
against float64), isolated replay of the modules over threshold (their own error), op drilldown and
a repro script that needs only numpy and onnxruntime. A session that fell back to the CPU EP is
TS1120 and is never reported as the EP's result; CPU compute nodes are TS1121.

Where the EP comes from, in order: the Windows ML EP catalog when the EP is installed and ready;
otherwise the bring your own package Windows ML documents (`onnxruntime-ep-nv-tensorrt-rtx-cu13`,
`onnxruntime-ep-webgpu`); DirectML only as the built in EP of `onnxruntime-windowsml` or
`onnxruntime-directml`. The worker never downloads: `truestar.winml.ensure_ready("nvtrtx")` asks
the catalog to (it goes through Windows Update and installs system wide). When the EP runs inside an
ONNX Runtime other than the one Windows ML ships, the report says so (TS1123, info).
`TRUESTAR_WINML_PYTHON` picks the worker's Python.

Measured on this PC (Windows 11 build 26200, RTX 5070 Ti, driver 610.47, Ryzen 9 9900X, 2026-11-24),
`ts` env, onnxruntime-gpu 1.29.0, model Linear 64 to 128, GELU, LayerNorm, Linear 128 to 10,
batch 8, float32:

| backend | EP source | status | final output vs float64 | per layer own error |
|---|---|---|---|---|
| `winml:nvtrtx` | onnxruntime-ep-nv-tensorrt-rtx-cu13 0.5.0 | suspect (TS011) | 4.8e-4 | Linear 2.79e-4 and 2.91e-4, GELU 5.2e-8, LayerNorm 5.5e-8 |
| `winml:webgpu` | onnxruntime-ep-webgpu 0.6.0 | ok | 2.0e-7 | every layer under 1.7e-7 in the model, none replayed |

The NvTensorRtRtx Linear error is TF32: torch on the same GPU and data gives 2.7906e-4 with TF32
on and 9.0e-8 with it off, and the EP gave 2.7906e-4. So NvTensorRtRtx computes float32 GEMMs with
TF32 by default, which Truestar reports as suspect against strict float32 (the module is named).
Residency: one fused NvTensorRtRtx node holds the whole graph, no CPU node.

Not run here, with the reason the probe gives: `winml:dml` (DirectML is built only into
onnxruntime-windowsml and onnxruntime-directml; either replaces the `onnxruntime` package of the env,
which would remove the CUDA, TensorRT and WebGPU providers that `ts` uses, so neither was
installed); `openvino`, `qnn`, `vitisai`, `amdgpu`, `migraphx` (the catalog does not offer them for
this hardware: no Intel, Qualcomm or AMD NPU, and the AMD iGPU gets no catalog EP). The catalog
offers NvTensorRtRtx and WebGPU here, both NotPresent; `ensure_ready` failed twice after 244 s
with HRESULT 0x800705B4 (timeout) and no progress callback, with Windows Update running, not
paused and no reboot pending, so the bring your own packages are what ran.

## Limits

* Stacks run in `truestar check` only. Other commands (`--backward`, `invariance`, `record`)
  refuse a stack name rather than run eager PyTorch under it, and `check(..., train=True)` refuses
  stacks since they compile the model in eval mode. Simulated backends (`sim:*`) and stacks mix in
  one `check`.
* Inductor on CPU needs a C++ compiler; this Windows machine has none, so `cpu+inductor` is
  refused here with that reason and was not run.
* `torch.compile` modes other than the default, ORT's TensorRT provider, ExecuTorch and other
  runtimes are not wired in.
* Localization needs each module to compile alone. A module the stack cannot export or compile
  alone is skipped and listed; the descent goes on with its siblings.
* The ORT placement check runs on the whole model session only (one profiled run).
* Polygraphy and the Inductor accuracy minifier were not run on the injected faults: the faults
  are injected in process (a patched lowering, a custom translation table, a builder hook) and both
  tools rebuild in their own process from files.

## The CPU executor's own speed

`CompiledExecutor("cpu")` runs Truestar's numba kernels (kernel/cpu_backend.py). From 0.3.1 every
contraction accumulates in float32 by default: one float32 accumulator per output element from
+0.0, one fused multiply add per product in the flattened reduction order (docs/SEMANTICS.md,
SEM-MATMUL-4, SEM-CONV2D-5), the same bits at 1, 2 and 4 CPU threads (tested). Matmuls run in the float32 register
tiles below, forward convolutions in the float32 conv tiles below, other contractions in the plain
loop nests. The other tiles keep the 0.3.0 float64 contract and run under `TRUESTAR_CPU_ACC=float64`,
which reproduces the 0.3.0 bits (CHANGELOG.md, 0.3.1, lists the goldens that changed). Under that switch, contractions
that are a plain product of two loads (matmul, linear, attention scores, standard convolutions)
run in the shared kernels of kernel/cpu_shared.py; other bodies get generated tiled loop nests.
Every element keeps its float64 accumulator and summation order, so the bits are those of the
plain loop nests from before; NaN results are the one canonical quiet NaN (0x7FC00000), written
as one integer store per element without a branch (kernel/cpu_bits.py). An optimizer update's new
param and moments are one loop nest, one pass over the param (docs/COMPILER.md, On the CPU).
`kernel.cpu_backend.TILE = False` (a measurement hook) brings back the plain loop nests and their cache keys.

**Float32 matmul tiles (kernel/cpu_mm32.py).** Under the float32 contract a matmul whose
product is two float32 loads (linear, matmul, bmm, attention scores and values, the training step's
dX = dY W and dW = dY^T X, a hoisted inner product) runs in register tiles of 16 lanes, one output per
lane: each lane takes the contract's fused multiply adds for k in order from +0.0, so every element
has the plain loop nest's bits (tests/test_cpu_mm32.py compares every form with the exact reference
of tests/cpu_acc_ref.py). A tile is up to 6 rows by 2 panels of 32 columns (24 accumulator
vectors). A constant linear weight is stored at compile time in column panels (compiler/lower.py
`_cpu_weight_panels`, at every row count under this contract) and read in place, k in blocks of 128
whose float32 accumulators are stored and resumed (the same operations per lane); one or few rows
(decode) take 4 panels per tile. Other weights are copied per task into panels, or, when read along
k at 16 rows or more, swap roles (the rows of A become the lanes). Measured on the Xeon 8488C, 2
threads: 64 x 1024 x 1024 on panels 0.53 ms (torch 0.68 ms); S7 mlp_fwd 50.7 to 1.05 ms, decode 5.4
to 1.09 ms, output shas unchanged (75c33a5f25, 5a0474de02). `cpu_backend.TILE = False` keeps the plain
loop nests. Where the compiled code has no AVX-512 (AVX2 x86 such as the AMD EPYC 7R13, and arm64)
24 accumulators of 16 float32 do not fit the vector registers, so every tile runs narrow
(`cpu_mm32.NARROW`, read from numba's target features; `TRUESTAR_MM32_NARROW=0` or `1` forces it):
half panels of up to 6 rows, or whole panels of up to 3. Same per lane sequence, same bits
(tests/test_cpu_mm32_narrow.py).

**Transcendental functions of Truestar's own (kernel/cpu_math.py).** The generated kernels never
call the C library: exp, expm1, log, tanh, erf, sin and cos are Truestar's float64 functions, made
of correctly rounded IEEE operations and constants derived from exact arithmetic, so one of
Truestar's own generated CPU kernels gives the same bits on every OS and CPU by design; CI compares
the recorded bits on Linux and Windows x86_64 (and, for 0.6, on a Graviton3 arm64, where the witness corpus and the kernel set digest match x86_64; macOS not recorded yet) (the Windows C library's erf, for one, rounds erf(-5.855) to -1.0 where the correctly rounded
value is -0.9999999999999999). Error bounds and method per function: the module docstring and
docs/SEMANTICS.md SEM-ELEM-9.

That claim covers Truestar's own kernels, not every compiled program. A compiled CPU program that
also runs torch ops gets those ops' bits from torch, and they can differ across CPU instruction
sets: the fused cross entropy of a float32 training step, for one, calls torch's matmul (MKL sgemm),
log_softmax and exp. Measured on a Xeon 8488C (Linux, torch 2.15.0+cpu, numba 0.68.1): one float32
`mlp_train` step gave other parameter bits with torch's kernels capped at AVX2
(`ATEN_CPU_CAPABILITY=avx2`, `MKL_ENABLE_INSTRUCTIONS=AVX2`, `ONEDNN_MAX_CPU_ISA=AVX2`) than with its
AVX-512 code, while switching only Truestar's own kernels to AVX2 code left every output bit equal.
Both runs were within float32 rounding of float64 and passed the first call check: different
roundings, not an error. [MEDPATH.md](MEDPATH.md) states its model stage the same way.

On arm64 the gap is wider, and it is torch's error, not a different rounding. Measured on a Graviton3
(c7g, torch 2.15.0+cpu) against float64, in float32 units in the last place: tanh up to 1324 (0.56
on x86_64) and log up to 102760 (28312 on x86_64); float16 conv2d accumulates narrower than
float32 (error 0.0023 of the sum of |a w|, against 0.00012 on x86_64); float64 tan returns 0 for a
subnormal argument. A model built on these ops checks SUSPECT (TS017) on arm64 where it is OK on
x86_64, which is the check doing its job. Truestar's own kernels are not affected.

**Vector math in the flat loops (kernel/cpu_vexp.py), 64 bit x86 and arm.** An exp in a flat loop
over at least 128 elements (softmax, the GELU backward, SiLU arguments) runs for the whole row in a
vectorized form of cpu_math.exp: in float64 every lane in range is the scalar function itself
(branch free), in float32 a cheaper lane is kept only when its float32 rounding is certain to be the
scalar function's (about 0.02 percent of the lanes fall back to it). torch's erf GELU of a float32
value, rounded to float32, runs the same way (gelu32: an erfc fit of Truestar's own, a lane kept
only when its float32 rounding is certain; 0.15 percent of N(0, 1) inputs fall back to cpu_math.erf).
The GELU backward's float32(1 + erf(x)) of a float32 x, when that is erf's only use, runs for the row
in erf1p32: an erf approximation of Truestar's own gives an interval of 1 float32 ulp around erf(x),
which holds cpu_math.erf's float32 value (within 0.5 + 2^-28 ulp), and a lane is kept when 1 + G
rounds to one float32 over all of it (on a linear layer's outputs 40 to 75 percent of the lanes).
The lanes left over (of both) are listed and sorted by the form cpu_math.erf takes for them (the
series below 0.5, one of the 22 intervals of its erfc table, saturation), and each form runs in a
vectorized loop of the same IEEE operations in the same order (tests/test_cpu_erf_lane.py compares
it with cpu_math.erf over every binade); a NaN argument still calls cpu_math.erf.
erf, tanh, expm1, cos and sin are called in a loop of their own, and such a loop stores branch
free, so LLVM vectorizes the loop itself. Same bits: tests/test_cpu_vexp.py compares the vector exp
with the scalar function on 12.6 million float64 inputs, and the float32 exp, the GELU and erf1p32 on
every float32 input. `cpu_backend.VEXP = False` keeps the scalar loops and their cache keys.

**Padded feeds (compiler/lower.py `_pad_feeds`).** A float32 program's 3 x 3 convs on weight blocks
(resnet's convs at batch 1) used to copy their float32 input into a padded float64 buffer on every
call, and the tiles on each core then read the half of that copy the other core wrote. The kernel
that computes the input (the batch norm, add and relu after the conv before, or the max pool) now
also stores each float32 value it writes, widened, into that padded layout with its zero border
(kernel/cpu_backend.py `padded_feed`, a second output of the kernel, alive until the conv), and the
conv reads it in place. Under the float32 contract the copy is float32 (the values as they are),
read by `conv_f32_KxK` below at any number of output pixels; under `TRUESTAR_CPU_ACC=float64` it is
the float64 copy of the float64 contract's tiles. The float32 value is still stored for the
residual add and the downsample.
The copy holds the values the conv's own copy held, so the bits are the same
(tests/test_cpu_conv_pad_feed.py). `compiler.lower.CPU_PAD_FEED = False` keeps the conv's own copy. Measured
on the Xeon 8488C, 2 threads, resnet18 at batch 1, 3 x 64 x 64, the two programs in one process
in 31 alternating rounds: median 4.18 ms without, 4.05 ms with (16 feeds; output sha 3cff571d92 both,
the 0.3.0 float64 contract, still the bits under `TRUESTAR_CPU_ACC=float64`);
scripts/bench_cpu.py, 4 alternating runs against the commit before: median 5.00 to 4.91 ms.

**Float32 contract convolutions (kernel/cpu_shared.py `conv_f32_KxK`).** A forward 1 x 1, 3 x 3 or
7 x 7 convolution of a float32 program with a constant weight keeps that weight in float32 blocks
of 16 output channels (compiler/conv_rules.py `_cpu_acc32_blocks`), and its kernel calls
`conv_f32_KxK` (kernel/cpu_backend.py `acc32_tiles`, the one predicate that turns a float32
contraction over to a tile). Each tile holds 8 output pixels of a row (4 x 2 or 2 x 2 for the
few pixel convs of resnet's deep layers, whose weight lines are prefetched) by 32 output channels
in registers, one output per lane of a 16 lane float32 vector: per tap two weight vector loads and
one broadcast per pixel from a float32 padded copy (or the padded feed), then one fused multiply
add per lane, the channel, kernel row and kernel column in the contract's order. Each lane is the
loop nest's accumulator, so the bits are those of `cpu_backend.TILE = False` at any thread count
(tests/test_cpu_conv_f32.py compares them with the exact reference of tests/cpu_acc_ref.py).
Measured on the Xeon 8488C, 2 threads, resnet18 at batch 1, 3 x 64 x 64 (scripts/bench_cpu.py,
output sha 7883896f1f both): 92 ms in the loop nests, 4.1 ms with these tiles (eager 5.9 ms there).
Without AVX-512 (`cpu_shared.CONV32_NARROW`, the matmul tiles' test, `TRUESTAR_MM32_NARROW` forces
it) 8 pixels by 32 channels need 32 ymm registers and LLVM spilled them on every tap, so each tile
holds one block of 16 channels by 6 or 4 pixels of a row, or 3 by 2 or 2 by 3 pixels: the tile of
`conv_f32_w`, one tap per step of its loop with the window offset read from a table, picked per
conv by the fewest computed pixels weighted by the measured time per pixel. Same per lane sequence,
same bits (tests/test_cpu_conv_f32_narrow.py, narrow against wide at 1, 2 and 4 threads). The 3 x 3
convs of resnet18 at 224 pixels on 2 cores of the AMD EPYC 7R13 went from 25 to 32 GMAC/s to 68 to
92 (dev timing); the whole model from 66.9 to 23.7 ms.

**Calls from several threads (kernel/cpu_threads.py).** numba runs the parallel loops on one of three
threading layers. TBB and OpenMP take launches from several Python threads at once; numba's own
workqueue layer aborts the process (SIGABRT) when a second launch starts while one runs, and numba
falls back to it when neither TBB nor OpenMP loads. Before the first launch Truestar asks numba for
a thread safe layer (TBB, then OpenMP) unless `NUMBA_THREADING_LAYER` or
`NUMBA_THREADING_LAYER_PRIORITY` is set. When the layer is workqueue anyway, every parallel launch
from Python takes one process wide lock, so concurrent calls run one kernel at a time (each still on
all threads), and warning `CpuThreadingNote` (TS1835, info) says so once; `pip install tbb` lifts it.
The bits are the same on every layer: each parallel iteration writes its own outputs and every sum
runs inside one iteration in a fixed order (tests/test_cpu_threads.py compares the output bytes of
the same programs under workqueue, OpenMP and TBB, and runs concurrent calls under workqueue).
Measured layers (numba 0.68.1): Linux pip installs on a 16 core Linux server load OpenMP (no TBB; with the `tbb`
wheel and its lib directory on LD_LIBRARY_PATH they load TBB); the Windows PC venv
loads OpenMP through the MSVC runtime (TBB fails without `tbb12.dll`).

Measured on a Linux server (16 core x86_64), 2 threads for torch and numba alike, median of 21
interleaved rounds, commit 523fd42f, `scripts/bench_cpu.py --ab` through
`python -m pytest -n 0 -s --timeout 3000 scripts/bench_cpu_pytest.py -k <case>`.
Old = the same commit with `cpu_backend.TILE = False`. Same output hash for old and new on every row.
torch.compile CPU did not compile on this box (Inductor C++ compile error), so it has no column.

| case | torch eager ms | Truestar old ms | Truestar new ms | cold compile + first call s, old / new | same, warm toolchain, old / new |
|---|---|---|---|---|---|
| MLP forward, batch 64, 256-1024-1024-10 | 1.01 | 17.7 | 6.3 | 1.3 / 5.1 | 1.0 / 1.5 |
| MLP train step, AdamW, same sizes | 4.90 | 213 | 17.3 | 23.4 / 34.3 | 22.4 / 24.3 |
| Llama style decode, batch 1, 4 layers, dim 256 | 1.22 | 3.33 | 1.80 | 10.4 / 18.4 | 9.0 / 13.4 |
| resnet18 forward, batch 1, 3x64x64 | 5.06 | 145 | 11.0 | 10.6 / 16.4 | 9.6 / 9.6 |

Cold = a fresh checkout: nothing cached, including the three shared kernels, whose first compile
(about 4 to 8 s) happens once per machine; numba caches them in the package after that, like any
JIT cache. Warm toolchain = a second compile into an empty Truestar kernel cache in the same
process (what a later process sees once the shared kernels are cached).

**Register tiles (11-29).** The shared kernels now keep their float32 products and float64
accumulators in LLVM vector registers (kernel/cpu_shared.py `_tile_ir`, `_conv_ir`, `_convT_ir`,
written as numba intrinsics): each vector lane is one output element and takes the loop nest's
operations in its order, so the bits are unchanged (same output hash as the plain loop nests on
every row below). A linear layer's weight is no longer copied on every call: the roles swap and
the small input is copied. Convolutions with at most 32 output pixels and more channels copy the
windows instead of the weights. Generated kernels call the shared kernels as external C symbols
(cfuncs, `cpu_shared.need`): numba otherwise links, optimizes and compiles the whole shared kernel
again into every generated kernel that calls it. Each kernel size with tiles (1x1, 3x3, 5x5, 7x7)
has its own shared conv kernel. A few rows against a weight read along k (decode) transpose 8 x 8
weight blocks in registers, lanes over columns; the non finite guard (max of a two value select)
is an integer count of the winning value. Both keep every element's order and bits.

**float64 operands (0.3).** A program compiled in float64 sends its contractions (matmul, linear,
attention scores) through the same register tiles of `contract` with eight float64 lanes per vector
(`_tile_ir` and `_mv_ir` with `f64ops`): each product is a float64 multiply, rounded, then a
separate add to the accumulator, never a fused multiply add (a float64 product is not exact, so
fusing would skip a rounding the loop nest makes). Same order, same bits as the loop nests
(tests/test_cpu_tiles.py, float64 section, checks the emitted IR has no fused multiply add and the
bits against numpy). float64 convolutions of the tiled sizes (1x1, 3x3, 5x5, 7x7) take the pixel pair tiles
(`_conv_ir` with `f64ops`) the same way, pad and plain, in the nested sum order; the few pixel and
window copy tiles stay float32 only, so those float64 shapes keep the loop nests.

Measured on the same box with `scripts/bench_cpu.py --ab --threads 2 --rounds 15 --reps 2`,
commits 22d63f4e to 454ba4b9 (warm compile: the before column measured in the same runs on a78e6d46), while the box was
shared (load average 5 to 9), so the in process ratio to torch eager is the number to read:

| case | torch eager ms | Truestar ms | vs eager | was (523fd42f) | warm toolchain compile s |
|---|---|---|---|---|---|
| MLP forward | 1.00 | 2.07 | 0.48x | 0.16x | 0.7 (was 1.6) |
| MLP train step, AdamW | 4.26 | 7.43 | 0.57x | 0.28x | 17.1 (was 18.7 to 23.2) |
| Llama style decode | 0.995 | 1.24 | 0.76x (0.73 to 0.80 over 3 runs) | 0.68x | 11.4 (was 12.7 to 13.1) |
| resnet18 forward | 5.7 | 7.65 | 0.74x | 0.46x | 7.6 (was 10.0) |

What is left: the contraction rows are near the throughput of the float64 accumulation itself
(a widening and a float64 add per product; torch accumulates in float32), and decode is launch
overhead (69 kernel launches, about 0.7 ms of 1.3 ms inside kernels).
