# Dynamic shapes

Written 2026-11-24. Code: `src/truestar/compiler/dynamic.py`, tests
`tests/test_dynamic_shapes.py`, benchmark `scripts/bench_dynshape.py`, half precision sweep `scripts/probe_dynshape_half.py`. Codes TS1420 to TS1429.

One compile serves every batch size and sequence length inside declared ranges, and the result at
every shape is bitwise the result of compiling that exact shape statically.

```python
import torch
from truestar.compiler.dynamic import compile_dynamic

layer = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)).eval()
x, x_any_length, x37, x200 = (torch.randn(2, t, 16) for t in (8, 99, 37, 200))
dp = compile_dynamic(layer, (x,), axes=[{1: "T"}], dims={"T": (2, 512)}, device="cpu")   # or "cuda"
# or: compile_dynamic(layer, (x,), dynamic_shapes=({1: torch.export.Dim("T", min=2, max=512)},))
# or: compile_dynamic(program)            # an IR program's own symbols and ranges
y = dp([x_any_length])[0]                 # no recompile anywhere in [2, 512]
dp.prove([(x37,), (x200,)])               # static compile per shape, bits compared (TS1426)
```

## How it works

The compiler already keeps symbolic dims symbolic (docs/history/COMPILER_LOG.md, Control flow and symbolic
dims): one Truestar compile, kernels bind sizes at call time, tails are masked in the kernel
(`lane < N`), Triton does not specialize sizes. Block sizes over a symbolic reduced axis follow the
next power of two, so those are the buckets in which Triton compiles a variant. This layer adds:

* **Declaration.** `axes` and `dims`, or a torch.export spec whose ranges are read back from the
  export. A range torch.export changed is refused (TS1424), so the declared range is the one that
  holds. A call outside it is TS1420, never a recompile.
* **Buckets.** `"pow2"` (default) or a list of upper bounds that must cover the range (TS1422).
  `verify="bucket"` checks each kernel binary once per bucket instead of once per shape
  (`kernel/compiler.py` `verify_group`). The binary is everything Triton compiles a variant for:
  function, constexpr meta, launch config, 1 and divisible by 16 specialization of strides, 16 byte
  alignment of pointers. A shape in the bucket that runs another binary is checked on its own.
  Default stays `"shape"` (see Measured).
* **Bitwise promise** (`bitwise_static=True`, default). A result's bits are set by the launch
  choices that fix summation order. In a deterministic program every one of them follows the exact
  sizes, which a static compile sees too, except where code read *whether* a size is symbolic:
  * `tile_single` row block BR followed a static row count and was fixed for a symbolic one.
    BR and the warps set the layout `tl.sum` reduces a row in, so on an L4 a static compile at
    batch 3 differed from the symbolic one in 64 of 192 softmax outputs (encoder and prefill at
    T = 1: 71 and 70 of 128). **Fixed**: BR no longer follows the row count anywhere
    (`triton_backend.default_config`), so a row's bits also no longer depend on the batch.
    Tuning search space bumped to 12.
  * a convolution's tap loop is taken for a symbolic channel count and for a static one only from
    16: refused with TS1425 when the declared minimum is below 16.
  * neighbouring reduced dims merge into one axis in a static compile while their product is at
    most 16384 terms (`lower.REDUCE_MERGE_MAX`). A run with a symbolic outer dim merges when the
    product stays within the cap over the whole declared range and stays apart when it is always
    above; a range across the cap (or a symbolic inner dim) is refused with TS1429 (
    2026-12-01: a full mean over [B, 6, 10] summed 60 then B where the static compile summed B * 60).
  * a row reduction over at most 8 terms is written out first to last in a static CUDA kernel;
    over a symbolic size the kernel branches at run time and does the same up to 8 terms
    (`triton_backend.unrolled_when_short`; before, a symbolic batch of 7 was a tree sum).
  * non deterministic launches (split K by row count, timed reduction blocks): TS1421.
  * library ops (cuDNN picks algorithms by shape): TS1423.
  Padding does not enter the sums: masked lanes load the reduction's neutral element inside the
  same block, and the block is the same in both compiles, so the order is the same, not just
  close. `prove` is the test that checks it.

## Measured (L4, Modal, float32, deterministic, empty caches per arm, 20 shapes each)

MLP with widths 256, 1024, 256 and a softmax, batch 1 to 128; TransformerEncoderLayer d 256, 8 heads, batch 4,
T 3 to 384; decoder prefill block (pre norm, causal SDPA, GELU MLP) d 256, batch 4, T 3 to 384.

| Model | Arm | Truestar compiles | Triton variants | Time to all 20 first results | Bit differences vs static |
|---|---|---|---|---|---|
| MLP | static per shape | 20 | 60 | 44.8 s | |
| MLP | dynamic | 1 | 3 | 7.0 s (bucket checks 8.2 s) | 0 of 20 shapes |
| Encoder | static per shape | 20 | 140 | 117.8 s | |
| Encoder | dynamic | 1 | 13 | 20.9 s (bucket checks 20.9 s) | 0 of 20 shapes |
| Prefill | static per shape | 20 | 120 | 122.3 s | |
| Prefill | dynamic | 1 | 12 | 21.6 s (bucket checks 20.4 s) | 0 of 20 shapes |

* Time to all first results is 5.6x to 6.4x lower. A new shape inside a seen bucket costs 5 to 60 ms
  (checks) where a static compile costs 2 to 8.6 s. The dynamic variants come at the first call
  (6 or 7), at T = 96 and 128 (a stride starts dividing by 16) and at 256 and 384.
* Step time, dynamic over static at the same shape: MLP median 1.06 (0.55 to 1.24, timing noise at
  0.3 ms steps), encoder and prefill about 1.0 to 1.08 (read off the per shape table). Sizes are
  runtime arguments instead of literals.
* Per bucket verification skipped 78 (encoder) and 86 (prefill) kernel checks but saved no
  measurable time: each check costs 5 to 50 ms at these sizes, inside run to run noise. It is
  opt in until a workload where checks dominate (batch 64 resnet18, docs/history/COMPILER_LOG.md) shows a gain.
* Before the BR fix the same sweep found the differences named above; after it,
  `tests/test_dynamic_shapes.py` (prove at 6 shapes per model) passes on CPU and on the L4.

## Half precision (2026-11-25)

The bitwise promise now holds in float16 and bfloat16 as well, measured on the sweeps above (20
sequence lengths for the encoder layer and the prefill block, 20 batch sizes for the MLP),
`compile_dynamic(..., dtype=..., verify="bucket")` against `compile_program(..., deterministic=True)`
at each shape (`scripts/probe_dynshape_half.py`, RTX 5070 Ti shared with other jobs):

| Model | float16 | bfloat16 | float32 (control) |
|---|---|---|---|
| Encoder layer, T 3 to 384 | 0 of 20 shapes differ (before: 7 of 20, up to 144 of 32768 elements) | 0 of 20 (before: 1 of 20, 52 elements) | 0 of 20 |
| Prefill block, T 3 to 384 | 0 of 20 | 0 of 20 | 0 of 20 |
| MLP, batch 1 to 128 | 0 of 20 | 0 of 20 | 0 of 20 |

**What differed and the fix.** Not a launch choice: the configs of every kernel were the same in
both compiles. The non causal attention kernel's source differs only in its key count, a literal
in the static compile and a runtime argument in the dynamic one, and with the literal the compiler
folded the loop bounds and contracted another set of `a * b + c` into one rounding (fused multiply
add). Compiled with `enable_fp_fusion=False` both agreed at every shape. A deterministic attention
kernel now writes each multiply add of its online softmax as one (`tl.fma` for the running sum and
the split KV merge, the rescaled accumulator as the dot's own accumulator) and launches with
`enable_fp_fusion=False`, so no compiler pass decides the roundings (`triton_backend.gen_attention`,
CODEGEN_VERSION 8). Non deterministic attention is unchanged. `bitwise_static` refuses an attention
kernel compiled without the spelled form (the `_sched` measurement hook) with TS1428. The scores keep a separate multiply
and subtract (two roundings where the fused build could make one); step time
(`scripts/bench_spelled_fma.py`, L4 on Modal, median of 15 rounds, deterministic, spelled over the
compiler's fusion): scaled_dot_product_attention full and causal at 4x8x1024x64 and 1x16x4096x128,
encoder layer and prefill block at T 384, float16 0.965 to 1.010, bfloat16 0.976 to 1.010: no cost. The bits of deterministic attention therefore changed once with
this version (still verified against float64 on the first call); the causal prefill and float32
had matched before and still match.

## Image sizes and sequence lengths of recurrent layers (2026-11-30)

A CNN over a symbolic height and width runs on one compile with Truestar kernels only, and an
imported LSTM, GRU or RNN runs on one compile for every sequence length:

```python
import torch
from torch import nn
from truestar.compiler.dynamic import compile_dynamic

class Seq(nn.Module):                              # a recurrent layer's output sequence
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        return self.rnn(x)[0]

dev = "cpu"                                        # or "cuda"
resnet = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                       nn.Conv2d(8, 8, 3, stride=2)).eval().to(dev)
x = torch.randn(1, 3, 64, 48, device=dev)
dp = compile_dynamic(resnet, (x,), axes=[{2: "H", 3: "W"}], dims={"H": (32, 256), "W": (32, 256)},
                     device=dev)
y = dp([torch.randn(1, 3, 100, 37, device=dev)])[0]   # another height and width, the same compile
x = torch.randn(2, 10, 8, device=dev)
dp = compile_dynamic(Seq(nn.LSTM(8, 16, batch_first=True)).eval().to(dev), (x,), axes=[{1: "T"}], dims={"T": (2, 64)},
                     device=dev)
y = dp([torch.randn(2, 33, 8, device=dev)])[0]        # another length, the same compile
```

What was missing, and what each part does:

* **Convolution and max pooling over a symbolic image size.** Before, every conv with a symbolic
  height or width went to the torch library. Under `bitwise_static` that silently broke the promise:
  on the CPU, 127 of 256 outputs differed from the static compile. Only the channels (the reduced
  axis) must be fixed now. The output size of a strided window, `(in + 2 pad - dil (k - 1) - 1) // s + 1`,
  is a size no kernel input carries. A kernel binds it from its input's size at call time with a
  derived size rule (`kernel/ir.py` `Derived`, kept through canonical names and in the cache key).
* **In bounds reads over a symbolic size.** A static compile drops the pad of a window read that
  provably stays inside the input (a 1 x 1 conv, or a strided conv without padding). The CPU then
  multiplies in float32 instead of float64. The symbolic compile now proves the same from the window
  rule, so both read in the same precision (`Strided._always_valid_symbolic`, `Load.inside`).
  Without that proof, 3174 of 8192 outputs of a 1 x 1 conv differed.
* **A max pool after a symbolic size** was refused at import. torch's pooling shape function
  branches on a remainder, and export kept that branch as an assertion on the size's parity
  (TS861), or as a program valid for half the sizes. During export that function is now a plain
  floor division, which gives the same result for every sign (`importer.floor_pool_sizes`).
* **Pooling to one cell and `x.mean((-2, -1))`** import as one mean over a `[..., H * W]` view, so
  the GPU tile has one reduced axis whose size the kernel binds from its input. As two reductions,
  the second kernel had no input carrying W. Fixed sizes take the same form, so the bits of an
  imported classifier head changed once with this version; they are still checked against float64.
* **Dim expressions in other forms.** torch.export and the IR shape rules write one size in
  different forms, such as `floor(floor(H/2 - 1/2)/2) + 1` and `floor(H/4 - 1/4) + 1`, or
  `ceiling(T/2)` and `floor(T/2 + 1/2)`. `dims_equal` now proves quasi affine dims equal on a grid
  of two periods per symbol. That proof also admits a strided slice `x[:, ::2]` of a symbolic dim.
* **Recurrent layers** (`ir/import_rnn.py`). Over a symbolic length, each layer calls
  `truestar::rnn_seq` during export, and the importer emits one IR `loop` per layer and direction:
  `select_dynamic` of `x[t]`, the same cell ops as the unrolled import, and `index_copy` of `h` at
  `t`. Step k of a reverse direction reads and writes position `T - 1 - k`. A fixed length keeps the unrolled import.
* **Refusals under the bitwise promise.** A library step that a symbolic dim causes is TS1423, and
  the step is named. A float64 fallback step is TS1760. Before, both compiled and only `prove` found
  the difference.

Added in shapes03b (12-01):

* **`avg_pool2d` over a symbolic size** is a Truestar kernel. Each output cell's divisor is computed
  in the kernel from the cell index and the input size, with the reference's formula (the window
  clipped to the padded input, or to the input without `count_include_pad`), instead of a table
  computed at compile time. The divisor is the same exact integer, so a static compile keeps its
  bits (checked on the CPU against the table version).
* **Adaptive pooling to more than one cell** is two kernels, columns then rows. Each is a sum over
  the whole axis with cell e's window `[floor(e H / OH), ceil((e + 1) H / OH))` as a mask, divided once
  by the window's row count. The bounds use `H = OH q + r` with `q` a derived size, so no floor op is
  needed. A static compile takes the same kernels, so the bits of adaptive pooling to more than one
  cell changed once (one division per axis instead of a weight per element; float64 checked).
* **Ceil mode** for max and average pooling over a symbolic size, where torch never drops a last
  window: `padding + stride - 1 <= dilation (kernel - 1)` (3 x 3 stride 2 with padding 0 or 1, 2 x 2
  stride 2). The size rule is then one rounded up quotient. Other settings drop the last window at
  some sizes only, and the import refuses them by name.
* **A mean over two or more symbolic dims that are not the last two** (`x.mean((1, 2))` of a
  channels last image, `x.mean((1, 3))`): adjacent dims import as one mean over their product, and
  dims apart are first moved together by a permute. One reduced axis, so the kernel binds every size
  on the CPU and on CUDA. Before, the divisor kernel had no input carrying W (ShapeError).
* **LSTM with `proj_size`**, fixed or symbolic length: the cell ends with `h = (o * tanh(c)) w_hr^T`,
  h is `[B, P]` and c `[B, H]`. Before, the import refused projections at any length.

Tests: `tests/test_dynamic_spatial.py` checks a small resnet (7 x 7 stride 2 stem, max pool, two
residual blocks, pooling to one cell, linear) at 6 image sizes from 32 x 32 to 224 x 224, every conv
geometry of the rule, and the mean. `tests/test_dynamic_rnn.py` checks LSTM, a 2 layer bidirectional
GRU and a ReLU RNN at 6 lengths from 2 to 64. Each case is bitwise the static compile at every size,
within 1e-4 of torch in float64, and runs on one compile, on the CPU and on CUDA. shapes03b adds
grouped and depthwise convs, a pooling chain (average with and without the padding count, ceil mode
max and average, adaptive to 2 x 3), adaptive pooling to 5 x 7 from inputs smaller than the grid, the
means over dims (1, 2) and (1, 3), and LSTMs with `proj_size` (2 layer bidirectional, no bias), each at
6 sizes, with TS1420 and no compile outside the declared range.
Timings against torch.compile with `dynamic=True` and with `mark_dynamic` come from
`scripts/bench_dynspatial.py`, measured in the final locked pass.

## Beyond declared ranges and traced branches (2026-12-16)

`compile_dynamic` refuses a size outside its declared range (TS1420), and a traced import (a model with
a Python `if` on a tensor value, the Longformer pattern) runs only the branches its examples took
(TS1771) at the one shape it was traced at (TS1775). `truestar.compiler.growing.compile_growing` keeps
those refusals as the edges of what is compiled and compiles what is new on first use, under one handle:

```python
import torch
from truestar.compiler.growing import compile_growing

mlp = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)).eval()
gp = compile_growing(mlp, (torch.randn(4, 16),), device="cpu")          # or axes= and dims= as compile_dynamic
for b in (7, 30, 120, 1):
    gp([torch.randn(b, 16)])
print(gp.stats)            # segments 3 ([2, 8], [2, 32], [2, 128]), statics 2 (4, the example; 1)
```

* **A size outside every range** compiles one range segment through `compile_dynamic` with
  `bitwise_static`. Without a declaration the dims that differ from the example become symbolic (axes
  whose two sizes agree share one name) over `[2, next power of two]`; past a declared range the new
  segment starts at the old edge and at least doubles it (`[2, 32]`, then `[33, 64]`, `[65, 128]`), so
  n distinct sizes cost about log2(n) compiles.
* **A shape no segment can take** compiles statically: a size 0 or 1 (torch.export specializes it), a
  range the bitwise promise refuses (TS1423, TS1425, TS1429, TS1760), or a model torch.export cannot
  trace at all. Each refusal is kept in `stats.refusals`, and an axis set refused once goes straight to
  static compiles afterwards.
* **A traced Python branch no example took** (TS1771 from the guarded stage) is traced on this input,
  added to the shape's traced options, and the shape is compiled again; the new path is verified
  against float64 on its first call like every compiled program. `learn_branches=False` keeps TS1771.
* **Bounds.** `max_programs` (32) bounds segments plus static shapes (TS1420 past it), `max_branches`
  (8) the traced paths of one shape (TS1771 past it).

Every result has the bits of the static compile of its shape that took its branch: a segment by the
promise above (deterministic launches, refusals where it cannot hold), a static entry by construction.
`gp.prove(inputs)` checks it against fresh static compiles, TS1426 at the first differing bit.

**Sizes read from tensors in a traced import.** Longformer with global attention could not be imported
at all before: its forward builds `torch.arange(num_global.max())` and narrows by that tensor, so the
recorded graph had a size torch.export could not bound. A one element integer tensor given as a size
(`arange`, `zeros`, `ones`, `empty`, `full`, `eye`, `linspace`, `new_*`, `narrow`) is now a decision
like `.item()`: the graph gets the number, and every run checks the value (TS1771 when it differs).

Tests: `tests/test_growing_shapes.py` (undeclared batch sizes, a declared range grown three times, the
bounds, a learned branch at two batch sizes, and a tiny Longformer at lengths 8, 12 and 16 with and
without global attention through one handle; each case `prove`d bitwise and within 1e-4 of float64),
`tests/test_trace_import.py::test_a_size_given_as_a_tensor_is_a_checked_decision`; tutorial
[Any shape, any branch](tutorials/any_shape.md).

## Limits

* Half precision measured on the RTX 5070 Ti only (float32 on the L4 and the 5070 Ti).
* `verify="bucket"` trusts a kernel binary verified at one shape for the others of its bucket; tail
  paths at other sizes are covered by the kernel test suite, not per call.
* `prove` needs the torch module (TS1427 for an IR program).
* Ceil mode pooling where torch drops a last window at some sizes (`padding + stride - 1 >
  dilation (kernel - 1)`, for example 3 x 3 stride 3 padding 1) is refused at import over a symbolic
  size; keep that dim static.
* Recurrent layers with unbatched input or training dropout keep the unrolled import for a fixed
  length.
