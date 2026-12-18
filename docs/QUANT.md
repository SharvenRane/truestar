# Quantized kernels with two verdicts

First written 2026-11-24. Code: `src/truestar/quant/` (`formats.py`,
`kernels.py`, `verify.py`, `model.py`); tests in `tests/test_quant.py`; study in
`scripts/quant_study.py`; speed in `scripts/bench_quant.py`; what Triton runs natively in
`scripts/probe_quant_triton.py`.

Pain row: P25 (low precision kernel bugs hidden in format loss; research items GAP_COMPETITORS 5
and PAIN_RESEARCH_3 R4). Never introduce items 1 (no silent fallback) and 3 (no silent wrong
results of our own).

## The problem

Every quantization stack reports one number per model: an accuracy or perplexity table against
the float model. When an NVFP4 or FP8 model scores badly on one kernel path, nobody can tell
whether the format lost the accuracy (expected) or the kernel is wrong (a bug): the comparison
against the float model mixes both, and no exact reference of the format exists in the stack.

## The redesign: two verdicts that never mix

* **(a) Kernel verdict.** The kernel's output is compared with the exact float64 product of the
  operands it was given, decoded exactly from their format: the dequantized weight, and for W8A8
  and W4A4 the very codes and scales the run time activation quantizer wrote. Only the rounding
  the kernel is allowed to do may remain. Anything more is a kernel bug: `TS460` for the matmul,
  `TS461` for the activation quantizer. A failing kernel is then diagnosed from the outside (see
  below) down to the wrong scale index, group size or element order.
* **(b) Format verdict.** Computed from float64 references only: the float model against the same
  model with every quantized weight dequantized and every quantized activation rounded by the
  format's own rule. No kernel runs in it, so a kernel bug can neither inflate nor hide it.
  Reported as loss delta, perplexity ratio, KL, per layer output change and decision flips beyond
  near ties (`TS462` when flips remain beyond near ties, `TS463` otherwise).

The usual baseline (the quantized model against the float16 model) is reported next to both, to
show what it can and cannot see.

## Use

```python
from truestar.quant import formats, kernels, verify, model

qw = formats.quantize_weight(w, "int4:g128")          # w: [N, K] float, any device
y = kernels.quantized_matmul(x, qw)                   # x: [M, K] float16 or bfloat16 on CUDA
chk = verify.verify_kernel(x, qw)                     # verdict (a), diagnosis on failure
print(chk.ok, chk.ratio, chk.message())

qm = model.quantize_model(model16, "nvfp4")           # every nn.Linear except lm_head
res = model.compare(model16, ids, ["int8", "int4:g128", "fp8_e4m3:channel", "nvfp4", "mxfp4"])
```

`QuantLinear` checks its kernel on the first call of every new input shape and dtype (the same
schedule as every other Truestar kernel, docs/KERNEL_IR.md section 7) and raises
`QuantKernelMismatchError` with the code, the layer, the ratio to the bound and the diagnosis.

## Formats (`formats.py`)

A format is its value table. Decoding is a lookup; encoding is round to nearest, ties to the even
code, saturating at the largest finite value (the `cvt.rn.satfinite` rule and the OCP MX rule).
Nothing in the reference calls a PyTorch or Triton cast; the tests compare the tables with torch's
float8 casts instead (all 256 codes of E4M3 and E5M2, and every tie).

| spec | elements | scales | activations |
|---|---|---|---|
| `int8` | INT8, [-127, 127] | float32 per output channel, amax / 127 | float16 or bfloat16 |
| `int4:g32`, `int4:g64`, `int4:g128` | INT4, [-8, 7] | float16 per group of G inputs, amax / 7 | float16 or bfloat16 |
| `fp8_e4m3:channel`, `fp8_e4m3:tensor`, `fp8_e5m2:...` | FP8 | float32 per channel or per tensor, amax / max | FP8 per token, amax / max |
| `nvfp4` | E2M1 | E4M3 per 16 inputs, times a float32 tensor scale amax / (448 * 6) | the same, per call |
| `mxfp4` | E2M1 | E8M0 per 32 inputs, 2^(floor(log2 amax) - 2) | the same |

INT4 layout: within each group, byte j holds input j in its low nibble and input j + G/2 in its
high nibble, so the kernel's low nibbles are the group's first half and its high nibbles the
second, and two `tl.dot` calls need no interleave. FP4 keeps the `tl.dot_scaled` layout (input 2i
in the low nibble).

## Kernels (`kernels.py`)

What Triton 3.7.1 runs on this RTX 5070 Ti (sm_120), from `scripts/probe_quant_triton.py`, each
checked against an exact float64 product and by the MMA instruction in the PTX:

| mode | PTX instruction | native |
|---|---|---|
| `tl.dot` E4M3 x E4M3 | `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` | yes |
| `tl.dot` E5M2 x E5M2 | `mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32` | yes |
| `tl.dot_scaled` MXFP4 (E8M0, block 32) | `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale.scale_vec::2X...ue8m0` | yes |
| `tl.dot_scaled` NVFP4 (E4M3 scales, block 16) | `mma.sync.aligned.m16n8k64...kind::mxf4nvf4.block_scale.scale_vec::4X...ue4m3` | yes |

So NVFP4 and MXFP4 both run on native block scaled FP4 tensor cores here; nothing is emulated.

* `w8`: weight only INT8. INT8 becomes float16 exactly by a magic number (q + 128 in the mantissa
  of 1024, minus 1152), `tl.dot` accumulates in float32, the channel scale multiplies once.
* `w4`: weight only INT4. Per group: two `tl.dot` calls on the exact integer weights (offset binary
  nibble in the mantissa of 1024, minus 1032; 128 and 136 for bfloat16), then one multiply by the
  group scale and one add. The weight is never rounded to float16 times scale, which is what
  kernels that dequantize before the dot do: an extra rounding per weight that the format does
  not have, and that verdict (a) would count against them. The magic number unpack made the
  kernel 1.85x faster at M = 2048 than integer conversions (1439 to 778 us, 4096 x 4096).
* `fp8`: W8A8 on the native FP8 MMA, float32 accumulate, per token activation scale times
  channel or tensor weight scale in the epilogue.
* `fp4`: W4A4 NVFP4 and MXFP4 through `tl.dot_scaled`; the NVFP4 tensor scales multiply in the
  epilogue.
* Activation quantizers: one program per row (FP8) or per row and 128 inputs (FP4). Division
  results are rounded to odd (truncate, then set the last bit when inexact) before the format's
  rounding, so each code is one correct rounding of the exact quotient; NVFP4 elements are
  encoded by comparing with the format's midpoints times the block scale (exact products), and
  MXFP4 scales come from the exponent bits. Result: every activation code equals the format's
  rule exactly. With a plain correctly rounded division instead, 35 of 262144 E4M3 codes and 72
  of 131072 NVFP4 codes differed from the rule (all at double rounding ties), and 7 tests fail.
  FP8 quotients are rounded onto the E4M3 or E5M2 grid in float32 before the cast, so the codes do
  not depend on Triton's cast route (below sm_90 it casts through float16, which double rounds
  next to the FP8 midpoints); a quotient beyond the format's largest value saturates to it, and a
  NaN input stays NaN (the format's NaN code; in NVFP4 a NaN input gives a NaN tensor scale and an
  infinite one a NaN block scale). Tests: tests/test_fp8_cast_route.py.
* Tile shapes are fixed per M bucket (M up to 16, up to 64, above), chosen by a sweep over the
  shapes of the benchmark; no autotuning and no split K.
* No fallback: a CPU tensor, a float32 activation, an unknown format or a K that the FP4 tiles
  cannot cover raises `QuantKernelError` or `FormatError`; an FP8 kernel or quantizer on a GPU below
  sm_89 raises `QuantKernelError` TS1890 before compiling.

## FP8 matrix unit admission (decision D6)

Ada (sm_89, QMMA) and Hopper (sm_90, wgmma) FP8 matrix units keep 13 fraction bits per group of
products (docs/TENSOR_CORE_MODELS.md, section 3), about 2^12 times coarser per group than the
float32 accumulation the bound below assumes. Truestar does not admit them: it refuses rather than
serving their result in a tolerance lane, and the refusal quotes the unit's probe record.
`truestar.quant.fp8units.record_for(capability)` gives the record.

| capability | fraction bits | status | vendor library FP8 GEMM | Truestar's FP8 kernels |
|---|---|---|---|---|
| sm_89 | 13 | contradicted by the L4 probe | refused, TS1891 | operands widened exactly to float16, float32 accumulation |
| sm_90 | 13 | published | refused, TS1891 | `max_num_imprecise_acc=0` keeps the dot off wgmma |
| sm_100 | 25 | published | admitted | native FP8 dot |
| sm_120 | 25 | validated by Truestar | admitted | native FP8 dot |
| any other capability, any ROCm GPU | unknown | no probe record | refused, TS1892 | operands widened exactly to float16 |

A vendor library GEMM is one where the library picks the unit (`torch._scaled_mm`, the cuBLASLt
arm of `truestar.lpgemm` recipe `fp8_hybrid`); it is refused before it runs. Truestar's own kernels
never reach a refused unit, so they still run there with their first call float64 check. A
checkpoint that declares the H100 fp8 unit as its reference arithmetic (docs/ARITH_PROFILE.md) is
not affected: that path emulates the declared unit exactly on the CPU and never runs it. The
`ops.cast` to float8_e4m3fn keeps its rule (finite values past the grid saturate to +-448): a cast is
one exact rounding rule, not a matrix unit.

## Verdict (a): the bound

Per output element, for a kernel that promises float32 accumulation of exact products (every
product of two codes here is exact in float32):

    |y - ref| <= u_out |ref| + 16 sqrt(K) 2^-24 S + floor_out,     S = sum_k |x_k| |w_k|

`u_out` is the output dtype's unit roundoff (2^-11 float16, 2^-8 bfloat16), `floor_out` half its
smallest subnormal. The sqrt(K) term is the probabilistic accumulation bound (Higham and Mary) with
lambda 16; the rigorous worst case `K 2^-23 S` is reported as `worst_case_ratio`. NaN or infinity
where the reference is finite always fails. Measured on correct kernels: the accumulation part
of the error stays under 0.036 of its term over every format and K of 512 and 4096; the whole
ratio peaks at 0.92 in the model study, where the output rounding itself dominates.

Why per element and not one relative tolerance: Truestar's kernel layer uses `max |out - ref| /
max |ref|` under 2e-3 times a log factor for float16. That rule would also catch the injected
bugs below against the dequantized reference; the per element bound is what makes the
statement exact (no element may deviate beyond its own rounding), and it is what the
diagnosis builds on.

## Diagnosis: naming the bug from outside the kernel

`verify.diagnose(qw, run)` reads the weight the kernel actually uses: input row k is the unit
vector e_k, so output row k is column k of the effective weight (one exact product, one scale,
one rounding; unit vectors quantize exactly in every format). Comparing it with the dequantized
weight gives the wrong channels and groups, and per wrong channel whether whole groups are off
by one factor (a wrong scale: which group's scale it got, or the granularity at which the factor
changes) or the right values sit at the wrong inputs (pairs swapped, or the two nibbles of each
byte swapped). No access to the kernel's code is needed.

Injected bugs (a `BUG` constexpr in each kernel, `kernels.BUGS`; used by tests only), on a
64 x 1024 x 128 problem:

| kernel | injected bug | ratio to bound | diagnosis |
|---|---|---|---|
| int8 | scale of the neighbouring channel | 587 | every input of the channel off by one factor: a wrong scale |
| int4:g128 | scale of the next group | 1480 | whole groups off; group 0 got the scale of group 1 |
| int4:g128 | last group reuses the previous scale (off by one at the boundary) | 765 | group 7 got the scale of group 6 |
| int4:g128 | groups of 64 assumed (wrong group boundary) | 2180 | the factor is constant over 64 inputs but the format's groups hold 128 |
| int4:g32 | low and high nibbles swapped | 6190 | the first and second half of each group swapped: nibbles in the wrong order |
| fp8_e4m3:channel | tensor scale used where channel scales were promised | 459 | every input of the channel off by one factor |
| fp8_e4m3:channel | float16 accumulator | inf | effective weights not finite: accumulator too narrow (FP8 codes times FP8 codes overflow float16) |
| nvfp4 | scale of the next block | 2230 | block 0 got the scale of block 1 |
| nvfp4 | scales read as if each covered 32 inputs | 2040 | whole blocks off: a wrong scale index |
| nvfp4 | the two codes of each byte swapped | 5830 | neighbouring inputs swapped in pairs |
| mxfp4 | scale of the next block | 3300 | a wrong scale index |

Format loss of the same layer (verdict b) is identical with and without the bug, by construction
and asserted in the tests.

## Results: a trained small Llama (scripts/quant_study.py)

Model: `truestar.rlkernels.llama` (RMSNorm, rotary, grouped query attention 8 on 4 heads, SwiGLU),
dim 512, 4 layers, hidden 1536, vocab 512, trained 800 steps (17 s) on a synthetic language built
in code (a Markov chain with a copy rule, entropy floor about 0.83 nats). Every linear layer of the
blocks is quantized (28 layers); the lm head stays float16. Held out: 16 sequences, 2048 scored
positions. float64 cross entropy 0.8128, float16 0.8128. Near ties: the float64 model's top 1
margin within 4 times the float16 model's own logit error at that position.

| format | weights | (b) delta CE | (b) ppl ratio | (b) KL | (b) flips (near ties) | (b) layer output change | (a) worst ratio | baseline vs fp16: rel, flips |
|---|---|---|---|---|---|---|---|---|
| int8 | 12.7 MB | +0.0001 | 1.0001 | 0.0000 | 0 (0) | 0.35% to 0.53% | 0.90 | 0.005, 0 |
| int4:g128 | 6.5 MB | -0.0019 | 0.9981 | 0.0018 | 13 (0) | 5.5% to 8.3% | 0.91 | 0.086, 13 |
| int4:g32 | 7.1 MB | +0.0012 | 1.0012 | 0.0014 | 14 (0) | 4.6% to 7.1% | 0.91 | 0.106, 14 |
| fp8_e4m3:channel | 12.7 MB | +0.0014 | 1.0014 | 0.0003 | 3 (0) | 1.8% to 2.8% | 0.92 | 0.038, 3 |
| fp8_e4m3:tensor | 12.6 MB | -0.0013 | 0.9987 | 0.0003 | 5 (0) | 1.8% to 2.8% | 0.92 | 0.034, 4 |
| fp8_e5m2:channel | 12.7 MB | +0.0004 | 1.0004 | 0.0011 | 8 (0) | 3.5% to 5.5% | 0.91 | 0.066, 12 |
| nvfp4 | 7.1 MB | -0.0039 | 0.9961 | 0.0042 | 20 (0) | 6.0% to 9.9% | 0.91 | 0.137, 17 |
| mxfp4 | 6.7 MB | -0.0064 | 0.9937 | 0.0073 | 25 (1) | 9.2% to 13.5% | 0.92 | 0.306, 27 |

The float16 model's linear weights are 25.2 MB. Negative loss deltas are within the noise of
2048 positions on a model near its entropy floor; KL and flips grow as expected from INT8 to
MXFP4. Every kernel passed verdict (a) on every layer; the kernel model against the float64
format reference flips 0 to 12 decisions, of which those beyond near ties come from float16
compute elsewhere in the model (attention, norms) feeding the activation quantizers.

**Injected bug in one layer, the whole model run again:**

| format, layer, bug | (a) | (b) | baseline vs fp16 without bug | with bug |
|---|---|---|---|---|
| int4:g128, blocks.2.mlp.down_proj, last group scale | TS460 at that layer only, ratio 2810, "group 11 got the scale of group 10" | unchanged | rel 0.0859, 13 flips | rel 0.0861, 14 flips |
| int4:g128, blocks.1.attn.o_proj, next group's scale | TS460, 6260, "group 0 got the scale of group 1" | unchanged | 0.0859, 13 | 0.0854, 10 |
| nvfp4, blocks.0.mlp.up_proj, next block's scale | TS460, 5150, "block 1 got the scale of block 2" | unchanged | 0.137, 17 | 0.161, 17 |
| fp8_e4m3:channel, blocks.3.attn.q_proj, tensor scale for channel | TS460, 1980, "off by the factor 1.065: a wrong scale" | unchanged | 0.038, 3 | 0.074, 9 |

The baseline moves by less than the spread between formats (and for the first two, by less
than its own run to run meaning: fewer flips with a bug than without), so it cannot tell these
bugs from format loss. Verdict (a) names the layer and the bug in every case.

## Speed (scripts/bench_quant.py)

RTX 5070 Ti shared with other jobs, torch 2.11, Triton 3.7.1, Llama 7B class shapes, GPU time per
call in microseconds: each call captured 20 times in a CUDA graph and replayed by
`triton.testing.do_bench`, median of 5 rounds. The cuBLAS baseline is the faster of graph and
plain launches. Quantized rows include the activation quantizer.

M = 1 (decode at batch 1):

| shape | cuBLAS fp16 | Truestar fp16 | int8 | int4:g128 | fp8 e4m3 | nvfp4 | mxfp4 | torch._scaled_mm fp8 (tensorwise, with quant) |
|---|---|---|---|---|---|---|---|---|
| 4096 x 4096 | 43 | 19 | 12 | 11 | 12 | 13 | 11 | 24 |
| 11008 x 4096 | 110 | 111 | 38 | 23 | 33 | 23 | 18 | 40 |
| 4096 x 11008 | 116 | 111 | 36 | 28 | 39 | 27 | 25 | 76 |

The 4096 x 4096 row is L2 resident: its float16 weights (32 MB) fit in the card's 48 MB L2, and
graph replay reads them again from there, so 19 us (1.77 TB/s of weights) is above the card's
896 GB/s DRAM bandwidth and is not what a decode step that streams the weights from DRAM gets. The
two larger shapes (90 MB of float16 weights) do not fit and are DRAM bound.

Linear layers of one 7B class block (4 x 4096 x 4096, 2 x 11008 x 4096, 1 x 4096 x 11008) at
batch 1: cuBLAS 508 us, Truestar fp16 409 us, int8 160 us, int4:g128 118 us, fp8 153 us, nvfp4
125 us, mxfp4 105 us, `torch._scaled_mm` FP8 252 us. INT4 weight only is 3.5x Truestar's float16
kernels and 4.3x cuBLAS on the linear layers of a decode step (the research target was 1.8x over
float16 at batch 1). This counts linear layers only, not attention or norms.

M = 16: 1.5x to 5.2x over cuBLAS for every format except NVFP4 on 4096 x 4096 (1.0x, its
quantizer launch dominates), 3.7x on the larger shapes. M = 256 and 2048 (compute bound; large M rows
moved by up to 1.8x between two runs because other jobs shared the GPU, ranges over both runs):

| format | M = 256 vs cuBLAS | M = 2048 vs cuBLAS |
|---|---|---|
| int8 | 0.76x to 0.96x | 0.56x to 1.07x |
| int4:g128 | 0.47x to 0.97x | 0.46x to 1.05x |
| fp8 e4m3 (with quant) | 1.54x to 1.62x | 1.12x to 2.06x |
| nvfp4 (with quant) | 1.72x to 3.15x | 2.28x to 4.05x |
| mxfp4 (with quant) | 1.77x to 3.07x | 2.34x to 3.84x |

Weight only INT8 and INT4 do not speed up large prefill (they dequantize on CUDA cores; that is
expected, they are a decode format). FP8 and FP4 use their own tensor cores and win at every M.

`torch._scaled_mm` on torch 2.11 with this GPU refuses row wise scales ("Rowwise scaling is not
currently supported on your device"), so the comparison uses tensorwise scales. Matmul only, our
FP8 kernel against it: 8 against 14 us (4096 x 4096, M = 1), 33 against 31 (11008 x 4096), 29
against 65 (4096 x 11008); at M = 2048 1.5x to 2.1x of cuBLAS for ours against 1.6x to 2.2x for
`_scaled_mm`, which is slightly faster at large M.

## Found while building

* **PyTorch on CUDA divides by a Python scalar as a multiply by the rounded reciprocal.** 37 of
  64 rows of `x.abs().amax(1).float() / 448` were one float32 ulp off the correctly rounded
  quotient (CPU torch and Triton's `div_rn` agree with exact arithmetic). The first quantizer
  check called a correct FP8 kernel wrong because of it. `formats.div_f32_rn` rounds correctly.
* **`torch.pow(2.0, e)` and `torch.ldexp` on CUDA are not exact for 35 of the 254 E8M0
  exponents** (2^-19 came back as 2^-19 (1 - 2^-53)). That made the reference call a correct MXFP4
  quantizer wrong on 505 elements. `formats.pow2` builds powers of two from exponent bits.
* Both were false alarms of the reference, found by its own checks before anything shipped.

## Not done or not verified

* No CLI flag yet (`truestar check --quant`); the API and the study script are the interface.
* Activations of FP8 are per token only (no static per tensor activation scale); INT4 is
  symmetric (no zero point); no GPTQ or AWQ style calibration, round to nearest only.
* Compared against torchao: not installed. Against `torch._scaled_mm`: tensorwise only (rowwise
  unsupported here).
* (Closed 12-03: published MXFP4, MXFP8 and NVFP4 files are now decoded byte for byte, see
  "MXFP4, MXFP8 and NVFP4 checkpoints" below.)
* One GPU (sm_120). Other GPUs, ROCm and the Hopper 14 bit FP8 accumulator are not tested; on a
  GPU whose FP8 MMA accumulates in fewer bits the bound would flag it (by design), which is not
  yet seen on hardware.
* End to end decode tokens per second through a whole model with CUDA graphs is not measured;
  the decode numbers above are the linear layers of one block.
* Real pretrained models: none (no downloads); the study model is trained in code for 17 s.

## Low precision formats: MX, the FP8 variant trap, keyed stochastic rounding

Added 2026-11-24 (ledger row P50; research items 2.4, 2.3 and 2.1 of
the unpublished research notes). Code: `quant/mx.py`, `quant/mx_kernels.py`,
`quant/fp8variant.py`, `quant/sround.py`, the `sim:mi350-tf32` profile in `devsim/profiles.py`. Tests: `tests/test_lowp.py`. Numbers:
`scripts/lowp_study.py`, `results/lowp/study.json` (RTX 5070 Ti, torch 2.11, Triton 3.7.1).

### MX formats (`mx.py`)

MXFP8 (E4M3, E5M2) and MXFP4 (E2M1): one UE8M0 scale per 32 elements, every value its table
entry times 2^(code - 127) in float64. All 16 FP4 codes and the FP8 codes equal ml_dtypes' tables; encoding at every tie
equals ml_dtypes' round to nearest even. Three scale rules, because they decide which blocks clip:

| rule | X | source |
|---|---|---|
| `floor` | 2^(floor(log2 amax) - emax) | OCP MX v1.0, and v1.1 with expAdj = 0 |
| `floor_adj` | one power of two higher when the block max would round out of range | OCP MX v1.1 (Oct 2026) equation 4, expAdj |
| `ceil` | 2^ceil(log2(amax / max)) | arXiv 2506.08027 appendix A.1 (the MXFP8 training recipe) |

Measured on the linears of 4 of the 32 blocks of SmolLM2-360M (39.3M weights): relative MSE
against float64, and elements the clamp changed:

| format | floor | floor_adj | ceil |
|---|---|---|---|
| mxfp8_e4m3 | 9.23e-4, 196373 clipped | 7.06e-4, 0 | 7.06e-4, 0 |
| mxfp8_e5m2 | 2.94e-3, 115669 | 2.78e-3, 0 | 2.78e-3, 0 |
| mxfp4 | 1.38e-2, 293914 | **1.31e-2**, 0 | 1.44e-2, 0 |

The v1.0 rule clips 0.1 % to 0.75 % of elements; `floor_adj` never clips (asserted in the
tests) and has the lowest error in every row; `ceil` equals it on FP8 but is worse than
`floor` on E2M1, where rounding the scale up wastes part of a 2 bit exponent range.
`mx.check_quantizer` checks any MX quantizer's output against a rule (TS1008 for a scale, naming
the rules the scales do follow; TS1009 for an element).

Kernel (`mx_kernels.py`, one `tl.dot_scaled` per K tile, float32 accumulate): MXFP8 E4M3 x E4M3,
E5M2 x E5M2 and mixed pass verdict (a) (worst ratio 0.0014 at 4096 x 4096 x 4096); a scale moved
by one block fails it. At 4096 cubed: 1155 us (E4M3) against 1393 us for the float16 cuBLAS
matmul, with untuned tiles.

Not shipped: MXFP6 (E2M3, E3M2). No GPU kernel runs it (Triton 3.7.1's `tl.dot_scaled` raises
"NYI: lhs_format e2m3"), so the format, its FP6 tables and its stochastic rounding targets were
removed rather than offered as a reference with nothing to check.

### The FP8 variant trap (`fp8variant.py`)

OCP FP8 (E4M3 "fn", max 448, negative zero at 0x80; E5M2 with Inf) is what NVIDIA GPUs and AMD
MI350 (gfx950) compute; FNUZ FP8 (E4M3FNUZ bias 8, max 240, 0x80 the only NaN, no Inf; E5M2FNUZ)
is what MI300 class GPUs (gfx942) compute (AMD ROCm workload optimization page: "MI300X uses the
FNUZ FP8 variant, while MI350X uses the OCP FP8 variant"). Every normal E4M3 code is worth exactly
half under FNUZ (asserted for each), so a checkpoint for one family read by the other is off by 2x
with no error. `check_tensor`, `check_tensors`, `check_safetensors` (reads the header itself) and
`check_onnx` resolve each FP8 tensor's variant from its dtype name (torch, ONNX, MLIR, ml_dtypes,
safetensors, Triton `fp8e4nv` / `fp8e4b8`, HIP) or, when the name does not say, from the bits
(0x7F and 0xFF are the FNUZ maximum but NaN in OCP E4M3; 0x80 is a common OCP negative zero but
the FNUZ NaN), then compare with the target: TS1000 mismatch, TS1001 ambiguous name (`e4m3`,
`fp8`), TS1002 inferred, TS1003 the bits contradict the name, TS1004 undetermined, TS1005 target
unknown. ml_dtypes' `float8_e4m3` is a third E4M3 (IEEE style with Inf, max 240) and is named as
such, never as OCP.

`sim:mi350-tf32` (devsim): MI350 has no TF32 hardware; TF32 is software emulation through BF16
(documented). It is modelled as BF16 inputs with float32 accumulation, a hypothesis since the
algorithm is not published (a split into several BF16 terms would be more accurate). Its
tolerance floor is BF16 (u = 2^-8), not TF32's 2^-11.

Tried and not shipped: adaptive per block 4/6 scale lowered weight error but did not improve
model loss (WikiText, SmolLM2-360M). Measured: weight MSE lower on 224 of 224 linears (median
ratio 0.84), W4A4 cross entropy delta +0.272 against +0.238 for plain NVFP4, KL 0.281 against
0.277. Plain `nvfp4` is unchanged.

### Keyed stochastic rounding (`sround.py`)

Element i of a call at (key, site, step) rounds away from zero exactly when r < f * 2^32, with r
the top 32 bits of Truestar's keyed hash `mix(K ^ i)` (docs/RANDOM.md) and f = (|x| - lo) /
(hi - lo). It is integer arithmetic on the float32 bits of x, with an optional per element power
of two scale (an MX or NVFP4 block exponent) folded into the shifts, so nothing rounds before the
decision. Targets: E4M3, E5M2, E2M1, bfloat16, float16. Four implementations give the
same codes: `round_python` (exact rationals, one element at a time), `round_torch` on the CPU and
on CUDA, and `round_triton`. They are bitwise equal on 1M elements for E2M1, E4M3 and BF16 and, in
the tests, for all five targets with and without scales, including zeros, subnormals and
saturating values. `verify_codes` checks any SR kernel bit for bit (TS1006 names the first
differing element); `bias_test` checks unbiasedness statistically (TS1007).

Bias bound: E[round(x)] - x lies in [0, 2^-32 quantum). Measured over 400 draws of 4000 elements
per target: mean error between -1.8e-4 and 5.2e-4 quanta, pooled |z| at most 1.61, variance ratio
to f (1 - f) 0.9985 to 1.0006; a rounder skewed on 5 % of elements fails the test. Saturation
(|x| at or above the max) clamps and is excluded from the test, as it is biased by design.

Gain shown: adding 1e-3 ten thousand times to a bfloat16 accumulator at 1.0 stays at 1.0 with
round to nearest; keyed SR ends at 11.008 (mean of 1024, std 0.59; float64 11.0).

Cost: 16M float32 elements, Triton SR to BF16 codes 781 us and to E4M3 845 us against 139 and 92
us for torch's round to nearest casts (5.6x and 9.2x; the SR kernel writes int64 codes, 8 bytes
per element); the torch ops path takes 34.5 ms. Hardware SR (Blackwell `cvt.rs`, CDNA4 `sr`
converts) is not wrapped, so there is no explicitly nondeterministic fast mode yet.

### Not done

* SR writes int64 codes; no SR fused into a matmul epilogue or an optimizer step; no hardware SR.
* The FP8 variant check is an API; it is not wired into `truestar conform` or a CLI flag.
* No AMD GPU was used; the gfx942 and gfx950 facts come from AMD's documentation.

## Checkpoints and the formats PyTorch users ask for

Added 2026-11-29. Code: `quant/ckpt.py`, new kernels in `quant/kernels.py`, bounds in
`quant/verify.py`. Tests: `tests/test_quant_import.py`. Codes TS464 (now raised), TS465, TS466.

### Three more formats

| spec | what | PyTorch counterpart |
|---|---|---|
| `int8_dyn` | W8A8 INT8: int8 weights per channel, activations int8 per token at run time, `tl.dot` on int8 with exact int32 accumulation | torchao int8 dynamic activation, int8 weight (on `torch._int_mm`) |
| `int4:g32:zp`, `int4:g64:zp`, `int4:g128:zp` | asymmetric INT4: unsigned codes minus a zero point per group, float16 group scales | torchao int4 weight only (zero points), GPTQ and AWQ checkpoints |
| `fp8_e4m3:b128` | E4M3 weights with one float32 scale per 128 x 128 block, activations E4M3 per token and 128 inputs | block scaled FP8 checkpoints (`weight_scale_inv`, the 128 x 128 recipe) |

The zero point kernel puts both the code u and the zero z into the mantissa of 1024 (128 for
bfloat16) and subtracts, so u - z is exact and no extra rounding enters; act order (a GPTQ
`g_idx` that is not k // G) becomes an input permutation, one gather of the activations.

### Derived bounds

* `int8_dyn`: the integer dot product A is exact, so the kernel output is fl_out(fl(fl(fl(A) sx)
  sw)) and the bar is u_out |ref| + (1 + u_out) gamma_3 |ref| + floor_out, gamma_3 = 3u / (1 - 3u),
  u = 2^-24. No accumulation term and no lambda: it is a rigorous bound, and anything past the
  scale and output roundings is a bug.
* `fp8_e4m3:b128`: the bound of the other kernels plus 3 u S for the two scale multiplies and one
  add per 128 wide K step.
* `int4:gG:zp`: the bound of `int4` unchanged (products of float16 activations and integers up to
  15 are exact in float32).

Planted errors at real bug size (rule 19): an output moved by 10 output roundings fails both new
bars (CPU tests, outputs rounded from the exact float64 product pass); an activation scale read
through bfloat16 (relative error up to 2^-9, four float16 roundings) fails `int8_dyn`; one
activation code one step off is TS461.

Injected kernel bugs and their diagnosis:

| kernel | bug | diagnosis |
|---|---|---|
| int4:g128:zp | zero point of the next group | groups off by a whole number of scale steps: a wrong zero point |
| int4:g128:zp | zero read as z - 1 (GPTQ v1 without its + 1) | every wrong group off by exactly one step: the zero point is off by one |
| int4:g128:zp | scale of the next group | group 0 got the scale of group 1 |
| int8_dyn | scale of the neighbouring channel | a wrong scale |
| int8_dyn | activation codes truncated instead of rounded | TS461 |
| fp8_e4m3:b128 | weight block row of the next 128 channels | a wrong scale |
| fp8_e4m3:b128 | activation scale of the next K block | TS460 |


### Speed (`scripts/bench_quant.py --lean`, `results/quant/bench_2026-11-29.json`)

RTX 5070 Ti, clock locked at 2400 MHz, an exclusive GPU lock, commit 13574d05, torch
2.11, Triton 3.7.1, 3 rounds, GPU time per call with the activation quantizer included, speedup
over cuBLAS float16 (Llama 7B class shapes, ranges over the three shapes):

| format | M = 1 | M = 16 | M = 256 | M = 2048 |
|---|---|---|---|---|
| int8 (weight only) | 3.0x to 3.3x | 1.5x to 2.6x | 0.84x to 0.87x | 0.87x to 0.88x |
| int8_dyn | 2.8x to 3.3x | 1.4x to 3.0x | 2.4x to 2.6x | 2.7x to 3.0x |
| torch._int_mm int8 dynamic | refuses M <= 16 | refuses | 1.3x to 1.7x | 1.1x to 1.2x |
| int4:g128 | 3.4x to 4.2x | 1.6x to 3.6x | 0.85x to 0.89x | 0.89x to 0.90x |
| int4:g128:zp | 3.2x to 4.0x | 1.6x to 3.5x | 0.64x to 0.67x | 0.68x to 0.71x |
| fp8_e4m3:channel | 2.9x to 3.2x | 1.5x to 3.0x | 1.5x to 1.7x | 1.6x to 1.8x |
| fp8_e4m3:b128 | 3.6x to 4.2x | 1.8x to 3.3x | 1.1x to 1.2x | 1.1x to 1.3x |

`int8_dyn` against PyTorch's own int8 dynamic path (eager quantization plus `torch._int_mm`):
2.1x to 2.5x faster at M = 2048, 1.5x to 2.0x at M = 256, and it runs at decode sizes where
`_int_mm` raises ("self.size(0) needs to be greater than 16"). The zero point kernel costs 2% to
5% at decode and 25% to 35% at large M against the symmetric one (one more subtract per weight on
CUDA cores; a weight only format is a decode format). Block FP8 pays a scale multiply per 128 wide
K step and is 0.70x of per channel FP8 at M = 2048.

### Importing quantized checkpoints (`ckpt.py`)

`from_gptq`, `from_awq` and `from_fp8` read one linear's tensors; `import_linears(state_dict,
quantization_config)` finds every quantized linear of a checkpoint; `load_into(model, ...)`
replaces each `nn.Linear` by a `QuantLinear` on the imported weight and loads the other tensors,
listing every mismatch at once; `dequantize_state_dict` gives float weights for loaders that take
them (`truestar.models.from_pretrained`), with TS1396 counting the values the target dtype rounds.
Nothing is requantized: `dequantize()` of an imported weight equals the checkpoint's own formula,
(code - zero) * scale for GPTQ and AWQ, code times the block's `weight_scale_inv` for block FP8,
bit for bit in the tests (packers written from the documented layouts, not from the importer).

Layouts checked against the projects' own code on 2026-11-29: GPTQ packs codes along the input
dim, code j of a word at bits 4j, zero points along the output dim; format v1 (`gptq`, the
default) stores zero - 1, v2 the zero itself. AWQ packs along the output dim in the order 0, 2, 4,
6, 1, 3, 5, 7. Block FP8 stores `weight_scale_inv` = amax / 448 and multiplies by it.

Found: a GPTQ v1 zero of 0 is stored as -1, which in 4 bits is the field 15. A runtime that adds 1
per field with the 4 bit wrap reads 0 (the quantizer's value); one that adds 1 without the wrap
reads 16, a whole scale step off for every weight of that group. Truestar reads 0 and reports the
count (TS465), so the disagreement is visible instead of silent. The planted error test shows
the size of the confusion the other way round: v2 zeros read as v1 put every weight exactly one
step off.

Refused (TS464, `QuantImportError`): bits other than 4, group sizes other than 32, 64 and 128
(including whole channel groups), AWQ GEMV, a `g_idx` whose groups are not all of size G, scales
that float16 (int4) or float32 (FP8) cannot hold exactly, FP8 blocks other than 128 x 128 E4M3.
A static FP8 `input_scale` is replaced by per token scaling (TS466).

GPTQ group scales stored in bfloat16 (TheBloke's and other AutoGPTQ 8 bit exports) that float16 cannot
hold are imported exactly as `affineB:gG` with float32 scales, so the float64 reference reads the stored
bfloat16 values; 2 to 4 bit layers whose scales all fit float16 stay `int4:gG:zp`. The all zero bias
AutoGPTQ writes for every quantized linear is left out of a model that has no bias there (the names are
listed in `lm.info.ignored`); a bias with any nonzero or NaN entry is refused as unused (TS1393). Adding
zero changes no value but one: where a product element is exactly -0, adding a +0 bias makes it +0, and
without the bias it stays -0 (IEEE sum of opposite zeros), so the model with the bias left out matches the
folder without that bias bit for bit, and the folder with it up to the sign of an exact zero. Both are tested on AutoGPTQ's own tensors (tests/test_quant_real_gptq.py).

### Not done

* compressed-tensors `pack_quantized` int4, bitsandbytes NF4 and int8, HQQ, Marlin and exllama
  repacked layouts, GPTQ 2, 3 and 8 bit: not imported (TS464).
* Quantized experts, latent attention projections, fused projections and a quantized head are
  refused by `from_pretrained` (TS464); `dequantize_state_dict` gives float weights for them.
* W8A8 (`fp8_e4m3:b128`, `int8_dyn`) folders run compiled on CUDA with the boundary rule below;
  only a block FP8 folder is tested end to end (no int8_dyn checkpoint format exists to import).

### Quantized folders in `from_pretrained`

A folder whose config.json has a `quantization_config` (GPTQ, AWQ, FP8) loads as real quantized
layers: every attention and dense MLP projection is a `QuantizedLinear` (models/decoder.py) whose
parameter leaves are the checkpoint's own codes and scales repacked for the kernels (`qdata`,
`qscale`, `qzero`, `qperm`; layout in `quant/native.py`). Its call is the IR op `quant_linear`:

* the float64 reference interpreter dequantizes exactly (and rounds W8A8 activations by the
  kernels' own rule: float32 scales amax / max, the format's rounding over them);
* the compiled program on CUDA runs the quantized kernel; the first call of each shape is checked
  against the exact float64 product of the operands the kernel read (verdict a, TS460 / TS461),
  on top of the compiler's region check against the reference interpreter.

Tests (tests/test_quant_native.py): a GPTQ folder, with and without act order, gives the same
logits in the reference interpreter as the float folder of its exact dequantization (rtol 1e-5);
one zero point one step off in one group moves them past that bar; a block FP8 folder loads with
its codes bit for bit and reports TS466 for a static input scale; a quantized head or one float
block linear is TS464 with every problem listed. On CUDA (PC, 01c7f291 and after) the compiled
GPTQ model runs the kernels, checked, within 2e-2 of the float model, and decodes; a kernel bug
planted inside the loaded model (zero point off by one) raises TS460.

W8A8 boundaries in the end to end check (decided 11-29). A compiled block FP8 model passed every
region (largest region error 0.00056) but failed end to end, 0.149 (float16) and 0.142 (bfloat16)
against the bar: the whole program reference quantized activations that differ from the device's
by upstream rounding, so FP8 codes moved at rounding ties. Now the region check of each W8A8
`quant_linear` records the float64 product of the activations quantized from the very float16
inputs the device fed it, and the end to end reference takes that value at the boundary
(`Runtime.quant_boundary`, an override like the replayed pool and topk decisions) and checks
everything downstream in float64 at the unchanged bar. No region only verdict and no looser bar.
A planted error at real bug size (a `quant_linear` output off by 2^-7, 14x the largest region error,
with the kernel's own first call check off) is still refused.
* No real downloaded checkpoint was decoded (no downloads); the layouts come from the projects'
  code and are tested with packers written from them.
* FP8 training: see "FP8 training GEMMs on the tensor cores" below (gap G22).

### NF4 and compressed tensors int4 (11-29)

* `nf4`: bitsandbytes' 4 bit normal float. Code c stands for NF4[c] (16 float32 levels) times
  its block's float32 absmax, blocks of 64 inputs; `dequantize()` is that product in float64.
  Kernel (`matmul_nf4`): per block the levels times the absmax in float32, rounded once to the
  activation dtype, then float32 `tl.dot`. That weight rounding is part of the kernel's design, so
  its bar adds (u + 2 u32) S to the int4 bound (`verify.bound`), derived, not a constant. CPU
  tests: an output computed with exactly the kernel's rounding passes, an output 10 output
  roundings off and a level one step off fail. Injected kernel bugs (next block's absmax, a level
  one step off) are TS460.
* Import (`ckpt.from_bnb_nf4`): the packed codes (row major [N, K], first code in the high
  nibble), the absmax or its nested form (uint8 codes over the 256 entry nested_quant_map times a
  float32 nested absmax per 256 blocks, plus the nested offset, computed in float32 as the producer
  does), the quant_map (must equal the NF4 table) and the packed JSON quant_state. fp4 quant_type,
  other block sizes and a different table are TS464.
* Import (`ckpt.from_compressed_int4`): `pack-quantized` group int4, symmetric to `int4:gG`,
  asymmetric to `int4:gG:zp` (stored code and zero point, both plus 8, give u - z exactly), act
  order (`weight_g_idx`) as the input permutation. Channel and tensor strategies are TS464.
* Both formats load through `from_pretrained` as native quantized layers (`QuantizedLinear`),
  matching the float folder of their exact dequantization (rtol 1e-5) in the reference interpreter.
* Layouts checked on 11-29 against bitsandbytes' functional, utils and default backend code and
  compressed tensors' pack quantized compressor and helpers.

### Quantized experts and fused projections in `from_pretrained` (11-29)

* Routed experts (Mixtral, Qwen2 MoE and Qwen3 MoE, OLMoE: every expert's gate, up and down projection, in the
  `mlp.experts.e` or Mixtral `block_sparse_moe.experts.e.w1/w3/w2` spelling) and the shared expert load as
  `QuantizedLinear`; the router gate (and a shared expert gate) stays float, and a quantized router is TS464.
  Stacked expert tensors (`experts.gate_up_proj`) and latent attention (MLA) projections are not covered (TS464).
* Fused projections (Phi 3 `qkv_proj`, `gate_up_proj`) are split by rows (`QuantWeight.rows`: the same codes,
  scales and zero points); a block FP8 split that cuts a 128 row scale block is TS464.
* Tests (tests/test_quant_moe.py): Mixtral, Qwen2 MoE with a shared expert, and Phi 3 GPTQ folders give the
  logits of the float folder of their exact dequantization (rtol 1e-5); one zero point one step off in one
  expert moves them; compiled on CUDA (RTX 5060 Laptop) within 2e-2 of the float model.

## FP8 training GEMMs on the tensor cores (`quant/fp8train.py`, 11-29, gap G22)

`FP8TrainLinear` (and `fp8train.convert(model)`) runs the forward, input gradient and weight gradient of a
linear layer in FP8 E4M3 with float32 accumulation on Truestar's FP8 kernel: activations, dY and dY^T per row,
the weight and X^T per tensor (one scale, so W and W^T hold the same values and the input gradient is the
gradient of the weight the forward used). The first step of every shape checks all three GEMMs against the
exact float64 product of the operands the kernel read (TS460) and every quantizer against the format rule
(TS461); later steps run unchecked. Deterministic, and the forward rows are batch invariant (tested).

Tests (tests/test_fp8train.py, RTX 5060 Laptop): first step checks at M 16, 200, 1024 in bf16 and fp16; a result off by
2^-7 in each of the three GEMMs is TS460 naming that GEMM; a float16 accumulator is caught; gradients within
15% of bf16; a 30 step AdamW run learns. Found: the GPU writes negative zero (0x80) for a negative quotient
that rounds to zero, which the table encodes as 0; the quantizer check compares values.

Speed (scripts/bench_fp8train.py, results/fp8train/bench_2026-11-29.json; PC RTX 5070 Ti, clock 2392 MHz,
exclusive GPU lock, 11-29 15:10, adaptive stop), one training step (forward plus both gradients, quantizers included)
against the bf16 nn.Linear step on cuBLAS:

| shape | M = 2048 | M = 4096 |
|---|---|---|
| 4096 x 4096 | 0.91x | 1.10x |
| 11008 x 4096 | 1.01x | 1.17x |
| 4096 x 11008 | 1.08x | 1.28x |

The quantizers (two per row passes and two tensor passes per step, unfused) take what the FP8 MMA saves at
M = 2048; fusing them into the GEMM prologues is the next lever.

## Checkpoint breadth, quantization aware training and quantized latent attention (0.3, 12-01)

Closes the "Not done" lines above for GPTQ 2, 3 and 8 bit, bitsandbytes int8, HQQ, Marlin, exllama
(EXL2) and latent attention projections. Every importer keeps the checkpoint's numbers: `dequantize()`
equals the format's formula bit for bit, against packers written in the tests from the documented
layouts (not from the importer) and, where the producer runs on a CPU, against the producer itself.

| checkpoint | tensors per linear | Truestar format |
|---|---|---|
| GPTQ 2, 3, 4, 8 bit (`bits`), any group size, act order | `qweight`, `qzeros`, `scales`, `g_idx`: codes and zeros as a little endian bit stream (32 codes per `bits` int32 words; 3 bit codes straddle words) | `int4:gG:zp` for 2 to 4 bits with G 32, 64, 128 (per channel: g128 with the scale repeated), else `affineB:gG` |
| bitsandbytes LLM.int8 (`load_in_8bit`) | `weight` int8 [N, K], `SCB` float32 [N], `weight_format` | `affine8:g0:d127` (u = q + 128, zero 128, scale SCB; the value q SCB / 127) |
| HQQ (`W_q` with its meta fields) | 1, 2, 3, 4, 8 bit packings (`1bit_u8` .. `8bit_u8`, `3bit_32`), float16 or bfloat16 scale and float zero, axis 0 or 1 | `affineB:gG` (strided axis 0 groups and groups across rows: one scale and zero per weight, TS1895); integer zeros with 4 bits or fewer and a kernel group: `int4:gG:zp` |
| Marlin (`quant_method: marlin`, or `checkpoint_format: marlin`) | `B` int32 [K / 16, 2 N] (16 x 16 tiles, each 1024 value chunk in the mma fragment order), `s` float16 with its column order | `int4:g128` (symmetric, q + 8 stored) |
| EXL2 (exllama v2) | `q_weight`, `q_invperm`, `q_scale` (4 bit qs - 1), `q_scale_max`, `q_groups` (bits, first word row) | `affineB:gG` with the act order permutation; scale = float16 qs^2 (q_scale_max / 256), weight (q - 2^(bits - 1)) scale |

`affineB:gG[:dD]` (`formats.py`) holds unsigned B bit codes one per byte, a float32 scale and zero per
group (g0 one per channel) and an optional integer divisor: (u - z) s / D. Its CUDA kernel
(`quant/affine.py`) decodes each K tile in float32, rounds it to the activation dtype and multiplies on
the tensor cores; verdict (a) bounds each weight by (u + 3 u32) |w| (three float32 roundings and the
cast). Layers whose widths differ (EXL2 picks them per layer) are joined to one native format by
`ckpt.unify` (`affineB:gG`, B the widest, G the largest common group, every value unchanged).

Checked against the producers on a 16 core Linux server (CPU, `bitsandbytes` 0.50.2, `hqq` 0.2.8.post1, Marlin's own
`Layer.pack`): bitsandbytes int8 3 of 3 shapes (our float64 value equals CB SCB / 127, and its own
float32 dequantization is reproduced bit for bit from our leaves), HQQ 29 of 29 (bits 1 to 8, axis 0
and 1, groups inside and across rows: the codes, scales and zeros equal the producer's, and its own
float16 dequantization is reproduced bit for bit), Marlin 4 of 4 (grouped and per channel). Found:
HQQ's 1 bit packing drops rows when the group count is not a multiple of 8 (36 groups pack 32), and
its own `dequantize()` then fails; Truestar refuses such a file (TS464) instead of reading
past it. GPTQ 2, 3 and 8 bit and EXL2 are checked against packers written from the producers'
packing code (AutoGPTQ's 3 bit word recipe, exllamav2's `pack_columns` and `pack_rows_4`); their
producers need CUDA builds and did not run here.

Latent attention (DeepSeek V2/V3): `q_a_proj`, `q_b_proj` (or `q_proj`), `kv_a_proj_with_mqa`,
`kv_b_proj` and `o_proj` load as `QuantizedLinear`; the two latent norms stay float.

### Quantization aware training (`quant/qat.py`)

`qat.wrap(model, spec)` replaces each `nn.Linear` (default every one but `lm_head`) by a `QATLinear` with
the same parameters. Its forward multiplies by `w + ops.frozen(fq(w) - w)`: the value is the
fake quantized weight exactly (the difference is exact, Sterbenz) and the gradient is the float
weight's (straight through). fq is the format's own quantizer written in the program in float64:
amax scales rounded to the stored float32 or float16 by exact arithmetic (the reference interpreter
keeps float32 casts exact by design, so a cast would not round there), round half to even by exact
comparisons, FP8 by its exponent bins with saturation. FP8 formats also fake quantize the
activations per token by the W8A8 kernels' rule (amax / max correctly rounded to float32), so the
deployed model computes what was trained. Formats: `int8`, `int4:gG`, `int4:gG:zp`, `fp8_e4m3` and
`fp8_e5m2` per channel or per tensor (TS1896 otherwise). `qat.convert(model, p)` returns the
`QuantWeight` of each layer and checks it against the forward's weight bit for bit (TS1897);
`qat.deploy(model, p)` gives quantized layers (`quant_linear`) and their leaves.
`ops.frozen` (the IR op `frozen`) is new in the native ops for this.

Tests: tests/test_quant_breadth.py (formats, importers, refusals, native folders, the affine kernel
and its planted bugs, MLA folders, EXL2), tests/test_quant_qat.py (fake quant equals the format's
quantizer bit for bit on random and tie weights, the in program forward and gradient against a
torch reference in float64, training, convert, deploy, a planted converter error, bitwise replay,
the compiled step on CUDA).

## MXFP4, MXFP8 and NVFP4 checkpoints (0.3, 12-03)

The block scaled releases of the 0.3 window ship their experts in these formats (Ergo MXFP4 and MXFP8,
Kimi K3.1 MXFP4, Nemotron 3 Ultra and Muse Spark NVFP4). `ckpt.import_linears` reads them without
decoding: an FP4 weight keeps the file's bytes as the `mxfp4` / `nvfp4` QuantWeight (input 2i in the
low nibble, the layout of `tl.dot_scaled`), an MXFP8 weight becomes an `mx.MXTensor` on the file's
bytes and runs on `mx_kernels.MXLinear` (the MX kernel, MXFP8 activations, the float64 first call
check, TS460 on failure).

| producer | tensors | Truestar |
|---|---|---|
| transformers / gpt-oss (`quant_method: mxfp4`) | `<p>_blocks` uint8 [..., N, K/32, 16], `<p>_scales` UE8M0 uint8 [..., N, K/32] | `mxfp4` |
| Ergo (`quant_method: mxfp4`) | `<p>` uint8 [E, N, K/2], `<p>_scale` uint8 [E, N, K/32] | `mxfp4`, one per expert `<p>.<e>` |
| Ergo (`quant_method: mxfp8`, `weight_block_size` [1, 32]) | `<p>` float8_e4m3fn [E, N, K], `<p>_scale` uint8 [E, N, K/32] | MXFP8 E4M3 |
| compressed tensors `mxfp4-pack-quantized` (Kimi K3, K3.1) | `weight_packed` uint8 [N, K/2], `weight_scale` uint8 [N, K/32] | `mxfp4` |
| compressed tensors `mxfp8-quantized` | `weight` float8_e4m3fn [N, K], `weight_scale` uint8 [N, K/32] | MXFP8 E4M3 |
| ModelOpt NVFP4 (Nemotron, Muse Spark) | `weight` uint8 [N, K/2], `weight_scale` E4M3 [N, K/16], `weight_scale_2` float32 | `nvfp4` (tensor scale = `weight_scale_2`); `input_scale` unused, TS466 |
| compressed tensors `nvfp4-pack-quantized` | `weight_packed`, `weight_scale` E4M3, `weight_global_scale` g | `nvfp4` with tensor scale 1/g only when 1/g is exact in float32, else TS464 |

Refused with TS464: an MX scale byte 255 (NaN), MX scales not one per 32 inputs, an NVFP4 block scale
that is NaN or has its sign bit set (the kernel reads UE4M3), a tensor scale that is not finite, an FP4
weight with a zero point, MXFP8 NaN codes, `weight_block_size` other than [1, 32], MX blocks without a
`quant_method`. A compressed tensors MXFP4 linear (Kimi K3, K3.1) was refused with TS464 by the int4
pack-quantized reader (uint8 packed codes), now supported.

Proof (tests/test_quant_mx_ckpt.py):

* Producer fixtures (`scripts/quant_fixtures_block_scaled.py`, compressed-tensors 0.20.1 and ModelOpt
  0.48.0 on a seeded 128 x 256 weight): Truestar's dequantized values equal the producer's own
  dequantization bit for bit for compressed tensors MXFP4 and MXFP8. ModelOpt's float32 dequantization
  is reproduced bit for bit from Truestar's codes and scales by ModelOpt's own arithmetic, which rounds
  the block scale times the tensor scale to float32 first (1785 of 2048 products inexact in the
  fixture, so 3612 values differ from the exact NVFP4 value, all within two float32 roundings) and reads
  the E2M1 code 8 (negative zero) as +0. Truestar keeps the exact product and -0.
* Real files, read by HTTP range requests at pinned revisions (`scripts/fetch_lowbit_ckpt_slices.py`,
  about 9 MB kept, not committed; the tests skip without them): 256 rows of one expert from Ergo
  (MXFP4 up and down, MXFP8 up), gpt-oss-20b, Kimi K3.1 Pro and Nemotron 3 Ultra NVFP4. Truestar's
  values hash to the same sha256 as transformers 5.25.0 (gpt-oss, Ergo MXFP8), compressed-tensors 0.20.1
  (Kimi) and ModelOpt 0.48.0 (Nemotron, with its +0 for code 8; Nemotron's tensor scale has 3
  significant bits, so no block scale product rounds). Ergo has no producer dequantizer for MXFP4 in
  transformers (its card says to load the BF16 release); its BF16 release settles the layout instead:
  every MXFP4 and MXFP8 code of the slice is the round to nearest even of the BF16 weight over its block
  scale, and all 65536 block scales follow the `ceil` rule (2^ceil(log2(amax / max_elem))), not the OCP
  `floor` rule (27427 MXFP4 blocks differ from it); a nibble swap fails the same check.
* Kernels: every imported MXFP4 and NVFP4 weight (fixtures and real slices with K a multiple of 128)
  runs on the FP4 kernel with the float64 first call check, and every MXFP8 weight on `MXLinear`; a
  planted kernel bug (the next block's scale) raises TS460.

Out of scope: serving Ergo the way its reference does (MXFP4 weights with MXFP8 activations, W4A8,
vLLM's H200 path). This reader decodes and checks the files only; Truestar runs MXFP4 weights with MXFP4
activations (W4A4) or MXFP8 with MXFP8, and has no W4A8 kernel.

Not done:
gpt-oss's K = 2880 is not a multiple of 128, so its experts dequantize exactly but do not run on the FP4
kernel. compressed tensors NVFP4 with a general global scale (every real one) is refused, since its
value is a division a float32 tensor scale cannot hold; a divisor tensor scale would fix it. Muse Spark
NVFP4 is gated on the Hub and was not read; its ModelOpt tag says the same layout as Nemotron
(assumption). The compressed tensors MXFP8 fixture's scales follow none of the three MX scale rules
(185 of 1024 blocks differ from `floor`); the reader does not depend on the rule.

## Real Hub checkpoints as float weights (0.5, 12-09)

The native quantized model runs int4, int8, FP8, NF4 and affine linears. A public MXFP4, MXFP8 or NVFP4
folder was therefore refused with TS464 at load, even though `truestar.quant.ckpt` reads every one of
those layouts exactly. `models.from_pretrained(folder, dequantize=True)` now loads such a folder: each
quantized linear becomes a float weight equal to the checkpoint's codes times scales, computed in
float64 and then held in the model dtype ("f32" by default, "f64" keeps every value exact). Activation
and KV cache scales (`input_scale`, `input_global_scale`, `k_scale`, `v_scale`) are not used and are
listed in `lm.info.ignored`; finding TS467 says what was dequantized. Without `dequantize` nothing
changes.

compressed tensors NVFP4 divides by a float32 global scale g whose reciprocal is not a float32 (every
real checkpoint read so far). The kernel path still refuses it (TS464); the float path keeps the exact
product E2M1 times E4M3 and divides by g once in float64 (`ckpt.DividedNVFP4`, correctly rounded; the
tests compare each value with exact rational arithmetic).

Proof on synthetic folders (tests/test_quant_dequant_load.py): in float64 the logits of a dequantized
compressed tensors MXFP4, MXFP8, NVFP4 and ModelOpt NVFP4 folder are bitwise those of a plain float64
folder whose weights come from the independent decoders of tests/test_quant_mx_ckpt.py; a block scale
one step off changes them.

Proof on real files (`scripts/real_quant_hub_check.py`, one L40S box, torch 2.11.0, transformers
5.26.0, compressed-tensors 0.20.1; records in the research repo, reports/a5quant/). Each checkpoint is
pinned by revision. Tensors: every quantized linear through `import_linears` against an independent
float64 decoder written in the script (no value and no bit differs, signed zeros included). Model:
`from_pretrained` in float64 on the reference interpreter against a transformers model in float64
whose weights are the independent decoder's, 16 prompt positions; transformers keeps its attention
softmax and RoPE frequencies in float32 even in a float64 model, so the bar is 1e-5 relative (a layout
error gives about 1). Producer: transformers with compressed tensors' own decompression
(`run_compressed=False`). GPU: the compiled model on CUDA with the float64 checks on.

| checkpoint | load | linears, values | tensors | model rel. diff, argmax | producer rel. diff | GPU |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 | native int4:g128:zp | 168, 357.8M | equal | 1.25e-06, 16/16 | | f16 passes, 7.2e-03 |
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8 | native affine8:g128 | 168, 357.8M | equal | 1.79e-06, 16/16 | | f16 passes, 7.6e-03 |
| Qwen/Qwen2.5-0.5B-Instruct-AWQ | native int4:g128:zp | 168, 357.8M | equal | 1.19e-06, 16/16 | | f16 passes, 1.9e-02 |
| nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4 | dequantize, divided | 154, 968.9M | equal | 1.67e-07, 16/16 | 4.3e-03, 16/16 | f32 passes, 3.3e-06 |
| nm-testing/TinyLlama-1.1B-Chat-v1.0-NVFP4A16 | dequantize, divided | 154, 968.9M | equal | 1.67e-07, 16/16 | 4.3e-03, 16/16 | f32 passes, 3.3e-06 |
| nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4 | dequantize | 154, 968.9M | equal | 1.51e-07, 16/16 | 6.4e-07, 16/16 | f32 passes, 3.8e-06 |
| nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP8 | dequantize | 154, 968.9M | equal | 3.49e-07, 16/16 | 6.2e-07, 16/16 | f32 refused (below) |
| nm-testing/Qwen3-0.6B-MXFP8 | dequantize | 196, 440.4M | equal | 3.24e-07, 16/16 | 8.9e-07, 16/16 | f32 passes, 2.6e-06 |
| NVFP4/Qwen3-0.6B-FP4 (ModelOpt) | dequantize | 196, 440.4M | equal | 3.56e-07, 16/16 | | f32 passes, 2.7e-06 |
| mgoin/Qwen3-0.6B-MXFP8 (ModelOpt) | dequantize | 196, 440.4M | equal | 2.71e-07, 16/16 | | f32 passes, 2.6e-06 |

GPU column: relative difference of the compiled logits from the float64 reference model's. The NVFP4
producer difference (4.3e-03 with every argmax equal) is about one bfloat16 rounding; the likely cause
is compressed tensors rounding its scale over g to the model's bfloat16 while decompressing (assumption,
not checked in its code). The MXFP4 and MXFP8 producer values are powers of two times codes, exact in
bfloat16, and agree to 1e-6.

Not done: the TinyLlama MXFP8 model compiled in float32 on the L40S is refused by its float64 check
(ProgramMismatchError in a fused linear, residual add and cast region, relative error 1.56e-4 at one
element over its tolerance, whose value the record cuts off at "6.23e-0"; every op of the region
passes alone). Truestar refuses rather
than returns the numbers; the bound of that fused region needs a look by the verifier owner. MXFP8
folders and weights only FP4 folders run as float weights (W4A4 MXFP4 and NVFP4 folders load natively
since 12-16, next section). gpt-oss and other mixture of experts checkpoints were not run end to end here.

## Native MXFP4 and NVFP4 layers (wave 07, 12-16)

`models.from_pretrained(folder)` (no `dequantize`) loads a W4A4 FP4 folder as native quantized layers:
every block linear is a `QuantizedLinear` with spec `mxfp4` or `nvfp4` whose leaves are the file's own bytes
(`qdata` the packed E2M1 codes, `qscale` the UE8M0 or E4M3 scale bytes, and for NVFP4 the float32 tensor
scale in the `qzero` slot; layout table in `quant/native.py`). Its call is the IR op `quant_linear`:

* the float64 reference interpreter computes x quantized by the format's activation rule (MXFP4: E8M0
  block scales from each 32 input block's amax; NVFP4: a per call float32 tensor scale amax / (448 * 6)
  and E4M3 block scales of amax / 6 over it), times the exactly decoded weight;
* on CUDA the compiled program runs the FP4 kernel (`tl.dot_scaled`, verdict a on its first call per shape)
  for MXFP4 from sm_89 and NVFP4 from sm_100 (Triton cannot compile NVFP4's E4M3 scaled dot on sm_89 or
  sm_90); below that, or for an input dim that is not a multiple of 128, the float64 reference rounded once.
  The end to end check takes each W4A4 layer's float64 product of the activations quantized from the
  device's own input (`Runtime.quant_boundary`, as for W8A8).

Which folders: `mxfp4` and `nvfp4` are W4A4 formats, so the folder's config must declare 4 bit activations:
ModelOpt `quant_algo: NVFP4`, or compressed tensors config groups whose `input_activations` have
`num_bits: 4`. A weights only folder (NVFP4A16, gpt-oss MXFP4) keeps 16 bit activations in its own model,
which the W4A4 layer would change, so it stays TS464 and the message names `dequantize=True`. A
compressed tensors NVFP4 folder divides by its global scale (no float32 tensor scale holds that value) and
also stays on `dequantize=True`. Static `input_scale` tensors are not used (TS466; the kernel computes the
scales per call) and KV cache scales (ModelOpt `kv_cache_scheme: FP8`) are listed in `ignored` with TS466:
the native model keeps its KV cache in the activation dtype.

Tests (tests/test_quant_native_fp4.py): the activation rule equals an independent quantizer written from
the OCP MX and NVFP4 definitions bit for bit (zero rows, zero blocks, ties); one `quant_linear` in a native
function is that quantizer's activations times the independent decoder's weight, bit for bit in float64;
a loaded folder's leaves decode to the file's values; a block scale one step off changes the logits; a
weights only folder is TS464; KV cache scales are listed. CUDA (L40S, 12-16): the compiled bfloat16 model
passes its float64 program checks with MXFP4 on the kernel (every layer checked) and NVFP4 on the reference
path; a planted kernel bug (`block_scale_shift`) inside the loaded model is TS460. Its logits are 0.37
(MXFP4) and 0.29 (NVFP4) relative from the float64 W4A4 model's on the random 2 layer test model:
bfloat16 roundings upstream move 4 bit activation codes at midpoints, which is the format, not an error
(the program check holds each layer to the float64 product of what the device quantized).

Real W4A4 checkpoints (`scripts/real_quant_native_fp4.py`, one spot L40S, torch 2.15.0, 12-16, revisions as in
the table above; dev numbers, 16 prompt positions):

| checkpoint | load | linears equal to `dequantize=True` | W4A4 vs weights only (f64) | GPU (bf16 compiled) | GPU vs f64 W4A4, argmax |
|---|---|---|---|---|---|
| nm-testing/TinyLlama-1.1B-Chat-v1.0-MXFP4 | native mxfp4 | 154 of 154, bit for bit | 0.286 | passes, 154 layers on the FP4 kernel, each checked | 0.262, 12/16 |
| NVFP4/Qwen3-0.6B-FP4 (ModelOpt) | native nvfp4, TS466 (input scales), 56 KV cache scales listed | 196 of 196, bit for bit | 0.290 | passes, float64 reference rounded once (sm_89) | 0.333, 13/16 |

The W4A4 model is about 0.29 relative from the same weights with 16 bit activations: that is what 4 bit
activations cost these models, and the reason a weights only folder is not loaded this way. Not done: decode
speed. Greedy B = 1 decode ran 3.2 (MXFP4) and 2.0 (NVFP4 on the reference path) tokens per second here,
untuned; the FP4 activation quantizer and kernel are not fused into the decode step.

## GPTQ decode tokens per second on real folders (wave 07, 12-16, dev)

`scripts/bench_quant_decode.py` on one spot L40S (us-west-2, SM clock locked 1500 MHz, torch 2.15.0, transformers
5.25.1), float16, prompt 128 random ids (seed 1202), 64 greedy steps, 3 reps x 2 rounds, medians. Sides: Truestar's
native quantized model compiled (int4:g128:zp on its W4 kernel, float64 checks on), transformers on the exact
dequantization (dense float16, eager cache) and the same with a static cache compiled by transformers' own generate
(reduce-overhead). gptqmodel and exllamav2 did not run (no build for torch 2.15 on this image), so every verdict is
provisional. Dev numbers, not the v2 ranking.

| folder | B | Truestar tok/s | hf_static | hf_dequant | verdict | Truestar prefill / peak |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 | 1 | 325 | 263 | 51 | 1.24x, provisional WIN | 175 ms / 4331 MiB (hf_static 25 ms / 1051 MiB) |
| same | 8 | refused | 1871 (7/8 rows greedy equal) | 394 (7/8) | not measured | ProgramMismatchError in the decode attention region (below) |
| Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4 | 1 | 196 | 139 | 44 | 1.41x, provisional WIN | 214 ms / 5871 MiB (hf_static 29 ms / 3051 MiB) |
| same | 8 | 1372 | 967 (7/8) | 333 (the reference) | invalid by rule (7/8 rows) | 258 ms / 12912 MiB |

Correctness: the 0.5B rows are compared with transformers in float64 on the exact dequantization (every B = 1 side
matches it); the 1.5B model is over the float64 memory cap, so its reference is the dense float16 side, and at B = 8
one row's greedy sequence leaves it at step 2 for Truestar and for hf_static alike (two float16 programs, a near tie;
the bench counts the row invalid either way). Decode is faster at B = 1; prefill is 7x slower and peak memory 2x to 4x
higher (the first call float64 checks and the unfused prefill), which this table does not hide.

Found on these runs: the region kernel bound of each quant_linear was skipped with TS1655 when the region reference ran
on the GPU (fixed 12-16, tests/test_quant_native.py). Two refusals are open (the result was not used in either):

- 0.5B, B = 8, a 128 token prompt step into a cache of 133 positions (the bench's 4 step warm run): the fused rotary plus
  attention kernel of the decode program misses its float64 bound (relative 0.00927 against 0.00353 at one element,
  31513 of 917504 over), the same every time, with the compile cache off and with each `TRUESTAR_FUSE_SKIP` part
  skipped in turn. B = 1 and 2 at 133 positions and B = 8 at 193 positions pass. Repro:
  `tools/aws_kit2/v07judgedcov/jobs/g11_b8_narrow.sh` (research repo).
- 0.5B in bfloat16, B = 1 and 8: end to end relative 0.574 over the 0.1 bar while every region matches (largest region
  0.0317); the plain bfloat16 Qwen2.5 0.5B passes at both batches.
