# Reference arithmetic profiles: checkpoints that need the arithmetic they were trained in

Author: Sharven Rane. 2026-12-05.

Some checkpoints only work in the arithmetic they were trained with. Evo 2 (arXiv 2610.39415) was
trained on H100 FP8 hardware, whose fp8 matrix unit keeps only 13 fraction bits when it sums a group
of products (docs/TENSOR_CORE_MODELS.md, section 3). The paper reports an AUROC of 0.434 without that
truncating accumulation and 0.869 with one projection emulating it. Nothing in the checkpoint said
so, and no loader could have refused.

A Truestar checkpoint can now say it. A reference arithmetic profile names, per layer or per layer
class, the matrix unit model the layer's accumulation followed: input format, group size (the block
of products summed at once), fraction bits of the alignment grid, truncation or rounding, exponent
floor, input scaling and schedule. It is stored as JSON in the safetensors `__metadata__` beside the
weights. At load Truestar either runs each declared layer with an exact software emulation of the
declared model, or refuses with a named code. It never runs a declared layer in its normal
arithmetic. A checkpoint without a profile loads exactly as before: no bit changes.

Code: `src/truestar/arithprofile.py`, the load hooks in `src/truestar/interop/safetensors.py`
(`save_weights`, `load_weights`), `src/truestar/nn/params_io.py` and `src/truestar/models/loader.py`.
Tests: `tests/test_arithprofile.py`.

## 1. Use

```python
import os
import tempfile

import torch
from torch import nn
from truestar.arithprofile import AccumModel, ArithProfile
from truestar.interop.safetensors import load_weights, save_weights

net = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 2)).eval()
profile = ArithProfile(layers={"0": AccumModel.of("sm120", "fp16")})   # layer "0" followed this unit
path = os.path.join(tempfile.mkdtemp(), "model.safetensors")
save_weights(path, net.state_dict(), arith_profile=profile)

fresh = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 2)).eval()
out = load_weights(path, fresh)               # layer "0" now runs the sm120 fp16 unit model on the CPU
print(out.arith_profile.to_dict())            # {'layers': {'0': 'sm120:fp16'}, ..., 'codes': ['TS1107'], ...}
with torch.no_grad():
    y = fresh(torch.randn(4, 64))
```

`ArithProfile(classes={"Linear": ...})` declares every `torch.nn.Linear` of the module at once; a
layer named in `layers` takes its own declaration over the class one. `truestar.arithprofile.apply`
does the same on a module without a file. `unit_status(gen, fmt)` says how far a unit is trusted.

## 2. The schema (version 1)

The metadata key `truestar.arith_profile` holds:

```json
{"schema": "truestar.arith_profile", "version": 1,
 "targets": [{"layer": "0", "model": {"unit": "sm120:fp16", "inputs": "fp16", "accumulator": "fp32",
              "group": 16, "frac_bits": 25, "align_cut": "truncate", "final": "truncate",
              "exponent_floor": -133, "input_scale": "none",
              "schedule": "k_order_chain_from_zero", "bias": "fp32_nearest_even_after"}}]}
```

| field | meaning |
|---|---|
| `unit` | the encoded unit, `generation:format`, a generation of `devsim/tensorcore.py` |
| `inputs` | the format both operands are rounded to, nearest even |
| `accumulator` | `fp32` |
| `group` | products summed in one fused step (the block size) |
| `frac_bits` | fraction bits of the alignment grid below the group's largest exponent |
| `align_cut` | bits below the grid: `truncate` (toward zero) or `floor` (two's complement) |
| `final` | the group's sum into the accumulator: `truncate` or `nearest_even` |
| `exponent_floor` | the lowest alignment exponent, or null |
| `input_scale` | `none`, or `pow2_per_tensor` for fp8 (each operand scaled by a power of two so its largest magnitude fits, undone exactly on the output) |
| `schedule` | `k_order_chain_from_zero`: groups in K order, each group's rounded result the next one's c |
| `bias` | `fp32_nearest_even_after`: the bias added after the product, rounded once |

A reader refuses (TS1104) a document of another schema or version, a target or model with a field it
does not know or without one it needs, a layer declared twice, and a model whose parameters differ in
any field from the encoded unit it names. An unknown field is never ignored, because it could change
the arithmetic. Every parameter is written, so a file says what it means without the reader's table,
and the reader checks the file against its table instead of trusting the name. Shards of a sharded
checkpoint that declare different profiles are TS1104; a profile in any shard or the index holds for
the checkpoint.

## 3. What "honoured" means

A declared layer is honoured when every output element equals, bit for bit, what the declared unit
model of docs/TENSOR_CORE_MODELS.md computes for that layer: inputs and weights rounded to the input
format (fp8 after the per tensor power of two scale), `unit_matmul` with the groups chained in K order
from zero, the bias added in fp32 with round to nearest even. These are the bits the matching `sim:`
profile gives for the layer's addmm. The output is in the input's dtype: exactly the fp32 values for
float32 and float64 inputs, rounded once from fp32 for float16 and bfloat16.

Honoured is a statement about the model, not about a GPU. It says the layer follows the declared
model exactly. How well that model matches a device is the unit's status, below.

| status | units | at load |
|---|---|---|
| validated (Truestar compared it bit for bit with a device) | `sm120:fp16`, `sm120:bf16`, `sm120:tf32`, `sm120:e4m3`, `sm120:e5m2`, `ada:fp16`, `ada:bf16`, `ada:tf32` | emulated, TS1107 |
| published (a paper measured it, Truestar never ran it) | `v100`, `a100`, `h100` and `b200` units, including `h100:e4m3` | TS1105; with `allow_published_model=True` emulated, TS1107 and TS1094 |
| hypothesis (a rule read off a figure) | `h100-mma:e4m3`, `h100-mma:e5m2` | TS1105, no option |
| contradicted (a Truestar measurement disagreed) | `ada:e4m3`, `ada:e5m2` (section 4.5 of TENSOR_CORE_MODELS.md) | TS1105, no option |

The H100 fp8 unit (32 products, 13 fraction bits, truncation), the unit of the Evo 2 case, is
published, not validated: no Truestar run has compared it with an H100. Loading a checkpoint that
declares it needs `allow_published_model=True`, and the report then carries TS1094.
`tests/test_arithprofile.py::test_gpu_h100_fp8_fast_accumulation_against_the_published_model` is the
H100 run that would validate it (OWED_GPU.md).

Only the CPU honours a profile. A GPU's own matmul is not shown to follow the declared unit under its
library's schedule (cuBLAS splits K and changes instruction shape by size, TS1097), so a module on
another device is refused with TS1106, even on the GPU the unit was measured on.

## 4. Refusals

| code | when |
|---|---|
| TS1104 | malformed profile, unknown version, unknown unit, parameters that differ from the encoded unit, a declared layer that is missing, the root module, or anything but a plain `torch.nn.Linear` (a subclass with its own forward is refused), a class other than `Linear`, shards that disagree |
| TS1105 | the declared unit is published (without the opt in), a hypothesis or contradicted |
| TS1106 | a device other than the CPU (checked from the headers before any tensor is read), a forward under `torch.compile`, `torch.export`, `make_fx`, `torch.jit.trace`, fake or meta tensors, a backward pass through an emulated layer, `load_weights` into a native function or IR program, `truestar.nn.load_params` and `truestar.models.from_pretrained` (their layers compile to Truestar kernels, which cannot emulate the unit) |
| TS1107 | info: the named layers run with the emulation |

Every refusal happens before anything is loaded or replaced: the module keeps its weights and its
layers.

## 5. Cost and limits

* Speed: the emulation is integer numpy (`unit_matmul`); `docs/TENSOR_CORE_MODELS.md` measured
  256 x 256 x 256 in fp16 at about 0.3 s. It is meant for the layers that need it, not a whole model.
* Forward only, eager only, CPU only. A backward pass is refused (the unit models are forward only).
* Only `torch.nn.Linear` layers. Convolutions and attention cannot be declared.
* Only encoded units with their exact parameters. A model Truestar does not encode (another
  fraction width, block scaled formats, a library's split K or fp32 promotion interval) is TS1104,
  never approximated by the nearest one.
* fp8 scaling is one power of two per tensor. A checkpoint trained with its own per tensor or per
  block scales cannot declare them in version 1.
* Raw tensor readers (`truestar.interop.safetensors.load_file`, `truestar.interop.safeload.load_tensors`)
  return tensors and build no layers; they do not apply a profile. `step.load` and
  `lora.load_adapters` do not read one.
