# Vendor migration audit: `truestar migrate-check`

Written 2026-11-30.

Moving a model from NVIDIA (CUDA) to AMD (ROCm), or back, changes its numbers: different math
libraries, reduction trees, tensor core rounding, denormal handling. `truestar migrate-check` says
which module changes first, by how many ULP, and whether the change is benign (both vendors inside
the float64 derived bound: two valid roundings) or a defect (one vendor outside it). It then shows
the same model compiled by Truestar in the cross vendor mode, where the expected answer is no change.

```
# on the source machine (NVIDIA):
truestar migrate-check record model.py -o nvidia.tsmig
# copy nvidia.tsmig (and model.py) to the target (AMD), then:
truestar migrate-check compare nvidia.tsmig
```

`model.py` is the `truestar check` contract (`get_model()`, `get_inputs()`). Weights and inputs
must be the same tensors on both machines: seed them, or use portable draws
(`truestar.fingerprint.models.portable_init`, `portable_normal`), which give the same bits on every
platform. `compare` refuses with `not_comparable` when the weight or input hashes differ.

## What it does

`record` writes a directory: `eager.tsrec` (a [`truestar record`](RECORD_DIFF.md) recording of the
model in eager PyTorch, every module call with its inputs and outputs), `truestar_out.pt` (the
outputs of the model compiled with `compile_program(..., same_bits=True)` on a GPU,
`deterministic=True` on a CPU) and `meta.json` (hashes, versions, GPU name).

`compare`, on the target:

1. Eager PyTorch, whole model: the outputs against the recorded ones, bit for bit, with ULP.
2. Eager PyTorch, module by module: every module is replayed alone with its recorded inputs
   (`truestar diff --replay`), so each module's own change is measured and inherited changes are
   not blamed. The first module in execution order whose own output changed is named with its ULP
   distance. When it is a leaf module, both vendors' outputs are judged by
   [`truestar.assert_derived_close`](TOLERANCE.md), the per element bound derived from float64 on the same
   inputs: inside on both sides is `benign`, outside on the target only is `defect on target`
   (and the other way round), outside on both is `both outside`. The worst op inside the blamed
   module is named too.
3. Truestar compiled: the same program on the target, compared bit for bit with the source.

Status: `ok` only when every module that changes on its own is a leaf judged benign (at most
32 of them, MAX_JUDGED) and Truestar's bits match; `divergent` on a defect or different Truestar
bits; `cannot_judge` when a changed leaf has no derivable bound, a changed module has children,
more leaves changed than the cap, or the Truestar program fails on the target (the reasons are
listed). Exit 0 only for `ok`. `--format agent` and the MCP tool `migrate_check` give the JSON.

Which code runs. `compare` executes the model file. The path a recording stores is used only when
it is relative, has no `..`, resolves inside the recording's parent folder and its sha256 equals
the recorded one; otherwise pass `--model`. The MCP tool never uses the stored path: it needs
`model_path` inside a `root` the caller names.

## Measured

Planted changes on a CPU (tests/test_edge_tools.py), in the target's float32 kernel only: a linear
layer that accumulates in float64 and rounds once (other bits, a valid rounding) is `benign`, with
source and target inside the bound; one that scales by 1 + 2^-8 is `defect on target`; a benign
first change followed by a defect in a later leaf is `divergent` with that leaf named. A leaf whose
bound cannot be derived, a cap of 0 and a Truestar error on the target each give `cannot_judge`.

Real vendors, 2026-11-30, commit b93f9ea6: `examples/migrate/encoder.py` (the day one two layer
causal transformer, portable weights and inputs, batch 8 x 64 x 32) recorded on the RTX 5060 Laptop
(torch 2.11.0+cu128) and compared on the Radeon 780M (torch 2.15.0+rocm10.2.0), the same laptop:

| dtype | eager outputs that differ | max ULP | max abs | modules that change on their own | first one | leaf verdicts | Truestar `same_bits` |
|---|---|---|---|---|---|---|---|
| float32 | 7313 of 8192 | 11008 | 7.2e-07 | 8 of 18 | blocks.0.n1 (LayerNorm), 4167 ULP | 8 benign | same bits |
| float16 | 5907 of 8192 | 3698 | 2.0e-03 | 15 of 18 | inp (Linear), 140 ULP | 15 benign | same bits |
| bfloat16 | 4977 of 8192 | 29950 | 9.8e-03 | 11 of 18 | inp (Linear), 1 ULP | 11 benign | same bits |

So on this pair every change eager PyTorch shows is a valid rounding on both vendors (no defect),
and the same model compiled by Truestar gives the same bits on both. Large ULP counts sit on
elements near zero (a ULP is relative to the element). The reverse direction (record on the 780M,
compare on the 5060, first version of the tool that judged the first leaf only) gave the same first
modules and verdicts. Raw: [data/edge/](data/edge/migrate_rtx5060_to_radeon780m_float32.json)
(`migrate_rtx5060_to_radeon780m_{float32,float16,bfloat16}.json`).

Data center source, 2026-12-16, commit d8ce4bbb6: the same model recorded on an AMD Instinct MI300X
(torch 2.15.0+rocm10.2.0, 2026-12-07) and compared on NVIDIA (torch 2.15.0+cu132), `MIGRATE_DTYPE`
set per row:

| dtype | target | eager outputs that differ | max ULP | max abs | modules that change on their own | first one | leaf verdicts | Truestar `same_bits` |
|---|---|---|---|---|---|---|---|---|
| float32 | L40S | 7242 of 8192 | 11008 | 7.2e-07 | 15 of 18 | inp (Linear), 12288 ULP | 15 benign | same bits |
| float16 | L40S | 3306 of 8192 | 2240 | 9.8e-04 | 13 of 18 | inp (Linear), 1 ULP | 13 benign | same bits |
| bfloat16 | L40S | 848 of 8192 | 29654 | 7.8e-03 | 7 of 18 | blocks.0.n1 (LayerNorm), 1 ULP | 7 benign | same bits |
| float32 | A10G | 7080 of 8192 | 7168 | 6.0e-07 | 14 of 18 | blocks.0.n1 (LayerNorm), 4167 ULP | 14 benign | same bits |

Every eager change from the MI300X to either NVIDIA part is a valid rounding on both sides, and the
Truestar compiled model gives the same bits on the MI300X, the L40S and the A10G. Raw:
[data/owed07/](data/owed07/migrate_mi300x_to_l40s_float32.json)
(`migrate_mi300x_to_l40s_{float32,float16,bfloat16}.json`, `migrate_mi300x_to_a10g_float32.json`).

## Limits

* The bound verdict covers leaf modules (one module, one call); a change first seen in a module with
  children is reported by its class from `truestar diff` (identical, noise, precision, divergent).
* Truestar's same bits across vendors are measured on the cases of
  [CROSS_VENDOR.md](CROSS_VENDOR.md); a program with an op outside them may differ, and `compare`
  then reports the ULP gap instead of assuming.
* H100 is not measured here yet; the MI300X is measured as a source only (above).
