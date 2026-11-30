# Compatibility

Which versions of Truestar's dependencies were tested, what is supported, and what is not and why.
Measured on 2026-11-24/25 with `.github/workflows/compat-matrix.yml` (CPU) and `scripts/modal_gpu.py`
(CUDA, an NVIDIA L4 on Modal). Versions and their Python wheels come from PyPI metadata on that
date.

## Summary

| package | supported | tested | not supported |
|---|---|---|---|
| Python | 3.10 to 3.13 | 3.10, 3.11, 3.12, 3.13 | |
| torch | 2.8 to 2.15 (`torch>=2.8,<2.16` in pyproject) | 2.1.2, 2.5.1, 2.6.0, 2.7.1, 2.8.0, 2.9.1, 2.10.0, 2.11.0, 2.15.0 | below 2.8 (see below); 2.16 and later until the suite passes there |
| numpy | 1.26 to 2.5 | 1.26.4, 2.2.6, 2.4.6, 2.5.5 | 1.22 to 1.25 are declared but untested |
| transformers (optional) | 4.48 to 5.24, with the per family gaps below | 4.48.3, 4.57.6, 5.0.0, 5.24.1 | |
| numba (`cpu-kernels` extra) | 0.60 to 0.68 | 0.60.0, 0.61.2, 0.64.0, 0.67.0, 0.68.1 | |
| onnx / onnxruntime (optional) | onnx 1.19 to 1.23, onnxruntime 1.23 to 1.32 | (1.19.1, 1.23.2) and (1.23.2, 1.32.0) | onnx 1.15 to 1.18 and onnxruntime 1.17 to 1.22 are declared but untested |
| mcp (`mcp` extra) | 1.10 and later (`mcp>=1.10` in pyproject) | 1.10.1, 1.30.0 | 2.x server API served (on_list_tools/on_call_tool handlers), checked against a stand in Server class, no 2.x release in the matrix yet |
| triton (GPU) | 3.6 (torch 2.11) | 3.6.0 | see the GPU section |

pyproject.toml declares `torch>=2.8,<2.16`: 2.8 is the oldest torch the CPU matrix passes on
(below), 2.15 the newest the full suite passes on. Python is `>=3.10` with classifiers 3.10 to 3.13.

## How the CPU matrix is built

`scripts/compat_matrix.py` lists every factor at a few levels: Python 3.10 to 3.13; torch 2.8.0
(the oldest that passes), 2.11.0 and 2.15.0; numpy oldest (1.26.4) and newest for that
Python; transformers 4.48.3, 4.57.6, 5.0.0 and 5.24.1; numba oldest and newest that admit that
numpy; onnx/onnxruntime newest and one year older; mcp at the declared floor and the newest 1.x.
It drops rows pip cannot install:

* torch 2.15, transformers 5.21+ and onnxruntime 1.24+ need Python 3.11 or later;
* numpy 1.26 has no Python 3.13 wheel; numpy 2.3 needs 3.11, numpy 2.5 needs 3.12;
* each numba declares a numpy ceiling (0.60: <2.1, 0.61.2: <2.3, 0.64: <2.5, 0.67: <2.6).

It then picks rows greedily until every pair of levels that an installable row holds appears in
some chosen row: 17 Linux rows cover all 148 installable pairs (`--check` verifies it). Added to
those: torch floor probes below the declared bound (2.1.2 and 2.5.1 on the oldest row, 2.7.1 on the
newest Python 3.12 row; the wheel is installed there without its requirements, since pip would
refuse it, and the jobs may fail without failing the run), and the oldest and newest rows on
Windows and macOS. 24 jobs in all.

Each job builds the wheel, installs it into a fresh venv with exactly those versions (a constraints
file keeps pip from moving torch), checks the installed versions against the row, and runs the
CPU tests from a copy of `tests/` outside the checkout, so they import the installed wheel:
`test_codes_unique`, `test_optional_deps`, `test_check`, `test_agent` (MCP on both transports),
`test_hf_models`, `test_conform`, `test_intref`, `test_kernel`, `test_custom_grad` and the vmap
import test.

## Results

The last full run of the workflow (2026-11-25), before the torch levels moved from 2.5.1 to 2.8.0
and before the torch 2.15 fix was merged; the torch 2.15.0 rows fail on the dynamo `__wrapped__`
error described below, which is now fixed. Counts are tests per job:

| os | python | torch | numpy | transformers | numba | onnxruntime | mcp | passed | failed | skipped |
|---|---|---|---|---|---|---|---|---|---|---|
| ubuntu | 3.10 | 2.5.1 | 1.26.4 | 4.48.3 | 0.60.0 | 1.23.2 | 1.10.1 | 201 | 22 | 67 |
| ubuntu | 3.13 | 2.15.0 | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 135 | 162 | 85 |
| ubuntu | 3.11 | 2.11.0 | 1.26.4 | 4.57.6 | 0.60.0 | 1.32.0 | 1.30.0 | 283 | 0 | 82 |
| ubuntu | 3.12 | 2.11.0 | 2.5.5 | 5.0.0 | 0.68.1 | 1.23.2 | 1.10.1 | 284 | 0 | 82 |
| ubuntu | 3.10 | 2.5.1 | 2.2.6 | 4.57.6 | 0.68.1 | 1.23.2 | 1.30.0 | 84 | 208 | 73 |
| ubuntu | 3.11 | 2.15.0 | 1.26.4 | 5.24.1 | 0.60.0 | 1.23.2 | 1.10.1 | 129 | 162 | 85 |
| ubuntu | 3.12 | 2.5.1 | 1.26.4 | 5.0.0 | 0.60.0 | 1.32.0 | 1.30.0 | 183 | 106 | 83 |
| ubuntu | 3.13 | 2.11.0 | 2.5.5 | 4.48.3 | 0.67.0 | 1.32.0 | 1.10.1 | 224 | 0 | 66 |
| ubuntu | 3.11 | 2.5.1 | 1.26.4 | 4.48.3 | 0.68.1 | 1.23.2 | 1.30.0 | 207 | 22 | 67 |
| ubuntu | 3.12 | 2.15.0 | 1.26.4 | 4.57.6 | 0.60.0 | 1.23.2 | 1.10.1 | 129 | 147 | 83 |
| ubuntu | 3.11 | 2.15.0 | 2.4.6 | 5.0.0 | 0.64.0 | 1.23.2 | 1.10.1 | 129 | 154 | 83 |
| ubuntu | 3.13 | 2.5.1 | 2.5.5 | 4.57.6 | 0.67.0 | 1.23.2 | 1.10.1 | 157 | 119 | 83 |
| ubuntu | 3.10 | 2.11.0 | 1.26.4 | 5.0.0 | 0.60.0 | 1.23.2 | 1.10.1 | 284 | 0 | 82 |
| ubuntu | 3.12 | 2.5.1 | 1.26.4 | 5.24.1 | 0.60.0 | 1.23.2 | 1.10.1 | 149 | 142 | 85 |
| ubuntu | 3.12 | 2.15.0 | 1.26.4 | 4.48.3 | 0.60.0 | 1.23.2 | 1.10.1 | 131 | 92 | 67 |
| ubuntu | 3.11 | 2.11.0 | 1.26.4 | 5.24.1 | 0.60.0 | 1.23.2 | 1.10.1 | 292 | 0 | 84 |
| ubuntu | 3.13 | 2.5.1 | 2.5.5 | 5.0.0 | 0.67.0 | 1.23.2 | 1.10.1 | 158 | 125 | 83 |
| ubuntu | 3.12 | 2.6.0 (probe) | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 170 | 127 | 85 |
| ubuntu | 3.12 | 2.7.1 (probe) | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 254 | 43 | 85 |
| ubuntu | 3.12 | 2.8.0 (probe) | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 297 | 0 | 85 |
| ubuntu | 3.12 | 2.9.1 (probe) | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 298 | 0 | 84 |
| ubuntu | 3.12 | 2.10.0 (probe) | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 298 | 0 | 84 |
| windows | 3.10 | 2.5.1 | 1.26.4 | 4.48.3 | 0.60.0 | 1.23.2 | 1.10.1 | 192 | 31 | 67 |
| windows | 3.13 | 2.15.0 | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 135 | 162 | 85 |
| macos | 3.10 | 2.5.1 | 1.26.4 | 4.48.3 | 0.60.0 | 1.23.2 | 1.10.1 | 201 | 22 | 67 |
| macos | 3.13 | 2.15.0 | 2.5.5 | 5.24.1 | 0.68.1 | 1.32.0 | 1.30.0 | 135 | 162 | 85 |

After the merge (2026-11-27), on Modal with the merged branch: torch 2.15.0 passes
`test_no_torch_import`, `test_check`, `test_agent` and `test_ir`; torch 2.8.0 passes those and
`test_custom_grad` (the AGENT_INTERFACE.md check needs `docs/`, which the Modal upload leaves out).

## What is not supported, and why

**torch below 2.8.** Measured on the newest row (Python 3.12, numpy 2.5.5, transformers 5.24.1):

* 2.1.2: `import truestar` fails (`torch.nn.RMSNorm` arrived in 2.4).
* 2.5.1: 23 to 212 failures per row: torch.export cannot keep the batch dim symbolic for most
  HF models, the tied weight gradient check differs, `torch._C._storage_Use_Count` is missing
  (custom op compiled paths), and on Python 3.13 torch.compile is unavailable
  ("Python 3.13+ not yet supported for torch.compile").
* 2.6.0: 128 failures, dynamo cannot trace transformers 5.24's code
  (`co_varnames __contains__`, `_replace_old_cache_name`).
* 2.7.1: 45 failures, the symbolic batch export refusal on 35 models, `_storage_Use_Count`.
* 2.8.0, 2.9.1, 2.10.0: clean apart from the CPU dependent ONNX Runtime case below.

**torch 2.15.0 (fixed).** Every 2.15.0 row of the run above failed with `AttributeError:
'function' object has no attribute '__wrapped__'` inside torch/_dynamo/variables/torch.py. That is
fixed in the merged branch; 2.15.0 is supported and is the newest level of the matrix.

**transformers, per family.** `truestar.testing_hf.VERSION_GAPS_2026` holds families whose
modelling code does not import in a range of releases (ranges read from each release's source):

| family | releases | why |
|---|---|---|
| smolvlm_vision | 4.x to 5.22 | 4.x loops over the batch in Python (fixes the batch size); 5.0 to 5.22 gather `pos_ids[mask]` with a boolean mask (data dependent shape). 5.23 uses `torch.where` and imports. Truestar refuses both with its documented messages. |
| gemma3n | 4.x | torch.export itself fails (a fake tensor left in the exported program's constants). |
| gemma2 export | before 5.15 | the embedding scale is a float32 constant, 2.1e-9 from the float64 model, and the 1e-9 export bar refuses the artifact (correct). 5.15 keeps it in a buffer. |

Families supported from a later release (`truestar.testing_hf.FAMILY_FLOOR_2026`; measured on
transformers 4.57.6 and 5.0.0 failing and 5.24.1 passing, the boundaries in between not bisected):

| family | supported from | before that |
|---|---|---|
| gpt_oss | 5.0 | 4.x routes experts through a GptOssTopKRouter layout outside the MoE coverage (refused, TS940) |
| qwen3_next | 5.24 | 4.x MoE block layout refused (TS940); 5.0 branches on cache_position values, which torch.export cannot trace |
| siglip2_vision | 5.24 | the per image position embeddings run a slice_scatter that falls back to the float64 CPU reference |

transformers 4.53 to 4.57 build every causal mask with `torch.vmap`; Truestar now applies the vmap
on import (it refused all 25 HF families on 4.57.6 before).

**torch 2.8 with transformers 4.53 to 4.57.** torch 2.8's torch.export cannot export those
releases' vmap masks (`AssertionError: Current active mode ... not registered`, inside the vmap, 23
HF families per row). Truestar cannot work around a failure inside torch.export; `import_module` and
`export` now name the cause and the versions that work instead of passing the bare assertion on.
torch 2.11 exports them, and torch 2.8 exports transformers 4.48 and 5.x. Truestar's own
broadcast form of those masks imports on torch 2.8 too (`test_broadcast_masks_match_the_vmap_masks`;
its eager vmap reference cannot index with batched indices on 2.8, so there the test computes the
reference one index tuple at a time).

**ONNX Runtime QLinearConv on x86 without VNNI.** On GitHub's AMD EPYC 7763 runners (AVX2, no
VNNI) ORT's QLinearConv matches none of the conventions Truestar models, on every ORT and numpy
tried; on the AVX512 VNNI runners (Intel Xeon 8370C, 8573C, 6975P, AMD EPYC 9V45, 9V74) and on ARM
it matches `onnx_qlinear` bit for bit. Truestar reports TS541 there, which the test checks.

## GPU (CUDA kernels on an NVIDIA L4)

`scripts/modal_gpu.py` on one NVIDIA L4, CUDA kernel tests (`test_kernel`, `test_kernel_gpu_verify`,
`test_kernel_verify_elements`, `test_kernelcheck`, `test_kernel_magnitude`, `test_conv_kernels`):

| torch | CUDA build | triton | result |
|---|---|---|---|
| 2.11.0 | cu126 | 3.6.0 (bundled) | 316 passed, 2 skipped, 1 failed: the kernel CLI test, which could not read `examples/` (the Modal mount before the helper copied it); passes in every later run |
| 2.11.0 | cu130 | 3.6.0 (bundled) | 317 passed, 2 skipped |
| 2.11.0 | cu128 | 3.9.0 (replaced) | 317 passed, 2 skipped |
| 2.15.0 | cu132 | 3.9.0 (bundled) | 317 passed, 2 skipped |

So the kernel layer runs on both triton releases and on CUDA 12.6 to 13.2 builds. The torch 2.15
dynamo bug does not reach these tests (they do not go through torch.compile).

## Rerun

    git push origin HEAD:refs/heads/compat/<name>          # runs compat-matrix.yml
    python scripts/compat_matrix.py                         # the rows as a table
    python scripts/modal_gpu.py <worktree> --gpu L4 --torch 2.11.0 --cuda cu130 -- tests/test_kernel.py
