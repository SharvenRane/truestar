"""The one fair benchmark spec for every Truestar performance claim (docs/BENCHMARKING.md).

Three jobs:

* ``environment()``: what a reader needs to rerun a row, captured by the process that measured it
  (git commit and dirty state, Python, torch, Triton, CUDA, cuDNN, driver, GPU, SM count, sampled
  SM and memory clocks, power, temperature, utilization, other Python processes on the GPU, the
  precision flags, cudnn.benchmark, deterministic mode, and every TRUESTAR_ switch that is set).
  ``truestar_bench_stop.Row.result()`` attaches it to every adaptive row, and ``stamp(doc)``
  attaches it to any other result document, so a gate script cannot write a row without it.
* ``GATE``: for every script of the gate's bench pass, the kind of workload and how it covers each
  baseline the spec requires for that kind (the side or tool name that runs it), or the stated
  reason it does not. ``tests/test_benchspec.py`` checks this table against the scripts' sources.
* ``validate(doc)`` and the command line: a result file is QUOTABLE only when it carries the
  environment, raw samples (or per row medians with their count) of at least MIN_ROUNDS rounds in
  every row, pinned precision flags, an idle
  GPU, a locked clock that the samples confirm, and the default verification mode; otherwise it is
  PROVISIONAL and the reasons are listed. ``--publish`` copies the raw files with that verdict into
  ``results/bench/<label>/`` (the published raw rows) and writes an index.

Usage::

    PYTHONPATH=src python scripts/benchspec.py --env                       # print the environment
    PYTHONPATH=src python scripts/benchspec.py --check out/*.json          # exit 1 if any is not quotable
    PYTHONPATH=src python scripts/benchspec.py --publish 2026-12-01_m120 out/*.json

The clock lock cannot be read back from the driver on Windows (application clocks are deprecated),
so the operator declares it: ``TRUESTAR_BENCH_CLOCK_LOCK_MHZ=2400`` (tools/pc_env.sh on the reference
PC). A row is locked when every sampled SM clock is within CLOCK_BAND_MHZ of the GPU's locked
reading (REFERENCE_LOCK_MHZ), and a row on the reference PC must hold the GPU lock exclusively with PC free mode off (any hour).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import fnmatch
from typing import Any, Dict, List, Optional

SPEC_VERSION = 1
CLOCK_BAND_MHZ = 15.0    # a sampled SM clock this close to the GPU's locked reading counts as locked
IDLE_UTIL = 5            # percent: utilization at or below this before a run counts as idle
MIN_ROUNDS = 5           # R21-L16: a row with fewer raw rounds than this is PROVISIONAL (every kind)
# The gate (scripts/bench_run.py --result sets these for the script and its child processes): the
# harness pins TF32 off once in the script's process; every truestar_bench_stop.Row and every case of a
# script that times rows without Row (gate_case) then refuses to start on a busy or shared GPU and
# RECORDS the precision flags it runs under. A row never changes the flags: a row that declares TF32
# (Row(tf32=True)) runs under the script's own TF32 setting, and validate() compares the record with
# the declaration.
GATE_ENV = "TRUESTAR_BENCH_GATE"           # "1" inside the gate
GATE_PIDS_ENV = "TRUESTAR_BENCH_GATE_PIDS"  # the bench's own processes (os.pathsep separated pids)
GATE_SCRIPT_ENV = "TRUESTAR_BENCH_SCRIPT"   # the bench script's name when it runs under a runner
PINNED_PID_ENV = "TRUESTAR_BENCH_PINNED_PID"  # the process the harness pinned TF32 off in
NONCE_ENV = "TRUESTAR_BENCH_RUN_NONCE"      # one value per harness run, recorded in every environment
SETTLE_ENV = "TRUESTAR_BENCH_SETTLE_S"      # seconds a row waits for the GPU to go idle before refusing
END_SETTLE_ENV = "TRUESTAR_BENCH_END_SETTLE_S"  # seconds the end check waits for the bench's own load to drain
DEFAULT_SETTLE_S = 20.0
DEFAULT_END_SETTLE_S = 10.0
REFUSE_EXIT = 69                           # exit status of a refused row (nothing is written)
REFUSE_MARK = "[benchgate] REFUSED"        # printed by every refusal (a child's too)
# The locked SM clock each reference GPU reads (nvidia-smi -lgc 2400,2400 on the RTX 5070 Ti reads
# 2392 MHz). A declared lock on one of these GPUs must be this value; elsewhere the declared value
# itself is the reference. On the reference PC a row is valid at any hour when it ran holding the GPU
# lock exclusively (tools/gpulock.py) with PC free mode off (the owner released the PC), and passed the
# idle / no other process preflight. NIGHT is only the default schedule of a pass (23:00 to 08:00
# America/Chicago), never a validity rule: a 10 to 14 h pass does not fit it.
REFERENCE_LOCK_MHZ = {"NVIDIA GeForce RTX 5070 Ti": {"set": 2400.0, "reads": 2392.0}}
REFERENCE_PC_GPUS = ("NVIDIA GeForce RTX 5070 Ti",)
NIGHT = (23, 8)   # default schedule only
RATIO_LINES = (0.95, 1.15)  # LOSS below the first, WIN at or above the second, TIE between

# Baseline classes the spec requires per workload kind (docs/BENCHMARKING.md, "Baselines").
REQUIRED = {
    "train": ("eager", "eager_cuda_graph", "compile_default", "compile_max_autotune"),
    "infer": ("eager", "eager_cuda_graph", "compile_max_autotune"),
    # PyTorch SDPA with torch's default dispatch choice (not timed; recorded), not FlashAttention 2: FA2 has no kernel
    # on the reference RTX 5070 Ti (sm_120); FA2 and the forced backends are optional sides (OPTIONAL)
    "attention": ("sdpa_best_available", "deterministic_baseline", "flex_attention_autotuned"),
    "decode": ("eager_cuda_graph", "compile_max_autotune", "compile_reduce_overhead"),
    "gemm": ("cublas", "compile_max_autotune"),
    "conv_backward": ("cudnn",),
    "launch": ("eager", "compile_reduce_overhead"),
    "moe": ("eager", "grouped_mm", "compile_max_autotune"),
    "compile_time": ("compile_default", "compile_max_autotune", "compile_warm_cache"),
    "cpu": ("eager", "compile_default"),
    "data": ("torch_dataloader",),
    # the same bits mode priced against the deterministic mode it builds on (and eager PyTorch)
    "same_bits": ("deterministic_baseline", "eager"),
    # data parallel training over the GPUs of one box: the exact integer gradient sum against PyTorch's
    # own data parallel wrappers at the same world size, model, data and global batch
    "dist_train": ("torch_ddp", "torch_fsdp"),
    # tensor parallel forward over the GPUs of one box: the canonical tree layers against PyTorch's own
    # tensor parallel plan (DTensor parallelize_module) at the same world size, model and input
    "dist_tp": ("torch_dtensor_tp",),
    # the cost of a per call check (checksums, live checks) against the same compiled program with no check
    "check_cost": ("unchecked",),
    # A2 (docs/BENCHMARKING.md, "Memory"): peak MiB, the best PyTorch way to save memory for the row's
    # kind (MEMORY_ROW_KINDS says which of these a row of each kind needs)
    "memory": ("eager", "eager_no_grad", "eager_checkpoint", "eager_optim_in_backward"),
}
# A memory row is rated against the baselines its own kind requires: inference against eager under
# no_grad, a training step against plain eager, recompute against eager with torch.utils.checkpoint
# per layer, a training step with its optimizer against plain eager and against the optimizer step
# fused into backward (per parameter post accumulate grad hooks, each gradient freed once its
# parameter is updated). A budget the planner refuses (MEMORY_REFUSAL_CODES) is a row with no
# Truestar side, scored LOSS; any other failure is an arm error.
MEMORY_ROW_KINDS = {"infer": ("eager_no_grad",), "train": ("eager",), "recompute": ("eager_checkpoint",),
                    "train_step": ("eager", "eager_optim_in_backward")}
MEMORY_REFUSAL_CODES = ("TS420",)
# Every row of the A2 spec, (part, case, batch, budget): a file missing any of them (a partial run,
# --part plan, a dropped budget) is PROVISIONAL. A refused row counts as run. MEMORY_EXPECTED_KIND:
# the kind each part's rows must carry (the recompute part: train with no budget, else recompute), so
# a row cannot leave a baseline out by naming another kind.
MEMORY_EXPECTED_ROWS = tuple(
    [("plan", c, b, None) for c, bs in (("MLP 1024-2048x2-1000", (1, 64, 256)),
                                         ("TransformerEncoderLayer d256 seq128", (1, 8, 64)),
                                         ("resnet18 224px", (1, 16, 64)),
                                         ("causal attention d256 h8 seq512", (1, 8, 32))) for b in bs]
    + [("donate", "MLP 1024-4096-1024 SGD momentum B64", 64, None)]
    + [("recompute", "LM 6 layers d256 B16 seq128", 16, b)
       for b in ("none", "75% of the peak", "50% of the peak", "35% of the peak")])


def MEMORY_EXPECTED_KIND(key) -> str:
    part, _, _, budget = key
    return {"plan": "infer", "donate": "train_step"}.get(part) or ("train" if budget == "none" else "recompute")

# How each gate script covers the classes of its kind. A string: the side, tool or call that runs it
# (tests/test_benchspec.py requires it to appear in the script's source). GAP(reason): not run, and
# why; a row from that script is published with the gap named next to it.


class GAP(str):
    """A required baseline the script does not run, with the reason."""


# "stamp": "row" when every row is a truestar_bench_stop.Row (it records the environment itself),
# "wrapper" when the bench pass runs the script through scripts/bench_run.py (a sidecar file).
GATE: Dict[str, Dict[str, Any]] = {
    "bench_train_amp.py": {"stamp": "row", "kind": "train", "group": "S1", "covers": {
        "eager": "eager", "eager_cuda_graph": "eager_graph", "compile_default": "compile",
        "compile_max_autotune": "max-autotune"}},
    "bench_train.py": {"stamp": "wrapper", "kind": "train", "group": "S2", "covers": {
        "eager": "eager", "eager_cuda_graph": "eager_graph",
        "compile_default": "compile", "compile_max_autotune": "max-autotune"}},
    "bench_gapinfer.py": {"stamp": "row", "kind": "infer", "group": "S2", "covers": {
        "eager": "eager", "eager_cuda_graph": "cuda.graph(", "compile_max_autotune": "max-autotune"}},
    "bench_conv_bwd.py": {"stamp": "wrapper", "kind": "conv_backward", "group": "S2", "covers": {"cudnn": "cudnn"}},
    "bench_attention_fwdbwd.py": {"stamp": "row", "kind": "attention", "group": "S3", "covers": {
        "sdpa_best_available": "sdpa_best", "deterministic_baseline": "use_deterministic_algorithms",
        "flex_attention_autotuned": "flex_attention"},
        # run when this GPU and install can; absent, recorded "not available on this GPU", not required
        "optional": {"flash_attention_2": "fa2", "sdpa_named_backends": "sdpa_kernel"}},
    "bench_decode_gap.py": {"stamp": "row", "kind": "decode", "group": "S4", "covers": {
        "eager_cuda_graph": "cuda.graph(", "compile_max_autotune": "max-autotune",
        "compile_reduce_overhead": "reduce-overhead"}},
    "bench_lumen_gemm.py": {"stamp": "row", "kind": "gemm", "group": "S5", "covers": {
        "cublas": "cublas", "compile_max_autotune": "max-autotune"}},
    "bench_launchpath.py": {"stamp": "row", "kind": "launch", "group": "S6", "covers": {
        "eager": "eager", "compile_reduce_overhead": "reduce-overhead"}},
    "bench_hostpath.py": {"stamp": "wrapper", "kind": "launch", "group": "S6", "covers": {
        "eager": "eager", "compile_reduce_overhead": "reduce-overhead"}},
    "bench_cpu.py": {"stamp": "wrapper", "kind": "cpu", "group": "S7", "covers": {
        "eager": "eager", "compile_default": "--require-compile"}},   # run on the Linux box (g++)
    "moe_routed_bench.py": {"stamp": "wrapper", "kind": "moe", "group": "S8", "covers": {
        "eager": "hf_eager", "grouped_mm": "grouped_mm", "compile_max_autotune": "max-autotune"}},
    "bench_compile_cold.py": {"stamp": "wrapper", "kind": "compile_time", "group": "A1", "covers": {
        "compile_default": "torch_modes", "compile_max_autotune": "max-autotune",
        "compile_warm_cache": "--warm"}},
    "bench_dataloader.py": {"stamp": "wrapper", "kind": "data", "group": "A8", "covers": {"torch_dataloader": "DataLoader"}},
    "xvendor_programs.py": {"stamp": "wrapper", "kind": "same_bits", "group": "EXTRA", "covers": {
        "deterministic_baseline": "deterministic=True", "eager": "eager"}},
    "bench_dist_scaling.py": {"stamp": "wrapper", "kind": "dist_train", "group": "EXTRA", "covers": {
        "torch_ddp": "DistributedDataParallel", "torch_fsdp": "fully_shard"}},
    "bench_check_cost.py": {"stamp": "wrapper", "kind": "check_cost", "group": "EXTRA", "covers": {
        "unchecked": "\"unchecked\""}},
    "bench_tp_tree.py": {"stamp": "wrapper", "kind": "dist_tp", "group": "EXTRA", "covers": {
        "torch_dtensor_tp": "parallelize_module"}},
    "bench_memory.py": {"stamp": "wrapper", "kind": "memory", "group": "A2", "covers": {
        "eager": "torch.optim.SGD", "eager_no_grad": "torch.no_grad()", "eager_checkpoint": "torch.utils.checkpoint",
        "eager_optim_in_backward": "register_post_accumulate_grad_hook"}},
    # scoring v2 three framework rows (scripts/bench_v2_common.py): the gate pass runs every framework
    # of a row in one bench_run.py result, one JSON line per side (framework@side)
    "bench_v2_s4.py": {"stamp": "wrapper", "kind": "decode", "group": "S4", "covers": {
        "eager_cuda_graph": "CUDAGraph", "compile_max_autotune": "max-autotune",
        "compile_reduce_overhead": "reduce-overhead"}},
    "bench_v2_s5.py": {"stamp": "wrapper", "kind": "gemm", "group": "S5", "covers": {
        "cublas": "cublas", "compile_max_autotune": "max-autotune"}},
    "bench_v2_s6.py": {"stamp": "wrapper", "kind": "launch", "group": "S6", "covers": {
        "eager": "eager", "compile_reduce_overhead": "reduce-overhead"}},
    "bench_v2_s1.py": {"stamp": "wrapper", "kind": "train", "group": "S1", "covers": {
        "eager": "eager", "eager_cuda_graph": "eager_graph_step", "compile_default": "compile",
        "compile_max_autotune": "max-autotune"}},
    "bench_v2_s3.py": {"stamp": "wrapper", "kind": "attention", "group": "S3", "covers": {
        "sdpa_best_available": "sdpa_best", "deterministic_baseline": "use_deterministic_algorithms",
        "flex_attention_autotuned": "flex_attention"}},
    "bench_v2_s8.py": {"stamp": "wrapper", "kind": "moe", "group": "S8", "covers": {
        "eager": "hf_eager", "grouped_mm": "grouped_mm", "compile_max_autotune": "max-autotune"}},
    # A1: every row (ts cold / warm, pt package load, jx export load) carries the cold torch.compile
    # default and max-autotune sides of bench_compile_cold.py and a warm cache side
    "bench_v2_a1.py": {"stamp": "wrapper", "kind": "compile_time", "group": "A1", "covers": {
        "compile_default": "compile_default", "compile_max_autotune": "max-autotune",
        "compile_warm_cache": "warm_cache"}},
    # A2: rated per row kind from the memory records the gate pass writes (bench_memory.py's scheme)
    "bench_v2_a2.py": {"stamp": "wrapper", "kind": "memory", "group": "A2", "covers": {
        "eager": "part_donate", "eager_no_grad": "part_plan", "eager_checkpoint": "part_recompute",
        "eager_optim_in_backward": "register_post_accumulate_grad_hook"}},
    "bench_v2_s2_train.py": {"stamp": "wrapper", "kind": "train", "group": "S2", "covers": {
        "eager": "eager", "eager_cuda_graph": "eager_graph_step", "compile_default": "default",
        "compile_max_autotune": "max-autotune"}},
    "bench_v2_s2_infer.py": {"stamp": "wrapper", "kind": "infer", "group": "S2", "covers": {
        "eager": "eager", "eager_cuda_graph": "eager_graph", "compile_max_autotune": "max-autotune"}},
    "bench_v2_s2_conv.py": {"stamp": "wrapper", "kind": "conv_backward", "group": "S2", "covers": {"cudnn": "cudnn"}},
    "bench_v2_s7.py": {"stamp": "wrapper", "kind": "cpu", "group": "S7", "covers": {
        "eager": "eager", "compile_default": "compile_default"}},
    "bench_v2_a8.py": {"stamp": "wrapper", "kind": "data", "group": "A8", "covers": {"torch_dataloader": "DataLoader"}},
}

# R21-M11: the side names (fnmatch patterns) that carry each required baseline class of a script's
# rows, and "measured": its Truestar sides ("@other": any side matching no baseline pattern). Every
# row (a side group, _side_groups) needs raw samples on a measured side and on one side of every
# required class of its kind. ``row_side`` / ``row_group``: for scripts that write one row per side,
# the side name field(s) (joined with "@") and the fields that tell one row (case) from another.
SIDES: Dict[str, Dict[str, Any]] = {
    "bench_train_amp.py": {"measured": ("truestar", "graph"), "eager": ("eager",),
                           "eager_cuda_graph": ("eager_graph",),  # R21-M12: graph is Truestar's own
                           "compile_default": ("compile",), "compile_max_autotune": ("autotune",)},
    "bench_train.py": {"measured": ("truestar", "graph"), "eager": ("eager", "eager_cl"),
                       "eager_cuda_graph": ("eager_graph",), "compile_default": ("compile",),
                       "compile_max_autotune": ("autotune", "autotune_cl"),
                       "row_side": ("side",), "row_group": ("model", "batch", "opt", "tf32", "group")},
    "bench_gapinfer.py": {"measured": ("truestar*",), "eager": ("eager",), "eager_cuda_graph": ("eager_graph",),
                          "compile_max_autotune": ("compile_maxat",)},
    "bench_conv_bwd.py": {"measured": ("@other",), "cudnn": ("cudnn", "cudnn_bench", "cudnn_det")},
    "bench_attention_fwdbwd.py": {"measured": ("truestar*",), "sdpa_best_available": ("sdpa_best",),
                                  "deterministic_baseline": ("sdpa_det", "fa2_det"),
                                  "flex_attention_autotuned": ("flex",)},
    "bench_decode_gap.py": {"measured": ("truestar*",), "eager_cuda_graph": ("sdpa_graph", "eager_graph"),
                            "compile_max_autotune": ("compile_maxat",), "compile_reduce_overhead": ("compile_ro",)},
    "bench_lumen_gemm.py": {"measured": ("lumen*",), "cublas": ("cublas*",),
                            "compile_max_autotune": ("compile_max_autotune",)},
    "bench_launchpath.py": {"measured": ("ts_*",), "eager": ("eager",),
                            "compile_reduce_overhead": ("compile_reduce_overhead",)},
    "bench_hostpath.py": {"measured": ("@other",), "eager": ("eager", "sdpa_eager"),
                          "compile_reduce_overhead": ("compile_reduce_overhead",)},
    "bench_cpu.py": {"measured": ("truestar",), "eager": ("torch eager",), "compile_default": ("torch.compile",),
                     "row_side": ("arm",), "row_group": ("case", "shape")},
    "moe_routed_bench.py": {"measured": ("ts_*",), "eager": ("hf_eager",), "grouped_mm": ("hf_grouped_mm",),
                            "compile_max_autotune": ("hf_compile",)},
    "bench_compile_cold.py": {"measured": ("@other",), "compile_default": ("torch_default@cold",),
                              "compile_max_autotune": ("torch_max-autotune@cold",),
                              "compile_warm_cache": ("torch_*@warm",),
                              "row_side": ("src", "phase"), "row_group": ("workload",)},
    "bench_dataloader.py": {"measured": ("@other",), "torch_dataloader": ("torch",)},
    "xvendor_programs.py": {"measured": ("same_bits",), "deterministic_baseline": ("det",), "eager": ("eager",)},
    "bench_dist_scaling.py": {"measured": ("truestar*",), "torch_ddp": ("ddp",), "torch_fsdp": ("fsdp",)},
    "bench_tp_tree.py": {"measured": ("truestar*",), "torch_dtensor_tp": ("dtensor", "dtensor_compile")},
    "bench_check_cost.py": {"measured": ("checksums", "live_*"), "unchecked": ("unchecked",)},
    # rows are checked per row kind (_memory_reasons), not against every class of the kind
    "bench_memory.py": {"measured": ("truestar*",), "eager": ("eager",), "eager_no_grad": ("eager_no_grad",),
                        "eager_checkpoint": ("eager_checkpoint",),
                        "eager_optim_in_backward": ("eager_optim_in_backward",), "per_row_kind": True},
    # v2: one JSON line per side; a row is (group, set, row, class), a side is framework@side. JAX sides
    # carry samples but are neither Truestar's measured side nor a PyTorch baseline class.
    "bench_v2_s4.py": {"measured": ("truestar@*",), "eager_cuda_graph": ("torch@eager_graph",),
                       "compile_max_autotune": ("torch@compile_maxat", "torch@flex_maxat*"),
                       "compile_reduce_overhead": ("torch@compile_ro", "torch@flex_ro"),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s5.py": {"measured": ("truestar@*",), "cublas": ("torch@cublas*", "torch@scaled_mm*"),
                       "compile_max_autotune": ("torch@compile_max_autotune*",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s6.py": {"measured": ("truestar@*",), "eager": ("torch@eager", "torch@eager_loop_*"),
                       "compile_reduce_overhead": ("torch@compile_reduce_overhead",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    # S1 train: the flex row's eager classes run its causal attention through SDPA (eager_sdpa,
    # eager_graph_sdpa); its compiled classes run FlexAttention (compile_flex*)
    "bench_v2_s1.py": {"measured": ("truestar@*",), "eager": ("torch@eager", "torch@eager_sdpa"),
                       "eager_cuda_graph": ("torch@eager_graph", "torch@eager_graph_sdpa"),
                       "compile_default": ("torch@compile", "torch@compile_flex"),
                       "compile_max_autotune": ("torch@compile_max_autotune", "torch@compile_flex_max_autotune"),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    # S3: the sdpa rows' sides come from bench_attention_fwdbwd.build_sides, the mask rows' are *_mask
    "bench_v2_s3.py": {"measured": ("truestar@*",), "sdpa_best_available": ("torch@sdpa_best", "torch@sdpa_best_mask"),
                       "deterministic_baseline": ("torch@sdpa_det", "torch@sdpa_det_mask"),
                       "flex_attention_autotuned": ("torch@flex", "torch@flex_max_autotune_no_cudagraphs"),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s8.py": {"measured": ("truestar@*",), "eager": ("torch@hf_eager",),
                       "grouped_mm": ("torch@hf_grouped_mm", "torch@grouped_mm_eager"),
                       "compile_max_autotune": ("torch@compile_max_autotune",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_a1.py": {"measured": ("truestar@*",), "compile_default": ("torch@compile_default",),
                       "compile_max_autotune": ("torch@compile_max_autotune",),
                       "compile_warm_cache": ("torch@*warm_cache",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    # memory records: raw {framework@side: rounds}, checked per row kind (_memory_reasons); a file of side
    # lines without them is checked per row (row_side) against every class of the kind
    "bench_v2_a2.py": {"measured": ("truestar@*",), "eager": ("torch@eager",), "eager_no_grad": ("torch@eager_no_grad",),
                       "eager_checkpoint": ("torch@eager_checkpoint", "torch@eager_ckpt"),
                       "eager_optim_in_backward": ("torch@eager_optim_in_backward",), "per_row_kind": True,
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    # S2 (three kinds, three scripts), S7 (CPU), A8 (data loaders, samples/s): the same v2 row layout
    "bench_v2_s2_train.py": {"measured": ("truestar@*",), "eager": ("torch@eager", "torch@eager_cl"),
                             "eager_cuda_graph": ("torch@eager_graph", "torch@eager_graph_cl"),
                             "compile_default": ("torch@compile", "torch@compile_default_cl"),
                             "compile_max_autotune": ("torch@autotune", "torch@compile_max_autotune_cl"),
                             "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s2_infer.py": {"measured": ("truestar@*",), "eager": ("torch@eager", "torch@eager_cl"),
                             "eager_cuda_graph": ("torch@eager_graph", "torch@eager_graph_cl"),
                             "compile_max_autotune": ("torch@compile_maxat", "torch@compile_max_autotune_cl"),
                             "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s2_conv.py": {"measured": ("truestar@*",), "cudnn": ("torch@cudnn", "torch@cudnn_bench", "torch@cudnn_det"),
                            "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_s7.py": {"measured": ("truestar@*",), "eager": ("torch@eager",), "compile_default": ("torch@compile_default",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
    "bench_v2_a8.py": {"measured": ("truestar@*",), "torch_dataloader": ("torch@dataloader*",),
                       "row_side": ("framework", "side"), "row_group": ("group", "set", "row", "class")},
}

_ENV_CACHE: Optional[Dict[str, Any]] = None

# 04-35 (WATCH-14): serving engines whose version changes what a baseline row means. SGLang 1.0 made
# the per request sampling seed work without its deterministic switch, so a row timed against SGLang
# says which SGLang it was. environment() records the version under the engine's own key whenever the
# measuring process has the engine loaded (read on every call: a script may import it after the
# harness took the start record); validate() makes a file that names an SGLang side without that
# record PROVISIONAL.
ENGINE_VERSION_KEYS = ("sglang",)


def _run(cmd: List[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


_SAMPLE: Dict[str, Any] = {"t": -1.0, "v": {}}
SAMPLE_REUSE_S = 2.0  # calls this close together share one nvidia-smi sample (rows built in a loop)


def gpu_sample() -> Dict[str, Any]:
    """One nvidia-smi sample: SM and memory clocks (MHz), power (W), temperature (C), utilization (%)
    and the compute processes holding the GPU. Empty without nvidia-smi."""
    import time
    now = time.monotonic()
    if now - _SAMPLE["t"] < SAMPLE_REUSE_S:
        return dict(_SAMPLE["v"])
    _SAMPLE["t"], _SAMPLE["v"] = now, _gpu_sample()
    return dict(_SAMPLE["v"])


def _gpu_sample() -> Dict[str, Any]:
    q = _run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,"
              "utilization.gpu", "--format=csv,noheader,nounits"])
    if not q:
        return {}
    first = q.splitlines()[0].split(",")

    def num(s):
        try:
            return float(s.strip())
        except ValueError:
            return None
    sm, mem, pw, tc, ut = (num(x) for x in (first + [""] * 5)[:5])
    apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    procs = [ln.strip() for ln in apps.splitlines() if ln.strip()]
    # Only other Python processes (benchmarks, tests) are named; a desktop's own GPU clients (on
    # Windows every window process is listed) are counted, never named, so a published row carries
    # no list of the machine's programs.
    py = [ln for ln in procs if "python" in ln.lower()]
    return {"time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "sm_mhz": sm, "mem_mhz": mem, "power_w": pw, "temp_c": tc, "util_pct": ut,
            "python_gpu_procs": py, "other_gpu_procs": len(procs) - len(py)}


class GpuBusy(SystemExit):
    """A row refused to start: the GPU is busy or another process holds it. A SystemExit with status
    REFUSE_EXIT, so a script's ``except Exception`` around a case does not turn it into a failed row."""

    def __init__(self, reason: str):
        super().__init__(REFUSE_EXIT)
        self.reason = reason

    def __str__(self) -> str:
        return self.reason


def gate_pids() -> set:
    """The bench's own processes: this one and every gate process above it (GATE_PIDS_ENV)."""
    pids = {os.getpid()}
    for p in os.environ.get(GATE_PIDS_ENV, "").split(os.pathsep):
        if p.strip().isdigit():
            pids.add(int(p))
    return pids


def register_gate_process() -> None:
    """Mark this process as part of the bench (its children inherit the mark) and switch the gate on."""
    os.environ[GATE_ENV] = "1"
    pids = gate_pids()
    os.environ[GATE_PIDS_ENV] = os.pathsep.join(str(p) for p in sorted(pids))


def _num(s: str) -> Optional[float]:
    try:
        return float(s.strip())
    except (ValueError, AttributeError):
        return None


def gpu_util() -> Optional[float]:
    """GPU utilization now (percent, first GPU, a fresh nvidia-smi read); None without nvidia-smi."""
    q = _run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
    return _num(q.splitlines()[0]) if q else None


def gpu_listed() -> bool:
    """True when ``nvidia-smi -L`` lists a GPU (a line "GPU <n>: ..."). An nvidia-smi without a
    driver (a GPU machine image on a CPU host) prints "NVIDIA-SMI has failed ..." on stdout and exits
    9: that host has no GPU to gate, so it is not a GPU whose utilization is unreadable."""
    return any(ln.startswith("GPU ") for ln in _run(["nvidia-smi", "-L"]).splitlines())


def gpu_holders() -> List[Dict[str, Any]]:
    """Processes holding a context on the GPU: pid, executable name, nvidia-smi type (C compute,
    G graphics, C+G both: on Windows every desktop window process is C+G) and memory in MiB (None
    where the driver does not report it, as under Windows WDDM)."""
    apps = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                 "--format=csv,noheader,nounits"])
    if not apps:
        return []
    kinds: Dict[int, str] = {}
    for ln in _run(["nvidia-smi"]).splitlines():   # the process table is the only place with the type
        parts = ln.strip("| ").split()
        for i in range(len(parts) - 1):
            if parts[i].isdigit() and parts[i + 1] in ("C", "G", "C+G", "M", "M+C"):
                kinds[int(parts[i])] = parts[i + 1]
                break
    out = []
    for ln in apps.splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) < 2 or not f[0].isdigit():
            continue
        pid = int(f[0])
        name = os.path.basename(f[1].replace("\\", "/"))
        out.append({"pid": pid, "name": name, "type": kinds.get(pid),
                    "used_mib": _num(f[2]) if len(f) > 2 else None})
    return out


def _blocks(h: Dict[str, Any], own: set) -> bool:
    """Another process that holds the GPU for compute: a pure compute context (type C), any Python
    process (benchmarks, tests, notebooks), or memory reported in use by a process of unknown type.
    Desktop window processes (C+G, G) are not computing for anyone: utilization catches their load."""
    if h["pid"] in own:
        return False
    if h.get("type") == "C" or "python" in h["name"].lower():
        return True
    return h.get("type") is None and (h.get("used_mib") or 0) > 0


def _sync_own_gpu() -> None:
    """Let this process's queued GPU work finish so its own previous row does not read as busy."""
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass


def preflight(settle_s: Optional[float] = None, poll_s: float = 1.0) -> Dict[str, Any]:
    """Refuse to start a row on a busy or shared GPU. Waits up to ``settle_s`` (SETTLE_ENV, default
    DEFAULT_SETTLE_S) for utilization at or below IDLE_UTIL percent with no other process holding the
    GPU (the bench's own processes, gate_pids(), excluded); then raises GpuBusy with the reason (exit
    status REFUSE_EXIT) after printing it. Returns the record kept with the row. No GPU: ok."""
    import time
    if settle_s is None:
        settle_s = float(os.environ.get(SETTLE_ENV, DEFAULT_SETTLE_S))
    own = gate_pids()
    _sync_own_gpu()
    t0 = time.monotonic()
    while True:
        util = gpu_util()
        if util is None and not gpu_listed():
            return {"ok": True, "gpu": False, "time_utc": _utc_now()}
        holders = gpu_holders()
        others = [h for h in holders if _blocks(h, own)]
        waited = time.monotonic() - t0
        if util is not None and util <= IDLE_UTIL and not others:
            return {"ok": True, "gpu": True, "util_pct": util, "busy_limit_pct": IDLE_UTIL,
                    "other_holders": [], "desktop_holders": sum(1 for h in holders if h["pid"] not in own),
                    "own_pids": sorted(own), "waited_s": round(waited, 1), "time_utc": _utc_now(),
                    "gpulock": gpulock_state(), "pc_free_mode": pc_free_state()}
        if waited >= settle_s:
            why = []
            if util is None:
                why.append("GPU utilization unreadable")
            elif util > IDLE_UTIL:
                why.append(f"GPU {util:g}% busy (limit {IDLE_UTIL}%)")
            if others:
                why.append("another process holds the GPU: " +
                           ", ".join(f"{h['name']} pid {h['pid']} ({h.get('type') or '?'})" for h in others))
            msg = (f"{REFUSE_MARK} to start the row after {waited:.0f} s: {'; '.join(why)}. "
                   f"Nothing was written. Free the GPU and run it again.")
            print(msg, file=sys.stderr, flush=True)
            raise GpuBusy(msg)
        time.sleep(poll_s)


def _first_field(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return (f.read().split() or [""])[0]
    except OSError:
        return None


def gpulock_state() -> Dict[str, Any]:
    """Whether this process runs under tools/gpulock.py holding the GPU lock exclusively: the wrapper
    passes GPULOCK_TOKEN and GPULOCK_FILE; a shared test slot also gets GPULOCK_SLOT; the lock file's
    first field names the holding job; ``<lock>.open`` exists while the holder lets test slots in."""
    tok = os.environ.get("GPULOCK_TOKEN")
    lock = os.environ.get("GPULOCK_FILE")
    holder = _first_field(lock) if lock else None
    family = tok.split("/")[0] if tok else None
    is_open = bool(lock) and os.path.exists(lock + ".open")
    slot = os.environ.get("GPULOCK_SLOT")
    return {"held": bool(tok), "token": tok, "slot": slot, "holder_matches": holder is not None and
            holder in (tok, family), "open_phase": is_open,
            "exclusive": bool(tok) and not slot and holder is not None and holder in (tok, family)
            and not is_open}


def pc_free_state() -> Dict[str, Any]:
    """PC free mode (tools/pc_free_mode.json next to gpulock.py; GPULOCK_PC_FREE_FILE overrides):
    "enabled" true means the PC is the owner's by day. None when no file can be found."""
    path = os.environ.get("GPULOCK_PC_FREE_FILE")
    if not path and os.environ.get("GPULOCK_PY"):
        path = os.path.join(os.path.dirname(os.environ["GPULOCK_PY"]), "pc_free_mode.json")
    if not path:
        return {"file": None, "enabled": None}
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f).get("enabled")
        return {"file": os.path.basename(path), "enabled": v if isinstance(v, bool) else None}
    except (OSError, ValueError, AttributeError):
        return {"file": os.path.basename(path), "enabled": None}


def pin_fp32() -> Optional[Dict[str, Any]]:
    """TF32 off for float32 math: cuBLAS and cuDNN flags off, float32 matmul precision 'highest'.
    Returns the flags as read back, or None without torch. Called ONCE per gated process, before the
    script's first line (scripts/bench_run.py); a script that runs TF32 rows turns TF32 on for them
    itself and declares them (Row(tf32=True), a row labelled tf32), and validate() checks the record."""
    try:
        import torch
    except Exception:
        return None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return _flags()


def _unreadable(v) -> bool:
    return isinstance(v, str) and v.startswith("unreadable")


def tf32_state(flags: Optional[Dict[str, Any]]) -> Dict[str, Optional[bool]]:
    """Whether TF32 was ON for float32 math, from the flag VALUES torch reports (never a string
    search): {"matmul": .., "cudnn": .., "on": ..}, each True, False, or None when unreadable or not
    recorded. matmul is on when allow_tf32 is True, float32_matmul_precision is 'high' or 'medium', or
    the newer matmul.fp32_precision is 'tf32' (torch 2.9+; 'none' inherits the global fp32_precision);
    cuDNN when cudnn.allow_tf32 is True or cudnn.conv / cudnn.rnn fp32_precision is 'tf32'."""
    f = flags or {}
    glob_p = f.get("fp32_precision")

    def judge(on_conds, keys):
        vals = [f.get(k) for k in keys if k in f]
        if any(on_conds):
            return True
        if not vals or any(_unreadable(v) for v in vals):
            return None
        return False

    def new_api(key):
        v = f.get(key)
        return v == "tf32" or (v == "none" and glob_p == "tf32")
    mm = judge([f.get("matmul.allow_tf32") is True,
                f.get("float32_matmul_precision") in ("high", "medium"),
                new_api("matmul.fp32_precision")],
               ("matmul.allow_tf32", "float32_matmul_precision", "matmul.fp32_precision"))
    cd = judge([f.get("cudnn.allow_tf32") is True, new_api("cudnn.conv.fp32_precision"),
                new_api("cudnn.rnn.fp32_precision")],
               ("cudnn.allow_tf32", "cudnn.conv.fp32_precision", "cudnn.rnn.fp32_precision"))
    on = True if (mm or cd) else (None if mm is None or cd is None else False)
    return {"matmul": mm, "cudnn": cd, "on": on}


def precision_state() -> Dict[str, Any]:
    """The precision flags now and what they mean for TF32 (tf32_state); {} without torch loaded."""
    if "torch" not in sys.modules:
        return {}
    f = _flags()
    return {"flags": f, "tf32": tf32_state(f)}


_PIN_DONE = {"pid": None}


def _pin_descendant(tf32: Optional[bool]) -> bool:
    """A process the script started itself (a per case child) was not pinned by the harness. At its
    first gate entry pin TF32 off there, but only from torch's untouched defaults (matmul off, cuDNN
    on) and never for a row that declares TF32: a TF32 setting the script made is left as it is and
    recorded. Returns whether this call pinned."""
    pinned = os.environ.get(PINNED_PID_ENV)
    if not pinned or pinned == str(os.getpid()) or _PIN_DONE["pid"] == os.getpid():
        return False
    _PIN_DONE["pid"] = os.getpid()
    if tf32 or "torch" not in sys.modules:
        return False
    st = tf32_state(_flags())
    if st["matmul"] is False and st["cudnn"] is True:
        pin_fp32()
        return True
    return False


def gate_row(tf32: Optional[bool] = None) -> Dict[str, Any]:
    """What a row does first inside the gate: refuse a busy or shared GPU, and record the precision
    flags it starts under with what the row declares (tf32 True: a TF32 row; False or None: float32
    math must run with TF32 off). It never turns TF32 off for the row (see _pin_descendant for the one
    exception, a child process still on torch's defaults)."""
    register_gate_process()
    pinned_here = _pin_descendant(tf32)
    rec = preflight()
    st = precision_state()
    rec["flags"] = st.get("flags")
    rec["tf32"] = st.get("tf32")
    rec["tf32_declared"] = tf32
    rec["pinned_in_child"] = pinned_here
    return rec


def gate_case(label: str, tf32: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """For a gate script that times its rows without truestar_bench_stop.Row: call it right before
    each case is timed and keep the record with the case (key "preflight"). Inside the gate it is
    gate_row() (refuses a busy or shared GPU with GpuBusy, records flags); outside it returns None."""
    if os.environ.get(GATE_ENV) != "1":
        return None
    rec = gate_row(tf32)
    rec["case"] = label
    return rec


def check_child(returncode: Optional[int], what: str) -> None:
    """A child process of a gated script exited: when it was refused (REFUSE_EXIT), the script is
    refused too (GpuBusy), so the harness writes no result instead of a row marked failed."""
    if returncode == REFUSE_EXIT and os.environ.get(GATE_ENV) == "1":
        msg = f"{REFUSE_MARK} in a child process ({what}): exit status {REFUSE_EXIT}. Nothing was written."
        print(msg, file=sys.stderr, flush=True)
        raise GpuBusy(msg)


def end_check(settle_s: Optional[float] = None, poll_s: float = 0.5) -> Dict[str, Any]:
    """At the end of a run (the harness, after the script): the GPU idle and unshared again. Waits up
    to ``settle_s`` (END_SETTLE_ENV) for the bench's own load to drain, never raises; the record says
    whether it was (ok) and, if not, the utilization and the other processes seen."""
    import time
    if settle_s is None:
        settle_s = float(os.environ.get(END_SETTLE_ENV, DEFAULT_END_SETTLE_S))
    own = gate_pids()
    _sync_own_gpu()
    t0 = time.monotonic()
    while True:
        util = gpu_util()
        if util is None and not gpu_listed():
            return {"ok": True, "gpu": False, "time_utc": _utc_now()}
        others = [h for h in gpu_holders() if _blocks(h, own)]
        waited = time.monotonic() - t0
        ok = util is not None and util <= IDLE_UTIL and not others
        if ok or waited >= settle_s:
            _SAMPLE["t"] = -1.0          # the end environment takes a fresh sample after this
            return {"ok": ok, "gpu": True, "util_pct": util, "busy_limit_pct": IDLE_UTIL,
                    "other_holders": [{"name": h["name"], "pid": h["pid"], "type": h.get("type")}
                                      for h in others], "waited_s": round(waited, 1), "time_utc": _utc_now()}
        time.sleep(poll_s)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _git(*args: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return _run(["git", "-C", here, *args])


def _flags() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        import torch
    except Exception:
        return out
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn

    def read(name, get):
        try:
            out[name] = get()
        except Exception as exc:  # torch raises on mixed legacy and new flag reads
            out[name] = f"unreadable: {type(exc).__name__}"
    read("matmul.allow_tf32", lambda: bool(m.allow_tf32))
    read("float32_matmul_precision", torch.get_float32_matmul_precision)
    read("matmul.fp32_precision", lambda: getattr(m, "fp32_precision", None))
    read("fp32_precision", lambda: getattr(torch.backends, "fp32_precision", None))
    read("cudnn.allow_tf32", lambda: bool(c.allow_tf32))
    read("cudnn.conv.fp32_precision", lambda: getattr(getattr(c, "conv", None), "fp32_precision", None))
    read("cudnn.rnn.fp32_precision", lambda: getattr(getattr(c, "rnn", None), "fp32_precision", None))
    read("cudnn.benchmark", lambda: bool(c.benchmark))
    read("cudnn.deterministic", lambda: bool(c.deterministic))
    read("matmul.allow_fp16_reduced_precision_reduction",
         lambda: bool(m.allow_fp16_reduced_precision_reduction))
    read("matmul.allow_bf16_reduced_precision_reduction",
         lambda: bool(m.allow_bf16_reduced_precision_reduction))
    read("deterministic_algorithms", torch.are_deterministic_algorithms_enabled)
    return out


def environment(refresh: bool = False) -> Dict[str, Any]:
    """The environment record (module docstring). Versions are read once per process; the GPU
    sample is taken anew on every call (pass the result of each call where it was taken)."""
    global _ENV_CACHE
    if _ENV_CACHE is None or refresh:
        env: Dict[str, Any] = {"spec_version": SPEC_VERSION, "python": platform.python_version(),
                               "os": platform.platform()}
        env["git_commit"] = _git("rev-parse", "HEAD")
        env["git_dirty"] = bool(_git("status", "--porcelain", "--untracked-files=no"))
        try:
            import torch
            env["torch"] = torch.__version__
            env["cuda_runtime"] = torch.version.cuda
            env["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                env["gpu"] = p.name
                env["sm_count"] = p.multi_processor_count
                env["gpu_mem_gb"] = round(p.total_memory / 2 ** 30, 1)
                env["compute_capability"] = f"{p.major}.{p.minor}"
        except Exception:
            pass
        try:
            import triton
            env["triton"] = triton.__version__
        except Exception:
            env["triton"] = None
        env["driver"] = (_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
                         .splitlines() or [None])[0]
        lock = os.environ.get("TRUESTAR_BENCH_CLOCK_LOCK_MHZ")
        env["clock_lock_mhz"] = float(lock) if lock else None
        env["truestar_switches"] = {k: v for k, v in sorted(os.environ.items())
                                    if k.startswith("TRUESTAR_")}
        env["verify_mode"] = os.environ.get("TRUESTAR_VERIFY", "first")
        env["script"] = (os.environ.get(GATE_SCRIPT_ENV) or
                         (os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None))
        _ENV_CACHE = env
    out = dict(_ENV_CACHE)
    out["flags"] = _flags()
    out["gpu_sample"] = gpu_sample()
    out["chicago_time"] = _chicago_now()
    out.update(engine_versions())
    return out


def engine_versions() -> Dict[str, str]:
    """{engine: version} for each ENGINE_VERSION_KEYS engine this process has imported. The engine is
    never imported here (a CPU process stays light); its installed distribution version stands in when
    the module carries no __version__."""
    out: Dict[str, str] = {}
    for name in ENGINE_VERSION_KEYS:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        ver = getattr(mod, "__version__", None)
        if not ver:
            try:
                from importlib.metadata import version as _dist_version
                ver = _dist_version(name)
            except Exception:
                ver = None
        out[name] = str(ver) if ver else ""   # loaded, version unreadable: validate() names it
    return out


def _chicago_now() -> Optional[str]:
    try:
        from zoneinfo import ZoneInfo
        return _dt.datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")
    except Exception:  # no time zone data: the time is not recorded
        return None


def _in_night(iso: Optional[str]) -> bool:
    if not iso:
        return False
    h = _dt.datetime.fromisoformat(iso).hour
    start, end = NIGHT
    return h >= start or h < end


def stamp(doc: Dict[str, Any], script: Optional[str] = None) -> Dict[str, Any]:
    """Attach the spec record to a result document (in place, and returned): environment, the
    script and its GATE entry. Called right before the document is written."""
    script = os.path.basename(script or sys.argv[0])
    doc["benchspec"] = {"version": SPEC_VERSION, "script": script, "argv": sys.argv[1:],
                        "env": environment(), "gate": _gate_json(script)}
    return doc


def _gate_json(script: str) -> Optional[Dict[str, Any]]:
    g = GATE.get(script)
    if g is None:
        return None
    return {"kind": g["kind"], "group": g["group"],
            "covers": {k: v for k, v in g["covers"].items() if not isinstance(v, GAP)},
            "gaps": {k: str(v) for k, v in g["covers"].items() if isinstance(v, GAP)},
            "optional": dict(g.get("optional") or {})}


def _envs(doc: Any, keys=("env", "env_start", "env_end")) -> List[Dict[str, Any]]:
    """Every environment record under one of ``keys`` in a result document (stamp's and each
    adaptive row's)."""
    found: List[Dict[str, Any]] = []

    def walk(x):
        if isinstance(x, dict):
            for key in keys:
                if isinstance(x.get(key), dict) and x[key].get("spec_version"):
                    found.append(x[key])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return found


def _preflights(doc: Any) -> List[Dict[str, Any]]:
    """Every preflight record (key ``preflight``) in a result document."""
    found: List[Dict[str, Any]] = []

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("preflight"), dict) and "ok" in x["preflight"]:
                found.append(x["preflight"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return found


def _reference_pc_reasons(checks: List[Dict[str, Any]]) -> List[str]:
    """A row on the reference PC: every preflight record shows the GPU lock held exclusively (not a
    shared test slot, not an open phase) and PC free mode off."""
    why = []
    if not checks:
        return why   # "no GPU preflight record" is named by validate()
    if not all((c.get("gpulock") or {}).get("exclusive") is True for c in checks):
        why.append("the row did not hold the GPU lock exclusively (tools/gpulock.py, GPULOCK_EXCLUSIVE=1; "
                   "not recorded, a shared slot, or an open phase)")
    if not all((c.get("pc_free_mode") or {}).get("enabled") is False for c in checks):
        why.append("PC free mode was not recorded off (tools/pc_free_mode.json): the owner had not "
                   "released the PC")
    return why


def _row_stops(doc: Any) -> List[Dict[str, Any]]:
    """Every truestar_bench_stop.Row result in a document (it has env_start and raw rounds)."""
    found: List[Dict[str, Any]] = []

    def walk(x):
        if isinstance(x, dict):
            if "env_start" in x and "raw" in x and "rounds_used" in x:
                found.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return found


def _nonempty(v) -> bool:
    if isinstance(v, dict):
        return any(_nonempty(x) for x in v.values())
    if isinstance(v, list):
        return any(_nonempty(x) if isinstance(x, (list, dict)) else True for x in v)
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# Records, not labels: a "tf32" string inside these (a flag value, an argv token, a side's own
# precision) never counts as a row declaring TF32.
_RECORD_KEYS = ("env", "env_start", "env_end", "flags", "benchspec", "gate_env", "preflight", "precision",
                "precision_state", "argv", "truestar_switches", "end_check", "side_precision", "gpu_sample")


def _label_tf32(x: Any) -> bool:
    """A row (or a document without rows) labelled TF32 by its own fields: a key "tf32" that is True,
    or a value "tf32" / "fp32_tf32" (precision, mode), outside the record subtrees; or a
    truestar_bench_stop.Row inside it built with tf32=True."""
    def walk(y):
        if isinstance(y, dict):
            for k, v in y.items():
                if k in _RECORD_KEYS and isinstance(v, (dict, list)):
                    continue
                if isinstance(k, str) and k.lower() == "tf32" and v is True:
                    return True
                if walk(v):
                    return True
            return False
        if isinstance(y, list):
            return any(walk(v) for v in y)
        return isinstance(y, str) and y.lower() in ("tf32", "fp32_tf32")
    if walk(x):
        return True
    return any((r.get("precision") or {}).get("tf32_declared") is True for r in _row_stops(x))


def _flag_records(x: Any, skip_top=()) -> List[Dict[str, Any]]:
    """Every precision flag record inside x: an environment's, a preflight's, a precision_state's."""
    found: List[Dict[str, Any]] = []

    def walk(y, top):
        if isinstance(y, dict):
            for k, v in y.items():
                if top and k in skip_top:
                    continue
                if isinstance(v, dict) and isinstance(v.get("flags"), dict) and v["flags"] and (
                        k in ("env", "env_start", "env_end", "preflight", "precision_state") or v.get("spec_version")):
                    found.append(v["flags"])
                walk(v, False)
        elif isinstance(y, list):
            for v in y:
                walk(v, False)
    walk(x, True)
    return found


def _row_sets(doc: Dict[str, Any]) -> List[List[Any]]:
    return [doc[k] for k in ("rows", "printed_rows") if isinstance(doc.get(k), list)]


def _tf32_reasons(doc: Dict[str, Any]) -> List[str]:
    """R21-H1/H2: TF32 judged per row from real flag values. A row's own label excuses only that row's
    records; a file level record (the harness environment) with TF32 on needs every row labelled. A row
    labelled TF32 whose records show TF32 off ran its torch baseline in IEEE float32 while the
    Truestar side ran TF32 (an unfair row), and a Row whose recorded per side state does not match its
    declaration is named too."""
    why: List[str] = []
    rows = [r for rs in _row_sets(doc) for r in rs if isinstance(r, dict)]
    unreadable = False
    for i, row in enumerate(rows):
        label = _label_tf32(row)
        states = [tf32_state(f) for f in _flag_records(row)]
        if any(s["on"] is True for s in states) and not label:
            why.append("TF32 was on (real flag values) in a row not labelled tf32: pin it off for float32 "
                       "rows or label the row tf32 (Row(tf32=True))")
        if label and states and all(s["on"] is False for s in states):
            why.append("a row labelled tf32 ran with TF32 off in torch (its cuBLAS / cuDNN baseline timed "
                       "IEEE float32 while the Truestar side ran TF32)")
        unreadable |= any(s["on"] is None for s in states)
        for r in _row_stops(row):
            p = r.get("precision")
            if isinstance(p, dict) and p.get("tf32_matches") is False:
                why.append("a Row's recorded TF32 state per side does not match its declaration "
                           f"(declared tf32={p.get('tf32_declared')})")
    top = [tf32_state(f) for f in _flag_records(doc, skip_top=("rows", "printed_rows"))]
    if any(s["on"] is True for s in top):
        excused = bool(rows) and all(_label_tf32(r) for r in rows) if rows else \
            _label_tf32({k: v for k, v in doc.items() if k != "benchspec"})
        if not excused:
            why.append("TF32 was on (real flag values) in the file's environment while not every row is "
                       "labelled tf32: pin it off for float32 rows or label the rows tf32")
    unreadable |= any(s["on"] is None for s in top)
    if unreadable:
        why.append("a TF32 flag record is unreadable or incomplete, so TF32 off is not proven")
    return why


def _has_samples(doc: Any) -> bool:
    def walk(x):
        if isinstance(x, dict):
            if any(_nonempty(x.get(k)) for k in ("raw", "samples", "samples_ms", "rounds")):
                return True
            return any(walk(v) for v in x.values())
        if isinstance(x, list):
            return any(walk(v) for v in x)
        return False
    return walk(doc)


_SAMPLE_KEYS = ("raw", "samples", "samples_ms", "rounds")


def _round_count(v: Any) -> Optional[int]:
    """Rounds in one sample record: a count (int), a list (one entry per round: a round's list of
    steps, or one sample when the list is flat), or {side: rounds} (the fewest of its sides)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, list):
        return len(v)
    if isinstance(v, dict):
        ns = [n for n in (_round_count(x) for x in v.values()) if n is not None]
        return min(ns) if ns else None
    return None


def _fewest_rounds(doc: Any) -> Optional[int]:
    """R21-L16: the fewest raw rounds of any sample record in a document (outside its benchspec
    record); a Row result counts its rounds_used too. None when it has no sample record."""
    counts: List[int] = []

    def walk(x, top):
        if isinstance(x, dict):
            if "raw" in x and isinstance(x.get("rounds_used"), int) and not isinstance(x["rounds_used"], bool):
                counts.append(x["rounds_used"])
            for k in _SAMPLE_KEYS:
                if k in x and _nonempty(x[k]):
                    n = _round_count(x[k])
                    if n is not None:
                        counts.append(n)
            for k, v in x.items():
                if (top and k == "benchspec") or k in _SAMPLE_KEYS:
                    continue
                walk(v, False)
        elif isinstance(x, list):
            for v in x:
                walk(v, False)
    walk(doc, True)
    return min(counts) if counts else None


def _side_raw(v: Any) -> Optional[Any]:
    """A side's raw samples (a list of rounds) from a raw dict value or a side's stats dict."""
    if isinstance(v, dict):
        v = v.get("raw")
    return v if isinstance(v, list) else None


def _side_groups(doc: Any, script: Optional[str]) -> List[Dict[str, Any]]:
    """R21-M11: every row's sides with their raw samples, {side: rounds or None}, outside the
    benchspec record: a ``raw`` dict of sides (a Row result, a case; or {row: {side: rounds}}); a
    dict of per side stats where some side carries ``raw`` (sides with an error count as sides
    without samples); and, for scripts that write one row per side (SIDES row_side), the rows of one
    case grouped together."""
    groups: List[Dict[str, Any]] = []
    spec = SIDES.get(script or "") or {}
    by_case: Dict[Any, Dict[str, Any]] = {}

    def walk(x, top):
        if isinstance(x, dict):
            raw = x.get("raw")
            if isinstance(raw, dict) and raw:
                if all(isinstance(v, dict) for v in raw.values()):
                    groups.extend({k: _side_raw(s) for k, s in v.items()} for v in raw.values())
                else:
                    groups.append({k: _side_raw(v) for k, v in raw.items()})
            sub = [v for v in x.values() if isinstance(v, dict)]
            if sub and any(isinstance(v.get("raw"), list) for v in sub) and \
                    all(isinstance(v.get("raw"), list) or "error" in v or "failed" in v for v in sub):
                groups.append({k: _side_raw(v) for k, v in x.items() if isinstance(v, dict)})
            if spec.get("row_side") and all(k in x for k in spec["row_side"]) and \
                    any(k in x for k in ("raw", "ms", "median_ms", "note", "runs")):
                side = "@".join(str(x[k]) for k in spec["row_side"])
                case = tuple(str(x.get(k)) for k in spec.get("row_group", ()))
                by_case.setdefault(case, {})[side] = _side_raw(x.get("raw"))
            for k, v in x.items():
                if (top and k == "benchspec") or k == "raw":
                    continue
                walk(v, False)
        elif isinstance(x, list):
            for v in x:
                walk(v, False)
    walk(doc, True)
    return groups + list(by_case.values())


def _match(side: str, pats) -> bool:
    return any(fnmatch.fnmatchcase(side, p) for p in pats)


def _missing_sides(doc: Any, scripts) -> List[str]:
    """R21-M11: each row needs raw samples on a measured side and on a side of every required
    baseline class of its kind (SIDES); named per missing class."""
    why: List[str] = []
    for sc in sorted(s for s in scripts if s in SIDES and s in GATE):
        spec, kind = SIDES[sc], GATE[sc]["kind"]
        if spec.get("per_row_kind") and _memory_rows(doc):
            why += _memory_reasons(doc, sc)
            continue
        base_pats = [p for c in REQUIRED[kind] for p in spec.get(c, ())]
        for g in _side_groups(doc, sc):
            have = [s for s, r in g.items() if r and _nonempty(r)]
            missing = []
            meas = spec.get("measured", ())
            if not any((_match(s, meas) and "@other" not in meas) or
                       ("@other" in meas and not _match(s, base_pats)) for s in have):
                missing.append("measured")
            missing += [c for c in REQUIRED[kind] if not any(_match(s, spec.get(c, ())) for s in have)]
            if missing:
                why.append(f"a row has no raw samples for required side(s): {', '.join(missing)} "
                           f"({sc}; sides with samples: {', '.join(sorted(have)) or 'none'})")
                break
    return why


def _memory_rows(doc: Any) -> List[Dict[str, Any]]:
    """The rows of an A2 file: dicts with a ``row_kind`` (outside the benchspec record)."""
    found: List[Dict[str, Any]] = []

    def walk(x, top):
        if isinstance(x, dict):
            if "row_kind" in x:
                found.append(x)
                return
            for k, v in x.items():
                if not (top and k == "benchspec"):
                    walk(v, False)
        elif isinstance(x, list):
            for v in x:
                walk(v, False)
    walk(doc, True)
    return found


def _refused(row: Dict[str, Any]) -> bool:
    r = row.get("refused")
    return isinstance(r, dict) and r.get("code") in MEMORY_REFUSAL_CODES


def _memory_reasons(doc: Any, script: str) -> List[str]:
    """A2 rows: raw samples on the baseline(s) the row's kind requires (MEMORY_ROW_KINDS), on a
    Truestar side unless the row records a budget refusal, and no row whose Truestar result changed
    bits (a recompute or donation must give the bits of the plain program)."""
    spec = SIDES[script]
    why: List[str] = []
    for r in _memory_rows(doc):
        kind = r.get("row_kind")
        label = f"{r.get('case')} B{r.get('batch')} {r.get('budget', '')}".strip()
        if kind not in MEMORY_ROW_KINDS:
            why.append(f"a memory row of unknown kind {kind!r} ({label})")
            continue
        raw = r.get("raw") if isinstance(r.get("raw"), dict) else {}
        have = [s for s, v in raw.items() if isinstance(v, list) and _nonempty(v)]
        missing = [c for c in MEMORY_ROW_KINDS[kind] if not any(_match(s, spec.get(c, ())) for s in have)]
        if not any(_match(s, spec["measured"]) for s in have) and not _refused(r):
            missing.insert(0, "measured")
        if missing:
            why.append(f"a row has no raw samples for required side(s): {', '.join(missing)} ({script}, "
                       f"{kind} memory row {label}; sides with samples: {', '.join(sorted(have)) or 'none'})")
        if r.get("gradients_bitwise_equal_to_no_recompute") is False or \
                (isinstance(r.get("bitwise_equal"), dict) and False in r["bitwise_equal"].values()):
            why.append(f"a memory row's Truestar result is not bitwise equal to the plain program ({label})")
        zero = sorted(s for s in have if _match(s, spec["measured"]) and min(raw[s]) <= 0)
        if zero:
            why.append(f"a Truestar peak of 0 MiB is not a measurement ({label}: {', '.join(zero)})")
        if kind == "recompute" and not _refused(r) and not isinstance(r.get("budget_peak_mib"), (int, float)):
            why.append(f"a recompute row has no budget_peak_mib, its measured peak cannot be checked ({label})")
    for r in _memory_rows(doc):
        k = _memory_key(r)
        if k in MEMORY_EXPECTED_ROWS and r.get("row_kind") != MEMORY_EXPECTED_KIND(k):
            why.append(f"a memory row of the A2 spec has kind {r.get('row_kind')!r}, the spec says "
                       f"{MEMORY_EXPECTED_KIND(k)!r} ({k[1]} B{k[2]})")
    if _memory_rows(doc):
        have_keys = {_memory_key(r) for r in _memory_rows(doc)}
        lost = [k for k in MEMORY_EXPECTED_ROWS if k not in have_keys]
        if lost:
            why.append(f"the file did not run every row of the A2 spec: {len(lost)} of "
                       f"{len(MEMORY_EXPECTED_ROWS)} missing (" + "; ".join(
                           f"{k[0]} {k[1]} B{k[2]}" + (f" {k[3]}" if k[3] else "") for k in lost[:6])
                       + (", ..." if len(lost) > 6 else "") + ")")
    return why


def _memory_key(r: Dict[str, Any]):
    budget = r.get("budget")
    return (r.get("part"), r.get("case"), r.get("batch"), budget if budget else None)


def memory_ratings(doc: Any) -> List[Dict[str, Any]]:
    """Per A2 row: ratio = the best required or present baseline's median peak MiB over the best
    Truestar side's (above 1: Truestar needs less), verdict on RATIO_LINES; a refused budget is LOSS
    with no ratio. ``ms_ratio``: the Truestar side's median time per step over each baseline's, when
    the row times its sides (recompute rows)."""
    import statistics
    spec = SIDES["bench_memory.py"]
    out = []
    for r in _memory_rows(doc):
        raw = {k: v for k, v in (r.get("raw") or {}).items() if isinstance(v, list) and v}
        med = {k: statistics.median(v) for k, v in raw.items()}
        ts = {k: v for k, v in med.items() if _match(k, spec["measured"])}
        bl = {k: v for k, v in med.items() if not _match(k, spec["measured"])}
        row = {"case": r.get("case"), "batch": r.get("batch"), "budget": r.get("budget"),
               "row_kind": r.get("row_kind"), "peak_mib": {k: round(v, 3) for k, v in med.items()}}
        if _refused(r):
            row["refused"] = r["refused"]["code"]
        if not ts or not bl:
            row.update(ratio=None, verdict="LOSS" if _refused(r) or not ts else None,
                       note=(r.get("refused") or {}).get("message") or r.get("error"))
            out.append(row)
            continue
        zero = [k for k in ts if min(raw[k]) <= 0]
        if zero:       # never an automatic WIN: a peak of 0 MiB is a broken measurement
            row.update(ratio=None, verdict=None, note=f"invalid measurement: Truestar peak 0 MiB ({', '.join(zero)})")
            out.append(row)
            continue
        t_side = min(ts, key=ts.get)
        b_side = min(bl, key=bl.get)
        t, b = ts[t_side], bl[b_side]
        ratio = b / t
        lo, hi = RATIO_LINES
        row.update(truestar_side=t_side, baseline_side=b_side, ratio=ratio,
                   verdict="LOSS" if ratio < lo else "WIN" if ratio >= hi else "TIE")
        cap = r.get("budget_peak_mib")
        if r.get("row_kind") == "recompute" and isinstance(cap, (int, float)):
            worst = max(max(raw[k]) for k in ts)
            row["budget_peak_mib"] = round(cap, 3)
            if worst > cap:   # the planner's plan fit, the measured peak did not: the budget was not met
                row.update(verdict="LOSS", note=f"measured peak {worst:.2f} MiB over the budget {cap:.2f} MiB")
        ms = {k: statistics.median(v) for k, v in (r.get("ms_raw") or {}).items() if isinstance(v, list) and v}
        if t_side in ms:
            row["ms"] = {k: round(v, 3) for k, v in ms.items()}
            row["ms_ratio"] = {k: round(ms[t_side] / v, 3) for k, v in ms.items() if k in bl and v > 0}
        out.append(row)
    return out


def memory_summary(doc: Any) -> Optional[Dict[str, Any]]:
    """memory_ratings of an A2 file with its WIN / TIE / LOSS counts (None for other files)."""
    if not _memory_rows(doc):
        return None
    rows = memory_ratings(doc)
    count = {v: sum(r["verdict"] == v.upper() for r in rows) for v in ("win", "tie", "loss")}
    return {"rows": rows, **count, "unrated": sum(r["verdict"] is None for r in rows)}


def _memory_lines(summary: Dict[str, Any]) -> List[str]:
    out = [f"A2 memory: {len(summary['rows'])} rows, {summary['win']} WIN / {summary['tie']} TIE / "
           f"{summary['loss']} LOSS" + (f", {summary['unrated']} unrated" if summary["unrated"] else "")]
    for r in summary["rows"]:
        ratio = f"{r['ratio']:.3f}" if r.get("ratio") is not None else "-"
        extra = (f" refused {r['refused']}" if r.get("refused") else "") + (f" ({r['note']})" if r.get("note") else "")
        out.append(f"  {r['verdict'] or 'UNRATED':5s} {ratio:>7s}  {r['case']} B{r['batch']}"
                   + (f" {r['budget']}" if r.get("budget") else "") + extra)
    return out


_ERROR_KEYS = ("error", "failed")
# R21-L21 for files written before fa2_not_available existed: an attention run header's fa2_error
# that only says flash_attn is missing, or torch has no kernel, is "not available", not an arm error
_UNAVAILABLE_KEYS = ("fa2_error",)


def _unavailable_text(v: str) -> bool:
    return v.startswith(("ModuleNotFoundError", "ImportError")) or "No available kernel" in v


def _arm_errors(doc: Any) -> List[str]:
    """R21-M11: an arm (side) that recorded an error ("error" / "failed" / "*_error" with a text)
    anywhere in the rows, outside the benchspec record."""
    found: List[str] = []

    def walk(x, top):
        if isinstance(x, dict):
            for k, v in x.items():
                if top and k == "benchspec":
                    continue
                if isinstance(k, str) and (k in _ERROR_KEYS or k.endswith("_error")) and isinstance(v, str) and v \
                        and not (k in _UNAVAILABLE_KEYS and _unavailable_text(v)):
                    found.append(f"{k}: {v[:120]}")
                walk(v, False)
        elif isinstance(x, list):
            for v in x:
                walk(v, False)
    walk(doc, True)
    return found


def _run_starts(doc: Any) -> List[Dict[str, Any]]:
    """The start of the run before any of the bench's own work: the harness's env_start (and a
    document level env_start). A row's own env_start inside its measurement records (a Row's, a
    case's) can be taken while the bench itself still loads the GPU (the attention bench's bwd Row
    starts right after its fwdbwd Row: 96 to 100% there, 0 to 4% in that Row's preflight), so a row's
    start is judged by its gate preflight (checked in validate), never by those records."""
    out: List[Dict[str, Any]] = []
    if isinstance(doc, dict):
        spec = doc.get("benchspec") if isinstance(doc.get("benchspec"), dict) else {}
        for e in (spec.get("env_start"), doc.get("env_start")):
            if isinstance(e, dict) and e.get("gpu"):
                out.append(e)
    return out


def _refused_rows(doc: Any) -> List[str]:
    """Strings in a result (outside its benchspec record) that show a case refused by the gate in a
    child process: "exit code 69", "exit status 69", or the refusal message itself (R21-M3)."""
    import re
    pat = re.compile(rf"(exit (code|status) {REFUSE_EXIT}\b)|(non-zero exit status {REFUSE_EXIT}\b)|"
                     + re.escape(REFUSE_MARK))
    found: List[str] = []

    def walk(x, top):
        if isinstance(x, dict):
            for k, v in x.items():
                if not (top and k == "benchspec"):
                    walk(v, False)
        elif isinstance(x, list):
            for v in x:
                walk(v, False)
        elif isinstance(x, str) and pat.search(x):
            found.append(x[:200])
    walk(doc, True)
    return found


def _run_reasons(doc: Dict[str, Any], spec: Dict[str, Any], envs, checks) -> List[str]:
    """The harness record (scripts/bench_run.py --result): written in this run, the end of run check,
    and a per case preflight in scripts that time rows without Row (R21-M1, R21-M2)."""
    why: List[str] = []
    if "preflight" not in spec:        # benchspec.stamp() of a script run outside the harness
        return why
    gpu = any(e.get("gpu") for e in envs)
    nonce = spec.get("run_nonce")
    if not nonce or spec.get("result_written_this_run") is not True:
        why.append("the harness record does not show the result file written in this run (run nonce and "
                   "file time): a stale or older file")
    else:
        for e in envs:
            got = (e.get("truestar_switches") or {}).get(NONCE_ENV)
            if got is not None and got != nonce:
                why.append("rows from another harness run (their run nonce differs from the file's)")
                break
    if gpu:
        ec = spec.get("end_check")
        if not isinstance(ec, dict):
            why.append("no end of run check (busy GPU or another process at the end is not ruled out)")
        elif ec.get("ok") is not True:
            who = ", ".join(f"{h.get('name')} pid {h.get('pid')}" for h in ec.get("other_holders") or [])
            why.append(f"at the end of the run the GPU was busy or shared (util {ec.get('util_pct')}%"
                       + (f", other process: {who}" if who else "") + ")")
        g = GATE.get(spec.get("script") or "")
        if g is not None and g.get("stamp") == "wrapper" and g.get("kind") != "cpu" and \
                not any("case" in c for c in checks):
            why.append(f"{spec.get('script')} times rows without Row and recorded no per case preflight "
                       "(benchspec.gate_case)")
    return why


_ENGINE_SIDE_FIELDS = ("method", "methods", "side", "sides", "engine", "arm", "baseline", "tool", "tools")


def _names_engine(text: str, engine: str) -> bool:
    return re.search(r"(?i)(?<![a-z0-9])" + re.escape(engine) + r"(?![a-z0-9])", text) is not None


def _engine_use_and_versions(doc: Any, engine: str):
    """(the document names an `engine` side, the versions it records for it). A side is a value of a
    field in _ENGINE_SIDE_FIELDS that names the engine, or a key naming it that holds samples (a list
    or an object); a version is a non empty string under the engine's own key (environment()) or under
    ENGINE_version (a row's own record)."""
    used, versions = False, set()

    def walk(x):
        nonlocal used
        if isinstance(x, dict):
            for k, v in x.items():
                ks = str(k)
                if ks in (engine, f"{engine}_version") and isinstance(v, str):
                    if v.strip():
                        versions.add(v.strip())
                    continue
                if isinstance(v, (list, dict)) and _names_engine(ks, engine):
                    used = True
                if ks in _ENGINE_SIDE_FIELDS:
                    vals = v if isinstance(v, list) else [v]
                    if any(isinstance(t, str) and _names_engine(t, engine) for t in vals):
                        used = True
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    return used, versions


def _engine_reasons(doc: Any) -> List[str]:
    """04-35: a file timed against an engine of ENGINE_VERSION_KEYS records which version it ran."""
    why = []
    for engine in ENGINE_VERSION_KEYS:
        used, versions = _engine_use_and_versions(doc, engine)
        if used and not versions:
            why.append(f"a {engine} baseline side without the {engine} version (1.0 changed its seed "
                       f"behaviour; environment() records '{engine}' when the process loaded it, a row "
                       f"may carry '{engine}_version')")
    return why


def validate(doc: Dict[str, Any]) -> List[str]:
    """Reasons a result document is not quotable; an empty list means QUOTABLE (module docstring)."""
    why: List[str] = []
    if not isinstance(doc, dict):
        return [f"not one JSON object (a bare {type(doc).__name__}): rows belong in a list field of "
                "one object (scripts/bench_run.py --result writes that)"]
    envs = _envs(doc)
    if not envs:
        return ["no environment record (the script did not stamp it: benchspec.stamp or "
                "truestar_bench_stop.Row)"]
    commits = {e.get("git_commit") for e in envs}
    if len(commits) > 1:
        why.append(f"rows from more than one commit: {sorted(c or '?' for c in commits)}")
    for e in envs:
        if e.get("git_dirty"):
            why.append("measured on a tree with uncommitted changes")
            break
    if not _has_samples(doc):
        why.append("no raw samples or rounds in the file")
    else:
        fewest = _fewest_rounds(doc)
        if fewest is not None and fewest < MIN_ROUNDS:   # R21-L16, every bench kind
            why.append(f"too few rounds: a row has {fewest} raw rounds (at least {MIN_ROUNDS} for a quoted row)")
    flags =[e.get("flags") or {} for e in envs]
    if not any(flags):
        why.append("precision flags not recorded")
    why += _tf32_reasons(doc)
    # the script and its required baselines
    spec = doc.get("benchspec") if isinstance(doc, dict) else None
    scripts = {e.get("script") for e in envs if e.get("script")}
    if isinstance(spec, dict) and spec.get("script"):
        scripts.add(spec["script"])
    if not scripts:
        why.append("no script recorded, so its required baselines cannot be checked")
    for sc in sorted(scripts):
        g = GATE.get(sc)
        if g is None:
            why.append(f"{sc} is not a gate script (benchspec.GATE): a study, PROVISIONAL by the spec")
            continue
        gaps = [k for k, v in g["covers"].items() if isinstance(v, GAP)]
        if gaps:
            why.append(f"{sc} does not run required baselines: {', '.join(gaps)}")
    if _has_samples(doc):
        why += _missing_sides(doc, scripts)      # R21-M11
    errs = _arm_errors(doc)
    if errs:
        why.append(f"an arm recorded an error, so its row is not complete ({errs[0]})")
    gpu = [e for e in envs if e.get("gpu")]
    if gpu:
        for e in gpu:
            lock = e.get("clock_lock_mhz")
            ref = REFERENCE_LOCK_MHZ.get(e["gpu"])
            if lock is None:
                why.append("clock lock not declared (TRUESTAR_BENCH_CLOCK_LOCK_MHZ)")
                break
            target = ref["reads"] if ref is not None else lock
            if ref is not None and lock not in (ref["set"], ref["reads"]):
                why.append(f"declared lock {lock:g} MHz is not this GPU's reference lock "
                           f"({ref['set']:g} set, reads {ref['reads']:g} MHz)")
                break
            sm = (e.get("gpu_sample") or {}).get("sm_mhz")
            if sm is None or abs(sm - target) > CLOCK_BAND_MHZ:
                why.append(f"sampled SM clock {sm} MHz is not the locked {target:g} MHz "
                           f"(band {CLOCK_BAND_MHZ:g} MHz)")
                break
        if any(e["gpu"] in REFERENCE_PC_GPUS for e in gpu):
            why += _reference_pc_reasons(_preflights(doc))
        for e in _run_starts(doc):
            u = (e.get("gpu_sample") or {}).get("util_pct")
            if u is not None and u > IDLE_UTIL:
                why.append(f"GPU {u:g}% busy at the start of a row (idle is at most {IDLE_UTIL}%)")
                break
        # R21-M1: the end of the run too (the harness samples after the script, its own load drained)
        for e in (x for x in _envs(doc, ("env_end",)) if x.get("gpu")):
            u = (e.get("gpu_sample") or {}).get("util_pct")
            if u is not None and u > IDLE_UTIL:
                why.append(f"GPU {u:g}% busy at the end of the run (idle is at most {IDLE_UTIL}%): "
                           "something else ran during it")
                break
        for e in gpu:
            missing = [k for k in ("torch", "triton", "driver") if not e.get(k)]
            if missing:
                why.append(f"versions not recorded: {', '.join(missing)}")
                break
    checks = _preflights(doc)
    if not checks:
        why.append("no GPU preflight record (the row did not start through the gate: "
                   "scripts/bench_run.py --result)")
    elif not all(c.get("ok") is True for c in checks):
        why.append("a preflight refused the GPU (busy or shared) yet rows were written")
    elif any(c.get("gpu") is not False and ((c.get("util_pct") is None or c["util_pct"] > IDLE_UTIL)
                                            or c.get("other_holders")) for c in checks):
        why.append(f"a preflight record does not show an idle GPU (at most {IDLE_UTIL}%) with no other process")
    if checks and any(not isinstance(r.get("preflight"), dict) for r in _row_stops(doc)):
        why.append("a Row started without its own preflight (not inside the gate)")
    if isinstance(spec, dict):
        why += _run_reasons(doc, spec, envs, checks)
    if _refused_rows(doc):
        why.append(f"a row records a refused case (exit code {REFUSE_EXIT}): the GPU was busy or shared "
                   "during the run")
    status = spec.get("exit_status") if isinstance(spec, dict) else None
    if status not in (None, 0):
        why.append(f"the script exited with status {status}")
    why += _engine_reasons(doc)
    if any(e.get("verify_mode", "first") != "first" for e in envs):
        why.append("TRUESTAR_VERIFY is not the default 'first' (user mode is required for quoted rows)")
    return sorted(set(why))


def _load(path: str) -> Any:
    """A result file, with its bench_run.py sidecar (NAME.spec.json) merged in when one exists."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    side = os.path.splitext(path)[0] + ".spec.json"
    if side != path and os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            extra = json.load(f)
        doc = {"result": doc, **extra} if not isinstance(doc, dict) else {**doc, **extra}
    return doc


def _load_checked(path: str):
    """(document, reasons): validate() of the file, and a file that is not one JSON object (JSON
    lines, a bare list, invalid JSON) is named as such whatever its sidecar holds."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except ValueError as exc:
        return None, [f"not one JSON object (JSON lines or invalid JSON: {exc.msg} at line {exc.lineno})"]
    if not isinstance(raw, dict):
        return raw, validate(raw)
    doc = _load(path)
    return doc, validate(doc)


# An absolute path on the machine that ran the pass, as a TRUESTAR_ switch or a log line may record it:
# any drive letter path (either slash style) and any /home/, /srv/ or /Users/ path, up to the closing
# JSON quote or the end of the line, spaces included (a Windows user folder holds the owner's name,
# a user folder under the Users folder of a drive). The published folder ships in the public tree, so
# publish() writes each such path as LOCAL_PATH and counts it in INDEX.json. In a JSON file a
# backslash is escaped, so the path runs to the closing quote either way.
LOCAL_PATH_RE = re.compile(r"(?:(?<![A-Za-z0-9/])[A-Za-z]:[\\/]|(?<![A-Za-z0-9_.-])/(?:home|srv|Users)/)"
                           r"[^\"\r\n]*")
LOCAL_PATH = "<local path>"
# names that never ship in a published folder (R21-M14): the public author's first name plus, read on
# the machine that publishes, its login name, home folder name and git user name; TRUESTAR_PUBLISH_DENY
# adds more (comma separated). Matched case blind at the start of a word.
PUBLISH_DENY_ENV = "TRUESTAR_PUBLISH_DENY"


def publish_deny_names() -> List[str]:
    import getpass
    names = {"Sharven"}
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    names.add(os.path.basename(os.path.expanduser("~").rstrip("/" + chr(92))))
    names.update(_git("config", "user.name").split())
    names.update(x.strip() for x in os.environ.get(PUBLISH_DENY_ENV, "").split(","))
    # generic account names of servers and CI runners name nobody (and "Ubuntu" is an OS name)
    generic = {"root", "ubuntu", "runner", "user", "admin", "administrator", "ec2-user", "debian"}
    return sorted(n for n in names if len(n) >= 3 and n.lower() not in generic)


def redact_local_paths(text: str):
    """(text with every local absolute path written as LOCAL_PATH, how many were replaced). Only the
    path inside a JSON string changes, so a JSON file stays valid JSON with the same numbers."""
    return LOCAL_PATH_RE.subn(LOCAL_PATH, text)


def private_names(text: str, names: List[str]) -> List[str]:
    """The names of `names` that occur in `text` (case blind, at the start of a word)."""
    return [n for n in names if re.search(r"(?i)(?<![A-Za-z0-9])" + re.escape(n), text)]


def _read_redacted(src: str):
    """(text or bytes, paths redacted, is_text)."""
    try:
        with open(src, encoding="utf-8") as f:
            text = f.read()
    except UnicodeDecodeError:
        with open(src, "rb") as f:
            return f.read(), 0, False
    text, n = redact_local_paths(text)
    return text, n, True


def publish(label: str, files: List[str], root: Optional[str] = None) -> str:
    """Copy result files into results/bench/<label>/ with their verdicts in INDEX.json and INDEX.md.
    The folder ships in the public tree as it is (the README's test_readme_claims reads INDEX.json
    there), so local absolute paths in the copies are written as LOCAL_PATH ("redacted" counts them),
    and a file that would still ship a name of publish_deny_names() is refused before anything is
    written (ValueError naming the file and the name)."""
    root = root or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "results", "bench")
    out = os.path.join(root, label)
    index, shipped = [], {}
    for p in files:
        doc, why = _load_checked(p)
        name = os.path.basename(p)
        body, redacted, is_text = _read_redacted(p)
        shipped[name] = body
        spec = doc.get("benchspec", {}) if isinstance(doc, dict) else {}
        index.append({"file": name, "script": spec.get("script"), "verdict":
                      "QUOTABLE" if not why else "PROVISIONAL", "reasons": why,
                      "gaps": (spec.get("gate") or {}).get("gaps", {}), "redacted": redacted})
        mem = memory_summary(doc)
        if mem is not None:     # A2: the per row verdicts, refusals as LOSS rows
            index[-1]["memory"] = mem
    lines = [f"# Benchmark rows {label}", "", "Spec: docs/BENCHMARKING.md (version "
             f"{SPEC_VERSION}). Raw rows as the scripts wrote them.", "",
             "| file | script | verdict | reasons | baselines not run |", "|---|---|---|---|---|"]
    for r in index:
        gaps = "; ".join(f"{k}: {v}" for k, v in r["gaps"].items())
        lines.append(f"| {r['file']} | {r['script'] or ''} | {r['verdict']} | "
                     f"{'; '.join(r['reasons'])} | {gaps} |")
    for r in index:
        if "memory" in r:
            m = r["memory"]
            lines += ["", f"## {r['file']}: A2 memory, {m['win']} WIN / {m['tie']} TIE / {m['loss']} LOSS", "",
                      "| group | case | batch | budget | verdict | ratio | Truestar side | baseline side | note |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for x in m["rows"]:
                note = "; ".join(t for t in ((f"refused {x['refused']}" if x.get("refused") else ""),
                                             x.get("note") or "") if t)
                lines.append(f"| A2 memory | {x['case']} | {x['batch']} | {x.get('budget') or ''} | "
                             f"{x['verdict'] or 'UNRATED'} | "
                             f"{'' if x.get('ratio') is None else format(x['ratio'], '.3f')} | "
                             f"{x.get('truestar_side', '')} | {x.get('baseline_side', '')} | {note} |")
    shipped["INDEX.json"] = redact_local_paths(json.dumps(
        {"spec_version": SPEC_VERSION, "label": label, "files": index}, indent=1))[0]
    shipped["INDEX.md"] = redact_local_paths("\n".join(lines) + "\n")[0]
    deny = publish_deny_names()
    bad = {}
    for name, body in shipped.items():
        text = body if isinstance(body, str) else body.decode("latin-1")
        found = private_names(text, deny) + private_names(name, deny)
        if found:
            bad[name] = sorted(set(found))
    if bad:
        raise ValueError(f"publish {label}: refused, these files would ship a private name: {bad}; "
                         "remove it from the source files and publish again (nothing was written)")
    os.makedirs(out, exist_ok=True)
    for name, body in shipped.items():
        if isinstance(body, str):
            with open(os.path.join(out, name), "w", encoding="utf-8", newline="") as f:
                f.write(body)
        else:
            with open(os.path.join(out, name), "wb") as f:
                f.write(body)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", action="store_true", help="print the environment record")
    ap.add_argument("--check", nargs="+", metavar="FILE", help="validate result files")
    ap.add_argument("--publish", nargs="+", metavar=("LABEL", "FILE"),
                    help="copy result files into results/bench/LABEL with their verdicts")
    a = ap.parse_args(argv)
    if a.env:
        print(json.dumps(environment(), indent=1))
    if a.check:
        bad = 0
        for pattern in a.check:
            for p in sorted(glob.glob(pattern)) or [pattern]:
                doc, why = _load_checked(p)
                print(f"{'QUOTABLE' if not why else 'PROVISIONAL'} {p}" + "".join(f"\n  - {w}" for w in why))
                mem = memory_summary(doc)
                if mem is not None:
                    print("\n".join(_memory_lines(mem)))
                bad += bool(why)
        return 1 if bad else 0
    if a.publish:
        if len(a.publish) < 2:
            ap.error("--publish needs a label and at least one file")
        files = [p for pat in a.publish[1:] for p in (sorted(glob.glob(pat)) or [pat])]
        print(publish(a.publish[0], files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
