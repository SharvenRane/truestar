"""Every TRUESTAR_* environment switch Truestar reads, in one table (docs/SWITCHES.md).

Each entry gives the default, the values it takes, what it does to the bits of a result, its kind
and the module that owns it. ``scripts/gen_switches.py`` writes docs/SWITCHES.md from this table and
the read sites it finds in ``src/truestar``; ``tests/test_switches.py`` fails when a TRUESTAR_ name
in the source is missing here, when an entry here is no longer in the source, or when the doc is
out of date. Standard library only: importing it imports nothing else.

Bits, the question a user asks first ("does setting this change my numbers?"):

* ``same``: the outputs keep their bits; only speed, memory, launches or where work runs change.
  The reason is in the entry (a docstring or a test that shows it).
* ``other``: the outputs can take other bits (another kernel, another order of a sum, another
  library). A compiled program is still checked against float64 on its first call either way.
* ``unproven``: it changes which kernels run and nothing yet shows the bits stay the same; treat it
  as ``other`` until a test says so.
* ``checks``: it changes what verification does (when, where, how strict, how much memory), not
  what a program computes. Turning a check off means a wrong result is no longer refused.
* ``none``: a path, a tool location or process setup, outside any computation.

Kinds: ``user`` (a setting a user may need), ``measure`` (a hook to time or bisect one part against
the old path; candidates for removal), ``temporary`` (a vendor path kept only as a baseline, with a
queue item to remove it), ``internal`` (Truestar sets it for its own worker processes), ``file`` (a
file name Truestar looks for, not an environment variable), ``bench`` (read or set by the benchmark
harness under ``scripts/``, never by the package; its owner is a path from the repository root). A
bench name is listed so that a process started inside a bench run, whose environment carries the
harness's TRUESTAR_BENCH_ bookkeeping, has no unknown name in the kernel set gate.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

BITS = ("same", "other", "unproven", "checks", "none")
KINDS = ("user", "measure", "temporary", "internal", "file", "bench")
BENCH_PREFIX = "TRUESTAR_BENCH_"   # every name the benchmark harness under scripts/ reads or sets
NAME = re.compile(r"TRUESTAR_[A-Z0-9_]*[A-Z0-9]")


@dataclass(frozen=True)
class Switch:
    """One TRUESTAR_* switch: its default, values, effect on the bits, kind, owner module and effect."""
    default: str
    values: str
    bits: str
    kind: str
    owner: str
    effect: str


S = Switch
SWITCHES: Dict[str, Switch] = {
    # ---------------------------------------------------------------- verification
    "TRUESTAR_VERIFY": S(
        "first", "first, all, first+project, 0, off", "checks", "user", "kernel/verify.py",
        "When a compiled program and its kernels are checked against float64: the first call per shape "
        "signature, every call (refused inside graphed()), or never (0, debugging only). first+project "
        "(opt in): the first call's large contractions by the projection prefilter, which defers to the "
        "full check when it cannot accept, and every later call's matmuls and recomputes checked by "
        "projection and digest (docs/GEMM_VERIFY.md)."),
    "TRUESTAR_VERIFY_DEVICE": S(
        "auto", "auto, gpu, cpu", "checks", "user", "kernel/verify.py",
        "Where the float64 reference of a GPU kernel runs. Same math, tolerances and schedule on "
        "either side; only the time and the memory used differ."),
    "TRUESTAR_VERIFY_GPU_MB": S(
        "the device's free memory less max(1024 MB, 10% of total)", "MB", "checks", "user",
        "compiler/runtime.py",
        "A region check whose float64 working set is larger than this stays on the CPU. Unset, the cap "
        "follows what the GPU has free at the check (its unused torch cache included) less a reserve."),
    "TRUESTAR_VERIFY_FAULTS": S(
        "unset", "unset, raise", "checks", "user", "compiler/runtime.py",
        "A crash inside a derivation, cut verdict, float32 reference or decision replay is named as TS1655 "
        "(a warning, the verdict falls back as without that evaluation); raise turns it into an error."),
    "TRUESTAR_VERIFY_HEADROOM_MB": S(
        "unset", "MB", "checks", "user", "compiler/runtime.py",
        "Unset: a training step's checks may raise its GPU peak by at most 64 MB (or 15% of that peak, "
        "whichever is larger); any other call's checks may use the GPU's free memory less max(1 GB, 10% "
        "of the card), released when the check ends, and a check that runs out of GPU memory runs on "
        "the CPU. Set: every call's checks may raise the program's peak by at most this (or 15%), the "
        "strict rule before 2026-11-29 (default then 512). Same float64 math either way."),
    "TRUESTAR_VERIFY_F64": S(
        "native", "native, sliced, crt", "checks", "user", "kernel/reference.py",
        "On CUDA, large float64 reference contractions run as the sliced or CRT float64 matmul on "
        "int8 tensor cores, proven at least as accurate as native float64 (docs/SLICED_F64.md)."),
    "TRUESTAR_VERIFY_PROJECT": S(
        "off", "off, shadow, accept", "checks", "user", "kernel/projcheck.py",
        "The projection prefilter of a GEMM kernel's first call check (docs/VERIFY_COST.md, Projection "
        "checks). shadow runs it and records its decision and cost, the full float64 check always runs; "
        "accept also skips the kernel's own float64 reference where the exact modular check proves an "
        "integer valued GEMM exact (miss probability below 2**-121), the program's region and end to "
        "end float64 checks still run. Float GEMMs always defer."),
    "TRUESTAR_VERIFY_PROJECT_K": S(
        "8", "integer, at least 1", "checks", "user", "kernel/projcheck.py",
        "Projections per float projection check (the column blocks of the sign matrix)."),
    "TRUESTAR_VERIFY_PROJECT_SEED": S(
        "0", "integer", "checks", "user", "kernel/projcheck.py",
        "Seed of the random vectors of the projection prefilter, mixed with the kernel name and shape."),
    "TRUESTAR_VERIFY_SAMPLE": S(
        "0", "rate in [0, 1]", "checks", "user", "kernel/projcheck.py",
        "Share of later calls of a verified GEMM kernel that get the float projection check; an "
        "inconsistent projection runs the full float64 check on that call. 0 checks no later call."),
    "TRUESTAR_VERIFY_SAMPLE_SEED": S(
        "0", "integer", "checks", "user", "kernel/projcheck.py",
        "Seed that picks the sampled later calls (with the kernel's key) and draws their vectors."),
    "TRUESTAR_CHECKSUMS": S(
        "off", "off, gemm, tripwires, all", "checks", "user", "kernel/checksums.py",
        "Every later call of a GEMM kernel gets row and column checksums, and of a softmax or layer "
        "norm kernel a tripwire, each with a tolerance derived from a stated arithmetic premise; a "
        "breach refuses the call (TS2310 to TS2312). Reads inputs and outputs only: no output bit changes."),
    "TRUESTAR_RECOMPUTE_HASH": S(
        "0", "0, 1", "checks", "user", "compiler/runtime.py",
        "Later calls of a program with recompute steps hash every recomputed value and the stored value "
        "it replaces and refuse a difference (TS1950); the first call compares them bitwise anyway."),
    "TRUESTAR_VERIFY_BIAS": S(
        "on", "on, warn, off", "checks", "user", "kernel/verify.py",
        "The systematic bias test of a kernel's error (TS960, docs/BIAS.md): refuse, warn, or skip."),
    "TRUESTAR_BIAS_LOG": S(
        "unset", "file path", "none", "measure", "kernel/verify.py",
        "Appends one JSON line per output the bias test looked at (for false positive studies)."),
    "TRUESTAR_CHECK_BOUND": S(
        "on", "on, off", "checks", "user", "checkbound.py",
        "truestar check: judge each replayed leaf module within the fixed floors also by the "
        "derived per element and per slice bound of a correct kernel (TS017), or skip that test."),
    "TRUESTAR_CHECK_KEEP64": S(
        "on", "on, off", "checks", "user", "check.py",
        "truestar check: keep the float64 reference in float64 through the model's own narrowing "
        "casts (TS018), or let them round it as before."),
    "TRUESTAR_VERIFY_NOISE": S(
        "exact", "exact, fast", "checks", "user", "tolerance.py",
        "The CPU error model noise: torch's serial generator, or counter keyed PCG64 streams on "
        "several threads (other draws of the same distribution, so a bar can move slightly)."),
    "TRUESTAR_VERIFY_NOISE_THREADS": S(
        "0 (automatic)", "integer", "same", "user", "tolerance.py",
        "Threads for VERIFY_NOISE=fast; the draws are the same for a seed whatever the count."),
    "TRUESTAR_VERIFY_PREFETCH_MB": S(
        "64", "MB, 0 off", "same", "user", "tolerance.py",
        "CPU noise drawn ahead of the error model run, so the draws overlap the runs."),
    "TRUESTAR_VERIFY_OFFLOAD": S(
        "auto", "auto, 1, 0", "same", "user", "tolerance.py",
        "Where a CUDA derivation keeps the tensors it holds across runs. auto: on the device when the "
        "whole derivation fits (decided from the reference run's measured peak), else on the host, "
        "one output at a time; 1: always the host; 0: always the device. The same IEEE arithmetic, so "
        "the same sigma."),
    "TRUESTAR_VERIFY_RESERVE_MB": S(
        "1024", "MB", "checks", "user", "tolerance.py",
        "Host memory the tolerance derivation leaves free; below it the check stops by name before "
        "the process faults (TS1650)."),
    "TRUESTAR_VERIFY_GROUP_MB": S(
        "unset (from the host memory left)", "MB", "checks", "user", "tolerance.py",
        "Output group size of a CPU derivation done one output group at a time; unset, groups are made "
        "only when four float64 copies of all outputs do not fit the host or its cgroup limit (same "
        "reports per output)."),
    "TRUESTAR_VERIFY_MEM_MB": S(
        "unset (no budget)", "MB", "checks", "user", "tolerance.py",
        "A cap on how much the process may grow while a tolerance is derived (TS1650)."),
    "TRUESTAR_VERIFY_MEMO_MB": S(
        "1024", "MB", "checks", "user", "tolerance.py",
        "Memory for float64 values kept between regions of one check (at most a quarter of free "
        "device memory on CUDA)."),
    "TRUESTAR_VERIFY_BLOCK_MB": S(
        "256", "MB, at least 1", "checks", "user", "tolerance.py",
        "The float64 working set of one sigma block; the same numbers as one tile, in less memory."),
    "TRUESTAR_VERIFY_FUSED": S(
        "1", "0 or 1", "checks", "user", "tolerance.py",
        "1: the partial sum bound's elementwise passes run as one numba pass (tolerance_fused.py, same "
        "bits, checked once per process); 0: the torch expressions."),
    "TRUESTAR_VERIFY_COMMIT_RESERVE_MB": S(
        "768", "MB", "checks", "user", "kernel/verify.py",
        "Windows commit memory the CPU check leaves free before it stops by name."),
    "TRUESTAR_SENTINELS": S(
        "off", "nan, inf, overflow, div, all", "checks", "user", "compiler/executor.py",
        "Compiled in runtime checks on every call (docs/COMPILER.md, Sentinels). They also turn view "
        "fusion off, since an overflow check sits on the store view fusion would remove."),
    # ---------------------------------------------------------------- compiler plan
    "TRUESTAR_GRAPHS": S(
        "auto", "auto, off", "same", "user", "compiler/runtime.py",
        "Automatic CUDA graph replay from the second call at a signature, each replay checked bitwise "
        "against the verified call it was recorded after; a call with a planned working set over 1 GB stays "
        "ordinary."),
    "TRUESTAR_VIEW_FUSION": S(
        "1", "1, 0, all", "same", "user", "compiler/lower.py",
        "Cat, slice, reshape, permute and expand of an elementwise value read inside the kernel that "
        "uses them (CUDA; all: also CPU). Measured bitwise against the unfused Llama step on "
        "2026-11-28 with the reordering parts off."),
    "TRUESTAR_ROW_FUSION": S(
        "0", "0, 1", "other", "user", "compiler/lower.py",
        "Turns on the fusion parts that move a row reduction into a kernel with other work; measured "
        "to change the bits of RMSNorm weight gradients, so off by default."),
    "TRUESTAR_FUSE_SKIP": S(
        "unset", "cat, views, rnd, reduce_inline, reduce_same, reduce_vec, epi_round, rows, rows_same, rowonly_same, rowonly, rowpairs, pairs, redpairs, rowbundles, normfold, normtwin, foldinline, poolwin, winrecomp, chanrecomp, actcl, cotcl, reduce_same16, clrecomp", "same",
        "measure",
        "compiler/lower.py",
        "Leaves the named fusion parts out, to bisect which part a difference comes from (part of the "
        "program record key)."),
    "TRUESTAR_WGRAD_STREAM": S(
        "1", "1, 0", "same", "measure", "compiler/runtime.py",
        "Runs the convolution weight gradients and the updates that read them on a second CUDA "
        "stream, overlapping the input gradient chain. The same launches on the same operands; "
        "bitwise on against off on the resnet18 AMP train steps (tests/test_act_channels_last.py)."),
    "TRUESTAR_ROW_OUTPUTS": S(
        "1", "1, 0, all, update", "same", "user", "compiler/lower.py",
        "Kernels that store a row statistic next to their outputs per element (CUDA; all: also CPU). "
        "Bitwise on against off on a Llama training step, CUDA and CPU (tests/test_switch_bits.py)."),
    "TRUESTAR_MULTI_OUTPUT": S(
        "1", "1, 0, all", "same", "user", "compiler/lower.py",
        "Kernels with several outputs instead of one kernel per stored value (CUDA, and CPU with "
        "TRUESTAR_CPU_TILE on: one loop nest for an optimizer update; all: also CPU with it off). "
        "Bitwise on against off on a Llama training step, CUDA and CPU (tests/test_switch_bits.py)."),
    "TRUESTAR_ATTENTION_LSE": S(
        "1", "1, 0", "other", "user", "compiler/lower.py",
        "The attention forward stores its log sum exp for the compiled backward (CUDA). The backward "
        "then rounds differently: loss and gradients within 3.7e-9 of off (tests/test_switch_bits.py)."),
    "TRUESTAR_RECOMPUTE_CHEAP": S(
        "1", "1, 0", "same", "user", "compiler/lower.py",
        "A cheap elementwise value read by several kernels is computed again in each (GPU); the same "
        "float32 operations on the same operands."),
    "TRUESTAR_DECODE_FUSION": S(
        "twin", "1, all, 0, none, twin, norm", "other", "user", "kernel/triton_backend.py",
        "Decode step fusions on CUDA: twin contractions in one kernel, and the RMSNorm row statistic "
        "as a prologue of the projections (norm, slower, opt in). twin (the default) keeps the bits of "
        "0; norm and all change them at 8 rows and more, within 1e-6 (tests/test_switch_bits.py)."),
    "TRUESTAR_WGRAD_UPDATE": S(
        "1", "1, 0", "same", "user", "compiler/lower.py",
        "The optimizer update of a weight runs in the epilogue of the kernel that computes its gradient "
        "(CUDA, with the fpstrict stage hook); the bits of the separate kernels (tests/test_wgrad_update.py)."),
    "TRUESTAR_WGRAD_FUSE_MAX_K": S(
        "16384", "an integer, 0", "same", "measure", "compiler/lower.py",
        "From this many summed terms a 16 bit weight gradient product keeps its own kernel and its "
        "optimizer update runs after it (the fused epilogue holds the product to a small tile); 0 keeps "
        "every update in the product's epilogue. The bits of the fused kernel either way."),
    "TRUESTAR_CONV_TILE_RULE": S(
        "1", "1, 0", "same", "user", "compiler/conv_bwd.py",
        "A 16 bit convolution layer that no per layer tile table names takes its input gradient tile "
        "from a shape rule (kernel size, stride, channel and pixel bands) instead of one class default "
        "tile; 0 keeps the class default (resnet18 layers whose old entry the rule now gives fall back "
        "to it too). Every rule tile keeps the bits (tests/test_conv_tile_rule.py)."),
    "TRUESTAR_CONV_TAIL": S(
        "1", "1, 0", "same", "user", "compiler/lower.py",
        "The momentum update of a convolution weight runs right after its native weight gradient, in that "
        "gradient's last pass (CUDA, plain step loop); the bits of the separate kernels (tests/test_conv_tail.py)."),
    "TRUESTAR_BRANCHED_REPLAY": S(
        "1", "1, 0", "same", "user", "compiler/branched.py",
        "A training step captured with graph=True is rebuilt as a dependency graph from the memory each "
        "plan step reads and writes, so independent kernels run side by side; every kernel computes what "
        "it computes in the chain, and 3 replays are compared bit for bit with a plain call at capture "
        "(TS780; tests/test_branched_replay.py). On by default: a branched recording that fails its check "
        "is recorded again as the chain with a BranchedReplayFallback warning; set by name (1 or "
        "branched=True) the failure raises; 0 records the chain."),
    "TRUESTAR_LCE_PARTS": S(
        "auto", "auto, 1, 0", "same", "user", "compiler/fused_ce.py",
        "The linear cross entropy's data gradient product and its weight (and bias) gradient products "
        "declare what they read and write (compiler/branched.py declare), so a branched replay runs them "
        "beside each other; the kernels are unchanged (tests/test_branched_replay.py). 0 keeps the step "
        "one unit of the branched graph. auto: on below torch 2.15, off from it (measured, fused_ce.py "
        "LCE_PARTS_OFF_FROM)."),
    "TRUESTAR_FOLDED_TUNE": S(
        "1", "1, 0", "same", "user", "kernel/triton_backend.py",
        "A folded contraction (batch axes in its rows) of at least FOLDED_TUNE_WORK multiply adds times "
        "wider tiles on its frozen K walk and keeps one only when its output equals FOLDED_TILE's bit for "
        "bit on seeded operands of the call's shapes (never the call's data; checked again in every process); 0 keeps FOLDED_TILE."),
    "TRUESTAR_ROWSUMS": S(
        "1", "1, 0", "other", "user", "kernel/triton_backend.py",
        "A half precision contraction kernel may also store row sums of its left factor (a linear "
        "layer's bias gradient next to its weight gradient, compiler/lower.py _bias_sums_in): each is "
        "the left factor's product with a block of ones, the product's own tensor core chain over K, run "
        "by programs of its own; 0 plans such kernels as before, so each bias sum keeps kernels of its "
        "own (TRUESTAR_FUSE_SKIP=wgradbias does the same in the lowering)."),
    "TRUESTAR_KBLOCK": S(
        "1", "1, 0", "same", "user", "kernel/triton_backend.py",
        "A half precision contraction whose K slabs are all full (K and its deterministic K chunk "
        "multiples of the K block) also times tiles with another K block (KBLOCK_GRID): its tensor core "
        "steps along K are the same chain in the same order, and a pick that moves BK runs only after its "
        "output equals the default's bit for bit on seeded operands of the call's shapes (checked again "
        "in every process, else the default with TS1790); 0 keeps the default's K block."),
    "TRUESTAR_PDL": S(
        "0", "1, 0", "same", "measure", "kernel/compiler.py",
        "Programmatic dependent launch (sm_90 and newer): each kernel waits for the previous grid as its "
        "first statement, so it can start while the one before drains; timing only, the same bits."),
    "TRUESTAR_LAYOUT_COMPOSE": S(
        "1", "1, 0", "same", "user", "compiler/layout_chain.py",
        "A chain of reshape, permute, select, slice and expand over a stored result (a product, attention) "
        "runs as one strided view when the composed chain is one; 0 keeps the chain as imported (copies "
        "where torch cannot view a step; same bits)."),
    "TRUESTAR_CE_SCALARS": S(
        "1", "1, 0", "same", "user", "compiler/fused_ce.py",
        "A mean linear cross entropy's target count, its reciprocal and the gradient scales in one launch, "
        "and the range check of its targets in one more; 0 runs the torch ops (about 13 small launches; "
        "the same bits)."),
    "TRUESTAR_ROW_JOINS": S(
        "auto", "auto, 1, 0", "same", "measure", "compiler/lower.py",
        "The LayerNorm row program joins (rowchain, rowtail: a norm's centering and its backward's last "
        "kernels in one row program each) run on the GPUs they were measured faster on (sm_86); 1 runs "
        "them everywhere, 0 nowhere. The same bits either way."),
    "TRUESTAR_BN_LOW_RESULT": S(
        "1", "1, 0", "other", "user", "train/amp.py",
        "AutocastPolicy.cuda: batch norm of a 16 bit input runs in float32 and rounds its result to "
        "the 16 bit dtype once (low_result_ops), as torch.autocast on CUDA does, so the relu, max "
        "pool and residual add after it and their gradients are 16 bit; 0 keeps the float32 result "
        "and float32 gradients through them (the 0.4 policy). Other bits; each program is still "
        "checked against float64 (tests/test_bn_low_result.py)."),
    "TRUESTAR_WEIGHT_COPIES": S(
        "auto", "auto, 0", "same", "user", "train/step.py",
        "build_train_step's default (weight_copies=None) keeps each float32 master weight's 16 bit copy "
        "as carried state, written by the update, whenever the step can (a bfloat16 policy, no "
        "bfloat16_sr weights, param group or data parallel average); 0 casts the weights in every "
        "forward as before. The copy is the cast's number, so every value keeps its bits; the "
        "carried state gains the copies. Float16 steps keep the casts unless weight_copies=True."),
    "TRUESTAR_SOURCE_ORDER": S(
        "1", "1, 0", "same", "user", "compiler/layout_chain.py",
        "The attention backward's stacked dq, dk and dv, and the attention output, are stored in the dim "
        "order their layout readers view without a copy, when every kernel then reads the shapes and "
        "strides it read before (the backward reads o with its output gradient's strides); 0 keeps the "
        "plain order (copies where torch cannot view a step; same bits)."),
    "TRUESTAR_CAST_ORDER": S(
        "1", "1, 0", "same", "user", "compiler/layout_chain.py",
        "A cast whose only readers are layout ops (a LayerNorm backward's 16 bit output, permuted and "
        "merged into the rows of a product's gradient) is stored by its kernel in the dim order those "
        "readers view without a copy, when every later reader sees the shapes and strides it saw "
        "before; 0 keeps the plain order and the permute kernel (same bits)."),
    "TRUESTAR_CE_GRAD_CAST": S(
        "1", "1, 0", "same", "user", "compiler/layout_chain.py",
        "The 16 bit casts of a fused linear cross entropy's gradients (a mixed precision step) are "
        "made by the op, which stores each product's float32 result rounded to the 16 bit dtype, the "
        "rounding of the cast; 0 keeps the float32 gradients and the two cast kernels (same bits)."),
    "TRUESTAR_ZERO_CAT_VIEW": S(
        "1", "1, 0", "same", "user", "compiler/layout_chain.py",
        "The attention backward's dq, dk and dv summed into zero padded pieces of one tensor (the "
        "gradient of a fused in projection split three ways) are read as a view of the stacked result, "
        "which the attention backward then stores with +0.0 for -0.0, the entries the sum has; 0 keeps "
        "the sum and its kernel (same bits)."),
    "TRUESTAR_VIEW_STORE": S(
        "1", "1, 0", "same", "user", "compiler/lower.py",
        "A permute and reshape chain over an inlined elementwise value, whose last reshape torch cannot "
        "view, is stored there by the value's own kernel; 0 stores the value and copies it (same bits)."),
    "TRUESTAR_POOL_WINNERS": S(
        "1", "1, 0", "same", "user", "compiler/conv_rules.py",
        "max_pool2d_grad as two kernels: each window's winner once, then each cell gathers the cotangent "
        "of the windows it won; 0 keeps the one kernel form (same bits)."),
    "TRUESTAR_REDUCE_MERGE": S(
        "1", "1, 0", "other", "user", "compiler/lower.py",
        "A reduction over neighbouring static dims (product up to 16384) runs as one axis; 0 reduces one "
        "axis per kernel as before (other summation order)."),
    "TRUESTAR_WGRAD_CL": S(
        "1", "1, 0", "other", "user", "compiler/conv_bwd.py",
        "Convolution weight gradient per tap over channels last operands; 0 keeps the gather kernel."),
    "TRUESTAR_ROWFOLD": S(
        "1", "1, 0", "other", "user", "kernel/triton_backend.py",
        "A weight gradient's row reductions (the monitor's row sums of squares and row flags) are computed "
        "by the kernel that computes the gradient and applies its update: each tile reduces its block over "
        "aligned chunks of 16 columns by a fixed pairwise tree and a second kernel adds a row's chunks in "
        "order (compiler/lower.py _monitor_rows_in, tests/test_monitor_rowfold.py); the gradient is no "
        "longer stored and read back for them. 0 keeps the row reductions in kernels of their own."),
    "TRUESTAR_WGRAD_SERIAL": S(
        "1", "1, 0", "same", "user", "compiler/conv_bwd.py",
        "The per tap convolution weight gradient of a WG_SERIAL layer runs one program per tile over all "
        "its image chunks and adds their float32 sums in chunk order in registers; 0 keeps the float32 "
        "partials and the ordered sum launch (same bits, tests/test_conv_bwd_serial.py)."),
    "TRUESTAR_NATIVE_CONV_GRAD": S(
        "1", "1, 0", "other", "user", "compiler/lower.py",
        "Convolution gradients on Truestar's own implicit GEMM kernels (compiler/conv_bwd.py), mixed "
        "precision steps included; portable tensor cores keep the kernel rules; 0 keeps the kernel rule "
        "lowering (conv_rules.py)."),
    "TRUESTAR_CONV_WINOGRAD": S(
        "0", "0, 1", "other", "user", "compiler/conv_winograd.py",
        "1: the float32 3 x 3 stride 1 convolution input gradient as a Winograd F(2x2,3x3) correlation in a "
        "fixed order (deterministic, batch invariant), checked on its first call against a bound derived from "
        "that order; 0 keeps the direct kernel."),
    "TRUESTAR_CONV_ROWS_LAST": S(
        "unset", "unset, 1, 0", "same", "measure", "compiler/conv_bwd.py",
        "The native convolution gradient kernels load or store a tile turned around where neither tile "
        "axis is provably contiguous, so Triton 3.9 (which then runs the last dim fastest) gets coalesced "
        "accesses. unset: on from Triton 3.9; 1, 0 force it. The same sums in the same order."),
    "TRUESTAR_NATIVE_INDEX_COPY": S(
        "1", "1, 0", "same", "user", "compiler/gather_native.py",
        "Truestar's own index_copy with its index checks; 0 keeps torch's index_copy_ (a copy either way)."),
    "TRUESTAR_LUMEN_CONV": S(
        "1", "1, 0, all", "same", "measure", "lumen/conv.py",
        "16 bit tap mode convolutions of the measured layers (lumen/conv.py LAYER_CONFIGS, and their input "
        "gradients) run on the Lumen tap conv, which issues the Triton tap conv's mma chain; 0 keeps the "
        "Triton kernels, all routes every shape the tap conv takes (tests). The same sums in the same order."),
    "TRUESTAR_INDEX_COPY_FUSED": S(
        "1", "1, 0", "same", "measure", "compiler/gather_native.py",
        "Truestar's index_copy of up to 64 rows checks its indices and copies in one launch (every program "
        "checks all of them, so all copy or none does), from a contiguous source or a strided one of up to "
        "two outer runs (compiler/index_copy_strided.py: the value slice of a stacked q, k, v projection); "
        "0 keeps the check and the copy as two launches."),
    "TRUESTAR_SCATTER_ORDER": S(
        "position", "position, order_free", "other", "user", "compiler/scatter_owner.py",
        "order_free: a float32 CPU row scatter sums each output row's terms by the order free sum "
        "(docs/SCATTER.md), other bits that no order of the ids changes; position keeps the increasing "
        "position order. Any other value is refused (TS2151)."),
    "TRUESTAR_ATTENTION_F32": S(
        "x3", "x3, ieee", "other", "user", "compiler/attention_bwd.py",
        "float32 attention products (CUDA, no TF32): x3 runs each as three float16 tensor core products "
        "of power of two scaled operands; ieee keeps the FMA kernels (slower, a different bit pattern)."),
    "TRUESTAR_ATTENTION_X3_STORED": S(
        "1", "1, 0", "other", "user", "compiler/attention_bwd.py",
        "float32 attention backward under x3 products, up to 4096 tokens: 1 stores the score gradients "
        "(256 MiB at most) and takes five products per tile pair; 0 keeps the x3 recompute schedule "
        "(seven products, its own bits, nothing [T, T] held)."),
    "TRUESTAR_ATTENTION_BWD_ORDER": S(
        "two", "two, onepass", "other", "user", "compiler/attention_bwd.py",
        "The attention backward's recompute schedule (16 bit operands, and float32 past the stored "
        "schedule): two runs the dq kernel then the dk and dv kernel (seven tile products per pair); "
        "onepass runs one kernel that visits each pair once (five products) and adds the dq shares in "
        "increasing key block order through turn counters and a float32 workspace. dk and dv keep their "
        "bits; dq keeps them where the score product is operand symmetric (16 bit, IEEE float32) and takes "
        "other bits under x3 products. Any other value is refused (TS1828)."),
    "TRUESTAR_FUSED_ATTENTION_GRAD": S(
        "1", "1, 0", "other", "measure", "ir/attention_grad.py",
        "The fused attention backward (three Truestar kernels); 0 keeps the old lowering for timing."),
    "TRUESTAR_PW_GRAD16": S(
        "0", "0, 1", "other", "measure", "ir/autodiff.py",
        "1 rounds the float32 cotangent of a pointwise op that reads a 16 bit operand (a mixed precision "
        "step's rotary embedding) to that 16 bit dtype before its gradient rule runs, so those backward "
        "kernels move 16 bit gradients. Off by default: a bits and verification policy change that waits "
        "on the owner (PLAN_06 M9 fix b). Each program is still checked against float64."),
    "TRUESTAR_LINEAR_CROSS_ENTROPY": S(
        "1", "1, 0", "other", "measure", "ir/fused_ce.py",
        "A training step fuses its linear head and its loss (the logits are never held whole), 16 bit "
        "logits included; 0 keeps the separate head for timing."),
    "TRUESTAR_RO_BOUNDS": S(
        "measured", "measured, derived", "same", "user", "kernel/roundonce.py",
        "Round once Triton float32 pairs: certify with the measured FAST_BOUND or with the derived, "
        "proven bounds (kernel/pairbound.py, docs/ROUND_ONCE.md), which certify more inputs, so fewer "
        "blocks run the float64 fallback. Certified bits are the float64 sequence's either way (proof and "
        "CPU mirror sweep); swept on an NVIDIA A10G and an L40S (docs/data/roundonce_fast_sweep.json), "
        "the AMD sweep is owed (OWED_GPU.md)."),
    "TRUESTAR_RO_PAIRS": S(
        "default", "default, all", "same", "user", "kernel/roundonce.py",
        "all: round once rsqrt and sigmoid also run as certified float32 pairs (derived bounds), not "
        "only the float64 sequence; the same bits (proof and CPU mirror sweep of all 2^32 inputs), "
        "swept on an NVIDIA A10G and an L40S (docs/data/roundonce_fast_sweep.json), the AMD sweep is "
        "owed (OWED_GPU.md)."),
    "TRUESTAR_CPU_TILE": S(
        "1", "1, 0", "same", "measure", "kernel/cpu_backend.py",
        "The CPU executor runs contractions through shared tiled kernels (kernel/cpu_shared.py), same bits; "
        "0 brings back the plain loop nests for timing."),
    "TRUESTAR_CPU_PAD_FEED": S(
        "1", "1, 0", "same", "measure", "compiler/lower.py",
        "A float32 CPU program's 3 x 3 convs read their padded input from the kernel that computes "
        "it (it stores the values next to its float32 output: float32 under the float32 contraction "
        "contract, widened to float64 under TRUESTAR_CPU_ACC=float64) instead of copying it on every call, "
        "same bits; 0 keeps the conv's own copy for timing."),
    "TRUESTAR_CPU_DS_BLOCKS": S(
        "1", "1, 0", "same", "measure", "compiler/conv_rules.py",
        "A float32 CPU program's 1 x 1 convs (a downsample) keep their weight in blocks of output channels "
        "made at compile time and read a padded feed when one is stored, same bits; 0 keeps the earlier "
        "weight layouts for timing."),
    "TRUESTAR_CPU_ACC": S(
        "float32", "float32, float64", "other", "user", "kernel/cpu_backend.py",
        "The CPU contraction contract (matmul, linear, convolution windows, attention scores and values): "
        "float32, one float32 accumulator per output from +0.0 with one fused multiply add per product in "
        "reduction order; float64, the 0.3.0 contract (exact products added in float64, rounded once), "
        "whose bits it reproduces. Other sums keep float64 accumulators either way."),
    "TRUESTAR_CPU_POOL": S(
        "1", "1, 0", "same", "measure", "kernel/cpu_backend.py",
        "A float32 CPU max pool folds integer order keys of its input rows over contiguous columns, then "
        "each output's taps of that row, with no bounds check per tap, same bits; 0 keeps the plain loop "
        "for timing."),
    "TRUESTAR_MM32_NARROW": S(
        "auto", "auto, 1, 0", "same", "measure", "kernel/cpu_shared.py",
        "The float32 matmul and convolution register tiles run narrow (matmul: at most 6 accumulators of 16 float32, "
        "half panels of up to 6 rows, whole panels of up to 3; conv_f32: one block of 16 channels by at most 6 "
        "pixels) where numba's target has no AVX-512 (AVX2 x86, arm64), so they fit the vector registers; 1 or 0 "
        "forces the narrow or the wide tiles. Same bits (tests/test_cpu_mm32_narrow.py, "
        "tests/test_cpu_conv_f32_narrow.py)."),
    "TRUESTAR_CPU_VEXP": S(
        "1", "1, 0", "same", "measure", "kernel/cpu_backend.py",
        "64 bit x86 and arm: the CPU executor's flat loops compute exp vectorized (kernel/cpu_vexp.py, the bits of "
        "Truestar's own kernel/cpu_math.exp: a lane is kept only when it is certain to be them, else the scalar "
        "function), the erf GELU of "
        "float32 values the same way, move erf, tanh, expm1, cos and sin out of the loop, which then stores branch free, "
        "same bits; 0 keeps the scalar loops for timing."),
    "TRUESTAR_LINATTN_DECODE": S(
        "fast", "fast, trainer", "other", "user", "linattn/op.py",
        "Linear attention decode: fast runs a call of one token from a state on the one step kernel "
        "(deterministic, batch invariant); trainer keeps the chunk kernels and makes LinAttnDecoder run the "
        "anchored decode, whose outputs are bitwise the whole sequence call's (what a trainer computes). "
        "Set it for a policy invariant executor or RL sampling: truestar.options(linattn_decode=\"trainer\")."),
    "TRUESTAR_CPU_LAUNCH_LOCK": S(
        "auto", "auto, 1, 0", "same", "measure", "kernel/cpu_threads.py",
        "Compiled CPU kernels launched from several threads take one process wide lock: auto only on numba's "
        "workqueue threading layer (which aborts on concurrent parallel launches, TS1835), 1 on any layer, 0 "
        "never (safe only when one thread calls compiled CPU programs). Each prange iteration writes its own "
        "outputs, so the bits never change."),
    "TRUESTAR_CPU_TAPE": S(
        "1", "1, 0", "same", "measure", "compiler/cpu_tape.py",
        "A CPU program's ordinary call is replayed from a tape made on its second unchecked call per input "
        "signature (kept intermediate buffers, no per launch lookups), checked bitwise once; 0 keeps the "
        "step loop for timing."),
    "TRUESTAR_L2_PERSIST": S(
        "0", "0, 1", "same", "user", "compiler/l2persist.py",
        "1: a graphed program's graphs are recorded with a persisting L2 access policy window over its "
        "constants, and the device's persisting L2 limit is set only around each replay (the previous "
        "limit is put back after it). A cache hint: the same kernels and bits (tests/test_l2persist.py)."),
    "TRUESTAR_TUNE": S(
        "auto", "auto, on, off", "other", "user", "kernel/tune.py",
        "Launch config search: launches big enough to matter, every launch, or the default config. "
        "Another config can sum in another order; the one used is verified."),
    "TRUESTAR_TUNE_BUDGET": S(
        "30", "seconds", "other", "user", "kernel/tune.py",
        "Time for one search; candidates not compiled when it runs out are skipped."),
    "TRUESTAR_TUNE_WORKERS": S(
        "0 (up to 8)", "integer", "other", "user", "kernel/tune.py",
        "Threads compiling tuning candidates; changes bits only through which candidates finish "
        "inside the budget."),
    "TRUESTAR_PREFETCH": S(
        "1", "1, 0", "same", "measure", "kernel/compiler.py",
        "Kernels are compiled ahead in a pool; 0 compiles each at its own first launch."),
    "TRUESTAR_CPU_COMPILE_WORKERS": S(
        "one fewer than the CPUs, at most 8", "count", "same", "measure", "kernel/cpu_procs.py",
        "Worker processes that compile a CPU program's numba code ahead of its first call and write "
        "numba's disk cache; 0 or 1 compiles everything in the calling process. Same code, same bits."),
    "TRUESTAR_CPU_COMPILE_IDLE": S(
        "30", "seconds", "same", "user", "kernel/cpu_procs.py",
        "Seconds without a compile job before the CPU compile workers exit and free their memory "
        "(about 300 MB each); the next compile starts new ones. 0 keeps them for the process "
        "lifetime. Only when compiles happen changes, not what they produce."),
    "TRUESTAR_FROZEN_WALK": S(
        "1", "1, 0", "other", "measure", "kernel/triton_backend.py",
        "Deterministic contractions take the frozen K walk; 0 restores the tiles of before 2026-11-28 "
        "for timing."),
    "TRUESTAR_BUCKET_TILES": S(
        "unset", "JSON file path", "same", "user", "kernel/triton_backend.py",
        "Laid over the bucket tile table; it cannot name BK, KTAIL or a K chunk, so it cannot change a "
        "bit."),
    "TRUESTAR_LOGPROB_KERNEL": S(
        "1", "1, 0", "same", "user", "serve/logprob_kernel.py",
        "Serving logprobs in one kernel on CUDA; 0 gives the same bits from the other forms."),
    "TRUESTAR_TREE_KERNEL": S(
        "1", "1, 0", "same", "measure", "parallel/tree_kernel.py",
        "The fixed tree contraction as one Triton kernel; bitwise the torch arm 0 runs instead."),
    "TRUESTAR_MOE_METHOD": S(
        "tiles", "tiles, segments", "other", "temporary", "moe/routed.py",
        "TEMPORARY: segments runs one cuBLAS matmul per expert as the vendor baseline of "
        "moe_routed_bench; it goes away once the strict float32 tiles are at parity (docs/MOE.md)."),
    # ---------------------------------------------------------------- Lumen
    "TRUESTAR_LUMEN": S(
        "0", "0, 1", "other", "user", "lumen/backend.py",
        "Kernel compiles opt into Lumen tile kernels (Lumen's output must equal Triton's bit for bit "
        "or the signature stays on Triton). Library contractions run on Lumen's float32 GEMM "
        "whatever this switch says (kernel/library.py)."),
    "TRUESTAR_LUMEN_DECODE": S(
        "0", "0, 1", "other", "user", "lumen/decode.py",
        "Decode attention kernels (one softmax term, no masks, head dim 64 or 128, at most 16 query "
        "rows per KV head, float16 or bfloat16) run on the Lumen decode kernel, checked by its "
        "translation validator on every compile; other bits than the Triton decode, which stays the "
        "default (docs/LUMEN.md, section 12). TRUESTAR_LUMEN=1 turns it on as well."),
    "TRUESTAR_LUMEN_SPLIT_SMALL_M": S(
        "off", "off, on", "other", "measure", "lumen/gemm_f32.py",
        "on: a strict float32 GEMM of 9 to 128 rows and at most 131072 outputs (M x N) with A stored "
        "[M, K] and K above 256 sums in the declared split order the weight gradients already use: K "
        "cut into chunks of 256, each the ascending FMA chain from +0, the chunk sums added left to "
        "right, then the epilogue. Whether it splits follows M, N, K and the layout of A only (never "
        "the device, the schedule or the launch mode), so the bits are the same run to run and at "
        "every launch config, but they are other bits than the plain chain, and a row's bits then "
        "depend on whether its product is in that range. Off by default, so every product stays "
        "batch invariant (docs/LUMEN.md, the strict float32 GEMM)."),
    "TRUESTAR_PTXAS": S(
        "Triton's bundled ptxas", "file path", "none", "user", "lumen/gemm.py",
        "The ptxas Lumen pins; without one the driver JIT is used and the record says so."),
    "TRUESTAR_LUMEN_PREBUILD": S(
        "procs", "procs, threads", "same", "user", "lumen/gemm_f32.py",
        "How the Lumen float32 GEMM prebuild runs its schedules: procs (worker processes, each "
        "validating and assembling some schedules into the disk cache) or threads (one process, "
        "GIL bound). Workers hold no CUDA context and exit when the caller exits."),
    "TRUESTAR_TRITON_PROCS": S(
        "1", "1, 0", "same", "user", "kernel/triton_procs.py",
        "Triton compiles that miss the cache run in worker processes (no torch, no CUDA context), "
        "which write the binary into the same TRITON_CACHE_DIR the calling thread then reads; 0 "
        "compiles in the calling process's threads (GIL bound). Workers exit when the caller exits."),
    "TRUESTAR_HOPPER_WGMMA": S(
        "0", "0, 1", "other", "user", "hopper_mma.py",
        "On an sm_90 GPU (H100, H200) Truestar's Triton kernels compile with Triton's DISABLE_MMA_V3, "
        "so every tl.dot takes mma.sync as on every other NVIDIA GPU, and a smaller tile keeps the "
        "bits of a larger one. 1 keeps Triton's own choice there (wgmma for 64 and 128 row tiles at "
        "4 or 8 warps): faster dots, bits that depend on the tile. No effect on other GPUs."),
    "TRUESTAR_AOT": S(
        "1", "1, 0", "same", "user", "kernel/aotlib.py",
        "Triton compile requests that match a binary of the shipped ahead of time library "
        "(kernel/aotlib/<stack>/, one directory per Triton version and GPU arch, built by "
        "scripts/build_aot_library.py for common layers on each supported stack) load it instead of "
        "compiling; the key covers the Triton version, the target, the generated source and every "
        "compile input, and a stack's STACK.json is checked once per process. Lumen GEMM schedules "
        "read their validation from lumen/shipped/ and their cubin from lumen/shipped/<stack>/ (keyed "
        "on the PTX text, the validator sources and ptxas). 0 compiles and validates every kernel."),
    "TRUESTAR_AOT_RECORD": S(
        "unset", "directory", "same", "internal", "kernel/aotlib.py",
        "scripts/build_aot_library.py only: store every Triton binary a process compiles into this "
        "library directory under <stack>/<aotlib key>, and every Lumen validation under lumen/ and "
        "cubin under lumen/<stack>/."),
    "TRUESTAR_LUMEN_TUNE_AHEAD": S(
        "1", "1, 0", "same", "user", "lumen/gemm_f32.py",
        "While a cold first call waits for a Triton compile, the GEMMs later in the program whose "
        "schedule prebuild is over time their schedules on zero filled operands of their shapes (a "
        "schedule's time does not depend on the values; every schedule gives the same bits); 0 "
        "times each at its own first call."),
    "TRUESTAR_LUMEN_DISK_CACHE": S(
        "1", "1, 0", "none", "user", "lumen/gemm.py",
        "Passed validations, assembled cubins and timed schedule winners of Lumen kernels are kept "
        "under TRUESTAR_CACHE_DIR/lumen, keyed on the exact PTX text, the validator source and the "
        "pinned ptxas; 0 validates, assembles and times again in every process."),
    # ---------------------------------------------------------------- Metal
    "TRUESTAR_METAL_SIMDGROUP": S(
        "probe", "0, 1", "other", "user", "kernel/metal_backend.py",
        "Forces SIMD group matrices for Metal contractions on or off instead of the device probe. "
        "Another summation order (8 x 8 blocks against plain multiply adds), so other bits "
        "(docs/METAL.md, Determinism); not measured off a Mac."),
    "TRUESTAR_METAL_ATTENTION": S(
        "auto", "auto, simd, rows, loops", "other", "user", "kernel/metal_backend.py",
        "Metal attention kernel shape; each falls back to rows, then loops, where it does not apply. "
        "The shapes sum in other orders (two pass SIMD group products, a running max per row, serial "
        "loops: docs/METAL.md), so other bits; not measured off a Mac."),
    "TRUESTAR_METAL_ATT_GROUP": S(
        "unset", "threads per group", "other", "measure", "kernel/metal_backend.py",
        "Threads of the rows attention shape, for measurements (tests/test_metal.py runs 32 and 256). "
        "The group size sets the order of each row's sums, so other bits; not measured off a Mac."),
    "TRUESTAR_METAL_ATT_TILE": S(
        "unset", "8, 16, 32", "unproven", "measure", "kernel/metal_backend.py",
        "Query rows of the simd attention shape, for measurements (tests/test_metal.py runs 16). "
        "Needs Apple: Metal kernels have no CPU path, and no run compared the bits."),
    "TRUESTAR_METAL_LA_BV": S(
        "the built in cap", "integer", "same", "measure", "linattn/metal_kernels.py",
        "Value columns per threadgroup in Metal linear attention; a state column never mixes with "
        "another, so the width changes no bits."),
    # ---------------------------------------------------------------- caches and paths
    "TRUESTAR_PATHS": S(
        "relative", "relative, absolute", "none", "user", "agent.py",
        "File paths in check output (agent JSON and the text report's source line): relative to the working "
        "directory when the file is inside it, else absolute; absolute keeps every path absolute (the MCP "
        "server sets it for its child processes)."),
    "TRUESTAR_FORMAT": S(
        "unset", "unset, agent, text", "none", "user", "cli.py",
        "agent: every command whose --format takes agent defaults to it (one JSON document on stdout, "
        "docs/AGENT_INTERFACE.md), usage errors included; an explicit --format still wins. For coding agents "
        "that forget the flag. text or unset: the text reports."),
    "TRUESTAR_PROGRESS": S(
        "unset (on when stderr is a terminal)", "unset, 1, 0", "none", "user", "progress.py",
        "One stage line on stderr when slow work starts, once per process (today: the first cold kernel "
        "compile, naming the cache that later runs reuse). 1 prints it into logs and pipes too, 0 never. "
        "stdout is never written."),
    "TRUESTAR_TRACEBACK": S(
        "unset", "unset, 1", "none", "user", "_tb.py",
        "The traceback of a Truestar error (one with a TS code) leaving the native front end leaves out the "
        "frames inside the truestar package, so the user's own frames and the fix come first; 1 shows every "
        "frame. Other exceptions always keep every frame."),
    "TRUESTAR_ERROR_STYLE": S(
        "unset", "unset, framed", "none", "user", "errcontract.py",
        "framed: str() of a Truestar error is the framed text of its contract v2 object (a title bar with "
        "slug and code, message, location, expected and actual, fix, docs link; docs/ERROR_CONTRACT.md). "
        "Unset keeps the message followed by its fix line."),
    "TRUESTAR_CC": S(
        "unset", "a C compiler command", "none", "file", "export/deploy/c_writer.py",
        "The C compiler that checks a file written by truestar export --to c (split on spaces, so "
        "\"zig cc\" works); unset tries cc, gcc, clang, a versioned gcc-NN or clang-NN, then the ziglang package."),
    "TRUESTAR_CACHE_DIR": S(
        "~/.cache/truestar/kernels", "directory", "none", "user", "compile_cache.py",
        "The persistent compile cache: kernel sources, tuned configs, Triton binaries, program records."),
    "TRUESTAR_SELFTEST_KEY": S(
        "unset", "a key, or ed25519:<hex>", "none", "user", "selftest/cli.py",
        "Seals a truestar selftest record with an HMAC (or an Ed25519 signature); unset, the record carries "
        "a digest only. --key-env names another variable."),
    "TRUESTAR_WITNESS_KEY": S(
        "unset", "a key, or ed25519:<hex>", "none", "user", "witness/cli.py",
        "Seals a truestar witness record with an HMAC (or an Ed25519 signature); unset, the record carries "
        "a digest only. --key-env names another variable."),
    "TRUESTAR_CACHE_MAX_MB": S(
        "4096", "MB", "none", "user", "compile_cache.py",
        "Size cap of the compile cache; least recently used entries are deleted (TS1352)."),
    "TRUESTAR_RECHECK": S(
        "0", "0, 1", "checks", "user", "compile_cache.py",
        "1 checks the first call of every new process against float64 again, even when a sealed check "
        "receipt of the first ever call with the same key (program, kernel binaries, GPU model, driver, "
        "stack) is on disk (TS1355); 0 reuses that receipt (TS1356, owner decision 2026-12-10)."),
    "TRUESTAR_RECEIPT_KEY_FILE": S(
        "~/.config/truestar/receipt.key", "file path", "none", "user", "compile_cache.py",
        "The key that seals check receipts (made on first use, 32 random bytes, owner only). Kept outside "
        "the cache directory: a receipt whose seal fails is never reused (TS1357)."),
    "TRUESTAR_COMPILE_CACHE": S(
        "1", "1, 0, inputs", "same", "user", "compile_cache.py",
        "Cross process reuse; a record (and its check receipt, TRUESTAR_RECHECK) is accepted only when the "
        "outputs are bitwise the recorded ones from the same kernel binaries. 0 turns reuse off, inputs keys "
        "records on input values too."),
    "TRUESTAR_CACHE": S(
        "~/.cache/truestar", "directory", "none", "user", "conform/llamacpp.py",
        "Downloads and builds of the conform and NPU tools (llama.cpp, AI Hub jobs)."),
    "TRUESTAR_OZAKI2_DIR": S(
        "<temp>/truestar_ozaki2", "directory", "none", "user", "kernel/ozaki2.py",
        "Generated Ozaki scheme II kernel sources."),
    "TRUESTAR_COLLECTIVE_DIR": S(
        "<temp>/truestar_collectives/<MASTER_PORT>", "directory", "none", "user", "diag/collectives.py",
        "Where each rank writes its collective records for the hang attribution (docs/DIAGNOSTICS.md)."),
    "TRUESTAR_LLAMA_CPP": S(
        "unset", "llama.cpp checkout or install prefix", "none", "user", "conform/llamacpp.py",
        "The llama.cpp build `truestar conform llamacpp` runs."),
    "TRUESTAR_DXC_DIR": S(
        "unset", "directory", "none", "user", "conform/runtimes.py",
        "Where the DirectX shader compiler is looked up first for the WebGPU runtime."),
    "TRUESTAR_CUDA_LIBRARY": S(
        "the platform's driver library", "file name or path", "none", "user", "runtime/cuda.py",
        "The CUDA driver library the native runtime loads."),
    "TRUESTAR_HIP_LIBRARY": S(
        "the platform's HIP library", "file name or path", "none", "user", "runtime/hip.py",
        "The HIP library the native runtime loads."),
    "TRUESTAR_EP_LIBRARY": S(
        "the bundled plugin", "file path", "none", "user", "winml/__init__.py",
        "The ONNX Runtime execution provider library the WinML worker registers."),
    "TRUESTAR_WEBGPU_PYTHON": S(
        "this Python", "interpreter path", "none", "user", "webgpu/client.py",
        "The Python that hosts the WebGPU worker."),
    "TRUESTAR_WINML_PYTHON": S(
        "this Python", "interpreter path", "none", "user", "winml/__init__.py",
        "The Python that hosts the WinML worker."),
    "TRUESTAR_WEBNN_CHANNEL": S(
        "chrome", "chrome, msedge, chromium", "none", "user", "webnn/__init__.py",
        "The browser channel the WebNN backend drives."),
    "TRUESTAR_WEBGPU_LOG": S(
        "set by the client", "file path", "none", "internal", "webgpu/client.py",
        "The log file the WebGPU and WinML workers write; the client sets it for its worker."),
    "TRUESTAR_GIT_COMMIT": S(
        "unset", "commit hash", "none", "user", "fingerprint/run.py",
        "The commit recorded in a fingerprint when the source has no .git (embedded runs)."),
    "TRUESTAR_GIT_DIRTY": S(
        "unknown", "true, false", "none", "user", "fingerprint/run.py",
        "Whether that source had local changes, recorded next to TRUESTAR_GIT_COMMIT."),
    "TRUESTAR_SOURCE": S(
        "none", "a file next to a llama.cpp build", "none", "file", "conform/llamacpp.py",
        "Not an environment variable: a note file read from a llama.cpp build folder, if present."),
    # ---------------------------------------------------------------- distributed
    "TRUESTAR_MASTER": S(
        "MASTER_ADDR and MASTER_PORT", "host:port", "none", "user", "parallel/devices.py",
        "Where rank 0 listens; wins over MASTER_ADDR and MASTER_PORT."),
    "TRUESTAR_RANK": S(
        "RANK", "0 to world minus 1", "none", "user", "parallel/devices.py",
        "This process's rank; wins over RANK."),
    "TRUESTAR_WORLD": S(
        "WORLD_SIZE, else 1", "integer", "none", "user", "parallel/devices.py",
        "The number of processes of the job; wins over WORLD_SIZE."),
    "TRUESTAR_RESTART": S(
        "0", "0, 1, 2, ...", "none", "internal", "parallel/launch.py",
        "Set by truestar launch for every rank: which attempt of the job this is (0 first, then one more per restart)."),
    "TRUESTAR_LOCAL_WORLD": S(
        "none", "integer", "none", "internal", "parallel/launch.py",
        "Set by truestar launch for every rank: the number of ranks on this node."),
    "TRUESTAR_HANG_TIMEOUT": S(
        "1800", "seconds, a positive number", "none", "user", "parallel/devices.py",
        "How long a rank of a parallel job that is alive (its heartbeat beats) may do no work (no kernel compiled, no program called, no meeting reached) while the others wait for it at a first step meeting before the job fails with TS1821 as hung."),
    # ---------------------------------------------------------------- benchmark harness (scripts/)
    "TRUESTAR_BENCH_GATE": S(
        "unset", "1", "none", "bench", "scripts/benchspec.py",
        "Set to 1 by scripts/bench_run.py --result and by every gated row for itself and its children: "
        "the process runs inside the bench gate, so a row refuses a busy or shared GPU before its first "
        "sample. Bookkeeping of the harness; it changes no computation."),
    "TRUESTAR_BENCH_GATE_PIDS": S(
        "unset", "process ids separated by os.pathsep", "none", "bench", "scripts/benchspec.py",
        "Set by the bench gate next to TRUESTAR_BENCH_GATE: the bench's own processes, left out when "
        "the gate looks for other processes on the GPU. Bookkeeping of the harness; it changes no "
        "computation."),
    "TRUESTAR_BENCH_SCRIPT": S(
        "unset", "file name", "none", "bench", "scripts/benchspec.py",
        "Set by scripts/bench_run.py: the bench script's name, recorded in the environment of every row."),
    "TRUESTAR_BENCH_PINNED_PID": S(
        "unset", "process id", "none", "bench", "scripts/benchspec.py",
        "Set by scripts/bench_run.py: the process the harness pinned TF32 off in, so a gated row in it "
        "records the flags instead of setting them."),
    "TRUESTAR_BENCH_RUN_NONCE": S(
        "unset", "hex nonce", "none", "bench", "scripts/benchspec.py",
        "Set by scripts/bench_run.py: one value per harness run, recorded in every environment of the "
        "run so an older result file cannot pass as this run's."),
    "TRUESTAR_BENCH_SETTLE_S": S(
        "20", "seconds", "none", "bench", "scripts/benchspec.py",
        "How long a gated row waits for the GPU to go idle before it refuses."),
    "TRUESTAR_BENCH_END_SETTLE_S": S(
        "10", "seconds", "none", "bench", "scripts/benchspec.py",
        "How long the end of run check waits for the bench's own load to drain."),
    "TRUESTAR_BENCH_CLOCK_LOCK_MHZ": S(
        "unset", "MHz", "none", "bench", "scripts/benchspec.py",
        "The SM clock lock the operator declares (it cannot be read back on Windows); a row is quotable "
        "only with a declared lock its sampled clocks hold."),
    "TRUESTAR_BENCH_ADAPTIVE": S(
        "1", "1, 0", "none", "bench", "scripts/truestar_bench_stop.py",
        "1: a bench row stops when its verdict is decisive; 0 runs the fixed max_rounds with the same "
        "bookkeeping. Only how many timing rounds run."),
    "TRUESTAR_BENCH_REL_PRECISION": S(
        "unset", "a fraction, such as 0.03", "none", "bench", "scripts/truestar_bench_stop.py",
        "A bench row also needs this relative half width of its ratio before it stops, for a pass whose "
        "numbers are quoted."),
    "TRUESTAR_BENCH_PYTHON": S(
        "this Python", "interpreter path", "none", "bench", "scripts/fairbench/fb_run.py",
        "The Python the torch side of a fair bench runs under (--python wins)."),
}
del S


GROUPS = ("Verification", "Compiler and kernels", "Lumen", "Metal", "Caches, paths and tools", "Distributed",
          "Benchmark harness")


def group(name: str, sw: Switch) -> str:
    """The section of docs/SWITCHES.md an entry is listed in (one of GROUPS)."""
    if sw.kind == "bench":
        return "Benchmark harness"
    if name.startswith("TRUESTAR_VERIFY") or name in ("TRUESTAR_BIAS_LOG", "TRUESTAR_SENTINELS", "TRUESTAR_RECHECK"):
        return "Verification"
    if name.startswith("TRUESTAR_LUMEN") or name == "TRUESTAR_PTXAS":
        return "Lumen"
    if name.startswith("TRUESTAR_METAL"):
        return "Metal"
    if sw.owner == "parallel/devices.py":
        return "Distributed"
    if sw.bits == "none" or name in ("TRUESTAR_COMPILE_CACHE",):
        return "Caches, paths and tools"
    return "Compiler and kernels"


def scan(root: str, skip: Tuple[str, ...] = ("switches.py",)) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """(mentioned, read) for the Python files under ``root``: every TRUESTAR_ name in the text, and
    every one that is a whole string constant (an environment read, or a name passed to one), each
    with ``path:line`` sites relative to ``root`` in forward slashes. ``skip``: paths relative to
    ``root`` left out (this table itself names every switch)."""
    mentioned: Dict[str, List[str]] = {}
    read: Dict[str, List[str]] = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if rel in skip:
                continue
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            for i, line in enumerate(text.splitlines(), 1):
                for m in NAME.finditer(line):
                    mentioned.setdefault(m.group(0), []).append(f"{rel}:{i}")
            for node in ast.walk(ast.parse(text, filename=path)):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                        and NAME.fullmatch(node.value):
                    read.setdefault(node.value, []).append(f"{rel}:{node.lineno}")
    for d in (mentioned, read):
        for k in d:
            d[k] = sorted(set(d[k]), key=lambda s: (s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])))
    return mentioned, read


def active(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Tuple[str, Optional[Switch]]]:
    """The TRUESTAR_ variables set in ``environ`` (default ``os.environ``): name -> (value, entry),
    the entry None for a name Truestar does not read (a typo, or a switch that was removed)."""
    env = os.environ if environ is None else environ
    return {k: (v, SWITCHES.get(k)) for k, v in sorted(env.items()) if k.startswith("TRUESTAR_")}


# ---------------------------------------------------------------------------------------------- options

_NOT_CHOICES = frozenset({"MB", "integer", "seconds", "directory"})


def choices(name: str) -> Optional[Tuple[str, ...]]:
    """The values a switch accepts when its table row lists them as words (``first, all, 0``), else None
    (a size, a path, a count: anything is passed on). ``unset`` is in the tuple when the row names it."""
    parts = [p.strip() for p in SWITCHES[name].values.split(",")]
    if all(re.fullmatch(r"[A-Za-z0-9_+]+", p) and p not in _NOT_CHOICES for p in parts):
        return tuple(parts)
    return None


def _full_name(key: str) -> str:
    name = key if key.startswith("TRUESTAR_") else "TRUESTAR_" + key.upper()
    return name


def _usage_error(text: str):
    from .codes import CodedError

    class OptionError(CodedError, ValueError):
        code = "TS021"

    return OptionError(text)


def _check(key: str, value) -> Tuple[str, Optional[str]]:
    """(environment name, text or None for unset) for one setting, or a TS021 error."""
    import difflib

    name = _full_name(key)
    sw = SWITCHES.get(name)
    if sw is None or sw.kind != "user":
        user = sorted(n[9:].lower() for n, s in SWITCHES.items() if s.kind == "user")
        near = difflib.get_close_matches(key.lower().removeprefix("truestar_"), user, n=3)
        why = ("is not a setting" if sw is None else
               f"is a {sw.kind} switch, not a setting (docs/SWITCHES.md)")
        hint = f" Did you mean {', '.join(repr(n) for n in near)}?" if near else " The names: `truestar switches --all`."
        raise _usage_error(f"[TS021] truestar.options: {key!r} {why}.{hint}")
    if value is None:
        text = None
    elif isinstance(value, bool):
        text = "1" if value else "0"
    else:
        text = str(value)
    ch = choices(name)
    if text is not None and ch is not None and "unset" in ch and text.strip().lower() == "unset":
        text = None
    if text is not None and ch is not None and text.strip().lower() not in {c.lower() for c in ch}:
        raise _usage_error(f"[TS021] truestar.options: {key}={value!r} is not one of {', '.join(ch)}. "
                           f"{sw.effect}")
    return name, text


class options:
    """Set TRUESTAR_ settings from Python: for the rest of the process, or for one ``with`` block.

    Every setting is a keyword: its name without the ``TRUESTAR_`` prefix, in lower case
    (``verify`` for ``TRUESTAR_VERIFY``). A value is a string, a number, a bool (``True`` is ``1``) or
    None, which removes the setting. Only the settings of docs/SWITCHES.md that are meant for users
    can be set; any other name, and any value outside a setting's listed choices, raises TS021 before
    anything changes. A setting is read when a program is compiled or a check runs, so set it before
    the call it is meant for; it changes nothing in a program that already ran. You need none of
    them: with nothing set you get the defaults.

    Args:
        **settings: name=value pairs, for example ``verify="all"``, ``sentinels="nan"``, ``lumen=True``.
    Returns:
        An object that is a context manager: on exit it puts each setting back to what it was.
        ``options.current()`` gives the settings now set.
    Raises:
        TS021: a name that is not a user setting, or a value outside the setting's choices.
    Example:
        import truestar

        with truestar.options(verify="all"):
            assert truestar.options.current()["verify"] == "all"
        assert "verify" not in truestar.options.current()
    """

    def __init__(self, **settings) -> None:
        resolved = [(k, *_check(k, v)) for k, v in settings.items()]     # every name and value, before any change
        self._saved = {name: os.environ.get(name) for _, name, _ in resolved}
        for _, name, text in resolved:
            if text is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = text

    def __enter__(self) -> "options":
        return self

    def __exit__(self, *exc) -> None:
        for name, old in self._saved.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old

    @staticmethod
    def current() -> Dict[str, str]:
        """The user settings that are set now, as ``{name without TRUESTAR_, lower case: value}``."""
        return {n[9:].lower(): v for n, (v, sw) in active().items() if sw is not None and sw.kind == "user"}
