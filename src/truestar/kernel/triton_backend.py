"""GPU backend: schedule a kernel into one of four loop shapes and generate Triton code.

The scheduler looks only at the structure of the IR, never at op names, so any expression that
fits a shape compiles. The shapes:

* tile: elementwise math plus reductions that all run over one axis (pointwise chains, softmax,
  layer norm, row sums). A program owns a block of rows; the reduced axis maps to the lanes.
* contraction: one sum of a product of two factors (matmul) with arbitrary elementwise math on
  the factors (prologue) and on the result (epilogue). Uses tl.dot.
* attention: sum over keys of (a linear combination of softmax weights) times values, where each
  softmax score is any elementwise function of one dot product, indices and loads. Runs as one
  online softmax pass (flash attention style). This covers score modifications that FlexAttention
  can express, and combinations it cannot (differential attention is two softmaxes in one kernel).
  Causal or windowed masks written as index comparisons are detected and fully masked key
  blocks are skipped.
* anything else raises Unschedulable, and the fusion pass splits the kernel.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import ir, triton_conv
from . import checks as _checks
from .. import _resident
from .ir import (Axis, Binary, Const, Dim, Expr, Index, Kernel, Load, Placeholder, Reduce,
                 Unary, Where, free_axes, top_reduces, walk)


class Unschedulable(Exception):
    """The kernel does not fit any GPU loop shape. The message says why.

    Args:
        message: why the kernel does not fit, a str.
    """


class ConfigResourceError(ValueError):
    """TS700: a compiled launch config needs more local memory (registers spilled by the
    compiler) than this GPU allows, so it is refused before its first launch instead of failing
    inside the CUDA context. The tuner skips such a candidate; a default or forced config raises."""
    code = "TS700"


LOCAL_MAX_PER_THREAD = 512 * 1024  # bytes; CUDA's limit per thread (Programming Guide, appendix 5.1)
LOCAL_SHARE = 4  # local memory for every resident thread may take at most 1/4 of the GPU's memory


def local_bytes(k) -> int:
    """Bytes of local memory (spilled registers; scratch per lane on AMD) per thread of one compiled
    Triton kernel. Triton sets ``n_spills`` only when it loads the binary (``_init_handles``), which
    ``warmup`` does not do: a kernel compiled in this process may already be loaded while the same
    kernel read from Triton's disk cache in a new process is not, and reading the attribute without
    loading gave 0 there. Decisions taken from the spill count (the AMD relief ladder, TS886, and
    the resource check, TS700) then differed between processes for the same program. Load the
    binary first (the launch loads it anyway), so the count is the binary's own in every process."""
    if getattr(k, "n_spills", None) is None and getattr(k, "module", None) is None \
            and hasattr(k, "_init_handles"):
        k._init_handles()
    return int(getattr(k, "n_spills", 0) or 0) * 4


def check_resources(kernels, cfg: Optional[Dict] = None) -> Optional[str]:
    """Why the compiled Triton kernels of one launch cannot run on the current GPU, or None.

    Triton reports a kernel's local memory as ``n_spills`` (CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4).
    The driver reserves that much for every thread that can be resident on every SM, so the check is
    the per thread size against LOCAL_MAX_PER_THREAD and the full reservation against the GPU's
    memory.

    On a ROCm build of torch (``torch.version.hip``) Triton's HIP driver reports the same attribute
    (HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, scratch per lane); the per lane limit is then the
    target's largest scratch per wave divided by its wave size (kernel/rocm.py), and the units are
    CUs."""
    import torch
    for k in kernels:
        local = local_bytes(k)
        if local == 0:
            continue
        what = f"launch config {cfg}" if cfg is not None else "kernel"
        limit, who, unit = LOCAL_MAX_PER_THREAD, "CUDA allows", "SMs"
        if getattr(torch.version, "hip", None):
            from . import rocm
            t = rocm.current_target()
            limit, who, unit = t.scratch_per_lane, f"{t.arch} allows (scratch per lane)", "CUs"
        if local > limit:
            return (f"{what} needs {local} bytes of local memory per thread (registers spilled), "
                    f"above the {limit} {who}")
        pr = torch.cuda.get_device_properties(torch.cuda.current_device())
        total = local * pr.max_threads_per_multi_processor * pr.multi_processor_count
        if total > pr.total_memory // LOCAL_SHARE:
            return (f"{what} needs {local} bytes of local memory per thread, {total / 2 ** 20:.0f} MiB "
                    f"for every resident thread of {pr.multi_processor_count} {unit}, above 1/{LOCAL_SHARE} "
                    f"of the GPU's {pr.total_memory / 2 ** 30:.1f} GiB")
    return None


def _pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


# =========================================================================== plans


@dataclass
class TilePlan:
    """Plan of a tile kernel: output axes split into rows and an optional lane axis, and the reductions
    (inner first) over axes of size ``rsize``. Pointwise kernels have no reductions.
    """
    kind = "tile"
    axes: Tuple[Axis, ...]          # output axes
    lane: Optional[Axis]            # output axis mapped to lanes (None: outputs are per row)
    rows: Tuple[Axis, ...]          # output axes mapped to rows
    reduces: List[Reduce]           # in dependency order (inner first)
    rsize: Optional[ir.Size]        # size of every reduced axis (None for pointwise)
    # names of the outputs with one value per row (over ``rows`` only): a row reduction kernel may
    # also store a row statistic next to its outputs over (rows, lane) (_plan_tile_rows)
    row_outputs: frozenset = frozenset()
    # the two trailing output axes (H, W) when the lane runs over their product: ``lane`` is then
    # an axis of size H * W that no expression names, lane l stands for (l // W, l % W), and the
    # reductions run over that product (a batch norm's sums over a channel's pixels, _plan_tile_rows)
    lane_split: Tuple[Axis, ...] = ()
    # a pointwise kernel that reads an input along a row axis of its output: that input's last
    # (contiguous) dim is indexed by a row axis, and the lane indexes another of its dims (a
    # channels last copy, an [N, C, H, W] value stored as [N, H, W, C]); see TRANSPOSE_TILE
    transposed: bool = False


def _cl_channel_row(k: Kernel, lane: Optional[Axis], rows: Tuple[Axis, ...]) -> Optional[Axis]:
    """The row axis that indexes the channel dim of every channels last buffer a pointwise kernel
    loads (ir.Buffer.cl, memory [N, H, W, C], indexed [N, C, H, W]) when the lane is another axis,
    else None (no such load, or loads that disagree). The kernel's outputs are over other strides
    (a plain [N, C, H, W] store), so a block of rows along the channels reads the buffer in runs
    and the plain loads and stores stay along the lanes."""
    if lane is None or not TRANSPOSE_CL:
        return None
    found = None
    for o in k.outputs:
        for n in ir.walk(o.expr):
            if isinstance(n, Load) and getattr(n.buffer, "cl", False) and len(n.index) == 4:
                c = n.index[1]
                if not isinstance(c, Axis) or c == lane or c not in rows or (found is not None and c != found):
                    return None
                found = c
    return found


# pointwise kernels that load a channels last buffer walk their rows channel first (_cl_channel_row);
# tests turn it off to compare against the plain row order
TRANSPOSE_CL = True


def _transposed_read(k: Kernel, lane: Optional[Axis]) -> bool:
    """True when some load of k's outputs has a row axis as its last index and the lane earlier."""
    if lane is None:
        return False
    for o in k.outputs:
        for n in ir.walk(o.expr):
            if isinstance(n, Load) and len(n.index) >= 2:
                last = n.index[-1]
                if isinstance(last, Axis) and last != lane and lane in n.index[:-1]:
                    return True
    return False


@dataclass
class ContractionPlan:
    """Plan of a contraction kernel: ``sum over k of a * b`` with output axes ``m`` and ``n`` and batch
    axes, plus the precision flags (TF32, float64), whether split K is off for determinism, folded
    axes and twin contractions sharing the operand.
    """
    kind = "contraction"
    red: Reduce
    a: Expr
    b: Expr
    m: Axis
    n: Axis
    k: Axis
    batch: Tuple[Axis, ...]
    tf32: bool = False  # float32 operands may use TF32 tensor cores (set by generate from opts)
    deterministic: bool = False  # no split K: results independent of M and the launch config
    det_mode: bool = False       # the caller's deterministic mode (contractions walk K as it does always)
    # batch axes the right factor does not depend on (a linear layer on [B, T, C] activations),
    # folded into the rows: one program tile covers rows of several batch entries, so a decode
    # step (T = 1) does not run one 16 row tile per sequence, each reading the whole weight
    fold: Tuple[Axis, ...] = ()
    # deterministic strict float32 with a long K: the K range is summed in chunks of this many
    # elements, each from zero, and the chunk sums are added in the order 0, 1, 2, ... (det_k_chunk)
    kchunk: int = 0
    # further sums over K of the same left factor times another right factor, as (reduction, right
    # factor written over this plan's k axis): the gate and up projections of a SwiGLU decode step
    # are one kernel that loads the activation once and keeps one accumulator per weight. Each
    # accumulator is the chain its own kernel would run, so the bits are those of two kernels.
    twins: Tuple = ()
    # row statistics: sums nested in the left factor that depend on the row only (the mean of
    # squares of an RMSNorm in front of a projection). The kernel computes them once per program
    # before the K loop, in an order fixed by PRE_LANES, so the norm needs no kernel of its own.
    pre: Tuple = ()
    # a float64 contraction (a kernel writing a float64 output: a float64 island of a float32
    # program, compiler/lower.py is_island): float64 operands, float64 dots and accumulator, one
    # program along K (the split K workspace holds float32 partials)
    f64: bool = False
    # row sums of the left factor over K, as (output name, reduction): outputs over the rows alone
    # (a linear layer's bias gradient next to its weight gradient, compiler/lower.py _rowsum_groups).
    # Each is the product of the left factor with a column of ones, the same chain of tensor core
    # steps over K as the product's own (_plan_rowsums), run by programs of their own after the tiles.
    rsums: Tuple = ()
    # row reductions over N of an epilogue value, as (output name, reduction, its body over this
    # plan's n axis): a weight gradient's row sums of squares and row flags next to the gradient
    # (compiler/lower.py _monitor_rows_in). Each tile reduces its block in fixed groups of
    # RFOLD_CHUNK columns and stores the chunk values to the workspace; kern_rowfold reduces a
    # row's chunks in the order 0, 1, 2, ... (_plan_rowfold).
    rfold: Tuple = ()


@dataclass
class Term:
    """One term of an attention score: a coefficient times a score whose dot product of ``q`` and ``kk``
    over axis ``c`` stands as a placeholder.
    """
    coef: Expr
    score: Expr       # S with the dot product replaced by Placeholder("dot")
    q: Expr
    kk: Expr
    c: Axis           # contraction axis of the dot product
    full_score: Expr  # S as written


@dataclass
class AttentionPlan:
    """Plan of an attention kernel: queries ``i``, keys ``j`` and head width ``d`` with batch axes, the
    score terms, the causal window offsets, the deterministic split KV choice and the logsumexp output.
    """
    kind = "attention"
    red: Reduce
    v: Expr
    i: Axis
    j: Axis
    d: Axis
    batch: Tuple[Axis, ...]
    terms: List[Term]
    lo_off: Optional[int] = None   # first key = start_m + lo_off (block aligned)
    hi_off: Optional[int] = None   # last key + 1 = start_m + BM + hi_off
    deterministic: bool = False    # split KV chunks follow the key count (decode_kv_chunk), never chosen
                                   # from the SM count, batch or query length
    # query side axes the keys and values do not depend on (the query heads of one KV head in
    # grouped query attention), folded into the rows: one decode program covers every query head
    # of its KV head and reads that head's keys and values once, instead of once per query head.
    # Rows are (fold axes..., i) flattened row major; only for a decode with no index masks.
    fold: Tuple[Axis, ...] = ()
    # a second output: each query row's natural log of the sum of exponentials of its scores, which
    # the online softmax holds anyway as its running max and sum (_plan_attention_lse)
    lse: Optional[ir.Output] = None
    # torch's rule for a query row whose every score is -inf (DUET-508): the output is
    # where(max_j S == -inf, 0, attention), and this is that condition. The epilogue gives it as the
    # online softmax's running max being -inf (_dead_rows_select)
    dead: Optional[Expr] = None
    # each query row's live key range read from buffers (_dyn_bounds): ([loads of the first key],
    # [loads of the last key + 1]); the program walks the key blocks the union of its rows' ranges
    # covers. Empty lists: no such bound.
    dyn: Tuple = ((), ())
    # each query row's interior run read from buffers (_dyn_inner): ([loads of its first key],
    # [loads of its last key + 1]); key blocks inside every row's run need no mask (an interior run
    # is all live). Empty lists: none.
    dyn_in: Tuple = ((), ())


def _dead_rows_select(e: Expr):
    """(condition, attention) of ``where(max_r S == -inf, 0, attention)``, else (None, e)."""
    if not (isinstance(e, Where) and isinstance(e.a, Const) and e.a.value == 0.0
            and isinstance(e.cond, Binary) and e.cond.op == "eq" and ir.is_neg_inf(e.cond.b)
            and isinstance(e.cond.a, Reduce) and e.cond.a.op == "max"):
        return None, e
    return e.cond, e.b


def _plan_attention_lse(k: Kernel) -> Optional[AttentionPlan]:
    """The plan of a two output kernel [attention, log sum exp of its scores], or None.

    Output 0 must fit the attention shape with one softmax of coefficient 1. Output 1 must be
    float32 over output 0's batch and query axes and must be, as an expression,
    ``log(sum_j exp(S))`` with S the very score expression of output 0's softmax (compared
    structurally after renaming the key axis). The attention program then stores
    ``max + log(sum)`` of its online softmax for it: what the attention backward recomputes with a
    pass over all keys when it is not given (compiler/attention_bwd.py). The output is checked
    against the float64 reference of its own expression like any other."""
    o1 = k.outputs[1]
    try:
        sub = Kernel(k.name, [k.outputs[0]])
        p = _plan_attention(sub, sub.reduces())
    except (Unschedulable, ir.IRError):
        return None
    if len(p.terms) != 1 or not _is_one(p.terms[0].coef) or o1.dtype != "float32":
        return None
    if tuple(o1.axes) != tuple(p.batch) + (p.i,):
        return None
    e = o1.expr
    if not (isinstance(e, Unary) and e.op == "log" and isinstance(e.x, Reduce) and e.x.op == "sum"
            and isinstance(e.x.body, Unary) and e.x.body.op == "exp"):
        return None
    if ir.substitute(e.x.body.x, {e.x.axis: p.j}) != p.terms[0].full_score:
        return None
    p.lse = o1
    return p


# Measured 2026-11-28 on an RTX 5070 Ti, the replayed CUDA graph of the truestar serve step (bench
# preset, scripts/profile_b32_step.py): the twin contraction is neutral at 1 and 8 rows (745 against
# 746 us, 755 against 752) and 3% faster at 32 rows (630 against 652 us); the row statistic
# prologue is slower at every row count (802, 805 and 739 us: each program of each projection
# recomputes the norm, which costs more than the norm kernel it removes), so it is opt in.
DECODE_FUSION_DEFAULT = "twin"


def decode_fusion() -> frozenset:
    """The decode step fusions that are on, of {"twin", "norm"} (twin contractions, row statistic
    prologues). TRUESTAR_DECODE_FUSION: 1 or all, 0 or none, twin, norm; default
    DECODE_FUSION_DEFAULT. With one off the fusion pass stores that value as before."""
    v = os.environ.get("TRUESTAR_DECODE_FUSION", DECODE_FUSION_DEFAULT).strip().lower()
    if v in ("1", "all", ""):
        return frozenset(("twin", "norm"))
    if v in ("twin", "norm"):
        return frozenset((v,))
    if v in ("0", "none"):
        return frozenset()
    raise ValueError(f"[TS2212] TRUESTAR_DECODE_FUSION must be 1, 0, all, none, twin or norm, got {v!r}")


def decode_fusion_on() -> bool:
    """True when any decode step fusion is on (``decode_fusion`` is not empty)."""
    return bool(decode_fusion())


def plan(k: Kernel, fused: bool = True):
    """The loop shape of canonical kernel k. fused=False refuses the decode step fusions (a twin
    contraction, a row statistic prologue) for a backend without that codegen; the fusion pass
    then splits the kernel."""
    fused = decode_fusion() if fused else frozenset()
    axes0 = k.outputs[0].axes
    if len(k.outputs) == 2 and k.outputs[1].axes != axes0:
        p = _plan_attention_lse(k)
        if p is not None:
            return p
    if any(o.axes != axes0 for o in k.outputs[1:]):
        p = _plan_rowsums(k, fused)
        if p is not None:
            return p
        p = _plan_rowfold(k, fused)
        if p is not None:
            return p
        return _plan_tile_rows(k)
    reds = k.reduces()
    if not reds:
        lane = axes0[-1] if axes0 else None
        rows = tuple(a for a in axes0 if a != lane)
        chan = _cl_channel_row(k, lane, rows)
        if chan is not None:
            # rows walked with the channel fastest: a block of BR rows reads BR consecutive
            # channels of the [N, H, W, C] buffer, one contiguous run per lane (ir.Buffer.cl)
            return TilePlan(axes0, lane, tuple(a for a in rows if a != chan) + (chan,), [], None,
                            transposed=True)
        return TilePlan(axes0, lane, rows, [], None, transposed=_transposed_read(k, lane))
    errors = []
    for fn in (_plan_attention, _plan_contraction, _plan_tile):
        try:
            if fn is _plan_contraction:
                return fn(k, reds, fused)
            return fn(k, reds)
        except Unschedulable as e:
            errors.append(f"{fn.__name__[6:]}: {e}")
    # convolution and pooling shapes (triton_conv.py), tried last so they never take a kernel
    # one of the shapes above accepts
    for fn in (triton_conv.plan_conv, triton_conv.plan_window):
        try:
            return fn(k)
        except Unschedulable as e:
            errors.append(f"{fn.__name__[5:]}: {e}")
    raise Unschedulable("; ".join(errors))


def rowsums_on() -> bool:
    """TRUESTAR_ROWSUMS (default on): a contraction kernel may also store row sums of its left
    factor over K (ContractionPlan.rsums). 0 plans such a kernel as before (as a row reduction,
    which refuses it), so the lowering keeps each sum in a kernel of its own."""
    return os.environ.get("TRUESTAR_ROWSUMS", "1").strip().lower() not in ("0", "off", "false", "no")


RSUM_LANES = 16   # columns of the block of ones a row sum is dotted with (the narrowest tl.dot block)


def _plan_rowsums(k: Kernel, fused: bool = True) -> Optional[ContractionPlan]:
    """The plan of a contraction kernel that also stores row sums of its left factor, or None.

    The outputs over the kernel's full axes make one contraction plan, as they would alone
    (_plan_contraction), with no twins, row statistics, folded or batch axes. Every other output is
    over the product's rows alone (then unit axes) and is exactly one sum over an axis of K's size
    whose body is the left factor with that axis read as K. Such a sum is computed as the dot
    product of the left factor's blocks with a block of ones: the same tensor core steps over K, in
    the same order, as the product's own chain, so neither the K block (KBLOCK_GRID) nor the output
    tile moves its bits, and its value is that of a contraction with a ones column (a sum of the
    left factor's terms in fixed order, accumulated in float32). It runs in programs of its own,
    one per row block, launched after the product's tiles (gen_contraction, prepare)."""
    if not rowsums_on():
        return None
    axes0 = k.outputs[0].axes
    if len(axes0) != 2:
        return None
    main = [o for o in k.outputs if o.axes == axes0]
    rows = [o for o in k.outputs if o.axes != axes0]
    try:
        sub = ir.kernel(k.name, main)
        reds = sub.reduces()
        if not reds:
            return None
        p = _plan_contraction(sub, reds, fused)
    except (Unschedulable, ir.IRError):
        return None
    if p.kind != "contraction" or p.twins or p.pre or p.fold or p.batch or p.m != axes0[0]             or getattr(p, "f64", False) or _dot_dtype(p.a, p.b) not in ("float16", "bfloat16"):
        return None
    sums = []
    for o in rows:
        if o.axes[:1] != (p.m,) or any(a.size != 1 for a in o.axes[1:]):
            return None
        tops = ir.top_reduces(o.expr)
        if len(tops) != 1 or o.expr != tops[0]:
            return None
        r = tops[0]
        if r.op != "sum" or r.axis.size != p.k.size or ir.contains_reduce(r.body):
            return None
        if ir.substitute(r.body, {r.axis: p.k}) != p.a or free_axes(r) != frozenset({p.m}):
            return None
        sums.append((o.name, r))
    if not sums:
        return None
    p.rsums = tuple(sums)
    return p


def rowfold_on() -> bool:
    """TRUESTAR_ROWFOLD (default on): a contraction kernel may also store row reductions over N of
    its epilogue values (ContractionPlan.rfold). 0 plans such a kernel as before (as a row
    reduction, which refuses it), so the lowering keeps each row reduction in a kernel of its own."""
    return os.environ.get("TRUESTAR_ROWFOLD", "1").strip().lower() not in ("0", "off", "false", "no")


RFOLD_CHUNK = 16   # columns one chunk value of a folded row reduction covers (the smallest BN)
RFOLD_NEUTRAL = {"sum": "0.0", "max": "float('-inf')"}


def _plan_rowfold(k: Kernel, fused: bool = True) -> Optional[ContractionPlan]:
    """The plan of a contraction kernel that also stores row reductions over N of its epilogue
    values, or None.

    The outputs over the kernel's full two axes make a plan on their own (``plan`` of them alone:
    a contraction with no batch, folded axes, twins or row statistics, N a multiple of
    RFOLD_CHUNK). Every other output is over the product's rows alone (then unit axes) and holds
    exactly one reduction, a sum or a max over an axis of N's size whose body, read with that axis
    as N, is an expression of the rows, N and the product itself (no other reduction). In the
    epilogue each tile reduces the body over each aligned group of RFOLD_CHUNK columns by a fixed
    pairwise tree (adjacent columns first: the order never depends on BN, BM, warps or stages) and
    stores the chunk values to the float32 workspace [outputs, rows, N / RFOLD_CHUNK]; the second
    kernel ``kern_rowfold`` reduces a row's chunk values from the neutral value in the order
    0, 1, 2, ... and applies the rest of the output's expression. The values are those of the
    reduction in that fixed order: a bits change against the row kernel of its own, checked
    against float64 with the output's own bound. One program along K (SPLIT_K 1)."""
    if not rowfold_on():
        return None
    rank = max(len(o.axes) for o in k.outputs)
    if rank != 2:
        return None
    axes0 = next(o.axes for o in k.outputs if len(o.axes) == rank)

    def folded(o) -> bool:
        """A row output reducing over N an expression that holds the product (another row output, a
        row sum of the left factor, has no reduction inside its own)."""
        t = ir.top_reduces(o.expr)
        return o.axes != axes0 and len(t) == 1 and t[0].axis.size == axes0[1].size and ir.contains_reduce(t[0].body)

    rows = [o for o in k.outputs if folded(o)]
    rest = [o for o in k.outputs if not folded(o)]
    if not rows or not any(o.axes == axes0 for o in rest):
        return None
    try:
        p = plan(ir.kernel(k.name, rest), fused)
    except (Unschedulable, ir.IRError):
        return None
    if getattr(p, "kind", None) != "contraction" or p.twins or p.pre or p.fold or p.batch or p.kchunk \
            or getattr(p, "f64", False) or p.m != axes0[0] or p.n != axes0[1] \
            or not isinstance(p.n.size, int) or p.n.size % RFOLD_CHUNK or p.n.size < RFOLD_CHUNK:
        return None
    known = {p.red} | {r for r, _ in getattr(p, "rsums", ())}
    folds = []
    for o in rows:
        if o.axes[:1] != (p.m,) or any(a.size != 1 for a in o.axes[1:]):
            return None
        tops = ir.top_reduces(o.expr)
        if len(tops) != 1:
            return None
        r = tops[0]
        if r.op not in RFOLD_NEUTRAL or r.axis.size != p.n.size:
            return None
        body = ir.substitute(r.body, {r.axis: p.n})
        if not free_axes(body) <= {p.m, p.n} or any(x not in known for x in ir.top_reduces(body)):
            return None
        if not free_axes(ir.substitute_reduces(o.expr, lambda x: ir.const(0.0) if x == r else x)) <= {p.m}:
            return None
        folds.append((o.name, r, body))
    if not folds:
        return None
    p.rfold = tuple(folds)
    return p


def _plan_tile_rows(k: Kernel) -> TilePlan:
    """The plan of a row reduction kernel some of whose outputs have one value per row.

    Output 0 is over (rows, lane) and decides the loop shape as before; every other output is
    over the same axes or over the rows alone (the same axis objects, in order, then unit axes
    for kept dims). A row output's
    expression may not depend on the lane, so it is a function of the row's reductions and of
    values that are constant along the row: an RMSNorm's mean of squares next to its normalized
    output, a gradient's row sum of squares next to the optimizer update that reads the gradient.
    The program computes each reduction once and stores the row outputs from the same values the
    lane outputs read, so each output has the bits its own kernel would give with the same launch
    config (tests/test_view_fusion.py). Anything else is refused with the old message."""
    axes0 = k.outputs[0].axes
    msg = "outputs of one GPU kernel must share the same axes"
    if len(axes0) < 2:
        raise Unschedulable(msg)
    rowouts = [o for o in k.outputs[1:] if o.axes != axes0]
    reds = k.reduces()
    if not reds:
        raise Unschedulable(msg + " (a row output needs a row reduction)")
    split = _lane_split(k, rowouts, reds)
    if split is not None:
        return split
    rows, lane = tuple(axes0[:-1]), axes0[-1]
    for o in rowouts:
        # the rows, then any number of unit axes (a kept dim of the reduction)
        tail = o.axes[len(rows):]
        if tuple(o.axes[:len(rows)]) != rows or any(a.size != 1 for a in tail) or lane in free_axes(o.expr):
            raise Unschedulable(msg)
    p = _plan_tile(k, reds)
    if p.lane != lane:
        raise Unschedulable(msg + " (the reductions do not run along the last axis)")
    p.row_outputs = frozenset(o.name for o in rowouts)
    return p


def _lane_split(k: Kernel, rowouts, reds: List[Reduce]) -> Optional[TilePlan]:
    """The plan of a row program whose lane runs over the product of the two trailing output
    axes (H, W), or None. A batch norm backward reads the incoming gradient once per element for
    the input gradient (over [B, C, H, W]) and sums it, and its product with the normalized
    input, over each (b, c) row of H * W pixels (the first stage of the weight and bias
    gradients, one reduction over the merged pixel axis, lower._reduce_runs). With the lane over
    H * W the rows are (B, C) and each reduction is the one the first stage's own kernel runs:
    the same rows, reduced size and so the same launch config (default_config of a tile
    reduction follows the reduced size only), the same block layout and order, the same bits.

    Holds when every output that is not a row output spans the axes of output 0, the row outputs
    are over (B, C) and two unit axes, no output or reduction names a reduction's axis outside it,
    H and W are static and H * W is the size every reduction runs over."""
    axes0 = k.outputs[0].axes
    if len(axes0) < 3 or not rowouts:
        return None
    h, w = axes0[-2], axes0[-1]
    rows = tuple(axes0[:-2])
    if not all(isinstance(a.size, int) and not isinstance(a.size, bool) for a in (h, w)):
        return None
    sizes = {r.axis.size for r in reds}
    if len(sizes) != 1 or next(iter(sizes)) != h.size * w.size or h.size == 1 or w.size == 1:
        return None
    for o in rowouts:
        tail = o.axes[len(rows):]
        if tuple(o.axes[:len(rows)]) != rows or len(tail) not in (0, 2) or any(a.size != 1 for a in tail)                 or {h, w} & free_axes(o.expr):
            return None
    for o in k.outputs:
        if o.name not in {x.name for x in rowouts} and (o.axes != axes0 or any(isinstance(n, Reduce) for n in ir.walk(o.expr))):
            return None     # the outputs over (rows, H, W) read no reduction (_split_outputs)
    red_axes = {r.axis for r in reds}
    for r in reds:
        if free_axes(r) & (red_axes | {h, w}) or _is_outer_product(r):
            return None
    lane = Axis(f"{h.name}_{w.name}_lane", h.size * w.size)
    p = TilePlan(axes0, lane, rows, reds, h.size * w.size)
    p.row_outputs = frozenset(o.name for o in rowouts)
    p.lane_split = (h, w)
    return p


def _lane_ctx(p: TilePlan, ctx: "Ctx", lane: str = "lane", mask: str = "lmask") -> "Ctx":
    """ctx with the lane: the lane axis itself, or for a split lane (``TilePlan.lane_split``) the
    two trailing output axes as the quotient and remainder of the lane index by W."""
    if p.lane_split:
        h, w = p.lane_split
        return ctx.extend({h: (f"({lane} // {w.size})", mask), w: (f"({lane} % {w.size})", mask)})
    return ctx.extend({p.lane: (lane, mask)})


def _plan_tile(k: Kernel, reds: List[Reduce]) -> TilePlan:
    axes = k.outputs[0].axes
    sizes = {r.axis.size for r in reds}
    if len(sizes) != 1:
        raise Unschedulable(f"reductions run over axes of different sizes {sorted(map(str, sizes))}")
    rsize = next(iter(sizes))
    red_axes = {r.axis for r in reds}
    # every reduction result must be one value per row: it may not depend on a reduced axis
    for r in reds:
        if free_axes(r) & red_axes:
            raise Unschedulable("a reduction depends on another reduction's axis (nested contraction)")
    for r in reds:
        if _is_outer_product(r):
            raise Unschedulable("a reduction is a matrix product (each output would redo a "
                                "whole row of work with no reuse)")
    # A reduction that depends on no output axis (a full sum such as a mean's element count or a loss
    # total, inlined into an elementwise reader) is the same number for every output, but each
    # program of the grid would redo all of it: O(outputs x reduced size). The reader of a mean
    # squared error's total over 2 x 256 x 512 elements ran 53 ms instead of microseconds.
    # Over a large output it is refused, so the reduction is stored by its own kernel.
    def _big(s, n):
        return not isinstance(s, int) or s > n
    out_n = 1
    for a in axes:
        out_n = out_n * a.size if isinstance(a.size, int) and isinstance(out_n, int) else None
    for r in reds:
        if not (free_axes(r) & set(axes)) and _big(rsize, 1024) and (out_n is None or out_n > 1024):
            raise Unschedulable("a reduction over no output axis would be recomputed by every program "
                                "(store it once)")
    cands = [a for a in reversed(axes) if a.size == rsize]
    for lane in cands + [None]:
        if all(lane not in free_axes(r) for r in reds):
            rows = tuple(a for a in axes if a != lane)
            if lane is not None and not rows:
                # the output's one axis on the lanes and no row axis: the reductions give a [BR, 1]
                # value, so the stored block is [BR, BC] while its addresses, with no row term, are
                # [1, BC], which Triton refuses (ViT-B/16's step, a kernel over unit axes:
                # DONE_05_ATTNBWD197.md). Such a kernel never compiled; it takes the row plan
                continue
            return TilePlan(axes, lane, rows, reds, rsize)
    raise Unschedulable("no axis assignment fits")  # unreachable: lane None always fits


def _is_outer_product(r: Reduce) -> bool:
    """True if two loads along the reduced axis each miss an output axis the other has."""
    F = free_axes(r)
    if len(F) < 2:
        return False
    sets = []
    for n in ir.walk(r.body):
        if isinstance(n, Load):
            ax = {a for a in n.index if isinstance(a, Axis)}
            if r.axis in ax:
                sets.append(ax & F)
    for s1 in sets:
        for s2 in sets:
            if (s1 - s2) and (s2 - s1):
                return True
    return False


def _split_product(body: Expr) -> Optional[Tuple[Expr, Expr]]:
    if isinstance(body, Binary) and body.op == "mul":
        return body.a, body.b
    return None


TWIN_MAX = 2   # sums over K one twin contraction may hold (the gate and up weights of a SwiGLU)
PRE_MAX = 2    # row statistics one contraction may compute in its prologue
# Lanes of a row statistic: lane l adds the terms l, l + PRE_LANES, l + 2 PRE_LANES, ... in that
# order and the lanes are then added in pairs (0 + 1, 2 + 3, ...; then those sums in pairs; ...).
# Every step is an elementwise add, so the order is the same for every tile, warp count and row
# count. A constant of the codegen, like the K walk: never a launch parameter.
PRE_LANES = 64


def _plan_contraction(k: Kernel, reds: List[Reduce], fused: bool = True) -> ContractionPlan:
    if len(k.outputs) != 1:
        return _plan_shared(k, reds)
    o = k.outputs[0]
    tops = top_reduces(o.expr)
    if fused and tops and (len(tops) > 1 or len(reds) > len(tops)):
        return _plan_step(k, tops, [r for r in reds if r not in tops])
    if len(tops) != 1 or len(reds) != 1:
        raise Unschedulable("needs exactly one reduction")
    return _plan_one(o, tops[0])


def _plan_step(k: Kernel, tops: List[Reduce], nested: List[Reduce]) -> ContractionPlan:
    """The fused contraction of a decode step: the left factor has one row per entry of the folded
    batch axes (M = 1, a [rows, 1, K] activation). It may hold row statistics (`pre`) and several
    sums over K of the one left factor times different right factors (`twins`). Larger M keeps
    one kernel per sum and a stored norm: those tiles were measured with one weight in shared
    memory and without a prologue."""
    modes = decode_fusion()
    if len(tops) > TWIN_MAX or len(nested) > PRE_MAX or (len(tops) > 1 and "twin" not in modes) \
            or (nested and "norm" not in modes):
        raise Unschedulable("needs exactly one reduction")
    o = k.outputs[0]
    p = _plan_one(o, tops[0])
    if not (isinstance(p.m.size, int) and p.m.size == 1) or p.batch or not p.fold:
        raise Unschedulable("needs exactly one reduction (the fused forms are for a decode step: "
                            "one row per folded batch entry)")
    inside = set(ir.walk(p.a))
    rows = set(p.fold) | {p.m}
    for r in nested:
        if r not in inside or r.op != "sum" or ir.contains_reduce(r.body) or not free_axes(r) <= rows:
            raise Unschedulable("a nested reduction must be a row sum inside the left factor")
        if not free_axes(r.body) <= rows | {r.axis}:
            raise Unschedulable("a row statistic may read the row and its own axis only")
    if ir.contains_reduce(p.b):
        raise Unschedulable("the right factor holds a reduction")
    p.pre = tuple(nested)
    twins = []
    fold = set(p.fold)
    for r in tops[1:]:
        if r.op != "sum" or r.axis.size != p.k.size:
            raise Unschedulable("twin sums must run over the same K")
        ab = _split_product(r.body)
        if ab is None:
            raise Unschedulable("the summed body is not a product")
        a2, b2 = (ir.substitute(x, {r.axis: p.k}) for x in ab)
        if a2 != p.a:
            raise Unschedulable("twin sums must share the left factor")
        fb = free_axes(b2)
        if p.n not in fb or not fb <= {p.n, p.k}:
            raise Unschedulable("a twin right factor must be a weight over the same N and K")
        if ir.contains_reduce(b2) or _dot_dtype(p.a, b2) != _dot_dtype(p.a, p.b):
            raise Unschedulable("twin sums must share the operand precision")
        twins.append((r, b2))
    p.twins = tuple(twins)
    return p


def _emit_row_stats(em: Emitter, p: ContractionPlan, base) -> None:
    """The row statistics of `p.pre` as (BM, 1) values, computed before the K loop (PRE_LANES)."""
    for t, r in enumerate(p.pre):
        name, J = f"pre{t}", em.size(r.axis.size)
        em.line(f"{name} = tl.zeros((BM, {PRE_LANES}), tl.float32)")
        em.line(f"for j0 in range(0, {J}, {PRE_LANES}):")
        em.push()
        em.line(f"rj = j0 + tl.arange(0, {PRE_LANES})")
        em.line(f"mj = rj[None, :] < {J}")
        ctx = Ctx({**base, p.m: (_mrow(p), "mm"), r.axis: ("rj[None, :]", "mj")}, {})
        v = em.ex(r.body, ctx)
        em.line(f"{name} = {name} + tl.where(mj & mm, {v}, 0.0)")
        em.pop()
        n = PRE_LANES
        while n > 1:
            n //= 2
            em.line(f"{name}_lo, {name}_hi = tl.split(tl.reshape({name}, (BM, {n}, 2)))")
            em.line(f"{name} = {name}_lo + {name}_hi")
        em.values[r] = name


def _plan_shared(k: Kernel, reds: List[Reduce]) -> ContractionPlan:
    """Several outputs share one product: each output is an epilogue of the same accumulator (a
    weight gradient and the optimizer update that reads it, compiler/lower.py _wgrad_groups). The K
    walk is the one of the product alone, so every output gets the accumulator the one output
    kernel would store; an output may also read none of it (a pure epilogue value)."""
    tops = []
    for out in k.outputs:
        t = top_reduces(out.expr)
        if len(t) > 1:
            raise Unschedulable("the outputs of a contraction kernel share one product")
        tops += [r for r in t if r not in tops]
    if len(tops) != 1 or len(reds) != 1:
        raise Unschedulable("the outputs of a contraction kernel share one product")
    return _plan_one(k.outputs[0], tops[0])


def _plan_one(o, red: Reduce) -> ContractionPlan:
    if red.op != "sum":
        raise Unschedulable("the reduction is not a sum")
    ab = _split_product(red.body)
    if ab is None:
        raise Unschedulable("the summed body is not a product")
    a, b = ab
    P = set(o.axes)
    fa, fb = free_axes(a), free_axes(b)
    # the tile axes are the last output axes found only in one factor; the rest are batch axes
    ms = [x for x in o.axes if x in fa and x not in fb]
    ns = [x for x in o.axes if x in fb and x not in fa]
    if not ms or not ns:
        raise Unschedulable("needs an output axis only in the left factor and one only in the right")
    m, n = ms[-1], ns[-1]
    batch = tuple(x for x in o.axes if x not in (m, n))
    if not fa <= set(batch) | {m, red.axis} or not fb <= set(batch) | {n, red.axis}:
        raise Unschedulable("a factor depends on an axis it cannot")
    fold = tuple(x for x in batch if x not in fb)
    if len(fold) != len(batch):
        fold = ()       # only all or nothing: the program grid keeps one batch axis or none
    return ContractionPlan(red, a, b, m, n, red.axis, tuple(x for x in batch if x not in fold), fold=fold)


def _softmax_terms(w: Expr, j: Axis):
    """Decompose w into [(coef, S, M, L)] with w = sum coef * exp(S - M) / L, or None."""
    if isinstance(w, Binary) and w.op == "div":
        num, den = w.a, w.b
        if (isinstance(num, Unary) and num.op == "exp" and isinstance(num.x, Binary)
                and num.x.op == "sub" and isinstance(num.x.b, Reduce)
                and isinstance(den, Reduce)):
            s, mx, l = num.x.a, num.x.b, den
            if (mx.op == "max" and l.op == "sum"
                    and mx.body == ir.substitute(s, {j: mx.axis})
                    and l.body == ir.exp(ir.substitute(s, {j: l.axis}) - mx)
                    and j in free_axes(s)):
                return [(Const(1.0), s, mx, l)]
        if j not in free_axes(den) and not ir.contains_reduce(den):
            t = _softmax_terms(num, j)
            return None if t is None else [(c / den, s, m, l) for c, s, m, l in t]
        return None
    if isinstance(w, Binary) and w.op == "mul":
        for x, y in ((w.a, w.b), (w.b, w.a)):
            if j not in free_axes(y) and not ir.contains_reduce(y):
                t = _softmax_terms(x, j)
                if t is not None:
                    return [(c * y if not _is_one(c) else y, s, m, l) for c, s, m, l in t]
        return None
    if isinstance(w, Binary) and w.op in ("add", "sub"):
        ta, tb = _softmax_terms(w.a, j), _softmax_terms(w.b, j)
        if ta is None or tb is None:
            return None
        if w.op == "sub":
            tb = [(-c, s, m, l) for c, s, m, l in tb]
        return ta + tb
    if isinstance(w, Unary) and w.op == "neg":
        t = _softmax_terms(w.x, j)
        return None if t is None else [(-c, s, m, l) for c, s, m, l in t]
    return None


def _is_one(e):
    return isinstance(e, Const) and e.value == 1.0


def _plan_attention(k: Kernel, reds: List[Reduce]) -> AttentionPlan:
    if len(k.outputs) != 1:
        raise Unschedulable("attention kernels have one output")
    o = k.outputs[0]
    dead, body = _dead_rows_select(o.expr)
    tops = top_reduces(body)
    if len(tops) != 1 or tops[0].op != "sum":
        raise Unschedulable("needs one top level sum over keys")
    red = tops[0]
    ab = _split_product(red.body)
    if ab is None:
        raise Unschedulable("the summed body is not weights times values")
    j = red.axis
    w, v = (ab if ir.contains_reduce(ab[0]) else (ab[1], ab[0]))
    if ir.contains_reduce(v) or not ir.contains_reduce(w):
        raise Unschedulable("no softmax weight found")
    P = set(o.axes)
    fw, fv = free_axes(w), free_axes(v)
    i_s = (fw & P) - fv
    d_s = (fv & P) - fw
    if not i_s or len(d_s) != 1:
        raise Unschedulable("needs one query axis in the weights and one value axis in the values")
    i, d = _query_axis(o, w, j, i_s), next(iter(d_s))
    batch = tuple(x for x in o.axes if x not in (i, d))
    B = set(batch)
    if not fw <= B | {i, j} or not fv <= B | {j, d}:
        raise Unschedulable("weights or values depend on an axis they cannot")
    raw = _softmax_terms(w, j)
    if raw is None:
        raise Unschedulable("weights are not a linear combination of softmaxes over the key axis")
    merged: Dict[Expr, Expr] = {}
    order: List[Expr] = []
    for c, s, _, _ in raw:
        if s in merged:
            merged[s] = merged[s] + c
        else:
            merged[s] = c
            order.append(s)
    terms = []
    for s in order:
        coef = merged[s]
        if not free_axes(coef) <= B | {i}:
            raise Unschedulable("a softmax coefficient depends on the key or value axis")
        dots = top_reduces(s)
        if len(dots) != 1 or dots[0].op != "sum":
            raise Unschedulable("each score must contain exactly one dot product")
        dot = dots[0]
        qk = _split_product(dot.body)
        if qk is None:
            raise Unschedulable("the score's reduction is not a dot product")
        q, kk = qk if j not in free_axes(qk[0]) else (qk[1], qk[0])
        c = dot.axis
        if not free_axes(q) <= B | {i, c} or not free_axes(kk) <= B | {j, c}:
            raise Unschedulable("query or key factor depends on an axis it cannot")
        if ir.contains_reduce(q) or ir.contains_reduce(kk):
            raise Unschedulable("query or key factor contains a reduction")
        smod = ir.substitute(s, {dot: Placeholder("dot")})
        if ir.contains_reduce(smod):
            raise Unschedulable("the score contains a second reduction")
        terms.append(Term(coef, smod, q, kk, c, s))
    p = AttentionPlan(red, v, i, j, d, batch, terms)
    if dead is not None:
        # the max must be over the keys of the one softmax's own scores: the online softmax's
        # running max is then that max
        mx = dead.a
        if len(terms) != 1 or ir.substitute(mx.body, {mx.axis: j}) != terms[0].full_score:
            raise Unschedulable("the zero row select does not read the softmax's own scores")
        p.dead = dead
    _mask_bounds(p)
    p.dyn = _dyn_bounds(p)
    p.dyn_in = _dyn_inner(p)
    _fold_query_heads(p, i_s - {i})
    return p


def _dyn_cond(c: Expr, i: Axis, j: Axis, B):
    """("lo", load) for ``j >= load``, ("hi", load) for ``j < load``, where the load reads a buffer
    at the query row (and batch axes) only: a row's first live key and last live key + 1
    (compiler/lower.py mask_live_ranges). None for any other comparison."""
    if not (isinstance(c, Binary) and c.op in ("ge", "lt") and isinstance(c.a, Index) and c.a.axis == j
            and isinstance(c.b, Load) and not c.b.is_strided):
        return None
    ax = set(c.b.axes())
    if i not in ax or not ax <= set(B) | {i}:
        return None
    return ("lo" if c.op == "ge" else "hi"), c.b


def _dyn_bounds(p: AttentionPlan):
    """(lo loads, hi loads) of the key range every term's top mask chain bounds by a row's own
    range values (_dyn_cond). A key outside [min over rows of lo, max over rows of hi) is masked for
    every row of a program in each such term, so the walk may leave its block out. Each term must
    have the bound (one term without it: none); a term's several bounds keep its first."""
    los, his = [], []
    for t in p.terms:
        tl_, th_ = None, None
        for c in _mask_chain(t.score):
            d = _dyn_cond(c, p.i, p.j, p.batch)
            if d is None:
                continue
            if d[0] == "lo" and tl_ is None:
                tl_ = d[1]
            if d[0] == "hi" and th_ is None:
                th_ = d[1]
        los.append(tl_)
        his.append(th_)
    lo = () if any(x is None for x in los) else tuple(dict.fromkeys(los))
    hi = () if any(x is None for x in his) else tuple(dict.fromkeys(his))
    return lo, hi


def _dyn_run(c: Expr, i: Axis, j: Axis, B):
    """(lo load, hi load) for ``x | (j >= lo & j < hi)``, either side of the or, with both bounds
    row range loads (_dyn_cond): a mask written with the row's interior run (compiler/lower.py
    mask_live_ranges), true inside the run. None for any other conjunct."""
    if not (isinstance(c, Binary) and c.op == "or"):
        return None
    for run in (c.b, c.a):
        parts = _conjuncts(run)
        if len(parts) != 2:
            continue
        d = [_dyn_cond(x, i, j, B) for x in parts]
        if all(x is not None for x in d) and {x[0] for x in d} == {"lo", "hi"}:
            return tuple(x[1] for x in sorted(d, key=lambda x: x[0] != "lo"))
    return None


def _dyn_inner(p: AttentionPlan):
    """(lo loads, hi loads) of the interior runs every term's top mask chain carries (_dyn_run): keys
    in [max over rows of lo, min over rows of hi) are inside each row's run, where that conjunct, the
    row range bounds (_dyn_cond) and so the whole chain hold. Each term must have one, else none."""
    los, his = [], []
    for t in p.terms:
        r = next((x for x in (_dyn_run(c, p.i, p.j, p.batch) for c in _mask_chain(t.score)) if x), None)
        if r is None:
            return (), ()
        los.append(r[0])
        his.append(r[1])
    return tuple(dict.fromkeys(los)), tuple(dict.fromkeys(his))


def _strip_dyn(score: Expr, i: Axis, j: Axis, B) -> Expr:
    """The score with every analysed index comparison, row range bound and interior run conjunct
    removed from its top mask chain: equal to the score on key blocks inside every row's interior
    run (and inside the analysed index bounds)."""
    if isinstance(score, Where) and ir.is_neg_inf(score.b):
        inner = _strip_dyn(score.a, i, j, B)
        keep = [c for c in _conjuncts(score.cond) if _cond_bound(c, i, j) is None
                and _dyn_cond(c, i, j, B) is None and _dyn_run(c, i, j, B) is None]
        if not keep:
            return inner
        cond = keep[0]
        for c in keep[1:]:
            cond = Binary("and", cond, c)
        return Where(cond, inner, score.b)
    return score


def _strip_run(score: Expr, i: Axis, j: Axis, B) -> Expr:
    """The score with the interior run conjunct (_dyn_run, ``mask | run``) removed from its top mask
    chain, every other conjunct kept: equal to the score on every row whose live keys are one whole
    run (its range bounds then select exactly the keys where the mask is true), with no mask load."""
    if isinstance(score, Where) and ir.is_neg_inf(score.b):
        inner = _strip_run(score.a, i, j, B)
        keep = [c for c in _conjuncts(score.cond) if _dyn_run(c, i, j, B) is None]
        if not keep:
            return inner
        cond = keep[0]
        for c in keep[1:]:
            cond = Binary("and", cond, c)
        return Where(cond, inner, score.b)
    return score


def _query_axis(o, w: Expr, j: Axis, cands) -> Axis:
    """The query axis among the output axes the weights carry and the values do not. One axis is
    plain attention; grouped query attention adds the query heads of one KV head (q split into
    [kv heads, group], k and v broadcast over the group). The query axis is the one an index mask
    compares with the keys (causal, sliding window), else the last of them in output order (the
    sequence axis follows the heads in [..., heads, group, T, D])."""
    if len(cands) == 1:
        return next(iter(cands))
    for x in cands:
        if _any_bound(w, x, j):
            return x
    return [x for x in o.axes if x in cands][-1]


def _any_bound(e: Expr, i: Axis, j: Axis) -> bool:
    """Whether some where(cond, s, -inf) inside e compares key j with query i."""
    for n in ir.walk(e):
        if isinstance(n, Where) and ir.is_neg_inf(n.b) and                 any(_cond_bound(c, i, j) is not None for c in _conjuncts(n.cond)):
            return True
    return False


def _fold_query_heads(p: AttentionPlan, extra) -> None:
    """Fold the extra query side axes (grouped query heads) into the rows when that keeps a
    decode tile: static sizes, at most DECODE_ROWS rows in all, and no index mask (the folded rows
    are not consecutive queries, so the start_m key bounds would not hold). Else they stay batch
    axes (one program per query head, each reading the keys of its KV head; same result bits)."""
    if not extra:
        return
    fold = tuple(x for x in p.batch if x in extra)
    sizes = [x.size for x in fold + (p.i,)]
    if not all(isinstance(s, int) for s in sizes) or _prod(fold + (p.i,), {}) > DECODE_ROWS:
        return
    if p.lo_off is not None or p.hi_off is not None or _interior_bounds(p) != (None, None):
        return
    # row range loads (_dyn_bounds, _dyn_inner) read at a folded head would differ along the folded
    # rows; read at the query row and the KV batch axes only (a decode mask row shared by every
    # head), each folded row evaluates them at its own query index (_irow), the program takes the
    # smallest first and largest last key of its rows as before, and a row's keys outside its own
    # range stay masked by its score: the same blocks in the same order per row, the same bits
    rng = [x for side in tuple(p.dyn) + tuple(p.dyn_in) for x in side]
    if any(set(x.axes()) & set(fold) for x in rng):
        return
    if any(_any_bound(t.score, p.i, p.j) for t in p.terms):
        return
    if any(x in free_axes(t.kk) for t in p.terms for x in fold):
        return
    p.fold = fold
    p.batch = tuple(x for x in p.batch if x not in extra)


def att_rows(p, env: Dict[str, int]) -> int:
    """Query rows of an attention launch: the query axis times the folded query heads."""
    return _prod(tuple(getattr(p, "fold", ())) + (p.i,), env)


def unfold_attention(p, o) -> "AttentionPlan":
    """The same plan with the folded query heads back on the grid as batch axes (backends whose
    attention shape has one query axis per program)."""
    if not getattr(p, "fold", ()):
        return p
    import dataclasses
    keep = set(p.batch) | set(p.fold)
    return dataclasses.replace(p, batch=tuple(x for x in o.axes if x in keep), fold=())


def _affine(e: Expr, i: Axis, j: Axis):
    """e as {i: a, j: b, None: c} if it is affine in the two indices, else None."""
    if isinstance(e, Const) and not isinstance(e.value, bool):
        return {None: e.value}
    if isinstance(e, Index) and e.axis in (i, j):
        return {e.axis: 1.0}
    if isinstance(e, Binary) and e.op in ("add", "sub"):
        a, b = _affine(e.a, i, j), _affine(e.b, i, j)
        if a is None or b is None:
            return None
        sgn = 1.0 if e.op == "add" else -1.0
        out = dict(a)
        for key, val in b.items():
            out[key] = out.get(key, 0.0) + sgn * val
        return out
    if isinstance(e, Unary) and e.op == "neg":
        a = _affine(e.x, i, j)
        return None if a is None else {key: -val for key, val in a.items()}
    return None


def _conjuncts(c: Expr):
    if isinstance(c, Binary) and c.op == "and":
        return _conjuncts(c.a) + _conjuncts(c.b)
    return [c]


def _cond_bound(c: Expr, i: Axis, j: Axis):
    """(l, h) for one comparison: the key j is allowed iff i + l <= j (l) and j <= i + h (h).
    Either is None when the comparison gives no such bound; the result is None when the
    comparison is not an affine index comparison of the form j OP i + const."""
    if not (isinstance(c, Binary) and c.op in ("le", "lt", "ge", "gt")):
        return None
    a, b = _affine(c.a, i, j), _affine(c.b, i, j)
    if a is None or b is None:
        return None
    diff = dict(a)  # lhs - rhs
    for key, val in b.items():
        diff[key] = diff.get(key, 0.0) - val
    cj, ci, c0 = diff.get(j, 0.0), diff.get(i, 0.0), diff.get(None, 0.0)
    op = c.op
    if cj == -1.0:
        cj, ci, c0 = 1.0, -ci, -c0
        op = {"le": "ge", "lt": "gt", "ge": "le", "gt": "lt"}[op]
    if cj != 1.0 or ci != -1.0 or c0 != int(c0):
        return None
    c0 = int(c0)  # j - i + c0 OP 0, so j OP i - c0
    h = {"le": -c0, "lt": -c0 - 1}.get(op)
    l = {"ge": -c0, "gt": -c0 + 1}.get(op)
    return l, h


def _mask_chain(score: Expr):
    """Conjuncts of the where(cond, s, -inf) chain at the top of a score."""
    conds = []
    e = score
    while isinstance(e, Where) and ir.is_neg_inf(e.b):
        conds += _conjuncts(e.cond)
        e = e.a
    return conds


def _term_bounds(score: Expr, i: Axis, j: Axis):
    """Key range allowed by index comparisons that send the score to -inf when false:
    (lo, hi) with lo the offset of the first key from start_m and hi the offset of the last key
    plus one from start_m + BM (each None when unbounded)."""
    lo = hi = None
    for c in _mask_chain(score):
        b = _cond_bound(c, i, j)
        if b is None:
            continue
        l, h = b
        if h is not None:
            hi = h if hi is None else min(hi, h)
        if l is not None:
            lo = l if lo is None else max(lo, l)
    return lo, hi


def _strip_bounds(score: Expr, i: Axis, j: Axis) -> Expr:
    """The score with every analysed index comparison removed from its top mask chain. Equal to
    the score on key blocks where all those comparisons hold for every row (interior blocks)."""
    if isinstance(score, Where) and ir.is_neg_inf(score.b):
        inner = _strip_bounds(score.a, i, j)
        keep = [c for c in _conjuncts(score.cond) if _cond_bound(c, i, j) is None]
        if not keep:
            return inner
        cond = keep[0]
        for c in keep[1:]:
            cond = Binary("and", cond, c)
        return Where(cond, inner, score.b)
    return score


def _interior_bounds(p: "AttentionPlan"):
    """(l, h): key blocks within [start_m + BM - 1 + l, start_m + h] need no index mask for any
    term. None when no term bounds that side."""
    ls, hs = [], []
    for t in p.terms:
        for c in _mask_chain(t.score):
            b = _cond_bound(c, p.i, p.j)
            if b is None:
                continue
            if b[0] is not None:
                ls.append(b[0])
            if b[1] is not None:
                hs.append(b[1])
    return (max(ls) if ls else None), (min(hs) if hs else None)


def _mask_bounds(p: AttentionPlan):
    los, his = [], []
    for t in p.terms:
        lo, hi = _term_bounds(t.score, p.i, p.j)
        los.append(lo)
        his.append(hi)
    # the loop must cover every term, so take the loosest bound; one unbounded term disables it
    p.lo_off = None if any(x is None for x in los) else min(los)
    p.hi_off = None if any(x is None for x in his) else max(his)


LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def _scale_expr(e: Expr, c: float) -> Expr:
    """c * e with the multiplication folded into constants where the structure allows (a score
    written as dot * scale becomes dot * (scale * c), masks keep their -inf)."""
    if isinstance(e, Const) and not isinstance(e.value, bool):
        return Const(e.value * c)
    if isinstance(e, Where):
        return Where(e.cond, _scale_expr(e.a, c), _scale_expr(e.b, c))
    if isinstance(e, Unary) and e.op == "neg":
        return Unary("neg", _scale_expr(e.x, c))
    if isinstance(e, Binary) and e.op == "mul":
        if isinstance(e.b, Const) and not isinstance(e.b.value, bool):
            return Binary("mul", e.a, Const(e.b.value * c))
        if isinstance(e.a, Const) and not isinstance(e.a.value, bool):
            return Binary("mul", Const(e.a.value * c), e.b)
    if isinstance(e, Binary) and e.op in ("add", "sub"):
        return Binary(e.op, _scale_expr(e.a, c), _scale_expr(e.b, c))
    return Binary("mul", e, Const(c))


# =========================================================================== code emission


_NEUTRAL = {"sum": "0.0", "max": "float('-inf')", "min": "float('inf')"}
# max and min propagate NaN, as torch and the float64 reference do. Triton's defaults (tl.maximum,
# tl.minimum, and the combine of tl.max and tl.min) are maxnum / minnum, which return the number
# when one side is NaN: a GPU max over a row with a NaN gave the row's largest number. On NVIDIA
# the NaN form is one instruction (max.NaN.f32); on numbers both forms give the same bits.
_PROPAGATE_NAN = "propagate_nan=tl.PropagateNan.ALL"


def _extreme(op: str, a: str, b: str) -> str:
    """Code for max(a, b) or min(a, b) (op "max"/"maximum" or "min"/"minimum"), NaN propagating."""
    fn = "tl.maximum" if op in ("max", "maximum") else "tl.minimum"
    return f"{fn}({a}, {b}, {_PROPAGATE_NAN})"


def _combine(op: str, acc: str, v: str) -> str:
    """acc combined with v by a reduction's op (sum, max or min)."""
    return f"{acc} + {v}" if op == "sum" else _extreme(op, acc, v)


def _reduce_call(op: str, x: str) -> str:
    """A whole block reduction over axis 1, kept as (BR, 1): tl.sum, or max / min through the NaN
    propagating combines of HEADER."""
    if op == "sum":
        return f"tl.sum({x}, axis=1, keep_dims=True)"
    return f"tl.reduce({x}, 1, {'_ts_max' if op == 'max' else '_ts_min'}, keep_dims=True)"


class Ctx:
    """How each axis is indexed in the current block: axis -> (index code, mask code or None)."""

    def __init__(self, m: Dict[Axis, Tuple[str, Optional[str]]], env_syms: Dict[str, str]):
        self.m = dict(m)
        self.syms = env_syms

    def with_(self, **_):
        """This context unchanged; keyword arguments are accepted and ignored.

        Args:
            **_: ignored.

        Returns:
            ``self``.
        """
        return self

    def extend(self, extra: Dict[Axis, Tuple[str, Optional[str]]]) -> "Ctx":
        """A new context with more axes indexed.

        Args:
            extra: axis to (index code, mask code or None) entries added over the current ones.

        Returns:
            The new ``Ctx``.
        """
        m = dict(self.m)
        m.update(extra)
        return Ctx(m, self.syms)


_F32_NORMAL_MIN = 2.0 ** -126
_F32_MAX = (2.0 - 2.0 ** -23) * 2.0 ** 127


def _f32_literal(v: float) -> str:
    """A finite float constant of a float32 kernel, as the float32 number it rounds to. Triton types
    a Python float outside float32's normal range (a subnormal, or 1.4e-76, the vector norm's
    ``tiny * tiny`` clamp) as float64, and an op reading it then runs in float64: ``maximum`` turned
    the sum of squares into float64 and ``sqrt_rn`` refused it (every vector norm on CUDA failed to
    compile). The float32 program rounds the constant to float32 like any other operand: to zero, to
    a subnormal (written by its bits, which Triton keeps as float32) or to infinity."""
    import struct
    if v == 0.0 or _F32_NORMAL_MIN <= abs(v) <= _F32_MAX:
        return repr(v)
    if abs(v) > _F32_MAX:       # below the midpoint to the next power of two it rounds to the largest
        return repr(math.copysign(_F32_MAX, v)) if abs(v) < _F32_MAX + 2.0 ** 103 else (
            "float('inf')" if v > 0 else "float('-inf')")
    v32 = struct.unpack("<f", struct.pack("<f", v))[0]
    if v32 == 0.0:
        return "-0.0" if math.copysign(1.0, v32) < 0 else "0.0"
    bits = struct.unpack("<i", struct.pack("<f", v32))[0]
    return f"tl.cast({bits}, tl.float32, bitcast=True)"


class Emitter:
    """Builds the body of one Triton kernel line by line, naming every value once per scope so an
    expression is emitted once and reused.

    Args:
        k: the canonical kernel.
        opts: the compile options (``checks``, ``check_loads``, math mode and the rest).
    """
    def __init__(self, k: Kernel, opts: Dict):
        self.k = k
        self.opts = opts
        self.lines: List[str] = []
        self.ind = 1
        self.scopes: List[Dict[str, str]] = [{}]
        self.floor = 0      # scopes below this index are not searched (isolate)
        self.n = 0
        self.values: Dict[Expr, str] = {}   # reductions and placeholders already computed
        self.ht: Dict[Expr, object] = {}    # half tables (kernel/halftable.py): node -> Site (gen_tile)
        self.ht_off = False
        # math dtype: float32, or float64 for a kernel that writes a float64 output (a float64 island
        # in a float32 program: compiler/lower.py is_island). Every other kernel is unchanged.
        self.cdt = "tl.float64" if any(o.dtype == "float64" for o in k.outputs) else "tl.float32"
        # compiled in checks (kernel/checks.py): classes this kernel flags into p_chk
        self.checks = frozenset(c for c in str(opts.get("checks", "")).split(",") if c)
        # buffers checked where they are loaded: "b0:nan;b3:nan+inf" (canonical names)
        self.load_checks: Dict[str, List[str]] = {}
        for part in str(opts.get("check_loads", "")).split(";"):
            if part:
                name, cls = part.split(":")
                self.load_checks[name] = cls.split("+")

    # ---- lines and variables
    def line(self, s: str):
        """Append one source line at the current indentation.

        Args:
            s: the line, without indentation.
        """
        self.lines.append("    " * self.ind + s)

    def var(self, code: str, prefix="t") -> str:
        """The variable holding ``code``: an existing one from a visible scope, else a new assignment.

        Args:
            code: the Triton expression.
            prefix: the prefix of a new variable name.

        Returns:
            The variable name.
        """
        for sc in reversed(self.scopes[self.floor:]):
            if code in sc:
                return sc[code]
        name = f"{prefix}{self.n}"
        self.n += 1
        self.line(f"{name} = {code}")
        self.scopes[-1][code] = name
        return name

    def fresh(self, prefix: str) -> str:
        """A new unique variable name; nothing is emitted.

        Args:
            prefix: the name prefix.

        Returns:
            The name.
        """
        name = f"{prefix}{self.n}"
        self.n += 1
        return name

    def push(self):
        """Open a nested scope and indent one level."""
        self.scopes.append({})
        self.ind += 1

    def isolate(self):
        """From here on no value emitted before is reused (each load and each operation is
        emitted again), so what follows shares no value with what came before."""
        self.scopes.append({})
        self.floor = len(self.scopes) - 1

    def pop(self):
        """Close the innermost scope and dedent one level."""
        self.scopes.pop()
        self.ind -= 1

    # ---- sizes
    def size(self, s) -> str:
        """The source for a size: the literal for an int, else its ``S_<name>`` argument.

        Args:
            s: an int or a symbolic size.

        Returns:
            The code.
        """
        return str(s) if isinstance(s, int) else f"S_{s.name}"

    # ---- expressions
    def load(self, n: Load, ctx: Ctx, raw: bool = False) -> str:
        """Emit the masked load of a ``Load`` node and return its variable.

        Offsets are the axis indices times the buffer's strides; masks of the indexed axes are joined.
        A buffer with load checks also stores the NaN or inf flag where it is read.

        Args:
            n: the load node.
            ctx: how each axis is indexed in this block.
            raw: keep the buffer's dtype instead of converting to the math dtype.

        Returns:
            The variable name.

        Raises:
            IRError: when a vectorized buffer is read along its last dim at an index other than the lanes
                (an internal error).
        """
        if n.is_strided:
            return triton_conv.emit_strided_load(self, n, ctx, raw)
        b = n.buffer
        off, masks = [], []
        last = len(n.index) - 1
        for d, a in enumerate(n.index):
            if isinstance(a, Axis):
                idx, mk = ctx.m[a]
                if b.vec and d == last:
                    # vectors of at most b.vec elements along the lanes (ir.Buffer.vec): the lane
                    # index is an arange, contiguous over the whole block, so the hint holds
                    if idx != "lane":
                        raise ir.IRError(f"internal: buffer {b.name} asks for loads of {b.vec} elements "
                                      f"along its last dim, which this kernel reads at {idx}, not the lanes")
                    idx = f"tl.max_contiguous(lane, [1, {b.vec}])"
                off.append(f"({idx}) * st_{b.name}_{d}")
                if mk and mk not in masks:
                    masks.append(mk)
            elif a:
                off.append(f"{a} * st_{b.name}_{d}")
        offs = " + ".join(off) if off else "0"
        mask = " & ".join(masks)
        code = f"tl.load(p_{b.name} + {offs}" + (f", mask={mask}, other=0.0)" if mask else ")")
        if b.dtype == "uint8":
            # a boolean mask's bytes read as the 32 bit words that hold them, then the byte shifted
            # out: no 8 bit value enters the kernel. Triton sizes a dot's operand packing (kWidth)
            # from the narrowest type it finds behind the operands, and the scores' select on an 8 bit
            # load made both attention dots pack 4 and not 2 elements, which moved the mma sums of a
            # few outputs by one unit in the last place against the float copy of the mask (L40S,
            # 2026-12-16). The buffer is 4 byte aligned (runtime.AdapterStep).
            ob = self.var(f"({offs})", "bo")
            word = (f"tl.load(p_{b.name}.to(tl.pointer_type(tl.int32)) + ({ob} >> 2)"
                    + (f", mask={mask}, other=0)" if mask else ")"))
            code = f"(({word} >> (({ob} & 3) * 8)) & 255)"
        fresh = not any(code in sc for sc in self.scopes[self.floor:])
        v = self.var(code, "ld")
        if fresh and self.load_checks.get(b.name):
            # a buffer written by a torch step (convolution, fallback) is checked where a kernel
            # reads it: a predicated store, no extra pass over the tensor (kernel/checks.py)
            zero = self.var(f"tl.zeros_like({v}).to(tl.int32)", "cz")
            sel = f" & ({mask})" if mask else ""
            for c in self.load_checks[b.name]:
                bad = f"({v} != {v})" if c == "nan" else f"(tl.abs({v}.to(tl.float32)) == float('inf'))"
                self.line(f"tl.store(p_chk + {_checks.SLOT[c]} + {zero}, 1, mask={bad}{sel})")
        if raw:
            return v
        return self.var(f"{v}.to({self.cdt})")

    def ex(self, e: Expr, ctx: Ctx) -> str:
        """Emit an expression and return the code or variable that holds its value.

        Args:
            e: the IR expression.
            ctx: how each axis is indexed in this block.

        Returns:
            The code.
        """
        if e in self.values:
            return self.values[e]
        if self.ht and not self.ht_off and e in self.ht:
            return self.ht_lookup(self.ht[e], ctx)
        if isinstance(e, Const):
            if isinstance(e.value, bool):
                return "True" if e.value else "False"
            v = e.value
            if math.isinf(v):
                return "float('inf')" if v > 0 else "float('-inf')"
            if math.isnan(v):
                return "float('nan')"
            if self.cdt == "tl.float32" and isinstance(v, float):
                return _f32_literal(v)
            return repr(v)
        if isinstance(e, Dim):
            return self.size(e.size)
        if isinstance(e, Index):
            return f"({ctx.m[e.axis][0]})"
        if isinstance(e, Load):
            return self.load(e, ctx)
        if isinstance(e, Unary):
            x = self.ex(e.x, ctx)
            code = {
                "neg": f"-({x})", "exp": f"_ts_exp({x})" if self.cdt == "tl.float32" else f"tl.exp({x})",
                "log": f"tl.log({x})",
                "sqrt": f"tl.math.sqrt_rn({x})" if self.cdt == "tl.float32" else f"tl.sqrt({x})",
                "rsqrt": f"tl.rsqrt({x})",
                "sigmoid": f"tl.sigmoid({x})", "tanh": f"libdevice.tanh({x})",
                "abs": f"tl.abs({x})", "not": f"~({x})",
                "erf": f"tl.erf({x})", "cos": f"libdevice.cos({x})", "sin": f"libdevice.sin({x})",
                "expm1": f"libdevice.expm1({x})",
                # a float32 kernel computes in float32: a fused float32 value has its stored bits already
                "round32": f"({x})" if self.cdt == "tl.float32" else f"({x}).to(tl.float32).to({self.cdt})",
                # the store's own conversion and a widening load (ir.ROUND_OPS)
                "rnd_bfloat16": f"{half_cast(self.opts, x, 'bfloat16')}.to(tl.float32)",
                "rnd_float16": f"{half_cast(self.opts, x, 'float16')}.to(tl.float32)",
                # a model's cast to float8 E4M3 FN on the bits, not Triton's conversion (F8_SOURCE)
                "rnd_float8_e4m3fn": f"_ts_f8e4m3({x})",
            }[e.op]
            if self.opts.get("math") == "round_once":
                # docs/ROUND_ONCE.md: float64 evaluation rounded once; sqrt is IEEE in float32
                if e.op in _ROUND_ONCE:
                    code = f"_ro_{e.op}({x})"
                elif e.op == "sqrt":
                    code = f"tl.math.sqrt_rn({x})"
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](x)
            return self.var(code)
        if isinstance(e, Binary):
            a, b = self.ex(e.a, ctx), self.ex(e.b, ctx)
            sym = {"add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "le": "<=",
                   "gt": ">", "ge": ">=", "eq": "==", "ne": "!=", "and": "&", "or": "|"}
            if e.op == "div" and self.cdt == "tl.float32":
                af = self.var(f"({a}).to(tl.float32)") if isinstance(e.a, (Dim, Index)) else a
                bf = self.var(f"({b}).to(tl.float32)") if isinstance(e.b, (Dim, Index)) else b
                code = f"tl.math.div_rn({af}, {bf})"
            elif e.op in sym:
                code = f"({a}) {sym[e.op]} ({b})"
            else:
                code = _extreme(e.op, a, b)
            if e.op in self.opts.get("_break", {}):
                code = self.opts["_break"][e.op](a, b)
            if e.op == "div" and "div" in self.checks and _checks.may_be_zero(e.b):
                self.check_div(e.b, b, ctx)
            return self.var(code)
        if isinstance(e, Where):
            c, a, b = self.ex(e.cond, ctx), self.ex(e.a, ctx), self.ex(e.b, ctx)
            return self.var(f"tl.where({c}, {a}, {b})")
        if isinstance(e, Reduce):
            raise Unschedulable("internal: reduction used before it was computed")
        if isinstance(e, Placeholder):
            raise Unschedulable(f"internal: placeholder {e.tag} has no value")
        raise Unschedulable(f"cannot emit {type(e).__name__}")

    def ht_lookup(self, site, ctx: Ctx) -> str:
        """A half table read (kernel/halftable.py): the float32 entry at the 16 bit pattern of the
        leaf's value, from the table whose address is the kernel argument HT<slot>. A function entry
        is the round once helper's result and ends with the helper's own NaN select; an expression
        entry is this kernel's code for the node (built by _ht_build<slot>), and a block holding an
        entry that is NaN computes the node inline for those elements, as without tables."""
        x = self.ex(site.leaf, ctx)
        idx = self.var(f"_ht_i_{site.fmt}({x}) & 65535", "hi")
        t = self.var(f"tl.load(HT{site.slot}.to(tl.pointer_type(tl.float32)) + {idx})", "ht")
        if site.kind == "function":
            return self.var(f"_ht_fin({t})")
        bad = self.var(f"{t} != {t}", "hb")
        yb = self.fresh("hy")
        self.line(f"{yb} = {t}.to(tl.int32, bitcast=True)")
        self.line(f"if tl.max(tl.where({bad}, 1, 0)) != 0:")
        self.push()
        self.ht_off = True
        try:
            inline = self.ex(site.node, ctx)
        finally:
            self.ht_off = False
        self.line(f"{yb} = tl.where({bad}, ({inline}).to(tl.int32, bitcast=True), {yb})")
        self.pop()
        out = self.var(f"{yb}.to(tl.float32, bitcast=True)")
        if isinstance(site.node, ir.Unary) and site.node.op in self._ro_functions():
            # a node that is a round once function ends with the helper's NaN select inline; the
            # bitcast above hides that select from the compiler, so a later add of a zero block
            # folded differently (0x7FFFFFFF instead of 0x7FC00000, softplus on an A10G). The same
            # select after the read makes the two forms fold the same way.
            out = self.var(f"_ht_fin({out})")
        return out

    @staticmethod
    def _ro_functions():
        from . import roundonce
        return roundonce.FUNCTIONS

    def check_div(self, den: Expr, b: str, ctx: Ctx):
        """Flag a zero denominator of a division (check class div) among the valid entries of
        the block: a store predicated on the zero entries, so nothing is written when none is."""
        key = f"chk_div::{b}"
        for sc in reversed(self.scopes):
            if key in sc:
                return
        self.scopes[-1][key] = ""
        try:
            axes = free_axes(den)
        except AttributeError:      # a placeholder inside (attention score): not a user division
            return
        masks = []
        for a in axes:
            mk = ctx.m.get(a, (None, None))[1]
            if mk and mk not in masks:
                masks.append(mk)
        bad = f"(({b}) == 0)" + "".join(f" & ({m})" for m in masks)
        slot = _checks.SLOT["div"]
        if not axes:
            self.line(f"tl.store(p_chk + {slot}, 1, mask={bad})")
        else:
            zero = self.var(f"tl.zeros_like({b}).to(tl.int32)", "cz")
            self.line(f"tl.store(p_chk + {slot} + {zero}, 1, mask={bad})")

    def fn(self, op: str, *xs: str) -> str:
        """Code for a math function used by a loop shape itself (respects the test break hook)."""
        if self.opts.get("math") == "round_once":
            # the online softmax's own exp, evaluated round once like the kernel's (docs/ROUND_ONCE.md);
            # attention in this mode never takes the base 2 form (_att_exp2)
            if op != "exp":
                from .roundonce import RoundOnceError
                raise RoundOnceError("TS1093", f"kernel {self.k.name}: this loop shape computes {op} "
                                               f"itself and has no round once form")
            return f"_ro_exp({xs[0]})"
        brk = self.opts.get("_break", {})
        if op in brk:
            return brk[op](*xs)
        if op == "exp2" and "exp" in brk:  # a broken exp also breaks the base 2 form
            return brk["exp"](f"({xs[0]}) * {LN2!r}")
        return {"exp": f"tl.exp({xs[0]})", "exp2": f"tl.exp2({xs[0]})"}[op]

    def full(self, v: str, e: Expr, need, shape: str, dt: str, prefix: str = "t") -> str:
        """v broadcast to the block shape; free when e already varies along every block axis."""
        if set(need) <= free_axes(e) and _sched(self.opts, "lean"):
            return v
        return self.var(f"{v} + tl.zeros({shape}, {dt})", prefix)

    def operand(self, e: Expr, ctx: Ctx, dt: str, zero_mask: Optional[str]) -> str:
        """Value for a tl.dot operand in dtype dt, zero outside zero_mask."""
        if isinstance(e, Load) and e.buffer.dtype == dt:
            return self.load(e, ctx, raw=True)  # masked loads already give 0 outside
        v = self.ex(e, ctx)
        if zero_mask:
            v = self.var(f"tl.where({zero_mask}, {v}, 0.0)")
        return self.var(half_cast(self.opts, v, dt))


_TL = {"float16": "tl.float16", "bfloat16": "tl.bfloat16", "float32": "tl.float32",
       "float64": "tl.float64"}


def _dot_dtype(*exprs: Expr) -> str:
    # float loads only: a boolean mask read as its bytes (uint8) or a range array (int32) only selects
    # scores, so it leaves the dot in its 16 bit dtype as the float copy of the mask did
    dts = {n.buffer.dtype for e in exprs for n in ir.walk(e) if isinstance(n, Load) and n.buffer.dtype in ir.DTYPES}
    if len(dts) == 1 and next(iter(dts)) in ("float16", "bfloat16"):
        return next(iter(dts))
    return "float32"


def _precision_arg(dt: str, opts) -> str:
    if dt == "float64":     # Triton's dot defaults to a float32 result; a float64 accumulator needs it said
        return ", out_dtype=tl.float64"
    if dt != "float32":
        return ""
    return ", input_precision=\"tf32\"" if opts.get("allow_tf32") else ", input_precision=\"ieee\""


def _x3(dt: str, opts) -> bool:
    """True when a float32 attention product runs as three float16 tensor core products
    (``_ts_x3``, X3_SOURCE; kernel/compiler.py sets ``f32_x3`` from TRUESTAR_ATTENTION_F32)."""
    return dt == "float32" and bool(opts.get("f32_x3")) and not _exact_tc(dt, opts)


def _exact_tc(dt: str, opts) -> bool:
    """True when a dot product of operand dtype dt runs as an exact tensor core block
    (portable_tensor_cores, kernel/tcexact.py): half precision, or float32 with TF32 allowed."""
    return bool(opts.get("portable_tc")) and (dt in ("float16", "bfloat16")
                                              or (dt == "float32" and bool(opts.get("allow_tf32"))))


def _exact_dot(a: str, b: str, kb: str, dt: str) -> str:
    """Source of one exact tensor core block a (BM, kb) @ b (kb, BN), float32 result."""
    return f"_tsx_xdot({a}, {b}, {kb}, {dt == 'float32'})"


def _signature(k: Kernel, checks: bool = False) -> List[str]:
    args = []
    for b in sorted(k.inputs, key=lambda b: b.name):
        args.append(f"p_{b.name}")
    for o in k.outputs:
        args.append(f"p_{o.name}")
    if checks:
        args.append("p_chk")     # int32 flag words, one per check class (kernel/checks.py)
    for b in sorted(k.inputs, key=lambda b: b.name):
        args += [f"st_{b.name}_{d}" for d in range(len(b.shape))]
    for o in k.outputs:
        args += [f"st_{o.name}_{d}" for d in range(len(o.axes))]
    args += [f"S_{s.name}" for s in sorted(k.symbols(), key=lambda s: s.name)]
    return args


def _jit_line(sig: Sequence[str]) -> str:
    """The triton.jit decorator for a kernel with this signature.

    Triton by default compiles a new variant when an integer argument is 1, or when it changes
    between divisible by 16 and not. A symbolic size that moves from 1 to 7 to 64 would then pay
    three Triton compiles for one Truestar kernel (measured: 1.0 to 1.7 s each on an MLP). Sizes
    are therefore never specialized. Strides and pointers keep Triton's default: measured on the
    same MLP, dropping their alignment specialization made the matmul kernels 1.6x slower.
    """
    names = [x.split(":")[0].strip() for x in sig if "constexpr" not in x]
    sizes = [n for n in names if n.startswith("S_") or n in ("ROWS", "LANES") or n.startswith("HT")]
    return f"@triton.jit(do_not_specialize={sizes!r})"


def _decompose(em: Emitter, axes: Sequence[Axis], flat: str) -> Dict[Axis, str]:
    """Row major decomposition of a flat index into one index per axis."""
    out = {}
    rest = flat
    for a in reversed(axes):
        out[a] = em.var(f"{rest} % {em.size(a.size)}", "ix")
        rest = em.var(f"{rest} // {em.size(a.size)}", "ix")
    return out


def _store(em: Emitter, o: ir.Output, ctx: Ctx, val: str, shape: str, mask: str,
           full: bool = False):
    """Store val; full says val already has the block shape (no broadcast needed)."""
    last = len(o.axes) - 1
    parts = []
    for d, a in enumerate(o.axes):
        idx = ctx.m[a][0]
        if getattr(o, "vec", 0) and d == last:
            # vectors of at most o.vec elements along the lanes (ir.Output.vec), as Buffer.vec loads
            if idx != "lane":
                raise ir.IRError(f"internal: output {o.name} asks for stores of {o.vec} elements along its "
                                 f"last dim, which this kernel writes at {idx}, not the lanes")
            idx = f"tl.max_contiguous(lane, [1, {o.vec}])"
        parts.append(f"({idx}) * st_{o.name}_{d}")
    off = " + ".join(parts) or "0"
    v = val if full else em.var(f"{val} + tl.zeros({shape}, {em.cdt})")
    _store_checks(em, o, v, mask)
    em.line(f"tl.store(p_{o.name} + {off}, {store_cast(em.opts, v, o.dtype)}, mask={mask})")


def _store_checks(em: Emitter, o: ir.Output, v: str, mask: str):
    """Compiled in checks on a stored block (kernel/checks.py): a store into the class's flag word,
    predicated on the bad entries themselves. No reduction and no change of the accumulator's
    layout, and when nothing is bad the predicate is false everywhere and nothing is written.
    (A block reduction to one bit per class was measured first: it made float16 contraction
    kernels several times slower.)"""
    S = _checks.SLOT
    zero = em.var(f"tl.zeros_like({v}).to(tl.int32)", "cz")
    if "nan" in em.checks:
        em.line(f"tl.store(p_chk + {S['nan']} + {zero}, 1, mask=({v} != {v}) & ({mask}))")
    if "inf" in em.checks:
        em.line(f"tl.store(p_chk + {S['inf']} + {zero}, 1, mask=(tl.abs({v}) == float('inf')) & ({mask}))")
    if "overflow" in em.checks and o.dtype in ("float16", "bfloat16"):
        vc = em.var(f"tl.abs({half_cast(em.opts, v, o.dtype)}.to(tl.float32))", "ov")
        em.line(f"tl.store(p_chk + {S['overflow']} + {zero}, 1, mask=({vc} == float('inf')) & "
                f"(tl.abs({v}) < float('inf')) & ({mask}))")


# ---------------------------------------------------------------- tile kernels


def _tile_full(p: TilePlan, o: ir.Output) -> bool:
    """True when an output expression already spans the (rows, lanes) block."""
    F = free_axes(o.expr)
    lane = p.lane is None or p.lane in F or (bool(p.lane_split) and set(p.lane_split) <= F)
    return lane and any(a in F for a in p.rows)


def _emit_osum(em: "Emitter", r: Optional[Reduce], ctx: "Ctx", looped: bool, R: str,
               x_tile: Optional[str] = None, rows: str = "BR") -> str:
    """An order free sum per row (kernel/ordersum.py has the definition and proofs): the row's
    anchor exponent (a max of exponent fields), then every float32 term as an exact int64 on the
    anchor's grid, an int64 sum (associative: any block size or order gives the same total), and
    one rounding to float32. Looped rows evaluate the body twice (one pass per step). ``x_tile``:
    the (rows, BC) float32 terms already emitted, masked lanes +0 (_emit_osum_stack)."""
    def terms():
        if x_tile is not None:
            x = x_tile
        else:
            body = em.ex(r.body, ctx.extend({r.axis: ("lane", "lmask")}))
            x = em.var(f"tl.where(lmask, ({body}) + tl.zeros(({rows}, BC), tl.float32), 0.0)", "ox")
        bits = em.var(f"{x}.to(tl.int32, bitcast=True)", "ob")
        e = em.var(f"({bits} >> 23) & 255", "oe")
        return bits, e

    def loop_head():
        em.line(f"for off in range(0, {R}, BC):")
        em.push()
        em.line("lane = off + tl.arange(0, BC)[None, :]")
        em.line(f"lmask = lane < {R}")

    emax = em.fresh("oemax")
    if looped:
        em.line(f"{emax} = tl.full(({rows}, 1), 1, tl.int32)")
        loop_head()
        _, e = terms()
        em.line(f"{emax} = tl.maximum({emax}, tl.max(tl.where({e} == 255, 1, tl.maximum({e}, 1)), "
                f"axis=1, keep_dims=True))")
        em.pop()
    acc = em.fresh("oacc")
    em.line(f"{acc} = tl.zeros(({rows}, 1), tl.int64)")
    flags = em.fresh("oflags")   # bit 2: a NaN, bit 1: a +inf, bit 0: a -inf
    em.line(f"{flags} = tl.zeros(({rows}, 1), tl.int32)")
    if looped:
        loop_head()
    bits, e = terms()
    if not looped:
        em.line(f"{emax} = tl.max(tl.where({e} == 255, 1, tl.maximum({e}, 1)), axis=1, keep_dims=True)")
    mant = em.var(f"{bits} & 8388607", "om")
    # q = x / 2**L rounded half to even, as the integer steps of ordersum.quantize do it, but
    # with float steps that are exact: two power of two scales (no overflow, and an underflow
    # only where q is 0 anyway), truncation to int64, then the half even correction
    nL = em.var(f"{126 + _ordersum_bits()} - {emax}", "onl")
    sa = em.var(f"((({nL} >> 1) + 127) << 23).to(tl.float32, bitcast=True)", "osa")
    sb = em.var(f"((({nL} - ({nL} >> 1)) + 127) << 23).to(tl.float32, bitcast=True)", "osb")
    xf = em.var(f"tl.where({e} == 255, 0.0, {bits}.to(tl.float32, bitcast=True))", "oxf")
    y = em.var(f"({xf} * {sa}) * {sb}", "oy")
    t = em.var(f"{y}.to(tl.int64)", "ot")
    fr = em.var(f"{y} - {t}.to(tl.float32)", "ofr")
    odd = em.var(f"({t} & 1) == 1", "oodd")
    q = em.var(f"{t} + tl.where(({fr} > 0.5) | (({fr} == 0.5) & {odd}), 1, 0) - "
               f"tl.where(({fr} < -0.5) | (({fr} == -0.5) & {odd}), 1, 0)", "oq")
    em.line(f"{acc} = {acc} + tl.sum({q}, axis=1, keep_dims=True)")
    fl = em.var(f"tl.where({e} == 255, tl.where({mant} != 0, 4, tl.where({bits} < 0, 1, 2)), 0)", "ofl")
    em.line(f"{flags} = {flags} | tl.reduce({fl}, 1, _ts_or, keep_dims=True)")
    if looped:
        em.pop()
    # one rounding: int64 to float32 (round to nearest even), then an exact power of two scale
    L = em.var(f"{emax} - {126 + _ordersum_bits()}", "oL")
    low = em.var(f"{L} < -126", "olow")
    sc = em.var(f"((tl.where({low}, {L} + 64, {L}) + 127) << 23).to(tl.float32, bitcast=True)", "osc")
    f = em.var(f"{acc}.to(tl.float32) * {sc}", "of")
    f = em.var(f"tl.where({low}, {f} * {2.0 ** -64!r}, {f})", "of")
    f = em.var(f"tl.where({acc} == 0, 0.0, {f})", "of")
    f = em.var(f"tl.where(({flags} & 1) != 0, float('-inf'), {f})", "of")
    f = em.var(f"tl.where(({flags} & 2) != 0, float('inf'), {f})", "of")
    return em.var(f"tl.where((({flags} & 4) != 0) | (({flags} & 3) == 3), float('nan'), {f})", "osum")


def _bsum_source() -> str:
    """Triton helpers of the binned order free sum (kernel/ordersum.py, binned variant), written
    out bin by bin from the ordersum constants. ``_ts_bs_tile(bits)``: the per row bin sums of a
    (rows, BC) tile of float32 bit patterns (masked lanes +0.0), its -0.0 count and special value
    flags (bit 2 NaN, bit 1 +inf, bit 0 -inf). ``_ts_bs_finish(bins..., nz, flags, n)``: the float32
    bit pattern (int32) of the exact total rounded once. Integer operations only: no float
    conversion or subnormal rule of the GPU is involved, so every vendor computes the same bits.
    tests/test_ordersum_binned.py runs both on the CPU through a torch stand in for tl."""
    from .ordersum import BINS, BIN_BITS
    assert BIN_BITS == 32
    B = BINS
    t = ["@triton.jit", "def _ts_bs_tile(bits):",
         "    e = (bits >> 23) & 255",
         "    mant = bits & 8388607",
         "    m = tl.where(e > 0, mant | 8388608, mant).to(tl.int64)",
         "    p = tl.maximum(e, 1) - 1",
         "    k0 = p >> 5",
         "    w = m << (p & 31).to(tl.int64)",
         "    neg = bits < 0",
         "    fin = e != 255",
         "    lo = tl.where(fin, tl.where(neg, -(w & 4294967295), w & 4294967295), 0)",
         "    hi = tl.where(fin, tl.where(neg, -(w >> 32), w >> 32), 0)"]
    for j in range(B):
        term = f"tl.where(k0 == {j}, lo, 0)" + (f" + tl.where(k0 == {j - 1}, hi, 0)" if j else "")
        t.append(f"    s{j} = tl.sum({term}, axis=1, keep_dims=True)")
    t += ["    nz = tl.sum((neg & ((bits & 2147483647) == 0)).to(tl.int32), axis=1, keep_dims=True)",
          "    fl = tl.where(e == 255, tl.where(mant != 0, 4, tl.where(neg, 1, 2)), 0)",
          "    flags = tl.reduce(fl, 1, _ts_or, keep_dims=True)",
          f"    return {', '.join(f's{j}' for j in range(B))}, nz, flags", "", ""]
    args = ", ".join(f"d{j}" for j in range(B))
    f = ["@triton.jit", f"def _ts_bs_finish({args}, nz, flags, n):",
         f"    d{B} = d0 * 0"]

    def carry():
        for j in range(B):
            f.append(f"    c = d{j} >> 32")
            f.append(f"    d{j} = d{j} - (c << 32)")
            f.append(f"    d{j + 1} = d{j + 1} + c")
    carry()
    f.append(f"    neg = d{B} < 0")
    for j in range(B + 1):
        f.append(f"    d{j} = tl.where(neg, -d{j}, d{j})")
    carry()
    f.append(f"    over = (d{B} != 0) | (d{B - 1} >= {1 << (277 - 32 * (B - 1))})")
    f += ["    zero = d0 * 0", "    k = zero - 1", "    dk = zero", "    dk1 = zero",
          "    pre = zero != 0", "    below = zero != 0"]
    for j in range(B):
        f.append(f"    nzj = d{j} != 0")
        f.append(f"    k = tl.where(nzj, {j}, k)")
        f.append(f"    dk = tl.where(nzj, d{j}, dk)")
        f.append(f"    dk1 = tl.where(nzj, {f'd{j - 1}' if j else 'zero'}, dk1)")
        f.append("    pre = tl.where(nzj, below, pre)")
        if j:
            f.append(f"    below = below | (d{j - 1} != 0)")
    f.append(f"    tot0 = (k < 0) & (d{B} == 0)")
    # bit length of dk (below 2**32) by integer halving steps
    f += ["    bl = zero + 1", "    v = dk"]
    for b in (16, 8, 4, 2, 1):
        f.append(f"    sb = v >= {1 << b}")
        f.append(f"    bl = tl.where(sb, bl + {b}, bl)")
        f.append(f"    v = tl.where(sb, v >> {b}, v)")
    f += ["    sh = bl + 7",
          "    x = (dk << 31) | (dk1 >> 1)",
          "    m = x >> sh",
          "    one = zero + 1",
          "    rem = x & ((one << sh) - 1)",
          "    half = one << (sh - 1)",
          "    sticky = ((dk1 & 1) != 0) | pre",
          "    up = (rem > half) | ((rem == half) & (sticky | ((m & 1) == 1)))",
          "    m = m + up.to(tl.int64)",
          "    field = 32 * k + bl - 23",
          "    cr = m >> 24",
          "    m = m >> cr",
          "    field = field + cr",
          "    exact = (k == 0) & (dk < 16777216)",
          "    mag = tl.where(exact, dk, tl.where(over | (field >= 255), 2139095040, ((field - 1) << 23) + m))",
          "    out = tl.where(neg, mag - 2147483648, mag)",
          "    allneg0 = (nz == n) & (nz > 0)",
          "    out = tl.where(tot0, tl.where(allneg0, zero - 2147483648, zero), out)",
          "    out = tl.where((flags & 1) != 0, zero - 8388608, out)",
          "    out = tl.where((flags & 2) != 0, zero + 2139095040, out)",
          "    out = tl.where(((flags & 4) != 0) | ((flags & 3) == 3), zero + 2143289344, out)",
          "    return out.to(tl.int32)", "", ""]
    return "\n".join(t + f) + "\n"


def _emit_bsum(em: "Emitter", r: Reduce, ctx: "Ctx", looped: bool, R: str) -> str:
    """A binned order free sum per row (kernel/ordersum.py, binned variant): every float32 term is
    split exactly into two parts on fixed bin grids chosen by its own exponent field, the parts
    are added into BINS int64 sums per row (associative: any block size, tile or order gives the
    same sums), and the exact total is rounded once (_bsum_source). One pass: looped rows evaluate
    the body once, there is no anchor."""
    from .ordersum import BINS
    accs = [em.fresh(f"bacc{j}_") for j in range(BINS)]
    nz, flags = em.fresh("bnz"), em.fresh("bflags")
    for a in accs:
        em.line(f"{a} = tl.zeros((BR, 1), tl.int64)")
    em.line(f"{nz} = tl.zeros((BR, 1), tl.int32)")
    em.line(f"{flags} = tl.zeros((BR, 1), tl.int32)")
    if looped:
        em.line(f"for off in range(0, {R}, BC):")
        em.push()
        em.line("lane = off + tl.arange(0, BC)[None, :]")
        em.line(f"lmask = lane < {R}")
    body = em.ex(r.body, ctx.extend({r.axis: ("lane", "lmask")}))
    x = em.var(f"tl.where(lmask, ({body}) + tl.zeros((BR, BC), tl.float32), 0.0)", "bx")
    bits = em.var(f"{x}.to(tl.int32, bitcast=True)", "bb")
    parts = [em.fresh(f"bp{j}_") for j in range(BINS + 2)]
    em.line(f"{', '.join(parts)} = _ts_bs_tile({bits})")
    for a, q in zip(accs, parts):
        em.line(f"{a} = {a} + {q}")
    em.line(f"{nz} = {nz} + {parts[BINS]}")
    em.line(f"{flags} = {flags} | {parts[BINS + 1]}")
    if looped:
        em.pop()
    out = em.var(f"_ts_bs_finish({', '.join(accs)}, {nz}, {flags}, {R})", "bout")
    return em.var(f"{out}.to(tl.float32, bitcast=True)", "bsum")


# Order free sums of one row each, side by side (_emit_osum_stack): at most this many terms per stacked
# tile, so a tile kernel with many such sums runs them in groups of STACK_ELEMS // BC rows.
STACK_ELEMS = 8192


def stacks_osums(p, looped: bool = False) -> bool:
    """True when the one row program of a tile kernel computes its order free sums side by side, one
    per row of a stacked tile (_emit_osum_stack): two or more sums, all order free, over a static
    length, with a static row count of one and no output over the lanes. The gradient norm of a same
    bits training step is such a kernel: 20 sums of 64 terms each, one after another in one program
    before (0.557 ms on an RTX 5060 Laptop, reports/xvendor_profile_0.3.md item 5)."""
    if looped or p.lane is not None or getattr(p, "lane_split", None) or len(p.reduces) < 2:
        return False
    if not all(r.op == "osum" for r in p.reduces) or not isinstance(p.rsize, int):
        return False
    if not p.rows or not all(isinstance(a.size, int) for a in p.rows) or _prod(p.rows, {}) != 1:
        return False        # (a program without a row axis stores to a scalar pointer: left as it was)
    return not unrolled(p) and not unrolled_when_short(p)


def _emit_osum_stack(em: "Emitter", p, ctx: "Ctx", R: str) -> None:
    """The order free sums of a one row tile kernel (stacks_osums) side by side: sum j's terms are
    row j of a (NR, BC) tile, NR the group size rounded up to a power of two, and one order free sum
    per row reduces them all at once (its anchor, int64 total and flags are per row). Row j holds
    exactly the terms the sum alone would have (lanes past the length +0, as there), so each row's
    value is that sum's: the definition is per row and order free (docs/ORDER_FREE_SUM.md). The
    value is read out of the row on its integer bits (the other rows add 0) and used by the outputs
    in the program's own order, so the outputs' bits do not change. Row axes are index 0: the
    kernel has one row."""
    bc = max(16, _pow2(p.rsize))
    group = max(2, STACK_ELEMS // bc)
    c0 = Ctx({a: ("0", None) for a in p.rows}, ctx.syms)
    reds = list(p.reduces)
    for g0 in range(0, len(reds), group):
        part = reds[g0:g0 + group]
        nr = _pow2(len(part))
        rid = em.var(f"tl.arange(0, {nr})[:, None]", "srid")
        xs = em.fresh("sx")
        em.line(f"{xs} = tl.zeros(({nr}, BC), tl.float32)")
        for j, r in enumerate(part):
            body = em.ex(r.body, c0.extend({r.axis: ("lane", "lmask")}))
            em.line(f"{xs} = tl.where(lmask & ({rid} == {j}), ({body}) + tl.zeros(({nr}, BC), tl.float32), {xs})")
        tot = _emit_osum(em, None, c0, False, R, x_tile=xs, rows=str(nr))
        tb = em.var(f"{tot}.to(tl.int32, bitcast=True)", "sb")
        for j, r in enumerate(part):
            em.values[r] = em.var(f"tl.sum(tl.where({rid} == {j}, {tb}, 0), axis=0, keep_dims=True)"
                                  f".to(tl.float32, bitcast=True)", "sv")


def _ordersum_bits() -> int:
    from .ordersum import PRECISION_BITS
    return PRECISION_BITS


def _ordersum_shift() -> int:
    from .ordersum import PRECISION_BITS
    return PRECISION_BITS - 24


def _row_ctx(ctx: Ctx, o: ir.Output) -> Ctx:
    """The row context of an output per row: its unit axes (kept dims) are index 0."""
    extra = {a: ("0", None) for a in o.axes if a not in ctx.m}
    return ctx.extend(extra) if extra else ctx


# Rows of one looped column reduction program (looped_rows): each row is computed by its own copy of
# the one row program, the copies side by side in one chunk loop.
LOOPED_COLUMN_ROWS = 4


def looped_rows(p: TilePlan) -> int:
    """Rows one program of the looped tile kernel (kern_loop) reduces. A column sum (a bias
    gradient: 8192 x 512 summed over its 8192 rows) loads one element per row of the input from each
    row of its reduced axis: the rows of the kernel lie next to each other in memory and the reduced
    axis strides over them. One row per program (BR 1) then reads 2 or 4 bytes of every 32 byte
    sector it fetches (178 GB/s on an L40S). With LOOPED_COLUMN_ROWS rows per program the rows'
    loads of one chunk come together and share their sectors. Each row is still computed by its
    own copy of the one row program, with (1, BC) blocks, so each row adds the same terms in the
    same order as with one row per program: the same bits (tests/test_looped_column_sum.py). Taken
    when every load of every reduction indexes its last dimension by a row axis and nothing is
    stored over the lanes; a function of the kernel's loop shape only."""
    if p.lane is not None or getattr(p, "lane_split", None) or not p.reduces:
        return 1
    if any(r.op in ("osum", "bsum") for r in p.reduces):
        return 1  # order free sums keep their own looped emitters (_emit_osum_stack, _emit_bsum)
    rows = set(p.rows)
    loads = [n for r in p.reduces for n in walk(r.body) if isinstance(n, Load)]
    if not loads:
        return 1
    for n in loads:
        if n.is_strided or not n.index or not isinstance(n.index[-1], Axis) or n.index[-1] not in rows:
            return 1
    return LOOPED_COLUMN_ROWS


def _gen_looped_columns(k: Kernel, p: TilePlan, opts, nrows: int) -> str:
    """kern_loop of a looped column reduction (looped_rows): nrows rows per program, row j of the
    program computed by copy j of the one row program (BR is 1). The copies run their chunk loops
    in one loop, each with its own loads, block sums and accumulator; then each stores its row."""
    em = Emitter(k, opts)
    sig = _signature(k, bool(em.checks)) + ["ROWS", "LANES", "BR: tl.constexpr", "BC: tl.constexpr"]
    head = [_jit_line(sig), f"def kern_loop({', '.join(sig)}):"]
    em.line("pid_r = tl.program_id(0)")
    ctxs = []
    for j in range(nrows):
        row = em.var(f"(pid_r * {nrows} + {j}) * BR + tl.arange(0, BR)[:, None]", "row")
        rmask = em.var(f"{row} < ROWS", "rmask")
        rows = _decompose(em, p.rows, row)
        ctxs.append((Ctx({a: (rows[a], rmask) for a in p.rows}, {}), rmask))
    R = em.size(p.rsize)
    vals: List[Dict[Expr, str]] = [{} for _ in range(nrows)]
    for r in p.reduces:
        neutral = _NEUTRAL[r.op]
        accs = []
        for j in range(nrows):
            acc = em.fresh("acc")  # mutable: never shared through CSE
            em.line(f"{acc} = tl.full((BR, 1), {neutral}, tl.float32)")
            accs.append(acc)
        em.line(f"for off in range(0, {R}, BC):")
        em.push()
        em.line("lane = off + tl.arange(0, BC)[None, :]")
        em.line(f"lmask = lane < {R}")
        # every copy's loads and terms first, then the block sums: a block sum synchronizes the
        # program's threads, and the loads of all rows of one chunk are then in flight together
        bodies = []
        for j, (ctx, _) in enumerate(ctxs):
            em.values = vals[j]
            bodies.append(em.ex(r.body, ctx.extend({r.axis: ("lane", "lmask")})))
        for j, body in enumerate(bodies):
            part = em.var(_reduce_call(r.op, f"tl.where(lmask, {body} + tl.zeros((BR, BC), tl.float32), "
                                              f"{neutral})"))
            em.line(f"{accs[j]} = {_combine(r.op, accs[j], part)}")
        em.pop()
        for j in range(nrows):
            vals[j][r] = accs[j]
    for j, (ctx, rmask) in enumerate(ctxs):
        em.values = vals[j]
        outs = [em.ex(o.expr, ctx) for o in k.outputs]      # values first, then the stores
        for o, val in zip(k.outputs, outs):
            _store(em, o, ctx, val, "(BR, 1)", rmask, full=_tile_full(p, o))
    return "\n".join(head + em.lines)


# Wide looped column sums (wide_columns): WIDE_COLUMNS turns them on (tests turn it off to compare
# against the row programs); WIDE_NJ columns per program, launched with WIDE_LAUNCH_WARPS warps.
# WIDE_TREE_BC and WIDE_TREE_WARPS are the launch config of the row program whose sums the wide
# program writes out (default_config of tile_looped): the block and warps its tl.sum ran on.
WIDE_COLUMNS = True
WIDE_NJ = 16
WIDE_LAUNCH_WARPS = 8
# from WIDE_MANY_ROWS rows (columns of the input) on, WIDE_NJ_MANY columns per program: L40S, 1500 MHz,
# 8 warps, a [8, 1024, 3072] bias sum 111 us at 16 columns, 77 at 32; a [32, 197, 768] norm weight
# sum 88 us at 16, 128 at 32 (each a CUDA graph of 20 launches)
WIDE_MANY_ROWS = 2048
WIDE_NJ_MANY = 32
WIDE_TREE_BC = 1024
WIDE_TREE_WARPS = 4
# How the row program's tl.sum adds a thread's own WIDE_TREE_BC / (32 * WIDE_TREE_WARPS) terms, by
# Triton release (read from the PTX of the row program on each): "pairs", a pairwise tree, adjacent
# terms first (3.9); "chain", one after another from the first (3.6). On a release not listed the
# launch runs the row program (kernel/compiler.py _rows_only_launch): its order has not been read.
WIDE_THREAD_ORDER = {"3.6": "chain", "3.9": "pairs"}
_ORDER_CODE = {"pairs": 0, "chain": 1}      # the THREAD_ORDER constexpr of the wide program


def wide_thread_order() -> Optional[str]:
    """WIDE_THREAD_ORDER for the Triton release here, or None (not listed, or no Triton)."""
    try:
        import triton
    except Exception:  # noqa: BLE001
        return None
    ver = ".".join(str(getattr(triton, "__version__", "")).split(".")[:2])
    return WIDE_THREAD_ORDER.get(ver)


def wide_columns(p: TilePlan) -> int:
    """Columns per program of the wide looped column sum (``_gen_wide_columns``), or 0.

    A column sum (a bias gradient: 8192 x 768 summed over its 8192 rows) reads, in the row program, one element per row of its
    input from each row of the reduced axis: 2 or 4 bytes of every 32 byte sector, about 240 GB/s
    on an L40S even with LOOPED_COLUMN_ROWS rows side by side, and the S1 GPT-124M step ran 75 of
    them in 9.8 ms. The wide program takes WIDE_NJ neighbouring rows of the kernel (columns of the
    input) and every chunk of the reduced axis as a (BC, WIDE_NJ) block, so a warp's loads fall on
    whole sectors, and writes out the row program's own summation: for each chunk of
    WIDE_TREE_BC terms the tree tl.sum takes on a (1, BC) block of WIDE_TREE_WARPS warps (one
    term per thread at a time: thread t of warp w holds the terms rep * 32 * W + 32 * w + t; its
    own terms in the order of the Triton release, WIDE_THREAD_ORDER; then the warp's butterfly, lane bit 4
    down to bit 0; then the warps' partials, warp bit high to low), then the chunk totals in chunk
    order. Each step is one addition of two partial sums, the same two as in the row program, so
    the result has the same bits (tests/test_wide_column_sum.py, against the row program on the
    GPU). The order is fixed in the source, so the launch's warps and WIDE_NJ do not move a bit.

    Taken for sums only (a max or min keeps the row program), on NVIDIA (32 lanes: an AMD
    wavefront of 64 gives the row program another tree), when every load of every reduction either
    indexes its last dimension by a row axis or reads no row axis (a value per term, such as a
    norm's mean), at least one load is a column load, and no half table is read. A function of the
    kernel's loop shape and the target only."""
    if not WIDE_COLUMNS or p.kind != "tile" or p.lane is not None or getattr(p, "lane_split", None) \
            or not p.reduces:
        return 0
    if any(r.op != "sum" for r in p.reduces) or not _nvidia_target():
        return 0
    return WIDE_NJ if _wide_loads(p) is not None else 0


def wide_vec(p: TilePlan) -> int:
    """Terms per thread side by side in the row program's tl.sum block of a wide column sum
    (wide_columns): WIDE_VEC when a load reads float32 values along the reduced axis contiguously
    (a norm's mean and scale per term: Triton gives the block a layout of four neighbouring terms
    per thread for its 16 byte loads), else 1; 0 when the plan is not a wide column sum."""
    got = _wide_loads(p)
    if got is None:
        return 0
    return WIDE_VEC if any(kind == "unit" for _, _, kind in got) else 1


WIDE_VEC = 4    # float32 terms per 16 byte vector load: sizePerThread of the row program's block


def _wide_loads(p: TilePlan) -> Optional[List[Tuple[str, int, str]]]:
    """(buffer name, dim, rule) for every dim of a load that reads the reduced axis of a wide column
    sum, or None when the plan is not one (wide_columns). A load reads the reduced axis either
    across rows of its buffer (static strides of at least two: one term per thread in the row
    program's block; rule "across") or in its last dim with no row axis (a mean or scale per term).
    The latter, read as the axis itself or as r % M with 4 | M, is a float32 vector load of four
    terms per thread (rule "unit" for the last dim, "div16" for the dims before it that read the
    axis); with M odd it is one term per thread (no rule). Any other load along it, a load of
    another dtype or run along it, or a load that reads a row axis but not as its last dim keeps
    the row program."""
    if not WIDE_COLUMNS or p.kind != "tile" or p.lane is not None or getattr(p, "lane_split", None) \
            or not p.reduces:
        return None
    if any(r.op != "sum" for r in p.reduces) or not _nvidia_target():
        return None
    rows = set(p.rows)
    column = False
    out: List[Tuple[str, int, str]] = []
    for r in p.reduces:
        for n in walk(r.body):
            if not isinstance(n, Load):
                continue
            if not n.index or any(isinstance(ix, ir.Strided) and ix.exact != 1 for ix in n.index):
                return None
            free = set(free_axes(n))
            if r.axis in free:
                # the dims whose index reads the reduced axis: one plain index, or several split
                # from it (a [B, T, C] gradient summed over B * T reads b // T and b % T)
                pos = [d for d, ix in enumerate(n.index)
                       if (ix is r.axis if isinstance(ix, Axis) else isinstance(ix, ir.Strided) and r.axis in ix.axes())]
                if all(_later_stride(n, d) >= 2 for d in pos):
                    ents = [(n.buffer.name, d, "across") for d in pos]
                elif pos and pos[-1] == len(n.index) - 1 and not (rows & free):
                    # a value per term read along its last dim (a norm's mean): Triton reads it
                    # contig(last) terms at a time, the terms a run of the last index holds
                    run = _unit_run(n.index[-1], r.axis)
                    if run == 1:
                        ents = []           # one term per thread: the block's layout stays
                    elif run >= WIDE_VEC and n.buffer.dtype == "float32":
                        ents = [(n.buffer.name, d, "div16") for d in pos[:-1]] + [(n.buffer.name, pos[-1], "unit")]
                    else:
                        return None
                else:
                    # a column of width 1, a symbolic stride, a half precision value per term: the
                    # row program's block takes a layout whose tree is not written out here
                    return None
                out.extend(e for e in ents if e not in out)
            if isinstance(n.index[-1], Axis) and n.index[-1] in rows:
                column = True
            elif rows & free:
                return None
    return out if column else None


def wide_lane_dims(p) -> List[Tuple[str, int, str]]:
    """(buffer name, dim, rule) of the loads along the reduced axis of a wide column sum
    (_wide_loads), [] for any other plan. A launch runs the row program instead (kernel/compiler.py
    _rows_only_launch) when at run time an "across" dim has stride 1, a "unit" dim another stride
    or its buffer an address that is not a multiple of 16 bytes, or a "div16" dim a stride that is
    not a multiple of 16: Triton specializes these, and the row program's block would take another
    layout."""
    if getattr(p, "kind", None) != "tile":
        return []
    return _wide_loads(p) or []


def _unit_run(ix, axis: Axis) -> int:
    """How many neighbouring terms of the reduced axis Triton finds contiguous in a last index
    ``ix`` that reads it with unit stride: WIDE_VEC or more for the axis itself, the largest power
    of two dividing M (at most 1024) for ``axis % M`` (t of a [B, T] mean is r % T), 0 for any
    other index (not handled)."""
    if ix is axis:
        return 1024
    if isinstance(ix, ir.Strided) and len(ix.terms) == 1 and ix.offset == 0 and ix.exact == 1:
        t = ix.terms[0]
        if t.axis is axis and (t.coeff, t.mul, t.div) == (1, 1, 1) and t.mod > 0:
            return min(t.mod & -t.mod, 1024)
    return 0


def _later_stride(n: Load, d: int) -> int:
    """The memory stride of dim d of a load's buffer as laid out (the product of its later dims),
    or 0 when a later dim is symbolic (it may be 1)."""
    stride = 1
    for s in n.buffer.shape[d + 1:]:
        if not isinstance(s, int) or isinstance(s, bool):
            return 0
        stride *= s
    return stride


def _wide_tree(em: Emitter, terms: List[str]) -> str:
    """The row program's block sum of one chunk (wide_columns), written out over the (32 * W,
    WIDE_NJ) partial blocks ``terms`` (terms[rep] holds the chunk's terms rep * 32 * W + t, t the
    thread). Returns a (1, WIDE_NJ) value."""
    W = WIDE_TREE_WARPS
    T = 32 * W
    level = list(terms)
    while len(level) > 1:                       # "pairs": adjacent pairs first
        level = [f"({level[i]} + {level[i + 1]})" for i in range(0, len(level), 2)]
    pairs = level[0]
    chain = terms[0]
    for t in terms[1:]:                         # "chain": one after another
        chain = f"({chain} + {t})"
    # a thread's own terms in the order of the Triton release that compiles it (THREAD_ORDER, set
    # at launch from WIDE_THREAD_ORDER): both orders are in the source, so it is one program
    s = em.fresh("wt")
    em.line("if THREAD_ORDER == 0:")
    em.push()
    em.line(f"{s} = {pairs}")
    em.pop()
    em.line("else:")
    em.push()
    em.line(f"{s} = {chain}")
    em.pop()
    b = 16
    while b >= 1:                               # the warp's butterfly: lane bit 4 down to 0
        s = em.var(f"tl.sum(tl.reshape({s}, ({W}, 2, {b}, NJ)), 1)", "wl")
        b //= 2
    s = em.var(f"tl.reshape({s}, ({W}, NJ))", "wl")
    b = W // 2
    while b >= 1:                               # the warps' partials: warp bit high to low
        s = em.var(f"tl.sum(tl.reshape({s}, (2, {b}, NJ)), 0)", "ww")
        b //= 2
    assert T == 32 * W
    return em.var(f"tl.reshape({s}, (1, NJ))", "wsum")


def _gen_wide_columns(k: Kernel, p: TilePlan, opts) -> str:
    """kern_loop of a wide looped column sum (wide_columns): NJ rows of the kernel per program,
    each chunk of WIDE_TREE_BC terms read as WIDE_TREE_BC / (32 * WIDE_TREE_WARPS) blocks of
    (32 * WIDE_TREE_WARPS, NJ), each term as the row program computes it, summed by _wide_tree,
    the chunk totals added in chunk order to an accumulator that starts at zero (as in the row
    program)."""
    em = Emitter(k, opts)
    sig = _signature(k, bool(em.checks)) + ["ROWS", "LANES", "BR: tl.constexpr", "BC: tl.constexpr",
                                            "NJ: tl.constexpr", "THREAD_ORDER: tl.constexpr"]
    head = [_jit_line(sig), f"def kern_loop({', '.join(sig)}):"]
    T = 32 * WIDE_TREE_WARPS
    vec = wide_vec(p)
    reps = WIDE_TREE_BC // (T * vec)
    em.line("pid_r = tl.program_id(0)")
    row = em.var("pid_r * NJ + tl.arange(0, NJ)[None, :]", "row")
    rmask = em.var(f"{row} < ROWS", "rmask")
    rows = _decompose(em, p.rows, row)
    ctx = Ctx({a: (rows[a], rmask) for a in p.rows}, {})
    R = em.size(p.rsize)
    done: Dict[Expr, str] = {}
    for group in looped_groups(p.reduces):
        accs = []
        for g in group:
            acc = em.fresh("acc")  # mutable: never shared through CSE
            em.line(f"{acc} = tl.full((1, NJ), {_NEUTRAL[g.op]}, tl.float32)")
            accs.append(acc)
        em.line(f"for off in range(0, {R}, {WIDE_TREE_BC}):")
        em.push()
        lanes = []
        for rep in range(reps):     # thread t's terms in its register order: rep, then vector slot
            for j in range(vec):
                step = f" * {vec} + {j}" if vec > 1 else ""
                lane = em.var(f"off + {rep * T * vec} + tl.arange(0, {T})[:, None]{step}", "lane")
                lanes.append((lane, em.var(f"{lane} < {R}", "lmask")))
        for g, acc in zip(group, accs):
            terms = []
            for lane, lmask in lanes:
                em.values = dict(done)          # the terms of each block from loads of their own
                body = em.ex(g.body, ctx.extend({g.axis: (lane, lmask)}))
                terms.append(em.var(f"tl.where({lmask}, {body} + tl.zeros(({T}, NJ), tl.float32), "
                                    f"{_NEUTRAL[g.op]})", "term"))
            em.values = dict(done)
            part = _wide_tree(em, terms)
            em.line(f"{acc} = {_combine(g.op, acc, part)}")
        em.pop()
        for g, acc in zip(group, accs):
            done[g] = acc
    em.values = dict(done)
    outs = [em.ex(o.expr, ctx) for o in k.outputs]      # values first, then the stores
    for o, val in zip(k.outputs, outs):
        _store(em, o, ctx, val, "(1, NJ)", rmask, full=_tile_full(p, o))
    return "\n".join(head + em.lines)


# looped_groups on: the reductions of a looped tile kernel share chunk loops (tests turn it off to
# compare against a loop per reduction)
SHARED_LOOPS = True


def looped_groups(reduces: Sequence[Reduce]) -> List[List[Reduce]]:
    """The reductions of a looped tile kernel (kern_loop) that share one chunk loop: runs of
    consecutive sums, maxima and minima (not order free sums, which take two passes of their own)
    none of which reads another of its run. A batch norm backward sums g * xhat and g over each
    channel's N * H * W: with a loop per sum the stem's kernel read g from memory twice. In one loop
    each reduction still takes the same block reduction (tl.sum of the same (BR, BC) block, at the
    same BC and warps) of the same chunk and folds it into its own accumulator in the same chunk
    order, so every sum adds the same values in the same order: the same bits
    (tests/test_looped_shared_loop.py). ``reduces``: a plan's, in dependency order (inner first). A
    function of the kernel only."""
    if not SHARED_LOOPS:
        return [[r] for r in reduces if r.op != "osum"]
    out: List[List[Reduce]] = []
    run: List[Reduce] = []
    for r in reduces:
        if r.op == "osum":
            if run:
                out.append(run)
            run = []
            continue
        if run and any(isinstance(n, Reduce) for n in walk(r.body)):
            out.append(run)      # it may read a reduction of the run: a loop after the run's
            run = []
        run.append(r)
    if run:
        out.append(run)
    return out


def flat_lanes(p) -> Optional[int]:
    """The lane count of a pointwise tile plan that runs flat (``_gen_flat_pointwise``): a static
    lane axis shorter than FLAT_LANES_MAX that is not a power of two, else None. A (BR, BC) block
    pads its lanes to a power of two: a 3 x 3 convolution weight (lanes 3, BC 4) left a quarter of
    every program's threads masked off. A function of the plan only."""
    if not FLAT_POINTWISE or p.kind != "tile" or p.reduces or p.lane is None or p.lane_split:
        return None
    n = p.lane.size
    if not isinstance(n, int) or n >= FLAT_LANES_MAX or n & (n - 1) == 0:
        return None
    return n


FLAT_POINTWISE = True      # tests turn it off to compare against the (BR, BC) block program
FLAT_LANES_MAX = 32


def _gen_flat_pointwise(k: Kernel, p: TilePlan, opts, lanes: int) -> str:
    """kern of a pointwise tile plan with a short lane axis (flat_lanes): each program takes BR * BC
    consecutive elements of the (rows, lanes) index space, one per thread slot, and splits each
    flat index into its row and lane. Every output element is computed from the same loads by the
    same expression as in the block program; only which program and thread computes it changes, so
    the bits are the same (a pointwise kernel's bits do not follow its launch, CONFIG_FREE_KINDS)."""
    em = Emitter(k, opts)
    sig = _signature(k, bool(em.checks)) + ["ROWS", "LANES", "BR: tl.constexpr", "BC: tl.constexpr"]
    head = [_jit_line(sig), f"def kern({', '.join(sig)}):"]
    em.line("flat = tl.program_id(0) * (BR * BC) + tl.arange(0, BR * BC)")
    em.line(f"row = flat // {lanes}")
    em.line(f"lane = flat % {lanes}")
    em.line("rmask = row < ROWS")
    em.line(f"lmask = lane < {lanes}")
    rows = _decompose(em, p.rows, "row")
    c = Ctx({a: (rows[a], "rmask") for a in p.rows}, {}).extend({p.lane: ("lane", "lmask")})
    vals = [em.ex(o.expr, c) for o in k.outputs]       # every value before any store (gen_tile)
    for o, val in zip(k.outputs, vals):
        _store(em, o, c, val, "(BR * BC,)", "rmask & lmask", full=_tile_full(p, o))
    return "\n".join(head + em.lines)
def half_table_sites(k: Kernel, opts) -> list:
    """The half table sites of a tile kernel (kernel/halftable.py), [] without the option."""
    if not opts.get("half_tables"):
        return []
    from . import halftable
    return halftable.sites(k, opts["half_tables"])


def half_table_source(k: Kernel, opts, sites) -> str:
    """Module source of the half tables a tile kernel reads: the index helpers, one builder kernel
    per expression table (this backend's code for the expression over every 16 bit input, stored as
    bits) and TS_HALF_TABLES, the table specs halftable.triton_addresses reads at launch."""
    from . import halftable
    specs, out = {}, [halftable.INDEX_TRITON]
    plain = {kk: v for kk, v in opts.items() if kk not in ("half_tables", "checks", "check_loads", "_break")}
    for st in sites:
        if st.slot in specs:
            continue
        if st.kind == "function":
            specs[st.slot] = ("function", st.node.op, st.fmt)
            continue
        specs[st.slot] = ("expression", ir.to_text(st.node), st.fmt)
        be = Emitter(k, plain)
        be.values[st.leaf] = "xv"
        code = be.ex(st.node, Ctx({}, {}))
        tl16 = "tl.float16" if st.fmt == "float16" else "tl.bfloat16"
        out.append("\n".join([
            "@triton.jit",
            f"def _ht_build{st.slot}(p_out, BLOCK: tl.constexpr):",
            "    hi = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
            f"    xv = hi.to(tl.int16).to({tl16}, bitcast=True).to(tl.float32)",
            *be.lines,
            f"    tl.store(p_out + hi, ({code}).to(tl.int32, bitcast=True))",
        ]) + "\n")
    out.append("TS_HALF_TABLES = " + repr([specs[j] for j in range(len(specs))]) + "\n")
    return "\n\n".join(out) + "\n\n"


def gen_tile(k: Kernel, p: TilePlan, opts, looped: bool) -> str:
    """The Triton source of a tile kernel: rows per program, lanes per column block, and each reduction
    either in one block or looped over the reduced axis.

    Args:
        k: the canonical kernel.
        p: its tile plan.
        opts: the compile options.
        looped: emit the looped form (reductions walked in blocks) instead of the single block form.

    Returns:
        The source text.
    """
    if looped and wide_columns(p) and not opts.get("rows_only") and not half_table_sites(k, opts):
        # TS_WIDE_NJ: read by prepare (the grid and NJ of the wide launch)
        return _gen_wide_columns(k, p, opts) + f"\n\n\nTS_WIDE_NJ = {wide_columns(p)}\n"
    if looped and looped_rows(p) > 1:
        return _gen_looped_columns(k, p, opts, looped_rows(p))
    if not looped and flat_lanes(p) is not None:
        return _gen_flat_pointwise(k, p, opts, flat_lanes(p))
    em = Emitter(k, opts)
    sites = half_table_sites(k, opts)
    em.ht = {st.node: st for st in sites}
    hts = [f"HT{j}" for j in range(len({st.slot for st in sites}))]
    sig = _signature(k, bool(em.checks)) + ["ROWS", "LANES"] + hts + ["BR: tl.constexpr", "BC: tl.constexpr"]
    name = "kern_loop" if looped else "kern"
    head = [_jit_line(sig), f"def {name}({', '.join(sig)}):"]
    em.line("pid_r = tl.program_id(0)")
    em.line("row = pid_r * BR + tl.arange(0, BR)[:, None]")
    em.line("rmask = row < ROWS")
    rows = _decompose(em, p.rows, "row")
    base = {a: (rows[a], "rmask") for a in p.rows}
    ctx = Ctx(base, {})
    shape_full = "(BR, BC)" if p.lane is not None else "(BR, 1)"
    if not p.reduces:
        em.line("lane = tl.program_id(1) * BC + tl.arange(0, BC)[None, :]")
        em.line("lmask = lane < LANES")
        c = ctx.extend({p.lane: ("lane", "lmask")}) if p.lane is not None else ctx
        # every output's block is computed before any output is stored: a store never comes before
        # a load, so an output may be written over an input another output reads at the same
        # elements (CompiledKernel.call_into, compiler/memory.py elementwise_inputs_multi). With
        # one output the program is what it was.
        vals = [em.ex(o.expr, c) for o in k.outputs]
        mask = "rmask & lmask" if p.lane is not None else "rmask"
        for o, val in zip(k.outputs, vals):
            _store(em, o, c, val, shape_full, mask, full=_tile_full(p, o))
        return "\n".join(head + em.lines)
    R = em.size(p.rsize)
    unroll = unrolled(p) and not looped
    short = unrolled_when_short(p) and not looped
    if not looped and not unroll:
        em.line("lane = tl.arange(0, BC)[None, :]")
        em.line(f"lmask = lane < {R}")
    stacked = stacks_osums(p, looped)
    if stacked:
        _emit_osum_stack(em, p, ctx, R)
    groups = {id(r): g for g in looped_groups(p.reduces) for r in g} if looped else {}
    out_in_loop = looped and outputs_in_reduction_loop(p)
    for r in p.reduces:
        if stacked:
            continue
        if short:
            # the reduced size is symbolic: at most UNROLL_MAX terms are added first to last, as the
            # static kernel of that size writes them out (unrolled), else a block reduction as before
            acc = em.fresh("acc")
            neutral = _NEUTRAL[r.op]
            em.line(f"if {R} <= {UNROLL_MAX}:")
            em.push()
            saved = dict(em.values)
            run = None
            for t in range(UNROLL_MAX):
                at = em.var(f"tl.full((1, 1), {t}, tl.int32)", "u")
                ok = None if t == 0 else em.var(f"{at} < {R}", "um")
                body = em.ex(r.body, ctx.extend({r.axis: (at, ok)}))
                term = em.var(f"{body} + tl.zeros((BR, 1), {em.cdt})")
                run = term if run is None else em.var(f"tl.where({ok}, {_combine(r.op, run, term)}, {run})")
            em.line(f"{acc} = {run}")
            em.values = saved
            em.pop()
            em.line("else:")
            em.push()
            saved = dict(em.values)
            body = em.ex(r.body, ctx.extend({r.axis: ("lane", "lmask")}))
            v = em.var(_reduce_call(r.op, f"tl.where(lmask, {body} + tl.zeros((BR, BC), tl.float32), "
                                          f"{neutral})"), "red")
            em.line(f"{acc} = {v}")
            em.values = saved
            em.pop()
            em.values[r] = acc
            continue
        if unroll:
            # written out term by term, first to last: ((t0 + t1) + t2) + ... (unrolled)
            acc = None
            for t in range(p.rsize):
                at = em.var(f"tl.full((1, 1), {t}, tl.int32)", "u")
                body = em.ex(r.body, ctx.extend({r.axis: (at, None)}))
                term = em.var(f"{body} + tl.zeros((BR, 1), {em.cdt})")
                if acc is None:
                    acc = term
                else:
                    acc = em.var(_combine(r.op, acc, term))
            em.values[r] = acc
            continue
        if r.op == "osum":
            em.values[r] = _emit_osum(em, r, ctx, looped, R)
            continue
        if r.op == "bsum":
            em.values[r] = _emit_bsum(em, r, ctx, looped, R)
            continue
        neutral = _NEUTRAL[r.op]
        if looped:
            if r in em.values:
                continue        # computed in the chunk loop of an earlier reduction (looped_groups)
            group = groups[id(r)]
            accs = []
            for g in group:
                acc = em.fresh("acc")  # mutable: never shared through CSE
                em.line(f"{acc} = tl.full((BR, 1), {_NEUTRAL[g.op]}, tl.float32)")
                accs.append(acc)
            em.line(f"for off in range(0, {R}, BC):")
            em.push()
            em.line("lane = off + tl.arange(0, BC)[None, :]")
            em.line(f"lmask = lane < {R}")
            # each reduction's terms and block reduction in turn (a load the bodies share is emitted
            # once), folded into its own accumulator as in a loop of its own; a term lives until
            # its own block reduction only (the gradient norm kernel has 30 sums)
            for g, acc in zip(group, accs):
                body = em.ex(g.body, ctx.extend({g.axis: ("lane", "lmask")}))
                part = em.var(_reduce_call(g.op, f"tl.where(lmask, {body} + tl.zeros((BR, BC), tl.float32), "
                                                 f"{_NEUTRAL[g.op]})"))
                em.line(f"{acc} = {_combine(g.op, acc, part)}")
            if out_in_loop:
                _split_outputs_in_loop(em, k, p, ctx)
            em.pop()
            for g, acc in zip(group, accs):
                em.values[g] = acc
        else:
            body = em.ex(r.body, ctx.extend({r.axis: ("lane", "lmask")}))
            v = em.var(_reduce_call(r.op, f"tl.where(lmask, {body} + tl.zeros((BR, BC), tl.float32), "
                                          f"{neutral})"), "red")
            em.values[r] = v
    if p.lane_split:
        _split_outputs(em, k, p, ctx, looped, R, row_only=out_in_loop)
    elif p.lane is None:
        vals = [em.ex(o.expr, ctx) for o in k.outputs]      # values first, then the stores (above)
        for o, val in zip(k.outputs, vals):
            _store(em, o, ctx, val, "(BR, 1)", "rmask", full=_tile_full(p, o))
    elif looped:
        # outputs with one value per row (row_outputs) are stored before the lane loop; they are
        # never written over an input (compiler/memory.py elementwise_inputs_multi)
        for o in k.outputs:
            if o.name in p.row_outputs:
                cr = _row_ctx(ctx, o)
                _store(em, o, cr, em.ex(o.expr, cr), "(BR, 1)", "rmask")
        em.line(f"for off in range(0, {R}, BC):")
        em.push()
        em.line("lane = off + tl.arange(0, BC)[None, :]")
        em.line(f"lmask = lane < {R}")
        c = _lane_ctx(p, ctx)
        full = [o for o in k.outputs if o.name not in p.row_outputs]
        vals = [em.ex(o.expr, c) for o in full]
        for o, val in zip(full, vals):
            _store(em, o, c, val, "(BR, BC)", "rmask & lmask", full=_tile_full(p, o))
        em.pop()
    else:
        c = _lane_ctx(p, ctx)
        vals = [em.ex(o.expr, _row_ctx(ctx, o) if o.name in p.row_outputs else c) for o in k.outputs]
        for o, val in zip(k.outputs, vals):
            if o.name in p.row_outputs:
                _store(em, o, _row_ctx(ctx, o), val, "(BR, 1)", "rmask")
            else:
                _store(em, o, c, val, "(BR, BC)", "rmask & lmask", full=_tile_full(p, o))
    return "\n".join(head + em.lines)


# outputs_in_reduction_loop on (tests turn it off to compare against a loop of their own)
SHARED_OUTPUT_LOOP = True


def outputs_in_reduction_loop(p: TilePlan) -> bool:
    """True when the looped program of a split lane plan (``_lane_split``: its outputs over
    (rows, H, W) read no reduction) computes those outputs in its one reduction chunk loop, after
    the chunk's block reductions, instead of in a loop of their own. The stem batch norm backward
    of resnet18 then reads each element of g once from memory for both sums and the input
    gradient (it read it twice). Taken when every reduction is in one chunk loop (looped_groups
    gives one group of all of them). The outputs are computed from loads of their own
    (``Emitter.isolate``), as in a loop of their own, so they share no value with the sums; the
    sums are the same block reductions in the same order. Each chunk's outputs are stored after
    the chunk's block reductions, which read the chunk first, and no later chunk is read again, so
    an output written over an input (compiler/memory.py) is safe as before."""
    if not SHARED_OUTPUT_LOOP or not p.lane_split or not p.reduces:
        return False
    groups = looped_groups(p.reduces)
    return len(groups) == 1 and len(groups[0]) == len(p.reduces)


def _split_outputs_in_loop(em: Emitter, k: Kernel, p: TilePlan, ctx: Ctx) -> None:
    """The outputs over (rows, H, W) of a split lane plan inside its reduction chunk loop
    (outputs_in_reduction_loop), on the loop's lane, from loads of their own."""
    floor = em.floor
    em.isolate()
    em.line("lane_o = lane")
    em.line("lmask_o = lmask")
    c = _lane_ctx(p, ctx, "lane_o", "lmask_o")
    full = [o for o in k.outputs if o.name not in p.row_outputs]
    vals = [em.ex(o.expr, c) for o in full]
    for o, val in zip(full, vals):
        _store(em, o, c, val, "(BR, BC)", "rmask & lmask_o", full=_tile_full(p, o))
    em.scopes.pop()         # the isolated scope (no indent of its own)
    em.floor = floor


def _split_outputs(em: Emitter, k: Kernel, p: TilePlan, ctx: Ctx, looped: bool, R: str,
                   row_only: bool = False) -> None:
    """The outputs of a row program whose lane runs over H * W (``_lane_split``). The reductions
    above are emitted as in the kernel of the reductions alone; the row outputs are stored as that
    kernel stores them (one value per row, no lane); then the outputs over (rows, H, W) are
    computed from loads of their own (``Emitter.isolate``): they read no reduction (_lane_split)
    and share no value with the sums, so nothing ties the sums' register layout to theirs, and
    the stores of the row outputs come between the two parts."""
    rowouts = [o for o in k.outputs if o.name in p.row_outputs]
    vals = [em.ex(o.expr, _row_ctx(ctx, o)) for o in rowouts]
    for o, val in zip(rowouts, vals):
        _store(em, o, _row_ctx(ctx, o), val, "(BR, 1)", "rmask",
               full=any(a in free_axes(o.expr) for a in p.rows))
    if row_only:
        return              # the other outputs were stored in the reduction loop
    full = [o for o in k.outputs if o.name not in p.row_outputs]
    em.isolate()
    if looped:
        em.line(f"for off_o in range(0, {R}, BC):")
        em.push()
        em.line("lane_o = off_o + tl.arange(0, BC)[None, :]")
    else:
        em.line("lane_o = tl.arange(0, BC)[None, :]")
    em.line(f"lmask_o = lane_o < {R}")
    c = _lane_ctx(p, ctx, "lane_o", "lmask_o")
    vals = [em.ex(o.expr, c) for o in full]
    for o, val in zip(full, vals):
        _store(em, o, c, val, "(BR, BC)", "rmask & lmask_o", full=_tile_full(p, o))
    if looped:
        em.pop()


# ---------------------------------------------------------------- contraction


def _acc_zero(opts, dt: str = "float32") -> str:
    """The zero a contraction's or a convolution's K sum starts from, in every mode: a zero Triton
    cannot see through (the program index times 0.0, which is +0.0).

    Triton rewrites ``tl.dot(a, b, zeros) + d`` into ``tl.dot(a, b, d)``: the sum then starts from
    d instead of adding d to the finished sum, which rounds differently. The rewrite needs one dot
    with a constant zero accumulator feeding the add directly, which is what the kernel is when
    one BK slab covers K (or one deterministic K chunk) and its single trip loop folds away; with
    more slabs the accumulator is a loop value and the add stays. So a linear layer with a bias
    and K 64 gave other bits with BK 64 than with BK 32 (113 of 128 outputs, measured 2026-11-28
    on sm_120 and independent of the GPU, since the rewrite happens before LLVM), and a row's bits
    followed the batch, because the default BK follows the row count. With an opaque zero the
    rewrite never applies and every BK and KTAIL gives the bits of the plain K order sum.

    Deterministic kernels have started here since codegen version 9. Since version 10 the default
    mode does too, so a K block the tuner picks by timing cannot move the bits of a default mode
    result that runs one program along K (with SPLIT_K above 1 a default mode split cuts K at
    whole K blocks, so BK and SPLIT_K both set the order there, by design), and so does the
    implicit GEMM convolution (triton_conv.gen_conv), whose K loop is one trip for a 1 x 1
    convolution with at most BK channels and for a flat K at most BK: with a bias the bits followed
    BK there in the same way (tests/test_conv_kernels.py). The cost is one add of +0.0 per output
    tile. `opts` is unused and kept for the callers. `dt`: the accumulator dtype, float64 for a
    float64 contraction (ContractionPlan.f64), float32 otherwise."""
    tl_dt = "tl.float64" if dt == "float64" else "tl.float32"
    return f"tl.zeros((BM, BN), {tl_dt}) + pid.to({tl_dt}) * 0.0"


def _contraction_head(em: Emitter, p: ContractionPlan):
    """Program to tile mapping shared by the main and the split K epilogue kernel: grouped order
    so consecutive programs reuse the same B columns in L2. Returns the batch index context."""
    M, N = _rows_code(em, p), em.size(p.n.size)
    em.line("pid = tl.program_id(0)")
    em.line(f"num_m = tl.cdiv({M}, BM)")
    em.line(f"num_n = tl.cdiv({N}, BN)")
    em.line("group = GROUP * num_n")
    em.line("first_m = (pid // group) * GROUP")
    em.line("gsize = tl.minimum(num_m - first_m, GROUP)")
    em.line("pm = first_m + (pid % group) % gsize")
    em.line("pn = (pid % group) // gsize")
    em.line("pb = tl.program_id(1)")
    bidx = _decompose(em, p.batch, "pb")
    base = {a: (bidx[a], None) for a in p.batch}
    em.line("rm = pm * BM + tl.arange(0, BM)")
    em.line("rn = pn * BN + tl.arange(0, BN)")
    em.line(f"mm = rm[:, None] < {M}")
    em.line(f"mn = rn[None, :] < {N}")
    if p.fold:   # rows are (fold axes..., m) flattened row major
        Mm = em.size(p.m.size)
        em.line(f"rmm = rm % {Mm}")
        em.line(f"rmf = rm // {Mm}")
        fidx = _decompose(em, p.fold, "rmf")
        base.update({a: (f"{fidx[a]}[:, None]", "mm") for a in p.fold})
    return base


def _rows_code(em: Emitter, p) -> str:
    """Row count of a contraction launch: M, times the folded batch sizes."""
    return " * ".join(f"({em.size(a.size)})" for a in tuple(p.fold) + (p.m,))


def _mrow(p) -> str:
    return "rmm[:, None]" if p.fold else "rm[:, None]"


def _ws_offset(em: Emitter, p: ContractionPlan, split: str, t: int = 0) -> str:
    """Offset into the split K workspace, laid out [slots, sums, batch, M, N] in float32: one slot
    per program along K (or per deterministic K chunk), and in it one partial per sum over K (the
    contraction's own, then its twins')."""
    M, N = _rows_code(em, p), em.size(p.n.size)
    nb = " * ".join(f"({em.size(a.size)})" for a in p.batch) or "1"
    sums = 1 + len(getattr(p, "twins", ()))
    slot = f"(({split}) * {sums} + {t})" if sums > 1 else f"({split})"
    return f"(({slot} * ({nb}) + pb) * {M} + rm[:, None]) * {N} + rn[None, :]"


def _epilogue(em: Emitter, k: Kernel, p: ContractionPlan, base):
    """Every output's block from the accumulator, then the stores: with several outputs all loads
    come before any store, so an output may be written over an input another output reads at the
    same elements (an updated weight over the old weight; each tile is read and written by its own
    program only)."""
    em.values[p.red] = "acc"
    for t, (r, _) in enumerate(p.twins):
        em.values[r] = f"acc{t + 1}"
    ce = Ctx({**base, p.m: (_mrow(p), "mm"), p.n: ("rn[None, :]", "mn")}, {})
    rnames = {name for name, _ in getattr(p, "rsums", ())} | {name for name, _, _ in getattr(p, "rfold", ())}
    outs = [o for o in k.outputs if o.name not in rnames]
    vals = [em.ex(o.expr, ce) for o in outs]
    folds = [em.ex(body, ce) for _, _, body in getattr(p, "rfold", ())]
    for o, val in zip(outs, vals):
        _store(em, o, ce, val, "(BM, BN)", "mm & mn", full={p.m, p.n} <= free_axes(o.expr))
    for t, ((_, r, _), v) in enumerate(zip(getattr(p, "rfold", ()), folds)):
        _rowfold_chunks(em, p, t, r.op, v)


def _rowfold_ws(em: Emitter, p: ContractionPlan, t: int, rows: str, chunk: str) -> str:
    """Offset of chunk values in the row fold workspace, laid out [outputs, M, N / RFOLD_CHUNK]."""
    M = _rows_code(em, p)
    return f"(({t}) * ({M}) + {rows}) * {p.n.size // RFOLD_CHUNK} + {chunk}"


def _rowfold_chunks(em: Emitter, p: ContractionPlan, t: int, op: str, v: str) -> None:
    """Reduce a (BM, BN) block over each aligned group of RFOLD_CHUNK columns by the pairwise tree
    (adjacent columns first) and store the (BM, BN / RFOLD_CHUNK) chunk values."""
    x = em.var(f"tl.where(mm & mn, ({v}).to(tl.float32), {RFOLD_NEUTRAL[op]})", "rf")
    width = "BN"
    c = RFOLD_CHUNK
    while c > 1:
        width = f"({width}) // 2"
        lo, hi = em.fresh("rfl"), em.fresh("rfh")
        em.line(f"{lo}, {hi} = tl.split(tl.reshape({x}, (BM, {width}, 2)))")
        x = em.var(f"{lo} + {hi}" if op == "sum" else f"tl.maximum({lo}, {hi})", "rf")
        c //= 2
    q = em.var(f"pn * (BN // {RFOLD_CHUNK}) + tl.arange(0, BN // {RFOLD_CHUNK})", "rq")
    em.line(f"tl.store(p_ws + {_rowfold_ws(em, p, t, 'rm[:, None]', q + '[None, :]')}, {x}, "
            f"mask=mm & ({q}[None, :] < {p.n.size // RFOLD_CHUNK}))")


def gen_rowfold(k: Kernel, p: ContractionPlan, opts, fuse: bool = False) -> str:
    """``kern_rowfold``: one program per BM rows reduces each folded row output's chunk values from
    the neutral value in the order 0, 1, 2, ... and stores the output (ContractionPlan.rfold)."""
    em = Emitter(k, opts)
    sig = _signature(k, bool(em.checks)) + (["tk_addr"] if fuse else []) + [
        "p_ws", "BM: tl.constexpr", "BN: tl.constexpr", "GROUP: tl.constexpr", "SPLIT_K: tl.constexpr"]
    head = [_jit_line(sig), f"def kern_rowfold({', '.join(sig)}):"]
    M = _rows_code(em, p)
    em.line("pid = tl.program_id(0)")
    em.line("rm = pid * BM + tl.arange(0, BM)")
    em.line(f"mm = rm[:, None] < {M}")
    byname = {o.name: o for o in k.outputs}
    for t, (name, r, _) in enumerate(p.rfold):
        acc = em.fresh("ra")
        em.line(f"{acc} = tl.full((BM, 1), {RFOLD_NEUTRAL[r.op]}, tl.float32)")
        em.line(f"for q in range(0, {p.n.size // RFOLD_CHUNK}):")
        em.push()
        ld = f"tl.load(p_ws + {_rowfold_ws(em, p, t, 'rm[:, None]', 'q')}, mask=mm, other={RFOLD_NEUTRAL[r.op]})"
        em.line(f"{acc} = {acc} + {ld}" if r.op == "sum" else f"{acc} = tl.maximum({acc}, {ld})")
        em.pop()
        em.values[r] = acc
        o = byname[name]
        ctx = Ctx({p.m: ("rm[:, None]", "mm"), **{a: ("0", None) for a in o.axes[1:]}}, {})
        _store(em, o, ctx, em.ex(o.expr, ctx), "(BM, 1)", "mm", full=True)
    return "\n".join(head + em.lines)


def _rsum_names(p) -> List[str]:
    """The accumulators of a contraction's row sums (ContractionPlan.rsums), one per sum."""
    return [f"accr{t}" for t in range(len(getattr(p, "rsums", ())))]


def _rsum_epilogue(em: Emitter, k: Kernel, p: ContractionPlan, base) -> None:
    """The row sum outputs, stored by the row sum programs: each sum is column 0 of the
    accumulator of the left factor's product with ones (every column holds the same chain)."""
    if not getattr(p, "rsums", ()):
        return
    byname = {o.name: o for o in k.outputs}
    em.line(f"rcol = tl.arange(0, {RSUM_LANES})[None, :] == 0")
    for (name, r), accr in zip(p.rsums, _rsum_names(p)):
        v = em.var(f"tl.sum(tl.where(rcol, {accr}, 0.0), axis=1, keep_dims=True)", "rs")
        em.values[r] = v
        o = byname[name]
        ctx = Ctx({**base, p.m: (_mrow(p), "mm"), **{a: ("0", None) for a in o.axes[1:]}}, {})
        _store(em, o, ctx, em.ex(o.expr, ctx), "(BM, 1)", "mm", full=True)


def gen_contraction(k: Kernel, p: ContractionPlan, opts) -> str:
    """The contraction kernel `kern` and its split K epilogue `kern_splitk`.

    SPLIT_K (launch config) cuts the K range into SPLIT_K chunks of whole BK slabs, one program per
    chunk along grid axis 2. With SPLIT_K == 1 the program applies the epilogue and stores the
    output itself. Otherwise each program stores its float32 partial sum to the workspace `p_ws`
    and `kern_splitk` adds the partials in the fixed order 0, 1, ..., SPLIT_K - 1 and applies the
    epilogue. No atomics: the same inputs and config give the same bits on every run."""
    em = Emitter(k, opts)
    # the split K merge fused into the main kernel (splitk_tickets): K chunk plans on CUDA targets
    fuse = bool(p.kchunk) and getattr(p, "fuse_splitk", False)
    sig = _signature(k, bool(em.checks)) + (["tk_addr"] if fuse else []) + [
        "p_ws", "BM: tl.constexpr", "BN: tl.constexpr", "BK: tl.constexpr",
        "GROUP: tl.constexpr", "KTAIL: tl.constexpr", "SPLIT_K: tl.constexpr"] + (
        ["FUSE: tl.constexpr"] if fuse else [])
    head = [_jit_line(sig), f"def kern({', '.join(sig)}):"]
    K = em.size(p.k.size)
    base = _contraction_head(em, p)
    # a float64 contraction dots float64 operands into a float64 accumulator (Triton's float64
    # dot); before 2026-12-01 its operands were converted to float32 and summed in float32, so a
    # float64 kernel came back at float32 accuracy (falcon_h1_step:%mul_7, 4.3e-7 against 1.25e-9)
    dt = "float64" if getattr(p, "f64", False) else _dot_dtype(p.a, p.b)
    # one accumulator per sum over K: "acc", then "acc1", ... for the twins
    _emit_row_stats(em, p, base)
    accs0 = ["acc"] + [f"acc{t + 1}" for t in range(len(p.twins))]
    tots0 = ["tot"] + [f"tot{t + 1}" for t in range(len(p.twins))]
    rights = [p.b] + [b for _, b in p.twins]
    raccs = _rsum_names(p)
    rzero = f"tl.zeros((BM, {RSUM_LANES}), tl.float32) + pid.to(tl.float32) * 0.0"
    if raccs and (dt not in ("float16", "bfloat16") or _exact_tc(dt, opts)):
        raise Unschedulable("row sums of a contraction run on half precision tensor core chains only")

    def walk(main: bool, rs: bool):
        """The K walk: the accumulators from zero, then every slab; main: the product's
        accumulators, rs: the row sums."""
        accs = accs0 if main else []
        tots = tots0 if main else []
        racc = raccs if rs else []
        rtot = [f"totr{t}" for t in range(len(racc))]
        for acc in accs:
            em.line(f"{acc} = {_acc_zero(opts, dt)}")
        for accr in racc:
            em.line(f"{accr} = {rzero}")

        def step(masked: bool):
            """One BK slab of the contraction. Without a K mask the loads stay vectorized along K:
            the mask's constancy along K is one element when K is a runtime size."""
            em.line("rk = k0 + tl.arange(0, BK)")
            ka = kb = None
            if masked:
                em.line("mka = rk[None, :] < k_hi")
                em.line("mkb = rk[:, None] < k_hi")
                ka, kb = "mka", "mkb"
            ca = Ctx({**base, p.m: (_mrow(p), "mm"), p.k: ("rk[None, :]", ka)}, {})
            cb = Ctx({**base, p.k: ("rk[:, None]", kb), p.n: ("rn[None, :]", "mn")}, {})
            a = em.operand(p.a, ca, dt, ka)
            a = em.full(a, p.a, (p.m, p.k), "(BM, BK)", _TL[dt])
            for acc, right in zip(accs, rights):
                b = em.operand(right, cb, dt, kb)
                b = em.full(b, right, (p.k, p.n), "(BK, BN)", _TL[dt])
                if _exact_tc(dt, opts):   # fixed K order: block results added one by one
                    em.line(f"{acc} = {acc} + {_exact_dot(a, b, 'BK', dt)}")
                else:
                    em.line(f"{acc} = tl.dot({a}, {b}, {acc}{_precision_arg(dt, opts)})")
            if racc:
                # a masked tail slab: the left factor is zero outside K, so the ones need no mask
                ones = em.var(f"tl.full((BK, {RSUM_LANES}), 1.0, {_TL[dt]})", "one")
                for accr in racc:
                    em.line(f"{accr} = tl.dot({a}, {ones}, {accr}{_precision_arg(dt, opts)})")

        def k_loop():
            # KTAIL (launch config): whole BK slabs without a K mask, then at most one masked tail
            # slab. Faster for most tiles; 128 x 128 half precision tiles measured faster with one
            # masked loop, so it is a switch the tuner tries.
            em.line("if KTAIL:")
            em.push()
            em.line("k_full = k_lo + ((k_hi - k_lo) // BK) * BK")
            em.line("for k0 in range(k_lo, k_full, BK):")
            em.push()
            step(False)
            em.pop()
            em.line("if k_full < k_hi:")
            em.push()
            em.line("k0 = k_full")
            step(True)
            em.pop()
            em.pop()
            em.line("else:")
            em.push()
            em.line("for k0 in range(k_lo, k_hi, BK):")
            em.push()
            step(True)
            em.pop()
            em.pop()

        if p.kchunk:
            # deterministic K split (det_k_chunk): chunk c sums [c * KCH, (c + 1) * KCH) from zero; a
            # program runs a contiguous range of chunks and either adds their sums in order itself
            # (SPLIT_K == 1) or stores each to the chunk's own workspace slot
            nch = -(-p.k.size // p.kchunk)
            for tot, acc in zip(tots + rtot, accs + racc):
                em.line(f"{tot} = {acc}")
            em.line("if SPLIT_K == 1:")
            em.push()
            em.line("c_lo = 0")
            em.line(f"c_hi = {nch}")
            em.pop()
            em.line("else:")
            em.push()
            em.line(f"c_per = tl.cdiv({nch}, SPLIT_K)")
            em.line("c_lo = tl.program_id(2) * c_per")
            em.line(f"c_hi = tl.minimum({nch}, c_lo + c_per)")
            em.pop()
            em.line("for c in range(c_lo, c_hi):")
            em.push()
            em.line(f"k_lo = tl.multiple_of(c * {p.kchunk}, {p.kchunk})")
            em.line(f"k_hi = tl.minimum({K}, k_lo + {p.kchunk})")
            for acc in accs:
                em.line(f"{acc} = {_acc_zero(opts, dt)}")
            for accr in racc:
                em.line(f"{accr} = {rzero}")
            k_loop()
            em.line("if SPLIT_K == 1:")
            em.push()
            for tot, acc in zip(tots + rtot, accs + racc):
                em.line(f"{tot} = {tot} + {acc}")
            em.pop()
            em.line("else:")
            em.push()
            for t, acc in enumerate(accs):
                em.line(f"tl.store(p_ws + {_ws_offset(em, p, 'c', t)}, {acc}, mask=mm & mn)")
            if not accs:
                em.line("pass")
            em.pop()
            em.pop()
            for tot, acc in zip(tots + rtot, accs + racc):
                em.line(f"{acc} = {tot}")
        else:
            # The K range of this program. SPLIT_K == 1 keeps every bound a plain size, so Triton
            # still sees the loop start as 0 and the slab offsets as multiples of BK.
            em.line("if SPLIT_K == 1:")
            em.push()
            em.line("k_lo = 0")
            em.line(f"k_hi = {K}")
            em.pop()
            em.line("else:")
            em.push()
            em.line(f"k_chunk = tl.cdiv(tl.cdiv({K}, SPLIT_K), BK) * BK")
            em.line("k_lo = tl.multiple_of(tl.program_id(2) * k_chunk, BK)")
            em.line(f"k_hi = tl.minimum({K}, k_lo + k_chunk)")
            em.pop()
            k_loop()

    if raccs:
        # the row sums in programs of their own, one per row block after the product's tiles
        # (prepare launches num_m more): each walks K over the left factor alone
        M = _rows_code(em, p)
        em.line("if pid >= num_m * num_n:")
        em.push()
        em.line("pm = pid - num_m * num_n")
        em.line("rm = pm * BM + tl.arange(0, BM)")
        em.line(f"mm = rm[:, None] < {M}")
        walk(False, True)
        _rsum_epilogue(em, k, p, base)
        em.pop()
        em.line("else:")
        em.push()
        walk(True, False)
        em.line("if SPLIT_K == 1:")
        em.push()
        _epilogue(em, k, p, base)
        em.pop()
        em.pop()
    else:
        walk(True, False)
    if not raccs:
        em.line("if SPLIT_K == 1:")
        em.push()
        _epilogue(em, k, p, base)
        em.pop()
    if not p.kchunk and not raccs:     # (row sums run one program along K: SPLIT_K is 1)
        em.line("else:")
        em.push()
        em.line(f"tl.store(p_ws + {_ws_offset(em, p, 'tl.program_id(2)')}, acc, mask=mm & mn)")
        em.pop()
    if fuse:
        # FUSE (splitk_tickets): the last program of a tile to store its partials adds every slot in
        # the order 0, 1, 2, ... from zero, the lines of kern_splitk below, and runs the epilogue, so
        # the bits are those of the two kernel form and one launch is saved. Every thread's stores
        # come before one gpu scope acquire release ticket (CTA barrier first); the partials are
        # loaded through L2 (.cg), never a stale L1 line. The winner sets the ticket back to zero,
        # so the next launch (or graph replay) starts from zero again.
        em.line("if SPLIT_K > 1:")
        em.push()
        em.line("if FUSE:")
        em.push()
        em.line("tl.debug_barrier()")
        em.line("tkp = tk_addr.to(tl.pointer_type(tl.int32)) + (pb * (num_m * num_n) + pid)")
        em.line("tkt = tl.atomic_add(tkp, 1, sem='acq_rel', scope='gpu')")
        em.line("if tkt == SPLIT_K - 1:")
        em.push()
        em.line("tl.atomic_xchg(tkp, 0, sem='relaxed', scope='gpu')")
        _emit_splitk_sum(em, p, ".cg")
        _epilogue(em, k, p, base)
        em.pop()
        em.pop()
        em.pop()
    main = "\n".join(head + em.lines)
    if getattr(p, "rfold", ()):
        main = main + "\n\n\n" + gen_rowfold(k, p, opts, fuse)
    if p.twins and not p.kchunk:     # twins split only along deterministic K chunks (check_config)
        return main

    # second pass: fixed order sum of the partials, then the epilogue
    em = Emitter(k, opts)
    # the same arguments as kern (tk_addr unused here): the launcher passes one argument list to both
    sig2 = _signature(k, bool(em.checks)) + (["tk_addr"] if fuse else []) + [
        "p_ws", "BM: tl.constexpr", "BN: tl.constexpr", "GROUP: tl.constexpr", "SPLIT_K: tl.constexpr"]
    head2 = [_jit_line(sig2), f"def kern_splitk({', '.join(sig2)}):"]
    base = _contraction_head(em, p)
    tops = {r for o in k.outputs for r in ir.top_reduces(o.expr)}
    if any(r in tops for r in p.pre):    # an epilogue that reads a row statistic: the same lines
        _emit_row_stats(em, p, base)
    _emit_splitk_sum(em, p, "")
    _epilogue(em, k, p, base)
    return main + "\n\n\n" + "\n".join(head2 + em.lines)


def _emit_splitk_sum(em: Emitter, p: ContractionPlan, cache: str) -> None:
    """The fixed order sum of the split K partials into the accumulators (acc, acc1, ...): from zero,
    slot 0, 1, 2, ... (kern_splitk, and the fused merge of the last program of a tile). cache: a
    load cache modifier (".cg" in the fused merge), or "" for the default."""
    accs = ["acc"] + [f"acc{t + 1}" for t in range(len(p.twins))]
    for acc in accs:
        em.line(f"{acc} = tl.zeros((BM, BN), tl.float32)")
    slots = -(-p.k.size // p.kchunk) if p.kchunk else "SPLIT_K"
    cm = f", cache_modifier={cache!r}" if cache else ""
    em.line(f"for s in range(0, {slots}):")  # a loop, not unrolled: a short compile
    em.push()
    for t, acc in enumerate(accs):
        em.line(f"{acc} += tl.load(p_ws + {_ws_offset(em, p, 's', t)}, mask=mm & mn, other=0.0{cm})")
    em.pop()


# ---------------------------------------------------------------- attention


def _block_mask(em: Emitter, size, rng: str, name: str, col: bool) -> Optional[str]:
    """Mask for a padded block along a dim, or None when the size is a constant equal to the
    block width that prepare always picks for it (max(16, next power of two))."""
    if isinstance(size, int) and size == max(16, _pow2(size)) and _sched(em.opts, "lean"):
        return None
    sel = "[:, None]" if col else "[None, :]"
    em.line(f"{name} = {rng}{sel} < {em.size(size)}")
    return name


# Code generation choices that are not launch parameters. Each was measured on its own (see the
# 2026-11-24 kernel performance entry in docs/QUALITY_BAR.md); the hidden compile option `_sched`
# overrides them for such measurements and is part of the cache key.
SCHEDULE_DEFAULTS = {"exp2": True, "lean": True, "spelled_fma": True}


def _sched(opts, key):
    return opts.get("_sched", {}).get(key, SCHEDULE_DEFAULTS[key])


def _attention_head(em: Emitter, p: AttentionPlan, dsplit: bool = False):
    """Program ids (LPT order), batch indices, query rows and value columns of an attention
    program; shared by the main kernel and the split KV combine. dsplit: grid axis 2 picks a
    block of BD value columns (the combine: columns merge independently, so the bits do not
    depend on how many programs share a row)."""
    em.line("if LPT:")
    em.push()
    em.line("pb = tl.program_id(0)")
    em.line("pm = tl.num_programs(1) - 1 - tl.program_id(1)")
    em.pop()
    em.line("else:")
    em.push()
    em.line("pm = tl.program_id(0)")
    em.line("pb = tl.program_id(1)")
    em.pop()
    bidx = _decompose(em, p.batch, "pb")
    base = {a: (bidx[a], None) for a in p.batch}
    em.line("start_m = pm * BM")
    em.line("ri = start_m + tl.arange(0, BM)")
    em.line(f"mi = ri[:, None] < {_att_rows_code(em, p)}")
    if p.fold:   # rows are (fold axes..., i) flattened row major
        em.line(f"rii = ri % {em.size(p.i.size)}")
        em.line(f"rif = ri // {em.size(p.i.size)}")
        fidx = _decompose(em, p.fold, "rif")
        base.update({a: (f"{fidx[a]}[:, None]", "mi") for a in p.fold})
    em.line("rd = tl.program_id(2) * BD + tl.arange(0, BD)" if dsplit else "rd = tl.arange(0, BD)")
    md = _block_mask(em, p.d.size, "rd", "md", col=False)
    return base, md


def _att_rows_code(em: Emitter, p) -> str:
    """Row count of an attention launch: the query axis times the folded query heads."""
    return " * ".join(f"({em.size(a.size)})" for a in tuple(p.fold) + (p.i,))


def _irow(p) -> str:
    """The query index of each row of an attention program, as a column."""
    return "rii[:, None]" if p.fold else "ri[:, None]"


def _kv_offset(em: Emitter, p: AttentionPlan, chunk: str, t: int, width: str = "BD") -> str:
    """Offset of the split KV partial record of query rows `ri`, term t, chunk `chunk`. The
    workspace is float32 laid out [chunks, batch, NI, terms, BD + 2]: per row and term the running
    max, the sum of exponentials, then BD accumulator columns."""
    nb = " * ".join(f"({em.size(a.size)})" for a in p.batch) or "1"
    T = len(p.terms)
    return f"(((({chunk}) * ({nb}) + pb) * ({_att_rows_code(em, p)}) + ri) * {T} + {t}) * ({width} + 2)"


def _attention_epilogue(em: Emitter, k: Kernel, p: AttentionPlan, base, md):
    o = k.outputs[0]
    ci = Ctx({**base, p.i: (_irow(p), "mi"), p.d: ("rd[None, :]", md)}, {})
    parts = []
    for t, term in enumerate(p.terms):
        inv = em.var(f"tl.math.div_rn(1.0, l{t})" if em.opts.get("math") == "round_once" else f"1.0 / l{t}", "inv")
        if _is_one(term.coef):
            parts.append(f"acc{t} * {inv}[:, None]")
        else:
            parts.append(f"({em.ex(term.coef, ci)}) * (acc{t} * {inv}[:, None])")
    total = em.var(" + ".join(parts), "att")
    em.values[p.red] = total
    if getattr(p, "dead", None) is not None:
        # a row with no finite score keeps the running max -inf (base e or base 2 alike). The select
        # reads the max, not the row sum: a read of l0 here changed how the compiler contracts the
        # loop's multiply adds, and float32 rows with keys then differed in the last bit (measured
        # 2026-12-07 on the RTX 5070 Ti, 869 of 19712); with the max they keep their bits
        em.values[p.dead] = em.var("(m0 == float('-inf'))[:, None]", "dead")
    val = em.ex(o.expr, ci)
    _store(em, o, ci, val, "(BM, BD)", "mi & md" if md else "mi",
           full={p.i, p.d} <= free_axes(o.expr))
    if p.lse is not None:
        # the row's log sum exp from the online softmax's running max m0 and sum l0 (after a split
        # KV combine: the merged ones). With exp2 both are in base 2 units. A row with no key has
        # max -inf and sum 0: -inf, as the reference's log(0).
        lo = p.lse
        if em.opts.get("math") == "round_once":
            lse = em.var("m0 + _ro_log(l0)", "lse")
        else:
            lse = em.var(f"(m0 + tl.log2(l0)) * {LN2!r}" if _att_exp2(em.opts) else "m0 + tl.log(l0)", "lse")
        off = " + ".join(f"({'ri' if a == p.i else base[a][0]}) * st_{lo.name}_{dpos}"
                         for dpos, a in enumerate(lo.axes))
        em.line(f"tl.store(p_{lo.name} + {off}, {store_cast(em.opts, lse, lo.dtype)}, mask=ri < {em.size(p.i.size)})")


def kv_leaf(p, env: Dict[str, int], cfg: Dict) -> int:
    """Keys per split KV leaf of a launch (the KV_LEAF constexpr): decode_kv_chunk(N) when the
    launch's KV_CHUNK is a whole number of those, else KV_CHUNK itself (one leaf per program, a
    default mode chunk of the tuner's), 0 without a split. A leaf's partial (running max, sum and
    accumulator from its own start) is what the merge adds, leaf after leaf in key order, so the bits
    follow the leaves alone: how many leaves one program runs (KV_CHUNK) is a launch choice with the
    same bits."""
    ch = cfg.get("KV_CHUNK") or 0
    if not ch:
        return 0
    leaf = decode_kv_chunk(_sz(p.j.size, env))
    return leaf if leaf and ch % leaf == 0 else ch


def _emit_merge_step(em: Emitter, t: int, ex: str, spelled: bool, dst, src, tmp) -> None:
    """dst (max, sum, accumulator) merged with the partial src, in place: the one merge of split KV
    partials (kern_splitkv, a fused decode's merge, and a program that runs several leaves). tmp:
    names of the new max, the safe max and the two weights."""
    dm, dl, da = dst
    sm, sl, sa = src
    mn, ms, wa, wb = (f"{n}{t}" for n in tmp)
    em.line(f"{mn} = tl.maximum({dm}, {sm})")
    em.line(f"{ms} = tl.where({mn} == float('-inf'), 0.0, {mn})")
    em.line(f"{wa} = {em.fn(ex, f'{dm} - {ms}')}")
    em.line(f"{wb} = {em.fn(ex, f'{sm} - {ms}')}")
    if spelled:
        em.line(f"{dl} = tl.fma({dl}, {wa}, {sl} * {wb})")
        em.line(f"{da} = tl.fma({da}, {wa}[:, None], {sa} * {wb}[:, None])")
    else:
        em.line(f"{dl} = {dl} * {wa} + {sl} * {wb}")
        em.line(f"{da} = {da} * {wa}[:, None] + {sa} * {wb}[:, None]")
    em.line(f"{dm} = {mn}")


def _emit_kv_merge(em: Emitter, p: AttentionPlan, NJ: str, ex: str, spelled: bool, width: str,
                   cache: str) -> None:
    """Merge the split KV partials of query rows `ri` (value columns `rd`) in the leaf order
    0, 1, 2, ... into m{t}, l{t}, acc{t}: the combine of kern_splitkv and of a fused decode, the
    same operations in the same order, so the same bits. `width`: the record's column count,
    `cache`: the loads' cache modifier ("" or ".cg")."""
    T = len(p.terms)
    cm = f", cache_modifier='{cache}'" if cache else ""
    em.line(f"mrow = ri < {_att_rows_code(em, p)}")
    em.line(f"nch = tl.cdiv({NJ}, KV_LEAF)")

    def fetch(t, c, mask, suffix):
        off = em.var(_kv_offset(em, p, c, t, width), "wo")
        em.line(f"mc{t}{suffix} = tl.load(p_ws + {off}, mask={mask}, other=float('-inf'){cm})")
        em.line(f"lc{t}{suffix} = tl.load(p_ws + {off} + 1, mask={mask}, other=0.0{cm})")
        em.line(f"ac{t}{suffix} = tl.load(p_ws + {off}[:, None] + 2 + rd[None, :], "
                f"mask={mask}[:, None], other=0.0{cm})")
    for t in range(T):
        em.line(f"m{t} = tl.full((BM,), float('-inf'), tl.float32)")
        em.line(f"l{t} = tl.zeros((BM,), tl.float32)")
        em.line(f"acc{t} = tl.zeros((BM, BD), tl.float32)")
        fetch(t, "0", "mrow", "_n")
    # a loop, not unrolled: the chunk count is a runtime size. Chunk c + 1 is loaded while chunk c
    # merges, so the loads of one chunk wait behind the arithmetic of the last, not behind each
    # other (the loop was latency bound: 64 chunks took 18 us at batch 1); same merge, same bits
    em.line("for c in tl.range(0, nch, num_stages=3):")
    em.push()
    em.line("mnx = mrow & (c + 1 < nch)")
    for t in range(T):
        em.line(f"mc{t} = mc{t}_n")
        em.line(f"lc{t} = lc{t}_n")
        em.line(f"ac{t} = ac{t}_n")
        fetch(t, "c + 1", "mnx", "_n")
    for t in range(T):
        _emit_merge_step(em, t, ex, spelled, (f"m{t}", f"l{t}", f"acc{t}"), (f"mc{t}", f"lc{t}", f"ac{t}"),
                         ("mnew", "msafe", "wa", "wb"))
    em.pop()


# A split KV decode (KV_CHUNK > 0, at most DECODE_ROWS query rows per program) skips a key block whose
# every score is masked to -inf for every row of its program: a static cache decode attends over every
# slot with the slots past the position masked (2048 slots with 1025 live in the S4 gptfast step), and
# those blocks were read and added as zeros. The test reads the mask conditions alone (`_mask_conds`:
# the score is a select of -inf under conditions free of the dot product), never the keys, so a block
# is skipped by its mask alone; a score of any other form is never skipped. A skipped block changes nothing
# the update would have kept: the running max stays, the sums are scaled by exp(0) = 1 and the added
# weights are exact zeros (the one difference: an accumulator of -0.0 stays -0.0 where adding 0 * v
# would have made it +0.0). False walks every block (to time against). Measured 2026-12-10 on an L40S
# at 1500 MHz: see local_agents/DONE_06_L4_S4.md.
DECODE_SKIP_MASKED = True


def _mask_conds(score) -> Optional[List[Tuple[object, bool]]]:
    """The conditions under which a score is live, as (condition, holds) pairs, or None.

    The score must be a chain of selects with -inf on one side, ``where(c, s, -inf)`` (live where c
    holds) or ``where(c, -inf, s)`` (live where c does not), each condition free of every placeholder
    (the dot product), down to the remaining score. Where every pair is false the score is -inf
    whatever the dot product; where some is true the score may still be -inf, so the test errs on the
    side of reading the block."""
    out = []
    e = score
    while isinstance(e, ir.Where) and not any(isinstance(x, Placeholder) for x in walk(e.cond)):
        if ir.is_neg_inf(e.b):
            out.append((e.cond, True))
            e = e.a
        elif ir.is_neg_inf(e.a):
            out.append((e.cond, False))
            e = e.b
        else:
            break
    return out or None


def _score_masks(p: AttentionPlan) -> bool:
    """True when every score term has mask conditions (`_mask_conds`), so a block may be skipped."""
    return all(_mask_conds(t.score) is not None for t in p.terms)


def _fold_extreme(op: str, vals: List[str]) -> str:
    """Code for the elementwise min or max (op) of the given values, first to last."""
    out = vals[0]
    for v in vals[1:]:
        out = f"tl.{'minimum' if op == 'min' else 'maximum'}({out}, {v})"
    return out


def gen_attention(k: Kernel, p: AttentionPlan, opts) -> str:
    """Online softmax attention, `kern`, and its split KV combine, `kern_splitkv`.

    Two constexpr switches are chosen at launch (by the autotuner or the defaults): LPT runs the
    query blocks with the most key blocks first (largest start_m first, batch fastest), SPLIT runs
    the key blocks that no mask can touch in their own loop with every index mask and bounds check
    removed, and only the edge blocks with masks.

    KV_CHUNK (launch config, a multiple of BN, or 0) splits the keys: with KV_CHUNK > 0 grid axis 2
    runs one program per chunk of KV_CHUNK keys, each storing its float32 running max, sum and
    accumulator to the workspace `p_ws`, and `kern_splitkv` merges the chunks in the fixed order
    0, 1, 2, ... before the epilogue. Decode (one query row) then uses many programs instead of
    one per batch and head. No atomics: the same inputs and config give the same bits every run."""
    em = Emitter(k, opts)
    T = len(p.terms)
    # deterministic: every multiply add of the online softmax is written as one (tl.fma, or the
    # dot's accumulator) and the module launches with enable_fp_fusion=False (generate), so no
    # compiler decides which a*b+c become one rounding. That choice followed constant folding: a
    # static key count and a symbolic one fused differently, and a float16 encoder layer's static
    # compile differed from the dynamic one in up to 144 of 32768 outputs (compiler/dynamic.py).
    ro = opts.get("math") == "round_once"
    # round once (docs/ROUND_ONCE.md, attention): exp is _ro_exp, every multiply add is spelled, the
    # row sum of each key block is the exact fixed point sum _ts_psum and 1 / l is div_rn, so no step
    # of the online softmax depends on a vendor's math library, reduction tree or contraction
    spelled = (bool(opts.get("deterministic")) and _sched(opts, "spelled_fma")) or ro
    # the block row sum is the order free fixed point sum _ts_psum in round once mode and in policy
    # invariant mode. A tl.sum's tree follows the layout Triton picks for the weights, and that
    # follows the kernel's other loads: on sm_120 compiled variants of the step's kernel (other
    # argument divisibility) gave the weights sizePerThread [1, 1] where the trainer's had [1, 8], so the
    # two kernels (masks [T + 1, S] and [B, 1, T + 1, S]) added a row in other orders and l's
    # last bit differed (residual, window 5 bf16 seed 23; docs/ONPOLICY.md)
    osum = ro or bool(opts.get("policy_invariant"))
    # The split KV merge is spelled in every mode: it is generated twice (inside the main kernel and
    # as kern_splitkv) and both must give the same bits. Written as a * b + c, the same text gave
    # float32 outputs that differed in the last bit between the two (404 of 8192; the stored
    # partials were equal, 0 of 83200), and between folded and per head decodes (measured 2026-11-28).
    merge_spelled = _sched(opts, "spelled_fma")
    sig = _signature(k, bool(em.checks)) + ["tk_addr", "p_ws", "BM: tl.constexpr",
                                            "BN: tl.constexpr", "BD: tl.constexpr"]
    sig += [f"BC{t}: tl.constexpr" for t in range(T)]
    sig += ["LPT: tl.constexpr", "SPLIT: tl.constexpr", "KV_CHUNK: tl.constexpr",
            "FUSE: tl.constexpr", "KV_ALL: tl.constexpr", "KV_LEAF: tl.constexpr"]
    if _runs_plan(p):     # WHOLE_RUNS: only a kernel that can take the two launches has RUNS
        sig.append("RUNS: tl.constexpr")
    head = [_jit_line(sig), f"def kern({', '.join(sig)}):"]
    NI, NJ = _att_rows_code(em, p), em.size(p.j.size)
    use_exp2 = _att_exp2(opts)
    ex = "exp2" if use_exp2 else "exp"
    base, md = _attention_head(em, p)
    vdt = _dot_dtype(p.v)
    wr = _runs_plan(p)
    if wr:
        # WHOLE_RUNS: a row is a whole run when its run starts at its first live key (a row with a hole
        # has the run (N, 0); a row without live keys has both at N). RUNS 1 leaves the programs
        # whose rows all are to RUNS 2, and RUNS 2 the others to RUNS 1.
        em.line("if RUNS > 0:")
        em.push()
        cr = Ctx({**base, p.i: (_irow(p), "mi")}, {})
        a, b = em.ex(p.dyn_in[0][0], cr), em.ex(p.dyn[0][0], cr)
        em.line(f"ts_wr = tl.min(tl.where(mi, ({a} <= {b}).to(tl.int32), 1))")
        em.line("if RUNS == 1:")
        em.push()
        em.line("if ts_wr == 1:")
        em.line("    return")
        em.pop()
        em.line("else:")
        em.push()
        em.line("if ts_wr == 0:")
        em.line("    return")
        em.pop()
        em.pop()
    # scores as written (edge blocks) and with the analysed index masks removed (interior
    # blocks); with exp2 both are multiplied by log2(e), folded into the score's constants. The
    # whole run programs (RUNS 2) take both without the interior run conjunct: inside a whole run
    # row's range its mask is true, so the score is the same without reading it (_strip_run)
    scores, inner, inner_dyn, wscores, winner = [], [], [], [], []
    for term in p.terms:
        sc = term.score
        st = _strip_bounds(sc, p.i, p.j)
        sd = _strip_dyn(sc, p.i, p.j, p.batch) if any(p.dyn_in) else st
        ws = _strip_run(sc, p.i, p.j, p.batch)
        wi = _strip_bounds(ws, p.i, p.j)
        if use_exp2:
            sc, st, sd = _scale_expr(sc, LOG2E), _scale_expr(st, LOG2E), _scale_expr(sd, LOG2E)
            ws, wi = _scale_expr(ws, LOG2E), _scale_expr(wi, LOG2E)
        scores.append(sc)
        inner.append(st)
        inner_dyn.append(sd)
        wscores.append(ws)
        winner.append(wi)
    cur = {"scores": scores, "inner": inner}
    # queries: loaded once per program
    qs = []
    for t, term in enumerate(p.terms):
        em.line(f"rc{t} = tl.arange(0, BC{t})")
        mcq = _block_mask(em, term.c.size, f"rc{t}", f"mcq{t}", col=False)
        mck = _block_mask(em, term.c.size, f"rc{t}", f"mck{t}", col=True)
        cq = Ctx({**base, p.i: (_irow(p), "mi"), term.c: (f"rc{t}[None, :]", mcq)}, {})
        qdt = _dot_dtype(term.q, term.kk)
        q = em.operand(term.q, cq, qdt, mcq)
        q = em.full(q, term.q, (p.i, term.c), f"(BM, BC{t})", _TL[qdt], "q")
        if _x3(qdt, opts):       # the query tile's split parts, made once per program
            em.line(f"xqh{t}, xql{t}, xqi{t} = _ts_lhs({q})")
        qs.append((q, qdt, mck))
        em.line(f"m{t} = tl.full((BM,), float('-inf'), tl.float32)")
        em.line(f"l{t} = tl.zeros((BM,), tl.float32)")
        em.line(f"acc{t} = tl.zeros((BM, BD), tl.float32)")

    def body(masked: bool, skip: bool = False, run: bool = False):
        em.push()
        em.line("rj = n0 + tl.arange(0, BN)")
        if masked:
            em.line(f"mjr = rj[None, :] < {NJ}")
            em.line(f"mjc = rj[:, None] < {NJ}")
            jr, jc = "mjr", "mjc"
        else:
            jr = jc = None
        if skip:
            # a key block whose every score is masked to -inf for every row of the program
            # (DECODE_SKIP_MASKED) is not read: its update would keep the running max, scale the
            # sums by exp(0) = 1 and add zeros. Live: some term's mask conditions all hold.
            cz = Ctx({**base, p.i: (_irow(p), "mi"), p.j: ("rj[None, :]", jr)}, {})
            live = []
            for term in p.terms:
                conds = [f"(({em.ex(c, cz)}) {'!=' if holds else '=='} 0)" for c, holds in _mask_conds(term.score)]
                live.append("(" + " & ".join(conds) + ")")
            em.line(f"ts_live = tl.max(tl.where(({' | '.join(live)}) & mjr & mi, 1, 0)) > 0")
            em.line("if ts_live:")
            em.push()
        cv = Ctx({**base, p.j: ("rj[:, None]", jc), p.d: ("rd[None, :]", md)}, {})
        v = em.operand(p.v, cv, vdt, jc)
        v = em.full(v, p.v, (p.j, p.d), "(BN, BD)", _TL[vdt], "v")
        for t, term in enumerate(p.terms):
            q, qdt, mck = qs[t]
            ck = Ctx({**base, p.j: ("rj[None, :]", jr), term.c: (f"rc{t}[:, None]", mck)}, {})
            kt = em.operand(term.kk, ck, qdt, mck)
            kt = em.full(kt, term.kk, (p.j, term.c), f"(BC{t}, BN)", _TL[qdt], "kt")
            if _exact_tc(qdt, opts):
                dot = em.var(_exact_dot(q, kt, f"BC{t}", qdt), "qk")
            elif _x3(qdt, opts):
                dot = em.var(f"_ts_mml(xqh{t}, xql{t}, xqi{t}, {kt})", "qk")
            else:
                dot = em.var(f"tl.dot({q}, {kt}{_precision_arg(qdt, opts)})", "qk")
            cs = Ctx({**base, p.i: (_irow(p), "mi"), p.j: ("rj[None, :]", jr)}, {})
            em.values[Placeholder("dot")] = dot
            s = em.ex(cur["scores"][t] if masked else (inner_dyn[t] if run else cur["inner"][t]), cs)
            del em.values[Placeholder("dot")]
            if masked:
                s = em.var(f"tl.where(mjr, {s}, float('-inf'))", "s")
            elif run:
                # a select between the scaled score and its uses, as every masked block has, so the
                # compiler has no other chance to contract the scaling into exp2's subtraction here than
                # in the masked walk (whose bits the run blocks keep). Rows past the end take -inf.
                s = em.var(f"tl.where(mi, {s}, float('-inf'))", "s")
            em.line(f"mnew{t} = tl.maximum(m{t}, tl.max({s}, axis=1))")
            em.line(f"msafe{t} = tl.where(mnew{t} == float('-inf'), 0.0, mnew{t})")
            em.line(f"alpha{t} = {em.fn(ex, f'm{t} - msafe{t}')}")
            em.line(f"pr{t} = {em.fn(ex, f'{s} - msafe{t}[:, None]')}")
            rsum = f"_ts_psum(pr{t})" if osum else f"tl.sum(pr{t}, axis=1)"
            if spelled:
                em.line(f"l{t} = tl.fma(l{t}, alpha{t}, {rsum})")
            else:
                em.line(f"l{t} = l{t} * alpha{t} + {rsum}")
            if _exact_tc(vdt, opts) or _x3(vdt, opts):
                pv = (_exact_dot(half_cast(opts, f'pr{t}', vdt), v, 'BN', vdt) if _exact_tc(vdt, opts)
                      else f"_ts_x3u(pr{t}, {v})")       # softmax weights in [0, 1]: no row scaling
                em.line(f"acc{t} = tl.fma(acc{t}, alpha{t}[:, None], {pv})" if spelled else
                        f"acc{t} = acc{t} * alpha{t}[:, None] + {pv}")
            elif getattr(p, "policy_invariant", False):
                # policy invariant mode: each block's products from a zero accumulator, then one IEEE
                # fused multiply add into the running sum. A tensor core dot that accumulates into acc
                # is not an IEEE add (the accumulator is aligned to the products), so a block masked
                # for a row (zero weights) could still change that row's bits, and a trainer tile and
                # a decode row walk different numbers of such blocks (bf16 window 5)
                pv = em.var(f"tl.dot(pr{t}.to({_TL[vdt]}), {v}{_precision_arg(vdt, opts)})", "pv")
                em.line(f"acc{t} = tl.fma(acc{t}, alpha{t}[:, None], {pv})")
            elif spelled:      # the rescaled accumulator is the dot's own accumulator
                em.line(f"acc{t} = tl.dot(pr{t}.to({_TL[vdt]}), {v}, acc{t} * alpha{t}[:, None]"
                        f"{_precision_arg(vdt, opts)})")
            else:
                em.line(f"acc{t} = acc{t} * alpha{t}[:, None] + "
                        f"tl.dot(pr{t}.to({_TL[vdt]}), {v}{_precision_arg(vdt, opts)})")
            em.line(f"m{t} = mnew{t}")
        if skip:
            em.pop()
        em.pop()

    lo = "0"
    hi = NJ
    if p.lo_off is not None:
        em.line(f"lo = (tl.maximum(start_m + ({p.lo_off}), 0) // BN) * BN")
        lo = "lo"
    if p.hi_off is not None:
        em.line(f"hi = tl.minimum(start_m + BM + ({p.hi_off}), {NJ})")
        hi = "hi"
    dlo, dhi = getattr(p, "dyn", ((), ()))
    if dlo or dhi:
        # the rows' own live key ranges (_dyn_bounds): the walk starts at the block of the smallest
        # first key of the program's rows and stops after the largest last key; rows past the end
        # take no part. Same blocks on the BN grid as the full walk, in the same order.
        cr = Ctx({**base, p.i: (_irow(p), "mi")}, {})
        if dlo:
            v = [em.ex(x, cr) for x in dlo]
            em.line(f"ts_dlo = tl.min(tl.where(mi, {_fold_extreme('min', v)}, {NJ})).to(tl.int32)")
            em.line(f"lo = tl.maximum({lo}, (ts_dlo // BN) * BN)")
            lo = "lo"
        if dhi:
            v = [em.ex(x, cr) for x in dhi]
            em.line(f"ts_dhi = tl.max(tl.where(mi, {_fold_extreme('max', v)}, 0)).to(tl.int32)")
            em.line(f"hi = tl.minimum({hi}, ts_dhi)")
            hi = "hi"
    il, ih = _interior_bounds(p)
    em.line("if KV_CHUNK > 0:")
    em.push()
    # the keys [c0, c0 + KV_CHUNK) of this program, one leaf (kv_leaf) after another: each leaf's
    # partial from its own start (every block masked: leaves are short, so the interior split would
    # not pay; an empty leaf has max -inf and sum 0). Each partial is stored to its leaf's slot, or,
    # with KV_ALL (one program runs every leaf), merged at once in leaf order by the merge's own
    # lines, so the bits are those of the stored partials merged by kern_splitkv.
    leaf = "KV_LEAF"
    em.line("c0 = tl.program_id(2) * KV_CHUNK")
    em.line(f"mrow = ri < {NI}")
    for t in range(T):
        em.line(f"fm{t} = tl.full((BM,), float('-inf'), tl.float32)")
        em.line(f"fl{t} = tl.zeros((BM,), tl.float32)")
        em.line(f"facc{t} = tl.zeros((BM, BD), tl.float32)")
    em.line(f"for lf in range(c0, tl.minimum({NJ}, c0 + KV_CHUNK), {leaf}):")
    em.push()
    for t in range(T):
        em.line(f"m{t} = tl.full((BM,), float('-inf'), tl.float32)")
        em.line(f"l{t} = tl.zeros((BM,), tl.float32)")
        em.line(f"acc{t} = tl.zeros((BM, BD), tl.float32)")
    em.line(f"for n0 in range(tl.maximum({lo}, lf), tl.minimum({hi}, lf + {leaf}), BN):")
    body(True, skip=DECODE_SKIP_MASKED and _score_masks(p))
    em.line("if KV_ALL:")
    em.push()
    for t in range(T):
        _emit_merge_step(em, t, ex, merge_spelled, (f"fm{t}", f"fl{t}", f"facc{t}"),
                         (f"m{t}", f"l{t}", f"acc{t}"), ("fgn", "fgs", "fga", "fgb"))
    em.pop()
    em.line("else:")
    em.push()
    for t in range(T):
        off = em.var(_kv_offset(em, p, f"lf // {leaf}", t), "wo")
        em.line(f"tl.store(p_ws + {off}, m{t}, mask=mrow)")
        em.line(f"tl.store(p_ws + {off} + 1, l{t}, mask=mrow)")
        em.line(f"tl.store(p_ws + {off}[:, None] + 2 + rd[None, :], acc{t}, mask=mrow[:, None])")
    em.pop()
    em.pop()
    em.line("if KV_ALL:")
    em.push()
    for t in range(T):
        em.line(f"m{t} = fm{t}")
        em.line(f"l{t} = fl{t}")
        em.line(f"acc{t} = facc{t}")
    _attention_epilogue(em, k, p, base, md)
    em.pop()
    # FUSE: the last program of this query block to store its partials merges every chunk, in
    # the order 0, 1, 2, ... (the merge of kern_splitkv, so the same bits) and runs the epilogue.
    # Every thread's stores come before one gpu scope acquire release ticket (CTA barrier first);
    # the partials are loaded through L2 (.cg), never a stale L1 line. The winner sets the ticket
    # back to zero, so the next launch (or graph replay) starts from zero again.
    em.line("if FUSE:")
    em.push()
    em.line("tl.debug_barrier()")
    em.line(f"tkp = tk_addr.to(tl.pointer_type(tl.int32)) + (pb * tl.cdiv({NI}, BM) + pm)")
    em.line(f"tkt = tl.atomic_add(tkp, 1, sem='acq_rel', scope='gpu')")
    em.line(f"if tkt == tl.cdiv({NJ}, KV_CHUNK) - 1:")
    em.push()
    em.line("tl.atomic_xchg(tkp, 0, sem='relaxed', scope='gpu')")
    _emit_kv_merge(em, p, NJ, ex, merge_spelled, "BD", ".cg")
    _attention_epilogue(em, k, p, base, md)
    em.pop()
    em.pop()
    em.pop()
    em.line("else:")     # no split: the whole key range, then the epilogue
    em.push()
    if getattr(p, "policy_invariant", False):
        # policy invariant mode (truestar.onpolicy): the key blocks lie on a grid that starts at the
        # sequence's first real key P, never at a multiple of BN or at a window start. P is the first
        # key query row 0 may attend: the caller's anchor row (DecoderLM pad_attend_valid puts the
        # row's real keys there, no causality, no window). The program then starts at the grid point
        # at or before its own first attendable key. A row left padded by P keys walks the same
        # logical keys in the same blocks as the row unpadded, whatever query tile or window it sits
        # in: the online softmax rescales at the same keys and every block's dot adds the same
        # products in the same places; keys a row may not attend add exact zeros. Both passes
        # evaluate only the score's masks (the dot replaced by 0).
        def first_key(rows: str, rmask: str, var: str, a: str, b: str):
            em.line(f"{var} = tl.zeros((), tl.int32) + {NJ}")
            em.line(f"for n0 in range({a}, {b}, BN):")
            em.push()
            em.line("rj = n0 + tl.arange(0, BN)")
            em.line(f"mjr = rj[None, :] < {NJ}")
            cs = Ctx({**base, p.i: (rows, rmask), p.j: ("rj[None, :]", "mjr")}, {})
            em.values[Placeholder("dot")] = em.var("tl.zeros((BM, BN), tl.float32)", "z0")
            fin = [f"({em.ex(sc, cs)} > float('-inf'))" for sc in scores]
            del em.values[Placeholder("dot")]
            em.line(f"ts_okj = ({' | '.join(fin)}) & mjr & {rmask}")
            em.line(f"{var} = tl.minimum({var}, tl.min(tl.where(ts_okj, rj[None, :], {NJ})))")
            em.pop()
        em.line("ts_ar0 = ri[:, None] * 0")
        em.line("ts_am0 = ts_ar0 == 0")
        first_key("ts_ar0", "ts_am0", "ts_pz", "0", NJ)     # every key: the analysed bounds are the program's rows'
        first_key(_irow(p), "mi", "ts_ap", lo, hi)
        em.line(f"anc = tl.where(ts_ap < {NJ}, ts_pz + ((ts_ap - ts_pz) // BN) * BN, {NJ})")
        em.line(f"for n0 in range(anc, {hi}, BN):")
        body(True)
        _attention_epilogue(em, k, p, base, md)
        em.pop()
        return "\n".join(head + em.lines) + "\n\n\n" + _attention_splitkv(k, p, opts, NJ, ex, merge_spelled)
    em.line("if SPLIT:")
    em.push()
    def walk():     # the walk of one launch (WHOLE_RUNS: of each, with its own scores)
        rlo, rhi = p.dyn_in
        # key blocks [lo, a_in): masked (window start); [a_in, b_in): interior, no masks at all;
        # [b_in, hi): masked (causal diagonal and the ragged tail)
        if il is not None:
            em.line(f"a_in = {lo} + ((tl.maximum(start_m + BM - 1 + ({il}) - {lo}, 0) + BN - 1) "
                    f"// BN) * BN")
            em.line(f"a_in = tl.minimum(a_in, {hi})")
            em.line(f"for n0 in range({lo}, a_in, BN):")
            body(True)
            a_in = "a_in"
        else:
            a_in = lo
        hin = f"tl.minimum(start_m + ({ih + 1}), {NJ})" if ih is not None else NJ
        if dhi:      # the interior ends with the rows' ranges as well (blocks past them are left out)
            hin = f"tl.minimum({hin}, {hi})"
        em.line(f"b_in = {lo} + (tl.maximum({hin} - {lo}, 0) // BN) * BN")
        em.line(f"b_in = tl.maximum(b_in, {a_in})")
        if rlo and rhi:
            # inside [a_in, b_in), the blocks inside every row's interior run (_dyn_inner) skip the row
            # range bounds and the mask itself: [a_in, c_in) and [d_in, b_in) as before, [c_in, d_in)
            # without them. The same blocks in the same order, and the same scores (all live there).
            cr = Ctx({**base, p.i: (_irow(p), "mi")}, {})
            vlo = _fold_extreme("max", [em.ex(x, cr) for x in rlo])
            vhi = _fold_extreme("min", [em.ex(x, cr) for x in rhi])
            em.line(f"ts_ilo = tl.max(tl.where(mi, {vlo}, 0)).to(tl.int32)")
            em.line(f"ts_ihi = tl.min(tl.where(mi, {vhi}, {NJ})).to(tl.int32)")
            em.line(f"c_in = tl.minimum(tl.maximum(((ts_ilo + BN - 1) // BN) * BN, {a_in}), b_in)")
            em.line("d_in = tl.minimum(tl.maximum((ts_ihi // BN) * BN, c_in), b_in)")
            em.line(f"for n0 in range({a_in}, c_in, BN):")
            body(False)
            em.line("for n0 in range(c_in, d_in, BN):")
            body(False, run=True)
            em.line("for n0 in range(d_in, b_in, BN):")
            body(False)
        else:
            em.line(f"for n0 in range({a_in}, b_in, BN):")
            body(False)
        em.line(f"for n0 in range(b_in, {hi}, BN):")
        body(True)
    if wr:
        em.line("if RUNS == 2:")
        em.push()
        cur.update(scores=wscores, inner=winner)
        walk()
        cur.update(scores=scores, inner=inner)
        em.pop()
        em.line("else:")
        em.push()
        walk()
        em.pop()
    else:
        walk()
    em.pop()
    em.line("else:")
    em.push()
    em.line(f"for n0 in range({lo}, {hi}, BN):")
    body(True)
    em.pop()
    _attention_epilogue(em, k, p, base, md)
    em.pop()
    main = "\n".join(head + em.lines)
    return main + "\n\n\n" + _attention_splitkv(k, p, opts, NJ, ex, merge_spelled)


def _attention_splitkv(k: Kernel, p: AttentionPlan, opts, NJ: str, ex: str, merge_spelled: bool) -> str:
    """The split KV combine kernel ``kern_splitkv``: merge the chunk partials in the fixed order 0, 1,
    2, ..., then the epilogue."""
    em = Emitter(k, opts)
    sig2 = _signature(k, bool(em.checks)) + ["tk_addr", "p_ws", "BM: tl.constexpr",
                                             "BD: tl.constexpr", "BDW: tl.constexpr",
                                             "LPT: tl.constexpr", "KV_CHUNK: tl.constexpr",
                                             "KV_LEAF: tl.constexpr"]
    head2 = [_jit_line(sig2), f"def kern_splitkv({', '.join(sig2)}):"]
    base, md = _attention_head(em, p, dsplit=True)
    _emit_kv_merge(em, p, NJ, ex, merge_spelled, "BDW", "")
    _attention_epilogue(em, k, p, base, md)
    return "\n".join(head2 + em.lines)


# =========================================================================== module + launch


def _f32(v: float) -> float:
    """v rounded to the nearest float32."""
    import struct
    return struct.unpack("<f", struct.pack("<f", v))[0]


# float32 exp(x) of a kernel expression (CODEGEN 22). tl.exp is ex2.approx(x * L) with L = log2 e
# rounded to float32, which is 0.22 u low: every result is off by 0.22 |x| u one way, and the TS960 lean test refused a
# correct exp over x in [44.36, 44.6]. Here x log2 e is formed with log2 e in two float32 parts, L_HI + L_LO: the
# product's exact rounding error (one fma) and x L_LO are added back before the one rounding to the argument of ex2,
# so the argument is x log2 e rounded to nearest (unbiased) instead of a product with a biased constant. An infinite
# or NaN argument keeps the plain product (the fmas give NaN there; ex2 of +-inf is inf or 0 as exp's).
LOG2E_HI = _f32(1.4426950408889634)
LOG2E_LO = _f32(1.4426950408889634 - LOG2E_HI)
EXP_SOURCE = ("@triton.jit\ndef _ts_exp(x):\n"
              f"    p = x * {LOG2E_HI!r}\n"
              f"    r = tl.fma(x, {LOG2E_HI!r}, -p)\n"
              f"    q = p + tl.fma(x, {LOG2E_LO!r}, r)\n"
              "    return tl.exp2(tl.where(q == q, q, p))\n\n\n")


# a model's cast to float8 E4M3 FN and back (ir.EXACT_ROUND_OPS), added to a kernel's source only where
# it is used, so no other kernel's source changes. Triton's own conversion is not it: below sm_90 it
# goes through float16 (two roundings next to a midpoint), and sm_86 has no float8 conversion at
# all. Here, on the bits (the IR's cast
# rule, ir/reference.py): |x| as float32 saturated at 448, its exponent e (at least -6, the subnormal
# spacing 2**-9), y = |x| 2**(3 - e) exact, y rounded to nearest even by adding and taking away 2**23
# (y < 16), times 2**(e - 3) exact; an infinity or NaN gives NaN, and the sign of x is put back on
# the bits (-0 stays -0).
F8_SOURCE = ("@triton.jit\ndef _ts_f8e4m3(x):\n"
             "    f = x.to(tl.float32)\n"
             "    b = f.to(tl.int32, bitcast=True)\n"
             "    a0 = tl.abs(f)\n"
             "    a = tl.where(a0 > 448.0, 448.0, a0)\n"
             "    e = tl.maximum(((a.to(tl.int32, bitcast=True) >> 23) & 255) - 127, -6)\n"
             "    q = ((e + 124) << 23).to(tl.float32, bitcast=True)\n"
             "    qi = ((130 - e) << 23).to(tl.float32, bitcast=True)\n"
             "    y = a * qi\n"
             "    r = ((y + 8388608.0) - 8388608.0) * q\n"
             "    nan = (b | 2143289344).to(tl.float32, bitcast=True)\n"
             "    r = tl.where((a0 != a0) | (a0 > 3.4028234663852886e38), nan, r)\n"
             "    return (r.to(tl.int32, bitcast=True) | (b & -2147483648)).to(tl.float32, bitcast=True)\n\n\n")


HEADER = ("import triton\nimport triton.language as tl\nfrom triton.language.extra import libdevice\n\n\n"
          "@triton.jit\ndef _ts_or(a, b):\n    return a | b\n\n\n"  # or reduction (order free sum flags)
          # max and min reductions that keep a NaN (tl.max and tl.min drop it: _extreme above)
          "@triton.jit\ndef _ts_max(a, b):\n    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)\n\n\n"
          "@triton.jit\ndef _ts_min(a, b):\n    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)\n\n\n"
          + EXP_SOURCE)


_ROUND_ONCE = ("exp", "log", "tanh", "erf", "rsqrt", "sigmoid", "expm1", "cos", "sin")


# float32 to float16 and bfloat16, rounded to nearest even on the bits. Round once kernels use these
# instead of the compiler's conversion: on a Radeon 780M (Triton 3.7.1, ROCm 10.2) a float32 exactly
# halfway between two float16 values was rounded toward zero (x * sigmoid(x) at x = -2.7246094 gave
# float16 bits 45405 where IEEE nearest even gives 45406; the RTX 5060 gives 45406), and the
# attention weights cast to float16 differed in 60 of 1048576 outputs. Integer operations and one
# exact float32 rounding step only, so every vendor gives the IEEE bits. NaN gives the canonical
# quiet NaN (0x7E00, 0x7FC0), as round once results do.
HALF_SOURCE = """
@triton.jit
def _ts_to_f16(x):
    x = x.to(tl.float32)
    u = x.to(tl.int32, bitcast=True)
    sgn = (u >> 16) & 32768
    a = u & 2147483647
    # normal float16 range: drop 13 fraction bits, nearest even (a carry moves into the exponent)
    rem = a & 8191
    h = (a >> 13) - 114688
    h = h + ((rem > 4096) | ((rem == 4096) & ((h & 1) == 1))).to(tl.int32)
    # subnormal float16 range: |x| * 2**24 is exact, then the nearest integer, ties to even
    q = tl.abs(x) * 16777216.0
    q = (q + 12582912.0) - 12582912.0
    hs = q.to(tl.int32)
    h = tl.where(a < 947912704, hs, h)
    h = tl.where(a >= 1199566848, 31744, h)
    h = tl.where(a > 2139095040, 32256, h | sgn)
    return h.to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _ts_to_bf16(x):
    x = x.to(tl.float32)
    u = x.to(tl.int32, bitcast=True)
    a = u & 2147483647
    r = (u + 32767 + ((u >> 16) & 1)) >> 16
    r = tl.where(a > 2139095040, 32704, r)
    return (r & 65535).to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _ts_to_f32c(x):
    # same bits mode's float32 store: every NaN as the canonical quiet NaN 0x7FC00000, chosen on
    # the integer bits (an NVIDIA add or multiply makes 0x7FFFFFFF, and LLVM may fold a float select
    # between NaNs), every other value as it is
    u = x.to(tl.float32).to(tl.int32, bitcast=True)
    u = tl.where((u & 2147483647) > 2139095040, 2143289344, u)
    return u.to(tl.float32, bitcast=True)
""".strip("\n")


def half_cast(opts, v: str, dt: str) -> str:
    """Source converting value v to dt: the bit exact helpers for float16 and bfloat16 in round
    once kernels, the compiler's conversion otherwise."""
    if opts.get("math") == "round_once" and dt in ("float16", "bfloat16"):
        return f"_ts_to_{'f16' if dt == 'float16' else 'bf16'}({v})"
    return f"({v}).to({_TL[dt]})"


def same_bits_store(opts) -> bool:
    """Whether every float32 output's NaN is stored as the canonical quiet NaN (_ts_to_f32c): the
    same bits mode, math="round_once" with deterministic=True, as the 'cpu' backend stores it
    (cpu_backend.same_bits_mode). The half outputs of round once kernels already are (half_cast)."""
    return opts.get("math") == "round_once" and bool(opts.get("deterministic"))


def store_cast(opts, v: str, dt: str) -> str:
    """Source converting value v to an output of dtype dt for its store: half_cast, and in same
    bits mode a float32 output with the canonical NaN (same_bits_store)."""
    if dt == "float32" and same_bits_store(opts):
        return f"_ts_to_f32c({v})"
    return half_cast(opts, v, dt)


def _att_exp2(opts) -> bool:
    """True when the attention loop computes its softmax in base 2 (scores scaled by log2(e)).
    Never in round once mode, whose exp is _ro_exp of the natural score."""
    return _sched(opts, "exp2") and opts.get("math") != "round_once"


# Row sum of one key block of softmax weights in round once attention. Every weight p is
# exp(s - m) with m the running maximum, so 0 <= p <= 1 (or NaN). Each is cut to the grid 2**-40
# (p * 2**40 is exact, the conversion truncates toward zero, which IEEE defines), the integers are
# added in int64 (exact in any order: below 2**40 per term, far fewer than 2**23 terms), and the
# total is converted to float32 once (round to nearest) and scaled back exactly. So the sum does
# not depend on the reduction tree, the warp or wave size or the layout a vendor's compiler picks.
# Error: below 2**-40 per term plus half an ulp of the block sum; the final l is at least 1 (the
# maximum's own weight), so over S keys the relative error of l is below S * 2**-40 + S/BN * 2**-24
# from these sums (2**-30 for S = 1024). Any NaN weight gives NaN.
# float32 attention products as three float16 tensor core products (the default for float32
# attention on NVIDIA without TF32, TRUESTAR_ATTENTION_F32; the backward's _x3 in
# compiler/attention_bwd.py is the same function). Every row of a and column of b is scaled by a power
# of two (exact) so its largest magnitude lies in [2^13, 2^14), inside float16's range, then split
# into h = fp16(x) and l = fp16((x - h) * 2^12); a b = ha hb + (la hb + ha lb) 2^-12, each partial
# summed in float32 by the tensor core over this one tile's K only, joined by one IEEE fma, and the
# scalings undone (exact). The dropped la lb term is below 2^-24 of |a| |b|.
X3_SOURCE = """
@triton.jit
def _ts_p2(m):
    e = (m.to(tl.int32, bitcast=True) >> 23) & 0xFF
    fs = tl.minimum(tl.maximum(267 - e, 1), 253)
    return (fs << 23).to(tl.float32, bitcast=True), ((254 - fs) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _ts_p2e(m):
    e = (m.to(tl.int32, bitcast=True) >> 23) & 0xFF
    fs = tl.minimum(tl.maximum(267 - e, 1), 253)
    return (fs << 23).to(tl.float32, bitcast=True), 127 - fs


@triton.jit
def _ts_unscale(r, iea, ieb):
    e = iea[:, None] + ieb[None, :]
    f1 = tl.minimum(tl.maximum(e, -126), 127)
    return r * ((f1 + 127) << 23).to(tl.float32, bitcast=True) * ((e - f1 + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _ts_x3(a, b):
    sa, iea = _ts_p2e(tl.max(tl.abs(a), axis=1))
    sb, ieb = _ts_p2e(tl.max(tl.abs(b), axis=0))
    a = a * sa[:, None]
    b = b * sb[None, :]
    ah = a.to(tl.float16)
    bh = b.to(tl.float16)
    al = ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16)
    bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
    z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
    main = tl.dot(ah, bh, z)  # tf32-guard: float16 halves of float32 operands (x3 split)
    small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
    return _ts_unscale(tl.fma(small, 1.0 / 4096.0, main), iea, ieb)


@triton.jit
def _ts_x3u(a, b):
    sb, ib = _ts_p2(tl.max(tl.abs(b), axis=0))
    b = b * sb[None, :]
    ah = a.to(tl.float16)
    al = ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16)
    bh = b.to(tl.float16)
    bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
    z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
    main = tl.dot(ah, bh, z)  # tf32-guard: float16 halves of float32 operands (x3 split)
    small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
    return tl.fma(small, 1.0 / 4096.0, main) * ib[None, :]


@triton.jit
def _ts_lhs(a):
    sa, iea = _ts_p2e(tl.max(tl.abs(a), axis=1))
    a = a * sa[:, None]
    ah = a.to(tl.float16)
    return ah, ((a - ah.to(tl.float32)) * 4096.0).to(tl.float16), iea


@triton.jit
def _ts_half(a):
    M: tl.constexpr = a.shape[0]
    K: tl.constexpr = a.shape[1]
    return tl.split(tl.reshape(a, (M, K // 2, 2)))


@triton.jit
def _ts_kd2(a, b):
    a0, a1 = _ts_half(a)
    b0, b1 = _ts_half(tl.trans(b))
    z = tl.zeros((a.shape[0], b.shape[1]), tl.float32)
    return tl.dot(a0, tl.trans(b0), z) + tl.dot(a1, tl.trans(b1), z)  # tf32-guard: float16 halves of float32 operands (x3 split)


@triton.jit
def _ts_kd4(a, b):
    a0, a1 = _ts_half(a)
    b0, b1 = _ts_half(tl.trans(b))
    return _ts_kd2(a0, tl.trans(b0)) + _ts_kd2(a1, tl.trans(b1))


@triton.jit
def _ts_kd8(a, b):
    a0, a1 = _ts_half(a)
    b0, b1 = _ts_half(tl.trans(b))
    return _ts_kd4(a0, tl.trans(b0)) + _ts_kd4(a1, tl.trans(b1))


@triton.jit
def _ts_kdot(a, b):
    K: tl.constexpr = a.shape[1]
    if K == 128:
        return _ts_kd8(a, b)
    elif K == 64:
        return _ts_kd4(a, b)
    elif K == 32:
        return _ts_kd2(a, b)
    else:
        return tl.dot(a, b, tl.zeros((a.shape[0], b.shape[1]), tl.float32))  # tf32-guard: float16 halves of float32 operands (x3 split)


@triton.jit
def _ts_mml(ah, al, iea, b):
    sb, ieb = _ts_p2e(tl.max(tl.abs(b), axis=0))
    b = b * sb[None, :]
    bh = b.to(tl.float16)
    bl = ((b - bh.to(tl.float32)) * 4096.0).to(tl.float16)
    z = tl.zeros((ah.shape[0], b.shape[1]), tl.float32)
    main = _ts_kdot(ah, bh)
    small = tl.dot(al, bh, tl.dot(ah, bl, z))  # tf32-guard: float16 halves of float32 operands (x3 split)
    return _ts_unscale(tl.fma(small, 1.0 / 4096.0, main), iea, ieb)
""".strip("\n")

PSUM_SCALE, PSUM_UNSCALE = 2.0 ** 40, 2.0 ** -40
PSUM_SOURCE = f"""
@triton.jit
def _ts_psum(p):
    ok = p == p
    q = (tl.where(ok, p, 0.0) * {PSUM_SCALE!r}).to(tl.int64)
    s = tl.sum(q, axis=1).to(tl.float32) * {PSUM_UNSCALE!r}
    bad = tl.max((~ok).to(tl.int32), axis=1)
    return tl.where(bad > 0, float("nan"), s)
""".strip("\n")


def generate(k: Kernel, opts: Dict) -> Tuple[str, object]:
    """Source of a Python module with the Triton kernel(s) for canonical kernel k, and its plan."""
    p = plan(k)
    head = HEADER
    if any(r.op == "bsum" for r in k.reduces()):
        if p.kind != "tile":
            raise Unschedulable(f"binned order free sums run in the row reduction shapes only, not {p.kind}")
        head += _bsum_source() + "\n"
    if opts.get("math") == "round_once":
        from . import roundonce
        names = set(roundonce.used(k))
        if p.kind == "attention":
            # the online softmax's exp (and log for a log sum exp output), plus the exact row sum
            names |= {"exp"} | ({"log"} if getattr(p, "lse", None) is not None else set())
        # read by prepare(): these modules launch with enable_fp_fusion=False, so no a*b+c of the
        # float64 evaluation (or of the float32 kernel around it) is contracted into one rounding
        head += "TS_FP_FUSION = False\n\n\n" + roundonce.triton_source(sorted(names), hip="amd_arch" in opts) + "\n\n"
        head += HALF_SOURCE + "\n\n\n"
        if p.kind == "attention":
            head += PSUM_SOURCE + "\n\n\n"
            p.round_once = True
    elif p.kind == "attention" and opts.get("policy_invariant"):
        # policy invariant attention (truestar.onpolicy) adds each key block's weights by the order
        # free _ts_psum too (gen_attention, osum)
        head += PSUM_SOURCE + "\n\n\n"
    if p.kind == "attention" and opts.get("deterministic") and opts.get("math") != "round_once" \
            and _sched(opts, "spelled_fma"):
        head += "TS_FP_FUSION = False   # read by prepare(): every fused multiply add is spelled out\n\n\n"
    if opts.get("portable_tc") and p.kind in ("contraction", "conv", "attention"):
        from . import tcexact
        head += tcexact.triton_source(hip="amd_arch" in opts, amd_arch=opts.get("amd_arch")) + "\n\n"
        p.portable = True
        p.deterministic = True
    if p.kind == "attention" and opts.get("f32_x3"):
        head += X3_SOURCE + "\n\n\n"
    if p.kind == "attention" and opts.get("f32_x3"):
        p.x3 = True       # the launch blocks of split products (_attention_blocks)
    if p.kind == "tile":
        ht_sites = half_table_sites(k, opts)
        if ht_sites:
            head += half_table_source(k, opts, ht_sites)
        src = gen_tile(k, p, opts, looped=False)
        if p.reduces:
            src += "\n\n\n" + gen_tile(k, p, opts, looped=True)
    elif p.kind == "contraction":
        p.tf32 = bool(opts.get("allow_tf32"))
        # Every contraction, in the default mode too, takes the deterministic K walk (2026-11-29,
        # launchpath, project rule): BK and KTAIL from the operand class and the weight shape
        # (frozen_walk), a split K only along the K chunks of det_k_chunk, the row count choosing the
        # tile alone. So a row's bits never follow the batch it is in, by rule: before, the default
        # heuristic took BK 32 at 3 rows and BK 16 at 64 and split K by the row count
        # (tests/test_batch_invariance.py).
        p.deterministic = True
        p.det_mode = bool(opts.get("deterministic"))   # the caller asked for deterministic mode
        p.f64 = any(o.dtype == "float64" for o in k.outputs)
        p.kchunk = 0 if p.f64 else det_k_chunk(p)
        # the fused split K merge: CUDA only (gpu scope tickets and .cg loads), not on AMD targets
        p.fuse_splitk = "amd_arch" not in opts
        src = gen_contraction(k, p, opts)
    elif p.kind == "conv":
        p.tf32 = bool(opts.get("allow_tf32"))
        src = triton_conv.gen_conv(k, p, opts)
    elif p.kind == "window":
        src = triton_conv.gen_window(k, p, opts)
    else:
        p.deterministic = bool(opts.get("deterministic"))
        p.policy_invariant = bool(opts.get("policy_invariant"))
        # the fused split KV merge: CUDA only (gpu scope tickets and .cg loads), not on AMD targets
        p.fuse_combine = "amd_arch" not in opts
        src = gen_attention(k, p, opts)
    if opts.get("idx64"):    # tensors past 2**31 elements: 64 bit offsets, same program (widen)
        src = widen(src)
        p.wide = True
    if opts.get("pdl"):
        head += PDL_HEADER
        src = with_grid_wait(src)
    if "_ts_f8e4m3(" in src:
        head += F8_SOURCE
    return head + src + "\n", p


# Programmatic dependent launch (sm_90 and newer, kernel/compiler.py pdl_enabled). Every kernel of
# the module executes griddepcontrol.wait as its first statement, before any load or store, and is
# launched with the launch_pdl attribute (_no_fusion reads TS_PDL), so the GPU may start it while the
# kernel before it in the stream drains: the wait returns once that kernel has completed and its
# memory is visible. Nothing a kernel computes moves before the wait, so the bits are those of a
# plain launch; only the launch latency and the predecessor's tail overlap. The wait and the
# attribute come from one module flag, so a kernel is never launched early without waiting.
PDL_HEADER = "from triton.language.extra.cuda import gdc_wait as ts_gdc_wait\nTS_PDL = True\n\n\n"

_KERNEL_DEF = re.compile(r"^(def kern\w*\(.*\):)$", re.M)


def with_grid_wait(src: str) -> str:
    """src with the grid dependency wait as the first statement of every kernel function."""
    out, n = _KERNEL_DEF.subn(lambda m: m.group(1) + "\n    ts_gdc_wait()", src)
    if not n:
        raise Unschedulable("internal: no kernel function to give the grid dependency wait")
    return out


# Tensors past 2**31 elements. Triton types an integer argument
# int32 when its value fits, and the program index and tl.arange are int32, so an element offset
# (index times stride, summed over the dims) wraps once it passes 2**31 - 1: a row sum over a
# (65537, 32768) half tensor read row 65536 at offset -2**31. A launch whose tensors reach that far
# runs the wide form of the same program instead (opts "idx64"): every index source (program
# index, tl.arange, an unrolled term's index) is widened to int64, so every index and every offset
# (index times stride, the stride promoted) is computed in int64. The strides keep Triton's own
# typing and specialization: typing them int64 (a first version) dropped Triton's stride == 1
# specialization, so the loads lost their vector width, the row layout changed, and a row sum's
# tl.sum tree with it (other bits, measured on the PC 2026-12-01). The arithmetic on values, the
# tiles, the K walk and the order of every sum are those of the narrow program, so the wide form
# gives the same bits (tests/test_wide_index.py checks each loop shape); only the address
# arithmetic is 64 bit. Launches below the limit keep the narrow program unchanged.
WIDE_ELEMS = (1 << 31) - (1 << 24)   # an index may run a block past its size before its mask
_WIDE_INDEX = (
    (re.compile(r"tl\.program_id\((\d)\)"), r"tl.program_id(\1).to(tl.int64)"),
    (re.compile(r"tl\.arange\((\w+), (\w+)\)"), r"tl.arange(\1, \2).to(tl.int64)"),
    (re.compile(r"tl\.full\(\(1, 1\), (\d+), tl\.int32\)"), r"tl.full((1, 1), \1, tl.int64)"),
)


def extent(shape, strides) -> int:
    """Elements from a tensor's first addressed element to its last, plus one (0 when empty)."""
    shape = tuple(int(s) for s in shape)
    if any(s == 0 for s in shape):
        return 0
    return 1 + sum((s - 1) * abs(int(st)) for s, st in zip(shape, strides))


def needs_wide(extents) -> bool:
    """True when a launch over tensors of these extents (``extent``) needs 64 bit offsets."""
    return any(e >= WIDE_ELEMS for e in extents)


def widen(src: str) -> str:
    """The wide form of a generated kernel source (see WIDE_ELEMS): every index source widened to
    int64 (program indices, tl.arange, the index of an unrolled term)."""
    if not _KERNEL_DEF.search(src):
        raise Unschedulable("internal: no kernel function to widen")
    for pat, rep in _WIDE_INDEX:
        src = pat.sub(rep, src)
    return src


TILE_SINGLE_MAX = 4096

# A launch config is a flat dict of ints and bools. Its keys depend on the loop shape only:
#   tile pointwise   BR BC num_warps
#   tile reduction   BR num_warps            (single pass; BC is the padded row length)
#   tile looped      BC num_warps            (rows longer than TILE_SINGLE_MAX)
#   contraction      BM BN BK GROUP num_warps num_stages KTAIL SPLIT_K
#   attention        BM BN num_warps num_stages LPT SPLIT
# default_config gives the fixed heuristic used when tuning is off; candidates gives the small
# search space the autotuner times (default first); check_config validates a config read back
# from the disk cache.


def _sz(s, env):
    return s if isinstance(s, int) else env[s.name]


def _prod(axes, env) -> int:
    n = 1
    for a in axes:
        n *= _sz(a.size, env)
    return n


def _msize(p, env) -> int:
    """Rows of a contraction launch: M times the folded batch axes."""
    return _prod(tuple(getattr(p, "fold", ())) + (p.m,), env)


def _sym_rows(p) -> bool:
    """True when a tile kernel's row count is symbolic. BR is a compile time constant of the Triton
    kernel, so it must then not follow the row count, or every new batch size would compile a new
    Triton variant of the same Truestar kernel."""
    return any(not isinstance(a.size, int) for a in p.rows)


def batch_symbols(p) -> List[str]:
    """Names of the symbolic sizes that only repeat the kernel's work (tile rows, batch axes of a
    contraction or an attention). A launch config must not depend on them: the autotuner keys its
    result without them, so one tuned config, and one Triton variant, serves every batch size."""
    if p.kind in triton_conv.KEYS:
        return triton_conv.batch_symbols(p)
    axes = p.rows if p.kind == "tile" else p.batch
    return sorted({a.size.name for a in axes if not isinstance(a.size, int)})


def coarse_symbols(p) -> List[str]:
    """Symbolic sizes the tuning key buckets by powers of four instead of two: the row count of a
    contraction (batch times tokens in a linear layer), where tile choices change slowly."""
    if p.kind == "contraction":
        return sorted({a.size.name for a in tuple(p.fold) + (p.m,) if not isinstance(a.size, int)})
    return []


# A launch too small to tune may reuse a config its kernel already compiled when the model below
# puts it at most this much slower than the default: such a launch takes microseconds, while a new
# Triton variant takes 0.3 to 0.6 s to compile.
REUSE_SLACK = 1.5
# Only below this many multiply adds (tens of microseconds): a larger launch runs often enough to
# repay its own variant's compile (on the transformer layer at batch 64, reusing batch 1 and 7
# configs cost 8% of the step).
REUSE_MAX_WORK = 1 << 28


def estimate(p, env: Dict[str, int], cfg: Dict, sms: int) -> float:
    """Relative cost of a contraction launch config, for choosing among configs already compiled:
    waves of programs times the time of one program, which is its multiply adds times a load
    overhead that grows as the tile gets thinner (operand loads per output are 1/BM + 1/BN)."""
    M, N, K = _msize(p, env), _sz(p.n.size, env), _sz(p.k.size, env)
    split = cfg.get("SPLIT_K", 1)
    progs = _programs(M, N, cfg["BM"], cfg["BN"]) * _prod(p.batch, env) * split
    chunk = -(-(-(-K // split)) // cfg["BK"]) * cfg["BK"]
    per_program = cfg["BM"] * cfg["BN"] * chunk * (1 + 32 / cfg["BM"] + 32 / cfg["BN"])
    return -(-progs // max(1, sms)) * per_program


def config_kind(p, env: Dict[str, int]) -> str:
    """The tuning family of a plan: ``tile_pointwise``, ``tile_single`` (reduction fits one block),
    ``tile_looped``, or the plan's own kind.

    Args:
        p: the plan.
        env: the symbolic sizes.

    Returns:
        The family name.
    """
    if p.kind == "tile":
        if not p.reduces:
            return "tile_pointwise"
        return "tile_single" if _sz(p.rsize, env) <= TILE_SINGLE_MAX else "tile_looped"
    return p.kind


_KEYS = {
    "tile_pointwise": ("BR", "BC", "num_warps"),
    "tile_single": ("BR", "num_warps"),
    "tile_looped": ("BC", "num_warps"),
    "contraction": ("BM", "BN", "BK", "GROUP", "num_warps", "num_stages", "KTAIL", "SPLIT_K"),
    "attention": ("BM", "BN", "num_warps", "num_stages", "LPT", "SPLIT", "KV_CHUNK"),
}
_BOOL_KEYS = ("LPT", "SPLIT", "KTAIL")


def _att_dims(p, env):
    bd = max(16, _pow2(_sz(p.d.size, env)))
    bcs = [max(16, _pow2(_sz(t.c.size, env))) for t in p.terms]
    if bd > 256 or max(bcs) > 256:
        raise Unschedulable("attention head dims above 256 are not supported")
    return bd, bcs


def _cfg(bm, bn, bk, warps, stages, ktail=True, split=1):
    return dict(BM=bm, BN=bn, BK=bk, GROUP=8, num_warps=warps, num_stages=stages, KTAIL=ktail,
                SPLIT_K=split)


def _programs(M, N, bm, bn) -> int:
    return -(-M // bm) * -(-N // bn)


def _contraction_class(p) -> str:
    """'half' (float16 or bfloat16 tensor cores), 'tf32' (float32 on TF32 tensor cores, only when
    the kernel was compiled with allow_tf32) or 'ieee' (strict float32, FMA units)."""
    if _dot_dtype(p.a, p.b) != "float32":
        return "half"
    return "tf32" if getattr(p, "tf32", False) else "ieee"


_ESIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8, "uint8": 1, "int32": 4}

# The launch defaults were measured on an RTX 5070 Ti: 70 SMs, 101376 bytes of shared memory per
# program (opt in), 16 GB. Thresholds that count programs are written for those 70 SMs and scaled
# by the SM count of the GPU the kernel runs on (see `_waves`), so a 70 SM GPU gets exactly the
# measured configs and a smaller or larger one gets the same fill of its SMs.
REF_SMS = 70
REF_SMEM = 101376
REF_MEMORY = 16 * 1024 ** 3
SMEM_RESERVE = 3 * 1024  # bytes kept free for the epilogue and Triton's own scratch
_LIMITS: Dict[int, Tuple[int, int, int]] = {}
# Limits of a GPU that is not attached (an AMD target compiled ahead of time, kernel/rocm.py):
# while set, device_limits returns them instead of asking torch. Per thread and per task.
_TARGET_LIMITS = contextvars.ContextVar("truestar_target_limits", default=None)
# Whether that target is an NVIDIA GPU (target_limits(nvidia=True)): the torch free runtime plans for
# the attached NVIDIA GPU inside target_limits and must pick the tiles the torch path picks there
# AMD ahead of time targets keep the default False.
_TARGET_NVIDIA = contextvars.ContextVar("truestar_target_nvidia", default=False)
# The target's compute capability, (major, minor), when the caller names it (target_limits(cc=)): the
# torch free runtime passes its device's, so a T4 plans the sm_75 attention blocks the torch path plans
# there; None when not named (AMD targets, NVIDIA ahead of time builds of sm_80 and up).
_TARGET_CC = contextvars.ContextVar("truestar_target_cc", default=None)


@contextlib.contextmanager
def target_limits(sms: int, smem: int, memory: int, nvidia: bool = False, cc=None):
    """Plan launches (defaults, candidates, shared memory budget, split K workspace) for a GPU with
    ``sms`` SMs or CUs, ``smem`` bytes of shared memory (LDS) per program and ``memory`` bytes,
    instead of the attached one. ``nvidia``: the target is an NVIDIA GPU (its float32 attention
    tiles, _nvidia_target); False for the AMD targets compiled ahead of time. ``cc``: the target's
    compute capability (major, minor), read by the sm_75 attention rule (_sm75)."""
    tok = _TARGET_LIMITS.set((int(sms), int(smem), int(memory)))
    vtok = _TARGET_NVIDIA.set(bool(nvidia))
    ctok = _TARGET_CC.set(tuple(int(x) for x in cc) if cc is not None else None)
    try:
        yield
    finally:
        _TARGET_CC.reset(ctok)
        _TARGET_NVIDIA.reset(vtok)
        _TARGET_LIMITS.reset(tok)


def device_limits() -> Tuple[int, int, int]:
    """(SMs, shared memory per program in bytes, total memory in bytes) of the current CUDA device,
    read once per device from torch.cuda.get_device_properties. Without CUDA (the CPU side of the
    tests, plan inspection) the reference GPU's values, so defaults do not depend on the machine
    that only builds a plan. Inside ``target_limits`` the target's values. On a ROCm build of torch
    the device is an AMD GPU and the SM count is its CU count."""
    over = _TARGET_LIMITS.get()
    if over is not None:
        return over
    import torch
    try:     # CUDA_VISIBLE_DEVICES="" can leave is_available() True with no device to ask
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return REF_SMS, REF_SMEM, REF_MEMORY
        dev = torch.cuda.current_device()
    except (RuntimeError, AssertionError):
        return REF_SMS, REF_SMEM, REF_MEMORY
    lim = _LIMITS.get(dev)
    if lim is None:
        pr = torch.cuda.get_device_properties(dev)
        smem = getattr(pr, "shared_memory_per_block_optin", 0) or getattr(pr, "shared_memory_per_block", 0)
        lim = (int(pr.multi_processor_count), int(smem) or REF_SMEM, int(pr.total_memory))
        _LIMITS[dev] = lim
    return lim


def _waves(programs: int, sms: Optional[int] = None) -> int:
    """A program count measured on the 70 SM reference GPU, scaled to this GPU's SMs."""
    if sms is None:
        sms = device_limits()[0]
    if sms == REF_SMS:
        return programs
    return max(1, round(programs * sms / REF_SMS))


def smem_budget() -> int:
    """Shared memory a contraction's pipelined operand loads may use: what the device allows per
    program minus SMEM_RESERVE (96 KiB on sm_120, as measured; less on GPUs with less)."""
    return device_limits()[1] - SMEM_RESERVE


SMEM_BUDGET = REF_SMEM - SMEM_RESERVE  # the reference GPU's budget (smem_budget() is what is used)


def _pre_loads(p) -> set:
    """Loads under the row statistics of a contraction: read before the K loop, never pipelined."""
    return {n for r in getattr(p, "pre", ()) for n in ir.walk(r.body) if isinstance(n, Load)}


def _rights(p) -> List[Expr]:
    """The right factors of a contraction plan: its own and its twins'."""
    return [p.b] + [b for _, b in getattr(p, "twins", ())]


def _stage_bytes(p, c: Dict) -> int:
    """Shared memory bytes of one pipeline stage of a contraction's operand loads: each distinct
    load of the left factor (outside the row statistics) as a BM x BK block, each load of a right
    factor as a BK x BN block."""
    def loads(e):
        return {n for n in ir.walk(e) if isinstance(n, Load)}
    a = sum(_ESIZE.get(n.buffer.dtype, 4) for n in loads(p.a) - _pre_loads(p)) * c["BM"] * c["BK"]
    b = sum(_ESIZE.get(n.buffer.dtype, 4) for r in _rights(p) for n in loads(r)) * c["BK"] * c["BN"]
    return a + b


def _fit_shared(p, cfg: Dict) -> Dict:
    """cfg with fewer stages (then a shorter BK) when the pipelined operand loads would not fit
    in shared memory. Each distinct load in a prologue is buffered per stage, so an operand built
    from several buffers (a softmax backward, for example) needs several times the plain size."""
    def need(c):
        return _stage_bytes(p, c) * c["num_stages"]

    c = dict(cfg)
    budget = smem_budget()
    while need(c) > budget and c["num_stages"] > 2:
        c["num_stages"] -= 1
    while need(c) > budget and c["BK"] > 16:
        c["BK"] //= 2
    return c


def _contraction_default(p, env: Dict[str, int]) -> Dict:
    if portable_ieee(p):
        return portable_ieee_config(p, env)
    return _contraction_default_walk(p, env)


def _contraction_default_walk(p, env: Dict[str, int]) -> Dict:
    c = _bucket_config(p, env)
    if c is not None:
        return c
    return _fit_shared(p, _contraction_heuristic(p, env))


def portable_ieee(p) -> bool:
    """True for a strict float32 or a half precision contraction of the same bits mode (portable
    tensor cores): float32 dot products run on the FMA units (input_precision ieee), half precision
    ones as exact integer blocks (kernel/tcexact.py). TF32 exact blocks keep their tile."""
    return (bool(getattr(p, "portable", False)) and p.kind == "contraction"
            and _contraction_class(p) in ("ieee", "half"))


def portable_ieee_config(p, env: Dict[str, int]) -> Dict:
    """Default launch config of a strict float32 same bits contraction: the K walk of the same bits
    mode (its own default: BK tcexact.PORTABLE_BK, KTAIL, no split K, its K chunks) with the output
    tile of deterministic mode (BM, BN, warps, stages of the same plan compiled deterministic).

    The bits are those of the K walk alone, by construction: a strict float32 tl.dot is lowered to
    one fused multiply add chain per output element in K order, starting from the accumulator it is
    given, and a half precision exact block sums each K block's products as integers, exactly, then
    rounds per output in a fixed order (docs/PORTABLE_TC.md); so the tile only chooses which outputs a
    program owns (ORDER_FREE["contraction"], the
    rule deterministic mode tunes by). Only ORDER_FREE keys are taken from deterministic mode, and
    the order key is checked equal to the same bits mode's own default here. Before (2026-12-03) the
    same bits mode ran the 128 x 64 heuristic tile: 64 programs for the 2048 x 256 linears of the
    day one transformer; deterministic mode's 16 x 64 tile gives those linears more programs with the
    same output bits (its speed is not quoted until the clean bench pass measures it)."""
    import copy
    own = portable_pin(p, _contraction_default_walk(p, env))
    q = copy.copy(p)
    q.portable = False
    det = _contraction_default_walk(q, env)
    c = _fit_walk(p, dict(own, **{k: det[k] for k in ORDER_FREE["contraction"] if k in det}))
    if order_key(p, env, c) != order_key(p, env, own):   # never: only ORDER_FREE keys moved
        raise AssertionError(f"same bits float32 tile changed the K walk: {own} -> {c}")
    return c


# ---- deterministic contractions: a frozen K walk and a tile table per row bucket (2026-11-28)
#
# The K walk of a contraction is everything that decides in which order one output element adds
# its K products: BK, KTAIL and the deterministic K chunks (det_k_chunk). In deterministic mode it
# is a constant of the operand class (and of the weight shape through K_WALK_SHAPES), never of the
# row count, the SM count or a timing: the same weight then walks K the same way at batch 1 and at
# batch 32, so a row's bits cannot follow the batch even on a chip or compiler where BK changes the
# rounding (reported on an L4 for folded rows and on Triton 3.7.1 for BK 64 against 32). What may
# follow the row count is the tile: BM, BN, warps, stages and the programs along the K chunks.
M_BUCKETS = (1, 4, 8, 16, 32, 64)     # upper ends of the row buckets 1, 2-4, 5-8, 9-16, 17-32, 33-64
FROZEN_BK = {"ieee": 64, "half": 128, "tf32": 64}
# (class, N, K) of a weight -> BK, for a shape whose walk was measured better with another block.
# Changing an entry changes that shape's bits on chips where BK matters, for every row count alike.
K_WALK_SHAPES: Dict[Tuple[str, int, int], int] = {}
# Per class and bucket: (BM, widest BN, narrowest BN, warps or None, stages). BN is the widest
# power of two in the range that still gives BUCKET_WAVES waves of programs (a wave is 64 programs
# on the 70 SM reference, scaled by `_waves`); None warps means one warp per 1024 outputs of a tile
# (1 to 4). A bucket without a row (up to 16 rows, unless the table file names one) keeps the tile
# the rules above measured for it (one 16 row tile, the minimum of tl.dot: the batch 1 decode
# tiles), on the frozen walk. Above 16 rows BM covers the whole bucket, so a weight is read once
# per call and not once per 16 rows, and BN narrows until the SMs are filled: on an L4 a 64 x 16
# tile with one warp (128 programs, two waves) took 64 x 2048 x 2048 from 183 to 129 us and beat
# every wider tile (`_mid_sm_ieee`). The 17-32 and 33-64 rows are set by that rule and not yet
# timed as a table; scripts/sweep_bucket_tiles.py times a grid per bucket and keeps only tiles
# whose output is bitwise equal to the batch 1 row.
# Strict float32 up to 16 rows (2026-11-28, RTX 5070 Ti, the replayed graph of the truestar serve
# step, bench preset, scripts/profile_b32_step.py): the same narrowing of BN, one warp, took the
# step from 756 to 566 us at 1 row and from 769 to 575 us at 8 rows against the 16 x 64 tile with
# two warps (two warps on the narrow tile: 583 and 593 us). A kernel of a small model ends when its
# slowest program ends, so more and smaller programs win until the SMs are full. Half precision and
# TF32 keep their measured small tiles until they are timed the same way.
BUCKET_WAVES = 2
BUCKET_TILES: Dict[str, Dict[int, Tuple]] = {
    "ieee": {1: (16, 64, 16, None, 3), 4: (16, 64, 16, None, 3), 8: (16, 64, 16, None, 3),
             16: (16, 64, 16, None, 3), 32: (32, 64, 16, None, 3), 64: (64, 64, 16, None, 3)},
    "half": {32: (32, 64, 32, 4, 3), 64: (64, 64, 32, 4, 3)},
    "tf32": {32: (32, 64, 32, 4, 3), 64: (64, 64, 32, 4, 3)},
}
_BUCKET_FILE: Dict[str, object] = {}
# Folded rows (batch axes folded into M: the linears of a serving step and of most transformers) do
# not take the bucket tiles. Other tiles changed their bits on an L4 (sm_89), and no bitwise evidence
# for moving them exists there yet, so a deterministic folded contraction has ONE tile per operand
# class, (BM, BN, warps, stages), at every row count, with no split K (the split count follows the
# rows). The 16 row tile is the one that serves a single row as well. It is conservative: many rows
# pay for it (not timed). TRUESTAR_BUCKET_TILES does not reach it.
FOLDED_TILE: Dict[str, Tuple] = {"ieee": (16, 64, 2, 3), "half": (16, 64, 4, 3), "tf32": (16, 32, 4, 3)}
# FOLDED_TILE stays the default and the reference, but a folded contraction with at least
# FOLDED_TUNE_WORK multiply adds may move to a wider tile on its frozen K walk when one is faster
# here and gives the reference tile's bits on seeded check operands of the call's shapes: the deterministic tuner times the
# CONTRACTION_GRID tiles on the default's walk and keeps its choice only if its output equals the
# default's bit for bit (kernel/compiler.py, the order check), else the default stays. So a GPU on
# which a tile changes the bits (the L4 of K-01) keeps FOLDED_TILE, and every chosen tile gives
# every row the reference tile's bits, so batch invariance holds. Measured 2026-11-30 on the RTX
# 5070 Ti: the 16 x 64 tile ran the bf16 linears of the training benchmark at 33 to 41 TFLOPS (the
# encoder layer's 8192 x 512 by 2048 forward 514 us against 212 us for torch.compile's template).
# TRUESTAR_FOLDED_TUNE=0 restores the one tile.
FOLDED_TUNE_WORK = 1 << 28


_DRIVER: List[int] = []


def driver_version() -> int:
    """The CUDA driver version (cuDriverGetVersion), 0 when none can be read."""
    if not _DRIVER:
        v = 0
        try:
            import ctypes
            import sys
            lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            out = ctypes.c_int()
            if lib.cuDriverGetVersion(ctypes.byref(out)) == 0:
                v = out.value
        except OSError:
            pass
        _DRIVER.append(v)
    return _DRIVER[0]


def folded_tune() -> bool:
    """TRUESTAR_FOLDED_TUNE (default on): folded contractions tune their tile, checked bitwise."""
    return os.environ.get("TRUESTAR_FOLDED_TUNE", "1") not in ("0", "off", "")


def m_bucket(M: int) -> Optional[int]:
    """Upper end of the row bucket of M rows (1, 4, 8, 16, 32 or 64), or None above 64 rows."""
    for b in M_BUCKETS:
        if M <= b:
            return b
    return None


def bucket_tiles() -> Dict[str, Dict[int, Tuple]]:
    """BUCKET_TILES, with the rows of the JSON file named by TRUESTAR_BUCKET_TILES laid over it
    ({"ieee": {"32": [BM, BN widest, BN narrowest, warps or null, stages]}}). The file is how a
    measured table reaches a run without a code change; it cannot name BK, KTAIL or a K chunk, so
    it cannot change a bit. A row that is not five valid entries is refused by name."""
    path = os.environ.get("TRUESTAR_BUCKET_TILES")
    if not path:
        return BUCKET_TILES
    if _BUCKET_FILE.get("path") != path:
        import json
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        table = {cls: dict(rows) for cls, rows in BUCKET_TILES.items()}
        for cls, rows in raw.items():
            if cls not in table:
                raise ValueError(f"[TS2212] TRUESTAR_BUCKET_TILES: unknown operand class {cls!r}")
            for b, row in rows.items():
                why = _bucket_row_error(int(b), row)
                if why:
                    raise ValueError(f"[TS2212] TRUESTAR_BUCKET_TILES: {cls} bucket {b}: {why}")
                table[cls][int(b)] = tuple(row)
        _BUCKET_FILE.update(path=path, table=table)
    return _BUCKET_FILE["table"]


def _bucket_row_error(b: int, row) -> Optional[str]:
    if b not in M_BUCKETS:
        return f"not a row bucket {M_BUCKETS}"
    if not isinstance(row, (list, tuple)) or len(row) != 5:
        return "needs [BM, widest BN, narrowest BN, warps or null, stages]"
    bm, bn_hi, bn_lo, warps, stages = row
    if not all(_is_pow2(v) and 16 <= v <= 256 for v in (bm, bn_hi, bn_lo)) or bn_lo > bn_hi:
        return "BM and BN must be powers of two from 16 to 256, narrowest BN at most the widest"
    if warps is not None and (not _is_pow2(warps) or warps > 16):
        return "warps must be null or a power of two up to 16"
    if not (isinstance(stages, int) and not isinstance(stages, bool) and 1 <= stages <= 8):
        return "stages must be an int from 1 to 8"
    return None


def frozen_walk(p, env: Dict[str, int]) -> Dict:
    """The K walk of a deterministic contraction: {'BK', 'KTAIL'}, a function of the operand class
    and, through K_WALK_SHAPES, of the weight shape (N, K). Never of the rows or the device."""
    cls = _contraction_class(p)
    N, K = p.n.size, p.k.size
    bk = FROZEN_BK[cls]
    if isinstance(N, int) and isinstance(K, int):
        bk = K_WALK_SHAPES.get((cls, N, K), bk)
    return dict(BK=bk, KTAIL=True)


def _sym_contraction_rows(p) -> bool:
    return any(not isinstance(a.size, int) for a in tuple(getattr(p, "fold", ())) + (p.m,))


# Above 64 rows the measured tiles keep their own K block (16 under 128 row strict float32 tiles,
# 64 under 64 x 64 half precision ones), with one exception: folded rows, such as the [rows, 1, K]
# products of the serve step. That step carries decode rows and prefill chunk rows of many
# requests, up to 512, through one kernel, so a decode row would walk K by BK 64 in a step of 8
# rows and by BK 16 in a step of 128 (review H3, 2026-11-28). Batch invariance is a product
# promise, so folded rows take the frozen walk and one tile at every row count (FOLDED_TILE). True puts every other
# kernel with a symbolic row count on the frozen walk as well; it is off until BK 64 is timed
# against their measured tiles (tests/test_sm_aware.py pins those).
FROZEN_ABOVE_BUCKETS = True
# Deterministic contractions take the frozen K walk; False restores the tiles of before 2026-11-28
# (other bits; a measurement hook, keyed in the program record as frozen_walk)
FROZEN_WALK = True


def frozen_walk_applies(p, env: Dict[str, int]) -> bool:
    """True when this launch of a deterministic contraction takes the frozen K walk: up to 64
    rows (the row buckets), every row count of folded rows (FOLDED_TILE), and with
    FROZEN_ABOVE_BUCKETS every row count of a kernel whose row
    count is symbolic, since one compiled kernel then meets many row counts. A kernel with a
    constant row count above 64 only ever runs that count and keeps the tiles measured for it."""
    if p.kind != "contraction" or not getattr(p, "deterministic", False) or getattr(p, "portable", False):
        return False
    if not FROZEN_WALK:   # the tiles of before 2026-11-28, to time against
        return False
    if getattr(p, "fold", False):       # folded rows: one config at every row count (FOLDED_TILE)
        return True
    return m_bucket(_msize(p, env)) is not None or (FROZEN_ABOVE_BUCKETS and _sym_contraction_rows(p))


def _fit_walk(p, cfg: Dict) -> Dict:
    """cfg made to fit shared memory without touching the K walk: fewer stages, then a narrower
    BN, then fewer rows per tile (`_fit_shared` would shorten BK)."""
    def need(c):
        return _stage_bytes(p, c) * c["num_stages"]

    c = dict(cfg)
    budget = smem_budget()
    while need(c) > budget and c["num_stages"] > 2:
        c["num_stages"] -= 1
    while need(c) > budget and max(c["BM"], c["BN"]) > 16:
        key = "BN" if c["BN"] >= c["BM"] else "BM"
        c[key] //= 2
    return c


def _bucket_config(p, env: Dict[str, int]) -> Optional[Dict]:
    """Default launch config of a deterministic contraction under the frozen K walk, or None when
    it does not apply (`frozen_walk_applies`)."""
    if not frozen_walk_applies(p, env):
        return None
    walk = frozen_walk(p, env)
    if getattr(p, "fold", False):   # one tile whatever the rows (FOLDED_TILE)
        bm, bn, warps, stages = FOLDED_TILE[_contraction_class(p)]
        split = _decode_split(p, env, bm, bn)
        dec = _decode_tile(p, env)
        if dec is not None:
            bm, bn, warps, stages, split = dec
        return _fit_walk(p, dict(_cfg(bm, bn, walk["BK"], warps, stages, ktail=walk["KTAIL"], split=split)))
    M = _msize(p, env)
    b = m_bucket(M)
    if b is None:   # above the buckets: the measured tile of this row count, on the frozen walk
        return _fit_walk(p, dict(_contraction_heuristic(p, env), **walk))
    cls = _contraction_class(p)
    small = _small_m_config(p, env, M, walk)
    if small is not None:
        return small
    row = bucket_tiles()[cls].get(b)
    if row is None:   # the measured tile of this row count (and its K chunk programs), frozen walk
        c = dict(_contraction_heuristic(p, env), **walk)
        if cls == "half":
            c["SPLIT_K"] = _decode_split(p, env, c["BM"], c["BN"])
        return _fit_walk(p, c)
    bm, bn_hi, bn_lo, warps, stages = row
    N, nb = _sz(p.n.size, env), _prod(p.batch, env)
    target = BUCKET_WAVES * _waves(64)
    bn = bn_hi
    while bn > bn_lo and _programs(M, N, bm, bn) * nb < target:
        bn //= 2
    # a narrow N cannot fill the SMs with whole bucket tiles: shorter tiles (the weight is small)
    while bm > 16 and _programs(M, N, bm, bn) * nb < target // 2:
        bm //= 2
    if warps is None:
        warps = max(1, min(4, bm * bn // 1024))
        if cls == "ieee" and _sz(p.k.size, env) > 4096 and warps == 1:
            warps = 2      # `_mid_sm_ieee`: two warps from K 8192 on thin tiles
    # the programs along deterministic K chunks (a launch choice with the same bits, det_k_chunk)
    split = _split_k(p, env, bm, bn, 64) if cls == "ieee" else _decode_split(p, env, bm, bn)
    return _fit_walk(p, dict(_cfg(bm, bn, walk["BK"], warps, stages, ktail=walk["KTAIL"], split=split)))


# Half precision decode rows (up to DECODE_SPLIT_ROWS, one 16 row tile): the weight is the whole cost
# and the tiles alone give few programs (a 2048 column weight at BN 64: 32 programs on 70 SMs), so the
# programs also run along the deterministic K chunks (det_k_chunk), one or more chunks each, until
# DECODE_SPLIT_PER_SM programs per SM run. Every split gives the same bits (the chunks and their order
# follow K alone), so the split may follow the rows and the SM count.
DECODE_SPLIT_ROWS = 16
DECODE_SPLIT_PER_SM = 2


# Folded half precision decode rows (up to DECODE_SPLIT_ROWS) take a narrower tile than FOLDED_TILE:
# 16 x 16 with two warps and three stages, one program per tile once the tiles alone give
# DECODE_TILE_FILL programs per SM, else the K chunk split of `_decode_split`. BN, warps, stages and
# the K chunk programs are order free (the K walk and the chunks follow K alone), so the bits are
# FOLDED_TILE's. Measured 2026-12-09 on an L40S (142 SMs, clocks 1500 MHz, scripts/bench_decode_gap.py
# decode block, graphed, bf16): batch 8 at 4096 keys 271.5 to 261.4 us, batch 1 at 16384 keys
# 220.9 to 214.8 us; every block output equal bit for bit to FOLDED_TILE's. DECODE_TILE None
# restores FOLDED_TILE (to time against).
DECODE_TILE = (16, 16, 2, 3)      # BM, BN, warps, stages
# DECODE_TILE_FILL 1.0 (was 0.5, 2026-12-16, L40S 1500 MHz, S4 B8 with the weight read ahead
# (compiler/weight_warm.py) and the grouped query fold): a product of 71 to 141 tiles now also
# splits along its K chunks; gptfast B8 step 1.621 to 1.611 ms, gen128 B8 197.2 to 196.0 ms, the
# same tokens (the split is a launch choice with the same bits).
DECODE_TILE_FILL = 1.0


def _decode_tile(p, env: Dict[str, int]) -> Optional[Tuple]:
    """(BM, BN, warps, stages, split) of a folded half precision decode row contraction, or None."""
    if DECODE_TILE is None or not getattr(p, "fold", False) or _contraction_class(p) != "half" \
            or not getattr(p, "kchunk", 0):
        return None
    M = _msize(p, env)
    if M > DECODE_SPLIT_ROWS:
        return None
    bm, bn, warps, stages = DECODE_TILE
    tiles = _programs(M, _sz(p.n.size, env), bm, bn) * _prod(p.batch, env)
    split = 1 if tiles >= DECODE_TILE_FILL * device_limits()[0] else _decode_split(p, env, bm, bn)
    return bm, bn, warps, stages, split


def _decode_split(p, env: Dict[str, int], bm: int, bn: int) -> int:
    """Programs along the K chunks of a half precision decode row contraction, or 1."""
    if _contraction_class(p) != "half" or not getattr(p, "kchunk", 0):
        return 1
    M = _msize(p, env)
    if M > DECODE_SPLIT_ROWS:
        return 1
    nch = -(-_sz(p.k.size, env) // p.kchunk)
    tiles = _programs(M, _sz(p.n.size, env), bm, bn) * _prod(p.batch, env)
    target = DECODE_SPLIT_PER_SM * device_limits()[0]
    split = 1
    while split * 2 <= nch and split < MAX_SPLIT_K and tiles * split < target:
        split *= 2
    slots = nch * (1 + len(getattr(p, "twins", ()))) * workspace_elems(p, env)
    if split > 1 and (slots >= 1 << 31 or slots * 4 > device_limits()[2] // WORKSPACE_SHARE):
        return 1
    return split


# Strict float32 rows up to SMALL_M_ROWS with a chunked K (det_k_chunk): one tile and a split along
# the fixed K chunks, from N, K and the SM count alone (never the rows or a timing). Measured
# 2026-11-29 on the G14 (26 SMs, reports/launchpath.md Follow up 3): every BN, warps, stages and
# chunk program count gave the default's bits, and at 1, 3 and 8 rows the fastest was BN 64 with
# one warp and two stages, split until the programs fill SMALL_M_PROGRAMS_PER_SM per SM and no
# program sums more than SMALL_M_K_PER_PROGRAM: 2048 x 2048 from 100 to 79 us, 1000 x 2048 from 57
# to 48, 1024 x 4096 from 116 to 78, 4096 x 4096 from 461 to 263 (split 8). The bucket tile walked
# all of K in one program per tile. SMALL_M_RULE False restores the bucket tile (to time against).
SMALL_M_RULE = True
SMALL_M_ROWS = 8
SMALL_M_TILE = (16, 64, 1, 2)          # BM, BN, warps, stages
SMALL_M_PROGRAMS_PER_SM = 64 / 26
SMALL_M_K_PER_PROGRAM = 1024


def _small_m_config(p, env: Dict[str, int], M: int, walk: Dict) -> Optional[Dict]:
    """The small row count config of a strict float32 contraction with K chunks, or None."""
    if (not SMALL_M_RULE or M > SMALL_M_ROWS or _contraction_class(p) != "ieee"
            or getattr(p, "fold", False) or not getattr(p, "kchunk", 0) or getattr(p, "twins", ())):
        return None
    K, N, nb = _sz(p.k.size, env), _sz(p.n.size, env), _prod(p.batch, env)
    nch = -(-K // p.kchunk)
    bm, bn, warps, stages = SMALL_M_TILE
    target = SMALL_M_PROGRAMS_PER_SM * device_limits()[0]
    tiles = _programs(M, N, bm, bn) * nb
    split = 1
    while split * 2 <= nch and split < MAX_SPLIT_K and (tiles * split < target or K / split > SMALL_M_K_PER_PROGRAM):
        split *= 2
    while split > 1 and nch * workspace_elems(p, env) * 4 > device_limits()[2] // WORKSPACE_SHARE:
        split = 1
    return _fit_walk(p, dict(_cfg(bm, bn, walk["BK"], warps, stages, ktail=walk["KTAIL"], split=split)))


def _contraction_heuristic(p, env: Dict[str, int]) -> Dict:
    """Heuristic contraction config by operand class and by how many programs a tile size gives.

    Measured on an RTX 5070 Ti (70 SMs) for linear layers with a bias and relu epilogue, M from 1
    to 4096 and N, K from 256 to 4096 (2026-11-24 matmul entry in docs/QUALITY_BAR.md). Small M
    wants 16 or 32 row tiles so that enough programs run, with a long BK so each program streams a
    wide slab of the weight per step; large problems want 128 x 128 tiles."""
    M, N = _msize(p, env), _sz(p.n.size, env)
    nb = _prod(p.batch, env)
    cls = _contraction_class(p)

    def progs(bm, bn):
        """Programs of a launch with bm x bn tiles, batch included: a linear layer imported
        from [B, T, C] activations is a batched contraction with M = T, so B x T rows count."""
        return _programs(M, N, bm, bn) * nb
    sms = device_limits()[0]
    if sms < FEW_SMS and cls in ("half", "tf32"):
        c = (_few_sm_half if cls == "half" else _few_sm_tf32)(p, env, M, progs, sms)
        if c is not None:
            return c
    if cls == "half":
        # 64 x 64 x 64 tiles matched or beat 128 x 128 ones from 512 x 1024 up to 4096 cubed
        if M > 32 and progs(64, 64) >= 128:
            return _cfg(64, 64, 64, 4, 3)
        if M > 16 and progs(32, 64) >= 64:
            return _cfg(32, 64, 128, 4, 3)
        return _cfg(16, 64 if progs(16, 64) >= 64 else 32, 128, 4, 3)
    if cls == "tf32":
        if M > 32 and progs(64, 64) >= 128:
            return _cfg(64, 64, 32, 4, 3)
        if M > 64 and progs(128, 64) >= 32:
            return _cfg(128, 64, 32, 4, 3)
        if M > 16 and progs(32, 64) >= 64:
            return _cfg(32, 64, 64, 4, 3)
        return _cfg(16, 32, 64, 4, 3)
    if sms < FEW_SMS and not p.fold:
        return _few_sm_ieee(p, env, M, progs, sms)
    c = _ref_sm_ieee(p, env, M, progs, sms)
    # Not for folded batch axes: on an L4 the serving step (folded decode and prefill linears) gave
    # other bits with these tiles than with the 70 SM ones, so a request's tokens changed with its
    # batch (TS1401, tests/test_serve.py); the tiles were measured bitwise equal on plain [M, K]
    # contractions only.
    if sms < REF_SMS and c["SPLIT_K"] == 1 and not p.fold:
        return _mid_sm_ieee(p, env, M, progs, sms, c)
    if sms > REF_SMS and c["SPLIT_K"] == 1 and not p.fold:
        return _wide_sm_ieee(c, progs, sms)
    return c


# Strict float32 on GPUs with more SMs than the reference (an L40S has 142): the 70 SM rules pick a
# 128 x 64 tile for a 512 x 512 weight gradient over 64 rows, 32 programs, so four SMs in five sat
# idle and the AdamW update in its epilogue took 26.5 us of a 130 us training step (2026-12-09, the
# S6 mlp256 B64 step; the tuner, TRUESTAR_TUNE=on, found 16 x 64 with 2 warps, 8.6 us). A launch
# with at most a quarter wave of programs halves its larger tile side, down to 16, until it fills
# the SMs once. Only BM, BN and the warps move: BK, KTAIL and split K stay, and without split K
# each output is one fused multiply add chain over K in order whatever the tile (_mid_sm_ieee),
# so the bits are the wide tile's (tests/test_wide_sm_tiles.py). Other GPUs, folded rows and the
# reference plans (the kernel set digest) are unchanged.
WIDE_SM_IDLE = 4    # programs x WIDE_SM_IDLE <= SMs: the launch takes smaller tiles


def _wide_sm_ieee(c: Dict, progs, sms: int) -> Dict:
    """``c`` with BM and BN halved (down to 16) until its programs fill ``sms`` SMs once, when it has
    at most a quarter of that (see above); else ``c``."""
    bm, bn = c["BM"], c["BN"]
    if progs(bm, bn) * WIDE_SM_IDLE > sms:
        return c
    while progs(bm, bn) < sms and max(bm, bn) > 16:
        if bm >= bn:
            bm //= 2
        else:
            bn //= 2
    out = dict(c, BM=bm, BN=bn)
    out["num_warps"] = max(1, min(c["num_warps"], bm * bn // 512))
    return out


def _ref_sm_ieee(p, env: Dict[str, int], M: int, progs, sms: int) -> Dict:
    """Strict float32 defaults from FEW_SMS SMs up, measured on the 70 SM reference GPU."""
    # strict float32 (FMA units): the widest tiles that still give a full wave, since each thread
    # then reuses every loaded operand for more output elements
    # 128 row tiles only when M fills them: with batch axes (attention projections) M can be 1
    if M > 64 and getattr(p, "kchunk", 0) and progs(128, 64) >= 2 * sms:
        # deterministic K chunks keep a second accumulator (the sum of the finished chunks):
        # 128 x 64 with 4 warps, measured 2026-11-25 on 70 SMs, 4096 cubed 5085 us against 5430
        # for 128 x 256 x 16 with 8 warps, 1024 x 1024 x 2048 157 us against 197 for 128 x 128
        return _cfg(128, 64, 16, 4, 3)
    if M > 64 and progs(128, 256) >= 64:
        return _cfg(128, 256, 16, 8, 3)
    if M > 64 and progs(128, 128) >= 64:
        # under one wave of the SMs: two K chunks, 1024 cubed from 131 to 126 us on 70 SMs
        if progs(128, 128) < sms:
            return _cfg(128, 128, 16, 4, 3, split=min(2, _split_k(p, env, 128, 128, 128)))
        return _cfg(128, 128, 16, 4, 3)
    if M > 64 and progs(128, 64) >= 32:
        return _cfg(128, 64, 16, 4, 3)
    # Too few output tiles for 70 SMs: split K (when allowed and K is long enough) runs wide tiles
    # on a chunk of K each, then a second pass adds the partials in a fixed order. Measured
    # 2026-11-24: 64 x 2048 x 1024 from 38 to 28 us, 64 x 1000 x 2048 from 56 to 30 us.
    if M > 16:
        split = _split_k(p, env, 64, 128, 128)
        if split > 1:
            return _cfg(64, 128, 16, 4, 3, split=split)
    else:
        # rows up to 16: the 2 warp 16 x 64 x 64 tile, split only until 64 programs run
        # (1 x 4096 x 4096 split 4 ways was 9% slower; 16 x 1024 x 16384 from 436 to 111 us)
        split = _split_k(p, env, 16, 64, 64)
        if split > 1:
            return _cfg(16, 64, 64, 2, 3, split=split)
    if M > 32 and progs(64, 128) >= 128:   # many batches of up to 64 rows
        return _cfg(64, 128, 16, 4, 3)
    # small tiles: 2 warps, so each thread computes more of the tile per loaded operand
    if M > 16 and progs(32, 64) >= 64:
        return _cfg(32, 64, 32, 2, 4)
    return _cfg(16, 64, 64, 2, 3)


FEW_SMS = 48  # below this SM count the strict float32 defaults follow _few_sm_ieee


def _mid_sm_ieee(p, env: Dict[str, int], M: int, progs, sms: int, ref: Dict) -> Dict:
    """Strict float32 tiles from FEW_SMS to REF_SMS SMs where the reference rules do not split K
    (deterministic mode, or K too short): only the tile changes, and without split K the tile does
    not change a single bit (each output is one fused multiply add chain over K in order).

    Measured on an NVIDIA L4 (58 SMs, sm_89, 2026-11-24, scripts/probe_ieee_mm.py sweep, 65 to 78
    configs per shape, 0 bit mismatches): with few output tiles a 64 x 16 tile with one warp (two
    from K 8192) keeps more programs in flight (64 x 2048 x 2048 from 183 to 129 us, 512 x 256 x
    1024 from 89 to 64 us, 128 x 256 x 8192 from 318 to 262 us); up to 16 rows a 16 x 32 x 64
    tile (16 x 4096 x 1024 from 80 to 63 us, 16 x 1024 x 16384 from 620 to 401 us; 16 x 128 x 64
    was 10% faster on N 4096 at 3 stages, but its operands need 2 at this shared memory); large
    problems under two waves of 128 x 256 tiles a 256 x 128 tile with 8 warps (1024 cubed from 383
    to 302 us; at 4096 cubed it was 2% slower than 128 x 256), or 64 x 128 for N up to 256 (8192 x
    256 x 1024 from 638 to 588 us). Only the L4 was measured in this band."""
    K = _sz(p.k.size, env)
    N = _sz(p.n.size, env)
    if M <= 16:
        return _cfg(16, 32, 64, 2, 3)
    if progs(128, 64) < sms:
        return _cfg(64, 16, 32, 1 if K <= 4096 else 2, 3)
    if M > 64 and progs(128, 128) >= sms:
        if N <= 256:
            return _cfg(64, 128, 16, 4, 3)
        if progs(128, 256) < 2 * sms:
            return _cfg(256, 128, 16, 8, 3)
        if getattr(p, "kchunk", 0):
            # deterministic K chunks on the L4, weight [N, K]: 4096 cubed 18977 us with 128 x 256
            # x 16 and 8 warps, 20628 with the 70 SM chunk tile 128 x 64 (2026-11-25)
            return _cfg(128, 256, 16, 8, 3)
    return ref



def _few_sm_ieee(p, env: Dict[str, int], M: int, progs, sms: int) -> Dict:
    """Strict float32 defaults for GPUs with fewer than FEW_SMS SMs.

    Measured on an RTX 5060 Laptop GPU (26 SMs, 2026-11-24, scripts/sweep_contraction.py over 18
    shapes; results/laptop-sm-aware/): with few SMs a contraction wants several waves of programs
    (about 4, against about 1 on 70 SMs), so small row counts take a wider 16 x 128 tile and more
    K chunks, and wide 128 row tiles need more programs before they pay. Rules are in waves of this
    GPU's SMs. Only 26 and 70 SMs were measured; FEW_SMS is between them."""
    wave = lambda n: n * sms  # noqa: E731
    if M > 64 and getattr(p, "kchunk", 0) and progs(128, 64) >= wave(2):
        # deterministic K chunks: the 70 SM tile for their second accumulator (not measured on
        # 26 SMs; 128 x 256 x 16 with 8 warps was 7% slower than 128 x 64 on 70 SMs)
        return _cfg(128, 64, 16, 4, 3)
    if M > 64 and progs(128, 256) >= wave(5):
        return _cfg(128, 256, 16, 8, 3)
    if M > 64 and progs(128, 128) >= wave(2):
        return _cfg(128, 128, 16, 4, 3)
    if M > 64 and progs(64, 128) >= wave(2):
        return _cfg(64, 128, 16, 4, 3)
    target = wave(4)
    if M > 32:   # 64 row tiles, split K to about 4 waves (64 x 2048 x 1024: 64 to 58 us)
        split = _split_k(p, env, 64, 128, target, FEW_SMS_MIN_CHUNK)
        return _cfg(64, 128, 16, 4, 3, split=split)
    if M > 16:   # 32 x 4096 x 4096: 537 to 442 us
        split = _split_k(p, env, 32, 64, target, FEW_SMS_MIN_CHUNK)
        return _cfg(32, 64, 32, 2, 4, split=split)
    # up to 16 rows: 1 x 4096 x 4096 from 437 to 282 us, 16 x 4096 x 1024 from 110 to 65 us
    split = _split_k(p, env, 16, 128, target, FEW_SMS_MIN_CHUNK)
    if split == 1 and progs(16, 128) < wave(0.5):
        return _cfg(16, 64, 64, 2, 3)    # without split K too few programs: 16 x 1024 x 16384
    return _cfg(16, 128, 32, 2, 4, split=split)


def _few_sm_half(p, env: Dict[str, int], M: int, progs, sms: int) -> Optional[Dict]:
    """float16 and bfloat16 defaults below FEW_SMS SMs, or None for the 70 SM rules.

    Measured on 26 SMs (2026-11-24, scripts/sweep_contraction.py, results/laptop-sm-half/): the
    70 SM rules were already the best tile on 12 of 18 shapes. Two changes: 64 x 128 x 64 tiles
    from 1024 rows, a K of 1024 and 5 waves of programs (2048 x 4096 x 1024 from 697 to 655 us in
    scripts/bench_matmul.py; at 1024 cubed and at K 256 the sweep and the benchmark disagreed, so
    those keep 64 x 64), and split K to
    4 waves with 32 x 64 x 128 tiles when fewer than 2 waves of 32 x 64 tiles run over a K of at
    least 2048 (64 x 512 x 8192 from 33.4 to 28.2 us). Without split K (deterministic mode, or K
    too short) the tall K rule does not apply and the 70 SM rules decide."""
    wave = lambda n: n * sms  # noqa: E731
    K = _sz(p.k.size, env)
    if M >= 1024 and K >= 1024 and progs(64, 128) >= wave(5):
        return _cfg(64, 128, 64, 4, 3)
    if M > 16 and progs(32, 64) < wave(2) and K >= 2048:
        split = _split_k(p, env, 32, 64, wave(4), FEW_SMS_MIN_CHUNK)
        if split > 1:
            return _cfg(32, 64, 128, 4, 3, split=split)
    return None


def _few_sm_tf32(p, env: Dict[str, int], M: int, progs, sms: int) -> Optional[Dict]:
    """TF32 defaults below FEW_SMS SMs, or None for the 70 SM rules.

    Measured on 26 SMs (as _few_sm_half): 64 x 128 x 32 tiles for large products (1024 cubed from
    158 to 147 us; not when N or K is below 1024, where 64 x 64 stays ahead), and split K wherever
    few programs run: 64 x 64 x 32 tiles to 4 waves above 32 rows (64 x 2048 x 2048 from 55.4 to
    44.3 us, 128 x 256 x 8192 from 70.2 to 49.3 us), and 32 x 64 or 16 x 32 row tiles to 8 waves for
    fewer rows (32 x 4096 x 4096 from 225 to 202 us). Without split K the 70 SM rules decide."""
    wave = lambda n: n * sms  # noqa: E731
    N, K = _sz(p.n.size, env), _sz(p.k.size, env)
    if M >= 256 and N >= 1024 and K >= 1024 and progs(64, 128) >= wave(4):
        return _cfg(64, 128, 32, 4, 3)
    if M > 32:
        if progs(64, 64) < wave(2):
            split = _split_k(p, env, 64, 64, wave(4), FEW_SMS_MIN_CHUNK)
            if split > 1:
                return _cfg(64, 64, 32, 4, 3, split=split)
        return None
    bm, bn, bk = (32, 64, 64) if M > 16 else (16, 32, 64)
    split = _split_k(p, env, bm, bn, wave(8), FEW_SMS_MIN_CHUNK)
    return _cfg(bm, bn, bk, 4, 3, split=split) if split > 1 else None


DET_K_CHUNK = 512   # deterministic strict float32: K is summed in chunks of this many elements
DET_K_MIN = 1024    # ... when K is above this (K up to 1024 keeps one fused multiply add chain)
HALF_K_CHUNK = 1024  # half precision: K is summed in chunks of this many elements (det_k_chunk)


def det_k_chunk(p) -> int:
    """Chunk length of a deterministic K split, or 0 (one chain over K, as before 2026-11-25).

    In deterministic mode a strict float32 contraction with a constant K above DET_K_MIN sums K
    in chunks of DET_K_CHUNK elements: chunk c covers [c * DET_K_CHUNK, min(K, (c + 1) *
    DET_K_CHUNK)), its sum is one fused multiply add chain in K order starting from zero, and the
    chunk sums are added left to right, ((0 + s0) + s1) + s2 ..., before the epilogue. The chunks
    and the order follow K alone: not M (the batch), not the tile, not the SM count, not the GPU.
    Whether the chunks run in one program (the sum kept in registers) or in SPLIT_K programs (each
    chunk sum stored to its own workspace slot, then added by kern_splitk in the same order) is a
    launch choice and gives the same bits. A symbolic K and TF32 keep one chain.

    Half precision (float16 and bfloat16 tensor cores) sums K in chunks of HALF_K_CHUNK the same
    way (codegen version 17): chunk c is one tl.dot accumulator chain over its BK slabs from zero,
    and the chunk sums are added left to right. Before, one chain ran over all of K, so a decode
    row's product had one program per BN columns and nothing else could run along K: a 2048 x 2048
    bfloat16 weight at batch 1 was read by 32 programs on 70 SMs."""
    if not getattr(p, "deterministic", False):
        return 0
    cls = _contraction_class(p)
    if cls not in ("ieee", "half"):
        return 0
    K = p.k.size
    if not isinstance(K, int) or K <= DET_K_MIN:
        return 0
    if cls == "half":
        # portable tensor cores (the cross vendor exact blocks, same_bits) keep one chain over K on
        # every vendor: their bits are committed per vendor (docs/cross_chip) and must not move
        return 0 if getattr(p, "portable", False) else HALF_K_CHUNK
    return DET_K_CHUNK


def k_slots(p, env: Dict[str, int], cfg: Dict) -> int:
    """Partial sums a split K launch stores: one per chunk of a deterministic K split, else one
    per program along K (SPLIT_K); 0 without a second pass."""
    if cfg.get("SPLIT_K", 1) == 1:
        return 0
    if getattr(p, "kchunk", 0):     # one slot per chunk, and in it one partial per sum (twins)
        return -(-_sz(p.k.size, env) // p.kchunk) * (1 + len(getattr(p, "twins", ())))
    return cfg["SPLIT_K"]


SPLIT_K_MIN_CHUNK = 256  # elements of K each split program reduces, at least
FEW_SMS_MIN_CHUNK = 128  # the same below FEW_SMS SMs: 64 x 1000 x 2048 from 69 to 64 us


def _split_k(p, env: Dict[str, int], bm: int, bn: int, target: int,
             min_chunk: int = SPLIT_K_MIN_CHUNK) -> int:
    """Number of K chunks so that bm x bn tiles give about `target` programs, or 1.

    Always 1 for a plan compiled deterministic: split K adds the chunks' partial sums in a fixed
    order, so every run gives the same bits, but the chunk count follows M (the batch), so the
    rounding of a row would then depend on the batch size it was computed in.

    The exception is a deterministic K split (det_k_chunk): its chunks are fixed by K, so the
    programs along K (at most one per chunk) are a launch choice that changes no bit."""
    K = _sz(p.k.size, env)
    nch = 0
    if getattr(p, "twins", ()):
        return 1
    if getattr(p, "deterministic", False):
        if not getattr(p, "kchunk", 0):
            return 1
        nch = -(-K // p.kchunk)
    tiles = _programs(_msize(p, env), _sz(p.n.size, env), bm, bn) * _prod(p.batch, env)
    split = 1
    while (tiles * split < target and split < MAX_SPLIT_K
           and (split * 2 <= nch if nch else K // (2 * split) >= min_chunk)):
        split *= 2
    slots = lambda s: (nch if nch else s) * workspace_elems(p, env)  # noqa: E731
    if split > 1 and slots(split) >= 1 << 31:
        return 1
    # the float32 workspace is allocated on every call: keep it to a small share of the GPU
    while split > 1 and slots(split) * 4 > device_limits()[2] // WORKSPACE_SHARE:
        split = 1 if nch else split // 2
    return split


WORKSPACE_SHARE = 16  # a split K workspace may take at most 1/16 of the GPU's memory


def heuristic_config(p, env: Dict[str, int]) -> Dict:
    """The measured class config of a contraction as the default mode launched it before
    2026-11-29: its K walk and split K follow the row count, so no launch takes it as it is now
    (every contraction walks K by the frozen rule, generate). Its tiles still serve the rows above
    the buckets (_bucket_config), and tests/test_sm_aware.py pins the measurements in it."""
    import copy
    q = copy.copy(p)
    q.deterministic, q.kchunk = False, 0
    return portable_pin(q, _fit_shared(q, _contraction_heuristic(q, env)))


def bits_pinned(p) -> bool:
    """True when a plan's K block (contraction, conv) or key block (attention) is a constant of its
    mode that no relief ladder may change: portable tensor cores, or round once attention."""
    return bool(getattr(p, "portable", False)) or (p.kind == "attention" and bool(getattr(p, "round_once", False)))


def portable_pin(p, cfg: Dict) -> Dict:
    """cfg with the K block of a portable tensor core contraction or convolution fixed at
    tcexact.PORTABLE_BK (and no split K): the exact blocks' rounding follows the K block, so it is
    a constant of the mode, never a tuned value. Other configs come back unchanged."""
    if not getattr(p, "portable", False) or p.kind not in ("contraction", "conv"):
        return cfg
    from .tcexact import PORTABLE_BK
    if cfg.get("BK") == PORTABLE_BK and cfg.get("SPLIT_K", 1) == 1:
        return cfg
    c = dict(cfg, BK=PORTABLE_BK)
    if "SPLIT_K" in c:
        c["SPLIT_K"] = 1
    # the longer K block must still fit shared memory: fewer stages first, then smaller tiles
    budget = smem_budget()

    def need(c):
        return (c["BM"] + c["BN"]) * c["BK"] * 4 * c["num_stages"]

    while need(c) > budget and c["num_stages"] > 2:
        c["num_stages"] -= 1
    while need(c) > budget and max(c["BM"], c["BN"]) > 16:
        key = "BN" if c["BN"] >= c["BM"] else "BM"
        c[key] //= 2
    return c


def default_config(p, env: Dict[str, int]) -> Dict:
    """The fixed heuristic config (used when tuning is off or not worth it)."""
    c = portable_pin(p, _default_config(p, env))
    if (getattr(p, "rsums", ()) or getattr(p, "rfold", ())) and c.get("SPLIT_K", 1) != 1:
        c = dict(c, SPLIT_K=1)      # row sums and folded row reductions run one program along K (check_config)
    return c


def _default_config(p, env: Dict[str, int]) -> Dict:
    if p.kind in triton_conv.KEYS:
        return triton_conv.default_config(p, env)
    kind = config_kind(p, env)
    if kind == "tile_pointwise":
        rows = _prod(p.rows, env)
        lanes = _sz(p.lane.size, env) if p.lane is not None else 1
        # POINTWISE_ELEMS elements per program with 8 warps: two elements per thread (see there)
        if getattr(p, "transposed", False) and lanes >= TRANSPOSE_TILE[1]:
            br_t, bc_t, w_t = TRANSPOSE_TILE
            br = br_t if _sym_rows(p) else max(1, min(_pow2(rows), br_t))
            return dict(BR=br, BC=bc_t, num_warps=w_t)
        bc = min(_pow2(lanes), POINTWISE_ELEMS)
        br = max(1, POINTWISE_ELEMS // bc if _sym_rows(p) else min(_pow2(rows), POINTWISE_ELEMS // bc))
        return dict(BR=br, BC=bc, num_warps=8 if br * bc >= POINTWISE_ELEMS else 4)
    if kind == "tile_single" and unrolled(p):
        # a short sum written out term by term (gen_tile): each row is on its own, so the program
        # is laid out like a pointwise one, BR rows of one value each, and BR does not follow a
        # symbolic row count
        rows = _prod(p.rows, env)
        br = POINTWISE_ELEMS if _sym_rows(p) else max(1, min(_pow2(rows), POINTWISE_ELEMS))
        return dict(BR=br, num_warps=8 if br >= POINTWISE_ELEMS else 4)
    if kind == "tile_single":
        # BR does not follow the row count, static or symbolic: BR and the warps fix the layout
        # tl.sum reduces a row in, so a row count of 3 with BR 4 summed rows in another order
        # than BR 16 (measured on an L4: a static compile at batch 3 differed from the symbolic
        # one in 64 of 192 softmax outputs). A row's bits now depend on its row length only, not
        # on the batch, and a static compile equals the symbolic one (compiler/dynamic.py).
        bc = max(16, _pow2(_sz(p.rsize, env)))
        br = max(1, min(4096 // bc, 16))
        sb = split_lane_rows(p, bc, 8 if bc >= 2048 else 4)
        if sb is not None:
            br = sb
        if not _sym_rows(p) and not bits_follow_config(p, env):
            # every sum is order free (osum, with max or min): a row's bits do not depend on BR, so
            # BR follows a static row count. The gradient norm of a same bits training step is one
            # row: with BR 16 its program summed 16 rows of which 15 were masked off (2026-12-03)
            br = max(1, min(br, _pow2(_prod(p.rows, env))))
        return dict(BR=br, num_warps=8 if bc >= 2048 else 4)
    if kind == "tile_looped":
        return dict(BC=1024, num_warps=4)
    if kind == "contraction":
        return _contraction_default(p, env)
    return _attention_default(p, env)


COMBINE_BD = 32    # value columns per split KV combine program (a batch 1 decode had 4 programs)
# Elements of one pointwise tile program. Measured 2026-11-28 on an RTX 5070 Ti (Triton 3.7.1,
# CUPTI kernel times, the tensors of a Llama training step, 0.4 to 17 MB, which live in the L2
# cache): a program runs fast while every thread holds at most two elements (bfloat16 kernels: four)
# and about three times slower beyond that, whatever the block shape. 512 elements with 8 warps is
# two per thread. The former 4096 elements with 8 warps (16 per thread) was chosen on tensors far
# larger than the cache, where the DRAM bound hides the difference: bfloat16 a * b over
# 8 x 256 x 1408 took 22.9 us and takes 8.9, a float32 to bfloat16 cast of 4096 x 512 took 21.3 us
# and takes 5.1, a 50 MB cast took 112 us and takes about 100. A pointwise kernel's bits do not
# depend on its launch config (CONFIG_FREE_KINDS), so this changes no result.
POINTWISE_ELEMS = 512
# (BR, BC, warps) of a pointwise kernel that reads an input along its rows (TilePlan.transposed).
# With POINTWISE_ELEMS a program of the channels last copy of resnet18's layer 4 weight (512 output
# channels on the lane) was one row of 512 lanes, so every load of a program fell on another 32
# byte sector (the input is contiguous along the rows). Measured on the L40S (2026-12-06, the 13
# distinct relayout kernels of resnet18's bfloat16 training step, batch 32): 208.6 us in all with
# the POINTWISE_ELEMS tiles, 164.7 with 16 x 64 and 8 warps (the best of 12 tiles; 32 x 32 with 4
# warps was the worst, 233.9); the 512 x 512 x 3 x 3 weight 47.5 -> 24.9 us. A pointwise kernel's
# bits do not depend on its config (CONFIG_FREE_KINDS).
TRANSPOSE_TILE = (16, 64, 8)
# A row reduction over at most this many terms, with one value per row, is written out term by
# term (unrolled, gen_tile).
UNROLL_MAX = 8


# Elements of one program of a split lane row reduction (split_lane_rows).
SPLIT_LANE_ELEMS = 1024
# split_lane_rows on (tests turn it off to compare against the former rows per program)
SPLIT_LANE_BR = True


def split_lane_rows(p, bc: int, warps: int) -> Optional[int]:
    """BR of a single pass split lane row program (``_lane_split``: a batch norm backward, its rows
    (B, C), its lane over H * W) when that BR keeps every row's bits, else None (the former rule).

    The former rule gave every single pass row reduction 4096 elements per program: 16 rows of
    196 pixels (BC 256) for resnet18's layer 3. A batch norm backward loads three tensors of the
    row and stores its input gradient, so each thread held 32 elements of each, few programs were
    resident, and the kernel ran at 260 GB/s on an L40S (2026-12-06, 62 us for 16 MB). With
    SPLIT_LANE_ELEMS elements per program (4 rows of 196, 1 of 784) it moves the same bytes in
    about half the time.

    The bits do not change. A row's sum is tl.sum along axis 1 of a (BR, BC) block, and its order
    is set by the block's layout along that axis. Triton gives a 2D block 32 threads and then the
    warps along axis 1 while BC holds 32 * warps * v elements, v being the elements per thread of
    a vectorized access; v is at most the run of consecutive addresses, which for a lane over
    H * W (an index of lane // W and lane % W) is the largest power of two dividing W (at most 16
    elements: a 16 byte access). When BC is at least 32 * warps * that v, each row is laid out
    on the threads and warps the same way whatever BR is, and BR only adds rows. Below it (BC 64
    for resnet18's 7 x 7 layer 4, 4 warps) the warps spill onto the rows and the bits followed BR
    (measured), so those keep the former rule. On AMD a wavefront has 64 threads, so there the
    condition is BC at least 64 * warps * v. tests/test_split_lane_rows.py checks the bits of both
    rules on the GPU."""
    split = getattr(p, "lane_split", None)
    if not SPLIT_LANE_BR or not split:
        return None
    w = split[-1].size
    if not isinstance(w, int) or isinstance(w, bool) or w < 1:
        return None
    vec = min(16, w & -w)
    lanes = 32 if _nvidia_target() else 64      # threads of a warp (an AMD wavefront has 64)
    if bc < lanes * warps * vec:
        return None
    return max(1, min(16, SPLIT_LANE_ELEMS // bc))


def unrolled(p) -> bool:
    """True for a tile kernel whose reductions are written out term by term: a sum, max or min over
    a static axis of at most UNROLL_MAX entries with one value per row (no output along the
    reduced size). The sum over the 4 repeats of a grouped query attention's keys is one: as a
    block reduction it padded every row to 16 lanes and ran 16 rows per program (18 us for
    262144 rows on an RTX 5070 Ti); written out it is a pointwise program. Its order is fixed in
    the source, ``((t0 + t1) + t2) + ...``, so its bits do not depend on the launch config (as a
    block reduction they changed with BR and the warps)."""
    return (p.kind == "tile" and bool(p.reduces) and p.lane is None and isinstance(p.rsize, int)
            and not isinstance(p.rsize, bool) and p.rsize <= UNROLL_MAX
            and all(r.op in ("sum", "max", "min") for r in p.reduces))


def unrolled_when_short(p) -> bool:
    """True for a tile kernel that :func:`unrolled` would write out term by term if its reduced size
    were static: the size is symbolic, so the kernel branches at run time, written out first to last
    when the size is at most UNROLL_MAX and a block reduction above. A program compiled with the size
    fixed takes the same form at every size, so both sum in the same order (
    2026-12-01: a mean over a symbolic batch of 7 was a tree sum, the static one ((t0 + t1) + t2) ...)."""
    return (p.kind == "tile" and bool(p.reduces) and p.lane is None and not isinstance(p.rsize, int)
            and all(r.op in ("sum", "max", "min") for r in p.reduces)
            and not any(isinstance(n, Reduce) and n is not r for r in p.reduces for n in walk(r.body)))


DECODE_ROWS = 16   # query rows up to which an attention launch is a decode (one 16 row tile)
# Split KV chunk of a decode: a pure function of the context length N, the same in every mode, at
# every batch size and on every GPU, so a request's bits never depend on what else is batched with
# it or where it runs (project rule 2026-11-28): clamp(pow2(ceil(N / 16)), 256, 2048), no split
# when one chunk would hold every key. 1024 keys: 4 chunks of 256; 16384 keys: 16 of 1024; above
# 32768 keys the chunk stays 2048 and the chunk count grows with N.
KV_SPLIT_PARTS = 16
KV_SPLIT_MIN = 256
KV_SPLIT_MAX = 2048
DET_KV_CHUNK = KV_SPLIT_MIN   # the smallest chunk (older name)
# The chunk partials are merged inside the main kernel by the last program of each query block to
# finish (an atomic ticket elects it; the merge order stays 0, 1, 2, ...): one launch per decode
# instead of two, same bits. Off (the default): the second kernel kern_splitkv merges. Graphed on an
# RTX 5070 Ti (2026-11-28, bf16, head dim 128, deterministic, held out contexts 1536 to 6144 keys at
# batch 1 and 8) the two kernel merge was 3.6% faster in geomean than the fused one (spread 2.0%),
# and no context slower beyond its spread.
FUSE_COMBINE = False
FUSE_TICKETS = 1 << 18        # int32 tickets per device (1 MiB); a launch that needs more merges
                              # in the second kernel


def decode_kv_chunk(nj) -> int:
    """Keys per split KV chunk of a decode over nj keys, or 0 (no split): see KV_SPLIT_PARTS."""
    if not isinstance(nj, int) or nj <= 0:
        return 0
    chunk = min(max(_pow2(-(-nj // KV_SPLIT_PARTS)), KV_SPLIT_MIN), KV_SPLIT_MAX)
    return chunk if chunk < nj else 0


def _sm_count() -> int:
    """SMs of the current CUDA device (70, the reference GPU, without one)."""
    import torch
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            dev = torch.cuda.current_device()
            return int(torch.cuda.get_device_properties(dev).multi_processor_count)
    except (RuntimeError, AssertionError):
        pass
    return 70


def _nvidia_target() -> bool:
    """True when launches are planned for an NVIDIA GPU: inside target_limits, the target's own vendor
    (nvidia=True for the torch free runtime on the attached NVIDIA GPU, False for an AMD target
    compiled ahead of time); otherwise not a ROCm build of torch. The float32 attention tiles below were measured on
    NVIDIA; on RDNA3 the 128 x 32 tile spills registers (kernel/rocm.py, tests/test_rocm.py), so AMD
    keeps the tile it had. The torch free runtime always plans inside target_limits, so it never
    reaches _torch_is_rocm (and its torch import), as _sm75 never reaches _device_cc."""
    if _TARGET_LIMITS.get() is not None:
        return _TARGET_NVIDIA.get()
    return not _torch_is_rocm()


def _torch_is_rocm() -> bool:
    """True on a ROCm build of torch: the torch path's vendor, outside target_limits."""
    import torch
    return bool(getattr(torch.version, "hip", None))


SAME_BITS_F32_BN = 32   # float32 key block of the same bits modes on every vendor (_attention_blocks)


def _sm75() -> bool:
    """True when launches are planned for an sm_75 NVIDIA GPU (T4). Inside target_limits the target's
    vendor and capability (the torch free runtime names its device's, a review finding; a target without a
    capability is not sm_75), with no torch import on that path. Otherwise the planning
    device's capability (_device_cc)."""
    if _TARGET_LIMITS.get() is not None:
        return bool(_TARGET_NVIDIA.get()) and _TARGET_CC.get() == (7, 5)
    return _device_cc() == (7, 5)


def _device_cc() -> Optional[Tuple[int, int]]:
    """Compute capability of the NVIDIA GPU the torch path plans for, None without one (or on ROCm).
    That GPU is the one device_limits reads, by its index: the torch path plans every launch under
    torch.cuda.device(<the inputs' device>) (kernel/compiler.py), so on a box with a T4 and another
    GPU each launch takes the rule of its own inputs' device. Not cached: torch keeps the
    device properties, and tests that simulate a capability must see it."""
    import torch
    try:
        if getattr(torch.version, "hip", None) or not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return None
        return tuple(int(x) for x in torch.cuda.get_device_capability(torch.cuda.current_device()))
    except (RuntimeError, AssertionError):
        return None


def _attention_blocks(p, env: Dict[str, int], split: bool = False) -> Dict:
    cfg = _attention_blocks_shared(p, env, split)
    if _sm75():
        # sm_75 only (owner call 12-01): 64 KiB of shared memory per block, and smemfit's same bits
        # shrinks cannot go below 16 rows per warp, so a T4 takes at most 64 x 32 blocks with 4 warps
        # and one stage in every dtype (other key blocks than other GPUs: other bits on the T4, as
        # docs/CROSS_CHIP.md states; checked by the first call). sm_80 and newer are unchanged.
        cfg = dict(cfg, BM=min(cfg["BM"], 64), BN=min(cfg["BN"], 32), num_warps=4, num_stages=1)
        bd, bcs = _att_dims(p, env)
        if getattr(p, "x3", False) and _dot_dtype(p.v) == "float32" and max([bd] + bcs) > 64 \
                and cfg["BM"] > 16:
            # float32 split products (X3_SOURCE) above head dim 64: the float16 high and low parts
            # beside the float32 tiles took 98304 B at 64 x 32 on a real T4 (AWS, 12-03). 16 x 32 with
            # the same 4 warps takes 49152 B (nvaot compile for sm_75, tests/test_t4_compile_fit.py) and
            # gives the bits of 64 x 32 (and 32 x 32) with 4 warps: measured on an RTX 5060, full and
            # causal (tests/test_t4_refusals.py). The warp count, not BM, moved the bits there: 2 warps
            # (32 x 32, exactly 65536 B, no margin: R21-M6) and 1 warp each gave other bits.
            cfg = dict(cfg, BM=16)
    return cfg


def _attention_blocks_shared(p, env: Dict[str, int], split: bool = False) -> Dict:
    NI = att_rows(p, env)
    bd, bcs = _att_dims(p, env)
    half = _dot_dtype(p.v) != "float32"
    T = len(p.terms)
    wide = max([bd] + bcs)
    if not half and getattr(p, "x3", False):
        # float32 with split products (X3_SOURCE): the float16 high and low parts of the streamed key
        # and value tiles sit in shared memory beside their float32 loads, so head dims above 64 take
        # 32 key blocks and one stage (a split KV decode at head dim 128 with BN 64 and 2 stages asked
        # for 110592 B of sm_120's 101376). A function of the head dim and the row count only.
        if NI <= DECODE_ROWS and split:
            return dict(BM=16, BN=64 if wide <= 64 else 32, num_warps=4, num_stages=2 if wide <= 64 else 1,
                        LPT=True, SPLIT=True)
        if wide <= 64:
            # 64 query rows per program (2026-12-06, L40S, S3 rows: [16, 16, 1024, 64] causal 1.52 to
            # 1.17 ms, [8, 16, 2048, 64] full 4.80 to 4.40 ms). BM is a launch choice while it stays at
            # least 16 rows per warp (4 warps here): the key block BN 32 and the warps fix every sum, so
            # the bits are those of the 128 row tile the RTX 5070 Ti measured best before.
            return dict(BM=64, BN=32, num_warps=4, num_stages=3, LPT=True, SPLIT=True)
        return dict(BM=64, BN=32, num_warps=4, num_stages=1, LPT=True, SPLIT=True)
    if NI <= DECODE_ROWS and split:
        # split KV decode: one 16 row tile (BM 64 left 63 of 64 rows idle), keys in blocks of 64
        return dict(BM=16, BN=64 if wide <= 128 else 32, num_warps=4, num_stages=3 if half else 2,
                    LPT=True, SPLIT=True)
    # measured on an RTX 5070 Ti (fp16, causal, S 2048 to 8192): head dim 64 is best at 64 x 64
    # blocks with 4 warps and 3 stages, head dim 128 at 128 x 64 with 8 warps and 2 stages
    if not half:
        if getattr(p, "round_once", False) or getattr(p, "portable", False):
            # the same bits modes (round once attention, portable tensor cores): the key block sets the
            # online softmax order, so it is a function of the dtype alone, the same on every vendor
            # (the vendor tuned tiles below gave causal float32 at 513 or more keys BN 64 on NVIDIA and
            # 32 on AMD: other bits). BM never changes a row's bits; 128 x 32 spills on RDNA3.
            if wide <= 64 and NI > DECODE_ROWS and _nvidia_target() and p.hi_off is None:
                return dict(BM=128, BN=SAME_BITS_F32_BN, num_warps=4, num_stages=3, LPT=True, SPLIT=True)
            return dict(BM=64, BN=SAME_BITS_F32_BN, num_warps=4, num_stages=2, LPT=True, SPLIT=True)
        if wide <= 64 and NI > DECODE_ROWS and _nvidia_target():
            # float32 prefill, head dim up to 64: measured 2026-11-29 on an RTX 5070 Ti (tuning off, every
            # tile checked against float64 and bitwise, deterministic SDPA as the baseline, S 512 to
            # 4096). A full mask is fastest at 128 x 32 with 3 stages at every length (0.90x to 0.93x of
            # deterministic SDPA, against 0.62x for 64 x 32); a causal mask prefers a tile that grows
            # with the keys (0.65x, 0.70x, 0.81x at 512, 1024, 2048 keys, against 0.46x). The choice
            # follows the mask and the key count only, never the batch or the GPU, so a row has the same
            # bits whatever it is batched with. 4096 keys and up keep the 2048 tile until measured.
            if p.hi_off is None:
                return dict(BM=128, BN=32, num_warps=4, num_stages=3, LPT=True, SPLIT=True)
            nj = _sz(p.j.size, env)
            if nj <= 512:
                return dict(BM=32, BN=32, num_warps=4, num_stages=2, LPT=True, SPLIT=True)
            if nj <= 1024:
                return dict(BM=64, BN=64, num_warps=4, num_stages=3, LPT=True, SPLIT=True)
            return dict(BM=128, BN=64, num_warps=8, num_stages=2, LPT=True, SPLIT=True)
        return dict(BM=64, BN=32, num_warps=4, num_stages=2, LPT=True, SPLIT=True)
    if wide <= 64:
        # 128 query rows per program from 1024 rows up (2026-12-06, L40S, [16, 16, 1024, 64] full,
        # bfloat16 and float16: the forward 0.489 to 0.453 ms). BM is a launch choice at 16 rows per
        # warp or more: BN 64 and the 4 warps fix the sums, so the bits are the 64 row tile's.
        return dict(BM=128 if NI >= 1024 else 64, BN=64, num_warps=4, num_stages=3, LPT=True, SPLIT=True)
    if wide <= 128 and T == 1 and NI >= 128:
        # exact blocks (portable tensor cores) hold their digits in shared memory too: 2 stages need
        # 106496 B at head dim 128, above sm_120's 101376 (RTX 5060, 2026-11-29); stages never
        # change the bits, and BN (the key block) stays 64 on every vendor
        st = 1 if getattr(p, "portable", False) else 2
        return dict(BM=128, BN=64, num_warps=8, num_stages=st, LPT=True, SPLIT=True)
    return dict(BM=64, BN=32, num_warps=4, num_stages=2, LPT=True, SPLIT=True)


def same_bits_shrinks(p, cfg: Dict, stages_only: bool = False) -> List[Dict]:
    """Smaller launch configs with the same bits as ``cfg``, for a GPU whose shared memory the config is
    over (compiler._fit_shared; a T4 has 64 KiB where the float32 attention default asked for 120 KiB).

    Only shrinks measured to keep the bits (tests/test_shared_fit.py compares each candidate's output with
    the default config's): fewer pipeline stages (they only overlap loads with math; every stage only
    shrink of the linear and attention cases kept the bits), and for attention fewer query
    rows per program (BM) while BM stays at least 16 x num_warps, with the key block and warps unchanged.
    Below 16 x num_warps rows the warps split the key axis and the row sums take another tree: float32
    d64 attention at BM 32 differed in 215882 elements from BM 128, so such a BM is never offered
    and neither are fewer warps (not proven). Contractions and the other kinds only drop stages, and so does
    every kind with ``stages_only`` (a forced config: its tile stays as asked). Ordered from the largest
    config down."""
    out = []
    st0 = int(cfg.get("num_stages", 1))
    bms = [int(cfg["BM"])]
    if p.kind == "attention" and not stages_only:
        floor = 16 * int(cfg.get("num_warps", 4))
        while bms[-1] // 2 >= floor:
            bms.append(bms[-1] // 2)
    for bm in bms:
        for st in range(st0, 0, -1):
            c = dict(cfg, num_stages=st)
            if p.kind == "attention":
                c["BM"] = bm
            if c != cfg:
                out.append(c)
    return out


def kv_chunk(p, env: Dict[str, int], cfg: Dict, sms: Optional[int] = None) -> int:
    """Keys per split KV chunk for a launch with blocks `cfg`, or 0 for no split.

    Only decodes (up to DECODE_ROWS query rows) split: a prefill has a program per query block
    already. The chunk is decode_kv_chunk(context length) in every mode: never the SM count (`sms`
    is ignored, kept for callers), the batch, the query heads or the tile, so the chunking, and so
    the bits of one request, do not depend on the GPU or on what else is batched with it."""
    NI, NJ = att_rows(p, env), _sz(p.j.size, env)
    if NI > DECODE_ROWS:
        return 0
    ch = decode_kv_chunk(NJ)
    return ch if ch and ch % cfg["BN"] == 0 else 0


# truestar.onpolicy (policy invariant mode): one attention config per dtype class for every launch,
# training forward, prefill and decode alike, and no split KV. Key block BN and the warps fix the
# order of every key sum; a row's bits then depend on its own keys only, never on how many queries
# or keys the launch has (docs/ONPOLICY.md has the measured before and after). KV_CHUNK 0 makes
# kv_leaf 0 and kv_all False, so no split decode setting (kv_span, KV_LEAF, KV_ALL) applies.
POLICY_ATTENTION = {"float32": dict(BM=64, BN=32, num_warps=4, num_stages=2, LPT=True, SPLIT=True, KV_CHUNK=0),
                    "half": dict(BM=64, BN=64, num_warps=4, num_stages=2, LPT=True, SPLIT=True, KV_CHUNK=0)}


# Leaves per program of a split KV decode (a launch choice with the same bits, kv_leaf): the
# fewest programs along the keys that still give DECODE_KV_PER_SM programs per SM, so a batch that
# fills the GPU with its rows alone runs every leaf in one program (KV_ALL, no second kernel).
DECODE_KV_PER_SM = 2


def kv_span(p, env: Dict[str, int], cfg: Dict, leaf: int) -> int:
    """KV_CHUNK of a split KV decode: a power of two number of leaves per program."""
    nleaf = -(-_sz(p.j.size, env) // leaf)
    blocks = _prod(p.batch, env) * -(-att_rows(p, env) // cfg["BM"])
    target = DECODE_KV_PER_SM * device_limits()[0]
    span = 1
    while span < nleaf and blocks * -(-nleaf // (2 * span)) >= target:
        span *= 2
    return leaf * span


def _attention_default(p, env: Dict[str, int]) -> Dict:
    """Prefill, and a decode that does not split: the blocks measured before split KV, unchanged.
    A decode that splits: one 16 row tile and kv_chunk's leaves, kv_span of them per program.
    Policy invariant kernels: one config per dtype class (POLICY_ATTENTION), never split."""
    if getattr(p, "policy_invariant", False):
        return dict(POLICY_ATTENTION["float32" if _dot_dtype(p.v) == "float32" else "half"])
    if att_rows(p, env) <= DECODE_ROWS:
        cfg = _attention_blocks(p, env, split=True)
        ch = kv_chunk(p, env, cfg)
        if ch:
            ch = kv_span(p, env, cfg, ch)
            return dict(cfg, KV_CHUNK=ch)
        cfg = _attention_blocks(p, env)
        if cfg == dict(BM=64, BN=32, num_warps=4, num_stages=2, LPT=True, SPLIT=True) and \
                _dot_dtype(p.v) != "float32":
            # An unsplit half precision decode: one 16 row tile instead of 64 rows of which at most
            # 16 are live, 3 stages; same BN and warps, so the same bits (L4, head dim 128, batch 1
            # to 8, 1 to 16 rows, 512 to 2000 keys, 14 cases bitwise equal: 1024 keys from 48 to
            # 25 us, scripts/probe_decode_tiles.py).
            cfg = dict(cfg, BM=16, num_stages=3)
        return dict(cfg, KV_CHUNK=0)
    return dict(_attention_blocks(p, env), KV_CHUNK=0)


def candidates(p, env: Dict[str, int]) -> List[Dict]:
    """The small search space the autotuner times, default first, without duplicates."""
    out, seen = [], set()
    for c in _candidates(p, env):
        c = portable_pin(p, c)
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _candidates(p, env: Dict[str, int]) -> List[Dict]:
    if p.kind in triton_conv.KEYS:
        return triton_conv.candidates(p, env)
    kind = config_kind(p, env)
    d = default_config(p, env)
    out = [d]
    if kind == "tile_pointwise":
        lanes = _sz(p.lane.size, env) if p.lane is not None else 1
        rows = _prod(p.rows, env)
        for elems, warps in ((256, 4), (1024, 8), (1024, 4), (2048, 4), (4096, 4), (4096, 8), (8192, 8),
                             (16384, 16)):
            bc = min(_pow2(lanes), 4096, elems)
            br = max(1, min(elems // bc, 8192) if _sym_rows(p) else min(_pow2(rows), elems // bc))
            out.append(dict(BR=br, BC=bc, num_warps=warps))
    elif kind == "tile_single" and unrolled(p):
        rows = _prod(p.rows, env)
        for br, warps in ((256, 4), (1024, 8), (1024, 4), (2048, 8)):
            out.append(dict(BR=br if _sym_rows(p) else max(1, min(_pow2(rows), br)), num_warps=warps))
    elif kind == "tile_single":
        rows = _prod(p.rows, env)
        bc = max(16, _pow2(_sz(p.rsize, env)))
        for elems in (2048, 4096, 8192):
            for warps in (4, 8):
                br = max(1, min(elems // bc, 32) if _sym_rows(p) else min(_pow2(rows), elems // bc, 32))
                out.append(dict(BR=br, num_warps=warps))
    elif kind == "tile_looped":
        for bc, warps in ((1024, 8), (2048, 8), (4096, 8), (2048, 4)):
            out.append(dict(BC=bc, num_warps=warps))
    elif kind == "contraction":
        cls = _contraction_class(p)
        out += _prune_contraction(p, env, [_cfg(*g) for g in CONTRACTION_GRID[cls]])
        if out[0]["SPLIT_K"] > 1:  # neighbours of the default's chunk count
            top = (-(-_sz(p.k.size, env) // p.kchunk) if getattr(p, "kchunk", 0)
                   and getattr(p, "deterministic", False) else MAX_SPLIT_K)
            for sk in (out[0]["SPLIT_K"] // 2, out[0]["SPLIT_K"] * 2):
                if 1 <= sk <= min(MAX_SPLIT_K, top):
                    out.append(dict(out[0], SPLIT_K=sk))
        elif not getattr(p, "deterministic", False) or (getattr(p, "kchunk", 0) and cls == "ieee"):
            # (half precision K chunks, codegen 17, split only decode rows: _decode_split)
            for bm, bn, bk, w, target in ((64, 128, 16, 4, 128), (16, 64, 64, 2, 64)):
                sk = _split_k(p, env, bm, bn, target)
                if sk > 1:
                    out.append(_cfg(bm, bn, bk, w, 3, split=sk))
        if cls == "half":
            out.append(_cfg(128, 128, 64, 4, 3, ktail=False))
        if getattr(p, "rsums", ()):     # row sums run one program along K (check_config)
            out = [c for c in out if c["SPLIT_K"] == 1]
        out = [out[0]] + [_fit_shared(p, c) for c in out[1:]]
    else:
        bd, bcs = _att_dims(p, env)
        half = _dot_dtype(p.v) != "float32"
        big = bd > 128 or max(bcs) > 128
        if not half:
            grid = ((64, 32, 4, 2), (64, 64, 4, 2), (32, 32, 4, 2), (64, 32, 4, 3))
        elif big:
            grid = ((64, 32, 4, 2), (64, 32, 8, 2), (128, 32, 8, 2), (64, 64, 4, 2))
        elif bd > 64 or max(bcs) > 64:
            grid = ((128, 64, 8, 2), (128, 32, 4, 3), (64, 64, 4, 3), (128, 64, 8, 3),
                    (64, 32, 4, 2))
        else:
            grid = ((64, 64, 4, 2), (64, 32, 4, 3), (128, 64, 4, 2), (128, 32, 4, 3),
                    (128, 64, 8, 3), (128, 128, 8, 2))
        if att_rows(p, env) <= DECODE_ROWS:   # decode: 16 row tiles, chunks per kv_chunk
            grid = ((16, 64, 4, 3), (16, 32, 4, 2), (16, 64, 4, 2), (16, 128, 8, 2))
        for bm, bn, w, st in grid:
            c = dict(BM=bm, BN=bn, num_warps=w, num_stages=st, LPT=True, SPLIT=True)
            c["KV_CHUNK"] = kv_chunk(p, env, c)
            out.append(c)
        out.append(dict(d, SPLIT=False))
        out.append(dict(d, LPT=False))
    seen, uniq = set(), []
    for c in out:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


# Tile configs (BM, BN, BK, warps, stages) the tuner may time, per operand class, in priority
# order: each won on some shape of the 2026-11-24 sweeps. candidates() prunes them by shape.
CONTRACTION_GRID = {
    "half": ((64, 64, 64, 4, 3), (64, 64, 64, 4, 4), (64, 64, 32, 4, 5), (64, 128, 64, 4, 3),
             (128, 128, 64, 4, 3), (32, 64, 128, 4, 3), (16, 64, 128, 4, 3), (16, 32, 128, 4, 3)),
    "tf32": ((64, 64, 32, 4, 3), (64, 64, 16, 4, 5), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3),
             (128, 128, 32, 8, 3), (32, 64, 64, 4, 3), (16, 64, 64, 4, 3), (16, 32, 64, 4, 3)),
    "ieee": ((128, 256, 16, 8, 3), (128, 128, 32, 8, 3), (128, 128, 16, 4, 3), (128, 64, 16, 4, 3),
             (64, 128, 16, 4, 3), (32, 64, 32, 2, 4), (16, 64, 64, 2, 3), (16, 128, 32, 2, 4)),
}
CANDIDATES_MAX = 5  # contraction candidates besides the default, after pruning by shape


def _prune_contraction(p, env: Dict[str, int], grid: List[Dict], cap: int = 0) -> List[Dict]:
    """The tile configs of `grid` worth timing for this shape, at most CANDIDATES_MAX.

    Every candidate costs one Triton compile (most of a search). A tile is dropped when it gives
    fewer than half a wave of programs while another tile fills one (it would starve the SMs), or
    when it wastes more than half its rows on a small M. Grid order is the priority order (tiles
    that won somewhere first)."""
    M, N = _msize(p, env), _sz(p.n.size, env)
    nb = _prod(p.batch, env)
    progs = [_programs(M, N, c["BM"], c["BN"]) * nb for c in grid]
    fills = any(n >= _waves(64) for n in progs)        # about a wave, then half a wave, of the SMs
    keep = []
    for c, n in zip(grid, progs):
        if fills and n < _waves(32):
            continue
        if c["BM"] >= 2 * _pow2(max(M, 16)):
            continue
        keep.append(c)
    return (keep or grid)[:cap or CANDIDATES_MAX]


def _is_pow2(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0 and x & (x - 1) == 0


def check_config(p, env: Dict[str, int], cfg) -> Optional[str]:
    """Why cfg cannot be a launch config for this plan and sizes, or None when it can."""
    if not isinstance(cfg, dict):
        return "config is not a mapping"
    if getattr(p, "portable", False) and p.kind in ("contraction", "conv") and portable_pin(p, cfg) != cfg:
        return "a portable tensor core kernel has a fixed K block and no split K"
    if p.kind in triton_conv.KEYS:
        return triton_conv.check_config(p, env, cfg)
    kind = config_kind(p, env)
    keys = _KEYS[kind]
    if set(cfg) != set(keys):
        return f"config keys {sorted(cfg)} do not match {sorted(keys)} for a {kind} kernel"
    for k_, v in cfg.items():
        if k_ in _BOOL_KEYS:
            if not isinstance(v, bool):
                return f"{k_} must be a bool, got {v!r}"
            continue
        if k_ == "num_stages":
            if not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 8):
                return f"num_stages must be an int from 1 to 8, got {v!r}"
            continue
        if k_ == "KV_CHUNK" and v == 0:     # no split KV (checked with the attention rules below)
            continue
        if not _is_pow2(v):
            return f"{k_} must be a positive power of two, got {v!r}"
    if cfg.get("num_warps", 4) > 16:
        return "num_warps above 16"
    for k_ in ("BR", "BC", "BM", "BN", "BK"):
        if k_ in cfg and cfg[k_] > 8192:
            return f"{k_} above 8192"
    if kind == "tile_pointwise" and cfg["BR"] * cfg["BC"] > 16384:
        return "tile block above 16384 elements"
    if kind == "tile_single":
        bc = max(16, _pow2(_sz(p.rsize, env)))
        if cfg["BR"] * bc > 32768:
            return "tile block above 32768 elements"
    if kind == "attention" and (cfg["BM"] < 16 or cfg["BN"] < 16 or cfg["BM"] > 256
                                or cfg["BN"] > 256):
        return "attention blocks must be between 16 and 256"
    if kind == "attention" and cfg["KV_CHUNK"]:
        ch = cfg["KV_CHUNK"]
        if not _is_pow2(ch) or ch < cfg["BN"]:
            return "KV_CHUNK must be 0 or a power of two of at least BN"
        want = decode_kv_chunk(_sz(p.j.size, env))
        if getattr(p, "deterministic", False) and (not want or ch % want):
            return (f"a deterministic attention splits {_sz(p.j.size, env)} keys only in leaves of "
                    f"{want} (decode_kv_chunk); a program runs a whole number of them")
        if kv_workspace_elems(p, env, cfg) >= 1 << 31:
            return "split KV workspace above 2^31 elements (offsets are 32 bit)"
    if kind == "contraction":
        if min(cfg["BM"], cfg["BN"], cfg["BK"]) < 16:
            return "tl.dot blocks must be at least 16"
        if cfg["SPLIT_K"] > MAX_SPLIT_K:
            return f"SPLIT_K above {MAX_SPLIT_K}"
        if getattr(p, "rfold", ()) and (cfg["SPLIT_K"] != 1 or cfg["BN"] % RFOLD_CHUNK):
            return "folded row reductions run one program along K with whole chunks of columns per tile"
        if cfg["SPLIT_K"] > 1 and getattr(p, "f64", False):
            return "a float64 contraction runs one program along K (the split K workspace is float32)"
        if cfg["SPLIT_K"] > 1 and getattr(p, "rsums", ()):
            return "a contraction with row sums runs one program along K"
        if cfg["SPLIT_K"] > 1 and getattr(p, "twins", ()) and not getattr(p, "kchunk", 0):
            return "a twin contraction splits K only along deterministic K chunks"
        if cfg["SPLIT_K"] > 1 and getattr(p, "deterministic", False):
            if not getattr(p, "kchunk", 0):
                return "split K is off for a kernel compiled deterministic"
            if cfg["SPLIT_K"] > -(-_sz(p.k.size, env) // p.kchunk):
                return "a deterministic K split runs at most one program per K chunk"
        if cfg["SPLIT_K"] > 1 and k_slots(p, env, cfg) * workspace_elems(p, env) >= 1 << 31:
            return "split K workspace above 2^31 elements (offsets are 32 bit)"
        # Triton keeps num_stages - 1 operand stages in shared memory (one without pipelining):
        # a lower bound of what the launch needs, so a config refused here can never launch
        # (16 x 128 x 64 at 4 stages: 110592 bytes against 101376 on sm_120, the Triton error).
        need = _stage_bytes(p, cfg) * max(1, cfg["num_stages"] - 1)
        if need > device_limits()[1]:
            return (f"{SMEM_REFUSAL} {need} bytes of shared memory, the GPU allows "
                    f"{device_limits()[1]} per program (fewer stages or smaller blocks)")
    return None


MAX_SPLIT_K = 16
# how check_config's shared memory refusal begins: ahead of time builds (rocm.py, nvaot.py) turn it
# into their target's shared memory code (TS882, TS888)
SMEM_REFUSAL = "operand stages need"


def workspace_elems(p, env: Dict[str, int]) -> int:
    """float32 elements of one split K partial: batch times M times N."""
    return _prod(p.batch, env) * _msize(p, env) * _sz(p.n.size, env)


def kv_all(p, env: Dict[str, int], cfg: Dict) -> bool:
    """True when a split KV launch runs every leaf of a row block in one program (KV_ALL): the
    program merges its leaves itself, with no workspace and no second kernel."""
    ch = cfg.get("KV_CHUNK")
    return bool(ch) and _sz(p.j.size, env) <= ch


# Masked attention whose rows carry interior runs (_dyn_inner) launches its kernel twice (RUNS 1 and
# 2, kernel/compiler.py's second launch, as a split K merge is): RUNS 2 runs the programs whose rows
# are all whole runs (every live key of the row in one run, lower.mask_live_ranges) with scores that
# never load the mask, so that compile holds no mask stage buffers; RUNS 1 runs the others as before.
# Each launch returns at once from the other's programs. Same blocks, same order, same scores.
WHOLE_RUNS = True


def _runs_plan(p) -> bool:
    """Whether an attention plan's kernel has the RUNS parameter and the whole run walk (WHOLE_RUNS):
    one score term with one row range and one interior run. Other kernels keep their source."""
    if getattr(p, "kind", None) != "attention" or len(p.terms) != 1:
        return False
    dlo, _ = getattr(p, "dyn", ((), ()))
    rlo, rhi = getattr(p, "dyn_in", ((), ()))
    return len(dlo) == 1 and len(rlo) == 1 and len(rhi) == 1


def whole_runs(p, cfg: Dict) -> bool:
    """True when an attention launch takes the two launches of WHOLE_RUNS: a plan with the whole run
    walk (_runs_plan), the interior walk (SPLIT) and no split KV, outside the policy invariant grid."""
    if not WHOLE_RUNS or not _runs_plan(p):
        return False
    return bool(cfg.get("SPLIT")) and not cfg.get("KV_CHUNK") and not getattr(p, "policy_invariant", False)


def kv_workspace_elems(p, env: Dict[str, int], cfg: Dict) -> int:
    """float32 elements of a split KV workspace: leaves x batch x query rows x terms x (BD + 2)."""
    if not cfg.get("KV_CHUNK") or kv_all(p, env, cfg):
        return 0
    bd, _ = _att_dims(p, env)
    nch = -(-_sz(p.j.size, env) // kv_leaf(p, env, cfg))
    return nch * _prod(p.batch, env) * att_rows(p, env) * len(p.terms) * (bd + 2)


_TICKETS: Dict = {}     # CUDA device index -> [int32 tensor of FUSE_TICKETS zeros, next free, regions]
_TICKETS_LOCK = None


def kv_tickets(p, env: Dict[str, int], cfg: Dict) -> int:
    """Device address of the zeroed int32 tickets of a fused split KV decode launch (one per batch
    entry and query block), or 0: no split, fusion off, an AMD plan, no room left, or the tickets
    would first be allocated inside a CUDA graph capture. Every launch leaves its tickets at zero.
    Each kernel plan and ticket count keeps its own region, so two different decodes never share
    tickets; the same launch run on two streams at once would (as its graph's workspace would)."""
    global _TICKETS_LOCK
    if not (FUSE_COMBINE and cfg.get("KV_CHUNK") and getattr(p, "fuse_combine", False)) or kv_all(p, env, cfg):
        return 0
    import threading
    import torch
    if _TICKETS_LOCK is None:
        _TICKETS_LOCK = threading.Lock()
    need = _prod(p.batch, env) * -(-att_rows(p, env) // cfg["BM"])
    try:
        dev = torch.cuda.current_device()
    except (RuntimeError, AssertionError):
        return 0
    with _TICKETS_LOCK:
        ent = _TICKETS.get(dev)
        if ent is None:
            if torch.cuda.is_current_stream_capturing():
                return 0
            ent = _TICKETS[dev] = [torch.zeros(FUSE_TICKETS, dtype=torch.int32, device=f"cuda:{dev}"), 0, {}]
        key = (id(p), need)
        off = ent[2].get(key)
        if off is None:
            if ent[1] + need > FUSE_TICKETS:
                return 0
            off = ent[2][key] = ent[1]
            ent[1] += -(-need // 4) * 4      # 16 byte aligned regions
        return ent[0].data_ptr() + 4 * off


# Split K contractions merge their partials in the main kernel (gen_contraction, FUSE): the last
# program of each output tile to store its partials adds every slot in the fixed order and runs the
# epilogue, so kern_splitk is not launched and the bits are the same. Measured 2026-12-06 on an L40S
# (scripts/bench_decode_gap.py decode block, graphed): the six split K launches of a Llama style
# block cost 1.6 to 2.2 us each plus a launch gap. SPLITK_MERGE = False keeps two launches
# (a measurement hook, not an environment switch since 2026-12-09: tests and benchmarks set it).
SPLITK_MERGE = True
SPLITK_TICKETS = 1 << 18      # int32 tickets per device (1 MiB), one per output tile and batch entry
_KTICKETS: Dict = {}          # CUDA device index -> [int32 tensor of SPLITK_TICKETS zeros, next free, regions]


def splitk_merge_on() -> bool:
    """Whether a split K contraction merges its partial sums in the main kernel (``SPLITK_MERGE``,
    default True; False keeps the separate merge kernel)."""
    return SPLITK_MERGE


def splitk_tickets(p, env: Dict[str, int], cfg: Dict, need: int) -> int:
    """Device address of the zeroed int32 tickets of a split K launch that merges in its main kernel
    (one per output tile and batch entry), or 0: no split, the switch off, no room left, or the
    tickets would first be allocated inside a CUDA graph capture. Every launch leaves its tickets at
    zero. Each kernel plan and tile count keeps its own region (as kv_tickets): the same launch run
    on two streams at once would share them, as its graph's workspace would."""
    global _TICKETS_LOCK
    if cfg.get("SPLIT_K", 1) <= 1 or not splitk_merge_on():
        return 0
    import threading
    import torch
    if _TICKETS_LOCK is None:
        _TICKETS_LOCK = threading.Lock()
    try:
        dev = torch.cuda.current_device()
    except (RuntimeError, AssertionError):
        return 0
    with _TICKETS_LOCK:
        ent = _KTICKETS.get(dev)
        if ent is None:
            if torch.cuda.is_current_stream_capturing():
                return 0
            ent = _KTICKETS[dev] = [torch.zeros(SPLITK_TICKETS, dtype=torch.int32, device=f"cuda:{dev}"), 0, {}]
            _resident.register(ent[0])   # Truestar's own: the OOM report groups it
        key = (id(p), need)
        off = ent[2].get(key)
        if off is None:
            if ent[1] + need > SPLITK_TICKETS:
                return 0
            off = ent[2][key] = ent[1]
            ent[1] += -(-need // 4) * 4      # 16 byte aligned regions
        return ent[0].data_ptr() + 4 * off


def launch_workspace_elems(p, env: Dict[str, int], cfg: Dict) -> int:
    """float32 workspace a launch needs: split K partials, split KV partials, or 0."""
    if p.kind == "contraction":
        if getattr(p, "rfold", ()):          # one program along K: the workspace holds chunk values
            return len(p.rfold) * _msize(p, env) * (_sz(p.n.size, env) // RFOLD_CHUNK)
        return k_slots(p, env, cfg) * workspace_elems(p, env)
    if p.kind == "attention":
        return kv_workspace_elems(p, env, cfg)
    return 0


# the enable_fp_fusion value every Truestar Triton launch passes (fingerprint/run.py records it;
# tests/test_fp_fusion_lint.py fails on a direct launch that does not pass it)
FP_FUSION = False


def _no_fusion(module, meta: Dict) -> Dict:
    """meta with enable_fp_fusion=False on every Triton launch.

    FP fusion lets the compiler contract a*b+c into one rounding (FMA) at will.
    With it on, changing BLOCK_K or tile shape can change which multiplies fuse,
    so bits depend on the autotuner.  Triton 3.7.1 defaults to on; 3.10 flips it
    off.  Pinning False everywhere removes both the block size dependence and the
    upgrade hazard.  Where an FMA is wanted, the kernel spells tl.fma explicitly.
    """
    meta = dict(meta, enable_fp_fusion=FP_FUSION)
    if getattr(module, "TS_PDL", False):
        # the module's kernels wait for the previous grid first (generate, opts pdl): launched with
        # programmatic dependent launch, a kernel starts while its predecessor drains
        meta["launch_pdl"] = True
    return meta


def split_k_epilogue(module, p, env: Dict[str, int], cfg: Dict, meta: Optional[Dict] = None):
    """(function, grid, meta) of the second pass of a split K or split KV launch, or None. `meta`:
    the main launch's (prepare): a split KV decode with FUSE merges in its main kernel, so None."""
    if meta is not None and meta.get("FUSE"):
        return None
    got = _split_k_epilogue(module, p, env, cfg)
    if got is None:
        return None
    return got[0], got[1], _no_fusion(module, got[2])


def _split_k_epilogue(module, p, env: Dict[str, int], cfg: Dict):
    """(function, grid, meta) of the second pass of a split K or split KV launch, or None."""
    if p.kind == "attention":
        if whole_runs(p, cfg):      # the whole run programs (WHOLE_RUNS): the same grid, RUNS 2
            nm = _cdiv(att_rows(p, env), cfg["BM"])
            nb = _prod(p.batch, env)
            bd, bcs = _att_dims(p, env)
            meta = dict(cfg, BD=bd, FUSE=0, KV_ALL=0, KV_LEAF=kv_leaf(p, env, cfg), RUNS=2,
                        **{f"BC{t}": b for t, b in enumerate(bcs)})
            return module.kern, ((nb, nm, 1) if cfg["LPT"] else (nm, nb, 1)), meta
        if not cfg.get("KV_CHUNK") or kv_all(p, env, cfg):
            return None
        import triton
        nm = triton.cdiv(att_rows(p, env), cfg["BM"])
        nb = _prod(p.batch, env)
        bd, _ = _att_dims(p, env)
        bdc = min(bd, COMBINE_BD)        # value columns per combine program (grid axis 2)
        meta = dict(BM=cfg["BM"], BD=bdc, BDW=bd, LPT=cfg["LPT"], KV_CHUNK=cfg["KV_CHUNK"],
                    KV_LEAF=kv_leaf(p, env, cfg), num_warps=4)
        return module.kern_splitkv, ((nb, nm, bd // bdc) if cfg["LPT"] else (nm, nb, bd // bdc)), meta
    if p.kind == "contraction" and getattr(p, "rfold", ()):
        meta = dict(BM=cfg["BM"], BN=cfg["BN"], GROUP=cfg["GROUP"], SPLIT_K=1, num_warps=4)
        return module.kern_rowfold, (_cdiv(_msize(p, env), cfg["BM"]), 1), meta
    if p.kind != "contraction" or cfg.get("SPLIT_K", 1) == 1:
        return None
    import triton
    tiles = triton.cdiv(_msize(p, env), cfg["BM"]) * triton.cdiv(_sz(p.n.size, env), cfg["BN"])
    meta = dict(BM=cfg["BM"], BN=cfg["BN"], GROUP=cfg["GROUP"], SPLIT_K=cfg["SPLIT_K"],
                num_warps=4)
    return module.kern_splitk, (tiles, _prod(p.batch, env)), meta


def work(p, env: Dict[str, int]) -> int:
    """Rough element operations of one launch, used to decide whether tuning is worth it."""
    if p.kind in triton_conv.KEYS:
        return triton_conv.work(p, env)
    kind = config_kind(p, env)
    if kind == "tile_pointwise":
        return _prod(p.rows, env) * (_sz(p.lane.size, env) if p.lane is not None else 1)
    if kind in ("tile_single", "tile_looped"):
        return _prod(p.rows, env) * _sz(p.rsize, env) * max(1, len(p.reduces))
    if kind == "contraction":
        return (_prod(p.batch, env) * _msize(p, env) * _sz(p.n.size, env)
                * _sz(p.k.size, env)) * len(_rights(p))
    c = sum(_sz(t.c.size, env) for t in p.terms) + _sz(p.d.size, env) * len(p.terms)
    return _prod(p.batch, env) * att_rows(p, env) * _sz(p.j.size, env) * c


# Below these, a launch takes microseconds and tuning cannot pay for itself.
WORTH_TUNING = {"tile_pointwise": 1 << 24, "tile_single": 1 << 24, "tile_looped": 1 << 24,
                "contraction": 1 << 32, "attention": 1 << 28}


# Kernel kinds whose result bits do not depend on the launch config (docs/KERNEL_IR.md 6b): a
# pointwise tile computes every element on its own. Reductions (tile_single, tile_looped) and
# attention change their summation or softmax rescaling order with the block sizes and warps, and
# a contraction's bits can follow its K walk (BK, KTAIL, SPLIT_K: a linear layer with a bias and
# K 64 gave other bits with BK 64 than with BK 32, see _acc_zero), so a config tuned by timing
# (which differs per GPU and per run) would change their bits. Its tile (BM, BN, warps, stages)
# never changed a bit in any sweep, so a contraction tunes the tile only (ORDER_FREE) and every
# choice is checked bitwise against the default. A pooling window computes each output on its own
# lane, a sequential loop over its taps (triton_conv._emit_window_reduce), so its BLOCK and warps
# never change a bit either (tests/test_tune_bits_rule.py). Since 2026-12-03 (R21-H4) these rules
# hold in every mode: the default mode times only order free parameters too.
CONFIG_FREE_KINDS = ("tile_pointwise", "window")


def bits_follow_config(p, env: Dict[str, int]) -> bool:
    """True when this launch's result bits can change with its launch config. A row reduction
    whose every sum is an order free sum (osum) has the same bits for every block size and warp
    count, so it is tuned even in deterministic mode (docs/ORDER_FREE_SUM.md). A max or min is
    exact and keeps that property; the one value it can leave order dependent is the sign of a
    zero maximum among +0 and -0 terms (documented there)."""
    if (p.kind == "tile" and p.reduces and any(r.op in ir.ORDER_FREE_OPS for r in p.reduces)
            and all(r.op in ir.ORDER_FREE_OPS + ("max", "min") for r in p.reduces)):
        return False
    if unrolled(p) and config_kind(p, env) == "tile_single":
        return False        # the order is written out in the source (unrolled)
    kind = config_kind(p, env)
    if kind == "contraction" and getattr(p, "fold", False):
        return True
    return kind not in CONFIG_FREE_KINDS


# Launch parameters that keep a loop shape's summation order. LPT only maps tiles to programs in
# another order, num_stages only changes how far ahead loads are issued, and BR only puts more
# independent rows in one program: none of them changes which values a reduction adds or the order
# it adds them in. Block sizes, warps, SPLIT and KV_CHUNK do (warps change tl.sum's tree). Measured
# in scripts/order_classes.py: 18 cases (attention causal, full and decode, softmax and layer norm,
# float16 and float32), every config of a grid, the parameters below never changed a bit. A kernel
# compiled deterministic tunes only these, from its default config, and its choice is checked
# bitwise against the default on the tuning inputs (kernel/compiler.py).
#
# A contraction keeps its K walk (BK, KTAIL, SPLIT_K) and tunes the output tile, the warps, the
# prefetch depth and the program order (REUSE_ORDER_FREE below: bit neutral over 72 configs, and
# again at K 64, N 16 where BK is not). A contraction with folded batch axes tunes its tile as well
# (FOLDED_TUNE_WORK): other tiles changed its bits on an L4 (K-01, tests/test_sm_aware.py), so there
# the order check keeps FOLDED_TILE. An implicit GEMM convolution walks its K (channels times taps)
# the way a contraction does, from the same opaque zero (codegen 10), so it tunes the same tile
# parameters on the default's BK (since 2026-12-03, R21-H4; before, the default mode timed its BK
# too and a deterministic convolution tuned nothing).
ORDER_FREE = {"attention": ("LPT", "num_stages"), "tile_single": ("BR",),
              "contraction": ("BM", "BN", "num_warps", "num_stages", "GROUP"),
              "conv": ("BM", "BN", "num_warps", "num_stages", "GROUP")}
_ORDER_VALUES = {"LPT": (True, False), "num_stages": (1, 2, 3, 4), "BR": (1, 2, 4, 8, 16, 32)}


def order_key(p, env: Dict[str, int], cfg: Dict) -> tuple:
    """The part of a launch config that decides the summation order: two configs with the same key
    give the same bits."""
    free = ORDER_FREE.get(config_kind(p, env), ())
    return tuple(sorted((k, repr(v)) for k, v in cfg.items() if k not in free))


# Contraction launch parameters a reused config may differ in (kernel/compiler.py _reuse): the
# output tile, the warps, the prefetch depth and the program order (measured bit neutral over 72
# configs, docs/KERNEL_IR.md 6b, and BM and num_stages again at K 64, N 16). The K walk is not:
# BK 64 against 32 at K 64, N 16 gave other bits on sm_120, so BK, KTAIL, SPLIT_K and every other
# key (LIB) must match the default.
REUSE_ORDER_FREE = ORDER_FREE["contraction"]


# ---- the K block of a half precision tensor core chain (kblock, 2026-12-06)
#
# A half precision contraction (float16 or bfloat16 operands, float32 accumulator, not the portable
# exact blocks) sums each output as ONE chain: ``acc = tl.dot(a, b, acc)`` per BK slab, from the
# opaque zero (_acc_zero), and Triton lowers each dot to tensor core steps of 16 along K that
# accumulate into acc in K order (mma m16n8k16 on sm_80 to sm_89). BK only says how many of those
# steps one loop trip issues, so two K blocks walk K with the same steps in the same order whenever
# neither has a masked tail (every slab full: K, and the deterministic K chunk, multiples of both).
# Measured 2026-12-06 on an A10G (sm_86, Triton 3.8.0): BK 16, 32, 64 and 128 with every BM, BN,
# warps and stages tried, bfloat16 and float16, row and column major operands, six shapes from the
# training benchmarks: 0 mismatching outputs. So such a pair is tuned like an order free one, and
# every pick that moves BK must ALSO give the default's bits on seeded check operands on this GPU in
# this process before it runs (kernel/compiler.py, the gate of folded tiles), else the default runs.
# The default config, and with it the reference bits, is unchanged. KBLOCK False turns it off.
KBLOCK = True
KBLOCK_GRID = {"half": ((64, 64, 32, 4, 2), (64, 64, 32, 4, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3),
                        (64, 64, 64, 8, 3), (128, 128, 32, 8, 3), (128, 64, 64, 4, 3), (64, 128, 64, 4, 2),
                        (64, 64, 32, 4, 4), (128, 128, 64, 8, 2))}
KBLOCK_CANDIDATES_MAX = 7
KBLOCK_TUNE_WORK = 1 << 28   # multiply adds from which a half precision chain is searched (worth_tuning)


def kblock_tune() -> bool:
    """KBLOCK (default True): half precision chains may tune their K block, checked bitwise."""
    return bool(KBLOCK)


def _full_slabs(p, env: Dict[str, int], bk: int) -> bool:
    """Every K slab of BK is full: K (and the deterministic K chunk) a multiple of BK."""
    K = _sz(p.k.size, env)
    if not isinstance(K, int) or bk < 16 or K % bk:
        return False
    ch = getattr(p, "kchunk", 0) or 0
    return not ch or ch % bk == 0


def same_k_chain(p, env: Dict[str, int], a: Dict, b: Dict) -> bool:
    """True when configs a and b of a half precision contraction differ only in order free keys and
    BK, and both walk K as the same chain of tensor core steps (see KBLOCK_GRID): full slabs only,
    one program along K or the deterministic K chunks."""
    if not kblock_tune() or p.kind != "contraction" or getattr(p, "portable", False) \
            or getattr(p, "f64", False) or _contraction_class(p) != "half":
        return False
    free = set(ORDER_FREE["contraction"]) | {"BK", "KTAIL"}
    if any(a.get(k_) != b.get(k_) for k_ in set(a) | set(b) if k_ not in free):
        return False
    if a.get("SPLIT_K", 1) != 1 and not getattr(p, "kchunk", 0):
        return False        # a default mode split cuts K at whole BK blocks: BK sets the order there
    return _full_slabs(p, env, a["BK"]) and _full_slabs(p, env, b["BK"])


def same_order(p, env: Dict[str, int], a: Dict, b: Dict) -> bool:
    """True when configs a and b sum every output in the same order: the same order key, or the
    same tensor core chain with another K block (same_k_chain)."""
    return order_key(p, env, a) == order_key(p, env, b) or same_k_chain(p, env, a, b)


def moves_kblock(p, env: Dict[str, int], cfg: Dict) -> bool:
    """True when cfg takes another K block than the default (a same_k_chain pick): its bits are
    checked on seeded operands before it runs."""
    return p.kind == "contraction" and cfg.get("BK") != default_config(p, env).get("BK")


def reuse_key(cfg: Dict) -> tuple:
    """The part of a contraction config a reused launch must share with the default."""
    return tuple(sorted((k, repr(v)) for k, v in cfg.items() if k not in REUSE_ORDER_FREE))


def order_candidates(p, env: Dict[str, int]) -> List[Dict]:
    """The default config and every valid config that differs from it only in ORDER_FREE parameters
    (the search space of every kernel whose bits follow its config, in every mode), default first."""
    import itertools
    d = default_config(p, env)
    kind = config_kind(p, env)
    if kind == "contraction":
        # the tiles of the timing grid on the default's K walk (a product of every free value would
        # be thousands of configs). A contraction with folded batch axes tunes them only with
        # folded_tune(): other tiles changed its bits on an L4 (K-01, tests/test_sm_aware.py), and
        # the order check keeps FOLDED_TILE wherever a tile does
        if getattr(p, "fold", False) and not folded_tune():
            return [d]
        out = [d]
        if getattr(p, "fold", False) and m_bucket(_msize(p, env)) is None and frozen_walk_applies(p, env):
            # the measured tile of this row count first (no split K; the order check still decides)
            h = _fit_walk(p, dict(_contraction_heuristic(p, env), **frozen_walk(p, env), SPLIT_K=1))
            if h != d and check_config(p, env, h) is None and order_key(p, env, h) == order_key(p, env, d):
                out.append(h)
        tiles = _prune_contraction(p, env, [_cfg(*g) for g in CONTRACTION_GRID[_contraction_class(p)]])
        for t in tiles:
            c = _fit_walk(p, dict(d, BM=t["BM"], BN=t["BN"], num_warps=t["num_warps"],
                                  num_stages=t["num_stages"]))
            if c not in out and check_config(p, env, c) is None and order_key(p, env, c) == order_key(p, env, d):
                out.append(c)
        # the K block of a half precision chain (same_k_chain): tiles with their own BK
        grid = KBLOCK_GRID.get(_contraction_class(p), ())
        if grid and same_k_chain(p, env, d, d):
            added = 0
            for t in _prune_contraction(p, env, [_cfg(*g) for g in grid], cap=len(grid)):
                c = _fit_walk(p, dict(d, BM=t["BM"], BN=t["BN"], BK=t["BK"], num_warps=t["num_warps"],
                                      num_stages=t["num_stages"]))
                if added < KBLOCK_CANDIDATES_MAX and c not in out and check_config(p, env, c) is None \
                        and same_k_chain(p, env, d, c):
                    out.append(c)
                    added += 1
        return out
    if kind == "conv":
        # the tuner's tiles (triton_conv.candidates) on the default's K block
        out = [d]
        for t in triton_conv.candidates(p, env)[1:]:
            c = dict(d, BM=t["BM"], BN=t["BN"], num_warps=t["num_warps"], num_stages=t["num_stages"])
            if c not in out and check_config(p, env, c) is None and order_key(p, env, c) == order_key(p, env, d):
                out.append(c)
        return out
    free = ORDER_FREE.get(kind, ())
    out = [d]
    for combo in itertools.product(*(_ORDER_VALUES[k] for k in free)):
        c = dict(d, **dict(zip(free, combo)))
        if c not in out and check_config(p, env, c) is None:
            out.append(c)
    return out


def worth_tuning(p, env: Dict[str, int]) -> bool:
    """True when a launch does enough work for tuning to pay, against the family's threshold.

    Args:
        p: the plan.
        env: the symbolic sizes.

    Returns:
        Whether to tune.
    """
    if p.kind in triton_conv.KEYS:
        return work(p, env) >= triton_conv.WORTH_TUNING[p.kind]
    if p.kind == "contraction" and getattr(p, "fold", False) and folded_tune():
        # its default is the conservative FOLDED_TILE at every row count, far from the tuned speed
        # of a long folded row count (FOLDED_TUNE_WORK)
        return work(p, env) >= FOLDED_TUNE_WORK
    if p.kind == "contraction" and not getattr(p, "fold", False):
        d = default_config(p, env)
        if same_k_chain(p, env, d, d):
            # a half precision chain may move its K block (KBLOCK_GRID): its default's BK is often
            # far from this GPU's best at any size worth a search (the products of a 2048 token
            # transformer step have 2^29 to 2^31 multiply adds)
            return work(p, env) >= KBLOCK_TUNE_WORK
    return work(p, env) >= WORTH_TUNING[config_kind(p, env)]


def prepare(module, k: Kernel, p, env: Dict[str, int], config: Optional[Dict] = None,
            tickets: bool = True):
    """As _prepare, with enable_fp_fusion=False added to every launch. tickets=False: a split KV
    decode never merges in its main kernel (callers without torch tensors; two launches)."""
    fn, grid, extra, meta = _prepare(module, k, p, env, config, tickets)
    return fn, grid, extra, _no_fusion(module, meta)


def _cdiv(a: int, b: int) -> int:
    """Ceiling division of two ints, the value triton.cdiv gives (a launch plan needs no Triton)."""
    return -(-a // b)


def _prepare(module, k: Kernel, p, env: Dict[str, int], config: Optional[Dict] = None,
             tickets: bool = True):
    """Everything about a launch that depends only on sizes: (function, grid, extra int args,
    meta kwargs). The caller passes pointers, then strides, symbol values and the extra args.
    config is a launch config (see candidates); None uses default_config."""
    cfg = default_config(p, env) if config is None else portable_pin(p, config)
    why = check_config(p, env, cfg)
    if why is not None:
        raise ValueError(f"[TS2212] invalid launch config {cfg!r}: {why}")
    if p.kind in triton_conv.KEYS:
        return triton_conv.prepare(module, k, p, env, cfg)
    kind = config_kind(p, env)
    sz = lambda s: _sz(s, env)  # noqa: E731
    if p.kind == "tile":
        rows = _prod(p.rows, env)
        lanes = sz(p.lane.size) if p.lane is not None else 1
        if getattr(module, "TS_HALF_TABLES", None):
            from . import halftable    # the tables' device addresses follow ROWS and LANES
            tables = halftable.triton_addresses(module)
            kind_extra = lambda e: e + tables  # noqa: E731
        else:
            kind_extra = lambda e: e  # noqa: E731
        if kind == "tile_pointwise":
            br, bc = cfg["BR"], cfg["BC"]
            grid = (_cdiv(rows, br), _cdiv(lanes, bc))
            if flat_lanes(p) is not None:       # one flat program per BR * BC elements
                grid = (_cdiv(rows * lanes, br * bc), 1)
            return module.kern, grid, kind_extra([rows, lanes]), dict(BR=br, BC=bc,
                                                                      num_warps=cfg["num_warps"])
        if kind == "tile_single":
            bc = max(16, _pow2(sz(p.rsize)))
            br = cfg["BR"]
            return (module.kern, (_cdiv(rows, br), 1), kind_extra([rows, lanes]),
                    dict(BR=br, BC=bc, num_warps=cfg["num_warps"]))
        nj = getattr(module, "TS_WIDE_NJ", 0)
        if nj:
            # the wide program writes out the sums of the row program at its default config
            if (cfg["BC"], cfg["num_warps"]) != (WIDE_TREE_BC, WIDE_TREE_WARPS):
                raise ValueError(f"[TS2212] invalid launch config {cfg!r}: a wide column sum writes out "
                                 f"the sums of BC {WIDE_TREE_BC} and {WIDE_TREE_WARPS} warps")
            order = wide_thread_order()
            if order is None:   # kernel/compiler.py runs the row program (rows_art) on such a release
                raise ValueError("[TS2212] a wide column sum needs a Triton release whose order of a "
                                 f"thread's terms is known (WIDE_THREAD_ORDER: {sorted(WIDE_THREAD_ORDER)})")
            if rows >= WIDE_MANY_ROWS:
                nj = max(nj, WIDE_NJ_MANY)  # NJ only sets the block width: each column's tree is fixed
            return (module.kern_loop, (_cdiv(rows, nj), 1), kind_extra([rows, lanes]),
                    dict(BR=1, BC=cfg["BC"], NJ=nj, THREAD_ORDER=_ORDER_CODE[order], num_warps=WIDE_LAUNCH_WARPS))
        return (module.kern_loop, (_cdiv(rows, looped_rows(p)), 1), kind_extra([rows, lanes]),
                dict(BR=1, BC=cfg["BC"], num_warps=cfg["num_warps"]))
    if p.kind == "contraction":
        M, N = _msize(p, env), sz(p.n.size)
        nb = _prod(p.batch, env)
        tiles = _cdiv(M, cfg["BM"]) * _cdiv(N, cfg["BN"])
        if getattr(p, "rsums", ()):     # the row sum programs (gen_contraction)
            tiles += _cdiv(M, cfg["BM"])
        split = cfg["SPLIT_K"]
        if getattr(p, "kchunk", 0) and getattr(p, "fuse_splitk", False):     # the kernel takes tk_addr and FUSE
            tk = splitk_tickets(p, env, cfg, tiles * nb) if tickets else 0
            return module.kern, (tiles, nb, split), [tk], dict(cfg, FUSE=1 if tk else 0)
        return module.kern, (tiles, nb, split), [], dict(cfg)
    NI = att_rows(p, env)
    nb = _prod(p.batch, env)
    bd, bcs = _att_dims(p, env)
    nm = _cdiv(NI, cfg["BM"])
    nch = _cdiv(sz(p.j.size), cfg["KV_CHUNK"]) if cfg["KV_CHUNK"] else 1
    grid = (nb, nm, nch) if cfg["LPT"] else (nm, nb, nch)
    tk = kv_tickets(p, env, cfg) if tickets else 0
    meta = dict(cfg, BD=bd, FUSE=1 if tk else 0, KV_ALL=1 if kv_all(p, env, cfg) else 0,
                KV_LEAF=kv_leaf(p, env, cfg), **({"RUNS": 1 if whole_runs(p, cfg) else 0} if _runs_plan(p) else {}),
                **{f"BC{t}": b for t, b in enumerate(bcs)})
    return module.kern, grid, [tk], meta
