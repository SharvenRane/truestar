"""Tensor parallel linear layers on one fixed reduction tree: the same bits at every GPU count, at GEMM speed.

Author: Sharven Rane, 2026-12-09. Roadmap 06-03 (the fused tensor parallel tree kernel).

tree.py proves the idea with an exact leaf (one IEEE multiply per product and a pairwise tree down to
single products): bitwise on every device, and 7x to 170x slower than F.linear per layer. This module
keeps a canonical tree above the leaf and makes the leaf a tensor core dot, so a sharded layer costs
what a plain GEMM costs and its bits still do not depend on how many GPUs share it.

The canonical tree of one output element (it depends on the full, unsharded reduction length K only):

* K is cut into G equal contiguous groups (``groups``, a power of two, default 8). A group sum is one
  float32 accumulator from zero over the group's features in steps of BK (``BK``, fixed per input
  dtype) through ``tl.dot``: the same instructions in the same order for an output element whatever
  M, N, the tile shape or the grid (tests/test_treedot.py runs every tile against every other).
* The G group sums are cut into B blocks (``blocks``, a power of two dividing G). A block root is the
  pairwise tree of its groups in float32, rounded once to the exchange dtype (``exchange``: float32
  by default, which rounds nothing; bfloat16 or float16 send half the bytes between GPUs).
* The B block roots are added by the pairwise tree in float32, the bias after them, then one rounding
  to the output dtype.

A row layer at ``tp`` ranks (tp a power of two dividing B) gives rank r the input features of blocks
r B / tp to (r + 1) B / tp - 1: its pairwise tree over them is an aligned subtree of the canonical tree,
so the ranks' entries, gathered in rank order, finish the same tree with the same additions in the
same order. The arithmetic of that finish is Truestar's own kernel (``finish``); NCCL only moves the
bytes (an all gather, or an all to all and an all gather for large outputs), so no collective adds
anything. A column layer splits the output features: each rank runs the full canonical tree for its
columns, which are bitwise the columns of the one GPU layer because an element's bits do not depend
on N. So tp = 1, 2, 4, ... up to B give bitwise the same outputs (and tp = 1 is the plain one GPU
layer on this tree), checked against a float64 reference within a derived bound (``check_linear``).

Entries per rank: with a float32 exchange a rank merges its groups into one root (``parts`` 1); with a
16 bit exchange it sends one rounded root per block it holds while it holds 2 blocks or fewer, and from
4 blocks up the float32 root of its blocks (the canonical tree's own intermediate: 4 bytes per output
instead of 2 per block). ``split`` (small outputs, decode) sends
one float32 sum per group instead so the GEMM grid has G / tp times more programs; the finish then
walks the in block levels and the rounding itself. Every choice gives the same bits.

A whole layer at many rows (``pieces``) runs as G / 2 entries of two groups each and the finish kernel,
which is the tree a tp = G / 2 row layer walks on one GPU: a program that holds 4 or more partial sums
needs a slower tile, one that holds 2 does not. Same bits again.

The gate and up projections of a gated MLP run as one column GEMM over an interleaved weight (columns
in runs of ``HALF`` gate then ``HALF`` up features) whose epilogue applies silu(gate) * up in float32
and rounds once (``gated``): one launch, no gate or up tensor in memory.

Codes: TS1102 (a layer or layout the tree cannot split). ``check_linear`` and ``check_gated`` return
the worst error over its float64 radius and a pass flag (radius ratio at most 1).
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch

HALF = 32                      # gate / up interleave run of the gated column GEMM
BK = {torch.bfloat16: 32, torch.float16: 32, torch.float32: 32}
DTYPES = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
TL = {"bf16": "tl.bfloat16", "fp16": "tl.float16", "fp32": "tl.float32"}
# tile configs (BM, BN, warps, stages): only the speed changes with them, never a bit (tested)
TILES = {"small": (16, 64, 4, 4), "mid": (64, 128, 4, 4), "large": (128, 128, 8, 3), "deep": (64, 128, 8, 3)}
# Study tiles (never picked by default): a wider K step per loop iteration, for 16 bit inputs (float32
# keeps its own K step). One tl.dot over BK = 64 is the tensor core's k16 steps chained into the same
# accumulator in the same order as two BK = 32 dots, so the bits are expected to stay; tests/test_treedot.py and scripts/tree_tile_study.py check every
# one against the default before any is used (BK_TILE gives a tile's own K step).
TILES.update({"large_k64": (128, 128, 8, 3), "mid_k64": (64, 128, 4, 3), "deep_k64": (64, 128, 8, 3),
              "wide_k64": (128, 256, 8, 3)})
# Study tiles for many rows (never picked by default): deeper pipeline, taller, smaller.
TILES.update({"deep_s4": (64, 128, 8, 4), "tall": (128, 64, 8, 3), "sq64": (64, 64, 4, 4),
              "mid_s3": (64, 128, 4, 3)})
PIECES_MIN_M = 256   # a whole layer from this many rows runs in pieces (see the module text)
BK_TILE = {"large_k64": 64, "mid_k64": 64, "deep_k64": 64, "wide_k64": 64}


class TreeDotError(ValueError):
    """TS1102: a layer or layout the canonical tree cannot split."""

    code = "TS1102"


def _pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _log2(n: int) -> int:
    return n.bit_length() - 1


@dataclass(frozen=True)
class Canon:
    """The canonical tree of one reduction axis: ``groups`` G, ``blocks`` B, ``exchange`` dtype."""

    groups: int = 8
    blocks: int = 8
    exchange: torch.dtype = torch.float32

    def validate(self, k: int, tp: int = 1, name: str = "") -> int:
        """The group size of a reduction length k; raises TS1102 when k or tp does not split."""
        g, b = self.groups, self.blocks
        if not (_pow2(g) and _pow2(b) and g % b == 0):
            raise TreeDotError(f"[TS1102] {name}: groups {g} and blocks {b} must be powers of two, blocks dividing groups")
        if k % g:
            raise TreeDotError(f"[TS1102] {name}: {k} reduction features do not cut into {g} equal groups")
        if not (_pow2(tp) and b % tp == 0):
            raise TreeDotError(f"[TS1102] {name}: tp={tp} must be a power of two dividing the {b} blocks")
        return k // g

    @property
    def per_block(self) -> int:
        """Groups in one block."""
        return self.groups // self.blocks

    @property
    def rounds(self) -> bool:
        """Whether a block root is rounded (a 16 bit exchange)."""
        return self.exchange != torch.float32


# ----------------------------------------------------------------------------- kernel sources


def _gemm_source(cfg: tuple) -> str:
    (eg, per_block, rnd, in_t, store_t, bias, gated, even, scat, bm, bn, bk, ieee) = cfg
    ln = []
    w = ln.append
    w("import triton\nimport triton.language as tl\n")
    w("@triton.jit")
    w("def tdot(a_ptr, b_ptr, bias_ptr, o_ptr, M, N, gs, sam, sak, sbk, sbn, ldo, soe, R, P, GM: tl.constexpr):")
    w(f"    BM: tl.constexpr = {bm}")
    w(f"    BN: tl.constexpr = {bn}")
    w(f"    BK: tl.constexpr = {bk}")
    w("    pid = tl.program_id(0)")
    w("    e = tl.program_id(1)")
    w("    npm = tl.cdiv(M, BM)")
    w("    npn = tl.cdiv(N, BN)")
    w("    width = GM * npn")
    w("    first = (pid // width) * GM")
    w("    gsz = tl.minimum(npm - first, GM)")
    w("    pm = first + (pid % width) % gsz")
    w("    pn = (pid % width) // gsz")
    w("    rm = pm * BM + tl.arange(0, BM)")
    w("    rn = pn * BN + tl.arange(0, BN)")
    w("    ra = tl.where(rm < M, rm, 0).to(tl.int64)")
    w("    rb = tl.where(rn < N, rn, 0).to(tl.int64)")
    w("    rk = tl.arange(0, BK)")
    w("    pa = a_ptr + ra[:, None] * sam + rk[None, :] * sak")
    w("    pb = b_ptr + rk[:, None] * sbk + rb[None, :] * sbn")
    w(f"    kb = (e * {eg}).to(tl.int64) * gs")
    prec = ", input_precision='ieee'" if ieee else ""
    for j in range(eg):
        w("    acc = tl.zeros((BM, BN), dtype=tl.float32)")
        w(f"    k0 = kb + {j} * gs")
        w("    for kk in range(0, gs, BK):")
        if even:
            w("        a = tl.load(pa + (k0 + kk) * sak)")
            w("        b = tl.load(pb + (k0 + kk) * sbk)")
        else:
            w("        km = (kk + rk) < gs")
            w("        a = tl.load(pa + (k0 + kk) * sak, mask=km[None, :], other=0.0)")
            w("        b = tl.load(pb + (k0 + kk) * sbk, mask=km[:, None], other=0.0)")
        w(f"        acc = tl.dot(a, b, acc{prec})")
        # push group j into the pairwise counter; a subtree that becomes one whole block is rounded once
        w("    x = acc")
        size = 1
        if rnd and per_block == 1:
            w(f"    x = x.to({rnd}).to(tl.float32)")
        lvl = 0
        while (j >> lvl) & 1:
            w(f"    x = s{lvl} + x")
            lvl += 1
            size *= 2
            if rnd and size == per_block:
                w(f"    x = x.to({rnd}).to(tl.float32)")
        if j < eg - 1:
            w(f"    s{lvl} = x")
    if bias:
        w("    x = x + tl.load(bias_ptr + rb).to(tl.float32)[None, :]")
    if gated:
        # columns in runs of HALF gate then HALF up features: [BM, BN / 2H, 2, H] -> gate, up
        w(f"    x4 = tl.reshape(x, (BM, BN // {2 * HALF}, 2, {HALF}))")
        w("    x4 = tl.permute(x4, (0, 1, 3, 2))")
        w("    g, u = tl.split(x4)")
        w("    y = (g / (1.0 + tl.exp(-g))) * u")
        w(f"    y = tl.reshape(y, (BM, BN // 2))")
        w(f"    cn = pn * (BN // 2) + tl.arange(0, BN // 2)")
        w(f"    mask = (rm[:, None] < M) & (cn[None, :] < N // 2)")
        w(f"    tl.store(o_ptr + rm.to(tl.int64)[:, None] * ldo + cn[None, :], y.to({store_t}), mask=mask)")
    else:
        w("    mask = (rm[:, None] < M) & (rn[None, :] < N)")
        if scat:
            # rows of destination rank d = m // R go to [d, P, R, N]: the all to all's send layout
            w("    rr = rm.to(tl.int64)")
            w("    off = ((rr // R) * P + e) * R * N + (rr % R) * N")
            w(f"    tl.store(o_ptr + off[:, None] + rn[None, :], x.to({store_t}), mask=mask)")
        else:
            w(f"    tl.store(o_ptr + e.to(tl.int64) * soe + rm.to(tl.int64)[:, None] * ldo + rn[None, :], "
              f"x.to({store_t}), mask=mask)")
    return "\n".join(ln) + "\n"


def _finish_source(cfg: tuple) -> str:
    """Sum n entries [n, L] (rank order) by the canonical tree's upper levels: runs of ``inner``
    entries make one block (pairwise in float32, rounded once to the exchange type when ``rnd``),
    then the pairwise tree over the blocks, then the bias (column index = position mod N), then the
    output type."""
    (n, inner, rnd, in_t, out_t, bias, blk) = cfg
    ln = []
    w = ln.append
    w("import triton\nimport triton.language as tl\n")
    w("@triton.jit")
    w("def fin(e_ptr, bias_ptr, o_ptr, L, N, se):")
    w(f"    BLK: tl.constexpr = {blk}")
    w("    pid = tl.program_id(0)")
    w("    off = pid.to(tl.int64) * BLK + tl.arange(0, BLK)")
    w("    m = off < L")
    for i in range(n):
        w(f"    v{i} = tl.load(e_ptr + {i} * se + off, mask=m, other=0.0).to(tl.float32)")
    vals = [f"v{i}" for i in range(n)]
    tmp = [0]

    def ptree(names):
        while len(names) > 1:
            nxt = []
            for i in range(0, len(names) - 1, 2):
                t = f"t{tmp[0]}"
                tmp[0] += 1
                w(f"    {t} = {names[i]} + {names[i + 1]}")
                nxt.append(t)
            if len(names) % 2:
                nxt.append(names[-1])
            names = nxt
        return names[0]

    blocks = []
    for b in range(0, n, inner):
        r = ptree(vals[b:b + inner])
        if rnd and inner > 1:
            w(f"    {r} = {r}.to({rnd}).to(tl.float32)")
        blocks.append(r)
    y = ptree(blocks)
    if bias:
        w(f"    {y} = {y} + tl.load(bias_ptr + off % N, mask=m, other=0.0).to(tl.float32)")
    w(f"    tl.store(o_ptr + off, {y}.to({out_t}), mask=m)")
    return "\n".join(ln) + "\n"


_KERNELS: Dict[tuple, object] = {}
_LOCK = threading.Lock()   # ranks as threads compile the same kernel at once


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") not in ("", "0")


def _load(kind: str, cfg: tuple, src, attr: str):
    """The kernel for cfg; src() builds its source only the first time (a hot call costs one lookup)."""
    key = (kind, cfg, _interpreting())
    k = _KERNELS.get(key)
    if k is not None:
        return k
    with _LOCK:
        return _load_locked(kind, cfg, src(), attr, key)


def _load_locked(kind: str, cfg: tuple, src: str, attr: str, key: tuple):
    k = _KERNELS.get(key)
    if k is None:
        from ..kernel.compiler import _load_module, cache_dir

        tag = hashlib.sha256(src.encode()).hexdigest()[:16]
        d = Path(cache_dir()) / "treedot"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"ts_{kind}_{tag}.py"
        if not (path.exists() and path.read_text(encoding="utf-8") == src):
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(src, encoding="utf-8")
            os.replace(tmp, path)
        k = getattr(_load_module(path, f"ts_{kind}_{tag}"), attr)
        _KERNELS[key] = k
    return k


def _tile(m: int, eg: int, tile: Optional[str]) -> Tuple[int, int, int, int]:
    """A tile by rows and by how many partial sums a program holds (log2 of its groups per entry)."""
    if tile is None:
        # measured on A10G at d 4096, ffn 14336: mid is the fastest wherever a program holds 1 or 2
        # partial sums; with 4 or more, 4 warps over a 64 x 128 tile spill (7x to 30x slower), deep does not
        tile = "small" if m <= 16 else ("mid" if eg <= 2 else "deep")
    return TILES[tile]


# ----------------------------------------------------------------------------- launches


def gemm(a: torch.Tensor, w: torch.Tensor, canon: Canon, *, local_groups: Optional[int] = None,
         parts: int = 1, bias: Optional[torch.Tensor] = None, gated: bool = False,
         out_dtype: Optional[torch.dtype] = None, scatter: int = 0, tile: Optional[str] = None,
         out: Optional[torch.Tensor] = None, pieces: Optional[int] = None) -> torch.Tensor:
    """a [M, Kl] times w [N, Kl]^T on the canonical tree, Kl = local_groups * group size.

    With ``local_groups`` equal to canon.groups (the default) this is a whole layer: every group, the
    block roundings and the bias, out_dtype [M, N] (or [M, N / 2] when ``gated``). Fewer local groups
    is a row rank's piece: ``parts`` entries, each the tree root of local_groups / parts consecutive
    groups, float32 unless an entry is exactly one block of a 16 bit exchange (then rounded to it),
    as [parts, M, N]; with ``scatter`` = tp in the all to all send layout [tp, parts, ceil(M / tp), N].
    ``pieces`` (whole layers only): the layer as that many entries and the finish kernel, the same bits;
    None picks G / 2 from PIECES_MIN_M rows when no tile is named, else 1.
    """
    m, kl = a.shape
    n = w.shape[0]
    lg = canon.groups if local_groups is None else local_groups
    if kl % lg or n == 0:
        raise TreeDotError(f"[TS1102] {kl} local features do not cut into {lg} groups")
    gs = kl // lg
    if not (_pow2(parts) and lg % parts == 0):
        raise TreeDotError(f"[TS1102] parts {parts} must be a power of two dividing {lg} local groups")
    eg = lg // parts
    whole = lg == canon.groups and parts == 1
    rnd = TL[DTYPES[canon.exchange]] if canon.rounds and eg >= canon.per_block else None
    if whole:
        store = out_dtype or a.dtype
    elif rnd and eg == canon.per_block:
        store = canon.exchange
    else:
        store = torch.float32
    if gated and (not whole or n % (2 * HALF)):
        raise TreeDotError(f"[TS1102] a gated GEMM needs the whole tree and a width divisible by {2 * HALF}")
    if pieces is None:
        pieces = lg // 2 if (whole and not gated and tile is None and lg >= 4 and m >= PIECES_MIN_M) else 1
    if pieces > 1:
        if not whole or gated or not (_pow2(pieces) and lg % pieces == 0):
            raise TreeDotError(f"[TS1102] pieces {pieces}: a whole, not gated layer, a power of two dividing {lg} groups")
        ents = gemm(a, w, canon, local_groups=lg, parts=pieces, tile=tile)
        return finish(ents, pieces, canon, lg // pieces, ncols=n, bias=bias, out_dtype=store, out=out)
    bm, bn, warps, stages = _tile(m, eg, tile)
    tk = BK_TILE.get(tile or "")
    if gated and bn % (2 * HALF):
        bn = 2 * HALF
    bk = BK[a.dtype]
    if tk and gs % tk == 0 and a.dtype != torch.float32:
        # 16 bit inputs only: a float32 dot runs in ieee mode, where one wide dot is not the narrow
        # dots chained (a 4x A10G run of the tile test differed at float32, (1, 256, 128))
        bk = tk
    cfg = (eg, canon.per_block, rnd, TL[DTYPES[a.dtype]], TL[DTYPES[store]], bias is not None, gated,
           gs % bk == 0, scatter > 0, bm, bn, bk, a.dtype == torch.float32)
    k = _load("gemm", cfg, lambda: _gemm_source(cfg), "tdot")
    ncols = n // 2 if gated else n
    rows = -(-m // scatter) if scatter else m
    if out is None:
        if whole:
            out = torch.empty((m, ncols), dtype=store, device=a.device)
        elif scatter:
            out = torch.empty((scatter, parts, rows, n), dtype=store, device=a.device)
        else:
            out = torch.empty((parts, m, n), dtype=store, device=a.device)
    if m == 0:
        return out
    grid = (_cdiv(m, bm) * _cdiv(n, bn), parts)
    k[grid](a, w, bias if bias is not None else a, out, m, n, gs, a.stride(0), a.stride(1), w.stride(1), w.stride(0),
            ncols if (whole or not scatter) else 0, m * n, rows, parts, 8, num_warps=warps, num_stages=stages,
            enable_fp_fusion=False)
    return out


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def finish(entries: torch.Tensor, n_entries: int, canon: Canon, entry_groups: int, *, ncols: int,
           bias: Optional[torch.Tensor] = None, out_dtype: torch.dtype = torch.bfloat16,
           out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The upper levels of the canonical tree over ``n_entries`` entries in rank order (entries
    [n_entries, ...], each the root of ``entry_groups`` consecutive groups), plus the bias, as
    out_dtype with the entries' trailing shape."""
    length = entries[0].numel()
    inner = max(1, canon.per_block // entry_groups)
    rnd = TL[DTYPES[canon.exchange]] if (canon.rounds and inner > 1) else None
    blk = 1024
    cfg = (n_entries, inner, rnd, TL[DTYPES[entries.dtype]], TL[DTYPES[out_dtype]], bias is not None, blk)
    k = _load("finish", cfg, lambda: _finish_source(cfg), "fin")
    if out is None:
        out = torch.empty(entries.shape[1:], dtype=out_dtype, device=entries.device)
    if length:
        k[(_cdiv(length, blk),)](entries, bias if bias is not None else entries, out, length, ncols,
                                       entries[0].numel() if entries.dim() > 1 else 1, num_warps=4,
                                       enable_fp_fusion=False)
    return out


def interleave_gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """[F, K] gate and up weights -> [2F, K] in runs of HALF gate rows then HALF up rows (F % HALF == 0)."""
    f, k = gate.shape
    if f % HALF:
        raise TreeDotError(f"[TS1102] gated width {f} is not a multiple of {HALF}")
    return torch.stack([gate.reshape(f // HALF, HALF, k), up.reshape(f // HALF, HALF, k)], 1).reshape(2 * f, k)


# ----------------------------------------------------------------------------- moving bytes


class Mover:
    """How a row layer's entries reach every rank: ``gather`` [n, ...] -> [tp * n, ...] in rank
    order, ``exchange`` the all to all of [tp, ...] blocks. Only bytes move."""

    tp = 1
    rank = 0

    def gather(self, t: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Every rank's t, in rank order, into out."""
        raise NotImplementedError

    def exchange(self, send: torch.Tensor, recv: torch.Tensor) -> torch.Tensor:
        """The all to all: block r of send goes to rank r, block r of recv came from rank r."""
        raise NotImplementedError


class NcclMover(Mover):
    """A torch.distributed process group (NCCL on GPUs): all_gather_into_tensor and all_to_all_single,
    which copy bytes and never add."""

    def __init__(self, group=None) -> None:
        import torch.distributed as dist

        self.dist = dist
        self.group = group
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)

    def gather(self, t, out, async_op: bool = False):
        """all_gather_into_tensor of t into out; with async_op the work handle, else out."""
        work = self.dist.all_gather_into_tensor(out, t.contiguous(), group=self.group, async_op=async_op)
        return work if async_op else out

    def exchange(self, send, recv, async_op: bool = False):
        """all_to_all_single of send into recv; with async_op the work handle, else recv."""
        work = self.dist.all_to_all_single(recv, send, group=self.group, async_op=async_op)
        return work if async_op else recv


# ----------------------------------------------------------------------------- layers


def row_entries(canon: Canon, tp: int, split: bool) -> Tuple[int, int]:
    """(parts per rank, groups per entry) of a row layer at tp."""
    lg = canon.groups // tp
    if split:
        return lg, 1
    held = canon.blocks // tp
    # a 16 bit exchange sends one rounded root per block up to 2 blocks (2 or 4 bytes per output); from
    # 4 blocks up the float32 root of them (4 bytes, the tree's own intermediate) is fewer bytes
    parts = 1 if (not canon.rounds or held >= 4) else held
    return parts, lg // parts


def row_forward(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], canon: Canon, mover: Optional[Mover],
                *, split: Optional[bool] = None, scatter: Optional[bool] = None, out_dtype=None,
                tile: Optional[str] = None, chunks: Optional[int] = None) -> torch.Tensor:
    """A row parallel layer: x [M, K / tp] (this rank's features) and w [N, K / tp]; returns the
    full [M, N] on every rank, bitwise the one GPU layer's output. ``chunks`` row pieces overlap one
    piece's GEMM with the last piece's exchange (default 4 from 1024 rows when they divide)."""
    tp = 1 if mover is None else mover.tp
    m = x.shape[0]
    n = w.shape[0]
    out_dtype = out_dtype or x.dtype
    canon.validate(x.shape[1] * tp, tp)
    if tp == 1:
        return gemm(x, w, canon, bias=bias, out_dtype=out_dtype, tile=tile)
    lg = canon.groups // tp
    if split is None:
        split = False      # one entry per block: at 16 rows on A10G 1.5x faster than per group entries (same bits)
    parts, eg = row_entries(canon, tp, split)
    if scatter is None:
        scatter = m >= 64 * tp and not split
    if not scatter:
        ent = gemm(x, w, canon, local_groups=lg, parts=parts, tile=tile)
        allent = torch.empty((tp * parts, m, n), dtype=ent.dtype, device=x.device)
        mover.gather(ent, allent)
        return finish(allent, tp * parts, canon, eg, ncols=n, bias=bias, out_dtype=out_dtype)
    if chunks is None:
        chunks = 4 if (m >= 1024 and m % (4 * tp) == 0) else 1
    if chunks > 1 and m % (chunks * tp) == 0:
        return _row_pipelined(x, w, bias, canon, mover, chunks, out_dtype, tile)
    rows = -(-m // tp)
    send = gemm(x, w, canon, local_groups=lg, parts=parts, scatter=tp, tile=tile)
    recv = torch.empty_like(send)
    mover.exchange(send, recv)                      # [src rank, parts, rows, N] for this rank's rows
    mine = finish(recv.view(tp * parts, rows, n), tp * parts, canon, eg, ncols=n, bias=bias, out_dtype=out_dtype)
    full = torch.empty((tp * rows, n), dtype=out_dtype, device=x.device)
    mover.gather(mine, full)
    return full[:m]


def _row_pipelined(x, w, bias, canon: Canon, mover: Mover, chunks: int, out_dtype, tile) -> torch.Tensor:
    """The row layer in ``chunks`` row pieces: piece c's GEMM runs while piece c - 1's all to all does,
    then piece c - 1 is finished and its all gather starts. A row's bits do not depend on the other
    rows, so the output is bitwise the one call's."""
    tp = mover.tp
    m, n = x.shape[0], w.shape[0]
    mc = m // chunks
    rows = mc // tp
    lg = canon.groups // tp
    parts, eg = row_entries(canon, tp, False)
    y = torch.empty((m, n), dtype=out_dtype, device=x.device)
    keep, gathers = [], []

    def land(c, work, recv):
        work.wait()
        mine = finish(recv.view(tp * parts, rows, n), tp * parts, canon, eg, ncols=n, bias=bias, out_dtype=out_dtype)
        keep.append(mine)
        gathers.append(mover.gather(mine, y[c * mc:(c + 1) * mc], async_op=True))

    prev = None
    for c in range(chunks):
        send = gemm(x[c * mc:(c + 1) * mc], w, canon, local_groups=lg, parts=parts, scatter=tp, tile=tile)
        recv = torch.empty_like(send)
        keep.append(send)
        work = mover.exchange(send, recv, async_op=True)
        if prev is not None:
            land(*prev)
        prev = (c, work, recv)
    land(*prev)
    for g in gathers:
        g.wait()
    return y


def simulate_row(x_full: torch.Tensor, w_full: torch.Tensor, bias, canon: Canon, tp: int, *, split: bool = False,
                 out_dtype=None, tile: Optional[str] = None) -> torch.Tensor:
    """The row layer at tp on one device: every rank's entries, stacked in rank order, finished.
    The same kernels and order as ``row_forward`` with a real mover (tests, and the single GPU check)."""
    out_dtype = out_dtype or x_full.dtype
    k = x_full.shape[1]
    canon.validate(k, tp)
    if tp == 1:
        return gemm(x_full, w_full, canon, bias=bias, out_dtype=out_dtype, tile=tile)
    kl = k // tp
    parts, eg = row_entries(canon, tp, split)
    ents = [gemm(x_full[:, r * kl:(r + 1) * kl], w_full[:, r * kl:(r + 1) * kl], canon, local_groups=canon.groups // tp,
                 parts=parts, tile=tile) for r in range(tp)]
    allent = torch.cat(ents, 0)
    return finish(allent, tp * parts, canon, eg, ncols=w_full.shape[0], bias=bias, out_dtype=out_dtype)


class TreeMLP(torch.nn.Module):
    """One rank's piece of a gated MLP down(silu(gate(x)) * up(x)): gate and up column parallel (one
    interleaved GEMM with the activation in its epilogue), down row parallel through the canonical
    tree. Built from the full weights; the output is the full [M, d] on every rank, bitwise the same
    for every tp dividing the down projection's blocks."""

    def __init__(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, *, tp: int = 1, rank: int = 0,
                 mover: Optional[Mover] = None, canon_in: Canon = Canon(1, 1), canon_down: Canon = Canon(),
                 down_bias: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        f, d = gate.shape
        if f % (tp * HALF):
            raise TreeDotError(f"[TS1102] ffn width {f} does not split into {tp} pieces of whole {HALF} column runs")
        canon_in.validate(d, 1, "gate/up")
        canon_down.validate(f, tp, "down")
        fl = f // tp
        sl = slice(rank * fl, (rank + 1) * fl)
        self.gu = interleave_gate_up(gate[sl], up[sl]).contiguous()
        self.down = down[:, sl].contiguous()
        self.bias = down_bias
        self.tp, self.mover, self.canon_in, self.canon_down = tp, mover, canon_in, canon_down

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        """The full [..., d] output on every rank, bitwise the one GPU MLP; ``chunks`` sets the row pieces."""
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        chunks = kw.pop("chunks", None)
        m = x2.shape[0]
        if chunks is None:
            chunks = next((c for c in (8, 4) if self.tp > 1 and m >= 1024 and m % (c * self.tp) == 0), 1)
        if chunks > 1 and self.tp > 1 and m % (chunks * self.tp) == 0:
            y = self._pipelined(x2, chunks, kw.get("tile"))
        else:
            h = gemm(x2, self.gu, self.canon_in, gated=True, tile=kw.get("tile"))
            y = row_forward(h, self.down, self.bias, self.canon_down, self.mover if self.tp > 1 else None, **kw)
        return y.reshape(*shape[:-1], y.shape[-1])

    def _pipelined(self, x2: torch.Tensor, chunks: int, tile: Optional[str]) -> torch.Tensor:
        """Rows in ``chunks`` pieces, interleaved: piece c's GEMMs run while piece c - 1's all to all
        does, then piece c - 1 is finished and its all gather starts while piece c + 1's GEMMs run.
        Every row walks the same tree as unchunked (a row's bits do not depend on the other rows), so
        the bits are those of one call."""
        tp, canon = self.tp, self.canon_down
        m, n = x2.shape[0], self.down.shape[0]
        mc = m // chunks
        rows = mc // tp
        parts, eg = row_entries(canon, tp, False)
        y = torch.empty((m, n), dtype=x2.dtype, device=x2.device)
        keep, gathers = [], []

        def land(c, work, recv):
            work.wait()
            mine = finish(recv.view(tp * parts, rows, n), tp * parts, canon, eg, ncols=n, bias=self.bias,
                          out_dtype=x2.dtype)
            keep.append(mine)
            gathers.append(self.mover.gather(mine, y[c * mc:(c + 1) * mc], async_op=True))

        prev = None
        for c in range(chunks):
            h = gemm(x2[c * mc:(c + 1) * mc], self.gu, self.canon_in, gated=True, tile=tile)
            send = gemm(h, self.down, canon, local_groups=canon.groups // tp, parts=parts, scatter=tp, tile=tile)
            recv = torch.empty_like(send)
            keep.append(send)
            work = self.mover.exchange(send, recv, async_op=True)
            if prev is not None:
                land(*prev)
            prev = (c, work, recv)
        land(*prev)
        for g in gathers:
            g.wait()
        return y


class TreeLinear(torch.nn.Module):
    """One rank's piece of one tensor parallel linear layer on the canonical tree, built from the full
    weight [N, K] (and bias [N]).

    ``kind="row"``: the rank holds input features r K / tp to (r + 1) K / tp - 1, takes x [..., K / tp]
    and returns the full [..., N] on every rank, bitwise the one GPU layer (``row_forward``).
    ``kind="column"``: the rank holds output features r N / tp to (r + 1) N / tp - 1, takes the full
    x [..., K] and returns its own columns [..., N / tp], bitwise those columns of the one GPU layer
    (no bytes move). The pair is the attention projections' layout (q, k, v column, the output row)
    and the plain MLP's (up column, down row)."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, *, kind: str = "row",
                 tp: int = 1, rank: int = 0, mover: Optional[Mover] = None, canon: Canon = Canon()) -> None:
        super().__init__()
        n, k = weight.shape
        if kind not in ("row", "column"):
            raise TreeDotError(f"[TS1102] kind {kind!r}: a tree layer is 'row' or 'column'")
        if kind == "row" and tp > 1 and (mover is None or mover.tp != tp):
            raise TreeDotError(f"[TS1102] a row layer at tp {tp} needs a mover with {tp} ranks")
        if kind == "row":
            canon.validate(k, tp, "row layer")
            kl = k // tp
            self.weight = weight[:, rank * kl:(rank + 1) * kl].contiguous()
            self.bias = bias
        else:
            canon.validate(k, 1, "column layer")
            if n % tp:
                raise TreeDotError(f"[TS1102] {n} output features do not split into {tp} column pieces")
            nl = n // tp
            self.weight = weight[rank * nl:(rank + 1) * nl].contiguous()
            self.bias = None if bias is None else bias[rank * nl:(rank + 1) * nl].contiguous()
        self.kind, self.tp, self.rank, self.mover, self.canon = kind, tp, rank, mover, canon

    def forward(self, x: torch.Tensor, **kw) -> torch.Tensor:
        """The row layer's full output, or the column layer's own columns (see the class)."""
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if self.kind == "row":
            y = row_forward(x2, self.weight, self.bias, self.canon, self.mover if self.tp > 1 else None, **kw)
        else:
            y = gemm(x2, self.weight, self.canon, bias=self.bias, tile=kw.get("tile"))
        return y.reshape(*shape[:-1], y.shape[-1])


def capture(fn, x: torch.Tensor, *, warm: int = 3):
    """``fn`` (a tree layer or ``TreeMLP`` call, collectives included) recorded once as a CUDA graph for
    inputs shaped like ``x``; returns ``run(inp)``, which copies inp into the graph's input and replays
    it. The replay launches the same kernels with the same arguments, so its bits are those of
    ``fn(inp)``; it removes the host cost of the Python layers (at 16 rows most of a call).

    The output tensor is the graph's own and is overwritten by the next replay: copy it to keep it.
    Every rank of a tensor parallel group captures together (the collectives are recorded on each)."""
    if x.device.type != "cuda":
        raise TreeDotError("[TS1102] capture records a CUDA graph: the input must be on a CUDA device")
    static_x = x.detach().clone()
    side = torch.cuda.Stream(device=x.device)
    side.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(side):
        for _ in range(warm):          # compile and load every kernel outside the capture
            fn(static_x)
    torch.cuda.current_stream(x.device).wait_stream(side)
    torch.cuda.synchronize(x.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_y = fn(static_x)

    def run(inp: torch.Tensor) -> torch.Tensor:
        if inp.data_ptr() != static_x.data_ptr():
            static_x.copy_(inp)
        graph.replay()
        return static_y

    run.graph, run.static_x, run.static_y = graph, static_x, static_y
    return run


# ----------------------------------------------------------------------------- float64 check

U_ACC = 2.0 ** -23   # covers float32 adders that truncate (tensor core accumulation) as well as round to nearest
U = {torch.float32: 2.0 ** -24, torch.bfloat16: 2.0 ** -8, torch.float16: 2.0 ** -11}
ETA = 2.0 ** -126    # float32 underflow per operation, generous (subnormal flushes included)


def linear_bound(x: torch.Tensor, w: torch.Tensor, y_hat: torch.Tensor, canon: Canon) -> torch.Tensor:
    """Per element radius r with |y_hat - (x @ w^T + b)_exact| <= r for a layer on the canonical tree:
    K products (exact for 16 bit inputs, one rounding each for float32), at most K + log2(G) + 2
    float32 additions each off by at most U_ACC relative, B block roots rounded to the exchange type,
    one rounding to the output type. Float64 arithmetic, rounded up by the 1 + 2^-40 slack."""
    k = x.shape[1]
    p = x.double().abs() @ w.double().abs().t()
    n = k + _log2(canon.groups) + 2
    g = n * U_ACC / (1 - n * U_ACC)
    if x.dtype == torch.float32:
        g = g + U[torch.float32] * (1 + g)
    ex = U[canon.exchange] * (1 + g) if canon.rounds else 0.0
    r = (g + ex * (1 + g)) * p + (k + n) * ETA
    r = r + U[y_hat.dtype] * y_hat.double().abs() * (1 + U[y_hat.dtype])
    return r * (1 + 2.0 ** -40)


def check_linear(x, w, b, y_hat, canon: Canon) -> Dict[str, float]:
    """y_hat against float64 x @ w^T + b: worst |error| / radius (pass when <= 1) and the max error."""
    ref = x.double() @ w.double().t()
    if b is not None:
        ref = ref + b.double()
    r = linear_bound(x, w, y_hat, canon)
    if b is not None:
        r = r + b.double().abs() * U_ACC
    err = (y_hat.double() - ref).abs()
    ratio = float((err / r.clamp_min(1e-300)).max()) if err.numel() else 0.0
    return {"worst_ratio": ratio, "max_abs_err": float(err.max()) if err.numel() else 0.0,
            "pass": bool(ratio <= 1.0 and torch.isfinite(y_hat).all())}


SILU_LIP = 1.1     # max |d silu / dg| = 1.0998
SILU_REL = 2.0 ** -19   # float32 silu(g) * u with an approximate exp: a few ulp, generous


def check_gated(x, gate, up, h_hat, canon: Canon) -> Dict[str, float]:
    """h_hat = round(silu(g) * u) of the gated GEMM against float64 from x, gate and up."""
    pg = x.double().abs() @ gate.double().abs().t()
    pu = x.double().abs() @ up.double().abs().t()
    g = x.double() @ gate.double().t()
    u = x.double() @ up.double().t()
    k = x.shape[1]
    n = k + _log2(canon.groups) + 2
    gam = n * U_ACC / (1 - n * U_ACC)
    if x.dtype == torch.float32:
        gam = gam + U[torch.float32] * (1 + gam)
    eg = gam * pg + (k + n) * ETA
    eu = gam * pu + (k + n) * ETA
    sg = g * torch.sigmoid(g)
    ref = sg * u
    r = SILU_LIP * eg * (u.abs() + eu) + sg.abs() * eu
    r = r + SILU_REL * ((sg.abs() + SILU_LIP * eg) * (u.abs() + eu))
    r = (r + U[h_hat.dtype] * h_hat.double().abs() * (1 + U[h_hat.dtype])) * (1 + 2.0 ** -40) + ETA
    err = (h_hat.double() - ref).abs()
    ratio = float((err / r).max()) if err.numel() else 0.0
    return {"worst_ratio": ratio, "max_abs_err": float(err.max()) if err.numel() else 0.0,
            "pass": bool(ratio <= 1.0 and torch.isfinite(h_hat).all())}


def digest(t: torch.Tensor) -> str:
    """sha256 of a tensor's bytes (its bits), 16 hex digits."""
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
