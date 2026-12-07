"""One Triton kernel for the exact leaf of the canonical reduction tree (tree.py) on CUDA.

The exact leaf sums a group of `gs` products a[m, k] * b[k, n] by the pairwise tree of `ptree`: level
by level, entries (2i, 2i + 1) added, an odd last one carried up. Written with torch ops it first
materializes every product ([rows, gs, N] at a time) and then launches one add per level, which made
an nn.Linear forward and backward 21x to 174x slower than F.linear (docs/history/PARALLEL_LOG.md).

Here one program computes a BM x BN tile of the sums of one aligned chunk of C consecutive products
(C a power of two that divides gs): it loads a [BM, C] piece of `a` and a [C, BN] piece of `b`, forms
the products in registers and adds them pairwise over log2(C) levels. Those are exactly the first
log2(C) levels of `ptree` over the group (every level count there is even, as C divides gs, so nothing
is carried), so `ptree` over the gs / C chunk sums finishes the same tree: same additions, same order,
same bits. Every multiply and add is a single IEEE round to nearest operation (PTX `mul.rn.f32`,
`add.rn.f32`, no flush to zero), never a fused multiply add, as in the torch arm.

Since 2026-11-28 the default is `group_roots` below: the whole tree (chunks, the chunk levels of each
group, the group levels) in one launch, no partial sums in memory. tree.group_roots dispatches to it
for CUDA float32 tensors when Triton is importable (any group size, odd too).
`TRUESTAR_TREE_KERNEL=chunk` runs the chunk kernel with the upper levels in torch ops instead, and
`TRUESTAR_TREE_KERNEL=0` the torch arm (both kept for comparison and as the tests' reference).
"""

from __future__ import annotations

import os
from typing import Optional

import torch

_KERNEL = None
_FAILED: Optional[str] = None


def chunk_width(gs: int, cap: int = 64) -> int:
    """Largest power of two up to `cap` that divides gs (1 when gs is odd: no kernel)."""
    c = 1
    while c * 2 <= cap and gs % (c * 2) == 0:
        c *= 2
    return c


def _build():
    import triton
    import triton.language as tl

    # PTX mul.rn.f32 and add.rn.f32: one rounding each, never contracted into an fma, and, without
    # .ftz, subnormal inputs and results kept (libdevice's __nv_fmul_rn follows Triton's flush to
    # zero setting, which flushed subnormal products to zero in a first version)
    @triton.jit
    def mul_rn(x, y):
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32,
                                         is_pure=True, pack=1)

    @triton.jit
    def add_rn(x, y):
        return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32,
                                         is_pure=True, pack=1)

    @triton.jit
    def chunk_sums(a_ptr, b_ptr, o_ptr, M, N, sam, sak, sbk, sbn, per, gs, groups, nch,
                   C: tl.constexpr, LOG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        q = tl.program_id(1)                     # flat (part, group, chunk)
        tiles_n = tl.cdiv(N, BN)
        tm = pid // tiles_n
        tn = pid % tiles_n
        c = q % nch
        pg = q // nch
        g = pg % groups
        p = pg // groups
        k0 = p * per + g * gs + c * C
        rm = tm * BM + tl.arange(0, BM)
        rn = tn * BN + tl.arange(0, BN)
        rk = k0 + tl.arange(0, C)
        a = tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak, mask=rm[:, None] < M, other=0.0)   # [BM, C]
        bt = tl.load(b_ptr + rk[None, :] * sbk + rn[:, None] * sbn, mask=rn[:, None] < N, other=0.0)  # [BN, C]
        a3 = tl.broadcast_to(a[:, None, :], (BM, BN, C))
        b3 = tl.broadcast_to(bt[None, :, :], (BM, BN, C))
        x = mul_rn(a3, b3)
        for i in tl.static_range(LOG):
            x = tl.reshape(x, (BM, BN, C >> (i + 1), 2))
            lo, hi = tl.split(x)
            x = add_rn(lo, hi)
        s = tl.reshape(x, (BM, BN))
        o = o_ptr + q * M * N + rm[:, None] * N + rn[None, :]
        tl.store(o, s, mask=(rm[:, None] < M) & (rn[None, :] < N))

    return chunk_sums


def available() -> bool:
    """True when the Triton tree kernel builds here; built once, False when ``TRUESTAR_TREE_KERNEL`` is 0."""
    global _KERNEL, _FAILED
    if os.environ.get("TRUESTAR_TREE_KERNEL", "1") == "0":
        return False
    if _KERNEL is not None:
        return True
    if _FAILED is not None:
        return False
    try:
        _KERNEL = _build()
        return True
    except Exception as exc:  # noqa: BLE001 - no Triton, or one without libdevice: the torch arm runs
        _FAILED = f"{type(exc).__name__}: {exc}"
        return False


def usable(a: torch.Tensor, b: torch.Tensor, gs: int) -> bool:
    """True when the chunked tree kernel can run on these operands: float32 CUDA tensors, a chunk width
    of at least 2 and the kernel available.

    Args:
        a: the left operand.
        b: the right operand.
        gs: the group size.
    """
    return (a.is_cuda and b.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32
            and chunk_width(gs) >= 2 and available())


# ----------------------------------------------------------------------------- the whole tree, one launch
#
# `group_roots` gives ptree over the groups of ptree over each group's products, [parts, M, N], in one
# launch: no chunk sums in memory, no torch launches for the upper levels. It rests on one identity of
# `ptree` (pairs (2i, 2i + 1), odd last carried): for n entries it equals the binary counter that
# pushes the entries in order, merges a new subtree with the stack top of the same size (left + right),
# and at the end adds the remaining stack entries from the smallest up (each as the left operand of the
# sum so far). Both give the same additions with the same operands in the same order (checked
# symbolically for every n below 2000 in tests/test_tree_kernel.py). So a program streams over the
# reduction axis keeping one partial sum per tree level, and every output element sees the same tree
# whatever M, N, the tile shape or the grid: batch invariant by construction.
#
# Levels: within a chunk of C products (C = chunk_width(gs)) the counter is static (unrolled, the
# products enter in order); the gs / C chunk sums of a group and then the group roots go through two
# runtime counters whose depths are the bit lengths of their counts. The source is generated per
# (C, chunk depth, group depth, tile) because Triton has no arrays of tiles.

_FUSED: dict = {}
FUSED_TILE = (64, 32, 4)       # BM, BN, warps: best of three on the two docs shapes, confirmed on four held out (2026-11-28)


def _fused_source(c: int, d1: int, d2: int, bm: int, bn: int, interpret: bool = False) -> str:
    """interpret: plain * and + instead of the PTX ops, for Triton's CPU interpreter (NumPy float32,
    whose multiply and add are single IEEE roundings too), so the tree logic is testable on a CPU."""
    log = c.bit_length() - 1
    ln = []
    w = ln.append
    w("import triton\nimport triton.language as tl\n\n")
    if interpret:
        w("@triton.jit\ndef mul_rn(x, y):\n    return x * y\n")
        w("@triton.jit\ndef add_rn(x, y):\n    return x + y\n")
    else:
        w("@triton.jit\ndef mul_rn(x, y):")
        w("    return tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', '=f,f,f', [x, y], dtype=tl.float32, "
          "is_pure=True, pack=1)\n")
        w("@triton.jit\ndef add_rn(x, y):")
        w("    return tl.inline_asm_elementwise('add.rn.f32 $0, $1, $2;', '=f,f,f', [x, y], dtype=tl.float32, "
          "is_pure=True, pack=1)\n")
    w("@triton.jit")
    w("def tree_roots(a_ptr, b_ptr, o_ptr, M, N, sam, sak, sbk, sbn, per, gs, groups, nch):")
    w(f"    BM: tl.constexpr = {bm}")
    w(f"    BN: tl.constexpr = {bn}")
    w("    pid = tl.program_id(0)")
    w("    p = tl.program_id(1)")
    w("    tiles_n = tl.cdiv(N, BN)")
    w("    rm = (pid // tiles_n) * BM + tl.arange(0, BM)")
    w("    rn = (pid % tiles_n) * BN + tl.arange(0, BN)")
    w("    mm = rm < M")
    w("    mn = rn < N")
    w("    pa = a_ptr + rm.to(tl.int64) * sam")
    w("    pb = b_ptr + rn.to(tl.int64) * sbn")
    for l in range(d2):
        w(f"    g{l} = tl.zeros((BM, BN), tl.float32)")
    w("    for g in range(0, groups):")
    for l in range(d1):
        w(f"        h{l} = tl.zeros((BM, BN), tl.float32)")
    w("        for c in range(0, nch):")
    w("            k0 = (p * per + g * gs + c * " + str(c) + ").to(tl.int64)")
    # static counter over the C products of the chunk: s<level> holds a finished subtree of 2^level
    held = {}
    for j in range(c):
        w(f"            x = mul_rn(tl.load(pa + (k0 + {j}) * sak, mask=mm, other=0.0)[:, None], "
          f"tl.load(pb + (k0 + {j}) * sbk, mask=mn, other=0.0)[None, :])")
        lvl = 0
        while (j >> lvl) & 1:
            w(f"            x = add_rn(s{lvl}, x)")
            del held[lvl]
            lvl += 1
        if j < c - 1:
            w(f"            s{lvl} = x")
            held[lvl] = True
    assert not held and log == (c - 1).bit_length()
    _counter(w, "            ", "h", "c", d1)
    _finish(w, "        ", "h", "nch", d1, "r")
    w("        x = r")
    _counter(w, "        ", "g", "g", d2)
    _finish(w, "    ", "g", "groups", d2, "y")
    w("    tl.store(o_ptr + p.to(tl.int64) * M * N + rm.to(tl.int64)[:, None] * N + rn[None, :], y, "
      "mask=mm[:, None] & mn[None, :])")
    return "\n".join(ln) + "\n"


def _counter(w, ind: str, st: str, idx: str, depth: int) -> None:
    """Push `x` (entry number `idx`) into the runtime counter st0..st{depth-1}: merge with every level
    whose bit of idx is set (the stack entry is the left operand), store at the first clear one."""
    w(f"{ind}live = {idx} * 0 + 1")
    for l in range(depth):
        w(f"{ind}if live != 0:")
        w(f"{ind}    if (({idx} >> {l}) & 1) != 0:")
        w(f"{ind}        x = add_rn({st}{l}, x)")
        w(f"{ind}    else:")
        w(f"{ind}        {st}{l} = x")
        w(f"{ind}        live = live * 0")


def _finish(w, ind: str, st: str, count: str, depth: int, out: str) -> None:
    """After `count` entries the counter holds one subtree per set bit of count: add them from the
    smallest up, each as the left operand."""
    w(f"{ind}{out} = tl.zeros((BM, BN), tl.float32)")
    w(f"{ind}have = {count} * 0")
    for l in range(depth):
        w(f"{ind}if (({count} >> {l}) & 1) != 0:")
        w(f"{ind}    if have != 0:")
        w(f"{ind}        {out} = add_rn({st}{l}, {out})")
        w(f"{ind}    else:")
        w(f"{ind}        {out} = {st}{l}")
        w(f"{ind}        have = have * 0 + 1")


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") not in ("", "0")


def _fused_kernel(c: int, d1: int, d2: int):
    bm, bn, _ = FUSED_TILE
    interp = _interpreting()
    key = (c, d1, d2, bm, bn, interp)
    k = _FUSED.get(key)
    if k is None:
        import hashlib
        from pathlib import Path

        from ..kernel.compiler import _load_module, cache_dir

        src = _fused_source(c, d1, d2, bm, bn, interp)
        tag = hashlib.sha256(src.encode()).hexdigest()[:16]
        d = Path(cache_dir()) / "tree"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"ts_tree_{tag}.py"
        if not (path.exists() and path.read_text(encoding="utf-8") == src):
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(src, encoding="utf-8")
            os.replace(tmp, path)
        k = _load_module(path, f"ts_tree_{tag}").tree_roots
        _FUSED[key] = k
    return k


def fused_usable(a: torch.Tensor, b: torch.Tensor, gs: int) -> bool:
    """True when the fused tree kernel can run: float32 CUDA tensors, the kernel available and
    ``TRUESTAR_TREE_KERNEL`` not 0 or chunk.

    Args:
        a: the left operand.
        b: the right operand.
        gs: the group size.
    """
    return (os.environ.get("TRUESTAR_TREE_KERNEL", "1") not in ("0", "chunk") and gs >= 1
            and a.is_cuda and b.is_cuda and a.dtype == torch.float32 and b.dtype == torch.float32
            and available())


def group_roots(a: torch.Tensor, b: torch.Tensor, parts: int, groups: int) -> torch.Tensor:
    """a [M, L], b [L, N] (any strides), L = parts * groups * gs: the canonical tree's group roots
    [parts, M, N], that is ptree over the groups of ptree over each group's products, in one launch.
    Bitwise equal to ptree(contract_groups(a, b, parts, groups, "exact"), 1)."""
    m, length = a.shape
    n = b.shape[1]
    per = length // parts
    gs = per // groups
    out = torch.empty((parts, m, n), dtype=a.dtype, device=a.device)
    if m == 0 or n == 0:
        return out
    c = chunk_width(gs)
    nch = gs // c
    kern = _fused_kernel(c, max(1, nch.bit_length()), max(1, groups.bit_length()))
    bm, bn, warps = FUSED_TILE
    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn), parts)
    kern[grid](a, b, out, m, n, a.stride(0), a.stride(1), b.stride(0), b.stride(1), per, gs, groups, nch,
               num_warps=warps, enable_fp_fusion=False)
    return out


def chunk_group_sums(a: torch.Tensor, b: torch.Tensor, parts: int, groups: int) -> torch.Tensor:
    """a [M, L], b [L, N] (any strides): the chunk sums [parts, groups, gs / C, M, N] of the canonical
    tree, C = chunk_width(gs). `ptree` over dim 2 gives the group sums."""
    m, length = a.shape
    n = b.shape[1]
    per = length // parts
    gs = per // groups
    c = chunk_width(gs)
    nch = gs // c
    log = c.bit_length() - 1
    out = torch.empty((parts, groups, nch, m, n), dtype=a.dtype, device=a.device)
    bm, bn = 16, 16
    warps = 4 if c <= 32 else 8
    grid = (((m + bm - 1) // bm) * ((n + bn - 1) // bn), parts * groups * nch)
    _KERNEL[grid](a, b, out, m, n, a.stride(0), a.stride(1), b.stride(0), b.stride(1), per, gs, groups, nch,
                  C=c, LOG=log, BM=bm, BN=bn, num_warps=warps, enable_fp_fusion=False)
    return out
