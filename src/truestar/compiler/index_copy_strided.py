"""A decode step's KV cache row write from a strided source, in one launch.

gather_native.index_copy_rows takes a contiguous source. The value projection of a decode block
stacked with q and k (ir/sibling_linear.py) hands its cache write a slice of the stacked output:
[B, heads, 1, head dim] with the batch stride of the stacked row (q, k and v columns), not
heads x head dim. index_copy_rows then refused it and the torch index_copy_ ran with its own index
checks (a dozen small launches). Here the same check and copy as ts_index_check_copy, in one launch,
with the source addressed through its strides:

* the source seen as [O1, O2, M, C]: the dims before the written dim merged into at most two
  strided groups, M rows of stride ``sm``, and C elements after the written dim that are one
  contiguous run;
* every program checks all M indices itself (range, repeats), so all of them copy or none does,
  and program (0, 0) writes the one byte flag (0 or 1) the runtime reads as the verdict.

Entries are copied as bits, each written row once, so the cache is the torch result bit for bit.
A source this cannot address (three or more strided groups, a strided inner run) returns None and
the torch step runs as before. Kept apart from gather_native.py: its kernels are keyed in the
ahead of time library on that file's digest.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from . import gather_native as GN

_K: dict = {}


def _groups(shape, stride) -> Optional[List[Tuple[int, int]]]:
    """(size, stride) groups of the dims ``shape`` with ``stride`` merged where they are one
    run, size one dims dropped; [] for no dims."""
    out: List[Tuple[int, int]] = []
    for n, s in zip(shape, stride):
        if n == 1:
            continue
        if out and out[-1][1] == s * n:
            out[-1] = (out[-1][0] * n, s)
        else:
            out.append((n, s))
    return out


def plan(x: torch.Tensor, d: int, i: torch.Tensor, src: torch.Tensor) -> Optional[tuple]:
    """(O1, s1, O2, s2, sm, C) of a strided source this module copies from, or None."""
    if not GN.index_copy_on() or not GN.index_copy_fused() or x.device.type != "cuda":
        return None
    if i.device != x.device or src.device != x.device or i.dim() != 1 or src.dtype != x.dtype:
        return None
    if i.dtype not in (torch.int64, torch.int32) or not x.is_contiguous() or x.numel() == 0:
        return None
    M = i.shape[0]
    if M == 0 or M > GN.INDEX_CHECK_ONE_ROWS or not 0 <= d < x.dim() or \
            tuple(src.shape) != tuple(x.shape[:d]) + (M,) + tuple(x.shape[d + 1:]):
        return None
    inner = _groups(src.shape[d + 1:], src.stride()[d + 1:])
    C = math.prod(src.shape[d + 1:])
    if len(inner) > 1 or (inner and inner[0][1] != 1):
        return None
    outer = _groups(src.shape[:d], src.stride()[:d])
    if len(outer) > 2:
        return None
    outer = [(1, 0)] * (2 - len(outer)) + outer
    (O1, s1), (O2, s2) = outer
    sm = src.stride()[d] if M > 1 else 0
    return O1, s1, O2, s2, sm, C


def _kernel():
    if "k" in _K:
        return _K["k"]
    import triton
    import triton.language as tl

    @triton.jit
    def ts_index_check_copy_strided(px, pi, ps, pflag, N, C, M, istride, O2, s1, s2, sm,
                                    BC: tl.constexpr, BLK: tl.constexpr):
        found = tl.zeros((BLK,), dtype=tl.int32)
        for r0 in range(0, M):
            jr = tl.load(pi + r0 * istride).to(tl.int64)
            bad = (jr < -N) | (jr >= N)
            jr = tl.where(jr < 0, jr + N, jr)
            for m0 in range(0, M, BLK):
                mm = (m0 + tl.arange(0, BLK)).to(tl.int64)
                live = mm < M
                o2 = tl.load(pi + mm * istride, mask=live, other=0).to(tl.int64)
                o2 = tl.where(o2 < 0, o2 + N, o2)
                found = found | (live & (mm != r0) & (o2 == jr)).to(tl.int32) | bad.to(tl.int32)
        hit = tl.max(found, axis=0) != 0
        p = tl.program_id(0).to(tl.int64)
        cb = tl.program_id(1)
        if (p == 0) & (cb == 0):
            tl.store(pflag, hit.to(tl.int8))
        r = p % M
        o = p // M
        j = tl.load(pi + r * istride).to(tl.int64)
        j = tl.where(j < 0, j + N, j)
        j = tl.minimum(tl.maximum(j, 0), N - 1)      # an address inside x even when nothing is stored
        col = (cb * BC + tl.arange(0, BC)).to(tl.int64)
        cm = (col < C) & (hit == 0)
        src = (o // O2) * s1 + (o % O2) * s2 + r * sm
        v = tl.load(ps + src + col, mask=cm)
        tl.store(px + (o * N + j) * C + col, v, mask=cm)

    from ..kernel import triton_index
    triton_index.wrap_static((ts_index_check_copy_strided,), __file__)   # its compile goes through the index
    _K["k"] = ts_index_check_copy_strided
    return _K["k"]


def _launch(x, d, i, src, pl, flag):
    import triton
    O1, s1, O2, s2, sm, C = pl
    N = x.shape[d]
    M = i.shape[0]
    BC = min(1024, max(16, GN._np2(C)))
    BLK = min(256, max(16, GN._np2(M)))
    grid = (O1 * O2 * M, triton.cdiv(C, BC))
    args = (GN._bits(x), i, GN._bits(src), flag, N, C, M, i.stride(0), O2, s1, s2, sm)
    return _kernel(), grid, args, dict(BC=BC, BLK=BLK, num_warps=max(1, min(4, BC // 256)), enable_fp_fusion=False)


def index_copy_rows(x: torch.Tensor, d: int, i: torch.Tensor, src: torch.Tensor, flag=None):
    """``x.index_copy_(d, i, src)`` for a strided (or contiguous) ``src`` in one launch, or None
    (the torch step runs). Returns the 1 element int8 flag, nonzero when an index was out of range
    or repeated (then nothing is written): ``flag`` when given (a one byte int8 device tensor the
    kernel writes whole, 0 or 1), else a new one."""
    if not GN._have("triton"):
        return None
    pl = plan(x, d, i, src)
    if pl is None:
        return None
    if flag is None:
        flag = torch.empty(1, dtype=torch.int8, device=x.device)
    fn, grid, args, meta = _launch(x, d, i, src, pl, flag)
    w = _warm.pop((d, x.device.index, tuple(x.shape), x.dtype, tuple(i.shape), i.dtype, tuple(src.shape),
                   tuple(src.stride())), None)
    if w is not None:        # the dry run's compile of this kernel: wait for it
        try:
            w.result()
        except Exception:  # noqa: BLE001 (the launch below compiles and raises its own)
            pass
    fn[grid](*args, **meta)
    return flag


_warm: dict = {}


def prefetch(x, d: int, i, src) -> bool:
    """Dry run of a first call (runtime Plan._dry_index_copy): start compiling the kernel and its
    launcher in the prefetch threads (as gather_native.prefetch_index_copy), nothing launched.
    True when started."""
    try:
        if not isinstance(x, torch.Tensor) or not GN._have("triton"):
            return False
        pl = plan(x, d, i, src)
        if pl is None:
            return False
        key = (d, x.device.index, tuple(x.shape), x.dtype, tuple(i.shape), i.dtype, tuple(src.shape),
               tuple(src.stride()))
        if key in _warm:
            return True
        from ..kernel import compiler as kc
        flag = torch.zeros(1, dtype=torch.int8, device=x.device)
        fn, grid, args, meta = _launch(x, d, i, src, pl, flag)
        a = tuple(kc._PtrArg(t) if isinstance(t, torch.Tensor) else t for t in args)
        ident = ("index_copy_strided", fn.fn.__name__, repr([(type(t).__name__, getattr(t, "dtype", t)) for t in a]),
                 repr(sorted(meta.items())))
        _warm[key] = kc._submit_prefetch(ident, fn, grid, meta, None, a, x.device)
        return True
    except Exception:  # noqa: BLE001 (the step compiles its kernel itself)
        return False
