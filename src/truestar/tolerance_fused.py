"""Fused elementwise passes of the tolerance derivation's partial sum bound (truestar/tolerance.py).

``_partial_sum_sigma_blocked`` and ``_partial_sum_tile`` evaluate, for every output element and
every chunk of CHUNK terms, a running sum, its absolute value, the chunk bound m = |s| + a and the
expected chunk square sum (``_chunk_square_sum``). Written as torch expressions that is about 35
passes over (chunks, M, N) float64 tensors, each with its own temporary; a resnet18 batch 32
training step spent most of its 38 minute first verified call there (DONE_V04GPU item 3).

Here the same IEEE operations, in the same order, per element, run in one numba pass that writes
only the tensors the torch reductions read (the sums over the chunk axis stay torch's own, since
their summation order depends on the tensor's shape and strides). The derived bounds are therefore
bit identical to the torch expressions:

* every operation is one IEEE float64 add, subtract, multiply, divide or absolute value, compiled
  without fastmath (no contraction into fused multiply adds, no reassociation);
* torch's cumsum along the chunk axis is a sequential sum starting from +0, and ``x.pow(2)`` is
  ``x * x``; ``clamp_min(0)`` keeps NaN and -0 as torch does;
* ``self_check`` compares this path with the torch expressions on a small case with special values
  (signed zeros, infinities, NaN) once per process; on any difference, or without numba, the
  callers keep the torch expressions.

The one thing not kept is the sign and payload of a NaN (LLVM may swap the operands of an add, and
x86 keeps the first operand's NaN): a NaN stays a NaN, and the error model turns every NaN sigma
into 0 before using it, so no derived bound can see the difference.
"""

from __future__ import annotations

import functools

import torch

try:
    import numba
    import numpy as np
except Exception:  # noqa: BLE001
    numba = None

if numba is not None:
    @numba.njit(inline="always", fastmath=False, cache=True)
    def _clamp0(v):
        # torch clamp_min(0): NaN stays NaN, -0 stays -0 (only v < 0 becomes +0)
        return 0.0 if v < 0.0 else v

    @numba.njit(inline="always", fastmath=False, cache=True)
    def _css(w, s0, c, q):
        # w * s0 * s0 + s0 * c * (w + 1) + w * c^2 / 3 + clamp(w q / 2 - c^2 / 2, 0), clamped at 0,
        # evaluated left to right as Python evaluates the torch expression
        cc = c * c
        t = (w * s0) * s0
        t = t + (s0 * c) * (w + 1.0)
        t = t + (w * cc) / 3.0
        t = t + _clamp0((w * q) / 2.0 - cc / 2.0)
        return _clamp0(t)

    @numba.njit(parallel=True, fastmath=False, cache=True)
    def _blocked_nb(p, a, q, w, s_prev, has_s, ra, e1, e2, e3, s_out):
        nb, L = p.shape
        nblk = (L + 511) // 512
        for bi in numba.prange(nblk):
            j0 = bi * 512
            j1 = min(L, j0 + 512)
            acc = np.empty(j1 - j0, dtype=np.float64)
            for j in range(j0, j1):
                v = 0.0
                if has_s:
                    v = v + s_prev[j]
                acc[j - j0] = v
            for i in range(nb):
                wi = w[i]
                for j in range(j0, j1):
                    pc = p[i, j]
                    r = acc[j - j0] + pc
                    acc[j - j0] = r
                    ar = abs(r)
                    m = ar + a[i, j]
                    ra[i, j] = ar
                    e1[i, j] = (m * m) * wi
                    e2[i, j] = m * wi
                    e3[i, j] = _css(wi, r - pc, pc, q[i, j])
            for j in range(j0, j1):
                s_out[j] = acc[j - j0]

    @numba.njit(parallel=True, fastmath=False, cache=True)
    def _css_nb(w, s0, c, q, out):
        n = c.shape[0]
        for j in numba.prange(n):
            out[j] = _css(w, s0[j], c[j], q[j])


def _kernels():
    """(blocked, css) numba kernels, or None when numba is missing."""
    return None if numba is None else (_blocked_nb, _css_nb)


def _flat(t: torch.Tensor, rows: int) -> torch.Tensor:
    return t.contiguous().view(rows, -1)


def blocked_pass(p: torch.Tensor, a: torch.Tensor, q: torch.Tensor, w: torch.Tensor, s):
    """(run[-1], |run|, m^2 w, m w, _chunk_square_sum(w, run - p, p, q)) of one block of
    _partial_sum_sigma_blocked: run = cumsum over the chunk axis (-3) of [s, p...] without s's row,
    m = |run| + a. p, a, q: (..., nbb, M, N) float64 CPU; w: (nbb, 1, 1); s: (..., M, N) or None."""
    blocked, _ = _kernels()
    shape = p.shape
    nbb = shape[-3]
    lead = shape[:-3]
    # the kernel walks (nbb, rest): move the chunk axis first
    pm, am, qm = (t.detach().movedim(-3, 0).contiguous() for t in (p, a, q))
    rest = pm[0].numel()
    pf, af, qf = (t.view(nbb, rest) for t in (pm, am, qm))
    out = [torch.empty(nbb, rest, dtype=torch.float64) for _ in range(4)]
    s_out = torch.empty(rest, dtype=torch.float64)
    sp = s.detach().contiguous().view(rest) if s is not None else s_out
    wv = w.detach().reshape(nbb).contiguous()
    blocked(pf.numpy(), af.numpy(), qf.numpy(), wv.numpy(), sp.numpy(), s is not None,
            *(o.numpy() for o in out), s_out.numpy())
    back = [o.view((nbb,) + tuple(pm.shape[1:])).movedim(0, -3) for o in out]
    if lead:
        back = [b.contiguous() for b in back]
    return (s_out.view(tuple(pm.shape[1:])),) + tuple(back)


def css_pass(w, s0: torch.Tensor, c: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """_chunk_square_sum(w, s0, c, q) for one Python float w and tensors of one shape."""
    _, css = _kernels()
    out = torch.empty(c.shape, dtype=torch.float64)
    n = c.numel()
    css(float(w), s0.detach().expand(c.shape).contiguous().view(n).numpy(), c.detach().contiguous().view(n).numpy(),
        q.detach().contiguous().view(n).numpy(), out.view(n).numpy())
    return out


def _case(nbb: int, M: int, N: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(nbb, M, N, generator=g, dtype=torch.float64) * 10.0
    a = p.abs() + torch.rand(nbb, M, N, generator=g, dtype=torch.float64)
    q = torch.rand(nbb, M, N, generator=g, dtype=torch.float64) * 50.0
    s = torch.randn(M, N, generator=g, dtype=torch.float64)
    sp = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-310, -1e300, 1e300])
    p.view(-1)[:8] = sp
    p[min(1, nbb - 1)].view(-1)[8:16] = -sp
    s.view(-1)[:8] = sp.flip(0)
    q.view(-1)[8:16] = sp
    w = torch.full((nbb, 1, 1), 32.0, dtype=torch.float64)
    w[-1] = 7.0
    return p, a, q, w, s


def _bits_equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Same shape and bits, except that any NaN equals any NaN: x86 hands an add of two NaNs the
    payload and sign of its first operand, and LLVM may swap the operands of an add. A NaN sigma
    becomes 0 before it is used (tolerance._error_mode's perturb), so the sign or payload of a NaN
    never reaches a derived bound."""
    if x.shape != y.shape:
        return False
    xn, yn = torch.isnan(x), torch.isnan(y)
    if not torch.equal(xn, yn):
        return False
    xi, yi = x.contiguous().view(torch.int64), y.contiguous().view(torch.int64)
    keep = ~xn.contiguous()
    return torch.equal(xi[keep], yi[keep])


@functools.lru_cache(maxsize=1)
def self_check() -> bool:
    """True when numba is present and the fused passes give the torch expressions' bits on a small
    case with signed zeros, infinities, NaN and subnormals (once per process)."""
    if _kernels() is None:
        return False
    from . import tolerance as T
    try:
        for has_s in (False, True):
            p, a, q, w, s = _case(9, 3, 37, 11 + has_s)
            s = s if has_s else None
            pc = p
            pp = p if s is None else torch.cat([s.unsqueeze(-3), p], -3)
            run = torch.cumsum(pp, -3)
            if s is not None:
                run = run[..., 1:, :, :]
            m = run.abs() + a
            want = (run[..., -1, :, :], run.abs(), m.pow(2) * w, m * w, T._chunk_square_sum(w, run - pc, pc, q))
            got = blocked_pass(p, a, q, w, s)
            if not all(_bits_equal(x, y) for x, y in zip(got, want)):
                return False
        p, a, q, w, s = _case(1, 7, 41, 5)
        for wv in (32.0, 17.0):
            if not _bits_equal(css_pass(wv, s.expand_as(p[0]), p[0], q[0]), T._chunk_square_sum(wv, s, p[0], q[0])):
                return False
    except Exception:  # noqa: BLE001  (a numba build or threading problem: keep torch)
        return False
    return True


def usable(*ts: torch.Tensor) -> bool:
    """The fused passes apply: float64 CPU tensors, numba present, and the self check passed."""
    return all(t.dtype == torch.float64 and t.device.type == "cpu" for t in ts) \
        and self_check()
