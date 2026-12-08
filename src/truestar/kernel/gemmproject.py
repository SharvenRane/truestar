"""Projection checks of contractions in O(n^2): C r against A (B r) in float64 (docs/GEMM_VERIFY.md).

Author: Sharven Rane, 2026-12-05. Written from the mathematics (Freivalds' projection test, the
standard "sum in any order" rounding bound); no code was taken from any implementation.

A contraction ``C = A B (+ bias)`` with ``A`` of M x K, ``B`` of K x N (a matmul, a linear, or a
conv2d read as an implicit GEMM: rows are the output positions, columns the output channels, K the
input channels times the taps) is projected on k probe vectors ``r`` of length N. In exact
arithmetic ``C r - A (B r) - (bias . r) = E r`` where ``E = C - (A B + bias)`` is the error of the
computed output. The projection costs ``O(k (M N + K N + M K))`` products against ``M N K`` for the
float64 reference.

Two uses, both written down with their math in docs/GEMM_VERIFY.md:

* ``prefilter``: the first call's elementwise bar cannot be decided by a projection (it mixes N
  errors of a row into one number), so the projection only ever accepts or defers. It accepts when
  every residual is far below what any element over the bar would leave in it, for Gaussian
  probes with a miss probability at most ``miss`` (default 2**-32) per contraction; otherwise the
  caller runs the full float64 reference. It never raises.
* ``fault_check``: a later call's output is refused only when the residual proves that some element
  is outside the worst case rounding bound of every correct evaluation in the working precision,
  summed in any order (``|E_ij| <= c_w (|A| |B|)_ij``, with ``c_w`` from ``gamma``). Nothing a
  correct kernel computes can raise it.

``exact_check_mod_p`` is the integer variant: an integer contraction is exact, so ``C r = A (B r)``
modulo the prime ``2**61 - 1`` must hold for every r; a wrong C passes one random probe with
probability at most 1/p.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch

U64 = 2.0 ** -53
# unit roundoff per stored dtype (round to nearest): the working precision of a correct kernel
UNIT = {torch.float64: 2.0 ** -53, torch.float32: 2.0 ** -24, torch.float16: 2.0 ** -11,
        torch.bfloat16: 2.0 ** -8}
TF32_UNIT = 2.0 ** -11          # a float32 operand rounded to TF32 (10 stored mantissa bits)
SUBNORMAL = 2.0 ** -1074        # the float64 spacing below the normal range (absolute error per op)
DEN_FLOOR = 1e-6                # kernel.verify's smallest element denominator (SCALE_FLOOR)
THETA = 0.25                    # the case split of the prefilter (docs/GEMM_VERIFY.md, soundness)
SQRT_2_PI = math.sqrt(2.0 / math.pi)
# evaluating the bound itself in float64: fewer than 2**10 roundings of relative size u in a chain
OWN_SLACK = 1.0 + 2.0 ** -40

PROBES = 32                     # Gaussian probes per column block
BLOCK = 512                     # columns per block of the blocked projection
MISS = 2.0 ** -32               # prefilter: largest probability of accepting an element over the bar
MIN_WORK = 2 ** 24              # M N K below this: the full float64 reference is cheap, no projection
P61 = (1 << 61) - 1             # the Mersenne prime of the integer check


def gamma(n: int, u: float = U64) -> float:
    """``gamma_n = n u / (1 - n u)``: the relative bound of n roundings (inf when ``n u >= 1``).

    Args:
        n: the number of roundings along the longest path (a sum of n products in any order).
        u: the unit roundoff (2**-53 for float64).
    """
    nu = n * u
    return math.inf if nu >= 1.0 else nu / (1.0 - nu)


def correct_bound(K: int, u_work: float, u_in: float = 0.0, bias: bool = False) -> float:
    """``c_w`` with ``|C_ij - (A B + bias)_ij| <= c_w ((|A| |B|)_ij + |bias_j|)`` for every correct
    evaluation: inputs each rounded once by ``u_in`` (TF32), products and K - 1 additions in any
    order and the output store, each rounded by at most ``u_work``.

    Args:
        K: the summed length.
        u_work: the unit roundoff of the accumulation and of the stored output (the larger one).
        u_in: the relative rounding of each operand before the products (0 when exact).
        bias: True when a bias is added after the sum (one more rounding).
    """
    g = gamma(K + 1 + int(bias), u_work)
    # (1 + u_in)^2 (1 + g) - 1, expanded so that no digit cancels; rounded up by OWN_SLACK
    return (g + (2.0 * u_in + u_in * u_in) * (1.0 + g)) * OWN_SLACK


# ----------------------------------------------------------------------------- contractions


class Contraction:
    """``C = A B (+ bias)`` seen through products with probe matrices. Subclasses give, in float64,
    ``C[:, J] R`` and ``B[:, J] R`` for a slice J of the columns and ``A W``, each together with the
    product of the absolute values with nonnegative probes Ra (``|C[:, J]| Ra`` and so on), and
    the sizes."""

    K: int = 0           # summed length
    N: int = 0           # columns (probe length)
    rows: int = 0        # rows of C (all batches)
    bias: Optional[torch.Tensor] = None
    op: str = "matmul"
    device = None

    def c_pair(self, R: torch.Tensor, Ra: torch.Tensor, J: slice) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(C[:, J] R, |C[:, J]| Ra)`` in float64.

        Args:
            R: probes restricted to the columns J, len(J) x k.
            Ra: nonnegative probes for the magnitude product, len(J) x k'.
            J: the column slice.
        """
        raise NotImplementedError

    def b_pair(self, R: torch.Tensor, Ra: torch.Tensor, J: slice) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(B[:, J] R, |B[:, J]| Ra)`` in float64.

        Args:
            R: probes restricted to the columns J, len(J) x k.
            Ra: nonnegative probes for the magnitude product, len(J) x k'.
            J: the column slice.
        """
        raise NotImplementedError

    def a_pair(self, W: torch.Tensor, Wm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(A W, |A| Wm)`` in float64.

        Args:
            W: K x k (or batched) products of B with the probes.
            Wm: nonnegative K x k' products of |B| with nonnegative probes.
        """
        raise NotImplementedError

    def c_stats(self) -> Tuple[bool, float, float]:
        """(every element finite, rms, largest magnitude) of C."""
        raise NotImplementedError

    def operands_finite(self) -> bool:
        """True when A, B and the bias hold no infinity or NaN (``finite``)."""
        raise NotImplementedError


def _f64(t: torch.Tensor) -> torch.Tensor:
    # widening to float64 is exact for every float dtype Truestar stores
    return t.detach().to(torch.float64)


def _pair_mm(X: torch.Tensor, R: torch.Tensor, Ra: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(X R, |X| Ra)`` in float64 from one widened copy of X (its absolute value taken in place)."""
    x = X.to(torch.float64, copy=True)
    a = torch.matmul(x, R)
    x.abs_()
    return a, torch.matmul(x, Ra)


def finite(t: Optional[torch.Tensor]) -> bool:
    """True when the sum of the elements is finite, which it is not when an element is an infinity
    or NaN. A sum of finite values that overflows also says False: the callers then defer or do not
    judge, which is always allowed (16 bit tensors are summed in float32).

    Args:
        t: a float tensor, or None (finite).
    """
    if t is None or t.numel() == 0:
        return True
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.sum(dtype=torch.float32)
    return math.isfinite(float(t.sum()))


def _stats(C: torch.Tensor) -> Tuple[bool, float, float]:
    if not finite(C):
        return False, math.nan, math.nan
    n = max(C.numel(), 1)
    ss = float(torch.linalg.vector_norm(C, dtype=torch.float64)) ** 2
    return True, math.sqrt(ss / n), float(C.abs().max()) if C.numel() else 0.0


class _Matmul(Contraction):
    """matmul (A of ..., M, K times B of K, N or of the same batch) and linear (B = w transposed).
    The operands stay in their own dtype; each product widens one block of rows or columns at a
    time (the same float64 values as widening the whole tensor)."""

    op = "matmul"
    ROWS = 1024           # rows of A widened at a time

    def __init__(self, a, b, c, bias=None, transpose_b: bool = False, op: str = "matmul"):
        self.op = op
        self.A = a.detach()
        B = b.detach()
        self.B = B.transpose(-1, -2) if transpose_b else B     # K x N (a view of w for a linear)
        self.C = c.detach()
        self.device = self.C.device
        self.bias = None if bias is None else _f64(bias).reshape(-1)
        self.K = int(self.A.shape[-1])
        self.N = int(self.B.shape[-1])
        self.rows = int(self.C.numel() // max(self.N, 1))

    def c_pair(self, R, Ra, J):
        return _pair_mm(self.C[..., J], R, Ra)

    def b_pair(self, R, Ra, J):
        return _pair_mm(self.B[..., J], R, Ra)

    def a_pair(self, W, Wm):
        A = self.A
        if W.dim() > 2 or A.dim() < 2:
            return _pair_mm(A, W, Wm)
        flat = A.reshape(-1, A.shape[-1])
        outs = [_pair_mm(flat[i:i + self.ROWS], W, Wm) for i in range(0, flat.shape[0], self.ROWS)]
        z = torch.cat([o[0] for o in outs], dim=0).reshape(*A.shape[:-1], W.shape[-1])
        zm = torch.cat([o[1] for o in outs], dim=0).reshape(*A.shape[:-1], Wm.shape[-1])
        return z, zm

    def c_stats(self):
        return _stats(self.C)

    def operands_finite(self):
        return finite(self.A) and finite(self.B) and finite(self.bias)


class _Conv2d(Contraction):
    """conv2d (groups 1) as an implicit GEMM: rows (n, i, j), columns the output channels o,
    K = c kh kw. ``A W`` is the sum over taps of the input patches times W, the order of the
    float64 reference (ir/reference.py _conv2d)."""

    op = "conv2d"

    def __init__(self, x, w, c, bias, stride, padding, dilation):
        self.x = _f64(x)
        self.w = _f64(w)
        self.C = _f64(c)
        self.device = self.C.device
        self.bias = None if bias is None else _f64(bias).reshape(-1)
        self.stride, self.padding, self.dilation = stride, padding, dilation
        o, cg, kh, kw = self.w.shape
        self.K = int(cg * kh * kw)
        self.N = int(o)
        self.rows = int(self.C.numel() // max(o, 1))
        self._xp = {}
        self._wa = None
        self._ca = None

    def _padded(self, absolute):
        if absolute not in self._xp:
            x = self.x.abs() if absolute else self.x
            (ph, pw) = self.padding
            n, c, h, wd = x.shape
            xp = torch.zeros((n, c, h + 2 * ph, wd + 2 * pw), dtype=x.dtype, device=x.device)
            xp[:, :, ph:ph + h, pw:pw + wd] = x
            self._xp[absolute] = xp
        return self._xp[absolute]

    def c_times(self, R, J, absolute=False):
        if absolute and self._ca is None:
            self._ca = self.C.abs()
        return torch.einsum("nohw,op->nhwp", (self._ca if absolute else self.C)[:, J], R)

    def b_times(self, R, J, absolute=False):
        if absolute and self._wa is None:
            self._wa = self.w.abs()
        return torch.einsum("ocuv,op->cuvp", (self._wa if absolute else self.w)[J], R)

    def a_times(self, W, absolute=False):
        xp = self._padded(absolute)
        sh, sw = self.stride
        dh, dw = self.dilation
        _, _, kh, kw = self.w.shape
        oh, ow = self.C.shape[2], self.C.shape[3]
        out = None
        for u in range(kh):
            for v in range(kw):
                r0, c0 = u * dh, v * dw
                patch = xp[:, :, r0:r0 + sh * (oh - 1) + 1:sh, c0:c0 + sw * (ow - 1) + 1:sw]
                t = torch.einsum("nchw,cp->nhwp", patch, W[:, u, v, :])
                out = t if out is None else out + t
        return out

    def c_pair(self, R, Ra, J):
        return self.c_times(R, J), self.c_times(Ra, J, True)

    def b_pair(self, R, Ra, J):
        return self.b_times(R, J), self.b_times(Ra, J, True)

    def a_pair(self, W, Wm):
        return self.a_times(W), self.a_times(Wm, True)

    def c_stats(self):
        return _stats(self.C)

    def operands_finite(self):
        return finite(self.x) and finite(self.w) and finite(self.bias)


def _pair(v) -> Tuple[int, int]:
    if isinstance(v, int):
        return v, v
    v = list(v)
    return (int(v[0]), int(v[0])) if len(v) == 1 else (int(v[0]), int(v[1]))


def contraction(op: str, inputs: List[Optional[torch.Tensor]], out: torch.Tensor, attrs=None) -> Optional[Contraction]:
    """The Contraction of one IR node, or None when the projection does not cover its form.

    Args:
        op: ``matmul``, ``linear`` or ``conv2d``.
        inputs: the node's input tensors as the step received them (bias may be None).
        out: the output the step computed.
        attrs: the node's attributes (conv2d stride, padding, dilation, groups).
    """
    attrs = attrs or {}
    if not out.is_floating_point() or any(t is not None and not t.is_floating_point() for t in inputs):
        return None
    if op == "matmul" and len(inputs) == 2:
        a, b = inputs
        if a is None or b is None or a.dim() < 2 or b.dim() < 2 or out.dim() < 2:
            return None
        if b.dim() > 2 and tuple(b.shape[:-2]) != tuple(a.shape[:-2]):
            return None
        return _Matmul(a, b, out)
    if op == "linear" and len(inputs) in (2, 3):
        x, w = inputs[0], inputs[1]
        bias = inputs[2] if len(inputs) == 3 else None
        if x is None or w is None or w.dim() != 2 or x.dim() < 1:
            return None
        return _Matmul(x, w, out, bias, transpose_b=True, op="linear")
    if op == "conv2d" and len(inputs) in (2, 3):
        x, w = inputs[0], inputs[1]
        bias = inputs[2] if len(inputs) == 3 else None
        if x is None or w is None or x.dim() != 4 or w.dim() != 4 or int(attrs.get("groups", 1)) != 1:
            return None
        return _Conv2d(x, w, out, bias, _pair(attrs.get("stride", 1)), _pair(attrs.get("padding", 0)),
                       _pair(attrs.get("dilation", 1)))
    return None


def work(con: Contraction) -> int:
    """M N K of the contraction: the products of its float64 reference.

    Args:
        con: the contraction.
    """
    return int(con.rows) * int(con.N) * int(con.K)


# ----------------------------------------------------------------------------- the projection


@dataclass
class Projection:
    """The residuals of one projection and the bounds that go with them, per row and probe (the
    last column is the all ones probe)."""
    s: torch.Tensor          # computed C r - (A (B r) + bias . r)
    own: torch.Tensor        # bound on |s - exact residual|: the check's own float64 rounding
    mag: torch.Tensor        # upper bound on (|A| |B| |r|)_i + |bias| . |r|
    K: int
    N: int
    seconds: float = 0.0


def probes(n: int, k: int, kind: str = "gaussian", seed: Optional[int] = None, device=None) -> torch.Tensor:
    """k probe vectors of length n as an n x k float64 matrix: standard Gaussian (default) or
    Rademacher (+1 or -1, each with probability 1/2). A fresh seed from os.urandom unless given:
    the soundness math assumes the fault does not depend on the probes.

    Args:
        n: the probe length (the columns of C).
        k: how many probes.
        kind: ``gaussian`` or ``rademacher``.
        seed: a fixed seed (tests and the fault injection study), or None for a fresh one.
        device: where the probes live (the device of the operands).
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(int.from_bytes(os.urandom(8), "little") if seed is None else int(seed))
    if kind == "gaussian":
        R = torch.randn((n, k), generator=g, dtype=torch.float64)
    elif kind == "rademacher":
        R = torch.randint(0, 2, (n, k), generator=g).to(torch.float64) * 2.0 - 1.0
    else:
        raise ValueError(f"[TS023] probe kind {kind!r}: gaussian or rademacher")
    return R if device is None else R.to(device)


def blocks(n: int, block: int) -> List[slice]:
    """The column blocks of the blocked projection: ``ceil(n / block)`` slices of nearly equal
    length that cover 0 .. n - 1.

    Args:
        n: the number of columns.
        block: the largest block length.
    """
    nb = max(1, -(-n // max(1, block)))
    edges = [round(i * n / nb) for i in range(nb + 1)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def project(con: Contraction, R: torch.Tensor, block: Optional[int] = None, tight: bool = True) -> Projection:
    """Residuals ``C r - (A (B r) + bias . r)`` for every probe column of R restricted to each
    column block (``blocks(N, block)``; one block when None), plus the all ones probe over every
    column (the last column), with a rigorous bound on their float64 evaluation error and the
    magnitudes ``|A| |B| |r|``. Columns are ordered block by block, k probes each.

    Args:
        con: the contraction.
        R: the probes, N x k float64 on the operands' device.
        block: the column block length, or None for the whole row.
        tight: True computes ``|A| |B| |r|`` for every probe; False bounds it by ``max |r_J|`` times
            ``|A| |B| 1_J`` per block (one magnitude column per block, about half the products).
    """
    import time
    t0 = time.perf_counter()
    N, K = con.N, con.K
    segs = [(J, R[J]) for J in blocks(N, block or N)]
    segs.append((slice(0, N), torch.ones((N, 1), dtype=torch.float64, device=R.device)))

    ys, yms, ws, wms, bs, bms, scale = [], [], [], [], [], [], []
    for J, RJ in segs:
        RA = RJ.abs()
        y, ym = con.c_pair(RJ, RA, J)
        if tight or RJ.shape[1] == 1:
            w, wm = con.b_pair(RJ, RA, J)
            scale.append(None)
        else:
            w, wm = con.b_pair(RJ, torch.ones((RJ.shape[0], 1), dtype=torch.float64, device=RJ.device), J)
            scale.append(RA.amax(dim=0))       # |r_j| <= max over the block, per probe
        ys.append(y)
        yms.append(ym)
        ws.append(w)
        wms.append(wm)
        if con.bias is not None:
            bv = con.bias[J]
            bs.append(bv @ RJ)
            bms.append(bv.abs() @ RJ.abs())
    z, abm = con.a_pair(torch.cat(ws, dim=-1), torch.cat(wms, dim=-1))
    del ws, wms
    if not tight:
        cols, at = [], 0
        for sc in scale:
            if sc is None:
                cols.append(abm[..., at:at + 1])
            else:
                cols.append(abm[..., at:at + 1] * sc)
            at += 1
        abm = torch.cat(cols, dim=-1)
    if bs:
        z = z + torch.cat(bs, dim=-1)
    s = torch.cat(ys, dim=-1) - z
    del z, ys
    cm = torch.cat(yms, dim=-1)
    bm = torch.cat(bms, dim=-1) if bms else None
    gN, gK = gamma(N + 1), gamma(K + 1)
    # upper bounds on the exact nonnegative sums: a float64 sum of nonnegative terms is at least
    # (1 - gamma) times the exact one, so exact <= computed / (1 - gamma)
    cm = cm / (1.0 - gN)
    abm = abm / ((1.0 - gN) * (1.0 - gK))
    if bm is not None:
        bm = bm / (1.0 - gN)
    u = U64
    # |s - (C r - A B r - bias . r)| <= gN |C||r| + (gN + gK + gK gN + 4u) |A||B||r|
    #                                  + (gN + 4u) |bias||r| + 2u |C||r| (the two last roundings)
    own = (gN + 2 * u) * cm + (gN + gK + gK * gN + 4 * u) * abm
    if bm is not None:
        own = own + (gN + 4 * u) * bm
    own = own * OWN_SLACK + (2 * (K + N) + 8) * SUBNORMAL
    mag = abm if bm is None else abm + bm
    return Projection(s=s, own=own, mag=mag, K=K, N=N, seconds=time.perf_counter() - t0)


@dataclass
class PrefilterVerdict:
    """The first call verdict of the projection: ``accepted`` (every element within the bar, but
    for a miss probability at most ``miss``) or deferred to the full float64 reference."""
    accepted: bool
    reason: str
    ratio: float = math.inf          # largest (|s| + own) over the acceptance threshold tau
    tau: float = 0.0
    delta: float = 0.0               # the smallest error an element over the bar can have
    miss: float = 1.0                # the probability bound of accepting an element over the bar
    probes: int = 0
    kind: str = "gaussian"
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def per_probe_miss(kind: str, tau: float, delta: float, rho: float) -> float:
    """The probability that one probe leaves a row with an element over the bar at most tau.

    Gaussian: the residual of a row is exactly normal with standard deviation ``||E_i||_2``, which
    is at least ``delta`` (case A) or ``rho`` (case B), so the probability is at most
    ``sqrt(2/pi) tau / min(delta, rho)``. Rademacher: at most 1/2 when ``tau < delta`` (conditioning
    on the sign that multiplies the element over the bar), and at most ``1 - (1 - tau^2/rho^2)^2 / 3``
    in case B (Paley Zygmund with the fourth moment bound ``3 sigma^4``).

    Args:
        kind: ``gaussian`` or ``rademacher``.
        tau: the acceptance threshold on |residual|.
        delta: the smallest error of an element over the bar (case A).
        rho: the row norm of case B.
    """
    m = min(delta, rho)
    if m <= 0 or tau >= m:
        return 1.0
    if kind == "gaussian":
        return min(1.0, SQRT_2_PI * tau / m)
    a = 0.5
    b = 1.0 - (1.0 - (tau / rho) ** 2) ** 2 / 3.0
    return min(1.0, max(a, b))


def prefilter(con: Contraction, tol: float, floor_frac: float, k: Optional[int] = None, miss: Optional[float] = None,
              kind: str = "gaussian", seed: Optional[int] = None, block: Optional[int] = -1) -> PrefilterVerdict:
    """Accept the contraction's output against the elementwise bar of kernel.verify (every element
    within ``tol * max(|ref_ij|, lo)``, ``lo = max(min(floor_frac rms(ref), max|ref|), 1e-6)``) when
    the projection says so with a miss probability at most ``miss``; otherwise defer. Never raises
    on a wrong output: a deferred contraction gets the full float64 check.

    Args:
        con: the contraction.
        tol: the bar's tolerance (the strictest of the checks it stands for).
        floor_frac: the bar's element floor as a fraction of rms(ref) (the smallest of those checks).
        k: Gaussian (or Rademacher) probes per column block (None: PROBES).
        miss: the target miss probability (None: MISS); the acceptance threshold follows from it and k.
        kind: ``gaussian`` (default) or ``rademacher``.
        seed: fixed probes (tests), or None for fresh ones.
        block: the column block length of the projection (-1: BLOCK), or None for whole rows.
    """
    import time
    t0 = time.perf_counter()
    k = PROBES if k is None else int(k)
    miss = MISS if miss is None else float(miss)
    block = BLOCK if block == -1 else block
    fin, rms_c, max_c = con.c_stats()
    if not fin or not con.operands_finite():
        return PrefilterVerdict(False, "a value is not finite", probes=k, kind=kind,
                                seconds=time.perf_counter() - t0)
    if con.rows * con.N < 2 or con.N < 1:
        return PrefilterVerdict(False, "too small", probes=k, kind=kind, seconds=time.perf_counter() - t0)
    lo_c = min(floor_frac * rms_c, max_c)
    big = max(lo_c, DEN_FLOOR)
    # case A: every row of E has 2 norm <= rho, so rms(ref) >= (1 - THETA) rms(C) and
    # max|ref| >= (1 - THETA) max|C|; the denominators of the bar are then at least L
    rho = THETA * min(math.sqrt(con.N) * rms_c, max_c)
    R = probes(con.N, k, kind, seed, device=con.device)
    nb = len(blocks(con.N, block or con.N))
    P = project(con, R, block, tight=False)
    # the float64 reference's own distance from the exact product, at most gamma_{K+2} max(|A||B| + |b|)
    ref_err = gamma(con.K + 2) * float(P.mag[..., -1].max()) * OWN_SLACK
    # case A: rms(ref) >= (1 - THETA) rms(C) - ref_err and max|ref| >= (1 - THETA) max|C| - ref_err,
    # so every denominator of the bar is at least L
    L = max((1.0 - THETA) * lo_c - floor_frac * ref_err, DEN_FLOOR)
    delta = tol * L - ref_err
    if delta <= 0 or rho <= 0:
        return PrefilterVerdict(False, "the bar is below the float64 reference's own error", delta=delta,
                                probes=k, kind=kind, seconds=time.perf_counter() - t0)
    q = miss ** (1.0 / k)
    # case B: a row with ||E_i||_2 > rho has a block J with ||E_iJ||_2 > rho / sqrt(nb)
    rho_b = rho / math.sqrt(nb)
    m = min(delta, rho_b)
    if kind == "gaussian":
        tau = m * q / SQRT_2_PI
    else:
        tau = m / 4.0
    p1 = per_probe_miss(kind, tau, delta, rho_b)
    bound = p1 ** k
    worst = float((P.s[..., :-1].abs() + P.own[..., :-1]).max())
    ratio = worst / tau if tau > 0 else math.inf
    ok = worst <= tau and bound <= miss * (1.0 + 1e-9) and math.isfinite(worst)
    reason = "accepted" if ok else (
        f"largest residual {worst:.3g} > threshold {tau:.3g}" if worst > tau else
        f"miss bound {bound:.3g} above the target {miss:.3g} with {k} {kind} probes")
    return PrefilterVerdict(ok, reason, ratio=ratio, tau=tau, delta=delta, miss=bound, probes=k, kind=kind,
                            seconds=time.perf_counter() - t0,
                            extra={"rms": rms_c, "max": max_c, "lo": big, "rho": rho, "worst": worst, "blocks": nb,
                                   "projection_seconds": P.seconds})


@dataclass
class FaultVerdict:
    """A later call's projection: ``ok`` unless a residual proves an element outside every correct
    evaluation's rounding bound (then ``row``, ``probe`` and ``excess`` name the worst)."""
    ok: bool
    excess: float = 0.0              # the largest (|s| - own) / (c_w mag); over 1 refuses
    row: int = -1
    probe: int = -1
    c_w: float = 0.0
    judged: bool = True
    reason: str = ""
    seconds: float = 0.0


def fault_check(con: Contraction, u_work: float, u_in: float = 0.0, k: Optional[int] = None,
                seed: Optional[int] = None, kind: str = "gaussian", block: Optional[int] = -1) -> FaultVerdict:
    """The later call check: refuse only when ``|s_i| - own_i > c_w mag_i`` for some row i and
    probe, which proves ``|E_ij| > c_w (|A||B|)_ij + c_w |bias_j|`` for some j (``|s_i| <= sum_j
    |E_ij| |r_j|``, the sum over the probe's column block), so no correct evaluation in the working
    precision summing in any order can raise it. The probes are k random ones per column block and
    the all ones vector over every column. Non finite values are not judged.

    Args:
        con: the contraction.
        u_work: the unit roundoff of the working precision (accumulation and stored output).
        u_in: the operands' own rounding before the products (TF32: 2**-11), else 0.
        k: random probes per column block besides the all ones probe (None: PROBES).
        seed: fixed probes (tests), or None for fresh ones.
        kind: ``gaussian`` (default) or ``rademacher``.
        block: the column block length (-1: BLOCK), or None for whole rows.
    """
    import time
    t0 = time.perf_counter()
    k = PROBES if k is None else int(k)
    block = BLOCK if block == -1 else block
    if not con.c_stats()[0] or not con.operands_finite():
        return FaultVerdict(True, judged=False, reason="a value is not finite", seconds=time.perf_counter() - t0)
    cw = correct_bound(con.K, u_work, u_in, con.bias is not None)
    if not math.isfinite(cw) or cw >= 1.0:
        return FaultVerdict(True, judged=False, c_w=cw, reason="the working precision bounds nothing at this K",
                            seconds=time.perf_counter() - t0)
    R = probes(con.N, k, kind, seed, device=con.device)
    P = project(con, R, block)
    lim = cw * P.mag * OWN_SLACK
    over = (P.s.abs() - P.own) / lim.clamp_min(1e-300)
    flat = over.reshape(-1)
    i = int(torch.argmax(flat))
    worst = float(flat[i])
    cols = over.shape[-1]
    return FaultVerdict(worst <= 1.0, excess=worst, row=i // cols, probe=i % cols, c_w=cw,
                        seconds=time.perf_counter() - t0)


# ----------------------------------------------------------------------------- integers


def _mod(t: torch.Tensor) -> torch.Tensor:
    return torch.remainder(t, P61)


def _mul_pow2(x: torch.Tensor, s: int) -> torch.Tensor:
    """x * 2**s mod p for x in [0, p), s >= 0, 16 bits at a time (2**61 = 1 mod p)."""
    while s > 0:
        t = min(s, 16)
        hi = x >> (61 - t)                       # the bits that pass 2**61
        lo = (x & ((1 << (61 - t)) - 1)) << t    # below 2**61
        x = _mod(hi + lo)
        s -= t
    return x


def matvec_mod_p(Mx: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``Mx @ v mod p`` exactly in int64 for an integer matrix (entries reduced mod p first) and
    a vector or matrix ``v`` with entries in [0, p): 16 bit limbs of both, partial sums of at most
    2**28 terms below 2**60 each, reduced after every chunk.

    Args:
        Mx: an integer tensor (..., m, n).
        v: an int64 tensor (n, k) or (..., n, k) with entries in [0, p).
    """
    A = _mod(Mx.to(torch.int64))
    n = A.shape[-1]
    chunk = 1 << 20
    limbs_a = [(A >> (16 * i)) & 0xFFFF for i in range(4)]
    limbs_v = [(v >> (16 * j)) & 0xFFFF for j in range(4)]
    out = None
    for i, la in enumerate(limbs_a):
        for j, lv in enumerate(limbs_v):
            acc = None
            for c0 in range(0, n, chunk):
                part = _mod(torch.matmul(la[..., c0:c0 + chunk], lv[..., c0:c0 + chunk, :]))
                acc = part if acc is None else _mod(acc + part)
            term = _mul_pow2(acc, 16 * (i + j))
            out = term if out is None else _mod(out + term)
    return out


def exact_check_mod_p(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, k: int = 2,
                      seed: Optional[int] = None) -> Tuple[bool, float]:
    """For an exact integer contraction ``c = a @ b`` (int8 operands with int32 or int64
    accumulation): compare ``c r`` with ``a (b r)`` modulo ``p = 2**61 - 1`` for k random r with
    entries uniform in [0, p). Returns (equal, miss bound). A wrong c (a nonzero row of c - a b
    mod p) is equal on one probe with probability at most 1/p (Schwartz Zippel: a nonzero linear
    form vanishes on at most 1/p of the points), so on all k with at most ``p**-k``.

    Args:
        a: integer tensor (..., M, K).
        b: integer tensor (K, N) or (..., K, N).
        c: integer tensor (..., M, N): the claimed exact product.
        k: random probes.
        seed: fixed probes (tests), or None for fresh ones.
    """
    if a.is_floating_point() or b.is_floating_point() or c.is_floating_point():
        raise TypeError("[TS023] exact_check_mod_p: integer tensors only")
    g = torch.Generator(device="cpu")
    g.manual_seed(int.from_bytes(os.urandom(8), "little") if seed is None else int(seed))
    N = c.shape[-1]
    r = torch.randint(0, 1 << 62, (N, k), generator=g, dtype=torch.int64) % P61
    r = r.to(c.device)
    lhs = matvec_mod_p(c, r)
    rhs = matvec_mod_p(a, matvec_mod_p(b, r))
    return bool(torch.equal(lhs, rhs)), float(P61) ** -k
