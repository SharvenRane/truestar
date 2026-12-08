"""Checksums of GEMM outputs and tripwires of softmax and layer norm outputs on every call, each with
a tolerance derived from a stated arithmetic premise, so a breach is a refusal (docs/CHECKSUMS.md).

Author: Sharven Rane, 2026-12-07. Plan 0.4 insert 11b. Written from the mathematics of checksum
matrix products (the row sums of ``C = A B`` are ``A (B e)``, the column sums ``(e^T A) B``) and of
floating point error analysis (``gamma_n = n u / (1 - n u)``); no code was taken from any
implementation.

Opt in with ``TRUESTAR_CHECKSUMS`` (``off`` by default; ``gemm``, ``tripwires`` or ``all``). The
kernel layer then checks every call of a matched kernel that its first call check did not judge on
that call: the check reads the kernel's inputs and outputs and never writes them, so no output bit
changes, and with the switch off nothing here runs (the default program bits are those of the base).

The premise (P). Every Truestar kernel output this module judges was computed with

* products exact or rounded once, each addition (in any order, split, tree, binned or order free
  form, fused or not) losing at most ``U_ACC = 2**-23`` relative (round to nearest in float32 loses
  ``2**-24``; truncation with a 24 bit significand ``2**-23``; float64 or exact sums less), and an
  absolute ``2**-149`` at most where a product falls below the float32 normal range;
* a division (or a multiply by a computed reciprocal) within ``4 U_ACC`` relative, and ``rsqrt``
  within ``RSQRT_REL = 2**-19`` relative (16 float32 ulps; docs/SEMANTICS.md states 4 ulps for the
  CPU executor's float32 ``rsqrt``, the GPU libraries' single precision reciprocal square roots
  are within 2 ulps); a softmax's two evaluations of ``exp`` of one computed argument (in its
  numerator and in its sum) within ``EXP_REL = 2**-19`` of each other's exact value, plus
  ``2**-149`` absolute below the normal range;
* the store rounding to the output dtype to nearest (``u_out``: 2**-24 float32, 2**-11 float16,
  2**-8 bfloat16; ``eta_out`` below the normal range).

TF32 operands (a GEMM compiled with ``allow_tf32``) add their own rounding. Every bound below is
evaluated in float64 with the checker's own rounding errors added (``gamma_n(2**-53)`` terms), so
for a kernel that meets P no breach can occur, whatever its inputs. That is what the tests check:
emulated kernels at the edge of P on adversarial inputs never breach, and an output moved just past
the bound always does (tests/test_checksums.py).

What a check sees. A GEMM checksum sees a fault that moves a row sum or a column sum by more than
the bound, which grows like ``K u`` times the row's ``|A||B|`` sum: exponent and high mantissa bit
flips, not last bit drift. The softmax row sum sees a change of more than about ``n * 2**-22`` in a
row; the layer norm tripwire judges every element against a float64 recomputation from the input,
within about ``2**-19`` of the element's size.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..codes import CodedError
from . import ir

U64 = 2.0 ** -53
U_ACC = 2.0 ** -23          # P: per addition, per product rounding, per elementwise op
DIV_REL = 4 * U_ACC         # P: a division or a multiply by a computed reciprocal
RSQRT_REL = 2.0 ** -19      # P: rsqrt (16 float32 ulps)
EXP_REL = 2.0 ** -19        # P: exp, where a softmax's numerator and sum may evaluate it apart
ETA_ACC = 2.0 ** -149       # P: absolute error of a float32 product below the normal range
TF32_REL = 2.0 ** -10       # a TF32 operand rounding (truncation allowed)
_U_OUT = {"float64": 2.0 ** -53, "float32": 2.0 ** -24, "float16": 2.0 ** -11, "bfloat16": 2.0 ** -8}
_ETA_OUT = {"float64": 2.0 ** -1074, "float32": 2.0 ** -149, "float16": 2.0 ** -24, "bfloat16": 2.0 ** -133}
_MAX_OUT = {"float64": 1.7976931348623157e308, "float32": 3.4028234663852886e38, "float16": 65504.0,
            "bfloat16": 3.3895313892515355e38}

MODES = ("off", "gemm", "tripwires", "all")


class ChecksumsSwitchError(CodedError, ValueError):
    """TS2313: ``TRUESTAR_CHECKSUMS`` has a value other than off, gemm, tripwires or all, or is on
    while a CUDA graph is captured (a replay would run no check).

    Args:
        The arguments are those of ValueError: the message, naming the value.
    """

    code = "TS2313"


class ChecksumBreachError(CodedError, RuntimeError):
    """TS2310: the row or column sums of a GEMM kernel's output differ from ``A (B e)`` or
    ``(e^T A) B`` by more than the derived tolerance: under the premise no correct GEMM can, so the
    output is refused.

    Args:
        msg: the message, naming the kernel, the worst row or column, the difference and the tolerance.
        result: the :class:`GemmCheck`.

    Attributes:
        result: the :class:`GemmCheck`.
    """

    code = "TS2310"

    def __init__(self, msg, result=None):
        super().__init__(msg)
        self.result = result


class SoftmaxTripwireError(CodedError, RuntimeError):
    """TS2311: a softmax kernel's output row breaks an invariant every correct softmax keeps: a NaN
    in a row that is not all NaN, an infinite or negative value, a value above the derived upper
    bound, or a row sum outside 1 plus or minus the derived bound.

    Args:
        msg: the message, naming the kernel, the row and the invariant.
        result: the :class:`TripwireCheck`.

    Attributes:
        result: the :class:`TripwireCheck`.
    """

    code = "TS2311"

    def __init__(self, msg, result=None):
        super().__init__(msg)
        self.result = result


class LayerNormTripwireError(CodedError, RuntimeError):
    """TS2312: an element of a layer norm kernel's output is further from the float64 recomputation
    from the kernel's input than the derived bound, or is not finite where the input row is.

    Args:
        msg: the message, naming the kernel, the element, the difference and the bound.
        result: the :class:`TripwireCheck`.

    Attributes:
        result: the :class:`TripwireCheck`.
    """

    code = "TS2312"

    def __init__(self, msg, result=None):
        super().__init__(msg)
        self.result = result


def mode() -> str:
    """TRUESTAR_CHECKSUMS: off (default), gemm, tripwires or all."""
    v = os.environ.get("TRUESTAR_CHECKSUMS", "off").strip().lower()
    if v in ("", "0", "off", "no", "false"):
        return "off"
    if v in ("1", "on"):
        return "all"
    if v not in MODES:
        raise ChecksumsSwitchError(f"[TS2313] TRUESTAR_CHECKSUMS={v!r}: use off, gemm, tripwires or all")
    return v


def enabled() -> bool:
    """True when TRUESTAR_CHECKSUMS asks for any check."""
    return mode() != "off"


def gamma(n: int, u: float) -> float:
    """``n u / (1 - n u)``: the relative error bound of n roundings of unit u (inf when n u >= 1)."""
    nu = n * u
    return nu / (1.0 - nu) if nu < 1.0 else math.inf


def _up(c: float, k: int = 4) -> float:
    """c moved up by k ulps (a coefficient computed with a few float64 roundings, rounded upward)."""
    for _ in range(k):
        c = math.nextafter(c, math.inf)
    return c


# ------------------------------------------------------------------ results


@dataclass
class GemmCheck:
    """One GEMM checksum. ``ratio``: the largest |difference| / tolerance over every row and column
    sum (above 1: a breach). ``rows`` and ``cols``: (batch, index) of the breached sums. ``located``:
    (batch, row, col) when exactly one row and one column breach (a single faulty element), else
    None. ``skipped``: why nothing was judged ("" when judged), e.g. non finite operands."""
    breach: bool
    ratio: float
    rows: List[Tuple[int, int]]
    cols: List[Tuple[int, int]]
    located: Optional[Tuple[int, int, int]]
    worst: str
    skipped: str = ""
    seconds: float = 0.0


@dataclass
class TripwireCheck:
    """One softmax or layer norm tripwire. ``ratio``: the largest |difference| / bound (above 1: a
    breach). ``rows``: rows that breach. ``why``: the first breached invariant. ``judged``: rows
    judged; ``skipped_rows``: rows left unjudged (non finite inputs, all NaN softmax rows)."""
    breach: bool
    ratio: float
    rows: List[int]
    why: str
    judged: int
    skipped_rows: int
    seconds: float = 0.0


# ------------------------------------------------------------------ GEMM checksums


def gemm_check(A, B, C, out_dtype: str = "float32", tf32: bool = False, bias=None,
               in_dtypes: Tuple[str, str] = ("float32", "float32"), detail: Optional[Dict] = None,
               columns: bool = False) -> GemmCheck:
    """Check ``C`` against ``A B`` (plus an addend ``bias``: a bias row or a residual) by row and
    column sums.

    Derivation (docs/CHECKSUMS.md, section 2). With ``s = A B + R`` exact (R the addend, 0 without),
    P gives per element ``|C_ij - s_ij| <= g (|A||B| + |R|)_ij + u_out |C_ij| + K' eta_acc + eta_out``
    with ``g = gamma_(K'+1)(U_ACC)`` (``K' = K`` plus 1 with an addend: one more addition, before or
    after a rounding of the sum, any order). Summed over a row: ``|sum_j C_ij - (A (B e))_i - (R e)_i|
    <= g P_i + u_out Q_i + N (K' eta_acc + eta_out)`` with ``P = |A| (|B| e) + |R| e`` and ``Q = |C| e``. The float64 evaluation of the two sums
    and of P and Q adds at most ``gamma_(N+K'+4)(2**-53) P + gamma_(N+1)(2**-53) Q``, and P and Q
    are at most their computed values over ``1 - gamma``. The columns are the same with M for N.

    Args:
        A: (nb, M, K) tensor (torch, any device).
        B: (nb, K, N) tensor.
        C: (nb, M, N) tensor, the kernel's output.
        out_dtype: the output dtype name (its store rounding).
        tf32: the operands were rounded to TF32 inside the kernel.
        bias: None or the addend, a tensor that broadcasts to (nb, M, N).
        in_dtypes: the operand dtype names (float64 operands with a float64 output: U_ACC is 2**-52).
        detail: when a dict, it receives the float64 tensors ``row_diff``, ``row_tol`` (nb, M) and,
            when the columns run, ``col_diff`` and ``col_tol`` (nb, N).
        columns: also check the column sums when no row breaches (they always run after a row
            breach, to locate the fault: one row and one column breached name one element).
    Returns:
        a :class:`GemmCheck`.
    """
    import torch

    t0 = time.perf_counter()
    f64t = torch.float64
    nb, M, K = A.shape
    N = B.shape[-1]
    f64 = out_dtype == "float64" and all(d == "float64" for d in in_dtypes)
    u_acc = 2.0 ** -52 if f64 else U_ACC
    eta_acc = 2.0 ** -1074 if f64 else ETA_ACC
    k_eff = K + (1 if bias is not None else 0)
    g = gamma(k_eff + 1, u_acc)
    if tf32:
        t = (1 + TF32_REL) ** 2 - 1
        g = g * (1 + t) + t
    u_o, eta_o = _U_OUT.get(out_dtype, 2.0 ** -24), _ETA_OUT.get(out_dtype, 2.0 ** -149)
    lim = min(_MAX_OUT.get(out_dtype, 3.4e38), _MAX_OUT["float32"] if not f64 else _MAX_OUT["float64"])

    def tol(P, Q, n_sum):
        gp, gq = gamma(n_sum + k_eff + 4, U64), gamma(n_sum + 1, U64)
        cP = _up((g + gp) / (1.0 - gp)) if gp < 1 else math.inf
        cQ = _up((u_o + gq) / (1.0 - gq)) if gq < 1 else math.inf
        c0 = _up(n_sum * (k_eff * eta_acc + eta_o) + 4 * (n_sum + k_eff) * 2.0 ** -1074)
        return (cP * P + cQ * Q + c0) * _up(1.0 + 8 * U64)

    def judge(d, tl, P, rho, Cnonfin, n_sum):
        # a non finite C element is impossible in a sum whose partial sums cannot reach the overflow
        # threshold (|partial| <= (1 + g) P under P); a sum with non finite operands is not judged
        ops = torch.isfinite(P) & torch.isfinite(rho)
        can = (P * _up((1 + g) * (1 + 2 * gamma(n_sum + k_eff + 4, U64)))) < lim
        br = ops & torch.where(Cnonfin, can, d > tl)
        ratio = torch.where(ops & ~Cnonfin, d / tl.clamp_min(1e-300), torch.zeros_like(d))
        ratio = torch.where(br & Cnonfin, torch.full_like(d, math.inf), ratio)
        return br, ratio, ops

    # rows: sum_j C_ij against A (B e), P = |A| (|B| e) (+ the addend's sums)
    Ad = A.to(f64t)
    be = B.sum(-1, dtype=f64t).unsqueeze(-1)                                 # (nb, K, 1)
    abe = B.abs().sum(-1, dtype=f64t).unsqueeze(-1)
    rho = (Ad @ be)[..., 0]
    P = (Ad.abs_() @ abe)[..., 0]
    del Ad
    r = C.sum(-1, dtype=f64t)
    Q = C.abs().sum(-1, dtype=f64t)
    if bias is not None:
        R = bias.expand(nb, M, N)
        rho = rho + R.sum(-1, dtype=f64t)
        P = P + R.abs().sum(-1, dtype=f64t)
    tr = tol(P, Q, N)
    dr = (r - rho).abs()
    nonfin_r = ~torch.isfinite(r) | ~torch.isfinite(Q)
    br, ratio_r, ops_r = judge(dr, tr, P, rho, nonfin_r, N)
    if detail is not None:
        detail.update(row_diff=dr, row_tol=tr)
    rows = [tuple(int(v) for v in t) for t in torch.nonzero(br).tolist()]
    rmax = float(ratio_r.max()) if ratio_r.numel() else 0.0
    unjudged = int((~ops_r).sum())
    skipped = "" if not unjudged else f"{unjudged} of {nb * M} rows not judged (non finite operands)"
    cols, cmax, located, worst = [], 0.0, None, ""
    if rows or columns:
        # columns: sum_i C_ij against (e^T A) B, to locate a fault (or on request)
        Bd = B.to(f64t)
        ea = A.sum(-2, dtype=f64t).unsqueeze(-2)                             # (nb, 1, K)
        eaa = A.abs().sum(-2, dtype=f64t).unsqueeze(-2)
        rhoc = (ea @ Bd)[:, 0, :]
        Pc = (eaa @ Bd.abs_())[:, 0, :]
        del Bd
        c = C.sum(-2, dtype=f64t)
        Qc = C.abs().sum(-2, dtype=f64t)
        if bias is not None:
            rhoc = rhoc + R.sum(-2, dtype=f64t)
            Pc = Pc + R.abs().sum(-2, dtype=f64t)
        tc = tol(Pc, Qc, M)
        dc = (c - rhoc).abs()
        bc, ratio_c, _ = judge(dc, tc, Pc, rhoc, ~torch.isfinite(c) | ~torch.isfinite(Qc), M)
        if detail is not None:
            detail.update(col_diff=dc, col_tol=tc)
        cols = [tuple(int(v) for v in t) for t in torch.nonzero(bc).tolist()]
        cmax = float(ratio_c.max()) if ratio_c.numel() else 0.0
        if len(rows) == 1 and len(cols) == 1 and rows[0][0] == cols[0][0]:
            located = (rows[0][0], rows[0][1], cols[0][1])
        if cols and (cmax > rmax or not rows):
            b, j = max(cols, key=lambda t: float(ratio_c[t]))
            worst = (f"column {j} of batch {b}: sum {float(c[b, j])!r} vs {float(rhoc[b, j])!r}, "
                     f"difference {float(dc[b, j]):.3e} over tolerance {float(tc[b, j]):.3e}")
    if rows and not worst:
        b, i = max(rows, key=lambda t: float(ratio_r[t]))
        worst = (f"row {i} of batch {b}: sum {float(r[b, i])!r} vs {float(rho[b, i])!r}, "
                 f"difference {float(dr[b, i]):.3e} over tolerance {float(tr[b, i]):.3e}")
    return GemmCheck(bool(rows or cols), max(rmax, cmax), rows, cols, located, worst, skipped,
                     time.perf_counter() - t0)


# ------------------------------------------------------------------ softmax tripwire


def softmax_bounds(n: int, out_dtype: str = "float32") -> Tuple[float, float, float]:
    """(lo, hi, top) for a softmax row of n terms under P: every correct row sum lies in [lo, hi]
    and every element in [+0, top]. Derivation (docs/CHECKSUMS.md, section 3): with ``e_j`` the
    computed exponentials (any accuracy; the numerator and the sum read the same values) and
    ``S`` their computed sum, ``S = (1 + t) sum e``, ``|t| <= gamma = gamma_(n+1)(U_ACC)`` (non
    negative terms, any order), ``q_j = e'_j / S`` computed within ``(1 +- DIV_REL)``, where the
    numerator's ``e'_j`` is ``e_j`` itself or another evaluation within ``(1 +- EXP_REL) / (1 -+
    EXP_REL)`` of it plus ``2**-148`` absolute, so the q sum to ``1 / (1 + t)`` times those factors,
    and the store adds ``u_out |p| + eta_out`` per element. The accuracy of exp itself cancels: the
    same value enters a term and the sum, and ``S >= max e_j`` (the max term is exp(0))."""
    g = gamma(n + 1, U_ACC)
    u_o, eta_o = _U_OUT.get(out_dtype, 2.0 ** -24), _ETA_OUT.get(out_dtype, 2.0 ** -149)
    if g >= 1:
        return -math.inf, math.inf, math.inf
    ex_lo, ex_hi = (1 - EXP_REL) / (1 + EXP_REL), (1 + EXP_REL) / (1 - EXP_REL)
    ab = n * 2.0 ** -148 / (1 - EXP_REL)             # the absolute part over S >= exp(0) (1 - EXP_REL)
    lo = ((1 - DIV_REL) * (ex_lo / (1 + g) - ab) - n * eta_o) / (1 + u_o)
    hi = ((1 + DIV_REL) * (ex_hi / (1 - g) + ab) + n * eta_o) / (1 - u_o)
    top = ((1 + DIV_REL) * (ex_hi / (1 - g) + ab) + eta_o) / (1 - u_o)
    return math.nextafter(math.nextafter(lo, -math.inf), -math.inf), _up(hi), _up(top)


def softmax_tripwire(p, out_dtype: str = "float32") -> TripwireCheck:
    """Judge the rows of a softmax output ``p`` (R, n): a row is all NaN (a NaN, +inf or only -inf
    in its input: not judged) or has no NaN; a row without NaN has every element finite, with a
    clear sign bit, at most ``top``, and a float64 sum within ``[lo, hi]`` widened by the sum's own
    ``gamma_n(2**-53)`` (:func:`softmax_bounds`).

    Args:
        p: the output rows, a (R, n) tensor.
        out_dtype: the output dtype name.
    Returns:
        a :class:`TripwireCheck`.
    """
    import torch

    t0 = time.perf_counter()
    R, n = p.shape
    pd = p.double()
    lo, hi, top = softmax_bounds(n, out_dtype)
    gs = gamma(n, U64)
    nan = torch.isnan(pd)
    some, alln = nan.any(-1), nan.all(-1)
    judged = ~some
    s = torch.where(judged[:, None], pd, torch.zeros_like(pd)).sum(-1)
    lo_s, hi_s = lo * (1 - gs) * (1 - 2 * U64), hi * (1 + gs) * (1 + 2 * U64)
    fin = torch.isfinite(pd).all(-1)
    neg = torch.signbit(pd).any(-1)
    over = (pd > top).any(-1)
    sum_bad = (s < lo_s) | (s > hi_s)
    bad = (some & ~alln) | (judged & (~fin | neg | over | sum_bad))
    rows = torch.nonzero(bad)[:, 0].tolist()
    half = max(hi_s - 1.0, 1.0 - lo_s)
    dev = torch.where(judged & fin, (s - 1.0).abs() / half, torch.zeros_like(s))
    ratio = float(dev.max()) if dev.numel() else 0.0
    why = ""
    if rows:
        i = rows[0]
        if bool(some[i]):
            why = f"row {i} has a NaN but is not all NaN"
        elif not bool(fin[i]):
            why = f"row {i} has an infinite value"
        elif bool(neg[i]):
            why = f"row {i} has a negative value (or -0.0)"
        elif bool(over[i]):
            why = f"row {i} has a value above {top!r}"
        else:
            why = f"row {i} sums to {float(s[i])!r}, outside [{lo_s!r}, {hi_s!r}]"
        ratio = max(ratio, math.inf if not bool(sum_bad[i]) else ratio)
    return TripwireCheck(bool(rows), ratio, rows, why, int(judged.sum()), int(alln.sum()), time.perf_counter() - t0)


# ------------------------------------------------------------------ layer norm tripwire


def layer_norm_tripwire(x, y, eps: float, weight=None, bias=None, out_dtype: str = "float32") -> TripwireCheck:
    """Judge every element of a layer norm output ``y`` (R, n) against the float64 recomputation
    ``(x - mean) / sqrt(var + eps) * weight + bias`` from its input ``x`` (R, n), within the bound P
    allows (docs/CHECKSUMS.md, section 4). Rows whose input has a non finite value are not judged;
    in the others every output element must be finite (its bound is far below the overflow
    threshold whenever the check runs).

    Args:
        x: the input rows, a (R, n) tensor.
        y: the output rows, a (R, n) tensor.
        eps: the layer norm's eps.
        weight: None or the (n,) scale.
        bias: None or the (n,) shift.
        out_dtype: the output dtype name.
    Returns:
        a :class:`TripwireCheck`.
    """
    import torch

    t0 = time.perf_counter()
    R, n = x.shape
    xd, yd = x.double(), y.double()
    w = torch.ones(n, dtype=torch.float64, device=xd.device) if weight is None else weight.double().reshape(n)
    b = torch.zeros(n, dtype=torch.float64, device=xd.device) if bias is None else bias.double().reshape(n)
    u, u_o, eta_o = U_ACC, _U_OUT.get(out_dtype, 2.0 ** -24), _ETA_OUT.get(out_dtype, 2.0 ** -149)
    rows_ok = torch.isfinite(xd).all(-1)
    xz = torch.where(rows_ok[:, None], xd, torch.zeros_like(xd))
    # the checker's float64 statistics and their error bounds
    g64n = gamma(n + 4, U64)
    A = xz.abs().sum(-1) / n * (1 + g64n)                       # >= mean |x|
    mu = xz.sum(-1) / n
    e_mu64 = gamma(n + 1, U64) * A
    dev = xz - mu[:, None]
    s2 = (dev * dev).sum(-1) / n                                 # sigma^2 computed, around mu64
    # sum (x - mu64)^2 / n = sigma^2 + (mu - mu64)^2: sigma^2 in [s2 / (1 + g) - e_mu64^2, s2 / (1 - g)]
    sig_lo = (s2 / (1 + g64n) * (1 - 2 * U64) - e_mu64 * e_mu64 * (1 + 2 * U64)).clamp_min(0.0)
    sig_hi = s2 / (1 - g64n) * (1 + 2 * U64)
    r_lo = 1.0 / torch.sqrt(sig_hi + eps) * (1 - 4 * U64)        # the true 1 / sqrt(sigma^2 + eps)
    r_hi = 1.0 / torch.sqrt(sig_lo + eps) * (1 + 4 * U64)
    # the kernel under P
    gn = gamma(n + 1, u)
    e_mu = gn * A
    gv = gamma(n + 4, u)
    L_v = (1 - gv) * sig_lo
    U_v = (1 + gv) * (sig_hi + e_mu * e_mu)
    rh_hi = (1 + RSQRT_REL) / torch.sqrt((1 - u) * (L_v + eps)) * (1 + 4 * U64)
    rh_lo = (1 - RSQRT_REL) / torch.sqrt((1 + u) * (U_v + eps)) * (1 - 4 * U64)
    rho = torch.maximum(rh_hi * (1 + u) ** 2 - r_lo, r_hi - rh_lo * (1 - u) ** 2).clamp_min(0.0)
    ax = (dev.abs() * (1 + U64) + e_mu64[:, None])               # >= |x_j - mu|
    beta_z = ax * rho[:, None] + (e_mu * rh_hi * (1 + u) ** 2)[:, None]
    T = ax * r_hi[:, None]                                        # >= |t_j|
    zmax = T + beta_z
    aw, ab = w.abs(), b.abs()
    beta_k = aw * beta_z + (2 * u + u * u) * aw * zmax + u * ab + u_o * yd.abs() + eta_o + ETA_ACC * (aw + 2)
    # the checker's own recomputation
    r64 = 1.0 / torch.sqrt(s2 + eps)
    yhat = dev * r64[:, None] * w + b
    beta_c = aw * (ax * torch.maximum(r_hi - r64, r64 - r_lo).clamp_min(0.0)[:, None] + e_mu64[:, None] * r_hi[:, None]
                   + 4 * U64 * T) + 3 * U64 * (aw * T + ab)
    beta = (beta_k + beta_c) * _up(1 + 2 * gamma(n + 16, U64))
    diff = (yd - yhat).abs()
    fin = torch.isfinite(yd)
    bad_el = rows_ok[:, None] & (~fin | (diff > beta))
    bad = bad_el.any(-1)
    rows = torch.nonzero(bad)[:, 0].tolist()
    ratio_el = torch.where(rows_ok[:, None] & fin, diff / beta.clamp_min(1e-300), torch.zeros_like(diff))
    ratio = float(ratio_el.max()) if ratio_el.numel() else 0.0
    why = ""
    if rows:
        i = rows[0]
        j = int(torch.nonzero(bad_el[i])[0, 0])
        why = (f"row {i} element {j}: {float(yd[i, j])!r} vs float64 {float(yhat[i, j])!r}, "
               f"difference {float(diff[i, j]):.3e} over bound {float(beta[i, j]):.3e}")
        if not bool(fin[i, j]):
            ratio = math.inf
    return TripwireCheck(bool(rows), ratio, rows, why, int(rows_ok.sum()), int((~rows_ok).sum()),
                         time.perf_counter() - t0)


# ------------------------------------------------------------------ kernel forms


@dataclass
class SoftmaxForm:
    """A one output kernel ``exp(s - max_r s) / sum_r exp(s - max_r s)``: ``axis`` the output axis
    the softmax normalizes over."""
    out: str
    axis: int
    out_dtype: str


@dataclass
class LayerNormForm:
    """A one output kernel ``(x - mean) * rsqrt(var + eps) [* w] [+ b]`` over the last output axis
    with x a plain load of an input buffer indexed by the output axes."""
    out: str
    x: str
    x_perm: Tuple[int, ...]
    w: Optional[str]
    b: Optional[str]
    eps: float
    out_dtype: str


@dataclass
class BiasedGemm:
    """A GEMM kernel plus one load indexed by some of its output axes (a bias over the n axes, a
    residual over all of them): ``[round](sum_k a b) + addend``, either order of the add."""
    gemm: object
    bias: str
    bias_axes: Tuple[ir.Axis, ...]


_UNSET = object()


def softmax_form(k: ir.Kernel) -> Optional[SoftmaxForm]:
    """The SoftmaxForm of kernel k, else None (memoized)."""
    memo = k.__dict__.get("_softmax_form", _UNSET)
    if memo is _UNSET:
        memo = k.__dict__["_softmax_form"] = _softmax_form(k)
    return memo


def _strip_round(e):
    while isinstance(e, ir.Unary) and e.op == "round32":
        e = e.x
    return e


def _softmax_form(k: ir.Kernel) -> Optional[SoftmaxForm]:
    if len(k.outputs) != 1:
        return None
    o = k.outputs[0]
    e = _strip_round(o.expr)
    if not (isinstance(e, ir.Binary) and e.op == "div"):
        return None
    num, den = e.a, e.b
    if not (isinstance(num, ir.Unary) and num.op == "exp" and isinstance(num.x, ir.Binary) and num.x.op == "sub"):
        return None
    if not (isinstance(den, ir.Reduce) and den.op in ("sum", "osum", "bsum") and isinstance(den.body, ir.Unary)
            and den.body.op == "exp" and isinstance(den.body.x, ir.Binary) and den.body.x.op == "sub"):
        return None
    s, m = num.x.a, num.x.b
    if not (isinstance(m, ir.Reduce) and m.op == "max") or den.body.x.b != m:
        return None
    for pos, ax in enumerate(o.axes):
        if ax.size != den.axis.size or ax.size != m.axis.size:
            continue
        try:
            if ir.substitute(s, {ax: den.axis}) == den.body.x.a and ir.substitute(s, {ax: m.axis}) == m.body:
                return SoftmaxForm(o.name, pos, o.dtype)
        except ir.IRError:
            continue
    return None


def _is_size(e, size) -> bool:
    """e is the value of ``size``: a Const for an int size (ir.dim), a Dim for a symbol."""
    if isinstance(e, ir.Const):
        return isinstance(size, int) and e.value == float(size)
    return isinstance(e, ir.Dim) and e.size == size


def layer_norm_form(k: ir.Kernel) -> Optional[LayerNormForm]:
    """The LayerNormForm of kernel k, else None (memoized)."""
    memo = k.__dict__.get("_layer_norm_form", _UNSET)
    if memo is _UNSET:
        memo = k.__dict__["_layer_norm_form"] = _layer_norm_form(k)
    return memo


def _layer_norm_form(k: ir.Kernel) -> Optional[LayerNormForm]:
    if len(k.outputs) != 1 or not k.outputs[0].axes:
        return None
    o = k.outputs[0]
    last = o.axes[-1]
    e = _strip_round(o.expr)
    w = b = None

    def vec(n):
        return isinstance(n, ir.Load) and tuple(n.index) == (last,)

    if isinstance(e, ir.Binary) and e.op == "add" and vec(e.b):
        b, e = e.b.buffer.name, e.a
    if isinstance(e, ir.Binary) and e.op == "mul" and vec(e.b) and isinstance(e.a, ir.Binary) and e.a.op == "mul" \
            and isinstance(e.a.b, ir.Unary) and e.a.b.op == "rsqrt":
        w, e = e.b.buffer.name, e.a
    if not (isinstance(e, ir.Binary) and e.op == "mul" and isinstance(e.b, ir.Unary) and e.b.op == "rsqrt"):
        return None
    cen, rs = e.a, e.b.x
    if not (isinstance(cen, ir.Binary) and cen.op == "sub" and isinstance(cen.a, ir.Load)):
        return None
    X, mean = cen.a, cen.b
    if any(not isinstance(i, ir.Axis) for i in X.index) or set(X.index) != set(o.axes) \
            or len(X.index) != len(o.axes) or X.pad is not None:
        return None
    if not (isinstance(mean, ir.Binary) and mean.op == "div" and isinstance(mean.a, ir.Reduce)
            and mean.a.op in ("sum", "osum", "bsum") and _is_size(mean.b, last.size)):
        return None
    r1 = mean.a.axis
    if mean.a.body != ir.substitute(X, {last: r1}):
        return None
    if not (isinstance(rs, ir.Binary) and rs.op == "add" and isinstance(rs.b, ir.Const)):
        return None
    var = rs.a
    if not (isinstance(var, ir.Binary) and var.op == "div" and isinstance(var.a, ir.Reduce)
            and var.a.op in ("sum", "osum", "bsum") and _is_size(var.b, last.size)):
        return None
    r2 = var.a.axis
    d = ir.Binary("sub", ir.substitute(X, {last: r2}), mean)
    if var.a.body != ir.Binary("mul", d, d):
        return None
    perm = tuple(list(o.axes).index(i) for i in X.index)
    return LayerNormForm(o.name, X.buffer.name, perm, w, b, float(rs.b.value), o.dtype)


def biased_gemm_form(k: ir.Kernel) -> Optional[BiasedGemm]:
    """The BiasedGemm of kernel k (``sum_k a b + bias[n]``), else None (memoized)."""
    memo = k.__dict__.get("_biased_gemm_form", _UNSET)
    if memo is _UNSET:
        memo = k.__dict__["_biased_gemm_form"] = _biased_gemm_form(k)
    return memo


def _biased_gemm_form(k: ir.Kernel) -> Optional[BiasedGemm]:
    from . import projcheck

    if len(k.outputs) != 1:
        return None
    o = k.outputs[0]
    e = o.expr
    if not (isinstance(e, ir.Binary) and e.op == "add"):
        return None
    for bl, s in ((e.b, e.a), (e.a, e.b)):
        if not isinstance(bl, ir.Load):
            continue
        inner = ir.Kernel(k.name, [ir.Output(o.name, o.axes, _strip_round(s), o.dtype)])
        f = projcheck.gemm_form(inner)
        if f is None:
            continue
        if bl.pad is not None or any(not isinstance(i, ir.Axis) for i in bl.index)                 or not set(bl.index) <= set(o.axes) or len(set(bl.index)) != len(bl.index):
            continue
        return BiasedGemm(f, bl.buffer.name, tuple(bl.index))
    return None


# ------------------------------------------------------------------ the kernel layer hook


def _arrange(x, axes, f, want_rows, want_cols):
    order = [list(axes).index(t) for t in f.batch + want_rows + want_cols]
    y = x.permute(order) if len(order) == x.dim() else x
    nb = 1
    for i in range(len(f.batch)):
        nb *= y.shape[i]
    rows = 1
    for i in range(len(f.batch), len(f.batch) + len(want_rows)):
        rows *= y.shape[i]
    return y.reshape(nb, rows, -1)


def gemm_matrices(f, inputs: Dict, outs: Dict):
    """(A (nb, M, K), B (nb, K, N), C (nb, M, N)) torch views on the kernel's own device for a
    projcheck.GemmForm (the column panel weight read back as W [n, k])."""
    import torch

    def t(v):
        return v if isinstance(v, torch.Tensor) else torch.as_tensor(v)

    a, b, c = t(inputs[f.a]), t(inputs[f.b]), t(outs[f.out])
    if f.b_panel:
        nn = c.shape[list(f.out_axes).index(f.b_axes[0])]
        b = b.permute(0, 2, 1).reshape(b.shape[0] * f.b_panel, b.shape[1])[:nn]
    A = _arrange(a, f.a_axes, f, f.m, (f.k,))
    B = _arrange(b, f.b_axes, f, (f.k,), f.n)
    C = _arrange(c, f.out_axes, f, f.m, f.n)
    return A, B, C


def _addend(bf: BiasedGemm, v, out):
    """The addend load of a BiasedGemm as a view of the output's shape, arranged as C is."""
    import torch

    f = bf.gemm
    if not isinstance(v, torch.Tensor):
        v = torch.as_tensor(v)
    axes = list(f.out_axes)
    order = sorted(range(len(bf.bias_axes)), key=lambda i: axes.index(bf.bias_axes[i]))
    y = v.permute(order) if len(order) > 1 else v
    have = [bf.bias_axes[i] for i in order]
    shape = [out.shape[axes.index(a)] if a in have else 1 for a in axes]
    y = y.reshape(shape).expand(*out.shape)
    return _arrange(y, f.out_axes, f, f.m, f.n)


@dataclass
class Stats:
    """Counters of the checks: per kind (gemm, softmax, layer_norm) calls checked, breaches and
    seconds, plus the largest ratio seen (difference over tolerance) per kind."""
    checked: Dict[str, int] = field(default_factory=dict)
    breaches: Dict[str, int] = field(default_factory=dict)
    seconds: Dict[str, float] = field(default_factory=dict)
    worst_ratio: Dict[str, float] = field(default_factory=dict)
    skipped: Dict[str, int] = field(default_factory=dict)

    def record(self, kind: str, ratio: float, breach: bool, seconds: float, skipped: bool = False) -> None:
        """Count one check of ``kind``."""
        if skipped:
            self.skipped[kind] = self.skipped.get(kind, 0) + 1
            return
        self.checked[kind] = self.checked.get(kind, 0) + 1
        self.seconds[kind] = self.seconds.get(kind, 0.0) + seconds
        if breach:
            self.breaches[kind] = self.breaches.get(kind, 0) + 1
        if ratio == ratio:
            self.worst_ratio[kind] = max(self.worst_ratio.get(kind, 0.0), ratio)

    def as_dict(self) -> Dict:
        """The counters as a JSON ready dict."""
        return {"checked": dict(self.checked), "breaches": dict(self.breaches), "seconds": dict(self.seconds),
                "worst_ratio": dict(self.worst_ratio), "skipped": dict(self.skipped)}


_LOCK = threading.Lock()
TOTAL = Stats()


def total() -> Dict:
    """The process wide counters as a dict (``Stats.as_dict``)."""
    with _LOCK:
        return TOTAL.as_dict()


def reset_total() -> None:
    """Start the process wide counters again from zero."""
    global TOTAL
    with _LOCK:
        TOTAL = Stats()


def _rec(kind, ratio, breach, seconds, skipped=False):
    with _LOCK:
        TOTAL.record(kind, ratio, breach, seconds, skipped)


def check_call(k: ir.Kernel, inputs: Dict, outs: Dict, tf32: bool = False, which: Optional[str] = None,
               inputs_intact: bool = True) -> None:
    """Run the checks TRUESTAR_CHECKSUMS asks for on one call of kernel k (inputs and outputs by
    buffer name). Raises the breach's coded error; returns None otherwise.

    Args:
        k: the kernel IR.
        inputs: the call's inputs by buffer name.
        outs: the call's outputs by name.
        tf32: the kernel rounds float32 operands to TF32.
        which: the mode (default: read TRUESTAR_CHECKSUMS).
        inputs_intact: False when the launch wrote over one of its inputs: the GEMM checksum and the
            layer norm tripwire, which read the inputs, are skipped (counted); the softmax tripwire
            reads the output alone and still runs.
    Raises:
        TS2310, TS2311 or TS2312: a breach.
    """
    m = mode() if which is None else which
    if m == "off":
        return
    import torch

    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise ChecksumsSwitchError(f"[TS2313] kernel {k.name}: TRUESTAR_CHECKSUMS={m} while a CUDA graph is captured; "
                                   f"a replay would run no check. Turn it off for graph replays.")
    if m in ("gemm", "all"):
        from . import projcheck

        f = projcheck.gemm_form(k)
        bias = None
        if f is None:
            bf = biased_gemm_form(k)
            if bf is not None:
                f, bias = bf.gemm, _addend(bf, inputs[bf.bias], outs[bf.gemm.out])
        if f is not None and not inputs_intact:
            _rec("gemm", 0.0, False, 0.0, True)
            return
        if f is not None:
            A, B, C = gemm_matrices(f, inputs, outs)
            r = gemm_check(A, B, C, f.out_dtype, tf32 and "float32" in f.in_dtypes, bias, f.in_dtypes)
            _rec("gemm", r.ratio, r.breach, r.seconds)
            if r.breach:
                loc = f"; the single faulty element is at {r.located}" if r.located else ""
                raise ChecksumBreachError(
                    f"[TS2310] kernel {k.name}: checksum breach, {len(r.rows)} row and {len(r.cols)} column "
                    f"sums outside the derived tolerance; worst {r.worst}{loc}", r)
            return
    if m in ("tripwires", "all"):
        sf = softmax_form(k)
        if sf is not None:
            p = outs[sf.out]
            n = p.shape[sf.axis]
            rows = p.movedim(sf.axis, -1).reshape(-1, n)
            r = softmax_tripwire(rows, sf.out_dtype)
            _rec("softmax", r.ratio, r.breach, r.seconds)
            if r.breach:
                raise SoftmaxTripwireError(f"[TS2311] kernel {k.name}: softmax tripwire, {r.why} "
                                           f"({len(r.rows)} rows breach)", r)
            return
        lf = layer_norm_form(k)
        if lf is not None and not inputs_intact:
            _rec("layer_norm", 0.0, False, 0.0, True)
            return
        if lf is not None:
            y = outs[lf.out]
            x = inputs[lf.x]
            n = y.shape[-1]
            inv = [lf.x_perm.index(i) for i in range(len(lf.x_perm))]
            xo = x.permute(inv) if len(inv) > 1 else x
            r = layer_norm_tripwire(xo.reshape(-1, n), y.reshape(-1, n), lf.eps,
                                    None if lf.w is None else inputs[lf.w], None if lf.b is None else inputs[lf.b],
                                    lf.out_dtype)
            _rec("layer_norm", r.ratio, r.breach, r.seconds)
            if r.breach:
                raise LayerNormTripwireError(f"[TS2312] kernel {k.name}: layer norm tripwire, {r.why} "
                                             f"({len(r.rows)} rows breach)", r)


def kernel_kind(k: ir.Kernel) -> str:
    """What TRUESTAR_CHECKSUMS does with kernel k: ``gemm``, ``gemm+bias``, ``softmax`` or
    ``layer_norm`` (checked), ``contraction, not covered`` (a sum of products in another form: a
    fused producer on an operand, an activation after the sum, more than one output; nothing
    checks it), or ``other`` (no check applies)."""
    from . import projcheck

    if projcheck.gemm_form(k) is not None:
        return "gemm"
    if biased_gemm_form(k) is not None:
        return "gemm+bias"
    if softmax_form(k) is not None:
        return "softmax"
    if layer_norm_form(k) is not None:
        return "layer_norm"
    for o in k.outputs:
        for n in ir.walk(o.expr):
            if isinstance(n, ir.Reduce) and n.op in ("sum", "osum", "bsum") and isinstance(n.body, ir.Binary) \
                    and n.body.op == "mul" and all(ir.contains_reduce(x) is False and n.axis in ir.free_axes(x)
                                                   for x in (n.body.a, n.body.b)):
                return "contraction, not covered"
    return "other"


def coverage(cp) -> Dict[str, List[str]]:
    """The kernels of a compiled program grouped by :func:`kernel_kind` (kernel names).

    Args:
        cp: a CompiledProgram (``compile_program``).
    Returns:
        a dict from kind to the names of its kernels.
    """
    out: Dict[str, List[str]] = {}
    seen = set()
    for _, s in cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        if s.kind == "kernel" and ck is not None and id(ck) not in seen:
            seen.add(id(ck))
            out.setdefault(kernel_kind(ck.kernel), []).append(ck.kernel.name)
    return out
