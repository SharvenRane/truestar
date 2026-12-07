"""Projection checks of GEMM outputs in O(n^2): an opt in prefilter of the first call float64 check,
and an opt in sampled check of later calls (docs/VERIFY_COST.md, "Projection checks").

Author: Sharven Rane, 2026-12-05. Written from the mathematics of randomized matrix product checking
(a random vector r: ``C r`` against ``A (B r)``); no code was taken from any implementation.

Truestar's first call check judges every element of a kernel's output against the float64 reference
(``kernel.verify.check_outputs``: an elementwise bar, a per element rounding bound for a float32 sum,
and a test of the sign of the errors). A projection sees ``D r`` for the error matrix ``D = C - A B``,
a weighted sum of a row's errors, never the largest one. So a projection can be a PREFILTER only: it
may accept a kernel only where an argument shows that every element would pass the full check, and
it defers to the full float64 reference everywhere else. It never refuses on its own: on a later call
an inconsistent projection hands that call to the full check, which decides.

Two checks.

1. **Exact modular check (integer valued GEMMs).** When every value of A and B is an integer multiple
   of a power of two (``2**ga``, ``2**gb``) and the exact product needs few enough bits that any
   correct float accumulation (any order, any split of K, fused or not) and the float64 reference
   both compute it without a rounding (``exact_limit``), the product is checked EXACTLY: with
   ``A' = A 2**-ga``, ``B' = B 2**-gb``, ``C' = C 2**-(ga+gb)`` integers, ``C' r == A' (B' r)`` in the
   field of integers modulo a Mersenne prime p (2**61 - 1), for ``t`` vectors r drawn uniformly from
   the field by a seeded generator.

   Miss probability. Let ``D = C' - A'B'`` be nonzero, ``|D_ij| <= Dmax = max|C'| + max_i (sum_k
   |A'_ik|) max|B'|``. When ``Dmax < p`` some entry ``D_ij`` is nonzero modulo p, so row i of D is a
   nonzero linear form over the field and ``sum_j D_ij r_j == 0 (mod p)`` holds for exactly a
   fraction 1/p of uniform vectors r (fix every r_j but one whose coefficient is nonzero: one value
   of it in p solves the equation). Independent vectors: at most ``p**-t``. With p = 2**61 - 1 and
   the default ``t = 2``: below ``2**-121.9``. When ``Dmax >= p`` the check adds the prime 2**31 - 1
   with 4 vectors (``2**-124``): a nonzero D with ``Dmax < p1 p2`` is nonzero modulo one of them.
   Larger integers defer. The bound holds for any fault that does not depend on r (a bug, not an
   adversary that reads the seed); the seed is ``TRUESTAR_VERIFY_PROJECT_SEED`` (default 0) mixed with
   the kernel's name and shape.

   Why an accept means the full check passes: if ``C' == A'B'`` exactly then C equals the exact
   product, which the float64 reference also computes exactly (every partial sum is an integer on
   the grid ``2**(ga+gb)`` below ``2**52`` units). Every element's error is then 0: the elementwise
   bar, the sum rounding bound (which is at least one ulp) and the sign test (no error to lean)
   pass. ``tests/test_projcheck.py`` runs the full check on every accepted case and asserts it passes.

2. **Float projection (every other float GEMM).** ``res = C R - A (B R)`` in float64 with R a block
   sign matrix (column j of C belongs to projection ``j mod k`` with sign +1 or -1). Its rigorous
   float64 evaluation error is ``gamma_N |C| |R| + gamma_K |A| |B R| + gamma_N |A| |B| |R|``
   (``_eval_slack``), and a correct float GEMM of K terms, in any order of its additions, with or
   without fused multiply adds, satisfies ``|D_ij| <= gamma_K(u_acc) (|A||B|)_ij + u_out |C_ij|``
   (``u_acc`` = 2**-23, two roundings per add allowed for a truncating tensor core; ``u_out`` the
   output's unit roundoff). So ``|res| <= tau + slack`` (``tau`` the projection of that bound) holds
   for every correct kernel. Beyond it the output is not a correct GEMM. That worst case grows with
   K (at K = 401,408 it is 5% of ``|A||B|``), so for float32 operands a second, statistical screen
   holds each projection to lambda standard deviations of the random rounding model the sum bound of
   ``kernel.verify`` uses (``float_projection``). Either screen only decides whether a later call
   goes on to the full check; neither refuses anything.

   No accept exists here, for three reasons. (a) Deterministic: k projections of a row of N errors
   leave an N - k dimensional null space, so for any threshold there are error rows with every
   projection exactly 0 and an element as large as one wants (``test_no_float_accept_exists_null_space``).
   (b) Randomized: with a dense Gaussian vector g, a row whose largest error is over its bar T
   projects within tau with chance at most ``sqrt(2 / pi) tau / T``, so an accept would need every
   element's bar. The bar the full check holds a float32 sum to (``verify.sum_bound``) needs
   ``q = (A**2)(B**2)``, a GEMM as costly as the reference; its O(n^2) lower bound keeps only the
   drift term ``lambda (u / sqrt 3) sqrt(K / 3) |c_ij|``, which goes to 0 with the element. Measured
   on the resnet18 stem weight gradient GEMM (64 x 401,408 x 147, docs/VERIFY_COST.md): with the true
   bar the chance bound per vector is 0.01 on the median row, with the O(n^2) lower bound 6.2 (58 of
   64 rows above 1). (c) The full check also tests the sign of the errors over every element (TS960),
   which no projection decides. So the float path always defers on the first
   call (reason ``float``), and on later calls (``sample``) it is a detector: consistent calls run
   on, an inconsistent one goes to the full float64 check.

Switches (off by default; the default path is unchanged):

* ``TRUESTAR_VERIFY_PROJECT``: ``off`` (default), ``shadow`` (run the prefilter on every first call
  check of a GEMM shaped kernel and record its decision and cost; the full check always runs), or
  ``accept`` (an exact modular accept replaces that kernel's own float64 reference; the program level
  region and end to end float64 checks still run).
* ``TRUESTAR_VERIFY_PROJECT_K``: projections per check (default 8).
* ``TRUESTAR_VERIFY_PROJECT_SEED``: seed of the vectors (default 0).
* ``TRUESTAR_VERIFY_SAMPLE``: rate in [0, 1] of later calls of a verified GEMM kernel that get the
  float projection (default 0: none); ``TRUESTAR_VERIFY_SAMPLE_SEED`` (default 0) picks which.
"""

from __future__ import annotations

import math
import os
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import ir

P61 = (1 << 61) - 1
P31 = (1 << 31) - 1
MISS_TARGET_BITS = 120          # rounds per prime: p**-t <= 2**-120
LIMB = 21                       # limb width of the exact modular products (float64 BLAS, exact sums)
U64 = 2.0 ** -53
U_ACC = 2.0 ** -23              # per addition: covers round to nearest (2**-24) and truncation (2**-23)
# significand bits and the smallest exponent of the grid each float format holds exactly
_SIG = {"float64": 53, "float32": 24, "float16": 11, "bfloat16": 8}
_MIN_EXP = {"float64": -1074, "float32": -149, "float16": -24, "bfloat16": -133}
_MAX_EXP = {"float64": 1023, "float32": 127, "float16": 15, "bfloat16": 127}
_U_OUT = {"float64": 2.0 ** -53, "float32": 2.0 ** -24, "float16": 2.0 ** -11, "bfloat16": 2.0 ** -8}

MODES = ("off", "shadow", "accept")


def first_call_mode() -> str:
    """TRUESTAR_VERIFY_PROJECT: off (default), shadow or accept."""
    v = os.environ.get("TRUESTAR_VERIFY_PROJECT", "off").strip().lower()
    if v in ("", "0", "off", "no", "false"):
        return "off"
    if v not in MODES:
        raise ValueError(f"[TS2235] TRUESTAR_VERIFY_PROJECT={v!r}: use off, shadow or accept")
    return v


def projections() -> int:
    """TRUESTAR_VERIFY_PROJECT_K: projections per check (default 8, at least 1)."""
    return max(1, int(os.environ.get("TRUESTAR_VERIFY_PROJECT_K", "8") or 8))


def seed() -> int:
    """TRUESTAR_VERIFY_PROJECT_SEED (default 0)."""
    return int(os.environ.get("TRUESTAR_VERIFY_PROJECT_SEED", "0") or 0)


def sample_rate() -> float:
    """TRUESTAR_VERIFY_SAMPLE: share of later calls of a verified GEMM kernel that get a projection
    check (default 0, off)."""
    v = os.environ.get("TRUESTAR_VERIFY_SAMPLE", "")
    if not v:
        return 0.0
    r = float(v)
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"[TS2235] TRUESTAR_VERIFY_SAMPLE={v!r}: a rate in [0, 1]")
    return r


def sample_seed() -> int:
    """TRUESTAR_VERIFY_SAMPLE_SEED (default 0)."""
    return int(os.environ.get("TRUESTAR_VERIFY_SAMPLE_SEED", "0") or 0)


# ------------------------------------------------------------------ exact arithmetic modulo 2**q - 1


def _q_of(p: int) -> int:
    q = p.bit_length()
    if p != (1 << q) - 1:
        raise ValueError(f"internal error: {p} is not a Mersenne number")
    return q


def _rot(x: np.ndarray, e: int, q: int) -> np.ndarray:
    """x * 2**e mod (2**q - 1) for x in [0, 2**q - 1) (uint64): a rotation of q bits."""
    e %= q
    if e == 0:
        return x
    p = np.uint64((1 << q) - 1)
    lo = (x << np.uint64(e)) & p
    hi = x >> np.uint64(q - e)
    return _addmod(lo, hi, q)


def _addmod(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    p = np.uint64((1 << q) - 1)
    s = a + b                     # both below 2**q <= 2**61: no wrap
    return np.where(s >= p, s - p, s)


def _reduce(v: np.ndarray, p: int) -> np.ndarray:
    """int64 values to [0, p) as uint64."""
    return np.mod(v.astype(np.int64), np.int64(p)).astype(np.uint64)


def _limbs(v: np.ndarray, q: int) -> List[Tuple[int, np.ndarray]]:
    """[(shift, limb)] with v = sum limb 2**shift, limbs below 2**LIMB, as float64 (exact)."""
    out, s = [], 0
    mask = np.uint64((1 << LIMB) - 1)
    while s < q:
        out.append((s, ((v >> np.uint64(s)) & mask).astype(np.float64)))
        s += LIMB
    return out


def _exact_dot_chunks(M: np.ndarray, x: np.ndarray, mbits: int, xbits: int) -> np.ndarray:
    """M @ x for integer valued float64 M (rows, K) and x (K, t), exactly, as int64 per chunk sum.
    Every product is below 2**(mbits + xbits) and a chunk of K holds at most 2**(52 - mbits - xbits)
    terms, so every partial sum of the float64 BLAS product is an integer below 2**52: exact in any
    order. Returns (rows, t, chunks) int64."""
    K = M.shape[1]
    step = max(1, 1 << max(0, 52 - mbits - xbits))
    parts = []
    for k0 in range(0, K, step):
        parts.append(np.rint(M[:, k0:k0 + step] @ x[k0:k0 + step]).astype(np.int64))
    return np.stack(parts, axis=-1)


def matvec_mod(M: np.ndarray, x: np.ndarray, p: int) -> np.ndarray:
    """(M @ x) mod p for an integer matrix M (rows, K; int64 or integer valued float64) and x (K, t)
    with entries in [0, p) (uint64). Exact (integer limbs, float64 products whose sums stay below
    2**52). Returns (rows, t) uint64 in [0, p)."""
    q = _q_of(p)
    x = np.asarray(x, dtype=np.uint64)
    if x.ndim == 1:
        x = x[:, None]
    Mi = np.asarray(M)
    mx = int(np.max(np.abs(Mi))) if Mi.size else 0
    if mx < (1 << LIMB):
        # small signed entries (int8 digits, small integers): one limb of M, signed
        mlimbs = [(0, Mi.astype(np.float64))]
        mbits = max(1, mx.bit_length())
    else:
        mlimbs = _limbs(_reduce(Mi, p), q)
        mbits = LIMB
    xl = _limbs(x, q)
    acc = np.zeros((Mi.shape[0], x.shape[1]), dtype=np.uint64)
    for sm, ml in mlimbs:
        for sx, xv in xl:
            ch = _exact_dot_chunks(ml, xv, mbits, LIMB)
            part = np.zeros(acc.shape, dtype=np.uint64)
            for c in range(ch.shape[-1]):
                part = _addmod(part, _reduce(ch[..., c], p), q)
            acc = _addmod(acc, _rot(part, sm + sx, q), q)
    return acc


@dataclass
class ModularResult:
    """Outcome of ``modular_check``: ``equal`` (every round agreed), the primes and rounds used, the
    stated miss probability bound (log2), and seconds."""
    equal: bool
    primes: Tuple[int, ...]
    rounds: Tuple[int, ...]
    miss_log2: float
    seconds: float
    note: str = ""


def rounds_for(p: int, target_bits: int = MISS_TARGET_BITS) -> int:
    """Vectors per prime so that p**-t <= 2**-target_bits."""
    return max(1, math.ceil(target_bits / math.log2(p)))


def modular_check(A: np.ndarray, B: np.ndarray, C: np.ndarray, rng: np.random.Generator,
                  primes: Optional[Sequence[int]] = None, rounds: Optional[Sequence[int]] = None) -> ModularResult:
    """Is C == A @ B exactly, for integer matrices (batch dims leading: A (..., M, K), B (..., K, N),
    C (..., M, N))? Checked modulo Mersenne primes with random vectors (module docstring). ``equal``
    True: C == A B except with probability at most 2**miss_log2; False: C != A B for certain (a
    nonzero residue is a proof). Entries must be integer valued (int64, or float64 holding integers
    below 2**62)."""
    t0 = time.perf_counter()
    A = np.asarray(A)
    B = np.asarray(B)
    C = np.asarray(C)
    mxA = int(np.max(np.abs(A))) if A.size else 0
    mxB = int(np.max(np.abs(B))) if B.size else 0
    mxC = int(np.max(np.abs(C))) if C.size else 0
    rowA = int(np.max(np.abs(A).astype(np.float64).sum(-1))) + 1 if A.size else 0
    dmax = mxC + rowA * mxB
    if primes is None:
        primes = (P61,) if dmax < P61 else (P61, P31)
        if dmax >= P61 * P31:
            return ModularResult(False, (), (), 0.0, time.perf_counter() - t0,
                                 f"integers too large for the modular check (|D| up to {dmax:.3g})")
    if rounds is None:
        rounds = tuple(rounds_for(p) for p in primes)
    lead = C.shape[:-2]
    nb = int(np.prod(lead)) if lead else 1
    A3 = A.reshape((nb,) + A.shape[-2:])
    B3 = B.reshape((nb,) + B.shape[-2:])
    C3 = C.reshape((nb,) + C.shape[-2:])
    N = C3.shape[-1]
    equal = True
    for p, t in zip(primes, rounds):
        for b in range(nb):
            r = rng.integers(0, p, size=(N, t), dtype=np.uint64)
            left = matvec_mod(C3[b], r, p)
            right = matvec_mod(A3[b], matvec_mod(B3[b], r, p), p)
            if not np.array_equal(left, right):
                equal = False
                break
        if not equal:
            break
    miss = max(-t * math.log2(p) for p, t in zip(primes, rounds)) if equal else 0.0
    return ModularResult(equal, tuple(primes), tuple(rounds), miss, time.perf_counter() - t0)


# ------------------------------------------------------------------ grids: integer valued floats


def grid_exponent(x: np.ndarray) -> Optional[int]:
    """The largest g with every value of x an integer multiple of 2**g (None for no nonzero value,
    or a value that is not finite)."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return None
    nz = x[x != 0]
    if nz.size == 0:
        return None
    m, e = np.frexp(np.abs(nz))
    iv = np.ldexp(m, 53).astype(np.int64)                 # exact: 53 bit significands
    low = iv & -iv
    tz = np.frexp(low.astype(np.float64))[1].astype(np.int64) - 1
    return int(np.min(e.astype(np.int64) - 53 + tz))


def exact_limit(out_dtype: str) -> int:
    """Largest number of grid units (sum over k of |a_ik| |b_kj| on the grid 2**(ga+gb)) for which
    every correct accumulation in a float of ``out_dtype`` (and float32 accumulators) is exact:
    2**(significand - 1) of the output (one bit spare for a truncating tensor core whose window drops
    bits 2**-23 below the largest term), and 2**23 for a float32 or 16 bit output whose float32
    accumulator holds the partial sums."""
    return 1 << (min(_SIG[out_dtype], 24) - 1) if out_dtype != "float64" else 1 << 52


# ------------------------------------------------------------------ GEMM shaped kernels


@dataclass
class GemmForm:
    """A kernel output that is one plain contraction: out[batch, m, n] = sum_k a[...] b[...], every
    index a plain axis. ``a_axes``, ``b_axes``: the buffer's own axis order. ``b_panel`` w > 0: b is a
    linear weight W [n, k] stored in column panels P [ceil(N / w), k, w] (P[n // w, k, n % w] is
    W[n, k], compiler/lower._cpu_weight_panels, the CPU float32 contract's linear layers); ``b_axes``
    is then W's order (n, k), and ``matrices`` reads W back out of the panels."""
    out: str
    a: str
    b: str
    batch: Tuple[ir.Axis, ...]
    m: Tuple[ir.Axis, ...]
    n: Tuple[ir.Axis, ...]
    k: ir.Axis
    a_axes: Tuple[ir.Axis, ...]
    b_axes: Tuple[ir.Axis, ...]
    out_axes: Tuple[ir.Axis, ...]
    out_dtype: str
    in_dtypes: Tuple[str, str]
    b_panel: int = 0


_UNSET = object()


def gemm_form(k: ir.Kernel) -> Optional[GemmForm]:
    """The GemmForm of a one output kernel ``sum_k a * b`` with plain axis indices, else None
    (memoized on the kernel)."""
    memo = k.__dict__.get("_gemm_form", _UNSET)
    if memo is _UNSET:
        memo = k.__dict__["_gemm_form"] = _gemm_form(k)
    return memo


def _gemm_form(k: ir.Kernel) -> Optional[GemmForm]:
    if len(k.outputs) != 1:
        return None
    o = k.outputs[0]
    e = o.expr
    if not (isinstance(e, ir.Reduce) and e.op == "sum" and isinstance(e.body, ir.Binary) and e.body.op == "mul"):
        return None
    la, lb = e.body.a, e.body.b
    if not (isinstance(la, ir.Load) and isinstance(lb, ir.Load)) or la.buffer.name == lb.buffer.name:
        return None
    if la.pad is not None or lb.pad is not None:
        return None
    r = e.axis
    ia, ib, w = tuple(la.index), tuple(lb.index), 0
    if not all(isinstance(x, ir.Axis) for x in ia):
        if all(isinstance(x, ir.Axis) for x in ib) and _panels(ia, r) is not None:
            la, lb, ia, ib = lb, la, ib, ia      # the panels as b: the product commutes
    pn = None if all(isinstance(x, ir.Axis) for x in ib) else _panels(ib, r)
    if pn is not None:
        ib, w = (pn[0], r), pn[1]
    if not all(isinstance(x, ir.Axis) for x in ia + ib):
        return None
    sa, sb, so = set(ia), set(ib), set(o.axes)
    if r not in sa or r not in sb or r in so or (sa | sb) != so | {r}:
        return None
    batch = tuple(x for x in o.axes if x in sa and x in sb)
    m = tuple(x for x in o.axes if x in sa and x not in sb)
    n = tuple(x for x in o.axes if x in sb and x not in sa)
    return GemmForm(o.name, la.buffer.name, lb.buffer.name, batch, m, n, r, ia, ib,
                    tuple(o.axes), o.dtype, (la.buffer.dtype, lb.buffer.dtype), w)


def _panels(ix, r):
    """(n, w) when the load index ix is (n // w, r, n % w): a weight in column panels of width w > 1
    read at column n and reduction index r; else None."""
    if len(ix) != 3 or not isinstance(ix[1], ir.Axis) or ix[1] != r:
        return None
    p, q = ix[0], ix[2]
    if not (isinstance(p, ir.Strided) and isinstance(q, ir.Strided)):
        return None
    if len(p.terms) != 1 or len(q.terms) != 1 or p.offset or q.offset or p.exact != 1 or q.exact != 1:
        return None
    tp, tq = p.terms[0], q.terms[0]
    w = tp.div
    if tp.axis != tq.axis or tp.axis == r or w < 2:
        return None
    if (tp.coeff, tp.mul, tp.mod) != (1, 1, 0) or (tq.coeff, tq.mul, tq.div, tq.mod) != (1, 1, 1, w):
        return None
    return tp.axis, w


def _host64(v) -> np.ndarray:
    if hasattr(v, "detach"):
        return v.detach().to("cpu").double().numpy()
    return np.asarray(v, dtype=np.float64)


def matrices(f: GemmForm, inputs: Dict, outs: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A (nb, M, K), B (nb, K, N), C (nb, M, N)) float64 on the host for a GemmForm."""
    a, b, c = _host64(inputs[f.a]), _host64(inputs[f.b]), _host64(outs[f.out])
    if f.b_panel:       # W [n, k] out of its column panels P [ceil(N / w), k, w]
        nn = c.shape[list(f.out_axes).index(f.b_axes[0])]
        b = np.transpose(b, (0, 2, 1)).reshape(b.shape[0] * f.b_panel, b.shape[1])[:nn]

    def arrange(x, axes, want_rows, want_cols):
        order = [axes.index(t) for t in f.batch + want_rows + want_cols]
        y = np.transpose(x, order)
        nb = int(np.prod([y.shape[i] for i in range(len(f.batch))])) if f.batch else 1
        rows = int(np.prod(y.shape[len(f.batch):len(f.batch) + len(want_rows)])) if want_rows else 1
        return np.ascontiguousarray(y.reshape(nb, rows, -1))
    A = arrange(a, list(f.a_axes), f.m, (f.k,))
    B = arrange(b, list(f.b_axes), (f.k,), f.n)
    C = arrange(c, list(f.out_axes), f.m, f.n)
    return A, B, C


# ------------------------------------------------------------------ float projection


def block_signs(N: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """N x k matrix: column j of the output belongs to projection j mod k, with a random sign."""
    k = max(1, min(k, N))
    R = np.zeros((N, k))
    j = np.arange(N)
    R[j, j % k] = rng.choice((-1.0, 1.0), size=N)
    return R


def _gamma(n: int, u: float) -> float:
    nu = n * u
    return nu / (1 - nu) if nu < 1 else math.inf


FAMILY_ALPHA = 1e-6     # the statistical screen: chance that a correct GEMM's projection anywhere passes it


@dataclass
class FloatResult:
    """Float projection of one GEMM. ``worst_ratio``: the largest |res| / (tau + slack), tau the
    bound every correct GEMM satisfies in any order (over 1: not a correct GEMM, for certain).
    ``stat_ratio``: the largest |res| / (lambda sigma + slack), sigma the standard deviation of the
    projection under the random rounding model of ``verify.sum_bound`` (over 1: unlikely for a
    correct GEMM, family wise ``FAMILY_ALPHA``; the model does not hold for truncating 16 bit or TF32
    operands, where only the worst case is used). ``consistent``: within the screen ``screen`` names
    and within the worst case."""
    consistent: bool
    worst_ratio: float
    stat_ratio: float
    screen: str
    seconds: float
    projections: int


def _modelled(in_dtypes, tf32: bool) -> bool:
    return not tf32 and all(d in ("float32", "float64") for d in in_dtypes)


def float_projection(A: np.ndarray, B: np.ndarray, C: np.ndarray, out_dtype: str, k: int,
                     rng: np.random.Generator, tf32: bool = False,
                     in_dtypes: Tuple[str, str] = ("float32", "float32")) -> FloatResult:
    """``res = C R - A (B R)`` (float64, block sign R) against two screens: the worst case ``tau +
    slack`` (tau the projection of ``gamma_K(U_ACC) |A||B| + u_out |C|``, with TF32 operands plus their
    rounding 2**-10 each; slack the float64 evaluation error) and, for float32 operands without TF32,
    the statistical ``lambda sigma + slack`` with ``sigma**2 = (u**2 / 3) sum_j (K c_ij**2 / 3 + K q_ij / 2
    + c_ij**2)`` over the columns j of one projection, ``q_ij = sum_k a_ik**2 b_kj**2`` (the expected sum
    of squared partial sums of ``verify.sum_bound`` plus the store's rounding), computed in O(n^2) as
    ``A**2 (B**2 |R|)``. A (nb, M, K), B (nb, K, N), C (nb, M, N)."""
    t0 = time.perf_counter()
    nb, M, K = A.shape
    N = B.shape[-1]
    R = block_signs(N, k, rng)
    aR = np.abs(R)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B)) and np.all(np.isfinite(C))):
        return FloatResult(False, math.inf, math.inf, "nonfinite", time.perf_counter() - t0, R.shape[1])
    Ab, Bb = np.abs(A), np.abs(B)
    Cb = np.abs(C)
    BR = B @ R
    res = np.abs(C @ R - A @ BR)
    PB = Ab @ (Bb @ aR)                                  # |A||B||R|
    CR = Cb @ aR
    g_acc = _gamma(K + 1, U_ACC) + ((1 + 2.0 ** -10) ** 2 - 1 if tf32 else 0.0)
    tau = g_acc * PB + _U_OUT.get(out_dtype, 2.0 ** -24) * CR
    slack = (_gamma(N + 1, U64) * CR + _gamma(K + 1, U64) * (Ab @ np.abs(BR))
             + _gamma(N + K + 2, U64) * PB) * (1 + 2.0 ** -40) + 2.0 ** -1000
    del Ab, Bb
    worst = float((res / (tau + slack)).max()) if res.size else 0.0
    stat = worst
    screen = "worst"
    if _modelled(in_dtypes, tf32):
        u = _U_OUT.get(out_dtype, 2.0 ** -24) if out_dtype != "float64" else 2.0 ** -24
        u = max(u, 2.0 ** -24)
        C2R = (C * C) @ aR
        QR = (A * A) @ ((B * B) @ aR)
        sigma = (u / math.sqrt(3.0)) * np.sqrt(K * C2R / 3.0 + K * QR / 2.0 + C2R)
        lam = math.sqrt(2.0 * math.log(2.0 * max(1, res.size) / FAMILY_ALPHA))
        stat = float((res / (lam * sigma + slack)).max()) if res.size else 0.0
        screen = "stat"
    ratio = stat if screen == "stat" else worst
    return FloatResult(bool(ratio <= 1.0 and worst <= 1.0), worst, stat, screen,
                       time.perf_counter() - t0, R.shape[1])


# ------------------------------------------------------------------ the prefilter


@dataclass
class Decision:
    """What the prefilter decided for one check: ``accept`` (only from an exact modular check), else
    defer with ``reason``: ``not_gemm``, ``float`` (no sound accept for a float GEMM), ``range`` (the
    integers would not be exact), ``mismatch`` (the projection proves C != A B: the full check
    decides and refuses), ``tf32``. ``miss_log2``: the stated miss probability of an accept."""
    accept: bool
    reason: str
    seconds: float
    miss_log2: float = 0.0
    consistent: Optional[bool] = None


def _rng_for(name: str, shape, base: int) -> np.random.Generator:
    key = zlib.crc32(f"{name}:{tuple(shape)}".encode())
    return np.random.default_rng([int(base) & 0xFFFFFFFF, key])


def _slice_rejects(A, B, od: str) -> bool:
    """A cheap first look at a few thousand values of each operand: the grid of all values is at most
    the grid of these, so if these alone already need more grid units than ``exact_limit`` (or a grid
    finer than the output holds), the whole GEMM does too. True: not exact, defer without the full scan."""
    a, b = A.reshape(-1)[:4096], B.reshape(-1)[:4096]
    ga, gb = grid_exponent(a), grid_exponent(b)
    if ga is None or gb is None:
        return False
    units = float(np.max(np.abs(a))) * 2.0 ** -ga * float(np.max(np.abs(b))) * 2.0 ** -gb
    return units > exact_limit(od) or ga + gb < _MIN_EXP[od]


def _why_inexact(Ai, Bi) -> str:
    """``range`` when the operands are short integers on their grids (at most 24 bits) but the product
    needs more bits than the format holds exactly; ``float`` otherwise (general float data)."""
    big = max(float(np.max(np.abs(Ai))) if Ai is not None else math.inf,
              float(np.max(np.abs(Bi))) if Bi is not None else math.inf)
    return "range" if big < 2.0 ** 24 else "float"


def _integer_view(A, B, C, f: GemmForm, tf32: bool):
    """(A', B', C', reason): integer matrices when the GEMM is exactly representable, else a reason."""
    if tf32 and "float32" in f.in_dtypes:
        return None, "tf32"
    od = f.out_dtype
    if _slice_rejects(A, B, od):
        a, b = A.reshape(-1)[:4096], B.reshape(-1)[:4096]
        return None, _why_inexact(np.ldexp(a, -grid_exponent(a)), np.ldexp(b, -grid_exponent(b)))
    ga, gb = grid_exponent(A), grid_exponent(B)
    if ga is None or gb is None:
        # a zero operand: the product is exactly zero
        if (ga is None and np.all(np.isfinite(A)) and not np.any(A)) or \
                (gb is None and np.all(np.isfinite(B)) and not np.any(B)):
            if np.all(np.isfinite(B)) and np.all(np.isfinite(A)) and not np.any(C):
                return (np.zeros_like(A), np.zeros_like(B), np.zeros_like(C)), ""
            return None, "mismatch"
        return None, "float"
    g = ga + gb
    Ai, Bi = np.ldexp(A, -ga), np.ldexp(B, -gb)
    if np.max(np.abs(Ai)) >= 2.0 ** 52 or np.max(np.abs(Bi)) >= 2.0 ** 52:
        return None, "float"
    # units of the largest |a||b| sum, bounded in O(n^2): min(rowsum|A'| max|B'|, max|A'| colsum|B'|)
    units = min(float(np.max(np.abs(Ai).sum(-1))) * float(np.max(np.abs(Bi))),
                float(np.max(np.abs(Ai))) * float(np.max(np.abs(Bi).sum(-2))))
    if units > exact_limit(od) or g < _MIN_EXP[od] or g + math.log2(max(units, 1.0)) >= _MAX_EXP[od] \
            or g < _MIN_EXP["float32"] and od != "float64":
        return None, _why_inexact(Ai, Bi)
    if not np.all(np.isfinite(C)):
        return None, "mismatch"
    Ci = np.ldexp(C, -g)
    if not np.array_equal(Ci, np.rint(Ci)):
        return None, "mismatch"        # off the grid: not the exact product; the full check decides
    return (Ai, Bi, Ci), ""


def prefilter(k: ir.Kernel, inputs: Dict, outs: Dict, tf32: bool = False, kproj: Optional[int] = None,
              base_seed: Optional[int] = None, project: bool = True) -> Decision:
    """The first call prefilter for kernel k on these inputs and outputs (module docstring).
    ``project``: on a deferred float GEMM also run the float projection and record whether it is
    consistent (shadow mode; it decides nothing on the first call)."""
    t0 = time.perf_counter()
    f = gemm_form(k)
    if f is None:
        return Decision(False, "not_gemm", time.perf_counter() - t0)
    A, B, C = matrices(f, inputs, outs)
    rng = _rng_for(k.name, C.shape, seed() if base_seed is None else base_seed)
    iv, why = _integer_view(A, B, C, f, tf32)
    if iv is None:
        fr = None
        if project and why in ("float", "range", "tf32"):
            fr = float_projection(A, B, C, f.out_dtype, kproj or projections(), rng, tf32, f.in_dtypes)
        return Decision(False, why, time.perf_counter() - t0,
                        consistent=None if fr is None else fr.consistent)
    mr = modular_check(*iv, rng)
    if not mr.equal:
        return Decision(False, "mismatch" if mr.primes else "range", time.perf_counter() - t0, consistent=False)
    return Decision(True, "exact", time.perf_counter() - t0, mr.miss_log2, True)


def later_call(k: ir.Kernel, inputs: Dict, outs: Dict, rng: np.random.Generator, tf32: bool = False,
               kproj: Optional[int] = None) -> Optional[FloatResult]:
    """The sampled later call check: the float projection of a GEMM shaped kernel (None when the
    kernel is not one). Inconsistent: the caller runs the full float64 check on this call."""
    f = gemm_form(k)
    if f is None:
        return None
    A, B, C = matrices(f, inputs, outs)
    return float_projection(A, B, C, f.out_dtype, kproj or projections(), rng, tf32, f.in_dtypes)


# ------------------------------------------------------------------ statistics


@dataclass
class Stats:
    """Per kernel counters: first call prefilter runs, accepts, defers by reason and seconds;
    later call samples, consistent ones, escalations to the full check and seconds."""
    runs: int = 0
    accepts: int = 0
    defers: Dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    full_seconds: float = 0.0
    samples: int = 0
    consistent: int = 0
    escalations: int = 0
    sample_seconds: float = 0.0

    def record(self, d: Decision) -> None:
        """Count one first call prefilter decision and its cost."""
        self.runs += 1
        self.seconds += d.seconds
        if d.accept:
            self.accepts += 1
        else:
            self.defers[d.reason] = self.defers.get(d.reason, 0) + 1

    def add(self, o: "Stats") -> "Stats":
        """Add another kernel's counters into these; returns self."""
        self.runs += o.runs
        self.accepts += o.accepts
        for r, n in o.defers.items():
            self.defers[r] = self.defers.get(r, 0) + n
        self.seconds += o.seconds
        self.full_seconds += o.full_seconds
        self.samples += o.samples
        self.consistent += o.consistent
        self.escalations += o.escalations
        self.sample_seconds += o.sample_seconds
        return self

    def as_dict(self) -> Dict:
        """The counters as a JSON ready dict, with the deferred total."""
        return {"runs": self.runs, "accepts": self.accepts, "defers": dict(self.defers),
                "deferred": sum(self.defers.values()), "seconds": self.seconds,
                "full_check_seconds": self.full_seconds, "samples": self.samples,
                "consistent": self.consistent, "escalations": self.escalations,
                "sample_seconds": self.sample_seconds}


_LOCK = threading.Lock()
TOTAL = Stats()          # every kernel of the process


def record_total(fn) -> None:
    """Apply ``fn`` to the process wide counters under their lock."""
    with _LOCK:
        fn(TOTAL)


def total() -> Dict:
    """The process wide counters as a dict (``Stats.as_dict``)."""
    with _LOCK:
        return TOTAL.as_dict()


def reset_total() -> None:
    """Start the process wide counters again from zero."""
    global TOTAL
    with _LOCK:
        TOTAL = Stats()
