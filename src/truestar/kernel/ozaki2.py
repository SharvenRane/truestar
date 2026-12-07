"""Ozaki scheme II: exact matmuls from one int8 tensor core GEMM per modulus (docs/OZAKI2.md).

Author: Sharven Rane, 2026-11-24. Written from the mathematics of the scheme (Ozaki, Uchino and
Imamura, arXiv 2504.08009: residue number system, Chinese remainder theorem); no code was taken
from any implementation.

Idea. Turn every operand into an integer by a power of two scale per row of A and per column of B,
``x = rn(a * 2**(bits - e))``. The integer product ``X = sum_k xa_k xb_k`` is then computed modulo
``n`` pairwise coprime moduli ``m_1 .. m_n`` (all at most 256): the residues of the operands are
signed 8 bit integers, so ``X mod m_j`` is one int8 tensor core GEMM with int32 accumulation, exact
on every GPU by definition (integer arithmetic). The Chinese remainder theorem returns ``X`` from
its ``n`` residues. Ozaki scheme I (Truestar's 3 digit portable mode and the sliced float64 matmul)
needs one GEMM per pair of digits, a count that grows with the square of the digit count; here the
count grows linearly with the bits.

Steps, all integer or exact float arithmetic in a fixed order:

1. Scale. ``e`` is the exponent with ``max |row| < 2**e`` read from the bits of the row maximum
   (float32: biased exponent - 126; float64: biased exponent - 1022; zero rows get the smallest).
   TF32 operands are first rounded to TF32 to nearest even on their bits (as tcexact.py does).
2. Integers. ``t = (a * 2**s1) * 2**s2`` with ``s1 + s2 = bits - e`` (two exact power of two
   scalings), ``x = rn(t)`` (nearest, ties to even): ``|x| <= 2**bits``.
3. Residues. ``r_j = x mod m_j`` in the balanced range ``[-(m_j // 2), (m_j - 1) // 2]``, an int8.
4. GEMMs. ``c_j = (sum_k ra_j,k rb_j,k) mod m_j``: one int8 GEMM with int32 accumulation per
   modulus (exact while ``K * 128 * 128 < 2**31``, so K <= 131071).
5. Reconstruction (Garner, mixed radix with balanced digits). ``v_1 = bal(c_1)``, and for j > 1
   ``t = c_j``, ``t = (t - v_i) * inv(m_i mod m_j) mod m_j`` for i = 1 .. j - 1, ``v_j = bal(t)``.
   Then ``X = v_1 + m_1 (v_2 + m_2 (v_3 + ...))`` (Horner from the top) in exact integer arithmetic:
   one int64 when ``n <= 8``, 30 bit limbs in int64 otherwise.
6. One rounding. ``X`` is rounded once to the output format (float32 or float64), nearest even,
   then scaled by ``2**(ea + eb - bitsa - bitsb)`` with three exact power of two multiplications.

Exactness theorem (CRT reconstruction). The balanced mixed radix digits map the ``M = prod m_j``
digit tuples one to one onto the consecutive integers ``[lo_n, hi_n]`` (``lo_n = sum_j -(m_j//2)
W_j``, ``hi_n = sum_j (m_j-1)//2 W_j``, ``W_j = prod_{i<j} m_i``, ``hi_n - lo_n = M - 1``), and
distinct integers of that interval have distinct residue tuples (CRT). Garner computes, digit by
digit, the representation of the unique integer of the interval with the residues ``c_j``. So if
``|X| <= R_n = min(-lo_n, hi_n)`` the result is ``X`` exactly. ``|X| <= K 2**(bitsa + bitsb)``,
so ``n`` is chosen as the smallest count with ``K 2**(bitsa + bitsb) <= R_n``. ``check_bounds``
asserts the numbers.

So the result is the correctly rounded value of the exact dot product of the scaled integer
operands: a function of the input values only (no tile size, warp count, GPU generation or
library enters; the GEMMs may run on any int8 engine because integer sums are exact). Where the
operands are exactly representable (``a * 2**(bits - e)`` already an integer) it is the correctly
rounded exact dot product of the inputs, the "round once" matmul.

Three uses:

* ``portable_matmul`` (the portable tensor core problem; measured, not wired into the compiler
  because it is not faster than the digit kernel, docs/OZAKI2.md): float16, bfloat16
  and TF32 operands, ``bits = 21`` (float16 and TF32 values within 2**10 of their row maximum and
  bfloat16 values within 2**13 are exact), float32 result, 7 moduli for K <= 6,500, 8 above.
* ``exact_matmul``: the correctly rounded (round once) product of float operands that are exact at
  some ``bits <= 62``; refuses otherwise (TS1431).
* ``crt_matmul_f64``: the float64 verification matmul (``TRUESTAR_VERIFY_F64=crt``), bits chosen
  per call so that every entry's proven bound is at or below native float64's guarantee.

Limits: subnormal results are scaled after the rounding, so they can round twice (deterministic,
the same everywhere); an operand row or column holding a NaN or an infinity gives NaN in every
output it touches in ``portable_matmul`` (the other functions refuse non finite operands).
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

CODES = ("TS1430", "TS1431", "TS1432", "TS1433", "TS1434", "TS1435")
MAX_K = 131071                 # K * 128 * 128 <= 2**31 - 1: exact int32 residue sums
PORTABLE_BITS = 21             # operand bits of the portable mode
F32_MAX_BITS = 22              # the float32 integer step (magic rounding) needs |t| < 2**22
MAX_BITS = 62                  # the float64 integer step: int64 operands
LIMB = 30                      # limb width of the multi limb reconstruction
MAX_SINGLE = 8                 # up to 8 moduli the reconstruction fits one int64
NAN_EXP = 4096                 # exponent marking a row or column with a non finite value
U64 = 2.0 ** -53
U32 = 2.0 ** -24


class Ozaki2Error(ValueError):
    """TS1430 to TS1435: a request the CRT matmul refuses; nothing is downgraded silently."""

    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


def _coprime_moduli(lo: int = 129, hi: int = 256):
    out = []
    for m in range(hi, lo - 1, -1):
        if all(math.gcd(m, q) == 1 for q in out):
            out.append(m)
    return tuple(out)


MODULI = _coprime_moduli()      # 256, 255, 253, 251, 247, 241, 239, 233, ... (pairwise coprime)
MAX_MODULI = 24


def bal_lo(m: int) -> int:
    """The smallest balanced residue for modulus ``m``: ``-(m // 2)``.

    Args:
        m: the modulus.
    """
    return -(m // 2)


def bal_hi(m: int) -> int:
    """The largest balanced residue for modulus ``m``: ``(m - 1) // 2``.

    Args:
        m: the modulus.
    """
    return (m - 1) // 2


def crt_range(n: int) -> int:
    """R_n: every integer X with |X| <= R_n is rebuilt exactly from its residues mod MODULI[:n]."""
    lo = hi = 0
    w = 1
    for m in MODULI[:n]:
        lo += bal_lo(m) * w
        hi += bal_hi(m) * w
        w *= m
    return min(-lo, hi)


def moduli_for(K: int, bits_a: int, bits_b: int) -> int:
    """Smallest modulus count n with K * 2**(bits_a + bits_b) <= R_n (TS1432 beyond MAX_MODULI)."""
    if K > MAX_K:
        raise Ozaki2Error("TS1432", f"K = {K} is above {MAX_K}: the int32 residue sums of one int8 "
                                    f"GEMM could overflow")
    need = max(K, 1) << (bits_a + bits_b)
    for n in range(1, MAX_MODULI + 1):
        if crt_range(n) >= need:
            return n
    raise Ozaki2Error("TS1432", f"K = {K} with {bits_a} + {bits_b} operand bits needs more than "
                                f"{MAX_MODULI} moduli")


def max_bits_for(n: int, K: int) -> int:
    """Largest b with K * 2**(2b) <= R_n (equal bits for both operands), capped at MAX_BITS."""
    r = crt_range(n)
    b = 0
    while b < MAX_BITS and (max(K, 1) << (2 * (b + 1))) <= r:
        b += 1
    return b


def inverses(n: int):
    """inv[i][j] = m_i**-1 mod m_j for i < j (0 elsewhere)."""
    ms = MODULI[:n]
    return [[pow(ms[i], -1, ms[j]) if i < j else 0 for j in range(n)] for i in range(n)]


def limbs_for(n: int) -> int:
    """30 bit limbs that hold |X| <= R_n with a signed top limb below 2**29 in magnitude."""
    if n <= MAX_SINGLE:
        return 1
    bl = crt_range(n).bit_length() + 1
    return -(-(bl + 1) // LIMB) + 1


def check_bounds() -> None:
    """The inequalities the proofs use, as numbers."""
    ms = MODULI[:MAX_MODULI]
    assert all(math.gcd(a, b) == 1 for i, a in enumerate(ms) for b in ms[i + 1:])
    assert all(128 < m <= 256 for m in ms)
    assert all(-128 <= bal_lo(m) and bal_hi(m) <= 127 for m in ms)        # residues are int8
    assert MAX_K * 128 * 128 <= 2 ** 31 - 1                              # int32 GEMM sums exact
    assert (MAX_K + 1) * 128 * 128 > 2 ** 31 - 1
    for n in range(1, MAX_MODULI + 1):                                  # interval of M integers
        lo = sum(bal_lo(m) * math.prod(ms[:j]) for j, m in enumerate(ms[:n]))
        hi = sum(bal_hi(m) * math.prod(ms[:j]) for j, m in enumerate(ms[:n]))
        assert hi - lo == math.prod(ms[:n]) - 1
    assert crt_range(MAX_SINGLE) < 2 ** 63 - 1                           # one int64 holds X
    assert moduli_for(6500, PORTABLE_BITS, PORTABLE_BITS) == 7
    assert moduli_for(MAX_K, PORTABLE_BITS, PORTABLE_BITS) == 8
    assert 2 ** PORTABLE_BITS < 2 ** F32_MAX_BITS                         # magic rounding valid
    for n in range(MAX_SINGLE + 1, MAX_MODULI + 1):                       # limbs: top below 2**29
        assert crt_range(n) < 2 ** (LIMB * (limbs_for(n) - 1) + LIMB - 1)
    # Garner temporaries: (t - v) * inv with t < 256, |v| <= 128, inv < 256 stays in int32
    assert (255 + 128) * 255 < 2 ** 31


check_bounds()


def gemm_count(K: int, bits_a: int = PORTABLE_BITS, bits_b: int = PORTABLE_BITS) -> int:
    """int8 GEMMs (one per modulus) for an exact product of these operand bits over K."""
    return moduli_for(K, bits_a, bits_b)


# ------------------------------------------------------------------------------ NumPy emulation


def _f32_bits(x):
    return np.ascontiguousarray(x, dtype=np.float32).view(np.int32).astype(np.int64)


def _f64_bits(x):
    return np.ascontiguousarray(x, dtype=np.float64).view(np.int64)


def round_tf32(x: np.ndarray) -> np.ndarray:
    """Round float32 values to TF32 (10 fraction bits), as ``tcexact.round_tf32`` does.

    Args:
        x: the array.

    Returns:
        The rounded array.
    """
    from .tcexact import round_tf32 as r
    return r(x)


def _p2_32(s):
    return ((np.asarray(s, dtype=np.int64) + 127) << 23).astype(np.int32).view(np.float32)


def _p2_64(s):
    return ((np.asarray(s, dtype=np.int64) + 1023) << 52).astype(np.int64).view(np.float64)


def emulate_prep(x: np.ndarray, axis: int, bits: int, f64: bool, tf32: bool = False):
    """(integers x (int64), exponents e (int64, NAN_EXP for a non finite row)) of an operand along
    its K axis (1: rows of A, 0: columns of B), exactly as the prep kernel computes them."""
    if f64:
        x = np.asarray(x, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            mx = np.abs(x).max(axis=axis)
        bad = ~np.isfinite(mx)
        e = ((_f64_bits(np.where(bad, 0.0, mx)) >> 52) & 2047) - 1022
        e = np.maximum(e, -1022)
        s = bits - e
        s1 = s >> 1
        s2 = s - s1
        p1, p2 = _p2_64(s1), _p2_64(s2)
        if axis == 0:
            p1, p2 = p1[None, :], p2[None, :]
        else:
            p1, p2 = p1[:, None], p2[:, None]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            t = (x * p1) * p2
            at = np.abs(t)
            big = 2.0 ** 52
            r = np.where(at < big, np.copysign((at + big) - big, t), t)
            r = np.where(np.isfinite(r), r, 0.0)
        xi = r.astype(np.int64)
    else:
        x = np.asarray(x, dtype=np.float32)
        if tf32:
            x = round_tf32(x)
        with np.errstate(invalid="ignore"):
            mx = np.abs(x).max(axis=axis).astype(np.float32)
        bad = ~np.isfinite(mx)
        e = ((_f32_bits(np.where(bad, np.float32(0), mx)) >> 23) & 255) - 126
        s = bits - e
        s1 = s >> 1
        s2 = s - s1
        p1, p2 = _p2_32(s1), _p2_32(s2)
        if axis == 0:
            p1, p2 = p1[None, :], p2[None, :]
        else:
            p1, p2 = p1[:, None], p2[:, None]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            t = ((x * p1).astype(np.float32) * p2).astype(np.float32)
            rr = (t + np.float32(12582912.0)).astype(np.float32)
        xi = _f32_bits(rr) - 0x4B400000
        xi = np.where(np.isfinite(t), xi, 0)
    e = np.where(bad, NAN_EXP, e)
    xi = np.where(np.expand_dims(bad, axis), 0, xi)
    return xi.astype(np.int64), e.astype(np.int64)


def residues(xi: np.ndarray, n: int):
    """Balanced residues (int64 arrays) of integers xi mod MODULI[:n]."""
    out = []
    for m in MODULI[:n]:
        r = np.mod(xi, m)
        out.append(np.where(r > bal_hi(m), r - m, r))
    return out


def garner(cs, n: int):
    """Balanced mixed radix digits (int64 arrays) from residues c_j in [0, m_j)."""
    ms = MODULI[:n]
    inv = inverses(n)
    vs = []
    for j in range(n):
        t = np.asarray(cs[j], dtype=np.int64) % ms[j]
        for i in range(j):
            t = ((t - vs[i]) * inv[i][j]) % ms[j]
        vs.append(np.where(t > bal_hi(ms[j]), t - ms[j], t))
    return vs


def rebuild_ints(vs, n: int):
    """X = v_1 + m_1 (v_2 + m_2 (...)) as Python ints (object array)."""
    ms = MODULI[:n]
    X = vs[n - 1].astype(object)
    for j in range(n - 2, -1, -1):
        X = X * ms[j] + vs[j].astype(object)
    return X


def round_int(X: int, p: int) -> float:
    """X rounded to p significant bits, nearest even, as an exactly representable Python float."""
    if X == 0:
        return 0.0
    s = -1.0 if X < 0 else 1.0
    A = abs(X)
    L = A.bit_length()
    if L <= p:
        return s * float(A)
    sh = L - p
    q = A >> sh
    rem = A - (q << sh)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (q & 1)):
        q += 1
    return s * math.ldexp(float(q), sh)


def _split3(e):
    e = np.asarray(e, dtype=np.int64)
    s1 = (e * 21846) >> 16
    s2 = (e - s1) >> 1
    return s1, s2, e - s1 - s2


def residue_products(ra, rb, K: int):
    """c_j = (ra_j @ rb_j) mod m_j as int64 NumPy arrays: each GEMM an int32 matmul under a static
    range contract (kernel/accwidth.py: |residue| <= 128 on both sides and K <= MAX_K, so
    K * 128 * 128 <= 2**31 - 1, the bound the CUDA kernel's int32 accumulator rests on). A residue
    outside the bound is refused (TS1340), never wrapped. Same integers as int64 products."""
    from . import accwidth
    import torch

    plan = accwidth.static_plan(K, accwidth.RESIDUE_MAG, accwidth.RESIDUE_MAG, note="CRT residue GEMM")
    if plan.width != "int32":    # moduli_for refuses K above MAX_K (TS1432) before this
        raise accwidth.AccumulatorWidthError(f"K = {K}: the residue GEMM does not fit int32")
    flag = accwidth.OverflowFlag()
    out = []
    for j, (x, y) in enumerate(zip(ra, rb)):
        plan.check_operand(int(np.abs(x).max(initial=0)), flag, "A residue")
        plan.check_operand(int(np.abs(y).max(initial=0)), flag, "B residue", plan.weight_max)
        p = torch.from_numpy(np.ascontiguousarray(x, dtype=np.int32)) @ \
            torch.from_numpy(np.ascontiguousarray(y, dtype=np.int32))
        out.append(np.mod(p.to(torch.int64).numpy(), MODULI[j]))
    return out


def emulate(a: np.ndarray, b: np.ndarray, bits_a: int, bits_b: int, f64: bool, tf32: bool = False,
            out_f64: bool = False) -> np.ndarray:
    """a [M, K] @ b [K, N] by the CRT scheme, bit for bit as the CUDA kernels compute it."""
    M, K = a.shape
    N = b.shape[1]
    n = moduli_for(K, bits_a, bits_b)
    xa, ea = emulate_prep(a, 1, bits_a, f64, tf32)
    xb, eb = emulate_prep(b, 0, bits_b, f64, tf32)
    ra, rb = residues(xa, n), residues(xb, n)
    cs = residue_products(ra, rb, K)
    X = rebuild_ints(garner(cs, n), n)
    p = 53 if out_f64 else 24
    ft = np.float64 if out_f64 else np.float32
    X = X.reshape(M, N)
    sh = np.zeros((M, N), dtype=np.int64)
    if n > MAX_SINGLE:      # the kernel converts the top 62 bits (and a sticky bit), then scales
        sh = np.array([[max(abs(int(v)).bit_length() - 62, 0) for v in row] for row in X], dtype=np.int64)
    f = np.array([[math.ldexp(round_int(int(v), p), -int(s)) for v, s in zip(row, srow)]
                  for row, srow in zip(X, sh)], dtype=np.float64).astype(ft)
    e = ea[:, None] + eb[None, :] - (bits_a + bits_b) + sh
    s1, s2, s3 = _split3(np.where((ea[:, None] == NAN_EXP) | (eb[None, :] == NAN_EXP), 0, e))
    p2 = _p2_64 if out_f64 else _p2_32
    with np.errstate(over="ignore", under="ignore"):
        f = (f * p2(s1)).astype(ft)
        f = (f * p2(s2)).astype(ft)
        f = (f * p2(s3)).astype(ft)
    bad = (ea[:, None] == NAN_EXP) | (eb[None, :] == NAN_EXP)
    return np.where(bad, ft(np.nan), f).astype(ft)


def emulate_portable(a: np.ndarray, b: np.ndarray, tf32: bool = False) -> np.ndarray:
    """The portable CRT matmul of float16 / bfloat16 (given as float32) or TF32 operands."""
    return emulate(a, b, PORTABLE_BITS, PORTABLE_BITS, False, tf32, False)


def exact_bits(x: np.ndarray, axis: int) -> int:
    """Smallest bits with every entry of x (float64 values) an integer after its row (axis=1) or
    column (axis=0) scale 2**(bits - e): the bits that make the operand exact."""
    x = np.asarray(x, dtype=np.float64)
    mx = np.abs(x).max(axis=axis)
    e = np.maximum(((_f64_bits(mx) >> 52) & 2047) - 1022, -1022)
    m, ex = np.frexp(x)
    iv = np.abs(np.ldexp(m, 53)).astype(np.int64)
    low = iv & -iv
    tz = np.where(iv > 0, np.frexp(low.astype(np.float64))[1] - 1, 0)
    lsb = ex - 53 + tz
    need = (np.expand_dims(e, axis) - lsb)
    need = np.where(x != 0, need, 0)
    return int(max(1, need.max() if need.size else 1))


# ------------------------------------------------------------------------------- CUDA kernels

_SRC_CACHE: Dict[str, object] = {}


def _load(src: str, tag: str):
    key = hashlib.sha256(src.encode()).hexdigest()[:20]
    if key in _SRC_CACHE:
        return _SRC_CACHE[key]
    from .compiler import _load_module
    d = Path(os.environ.get("TRUESTAR_OZAKI2_DIR", os.path.join(tempfile.gettempdir(), "truestar_ozaki2")))
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ts_ozaki2_{tag}_{key}.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(src)
        os.replace(tmp, path)
    mod = _load_module(path, f"ts_ozaki2_{tag}_{key}")
    _SRC_CACHE[key] = mod
    return mod


def _prep_source(n: int, f64: bool) -> str:
    """Prep kernel: per row, the exponent (pass 1) and the n balanced int8 residues (pass 2)."""
    ms = MODULI[:n]
    ln = []
    w = ln.append
    w("import triton\nimport triton.language as tl\n\n")
    w("@triton.jit")
    w("def prep(px, pout, pe, R, C, CP, s_r, s_c, o_m, o_r, o_c, BITS, TF32: tl.constexpr, "
      "BR: tl.constexpr, BC: tl.constexpr):")
    w("    rr = tl.program_id(0) * BR + tl.arange(0, BR)")
    w("    mr = rr < R")
    ft = "tl.float64" if f64 else "tl.float32"
    w(f"    mx = tl.zeros((BR,), {ft})")
    w("    bad = tl.zeros((BR,), tl.int32)")
    w("    for c0 in range(0, C, BC):")
    w("        cc = c0 + tl.arange(0, BC)")
    w("        msk = mr[:, None] & (cc[None, :] < C)")
    w(f"        x = tl.load(px + rr[:, None] * s_r + cc[None, :] * s_c, mask=msk, other=0.0).to({ft})")
    if not f64:
        w("        if TF32:")
        w("            u = x.to(tl.int32, bitcast=True)")
        w("            u = (u + 4095 + ((u >> 13) & 1)) & -8192")
        w("            x = u.to(tl.float32, bitcast=True)")
    w("        ax = tl.abs(x)")
    w("        nf = (x != x) | (ax == float('inf'))")
    w("        bad = tl.maximum(bad, tl.max(nf.to(tl.int32), axis=1))")
    w("        ax = tl.where(nf, 0.0, ax)")
    w("        mx = tl.maximum(mx, tl.max(ax, axis=1))")
    if f64:
        w("    e = (((mx.to(tl.int64, bitcast=True) >> 52) & 2047) - 1022).to(tl.int32)")
        w("    e = tl.maximum(e, -1022)")
    else:
        w("    e = ((mx.to(tl.int32, bitcast=True) >> 23) & 255) - 126")
    w("    s = BITS - e")
    w("    s1 = s >> 1")
    w("    s2 = s - s1")
    if f64:
        w("    p1 = ((s1.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)")
        w("    p2 = ((s2.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)")
    else:
        w("    p1 = ((s1 + 127) << 23).to(tl.float32, bitcast=True)")
        w("    p2 = ((s2 + 127) << 23).to(tl.float32, bitcast=True)")
    w("    tl.store(pe + rr, tl.where(bad > 0, %d, e), mask=mr)" % NAN_EXP)
    w("    for c0 in range(0, CP, BC):")   # through the zero padded K: padding residues are 0
    w("        cc = c0 + tl.arange(0, BC)")
    w("        msk = mr[:, None] & (cc[None, :] < C)")
    w("        mks = mr[:, None] & (cc[None, :] < CP)")
    w(f"        x = tl.load(px + rr[:, None] * s_r + cc[None, :] * s_c, mask=msk, other=0.0).to({ft})")
    if not f64:
        w("        if TF32:")
        w("            u = x.to(tl.int32, bitcast=True)")
        w("            u = (u + 4095 + ((u >> 13) & 1)) & -8192")
        w("            x = u.to(tl.float32, bitcast=True)")
    w("        t = (x * p1[:, None]) * p2[:, None]")
    w("        ok = (t == t) & (tl.abs(t) != float('inf')) & (bad[:, None] == 0)")
    if f64:
        w("        at = tl.abs(t)")
        w("        r = (at + 4503599627370496.0) - 4503599627370496.0")
        w("        r = tl.where(t < 0, -r, r)")
        w("        r = tl.where(at < 4503599627370496.0, r, t)")
        w("        xi = tl.where(ok, r, 0.0).to(tl.int64)")
        it = "tl.int64"
    else:
        w("        r = t + 12582912.0")
        w("        xi = tl.where(ok, r.to(tl.int32, bitcast=True) - 1262485504, 0)")
        it = "tl.int32"
    w("        base = pout + rr[:, None] * o_r + cc[None, :] * o_c")
    if f64:   # 21 bit pieces in int32: x = x2 2**42 + x1 2**21 + x0 (int64 remainders are slow)
        w("        x0 = (xi & 2097151).to(tl.int32)")
        w("        x1 = ((xi >> 21) & 2097151).to(tl.int32)")
        w("        x2 = (xi >> 42).to(tl.int32)")
    for j, m in enumerate(ms):
        if m == 256:
            w(f"        q = xi.to(tl.int8)")      # low 8 bits, two's complement: the balanced residue
        elif f64:
            w(f"        q = (x2 % {m}) * {pow(2, 42, m)} + (x1 % {m}) * {pow(2, 21, m)} + x0 % {m}")
            w(f"        q = q % {m}")
            w(f"        q = tl.where(q < 0, q + {m}, q)")
            w(f"        q = tl.where(q > {bal_hi(m)}, q - {m}, q).to(tl.int8)")
        else:
            w(f"        q = xi % {m}")
            w(f"        q = tl.where(q < 0, q + {m}, q)")
            w(f"        q = tl.where(q > {bal_hi(m)}, q - {m}, q).to(tl.int8)")
        w(f"        tl.store(base + {j} * o_m, q, mask=mks)")
    _ = it
    return "\n".join(ln) + "\n"


_GEMM_SRC = '''import triton
import triton.language as tl


@triton.jit
def gemm(pa, pb, pc, pm, M, N, KP, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
         GROUP: tl.constexpr):
    # c_j = (A_j @ B_j) mod m_j for the modulus j = program_id(1): an exact int8 GEMM. Both
    # residue matrices are K major ([n, M, KP] and [n, N, KP]) with KP a multiple of BK.
    pid = tl.program_id(0)
    j = tl.program_id(1)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    group = GROUP * num_n
    first_m = (pid // group) * GROUP
    gsize = tl.minimum(num_m - first_m, GROUP)
    pm_ = first_m + (pid % group) % gsize
    pn_ = (pid % group) // gsize
    rm = pm_ * BM + tl.arange(0, BM)
    rn = pn_ * BN + tl.arange(0, BN)
    ra = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rb = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)
    rk = tl.arange(0, BK)
    jl = j.to(tl.int64)
    a_ptr = pa + jl * M * KP + ra[:, None] * KP + rk[None, :]
    b_ptr = pb + jl * N * KP + rb[None, :] * KP + rk[:, None]
    acc = tl.zeros((BM, BN), tl.int32)
    for k0 in range(0, KP, BK):
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptr += BK
        b_ptr += BK
    m = tl.load(pm + j)
    c = acc % m
    c = tl.where(c < 0, c + m, c)
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(pc + jl * M * N + rm[:, None] * N + rn[None, :], c.to(tl.uint8), mask=msk)
'''



def _rebuild_source(n: int, out_f64: bool) -> str:
    """Rebuild kernel: Garner digits, exact Horner, one rounding, exact scaling."""
    ms = MODULI[:n]
    inv = inverses(n)
    L = limbs_for(n)
    ln = []
    w = ln.append
    w("import triton\nimport triton.language as tl\n\n")
    w("@triton.jit")
    w("def rebuild(pc, pea, peb, pout, MN, N, EOFF, BLOCK: tl.constexpr):")
    w("    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)")
    w("    msk = off < MN")
    w("    i = off // N")
    w("    jn = off - i * N")
    for j, m in enumerate(ms):
        w(f"    t = tl.load(pc + {j} * MN + off, mask=msk, other=0).to(tl.int32)")
        for i in range(j):
            w(f"    t = ((t - v{i}) * {inv[i][j]}) % {m}")
            w(f"    t = tl.where(t < 0, t + {m}, t)")
        w(f"    v{j} = tl.where(t > {bal_hi(m)}, t - {m}, t)")
    ft = "tl.float64" if out_f64 else "tl.float32"
    if L == 1:
        w(f"    X = v{n - 1}.to(tl.int64)")
        for j in range(n - 2, -1, -1):
            w(f"    X = X * {ms[j]} + v{j}")
        w(f"    f = X.to({ft})")
        w("    sh = tl.zeros_like(X)")
    else:
        mask = (1 << LIMB) - 1
        w(f"    l0 = v{n - 1}.to(tl.int64)")
        for k in range(1, L):
            w(f"    l{k} = tl.zeros_like(l0)")
        for j in range(n - 2, -1, -1):
            w(f"    l0 = l0 * {ms[j]} + v{j}")
            for k in range(1, L):
                w(f"    l{k} = l{k} * {ms[j]}")
            for k in range(L - 1):
                w(f"    cy = l{k} >> {LIMB}")
                w(f"    l{k} = l{k} & {mask}")
                w(f"    l{k + 1} = l{k + 1} + cy")
        w(f"    neg = l{L - 1} < 0")
        for k in range(L):
            w(f"    l{k} = tl.where(neg, -l{k}, l{k})")
        for k in range(L - 1):
            w(f"    cy = l{k} >> {LIMB}")
            w(f"    l{k} = l{k} & {mask}")
            w(f"    l{k + 1} = l{k + 1} + cy")
        # bit length of the magnitude, then its top 62 bits with a sticky bit, one conversion
        w("    bl = tl.zeros_like(l0)")
        for k in range(L):
            w(f"    bk = ((l{k}.to(tl.float64).to(tl.int64, bitcast=True) >> 52) & 2047) - 1022")
            w(f"    bl = tl.where(l{k} != 0, {LIMB * k} + bk, bl)")
        w("    sh = tl.maximum(bl - 62, 0)")
        w("    Y = tl.zeros_like(l0)")
        w("    st = tl.zeros_like(l0)")
        for k in range(L):
            w(f"    s = {LIMB * k} - sh")
            w("    sl = tl.minimum(tl.maximum(s, 0), 62)")
            w("    sr = tl.minimum(tl.maximum(-s, 0), 62)")
            w(f"    Y = Y + tl.where(s >= 0, l{k} << sl, l{k} >> sr)")
            w(f"    st = st | tl.where(s >= 0, 0, l{k} & (((tl.zeros_like(l0) + 1) << sr) - 1))")
        w("    Y = Y | (st != 0).to(tl.int64)")
        w(f"    f = Y.to({ft})")
        w("    f = tl.where(neg, -f, f)")
    w("    ea = tl.load(pea + i, mask=msk, other=0)")
    w("    eb = tl.load(peb + jn, mask=msk, other=0)")
    w(f"    bad = (ea == {NAN_EXP}) | (eb == {NAN_EXP})")
    w("    e = tl.where(bad, 0, ea.to(tl.int64) + eb.to(tl.int64) + EOFF + sh)")
    w("    s1 = (e * 21846) >> 16")
    w("    s2 = (e - s1) >> 1")
    w("    s3 = e - s1 - s2")
    if out_f64:
        for s in ("s1", "s2", "s3"):
            w(f"    f = f * (({s} + 1023) << 52).to(tl.float64, bitcast=True)")
    else:
        for s in ("s1", "s2", "s3"):
            w(f"    f = f * (({s}.to(tl.int32) + 127) << 23).to(tl.float32, bitcast=True)")
    w("    f = tl.where(bad, float('nan'), f)")
    w("    tl.store(pout + off, f, mask=msk)")
    return "\n".join(ln) + "\n"


_PARTS: Dict[tuple, tuple] = {}


def _cuda_parts(n: int, f64_in: bool, out_f64: bool):
    key = (n, f64_in, out_f64)
    if key in _PARTS:
        return _PARTS[key]
    prep = _load(_prep_source(n, f64_in), "prep").prep
    gemm = _load(_GEMM_SRC, "gemm").gemm
    rebuild = _load(_rebuild_source(n, out_f64), "rebuild").rebuild
    _PARTS[key] = (prep, gemm, rebuild)
    return _PARTS[key]


_CAP: Dict[object, tuple] = {}


def _check_cuda(*ts):
    import torch
    for t in ts:
        if not t.is_cuda:
            raise Ozaki2Error("TS1430", "the CRT matmul runs on CUDA tensors (int8 tensor cores); "
                                        "emulate() is its CPU twin")
    if getattr(torch.version, "hip", None):
        raise Ozaki2Error("TS1430", "the CRT matmul was not measured on ROCm")
    d = ts[0].device
    if d not in _CAP:
        _CAP[d] = tuple(torch.cuda.get_device_capability(d))
    cap = _CAP[d]
    if tuple(cap) < (8, 0):
        raise Ozaki2Error("TS1430", f"the CRT matmul needs int8 tensor cores of sm_80 or newer "
                                    f"(this GPU is sm_{cap[0]}{cap[1]})")


@dataclass
class CrtStats:
    """Time spent in the CRT GEMMs, in milliseconds, and the number of calls."""
    gemm_ms: float = 0.0
    calls: int = 0


def crt_matmul(a, b, bits_a: int, bits_b: int, f64_in: bool, out_f64: bool, tf32: bool = False,
               block: Tuple[int, int, int] = (128, 128, 64), warps: int = 8, stages: int = 3):
    """(C, n): a [M, K] @ b [K, N] by the CRT scheme on CUDA, as ``emulate`` computes it."""
    import torch
    import triton

    _check_cuda(a, b)
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise Ozaki2Error("TS1434", f"needs M x K and K x N matrices, got {tuple(a.shape)} and "
                                    f"{tuple(b.shape)}")
    M, K = a.shape
    N = b.shape[1]
    n = moduli_for(K, bits_a, bits_b)
    if not f64_in and max(bits_a, bits_b) > F32_MAX_BITS:
        raise Ozaki2Error("TS1434", f"float32 operand integers hold at most {F32_MAX_BITS} bits")
    prep, gemm, rebuild = _cuda_parts(n, f64_in, out_f64)
    dev = a.device
    out = torch.empty((M, N), dtype=torch.float64 if out_f64 else torch.float32, device=dev)
    if M == 0 or N == 0:
        return out, n
    BM, BN, BK = block
    KP = -(-K // BK) * BK
    ra = torch.empty((n, M, KP), dtype=torch.int8, device=dev)
    rb = torch.empty((n, N, KP), dtype=torch.int8, device=dev)
    ea = torch.empty((M,), dtype=torch.int32, device=dev)
    eb = torch.empty((N,), dtype=torch.int32, device=dev)
    BR, BC = 16, 128
    with torch.cuda.device(dev):
        prep[(triton.cdiv(M, BR),)](a, ra, ea, M, K, KP, a.stride(0), a.stride(1), M * KP, KP, 1, bits_a,
                                    TF32=bool(tf32), BR=BR, BC=BC, num_warps=4, enable_fp_fusion=False)
        prep[(triton.cdiv(N, BR),)](b, rb, eb, N, K, KP, b.stride(1), b.stride(0), N * KP, KP, 1, bits_b,
                                    TF32=bool(tf32), BR=BR, BC=BC, num_warps=4, enable_fp_fusion=False)
        c = torch.empty((n, M, N), dtype=torch.uint8, device=dev)
        mods = _mods_tensor(n, dev)
        gemm[(triton.cdiv(M, BM) * triton.cdiv(N, BN), n)](ra, rb, c, mods, M, N, KP, BM=BM, BN=BN,
                                                           BK=BK, GROUP=8, num_warps=warps,
                                                           num_stages=stages, enable_fp_fusion=False)
        BLOCK = 512
        rebuild[(triton.cdiv(M * N, BLOCK),)](c, ea, eb, out, M * N, N, -(bits_a + bits_b), BLOCK=BLOCK,
                                              num_warps=4, enable_fp_fusion=False)
    return out, n


_MODS: Dict[tuple, object] = {}


def _mods_tensor(n, dev):
    import torch
    key = (n, str(dev))
    if key not in _MODS:
        _MODS[key] = torch.tensor(MODULI[:n], dtype=torch.int32, device=dev)
    return _MODS[key]


def _block_for(M: int, N: int):
    """GEMM tile: big tiles for big outputs, small ones when there are few output tiles."""
    if M <= 32:
        return (32, 128, 64), 4, 3
    if M * N <= 256 * 256:
        return (64, 64, 64), 4, 3
    return (128, 128, 64), 8, 3


def portable_matmul(a, b, tf32: bool = False):
    """a [M, K] @ b [K, N] (float16, bfloat16, or float32 read as TF32) as the portable CRT matmul:
    float32, the same bits on every NVIDIA GPU from sm_80 on (``emulate_portable`` is its CPU twin)."""
    import torch
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise Ozaki2Error("TS1434", f"portable CRT operands are float16, bfloat16 or float32 (TF32), "
                                    f"not {a.dtype}")
    if (a.dtype == torch.float32) != bool(tf32) and a.dtype == torch.float32:
        raise Ozaki2Error("TS1434", "float32 operands are portable only as TF32 (tf32=True)")
    blk, wp, st = _block_for(a.shape[0], b.shape[1])
    return crt_matmul(a, b, PORTABLE_BITS, PORTABLE_BITS, False, False, tf32, blk, wp, st)[0]


def exact_matmul(a, b, out_dtype=None):
    """(C, n): the correctly rounded (round once) product a @ b of float operands, computed exactly
    on int8 tensor cores. Refuses operands that are not exact at 62 bits per row (TS1431) and non
    finite operands (TS1433). out_dtype: torch.float32 or torch.float64 (default)."""
    import torch
    out_dtype = out_dtype or torch.float64
    if out_dtype not in (torch.float32, torch.float64):
        raise Ozaki2Error("TS1434", f"exact_matmul rounds to float32 or float64, not {out_dtype}")
    _check_cuda(a, b)
    a64, b64 = a.to(torch.float64), b.to(torch.float64)
    if not (torch.isfinite(a64).all() and torch.isfinite(b64).all()):
        raise Ozaki2Error("TS1433", "exact_matmul takes finite operands only")
    ba, bb = exact_bits_torch(a64, 1), exact_bits_torch(b64, 0)
    if max(ba, bb) > MAX_BITS:
        raise Ozaki2Error("TS1431", f"the operands need {max(ba, bb)} bits per row or column to be "
                                    f"exact (at most {MAX_BITS}): their entries span too wide a range "
                                    f"of exponents for an exact product")
    blk, wp, st = _block_for(a.shape[0], b.shape[1])
    C, n = crt_matmul(a64, b64, ba, bb, True, out_dtype == torch.float64, False, blk, wp, st)
    return C, n


def exact_bits_torch(x, axis: int) -> int:
    """exact_bits on a float64 torch tensor (on its device)."""
    import torch
    mx = x.abs().amax(dim=axis, keepdim=True)
    e = torch.clamp(((mx.view(torch.int64) >> 52) & 2047) - 1022, min=-1022)
    m, ex = torch.frexp(x)
    iv = torch.ldexp(m, torch.tensor(53, device=x.device)).abs().to(torch.int64)
    low = iv & -iv
    tz = torch.where(iv > 0, torch.frexp(low.to(torch.float64))[1].to(torch.int64) - 1, 0)
    lsb = ex.to(torch.int64) - 53 + tz
    need = torch.where(x != 0, e - lsb, torch.zeros_like(lsb))
    return int(max(1, int(need.max()) if need.numel() else 1))


# ------------------------------------------------------------------ float64 verification matmul


@dataclass
class CrtInfo:
    """What one CRT matmul did: moduli and GEMMs used, bits per operand, entries recomputed natively,
    the worst ratio of the error bound to float64's guarantee, and the CPU cross check when run.
    """
    moduli: int
    gemms: int
    bits: int
    native_entries: int
    entries: int
    worst_bound_ratio: float
    cpu_checked: bool = False
    cpu_worst_ratio: float = 0.0
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> Dict:
        """The info as a dict, notes as a list.

        Returns:
            The dict.
        """
        return dict(self.__dict__, notes=list(self.notes))


MIN_F64_BITS = 55     # operand rounding 2**-56: the sliced path's 8 digit truncation (2**-56)
_checked = set()


def _gamma(n: int, u: float = U64) -> float:
    return n * u / (1 - n * u)


def crt_matmul_f64(a, b, moduli: Optional[int] = None, check_cpu: Optional[bool] = None,
                   fix_entries: bool = True):
    """(A @ B in float64, CrtInfo) on int8 tensor cores with a proven per entry bound at or below
    native float64's guarantee (the role of f64emu.sliced_matmul, with one GEMM per modulus).

    Every entry is the correctly rounded value of the exact product of the operands rounded to
    ``bits`` per row / column, so its error is at most
    ``(1 + u) (2**-(bits+1) (cB_j + rA_i) + K 2**-2(bits+1)) + u P_ij`` in scaled units (rows of A
    and columns of B scaled to below 1; rA, cB their absolute sums, P = |A'||B'|). The modulus
    count is the smallest from the one that holds MIN_F64_BITS (the accuracy of the sliced path's
    8 digits) up whose largest bits meet native float64's
    ``gamma_K P`` on all but 0.1% of entries; those are recomputed as native dots."""
    import torch
    from .f64emu import _bounds, _cpu_check

    _check_cuda(a, b)
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise Ozaki2Error("TS1434", f"needs M x K and K x N matrices, got {tuple(a.shape)} and "
                                    f"{tuple(b.shape)}")
    a, b = a.to(torch.float64), b.to(torch.float64)
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise Ozaki2Error("TS1433", "the CRT float64 matmul takes finite operands only")
    M, K = a.shape
    N = b.shape[1]
    if K > MAX_K:
        raise Ozaki2Error("TS1432", f"K = {K} is above {MAX_K}")
    mxa = a.abs().amax(1, keepdim=True)
    mxb = b.abs().amax(0, keepdim=True)
    ea = torch.clamp(((mxa.view(torch.int64) >> 52) & 2047) - 1022, min=-1022)
    eb = torch.clamp(((mxb.view(torch.int64) >> 52) & 2047) - 1022, min=-1022)
    Ap = torch.ldexp(a, -ea)
    Bp = torch.ldexp(b, -eb)
    P_lo, P_hi = _bounds(Ap, Bp, K)
    rA = Ap.abs().sum(1, keepdim=True)
    cB = Bp.abs().sum(0, keepdim=True)
    native = _gamma(K) * P_lo

    def bound(bits):
        h = 2.0 ** -(bits + 1)
        return (1 + U64) * (h * (cB + rA) + K * h * h) * (1 + 2.0 ** -40) + U64 * P_hi

    first = moduli_for(K, MIN_F64_BITS, MIN_F64_BITS)
    choices = [moduli] if moduli else [n for n in range(first, MAX_MODULI + 1)]
    for n in choices:
        bits = max_bits_for(n, K)
        E = bound(bits)
        bad = E > native
        nbad = int(bad.sum())
        if nbad <= (M * N) // 1000 or n == choices[-1] or bits == MAX_BITS:
            break
    n = moduli_for(K, bits, bits)
    blk, wp, st = _block_for(M, N)
    C, n = crt_matmul(a, b, bits, bits, True, True, False, blk, wp, st)
    ratio = E / torch.where(native > 0, native, torch.full_like(native, float("inf")))
    ratio = torch.where(native > 0, ratio, torch.where(E > 0, torch.full_like(E, float("inf")),
                                                       torch.zeros_like(E)))
    notes = []
    nfix = 0
    if fix_entries and nbad:
        idx = bad.nonzero()
        step = max(1, (1 << 24) // max(K, 1))
        for c0 in range(0, idx.shape[0], step):
            ii, jj = idx[c0:c0 + step, 0], idx[c0:c0 + step, 1]
            C[ii, jj] = (a[ii] * b[:, jj].t()).sum(1)
        nfix = int(idx.shape[0])
        notes.append(f"{nfix} entries recomputed as native float64 dots (bound above native)")
        ratio = torch.where(bad, torch.ones_like(ratio), ratio)
    info = CrtInfo(moduli=n, gemms=n, bits=bits, native_entries=nfix, entries=M * N,
                   worst_bound_ratio=float(ratio.max()) if M * N else 0.0, notes=tuple(notes))
    key = (M, N, K, n)
    if check_cpu or (check_cpu is None and key not in _checked):
        try:
            _cpu_check(a, b, C, torch.ldexp(E, ea + eb), torch.ldexp(native, ea + eb), info)
        except AssertionError as ex:
            raise Ozaki2Error("TS1435", f"CRT float64 matmul disagrees with the CPU: {ex}") from ex
        _checked.add(key)
    return C, info


def crt_einsum(spec: str, x, y):
    """torch.einsum(spec, x, y) in float64 through crt_matmul_f64 (two operands, one contracted
    letter), or None for another form."""
    from .f64emu import sliced_einsum
    return sliced_einsum(spec, x, y, matmul=lambda p, q: crt_matmul_f64(p, q)[0])
