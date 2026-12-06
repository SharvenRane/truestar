"""kernel/cpu_bits.div and sqrt against the generated header's _div and _sqrt: the same float64
bits for every operand type pair and the edge values (NaN, infinities, signed zeros, subnormals,
huge), a NaN for a NaN (its sign and payload are LLVM's to pick in either form: the header's
_sqrt of a negative float64 compiles to the bare square root, whose NaN is negative, and every
store writes a NaN as the canonical quiet NaN, kernel/cpu_bits.py), and the generated kernels
emit them (an AdamW update's division and square root)."""

import math

import numba
import numpy as np
import pytest

from truestar.kernel import cpu_backend, cpu_bits

_ns = {}
exec(compile(cpu_backend.HEADER, "header", "exec"), _ns)
_hdiv, _hsqrt = _ns["_div"], _ns["_sqrt"]

EDGE = [0.0, -0.0, 1.0, -1.0, 2.0, 3.0, 0.1, -7.5, math.inf, -math.inf, math.nan, -math.nan,
        1e-45, -1e-45, 1.1754943508222875e-38, 1e-40, 3.4028234663852886e38, -3.4028234663852886e38,
        5e-324, 2.2250738585072014e-308, 1e300, -1e300, 1.7976931348623157e308, 1e-8, 65504.0]


def _vals(dt, n=400):
    rng = np.random.default_rng(7)
    r = np.concatenate([np.array(EDGE, dtype=np.float64).astype(dt),
                        rng.standard_normal(n).astype(dt),
                        (rng.standard_normal(n) * 10.0 ** rng.integers(-40, 40, n)).astype(dt),
                        rng.integers(np.iinfo(np.int32).min, np.iinfo(np.int32).max, n, dtype=np.int64)
                        .astype(np.int32).view(np.float32).astype(dt)])
    return r


def _same(want, got):
    nan = np.isnan(want)
    return np.array_equal(nan, np.isnan(got)) and np.array_equal(want[~nan].view(np.int64),
                                                                  got[~nan].view(np.int64))


def _mk(f, n):
    if n == 2:
        @numba.njit
        def k(a, b, o):
            for i in range(a.size):
                for j in range(b.size):
                    o[i, j] = f(a[i], b[j])
    else:
        @numba.njit
        def k(a, o):
            for i in range(a.size):
                o[i] = f(a[i])
    return k


@pytest.mark.parametrize("ta,tb", [(np.float32, np.float32), (np.float32, np.float64),
                                   (np.float64, np.float32), (np.float64, np.float64)])
def test_div_bits(ta, tb):
    a, b = _vals(ta, 120), _vals(tb, 120)
    want = np.empty((a.size, b.size))
    got = np.empty((a.size, b.size))
    _mk(_hdiv, 2)(a, b, want)
    _mk(cpu_bits.div, 2)(a, b, got)
    assert _same(want, got)


@pytest.mark.parametrize("t", [np.float32, np.float64])
def test_sqrt_bits(t):
    a = _vals(t, 5000)
    want = np.empty(a.size)
    got = np.empty(a.size)
    _mk(_hsqrt, 1)(a, want)
    _mk(cpu_bits.sqrt, 1)(a, got)
    assert _same(want, got)


def test_sqrt_bits_every_float32():
    # every float32 value, in blocks of 2**24
    k1, k2 = _mk(_hsqrt, 1), _mk(cpu_bits.sqrt, 1)
    w = np.empty(1 << 24)
    g = np.empty(1 << 24)
    for blk in range(256):
        a = (np.arange(1 << 24, dtype=np.uint64) + (blk << 24)).astype(np.uint32).view(np.float32)
        k1(a, w)
        k2(a, g)
        assert _same(w, g), blk


def test_int_operands_take_the_header_form():
    @numba.njit
    def k(a, b):
        return cpu_bits.div(a, b), cpu_bits.sqrt(a), cpu_bits.div(a, 2.0)
    assert k(3, 0) == (math.inf, math.sqrt(3), 1.5)
    assert math.isnan(k(0, 0)[0]) and math.isnan(k(-4, 1)[1])


def _update_kernel():
    """An AdamW like update: float32 moments, a float64 constant, a scalar divisor."""
    from truestar import kernel as K
    from truestar.kernel import ir
    M = K.sym("M")
    m, v, c = K.buffer("m", (M, 37)), K.buffer("v", (M, 37)), K.buffer("c", (1,))
    i, j = K.axis("i", M), K.axis("j", 37)
    den = ir.round32(ir.round32(ir.sqrt(v[i, j])) / c[0]) + 1e-8
    return K.kernel("upd", [K.output("y", (i, j), m[i, j] / ir.round32(den))])


def test_kernels_emit_the_branch_free_forms(monkeypatch):
    """The generated kernel divides and takes the square root through cpu_bits (before: the
    header's branches), with the bits of numpy loops over the header's _div and _sqrt."""
    import torch
    from truestar import kernel as K
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    ck = K.compile(_update_kernel(), "cpu")
    body = ck.art.source[ck.art.source.index("def kern("):]
    assert "_bdiv(" in body and "_bsqrt(" in body
    assert "_div(" not in body and "_sqrt(" not in body
    rng = np.random.default_rng(3)
    m = rng.standard_normal((50, 37)).astype(np.float32)
    v = np.abs(rng.standard_normal((50, 37))).astype(np.float32) * 1e-6
    edge = np.array(EDGE, dtype=np.float64).astype(np.float32)
    m[0, :len(edge)] = edge
    v[1, :len(edge)] = edge
    m[2, :len(edge)] = edge
    v[2, :len(edge)] = edge[::-1]
    v[3, :] = 0.0
    m[3, :len(edge)] = edge
    for c in (np.float32(0.7), np.float32(0.0), np.float32(np.inf), np.float32(np.nan)):
        cc = np.array([c], dtype=np.float32)
        y = ck(m=torch.from_numpy(m), v=torch.from_numpy(v), c=torch.from_numpy(cc))
        y = y if not isinstance(y, dict) else y["y"]
        want = np.empty_like(m)
        for a in range(50):
            for b in range(37):
                s = np.float32(_hsqrt(float(v[a, b])))
                d = np.float32(np.float32(_hdiv(float(s), float(cc[0]))) + 1e-8)
                want[a, b] = np.float32(_hdiv(float(m[a, b]), float(d)))
        wb = want.view(np.int32).copy()
        wb[np.isnan(want)] = 0x7FC00000
        assert np.array_equal(y.numpy().view(np.int32), wb), c
