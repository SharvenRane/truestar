"""A NumPy float32 mirror of the round once Triton helpers (docs/ROUND_ONCE.md, "Derived bounds").

The mirror does not restate any algorithm: it executes the Python text that ``roundonce.triton_source``
generates for Triton, with ``tl`` and ``libdevice`` bound to NumPy operations of the same IEEE
semantics. So every constant, split parameter and operation order flows from the generator, and a
change to the generated source changes the mirror with it.

What each Triton operation becomes:

* float32 ``+ - *``, comparisons, ``tl.math.div_rn``, ``tl.floor``, ``tl.abs``, selection: the NumPy
  float32 operation, which is the IEEE 754 operation rounded to nearest even (NumPy 2 keeps a Python
  float literal as a float32 operand, NEP 50; every literal in the generated pair source is a float32
  value, ``roundonce._lit32`` asserts it);
* ``tl.minimum`` and ``tl.maximum``: ``np.fmin`` and ``np.fmax``. Triton's default (no NaN
  propagation) gives the other operand when one is NaN, as the GPU's min and max instructions do;
  ``np.minimum`` would give the NaN (measured on an A10G: the erf pair of a NaN input clamps it to
  0.75 there);
* ``tl.fma``: ``fma32`` below, an exact float32 fused multiply add built from float64 operations;
* integer and bit steps (``.to(..., bitcast=True)``, shifts, masks): NumPy int32 and int64;
* the float64 fallback helpers (``_ro_<f>_f64``): NumPy float64, with ``libdevice.sqrt_rn`` the
  correctly rounded float64 square root.

By default a whole input array is one "block": block level reductions (``tl.max``, ``tl.sum``, the
single value fallback loop) run over the array. The value of every element is the float64
sequence's or the pair's on its own input either way, so the block size does not change any final
result, nor any pair output of a live element. It does change the raw pair outputs of elements that
are not live: a pair skips a branch (``if tl.max(...) != 0``) for a block with no live element in
it, so those elements keep the zeros the branch would have overwritten. ``call(..., block=B)`` runs
the array in blocks of B elements, as a launch with BLOCK = B does, to compare every output bit.

fma32(a, b, c): the product a b of two float32 values has at most 48 significant bits and is exact
in float64 (its exponent stays inside float64's normal range). The sum s = RN64(p + c) and its
exact error (Knuth's two sum, no overflow possible here) give the exact value p + c = s + err. If
err is not 0 and s has an even last bit, s is moved one float64 step towards err: that is p + c
rounded to odd at 53 bits. Rounding a value rounded to odd at 53 bits to nearest at 24 bits (or
fewer, in the float32 subnormal range) equals rounding the exact value to nearest, since 53 >= 24 + 2.
tests/test_pairmirror.py checks fma32 against Fraction arithmetic on random and edge operands.
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np


# ============================================================================ exact float32 fma

def fma32(a, b, c) -> np.ndarray:
    """a * b + c rounded once to float32 (round to nearest even), elementwise; a, b, c float32.
    The same computation as ``fma32_numpy``, compiled by numba when it is installed (about 30 times
    faster; tests/test_pairmirror.py checks both against Fraction arithmetic)."""
    loop = _fma_loop()
    if loop is None:
        return fma32_numpy(a, b, c)
    a, b, c = np.broadcast_arrays(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32),
                                  np.asarray(c, dtype=np.float32))
    shape = a.shape
    out = np.empty(shape, np.float32)
    loop(np.ascontiguousarray(a).reshape(-1), np.ascontiguousarray(b).reshape(-1),
         np.ascontiguousarray(c).reshape(-1), out.reshape(-1))
    return out


_FMA = []


def _fma_loop():
    if not _FMA:
        try:
            import math
            import numba

            @numba.njit(fastmath=False, error_model="numpy")
            def loop(a, b, c, out):
                for i in range(a.shape[0]):
                    p = np.float64(a[i]) * np.float64(b[i])
                    cc = np.float64(c[i])
                    s = p + cc
                    bb = s - p
                    err = (p - (s - bb)) + (cc - bb)
                    if err != 0.0 and math.isfinite(s) and math.isfinite(err):
                        m, e = math.frexp(s)
                        if int(abs(m) * 9007199254740992.0) % 2 == 0:      # even last bit of s
                            s = np.nextafter(s, np.inf if err > 0.0 else -np.inf)
                    out[i] = np.float32(s)
            _FMA.append(loop)
        except ImportError:
            _FMA.append(None)
    return _FMA[0]


def fma32_numpy(a, b, c) -> np.ndarray:
    """fma32 in NumPy operations (round to odd on the float64 bits)."""
    a64 = np.asarray(a, dtype=np.float32).astype(np.float64)
    b64 = np.asarray(b, dtype=np.float32).astype(np.float64)
    c64 = np.asarray(c, dtype=np.float32).astype(np.float64)
    with np.errstate(all="ignore"):
        p = a64 * b64                                  # exact: 48 bits, exponent inside float64's range
        s = p + c64
        bb = s - p
        err = (p - (s - bb)) + (c64 - bb)              # p + c = s + err exactly
        bits = s.view(np.int64)
        fix = np.isfinite(s) & (err != 0) & ((bits & 1) == 0)
        step = np.where((err > 0) == (s > 0), 1, -1).astype(np.int64)
        odd = np.where(fix, bits + step, bits).view(np.float64)
        return odd.astype(np.float32)


# ============================================================================ the tl namespace

class TArr(np.ndarray):
    """An ndarray with Triton's ``.to(dtype, bitcast=...)``."""

    def to(self, dtype, bitcast=False):
        """tl's .to: a value cast, or with bitcast=True a reinterpretation of the bits."""
        a = np.asarray(self)
        if bitcast:
            return a.view(dtype).view(TArr)
        return a.astype(dtype).view(TArr)


def _arr(v, dtype=None) -> TArr:
    return np.asarray(v, dtype=dtype).view(TArr)


def _kind(*vals):
    """The dtype a Triton expression of these operands has: the arrays' dtype; for Python constants
    alone float32 (a float literal) or int32."""
    dt = None
    for v in vals:
        if isinstance(v, np.ndarray) or isinstance(v, np.generic):
            dt = v.dtype if dt is None else np.result_type(dt, v.dtype)
    if dt is None:
        dt = np.dtype(np.float32) if any(isinstance(v, float) for v in vals) else np.dtype(np.int32)
    return dt


class _Math:
    @staticmethod
    def sqrt_rn(a):
        with np.errstate(all="ignore"):
            return _arr(np.sqrt(_arr(a, np.float32)))

    @staticmethod
    def div_rn(a, b):
        with np.errstate(all="ignore"):
            return _arr(np.divide(_arr(a, np.float32), _arr(b, np.float32)))


class _TL:
    float32 = np.float32
    float64 = np.float64
    int32 = np.int32
    int64 = np.int64
    int16 = np.int16
    math = _Math()

    @staticmethod
    def where(c, a, b):
        dt = _kind(a, b)
        return _arr(np.where(np.asarray(c), np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)))

    @staticmethod
    def fma(a, b, c):
        return _arr(fma32(a, b, c))

    @staticmethod
    def abs(a):
        return _arr(np.abs(a))

    @staticmethod
    def floor(a):
        return _arr(np.floor(a))

    @staticmethod
    def minimum(a, b):
        dt = _kind(a, b)
        return _arr(np.fmin(np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)))

    @staticmethod
    def maximum(a, b):
        dt = _kind(a, b)
        return _arr(np.fmax(np.asarray(a, dtype=dt), np.asarray(b, dtype=dt)))

    @staticmethod
    def zeros_like(a):
        return _arr(np.zeros_like(np.asarray(a)))

    @staticmethod
    def max(a):
        return _arr(np.max(np.asarray(a)))

    @staticmethod
    def min(a):
        return _arr(np.min(np.asarray(a)))

    @staticmethod
    def sum(a):
        return _arr(np.sum(np.asarray(a)))

    @staticmethod
    def sqrt(a):
        return _arr(np.sqrt(np.asarray(a)))


class _Libdevice:
    @staticmethod
    def floor(a):
        return _arr(np.floor(np.asarray(a)))

    @staticmethod
    def sqrt_rn(a):
        return _arr(np.sqrt(np.asarray(a)))


class _Triton:
    @staticmethod
    def jit(fn):
        return fn


TL = _TL()
LIBDEVICE = _Libdevice()

_MODULES: Dict[tuple, dict] = {}


def namespace(source: str) -> dict:
    """Execute generated Triton helper source with the NumPy ``tl``; returns its functions by name."""
    key = (source,)
    ns = _MODULES.get(key)
    if ns is None:
        ns = {"triton": _Triton(), "tl": TL, "libdevice": LIBDEVICE}
        exec(compile(source, "<roundonce mirror>", "exec"), ns)
        _MODULES[key] = ns
    return ns


def module(names: Iterable[str], bounds: Dict[str, float] = None, functions: Iterable[str] = None) -> dict:
    """The mirror of ``roundonce.triton_source(names)`` (CUDA dialect). ``bounds`` replaces
    FAST_BOUND entries and ``functions`` FAST_FUNCTIONS while the source is generated (the opt in
    derived bounds and pairs, docs/ROUND_ONCE.md)."""
    from . import roundonce as R
    with R.fast_settings(bounds=bounds, functions=functions):
        src = R.triton_source(list(names))
    return namespace(src)


def call(ns: dict, fname: str, x, block: int = None):
    """Run one mirrored helper on float32 values x (any array like); floating point warnings off.

    Args:
        ns: a namespace from ``module``.
        fname: the helper's name, e.g. ``"_ro_exp_pair"``.
        x: float32 values.
        block: None runs the whole array as one block; an int runs a 1 D array in blocks of that
            many elements (the last one shorter), as a launch with that BLOCK does, so block level
            branches decide per block (see the module docstring).

    Returns:
        The helper's result: an array, or a tuple of arrays for a pair.
    """
    xa = _arr(np.ascontiguousarray(np.asarray(x, dtype=np.float32)))
    fn = ns[fname]          # a NumPy function: the generated source run by the tl shim, not a launch
    with np.errstate(all="ignore"):
        if block is None or xa.size <= block:
            return fn(xa)
        xa = _arr(xa.reshape(-1))
        parts = [fn(_arr(xa[i:i + block])) for i in range(0, xa.size, block)]
    if isinstance(parts[0], tuple):
        return tuple(_arr(np.concatenate([np.asarray(p[k]).reshape(-1) for p in parts]))
                     for k in range(len(parts[0])))
    return _arr(np.concatenate([np.asarray(p).reshape(-1) for p in parts]))


# ============================================================================ references and narrow formats

_REF: Dict[str, object] = {}


def reference(name: str):
    """numba evaluators of the float64 sequence on float32 inputs: ``run(x, v64, r32)`` fills v64
    with the unpatched float64 value (no EXCEPTIONS: a few float64 ulps from f(x)) and r32 with
    the round once float32 result (the numba helper of the 'cpu' kernel backend: EXCEPTIONS applied,
    rounded once)."""
    if name in _REF:
        return _REF[name]
    import math
    import numba
    from . import roundonce as R
    t = R._Trace("numba")
    x = t.emit("np.float64(np.float32(x))")
    y = R.evaluate(t, name, x, patched=False)
    src = ("@numba.njit(inline=\"always\", fastmath=False)\ndef _v64(x):\n" + "\n".join(t.lines)
           + f"\n    return {y.v}\n\n\n" + R._helper(name, "numba") + f'''

@numba.njit(fastmath=False)
def run(xs, o64, o32):
    for i in range(xs.shape[0]):
        o64[i] = _v64(xs[i])
        o32[i] = _ro_{name}(xs[i])
''')
    # IEEE division by zero (inf, NaN), not Python's ZeroDivisionError
    src = src.replace("fastmath=False)", "fastmath=False, error_model=\"numpy\")")
    ns = {"math": math, "np": np, "numba": numba}
    exec(compile(src, f"<roundonce reference {name}>", "exec"), ns)
    _REF[name] = ns["run"]
    return ns["run"]


def ref_values(name: str, x):
    """(unpatched float64 value, round once float32 result with every NaN 0x7FC00000) of x."""
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    o64 = np.empty(x.shape, np.float64)
    o32 = np.empty(x.shape, np.float32)
    reference(name)(x, o64, o32)
    o32 = np.where(np.isnan(o32), np.float32(np.nan), o32)
    o32.view(np.int32)[np.isnan(o32)] = 0x7FC00000
    return o64, o32


def narrow_bits(y32, fmt: str) -> np.ndarray:
    """float32 values rounded to nearest even to float16 or bfloat16, as int32 holding the bits."""
    y = np.ascontiguousarray(np.asarray(y32, dtype=np.float32))
    if fmt == "float16":
        with np.errstate(all="ignore"):
            return y.astype(np.float16).view(np.uint16).astype(np.int32)
    if fmt == "bfloat16":
        b = y.view(np.uint32).astype(np.int64)
        r = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
        nan = np.isnan(y)
        return np.where(nan, 0x7FC0, r & 0xFFFF).astype(np.int32)
    raise ValueError(f"[TS023] narrow output format {fmt!r}: float16 or bfloat16 only")


def narrow_certified(h, l, scale, bound: float, fmt: str):
    """The narrow output certificate (docs/ROUND_ONCE.md, "Narrow outputs"). For a pair (h, l) of
    the value f(x) 2^-scale with |h + l - f 2^-scale| <= bound |f 2^-scale|, the float32 result is
    stored as RN_n(RN32(f)) (n float16 or bfloat16). With v = (h + l) 2^scale, every f within the
    bound of v lies in [v - R, v + R] (R = (bound (1 + 2^-20) + 2^-50) |v| covers v / (1 - bound)
    and the float64 roundings here), so RN32(f) lies in [a, b] with a = RN32(v - R), b = RN32(v + R)
    (RN32 is monotone). RN_n is monotone too, so RN_n(RN32(f)) lies between RN_n(a) and RN_n(b):
    if those are equal it is that value, which is RN_n(h 2^scale) since h 2^scale = RN32(v) lies in
    [a, b] as well. Returns (certified, RN_n(h 2^scale) bits). Decision points are the narrow
    rounding midpoints shifted by half a float32 spacing, the overflow threshold and the subnormal
    and zero edges; the test needs no list of them."""
    h64 = np.ldexp(np.asarray(h, dtype=np.float32).astype(np.float64), np.asarray(scale).astype(np.int64))
    l64 = np.ldexp(np.asarray(l, dtype=np.float32).astype(np.float64), np.asarray(scale).astype(np.int64))
    with np.errstate(all="ignore"):
        v = h64 + l64
        r = np.abs(v) * (bound * (1.0 + 2.0 ** -20) + 2.0 ** -50)
        a = (v - r).astype(np.float32)          # RN32 of the ends: RN32(f) lies between them
        b = (v + r).astype(np.float32)
        y = h64.astype(np.float32)
    na, nb = narrow_bits(a, fmt), narrow_bits(b, fmt)
    return (na == nb) & np.isfinite(v), narrow_bits(y, fmt)
