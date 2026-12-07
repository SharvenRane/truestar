"""IEEE 754 arithmetic done on integer arrays in JAX, so its bits never depend on a device's floats.

Why: the cross vendor mode (docs/CROSS_VENDOR.md: round once math, order free sums, exact tensor
core blocks) is a fixed sequence of IEEE float64 and float32 operations, and a TPU's own float
results are not that sequence (measured on a v5e 2026-11-29: a default float32 matmul keeps 11.2
bits, float32 exp, tanh and log are 62 to 3574 ulp off; whether its float64 and float32 add,
multiply and divide are IEEE was measured on the v5e 2026-12-01: float64 is not, float32
divide and square root are not, and subnormals are flushed; docs/TPU_BACKEND.md).
Integer arithmetic is exact on every device, so this module computes each IEEE operation from the bits: unpack sign, integer
significand and exponent, compute the exact result (or the exact result truncated with a sticky
bit), round once to nearest even (or to odd), pack. Any device that runs these integer steps gets
the bits an IEEE device gets.

Values are bit patterns held in uint64 arrays (float64 bits, or float32/float16/bfloat16 bits in
the low bits). Formats are `Fmt` records. JAX 64 bit types are switched on at import.

Coverage: add, subtract, multiply, divide, fused multiply add (float32), conversions between the
four formats, floor, comparisons, and the primitives `F64Ops` gives the round once algorithms of
`truestar.kernel.roundonce` (where, eq, ne, div, floor, abs, signbit, pow2, frexp1). Square root
is not implemented (no case of the cross vendor matrix needs it); `F64Ops.sqrt` raises.

Every operation is checked against NumPy's IEEE results on random bit patterns and on the edge
values (zeros, subnormals, infinities, NaN, ties) in tests/test_tpu_ieeeint.py.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

U64 = jnp.uint64
I64 = jnp.int64


class Fmt(NamedTuple):
    """An IEEE binary format: significand bits, smallest normal exponent, exponent and total width.

    Args:
        p: number of significand bits with the hidden bit included, an int (53 for float64).
        emin: smallest normal exponent, unbiased, an int (-1022 for float64).
        ebits: width of the exponent field in bits, an int.
        width: total width of the format in bits, an int.
    """
    p: int        # significand bits, hidden bit included
    emin: int     # smallest normal exponent (unbiased)
    ebits: int    # exponent field width
    width: int    # total bits

    @property
    def bias(self):
        """Exponent bias."""
        return (1 << (self.ebits - 1)) - 1

    @property
    def emask(self):
        """All ones exponent field (infinity and NaN)."""
        return (1 << self.ebits) - 1

    @property
    def lsb_min(self):
        """Exponent of the smallest subnormal step."""
        return self.emin - (self.p - 1)

    @property
    def qnan(self):
        """Bits of the quiet NaN this module returns."""
        return (self.emask << (self.p - 1)) | (1 << (self.p - 2))

    @property
    def inf(self):
        """Bits of +infinity."""
        return self.emask << (self.p - 1)


F64 = Fmt(53, -1022, 11, 64)
F32 = Fmt(24, -126, 8, 32)
F16 = Fmt(11, -14, 5, 16)
BF16 = Fmt(8, -126, 8, 16)
TF32 = Fmt(11, -126, 8, 32)    # float32 layout, 10 stored fraction bits (rounding target only)
FORMATS = {"float64": F64, "float32": F32, "float16": F16, "bfloat16": BF16}


def u64(v):
    """x as a uint64 array.

    Args:
        v: a scalar or array like value, converted with `jnp.asarray` to dtype uint64.
    Returns:
        A uint64 JAX array.
    """
    return jnp.asarray(v, dtype=U64)


def i64(v):
    """x as an int64 array.

    Args:
        v: a scalar or array like value, converted with `jnp.asarray` to dtype int64.
    Returns:
        An int64 JAX array.
    """
    return jnp.asarray(v, dtype=I64)


def _c(v):
    """A Python int as a uint64 constant (values above 2**63 included)."""
    return jnp.asarray(v & 0xFFFFFFFFFFFFFFFF, dtype=U64)


def bits_of(x: float, fmt: Fmt = F64) -> int:
    """Bit pattern of a Python float in fmt (exact values only for the narrow formats).

    Args:
        x: a Python float.
        fmt: the target format, a `Fmt`, default `F64`; only `F64` and `F32` are accepted.
    Returns:
        The bit pattern as a Python int.
    Raises:
        ValueError: when fmt is neither `F64` nor `F32`.
    """
    if fmt == F64:
        return struct.unpack("<Q", struct.pack("<d", x))[0]
    if fmt == F32:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    raise ValueError("[TS023] bits_of: float64 or float32")


# ---------------------------------------------------------------------------- integer helpers

def clz64(m):
    """Leading zeros of a uint64 (64 for zero), from two 32 bit counts (portable to devices whose
    64 bit integers are pairs of 32 bit words).

    Args:
        m: a uint64 array.
    Returns:
        An int64 array of leading zero counts, 0 to 64.
    """
    hi = (m >> _c(32)).astype(jnp.uint32)
    lo = (m & _c(0xFFFFFFFF)).astype(jnp.uint32)
    return jnp.where(hi != 0, lax.clz(hi).astype(I64), 32 + lax.clz(lo).astype(I64))


def bitlen(m):
    """Bit length of a uint64 (0 for zero).

    Args:
        m: a uint64 array.
    Returns:
        An int64 array of bit lengths, 0 to 64.
    """
    return 64 - clz64(m)


def shl(m, s):
    """m << s for 0 <= s, 0 when s >= 64 (shift counts are clamped so no device sees s >= 64).

    Args:
        m: a uint64 array.
        s: shift count, an int or an integer array (converted to int64), expected to be 0 or more.
    Returns:
        A uint64 array.
    """
    s = jnp.asarray(s, I64)
    return jnp.where(s >= 64, _c(0), m << jnp.clip(s, 0, 63).astype(U64))


def shr(m, s):
    """m >> s for 0 <= s, 0 when s >= 64 (clamped shift count).

    Args:
        m: a uint64 array.
        s: shift count, an int or an integer array (converted to int64), expected to be 0 or more.
    Returns:
        A uint64 array.
    """
    s = jnp.asarray(s, I64)
    return jnp.where(s >= 64, _c(0), m >> jnp.clip(s, 0, 63).astype(U64))


def low_mask(s):
    """(1 << s) - 1 for 0 <= s <= 64.

    Args:
        s: number of low bits to set, an int or an integer array (converted to int64).
    Returns:
        A uint64 array; all 64 bits set where s >= 64.
    """
    s = jnp.asarray(s, I64)
    return jnp.where(s >= 64, _c(0xFFFFFFFFFFFFFFFF), (_c(1) << jnp.clip(s, 0, 63).astype(U64)) - _c(1))


# ---------------------------------------------------------------------------- unpack and pack

class Parts(NamedTuple):
    """Unpacked IEEE value: sign, integer significand, exponent (value = m * 2**e) and class flags.

    Args:
        sign: uint64 array, 0 or 1.
        m: uint64 array, the integer significand (0 for zero, NaN and infinity).
        e: int64 array, the exponent with value = m * 2**e.
        nan: bool array, True where the value is a NaN.
        inf: bool array, True where the value is an infinity.
        zero: bool array, True where the value is a zero.
    """
    sign: object    # uint64 0 or 1
    m: object       # uint64 integer significand (0 for zero)
    e: object       # int64: value = m * 2**e
    nan: object
    inf: object
    zero: object


def unpack(b, fmt: Fmt) -> Parts:
    """Parts of the fmt bits b (NaN and infinity get significand 0 and a flag).

    Args:
        b: bit patterns of fmt values in the low bits, converted to a uint64 array.
        fmt: the format of b, a `Fmt`.
    Returns:
        A `Parts` record of arrays with the shape of b.
    """
    b = u64(b)
    f = fmt.p - 1
    sign = (b >> _c(fmt.width - 1)) & _c(1)
    ef = ((b >> _c(f)) & _c(fmt.emask)).astype(I64)
    frac = b & _c((1 << f) - 1)
    nan = (ef == fmt.emask) & (frac != 0)
    inf = (ef == fmt.emask) & (frac == 0)
    zero = (ef == 0) & (frac == 0)
    m = jnp.where(ef == 0, frac, frac | _c(1 << f))
    e = jnp.where(ef == 0, 1, ef) - fmt.bias - f
    m = jnp.where(nan | inf, _c(0), m)
    return Parts(sign, m, e, nan, inf, zero)


def pack(sign, m, e, sticky, fmt: Fmt, mode: str = "rne"):
    """Bits of (m + sticky) * 2**e rounded once to fmt; m < 2**63, `sticky` says that nonzero
    bits lie below m's last bit. mode 'rne' (nearest even) or 'rto' (round to odd: truncate, then
    set the last bit when inexact; exact for a later rounding to at most p - 2 bits). A zero m with
    no sticky gives a zero of the given sign.

    Args:
        sign: uint64 array, 0 or 1.
        m: integer significand, converted to a uint64 array, below 2**63.
        e: exponent, converted to an int64 array.
        sticky: bool array or bool, True where nonzero bits lie below m's last bit.
        fmt: the target format, a `Fmt`.
        mode: rounding mode, a str, 'rne' (default) or 'rto'; any other value rounds to odd.
    Returns:
        A uint64 array of fmt bit patterns; overflow saturates to infinity of the given sign.
    """
    m = u64(m)
    e = i64(e)
    sticky = jnp.asarray(sticky, bool)
    L = bitlen(m)
    lsb = jnp.maximum(e + L - fmt.p, fmt.lsb_min)
    r = lsb - e
    q_left = shl(m, jnp.clip(-r, 0, 63))
    rc = jnp.clip(r, 1, 63)
    q_right = shr(m, rc)
    rem = m & low_mask(rc)
    half = _c(1) << (rc - 1).astype(U64)
    far = r > 63                      # every bit below half an ulp
    q_right = jnp.where(far, _c(0), q_right)
    rem_nz = (rem != 0) | sticky
    if mode == "rne":
        up = (rem > half) | ((rem == half) & (sticky | ((q_right & _c(1)) == 1)))
        up = jnp.where(far, False, up)
        q = jnp.where(r <= 0, q_left, q_right + up.astype(U64))
    else:
        inexact = jnp.where(r <= 0, sticky, rem_nz | far & (m != 0))
        q = jnp.where(r <= 0, q_left, q_right) | inexact.astype(U64)
    body = ((lsb - fmt.lsb_min).astype(U64) << _c(fmt.p - 1)) + q
    body = jnp.where(body >= _c(fmt.inf), _c(fmt.inf), body)
    body = jnp.where((m == 0) & ~sticky, _c(0), body)
    return (sign << _c(fmt.width - 1)) | body


def special(fmt: Fmt, sign, nan, inf, zero, value):
    """value with NaN, signed infinity and signed zero results put in.

    Args:
        fmt: the format of value, a `Fmt`.
        sign: uint64 array, 0 or 1, the sign used for the infinity and zero results.
        nan: bool array, True where the result is fmt's quiet NaN (takes precedence).
        inf: bool array, True where the result is an infinity of the given sign.
        zero: bool array, True where the result is a zero of the given sign.
        value: uint64 array of fmt bit patterns used elsewhere.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    out = jnp.where(zero, sign << _c(fmt.width - 1), value)
    out = jnp.where(inf, (sign << _c(fmt.width - 1)) | _c(fmt.inf), out)
    return jnp.where(nan, _c(fmt.qnan), out)


def convert(b, src: Fmt, dst: Fmt):
    """Bits of src value b rounded to nearest even in dst (NaN becomes dst's quiet NaN).

    Args:
        b: bit patterns of src values in the low bits, converted to a uint64 array.
        src: the format of b, a `Fmt`.
        dst: the target format, a `Fmt`.
    Returns:
        A uint64 array of dst bit patterns.
    """
    a = unpack(b, src)
    return special(dst, a.sign, a.nan, a.inf, a.zero, pack(a.sign, a.m, a.e, False, dst))


# ---------------------------------------------------------------------------- core operations

def _norm(m, e, top=61):
    """(m shifted so its top bit is at `top`, adjusted e); zero stays zero."""
    s = top + 1 - bitlen(m)
    return shl(m, jnp.maximum(s, 0)), e - s


def add_parts(sa, ma, ea, sb, mb, eb, fmt: Fmt, mode="rne"):
    """Bits of sa*ma*2**ea + sb*mb*2**eb rounded once to fmt, for finite operands with at most
    53 significant bits each (a float64 significand, or a float32 product of 48 bits; zeros
    allowed): normalized to bit 61, they keep 8 or more zero low bits, which the sticky jam below
    needs. Exact sum with the smaller operand's lost bits jammed into a
    sticky bit: 8 or more guard bits remain, so the one rounding is correct.

    Args:
        sa: uint64 array, sign of the first operand, 0 or 1.
        ma: uint64 array, integer significand of the first operand (0 for zero).
        ea: int64 array, exponent of the first operand.
        sb: uint64 array, sign of the second operand, 0 or 1.
        mb: uint64 array, integer significand of the second operand (0 for zero).
        eb: int64 array, exponent of the second operand.
        fmt: the target format, a `Fmt`.
        mode: rounding mode passed to `pack`, a str, 'rne' (default) or 'rto'.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    za, zb = ma == 0, mb == 0
    na, ea2 = _norm(ma, ea)
    nb, eb2 = _norm(mb, eb)
    ea2 = jnp.where(za, -(1 << 40), ea2)
    eb2 = jnp.where(zb, -(1 << 40), eb2)
    a_big = (ea2 > eb2) | ((ea2 == eb2) & (na >= nb))
    nbig, ebig, sbig = jnp.where(a_big, na, nb), jnp.where(a_big, ea2, eb2), jnp.where(a_big, sa, sb)
    nsm, esm, ssm = jnp.where(a_big, nb, na), jnp.where(a_big, eb2, ea2), jnp.where(a_big, sb, sa)
    d = ebig - esm
    lost = (nsm & low_mask(jnp.clip(d, 0, 64))) != 0
    shifted = shr(nsm, d) | lost.astype(U64)
    same = sbig == ssm
    m = jnp.where(same, nbig + shifted, nbig - shifted)
    # an exact zero sum is +0, except the sum of two zeros of the same sign
    zsign = jnp.where(za & zb & (sa == sb), sa, _c(0))
    sign = jnp.where(m == 0, zsign, sbig)
    return pack(sign, m, ebig, False, fmt, mode)


def mul_parts(ma, ea, mb, eb):
    """(m, e, sticky) of ma*2**ea * mb*2**eb for ma, mb < 2**53: the 106 bit product cut to its
    top bits (m < 2**62) with the rest as a sticky bit. Subnormal significands are normalized
    first, so the cut never drops a bit the rounding needs.

    Args:
        ma: uint64 array, integer significand of the first operand, below 2**53.
        ea: int64 array, exponent of the first operand.
        mb: uint64 array, integer significand of the second operand, below 2**53.
        eb: int64 array, exponent of the second operand.
    Returns:
        A tuple (m, e, sticky): m a uint64 array, e an int64 array, sticky a bool array, in the
        form `pack` takes.
    """
    ma, ea = _norm(ma, ea, top=52)
    mb, eb = _norm(mb, eb, top=52)
    M32 = _c(0xFFFFFFFF)
    ah, al = ma >> _c(32), ma & M32
    bh, bl = mb >> _c(32), mb & M32
    lo = al * bl
    mid = ah * bl + al * bh
    hi = ah * bh
    low = lo + ((mid & M32) << _c(32))
    carry = (low < lo).astype(U64)
    high = hi + (mid >> _c(32)) + carry       # product = high * 2**64 + low, high < 2**42
    m = (high << _c(20)) | (low >> _c(44))
    sticky = (low & _c((1 << 44) - 1)) != 0
    return m, ea + eb + 44, sticky


def _nan_any(*ps):
    out = ps[0].nan
    for p in ps[1:]:
        out = out | p.nan
    return out


def add(a, b, fmt: Fmt = F64):
    """Bits of a + b rounded once to nearest even in fmt (IEEE special values included).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a, b and the result, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    pa, pb = unpack(a, fmt), unpack(b, fmt)
    v = add_parts(pa.sign, pa.m, pa.e, pb.sign, pb.m, pb.e, fmt)
    nan = _nan_any(pa, pb) | (pa.inf & pb.inf & (pa.sign != pb.sign))
    inf = pa.inf | pb.inf
    isign = jnp.where(pa.inf, pa.sign, pb.sign)
    out = jnp.where(inf, (isign << _c(fmt.width - 1)) | _c(fmt.inf), v)
    return jnp.where(nan, _c(fmt.qnan), out)


def neg(a, fmt: Fmt = F64):
    """Bits of -a (sign flip, NaN included).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    return u64(a) ^ _c(1 << (fmt.width - 1))


def sub(a, b, fmt: Fmt = F64):
    """Bits of a - b rounded once in fmt.

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a, b and the result, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    return add(a, neg(b, fmt), fmt)


def mul(a, b, fmt: Fmt = F64):
    """Bits of a * b rounded once to nearest even in fmt (subnormals kept, no flush).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a, b and the result, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    pa, pb = unpack(a, fmt), unpack(b, fmt)
    m, e, st = mul_parts(pa.m, pa.e, pb.m, pb.e)
    sign = pa.sign ^ pb.sign
    v = pack(sign, m, e, st, fmt)
    nan = _nan_any(pa, pb) | (pa.inf & pb.zero) | (pa.zero & pb.inf)
    return special(fmt, sign, nan, pa.inf | pb.inf, pa.zero | pb.zero, v)


def div(a, b, fmt: Fmt = F64):
    """Bits of a / b rounded once to nearest even in fmt (62 quotient bits plus a sticky bit).

    Args:
        a: bit patterns of fmt values (the dividend), converted to a uint64 array.
        b: bit patterns of fmt values (the divisor), converted to a uint64 array.
        fmt: the format of a, b and the result, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns.
    """
    pa, pb = unpack(a, fmt), unpack(b, fmt)
    na, ea = _norm(pa.m, pa.e, top=fmt.p - 1)
    nb, eb = _norm(pb.m, pb.e, top=fmt.p - 1)
    nb = jnp.where(nb == 0, _c(1), nb)

    def step(_, st):
        q, rem = st
        ge = rem >= nb
        q = (q << _c(1)) | ge.astype(U64)
        rem = jnp.where(ge, rem - nb, rem) << _c(1)
        return q, rem

    q, rem = lax.fori_loop(0, 62, step, (jnp.zeros_like(na), na))
    sign = pa.sign ^ pb.sign
    v = pack(sign, q, ea - eb - 61, rem != 0, fmt)
    nan = _nan_any(pa, pb) | (pa.inf & pb.inf) | (pa.zero & pb.zero)
    inf = (pa.inf | pb.zero) & ~nan
    zero = (pa.zero | pb.inf) & ~nan
    return special(fmt, sign, nan, inf, zero, v)


def fma32(a, b, c):
    """float32 fused multiply add a*b + c with one rounding (the float32 tl.dot of NVIDIA and
    RDNA is a chain of these). Operands are float32 bits.

    Args:
        a: float32 bit patterns of the first factor, converted to a uint64 array.
        b: float32 bit patterns of the second factor, converted to a uint64 array.
        c: float32 bit patterns of the addend, converted to a uint64 array.
    Returns:
        A uint64 array of float32 bit patterns.
    """
    pa, pb, pc = unpack(a, F32), unpack(b, F32), unpack(c, F32)
    m = pa.m * pb.m                                   # 48 bits: exact
    sp = pa.sign ^ pb.sign
    v = add_parts(sp, m, pa.e + pb.e, pc.sign, pc.m, pc.e, F32)
    # non finite operands: the float32 IEEE value of (a*b) + c, from the separate operations
    slow = add(mul(a, b, F32), c, F32)
    nonfin = pa.nan | pb.nan | pc.nan | pa.inf | pb.inf | pc.inf
    return jnp.where(nonfin, slow, v)


def cmp_key(b, fmt: Fmt = F64):
    """int64 key whose order is the order of the finite and infinite values (+0 and -0 equal).

    Args:
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of b, a `Fmt`, default `F64`.
    Returns:
        An int64 array; the key of a NaN is not meaningful (see `is_nan`).
    """
    b = u64(b)
    mag = (b & _c((1 << (fmt.width - 1)) - 1)).astype(I64)
    neg_ = ((b >> _c(fmt.width - 1)) & _c(1)) == 1
    return jnp.where(neg_, -mag, mag)


def is_nan(b, fmt: Fmt = F64):
    """True where the fmt bits are a NaN.

    Args:
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of b, a `Fmt`, default `F64`.
    Returns:
        A bool array.
    """
    b = u64(b)
    return (b & _c((1 << (fmt.width - 1)) - 1)) > _c(fmt.inf)


def lt(a, b, fmt: Fmt = F64):
    """a < b on fmt bits (False with a NaN).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a and b, a `Fmt`, default `F64`.
    Returns:
        A bool array.
    """
    return (cmp_key(a, fmt) < cmp_key(b, fmt)) & ~is_nan(a, fmt) & ~is_nan(b, fmt)


def le(a, b, fmt: Fmt = F64):
    """a <= b on fmt bits (False with a NaN).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a and b, a `Fmt`, default `F64`.
    Returns:
        A bool array.
    """
    return (cmp_key(a, fmt) <= cmp_key(b, fmt)) & ~is_nan(a, fmt) & ~is_nan(b, fmt)


def eq(a, b, fmt: Fmt = F64):
    """a == b on fmt bits (+0 equals -0, NaN equals nothing).

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a and b, a `Fmt`, default `F64`.
    Returns:
        A bool array.
    """
    return (cmp_key(a, fmt) == cmp_key(b, fmt)) & ~is_nan(a, fmt) & ~is_nan(b, fmt)


def maximum(a, b, fmt: Fmt = F32):
    """IEEE maximum of float bits with NaN propagation (the Triton and numba max of the cases);
    between +0 and -0 it keeps a.

    Args:
        a: bit patterns of fmt values, converted to a uint64 array.
        b: bit patterns of fmt values, converted to a uint64 array.
        fmt: the format of a and b, a `Fmt`, default `F32`.
    Returns:
        A uint64 array of fmt bit patterns; fmt's quiet NaN where either operand is a NaN.
    """
    out = jnp.where(lt(a, b, fmt), u64(b), u64(a))
    return jnp.where(is_nan(a, fmt) | is_nan(b, fmt), _c(fmt.qnan), out)


def floor64(a):
    """Bits of floor(a) for float64 bits a (signed zeros, infinities and NaN kept).

    Args:
        a: float64 bit patterns, converted to a uint64 array.
    Returns:
        A uint64 array of float64 bit patterns.
    """
    a = u64(a)
    ef = ((a >> _c(52)) & _c(0x7FF)).astype(I64)
    e = ef - 1023
    neg_ = (a >> _c(63)) == 1
    fbits = jnp.clip(52 - e, 0, 64)
    mask = low_mask(fbits)
    has = (a & mask) != 0
    t = a & ~mask
    big = e >= 52
    small = e < 0
    one = _c(bits_of(1.0))
    out = jnp.where(neg_ & has, sub(t, one), t)
    zero_or_m1 = jnp.where(neg_ & ((a << _c(1)) != 0), _c(bits_of(-1.0)), a & _c(1 << 63))
    out = jnp.where(small, zero_or_m1, out)
    return jnp.where(big, a, out)


def from_int(i, fmt: Fmt = F64):
    """Bits of the int64 i rounded once to fmt.

    Args:
        i: integers, converted to an int64 array.
        fmt: the target format, a `Fmt`, default `F64`.
    Returns:
        A uint64 array of fmt bit patterns, rounded to nearest even.
    """
    i = i64(i)
    s = (i < 0).astype(U64)
    m = jnp.abs(i).astype(U64)
    return pack(s, m, 0, False, fmt)


def to_int(a):
    """int64 of an integer valued float64 below 2**62 in magnitude.

    Args:
        a: float64 bit patterns of integer valued numbers, converted to a uint64 array.
    Returns:
        An int64 array.
    """
    p = unpack(a, F64)
    v = jnp.where(p.e >= 0, shl(p.m, jnp.clip(p.e, 0, 63)), shr(p.m, jnp.clip(-p.e, 0, 64))).astype(I64)
    return jnp.where(p.sign == 1, -v, v)


# ---------------------------------------------------------------------------- round once ops

class SF:
    """A float64 value array as bits, with the operators roundonce's algorithms use.

    Args:
        b: float64 bit patterns, converted to a uint64 array and kept as the attribute `b`.
    """

    __slots__ = ("b",)

    def __init__(self, b):
        self.b = u64(b)

    @staticmethod
    def of(x, like=None):
        """x as an SF value: SF as is, a Python number as its float64 bits (broadcast like `like`).

        Args:
            x: an `SF` value, or a Python float or int (converted to float before taking its bits).
            like: an `SF` value whose shape a Python number is broadcast to, or None (default) for a
                scalar.
        Returns:
            An `SF` value.
        Raises:
            TypeError: when x is of any other type.
        """
        if isinstance(x, SF):
            return x
        if isinstance(x, (float, int)):
            v = _c(bits_of(float(x)))
            return SF(v if like is None else jnp.broadcast_to(v, jnp.shape(like.b)))
        raise TypeError(f"[TS023] SF operand {type(x)}")

    def __add__(self, o): return SF(add(self.b, SF.of(o).b))
    def __radd__(self, o): return SF(add(SF.of(o).b, self.b))
    def __sub__(self, o): return SF(sub(self.b, SF.of(o).b))
    def __rsub__(self, o): return SF(sub(SF.of(o).b, self.b))
    def __mul__(self, o): return SF(mul(self.b, SF.of(o).b))
    def __rmul__(self, o): return SF(mul(SF.of(o).b, self.b))
    def __neg__(self): return SF(neg(self.b))
    def __lt__(self, o): return lt(self.b, SF.of(o).b)
    def __le__(self, o): return le(self.b, SF.of(o).b)
    def __gt__(self, o): return lt(SF.of(o).b, self.b)
    def __ge__(self, o): return le(SF.of(o).b, self.b)


class F64Ops:
    """The primitive set `truestar.kernel.roundonce` evaluates its float64 sequences with.

    Args:
        None: the constructor takes no arguments; the methods take `SF` values or Python numbers.
    """

    def where(self, c, a, b):
        """c ? a : b on SF values or Python floats (one of them an SF value).

        Args:
            c: a bool array, the condition.
            a: an `SF` value or a Python number, taken where c is True.
            b: an `SF` value or a Python number, taken where c is False.
        Returns:
            An `SF` value.
        Raises:
            TypeError: when neither a nor b is an `SF` value.
        """
        if not isinstance(a, SF) and not isinstance(b, SF):
            raise TypeError("internal: where of two constants")
        like = a if isinstance(a, SF) else b
        return SF(jnp.where(c, SF.of(a, like).b, SF.of(b, like).b))

    def eq(self, a, b):
        """a == b on fmt bits (+0 equals -0, NaN equals nothing).

        Args:
            a: an `SF` value or a Python number (taken as float64).
            b: an `SF` value or a Python number (taken as float64).
        Returns:
            A bool array.
        """
        return eq(SF.of(a).b, SF.of(b).b)

    def ne(self, a, b):
        """a != b (True with a NaN).

        Args:
            a: an `SF` value or a Python number (taken as float64).
            b: an `SF` value or a Python number (taken as float64).
        Returns:
            A bool array.
        """
        return ~self.eq(a, b)

    def div(self, a, b):
        """Bits of a / b rounded once to nearest even in fmt (62 quotient bits plus a sticky bit).

        Args:
            a: the dividend, an `SF` value or a Python number.
            b: the divisor, an `SF` value or a Python number; b must be an `SF` value when a is not.
        Returns:
            An `SF` value holding the float64 quotient.
        """
        like = a if isinstance(a, SF) else b
        return SF(div(SF.of(a, like).b, SF.of(b, like).b))

    def sqrt(self, a):
        """Not implemented: raises NotImplementedError.

        Args:
            a: the operand, unused.
        Raises:
            NotImplementedError: always.
        """
        raise NotImplementedError("ieeeint: square root is not implemented")

    def floor(self, a):
        """floor(a).

        Args:
            a: an `SF` value.
        Returns:
            An `SF` value, computed with `floor64`.
        """
        return SF(floor64(a.b))

    def abs(self, a):
        """|a| (sign bit cleared).

        Args:
            a: an `SF` value.
        Returns:
            An `SF` value.
        """
        return SF(a.b & _c((1 << 63) - 1))

    def signbit(self, a):
        """True where the sign bit is set.

        Args:
            a: an `SF` value.
        Returns:
            A bool array.
        """
        return (a.b >> _c(63)) == 1

    def pow2(self, k):
        """2**k for integer valued k in the normal float64 range, built from the bits.

        Args:
            k: an `SF` value holding integer valued float64 exponents, -1022 to 1023.
        Returns:
            An `SF` value.
        """
        return SF(((to_int(k.b) + 1023).astype(U64)) << _c(52))

    def frexp1(self, x):
        """(m, e) with x = m * 2**e and m in [1, 2), read from the bits (normal x).

        Args:
            x: an `SF` value holding normal float64 numbers.
        Returns:
            A tuple (m, e) of `SF` values: m has the sign bit cleared, e holds the exponent as a float64.
        """
        b = x.b
        e = ((b >> _c(52)) & _c(0x7FF)).astype(I64) - 1023
        m = (b & _c((1 << 52) - 1)) | _c(0x3FF0000000000000)
        return SF(m), SF(from_int(e))
