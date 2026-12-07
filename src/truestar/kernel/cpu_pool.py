"""Order keys of float32 values for the CPU max pooling form (cpu_backend._Gen.emit_pool).

The plain form of a max pool folds each window with the header's _max: a NaN wins, -0 < +0, and the
result is stored with a NaN as the canonical NaN. That result does not depend on the order of the
taps: it is a NaN when any tap is a NaN, else the largest tap, +0 when the largest taps are zeros
of both signs. The pool form takes the same result as an integer max over these keys:

* key(x) for a float32 x that is not a NaN is its bits, with the 31 low bits flipped when the sign
  bit is set, so the signed integer order of keys is the order of the values with -0 < +0
  (subnormals and infinities included);
* every NaN, of either sign and any payload, has the key 0x7FFFFFFF, above the key of +inf;
* value(k) maps a key back to its float32 value, the key of a NaN to the canonical NaN.

Integer max and these bit operations vectorize; LLVM may change a NaN's bits in a float select, not
in an integer one. Imported by the generated numba kernels (it imports numba): the key of a
kernel that calls these carries a hash of this file (cpu_backend.POOL_VERSION).
"""

from __future__ import annotations

from llvmlite import ir as _ll
from numba import types
from numba.extending import intrinsic

NAN_KEY = 0x7FFFFFFF
NEG_INF_KEY = -0x7F800001   # key(-inf): 0xFF800000 with its 31 low bits flipped, as an int32
MAG = 0x7FFFFFFF
INF_BITS = 0x7F800000
CANON = 0x7FC00000


def _flip(builder, b):
    i32 = _ll.IntType(32)
    s = builder.ashr(b, _ll.Constant(i32, 31))
    return builder.xor(b, builder.and_(s, _ll.Constant(i32, MAG)))


def _key_codegen(context, builder, signature, args):
    (x,) = args
    i32 = _ll.IntType(32)
    b = builder.bitcast(x, i32)
    a = builder.and_(b, _ll.Constant(i32, MAG))
    nan = builder.icmp_signed(">", a, _ll.Constant(i32, INF_BITS))
    return builder.select(nan, _ll.Constant(i32, NAN_KEY), _flip(builder, b))


def _value_codegen(context, builder, signature, args):
    (k,) = args
    i32 = _ll.IntType(32)
    nan = builder.icmp_signed(">", k, _ll.Constant(i32, INF_BITS))
    b = builder.select(nan, _ll.Constant(i32, CANON), _flip(builder, k))
    return builder.bitcast(b, _ll.FloatType())


@intrinsic
def key32(typingctx, x):
    """The int32 order key of a float32 value (NaN: NAN_KEY)."""
    if x != types.float32:
        return None
    return types.int32(types.float32), _key_codegen


@intrinsic
def value32(typingctx, k):
    """The float32 value of an int32 order key (a key above that of +inf: the canonical NaN)."""
    if k != types.int32:
        return None
    return types.float32(types.int32), _value_codegen


def key_of(bits: int) -> int:
    """key32 on the uint32 bits of a float32, in Python (tests)."""
    b = bits - (1 << 32) if bits & 0x80000000 else bits
    if (bits & MAG) > INF_BITS:
        return NAN_KEY
    return b ^ (MAG if b < 0 else 0)
