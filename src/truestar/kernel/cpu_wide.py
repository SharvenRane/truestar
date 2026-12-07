"""The product of the CPU contraction contract (docs/BACKENDS.md, "The CPU executor's own speed").

Two contracts (cpu_backend.acc_mode). The default, float32: a contraction's float32 accumulator
takes each product through fma32 below. Under TRUESTAR_CPU_ACC=float64 (the 0.3.0 contract, and
every other sum the CPU backend accumulates in float64 under either):

Every sum the CPU backend accumulates in float64 takes a top level product ``a * b`` as
``wide(a) * wide(b)``: a float32 operand is widened to float64 first, so the product of two
float32 values (24 bit significands, at most 48 bits) is exact and the only rounding is the add to
the float64 accumulator. A fused multiply add on the widened operands therefore gives the same
bits as the multiply then add, which is what lets the register tiles of kernel/cpu_shared.py use
one. Any other operand is left as it is: a float64 value is already wide, and an integer keeps
numba's integer arithmetic (an int64 is not rounded to float64 before the multiply).

PRODUCT_VERSION (kept in kernel/cpu_backend.py, which imports no numba) is in the cache key of every
numba kernel (kernel/compiler._key_text).
"""

from __future__ import annotations

import numpy as np
from llvmlite import ir as _ll
from numba import types as _nt
from numba.extending import intrinsic, overload

from .cpu_backend import PRODUCT_VERSION  # noqa: F401  (defined there: importing it needs no numba)


def wide(x):
    """float32 x as float64 (exact); any other value unchanged."""
    return np.float64(x) if isinstance(x, np.float32) else x


@overload(wide, inline="always")
def _wide_impl(x):
    if x == _nt.float32:
        return lambda x: np.float64(x)
    return lambda x: x


# The float32 contract (cpu_backend.acc_mode() "float32", PRODUCT_VERSION 2): a contraction's
# float32 accumulator takes each product through fma32, the llvm.fma.f32 intrinsic, one rounding
# per product to nearest even. numba compiles the kernels with fastmath off, so LLVM keeps the
# accumulator chain as written: it neither reassociates it nor contracts any other multiply and
# add into a fused one.

def _fma32_codegen(context, builder, signature, args):
    m, ft = builder.module, _ll.FloatType()
    f = m.globals.get("llvm.fma.f32")
    if f is None:
        f = _ll.Function(m, _ll.FunctionType(ft, [ft, ft, ft]), "llvm.fma.f32")
    return builder.call(f, list(args))


@intrinsic
def fma32(typingctx, a, b, c):
    """a * b + c with one float32 rounding; all three float32."""
    if not (a == _nt.float32 and b == _nt.float32 and c == _nt.float32):
        return None
    return _nt.float32(_nt.float32, _nt.float32, _nt.float32), _fma32_codegen
