"""The integer bits of a float, with every NaN as the canonical quiet NaN, for the CPU kernels.

The tiled, hoisted and flat forms of cpu_backend store a NaN result as 0x7FC00000 (float32) or
0x7FF8000000000000 (float64). They used to write it through the integer view of the output and
every other value through the float view, one store per element chosen by a branch; now every
element is one store through the integer view with these bits (cpu_backend._Gen.store, and
_Gen.emit_fused for kernels with several outputs): an integer select, which LLVM vectorizes and
never changes (it may change a NaN's sign and payload in a float select, not an integer one). The
bits are those of the branch: a value that is not a NaN is its own bits, -0.0 included.

Imported by the generated numba kernels only (it imports numba): the key of a kernel that calls
these carries a hash of this file (cpu_backend.BITS_VERSION).
"""

from __future__ import annotations

import math

from llvmlite import ir as _ll
from numba import types
from numba.extending import intrinsic, overload


def _bits(width: int, canon: int):
    def codegen(context, builder, signature, args):
        (v,) = args
        it = _ll.IntType(width)
        nan = builder.fcmp_unordered("uno", v, v)
        return builder.select(nan, _ll.Constant(it, canon), builder.bitcast(v, it))
    return codegen


@intrinsic
def f32bits(typingctx, x):
    """int32 bits of a float32 value, a NaN as 0x7FC00000."""
    if x != types.float32:
        return None
    return types.int32(types.float32), _bits(32, 0x7FC00000)


@intrinsic
def f64bits(typingctx, x):
    """int64 bits of a float64 value, a NaN as 0x7FF8000000000000."""
    if x != types.float64:
        return None
    return types.int64(types.float64), _bits(64, 0x7FF8000000000000)


# Division and square root without branches, for the generated kernels (cpu_backend emits them in
# place of the header's _div and _sqrt). The value and its bits are those of _div and _sqrt for
# every input, a NaN result included: the same IEEE operation in the same type (float32 operands
# divide in float32, any float64 operand makes it float64), widened exactly to the float64 those
# return, and a select where they take a branch. With the branches numba emitted control flow
# that LLVM did not vectorize (an AdamW update over 1M float32 values measured 1.74 ms against
# 0.45 ms on 2 threads); a select vectorizes.

_CANON64 = 0x7FF8000000000000   # math.nan, the NaN of _div's and _sqrt's branches


def _nan64(builder):
    return builder.bitcast(_ll.Constant(_ll.IntType(64), _CANON64), _ll.DoubleType())


def _fdiv_codegen(context, builder, signature, args):
    a, b = args
    ta, tb = signature.args
    if ta == types.float32 and tb == types.float32:
        q = builder.fdiv(a, b)
        zero = _ll.Constant(_ll.FloatType(), 0.0)
    else:
        a = builder.fpext(a, _ll.DoubleType()) if ta == types.float32 else a
        b = builder.fpext(b, _ll.DoubleType()) if tb == types.float32 else b
        q = builder.fdiv(a, b)
        zero = _ll.Constant(_ll.DoubleType(), 0.0)
    q = builder.fpext(q, _ll.DoubleType()) if q.type != _ll.DoubleType() else q
    # _div: b == 0 and (a is a NaN or a == 0) gives math.nan; every other case is a / b (a / +-0
    # of any other a is the infinity _div picks: the sign of a times the sign of b)
    bz = builder.fcmp_ordered("==", b, zero)
    az = builder.fcmp_unordered("==", a, zero)
    return builder.select(builder.and_(bz, az), _nan64(builder), q)


def _float(t):
    return t in (types.float32, types.float64)


@intrinsic
def _fdiv(typingctx, a, b):
    if not (_float(a) and _float(b)):
        return None
    return types.float64(a, b), _fdiv_codegen


def _fsqrt_codegen(context, builder, signature, args):
    (x,) = args
    t = x.type
    fn = builder.module.declare_intrinsic("llvm.sqrt", [t])
    s = builder.call(fn, [x])
    s = builder.fpext(s, _ll.DoubleType()) if t != _ll.DoubleType() else s
    # _sqrt: math.sqrt(x) if x >= 0 else math.nan (a NaN x included)
    ok = builder.fcmp_ordered(">=", x, _ll.Constant(t, 0.0))
    return builder.select(ok, s, _nan64(builder))


@intrinsic
def _fsqrt(typingctx, x):
    if not _float(x):
        return None
    return types.float64(x), _fsqrt_codegen


def div(a, b):
    """_div(a, b) of the generated kernels' header, without branches for float operands."""
    raise NotImplementedError("numba only")


def sqrt(x):
    """_sqrt(x) of the generated kernels' header, without branches for a float operand."""
    raise NotImplementedError("numba only")


@overload(div, inline="always")
def _div_ov(a, b):
    if _float(a) and _float(b):
        return lambda a, b: _fdiv(a, b)

    def impl(a, b):     # the header's _div, for other operand types
        if b != 0:
            return a / b
        if a != a or a == 0:
            return math.nan
        return math.inf if (a > 0) == (math.copysign(1.0, b) > 0) else -math.inf
    return impl


@overload(sqrt, inline="always")
def _sqrt_ov(x):
    if _float(x):
        return lambda x: _fsqrt(x)
    return lambda x: math.sqrt(x) if x >= 0 else math.nan


# Row sums of a float32 matrix with contiguous rows, ROWSUM_ROWS rows at a time: the sum over r of
# x[j, r] (sq False) or of float32(x[j, r] * x[j, r]) (sq True) into a float64 accumulator from
# 0.0, r in order, rounded to float32 and stored with the canonical NaN: the bits of the scalar
# form's ``acc += np.float32(b[j, r] * b[j, r])`` and its store (a gradient norm's sum of squares
# per row). Blocks of 8 x 8 values are transposed in registers, so each vector holds one r of 8
# rows and every lane is its own row's accumulator (no reassociation); two groups of 8 rows give
# two independent chains of adds.

ROWSUM_ROWS = 16


def _rowsum_codegen(sq):
    def codegen(context, builder, signature, args):
        pb, sr, R, po = args
        i32 = _ll.IntType(32)
        i64 = _ll.IntType(64)
        v8f = _ll.VectorType(_ll.FloatType(), 8)
        v8d = _ll.VectorType(_ll.DoubleType(), 8)
        v8i = _ll.VectorType(i32, 8)
        c64 = lambda v: _ll.Constant(i64, v)    # noqa: E731
        zero = _ll.Constant(v8d, [0.0] * 8)
        fn = builder.function
        pre = builder.block
        loop = fn.append_basic_block("rowsum_loop")
        done = fn.append_basic_block("rowsum_done")
        builder.cbranch(builder.icmp_signed(">", R, c64(0)), loop, done)
        builder.position_at_end(loop)
        r = builder.phi(i64)
        r.add_incoming(c64(0), pre)
        accs = []
        for g in range(2):
            ph = builder.phi(v8d)
            ph.add_incoming(zero, pre)
            accs.append(ph)
        news = []
        cols = []
        for g in range(2):
            base = builder.add(pb, builder.add(builder.mul(c64(8 * g), sr), builder.mul(r, c64(4))))
            rows = [builder.load(builder.inttoptr(builder.add(base, builder.mul(c64(u), sr)), v8f.as_pointer()),
                                 align=4) for u in range(8)]
            for b in (4, 2, 1):
                new = list(rows)
                for i in range(8):
                    if i & b:
                        continue
                    j = i + b
                    mi = [c if not c & b else 8 + c - b for c in range(8)]
                    mj = [c + b if not c & b else 8 + c for c in range(8)]
                    new[i] = builder.shuffle_vector(rows[i], rows[j], _ll.Constant(v8i, mi))
                    new[j] = builder.shuffle_vector(rows[i], rows[j], _ll.Constant(v8i, mj))
                rows = new
            cols.append(rows)       # cols[g][kk]: r + kk of rows 8 g .. 8 g + 7
        cur = list(accs)
        for kk in range(8):
            for g in range(2):
                x = cols[g][kk]
                if sq:
                    x = builder.fmul(x, x)
                cur[g] = builder.fadd(cur[g], builder.fpext(x, v8d))
        r1 = builder.add(r, c64(8))
        r.add_incoming(r1, loop)
        for g in range(2):
            accs[g].add_incoming(cur[g], loop)
        builder.cbranch(builder.icmp_signed("<", r1, R), loop, done)
        builder.position_at_end(done)
        canon = _ll.Constant(v8i, [0x7FC00000] * 8)
        fins = []
        for g in range(2):      # the phis first: they open the block
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(cur[g], loop)
            fins.append(fin)
        for g, fin in enumerate(fins):
            bits = builder.bitcast(builder.fptrunc(fin, v8f), v8i)
            bits = builder.select(builder.fcmp_unordered("uno", fin, fin), canon, bits)
            builder.store(bits, builder.inttoptr(builder.add(po, c64(32 * g)), v8i.as_pointer()), align=4)
        return context.get_dummy_value()
    return codegen


@intrinsic
def rowsum16(typingctx, pb, sr, R, po):
    """Sums of 16 float32 rows (row u at pb + u sr bytes, R values each, R a multiple of 8) as
    float32 bits at po (16 contiguous int32)."""
    return types.void(types.intp, types.intp, types.intp, types.intp), _rowsum_codegen(False)


@intrinsic
def rowsumsq16(typingctx, pb, sr, R, po):
    """rowsum16 of float32(x * x)."""
    return types.void(types.intp, types.intp, types.intp, types.intp), _rowsum_codegen(True)
