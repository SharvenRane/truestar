"""Shared CPU contraction kernels, compiled once per dtype and layout signature (numba caches them
on disk) and called from the generated kernels of cpu_backend.py.

A generated kernel whose sums are a plain product of two loads (a matmul, a linear layer, the
scores of attention, a convolution window) passes strided views of its buffers to these functions
instead of spelling the loop nest out, so numba compiles one small epilogue per kernel instead of a
large tiled loop nest: the cold compile of a model stays near the plain loop nests' while the tiled
speed is kept.

Every element is the plain loop nest's: its float64 accumulator starts at 0.0, takes the products
in the reduction order (a convolution's nested sums, channel, then kernel row, then kernel column,
each level its own accumulator added once its loop ends), and each product is the generated
summand's: float32 operands widened to float64 first (kernel/cpu_wide.py), so a product of two
float32 loads is exact and a fused multiply add gives its bits; a padded window load is a float64
value. Results are float64 accumulators; the generated epilogue rounds and stores them.

float64 operands (a program compiled in float64) take the same register tiles with eight float64
lanes per vector: each product is the float64 multiply rounded, then added to the accumulator by
a separate add (never a fused multiply add, which would skip that rounding), the operations and
order of the loop nest's ``acc += x * y``, so the bits are the loop nest's.

Layouts: ``contract(A, B, C, q0, nr)`` with A [R0, R1, R2, K], B [R0, R1, R2, K, N] (any strides,
zero for an axis a load does not index) and C [nr, N]: rows q0 .. q0 + nr of the flattened rows;
``contract32`` the same with float32 results in C, stored as a generated epilogue stores them
(rounded to nearest, NaN as the canonical quiet NaN). B with contiguous columns, N a multiple of
VEC_COLS (``direct_b``), is packed into float64 column panels and the rows of A are widened once, so
the register tiles take float64 loads (_tilew_ir): the same values, products and order. ``conv_pad`` and ``conv_plain`` with
x [N, Ci, H, W], w [O, Ci, KH, KW], C [N, O, OH, OW] and the window arithmetic
``h = oh * sh + kh * dh - ph``.
"""

from __future__ import annotations

import sys

import numba
import numpy as np
from llvmlite import ir as _lir
from numba import types as _nt
from numba.extending import intrinsic, overload
from numba.np.ufunc.parallel import _iget_num_threads

from .cpu_bits import f32bits as _f32bits, f64bits as _f64bits
from .cpu_wide import fma32 as _fma32, wide as _wide


def narrow_registers() -> bool:
    """Whether the code numba emits has 512 bytes of vector registers rather than 2 KiB: x86 without
    AVX-512 (16 registers of 32 bytes: AVX2, as the AMD EPYC 7R13 of the S7 bench host) and arm64
    (32 of 16 bytes). The wide float32 tiles keep up to 24 accumulators of 16 float32 (cpu_mm32's MR
    rows by two panels, MV_ROWS rows by four; the conv tiles' 8 pixels by 2 blocks): 24 of the 32
    zmm registers of AVX-512, but 48 ymm registers on AVX2, which LLVM spills to the stack and
    reloads on every step of the sum. Read from numba's own target features (NUMBA_CPU_NAME /
    NUMBA_CPU_FEATURES included), so it matches the code it compiles. TRUESTAR_MM32_NARROW=1 or 0
    forces it (tests compare both forms on one machine)."""
    import os
    import platform
    v = os.environ.get("TRUESTAR_MM32_NARROW", "").strip()
    if v in ("0", "1"):
        return v == "1"
    if platform.machine().lower() not in ("x86_64", "amd64", "x86", "i686"):
        return True
    try:
        from numba.core.registry import cpu_target
        feats = cpu_target.target_context.codegen()._tm_features.split(",")
    except Exception:   # noqa: BLE001  (a numba without that attribute: the host's own features)
        try:
            import llvmlite.binding as _b
            return not _b.get_host_cpu_features().get("avx512f", False)
        except Exception:   # noqa: BLE001
            return False
    return "+avx512f" not in feats


TILE_ROWS = 4
TILE_COLS = 128
UNROLL = 8
MV_COLS = 32    # columns per task of contract's scalar form (MV_GROUPS groups of 8, _mv_ir)
VEC_COLS = 32   # columns per register tile of the float32 products (_tile_ir)
LOCAL_PANELS = 8   # column panels from which contract packs each panel inside its own task
AW_MAX = 1 << 19   # most values of A that contract widens once for all its tiles (4 MiB of float64)


def _tile_ir(builder, pa, sak, pb, sbk, pc, scr, K, rows, ncols, f64ops=False, pre=False, pf=None, ct=False):
    """A register tile of ``rows`` rows by ``ncols`` columns (a multiple of 16) in LLVM vector IR:
    for k = 0 .. K - 1 in order, every accumulator becomes ``acc + float64(a[r, k]) * float64(b[k, j])``
    (kernel/cpu_wide.py: the product of two widened float32 values is exact, so one fused multiply
    add rounds once exactly as the loop nest's multiply then add does): the operations of the plain
    loop nest, element by element (each vector lane is one element, nothing reordered). The accumulators
    stay in registers for the whole loop; the loop nests read and wrote them through memory on
    every step. Addresses are integers: row r's element k at pa[r] + 4 k sak, row k of b at
    pb + 4 k sbk (columns contiguous), row r of the float64 result at pc + 8 r scr. The result is
    stored, not added.

    f64ops: float64 operands (addresses step by 8 bytes, loads are float64 already) and each
    accumulator becomes ``acc + (a[r, k] * b[k, j])`` as a float64 multiply then a separate add,
    the two roundings of the loop nest's ``acc += x * y``.

    pre: float32 operands already widened to float64 in memory (exact), so the loads are the
    float64 ones of f64ops while each step stays the one fused multiply add of the float32 form:
    the same bits as that form, without a widening per load in the loop.

    pf: (pn, psw, pez), a prefetch per step of the next weight block to be widened (see below).

    ct: the result stored transposed, element [r, j] at pc + 8 (j scr + r) (_store_t)."""
    assert not (pre and f64ops)
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v16f = _lir.VectorType(f32, 16)
    v8d = _lir.VectorType(f64, 8)
    nv = ncols // 16
    ld64 = f64ops or pre        # float64 loads
    esz = _lir.Constant(i64, 8 if ld64 else 4)
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("tile_loop")
    done = fn.append_basic_block("tile_done")
    zero = _lir.Constant(v8d, [0.0] * 8)
    builder.cbranch(builder.icmp_signed(">", K, _lir.Constant(i64, 0)), loop, done)
    builder.position_at_end(loop)
    k = builder.phi(i64)
    k.add_incoming(_lir.Constant(i64, 0), pre)
    accs = []
    for r in range(rows):
        row = []
        for j in range(2 * nv):
            ph = builder.phi(v8d)
            ph.add_incoming(zero, pre)
            row.append(ph)
        accs.append(row)
    boff = builder.mul(k, sbk)
    lo = _lir.Constant(_lir.VectorType(i32, 8), list(range(8)))
    hi = _lir.Constant(_lir.VectorType(i32, 8), list(range(8, 16)))
    und = _lir.Constant(v16f, _lir.Undefined)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    fma = None if f64ops else _fma_fn(builder, v8d, 8)
    bw = []                 # row k of b widened once, shared by every row of the tile
    for v in range(nv):
        if ld64:
            for h in range(2):
                ad = builder.add(pb, builder.mul(builder.add(boff, _lir.Constant(i64, 16 * v + 8 * h)), esz))
                bw.append(builder.load(builder.inttoptr(ad, v8d.as_pointer()), align=8))
            continue
        ad = builder.add(pb, builder.mul(builder.add(boff, _lir.Constant(i64, 16 * v)), esz))
        b16 = builder.load(builder.inttoptr(ad, v16f.as_pointer()), align=4)
        bw.append(builder.fpext(builder.shuffle_vector(b16, und, lo), v8d))
        bw.append(builder.fpext(builder.shuffle_vector(b16, und, hi), v8d))
    aoff = builder.mul(builder.mul(k, sak), esz)
    news = []
    for r in range(rows):
        ad = builder.inttoptr(builder.add(pa[r], aoff), (f64 if ld64 else f32).as_pointer())
        x = builder.load(ad, align=8) if ld64 else builder.fpext(builder.load(ad, align=4), f64)
        xs = builder.shuffle_vector(builder.insert_element(und8d, x, _lir.Constant(i32, 0)), und8d, splat)
        if f64ops:      # the product rounded, then the add: no fast math flags, so no contraction
            news.append([builder.fadd(accs[r][j], builder.fmul(xs, bw[j])) for j in range(2 * nv)])
        else:
            news.append([builder.call(fma, [xs, bw[j], accs[r][j]]) for j in range(2 * nv)])
    if pf is not None:
        # a hint only (no value depends on it): step k asks for row k & 7 of the rows at pn
        # (row stride psw bytes) at byte (k & ~7) * pez, so K steps reach every line of eight
        # rows of K elements of pez bytes; a prefetch never faults
        pn, psw, pez = pf
        po = builder.add(builder.mul(builder.and_(k, _lir.Constant(i64, 7)), psw),
                         builder.mul(builder.and_(k, _lir.Constant(i64, -8)), _lir.Constant(i64, pez)))
        i8p = _lir.IntType(8).as_pointer()
        pfn = builder.module.globals.get("llvm.prefetch.p0")
        if pfn is None:
            pfn = _lir.Function(builder.module, _lir.FunctionType(_lir.VoidType(), [i8p, i32, i32, i32]),
                                "llvm.prefetch.p0")
        builder.call(pfn, [builder.inttoptr(builder.add(pn, po), i8p), _lir.Constant(i32, 0),
                           _lir.Constant(i32, 2), _lir.Constant(i32, 1)])
    k1 = builder.add(k, _lir.Constant(i64, 1))
    k.add_incoming(k1, loop)
    for r in range(rows):
        for j in range(2 * nv):
            accs[r][j].add_incoming(news[r][j], loop)
    builder.cbranch(builder.icmp_signed("<", k1, K), loop, done)
    builder.position_at_end(done)
    fins = []
    for r in range(rows):
        row = []
        for j in range(2 * nv):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(news[r][j], loop)
            row.append(fin)
        fins.append(row)
    if ct:
        _store_t(builder, fins, pc, scr)
        return
    for r in range(rows):
        base = builder.add(pc, builder.mul(builder.mul(_lir.Constant(i64, r), scr), _lir.Constant(i64, 8)))
        for j in range(2 * nv):
            ad = builder.add(base, _lir.Constant(i64, 64 * j))
            builder.store(fins[r][j], builder.inttoptr(ad, v8d.as_pointer()), align=8)


def _store_t(builder, fins, pc, scr):
    """The tile's results stored transposed: fins[r][j] holds the elements [r, 8 j .. 8 j + 7], and
    element [r, u] goes to pc + 8 (u scr + r) (r < 8). Each group of 8 vectors (rows past len(fins)
    undefined) is transposed in registers by the three shuffle rounds of _tr8_ir, and each column
    u is one masked store of its len(fins) values: the same float64 values, moved, not computed."""
    i1 = _lir.IntType(1)
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    v8d = _lir.VectorType(_lir.DoubleType(), 8)
    rows = len(fins)
    assert rows <= 8
    und = _lir.Constant(v8d, _lir.Undefined)
    mask = _lir.Constant(_lir.VectorType(i1, 8), [1 if c < rows else 0 for c in range(8)])
    name = "llvm.masked.store.v8f64.p0"
    fst = builder.module.globals.get(name)
    if fst is None:
        fst = _lir.Function(builder.module, _lir.FunctionType(_lir.VoidType(), [v8d, v8d.as_pointer(), i32,
                                                                               mask.type]), name)
    for j in range(len(fins[0])):
        vs = [fins[r][j] for r in range(rows)] + [und] * (8 - rows)
        for b in (4, 2, 1):
            new = list(vs)
            for i in range(8):
                if i & b:
                    continue
                mi = [c if not c & b else 8 + c - b for c in range(8)]
                mj = [c + b if not c & b else 8 + c for c in range(8)]
                new[i] = builder.shuffle_vector(vs[i], vs[i + b], _lir.Constant(_lir.VectorType(i32, 8), mi))
                new[i + b] = builder.shuffle_vector(vs[i], vs[i + b], _lir.Constant(_lir.VectorType(i32, 8), mj))
            vs = new
        for l in range(8):
            u = _lir.Constant(i64, 8 * j + l)
            ad = builder.add(pc, builder.mul(builder.mul(u, scr), _lir.Constant(i64, 8)))
            builder.call(fst, [vs[l], builder.inttoptr(ad, v8d.as_pointer()), _lir.Constant(i32, 8), mask])


@intrinsic
def _tile4(typingctx, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp,
                   _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tile_ir(builder, list(args[:4]), args[4], args[5], args[6], args[7], args[8], args[9], 4, VEC_COLS)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile1(typingctx, a0, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tile_ir(builder, [args[0]], args[1], args[2], args[3], args[4], args[5], args[6], 1, VEC_COLS)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile4d(typingctx, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp,
                   _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tile_ir(builder, list(args[:4]), args[4], args[5], args[6], args[7], args[8], args[9], 4, VEC_COLS,
                 f64ops=True)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile1d(typingctx, a0, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tile_ir(builder, [args[0]], args[1], args[2], args[3], args[4], args[5], args[6], 1, VEC_COLS,
                 f64ops=True)
        return context.get_dummy_value()
    return sig, codegen


WIDE_ROWS = 6   # weight rows per register tile of the swapped roles over widened copies (_tile_ir pre)


def _tilew_codegen(f64ops, ct=False):
    def codegen(context, builder, signature, args):
        # args: pw (the [WIDE_ROWS, K] float64 weight block), pb (a [K, VEC_COLS] float64 block
        # of A's rows as columns), pc (the [WIDE_ROWS, VEC_COLS] float64 result), K, then pn and
        # sw: the source rows of the next weight block and their stride in bytes, prefetched.
        # ct: one more argument, scr, and pc is C's element [row, column] of the tile's first row of
        # A and first weight row: each result goes to its place in C (row stride scr elements)
        i64 = _lir.IntType(64)
        if ct:
            pw, pb, pc, K, pn, sw, scr = args
        else:
            pw, pb, pc, K, pn, sw = args
            scr = _lir.Constant(i64, VEC_COLS)
        rs = builder.mul(K, _lir.Constant(i64, 8))
        pa = [builder.add(pw, builder.mul(rs, _lir.Constant(i64, r))) for r in range(WIDE_ROWS)]
        _tile_ir(builder, pa, _lir.Constant(i64, 1), pb, _lir.Constant(i64, VEC_COLS), pc,
                 scr, K, WIDE_ROWS, VEC_COLS, f64ops=f64ops, pre=not f64ops,
                 pf=(pn, sw, 8 if f64ops else 4), ct=ct)
        return context.get_dummy_value()
    return codegen


_TW_SIG = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)
_TWC_SIG = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)


@intrinsic
def _tilewc(typingctx, pw, pb, pc, K, pn, sw, scr):
    return _TWC_SIG, _tilew_codegen(False, ct=True)


@intrinsic
def _tilewcd(typingctx, pw, pb, pc, K, pn, sw, scr):
    return _TWC_SIG, _tilew_codegen(True, ct=True)


def _twc(A, pw, pb, pc, K, pn, sw, scr):
    """_tw storing each result in its place in C (row stride scr elements) instead of a
    [WIDE_ROWS, VEC_COLS] block: the tile is full (WIDE_ROWS weight rows, VEC_COLS rows of A)."""
    _tilewc(pw, pb, pc, K, pn, sw, scr)


@overload(_twc)
def _twc_impl(A, pw, pb, pc, K, pn, sw, scr):
    if A.dtype == _nt.float64:
        return lambda A, pw, pb, pc, K, pn, sw, scr: _tilewcd(pw, pb, pc, K, pn, sw, scr)
    return lambda A, pw, pb, pc, K, pn, sw, scr: _tilewc(pw, pb, pc, K, pn, sw, scr)


@intrinsic
def _tilew(typingctx, pw, pb, pc, K, pn, sw):
    return _TW_SIG, _tilew_codegen(False)


@intrinsic
def _tilewd(typingctx, pw, pb, pc, K, pn, sw):
    return _TW_SIG, _tilew_codegen(True)


def _tr8_ir(builder, src, ssr, dst, sdr):
    """An 8 x 8 block of float32 values transposed and widened (exact) in registers: row u of the
    block is 8 values at src + u ssr bytes (k contiguous), and column kk is stored as 8 float64
    values at dst + kk sdr bytes. The same three shuffle rounds as _mv_ir."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    v8f = _lir.VectorType(_lir.FloatType(), 8)
    v8d = _lir.VectorType(_lir.DoubleType(), 8)
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    rows = [builder.load(builder.inttoptr(builder.add(src, builder.mul(c0(u), ssr)), v8f.as_pointer()), align=4)
            for u in range(8)]
    for b in (4, 2, 1):
        new = list(rows)
        for i in range(8):
            if i & b:
                continue
            j = i + b
            mi = [c if not c & b else 8 + c - b for c in range(8)]
            mj = [c + b if not c & b else 8 + c for c in range(8)]
            new[i] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mi))
            new[j] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mj))
        rows = new
    for kk in range(8):
        ad = builder.add(dst, builder.mul(c0(kk), sdr))
        builder.store(builder.fpext(rows[kk], v8d), builder.inttoptr(ad, v8d.as_pointer()), align=8)


@intrinsic
def _tr8(typingctx, src, ssr, dst, sdr):
    def codegen(context, builder, signature, args):
        _tr8_ir(builder, *args)
        return context.get_dummy_value()
    return _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp), codegen


NARROW_N = 16      # most columns of contract's narrow form (narrow_b): one register tile wide
NARROW_ROWS = 8    # rows of A per register tile of the narrow form
NARROW_GROUP = 4   # register tiles per task of the narrow form (one copy of the weight per task)


def _tilen_codegen(f64ops):
    def codegen(context, builder, signature, args):
        # args: pa (NARROW_ROWS float64 rows of A, row r at pa + r rs bytes, k contiguous), pb
        # (the [K, NARROW_N] float64 copy of the weight, its rows as columns), pc (the
        # [NARROW_ROWS, NARROW_N] float64 result), K, rs
        i64 = _lir.IntType(64)
        pa, pb, pc, K, rs = args
        rows = [builder.add(pa, builder.mul(rs, _lir.Constant(i64, r))) for r in range(NARROW_ROWS)]
        _tile_ir(builder, rows, _lir.Constant(i64, 1), pb, _lir.Constant(i64, NARROW_N), pc,
                 _lir.Constant(i64, NARROW_N), K, NARROW_ROWS, NARROW_N, f64ops=f64ops, pre=not f64ops)
        return context.get_dummy_value()
    return codegen


_TN_SIG = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)


@intrinsic
def _tilen(typingctx, pa, pb, pc, K, rs):
    return _TN_SIG, _tilen_codegen(False)


@intrinsic
def _tilend(typingctx, pa, pb, pc, K, rs):
    return _TN_SIG, _tilen_codegen(True)


def _tn(A, pa, pb, pc, K, rs):
    """_tilen for float32 sources (widened copies, fused: exact products), _tilend for float64
    (the multiply then the add), from A's dtype."""
    _tilen(pa, pb, pc, K, rs)


@overload(_tn)
def _tn_impl(A, pa, pb, pc, K, rs):
    if A.dtype == _nt.float64:
        return lambda A, pa, pb, pc, K, rs: _tilend(pa, pb, pc, K, rs)
    return lambda A, pa, pb, pc, K, rs: _tilen(pa, pb, pc, K, rs)


def _widen_ir(builder, src, dst, n, f64src):
    """dst[i] = float64(src[i]) for i in 0 .. n - 1 (n a multiple of 8, src float32, or float64
    copied as it is when f64src), eight elements per step: a widening is exact."""
    i64 = _lir.IntType(64)
    f64 = _lir.DoubleType()
    vs = _lir.VectorType(f64 if f64src else _lir.FloatType(), 8)
    v8d = _lir.VectorType(f64, 8)
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("widen_loop")
    done = fn.append_basic_block("widen_done")
    builder.cbranch(builder.icmp_signed(">", n, _lir.Constant(i64, 0)), loop, done)
    builder.position_at_end(loop)
    i = builder.phi(i64)
    i.add_incoming(_lir.Constant(i64, 0), pre)
    x = builder.load(builder.inttoptr(builder.add(src, builder.mul(i, _lir.Constant(i64, 8 if f64src else 4))),
                                      vs.as_pointer()), align=8 if f64src else 4)
    if not f64src:
        x = builder.fpext(x, v8d)
    builder.store(x, builder.inttoptr(builder.add(dst, builder.mul(i, _lir.Constant(i64, 8))), v8d.as_pointer()),
                  align=8)
    i1 = builder.add(i, _lir.Constant(i64, 8))
    i.add_incoming(i1, loop)
    builder.cbranch(builder.icmp_signed("<", i1, n), loop, done)
    builder.position_at_end(done)


@intrinsic
def _widen(typingctx, src, dst, n):
    def codegen(context, builder, signature, args):
        _widen_ir(builder, args[0], args[1], args[2], False)
        return context.get_dummy_value()
    return _nt.void(_nt.intp, _nt.intp, _nt.intp), codegen


@intrinsic
def _widend(typingctx, src, dst, n):
    def codegen(context, builder, signature, args):
        _widen_ir(builder, args[0], args[1], args[2], True)
        return context.get_dummy_value()
    return _nt.void(_nt.intp, _nt.intp, _nt.intp), codegen


def _wd(A, src, dst, n):
    """_widen for float32 sources, _widend (a copy) for float64, from A's dtype."""
    _widen(src, dst, n)


@overload(_wd)
def _wd_impl(A, src, dst, n):
    if A.dtype == _nt.float64:
        return lambda A, src, dst, n: _widend(src, dst, n)
    return lambda A, src, dst, n: _widen(src, dst, n)


def _tw(A, pw, pb, pc, K, pn, sw):
    """_tilew for float32 sources (widened copies, fused: exact products), _tilewd for float64
    (the multiply then the add), chosen from A's dtype when numba types it."""
    _tilew(pw, pb, pc, K, pn, sw)


@overload(_tw)
def _tw_impl(A, pw, pb, pc, K, pn, sw):
    if A.dtype == _nt.float64:
        return lambda A, pw, pb, pc, K, pn, sw: _tilewd(pw, pb, pc, K, pn, sw)
    return lambda A, pw, pb, pc, K, pn, sw: _tilew(pw, pb, pc, K, pn, sw)


def _tilew_ir(builder, pa, sak, pb, sbk, pc, scr, K, rows, ncols, out32=False):
    """_tile_ir over pre-widened float32 operands: a and b are float64 copies of float32 values
    (exact), so each product is exact and one fused multiply add rounds once, the bits of _tile_ir's
    (and of the loop nest's ``acc += x * y``). Loads need no conversion: a row's element is a
    broadcast from memory and a row of b is ncols / 8 vector loads, which left the fused multiply
    adds most of the two vector ports (_tile_ir converts 4 + 4 values per k step). Addresses as in
    _tile_ir with 8 byte elements: a[r, k] at pa[r] + 8 k sak, row k of b at pb + 8 k sbk.

    out32: the result is stored as float32 (row r at pc + 4 r scr), each accumulator rounded to
    nearest as a generated epilogue's float32 store rounds it, and a NaN stored as the canonical
    quiet NaN 0x7FC00000, as the epilogue's NaN store writes it (cpu_backend.store)."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    nv = ncols // 8
    esz = _lir.Constant(i64, 8)
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("tilew_loop")
    done = fn.append_basic_block("tilew_done")
    zero = _lir.Constant(v8d, [0.0] * 8)
    builder.cbranch(builder.icmp_signed(">", K, _lir.Constant(i64, 0)), loop, done)
    builder.position_at_end(loop)
    k = builder.phi(i64)
    k.add_incoming(_lir.Constant(i64, 0), pre)
    accs = []
    for r in range(rows):
        row = []
        for j in range(nv):
            ph = builder.phi(v8d)
            ph.add_incoming(zero, pre)
            row.append(ph)
        accs.append(row)
    boff = builder.mul(k, sbk)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    fma = _fma_fn(builder, v8d, 8)
    bw = []
    for v in range(nv):
        ad = builder.add(pb, builder.mul(builder.add(boff, _lir.Constant(i64, 8 * v)), esz))
        bw.append(builder.load(builder.inttoptr(ad, v8d.as_pointer()), align=8))
    aoff = builder.mul(builder.mul(k, sak), esz)
    news = []
    for r in range(rows):
        x = builder.load(builder.inttoptr(builder.add(pa[r], aoff), f64.as_pointer()), align=8)
        xs = builder.shuffle_vector(builder.insert_element(und8d, x, _lir.Constant(i32, 0)), und8d, splat)
        news.append([builder.call(fma, [xs, bw[j], accs[r][j]]) for j in range(nv)])
    k1 = builder.add(k, _lir.Constant(i64, 1))
    k.add_incoming(k1, loop)
    for r in range(rows):
        for j in range(nv):
            accs[r][j].add_incoming(news[r][j], loop)
    builder.cbranch(builder.icmp_signed("<", k1, K), loop, done)
    builder.position_at_end(done)
    fins = []
    for r in range(rows):
        for j in range(nv):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(news[r][j], loop)
            fins.append(fin)
    if out32:
        v8f = _lir.VectorType(_lir.FloatType(), 8)
        v8i = _lir.VectorType(i32, 8)
        canon = _lir.Constant(v8i, [0x7FC00000] * 8)
        for r in range(rows):
            base = builder.add(pc, builder.mul(builder.mul(_lir.Constant(i64, r), scr), _lir.Constant(i64, 4)))
            for j in range(nv):
                fin = fins[r * nv + j]
                bits = builder.bitcast(builder.fptrunc(fin, v8f), v8i)
                bits = builder.select(builder.fcmp_unordered("uno", fin, fin), canon, bits)
                ad = builder.add(base, _lir.Constant(i64, 32 * j))
                builder.store(bits, builder.inttoptr(ad, v8i.as_pointer()), align=4)
        return
    for r in range(rows):
        base = builder.add(pc, builder.mul(builder.mul(_lir.Constant(i64, r), scr), _lir.Constant(i64, 8)))
        for j in range(nv):
            ad = builder.add(base, _lir.Constant(i64, 64 * j))
            builder.store(fins[r * nv + j], builder.inttoptr(ad, v8d.as_pointer()), align=8)


@intrinsic
def _tile4w(typingctx, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp,
                   _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tilew_ir(builder, list(args[:4]), args[4], args[5], args[6], args[7], args[8], args[9], 4, VEC_COLS)
        return context.get_dummy_value()
    return sig, codegen


LOCAL_ROWS = 6   # rows of A per register tile of contract's local panels (_tile6w: 24 accumulators)


@intrinsic
def _tile6w(typingctx, a0, a1, a2, a3, a4, a5, sak, pb, sbk, pc, scr, K):
    """_tile4w over 6 rows: 24 accumulators, so each k step's 4 loads of b feed 24 fused multiply
    adds instead of 16 (the swapped roles' ratio, _tilew codegen)."""
    sig = _nt.void(*([_nt.intp] * 12))

    def codegen(context, builder, signature, args):
        _tilew_ir(builder, list(args[:6]), args[6], args[7], args[8], args[9], args[10], args[11], 6, VEC_COLS)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile1w(typingctx, a0, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tilew_ir(builder, [args[0]], args[1], args[2], args[3], args[4], args[5], args[6], 1, VEC_COLS)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile4w32(typingctx, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp,
                   _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tilew_ir(builder, list(args[:4]), args[4], args[5], args[6], args[7], args[8], args[9], 4, VEC_COLS,
                  out32=True)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _tile1w32(typingctx, a0, sak, pb, sbk, pc, scr, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _tilew_ir(builder, [args[0]], args[1], args[2], args[3], args[4], args[5], args[6], 1, VEC_COLS,
                  out32=True)
        return context.get_dummy_value()
    return sig, codegen


def _t4(A, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    """_tile4 for float32 operands, _tile4d for float64 (A's dtype; chosen when numba types it)."""
    _tile4(a0, a1, a2, a3, sak, pb, sbk, pc, scr, K)


@overload(_t4)
def _t4_impl(A, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K):
    if A.dtype == _nt.float64:
        return lambda A, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K: _tile4d(a0, a1, a2, a3, sak, pb, sbk, pc, scr, K)
    return lambda A, a0, a1, a2, a3, sak, pb, sbk, pc, scr, K: _tile4(a0, a1, a2, a3, sak, pb, sbk, pc, scr, K)


def _t1(A, a0, sak, pb, sbk, pc, scr, K):
    """_tile1 for float32 operands, _tile1d for float64."""
    _tile1(a0, sak, pb, sbk, pc, scr, K)


@overload(_t1)
def _t1_impl(A, a0, sak, pb, sbk, pc, scr, K):
    if A.dtype == _nt.float64:
        return lambda A, a0, sak, pb, sbk, pc, scr, K: _tile1d(a0, sak, pb, sbk, pc, scr, K)
    return lambda A, a0, sak, pb, sbk, pc, scr, K: _tile1(a0, sak, pb, sbk, pc, scr, K)


def _mv_ir(builder, pa, sak, pb, sbn, pc, K, f64ops=False, groups=1):
    """Eight output columns of one row whose B is read along k (a linear layer's [out, in]
    weight at a few rows: decode), times ``groups``: blocks of 8 k by 8 columns are loaded as 8 rows
    of the weight and transposed in registers (three shuffle rounds), so each lane is one column and
    takes ``acc + float64(a[k]) * float64(w[n, k])`` for k in order (one fused multiply add: the
    product is exact), as the scalar form does; the tail k are gathered one by one. pa: the row of A
    (element k at pa + 4 k sak), pb: column j0's weight row (element k at pb + 4 k; column u at
    pb + 4 u sbn), pc: 8 groups float64 results. f64ops: float64 operands (8 byte elements), each
    step a float64 multiply then a separate add, as the loop nest.

    groups: column groups of 8 (columns j0 + 8 g .. j0 + 8 g + 7) run side by side. Each group keeps
    its own accumulator, so the groups' multiply add chains are independent and overlap in the
    pipeline (one chain waits the full fma latency on every k), and the broadcast of a[k] is made
    once for all of them. Every lane's sequence of operations is the one group form's: same bits."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    et = f64 if f64ops else f32            # the operands' element type
    v8f = _lir.VectorType(et, 8)
    ez = 8 if f64ops else 4
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    und = _lir.Constant(v8f, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    zero = _lir.Constant(v8d, [0.0] * 8)
    fn = builder.function
    pre = builder.block
    kb = builder.mul(builder.sdiv(K, c0(8)), c0(8))
    blk = fn.append_basic_block("mv_blk")
    mid = fn.append_basic_block("mv_mid")
    tail = fn.append_basic_block("mv_tail")
    done = fn.append_basic_block("mv_done")
    G = groups
    gb = [builder.add(pb, builder.mul(builder.mul(c0(8 * g), sbn), c0(ez))) for g in range(G)]

    und8d = _lir.Constant(v8d, _lir.Undefined)
    fma = None if f64ops else _fma_fn(builder, v8d, 8)

    def bcast(xk):
        if not f64ops:
            xk = builder.fpext(xk, f64)
        return builder.shuffle_vector(builder.insert_element(und8d, xk, _lir.Constant(i32, 0)), und8d, splat)

    def step(acc, xs, col):
        if f64ops:      # float64: the product rounded, then the add (the loop nest's two roundings)
            return builder.fadd(acc, builder.fmul(xs, col))
        # exact product of the widened operands, one rounding (kernel/cpu_wide.py)
        return builder.call(fma, [xs, builder.fpext(col, v8d), acc])

    builder.cbranch(builder.icmp_signed(">", kb, c0(0)), blk, mid)
    builder.position_at_end(blk)
    k = builder.phi(i64)
    k.add_incoming(c0(0), pre)
    acc = []
    for g in range(G):
        a = builder.phi(v8d)
        a.add_incoming(zero, pre)
        acc.append(a)
    cols = []
    for g in range(G):
        rows = [builder.load(builder.inttoptr(builder.add(gb[g], builder.mul(builder.add(builder.mul(c0(u), sbn), k),
                                                                            c0(ez))), v8f.as_pointer()), align=ez)
                for u in range(8)]
        for b in (4, 2, 1):      # swap off diagonal blocks of b: rows become columns
            new = list(rows)
            for i in range(8):
                if i & b:
                    continue
                j = i + b
                mi = [c if not c & b else 8 + c - b for c in range(8)]
                mj = [c + b if not c & b else 8 + c for c in range(8)]
                new[i] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mi))
                new[j] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mj))
            rows = new
        cols.append(rows)
    a_ = list(acc)
    for kk in range(8):
        ad = builder.add(pa, builder.mul(builder.mul(builder.add(k, c0(kk)), sak), c0(ez)))
        xs = bcast(builder.load(builder.inttoptr(ad, et.as_pointer()), align=ez))
        a_ = [step(a_[g], xs, cols[g][kk]) for g in range(G)]
    k8 = builder.add(k, c0(8))
    k.add_incoming(k8, blk)
    for g in range(G):
        acc[g].add_incoming(a_[g], blk)
    builder.cbranch(builder.icmp_signed("<", k8, kb), blk, mid)
    builder.position_at_end(mid)
    am = []
    for g in range(G):
        m = builder.phi(v8d)
        m.add_incoming(zero, pre)
        m.add_incoming(a_[g], blk)
        am.append(m)
    builder.cbranch(builder.icmp_signed("<", kb, K), tail, done)
    builder.position_at_end(tail)
    kt = builder.phi(i64)
    kt.add_incoming(kb, mid)
    at = []
    for g in range(G):
        t = builder.phi(v8d)
        t.add_incoming(am[g], mid)
        at.append(t)
    ad = builder.add(pa, builder.mul(builder.mul(kt, sak), c0(ez)))
    xs = bcast(builder.load(builder.inttoptr(ad, et.as_pointer()), align=ez))
    at2 = []
    for g in range(G):
        col = und
        for u in range(8):
            ad = builder.add(gb[g], builder.mul(builder.add(builder.mul(c0(u), sbn), kt), c0(ez)))
            col = builder.insert_element(col, builder.load(builder.inttoptr(ad, et.as_pointer()), align=ez),
                                         _lir.Constant(i32, u))
        at2.append(step(at[g], xs, col))
    kt1 = builder.add(kt, c0(1))
    kt.add_incoming(kt1, tail)
    for g in range(G):
        at[g].add_incoming(at2[g], tail)
    builder.cbranch(builder.icmp_signed("<", kt1, K), tail, done)
    builder.position_at_end(done)
    fins = []
    for g in range(G):      # every phi first: LLVM keeps a block's phi nodes at its top
        fin = builder.phi(v8d)
        fin.add_incoming(am[g], mid)
        fin.add_incoming(at2[g], tail)
        fins.append(fin)
    for g in range(G):
        builder.store(fins[g], builder.inttoptr(builder.add(pc, c0(64 * g)), v8d.as_pointer()), align=8)


MV_GROUPS = 4   # column groups of 8 per call of the wide form (_mv32): 32 columns


@intrinsic
def _mv8(typingctx, pa, sak, pb, sbn, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mv_ir(builder, args[0], args[1], args[2], args[3], args[4], args[5])
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _mv8d(typingctx, pa, sak, pb, sbn, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mv_ir(builder, args[0], args[1], args[2], args[3], args[4], args[5], f64ops=True)
        return context.get_dummy_value()
    return sig, codegen


def _m8(A, pa, sak, pb, sbn, pc, K):
    """_mv8 for float32 operands, _mv8d for float64."""
    _mv8(pa, sak, pb, sbn, pc, K)


@overload(_m8)
def _m8_impl(A, pa, sak, pb, sbn, pc, K):
    if A.dtype == _nt.float64:
        return lambda A, pa, sak, pb, sbn, pc, K: _mv8d(pa, sak, pb, sbn, pc, K)
    return lambda A, pa, sak, pb, sbn, pc, K: _mv8(pa, sak, pb, sbn, pc, K)


@intrinsic
def _mv32(typingctx, pa, sak, pb, sbn, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mv_ir(builder, args[0], args[1], args[2], args[3], args[4], args[5], groups=MV_GROUPS)
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _mv32d(typingctx, pa, sak, pb, sbn, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mv_ir(builder, args[0], args[1], args[2], args[3], args[4], args[5], f64ops=True, groups=MV_GROUPS)
        return context.get_dummy_value()
    return sig, codegen


def _m32(A, pa, sak, pb, sbn, pc, K):
    """_mv32 (8 * MV_GROUPS columns) for float32 operands, _mv32d for float64."""
    _mv32(pa, sak, pb, sbn, pc, K)


@overload(_m32)
def _m32_impl(A, pa, sak, pb, sbn, pc, K):
    if A.dtype == _nt.float64:
        return lambda A, pa, sak, pb, sbn, pc, K: _mv32d(pa, sak, pb, sbn, pc, K)
    return lambda A, pa, sak, pb, sbn, pc, K: _mv32(pa, sak, pb, sbn, pc, K)


MVW_K = 16       # k per block of the wide float32 form (_mvw_ir): one 64 byte line of each weight row
MVW_SERIAL = 1 << 14   # most products of the wide float32 form run on the calling thread (no parallel launch)
MVW_ROWS = 64    # most rows of the wide float32 form when each row has its own weight (attention scores)
MVW_AHEAD = 16   # weight rows ahead of the current block of 8 that _mvw_ir prefetches (two blocks)


def _mvw_ir(builder, pa, pb, sbn, pc, K, R=1, scr=None):
    """Eight output columns of one row of a float32 product whose weight is read along k (decode's
    linear layers, attention scores), from a row of A already widened to float64 (pa: element k at
    pa + 8 k) and the float32 weight rows of columns j0 .. j0 + 7 (pb: column j0's row, element k at
    pb + 4 k; column u at pb + 4 u sbn); pc: 8 float64 results.

    Blocks of MVW_K k: each weight row gives one 16 lane load (a whole cache line when aligned), the
    8 x 8 transposes of both halves run in the same three shuffle rounds of 16 lane vectors, so each
    half is a column vector of 8 lanes (one per output column) at one k. Each lane then takes
    ``acc + a[k] * float64(w[n, k])`` for k in order, one fused multiply add of the widened values
    (the product is exact), from 0.0: the bits of the scalar loop and of _mv_ir. The tail k are
    gathered one by one. The rows MVW_AHEAD ahead are prefetched at the same k: the next blocks a
    thread runs read them, and a block of 8 rows is 8 streams the hardware prefetcher follows late.

    R: rows of A against the same weight rows (the query heads of one key head in attention
    scores), row i widened at pa + 8 K i, its results at pc + scr i (scr in bytes). Each weight block
    is loaded and transposed once for all of them; each row keeps its own accumulator and takes the
    one row sequence of operations: the same bits."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    v8f = _lir.VectorType(f32, 8)
    v16f = _lir.VectorType(f32, 16)
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    und8f = _lir.Constant(v8f, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    fma = _fma_fn(builder, v8d, 8)
    fn = builder.function
    pre = builder.block
    kb = builder.mul(builder.sdiv(K, c0(MVW_K)), c0(MVW_K))
    pas = [pa] + [builder.add(pa, builder.mul(K, c0(8 * i))) for i in range(1, R)]
    pcs = [pc] + [builder.add(pc, builder.mul(scr, c0(i))) for i in range(1, R)]
    blk = fn.append_basic_block("mvw_blk")
    mid = fn.append_basic_block("mvw_mid")
    tail = fn.append_basic_block("mvw_tail")
    done = fn.append_basic_block("mvw_done")

    def bcast(i, k):
        x = builder.load(builder.inttoptr(builder.add(pas[i], builder.mul(k, c0(8))), f64.as_pointer()), align=8)
        return builder.shuffle_vector(builder.insert_element(und8d, x, _lir.Constant(i32, 0)), und8d, splat)

    builder.cbranch(builder.icmp_signed(">", kb, c0(0)), blk, mid)
    builder.position_at_end(blk)
    k = builder.phi(i64)
    k.add_incoming(c0(0), pre)
    acc = []
    for i in range(R):
        a = builder.phi(v8d)
        a.add_incoming(zero, pre)
        acc.append(a)
    addrs = [builder.add(pb, builder.mul(builder.add(builder.mul(c0(u), sbn), k), c0(4))) for u in range(8)]
    rows = [builder.load(builder.inttoptr(a, v16f.as_pointer()), align=4) for a in addrs]
    ahead = builder.mul(sbn, c0(4 * MVW_AHEAD))
    for a in addrs:
        _prefetch(builder, builder.add(a, ahead))
    for b in (4, 2, 1):      # swap off diagonal blocks of b in both halves: rows become columns
        new = list(rows)
        for i in range(8):
            if i & b:
                continue
            j = i + b
            mi = [c if not c & b else 16 + c - b for c in range(8)]
            mj = [c + b if not c & b else 16 + c for c in range(8)]
            mi = mi + [m + 8 for m in mi]
            mj = mj + [m + 8 for m in mj]
            new[i] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 16), mi))
            new[j] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 16), mj))
        rows = new
    lo = _lir.Constant(_lir.VectorType(i32, 8), list(range(8)))
    hi = _lir.Constant(_lir.VectorType(i32, 8), list(range(8, 16)))
    cols = [builder.shuffle_vector(r, r, lo) for r in rows] + [builder.shuffle_vector(r, r, hi) for r in rows]
    a_ = list(acc)
    for kk in range(MVW_K):     # column kk holds k + kk
        col = builder.fpext(cols[kk], v8d)
        a_ = [builder.call(fma, [bcast(i, builder.add(k, c0(kk))), col, a_[i]]) for i in range(R)]
    k16 = builder.add(k, c0(MVW_K))
    k.add_incoming(k16, blk)
    for i in range(R):
        acc[i].add_incoming(a_[i], blk)
    builder.cbranch(builder.icmp_signed("<", k16, kb), blk, mid)
    builder.position_at_end(mid)
    am = []
    for i in range(R):
        m = builder.phi(v8d)
        m.add_incoming(zero, pre)
        m.add_incoming(a_[i], blk)
        am.append(m)
    builder.cbranch(builder.icmp_signed("<", kb, K), tail, done)
    builder.position_at_end(tail)
    kt = builder.phi(i64)
    kt.add_incoming(kb, mid)
    at = []
    for i in range(R):
        t = builder.phi(v8d)
        t.add_incoming(am[i], mid)
        at.append(t)
    col = und8f
    for u in range(8):
        ad = builder.add(pb, builder.mul(builder.add(builder.mul(c0(u), sbn), kt), c0(4)))
        col = builder.insert_element(col, builder.load(builder.inttoptr(ad, f32.as_pointer()), align=4),
                                     _lir.Constant(i32, u))
    colw = builder.fpext(col, v8d)
    at2 = [builder.call(fma, [bcast(i, kt), colw, at[i]]) for i in range(R)]
    kt1 = builder.add(kt, c0(1))
    kt.add_incoming(kt1, tail)
    for i in range(R):
        at[i].add_incoming(at2[i], tail)
    builder.cbranch(builder.icmp_signed("<", kt1, K), tail, done)
    builder.position_at_end(done)
    fins = []
    for i in range(R):      # every phi first: LLVM keeps a block's phi nodes at its top
        fin = builder.phi(v8d)
        fin.add_incoming(am[i], mid)
        fin.add_incoming(at2[i], tail)
        fins.append(fin)
    for i in range(R):
        builder.store(fins[i], builder.inttoptr(pcs[i], v8d.as_pointer()), align=8)


MVW_R = 4        # rows of A that _mvw4 runs against one block of weight rows


@intrinsic
def _mvw(typingctx, pa, pb, sbn, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mvw_ir(builder, args[0], args[1], args[2], args[3], args[4])
        return context.get_dummy_value()
    return sig, codegen


@intrinsic
def _mvw4(typingctx, pa, pb, sbn, pc, K, scr):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mvw_ir(builder, args[0], args[1], args[2], args[3], args[4], R=MVW_R, scr=args[5])
        return context.get_dummy_value()
    return sig, codegen


@numba.njit(cache=True)
def mv_wide(A, B, C, nr):
    """Whether contract's scalar form (few rows, the weight read along k) runs the wide float32 form
    (_mvw_ir): float32 operands, contiguous k in B, float64 C with contiguous columns, at least
    MVW_K k, and at most AW_MAX values of A to widen."""
    K = A.shape[3]
    return (_vec_ok(A, B, C) and B.strides[3] == 4 and B.strides[4] % 4 == 0 and C.strides[1] == 8
            and K >= MVW_K and nr * K <= AW_MAX)


PNL_W = 32       # columns per panel of a weight stored in column panels (contract_pnl)
PNL_AHEAD = 4096  # bytes past the current k row of a panel that _mvp_ir prefetches (32 k rows)


def _mvp_ir(builder, pa, pw, pc, K):
    """PNL_W output columns of one row of a float32 product whose weight the lowering stored in
    column panels (compiler/lower.py, _linear): pw is one panel, float32 [K, PNL_W], so the
    weights of the panel's columns at one k are PNL_W contiguous values; pa is the row of A widened
    to float64 (element k at pa + 8 k), pc PNL_W float64 results.

    For each k in order, each group of 8 columns loads its 8 weights as one vector, widens them
    and takes ``acc + a[k] * float64(w[n, k])`` in one fused multiply add of the widened values
    (the product is exact), every accumulator from 0.0: the bits of the scalar loop, of _mv_ir and
    of _mvw_ir. The panel is read once, in address order, with no shuffle (_mvw_ir transposes each
    block of 8 weight rows in registers). The groups' accumulator chains are independent. K >= 1."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    v8f = _lir.VectorType(_lir.FloatType(), 8)
    G = PNL_W // 8
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    fma = _fma_fn(builder, v8d, 8)
    fn = builder.function
    pre = builder.block
    blk = fn.append_basic_block("mvp_blk")
    done = fn.append_basic_block("mvp_done")
    builder.branch(blk)
    builder.position_at_end(blk)
    k = builder.phi(i64)
    k.add_incoming(c0(0), pre)
    acc = []
    for g in range(G):
        a = builder.phi(v8d)
        a.add_incoming(zero, pre)
        acc.append(a)
    x = builder.load(builder.inttoptr(builder.add(pa, builder.mul(k, c0(8))), f64.as_pointer()), align=8)
    xs = builder.shuffle_vector(builder.insert_element(und8d, x, _lir.Constant(i32, 0)), und8d, splat)
    row = builder.add(pw, builder.mul(k, c0(4 * PNL_W)))
    for ln in range(0, 4 * PNL_W, 64):
        _prefetch(builder, builder.add(row, c0(PNL_AHEAD + ln)))
    new = []
    for g in range(G):
        col = builder.load(builder.inttoptr(builder.add(row, c0(32 * g)), v8f.as_pointer()), align=4)
        new.append(builder.call(fma, [xs, builder.fpext(col, v8d), acc[g]]))
    k1 = builder.add(k, c0(1))
    k.add_incoming(k1, blk)
    for g in range(G):
        acc[g].add_incoming(new[g], blk)
    builder.cbranch(builder.icmp_signed("<", k1, K), blk, done)
    builder.position_at_end(done)
    for g in range(G):
        builder.store(new[g], builder.inttoptr(builder.add(pc, c0(64 * g)), v8d.as_pointer()), align=8)


@intrinsic
def _mvp(typingctx, pa, pw, pc, K):
    sig = _nt.void(_nt.intp, _nt.intp, _nt.intp, _nt.intp)

    def codegen(context, builder, signature, args):
        _mvp_ir(builder, args[0], args[1], args[2], args[3])
        return context.get_dummy_value()
    return sig, codegen


@numba.njit(cache=True)
def pnl_ok(A, P, C, nr):
    """Whether contract_pnl reads its panels in place (_mvp_ir): float32 A and panels, float64 C
    with contiguous columns, fewer than TILE_ROWS rows of at most AW_MAX values, and contiguous
    [nb, K, PNL_W] panels covering C's columns."""
    K = A.shape[3]
    return (_vec_ok(A, P, C) and 0 < nr < TILE_ROWS and K >= 1 and nr * K <= AW_MAX
            and P.shape[1] == K and P.shape[2] == PNL_W and P.strides[2] == 4 and P.strides[1] == 4 * PNL_W
            and P.strides[0] == 4 * PNL_W * K and C.strides[1] == 8 and C.shape[1] <= P.shape[0] * PNL_W)


def _vec_ok(A, B, C):
    """Whether the register tiles apply (float32 A and B, float64 C); decided at typing."""
    return False


@overload(_vec_ok)
def _vec_ok_impl(A, B, C):
    ok = A.dtype == _nt.float32 and B.dtype == _nt.float32 and C.dtype == _nt.float64
    return (lambda A, B, C: True) if ok else (lambda A, B, C: False)


def _vec_ok_mm(A, B, C):
    """Whether contract's register tiles apply: float32 or float64 A and B of one dtype, float64 C
    (the convolution tiles keep _vec_ok, float32 only); decided at typing."""
    return False


@overload(_vec_ok_mm)
def _vec_ok_mm_impl(A, B, C):
    ok = (A.dtype == B.dtype and A.dtype in (_nt.float32, _nt.float64) and C.dtype == _nt.float64)
    return (lambda A, B, C: True) if ok else (lambda A, B, C: False)


def _row_sum(builder, a1, a2, u):
    """The channel level sum after kernel row u: a1 + a2, and for the first row a2 itself (the
    add of a2 to the level's 0.0 skipped). The two differ only in the sign of a zero (0.0 + -0.0 is
    0.0), and that sign never reaches a result: every later level sum of a zero of either sign
    gives the same value up to that sign, and the channel sum a0 starts at 0.0 so it is never -0.0
    (a sum is -0.0 only when both operands are), and a0 + 0.0 equals a0 + -0.0 for every a0 but
    -0.0. So the same bits as the loop nest, one add fewer per channel and lane."""
    return a2 if u == 0 else builder.fadd(a1, a2)


def _conv_ir(builder, args, KH, KW, P, pad, fused=False, f64ops=False):
    """A register tile of P output pixels by VEC_COLS output channels of a convolution, in LLVM
    vector IR, with conv_pad's and conv_plain's nested sums: for each input channel c in order a
    level accumulator a1 starts at 0.0, for each kernel row u a level accumulator a2 starts at
    0.0 and takes the products of the kernel row's taps in order, a1 += a2 after the row, a0 +=
    a1 after the channel. pad: the window value is a float64 (the float32 load widened, or padval
    outside the input) times the widened float32 weight, a float64 product; plain: the product of
    the two widened float32 loads, exact (kernel/cpu_wide.py), so one fused multiply add. Each lane
    is one output channel, so every element takes the operations of the loop nest in its order.

    args: (Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pw, O, pt) then (px, hb, wb) per pixel; x
    addresses in bytes (px: x[n, 0, 0, 0] of the pixel's image), the pixel's window row and
    column origins hb, wb; pw: the weight copy [Ci, KH, KW, O] at the tile's first channel, float64
    for every operand dtype (a float32 weight widened once in the copy, exactly, instead of once per
    tile and tap: the same values, no conversion in the loop); pt:
    the [P, VEC_COLS] float64 result.

    fused (pad only, for a padval a float32 holds): every product is exact in float64, so each
    step is one fused multiply add, rounded once exactly as the add of the product is.

    f64ops: float64 x and weight copy (8 byte elements, loaded as they are); every product, pad or
    plain, is a float64 multiply rounded then a separate add, the loop nest's two roundings (never
    fused: a float64 product is not exact)."""
    assert not (fused and f64ops)
    i1 = _lir.IntType(1)
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v8f = _lir.VectorType(f32, 8)
    v8d = _lir.VectorType(f64, 8)
    ez = 8 if f64ops else 4          # operand element size in bytes
    et = f64 if f64ops else f32

    def load_x(ad):
        if f64ops:
            return builder.load(builder.inttoptr(ad, f64.as_pointer()), align=8)
        return builder.fpext(builder.load(builder.inttoptr(ad, f32.as_pointer()), align=4), f64)
    Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pw, O, pt = args[:12]
    pix = [args[12 + 3 * p: 15 + 3 * p] for p in range(P)]
    nq = VEC_COLS // 8
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und8 = _lir.Constant(v8f, _lir.Undefined)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("conv_loop")
    done = fn.append_basic_block("conv_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    a0 = [[builder.phi(v8d) for _ in range(nq)] for _ in range(P)]
    for row in a0:
        for ph in row:
            ph.add_incoming(zero, pre)
    xc = builder.mul(c, sxc)
    a1 = [[zero] * nq for _ in range(P)]
    for u in range(KH):
        a2 = [[zero] * nq for _ in range(P)]
        for v in range(KW):
            tap = builder.mul(builder.add(builder.mul(builder.add(builder.mul(c, c0(KH)), c0(u)), c0(KW)), c0(v)), O)
            wbase = builder.add(pw, builder.mul(tap, c0(8)))     # the float64 weight copy
            wv = [builder.load(builder.inttoptr(builder.add(wbase, c0(64 * q)), v8d.as_pointer()), align=8)
                  for q in range(nq)]
            for p in range(P):
                px, hb, wb = pix[p]
                h = builder.add(hb, c0(u) if u == 0 else builder.mul(c0(u), dh))
                w = builder.add(wb, c0(v) if v == 0 else builder.mul(c0(v), dw))
                if pad:
                    inb = builder.and_(builder.and_(builder.icmp_signed(">=", h, c0(0)), builder.icmp_signed("<", h, H)),
                                       builder.and_(builder.icmp_signed(">=", w, c0(0)), builder.icmp_signed("<", w, W)))
                    hs = builder.select(inb, h, c0(0))
                    ws = builder.select(inb, w, c0(0))
                    ad = builder.add(builder.add(px, xc), builder.add(builder.mul(hs, sxh), builder.mul(ws, sxw)))
                    xv = builder.select(inb, load_x(ad), padval)
                    xs = builder.shuffle_vector(builder.insert_element(und8d, xv, _lir.Constant(i32, 0)), und8d,
                                                _lir.Constant(_lir.VectorType(i32, 8), [0] * 8))
                    for q in range(nq):
                        if fused:
                            a2[p][q] = builder.call(_fma_fn(builder, v8d, 8), [xs, wv[q], a2[p][q]])
                        else:
                            a2[p][q] = builder.fadd(a2[p][q], builder.fmul(xs, wv[q]))
                else:
                    ad = builder.add(builder.add(px, xc), builder.add(builder.mul(h, sxh), builder.mul(w, sxw)))
                    xv = load_x(ad)
                    xs = builder.shuffle_vector(builder.insert_element(und8d, xv, _lir.Constant(i32, 0)), und8d,
                                                _lir.Constant(_lir.VectorType(i32, 8), [0] * 8))
                    for q in range(nq):
                        if f64ops:      # float64 operands: the product rounded, then the add
                            a2[p][q] = builder.fadd(a2[p][q], builder.fmul(xs, wv[q]))
                        else:           # widened float32 values: an exact product, one rounding
                            a2[p][q] = builder.call(_fma_fn(builder, v8d, 8), [xs, wv[q], a2[p][q]])
        for p in range(P):
            for q in range(nq):
                a1[p][q] = _row_sum(builder, a1[p][q], a2[p][q], u)
    new0 = [[builder.fadd(a0[p][q], a1[p][q]) for q in range(nq)] for p in range(P)]
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, loop)
    for p in range(P):
        for q in range(nq):
            a0[p][q].add_incoming(new0[p][q], loop)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        for q in range(nq):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(new0[p][q], loop)
            fins.append((p, q, fin))
    for p, q, fin in fins:
        builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (p * VEC_COLS + 8 * q))), v8d.as_pointer()), align=8)
    del i1, et


def _convT_ir(builder, args, KH, KW, MR):
    """conv_pad with the roles swapped, for layers with fewer output pixels than channels: lanes
    run over 16 output pixels of a window copy (float64 values, padval outside the input, rows
    (c, u, v) in order), and MR output channels are the scalar side, their float32 weights read
    in place (no weight copy) and widened. The same nested level sums and float64 products as
    _conv_ir, so the same bits. args: (Ci, swc, swu, swv, pxc, npad, pt) then one weight address
    per channel (wt[o, 0, 0, 0]); weight strides in bytes; pxc: the window copy at the tile's
    first pixel, npad pixels per row; pt: the [MR, 16] float64 result."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    Ci, swc, swu, swv, pxc, npad, pt = args[:7]
    pws = args[7:7 + MR]
    nq = 2
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und8d = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("convT_loop")
    done = fn.append_basic_block("convT_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    a0 = [[builder.phi(v8d) for _ in range(nq)] for _ in range(MR)]
    for row in a0:
        for ph in row:
            ph.add_incoming(zero, pre)
    wc_off = builder.mul(c, swc)
    a1 = [[zero] * nq for _ in range(MR)]
    for u in range(KH):
        a2 = [[zero] * nq for _ in range(MR)]
        for v in range(KW):
            r = builder.add(builder.mul(builder.add(builder.mul(c, c0(KH)), c0(u)), c0(KW)), c0(v))
            xb = builder.add(pxc, builder.mul(builder.mul(r, npad), c0(8)))
            xv = [builder.load(builder.inttoptr(builder.add(xb, c0(64 * q)), v8d.as_pointer()), align=8)
                  for q in range(nq)]
            woff = builder.add(wc_off, builder.add(builder.mul(c0(u), swu), builder.mul(c0(v), swv)))
            for m in range(MR):
                wv = builder.fpext(builder.load(builder.inttoptr(builder.add(pws[m], woff), f32.as_pointer()), align=4), f64)
                ws = builder.shuffle_vector(builder.insert_element(und8d, wv, _lir.Constant(i32, 0)), und8d, splat)
                for q in range(nq):
                    a2[m][q] = builder.fadd(a2[m][q], builder.fmul(xv[q], ws))
        for m in range(MR):
            for q in range(nq):
                a1[m][q] = builder.fadd(a1[m][q], a2[m][q])
    new0 = [[builder.fadd(a0[m][q], a1[m][q]) for q in range(nq)] for m in range(MR)]
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, loop)
    for m in range(MR):
        for q in range(nq):
            a0[m][q].add_incoming(new0[m][q], loop)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for m in range(MR):
        for q in range(nq):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(new0[m][q], loop)
            fins.append((m, q, fin))
    for m, q, fin in fins:
        builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (16 * m + 8 * q))), v8d.as_pointer()), align=8)


def _convT_intrinsic(KH, KW, MR):
    n = 7 + MR

    def body(typingctx):
        return _nt.void(*([_nt.intp] * n)), lambda context, builder, signature, args: (
            _convT_ir(builder, list(args), KH, KW, MR), context.get_dummy_value())[1]
    name = f"_convT_{KH}x{KW}_m{MR}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(n))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


for _kh, _kw in ((1, 1), (3, 3), (5, 5), (7, 7)):
    for _m in (1, 4):
        globals()[f"_convT_{_kh}x{_kw}_m{_m}"] = _convT_intrinsic(_kh, _kw, _m)
del _kh, _kw, _m


def _fma_fn(builder, vt, n):
    """The llvm.fma intrinsic for vectors of n float64 (declared once per module)."""
    name = f"llvm.fma.v{n}f64"
    m = builder.module
    f = m.globals.get(name)
    if f is None:
        f = _lir.Function(m, _lir.FunctionType(vt, [vt, vt, vt]), name)
    return f


def _convwide_ir(builder, args, KH, KW, MR, LW):
    """_convT_ir for few output pixels, with fused multiply adds: lanes run over LW (4, 8 or 16)
    output pixels of the float64 window copy, MR output channels are the scalar side, their
    float32 weights read in place and widened. Every product is a float64 window value (a widened
    float32, or a padval that a float32 holds) times a widened float32 weight: exact in float64,
    so fma(x, w, acc) rounds once exactly as acc + x * w does, and the nested level sums are
    _convT_ir's: the same bits. LW 4 and 8 fit the deepest layers of a CNN at batch 1 (2 x 2 and
    4 x 2 pixels), where the 16 lane tile left 12 or 8 lanes idle.
    args: (Ci, swc, swu, swv, pxc, npad, pt, pw, swo, no): weight strides in bytes; pxc the window
    copy at the tile's first pixel, npad pixels per row; pt the [MR, LW] float64 result; pw the
    address of wt[o0, 0, 0, 0], swo the channel stride in bytes, no the channels present (a missing
    channel reads the last one again; its row of pt is not stored by the caller)."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    VL = 4 if LW == 4 else 8
    vt = _lir.VectorType(f64, VL)
    nq = LW // VL
    fma = _fma_fn(builder, vt, VL)
    Ci, swc, swu, swv, pxc, npad, pt, pw, swo, no = args
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(vt, [0.0] * VL)
    und = _lir.Constant(vt, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, VL), [0] * VL)
    last = builder.sub(no, c0(1))
    pws = []
    for m in range(MR):
        mm = c0(m) if m == 0 else builder.select(builder.icmp_signed("<", c0(m), no), c0(m), last)
        pws.append(builder.add(pw, builder.mul(mm, swo)))
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("convw_loop")
    done = fn.append_basic_block("convw_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    a0 = [[builder.phi(vt) for _ in range(nq)] for _ in range(MR)]
    for row in a0:
        for ph in row:
            ph.add_incoming(zero, pre)
    wc_off = builder.mul(c, swc)
    a1 = [[zero] * nq for _ in range(MR)]
    for u in range(KH):
        a2 = [[zero] * nq for _ in range(MR)]
        for v in range(KW):
            r = builder.add(builder.mul(builder.add(builder.mul(c, c0(KH)), c0(u)), c0(KW)), c0(v))
            xb = builder.add(pxc, builder.mul(builder.mul(r, npad), c0(8)))
            xv = [builder.load(builder.inttoptr(builder.add(xb, c0(8 * VL * q)), vt.as_pointer()), align=8)
                  for q in range(nq)]
            woff = builder.add(wc_off, builder.add(builder.mul(c0(u), swu), builder.mul(c0(v), swv)))
            for m in range(MR):
                wv = builder.fpext(builder.load(builder.inttoptr(builder.add(pws[m], woff), f32.as_pointer()),
                                                align=4), f64)
                ws = builder.shuffle_vector(builder.insert_element(und, wv, _lir.Constant(i32, 0)), und, splat)
                for q in range(nq):
                    a2[m][q] = builder.call(fma, [xv[q], ws, a2[m][q]])
        for m in range(MR):
            for q in range(nq):
                a1[m][q] = builder.fadd(a1[m][q], a2[m][q])
    new0 = [[builder.fadd(a0[m][q], a1[m][q]) for q in range(nq)] for m in range(MR)]
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, loop)
    for m in range(MR):
        for q in range(nq):
            a0[m][q].add_incoming(new0[m][q], loop)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for m in range(MR):
        for q in range(nq):
            fin = builder.phi(vt)
            fin.add_incoming(zero, pre)
            fin.add_incoming(new0[m][q], loop)
            fins.append((m, q, fin))
    for m, q, fin in fins:
        builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (LW * m + VL * q))), vt.as_pointer()), align=8)


CONVWIDE_TILES = ((8, 4), (8, 8), (4, 16))   # (channels, pixel lanes) per tile of _convwide_ir


def _convwide_intrinsic(KH, KW, MR, LW):
    def body(typingctx):
        return _nt.void(*([_nt.intp] * 10)), lambda context, builder, signature, args: (
            _convwide_ir(builder, list(args), KH, KW, MR, LW), context.get_dummy_value())[1]
    name = f"_convwide_{KH}x{KW}_m{MR}_l{LW}"
    ns = {"body": body}
    params = ", ".join(f"a{i}" for i in range(10))
    exec(f"def {name}(typingctx, {params}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


for _kh, _kw in ((1, 1), (3, 3), (5, 5), (7, 7)):
    for _m, _l in CONVWIDE_TILES:
        globals()[f"_convwide_{_kh}x{_kw}_m{_m}_l{_l}"] = _convwide_intrinsic(_kh, _kw, _m, _l)
del _kh, _kw, _m, _l


@numba.njit(inline="always")
def _fits_f32(v):
    """Whether a float32 holds v (then v times a widened float32 is exact in float64)."""
    return np.float64(np.float32(v)) == v


_CONVWIDE_SRC = '''
@numba.njit(inline="always")
def _convwide_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """conv_pad for at most 32 output pixels and more channels, through _convwide_ir: the window
    copy of _convT_ir's path, float32 weights read in place, fused multiply adds. Callers check
    _vec_ok, the kernel size, the weight alignment and _fits_f32(padval)."""
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    nr = NB * OH * OW
    if nr <= 4:
        LW = 4
        MR = 8
    elif nr <= 8:
        LW = 8
        MR = 8
    else:
        LW = 16
        MR = 4
    npad = ((nr + LW - 1) // LW) * LW
    R = Ci * KH * KW
    xc = np.zeros((R, npad))
    for rr in numba.prange(R):
        v = rr % KW
        t = rr // KW
        u = t % KH
        c = t // KH
        for px in range(nr):
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            h = oh * sh + u * dh - ph
            w = ow * sw + v * dw - pw
            xc[rr, px] = x[nn, c, h, w] if (0 <= h < H and 0 <= w < W) else padval
    npc = npad // LW
    pxb = np.int64(xc.ctypes.data)   # read through this address only: _keep(xc) below
    nob = (O + MR - 1) // MR
    pwb = np.int64(wt.ctypes.data)
    swo, swc, swu, swv = wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3]
    for f in numba.prange(nob * npc):
        pc = (f % npc) * LW
        o0 = (f // npc) * MR
        no = min(MR, O - o0)
        T = np.empty((MR, LW))
        pt = np.int64(T.ctypes.data)
        pw0 = pwb + o0 * swo
        if LW == 4:
            _convwide_{K}_m8_l4(Ci, swc, swu, swv, pxb + 8 * pc, npad, pt, pw0, swo, no)
        elif LW == 8:
            _convwide_{K}_m8_l8(Ci, swc, swu, swv, pxb + 8 * pc, npad, pt, pw0, swo, no)
        else:
            _convwide_{K}_m4_l16(Ci, swc, swu, swv, pxb + 8 * pc, npad, pt, pw0, swo, no)
        for z in range(min(LW, nr - pc)):
            px = pc + z
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            for m in range(no):
                C[nn, o0 + m, oh, ow] = T[m, z]
    _keep(xc)
'''
for _k in ("1x1", "3x3", "5x5", "7x7"):
    exec(_CONVWIDE_SRC.replace("{K}", _k), globals())
del _k


def _transpose8(builder, rows):
    """Eight vectors of 8 lanes transposed in registers (three shuffle rounds swapping the off
    diagonal blocks of 4, 2 and 1): lane m of result k is lane k of rows[m]."""
    i32 = _lir.IntType(32)
    for b in (4, 2, 1):
        new = list(rows)
        for i in range(8):
            if i & b:
                continue
            j = i + b
            mi = [c if not c & b else 8 + c - b for c in range(8)]
            mj = [c + b if not c & b else 8 + c for c in range(8)]
            new[i] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mi))
            new[j] = builder.shuffle_vector(rows[i], rows[j], _lir.Constant(_lir.VectorType(i32, 8), mj))
        rows = new
    return rows


CONVCH_PIX = 4     # output pixels per tile of _convch_ir (lanes are 8 output channels)
CONVCH_TAPS = ((1, 1), (3, 3))   # kernel sizes with a _convch_ir path


def _convch_ir(builder, args, KH, KW, P):
    """The few pixel tile with the roles of _convwide_ir turned: each of the 8 lanes is an output
    channel and P output pixels are the scalar side, so a layer of 2 x 2 output pixels fills every
    lane. A channel's weights wt[o, c, u, v] are contiguous along (c, u, v): blocks of 8 of them
    are loaded for the 8 channels and transposed in registers (_transpose8), so vector k holds tap
    k of the 8 channels; 8 input channels are KH * KW such blocks, unrolled, so each tap's place
    in the nested sums is known when the code is generated. The tail channels (Ci not a multiple
    of 8) gather their weights one by one. Each lane takes _convwide_ir's operations in its order:
    per channel a1 = 0, per kernel row a2 = 0, a2 = fma(x, w, a2) per tap (an exact float64
    product: a widened float32, or a padval a float32 holds, times a widened float32 weight), a1
    += a2 after the row, a0 += a1 after the channel: the same bits.
    args: (Ci, pxc, npad, pt, pw, swo, no): pxc the float64 window copy at the tile's first pixel
    (rows (c, u, v), npad pixels per row), pt the [P, 8] float64 result, pw the address of
    wt[o0, 0, 0, 0] (rows contiguous), swo the channel stride in bytes, no the channels present
    (a missing channel reads the last one again; the caller does not store its lane)."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    f64 = _lir.DoubleType()
    v8f = _lir.VectorType(f32, 8)
    v8d = _lir.VectorType(f64, 8)
    fma = _fma_fn(builder, v8d, 8)
    T = KH * KW
    Ci, pxc, npad, pt, pw, swo, no = args
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und = _lir.Constant(v8d, _lir.Undefined)
    undf = _lir.Constant(v8f, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    last = builder.sub(no, c0(1))
    pws = []
    for m in range(8):
        mm = c0(m) if m == 0 else builder.select(builder.icmp_signed("<", c0(m), no), c0(m), last)
        pws.append(builder.add(pw, builder.mul(mm, swo)))
    rowb = builder.mul(npad, c0(8))        # bytes per window copy row

    def taps(a0, r0, wcol):
        """The taps of one channel (window copy rows r0 .. r0 + T - 1, weight vectors wcol(t)):
        the nested sums of _convwide_ir; returns the new a0."""
        a1 = [zero] * P
        for u in range(KH):
            a2 = [zero] * P
            for v in range(KW):
                t = u * KW + v
                w = wcol(t)
                xb = builder.add(pxc, builder.mul(builder.add(r0, c0(t)), rowb))
                for p in range(P):
                    xv = builder.load(builder.inttoptr(builder.add(xb, c0(8 * p)), f64.as_pointer()), align=8)
                    xs = builder.shuffle_vector(builder.insert_element(und, xv, _lir.Constant(i32, 0)), und, splat)
                    a2[p] = builder.call(fma, [xs, w, a2[p]])
            for p in range(P):
                a1[p] = _row_sum(builder, a1[p], a2[p], u)
        return [builder.fadd(a0[p], a1[p]) for p in range(P)]

    fn = builder.function
    pre = builder.block
    nb = builder.sdiv(Ci, c0(8))
    cb8 = builder.mul(nb, c0(8))
    blk = fn.append_basic_block("convch_blk")
    mid = fn.append_basic_block("convch_mid")
    tail = fn.append_basic_block("convch_tail")
    done = fn.append_basic_block("convch_done")
    builder.cbranch(builder.icmp_signed(">", nb, c0(0)), blk, mid)
    builder.position_at_end(blk)
    c = builder.phi(i64)                    # first channel of the block of 8
    c.add_incoming(c0(0), pre)
    acc = [builder.phi(v8d) for _ in range(P)]
    for ph in acc:
        ph.add_incoming(zero, pre)
    e0 = builder.mul(c, c0(T))              # weight element (c, 0, 0) of every row
    cols = {}

    def wblock(b):
        """Weight elements e0 + 8 b .. e0 + 8 b + 7 of the 8 channels, transposed and widened."""
        if b not in cols:
            off = builder.mul(builder.add(e0, c0(8 * b)), c0(4))
            rows = [builder.load(builder.inttoptr(builder.add(pws[m], off), v8f.as_pointer()), align=4)
                    for m in range(8)]
            cols[b] = [builder.fpext(r, v8d) for r in _transpose8(builder, rows)]
        return cols[b]
    a_ = list(acc)
    for cl in range(8):
        a_ = taps(a_, builder.add(e0, c0(cl * T)), lambda t, cl=cl: wblock((cl * T + t) // 8)[(cl * T + t) % 8])
    c8 = builder.add(c, c0(8))
    c.add_incoming(c8, blk)
    for p in range(P):
        acc[p].add_incoming(a_[p], blk)
    blk_end = builder.block
    builder.cbranch(builder.icmp_signed("<", c8, cb8), blk, mid)
    builder.position_at_end(mid)
    am = [builder.phi(v8d) for _ in range(P)]
    for p in range(P):
        am[p].add_incoming(zero, pre)
        am[p].add_incoming(a_[p], blk_end)
    builder.cbranch(builder.icmp_signed("<", cb8, Ci), tail, done)
    builder.position_at_end(tail)
    ct = builder.phi(i64)
    ct.add_incoming(cb8, mid)
    at = [builder.phi(v8d) for _ in range(P)]
    for p in range(P):
        at[p].add_incoming(am[p], mid)
    et = builder.mul(ct, c0(T))

    def gather(t):
        col = undf
        off = builder.mul(builder.add(et, c0(t)), c0(4))
        for m in range(8):
            col = builder.insert_element(col, builder.load(builder.inttoptr(builder.add(pws[m], off), f32.as_pointer()),
                                                           align=4), _lir.Constant(i32, m))
        return builder.fpext(col, v8d)
    at2 = taps(at, et, gather)
    ct1 = builder.add(ct, c0(1))
    ct.add_incoming(ct1, builder.block)
    for p in range(P):
        at[p].add_incoming(at2[p], builder.block)
    tail_end = builder.block
    builder.cbranch(builder.icmp_signed("<", ct1, Ci), tail, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        fin = builder.phi(v8d)
        fin.add_incoming(am[p], mid)
        fin.add_incoming(at2[p], tail_end)
        fins.append(fin)
    for p in range(P):
        builder.store(fins[p], builder.inttoptr(builder.add(pt, c0(64 * p)), v8d.as_pointer()), align=8)


def _convch_intrinsic(KH, KW, P):
    def body(typingctx):
        return _nt.void(*([_nt.intp] * 7)), lambda context, builder, signature, args: (
            _convch_ir(builder, list(args), KH, KW, P), context.get_dummy_value())[1]
    name = f"_convch_{KH}x{KW}_p{P}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(7))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


for _kh, _kw in CONVCH_TAPS:
    globals()[f"_convch_{_kh}x{_kw}"] = _convch_intrinsic(_kh, _kw, CONVCH_PIX)
del _kh, _kw


CONVO_PREFETCH = 4096   # bytes ahead of each tap's weight load that _convo_ir prefetches


def _prefetch(builder, addr):
    """A prefetch of the cache line at addr (an integer address) for reading, into every cache
    level. Only a hint: it never faults, past the end of a buffer too, and changes no value."""
    i8p = _lir.IntType(8).as_pointer()
    i32 = _lir.IntType(32)
    m = builder.module
    f = m.globals.get("llvm.prefetch.p0i8")
    if f is None:
        f = _lir.Function(m, _lir.FunctionType(_lir.VoidType(), [i8p, i32, i32, i32]), "llvm.prefetch.p0i8")
    builder.call(f, [builder.inttoptr(addr, i8p), _lir.Constant(i32, 0), _lir.Constant(i32, 3), _lir.Constant(i32, 1)])


def _convo_ir(builder, args, KH, KW, P, NQ):
    """_convch_ir for weights stored with the output channel contiguous (wt[o, c, u, v] at o + c swc +
    u swu + v swv in elements: the layout the compiled programs keep their convolution weights in):
    8 NQ output channels of one tap are NQ vector loads in place, no transpose and no weight copy;
    P output pixels are the scalar side, read from the float64 window copy. Each lane takes
    _convwide_ir's operations in its order (per channel a1 = 0, per kernel row a2 = 0, a2 = fma(x,
    w, a2) per tap on an exact product, a1 += a2 after the row, a0 += a1 after the channel): the
    same bits. args: (Ci, pxc, npad, pt, pw, swc, swu, swv): pxc the window copy at the tile's first
    pixel (rows (c, u, v), npad pixels per row), pt the [P, 8 NQ] float64 result, pw the address of
    wt[o0, 0, 0, 0], weight strides in bytes; all 8 NQ channels are present."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f64 = _lir.DoubleType()
    v8f = _lir.VectorType(_lir.FloatType(), 8)
    v8d = _lir.VectorType(f64, 8)
    fma = _fma_fn(builder, v8d, 8)
    T = KH * KW
    Ci, pxc, npad, pt, pw, swc, swu, swv = args
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    rowb = builder.mul(npad, c0(8))
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("convo_loop")
    done = fn.append_basic_block("convo_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    a0 = [[builder.phi(v8d) for _ in range(NQ)] for _ in range(P)]
    for row in a0:
        for ph in row:
            ph.add_incoming(zero, pre)
    wc = builder.add(pw, builder.mul(c, swc))
    xr = builder.add(pxc, builder.mul(builder.mul(c, c0(T)), rowb))
    a1 = [[zero] * NQ for _ in range(P)]
    for u in range(KH):
        a2 = [[zero] * NQ for _ in range(P)]
        for v in range(KW):
            wa = builder.add(wc, builder.add(builder.mul(c0(u), swu), builder.mul(c0(v), swv)))
            # the weight blocks of a few pixel layer stream from L3 or memory (resnet18's layer4
            # 3 x 3 weights are 9 MiB each): each tap's cache line prefetched 4 KiB ahead, 7 channels
            # of a block of conv_blk_3x3 (measured in scripts/bench_cpu.py resnet18, Xeon 8488C, 2
            # threads, 6 runs each: median 6.15 to 5.95 ms)
            _prefetch(builder, builder.add(wa, c0(CONVO_PREFETCH)))
            wv = [builder.fpext(builder.load(builder.inttoptr(builder.add(wa, c0(32 * q)), v8f.as_pointer()), align=4),
                                v8d) for q in range(NQ)]
            xb = builder.add(xr, builder.mul(c0(u * KW + v), rowb))
            for p in range(P):
                xv = builder.load(builder.inttoptr(builder.add(xb, c0(8 * p)), f64.as_pointer()), align=8)
                xs = builder.shuffle_vector(builder.insert_element(und, xv, _lir.Constant(i32, 0)), und, splat)
                for q in range(NQ):
                    a2[p][q] = builder.call(fma, [xs, wv[q], a2[p][q]])
        for p in range(P):
            for q in range(NQ):
                a1[p][q] = _row_sum(builder, a1[p][q], a2[p][q], u)
    new0 = [[builder.fadd(a0[p][q], a1[p][q]) for q in range(NQ)] for p in range(P)]
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, loop)
    for p in range(P):
        for q in range(NQ):
            a0[p][q].add_incoming(new0[p][q], loop)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        for q in range(NQ):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(new0[p][q], loop)
            fins.append((p, q, fin))
    for p, q, fin in fins:
        builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (8 * NQ * p + 8 * q))), v8d.as_pointer()), align=8)


CONVO_NQ = 2       # vectors of 8 output channels per tile of _convo_ir
CONVO_PIX = 4      # output pixels per tile of _convo_ir


def _convo_intrinsic(KH, KW, P, NQ):
    def body(typingctx):
        return _nt.void(*([_nt.intp] * 8)), lambda context, builder, signature, args: (
            _convo_ir(builder, list(args), KH, KW, P, NQ), context.get_dummy_value())[1]
    name = f"_convo_{KH}x{KW}_p{P}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(8))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


for _kh, _kw in CONVCH_TAPS:
    globals()[f"_convo_{_kh}x{_kw}"] = _convo_intrinsic(_kh, _kw, CONVO_PIX, CONVO_NQ)
del _kh, _kw


def _convp_ir(builder, args, KH, KW, P, NQ, wf32=False, offs=False, rowloop=False, direct=False):
    """The many pixel tile of a padded float32 convolution: P output pixels of one output row by
    8 NQ output channels, read from a float64 copy of the padded input (padval in the border, so
    no bound check and one broadcast load per pixel and tap) and a float64 weight copy in blocks of
    8 NQ output channels (two vector loads per tap). The pixel pair tiles (_conv_ir) loaded 4
    weight vectors for 2 broadcasts per tap: twice the weight bytes per fused multiply add, from
    L2 (a 64 channel layer's float64 weights are 288 KiB), and a select per tap and pixel for the
    bounds. Each lane takes the operations of the loop nest in its order: per channel a1 = 0, per
    kernel row a2 = 0, a2 = fma(x, w, a2) per tap (an exact float64 product: a widened float32, or
    a padval a float32 holds, times a widened float32 weight), a1 += a2 after the row (_row_sum),
    a0 += a1 after the channel: the same bits.
    args: (Ci, xb, sxc, rowb, colb, pixb, npx, pt, pw, swc), addresses and strides in bytes: xb
    the padded copy at the window origin of the tile's first pixel, sxc its channel stride, rowb
    and colb the steps of a kernel row and column (dilation included), pixb the step of an output
    pixel (the stride), npx the pixels present (a missing pixel reads the last one again; the
    caller does not store it), pt the [P, 8 NQ] float64 result, pw the weight block at channel 0
    ([Ci, KH KW, 8 NQ] float64), swc its channel stride.

    wf32: the weight block is a float32 one (the layout of conv_blk_KxK's blocks), each vector
    widened after its load (exactly: the same values as the float64 copy). conv_blk_KxK itself
    widens its blocks once per call instead (_widen_blocks): two floating point uops fewer per tap.

    offs: the few pixel form (conv_blk's convs of at most 32 output pixels, float32 blocks): pixb is
    the address of P int64 byte offsets, one per pixel from xb (any pixels: rows of several images,
    a missing one the last pixel's again), npx is not read, and each tap's weight line is
    prefetched CONVO_PREFETCH bytes ahead as in _convo_ir (those weights stream from L3 or memory).
    It reads the padded copy where _convo_ir reads a window copy, whose gather took 0.04 of
    resnet18's 0.24 ms layer3 conv (Xeon 8488C, 2 threads).

    rowloop: kernel row 0 is emitted as above, rows 1 to KH - 1 as one row's code in a loop (the
    stem's 7 x 7 tiles, _convp_shape), each lane's operations and their order unchanged.

    direct (8 pixels): two arguments more, (pc, sco): a tile with every pixel and channel present
    stores its float64 results in C itself (pc its address there, sco the channel stride), each
    8 by 8 group transposed in registers, instead of in pt for the caller's scalar copy. The same
    values."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f64 = _lir.DoubleType()
    v8d = _lir.VectorType(f64, 8)
    v8f = _lir.VectorType(_lir.FloatType(), 8)
    ez = 4 if wf32 else 8
    fma = _fma_fn(builder, v8d, 8)
    Ci, xb, sxc, rowb, colb, pixb, npx, pt, pw, swc = args[:10]
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v8d, [0.0] * 8)
    und = _lir.Constant(v8d, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 8), [0] * 8)
    poff = []
    if offs:
        for p in range(P):
            poff.append(builder.load(builder.inttoptr(builder.add(pixb, c0(8 * p)), i64.as_pointer()), align=8))
    else:
        last = builder.sub(npx, c0(1))
        for p in range(P):
            pp = c0(p) if p == 0 else builder.select(builder.icmp_signed("<", c0(p), npx), c0(p), last)
            poff.append(builder.mul(pp, pixb))
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("convp_loop")
    done = fn.append_basic_block("convp_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    a0 = [[builder.phi(v8d) for _ in range(NQ)] for _ in range(P)]
    for row in a0:
        for ph in row:
            ph.add_incoming(zero, pre)
    wc = builder.add(pw, builder.mul(c, swc))
    xc = builder.add(xb, builder.mul(c, sxc))

    def row(xr, wr):
        """One kernel row's level sums a2 (from 0.0, the taps in order); xr and wr the addresses
        of its window values and weights."""
        a2 = [[zero] * NQ for _ in range(P)]
        for v in range(KW):
            wa = builder.add(wr, c0(8 * ez * NQ * v))
            if offs:
                _prefetch(builder, builder.add(wa, c0(CONVO_PREFETCH)))
            if wf32:
                wv = [builder.fpext(builder.load(builder.inttoptr(builder.add(wa, c0(32 * q)), v8f.as_pointer()),
                                                 align=4), v8d) for q in range(NQ)]
            else:
                wv = [builder.load(builder.inttoptr(builder.add(wa, c0(64 * q)), v8d.as_pointer()), align=8)
                      for q in range(NQ)]
            xv0 = builder.add(xr, builder.mul(c0(v), colb))
            for p in range(P):
                xv = builder.load(builder.inttoptr(builder.add(xv0, poff[p]), f64.as_pointer()), align=8)
                xs = builder.shuffle_vector(builder.insert_element(und, xv, _lir.Constant(i32, 0)), und, splat)
                for q in range(NQ):
                    a2[p][q] = builder.call(fma, [xs, wv[q], a2[p][q]])
        return a2
    rstep = 8 * ez * NQ * KW    # bytes of one kernel row's weights
    if rowloop and KH > 1:
        # kernel row 0 here (its level sum is a2 itself, _row_sum), rows 1 to KH - 1 in a loop over
        # one row's code with a1 += a2 after each: the same operations in the same order
        a1 = row(xc, wc)
        rpre = builder.block
        rloop = fn.append_basic_block("convp_rows")
        rdone = fn.append_basic_block("convp_rows_done")
        builder.branch(rloop)
        builder.position_at_end(rloop)
        u = builder.phi(i64)
        u.add_incoming(c0(1), rpre)
        a1p = [[builder.phi(v8d) for _ in range(NQ)] for _ in range(P)]
        a2 = row(builder.add(xc, builder.mul(u, rowb)), builder.add(wc, builder.mul(u, c0(rstep))))
        a1n = [[builder.fadd(a1p[p][q], a2[p][q]) for q in range(NQ)] for p in range(P)]
        u1 = builder.add(u, c0(1))
        rend = builder.block
        u.add_incoming(u1, rend)
        for p in range(P):
            for q in range(NQ):
                a1p[p][q].add_incoming(a1[p][q], rpre)
                a1p[p][q].add_incoming(a1n[p][q], rend)
        builder.cbranch(builder.icmp_signed("<", u1, c0(KH)), rloop, rdone)
        builder.position_at_end(rdone)
        a1 = a1n
    else:
        a1 = [[zero] * NQ for _ in range(P)]
        for u in range(KH):
            a2 = row(builder.add(xc, builder.mul(c0(u), rowb)), builder.add(wc, c0(rstep * u)))
            for p in range(P):
                for q in range(NQ):
                    a1[p][q] = _row_sum(builder, a1[p][q], a2[p][q], u)
    cend = builder.block
    new0 = [[builder.fadd(a0[p][q], a1[p][q]) for q in range(NQ)] for p in range(P)]
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, cend)
    for p in range(P):
        for q in range(NQ):
            a0[p][q].add_incoming(new0[p][q], cend)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        for q in range(NQ):
            fin = builder.phi(v8d)
            fin.add_incoming(zero, pre)
            fin.add_incoming(new0[p][q], cend)
            fins.append((p, q, fin))
    if not direct:
        for p, q, fin in fins:
            builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (8 * NQ * p + 8 * q))), v8d.as_pointer()),
                          align=8)
        return
    # direct (P == 8): pc != 0 is the address in C of the tile's pixel 0 and channel 0 (8
    # pixels and 8 NQ channels present, pixels 8 bytes apart, channels sco bytes apart): each
    # vector group of 8 pixels by 8 channels transposed in registers, then one store of 8 pixels
    # per channel; pc == 0 stores the tile in pt as above
    pc, sco = args[10], args[11]
    grid = {(p, q): fin for p, q, fin in fins}
    dblk = fn.append_basic_block("convp_direct")
    tblk = fn.append_basic_block("convp_tstore")
    end = fn.append_basic_block("convp_end")
    builder.cbranch(builder.icmp_signed("!=", pc, c0(0)), dblk, tblk)
    builder.position_at_end(dblk)
    for q in range(NQ):
        cols = _transpose8(builder, [grid[(p, q)] for p in range(P)])
        for m in range(8):
            ad = builder.add(pc, builder.mul(c0(8 * q + m), sco))
            builder.store(cols[m], builder.inttoptr(ad, v8d.as_pointer()), align=8)
    builder.branch(end)
    builder.position_at_end(tblk)
    for p, q, fin in fins:
        builder.store(fin, builder.inttoptr(builder.add(pt, c0(8 * (8 * NQ * p + 8 * q))), v8d.as_pointer()), align=8)
    builder.branch(end)
    builder.position_at_end(end)


CONVP_PIX = 4      # output pixels of one row per tile of _convp_ir
CONVP_NQ = 2       # vectors of 8 output channels per tile of _convp_ir
CONVP_TAPS = ((3, 3), (7, 7))   # kernel sizes with a _convp_ir path (resnet's 3 x 3 layers and its stem)
# 7 x 7 (resnet's stem): tiles of 8 pixels, kernel rows 1 to 6 in a loop over one row's code
# (rowloop). Each kernel row's level sum is a chain of 7 fused multiply adds; 16 independent
# chains per tile instead of 8, and a channel's code two rows long instead of seven (measured on
# the Xeon 8488C, 2 threads, the stem's tiles in alternating rounds of one process: 0.182 ms with
# 4 pixels and 7 unrolled rows, 0.151 ms with 8 pixels and the row loop; the 3 x 3 tiles gain
# nothing measurable from either).
CONVP_PIX7 = 8


def _convp_shape(KH, KW):
    """(pixels per tile, rowloop) of _convp_ir's many pixel tiles for a kernel size."""
    return (CONVP_PIX7, True) if (KH, KW) == (7, 7) else (CONVP_PIX, False)


def _outlined(builder, name, nargs, emit, args):
    """A call of the function name(i64 x nargs) of builder's module, whose body emit(builder, args)
    writes (once per module): internal and never inlined, so its registers are allocated on its own.
    Inlined into a large parallel loop body (conv_pad_KxK, conv_blk_KxK), a tile's integer
    addresses were spilled and reloaded at every broadcast load."""
    i64 = _lir.IntType(64)
    m = builder.module
    fn = m.globals.get(name)
    if fn is None:
        fn = _lir.Function(m, _lir.FunctionType(_lir.VoidType(), [i64] * nargs), name)
        fn.linkage = "internal"
        fn.attributes.add("noinline")
        fb = _lir.IRBuilder(fn.append_basic_block("entry"))
        emit(fb, list(fn.args))
        fb.ret_void()
    builder.call(fn, list(args))


def _convp_intrinsic(KH, KW, P, NQ, wf32=False, offs=False, rowloop=False, direct=False):
    tag = f"{'f' if wf32 else ''}{'o' if offs else ''}{'d' if direct else ''}"
    fname = f"truestar_convp{tag}_{KH}x{KW}_{P}x{NQ}{'r' if rowloop else ''}"
    na = 12 if direct else 10

    def body(typingctx):
        return _nt.void(*([_nt.intp] * na)), lambda context, builder, signature, args: (
            _outlined(builder, fname, na, lambda b, a: _convp_ir(b, a, KH, KW, P, NQ, wf32, offs, rowloop, direct),
                      args), context.get_dummy_value())[1]
    name = f"_convp{tag}_{KH}x{KW}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(na))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


# 1 x 1 sizes with _convp_ir tiles for conv_blk_KxK and conv_blkd_KxK alone (a downsample's weight
# in blocks, compiler/conv_rules._cpu_weight_blocks); conv_pad_1x1 keeps its own tiles
CONVP_BLK1 = ((1, 1),)
for _kh, _kw in CONVP_TAPS + CONVP_BLK1:
    _px, _rl = _convp_shape(_kh, _kw)
    globals()[f"_convp_{_kh}x{_kw}"] = _convp_intrinsic(_kh, _kw, _px, CONVP_NQ, rowloop=_rl)
    globals()[f"_convpf_{_kh}x{_kw}"] = _convp_intrinsic(_kh, _kw, _px, CONVP_NQ, True, rowloop=_rl)
    globals()[f"_convpfo_{_kh}x{_kw}"] = _convp_intrinsic(_kh, _kw, CONVP_PIX, CONVP_NQ, True, True)
    if _px == 8:
        globals()[f"_convpd_{_kh}x{_kw}"] = _convp_intrinsic(_kh, _kw, _px, CONVP_NQ, rowloop=_rl, direct=True)
del _kh, _kw, _px, _rl


@numba.njit(inline="always")
def convp_ok(nr, KH, KW):
    """Whether a padded float32 convolution of nr output pixels (all images) takes the many pixel
    tiles (_convp_ir): more than 32 pixels (fewer take the window copy tiles) and a kernel size of
    CONVP_TAPS. Callers also check _vec_ok and _fits_f32(padval)."""
    return nr > 32 and ((KH == 3 and KW == 3) or (KH == 7 and KW == 7))


@numba.njit(inline="always")
def convb_ok(nr, KH, KW):
    """Whether conv_blk_KxK and conv_blkd_KxK take the many pixel tiles (_convp_ir): more than 32
    output pixels and a 3 x 3 or 1 x 1 kernel (CONVB_TAPS)."""
    return nr > 32 and ((KH == 3 and KW == 3) or (KH == 1 and KW == 1))


WALIGN = 64   # bytes: the boundary of the float64 weight block copies the tiles load as 64 byte vectors


@numba.njit(inline="always")
def _empty64(n):
    """n float64 values (uninitialized) from a WALIGN byte boundary: a view of a buffer of
    WALIGN // 8 - 1 values more. numba aligns its arrays to 32 bytes, so half of them put every 64
    byte vector the tiles load from a weight block copy across two cache lines: two loads each
    (measured on the Xeon 8488C, 2 threads, the 3 x 3 tiles of resnet18's layer1 and layer2 shapes
    in alternating rounds: 0.19 ms on blocks 8 to 48 bytes off the boundary, 0.15 to 0.16 ms on
    blocks at it). The addresses change, never a value."""
    raw = np.empty(n + WALIGN // 8 - 1)
    k = ((WALIGN - np.int64(raw.ctypes.data) % WALIGN) % WALIGN) // 8
    return raw[k:k + n]


@numba.njit(inline="always")
def _padcopy(x, xp, ph, pw, padval):
    """xp[n, c, i, j] = x[n, c, i - ph, j - pw] as a float64, padval outside the input: the window
    values of every output pixel (xp spans the rows and columns the windows reach)."""
    NB, Ci, H, W = x.shape
    Hp, Wp = xp.shape[2], xp.shape[3]
    for t in numba.prange(NB * Ci):
        nn = t // Ci
        c = t % Ci
        for i in range(Hp):
            h = i - ph
            inh = 0 <= h < H
            for j in range(Wp):
                w = j - pw
                xp[nn, c, i, j] = x[nn, c, h, w] if (inh and 0 <= w < W) else padval


@numba.njit(inline="always")
def _padcopy1(x, xp, sh, sw, ph, pw, padval):
    """The padded copy of a 1 x 1 convolution: xp[n, c, i, j] = x[n, c, i sh - ph, j sw - pw] as a
    float64, padval outside the input, the values its output pixels read and no others (a stride 2
    downsample reads a quarter of its input); the tiles then step 1 row and 1 column per pixel."""
    NB, Ci, H, W = x.shape
    Hp, Wp = xp.shape[2], xp.shape[3]
    for t in numba.prange(NB * Ci):
        nn = t // Ci
        c = t % Ci
        for i in range(Hp):
            h = i * sh - ph
            inh = 0 <= h < H
            for j in range(Wp):
                w = j * sw - pw
                xp[nn, c, i, j] = x[nn, c, h, w] if (inh and 0 <= w < W) else padval


_CONVP_SRC = '''
@numba.njit(inline="always")
def _convp_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """A padded float32 convolution of many output pixels through _convp_ir: the padded float64
    input copy, the weights widened to float64 once in blocks of 8 CONVP_NQ output channels (the
    channels after O zero: their lanes are computed and never stored), _convp_shape's pixels of a
    row per tile. Callers check convp_ok, _vec_ok and _fits_f32(padval)."""
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    xp = np.empty((NB, Ci, (OH - 1) * sh + (KH - 1) * dh + 1, (OW - 1) * sw + (KW - 1) * dw + 1))
    _padcopy(x, xp, ph, pw, padval)
    MB = 8 * CONVP_NQ
    nbk = (O + MB - 1) // MB
    wb = _empty64(nbk * Ci * KH * KW * MB).reshape((nbk, Ci, KH * KW, MB))
    for f in numba.prange(nbk * Ci):
        b = f // Ci
        c = f % Ci
        o0 = b * MB
        no = min(MB, O - o0)
        for u in range(KH):
            for v in range(KW):
                for m in range(no):
                    wb[b, c, u * KW + v, m] = wt[o0 + m, c, u, v]
                for m in range(no, MB):
                    wb[b, c, u * KW + v, m] = 0.0
    _convp_tiles_{K}(xp, C, sh, sw, dh, dw, np.int64(wb.ctypes.data), wb.strides[0], wb.strides[1], nbk, False)
    _keep(xp)
    _keep(wb)
'''
_CONVP_TILES_SRC = '''
@numba.njit(inline="always")
def _convp_tiles_{K}(xp, C, sh, sw, dh, dw, pwb, sb, sc, nbk, f32w):
    """The tiles of _convp_ir over the padded float64 copy xp: nbk weight blocks of 8 CONVP_NQ
    output channels at address pwb (block stride sb, channel stride sc, in bytes; float64, or the
    lowering's float32 blocks when f32w), _convp_shape's pixels of a row per tile, each tile's pixels
    and channels stored in C. Its caller keeps xp and the weight alive."""
    NB, Ci = xp.shape[0], xp.shape[1]
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    MB = 8 * CONVP_NQ
    LP = {LP}
    nwb = (OW + LP - 1) // LP
    nt = NB * OH * nwb
    pxb = np.int64(xp.ctypes.data)   # xp is read through this address only: the caller's _keep(xp)
    sxn, sxc, sxh = xp.strides[0], xp.strides[1], xp.strides[2]
    for f in numba.prange(nt * nbk):
        ti = f % nt                  # pixels fastest: one thread's range reads the same weights
        b = f // nt
        ow0 = (ti % nwb) * LP
        t2 = ti // nwb
        oh = t2 % OH
        nn = t2 // OH
        npx = min(LP, OW - ow0)
        o0 = b * MB
        no = min(MB, O - o0)
        T = np.empty((LP, MB))
        xb = pxb + nn * sxn + oh * sh * sxh + ow0 * sw * 8
        if f32w:
            _convpf_{K}(Ci, xb, sxc, sxh * dh, 8 * dw, 8 * sw, npx, np.int64(T.ctypes.data), pwb + b * sb, sc)
        else:
            _convp_{K}(Ci, xb, sxc, sxh * dh, 8 * dw, 8 * sw, npx, np.int64(T.ctypes.data), pwb + b * sb, sc)
        for m in range(no):
            for z in range(npx):
                C[nn, o0 + m, oh, ow0 + z] = T[z, m]
'''
# 8 pixel tiles (_convp_shape) store a full tile in C from registers (_convp_ir direct) instead of
# the scalar copy of T (measured on the Xeon 8488C, 2 threads, alternating rounds of one process:
# the stem's conv 0.215 ms with the copy, 0.169 ms without)
_CONVP_SCALAR = ("            _convp_{K}(Ci, xb, sxc, sxh * dh, 8 * dw, 8 * sw, npx, np.int64(T.ctypes.data), "
                 "pwb + b * sb, sc)\n        for m in range(no):")
_CONVP_DIRECT = """            full = npx == LP and no == MB and C.strides[3] == 8
            pcd = pc0 + nn * C.strides[0] + o0 * C.strides[1] + oh * C.strides[2] + ow0 * 8 if full else 0
            _convpd_{K}(Ci, xb, sxc, sxh * dh, 8 * dw, 8 * sw, npx, np.int64(T.ctypes.data), pwb + b * sb, sc, pcd,
                        C.strides[1])
        for m in range(0 if full else no):"""
for _kh, _kw in CONVP_BLK1:
    exec(_CONVP_TILES_SRC.replace("{LP}", str(_convp_shape(_kh, _kw)[0])).replace("{K}", f"{_kh}x{_kw}"), globals())
for _kh, _kw in CONVP_TAPS:
    _src = _CONVP_TILES_SRC.replace("{LP}", str(_convp_shape(_kh, _kw)[0]))
    if _convp_shape(_kh, _kw)[0] == 8:
        assert _src.count(_CONVP_SCALAR) == 1
        _src = _src.replace(_CONVP_SCALAR, _CONVP_DIRECT)
        _src = _src.replace("        if f32w:\n", "        full = False\n        if f32w:\n")
        _src = _src.replace(
            "    sxn, sxc, sxh = xp.strides[0], xp.strides[1], xp.strides[2]\n",
            "    sxn, sxc, sxh = xp.strides[0], xp.strides[1], xp.strides[2]\n    pc0 = np.int64(C.ctypes.data)\n")
    exec(_src.replace("{K}", f"{_kh}x{_kw}"), globals())
    exec(_CONVP_SRC.replace("{K}", f"{_kh}x{_kw}"), globals())
del _kh, _kw, _src


@numba.njit(inline="always")
def convch_mode(nr, O, KH, KW, swo, swc, swu, swv, isz):
    """Which channel lane tile a convolution of nr output pixels (all images) and O output channels
    takes: 0 none; 1 _convch_ir (weight rows wt[o] contiguous along (c, u, v)); 2 _convo_ir (the
    output channel contiguous, at least 8 CONVO_NQ channels). Both need at most 32 pixels and more
    channels (the deep layers of a CNN at batch 1), a kernel size of CONVCH_TAPS and float32
    weights (isz 4). Callers also check _vec_ok and _fits_f32(padval)."""
    if not (nr <= 32 and nr < O and isz == 4 and ((KH == 1 and KW == 1) or (KH == 3 and KW == 3))):
        return 0
    if swo == 4 and O >= 8 * CONVO_NQ and swc % 4 == 0 and swu % 4 == 0 and swv % 4 == 0:
        return 2
    if swv == 4 and swu == 4 * KW and swc == 4 * KH * KW and swo % 4 == 0:
        return 1
    return 0


@numba.njit(inline="always")
def _wincopy(x, xc, KH, KW, OH, OW, sh, sw, ph, pw, dh, dw, padval):
    """The float64 window copy of the channel lane tiles: xc[b, (c, u, v), l] is the input value
    under tap (u, v) of channel c for output pixel b LP + l (pixels in (image, row, column)
    order), padval outside the input, 0.0 in the lanes after the last pixel (never stored). The
    pixel's block and lane are counted along the loops, so no division per element (the loop of
    divisions cost 0.18 of resnet18's 0.5 ms layer3 conv on the Xeon 8488C, 2 threads)."""
    NB, Ci, H, W = x.shape
    npc, R, LP = xc.shape
    for rr in numba.prange(R):
        v = rr % KW
        t = rr // KW
        u = t % KH
        c = t // KH
        b = 0
        ln = 0
        for nn in range(NB):
            for oh in range(OH):
                h = oh * sh + u * dh - ph
                inh = 0 <= h < H
                for ow in range(OW):
                    w = ow * sw + v * dw - pw
                    xc[b, rr, ln] = x[nn, c, h, w] if (inh and 0 <= w < W) else padval
                    ln += 1
                    if ln == LP:
                        ln = 0
                        b += 1
        while b < npc:
            xc[b, rr, ln] = 0.0
            ln += 1
            if ln == LP:
                ln = 0
                b += 1


_CONVCH_SRC = '''
@numba.njit(inline="always")
def _convch_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval, mode):
    """A convolution of few output pixels through _convch_ir (mode 1) or _convo_ir (mode 2): the
    window copy of _convwide_run (float64 values, padval outside the input), output channels in
    the vector lanes, CONVCH_PIX pixels per tile. Callers check convch_mode, _vec_ok and
    _fits_f32(padval)."""
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    nr = NB * OH * OW
    LP = CONVO_PIX if mode == 2 else CONVCH_PIX
    npad = ((nr + LP - 1) // LP) * LP
    R = Ci * KH * KW
    npc = npad // LP
    xc = np.empty((npc, R, LP))      # pixel blocks of LP, each [R, LP]: a tile reads its block in order
    _wincopy(x, xc, KH, KW, OH, OW, sh, sw, ph, pw, dh, dw, padval)
    pxb = np.int64(xc.ctypes.data)   # read through this address only: _keep(xc) below
    MB = 8 * CONVO_NQ if mode == 2 else 8
    nob = O // MB if mode == 2 else (O + MB - 1) // MB   # mode 2: the tail channels below
    pwb = np.int64(wt.ctypes.data)
    swo, swc, swu, swv = wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3]
    for f in numba.prange(nob * npc):
        pc = (f % npc) * LP          # pixels fastest: one thread's range reads the same weights
        o0 = (f // npc) * MB
        no = min(MB, O - o0)
        T = np.empty((LP, MB))
        if mode == 2:
            _convo_{K}(Ci, pxb + 8 * R * pc, LP, np.int64(T.ctypes.data), pwb + o0 * swo, swc, swu, swv)
        else:
            _convch_{K}(Ci, pxb + 8 * R * pc, LP, np.int64(T.ctypes.data), pwb + o0 * swo, swo, no)
        for z in range(min(LP, nr - pc)):
            px = pc + z
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            for m in range(no):
                C[nn, o0 + m, oh, ow] = T[z, m]
    ot = nob * MB
    if mode == 2 and ot < O:
        # the last O % MB channels (a vector load would read past the weights): the same nested sums
        # one element at a time; the product of a window value and a widened float32 is exact, so
        # its multiply then add has the bits of the tile's fused multiply add
        for f in numba.prange((O - ot) * nr):
            o = ot + f // nr
            px = f % nr
            a0 = 0.0
            for c in range(Ci):
                a1 = 0.0
                for u in range(KH):
                    a2 = 0.0
                    for v in range(KW):
                        a2 += xc[px // LP, (c * KH + u) * KW + v, px % LP] * np.float64(wt[o, c, u, v])
                    a1 += a2
                a0 += a1
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            C[nn, o, oh, ow] = a0
    _keep(xc)
'''
for _kh, _kw in CONVCH_TAPS:
    exec(_CONVCH_SRC.replace("{K}", f"{_kh}x{_kw}"), globals())
del _kh, _kw


def _conv_intrinsic(KH, KW, P, pad, fused=False, f64ops=False):
    n = 12 + 3 * P

    def body(typingctx):
        sig = _nt.void(*([_nt.intp] * 8 + [_nt.float64] + [_nt.intp] * (n - 9)))
        return sig, lambda context, builder, signature, args: (
            _conv_ir(builder, list(args), KH, KW, P, pad, fused, f64ops), context.get_dummy_value())[1]
    name = f"_conv_{('padf' if fused else 'pad') if pad else 'plain'}{'d' if f64ops else ''}_{KH}x{KW}_p{P}"
    params = ", ".join(f"a{i}" for i in range(n))
    ns = {"body": body}
    # numba types an intrinsic by its named parameters (no *args)
    exec(f"def {name}(typingctx, {params}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


CONV_TAPS = ((1, 1), (3, 3), (5, 5), (7, 7))   # kernel sizes with register tiles
for _kh, _kw in CONV_TAPS:
    for _pad in (True, False):
        for _p in (1, 2):
            globals()[f"_conv_{'pad' if _pad else 'plain'}_{_kh}x{_kw}_p{_p}"] = _conv_intrinsic(_kh, _kw, _p, _pad)
            globals()[f"_conv_padf_{_kh}x{_kw}_p{_p}"] = _conv_intrinsic(_kh, _kw, _p, True, True)
            globals()[f"_conv_{'pad' if _pad else 'plain'}d_{_kh}x{_kw}_p{_p}"] = \
                _conv_intrinsic(_kh, _kw, _p, _pad, f64ops=True)
del _kh, _kw, _pad, _p

# float64 operands (a program compiled in float64): the same pixel pair tiles with float64 loads,
# multiply then add (_conv_ir f64ops). _ctile_<mode>_<K> picks them from x's dtype when numba types
# the call; float32 operands keep _conv_tile_<mode>_<K> (fused tiles where the products are exact).
_CTILE_SRC = """
def _ctile_{M}_{K}(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1):
    _conv_tile_{M}_{K}(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)


@overload(_ctile_{M}_{K})
def _ctile_{M}_{K}_impl(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1):
    if x.dtype == _nt.float64:
        def f64(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1):
            if two:
                _conv_{M}d_{K}_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
            else:
                _conv_{M}d_{K}_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)
        return f64

    def f32(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1):
        _conv_tile_{M}_{K}(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    return f32
"""


def _vec_ok_cv(x, wt, C):
    """Whether conv_pad_KxK / conv_plain_KxK take the pixel pair tiles (_conv_ir): float32 or float64
    x and weight of one dtype, float64 C; decided at typing. The few pixel and window copy tiles
    (_convwide_ir, _convT_ir) keep _vec_ok, float32 only."""
    return False


@overload(_vec_ok_cv)
def _vec_ok_cv_impl(x, wt, C):
    ok = x.dtype == wt.dtype and x.dtype in (_nt.float32, _nt.float64) and C.dtype == _nt.float64
    return (lambda x, wt, C: True) if ok else (lambda x, wt, C: False)


@numba.njit(inline="always")
def _conv_tile_pad_1x1(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if _fits_f32(padval):     # exact products: fused multiply adds, the same bits
        if two:
            _conv_padf_1x1_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
        else:
            _conv_padf_1x1_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)
    elif two:
        _conv_pad_1x1_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_pad_1x1_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _conv_tile_plain_1x1(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if two:
        _conv_plain_1x1_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_plain_1x1_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _convT_tile_1x1(four, Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3):
    if four:
        _convT_1x1_m4(Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3)
    else:
        _convT_1x1_m1(Ci, swc, swu, swv, pxc, npad, pt, pw0)


@numba.njit(inline="always")
def _conv_tile_pad_3x3(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if _fits_f32(padval):     # exact products: fused multiply adds, the same bits
        if two:
            _conv_padf_3x3_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
        else:
            _conv_padf_3x3_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)
    elif two:
        _conv_pad_3x3_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_pad_3x3_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _conv_tile_plain_3x3(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if two:
        _conv_plain_3x3_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_plain_3x3_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _convT_tile_3x3(four, Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3):
    if four:
        _convT_3x3_m4(Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3)
    else:
        _convT_3x3_m1(Ci, swc, swu, swv, pxc, npad, pt, pw0)


@numba.njit(inline="always")
def _conv_tile_pad_5x5(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if _fits_f32(padval):     # exact products: fused multiply adds, the same bits
        if two:
            _conv_padf_5x5_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
        else:
            _conv_padf_5x5_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)
    elif two:
        _conv_pad_5x5_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_pad_5x5_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _conv_tile_plain_5x5(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if two:
        _conv_plain_5x5_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_plain_5x5_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _convT_tile_5x5(four, Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3):
    if four:
        _convT_5x5_m4(Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3)
    else:
        _convT_5x5_m1(Ci, swc, swu, swv, pxc, npad, pt, pw0)


@numba.njit(inline="always")
def _conv_tile_pad_7x7(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if _fits_f32(padval):     # exact products: fused multiply adds, the same bits
        if two:
            _conv_padf_7x7_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
        else:
            _conv_padf_7x7_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)
    elif two:
        _conv_pad_7x7_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_pad_7x7_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _conv_tile_plain_7x7(two, Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1,
                  hb1, wb1):
    if two:
        _conv_plain_7x7_p2(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0, px1, hb1, wb1)
    else:
        _conv_plain_7x7_p1(Ci, H, W, sxc, sxh, sxw, dh, dw, padval, pwj, O, pt, px0, hb0, wb0)


@numba.njit(inline="always")
def _convT_tile_7x7(four, Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3):
    if four:
        _convT_7x7_m4(Ci, swc, swu, swv, pxc, npad, pt, pw0, pw1, pw2, pw3)
    else:
        _convT_7x7_m1(Ci, swc, swu, swv, pxc, npad, pt, pw0)

@numba.njit(inline="never")
def _keep(a):
    """A use of an array read only through its integer address (register tiles): numba frees an
    array after the last use it can see, so without this the buffer was freed before the loop
    that reads it (tests/test_dynamic_shapes.py saw NaN from reused memory)."""
    return a.size


PAIR_GROUP = 8  # pixel pairs per task of the padded conv's pixel pair tiles on large images


@numba.njit(inline="always")
def pair_group(OH, OW):
    """Pixel pairs per task of the padded conv's pixel pair tiles: PAIR_GROUP when a channel of the
    output spans 256 pixels or more (2 KiB of float64), else 1."""
    return PAIR_GROUP if OH * OW >= 256 else 1


WIDE_GROUP = 8  # blocks of VEC_COLS rows of A per task of the swapped roles (one widened weight block)


@numba.njit(cache=True)
def _swap_wide(A, B, C, nr):
    """Whether contract swaps the roles over float64 copies of both operands: one [K, N] block of
    B with contiguous k and strided columns (a linear layer's [out, in] weight), at least
    VEC_COLS rows, register tile operands and a C with contiguous columns."""
    if not _vec_ok_mm(A, B, C) or nr < VEC_COLS or C.strides[1] != 8:
        return False
    if B.shape[4] <= 1 or B.strides[4] == B.itemsize or B.strides[3] != A.itemsize:
        return False
    for d in range(3):
        if B.strides[d] != 0 and A.shape[d] != 1:
            return False
    return True


@numba.njit(cache=True)
def narrow_b(A, B, C, nr):
    """Whether contract takes its narrow form: the swapped roles' layout (_swap_wide, a linear
    layer's [out, in] weight) with at most NARROW_N columns (a classifier head). The weight's N rows
    are copied once as the columns of a [K, NARROW_N] float64 block and each register tile takes
    NARROW_ROWS rows of A across all the columns, so no copy of A with its rows as columns is made
    (for N = 10 that copy and its tiles, six weight rows wide, cost more than the products)."""
    return B.shape[4] <= NARROW_N and _swap_wide(A, B, C, nr)


@numba.njit(cache=True)
def direct_b(A, B, C):
    """Whether contract's vector form reads B from float64 column panels (and float32 rows of A
    widened once) instead of the copy Bc: register tiles, contiguous columns of B and N a multiple
    of VEC_COLS, so every column chunk of a tile is a full register tile and the scalar form (the
    copy's only reader) never runs. A backward matmul of a linear layer takes it twice: dX = dY W
    (W [out, in] read as [K, N]) and dW = dY^T X."""
    item = B.itemsize
    N = B.shape[4]
    return (_vec_ok_mm(A, B, C) and (B.strides[4] == item or N <= 1) and N % VEC_COLS == 0
            and B.strides[3] % item == 0 and C.strides[1] == 8 and A.strides[3] % A.itemsize == 0)


def _crow(X, addr, n):
    """The n elements at address addr as a C contiguous vector of X's dtype."""
    return None


@overload(_crow)
def _crow_impl(X, addr, n):
    if X.dtype == _nt.float64:
        return lambda X, addr, n: numba.carray(_pf64(addr), (n,))
    return lambda X, addr, n: numba.carray(_pf32(addr), (n,))


@numba.njit(inline="always")
def _boff(B, mode, p0, p1, p2, e1, e2, K, N, nct):
    """Byte offset of block [p0, p1, p2] of B: mode 0 in its copy Bc, 2 in its float64 column
    panels Bp."""
    if mode == 2:
        return 8 * ((((p0 * e1 + p1) * e2 + p2) * nct) * K * TILE_COLS)
    return B.itemsize * ((((p0 * e1 + p1) * e2 + p2) * K) * N)


@numba.njit(cache=True)
def _at_block(A, At, q0, nr, c):
    """Block c of contract's swapped roles copy At [nmc, K, VEC_COLS] of rows q0 .. q0 + nr of A:
    rows VEC_COLS * (c % nmc) on, k 32 * (c // nmc) on (32 k at most), each row widened to
    float64 as a column of its block (columns past nr are 0.0)."""
    R0, R1, R2, K = A.shape
    isz = A.itemsize
    nmc = At.shape[0]
    mb = c % nmc
    ib = mb * VEC_COLS
    ie = min(ib + VEC_COLS, nr)
    kb = (c // nmc) * 32
    ke = min(kb + 32, K)
    Ab = At[mb]
    i0 = ib
    if isz == 4 and A.strides[3] == 4:
        # float32 rows with contiguous k: blocks of 8 rows (one run of the last row axis,
        # so a uniform row stride) by 8 k are transposed and widened in registers (_tr8);
        # the same values, written 8 at a time (one element at a time measured 0.9 ns
        # per element, 0.035 ms of a 64 x 1024 A on 2 threads)
        pab = np.int64(At.ctypes.data) + 8 * mb * K * VEC_COLS
        k8 = kb + ((ke - kb) // 8) * 8
        while i0 + 8 <= ie:
            r = q0 + i0
            if r % R2 + 8 > R2:
                break
            t = r // R2
            ps = np.int64(A.ctypes.data) + (t // R1) * A.strides[0] + (t % R1) * A.strides[1] \
                + (r % R2) * A.strides[2]
            for k in range(kb, k8, 8):
                _tr8(ps + 4 * k, A.strides[2], pab + 8 * (k * VEC_COLS + i0 - ib), 8 * VEC_COLS)
            for v in range(8):
                Ar = A[t // R1, t % R1, r % R2 + v]
                for k in range(k8, ke):
                    Ab[k, i0 - ib + v] = Ar[k]
            i0 += 8
    for i in range(i0, ie):
        r = q0 + i
        t = r // R2
        Ar = A[t // R1, t % R1, r % R2]
        for k in range(kb, ke):
            Ab[k, i - ib] = Ar[k]
    for k in range(kb, ke):
        for i in range(ie - ib, VEC_COLS):
            Ab[k, i] = 0.0


@numba.njit(cache=True)
def _wide_task(A, B, C, nr, At, W, T, f, nmg):
    """Task f of contract's swapped roles: WIDE_ROWS rows of the weight from row WIDE_ROWS * (f //
    nmg) widened into W (rows past N are 0.0, dropped), then its WIDE_GROUP blocks of At (group f %
    nmg) against them, the results into C (T holds a tail tile's results)."""
    K = A.shape[3]
    N = B.shape[4]
    nmc = At.shape[0]
    Bs = B[0, 0, 0]         # [K, N]: k contiguous, one row of the weight per column
    pB = np.int64(B.ctypes.data)
    sw = B.strides[4]
    K8 = (K // 8) * 8       # widened eight at a time (_wd), the rest one by one
    pat = np.int64(At.ctypes.data)
    pc0 = np.int64(C.ctypes.data)
    scr = C.strides[0] // 8
    pwb = np.int64(W.ctypes.data)
    pt = np.int64(T.ctypes.data)
    n0 = (f // nmg) * WIDE_ROWS
    g0 = (f % nmg) * WIDE_GROUP
    nn = min(WIDE_ROWS, N - n0)
    for v in range(nn):
        _wd(A, pB + (n0 + v) * sw, pwb + 8 * v * K, K8)
        for k in range(K8, K):
            W[v, k] = Bs[k, n0 + v]
    for v in range(nn, WIDE_ROWS):
        for k in range(K):
            W[v, k] = 0.0
    for mb in range(g0, min(g0 + WIDE_GROUP, nmc)):
        m0 = mb * VEC_COLS
        if nn == WIDE_ROWS and m0 + VEC_COLS <= nr:
            # a full tile stores its results in their places in C (_store_t: transposed
            # in registers); copying them out of T one by one took 0.05 ms of the
            # 64 x 1024 x 1024 product on 2 threads
            _twc(A, pwb, pat + 8 * mb * K * VEC_COLS, pc0 + 8 * (m0 * scr + n0), K,
                 pB + (n0 + WIDE_ROWS) * sw, sw, scr)
            continue
        _tw(A, pwb, pat + 8 * mb * K * VEC_COLS, pt, K, pB + (n0 + WIDE_ROWS) * sw, sw)
        for u in range(min(VEC_COLS, nr - m0)):
            for v in range(nn):
                C[m0 + u, n0 + v] = T[v, u]


@numba.njit(inline="always")
def _brow(B, r, R1, R2):
    """Byte offset of the [K, N] block of B that flattened row r reads."""
    t = r // R2
    return (t // R1) * B.strides[0] + (t % R1) * B.strides[1] + (r % R2) * B.strides[2]


@numba.njit(cache=True)
def mvw_groups(B, q0, nr):
    """(gs, ng): the row groups of contract's wide float32 form, local rows gs[g] .. gs[g + 1]
    (nr after the last). MVW_R consecutive rows that read the same weight rows (B's stride is 0 on
    the row axes they differ in: the query heads of one key head in attention scores) form one
    group, which _mvw4 runs with each weight block loaded and transposed once; other rows are
    groups of one."""
    R1, R2 = B.shape[1], B.shape[2]
    gs = np.empty(max(nr, 1), np.int64)
    ng = 0
    rl = 0
    while rl < nr:
        gs[ng] = rl
        ng += 1
        n1 = 1
        if rl + MVW_R <= nr:
            n1 = MVW_R
            o0 = _brow(B, q0 + rl, R1, R2)
            for v in range(1, MVW_R):
                if _brow(B, q0 + rl + v, R1, R2) != o0:
                    n1 = 1
                    break
        rl += n1
    return gs, ng


@numba.njit(inline="always")
def _mvw_task(B, C, paw, gs, ng, nr, nb8, sbn, q0, K, f):
    """Task f of contract's wide float32 form: row group f // nb8 (rows gs[g] .. gs[g + 1], one
    row or MVW_R), column block f % nb8."""
    R1, R2 = B.shape[1], B.shape[2]
    g = f // nb8
    rl = gs[g]
    n1 = (gs[g + 1] if g + 1 < ng else nr) - rl
    j0 = (f % nb8) * 8
    pb_ = np.int64(B.ctypes.data) + _brow(B, q0 + rl, R1, R2) + j0 * B.strides[4]
    pc_ = np.int64(C.ctypes.data) + rl * C.strides[0] + 8 * j0
    if n1 == MVW_R:
        _mvw4(paw + 8 * K * rl, pb_, sbn, pc_, K, C.strides[0])
    else:
        _mvw(paw + 8 * K * rl, pb_, sbn, pc_, K)


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_contract(A, B, C, q0, nr):
    """Rows q0 .. q0 + nr of the flattened rows of A (row r is [r0, r1, r2], r2 fastest) into
    C[r - q0, n] (C is [nr or more, N] float64)."""
    R0, R1, R2, K = A.shape
    N = B.shape[4]
    item = B.itemsize
    cols_contiguous = B.strides[4] == item or N <= 1
    vec = _vec_ok_mm(A, B, C)
    isz = A.itemsize        # 4 or 8 where vec holds (A and B share the dtype)
    by_row = B.strides[0] != 0 or B.strides[1] != 0 or B.strides[2] != 0
    if not cols_contiguous and (nr < TILE_ROWS or (by_row and nr <= MVW_ROWS)) and mv_wide(A, B, C, nr):
        # float32 operands: each row of A widened once (exact) into Aw, then blocks of 8 columns
        # by _mvw_ir, one contiguous range of blocks per thread (a thread streams its own part of
        # the weight in order); the columns past the last full block by the plain loop. Every
        # column is the same sum: from 0.0, k in order, one fma of the widened values per k.
        Aw = np.empty((nr, K))
        for rl in range(nr):
            r = q0 + rl
            t = r // R2
            Ar = A[t // R1, t % R1, r % R2]
            for k in range(K):
                Aw[rl, k] = _wide(Ar[k])
        paw = np.int64(Aw.ctypes.data)
        nb8 = N // 8
        # groups of MVW_R rows on the same weight rows run as one task per column block (_mvw4)
        gs, ng = mvw_groups(B, q0, nr)
        ntask = ng * nb8
        nth = max(1, min(_iget_num_threads(), ntask))
        sbn = B.strides[4] // 4
        if nr * nb8 * 8 * K <= MVW_SERIAL:
            for f in range(ntask):
                _mvw_task(B, C, paw, gs, ng, nr, nb8, sbn, q0, K, f)
        else:
            for th in numba.prange(nth):
                for f in range(th * ntask // nth, (th + 1) * ntask // nth):
                    _mvw_task(B, C, paw, gs, ng, nr, nb8, sbn, q0, K, f)
        for rl in range(nr):
            r = q0 + rl
            t = r // R2
            r0 = t // R1
            r1 = t % R1
            r2 = r % R2
            for jj in range(nb8 * 8, N):
                a = 0.0
                for k in range(K):
                    a += Aw[rl, k] * _wide(B[r0, r1, r2, k, jj])
                C[rl, jj] = a
        _keep(Aw)
        return
    if cols_contiguous or nr >= TILE_ROWS:
        # vector form over a copy of the distinct [K, N] blocks of B (an axis B does not index
        # keeps size 1 in the copy)
        e0 = R0 if B.strides[0] != 0 else 1
        e1 = R1 if B.strides[1] != 0 else 1
        e2 = R2 if B.strides[2] != 0 else 1
        nkb = (K + 31) // 32
        # one block of B with contiguous k (a linear layer's [out, in] weight): the roles swap.
        # Row n of B is the scalar side of a register tile and a copy of A with its rows as
        # columns the vector side, so the small operand is copied instead of the weight. Each
        # element is the same: a product is the same either way round, and k runs in order.
        nm = 0
        if narrow_b(A, B, C, nr):
            # narrow form: each task copies the weight's rows as the columns of its own Wn
            # [K, NARROW_N] (float64: widening a float32 is exact; columns past N are 0.0 and their
            # results dropped) and runs NARROW_GROUP register tiles on it, each over NARROW_ROWS
            # rows of A widened into Aw (rows past nr are 0.0, dropped) and every k. A copy made
            # by one core and read by the other measured slower than a copy per task (each tile
            # pulled the whole block across cores). Each element is the same: the product of the
            # same two values, k in order, from 0.0.
            Bs = B[0, 0, 0]
            K8 = (K // 8) * 8       # widened eight at a time (_wd), the rest one by one
            ntl = (nr + NARROW_ROWS - 1) // NARROW_ROWS
            for g in numba.prange((ntl + NARROW_GROUP - 1) // NARROW_GROUP):
                Wn = np.empty((K, NARROW_N))
                for k in range(K):      # row by row: each row of Wn is written whole
                    for n in range(N):
                        Wn[k, n] = _wide(Bs[k, n])
                    for n in range(N, NARROW_N):
                        Wn[k, n] = 0.0
                pwn = np.int64(Wn.ctypes.data)
                Aw = np.empty((NARROW_ROWS, K))
                paw = np.int64(Aw.ctypes.data)
                T = np.empty((NARROW_ROWS, NARROW_N))
                for m0 in range(g * NARROW_GROUP * NARROW_ROWS, min((g + 1) * NARROW_GROUP, ntl) * NARROW_ROWS,
                                NARROW_ROWS):
                    nv = min(NARROW_ROWS, nr - m0)
                    for v in range(nv):
                        r = q0 + m0 + v
                        t = r // R2
                        Ar = A[t // R1, t % R1, r % R2]
                        k1 = 0
                        if A.strides[3] == isz:
                            _wd(A, np.int64(A.ctypes.data) + (t // R1) * A.strides[0] + (t % R1) * A.strides[1]
                                + (r % R2) * A.strides[2], paw + 8 * v * K, K8)
                            k1 = K8
                        for k in range(k1, K):
                            Aw[v, k] = _wide(Ar[k])
                    for v in range(nv, NARROW_ROWS):
                        for k in range(K):
                            Aw[v, k] = 0.0
                    _tn(A, paw, pwn, np.int64(T.ctypes.data), K, 8 * K)
                    for v in range(nv):
                        for n in range(N):
                            C[m0 + v, n] = T[v, n]
                _keep(Aw)   # Aw and Wn are read through their addresses only: keep them alive
                _keep(Wn)
            return
        if _swap_wide(A, B, C, nr):
            # Both sides are float64 copies (widening a float32 is exact, so every product and
            # sum is the one of the float32 loads): At holds A's rows as columns in blocks of
            # VEC_COLS ([block, k, column], each block contiguous; columns past nr are 0.0 and
            # their results are dropped), and each task widens WIDE_ROWS rows of the weight once
            # into W [row, k] (rows past N are 0.0, dropped) and runs its blocks of At against it.
            nm = nr
            nmc = (nr + VEC_COLS - 1) // VEC_COLS
            nnb = (N + WIDE_ROWS - 1) // WIDE_ROWS
            nmg = (nmc + WIDE_GROUP - 1) // WIDE_GROUP
            if nmg == 1 and nnb > 1:
                # at most WIDE_GROUP blocks of rows (one widened weight block serves them all): one
                # chunk of consecutive tasks per thread, each with its own At, W and T. A shared At
                # built by both threads made each thread read the other's half from the other core
                # (and took a parallel region of its own), and an allocation per task cost more than
                # the copies hold; At is VEC_COLS * WIDE_GROUP rows at most, built again per thread
                nth = max(1, min(_iget_num_threads(), nnb))
                for ch in numba.prange(nth):
                    At = np.empty((nmc, K, VEC_COLS))
                    for c in range(nmc * nkb):
                        _at_block(A, At, q0, nr, c)
                    W = np.empty((WIDE_ROWS, K))
                    T = np.empty((WIDE_ROWS, VEC_COLS))
                    for f in range(ch * nnb // nth, (ch + 1) * nnb // nth):
                        _wide_task(A, B, C, nr, At, W, T, f, 1)
            else:
                At = np.empty((nmc, K, VEC_COLS))
                for c in numba.prange(nmc * nkb):
                    _at_block(A, At, q0, nr, c)
                for f in numba.prange(nnb * nmg):
                    W = np.empty((WIDE_ROWS, K))
                    T = np.empty((WIDE_ROWS, VEC_COLS))
                    _wide_task(A, B, C, nr, At, W, T, f, nmg)
        if nm == nr:
            return
        # B packed instead of the copy Bc (direct_b: contiguous columns, every tile column chunk a
        # full register tile, so the scalar form below, the only reader of the copy, never runs):
        # float64 column panels of TILE_COLS columns, each K x TILE_COLS contiguous. A weight row
        # is 4 KiB for 1024 columns, and one tile's column chunk at that stride maps every k row to
        # the same few cache sets, so a panel of the copy did not stay in L2 (dX = dY W measured
        # 1.8x slower than the forward product). float32 values are widened once into the panel
        # and each tile widens its rows of A once (Aw), so the register tiles (_tilew_ir) take
        # loads without conversions: the same float64 values, products and order as _tile_ir.
        direct = direct_b(A, B, C)
        mode = 2 if direct else 0
        nct = (N + TILE_COLS - 1) // TILE_COLS
        # the rows of A widened once (exact) for every tile, when they take at most AW_MAX values
        # (else each tile widens its own rows)
        aw_all = mode == 2 and isz == 4 and (nr - nm) * K <= AW_MAX
        # one block of B with many k rows and LOCAL_PANELS panels or more (a task for each of
        # that many threads): each task packs its own panel and runs every row tile on it while
        # the panel is in its core's cache (packing all panels first wrote and read them through
        # L3: dX = dY W, 8 MiB of float64 panels, spent 0.26 ms packing). Few k rows pack cheaply.
        local = aw_all and e0 * e1 * e2 == 1 and K > 128 and nct >= LOCAL_PANELS
        if mode == 2 and not local:
            Bp = np.empty((e0 * e1 * e2, nct, K, TILE_COLS))
            for c in numba.prange(e0 * e1 * e2 * nct * nkb):
                kb = (c % nkb) * 32
                c2 = c // nkb
                jt = c2 % nct
                t = c2 // nct
                p2 = t % e2
                t2 = t // e2
                p1 = t2 % e1
                p0 = t2 // e1
                j0 = jt * TILE_COLS
                ne = min(TILE_COLS, N - j0)
                # rows read as C contiguous vectors (direct_b: B's columns are contiguous)
                pbs = np.int64(B.ctypes.data) + p0 * B.strides[0] + p1 * B.strides[1] + p2 * B.strides[2] \
                    + item * j0
                Bd = Bp[(p0 * e1 + p1) * e2 + p2, jt]
                for k in range(kb, min(kb + 32, K)):
                    src = _crow(B, pbs + k * B.strides[3], ne)
                    dst = Bd[k]
                    for u in range(ne):
                        dst[u] = _wide(src[u])
        else:
            Bp = np.empty((0, nct, K, TILE_COLS))
        Aa = np.empty((nr - nm if aw_all else 0, K))
        if aw_all:
            for i in numba.prange(nr - nm):
                r = q0 + nm + i
                a2 = r % R2
                t = r // R2
                a1 = t % R1
                a0 = t // R1
                dst = Aa[i]
                if A.strides[3] == isz:
                    src = _crow(A, np.int64(A.ctypes.data) + a0 * A.strides[0] + a1 * A.strides[1]
                                + a2 * A.strides[2], K)
                    for k in range(K):
                        dst[k] = _wide(src[k])
                else:
                    for k in range(K):
                        dst[k] = _wide(A[a0, a1, a2, k])
        paa = np.int64(Aa.ctypes.data)
        if local:
            scr = C.strides[0] // 8
            pb0 = np.int64(B.ctypes.data)
            for jt in numba.prange(nct):
                j0 = jt * TILE_COLS
                n = min(TILE_COLS, N - j0)       # a multiple of VEC_COLS (direct_b)
                Bl = np.empty((K, TILE_COLS))
                for k in range(K):
                    src = _crow(B, pb0 + k * B.strides[3] + item * j0, n)
                    dst = Bl[k]
                    for u in range(n):
                        dst[u] = _wide(src[u])
                pbl = np.int64(Bl.ctypes.data)
                # LOCAL_ROWS rows per register tile, then TILE_ROWS, then one: each element is the
                # same (its own accumulator, k in order from 0.0, one fma per product)
                q6 = nm + ((nr - nm) // LOCAL_ROWS) * LOCAL_ROWS
                for q in range(nm, q6, LOCAL_ROWS):
                    paw = paa + 8 * K * (q - nm)
                    pcq = np.int64(C.ctypes.data) + 8 * (q * scr + j0)
                    for jc in range(0, n, VEC_COLS):
                        _tile6w(paw, paw + 8 * K, paw + 16 * K, paw + 24 * K, paw + 32 * K, paw + 40 * K, 1,
                                pbl + 8 * jc, TILE_COLS, pcq + 8 * jc, scr, K)
                for q in range(q6, nr, TILE_ROWS):
                    nv = min(TILE_ROWS, nr - q)
                    paw = paa + 8 * K * (q - nm)
                    pcq = np.int64(C.ctypes.data) + 8 * (q * scr + j0)
                    if nv == TILE_ROWS:
                        for jc in range(0, n, VEC_COLS):
                            _tile4w(paw, paw + 8 * K, paw + 16 * K, paw + 24 * K, 1, pbl + 8 * jc, TILE_COLS,
                                    pcq + 8 * jc, scr, K)
                    else:
                        for v in range(nv):
                            for jc in range(0, n, VEC_COLS):
                                _tile1w(paw + 8 * K * v, 1, pbl + 8 * jc, TILE_COLS, pcq + 8 * (v * scr + jc),
                                        scr, K)
                _keep(Bl)
            _keep(Aa)
            return
        # always a C ordered copy: numba then knows the column stride is 1 and vectorizes the
        # column loop (a strided view, even one with contiguous columns, is typed 'A' layout)
        Bc = np.empty((0 if direct else e0, e1, e2, K, N), dtype=B.dtype)
        # strided columns (a linear layer's [out, in] weight read as [in, out]): square blocks of
        # 32 x 32, so a block reads 32 rows of B and writes 32 rows of the copy; a block of 32 k
        # rows across all N columns touched one memory page per column (measured 4x slower)
        nnb = 1 if cols_contiguous else (N + 31) // 32
        for c in numba.prange(0 if direct else e0 * e1 * e2 * nkb * nnb):
            nb = (c % nnb) * 32
            c2 = c // nnb
            kb = (c2 % nkb) * 32
            t = c2 // nkb
            p2 = t % e2
            t2 = t // e2
            p1 = t2 % e1
            p0 = t2 // e1
            ke = min(kb + 32, K)
            if cols_contiguous:
                for k in range(kb, ke):
                    for n in range(N):
                        Bc[p0, p1, p2, k, n] = B[p0, p1, p2, k, n]
            else:
                ne = min(nb + 32, N)
                Bs = B[p0, p1, p2]
                Bd = Bc[p0, p1, p2]
                for k in range(kb, ke):     # writes along the copy's rows (writes across rows: 3x slower)
                    for n in range(nb, ne):
                        Bd[k, n] = Bs[k, n]
        nrt = (nr - nm + TILE_ROWS - 1) // TILE_ROWS   # rows below nm are done (swapped roles)
        for f in numba.prange(nrt * nct):
            # rows fastest: consecutive tiles (one thread's range) read the same columns of the copy
            q = nm + (f % nrt) * TILE_ROWS     # tile rows relative to q0
            j0 = (f // nrt) * TILE_COLS
            n = min(TILE_COLS, N - j0)
            nv = min(TILE_ROWS, nr - q)
            acc = np.zeros((TILE_ROWS, TILE_COLS))
            ri = np.empty((TILE_ROWS, 6), dtype=np.int64)
            for v in range(nv):
                r = q0 + q + v
                ri[v, 2] = r % R2
                t = r // R2
                ri[v, 1] = t % R1
                ri[v, 0] = t // R1
                ri[v, 3] = ri[v, 0] if e0 > 1 else 0
                ri[v, 4] = ri[v, 1] if e1 > 1 else 0
                ri[v, 5] = ri[v, 2] if e2 > 1 else 0
            shared = nv == TILE_ROWS
            for v in range(1, nv):
                if ri[v, 3] != ri[0, 3] or ri[v, 4] != ri[0, 4] or ri[v, 5] != ri[0, 5]:
                    shared = False
            u0 = 0
            if vec and C.strides[1] == 8 and A.strides[3] % isz == 0:
                # register tiles over the full chunks of VEC_COLS columns (same bits: _tile_ir)
                sak = A.strides[3] // isz
                scr = C.strides[0] // 8
                nfull = (n // VEC_COLS) * VEC_COLS
                pa = np.int64(A.ctypes.data)
                pcq = np.int64(C.ctypes.data) + 8 * (q * scr + j0)
                wdone = False
                if mode == 2:
                    pbb = np.int64(Bp.ctypes.data) + 8 * (j0 // TILE_COLS) * K * TILE_COLS
                    sbk = TILE_COLS
                    if isz == 4:
                        # this tile's rows of A widened (exact), read by _tilew_ir
                        Aw = np.empty((0 if aw_all else nv, K))
                        if aw_all:
                            paw = paa + 8 * K * (q - nm)
                        else:
                            for v in range(nv):
                                for k in range(K):
                                    Aw[v, k] = _wide(A[ri[v, 0], ri[v, 1], ri[v, 2], k])
                            paw = np.int64(Aw.ctypes.data)
                        if shared:
                            pb = pbb + _boff(B, mode, ri[0, 3], ri[0, 4], ri[0, 5], e1, e2, K, N, nct)
                            for jc in range(0, nfull, VEC_COLS):
                                _tile4w(paw, paw + 8 * K, paw + 16 * K, paw + 24 * K, 1, pb + 8 * jc, sbk,
                                        pcq + 8 * jc, scr, K)
                        else:
                            for v in range(nv):
                                pb = pbb + _boff(B, mode, ri[v, 3], ri[v, 4], ri[v, 5], e1, e2, K, N, nct)
                                for jc in range(0, nfull, VEC_COLS):
                                    _tile1w(paw + 8 * K * v, 1, pb + 8 * jc, sbk, pcq + 8 * (v * scr + jc), scr, K)
                        _keep(Aw)
                        wdone = True
                else:
                    pbb = np.int64(Bc.ctypes.data) + isz * j0
                    sbk = N
                if wdone:
                    pass
                elif shared:
                    pb = pbb + _boff(B, mode, ri[0, 3], ri[0, 4], ri[0, 5], e1, e2, K, N, nct)
                    pa0 = pa + ri[0, 0] * A.strides[0] + ri[0, 1] * A.strides[1] + ri[0, 2] * A.strides[2]
                    pa1 = pa + ri[1, 0] * A.strides[0] + ri[1, 1] * A.strides[1] + ri[1, 2] * A.strides[2]
                    pa2 = pa + ri[2, 0] * A.strides[0] + ri[2, 1] * A.strides[1] + ri[2, 2] * A.strides[2]
                    pa3 = pa + ri[3, 0] * A.strides[0] + ri[3, 1] * A.strides[1] + ri[3, 2] * A.strides[2]
                    for jc in range(0, nfull, VEC_COLS):
                        _t4(A, pa0, pa1, pa2, pa3, sak, pb + isz * jc, sbk, pcq + 8 * jc, scr, K)
                else:
                    for v in range(nv):
                        pb = pbb + _boff(B, mode, ri[v, 3], ri[v, 4], ri[v, 5], e1, e2, K, N, nct)
                        pav = pa + ri[v, 0] * A.strides[0] + ri[v, 1] * A.strides[1] + ri[v, 2] * A.strides[2]
                        for jc in range(0, nfull, VEC_COLS):
                            _t1(A, pav, sak, pb + isz * jc, sbk, pcq + 8 * (v * scr + jc), scr, K)
                u0 = nfull
            if u0 < n and shared:
                # four rows on one block of B: each slice is read once for all four
                a0 = acc[0]
                a1 = acc[1]
                a2 = acc[2]
                a3 = acc[3]
                for k in range(K):
                    x0 = _wide(A[ri[0, 0], ri[0, 1], ri[0, 2], k])
                    x1 = _wide(A[ri[1, 0], ri[1, 1], ri[1, 2], k])
                    x2 = _wide(A[ri[2, 0], ri[2, 1], ri[2, 2], k])
                    x3 = _wide(A[ri[3, 0], ri[3, 1], ri[3, 2], k])
                    sl = Bc[ri[0, 3], ri[0, 4], ri[0, 5], k, j0:j0 + n]
                    for u in range(u0, n):
                        y = sl[u]
                        a0[u] += x0 * y
                        a1[u] += x1 * y
                        a2[u] += x2 * y
                        a3[u] += x3 * y
            elif u0 < n:
                for v in range(nv):
                    av = acc[v]
                    for k in range(K):
                        x = _wide(A[ri[v, 0], ri[v, 1], ri[v, 2], k])
                        sl = Bc[ri[v, 3], ri[v, 4], ri[v, 5], k, j0:j0 + n]
                        for u in range(u0, n):
                            av[u] += x * sl[u]
            for v in range(nv):
                av = acc[v]
                for u in range(u0, n):
                    C[q + v, j0 + u] = av[u]
        _keep(Bp)   # Bp and Aa are read through addresses only: keep them alive past the loop
        _keep(Aa)
    else:
        # scalar form (few rows, columns not contiguous): blocks of MV_COLS columns per task, each
        # column with its own accumulator (UNROLL columns at a time where the register form does not apply)
        nct = (N + MV_COLS - 1) // MV_COLS
        mv = vec and B.strides[3] == isz and B.strides[4] % isz == 0 and A.strides[3] % isz == 0 \
            and C.strides[1] == 8
        for f in numba.prange(nr * nct):
            rl = f // nct
            r = q0 + rl
            jb = (f % nct) * MV_COLS
            r2 = r % R2
            t = r // R2
            r1 = t % R1
            r0 = t // R1
            pa_ = np.int64(A.ctypes.data) + r0 * A.strides[0] + r1 * A.strides[1] + r2 * A.strides[2]
            pb_ = np.int64(B.ctypes.data) + r0 * B.strides[0] + r1 * B.strides[1] + r2 * B.strides[2]
            pc_ = np.int64(C.ctypes.data) + rl * C.strides[0]
            if mv and jb + MV_COLS <= N:
                # 8 * MV_GROUPS weight rows along k, independent accumulator chains (_mv_ir), same bits
                _m32(A, pa_, A.strides[3] // isz, pb_ + jb * B.strides[4], B.strides[4] // isz, pc_ + 8 * jb, K)
                continue
            for j0 in range(jb, min(jb + MV_COLS, N), UNROLL):
                if mv and j0 + UNROLL <= N:
                    # weight rows along k: 8 x 8 blocks transposed in registers (_mv_ir), same bits
                    _m8(A, pa_, A.strides[3] // isz, pb_ + j0 * B.strides[4], B.strides[4] // isz, pc_ + 8 * j0, K)
                elif j0 + UNROLL <= N:
                    a0 = 0.0
                    a1 = 0.0
                    a2 = 0.0
                    a3 = 0.0
                    a4 = 0.0
                    a5 = 0.0
                    a6 = 0.0
                    a7 = 0.0
                    for k in range(K):
                        x = _wide(A[r0, r1, r2, k])
                        a0 += x * B[r0, r1, r2, k, j0]
                        a1 += x * B[r0, r1, r2, k, j0 + 1]
                        a2 += x * B[r0, r1, r2, k, j0 + 2]
                        a3 += x * B[r0, r1, r2, k, j0 + 3]
                        a4 += x * B[r0, r1, r2, k, j0 + 4]
                        a5 += x * B[r0, r1, r2, k, j0 + 5]
                        a6 += x * B[r0, r1, r2, k, j0 + 6]
                        a7 += x * B[r0, r1, r2, k, j0 + 7]
                    C[rl, j0] = a0
                    C[rl, j0 + 1] = a1
                    C[rl, j0 + 2] = a2
                    C[rl, j0 + 3] = a3
                    C[rl, j0 + 4] = a4
                    C[rl, j0 + 5] = a5
                    C[rl, j0 + 6] = a6
                    C[rl, j0 + 7] = a7
                else:
                    for jj in range(j0, N):
                        a = 0.0
                        for k in range(K):
                            a += _wide(A[r0, r1, r2, k]) * B[r0, r1, r2, k, jj]
                        C[rl, jj] = a


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_pad(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    # weights with the output channel last: the vector loop runs along it
    wc = np.empty((Ci, KH, KW, O), dtype=wt.dtype)
    for c in numba.prange(Ci):
        for u in range(KH):
            for v in range(KW):
                for o in range(O):
                    wc[c, u, v, o] = wt[o, c, u, v]
    nr = NB * OH * OW
    nct = (O + TILE_COLS - 1) // TILE_COLS
    for f in numba.prange(nr * nct):
        r = f // nct
        j0 = (f % nct) * TILE_COLS
        n = min(TILE_COLS, O - j0)
        ow = r % OW
        t = r // OW
        oh = t % OH
        nn = t // OH
        a0 = np.zeros(TILE_COLS)
        a1 = np.empty(TILE_COLS)
        a2 = np.empty(TILE_COLS)
        for c in range(Ci):
            for z in range(n):
                a1[z] = 0.0
            for u in range(KH):
                for z in range(n):
                    a2[z] = 0.0
                h = oh * sh + u * dh - ph
                for v in range(KW):
                    w = ow * sw + v * dw - pw
                    xv = x[nn, c, h, w] if (0 <= h < H and 0 <= w < W) else padval
                    sl = wc[c, u, v, j0:j0 + n]
                    for z in range(n):
                        a2[z] += xv * sl[z]
                for z in range(n):
                    a1[z] += a2[z]
            for z in range(n):
                a0[z] += a1[z]
        for z in range(n):
            C[nn, j0 + z, oh, ow] = a0[z]


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_plain(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    # weights with the output channel last: the vector loop runs along it
    wc = np.empty((Ci, KH, KW, O), dtype=wt.dtype)
    for c in numba.prange(Ci):
        for u in range(KH):
            for v in range(KW):
                for o in range(O):
                    wc[c, u, v, o] = wt[o, c, u, v]
    nr = NB * OH * OW
    nct = (O + TILE_COLS - 1) // TILE_COLS
    for f in numba.prange(nr * nct):
        r = f // nct
        j0 = (f % nct) * TILE_COLS
        n = min(TILE_COLS, O - j0)
        ow = r % OW
        t = r // OW
        oh = t % OH
        nn = t // OH
        a0 = np.zeros(TILE_COLS)
        a1 = np.empty(TILE_COLS)
        a2 = np.empty(TILE_COLS)
        for c in range(Ci):
            for z in range(n):
                a1[z] = 0.0
            for u in range(KH):
                for z in range(n):
                    a2[z] = 0.0
                h = oh * sh + u * dh - ph
                for v in range(KW):
                    w = ow * sw + v * dw - pw
                    xv = _wide(x[nn, c, h, w])     # exact products (kernel/cpu_wide.py)
                    sl = wc[c, u, v, j0:j0 + n]
                    for z in range(n):
                        a2[z] += xv * sl[z]
                for z in range(n):
                    a1[z] += a2[z]
            for z in range(n):
                a0[z] += a1[z]
        for z in range(n):
            C[nn, j0 + z, oh, ow] = a0[z]


# conv_pad_<KH>x<KW> and conv_plain_<KH>x<KW>: the register tiles of one kernel size (numba
# links a shared kernel into every generated kernel that calls it, so one size per function
# keeps each link small); conv_pad and conv_plain: the loop nests, for the other sizes.


for _m in ("pad", "plain"):
    for _k in ("1x1", "3x3", "5x5", "7x7"):
        exec(_CTILE_SRC.replace("{M}", _m).replace("{K}", _k), globals())
del _m, _k


# The KxK conv bodies (window copy, few pixel and pixel pair tiles per kernel size) are one text per
# mode, rendered for every size in CONV_TAPS: {M} is pad or plain, {K} the size (3x3), {N} its side.
# _define compiles a rendering under this file's name with the template's own line numbers, so numba's
# disk cache (cache=True, which finds a function by its source file and line) keeps them across
# processes like any function written out here, and tracebacks point at the template.


def _define(src: str, line: int, **subs: str) -> None:
    """Render ``src`` (``{NAME}`` -> subs[NAME]) and define its functions in this module; ``line`` is the
    file line where the template string opens (its first line is the empty line after the quotes)."""
    for k, v in subs.items():
        src = src.replace("{" + k + "}", v)
    exec(compile("\n" * (line - 1) + src, __file__, "exec"), globals())


_CONV_BODY_PAD = r'''
@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_{M}_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    nr = NB * OH * OW
    {CH}
    {CH2}
    {PX}
    if _vec_ok(x, wt, C) and KH == {N} and KW == {N} and nr <= 32 and nr < O and wt.strides[3] % 4 == 0             and _fits_f32(padval):
        _convwide_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)
        return
    npad = ((nr + 15) // 16) * 16
    if _vec_ok(x, wt, C) and KH == {N} and KW == {N} and npad <= 32 and npad < O and wt.strides[3] % 4 == 0:
        # at most 32 output pixels and more channels (the deep layers of a CNN), where the weight
        # copy costs more than the products (measured: 8 x 8 pixels already favor the weight copy):
        # copy the windows, not the weights (_convT_ir); rows (c, u, v) of float64 window values,
        # padval outside the input
        R = Ci * KH * KW
        xc = np.zeros((R, npad))
        for rr in numba.prange(R):
            v = rr % KW
            t = rr // KW
            u = t % KH
            c = t // KH
            for px in range(nr):
                ow = px % OW
                t2 = px // OW
                oh = t2 % OH
                nn = t2 // OH
                h = oh * sh + u * dh - ph
                w = ow * sw + v * dw - pw
                xc[rr, px] = x[nn, c, h, w] if (0 <= h < H and 0 <= w < W) else padval
        npc = npad // 16
        pxb = np.int64(xc.ctypes.data)   # xc is read through this address only: _keep(xc) below
        pwb = np.int64(wt.ctypes.data)
        swo, swc, swu, swv = wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3]
        for f in numba.prange(((O + 3) // 4) * npc):
            pc = (f % npc) * 16
            o0 = (f // npc) * 4
            T = np.empty((4, 16))
            pt = np.int64(T.ctypes.data)
            no = min(4, O - o0)
            if no == 4:
                _convT_tile_{K}(True, Ci, swc, swu, swv, pxb + 8 * pc, npad, pt, pwb + o0 * swo,
                            pwb + (o0 + 1) * swo, pwb + (o0 + 2) * swo, pwb + (o0 + 3) * swo)
            else:
                for m in range(no):
                    p0 = pwb + (o0 + m) * swo
                    _convT_tile_{K}(False, Ci, swc, swu, swv, pxb + 8 * pc, npad, pt + 128 * m, p0, p0, p0, p0)
            for z in range(min(16, nr - pc)):
                px = pc + z
                ow = px % OW
                t2 = px // OW
                oh = t2 % OH
                nn = t2 // OH
                for m in range(no):
                    C[nn, o0 + m, oh, ow] = T[m, z]
        _keep(xc)
        return
    # weights with the output channel last (the vector loop runs along it), widened to float64 once
    # (exact): the register tiles read them without a conversion; the loop nest's product is the same
    wc = _empty64(Ci * KH * KW * O).reshape((Ci, KH, KW, O))   # 64 byte vectors at their boundary (_empty64)
    for c in numba.prange(Ci):
        for u in range(KH):
            for v in range(KW):
                for o in range(O):
                    wc[c, u, v, o] = wt[o, c, u, v]
    nr = NB * OH * OW
    # register tiles (_conv_ir) for pairs of output pixels and the full chunks of VEC_COLS
    # output channels; the loop nest below runs the remaining channels (and other kernel sizes)
    ofull = 0
    if _vec_ok_cv(x, wt, C) and KH == {N} and KW == {N} and x.strides[2] % x.itemsize == 0:
        ofull = (O // VEC_COLS) * VEC_COLS
    if ofull > 0:
        nct32 = ofull // VEC_COLS
        npair = (nr + 1) // 2
        pxb = np.int64(x.ctypes.data)
        pwc = np.int64(wc.ctypes.data)
        sxc, sxh, sxw = x.strides[1], x.strides[2], x.strides[3]
        # G pairs per task when a channel of C spans 2 KiB or more: the task stores each channel's
        # 2 G pixels side by side (whole cache lines) after its tiles, where a pair's 32 stores
        # 2 KiB or more apart kept evicting each other (resnet18's stem, 32 x 32 pixels: 0.42 to
        # 0.31 ms on the Xeon 8488C, 2 threads). The same tiles and sums, so the same bits.
        G = pair_group(OH, OW)
        ng = (npair + G - 1) // G
        for f in numba.prange(ng * nct32):
            g0 = (f % ng) * G          # pixels fastest: one thread's range reads the same weights
            jc = (f // ng) * VEC_COLS
            T = np.empty((2 * G, VEC_COLS))
            pt0 = np.int64(T.ctypes.data)
            for gi in range(min(G, npair - g0)):
                r0 = (g0 + gi) * 2
                two = r0 + 1 < nr
                ow0 = r0 % OW
                t0 = r0 // OW
                oh0 = t0 % OH
                n0 = t0 // OH
                r1 = r0 + 1 if two else r0
                ow1 = r1 % OW
                t1 = r1 // OW
                oh1 = t1 % OH
                n1 = t1 // OH
                hb0, wb0, hb1, wb1 = oh0 * sh - ph, ow0 * sw - pw, oh1 * sh - ph, ow1 * sw - pw
                pt = pt0 + 16 * VEC_COLS * gi
                if (min(hb0, hb1) >= 0 and max(hb0, hb1) + (KH - 1) * dh < H and min(wb0, wb1) >= 0
                        and max(wb0, wb1) + (KW - 1) * dw < W):
                    # both windows inside the input: no padded tap, so the unpadded tile (no bound
                    # checks) gives the same bits (every product is two widened loads, exact either way)
                    _ctile_plain_{K}(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, float(padval), pwc + wc.itemsize * jc,
                                     O, pt, pxb + n0 * x.strides[0], hb0, wb0, pxb + n1 * x.strides[0], hb1, wb1)
                else:
                    _ctile_{M}_{K}(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, float(padval), pwc + wc.itemsize * jc,
                                   O, pt, pxb + n0 * x.strides[0], hb0, wb0, pxb + n1 * x.strides[0], hb1, wb1)
            p0 = 2 * g0
            npx = min(2 * G, nr - p0)
            if G == 1:
                for k in range(npx):
                    r0 = p0 + k
                    ow0 = r0 % OW
                    t0 = r0 // OW
                    for z in range(VEC_COLS):
                        C[t0 // OH, jc + z, t0 % OH, ow0] = T[k, z]
            else:
                pix = np.empty((3, 2 * G), np.int64)
                for k in range(npx):
                    r0 = p0 + k
                    pix[2, k] = r0 % OW
                    t0 = r0 // OW
                    pix[1, k] = t0 % OH
                    pix[0, k] = t0 // OH
                for z in range(VEC_COLS):
                    for k in range(npx):
                        C[pix[0, k], jc + z, pix[1, k], pix[2, k]] = T[k, z]
    nct = (O - ofull + TILE_COLS - 1) // TILE_COLS
    for f in numba.prange(nr * nct):
        r = f // nct
        j0 = ofull + (f % nct) * TILE_COLS
        n = min(TILE_COLS, O - j0)
        ow = r % OW
        t = r // OW
        oh = t % OH
        nn = t // OH
        a0 = np.zeros(TILE_COLS)
        a1 = np.empty(TILE_COLS)
        a2 = np.empty(TILE_COLS)
        for c in range(Ci):
            for z in range(n):
                a1[z] = 0.0
            for u in range(KH):
                for z in range(n):
                    a2[z] = 0.0
                h = oh * sh + u * dh - ph
                for v in range(KW):
                    w = ow * sw + v * dw - pw
                    xv = x[nn, c, h, w] if (0 <= h < H and 0 <= w < W) else padval
                    sl = wc[c, u, v, j0:j0 + n]
                    for z in range(n):
                        a2[z] += xv * sl[z]
                for z in range(n):
                    a1[z] += a2[z]
            for z in range(n):
                a0[z] += a1[z]
        for z in range(n):
            C[nn, j0 + z, oh, ow] = a0[z]
'''
_CONV_BODY_PAD_LINE = sys._getframe().f_lineno - _CONV_BODY_PAD.count("\n") - 1

_CONV_BODY_PLAIN = r'''
@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_{M}_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    {CH}
    {CH2}
    # weights with the output channel last (the vector loop runs along it), widened to float64 once
    # (exact): the register tiles read them without a conversion; the loop nest's product is the same
    wc = _empty64(Ci * KH * KW * O).reshape((Ci, KH, KW, O))   # 64 byte vectors at their boundary (_empty64)
    for c in numba.prange(Ci):
        for u in range(KH):
            for v in range(KW):
                for o in range(O):
                    wc[c, u, v, o] = wt[o, c, u, v]
    nr = NB * OH * OW
    # register tiles (_conv_ir) for pairs of output pixels and the full chunks of VEC_COLS
    # output channels; the loop nest below runs the remaining channels (and other kernel sizes)
    ofull = 0
    if _vec_ok_cv(x, wt, C) and KH == {N} and KW == {N} and x.strides[2] % x.itemsize == 0:
        ofull = (O // VEC_COLS) * VEC_COLS
    if ofull > 0:
        nct32 = ofull // VEC_COLS
        npair = (nr + 1) // 2
        pxb = np.int64(x.ctypes.data)
        pwc = np.int64(wc.ctypes.data)
        sxc, sxh, sxw = x.strides[1], x.strides[2], x.strides[3]
        for f in numba.prange(npair * nct32):
            r0 = (f % npair) * 2       # pixels fastest: one thread's range reads the same weights
            jc = (f // npair) * VEC_COLS
            two = r0 + 1 < nr
            T = np.empty((2, VEC_COLS))
            ow0 = r0 % OW
            t0 = r0 // OW
            oh0 = t0 % OH
            n0 = t0 // OH
            r1 = r0 + 1 if two else r0
            ow1 = r1 % OW
            t1 = r1 // OW
            oh1 = t1 % OH
            n1 = t1 // OH
            _ctile_{M}_{K}(x, two, Ci, H, W, sxc, sxh, sxw, dh, dw, float(padval), pwc + wc.itemsize * jc, O,
                           np.int64(T.ctypes.data), pxb + n0 * x.strides[0], oh0 * sh - ph, ow0 * sw - pw,
                           pxb + n1 * x.strides[0], oh1 * sh - ph, ow1 * sw - pw)
            for z in range(VEC_COLS):
                C[n0, jc + z, oh0, ow0] = T[0, z]
            if two:
                for z in range(VEC_COLS):
                    C[n1, jc + z, oh1, ow1] = T[1, z]
    nct = (O - ofull + TILE_COLS - 1) // TILE_COLS
    for f in numba.prange(nr * nct):
        r = f // nct
        j0 = ofull + (f % nct) * TILE_COLS
        n = min(TILE_COLS, O - j0)
        ow = r % OW
        t = r // OW
        oh = t % OH
        nn = t // OH
        a0 = np.zeros(TILE_COLS)
        a1 = np.empty(TILE_COLS)
        a2 = np.empty(TILE_COLS)
        for c in range(Ci):
            for z in range(n):
                a1[z] = 0.0
            for u in range(KH):
                for z in range(n):
                    a2[z] = 0.0
                h = oh * sh + u * dh - ph
                for v in range(KW):
                    w = ow * sw + v * dw - pw
                    xv = _wide(x[nn, c, h, w])     # exact products (kernel/cpu_wide.py)
                    sl = wc[c, u, v, j0:j0 + n]
                    for z in range(n):
                        a2[z] += xv * sl[z]
                for z in range(n):
                    a1[z] += a2[z]
            for z in range(n):
                a0[z] += a1[z]
        for z in range(n):
            C[nn, j0 + z, oh, ow] = a0[z]
'''
_CONV_BODY_PLAIN_LINE = sys._getframe().f_lineno - _CONV_BODY_PLAIN.count("\n") - 1
# {CH}, {CH2}: the channel lane path (_convch_run) for the sizes of CONVCH_TAPS, one line each so the template
# keeps its line numbers
_CH_LINE = ("chm = convch_mode(NB * OH * OW, O, KH, KW, wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3], "
            "wt.itemsize) if _vec_ok(x, wt, C) and _fits_f32(padval) else 0")
_CH2_LINE = "if chm > 0: return _convch_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval, chm)"
# {PX}: the many pixel tiles (_convp_run) of the padded conv for the sizes of CONVP_TAPS
_PX_LINE = ("if convp_ok(nr, KH, KW) and _vec_ok(x, wt, C) and _fits_f32(padval): "
            "return _convp_run_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)")
for _k in ("1x1", "3x3", "5x5", "7x7"):
    _on = (int(_k[0]), int(_k[0])) in CONVCH_TAPS
    _ch, _ch2 = (_CH_LINE, _CH2_LINE.replace("{K}", _k)) if _on else ("pass", "pass")
    _px = _PX_LINE.replace("{K}", _k) if (int(_k[0]), int(_k[0])) in CONVP_TAPS else "pass"
    _define(_CONV_BODY_PAD, _CONV_BODY_PAD_LINE, M="pad", K=_k, N=_k[0], CH=_ch, CH2=_ch2, PX=_px)
    _define(_CONV_BODY_PLAIN, _CONV_BODY_PLAIN_LINE, M="plain", K=_k, N=_k[0], CH=_ch, CH2=_ch2)
del _k, _ch, _ch2, _on, _px

CONVB_MB = 8 * CONVO_NQ   # output channels per weight block of conv_blk_KxK (compiler/conv_rules.CPU_WEIGHT_BLOCK)

# conv_blk_KxK: a convolution whose constant weight the lowering stored in blocks of CONVB_MB output
# channels (compiler/conv_rules._cpu_weight_blocks): wb[o // MB, c, u KW + v, o % MB] holds
# wt[o, c, u, v], the channels after O zero. Each tile of MB output channels reads its block with
# the output channel contiguous (two vector loads per tap, no transposes), CONVP_PIX pixels from
# the float64 padded copy at per pixel offsets (_convp_ir offs; _convo_ir on a window copy for
# other block strides), the nested sums of every other CPU conv: the same bits. A last partial
# block computes its zero lanes and stores only its channels. More than 32 pixels (convp_ok) take
# the many pixel tiles (_convp_ir) on a float64 copy of the blocks (_widen_blocks).
# Outside the tiles' conditions the weight is copied back to [O, C, KH, KW] for conv_pad_KxK.


@numba.njit(inline="always")
def _widen_blocks(wb, wd):
    """wd = wb as float64, the same [nbk, C, KH KW, MB] layout: the weight of conv_blk's many pixel
    tiles. Widening each loaded vector in the tile (_convp_ir wf32) takes two more floating point
    uops per tap on the ports the fused multiply adds use, and the copy is one contiguous pass where
    conv_pad's float64 block copy gathers from the output channel last layout (measured on the Xeon
    8488C, 2 threads, minimum of 300 calls in 3 alternating runs: layer2's 128 channel conv 0.215 to
    0.190 ms, layer1's 64 channel conv 0.205 ms through conv_pad_3x3, 0.199 ms here). The values
    are exact, so the tiles give the same bits."""
    nbk, Ci, NT, MB = wb.shape
    for f in numba.prange(nbk * Ci):
        b = f // Ci
        c = f % Ci
        for t in range(NT):
            for m in range(MB):
                wd[b, c, t, m] = wb[b, c, t, m]


_CONV_BLK_OFFS = r'''
@numba.njit(inline="always")
def _blk_offs_{K}(xp, wb, C, sh, sw, dh, dw):
    """conv_blk_KxK's few pixel tiles (_convp_ir offs) over the padded float64 input xp: per pixel
    offsets, no window copy. Its caller keeps xp alive."""
    NB, Ci = xp.shape[0], xp.shape[1]
    nbk, _, NT, MB = wb.shape
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    nr = NB * OH * OW
    LP = CONVP_PIX
    npc = (nr + LP - 1) // LP
    po = np.empty((npc, LP), np.int64)
    sxn, sxc, sxh = xp.strides[0], xp.strides[1], xp.strides[2]
    for k in range(npc):
        for z in range(LP):
            px = min(k * LP + z, nr - 1)
            ow = px % OW
            t2 = px // OW
            po[k, z] = (t2 // OH) * sxn + (t2 % OH) * sh * sxh + ow * sw * 8
    pxb = np.int64(xp.ctypes.data)   # read through these addresses only: _keep below
    ppo = np.int64(po.ctypes.data)
    pwb = np.int64(wb.ctypes.data)
    sb, sc = wb.strides[0], wb.strides[1]
    for f in numba.prange(nbk * npc):
        k = f % npc              # pixels fastest: one thread's range reads the same weights
        b = f // npc
        o0 = b * MB
        no = min(MB, O - o0)
        T = np.empty((LP, MB))
        _convpfo_{K}(Ci, pxb, sxc, sxh * dh, 8 * dw, ppo + 8 * LP * k, 0, np.int64(T.ctypes.data), pwb + b * sb,
                     sc)
        for z in range(min(LP, nr - k * LP)):
            px = k * LP + z
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            for m in range(no):
                C[nn, o0 + m, oh, ow] = T[z, m]
    _keep(po)
'''
_CONV_BLK_OFFS_LINE = sys._getframe().f_lineno - _CONV_BLK_OFFS.count("\n") - 1
_define(_CONV_BLK_OFFS, _CONV_BLK_OFFS_LINE, K="3x3")
_define(_CONV_BLK_OFFS, _CONV_BLK_OFFS_LINE, K="1x1")


_CONV_BODY_BLK = r'''
@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_blk_{K}(x, wb, C, sh, sw, ph, pw, dh, dw, padval):
    if ph < 0 or pw < 0:
        # a padded feed of a wider conv read by this one (compiler/lower.py _pad_feeds): the window
        # starts -ph rows and -pw columns into it, so the view from there with no padding
        x = x[:, :, max(-ph, 0):, max(-pw, 0):]
        ph = max(ph, 0)
        pw = max(pw, 0)
    NB, Ci, H, W = x.shape
    nbk, _, NT, MB = wb.shape
    KH = {N}
    KW = {N}
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    nr = NB * OH * OW
    if (_vec_okp32(x, wb, C) and ph == 0 and pw == 0 and nr <= 32 and x.strides[3] == 8 and MB == CONVB_MB
            and MB == 8 * CONVP_NQ and CONVP_PIX == CONVO_PIX and NT == KH * KW and nbk == (O + MB - 1) // MB
            and wb.strides[3] == 4 and wb.strides[2] == 4 * MB and wb.strides[1] % 4 == 0 and wb.strides[0] % 4 == 0
            and H >= (OH - 1) * sh + (KH - 1) * dh + 1 and W >= (OW - 1) * sw + (KW - 1) * dw + 1):
        # a padded feed (compiler/lower.py _pad_feeds): the tiles read the producer's padded copy
        _blk_offs_{K}(x, wb, C, sh, sw, dh, dw)
        return
    okb = (_vec_ok(x, wb, C) and _fits_f32(padval) and MB == CONVB_MB and NT == KH * KW
           and nbk == (O + MB - 1) // MB and wb.strides[3] == 4 and wb.strides[2] % 4 == 0
           and wb.strides[1] % 4 == 0 and wb.strides[0] % 4 == 0)
    if okb and convb_ok(nr, KH, KW) and wb.strides[2] == 4 * MB and MB == 8 * CONVP_NQ:
        # many pixels: the many pixel tiles on a float64 copy of the blocks (_widen_blocks)
        if KH == 1 and KW == 1:
            xp = np.empty((NB, Ci, OH, OW))
            _padcopy1(x, xp, sh, sw, ph, pw, padval)
            sh = 1
            sw = 1
        else:
            xp = np.empty((NB, Ci, (OH - 1) * sh + (KH - 1) * dh + 1, (OW - 1) * sw + (KW - 1) * dw + 1))
            _padcopy(x, xp, ph, pw, padval)
        wd = _empty64(nbk * Ci * NT * MB).reshape((nbk, Ci, NT, MB))
        _widen_blocks(wb, wd)
        _convp_tiles_{K}(xp, C, sh, sw, dh, dw, np.int64(wd.ctypes.data), wd.strides[0], wd.strides[1], nbk, False)
        _keep(xp)
        _keep(wd)
        return
    if not (okb and nr <= 32):
        wt = np.empty((O, Ci, KH, KW), wb.dtype)
        for o in numba.prange(O):
            for c in range(Ci):
                for u in range(KH):
                    for v in range(KW):
                        wt[o, c, u, v] = wb[o // MB, c, u * KW + v, o % MB]
        _impl_conv_pad_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)
        return
    if wb.strides[2] == 4 * MB and MB == 8 * CONVP_NQ and CONVP_PIX == CONVO_PIX:
        # the padded copy and per pixel offsets (_convp_ir offs): no window copy
        if KH == 1 and KW == 1:
            xp = np.empty((NB, Ci, OH, OW))
            _padcopy1(x, xp, sh, sw, ph, pw, padval)
            sh = 1
            sw = 1
        else:
            xp = np.empty((NB, Ci, (OH - 1) * sh + (KH - 1) * dh + 1, (OW - 1) * sw + (KW - 1) * dw + 1))
            _padcopy(x, xp, ph, pw, padval)
        _blk_offs_{K}(xp, wb, C, sh, sw, dh, dw)
        _keep(xp)
        return
    LP = CONVO_PIX
    npad = ((nr + LP - 1) // LP) * LP
    R = Ci * KH * KW
    npc = npad // LP
    xc = np.empty((npc, R, LP))      # pixel blocks of LP, each [R, LP]: a tile reads its block in order
    _wincopy(x, xc, KH, KW, OH, OW, sh, sw, ph, pw, dh, dw, padval)
    pxb = np.int64(xc.ctypes.data)   # read through this address only: _keep(xc) below
    pwb = np.int64(wb.ctypes.data)
    sb, sc, st = wb.strides[0], wb.strides[1], wb.strides[2]
    for f in numba.prange(nbk * npc):
        pc = (f % npc) * LP          # pixels fastest: one thread's range reads the same weights
        b = f // npc
        o0 = b * MB
        no = min(MB, O - o0)
        T = np.empty((LP, MB))
        _convo_{K}(Ci, pxb + 8 * R * pc, LP, np.int64(T.ctypes.data), pwb + b * sb, sc, KW * st, st)
        for z in range(min(LP, nr - pc)):
            px = pc + z
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            for m in range(no):
                C[nn, o0 + m, oh, ow] = T[z, m]
    _keep(xc)
'''
_CONV_BODY_BLK_LINE = sys._getframe().f_lineno - _CONV_BODY_BLK.count("\n") - 1
CONVB_TAPS = ((3, 3), (1, 1))    # kernel sizes with a conv_blk entry (1 x 1: a downsample)
_define(_CONV_BODY_BLK, _CONV_BODY_BLK_LINE, K="3x3", N="3")
_define(_CONV_BODY_BLK, _CONV_BODY_BLK_LINE, K="1x1", N="1")


def _vec_okd(x, wd, C):
    """Whether conv_blkd_KxK takes the many pixel tiles: float32 x, float64 weight blocks and C;
    decided at typing."""
    return False


@overload(_vec_okd)
def _vec_okd_impl(x, wd, C):
    ok = x.dtype == _nt.float32 and wd.dtype == _nt.float64 and C.dtype == _nt.float64
    return (lambda x, wd, C: True) if ok else (lambda x, wd, C: False)


def _vec_okp(x, wd, C):
    """Whether conv_blkd_KxK's x is a padded float64 copy made by its producer (compiler/lower.py
    _pad_feeds): float64 x, weight blocks and C; decided at typing."""
    return False


@overload(_vec_okp)
def _vec_okp_impl(x, wd, C):
    ok = x.dtype == _nt.float64 and wd.dtype == _nt.float64 and C.dtype == _nt.float64
    return (lambda x, wd, C: True) if ok else (lambda x, wd, C: False)


def _vec_okp32(x, wb, C):
    """Whether conv_blk_KxK's x is a padded float64 copy made by its producer (compiler/lower.py
    _pad_feeds): float64 x and C, float32 weight blocks; decided at typing."""
    return False


@overload(_vec_okp32)
def _vec_okp32_impl(x, wb, C):
    ok = x.dtype == _nt.float64 and wb.dtype == _nt.float32 and C.dtype == _nt.float64
    return (lambda x, wb, C: True) if ok else (lambda x, wb, C: False)


# conv_blkd_KxK: conv_blk_KxK on blocks the lowering stored as float64 (a wide derived constant,
# compiler/conv_rules._cpu_weight_blocks): wd[o // MB, c, u KW + v, o % MB] is wt[o, c, u, v]
# widened, made once at compile time, so the many pixel tiles (_convp_ir) read it in place where
# conv_blk_KxK widens its float32 blocks on every call (_widen_blocks): the same values in the same
# layout, so the same bits. Outside the tiles' conditions the weight is copied back to
# [O, C, KH, KW] for conv_pad_KxK, as conv_blk_KxK does.
# A float64 x without padding is the padded copy its producer stored (compiler/lower.py _pad_feeds:
# the float32 values widened, the zero border): the tiles read it in place, the values _padcopy
# would have written, so the same bits without the copy.
_CONV_BODY_BLKD = r'''
@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_blkd_{K}(x, wd, C, sh, sw, ph, pw, dh, dw, padval):
    if ph < 0 or pw < 0:
        # a padded feed of a wider conv read by this one (compiler/lower.py _pad_feeds): the window
        # starts -ph rows and -pw columns into it, so the view from there with no padding
        x = x[:, :, max(-ph, 0):, max(-pw, 0):]
        ph = max(ph, 0)
        pw = max(pw, 0)
    NB, Ci, H, W = x.shape
    nbk, _, NT, MB = wd.shape
    KH = {N}
    KW = {N}
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    nr = NB * OH * OW
    blocks = (MB == CONVB_MB and MB == 8 * CONVP_NQ and NT == KH * KW
              and nbk == (O + MB - 1) // MB and wd.strides[3] == 8 and wd.strides[2] == 8 * MB
              and wd.strides[1] % 8 == 0 and wd.strides[0] % 8 == 0 and convb_ok(nr, KH, KW))
    if (_vec_okp(x, wd, C) and blocks and ph == 0 and pw == 0 and x.strides[3] == 8
            and H >= (OH - 1) * sh + (KH - 1) * dh + 1 and W >= (OW - 1) * sw + (KW - 1) * dw + 1):
        _convp_tiles_{K}(x, C, sh, sw, dh, dw, np.int64(wd.ctypes.data), wd.strides[0], wd.strides[1], nbk, False)
        return
    if _vec_okd(x, wd, C) and _fits_f32(padval) and blocks:
        if KH == 1 and KW == 1:
            xp = np.empty((NB, Ci, OH, OW))
            _padcopy1(x, xp, sh, sw, ph, pw, padval)
            sh = 1
            sw = 1
        else:
            xp = np.empty((NB, Ci, (OH - 1) * sh + (KH - 1) * dh + 1, (OW - 1) * sw + (KW - 1) * dw + 1))
            _padcopy(x, xp, ph, pw, padval)
        _convp_tiles_{K}(xp, C, sh, sw, dh, dw, np.int64(wd.ctypes.data), wd.strides[0], wd.strides[1], nbk, False)
        _keep(xp)
        return
    wt = np.empty((O, Ci, KH, KW), wd.dtype)
    for o in numba.prange(O):
        for c in range(Ci):
            for u in range(KH):
                for v in range(KW):
                    wt[o, c, u, v] = wd[o // MB, c, u * KW + v, o % MB]
    _impl_conv_pad_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)
'''
_CONV_BODY_BLKD_LINE = sys._getframe().f_lineno - _CONV_BODY_BLKD.count("\n") - 1
_define(_CONV_BODY_BLKD, _CONV_BODY_BLKD_LINE, K="3x3", N="3")
_define(_CONV_BODY_BLKD, _CONV_BODY_BLKD_LINE, K="1x1", N="1")


# ----------------------------------------------------------------------------- float32 contract convs
# conv_f32_KxK: a convolution under the float32 contract (cpu_backend.acc_mode() "float32"): each
# output element one float32 accumulator from +0.0, one fused multiply add fma32(x, w, acc) per
# product in increasing order of the flattened (input channel, kernel row, kernel column) index,
# no partial sums (the plain loop nest's emit_contraction). The weight is the lowering's float32
# blocks (compiler/conv_rules._cpu_weight_blocks): wb[o // 16, c, u KW + v, o % 16] holds
# wt[o, c, u, v], the channels after O zero. A tile (_conv32_ir) holds P pixels by NQ blocks of
# 16 output channels in registers, one output per lane of a 16 float32 vector: per tap one vector
# load of each block's 16 weights and one broadcast load per pixel from a float32 padded copy of
# the input (padval in the border, so no bound check), then P NQ vector fused multiply adds. Each
# lane takes its own output's products in the contract's order, so the bits are those of the loop
# nest at any thread count (the parallel loop splits the outputs, never a sum). A 1 x 1 conv reads its
# sampled pixels (stride) from a copy of them; a conv without padding on a float32 input with
# contiguous rows (a 1 x 1 stride 1 conv, a padded feed) reads the input in place.

CONV32_MB = 16                              # output channels per weight block (compiler/conv_rules.CPU_WEIGHT_BLOCK)
CONV32_TAPS = ((1, 1), (3, 3), (7, 7))      # kernel sizes with a conv_f32 entry (cpu_backend.CONV32_TAPS)
CONV32_NQ = 2                               # weight blocks per tile
CONV32_PIX = (8, 4)                         # pixels per tile: 8, or 4 for a conv of fewer than 8 pixels
CONV32_PREFETCH = 4096                      # bytes ahead of each tap's weights the few pixel tiles prefetch
# Narrow registers (narrow_registers: AVX2 x86, arm64): the 8 pixel by 2 block grid tile keeps 16
# accumulators of 16 float32, 32 ymm registers on AVX2, so LLVM spilled them on every tap (resnet18's
# 3 x 3 convs ran at about 30 GMAC/s on 2 cores of the EPYC 7R13). The narrow tiles keep one block
# of 16 channels by 6 or 4 pixels: 12 or 8 ymm accumulators, the rest for the two weight halves and
# the broadcast (7 pixels took 17 and spilled). They are conv_f32_w's tile (_conv32t_ir: one tap per
# step, its window offset from a table): unrolled over the kernel taps as _conv32_ir is, LLVM kept
# the broadcasts of taps sharing an address live across taps and spilled them. 6 or 4 columns of a
# row, or 3 by 2 and 2 by 3 pixels; about 68 to 99 GMAC/s on those 2 cores. Each lane still takes its
# own output's fused multiply adds in the contract's order: the same bits.
CONV32_NARROW = narrow_registers()
CONV32_NGRIDS = ((6, 1, False), (4, 1, False), (3, 2, True), (2, 3, True))   # (L, R, prefetch), narrow grid tiles


def _fma32v_fn(builder, vt):
    """The llvm.fma intrinsic for vectors of 16 float32 (declared once per module)."""
    name = "llvm.fma.v16f32"
    m = builder.module
    f = m.globals.get(name)
    if f is None:
        f = _lir.Function(m, _lir.FunctionType(vt, [vt, vt, vt]), name)
    return f


def _conv32_ir(builder, args, KH, KW, P, NQ, pf=False, grid=None, direct=False):
    """The tile of conv_f32_KxK: P output pixels by NQ blocks of 16 output channels, each lane one
    output's float32 accumulator from +0.0, acc = fma(x, w, acc) for c in order, then u, then v.
    args (addresses and strides in bytes): (Ci, xb, sxc, rowb, colb, po, pt, pw, sb, swc): xb the
    float32 input (a padded copy) at element [0, 0, 0, 0], sxc its channel stride, rowb and colb the
    steps of a kernel row and column (dilation included), po the address of P int64 offsets of the
    pixels' window origins from xb (a missing pixel repeats one present: the caller does not store
    it), pt the [P, 16 NQ] float32 result, pw the tile's weight block 0 at channel 0, sb the block
    stride (0 reads one block twice: the caller stores its channels 0 to 15 alone), swc the
    channel stride of a block ([C, KH KW, 16] float32). pf: each tap's weight lines are prefetched
    CONV32_PREFETCH bytes ahead (a few pixel conv streams its weights from L3 or memory).

    grid (L, R, cs): the P = L R pixels are R output rows of L columns, cs bytes apart in a row
    (4 times the stride) and a kernel column 4 bytes apart (no dilation), so every broadcast
    address is one of KH R row bases plus a constant: no pixel offsets to keep in registers (the
    offset form held 8 of them and reloaded one from the stack per broadcast, measured 59 GMAC/s on
    resnet18's layer1 conv). args[4] (colb) is then the step of an output row in bytes, po unused.
    The values loaded are the same, so the bits are those of the offset form.

    direct (the grid of 8 columns of one row): two arguments more, (pc, sco): pc != 0 is the address
    of the tile's pixel 0 and channel 0 in the float64 result C (8 pixels 8 bytes apart, all 16 NQ
    channels present, sco bytes apart): each block's 8 pixel vectors are widened and transposed in
    registers, then stored as one vector of 8 pixels per channel; pc == 0 stores the tile in pt.
    The values stored are the float32 results widened, as the caller's copy of pt stores them
    (the copy took a third of resnet18's stem conv: 64 output channels of 3 input channels)."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    v16 = _lir.VectorType(f32, 16)
    fma = _fma32v_fn(builder, v16)
    Ci, xb, sxc, rowb, colb, po, pt, pw, sb, swc = args[:10]
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v16, [0.0] * 16)
    und = _lir.Constant(v16, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 16), [0] * 16)
    if grid is None:
        poff = [builder.load(builder.inttoptr(builder.add(po, c0(8 * p)), i64.as_pointer()), align=8)
                for p in range(P)]
    else:
        L, R, cs = grid
        assert L * R == P
        rs = colb
    boff = [c0(0)] + [builder.mul(sb, c0(q)) for q in range(1, NQ)]
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("conv32_loop")
    done = fn.append_basic_block("conv32_done")
    builder.cbranch(builder.icmp_signed(">", Ci, c0(0)), loop, done)
    builder.position_at_end(loop)
    c = builder.phi(i64)
    c.add_incoming(c0(0), pre)
    phis = [[builder.phi(v16) for _ in range(NQ)] for _ in range(P)]
    for row in phis:
        for ph in row:
            ph.add_incoming(zero, pre)
    acc = [list(row) for row in phis]
    wc = builder.add(pw, builder.mul(c, swc))
    xc = builder.add(xb, builder.mul(c, sxc))
    for u in range(KH):
        xr = builder.add(xc, builder.mul(c0(u), rowb))
        if grid is not None:
            xrr = [xr] + [builder.add(xr, builder.mul(rs, c0(r))) for r in range(1, R)]
        for v in range(KW):
            wa = builder.add(wc, c0(64 * (u * KW + v)))
            wq = [builder.add(wa, boff[q]) for q in range(NQ)]
            if pf:
                for q in range(NQ):
                    _prefetch(builder, builder.add(wq[q], c0(CONV32_PREFETCH)))
            wv = [builder.load(builder.inttoptr(wq[q], v16.as_pointer()), align=4) for q in range(NQ)]
            if grid is None:
                xa = builder.add(xr, builder.mul(c0(v), colb))
            for p in range(P):
                if grid is None:
                    ad = builder.add(xa, poff[p])
                else:
                    ad = builder.add(xrr[p // L], c0(4 * v + cs * (p % L)))
                xv = builder.load(builder.inttoptr(ad, f32.as_pointer()), align=4)
                xs = builder.shuffle_vector(builder.insert_element(und, xv, _lir.Constant(i32, 0)), und, splat)
                for q in range(NQ):
                    acc[p][q] = builder.call(fma, [xs, wv[q], acc[p][q]])
    cend = builder.block
    c1 = builder.add(c, c0(1))
    c.add_incoming(c1, cend)
    for p in range(P):
        for q in range(NQ):
            phis[p][q].add_incoming(acc[p][q], cend)
    builder.cbranch(builder.icmp_signed("<", c1, Ci), loop, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        for q in range(NQ):
            fin = builder.phi(v16)
            fin.add_incoming(zero, pre)
            fin.add_incoming(acc[p][q], cend)
            fins.append((p, q, fin))
    _conv32_store(builder, fins, pt, P, NQ, args[10:12] if direct else None)


def _conv32_intrinsic(KH, KW, P, NQ, pf, grid=None, direct=False):
    tag = f"{P}{'p' if pf else ''}" if grid is None else f"g{grid[0]}x{grid[1]}s{grid[2] // 4}{'p' if pf else ''}"
    tag += "d" if direct else ""
    fname = f"truestar_conv32_{KH}x{KW}_{tag}_{NQ}"
    na = 12 if direct else 10

    def body(typingctx):
        return _nt.void(*([_nt.intp] * na)), lambda context, builder, signature, args: (
            _outlined(builder, fname, na, lambda b, a: _conv32_ir(b, a, KH, KW, P, NQ, pf, grid, direct), args),
            context.get_dummy_value())[1]
    name = f"_conv32_{KH}x{KW}_{tag}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(na))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


# the grid tiles (_conv32_ir grid): (L, R, prefetch) per kernel size, each for strides 1 and 2;
# 8 columns of a row for wide outputs (resnet18's stem, layer1 and layer2), 4 x 2 and 2 x 2 pixels
# for the few pixel convs (layer3, layer4), whose weights stream and are prefetched
CONV32_GRIDS = ((8, 1, False), (4, 2, True), (2, 2, True))
for _kh, _kw in CONV32_TAPS:
    for _p in CONV32_PIX:
        globals()[f"_conv32_{_kh}x{_kw}_{_p}"] = _conv32_intrinsic(_kh, _kw, _p, CONV32_NQ, False)
        globals()[f"_conv32_{_kh}x{_kw}_{_p}p"] = _conv32_intrinsic(_kh, _kw, _p, CONV32_NQ, True)
    for _l, _r, _pf in CONV32_GRIDS:
        for _s in (1, 2):
            _g = _conv32_intrinsic(_kh, _kw, _l * _r, CONV32_NQ, _pf, (_l, _r, 4 * _s), _r == 1)
            globals()[f"_conv32_{_kh}x{_kw}_g{_l}x{_r}s{_s}"] = _g
del _kh, _kw, _p, _l, _r, _pf, _s, _g


def _vec_ok32(x, wb, C):
    """Whether conv_f32_KxK's tiles apply: float32 x and weight blocks, float64 C; decided at typing."""
    return False


@overload(_vec_ok32)
def _vec_ok32_impl(x, wb, C):
    ok = x.dtype == _nt.float32 and wb.dtype == _nt.float32 and C.dtype == _nt.float64
    return (lambda x, wb, C: True) if ok else (lambda x, wb, C: False)


@numba.njit(inline="always")
def _conv32_loops(x, wb, C, KH, KW, sh, sw, ph, pw, dh, dw, padval):
    """The float32 contract's loop nest on weight blocks (the layouts and values the tiles do not
    take): per output one float32 accumulator from +0.0, fma32 per product in (c, u, v) order, the
    pad value outside the input."""
    NB, Ci, H, W = x.shape
    MB = wb.shape[3]
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    pv = np.float32(padval)
    for f in numba.prange(NB * O):
        nn = f // O
        o = f % O
        for i in range(OH):
            for j in range(OW):
                acc = np.float32(0.0)
                for c in range(Ci):
                    for u in range(KH):
                        h = i * sh - ph + u * dh
                        for v in range(KW):
                            w = j * sw - pw + v * dw
                            xv = np.float32(x[nn, c, h, w]) if (0 <= h < H and 0 <= w < W) else pv
                            acc = _fma32(xv, np.float32(wb[o // MB, c, u * KW + v, o % MB]), acc)
                C[nn, o, i, j] = acc


def _conv32t_ir(builder, args, P, NQ, grid, pf=False, direct=False):
    """The tile of conv_f32_w (any kernel size, dilation and weight layout): _conv32_ir's grid tile
    with the reduction as one loop over the flattened index t = (c KH + u) KW + v, the window offset
    of each t read from a table (c sxc + u dh sxh + v dw 4 bytes) and its weights at t 64 bytes in
    each block: per t one offset load, NQ weight vector loads, one broadcast per pixel and P NQ
    fused multiply adds, in increasing t, the contract's order.
    args (addresses and strides in bytes): (Rt, xb, offs, rs, pt, pw, sb, 0, 0, 0): Rt = C KH KW,
    xb the input at the tile's pixel 0 window origin, offs the Rt int64 offsets, rs the step of an
    output row; pt, pw and sb as in _conv32_ir (blocks [C KH KW, 16] float32 each). grid (L, R, cs)
    and direct (two arguments more, pc and sco) as there."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    v16 = _lir.VectorType(f32, 16)
    fma = _fma32v_fn(builder, v16)
    Rt, xb, offs, rs, pt, pw, sb = args[:7]
    L, R, cs = grid
    assert L * R == P
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    zero = _lir.Constant(v16, [0.0] * 16)
    und = _lir.Constant(v16, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 16), [0] * 16)
    boff = [c0(0)] + [builder.mul(sb, c0(q)) for q in range(1, NQ)]
    rows = [c0(0)] + [builder.mul(rs, c0(r)) for r in range(1, R)]
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("conv32t_loop")
    done = fn.append_basic_block("conv32t_done")
    builder.cbranch(builder.icmp_signed(">", Rt, c0(0)), loop, done)
    builder.position_at_end(loop)
    t = builder.phi(i64)
    t.add_incoming(c0(0), pre)
    phis = [[builder.phi(v16) for _ in range(NQ)] for _ in range(P)]
    for row in phis:
        for ph in row:
            ph.add_incoming(zero, pre)
    acc = [list(row) for row in phis]
    off = builder.load(builder.inttoptr(builder.add(offs, builder.mul(t, c0(8))), i64.as_pointer()), align=8)
    wa = builder.add(pw, builder.mul(t, c0(64)))
    wq = [builder.add(wa, boff[q]) for q in range(NQ)]
    if pf:
        for q in range(NQ):
            _prefetch(builder, builder.add(wq[q], c0(CONV32_PREFETCH)))
    wv = [builder.load(builder.inttoptr(wq[q], v16.as_pointer()), align=4) for q in range(NQ)]
    xt = builder.add(xb, off)
    xr = [builder.add(xt, rows[r]) for r in range(R)]
    for p in range(P):
        ad = builder.add(xr[p // L], c0(cs * (p % L)))
        xv = builder.load(builder.inttoptr(ad, f32.as_pointer()), align=4)
        xs = builder.shuffle_vector(builder.insert_element(und, xv, _lir.Constant(i32, 0)), und, splat)
        for q in range(NQ):
            acc[p][q] = builder.call(fma, [xs, wv[q], acc[p][q]])
    tend = builder.block
    t1 = builder.add(t, c0(1))
    t.add_incoming(t1, tend)
    for p in range(P):
        for q in range(NQ):
            phis[p][q].add_incoming(acc[p][q], tend)
    builder.cbranch(builder.icmp_signed("<", t1, Rt), loop, done)
    builder.position_at_end(done)
    fins = []
    for p in range(P):
        for q in range(NQ):
            fin = builder.phi(v16)
            fin.add_incoming(zero, pre)
            fin.add_incoming(acc[p][q], tend)
            fins.append((p, q, fin))
    _conv32_store(builder, fins, pt, P, NQ, args[10:12] if direct else None)


def _conv32_store(builder, fins, pt, P, NQ, direct):
    """The end of a conv_f32 tile: the [P, 16 NQ] float32 results in pt, or (direct: (pc, sco), 4 to 8
    pixels of one row) when pc != 0 each block's 8 pixel vectors widened, transposed in registers
    and stored as one vector of 8 pixels per channel at pc + channel sco (_conv32_ir direct)."""
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    v16 = _lir.VectorType(f32, 16)
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731

    def tstore():
        for p, q, fin in fins:
            builder.store(fin, builder.inttoptr(builder.add(pt, c0(4 * (16 * NQ * p + 16 * q))), v16.as_pointer()),
                          align=4)
    if direct is None:
        tstore()
        return
    assert 4 <= P <= 8
    pc, sco = direct
    fn = builder.function
    v8d = _lir.VectorType(_lir.DoubleType(), 8)
    grid_v = {(p, q): fin for p, q, fin in fins}
    dblk = fn.append_basic_block("conv32_direct")
    tblk = fn.append_basic_block("conv32_tstore")
    end = fn.append_basic_block("conv32_end")
    builder.cbranch(builder.icmp_signed("!=", pc, c0(0)), dblk, tblk)
    builder.position_at_end(dblk)
    for q in range(NQ):
        for h in range(2):
            sel = _lir.Constant(_lir.VectorType(i32, 8), [8 * h + k for k in range(8)])
            rows = [builder.fpext(builder.shuffle_vector(grid_v[(p, q)], grid_v[(p, q)], sel), v8d) for p in range(P)]
            rows += [_lir.Constant(v8d, [0.0] * 8)] * (8 - P)   # a narrow tile of 6 or 4 pixels: lanes P to 7 unused
            cols = _transpose8(builder, rows)
            for m in range(8):
                ad = builder.add(pc, builder.mul(c0(16 * q + 8 * h + m), sco))
                if P == 8:
                    builder.store(cols[m], builder.inttoptr(ad, v8d.as_pointer()), align=8)
                else:   # fewer pixels: 4, then 2, then 1 values (lanes 0 to P - 1)
                    s0 = 0
                    for w in (4, 2, 1):
                        if s0 + w > P:
                            continue
                        part = builder.shuffle_vector(cols[m], cols[m], _lir.Constant(_lir.VectorType(i32, w), list(range(s0, s0 + w))))
                        vt = _lir.VectorType(_lir.DoubleType(), w)
                        builder.store(part, builder.inttoptr(builder.add(ad, c0(8 * s0)), vt.as_pointer()), align=8)
                        s0 += w
    builder.branch(end)
    builder.position_at_end(tblk)
    tstore()
    builder.branch(end)
    builder.position_at_end(end)


def _conv32t_intrinsic(P, NQ, grid, pf, direct):
    tag = f"g{grid[0]}x{grid[1]}s{grid[2] // 4}{'p' if pf else ''}{'d' if direct else ''}"
    fname = f"truestar_conv32t_{tag}_{NQ}"
    na = 12 if direct else 10

    def body(typingctx):
        return _nt.void(*([_nt.intp] * na)), lambda context, builder, signature, args: (
            _outlined(builder, fname, na, lambda b, a: _conv32t_ir(b, a, P, NQ, grid, pf, direct), args),
            context.get_dummy_value())[1]
    name = f"_conv32t_{tag}"
    ns = {"body": body}
    exec(f"def {name}(typingctx, {', '.join(f'a{i}' for i in range(na))}):\n    return body(typingctx)\n", ns)
    return intrinsic(ns[name])


for _l, _r, _pf in CONV32_GRIDS:
    for _s in (1, 2):
        globals()[f"_conv32t_g{_l}x{_r}s{_s}"] = _conv32t_intrinsic(_l * _r, CONV32_NQ, (_l, _r, 4 * _s), _pf, _r == 1)
for _l, _r, _pf in CONV32_NGRIDS:     # the narrow tiles (CONV32_NARROW): one block of 16 channels
    for _s in (1, 2):
        globals()[f"_conv32t_n{_l}x{_r}s{_s}"] = _conv32t_intrinsic(_l * _r, 1, (_l, _r, 4 * _s), _pf, _r == 1)
del _l, _r, _pf, _s


@numba.njit(inline="always")
def _empty32(n):
    """n float32 values (uninitialized) from a WALIGN byte boundary (_empty64 for float32 blocks)."""
    raw = np.empty(n + WALIGN // 4 - 1, np.float32)
    k = ((WALIGN - np.int64(raw.ctypes.data) % WALIGN) % WALIGN) // 4
    return raw[k:k + n]


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_f32_w(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """conv_f32_w: the float32 contract's convolution of any kernel size with a float32 weight
    [O, C, KH, KW] of any strides (a weight of the step, a kernel size without a conv_f32_KxK
    entry): the weight copied into blocks of 16 output channels per call, the input into its
    padded float32 copy (or read in place), then the tiles of _conv32t_ir; strides other than 1
    and 2, other dtypes and pad values no float32 holds take _conv32_loops. The bits of the loop
    nest, as conv_f32_KxK's."""
    if ph < 0 or pw < 0:
        x = x[:, :, max(-ph, 0):, max(-pw, 0):]
        ph = max(ph, 0)
        pw = max(pw, 0)
    NB, Ci, H, W = x.shape
    O, _, KH, KW = wt.shape
    OH, OW = C.shape[2], C.shape[3]
    MB = CONV32_MB
    nbk = (O + MB - 1) // MB
    KK = KH * KW
    wb = _empty32(nbk * Ci * KK * MB).reshape((nbk, Ci, KK, MB))
    for f in numba.prange(nbk * Ci):
        b = f // Ci
        c = f % Ci
        o0 = b * MB
        no = min(MB, O - o0)
        for u in range(KH):
            for v in range(KW):
                for m in range(no):
                    wb[b, c, u * KW + v, m] = wt[o0 + m, c, u, v]
                for m in range(no, MB):
                    wb[b, c, u * KW + v, m] = 0.0
    nr = NB * OH * OW
    if not (_vec_ok32(x, wb, C) and sw >= 1 and sw <= 2 and sh > 0 and dh > 0 and dw > 0 and nr > 0 and O > 0
            and Ci > 0 and np.float64(np.float32(padval)) == padval):
        _conv32_loops(x, wb, C, KH, KW, sh, sw, ph, pw, dh, dw, padval)
        _keep(wb)
        return
    if OW >= 8:
        L, R = 8, 1
    elif OW >= 4:
        L, R = 4, 2
    else:
        L, R = 2, 2
    ntw = (OW + L - 1) // L
    nth = (OH + R - 1) // R
    HG = (nth * R - 1) * sh + (KH - 1) * dh + 1
    WG = (ntw * L - 1) * sw + (KW - 1) * dw + 1
    xg = np.empty((1, 1, 1, 1), np.float32)
    if ph == 0 and pw == 0 and H >= HG and W >= WG and x.strides[3] == 4:
        gxb = np.int64(x.ctypes.data)
        gsn, gsc, gsh = x.strides[0], x.strides[1], x.strides[2]
    else:
        xg = np.empty((NB, Ci, HG, WG), np.float32)
        _padcopy(x, xg, ph, pw, padval)
        gxb = np.int64(xg.ctypes.data)
        gsn, gsc, gsh = xg.strides[0], xg.strides[1], xg.strides[2]
    Rt = Ci * KK
    offs = np.empty(Rt, np.int64)
    for t in range(Rt):
        v = t % KW
        u = (t // KW) % KH
        c = t // KK
        offs[t] = c * gsc + u * dh * gsh + v * dw * 4
    NQ = CONV32_NQ
    ng = (nbk + NQ - 1) // NQ
    pwb = np.int64(wb.ctypes.data)
    poffs = np.int64(offs.ctypes.data)
    sb = wb.strides[0]
    nt = NB * nth * ntw
    pc0 = np.int64(C.ctypes.data)
    rs = sh * gsh
    pf = nr <= 32
    for f in numba.prange(ng * nt):
        k = f % nt                   # pixels fastest: one thread's range reads the same weights
        g = f // nt
        tw = k % ntw
        t2 = k // ntw
        th = t2 % nth
        nn = t2 // nth
        b0 = g * NQ
        sbq = sb if b0 + 1 < nbk else 0
        T = np.empty((L * R, MB * NQ), np.float32)
        pt = np.int64(T.ctypes.data)
        xb = gxb + nn * gsn + th * R * rs + tw * L * sw * 4
        pwg = pwb + b0 * sb
        o0 = b0 * MB
        no = min(MB * NQ, O - o0)
        full = False
        if L == 8:
            full = tw * L + L <= OW and no == MB * NQ and sbq != 0 and C.strides[3] == 8
            pcd = pc0 + nn * C.strides[0] + o0 * C.strides[1] + th * C.strides[2] + tw * L * 8 if full else 0
            if sw == 1:
                _conv32t_g8x1s1(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0, pcd, C.strides[1])
            else:
                _conv32t_g8x1s2(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0, pcd, C.strides[1])
        elif L == 4:
            if sw == 1:
                _conv32t_g4x2s1(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0)
            else:
                _conv32t_g4x2s2(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0)
        else:
            if sw == 1:
                _conv32t_g2x2s1(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0)
            else:
                _conv32t_g2x2s2(Rt, xb, poffs, rs, pt, pwg, sbq, 0, 0, 0)
        for r in range(0 if full else R):
            oh = th * R + r
            if oh < OH:
                for m in range(no):
                    for z in range(min(L, OW - tw * L)):
                        C[nn, o0 + m, oh, tw * L + z] = T[r * L + z, m]
    _keep(offs)
    _keep(xg)
    _keep(x)
    _keep(wb)
    _keep(C)


_CONV_BODY_F32 = r'''
@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_conv_f32_{K}(x, wb, C, sh, sw, ph, pw, dh, dw, padval):
    if ph < 0 or pw < 0:
        # a padded feed of a wider conv read by this one (compiler/lower.py _pad_feeds): the window
        # starts -ph rows and -pw columns into it, so the view from there with no padding
        x = x[:, :, max(-ph, 0):, max(-pw, 0):]
        ph = max(ph, 0)
        pw = max(pw, 0)
    NB, Ci, H, W = x.shape
    nbk, _, NT, MB = wb.shape
    KH = {N}
    KW = {N}
    O, OH, OW = C.shape[1], C.shape[2], C.shape[3]
    nr = NB * OH * OW
    if not (_vec_ok32(x, wb, C) and MB == CONV32_MB and NT == KH * KW and nbk == (O + MB - 1) // MB
            and wb.strides[3] == 4 and wb.strides[2] == 4 * MB and wb.strides[1] % 4 == 0
            and wb.strides[0] % 4 == 0 and np.float64(np.float32(padval)) == padval and nr > 0 and O > 0
            and Ci > 0 and sh > 0 and sw > 0 and dh > 0 and dw > 0):
        _conv32_loops(x, wb, C, KH, KW, sh, sw, ph, pw, dh, dw, padval)
        return
    NQ = CONV32_NQ
    ng = (nbk + NQ - 1) // NQ
    pwb = np.int64(wb.ctypes.data)
    sb, sc = wb.strides[0], wb.strides[1]
    if dw == 1 and (sw <= 2 or (KH == 1 and KW == 1)):
        # the grid tiles: L columns by R rows of output pixels per tile, the input copy (or the
        # input in place) spanning whole tiles, so a tile past the last row or column reads
        # allocated values it does not store
        nar = CONV32_NARROW and sc == NT * 4 * MB
        if nar:
            # one block of 16 channels per tile (CONV32_NGRIDS, _conv32t_ir: one tap per step of its
            # loop, its window offset from a table)
            NQ = 1
            ng = nbk
            # the shape with the fewest computed pixels (a tile past the output's edge computes its
            # whole width), weighted by the time per computed pixel measured on the EPYC 7R13: 6 x 1
            # 20, 4 x 1 21, 3 x 2 and 2 x 3 22 (the 1 x 1 rows store from registers)
            L, R = 6, 1
            cbest = (OW + 5) // 6 * 6 * OH * 20
            cq = (OW + 2) // 3 * 3 * ((OH + 1) // 2 * 2) * 22
            if cq < cbest:
                L, R, cbest = 3, 2, cq
            cq = (OW + 1) // 2 * 2 * ((OH + 2) // 3 * 3) * 22
            if cq < cbest:
                L, R, cbest = 2, 3, cq
            cq = (OW + 3) // 4 * 4 * OH * 21
            if cq < cbest:
                L, R, cbest = 4, 1, cq
        elif OW >= 8:
            L, R = 8, 1
        elif OW >= 4:
            L, R = 4, 2
        else:
            L, R = 2, 2
        ntw = (OW + L - 1) // L
        nth = (OH + R - 1) // R
        HG = (nth * R - 1) * sh + (KH - 1) * dh + 1
        WG = (ntw * L - 1) * sw + KW
        xg = np.empty((1, 1, 1, 1), np.float32)
        if ph == 0 and pw == 0 and H >= HG and W >= WG and x.strides[3] == 4 and sw <= 2:
            gxb = np.int64(x.ctypes.data)
            gsn, gsc, gsh = x.strides[0], x.strides[1], x.strides[2]
            ysh, ysw = sh, sw
        else:
            if KH == 1 and KW == 1:
                xg = np.empty((NB, Ci, nth * R, ntw * L), np.float32)
                _padcopy1(x, xg, sh, sw, ph, pw, padval)
                ysh, ysw = 1, 1
            else:
                xg = np.empty((NB, Ci, HG, WG), np.float32)
                _padcopy(x, xg, ph, pw, padval)
                ysh, ysw = sh, sw
            gxb = np.int64(xg.ctypes.data)
            gsn, gsc, gsh = xg.strides[0], xg.strides[1], xg.strides[2]
        nt = NB * nth * ntw
        pc0 = np.int64(C.ctypes.data)
        rs = ysh * gsh
        grb = gsh * dh
        Rt = Ci * NT
        offs = np.empty(Rt if nar else 1, np.int64)
        if nar:
            # the narrow tiles (_conv32t_ir): the window offset of each flattened tap t = (c KH + u) KW
            # + v from the tile's window origin; its weights at t 64 bytes in the block
            for t in range(Rt):
                offs[t] = (t // NT) * gsc + ((t // KW) % KH) * grb + (t % KW) * 4
        poffs = np.int64(offs.ctypes.data)
        for f in numba.prange(ng * nt):
            k = f % nt                   # pixels fastest: one thread's range reads the same weights
            g = f // nt
            tw = k % ntw
            t2 = k // ntw
            th = t2 % nth
            nn = t2 // nth
            b0 = g * NQ
            sbq = sb if b0 + 1 < nbk else 0
            T = np.empty((L * R, MB * NQ), np.float32)
            pt = np.int64(T.ctypes.data)
            xb = gxb + nn * gsn + th * R * rs + tw * L * ysw * 4
            pwg = pwb + b0 * sb
            o0 = b0 * MB
            no = min(MB * NQ, O - o0)
            full = False
            if nar:
                if R == 1:
                    # a full tile stores in C from registers (_conv32t_ir direct)
                    full = tw * L + L <= OW and no == MB and C.strides[3] == 8
                    pcd = pc0 + nn * C.strides[0] + o0 * C.strides[1] + th * C.strides[2] + tw * L * 8 if full else 0
                    if L == 4:
                        if ysw == 1:
                            _conv32t_n4x1s1(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0, pcd, C.strides[1])
                        else:
                            _conv32t_n4x1s2(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0, pcd, C.strides[1])
                    else:
                        if ysw == 1:
                            _conv32t_n6x1s1(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0, pcd, C.strides[1])
                        else:
                            _conv32t_n6x1s2(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0, pcd, C.strides[1])
                elif L == 3:
                    if ysw == 1:
                        _conv32t_n3x2s1(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0)
                    else:
                        _conv32t_n3x2s2(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0)
                else:
                    if ysw == 1:
                        _conv32t_n2x3s1(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0)
                    else:
                        _conv32t_n2x3s2(Rt, xb, poffs, rs, pt, pwg, 0, 0, 0, 0)
            elif L == 8:
                # a full tile stores in C from registers (_conv32_ir direct)
                full = tw * L + L <= OW and no == MB * NQ and sbq != 0 and C.strides[3] == 8
                pcd = pc0 + nn * C.strides[0] + o0 * C.strides[1] + th * C.strides[2] + tw * L * 8 if full else 0
                if ysw == 1:
                    _conv32_{K}_g8x1s1(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc, pcd, C.strides[1])
                else:
                    _conv32_{K}_g8x1s2(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc, pcd, C.strides[1])
            elif L == 4:
                if ysw == 1:
                    _conv32_{K}_g4x2s1(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc)
                else:
                    _conv32_{K}_g4x2s2(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc)
            else:
                if ysw == 1:
                    _conv32_{K}_g2x2s1(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc)
                else:
                    _conv32_{K}_g2x2s2(Ci, xb, gsc, grb, rs, 0, pt, pwg, sbq, sc)
            for r in range(0 if full else R):
                oh = th * R + r
                if oh < OH:
                    for m in range(no):
                        for z in range(min(L, OW - tw * L)):
                            C[nn, o0 + m, oh, tw * L + z] = T[r * L + z, m]
        _keep(offs)
        _keep(xg)
        _keep(x)
        _keep(wb)
        _keep(C)
        return
    HR = (OH - 1) * sh + (KH - 1) * dh + 1
    WR = (OW - 1) * sw + (KW - 1) * dw + 1
    xp = np.empty((1, 1, 1, 1), np.float32)
    if ph == 0 and pw == 0 and H >= HR and W >= WR and x.strides[3] == 4:
        # the input in place: no padding to add (a 1 x 1 conv, a padded feed)
        pxb = np.int64(x.ctypes.data)
        sxn, sxc, sxh = x.strides[0], x.strides[1], x.strides[2]
    else:
        if KH == 1 and KW == 1:
            xp = np.empty((NB, Ci, OH, OW), np.float32)
            _padcopy1(x, xp, sh, sw, ph, pw, padval)
            sh = 1
            sw = 1
        else:
            xp = np.empty((NB, Ci, HR, WR), np.float32)
            _padcopy(x, xp, ph, pw, padval)
        pxb = np.int64(xp.ctypes.data)
        sxn, sxc, sxh = xp.strides[0], xp.strides[1], xp.strides[2]
    P = 8 if nr >= 8 else 4
    npt = (nr + P - 1) // P
    po = np.empty(npt * P, np.int64)
    for k in range(npt * P):
        px = min(k, nr - 1)
        ow = px % OW
        t2 = px // OW
        po[k] = (t2 // OH) * sxn + (t2 % OH) * sh * sxh + ow * sw * 4
    pf = nr <= 32                    # few pixels: the weights stream, prefetched
    ppo = np.int64(po.ctypes.data)   # read through these addresses only: _keep below
    rowb = sxh * dh
    colb = 4 * dw
    for f in numba.prange(ng * npt):
        k = f % npt                  # pixels fastest: one thread's range reads the same weights
        g = f // npt
        b0 = g * NQ
        sbq = sb if b0 + 1 < nbk else 0
        T = np.empty((P, MB * NQ), np.float32)
        pt = np.int64(T.ctypes.data)
        pk = ppo + 8 * P * k
        pwg = pwb + b0 * sb
        if P == 8:
            if pf:
                _conv32_{K}_8p(Ci, pxb, sxc, rowb, colb, pk, pt, pwg, sbq, sc)
            else:
                _conv32_{K}_8(Ci, pxb, sxc, rowb, colb, pk, pt, pwg, sbq, sc)
        else:
            _conv32_{K}_4p(Ci, pxb, sxc, rowb, colb, pk, pt, pwg, sbq, sc)
        o0 = b0 * MB
        no = min(MB * NQ, O - o0)
        for z in range(min(P, nr - k * P)):
            px = k * P + z
            ow = px % OW
            t2 = px // OW
            oh = t2 % OH
            nn = t2 // OH
            for m in range(no):
                C[nn, o0 + m, oh, ow] = T[z, m]
    _keep(po)
    _keep(xp)
    _keep(x)
    _keep(wb)
'''
_CONV_BODY_F32_LINE = sys._getframe().f_lineno - _CONV_BODY_F32.count("\n") - 1
for _k in CONV32_TAPS:
    _define(_CONV_BODY_F32, _CONV_BODY_F32_LINE, K=f"{_k[0]}x{_k[1]}", N=str(_k[0]))
del _k


# ----------------------------------------------------------------------------- external entry points
# numba links the code of every njit function a kernel calls into that kernel and optimizes and
# compiles it again there: each generated kernel that called contract paid for compiling contract
# (2.3 s before the register tiles, 4.1 s after, measured on OVH). So generated kernels call the
# shared kernels through C symbols instead: each shared kernel is compiled once into a cfunc
# (cached on disk like any numba function), its address is registered with LLVM under a fixed
# name (need), and the generated kernel declares that name as an external function. The calls
# from Python (tests, scripts) run the same compiled kernels directly.

import llvmlite.binding as _llb  # noqa: E402

_REG = {}


@intrinsic
def _pf32(typingctx, addr):
    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], _lir.FloatType().as_pointer())
    return _nt.CPointer(_nt.float32)(_nt.int64), codegen


@intrinsic
def _pf64(typingctx, addr):
    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], _lir.DoubleType().as_pointer())
    return _nt.CPointer(_nt.float64)(_nt.int64), codegen


_as_strided = np.lib.stride_tricks.as_strided


@numba.njit(inline="always")
def _v2(p, a0, a1, t0, t1):
    return _as_strided(numba.carray(p, (1,)), shape=(a0, a1), strides=(t0, t1))


@numba.njit(inline="always")
def _v4(p, a0, a1, a2, a3, t0, t1, t2, t3):
    return _as_strided(numba.carray(p, (1,)), shape=(a0, a1, a2, a3), strides=(t0, t1, t2, t3))


@numba.njit(inline="always")
def _v5(p, a0, a1, a2, a3, a4, t0, t1, t2, t3, t4):
    return _as_strided(numba.carray(p, (1,)), shape=(a0, a1, a2, a3, a4), strides=(t0, t1, t2, t3, t4))


def _code(*arrs):
    """dtype code of the float32 / float64 operands (bit i set: operand i is float64)."""
    return sum((1 << i) for i, a in enumerate(arrs) if a.dtype == _nt.float64)


def need(name):
    """Compile (or load from numba's cache) the cfunc of shared kernel ``name`` and register its
    address under its symbol; generated kernels call this (bind, their overloads) before numba
    loads or links them. A compile of it a worker process started (cpu_procs.submit_shared) is
    waited for first: the cfunc then loads from numba's cache. In a worker compiling generated
    kernels (stub_symbols) the symbol gets a placeholder address and None is returned."""
    f = _REG.get(name)
    if f is None:
        if _STUB[0]:
            if name not in _STUBBED:
                _llb.add_symbol(f"truestar_shared_{name}", _placeholder())
                _STUBBED.add(name)
            return None
        for dep in _NEEDS.get(name, ()):     # symbols the cfunc itself calls, registered before it
            need(dep)
        from . import cpu_procs
        job = cpu_procs.shared_job(name)
        if job is not None:
            try:
                job.result()
            except Exception:  # noqa: BLE001 (the worker failed: compiled here, as before)
                pass
        # the cfuncs run parallel loops: the threading layer's symbols (allocate_sched, ...) must
        # be loaded before a cached cfunc is (a new process loading one failed: LLVM symbol not found)
        from numba.np.ufunc.parallel import _launch_threads
        _launch_threads()
        mark = _first_build(name)
        f = _REG[name] = numba.cfunc(_SIGS[name], cache=True, parallel=True)(globals()[f"_c_{name}"])
        _llb.add_symbol(f"truestar_shared_{name}", f.address)
        _STUBBED.discard(name)
        if mark is not None:
            try:
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.touch()
            except OSError:
                pass
    return f


_STUB = [False]      # placeholder symbols instead of compiles (a compile worker's generated kernels)
_STUBBED = set()     # names registered with the placeholder
_PLACEHOLDER = []


def stub_symbols(on: bool) -> None:
    """In a compile worker (kernel/cpu_procs.py): while on, need registers a placeholder address
    for a shared kernel not compiled in this process instead of compiling it. The worker compiles
    generated kernels only to write numba's disk cache, which holds the object code before its
    symbols are resolved; it never runs them."""
    _STUB[0] = bool(on)


def _placeholder() -> int:
    if not _PLACEHOLDER:
        import ctypes
        _PLACEHOLDER.append(ctypes.CFUNCTYPE(None)(lambda: None))
    import ctypes
    return ctypes.cast(_PLACEHOLDER[0], ctypes.c_void_p).value


def built(name) -> bool:
    """Whether this machine built shared kernel ``name`` before (its marker file, _first_build)."""
    try:
        return _mark(name).exists()
    except Exception:  # noqa: BLE001
        return False


def _mark(name, src=None):
    import os

    from .compiler import cache_dir

    st = os.stat(src or __file__)
    return cache_dir() / "shared_built" / f"{name}-numba{numba.__version__}-{st.st_size}-{st.st_mtime_ns}"


def note_first_build() -> None:
    """The one line a process prints when it starts building shared kernels (_first_build)."""
    if not _NOTED:
        _NOTED.append(True)
        print("truestar: building Truestar's shared CPU kernels once on this machine (it can take a "
              "minute or two; later runs load them from numba's cache)", file=sys.stderr, flush=True)


def _first_build(name):
    """The marker file of shared kernel ``name`` when this machine has not built it yet (for this
    source file and numba version), else None; the first such kernel of a process prints a note on
    stderr.

    numba keeps a built cfunc in its own cache, so the build happens once per machine, but the
    larger kernels (contract) take one to two minutes there with nothing else printed: on a fresh
    install the first compiled call looked hung (119 s on a 64 vCPU Linux server, 96 s on a
    Windows desktop, 2026-12-06)."""
    try:
        mark = _mark(name)
        if mark.exists():
            return None
    except Exception:  # noqa: BLE001  (the note is a courtesy: never fail a build over it)
        return None
    note_first_build()
    return mark


_NOTED = []  # the first kernel this process noted (one note per process)


_I = _nt.int64
_NEEDS = {"contract_pnl": ("contract_c0", "contract_c1")}    # contract_pnl's copy back form calls contract's symbol


def _inline(impl_name):
    """``_inl_*``: the body of njit function ``impl_name`` for the cfuncs, inlined into each of them
    (numba inline="always") instead of compiled on its own and then linked: numba compiled a
    separately compiled callee twice, once alone and once again inside the cfunc that links it, and
    the shared bodies take tens of seconds each. The cfunc is compiled with parallel=True, so the
    inlined parallel loops are the same parallel loops; the operations and their order are the
    body's, so are the bits. Python calls (contract, conv_*) still run the _impl_* dispatchers."""
    f = globals()[impl_name]
    globals()["_inl_" + impl_name[len("_impl_"):]] = numba.njit(inline="always", fastmath=False)(f.py_func)


_inline("_impl_contract")

# One cfunc per dtype code (_code: bit 0 A float64, bit 1 B float64), so a program builds only the
# forms it calls: a float32 program needs code 0 alone. One cfunc holding all four forms compiled
# four specializations of _impl_contract, then compiled them again linked into the cfunc, on the
# first compiled call of every new install (most of its 96 to 119 s, 2026-12-06).
_CONTRACT_ENTRY = r"""
def _c_contract_c{CODE}(pa, a0, a1, a2, a3, s0, s1, s2, s3, pb, b0, b1, b2, b3, b4, t0, t1, t2, t3, t4,
                pc, c0, c1, u0, u1, code, q0, nr):
    _inl_contract(_v4(_p{A}(pa), a0, a1, a2, a3, s0, s1, s2, s3),
                  _v5(_p{B}(pb), b0, b1, b2, b3, b4, t0, t1, t2, t3, t4),
                  _v2(_pf64(pc), c0, c1, u0, u1), q0, nr)
"""
_CONTRACT_ENTRY_LINE = sys._getframe().f_lineno - _CONTRACT_ENTRY.count("\n") - 1
_CODE_PTRS = (("f32", "f32"), ("f64", "f32"), ("f32", "f64"), ("f64", "f64"))
for _c, (_a, _b) in enumerate(_CODE_PTRS):
    _define(_CONTRACT_ENTRY, _CONTRACT_ENTRY_LINE, CODE=str(_c), A=_a, B=_b)
del _c, _a, _b

_CONTRACT_SIG = _nt.void(*([_I] * 28))
_X_contract = tuple(_nt.ExternalFunction(f"truestar_shared_contract_c{c}", _CONTRACT_SIG) for c in range(4))


def contract(A, B, C, q0, nr):
    """Rows q0 .. q0 + nr of the flattened rows of A into C (_impl_contract); from numba code a
    call of the external symbol of its dtype code (need)."""
    return _impl_contract(A, B, C, q0, nr)


@overload(contract)
def _contract_ext(A, B, C, q0, nr):
    code = _code(A, B)
    need(f"contract_c{code}")
    X = _X_contract[code]

    def impl(A, B, C, q0, nr):
        X(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
          A.strides[0], A.strides[1], A.strides[2], A.strides[3],
          np.int64(B.ctypes.data), B.shape[0], B.shape[1], B.shape[2], B.shape[3], B.shape[4],
          B.strides[0], B.strides[1], B.strides[2], B.strides[3], B.strides[4],
          np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
          code, q0, nr)
    return impl

@numba.njit(cache=True)
def direct32(A, B, C, nr):
    """Whether contract32 stores its float32 results from the register tiles (else it runs
    contract into float64 accumulators and stores them as the generated epilogue does): float32
    operands, direct_b's layout, contiguous float32 columns of C, and at most AW_MAX values of A."""
    K = A.shape[3]
    return ((B.strides[4] == 4 or B.shape[4] <= 1)
            and B.shape[4] % VEC_COLS == 0 and B.strides[3] % 4 == 0 and A.strides[3] % 4 == 0
            and C.strides[1] == 4 and C.strides[0] % 4 == 0 and nr * K <= AW_MAX)


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_contract32(A, B, C, q0, nr):
    """contract with float32 results: C [nr or more, N] float32 gets each float64 accumulator
    rounded to float32, a NaN as the canonical quiet NaN: the stores of a generated kernel whose
    output is the product itself (``y = sum_k a b``, a weight gradient dW = dY^T X), so the
    kernel needs no float64 buffer of the whole product and no epilogue pass. Same accumulators,
    so the same bits as contract and the epilogue."""
    R0, R1, R2, K = A.shape
    N = B.shape[4]
    if not direct32(A, B, C, nr):
        T = np.empty((nr, N))
        _impl_contract(A, B, T, q0, nr)
        Cb = C.view(np.int32)
        for i in numba.prange(nr):
            for n in range(N):
                v = T[i, n]
                if v != v:
                    Cb[i, n] = 0x7FC00000
                else:
                    C[i, n] = v
        return
    e0 = R0 if B.strides[0] != 0 else 1
    e1 = R1 if B.strides[1] != 0 else 1
    e2 = R2 if B.strides[2] != 0 else 1
    nkb = (K + 31) // 32
    nct = (N + TILE_COLS - 1) // TILE_COLS
    Bp = np.empty((e0 * e1 * e2, nct, K, TILE_COLS))
    for c in numba.prange(e0 * e1 * e2 * nct * nkb):
        kb = (c % nkb) * 32
        c2 = c // nkb
        jt = c2 % nct
        t = c2 // nct
        p2 = t % e2
        t2 = t // e2
        p1 = t2 % e1
        p0 = t2 // e1
        j0 = jt * TILE_COLS
        ne = min(TILE_COLS, N - j0)
        pbs = np.int64(B.ctypes.data) + p0 * B.strides[0] + p1 * B.strides[1] + p2 * B.strides[2] + 4 * j0
        Bd = Bp[(p0 * e1 + p1) * e2 + p2, jt]
        for k in range(kb, min(kb + 32, K)):
            src = _crow(B, pbs + k * B.strides[3], ne)
            dst = Bd[k]
            for u in range(ne):
                dst[u] = _wide(src[u])
    Aa = np.empty((nr, K))
    for i in numba.prange(nr):
        r = q0 + i
        a2 = r % R2
        t = r // R2
        a1 = t % R1
        a0 = t // R1
        dst = Aa[i]
        if A.strides[3] == 4:
            src = _crow(A, np.int64(A.ctypes.data) + a0 * A.strides[0] + a1 * A.strides[1] + a2 * A.strides[2], K)
            for k in range(K):
                dst[k] = _wide(src[k])
        else:
            for k in range(K):
                dst[k] = _wide(A[a0, a1, a2, k])
    paa = np.int64(Aa.ctypes.data)
    pbp = np.int64(Bp.ctypes.data)
    scr = C.strides[0] // 4
    nrt = (nr + TILE_ROWS - 1) // TILE_ROWS
    for f in numba.prange(nrt * nct):
        # rows fastest, as contract's vector form
        q = (f % nrt) * TILE_ROWS
        jt = f // nrt
        j0 = jt * TILE_COLS
        n = min(TILE_COLS, N - j0)
        nv = min(TILE_ROWS, nr - q)
        blk = np.empty(TILE_ROWS, dtype=np.int64)
        for v in range(nv):
            r = q0 + q + v
            r2 = r % R2
            t = r // R2
            r1 = t % R1
            r0 = t // R1
            blk[v] = ((r0 if e0 > 1 else 0) * e1 + (r1 if e1 > 1 else 0)) * e2 + (r2 if e2 > 1 else 0)
        shared = nv == TILE_ROWS
        for v in range(1, nv):
            if blk[v] != blk[0]:
                shared = False
        paw = paa + 8 * K * q
        pcq = np.int64(C.ctypes.data) + 4 * (q * scr + j0)
        if shared:
            pb = pbp + 8 * ((blk[0] * nct + jt) * K * TILE_COLS)
            for jc in range(0, n, VEC_COLS):
                _tile4w32(paw, paw + 8 * K, paw + 16 * K, paw + 24 * K, 1, pb + 8 * jc, TILE_COLS, pcq + 4 * jc,
                          scr, K)
        else:
            for v in range(nv):
                pb = pbp + 8 * ((blk[v] * nct + jt) * K * TILE_COLS)
                for jc in range(0, n, VEC_COLS):
                    _tile1w32(paw + 8 * K * v, 1, pb + 8 * jc, TILE_COLS, pcq + 4 * (v * scr + jc), scr, K)
    _keep(Bp)
    _keep(Aa)


_inline("_impl_contract32")


def _c_contract32(pa, a0, a1, a2, a3, s0, s1, s2, s3, pb, b0, b1, b2, b3, b4, t0, t1, t2, t3, t4,
                  pc, c0, c1, u0, u1, code, q0, nr):
    _inl_contract32(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3),
                    _v5(_pf32(pb), b0, b1, b2, b3, b4, t0, t1, t2, t3, t4),
                    _v2(_pf32(pc), c0, c1, u0, u1), q0, nr)


_X_contract32 = _nt.ExternalFunction("truestar_shared_contract32", _nt.void(*([_I] * 28)))


def contract32(A, B, C, q0, nr):
    """contract into float32 results (_impl_contract32): float32 A and B, C float32 [nr, N]; from
    numba code a call of the external symbol (need)."""
    return _impl_contract32(A, B, C, q0, nr)


@overload(contract32)
def _contract32_ext(A, B, C, q0, nr):
    need("contract32")

    def impl(A, B, C, q0, nr):
        _X_contract32(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
                      A.strides[0], A.strides[1], A.strides[2], A.strides[3],
                      np.int64(B.ctypes.data), B.shape[0], B.shape[1], B.shape[2], B.shape[3], B.shape[4],
                      B.strides[0], B.strides[1], B.strides[2], B.strides[3], B.strides[4],
                      np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
                      0, q0, nr)
    return impl


@numba.njit(inline="always")
def _pnl_tasks(C, paw, pp, pc0, scr, K, nr, f0, f1):
    """Tasks f0 .. f1 of contract_pnl's in place form: task f is row f % nr of A (rows fastest:
    the rows of a panel run while it is in cache) against panel f // nr."""
    N = C.shape[1]
    T = np.empty(PNL_W)
    for f in range(f0, f1):
        b = f // nr
        rl = f % nr
        if (b + 1) * PNL_W <= N:
            _mvp(paw + 8 * K * rl, pp + 4 * PNL_W * K * b, pc0 + rl * scr + 8 * PNL_W * b, K)
        else:
            _mvp(paw + 8 * K * rl, pp + 4 * PNL_W * K * b, np.int64(T.ctypes.data), K)
            for u in range(N - b * PNL_W):
                C[rl, b * PNL_W + u] = T[u]
    _keep(T)


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_contract_pnl(A, P, C, q0, nr):
    """contract of rows q0 .. q0 + nr of A against a constant weight W [N, K] stored in column
    panels P [ceil(N / PNL_W), K, PNL_W] (P[n // PNL_W, k, n % PNL_W] is W[n, k], the columns after
    N zero): C[r - q0, n] for n < N = C.shape[1].

    Few rows (pnl_ok): each row of A widened once (exact) into Aw, then each panel by _mvp_ir, one
    contiguous range of panels per thread (each thread streams its part of the weight in address
    order); a last panel past N computes into T and stores its columns before N. Products of at
    most MVW_SERIAL run on the calling thread. Other cases copy the panels back to W and run
    contract on it. Every column is the same sum: from 0.0, k in order, one fma of the widened
    values per k, as contract's forms."""
    R0, R1, R2, K = A.shape
    nb = P.shape[0]
    PW = P.shape[2]
    N = C.shape[1]
    if pnl_ok(A, P, C, nr):
        Aw = np.empty((nr, K))
        for rl in range(nr):
            r = q0 + rl
            t = r // R2
            Ar = A[t // R1, t % R1, r % R2]
            for k in range(K):
                Aw[rl, k] = _wide(Ar[k])
        paw = np.int64(Aw.ctypes.data)
        pp = np.int64(P.ctypes.data)
        pc0 = np.int64(C.ctypes.data)
        scr = C.strides[0]
        nbu = (N + PNL_W - 1) // PNL_W       # panels holding columns before N
        ntask = nbu * nr
        if ntask * PNL_W * K <= MVW_SERIAL:
            _pnl_tasks(C, paw, pp, pc0, scr, K, nr, 0, ntask)
        else:
            nth = max(1, min(_iget_num_threads(), ntask))
            for th in numba.prange(nth):
                _pnl_tasks(C, paw, pp, pc0, scr, K, nr, th * ntask // nth, (th + 1) * ntask // nth)
        _keep(Aw)
        return
    W = np.empty((N, K), P.dtype)
    for n in numba.prange(N):
        for k in range(K):
            W[n, k] = P[n // PW, k, n % PW]
    contract(A, _as_strided(W, shape=(1, 1, 1, K, N), strides=(0, 0, 0, W.strides[1], W.strides[0])), C, q0, nr)


def _c_contract_pnl(pa, a0, a1, a2, a3, s0, s1, s2, s3, pp, p0, p1, p2, w0, w1, w2,
                    pc, c0, c1, u0, u1, code, q0, nr):
    C = _v2(_pf64(pc), c0, c1, u0, u1)
    P = _as_strided(numba.carray(_pf32(pp), (1,)), shape=(p0, p1, p2), strides=(w0, w1, w2))
    if code == 0:
        _impl_contract_pnl(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3), P, C, q0, nr)
    else:
        _impl_contract_pnl(_v4(_pf64(pa), a0, a1, a2, a3, s0, s1, s2, s3), P, C, q0, nr)


_X_contract_pnl = _nt.ExternalFunction("truestar_shared_contract_pnl", _nt.void(*([_I] * 24)))


def contract_pnl(A, P, C, q0, nr):
    """Rows q0 .. q0 + nr of the flattened rows of A against a float32 weight in column panels P
    into C (_impl_contract_pnl); from numba code a call of the external symbol (need)."""
    need(shared_name("contract", A.dtype, P.dtype))   # the copy back form calls contract's symbol
    return _impl_contract_pnl(A, P, C, q0, nr)


@overload(contract_pnl)
def _contract_pnl_ext(A, P, C, q0, nr):
    need("contract_pnl")
    code = 0 if A.dtype == _nt.float32 else 1

    def impl(A, P, C, q0, nr):
        _X_contract_pnl(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
                        A.strides[0], A.strides[1], A.strides[2], A.strides[3],
                        np.int64(P.ctypes.data), P.shape[0], P.shape[1], P.shape[2],
                        P.strides[0], P.strides[1], P.strides[2],
                        np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
                        code, q0, nr)
    return impl


# The convolution entries, one cfunc per shared kernel and dtype code (_code(x, wt)), as contract's.
_CONV_CODE_ENTRY = r"""
def _c_{NAME}_c{CODE}(px, x0, x1, x2, x3, s0, s1, s2, s3, pw, w0, w1, w2, w3, t0, t1, t2, t3,
           pc, c0, c1, c2, c3, u0, u1, u2, u3, sh, sw, ph, pw_, dh, dw, padval, code):
    _inl_{NAME}(_v4(_p{A}(px), x0, x1, x2, x3, s0, s1, s2, s3), _v4(_p{B}(pw), w0, w1, w2, w3, t0, t1, t2, t3),
                _v4(_pf64(pc), c0, c1, c2, c3, u0, u1, u2, u3), sh, sw, ph, pw_, dh, dw, padval)
"""
_CONV_CODE_ENTRY_LINE = sys._getframe().f_lineno - _CONV_CODE_ENTRY.count("\n") - 1
_CONV_SIG = _nt.void(*([_I] * 33 + [_nt.float64, _I]))
CONV_SHARED = (("conv_pad", "conv_plain")
               + tuple(f"conv_{m}_{k}" for k in ("1x1", "3x3", "5x5", "7x7") for m in ("pad", "plain"))
               + ("conv_blk_3x3", "conv_blkd_3x3", "conv_blk_1x1", "conv_blkd_1x1"))


def conv_pad(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """Direct 2d convolution, reading ``padval`` outside the input bounds.

    Each output element sums, per input channel, per kernel row, per kernel column, in that fixed
    order, with the output channel as the vector loop.

    Args:
        x: the ``[N, C, H, W]`` input.
        wt: the ``[O, C, KH, KW]`` weights.
        C: the ``[N, O, OH, OW]`` output, written in place.
        sh: stride along H.
        sw: stride along W.
        ph: padding along H.
        pw: padding along W.
        dh: dilation along H.
        dw: dilation along W.
        padval: the value read outside the input.
    """
    return _impl_conv_pad(x, wt, C, sh, sw, ph, pw, dh, dw, padval)


def conv_plain(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """Direct 2d convolution for windows that stay inside the input (no bounds test), each input
    widened so every product is exact.

    Each output element sums, per input channel, per kernel row, per kernel column, in that fixed
    order, with the output channel as the vector loop.

    Args:
        x: the ``[N, C, H, W]`` input.
        wt: the ``[O, C, KH, KW]`` weights.
        C: the ``[N, O, OH, OW]`` output, written in place.
        sh: stride along H.
        sw: stride along W.
        ph: padding along H.
        pw: padding along W.
        dh: dilation along H.
        dw: dilation along W.
        padval: unused (no tap falls outside the input).
    """
    return _impl_conv_plain(x, wt, C, sh, sw, ph, pw, dh, dw, padval)


# the Python entries of the KxK bodies, one text for both modes and every size (_define)
_CONV_ENTRY = r"""
def conv_{M}_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    "{DOC} {K} convolution entry of the shared CPU kernels (one compiled body per window size; padval fills the border)."
    return _impl_conv_{M}_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)
"""
_CONV_ENTRY_LINE = sys._getframe().f_lineno - _CONV_ENTRY.count("\n") - 1
for _k in ("1x1", "3x3", "5x5", "7x7"):
    _define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="pad", K=_k, DOC="Padded")
    _define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="plain", K=_k, DOC="Unpadded")
del _k
_define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="blk", K="3x3", DOC="Weight blocked (_CONV_BODY_BLK)")
_define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="blkd", K="3x3", DOC="Float64 weight blocked (_CONV_BODY_BLKD)")
_define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="blk", K="1x1", DOC="Weight blocked (_CONV_BODY_BLK)")
_define(_CONV_ENTRY, _CONV_ENTRY_LINE, M="blkd", K="1x1", DOC="Float64 weight blocked (_CONV_BODY_BLKD)")


# the float32 contract's entries (_CONV_BODY_F32): float32 x and weight blocks alone, so one body
_CONV_ENTRY_F32 = r'''
def _c_conv_f32_{K}(px, x0, x1, x2, x3, s0, s1, s2, s3, pw, w0, w1, w2, w3, t0, t1, t2, t3,
           pc, c0, c1, c2, c3, u0, u1, u2, u3, sh, sw, ph, pw_, dh, dw, padval, code):
    C = _v4(_pf64(pc), c0, c1, c2, c3, u0, u1, u2, u3)
    _impl_conv_f32_{K}(_v4(_pf32(px), x0, x1, x2, x3, s0, s1, s2, s3), _v4(_pf32(pw), w0, w1, w2, w3, t0, t1, t2, t3),
                       C, sh, sw, ph, pw_, dh, dw, padval)


_X_conv_f32_{K} = _nt.ExternalFunction("truestar_shared_conv_f32_{K}", _nt.void(*([_I] * 33 + [_nt.float64, _I])))


def conv_f32_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    """The float32 contract's convolution conv_f32_{K}: a kernel size on the lowering's float32 weight
    blocks (_CONV_BODY_F32), or w, any kernel size on a float32 weight [O, C, KH, KW] (_impl_conv_f32_w)."""
    return _impl_conv_f32_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval)


@overload(conv_f32_{K})
def _conv_f32_{K}_ext(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
    if x.dtype != _nt.float32 or wt.dtype != _nt.float32 or C.dtype != _nt.float64:
        raise numba.core.errors.TypingError("conv_f32_{K}: float32 x and weight blocks, float64 C")
    need("conv_f32_{K}")

    def impl(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
        _X_conv_f32_{K}(np.int64(x.ctypes.data), x.shape[0], x.shape[1], x.shape[2], x.shape[3],
               x.strides[0], x.strides[1], x.strides[2], x.strides[3],
               np.int64(wt.ctypes.data), wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3],
               wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3],
               np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.shape[2], C.shape[3],
               C.strides[0], C.strides[1], C.strides[2], C.strides[3],
               sh, sw, ph, pw, dh, dw, float(padval), 0)
    return impl
'''
_CONV_ENTRY_F32_LINE = sys._getframe().f_lineno - _CONV_ENTRY_F32.count("\n") - 1
for _k in CONV32_TAPS:
    _define(_CONV_ENTRY_F32, _CONV_ENTRY_F32_LINE, K=f"{_k[0]}x{_k[1]}")
_define(_CONV_ENTRY_F32, _CONV_ENTRY_F32_LINE, K="w")
del _k



def _conv_ext(name):
    """The numba overload of convolution entry ``name``: a call of the external symbol of the
    operands' dtype code, registered (need) when a kernel is typed."""
    exts = tuple(_nt.ExternalFunction(f"truestar_shared_{name}_c{c}", _CONV_SIG) for c in range(4))

    def ext(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
        code = _code(x, wt)
        need(f"{name}_c{code}")
        X = exts[code]

        def impl(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
            X(np.int64(x.ctypes.data), x.shape[0], x.shape[1], x.shape[2], x.shape[3],
              x.strides[0], x.strides[1], x.strides[2], x.strides[3],
              np.int64(wt.ctypes.data), wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3],
              wt.strides[0], wt.strides[1], wt.strides[2], wt.strides[3],
              np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.shape[2], C.shape[3],
              C.strides[0], C.strides[1], C.strides[2], C.strides[3],
              sh, sw, ph, pw, dh, dw, float(padval), code)
        return impl
    return ext


for _n in CONV_SHARED:
    _inline(f"_impl_{_n}")
    for _c, (_a, _b) in enumerate(_CODE_PTRS):
        _define(_CONV_CODE_ENTRY, _CONV_CODE_ENTRY_LINE, NAME=_n, CODE=str(_c), A=_a, B=_b)
    overload(globals()[_n])(_conv_ext(_n))
del _n, _c, _a, _b


_SIGS = {"contract32": _CONTRACT_SIG, "contract_pnl": _nt.void(*([_I] * 24))}
_SIGS.update({f"conv_f32_{_k[0]}x{_k[1]}": _CONV_SIG for _k in CONV32_TAPS})
_SIGS["conv_f32_w"] = _CONV_SIG
_SIGS.update({f"contract_c{c}": _CONTRACT_SIG for c in range(4)})
_SIGS.update({f"{n}_c{c}": _CONV_SIG for n in CONV_SHARED for c in range(4)})
_PER_CODE = frozenset(("contract",) + CONV_SHARED)   # one cfunc per dtype code


def bind(kern, calls):
    """Make the numba dispatcher ``kern`` (a generated kernel) register the shared kernels it calls
    before numba loads a compiled signature of it from its disk cache: their symbols must exist
    when the cached code is linked. ``calls`` holds (kind, buffer a, dtype a, buffer b, dtype b)
    per call (cpu_backend._Gen._shared_need); a buffer that is an argument of kern takes the dtype
    of the signature being loaded (an input may arrive in another dtype than its declared one),
    any other the declared one. A compile registers them itself (the overloads call need)."""
    kern.truestar_shared_calls = calls
    cache = getattr(kern, "_cache", None)
    load = getattr(cache, "load_overload", None)
    if load is None:
        return

    def load_overload(sig, target_context):
        for n in names_for(kern, sig):
            need(n)
        return load(sig, target_context)

    cache.load_overload = load_overload


def warm_start() -> None:
    """Start the worker compiles (cpu_procs) of the matmul kernels most float32 CPU programs call
    first, when this machine never built them, so they compile while the program is still being
    traced and lowered: under the float32 contract cpu_mm32's mm32 and mm32_pnl into float32
    accumulators (a training step's products, a served linear layer's), under
    TRUESTAR_CPU_ACC=float64 the float32 contract kernels of this module. Called when a CPU
    executor or program is made; nothing once they are built (their marker files) or without
    workers. A program that never calls them costs only the workers' time, once per machine."""
    try:
        from . import cpu_backend, cpu_procs
        if not cpu_procs.enabled():
            return
        if cpu_backend.acc_mode() == "float32":
            from . import cpu_mm32
            todo = [cpu_mm32.JOB + n for n in ("mm32_c1", "mm32_pnl_c1")
                    if n not in cpu_mm32._REG and not cpu_mm32.built(n)]
        else:
            todo = [n for n in ("contract_c0", "contract32") if n not in _REG and not built(n)]
        if todo:
            note_first_build()
        for n in todo:
            cpu_procs.submit_shared(n)
    except Exception:  # noqa: BLE001 (a head start only: the first call compiles them as before)
        pass


def submit_for(kern, sig) -> None:
    """Start the worker compiles (cpu_procs) of what signature ``sig`` of generated kernel ``kern``
    calls and this machine never built: its shared kernels (names_for) and its cpu_mm32 entries
    (cpu_mm32.bind)."""
    from . import cpu_procs
    for n in names_for(kern, sig):
        if n not in _REG and not built(n):
            note_first_build()
            cpu_procs.submit_shared(n)
    if getattr(kern, "truestar_mm32_calls", ()):
        from . import cpu_mm32
        for n in cpu_mm32.names_for(kern, sig):
            if n not in cpu_mm32._REG and not cpu_mm32.built(n):
                note_first_build()
                cpu_procs.submit_shared(cpu_mm32.JOB + n)


def names_for(kern, sig):
    """The need names a signature of generated kernel ``kern`` (bound by bind) calls."""
    from numba.core import sigutils

    calls = getattr(kern, "truestar_shared_calls", ())
    code = kern.py_func.__code__
    params = code.co_varnames[:code.co_argcount]
    args, _ = sigutils.normalize_signature(sig)
    dt = {p: str(getattr(t, "dtype", "")) for p, t in zip(params, args)}
    return sorted({shared_name(kind, dt.get(a, da), dt.get(b, db)) for kind, a, da, b, db in calls})


def shared_name(kind, *dtypes):
    """The name ``need`` takes for a call of shared kernel ``kind`` (contract, contract32,
    contract_pnl, a conv_f32 entry or one of CONV_SHARED) on operands of these dtypes ("float32" / "float64"): what a generated kernel
    registers before numba loads it from its cache. Mirrors _code."""
    if kind not in _PER_CODE:      # one cfunc for every dtype (contract32, contract_pnl, conv_f32_*)
        return kind
    return f"{kind}_c{sum(1 << i for i, d in enumerate(dtypes) if str(d) == 'float64')}"



def need_names(kind):
    """Every name ``need`` registers shared kernel ``kind`` under: one per dtype code for contract
    and the CONV_SHARED entries, the kind itself for the others (contract32, contract_pnl, the
    conv_f32 entries)."""
    return tuple(f"{kind}_c{c}" for c in range(4)) if kind in _PER_CODE else (kind,)


# ---------------------------------------------------------------- row copies of the flat form
# A flat kernel whose element is a load of one input of the output's dtype (a copy, a cat or stack
# piece: cpu_backend._Gen.copy_plan) stores each row of it as these helpers do, on addresses (no
# array view is made per row: a view takes reference counts). The stored bits are the generated
# store's: the value's bits, a NaN as the canonical quiet NaN (cpu_bits.f32bits / f64bits); a load
# outside its buffer stores its pad value rounded to the dtype, as the store of the pad.

@intrinsic
def _pi32(typingctx, addr):
    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], _lir.IntType(32).as_pointer())
    return _nt.CPointer(_nt.int32)(_nt.int64), codegen


@intrinsic
def _pi64(typingctx, addr):
    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], _lir.IntType(64).as_pointer())
    return _nt.CPointer(_nt.int64)(_nt.int64), codegen


def _rowvec_ir(builder, sa, da, n, f64):
    """The full blocks of 64 bytes of a contiguous row copy: each block one vector load, the NaN
    lanes replaced by the canonical NaN's bits (a select on an unordered compare, as cpu_bits'
    stores), one vector store of the integer bits. A short row (the 32 values of an attention head)
    takes no scalar remainder loop of LLVM's vectorizer, which wants several blocks per iteration."""
    i64 = _lir.IntType(64)
    ft, it, w, canon = ((_lir.DoubleType(), _lir.IntType(64), 8, 0x7FF8000000000000) if f64
                        else (_lir.FloatType(), _lir.IntType(32), 16, 0x7FC00000))
    vf, vi = _lir.VectorType(ft, w), _lir.VectorType(it, w)
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    nb = builder.sdiv(n, c0(w))
    fn = builder.function
    pre = builder.block
    loop = fn.append_basic_block("rc_loop")
    done = fn.append_basic_block("rc_done")
    builder.cbranch(builder.icmp_signed(">", nb, c0(0)), loop, done)
    builder.position_at_end(loop)
    b = builder.phi(i64)
    b.add_incoming(c0(0), pre)
    off = builder.mul(b, c0(64))
    v = builder.load(builder.inttoptr(builder.add(sa, off), vf.as_pointer()), align=8 if f64 else 4)
    nan = builder.fcmp_unordered("uno", v, v)
    bits = builder.select(nan, _lir.Constant(vi, [canon] * w), builder.bitcast(v, vi))
    builder.store(bits, builder.inttoptr(builder.add(da, off), vi.as_pointer()), align=8 if f64 else 4)
    b1 = builder.add(b, c0(1))
    b.add_incoming(b1, loop)
    builder.cbranch(builder.icmp_signed("<", b1, nb), loop, done)
    builder.position_at_end(done)
    return builder.mul(nb, c0(w))


@intrinsic
def _rowvec32(typingctx, sa, da, n):
    def codegen(context, builder, signature, args):
        return _rowvec_ir(builder, args[0], args[1], args[2], False)
    return _nt.int64(_nt.int64, _nt.int64, _nt.int64), codegen


@intrinsic
def _rowvec64(typingctx, sa, da, n):
    def codegen(context, builder, signature, args):
        return _rowvec_ir(builder, args[0], args[1], args[2], True)
    return _nt.int64(_nt.int64, _nt.int64, _nt.int64), codegen


@numba.njit(inline="always")
def rowcopy32(sa, ss, da, ds, n):
    """n float32 values at address sa (ss bytes apart) stored as their bits at da (ds bytes apart),
    a NaN as 0x7FC00000."""
    i0 = 0
    if ss == 4 and ds == 4:
        i0 = _rowvec32(sa, da, n)
    for i in range(i0, n):
        _pi32(da + i * ds)[0] = _f32bits(_pf32(sa + i * ss)[0])


@numba.njit(inline="always")
def rowcopy64(sa, ss, da, ds, n):
    """rowcopy32 for float64 values, a NaN as 0x7FF8000000000000."""
    i0 = 0
    if ss == 8 and ds == 8:
        i0 = _rowvec64(sa, da, n)
    for i in range(i0, n):
        _pi64(da + i * ds)[0] = _f64bits(_pf64(sa + i * ss)[0])


@numba.njit(inline="always")
def nthreads():
    """numba's thread count (numba.get_num_threads) through the threading layer's own symbol, so a
    generated kernel that asks for it stays in numba's disk cache: numba.get_num_threads calls a
    ctypes function, whose address numba bakes into the kernel as a dynamic global, and numba
    never caches such a kernel (every process compiled it again)."""
    return _iget_num_threads()


@numba.njit(inline="always")
def rowfill32(da, ds, n, bits):
    """n int32 words bits at da (ds bytes apart)."""
    for i in range(n):
        _pi32(da + i * ds)[0] = bits


@numba.njit(inline="always")
def rowfill64(da, ds, n, bits):
    """n int64 words bits at da (ds bytes apart)."""
    for i in range(n):
        _pi64(da + i * ds)[0] = bits
