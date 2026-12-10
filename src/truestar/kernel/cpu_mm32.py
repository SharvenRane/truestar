"""Float32 register tiles of the matmul family under the float32 contraction contract
(cpu_backend.acc_mode() "float32", docs/SEMANTICS.md SEM-MATMUL-4).

The contract: every output element keeps one float32 accumulator from +0.0, updated by one fused
multiply add fma32(a[k], b[k], acc) per product, k = 0 .. K - 1 in increasing order. A register tile
here holds 16 output columns per vector, one output per lane, and runs exactly that sequence in
every lane (llvm.fma.v16f32 is the fused multiply add of each lane, one rounding to nearest even):
nothing is reordered or split along k, so every element has the bits of the plain loop nest
(cpu_backend._Gen.emit_contraction) at any tile shape, any number of threads (only outputs are
split between tasks) and any of the forms below.

Layouts (the views cpu_backend._Gen.emit_shared builds, those of cpu_shared.contract):
A [R0, R1, R2, K] and B [R0, R1, R2, K, N] float32, any strides (zero for an axis a load does not
index), C [nr, N]: rows q0 .. q0 + nr of the flattened rows of A, the float32 results stored
widened to float64 (exact) when C is float64 (the buffer the epilogue reads), or as float32 with a
NaN stored as the canonical quiet NaN when C is float32 (a kernel whose output is the product).

Forms of mm32:

* panels: B in blocks of 2 panels of PW columns; each task copies its block (zero past N) into a
  local [2, K, PW] buffer once and runs every tile of rows on it (tiles of MR rows, the rows of
  one block of A whose rows are evenly strided). The weight's columns are read in place when
  they already are panels (mm32_pnl, compiler/lower._cpu_weight_panels).
* swapped roles: a weight read along k (a linear layer's [out, in] weight that is not a constant)
  at SWAP_MIN rows or more: A's rows become the lanes (A copied once into panels of its rows as
  columns) and MR weight rows the broadcast side; each tile's results go to their places in C.
* panel rows (mm32_pnl at up to MV_ROWS rows, decode): 4 panels per tile, 8 independent
  accumulator vectors per row, the panels read once in address order.
* any other layout: the scalar loop of the contract (fma32, k in order).

mm32_pnl_ep: mm32_pnl into a float32 output with a linear layer's epilogue applied in its tasks,
each block of rows while it is in cache: the bias add rounded to float32 (by the tiles' store on
whole blocks, mode 3, else _ep_block) and, for ep 1, the erf GELU of that value through
cpu_vexp.gelu32 (called by its symbol, need_gelu32). The values
are those of the generated loop it replaces (cpu_backend._Gen.mm32_epilogue): one call instead of
a buffer of the products, a parallel loop and two more passes over the rows.
"""

from __future__ import annotations

import numba
import numpy as np
from llvmlite import ir as _lir
from numba import types as _nt
from numba.extending import intrinsic, overload
from numba.np.ufunc.parallel import _iget_num_threads

from .cpu_shared import _as_strided, _crow, _keep, _outlined, _pf32, _pf64, _pi32, _v2, _v4, _v5
from .cpu_wide import fma32 as _fma32
from .cpu_bits import f32bits as _f32bits
from .cpu_vexp import GELU32_SYMBOL as _GELU32_SYMBOL

PW = 32          # columns per panel (cpu_shared.PNL_W, compiler/lower.PNL_W)
MR = 6           # most rows of A per register tile of two panels (24 accumulator vectors)
MV_ROWS = 3      # most rows of the four panel tiles (8 accumulator vectors per row)
# most rows of the half panel tile (npan 0: columns 0 to 15 of a panel, 12 accumulator
# vectors), for a last panel of at most 16 columns (a classifier head of 10 classes: 64 x 1024 x 10
# on 2 threads, 0.022 ms in tiles of 6 rows by 32 columns)
MH = 12
SWAP_MIN = 16    # rows from which a weight read along k swaps roles
SERIAL = 1 << 15  # products from which a call runs its tasks in parallel
KC = 128         # k per block of the two panel tiles on a weight's panels (32 KiB stay in L1)
KCP = 1 << 30    # k per block on a task's own packed copy (one block: measured faster there)
# k above which a block of B with contiguous columns is read in place (measured on the Xeon 8488C,
# 2 threads: 64 x 1024 x 1024, dX = dY W, 0.71 ms packed, 0.61 ms in place; 1024 x 64 x 1024, dW,
# 0.55 ms packed, 0.79 ms in place)
INPLACE_K = 256
PKT = 64   # k per block of the transposing pack (_pack)
# NARROW only: an A whose k stride is at least this many bytes is copied into contiguous rows
# before the panel tiles read it (_impl_mm32; a weight gradient dW = dY^T X). Measured on the AMD
# EPYC 7R13 of the S7 host, 2 threads, 1024 x 64 x 1024 (k stride 4 KiB): 0.88 ms read in place,
# 0.76 ms copied
ACOPY_K_STRIDE = 256
SR = 96          # rows of float32 accumulators a task keeps between k blocks (S)
SW = 4 * 32      # columns per row of S (four panels)
_I = _nt.int64


def _narrow_registers() -> bool:
    """Whether the code numba emits has 512 bytes of vector registers rather than 2 KiB: x86 without
    AVX-512 (16 registers of 32 bytes: AVX2, as the AMD EPYC 7R13 of the S7 bench host) and arm64
    (32 of 16 bytes). The tiles above keep up to 24 accumulators of 16 float32 (MR rows by two
    panels, MV_ROWS rows by four): 24 of the 32 zmm registers of AVX-512, but 48 ymm registers on
    AVX2, which LLVM spills to the stack and reloads on every k step. Read from numba's own target
    features (NUMBA_CPU_NAME / NUMBA_CPU_FEATURES included), so it matches the code it compiles.
    TRUESTAR_MM32_NARROW=1 or 0 forces it (tests compare both forms on one machine)."""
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


# NARROW: every tile runs with at most 6 accumulators of 16 float32 (12 of the 16 ymm registers of
# AVX2, the others free for the broadcast and the B vectors): half panels (16 columns) of up to MRN
# rows, or, for at most MV_ROWS rows, whole panels of those rows (_rows_tiles, _swap_chunk). Every lane still runs its own element's sequence (k in order, one
# fused multiply add per product), so the bits are those of the wide tiles.
NARROW = _narrow_registers()
MRN = 6          # rows of a half panel tile in the narrow form (12 ymm accumulators on AVX2)


# ----------------------------------------------------------------------------- register tiles

def _fma16(builder):
    v16f = _lir.VectorType(_lir.FloatType(), 16)
    m = builder.module
    f = m.globals.get("llvm.fma.v16f32")
    if f is None:
        f = _lir.Function(m, _lir.FunctionType(v16f, [v16f, v16f, v16f]), "llvm.fma.v16f32")
    return f


def _tile_ir(builder, args, rows, npan):
    """``rows`` rows of A by npan panels of PW columns. args (integers, addresses and strides in
    bytes): pa (row 0's element 0), sam (row stride), sak (k stride), pb (panel 0's row 0), ps
    (panel stride), sbk (k stride of a panel), K, pc (row 0, column 0 of the result), scr (its row
    stride), pi (the accumulators to resume, float32 with row stride sci; 0: +0.0), sci, mode (the
    store: 0 float32 with a NaN as the canonical quiet NaN 0x7FC00000, 1 float64 (exact), 2 the
    float32 accumulators as they are, to be resumed, 3 as 0 after adding the float32 bias of the
    tile's columns at pbias: one float32 add, the bits of float32(float64(acc) + float64(bias)), a
    sum of two float32 values in float64 rounded to float32 being correctly rounded), pbias. Vector
    v (16 columns) of panel p = v // 2 is read at pb + p ps + 64 (v % 2) + k sbk.

    For k = 0 .. K - 1 in order every lane takes acc = fma(a[r, k], b[k, j], acc), the contract's
    sequence; the accumulators stay in registers. A run over k = 0 .. K - 1 split into blocks, each
    resuming the accumulators the block before stored (mode 2, exact: float32 values), is the same
    sequence of operations per lane, so the same bits."""
    pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias = args
    i32 = _lir.IntType(32)
    i64 = _lir.IntType(64)
    f32 = _lir.FloatType()
    v16f = _lir.VectorType(f32, 16)
    v16d = _lir.VectorType(_lir.DoubleType(), 16)
    v16i = _lir.VectorType(i32, 16)
    c0 = lambda v: _lir.Constant(i64, v)     # noqa: E731
    nvec = 2 * npan if npan else 1
    fma = _fma16(builder)
    zero = _lir.Constant(v16f, [0.0] * 16)
    und = _lir.Constant(v16f, _lir.Undefined)
    splat = _lir.Constant(_lir.VectorType(i32, 16), [0] * 16)
    fn = builder.function
    zb = fn.append_basic_block("mm32_zero")
    lb = fn.append_basic_block("mm32_load")
    start = fn.append_basic_block("mm32_start")
    loop = fn.append_basic_block("mm32_loop")
    done = fn.append_basic_block("mm32_done")
    builder.cbranch(builder.icmp_signed("==", pi, c0(0)), zb, lb)
    builder.position_at_end(zb)
    builder.branch(start)
    builder.position_at_end(lb)
    loaded = []
    for r in range(rows):
        base = builder.add(pi, builder.mul(c0(r), sci))
        for v in range(nvec):
            ad = builder.inttoptr(builder.add(base, c0(64 * v)), v16f.as_pointer())
            loaded.append(builder.load(ad, align=4))
    builder.branch(start)
    builder.position_at_end(start)
    inits = []
    for q in range(rows * nvec):
        ph = builder.phi(v16f)
        ph.add_incoming(zero, zb)
        ph.add_incoming(loaded[q], lb)
        inits.append(ph)
    pbv = [builder.add(pb, builder.add(builder.mul(c0(v // 2), ps), c0(64 * (v % 2)))) for v in range(nvec)]
    par = [builder.add(pa, builder.mul(c0(r), sam)) for r in range(rows)]
    builder.cbranch(builder.icmp_signed(">", K, c0(0)), loop, done)
    builder.position_at_end(loop)
    k = builder.phi(i64)
    k.add_incoming(c0(0), start)
    accs = []
    for r in range(rows):
        row = []
        for v in range(nvec):
            ph = builder.phi(v16f)
            ph.add_incoming(inits[r * nvec + v], start)
            row.append(ph)
        accs.append(row)
    boff = builder.mul(k, sbk)
    bs = [builder.load(builder.inttoptr(builder.add(p, boff), v16f.as_pointer()), align=4) for p in pbv]
    aoff = builder.mul(k, sak)
    news = []
    for r in range(rows):
        x = builder.load(builder.inttoptr(builder.add(par[r], aoff), f32.as_pointer()), align=4)
        xs = builder.shuffle_vector(builder.insert_element(und, x, _lir.Constant(i32, 0)), und, splat)
        news.append([builder.call(fma, [xs, bs[v], accs[r][v]]) for v in range(nvec)])
    k1 = builder.add(k, c0(1))
    k.add_incoming(k1, loop)
    for r in range(rows):
        for v in range(nvec):
            accs[r][v].add_incoming(news[r][v], loop)
    builder.cbranch(builder.icmp_signed("<", k1, K), loop, done)
    builder.position_at_end(done)
    fins = []
    for r in range(rows):
        for v in range(nvec):
            fin = builder.phi(v16f)
            fin.add_incoming(inits[r * nvec + v], start)
            fin.add_incoming(news[r][v], loop)
            fins.append(fin)
    canon = _lir.Constant(v16i, [0x7FC00000] * 16)
    s32 = fn.append_basic_block("mm32_s32")
    s64 = fn.append_basic_block("mm32_s64")
    sraw = fn.append_basic_block("mm32_sraw")
    sbias = fn.append_basic_block("mm32_sbias")
    out = fn.append_basic_block("mm32_out")
    sw = builder.switch(mode, sraw)
    sw.add_case(_lir.Constant(mode.type, 0), s32)
    sw.add_case(_lir.Constant(mode.type, 1), s64)
    sw.add_case(_lir.Constant(mode.type, 3), sbias)
    for blk, kind in ((s32, 0), (s64, 1), (sraw, 2), (sbias, 3)):
        builder.position_at_end(blk)
        bias = []
        if kind == 3:
            bias = [builder.load(builder.inttoptr(builder.add(pbias, c0(64 * v)), v16f.as_pointer()), align=4)
                    for v in range(nvec)]
            kind = 0
        for r in range(rows):
            base = builder.add(pc, builder.mul(c0(r), scr))
            for v in range(nvec):
                fin = fins[r * nvec + v]
                if bias:
                    fin = builder.fadd(fin, bias[v])
                if kind == 1:
                    ad = builder.add(base, c0(128 * v))
                    builder.store(builder.fpext(fin, v16d), builder.inttoptr(ad, v16d.as_pointer()), align=8)
                    continue
                ad = builder.add(base, c0(64 * v))
                if kind == 0:
                    bits = builder.select(builder.fcmp_unordered("uno", fin, fin), canon, builder.bitcast(fin, v16i))
                    builder.store(bits, builder.inttoptr(ad, v16i.as_pointer()), align=4)
                else:
                    builder.store(fin, builder.inttoptr(ad, v16f.as_pointer()), align=4)
        builder.branch(out)
    builder.position_at_end(out)


_NARGS = 14


def _switch_ir(builder, args, maxrows, npan):
    """The tile of args[0] rows (1 .. maxrows; another count does nothing)."""
    nv, rest = args[0], args[1:]
    fn = builder.function
    end = fn.append_basic_block("mm32_end")
    sw = builder.switch(nv, end)
    for rows in range(1, maxrows + 1):
        blk = fn.append_basic_block(f"mm32_r{rows}")
        sw.add_case(_lir.Constant(nv.type, rows), blk)
        builder.position_at_end(blk)
        _tile_ir(builder, rest, rows, npan)
        builder.branch(end)
    builder.position_at_end(end)


def _tile_intrinsic(maxrows, npan):
    fname = f"truestar_mm32_r{maxrows}p{npan}"

    def body(typingctx):
        return _nt.void(*([_nt.intp] * _NARGS)), lambda context, builder, signature, args: (
            _outlined(builder, fname, _NARGS, lambda b, a: _switch_ir(b, a, maxrows, npan), args),
            context.get_dummy_value())[1]
    ns = {"body": body}
    exec("def tile(typingctx, nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias):\n"
         "    return body(typingctx)\n", ns)
    return intrinsic(ns["tile"])


# _t{panels}(nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias): _tile_ir
_t1 = _tile_intrinsic(MR, 1)
_t2 = _tile_intrinsic(MR, 2)
_t4 = _tile_intrinsic(MV_ROWS, 4)
_th = _tile_intrinsic(MH, 0)


@numba.njit(inline="always")
def _tile(npan, nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias=0):
    if npan == 2:
        _t2(nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias)
    elif npan == 4:
        _t4(nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias)
    elif npan == 0:
        _th(nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias)
    else:
        _t1(nv, pa, sam, sak, pb, ps, sbk, K, pc, scr, pi, sci, mode, pbias)


# ----------------------------------------------------------------------------- helpers

@numba.njit(inline="always")
def _row(r, R0, R1, R2):
    """(r0, r1, r2) of flattened row r (r2 fastest), without a division for a matrix's rows."""
    if R0 == 1 and R1 == 1:
        return 0, 0, r
    t = r // R2
    return t // R1, t % R1, r % R2


@numba.njit(inline="always")
def _empty32(n):
    """n float32 values (uninitialized) from a 64 byte boundary."""
    raw = np.empty(n + 15, dtype=np.float32)
    k = ((64 - np.int64(raw.ctypes.data) % 64) % 64) // 4
    return raw[k:k + n]


@numba.njit(inline="always")
def _put(C, i, n, v):
    """C[i, n] = v (a float32 value): widened when C is float64; a NaN stored as the canonical
    quiet NaN when C is float32, as the tiles store it."""
    if C.itemsize == 8 or v == v:
        C[i, n] = v
    else:
        numba.carray(_pi32(np.int64(C.ctypes.data) + i * C.strides[0] + n * C.strides[1]), (1,))[0] = 0x7FC00000


@numba.njit(inline="always")
def _scalar_rows(A, B, C, q0, i0, i1, N):
    """Rows i0 .. i1 (relative to q0) by the contract's scalar loop: fma32, k in order, from +0.0."""
    R0, R1, R2, K = A.shape
    for i in range(i0, i1):
        r = q0 + i
        t = r // R2
        r0 = t // R1
        r1 = t % R1
        r2 = r % R2
        for n in range(N):
            acc = np.float32(0.0)
            for k in range(K):
                acc = _fma32(A[r0, r1, r2, k], B[r0, r1, r2, k, n], acc)
            _put(C, i, n, acc)


@numba.njit(inline="always")
def _pack(B, Bl, p0, p1, p2, j0, np_, K, N):
    """Columns j0 .. j0 + np_ PW of block [p0, p1, p2] of B into the panels Bl ([np_, K, PW]
    float32, contiguous): Bl[p, k, c] = B[p0, p1, p2, k, j0 + p PW + c], 0.0 past N."""
    b0 = np.int64(B.ctypes.data) + p0 * B.strides[0] + p1 * B.strides[1] + p2 * B.strides[2]
    sk, sn = B.strides[3], B.strides[4]
    pbl = np.int64(Bl.ctypes.data)
    for p in range(np_):
        c0 = j0 + p * PW
        nc = min(PW, N - c0)
        if sn == 4 or nc == 1:
            for k in range(K):
                src = _crow(B, b0 + k * sk + sn * c0, nc)
                dst = numba.carray(_pf32(pbl + 4 * ((p * K + k) * PW)), (PW,))
                for c in range(nc):
                    dst[c] = src[c]
                for c in range(nc, PW):
                    dst[c] = 0.0
        else:
            # columns read along k (a weight's rows): a transpose, in blocks of PKT values of k, so
            # the PKT rows of the panel it writes (PKT x 128 bytes) stay in L1 while every column
            # fills its lane of them (a column's whole k run at once wrote K rows of 128 bytes per
            # column: past L1 from K = 384). A copy: the values, and so the bits, are the same.
            for kb in range(0, K, PKT):
                kn = min(PKT, K - kb)
                for c in range(PW):
                    if c < nc:
                        if sk == 4:
                            src = _crow(B, b0 + (c0 + c) * sn + 4 * kb, kn)
                            for k in range(kn):
                                Bl[(p * K + kb + k) * PW + c] = src[k]
                        else:
                            for k in range(kb, kb + kn):
                                Bl[(p * K + k) * PW + c] = B[p0, p1, p2, k, c0 + c]
                    else:
                        for k in range(kb, kb + kn):
                            Bl[(p * K + k) * PW + c] = 0.0


@numba.njit(inline="always")
def _ep_block(C, r0, r1, j0, nc, bias, ep, X, Y, biased=False):
    """The fused epilogue (ep 0 or 1; below 0 nothing) of rows r0 .. r1 and columns j0 .. j0 + nc
    of C (float32, the contract's results as the tiles stored them): x = float32(float64(c) +
    float64(bias[n])), the bias add of a linear layer as the generated loop computes it, then for
    ep 1 the erf GELU of x (cpu_vexp.gelu32, the scalar expression's bits), stored with a NaN as
    the canonical quiet NaN. X and Y hold the block's values row after row, so gelu32 runs once
    per block; contiguous rows and bias are read and written as such (vectorized loops). biased:
    the tiles have added the bias (_rows_tiles): ep 0 has nothing left, ep 1 finds x in X."""
    if ep < 0 or (biased and ep == 0):
        return
    w = r1 - r0
    flat = C.strides[1] == 4 and bias.strides[0] == 4
    pc = np.int64(C.ctypes.data) + 4 * j0
    px = np.int64(X.ctypes.data)
    py = np.int64(Y.ctypes.data)
    # views of raw addresses (no reference counts: a slice of X per row cost its atomic increments)
    for v in range(0 if biased else w):
        xr = numba.carray(_pf32(px + 4 * v * nc), (nc,))
        if flat:
            cr = numba.carray(_pf32(pc + (r0 + v) * C.strides[0]), (nc,))
            br = numba.carray(_pf32(np.int64(bias.ctypes.data) + 4 * j0), (nc,))
            for u in range(nc):
                xr[u] = np.float32(np.float64(cr[u]) + np.float64(br[u]))
        else:
            for u in range(nc):
                xr[u] = np.float32(np.float64(C[r0 + v, j0 + u]) + np.float64(bias[j0 + u]))
    ps = px
    if ep == 1:
        _X_gelu32(px, py, w * nc)
        ps = py
    for v in range(w):
        sr = numba.carray(_pf32(ps + 4 * v * nc), (nc,))
        if flat:
            ob = numba.carray(_pi32(pc + (r0 + v) * C.strides[0]), (nc,))
            for u in range(nc):
                ob[u] = _f32bits(sr[u])
        else:
            for u in range(nc):
                _put(C, r0 + v, j0 + u, sr[u])


# Compiled once and called, not inlined: inlined into its five call sites (and those into the
# serial and parallel branches) it made each cpu_mm32 entry compile 2 to 3 times longer, same bits.
@numba.njit(cache=True)
def _rows_tiles(A, C, q0, i0, i1, maxr, npan, pb, ps, sbk, j0, nc, S, kcb, bias, ep, X, Y):
    """_rows_tiles_core, or with NARROW registers the same columns in narrow tiles: half panels
    of MRN rows, or whole panels when there are at most MV_ROWS rows. Each slice of columns is a
    call of its own with its own epilogue (elementwise: the same values in any slicing)."""
    if not NARROW or npan == 0:
        _rows_tiles_core(A, C, q0, i0, i1, maxr, npan, pb, ps, sbk, j0, nc, S, kcb, bias, ep, X, Y)
        return
    few = i1 - i0 <= MV_ROWS
    end = j0 + nc
    for p in range(npan):
        for h in range(1 if few else 2):
            jj = j0 + p * PW + h * (PW // 2)
            if jj >= end:
                return
            w = PW if few else PW // 2
            ncq = min(w, end - jj)
            _rows_tiles_core(A, C, q0, i0, i1, MV_ROWS if few else MRN, 1 if few else 0, pb + p * ps + 64 * h,
                             ps, sbk, jj, ncq, S, kcb, bias, ep, X, Y)


@numba.njit(cache=True)
def _rows_tiles_core(A, C, q0, i0, i1, maxr, npan, pb, ps, sbk, j0, nc, S, kcb, bias, ep, X, Y):
    """Tiles of rows i0 .. i1 (relative to q0) against npan panels at pb, for C's columns j0 ..
    j0 + nc. k runs in blocks of kcb (a block of the panels stays in the core's L1 cache for every
    tile of rows), each block resuming the float32 accumulators the block before stored in S (SW
    columns per row, SR rows: the rows are taken SR at a time); the last block stores to C, or to
    S when C's columns are not the tile's (copied by _put). Then each chunk of rows takes the fused
    epilogue ep (_ep_block) while it is in cache."""
    R0, R1, R2, K = A.shape
    mode = 1 if C.itemsize == 8 else 0
    esz = C.itemsize
    scr = C.strides[0]
    direct = nc == (npan * PW if npan else PW // 2) and C.strides[1] == esz
    pc0 = np.int64(C.ctypes.data)
    # the fused epilogue's bias added by the tiles' store (mode 3) on whole blocks of a contiguous
    # bias: into C (ep 0, nothing left to do), or into X, row after row, for the GELU (ep 1)
    tb = ep >= 0 and direct and C.itemsize == 4 and bias.strides[0] == 4
    pbias = np.int64(bias.ctypes.data) + 4 * j0 if tb else 0
    if tb:
        mode = 3
    px = np.int64(X.ctypes.data)
    pS = np.int64(S.ctypes.data)
    ss = 4 * SW
    nkb = (K + kcb - 1) // kcb
    c = i0
    while c < i1:
        ce = min(i1, c + SR)
        for kb in range(nkb):
            k0 = kb * kcb
            kc = min(kcb, K - k0)
            last = kb == nkb - 1
            i = c
            while i < ce:
                r0, r1, r2 = _row(q0 + i, R0, R1, R2)
                # a tile's rows are evenly strided: consecutive along the last row axis longer than 1
                if R2 > 1:
                    nv = min(maxr, ce - i, R2 - r2)
                    sam = A.strides[2]
                elif R1 > 1:
                    nv = min(maxr, ce - i, R1 - r1)
                    sam = A.strides[1]
                else:
                    nv = min(maxr, ce - i, R0 - r0)
                    sam = A.strides[0]
                pa = np.int64(A.ctypes.data) + r0 * A.strides[0] + r1 * A.strides[1] + r2 * A.strides[2] \
                    + k0 * A.strides[3]
                psi = pS + (i - c) * ss
                pi = psi if kb > 0 else 0
                if last and tb and ep == 1:
                    _tile(npan, nv, pa, sam, A.strides[3], pb + k0 * sbk, ps, sbk, kc,
                          px + 4 * (i - c) * nc, 4 * nc, pi, ss, mode, pbias)
                elif last and direct:
                    _tile(npan, nv, pa, sam, A.strides[3], pb + k0 * sbk, ps, sbk, kc,
                          pc0 + i * scr + esz * j0, scr, pi, ss, mode, pbias)
                else:
                    _tile(npan, nv, pa, sam, A.strides[3], pb + k0 * sbk, ps, sbk, kc, psi, ss, pi, ss, 2)
                i += nv
        if not direct:
            for v in range(ce - c):
                for u in range(nc):
                    _put(C, c + v, j0 + u, S[v * SW + u])
        _ep_block(C, c, ce, j0, nc, bias, ep, X, Y, tb)
        c = ce


# ----------------------------------------------------------------------------- mm32

@numba.njit(inline="always")
def _panel_task(A, B, C, q0, f, nblk, gsz, nr, N, S):
    """Task f of the panel form: column block f % nblk (2 panels) of row group f // nblk (rows of
    one block of B, cut in gsz row chunks)."""
    R0, R1, R2, K = A.shape
    jb = f % nblk
    g = f // nblk
    i0 = g * gsz
    i1 = min(nr, i0 + gsz)
    j0 = jb * 2 * PW
    nc = min(2 * PW, N - j0)
    npan = 2 if nc > PW else 1
    Bl = _empty32(npan * K * PW)
    i = i0
    while i < i1:
        # the rows sharing one block of B (an index of an axis B does not read is any value)
        r = q0 + i
        t = r // R2
        r0 = t // R1
        r1 = t % R1
        r2 = r % R2
        p0 = r0 if B.strides[0] != 0 else 0
        p1 = r1 if B.strides[1] != 0 else 0
        if B.strides[2] != 0:
            e = i + 1
        elif B.strides[1] != 0:
            e = min(i1, i + R2 - r2)
        elif B.strides[0] != 0:
            e = min(i1, i + R1 * R2 - (r1 * R2 + r2))
        else:
            e = i1
        p2 = r2 if B.strides[2] != 0 else 0
        if B.strides[4] == 4 and nc == npan * PW and K > INPLACE_K and not NARROW:
            # contiguous columns and many k: the block read in place, k in blocks of KC (a block
            # of B's rows stays in cache for every tile of rows; packing it cost more). Not with
            # NARROW registers: there a half panel tile reads 64 bytes per row of B, rows one row
            # stride apart, and a row stride of 4 KiB (1024 float32 columns) puts every row of a k
            # block in the same L1 set (measured on the AMD EPYC 7R13 of the S7 host, 2 threads,
            # 64 x 1024 x 1024, dX = dY W: 1.41 ms in place, 0.78 ms packed). A copy either way:
            # the same values in the same k order, so the same bits.
            pb = np.int64(B.ctypes.data) + p0 * B.strides[0] + p1 * B.strides[1] + p2 * B.strides[2] + 4 * j0
            _rows_tiles(A, C, q0, i, e, MR, npan, pb, 4 * PW, B.strides[3], j0, nc, S, KC, S, -1, S, S)
        else:
            _pack(B, Bl, p0, p1, p2, j0, npan, K, N)
            _rows_tiles(A, C, q0, i, e, MR, npan, np.int64(Bl.ctypes.data), 4 * K * PW, 4 * PW, j0, nc, S, KCP,
                        S, -1, S, S)
        i = e
    _keep(Bl)


@numba.njit(inline="always")
def _swap_rows(nmb):
    """Rows of S a chunk of _swap_chunk writes: gch weight row groups of MR rows for each of the nmb
    blocks of A's rows, gch = (SR // MR) // nmb, at least one group (nmb * MR rows, above SR when A
    has more than SR // MR blocks of 2 PW rows)."""
    return max(SR, nmb * MR)


@numba.njit(inline="always")
def _swap_chunk(B, C, nr, At, nmb, g0, g1, S):
    """Weight row groups g0 .. g1 (MR weight rows, B's columns, each) of the swapped roles against
    every block of 2 PW rows of A held as columns in At ([nmb, 2, K, PW]), k in blocks of KC; each
    tile's float32 accumulators in S, then stored to their places in C."""
    K = B.shape[3]
    N = B.shape[4]
    pat = np.int64(At.ctypes.data)
    pS = np.int64(S.ctypes.data)
    ss = 4 * SW
    nkb = (K + KC - 1) // KC
    for kb in range(nkb):
        k0 = kb * KC
        kc = min(KC, K - k0)
        for g in range(g0, g1):
            n0 = g * MR
            nv = min(MR, N - n0)
            pw = np.int64(B.ctypes.data) + n0 * B.strides[4] + k0 * B.strides[3]
            for mb in range(nmb):
                psi = pS + ((g - g0) * nmb + mb) * MR * ss
                pat0 = pat + 4 * (mb * 2 * K * PW + k0 * PW)
                if NARROW:
                    # four half panel tiles of the same rows (NARROW: 6 accumulators each)
                    for h in range(4):
                        off = (h // 2) * 4 * K * PW + 64 * (h % 2)
                        ph = psi + 64 * h
                        _tile(0, nv, pw, B.strides[4], B.strides[3], pat0 + off, 4 * K * PW, 4 * PW, kc,
                              ph, ss, ph if kb > 0 else 0, ss, 2)
                else:
                    _tile(2, nv, pw, B.strides[4], B.strides[3], pat0, 4 * K * PW, 4 * PW, kc, psi, ss,
                          psi if kb > 0 else 0, ss, 2)
    if C.itemsize == 4 and C.strides[1] == 4:
        # a float32 C with contiguous rows: each row's columns of the chunk written in one run, the
        # bits with the canonical NaN (as _put stores them), no branch per value (64 x 256 x 1024
        # on the AMD EPYC 7R13 of the S7 host, 2 threads: 0.37 ms with _put, 0.30 ms)
        na = g0 * MR
        nb = min(N, g1 * MR)
        pc = np.int64(C.ctypes.data)
        for mb in range(nmb):
            m0 = mb * 2 * PW
            for u in range(min(2 * PW, nr - m0)):
                row = numba.carray(_pi32(pc + (m0 + u) * C.strides[0] + 4 * na), (nb - na,))
                for c in range(nb - na):
                    row[c] = _f32bits(S[(((c // MR) * nmb + mb) * MR + c % MR) * SW + u])
        return
    for g in range(g0, g1):
        n0 = g * MR
        nv = min(MR, N - n0)
        for mb in range(nmb):
            m0 = mb * 2 * PW
            sl = ((g - g0) * nmb + mb) * MR
            for u in range(min(2 * PW, nr - m0)):
                for v in range(nv):
                    _put(C, m0 + u, n0 + v, S[(sl + v) * SW + u])


@numba.njit(cache=True)
def _swap_range(B, C, nr, At, nmb, ga, gb, gch, srows):
    """Weight row groups ga .. gb of the swapped roles form, gch at a time, on one S (one thread's
    share, or all of them on the calling thread): compiled once, called from both."""
    S = _empty32(srows * SW)
    for g0 in range(ga, gb, gch):
        _swap_chunk(B, C, nr, At, nmb, g0, min(gb, g0 + gch), S)
    _keep(S)


@numba.njit(cache=True)
def _panel_range(A, B, C, q0, fa, fb, nblk, gsz, nr, N):
    """Tasks fa .. fb of the panel form on one S (one thread's share, or all of them on the
    calling thread): compiled once, called from both."""
    S = _empty32(SR * SW)
    for f in range(fa, fb):
        _panel_task(A, B, C, q0, f, nblk, gsz, nr, N, S)
    _keep(S)


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_mm32(A, B, C, q0, nr):
    R0, R1, R2, K = A.shape
    N = B.shape[4]
    if nr <= 0 or N <= 0:
        return
    if K == 0:
        for i in range(nr):
            for n in range(N):
                _put(C, i, n, np.float32(0.0))
        return
    nth = _iget_num_threads()
    by_row = B.strides[0] != 0 or B.strides[1] != 0 or B.strides[2] != 0
    rows_ok = (A.strides[3] % 4 == 0 and A.strides[2] % 4 == 0 and A.strides[1] % 4 == 0 and A.strides[0] % 4 == 0
               and B.strides[3] % 4 == 0 and B.strides[4] % 4 == 0)
    if not rows_ok:
        for th in numba.prange(nth):
            _scalar_rows(A, B, C, q0, th * nr // nth, (th + 1) * nr // nth, N)
        return
    if not by_row and B.strides[3] == 4 and B.strides[4] != 4 and nr >= SWAP_MIN and N > 1:
        # swapped roles: A's rows as panel columns, the weight's rows broadcast
        nmb = (nr + 2 * PW - 1) // (2 * PW)
        At = _empty32(nmb * 2 * K * PW)
        for c in numba.prange(nmb * 2):
            for k in range(K):
                for u in range(PW):
                    At[(c * K + k) * PW + u] = 0.0
            for u in range(min(PW, nr - c * PW)):
                r = q0 + c * PW + u
                t = r // R2
                pa = np.int64(A.ctypes.data) + (t // R1) * A.strides[0] + (t % R1) * A.strides[1] \
                    + (r % R2) * A.strides[2]
                if A.strides[3] == 4:
                    src = _crow(A, pa, K)
                    for k in range(K):
                        At[(c * K + k) * PW + u] = src[k]
                else:
                    for k in range(K):
                        At[(c * K + k) * PW + u] = A[t // R1, t % R1, r % R2, k]
        ngr = (N + MR - 1) // MR
        nt = max(1, min(nth, ngr))
        if nr * N * K < SERIAL:
            nt = 1
        gch = max(1, (SR // MR) // nmb)      # groups per chunk: their accumulators fill S at most
        srows = _swap_rows(nmb)
        if nt == 1:     # on the calling thread: no parallel launch
            _swap_range(B, C, nr, At, nmb, 0, ngr, gch, srows)
        else:
            for th in numba.prange(nt):
                _swap_range(B, C, nr, At, nmb, th * ngr // nt, (th + 1) * ngr // nt, gch, srows)
        _keep(At)
        return
    nblk = (N + 2 * PW - 1) // (2 * PW)
    # row groups: one per thread when the column blocks are fewer than the threads (each group
    # packs its own copy of a block), else all rows in one
    ngr = 1
    if nblk < nth and nr >= 2 * MR:
        ngr = min(nth, nr // MR)
    gsz = (nr + ngr - 1) // ngr
    ntask = nblk * ngr
    nt = max(1, min(nth, ntask))
    if nr * N * K < SERIAL:
        nt = 1
    if NARROW and not by_row and A.strides[3] >= ACOPY_K_STRIDE and N >= 2 * PW and nt > 1:
        # A read along k at a large stride (a weight gradient dW = dY^T X: dY's rows are A's k):
        # every k step of a tile reads a new cache line, and a stride of 4 KiB puts a k block's
        # lines in one L1 set. A copied once into contiguous rows (Ac[i, k] = A's row q0 + i) and
        # the tiles read that: a copy, the same values in the same k order, so the same bits.
        # Measured: see ACOPY_K_STRIDE.
        Ac = _empty32(nr * K)
        nrb = (nr + 15) // 16
        for c in numba.prange(nrb):
            _acopy_rows(A, Ac, q0, c * 16, min(nr, c * 16 + 16))
        A2 = Ac.reshape((1, 1, nr, K))
        for th in numba.prange(nt):
            _panel_range(A2, B, C, 0, th * ntask // nt, (th + 1) * ntask // nt, nblk, gsz, nr, N)
        _keep(Ac)
        return
    if nt == 1:     # on the calling thread: no parallel launch
        _panel_range(A, B, C, q0, 0, ntask, nblk, gsz, nr, N)
        return
    for th in numba.prange(nt):
        _panel_range(A, B, C, q0, th * ntask // nt, (th + 1) * ntask // nt, nblk, gsz, nr, N)


@numba.njit(inline="always")
def _acopy_rows(A, Ac, q0, u0, u1):
    """Ac[u K + k] = A's flattened row q0 + u at k, rows u0 .. u1 (at most 16): k outer, so each k
    reads the rows' neighbouring values of one line of A once."""
    R0, R1, R2, K = A.shape
    sak = A.strides[3]
    pas = np.empty(16, dtype=np.int64)
    for u in range(u0, u1):
        r = q0 + u
        t = r // R2
        pas[u - u0] = np.int64(A.ctypes.data) + (t // R1) * A.strides[0] + (t % R1) * A.strides[1] \
            + (r % R2) * A.strides[2]
    for k in range(K):
        for u in range(u0, u1):
            Ac[u * K + k] = numba.carray(_pf32(pas[u - u0] + k * sak), (1,))[0]


@numba.njit(cache=True)
def _pnl_range(A, C, q0, fa, fb, nblk, gsz, nr, gp, maxr, npn, pp, ps, sbk, kcb, bias, ep, nx):
    """Tasks fa .. fb of mm32_pnl on one S, X and Y (one thread's share, or all of them on the
    calling thread): compiled once, called from both."""
    S = _empty32(SR * SW)
    X = _empty32(nx)
    Y = _empty32(nx)
    for f in range(fa, fb):
        _pnl_task(A, C, q0, f, nblk, gsz, nr, gp, maxr, npn, pp, ps, sbk, S, kcb, bias, ep, X, Y)
    _keep(S)
    _keep(X)
    _keep(Y)


@numba.njit(parallel=True, cache=True, fastmath=False)
def _impl_mm32_pnl(A, P, C, q0, nr, bias, ep):
    """mm32 against a constant weight W [N, K] stored in column panels P [ceil(N / PW), K, PW]
    (P[n // PW, k, n % PW] is W[n, k], the columns after N zero), read in place: four panels per
    tile at up to MV_ROWS rows (k in one block: the weight is streamed once), two panels per tile
    above (k in blocks of KC). ep >= 0: the fused epilogue (_ep_block, C float32, bias [N])."""
    R0, R1, R2, K = A.shape
    N = C.shape[1]
    if nr <= 0 or N <= 0:
        return
    if K == 0 or A.strides[3] % 4 != 0 or A.strides[2] % 4 != 0 or A.strides[1] % 4 != 0 or A.strides[0] % 4 != 0:
        for i in range(nr):
            r = q0 + i
            t = r // R2
            for n in range(N):
                acc = np.float32(0.0)
                for k in range(K):
                    acc = _fma32(A[t // R1, t % R1, r % R2, k], P[n // PW, k, n % PW], acc)
                _put(C, i, n, acc)
        if ep >= 0:
            for i in range(nr):
                X = _empty32(N)
                Y = _empty32(N)
                _ep_block(C, i, i + 1, 0, N, bias, ep, X, Y)
                _keep(X)
                _keep(Y)
        return
    nth = _iget_num_threads()
    pp = np.int64(P.ctypes.data)
    ps = P.strides[0]
    npn = (N + PW - 1) // PW
    if nr <= MV_ROWS:
        gp = 4
        maxr = MV_ROWS
        kcb = K
    else:
        gp = 2
        maxr = MR
        kcb = KC
    nblk = (npn + gp - 1) // gp
    # row groups: one per thread when the column blocks are fewer than the threads (a classifier
    # head's few columns), else all rows in one
    ngr = 1
    if nblk < nth and nr >= 2 * MR:
        ngr = min(nth, nr // MR)
    gsz = (nr + ngr - 1) // ngr
    ntask = nblk * ngr
    nt = max(1, min(nth, ntask))
    if nr * N * K < SERIAL:
        nt = 1
    nx = SR * SW if ep >= 0 else 1
    if nt == 1:     # on the calling thread: no parallel launch
        _pnl_range(A, C, q0, 0, ntask, nblk, gsz, nr, gp, maxr, npn, pp, ps, P.strides[1], kcb, bias, ep, nx)
        return
    for th in numba.prange(nt):
        _pnl_range(A, C, q0, th * ntask // nt, (th + 1) * ntask // nt, nblk, gsz, nr, gp, maxr, npn, pp, ps,
                   P.strides[1], kcb, bias, ep, nx)


@numba.njit(inline="always")
def _pnl_task(A, C, q0, f, nblk, gsz, nr, gp, maxr, npn, pp, ps, sbk, S, kcb, bias, ep, X, Y):
    """Task f of mm32_pnl: panels gp (f % nblk) .. of rows chunk f // nblk (gsz rows)."""
    N = C.shape[1]
    g = f // nblk
    i0 = g * gsz
    i1 = min(nr, i0 + gsz)
    p0 = (f % nblk) * gp
    npan = min(gp, npn - p0)
    j0 = p0 * PW
    nc = min(npan * PW, N - j0)
    if npan == gp:
        _rows_tiles(A, C, q0, i0, i1, maxr, npan, pp + p0 * ps, ps, sbk, j0, nc, S, kcb, bias, ep, X, Y)
    else:
        # the last panels one by one (a panel of at most 16 columns in the half panel tile)
        for p in range(npan):
            jp = j0 + p * PW
            ncp = min(PW, N - jp)
            if ncp <= PW // 2:
                # MH rows keep 24 vectors of 8 float32 on AVX2 (NARROW): MRN rows there
                _rows_tiles(A, C, q0, i0, i1, MRN if NARROW else MH, 0, pp + (p0 + p) * ps, ps, sbk, jp, ncp, S, kcb,
                            bias, ep, X, Y)
            else:
                _rows_tiles(A, C, q0, i0, i1, MR, 1, pp + (p0 + p) * ps, ps, sbk, jp, ncp, S, kcb, bias, ep, X, Y)


# ----------------------------------------------------------------------------- external entry points
# As cpu_shared's: each entry is compiled once into a cfunc registered under a fixed symbol, which
# the generated kernels declare and call (cpu_shared, "external entry points").

import llvmlite.binding as _llb  # noqa: E402

_REG = {}


JOB = "mm32:"       # the prefix of an entry's name in a compile worker job (cpu_procs)
_STUBBED = set()


def need(name):
    """Compile (or load from numba's cache) the cfunc of entry ``name`` and register its symbol.
    gelu32's symbol before it: every entry's code holds the fused epilogue's call of it. As
    cpu_shared.need: a compile of it a worker process started is waited for first (the cfunc then
    loads from numba's cache), and in a worker compiling generated kernels (cpu_shared.stub_symbols)
    the symbol gets a placeholder address and None is returned."""
    f = _REG.get(name)
    if f is None:
        from . import cpu_procs, cpu_shared
        if cpu_shared._STUB[0]:
            if name not in _STUBBED:
                _llb.add_symbol(f"truestar_mm32_{name}", cpu_shared._placeholder())
                _STUBBED.add(name)
            return None
        job = cpu_procs.shared_job(JOB + name)
        if job is not None:
            try:
                job.result()
            except Exception:  # noqa: BLE001 (the worker failed: compiled here, as before)
                pass
        from numba.np.ufunc.parallel import _launch_threads
        from . import cpu_vexp
        cpu_vexp.need_gelu32()
        _launch_threads()
        mark = None if built(name) else cpu_shared._mark("mm32_" + name, __file__)
        if mark is not None:
            cpu_shared.note_first_build()
        f = _REG[name] = numba.cfunc(_SIGS[name], cache=True)(globals()[f"_c_{name}"])
        _llb.add_symbol(f"truestar_mm32_{name}", f.address)
        _STUBBED.discard(name)
        if mark is not None:
            try:
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.touch()
            except OSError:
                pass
    return f


def built(name) -> bool:
    """Whether this machine built entry ``name`` before (its marker file, as cpu_shared.built)."""
    from . import cpu_shared
    try:
        return cpu_shared._mark("mm32_" + name, __file__).exists()
    except Exception:  # noqa: BLE001
        return False


def bind(kern, calls):
    """Make generated kernel ``kern`` register the entries it calls before numba loads a signature
    of it from its disk cache (their symbols must exist when the cached code is linked); a compile
    registers them itself (the overloads call need). ``calls``: (entry, C buffer, C's declared
    dtype) per call (cpu_backend: mm32_calls); a C that is an argument of kern takes the dtype of the
    signature being loaded. The prefetch reads them too (cpu_shared.submit_for, names_for)."""
    kern.truestar_mm32_calls = tuple(calls)
    cache = getattr(kern, "_cache", None)
    load = getattr(cache, "load_overload", None)
    if load is None:
        return

    def load_overload(sig, target_context):
        for n in names_for(kern, sig):
            need(n)
        return load(sig, target_context)

    cache.load_overload = load_overload


def names_for(kern, sig):
    """The need names a signature of generated kernel ``kern`` (bound by bind) calls."""
    from numba.core import sigutils

    calls = getattr(kern, "truestar_mm32_calls", ())
    if not calls:
        return []
    code = kern.py_func.__code__
    params = code.co_varnames[:code.co_argcount]
    args, _ = sigutils.normalize_signature(sig)
    dt = {p: str(getattr(t, "dtype", "")) for p, t in zip(params, args)}
    return sorted({entry(fn, dt.get(c, cdt) if c else cdt) for fn, c, cdt in calls})


# One cfunc per entry and dtype of C (code 0: C float64, 1: float32): one cfunc holding both
# compiled _impl_mm32 or _impl_mm32_pnl for both, 45 to 80 s per entry on a desktop (2026-12-07),
# when a float32 program calls the float32 C alone. (Inlining the bodies into the cfuncs, as
# cpu_shared does, was slower here: numba copies the callee's IR at every inlined call.)


def _c_mm32_c0(pa, a0, a1, a2, a3, s0, s1, s2, s3, pb, b0, b1, b2, b3, b4, t0, t1, t2, t3, t4,
               pc, c0, c1, u0, u1, code, q0, nr):
    _impl_mm32(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3), _v5(_pf32(pb), b0, b1, b2, b3, b4, t0, t1, t2, t3, t4),
               _v2(_pf64(pc), c0, c1, u0, u1), q0, nr)


def _c_mm32_c1(pa, a0, a1, a2, a3, s0, s1, s2, s3, pb, b0, b1, b2, b3, b4, t0, t1, t2, t3, t4,
               pc, c0, c1, u0, u1, code, q0, nr):
    _impl_mm32(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3), _v5(_pf32(pb), b0, b1, b2, b3, b4, t0, t1, t2, t3, t4),
               _v2(_pf32(pc), c0, c1, u0, u1), q0, nr)


def _c_mm32_pnl_c0(pa, a0, a1, a2, a3, s0, s1, s2, s3, pp, p0, p1, p2, w0, w1, w2,
                   pc, c0, c1, u0, u1, code, q0, nr):
    P = _as_strided(numba.carray(_pf32(pp), (1,)), shape=(p0, p1, p2), strides=(w0, w1, w2))
    nob = numba.carray(_pf32(pa), (1,))      # no epilogue: never read
    _impl_mm32_pnl(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3), P, _v2(_pf64(pc), c0, c1, u0, u1), q0, nr,
                   nob, -1)


def _c_mm32_pnl_c1(pa, a0, a1, a2, a3, s0, s1, s2, s3, pp, p0, p1, p2, w0, w1, w2,
                   pc, c0, c1, u0, u1, code, q0, nr):
    P = _as_strided(numba.carray(_pf32(pp), (1,)), shape=(p0, p1, p2), strides=(w0, w1, w2))
    nob = numba.carray(_pf32(pa), (1,))      # no epilogue: never read
    _impl_mm32_pnl(_v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3), P, _v2(_pf32(pc), c0, c1, u0, u1), q0, nr,
                   nob, -1)


def _c_mm32_pnl_ep(pa, a0, a1, a2, a3, s0, s1, s2, s3, pp, p0, p1, p2, w0, w1, w2,
                   pc, c0, c1, u0, u1, q0, nr, pbias, nb, sb, ep):
    A = _v4(_pf32(pa), a0, a1, a2, a3, s0, s1, s2, s3)
    P = _as_strided(numba.carray(_pf32(pp), (1,)), shape=(p0, p1, p2), strides=(w0, w1, w2))
    bias = _as_strided(numba.carray(_pf32(pbias), (1,)), shape=(nb,), strides=(sb,))
    _impl_mm32_pnl(A, P, _v2(_pf32(pc), c0, c1, u0, u1), q0, nr, bias, ep)


_SIG_MM = _nt.void(*([_I] * 28))
_SIG_PNL = _nt.void(*([_I] * 24))
_SIGS = {"mm32_c0": _SIG_MM, "mm32_c1": _SIG_MM, "mm32_pnl_c0": _SIG_PNL, "mm32_pnl_c1": _SIG_PNL,
         "mm32_pnl_ep": _nt.void(*([_I] * 27))}
_X_mm32 = tuple(_nt.ExternalFunction(f"truestar_mm32_mm32_c{c}", _SIG_MM) for c in range(2))
_X_mm32_pnl = tuple(_nt.ExternalFunction(f"truestar_mm32_mm32_pnl_c{c}", _SIG_PNL) for c in range(2))
_X_mm32_pnl_ep = _nt.ExternalFunction("truestar_mm32_mm32_pnl_ep", _SIGS["mm32_pnl_ep"])
_X_gelu32 = _nt.ExternalFunction(_GELU32_SYMBOL, _nt.void(_I, _I, _I))


def entry(fn, c_dtype) -> str:
    """The need name of a call of ``fn`` (mm32, mm32_pnl or mm32_pnl_ep) whose C has dtype ``c_dtype``."""
    if fn == "mm32_pnl_ep":
        return fn
    return f"{fn}_c{0 if str(c_dtype) == 'float64' else 1}"


def _check(A, B, C):
    if A.dtype != np.float32 or B.dtype != np.float32 or C.dtype not in (np.float32, np.float64):
        raise TypeError("internal error: mm32 takes float32 A and B, float32 or float64 C")


def mm32(A, B, C, q0, nr):
    """Rows q0 .. q0 + nr of the flattened rows of A times B into C under the float32 contract
    (module docstring); from numba code a call of the external symbol (need)."""
    _check(A, B, C)
    from . import cpu_vexp
    cpu_vexp.need_gelu32()      # the fused epilogue's symbol (_ep_block), linked in every form
    return _impl_mm32(A, B, C, q0, nr)


@overload(mm32)
def _mm32_ext(A, B, C, q0, nr):
    if A.dtype != _nt.float32 or B.dtype != _nt.float32 or C.dtype not in (_nt.float32, _nt.float64):
        raise numba.core.errors.TypingError("mm32: float32 A and B, float32 or float64 C")
    code = 0 if C.dtype == _nt.float64 else 1
    need(f"mm32_c{code}")
    X = _X_mm32[code]

    def impl(A, B, C, q0, nr):
        X(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
                A.strides[0], A.strides[1], A.strides[2], A.strides[3],
                np.int64(B.ctypes.data), B.shape[0], B.shape[1], B.shape[2], B.shape[3], B.shape[4],
                B.strides[0], B.strides[1], B.strides[2], B.strides[3], B.strides[4],
                np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
                code, q0, nr)
    return impl


def mm32_pnl(A, P, C, q0, nr):
    """mm32 against a float32 weight in column panels P (_impl_mm32_pnl)."""
    _check(A, P, C)
    from . import cpu_vexp
    cpu_vexp.need_gelu32()
    return _impl_mm32_pnl(A, P, C, q0, nr, np.zeros(1, np.float32), -1)


def mm32_pnl_ep(A, P, C, q0, nr, bias, ep):
    """mm32_pnl into a float32 C, then the fused epilogue of a linear layer (_ep_block): ep 0 the
    bias add rounded to float32, ep 1 that value's erf GELU (cpu_vexp.gelu32); bias float32 [N]."""
    _check(A, P, C)
    if C.dtype != np.float32 or bias.dtype != np.float32 or bias.shape != (C.shape[1],) or ep not in (0, 1):
        raise TypeError("internal error: mm32_pnl_ep takes float32 C, a float32 bias of C's columns, ep 0 or 1")
    from . import cpu_vexp
    cpu_vexp.need_gelu32()
    return _impl_mm32_pnl(A, P, C, q0, nr, bias, ep)


@overload(mm32_pnl)
def _mm32_pnl_ext(A, P, C, q0, nr):
    if A.dtype != _nt.float32 or P.dtype != _nt.float32 or C.dtype not in (_nt.float32, _nt.float64):
        raise numba.core.errors.TypingError("mm32_pnl: float32 A and P, float32 or float64 C")
    code = 0 if C.dtype == _nt.float64 else 1
    need(f"mm32_pnl_c{code}")
    X = _X_mm32_pnl[code]

    def impl(A, P, C, q0, nr):
        X(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
                    A.strides[0], A.strides[1], A.strides[2], A.strides[3],
                    np.int64(P.ctypes.data), P.shape[0], P.shape[1], P.shape[2],
                    P.strides[0], P.strides[1], P.strides[2],
                    np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
                    code, q0, nr)
    return impl


@overload(mm32_pnl_ep)
def _mm32_pnl_ep_ext(A, P, C, q0, nr, bias, ep):
    if A.dtype != _nt.float32 or P.dtype != _nt.float32 or C.dtype != _nt.float32 or bias.dtype != _nt.float32:
        raise numba.core.errors.TypingError("mm32_pnl_ep: float32 A, P, C and bias")
    need("mm32_pnl_ep")

    def impl(A, P, C, q0, nr, bias, ep):
        _X_mm32_pnl_ep(np.int64(A.ctypes.data), A.shape[0], A.shape[1], A.shape[2], A.shape[3],
                       A.strides[0], A.strides[1], A.strides[2], A.strides[3],
                       np.int64(P.ctypes.data), P.shape[0], P.shape[1], P.shape[2],
                       P.strides[0], P.strides[1], P.strides[2],
                       np.int64(C.ctypes.data), C.shape[0], C.shape[1], C.strides[0], C.strides[1],
                       q0, nr, np.int64(bias.ctypes.data), bias.shape[0], bias.strides[0], ep)
    return impl
