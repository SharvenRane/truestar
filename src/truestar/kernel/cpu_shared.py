"""Shared CPU contraction kernels, compiled once per dtype and layout signature (numba caches them
on disk) and called from the generated kernels of cpu_backend.py.

A generated kernel whose sums are a plain product of two loads (a matmul, a linear layer, the
scores of attention, a convolution window) passes strided views of its buffers to these functions
instead of spelling the loop nest out, so numba compiles one small epilogue per kernel instead of a
large tiled loop nest: the cold compile of a model stays near the plain loop nests' while the tiled
speed is kept.

Every element is the plain loop nest's: its float64 accumulator starts at 0.0, takes the products
in the reduction order (a convolution's nested sums, channel, then kernel row, then kernel column,
each level its own accumulator added once its loop ends), and each product has the type the
generated expression gives it (two float32 loads multiply in float32, a padded window load is a
float64 value). Results are float64 accumulators; the generated epilogue rounds and stores them.

Layouts: ``contract(A, B, C, q0, nr)`` with A [R0, R1, R2, K], B [R0, R1, R2, K, N] (any strides,
zero for an axis a load does not index) and C [nr, N]: rows q0 .. q0 + nr of the flattened rows. ``conv_pad`` and ``conv_plain`` with
x [N, Ci, H, W], w [O, Ci, KH, KW], C [N, O, OH, OW] and the window arithmetic
``h = oh * sh + kh * dh - ph``.
"""

from __future__ import annotations

import numba
import numpy as np

TILE_ROWS = 4
TILE_COLS = 128
UNROLL = 8


@numba.njit(parallel=True, cache=True, fastmath=False)
def contract(A, B, C, q0, nr):
    """Rows q0 .. q0 + nr of the flattened rows of A (row r is [r0, r1, r2], r2 fastest) into
    C[r - q0, n] (C is [nr or more, N] float64)."""
    R0, R1, R2, K = A.shape
    N = B.shape[4]
    item = B.itemsize
    cols_contiguous = B.strides[4] == item or N <= 1
    if cols_contiguous or nr >= TILE_ROWS:
        # vector form over a copy of the distinct [K, N] blocks of B (an axis B does not index
        # keeps size 1 in the copy)
        e0 = R0 if B.strides[0] != 0 else 1
        e1 = R1 if B.strides[1] != 0 else 1
        e2 = R2 if B.strides[2] != 0 else 1
        # always a C ordered copy: numba then knows the column stride is 1 and vectorizes the
        # column loop (a strided view, even one with contiguous columns, is typed 'A' layout)
        Bc = np.empty((e0, e1, e2, K, N), dtype=B.dtype)
        nkb = (K + 31) // 32
        for c in numba.prange(e0 * e1 * e2 * nkb):
            kb = (c % nkb) * 32
            t = c // nkb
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
                for n in range(N):          # blocks of 32 rows: reads along k, writes stay in cache
                    for k in range(kb, ke):
                        Bc[p0, p1, p2, k, n] = B[p0, p1, p2, k, n]
        nct = (N + TILE_COLS - 1) // TILE_COLS
        nrt = (nr + TILE_ROWS - 1) // TILE_ROWS
        for f in numba.prange(nrt * nct):
            q = (f // nct) * TILE_ROWS     # tile rows relative to q0
            j0 = (f % nct) * TILE_COLS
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
            if shared:
                # four rows on one block of B: each slice is read once for all four
                a0 = acc[0]
                a1 = acc[1]
                a2 = acc[2]
                a3 = acc[3]
                for k in range(K):
                    x0 = A[ri[0, 0], ri[0, 1], ri[0, 2], k]
                    x1 = A[ri[1, 0], ri[1, 1], ri[1, 2], k]
                    x2 = A[ri[2, 0], ri[2, 1], ri[2, 2], k]
                    x3 = A[ri[3, 0], ri[3, 1], ri[3, 2], k]
                    sl = Bc[ri[0, 3], ri[0, 4], ri[0, 5], k, j0:j0 + n]
                    for u in range(n):
                        y = sl[u]
                        a0[u] += x0 * y
                        a1[u] += x1 * y
                        a2[u] += x2 * y
                        a3[u] += x3 * y
            else:
                for v in range(nv):
                    av = acc[v]
                    for k in range(K):
                        x = A[ri[v, 0], ri[v, 1], ri[v, 2], k]
                        sl = Bc[ri[v, 3], ri[v, 4], ri[v, 5], k, j0:j0 + n]
                        for u in range(n):
                            av[u] += x * sl[u]
            for v in range(nv):
                av = acc[v]
                for u in range(n):
                    C[q + v, j0 + u] = av[u]
    else:
        # scalar form (few rows, columns not contiguous): UNROLL columns, one accumulator each
        nct = (N + UNROLL - 1) // UNROLL
        for f in numba.prange(nr * nct):
            rl = f // nct
            r = q0 + rl
            j0 = (f % nct) * UNROLL
            r2 = r % R2
            t = r // R2
            r1 = t % R1
            r0 = t // R1
            if j0 + UNROLL <= N:
                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                a3 = 0.0
                a4 = 0.0
                a5 = 0.0
                a6 = 0.0
                a7 = 0.0
                for k in range(K):
                    x = A[r0, r1, r2, k]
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
                        a += A[r0, r1, r2, k] * B[r0, r1, r2, k, jj]
                    C[rl, jj] = a


@numba.njit(parallel=True, cache=True, fastmath=False)
def conv_pad(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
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
def conv_plain(x, wt, C, sh, sw, ph, pw, dh, dw, padval):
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
                    xv = x[nn, c, h, w]
                    sl = wc[c, u, v, j0:j0 + n]
                    for z in range(n):
                        a2[z] += xv * sl[z]
                for z in range(n):
                    a1[z] += a2[z]
            for z in range(n):
                a0[z] += a1[z]
        for z in range(n):
            C[nn, j0 + z, oh, ow] = a0[z]
