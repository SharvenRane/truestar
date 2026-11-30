"""Native convolution gradients on CUDA: ``conv2d_weight_grad`` and ``conv2d_input_grad`` as
Truestar's own Triton implicit GEMM kernels. The default on CUDA (compiler/lower.py;
TRUESTAR_NATIVE_CONV_GRAD=0 keeps the kernel rules, conv_rules.py).

Layout rule (measured on an L4 with a plain 1024 x 1024 x 4096 Triton GEMM): a float32 ``tl.dot`` runs at 12.7
TFLOPS when its B operand is contiguous along the GEMM's N and at 7.1 when B is contiguous along K;
the A operand's layout hardly matters (12.7 and 13.0). Both kernels are built so B is N contiguous.

Weight gradient, ``w_bar[o, c, u, v] = sum over (n, i, j) of x[n, c, i s + u d - p, ...] * g[n, o, i, j]``:
a GEMM with M = (c, u, v), N = o and a long K = (n, i, j). A is x read in place through strided
addresses (zero padding is a load mask, no unfolded copy). B is the cotangent as [N, OH, OW, O], a
channels last copy made once per call (contiguous along o). Few outputs and a long K leave one
kernel short of programs, so K is cut into S chunks of equal length (split K): program
(tile, s) sums its chunk of k = n OH OW + p in increasing order into a float32 partial,
and a second kernel adds the partials in the order 0, 1, ..., S - 1. The split and the tiles come
from the shapes and dtype only (``wgrad_plan``, ``wgrad_tiles``), never from the data, the GPU or
a timing, and there are no atomics: the same bits on every call and after a recompile.

Input gradient, ``x_bar[n, c, h, w] = sum over (o, u, v) of g[n, o, (h + p - u d) / s, ...] * w[o, c, u, v]``
with the division exact: a GEMM with M = pixels of one image, N = c, K = (taps, o); B is the
weight as a [KH, KW, O, C] copy (contiguous along c). For stride s > 1 (dilation 1) the outputs
are split by residue (h mod s, w mod s): residue r reads only the kernel rows u = q + s t with
q = (r + p) mod s, so each residue class is its own implicit GEMM over the taps that hit it and
none of the taps the exact division would mask is loaded (three of four at stride 2). A program's
pixels are consecutive within one image, so the cotangent loads are contiguous along M whenever
the residue grid has the cotangent's width. Every output is written by one program that sums its
K in a fixed order (taps outer, channels inner): deterministic without a split.

The default input gradient (impl "fwd") is the same sum written as a forward convolution of the
cotangent with the flipped weight: one flat loop over k = (tap, channel block) per residue class, so
loads pipeline across taps, with its own per layer table (FWD_DGRAD_TILES: tile, column pairs, tiles
across images, channels last cotangent). Every config sums each entry in the order above, so it gives
the residue kernels' bits, and the table is keyed by shapes and dtype only (no batch). Layers where
the residue kernels measured faster stay on them (FWD_DGRAD_RESIDUE).

float32 multiplies in IEEE float32 (``tl.dot`` with ``input_precision="ieee"``) unless the program
allows TF32; 16 bit operands multiply in their dtype with float32 accumulation. The region is
checked against the float64 reference on its first run like every step (compiler/runtime.py,
ConvGradStep).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:  # Triton is optional (CPU only installs)
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

INT32_MAX = 2 ** 31 - 1
WG_TARGET_PROGRAMS = 232     # programs wanted for the weight gradient (four per SM of an L4); shapes only
WG_MIN_CHUNK = 512           # do not cut a pixel chunk below this many terms
WG_MAX_SPLITS = 64
DG_ACROSS_BELOW = 0           # input gradient grids below this many pixels tile across images (off: measured slower)


def _pair(v):
    if isinstance(v, int):
        return v, v
    v = list(v)
    return (int(v[0]), int(v[0])) if len(v) == 1 else (int(v[0]), int(v[1]))


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


# =========================================================================== tile tables

# (BM, BN, BK, warps, stages), fixed per dtype: the best of each class in the L4 GEMM probe with B
# contiguous along N (float32 IEEE 64 x 64 x 32, TF32 64 x 64 x 16, 16 bit 128 x 64 x 32). Not yet
# swept on the convolution shapes themselves.
_TILES = {
    "f32": (64, 64, 32, 4, 3),
    "tf32": (64, 64, 16, 4, 3),
    "b16": (128, 64, 32, 4, 3),
}


def _kind(dtype: torch.dtype, tf32: bool) -> str:
    if dtype == torch.float32:
        return "tf32" if tf32 else "f32"
    return "b16"


# Per layer tiles: (dtype class, pass) -> {layer key: tiles}. A layer key is the shape of one image's
# problem, never the batch: (C, O, KH, KW, stride, OH, OW) for the weight gradient and
# (C, O, KH, KW, stride, H, W) for the input gradient. A tile changes the speed only: the weight
# gradient's split comes from wgrad_split and the input gradient sums every entry in one fixed
# order, so the bits are the same for every tile (tests/test_conv_bwd_native.py, tiles keep the bits).
# Entries: torchvision resnet18's layers, the fastest of 24 tiles (bench_conv_bwd.py --sweep --fma,
# batch 32, RTX 5070 Ti at 2392 MHz, 2026-11-29) where it beat the class tile by 3% or more.
LAYER_TILES = {
    ("b16", "dgrad"): {
        # stride 2 rows: resweep on the paired column kernel (2026-11-29 05:53, same card and clock)
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 64, 4, 2),   # l2_3x3s2, 1.60x over the class tile
        (128, 256, 3, 3, 2, 28, 28): (64, 128, 16, 4, 3),   # l3_3x3s2, 1.40x
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 64, 4, 2),   # l4_3x3s2, 1.18x over the earlier entry
        (64, 64, 3, 3, 1, 56, 56): (128, 64, 16, 4, 3),   # l1_3x3, 1.07x
        (64, 128, 1, 1, 2, 56, 56): (32, 64, 32, 4, 3),   # l2_1x1s2, 1.03x
        (128, 128, 3, 3, 1, 28, 28): (64, 128, 32, 4, 3),   # l2_3x3, 1.1x
        (256, 512, 1, 1, 2, 14, 14): (64, 128, 32, 4, 3),   # l4_1x1s2, 1.08x
        (512, 512, 3, 3, 1, 7, 7): (64, 128, 32, 4, 3),   # l4_3x3, 1.75x
    },
    ("b16", "wgrad"): {
        (3, 64, 7, 7, 2, 112, 112): (32, 64, 32, 4, 3),   # stem7x7s2, 1.27x
        (64, 64, 3, 3, 1, 56, 56): (32, 64, 32, 4, 3),   # l1_3x3, 1.39x
        (64, 128, 3, 3, 2, 28, 28): (32, 64, 32, 4, 3),   # l2_3x3s2, 1.25x
        (64, 128, 1, 1, 2, 28, 28): (64, 64, 32, 4, 3),   # l2_1x1s2, 1.06x
        (128, 128, 3, 3, 1, 28, 28): (64, 128, 32, 4, 3),   # l2_3x3, 1.3x
        (128, 256, 3, 3, 2, 14, 14): (64, 128, 32, 4, 3),   # l3_3x3s2, 1.22x
        (128, 256, 1, 1, 2, 14, 14): (32, 64, 32, 4, 3),   # l3_1x1s2, 1.11x
        (256, 256, 3, 3, 1, 14, 14): (64, 128, 16, 4, 3),   # l3_3x3, 1.43x
        (256, 512, 3, 3, 2, 7, 7): (64, 128, 16, 4, 3),   # l4_3x3s2, 1.34x
        (256, 512, 1, 1, 2, 7, 7): (64, 64, 32, 4, 3),   # l4_1x1s2, 1.12x
        (512, 512, 3, 3, 1, 7, 7): (32, 64, 32, 4, 3),   # l4_3x3, 1.45x
    },
    ("f32", "dgrad"): {
        (64, 64, 3, 3, 1, 56, 56): (64, 64, 16, 4, 3),   # l1_3x3, 1.16x
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 16, 4, 3),   # l2_3x3s2, 1.1x
        (64, 128, 1, 1, 2, 56, 56): (32, 64, 32, 4, 3),   # l2_1x1s2, 1.04x
        (128, 128, 3, 3, 1, 28, 28): (64, 128, 16, 4, 3),   # l2_3x3, 1.25x
        (128, 256, 3, 3, 2, 28, 28): (64, 128, 32, 4, 3),   # l3_3x3s2, 1.15x
        (128, 256, 1, 1, 2, 28, 28): (32, 64, 32, 4, 3),   # l3_1x1s2, 1.1x
        (256, 256, 3, 3, 1, 14, 14): (32, 128, 16, 4, 3),   # l3_3x3, 1.32x
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 64, 4, 2),   # l4_3x3s2, 1.15x
        (256, 512, 1, 1, 2, 14, 14): (64, 64, 16, 4, 3),   # l4_1x1s2, 1.14x
        (512, 512, 3, 3, 1, 7, 7): (64, 128, 32, 4, 3),   # l4_3x3, 1.45x
    },
    ("f32", "wgrad"): {
        (3, 64, 7, 7, 2, 112, 112): (32, 64, 32, 4, 3),   # stem7x7s2, 1.32x
        (64, 64, 3, 3, 1, 56, 56): (128, 64, 16, 4, 3),   # l1_3x3, 1.08x
        (64, 128, 3, 3, 2, 28, 28): (64, 128, 32, 4, 3),   # l2_3x3s2, 1.1x
        (64, 128, 1, 1, 2, 28, 28): (32, 64, 32, 4, 3),   # l2_1x1s2, 1.1x
        (128, 128, 3, 3, 1, 28, 28): (64, 128, 32, 4, 3),   # l2_3x3, 1.13x
        (128, 256, 3, 3, 2, 14, 14): (32, 128, 16, 4, 3),   # l3_3x3s2, 1.03x
        (128, 256, 1, 1, 2, 14, 14): (32, 64, 32, 4, 3),   # l3_1x1s2, 1.11x
        (256, 256, 3, 3, 1, 14, 14): (32, 128, 16, 4, 3),   # l3_3x3, 1.07x
        (256, 512, 1, 1, 2, 7, 7): (32, 64, 32, 4, 3),   # l4_1x1s2, 1.13x
        (512, 512, 3, 3, 1, 7, 7): (32, 128, 16, 4, 3),   # l4_3x3, 1.05x
    },
}


def _layer_tile(kind: str, which: str, key):
    if key is not None:
        t = LAYER_TILES.get((kind, which), {}).get(tuple(key))
        if t is not None:
            return t
    return _TILES[kind]


def wgrad_tiles(dtype: torch.dtype, tf32: bool, key=None):
    """Tiles of the weight gradient; key = (C, O, KH, KW, stride, OH, OW) picks a per layer entry."""
    return _layer_tile(_kind(dtype, tf32), "wgrad", key)


def dgrad_tiles(dtype: torch.dtype, tf32: bool, key=None):
    """Tiles of the input gradient; key = (C, O, KH, KW, stride, H, W) picks a per layer entry."""
    return _layer_tile(_kind(dtype, tf32), "dgrad", key)


# The forward convolution input gradient's own table (impl "fwd"): (dtype class) -> {layer key:
# (BM, BN, BK, warps, stages, pair, across, cl)}, the layer key of dgrad_tiles (no batch). pair: both
# column residues per program (column stride 2 only); across: the tile's rows run over all images;
# cl: read the cotangent channels last (one copy per call when it is not). None of them moves the bits (each entry is still summed by one program in the order taps outer, channels
# inner), so the table changes the speed only. A missing key takes the class tile of _TILES and the
# pair rule of _default_pair.
FWD_DGRAD_TILES = {
    # resnet18's layers, G14 (RTX 5060 Laptop, sm_120) sweeps of 2026-11-29 at batch 16: every flag on the
    # table tile (--sweep --small), then every tile and flag on the 3 x 3 stride 1 layers (--sweep). Entries
    # only where the best beat the class default by 3% or more; times in the comment are G14 ms.
    "f32": {
        (64, 64, 3, 3, 1, 56, 56): (128, 64, 16, 4, 3, False, False, False),   # l1_3x3 0.598 (default 0.675)
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 16, 4, 3, True, False, False),    # l2_3x3s2 0.384 (0.472)
        (128, 256, 3, 3, 2, 28, 28): (64, 128, 32, 4, 3, False, True, True),   # l3_3x3s2 0.410 (0.459)
        (256, 256, 3, 3, 1, 14, 14): (64, 64, 32, 4, 3, False, True, True),    # l3_3x3 0.612 (0.676)
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 64, 4, 2, False, True, True),    # l4_3x3s2 0.395 (0.414)
        (512, 512, 3, 3, 1, 7, 7): (64, 128, 32, 4, 3, False, True, True),     # l4_3x3 0.575 (0.915)
    },
    "tf32": {
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 16, 4, 3, True, False, False),    # l2_3x3s2 0.264 (0.348)
        (128, 128, 3, 3, 1, 28, 28): (64, 128, 32, 4, 3, False, False, False),  # l2_3x3 0.379 (0.415)
        (128, 256, 3, 3, 2, 28, 28): (64, 64, 16, 4, 3, False, True, True),    # l3_3x3s2 0.285 (0.326)
        (256, 256, 3, 3, 1, 14, 14): (64, 64, 32, 4, 3, False, True, True),    # l3_3x3 0.378 (0.509)
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 16, 4, 3, False, True, True),    # l4_3x3s2 0.265 (0.320)
        (512, 512, 3, 3, 1, 7, 7): (64, 64, 32, 4, 3, False, True, True),      # l4_3x3 0.394 (0.564)
    },
    "b16": {
        (64, 64, 3, 3, 1, 56, 56): (64, 64, 32, 4, 3, False, False, False),    # l1_3x3 0.267 (table 0.296)
        (128, 256, 3, 3, 2, 28, 28): (64, 128, 16, 4, 3, True, False, True),   # l3_3x3s2 0.178 (0.209)
        (256, 256, 3, 3, 1, 14, 14): (64, 128, 32, 4, 3, False, False, True),  # l3_3x3 0.246 (0.303)
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 64, 4, 2, True, False, True),    # l4_3x3s2 0.186 (0.192)
        (512, 512, 3, 3, 1, 7, 7): (64, 128, 32, 4, 3, False, True, True),     # l4_3x3 0.241 (0.314)
    },
}

# Layers where the residue kernels (impl "residue") measured faster than every forward convolution
# config: the default impl runs them there. Same bits either way (tests: test_fwd_input_grad_has_the_
# residue_kernels_bits), so this too is a speed choice per shape and dtype only.
FWD_DGRAD_RESIDUE = {
    ("f32", (128, 128, 3, 3, 1, 28, 28)),    # l2_3x3: residue 0.548 ms, best forward config 0.577 (G14)
}


def _default_pair(elem_size: int, KW: int, sw: int) -> bool:
    return sw == 2 and (elem_size == 2 or KW == 1)


def fwd_dgrad_config(dtype: torch.dtype, tf32: bool, key, KW: int, sw: int):
    """(BM, BN, BK, warps, stages, pair, across, cl) of the forward convolution input gradient for the
    layer key (C, O, KH, KW, stride, H, W): shapes and dtype only, never the batch."""
    kind = _kind(dtype, tf32)
    t = FWD_DGRAD_TILES.get(kind, {}).get(tuple(key)) if key is not None else None
    if t is None:
        base = _layer_tile(kind, "dgrad", key)
        t = tuple(base) + (_default_pair(dtype.itemsize, KW, sw), False, False)
    return t


def wgrad_plan(CKK: int, O: int, K: int, BM: int, BN: int, BK: int) -> Tuple[int, int]:
    """(splits S, chunk length) of the weight gradient's K = N x OH x OW: the smallest S that gives
    WG_TARGET_PROGRAMS programs, chunks of at least WG_MIN_CHUNK terms and a multiple of BK, at
    most WG_MAX_SPLITS partials. Shapes only, so the summation order is fixed."""
    tiles = _cdiv(CKK, BM) * _cdiv(O, BN)
    S = 1
    if tiles < WG_TARGET_PROGRAMS:
        S = max(1, min(WG_MAX_SPLITS, _cdiv(WG_TARGET_PROGRAMS, tiles), K // WG_MIN_CHUNK))
    chunk = _cdiv(_cdiv(K, S), BK) * BK
    return _cdiv(K, chunk), chunk


def wgrad_split(dtype: torch.dtype, tf32: bool, CKK: int, O: int, K: int, key=None) -> Tuple[int, int]:
    """The weight gradient's (splits, chunk length): wgrad_plan over the dtype class's plan tile
    (_TILES), never over the tile a launch uses. The partial sums, their boundaries and their order
    are then a function of the shapes and the dtype alone, so a tile from the table (or a later
    retune) changes the speed and never the bits.

    With a layer ``key`` (C, O, KH, KW, stride, OH, OW) that WG_FIXED_CHUNK lists, the chunks are
    fixed instead: m whole images (m OH OW terms) each, so S = ceil(N / m) grows with the batch and
    every chunk's partial is the same sum whatever the batch around it. Still shapes and dtype only."""
    if key is not None:
        m = WG_FIXED_CHUNK.get(_kind(dtype, tf32), {}).get(tuple(key))
        if m:
            P = int(key[5]) * int(key[6])
            chunk = m * P
            return max(1, _cdiv(K, chunk)), chunk
    BM, BN, BK = _TILES[_kind(dtype, tf32)][:3]
    return wgrad_plan(CKK, O, K, BM, BN, BK)


# Weight gradient layers whose split K uses fixed chunks of m whole images (wgrad_split): dtype class ->
# {layer key: m}. Entries only where a measured sweep showed it faster than the plan split.
WG_FIXED_CHUNK = {
    # G14 (RTX 5060, sm_120) small sweep 2026-11-29, batch 16: fixed chunks of 1, 2, 4, 8 images on the table tile, entries only
    # where the best beat the default by 3% or more (scripts/bench_conv_bwd.py --sweep --small)
    "f32": {
        (64, 128, 3, 3, 2, 28, 28): 1,   # l2_3x3s2, 1.12x over the plan split
        (128, 256, 3, 3, 2, 14, 14): 8,   # l3_3x3s2, 1.04x over the plan split
        (256, 256, 3, 3, 1, 14, 14): 4,   # l3_3x3, 1.03x over the plan split
        (256, 512, 1, 1, 2, 7, 7): 8,   # l4_1x1s2, 1.04x over the plan split
    },
    "tf32": {
        (128, 256, 3, 3, 2, 14, 14): 8,   # l3_3x3s2, 1.04x over the plan split
        (128, 256, 1, 1, 2, 14, 14): 2,   # l3_1x1s2, 1.09x over the plan split
    },
    "b16": {
        (64, 128, 1, 1, 2, 28, 28): 1,   # l2_1x1s2, 1.03x over the plan split
        (128, 256, 3, 3, 2, 14, 14): 4,   # l3_3x3s2, 1.08x over the plan split
        (128, 256, 1, 1, 2, 14, 14): 1,   # l3_1x1s2, 1.06x over the plan split
        (256, 512, 1, 1, 2, 7, 7): 8,   # l4_1x1s2, 1.05x over the plan split
    },
}


# =========================================================================== kernels

if triton is not None:

    @triton.jit
    def _wgrad_kernel(X, GT, Pt, C, H, W, O, OW, P, KTOT, CHUNK, KW, KKW, CKK,
                      sxn, sxc, sxh, sxw, sh, sw, ph, pw, dh, dw,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                      BIG: tl.constexpr):
        """acc[(c, u, v), o] over k = n P + p in chunk s: x read in place (A, gathered), the
        cotangent GT as [N P, O] (B: row k, contiguous along o)."""
        pid = tl.program_id(0)
        s = tl.program_id(1)
        tn = tl.cdiv(O, BN)
        pm = pid // tn
        pn = pid % tn
        rm = pm * BM + tl.arange(0, BM)          # (c, u, v)
        rn = pn * BN + tl.arange(0, BN)          # o
        mm = rm < CKK
        mn = rn < O
        c = rm // KKW
        uv = rm % KKW
        hoff = (uv // KW) * dh - ph
        woff = (uv % KW) * dw - pw
        xm = c * sxc + hoff * sxh + woff * sxw
        k0 = s * CHUNK
        k1 = tl.minimum(k0 + CHUNK, KTOT)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(k0, k1, BK):
            kk = kb + tl.arange(0, BK)
            mk = kk < k1
            nimg = kk // P
            if BIG:
                nimg = nimg.to(tl.int64)
                kg = kk.to(tl.int64)
            else:
                kg = kk
            p = kk % P
            i = p // OW
            j = p % OW
            hi = i[None, :] * sh + hoff[:, None]
            wi = j[None, :] * sw + woff[:, None]
            am = mm[:, None] & mk[None, :] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            a = tl.load(X + xm[:, None] + (nimg * sxn + i * (sh * sxh) + j * (sw * sxw))[None, :],
                        mask=am, other=0.0)
            b = tl.load(GT + kg[:, None] * O + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
            acc += tl.dot(a, b, input_precision=PREC)
        out = Pt + s * (O * CKK) + rn[None, :] * CKK + rm[:, None]
        tl.store(out, acc.to(Pt.dtype.element_ty), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _ordered_sum(Pt, OUT, E, S, BE: tl.constexpr):
        """OUT[e] = Pt[0, e] + Pt[1, e] + ... + Pt[S - 1, e], left to right."""
        e = tl.program_id(0) * BE + tl.arange(0, BE)
        me = e < E
        acc = tl.load(Pt + e, mask=me, other=0.0)
        for k in range(1, S):
            acc += tl.load(Pt + k * E + e, mask=me, other=0.0)
        tl.store(OUT + e, acc.to(OUT.dtype.element_ty), mask=me)

    @triton.jit
    def _dgrad_kernel(G, Wt, DX, N, C, H, W, O, OH, OW, KH, KW,
                      sgn, sgo, sgh, sgw, sdn, sdc, sdh, sdw,
                      sh, sw, ph, pw, H2, W2,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                      BIG: tl.constexpr, FLAT_G: tl.constexpr, FLAT_X: tl.constexpr,
                      ACROSS: tl.constexpr):
        """Residue class (rh, rw) of image n (program_id 2 and the first axis), dilation 1. Pixel q
        of the class grid [H2, W2] is output (h, w) = (h2 sh + rh, w2 sw + rw); its taps are
        u = qh + sh th with qh = (rh + ph) mod sh, reading cotangent row h2 + (rh + ph - qh) / sh - th.
        FLAT_G: the cotangent is [.., OH, OW] contiguous and W2 == OW, so its address is q plus a
        per tap constant; FLAT_X: likewise for the output (stride 1, W2 == W). ACROSS (small
        grids): the tile's rows run over (image, pixel) of all N images instead of one image's
        pixels, so no tile is mostly padding; then the image is a per row index."""
        pid = tl.program_id(0)
        pn = tl.program_id(1)
        r = tl.program_id(2)
        P2 = H2 * W2
        rh = r // sw
        rw = r % sw
        qh = (rh + ph) % sh
        qw = (rw + pw) % sw
        bh = (rh + ph - qh) // sh
        bw = (rw + pw - qw) // sw
        TH = (KH - qh + sh - 1) // sh
        TW = (KW - qw + sw - 1) // sw
        if ACROSS:
            m = pid * BM + tl.arange(0, BM)
            n = m // P2
            q = m % P2
            inn = m < N * P2
        else:
            tq = tl.cdiv(P2, BM)
            n = pid // tq
            q = (pid % tq) * BM + tl.arange(0, BM)
            inn = q < P2
        rn = pn * BN + tl.arange(0, BN)          # c
        h2 = q // W2
        w2 = q % W2
        h = h2 * sh + rh
        w = w2 * sw + rw
        mm = inn & (h < H) & (w < W)
        mn = rn < C
        rk = tl.arange(0, BK)
        if BIG:
            n = n.to(tl.int64)
        gn = n * sgn
        dn = n * sdn
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for t in range(0, TH * TW):
            th = t // TW
            tw = t % TW
            ih = h2 + bh - th
            iw = w2 + bw - tw
            ok = mm & (ih >= 0) & (ih < OH) & (iw >= 0) & (iw < OW)
            if FLAT_G:
                goff = q + ((bh - th) * OW + (bw - tw))
            else:
                goff = ih * sgh + iw * sgw
            wb = Wt + ((qh + th * sh) * KW + (qw + tw * sw)) * O * C
            for o0 in range(0, O, BK):
                ko = o0 + rk
                mk = ko < O
                a = tl.load(G + (gn + goff)[:, None] + ko[None, :] * sgo, mask=ok[:, None] & mk[None, :], other=0.0)
                b = tl.load(wb + ko[:, None] * C + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
                acc += tl.dot(a, b, input_precision=PREC)
        if FLAT_X:
            xoff = q
        else:
            xoff = h * sdh + w * sdw
        tl.store(DX + (dn + xoff)[:, None] + rn[None, :] * sdc, acc.to(DX.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])


if triton is not None:

    @triton.jit
    def _residue_sum(G, Wt, acc, gn, h2, w2, ok_m, rn, mn, rh, rw, ph, pw, sh, sw, KH, KW, O, C, OH, OW,
                     sgo, sgh, sgw, BK: tl.constexpr, PREC: tl.constexpr):
        """acc plus residue class (rh, rw)'s sum for class pixels (h2, w2): taps outer, channels
        inner, the order of _dgrad_kernel."""
        qh = (rh + ph) % sh
        qw = (rw + pw) % sw
        bh = (rh + ph - qh) // sh
        bw = (rw + pw - qw) // sw
        TH = (KH - qh + sh - 1) // sh
        TW = (KW - qw + sw - 1) // sw
        rk = tl.arange(0, BK)
        for t in range(0, TH * TW):
            th = t // TW
            tw = t % TW
            ih = h2 + bh - th
            iw = w2 + bw - tw
            ok = ok_m & (ih >= 0) & (ih < OH) & (iw >= 0) & (iw < OW)
            goff = ih * sgh + iw * sgw
            wb = Wt + ((qh + th * sh) * KW + (qw + tw * sw)) * O * C
            for o0 in range(0, O, BK):
                ko = o0 + rk
                mk = ko < O
                a = tl.load(G + (gn + goff)[:, None] + ko[None, :] * sgo, mask=ok[:, None] & mk[None, :], other=0.0)
                b = tl.load(wb + ko[:, None] * C + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
                acc += tl.dot(a, b, input_precision=PREC)
        return acc

    @triton.jit
    def _dgrad_pair_kernel(G, Wt, DX, C, H, W, O, OH, OW, KH, KW,
                           sgn, sgo, sgh, sgw, sdn, sdc, sdh, sdw, sh, ph, pw, H2, W2,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                           BIG: tl.constexpr):
        """Column stride 2: one program sums both column residues (rh, 0) and (rh, 1) of the same
        class pixels and stores them interleaved, so neighbouring lanes write neighbouring columns
        (the one residue per program store writes every other column: half of each memory
        transaction, and with 16 bit outputs a quarter). Each entry's sum is _dgrad_kernel's."""
        pid = tl.program_id(0)
        pn = tl.program_id(1)
        rh = tl.program_id(2)
        P2 = H2 * W2
        tq = tl.cdiv(P2, BM)
        n = pid // tq
        q0 = (pid % tq) * BM
        q = q0 + tl.arange(0, BM)
        h2 = q // W2
        w2 = q % W2
        ok_m = (q < P2) & (h2 * sh + rh < H)
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < C
        if BIG:
            n = n.to(tl.int64)
        gn = n * sgn
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        acc0 = _residue_sum(G, Wt, acc0, gn, h2, w2, ok_m, rn, mn, rh, 0, ph, pw, sh, 2, KH, KW, O, C, OH, OW,
                            sgo, sgh, sgw, BK, PREC)
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        acc1 = _residue_sum(G, Wt, acc1, gn, h2, w2, ok_m, rn, mn, rh, 1, ph, pw, sh, 2, KH, KW, O, C, OH, OW,
                            sgo, sgh, sgw, BK, PREC)
        both = tl.interleave(tl.trans(acc0), tl.trans(acc1))          # [BN, 2 BM]: entry 2 m + r = acc_r[m]
        e = tl.arange(0, 2 * BM)
        qe = q0 + e // 2
        he = (qe // W2) * sh + rh
        we = (qe % W2) * 2 + e % 2
        oke = (qe < P2) & (he < H) & (we < W)
        tl.store(DX + n * sdn + rn[:, None] * sdc + (he * sdh + we * sdw)[None, :],
                 both.to(DX.dtype.element_ty), mask=mn[:, None] & oke[None, :])


if triton is not None:

    @triton.jit
    def _residue_geom(rh, rw, ph, pw, sh, sw, KH, KW):
        """(qh, qw, bh, bw, TH, TW) of residue class (rh, rw): first kernel row and column, cotangent
        base offsets and tap counts, as in _dgrad_kernel."""
        qh = (rh + ph) % sh
        qw = (rw + pw) % sw
        bh = (rh + ph - qh) // sh
        bw = (rw + pw - qw) // sw
        TH = (KH - qh + sh - 1) // sh
        TW = (KW - qw + sw - 1) // sw
        return qh, qw, bh, bw, TH, TW

    @triton.jit
    def _flat_taps_sum(G, Wt, acc, gn, q, h2, w2, ok_m, rn, mn, qh, qw, bh, bw, TH, TW, sh, sw, KW, O, C,
                       OH, OW, sgo, sgh, sgw, BK: tl.constexpr, PREC: tl.constexpr, FLAT_G: tl.constexpr,
                       EVEN_O: tl.constexpr):
        """acc plus the forward convolution of the cotangent with the flipped weight over one residue
        class: ONE loop over k = (tap, channel block), so the compiler pipelines the loads across tap
        boundaries (the nested taps and channels loops of _residue_sum restart the pipeline at every
        tap). The order is taps outer, channels inner, the order of _dgrad_kernel: the same bits."""
        OB = tl.cdiv(O, BK)
        rk = tl.arange(0, BK)
        for kk in range(0, TH * TW * OB):
            t = kk // OB
            o0 = (kk - t * OB) * BK
            th = t // TW
            tw = t - th * TW
            ih = h2 + bh - th
            iw = w2 + bw - tw
            ok = ok_m & (ih >= 0) & (ih < OH) & (iw >= 0) & (iw < OW)
            if FLAT_G:
                goff = q + ((bh - th) * OW + (bw - tw))
            else:
                goff = ih * sgh + iw * sgw
            ko = o0 + rk
            wrow = ((qh + th * sh) * KW + (qw + tw * sw)) * O + ko
            if EVEN_O:
                a = tl.load(G + (gn + goff)[:, None] + ko[None, :] * sgo, mask=ok[:, None], other=0.0)
                b = tl.load(Wt + wrow[:, None] * C + rn[None, :], mask=mn[None, :], other=0.0)
            else:
                mk = ko < O
                a = tl.load(G + (gn + goff)[:, None] + ko[None, :] * sgo, mask=ok[:, None] & mk[None, :],
                            other=0.0)
                b = tl.load(Wt + wrow[:, None] * C + rn[None, :], mask=mk[:, None] & mn[None, :], other=0.0)
            acc += tl.dot(a, b, input_precision=PREC)
        return acc

    @triton.jit
    def _dgrad_fwd_kernel(G, Wt, DX, N, C, H, W, O, OH, OW, KH, KW,
                          sgn, sgo, sgh, sgw, sdn, sdc, sdh, sdw,
                          sh, sw, ph, pw, H2, W2,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                          BIG: tl.constexpr, FLAT_G: tl.constexpr, FLAT_X: tl.constexpr,
                          ACROSS: tl.constexpr, EVEN_O: tl.constexpr):
        """The input gradient as a forward convolution over the flipped weight, one residue class
        (program_id 2) per program, with one flat K loop (_flat_taps_sum). Pixels, images and stores
        as in _dgrad_kernel."""
        pid = tl.program_id(0)
        pn = tl.program_id(1)
        r = tl.program_id(2)
        P2 = H2 * W2
        rh = r // sw
        rw = r % sw
        qh, qw, bh, bw, TH, TW = _residue_geom(rh, rw, ph, pw, sh, sw, KH, KW)
        if ACROSS:
            m = pid * BM + tl.arange(0, BM)
            n = m // P2
            q = m % P2
            inn = m < N * P2
        else:
            tq = tl.cdiv(P2, BM)
            n = pid // tq
            q = (pid % tq) * BM + tl.arange(0, BM)
            inn = q < P2
        rn = pn * BN + tl.arange(0, BN)
        h2 = q // W2
        w2 = q % W2
        h = h2 * sh + rh
        w = w2 * sw + rw
        mm = inn & (h < H) & (w < W)
        mn = rn < C
        if BIG:
            n = n.to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        acc = _flat_taps_sum(G, Wt, acc, n * sgn, q, h2, w2, mm, rn, mn, qh, qw, bh, bw, TH, TW, sh, sw, KW,
                             O, C, OH, OW, sgo, sgh, sgw, BK, PREC, FLAT_G, EVEN_O)
        if FLAT_X:
            xoff = q
        else:
            xoff = h * sdh + w * sdw
        tl.store(DX + (n * sdn + xoff)[:, None] + rn[None, :] * sdc, acc.to(DX.dtype.element_ty),
                 mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _dgrad_fwd_pair_kernel(G, Wt, DX, C, H, W, O, OH, OW, KH, KW,
                               sgn, sgo, sgh, sgw, sdn, sdc, sdh, sdw, sh, ph, pw, H2, W2,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                               BIG: tl.constexpr, FLAT_G: tl.constexpr, EVEN_O: tl.constexpr):
        """Column stride 2, both column residues per program stored interleaved (_dgrad_pair_kernel),
        each summed by the flat K loop."""
        pid = tl.program_id(0)
        pn = tl.program_id(1)
        rh = tl.program_id(2)
        P2 = H2 * W2
        tq = tl.cdiv(P2, BM)
        n = pid // tq
        q0 = (pid % tq) * BM
        q = q0 + tl.arange(0, BM)
        h2 = q // W2
        w2 = q % W2
        ok_m = (q < P2) & (h2 * sh + rh < H)
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < C
        if BIG:
            n = n.to(tl.int64)
        gn = n * sgn
        qh, qw, bh, bw, TH, TW = _residue_geom(rh, 0, ph, pw, sh, 2, KH, KW)
        acc0 = tl.zeros((BM, BN), dtype=tl.float32)
        acc0 = _flat_taps_sum(G, Wt, acc0, gn, q, h2, w2, ok_m, rn, mn, qh, qw, bh, bw, TH, TW, sh, 2, KW,
                              O, C, OH, OW, sgo, sgh, sgw, BK, PREC, FLAT_G, EVEN_O)
        qh, qw, bh, bw, TH, TW = _residue_geom(rh, 1, ph, pw, sh, 2, KH, KW)
        acc1 = tl.zeros((BM, BN), dtype=tl.float32)
        acc1 = _flat_taps_sum(G, Wt, acc1, gn, q, h2, w2, ok_m, rn, mn, qh, qw, bh, bw, TH, TW, sh, 2, KW,
                              O, C, OH, OW, sgo, sgh, sgw, BK, PREC, FLAT_G, EVEN_O)
        both = tl.interleave(tl.trans(acc0), tl.trans(acc1))
        e = tl.arange(0, 2 * BM)
        qe = q0 + e // 2
        he = (qe // W2) * sh + rh
        we = (qe % W2) * 2 + e % 2
        oke = (qe < P2) & (he < H) & (we < W)
        tl.store(DX + n * sdn + rn[:, None] * sdc + (he * sdh + we * sdw)[None, :],
                 both.to(DX.dtype.element_ty), mask=mn[:, None] & oke[None, :])


def _big(*ts) -> bool:
    """True when an operand's offsets can pass int32 (index in int64 then)."""
    return any(sum((d - 1) * abs(st) for d, st in zip(t.shape, t.stride())) >= INT32_MAX for t in ts)


def _prec(dtype: torch.dtype, tf32: bool) -> str:
    return "tf32" if (tf32 and dtype == torch.float32) else "ieee"


def native_reason(op: str, x_shape, g_shape, attrs) -> Optional[str]:
    """None when the native kernel takes this use of the op, else why not (4d operands, groups 1,
    dilation 1 for the input gradient). Symbolic sizes are fine: the kernels read the shapes of the
    tensors they get, and index in int64 when an operand has 2**31 elements or more."""
    if triton is None:
        return "Triton is not installed"
    if len(x_shape) != 4 or len(g_shape) != 4:
        return "operands that are not 4d"
    if int(attrs.get("groups", 1)) != 1:
        return "grouped convolution"
    if op == "conv2d_input_grad" and _pair(attrs.get("dilation", 1)) != (1, 1):
        return "dilated input gradient"
    return None


def conv_weight_grad(x: torch.Tensor, g: torch.Tensor, kernel_size, stride=1, padding=0, dilation=1,
                     tf32: bool = False, tiles=None, events=None, chunk_images: Optional[int] = None) -> torch.Tensor:
    """w_bar [O, C, KH, KW] (x's dtype) for x [N, C, H, W] and the cotangent g [N, O, OH, OW].
    ``tiles`` overrides the table and ``events`` collects CUDA events: scripts/bench_conv_bwd.py only."""
    N, C, H, W = x.shape
    _, O, OH, OW = g.shape
    KH, KW = _pair(kernel_size)
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride), _pair(padding), _pair(dilation)
    CKK, P = C * KH * KW, OH * OW
    out = torch.empty((O, C, KH, KW), dtype=x.dtype, device=x.device)
    if N * P == 0 or out.numel() == 0:
        return out.zero_()
    BM, BN, BK, nw, ns = tiles or wgrad_tiles(x.dtype, tf32, (C, O, KH, KW, sh, OH, OW))
    if chunk_images:      # scripts/bench_conv_bwd.py sweeps only: fixed chunks of this many images
        chunk = chunk_images * P
        S = max(1, _cdiv(N * P, chunk))
    else:
        S, chunk = wgrad_split(x.dtype, tf32, CKK, O, N * P, (C, O, KH, KW, sh, OH, OW))
    _mark(events)
    gt = g.to(x.dtype).permute(0, 2, 3, 1).contiguous()      # [N, OH, OW, O]: B contiguous along o
    part = torch.empty((S, O, CKK), dtype=torch.float32, device=x.device) \
        if (S > 1 or x.dtype != torch.float32) else out
    grid = (_cdiv(CKK, BM) * _cdiv(O, BN), S)
    _mark(events)
    _wgrad_kernel[grid](x, gt, part, C, H, W, O, OW, P, N * P, chunk, KW, KH * KW, CKK,
                        *x.stride(), sh, sw, ph, pw, dh, dw,
                        BM=BM, BN=BN, BK=BK, PREC=_prec(x.dtype, tf32), BIG=_big(x, gt),
                        num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    if part is not out:
        E = O * CKK
        _ordered_sum[(triton.cdiv(E, 1024),)](part, out, E, S, BE=1024, num_warps=4, enable_fp_fusion=False)
    _mark(events)
    return out


def conv_input_grad(g: torch.Tensor, w: torch.Tensor, input_size, stride=1, padding=0, dilation=1,
                    tf32: bool = False, tiles=None, events=None, across: Optional[bool] = None,
                    pair: Optional[bool] = None, impl: str = "fwd") -> torch.Tensor:
    """x_bar [N, C, H, W] (g's dtype) for the cotangent g [N, O, OH, OW] and the weight w [O, C, KH, KW].
    ``impl="fwd"`` (the default) runs the forward convolution over the flipped weight with one flat K
    loop and its own tile table (fwd_dgrad_config); ``impl="residue"`` keeps the earlier nested loop
    kernels (scripts/bench_conv_bwd.py and the tests compare the two: same bits). ``tiles`` may be a
    5 tuple or an 8 tuple (..., pair, across, cl)."""
    if impl == "fwd" and tiles is None and across is None and pair is None:
        C, KH, KW = w.shape[1:]
        key = (C, g.shape[1], KH, KW, _pair(stride)[0], int(input_size[-2]), int(input_size[-1]))
        if (_kind(g.dtype, tf32), key) in FWD_DGRAD_RESIDUE:
            impl = "residue"
    if impl == "fwd":
        return _conv_input_grad_fwd(g, w, input_size, stride, padding, dilation, tf32, tiles, events, across, pair)
    N, O, OH, OW = g.shape
    _, C, KH, KW = w.shape
    H, W = (int(input_size[-2]), int(input_size[-1]))
    (sh, sw), (ph, pw) = _pair(stride), _pair(padding)
    if _pair(dilation) != (1, 1):
        raise ValueError("the native input gradient takes dilation 1 only")
    out = torch.empty((N, C, H, W), dtype=g.dtype, device=g.device)
    if out.numel() == 0:
        return out
    _mark(events)
    wt = w.to(g.dtype).permute(2, 3, 0, 1).contiguous()      # [KH, KW, O, C]: B contiguous along c
    H2, W2 = _cdiv(H, sh), _cdiv(W, sw)
    BM, BN, BK, nw, ns = tiles or dgrad_tiles(g.dtype, tf32, (C, O, KH, KW, sh, H, W))
    flat_g = W2 == OW and g.stride(3) == 1 and g.stride(2) == OW
    flat_x = (sh, sw) == (1, 1)            # out is contiguous NCHW and W2 == W
    if across is None:      # tiles over all images for grids too small to fill one tile per image well
        across = H2 * W2 < DG_ACROSS_BELOW
    if pair is None:
        # column stride 2: both column residues per program, stored interleaved. Measured at batch 32
        # (RTX 5070 Ti, 2026-11-29): 16 bit outputs and 1 x 1 kernels gain (bf16 1 x 1: 0.30 to
        # 0.076 ms, float32 1 x 1: 0.18 to 0.089 ms); float32 3 x 3 loses (0.30 to 0.40 ms: twice the
        # work per program, half the programs), so it keeps one residue per program. Same bits.
        pair = sw == 2 and not across and (g.element_size() == 2 or KW == 1)
    if pair and sw == 2 and not across:
        grid = (N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh)
        _mark(events)
        _dgrad_pair_kernel[grid](g, wt, out, C, H, W, O, OH, OW, KH, KW, *g.stride(), *out.stride(),
                                 sh, ph, pw, H2, W2, BM=BM, BN=BN, BK=BK, PREC=_prec(g.dtype, tf32),
                                 BIG=_big(g, out), num_warps=nw, num_stages=ns, enable_fp_fusion=False)
        _mark(events)
        return out
    grid = (_cdiv(N * H2 * W2, BM) if across else N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh * sw)
    _mark(events)
    _dgrad_kernel[grid](g, wt, out, N, C, H, W, O, OH, OW, KH, KW, *g.stride(), *out.stride(),
                        sh, sw, ph, pw, H2, W2, BM=BM, BN=BN, BK=BK, PREC=_prec(g.dtype, tf32),
                        BIG=_big(g, out), FLAT_G=flat_g, FLAT_X=flat_x,
                        ACROSS=across, num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out


def _conv_input_grad_fwd(g, w, input_size, stride, padding, dilation, tf32, tiles, events, across, pair):
    """impl "fwd" of conv_input_grad: _dgrad_fwd_kernel or _dgrad_fwd_pair_kernel on the
    fwd_dgrad_config tiles (or ``tiles``); ``across`` and ``pair`` override the table's flags."""
    N, O, OH, OW = g.shape
    _, C, KH, KW = w.shape
    H, W = (int(input_size[-2]), int(input_size[-1]))
    (sh, sw), (ph, pw) = _pair(stride), _pair(padding)
    if _pair(dilation) != (1, 1):
        raise ValueError("the native input gradient takes dilation 1 only")
    out = torch.empty((N, C, H, W), dtype=g.dtype, device=g.device)
    if out.numel() == 0:
        return out
    _mark(events)
    wt = w.to(g.dtype).permute(2, 3, 0, 1).contiguous()      # [KH, KW, O, C]: B contiguous along c
    H2, W2 = _cdiv(H, sh), _cdiv(W, sw)
    cfg = tuple(tiles) if tiles is not None else fwd_dgrad_config(g.dtype, tf32, (C, O, KH, KW, sh, H, W), KW, sw)
    if len(cfg) == 5:
        cfg = cfg + (_default_pair(g.element_size(), KW, sw), False, False)
    BM, BN, BK, nw, ns, t_pair, t_across, t_cl = cfg
    if t_cl and not g.is_contiguous(memory_format=torch.channels_last):
        # channels last cotangent: the A tile is contiguous along K (channels) at an offset that is a
        # multiple of O, so its loads vectorize; the NCHW tile shifts by a tap dependent amount
        g = g.contiguous(memory_format=torch.channels_last)
    across = t_across if across is None else across
    pair = (t_pair if pair is None else pair) and sw == 2 and not across
    flat_g = W2 == OW and g.stride(3) == 1 and g.stride(2) == OW
    flat_x = (sh, sw) == (1, 1)
    even_o = O % BK == 0
    prec = _prec(g.dtype, tf32)
    if pair:
        grid = (N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh)
        _mark(events)
        _dgrad_fwd_pair_kernel[grid](g, wt, out, C, H, W, O, OH, OW, KH, KW, *g.stride(), *out.stride(),
                                     sh, ph, pw, H2, W2, BM=BM, BN=BN, BK=BK, PREC=prec, BIG=_big(g, out),
                                     FLAT_G=flat_g, EVEN_O=even_o, num_warps=nw, num_stages=ns,
                                     enable_fp_fusion=False)
        _mark(events)
        return out
    grid = (_cdiv(N * H2 * W2, BM) if across else N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh * sw)
    _mark(events)
    _dgrad_fwd_kernel[grid](g, wt, out, N, C, H, W, O, OH, OW, KH, KW, *g.stride(), *out.stride(),
                            sh, sw, ph, pw, H2, W2, BM=BM, BN=BN, BK=BK, PREC=prec, BIG=_big(g, out),
                            FLAT_G=flat_g, FLAT_X=flat_x, ACROSS=across, EVEN_O=even_o,
                            num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    _mark(events)
    return out


def output_and_workspace(op: str, a, b, size, stride=1, padding=0, dilation=1, tf32: bool = False):
    """(output shape, output dtype, [workspace bytes]) of conv_weight_grad(a = x, b = g) or
    conv_input_grad(a = g, b = w), for the memory planner (compiler/memory.py)."""
    if op == "conv2d_weight_grad":
        N, C, _, _ = a.shape
        _, O, OH, OW = b.shape
        KH, KW = _pair(size)
        CKK = C * KH * KW
        S, _ = wgrad_split(a.dtype, tf32, CKK, O, N * OH * OW, (C, O, KH, KW, _pair(stride)[0], OH, OW))
        ws = [N * OH * OW * O * a.element_size()]                   # the channels last cotangent
        if S > 1 or a.dtype != torch.float32:
            ws.append(S * O * CKK * 4)
        return (O, C, KH, KW), a.dtype, ws
    N, O, _, _ = a.shape
    _, C, KH, KW = b.shape
    H, W = (int(size[-2]), int(size[-1]))
    return (N, C, H, W), a.dtype, [KH * KW * O * C * a.element_size()]


def _mark(events) -> None:
    if events is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append(e)
