"""Native convolution gradients on CUDA: ``conv2d_weight_grad`` and ``conv2d_input_grad`` as
Truestar's own Triton implicit GEMM kernels. The default on CUDA (compiler/lower.py;
TRUESTAR_NATIVE_CONV_GRAD=0 keeps the kernel rules, conv_rules.py).

Layout rule (measured on an L4 with a plain 1024 x 1024 x 4096 Triton GEMM): a float32 ``tl.dot`` runs at 12.7
TFLOPS when its B operand is contiguous along the GEMM's N and at 7.1 when B is contiguous along K;
the A operand's layout hardly matters (12.7 and 13.0). Both kernels are built so B is N contiguous.

Weight gradient, ``w_bar[o, c, u, v] = sum over (n, i, j) of x[n, c, i s + u d - p, ...] * g[n, o, i, j]``:
a GEMM with M = (c, u, v), N = o and a long K = (n, i, j). A is x read in place through strided
addresses (zero padding is a load mask, no unfolded copy). B is the cotangent as [N, OH, OW, O], a
channels last copy made once per call (contiguous along o). The default for 16 or more input channels
is the per tap kernel (_wgrad_cl_kernel: one GEMM per tap (u, v) with M = o, N = c), which reads both
operands through their strides, in place or as the channels last copies its per layer config asks for
(wgrad_cl_config; resnet18's 1 x 1 stride 2 layers make no copy); it writes its partials tap major
[KH KW, O, C] (contiguous stores) and the last pass of the ordered sum turns them to [O, C, KH, KW]
(_ordered_sum_taps: same adds, same order). On the layers of WG_IMAGE_BLOCKS its k blocks start at
every image's first pixel, so a block never spans two images and an NCHW cotangent is read in place
with loads contiguous along k. Few outputs and a long K leave one
kernel short of programs, so K is cut into chunks of m whole images (sample split): program
(tile, s) sums chunk s, the k = n OH OW + p of images s m .. s m + m - 1, in increasing order into a
float32 partial, and a second kernel adds the partials in the order 0, 1, ..., S - 1 with
S = ceil(N / m). m comes from one image's problem and the dtype (``wgrad_images``), never from the
batch, so a larger batch runs more chunks side by side, and chunk s's partial is the same sum
whatever images follow it: in float32 the weight gradient of a batch is bitwise the left to right
float32 sum of the gradients of its consecutive groups of m images. When more partials than
WG_PART_BYTES would be held, the chunks run in passes whose running sum keeps the same left to right
adds (``wgrad_pass_chunks``: the bits do not depend on the pass size). A layer of WG_SERIAL runs one
program per tile over all its chunks instead, adding the chunks' float32 sums in the same order in
registers (no partials, no second sum launch; the same bits). Tiles, chunks and passes
come from the shapes and dtype only (``wgrad_split``, ``wgrad_tiles``), never from the data, the GPU
or a timing, and there are no atomics: the same bits on every call and after a recompile.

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

import os
from typing import Dict, Optional, Tuple

import torch

from .. import _binsink


def _lumen_ovec() -> bool:
    """Whether the Lumen tap conv takes the staged 16 byte output stores (lumen.conv.OVEC, default True)."""
    from ..lumen import conv as LC
    return LC.OVEC


try:  # Triton is optional (CPU only installs)
    import triton
    import triton.language as tl
except Exception:  # noqa: BLE001
    triton = None

INT32_MAX = 2 ** 31 - 1
WG_TARGET_PROGRAMS = 232     # programs wanted for the weight gradient (four per SM of an L4); shapes only
WG_MIN_CHUNK = 512           # do not cut a pixel chunk below this many terms (wgrad_plan)
WG_IMAGE_TERMS = 2048        # least terms of an image chunk (wgrad_images): partials cost <= 4 / 2048 bytes per flop
WG_MAX_SPLITS = 64           # wgrad_plan only (no layer key); the image chunks of wgrad_split have no cap
WG_PART_BYTES = 64 << 20     # float32 partials held at once; more chunks run in passes (wgrad_pass_chunks)
DG_ACROSS_BELOW = 0           # input gradient grids below this many pixels tile across images (off: measured slower)


def _pair(v):
    if type(v) is tuple and len(v) == 2 and type(v[0]) is int and type(v[1]) is int:
        return v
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


# Rows last (the kernels' RL): a tile whose addresses Triton cannot prove contiguous along either axis
# (a strided gather, or a store whose row offsets wrap at an image edge) is laid out across threads by
# a tie rule, and Triton 3.9 breaks the tie the other way from 3.6: 3.6 runs the tile's first axis
# fastest, 3.9 its last. The kernels and tile tables here were written and tuned on 3.6, and under 3.9
# the same tiles ran up to 4x slower: resnet18's l1 3 x 3 input gradient (bfloat16, batch 16, L40S at
# 1500 MHz, GPU time) 0.155 ms against 0.039 under 3.6, every program dividing 64 row indices per thread
# instead of 1 (ncu: 255 registers, 1.8x the instructions); the l4 stride 2 weight gradient 0.161
# against 0.046. With RL those loads and stores are written turned around (the first axis last,
# tl.trans back), so 3.9 lays them out as 3.6 did: 0.040 and 0.053 ms. Where it is set (measured per
# kernel under 3.9, same box): the input gradient's store when it is a tie (over all images, or a
# strided output); the per tap weight gradient's tie operands for 16 bit operands only (float32 and
# TF32 1 x 1 stride 2 layers ran slower turned); the turned gather kernel for float32 and TF32 only
# (resnet18's bfloat16 stem 0.179 against 0.189 turned); the gather kernel's tie operands. The column
# pair kernel keeps its store (no gain). The same elements are loaded and stored and every dot is the
# same, so the bits are the same (tests/test_conv_bwd_native.py runs both ways; every layer of
# scripts/bench_conv_bwd.py gave one digest per mode on 3.6 and 3.9, either way). None: by the Triton
# version (3.9 on); TRUESTAR_CONV_ROWS_LAST=0/1 forces it. Read when a plan is built, not in the
# per call key (an environment read there cost about 0.7 us a call): the bits are the same either
# way, so a plan built before a change is still exact (_PLANS.clear() rebuilds with the new form).
ROWS_LAST: Optional[bool] = None


def rows_last() -> bool:
    """True when the conv gradient kernels write their tie broken loads and stores turned around
    (ROWS_LAST): Triton 3.9 and later, where the layout tie rule runs a tile's last axis fastest."""
    env = os.environ.get("TRUESTAR_CONV_ROWS_LAST")
    if env is not None and env.strip() != "":
        return env.strip() != "0"
    if ROWS_LAST is not None:
        return bool(ROWS_LAST)
    return _triton_at_least(3, 9)


def _rl(a_tie: bool, b_tie: bool) -> int:
    """The RL constexpr of a weight gradient kernel: bit 1 turns its A tile around, bit 2 its B tile,
    each only where that tile is a tie (no address provably contiguous along either axis: Triton
    specializes a stride of 1, so a unit stride axis is never a tie) and rows_last() is on. A tile
    that is not a tie keeps its form: turned around it measured slower under 3.9 (resnet18's channels
    last 3 x 3 weight gradients, bfloat16: 0.079 against 0.061 ms at l1)."""
    if not rows_last():
        return 0
    return (1 if a_tie else 0) | (2 if b_tie else 0)


_TRITON_AT_LEAST: Dict[Tuple[str, int, int], bool] = {}


def _triton_at_least(major: int, minor: int) -> bool:
    """Triton's version is at least major.minor; parsed once per version string, since every conv
    gradient call reads it in its plan key (parsing it there cost about 1 us a call)."""
    if triton is None:
        return False
    key = (getattr(triton, "__version__", ""), major, minor)
    hit = _TRITON_AT_LEAST.get(key)
    if hit is None:
        try:
            parts = key[0].split("+")[0].split(".")
            hit = (int(parts[0]), int(parts[1])) >= (major, minor)
        except (ValueError, IndexError):
            hit = False
        _TRITON_AT_LEAST[key] = hit
    return hit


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
        (3, 64, 7, 7, 2, 112, 112): (16, 64, 32, 4, 3),   # stem7x7s2: L40S 2026-12-05, 0.309 ms (32 x 64 x 32: 0.396)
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
    ("tf32", "wgrad"): {
        (3, 64, 7, 7, 2, 112, 112): (16, 64, 16, 4, 3),   # stem7x7s2 with g in place: L40S 2026-12-05, 0.277 ms (class tile 0.65)
    },
    ("f32", "wgrad"): {
        (3, 64, 7, 7, 2, 112, 112): (16, 64, 64, 2, 3),   # stem7x7s2: t16 (L40S 1500 MHz, graph, 433 configs) 617.5 us (16 x 64 x 32, 4 warps: 698.0)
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
    # only where the best beat the class default by 3% or more; times in the comment are G14 ms. Then the
    # L40S (sm_89, 2520 MHz) sweep of 2026-12-05 (bench_conv_bwd.py --sweep, every 3 x 3 layer, batch 16,
    # event per call with the one launch layout copies): its best replaced an entry where it beat it by 3%
    # or more ("L40S" times, ms).
    "f32": {
        (64, 64, 3, 3, 1, 56, 56): (128, 64, 16, 4, 3, False, False, False),   # l1_3x3 0.598 (default 0.675); L40S 0.154, best of the sweep
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 32, 4, 3, True, False, True),     # l2_3x3s2 L40S 0.108 (G14 entry 0.114)
        (128, 128, 3, 3, 1, 28, 28): (64, 64, 32, 4, 3, False, False, True),   # l2_3x3 L40S 0.156 (residue 0.167)
        (128, 256, 3, 3, 2, 28, 28): (64, 64, 64, 4, 2, False, True, True),    # l3_3x3s2 L40S 0.107 (G14 entry 0.127)
        # "g16" entries: L40S at 1500 MHz, batch 16 (resnet18's float32 step), GPU time of a CUDA graph of 20
        # calls (2026-12-06), the best of 56 tiles on the entry's flags, each checked bitwise equal to the entry first
        (128, 256, 1, 1, 2, 28, 28): (32, 64, 32, 4, 4, True, False, False),   # l3_1x1s2 g16 19.7 us (24.9)
        (256, 256, 3, 3, 1, 14, 14): (32, 64, 32, 4, 3, False, True, True),    # l3_3x3 g16 173.1 us (64 x 64: 187.1)
        (256, 512, 3, 3, 2, 14, 14): (32, 64, 16, 4, 4, False, True, True),    # l4_3x3s2 g16 121.0 us (64 x 64 x 64: 150.4)
        (256, 512, 1, 1, 2, 14, 14): (32, 64, 32, 4, 4, True, False, False),   # l4_1x1s2 g16 21.9 us (31.7)
        (512, 512, 3, 3, 1, 7, 7): (32, 64, 64, 4, 3, False, False, True),     # l4_3x3 t16 (see tf32) 218.5 us (L40S entry 226.2)
    },
    "tf32": {
        (64, 64, 3, 3, 1, 56, 56): (128, 64, 32, 4, 3, False, False, True),    # l1_3x3 L40S 0.097 (class 0.121)
        (64, 128, 3, 3, 2, 56, 56): (64, 64, 32, 4, 3, True, False, True),     # l2_3x3s2 L40S 0.068 (G14 entry 0.075)
        # "t16" entries: L40S at 1500 MHz, batch 16, GPU time of a CUDA graph of 20 calls (2026-12-06), the best
        # of 108 tiles on the entry's flags, then every flag on the best 3 to 4 tiles, each checked bitwise equal
        # to the entry first
        (128, 128, 3, 3, 1, 28, 28): (64, 64, 32, 4, 3, False, True, True),   # l2_3x3 t16 69.5 us (L40S entry 77.1)
        (128, 256, 3, 3, 2, 28, 28): (64, 64, 32, 4, 3, True, False, True),    # l3_3x3s2 L40S 0.073 (G14 entry 0.080)
        (256, 256, 3, 3, 1, 14, 14): (64, 128, 64, 8, 3, False, True, True),   # l3_3x3 t16 78.8 us (L40S entry 81.9)
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 32, 4, 3, True, False, True),    # l4_3x3s2 L40S 0.101 (G14 entry 0.108)
        (512, 512, 3, 3, 1, 7, 7): (32, 128, 64, 4, 3, False, True, True),     # l4_3x3 t16 95.3 us (r2 entry 100.2)
    },
    "b16": {
        # "g32" entries: L40S at 1500 MHz, batch 32 (resnet18's AMP step), GPU time of a CUDA graph of 20 calls
        # (2026-12-06), the best of 56 tiles x 8 flags, every one checked bitwise equal to the earlier entry first
        # resnet18 layers whose entry the shape rule (dgrad_rule) gives as is are left to the rule; these beat it
        (64, 128, 1, 1, 2, 56, 56): (128, 64, 64, 4, 2, True, False, False),   # l2_1x1s2 g32 17.8 us (class 24.9)
        (128, 256, 3, 3, 2, 28, 28): (64, 128, 32, 4, 3, False, True, True),   # l3_3x3s2 g32 46.4 us (L40S entry 49.1)
        (128, 256, 1, 1, 2, 28, 28): (64, 128, 64, 4, 2, True, False, False),  # l3_1x1s2 g32 15.4 us (class 17.6)
        (256, 512, 1, 1, 2, 14, 14): (64, 64, 64, 4, 2, True, False, False),   # l4_1x1s2 g32 15.2 us (class 21.7)
        (256, 512, 3, 3, 2, 14, 14): (64, 64, 64, 4, 3, False, True, True),    # l4_3x3s2 L40S 0.054 (G14 entry 0.067)
    },
}

# Layers where the residue kernels (impl "residue") measured faster than every forward convolution
# config: the default impl runs them there. Same bits either way (tests: test_fwd_input_grad_has_the_
# residue_kernels_bits), so this too is a speed choice per shape and dtype only.
FWD_DGRAD_RESIDUE: set = set()
# was ("f32", l2_3x3): residue 0.548 ms against 0.577 on the G14; on the L40S (2026-12-05) the forward
# config of FWD_DGRAD_TILES is faster (0.156 against 0.167 ms)


# Triton 3.9 note (2026-12-10): FWD_DGRAD_TILES_TRITON (2026-12-09) replaced the ACROSS entries of resnet18's
# 3 x 3 layers on Triton 3.9, measured then as spilling (l1_3x3 277.7 us). On the 0.5 head the ACROSS entries
# above are the faster ones on Triton 3.9.0 again (L40S 1500 MHz, batch 32, NCHW cotangent, graph of 20 calls:
# l1_3x3 70.0 against 103.7 us, l2_3x3 61.2 against 88.4, l3_3x3s2 45.4 against 50.5, l4_3x3s2 46.6 against
# 51.7, l3_3x3 and l4_3x3 within 3%), so every Triton release reads this table.


def _default_pair(elem_size: int, KW: int, sw: int) -> bool:
    return sw == 2 and (elem_size == 2 or KW == 1)


def fwd_dgrad_config(dtype: torch.dtype, tf32: bool, key, KW: int, sw: int):
    """(BM, BN, BK, warps, stages, pair, across, cl) of the forward convolution input gradient for the
    layer key (C, O, KH, KW, stride, H, W): shapes and dtype only, never the batch."""
    kind = _kind(dtype, tf32)
    t = FWD_DGRAD_TILES.get(kind, {}).get(tuple(key)) if key is not None else None
    if t is None and key is not None and tile_rule_on():
        t = dgrad_rule(kind, key)
    if t is None:
        base = _layer_tile(kind, "dgrad", key)
        t = tuple(base) + (_default_pair(dtype.itemsize, KW, sw), False, False)
    return t


def tile_rule_on() -> bool:
    """TRUESTAR_CONV_TILE_RULE (default on): a layer that no per layer table names takes its
    convolution gradient tiles from the shape rules (dgrad_rule, wgrad_rule) instead of the one class
    default tile. Speed only: every tile keeps the bits (tests/test_conv_tile_rule.py)."""
    return os.environ.get("TRUESTAR_CONV_TILE_RULE", "1").strip().lower() not in ("0", "off", "false", "no")


def dgrad_rule(kind: str, key):
    """The 16 bit input gradient tile (BM, BN, BK, warps, stages, pair, across, cl) of a layer that no
    table names, by shape class: kernel size and stride, then bands of the input channels C (the
    columns of the product) and of the input pixels. None (float32 and tf32, other kernel sizes)
    keeps the class default (_TILES).

    From the shape class sweep of 2026-12-10 (L40S at 1500 MHz, batch 32, NCHW cotangent, GPU time
    of a CUDA graph of 20 calls, 40 to 80 tiles per layer, every one bitwise equal to the residue
    kernels; local_agents/DONE_06_L13_S2.md): resnet50's 21 distinct layers and resnet18's, against
    the class default. Times in us, class default then rule:
      1 x 1 s1: l1c1 196.4 52.0, l2c1a 213.4 99.0, l2c1 137.8 37.1, l3c1a 159.0 63.2, l1c1a 59.9 26.4,
                l2c3 70.3 47.9, l1c3 80.8 75.2, l3c3 49.6 42.2, l4c3 87.4 36.3, l3c1 48.9 34.8,
                l4c1a 88.1 56.8, l4c1 83.9 30.1
      1 x 1 s2: l2ds 115.4 94.4, l3ds 109.6 86.8, l4ds 185.3 69.8
      3 x 3 s2: l2c2s 120.2 84.9, l3c2s 121.2 74.4, l4c2s 211.0 77.1
    A wide cotangent (more output than input channels, C at most 64) pays for its channels last
    copy more than it gains, so it stays in place."""
    if kind != "b16" or key is None:
        return None
    C, O, KH, KW, s, H, W = key
    if KH != KW or KH not in (1, 3) or s not in (1, 2):
        return None
    px = H * W
    if KH == 1 and s == 1:
        if C <= 64 and O > C:
            return (64, 64, 64, 4, 3, False, False, False)
        if px <= 196:
            return (64, 128, 32 if C >= 1024 else 64, 4, 3, False, True, True)
        if C >= 256:
            return (64, 128, 32, 4, 3, False, True, True)
        return (128, 64, 32, 4, 3, False, True, True)
    if KH == 1:
        if C >= 1024:
            return (128, 64, 64, 4, 3, False, True, True)
        if C >= 512:
            return (64, 128, 64, 4, 3, True, False, True)
        return (64, 128, 32, 4, 3, True, False, False)
    if s == 1:
        return (128, 64, 32, 4, 3, False, True, True) if C <= 128 else (64, 64, 64, 4, 3, False, True, True)
    if C <= 64:
        return (128, 64, 32, 4, 3, True, False, True)
    if C <= 256:
        return (128, 64, 64, 4, 3, False, True, True)
    return (64, 128, 32, 4, 3, False, True, True)


def wgrad_rule(kind: str, key):
    """The per tap weight gradient config of a layer no table names, by shape class; None keeps the
    class default (WGRAD_CL_TILES, WGRAD_CL_LAYOUT). No class has one yet: the 2026-12-10 sweep read
    the input activation as [N, C, H, W], while a 16 bit training step keeps every activation over
    16 x 16 pixels channels last (TRUESTAR_FUSE_SKIP=actcl), where the class default already runs
    resnet50's 1 x 1 layers at 47 to 71 us (local_agents/DONE_06_L13_S2.md, section 6)."""
    return None


# The channels last weight gradient (_wgrad_cl_kernel): (BO, BC, BK, warps, stages) per dtype class,
# BK the class plan tile's (_TILES), so the chunks of wgrad_split are whole blocks. Untimed defaults
# (2026-11-30); a sweep belongs to the measurement pass. TRUESTAR_WGRAD_CL=0 keeps _wgrad_kernel.
WGRAD_CL_TILES = {
    "f32": (64, 64, 32, 4, 3),
    "tf32": (64, 64, 16, 4, 3),
    "b16": (64, 64, 32, 4, 3),
}

# Operand layouts of the per tap kernel per dtype class: (cotangent channels last, input channels
# last). A layout is a copy per call (the kernel reads either through strides); without one the
# operand is read in place. The bits do not depend on it (same chunks, same order of k).
WGRAD_CL_LAYOUT = {
    "f32": (True, True),
    "tf32": (True, True),
    "b16": (True, True),
}

# Per layer configs of the per tap kernel: dtype class -> {layer key (C, O, KH, KW, stride, OH, OW):
# (BO, BC, BK, warps, stages, cotangent channels last, input channels last)}. Speed only: every entry
# sums the chunks of wgrad_split in the same order of k (tests/test_conv_bwd_native.py, per tap
# layouts section, checks each entry against the class default's bits). Entries: torchvision
# resnet18's layers, the fastest of 7 tiles x 4 layouts at batch 16 timed like scripts/bench_conv_bwd.py
# (one CUDA event pair per call, host time included; L40S at 2520 MHz, 2026-12-05) where it beat the
# class default by 3% or more; "tap major stores" entries from the resweep of the 3 x 3 layers after
# the partials became tap major (6 tiles x 4 layouts, 5% or more). A 1 x 1 stride 2 layer reads both
# operands in place (no copy at all):
# its NCHW cotangent is contiguous along the pixels, so the two copies cost more than they save.
# "r2" entries: the L40S r2 sweep (2026-12-05) of tiles, stages (3, 4), 8 warp tiles, layouts, m and
# WG_IMAGE_BLOCKS together, taken where the best beat the current config by 4% or more; with image blocks
# the in place NCHW cotangent (False in the 6th place) usually wins, as its k loads are contiguous.
WGRAD_CL_LAYER: dict = {
    "f32": {
        (64, 128, 1, 1, 2, 28, 28): (32, 32, 32, 4, 3, False, False),    # l2_1x1s2 0.081 ms (0.160); r2 image blocks 0.059
        (128, 256, 1, 1, 2, 14, 14): (32, 128, 16, 4, 3, False, False),  # l3_1x1s2 t16 43.2 us (64 x 64: 45.9; see FWD_DGRAD_TILES tf32)
        (256, 512, 1, 1, 2, 7, 7): (128, 64, 32, 4, 2, False, False),    # l4_1x1s2 L40S 1500 MHz batch 16 graph: 30.8 us (r2 entry 45.1)
        (128, 128, 3, 3, 1, 28, 28): (64, 64, 16, 4, 3, False, True),    # l2_3x3 r2, image blocks, m 1: 0.160 (0.171)
    },
    "tf32": {
        (64, 64, 3, 3, 1, 56, 56): (64, 64, 32, 4, 3, False, True),      # l1_3x3 r2, image blocks: 0.117 (0.136)
        (128, 128, 3, 3, 1, 28, 28): (128, 64, 32, 8, 3, False, True),   # l2_3x3 r2, image blocks: 0.097 (0.115)
        (64, 128, 3, 3, 2, 28, 28): (64, 64, 32, 4, 3, False, True),     # l2_3x3s2 r2, image blocks, m 1: 0.072 (0.094)
        (64, 128, 1, 1, 2, 28, 28): (32, 32, 32, 4, 3, False, False),    # l2_1x1s2 0.058 (0.129)
        (128, 256, 1, 1, 2, 14, 14): (32, 32, 32, 4, 3, False, False),   # l3_1x1s2 0.059 (0.107)
        (256, 512, 1, 1, 2, 7, 7): (32, 32, 32, 4, 3, False, False),     # l4_1x1s2 0.053 (0.093); r2 image blocks 0.042
    },
    # "g32" entries: L40S at 1500 MHz, batch 32 (resnet18's AMP step), GPU time of a CUDA graph of 20 calls
    # (2026-12-06), the best of 56 tiles on the entry's layout where it beat the entry by 4% or more, each
    # checked bitwise equal to the entry first
    "b16": {
        (64, 64, 3, 3, 1, 56, 56): (64, 64, 64, 4, 3, False, True),      # l1_3x3 r2, image blocks: 0.067 (0.080)
        (64, 128, 3, 3, 2, 28, 28): (64, 64, 64, 4, 3, True, True),      # l2_3x3s2 0.100 (0.109), tap major stores
        (64, 128, 1, 1, 2, 28, 28): (32, 64, 32, 8, 3, True, True),      # l2_1x1s2 xcl 22.8 us (g32 entry 33.4)
        (128, 128, 3, 3, 1, 28, 28): (64, 64, 64, 4, 3, False, True),    # l2_3x3 r2, image blocks: 0.061 (0.068)
        (128, 256, 3, 3, 2, 14, 14): (64, 64, 32, 4, 3, True, True),     # l3_3x3s2 g32 54.2 us (BK 64: 56.5)
        (128, 256, 1, 1, 2, 14, 14): (64, 64, 32, 4, 3, False, False),   # l3_1x1s2 xcl 14.8 us (g32 entry 20.3)
        # "xcl" entries: L40S at 1500 MHz, batch 32, the input channels last as the training step stores
        # it (conv_rules.act_channels_last: images over SMALL_IMAGE) and an NCHW cotangent, GPU time of a
        # CUDA graph of 20 calls (2026-12-10), the best of 60 tiles and layouts where it beat the config
        # before by 4% or more, every candidate bitwise equal to the class default (resnet50's layers)
        (64, 256, 1, 1, 1, 56, 56): (64, 64, 64, 8, 3, False, True),     # resnet50 l1 conv3 and downsample xcl 93.4 us (189.8)
        (64, 64, 1, 1, 1, 56, 56): (32, 64, 64, 8, 3, True, True),       # resnet50 l1 first conv1 xcl 51.9 us (63.2)
        (256, 64, 1, 1, 1, 56, 56): (64, 64, 64, 8, 3, True, True),      # resnet50 l1 conv1 xcl 58.4 us (63.9)
        (256, 128, 1, 1, 1, 56, 56): (64, 64, 64, 4, 3, True, True),     # resnet50 l2 first conv1 xcl 107.0 us (115.9)
        (256, 256, 3, 3, 2, 14, 14): (128, 128, 64, 8, 3, True, True),   # resnet50 l3 first conv2 xcl 78.4 us (90.2)
        (256, 512, 3, 3, 2, 7, 7): (64, 64, 32, 4, 3, True, False),      # l4_3x3s2 0.110 (0.117)
        (256, 512, 1, 1, 2, 7, 7): (64, 64, 32, 8, 3, False, False),     # l4_1x1s2 g32 29.4 us (BK 64, 4 warps: 31.7)
    },
}


def wgrad_cl_config(dtype: torch.dtype, tf32: bool, key=None):
    """(BO, BC, BK, warps, stages, g channels last, x channels last) of the per tap weight gradient
    for the layer key (C, O, KH, KW, stride, OH, OW): shapes and dtype only, never the batch."""
    kind = _kind(dtype, tf32)
    t = WGRAD_CL_LAYER.get(kind, {}).get(tuple(key)) if key is not None else None
    if t is None and key is not None and tile_rule_on():
        t = wgrad_rule(kind, tuple(key))
    return tuple(t) if t is not None else tuple(WGRAD_CL_TILES[kind]) + tuple(WGRAD_CL_LAYOUT[kind])


# Fewest input channels the channels last weight gradient takes. Its programs are per tap, with a
# channel tile of at least 16 (a tl.dot block), so a layer with fewer channels computes mostly
# masked lanes and reads the whole cotangent once per tap: resnet18's stem (C 3, 7 x 7) took
# 28.5 ms against the gather kernel's 1.5 ms (G14, batch 16; the training step 92.9 -> 119.3 ms,
# reports/regfixA). Below it the gather kernel runs; both sum every k of a chunk in the same order,
# so the bits are the same (tests/test_conv_bwd_native.py, every resnet18 layer at batch 4 and 16).
WGRAD_CL_MIN_C = 16


# Layers whose gather weight gradient (_wgrad_kernel, fewer than WGRAD_CL_MIN_C input channels) reads
# the cotangent in place instead of a channels last copy: dtype class -> {layer key}. Speed only (the
# same k in the same order). Entries: L40S at 2520 MHz, batch 16, timed like scripts/bench_conv_bwd.py
# (2026-12-05): float32 and bfloat16 keep the copy (in place: 1.01 against 0.59 ms float32).
WGRAD_GATHER_G_IN_PLACE: dict = {
    "tf32": {(3, 64, 7, 7, 2, 112, 112)},      # resnet18's stem: 0.277 ms against 0.377 with the copy (16 x 64 x 16)
}


# Layers whose few channel weight gradient runs _wgrad_gt_kernel (the cotangent as A, read in place;
# x gathered as B) on (BO, BM, BK, warps, stages): dtype class -> {layer key: tiles}. Speed only: a plan
# takes an entry only where its blocks are the gather kernel's (one image per chunk or BK dividing OH OW),
# so the bits are _wgrad_kernel's (tests/test_conv_bwd_native.py). Entries: resnet18's stem, L40S r2
# (2026-12-05, 2520 MHz, batch 16, GPU time per launch): bfloat16 101 us and TF32 159 us against the
# gather kernel's 277 and 247 (with its copy of g for bfloat16); float32 IEEE keeps the gather kernel
# (858 us turned around against 458).
WGRAD_GATHER_T: dict = {
    "b16": {(3, 64, 7, 7, 2, 112, 112): (64, 16, 64, 4, 3)},
    "tf32": {(3, 64, 7, 7, 2, 112, 112): (64, 32, 32, 8, 3)},
}


def wgrad_gather_t_config(dtype: torch.dtype, tf32: bool, key):
    """(BO, BM, BK, warps, stages) of _wgrad_gt_kernel for the layer key, or None: shapes and dtype only."""
    t = WGRAD_GATHER_T.get(_kind(dtype, tf32), {}).get(tuple(key)) if key is not None else None
    return tuple(t) if t is not None else None


def wgrad_gather_g_in_place(dtype: torch.dtype, tf32: bool, key) -> bool:
    """True when the gather kernel reads g in place for this layer key: shapes and dtype only."""
    return tuple(key) in WGRAD_GATHER_G_IN_PLACE.get(_kind(dtype, tf32), ())


# Layers whose per tap weight gradient blocks k per image (_wgrad_cl_kernel's IMG): dtype class -> {layer
# key}. Each block starts at an image's first pixel (the last block of an image is masked), so a block
# never spans two images and an NCHW cotangent is read in place with loads contiguous along k. The
# chunks, their images and the increasing order of k are those of wgrad_split; a 16 bit or TF32 dot
# rounds per block, so the table, like WG_FIXED_CHUNK, is part of the bits rule of the layer and the dtype
# (keyed by shapes and dtype only; every per tap config gives the same bits on either rule).
# Entries: L40S r2 sweeps (2026-12-05, batch 16, per call timing like scripts/bench_conv_bwd.py, 2520 MHz)
# of the 3 x 3 and 1 x 1 layers over tiles, stages, layouts and m, where image blocks were the fastest by 4% or
# more (a 1 x 1 stride 2 layer's in place NCHW cotangent loads vectorize along k: float32 l2_1x1s2 0.075 -> 0.059).
WG_IMAGE_BLOCKS: dict = {
    "tf32": {(64, 64, 3, 3, 1, 56, 56), (64, 128, 3, 3, 2, 28, 28), (128, 128, 3, 3, 1, 28, 28),
             (256, 512, 1, 1, 2, 7, 7)},
    "b16": {(64, 64, 3, 3, 1, 56, 56), (128, 128, 3, 3, 1, 28, 28)},
    "f32": {(128, 128, 3, 3, 1, 28, 28), (64, 128, 1, 1, 2, 28, 28), (256, 512, 1, 1, 2, 7, 7)},
}


def wgrad_image_blocks(dtype: torch.dtype, tf32: bool, key) -> bool:
    """True when the per tap kernel blocks k per image for this layer key: shapes and dtype only."""
    return key is not None and tuple(key) in WG_IMAGE_BLOCKS.get(_kind(dtype, tf32), ())


# Layers whose per tap weight gradient runs one program per tile over all the chunks of wgrad_split
# (_wgrad_cl_kernel's SER), on its own config: dtype class -> {layer key: (BO, BC, BK, warps, stages,
# cotangent channels last, input channels last)}. Speed only: the chunks, their order and the left to
# right float32 adds of the partials are the split's, so every entry gives the bits of the two launch
# path (tests/test_conv_bwd_serial.py); it drops the float32 partials and their ordered sum where the
# tiles alone fill the GPU. TRUESTAR_WGRAD_SERIAL=0 keeps the split.
# Entries: L40S at 1500 MHz, batch 32 (resnet18's AMP step), GPU time of a CUDA graph of 20 calls
# (2026-12-06), the fastest of 84 serial configs (7 tiles x 2 BK x 2 stages x 3 layouts), each bitwise
# equal to the split first; every other resnet18 layer (S 8 to 32, and float32 at batch 16) measured
# slower serial than split (r9 wgsum sweep: l3_3x3 85 -> 135 us, float32 l4_1x1s2 31 -> 53).
WG_SERIAL: dict = {
    "f32": {},
    "tf32": {},
    "b16": {
        (256, 512, 1, 1, 2, 7, 7): (32, 32, 64, 4, 3, True, True),    # l4_1x1s2 24.3 us against the split's 29.4 (S 4)
    },
}


def wgrad_serial_config(dtype: torch.dtype, tf32: bool, key):
    """WG_SERIAL's config for the layer key, or None (also when TRUESTAR_WGRAD_SERIAL=0)."""
    if key is None or os.environ.get("TRUESTAR_WGRAD_SERIAL", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    t = WG_SERIAL.get(_kind(dtype, tf32), {}).get(tuple(key))
    return tuple(t) if t is not None else None


def wgrad_cl_on() -> bool:
    """False when ``TRUESTAR_WGRAD_CL`` is 0, off, false or no; True otherwise (the default)."""
    return os.environ.get("TRUESTAR_WGRAD_CL", "1").strip().lower() not in ("0", "off", "false", "no")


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


def wgrad_images(dtype: torch.dtype, tf32: bool, key) -> int:
    """Images per weight gradient chunk (the sample split) for the layer key (C, O, KH, KW, stride,
    OH, OW): WG_FIXED_CHUNK's measured entry, else the fewest whole images that give a chunk of at
    least WG_IMAGE_TERMS terms, times ceil(tiles / WG_TARGET_PROGRAMS) for a layer whose one image
    problem already fills WG_TARGET_PROGRAMS tiles of the class plan tile (_TILES), so a wide
    output does not hold a partial per few images. The key has no batch: m is a function of one
    image's shapes and the dtype only (tests/test_conv_bwd_native.py checks every N gives one m)."""
    kind = _kind(dtype, tf32)
    key = tuple(int(v) for v in key)
    m = WG_FIXED_CHUNK.get(kind, {}).get(key)
    if m:
        return int(m)
    C, O, KH, KW, _, OH, OW = key
    BM, BN = _TILES[kind][:2]
    tiles = _cdiv(C * KH * KW, BM) * _cdiv(O, BN)
    terms = WG_IMAGE_TERMS * max(1, _cdiv(tiles, WG_TARGET_PROGRAMS))
    return max(1, _cdiv(terms, max(1, OH * OW)))


def wgrad_split(dtype: torch.dtype, tf32: bool, CKK: int, O: int, K: int, key=None) -> Tuple[int, int]:
    """The weight gradient's (splits S, chunk length).

    With the layer ``key`` (C, O, KH, KW, stride, OH, OW), which both callers pass: the sample
    split, chunks of m = wgrad_images(...) whole images (m OH OW terms) each, so S = ceil(N / m)
    grows with the batch (a large batch runs wide) and every chunk's partial is the same sum
    whatever the batch around it. The chunk length depends on the key and dtype only; only S
    depends on K = N OH OW.

    Without a key: wgrad_plan over the dtype class's plan tile (_TILES), never over the tile a
    launch uses. Either way the partial sums, their boundaries and their order are a function of
    the shapes and the dtype alone, so a tile from the table (or a later retune) changes the speed
    and never the bits."""
    if key is not None:
        chunk = wgrad_images(dtype, tf32, key) * max(1, int(key[5]) * int(key[6]))
        return max(1, _cdiv(K, chunk)), chunk
    BM, BN, BK = _TILES[_kind(dtype, tf32)][:3]
    return wgrad_plan(CKK, O, K, BM, BN, BK)


def wgrad_pass_chunks(S: int, E: int) -> int:
    """Chunks per pass when S partials of E float32 values would pass WG_PART_BYTES: each pass
    adds its partials onto the running float32 sum in chunk order, the adds of one left to right
    sum, so the pass size changes the memory and never the bits."""
    return max(1, min(S, WG_PART_BYTES // max(1, 4 * E)))


# Weight gradient layers whose chunk of m whole images is measured, not derived (wgrad_images): dtype
# class -> {layer key: m}. Entries only where a measured sweep showed it faster than the plan split.
# "L40S r2" entries: the sweep of m in {1, 2, 4, the derived m} (8 and 16 for 7 x 7 outputs) jointly with
# the per tap configs and WG_IMAGE_BLOCKS (2026-12-05, batch 16, 2520 MHz). Like every entry, m is a
# function of the layer key and the dtype only, so the result stays the left to right sum of the
# results of consecutive groups of m images for every batch.
WG_FIXED_CHUNK = {
    # G14 (RTX 5060, sm_120) small sweep 2026-11-29, batch 16: fixed chunks of 1, 2, 4, 8 images on the table tile, entries only
    # where the best beat the default by 3% or more (scripts/bench_conv_bwd.py --sweep --small)
    "f32": {
        (64, 128, 1, 1, 2, 28, 28): 1,   # l2_1x1s2, L40S 2026-12-05 (WGRAD_CL_LAYER sweep): 0.081 ms against 0.158 at m 3 on the same config
        (128, 256, 1, 1, 2, 14, 14): 1,   # l3_1x1s2, L40S 2026-12-05: 0.063 ms against 0.277 at m 11
        (64, 128, 3, 3, 2, 28, 28): 1,   # l2_3x3s2, 1.12x over the plan split
        (128, 256, 3, 3, 2, 14, 14): 1,   # l3_3x3s2, L40S r2: 0.109 ms against 0.126 at m 8 (was 8, G14)
        (128, 128, 3, 3, 1, 28, 28): 1,   # l2_3x3, L40S r2: 0.160 ms (image blocks) against 0.171 at m 3
        (256, 512, 3, 3, 2, 7, 7): 4,     # l4_3x3s2, L40S r2: 0.113 ms against 0.121 at m 84
        (256, 256, 3, 3, 1, 14, 14): 4,   # l3_3x3, 1.03x over the plan split
        (256, 512, 1, 1, 2, 7, 7): 1,   # l4_1x1s2, L40S r2: 0.054 ms (image blocks) against 0.065 at m 8 (was 8, G14)
    },
    "tf32": {
        (64, 128, 1, 1, 2, 28, 28): 1,   # l2_1x1s2, L40S 2026-12-05 (WGRAD_CL_LAYER sweep): 0.058 ms against 0.086 at m 3 on the same config
        (128, 256, 3, 3, 2, 14, 14): 2,   # l3_3x3s2, L40S r2 2026-12-05: 0.072 ms against 0.091 at m 8 (was 8, G14)
        (128, 256, 1, 1, 2, 14, 14): 2,   # l3_1x1s2, 1.09x over the plan split
        (64, 128, 3, 3, 2, 28, 28): 1,    # l2_3x3s2, L40S r2: 0.072 ms (image blocks) against 0.094 at m 3
        (256, 256, 3, 3, 1, 14, 14): 2,   # l3_3x3, L40S r2: 0.112 ms against 0.129 at m 11
        (256, 512, 3, 3, 2, 7, 7): 8,     # l4_3x3s2, L40S r2: 0.074 ms against 0.081 at m 84
    },
    "b16": {
        (64, 128, 1, 1, 2, 28, 28): 1,   # l2_1x1s2, 1.03x over the plan split
        (128, 256, 3, 3, 2, 14, 14): 4,   # l3_3x3s2, 1.08x over the plan split
        (128, 256, 1, 1, 2, 14, 14): 1,   # l3_1x1s2, 1.06x over the plan split
        (256, 256, 3, 3, 1, 14, 14): 4,   # l3_3x3, L40S r2: 0.066 ms (class per tap config) against 0.073 at m 11
        (256, 512, 1, 1, 2, 7, 7): 8,   # l4_1x1s2, 1.05x over the plan split
    },
}


# =========================================================================== kernels

if triton is not None:

    @triton.jit
    def _wgrad_kernel(X, GT, Pt, C, H, W, O, OW, P, KTOT, CHUNK, S0, KW, KKW, CKK,
                      sxn, sxc, sxh, sxw, sh, sw, ph, pw, dh, dw, sgn, sgo, sgh, sgw,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                      BIG: tl.constexpr, RL: tl.constexpr = 0):
        """acc[(c, u, v), o] over k = n P + p in chunk S0 + s (partial slot s): x read in place
        (A, gathered), the cotangent GT through its strides (B: the channels last copy, contiguous
        along o, or g in place where wgrad_gather_g_in_place says so)."""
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
        k0 = (S0 + s) * CHUNK
        k1 = tl.minimum(k0 + CHUNK, KTOT)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(k0, k1, BK):
            kk = kb + tl.arange(0, BK)
            mk = kk < k1
            nimg = kk // P
            if BIG:
                nimg = nimg.to(tl.int64)
            p = kk % P
            i = p // OW
            j = p % OW
            # RL (rows_last bits: 1 A, 2 B): that tile loaded turned around and turned back (the same elements)
            if RL & 1:
                hi = i[:, None] * sh + hoff[None, :]
                wi = j[:, None] * sw + woff[None, :]
                am = mm[None, :] & mk[:, None] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                a = tl.trans(tl.load(X + xm[None, :] + (nimg * sxn + i * (sh * sxh) + j * (sw * sxw))[:, None],
                                     mask=am, other=0.0))
            else:
                hi = i[None, :] * sh + hoff[:, None]
                wi = j[None, :] * sw + woff[:, None]
                am = mm[:, None] & mk[None, :] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                a = tl.load(X + xm[:, None] + (nimg * sxn + i * (sh * sxh) + j * (sw * sxw))[None, :],
                            mask=am, other=0.0)
            if RL & 2:
                b = tl.trans(tl.load(GT + (nimg * sgn + i * sgh + j * sgw)[None, :] + rn[:, None] * sgo,
                                     mask=mk[None, :] & mn[:, None], other=0.0))
            else:
                b = tl.load(GT + (nimg * sgn + i * sgh + j * sgw)[:, None] + rn[None, :] * sgo,
                            mask=mk[:, None] & mn[None, :], other=0.0)
            acc += tl.dot(a, b, input_precision=PREC)
        out = Pt + s * (O * CKK) + rn[None, :] * CKK + rm[:, None]
        tl.store(out, acc.to(Pt.dtype.element_ty), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _wgrad_cl_chunk(X, G, C, H, W, O, OW, P, KTOT, CHUNK, q0, hoff, woff, ro, rc, mo, mc,
                        sh, sw, sxn, sxc, sxh, sxw, sgn, sgo, sgh, sgw,
                        BO: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                        BIG: tl.constexpr, IMG: tl.constexpr, FLAT_G: tl.constexpr, RL: tl.constexpr):
        """The float32 sum of chunk q0 of _wgrad_cl_kernel's tile (o rows ro, c columns rc, one tap)."""
        acc = tl.zeros((BO, BC), dtype=tl.float32)
        if IMG:
            n0 = q0 * CHUNK
            PB = tl.cdiv(P, BK)
            for kb in range(0, (tl.minimum(n0 + CHUNK, KTOT) - n0) * PB):
                q = kb // PB
                nimg = n0 + q
                if BIG:
                    nimg = nimg.to(tl.int64)
                p = (kb - q * PB) * BK + tl.arange(0, BK)
                mk = p < P
                i = p // OW
                j = p - i * OW
                hi = i * sh + hoff
                wi = j * sw + woff
                ok = mk & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                if FLAT_G:
                    grow = nimg * sgn + p
                else:
                    grow = nimg * sgn + i * sgh + j * sgw
                xrow = nimg * sxn + hi * sxh + wi * sxw
                # RL (rows_last bits: 1 A, 2 B): that tile loaded turned around and turned back (the same
                # elements); written here, not in a helper: a called jit function's inlining debug info
                # changed ptxas's register allocation of this kernel (167 registers against 128 and a
                # spill, 12% slower on float32 1 x 1 stride 2 layers with RL 0)
                if RL & 1:
                    a = tl.trans(tl.load(G + grow[:, None] + ro[None, :] * sgo, mask=mo[None, :] & mk[:, None], other=0.0))
                else:
                    a = tl.load(G + grow[None, :] + ro[:, None] * sgo, mask=mo[:, None] & mk[None, :], other=0.0)
                if RL & 2:
                    b = tl.trans(tl.load(X + xrow[None, :] + rc[:, None] * sxc, mask=ok[None, :] & mc[:, None], other=0.0))
                else:
                    b = tl.load(X + xrow[:, None] + rc[None, :] * sxc, mask=ok[:, None] & mc[None, :], other=0.0)
                acc += tl.dot(a, b, input_precision=PREC)
        else:
            k0 = q0 * CHUNK
            k1 = tl.minimum(k0 + CHUNK, KTOT)
            for kb in range(k0, k1, BK):
                kk = kb + tl.arange(0, BK)
                mk = kk < k1
                nimg = kk // P
                p = kk % P
                i = p // OW
                j = p % OW
                hi = i * sh + hoff
                wi = j * sw + woff
                ok = mk & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                if BIG:
                    nimg = nimg.to(tl.int64)
                grow = nimg * sgn + i * sgh + j * sgw
                xrow = nimg * sxn + hi * sxh + wi * sxw
                if RL & 1:
                    a = tl.trans(tl.load(G + grow[:, None] + ro[None, :] * sgo, mask=mo[None, :] & mk[:, None], other=0.0))
                else:
                    a = tl.load(G + grow[None, :] + ro[:, None] * sgo, mask=mo[:, None] & mk[None, :], other=0.0)
                if RL & 2:
                    b = tl.trans(tl.load(X + xrow[None, :] + rc[:, None] * sxc, mask=ok[None, :] & mc[:, None], other=0.0))
                else:
                    b = tl.load(X + xrow[:, None] + rc[None, :] * sxc, mask=ok[:, None] & mc[None, :], other=0.0)
                acc += tl.dot(a, b, input_precision=PREC)
        return acc

    @triton.jit
    def _wgrad_cl_kernel(X, G, Pt, C, H, W, O, OW, P, KTOT, CHUNK, S0, KW, KKW, CKK,
                         sh, sw, ph, pw, dh, dw, sxn, sxc, sxh, sxw, sgn, sgo, sgh, sgw, NSER,
                         BO: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                         BIG: tl.constexpr, IMG: tl.constexpr = False, FLAT_G: tl.constexpr = False,
                         SER: tl.constexpr = False, RL: tl.constexpr = 0):
        """One tap (u, v) of the weight gradient as a plain product: acc[o, c] over k = n P + p in
        chunk S0 + s (partial slot s) of g[n, o, p] * x[n, c, h, w] with (h, w) the pixel tap (u, v)
        of output pixel p reads. Both operands are read in place through their strides (NCHW, or
        the channels last copies a plan makes where they measured faster: B contiguous along c);
        the pixel index is decoded once per k, not once per (row, k) as in _wgrad_kernel.

        IMG (wgrad_image_blocks): the k blocks start at every image's first pixel (KTOT is then N
        and CHUNK the images per chunk, the last block of an image masked), so a block never spans
        two images; FLAT_G: g is NCHW with contiguous pixels, its address n sgn + p contiguous
        along k (the loads vectorize, A contiguous along K). Same k, same increasing order; only
        the blocks the dot groups differ (the bits of a 16 bit or TF32 dot follow its blocks).

        SER (wgrad_serial): one program sums the NSER chunks of its tile one after the other, each
        chunk's float32 sum from zero as its own program would, and adds them left to right from the
        chunk 0's (the adds of _ordered_sum and _ordered_sum_taps), then stores in Pt's dtype as one
        partial: the bits of the split, no float32 partials and no sum over them."""
        pid = tl.program_id(0)
        t = tl.program_id(1)
        s = tl.program_id(2)
        tc = tl.cdiv(C, BC)
        po = pid // tc
        pc = pid % tc
        ro = po * BO + tl.arange(0, BO)
        rc = pc * BC + tl.arange(0, BC)
        mo = ro < O
        mc = rc < C
        hoff = (t // KW) * dh - ph
        woff = (t % KW) * dw - pw
        if SER:
            acc = _wgrad_cl_chunk(X, G, C, H, W, O, OW, P, KTOT, CHUNK, S0, hoff, woff, ro, rc, mo, mc,
                                  sh, sw, sxn, sxc, sxh, sxw, sgn, sgo, sgh, sgw, BO, BC, BK, PREC, BIG, IMG, FLAT_G, RL)
            for q in range(1, NSER):
                acc += _wgrad_cl_chunk(X, G, C, H, W, O, OW, P, KTOT, CHUNK, S0 + q, hoff, woff, ro, rc, mo, mc,
                                       sh, sw, sxn, sxc, sxh, sxw, sgn, sgo, sgh, sgw, BO, BC, BK, PREC, BIG, IMG,
                                       FLAT_G, RL)
        else:
            acc = _wgrad_cl_chunk(X, G, C, H, W, O, OW, P, KTOT, CHUNK, S0 + s, hoff, woff, ro, rc, mo, mc,
                                  sh, sw, sxn, sxc, sxh, sxw, sgn, sgo, sgh, sgw, BO, BC, BK, PREC, BIG, IMG, FLAT_G, RL)
        # tap major [KKW, O, C] (contiguous along c): the [O, C, KH, KW] order would scatter the
        # stores KKW apart (bfloat16 l4_3x3: 78 us against 31, the stores serialize the program's end)
        out = Pt + s * (O * CKK) + t * (O * C) + ro[:, None] * C + rc[None, :]
        tl.store(out, acc.to(Pt.dtype.element_ty), mask=mo[:, None] & mc[None, :])

    @triton.jit
    def _wgrad_gt_kernel(X, G, Pt, C, H, W, O, OW, P, NTOT, MIMG, S0, KW, KKW, CKK,
                         sxn, sxc, sxh, sxw, sh, sw, ph, pw, dh, dw, sgn, sgo, sgh, sgw,
                         BO: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr,
                         BIG: tl.constexpr, FLAT_G: tl.constexpr, RL: tl.constexpr = 0):
        """The gather weight gradient turned around: acc[o, (c, u, v)] over the k = n P + p of chunk
        S0 + s (MIMG whole images, partial slot s) with the cotangent as A, read in place (FLAT_G:
        NCHW with contiguous pixels, so its loads are contiguous along k) and x gathered as B. The
        k blocks start at each image's first pixel; a plan runs it only where those are the gather
        kernel's blocks (one image per chunk, or BK dividing OH OW), so the products and their order
        are _wgrad_kernel's: the same bits. Partials [O, C KH KW] as _wgrad_kernel's."""
        pid = tl.program_id(0)
        s = tl.program_id(1)
        tm = tl.cdiv(CKK, BM)
        po = pid // tm
        pm = pid % tm
        ro = po * BO + tl.arange(0, BO)
        rm = pm * BM + tl.arange(0, BM)          # (c, u, v)
        mo = ro < O
        mm = rm < CKK
        c = rm // KKW
        uv = rm % KKW
        hoff = (uv // KW) * dh - ph
        woff = (uv % KW) * dw - pw
        xm = c * sxc + hoff * sxh + woff * sxw
        n0 = (S0 + s) * MIMG
        PB = tl.cdiv(P, BK)
        acc = tl.zeros((BO, BM), dtype=tl.float32)
        for kb in range(0, (tl.minimum(n0 + MIMG, NTOT) - n0) * PB):
            q = kb // PB
            nimg = n0 + q
            if BIG:
                nimg = nimg.to(tl.int64)
            p = (kb - q * PB) * BK + tl.arange(0, BK)
            mk = p < P
            i = p // OW
            j = p - i * OW
            # RL (rows_last bits: 1 A, 2 B): that tile loaded turned around and turned back (the same
            # elements). RL 0 keeps the statement order of the kernel before RL (the same schedule).
            if RL & 2:
                hi = i[None, :] * sh + hoff[:, None]
                wi = j[None, :] * sw + woff[:, None]
                bm = mk[None, :] & mm[:, None] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            else:
                hi = i[:, None] * sh + hoff[None, :]
                wi = j[:, None] * sw + woff[None, :]
                bm = mk[:, None] & mm[None, :] & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
            if FLAT_G:
                gk = p
            else:
                gk = i * sgh + j * sgw
            if RL & 1:
                a = tl.trans(tl.load(G + nimg * sgn + ro[None, :] * sgo + gk[:, None], mask=mo[None, :] & mk[:, None],
                                     other=0.0))
            else:
                a = tl.load(G + nimg * sgn + ro[:, None] * sgo + gk[None, :], mask=mo[:, None] & mk[None, :], other=0.0)
            if RL & 2:
                b = tl.trans(tl.load(X + nimg * sxn + xm[:, None] + (i * (sh * sxh) + j * (sw * sxw))[None, :],
                                     mask=bm, other=0.0))
            else:
                b = tl.load(X + nimg * sxn + xm[None, :] + (i * (sh * sxh) + j * (sw * sxw))[:, None], mask=bm, other=0.0)
            acc += tl.dot(a, b, input_precision=PREC)
        out = Pt + s * (O * CKK) + ro[:, None] * CKK + rm[None, :]
        tl.store(out, acc.to(Pt.dtype.element_ty), mask=mo[:, None] & mm[None, :])

    @triton.jit
    def _pcopy_part(S, D, q, D1, D2, D3, s0, s1, s2, s3, NR, BR: tl.constexpr, BC: tl.constexpr,
                    BIG: tl.constexpr):
        """Rows q of D[r, c] = S[d0, d1, d2, c] (D contiguous [D0 D1 D2, D3], S through strides)."""
        ncb = tl.cdiv(D3, BC)
        r = (q // ncb) * BR + tl.arange(0, BR)
        c = (q % ncb) * BC + tl.arange(0, BC)
        if BIG:
            r = r.to(tl.int64)
        d2 = r % D2
        t = r // D2
        d1 = t % D1
        d0 = t // D1
        m = (r < NR)[:, None] & (c < D3)[None, :]
        v = tl.load(S + (d0 * s0 + d1 * s1 + d2 * s2)[:, None] + c[None, :] * s3, mask=m)
        tl.store(D + r[:, None] * D3 + c[None, :], v, mask=m)

    @triton.jit
    def _permute_copy(S1, D1p, a1, a2, a3, as0, as1, as2, as3, NR1, NP1,
                      S2, D2p, b1, b2, b3, bs0, bs1, bs2, bs3, NR2,
                      BR1: tl.constexpr, BC1: tl.constexpr, BR2: tl.constexpr, BC2: tl.constexpr,
                      TWO: tl.constexpr, BIG: tl.constexpr):
        """One launch for the operand layout copies of a call (one or two): programs below NP1 copy
        the first, the rest the second. A copy moves the values only (same dtype): no bits change."""
        pid = tl.program_id(0)
        if pid < NP1:
            _pcopy_part(S1, D1p, pid, a1, a2, a3, as0, as1, as2, as3, NR1, BR1, BC1, BIG)
        elif TWO:
            _pcopy_part(S2, D2p, pid - NP1, b1, b2, b3, bs0, bs1, bs2, bs3, NR2, BR2, BC2, BIG)

    @triton.jit
    def _ordered_sum_taps(Pt, ACC, OUT, O, C, KKW, S, BO: tl.constexpr, BC: tl.constexpr, KKP: tl.constexpr,
                          FIRST: tl.constexpr):
        """The last pass of the left to right sum of the per tap kernel's tap major partials
        Pt[k, t, o, c]: FIRST starts from Pt[0], else from the running float32 sum ACC (tap major);
        adds Pt[k] for k in order, the adds of _ordered_sum, and stores OUT[o, c, t] in OUT's dtype
        (the [O, C, KH, KW] weight gradient), the tile turned in registers so both sides coalesce."""
        pid = tl.program_id(0)
        tcn = tl.cdiv(C, BC)
        po = pid // tcn
        pc = pid % tcn
        t = tl.arange(0, KKP)[:, None, None]
        o = (po * BO + tl.arange(0, BO))[None, :, None]
        c = (pc * BC + tl.arange(0, BC))[None, None, :]
        m = (t < KKW) & (o < O) & (c < C)
        E = O * C * KKW
        idx = t * (O * C) + o * C + c
        if FIRST:
            acc = tl.load(Pt + idx, mask=m, other=0.0).to(tl.float32)
            k0 = 1
        else:
            acc = tl.load(ACC + idx, mask=m, other=0.0)
            k0 = 0
        for k in range(k0, S):
            acc += tl.load(Pt + k * E + idx, mask=m, other=0.0)
        acc = tl.permute(acc, (1, 2, 0))
        t2 = tl.arange(0, KKP)[None, None, :]
        o2 = (po * BO + tl.arange(0, BO))[:, None, None]
        c2 = (pc * BC + tl.arange(0, BC))[None, :, None]
        m2 = (t2 < KKW) & (o2 < O) & (c2 < C)
        tl.store(OUT + o2 * (C * KKW) + c2 * KKW + t2, acc.to(OUT.dtype.element_ty), mask=m2)

    @triton.jit
    def _ordered_sum(Pt, ACC, OUT, E, S, BE: tl.constexpr, FIRST: tl.constexpr, LAST: tl.constexpr):
        """One pass of the left to right sum of the partials: FIRST starts from Pt[0, e], else from
        the running float32 sum ACC[e]; then adds Pt[k, e] for k in order. LAST stores the sum in
        OUT's dtype, else in ACC. Passes over consecutive partials make the adds of one pass
        OUT[e] = Pt[0, e] + Pt[1, e] + ... + Pt[S - 1, e]: the same bits."""
        e = tl.program_id(0) * BE + tl.arange(0, BE)
        me = e < E
        if FIRST:
            acc = tl.load(Pt + e, mask=me, other=0.0)
            k0 = 1
        else:
            acc = tl.load(ACC + e, mask=me, other=0.0)
            k0 = 0
        for k in range(k0, S):
            acc += tl.load(Pt + k * E + e, mask=me, other=0.0)
        if LAST:
            tl.store(OUT + e, acc.to(OUT.dtype.element_ty), mask=me)
        else:
            tl.store(ACC + e, acc, mask=me)

    @triton.jit
    def _momentum_tail(acc, OUT, off, m, FLAG, M, W, LR, MO, WO, MU: tl.constexpr, EQ: tl.constexpr,
                       STORE_G: tl.constexpr):
        """The weight gradient's store, then the momentum update that reads it (the kernel the
        lowering placed right after this gradient, Lowering._wgrad_groups): the gradient rounded to
        OUT's dtype as stored and read back in float32, then the update's own operations in its
        order, m_new = flag test ? g : m * MU + g and w_new = w - m_new * lr, each rounded once
        (no contraction). The same bits as storing the gradient and running that kernel."""
        gq = acc.to(OUT.dtype.element_ty)
        if STORE_G:
            tl.store(OUT + off, gq, mask=m)
        gf = gq.to(tl.float32)
        f = tl.load(FLAG).to(tl.float32)
        if EQ:
            first = f == 0.0
        else:
            first = f != 0.0
        mv = tl.load(M + off, mask=m, other=0.0).to(tl.float32)
        mn = tl.where(first, gf, mv * MU + gf)
        wv = tl.load(W + off, mask=m, other=0.0).to(tl.float32)
        lr = tl.load(LR).to(tl.float32)
        wn = wv - mn * lr
        tl.store(MO + off, mn.to(MO.dtype.element_ty), mask=m)
        tl.store(WO + off, wn.to(WO.dtype.element_ty), mask=m)

    @triton.jit
    def _ordered_sum_tail(Pt, ACC, OUT, E, S, FLAG, M, W, LR, MO, WO, BE: tl.constexpr, FIRST: tl.constexpr,
                          LAST: tl.constexpr, MU: tl.constexpr, EQ: tl.constexpr, STORE_G: tl.constexpr):
        """_ordered_sum's last pass (the same adds), its store through _momentum_tail."""
        e = tl.program_id(0) * BE + tl.arange(0, BE)
        me = e < E
        if FIRST:
            acc = tl.load(Pt + e, mask=me, other=0.0)
            k0 = 1
        else:
            acc = tl.load(ACC + e, mask=me, other=0.0)
            k0 = 0
        for k in range(k0, S):
            acc += tl.load(Pt + k * E + e, mask=me, other=0.0)
        _momentum_tail(acc, OUT, e, me, FLAG, M, W, LR, MO, WO, MU, EQ, STORE_G)

    @triton.jit
    def _ordered_sum_taps_tail(Pt, ACC, OUT, O, C, KKW, S, FLAG, M, W, LR, MO, WO, BO: tl.constexpr,
                               BC: tl.constexpr, KKP: tl.constexpr, FIRST: tl.constexpr, MU: tl.constexpr,
                               EQ: tl.constexpr, STORE_G: tl.constexpr):
        """_ordered_sum_taps (the same adds, the same turn in registers), its store through
        _momentum_tail at the [O, C, KH, KW] offsets of the gradient (the moment and the weight
        have that contiguous layout too)."""
        pid = tl.program_id(0)
        tcn = tl.cdiv(C, BC)
        po = pid // tcn
        pc = pid % tcn
        t = tl.arange(0, KKP)[:, None, None]
        o = (po * BO + tl.arange(0, BO))[None, :, None]
        c = (pc * BC + tl.arange(0, BC))[None, None, :]
        m = (t < KKW) & (o < O) & (c < C)
        E = O * C * KKW
        idx = t * (O * C) + o * C + c
        if FIRST:
            acc = tl.load(Pt + idx, mask=m, other=0.0).to(tl.float32)
            k0 = 1
        else:
            acc = tl.load(ACC + idx, mask=m, other=0.0)
            k0 = 0
        for k in range(k0, S):
            acc += tl.load(Pt + k * E + idx, mask=m, other=0.0)
        acc = tl.permute(acc, (1, 2, 0))
        t2 = tl.arange(0, KKP)[None, None, :]
        o2 = (po * BO + tl.arange(0, BO))[:, None, None]
        c2 = (pc * BC + tl.arange(0, BC))[None, :, None]
        m2 = (t2 < KKW) & (o2 < O) & (c2 < C)
        _momentum_tail(acc, OUT, o2 * (C * KKW) + c2 * KKW + t2, m2, FLAG, M, W, LR, MO, WO, MU, EQ, STORE_G)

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
                          ACROSS: tl.constexpr, EVEN_O: tl.constexpr, RL: tl.constexpr = False):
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
        if RL:
            tl.store(DX + (n * sdn + xoff)[None, :] + rn[:, None] * sdc, tl.trans(acc).to(DX.dtype.element_ty),
                     mask=mm[None, :] & mn[:, None])
        else:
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


# =========================================================================== launches

# A call is planned once per signature (shapes, strides, dtypes, device, attributes and the module's
# switches) into a _Plan: the buffers it allocates, the copies it makes and its launches (_Run), each
# with its kernel, grid, constexprs and every int argument fixed. The plan is a function of that
# signature only, so a repeat call does exactly what the first one did. A launch's first run for an
# alignment of its pointers (Triton specializes on a pointer's 16 byte alignment, and every int is
# fixed by the plan) goes through Triton's JIT, which compiles or finds the binary; later runs call
# that binary's launcher directly with the same arguments (no argument binding or kernel cache lookup
# per launch: most of a small layer's host time). A Triton launch hook (a profiler) keeps Triton's
# own launch path. Tests: tests/test_conv_bwd_native.py, launch path section.
class _PlanTable(dict):
    """_PLANS: a dict whose clear() also drops _FAST, the call lookups that point at its plans (a
    process that sees more than _PLAN_MAX signatures starts over; tests clear it to rebuild)."""

    def clear(self) -> None:
        _FAST.clear()
        super().clear()


_PLANS: dict = _PlanTable()
_PLAN_MAX = 4096             # signatures kept; a process that sees more starts over
# A call's arguments as given (tensor geometry, the other arguments unnormalized, the module switches)
# -> its plan: one dict lookup instead of normalizing every argument and building _sig keys (measured per
# call, L40S 1500 MHz, the TF32 l3_3x3 input gradient: 110.6 us with the full key against 104.5 with a
# ready key). Filled only after the full path found or built the plan,
# so a hit is a call the full path has answered with that plan; an unhashable argument (a list) takes
# the full path every time.
_FAST: dict = {}
LATE_COPY_BYTES = 8 << 20     # a leading layout copy this large hides the output's allocation (_Plan._layout)
_RT: list = []               # [triton knobs.runtime, triton driver] once imported


def _rt():
    if not _RT:
        from triton import knobs
        from triton.runtime import driver
        _RT.extend((knobs.runtime, driver))
    return _RT


def _hooks_off(rt) -> bool:
    for h in (rt.launch_enter_hook, rt.launch_exit_hook):
        if h is not None and not (type(h).__name__ == "HookChain" and not getattr(h, "calls", True)):
            return False
    return True


class _Run:
    """One launch of a plan: ``fn[grid](*args, **meta)`` where a str in ``args`` names a buffer of
    the call (bound per call) and every other argument is fixed."""

    __slots__ = ("fn", "grid", "grid3", "args", "tslots", "meta", "tail", "bins")

    def __init__(self, fn, grid, args, meta):
        # every plan launch pins fp fusion off (tests/test_fp_fusion_lint.py), whatever its caller passed
        self.fn, self.grid, self.args, self.meta = fn, tuple(grid), tuple(args), dict(meta, enable_fp_fusion=False)
        self.grid3 = self.grid + (1,) * (3 - len(self.grid))
        self.tslots = tuple((i, a) for i, a in enumerate(self.args) if isinstance(a, str))
        names = getattr(fn, "arg_names", None)        # None: a stand in (the tests' launch counters)
        rest = list(names)[len(self.args):] if names is not None else None
        # the constexpr values in parameter order, passed after the arguments as Triton's launch does
        self.tail = tuple(self.meta[n] for n in rest) if rest is not None and all(n in self.meta for n in rest) else None
        self.bins = {}

    def __call__(self, bufs, ctx) -> None:
        """ctx = (device, stream, no launch hook): read once per planned call (_Plan.__call__)."""
        vals = list(self.args)
        al = []
        for i, nm in self.tslots:
            p = bufs[nm].data_ptr()
            vals[i] = p
            al.append(p & 15)
        al.append(ctx[0])
        al = tuple(al)
        k = self.bins.get(al)
        if k is not None and ctx[2]:
            g = self.grid3
            d = k[1]
            if d is not None:     # no scratch: the launcher's C launch itself, in the lean launch's form
                d[0](g[0], g[1], g[2], ctx[1], k[0].function, d[1], d[2], k[0].packed_metadata, None, None, None,
                     None, None, d[3], d[4], (*vals, *self.tail))
                return
            o = k[2]
            if o is not None:     # no scratch, a Triton before 3.7: its C launch takes the arguments spread
                try:
                    o[0](g[0], g[1], g[2], ctx[1], k[0].function, o[1], o[2], None, None, k[0].packed_metadata,
                         None, None, None, *vals, *self.tail)
                    return
                except TypeError:
                    # a C launch of another form refused the call before launching: Triton's own
                    # launcher for this binary from now on (the same kernel, the same bits)
                    k = self.bins[al] = (k[0], None, None)
            k[0].run(g[0], g[1], g[2], ctx[1], k[0].function, k[0].packed_metadata, None, None, None,
                     *vals, *self.tail)
            return
        for i, nm in self.tslots:
            v = bufs[nm]
            vals[i] = v.tensor() if isinstance(v, _Ptr) else v
        k = self.fn[self.grid](*vals, **self.meta)
        if self.tail is not None and k is not None and getattr(k, "function", None) is not None:
            # the C launch of a binary without scratch on a Triton whose launcher was read for it
            # (kernel/compiler._direct_launch, the lean launch's rule and call form: 3.7.1 to 3.9.0);
            # on another Triton the spread form this module took before, which the C launch of 3.7
            # and later refuses (every repeat launch then went through the launcher's call). Else
            # Triton's launcher. Each issues the same binary with the same arguments: the same bits.
            from ..kernel.compiler import _direct_launch
            d = _direct_launch(k)
            r = k.run
            old = None
            if (d is None and getattr(r, "launch", None) is not None and not getattr(r, "global_scratch_size", 1)
                    and not getattr(r, "profile_scratch_size", 1) and not getattr(r, "gsan_enabled", False)):
                old = (r.launch, r.launch_cooperative_grid, r.launch_pdl)
            self.bins[al] = (k, d, old)


class _Ptr:
    """A buffer of a call's workspace: what a launch needs of a tensor (data_ptr, dtype); tensor()
    makes the view (Triton's JIT path, the tests' stand ins)."""

    __slots__ = ("ws", "off", "shape", "dtype", "ptr")

    def __init__(self, ws, off, shape, dtype):
        self.ws, self.off, self.shape, self.dtype = ws, off, shape, dtype
        self.ptr = ws.data_ptr() + off

    def data_ptr(self) -> int:
        return self.ptr

    def tensor(self) -> torch.Tensor:
        n = 1
        for d in self.shape:
            n *= d
        return self.ws[self.off:self.off + n * self.dtype.itemsize].view(self.dtype).view(self.shape)


def _copy_args(src, dst, shape, strides):
    """_permute_copy's arguments for dst = the contiguous [D0, D1, D2, D3] whose (d0, d1, d2, d3)
    entry is src at the strides ``strides``: (src, dst, D1, D2, D3, s0, s1, s2, s3, rows)."""
    D0, D1, D2, D3 = (int(v) for v in shape)
    return (src, dst, D1, D2, D3, *(int(v) for v in strides), D0 * D1 * D2)


def _copy_tile(c):
    # few rows (a weight's taps): wide row tiles
    return (16, 256) if c[-1] <= 64 else (64, 64)


def _copy_run(copies, big) -> "_Run":
    """One _permute_copy launch for one or two copies (_copy_args tuples)."""
    two = len(copies) > 1
    second = copies[1] if two else copies[0]
    (BR1, BC1), (BR2, BC2) = _copy_tile(copies[0]), _copy_tile(second)
    np1 = _cdiv(copies[0][-1], BR1) * _cdiv(copies[0][4], BC1)
    np2 = _cdiv(second[-1], BR2) * _cdiv(second[4], BC2) if two else 0
    args = copies[0] + (np1,) + second
    return _Run(_permute_copy, (np1 + np2,), args,
                dict(BR1=BR1, BC1=BC1, BR2=BR2, BC2=BC2, TWO=two, BIG=big, num_warps=4, enable_fp_fusion=False))


class _Plan:
    """A planned call: output (shape, dtype), zero fill when the sum is empty, the copies made with
    torch (name, function of the operands; a dtype change), the buffers (name, shape, dtype: one
    workspace allocation per call, cut at 256 byte offsets) and the launches in order (the layout
    copies are a _permute_copy launch). The output is allocated first, or right before its first
    launch when a product kernel runs ahead of that (_layout)."""

    __slots__ = ("oshape", "odtype", "zero", "preps", "bufs", "runs", "marks", "layout", "tails")

    def __init__(self, oshape, odtype):
        self.oshape, self.odtype = tuple(oshape), odtype
        self.zero = False
        self.preps, self.bufs, self.runs = [], [], []
        self.marks = ()          # run indices after which ``events`` gets a mark
        self.layout = None
        self.tails = {}          # (MU, EQ, STORE_G): the last run with the momentum update (tail_run)

    def tail_run(self, mu: float, eq: bool, store_g: bool) -> Optional["_Run"]:
        """The last launch with the momentum update in its store (_momentum_tail), or None when the
        plan does not end in an ordered sum pass (an empty sum, one product kernel writing the
        gradient itself): then the caller runs the update as its own kernel."""
        key = (mu, eq, store_g)
        if key in self.tails:
            return self.tails[key]
        run = None
        last = self.runs[-1] if self.runs and not self.zero else None
        fn = getattr(last, "fn", None)
        to = _ordered_sum_tail if fn is _ordered_sum else _ordered_sum_taps_tail if fn is _ordered_sum_taps else None
        if to is not None and "out" in last.args and last.meta.get("LAST", True):
            meta = dict(last.meta, MU=float(mu), EQ=bool(eq), STORE_G=bool(store_g))
            run = _Run(to, last.grid, tuple(last.args) + ("flag", "m", "w", "lr", "mo", "wo"), meta)
        self.tails[key] = run
        return run

    def _layout(self):
        offs, n = [], 0
        for nm, shape, dt in self.bufs:
            shape = tuple(int(d) for d in shape)
            size = 1
            for d in shape:
                size *= d
            offs.append((nm, n, shape, dt))
            n += -(-size * dt.itemsize // 256) * 256
        # where the output is allocated: first of all, unless a product kernel (not a layout copy) runs
        # before the first launch that takes it (a weight gradient's partials, then its ordered sum):
        # then right before that launch, so the allocation overlaps the product kernel. Measured per
        # call (L40S, CUDA event per call): 5 to 10 us faster for a 3 x 3 weight gradient, and 1.5 to 2 us
        # slower where only a copy would hide it (an input gradient), which keeps the output first.
        # A copy into LATE_COPY_BYTES or more of the workspace does hide it: L40S at 1500 MHz, batch 16,
        # event per call, the input gradient of l4_3x3 (9.4 MiB weight and 1.6 MiB cotangent copies)
        # 250.8 -> 247.8 us float32 and 127.0 -> 123.9 TF32, l1_3x3 TF32 (12.8 MiB) 108.5 -> 104.4, while
        # copies of 5 to 7 MiB measured within 1 us either way.
        first = next((i for i, r in enumerate(self.runs) if "out" in r.args), 0)
        late = first if any(r.fn is not _permute_copy for r in self.runs[:first]) else -1
        if late < 0 and first > 0 and n >= LATE_COPY_BYTES:
            late = first
        self.layout = (tuple(offs), n, late)
        return self.layout

    def __call__(self, a, b, events=None, tail=None):
        """``tail``: (run, {flag, m, w, lr, mo, wo}) from tail_run: the last launch is that run, its
        buffers added ("out" for mo or wo: written over the gradient's own buffer)."""
        offs, n, late = self.layout or self._layout()
        out = None
        if late < 0:
            out = torch.empty(self.oshape, dtype=self.odtype, device=a.device)
            if self.zero:
                return out.zero_()
        bufs = {"a": a, "b": b, "out": out}
        if tail is not None:
            bufs.update(tail[1])
        _mark(events)
        for nm, f in self.preps:
            bufs[nm] = f(a, b)
        if n:
            ws = torch.empty(n, dtype=torch.uint8, device=a.device)
            for nm, off, shape, dt in offs:
                bufs[nm] = _Ptr(ws, off, shape, dt)
        _mark(events)
        rt, driver = _RT or _rt()
        drv = driver.active
        dev = drv.get_current_device()
        ctx = (dev, drv.get_current_stream(dev), _hooks_off(rt))
        last = len(self.runs) - 1
        for i, r in enumerate(self.runs):
            if i == late:
                out = bufs["out"] = torch.empty(self.oshape, dtype=self.odtype, device=a.device)
            if tail is not None and i == last:
                for k in ("mo", "wo"):
                    if isinstance(bufs[k], str):
                        bufs[k] = bufs[bufs[k]]
                r = tail[0]
            r(bufs, ctx)
        _mark(events)
        return out


def _planned(key, build):
    plan = _PLANS.get(key)
    if plan is None:
        plan = build()
        if len(_PLANS) >= _PLAN_MAX:
            _PLANS.clear()
        _PLANS[key] = plan
    return plan


def _sig(t: torch.Tensor):
    return (t.shape, t.stride(), t.dtype, t.device)


def _contig_big(shape) -> bool:
    n = 1
    for d in shape:
        n *= int(d)
    return n - 1 >= INT32_MAX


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


def _wg_switches():
    """The module values a weight gradient plan reads (tests patch them): part of its key."""
    # the kernels by id: a JITFunction's own hash recomputes its cache key, on every call
    return (wgrad_cl_on(), WGRAD_CL_MIN_C, WG_PART_BYTES, wgrad_split, wgrad_tiles, wgrad_cl_config, wgrad_gather_g_in_place, wgrad_image_blocks, wgrad_gather_t_config,
            wgrad_serial_config, os.environ.get("TRUESTAR_WGRAD_SERIAL", "1"), id(WG_SERIAL),
            id(_wgrad_cl_kernel), id(_wgrad_kernel), id(_wgrad_gt_kernel), id(_ordered_sum), id(_ordered_sum_taps), id(_permute_copy), tile_rule_on())


def conv_weight_grad(x: torch.Tensor, g: torch.Tensor, kernel_size, stride=1, padding=0, dilation=1,
                     tf32: bool = False, tiles=None, events=None, chunk_images: Optional[int] = None,
                     cl_tiles=None) -> torch.Tensor:
    """w_bar [O, C, KH, KW] (x's dtype) for x [N, C, H, W] and the cotangent g [N, O, OH, OW].
    ``tiles`` runs the gather kernel on these tiles (a 6th entry: g in place; a 7th True: the turned
    kernel _wgrad_gt_kernel on (BO, BM, BK, warps, stages)), ``cl_tiles`` the per tap kernel on this
    config (wgrad_cl_config's 7 tuple; an 8th entry sets the per image blocks), ``chunk_images`` fixes
    the chunk and ``events`` collects CUDA events: scripts/bench_conv_bwd.py and the tests only."""
    sw = _wg_switches()
    try:
        fk = ("wgrad", x.shape, x.stride(), x.dtype, x.device, g.shape, g.stride(), g.dtype,
              g.device, kernel_size, stride, padding, dilation, tf32, tiles, chunk_images,
              cl_tiles, sw)
        plan = _FAST.get(fk)
    except TypeError:        # an unhashable argument: the full path
        fk = plan = None
    if plan is not None:
        return plan(x, g, events)
    ks, st, pd, dl = _pair(kernel_size), _pair(stride), _pair(padding), _pair(dilation)
    args = (ks, st, pd, dl, bool(tf32), tuple(tiles) if tiles else None, chunk_images or None,
            tuple(cl_tiles) if cl_tiles else None)
    key = ("wgrad", _sig(x), _sig(g)) + args + sw
    plan = _planned(key, lambda: _wgrad_build(x, g, *args))
    _remember(fk, plan)
    return plan(x, g, events)


def _wgrad_planned(x: torch.Tensor, g: torch.Tensor, kernel_size, stride=1, padding=0, dilation=1,
               tf32: bool = False) -> "_Plan":
    """The plan conv_weight_grad runs for these operands (the default tiles and chunks)."""
    sw = _wg_switches()
    ks, st, pd, dl = _pair(kernel_size), _pair(stride), _pair(padding), _pair(dilation)
    args = (ks, st, pd, dl, bool(tf32), None, None, None)
    key = ("wgrad", _sig(x), _sig(g)) + args + sw
    return _planned(key, lambda: _wgrad_build(x, g, *args))


def conv_weight_grad_tail(x: torch.Tensor, g: torch.Tensor, kernel_size, stride, padding, dilation, tf32,
                          mu: float, eq: bool, flag, m, w, lr, mo, wo):
    """conv_weight_grad, then the momentum update m_new = (flag == 0 if eq else flag != 0) ? g :
    m * mu + g, w_new = w - m_new * lr on the gradient as stored, run in the gradient's last pass
    (_momentum_tail). ``mo`` / ``wo``: where m_new and w_new go (a tensor, possibly m or w itself,
    or "out" for the gradient's own buffer, which then holds that value and not the gradient).
    Returns the gradient buffer, or None when this plan has no last pass to carry the update
    (nothing launched: the caller runs the two apart)."""
    plan = _wgrad_planned(x, g, kernel_size, stride, padding, dilation, tf32)
    run = plan.tail_run(mu, eq, not (isinstance(mo, str) or isinstance(wo, str)))
    if run is None:
        return None
    return plan(x, g, None, (run, {"flag": flag, "m": m, "w": w, "lr": lr, "mo": mo, "wo": wo}))


def _remember(fk, plan) -> None:
    if fk is not None:
        if len(_FAST) >= _PLAN_MAX:
            _FAST.clear()
        _FAST[fk] = plan


def _wgrad_build(x, g, ks, st, pd, dl, tf32, tiles, chunk_images, cl_tiles) -> _Plan:
    N, C, H, W = x.shape
    _, O, OH, OW = g.shape
    KH, KW = ks
    (sh, sw), (ph, pw), (dh, dw) = st, pd, dl
    CKK, P = C * KH * KW, OH * OW
    plan = _Plan((O, C, KH, KW), x.dtype)
    if N * P == 0 or O * CKK == 0:
        plan.zero = True
        return plan
    lkey = (C, O, KH, KW, sh, OH, OW)
    BM, BN, BK, nw, ns = (tiles or wgrad_tiles(x.dtype, tf32, lkey))[:5]
    # the gather kernel's cotangent: in place (tiles' 6th entry, else the table) or channels last
    g_in = bool(tiles[5]) if tiles is not None and len(tiles) > 5 else wgrad_gather_g_in_place(x.dtype, tf32, lkey)
    if chunk_images:      # scripts/bench_conv_bwd.py sweeps only: fixed chunks of this many images
        chunk = chunk_images * P
        S = max(1, _cdiv(N * P, chunk))
    else:
        S, chunk = wgrad_split(x.dtype, tf32, CKK, O, N * P, (C, O, KH, KW, sh, OH, OW))
    E = O * CKK
    cl = tiles is None and (bool(cl_tiles) or (wgrad_cl_on() and C >= WGRAD_CL_MIN_C))
    # the per tap kernel's partials are tap major [KH KW, O, C]: _ordered_sum_taps's last pass turns
    # them to [O, C, KH, KW] (one tap: the same order, the plain path)
    taps = cl and KH * KW > 1
    # one chunk: its float32 sum, rounded once to x's dtype in the store, is the result (the bits of
    # the ordered sum of one partial, which loads it and rounds it the same way), one launch less;
    # tap major, the one partial is stored rounded to x's dtype and _ordered_sum_taps only reorders it
    # one program per tile sums all S chunks in order (wgrad_serial; cl_tiles' 9th entry in sweeps):
    # a plan of one partial in x's dtype, as S = 1, with the bits of the split
    ser = cl and S > 1 and (bool(cl_tiles[8]) if cl_tiles is not None and len(cl_tiles) > 8
                            else cl_tiles is None and wgrad_serial_config(x.dtype, tf32, lkey) is not None)
    NSER = 1
    if ser:
        NSER, S = S, 1
        if cl_tiles is None:
            cl_tiles = wgrad_serial_config(x.dtype, tf32, lkey)
    direct = S == 1 and not taps
    G = 1 if S == 1 else wgrad_pass_chunks(S, E)
    part = "out"
    if not direct:
        part = "part"
        plan.bufs.append(("part", (G, O, CKK), x.dtype if S == 1 else torch.float32))
    # the running sum between passes: out itself for a float32 result in [O, C, KH, KW] order, else
    # a float32 buffer (tap major for the per tap kernel)
    acc = "out"
    if S > G and (taps or x.dtype != torch.float32):
        acc = "acc"
        plan.bufs.append(("acc", (O, CKK), torch.float32))
    prec = _prec(x.dtype, tf32)
    # the gather kernel turned around (_wgrad_gt_kernel, g in place): tiles' 7th entry (bench sweeps:
    # tiles = (BO, BM, BK, warps, stages, _, True)) or the table; only where its per image blocks are
    # the gather kernel's blocks, so it moves no bit
    tcfg = None
    if not cl:
        if tiles is not None and len(tiles) > 6 and tiles[6]:
            tcfg = tuple(tiles[:5])
        elif tiles is None:
            tcfg = wgrad_gather_t_config(x.dtype, tf32, lkey)
        if tcfg is not None and not (chunk == P or P % tcfg[2] == 0):
            tcfg = None
    if cl:
        # per tap products (_wgrad_cl_kernel), operands in place or as the channels last copies the
        # layer's config asks for; same chunks and order of k either way
        BO, BC, BKC, nwc, nsc, gcl, xcl = (cl_tiles or wgrad_cl_config(x.dtype, tf32, (C, O, KH, KW, sh, OH, OW)))[:7]
        # k blocks from each image's first pixel (a bits rule per layer key, like the chunk's m)
        img = bool(cl_tiles[7]) if cl_tiles is not None and len(cl_tiles) > 7 else wgrad_image_blocks(x.dtype, tf32, lkey)
        # an operand already channels last is read in place either way (the same addresses)
        copies = []
        gsrc, gs = "b", tuple(g.stride())
        if g.dtype != x.dtype:
            gsrc = "gt"
            if gcl:
                plan.preps.append(("gt", lambda a, b: b.to(a.dtype).permute(0, 2, 3, 1).contiguous()))
                gs = (OH * OW * O, 1, OW * O, O)
            else:
                plan.preps.append(("gt", lambda a, b: b.to(a.dtype).contiguous()))
                gs = (O * OH * OW, OH * OW, OW, 1)
        elif gcl and not g.permute(0, 2, 3, 1).is_contiguous():     # [N, OH, OW, O]: A contiguous along o
            gsrc, gs = "gt", (OH * OW * O, 1, OW * O, O)
            plan.bufs.append(("gt", (N, OH, OW, O), x.dtype))
            copies.append(_copy_args("b", "gt", (N, OH, OW, O), (g.stride(0), g.stride(2), g.stride(3), g.stride(1))))
        xsrc, xs = "a", tuple(x.stride())
        if xcl and not x.permute(0, 2, 3, 1).is_contiguous():       # [N, H, W, C]: B contiguous along c
            xsrc, xs = "xc", (H * W * C, 1, W * C, C)
            plan.bufs.append(("xc", (N, H, W, C), x.dtype))
            copies.append(_copy_args("a", "xc", (N, H, W, C), (x.stride(0), x.stride(2), x.stride(3), x.stride(1))))
        big = any(sum((d - 1) * abs(v) for d, v in zip(shape, strides)) >= INT32_MAX
                  for shape, strides in ((x.shape, xs), (g.shape, gs), (x.shape, x.stride()), (g.shape, g.stride())))
        if copies:
            plan.runs.append(_copy_run(copies, big))
    elif g_in or tcfg is not None:
        # g read in place (the gather kernel's B contiguous along k, the turned kernel's A): no copy
        if g.dtype != x.dtype:
            plan.preps.append(("gt", lambda a, b: b.to(a.dtype).contiguous()))
            gs = (O * OH * OW, OH * OW, OW, 1)
        else:
            plan.preps.append(("gt", lambda a, b: b))
            gs = tuple(g.stride())
        big = _big(x) or sum((d - 1) * abs(v) for d, v in zip(g.shape, gs)) >= INT32_MAX
    else:
        # [N, OH, OW, O]: B contiguous along o
        gs = (OH * OW * O, 1, OW * O, O)
        big = _big(x) or _big(g) or _contig_big((N, OH, OW, O))
        if g.dtype != x.dtype:
            plan.preps.append(("gt", lambda a, b: b.to(a.dtype).permute(0, 2, 3, 1).contiguous()))
        elif g.permute(0, 2, 3, 1).is_contiguous():
            gs = tuple(g.stride())
            plan.preps.append(("gt", lambda a, b: b))
        else:
            plan.bufs.append(("gt", (N, OH, OW, O), x.dtype))
            plan.runs.append(_copy_run([_copy_args("b", "gt", (N, OH, OW, O),
                                                   (g.stride(0), g.stride(2), g.stride(3), g.stride(1)))], big))
    for s0 in range(0, S, G):
        n = min(G, S - s0)
        if cl:
            plan.runs.append(_Run(_wgrad_cl_kernel, (_cdiv(O, BO) * _cdiv(C, BC), KH * KW, n),
                                  (xsrc, gsrc, part, C, H, W, O, OW, P, N if img else N * P, chunk // P if img else chunk,
                                   s0, KW, KH * KW, CKK, sh, sw, ph, pw, dh, dw, *xs, *gs, NSER),
                                  dict(BO=BO, BC=BC, BK=BKC, PREC=prec, BIG=big, IMG=img, SER=ser,
                                       RL=_rl(gs[1] != 1 and not (img and gs[3] == 1 and gs[2] == OW), xs[1] != 1) if x.element_size() == 2 else 0,
                                       FLAT_G=img and gs[3] == 1 and gs[2] == OW, num_warps=nwc, num_stages=nsc,
                                       enable_fp_fusion=False)))
        elif tcfg is not None:
            BOt, BMt, BKt, nwt, nst = tcfg
            plan.runs.append(_Run(_wgrad_gt_kernel, (_cdiv(O, BOt) * _cdiv(CKK, BMt), n),
                                  ("a", "gt", part, C, H, W, O, OW, P, N, chunk // P, s0, KW, KH * KW, CKK,
                                   *x.stride(), sh, sw, ph, pw, dh, dw, *gs),
                                  dict(BO=BOt, BM=BMt, BK=BKt, PREC=prec, BIG=big, FLAT_G=gs[3] == 1 and gs[2] == OW,
                                       RL=_rl(gs[1] != 1 and not (gs[3] == 1 and gs[2] == OW), True) if x.element_size() == 4 else 0,
                                       num_warps=nwt, num_stages=nst, enable_fp_fusion=False)))
        else:
            plan.runs.append(_Run(_wgrad_kernel, (_cdiv(CKK, BM) * _cdiv(O, BN), n),
                                  ("a", "gt", part, C, H, W, O, OW, P, N * P, chunk, s0, KW, KH * KW, CKK,
                                   *x.stride(), sh, sw, ph, pw, dh, dw, *gs),
                                  dict(BM=BM, BN=BN, BK=BK, PREC=prec, BIG=big, RL=_rl(True, gs[1] != 1), num_warps=nw, num_stages=ns,
                                       enable_fp_fusion=False)))
        if direct:
            continue
        last = s0 + n == S
        if taps and last:
            KKP = triton.next_power_of_2(KH * KW)
            BCs = 32
            BOs = max(1, 4096 // (BCs * KKP))
            while BOs > 1 and _cdiv(O, BOs) * _cdiv(C, BCs) < 512:     # enough programs for a small layer
                BOs //= 2
            if s0 == 0 and n == 1 and O * _cdiv(C, 128) >= 512:
                # one partial, only turned: one o by 128 c per program (longer rows both ways; L40S,
                # bfloat16 512 x 512 x 3 x 3: 6.7 us against 10.9, float32 7.9 against 9.9)
                BOs, BCs = 1, 128
            plan.runs.append(_Run(_ordered_sum_taps, (_cdiv(O, BOs) * _cdiv(C, BCs),),
                                  ("part", acc, "out", O, C, KH * KW, n),
                                  dict(BO=BOs, BC=BCs, KKP=KKP, FIRST=s0 == 0, num_warps=4, enable_fp_fusion=False)))
        else:
            # at least 256 programs where a block of 128 allows: a small output's few programs each
            # read every partial (L40S, 32 float32 partials of 8192: 3.0 us at 128 against 6.4 at 1024)
            BE = 1024
            while BE > 128 and _cdiv(E, BE) < 256:
                BE //= 2
            plan.runs.append(_Run(_ordered_sum, (triton.cdiv(E, BE),), ("part", acc, "out", E, n),
                                  dict(BE=BE, FIRST=s0 == 0, LAST=last, num_warps=4,
                                       enable_fp_fusion=False)))
    return plan


def _dg_switches():
    """The module values an input gradient plan reads (tests patch them): part of its key."""
    return (DG_ACROSS_BELOW, id(_dgrad_kernel), id(_dgrad_pair_kernel), id(_dgrad_fwd_kernel), id(_dgrad_fwd_pair_kernel),
            id(_permute_copy), os.environ.get("TRUESTAR_LUMEN_CONV", "1"), id(LUMEN_DGRAD_CONFIGS),
            tile_rule_on())


def conv_input_grad(g: torch.Tensor, w: torch.Tensor, input_size, stride=1, padding=0, dilation=1,
                    tf32: bool = False, tiles=None, events=None, across: Optional[bool] = None,
                    pair: Optional[bool] = None, impl: str = "fwd") -> torch.Tensor:
    """x_bar [N, C, H, W] (g's dtype) for the cotangent g [N, O, OH, OW] and the weight w [O, C, KH, KW].
    ``impl="fwd"`` (the default) runs the forward convolution over the flipped weight with one flat K
    loop and its own tile table (fwd_dgrad_config); ``impl="residue"`` keeps the earlier nested loop
    kernels (scripts/bench_conv_bwd.py and the tests compare the two: same bits). ``tiles`` may be a
    5 tuple or an 8 tuple (..., pair, across, cl)."""
    sw = _dg_switches()
    try:
        fk = ("dgrad", g.shape, g.stride(), g.dtype, g.device, w.shape, w.stride(), w.dtype,
              w.device, input_size, stride, padding, dilation, tf32, tiles, across, pair, impl, sw)
        plan = _FAST.get(fk)
    except TypeError:        # an unhashable argument: the full path
        fk = plan = None
    if plan is not None:
        return plan(g, w, events)
    if _pair(dilation) != (1, 1):
        raise ValueError("[TS1828] the native input gradient takes dilation 1 only")
    hw = (int(input_size[-2]), int(input_size[-1]))
    args = (hw, _pair(stride), _pair(padding), bool(tf32), tuple(tiles) if tiles is not None else None,
            across, pair, impl)
    key = ("dgrad", _sig(g), _sig(w)) + args + sw
    plan = _planned(key, lambda: _dgrad_build(g, w, *args))
    _remember(fk, plan)
    return plan(g, w, events)


class _LumenRun:
    """One launch of a plan on the Lumen tap conv (lumen/conv.py), compiled when the plan is built
    (``k``): the pointers are the named buffers plus fixed byte offsets, every int fixed, set once in
    the run's own parameter block. The same interface as _Run (``fn`` and ``args`` are what
    _Plan._layout reads)."""

    __slots__ = ("fn", "args", "geo", "cfg", "dtype", "xc", "ovec", "offs", "ints", "k", "grid", "lau", "al")

    def __init__(self, names, offs, geo, cfg, dtype, xc, ints, grid, ovec=False):
        self.fn = _LumenRun
        self.args = tuple(names)                 # (x, w, out) buffer names
        self.offs = tuple(offs)                  # their byte offsets
        self.geo, self.cfg, self.dtype, self.xc, self.ovec = geo, cfg, dtype, xc, ovec
        self.ints = list(ints)                   # NB and the strides (lumen.conv.PARAMS[3:])
        self.grid = grid
        self.k = self.lau = None
        self.al = 2 if xc else 16                # the cotangent's alignment for its loads

    def _bind(self):
        from ..lumen import conv as LC
        from ..lumen import driver
        self.lau = driver.Launcher(self.k.fn, LC.KINDS)
        for s_, v in zip(self.lau.slots[3:], self.ints):
            s_.value = int(v)

    def __call__(self, bufs, ctx) -> None:
        from ..lumen import driver
        if self.lau is None:
            self._bind()
        a = bufs[self.args[0]]
        if a.data_ptr() % self.al:
            # an unaligned cotangent: a dense copy with the same strides (the same values and order)
            a = a.tensor().clone() if isinstance(a, _Ptr) else a.clone()
        sl = self.lau.slots
        sl[0].value = a.data_ptr() + self.offs[0]
        sl[1].value = bufs[self.args[1]].data_ptr() + self.offs[1]
        sl[2].value = bufs[self.args[2]].data_ptr() + self.offs[2]
        if _binsink.SINK[0] is not None:     # the binary, for a check receipt
            from ..lumen import launch_digests
            launch_digests.note(self.lau.fn)
        rc = driver._lib.cuLaunchKernel(self.lau.fn.handle, self.grid, 1, 1, self.cfg.threads, 1, 1,
                                        self.cfg.smem_bytes(), ctx[1] or None, self.lau.params, None)
        if rc != 0:
            driver._check(rc, "cuLaunchKernel(lumen_tapconv)")


# The tap conv schedule of the input gradient per (layer key (C, O, KH, KW, stride, H, W), channels
# last cotangent) for 16 bit operands: speed only (every schedule gives the bits of the Triton kernels,
# which sum each entry in the same order). Only these layers run on the tap conv (TRUESTAR_LUMEN_CONV=all:
# every one it takes, on lumen.conv.pick_config). L40S at 1500 MHz, bfloat16, batch 32, GPU time of a
# CUDA graph of 20 calls (2026-12-07, dgbench.py): the entries beat the Triton plan; with an NCHW
# cotangent, and at stride 2 (one launch per residue class), the Triton plan stayed faster.
LUMEN_DGRAD_CONFIGS: dict = {}


def _lumen_dgrad_table():
    from ..lumen.conv import TapConfig
    return {
        ((64, 64, 3, 3, 1, 56, 56), True): TapConfig(256, 64, 32, 4, 2, 3),     # l1_3x3 0.0570 ms (Triton 0.0594)
        ((128, 128, 3, 3, 1, 28, 28), True): TapConfig(128, 64, 32, 4, 2, 4),   # l2_3x3 0.0530 (0.0568)
        ((512, 512, 3, 3, 1, 7, 7), True): TapConfig(128, 64, 32, 4, 2, 4),     # l4_3x3 0.0719 (0.0781)
    }


def lumen_dgrad_on() -> bool:
    """TRUESTAR_LUMEN_CONV (default 1) also routes 16 bit input gradients to the tap conv."""
    from ..lumen import conv as LC
    return LC.enabled()


def _lumen_dgrad_build(g, w, hw, st, pd) -> Optional[_Plan]:
    """The input gradient on the tap conv, residue class by residue class, or None where it does
    not apply (the Triton plan then runs). The order per entry is the Triton kernels' (taps outer
    in kernel row then column order, channel steps of 16 inner, one mma per step from +0, then one
    rounding to the output dtype), so the bits are the same: residue (rh, rw) is a conv of the
    cotangent at stride 1, pad -b, dilation -1 over its taps th, tw (kernel rows qh + th sh), stored
    at rows rh + h2 sh of the output."""
    from ..lumen import conv as LC
    from ..lumen import driver
    N, O, OH, OW = g.shape
    _, C, KH, KW = w.shape
    H, W = hw
    (sh, sw), (ph, pw) = st, pd
    if g.dtype not in (torch.float16, torch.bfloat16) or w.dtype != g.dtype or g.device.type != "cuda":
        return None
    if O % 32 or C % 8 or H % sh or W % sw or N * C * H * W == 0 or not driver.available():
        return None
    if torch.cuda.get_device_capability(g.device)[0] < 8:
        return None
    if _big(g) or _contig_big((N, C, H, W)) or KH * KW * O * C >= INT32_MAX:
        return None
    gs = tuple(int(s) for s in g.stride())
    cl = O == 1 or gs[1] == 1
    if cl and (gs[0] % 8 or gs[2] % 8 or gs[3] % 8):
        return None
    if any(s < 0 for s in gs):
        return None
    H2, W2 = H // sh, W // sw
    classes = []
    for rh in range(sh):
        for rw in range(sw):
            qh, qw = (rh + ph) % sh, (rw + pw) % sw
            bh, bw = (rh + ph - qh) // sh, (rw + pw - qw) // sw
            TH, TW = (KH - qh + sh - 1) // sh, (KW - qw + sw - 1) // sw
            if TH < 1 or TW < 1:
                return None
            classes.append((rh, rw, qh, qw, bh, bw, TH, TW))
    plan = _Plan((N, C, H, W), g.dtype)
    wsrc = "b"
    copies = []
    if not w.permute(2, 3, 0, 1).is_contiguous():
        wsrc = "wt"
        plan.bufs.append(("wt", (KH, KW, O, C), w.dtype))
        if w.is_contiguous():
            copies.append(_copy_args("b", "wt", (1, 1, KH * KW, O * C), (0, 0, 1, KH * KW)))
        else:
            copies.append(_copy_args("b", "wt", (KH, KW, O, C), (w.stride(2), w.stride(3), w.stride(0), w.stride(1))))
    if copies:
        plan.runs.append(_copy_run(copies, False))
    key = (C, O, KH, KW, sh, H, W)
    es = g.element_size()
    dt = "bfloat16" if g.dtype == torch.bfloat16 else "float16"
    for rh, rw, qh, qw, bh, bw, TH, TW in classes:
        geo = LC.ConvGeom(O, C, OH, OW, H2, W2, TH, TW, 1, 1, -bh, -bw, -1, -1)
        if not LUMEN_DGRAD_CONFIGS:
            LUMEN_DGRAD_CONFIGS.update(_lumen_dgrad_table())
        cfg = LUMEN_DGRAD_CONFIGS.get((key, cl))
        if cfg is None:
            if not LC.route_all():
                return None
            cfg = LC.pick_config(geo)
        try:
            cfg.check(geo)
        except LC.Unsupported:
            return None
        if not cl and not LC._reg_a_ok(cfg):
            return None
        ints = [N, gs[0], 1 if cl else gs[1], gs[2], gs[3],
                sh * KW * O * C, sw * O * C, C,              # w: [KH, KW, O, C] at taps (qh + th sh, qw + tw sw)
                C * H * W, H * W, sh * W, sw]                # out: NCHW, rows rh + h2 sh, columns rw + w2 sw
        offs = (0, ((qh * KW + qw) * O * C) * es, (rh * W + rw) * es)
        grid = _cdiv(N * H2 * W2, cfg.BM) * _cdiv(C, cfg.BN)
        # one residue (stride 1): the output's pixels are contiguous, 16 byte stores of 8 of them
        ovec = (sh == 1 and sw == 1 and (H * W) % 8 == 0 and cfg.BN * (cfg.BM + 8) * 2 <= cfg.smem_bytes()
                and _lumen_ovec())
        run = None
        # compiled now: a schedule ptxas refuses (a spill) takes the next one, and when none
        # compiles the Triton plan runs (every schedule gives the same bits)
        for c2 in (cfg, LC.TapConfig(64, 64, 32, 2, 2, 3), LC.TapConfig(64, 32, 32, 2, 2, 3)):
            try:
                c2.check(geo)
                if not cl and not LC._reg_a_ok(c2):
                    continue
                ov = ovec and c2.BN * (c2.BM + 8) * 2 <= c2.smem_bytes()
                gr = _cdiv(N * H2 * W2, c2.BM) * _cdiv(C, c2.BN)
                r2 = _LumenRun(("a", wsrc, "out"), offs, geo, c2, dt, 0 if cl else gs[1], ints, gr, ov)
                r2.k = LC.compile_conv(geo, c2, dt, dt, False, g.device.index or 0, r2.xc, ov)
                run = r2
                break
            except LC.LumenError:
                continue
        if run is None:
            return None
        plan.runs.append(run)
    return plan


def _dgrad_build(g, w, hw, st, pd, tf32, tiles, across, pair, impl) -> _Plan:
    N, O, OH, OW = g.shape
    _, C, KH, KW = w.shape
    H, W = hw
    (sh, sw), (ph, pw) = st, pd
    if impl in ("fwd", "residue") and tiles is None and across is None and pair is None and lumen_dgrad_on():
        lp = _lumen_dgrad_build(g, w, hw, st, pd)
        if lp is not None:
            return lp
    if impl == "fwd" and tiles is None and across is None and pair is None:
        if (_kind(g.dtype, tf32), (C, O, KH, KW, sh, H, W)) in FWD_DGRAD_RESIDUE:
            impl = "residue"
    plan = _Plan((N, C, H, W), g.dtype)
    if N * C * H * W == 0:
        return plan
    # [KH, KW, O, C]: B contiguous along c (a 1 x 1 weight already is: read in place)
    copies = []
    wsrc = "b"
    if w.dtype != g.dtype:
        wsrc = "wt"
        plan.preps.append(("wt", lambda a, b: b.to(a.dtype).permute(2, 3, 0, 1).contiguous()))
    elif not w.permute(2, 3, 0, 1).is_contiguous():
        wsrc = "wt"
        plan.bufs.append(("wt", (KH, KW, O, C), w.dtype))
        if w.is_contiguous():     # [O C, KH KW] to [KH KW, O C]: rows are taps, columns (o, c)
            copies.append(_copy_args("b", "wt", (1, 1, KH * KW, O * C), (0, 0, 1, KH * KW)))
        else:
            copies.append(_copy_args("b", "wt", (KH, KW, O, C), (w.stride(2), w.stride(3), w.stride(0), w.stride(1))))
    H2, W2 = _cdiv(H, sh), _cdiv(W, sw)
    gs = g.stride()
    ds = (C * H * W, H * W, W, 1)          # out: contiguous NCHW
    gsrc = "a"
    if impl == "fwd":
        cfg = tuple(tiles) if tiles is not None else fwd_dgrad_config(g.dtype, tf32, (C, O, KH, KW, sh, H, W), KW, sw)
        if len(cfg) == 5:
            cfg = cfg + (_default_pair(g.element_size(), KW, sw), False, False)
        BM, BN, BK, nw, ns, t_pair, t_across, t_cl = cfg
        if t_cl and not g.is_contiguous(memory_format=torch.channels_last):
            # channels last cotangent: the A tile is contiguous along K (channels) at an offset that is a
            # multiple of O, so its loads vectorize; the NCHW tile shifts by a tap dependent amount
            plan.bufs.append(("gc", (N, OH, OW, O), g.dtype))
            copies.append(_copy_args("a", "gc", (N, OH, OW, O), (g.stride(0), g.stride(2), g.stride(3), g.stride(1))))
            gsrc = "gc"
            gs = (O * OH * OW, 1, OW * O, O)
        across = t_across if across is None else across
        pair = (t_pair if pair is None else pair) and sw == 2 and not across
    else:
        BM, BN, BK, nw, ns = tiles or dgrad_tiles(g.dtype, tf32, (C, O, KH, KW, sh, H, W))
        if across is None:      # tiles over all images for grids too small to fill one tile per image well
            across = H2 * W2 < DG_ACROSS_BELOW
        if pair is None:
            # column stride 2: both column residues per program, stored interleaved. Measured at batch 32
            # (RTX 5070 Ti, 2026-11-29): 16 bit outputs and 1 x 1 kernels gain (bf16 1 x 1: 0.30 to
            # 0.076 ms, float32 1 x 1: 0.18 to 0.089 ms); float32 3 x 3 loses (0.30 to 0.40 ms: twice the
            # work per program, half the programs), so it keeps one residue per program. Same bits.
            pair = sw == 2 and not across and (g.element_size() == 2 or KW == 1)
        pair = pair and sw == 2 and not across
    flat_g = W2 == OW and gs[3] == 1 and gs[2] == OW
    flat_x = (sh, sw) == (1, 1)            # out is contiguous NCHW and W2 == W
    prec = _prec(g.dtype, tf32)
    big = _contig_big((N, C, H, W)) or sum((d - 1) * abs(s) for d, s in zip(g.shape, gs)) >= INT32_MAX
    common = dict(BM=BM, BN=BN, BK=BK, PREC=prec, BIG=big)
    tail = dict(num_warps=nw, num_stages=ns, enable_fp_fusion=False)
    if copies:
        plan.runs.append(_copy_run(copies, big or _big(g) or _big(w)))
    if impl == "fwd":
        even = dict(EVEN_O=O % BK == 0)
        if pair:
            plan.runs.append(_Run(_dgrad_fwd_pair_kernel, (N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh),
                                  (gsrc, wsrc, "out", C, H, W, O, OH, OW, KH, KW, *gs, *ds, sh, ph, pw, H2, W2),
                                  dict(common, FLAT_G=flat_g, **even, **tail)))
        else:
            grid = (_cdiv(N * H2 * W2, BM) if across else N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh * sw)
            plan.runs.append(_Run(_dgrad_fwd_kernel, grid,
                                  (gsrc, wsrc, "out", N, C, H, W, O, OH, OW, KH, KW, *gs, *ds, sh, sw, ph, pw, H2, W2),
                                  dict(common, FLAT_G=flat_g, FLAT_X=flat_x, ACROSS=across,
                                       RL=rows_last() and not (flat_x and not across), **even, **tail)))
        return plan
    if pair:
        plan.runs.append(_Run(_dgrad_pair_kernel, (N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh),
                              (gsrc, wsrc, "out", C, H, W, O, OH, OW, KH, KW, *gs, *ds, sh, ph, pw, H2, W2),
                              dict(common, **tail)))
        return plan
    grid = (_cdiv(N * H2 * W2, BM) if across else N * _cdiv(H2 * W2, BM), _cdiv(C, BN), sh * sw)
    plan.runs.append(_Run(_dgrad_kernel, grid,
                          (gsrc, wsrc, "out", N, C, H, W, O, OH, OW, KH, KW, *gs, *ds, sh, sw, ph, pw, H2, W2),
                          dict(common, FLAT_G=flat_g, FLAT_X=flat_x, ACROSS=across, **tail)))
    return plan


def output_and_workspace(op: str, a, b, size, stride=1, padding=0, dilation=1, tf32: bool = False):
    """(output shape, output dtype, [workspace bytes]) of conv_weight_grad(a = x, b = g) or
    conv_input_grad(a = g, b = w), for the memory planner (compiler/memory.py)."""
    if op == "conv2d_weight_grad":
        N, C, _, _ = a.shape
        _, O, OH, OW = b.shape
        KH, KW = _pair(size)
        CKK = C * KH * KW
        S, _ = wgrad_split(a.dtype, tf32, CKK, O, N * OH * OW, (C, O, KH, KW, _pair(stride)[0], OH, OW))
        H, W = a.shape[2:]
        ws = []
        if wgrad_cl_on() and C >= WGRAD_CL_MIN_C:      # the per tap kernel: the copies its config asks for
            # the larger of the split's and the serial plan's (WG_SERIAL, a switch read per call):
            # the split's partials, and a copy where either config asks for it
            lk = (C, O, KH, KW, _pair(stride)[0], OH, OW)
            gcl, xcl = wgrad_cl_config(a.dtype, tf32, lk)[5:7]
            sc = WG_SERIAL.get(_kind(a.dtype, tf32), {}).get(lk) if S > 1 else None
            if sc is not None:
                gcl, xcl = gcl or sc[5], xcl or sc[6]
            if gcl or b.dtype != a.dtype:
                ws.append(N * OH * OW * O * a.element_size())       # the cotangent copy
            if xcl:
                ws.append(N * C * H * W * a.element_size())          # the channels last input
        else:
            lk = (C, O, KH, KW, _pair(stride)[0], OH, OW)
            t = wgrad_gather_t_config(a.dtype, tf32, lk)
            m = wgrad_images(a.dtype, tf32, lk)
            g_in = wgrad_gather_g_in_place(a.dtype, tf32, lk) or (t is not None and (m == 1 or (OH * OW) % t[2] == 0))
            if b.dtype != a.dtype or not g_in:
                ws.append(N * OH * OW * O * a.element_size())       # the channels last (or converted) cotangent
        taps = wgrad_cl_on() and C >= WGRAD_CL_MIN_C and KH * KW > 1
        if S > 1 or taps:
            G = 1 if S == 1 else wgrad_pass_chunks(S, O * CKK)
            ws.append(G * O * CKK * (4 if S > 1 else a.element_size()))   # the partials of one pass
            if S > G and (taps or a.dtype != torch.float32):
                ws.append(O * CKK * 4)                                # the running float32 sum
        return (O, C, KH, KW), a.dtype, ws
    N, O, OH, OW = a.shape
    _, C, KH, KW = b.shape
    H, W = (int(size[-2]), int(size[-1]))
    ws = [KH * KW * O * C * a.element_size()]                          # the [KH, KW, O, C] weight
    sh = _pair(stride)[0]
    if (_kind(a.dtype, tf32), (C, O, KH, KW, sh, H, W)) not in FWD_DGRAD_RESIDUE and \
            fwd_dgrad_config(a.dtype, tf32, (C, O, KH, KW, sh, H, W), KW, _pair(stride)[1])[7]:
        ws.append(N * O * OH * OW * a.element_size())                  # the channels last cotangent
    return (N, C, H, W), a.dtype, ws


def _mark(events) -> None:
    if events is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        events.append(e)
