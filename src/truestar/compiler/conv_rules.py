"""Kernel rules for convolution and pooling (and the gradients of both).

Each rule writes the textbook formula with strided load indices (docs/KERNEL_IR.md, strided
loads), so the kernels are verified against the float64 reference like every other kernel:

* ``conv2d``: ``y[n, o, i, j] = b[o] + sum over c, u, v of
  x[n, g(o) * Cg + c, i*s + u*d - p, j*s + v*d - p] * w[o, c, u, v]`` with zero padding as the
  load's pad value. On the GPU a chain of sums like this is an implicit GEMM, or a window loop for
  a depthwise or grouped convolution; whatever elementwise chain reads the result (bias, a folded
  batch norm, relu, a residual add) is its epilogue.
* ``conv2d_input_grad``: the transposed convolution in gather form,
  ``x_bar[n, c, h, w] = sum over o, u, v of g[n, o, (h + p - u*d) / s, ...] * w[o, c, u, v]``,
  where the division must be exact. No zero inserted copy of the gradient is ever made.
* ``conv2d_weight_grad``: ``w_bar[o, c, u, v] = sum over n, i, j of
  x[n, g(o) * Cg + c, i*s + u*d - p, ...] * g[n, o, i, j]``.
* pooling: ``max_pool2d`` (pad minus infinity), ``avg_pool2d`` (each cell's divisor computed in the
  kernel from its index and the input size), ``adaptive_avg_pool2d`` (two passes, each a masked sum
  over the whole axis divided by the window's row count) and ``max_pool2d_grad`` (each input cell gathers the cotangent of every window
  whose first maximum it is, the tie rule of the reference).

The operand read at strided indices is always a buffer (``Lowering.strided_operand``), because a
pad value belongs to a stored tensor, not to an expression.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch

from .. import kernel as K
from ..kernel import ir as kir
from .lower import NotLowerable, rule


def _pair(v):
    if isinstance(v, int):
        return v, v
    v = list(v)
    return (v[0], v[0]) if len(v) == 1 else (int(v[0]), int(v[1]))


def _ints(what: str, dims) -> List[int]:
    if not all(isinstance(d, int) for d in dims):
        raise NotLowerable(f"{what} must be fixed sizes for a kernel, got {list(map(str, dims))}")
    return list(dims)


def aff(parts: Sequence[Tuple[object, int]], offset: int = 0, exact: int = 1):
    """An index ``sum of coeff * entry + offset`` (divided exactly by ``exact``), where each entry is
    an index the caller received: an Axis, an int, or a strided index without division."""
    terms, off = [], offset
    for e, c in parts:
        if c == 0:
            continue
        if isinstance(e, kir.Axis):
            terms.append(kir.Term(e, c))
        elif isinstance(e, int):
            off += c * e
        elif isinstance(e, kir.Strided) and e.exact == 1:
            terms += [kir.Term(t.axis, t.coeff * c, t.mul, t.div, t.mod) for t in e.terms]
            off += c * e.offset
        else:
            raise NotLowerable("a strided index of a strided index with exact division")
    if exact == 1 and not terms:
        return off
    return K.strided(terms, off, exact)


def group_of(e, size_per_group: int, scale: int):
    """``(e // size_per_group) * scale`` for an index entry e (an Axis or an int)."""
    if size_per_group == 1:
        return aff([(e, scale)])
    if isinstance(e, int):
        return (e // size_per_group) * scale
    if isinstance(e, kir.Axis):
        return K.strided([kir.Term(e, scale, 1, size_per_group)])
    raise NotLowerable("a grouped index of a strided index")


def _plus(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    parts = []
    for e in (a, b):
        parts.append((e, 1))
    return aff(parts)


def _member_of_group(e, groups_size: int):
    """``e % groups_size`` for an index entry."""
    if groups_size == 1:
        return 0
    if isinstance(e, int):
        return e % groups_size
    if isinstance(e, kir.Axis):
        return K.strided([kir.Term(e, 1, 1, 1, groups_size)])
    raise NotLowerable("a grouped index of a strided index")


def _geometry(node):
    a = node.attrs
    return (_pair(a.get("stride", 1)), _pair(a.get("padding", 0)), _pair(a.get("dilation", 1)),
            int(a.get("groups", 1)))


def _chain(L, lid: int, sizes, body_fn):
    """sum over axes of the given sizes (outermost first) of body_fn(*axes)."""
    axes = [K.axis(f"r{lid}_{k}", s) for k, s in enumerate(sizes)]
    e = body_fn(*axes)
    for a in reversed(axes):
        e = kir.Reduce("sum", a, e)
    return e


def _windows(node, geo, ceil_mode: bool = False) -> None:
    """Record the window size rule of each symbolic output spatial dim (lower.window_size); in ceil
    mode the quotient rounds up (the shape rule admits ceil mode only where torch never drops a last
    window, ir/shapes.pool_out)."""
    from .lower import window_size
    ins, outs = node.inputs[0].type.shape[-2:], node.output.type.shape[-2:]
    for i, o, (s, p, d, k) in zip(ins, outs, geo):
        window_size(o, i, 2 * p + (s - 1 if ceil_mode else 0), d, k, s)


def _conv_lv(L, node, x, w, b, xshape, wshape, out_shape, geo, widx=None):
    (sh, sw), (ph, pw), (dh, dw), groups = geo
    O, Cg, KH, KW = _ints("the conv2d weight shape", wshape)
    widx = widx or (lambda o, c, u, v: (o, c, u, v))
    OCg = O // groups
    lid = len(L.lvs)
    xcl = L.opts.device == "cuda" and groups == 1 and channels_last_input(xshape, (sh, sw), KH * KW)
    if groups == 1 and act_channels_last(L, x, xshape):
        xcl = False             # read at its own index: the buffer itself is channels last
    if xcl:
        x = _relayout(L, x, (0, 2, 3, 1), node)
    xat = (lambda n, c, h, w_: (n, h, w_, c)) if xcl else (lambda n, c, h, w_: (n, c, h, w_))

    def fn(idx, lo):
        n, o, i, j = idx

        def body(c, u, v):
            ch = c if groups == 1 else _plus(group_of(o, OCg, Cg), c)
            hi = aff([(i, sh), (u, dh)], -ph)
            wi = aff([(j, sw), (v, dw)], -pw)
            return lo(x, xat(n, ch, hi, wi), 0.0) * lo(w, widx(o, c, u, v))

        y = _chain(L, lid, (Cg, KH, KW), body)
        return y if b is None else y + lo(b, (o,))

    lv = L.new(out_shape, "f", fn, (x, w) + (() if b is None else (b,)), heavy=True, node=node)
    lv.contract = True
    return lv


def act_channels_last(L, x, xshape) -> bool:
    """True when the forward convolution's input ``x`` is to be stored channels last: a 16 bit
    activation over fixed channels and image sizes, computed by a kernel (not a leaf, a product or a
    reduction), on CUDA, over images larger than SMALL_IMAGE. The value is marked (``LV.cl_store``):
    its kernel iterates and stores [N, H, W, C] (Lowering._kernel_for, runtime.PermKernelStep) and
    every reader sees the [N, C, H, W] view of that buffer, so the tap conv's A operand is the
    channels last tile it wants without a relayout kernel and the weight gradient reads x in that
    layout too. runtime.cl_conflicts lowers the program again with the plain layout for a value that
    a reducing kernel loads (a reduction's tree follows the layout Triton picks from its loads'
    strides), that a step other than a kernel or a convolution gradient reads, or that the program
    returns; the convolution is then a read in place, the same sums either way
    (tests/test_act_channels_last.py).
    TRUESTAR_FUSE_SKIP=actcl keeps every activation in the plain order."""
    if L.opts.device != "cuda" or L._skip("actcl"):
        return False
    if x.leaf or x.fn is None or x.kind != "f" or x.contract or x.heavy or len(xshape) != 4:
        return False
    if not _fixed_image(xshape) or xshape[1] < 16 or xshape[1] % 8:
        return False
    if xshape[2] * xshape[3] <= SMALL_IMAGE:
        # a small image's conv tiles read it channels last through channels_last_input already;
        # stored that way the tap conv's tuned configs lose (resnet18 l3/l4, measured)
        return False
    if (x.fdtype or L.opts.dtype) not in ("bfloat16", "float16"):
        return False
    if x.value is None or x.value.name in L.cl_refused:
        return False
    if not x.cl_store:
        x.cl_store = True
        L.marks.append((len(L.lvs), x, "cl_store", False))
    return True


def cot_channels_last(L, g, gshape) -> bool:
    """True when the cotangent ``g`` of a convolution's output, read by the native input and weight
    gradients (compiler/conv_bwd.py), is to be stored channels last, as act_channels_last stores an
    activation: a 16 bit value of fixed channels and image sizes, computed by a kernel, on CUDA.
    Both gradients take a channels last cotangent (the weight gradient's class layout and most
    input gradient tiles, conv_bwd.dgrad_rule), and each made its own copy of it, one launch and
    one pass over the cotangent each; stored that way by the kernel that computes it, neither
    copies. Both read their operands through strides in a fixed order of their sums, so the bits
    do not depend on the layout; runtime.cl_conflicts lowers the program again with the plain
    layout when another kind of step reads the value (tests/test_cot_channels_last.py).
    TRUESTAR_FUSE_SKIP=cotcl keeps every cotangent in the plain order."""
    if L.opts.device != "cuda" or L._skip("cotcl"):
        return False
    if g.leaf or g.fn is None or g.kind != "f" or g.contract or g.heavy or len(gshape) != 4:
        return False
    if not _fixed_image(gshape) or gshape[1] < 16 or gshape[1] % 8:
        return False
    if (g.fdtype or L.opts.dtype) not in ("bfloat16", "float16"):
        return False
    if g.value is None or g.value.name in L.cl_refused:
        return False
    if not g.cl_store:
        g.cl_store = True
        L.marks.append((len(L.lvs), g, "cl_store", False))
    return True


SMALL_IMAGE = 16 * 16     # pixels per channel at or below which a GEMM operand image is read channels last


def channels_last_input(shape, stride, taps: int) -> bool:
    """True when a conv reads its input from a channels last copy: small images (small_image),
    and strided convs with a spatial kernel on 128 or more channels, whose tile rows are strided
    reads (measured, batch 32: resnet18's 128 channel 3 x 3 stride 2 conv 0.22 to 0.17 ms; on 64
    channels no gain, and on the 3 channel stem a loss, 0.41 to 0.45 ms)."""
    if small_image(shape):
        return True
    return (len(shape) == 4 and _fixed_image(shape) and max(stride) > 1 and taps > 1
            and shape[1] >= 128)


def small_image(shape) -> bool:
    """True for an [N, C, H, W] operand with H x W <= SMALL_IMAGE and fixed sizes. The implicit
    GEMM's A tile is [pixels, channels]; read from NCHW, a tile row run is one image row, so for
    7 x 7 images a 64 row tile spans nine short runs and its loads coalesce badly. A copy as
    [N, H, W, C] (cheap at that size: 3.2 MB for resnet18's last layer at batch 32) makes the tile
    contiguous along channels. Measured on the RTX 5070 Ti, batch 32: resnet18's 512 channel 7 x 7
    forward conv 0.46 ms read in place.

    The batch may be symbolic (a training step compiled for any batch size): the copy is the same
    per image, and before 2026-12-06 a symbolic batch left every such conv reading NCHW in place
    (resnet18's training steps: layer4's 3 x 3 forward conv 131 us at batch 32 on the L40S, 92 us
    from the copy)."""
    return len(shape) == 4 and _fixed_image(shape) and shape[2] * shape[3] <= SMALL_IMAGE


def _fixed_image(shape) -> bool:
    """Channels and image sizes fixed (the batch may be symbolic)."""
    return all(isinstance(d, int) for d in shape[1:])


def _cpu_channel_lanes(L, node, wshape) -> bool:
    """True for a CPU forward conv whose shared kernel takes the channel lane tiles with weight rows
    contiguous along (c, u, v) (kernel/cpu_shared.convch_mode 1): at most 32 output pixels in all
    and more output channels, a 1 x 1 or 3 x 3 kernel (resnet18's layer3 and layer4 at batch 1).
    There the weight is stored [O, C, kH, kW] contiguous, so each tile streams 8 such rows
    (measured on the Xeon 8488C, 2 threads: layer4's 3 x 3 conv 0.65 ms with the output channel
    contiguous layout, 0.45 ms with this one). A 3 x 3 kernel in a float32 program is stored in
    blocks of output channels instead (_cpu_weight_blocks). Speed only: every CPU kernel reads the
    weight in the same order."""
    if L.opts.device != "cpu" or len(wshape) != 4 or int(node.attrs.get("groups", 1)) != 1:
        return False
    out = L.shape_of(node.output)
    if len(out) != 4 or not all(isinstance(d, int) for d in out):
        return False
    O, _, KH, KW = wshape
    nr = out[0] * out[2] * out[3]
    return (KH, KW) in ((1, 1), (3, 3)) and nr <= 32 and nr < O


CPU_BLOCK_PIXELS = 256     # most output pixels of a many pixel 3 x 3 conv with its weight in blocks
POOL_WINNERS = True        # the max pool gradient as two kernels (winners, then cells); False: one
CPU_DS_BLOCKS = True       # 1 x 1 conv weights in blocks (_cpu_weight_blocks); False: the earlier layouts


def _cpu_ds_blocks() -> bool:
    """Whether a float32 CPU program's 1 x 1 convs keep their weight in blocks (_cpu_weight_blocks):
    CPU_DS_BLOCKS, default on; False keeps the earlier layouts (the weight rows contiguous for at
    most 32 output pixels, the output channel contiguous for more) for timing."""
    return CPU_DS_BLOCKS


def _cpu_many_pixel_blocks(L, node, wshape) -> bool:
    """True for a CPU forward 3 x 3 conv of more than 32 and at most CPU_BLOCK_PIXELS output pixels
    in all (resnet18's layer1 and layer2 at batch 1), whose shared kernel takes the many pixel tiles
    (kernel/cpu_shared.convp_ok). Its constant weight is stored in blocks of output channels too
    (_cpu_weight_blocks): conv_blk_3x3 widens the blocks to float64 in one contiguous pass
    (cpu_shared._widen_blocks), where conv_pad_3x3 gathers its float64 block copy from the output
    channel last layout (measured on the Xeon 8488C, 2 threads: layer2's 128 channel conv 0.30 ms
    through conv_pad_3x3, 0.215 ms widening in the tiles, 0.190 ms on the widened copy; layer1's,
    256 pixels, 0.205 ms through conv_pad_3x3, 0.199 ms on the widened copy). The blocks are now a
    wide derived constant, widened once at compile time (conv_blkd_3x3: no widening pass per call;
    scripts/bench_cpu.py resnet18 on the Xeon 8488C, 2 threads, the two programs in one process in
    alternating rounds, 5 runs of 41 rounds: 2 to 7 percent faster). Speed only: every CPU kernel
    reads the weight in the same order.

    A 1 x 1 conv of that many pixels (resnet18's layer2 downsample) is stored so too
    (_cpu_ds_blocks): conv_blkd_1x1 reads the blocks in place where conv_plain_1x1 widened and
    transposed its weight on every call."""
    if L.opts.device != "cpu" or len(wshape) != 4 or int(node.attrs.get("groups", 1)) != 1:
        return False
    out = L.shape_of(node.output)
    if len(out) != 4 or not all(isinstance(d, int) for d in out):
        return False
    taps = tuple(wshape[2:])
    if not (taps == (3, 3) or (taps == (1, 1) and _cpu_ds_blocks())):
        return False
    return 32 < out[0] * out[2] * out[3] <= CPU_BLOCK_PIXELS


CPU_WEIGHT_BLOCK = 16      # output channels per weight block of kernel/cpu_shared.conv_blk_3x3


def _cpu_acc32_blocks(L, node, wshape) -> bool:
    """True for a forward conv of a float32 CPU program under the float32 contraction contract
    (kernel/cpu_backend.acc_mode) with a kernel size of cpu_backend.CONV32_TAPS (1 x 1 ones while
    _cpu_ds_blocks): its constant weight is stored in float32 blocks of output channels
    (_cpu_weight_blocks), the layout of kernel/cpu_shared.conv_f32_KxK's tiles, at any number of
    output pixels. The layout changes no value: every CPU kernel reads the weight in the contract's
    order."""
    if L.opts.device != "cpu" or L.opts.dtype != "float32" or len(wshape) != 4 \
            or int(node.attrs.get("groups", 1)) != 1:
        return False
    from ..kernel import cpu_backend
    taps = tuple(wshape[2:])
    if cpu_backend.acc_mode() != "float32" or taps not in cpu_backend.CONV32_TAPS:
        return False
    return taps != (1, 1) or _cpu_ds_blocks()


def _cpu_weight_blocks(L, node, w64, wide: bool = False):
    """The constant weight of a CPU 3 x 3 (or 1 x 1) conv with the channel lane tiles, stored as
    [ceil(O / 16), C, kH * kW, 16]: wt[o, c, u, v] at [o // 16, c, u kW + v, o % 16], the channels
    after O zero (a tile computes those lanes and never stores them). A tile of 16 output channels
    then loads each tap's 16 weights as two contiguous vectors, with no transposes in registers
    (kernel/cpu_shared.conv_blk_3x3; measured on the Xeon 8488C, 2 threads: resnet18's layer4 3 x 3
    conv 0.46 to 0.36 ms, layer3's 0.50 to 0.45 ms). The kernel takes each lane's nested sums in the
    same order as every other CPU conv: the same bits.

    wide: the blocks are a wide derived constant (Lowering.derived), float64 values that are exactly
    the float32 weights widened, made once at compile time: the many pixel tiles read them as they
    are (kernel/cpu_shared.conv_blkd_3x3) where conv_blk_3x3 widened its float32 blocks on every
    call (_widen_blocks).

    A 1 x 1 conv (a downsample, _cpu_ds_blocks) is stored the same way, [ceil(O / 16), C, 1, 16]:
    conv_blk_1x1 reads its blocks with no transposes in registers where the channel lane tiles
    transposed 8 weight rows per 8 input channels, and both 1 x 1 entries read the padded feed of
    the 3 x 3 conv on the same input (compiler/lower.py _pad_feeds)."""
    O, C, KH, KW = w64.shape
    B = CPU_WEIGHT_BLOCK
    nb = (O + B - 1) // B
    blk = torch.zeros((nb * B, C, KH * KW), dtype=torch.float64)
    blk[:O] = w64.reshape(O, C, KH * KW)
    blk = blk.reshape(nb, B, C, KH * KW).permute(0, 2, 3, 1).contiguous()

    def idx(o, c, u, v):
        return (group_of(o, B, 1), c, aff([(u, KW), (v, 1)]), _member_of_group(o, B))
    return L.derived(f"{node.output.name}.weight0", blk, wide=wide), idx


def _gemm_weight(L, wv, node, n_axis: int = 0):
    """The weight of a conv as the implicit GEMM's B operand, with the GEMM's N dim contiguous.
    n_axis is the weight dim that is the GEMM's N (0, output channels, for the forward conv;
    1, input channels, for the input gradient). Returns (lowered value, index map from
    (o, c, u, v) to its index).

    A constant weight is stored once, at compile time, in that order (the same values, the
    logical shape [O, C, kH, kW] unchanged). A weight computed at run time (training: the weight
    is a step input) gets a relayout copy [kH, kW, K, N] made by its own small kernel once per
    call, so the GEMM reads its [K, N] tile along contiguous memory instead of a stride of
    C x kH x kW (measured on resnet18 layers at batch 32: 2 to 3.9x slower forward convolutions
    with the weight read in place)."""
    data = L.prog.param_data.get(wv.name)
    w = L.operand(wv)
    same = lambda o, c, u, v: (o, c, u, v)  # noqa: E731
    if len(w.shape) != 4 or not all(isinstance(s, int) for s in w.shape):
        return w, same
    k_axis = 1 - n_axis
    if data is not None and L.is_param(wv) and data.dim() == 4:
        w64 = data.double()
        if n_axis == 0 and _cpu_acc32_blocks(L, node, w.shape):
            return _cpu_weight_blocks(L, node, w64)
        if n_axis == 0 and _cpu_channel_lanes(L, node, w.shape):
            if L.opts.dtype == "float32" and (w.shape[2:] == (3, 3) or (w.shape[2:] == (1, 1) and _cpu_ds_blocks())):
                return _cpu_weight_blocks(L, node, w64)
            # the CPU's few pixel tiles read each output channel's weights along (c, u, v)
            return L.derived(f"{node.output.name}.weight{n_axis}", w64.contiguous()), same
        if n_axis == 0 and L.opts.dtype == "float32" and _cpu_many_pixel_blocks(L, node, w.shape):
            # float64 blocks feed the float64 contract's tiles (conv_blkd_KxK); the float32 contract
            # (kernel/cpu_backend.acc_mode) reads float32 blocks, whose products it takes as they are
            from ..kernel import cpu_backend
            return _cpu_weight_blocks(L, node, w64, wide=cpu_backend.acc_mode() == "float64")
        perm = (2, 3, k_axis, n_axis)
        inv = [perm.index(d) for d in range(4)]
        stored = w64.permute(*perm).contiguous().permute(*inv)
        return L.derived(f"{node.output.name}.weight{n_axis}", stored), same
    if L.opts.device != "cuda" or int(node.attrs.get("groups", 1)) != 1:
        return w, same           # a grouped conv takes the window shape, which reads w per element
    O, C, KH, KW = w.shape

    def fn(idx, lo):
        u, v, k, n = idx
        oc = (n, k) if n_axis == 0 else (k, n)
        return lo(w, oc + (u, v))

    shape = (KH, KW) + ((C, O) if n_axis == 0 else (O, C))
    t = L.new(shape, "f", fn, (w,), node=node)
    t.force_mat = True       # stored once, read by every program of the GEMM
    if n_axis == 0:
        return t, lambda o, c, u, v: (u, v, c, o)
    return t, lambda o, c, u, v: (u, v, o, c)


@rule("conv2d")
def _conv2d(L, node):
    xv, wv, bv = node.inputs
    x = L.strided_operand(xv)
    w, widx = _gemm_weight(L, wv, node)
    b = None if bv is None else L.operand(bv)
    if len(x.shape) != 4:
        raise NotLowerable("conv2d needs an [N, C, H, W] input")
    # the channels are the reduced axis and must be fixed; the spatial sizes may be symbolic
    # (one compile for every image size: a pixel's sum runs over the same channels and taps)
    _ints("conv2d input channels", x.shape[1:2])
    out = L.shape_of(node.output)
    (sh, sw), (ph, pw), (dh, dw), _ = _geometry(node)
    _, _, KH, KW = _ints("the conv2d weight shape", L.shape_of(wv))
    _windows(node, ((sh, ph, dh, KH), (sw, pw, dw, KW)))
    return _conv_lv(L, node, x, w, b, x.shape, L.shape_of(wv), out, _geometry(node), widx)


@rule("conv2d_input_grad")
def _conv2d_input_grad(L, node):
    """x_bar[n, c, h, w] = sum over oo, u, v of g[n, grp(c) * OCg + oo, (h + p - u d) / s, ...]
    * w[grp(c) * OCg + oo, c % Cg, u, v], the division exact (else that term is zero)."""
    gv, wv = node.inputs
    g = L.strided_operand(gv)
    w, widx = _gemm_weight(L, wv, node, n_axis=1)
    (sh, sw), (ph, pw), (dh, dw), groups = _geometry(node)
    O, Cg, KH, KW = _ints("the conv2d weight shape", L.shape_of(wv))
    OCg = O // groups
    _ints("conv2d gradient spatial sizes", g.shape[2:])
    out = L.shape_of(node.output)
    _ints("conv2d input sizes", out[1:])
    if (L.opts.device == "cuda" and groups == 1 and (sh, sw) == (2, 2) and (dh, dw) == (1, 1)
            and out[2] % 2 == 0 and out[3] % 2 == 0 and min(KH, KW) >= 2):
        g, gat = _cl_operand(L, g, node)
        return _input_grad_by_parity(L, node, g, gat, w, widx, out, O, KH, KW, ph, pw)
    if groups == 1:
        g, gat = _cl_operand(L, g, node)
    else:
        gat = lambda n, o, i, j: (n, o, i, j)  # noqa: E731
    lid = len(L.lvs)

    def fn(idx, lo):
        n, c, h, ww = idx

        def body(oo, u, v):
            o = oo if groups == 1 else _plus(group_of(c, Cg, OCg), oo)
            hi = aff([(h, 1), (u, -dh)], ph, sh)
            wi = aff([(ww, 1), (v, -dw)], pw, sw)
            cw = c if groups == 1 else _member_of_group(c, Cg)
            return lo(g, gat(n, o, hi, wi), 0.0) * lo(w, widx(o, cw, u, v))

        return _chain(L, lid, (OCg, KH, KW), body)

    lv = L.new(out, "f", fn, (g, w), heavy=True, node=node)
    lv.contract = True
    return lv


def _input_grad_by_parity(L, node, g, gat, w, widx, out, O, KH, KW, ph, pw):
    """The stride 2 input gradient split by output parity (sub pixel form). Output row
    h = 2 h2 + r reads only the kernel rows u with u = q (mod 2), q = (r + p) mod 2, and so on for
    columns. With the tap residues (qh, qw) as axes of their own, u = q + 2 t and the cotangent row
    (h + p - u) / 2 is an exact affine index, so each (qh, qw) is a batch of one implicit GEMM over
    (o, th, tw) with ceil(k / 2) taps per dim: 4 taps instead of 9 for a 3 x 3 kernel, and none of
    the masked out taps the gather form loads (three of four, at stride 2). The result is stored as
    [N, C, H / 2, 2, W / 2, 2] by residue and read back at (h // 2, residue of h % 2): a view for
    every consumer, which fuses into it. Same sum, same terms: only the zero terms are dropped, and
    the order over (o, t) is fixed by the shapes."""
    N, C, H, W = out
    TH, TW = -(-KH // 2), -(-KW // 2)
    lid = len(L.lvs)

    def part(idx, lo):
        n, c, h2, qh, w2, qw = idx

        def row(h2_, q, t, p):
            # (2 h2 + r + p - q - 2 t) / 2 with r = (q - p) mod 2, an integer
            if p % 2 == 0:
                return aff([(h2_, 1), (t, -1)], p // 2)
            return aff([(h2_, 1), (q, -1), (t, -1)], (p + 1) // 2)

        def body(o, th, tw):
            u = aff([(qh, 1), (th, 2)])
            v = aff([(qw, 1), (tw, 2)])
            return lo(g, gat(n, o, row(h2, qh, th, ph), row(w2, qw, tw, pw)), 0.0) * lo(w, widx(o, c, u, v), 0.0)

        return _chain(L, lid, (O, TH, TW), body)

    pt = L.new((N, C, H // 2, 2, W // 2, 2), "f", part, (g, w), heavy=True, node=node)
    pt.contract = True
    pt.force_mat = True

    def res(e, p):
        # residue q of output index e: q = (e % 2 + p) % 2, so e % 2 when p is even, else 1 - e % 2
        if p % 2 == 0:
            return K.strided([kir.Term(e, 1, 1, 1, 2)])
        return K.strided([kir.Term(e, -1, 1, 1, 2)], 1)

    def view(idx, lo):
        n, c, h, ww = idx
        return lo(pt, (n, c, K.strided([kir.Term(h, 1, 1, 2)]), res(h, ph),
                       K.strided([kir.Term(ww, 1, 1, 2)]), res(ww, pw)))

    return L.new(out, "f", view, (pt,), node=node)


@rule("conv2d_weight_grad")
def _conv2d_weight_grad(L, node):
    """w_bar[o, c, u, v] = sum over n, i, j of x[n, grp(o) * Cg + c, i s + u d - p, ...] * g[n, o, i, j]."""
    xv, gv = node.inputs
    (sh, sw), (ph, pw), (dh, dw), groups = _geometry(node)
    out = L.shape_of(node.output)
    O, Cg, KH, KW = _ints("the conv2d weight shape", out)
    if (L.opts.device == "cuda" and groups == 1
            and all(isinstance(d, int) for d in L.shape_of(xv) + L.shape_of(gv))):
        return _weight_grad_channels_last(L, node, xv, gv, out)
    x = L.strided_operand(xv)
    g = L.operand(gv)
    OCg = O // groups
    N = g.shape[0]
    OH, OW = _ints("conv2d gradient spatial sizes", g.shape[2:])
    lid = len(L.lvs)
    S = weight_grad_splits(O * Cg * KH * KW, OH, OW) if L.opts.device == "cuda" else 1
    if S > 1:
        return _weight_grad_split(L, node, x, gv, S, (sh, sw), (ph, pw), (dh, dw), groups, out, OCg, Cg, N, OH, OW)

    def fn(idx, lo):
        o, c, u, v = idx

        def body(n, i, j):
            ch = c if groups == 1 else _plus(group_of(o, OCg, Cg), c)
            hi = aff([(i, sh), (u, dh)], -ph)
            wi = aff([(j, sw), (v, dw)], -pw)
            return lo(x, (n, ch, hi, wi), 0.0) * lo(g, (n, o, i, j))

        return _chain(L, lid, (N, OH, OW), body)

    lv = L.new(out, "f", fn, (x, g), heavy=True, node=node)
    lv.contract = True
    return lv


WG_TILE = 64 * 64        # output entries one contraction program covers (the largest tile)
WG_PROGRAMS = 560        # programs wanted: eight per streaming multiprocessor of the RTX 5070 Ti (measured: 140 left 128 channel layers 1.4x slower)
WG_MIN_ROWS_ELEMS = 64   # do not split below this many output pixels per chunk (per image)
WG_FEW = 140             # fewer programs than this (two per SM) after the row split: split images too
WG_FEW_TARGET = 280      # up to this many programs
WG_MAX_PARTS = 32        # and at most this many partial sums: each output adds them one after the other, and a
                         # 1 x 1 layer cut into 112 parts spent 0.10 ms in that sum, more than the GEMM (0.03 ms)


def weight_grad_splits(outputs: int, OH: int, OW: int) -> int:
    """How many row chunks the weight gradient's sum over (batch, rows, columns) is cut into.

    The weight gradient has only O x C x KH x KW outputs (36864 for a 64 channel 3 x 3 conv: 9
    programs of 64 x 64) and sums over every image and pixel, so one kernel leaves most of the GPU
    idle. Cutting the output rows into S chunks gives S partial sums, each its own program set, and
    a second kernel adds them in the fixed order 0, 1, ..., S - 1. S depends only on the shapes, so
    the summation order is the same on every call and with every launch config (no atomics): the
    result is deterministic and a recompute is bitwise equal. S is the smallest divisor of OH that
    reaches WG_PROGRAMS programs, keeping at least WG_MIN_ROWS_ELEMS pixels per chunk."""
    tiles = max(1, -(-outputs // WG_TILE))
    if tiles >= WG_PROGRAMS:
        return 1
    best = 1
    for d in range(2, OH + 1):
        if OH % d or (OH // d) * OW < WG_MIN_ROWS_ELEMS:
            continue
        best = d
        if tiles * d >= WG_PROGRAMS:
            break
    return best


def _cl_operand(L, g, node):
    """The input gradient's A operand (the cotangent, [pixels, out channels] tiles): a channels
    last copy for small images (small_image), else as it is. Returns (value, index map from
    (n, o, i, j))."""
    if L.opts.device == "cuda" and small_image(g.shape):
        return _relayout(L, g, (0, 2, 3, 1), node), (lambda n, o, i, j: (n, i, j, o))
    return g, (lambda n, o, i, j: (n, o, i, j))


def _relayout(L, v, perm, node):
    """A copy of v with its dims in the order perm (stored, by its own kernel). One copy
    per (value, order): the input and weight gradients of a conv share their cotangent's."""
    memo = L.__dict__.setdefault("_conv_relayouts", {})
    key = (v.id, tuple(perm))
    t = memo.get(key)
    if t is not None and t.id < len(L.lvs) and L.lvs[t.id] is t:   # not undone with a failed rule
        return t
    shape = tuple(v.shape[d] for d in perm)
    inv = [perm.index(d) for d in range(len(perm))]

    def fn(idx, lo):
        return lo(v, tuple(idx[inv[d]] for d in range(len(perm))))

    t = L.new(shape, "f", fn, (v,), node=node)
    t.force_mat = True
    memo[key] = t
    return t


def channels_last_splits(outputs: int, N: int, OH: int, OW: int) -> Tuple[int, int]:
    """(image chunks, row chunks) of the channels last weight gradient's sum over (n, rows, cols):
    rows first, as weight_grad_splits; then, when that leaves fewer than WG_FEW programs of
    WG_TILE outputs, images too, up to WG_FEW_TARGET programs and WG_MAX_PARTS partial sums.
    Shapes only, so the order of the sum is fixed (see weight_grad_splits)."""
    tiles = max(1, -(-outputs // WG_TILE))
    sr = weight_grad_splits(outputs, OH, OW)
    sn = 1
    if tiles * sr >= WG_FEW:
        return sn, sr
    for d in range(2, N + 1):
        if tiles * sr * sn >= WG_FEW_TARGET or sr * d > WG_MAX_PARTS:
            break
        if N % d == 0:
            sn = d
    return sn, sr


def _weight_grad_channels_last(L, node, xv, gv, out):
    """The weight gradient as an implicit GEMM whose B operand (N = o) is a copy of the cotangent
    as [N, OH, OW, O], contiguous along N, which a float32 tl.dot needs: on the RTX 5070 Ti a
    4608 x 512 x 1568 GEMM with the B tile contiguous along K took 0.52 ms, 0.29 ms contiguous
    along N. M is (c, u, v), read from x in place; for spatial kernels on 128 or more channels, M is
    (u, v, c) read from a copy of x as [N, H, W, C] instead, contiguous along M (0.27 ms on that
    GEMM): measured on resnet18's layers at batch 32, the copy pays for itself there (layer4 3 x 3:
    0.45 to 0.36 ms) and not on wide, shallow inputs (the 7 x 7 stem: 0.82 to 2.06 ms).

    The sum over (n, i, j) is cut into (image chunks x row chunks) partial sums
    (channels_last_splits), stored and added in the fixed order of the chunk index, so the
    result does not depend on launch configs and a recompute is bitwise equal."""
    (sh, sw), (ph, pw), (dh, dw), _ = _geometry(node)
    O, C, KH, KW = out
    x_cl = KH * KW > 1 and C >= 128
    x = _relayout(L, L.operand(xv), (0, 2, 3, 1), node) if x_cl else L.strided_operand(xv)
    gt = _relayout(L, L.operand(gv), (0, 2, 3, 1), node)
    N, OH, OW = gt.shape[0], gt.shape[1], gt.shape[2]
    Sn, Sr = channels_last_splits(O * C * KH * KW, N, OH, OW)
    NB, R = N // Sn, OH // Sr
    lid = len(L.lvs)

    def part(idx, lo):
        if x_cl:
            a, b, u, v, c, o = idx
        else:
            a, b, o, c, u, v = idx

        def body(nn, r, j):
            n = aff([(a, NB), (nn, 1)])
            i = aff([(b, R), (r, 1)])
            hi = aff([(i, sh), (u, dh)], -ph)
            wi = aff([(j, sw), (v, dw)], -pw)
            xs = lo(x, (n, hi, wi, c), 0.0) if x_cl else lo(x, (n, c, hi, wi), 0.0)
            return xs * lo(gt, (n, i, j, o), 0.0)

        return _chain(L, lid, (NB, R, OW), body)

    pshape = (Sn, Sr) + ((KH, KW, C, O) if x_cl else (O, C, KH, KW))
    p = L.new(pshape, "f", part, (x, gt), heavy=True, node=node)
    p.contract = True
    p.force_mat = True        # read by the ordered sum below: stored, never recomputed per reader

    def total(idx, lo):
        o, c, u, v = idx
        acc = None
        for a in range(Sn):
            for b in range(Sr):
                t = lo(p, (a, b) + ((u, v, c, o) if x_cl else (o, c, u, v)))
                acc = t if acc is None else acc + t
        return acc

    return L.new(tuple(out), "f", total, (p,), node=node)


def _weight_grad_split(L, node, x, gv, S, stride, pad, dil, groups, out, OCg, Cg, N, OH, OW):
    """The split form of ``conv2d_weight_grad`` (see ``weight_grad_splits``): partial sums over row
    chunks of R = OH / S rows, materialized as [S, O, C, KH, KW], then added in order."""
    (sh, sw), (ph, pw), (dh, dw) = stride, pad, dil
    g = L.strided_operand(gv)
    R = OH // S
    lid = len(L.lvs)

    def part(idx, lo):
        s, o, c, u, v = idx

        def body(n, r, j):
            ch = c if groups == 1 else _plus(group_of(o, OCg, Cg), c)
            hi = aff([(s, R * sh), (r, sh), (u, dh)], -ph)
            wi = aff([(j, sw), (v, dw)], -pw)
            return lo(x, (n, ch, hi, wi), 0.0) * lo(g, (n, o, aff([(s, R), (r, 1)]), j), 0.0)

        return _chain(L, lid, (N, R, OW), body)

    p = L.new((S,) + tuple(out), "f", part, (x, g), heavy=True, node=node)
    p.contract = True
    p.force_mat = True        # read S times by the sum below: stored, never recomputed per reader

    def total(idx, lo):
        acc = lo(p, (0,) + tuple(idx))
        for k in range(1, S):
            acc = acc + lo(p, (k,) + tuple(idx))
        return acc

    return L.new(out, "f", total, (p,), node=node)


def _pool_attrs(node):
    a = node.attrs
    k = _pair(a["kernel_size"])
    s = _pair(a.get("stride") or a["kernel_size"])
    p = _pair(a.get("padding", 0))
    d = _pair(a.get("dilation", 1))
    return k, s, p, d


@rule("max_pool2d")
def _max_pool2d(L, node):
    x = L.strided_operand(node.inputs[0])
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = _pool_attrs(node)
    out = L.shape_of(node.output)
    _windows(node, ((sh, ph, dh, kh), (sw, pw, dw, kw)), bool(node.attrs.get("ceil_mode")))
    lid = len(L.lvs)

    def fn(idx, lo):
        *lead, i, j = idx
        u, v = K.axis(f"r{lid}u", kh), K.axis(f"r{lid}v", kw)
        hi = aff([(i, sh), (u, dh)], -ph)
        wi = aff([(j, sw), (v, dw)], -pw)
        return kir.Reduce("max", u, kir.Reduce("max", v, lo(x, tuple(lead) + (hi, wi), -math.inf)))

    lv = L.new(out, "f", fn, (x,), heavy=True, node=node)
    # the gradient's winners kernel of the same pooling can be written by this kernel (Lowering.
    # _pool_winner_pairs): it reads the same input at the same windows
    L.__dict__.setdefault("_pool_fwd", {})[(x.id, _pool_key(node))] = lv
    return lv


def _pool_key(node):
    return _pool_attrs(node) + (bool(node.attrs.get("ceil_mode")),)


def _cell_value(e) -> "kir.Expr":
    """An output cell's index as a number (an axis, or a fixed cell)."""
    if isinstance(e, kir.Axis):
        return K.index(e)
    if isinstance(e, int):
        return K.const(float(e))
    raise NotLowerable("pooling read at a strided output index")


def _window_extent(e, size, s: int, p: int, k: int, include_pad: bool):
    """The number of rows of cell e's window that count in its average, as the kernel computes it:
    the window [e s - p, e s - p + k) clipped to the padded input [-p, size + p), and with
    include_pad False also to the input [0, size). Exact small integers, so one kernel serves every
    image size (shapes03b) and its quotient is the one a table of divisors gave."""
    lo_ = _cell_value(e) * float(s) - float(p)
    hi_ = K.minimum(lo_ + float(k), K.dim(size) + float(p))
    if include_pad:
        return hi_ - lo_
    return K.minimum(hi_, K.dim(size)) - K.maximum(lo_, 0.0)


@rule("avg_pool2d")
def _avg_pool2d(L, node):
    """Sum over the window of the zero padded input, divided per output cell by the window size the
    kernel computes from the cell index and the input size (_window_extent; the reference's formula).
    The input size may be symbolic, and ceil mode is the same window rule with the last window
    allowed past the padded input (its reads there are the pad 0, and the extent clips it)."""
    x = L.strided_operand(node.inputs[0])
    a = node.attrs
    (kh, kw), (sh, sw), (ph, pw), _ = _pool_attrs(node)
    out = L.shape_of(node.output)
    H, W = x.shape[-2:]
    _windows(node, ((sh, ph, 1, kh), (sw, pw, 1, kw)), bool(a.get("ceil_mode")))
    include = bool(a.get("count_include_pad", True))
    over = a.get("divisor_override")
    lid = len(L.lvs)

    def fn(idx, lo):
        *lead, i, j = idx
        u, v = K.axis(f"r{lid}u", kh), K.axis(f"r{lid}v", kw)
        hi = aff([(i, sh), (u, 1)], -ph)
        wi = aff([(j, sw), (v, 1)], -pw)
        s = kir.Reduce("sum", u, kir.Reduce("sum", v, lo(x, tuple(lead) + (hi, wi), 0.0)))
        if over:
            return s / float(over)
        return s / (_window_extent(i, H, sh, ph, kh, include) * _window_extent(j, W, sw, pw, kw, include))

    return L.new(out, "f", fn, (x,), heavy=True, node=node)


def _quotient_plus_one(dim, n: int):
    """Kernel size of ``floor(dim / n) + 1`` (at least 1 for any dim, so a kernel can bind it from
    dim with a window size rule)."""
    from .lower import size_of, window_size
    if isinstance(dim, int):
        return dim // n + 1
    import sympy
    e = sympy.floor(sympy.sympify(str(dim)) / n) + 1
    window_size(e, dim, 1, 1, 1, n)          # (dim + 1 - 0 - 1) // n + 1
    return size_of(e)


def _adaptive_bounds(e, size, q1, n: int):
    """(start, end) of cell e's rows, floor(e size / n) and ceil((e + 1) size / n), with size = n q + r,
    q = q1 - 1 and 0 <= r < n: start = e q + floor(e r / n), end = (e + 1) q + ceil((e + 1) r / n); the
    two small quotients are counts of comparisons (e and r are below n), so no floor is needed."""
    q = K.dim(q1) - 1.0
    r = K.dim(size) - float(n) * q
    ev = _cell_value(e)
    t0, t1 = ev * r, (ev + 1.0) * r
    f0 = K.const(0.0)
    c1 = K.const(0.0)
    for m in range(1, n):
        f0 = f0 + K.where(t0 >= float(m * n), 1.0, 0.0)
    for m in range(0, n):
        c1 = c1 + K.where(t1 > float(m * n), 1.0, 0.0)
    return ev * q + f0, (ev + 1.0) * q + c1


def _adaptive_pass(L, node, x, dim: int, size, ir_size, n: int, out_shape):
    """One axis of adaptive average pooling: out[..., e, ...] = (sum over the input rows r of cell e's
    window) / (its row count), the window [floor(e size / n), ceil((e + 1) size / n)) as a mask over
    every row (its start is not an affine index of a symbolic size)."""
    q1 = _quotient_plus_one(ir_size, n)
    lid = len(L.lvs)

    def fn(idx, lo):
        e = idx[dim]
        r = K.axis(f"r{lid}", size)
        ix = list(idx)
        ix[dim] = r
        s0, s1 = _adaptive_bounds(e, size, q1, n)
        ri = K.index(r)
        inside = (ri >= s0) & (ri < s1)
        # an order free sum (docs/ORDER_FREE_SUM.md): the row kernel's block size follows the reduced
        # length, which a symbolic size buckets, so a plain sum gave the static compile other bits on
        # CUDA (a few elements per output at 5 x 4 inputs); the order free sum has one value for any
        # block size, and it is closer to the exact sum
        tot = kir.Reduce("osum", r, K.where(inside, lo(x, tuple(ix)), 0.0))
        return tot / (s1 - s0)

    lv = L.new(out_shape, "f", fn, (x,), heavy=True, node=node)
    lv.force_mat = True
    return lv


@rule("adaptive_avg_pool2d")
def _adaptive_avg_pool2d(L, node):
    """Output cell (i, j) averages input rows floor(i H / OH) to ceil((i + 1) H / OH) and the same
    columns of W. Two passes, columns then rows, each a sum over the whole axis with the window as
    a mask and one division by its count (_adaptive_pass, an order free sum): the input size may be symbolic, and the
    static compile runs the same kernels (shapes03b). The output size is fixed."""
    x = L.strided_operand(node.inputs[0])
    out = L.shape_of(node.output)
    OH, OW = _ints("adaptive_avg_pool2d output sizes", out[-2:])
    H, W = x.shape[-2:]
    ih, iw = node.inputs[0].type.shape[-2:]
    rank = len(x.shape)
    cols = _adaptive_pass(L, node, x, rank - 1, W, iw, OW, list(x.shape[:-1]) + [OW])
    return _adaptive_pass(L, node, cols, rank - 2, H, ih, OH, list(out))


@rule("max_pool2d_grad")
def _max_pool2d_grad(L, node):
    """x_bar[n, c, h, w] = sum over taps (u, v) whose window (i, j) = ((h + p - u d) / s, ...) is
    exact and in range, of g[n, c, i, j] where x[n, c, h, w] is that window's first maximum in row
    major order.

    Two kernels (2026-11-30): the first writes each window's winner, the index a * kw + b of its first
    maximum (-1 for a window holding a NaN), from the same strided reads as the forward; the second
    gives each input cell the cotangent of the windows whose winner it is, reading that index. The
    winner was computed again inside the cell kernel for every tap of every cell (k * k windows of
    2 k * k loads each, 162 loads per cell at 3 x 3) though only ceil(k / s)^2 windows can contain a
    cell; now each window is decided once. The cell sum is the same sum in the same order, so the
    bits are the old kernel's. POOL_WINNERS False keeps the one kernel form."""
    xv, gv = node.inputs
    x = L.strided_operand(xv)
    g = L.strided_operand(gv)
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = _pool_attrs(node)
    H, W = _ints("max_pool2d input sizes", x.shape[-2:])
    OH, OW = _ints("max_pool2d output sizes", g.shape[-2:])
    out = L.shape_of(node.output)
    BIG = float(kh * kw)
    winners_on = bool(POOL_WINNERS)

    def first_max(lead, hbase, wbase, tag, mx=None):
        """(row major index of the first maximum, -1 for a NaN window) of the window whose top left
        tap reads x at (hbase, wbase) plus (a d, b d). mx: the window's maximum when it is already
        known (the forward pool's value), else its own max over the taps."""
        if mx is None:
            a, b = K.axis(f"{tag}a", kh), K.axis(f"{tag}b", kw)
            xt = lo_x(lead + (aff(hbase + [(a, dh)], hoff_of(hbase)), aff(wbase + [(b, dw)], woff_of(wbase))))
            mx = kir.Reduce("max", a, kir.Reduce("max", b, xt))
        a2, b2 = K.axis(f"{tag}c", kh), K.axis(f"{tag}d", kw)
        xt2 = lo_x(lead + (aff(hbase + [(a2, dh)], hoff_of(hbase)), aff(wbase + [(b2, dw)], woff_of(wbase))))
        # a window holding a NaN has no winner (reference.max_pool2d_taps). The max reduction of the
        # Triton backend drops NaN, so the NaN tap itself says so: -1 is the least index and no tap's
        return kir.Reduce("min", a2, kir.Reduce("min", b2, K.where(
            kir.ne(xt2, xt2), -1.0, K.where(K.eq(xt2, mx), K.index(a2) * float(kw) + K.index(b2), BIG))))

    lo_holder = {}

    def lo_x(idx):
        return lo_holder["lo"](x, idx, -math.inf)

    offs = {}

    def hoff_of(base):
        return offs[id(base)]

    woff_of = hoff_of

    if winners_on:
        lid = len(L.lvs)
        # the forward max pool of this input and window, stored in the input's dtype: its value is
        # each window's maximum, an element of x as it is (Lowering._pool_winner_pairs then has its
        # kernel write the winners too, the maximum computed once)
        fwd = L.__dict__.get("_pool_fwd", {}).get((x.id, _pool_key(node)))
        if not (fwd is not None and fwd.id < len(L.lvs) and L.lvs[fwd.id] is fwd
                and tuple(fwd.shape) == tuple(g.shape) and fwd.fdtype == x.fdtype):
            fwd = None

        def win_fn(idx, lo):
            *lead, i, j = idx
            lo_holder["lo"] = lo
            hb, wb = [(i, sh)], [(j, sw)]
            offs[id(hb)], offs[id(wb)] = -ph, -pw
            mx = None if fwd is None else lo(fwd, tuple(lead) + (i, j))
            return first_max(tuple(lead), hb, wb, f"r{lid}w", mx)

        win = L.new(tuple(g.shape), "f", win_fn, (x,) if fwd is None else (x, fwd), heavy=True, node=node)
        win.force_mat = True
        if L.opts.device == "cuda":
            # the winners are small integers (-1 to kh * kw - 1), exact in 16 bits: half the bytes of
            # a float32 store and of the gradient's reads
            win.fdtype = "bfloat16"
        if fwd is not None:
            L.__dict__.setdefault("_pool_pairs", {})[win.id] = (win, fwd)
        lid = len(L.lvs)

        def fn(idx, lo):
            *lead, h, w = idx
            lead = tuple(lead)
            u, v = K.axis(f"r{lid}u", kh), K.axis(f"r{lid}v", kw)
            # window (i, j) that reads (h, w) at tap (u, v); i = (h + p - u d) / s exactly
            i = aff([(h, 1), (u, -dh)], ph, sh)
            j = aff([(w, 1), (v, -dw)], pw, sw)
            if not isinstance(i, kir.Strided) or not isinstance(j, kir.Strided):
                raise NotLowerable("max_pool2d_grad needs strided window indices")
            mine = K.eq(lo(win, lead + (i, j), -2.0), K.index(u) * float(kw) + K.index(v))
            gij = lo(g, lead + (i, j), 0.0)
            return kir.Reduce("sum", u, kir.Reduce("sum", v, K.where(mine, gij, 0.0)))

        return L.new(out, "f", fn, (g, win), heavy=True, node=node)

    lid = len(L.lvs)

    def fn(idx, lo):
        *lead, h, w = idx
        lead = tuple(lead)
        lo_holder["lo"] = lo
        u, v = K.axis(f"r{lid}u", kh), K.axis(f"r{lid}v", kw)
        # window (i, j) that reads (h, w) at tap (u, v); i = (h + p - u d) / s exactly
        i = aff([(h, 1), (u, -dh)], ph, sh)
        j = aff([(w, 1), (v, -dw)], pw, sw)
        if not isinstance(i, kir.Strided) or not isinstance(j, kir.Strided):
            raise NotLowerable("max_pool2d_grad needs strided window indices")
        # the window's taps (a, b): x[(i s + a d - p), ...] = x[h + (a - u) d, w + (b - v) d]
        hb, wb = [(h, 1), (u, -dh)], [(w, 1), (v, -dw)]
        offs[id(hb)], offs[id(wb)] = 0, 0
        first = first_max(lead, hb, wb, f"r{lid}")
        mine = K.eq(first, K.index(u) * float(kw) + K.index(v))
        gij = lo(g, lead + (i, j), 0.0)
        return kir.Reduce("sum", u, kir.Reduce("sum", v, K.where(mine, gij, 0.0)))

    return L.new(out, "f", fn, (x, g), heavy=True, node=node)
