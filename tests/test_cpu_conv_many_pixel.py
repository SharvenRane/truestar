"""The many pixel tiles of the padded float32 CPU conv (kernel/cpu_shared._convp_ir): 4 output pixels
of a row by 16 output channels per tile, read from a float64 copy of the padded input and a float64
weight copy in blocks of 16 channels (resnet18's layer1 and layer2 3 x 3 convs and its 7 x 7 stem at
batch 1). They must give the bits of the nested sums (channel, kernel row, kernel column, each level
its own float64 accumulator) of the plain loop nests, here numpy's, with infinities, signed zeros
(whole channels of -0.0), subnormal and huge values, pixel and channel tails, strides, dilation and
padding values."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402


def _nested(x, w, s, p, padval, d=1):
    """The plain loop nest in numpy: float64 accumulators, nested level sums, float64 products."""
    NB, Ci, H, W = x.shape
    O, _, KH, KW = w.shape
    OH, OW = (H + 2 * p - d * (KH - 1) - 1) // s + 1, (W + 2 * p - d * (KW - 1) - 1) // s + 1
    xp = np.full((NB, Ci, H + 2 * p + s * OH + d * KH, W + 2 * p + s * OW + d * KW), padval)
    xp[:, :, p:p + H, p:p + W] = x
    a0 = np.zeros((NB, O, OH, OW))
    for c in range(Ci):
        a1 = np.zeros_like(a0)
        for u in range(KH):
            a2 = np.zeros_like(a0)
            for v in range(KW):
                win = xp[:, c, d * u:d * u + s * OH:s, d * v:d * v + s * OW:s][:, None]
                a2 = a2 + win * w[None, :, c, u, v, None, None].astype(np.float64)
            a1 = a1 + a2
        a0 = a0 + a1
    return a0


def _out_last(w):
    """w stored [KH, KW, Ci, O] (output channel contiguous, the compiled programs' GEMM layout)."""
    return np.ascontiguousarray(w.transpose(2, 3, 1, 0)).transpose(3, 2, 0, 1)


def _planted(x):
    """Special values in x, and channel 1 all -0.0 (its products are zeros of either sign)."""
    x = x.copy()
    x.reshape(-1)[:7] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30, -1e-41]
    x[:, 1] = -0.0
    return x


def test_many_pixel_padded_convs_take_the_new_tiles():
    assert (3, 3) in S.CONVP_TAPS and (7, 7) in S.CONVP_TAPS
    assert S.convp_ok(16 * 16, 3, 3)       # layer1
    assert S.convp_ok(8 * 8, 3, 3)         # layer2
    assert S.convp_ok(32 * 32, 7, 7)       # the stem
    assert S.convp_ok(33, 3, 3)
    assert not S.convp_ok(32, 3, 3)        # few pixels: the window copy tiles
    assert not S.convp_ok(256, 5, 5)
    assert not S.convp_ok(256, 1, 1)


# (NB, Ci, H, W, O, K, stride, pad, dilation): layer1 and layer2 like shapes, channel tails (O not a
# multiple of 16, a last block of zero lanes), pixel tails (OW not a multiple of 4), stride 2, two
# images, dilation 2, the stem's class
CASES = [(1, 64, 16, 16, 64, 3, 1, 1, 1),    # layer1
         (1, 24, 8, 8, 40, 3, 1, 1, 1),      # layer2 class, a partial channel block
         (1, 7, 13, 11, 37, 3, 1, 1, 1),     # odd channels and pixels
         (1, 5, 17, 15, 19, 3, 2, 1, 1),     # stride 2, 9 x 8 out
         (2, 3, 12, 9, 17, 3, 1, 2, 2),      # two images, dilation 2, pad 2
         (1, 3, 33, 29, 21, 7, 2, 3, 1),     # the stem's class, 17 x 15 out
         (1, 3, 64, 64, 64, 7, 2, 3, 1),     # resnet18's stem at 64 x 64, 32 x 32 out
         (2, 3, 21, 23, 24, 7, 1, 3, 1),     # 7 x 7 stride 1, two images, 23 columns (8 + 8 + 7)
         (1, 2, 30, 30, 16, 7, 2, 3, 2)]     # 7 x 7 dilation 2


@pytest.mark.parametrize("padval", [0.0, -1.5, 0.1])
@pytest.mark.parametrize("case", CASES)
def test_many_pixel_tiles_give_the_nested_sums_bits(case, padval):
    """padval 0.1 is not a float32: the pixel pair tiles' unfused path, the same bits."""
    NB, Ci, H, W, O, K, s, p, d = case
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    ref = _nested(x, w, s, p, padval, d)
    nan = np.isnan(ref)
    fn = getattr(S, f"conv_pad_{K}x{K}")
    for wv in (w, _out_last(w)):
        c = np.full(ref.shape, 7.0)
        fn(x, wv, c, s, s, p, p, d, d, padval)
        assert np.array_equal(nan, np.isnan(c))
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval, wv.strides)
        if padval != 0.1:
            c = np.full(ref.shape, 7.0)
            getattr(S, f"_convp_run_{K}x{K}")(x, wv, c, s, s, p, p, d, d, padval)
            assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval)


def test_stem_tiles_take_8_pixels_and_a_row_loop():
    """The 7 x 7 tiles: 8 pixels of a row by 16 channels, kernel row 0 then rows 1 to 6 in a loop
    over one row's code (2 x 7 taps of 16 fused multiply adds emitted, not 7 x 7); 3 x 3 keeps 4
    pixels and its rows unrolled."""
    from llvmlite import ir as lir
    assert S._convp_shape(7, 7) == (8, True) and S._convp_shape(3, 3) == (4, False)
    for KH, (P, rl), fmas in ((7, S._convp_shape(7, 7), 2 * 7 * 16), (3, S._convp_shape(3, 3), 9 * 8)):
        m = lir.Module()
        fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 10), "t")
        b = lir.IRBuilder(fn.append_basic_block("e"))
        S._convp_ir(b, list(fn.args), KH, KH, P, S.CONVP_NQ, rowloop=rl)
        b.ret_void()
        text = str(m)
        assert text.count("call <8 x double> @\"llvm.fma.v8f64\"") == fmas, KH
        assert ("convp_rows" in text) == rl


def test_stem_tiles_store_full_tiles_in_c_from_registers():
    """The 8 pixel tiles' direct form: with pc != 0 a full tile stores 16 vectors of 8 pixels (one
    per channel, each 8 by 8 group transposed in registers) at pc + channel * sco; pc == 0 stores
    the tile in pt as the other tiles do. The 7 x 7 tile loop takes it (_convpd_7x7)."""
    from llvmlite import ir as lir
    m = lir.Module()
    fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 12), "t")
    b = lir.IRBuilder(fn.append_basic_block("e"))
    S._convp_ir(b, list(fn.args), 7, 7, 8, S.CONVP_NQ, rowloop=True, direct=True)
    b.ret_void()
    text = str(m)
    direct = text[text.index("convp_direct:"):text.index("convp_tstore:")]
    assert direct.count("store <8 x double>") == 8 * S.CONVP_NQ
    assert direct.count("shufflevector") == 3 * 8 * S.CONVP_NQ        # three rounds of 8 per group
    tstore = text[text.index("convp_tstore:"):text.index("convp_end:")]
    assert tstore.count("store <8 x double>") == 8 * S.CONVP_NQ
    assert callable(S._convpd_7x7) and not hasattr(S, "_convpd_3x3")


@pytest.mark.parametrize("case", [(1, 3, 64, 64, 64, 7, 2, 3, 1), (1, 3, 33, 29, 21, 7, 2, 3, 1)])
def test_stem_tiles_direct_stores_into_strided_results(case):
    """Results in a strided C (pixels 16 bytes apart: the scalar copy) and in a contiguous one (full
    tiles from registers, partial ones through T): the nested sums' bits in both, the other values
    of the strided buffer untouched."""
    NB, Ci, H, W, O, K, s, p, d = case
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    ref = _nested(x, w, s, p, 0.0, d)
    nan = np.isnan(ref)
    big = np.full(ref.shape[:3] + (2 * ref.shape[3],), 7.0)
    for c in (np.full(ref.shape, 7.0), big[..., ::2]):
        S.conv_pad_7x7(x, _out_last(w), c, s, s, p, p, d, d, 0.0)
        assert np.array_equal(nan, np.isnan(c))
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))
    assert (big[..., 1::2] == 7.0).all()


@numba.njit(parallel=True)
def _tiles3(xp, c, wd):
    S._convp_tiles_3x3(xp, c, 1, 1, 1, 1, wd.ctypes.data, wd.strides[0], wd.strides[1], wd.shape[0], False)


def test_many_pixel_tiles_run_in_their_own_function():
    """The tile's channel loop is an internal function that is never inlined (_outlined): inlined
    into the large parallel loop bodies of conv_pad_KxK and conv_blk_KxK, its integer addresses
    were spilled and reloaded at each broadcast load, a different spill set per compile."""
    from llvmlite import ir as lir
    m = lir.Module()
    fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 2), "t")
    b = lir.IRBuilder(fn.append_basic_block("e"))
    seen = []
    for _ in range(2):
        S._outlined(b, "tile_x", 2, lambda fb, a: seen.append(len(a)), fn.args)
    b.ret_void()
    text = str(m)
    assert seen == [2]                                   # one body per module, called twice
    assert text.count('call void @"tile_x"') == 2
    assert 'define internal void @"tile_x"' in text and "noinline" in text
    xp = np.zeros((1, 4, 8, 8))
    wd = np.zeros((1, 4, 9, 16))
    c = np.empty((1, 16, 6, 6))
    _tiles3(xp, c, wd)
    import re
    llvm = next(iter(_tiles3.inspect_llvm().values()))
    assert re.search(r'define internal (fastcc )?void @"?truestar_convp_3x3_4x2', llvm)
    assert re.search(r'call (fastcc )?void @"?truestar_convp_3x3_4x2', llvm)


def test_stem_tiles_propagate_nan_like_the_nested_sums():
    """A NaN input and a NaN weight: the same NaN positions as numpy's nested sums, every other
    result bit for bit (the stem's 7 x 7 stride 2 tiles, a pixel tail)."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((1, 3, 37, 37)).astype(np.float32)
    x[0, 2, 5, 9] = np.nan
    w = rng.standard_normal((21, 3, 7, 7)).astype(np.float32)
    w[3, 1, 2, 2] = np.nan
    ref = _nested(x, w, 2, 3, 0.0)
    nan = np.isnan(ref)
    assert nan.any() and not nan.all()
    c = np.full(ref.shape, 7.0)
    S.conv_pad_7x7(x, _out_last(w), c, 2, 2, 3, 3, 1, 1, 0.0)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))


def test_many_pixel_tiles_keep_zero_signs_out_of_results():
    """An all -0.0 input: every level sum is a zero of either sign, the results the loop nest's."""
    w = np.abs(np.random.default_rng(3).standard_normal((20, 5, 3, 3))).astype(np.float32)
    x = np.full((1, 5, 9, 10), -0.0, np.float32)
    ref = _nested(x, w, 1, 1, 0.0)
    for padval in (0.0, -0.0):
        c = np.full(ref.shape, 7.0)
        S.conv_pad_3x3(x, _out_last(w), c, 1, 1, 1, 1, 1, 1, padval)
        assert np.array_equal(c.view(np.int64), _nested(x, w, 1, 1, padval).view(np.int64))


class _Block(torch.nn.Module):
    """resnet's stem then a BasicBlock with a downsample: 7 x 7 stride 2 conv + bn + relu, conv3x3
    + bn + relu, conv3x3 + bn, 1x1 conv + bn, add, relu."""

    def __init__(self, ci, co, stride):
        super().__init__()
        self.stem = torch.nn.Conv2d(3, ci, 7, 2, 3, bias=False)
        self.bn0 = torch.nn.BatchNorm2d(ci)
        self.conv1 = torch.nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(co)
        self.conv2 = torch.nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(co)
        self.down = torch.nn.Sequential(torch.nn.Conv2d(ci, co, 1, stride, bias=False), torch.nn.BatchNorm2d(co))

    def forward(self, x):
        x = torch.relu(self.bn0(self.stem(x)))
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.down(x))


@pytest.mark.parametrize("ci,co,hw,stride", [(16, 37, 26, 1), (20, 32, 30, 2)])
def test_compiled_block_same_bits_as_the_plain_loop_nests(monkeypatch, ci, co, hw, stride):
    """A compiled stem and resnet block (convolutions fused with batch_norm, add and relu) whose 7 x 7
    and 3 x 3 convolutions take the many pixel tiles (13 x 13 and 15 x 15 output pixels) gives the
    bits of cpu_backend.TILE off (the plain loop nests), and is close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(ci * 100 + co)
    m = _Block(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn0, m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, 3, hw, hw)
    x[0, 1] = -0.0
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-5, atol=1e-5)


def _acc(monkeypatch, acc):
    """The contraction contract of a compiled test: the float64 one (TRUESTAR_CPU_ACC=float64), whose
    tiles these are, or the default float32 one, whose convs take conv_f32_KxK on the same blocks
    (tests/test_cpu_conv_f32.py)."""
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)


def _blocks(w, B=16):
    """w [O, C, 3, 3] stored as the lowering stores it: [ceil(O / B), C, 9, B], zero after O."""
    O, C, KH, KW = w.shape
    nb = -(-O // B)
    b = np.zeros((nb * B, C, KH * KW), w.dtype)
    b[:O] = w.reshape(O, C, KH * KW)
    return np.ascontiguousarray(b.reshape(nb, B, C, KH * KW).transpose(0, 2, 3, 1))


def test_lowering_stores_layer1_and_layer2_like_3x3_weights_in_blocks():
    """A CPU float32 3 x 3 conv of 33 to CPU_BLOCK_PIXELS output pixels keeps its weight in blocks
    (conv_blkd_3x3 then takes the many pixel tiles on float64 blocks): layer2's 64 pixels and
    layer1's 256; more pixels, other kernel sizes, devices and dtypes keep the GEMM layout."""
    from types import SimpleNamespace
    from truestar.compiler import conv_rules as R

    def L(device, out):
        return SimpleNamespace(opts=SimpleNamespace(device=device), shape_of=lambda v: out)
    node = SimpleNamespace(attrs={}, output=SimpleNamespace(name="y"))
    assert R.CPU_BLOCK_PIXELS == 256
    assert R._cpu_many_pixel_blocks(L("cpu", (1, 128, 8, 8)), node, (128, 128, 3, 3))      # layer2
    assert R._cpu_many_pixel_blocks(L("cpu", (2, 40, 7, 5)), node, (40, 9, 3, 3))
    assert R._cpu_many_pixel_blocks(L("cpu", (1, 64, 16, 16)), node, (64, 64, 3, 3))      # layer1
    assert not R._cpu_many_pixel_blocks(L("cpu", (1, 64, 16, 17)), node, (64, 64, 3, 3))  # 272 pixels
    assert not R._cpu_many_pixel_blocks(L("cpu", (1, 64, 4, 8)), node, (64, 64, 3, 3))    # 32 pixels
    assert not R._cpu_many_pixel_blocks(L("cpu", (1, 64, 8, 8)), node, (64, 64, 5, 5))
    # 1 x 1 (a downsample) is stored in blocks too: tests/test_cpu_conv_ds_blocks.py
    assert not R._cpu_many_pixel_blocks(L("cuda", (1, 128, 8, 8)), node, (128, 128, 3, 3))


# (NB, Ci, H, W, O, stride): layer2 like (8 x 8 out, stride 1 and 2), layer1 like (16 x 16 out), a
# partial last block, odd pixels and channels, two images
BLK_CASES = [(1, 128, 8, 8, 128, 1), (1, 64, 16, 16, 128, 2), (1, 13, 9, 7, 41, 1), (2, 5, 11, 6, 23, 2),
             (1, 7, 16, 16, 19, 1), (1, 64, 16, 16, 64, 1)]


def test_widened_blocks_hold_the_float32_values():
    """_widen_blocks: conv_blk_3x3's float64 copy of its weight blocks for the many pixel tiles, every
    value exact (signed zeros, subnormal, huge and infinite values, NaN), in the same layout."""
    rng = np.random.default_rng(3)
    w = rng.standard_normal((41, 13, 3, 3)).astype(np.float32)
    w.reshape(-1)[:7] = [-0.0, 1e-42, -1e-45, 3.4e38, np.inf, -np.inf, np.nan]
    wb = _blocks(w)
    wd = np.full(wb.shape, 7.0)
    S._widen_blocks(wb, wd)
    assert wd.dtype == np.float64 and wd.shape == wb.shape
    assert np.array_equal(wd.view(np.int64), wb.astype(np.float64).view(np.int64))


@numba.njit
def _addresses(n, sizes):
    """Per allocation: numba's own np.empty address and _empty64's, modulo WALIGN, and its size."""
    out = np.empty((n * len(sizes), 3), np.int64)
    keep = []
    for i in range(n):
        for j in range(len(sizes)):
            a = np.empty(sizes[j])
            b = S._empty64(sizes[j])
            out[i * len(sizes) + j, 0] = np.int64(a.ctypes.data) % S.WALIGN
            out[i * len(sizes) + j, 1] = np.int64(b.ctypes.data) % S.WALIGN
            out[i * len(sizes) + j, 2] = b.size
            keep.append(a)
            keep.append(b)
    return out


def test_float64_weight_block_copies_start_at_a_64_byte_boundary():
    """numba aligns its arrays to 32 bytes, so a float64 weight copy of conv_blk_3x3 and
    _convp_run (the many pixel tiles load each tap's 16 weights as two 64 byte vectors), and of
    the pixel pair tiles, started 32 bytes off a cache line in about half of the calls, every
    vector load then split across two lines. The copies come from _empty64 instead: a WALIGN (64) byte boundary for every
    allocation, while numba's own addresses are not all at one."""
    assert S.WALIGN == 64
    sizes = np.array([1, 5, 8, 300, 4103, 36864, 147456])
    out = _addresses(40, sizes)
    assert (out[:, 1] == 0).all()
    assert (out[:, 2] == np.tile(sizes, 40)).all()
    assert (out[:, 0] != 0).any()          # the case the copies guard against does occur
    import inspect
    src = inspect.getsource(S)
    assert "wd = _empty64(nbk * Ci * NT * MB)" in src            # conv_blk_3x3's widened blocks
    assert "wb = _empty64(nbk * Ci * KH * KW * MB)" in src       # _convp_run's block copy
    assert src.count("wc = _empty64(Ci * KH * KW * O)") == 2     # the pixel pair tiles' copies


@pytest.mark.parametrize("padval", [0.0, -1.5, 0.1])
@pytest.mark.parametrize("case", BLK_CASES)
def test_many_pixel_tiles_on_weight_blocks_give_the_nested_sums_bits(case, padval):
    """conv_blk_3x3 of more than 32 pixels: the many pixel tiles on the widened blocks (_widen_blocks)
    (padval 0.1: the weight copied back for conv_pad_3x3), the bits of the nested sums."""
    NB, Ci, H, W, O, s = case
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    ref = _nested(x, w, s, 1, padval)
    nan = np.isnan(ref)
    c = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(x, _blocks(w), c, s, s, 1, 1, 1, 1, padval)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval)
    if padval != 0.1:
        xp = np.full((NB, Ci, (ref.shape[2] - 1) * s + 3, (ref.shape[3] - 1) * s + 3), 9.0)
        S._padcopy(x, xp, 1, 1, padval)
        c = np.full(ref.shape, 7.0)
        wb = _blocks(w)
        S._convp_tiles_3x3(xp, c, s, s, 1, 1, wb.ctypes.data, wb.strides[0], wb.strides[1], wb.shape[0], True)
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval)


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("ci,co,hw,stride", [(24, 40, 8, 1), (16, 37, 14, 2)])
def test_compiled_layer2_block_takes_the_weight_blocks_same_bits(monkeypatch, ci, co, hw, stride, acc):
    """A compiled resnet block of 8 x 8 and 7 x 7 output pixels (its 3 x 3 convs lowered to conv_blkd_3x3
    with the many pixel tiles on float64 blocks; conv_f32_3x3 under the float32 contract) gives the
    bits of cpu_backend.TILE off, and is close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    from test_cpu_conv_channel_lanes import _Block as _Plain
    _acc(monkeypatch, acc)
    want = "conv_blkd_3x3" if acc == "float64" else "conv_f32_3x3"
    torch.manual_seed(ci * 100 + co)
    m = _Plain(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, ci, hw, hw)
    x[0, 1] = -0.0
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            for n in S.need_names(want):
                monkeypatch.delitem(S._REG, n, raising=False)
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    assert any(n in S._REG for n in S.need_names(want))       # the tiled program called the blocked kernel
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-5, atol=1e-5)


def test_few_pixel_block_tiles_prefetch_the_weight_stream():
    """_convo_ir (conv_blk_3x3's few pixel tiles) prefetches each tap's weight line CONVO_PREFETCH
    bytes ahead: a hint only, so the bits stay the nested sums' (the weight block tests)."""
    from llvmlite import ir as lir
    m = lir.Module()
    i64 = lir.IntType(64)
    fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [i64] * 8), "t")
    b = lir.IRBuilder(fn.append_basic_block("e"))
    S._convo_ir(b, list(fn.args), 3, 3, S.CONVO_PIX, S.CONVO_NQ)
    b.ret_void()
    text = str(m)
    assert S.CONVO_PREFETCH == 4096
    assert text.count('call void @"llvm.prefetch') == 9      # one per tap of the channel loop
    assert "4096" in text


@pytest.mark.parametrize("Ci,H,O,s", [(64, 4, 64, 1), (40, 4, 96, 2), (13, 3, 41, 2)])
def test_prefetching_block_tiles_give_the_nested_sums_bits(Ci, H, O, s):
    rng = np.random.default_rng(Ci + H + O)
    x = _planted(rng.standard_normal((1, Ci, H, H)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    ref = _nested(x, w, s, 1, 0.0)
    nan = np.isnan(ref)
    c = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(x, _blocks(w), c, s, s, 1, 1, 1, 1, 0.0)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("ci,co,hw", [(16, 24, 16), (8, 21, 13)])
def test_compiled_layer1_block_takes_the_widened_weight_blocks_same_bits(monkeypatch, ci, co, hw, acc):
    """A compiled resnet block of 16 x 16 and 13 x 13 output pixels (layer1's class, stride 1): its
    3 x 3 convs are lowered to conv_blkd_3x3 (the many pixel tiles on float64 blocks; conv_f32_3x3
    under the float32 contract), not conv_pad_3x3, and give the bits of cpu_backend.TILE off, close
    to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    from test_cpu_conv_channel_lanes import _Block as _Plain
    _acc(monkeypatch, acc)
    want = "conv_blkd_3x3" if acc == "float64" else "conv_f32_3x3"
    torch.manual_seed(ci * 100 + co)
    m = _Plain(ci, co, 1).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, ci, hw, hw)
    x[0, 1] = -0.0
    x[0, 0, 0, :2] = torch.tensor([1e-41, -0.0])
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            for n in S.need_names(want):
                monkeypatch.delitem(S._REG, n, raising=False)
            for n in S.need_names("conv_pad_3x3"):
                monkeypatch.delitem(S._REG, n, raising=False)
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    assert any(n in S._REG for n in S.need_names(want)) and not any(n in S._REG for n in S.need_names("conv_pad_3x3"))
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-5, atol=1e-5)


def test_few_pixel_block_tiles_read_the_padded_copy_at_pixel_offsets():
    """conv_blk_3x3's few pixel tiles (at most 32 output pixels) are _convp_ir's offs form: one int64
    byte offset per pixel into the padded float64 copy (no window copy), the float32 blocks widened
    after each load, and each tap's weight line prefetched CONVO_PREFETCH bytes ahead."""
    from llvmlite import ir as lir
    assert S.CONVP_PIX == S.CONVO_PIX and S.CONVB_MB == 8 * S.CONVP_NQ
    assert callable(S._convpfo_3x3)
    m = lir.Module()
    i64 = lir.IntType(64)
    fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [i64] * 10), "t")
    b = lir.IRBuilder(fn.append_basic_block("e"))
    S._convp_ir(b, list(fn.args), 3, 3, S.CONVP_PIX, S.CONVP_NQ, wf32=True, offs=True)
    b.ret_void()
    text = str(m)
    assert text.count('call void @"llvm.prefetch') == 9      # one per tap of the channel loop
    assert text.count("load i64") == S.CONVP_PIX             # the pixel offsets, once per tile
    assert text.count("fpext <8 x float>") == 9 * S.CONVP_NQ


# (NB, Ci, H, O, stride, pad, padval): layer3 and layer4 like (4 x 4 and 2 x 2 out), stride 2, pixel
# tails (pixels not a multiple of 4, across images), a partial last block, padding values
FEW_CASES = [(1, 64, 4, 64, 1, 1, 0.0), (1, 40, 2, 48, 1, 1, 0.0), (1, 24, 8, 40, 2, 1, -1.5), (2, 13, 3, 41, 1, 1, 0.0),
             (3, 9, 3, 19, 2, 1, -1.5), (1, 11, 3, 23, 1, 2, -1.5), (1, 7, 5, 17, 1, 1, 0.1)]


@pytest.mark.parametrize("case", FEW_CASES)
def test_few_pixel_offset_tiles_give_the_nested_sums_bits(case):
    """The nested sums' bits with infinities, signed zeros (a whole channel of -0.0), subnormal and huge
    values in the input and the weight (padval 0.1: the weight copied back for conv_pad_3x3)."""
    NB, Ci, H, O, s, p, padval = case
    rng = np.random.default_rng(sum(case[:5]))
    x = _planted(rng.standard_normal((NB, Ci, H, H)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    ref = _nested(x, w, s, p, padval)
    assert ref.shape[0] * ref.shape[2] * ref.shape[3] <= 32
    nan = np.isnan(ref)
    c = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(x, _blocks(w), c, s, s, p, p, 1, 1, padval)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), case


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("ci,co,hw,stride", [(24, 40, 4, 1), (16, 37, 8, 2), (12, 33, 2, 1)])
def test_compiled_layer3_block_takes_the_offset_tiles_same_bits(monkeypatch, ci, co, hw, stride, acc):
    """A compiled resnet block of 16 and 4 output pixels (layer3 and layer4's class: its 3 x 3 convs on
    conv_blk_3x3's few pixel offset tiles; conv_f32_3x3's few pixel grid tiles under the float32
    contract) gives the bits of cpu_backend.TILE off, close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    from test_cpu_conv_channel_lanes import _Block as _Plain
    _acc(monkeypatch, acc)
    want = "conv_blk_3x3" if acc == "float64" else "conv_f32_3x3"
    torch.manual_seed(ci * 100 + co)
    m = _Plain(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, ci, hw, hw)
    x[0, 1] = -0.0
    x[0, 0, 0, :2] = torch.tensor([1e-41, -0.0])
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            for n in S.need_names(want):
                monkeypatch.delitem(S._REG, n, raising=False)
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    assert any(n in S._REG for n in S.need_names(want))
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-5, atol=1e-5)
