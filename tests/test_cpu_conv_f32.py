"""The float32 contract's convolution tiles (kernel/cpu_shared.py conv_f32_KxK, _conv32_ir): each
output one float32 accumulator from +0.0, one fused multiply add per product in increasing order
of the flattened (input channel, kernel row, kernel column) index, 16 output channels per vector of
float32 lanes, read from the lowering's float32 weight blocks (compiler/conv_rules._cpu_acc32_blocks).
Their results must be bitwise those of tests/cpu_acc_ref.py (exact rational arithmetic) and of the
plain loop nests (cpu_backend.TILE off), with pixel and channel tails, strides, dilation, padding
values, two images, a strided input, special values (inf, -0.0, subnormal, NaN, huge) and 1, 2 and
3 threads; compiled programs (a stem, resnet blocks) take them."""

import copy
import os
import tempfile

import pytest

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
numba = pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import cpu_acc_ref as R  # noqa: E402
from truestar.kernel import cpu_shared as S  # noqa: E402


def _blocks(w, B=16):
    """w [O, C, KH, KW] as the lowering stores it: [ceil(O / B), C, KH KW, B], zero after O."""
    O, C, KH, KW = w.shape
    nb = -(-O // B)
    b = np.zeros((nb * B, C, KH * KW), w.dtype)
    b[:O] = w.reshape(O, C, KH * KW)
    return np.ascontiguousarray(b.reshape(nb, B, C, KH * KW).transpose(0, 2, 3, 1))


def _ref(x, w, s, p, d, padval=0.0):
    """The float32 contract in exact arithmetic (cpu_acc_ref.dot32), padval outside the input."""
    if padval == 0.0:
        return R.conv2d(x, w, s, p, d)
    NB, C, H, W = x.shape
    O, _, KH, KW = w.shape
    OH, OW = (H + 2 * p - d * (KH - 1) - 1) // s + 1, (W + 2 * p - d * (KW - 1) - 1) // s + 1
    out = np.zeros((NB, O, OH, OW), np.float32)
    for n in range(NB):
        for o in range(O):
            for i in range(OH):
                for j in range(OW):
                    xs, ws = [], []
                    for c in range(C):
                        for u in range(KH):
                            for v in range(KW):
                                h, ww = i * s + u * d - p, j * s + v * d - p
                                xs.append(x[n, c, h, ww] if 0 <= h < H and 0 <= ww < W else padval)
                                ws.append(w[o, c, u, v])
                    out[n, o, i, j] = R.dot32(xs, ws)
    return out


def _planted(x, nan=False):
    """Special values in x and channel 1 all -0.0 (its products are zeros of either sign)."""
    x = x.copy()
    vals = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30, -1e-41] + ([np.nan] if nan else [])
    x.reshape(-1)[:len(vals)] = vals
    if x.shape[1] > 1:
        x[:, 1] = -0.0
    return x


def _out(x, w, s, p, d):
    NB, _, H, W = x.shape
    KH, KW = w.shape[2:]
    return (NB, w.shape[0], (H + 2 * p - d * (KH - 1) - 1) // s + 1, (W + 2 * p - d * (KW - 1) - 1) // s + 1)


def test_tiles_are_float32_vectors_one_fma_per_tap_and_lane():
    """_conv32_ir: P NQ fused multiply adds on 16 float32 lanes per tap, no float64 and no add
    outside the fused ones (no level sums), the pixel offsets loaded once (the offset form) or none
    (the grid form); the few pixel forms prefetch each tap's weight lines."""
    from llvmlite import ir as lir
    assert S.CONV32_MB == 16 and S.CONV32_NQ == 2 and S.CONV32_TAPS == ((1, 1), (3, 3), (7, 7))
    for KH, P, pf in ((3, 8, False), (7, 8, False), (1, 4, True), (3, 4, True)):
        m = lir.Module()
        fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 10), "t")
        b = lir.IRBuilder(fn.append_basic_block("e"))
        S._conv32_ir(b, list(fn.args), KH, KH, P, S.CONV32_NQ, pf)
        b.ret_void()
        text = str(m)
        assert text.count('call <16 x float> @"llvm.fma.v16f32"') == KH * KH * P * S.CONV32_NQ
        assert "double" not in text and "fadd" not in text and "fpext" not in text
        assert text.count("load i64") == P
        assert text.count('call void @"llvm.prefetch') == (KH * KH * S.CONV32_NQ if pf else 0)
    for KH, (L, R, pf) in ((3, S.CONV32_GRIDS[0]), (7, S.CONV32_GRIDS[0]), (3, S.CONV32_GRIDS[1]), (1, S.CONV32_GRIDS[2])):
        # the grid form: no pixel offsets, every broadcast address a row base plus a constant
        m = lir.Module()
        fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 10), "t")
        b = lir.IRBuilder(fn.append_basic_block("e"))
        S._conv32_ir(b, list(fn.args), KH, KH, L * R, S.CONV32_NQ, pf, (L, R, 8))
        b.ret_void()
        text = str(m)
        assert text.count('call <16 x float> @"llvm.fma.v16f32"') == KH * KH * L * R * S.CONV32_NQ
        assert "double" not in text and "fadd" not in text and "load i64" not in text
        assert callable(getattr(S, f"_conv32_{KH}x{KH}_g{L}x{R}s2"))
    # the 8 column grid's direct store: per block 16 channel vectors of 8 widened pixels into C
    m = lir.Module()
    fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [lir.IntType(64)] * 12), "t")
    b = lir.IRBuilder(fn.append_basic_block("e"))
    S._conv32_ir(b, list(fn.args), 3, 3, 8, S.CONV32_NQ, False, (8, 1, 4), True)
    b.ret_void()
    text = str(m)
    assert text.count("store <8 x double>") == 16 * S.CONV32_NQ
    assert text.count("store <16 x float>") == 8 * S.CONV32_NQ      # the other branch: pt


# (NB, Ci, H, W, O, K, stride, pad, dilation): channel tails (O not a multiple of 16 or 32, an odd
# number of blocks), pixel tails (not a multiple of 8 or 4, across two images), stride 2, dilation
# 2, the stem's class, 1 x 1 with stride, few pixel convs (4 and 16 pixels: the prefetching tiles)
CASES = [(1, 5, 9, 7, 19, 3, 1, 1, 1),
         (1, 7, 13, 11, 37, 3, 1, 1, 1),
         (1, 5, 17, 15, 48, 3, 2, 1, 1),
         (2, 3, 12, 9, 17, 3, 1, 2, 2),
         (1, 3, 15, 13, 21, 7, 2, 3, 1),
         (2, 2, 9, 11, 16, 7, 1, 3, 1),
         (2, 6, 7, 6, 40, 1, 2, 0, 1),
         (1, 9, 5, 5, 33, 1, 1, 0, 1),
         (1, 7, 4, 4, 33, 3, 1, 1, 1),
         (1, 4, 3, 3, 17, 3, 2, 1, 1),
         (3, 4, 3, 3, 20, 3, 2, 1, 1)]


@pytest.mark.parametrize("case", CASES)
def test_tiles_give_the_contract_bits(case):
    NB, Ci, H, W, O, K, s, p, d = case
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    want = _ref(x, w, s, p, d)
    c = np.full(_out(x, w, s, p, d), 7.0)
    getattr(S, f"conv_f32_{K}x{K}")(x, _blocks(w), c, s, s, p, p, d, d, 0.0)
    assert R.same_bits(c.astype(np.float32), want), case
    assert np.array_equal(c, c.astype(np.float32).astype(np.float64), equal_nan=True)   # float32 values


@pytest.mark.parametrize("padval", [-1.5, 0.75])
@pytest.mark.parametrize("case", [CASES[0], CASES[3], CASES[4], CASES[9]])
def test_tiles_take_the_pad_value_as_the_contract_does(case, padval):
    NB, Ci, H, W, O, K, s, p, d = case
    rng = np.random.default_rng(sum(case) + 1)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    c = np.full(_out(x, w, s, p, d), 7.0)
    getattr(S, f"conv_f32_{K}x{K}")(x, _blocks(w), c, s, s, p, p, d, d, padval)
    assert R.same_bits(c.astype(np.float32), _ref(x, w, s, p, d, padval)), case


def test_nan_and_order_sensitive_sums():
    """A NaN input poisons its outputs alone; sums whose float32 value depends on the order (1 then
    many half ulps) follow the flattened order, not the nested sums of the float64 contract."""
    T = 2.0 ** -24
    x = np.zeros((1, 2, 3, 3), np.float32)
    x[0, 0] = 1.0
    x[0, 1] = T
    w = np.ones((17, 2, 3, 3), np.float32)
    w[3, 0] = 0.0
    w[3, 0, 0, 0] = 1.0
    c = np.full((1, 17, 1, 1), 7.0)
    S.conv_f32_3x3(x, _blocks(w), c, 1, 1, 0, 0, 1, 1, 0.0)
    want = R.conv2d(x, w)
    assert R.same_bits(c.astype(np.float32), want)
    assert float(c[0, 3, 0, 0]) == 1.0          # 1 + 9 T, each half ulp rounded away
    xn = _planted(np.random.default_rng(3).standard_normal((1, 5, 9, 8)).astype(np.float32), nan=True)
    wn = np.random.default_rng(4).standard_normal((21, 5, 3, 3)).astype(np.float32)
    c = np.full((1, 21, 9, 8), 7.0)
    S.conv_f32_3x3(xn, _blocks(wn), c, 1, 1, 1, 1, 1, 1, 0.0)
    assert R.same_bits(c.astype(np.float32), R.conv2d(xn, wn, 1, 1))


@pytest.mark.parametrize("threads", [1, 2, 3])
def test_layer_shapes_same_bits_as_the_loop_nest_at_any_thread_count(threads):
    """resnet18 like shapes (layer1 many pixels, layer3 and layer4 few pixels, a stride 2 downsample,
    the stem) against the contract's loop nest on the same blocks (_conv32_loops), a strided input
    (a view of every other column) included."""
    old = numba.get_num_threads()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    try:
        rng = np.random.default_rng(threads)
        for NB, Ci, H, O, K, s, p in ((1, 64, 16, 64, 3, 1, 1), (1, 128, 4, 256, 3, 1, 1), (1, 256, 2, 512, 3, 1, 1),
                                      (1, 64, 16, 128, 1, 2, 0), (1, 3, 32, 64, 7, 2, 3)):
            x = _planted(rng.standard_normal((NB, Ci, H, H)).astype(np.float32))
            w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
            wb = _blocks(w)
            for xv in (x, np.repeat(x, 2, axis=3)[:, :, :, ::2]):
                assert xv.strides[3] in (4, 8)
                c = np.full(_out(x, w, s, p, 1), 7.0)
                getattr(S, f"conv_f32_{K}x{K}")(xv, wb, c, s, s, p, p, 1, 1, 0.0)
                ref = np.full(c.shape, 7.0)
                S._conv32_loops(xv, wb, ref, K, K, s, s, p, p, 1, 1, 0.0)
                assert R.same_bits(c.astype(np.float32), ref.astype(np.float32)), (Ci, H, O, K)
    finally:
        numba.set_num_threads(old)


def test_a_padded_feed_window_reads_from_inside_the_buffer():
    """A negative padding (compiler/lower.py _pad_feeds: a padded buffer wider than this conv's
    window) starts the window -ph rows and -pw columns in: the bits of the conv on the inner part."""
    rng = np.random.default_rng(9)
    x = rng.standard_normal((1, 6, 9, 9)).astype(np.float32)
    w = rng.standard_normal((20, 6, 1, 1)).astype(np.float32)
    xp = np.zeros((1, 6, 11, 11), np.float32)
    xp[:, :, 1:10, 1:10] = x
    c = np.full((1, 20, 5, 5), 7.0)
    S.conv_f32_1x1(xp, _blocks(w), c, 2, 2, -1, -1, 1, 1, 0.0)
    assert R.same_bits(c.astype(np.float32), R.conv2d(x, w, 2))


class _Block(torch.nn.Module):
    """A stem and a resnet basic block with a stride 2 downsample (bn, add, relu fused around them)."""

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


@pytest.mark.parametrize("ci,co,hw,stride", [(16, 37, 26, 1), (20, 32, 18, 2), (24, 48, 10, 2)])
def test_compiled_blocks_take_the_tiles_same_bits_as_the_loop_nests(monkeypatch, ci, co, hw, stride):
    """A compiled stem and resnet block (13 x 13, 9 x 9 and 5 x 5 pixels; 3 x 3 pixels after the
    stride) takes conv_f32_7x7, conv_f32_3x3 and conv_f32_1x1 and gives the bits of
    cpu_backend.TILE off (the contract's plain loop nests), close to float64."""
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
    x[0, 0, 0, :2] = torch.tensor([1e-41, -0.0])
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            for k in ("conv_f32_7x7", "conv_f32_3x3", "conv_f32_1x1"):
                monkeypatch.delitem(S._REG, k, raising=False)
            # a kernel this process already loaded (an earlier test in the same xdist worker, or this
            # test run twice) is reused without calling cpu_shared.need again, so the entries above
            # would stay deleted: forget the loaded kernels, and the tiled compile registers them
            from truestar.kernel import compiler as KC
            KC.clear_memory_cache()
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    for k in ("conv_f32_7x7", "conv_f32_3x3", "conv_f32_1x1"):
        assert k in S._REG, k
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-4, atol=1e-4)


def test_compiled_conv_is_the_contract_bits(monkeypatch):
    """A compiled lone 3 x 3 conv (its output the contraction, rounded to float32) is bitwise the
    exact reference, under the tiles."""
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(5)
    m = torch.nn.Conv2d(6, 21, 3, 1, 1, bias=False).eval()
    x = torch.randn(1, 6, 9, 7)
    x[0, 0, 0, :3] = torch.tensor([1e-41, -0.0, 3e38])
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    monkeypatch.delitem(S._REG, "conv_f32_3x3", raising=False)
    cp = compile_program(ir.import_module(copy.deepcopy(m).double(), (x.double(),)), "cpu", "float32")
    y = cp([x])[0]
    assert "conv_f32_3x3" in S._REG
    want = R.conv2d(x.numpy(), m.weight.detach().numpy(), 1, 1)
    assert R.same_bits(y.numpy(), want)


# (NB, Ci, H, W, O, KH, KW, stride, pad, dilation): kernel sizes without a conv_f32_KxK entry (3 x 2,
# 5 x 5, 2 x 4), the entries' sizes, stride 3 (the loop nest), channel and pixel tails
WCASES = [(1, 5, 9, 7, 19, 3, 2, 1, 1, 1),
          (2, 3, 11, 10, 33, 5, 5, 1, 2, 1),
          (1, 4, 12, 13, 17, 2, 4, 2, 1, 1),
          (1, 6, 10, 9, 21, 3, 3, 3, 1, 1),
          (1, 7, 8, 8, 40, 3, 3, 1, 2, 2),
          (2, 9, 5, 6, 16, 1, 1, 2, 0, 1)]


@pytest.mark.parametrize("threads", [1, 2, 3])
@pytest.mark.parametrize("case", WCASES)
def test_any_kernel_size_from_the_plain_weight_gives_the_contract_bits(case, threads):
    """conv_f32_w: a plain [O, C, KH, KW] weight, contiguous or a strided view (out channels last),
    blocked per call, gives the exact reference's bits at 1, 2 and 3 threads."""
    NB, Ci, H, W, O, KH, KW, s, p, d = case
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, KH, KW)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    want = R.conv2d(x, w, s, p, d)
    old = numba.get_num_threads()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    try:
        for wv in (w, np.ascontiguousarray(w.transpose(1, 2, 3, 0)).transpose(3, 0, 1, 2)):
            c = np.full(_out(x, w, s, p, d), 7.0)
            S.conv_f32_w(x, wv, c, s, s, p, p, d, d, 0.0)
            assert R.same_bits(c.astype(np.float32), want), (case, wv.strides)
    finally:
        numba.set_num_threads(old)


def test_compiled_conv_of_another_kernel_size_takes_the_plain_weight_tile(monkeypatch):
    """A compiled 5 x 3 conv (no weight blocks for it) takes conv_f32_w under the tiles and gives
    the exact reference's bits, those of cpu_backend.TILE off."""
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(6)
    m = torch.nn.Conv2d(5, 19, (5, 3), 1, (2, 1), bias=False).eval()
    x = torch.randn(1, 5, 11, 9)
    x[0, 0, 0, :3] = torch.tensor([1e-41, -0.0, 3e38])
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        monkeypatch.delitem(S._REG, "conv_f32_w", raising=False)
        outs.append(compile_program(prog, "cpu", "float32")([x])[0])
        assert ("conv_f32_w" in S._REG) == (tile == "1")
    want = R.conv2d(x.numpy(), m.weight.detach().numpy(), 1, (2, 1))
    for y in outs:
        assert R.same_bits(y.numpy(), want)


def _order_planted(K):
    """Two images, two input channels, a K x K kernel of ones, one output pixel each. Image 0:
    tap (c, u, v) = (0, 0, 0) is 2^60, (0, 0, 1) is -2^60, (1, 0, 0) and (0, 1, 0) are 1. The
    contract's (c, u, v) order cancels the big pair first and gives 2; channel innermost (u, v, c),
    as an im2col over channels last orders it, puts (1, 0, 0) between them (1 is lost: 1), and so
    does the column before the row (c, v, u) with (0, 1, 0). Image 1: 1 then 2^-24 at (0, 0, 1)
    and (0, 1, 0): the float32 accumulator ties to even twice (1), the float64 contract keeps
    1 + 2^-23."""
    P, T = 2.0 ** 60, 2.0 ** -24
    x = np.zeros((2, 2, K, K), np.float32)
    x[0, 0, 0, 0], x[0, 0, 0, 1], x[0, 1, 0, 0], x[0, 0, 1, 0] = P, -P, 1.0, 1.0
    x[1, 0, 0, 0], x[1, 0, 0, 1], x[1, 0, 1, 0] = 1.0, T, T
    return x, np.ones((17, 2, K, K), np.float32)


def _ordered(x, perm):
    """The float32 contract's sum of the one output pixel with the taps in another order: perm of
    the axes (c, u, v) of x (w is all ones)."""
    t = np.transpose(x, (0,) + tuple(1 + p for p in perm)).reshape(x.shape[0], -1)
    return np.array([R.dot32(row, np.ones_like(row)) for row in t], np.float32)


@pytest.mark.parametrize("K", [2, 3])
def test_tiles_pin_the_flat_channel_row_column_order(K):
    """The tiles' order is (c, u, v) with one float32 accumulator: on planted taps, (u, v, c),
    (c, v, u), the reversed order and the float64 contract each give other bits, and the tiles
    give the contract's."""
    x, w = _order_planted(K)
    want = R.conv2d(x, w)
    assert want[:, 0, 0, 0].tolist() == [2.0, 1.0]
    for perm in ((1, 2, 0), (0, 2, 1)):
        assert _ordered(x, perm).tolist()[0] == 1.0, perm
    rev = np.array([R.dot32(row[::-1], np.ones_like(row)) for row in x.reshape(2, -1)], np.float32)
    assert rev[1] != 1.0
    assert float(R.conv2d(x, w, contract="float64")[1, 0, 0, 0]) == 1.0 + 2.0 ** -23
    forms = [lambda c: S.conv_f32_w(x, w, c, 1, 1, 0, 0, 1, 1, 0.0)]
    if K == 3:
        forms.append(lambda c: S.conv_f32_3x3(x, _blocks(w), c, 1, 1, 0, 0, 1, 1, 0.0))
    for run in forms:
        c = np.full((2, 17, 1, 1), 7.0)
        run(c)
        assert R.same_bits(c.astype(np.float32), want)
