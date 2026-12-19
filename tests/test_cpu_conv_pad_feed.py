"""Padded feeds (compiler/lower.Lowering._pad_feeds): a CPU float32 3 x 3 conv on weight blocks (the
many pixel tiles of kernel/cpu_shared.conv_blkd_3x3, the few pixel tiles of conv_blk_3x3) reads its input as a padded float64
copy that the kernel computing that input stores next to its float32 output (kernel/cpu_backend
padded_feed), instead of copying it itself on every call. The copy must hold exactly the float32
values widened with a zero border, the conv on it must give the nested sums' bits, and compiled
resnet blocks (with and without a downsample, stride 1 and 2, after a max pool) must keep the bits
of cpu_backend.TILE off and of the program without padded feeds, the float32 output still right for
its other readers (the residual add, the downsample). Under the float32 contract (the default) the
feed is a float32 padded copy, read in place by conv_f32_3x3 and conv_f32_1x1 at any number of
output pixels; TRUESTAR_CPU_ACC=float64 keeps the float64 feeds of the tiles above."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as CB  # noqa: E402
from truestar.kernel import cpu_shared as S  # noqa: E402
from test_cpu_conv_many_pixel import BLK_CASES, _blocks, _nested, _planted  # noqa: E402
from test_cpu_tiles import same_as_old  # noqa: E402

SPECIAL = np.array([np.inf, -np.inf, np.nan, -0.0, 1e-40, -1e-45, 3e38, 0.5], np.float32)


def _feed_kernel(C, H, W, ph, pw, dtype="float64"):
    x, s = K.buffer("x", (1, C, H, W)), K.buffer("s", (C,))
    n, c, i, j = K.axis("n", 1), K.axis("c", C), K.axis("i", H), K.axis("j", W)
    main = K.output("y", (n, c, i, j), K.relu(x[n, c, i, j] * s[c] + 0.25), "float32")
    return main, CB.padded_feed(main, "yp", ph, pw, dtype=dtype)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("C,H,W,ph,pw", [(3, 5, 7, 1, 1), (2, 4, 4, 2, 1)])
def test_padded_feed_stores_the_float32_values_widened(monkeypatch, C, H, W, ph, pw, dtype):
    """The kernel with a padded feed writes the copy in the row loop of its float32 output (one loop
    nest): every float32 value widened (signed zeros, subnormals, infinities, NaN as the canonical
    float64 NaN), 0.0 on the border, and the float32 output of the kernel without the feed. The
    float32 contract's feed (float32) holds the float32 values themselves, NaN the canonical one."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    main, side = _feed_kernel(C, H, W, ph, pw, dtype)
    assert side is not None and side.dtype == dtype and side.shape == (1, C, H + 2 * ph, W + 2 * pw)
    k = K.kernel("feed", [main, side])
    assert CB.padded_feed_of(K.canonicalize(k)[0]) is not None
    f = K.compile(k, "cpu")
    assert f.art.source.count("numba.prange(") == 1, f.art.source
    plain = K.compile(K.kernel("plain", [main]), "cpu")
    rng = np.random.default_rng(C * 10 + H)
    x = rng.standard_normal((1, C, H, W)).astype(np.float32)
    x.reshape(-1)[:len(SPECIAL)] = SPECIAL
    s = rng.standard_normal(C).astype(np.float32)
    s[0] = -1.0
    xt, st = torch.from_numpy(x), torch.from_numpy(s)
    got = f(x=xt, s=st)
    y, yp = got["y"], got["yp"]
    y0 = plain(x=xt, s=st)
    assert torch.equal(y.view(torch.int32), y0.view(torch.int32))
    want = np.zeros(yp.shape, dtype)
    want[:, :, ph:ph + H, pw:pw + W] = y.numpy().astype(dtype)
    iv = np.int64 if dtype == "float64" else np.int32
    assert np.array_equal(yp.numpy().view(iv), want.view(iv))
    assert np.isnan(yp.numpy()).any()


FEW_CASES = [(1, 128, 4, 4, 256, 1), (1, 64, 8, 8, 128, 2), (1, 256, 2, 2, 512, 1), (2, 9, 3, 5, 40, 1)]


@pytest.mark.parametrize("case", FEW_CASES)
def test_few_pixel_tiles_on_a_padded_feed_give_the_nested_sums_bits(case):
    """conv_blk_3x3 (float32 blocks, at most 32 output pixels) on a float64 padded copy without
    padding: the bits of the nested sums and of conv_blk_3x3 copying the float32 input itself."""
    NB, Ci, H, W, O, s = case
    rng = np.random.default_rng(sum(case) + 9)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    wb = _blocks(w)
    ref = _nested(x, w, s, 1, 0.0)
    assert NB * ref.shape[2] * ref.shape[3] <= 32
    xp = np.zeros((NB, Ci, H + 2, W + 2))
    xp[:, :, 1:-1, 1:-1] = x
    c = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(xp, wb, c, s, s, 0, 0, 1, 1, 0.0)
    c32 = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(x, wb, c32, s, s, 1, 1, 1, 1, 0.0)
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), case
    assert np.array_equal(c.view(np.int64), c32.view(np.int64))


@pytest.mark.parametrize("case", BLK_CASES)
def test_tiles_on_a_padded_feed_give_the_nested_sums_bits(case):
    """conv_blkd_3x3 on a float64 padded copy without padding (the feed's layout, its zero border
    one pixel wide) reads it in place: the bits of the nested sums of the float32 input and of
    conv_blkd_3x3 copying the float32 input itself."""
    NB, Ci, H, W, O, s = case
    rng = np.random.default_rng(sum(case) + 5)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    wd = _blocks(w).astype(np.float64)
    ref = _nested(x, w, s, 1, 0.0)
    xp = np.zeros((NB, Ci, H + 2, W + 2))
    xp[:, :, 1:-1, 1:-1] = x
    c = np.full(ref.shape, 7.0)
    S.conv_blkd_3x3(xp, wd, c, s, s, 0, 0, 1, 1, 0.0)
    c32 = np.full(ref.shape, 7.0)
    S.conv_blkd_3x3(x, wd, c32, s, s, 1, 1, 1, 1, 0.0)
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), case
    assert np.array_equal(c.view(np.int64), c32.view(np.int64))


class _Basic(torch.nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(co)
        self.conv2 = torch.nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(co)
        self.down = None
        if stride != 1 or ci != co:
            self.down = torch.nn.Sequential(torch.nn.Conv2d(ci, co, 1, stride, bias=False), torch.nn.BatchNorm2d(co))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + (x if self.down is None else self.down(x)))


class _Net(torch.nn.Module):
    """A resnet stem, max pool and blocks: none, a stride 2 one with a downsample, none; deep: two
    more stride 2 blocks and one without a downsample (resnet18's layer3 and layer4 at batch 1:
    the few pixel tiles of conv_blk_3x3 on float32 blocks)."""

    def __init__(self, c, deep=False):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, c, 7, 2, 3, bias=False)
        self.bn = torch.nn.BatchNorm2d(c)
        self.pool = torch.nn.MaxPool2d(3, 2, 1)
        blocks = [_Basic(c, c, 1), _Basic(c, 2 * c, 2), _Basic(2 * c, 2 * c, 1)]
        if deep:
            blocks += [_Basic(2 * c, 4 * c, 2), _Basic(4 * c, 8 * c, 2), _Basic(8 * c, 8 * c, 1)]
        self.blocks = torch.nn.Sequential(*blocks)

    def forward(self, x):
        return self.blocks(self.pool(torch.relu(self.bn(self.conv(x)))))


def _net(c, seed, deep=False):
    torch.manual_seed(seed)
    m = _Net(c, deep).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
    return m


def _acc(monkeypatch, acc):
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)


def _feeds(cp):
    return [st for st in cp.plan.steps if getattr(getattr(st, "spec", None), "pad_feed", None) is not None]


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("c,hw,deep,feeds", [(10, 64, True, 12), (7, 48, False, 6)])
def test_resnet_blocks_read_padded_feeds_with_the_same_bits(monkeypatch, c, hw, deep, feeds, acc):
    """Every 3 x 3 conv of the many pixel tiles (16 x 16 to 6 x 6 outputs) and of the few pixel
    tiles (4 x 4, 2 x 2) reads a padded feed: the max pool's, each block's first conv's (bn, relu),
    each block's output (bn, add, relu; also read by the next residual add and the stride 2
    downsample). The outputs keep the bits of the plain loop nests and of the
    program without feeds, on clean inputs and on inputs with infinities, NaN, -0.0 and subnormals."""
    from truestar import ir
    from truestar.compiler import compile_program
    _acc(monkeypatch, acc)
    m = _net(c, c * 100 + hw, deep)
    x = torch.randn(1, 3, hw, hw)
    x[0, 0, 0, :3] = torch.tensor([-0.0, 1e-41, -1e-44])
    x[0, 1] = -0.0
    xs = x.clone()
    xs[0, 2, 5, 7:11] = torch.tensor([float("inf"), float("nan"), -float("inf"), 3e38])
    md = copy.deepcopy(m).double()
    prog = ir.import_module(md, (x.double(),))
    outs, nfeed = {}, {}
    for name, env in (("tile0", {"truestar.kernel.cpu_backend.TILE": False}), ("off", {"truestar.compiler.lower.CPU_PAD_FEED": False}), ("on", {})):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
        monkeypatch.setattr("truestar.compiler.lower.CPU_PAD_FEED", True)
        for k, v in env.items():
            monkeypatch.setattr(k, v)
        K.clear_memory_cache()      # load the kernels again: their imports register what they call
        cp = compile_program(prog, "cpu", "float32")
        nfeed[name] = len(_feeds(cp))
        a = cp([x])[0]
        monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        b = cp([xs])[0]
        monkeypatch.delenv("TRUESTAR_VERIFY")
        outs[name] = (a, b)
        if name == "on":
            for st in _feeds(cp):
                assert len(st.outs) == 2 and st.out_dtypes[1] == getattr(torch, acc)
                assert CB.padded_feed_of(K.canonicalize(st.spec.kernel)[0]) is not None
                assert st.ck.art.source.count("numba.prange(") == 1     # the copy in the output's row loop
    assert nfeed == {"tile0": 0, "off": 0, "on": feeds}
    for name in ("off", "tile0"):
        assert torch.equal(outs["on"][0].view(torch.int32), outs[name][0].view(torch.int32)), name
    assert torch.equal(outs["on"][1].view(torch.int32), outs["off"][1].view(torch.int32))
    assert same_as_old(outs["tile0"][1], outs["on"][1])
    assert torch.isnan(outs["on"][1]).any()
    with torch.no_grad():
        ref = md(x.double())
    assert torch.allclose(outs["on"][0].double(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("acc,feeds", [("float64", 2), ("float32", 6)])
def test_no_padded_feed_with_checks_or_the_switch_off(monkeypatch, acc, feeds):
    """Compiled in checks and lower.CPU_PAD_FEED off keep the conv's own padded copy."""
    from truestar import ir
    from truestar.compiler import compile_program
    _acc(monkeypatch, acc)
    m = _net(6, 3)
    # b1 at 10 x 10: two feeds; b2, b3 at 5 x 5, 25 pixels, 12 channels: no weight blocks under the
    # float64 contract, four more feeds under the float32 one (every 3 x 3 conv on float32 blocks)
    x = torch.randn(1, 3, 40, 40)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    assert len(_feeds(compile_program(prog, "cpu", "float32"))) == feeds
    assert _feeds(compile_program(prog, "cpu", "float32", sentinels="nan")) == []
    monkeypatch.setattr("truestar.compiler.lower.CPU_PAD_FEED", False)
    assert _feeds(compile_program(prog, "cpu", "float32")) == []
