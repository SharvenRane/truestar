"""CPU conv kernels of resnet18 at batch 1 made faster without a changed bit (kernel/cpu_shared.py):

* the padded pixel pair tiles on images of 256 output pixels or more run PAIR_GROUP pairs per task
  and store each channel's pixels side by side after the tiles (pair_group), where a pair's 32
  stores 2 KiB or more apart kept evicting each other (the stem, 7 x 7 stride 2 on 64 x 64);
* the channel lane tiles' float64 window copy counts each pixel's block and lane along its loops
  (_wincopy) instead of six integer divisions per element;
* the first kernel row's level sum skips its add to 0.0 (_row_sum): only a zero's sign differs,
  which the channel sum absorbs.

Each must give the bits of the nested sums (channel, kernel row, kernel column, each level its own
float64 accumulator) of the plain loop nests, here numpy's, with infinities, signed zeros (whole
channels of -0.0, so level sums of -0.0), subnormal and huge values."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402


def _nested(x, w, s, p, padval):
    """The plain loop nest in numpy: float64 accumulators, nested level sums, float64 products."""
    NB, Ci, H, W = x.shape
    O, _, KH, KW = w.shape
    OH, OW = (H + 2 * p - KH) // s + 1, (W + 2 * p - KW) // s + 1
    xp = np.full((NB, Ci, H + 2 * p + s * OH + KH, W + 2 * p + s * OW + KW), padval)
    xp[:, :, p:p + H, p:p + W] = x
    a0 = np.zeros((NB, O, OH, OW))
    for c in range(Ci):
        a1 = np.zeros_like(a0)
        for u in range(KH):
            a2 = np.zeros_like(a0)
            for v in range(KW):
                win = xp[:, c, u:u + s * OH:s, v:v + s * OW:s][:, None]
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
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    x[:, 1] = -0.0
    return x


def test_large_images_take_the_store_groups():
    assert S.PAIR_GROUP > 1
    assert S.pair_group(32, 32) == S.PAIR_GROUP      # resnet18's stem
    assert S.pair_group(16, 16) == S.PAIR_GROUP      # layer1
    assert S.pair_group(17, 15) == 1                 # 255 pixels
    assert S.pair_group(8, 8) == 1                   # layer2 keeps a pair per task


# (NB, Ci, H, O, K, stride, pad): output channels past the last chunk of 32 (the loop nest), an odd
# pixel count (a last pair of one pixel), group counts that do not divide the pairs, two images
CASES = [(1, 3, 33, 40, 7, 2, 3),     # the stem's shape class, 17 x 17 out
         (1, 5, 17, 37, 3, 1, 1),     # 17 x 17 out, 3 x 3
         (2, 3, 32, 32, 3, 2, 1),     # two images of 16 x 16 out
         (1, 2, 20, 33, 5, 1, 2)]     # 5 x 5, 20 x 20 out


@pytest.mark.parametrize("padval", [0.0, -1.5, 0.1])
@pytest.mark.parametrize("case", CASES)
def test_store_groups_give_the_nested_sums_bits(case, padval):
    """padval 0.1 is not a float32: the unfused tiles (a float64 product, then the add)."""
    NB, Ci, H, O, K, s, p = case
    OH = (H + 2 * p - K) // s + 1
    assert S.pair_group(OH, OH) == S.PAIR_GROUP
    rng = np.random.default_rng(sum(case))
    x = _planted(rng.standard_normal((NB, Ci, H, H)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    ref = _nested(x, w, s, p, padval)
    nan = np.isnan(ref)
    fn = getattr(S, f"conv_pad_{K}x{K}")
    for wv in (w, _out_last(w)):
        c = np.full(ref.shape, 7.0)
        fn(x, wv, c, s, s, p, p, 1, 1, padval)
        assert np.array_equal(nan, np.isnan(c))
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval, wv.strides)


@pytest.mark.parametrize("NB,Ci,H,W,KH,s,p,LP", [(1, 3, 5, 5, 3, 2, 1, 4), (2, 2, 3, 4, 3, 1, 1, 4),
                                               (1, 4, 2, 2, 1, 1, 0, 8), (3, 1, 4, 3, 3, 2, 1, 8)])
def test_window_copy_counts_blocks_and_lanes(NB, Ci, H, W, KH, s, p, LP):
    """_wincopy against the window values by definition: blocks of LP pixels in (image, row, column)
    order, padval outside the input, 0.0 in the lanes after the last pixel."""
    rng = np.random.default_rng(NB * 100 + Ci * 10 + H)
    x = rng.standard_normal((NB, Ci, H, W)).astype(np.float32)
    OH, OW = (H + 2 * p - KH) // s + 1, (W + 2 * p - KH) // s + 1
    nr = NB * OH * OW
    npc = (nr + LP - 1) // LP
    want = np.zeros((npc, Ci * KH * KH, LP))
    for px in range(nr):
        nn, oh, ow = px // (OH * OW), (px // OW) % OH, px % OW
        for c in range(Ci):
            for u in range(KH):
                for v in range(KH):
                    h, ww = oh * s + u - p, ow * s + v - p
                    want[px // LP, (c * KH + u) * KH + v, px % LP] = x[nn, c, h, ww] if (0 <= h < H and 0 <= ww < W) \
                        else -2.5
    got = np.full(want.shape, 9.0)
    S._wincopy(x, got, KH, KH, OH, OW, s, s, p, p, 1, 1, -2.5)
    assert np.array_equal(got.view(np.int64), want.view(np.int64))


@pytest.mark.parametrize("case", [(1, 13, 3, 3, 41, 3, 2, 1), (1, 9, 1, 1, 33, 3, 1, 1), (1, 7, 1, 1, 19, 1, 1, 0)])
def test_channel_lane_tiles_keep_zero_signs_out_of_results(case):
    """A whole channel of -0.0 makes its kernel rows' level sums -0.0: with the first row's add to
    0.0 skipped the level sums may keep a -0.0 the loop nest's turned into 0.0; the result bits
    are the loop nest's anyway, for both weight layouts and an all -0.0 input."""
    NB, Ci, H, W, O, KH, s, p = case
    fn = getattr(S, f"conv_{'pad' if p else 'plain'}_{KH}x{KH}")
    rng = np.random.default_rng(sum(case))
    w = np.abs(rng.standard_normal((O, Ci, KH, KH))).astype(np.float32)
    for x in (_planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32)),
              np.full((NB, Ci, H, W), -0.0, np.float32)):
        ref = _nested(x, w, s, p, 0.0)
        nan = np.isnan(ref)
        for wv in (w, _out_last(w)):
            c = np.full(ref.shape, 7.0)
            fn(x, wv, c, s, s, p, p, 1, 1, 0.0)
            assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))


class _Stem(torch.nn.Module):
    """resnet's stem (7 x 7 stride 2 conv, bn, relu) then a few pixel 3 x 3 conv with bn and relu."""

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 40, 7, 2, 3, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(40)
        self.conv2 = torch.nn.Conv2d(40, 48, 3, 4, 1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(48)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(y)))


@pytest.mark.slow
def test_compiled_stem_same_bits_as_the_plain_loop_nests(monkeypatch):
    """A compiled stem whose first conv takes the store groups (17 x 17 output pixels) and whose
    second the channel lane tiles with the window copy (5 x 5 pixels, 48 channels) gives the bits
    of cpu_backend.TILE off (the plain loop nests), and is close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(5)
    m = _Stem().eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, 3, 33, 33)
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
