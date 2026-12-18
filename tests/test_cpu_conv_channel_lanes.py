"""Few output pixel convolutions with the output channels in the vector lanes (kernel/cpu_shared.py
_convch_ir, _convo_ir): the deep layers of a CNN at batch 1 (resnet18 layer4: 512 channels, 2 x 2
output pixels) left most lanes idle when the lanes ran over the pixels. The new tiles must give the
bits of the nested sums (channel, kernel row, kernel column, each level its own float64 accumulator)
of the plain loop nests, with weights in either layout they read: rows contiguous along (c, u, v),
or the output channel contiguous (the layout compiled programs keep their weights in)."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402


def _nested(x, w, s, p, padval, pad):
    """The plain loop nest in numpy: float64 accumulators, nested level sums, exact products."""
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
    """w stored [KH, KW, Ci, O] (output channel contiguous), viewed as [O, Ci, KH, KW]."""
    return np.ascontiguousarray(w.transpose(2, 3, 1, 0)).transpose(3, 2, 0, 1)


# (NB, Ci, H, W, O, K, stride, pad): 1 x 1 and 3 x 3, stride 1 and 2, padded and not, channel counts
# that are not multiples of 8 or 16, output spatial 1 x 1, 2 x 2 and 3 x 3
CASES = [(1, 13, 3, 3, 41, 3, 2, 1),     # 2 x 2 out, both channel counts odd
         (1, 9, 1, 1, 33, 3, 1, 1),      # 1 x 1 out from a 1 x 1 input (all but the centre tap padded)
         (1, 20, 5, 5, 37, 3, 2, 1),     # 3 x 3 out
         (1, 17, 2, 2, 48, 3, 1, 1),     # 2 x 2 out, stride 1
         (2, 11, 3, 3, 24, 3, 2, 1),     # 2 images of 2 x 2
         (1, 24, 5, 5, 17, 1, 2, 0),     # 1 x 1 kernel, stride 2, 3 x 3 out
         (1, 13, 2, 2, 32, 1, 1, 0),     # 1 x 1 kernel, 2 x 2 out
         (1, 7, 1, 1, 19, 1, 1, 0)]      # 1 x 1 kernel, 1 x 1 out


@pytest.mark.parametrize("case", CASES)
def test_few_pixel_convs_take_the_channel_lane_tiles(case):
    NB, Ci, H, W, O, KH, s, p = case
    OH, OW = (H + 2 * p - KH) // s + 1, (W + 2 * p - KH) // s + 1
    w = np.zeros((O, Ci, KH, KH), np.float32)
    assert S.convch_mode(NB * OH * OW, O, KH, KH, *w.strides, 4) == 1
    assert S.convch_mode(NB * OH * OW, O, KH, KH, *_out_last(w).strides, 4) == 2
    assert S.convch_mode(NB * OH * OW, O, KH, KH, *np.asfortranarray(w).strides, 4) == 2
    assert S.convch_mode(NB * OH * OW, O, KH, KH, *w.strides, 8) == 0       # float64 weights
    assert S.convch_mode(40, 64, 3, 3, *np.zeros((64, 8, 3, 3), np.float32).strides, 4) == 0   # many pixels
    assert S.convch_mode(4, 64, 5, 5, *np.zeros((64, 8, 5, 5), np.float32).strides, 4) == 0   # 5 x 5


@pytest.mark.parametrize("padval", [0.0, -1.5])
@pytest.mark.parametrize("case", CASES)
def test_channel_lane_tiles_give_the_nested_sums_bits(case, padval):
    """Bitwise the numpy nested sums, with infinities, signed zeros, subnormal and huge values in x,
    for both weight layouts; on clean inputs close to the float64 convolution, and not the flat sum
    (a planted reordering of real bug size)."""
    NB, Ci, H, W, O, KH, s, p = case
    pad = p > 0
    fn = getattr(S, f"conv_{'pad' if pad else 'plain'}_{KH}x{KH}")
    rng = np.random.default_rng(sum(case))
    x = rng.standard_normal((NB, Ci, H, W)).astype(np.float32)
    w = rng.standard_normal((O, Ci, KH, KH)).astype(np.float32)
    clean = (x * (2.0 ** (12 * (np.arange(Ci) % 5 - 2)))[None, :, None, None]).astype(np.float32)
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    for xin in (x, clean):
        ref = _nested(xin, w, s, p, padval, pad)
        nan = np.isnan(ref)
        for wv in (w, _out_last(w)):
            c = np.full(ref.shape, 7.0)
            fn(xin, wv, c, s, s, p, p, 1, 1, padval)
            assert np.array_equal(nan, np.isnan(c))
            assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, wv.strides)
    xt = torch.from_numpy(clean).double()
    if pad:
        xt = torch.nn.functional.pad(xt, (p, p, p, p), value=padval)
    want = torch.nn.functional.conv2d(xt, torch.from_numpy(w).double(), stride=s).numpy()
    scale = torch.nn.functional.conv2d(xt.abs(), torch.from_numpy(w).double().abs(), stride=s).numpy()
    assert np.max(np.abs(c - want) / np.maximum(scale, 1e-300)) < 2.0 ** -45
    if KH > 1 and H > 1:     # (a 1 x 1 input padded by zeros has one nonzero tap: nested is flat)
        flat = np.zeros_like(c)
        xp = np.full((NB, Ci, H + 2 * p + s * c.shape[2] + KH, W + 2 * p + s * c.shape[3] + KH), padval)
        xp[:, :, p:p + H, p:p + W] = clean
        for ci in range(Ci):
            for u in range(KH):
                for v in range(KH):
                    flat = flat + xp[:, ci, u:u + s * c.shape[2]:s, v:v + s * c.shape[3]:s][:, None] * \
                        w[None, :, ci, u, v, None, None].astype(np.float64)
        assert not np.array_equal(c.view(np.int64), flat.view(np.int64))


class _Block(torch.nn.Module):
    """resnet's BasicBlock with a downsample: conv3x3 + bn + relu, conv3x3 + bn, 1x1 conv + bn, add, relu."""

    def __init__(self, ci, co, stride):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(co)
        self.conv2 = torch.nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(co)
        self.down = torch.nn.Sequential(torch.nn.Conv2d(ci, co, 1, stride, bias=False), torch.nn.BatchNorm2d(co))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.down(x))


@pytest.mark.slow
@pytest.mark.parametrize("ci,co,hw,stride", [(13, 41, 3, 2), (24, 32, 2, 1), (9, 19, 1, 1), (12, 40, 5, 2)])
def test_compiled_block_same_bits_as_the_plain_loop_nests(monkeypatch, ci, co, hw, stride):
    """A compiled resnet block (convolutions fused with batch_norm, add and relu) whose convolutions
    take the channel lane tiles gives the bits of cpu_backend.TILE off (the plain loop nests), and is
    close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    torch.manual_seed(ci * 100 + co)
    m = _Block(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, ci, hw, hw)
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


def test_cpu_few_pixel_conv_weights_are_stored_rows_contiguous():
    """The lowering stores a few pixel CPU conv's constant weight [O, C, kH, kW] contiguous (the rows
    _convch_ir streams; the output channel contiguous layout measured 0.65 against 0.45 ms on
    resnet18's layer4 conv); other devices and many pixel convs keep the GEMM layout."""
    from types import SimpleNamespace
    from truestar.compiler import conv_rules as R

    def lv(device, out):
        return SimpleNamespace(opts=SimpleNamespace(device=device), shape_of=lambda v: out)
    node = SimpleNamespace(attrs={}, output=None)
    assert R._cpu_channel_lanes(lv("cpu", (1, 512, 2, 2)), node, (512, 512, 3, 3))
    assert R._cpu_channel_lanes(lv("cpu", (1, 41, 3, 3)), node, (41, 13, 1, 1))
    assert not R._cpu_channel_lanes(lv("cuda", (1, 512, 2, 2)), node, (512, 512, 3, 3))
    assert not R._cpu_channel_lanes(lv("cpu", (1, 64, 16, 16)), node, (64, 64, 3, 3))
    assert not R._cpu_channel_lanes(lv("cpu", (1, 64, 2, 2)), node, (64, 64, 5, 5))
    assert not R._cpu_channel_lanes(lv("cpu", (1, 512, 2, 2)), SimpleNamespace(attrs={"groups": 2}), (512, 256, 3, 3))
