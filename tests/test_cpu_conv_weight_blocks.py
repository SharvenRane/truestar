"""Few output pixel 3 x 3 convolutions whose constant weight the lowering stores in blocks of 16
output channels (compiler/conv_rules._cpu_weight_blocks, kernel/cpu_shared.conv_blk_3x3): a tile of
16 output channels loads each tap's weights as two contiguous vectors, with no transposes in
registers (resnet18's layer3 and layer4 at batch 1). The kernel must give the bits of the nested
sums (channel, kernel row, kernel column, each level its own float64 accumulator) of the plain loop
nests and of the rows contiguous tiles, for any output channel count (a last partial block)."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402

from test_cpu_conv_channel_lanes import _Block, _nested  # noqa: E402


def _blocks(w, B=16):
    """w [O, C, 3, 3] stored as the lowering stores it: [ceil(O / B), C, 9, B], zero after O."""
    O, C, KH, KW = w.shape
    nb = -(-O // B)
    b = np.zeros((nb * B, C, KH * KW), w.dtype)
    b[:O] = w.reshape(O, C, KH * KW)
    return np.ascontiguousarray(b.reshape(nb, B, C, KH * KW).transpose(0, 2, 3, 1))


# (NB, Ci, H, O, stride): layer3 and layer4 like shapes (stride 1 and 2, padding 1), output channel
# counts that are and are not multiples of 16, input channels that are not multiples of 8
CASES = [(1, 64, 4, 64, 1),       # layer3 like: 4 x 4 out (16 pixels)
         (1, 48, 8, 64, 2),       # layer3's stride 2 conv: 4 x 4 out
         (1, 96, 2, 128, 1),      # layer4 like: 2 x 2 out
         (1, 40, 4, 96, 2),       # layer4's stride 2 conv
         (1, 13, 3, 41, 2),       # O = 41: two blocks and 9 leftover channels, odd Ci
         (1, 17, 2, 23, 1),       # O = 23: one block and 7 leftover channels
         (2, 11, 3, 37, 2),       # 2 images of 2 x 2, O = 37
         (1, 9, 1, 33, 1)]        # 1 x 1 out from a 1 x 1 input: every tap but the centre padded


@pytest.mark.parametrize("padval", [0.0, -1.5])
@pytest.mark.parametrize("case", CASES)
def test_weight_blocks_give_the_nested_sums_bits(case, padval):
    """Bitwise the numpy nested sums and conv_pad_3x3 on the rows contiguous weight, with
    infinities, signed zeros, subnormal and huge values in x and w."""
    NB, Ci, H, O, s = case
    rng = np.random.default_rng(sum(case))
    x = rng.standard_normal((NB, Ci, H, H)).astype(np.float32)
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    w[0, 1, :, :] = -0.0
    w[O - 1, 0, 0, :] = [1e-41, -0.0, 2e37]
    clean = (x * (2.0 ** (12 * (np.arange(Ci) % 5 - 2)))[None, :, None, None]).astype(np.float32)
    clean.reshape(-1)[:3] = [0.0, -0.0, 1e-42]
    for xin in (x, clean):
        ref = _nested(xin, w, s, 1, padval, True)
        nan = np.isnan(ref)
        c = np.full(ref.shape, 7.0)
        S.conv_blk_3x3(xin, _blocks(w), c, s, s, 1, 1, 1, 1, padval)
        assert np.array_equal(nan, np.isnan(c))
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), case
        rows = np.full(ref.shape, 7.0)
        S.conv_pad_3x3(xin, w, rows, s, s, 1, 1, 1, 1, padval)
        assert np.array_equal(c[~nan].view(np.int64), rows[~nan].view(np.int64)), case


def test_weight_blocks_outside_the_tiles_copy_the_weight_back():
    """A padval a float32 does not hold, many output pixels or float64 operands take conv_pad_3x3 on
    the weight copied back to [O, C, 3, 3]: its bits."""
    rng = np.random.default_rng(5)
    w = rng.standard_normal((40, 12, 3, 3)).astype(np.float32)
    for x, padval, s in ((rng.standard_normal((1, 12, 3, 3)).astype(np.float32), 0.1, 2),
                         (rng.standard_normal((1, 12, 9, 9)).astype(np.float32), 0.0, 1),
                         (rng.standard_normal((1, 12, 3, 3)), 0.0, 2)):
        OH = (x.shape[2] - 1) // s + 1
        c, want = np.empty((1, 40, OH, OH)), np.empty((1, 40, OH, OH))
        S.conv_blk_3x3(x, _blocks(w), c, s, s, 1, 1, 1, 1, padval)
        S.conv_pad_3x3(x, w, want, s, s, 1, 1, 1, 1, padval)
        assert np.array_equal(c.view(np.int64), want.view(np.int64))


def test_lowering_stores_few_pixel_3x3_weights_in_blocks():
    """_cpu_weight_blocks stores a conv's constant weight [O, C, 3, 3] in blocks of 16 output
    channels, zero after O (the compiled block test below checks the lowering selects it)."""
    from types import SimpleNamespace
    from truestar.compiler import conv_rules as R
    from truestar.compiler.lower import LV

    made = []

    def lv(device, dtype, out):
        def derived(name, data, wide=False):
            made.append(data)
            return LV(0, tuple(data.shape), "f", leaf=True, name=name)
        return SimpleNamespace(opts=SimpleNamespace(device=device, dtype=dtype), shape_of=lambda v: out,
                               derived=derived)
    node = SimpleNamespace(attrs={}, output=SimpleNamespace(name="y"))
    w64 = torch.randn(41, 13, 3, 3, dtype=torch.float64)
    blk, idx = R._cpu_weight_blocks(lv("cpu", "float32", (1, 41, 2, 2)), node, w64)
    assert tuple(made[-1].shape) == (3, 13, 9, 16)
    assert torch.equal(made[-1], torch.from_numpy(_blocks(w64.numpy())))
    assert idx is not None and blk.shape == (3, 13, 9, 16)
    assert R.CPU_WEIGHT_BLOCK == S.CONVB_MB == 16


@pytest.mark.slow
@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("ci,co,hw,stride", [(13, 41, 3, 2), (24, 32, 2, 1), (64, 128, 4, 1), (40, 96, 4, 2)])
def test_compiled_block_takes_the_weight_blocks_same_bits(monkeypatch, ci, co, hw, stride, acc):
    """A compiled resnet block (convolutions fused with batch_norm, add and relu) whose 3 x 3
    convolutions take conv_blk_3x3 (TRUESTAR_CPU_ACC=float64; conv_f32_3x3 on the same blocks under
    the float32 contract) gives the bits of cpu_backend.TILE off (the plain loop nests, which read
    the blocked weight per element), and is close to float64."""
    from truestar import ir
    from truestar.compiler import compile_program
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    want = "conv_blk_3x3" if acc == "float64" else "conv_f32_3x3"
    torch.manual_seed(ci * 100 + co)
    m = _Block(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, ci, hw, hw)
    x.view(-1)[:3] = torch.tensor([-0.0, 1e-40, 3e4])     # (an infinity here makes every output NaN)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    outs, srcs = [], []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
        srcs.append("\n".join(st.ck.art.source for st in cp.plan.steps
                              if getattr(getattr(st, "ck", None), "art", None) is not None))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    # the tiled program's kernels call the blocked kernel, the plain loop nests do not (read from
    # the generated sources: cpu_shared._REG only gains the name when this worker first imports
    # the kernel, so an earlier test that built the same kernel left it out)
    assert f"_sh.{want}(" in srcs[1] and f"_sh.{want}(" not in srcs[0]
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    x[:] = torch.randn(1, ci, hw, hw)
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(cp([x])[0].double(), ref, rtol=1e-5, atol=1e-5)
