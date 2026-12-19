"""Wide derived constants (compiler/lower.Lowering.derived wide): the weight blocks of a CPU float32
3 x 3 conv of 33 to 256 output pixels (resnet18's layer1 and layer2 at batch 1) are stored as float64,
each value the float32 weight widened, made once at compile time; kernel/cpu_shared.conv_blkd_3x3
runs the many pixel tiles on them in place. They must hold exactly the float32 values (a float64
param that a float32 does not hold is rounded before), give the bits of numpy's nested sums and of
conv_blk_3x3 on the float32 blocks, keep a compiled block bit for bit equal to cpu_backend.TILE off,
and survive an export round trip and the compile cache. Those are the float64 contract's
(TRUESTAR_CPU_ACC=float64); under the float32 contract (the default) the same convs keep float32
blocks and run conv_f32_3x3 (tests/test_cpu_conv_f32.py), checked here the same way."""

import copy

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402
from test_cpu_conv_many_pixel import BLK_CASES, _blocks, _nested, _planted  # noqa: E402
from test_cpu_conv_channel_lanes import _Block  # noqa: E402


def _block(ci, co, stride, seed):
    torch.manual_seed(seed)
    m = _Block(ci, co, stride).eval()
    with torch.no_grad():
        for bn in (m.bn1, m.bn2, m.down[1]):
            bn.running_mean.uniform_(-0.5, 0.5)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    return m


def _program(m, x, nudge=False):
    from truestar import ir
    md = copy.deepcopy(m).double()
    if nudge:                     # float64 weights a float32 does not hold
        with torch.no_grad():
            for conv in (md.conv1, md.conv2):
                conv.weight.add_(conv.weight * 2.0 ** -40)
                conv.weight.view(-1)[:4] = torch.tensor([-0.0, 1e-42, -1e-46, 0.1], dtype=torch.float64)
    return ir.import_module(md, (x.double(),)), md


def _acc(monkeypatch, acc):
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)


def _wide_blocks(cp):
    return [t for t in cp.plan.template if isinstance(t, torch.Tensor) and t.dim() == 4
            and t.shape[2:] == (9, 16)]


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("hw,stride,wide", [(16, 1, True), (16, 2, True), (8, 1, True), (4, 1, False)])
def test_lowering_stores_many_pixel_blocks_as_float64_constants(monkeypatch, hw, stride, wide, acc):
    """Float64 contract: layer1 and layer2 like convs (more than 32 output pixels) keep float64
    blocks holding the float32 weights widened (a float64 param rounded to float32 before: 0.1,
    1e-46 to -0.0, the nudged values); the few pixel convs (4 x 4 out) keep float32 blocks. Float32
    contract: every one keeps float32 blocks of the same rounded values."""
    from truestar.compiler import compile_program
    _acc(monkeypatch, acc)
    wide = wide and acc == "float64"
    m = _block(22, 38, stride, hw)        # shapes of no other test: each compiles its own kernels
    x = torch.randn(1, 22, hw, hw)
    prog, md = _program(m, x, nudge=True)
    cp = compile_program(prog, "cpu", "float32")
    cp([x])
    blks = _wide_blocks(cp)
    assert len(blks) == 2
    assert cp.plan.islands == []          # float64 storage of float32 values: no mixed precision island
    assert all(b.dtype == (torch.float64 if wide else torch.float32) for b in blks)
    for conv in (md.conv1, md.conv2):
        w32 = conv.weight.detach().float()
        if wide:
            want = torch.from_numpy(_blocks(w32.numpy()).astype(np.float64))
            assert any(b.shape == want.shape and torch.equal(b.view(torch.int64), want.view(torch.int64))
                       for b in blks)
        elif acc == "float32":
            want = torch.from_numpy(_blocks(w32.numpy()))
            assert any(b.shape == want.shape and torch.equal(b.view(torch.int32), want.view(torch.int32))
                       for b in blks)


@pytest.mark.parametrize("padval", [0.0, -1.5, 0.1])
@pytest.mark.parametrize("case", BLK_CASES)
def test_wide_block_tiles_give_the_nested_sums_bits(case, padval):
    """conv_blkd_3x3 on float64 blocks: the bits of the nested sums and of conv_blk_3x3 on the float32
    blocks (padval 0.1, which no float32 holds: the weight copied back for conv_pad_3x3)."""
    NB, Ci, H, W, O, s = case
    rng = np.random.default_rng(sum(case) + 1)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 3, 3)).astype(np.float32)
    w.reshape(-1)[:4] = [-0.0, 1e-42, 2e38, -1e-45]
    ref = _nested(x, w, s, 1, padval)
    nan = np.isnan(ref)
    c = np.full(ref.shape, 7.0)
    S.conv_blkd_3x3(x, _blocks(w).astype(np.float64), c, s, s, 1, 1, 1, 1, padval)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (case, padval)
    c32 = np.full(ref.shape, 7.0)
    S.conv_blk_3x3(x, _blocks(w), c32, s, s, 1, 1, 1, 1, padval)
    assert np.array_equal(c.view(np.int64), c32.view(np.int64))


@pytest.mark.parametrize("acc", ["float64", "float32"])
@pytest.mark.parametrize("ci,co,hw,stride", [(12, 20, 16, 1), (9, 19, 11, 1), (20, 36, 8, 1), (14, 33, 12, 2)])
def test_compiled_block_on_wide_blocks_same_bits(monkeypatch, ci, co, hw, stride, acc):
    """A compiled resnet block of layer1's and layer2's class runs conv_blkd_3x3 (not conv_blk_3x3)
    under the float64 contract, conv_f32_3x3 under the float32 one, and gives the bits of
    cpu_backend.TILE off, which reads the same blocks per element."""
    from truestar import kernel as K
    from truestar.compiler import compile_program
    _acc(monkeypatch, acc)
    want, other = ("conv_blkd_3x3", "conv_blk_3x3") if acc == "float64" else ("conv_f32_3x3", "conv_blkd_3x3")
    m = _block(ci, co, stride, ci * 100 + co)
    x = torch.randn(1, ci, hw, hw)
    x[0, 1] = -0.0
    x[0, 0, 0, :2] = torch.tensor([1e-41, -0.0])
    prog, md = _program(m, x, nudge=True)
    outs = []
    for tile in ("0", "1"):
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        if tile == "1":
            K.clear_memory_cache()      # load the kernels again: their imports register what they call
            for n in S.need_names(want):
                monkeypatch.delitem(S._REG, n, raising=False)
            for n in S.need_names(other):
                monkeypatch.delitem(S._REG, n, raising=False)
        cp = compile_program(prog, "cpu", "float32")
        outs.append(cp([x])[0])
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
    assert any(n in S._REG for n in S.need_names(want)) and not any(n in S._REG for n in S.need_names(other))
    old, new = outs
    assert torch.equal(old.view(torch.int32), new.view(torch.int32))
    with torch.no_grad():
        ref = md(x.double())
    assert torch.allclose(new.double(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("acc", ["float64", "float32"])
def test_wide_blocks_survive_export_and_the_compile_cache(tmp_path, monkeypatch, acc):
    """A program with wide derived constants (the float64 contract; float32 blocks under the float32
    one): its exported artifact compiles to the same blocks and output bits, and a compile cache
    record of it is rechecked and agrees (TS1355)."""
    from truestar import compile_cache as CC
    from truestar import kernel as K
    from truestar.compiler import compile_program
    from truestar.ir import serialize as SER
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("TRUESTAR_COMPILE_CACHE", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")    # the record is rechecked in a new process (TS1355), not reused
    _acc(monkeypatch, acc)
    K.clear_memory_cache()
    CC.stats.reset()
    m = _block(18, 26, 1, 7)
    x = torch.randn(1, 18, 16, 16)
    prog, _ = _program(m, x, nudge=True)
    cp1 = compile_program(prog, "cpu", "float32")
    out1 = cp1([x])[0]
    assert cp1.compile_cache["verify"] == "stored"
    back = SER.loads(SER.dumps(prog)).program
    K.clear_memory_cache()
    cp2 = compile_program(back, "cpu", "float32")
    out2 = cp2([x])[0]
    assert cp2.compile_cache["verify"] == "rechecked" and cp2.compile_cache["code"] == "TS1355"
    assert torch.equal(out1.view(torch.int32), out2.view(torch.int32))
    w1, w2 = _wide_blocks(cp1), _wide_blocks(cp2)
    dt = torch.float64 if acc == "float64" else torch.float32
    assert len(w1) == len(w2) == 2 and all(a.dtype == dt for a in w1 + w2)
    assert all(torch.equal(a, b) and torch.equal(a.view(torch.int8), b.view(torch.int8)) for a, b in zip(w1, w2))
    K.clear_memory_cache()
