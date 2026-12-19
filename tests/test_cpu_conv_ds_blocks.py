"""CPU 1 x 1 convs (resnet's downsample) on weight blocks made at compile time
(compiler/conv_rules._cpu_weight_blocks, kernel/cpu_shared.conv_blk_1x1 and conv_blkd_1x1), reading
the padded feed of the 3 x 3 conv beside them (compiler/lower.py _pad_feeds): the bits of the
numpy nested sums, of the earlier layouts (conv_rules.CPU_DS_BLOCKS off) and of the plain loop nests.
Those are the float64 contract's (TRUESTAR_CPU_ACC=float64); under the float32 contract the same
downsamples run conv_f32_1x1 on float32 blocks and the float32 feed, checked the same way."""
from __future__ import annotations

import copy
import re

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_shared as S  # noqa: E402
from test_cpu_conv_many_pixel import _blocks, _nested, _planted  # noqa: E402
from test_cpu_conv_pad_feed import _net  # noqa: E402
from test_cpu_tiles import same_as_old  # noqa: E402

# (NB, Ci, H, W, O, stride, pad): resnet18's three downsamples at batch 1 (64, 16 and 4 output
# pixels), channel tails (O not a multiple of 16), pixel tails, two images, stride 1, padding 1
CASES = [(1, 64, 16, 16, 128, 2, 0), (1, 128, 8, 8, 256, 2, 0), (1, 256, 4, 4, 512, 2, 0),
         (1, 13, 17, 9, 41, 2, 0), (2, 7, 9, 11, 23, 1, 0), (1, 9, 7, 7, 35, 2, 1), (2, 5, 6, 5, 40, 2, 0),
         (1, 24, 13, 13, 18, 2, 0)]


def _check(ref, c):
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))


def _same(a, b):
    """Two layouts of one conv: the NaNs in the same places, every other element the same bits. The
    sign and payload of a NaN made by an invalid operation (inf times 0) or by two NaN operands are
    left open by IEEE 754: which operand a NaN sum keeps follows the instruction the code generator
    chose, so it moves with the CPU target (tests below run it under NUMBA_CPU_NAME=generic)."""
    nan = np.isnan(a)
    assert np.array_equal(nan, np.isnan(b))
    assert np.array_equal(a[~nan].view(np.int64), b[~nan].view(np.int64))


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("wide", [False, True])
def test_1x1_blocks_give_the_nested_sums_bits(case, wide):
    """conv_blk_1x1 (float32 blocks) and conv_blkd_1x1 (float64 blocks) on the float32 input and on a
    padded float64 feed one pixel wider than the conv's own padding (ph = -1): the bits of the
    nested sums, with inf, -0.0, subnormal and huge inputs, and NaN weights."""
    NB, Ci, H, W, O, s, p = case
    rng = np.random.default_rng(sum(case) + 3 * wide)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, 1, 1)).astype(np.float32)
    w.reshape(-1)[5:9] = [np.nan, -0.0, 1e-42, np.inf]
    ref = _nested(x, w, s, p, 0.0)
    wb = _blocks(w)
    fn, wv = (S.conv_blkd_1x1, wb.astype(np.float64)) if wide else (S.conv_blk_1x1, wb)
    c = np.full(ref.shape, 7.0)
    fn(x, wv, c, s, s, p, p, 1, 1, 0.0)
    _check(ref, c)
    xp = np.zeros((NB, Ci, H + 2 * p + 2, W + 2 * p + 2))
    xp[:, :, p + 1:p + 1 + H, p + 1:p + 1 + W] = x
    cf = np.full(ref.shape, 7.0)
    fn(xp, wv, cf, s, s, -1, -1, 1, 1, 0.0)
    _check(ref, cf)
    _same(c, cf)
    old = np.full(ref.shape, 7.0)
    S.conv_plain_1x1(x, w, old, s, s, 0, 0, 1, 1, 0.0) if p == 0 else S.conv_pad_1x1(x, w, old, s, s, p, p, 1, 1, 0.0)
    _same(c, old)


def test_the_blocks_agree_with_the_other_layouts_on_a_cpu_target_without_fma():
    """Fails before: on a generic x86 target (no FMA, no AVX: NUMBA_CPU_NAME=generic, a virtualised
    host that hides them) the direct feed and the padded feed of conv_blkd_1x1 keep different NaNs
    of two NaN operands (0x7ff8... against 0xfff8...) and the bit comparison of whole arrays failed
    on case 5 (an A10G host, 2026-12-14). Runs the case in a process of its own under that target."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, NUMBA_CPU_NAME="generic", NUMBA_CACHE_DIR=os.path.join(
        os.environ.get("TMPDIR", "/tmp"), f"ts_nb_generic_{os.getpid()}"))
    env.pop("NUMBA_CPU_FEATURES", None)
    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x",
                        "-k", "test_1x1_blocks_give_the_nested_sums_bits and case5",
                        os.path.join(here, "test_cpu_conv_ds_blocks.py")],
                       env=env, capture_output=True, text=True, cwd=os.path.dirname(here))
    assert p.returncode == 0, p.stdout[-2500:]


def test_padcopy1_reads_the_sampled_pixels():
    """_padcopy1: the float64 copy of a strided 1 x 1 conv's input holds each sampled value widened
    (signed zeros, subnormals, inf, NaN) and the pad value outside the input."""
    x = _planted(np.random.default_rng(1).standard_normal((2, 3, 7, 6)).astype(np.float32))
    x[1, 2, 2, 4] = np.nan
    xp = np.full((2, 3, 4, 4), 9.0)
    S._padcopy1(x, xp, 2, 2, 1, 1, -0.5)
    for i in range(4):
        for j in range(4):
            h, w = 2 * i - 1, 2 * j - 1
            want = x[:, :, h, w].astype(np.float64) if 0 <= h < 7 and 0 <= w < 6 else np.full((2, 3), -0.5)
            assert np.array_equal(xp[:, :, i, j].view(np.int64), want.view(np.int64)), (i, j)


def test_lowering_stores_1x1_weights_in_blocks(monkeypatch):
    """A float32 CPU 1 x 1 conv of the channel lane tiles (at most 32 pixels, more channels) keeps
    float32 blocks, one of 33 to CPU_BLOCK_PIXELS pixels float64 blocks; the switch off keeps the
    earlier layouts."""
    from types import SimpleNamespace
    from truestar.compiler import conv_rules as R

    def L(out):
        return SimpleNamespace(opts=SimpleNamespace(device="cpu"), shape_of=lambda v: out)
    node = SimpleNamespace(attrs={}, output=SimpleNamespace(name="y"))
    assert (1, 1) in S.CONVB_TAPS and (1, 1) in S.CONVP_BLK1
    assert S.convb_ok(64, 1, 1) and S.convb_ok(64, 3, 3) and not S.convb_ok(32, 1, 1)
    assert not S.convp_ok(64, 1, 1)                # conv_pad_1x1 keeps its own tiles
    assert R._cpu_many_pixel_blocks(L((1, 128, 8, 8)), node, (128, 64, 1, 1))      # layer2's downsample
    assert not R._cpu_many_pixel_blocks(L((1, 128, 32, 32)), node, (128, 64, 1, 1))
    monkeypatch.setattr("truestar.compiler.conv_rules.CPU_DS_BLOCKS", False)
    assert not R._cpu_many_pixel_blocks(L((1, 128, 8, 8)), node, (128, 64, 1, 1))
    assert R._cpu_many_pixel_blocks(L((1, 128, 8, 8)), node, (128, 128, 3, 3))


def _ds_calls(cp):
    calls = []
    for st in cp.plan.steps:
        src = getattr(getattr(getattr(st, "ck", None), "art", None), "source", "") or ""
        calls += [(n, a.replace(" ", "")) for n, a in re.findall(r"_sh\.(conv_\w+_1x1)\(([^)]*)\)", src)]
    return calls


def _acc(monkeypatch, acc):
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)


@pytest.mark.parametrize("acc", ["float64", "float32"])
def test_resnet_downsamples_read_the_padded_feed_with_the_same_bits(monkeypatch, acc):
    """A resnet stem, pool and blocks with three stride 2 downsamples (16 x 16 to 8 x 8, 4 x 4, 2 x 2
    outputs: resnet18's layer2, layer3 and layer4 at batch 1): each downsample reads its 3 x 3
    neighbour's padded feed through the weight blocks (conv_blkd_1x1, conv_blk_1x1, one pixel into
    the border), and the outputs keep the bits of conv_rules.CPU_DS_BLOCKS off, of the program without
    feeds and of the plain loop nests, on clean inputs and on inputs with inf, NaN, -0.0 and
    subnormals. Under the float32 contract all three are conv_f32_1x1, and the earlier layouts
    (conv_rules.CPU_DS_BLOCKS off) run them in the contract's loop nests."""
    from truestar import ir
    from truestar.compiler import compile_program
    _acc(monkeypatch, acc)
    m = _net(10, 1064, True)
    x = torch.randn(1, 3, 64, 64)
    x[0, 0, 0, :3] = torch.tensor([-0.0, 1e-41, -1e-44])
    x[0, 1] = -0.0
    xs = x.clone()
    xs[0, 2, 5, 7:11] = torch.tensor([float("inf"), float("nan"), -float("inf"), 3e38])
    md = copy.deepcopy(m).double()
    prog = ir.import_module(md, (x.double(),))
    outs, calls = {}, {}
    envs = (("tile0", {"truestar.kernel.cpu_backend.TILE": False}), ("old", {"truestar.compiler.conv_rules.CPU_DS_BLOCKS": False}),
            ("nofeed", {"truestar.compiler.lower.CPU_PAD_FEED": False}), ("on", {}))
    for name, env in envs:
        for k in ("truestar.kernel.cpu_backend.TILE", "truestar.compiler.conv_rules.CPU_DS_BLOCKS",
                  "truestar.compiler.lower.CPU_PAD_FEED"):
            monkeypatch.setattr(k, True)
        for k, v in env.items():
            monkeypatch.setattr(k, v)
        K.clear_memory_cache()
        cp = compile_program(prog, "cpu", "float32")
        calls[name] = _ds_calls(cp)
        a = cp([x])[0]
        monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        b = cp([xs])[0]
        monkeypatch.delenv("TRUESTAR_VERIFY")
        outs[name] = (a, b)
    names = ["conv_blkd_1x1", "conv_blk_1x1", "conv_blk_1x1"] if acc == "float64" else ["conv_f32_1x1"] * 3
    assert [n for n, _ in calls["on"]] == names
    assert all(a.split(",")[5:7] == ["-1", "-1"] for _, a in calls["on"])    # the feed, 1 pixel in
    assert [n for n, _ in calls["nofeed"]] == names
    assert all(a.split(",")[5:7] == ["0", "0"] for _, a in calls["nofeed"])
    assert [n for n, _ in calls["old"]] == (["conv_plain_1x1"] * 3 if acc == "float64" else [])
    for name in ("old", "nofeed", "tile0"):
        assert torch.equal(outs["on"][0].view(torch.int32), outs[name][0].view(torch.int32)), name
    for name in ("old", "nofeed"):
        assert torch.equal(outs["on"][1].view(torch.int32), outs[name][1].view(torch.int32)), name
    assert same_as_old(outs["tile0"][1], outs["on"][1])
    assert torch.isnan(outs["on"][1]).any()
    with torch.no_grad():
        ref = md(x.double())
    assert torch.allclose(outs["on"][0].double(), ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("acc", ["float64", "float32"])
def test_ds_blocks_survive_export_and_the_compile_cache(tmp_path, monkeypatch, acc):
    """A block with a downsample whose 1 x 1 weight is a block constant: its exported program
    compiles to the same calls and output bits, and the compile cache record is rechecked (TS1355)."""
    from truestar import compile_cache as CC
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.ir import serialize as SER
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("truestar.compiler.conv_rules.CPU_DS_BLOCKS", True)
    for k in ("TRUESTAR_COMPILE_CACHE", "TRUESTAR_VERIFY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TRUESTAR_RECHECK", "1")    # the record is rechecked in a new process (TS1355), not reused
    _acc(monkeypatch, acc)
    name = "conv_blkd_1x1" if acc == "float64" else "conv_f32_1x1"
    K.clear_memory_cache()
    CC.stats.reset()
    m = _net(8, 5)
    x = torch.randn(1, 3, 64, 64)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    cp1 = compile_program(prog, "cpu", "float32")
    out1 = cp1([x])[0]
    assert cp1.compile_cache["verify"] == "stored"
    assert [n for n, _ in _ds_calls(cp1)] == [name]
    back = SER.loads(SER.dumps(prog)).program
    K.clear_memory_cache()
    cp2 = compile_program(back, "cpu", "float32")
    out2 = cp2([x])[0]
    assert cp2.compile_cache["verify"] == "rechecked" and cp2.compile_cache["code"] == "TS1355"
    assert [n for n, _ in _ds_calls(cp2)] == [name]
    assert torch.equal(out1.view(torch.int32), out2.view(torch.int32))
