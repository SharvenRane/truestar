"""Dynamic image sizes (shapes03, docs/DYNAMIC_SHAPES.md): a CNN over a symbolic height and width runs
on one compile with Truestar kernels only, and its result at every size is bitwise the static
compile's. Before shapes03 every conv over a symbolic image size went to the torch library (and on
the CPU 127 of 256 outputs then differed from the static compile), a max pool after a symbolic size
was refused at import (a parity assertion of torch's pooling shape function), pooling to one cell
was refused by the shape rule, and a mean over two symbolic dims divided twice."""

import os
import tempfile

import pytest
import sympy
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program  # noqa: E402
from truestar.compiler.dynamic import DynamicShapeError, compile_dynamic  # noqa: E402
from truestar.ir.core import dims_equal, symbol  # noqa: E402
from truestar.kernel import ir as kir  # noqa: E402
from truestar.kernel import reference as kref  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
g = torch.Generator().manual_seed(0)


def rnd(*shape):
    return torch.randn(*shape, generator=g)


class Block(nn.Module):
    """A residual block: two 3 x 3 convs with batch norm, a strided 1 x 1 shortcut when it downsamples."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
        self.c2, self.b2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)
        self.sc = None if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.b2(self.c2(torch.relu(self.b1(self.c1(x)))))
        return torch.relu(y + (x if self.sc is None else self.sc(x)))


def small_resnet():
    """The resnet shape at small width: 7 x 7 stride 2 stem, 3 x 3 stride 2 max pool, two blocks,
    pooling to one cell, a linear head."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 16, 7, 2, 3, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                        Block(16, 16, 1), Block(16, 32, 2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.uniform_(-0.2, 0.2)
            m.running_var.uniform_(0.5, 1.5)
    return net.eval()


SIZES = [(32, 32), (64, 48), (97, 33), (128, 128), (200, 77), (224, 224)]


def _kinds(dp):
    return [getattr(st, "kind", "") for _, st in dp.cp.plan.all_steps()]


# the two sweeps below compile the static program at 6 sizes each: about 1.0 and 1.2 GB peak resident
# on OVH (numba keeps every compiled size), so they are in the slow tier
@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_cnn_over_image_sizes_one_compile_bitwise_static(device):
    net = small_resnet()
    dp = compile_dynamic(net, (rnd(2, 3, 64, 48),), axes=[{2: "H", 3: "W"}], dims={"H": (32, 256), "W": (32, 256)},
                         device=device)
    kinds = _kinds(dp)
    assert "library" not in kinds and "fallback" not in kinds, kinds    # every conv and pool a Truestar kernel
    rows = dp.prove([(rnd(2, 3, h, w),) for h, w in SIZES])              # TS1426 on any differing element
    assert [r["differing"] for r in rows] == [0] * len(SIZES)
    for h, w in SIZES[:3]:
        x = rnd(2, 3, h, w)
        want = net.double()(x.double())
        net.float()
        got = dp([x.to(device)])[0].double().cpu()
        assert (got - want).abs().max().item() <= 1e-4 * max(want.abs().max().item(), 1.0)
    assert dp.stats.compiles == 1


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_conv_geometries_bitwise_static(device):
    """Stride, padding, dilation and kernel sizes of the window size rule, each a separate kernel,
    including the 1 x 1 conv whose in bounds read (no pad) the symbolic compile must also prove (the
    3 x 3 stride 1 conv is in the resnet above)."""
    torch.manual_seed(1)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.Conv2d(8, 8, 1), nn.Conv2d(8, 8, 5, stride=3),
                        nn.Conv2d(8, 4, 3, padding=2, dilation=2), nn.MaxPool2d(2)).eval()
    dp = compile_dynamic(net, (rnd(2, 3, 40, 36),), axes=[{2: "H", 3: "W"}], dims={"H": (32, 96), "W": (32, 96)},
                         device=device)
    assert "library" not in _kinds(dp)
    rows = dp.prove([(rnd(2, 3, h, w),) for h, w in [(32, 32), (33, 47), (40, 36), (64, 51), (77, 96), (96, 95)]])
    assert [r["differing"] for r in rows] == [0] * 6


def test_library_step_is_refused_under_the_bitwise_promise(monkeypatch):
    """A pooling step without a kernel rule runs the torch library where the static compile runs a
    kernel (TS1423 names the step); without the promise it runs. Every pooling op has a rule over a
    symbolic size since shapes03b, so the test takes the rule away."""
    from truestar.compiler import lower
    monkeypatch.delitem(lower.RULES, "adaptive_avg_pool2d")
    net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(2)).eval()
    x = rnd(1, 3, 20, 20)
    kw = dict(axes=[{2: "H", 3: "W"}], dims={"H": (8, 64), "W": (8, 64)}, device="cpu")
    with pytest.raises(DynamicShapeError, match=r"TS1423.*adaptive_avg_pool2d"):
        compile_dynamic(net, (x,), **kw)
    dp = compile_dynamic(net, (x,), bitwise_static=False, **kw)
    assert "library" in _kinds(dp)
    y = rnd(1, 3, 31, 17)
    assert torch.allclose(dp([y])[0], net(y), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_mean_over_two_symbolic_dims_divides_once(device):
    """The static compile divides a mean by H * W once; the symbolic one divided by H, then by W."""

    class M(nn.Module):
        def forward(self, x):
            return x.mean((2, 3))

    dp = compile_dynamic(M(), (rnd(4, 64, 20, 24),), axes=[{2: "H", 3: "W"}], dims={"H": (2, 64), "W": (2, 64)},
                         device=device)
    rows = dp.prove([(rnd(4, 64, h, w),) for h, w in [(3, 7), (5, 9), (11, 13), (24, 7), (63, 33), (64, 64)]])
    assert [r["differing"] for r in rows] == [0] * 6


def test_max_pool_after_a_symbolic_size_imports_for_every_parity():
    """torch's pooling shape function branched on the remainder of a division, which export kept as an
    assertion on the size's parity (TS861 at import, or a program valid for half the sizes)."""
    net = nn.Sequential(nn.Conv2d(3, 4, 7, 2, 3), nn.MaxPool2d(3, 2, 1)).eval()
    H, W = torch.export.Dim("H", min=32, max=256), torch.export.Dim("W", min=32, max=256)
    prog = ir.import_module(net, (rnd(1, 3, 64, 48),), dynamic_shapes=({2: H, 3: W},))
    for h, w in [(64, 48), (65, 49), (66, 51), (67, 50)]:
        x = rnd(1, 3, h, w)
        got = ir.run(prog, x)
        got = got[0] if isinstance(got, (list, tuple)) else got
        assert got.shape == net(x).shape


def test_strided_slice_of_a_symbolic_dim_imports():
    """x[:, ::2] over T: the IR writes ceiling(T/2), torch.export floor(T/2 + 1/2) (the same size). The
    range starts at 3: at T = 2 the slice has one row, a size torch specializes."""

    class M(nn.Module):
        def forward(self, x):
            return torch.relu(x[:, ::2] * 2.0 + 1.0)

    dp = compile_dynamic(M(), (rnd(2, 9, 4),), axes=[{1: "T"}], dims={"T": (3, 64)}, device="cpu")
    rows = dp.prove([(rnd(2, t, 4),) for t in (3, 4, 8, 9, 31, 64)])
    assert [r["differing"] for r in rows] == [0] * 6


def test_quasi_affine_dims_equal():
    H, T = symbol("H"), symbol("T")
    assert dims_equal(sympy.floor(sympy.floor(H / 2 - sympy.Rational(1, 2)) / 2) + 1,
                      sympy.floor(H / 4 - sympy.Rational(1, 4)) + 1)
    assert dims_equal(sympy.ceiling(T / 2), sympy.floor(T / 2 + sympy.Rational(1, 2)))
    # planted: equal for three of every four sizes, not the fourth
    assert not dims_equal(sympy.floor(H / 4), sympy.floor(H / 4 + sympy.Rational(1, 4)))
    assert not dims_equal(sympy.floor(T / 2), sympy.floor(T / 2) + 1)
    assert not dims_equal(H * T, H * T + sympy.floor(H / 2))        # not quasi affine: no claim


def test_derived_size_binds_and_survives_canonical_names():
    x = kir.buffer("x", [kir.sym("H")])
    h = kir.sym("dOH")
    i = kir.axis("i", h)
    u = kir.axis("u", 3)
    load = kir.Load(x, (kir.strided([(i, 2), (u, 1)], -1),), pad=0.0)
    k = kir.kernel("k", [kir.output("o", [i], kir.reduce_sum(u, load))])
    with pytest.raises(kref.ShapeError, match="dOH"):
        kref.bind_sizes(k, {"x": (17,)})                       # no input dim carries the output size
    k.derive_size("dOH", kir.Derived("H", -1, 2, 1))           # (17 + 2 - 3) // 2 + 1
    assert kref.bind_sizes(k, {"x": (17,)})["dOH"] == 9
    ck, _, _ = kir.canonicalize(k)
    (name, rule), = ck.derived.items()
    (src,) = [s.name for s in ck.inputs[0].shape]
    assert rule == kir.Derived(src, -1, 2, 1) and f"size {name}" in ck.to_text()
    assert kref.bind_sizes(ck, {ck.inputs[0].name: (16,)})[name] == 8


def test_in_bounds_proof_over_a_symbolic_size():
    """A stride 2 window without padding reads inside the input at every size; with padding it does
    not. The proof reads the window size rule; a copy under canonical names keeps it."""
    from truestar.compiler import lower
    H, OH = symbol("H"), sympy.floor(symbol("H") / 2 - sympy.Rational(3, 2)) + 1
    lower.window_size(OH, H, 0, 1, 3, 2)
    x = kir.buffer("x", [lower.size_of(H)])
    i, u = kir.axis("i", lower.size_of(OH)), kir.axis("u", 3)
    inside = kir.Load(x, (kir.strided([(i, 2), (u, 1)], 0),))         # no pad needed
    assert inside.pad is None and inside.inside == frozenset({0})
    with pytest.raises(kir.IRError, match="pad"):
        kir.Load(x, (kir.strided([(i, 2), (u, 1)], -1),))              # can read x[-1]
    k = kir.kernel("k", [kir.output("o", [i], kir.reduce_sum(u, inside))])
    ck, _, _ = kir.canonicalize(lower._with_rules(k))
    assert ck.derived and next(iter(ck.derived.values())).div == 2


def test_static_compile_of_a_global_pool_matches_float64():
    """Pooling to one cell is now the window sum over H * W (one division); a static compile keeps
    its float64 first call check and agrees with torch."""
    net = nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()).eval()
    x = rnd(2, 3, 9, 13)
    cp = compile_program(ir.import_module(net, (x,)), "cpu", "float32", deterministic=True)
    assert torch.allclose(cp([x])[0], net(x), atol=1e-6, rtol=1e-5)


# ----------------------------------------------------------------------------- shapes03b


def _bitwise_six(net, example, sizes, device, dims=(8, 96), channels_last=False):
    """One compile over symbolic H, W: Truestar kernels only, bitwise the static compile at the six
    sizes, close to float64 at two of them, TS1420 (never a compile) outside the declared range."""
    ax = [{1: "H", 2: "W"}] if channels_last else [{2: "H", 3: "W"}]
    dp = compile_dynamic(net, (example,), axes=ax, dims={"H": dims, "W": dims}, device=device)
    kinds = _kinds(dp)
    assert "library" not in kinds and "fallback" not in kinds, kinds
    lead, c = example.shape[0], example.shape[3 if channels_last else 1]
    mk = (lambda h, w: rnd(lead, h, w, c)) if channels_last else (lambda h, w: rnd(lead, c, h, w))
    rows = dp.prove([(mk(h, w),) for h, w in sizes])                     # TS1426 on any differing element
    assert [r["differing"] for r in rows] == [0] * len(sizes)
    for h, w in sizes[1:3]:
        x = mk(h, w)
        want = net.double()(x.double())
        net.float()
        got = dp([x.to(device)])[0].double().cpu()
        assert got.shape == want.shape
        assert (got - want).abs().max().item() <= 1e-5 * max(want.abs().max().item(), 1.0)
    assert dp.stats.compiles == 1
    with pytest.raises(DynamicShapeError, match="TS1420"):
        dp([mk(dims[1] + 1, dims[0]).to(device)])
    assert dp.stats.compiles == 1
    return dp


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_and_depthwise_convs_bitwise_static(device):
    """Grouped (2 groups) and depthwise (stride 2, then a channel multiplier of 2) convs over a
    symbolic image size. Before shapes03 every such conv was a library step (silent bit changes)."""
    torch.manual_seed(2)
    net = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1, groups=2), nn.ReLU(), nn.Conv2d(8, 8, 3, 2, 1, groups=8),
                        nn.Conv2d(8, 16, 5, 1, 2, groups=8, bias=False), nn.Conv2d(16, 4, 1)).eval()
    _bitwise_six(net, rnd(2, 8, 40, 36), [(8, 8), (17, 23), (40, 36), (31, 64), (77, 9), (96, 95)], device)


# Six pooling kernels at six sizes each: 320 s alone on 4 cores of the CPU test box, and past the
# suite's 600 s hang guard on a two worker CI runner (run 47708491016). Still a hang guard, at 20 min.
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("device", DEVICES)
def test_average_and_ceil_mode_pooling_bitwise_static(device):
    """avg_pool2d with and without counting the padding, ceil mode max and average pooling, and
    adaptive pooling to 2 x 3 cells, each its own kernel over a symbolic size (each cell's divisor
    and each adaptive window computed in the kernel). Before shapes03b avg_pool2d and adaptive
    pooling to more than one cell were library steps (TS1423), and ceil mode was refused at import."""
    net = nn.Sequential(nn.AvgPool2d(3, 2, 1), nn.AvgPool2d(3, 1, 1, count_include_pad=False),
                        nn.MaxPool2d(3, 2, 0, ceil_mode=True),
                        nn.AvgPool2d(3, 2, 1, ceil_mode=True, count_include_pad=False),
                        nn.AvgPool2d(2, ceil_mode=True), nn.AdaptiveAvgPool2d((2, 3))).eval()
    _bitwise_six(net, rnd(2, 3, 40, 36), [(32, 32), (33, 47), (40, 36), (64, 51), (77, 96), (96, 95)], device,
                 dims=(32, 96))


@pytest.mark.parametrize("device", DEVICES)
def test_adaptive_pool_to_more_cells_than_rows_bitwise_static(device):
    """Adaptive pooling to 5 x 7 cells, including inputs with fewer rows or columns than cells (the
    windows overlap) and sizes that are not multiples of the cell count."""
    net = nn.Sequential(nn.AdaptiveAvgPool2d((5, 7)), nn.Flatten()).eval()
    _bitwise_six(net, rnd(2, 4, 20, 20), [(3, 4), (4, 9), (5, 7), (11, 6), (33, 64), (64, 3)], device, dims=(3, 64))


def test_ceil_mode_that_drops_a_last_window_is_refused_by_name():
    """3 x 3 stride 3 padding 1 in ceil mode: torch drops the last window at some sizes only, so the
    output size is not one rounded quotient; the import names the cause. A fixed size compiles."""
    net = nn.Sequential(nn.MaxPool2d(3, 3, 1, ceil_mode=True)).eval()
    H, W = torch.export.Dim("H", min=8, max=64), torch.export.Dim("W", min=8, max=64)
    with pytest.raises(Exception, match="drop the last window"):
        ir.import_module(net, (rnd(1, 3, 20, 20),), dynamic_shapes=({2: H, 3: W},))
    for h in (19, 20, 21):
        x = rnd(1, 3, h, h)
        cp = compile_program(ir.import_module(net, (x,)), "cpu", "float32", deterministic=True)
        assert torch.equal(cp([x])[0], net(x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["channels_last_1_2", "apart_1_3_keepdim"])
def test_mean_over_two_symbolic_dims_not_the_last_two(device, case):
    """x.mean((1, 2)) of a channels last [N, H, W, C] image and x.mean((1, 3), keepdim=True) of
    [N, H, C, W]: one reduction over H * W (after moving the dims together), so the kernel binds both
    sizes. Before shapes03b the divisor kernel had no input carrying W (ShapeError, CPU and CUDA)."""

    class M(nn.Module):
        def forward(self, x):
            if case == "channels_last_1_2":
                return x.mean((1, 2)) * 2.0
            return x.mean((1, 3), keepdim=True) + 1.0

    sizes = [(3, 7), (5, 9), (11, 13), (24, 7), (63, 33), (64, 64)]
    if case == "channels_last_1_2":
        _bitwise_six(M(), rnd(4, 20, 24, 16), sizes, device, dims=(2, 64), channels_last=True)
        return
    dp = compile_dynamic(M(), (rnd(4, 20, 6, 24),), axes=[{1: "H", 3: "W"}], dims={"H": (2, 64), "W": (2, 64)},
                         device=device)
    rows = dp.prove([(rnd(4, h, 6, w),) for h, w in sizes])
    assert [r["differing"] for r in rows] == [0] * 6
    x = rnd(4, 9, 6, 10)
    got = dp([x.to(device)])[0].double().cpu()
    assert got.shape == (4, 1, 6, 1)
    assert (got - M()(x.double())).abs().max().item() < 1e-6
    assert dp.stats.compiles == 1


def test_a_min_or_max_of_dims_that_differ_by_a_number_folds_to_one_of_them():
    # torch.export records aten.istft output lengths with torch's own Min (newer torch, CI 2.14):
    # Min(15*T + 10, 15*T + 20) - 10 is 15*T for every T; sympy's Min folds it, torch's does not
    import sympy
    import torch.utils._sympy.functions as tsf
    from truestar.ir.core import TensorType, dims_equal, norm_dim, symbol
    T, L = symbol("T"), symbol("L")
    fl = 4 * sympy.floor(L / 4)
    for mn, mx in ((tsf.Min, tsf.Max), (sympy.Min, sympy.Max)):
        assert dims_equal(15 * T, mn(15 * T + 10, 15 * T + 20) - 10)
        assert dims_equal(fl, mn(fl + 8, fl + 16) - 8)
        assert norm_dim(mx(T + 1, T + 3) - 3) == T
        assert TensorType(torch.float64, (2, 15 * T)).same_as(TensorType(torch.float64, (2, mn(15 * T + 10, 15 * T + 20) - 10)))
    # a Min whose arguments can cross stays unfolded and unequal to either argument
    assert not dims_equal(T, tsf.Min(T, L))
