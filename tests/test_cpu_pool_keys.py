"""The CPU max pool form (kernel/cpu_backend.py emit_pool, kernel/cpu_pool.py order keys): the bits of
a numpy window max with the plain form's rule (a NaN tap gives the canonical NaN, else the largest
tap with -0 < +0), of cpu_backend.POOL off and of the plain loop nests (cpu_backend.TILE off)."""
from __future__ import annotations

import copy
import re
import glob
import os

import numpy as np
import pytest
import torch

numba = pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as B  # noqa: E402
from truestar.kernel import cpu_pool as CP  # noqa: E402
from test_cpu_tiles import same_as_old  # noqa: E402

CANON = 0x7FC00000
NAN_BITS = (0xFFC00000, 0x7FC00000, 0x7F800001, 0xFF812345, 0x7FC12345, 0xFFFFFFFF)


def _f32(bits):
    return np.array([bits], np.uint32).view(np.float32)[0]


def _planted(x, rng):
    """inf, -inf, NaNs of both signs with payloads (a signaling one too), subnormals, and windows of
    -0.0 and +0.0 ties (every value of a plane's corner -0.0, one +0.0 among them, another all -0.0)."""
    flat = x.reshape(-1)
    n = flat.size
    picks = rng.choice(n, size=min(n, 40), replace=False)
    specials = [np.inf, -np.inf, 1e-42, -1e-42, 1.4e-45, -1.4e-45, 3.4e38, -3.4e38]
    specials += [_f32(b) for b in NAN_BITS]
    for k, p in enumerate(picks):
        flat[p] = specials[k % len(specials)]
    N, C, H, W = x.shape
    x[0, 0, :4, :4] = -0.0
    x[0, 0, 1, 2] = 0.0
    if C > 1:
        x[0, 1, :, :] = -0.0
    if C > 2:
        x[0, 2, :, :] = -np.inf
        x[0, 2, H // 2, W // 2] = -1e-44
    return x


def _ref(x, k, s, p, d, ceil):
    """numpy window max: canonical NaN when a tap is a NaN, else the largest tap, +0 over a tie of
    zeros of both signs, minus infinity for a window wholly outside the input."""
    (kh, kw), (sh, sw), (ph, pw), (dh, dw) = k, s, p, d
    N, C, H, W = x.shape

    def size(L, kk, ss, pp, dd):
        span = L + 2 * pp - dd * (kk - 1) - 1
        o = (-(-span // ss) if ceil else span // ss) + 1
        if ceil and (o - 1) * ss >= L + pp:
            o -= 1
        return o
    OH, OW = size(H, kh, sh, ph, dh), size(W, kw, sw, pw, dw)
    out = np.empty((N, C, OH, OW), np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(OH):
                for j in range(OW):
                    vals = [x[n, c, i * sh + u * dh - ph, j * sw + v * dw - pw]
                            for u in range(kh) for v in range(kw)
                            if 0 <= i * sh + u * dh - ph < H and 0 <= j * sw + v * dw - pw < W]
                    if any(np.isnan(t) for t in vals):
                        out[n, c, i, j] = _f32(CANON)
                    elif not vals:
                        out[n, c, i, j] = -np.inf
                    else:
                        m = max(vals)
                        if m == 0:
                            m = np.float32(0.0) if any(not np.signbit(t) for t in vals if t == 0) else np.float32(-0.0)
                        out[n, c, i, j] = m
    return out


def _bits(t):
    return np.ascontiguousarray(t).view(np.uint32)


def test_keys_order_the_values_and_map_back():
    """key_of orders the float32 values with -0 < +0 and every NaN above +inf; value32 of the key of
    a value is the value, of a NaN's key the canonical NaN. The generator's constant is the key of
    minus infinity."""
    assert B.POOL_NEG_KEY == CP.NEG_INF_KEY == CP.key_of(0xFF800000)
    vals = [-np.inf, -3.4e38, -1.0, -1e-42, -1.4e-45, -0.0, 0.0, 1.4e-45, 1e-42, 1.0, 3.4e38, np.inf]
    keys = [CP.key_of(int(np.float32(v).view(np.uint32))) for v in vals]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert all(CP.key_of(b) == CP.NAN_KEY > keys[-1] for b in NAN_BITS)

    @numba.njit
    def roundtrip(a, k, back):
        for i in range(a.size):
            k[i] = CP.key32(a[i])
            back[i] = CP.value32(k[i])

    a = np.array(vals + [_f32(b) for b in NAN_BITS], np.float32)
    k = np.empty(a.size, np.int32)
    back = np.empty(a.size, np.float32)
    roundtrip(a, k, back)
    assert list(k[:len(vals)]) == keys and all(int(t) == CP.NAN_KEY for t in k[len(vals):])
    assert np.array_equal(_bits(back[:len(vals)]), _bits(a[:len(vals)]))
    assert all(int(t) == CANON for t in _bits(back[len(vals):]))


# (N, C, H, W, kernel, stride, pad, dilation, ceil): resnet18's pool, odd sizes, two images,
# stride 1, a dilation, a 5 x 5 window, non square windows, ceil mode
CASES = [(1, 64, 32, 32, 3, 2, 1, 1, False), (2, 3, 9, 11, 3, 2, 1, 1, False), (1, 5, 7, 6, 2, 2, 0, 1, False),
         (1, 4, 10, 13, 3, 1, 1, 1, False), (2, 3, 11, 9, 3, 2, 1, 2, False), (1, 3, 8, 9, 5, 3, 2, 1, False),
         (1, 3, 7, 10, (3, 2), (2, 1), (1, 0), 1, False), (1, 3, 8, 8, 3, 2, 0, 1, True),
         (2, 3, 9, 7, (2, 3), 2, (1, 1), 1, True)]


def _pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _sources(cache):
    return [open(f).read() for f in glob.glob(os.path.join(cache, "numba", "k_*.py")) if "_serial" not in f]


def _run(model, x, xs, monkeypatch, tmp_path, name, env):
    from truestar import ir
    from truestar.compiler import compile_program
    for k in ("truestar.kernel.cpu_backend.TILE", "truestar.kernel.cpu_backend.POOL"):
        monkeypatch.setattr(k, True)
    for k, v in env.items():
        monkeypatch.setattr(k, v)
    cache = str(tmp_path / name)
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", cache)
    K.clear_memory_cache()
    prog = ir.import_module(copy.deepcopy(model).double(), (x.double(),))
    cp = compile_program(prog, "cpu", "float32")
    a = cp([x])
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    b = cp([xs])
    monkeypatch.delenv("TRUESTAR_VERIFY")
    return a, b, _sources(cache)


@pytest.mark.parametrize("case", CASES)
def test_pool_form_gives_the_window_max_bits(case, monkeypatch, tmp_path):
    """The pool form is taken (its kernel calls the order keys; not with cpu_backend.POOL off), and its
    output is bit for bit the numpy window max, the cpu_backend.POOL off kernel's and the plain loop
    nests' (up to the NaN those leave to LLVM), on clean inputs and on NaN, inf, -0.0 and subnormal ones."""
    N, C, H, W, k, s, p, d, ceil = case
    k, s, p, d = _pair(k), _pair(s), _pair(p), _pair(d)
    model = torch.nn.MaxPool2d(k, s, p, d, ceil_mode=ceil).eval()
    rng = np.random.default_rng(N * 1000 + C * 100 + H * 10 + W)
    x = torch.from_numpy(rng.standard_normal((N, C, H, W)).astype(np.float32))
    xs = torch.from_numpy(_planted(x.numpy().copy(), rng))
    outs = {}
    for name, env in (("on", {}), ("old", {"truestar.kernel.cpu_backend.POOL": False}), ("tile0", {"truestar.kernel.cpu_backend.TILE": False})):
        a, b, srcs = _run(model, x, xs, monkeypatch, tmp_path, name, env)
        outs[name] = (a[0].numpy(), b[0].numpy())
        uses = any("_pkey(" in t for t in srcs)
        assert uses == (name == "on"), name
    for xin, got in zip((x.numpy(), xs.numpy()), outs["on"]):
        ref = _ref(xin, k, s, p, d, ceil)
        assert got.shape == ref.shape
        assert np.array_equal(_bits(got), _bits(ref))
    for t in (0, 1):
        assert np.array_equal(_bits(outs["on"][t]), _bits(outs["old"][t]))
        assert same_as_old(torch.from_numpy(outs["tile0"][t]), torch.from_numpy(outs["on"][t]))
    assert np.isnan(outs["on"][1]).any()


class _Stem(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c = torch.nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.b = torch.nn.BatchNorm2d(64)
        self.p = torch.nn.MaxPool2d(3, 2, 1)
        self.c2 = torch.nn.Conv2d(64, 64, 3, 1, 1, bias=False)

    def forward(self, x):
        y = self.p(torch.relu(self.b(self.c(x))))
        return y, self.c2(y)


@pytest.mark.parametrize("acc", ["float64", "float32"])
def test_compiled_stem_and_pool_keep_the_bits(monkeypatch, tmp_path, acc):
    """A resnet stem (conv, bn, relu), its max pool, and the 3 x 3 conv that reads the pool's padded
    feed, at batch 1 (the feed's case; two images are in the cases above): the pool kernel takes the
    pool form and stores the feed (float64 widened values under TRUESTAR_CPU_ACC=float64, float32
    ones under the float32 contract), and both outputs keep the bits of cpu_backend.POOL off and of
    the plain loop nests, on clean inputs and on inputs with inf, NaN, -0.0 and subnormals."""
    if acc == "float32":
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    torch.manual_seed(11)
    m = _Stem().eval()
    with torch.no_grad():
        m.b.running_mean.uniform_(-0.5, 0.5)
        m.b.running_var.uniform_(0.5, 2.0)
        m.b.bias.uniform_(-0.5, 0.5)
    x = torch.randn(1, 3, 64, 64)
    xs = x.clone()
    xs[0, 0, 5, 7:11] = torch.tensor([float("inf"), float("nan"), -float("inf"), 3e38])
    xs[0, 1, 20:30, 20:30] = -0.0
    xs[0, 2, 3, :4] = torch.tensor([1e-41, -1e-44, 0.0, -0.0])
    outs = {}
    for name, env in (("on", {}), ("old", {"truestar.kernel.cpu_backend.POOL": False}), ("tile0", {"truestar.kernel.cpu_backend.TILE": False})):
        a, b, srcs = _run(m, x, xs, monkeypatch, tmp_path, name, env)
        outs[name] = (a, b)
        pool = [t for t in srcs if "_pkey(" in t]
        if name == "on":
            # with the padded feed: its store one row and one column into the border
            store = re.findall(r"_bits\[[^\]]*\+ 1\), \([^\]]*\+ 1\)\] = (_f\d\dbits)\(", pool[0])
            assert len(pool) == 1 and store == ["_f64bits" if acc == "float64" else "_f32bits"], store
        else:
            assert not pool
    for t in (0, 1):
        for i in (0, 1):
            on, old, t0 = outs["on"][t][i], outs["old"][t][i], outs["tile0"][t][i]
            assert torch.equal(on.view(torch.int32), old.view(torch.int32)), (t, i)
            assert same_as_old(t0, on), (t, i)
    assert torch.isnan(outs["on"][1][0]).any()
    with torch.no_grad():
        ref = copy.deepcopy(m).double()(x.double())
    assert torch.allclose(outs["on"][0][1].double(), ref[1], rtol=1e-4, atol=1e-4)


def test_pool_plan_declines_other_kernels():
    """A float32 max over two taps of a float32 load at strided rows and columns is a pool; a sum, a
    zero pad or a float64 output is not."""
    from truestar.kernel import ir
    n, c, i, j = (ir.Axis(nm, s) for nm, s in (("n", 1), ("c", 2), ("i", 4), ("j", 4)))
    u, v = ir.Axis("u", 3), ir.Axis("v", 3)
    xb = ir.Buffer("x", (1, 2, 8, 8), "float32")

    def st(a, t):
        return ir.Strided([ir.Term(a, 2), ir.Term(t, 1)], -1)
    load = ir.Load(xb, (n, c, st(i, u), st(j, v)), -float("inf"))
    pool = ir.Output("o", (n, c, i, j), ir.Reduce("max", u, ir.Reduce("max", v, load)), "float32")
    assert B.pool_plan(pool) is not None
    assert B.pool_plan(pool)[2:] == ((3, 2, 1, 1, 8), (3, 2, 1, 1, 8))
    summed = ir.Output("o", (n, c, i, j), ir.Reduce("sum", u, ir.Reduce("max", v, load)), "float32")
    assert B.pool_plan(summed) is None
    zero_pad = ir.Load(xb, (n, c, st(i, u), st(j, v)), 0.0)
    assert B.pool_plan(ir.Output("o", (n, c, i, j), ir.Reduce("max", u, ir.Reduce("max", v, zero_pad)),
                                 "float32")) is None
    wide = ir.Output("o", (n, c, i, j), ir.Reduce("max", u, ir.Reduce("max", v, load)), "float64")
    assert B.pool_plan(wide) is None
