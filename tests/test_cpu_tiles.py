"""CPU kernel forms of kernel/cpu_backend.py: tiled contractions (vector and scalar forms),
reduction chains (convolutions), hoisted inner contractions, flat rows, and the lean numba launch
of kernel/compiler.py. Each kernel is compiled twice, with TRUESTAR_CPU_TILE=0 (the plain loop
nests from before) and with the default, and both must give the same bits on the same inputs,
with infinities, signed zeros, subnormal and huge values; a NaN result is the one canonical quiet
NaN in the new forms, in every form and at every batch size. On clean inputs every compiled
kernel also passes its first call check against the float64 reference.
"""

import math
import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import compiler as KC  # noqa: E402

SPECIAL = [math.nan, math.inf, -math.inf, 1e-40, -1e-40, 3e38, -3e38, 0.0, -0.0, 1e30]


def fill(shape, seed, special):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(*shape, generator=g)
    if special and t.numel() >= 2 * len(SPECIAL):
        flat = t.view(-1)
        idx = torch.randperm(flat.numel(), generator=g)[:len(SPECIAL)]
        flat[idx] = torch.tensor(SPECIAL)
    return t


def bits(t):
    return t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t


CANON = 0x7FC00000


def same_as_old(old, new):
    """The new forms give the old bits everywhere except NaN, where they give the one canonical
    quiet NaN (the old loop nests leave a NaN's sign to LLVM)."""
    nan = torch.isnan(old)
    if not torch.equal(nan, torch.isnan(new)):
        return False
    if not torch.equal(bits(old)[~nan], bits(new)[~nan]):
        return False
    nb, ob = bits(new)[nan], bits(old)[nan]
    return bool(((nb == CANON) | (nb == ob)).all())   # kernels on the plain path keep their NaN


def compile_both(k, monkeypatch):
    fs = []
    for tile in ("0", "1"):
        monkeypatch.setenv("TRUESTAR_CPU_TILE", tile)
        fs.append(K.compile(k, "cpu"))
    monkeypatch.delenv("TRUESTAR_CPU_TILE")
    return fs


FORMS = ("tiled contraction", "shared contraction")


def same_bits(k, monkeypatch, shapes, seed=0, form=FORMS):
    """Old and new forms on clean inputs (each checked against float64 on its first call), then
    on inputs with special values (checks off: float32 overflow is the point there)."""
    old, new = compile_both(k, monkeypatch)
    forms = (form,) if isinstance(form, str) else form
    assert not any(f in old.art.source for f in forms)
    assert any(f in new.art.source for f in forms), new.art.source
    for special in (False, True):
        if special:
            monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        ins = {n: fill(s, seed + i, special) for i, (n, s) in enumerate(sorted(shapes.items()))}
        a, b = old(**ins), new(**ins)
        a = a if isinstance(a, dict) else {"y": a}
        b = b if isinstance(b, dict) else {"y": b}
        for n in a:
            assert a[n].shape == b[n].shape
            assert same_as_old(a[n], b[n]), (n, special, _diff(a[n], b[n]))
    return old, new


def _diff(a, b):
    """The first differing entries: index, old value and bits, new value and bits."""
    idx = (bits(a) != bits(b)).nonzero()[:4].tolist()
    return [(i, float(a[tuple(i)]), hex(int(bits(a)[tuple(i)]) & 0xFFFFFFFF), float(b[tuple(i)]),
             hex(int(bits(b)[tuple(i)]) & 0xFFFFFFFF)) for i in idx]


# ----------------------------------------------------------------------------- kernels

def linear(Kd):
    M, N = K.sym("M"), K.sym("N")
    x, w, b = K.buffer("x", (M, Kd)), K.buffer("w", (N, Kd)), K.buffer("b", (N,))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("lin", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[j, r]) + b[j])])


@pytest.mark.parametrize("m,n,kd", [(1, 1, 1), (1, 9, 33), (3, 8, 5), (4, 130, 17), (5, 257, 3),
                                    (17, 7, 64), (9, 128, 8)])
def test_linear_same_bits(monkeypatch, m, n, kd):
    same_bits(linear(kd), monkeypatch, {"x": (m, kd), "w": (n, kd), "b": (n,)}, seed=m * 100 + n)


def test_matmul_columns_contiguous_same_bits(monkeypatch):
    M, N, Kd = K.sym("M"), K.sym("N"), 19
    a, b = K.buffer("a", (M, Kd)), K.buffer("b", (Kd, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    k = K.kernel("mm", [K.output("y", (i, j), K.relu(K.reduce_sum(r, a[i, r] * b[r, j])))])
    for m, n in ((1, 300), (6, 129), (2, 5)):
        same_bits(k, monkeypatch, {"a": (m, Kd), "b": (Kd, n)})


def test_batched_scores_moved_column_same_bits(monkeypatch):
    """q k^T over 4 dims: k is read through a copy with the key dimension last."""
    T, S, E = K.sym("T"), K.sym("S"), 16
    q, kk = K.buffer("q", (2, 3, T, E)), K.buffer("k", (2, 3, S, E))
    b, h, t, s, e = K.axis("b", 2), K.axis("h", 3), K.axis("t", T), K.axis("s", S), K.axis("e", E)
    kern = K.kernel("sc", [K.output("y", (b, h, t, s), K.reduce_sum(e, q[b, h, t, e] * kk[b, h, s, e]) * 0.25)])
    for tt, ss in ((1, 40), (5, 3), (7, 131)):
        same_bits(kern, monkeypatch, {"q": (2, 3, tt, E), "k": (2, 3, ss, E)})


def test_gated_twin_products_same_bits(monkeypatch):
    M, N, Kd = K.sym("M"), K.sym("N"), 24
    x, wg, wu = K.buffer("x", (M, Kd)), K.buffer("wg", (N, Kd)), K.buffer("wu", (N, Kd))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    g = K.ir.round32(K.reduce_sum(r, x[i, r] * wg[j, r]))
    u = K.ir.round32(K.reduce_sum(r, x[i, r] * wu[j, r]))
    k = K.kernel("glu", [K.output("y", (i, j), g * K.sigmoid(g) * u)])
    for m, n in ((1, 70), (3, 9), (8, 260)):
        same_bits(k, monkeypatch, {"x": (m, Kd), "wg": (n, Kd), "wu": (n, Kd)})


def _rms_linear(N, Kd):
    M = K.sym("M")
    x, w, res, g = K.buffer("x", (M, Kd)), K.buffer("w", (N, Kd)), K.buffer("res", (M, N)), K.buffer("g", (N,))
    i, j, c, r = K.axis("i", M), K.axis("j", N), K.axis("c", N), K.axis("r", Kd)

    def h(a):
        return K.ir.round32(res[i, a] + K.ir.round32(K.reduce_sum(r, x[i, r] * w[a, r])))

    stats = K.reduce_sum(c, h(c) * h(c))
    return K.kernel("rmsl", [K.output("y", (i, j), h(j) * K.rsqrt(stats / float(N) + 1e-6) * g[j])])


@pytest.mark.parametrize("m", [1, 5, 15, 16, 21])
def test_hoisted_inner_contraction_same_bits(monkeypatch, m):
    """A matmul inside a fused residual plus RMSNorm: both branches (one tiled product below
    HOIST_ROWS rows, per row slices from there on)."""
    N, Kd = 40, 33
    same_bits(_rms_linear(N, Kd), monkeypatch, {"x": (m, Kd), "w": (N, Kd), "res": (m, N), "g": (N,)},
              form="hoisted inner contractions")


@pytest.mark.parametrize("n,nq", [(1, 1), (37, 1), (20, 20)])
def test_attention_scores_hoisted_same_bits(monkeypatch, n, nq):
    g = K.Graph()
    B, H, N, M, D = 2, 3, K.sym("N"), K.sym("M"), 16
    q = g.input("q", (B, H, M, D))
    k = g.input("k", (B, H, N, D))
    v = g.input("v", (B, H, N, D))
    o = g.softmax((q @ k.T) * (D ** -0.5)) @ v
    fs, src = [], []
    for tile in ("0", "1"):
        monkeypatch.setenv("TRUESTAR_CPU_TILE", tile)
        f = g.compile({"o": o}, "cpu")
        fs.append(f)
        src.append("\n".join(ck.art.source for _, ck in f.kernels))
    monkeypatch.delenv("TRUESTAR_CPU_TILE")
    assert "hoisted inner contractions" in src[1] and "hoisted inner contractions" not in src[0]
    for special in (False, True):
        if special:
            monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        ins = {"q": fill((B, H, nq, D), 1, special), "k": fill((B, H, n, D), 2, special),
               "v": fill((B, H, n, D), 3, special)}
        a, b = fs[0](**ins)["o"], fs[1](**ins)["o"]
        assert same_as_old(a, b), special


def _conv(stride, pad, dil, C=5, O=7, H=9, W=8, KH=3, KW=2):
    N = K.sym("N")
    OH = (H + 2 * pad - dil * (KH - 1) - 1) // stride + 1
    OW = (W + 2 * pad - dil * (KW - 1) - 1) // stride + 1
    x, w, b = K.buffer("x", (N, C, H, W)), K.buffer("w", (O, C, KH, KW)), K.buffer("b", (O,))
    n, o, i, j = K.axis("n", N), K.axis("o", O), K.axis("i", OH), K.axis("j", OW)
    c, u, v = K.axis("c", C), K.axis("u", KH), K.axis("v", KW)
    xl = K.Load(x, (n, c, K.strided([(i, stride), (u, dil)], -pad), K.strided([(j, stride), (v, dil)], -pad)),
                pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    return K.kernel("conv", [K.output("y", (n, o, i, j), K.relu(e + b[o]))])


@pytest.mark.parametrize("stride,pad,dil", [(1, 1, 1), (2, 1, 1), (2, 2, 2), (3, 0, 1)])
@pytest.mark.parametrize("batch", [1, 3])
def test_conv_chain_same_bits(monkeypatch, stride, pad, dil, batch):
    same_bits(_conv(stride, pad, dil), monkeypatch, {"x": (batch, 5, 9, 8), "w": (7, 5, 3, 2), "b": (7,)})


def test_one_axis_output_same_bits(monkeypatch):
    """No outer axes: one row, still split over its columns."""
    N, Kd = K.sym("N"), 50
    x, w = K.buffer("x", (Kd,)), K.buffer("w", (N, Kd))
    j, r = K.axis("j", N), K.axis("r", Kd)
    k = K.kernel("gemv", [K.output("y", (j,), K.reduce_sum(r, x[r] * w[j, r]))])
    for n in (1, 8, 77):
        same_bits(k, monkeypatch, {"x": (Kd,), "w": (n, Kd)})


def test_flat_rows_layer_norm_same_bits(monkeypatch):
    """Row statistics over the last axis of a [1, T, D] output: one parallel loop over all rows."""
    T, D = K.sym("T"), 48
    x = K.buffer("x", (1, T, D))
    a, t, d, c = K.axis("a", 1), K.axis("t", T), K.axis("d", D), K.axis("c", D)
    mean = K.reduce_sum(c, x[a, t, c]) / float(D)
    var = K.reduce_sum(c, (x[a, t, c] - mean) * (x[a, t, c] - mean)) / float(D)
    k = K.kernel("ln", [K.output("y", (a, t, d), (x[a, t, d] - mean) * K.rsqrt(var + 1e-5))])
    old, new = compile_both(k, monkeypatch)
    assert "numba.prange(1)" in old.art.source            # before: parallel over the batch of 1
    assert "numba.prange(nr" in new.art.source
    for tt in (1, 9):
        ins = {"x": fill((1, tt, D), tt, False)}
        assert same_as_old(old(**ins), new(**ins))


def test_tiling_switch_restores_the_old_key(monkeypatch):
    k = linear(8)
    monkeypatch.setenv("TRUESTAR_CPU_TILE", "0")
    key_old = K.kernel_key(k, "cpu")
    monkeypatch.delenv("TRUESTAR_CPU_TILE")
    assert key_old != K.kernel_key(k, "cpu")


# ----------------------------------------------------------------------------- lean launch

def test_lean_launch_skips_the_name_keyed_path(monkeypatch):
    f = K.compile(linear(16), "cpu")
    x, w, b = fill((6, 16), 1, False), fill((10, 16), 2, False), fill((10,), 3, False)
    first = f.run_args([x, w, b])          # first call: planned and checked through __call__
    assert f.run_args([x, w, b]) is not None   # second: builds the lean plan
    calls = []
    orig = KC.CompiledKernel.__call__

    def spy(self, *a, **kw):
        calls.append(1)
        return orig(self, *a, **kw)

    monkeypatch.setattr(KC.CompiledKernel, "__call__", spy)
    again = f.run_args([x, w, b])
    assert calls == []
    assert torch.equal(bits(first), bits(again))
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")          # a check on every call: never lean
    f.run_args([x, w, b])
    assert calls == [1]
    monkeypatch.delenv("TRUESTAR_VERIFY")
    f.run_args([x[:3], w, b])                             # a new signature: planned and checked first
    assert calls == [1, 1]


def test_conv_and_shortcut_chains_of_two_shapes_same_bits(monkeypatch):
    """A 3x3 convolution plus a strided 1x1 shortcut in one kernel (a ResNet downsampling block):
    two chains of different shapes, each with its own loop nest."""
    N = K.sym("N")
    x, w, s, ws = (K.buffer("x", (N, 4, 6, 6)), K.buffer("w", (9, 4, 3, 3)), K.buffer("s", (N, 3, 11, 11)),
                   K.buffer("ws", (9, 3, 1, 1)))
    n, o, i, j = K.axis("n", N), K.axis("o", 9), K.axis("i", 6), K.axis("j", 6)
    c, u, v = K.axis("c", 4), K.axis("u", 3), K.axis("v", 3)
    c2, u2, v2 = K.axis("c2", 3), K.axis("u2", 1), K.axis("v2", 1)
    xl = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -1), K.strided([(j, 1), (v, 1)], -1)), pad=0.0)
    sl = K.Load(s, (n, c2, K.strided([(i, 2), (u2, 1)]), K.strided([(j, 2), (v2, 1)])))
    e1 = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    e2 = K.reduce_sum(c2, K.reduce_sum(u2, K.reduce_sum(v2, sl * ws[o, c2, u2, v2])))
    k = K.kernel("down", [K.output("y", (n, o, i, j), K.relu(K.ir.round32(e1) + K.ir.round32(e2)))])
    for b in (1, 2):
        same_bits(k, monkeypatch, {"x": (b, 4, 6, 6), "w": (9, 4, 3, 3), "s": (b, 3, 11, 11), "ws": (9, 3, 1, 1)})


# ----------------------------------------------------------------------------- fixed sizes
# With every row axis of fixed size the generator keeps only the branch that size runs.

def _linear_fixed(m, n, kd):
    x, w, b = K.buffer("x", (m, kd)), K.buffer("w", (n, kd)), K.buffer("b", (n,))
    i, j, r = K.axis("i", m), K.axis("j", n), K.axis("r", kd)
    return K.kernel("linf", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[j, r]) + b[j])])


@pytest.mark.parametrize("m", [2, 6, 8])
def test_fixed_rows_keep_one_form_same_bits(monkeypatch, m):
    old, new = same_bits(_linear_fixed(m, 133, 21), monkeypatch, {"x": (m, 21), "w": (133, 21), "b": (133,)})
    assert "shared contraction" in new.art.source


@pytest.mark.parametrize("m", [5, 20])
def test_fixed_rows_hoisted_one_branch_same_bits(monkeypatch, m):
    N, Kd = 40, 33
    x, w, res, g = K.buffer("x", (m, Kd)), K.buffer("w", (N, Kd)), K.buffer("res", (m, N)), K.buffer("g", (N,))
    i, j, c, r = K.axis("i", m), K.axis("j", N), K.axis("c", N), K.axis("r", Kd)

    def h(a):
        return K.ir.round32(res[i, a] + K.ir.round32(K.reduce_sum(r, x[i, r] * w[a, r])))

    k = K.kernel("rmsf", [K.output("y", (i, j), h(j) * K.rsqrt(K.reduce_sum(c, h(c) * h(c)) / float(N) + 1e-6) * g[j])])
    old, new = same_bits(k, monkeypatch, {"x": (m, Kd), "w": (N, Kd), "res": (m, N), "g": (N,)},
                         form="hoisted inner contractions")
    assert "< 16:" not in new.art.source        # the HOIST_ROWS branch is decided by the fixed size


@pytest.mark.parametrize("batch", [1, 2])
def test_fixed_batch_conv_same_bits(monkeypatch, batch):
    x, w, b = K.buffer("x", (batch, 6, 7, 7)), K.buffer("w", (8, 6, 3, 3)), K.buffer("b", (8,))
    n, o, i, j = K.axis("n", batch), K.axis("o", 8), K.axis("i", 7), K.axis("j", 7)
    c, u, v = K.axis("c", 6), K.axis("u", 3), K.axis("v", 3)
    xl = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -1), K.strided([(j, 1), (v, 1)], -1)), pad=0.0)
    k = K.kernel("convf", [K.output("y", (n, o, i, j),
                                    K.relu(K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v]))) + b[o]))])
    old, new = same_bits(k, monkeypatch, {"x": (batch, 6, 7, 7), "w": (8, 6, 3, 3), "b": (8,)})
    assert "shared contraction" in new.art.source



def test_nan_bits_do_not_depend_on_the_form(monkeypatch):
    """Row 0 of a 1 row call (scalar form) and of an 8 row call (vector form with the moved
    weight copy) are the same bits, NaN results included."""
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    f = K.compile(linear(40), "cpu")
    x, w, b = fill((8, 40), 5, True), fill((70, 40), 6, True), fill((70,), 7, True)
    x[0, :3] = torch.tensor([math.nan, math.inf, -math.inf])
    w[:, 1] = 0.0          # inf * 0 = NaN meets the input NaN in every column of row 0
    one, eight = f(x=x[:1].clone(), w=w, b=b), f(x=x, w=w, b=b)
    assert torch.isnan(one).any()
    assert torch.equal(bits(one[0]), bits(eight[0]))
    assert bool((bits(eight)[torch.isnan(eight)] == CANON).all())



# ----------------------------------------------------------------------------- generated tiles
# Bodies that are not a plain product of two loads keep the generated tiled forms.

@pytest.mark.parametrize("m", [1, 3, 9])
def test_generated_tiles_for_other_bodies_same_bits(monkeypatch, m):
    M, N, Kd = K.sym("M"), K.sym("N"), 23
    a, b = K.buffer("a", (M, Kd)), K.buffer("b", (N, Kd))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    k = K.kernel("mmx", [K.output("y", (i, j), K.reduce_sum(r, K.exp(a[i, r] * 0.1) * K.tanh(b[j, r])))])
    old, new = same_bits(k, monkeypatch, {"a": (m, Kd), "b": (70, Kd)}, form="tiled contraction")
    assert "shared contraction" not in new.art.source


@pytest.mark.parametrize("batch", [1, 2])
def test_generated_conv_for_a_scaled_window_same_bits(monkeypatch, batch):
    N = K.sym("N")
    x, w = K.buffer("x", (N, 3, 6, 6)), K.buffer("w", (5, 3, 3, 3))
    n, o, i, j = K.axis("n", N), K.axis("o", 5), K.axis("i", 6), K.axis("j", 6)
    c, u, v = K.axis("c", 3), K.axis("u", 3), K.axis("v", 3)
    xl = K.Load(x, (n, c, K.strided([(i, 1), (u, 1)], -1), K.strided([(j, 1), (v, 1)], -1)), pad=0.0)
    k = K.kernel("convs", [K.output("y", (n, o, i, j),
                                    K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, (xl * 0.5) * w[o, c, u, v]))))])
    old, new = same_bits(k, monkeypatch, {"x": (batch, 3, 6, 6), "w": (5, 3, 3, 3)}, form="tiled contraction")
