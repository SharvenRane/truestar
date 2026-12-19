"""CPU kernel forms of kernel/cpu_backend.py: tiled contractions (vector and scalar forms),
reduction chains (convolutions), hoisted inner contractions, flat rows, and the lean numba launch
of kernel/compiler.py. Each kernel is compiled twice, with cpu_backend.TILE off (the plain loop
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
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        fs.append(K.compile(k, "cpu"))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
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
        monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
        f = g.compile({"o": o}, "cpu")
        fs.append(f)
        src.append("\n".join(ck.art.source for _, ck in f.kernels))
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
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
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", False)
    key_old = K.kernel_key(k, "cpu")
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", True)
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


# ----------------------------------------------------------------------------- register tiles
# kernel/cpu_shared.contract keeps float32 products and float64 accumulators in LLVM vector
# registers (_tile_ir), and for a linear layer's weight swaps the roles of the two operands so
# that the small one is copied. Each element must still be the plain loop nest's.

@pytest.mark.parametrize("m,n,kd", [(32, 33, 40), (33, 64, 7), (64, 130, 96), (70, 5, 33), (96, 257, 64)])
def test_linear_register_tiles_same_bits(monkeypatch, m, n, kd):
    same_bits(linear(kd), monkeypatch, {"x": (m, kd), "w": (n, kd), "b": (n,)}, seed=m * 7 + n)


def _contract_ref(a, b, rounded=False, reverse=False):
    """The plain loop nest in numpy: exact float64 products of the widened float32 values (the
    float32 products of the contract before kernel/cpu_wide.py when rounded) added to
    float64 accumulators in k order (reverse order on request)."""
    import numpy as np
    acc = np.zeros((a.shape[0], b.shape[1]))
    ks = range(a.shape[1] - 1, -1, -1) if reverse else range(a.shape[1])
    for k in ks:
        if rounded:
            p = (a[:, k:k + 1] * b[k:k + 1, :]).astype(np.float64)
        else:
            p = a[:, k:k + 1].astype(np.float64) * b[k:k + 1, :].astype(np.float64)
        acc = acc + p
    return acc


def _contract_cases():
    import numpy as np
    from numpy.lib.stride_tricks import as_strided
    rng = np.random.default_rng(5)
    for m, kd, n, trans in [(64, 96, 70, True), (64, 96, 70, False), (5, 33, 64, False), (3, 40, 96, True), (2, 41, 13, True),
                            (37, 20, 33, False), (33, 17, 6, True), (4, 0, 32, False)]:
        a = rng.standard_normal((m, kd)).astype(np.float32)
        w = rng.standard_normal((n, kd) if trans else (kd, n)).astype(np.float32)
        if a.size > 10:
            a.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
        b = w.T if trans else w
        va = as_strided(a, shape=(1, 1, m, kd), strides=(0, 0, a.strides[0], a.strides[1]))
        # B has the row dims of A (stride 0 where the load does not index them), as generated code passes
        vb = as_strided(b, shape=(1, 1, m, kd, n), strides=(0, 0, 0, b.strides[0], b.strides[1]))
        yield (m, kd, n, trans), a, np.ascontiguousarray(b), va, vb


def test_contract_register_tiles_match_the_loop_nest():
    """Every vector path of contract (four row tiles, one row tiles, swapped roles, the remainders, an
    empty sum) gives the bits of the plain loop nest written in numpy, with infinities, signed
    zeros, subnormal and huge values in A."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    for case, a, b, va, vb in _contract_cases():
        c = np.full((a.shape[0], b.shape[1]), 7.0)
        S.contract(va, vb, c, 0, a.shape[0])
        ref = _contract_ref(a, b)
        assert np.array_equal(np.isnan(c), np.isnan(ref)), case
        ok = ~np.isnan(ref)
        assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def test_contract_bitwise_check_catches_real_bug_sizes():
    """Planted errors of the size of real bugs: products rounded to float32 first (the contract
    before kernel/cpu_wide.py) and the sum in reverse order both differ from contract's bits
    on the cases above (columns of A over a wide range of scales), so the bitwise check of the
    test before would catch either."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    for case, a, b, va, vb in _contract_cases():
        if a.shape[1] < 8:
            continue
        a = np.where(np.isfinite(a) & (np.abs(a) < 1e20) & (np.abs(a) > 1e-30), a, np.float32(0.5))
        # columns over a wide range of scales: with values of one scale a float64 sum of float32
        # products is exact and its order cannot show
        a = (a * (2.0 ** (12 * (np.arange(a.shape[1]) % 5 - 2)))).astype(np.float32)
        va = a.reshape(1, 1, *a.shape)
        good = _contract_ref(a, b)
        bads = (_contract_ref(a, b, rounded=True), _contract_ref(a, b, reverse=True))
        for view in (np.broadcast_to(b, (1, 1, a.shape[0]) + b.shape), vb):     # columns contiguous; as the case gives
            c = np.empty((a.shape[0], b.shape[1]))
            S.contract(va, view, c, 0, a.shape[0])
            for bad in bads:
                assert not np.array_equal(c.view(np.int64), bad.view(np.int64)), case
            assert np.array_equal(c.view(np.int64), good.view(np.int64)), case


def test_contract_register_tiles_are_used():
    """The register tiles apply to float32 operands with float64 results and to nothing else
    (decided when numba types contract), so the tests above run them."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S
    ok = numba.njit(lambda a, b, c: S._vec_ok(a, b, c))
    f32, f64 = np.zeros((2, 2), np.float32), np.zeros((2, 2))
    assert ok(f32, f32, f64)
    assert not ok(f64, f32, f64) and not ok(f32, f64, f64)


def _conv_ref(x, w, s, p, d, padval, pad, flat=False):
    """conv_pad / conv_plain's nested sums in numpy: per channel c a level sum over kernel rows,
    per row a level sum over the row's taps, each from 0.0; pad: float64 window values (padval
    outside) times widened weights, plain: float32 products. flat: one sum over (c, u, v), a
    planted error (the order of a plain contraction)."""
    import numpy as np
    NB, Ci, H, W = x.shape
    O, _, KH, KW = w.shape
    OH = (H + 2 * p - d * (KH - 1) - 1) // s + 1
    OW = (W + 2 * p - d * (KW - 1) - 1) // s + 1
    xp = np.full((NB, Ci, H + 2 * p + s * OH + d * KH, W + 2 * p + s * OW + d * KW), padval)
    xp[:, :, p:p + H, p:p + W] = x
    a0 = np.zeros((NB, O, OH, OW))
    for c in range(Ci):
        a1 = np.zeros_like(a0)
        for u in range(KH):
            a2 = np.zeros_like(a0)
            for v in range(KW):
                win = xp[:, c, u * d:u * d + s * OH:s, v * d:v * d + s * OW:s][:, None]
                wv = w[None, :, c, u, v, None, None]
                prod = win * wv.astype(np.float64) if pad else win.astype(np.float64) * wv.astype(np.float64)
                if flat:
                    a0 = a0 + prod
                else:
                    a2 = a2 + prod
            a1 = a1 + a2
        a0 = a0 + a1
    return a0


CONV_CASES = [(1, 9, 8, 8, 64, 3, 1, 1, 1, True), (1, 3, 16, 16, 32, 7, 2, 3, 1, True), (2, 5, 9, 7, 40, 3, 1, 2, 2, True),
              (3, 6, 5, 5, 64, 5, 1, 2, 1, True), (1, 7, 8, 8, 96, 1, 2, 0, 1, False), (1, 4, 7, 7, 33, 3, 1, 0, 1, False),
              (1, 5, 3, 3, 32, 3, 1, 1, 1, True), (1, 16, 4, 4, 64, 3, 1, 1, 1, True), (1, 9, 3, 3, 33, 3, 2, 1, 1, True),
              (2, 8, 3, 3, 64, 3, 1, 1, 1, True), (1, 4, 5, 5, 48, 5, 1, 2, 1, True)]   # the last four: windows copied (_convT_ir)


@pytest.mark.parametrize("case", CONV_CASES)
def test_conv_register_tiles_match_the_loop_nest(case):
    """conv_pad and conv_plain (register tiles for 32 channel chunks and pixel pairs, the loop
    nest for the rest) give the bits of the nested sums written in numpy, with infinities,
    signed zeros, subnormal and huge values in x; the flat sum, a planted error of the size of a
    real bug, differs from them."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    NB, Ci, H, W, O, KH, s, p, d, pad = case
    rng = np.random.default_rng(sum(case[:6]))
    x = rng.standard_normal((NB, Ci, H, W)).astype(np.float32)
    w = rng.standard_normal((O, Ci, KH, KH)).astype(np.float32)
    clean = (x * (2.0 ** (12 * (np.arange(Ci) % 5 - 2)))[None, :, None, None]).astype(np.float32)   # wide range of scales
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    ref = _conv_ref(x, w, s, p, d, 0.0, pad)
    c = np.full(ref.shape, 7.0)
    mode = "pad" if pad else "plain"
    tiled = getattr(S, f"conv_{mode}_{KH}x{KH}", None)
    assert (tiled is not None) == ((KH, KH) in S.CONV_TAPS)
    fns = [getattr(S, f"conv_{mode}")] + ([tiled] if tiled is not None else [])
    nan = np.isnan(ref)
    for fn in fns:         # the generic loop nest and the size's register tiles
        c = np.full(ref.shape, 7.0)
        fn(x, w, c, s, s, p, p, d, d, 0.0)
        assert np.array_equal(nan, np.isnan(c))
        assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))
    fn = fns[-1]
    if Ci * KH * KH >= 9:
        fn(clean, w, c, s, s, p, p, d, d, 0.0)
        assert np.array_equal(c.view(np.int64), _conv_ref(clean, w, s, p, d, 0.0, pad).view(np.int64))
        assert not np.array_equal(c.view(np.int64), _conv_ref(clean, w, s, p, d, 0.0, pad, flat=True).view(np.int64))


def test_tile_key_carries_the_shared_kernels(tmp_path, monkeypatch):
    """numba links cpu_shared's kernels into every cached generated kernel and never sees a
    change in them, so the cache key carries a hash of cpu_shared.py: an edit gives a new key
    (a planted stale cache: before this, a kernel cached against old shared code kept running it)."""
    import importlib
    from truestar.kernel import cpu_backend as CB
    assert CB.TILE_VERSION.endswith("." + CB._shared_digest())
    src = os.path.join(os.path.dirname(CB.__file__), "cpu_shared.py")
    text = open(src, "rb").read()
    fake = tmp_path / "kernel"
    fake.mkdir()
    (fake / "cpu_shared.py").write_bytes(text + b"\n# edited\n")
    monkeypatch.setattr(CB, "__file__", str(fake / "cpu_backend.py"))
    assert CB._shared_digest() != CB.TILE_VERSION.split(".", 1)[1]
    del importlib


def test_conv_taps_lists_agree():
    from truestar.kernel import cpu_backend as CB
    from truestar.kernel import cpu_shared as S
    assert tuple(CB.CONV_TAPS) == tuple(S.CONV_TAPS)


@pytest.mark.parametrize("acc", ["float32", "float64"])
def test_shared_kernels_are_external_symbols(monkeypatch, acc):
    """Generated kernels call the shared kernels through registered C symbols (cpu_shared.need,
    cpu_mm32.need under the float32 contract), so numba does not link, optimize and compile the
    shared code again into every kernel (warm compile of resnet18 on OVH: 16.3 s linked, 7.6 s
    external, 10.0 s before the register tiles)."""
    import llvmlite.binding as llb
    from truestar.kernel import cpu_mm32 as MM
    from truestar.kernel import cpu_shared as S
    monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    if acc == "float64":
        f = S.need("contract_c0")
        assert llb.address_of_symbol("truestar_shared_contract_c0") == f.address
        src = K.compile(linear(16), "cpu").art.source
        assert "_sh.bind(kern, [('contract', " in src and "_sh.contract(" in src
        return
    f = MM.need("mm32_c1")         # one cfunc per dtype of C (float32 here)
    assert llb.address_of_symbol("truestar_mm32_mm32_c1") == f.address
    src = K.compile(linear(16), "cpu").art.source
    # registered when numba loads kern (bind), not at the module's import
    assert "_mm.bind(kern, [('mm32', " in src and "_mm.mm32(" in src and "_sh." not in src
    assert "_mm.need(" not in src


def test_cached_shared_kernels_load_in_a_new_process(tmp_path):
    """A second process loads the shared cfuncs and a generated kernel from the disk caches and
    runs them (before the threading layer was started first: LLVM 'Symbol not found:
    allocate_sched', the process aborted)."""
    import subprocess
    import sys
    code = ("import torch\nfrom truestar import kernel as K\ntorch.manual_seed(0)\n"
            "import tests.test_cpu_tiles as T\n"
            "f = K.compile(T.linear(40), 'cpu')\n"
            "x, w, b = torch.randn(64, 40), torch.randn(70, 40), torch.randn(70)\n"
            "print(float(f(x=x, w=w, b=b).sum()))\n")
    env = dict(os.environ, TRUESTAR_CACHE_DIR=str(tmp_path / "k"), NUMBA_CACHE_DIR=str(tmp_path / "n"))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(root, "src"), root, env.get("PYTHONPATH", "")])
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=root,
                           timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.append(r.stdout.strip().splitlines()[-1])
    assert outs[0] == outs[1]


@pytest.mark.parametrize("op,a,b", [("max", 1.0, 0.0), ("min", 2.0, -3.0), ("max", -math.inf, 5.0),
                                    ("min", 0.0, math.inf)])
def test_two_value_guard_reduction_same_bits(monkeypatch, op, a, b):
    """max / min of where(not finite(x), a, b) per row (the optimizer's non finite guard) as a
    count of winners (emit_two_value): the bits of the sequential chain, with NaN, infinities and
    huge values in x, rows with and without a hit."""
    M, N = K.sym("M"), 37
    x = K.buffer("x", (M, N))
    i, r = K.axis("i", M), K.axis("r", N)
    v = x[i, r]
    body = K.where(~((v <= 3.4028234663852886e38) & (v >= -3.4028234663852886e38)), a, b)
    red = K.reduce_max(r, body) if op == "max" else K.reduce_min(r, body)
    k = K.kernel("guard", [K.output("y", (i,), red)])
    old, new = compile_both(k, monkeypatch)
    assert "emit_two_value" not in old.art.source
    assert " += 1 if (" in new.art.source or " += 0 if (" in new.art.source
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    for m in (1, 5, 33):
        xs = fill((m, N), m, True)
        if m > 1:
            xs[1] = 0.5      # a clean row
        assert torch.equal(bits(old(x=xs)), bits(new(x=xs))), (op, m)


# few output pixels, many channels (the deep layers of a CNN at batch 1): _convwide_ir tiles of 4, 8
# or 16 pixel lanes with fused multiply adds; (NB, Ci, H, W, O, K, stride, pad, dilation)
CONVWIDE_CASES = [(1, 9, 3, 3, 41, 3, 2, 1, 1),    # 2 x 2 pixels: 4 lanes, a partial channel tile
                  (1, 6, 4, 2, 40, 3, 1, 1, 1),    # 4 x 2: 8 lanes
                  (1, 7, 4, 4, 36, 3, 1, 1, 1),    # 4 x 4: 16 lanes
                  (2, 5, 3, 3, 64, 3, 2, 1, 1),    # 2 images of 2 x 2: 8 lanes
                  (1, 5, 2, 2, 24, 1, 1, 1, 1),    # 1 x 1 with padding: 16 lanes
                  (1, 3, 4, 4, 17, 5, 2, 2, 1),    # 5 x 5: 4 lanes
                  (1, 2, 6, 6, 16, 7, 2, 3, 1)]    # 7 x 7: 3 x 3 pixels, 16 lanes


@pytest.mark.parametrize("case", CONVWIDE_CASES)
@pytest.mark.parametrize("padval", [0.0, -1.5, 0.1])
def test_conv_few_pixels_fused_tiles_match_the_loop_nest(case, padval):
    """conv_pad's few pixel path (_convwide_run: 4, 8 or 16 pixel lanes, fused multiply adds on
    exact float64 products) gives the bits of the nested sums written in numpy, with infinities,
    signed zeros, subnormal and huge values in x; a padval a float32 cannot hold (0.1) takes the
    multiply then add tiles and gives the same bits. The flat sum, a planted error of real bug
    size, differs."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    NB, Ci, H, W, O, KH, s, p, d = case
    assert hasattr(S, f"_convwide_run_{KH}x{KH}")
    rng = np.random.default_rng(sum(case) + int(padval * 10))
    x = rng.standard_normal((NB, Ci, H, W)).astype(np.float32)
    w = rng.standard_normal((O, Ci, KH, KH)).astype(np.float32)
    clean = (x * (2.0 ** (12 * (np.arange(Ci) % 5 - 2)))[None, :, None, None]).astype(np.float32)
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    tiled = getattr(S, f"conv_pad_{KH}x{KH}")
    for xin in (x, clean):
        ref = _conv_ref(xin, w, s, p, d, padval, True)
        nan = np.isnan(ref)
        for wv in (w, np.asfortranarray(w)):     # contiguous and strided weights
            c = np.full(ref.shape, 7.0)
            tiled(xin, wv, c, s, s, p, p, d, d, padval)
            assert np.array_equal(nan, np.isnan(c))
            assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))
    if KH > 1:     # a 1 x 1 kernel's nested sums are the flat sum
        flat = _conv_ref(clean, w, s, p, d, padval, True, flat=True)
        assert not np.array_equal(c.view(np.int64), flat.view(np.int64))


@pytest.mark.parametrize("padval", [0.0, 0.1])
@pytest.mark.parametrize("case", [(1, 9, 8, 8, 64, 3, 1, 1, 1), (2, 5, 9, 7, 40, 3, 1, 2, 2), (1, 3, 16, 16, 32, 7, 2, 3, 1)])
def test_conv_pixel_pair_tiles_fused_same_bits(case, padval):
    """conv_pad's pixel pair tiles take fused multiply adds for a padval a float32 holds
    (_conv_padf intrinsics) and the multiply then add form otherwise: both give the bits of the
    numpy nested sums."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    NB, Ci, H, W, O, KH, s, p, d = case
    assert hasattr(S, f"_conv_padf_{KH}x{KH}_p2")
    rng = np.random.default_rng(sum(case))
    x = rng.standard_normal((NB, Ci, H, W)).astype(np.float32)
    w = rng.standard_normal((O, Ci, KH, KH)).astype(np.float32)
    x.reshape(-1)[:6] = [np.inf, -np.inf, 1e-40, 3e38, -0.0, 1e30]
    ref = _conv_ref(x, w, s, p, d, padval, True)
    nan = np.isnan(ref)
    c = np.full(ref.shape, 7.0)
    getattr(S, f"conv_pad_{KH}x{KH}")(x, w, c, s, s, p, p, d, d, padval)
    assert np.array_equal(nan, np.isnan(c))
    assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64))


# ----------------------------------------------------------------------------- float64 operands (item 8b)
# contract on float64 operands takes the register tiles with eight float64 lanes: each product rounded
# to float64, then added (no fused multiply add), k in order: the bits of the loop nest.

def _contract_ref64(a, b, reverse=False):
    """The plain loop nest on float64 operands in numpy: acc + (a * b), the product rounded first."""
    import numpy as np
    acc = np.zeros((a.shape[0], b.shape[1]))
    ks = range(a.shape[1] - 1, -1, -1) if reverse else range(a.shape[1])
    for k in ks:
        acc = acc + a[:, k:k + 1] * b[k:k + 1, :]
    return acc


def _contract_fused64(a, b):
    """Planted: the same sum with every step a fused multiply add (one rounding), exact rationals."""
    import numpy as np
    from fractions import Fraction
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            acc = 0.0
            for k in range(a.shape[1]):
                acc = float(Fraction(float(a[i, k])) * Fraction(float(b[k, j])) + Fraction(acc))
            out[i, j] = acc
    return out


def _contract_cases64():
    import numpy as np
    from numpy.lib.stride_tricks import as_strided
    rng = np.random.default_rng(15)
    for m, kd, n, trans in [(64, 96, 70, True), (64, 96, 70, False), (5, 33, 64, False), (3, 40, 96, True),
                            (2, 41, 13, True), (37, 20, 33, False), (33, 17, 6, True), (4, 0, 32, False),
                            (1, 64, 16, True), (8, 24, 40, True)]:
        a = rng.standard_normal((m, kd))
        w = rng.standard_normal((n, kd) if trans else (kd, n))
        if a.size > 10:
            a.reshape(-1)[:7] = [np.inf, -np.inf, 1e-310, 1e300, -0.0, 1e200, -5e-324]
        b = w.T if trans else w
        va = as_strided(a, shape=(1, 1, m, kd), strides=(0, 0, a.strides[0], a.strides[1]))
        vb = as_strided(b, shape=(1, 1, m, kd, n), strides=(0, 0, 0, b.strides[0], b.strides[1]))
        yield (m, kd, n, trans), a, np.ascontiguousarray(b), va, vb


def _same64(c, ref):
    import numpy as np
    if not np.array_equal(np.isnan(c), np.isnan(ref)):
        return False
    ok = ~np.isnan(ref)
    return np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64))


def test_float64_contract_is_the_loop_nest_bit_for_bit():
    """Bits unchanged (passes before and after): float64 operands, every path of contract (four
    row tiles, one row tiles, swapped roles, the 8 x 8 transposed rows of a decode row, the
    remainders, an empty sum), with infinities, signed zeros, subnormals and huge values, give the
    loop nest's acc + (a * b) in k order written in numpy, through the strided views as generated
    code passes them and through C ordered copies."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    for case, a, b, va, vb in _contract_cases64():
        for view in (vb, np.broadcast_to(b, (1, 1, a.shape[0]) + b.shape)):
            c = np.full((a.shape[0], b.shape[1]), 7.0)
            S.contract(va, view, c, 0, a.shape[0])
            assert _same64(c, _contract_ref64(a, b)), case
        if a.shape[0] >= 4:      # rows q0 .. q0 + nr only
            c = np.full((a.shape[0] - 2, b.shape[1]), 7.0)
            S.contract(va, vb, c, 1, a.shape[0] - 2)
            assert _same64(c, _contract_ref64(a, b)[1:-1]), case


def test_float64_contract_takes_the_register_tiles():
    """Fails before (float64 operands ran the numba loops only): contract's register tiles take
    float64 A and B of one dtype with a float64 C, mixed operands keep the loops, and the
    convolution tiles stay float32 only."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S
    ok = numba.njit(lambda a, b, c: S._vec_ok_mm(a, b, c))
    f32, f64 = np.zeros((2, 2), np.float32), np.zeros((2, 2))
    assert ok(f64, f64, f64) and ok(f32, f32, f64)
    assert not ok(f64, f32, f64) and not ok(f32, f64, f64) and not ok(f64, f64, f32)
    conv = numba.njit(lambda a, b, c: S._vec_ok(a, b, c))
    assert conv(f32, f32, f64) and not conv(f64, f64, f64)


def test_float64_tile_ir_has_no_fused_multiply_add():
    """The float64 tiles' IR multiplies then adds (two roundings), the float32 tiles fuse (exact
    products): checked on the emitted LLVM text of one tile of each kind."""
    from llvmlite import ir as lir
    from truestar.kernel import cpu_shared as S

    def emit(f64ops, mv):
        mod = lir.Module()
        i64 = lir.IntType(64)
        fn = lir.Function(mod, lir.FunctionType(lir.VoidType(), [i64] * (6 if mv else 7)), name="t")
        bld = lir.IRBuilder(fn.append_basic_block("e"))
        a = list(fn.args)
        if mv:
            S._mv_ir(bld, *a, f64ops=f64ops)
        else:
            S._tile_ir(bld, [a[0]], a[1], a[2], a[3], a[4], a[5], a[6], 1, S.VEC_COLS, f64ops=f64ops)
        bld.ret_void()
        return str(mod)
    for mv in (False, True):
        d, f = emit(True, mv), emit(False, mv)
        assert "llvm.fma" not in d and "fmul" in d and "fadd" in d and "fpext" not in d
        assert "llvm.fma" in f and "fmul" not in f
        assert "contract" not in d and "fast" not in d


def test_float64_contract_bitwise_check_catches_real_bug_sizes():
    """Planted errors of the size of real bugs: a fused multiply add per step (one rounding instead
    of two) and the sum in reverse order both differ from the float64 tiles' bits, so the bitwise
    test above would catch either."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    rng = np.random.default_rng(16)
    a = rng.standard_normal((8, 24)) * (2.0 ** (20 * (np.arange(24) % 5 - 2)))
    w = rng.standard_normal((40, 24))
    for b in (w.T, np.ascontiguousarray(w.T)):
        va = a.reshape(1, 1, *a.shape)
        vb = np.broadcast_to(b, (1, 1, 8) + b.shape)
        c = np.empty((8, 40))
        S.contract(va, vb, c, 0, 8)
        assert _same64(c, _contract_ref64(a, b))
        for bad in (_contract_fused64(a, b), _contract_ref64(a, b, reverse=True)):
            assert not _same64(c, bad)


def linear64(Kd):
    M, N = K.sym("M"), K.sym("N")
    x, w, b = K.buffer("x", (M, Kd), "float64"), K.buffer("w", (N, Kd), "float64"), K.buffer("b", (N,), "float64")
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("lin64", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[j, r]) + b[j], "float64")])


@pytest.mark.parametrize("m,n,kd", [(1, 9, 33), (3, 8, 5), (4, 130, 17), (33, 64, 7), (64, 130, 96), (96, 257, 64)])
def test_float64_linear_kernel_same_bits_as_the_loop_nests(monkeypatch, m, n, kd):
    """A compiled float64 linear kernel: cpu_backend.TILE off (plain loop nests) and the default (the
    float64 register tiles through contract) give the same bits on clean inputs (first call check on)
    and on inputs with special values (check off), and the default form is the shared contraction."""
    old, new = compile_both(linear64(kd), monkeypatch)
    assert any(f in new.art.source for f in FORMS), new.art.source
    for special in (False, True):
        if special:     # clean inputs first: each form passes its float64 first call check
            monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        g = torch.Generator().manual_seed(m * 31 + n)
        ins = {"x": torch.randn(m, kd, generator=g, dtype=torch.float64) * 1e3,
               "w": torch.randn(n, kd, generator=g, dtype=torch.float64),
               "b": torch.randn(n, generator=g, dtype=torch.float64)}
        if special:
            ins["x"].view(-1)[:6] = torch.tensor([math.inf, -math.inf, 1e-310, 1e300, -0.0, 1e200], dtype=torch.float64)[:min(6, m * kd)]
        a, b = old(**ins), new(**ins)
        a = a["y"] if isinstance(a, dict) else a
        b = b["y"] if isinstance(b, dict) else b
        assert a.dtype == b.dtype == torch.float64
        nan = torch.isnan(a)
        assert torch.equal(nan, torch.isnan(b))
        assert torch.equal(a.view(torch.int64)[~nan], b.view(torch.int64)[~nan]), special


# float64 convolutions (item 8b, project decision 12-01): conv_pad_KxK / conv_plain_KxK on float64 x and
# weights take the pixel pair register tiles with eight float64 lanes, multiply then add, the nested
# sums in the loop nest's order: the loop nest's bits.

CONV64_CASES = [(1, 9, 8, 8, 64, 3, 1, 1, 1, True), (1, 3, 16, 16, 32, 7, 2, 3, 1, True), (2, 5, 9, 7, 40, 3, 1, 2, 2, True),
                (3, 6, 5, 5, 64, 5, 1, 2, 1, True), (1, 7, 8, 8, 96, 1, 2, 0, 1, False), (1, 4, 7, 7, 33, 3, 1, 0, 1, False),
                (2, 3, 9, 9, 64, 7, 1, 0, 1, False), (1, 6, 6, 6, 32, 5, 1, 0, 1, False), (1, 8, 6, 6, 64, 1, 1, 0, 1, True),
                (1, 5, 3, 3, 32, 3, 1, 1, 1, True), (2, 8, 3, 3, 64, 3, 1, 1, 1, True)]


@pytest.mark.parametrize("case", CONV64_CASES)
@pytest.mark.parametrize("padval", [0.0, 0.1])
def test_float64_conv_is_the_loop_nest_bit_for_bit(case, padval):
    """Bits unchanged (passes before and after): float64 x and weights through the generic loop nest
    and the size's tiled entry give the nested sums written in numpy (each product a rounded float64
    multiply), with infinities, signed zeros, subnormal and huge values in x, and a padval that a
    float32 does not hold; the flat sum (a planted order error) differs on clean inputs."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    NB, Ci, H, W, O, KH, s, p, d, pad = case
    if not pad and padval:
        pytest.skip("plain convolutions have no padding")
    rng = np.random.default_rng(sum(case[:6]) + 77)
    x = rng.standard_normal((NB, Ci, H, W))
    w = rng.standard_normal((O, Ci, KH, KH))
    clean = x * (2.0 ** (20 * (np.arange(Ci) % 5 - 2)))[None, :, None, None]
    x.reshape(-1)[:7] = [np.inf, -np.inf, 1e-310, 1e300, -0.0, 1e200, -5e-324]
    mode = "pad" if pad else "plain"
    fns = [getattr(S, f"conv_{mode}"), getattr(S, f"conv_{mode}_{KH}x{KH}")]
    for data, special in ((x, True), (clean, False)):
        ref = _conv_ref(data, w, s, p, d, padval, pad)
        nan = np.isnan(ref)
        for fn in fns:
            c = np.full(ref.shape, 7.0)
            fn(data, w, c, s, s, p, p, d, d, padval)
            assert np.array_equal(nan, np.isnan(c)), (fn, special)
            assert np.array_equal(c[~nan].view(np.int64), ref[~nan].view(np.int64)), (fn, special)
        if not special and Ci * KH * KH >= 9:
            flat = _conv_ref(data, w, s, p, d, padval, pad, flat=True)
            assert not np.array_equal(c.view(np.int64), flat.view(np.int64))


def test_float64_conv_takes_the_pixel_pair_tiles():
    """Fails before (float64 convolutions ran the loop nests only): the pixel pair tiles take float64
    x and weights with a float64 C; mixed dtypes keep the loop nest; the few pixel and window copy
    tiles stay float32 only."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S
    ok = numba.njit(lambda a, b, c: S._vec_ok_cv(a, b, c))
    f32, f64 = np.zeros((2, 2), np.float32), np.zeros((2, 2))
    assert ok(f64, f64, f64) and ok(f32, f32, f64)
    assert not ok(f64, f32, f64) and not ok(f32, f64, f64) and not ok(f64, f64, f32)
    for k in ("1x1", "3x3", "5x5", "7x7"):
        for m in ("pad", "plain"):
            assert hasattr(S, f"_conv_{m}d_{k}_p1") and hasattr(S, f"_conv_{m}d_{k}_p2") and hasattr(S, f"_ctile_{m}_{k}")


def test_float64_conv_ir_has_no_fused_multiply_add():
    """The float64 pixel pair tiles multiply then add (no llvm.fma, no fast math flags) for pad and
    plain; the float32 plain tile fuses (exact products)."""
    from llvmlite import ir as lir
    from truestar.kernel import cpu_shared as S

    def emit(pad, f64ops):
        mod = lir.Module()
        i64, f64 = lir.IntType(64), lir.DoubleType()
        n = 12 + 3 * 2
        types = [i64] * 8 + [f64] + [i64] * (n - 9)
        fn = lir.Function(mod, lir.FunctionType(lir.VoidType(), types), name="t")
        bld = lir.IRBuilder(fn.append_basic_block("e"))
        S._conv_ir(bld, list(fn.args), 3, 3, 2, pad, f64ops=f64ops)
        bld.ret_void()
        return str(mod)
    for pad in (True, False):
        d = emit(pad, True)
        assert "llvm.fma" not in d and "fmul" in d and "fpext" not in d
        assert " contract " not in d and " fast " not in d
    assert "llvm.fma" in emit(False, False)


def _conv64(stride, pad, C=5, O=64, H=9, W=9, KH=3):
    N = K.sym("N")
    OH = (H + 2 * pad - (KH - 1) - 1) // stride + 1
    OW = (W + 2 * pad - (KH - 1) - 1) // stride + 1
    x, w = K.buffer("x", (N, C, H, W), "float64"), K.buffer("w", (O, C, KH, KH), "float64")
    n, o, i, j = K.axis("n", N), K.axis("o", O), K.axis("i", OH), K.axis("j", OW)
    c, u, v = K.axis("c", C), K.axis("u", KH), K.axis("v", KH)
    xl = K.Load(x, (n, c, K.strided([(i, stride), (u, 1)], -pad), K.strided([(j, stride), (v, 1)], -pad)), pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    return K.kernel("conv64", [K.output("y", (n, o, i, j), e, "float64")])


@pytest.mark.parametrize("stride,pad,kh", [(1, 1, 3), (2, 1, 3), (1, 0, 3), (1, 2, 5), (2, 0, 1), (1, 3, 7)])
@pytest.mark.parametrize("batch", [1, 3])
def test_float64_conv_kernel_same_bits_as_the_loop_nests(monkeypatch, stride, pad, kh, batch):
    """A compiled float64 convolution kernel: cpu_backend.TILE off (plain loop nests) and the default
    (float64 pixel pair tiles) give the same bits on clean inputs (first call check on) and on inputs
    with special values (check off)."""
    old, new = compile_both(_conv64(stride, pad, KH=kh), monkeypatch)
    for special in (False, True):
        if special:
            monkeypatch.setenv("TRUESTAR_VERIFY", "off")
        g = torch.Generator().manual_seed(batch * 13 + kh)
        ins = {"x": torch.randn(batch, 5, 9, 9, generator=g, dtype=torch.float64) * 1e3,
               "w": torch.randn(64, 5, kh, kh, generator=g, dtype=torch.float64)}
        if special:
            ins["x"].view(-1)[:6] = torch.tensor([math.inf, -math.inf, 1e-310, 1e300, -0.0, 1e200], dtype=torch.float64)
        a, b = old(**ins), new(**ins)
        a = a["y"] if isinstance(a, dict) else a
        b = b["y"] if isinstance(b, dict) else b
        assert a.dtype == b.dtype == torch.float64
        nan = torch.isnan(a)
        assert torch.equal(nan, torch.isnan(b))
        assert torch.equal(a.view(torch.int64)[~nan], b.view(torch.int64)[~nan]), special


# ----------------------------------------------------------------------------- swapped roles, widened copies
# A linear layer's [out, in] weight (contiguous k, strided columns) at VEC_COLS rows or more: contract
# copies A's rows as float64 columns and each task widens WIDE_ROWS weight rows once to float64, so
# the tile loads float64 on both sides; a float32 product is still exact and still one fused
# multiply add, so every bit stays the loop nest's.

def _wide_views(m, kd, n, dt, seed, lead=1, sa=1, q0=0):
    """A [lead, m, kd] A whose rows and k may be strided (every sa-th element of a wider array), a
    linear layer's weight w [n, kd] read as B [kd, n], and the numpy reference rows q0 .. lead*m."""
    import numpy as np
    from numpy.lib.stride_tricks import as_strided
    rng = np.random.default_rng(seed)
    big = (rng.standard_normal((lead, m, kd * sa + 3)) * (2.0 ** (12 * (np.arange(kd * sa + 3) % 5 - 2)))).astype(dt)
    a3 = big[:, :, :kd * sa:sa]
    if a3.size > 10:
        a3.reshape(-1)[:3] = [np.inf, -0.0, 1e-40 if dt == np.float32 else 1e-310]
    w = rng.standard_normal((n, kd)).astype(dt)
    b = w.T
    va = as_strided(a3, shape=(1, lead, m, kd), strides=(0,) + a3.strides)
    vb = as_strided(b, shape=(1, lead, m, kd, n), strides=(0, 0, 0) + b.strides)
    a2 = np.ascontiguousarray(a3.reshape(lead * m, kd))
    if dt == np.float32:
        ref = _contract_ref(a2, b)
    else:
        ref = _contract_ref64(a2, np.ascontiguousarray(b))
    return va, vb, ref[q0:]


WIDE_CASES = [(32, 5, 2, 1, 1, 0), (33, 40, 7, 1, 1, 0), (64, 1024, 10, 1, 1, 0), (70, 33, 13, 1, 2, 0),
              (100, 17, 64, 1, 1, 3), (40, 9, 6, 2, 3, 0), (257, 3, 25, 1, 1, 0), (35, 2, 3, 1, 1, 0),
              (96, 130, 37, 1, 1, 0)]


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("case", WIDE_CASES)
def test_swapped_roles_widened_copies_match_the_loop_nest(case, dt):
    """Fails before (no _swap_wide): the swapped roles take the float64 copies of both operands
    (_swap_wide holds on these views) and give the loop nest's bits on N not a multiple of the
    tile's WIDE_ROWS, K tails of the eight at a time widening, rows not a multiple of VEC_COLS, a
    strided A, rows of a leading axis, an offset q0, with infinities, signed zeros and subnormals."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    m, kd, n, lead, sa, q0 = case
    dtype = np.float32 if dt == "float32" else np.float64
    va, vb, ref = _wide_views(m, kd, n, dtype, seed=m * 13 + n, lead=lead, sa=sa, q0=q0)
    nr = lead * m - q0
    c = np.full((nr, n), 7.0)
    assert S._swap_wide(va, vb, c, nr)
    S.contract(va, vb, c, q0, nr)
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def test_transposed_block_of_eight_rows():
    """Fails before (no _tr8): an 8 x 8 block of float32 rows (k contiguous, any row stride) is
    stored as its 8 columns widened to float64 (any column stride): the values, NaN payloads,
    signed zeros and subnormals included, bit for bit."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S

    @numba.njit
    def run(a, out, ssr, sdr):
        S._tr8(np.int64(a.ctypes.data), ssr, np.int64(out.ctypes.data), sdr)

    rng = np.random.default_rng(2)
    a = rng.standard_normal((8, 21)).astype(np.float32)
    a[0, :4] = [np.inf, -0.0, 1e-40, -3e38]
    a.view(np.uint32)[1, 2] = 0x7FC01234      # a NaN with a payload
    out = np.full((8, 11), 9.0)
    run(a[:, 5:], out, a.strides[0], out.strides[0])
    want = a[:, 5:13].T.astype(np.float64)
    assert np.array_equal(out[:, :8].view(np.int64), want.view(np.int64))
    assert np.all(out[:, 8:] == 9.0)


# rows, K, N > NARROW_N (the narrow form takes 2 to 16), lead, k stride, q0: blocks of 8 rows, row
# tails, runs of the last row axis shorter than 8 or crossing a block (lead > 1, q0), K tails of 8
# and of the 32 k chunks, a strided k (no transposed blocks)
TR8_CASES = [(64, 1024, 1024, 1, 1, 0), (64, 256, 40, 1, 1, 0), (70, 37, 17, 1, 1, 0), (45, 9, 18, 1, 1, 3),
             (13, 40, 33, 3, 1, 0), (96, 130, 37, 1, 1, 5), (40, 8, 20, 2, 2, 0), (33, 7, 19, 1, 1, 0),
             (5, 64, 24, 7, 1, 1)]


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("case", TR8_CASES)
def test_swapped_roles_transposed_copy_matches_the_loop_nest(case, dt):
    """The swapped roles' copy of A's rows as columns, built from transposed 8 x 8 blocks where the
    rows allow it: the loop nest's bits, with infinities, signed zeros and subnormals."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    m, kd, n, lead, sa, q0 = case
    dtype = np.float32 if dt == "float32" else np.float64
    va, vb, ref = _wide_views(m, kd, n, dtype, seed=m * 7 + n, lead=lead, sa=sa, q0=q0)
    nr = lead * m - q0
    c = np.full((nr, n), 7.0)
    assert S._swap_wide(va, vb, c, nr) and not S.narrow_b(va, vb, c, nr)
    S.contract(va, vb, c, q0, nr)
    assert np.array_equal(np.isnan(c), np.isnan(ref)), case
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64)), case


def test_swapped_roles_widened_copies_scope():
    """Fails before: _swap_wide holds only for one block of B with contiguous k and strided
    columns, at least VEC_COLS rows and register tile operands; and the widened tile's IR loads
    float64 on both sides, fuses each step (exact float32 products) and widens nothing in the loop."""
    import numpy as np
    from llvmlite import ir as lir
    from numpy.lib.stride_tricks import as_strided
    from truestar.kernel import cpu_shared as S
    va, vb, _ = _wide_views(40, 16, 9, np.float32, seed=1)
    c = np.empty((40, 9))
    assert S._swap_wide(va, vb, c, 40)
    assert not S._swap_wide(va, vb, c, S.VEC_COLS - 1)      # too few rows
    w = np.ones((16, 9), np.float32)                         # columns contiguous: not a weight
    assert not S._swap_wide(va, as_strided(w, (1, 1, 40, 16, 9), (0, 0, 0) + w.strides), c, 40)
    w2 = np.ones((40, 9, 16), np.float32).transpose(0, 2, 1)  # a B per row: more than one block
    assert not S._swap_wide(va, as_strided(w2, (1, 1, 40, 16, 9), (0, 0) + w2.strides), c, 40)
    assert not S._swap_wide(va.astype(np.float64), vb, c, 40)   # mixed dtypes keep the loops
    mod = lir.Module()
    i64 = lir.IntType(64)
    fn = lir.Function(mod, lir.FunctionType(lir.VoidType(), [i64] * 7), name="t")
    bld = lir.IRBuilder(fn.append_basic_block("e"))
    a = list(fn.args)
    S._tile_ir(bld, [a[0], a[0]], a[1], a[2], a[3], a[4], a[5], a[6], 2, S.VEC_COLS, pre=True)
    bld.ret_void()
    text = str(mod)
    assert "llvm.fma" in text and "fmul" not in text and "fpext" not in text and "float" not in text


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_full_wide_tile_stores_its_results_in_place(dt):
    """Fails before (no _twc): a full tile of the swapped roles (WIDE_ROWS weight rows by VEC_COLS
    rows of A) stores element [v, u] at C[u, v] of a C with any row stride, transposed in registers
    (_store_t): the loop nest's bits with infinities, signed zeros, subnormal values and (float64)
    products that overflow, and nothing written next to the tile."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S
    dtype = np.float32 if dt == "float32" else np.float64
    rng = np.random.default_rng(3)
    K, R, U = 37, S.WIDE_ROWS, S.VEC_COLS
    w = rng.standard_normal((R, K)).astype(dtype)
    a = rng.standard_normal((U, K)).astype(dtype)
    big = 3e38 if dtype == np.float32 else 1e200
    w[0, :5] = [np.inf, -0.0, 1e-40 if dtype == np.float32 else 5e-320, big, -big]
    a[1, :5] = [2.0, 0.0, 3.0, big, big]
    a[2, 1] = -np.inf
    a[3] = -0.0
    w[4] = 0.0      # the column of row 3: -0.0 products of an accumulator from 0.0 give +0.0
    Wd = w.astype(np.float64)
    At = np.ascontiguousarray(a.astype(np.float64).T)    # [K, VEC_COLS]
    C = np.full((U + 3, R + 5), 9.0)

    @numba.njit
    def run(A, W, At, C, K, scr):
        S._twc(A, np.int64(W.ctypes.data), np.int64(At.ctypes.data), np.int64(C.ctypes.data) + 8 * (scr + 2),
               K, np.int64(W.ctypes.data), 8 * K, scr)

    run(a, Wd, At, C, K, C.shape[1])
    ref = np.zeros((U, R))
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(K):
            p = a[:, k:k + 1].astype(np.float64) * w[:, k].astype(np.float64)[None, :]
            ref = ref + p
    got = C[1:1 + U, 2:2 + R]
    assert np.array_equal(np.isnan(got), np.isnan(ref))
    ok = ~np.isnan(ref)
    assert np.array_equal(got[ok].view(np.int64), ref[ok].view(np.int64))
    assert got[3, 4] == 0.0 and not np.signbit(got[3, 4])
    keep = np.ones(C.shape, bool)
    keep[1:1 + U, 2:2 + R] = False
    assert np.all(C[keep] == 9.0)


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("m,n,kd", [(64, 1024, 256), (70, 13, 9), (33, 6, 40), (100, 25, 1), (96, 12, 0)])
def test_swapped_roles_in_place_stores_of_a_strided_c(dt, m, n, kd):
    """The full tiles' in place stores and the T copy of the tails (weight rows past a multiple of
    WIDE_ROWS, rows past a multiple of VEC_COLS) into a C wider than N: the loop nest's bits, and
    the columns past N untouched."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    dtype = np.float32 if dt == "float32" else np.float64
    va, vb, ref = _wide_views(m, max(kd, 1), n, dtype, seed=m + 3 * n + kd)
    if kd == 0:
        va, vb = va[..., :0], vb[..., :0, :]
        ref = np.zeros((m, n))
    wide = np.full((m, n + 7), 5.0)
    c = wide[:, :n]
    assert kd <= 1 or S._swap_wide(va, vb, c, m)
    S.contract(va, vb, c, 0, m)
    assert np.array_equal(np.isnan(c), np.isnan(ref))
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64))
    assert np.all(wide[:, n:] == 5.0)


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_swapped_roles_task_and_copy_blocks(dt):
    """Fails before (no _at_block, _wide_task): contract's swapped roles as its two parts, each
    callable alone. _at_block builds At block by block (rows as columns, 0.0 past nr); _wide_task f
    widens its weight rows and writes exactly its columns of C (full tiles in place, the tail tile
    through T), with the loop nest's bits (infinities, signed zeros, subnormal values)."""
    import numpy as np
    from truestar.kernel import cpu_shared as S
    dtype = np.float32 if dt == "float32" else np.float64
    m, kd, n = 70, 37, 2 * S.WIDE_ROWS + 1
    va, vb, ref = _wide_views(m, kd, n, dtype, seed=21)
    nmc = (m + S.VEC_COLS - 1) // S.VEC_COLS
    At = np.full((nmc, kd, S.VEC_COLS), 3.0)
    for c in range(nmc * ((kd + 31) // 32)):
        S._at_block(va, At, 0, m, c)
    a2 = va[0, 0].astype(np.float64)
    want = np.zeros((nmc * S.VEC_COLS, kd))
    want[:m] = a2
    got = At.transpose(0, 2, 1).reshape(nmc * S.VEC_COLS, kd)
    assert np.array_equal(got.view(np.int64), want.view(np.int64))
    W, T = np.empty((S.WIDE_ROWS, kd)), np.empty((S.WIDE_ROWS, S.VEC_COLS))
    nmg = (nmc + S.WIDE_GROUP - 1) // S.WIDE_GROUP
    for f in (2, 0):                 # the tail block of weight rows first, then a full one
        c = np.full((m, n), 7.0)
        S._wide_task(va, vb, c, m, At, W, T, f * nmg, nmg)
        cols = np.zeros(n, bool)
        cols[f * S.WIDE_ROWS:(f + 1) * S.WIDE_ROWS] = True
        part = c[:, cols]
        r = ref[:, cols]
        assert np.array_equal(np.isnan(part), np.isnan(r))
        ok = ~np.isnan(r)
        assert np.array_equal(part[ok].view(np.int64), r[ok].view(np.int64)), f
        assert np.all(c[:, ~cols] == 7.0)


@pytest.mark.parametrize("threads", [1, 2, 3])
@pytest.mark.parametrize("m,n,kd", [(64, 1024, 256), (64, 13, 40), (256, 25, 9), (257, 30, 33), (40, 7, 8)])
def test_swapped_roles_chunks_per_thread_same_bits(threads, m, n, kd):
    """At most WIDE_GROUP blocks of rows: one chunk of tasks per thread, each with its own copy of
    A (more blocks of rows, or one task: the shared copy); the loop nest's bits on every thread
    count, with more threads than tasks, row and weight row tails."""
    import numba
    import numpy as np
    from truestar.kernel import cpu_shared as S
    va, vb, ref = _wide_views(m, kd, n, np.float32, seed=m + n)
    keep = numba.get_num_threads()
    try:
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        c = np.full((m, n), 7.0)
        S.contract(va, vb, c, 0, m)
    finally:
        numba.set_num_threads(keep)
    assert np.array_equal(np.isnan(c), np.isnan(ref))
    ok = ~np.isnan(ref)
    assert np.array_equal(c[ok].view(np.int64), ref[ok].view(np.int64))


@pytest.mark.parametrize("m,n,kd", [(32, 7, 1025), (45, 13, 9), (64, 6, 64), (97, 61, 33)])
def test_linear_swapped_widened_same_bits(monkeypatch, m, n, kd):
    """Compiled linear kernels on the widened swapped roles: cpu_backend.TILE off plain loop nests
    and the default give the same bits (clean inputs checked against float64, then special values)."""
    same_bits(linear(kd), monkeypatch, {"x": (m, kd), "w": (n, kd), "b": (n,)}, seed=m * 5 + n)


def test_flat_store_is_one_integer_store_with_the_canonical_nan(monkeypatch):
    """The flat form writes every element through the integer view, without a branch
    (kernel/cpu_bits.py): the old loop nests' bits except NaN, which is the canonical one whatever
    sign and payload the arithmetic left (sqrt of a negative, a NaN input)."""
    M = K.sym("M")
    x = K.buffer("x", (M, 24))
    i, j = K.axis("i", M), K.axis("j", 24)
    k = K.kernel("flat", [K.output("y", (i, j), K.sqrt(x[i, j]) * x[i, j] + x[i, j] * 0.5)])
    old, new = compile_both(k, monkeypatch)
    body = new.art.source[new.art.source.index("def kern("):]
    assert "o0_bits[" in body and "_f32bits(" in body and " if " not in body, body
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")
    t = fill((9, 24), 3, True)
    t[0, :4] = torch.tensor([-1.0, -0.0, float("-nan"), -4.0])
    a, b = old(x=t), new(x=t)
    assert same_as_old(a, b)
    nan = torch.isnan(b)
    assert nan.sum() > 3 and (bits(b)[nan] == CANON).all()
