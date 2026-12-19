"""The float32 contraction contract of the CPU executor (kernel/cpu_backend.acc_mode, the default
from 0.3.1): one float32 accumulator per output element from +0.0, one fused multiply add per
product in increasing order of the flattened reduction index (a convolution's channel, kernel row
and kernel column are one index), the float32 result handed to the epilogue.

Every compiled result is compared bitwise with tests/cpu_acc_ref.py, which computes the contract in
exact rational arithmetic (one round to nearest even per fma), with tiling on and off: matmul
(K tails, K = 0, strided operands, a batch), convolution (stride, padding, dilation, groups, 1 x 1,
3 x 3, 7 x 7), attention scores and values, special values, and values whose float32 sum depends
on the order and differs from the float64 contract, so the 0.3.0 contract fails these cases (the
test checks it does). The bits are the same at 1, 2 and 3 threads. TRUESTAR_CPU_ACC=float64 still
gives the 0.3.0 bits (the reference's float64 contract).
"""

import copy
import math
import os
import tempfile

import pytest

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
numba = pytest.importorskip("numba")
torch = pytest.importorskip("torch")

import cpu_acc_ref as R  # noqa: E402
from truestar import kernel as K  # noqa: E402

T = 2.0 ** -24


def _matmul_kernel():
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("Kd")
    a, w = K.buffer("a", (M, Kd)), K.buffer("w", (Kd, N))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("mm32", [K.output("y", (i, j), K.reduce_sum(r, a[i, r] * w[r, j]))])


def _linear_kernel():
    """y = x @ w.T + b: the weight read along k, the bias added in the epilogue."""
    M, N, Kd = K.sym("M"), K.sym("N"), K.sym("Kd")
    x, w, b = K.buffer("x", (M, Kd)), K.buffer("w", (N, Kd)), K.buffer("b", (N,))
    i, j, r = K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("lin32", [K.output("y", (i, j), K.reduce_sum(r, x[i, r] * w[j, r]) + b[j])])


def _bmm_kernel():
    B, M, N, Kd = K.sym("B"), K.sym("M"), K.sym("N"), K.sym("Kd")
    a, w = K.buffer("a", (B, M, Kd)), K.buffer("w", (B, Kd, N))
    n, i, j, r = K.axis("n", B), K.axis("i", M), K.axis("j", N), K.axis("r", Kd)
    return K.kernel("bmm32", [K.output("y", (n, i, j), K.reduce_sum(r, a[n, i, r] * w[n, r, j]))])


def _compile(k, monkeypatch, tile="1", acc=None):
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
    monkeypatch.setenv("TRUESTAR_VERIFY", "off")     # special values: the bits are the check here
    if acc is None:
        monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    else:
        monkeypatch.setenv("TRUESTAR_CPU_ACC", acc)
    return K.compile(k, "cpu")


def _rand(shape, seed, spread=True):
    g = np.random.default_rng(seed)
    x = g.standard_normal(shape)
    if spread and x.ndim >= 1 and x.shape[-1]:
        x = x * 2.0 ** (6 * (np.arange(x.shape[-1]) % 5 - 2))    # magnitudes 2^-12 .. 2^12
    return x.astype(np.float32)


def _np(t):
    return t.detach().numpy() if isinstance(t, torch.Tensor) else t


# ----------------------------------------------------------------------------- matmul

@pytest.mark.parametrize("tile", ["0", "1"])
@pytest.mark.parametrize("m,kd,n", [(1, 1, 1), (3, 7, 5), (4, 33, 9), (5, 0, 4), (2, 130, 3), (9, 64, 17)])
def test_matmul_bits_follow_the_float32_contract(monkeypatch, tile, m, kd, n):
    f = _compile(_matmul_kernel(), monkeypatch, tile)
    # the plain loop nest's fma32, or with tiling the float32 register tiles of kernel/cpu_mm32.py;
    # never the float64 contract's products or shared kernels
    assert ("_mm.mm32(" if tile == "1" else "_fma32(") in f.art.source
    assert "_wide(" not in f.art.source and "_sh." not in f.art.source
    a, w = _rand((m, kd), m * 7 + kd), _rand((kd, n), n * 3 + kd, spread=False)
    y = _np(f(a=torch.from_numpy(a), w=torch.from_numpy(w)))
    assert R.same_bits(y, R.matmul(a, w))
    if kd == 0:
        assert (y.view(np.int32) == 0).all()        # +0, never -0


@pytest.mark.parametrize("tile", ["0", "1"])
def test_linear_bias_and_strided_operands(monkeypatch, tile):
    """x a column slice (a row stride twice its length) and w a transposed view: the same bits as
    contiguous copies, the bias added to the float32 sum with one rounding."""
    f = _compile(_linear_kernel(), monkeypatch, tile)
    big = torch.from_numpy(_rand((6, 2 * 19), 11))
    x = big[:, ::2]
    wt = torch.from_numpy(_rand((19, 13), 12, spread=False)).t()       # [13, 19], strides (1, 13)
    b = torch.from_numpy(_rand((13,), 13, spread=False))
    assert not x.is_contiguous() and not wt.is_contiguous()
    y = _np(f(x=x, w=wt, b=b))
    s = R.matmul(x.numpy(), wt.numpy().T)
    assert R.same_bits(y, R.add32(s, b.numpy()))
    y2 = _np(f(x=x.contiguous(), w=wt.contiguous(), b=b))
    assert R.same_bits(y, y2)


@pytest.mark.parametrize("tile", ["0", "1"])
def test_batched_matmul(monkeypatch, tile):
    f = _compile(_bmm_kernel(), monkeypatch, tile)
    a, w = _rand((3, 4, 21), 21), _rand((3, 21, 6), 22, spread=False)
    y = _np(f(a=torch.from_numpy(a), w=torch.from_numpy(w)))
    assert R.same_bits(y, R.matmul(a, w))


# rows of A against columns of B where the float32 contract's order, its fused multiply adds and
# its float32 range matter; B's first column is all ones (the row's plain sum)
_SPECIAL_ROWS = [
    [1.0, T, T, 0.0],                     # float32: 1 (two ties to even); float64 contract: 1 + 2^-23
    [T, T, 1.0, 0.0],                     # the other order: 1 + 2^-23 under both
    [-1.0, 1.0 + 2.0 ** -12, 0.0, 0.0],   # with column 1: fused gives 2^-11 + 2^-24, unfused 2^-11
    [3e38, 3e38, -3e38, 0.0],             # float32 overflows to inf; float64 contract: 3e38
    [3e-23, 5e-23, 7e-23, -1.1e-23],      # with column 2: products near float32's least subnormal
    [math.inf, 1.0, 0.0, 0.0],            # inf
    [math.inf, -math.inf, 0.0, 0.0],      # inf - inf: NaN
    [math.nan, 1.0, 0.0, 0.0],            # NaN
    [-0.0, -0.0, -0.0, -0.0],             # -0 products: +0 (the accumulator starts at +0)
    [1e-40, -1e-40, 1e-40, 3e-45],        # subnormal operands
    [2.0 ** 24, 1.0, 1.0, 1.0],           # float32: 2^24 (ties to even); float64: 2^24 + 4
]


def _special_ab():
    a = np.array(_SPECIAL_ROWS, np.float32)
    b = np.ones((4, 3), np.float32)
    b[:, 1] = [-1.0, 1.0 + 2.0 ** -12, 1.0, 1.0]
    b[0, 1] = 1.0
    b[:, 2] = [1.1e-22, 3.3e-23, 2.7e-23, 1.9e-23]
    a[2, 0], b[0, 1] = -1.0, 1.0
    a[2, 1], b[1, 1] = 1.0 + 2.0 ** -12, 1.0 + 2.0 ** -12
    return a, b


@pytest.mark.parametrize("tile", ["0", "1"])
def test_special_values_and_order_sensitive_sums(monkeypatch, tile):
    a, b = _special_ab()
    want32, want64 = R.matmul(a, b), R.matmul(a, b, "float64")
    differs = [i for i in range(a.shape[0]) if not R.same_bits(want32[i], want64[i])]
    assert {0, 3, 4, 10} <= set(differs), differs       # the old contract fails these rows
    assert want32[0, 0] == 1.0 and want64[0, 0] == 1.0 + 2.0 ** -23
    assert want32[2, 1] == 2.0 ** -11 + 2.0 ** -24       # one rounding per product: fused
    assert math.isinf(want32[3, 0]) and want64[3, 0] == np.float32(3e38)
    assert want32[8, 0] == 0.0 and math.copysign(1.0, want32[8, 0]) > 0
    f = _compile(_matmul_kernel(), monkeypatch, tile)
    y = _np(f(a=torch.from_numpy(a), w=torch.from_numpy(b)))
    assert R.same_bits(y, want32), (y, want32)
    old = _np(_compile(_matmul_kernel(), monkeypatch, tile, acc="float64")(a=torch.from_numpy(a), w=torch.from_numpy(b)))
    assert R.same_bits(old, want64)
    assert not R.same_bits(old, want32)


# ----------------------------------------------------------------------------- convolution

def _conv_kernel(C, O, KH, KW, stride, pad, dil, bias, H, W):
    N = K.sym("N")
    x, w = K.buffer("x", (N, C, H, W)), K.buffer("w", (O, C, KH, KW))
    OH = (H + 2 * pad - dil * (KH - 1) - 1) // stride + 1
    OW = (W + 2 * pad - dil * (KW - 1) - 1) // stride + 1
    n, o, i, j = K.axis("n", N), K.axis("o", O), K.axis("i", OH), K.axis("j", OW)
    c, u, v = K.axis("c", C), K.axis("u", KH), K.axis("v", KW)
    xl = K.Load(x, (n, c, K.strided([(i, stride), (u, dil)], -pad), K.strided([(j, stride), (v, dil)], -pad)),
                pad=0.0)
    e = K.reduce_sum(c, K.reduce_sum(u, K.reduce_sum(v, xl * w[o, c, u, v])))
    ins = []
    if bias:
        b = K.buffer("b", (O,))
        e = e + b[o]
        ins.append(b)
    return K.kernel("conv32", [K.output("y", (n, o, i, j), e)])


@pytest.mark.parametrize("tile", ["0", "1"])
@pytest.mark.parametrize("C,O,KH,stride,pad,dil,H", [
    (5, 4, 1, 1, 0, 1, 6),      # 1 x 1
    (5, 4, 1, 2, 0, 1, 7),      # 1 x 1, stride 2
    (3, 4, 3, 1, 1, 1, 7),      # 3 x 3, padding 1
    (4, 3, 3, 2, 1, 1, 9),      # 3 x 3, stride 2
    (3, 2, 3, 1, 2, 2, 8),      # 3 x 3, dilation 2
    (3, 2, 7, 2, 3, 1, 11),     # 7 x 7 stem shape
])
def test_conv_one_accumulator_in_channel_row_column_order(monkeypatch, tile, C, O, KH, stride, pad, dil, H):
    f = _compile(_conv_kernel(C, O, KH, KH, stride, pad, dil, False, H, H + 1), monkeypatch, tile)
    # the loop nest's fma32, or with tiling the float32 contract's conv tile (cpu_shared.conv_f32_w)
    assert ("_fma32(" if tile == "0" else "_sh.conv_f32_w(") in f.art.source and "_wide(" not in f.art.source
    x, w = _rand((2, C, H, H + 1), C * 100 + H), _rand((O, C, KH, KH), O * 10 + KH, spread=False)
    y = _np(f(x=torch.from_numpy(x), w=torch.from_numpy(w)))
    assert R.same_bits(y, R.conv2d(x, w, stride, pad, dil))


@pytest.mark.parametrize("tile", ["0", "1"])
def test_conv_flat_order_differs_from_nested_sums(monkeypatch, tile):
    """One input channel holds 1 at tap (0, 0) and 2^-24 at the other taps of a 1 x 3 kernel row,
    the next channel 2^-24 everywhere: the flat float32 sum ties at every add (stays 1), while
    the 0.3.0 nested float64 sums give 1 + 5 2^-24, rounded to 1 + 2^-22."""
    x = np.full((1, 2, 1, 3), T, np.float32)
    x[0, 0, 0, 0] = 1.0
    w = np.ones((1, 2, 1, 3), np.float32)
    want = R.conv2d(x, w)
    assert want[0, 0, 0, 0] == 1.0
    assert float(R.conv2d(x, w, contract="float64")[0, 0, 0, 0]) == 1.0 + 4 * T   # 1 + 5 T, ties to even
    f = _compile(_conv_kernel(2, 1, 1, 3, 1, 0, 1, False, 1, 3), monkeypatch, tile)
    y = _np(f(x=torch.from_numpy(x), w=torch.from_numpy(w)))
    assert R.same_bits(y, want)
    old = _compile(_conv_kernel(2, 1, 1, 3, 1, 0, 1, False, 1, 3), monkeypatch, tile, acc="float64")
    assert R.same_bits(_np(old(x=torch.from_numpy(x), w=torch.from_numpy(w))), R.conv2d(x, w, contract="float64"))


class _ConvNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Conv2d(4, 6, 3, padding=1, bias=False)
        self.g = torch.nn.Conv2d(6, 6, 3, stride=2, padding=1, groups=3, bias=False)
        self.s = torch.nn.Conv2d(6, 4, 1, bias=False)

    def forward(self, x):
        y = self.a(x)
        return y, self.g(y), self.s(y)


@pytest.mark.parametrize("tile", ["0", "1"])
def test_compiled_convs_groups_and_one_by_one(monkeypatch, tile):
    """Convs compiled from a torch module (the lowering's CPU weight layouts included) give the
    contract's bits; the first call check passes."""
    from truestar import ir
    from truestar.compiler import compile_program
    monkeypatch.setattr("truestar.kernel.cpu_backend.TILE", tile != "0")
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    torch.manual_seed(3)
    m = _ConvNet().eval()
    x = torch.randn(1, 4, 10, 10)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    y, g, s = compile_program(prog, "cpu", "float32")([x])
    wa, wg, ws = (p.detach().float().numpy() for p in (m.a.weight, m.g.weight, m.s.weight))
    ya = R.conv2d(x.numpy(), wa, 1, 1)
    assert R.same_bits(y.numpy(), ya)
    assert R.same_bits(g.numpy(), R.conv2d(ya, wg, 2, 1, 1, groups=3))
    assert R.same_bits(s.numpy(), R.conv2d(ya, ws))


# ----------------------------------------------------------------------------- attention

def _scores_kernel(D):
    B, L, S = K.sym("B"), K.sym("L"), K.sym("S")
    q, k = K.buffer("q", (B, L, D)), K.buffer("k", (B, S, D))
    n, i, j, c = K.axis("n", B), K.axis("i", L), K.axis("j", S), K.axis("c", D)
    return K.kernel("sc32", [K.output("y", (n, i, j), K.reduce_sum(c, q[n, i, c] * k[n, j, c]))])


def _values_kernel(Dv):
    B, L, S = K.sym("B"), K.sym("L"), K.sym("S")
    p, v = K.buffer("p", (B, L, S)), K.buffer("v", (B, S, Dv))
    n, i, d, r = K.axis("n", B), K.axis("i", L), K.axis("d", Dv), K.axis("r", S)
    return K.kernel("pv32", [K.output("y", (n, i, d), K.reduce_sum(r, p[n, i, r] * v[n, r, d]))])


@pytest.mark.parametrize("tile", ["0", "1"])
def test_attention_scores_and_values(monkeypatch, tile):
    q, k = _rand((2, 5, 16), 1), _rand((2, 7, 16), 2, spread=False)
    f = _compile(_scores_kernel(16), monkeypatch, tile)
    s = _np(f(q=torch.from_numpy(q), k=torch.from_numpy(k)))
    assert R.same_bits(s, R.matmul(q, np.swapaxes(k, 1, 2)))
    p = np.abs(_rand((2, 5, 7), 3, spread=False)) / 8
    v = _rand((2, 7, 8), 4)
    g = _compile(_values_kernel(8), monkeypatch, tile)
    y = _np(g(p=torch.from_numpy(p), v=torch.from_numpy(v)))
    assert R.same_bits(y, R.matmul(p, v))


def test_compiled_attention_passes_its_first_call_check(monkeypatch):
    """A causal attention block compiled from torch: every contraction takes fma32 and the
    program passes its float64 first call check."""
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import cpu_backend as CB
    monkeypatch.delenv("TRUESTAR_CPU_ACC", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY", raising=False)
    sources = []
    gen = CB.generate
    monkeypatch.setattr(CB, "generate", lambda k, o: sources.append(gen(k, o)) or sources[-1])

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = torch.nn.Linear(16, 48)

        def forward(self, x):
            q, k, v = (t.view(2, 6, 2, 8).transpose(1, 2) for t in self.l(x).chunk(3, -1))
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    torch.manual_seed(1)
    m = Attn().eval()
    x = torch.randn(2, 6, 16)
    prog = ir.import_module(copy.deepcopy(m).double(), (x.double(),))
    y = compile_program(prog, "cpu", "float32")([x])[0]
    with torch.no_grad():
        ref = m.double()(x.double())
    assert torch.allclose(y.double(), ref, rtol=1e-5, atol=1e-6)
    assert sources and not any("_wide(" in s or "_sh.contract" in s for s in sources)
    assert sum("_fma32(" in s or "_mm.mm32" in s for s in sources) >= 3


# ----------------------------------------------------------------------------- threads, switch

@pytest.mark.parametrize("tile", ["0", "1"])
def test_same_bits_at_one_two_and_three_threads(monkeypatch, tile):
    f = _compile(_linear_kernel(), monkeypatch, tile)
    g = _compile(_conv_kernel(3, 5, 3, 3, 1, 1, 1, False, 9, 8), monkeypatch, tile)
    x, w, b = _rand((37, 70), 5), _rand((29, 70), 6, spread=False), _rand((29,), 7)
    xc, wc = _rand((3, 3, 9, 8), 8), _rand((5, 3, 3, 3), 9, spread=False)
    keep = numba.get_num_threads()
    outs = []
    try:
        for t in (1, 2, 3):
            numba.set_num_threads(min(t, numba.config.NUMBA_NUM_THREADS))
            outs.append((_np(f(x=torch.from_numpy(x), w=torch.from_numpy(w), b=torch.from_numpy(b))).copy(),
                         _np(g(x=torch.from_numpy(xc), w=torch.from_numpy(wc))).copy()))
    finally:
        numba.set_num_threads(keep)
    for y, c in outs[1:]:
        assert R.same_bits(y, outs[0][0]) and R.same_bits(c, outs[0][1])
    assert R.same_bits(outs[0][0], R.add32(R.matmul(x, w.T), b))
    assert R.same_bits(outs[0][1], R.conv2d(xc, wc, 1, 1))


@pytest.mark.parametrize("tile", ["0", "1"])
def test_float64_switch_keeps_the_old_bits(monkeypatch, tile):
    """TRUESTAR_CPU_ACC=float64: the 0.3.0 contract (exact products, float64 sums, nested per level
    for a convolution), its own kernel key, and other bits than the default."""
    a, w = _rand((6, 45), 31), _rand((45, 10), 32, spread=False)
    old = _compile(_matmul_kernel(), monkeypatch, tile, acc="float64")
    assert "_fma32(" not in old.art.source
    y = _np(old(a=torch.from_numpy(a), w=torch.from_numpy(w)))
    assert R.same_bits(y, R.matmul(a, w, "float64"))
    x, wc = _rand((1, 3, 8, 8), 33), _rand((4, 3, 3, 3), 34, spread=False)
    oc = _compile(_conv_kernel(3, 4, 3, 3, 1, 1, 1, False, 8, 8), monkeypatch, tile, acc="float64")
    assert R.same_bits(_np(oc(x=torch.from_numpy(x), w=torch.from_numpy(wc))), R.conv2d(x, wc, 1, 1, contract="float64"))
    monkeypatch.setenv("TRUESTAR_CPU_ACC", "float64")
    key64 = K.kernel_key(_matmul_kernel(), "cpu")
    monkeypatch.delenv("TRUESTAR_CPU_ACC")
    assert key64 != K.kernel_key(_matmul_kernel(), "cpu")


def test_unknown_switch_value_is_refused(monkeypatch):
    from truestar.kernel import cpu_backend as CB
    monkeypatch.setenv("TRUESTAR_CPU_ACC", "float16")
    with pytest.raises(ValueError, match="TRUESTAR_CPU_ACC"):
        CB.acc_mode()
    monkeypatch.setenv("TRUESTAR_CPU_ACC", " Float64 ")
    assert CB.acc_mode() == "float64" and CB.product_version() == CB.PRODUCT_VERSION_F64
    monkeypatch.delenv("TRUESTAR_CPU_ACC")
    assert CB.acc_mode() == "float32" and CB.product_version() == CB.PRODUCT_VERSION


def test_squares_and_one_tensor_products_keep_float64_sums(monkeypatch):
    """A sum of d * d (a variance, a norm) or of x * y over the same axes is not a contraction:
    it keeps the float64 accumulator (no fma32 in the source)."""
    M, N = K.sym("M"), K.sym("N")
    x, y = K.buffer("x", (M, N)), K.buffer("y", (M, N))
    i, r = K.axis("i", M), K.axis("r", N)
    k = K.kernel("sq", [K.output("s", (i,), K.reduce_sum(r, x[i, r] * x[i, r])),
                        K.output("t", (i,), K.reduce_sum(r, x[i, r] * y[i, r]))])
    f = _compile(k, monkeypatch, "0")
    assert "_fma32(" not in f.art.source


# ----------------------------------------------------------------------------- the array forms

def test_array_fma_and_matmul_equal_the_rational_reference():
    """cpu_acc_ref.fma32_array (round to odd in float64) gives fma32's bits element by element:
    random magnitudes over the whole float32 range, special values, cancellations and exact ties
    (a product of half an ulp of c, with and without a lower bit beyond it); matmul_array gives
    matmul's under both contracts, a broadcast batch included."""
    g = np.random.default_rng(0)
    n = 20000
    sp = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0 ** -149, -2.0 ** -149,
                   3.4e38, 2.0 ** -126, 1 + 2.0 ** -23], np.float32)

    def draw():
        with np.errstate(over="ignore"):
            x = (g.standard_normal(n) * 2.0 ** g.integers(-150, 128, n)).astype(np.float32)
        pick = g.random(n) < 0.1
        x[pick] = sp[g.integers(0, len(sp), pick.sum())]
        return x

    a, b, c = draw(), draw(), draw()
    cut = g.random(n) < 0.3                               # c = -fl(a b): the exact error remains
    with np.errstate(over="ignore", invalid="ignore"):
        c[cut] = -(a[cut].astype(np.float64) * b[cut]).astype(np.float32)
    # ties: c = m 2^e with m odd, a b = half its ulp, plus or minus 2^-60 of it (not a tie)
    m = (g.integers(2 ** 23, 2 ** 24, 3000) | 1).astype(np.float64)
    e = g.integers(-100, 100, 3000)
    ct = (m * 2.0 ** e).astype(np.float32)
    at = np.ones(9000, np.float32)
    bt = np.concatenate([2.0 ** (e - 1), 2.0 ** (e - 1) * (1 + 2.0 ** -23), 2.0 ** (e - 1) * (1 - 2.0 ** -24)]).astype(np.float32)
    ct3 = np.concatenate([ct, ct, ct])
    a, b, c = np.concatenate([a, at]), np.concatenate([b, bt]), np.concatenate([c, ct3])
    got = R.fma32_array(a, b, c)
    want = np.array([R.fma32(float(x), float(y), float(z)) for x, y, z in zip(a, b, c)], np.float32)
    assert R.same_bits(got, want)
    A = _rand((2, 5, 33), 41)
    B = _rand((1, 33, 7), 42, spread=False)
    for contract in ("float32", "float64"):
        assert R.same_bits(R.matmul_array(A, B, contract), R.matmul(A, np.broadcast_to(B, (2, 33, 7)), contract))
    s = np.array([[1.0, T, T, 0.0], [3e38, 3e38, -3e38, 0.0]], np.float32)
    o = np.ones((4, 1), np.float32)
    assert R.matmul_array(s, o).ravel().tolist() == [1.0, math.inf]
    assert R.matmul_array(s, o, "float64").ravel().tolist() == [1.0 + 2 * T, float(np.float32(3e38))]


@pytest.mark.parametrize("tile", ["0", "1"])
def test_conv_order_is_channel_then_row_then_column(monkeypatch, tile):
    """Planted taps of a 2 channel 2 x 2 conv (w = 1) where the contract's flat (c, u, v) order
    gives 2 and the orders (u, v, c) (channel innermost) and (c, v, u) give 1, and a second image
    where the float32 accumulator gives 1 and the float64 contract 1 + 2^-23: the compiled conv
    follows the contract, TRUESTAR_CPU_ACC=float64 the 0.3.0 nested sums."""
    P = 2.0 ** 60
    x = np.zeros((2, 2, 2, 2), np.float32)
    x[0, 0, 0, 0], x[0, 0, 0, 1], x[0, 1, 0, 0], x[0, 0, 1, 0] = P, -P, 1.0, 1.0
    x[1, 0, 0, 0], x[1, 0, 0, 1], x[1, 0, 1, 0] = 1.0, T, T
    w = np.ones((3, 2, 2, 2), np.float32)
    want = R.conv2d(x, w)
    assert want[:, 0, 0, 0].tolist() == [2.0, 1.0]
    for perm in ((0, 2, 3, 1), (0, 1, 3, 2)):                 # (u, v, c) and (c, v, u)
        t = np.transpose(x, perm).reshape(2, -1)
        assert R.dot32(t[0], np.ones(8, np.float32)) == 1.0
    want64 = R.conv2d(x, w, contract="float64")
    assert want64[:, 0, 0, 0].tolist() == [2.0, 1.0 + 2 * T]
    f = _compile(_conv_kernel(2, 3, 2, 2, 1, 0, 1, False, 2, 2), monkeypatch, tile)
    assert R.same_bits(_np(f(x=torch.from_numpy(x), w=torch.from_numpy(w))), want)
    old = _compile(_conv_kernel(2, 3, 2, 2, 1, 0, 1, False, 2, 2), monkeypatch, tile, acc="float64")
    assert R.same_bits(_np(old(x=torch.from_numpy(x), w=torch.from_numpy(w))), want64)
