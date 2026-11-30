"""Bound Lumen GEMM launches of the library slot (lumen/gemm_f32.bind, kernel/compiler.py
_bind_library): a verified library step prepares its Lumen launch once and later calls make the
same launches with this call's pointers, bit for bit what gemm_f32.matmul gives; a call whose
pointer alignment differs takes the full path."""

import pytest
import torch

from truestar import kernel as K
from truestar.kernel import ir as kir
from truestar.lumen import gemm_f32


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _strict_fp32():
    if not torch.cuda.is_available():
        yield
        return
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev


def _linear(name, n, k, bias=True, act=None, res=False):
    x = kir.buffer("x", (K.sym("M"), k))
    w = kir.buffer("w", (n, k))
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", n), K.axis("k", k)
    s = kir.reduce_sum(k_, x[m_, k_] * w[n_, k_])
    ins = ["x", "w"]
    if bias:
        s = s + kir.buffer("bias", (n,))[n_]
        ins.append("bias")
    if res:
        s = s + kir.buffer("r", (K.sym("M"), n))[m_, n_]
        ins.append("r")
    if act == "relu":
        s = kir.maximum(s, 0.0)
    elif act == "gelu":
        s = (0.5 * s) * (1.0 + kir.tanh(0.7978845608028654 * (s + (0.044715 * s) * s * s)))
    return kir.kernel(name, [kir.output("y", (m_, n_), s)]), ins


FORMS = [("relu_bias", dict(bias=True, act="relu")), ("relu", dict(bias=False, act="relu")),
         ("gelu_bias", dict(bias=True, act="gelu")), ("bias", dict(bias=True)), ("plain", dict(bias=False)),
         ("res_bias", dict(bias=True, res=True)), ("res", dict(bias=False, res=True))]


def _inputs(ins, rows, n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + rows * 7 + n)
    shapes = {"x": (rows, k), "w": (n, k), "bias": (n,), "r": (rows, n)}
    return [torch.randn(*shapes[i], device="cuda", generator=g) for i in ins]


def _count_matmul(monkeypatch):
    calls = []
    real = gemm_f32.matmul

    def counted(*a, **kw):
        calls.append(1)
        return real(*a, **kw)
    monkeypatch.setattr(gemm_f32, "matmul", counted)
    return calls


@cuda
@pytest.mark.parametrize("form,kw", FORMS, ids=[f[0] for f in FORMS])
@pytest.mark.parametrize("rows", [1, 3, 64])
def test_a_bound_lumen_launch_is_bitwise_matmul(monkeypatch, form, kw, rows):
    """Fails before: every call of a verified library step went through gemm_f32.matmul (its checks,
    config lookup and kernel lookup); now later calls make the bound launch and never call it."""
    n, k = 48 + 4 * len(form), 64
    kern, ins = _linear(f"lb_{form}", n, k, **kw)
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, rows, n, k)
    first = fn(*args)                         # verified against float64
    want = fn(*args)                          # __call__: library.run, gemm_f32.matmul
    fn.run_args(list(args))                   # binds
    calls = _count_matmul(monkeypatch)
    n0 = gemm_f32.stats["launches"]
    got = [fn.run_args(list(args)) for _ in range(3)]
    assert calls == [], "a bound call went through gemm_f32.matmul"
    assert gemm_f32.stats["launches"] == n0 + 3
    for y in got:
        assert torch.equal(y, want) and torch.equal(y, first)


@cuda
def test_a_bound_split_launch_is_bitwise_matmul(monkeypatch):
    """A stored [K, M] (a transposed view) with K above the split size: the split partials and the
    combine, bound, equal matmul's."""
    M, N, K_ = 8, 64, 640
    kern, ins = _linear("lb_split", N, K_, bias=True, act="relu")
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(K_, M, device="cuda", generator=g).t()          # strides (1, M): A stored [K, M]
    w, b = torch.randn(N, K_, device="cuda", generator=g), torch.randn(N, device="cuda", generator=g)
    want = fn(x, w, b)
    want2 = fn(x, w, b)
    assert torch.equal(want, want2)
    fn.run_args([x, w, b])
    L = next(iter(fn._fast.values()))
    if L.lib is None:
        pytest.skip("the library slot does not take this layout")
    calls = _count_matmul(monkeypatch)
    for _ in range(3):
        assert torch.equal(fn.run_args([x, w, b]), want)
    assert calls == []
    ref = x.double() @ w.double().T + b.double()
    ref = ref.clamp_min(0)
    assert float((want.double() - ref).abs().max() / ref.abs().max()) < 1e-5


@cuda
def test_a_call_whose_alignment_differs_takes_the_full_path():
    """Bound on 16 byte aligned operands; a later call with A 4 bytes off takes the full path (Lumen
    refuses it, the Triton launch runs) with the same values as __call__."""
    kern, ins = _linear("lb_align", 64, 128, bias=True)
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, 8, 64, 128)
    fn(*args)
    fn.run_args(list(args))
    fn.run_args(list(args))
    big = torch.randn(8 * 128 + 1, device="cuda")
    x = big[1:].view(8, 128)
    want = fn(x, *args[1:])
    got = fn.run_args([x, *args[1:]])
    assert torch.equal(got, want)
    ref = x.double() @ args[1].double().T + args[2].double()
    assert float((got.double() - ref).abs().max() / ref.abs().max()) < 1e-5
    assert torch.equal(fn.run_args(list(args)), fn(*args))      # the aligned call binds as before


@cuda
def test_bind_refuses_what_matmul_refuses():
    a = torch.randn(3, 64, device="cuda")
    assert gemm_f32.bind(a, torch.randn(64, 54, device="cuda")) is None        # N not a multiple of 4
    assert gemm_f32.bind(a.double(), torch.randn(64, 48, device="cuda").double()) is None
