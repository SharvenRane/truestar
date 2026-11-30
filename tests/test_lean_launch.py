"""Lean launch path of the kernel layer (docs/RUNTIME.md, Lean launch) and the cuBLAS GELU form
(kernel/library.py): later launches of a signature skip Triton's per call binder, a new pointer
alignment or a launch hook takes Triton's own path, and every result is bitwise the JIT launch's."""

import pytest
import torch
import torch.nn as nn

from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program
from truestar.kernel import compiler as KC
from truestar.kernel import ir as kir
from truestar.kernel import library
from truestar.kernel import triton_backend as tb


def _has_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


cuda = pytest.mark.skipif(not _has_triton(), reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _strict_fp32():
    prev = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    yield
    torch.backends.cuda.matmul.fp32_precision = prev


def _jit_runs(monkeypatch):
    """Count calls of Triton's JITFunction.run (the per call binder and specialization)."""
    from triton.runtime import jit
    calls = []
    real = jit.JITFunction.run

    def counted(self, *a, **kw):
        calls.append(self)
        return real(self, *a, **kw)
    monkeypatch.setattr(jit.JITFunction, "run", counted)
    return calls


def _ew():
    M = K.sym("M")
    x, w = K.buffer("x", (M, 64)), K.buffer("w", (M, 64))
    i, j = K.axis("i", M), K.axis("j", 64)
    return K.compile(K.kernel("lean_ew", [K.output("y", (i, j), x[i, j] * w[i, j] + 1.0)]), "cuda")


@cuda
def test_later_launches_skip_tritons_binder_and_keep_the_bits(monkeypatch):
    fn = _ew()
    a, b = torch.randn(40, 64, device="cuda"), torch.randn(40, 64, device="cuda")
    calls = _jit_runs(monkeypatch)
    y1 = fn(a, b)                       # first call: planned, launched by Triton, verified
    n_first = len(calls)
    assert n_first >= 1
    ys = [fn(a, b) for _ in range(5)]
    assert len(calls) == n_first        # no binder call on the later launches
    KC._LEAN[0] = False
    try:
        y_jit = fn(a, b)                # Triton's JIT launch, for comparison
    finally:
        KC._LEAN[0] = True
    assert len(calls) == n_first + 1
    for y in ys + [y_jit]:
        assert torch.equal(y, y1)
    assert torch.equal(y1, a * b + 1.0)


@cuda
def test_a_new_pointer_alignment_takes_tritons_path_once(monkeypatch):
    fn = _ew()
    big = torch.randn(41 * 64 + 1, device="cuda")
    w = torch.randn(40, 64, device="cuda")
    aligned = big[: 40 * 64].view(40, 64)
    shifted = big[1: 1 + 40 * 64].view(40, 64)       # 4 bytes past a 16 byte boundary
    fn(aligned, w)
    fn(aligned, w)
    calls = _jit_runs(monkeypatch)
    y = fn(shifted, w)               # same shapes and strides, another pointer specialization
    assert len(calls) == 1
    y2 = fn(shifted, w)
    assert len(calls) == 1
    assert torch.equal(y, shifted * w + 1.0) and torch.equal(y2, y)
    assert torch.equal(fn(aligned, w), aligned * w + 1.0)
    assert len(calls) == 1
    L = next(iter(fn._fast.values()))
    assert len(L.lean[0].kernels) == 2


@cuda
def test_a_launch_hook_takes_tritons_path(monkeypatch):
    from triton import knobs
    fn = _ew()
    a, b = torch.randn(8, 64, device="cuda"), torch.randn(8, 64, device="cuda")
    fn(a, b)
    fn(a, b)
    seen = []
    hook = knobs.runtime.launch_enter_hook
    if type(hook).__name__ != "HookChain":
        pytest.skip("this Triton has no launch hook chain")
    f = seen.append
    hook.add(f)
    try:
        fn(a, b)
    finally:
        hook.remove(f)
    assert len(seen) == 1             # the profiler style hook saw the launch


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(256, 512), nn.Linear(512, 384), nn.Linear(384, 128)

    def forward(self, x):
        x = nn.functional.gelu(self.a(x), approximate="tanh")
        return self.c(torch.relu(self.b(x)))


@cuda
def test_ordinary_program_calls_are_bitwise_with_lean_launch_on_and_off():
    torch.manual_seed(0)
    m = _MLP().eval()
    prog = ir.import_module(m, (torch.randn(4, 256),), dynamic_shapes=({0: torch.export.Dim("B", min=1, max=512)},))
    cp = compile_program(prog, "cuda", "float32", graphs="off")
    for B in (3, 64):
        x = torch.randn(B, 256)
        with torch.no_grad():
            ref = m.double()(x.double())
        m.float()
        xc = [x.cuda()]
        y1 = cp(xc)[0].clone()
        y2 = cp(xc)[0].clone()
        KC._LEAN[0] = False
        try:
            y3 = cp(xc)[0].clone()
        finally:
            KC._LEAN[0] = True
        assert torch.equal(y1, y2) and torch.equal(y1, y3)
        err = float((y1.double().cpu() - ref).abs().max() / ref.abs().max())
        assert err < 1e-5


# ----------------------------------------------------------------------------- cuBLAS GELU form


def _gelu_kernel(c3=0.044715, scale=0.7978845608028654):
    x = kir.buffer("x", (K.sym("M"), 64))
    w = kir.buffer("w", (48, 64))
    bias = kir.buffer("bias", (48,))
    m, n, k = K.axis("m", K.sym("M")), K.axis("n", 48), K.axis("k", 64)
    s = kir.reduce_sum(k, x[m, k] * w[n, k]) + bias[n]
    e = (0.5 * s) * (1.0 + kir.tanh(scale * (s + (c3 * s) * s * s)))
    return kir.kernel("lin_gelu_tanh", [kir.output("y", (m, n), e)])


def test_gelu_tanh_is_a_library_form():
    ck, _, _ = kir.canonicalize(_gelu_kernel())
    form = library.library_form(ck, tb.plan(ck))
    assert form is not None and form.gelu and form.bias is not None and not form.relu


@pytest.mark.parametrize("c3,scale", [(0.0447, 0.7978845608028654), (0.044715, 0.8), (0.0, 0.7978845608028654)])
def test_near_gelu_is_not_a_library_form(c3, scale):
    ck, _, _ = kir.canonicalize(_gelu_kernel(c3, scale))
    assert library.library_form(ck, tb.plan(ck)) is None


def test_activation_of_a_residual_sum_is_not_a_library_form():
    x = kir.buffer("x", (K.sym("M"), 64))
    w = kir.buffer("w", (48, 64))
    r = kir.buffer("r", (K.sym("M"), 48))
    m, n, k = K.axis("m", K.sym("M")), K.axis("n", 48), K.axis("k", 64)
    s = kir.reduce_sum(k, x[m, k] * w[n, k]) + r[m, n]
    e = (0.5 * s) * (1.0 + kir.tanh(0.7978845608028654 * (s + (0.044715 * s) * s * s)))
    ck, _, _ = kir.canonicalize(kir.kernel("lin_res_gelu", [kir.output("y", (m, n), e)]))
    assert library.library_form(ck, tb.plan(ck)) is None


@cuda
@pytest.mark.parametrize("rows", [1, 33, 512])
def test_gelu_library_call_matches_float64(rows):
    kern = _gelu_kernel()
    x, w, b = torch.randn(rows, 64, device="cuda"), torch.randn(48, 64, device="cuda"), torch.randn(48, device="cuda")
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    y = fn(x=x, w=w, bias=b)          # verified against float64 on this first call
    L = next(iter(fn._fast.values()))
    assert L.lib is not None and L.lib.gelu
    s = x.double() @ w.double().T + b.double()
    ref = 0.5 * s * (1.0 + torch.tanh(0.7978845608028654 * (s + 0.044715 * s ** 3)))
    assert float((y.double() - ref).abs().max() / ref.abs().max()) < 1e-5
    assert torch.equal(fn(x=x, w=w, bias=b), y)


@cuda
def test_library_views_follow_the_storage_offset():
    """The cached view geometry of a signature reads each call's storage offset. (40 columns: a kernel
    whose canonical form differs from test_xfmr_perf's, whose first call checks must still run there.)"""
    x = kir.buffer("x", (K.sym("M"), 64))
    w = kir.buffer("w", (40, 64))
    bias = kir.buffer("bias", (40,))
    m, n, k = K.axis("m", K.sym("M")), K.axis("n", 40), K.axis("k", 64)
    kern = kir.kernel("lin_off", [kir.output("y", (m, n), kir.reduce_sum(k, x[m, k] * w[n, k]) + bias[n])])
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    big = torch.randn(80, 64, device="cuda")
    w_, b_ = torch.randn(40, 64, device="cuda"), torch.randn(40, device="cuda")
    outs = [fn(x=big[i: i + 16], w=w_, bias=b_) for i in (0, 16, 32, 64)]
    L = next(iter(fn._fast.values()))
    assert L.lib_geom
    for i, y in zip((0, 16, 32, 64), outs):
        ref = big[i: i + 16].double() @ w_.double().T + b_.double()
        assert float((y.double() - ref).abs().max() / ref.abs().max()) < 1e-5
