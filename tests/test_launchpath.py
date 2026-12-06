"""Bound launches of the ordinary call (kernel/compiler.py _bind_launch, docs/RUNTIME.md, Bound
launch): a planned and verified signature launches through a closure that holds what run_args used
to work out on every call, a program call reads the process environment once for all its steps,
and every result is bitwise the unbound launch's. The checks stay: TRUESTAR_VERIFY=all, compiled in
checks and a precision change each take the old path; the library slot binds a Lumen launch."""

import pytest
import torch
import torch.nn as nn

from truestar import ir
from truestar import kernel as K
from truestar.compiler import compile_program
from truestar.kernel import compiler as KC
from truestar.kernel import ir as kir
from truestar.kernel import library
from truestar.kernel import verify as KV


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


def _unbound(fn, args):
    """The launch before bound launches: __call__ (name keyed, _run_triton, out= into torch.empty)."""
    return fn(*args)


def _bound(fn, args):
    out = fn.run_args(list(args))
    L = next(iter(fn._fast.values()))
    assert L.go is not None
    return out


def _linear(name, n, k, bias=True, act=None, res=False):
    x = kir.buffer("x", (K.sym("M"), k))
    w = kir.buffer("w", (n, k))
    m_, n_, k_ = K.axis("m", K.sym("M")), K.axis("n", n), K.axis("k", k)
    s = kir.reduce_sum(k_, x[m_, k_] * w[n_, k_])
    ins = ["x", "w"]
    if bias:
        b = kir.buffer("bias", (n,))
        s = s + b[n_]
        ins.append("bias")
    if res:
        r = kir.buffer("r", (K.sym("M"), n))
        s = s + r[m_, n_]
        ins.append("r")
    if act == "relu":
        s = kir.maximum(s, 0.0)
    elif act == "gelu":
        s = (0.5 * s) * (1.0 + kir.tanh(0.7978845608028654 * (s + (0.044715 * s) * s * s)))
    return kir.kernel(name, [kir.output("y", (m_, n_), s)]), ins


FORMS = [("relu_bias", dict(bias=True, act="relu")), ("relu", dict(bias=False, act="relu")),
         ("gelu_bias", dict(bias=True, act="gelu")), ("bias", dict(bias=True)), ("plain", dict(bias=False)),
         ("res_bias", dict(bias=True, res=True)), ("res", dict(bias=False, res=True))]


def _inputs(ins, rows, n, k):
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + n)
    shapes = {"x": (rows, k), "w": (n, k), "bias": (n,), "r": (rows, n)}
    return [torch.randn(*shapes[i], device="cuda", generator=g) for i in ins]


@cuda
@pytest.mark.parametrize("form,kw", FORMS, ids=[f[0] for f in FORMS])
@pytest.mark.parametrize("rows", [1, 3, 64])
def test_a_bound_library_launch_is_bitwise_the_unbound_one(form, kw, rows):
    n, k = 40 + len(form), 64
    kern, ins = _linear(f"lp_{form}", n, k, **kw)
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, rows, n, k)
    first = fn(*args)                    # planned and verified against float64 here
    L = next(iter(fn._fast.values()))
    if L.lib is None:
        pytest.skip(f"{form} is not a library form")
    want = _unbound(fn, args)
    got = [_bound(fn, args) for _ in range(3)]
    for y in got:
        assert y.shape == want.shape and y.dtype == want.dtype and y.is_contiguous()
        assert torch.equal(y, want) and torch.equal(y, first)


@cuda
def test_a_bound_library_launch_is_lumens_and_allocates_only_its_output(monkeypatch):
    """The bound launch of the library slot is one Lumen launch (never a torch matmul) that
    allocates its [rows, N] output and nothing else (no reservation here: forced slot, no duel)."""
    from truestar.lumen import gemm_f32
    kern, ins = _linear("lp_alloc", 48, 64, bias=True, act="relu")
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, 3, 48, 64)
    want = fn(*args)
    fn.run_args(list(args))
    for name in ("mm", "addmm", "_addmm_activation", "matmul"):
        monkeypatch.setattr(torch, name, lambda *a, _n=name, **k: (_ for _ in ()).throw(
            AssertionError(f"torch.{_n} ran in the library slot")))
    n0 = gemm_f32.stats["launches"]
    for _ in range(4):
        torch.cuda.synchronize()
        r0 = torch.cuda.memory_stats().get("requested_bytes.all.allocated", 0)
        y = fn.run_args(list(args))
        torch.cuda.synchronize()
        made = torch.cuda.memory_stats().get("requested_bytes.all.allocated", 0) - r0
        assert torch.equal(y, want)
        assert made == 3 * 48 * 4, made          # the output, one allocation of 576 bytes
    assert gemm_f32.stats["launches"] == n0 + 4
    assert next(iter(fn._fast.values())).go is not None


@cuda
def test_bound_library_views_follow_the_storage_offset():
    kern, ins = _linear("lp_off", 36, 64, bias=True)
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    big = torch.randn(80, 64, device="cuda")
    w, b = torch.randn(36, 64, device="cuda"), torch.randn(36, device="cuda")
    for i in (0, 16, 32, 64):
        x = big[i: i + 16]
        want = fn(x, w, b)
        assert torch.equal(fn.run_args([x, w, b]), want)
        ref = x.double() @ w.double().T + b.double()
        assert float((want.double() - ref).abs().max() / ref.abs().max()) < 1e-5


@cuda
def test_a_precision_change_after_binding_takes_the_triton_launch():
    kern, ins = _linear("lp_prec", 44, 64, bias=True, act="relu")
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, 5, 44, 64)
    fn(*args)
    fn.run_args(list(args))
    L = next(iter(fn._fast.values()))
    assert L.go is not None and L.alt is None
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    try:
        got = fn.run_args(list(args))
    finally:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    assert L.alt is not None            # PyTorch's precision is not the kernel's: the Triton launch
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    try:
        want = fn(*args)
    finally:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    assert torch.equal(got, want)


@cuda
def test_operands_lumen_refuses_after_binding_take_the_triton_launch():
    """N = 54 is not a multiple of 4: Lumen refuses, so the slot is never chosen and the bound
    launch is Triton's; the bits equal the unbound launch's."""
    kern, ins = _linear("lp_refuse", 54, 64, bias=True)
    fn = K.compile(kern, "cuda", _config={"LIB": 1})
    args = _inputs(ins, 3, 54, 64)
    want = fn(*args)
    for _ in range(2):
        assert torch.equal(fn.run_args(list(args)), want)


@cuda
def test_a_call_lumen_refuses_after_the_duel_allocates_the_step_reservation():
    """A library slot step reserves max(Lumen split partials, Triton workspace) from the shapes
    alone for a call Lumen refuses after all (the Triton fallback, _alt, allocates that same
    reservation); a later call 4 bytes off the 16 byte alignment gives correct values. Since the
    route rule (R21-H4) these operands run on Lumen, whose plan holds only its own call (no split
    here), never more than the reservation."""
    kern, ins = _linear("lp_resv", 64, 128, bias=True)
    fn = K.compile(kern, "cuda", library=True)
    args = _inputs(ins, 32, 64, 128)
    fn(*args)                                          # the verified first call
    L = next(iter(fn._fast.values()))
    if not L.reserved:
        pytest.skip("the library slot was not in play for this kernel")
    plan_ws = fn.planned_workspace_elems({n: a for n, a in zip(ins, args)})
    assert plan_ws == (0 if L.lib is not None else L.reserve), (plan_ws, L.reserve, L.lib)
    big = torch.randn(32 * 128 + 1, device="cuda")
    x = big[1:].view(32, 128)                          # 4 bytes past a 16 byte boundary
    ref = x.double() @ args[1].double().T + args[2].double()
    y = fn(x, *args[1:])
    assert float((y.double() - ref).abs().max() / ref.abs().max()) < 1e-5
    for F in fn._fast.values():
        if F.alt is not None:
            assert F.alt.ws_numel == F.reserve or (F.reserve == 0 and F.alt.ws_numel == 0)


def _ew(name="lp_ew", outs=1):
    M = K.sym("M")
    x, w = K.buffer("x", (M, 64)), K.buffer("w", (M, 64))
    i, j = K.axis("i", M), K.axis("j", 64)
    o = [K.output("y", (i, j), x[i, j] * w[i, j] + 1.0)]
    if outs == 2:
        o.append(K.output("z", (i, j), x[i, j] - w[i, j]))
    return K.compile(K.kernel(name, o), "cuda")


@cuda
@pytest.mark.parametrize("outs", [1, 2])
def test_a_bound_triton_launch_is_bitwise_the_unbound_one(outs):
    fn = _ew(f"lp_ew{outs}", outs)
    a, b = torch.randn(40, 64, device="cuda"), torch.randn(40, 64, device="cuda")
    want = fn(a, b)
    for _ in range(3):
        got = _bound(fn, [a, b])
        if outs == 1:
            assert torch.equal(got, want)
        else:
            assert set(got) == set(want) and all(torch.equal(got[k], want[k]) for k in want)


@cuda
def test_verify_all_set_after_binding_still_checks_every_launch(monkeypatch):
    fn = _ew("lp_all")
    a, b = torch.randn(8, 64, device="cuda"), torch.randn(8, 64, device="cuda")
    fn(a, b)
    fn.run_args([a, b])
    checks = []
    real = KC.CompiledKernel.check

    def counted(self, *a_, **kw):
        checks.append(1)
        return real(self, *a_, **kw)
    monkeypatch.setattr(KC.CompiledKernel, "check", counted)
    fn.run_args([a, b])
    assert checks == []
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    fn.run_args([a, b])
    fn.run_args([a, b], None, KC._call_env())
    assert len(checks) == 2


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(256, 512), nn.Linear(512, 384), nn.Linear(384, 128)

    def forward(self, x):
        x = nn.functional.gelu(self.a(x), approximate="tanh")
        return self.c(torch.relu(self.b(x)) + x[..., :384])


class _Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Linear(256, 512), nn.Linear(512, 384), nn.Linear(384, 128)

    def forward(self, x):
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


def _mlp_program(shape, cls=_MLP):
    torch.manual_seed(0)
    m = cls().eval()
    dyn = {0: torch.export.Dim("B", min=1, max=512)}
    prog = ir.import_module(m, (torch.randn(*shape),), dynamic_shapes=(dyn,))
    return m, compile_program(prog, "cuda", "float32", graphs="off")


@cuda
def test_a_verified_program_call_reads_the_verify_mode_once(monkeypatch):
    """Fails before: every kernel step read TRUESTAR_VERIFY again (one environment read per launch);
    the program call reads it once and hands it to its steps."""
    m, cp = _mlp_program((4, 256), _Plain)
    x = [torch.randn(3, 256, device="cuda")]
    want = cp(x)[0].clone()
    cp(x)
    reads = []
    real = KV.verify_mode

    def counted():
        reads.append(1)
        return real()
    monkeypatch.setattr(KV, "verify_mode", counted)
    steps = sum(1 for s in cp.plan.steps if hasattr(getattr(s, "ck", None), "run_args"))
    assert steps >= 3
    for _ in range(3):
        reads.clear()
        assert torch.equal(cp(x)[0], want)
        assert len(reads) == 1, f"{len(reads)} reads of TRUESTAR_VERIFY for {steps} kernel steps"


@cuda
@pytest.mark.parametrize("cls", [_MLP, _Plain])
@pytest.mark.parametrize("shape", [(3, 256), (64, 256), (3, 4, 256)])
def test_program_calls_are_bitwise_with_bound_launches_on_and_off(shape, cls):
    m, cp = _mlp_program((4, 256) if len(shape) == 2 else (2, 4, 256), cls)
    x = torch.randn(*shape)
    with torch.no_grad():
        ref = m.double()(x.double())
    xc = [x.cuda()]
    y1 = cp(xc)[0].clone()              # verified first call
    ys = [cp(xc)[0].clone() for _ in range(3)]
    bound = [L.go for s in cp.plan.steps if hasattr(getattr(s, "ck", None), "_fast")
             for L in s.ck._fast.values()]
    assert any(g is not None for g in bound)
    KC._LEAN[0] = False                 # every launch through __call__ and Triton's JIT
    try:
        y_old = cp(xc)[0].clone()
    finally:
        KC._LEAN[0] = True
    for y in ys:
        assert torch.equal(y, y1)
    assert torch.equal(y_old, y1)
    err = float((y1.double().cpu() - ref).abs().max() / ref.abs().max())
    assert err < 1e-5


@cuda
def test_verify_all_between_program_calls_checks_every_kernel(monkeypatch):
    m, cp = _mlp_program((4, 256))
    x = [torch.randn(3, 256, device="cuda")]
    cp(x)
    cp(x)
    checks = []
    real = KC.CompiledKernel.check

    def counted(self, *a, **kw):
        checks.append(self.name)
        return real(self, *a, **kw)
    monkeypatch.setattr(KC.CompiledKernel, "check", counted)
    cp(x)
    assert checks == []
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    cp(x)
    steps = sum(1 for s in cp.plan.steps if hasattr(getattr(s, "ck", None), "run_args"))
    assert len(checks) >= steps


def test_call_env_reads_the_switches(monkeypatch):
    monkeypatch.delenv("TRUESTAR_LUMEN", raising=False)
    monkeypatch.delenv("TRUESTAR_VERIFY_SAMPLE", raising=False)
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    assert KC._call_env() == ("all", False, False)
    monkeypatch.setenv("TRUESTAR_LUMEN", "1")
    assert KC._call_env("first") == ("first", True, False)
    monkeypatch.setenv("TRUESTAR_VERIFY_SAMPLE", "0.5")      # later calls take __call__ to be sampled
    assert KC._call_env("first") == ("first", True, True)
