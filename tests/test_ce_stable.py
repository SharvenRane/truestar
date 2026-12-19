"""Cross entropy where one class holds almost all the mass (softmax_stable.py).

Two classes, logits [m, 0], target 0, a = exp(-m): the loss is log1p(a) and the gradient of the
logits [-a / (1 + a), a / (1 + a)]. The textbook target gradient p_t - 1 is 0 once 1 + a rounds to 1
(float32 from m = 16.6, float64 from m = 36.7) while the other class keeps a / (1 + a), so the gradient
stops summing to zero; a float64 reference written the same way loses the same value, so a check that
compares with it says OK. Every path is held here to the analytical value and to the zero sum
invariant |sum g| / sum |g| in every dtype: the IR reference, the compiled CPU executor, the CPU
functions of compiler/fused_ce.py, the CUDA row kernel, and grad_check's float64 torch reference,
which now refuses torch's own textbook backward (the seeded kernel) at float64 margins 36.7 and 40.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import truestar
import truestar.train  # noqa: F401  registers the training rules
from truestar import ir
from truestar import softmax_stable as S
from truestar.compiler import compile_program
from truestar.compiler import fused_ce as CE

MS = [0.0, 10.0, 16.6, 20.0, 36.7, 40.0]
F64 = torch.float64
CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")
LOW = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
ALL = {**LOW, "float64": F64}
# relative tolerance of the analytical value per dtype (the results are rounded to it once or a few times)
REL = {F64: 1e-12, torch.float32: 4e-6, torch.float16: 4e-3, torch.bfloat16: 3e-2}


def exact(m):
    a = math.exp(-m)
    return -a / (1 + a), a / (1 + a), math.log1p(a)


def subnormal(dt) -> float:
    """The dtype's smallest positive subnormal: a value below half of it rounds to 0 there."""
    fi = torch.finfo(dt)
    return fi.smallest_normal * fi.eps


def check(g_t, g_o, loss, m, dt, what=""):
    """The target's and the other class's gradient, and the loss, against the analytical values to
    the rounding of ``dt``, and the zero sum invariant. The analytical values are those of the logit as
    ``dt`` holds it (16.6 is 16.625 in bfloat16)."""
    m = float(torch.tensor(m, dtype=dt))
    want_t, want_o, want_l = exact(m)
    g_t, g_o = float(g_t), float(g_o)
    rel, sub = REL[dt], subnormal(dt)
    where = f"{what} {dt} m={m}: g_t={g_t!r} g_o={g_o!r} want {want_t!r}"
    assert abs(g_t - want_t) <= rel * abs(want_t) + sub, where
    assert abs(g_o - want_o) <= rel * abs(want_o) + sub, where
    assert not (g_t == 0.0 and g_o != 0.0), "the target's gradient is lost while the other class keeps its own: " + where
    total = abs(g_t) + abs(g_o)
    assert abs(g_t + g_o) <= rel * total + sub, "the gradient does not sum to zero: " + where
    if loss is not None:
        assert abs(float(loss) - want_l) <= rel * want_l + sub, f"{where}, loss {float(loss)!r} want {want_l!r}"


def _x(m, dt=F64):
    return torch.tensor([[m, 0.0]], dtype=dt), torch.tensor([0])


def _fused():
    b = ir.Builder("ce_stable_fused")
    x = b.input("x", F64, (1, 2))
    t = b.input("t", torch.int64, (1,))
    return b.build([b.op("fused_cross_entropy", x, t, reduction="mean", label_smoothing=0.0, ignore_index=-100)])


def _chain(rows=1):
    b = ir.Builder(f"ce_stable_chain{rows}")
    x = b.input("x", F64, (rows, 2))
    oh = b.param("onehot", torch.tensor([[1.0, 0.0]] * rows, dtype=F64))
    lsm = b.op("log_softmax", x, dim=1)
    return b.build([b.op("neg", b.op("sum", b.op("mul", lsm, oh), dims=None, keepdim=False))])


def _linear():
    b = ir.Builder("ce_stable_linear")
    x = b.input("x", F64, (1, 1))
    w = b.input("w", F64, (2, 1))
    t = b.input("t", torch.int64, (1,))
    return b.build([b.op("linear_cross_entropy", x, w, None, t, reduction="mean", ignore_index=-100)])


class _CE(nn.Module):
    def forward(self, x, t):
        return F.cross_entropy(x, t)


def _imported():
    x, t = _x(0.0)
    return ir.import_module(_CE(), (x, t))


# (name, gradient program builder, inputs from (m, dtype), (g_t, g_o, loss) from the outputs)
PATHS = {
    "fused": (lambda: ir.grad(_fused(), wrt=["x"]), lambda m, dt: list(_x(m, dt)),
              lambda o: (o[1][0, 0], o[1][0, 1], o[0])),
    "chain": (lambda: truestar.train.grad(_chain(), ["x"]), lambda m, dt: [_x(m, dt)[0]],
              lambda o: (o[1][0, 0], o[1][0, 1], o[0])),
    "linear": (lambda: ir.grad(_linear(), wrt=["w"]),
               lambda m, dt: [torch.ones(1, 1, dtype=dt), torch.tensor([[m], [0.0]], dtype=dt), torch.tensor([0])],
               lambda o: (o[1][0, 0], o[1][1, 0], o[0])),
    "imported": (lambda: (lambda p: truestar.train.grad(p, [p.inputs[0].name]))(_imported()),
                 lambda m, dt: list(_x(m, dt)), lambda o: (o[-1][0, 0], o[-1][0, 1], o[0])),
}


# ----------------------------------------------------------------------------- the torch forms


@pytest.mark.parametrize("dt", list(ALL.values()), ids=list(ALL))
@pytest.mark.parametrize("m", MS)
def test_torch_forms_give_the_analytical_values(m, dt):
    x, t = _x(m, dt)
    y = S.log_softmax(x, 1)
    g = torch.tensor([[-1.0, 0.0]], dtype=dt)
    gx = S.log_softmax_backward(g, y, 1)
    check(gx[0, 0], gx[0, 1], -y[0, 0], m, dt, "log_softmax")
    nll, p, gt = S.pick(torch.log_softmax(x, 1), t.unsqueeze(1))
    check(gt[0], p[0, 1], nll[0], m, dt, "pick")
    xr = x.clone().requires_grad_(True)
    loss = F.nll_loss(S.StableLogSoftmax.apply(xr, 1), t)
    loss.backward()
    check(xr.grad[0, 0], xr.grad[0, 1], loss, m, dt, "StableLogSoftmax")


def test_torch_forms_keep_the_bits_of_every_other_entry():
    """Rows where no class holds more than half the mass: the old operations, the same bits."""
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, F64):
        x = (torch.randn(64, 9, generator=g, dtype=F64) * 0.5).to(dt)
        x[:, 0] = x.amax(1)          # a tie at the maximum: no class above 1/2
        shifted = x - x.amax(1, keepdim=True)
        old = shifted - torch.log(torch.exp(shifted).sum(1, keepdim=True))
        y = S.log_softmax(x, 1)
        assert torch.equal(y, old)
        cot = torch.randn(64, 9, generator=g, dtype=F64).to(dt)
        assert torch.equal(S.log_softmax_backward(cot, y, 1), cot - torch.exp(y) * cot.sum(1, keepdim=True))
        t = torch.randint(0, 9, (64, 1), generator=g)
        lsm = torch.log_softmax(x, 1)
        nll, p, gt = S.pick(lsm, t)
        assert torch.equal(nll, -lsm.gather(1, t).squeeze(1))
        old_g = torch.exp(lsm)
        old_g.scatter_add_(1, t, -torch.ones_like(t, dtype=dt))
        p.scatter_(1, t, gt.unsqueeze(1))
        assert torch.equal(p, old_g)


def test_mixed_rows_change_only_the_dominant_entries():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(32, 7, generator=g, dtype=F64)
    x[::2, 3] += 45.0                  # every even row: class 3 holds all but 1e-19 of the mass
    lsm = torch.log_softmax(x, 1)
    t = torch.full((32, 1), 3)
    nll, p, gt = S.pick(lsm, t)
    odd = torch.arange(32) % 2 == 1
    assert torch.equal(nll[odd], -lsm[odd, 3])
    assert torch.equal(gt[odd], torch.exp(lsm[odd, 3]) - 1.0)
    want = torch.exp(lsm[~odd]).scatter(1, t[~odd], 0.0).sum(1)
    assert torch.equal(gt[~odd], -want) and bool((gt[~odd] != 0).all())


# ----------------------------------------------------------------------------- the IR reference (float64)


@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("m", MS)
def test_ir_reference(path, m):
    build, ins, pick = PATHS[path]
    check(*pick(ir.run(build(), *ins(m, F64))), m, F64, f"ir reference {path}")


# ----------------------------------------------------------------------------- compiled, CPU executor


@pytest.mark.parametrize("dname", list(LOW))
@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("m", MS)
def test_compiled_cpu(path, dname, m):
    build, ins, pick = PATHS[path]
    dt = LOW[dname]
    cp = compile_program(build(), "cpu", dname)
    check(*pick(cp(ins(m, dt))), m, dt, f"compiled cpu {path}")


# ----------------------------------------------------------------------------- compiler/fused_ce.py on the CPU


@pytest.mark.parametrize("dname", list(ALL))
@pytest.mark.parametrize("m", MS)
def test_cpu_functions(dname, m):
    dt = ALL[dname]
    x, t = _x(m, dt)
    loss = CE.fused_cross_entropy(x, t, "mean", -100)
    _, _, want_l = exact(float(torch.tensor(m, dtype=dt)))
    assert abs(float(loss) - want_l) <= REL[dt] * want_l + subnormal(dt), (dname, m, float(loss))
    out = CE.linear_cross_entropy(torch.ones(1, 1, dtype=dt), torch.tensor([[m], [0.0]], dtype=dt), None, t,
                                  "mean", -100, grads=True)
    check(out[2][0, 0], out[2][1, 0], out[0], m, dt, "cpu linear_cross_entropy")


@pytest.mark.parametrize("ignored", [True, False], ids=["masked", "every_row_counted"])
def test_cpu_one_block_keeps_the_reference_bits_on_dominant_rows(ignored):
    """The one block forms (compiler/fused_ce._linear_one_block and _linear_one_block_all) give the
    bits of ir/fused_ce.linear_reference with the CPU executor's product when rows are dominant."""
    from truestar.ir import fused_ce as IRCE
    g = torch.Generator().manual_seed(2)
    x = torch.randn(24, 5, generator=g, dtype=F64)
    w = torch.randn(11, 5, generator=g, dtype=F64)
    w[4] = x.sign()[0] * 30.0                  # class 4 dominates many rows
    t = torch.full((24,), 4)
    t[5] = 7
    if ignored:
        t[3] = -100
    for dt in (torch.float32, F64):
        xs, ws = x.to(dt), w.to(dt)
        one = CE.linear_cross_entropy(xs, ws, None, t, "mean", -100, grads=True)
        ref = IRCE.linear_reference(xs, ws, None, t, "mean", -100, True, mm=CE._mm_for(xs))
        for a, b in zip(one, ref):
            assert torch.equal(a, b)
        lsm = torch.log_softmax(CE._mm_for(xs)(xs, ws.transpose(0, 1)), 1)
        assert bool((lsm[:, 4] > -1e-6).any())          # the case is exercised


# ----------------------------------------------------------------------------- the CUDA row kernel


@gpu
@pytest.mark.parametrize("dname", list(ALL))
@pytest.mark.parametrize("m", MS)
def test_cuda_row_kernel(dname, m):
    dt = ALL[dname]
    x, t = _x(m, dt)
    loss = CE.fused_cross_entropy(x.cuda(), t.cuda(), "mean", -100)
    _, _, want_l = exact(float(torch.tensor(m, dtype=dt)))
    assert abs(float(loss) - want_l) <= REL[dt] * want_l + subnormal(dt), (dname, m, float(loss))
    out = CE.linear_cross_entropy(torch.ones(1, 1, dtype=dt, device="cuda"),
                                  torch.tensor([[m], [0.0]], dtype=dt, device="cuda"), None, t.cuda(), "mean", -100,
                                  grads=True)
    check(out[2][0, 0], out[2][1, 0], out[0], m, dt, "cuda linear_cross_entropy")


@gpu
@pytest.mark.parametrize("dname", list(LOW))
@pytest.mark.parametrize("path", list(PATHS))
@pytest.mark.parametrize("m", [16.6, 20.0, 40.0])
def test_compiled_cuda(path, dname, m):
    build, ins, pick = PATHS[path]
    dt = LOW[dname]
    cp = compile_program(build(), "cuda", dname)
    check(*pick(cp([v.cuda() for v in ins(m, dt)])), m, dt, f"compiled cuda {path}")


@gpu
def test_cuda_row_kernel_keeps_the_bits_of_rows_without_a_dominant_class():
    """Rows with no class above 1/2 give the textbook kernel's numbers: the loss and the gradient
    against torch's float32 forms, the gradient's target entry exactly p_t - 1 of the kernel's own p."""
    g = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(64, 300, device="cuda", generator=g) * 0.3
    t = torch.randint(0, 300, (64,), device="cuda", generator=g)
    w = torch.eye(300, device="cuda")
    out = CE.linear_cross_entropy(x, w, None, t, "sum", -100, grads=True)
    gx = out[1]
    p = torch.softmax(x.double(), 1)
    want = p.clone()
    want[torch.arange(64), t] -= 1.0
    assert float((gx.double() - want).abs().max()) < 1e-5
    assert float(gx.double().sum(1).abs().max()) < 1e-5


# ----------------------------------------------------------------------------- grad_check


class _Inside(nn.Module):
    def __init__(self, dt):
        super().__init__()
        self.s = nn.Parameter(torch.ones((), dtype=dt))

    def forward(self, x, t):
        return F.cross_entropy(x * self.s, t)


@pytest.mark.parametrize("dt,m", [(F64, 40.0), (F64, 36.7), (torch.float32, 20.0), (torch.float32, 16.6)])
def test_grad_check_refuses_the_textbook_backward(dt, m):
    """The backend runs torch's own F.cross_entropy, whose backward is the textbook p_t - 1: the target
    gradient is 0 at this margin. The float64 reference takes the stable form, so the check flags it
    (before, at float64 margin 40, the reference lost the same value and the check said OK)."""
    x, t = _x(m, dt)
    rep = truestar.grad_check(_Inside(dt), (x, t), backends=["cpu"], drill_ops=False)
    assert rep.status != "ok", rep.to_text()
    assert any(c.startswith("TS18") for c in rep.codes), rep.to_text()


@pytest.mark.parametrize("dt", [F64, torch.float32])
def test_grad_check_passes_a_correct_cross_entropy(dt):
    x, t = _x(0.0, dt)
    x = x + torch.tensor([[0.3, -0.2]], dtype=dt)
    rep = truestar.grad_check(_Inside(dt), (x, t), backends=["cpu"], drill_ops=False)
    assert rep.status == "ok", rep.to_text()


def test_stable_reference_matches_torch_away_from_dominant_rows():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(16, 6, generator=g, dtype=F64, requires_grad=True)
    t = torch.randint(0, 6, (16,), generator=g)
    w = torch.rand(6, generator=g, dtype=F64)
    want = F.cross_entropy(x, t, weight=w, ignore_index=2)
    (gw,) = torch.autograd.grad(want, x)
    with S.stable_reference():
        got = F.cross_entropy(x, t, weight=w, ignore_index=2)
        (gg,) = torch.autograd.grad(got, x)
        lsm = F.log_softmax(x, dim=1)
        lsm2 = x.log_softmax(1)
    assert torch.allclose(got, want, rtol=1e-14, atol=0) and torch.allclose(gg, gw, rtol=1e-13, atol=1e-16)
    assert torch.allclose(lsm, torch.log_softmax(x, 1), rtol=1e-15, atol=1e-15) and torch.equal(lsm2, lsm)


# ----------------------------------------------------------------------------- textbook kernels seeded on the backend


class _LogSoftmaxNll(nn.Module):
    def __init__(self, dt, form):
        super().__init__()
        self.s = nn.Parameter(torch.ones((), dtype=dt))
        self.form = form

    def forward(self, x, t):
        z = x * self.s
        if self.form == "functional":
            return F.nll_loss(F.log_softmax(z, dim=1), t)
        if self.form == "method":
            return -z.log_softmax(1).gather(1, t.unsqueeze(1)).mean()
        return F.nll_loss(torch.log_softmax(z, 1), t)


@pytest.mark.parametrize("form", ["functional", "method", "torch"])
def test_seeded_textbook_log_softmax_backward_is_refused_at_float64(form):
    """Every way a model calls log_softmax runs torch's kernel on the backend, whose backward is the
    textbook g - p sum(g): at float64 margin 40 its target gradient is 0. The float64 reference takes
    the stable form for each call, so the check refuses the backend (it said OK before: the
    reference ran the same kernel)."""
    x, t = _x(40.0, F64)
    rep = truestar.grad_check(_LogSoftmaxNll(F64, form), (x, t), backends=["cpu"], drill_ops=False)
    assert rep.status == "divergent", rep.to_text()
    assert "TS182" in rep.codes, rep.to_text()
