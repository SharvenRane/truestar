"""Certification fixes from an internal review, each with a test that fails on fa8a9045."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from truestar import decisions
from truestar.decisions import Float64Error, Perturb, certify_shadow, float64_run

F64 = torch.float64


class _RMSNormCast(nn.Module):
    """Model code that narrows on purpose, as transformers' Llama RMSNorm does."""

    def __init__(self, d=64):
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, d))
        self.eps = 1e-6

    def forward(self, x):
        dt = x.dtype
        h = x.to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


def test_float64_run_keeps_model_casts_in_float64():
    """H1: before, the cast inside forward made the "float64" reference float32 level (8e-8)."""
    m = _RMSNormCast()
    x = torch.randn(16, 64, generator=torch.Generator().manual_seed(0)) * 3
    got = float64_run(m, (x,))
    xd = x.double()
    want = m.weight.double() * (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6))
    assert got.dtype == F64
    assert float(((got - want).abs() / want.abs()).max()) < 1e-14


class _LeftoverFloat32(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.c = torch.ones(4)  # a plain attribute, not a buffer: never widened

    def forward(self, x):
        return self.lin(x) + (self.c * self.c).sum()


def test_float64_run_refuses_a_float32_result():
    with pytest.raises(Float64Error, match="mul"):
        float64_run(_LeftoverFloat32(), (torch.randn(2, 4),))


def test_identical_shadows_certify_nothing():
    """H2: shadows equal to the plain run carry no evidence; before, a gap of 2.4e-7 certified."""
    z = torch.tensor([[1.0, 1.0 + 2.4e-7, 0.0]], dtype=torch.float32)
    t = certify_shadow(z, [z.clone() for _ in range(8)])
    assert not bool(t.certified.any())


class _Numpy(nn.Module):
    """Scores computed outside aten dispatch: no op can be perturbed."""

    def __init__(self):
        super().__init__()
        self.w = np.random.default_rng(0).standard_normal((8, 5)).astype(np.float32)

    def forward(self, x):
        return torch.from_numpy(x.detach().cpu().numpy().astype(np.float32) @ self.w)


def test_run_without_perturbed_ops_recomputes_everything():
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(1))
    r = decisions.run(_Numpy(), (x,), samples=8)
    assert r.rate == 0.0 and "no op perturbed" in r.certificate.method["test"]
    assert r.certificate.summary["recomputed_rows"] == 32


def test_masked_competitors_do_not_block_certification():
    """M7: before, a competitor at -inf in every run gave a NaN spread and nothing certified."""
    g = torch.Generator().manual_seed(0)
    z = torch.tensor([[5.0, 1.0, -math.inf, -math.inf]], dtype=F64)
    sh = [z + torch.tensor([[1e-4, -1e-4, 0.0, 0.0]], dtype=F64) * torch.randn(1, 4, generator=g, dtype=F64)
          for _ in range(8)]
    assert bool(certify_shadow(z, sh).certified[0])


def test_float32_noise_is_symmetric():
    """M4: before, the float32 factor 1 + 2^-24 r rounded one sided (moved up 0%)."""
    x = torch.rand(200000, generator=torch.Generator().manual_seed(2)) + 1.0
    with Perturb(torch.Generator().manual_seed(3)):
        y = x * 1.0
    up = float((y > x).float().mean())
    down = float((y < x).float().mean())
    assert up > 0.1 and down > 0.1 and abs(up - down) < 0.05


def test_few_samples_refused():
    with pytest.raises(ValueError, match="below 8"):
        decisions.run(nn.Linear(3, 3), (torch.randn(2, 3),), samples=4)


def test_input_hash_sees_kwarg_names_and_nested_tensors():
    from truestar.decisions.run import _input_sha
    a = torch.zeros(3)
    assert _input_sha((), {"x": a}) != _input_sha((), {"y": a})
    big1, big2 = torch.zeros(5000), torch.zeros(5000)
    big2[2500] = 1.0  # repr of a long tensor elides the middle
    assert _input_sha(([big1],), {}) != _input_sha(([big2],), {})



def test_sampled_audit_mode():
    """project decision 11-30: decision certificates ship as an opt in sampled audit."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 10)).to(torch.bfloat16).eval()
    x = torch.randn(40, 16, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    a = decisions.audit(m, (x,), rate=0.25, samples=8)
    assert len(a.rows) == 10 and a.batch == 40
    d64 = float64_run(m, (x[a.rows],)).argmax(-1)
    # recomputed rows equal float64 by construction; the property under test is that no certified
    # row differs from float64 (assert it alone)
    assert int((a.result.decisions.reshape(-1) != d64.reshape(-1))[a.result.test.certified].sum()) == 0
    assert torch.equal(a.result.decisions[~a.result.test.certified.reshape(a.result.decisions.shape)],
                       d64.reshape(a.result.decisions.shape)[~a.result.test.certified.reshape(a.result.decisions.shape)])
    assert a.result.certificate.method["audit"]["rows"] == a.rows
    with pytest.raises(ValueError, match="rate"):
        decisions.audit(m, (x,), rate=0.0)


class _CopyIntoNarrow(nn.Module):
    """A float64 value written into a preallocated bfloat16 buffer (a static cache fallback)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)
        self.cache = torch.zeros(4, 8, dtype=torch.bfloat16)  # not a buffer: never widened

    def forward(self, x):
        self.cache.copy_(self.lin(x))
        return x + self.cache  # promotes back to float64: nothing downstream looks narrow


def test_guard_refuses_float64_copied_into_narrow_tensor():
    """Round 2 review finding (probe d2): before, copy_ into a bfloat16 tensor rounded silently (3.3e-3)."""
    with pytest.raises(Float64Error):
        float64_run(_CopyIntoNarrow(), (torch.randn(4, 8),))


def test_float64_guard_pause_is_per_thread():
    """Round 2 before, narrowing_allowed() in one thread turned the guard off in every thread."""
    import threading
    from truestar.decisions import narrowing_allowed
    inside, done = threading.Event(), threading.Event()

    def other():
        with narrowing_allowed():
            inside.set()
            done.wait(30)
    t = threading.Thread(target=other)
    t.start()
    inside.wait(30)
    try:
        m = _RMSNormCast()
        x = torch.randn(16, 64, generator=torch.Generator().manual_seed(0)) * 3
        got = float64_run(m, (x,))
        xd = x.double()
        want = m.weight.double() * (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6))
        assert float(((got - want).abs() / want.abs()).max()) < 1e-14
    finally:
        done.set()
        t.join()



class _TwoInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 10)

    def forward(self, x, table):
        return self.lin(x) + table.sum(0)  # table is not batched, though its first dim equals B


def test_audit_slices_only_the_batch_argument():
    """before, every tensor whose first dim happened to equal B was sliced too."""
    torch.manual_seed(0)
    m = _TwoInputs().to(torch.bfloat16).eval()
    x = torch.randn(20, 16).to(torch.bfloat16)
    table = torch.randn(20, 10).to(torch.bfloat16)
    with pytest.raises(ValueError, match="not declared"):
        decisions.audit(m, (x, table), rate=0.25, samples=8)
    a = decisions.audit(m, (x, table), rate=0.25, samples=8, unbatched_args=(1,))
    full = float64_run(m, (x, table)).argmax(-1)[a.rows]
    assert int((a.result.decisions.reshape(-1) != full)[a.result.test.certified].sum()) == 0
    assert torch.equal(a.result.scores.float(), m(x[a.rows], table).float())



class _TableModel(nn.Module):
    """x * p + table.sum(0): table [B, V] is not batched, though its first dim equals B."""

    def __init__(self, v=4):
        super().__init__()
        self.p = nn.Parameter(torch.ones(v))

    def forward(self, x, table):
        return x * self.p + table.sum(0)


def test_recompute_slices_only_the_batch_argument():
    """run() cut every tensor whose first dim equals B for the float64
    recompute, so a fragile row's "exact" decision came from a cut table and was wrong."""
    B, V = 4, 4
    x = torch.zeros(B, V)
    x[0] = torch.tensor([1.0, 1.0 + 2 ** -22, 0.0, 0.0])  # row 0: a near tie (2 ulps), fragile
    x[1:, 0] = 5.0
    table = torch.zeros(B, V)
    table[0, 1], table[1, 1] = -1.0, 1.0  # sums to 0; cut to row 0 alone it would sink class 1
    m = _TableModel()
    with pytest.raises(ValueError, match="not declared"):
        decisions.run(m, (x, table), samples=8)  # the d5 case undeclared: refused, never guessed
    r = decisions.run(m, (x, table), samples=8, unbatched_args=(1,))
    want = float64_run(m, (x, table)).argmax(-1)
    assert 0 in r.recomputed
    assert torch.equal(r.decisions, want), (r.decisions, want)



class _BiasModel(nn.Module):
    """x * p + bias: bias [B, V] is a per row input (a mask or bias), batched like x."""

    def __init__(self, v=3):
        super().__init__()
        self.p = nn.Parameter(torch.ones(v))

    def forward(self, x, bias=None):
        return x * self.p + bias


@pytest.mark.parametrize("as_kwarg", [False, True], ids=["positional", "keyword"])
def test_second_batched_input_is_cut_with_the_rows(as_kwarg):
    """before (4dc33cca) the per row bias was passed whole next to
    the cut rows, broadcast, and row 0's "exact" decision was 5 of 3 classes."""
    B, V = 4, 3
    x = torch.zeros(B, V)
    x[0] = torch.tensor([1.0, 1.0 + 2 ** -22, 0.0])  # row 0: a near tie, fragile
    x[1:, 2] = 5.0
    bias = torch.zeros(B, V)
    bias[1:, 0] = 1.0
    m = _BiasModel()
    args, kw = ((x, bias), {}) if not as_kwarg else ((x,), {"bias": bias})
    name = 1 if not as_kwarg else "bias"
    with pytest.raises(ValueError, match="not declared"):
        decisions.run(m, args, kw, samples=8)
    r = decisions.run(m, args, kw, samples=8, batch_args=(0, name))
    want = float64_run(m, args, kw).argmax(-1)
    assert 0 in r.recomputed
    assert torch.equal(r.decisions, want), (r.decisions, want)
    assert int(r.decisions.max()) < V


def test_recompute_shape_check_refuses_broadcast_rows():
    """(a): a batched input declared unbatched broadcasts against the cut rows; the
    recompute's scores then have the wrong shape and the call raises instead of returning them."""
    B, V = 4, 3
    x = torch.zeros(B, V)
    x[0] = torch.tensor([1.0, 1.0 + 2 ** -22, 0.0])
    x[1:, 2] = 5.0
    bias = torch.zeros(B, V)
    with pytest.raises(ValueError, match="recompute of 1 rows"):
        decisions.run(_BiasModel(), (x, bias), samples=8, unbatched_args=(1,))
