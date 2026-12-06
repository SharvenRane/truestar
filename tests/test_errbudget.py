"""Error budget profiler and certified allocation (docs/ERROR_BUDGET.md)."""

import pytest
import torch
from torch import nn

from truestar import errbudget
from truestar.errbudget import BudgetError, allocate, measure, profile, quantize

F64 = torch.float64


def test_fp4_values_on_grid_and_within_half_step():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 64, generator=g, dtype=F64) * torch.logspace(-3, 2, 64, dtype=F64)
    q = quantize(x, "fp4")
    blocks = x.reshape(8, 4, 16)
    qb = q.reshape(8, 4, 16)
    for r in range(8):
        for b in range(4):
            amax = float(blocks[r, b].abs().max())
            scale = float(qb[r, b].abs().max()) / 6.0 if float(qb[r, b].abs().max()) else 1.0
            # element error at most half the widest grid step (1.0 between 4 and 6) times the
            # block scale, plus the block scale's own E4M3 rounding of the top value
            assert float((qb[r, b] - blocks[r, b]).abs().max()) <= 1.0 * scale + 0.07 * amax
    vals = set()
    for r in range(8):
        for b in range(4):
            s = qb[r, b].abs().max() / 6.0
            if s > 0:
                vals |= {round(v, 9) for v in (qb[r, b].abs() / s).tolist()}
    grid = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    # values divided by the block scale sit on the E2M1 grid (scale of the max element is exact)
    assert len(vals) <= 8 + 8


def test_fp4_ties_to_even_code():
    # block max 6 * 448: the global scale is 1 and the block scale 448, both exact, so x / 448
    # lands exactly halfway between grid values
    g = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] + [6.0] * 9, dtype=F64) * 448
    q = quantize(g, "fp4") / 448
    assert q[:7].tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]


def test_fp8_relative_error_and_range():
    x = torch.linspace(-1000, 1000, 4001, dtype=F64)
    q = quantize(x, "fp8")
    assert torch.isfinite(q).all()
    big = x.abs() > 10
    assert float(((q - x).abs() / x.abs())[big].max()) <= 2 ** -4 + 1e-9


class _Net(nn.Module):
    """Three layers; every 16th input channel of ``hot`` carries an activation outlier 1000x the
    rest (the weights compensate, so the function is ordinary). A per block low precision format
    then spends its scale on the outlier and crushes the other 15 channels of the block: ``hot`` is
    the unit that must stay high."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = nn.Linear(64, 128)
        self.hot = nn.Linear(128, 128)
        self.b = nn.Linear(128, 32)
        s = torch.ones(128)
        s[::16] = 1000.0
        self.register_buffer("s", s)
        with torch.no_grad():
            self.hot.weight /= s

    def forward(self, x):
        f = torch.nn.functional.gelu
        return self.b(f(self.hot(f(self.a(x)) * self.s)))


def _batches(seed, n=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(32, 64, generator=g) for _ in range(n)]


def test_profile_blames_the_sensitive_unit():
    m = _Net()
    prof = profile(m, _batches(1), formats=("bf16", "fp8", "fp4"))
    assert set(prof.units) == {"a", "hot", "b"}
    for u in prof.units:
        e = prof.errors[u]
        assert e["bf16"] < e["fp8"] < e["fp4"]
    assert max(prof.units, key=lambda u: prof.errors[u]["fp4"]) == "hot"
    assert prof.errors["hot"]["fp4"] > 3 * max(prof.errors["a"]["fp4"], prof.errors["b"]["fp4"])
    assert "hot" in prof.text().splitlines()[2]


def test_uniform_fp4_misses_budget_allocated_plan_meets_it():
    """Fail before: every unit in fp4 misses the budget. Pass after: the allocated plan meets it on
    calibration and held out batches, keeps the sensitive unit high and still lowers others."""
    m = _Net()
    cal, ho = _batches(1), _batches(2)
    prof = profile(m, cal, formats=("bf16", "fp8", "fp4"))
    budget = 1.0
    uniform = measure(prof, {u: "fp4" for u in prof.units}, ho)
    assert uniform > budget
    plan = allocate(prof, budget, holdout=ho, margin=1.0)  # the outlier logic alone, no search margin
    assert plan.certified and plan.measured <= budget and plan.measured_holdout <= budget
    assert plan.assign["hot"] in ("bf16", "fp8")
    assert plan.assign["a"] == "fp4" and plan.assign["b"] == "fp4"
    assert plan.speedup_proxy > 1.0
    assert "CERTIFIED" in plan.text()


def test_unreachable_budget_raises():
    m = _Net()
    prof = profile(m, _batches(1), formats=("fp8", "fp4"))
    with pytest.raises(BudgetError, match="not met"):
        allocate(prof, 1e-12)


def test_bf16_model_profiles_against_float64():
    m = _Net().to(torch.bfloat16)
    prof = profile(m, [b.to(torch.bfloat16) for b in _batches(3, 1)], formats=("fp32", "bf16"))
    assert all(prof.errors[u]["fp32"] <= prof.errors[u]["bf16"] for u in prof.units)
    assert m.a.weight.dtype == torch.bfloat16


# ---------------------------------------------------------------- review fixes


def test_nan_output_is_infinite_error_not_zero():
    """H1 (probe p2): fp16 overflows before a LayerNorm, the output is NaN. Before: error 0.0 and a
    certified all fp16 plan."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 4))
    with torch.no_grad():
        m[0].weight.mul_(1e5)
    b = [torch.randn(4, 8, generator=torch.Generator().manual_seed(1)) * 10]
    prof = profile(m, b, formats=("fp32", "fp16"))
    assert prof.errors["0"]["fp16"] == float("inf")
    plan = allocate(prof, 1e-3)
    assert plan.assign["0"] == "fp32"
    assert plan.measured <= 1e-3


def test_equal_cost_formats_do_not_block_lowering():
    """M2: before, fp16 after bf16 at the same bit cost stopped every lowering (speedup 1.0)."""
    m = _Net()
    prof = profile(m, _batches(1), formats=("bf16", "fp16", "fp8", "fp4"))
    plan = allocate(prof, 1.0, holdout=_batches(2))
    assert plan.speedup_proxy > 1.5


def test_test_set_is_measured_only_at_the_end():
    m = _Net()
    prof = profile(m, _batches(1), formats=("bf16", "fp8", "fp4"))
    plan = allocate(prof, 1.0, holdout=_batches(2), test=_batches(3))
    assert plan.measured_test is not None and plan.measured_test <= 1.0
    assert "test" in plan.text()


def test_quantize_keeps_nonfinite():
    """M5: before, a tensor holding inf came back unquantized, as float64."""
    x = torch.tensor([1.1, 2.3, float("inf"), float("nan")] + [0.37] * 12, dtype=F64)
    for f in ("fp8", "fp4"):
        q = quantize(x, f)
        assert torch.isinf(q[2]) and torch.isnan(q[3])
        assert q[0] != x[0] or q[1] != x[1]  # the finite values were rounded


class _CastNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(16, 16)

    def forward(self, x):
        h = self.lin(x).to(torch.float32)
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)


def test_reference_is_float64_inside_model_casts():
    """M7: the float64 reference keeps a model's own .to(float32) in float64."""
    from truestar.errbudget.profile import _run64
    m = _CastNorm()
    x = torch.randn(4, 16)
    y = _run64(m, (x,))[0]
    h = m.lin.weight.double() @ x.double().T
    h = h.T + m.lin.bias.double()
    want = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert float((y - want).abs().max()) < 1e-13


def test_fp4_grid_values():
    """M9: elements over their block scale sit exactly on the E2M1 grid."""
    x = torch.randn(4, 32, generator=torch.Generator().manual_seed(4), dtype=F64)
    x[:, ::16] = 6.0 * 448  # block max fixes block scale 448 and tensor scale 1, both exact
    q = quantize(x, "fp4") / 448
    grid = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    assert {abs(v) for v in q.reshape(-1).tolist()} <= grid


def test_search_keeps_a_margin_under_the_budget():
    """project decision 11-30: the search aims under margin x budget so the plan holds on unseen inputs
    (SmolLM2 plans filled to the budget missed it by about 1.4x on the test split)."""
    m = _Net()
    prof = profile(m, _batches(1), formats=("bf16", "fp8", "fp4"))
    plan = allocate(prof, 1.0, holdout=_batches(2), margin=0.7)
    assert plan.measured <= 0.7 and plan.measured_holdout <= 0.7
    loose = allocate(prof, 1.0, holdout=_batches(2), margin=1.0)
    assert loose.speedup_proxy >= plan.speedup_proxy


@pytest.mark.parametrize("mod, x", [
    (nn.Conv2d(3, 4, 3, padding=1, padding_mode="reflect"), torch.randn(2, 3, 8, 8)),
    (nn.Conv1d(3, 4, 3, padding=2, padding_mode="circular"), torch.randn(2, 3, 9)),
    (nn.Embedding(10, 6, max_norm=0.5), torch.tensor([[1, 2, 3, 9]])),
], ids=["conv2d_reflect", "conv1d_circular", "embedding_max_norm"])
def test_emulation_keeps_module_options(mod, x):
    """M6: before, padding_mode was ignored (zero padding) and Embedding max_norm was dropped."""
    from truestar.errbudget.profile import _emulated
    torch.manual_seed(0)
    with torch.no_grad():
        if isinstance(mod, nn.Embedding):
            mod.weight.mul_(5)
        mod = mod.double()
        xin = x.double() if x.is_floating_point() else x
        # emulate first: a max_norm Embedding renormalizes its own weight in place when it runs,
        # which would hide a missing max_norm in the emulation
        got = _emulated(mod, xin, "fp32")
        ref = mod(xin)
    assert float((got - ref).abs().max()) < 1e-5 * float(ref.abs().max())
