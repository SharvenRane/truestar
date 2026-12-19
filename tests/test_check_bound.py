"""The derived per element and per slice bound of `truestar check` (truestar.checkbound, TS017).

The fixed floors (float32 1e-4, float16 5e-3, bfloat16 4e-2, eight times that for an element or a
slice) let a kernel bug of ten times the rounding through. Each planted test below runs twice: with
TRUESTAR_CHECK_BOUND=off (the scoring before the derived bound: must stay OK, which proves the test
fails without the change) and on (must be SUSPECT with TS017 on the faulty module). Plants are sized
from the rounding measured in the test itself (EFFICIENCY rule 19): the rms error of a correct
low precision Linear against float64 on the same rounded inputs.
"""

import pytest
import platform as _platform

# torch's own CPU kernels on arm64 (torch 2.15 on a Graviton3, 0.6 J4, local_agents/DONE_06_L9.md):
# strict, so a torch that fixes them fails here and the mark is removed
_TORCH_ARM64 = pytest.mark.xfail(_platform.machine().lower() in ("arm64", "aarch64"), strict=True,
                                 reason="torch on arm64: " + "float32 tanh up to 1324 ulp off (0.56 on x86_64)")
import torch
import torch.nn.functional as F
from torch import nn

from _backend_flags import backend_flags  # noqa: F401  (a fixture)

import truestar
from truestar import codes
from truestar.compare import OK, SUSPECT

_ACCEL = next((b for b in truestar.available_backends() if b.name != "cpu"), None)
ACCEL = _ACCEL.name if _ACCEL else None
needs_accel = pytest.mark.skipif(ACCEL is None, reason="needs a GPU backend (cuda, rocm, mps, xpu)")

HALF = {"fp16": torch.float16, "bf16": torch.bfloat16}
ALL = {"fp32": torch.float32, **HALF}
ROW = 5


class RowBug(nn.Linear):
    """A Linear whose low precision runs scale output row ROW (or one element of it) by 1 + amount:
    a wrong tail tile or one bad sequence. The float64 reference run is exact."""

    def __init__(self, i, o, amount=0.0, element=False):
        super().__init__(i, o)
        self.amount, self.element = amount, element

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if y.dtype != torch.float64 and self.amount:
            y = y.clone()
            if self.element:
                y[ROW, 7] = y[ROW, 7] * (1 + self.amount)
            else:
                y[ROW] = y[ROW] * (1 + self.amount)
        return y


class Net(nn.Module):
    def __init__(self, amount=0.0, element=False):
        super().__init__()
        self.fc1 = RowBug(64, 256, amount, element)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(256, 16)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def _rounding(dtype, device="cpu"):
    """rms relative error of a correct Linear in `dtype` (the size of the rounding a bug is
    measured against)."""
    torch.manual_seed(2)
    m = Net().to(dtype).to(device)
    x = torch.randn(64, 64).to(dtype).to(device)
    y = F.linear(x, m.fc1.weight, m.fc1.bias).cpu().double()
    # MPS has no float64: its reference runs on the CPU from the same rounded values
    on = "cpu" if torch.device(device).type == "mps" else device
    x, w, b = (t.to(on).double() for t in (x, m.fc1.weight, m.fc1.bias))
    y64 = F.linear(x, w, b).cpu()
    return float(((y - y64).norm() / y64.norm()).detach())


def _check(model, x, backend, bound, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CHECK_BOUND", "on" if bound else "off")
    return truestar.check(model, x, backends=[backend], drill_ops=False).results[0]


def _planted(dtype, mult, backend, monkeypatch, element=False):
    dev = "cpu" if backend == "cpu" else _ACCEL.device
    amount = mult * _rounding(dtype, dev)
    torch.manual_seed(2)
    m = Net(amount, element).to(dtype)
    torch.manual_seed(1)
    x = torch.randn(64, 64).to(dtype)
    return (_check(m, x, backend, False, monkeypatch), _check(m, x, backend, True, monkeypatch))


def _layer(res, name):
    return next(l for l in res.layers if l.name == name)


def _assert_caught(old, new, where):
    assert old.status == OK, "the fixed floors alone must miss this plant (else the test proves nothing)"
    assert new.status == SUSPECT and "TS017" in new.codes, [str(i) for i in new.issues]
    assert new.first_divergent is not None and new.first_divergent.name == "fc1"
    b = _layer(new, "fc1").bound
    assert b is not None and not b["ok"] and where in b["at"], b


# ----------------------------------------------------------------------------- planted bugs (CPU)


@pytest.mark.parametrize("dk", list(HALF))
def test_row_ten_roundings_off_is_caught_in_half_precision(dk, monkeypatch):
    old, new = _planted(HALF[dk], 10, "cpu", monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


def test_row_thirty_roundings_off_is_caught_in_float32(monkeypatch):
    old, new = _planted(torch.float32, 30, "cpu", monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


def test_row_ten_roundings_off_is_caught_in_float32(monkeypatch):
    """Rule 19 in float32: a row 10x the measured rounding is caught (failed before the exchangeable
    partial sum model in tolerance._partial_sum_sigma: 0.4 of the limit)."""
    old, new = _planted(torch.float32, 10, "cpu", monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


@pytest.mark.parametrize("dk", list(HALF))
def test_one_element_hundred_roundings_off_is_caught_in_half_precision(dk, monkeypatch):
    old, new = _planted(HALF[dk], 100, "cpu", monkeypatch, element=True)
    _assert_caught(old, new, f"element [{ROW}, 7]")


# ----------------------------------------------------------------------------- no false alarms


def _clean_models():
    return {
        "mlp": (lambda: Net(), (64, 64)),
        "encoder": (lambda: nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True),
                    (4, 16, 64)),
        "cnn": (lambda: nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(),
                                      nn.MaxPool2d(2), nn.Conv2d(16, 8, 3), nn.AdaptiveAvgPool2d(1),
                                      nn.Flatten(), nn.Linear(8, 10), nn.Softmax(-1)),
                (4, 3, 32, 32)),
        "norms": (lambda: nn.Sequential(nn.Linear(32, 128), nn.LayerNorm(128), nn.SiLU(),
                                        nn.Linear(128, 32), nn.Tanh()), (16, 32)),
    }


def _clean(backend, monkeypatch):
    for name, (mk, shape) in _clean_models().items():
        for dk, dt in ALL.items():
            torch.manual_seed(3)
            m = mk().eval().to(dt)
            x = torch.randn(*shape).to(dt)
            r = _check(m, x, backend, True, monkeypatch)
            judged = [l for l in r.layers if l.bound is not None]
            assert r.status == OK, (name, dk, [str(i) for i in r.issues])
            assert judged, (name, dk, "no module was judged by the derived bound")
            # margin: every correct module well inside its bound (measured worst 0.29 on the CPU)
            worst = max(l.bound["ratio"] for l in judged)
            assert worst < 0.6, (name, dk, worst)


@_TORCH_ARM64
def test_clean_models_stay_clean_with_margin_on_the_cpu(monkeypatch):
    _clean("cpu", monkeypatch)


def test_switch_off_judges_nothing(monkeypatch):
    torch.manual_seed(3)
    r = _check(Net(), torch.randn(8, 64), "cpu", False, monkeypatch)
    assert all(l.bound is None for l in r.layers)


def test_bound_is_in_the_agent_json_and_ts017_is_registered(monkeypatch):
    assert codes.severity("TS017") == "warning" and codes.slug("TS017") == "over_derived_bound"
    torch.manual_seed(3)
    r = _check(Net(), torch.randn(8, 64), "cpu", True, monkeypatch)
    d = _layer(r, "fc1").as_dict()
    assert d["bound"]["ok"] is True and d["bound"]["elements"] == 8 * 256


# ----------------------------------------------------------------------------- the accelerator


@needs_accel
def test_clean_models_stay_clean_with_margin_on_the_accelerator(monkeypatch):
    _clean(ACCEL, monkeypatch)


def _rpr(backend_flags, on):
    """cuBLAS's reduced precision sum switches; other accelerators (mps) have none to set."""
    if _ACCEL.device.split(":")[0] != "cuda":
        return
    m = torch.backends.cuda.matmul
    backend_flags.set(m, "allow_fp16_reduced_precision_reduction", on)
    backend_flags.set(m, "allow_bf16_reduced_precision_reduction", on)


@needs_accel
@pytest.mark.parametrize("dk", list(HALF))
def test_row_ten_roundings_off_is_caught_on_the_accelerator_without_reduced_precision_sums(dk, monkeypatch, backend_flags):
    _rpr(backend_flags, False)
    old, new = _planted(HALF[dk], 10, ACCEL, monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


@needs_accel
@pytest.mark.parametrize("dk", list(HALF))
def test_row_thirty_roundings_off_is_caught_on_the_accelerator_with_torch_defaults(dk, monkeypatch, backend_flags):
    # torch allows cuBLAS reduced precision split K sums by default; the error model then allows a
    # rounding of every partial sum, so a row needs about 30 roundings (measured: 10x at 0.7 of the
    # limit, 30x at 2.1, RTX 5060, 2026-11-30)
    _rpr(backend_flags, True)
    old, new = _planted(HALF[dk], 30, ACCEL, monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


@needs_accel
def test_float32_row_hundred_roundings_off_is_caught_on_the_accelerator(monkeypatch):
    old, new = _planted(torch.float32, 100, ACCEL, monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


# ----------------------------------------------------------------------------- review 03 (H3)


class ParentBug(nn.Module):
    """A block whose own code (outside its child) is 50% wrong in low precision; its child Linear
    carries a small TS017 only plant (a row 30 roundings off)."""

    def __init__(self, amount):
        super().__init__()
        self.fc = RowBug(64, 256, amount)

    def forward(self, x):
        y = self.fc(x)
        if y.dtype != torch.float64:
            y = y * 1.5
        return torch.tanh(y)


class Outer(nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.blk = ParentBug(amount)
        self.head = nn.Linear(256, 8)

    def forward(self, x):
        return self.head(self.blk(x))


def test_a_bound_only_child_does_not_hide_a_divergent_parent(monkeypatch):
    """H3: a child flagged only by TS017 kept its parent from being replayed, so the parent's own 50%
    error went unnamed and first_divergent pointed at the child."""
    amount = 30 * _rounding(torch.bfloat16)
    torch.manual_seed(2)
    m = Outer(amount).to(torch.bfloat16)
    torch.manual_seed(1)
    x = torch.randn(64, 64).to(torch.bfloat16)
    r = _check(m, x, "cpu", True, monkeypatch)
    assert r.first_divergent is not None and r.first_divergent.name == "blk", [str(i) for i in r.issues]
    assert r.first_divergent.status == "divergent" and "TS010" in r.codes
    assert _layer(r, "blk.fc").bound is not None and not _layer(r, "blk.fc").bound["ok"]


@needs_accel
def test_float32_row_ten_roundings_off_is_caught_on_the_accelerator(monkeypatch):
    """Rule 19 on the GPU in float32: a row 10x the measured rounding is caught (needed 100x before the
    exchangeable partial sum model of tolerance._partial_sum_sigma)."""
    old, new = _planted(torch.float32, 10, ACCEL, monkeypatch)
    _assert_caught(old, new, f"index {ROW} of dim 0")


# ----------------------------------------------------------------------------- 1-D outputs and parents


class VecBug(nn.Module):
    """A 1-D output (a matrix vector product); its low precision run scales the last 64 of 512
    outputs (a wrong tail tile) by 1 + amount or 1 - amount in turn."""

    def __init__(self, amount):
        super().__init__()
        self.w = nn.Parameter(torch.randn(512, 64) / 8)
        self.amount = amount

    def forward(self, x):
        y = self.w @ x
        if y.dtype != torch.float64 and self.amount:
            y = y.clone()
            sign = torch.tensor([1.0, -1.0], dtype=y.dtype).repeat(32)  # no lean: TS961 stays quiet
            y[-64:] = y[-64:] * (1 + self.amount * sign)
        return y


class VecNet(nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.mv = VecBug(amount)

    def forward(self, x):
        return torch.tanh(self.mv(x))


def test_a_wrong_tail_tile_of_a_1d_output_is_caught(monkeypatch):
    """A 1-D output had only the element rule and the whole output rule: a tail tile of 64 of 512
    elements 10 roundings off passed both. Contiguous windows are judged as slices now."""
    amount = 10 * _rounding(torch.bfloat16)
    torch.manual_seed(2)
    m = VecNet(amount).to(torch.bfloat16)
    torch.manual_seed(1)
    x = torch.randn(64).to(torch.bfloat16)
    old = _check(m, x, "cpu", False, monkeypatch)
    assert old.status == OK
    new = _check(m, x, "cpu", True, monkeypatch)
    b = _layer(new, "mv").bound
    assert new.status == SUSPECT and "TS017" in new.codes and not b["ok"], b
    assert "window" in b["at"], b


class OwnRowBug(nn.Module):
    """A block whose own code (a residual add) is a few roundings wrong on one row in low precision;
    its child Linear is correct."""

    def __init__(self, amount):
        super().__init__()
        self.fc = nn.Linear(64, 64)
        self.amount = amount

    def forward(self, x):
        y = x + self.fc(x)
        if y.dtype != torch.float64 and self.amount:
            y = y.clone()
            y[ROW] = y[ROW] * (1 + self.amount)
        return y


class OwnNet(nn.Module):
    def __init__(self, amount):
        super().__init__()
        self.blk = OwnRowBug(amount)
        self.head = nn.Linear(64, 8)

    def forward(self, x):
        return self.head(self.blk(x))


def test_a_parent_s_own_code_is_judged_by_the_bound(monkeypatch):
    """The bound judged leaf modules only, so a bug of ten roundings in a parent's own code (here a
    residual add) passed. A parent with own ops whose children all pass is judged too."""
    amount = 10 * _rounding(torch.bfloat16)
    torch.manual_seed(2)
    m = OwnNet(amount).to(torch.bfloat16)
    torch.manual_seed(1)
    x = torch.randn(64, 64).to(torch.bfloat16)
    old = _check(m, x, "cpu", False, monkeypatch)
    assert old.status == OK
    new = _check(m, x, "cpu", True, monkeypatch)
    assert new.status == SUSPECT and "TS017" in new.codes, [str(i) for i in new.issues]
    assert new.first_divergent.name == "blk"
    assert _layer(new, "blk").bound is not None and not _layer(new, "blk").bound["ok"]
    assert _layer(new, "blk.fc").bound["ok"]


# ----------------------------------------------------------------------------- norms that cast to float32 themselves


class CastRMSNorm(nn.Module):
    """Hugging Face's LlamaRMSNorm: the whole norm in float32 through the module's own cast."""

    def __init__(self, n=64, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n) + 0.1 * torch.randn(n, generator=torch.Generator().manual_seed(4)))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        h = x.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + self.eps)
        return self.weight * h.to(dt)


def _cuda_like_rmsnorm(m, x, rsqrt_ulps=2, plant_row=None, plant_ulps=0):
    """The norm in float32 as a CUDA run computes it: rsqrt a few ulps off (rsqrt.approx is within
    2 ulps), every other step rounded once; optionally one row planted plant_ulps ulps off."""
    h = x.to(torch.float32)
    var = h.pow(2).mean(-1, keepdim=True)
    r = torch.rsqrt(var + m.eps)
    for _ in range(rsqrt_ulps):
        r = torch.nextafter(r, torch.full_like(r, float("inf")))
    out = m.weight * (h * r).to(x.dtype)
    if plant_row is not None:
        ulp = torch.finfo(out.dtype).eps * out[plant_row].abs()
        out = out.clone()
        out[plant_row] = (out[plant_row].double() + plant_ulps * ulp.double()).float()
    return out


def _judge_rms(out, x, m, dtype=torch.float32):
    from truestar import checkbound
    return checkbound.judge(m, (x,), {}, [out.detach()], dtype, "cuda", False)


def test_a_norm_that_casts_to_float32_gets_its_derived_terms(monkeypatch):
    """HIGH (12-01): truestar check called a correct Llama SUSPECT on every sm_120 card. The error model
    saw no op inside the module's own float32 cast, so the RMSNorm bound was about 1 ulp while CUDA's
    rsqrt (2 ulps) and its mean's sum order gave 2 to 3. The bound's derive now keeps those casts in
    float64 (as the check's reference does), so mean, rsqrt and the products carry their terms."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    m = CastRMSNorm()
    x = torch.randn(6, 64) * 3
    r = _judge_rms(_cuda_like_rmsnorm(m, x), x, m)
    assert r is not None and r["ok"], r


def test_a_norm_that_casts_to_float32_still_refuses_ten_times_its_rounding(monkeypatch):
    """Rule 19: the same norm with one row 30 ulps off (10x the 3 ulps a correct CUDA run reaches) is
    refused."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    m = CastRMSNorm()
    x = torch.randn(6, 64) * 3
    r = _judge_rms(_cuda_like_rmsnorm(m, x, plant_row=2, plant_ulps=30), x, m)
    assert r is not None and not r["ok"], r


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_half_model_norm_cast_to_float32_still_refuses_two_ulps(monkeypatch, dtype):
    """keeping the float32 casts of a half precision model gave the float32 ops terms at
    the half dtype's unit roundoff, so one row 2 ulps off (1.6% in bfloat16) passed. A half model's
    bound is derived as written (checkbound.KEEP_DTYPES), as before the keep, and refuses it."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    m = CastRMSNorm().to(dtype)
    x = (torch.randn(6, 64) * 3).to(dtype)
    r = _judge_rms(_cuda_like_rmsnorm(m, x, plant_row=2, plant_ulps=2), x, m, dtype)
    assert r is not None and not r["ok"], r
