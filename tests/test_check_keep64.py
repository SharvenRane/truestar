"""The float64 reference of `truestar check` stays float64 through the model's own casts (TS018).

A Hugging Face style RMSNorm computes in ``x.to(torch.float32)`` and casts back to the input dtype.
In the float64 reference run that cast used to be a downcast: the reference was float32 math, the
same ops a float32 backend runs, so the CPU float32 replay of the module showed an error of exactly
0. Each test runs with TRUESTAR_CHECK_KEEP64=off (the reference before: must show the shared
rounding, which proves the test fails without the change) and on.
"""

import pytest
import torch
from torch import nn

import truestar
from truestar import codes
from truestar.keep64 import KeepFloat64


class HFRMSNorm(nn.Module):
    def __init__(self, n, eps=1e-6):
        super().__init__()
        self.n = n
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        h = x.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + self.eps)
        return h.to(dt)  # the weight multiply is left out so all of the math sits inside the cast


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 64)
        self.norm = HFRMSNorm(64)
        self.head = nn.Linear(64, 8)

    def forward(self, x):
        y = self.head(self.norm(self.fc(x)))
        return torch.softmax(y, -1, dtype=torch.float32)


def _norm_err(monkeypatch, keep):
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on" if keep else "off")
    torch.manual_seed(0)
    m = Net()
    rep = truestar.check(m, torch.randn(16, 32), backends=["cpu"], drill_ops=False)
    r = rep.results[0]
    norm = next(l for l in r.layers if l.name == "norm")
    return rep, r, norm


def test_reference_no_longer_shares_float32_rounding(monkeypatch):
    rep, r, norm = _norm_err(monkeypatch, keep=False)
    assert norm.isolated.rel_err == 0.0  # before: the reference was float32 math, error exactly 0
    assert "TS018" not in rep.codes
    rep, r, norm = _norm_err(monkeypatch, keep=True)
    assert 1e-9 < norm.isolated.rel_err < 1e-5, norm.isolated.rel_err  # float32 rounding, seen
    assert r.status == "ok", rep.to_text()
    assert "TS018" in rep.codes
    msg = next(i.message for i in rep.issues if i.code == "TS018")
    assert "_to_copy" in msg


def test_mode_keeps_float64_and_counts():
    x = torch.randn(4, 8, dtype=torch.float64)
    with KeepFloat64(torch.float16) as k:  # a float16 model: every one of these casts is at least as precise
        a = x.to(torch.float32)
        b = x.float().half()
        c = torch.softmax(x, -1, dtype=torch.float32)
        d = x.sum(dtype=torch.float32)
        z = torch.zeros(3, dtype=torch.float32)  # a creation op: no float64 input, left alone
        buf = torch.empty(4, 8, dtype=torch.float32)
        buf.copy_(x)  # cannot be widened: counted
    assert a.dtype == b.dtype == c.dtype == d.dtype == torch.float64
    assert torch.equal(a, x) and torch.equal(b, x)
    assert z.dtype == torch.float32 and buf.dtype == torch.float32
    assert sum(k.kept.values()) >= 5 and k.narrowed["copy_"] == 1


def test_float32_casts_of_float32_values_are_untouched():
    x = torch.randn(4, 8)
    with KeepFloat64() as k:
        y = x.to(torch.float16)
    assert y.dtype == torch.float16 and not k.kept


def test_ts018_is_registered():
    assert codes.severity("TS018") == "info" and codes.slug("TS018") == "reference_cast_kept_float64"


# ----------------------------------------------------------------------------- review 03 (H1, H2)


class Rotary(nn.Module):
    """Llama style rotary embedding: inv_freq.float() @ position_ids.float() in float32, cos and
    sin, cast back to the input dtype (the transformers pattern)."""

    def __init__(self, dim=16, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x, position_ids):
        f = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        p = position_ids[:, None, :].float()
        freqs = (f @ p).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return x * emb.cos().to(x.dtype) + x * emb.sin().to(x.dtype)


class RotaryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)
        self.rope = Rotary(16)

    def forward(self, x):
        pos = torch.arange(x.shape[1])[None].expand(x.shape[0], -1)
        return self.rope(self.fc(x), pos)


def test_rotary_reference_stays_float64(monkeypatch):
    """H1: a kept float64 tensor met a float32 one in a matmul and raised; the whole reference fell
    back to CPU float32 (TS003) and TS017 went off. The reference must stay float64."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    rep = truestar.check(RotaryNet(), torch.randn(2, 12, 16), backends=["cpu"], drill_ops=False)
    assert rep.reference == "CPU float64", (rep.reference, rep.codes)
    assert "TS003" not in rep.codes and rep.results[0].status == "ok", rep.to_text()
    assert any(l.bound is not None for l in rep.results[0].layers)  # TS017 still judges


def test_a_failed_kept_run_retries_without_keeping_before_dropping_the_reference(monkeypatch):
    """Never drop to the float32 reference silently because of the mode: if the kept run raises, the
    reference is rerun in float64 with the casts as written, and the report says so."""
    import truestar.keep64 as K

    def boom(self, func, types, args=(), kwargs=None):
        raise RuntimeError("planted failure inside the kept run")
    monkeypatch.setattr(K.KeepFloat64, "__torch_dispatch__", boom)
    torch.manual_seed(0)
    rep = truestar.check(Net(), torch.randn(16, 32), backends=["cpu"], drill_ops=False)
    assert rep.reference == "CPU float64" and "TS003" not in rep.codes, rep.to_text()
    assert "TS018" in rep.codes
    msg = next(i.message for i in rep.issues if i.code == "TS018")
    assert "without keeping" in msg


class FakeQuant(nn.Module):
    """x.to(bfloat16).to(x.dtype): quantization by design."""

    def forward(self, x):
        return x.to(torch.bfloat16).to(x.dtype)


class FQNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.q = FakeQuant()
        self.fc2 = nn.Linear(64, 8)

    def forward(self, x):
        return self.fc2(self.q(self.fc1(x)))


def test_a_cast_narrower_than_the_model_dtype_is_kept_as_written(monkeypatch):
    """H2: widening x.to(bfloat16) in a float32 model removes the model's own rounding from the
    reference and makes a correct model SUSPECT."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    rep = truestar.check(FQNet(), torch.randn(16, 32), backends=["cpu"], drill_ops=False)
    assert rep.results[0].status == "ok", rep.to_text()
    with KeepFloat64(torch.float32) as k:
        y = torch.randn(4, dtype=torch.float64).to(torch.bfloat16)
        z = torch.randn(4, dtype=torch.float64).to(torch.float32)
    assert y.dtype == torch.bfloat16 and z.dtype == torch.float64
    assert k.kept and k.narrow_kept


# ----------------------------------------------------------------------------- bit tricks, out=


class SignBits(nn.Module):
    """A bit trick of a float32 model: the absolute value through the int32 view of the bits."""

    def forward(self, x):
        b = x.view(torch.int32) & 0x7FFFFFFF
        return b.view(torch.float32) * 2.0


class BitsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 64)
        self.abs = SignBits()
        self.head = nn.Linear(64, 8)

    def forward(self, x):
        return self.head(self.abs(self.fc(x)))


def test_a_bit_trick_keeps_a_float64_reference(monkeypatch):
    """x.view(torch.int32) on what is float64 in the reference doubles the length and fails; the
    reference used to fall back to CPU float32 (TS003). The view now sees the bits of the model's
    own dtype and TS018 names it."""
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    rep = truestar.check(BitsNet(), torch.randn(8, 32), backends=["cpu"], drill_ops=False)
    assert rep.reference == "CPU float64" and "TS003" not in rep.codes, rep.to_text()
    assert rep.results[0].status == "ok", rep.to_text()
    msg = next(i.message for i in rep.issues if i.code == "TS018")
    assert "view" in msg and "failed" not in msg, msg


class OutNarrow(nn.Module):
    def forward(self, x):
        buf = torch.empty(x.shape, dtype=torch.float32)
        torch.mul(x, 3.0, out=buf)
        return buf.to(x.dtype)


def test_out_and_in_place_narrowing_are_named(monkeypatch):
    """torch.mul(..., out=float32 buffer) and buf.add_(float64) round the reference; TS018 names them."""
    x = torch.randn(4, 8, dtype=torch.float64)
    with KeepFloat64(torch.float32) as k:
        OutNarrow()(x)
        buf = torch.zeros(4, 8, dtype=torch.float32)
        buf.add_(x)
    assert k.narrowed.get("mul", 0) == 1 and k.narrowed.get("add_", 0) == 1, dict(k.narrowed)


# ----------------------------------------------------------------------------- range, not only epsilon


class Fp16Saturate(nn.Module):
    """A bfloat16 model's deliberate float16 step: scaled values past float16's 65504 become
    infinities there and are clipped to 57344 (a saturating float16 cache, say)."""

    def forward(self, x):
        h = (x * 2.0 ** 18).to(torch.float16)      # a power of two: exact in every dtype here
        h = torch.nan_to_num(h, posinf=57344.0, neginf=-57344.0)   # exact in float16 and bfloat16
        return h.to(x.dtype) / 2.0 ** 18


class SatNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(32, 64)
        self.sat = Fp16Saturate()
        self.head = nn.Linear(64, 8)

    def forward(self, x):
        return self.head(self.sat(self.fc(x)))


def test_a_cast_to_a_dtype_with_less_range_is_kept_as_written():
    """float16 has a smaller epsilon than bfloat16 but a far smaller range, so
    it is not at least as precise as a bfloat16 model's dtype. Compared by epsilon alone, the
    reference widened x.to(float16) and lost the model's own saturation."""
    x = torch.tensor([1e5, -2.0, 0.5], dtype=torch.float64)
    with KeepFloat64(torch.bfloat16) as k:
        y = x.to(torch.float16)
        z = x.to(torch.float32)
    assert y.dtype == torch.float16 and bool(torch.isinf(y[0])), y
    assert z.dtype == torch.float64 and k.narrow_kept["_to_copy"] == 1 and k.kept["_to_copy"] == 1
    with KeepFloat64(torch.float16) as k16:      # float32 covers float16's range and precision
        assert x.to(torch.float32).dtype == torch.float64
    with KeepFloat64(torch.float32) as k32:      # neither half dtype covers float32
        assert x.to(torch.float16).dtype == torch.float16 and x.to(torch.bfloat16).dtype == torch.bfloat16
    assert k16.kept and len(k32.narrow_kept) == 1 and sum(k32.narrow_kept.values()) == 2


def test_a_bfloat16_model_with_a_saturating_float16_step_checks_ok(monkeypatch):
    monkeypatch.setenv("TRUESTAR_CHECK_KEEP64", "on")
    torch.manual_seed(0)
    m = SatNet().to(torch.bfloat16)
    x = torch.randn(16, 32).to(torch.bfloat16)
    rep = truestar.check(m, x, backends=["cpu"], drill_ops=False)
    assert rep.reference == "CPU float64", rep.to_text()
    assert rep.results[0].status == "ok", rep.to_text()
