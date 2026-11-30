"""sim:hexagon against real Snapdragon NPU outputs (docs/DEVICES.md section 7, P59).

The fixture holds device taps of the Qualcomm AI Hub battery (docs/QAIHUB.md) for three input
seeds: the battery's own (20261124), set A (20261128) and set B (20261129, MLP input times 2.5 so
that 1,895 GELU inputs sit at |x| >= 3), from the S26 (Hexagon v81, TFLite NPU) and the X Elite
(v73, QNN DLC). Every expected number below is a measurement of that data, not a target the
simulation was tuned to. What was fitted on what (scripts/hexagon_sim_fit.py):

* GELU: the battery seed and every other point (sorted by input) of set B. Set A and the other
  half of set B are held out.
* softmax: the S26 rows of the battery seed only. Sets A and B and every X Elite row are held out.
"""

import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar.check import check
from truestar.conform import qaihub_battery as B
from truestar.devsim import get_profile, simulate
from truestar.devsim import hexagon as HX

DATA = os.path.join(os.path.dirname(__file__), "data", "hexagon_npu_taps.npz")
SEED_A, SEED_B, B_MLP_SCALE = 20261128, 20261129, 2.5


def r16(v):
    return np.asarray(v, np.float64).astype(np.float16).astype(np.float64)


def rel_l2(a, ref):
    return float(np.linalg.norm(a - ref) / np.linalg.norm(ref))


@pytest.fixture(scope="module")
def dev():
    z = np.load(DATA)
    return {k: z[k].astype(np.float64) for k in z.files}


@pytest.fixture(scope="module")
def arrs():
    return B.inputs("float")


def _sim(sub, x, profile):
    with torch.no_grad(), simulate(profile):
        out = sub(*[torch.from_numpy(v) for v in x])
    return [r16(o.double().numpy()) for o in out]


def _seed_inputs(seed, mlp_scale=1.0):
    """The battery's inputs for another seed, as qaihub/hexseed built them (same weights)."""
    out = {k: B._f32(B._uniform(seed + 50 + i, shape)) for i, (k, shape) in enumerate(B.FLOAT_INPUTS.items())}
    if mlp_scale != 1.0:
        out["x_mlp"] = (out["x_mlp"].astype(np.float64) * mlp_scale).astype(np.float32)
    return out


@pytest.fixture(scope="module")
def arrs_a():
    return _seed_inputs(SEED_A)


@pytest.fixture(scope="module")
def arrs_b():
    return _seed_inputs(SEED_B, B_MLP_SCALE)


def _fused_pre(arrs):
    fc1 = B.float_model().mlp.fc1
    return r16(arrs["x_mlp"]) @ r16(fc1.weight.detach().numpy()).T + r16(fc1.bias.detach().numpy())


def _held_out_b(x):
    order = np.argsort(x.ravel(), kind="stable")
    test = np.ones(x.size, bool)
    test[order[::2]] = False  # the fit used these points of set B (scripts/hexagon_sim_fit.py)
    return test.reshape(x.shape)


# ----------------------------------------------------------------------------- the fitted curve


def test_gelu_curve_on_a_held_out_seed(dev, arrs_a):
    x = _fused_pre(arrs_a)
    want = dev["a_s26_fc1_gelu"]
    ours = HX.gelu(torch.from_numpy(x)).numpy()
    exact = r16(F.gelu(torch.from_numpy(r16(x))).numpy())  # what sim:ieee-f16 computes
    # measured: 1.23e-4 and 93.8%; exact GELU 2.66e-3 and 6.6%; the 11-25 curve 89.9%
    assert rel_l2(ours, want) < 1.5e-4
    assert rel_l2(exact, want) > 2.4e-3
    assert np.mean(ours == want) > 0.925
    assert np.mean(exact == want) < 0.08
    assert np.abs(ours - want).max() <= 2.0 ** -9  # never more than one float16 step at |y| < 4


@pytest.mark.parametrize("key", ["b_s26_fc1_gelu", "b_xelite_fc1_gelu"])
def test_gelu_tail_on_held_out_points(dev, arrs_b, key):
    """|x| >= 3 (set B, the half the fit never saw): above the clamp the device returns x cut
    toward zero, below it 0. Round to nearest (the 11-25 profile) matched 49% above +3 and missed
    by up to 0.0078."""
    x = _fused_pre(arrs_b)
    test = _held_out_b(x)
    want = dev[key]
    ours = HX.gelu(torch.from_numpy(x)).numpy()
    hi, lo = test & (x >= 3), test & (x <= -3)
    assert hi.sum() == 482 and lo.sum() == 466
    # measured: S26 482 of 482, X Elite 481 of 482 (the two chips differ on that one element)
    assert np.mean(ours[hi] == want[hi]) >= 0.997
    assert np.mean(ours[lo] == want[lo]) > 0.97  # measured 98.1%: the misses sit at the clamp edge
    nearest = r16(x)
    assert np.mean(nearest[hi] == want[hi]) < 0.55  # measured 49%
    # measured largest miss: 0.0020 (S26), 0.0039 (X Elite); round to nearest: 0.0078
    assert np.abs(ours - want)[test].max() <= 2.0 ** -8
    assert np.abs(nearest - want)[hi].max() >= 2.0 ** -7
    assert np.mean(ours[test] == want[test]) > 0.87  # measured 89.0% (S26), 88.5% (X Elite)


def test_gelu_reads_the_unrounded_accumulator(dev, arrs_a):
    x = _fused_pre(arrs_a)
    want = dev["a_s26_fc1_gelu"]
    fused = HX.gelu(torch.from_numpy(x)).numpy()
    unfused = HX.gelu(torch.from_numpy(r16(x))).numpy()
    # measured: 93.8% against 73.0% bit equal; the fusion is what the data says, not a choice
    assert np.mean(fused == want) > np.mean(unfused == want) + 0.15


def test_toward_zero_rounding():
    f16 = torch.float16
    up = torch.nextafter(torch.tensor(1.0, dtype=torch.float64).to(f16).double(), torch.tensor(2.0).double())
    x = torch.tensor([1.0, 1.0 + 2.0 ** -10, 1.0 + 2.0 ** -10 - 1e-9, -(1.0 + 2.0 ** -10 - 1e-9), 1.0 - 1e-9,
                      -(1.0 - 1e-9), 0.0, -0.0, 1e-9, -1e-9, 65519.0, 1e6, -1e6, 6e-8, float("inf"),
                      -float("inf")], dtype=torch.float64)
    y = HX.toward_zero16(x)
    below_one = 1.0 - 2.0 ** -11
    big = float(torch.finfo(f16).max)
    assert y.tolist() == [1.0, 1.0 + 2.0 ** -10, 1.0, -1.0, below_one, -below_one, 0.0, -0.0, 0.0, -0.0,
                          65504.0, big, -big, 2.0 ** -24, float("inf"), -float("inf")]
    assert torch.signbit(y[7]) and torch.signbit(y[9]) and up.item() > 1.0
    assert torch.isnan(HX.toward_zero16(torch.tensor([float("nan")], dtype=torch.float64))).all()
    g = torch.Generator().manual_seed(0)
    v = (torch.rand(20000, dtype=torch.float64, generator=g) - 0.5) * 16
    t = HX.toward_zero16(v)
    assert torch.equal(t, t.to(f16).double()) and bool((t.abs() <= v.abs()).all())
    step = torch.maximum(t.abs(), torch.tensor(2.0 ** -14, dtype=torch.float64)) * 2.0 ** -9
    assert bool(((v.abs() - t.abs()) < step).all())  # less than one float16 step away


def test_gelu_clamps_and_special_values():
    x = torch.tensor([-1e4, -3.1, -3.03, 0.0, 3.1, 1e4, -float("inf"), float("inf"), float("nan")],
                     dtype=torch.float64)
    y = HX.gelu(x)
    assert y[:3].tolist() == [0.0, 0.0, 0.0]  # device: every input at or below -3.03 gave 0
    assert y[3].item() == 0.0
    assert y[4].item() == 3.099609375 and y[5].item() == 1e4  # x cut toward zero to float16
    assert y[6].item() == 0.0 and y[7].item() == float("inf") and torch.isnan(y[8])
    # device: last nonzero output at -3.0208, first 0 at -3.0219; phi reaches 1 between 2.96 and 3.0
    assert 3.0208 < HX.NEG_ZERO < 3.03 and 2.95 < HX.POS_ONE <= 3.0
    tiny = HX.gelu(torch.tensor([1e-30, -1e-30, 5e-324, 1e-3], dtype=torch.float64))
    assert tiny[:3].abs().max().item() == 0.0 and 0.0 < tiny[3].item() < 1e-3
    assert torch.equal(y[:8], y[:8].to(torch.float16).double())  # float16 values already


# ----------------------------------------------------------------------------- softmax


def _enc(arrs, profile, notes=None):
    m = B.float_model().enc
    with torch.no_grad(), simulate(profile, notes):
        out = m(torch.from_numpy(arrs["x_enc"]))
    return [r16(o.double().numpy()) for o in out]


@pytest.mark.parametrize("which,key,eq_min,ratio_max", [
    ("fit", "s26_softmax", 0.42, 1.2),        # the rows the curve was fitted on: 44.7%, 1.12
    ("a", "a_s26_softmax", 0.42, 1.2),        # held out seed: 44.8%, 1.12
    ("b", "b_s26_softmax", 0.42, 1.2),        # held out seed: 45.2%, 1.11
    ("a", "a_xelite_softmax", 0.26, 1.3),     # held out seed and chip (v73): 28.8%, 1.22
])
def test_softmax_matches_recorded_taps(dev, arrs, arrs_a, arrs_b, which, key, eq_min, ratio_max):
    a = {"fit": arrs, "a": arrs_a, "b": arrs_b}[which]
    want = dev[key]
    ref = B.float_reference(a)["enc.softmax"]
    notes = set()
    ours, plain = _enc(a, "sim:hexagon", notes)[0], _enc(a, "sim:ieee-f16")[0]
    assert any(n.startswith("TS1140: aten._softmax") and "folded in" in n for n in notes)
    assert np.mean(ours == want) > eq_min
    assert np.mean(plain == want) < 0.22  # measured 15.9% to 21.2%
    # device error over simulated error, both to float64 (what truestar conform qaihub reports):
    # measured 1.11 to 1.22 against 1.76 to 2.10 for correct float16
    ratio, ratio_plain = rel_l2(want, ref) / rel_l2(ours, ref), rel_l2(want, ref) / rel_l2(plain, ref)
    assert 1.0 < ratio < ratio_max and ratio_plain > 1.7
    assert rel_l2(ours, want) < 0.62 * rel_l2(plain, want)  # measured 0.33 to 0.34 (v81), 0.54 (v73)
    # the device's rows sum to 0.9990 to 0.9991, not 1: the reciprocal's own error
    assert abs(ours.sum(-1).mean() - want.sum(-1).mean()) < 1.5e-4
    assert abs(plain.sum(-1).mean() - 1.0) < 2e-5 and want.sum(-1).mean() < 0.9993


def test_softmax_fit_does_not_overfit(dev, arrs, arrs_a, arrs_b):
    """Bit equality on the held out seeds is within one point of the fitted rows."""
    eq = {k: np.mean(_enc(a, "sim:hexagon")[0] == dev[key])
          for k, a, key in (("fit", arrs, "s26_softmax"), ("a", arrs_a, "a_s26_softmax"), ("b", arrs_b, "b_s26_softmax"))}
    assert abs(eq["a"] - eq["fit"]) < 0.02 and abs(eq["b"] - eq["fit"]) < 0.02, eq


def test_attention_taps_downstream_of_softmax(dev, arrs_a):
    ref = B.float_reference(arrs_a)
    ours, plain = _enc(arrs_a, "sim:hexagon"), _enc(arrs_a, "sim:ieee-f16")
    # enc.attn_out on the held out seed: bit equal 40.1% against 14.3%; ratio 1.09 against 1.67
    want = dev["a_s26_attn_out"]
    assert np.mean(ours[1] == want) > 0.36 and np.mean(plain[1] == want) < 0.18
    assert rel_l2(want, ref["enc.attn_out"]) / rel_l2(ours[1], ref["enc.attn_out"]) < 1.2
    assert rel_l2(want, ref["enc.attn_out"]) / rel_l2(plain[1], ref["enc.attn_out"]) > 1.5
    # enc.out (softmax, then a GELU the fit never saw): 34.6% against 16.4%
    want = dev["a_s26_enc_out"]
    assert np.mean(ours[3] == want) > 0.31 and np.mean(plain[3] == want) < 0.2


def test_softmax_scale_folding_and_special_values():
    torch.manual_seed(0)
    x = torch.randn(5, 32) * 3
    c = 0.17677669529663687
    with torch.no_grad():
        notes = set()
        with simulate("sim:hexagon", notes):
            folded = torch.softmax(x * c, dim=-1)
            divided = torch.softmax(x / (1 / c), dim=-1)
            h = x * c
            h.add_(1.0)  # an in place write: the kept product is stale and must not be used
            stale = torch.softmax(h, dim=-1)
            fresh = torch.softmax(x * c + 1.0, dim=-1)
            plain_in = torch.softmax(x, dim=0)
            by_tensor = torch.softmax(x * torch.full_like(x, c), dim=-1)  # not a constant: no fold
            logp = torch.log_softmax(x, dim=-1)
        x16 = torch.from_numpy(r16(x.numpy()))
        assert np.array_equal(folded.double().numpy(), r16(HX.softmax(x16 * c, -1).numpy()))
        assert np.array_equal(divided.double().numpy(), r16(HX.softmax(x16 / (1 / c), -1).numpy()))
        assert torch.equal(stale, fresh)
        assert np.array_equal(plain_in.double().numpy(), r16(HX.softmax(x16, 0).numpy()))
        rounded = torch.from_numpy(r16((x16 * torch.from_numpy(r16(np.full(x.shape, c)))).numpy()))
        assert np.array_equal(by_tensor.double().numpy(), r16(HX.softmax(rounded, -1).numpy()))
        assert torch.equal(logp, torch.log_softmax(x16, -1).to(torch.float16).float())
        assert any(n.startswith("TS1140: aten._softmax") and "folded in" in n for n in notes)
        assert any(n.startswith("TS1140: aten._softmax") and "folded" not in n for n in notes)
        assert any(n.startswith("TS1141: aten._log_softmax") for n in notes)
    inf, nan = float("inf"), float("nan")
    for row in ([inf, 1.0, 2.0], [-inf, -inf], [nan, 1.0], [-inf, 0.0, 1.0], [1e4, 0.0], [0.0], [-1e300, 1e300]):
        v = torch.tensor(row, dtype=torch.float64)
        got, want = HX.softmax(v, 0), torch.softmax(v, 0)
        if torch.isfinite(want).all():  # the row factor moves a finite row by under 0.2%
            assert torch.allclose(got, want, rtol=2e-3, atol=0.0), row
        else:
            assert torch.equal(torch.isnan(got), torch.isnan(want)), row
    assert HX.softmax(torch.zeros(0, 3, dtype=torch.float64), 0).shape == (0, 3)
    assert HX.softmax(torch.zeros(3, 0, dtype=torch.float64), 1).shape == (3, 0)
    f = HX.softmax_factor(torch.tensor([0.0, -1.0, inf, nan, 5e-324, 1e300, 1.0, 2.0, 64.0], dtype=torch.float64))
    assert f[:4].tolist() == [1.0, 1.0, 1.0, 1.0] and bool((f[4:] > 0.998).all()) and bool((f[4:] < 1.0003).all())
    assert f[6].item() == f[7].item() == f[8].item() == 1.0 + HX.SOFTMAX_KNOTS[0]  # one binade apart


def test_fused_attention_equals_its_measured_pieces():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 12, 16), torch.randn(2, 4, 12, 16), torch.randn(2, 4, 12, 16)
    with torch.no_grad():
        notes = set()
        with simulate("sim:hexagon", notes):
            fused = F.scaled_dot_product_attention(q, k, v)
            pieces = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * 0.25, dim=-1), v)
            causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert torch.equal(fused, pieces)
        assert torch.isfinite(causal).all()
        assert any(n.startswith("TS1140: aten._scaled_dot_product") for n in notes)
        with simulate("sim:ieee-f16"):
            plain = F.scaled_dot_product_attention(q, k, v)
        assert not torch.equal(fused, plain)
        # the fused op carries PyTorch's random tag (for its dropout argument): without dropout it
        # must still be simulated (it used to pass through in float32, unrounded)
        assert torch.equal(plain, plain.to(torch.float16).float())
        assert torch.equal(fused, fused.to(torch.float16).float())


# ----------------------------------------------------------------------------- the battery, end to end


def test_mlp_and_encoder_taps_closer_to_the_device(dev, arrs):
    m = B.float_model()
    before = _sim(m.mlp, [arrs["x_mlp"]], "sim:ieee-f16")
    after = _sim(m.mlp, [arrs["x_mlp"]], "sim:hexagon")
    # measured ratios (sim:ieee-f16 error over sim:hexagon error): 10.9x, 7.8x
    for i, key, ratio in ((0, "s26_fc1_gelu", 8.0), (1, "s26_fc2_relu", 5.0)):
        assert rel_l2(before[i], dev[key]) > ratio * rel_l2(after[i], dev[key]), key
    # the encoder's GELU was never in the fit and runs on a 3d input (view, addmm, view): 1.84x
    enc_b = _sim(m.enc, [arrs["x_enc"]], "sim:ieee-f16")[3]
    enc_a = _sim(m.enc, [arrs["x_enc"]], "sim:hexagon")[3]
    assert rel_l2(enc_b, dev["s26_enc_out"]) > 1.5 * rel_l2(enc_a, dev["s26_enc_out"])


def test_convolutions_stay_bit_exact(dev, arrs):
    m = B.float_model()
    ieee = _sim(m.conv, [arrs["x_conv"]], "sim:ieee-f16")
    hexa = _sim(m.conv, [arrs["x_conv"]], "sim:hexagon")
    for a, b in zip(ieee, hexa):
        assert np.array_equal(a, b)
    assert np.mean(hexa[0][:, :2] == dev["s26_conv_stem_c01"]) == 1.0  # measured 100%
    assert np.mean(hexa[5] == dev["s26_conv_out"]) >= 0.8  # measured 8 of 10


# ----------------------------------------------------------------------------- fusion semantics


def test_fusion_only_after_a_linear_layer_and_never_stale():
    torch.manual_seed(0)
    lin = nn.Linear(16, 32)
    conv = nn.Conv1d(4, 4, 1)
    x = torch.randn(8, 16) * 2
    with torch.no_grad():
        wide = (r16(x.numpy()) @ r16(lin.weight.numpy()).T + r16(lin.bias.numpy()))
        notes = set()
        with simulate("sim:hexagon", notes):
            y = F.gelu(lin(x))
        assert np.array_equal(y.double().numpy(), r16(HX.gelu(torch.from_numpy(wide)).numpy()))
        assert any(n.startswith("TS1140: aten.gelu: the curve fitted") and "fused" in n for n in notes)
        with simulate("sim:hexagon"):
            h = lin(x)
            h.add_(1.0)  # an in place write: the kept accumulator is stale and must not be used
            y2 = F.gelu(h)
        with simulate("sim:hexagon"):
            y3 = F.gelu(lin(x) + 1.0)
        assert torch.equal(y2, y3)
        notes = set()
        with simulate("sim:hexagon", notes):
            F.gelu(conv(torch.randn(2, 4, 5)))
            F.gelu(lin(x), approximate="tanh")
        assert any("not a linear layer's output" in n for n in notes)
        assert any(n.startswith("TS1141: aten.gelu(approximate='tanh')") for n in notes)


def test_profile_rules_and_ideal():
    p = get_profile("sim:hexagon")
    assert p.storage == torch.float16 and p.acc == "wide"
    assert {"gelu_hexagon", "fuse_linear_gelu", "softmax_hexagon", "fuse_scale_softmax"} <= p.overrides
    assert not p.ideal().overrides  # the ideal is correct float16, the noise floor


def test_check_names_the_fitted_op_and_the_unmeasured_one():
    torch.manual_seed(0)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(32, 32)

        def forward(self, x):
            h = F.gelu(self.fc(x))
            return torch.softmax(h, dim=-1) + torch.log_softmax(h, dim=-1)

    rep = check(Block().eval(), torch.randn(4, 32), backends=["sim:hexagon"], drill_ops=False)
    r = rep.results[0]
    assert {"TS520", "TS1140", "TS1141"} <= set(r.codes), r.codes
    text = " ".join(r.notes)
    assert "aten.gelu" in text and "aten._softmax" in text and "TS1141: aten._log_softmax" in text
    assert r.status == "ok", (r.codes, r.notes)



def test_gelu_lean_is_the_devices(dev):
    """The device GELU's errors lean up (TS961's test on the real S26 tap); the profile predicts the
    same lean and correct float16 shows none, so TS961 on sim:hexagon is not a false alarm."""
    from truestar import bias as BI

    ref = torch.from_numpy(B.float_reference()["mlp.fc1_gelu"])
    floor = 5e-3 * BI.BIAS_FRACTION
    means = {}
    for name, out in (("device", torch.from_numpy(dev["s26_fc1_gelu"])),
                      ("sim:hexagon", torch.from_numpy(B.simulated("sim:hexagon")["mlp.fc1_gelu"])),
                      ("sim:ieee-f16", torch.from_numpy(B.simulated("sim:ieee-f16")["mlp.fc1_gelu"]))):
        d = BI.lean_test("fc1_gelu", out, ref, floor, 1.0).as_dict()
        means[name] = (d["biased"], next(x["mean"] for x in d["leans"] if x["direction"] == "up"))
    # measured: device +6.53e-4, sim:hexagon +6.59e-4, sim:ieee-f16 -5.9e-6 (not biased)
    assert means["device"][0] and means["sim:hexagon"][0] and not means["sim:ieee-f16"][0]
    assert abs(means["sim:hexagon"][1] - means["device"][1]) < 0.1 * means["device"][1]


def test_softmax_lean_is_the_devices(dev):
    """The device softmax's errors lean down (its rows sum to 0.9991; TS961's test on the real S26
    tap); the profile predicts the same lean and correct float16 shows none."""
    from truestar import bias as BI

    ref = torch.from_numpy(B.float_reference()["enc.softmax"])
    floor = 5e-3 * BI.BIAS_FRACTION
    means = {}
    for name, out in (("device", torch.from_numpy(dev["s26_softmax"])),
                      ("sim:hexagon", torch.from_numpy(B.simulated("sim:hexagon")["enc.softmax"])),
                      ("sim:ieee-f16", torch.from_numpy(B.simulated("sim:ieee-f16")["enc.softmax"]))):
        d = BI.lean_test("softmax", out, ref, floor, 1.0).as_dict()
        means[name] = (d["biased"], next(x["mean"] for x in d["leans"] if x["direction"] == "up"))
    # measured: device -4.13e-4, sim:hexagon -3.97e-4, sim:ieee-f16 +4.5e-6 (not biased)
    assert means["device"][0] and means["sim:hexagon"][0] and not means["sim:ieee-f16"][0]
    assert means["device"][1] < 0 and abs(means["sim:hexagon"][1] - means["device"][1]) < 0.1 * abs(means["device"][1])


def test_clean_models_stay_clean():
    """Without GELU or softmax nothing is flagged; with them the only finding is the device's own
    lean (GELU up, softmax down, both measured on the real taps above)."""
    torch.manual_seed(0)
    cnn = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 8, 3),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4))
    r = check(cnn.eval(), torch.randn(2, 3, 12, 12), backends=["sim:hexagon"], drill_ops=False).results[0]
    assert r.status == "ok", (r.codes, r.notes)
    enc = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, activation="relu", batch_first=True)
    mlp = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 4))
    for model, x in ((enc, torch.randn(2, 6, 32)), (mlp, torch.randn(16, 32))):
        r = check(model.eval(), x, backends=["sim:hexagon"], drill_ops=False).results[0]
        assert r.status in ("ok", "suspect") and set(r.codes) <= {"TS520", "TS1140", "TS961"}, r.codes
