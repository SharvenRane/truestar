"""The window lemma per matrix instruction and the AMD route gate (kernel/tcwindow.py, tcprobe.py,
docs/TENSOR_CORE_MODELS.md section 7).

The CDNA3 FP16 and BF16 MFMA rule satisfies the lemma for the fp16 engine; RDNA3 (780M, gfx1103),
CDNA4 and unknown archs refuse with TS1334 naming the missing probe record; a model without a
record refuses with TS1335; a narrowed rule, a route outside the lemma or an unknown property
refuse with TS1336 or TS1337; simulated, stale or contradicting records refuse with TS1338. The
route stays on the int8 engine unless the owner switch is on AND every route instruction has a
confirming record; the switch is off and the registry empty, so nothing changes today.
"""

from dataclasses import replace

import pytest

from truestar import codes
from truestar.devsim import tensorcore as tc
from truestar.kernel import tcexact as X
from truestar.kernel import tcprobe as P
from truestar.kernel import tcwindow as W

CDNA3_FP16 = [n for n, i in W.INSTRUCTIONS["gfx942"].items() if i.fmt == "fp16"]
CDNA3_BF16 = [n for n, i in W.INSTRUCTIONS["gfx942"].items() if i.fmt == "bf16"]


def test_codes_are_in_the_table():
    for c in W.CODES:
        assert c in codes.CODES and codes.CODES[c][0] == codes.ERROR


def test_switch_off_and_no_records_today():
    assert W.ENABLE_MODELLED_AMD_WINDOW is False
    assert W.load_records() == []
    for arch in list(W.INSTRUCTIONS) + ["gfx90a", "gfx_unknown"]:
        assert W.route_engine(arch)[0] == "int8"
        assert not W.fp16_engine_allowed(arch)
        assert X.triton_source(hip=True, amd_arch=arch) == X.triton_source(hip=True)
    assert X.triton_source(hip=False, amd_arch="gfx942") == X.TRITON_SOURCE


@pytest.mark.parametrize("name", CDNA3_FP16 + CDNA3_BF16)
def test_cdna3_lemma_exact_for_the_fp16_engine(name):
    """Every CDNA3 FP16 and BF16 MFMA instruction keeps every integer of the fp16 engine's chains:
    products below 2**14 on a 2**-12 grid, c never on the products' grid, the product sum on 2**-9,
    the normalized sum on 2**-8, round to nearest even of integers below 2**24."""
    ins = W.INSTRUCTIONS["gfx942"][name]
    v = W.window_lemma("gfx942", name, W.portable_fp16_engine(ins.fmt))
    assert v.exact and v.code is None, v.reason
    names = {c.name: c.holds for c in v.conditions}
    assert names == {k: True for k in ("operands_representable", "accumulator_window", "shared_window_constant",
                                      "final_rounding_keeps_integers", "product_grid", "c_on_product_grid",
                                      "c_own_grid", "product_sum_on_c_grid", "normalized_grid",
                                      "no_product_overflow")}
    assert W.rule_unit(ins).group == min(ins.k, 8)


def test_rule_names_its_sources():
    ins = W.lookup("gfx942", "v_mfma_f32_16x16x16f16")      # LLVM's gfx90a spelling, canonicalized
    assert ins is not None and ins.gen == "cdna3"
    assert "2609.14845" in ins.source and "2511.10909" in ins.source
    assert W.lookup("gfx942", "v_mfma_f32_32x32x8bf16_1k").fmt == "bf16"


def test_model_without_record_refuses_ts1335_naming_the_record():
    for name in W.ROUTE_INSTRUCTIONS["gfx942"]:
        v = W.decide("gfx942", name, records=[])
        assert not v.exact and v.code == "TS1335"
        assert W.record_name("gfx942", name) in v.reason and v.record == W.record_name("gfx942", name)
        assert "int8" in v.reason


@pytest.mark.parametrize("arch,name", [("gfx1103", "v_wmma_f32_16x16x16_f16"),
                                       ("gfx1100", "v_wmma_f32_16x16x16_bf16"),
                                       ("gfx950", "v_mfma_f32_16x16x32_f16"),
                                       ("gfx950", "v_mfma_f32_16x16x16_f16"),
                                       ("gfx90a", "v_mfma_f32_16x16x16_f16"),
                                       ("gfx942", "v_mfma_f32_16x16x32_f16"),
                                       ("gfx_unknown", "v_wmma_f32_16x16x16_f16")])
def test_unmodelled_refuses_ts1334_naming_the_probe_record(arch, name):
    v = W.decide(arch, name, records=[])
    assert not v.exact and v.code == "TS1334"
    assert W.record_name(arch, name) in v.reason
    with pytest.raises(W.WindowRefusal) as e:
        v.raise_if_refused()
    assert e.value.code == "TS1334"


def test_rdna3_refuses_even_with_a_probe_record():
    """A record from the 780M documents the device; without a published model the lemma has nothing
    to stand on, so the route still refuses (TS1334) and stays on the int8 engine."""
    ins = W.lookup("gfx1103", "v_wmma_f32_16x16x16_f16")
    stand_in = P.model_device(W.lookup("gfx942", "v_mfma_f32_16x16x16_f16"))
    rec = P.run_probe(ins, stand_in, n_random=2000, simulated=False)
    assert rec["verdict"] == "no_model" and rec["random"]["equal"] is None
    assert W.decide("gfx1103", ins.name, records=[rec]).code == "TS1334"
    assert W.route_engine("gfx1103", records=[rec])[0] == "int8"


def test_narrowed_rule_refuses_ts1336(monkeypatch):
    base = tc.GENERATIONS["cdna3"]["fp16"]
    for change, cond in ((dict(frac_bits=22), "shared_window_constant"),
                         (dict(dot_frac_bits=20), "product_sum_on_c_grid"),
                         (dict(norm_frac_bits=20), "normalized_grid"),
                         (dict(final="rd"), "final_rounding_keeps_integers")):
        monkeypatch.setitem(tc.GENERATIONS["cdna3"], "fp16", replace(base, **change))
        v = W.window_lemma("gfx942", "v_mfma_f32_16x16x16_f16")
        assert v.code == "TS1336" and cond in v.reason, (change, v.reason)


def test_route_outside_the_lemma_refuses():
    ins = "v_mfma_f32_16x16x16_f16"
    zero_start = W.Route("zero start", "fp16", 127, 0, 2 ** 20)
    assert W.window_lemma("gfx942", ins, zero_start).code == "TS1337"     # the sign of a zero result
    too_big = W.Route("wide", "fp16", 127, 2 ** 23, 2 ** 25)
    assert W.window_lemma("gfx942", ins, too_big).code == "TS1336"
    wide_digits = W.Route("wide digits", "fp16", 4095, 2 ** 23, 2 ** 24)
    v = W.window_lemma("gfx942", ins, wide_digits)
    assert v.code == "TS1336" and "operands_representable" in v.reason
    assert W.window_lemma("gfx942", "v_mfma_f32_16x16x16_bf16", W.portable_fp16_engine("fp16")).code == "TS1336"


def _confirming(ins, monkeypatch):
    """A record as a device run would write it when the device follows the model; the model stands
    in for the device here, so the test marks it real by hand (only possible in a test)."""
    monkeypatch.setattr(P, "PROBE_MIN_RANDOM", 4000)
    rec = P.run_probe(ins, P.model_device(ins), observed=lambda: {ins.name: 1}, n_random=4000,
                      tile=32 if "32x32" in ins.name else 16)
    assert rec["verdict"] == "confirms" and not rec["simulated"]
    return rec


def test_record_gate_and_owner_switch(monkeypatch):
    """Fails before this change (no gate existed; the AMD route had no way to consider the fp16
    engine): with a confirming record for every route instruction the decision is exact, yet the
    route stays on int8 while the owner switch is off; with the switch on it takes the fp16 engine
    for every K block."""
    recs = [_confirming(W.lookup("gfx942", n), monkeypatch) for n in W.ROUTE_INSTRUCTIONS["gfx942"]]
    for n in W.ROUTE_INSTRUCTIONS["gfx942"]:
        v = W.decide("gfx942", n, records=recs)
        assert v.exact and "confirmed by probe record" in v.reason
    assert W.route_engine("gfx942", records=recs)[0] == "int8"
    monkeypatch.setattr(W, "load_records", lambda path=None: recs)
    assert W.fp16_engine_allowed("gfx942") is False
    monkeypatch.setattr(W, "ENABLE_MODELLED_AMD_WINDOW", True)
    assert W.route_engine("gfx942")[0] == "fp16" and W.fp16_engine_allowed("gfx942")
    src = X.triton_source(hip=True, amd_arch="gfx942")
    assert "return _tsx_xdot_e(a, b, TF32, False)" in src and src != X.triton_source(hip=True)
    # one route instruction without a record keeps the whole arch on int8
    monkeypatch.setattr(W, "load_records", lambda path=None: recs[:1])
    assert W.route_engine("gfx942")[0] == "int8"
    # RDNA3 stays on int8 with the switch on
    assert W.route_engine("gfx1103")[0] == "int8"
    assert X.triton_source(hip=True, amd_arch="gfx1103") == X.triton_source(hip=True)


def test_bad_records_refuse_ts1338(monkeypatch):
    ins = W.lookup("gfx942", "v_mfma_f32_16x16x16_f16")
    good = _confirming(ins, monkeypatch)
    sim = P.run_probe(ins, P.model_device(ins), n_random=4000, simulated=True)
    tampered = dict(good, random={"n": good["random"]["n"], "equal": good["random"]["n"], "first_mismatch": None,
                                  "extra": 1})
    stale = dict(good, rule_digest="0" * 64)
    stale["digest"] = P.digest(stale)
    unseen = dict(good, observed_instructions={"v_mfma_f32_32x32x8_f16": 3})
    unseen["digest"] = P.digest(unseen)
    for rec, why in ((sim, "simulated"), (tampered, "digest"), (stale, "rule digest"), (unseen, "not seen")):
        v = W.decide("gfx942", ins.name, records=[rec])
        assert v.code == "TS1338" and why in v.reason, (why, v.reason)


def test_probe_contradicts_a_device_that_differs(monkeypatch):
    """A device that truncates its final sum (an NVIDIA style unit) is caught by the feature vectors
    and the random ensemble, and its record is refused."""
    monkeypatch.setattr(P, "PROBE_MIN_RANDOM", 4000)
    ins = W.lookup("gfx942", "v_mfma_f32_16x16x16_f16")
    other = replace(W.rule_unit(ins), final="rz")
    dev = lambda a, b, c: tc.unit_matmul(a, b, c, other, "fp16")  # noqa: E731
    rec = P.run_probe(ins, dev, observed=lambda: {ins.name: 1}, n_random=4000)
    assert rec["verdict"] == "contradicts"
    assert not next(f for f in rec["features"] if f["name"] == "final_round_to_nearest")["match"]
    assert rec["random"]["equal"] < rec["random"]["n"] and rec["random"]["first_mismatch"]
    assert W.decide("gfx942", ins.name, records=[rec]).code == "TS1338"


def test_probe_measures_the_published_parameters():
    ins = W.lookup("gfx942", "v_mfma_f32_16x16x16_f16")
    rec = P.run_probe(ins, P.model_device(ins), n_random=3000, simulated=True)
    assert rec["product_window_from_sweep"] == 24
    assert rec["sweep"]["effective_fraction_bits"] == 23     # round to nearest float32: every bit used
    assert rec["digit_chains"]["n"] == rec["digit_chains"]["exact"] > 0
    unknown = [f for f in rec["features"] if not f["compare"]]
    assert unknown and all(f["match"] is None for f in unknown)
    assert P.digest(rec) == rec["digest"]


def test_truncation_sweep_sees_a_narrow_accumulator():
    """The sweep reads the effective fraction width: outputs with their lowest 10 bits always clear
    give 13, as on a unit with an e8m13 accumulator."""
    import numpy as np
    rs = np.random.RandomState(1)
    d = np.float32(rs.standard_normal(4096))
    d = (d.view(np.uint32) & np.uint32(0xFFFFFC00)).view(np.float32)
    s = P.sweep(d.astype(np.float64))
    assert s["never_set_low_bits"] == 10 and s["effective_fraction_bits"] == 13


def test_script_selftest_and_lemma(tmp_path):
    import json
    import subprocess
    import sys
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    out = tmp_path / "self.json"
    r = subprocess.run([sys.executable, str(root / "scripts" / "tc_probe_amd.py"), "selftest", "--out", str(out),
                        "--n", "2000"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(out.read_text())["simulated"] is True
    r = subprocess.run([sys.executable, str(root / "scripts" / "tc_probe_amd.py"), "lemma"],
                       capture_output=True, text=True, timeout=600)
    rows = json.loads(r.stdout)
    by = {(x["arch"], x["instruction"]): x for x in rows}
    assert by[("gfx942", "v_mfma_f32_16x16x16_f16")]["verdict"] == "exact"
    assert by[("gfx1103", "v_wmma_f32_16x16x16_f16")]["code"] == "TS1334"
