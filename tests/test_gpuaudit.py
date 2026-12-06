"""GPU health audit (docs/GPU_AUDIT.md): a silent bit flip on one device is named, by repeat, by
peers and by a golden run; healthy devices pass; the CPU twin gives the GPU's bits."""

import copy

import pytest
import torch

from truestar.gpuaudit import combine, run_device
from truestar.gpuaudit.__main__ import main as cli

CASES = ["pointwise_float32", "softmax_float32", "row_sum_16384_float32"]


@pytest.fixture(scope="module")
def healthy():
    return run_device("cpu", CASES, repeats=2, label="node0")


def _as(run, label):
    r = copy.deepcopy(run)
    r["device"] = label
    return r


def test_healthy_device_repeats_and_is_near_float64(healthy):
    for name, c in healthy["cases"].items():
        assert "error" not in c, c
        assert c["repeatable"]
        assert c["err64"] < c["bar"] / 10


def test_fleet_names_the_flipped_device(healthy):
    """Fail before: the flipped run is finite, close to float64 and looks fine alone (its first
    repeat is clean). Pass after: the repeat check and the peer vote both name it."""
    bad = run_device("cpu", CASES, repeats=2, fault={"case": "softmax_float32", "repeat": 1}, label="node3")
    c = bad["cases"]["softmax_float32"]
    assert c["err64"] < c["bar"]
    v = combine([_as(healthy, "node1"), _as(healthy, "node2"), bad])
    assert set(v["faulty"]) == {"node3"}
    kinds = {f.kind for f in v["faulty"]["node3"]}
    assert kinds == {"repeat"}
    # a corruption that repeats (a stuck bit) is caught by the peers
    bad2 = _as(healthy, "node4")
    bad2["cases"]["row_sum_16384_float32"]["shas"] = ["f" * 64] * 2
    v = combine([_as(healthy, "node1"), _as(healthy, "node2"), bad2])
    assert set(v["faulty"]) == {"node4"} and v["faulty"]["node4"][0].kind == "peers"
    # and by a golden file when there are no peers
    v = combine([bad2], golden=healthy)
    assert set(v["faulty"]) == {"node4"} and v["faulty"]["node4"][0].kind == "golden"


def test_float64_bar_catches_a_lone_wrong_device(healthy):
    wrong = _as(healthy, "solo")
    wrong["cases"]["softmax_float32"]["err64"] = 1e-3  # 10x the bar: a wrong answer, repeated
    v = combine([wrong])
    assert v["faulty"]["solo"][0].kind == "float64"
    assert combine([_as(healthy, "solo")])["healthy"] == ["solo"]


def test_cli(tmp_path, healthy):
    import json
    for i in range(3):
        (tmp_path / f"n{i}.json").write_text(json.dumps(_as(healthy, f"n{i}")))
    assert cli(["combine"] + [str(tmp_path / f"n{i}.json") for i in range(3)]) == 0
    rc = cli(["run", "--device", "cpu", "--cases", "pointwise_float32", "--fault", "pointwise_float32:0",
              "--out", str(tmp_path / "bad.json"), "--label", "n9"])
    assert rc == 1  # the run itself reports the case that did not repeat
    assert cli(["combine", str(tmp_path / "bad.json"), "--golden", str(tmp_path / "n0.json")]) == 1


_PRE_SM80 = torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0)
pre_sm80 = pytest.mark.skipif(_PRE_SM80, reason="same bits mode needs portable tensor cores (sm_80 or newer); "
                                                "older GPUs are refused with TS1331 (tests/test_t4_refusals.py)")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pre_sm80
def test_gpu_bits_equal_cpu_twin(healthy):
    """Same bits mode: the GPU's answer equals the CPU backend's bit for bit, so one golden run
    serves every device."""
    g = run_device("cuda:0", CASES, repeats=3, label="gpu")
    v = combine([g], golden=healthy)
    assert v["healthy"] == ["gpu"], v["findings"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pre_sm80
def test_gpu_default_cases_repeat_and_digest():
    """Every default case runs, repeats bit for bit and stays under its float64 bar on this GPU.
    Prints one digest line so two GPUs' logs can be compared (same bits mode: equal on any model)."""
    g = run_device("cuda:0", repeats=3, label="gpu")
    bad = {n: c for n, c in g["cases"].items() if "error" in c or not c["repeatable"] or c["err64"] > c["bar"]}
    assert not bad, bad
    print("GPUAUDIT_DIGEST " + g["gpu"].replace(" ", "_") + " "
          + " ".join(f"{n}={c['shas'][0][:10]}" for n, c in sorted(g["cases"].items())))



def test_no_majority_is_not_healthy(healthy):
    """before, splits without a strict majority declared every device healthy."""
    def variant(label, sha):
        r = _as(healthy, label)
        r["cases"]["softmax_float32"]["shas"] = [sha] * 2
        return r
    for runs in ([variant("a", "1" * 64), variant("b", "2" * 64), variant("c", "3" * 64)],
                 [variant("a", "1" * 64), variant("b", "2" * 64)],
                 [variant("a", "1" * 64), variant("b", "1" * 64), variant("c", "2" * 64), variant("d", "2" * 64)]):
        v = combine(runs)
        assert v["healthy"] == [] and all(f.kind == "disagree" for fs in v["faulty"].values() for f in fs)


def test_nan_device_is_faulty():
    """before, an all NaN output measured err64 0.0 (max(0.0, nan)) and passed."""
    nan = run_device("cpu", ["softmax_float32"], repeats=2, label="nan",
                     fault={"case": "softmax_float32", "repeat": -1})
    c = nan["cases"]["softmax_float32"]
    c["err64"], c["nonfinite"] = float("nan"), 128000
    v = combine([nan])
    assert v["faulty"]["nan"][0].kind == "float64"


def test_nan_output_counted_by_run_device(monkeypatch):
    from truestar.gpuaudit import audit as A
    real = A.run_device

    import truestar.kernel as K
    orig = K.compile

    def nan_compile(*a, **k):
        fn = orig(*a, **k)

        def g(**xs):
            y = fn(**xs)
            return {n: torch.full_like(t, float("nan")) for n, t in y.items()} if isinstance(y, dict) \
                else torch.full_like(y, float("nan"))
        return g
    monkeypatch.setattr(K, "compile", nan_compile)
    r = real("cpu", ["softmax_float32"], repeats=2, label="nan")
    c = r["cases"]["softmax_float32"]
    assert c["nonfinite"] > 0
    assert set(combine([r])["faulty"]) == {"nan"}


def test_golden_from_other_inputs_or_versions(healthy):
    g = copy.deepcopy(healthy)
    g["cases"]["softmax_float32"]["inputs"] = "0" * 64
    v = combine([_as(healthy, "x")], golden=g)
    assert any("other inputs" in f.detail for f in v["findings"])
    g = copy.deepcopy(healthy)
    g["truestar"] = "0.0.0"
    v = combine([_as(healthy, "x")], golden=g)
    assert v["healthy"] == ["x"] and any(f.kind == "version" for f in v["warnings"])


def test_duplicate_labels_refused(healthy):
    with pytest.raises(ValueError, match="twice"):
        combine([_as(healthy, "a"), _as(healthy, "a")])



def test_cpu_golden_does_not_fail_a_matching_gpu_run(healthy):
    """Round 2 review finding (probe ga_probe2): a golden from a CPU only install (triton None) marked a GPU
    run with identical bits FAULTY. Goldens are keyed by device class; versions are warnings."""
    gpu = _as(healthy, "gpu0")
    gpu["backend"], gpu["triton"] = "cuda", "3.7.1"
    v = combine([gpu], golden=healthy)
    assert v["healthy"] == ["gpu0"] and not v["faulty"]


def test_run_exit_code_counts_nan_and_bar(tmp_path, monkeypatch):
    """before, an all NaN device's run exited 0."""
    import truestar.kernel as K
    orig = K.compile

    def nan_compile(*a, **k):
        fn = orig(*a, **k)
        return lambda **xs: (lambda y: {n: torch.full_like(t, float("nan")) for n, t in y.items()}
                             if isinstance(y, dict) else torch.full_like(y, float("nan")))(fn(**xs))
    monkeypatch.setattr(K, "compile", nan_compile)
    assert cli(["run", "--device", "cpu", "--cases", "softmax_float32", "--out", str(tmp_path / "n.json")]) == 1


def test_duplicate_label_cli_exit_2(tmp_path, healthy):
    """before, a duplicate --label was a traceback (exit 1)."""
    import json
    for i in range(2):
        (tmp_path / f"d{i}.json").write_text(json.dumps(_as(healthy, "same")))
    assert cli(["combine", str(tmp_path / "d0.json"), str(tmp_path / "d1.json")]) == 2
