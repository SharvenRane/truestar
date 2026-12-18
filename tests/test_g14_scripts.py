"""CPU checks of the G14 day scripts (local_agents queue of wave 07): the parts that run without a GPU.

The GPU legs themselves run on the G14 (Radeon 780M and RTX 5060) through tools/g14_pair_run.sh and
tools/g14_amd_run.sh; here: the 04-30 loop end to end on the CPU (both sides this Python, policy mode), the
06-08 probe's self test, the 05-27 trajectory and 04-21 digest comparisons, the 06-07 routing of the two
G0 kernels, and the 04-20 fault drill wrapper.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name):
    path = os.path.join(ROOT, "scripts", name + ".py")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rlpair_loop_scores_every_rollout_on_the_other_side(tmp_path, monkeypatch):
    L = _script("rlpair_g14_loop")
    monkeypatch.setenv("PYTHONPATH", os.path.join(ROOT, "src"))
    out = str(tmp_path / "loop")
    rc = L.main(["--out", out, "--modes", "policy", "--dtypes", "float32", "--amd-python", sys.executable,
                 "--nv-python", sys.executable, "--device", "cpu", "--steps", "3", "--rows", "2"])
    with open(os.path.join(out, "rlpair_summary.json")) as f:
        s = json.load(f)
    assert rc == 1 and s["same_bits_ok"] is False          # no same_bits arm ran: the gate cannot pass
    assert [r["direction"] for r in s["rows"]] == ["amd->nv", "nv->amd"]
    for r in s["rows"]:
        assert r["exit_code"] == 0 and r["kl_max"] == 0.0 and r["tokens"], r


def test_rlpair_loop_needs_both_pythons(tmp_path, monkeypatch):
    L = _script("rlpair_g14_loop")
    monkeypatch.delenv("TS_AMD_PY", raising=False)
    monkeypatch.delenv("TS_NV_PY", raising=False)
    assert L.main(["--out", str(tmp_path), "--amd-python", "", "--nv-python", sys.executable]) == 2


def test_int8_probe_selftest_is_exact_and_sees_the_int32_wrap(tmp_path):
    W = _script("wmma_int8_probe")
    out = str(tmp_path / "p.json")
    assert W.main(["selftest", "--out", out, "--tiles", "4", "--k", "16,64"]) == 0
    with open(out) as f:
        d = json.load(f)
    assert d["exact"] and d["overflow"] == ["wrap"]
    over = [r for r in d["rows"] if r["set"] == "overflow"]
    assert all(r["overflowing"] > 0 for r in over)
    # a device that saturates is told apart from one that wraps
    rng = np.random.default_rng(0)
    rows = W.probe(lambda a, b, c: np.clip(W.exact(a, b, c), -2 ** 31, 2 ** 31 - 1), lambda: {"x": 1}, rng, 2, 16, [16])
    assert {r["behaviour"] for r in rows if r["set"] == "overflow"} == {"saturate"}


def test_trajectory_words_and_compare():
    T = _script("trajectory_xvendor")
    assert np.array_equal(T._words("a", 9), T._words("a", 9)) and not np.array_equal(T._words("a", 9), T._words("b", 9))
    rec = {"dtype": "bfloat16", "same_bits": True, "preset": "small", "seq": 8, "rows": 2, "seed": 0, "steps": 4,
           "segment": 2, "start_hash": "s", "segments": [{"step": 2, "hash": "h2"}, {"step": 4, "hash": "h4"}],
           "loss_bits": ["01", "02", "03", "04"]}
    assert T.compare(rec, dict(rec))["equal"]
    other = dict(rec, segments=[{"step": 2, "hash": "h2"}, {"step": 4, "hash": "x"}], loss_bits=["01", "02", "03", "05"])
    r = T.compare(rec, other)
    assert not r["equal"] and r["first_unequal_segment"] == 4 and r["first_unequal_loss_step"] == 3
    assert T.compare(rec, dict(rec, rows=3))["setup_differs"] == {"rows": (2, 3)}


def test_trajectory_init_is_portable():
    import torch
    T = _script("trajectory_xvendor")

    def mk():
        return T.portable_init(torch.nn.ModuleDict({"lin": torch.nn.Linear(4, 3), "norm": torch.nn.LayerNorm(3)}), 0)
    sd1, sd2 = mk().state_dict(), mk().state_dict()
    assert T.state_hash(sd1) == T.state_hash(sd2)
    assert torch.all(sd1["norm.weight"] == 1.0)
    w = sd1["lin.weight"].double() * 2 ** 16
    assert torch.equal(w, w.round()) and sd1["lin.weight"].abs().max() <= 2 ** -5


def test_medpath_compare_gates_on_same_bits():
    M = _script("medpath_xvendor_digest")
    d = {"model": "m", "all": "a"}
    A = {"device": "nv", "engines": {"same_bits": {"digests": d, "repeats_over_batches_and_orders": True},
                                     "default": {"digests": d, "repeats_over_batches_and_orders": True}}}
    B = {"device": "amd", "engines": {"same_bits": {"digests": d, "repeats_over_batches_and_orders": True},
                                      "default": {"digests": {"model": "x", "all": "y"},
                                                  "repeats_over_batches_and_orders": True}}}
    r = M.compare(A, B)
    assert r["pass"] and r["engines"]["default"]["differing_stages"] == ["all", "model"]
    B["engines"]["same_bits"] = {"error": "TS1330"}
    assert not M.compare(A, B)["pass"]


def test_g0_speed_routes_both_kernels():
    from truestar.lumen import ptx
    S = _script("amd_g0_speed")
    ents = S.entries(["1024x768", "512x4096"], ptx.thread_fold())
    assert sorted({e[0] for e in ents}) == ["ln_dmean", "ln_stats"] and len(ents) == 4
    for name, M, N, bld, sched in ents:
        P = bld()
        assert len(P.kernel.outputs) == (2 if name == "ln_stats" else 1)
        assert sched.BR > 0 and sched.W > 0


def test_fault_drill_flips_the_armed_gemm_output():
    import torch
    C = _script("checksums_94m")
    calls = []

    class FakeCS:
        def check_call(self, k, inputs, outs, *a, **kw):
            calls.append(outs["y"].clone())

        def biased_gemm_form(self, k):
            return None

    class Form:
        out = "y"

    class FakeProj:
        def gemm_form(self, k):
            return Form() if k.name == "mm" else None

    class Kn:
        def __init__(self, n):
            self.name = n

    cs = FakeCS()
    d = C.Drill(cs, FakeProj())
    d.gen = torch.Generator().manual_seed(0)
    d.arm, d.bit = 1, 30
    for name in ("mm", "other", "mm"):
        d(Kn(name), {}, {"y": torch.ones(4)})
    assert d.count == 2 and d.hit["kernel"] == "mm"
    assert torch.equal(calls[0], torch.ones(4)) and torch.equal(calls[1], torch.ones(4))   # "other" untouched
    assert (calls[2] != 1.0).sum() == 1                                                    # one element flipped
