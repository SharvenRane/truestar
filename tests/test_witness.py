"""truestar witness (docs/WITNESS.md): the published corpus, the verdicts, the one ulp tamper, OWED status,
records from several machines, and the GitHub workflow that runs it on Linux, Windows and macOS."""

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from truestar import codes
from truestar.witness import CORPUS_PATH, compare, load_corpus, run, tamper_probe, to_text, verify_record
from truestar.witness import corpus as W
from truestar.witness.run import first_difference, judge

ROOT = Path(__file__).resolve().parent.parent
KEY = "cpu:float32"
CODES = ["TS2520", "TS2521", "TS2522", "TS2523", "TS2524", "TS2525", "TS2526", "TS2527", "TS2528"]


def _cli(*args, env=None):
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), e.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-m", "truestar", "witness", *args], capture_output=True, text=True,
                          env=e, timeout=1800)


def _case(cid):
    return next(c for c in load_corpus()["cases"] if c["id"] == cid)


# ----------------------------------------------------------------------------- cheap: no compile


def test_codes_are_registered_with_fixes():
    for c in CODES:
        assert c in codes.CODES and codes.fix(c)


def test_corpus_is_shipped_and_matches_its_digest():
    doc = load_corpus()
    assert doc["schema"] == W.SCHEMA and len(doc["cases"]) == 20
    assert doc["digest"] == W.digest(doc["cases"])
    assert 'truestar.witness" = ["corpus.json"]' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for c in doc["cases"]:
        assert c["tier"] in ("exact", "bounded") and c["rules"] and KEY in c["expected"]
        assert c["measured_err"] <= c["bound"]
        assert all(r.startswith("SEM-") for r in c["rules"])


def test_every_corpus_rule_is_a_rule_of_the_semantics_page():
    text = (ROOT / "docs" / "SEMANTICS.md").read_text(encoding="utf-8")
    for c in load_corpus()["cases"]:
        for r in c["rules"]:
            assert f"**[{r}]**" in text, (c["id"], r)


def test_an_edited_corpus_is_refused(tmp_path):
    doc = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    h = doc["cases"][0]["expected"][KEY]["outputs"][0]["hex"]
    doc["cases"][0]["expected"][KEY]["outputs"][0]["hex"] = ("1" if h[0] != "1" else "2") + h[1:]
    p = tmp_path / "corpus.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="TS2526"):
        load_corpus(p)
    p.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="TS2526"):
        load_corpus(p)


def test_encode_decode_keeps_every_bit():
    x = W.f32_from_bits([0x7FC00123, 0x80000000, 0x00000001, 0xFF800000, 0x3F800001])
    for t in (x, x.to(torch.bfloat16), x.to(torch.float16), x.double(), torch.tensor([3, -1]),
              torch.tensor([True, False]), torch.empty(0, 3)):
        y = W.decode(W.encode(t))
        assert y.dtype == t.dtype and y.shape == t.shape and W.encode(y) == W.encode(t)
    assert W.decode(W.encode(x)).view(torch.int32)[0] == 0x7FC00123     # NaN payload kept


def test_inputs_come_from_integers_and_repeat():
    for _cid, _op, _tier, _rules, _bound, make in W.CASES_SPEC:
        a, b = make(), make()
        assert all(W.encode(p) == W.encode(q) for p, q in zip(a, b))
    assert [W.encode(t) for t in W._grid()] == _case("add/specials_grid")["inputs"]


def test_judge_table():
    assert judge("exact", "a", "a", True, 0.0, 1e-7, "a")["code"] == "TS2520"
    assert judge("exact", "a", "a", True, 0.0, 1e-7, "b")["code"] == "TS2521"
    assert judge("exact", "a", "b", True, 0.0, 1e-7, "a")["code"] == "TS2521"
    assert judge("exact", "a", "a", False, 0.0, 1e-7, "a")["code"] == "TS2522"
    assert judge("exact", "a", "a", True, 2e-7, 1e-7, "a")["code"] == "TS2522"
    assert judge("bounded", "a", "a", True, 0.0, 1e-7, "b")["code"] == "TS2527"
    owed = judge("exact", "a", "a", True, 0.0, 1e-7, None)
    assert owed["status"] == "owed" and owed["code"] == "TS2523"


def test_rel_err_counts_rounded_overflow_and_nan_as_equal():
    ref = torch.tensor([1e39, -1e39, math.nan, 1.0, 1.0 + 2.0 ** -30], dtype=torch.float64)
    got = torch.tensor([math.inf, -math.inf, math.nan, 1.0, 1.0], dtype=torch.float32)
    assert W.rel_err(got, ref) == 0.0
    assert W.rel_err(torch.tensor([1.5], dtype=torch.float32), torch.tensor([1.0], dtype=torch.float64)) == 0.5
    assert W.rel_err(torch.tensor([math.inf]), torch.tensor([1.0], dtype=torch.float64)) == math.inf
    assert W.rel_err(torch.tensor([3, 4]), torch.tensor([3, 5])) == math.inf


@pytest.mark.parametrize("cid", ["add/specials_grid", "matmul/k96", "softmax_last/rows", "exp/specials_and_values"])
def test_one_ulp_tamper_is_refused_although_the_bound_passes_it(cid):
    c = _case(cid)
    exp = c["expected"][KEY]
    outs = [W.decode(o) for o in exp["outputs"]]
    refs = [W.decode(r) for r in c["reference"]]
    t = tamper_probe(c, outs, refs, exp)
    assert t["refused"] is True and t["code"] == "TS2521", t
    assert t["bound_alone_passes"] is True        # a tolerance check alone would accept it
    d = t["difference"]
    assert d["output"] == t["output"] and d["index"] == t["index"] and d["count"] == 1 and d["ulps"] == 1
    flat = outs[t["output"]].flatten().abs()
    v = float(flat[t["index"]])
    if bool(((flat >= 1.0) & (flat < 2.0)).any()):
        assert 1.0 <= v < 2.0
    else:                                         # softmax: every value is below 1
        assert 0.0 < v < 1.0


def test_the_tamper_reports_a_broken_comparison():
    c = _case("add/specials_grid")
    exp = dict(c["expected"][KEY])
    outs = [W.decode(o) for o in exp["outputs"]]
    refs = [W.decode(r) for r in c["reference"]]
    flipped = outs[0].clone().flatten()
    i = next(j for j in range(flipped.numel() // 2, flipped.numel()) if 1.0 <= abs(float(flipped[j])) < 2.0)
    flipped.view(torch.int32)[i] ^= 1
    exp["sha256"] = W.sha256([flipped.view(outs[0].shape)])        # a comparison that would accept anything
    t = tamper_probe(c, outs, refs, exp)
    assert t["refused"] is False and t["code"] == "TS2524"


def test_first_difference_names_element_and_ulps():
    a = torch.tensor([1.0, 2.0, -3.0])
    b = a.clone()
    b.view(torch.int32)[2] += 2
    d = first_difference([a], [b])
    assert d["index"] == 2 and d["ulps"] == 2 and d["count"] == 1
    assert first_difference([a], [a.clone()]) is None
    z = first_difference([torch.tensor([0.0])], [torch.tensor([-0.0])])
    assert z["ulps"] == 0 and z["got_bits"] == "0x00000000" and z["want_bits"] == "0x80000000"


def _rec(**hashes):
    return {"schema": "truestar.witness/1", "environment": {"platform": "p"}, "device": "cpu", "verdict": "pass",
            "cases": [{"name": n, "part": "corpus", "tier": t, "sha256": h} for n, (t, h) in hashes.items()]}


def test_compare_flags_only_exact_disagreements():
    a = _rec(x=("exact", "1"), y=("bounded", "2"), z=("exact", "3"))
    b = _rec(x=("exact", "1"), y=("bounded", "9"), z=("exact", "3"))
    cmp = compare([a, b], ["linux", "windows"])
    assert cmp["code"] == "TS2520" and not cmp["disagree"]
    c = _rec(x=("exact", "7"), y=("bounded", "2"))
    cmp = compare([a, b, c], ["linux", "windows", "macos"])
    assert cmp["disagree"] == ["corpus:x"] and cmp["code"] == "TS2525"
    z = next(r for r in cmp["cases"] if r["name"] == "corpus:z")
    assert z["absent"] == ["macos"] and z["agree"]


def test_workflow_runs_witness_on_three_hosted_runners_and_compares():
    yaml = pytest.importorskip("yaml")
    path = ROOT / ".github" / "workflows" / "witness.yml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    on = doc.get("on", doc.get(True))          # PyYAML reads the key `on` as True
    assert "workflow_dispatch" in on and "pull_request" in on
    assert doc["permissions"] == {"contents": "read"}
    w = doc["jobs"]["witness"]
    assert set(w["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest", "macos-latest"}
    runs = "\n".join(s.get("run", "") for s in w["steps"])
    assert "truestar witness --record" in runs and "[cpu-kernels]" in runs and "TORCH_INDEX" in runs
    for job in doc["jobs"].values():
        for s in job["steps"]:
            if "uses" in s:
                ref = s["uses"].split("@", 1)[1]
                assert len(ref) == 40 and all(ch in "0123456789abcdef" for ch in ref), s["uses"]   # pinned
    cmp = doc["jobs"]["compare"]
    assert cmp["needs"] == "witness"
    assert "truestar witness --compare" in "\n".join(s.get("run", "") for s in cmp["steps"])


# ----------------------------------------------------------------------------- compiled runs (numba)


@pytest.fixture(scope="module")
def corpus_run():
    pytest.importorskip("numba")
    return run(selftest=False)


def test_every_corpus_case_gives_the_recorded_bits_here(corpus_run):
    """The cross machine check: the corpus was recorded on Windows x86_64; a run elsewhere must agree."""
    bad = [(c["name"], c["status"], c.get("detail"), c.get("difference")) for c in corpus_run["cases"]
           if c["status"] != "same"]
    assert not bad, bad
    assert corpus_run["verdict"] == "pass" and corpus_run["counts"]["same"] == 20 and not corpus_run["owed"]
    t = corpus_run["tamper"]
    assert t["refused"] is True and t["bound_alone_passes"] is True and t["difference"]["ulps"] == 1
    verify_record(corpus_run)
    text = to_text(corpus_run)
    assert "PASS" in text and "tamper" in text and "[TS2521] tamper" in text


def test_a_record_edit_breaks_its_seal(corpus_run):
    doc = copy.deepcopy(corpus_run)
    doc["cases"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="TS2528"):
        verify_record(doc)


def test_owed_when_nothing_is_recorded_for_the_device(tmp_path):
    pytest.importorskip("numba")
    doc = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    doc["cases"] = [c for c in doc["cases"] if c["id"] in ("relu/specials_and_values", "argmax_last/ties_nan")]
    for c in doc["cases"]:
        c["expected"] = {"cuda:float32": c["expected"][KEY]}      # recorded for another device only
    doc["digest"] = W.digest(doc["cases"])
    p = tmp_path / "owed.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    rec = run(corpus_path=p, selftest=False)
    assert rec["verdict"] == "pass" and rec["counts"]["owed"] == 2 and rec["counts"]["fail"] == 0
    assert [o["name"] for o in rec["owed"]] == ["relu/specials_and_values", "argmax_last/ties_nan", "tamper"]
    assert all(c["code"] == "TS2523" for c in rec["cases"]) and rec["tamper"]["refused"] is None
    assert "OWED" in to_text(rec)
    r = _cli("--corpus", str(p), "--no-selftest")
    assert r.returncode == 0, r.stderr
    assert "OWED" in r.stdout
    r = _cli("--corpus", str(p), "--no-selftest", "--strict")
    assert r.returncode == 1


def test_wrong_recorded_bits_fail_with_the_first_difference(tmp_path):
    pytest.importorskip("numba")
    doc = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    doc["cases"] = [c for c in doc["cases"] if c["id"] == "mul/specials_grid"]
    e = doc["cases"][0]["expected"][KEY]
    out = W.decode(e["outputs"][0]).flatten()
    j = next(i for i in range(out.numel()) if 1.0 <= abs(float(out[i])) < 2.0)
    out.view(torch.int32)[j] ^= 1
    e["outputs"][0] = W.encode(out.view(W.decode(e["outputs"][0]).shape))
    e["sha256"] = W.sha256([W.decode(e["outputs"][0])])
    doc["digest"] = W.digest(doc["cases"])
    p = tmp_path / "wrong.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    rec = run(corpus_path=p, selftest=False)
    c = rec["cases"][0]
    assert rec["verdict"] == "fail" and c["code"] == "TS2521"
    assert c["difference"]["index"] == j and c["difference"]["ulps"] == 1
    r = _cli("--corpus", str(p), "--no-selftest")
    assert r.returncode == 1 and "first difference" in r.stdout


def test_cli_list_record_and_compare(tmp_path, corpus_run):
    r = _cli("--list", "--format", "json")
    assert r.returncode == 0, r.stderr
    rows = json.loads(r.stdout)
    assert len(rows) == 20 and rows[0]["recorded"] == [KEY]
    a, b = tmp_path / "linux.json", tmp_path / "windows.json"
    a.write_text(json.dumps(corpus_run), encoding="utf-8")
    other = copy.deepcopy(corpus_run)
    other["environment"]["platform"] = "elsewhere"
    from truestar.changepack.pack import _sign
    other.pop("seal")
    other["seal"] = _sign(other, None)
    b.write_text(json.dumps(other), encoding="utf-8")
    r = _cli("--compare", str(a), str(b))
    assert r.returncode == 0 and "SAME BITS" in r.stdout, r.stdout + r.stderr
    other.pop("seal")
    other["cases"][3]["sha256"] = "f" * 64
    other["seal"] = _sign(other, None)
    b.write_text(json.dumps(other), encoding="utf-8")
    r = _cli("--compare", str(a), str(b), "--format", "json")
    assert r.returncode == 1 and json.loads(r.stdout)["code"] == "TS2525"
    other["cases"][3]["sha256"] = "e" * 64                       # edited after sealing
    b.write_text(json.dumps(other), encoding="utf-8")
    r = _cli("--compare", str(a), str(b))
    assert r.returncode == 2 and "TS2528" in r.stderr
