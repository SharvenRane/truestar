"""`truestar evidence`: the reproducibility evidence report (docs/EVIDENCE_REPORT.md).

Every bundle here comes from the IR reference runtime on a tiny model, so the module runs in a few
seconds on CPU. Altered bundles are written with the golden Writer, so they are valid bundles that
carry different bits; a damaged one keeps the old manifest and must be refused.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import zipfile

import numpy as np
import pytest
import torch

from truestar.cli import main
from truestar.codes import CODES
from truestar.conform import conform
from truestar.conform.golden import Writer
from truestar.evidence import EvidenceError, build, render_html, write
from truestar.evidence.demo import DemoClassifier, model_and_inputs
from truestar.export import export

DATE = "2026-12-05"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("evidence")
    m, x = model_and_inputs()
    art = str(d / "model.tstar")
    export(m, x, art)
    b1 = str(d / "pc.tsgold")
    conform(m, x, art, runtimes=["tstar:reference"], golden=b1, samples=3)
    b2 = str(d / "other.tsgold")
    shutil.copyfile(b1, b2)
    torch.manual_seed(99)
    m2 = DemoClassifier().eval()
    art2 = str(d / "other_model.tstar")
    export(m2, x, art2)
    b3 = str(d / "other_model.tsgold")
    conform(m2, x, art2, runtimes=["tstar:reference"], golden=b3, samples=3)
    return {"dir": d, "art": art, "b1": b1, "b2": b2, "b3": b3, "model": m, "x": x}


def _rewrite(src, dst, change, keep_hashes=False):
    """Copy a bundle, passing every .npy array through change(name, array)."""
    with zipfile.ZipFile(src) as z:
        man = json.loads(z.read("manifest.json"))
        blobs = {n: z.read(n) for n in z.namelist() if n != "manifest.json"}
    if keep_hashes:  # damaged: new bytes, old manifest
        with zipfile.ZipFile(dst, "w") as z:
            z.writestr("manifest.json", json.dumps(man))
            for n, b in blobs.items():
                if n.endswith(".npy"):
                    a = change(n, np.load(io.BytesIO(b)))
                    buf = io.BytesIO()
                    np.save(buf, a)
                    b = buf.getvalue()
                z.writestr(n, b)
        return dst
    w = Writer()
    for n, b in blobs.items():
        if n.endswith(".npy"):
            w.array(n, change(n, np.load(io.BytesIO(b))))
    for k in ("format", "format_version", "rule", "sha256"):
        man.pop(k, None)
    w.write(dst, man)
    return dst


def _nudge(target, amount=None):
    def change(name, a):
        if name != target:
            return a
        a = a.copy()
        if amount is None:  # one ulp on one element: different bits, same verdict
            a.flat[0] = np.nextafter(a.flat[0], np.float32(np.inf), dtype=a.dtype)
        else:
            a = a + np.asarray(amount, a.dtype)
        return a
    return change


def test_two_runs_same_bits_and_every_section(files):
    rep = build(files["art"], [files["b1"], files["b2"]], labels=["PC", "PC again"], date=DATE,
                signer="A. Signer", signer_title="Owner")
    assert rep.status == "ok" and len(rep.columns) == 2
    assert all(v.status == "ok" for c in rep.columns for v in c.verdicts)
    assert [r["same"] for r in rep.same_bits] == [True]
    assert {c for c, _ in rep.issues} == {"TS716"}  # one host: run to run, not cross chip
    html = render_html(rep)
    art_sha = rep.artifact["sha256"]
    for want in (art_sha, "Mistiq LLC", DATE, "A. Signer", "Owner",
                 "the versions of relevant software or firmware, and any requirements related to version updates",
                 "truestar conform replay pc.tsgold model.tstar --runtimes tstar:reference",
                 "Float64 bound per output", "Same bits across chips", "Evidence integrity",
                 "no cryptographic claim", rep.columns[0].env_hash):
        assert want in html, want
    for f in rep.inputs:  # integrity manifest lists every input file
        assert f"{f.sha256}  {f.name}" in html
    assert rep.inputs[1].sha256 == rep.inputs[2].sha256  # bundles are byte deterministic


def test_html_is_self_contained_and_deterministic(files):
    rep = build(files["art"], [files["b1"]], date=DATE)
    html = render_html(rep)
    assert html.startswith("<!DOCTYPE html>")
    assert "<script" not in html and "<link" not in html and "<img" not in html
    assert not re.search(r"""(src|href)\s*=|url\(|@import""", html)
    assert render_html(build(files["art"], [files["b1"]], date=DATE)) == html
    out = files["dir"] / "r.html"
    sha = write(rep, str(out))
    assert (files["dir"] / "r.html.sha256").read_text().split() == [sha, "r.html"]


def test_one_ulp_between_runs_is_bits_differ(files):
    b = _rewrite(files["b1"], str(files["dir"] / "ulp.tsgold"), _nudge("runtime/tstar:reference/s1_0.npy"))
    rep = build(files["art"], [files["b1"], b], labels=["A", "B"], date=DATE)
    assert rep.status == "finding"
    assert [r["same"] for r in rep.same_bits] == [False]
    assert "TS713" in {c for c, _ in rep.issues}
    assert all(v.status == "ok" for c in rep.columns for v in c.verdicts)  # still within float64 bound
    assert "bits differ" in render_html(rep)


def test_output_beyond_float64_bound_is_divergent(files):
    b = _rewrite(files["b1"], str(files["dir"] / "bad.tsgold"), _nudge("runtime/tstar:reference/s0_0.npy", 5.0))
    rep = build(files["art"], [b], date=DATE)
    v = rep.columns[0].verdicts[0]
    assert v.status == "divergent" and v.beyond > 0
    assert "TS714" in {c for c, _ in rep.issues} and rep.status == "finding"


def test_bundle_for_another_artifact_is_listed_not_used(files):
    rep = build(files["art"], [files["b1"], files["b3"]], date=DATE)
    assert "TS711" in {c for c, _ in rep.issues} and rep.status == "finding"
    assert [c.source for c in rep.columns] == ["pc.tsgold"]
    other = [f for f in rep.inputs if f.name == "other_model.tsgold"][0]
    assert not other.used and other.sha256 in render_html(rep)


def test_other_inputs_are_not_compared(files):
    b = _rewrite(files["b1"], str(files["dir"] / "inputs.tsgold"), _nudge("inputs/s0_0.npy", 1.0))
    rep = build(files["art"], [files["b1"], b], date=DATE)
    assert "TS712" in {c for c, _ in rep.issues}
    assert [c.comparable for c in rep.columns] == [True, False]
    assert [r["same"] for r in rep.same_bits] == [None]


def test_damaged_bundle_and_wrong_artifact_are_refused(files, tmp_path):
    bad = _rewrite(files["b1"], str(tmp_path / "damaged.tsgold"), _nudge("expected/s0_0.npy", 1.0), keep_hashes=True)
    with pytest.raises(EvidenceError) as e:
        build(files["art"], [bad], date=DATE)
    assert e.value.code == "TS632"
    junk = tmp_path / "model.onnx"
    junk.write_bytes(b"not a model")
    with pytest.raises(EvidenceError) as e:
        build(str(junk), [files["b1"]], date=DATE)
    assert e.value.code == "TS710"
    with pytest.raises(EvidenceError):
        build(files["art"], [files["b1"]], date="12/05/2026")
    with pytest.raises(EvidenceError):
        build(files["art"], [files["b1"]], labels=["a", "b"])


def test_recording_and_fingerprint_are_context_only(files, tmp_path):
    from truestar.recdiff.record import record

    rec = str(tmp_path / "model.tsrec")
    record(files["model"], files["x"], device="cpu").save(rec)
    fp = tmp_path / "fp.json"
    fp.write_text(json.dumps({"schema": "truestar.fingerprint/1", "rows": [],
                              "env": {"truestar": "0.1.0", "torch": "2.11.0", "gpu": "Test GPU", "cpu": "Test CPU",
                                      "driver": "1.2.3"}}))
    rep = build(files["art"], [files["b1"], rec, str(fp)], date=DATE)
    assert len(rep.columns) == 1 and rep.status == "ok"
    assert [s["kind"] for s in rep.supporting] == ["recording", "fingerprint"]
    names = {r["component"]: r["values"] for r in rep.versions}
    assert "1.2.3" in names["GPU driver (firmware)"].values()
    assert [f.kind for f in rep.inputs] == ["artifact", "conform bundle", "recording", "fingerprint"]


def test_cli_exit_codes(files, tmp_path, capsys):
    out = str(tmp_path / "e.html")
    assert main(["evidence", files["art"], files["b1"], files["b2"], "-o", out, "--date", DATE,
                 "--labels", "PC,PC2", "--json-out", str(tmp_path / "e.json")]) == 0
    assert os.path.isfile(out) and json.loads((tmp_path / "e.json").read_text())["status"] == "ok"
    assert main(["evidence", files["art"], files["b3"], "-o", out, "--date", DATE]) == 1
    assert main(["evidence", files["art"], str(tmp_path / "missing.tsgold"), "-o", out]) == 2
    capsys.readouterr()
    assert main(["evidence", files["art"], files["b1"], "-o", out, "--date", DATE, "--format", "agent"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["command"] == "evidence" and doc["evidence"]["artifact"]["sha256"] == doc["evidence"]["inputs"][0]["sha256"]


def test_rebuild_command_in_the_report_gives_the_same_bytes(files, monkeypatch):
    import shlex

    rep = build(files["art"], [files["b1"], files["b2"]], labels=["PC, run 1", "PC, run 2"], date=DATE,
                signer="A. Signer")
    cmd = [r for r in rep.rerun if r["label"] == "rebuild this report"][0]["command"]
    argv = shlex.split(cmd)
    assert argv[:2] == ["truestar", "evidence"] and argv[-2:] == ["-o", "evidence.html"]
    monkeypatch.chdir(files["dir"])
    assert main(argv[1:]) == 0
    assert (files["dir"] / "evidence.html").read_text(encoding="utf-8") == render_html(rep)


def test_codes_registered():
    for c in ("TS710", "TS711", "TS712", "TS713", "TS714", "TS715", "TS716"):
        assert c in CODES
