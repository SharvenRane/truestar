"""PR receipts (row 05-04): --receipt on check, certify, bits and export; `truestar receipt verify`
and `render`; the bits unchanged GitHub Action in actions/bits-unchanged. CPU only."""

import json
import os
import re

import pytest

from truestar import prreceipt
from truestar.cli import _build_parser, main

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

MODEL = '''import os
import torch


def get_model():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scale.txt")) as f:
        scale = float(f.read())
    with torch.no_grad():
        m[2].weight.mul_(scale)
    return m


def get_inputs():
    return torch.randn(3, 8, generator=torch.Generator().manual_seed(1))
'''


@pytest.fixture
def work(tmp_path, monkeypatch):
    (tmp_path / "model.py").write_text(MODEL)
    (tmp_path / "scale.txt").write_text("1.0")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _read(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def test_bits_receipts_relative_paths_and_byte_stable(work):
    model_abs = str(work / "model.py")
    assert main(["bits", "record", model_abs, "-o", "BITS.json", "--receipt", "r/rec.json"]) == 0
    rec = _read("r/rec.json")
    assert rec["format"] == "truestar.pr-receipt" and rec["command"] == "bits record"
    assert rec["argv"] == ["bits", "record", "model.py", "-o", "BITS.json"]       # made relative, --receipt gone
    assert rec["root"] == ".." and rec["portable"]
    assert rec["result"]["fingerprint"] == _read("BITS.json")["fingerprint"]
    assert [o["path"] for o in rec["outputs"]] == ["BITS.json"] and rec["outputs"][0]["sha256"]
    for i in (1, 2):
        assert main(["bits", "check", "BITS.json", "--receipt", f"r/chk{i}.json"]) == 0
    b1, b2 = (work / "r/chk1.json").read_bytes(), (work / "r/chk2.json").read_bytes()
    assert b1 == b2                                    # no time stamps: the same command, the same bytes
    text = b1.decode()
    assert str(work).replace("\\", "/") not in text.replace("\\\\", "/") and str(work) not in text
    chk = json.loads(text)
    assert chk["result"]["bits_status"] == "unchanged" and chk["verdict"] == {"status": "ok", "exit_code": 0}
    assert {i["path"] for i in chk["inputs"]} == {"BITS.json", "model.py"}
    assert chk["environment"]["device"] == "cpu" and chk["environment"]["kernelset"]["id"]
    assert prreceipt.load("r/chk1.json")["sha256"] == chk["sha256"]


def test_verify_reruns_same_then_names_the_changed_result(work, capsys):
    assert main(["bits", "record", "model.py", "-o", "BITS.json"]) == 0
    assert main(["bits", "check", "BITS.json", "--receipt", "r/chk.json"]) == 0
    res = prreceipt.verify("r/chk.json")
    assert res["status"] == "same" and res["exit_code"] == 0, (res, res.get("rerun_stderr"))
    # a file the model reads outside the command line: only the rerun can see it
    (work / "scale.txt").write_text("2.0")
    capsys.readouterr()
    assert main(["receipt", "verify", "r/chk.json", "--format", "agent"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["codes"] == ["TS2472"] and doc["receipt_status"] == "differs"
    assert "result.bits_status" in doc["result_changes"] and "result.current" in doc["result_changes"]


def test_a_changed_input_is_ts2473_and_not_rerun(work, monkeypatch, capsys):
    assert main(["bits", "record", "model.py", "-o", "BITS.json"]) == 0
    assert main(["bits", "check", "BITS.json", "--receipt", "chk.json"]) == 0
    assert prreceipt.verify("chk.json", rerun=False)["status"] == "checked"
    (work / "model.py").write_text(MODEL + "\n# edited\n")
    monkeypatch.setattr(prreceipt.subprocess, "run", lambda *a, **k: pytest.fail("reran"))
    capsys.readouterr()
    assert main(["receipt", "verify", "chk.json"]) == 1
    out = capsys.readouterr().out
    assert "INPUTS CHANGED [TS2473]" in out and "input model.py" in out


def test_the_rerun_runs_the_verifying_truestar(work, monkeypatch):
    import truestar

    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(truestar.__file__)))
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    env = prreceipt.rerun_env()
    assert env["PYTHONPATH"].split(os.pathsep) == [pkg_parent, "elsewhere"]
    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        raise prreceipt.subprocess.TimeoutExpired(cmd, 1)

    assert main(["bits", "record", "model.py", "-o", "BITS.json", "--receipt", "rec.json"]) == 0
    monkeypatch.setattr(prreceipt.subprocess, "run", fake_run)
    res = prreceipt.verify("rec.json")
    assert res["status"] == "differs" and "timed out" in res["rerun_stderr"]
    assert seen["env"]["PYTHONPATH"].split(os.pathsep)[0] == pkg_parent


def test_edited_or_foreign_receipts_exit_2(work, capsys):
    assert main(["bits", "record", "model.py", "-o", "BITS.json", "--receipt", "rec.json"]) == 0
    doc = _read("rec.json")
    doc["verdict"]["exit_code"] = 1
    (work / "edited.json").write_text(json.dumps(doc))
    with pytest.raises(prreceipt.ReceiptError, match="TS2471"):
        prreceipt.load("edited.json")
    capsys.readouterr()
    assert main(["receipt", "verify", "edited.json", "--format", "agent"]) == 2
    assert json.loads(capsys.readouterr().out)["codes"] == ["TS2471"]
    assert main(["receipt", "verify", "BITS.json"]) == 2           # not a receipt
    assert "TS2470" in capsys.readouterr().err
    (work / "junk.json").write_text("{")
    assert main(["receipt", "render", "junk.json"]) == 2


def test_certify_export_and_check_receipts(work):
    assert main(["certify", "model.py", "--runs", "2", "-o", "cert.json", "--receipt", "c.json"]) == 0
    c = _read("c.json")
    assert c["result"]["bit_equal"] is True and c["result"]["runs"] == 2 and len(c["result"]["digest"]) == 64
    assert main(["certify", "model.py", "--verify", "cert.json", "--receipt", "cv.json"]) == 0
    cv = _read("cv.json")
    assert cv["result"]["same_bits"] is True and {i["path"] for i in cv["inputs"]} == {"model.py", "cert.json"}
    assert main(["export", "model.py", "-o", "m.tstar", "--receipt", "e.json"]) == 0
    e = _read("e.json")
    assert len(e["result"]["program_hash"]) == 64 and e["result"]["verified"]
    assert [o["path"] for o in e["outputs"]] == ["m.tstar"]
    assert main(["check", "model.py", "--backends", "cpu", "--no-repro", "--receipt", "k.json"]) == 0
    k = _read("k.json")
    assert k["result"]["status"] == "ok" and k["result"]["backends"][0]["name"] == "cpu"
    assert prreceipt.headline(k).startswith("check OK")
    assert prreceipt.verify("e.json")["status"] == "same"      # the export's program hash reproduces


def test_render_markdown(work, capsys):
    assert main(["bits", "record", "model.py", "-o", "BITS.json", "--receipt", "rec.json"]) == 0
    assert main(["receipt", "render", "rec.json", "-o", "rec.md"]) == 0
    md = (work / "rec.md").read_text()
    assert md.startswith("### Truestar receipt: PASS")
    assert "`truestar bits record model.py -o BITS.json`" in md
    assert "| `model.py` |" in md and "truestar receipt verify rec.json" in md
    assert str(work) not in md


def test_note_is_a_no_op_without_receipt_and_strip():
    prreceipt.note({"x": 1})                         # nothing captured, nothing raised
    assert prreceipt.strip_receipt(["check", "m.py", "--receipt", "r.json", "--json=o.json"]) == \
        ["check", "m.py", "--json", "o.json"]
    p = _build_parser()
    for argv in (["check", "m.py", "--receipt", "r"], ["certify", "m.py", "--receipt", "r"],
                 ["bits", "record", "m.py", "--receipt", "r"], ["bits", "check", "B", "--receipt", "r"],
                 ["export", "m.py", "-o", "x", "--receipt", "r"]):
        assert p.parse_args(argv).receipt == "r"


def test_bits_unchanged_action_runs_real_flags():
    yaml = pytest.importorskip("yaml")
    path = os.path.join(ROOT, "actions", "bits-unchanged", "action.yml")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    doc = yaml.safe_load(text)
    assert doc["runs"]["using"] == "composite"
    for s in doc["runs"]["steps"]:
        assert "uses" in s or s.get("shell") == "bash"
        if "uses" in s:
            assert re.search(r"@[0-9a-f]{40}$", s["uses"]), s["uses"]       # pinned to a commit
    for name, inp in doc["inputs"].items():
        assert inp["description"]
    # the commands the action runs, with every optional flag, parse with this Truestar's CLI
    p = _build_parser()
    a = p.parse_args(["bits", "check", "BITS.json", "--receipt", "r.json", "--json", "o.json",
                      "--model", "m.py", "--ack", "A.txt", "--device", "cpu"])
    assert a.receipt == "r.json"
    assert p.parse_args(["receipt", "render", "r.json"]).receipt_cmd == "render"
    for flag in ("--receipt", "--json", "--model", "--ack", "--device", "receipt render", "GITHUB_STEP_SUMMARY"):
        assert flag in text
