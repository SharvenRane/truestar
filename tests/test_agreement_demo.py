"""Agreement versus correctness (examples/agreement, docs/AGREEMENT.md): a kernel bug that is wrong the
same way everywhere passes every agreement gate and is refused by the float64 check, with the op named."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest
import torch

import truestar

ROOT = os.path.join(os.path.dirname(__file__), "..")
_spec = importlib.util.spec_from_file_location("agreement_demo_script",
                                               os.path.join(ROOT, "examples", "agreement", "demo.py"))
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)

M = demo.load_model_module()
OP = "agreement_demo.tiled_linear.default"


def _outputs():
    model, x = M.get_model(), M.get_inputs()
    outs = {}
    n0 = torch.get_num_threads()
    try:
        for threads in sorted({1, n0}):
            torch.set_num_threads(threads)
            with torch.no_grad():
                outs[f"cpu/{threads}"] = model(x)
    finally:
        torch.set_num_threads(n0)
    if torch.cuda.is_available():
        with torch.no_grad():
            outs["cuda"] = model.to("cuda")(x.to("cuda")).cpu()
    return outs


def test_agreement_gates_pass_the_planted_bug():
    """Fail before (the reason the demo exists): equal hashes and allclose across runs say nothing about
    a bug that is wrong the same way on every run."""
    outs = _outputs()
    hashes = {k: demo.output_hash(v) for k, v in outs.items()}
    assert len(set(hashes.values())) == 1, hashes
    first = next(iter(outs.values()))
    assert all(torch.allclose(first, o) for o in outs.values())
    # and it is wrong: the float64 model is far away
    with torch.no_grad():
        ref = M.get_model().double()(M.get_inputs().double())
    assert (first.double() - ref).norm() / ref.norm() > 0.05


def test_check_refuses_and_names_module_and_op():
    rep = truestar.check(M.get_model(), M.get_inputs(), backends=["cpu"])
    res = rep.results[0]
    assert res.status == "divergent", rep.to_text()
    assert res.first_divergent.name == "fc2"
    assert res.first_divergent_op is not None and res.first_divergent_op.op == OP
    status = {l.name: l.status for l in res.layers}
    assert status["fc1"] == "ok" and status["fc2"] == "divergent"
    assert "TS010" in [i.code for i in res.issues]


def test_fixed_kernel_passes_and_changes_the_hash(monkeypatch):
    bad = demo.output_hash(M.get_model()(M.get_inputs()).detach())
    monkeypatch.setattr(M, "FIXED", True)
    good = demo.output_hash(M.get_model()(M.get_inputs()).detach())
    assert good != bad
    rep = truestar.check(M.get_model(), M.get_inputs(), backends=["cpu"])
    assert rep.results[0].status == "ok", rep.to_text()


def test_demo_script_writes_the_record(tmp_path):
    out = tmp_path / "r.json"
    assert demo.main(["--devices", "cpu", "--repeats", "3", "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["hashes_agree"] is True and rec["fixed"] is False
    assert [v["status"] for v in rec["check"]] == ["divergent"] and rec["check"][0]["op"] == OP
    assert all(r["forward_s"] > 0 for r in rec["runs"]) and rec["check_s"] > 0


def test_cli_check_exits_nonzero_on_the_model(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        p for p in (os.path.join(ROOT, "src"), os.environ.get("PYTHONPATH", "")) if p))
    r = subprocess.run([sys.executable, "-m", "truestar", "check", os.path.join(ROOT, "examples", "agreement",
                                                                             "model.py"), "--backends", "cpu"],
                       capture_output=True, text=True, env=env, timeout=900, cwd=str(tmp_path))
    assert r.returncode == 1, r.stdout + r.stderr
    assert "DIVERGENT" in r.stdout and OP in r.stdout and "fc2" in r.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA or ROCm device")
def test_gpu_hash_equals_cpu_hash_and_check_refuses_on_gpu():
    outs = _outputs()
    assert demo.output_hash(outs["cuda"]) == demo.output_hash(outs[f"cpu/{torch.get_num_threads()}"])
    rep = truestar.check(M.get_model(), M.get_inputs(), backends=["cpu", "cuda"])
    for res in rep.results:
        assert res.status == "divergent" and res.first_divergent_op.op == OP
