"""Compile count and wall time smoke of the fusion pass's expression memo (not a benchmark: the
timing rows go to the locked pass). For resnet18 (inference and the AdamW training step) and, when
truestar.quant.qat is present, the first compiled call of an int8 and an fp8 QAT step, it records:

* builds: expression builds (Lowering._expr calls; before the memo, Lowering.expr calls);
* kernel_builds: kernel_for and kernel_for_group calls (fusion trials and final kernels);
* fusion_s: seconds inside Lowering.reject (the fusion search's verdicts);
* wall_s: compile_program (resnet18) or the first step (QAT), verification included for QAT.

Each record is written as JSON to $LOWERMEMO_OUT (default /tmp/lowermemo_smoke/<git sha>) so a
before and an after run can be compared. The asserts only check that the compile completes.
"""
import json
import os
import subprocess
import sys
import time

import pytest
import torch

from truestar.compiler import compile_program
from truestar.compiler import lower as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _out_dir():
    d = os.environ.get("LOWERMEMO_OUT")
    if d:
        return d
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=ROOT).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        sha = "unknown"
    return os.path.join("/tmp" if os.name != "nt" else os.environ.get("TEMP", "."), "lowermemo_smoke", sha)


class _Meter:
    def __init__(self, monkeypatch):
        self.builds = self.kernel_builds = 0
        self.fusion_s = 0.0
        name = "_expr" if hasattr(L.Lowering, "_expr") else "expr"
        orig = getattr(L.Lowering, name)

        def counted(lw, *a, **k):
            self.builds += 1
            return orig(lw, *a, **k)
        monkeypatch.setattr(L.Lowering, name, counted)
        for kname in ("kernel_for", "kernel_for_group"):
            korig = getattr(L.Lowering, kname)

            def kc(lw, *a, _o=korig, **k):
                self.kernel_builds += 1
                return _o(lw, *a, **k)
            monkeypatch.setattr(L.Lowering, kname, kc)
        rorig = L.Lowering.reject

        def rj(lw, *a, **k):
            t = time.perf_counter()
            try:
                return rorig(lw, *a, **k)
            finally:
                self.fusion_s += time.perf_counter() - t
        monkeypatch.setattr(L.Lowering, "reject", rj)

    def write(self, name, wall):
        rec = {"case": name, "builds": self.builds, "kernel_builds": self.kernel_builds,
               "fusion_s": round(self.fusion_s, 3), "wall_s": round(wall, 3)}
        d = _out_dir()
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{name}.json"), "w") as f:
            json.dump(rec, f)
        print("LOWERMEMO_SMOKE", json.dumps(rec))
        return rec


def _resnet18(train):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import bench_compile_cold as B
    if train:
        prog, _, _ = B.build("resnet18_train", 2)
        return prog
    from truestar import ir
    m, ins, _ = B.build("resnet18", 2)
    return ir.import_module(m.eval(), ins, name="resnet18")


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("train", [False, True], ids=["infer", "train"])
def test_resnet18_compile_smoke(monkeypatch, tmp_path, device, train):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "kcache"))
    prog = _resnet18(train)
    m = _Meter(monkeypatch)
    t = time.perf_counter()
    cp = compile_program(prog, device, "float32")
    rec = m.write(f"resnet18_{'train' if train else 'infer'}_{device}", time.perf_counter() - t)
    assert cp is not None and rec["kernel_builds"] > 0


@pytest.mark.timeout(3600)
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("spec", ["int8", "fp8_e4m3:channel"])
def test_qat_first_compiled_call_smoke(monkeypatch, tmp_path, spec):
    pytest.importorskip("truestar.quant.qat")
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path / "kcache"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_quant_qat as Q
    from truestar.compiler import CompiledExecutor
    m = _Meter(monkeypatch)
    t = time.perf_counter()
    _, _, hist, _ = Q._train(spec, dtype="f32", steps=1, executor=CompiledExecutor("cpu"))
    rec = m.write(f"qat_{spec.split(':')[0]}_cpu_first_call", time.perf_counter() - t)
    assert len(hist) == 1 and rec["kernel_builds"] > 0
