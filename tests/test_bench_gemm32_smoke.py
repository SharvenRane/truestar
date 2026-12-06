"""Smoke run of scripts/bench_gemm32.py (EFFICIENCY_RULES rule 30: before a long locked job): the
shape probe of the MLP and small Llama rows, the compile phase, one shape per layout pair in tune
mode with three schedules, and the gate path with two rounds. Times nothing that counts; it proves
the setup path cannot crash under the lock. Skipped without CUDA."""
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))


def test_bench_gemm32_setup_path(tmp_path, capsys):
    import bench_gemm32 as B
    B.main(["--mode", "tune", "--smoke", "--json", str(tmp_path / "tune.json")])
    out = capsys.readouterr().out
    assert "PROBE FAILED" not in out, out[-3000:]
    # one TUNE row per (A layout, B layout) pair the run has: the probed library calls plus the
    # square rows (A untransposed, B kn and nk). The pair count follows the probe, never a fixed
    # number: since the weight gradient products left the library slot (fused with the update),
    # no probed call has a transposed A and the smoke has 2 pairs, not 3.
    import json
    probed = json.loads(next(ln for ln in out.splitlines() if ln.startswith("PROBE "))[len("PROBE "):])
    pairs = {(s[4], s[5]) for s in probed} | {(False, "kn"), (False, "nk")}
    tuned = [json.loads(ln[len("TUNE "):]) for ln in out.splitlines() if ln.startswith("TUNE ")]
    assert sorted((r["a_t"], r["b_layout"]) for r in tuned) == sorted(pairs), out[-3000:]
    assert all(r["n_schedules"] >= 1 for r in tuned), out[-3000:]
    assert '"bitwise_all_schedules": false' not in out
    B.main(["--mode", "gate", "--smoke", "--only", "llama,square", "--json", str(tmp_path / "gate.json")])
    out = capsys.readouterr().out
    assert out.count("GATE ") >= 2, out[-3000:]

