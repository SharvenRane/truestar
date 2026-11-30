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
    assert "PROBE FAILED" not in out and out.count("TUNE ") >= 3, out[-3000:]
    assert '"bitwise_all_schedules": false' not in out
    B.main(["--mode", "gate", "--smoke", "--only", "llama,square", "--json", str(tmp_path / "gate.json")])
    out = capsys.readouterr().out
    assert out.count("GATE ") >= 2, out[-3000:]

