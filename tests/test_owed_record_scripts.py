"""The owed GPU record scripts (roadmap 04-07, 04-14, 04-22, 04-48) keep their CPU behaviour and gain a
device choice. Fail before: bench_binned_sum.py and mxfp4_int8_rows.py had no --device (or --shapes,
--timing-only) and argparse exited 2; the first call tests had no way to put their ranks on GPUs.
After: the CPU runs give the same checks as before, and cuda is a valid choice."""

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))


def _run(args, tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    return subprocess.run([sys.executable] + args, cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=600)


def test_binned_sum_bench_takes_a_device_and_shapes(tmp_path):
    pytest.importorskip("numba")
    out = tmp_path / "b.json"
    r = _run(["scripts/bench_binned_sum.py", "--device", "cpu", "--shapes", "16x32", "--reps", "1",
              "--threads", "1", "--out", str(out)], tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(out.read_text())
    assert got["device"] == "cpu" and len(got["rows"]) == 3
    col = [row for row in got["rows"] if row["kernel"] == "wgrad column sum"][0]
    assert col["shape"] == [16, 32] and col["binned_same_bits_rows_permuted"] and col["binned_equals_definition"]


def test_int8_rows_timing_only_on_a_device(tmp_path):
    out = tmp_path / "m.json"
    r = _run(["scripts/mxfp4_int8_rows.py", "--device", "cpu", "--timing-only", "--reps", "1", "--threads", "1",
              "--out", str(out)], tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(out.read_text())
    assert got["rates"] == [] and got["device"] == "cpu"
    assert [t["kind"] for t in got["timing"]] == ["normal", "t2"]
    assert all(t["bits_differ"] == 0 and t["device"] == "cpu" for t in got["timing"])


def test_scatter_bench_offers_cuda():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import bench_scatter_owner as B

    assert all(V == 32768 for V, _, _ in B.CUDA_SHAPES) and callable(B.main_cuda)


@pytest.mark.parametrize("name", ["test_pipeline_first_call", "test_first_step_meeting"])
def test_first_call_tests_put_ranks_on_the_owed_device(name, monkeypatch):
    sys.path.insert(0, HERE)
    mod = __import__(name)
    monkeypatch.delenv("TRUESTAR_OWED_DEVICE", raising=False)
    assert mod._owed_device(1) == "cpu"
    monkeypatch.setenv("TRUESTAR_OWED_DEVICE", "cuda")
    assert mod._owed_device(1) == "cuda:1"
