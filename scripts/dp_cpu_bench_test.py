"""Driver for the CPU gloo throughput rows of docs/history/PARALLEL_LOG.md, run on the OVH box through ovh_test.sh
(pytest is the only way to run there):

    REPO=<worktree> bash tools/ovh_test.sh <branch> scripts/dp_cpu_bench_test.py -s -n 0 -k mlp

Not collected by the test suite (testpaths = tests). Each test is one world of native_dp_bench.py
with --device cpu and prints one compact line per arm (the tail of the run is all ovh_test.sh shows).
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_dp_bench as B  # noqa: E402

MLP = ["--model", "mlp", "--dim", "1024", "--batch", "512", "--reps", "20", "--check-steps", "2"]
GPT = ["--model", "gpt", "--dim", "256", "--depth", "4", "--heads", "4", "--vocab", "4096", "--ctx", "128",
       "--batch", "16", "--reps", "10", "--check-steps", "1"]


def _run(tmp_path, args, world, threads):
    res = B.main(["--device", "cpu", "--threads", str(threads), "--worlds", str(world),
                  "--out", str(tmp_path / "o.json")] + args)
    w = res[f"w{world}"]
    for k, v in w.items():
        if isinstance(v, dict):
            print("ROW", json.dumps({"world": world, "threads": threads, "arm": k, "ms": v.get("ms"),
                                     "p10": v.get("p10_ms"), "p90": v.get("p90_ms"), "n": v.get("n"),
                                     "tok_s": v.get("tokens_per_s"),
                                     "err": [e[:160] for e in v.get("errors", [])]}))
    print("ROW", json.dumps({"world": world, "bitwise": w.get("bitwise_vs_one_gpu_accumulate"),
                             "max_abs_diff": w.get("max_abs_diff"), "wall_s": w.get("wall_s"),
                             "error": w.get("error")}))
    return w


@pytest.mark.parametrize("world", [1, 2, 4])
def test_mlp(tmp_path, world):
    w = _run(tmp_path, MLP, world, 2)
    assert "error" not in w, w


@pytest.mark.parametrize("world", [1, 2])
def test_gpt(tmp_path, world):
    w = _run(tmp_path, GPT, world, 2)
    assert "error" not in w, w
