"""The decode and convolution rows of scripts/bench_linattn_decode_model.py as an opt in test, so a
GPU box that runs only pytest (the G14 queue, tools/g14_test.sh) can time them. PROVISIONAL numbers:
gate rows come from the desktop GPU at night with the clock locked.

    G14_ENV="TRUESTAR_HYB_BENCH=--conv-only --rounds 20" bash tools/g14_test.sh <branch> tests/test_linattn_decode_bench.py -s
"""

import json
import os
import shlex
import subprocess
import sys

import pytest

ARGS = os.environ.get("TRUESTAR_HYB_BENCH", "")


@pytest.mark.skipif(not ARGS, reason="set TRUESTAR_HYB_BENCH to the bench arguments")
def test_bench_rows(tmp_path):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = tmp_path / "rows.json"
    cmd = [sys.executable, os.path.join(root, "scripts", "bench_linattn_decode_model.py"), *shlex.split(ARGS),
           "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.join(root, "src")})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    rows = json.loads(out.read_text())["rows"]
    for r in rows:      # one compact line per row (the queue keeps the last 40 lines)
        keep = {k: r.get(k) for k in ("row", "model", "sides_us", "verdict", "op_vs_best_baseline",
                                      "op_vs_truestar_chain", "timed", "reason")}
        if "arms" in r:
            keep["tokens_per_s"] = {a: round(v["tokens_per_s"], 1) for a, v in r["arms"].items()}
            keep["speedup"] = {a: round(v["speedup_vs_transformers"], 3) for a, v in r["arms"].items()}
        keep["failed"] = {a: n["failed"][:120] for a, n in r.get("notes", {}).items() if "failed" in n}
        print("ROW", json.dumps(keep))
    assert all(r.get("timed") or "--dry" in ARGS for r in rows), rows
