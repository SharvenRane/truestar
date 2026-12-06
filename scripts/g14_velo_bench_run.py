"""Run scripts/velo_step_bench.py as a pytest item, so the G14 GPU test queue (tools/g14_test.sh, pytest
only) can run it: pass this file explicitly with -s. Arguments come from TRUESTAR_VELO_BENCH_ARGS."""
import os
import shlex
import subprocess
import sys


def test_run_velo_step_bench():
    here = os.path.dirname(os.path.abspath(__file__))
    args = shlex.split(os.environ.get("TRUESTAR_VELO_BENCH_ARGS", ""))
    r = subprocess.run([sys.executable, os.path.join(here, "velo_step_bench.py"), *args], text=True,
                       capture_output=True)
    print(r.stderr[-1500:])   # the tail shown by the queue is the last lines: results last
    keep = [ln for ln in r.stdout.splitlines() if not ln.startswith("round ms")]
    print(chr(10).join(keep[-30:]))
    assert r.returncode == 0
