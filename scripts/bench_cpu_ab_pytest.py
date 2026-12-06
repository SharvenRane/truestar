"""scripts/bench_cpu.py on two source trees, run as one pytest item per case (for machines reached
only through a test runner: the G14, the OVH box). The base tree is the commit BENCH_CPU_BASE,
extracted with git archive (unset: the tip alone); each tree runs in its own process, alternately (base, tip, base, tip), and every process times
torch eager next to Truestar, so the column that counts is the in process ratio to eager.

    G14_ENV="BENCH_CPU_BASE=<sha>" tools/g14_test.sh <branch> -s --timeout 5400 scripts/bench_cpu_ab_pytest.py -k decode

Prints one line of JSON per case between BEGIN and END lines (runners return a log tail)."""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _base_tree(tmp_path):
    sha = os.environ.get("BENCH_CPU_BASE", "")
    if not sha:
        return None
    d = tmp_path / "base"
    d.mkdir()
    arc = tmp_path / "base.tar"
    subprocess.run(["git", "-C", ROOT, "archive", "-o", str(arc), sha, "src", "examples"], check=True)
    subprocess.run(["tar", "-xf", str(arc), "-C", str(d)], check=True)
    return str(d)


@pytest.mark.parametrize("case", ["mlp_fwd", "mlp_train", "decode", "resnet18"])
def test_bench_cpu_ab(tmp_path, case):
    base = _base_tree(tmp_path)
    trees = ([("base", base)] if base else []) + [("tip", ROOT)]
    rounds = os.environ.get("BENCH_CPU_ROUNDS", "15")
    threads = os.environ.get("BENCH_CPU_THREADS", "2")
    out = {"case": case, "runs": []}
    for rep in range(2):
        for name, tree in trees:
            js = tmp_path / f"{name}{rep}.json"
            env = dict(os.environ, PYTHONPATH=os.path.join(tree, "src"), TRUESTAR_CACHE_DIR=str(tmp_path / f"k_{name}"),
                       OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, NUMBA_NUM_THREADS=threads)
            r = subprocess.run([sys.executable, os.path.join(HERE, "bench_cpu.py"), "--cases", case, "--threads", threads,
                                "--rounds", rounds, "--reps", "2", "--json", str(js)], env=env, cwd=tree,
                               capture_output=True, text=True)
            rows = json.loads(js.read_text()) if js.exists() else []
            out["runs"].append({"tree": name, "rep": rep, "exit": r.returncode,
                                "rows": [{k: row.get(k) for k in ("arm", "ms", "vs_eager", "bits", "sha", "err", "first_s")}
                                         for row in rows],
                                "tail": "" if r.returncode == 0 else r.stderr[-600:]})
    print(f"\n===== BEGIN {case}")
    print(json.dumps(out, separators=(",", ":")))
    print(f"===== END {case}")
    assert all(run["exit"] == 0 for run in out["runs"])


@pytest.mark.parametrize("case", ["mlp_fwd", "decode", "resnet18"])
def test_kernel_times_ab(tmp_path, case):
    """scripts/cpu_kernel_times.py on the base tree and the tip (per kernel CPU times)."""
    base = _base_tree(tmp_path)
    threads = os.environ.get("BENCH_CPU_THREADS", "2")
    for name, tree in ([("base", base)] if base else []) + [("tip", ROOT)]:
        env = dict(os.environ, PYTHONPATH=os.path.join(tree, "src"), TRUESTAR_CACHE_DIR=str(tmp_path / f"k_{name}"),
                   OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, NUMBA_NUM_THREADS=threads)
        r = subprocess.run([sys.executable, os.path.join(HERE, "cpu_kernel_times.py"), case, "--threads", threads,
                            "--top", "12"], env=env, cwd=tree, capture_output=True, text=True)
        print(f"\n===== {name} {case} exit {r.returncode}\n" + r.stdout[-3000:] + (r.stderr[-800:] if r.returncode else ""))
        assert r.returncode == 0
