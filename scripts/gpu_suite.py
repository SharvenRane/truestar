"""Run the whole test suite on a GPU box as bounded test sets, one new pytest process per set.

    PYTHONPATH=src python scripts/gpu_suite.py --workers 3 --slices 4 --out OUTDIR [--dry-run] [-- extra pytest args]

Why: a pytest worker's host memory only grows over a full suite. Most of it is native code that
is never handed back (every distinct numba CPU kernel stays loaded for the life of the process,
plus the CUDA driver's and the compiler's heaps; DONE_06_L7_A2 and DONE_06_L8 measured 12 to 20 GB
per worker after 5 to 8 hours). On an 8 vCPU, 32 to 64 GB GPU box, three workers then leave too
little host memory for the float64 checks, which refuse with TS1650 (the verify memory guard,
working as designed), and the kernel kills workers (-9) and the ranks of multi process tests. The
0.6 gate (2026-12-14) had 28 such load reds, all green alone.

How: the suite is cut into ``--slices`` sets with pytest-split (``--splitting-algorithm
least_duration`` over the checked in .test_durations, as CI does), and each set runs in its own
pytest process with ``--workers`` xdist workers, so a worker lives for one set only. The files that
start several processes per test or time an example (the SERIAL list of .github/workflows/ci.yml,
read from there so the two lists cannot drift) run afterwards, one test at a time, as on CI. Every
test runs in exactly one process. Every pass shares one kernel cache folder (``pass_env``), as the
workers of one session do. Sets: 4 on a 64 GB L40S host with 3 workers; 12 on a 30 GB A10G host
with 2 workers (with 6, a worker reached 12.7 GB and the kernel's OOM killer ended it after 2 h,
2026-12-17). The summary sums the junit files of every pass and names every
failed test; the exit code is 1 when any test failed or errored, 0 otherwise.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CI = os.path.join(ROOT, ".github", "workflows", "ci.yml")


def serial_files(ci_path: str = CI) -> list:
    """The SERIAL file list of the CPU suite job in ci.yml (a folded ``SERIAL: >-`` block)."""
    lines = open(ci_path, encoding="utf-8").read().splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)SERIAL:\s*>-?\s*$", line)
        if not m:
            continue
        indent, out = len(m.group(1)), []
        for nxt in lines[i + 1:]:
            if not nxt.strip():
                break
            if len(nxt) - len(nxt.lstrip()) <= indent:
                break
            out += nxt.split()
        return out
    raise ValueError(f"no SERIAL block in {ci_path}")


def commands(python: str, workers: int, slices: int, timeout: int, out: str, tests: str, extra: list) -> list:
    """[(name, argv)] of every pass: ``slices`` parallel sets, then the serial files one at a time."""
    serial = serial_files()
    missing = [f for f in serial if not os.path.isfile(os.path.join(ROOT, f))]
    if missing:
        raise FileNotFoundError(f"ci.yml SERIAL names missing files: {missing}")
    ignore = [f"--ignore={f}" for f in serial]
    base = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--timeout={timeout}", "-rfE"]
    cmds = []
    for g in range(1, slices + 1):
        split = ["--splits", str(slices), "--group", str(g), "--splitting-algorithm", "least_duration"] if slices > 1 else []
        cmds.append((f"slice{g}", base + split + ["-n", str(workers), "--dist", "loadfile",
                                                  f"--junitxml={os.path.join(out, f'slice{g}.xml')}"]
                     + ignore + extra + [tests]))
    cmds.append(("serial", base + ["-p", "no:xdist", f"--junitxml={os.path.join(out, 'serial.xml')}"] + extra + serial))
    return cmds


def pass_env(cache_dir: str, base=None) -> dict:
    """The environment of every pass: one kernel cache folder for the whole run. tests/conftest.py
    gives each pytest session a new empty TRUESTAR_CACHE_DIR unless the caller set one, so without
    this every set compiled every kernel again (A10G, 2026-12-17: the first of 6 sets took 2 h 10 min,
    where the whole suite in one process took 7 h 49 min at the 0.6 gate). A folder the caller set
    is kept."""
    env = dict(os.environ if base is None else base)
    env.setdefault("TRUESTAR_CACHE_DIR", cache_dir)
    return env


def junit_counts(path: str):
    """(passed, failed, errors, skipped, [failed test ids]) of one junit file."""
    root = ET.parse(path).getroot()
    passed = failed = errors = skipped = 0
    names = []
    for case in root.iter("testcase"):
        kids = {c.tag for c in case}
        tid = f"{case.get('classname', '')}::{case.get('name', '')}"
        if "failure" in kids:
            failed += 1
            names.append(tid)
        elif "error" in kids:
            errors += 1
            names.append(tid)
        elif "skipped" in kids:
            skipped += 1
        else:
            passed += 1
    return passed, failed, errors, skipped, names


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        extra = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3, help="xdist workers per set (L40S 3, A10G 2)")
    ap.add_argument("--slices", type=int, default=4, help="sets, one new pytest process each (L40S 4, A10G 12)")
    ap.add_argument("--timeout", type=int, default=1800, help="per test timeout, seconds")
    ap.add_argument("--out", default=os.path.join(ROOT, "gpu_suite_out"))
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    a = ap.parse_args(argv)
    cmds = commands(a.python, a.workers, a.slices, a.timeout, a.out, a.tests, extra)
    if a.dry_run:
        for name, cmd in cmds:
            print(name, " ".join(cmd))
        return 0
    if a.slices > 1:
        r = subprocess.run([a.python, "-c", "import pytest_split, xdist, pytest_timeout"], cwd=ROOT)
        if r.returncode:
            print("pytest-split, pytest-xdist and pytest-timeout are needed: pip install pytest-split pytest-xdist pytest-timeout")
            return 2
    os.makedirs(a.out, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="truestar_kcache_gpu_suite_")
    env = pass_env(cache)
    total = [0, 0, 0, 0]
    failed = []
    try:
        for name, cmd in cmds:
            t = time.time()
            with open(os.path.join(a.out, f"{name}.log"), "w") as log:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            _count(cmd, name, rc, t, total, failed)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    print(f"TOTAL: {total[0]} passed, {total[1]} failed, {total[2]} errors, {total[3]} skipped")
    for n in failed:
        print(f"FAILED {n}")
    return 1 if failed else 0


def _count(cmd, name, rc, t, total, failed) -> None:
    """Add one pass's junit counts to ``total`` and its failed ids to ``failed``; print its line."""
    xml = cmd[[i for i, c in enumerate(cmd) if c.startswith("--junitxml=")][0]][len("--junitxml="):]
    if os.path.isfile(xml):
        p, f, e, s, names = junit_counts(xml)
    elif rc == 5:
        p = f = e = s = 0
        names = []
    else:
        p, f, e, s, names = 0, 0, 1, 0, [f"{name}: pytest rc {rc}, no junit file"]
    for i, v in enumerate((p, f, e, s)):
        total[i] += v
    failed += names
    print(f"{name}: rc {rc}, {p} passed, {f} failed, {e} errors, {s} skipped, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
