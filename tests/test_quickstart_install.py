"""The first ten minutes on a clean machine, timed: a new venv, CPU torch and Truestar from this
checkout, then the quickstart (examples/quickstart.py, docs/GETTING_STARTED.md).

Runs only when this file is named on the command line (it downloads torch and takes minutes):

    python -m pytest tests/test_quickstart_install.py -rP

Every step runs as a new user would run it, from a directory outside the checkout, with the pip
cache off so the downloads are counted. The printed table is the measurement; the test fails when
any step fails or the whole path takes more than ten minutes.
"""

import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
LIMIT_S = 600.0


def _named(config) -> bool:
    args = [str(a) for a in list(config.args) + list(config.invocation_params.args)]
    return any("test_quickstart_install" in a for a in args)


@pytest.mark.slow
def test_clean_venv_reaches_a_verified_train_step_and_a_serve_call_in_ten_minutes(tmp_path, request):
    if not _named(request.config):
        pytest.skip("downloads torch: runs only when tests/test_quickstart_install.py is named")
    venv = tmp_path / "venv"
    work = tmp_path / "work"
    work.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TRUESTAR_", "PYTHON", "VIRTUAL_ENV"))}
    env.update(PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PYTHONIOENCODING="utf-8",
               CUDA_VISIBLE_DEVICES="-1")
    bindir = venv / ("Scripts" if os.name == "nt" else "bin")
    py = str(bindir / ("python.exe" if os.name == "nt" else "python"))
    env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
    steps = [
        ("python -m venv", [sys.executable, "-m", "venv", str(venv)]),
        ("pip install torch (CPU wheel)", [py, "-m", "pip", "install", "-q", "--index-url", TORCH_INDEX, "torch"]),
        ('pip install ".[cpu-kernels]"', [py, "-m", "pip", "install", "-q", f"{ROOT}[cpu-kernels]"]),
        ("truestar switches", [str(bindir / "truestar"), "switches"]),
        ("python examples/quickstart.py", [py, os.path.join(ROOT, "examples", "quickstart.py")]),
    ]
    rows, total, out, stdout = [], 0.0, "", ""
    for name, cmd in steps:
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=LIMIT_S)
        took = time.perf_counter() - t0
        total += took
        rows.append((name, took, p.returncode))
        out, stdout = p.stdout + p.stderr, p.stdout
        assert p.returncode == 0, f"{name}: exit {p.returncode}\n{out[-3000:]}"
    where = subprocess.run([py, "-c", "import truestar, torch; print(truestar.__version__, truestar.__file__, "
                            "torch.__version__)"], cwd=work, env=env, capture_output=True, text=True).stdout
    print("\nquickstart from a clean venv:", where.strip())
    for name, took, rc in rows:
        print(f"  {name:34} {took:7.1f} s  exit {rc}")
    print(f"  {'total':34} {total:7.1f} s")
    assert "site-packages" in where, where
    # the quickstart's result lines are its stdout; stderr may carry the one line note of the first
    # shared CPU kernel build (cb50f2d0, 2026-12-06), which lands after them in stdout + stderr
    assert "the same request again gives the same bits: True" in stdout and stdout.rstrip().endswith("OK"), out
    assert total < LIMIT_S, f"the first ten minutes took {total:.0f} s"
