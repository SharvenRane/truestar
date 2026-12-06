"""The checker mutation job (tests/mutants.py, ADVERSARIAL_REVIEW T7).

Each mutant runs its kill selection in a fresh pytest process with the mutant applied before
collection; the run must end in a test failure (exit status 1 with a FAILED line from the kill
selection), not a collection or usage error. The control mutant, which changes nothing, must pass:
that keeps a job which fails every run from reporting every mutant as killed. Without the mutant the
same tests are part of the normal suite, which is the baseline."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import mutants

ROOT = Path(__file__).resolve().parents[1]


def _test_names(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test")}


@pytest.mark.parametrize("name", sorted(mutants.MUTANTS) + ["control"])
def test_every_mutant_target_and_kill_test_exists(name):
    """A renamed attribute would make a mutant a silent no op, and a renamed test an empty
    selection: both fail here, before any run."""
    m = mutants.get(name)
    assert m.swaps and m.kill
    for target, _ in m.swaps:
        mutants.resolve(target)
    for node in m.kill:
        file, _, test = node.partition("::")
        assert (ROOT / file).is_file(), node
        if test:
            assert test in _test_names(ROOT / file), node


def test_apply_swaps_and_puts_back():
    import truestar.tolerance as tol
    from truestar.keep64 import KeepFloat64
    lam, rms, disp = tol.LAMBDA, tol.LAMBDA_RMS, KeepFloat64.__dict__["__torch_dispatch__"]
    with mutants.apply("tolerance_lambda_rms_4x"):
        assert tol.LAMBDA_RMS == 4 * rms
    with mutants.apply("keep64_passthrough"):
        assert KeepFloat64.__dict__["__torch_dispatch__"] is not disp
    with mutants.apply("control"):
        assert tol.LAMBDA == lam
    assert (tol.LAMBDA, tol.LAMBDA_RMS, KeepFloat64.__dict__["__torch_dispatch__"]) == (lam, rms, disp)


def _run(name: str):
    m = mutants.get(name)
    env = dict(os.environ)
    sep = os.pathsep
    env["PYTHONPATH"] = sep.join([str(ROOT / "src"), str(ROOT / "tests")] +
                                 ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    cmd = [sys.executable, "-m", "pytest", "-p", "mutants", "--truestar-mutant", name, "-x", "-q",
           "-p", "no:cacheprovider", "-p", "no:randomly", "-o", "addopts=", "-n", "0", *m.kill]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.parametrize("name", sorted(mutants.MUTANTS))
def test_mutant_is_killed(name):
    rc, out = _run(name)
    assert f"[mutants] applied {name}" in out, out[-3000:]
    failed = [ln for ln in out.splitlines() if ln.startswith("FAILED ")]
    files = {k.partition("::")[0] for k in mutants.get(name).kill}
    assert rc == 1 and any(ln.split()[1].partition("::")[0] in files for ln in failed), (
        f"mutant {name} ({mutants.get(name).what}) SURVIVED or broke the run (exit {rc}):\n{out[-3000:]}")


def test_control_mutant_survives():
    rc, out = _run("control")
    assert "[mutants] applied control" in out and rc == 0, out[-3000:]
