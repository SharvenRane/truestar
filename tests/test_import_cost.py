"""Warm start import cost: a new process that loads a saved program, compiles and runs it never imports
sympy (about 0.4 s of every restart). 2026-11-30: ir/importer_complex.py and ir/fft.py imported it at
module level again, so `from truestar.compiler import compile_program` cost 0.47 s after torch
instead of 0.10 s."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def _run(code: str, tmp_path) -> subprocess.CompletedProcess:
    script = tmp_path / "child.py"
    script.write_text(code)
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(tmp_path / "cache"))
    return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=600)


def test_the_restart_modules_import_without_sympy(tmp_path):
    p = _run("import sys\n"
             "from truestar.compiler import compile_program\n"
             "from truestar import ir, train, compile_cache\n"
             "from truestar.ir import serialize\n"
             "import truestar.export\n"
             "print('SYMPY', 'sympy' in sys.modules)\n", tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "SYMPY False" in p.stdout, p.stdout


def test_a_restart_from_a_saved_program_runs_without_sympy(tmp_path):
    pytest.importorskip("numba")
    from truestar import ir
    from truestar.ir import serialize
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8)).eval()
    x = torch.randn(4, 16)
    serialize.save(ir.import_module(m, (x,), name="mlp"), str(tmp_path / "p.tstar"))
    torch.save(x, tmp_path / "x.pt")
    with torch.no_grad():
        torch.save(m(x), tmp_path / "want.pt")
    p = _run("import sys, torch\n"
             "from truestar.compiler import compile_program\n"
             "from truestar.ir import serialize\n"
             f"prog = serialize.load({str(tmp_path / 'p.tstar')!r}).program\n"
             "cp = compile_program(prog, 'cpu', 'float32')\n"
             f"out = cp([torch.load({str(tmp_path / 'x.pt')!r})])[0]\n"
             f"want = torch.load({str(tmp_path / 'want.pt')!r})\n"
             "print('ERR', float((out - want).abs().max()))\n"
             "print('SYMPY', 'sympy' in sys.modules)\n", tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "SYMPY False" in p.stdout, p.stdout
    err = float(p.stdout.split("ERR ")[1].split()[0])
    assert err < 1e-4, p.stdout
