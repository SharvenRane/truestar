"""A cold compile says so on stderr (truestar.progress.stage): one line, once per process, when the first
new kernel is generated; nothing on a warm cache, nothing on stdout, and TRUESTAR_LOG=off turns it
off (the old progress switch still works for one release: tests/test_output_vocab.py). Before: a cold compile (about a minute for the first ten minutes guide's steps) printed nothing
until it finished."""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))

CHILD = r"""
import torch
import torch.nn as nn
from truestar import ir
from truestar.compiler import compile_program

torch.manual_seed(0)
m = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4)).eval()
x = torch.randn(3, 8)
cp = compile_program(ir.import_module(m, (x,)), "cpu", "float32")
print("OUT", tuple(cp([x])[0].shape))
"""


def _run(cache, progress):
    env = dict(os.environ, PYTHONPATH=SRC, TRUESTAR_CACHE_DIR=str(cache))
    env.pop("TRUESTAR_LOG", None)
    if progress is not None:
        env["TRUESTAR_LOG"] = progress
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout, r.stderr


def test_a_cold_compile_prints_one_stage_line_on_stderr(tmp_path):
    out, err = _run(tmp_path / "cache", "info")
    lines = [l for l in err.splitlines() if l.startswith("truestar: compiling new kernels")]
    assert len(lines) == 1, err[-2000:]
    assert str(tmp_path / "cache") in lines[0]
    assert out.strip() == "OUT (3, 4)"                     # stdout carries only the program's output
    out, err = _run(tmp_path / "cache", "info")                 # warm: every kernel is on disk
    assert "compiling new kernels" not in err


def test_the_stage_line_is_off_with_off_and_off_a_terminal_by_default(tmp_path):
    _, err = _run(tmp_path / "a", "off")
    assert "compiling new kernels" not in err
    _, err = _run(tmp_path / "b", None)                      # stderr is a pipe here, not a terminal
    assert "compiling new kernels" not in err


def test_stage_is_once_per_key(monkeypatch, capsys):
    from truestar import progress

    monkeypatch.setenv("TRUESTAR_LOG", "info")
    monkeypatch.setattr(progress, "_said", set())
    assert progress.stage("k", "one") and not progress.stage("k", "two")
    cap = capsys.readouterr()
    assert cap.err == "truestar: one\n" and cap.out == ""
