"""A kernel cache directory shared by processes that generate different programs for one key.

The key of a generated kernel file hashes the kernel IR, the backend and the options, not the source.
Two checkouts or versions of Truestar sharing ``TRUESTAR_CACHE_DIR`` (the default
``~/.cache/truestar/kernels`` is shared by every checkout of a user), or a test that patches a
generator, can each hold another program under the same key. Before, each process replaced the key's
file with its own source and then imported the file: in between, the other process could replace it
again, and the first process ran the other program (2 processes, 2 to 7 of 300 loads). Now the key's
file is created and never replaced, and a program that finds another one there gets a file named by
its own source digest (docs/FLAKY_TESTS.md, BUG-GEN-1).
"""

import os
import subprocess
import sys

import pytest

from truestar import kernel as K
from truestar.kernel import compiler as KC

pytest.importorskip("numba")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "\n_WRITER = 'other'\n"


def _double_plus_one():
    M = K.sym("M")
    x = K.buffer("x", (M,))
    i = K.axis("i", M)
    return K.kernel("share", [K.output("o", (i,), x[i] * 2.0 + 1.0)])


def test_another_program_under_the_key_is_kept_and_this_one_gets_its_own_file(tmp_path, monkeypatch):
    """Fails before: the second compile replaced the other program's file, which another process
    may be importing at that moment."""
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    KC.clear_memory_cache()
    first = K.compile(_double_plus_one(), "cpu")
    shared = first.art.path
    other = first.art.source + MARK
    shared.write_text(other, encoding="utf-8")      # what another generator left under this key
    KC.clear_memory_cache()
    again = K.compile(_double_plus_one(), "cpu")
    assert shared.read_text(encoding="utf-8") == other
    assert again.art.path != shared and again.art.path.read_text(encoding="utf-8") == again.art.source
    assert not hasattr(again.art.module, "_WRITER")
    KC.clear_memory_cache()
    third = K.compile(_double_plus_one(), "cpu")    # a disk hit on its own file, not a new one
    assert third.art.path == again.art.path
    assert len([p for p in tmp_path.joinpath("numba").glob("k_*.py") if not p.name.endswith("_serial.py")]) == 2
    if again.art.serial_path is not None:       # the serial body follows its own program's file
        assert again.art.serial_path.name == again.art.path.stem + "_serial.py"


def test_the_key_file_is_reused_when_it_holds_this_program(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    KC.clear_memory_cache()
    a = K.compile(_double_plus_one(), "cpu")
    KC.clear_memory_cache()
    b = K.compile(_double_plus_one(), "cpu")
    assert a.art.path == b.art.path and a.art.path.name == f"k_{a.art.key}.py"
    assert [p.name for p in tmp_path.joinpath("numba").iterdir()
            if p.suffix in (".py", ".tmp") and not p.name.endswith("_serial.py")] == [a.art.path.name]


_WRITER = """
import sys
from truestar import kernel as K
from truestar.kernel import compiler as KC, cpu_backend as CB
role, n = sys.argv[1], int(sys.argv[2])
if role == "other":
    real = CB.generate
    CB.generate = lambda ck, opts: real(ck, opts) + {mark!r}
M = K.sym("M")
x = K.buffer("x", (M,))
i = K.axis("i", M)
foreign = 0
for _ in range(n):
    KC.clear_memory_cache()
    fn = K.compile(K.kernel("share", [K.output("o", (i,), x[i] * 2.0 + 1.0)]), "cpu")
    foreign += role == "self" and getattr(fn.art.module, "_WRITER", None) == "other"
print(foreign)
"""


def test_two_processes_with_two_programs_for_one_key_each_run_their_own(tmp_path):
    """Two processes compile the same kernel 300 times each into one cache; one generates another
    program for the key. Before, the first ran the other's program 2 to 7 times of 300."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), TRUESTAR_CACHE_DIR=str(tmp_path),
               NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
    code = _WRITER.format(mark=MARK)
    procs = [subprocess.Popen([sys.executable, "-c", code, role, "300"], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for role in ("self", "other")]
    outs = [p.communicate(timeout=600) for p in procs]
    for p, (out, err) in zip(procs, outs):
        assert p.returncode == 0, err[-2000:]
    assert outs[0][0].strip() == "0", outs[0]
