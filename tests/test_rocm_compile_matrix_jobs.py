"""scripts/rocm_compile_matrix.py builds its (target, case) rows in worker processes (--jobs): the
docs command with --candidates took over 600 s on an 8 vCPU box in one process, Triton's front end
holding the GIL. The rows, their order and the printed lines do not depend on the number of jobs.
The Triton build is replaced by a stand in, so this runs without Triton."""
from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="the stand in is shared by fork")

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "rocm_compile_matrix.py")
CASES = [(f"case{i}", f"kernel{i}", {"x": (i + 1,)}, {}) for i in range(7)]


def _load():
    spec = importlib.util.spec_from_file_location("rocm_compile_matrix_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                      # a worker finds _one by its module name
    spec.loader.exec_module(mod)
    return mod


class _Build:
    def __init__(self, arch, k):
        self.plan_kind, self.config = "tile", {"BM": 16}
        self.target = SimpleNamespace(wave=64)
        self.functions = [SimpleNamespace(lanes=64, lds=len(k), vgprs=8, vgpr_spills=0, scratch=0)]
        self._d = {"arch": arch, "kernel": k, "pid": os.getpid()}

    def as_dict(self):
        return dict(self._d)


@pytest.fixture
def matrix(monkeypatch):
    mod = _load()
    monkeypatch.delitem(sys.modules, mod.__name__)    # restored at teardown: the name is only needed during the test
    sys.modules[mod.__name__] = mod
    monkeypatch.setattr(mod.rocm, "compile_available", lambda: (True, ""))
    monkeypatch.setattr(mod.rocm_cases, "cases", lambda: list(CASES))

    def build(k, arch, shapes, **kw):
        if k == "kernel3":
            raise ValueError("refused by the stand in")
        return _Build(arch, k)

    def candidates(k, arch, shapes, **kw):
        return [({"BM": 16}, _Build(arch, k)), ({"BM": 32}, ValueError("too big"))]
    monkeypatch.setattr(mod.rocm, "build", build)
    monkeypatch.setattr(mod.rocm, "build_candidates", candidates)
    monkeypatch.setattr(mod.rocm, "TARGETS", {"gfxA": None, "gfxB": None})
    return mod


def _run(mod, capsys, tmp_path, *args):
    out = tmp_path / ("rows%d.json" % len(list(tmp_path.iterdir())))
    rc = mod.main(["--targets", "gfxA,gfxB", "--candidates", "--json", str(out), *args])
    rows = json.loads(out.read_text())["rows"]
    return rc, capsys.readouterr().out, rows


def test_the_rows_and_their_order_do_not_depend_on_the_jobs(matrix, capsys, tmp_path):
    rc1, out1, rows1 = _run(matrix, capsys, tmp_path, "--jobs", "1")
    rc3, out3, rows3 = _run(matrix, capsys, tmp_path, "--jobs", "3")
    assert rc1 == rc3 == 1 and out1 == out3          # case3 is refused in both targets
    assert [(r["target"], r["case"]) for r in rows3] == [(t, c[0]) for t in ("gfxA", "gfxB") for c in CASES]
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("seconds", "pid")} for r in rows]
    assert strip(rows1) == strip(rows3)
    assert "FAILED ValueError: refused by the stand in" in out3 and "candidates: 2 built, 1 refused" in out3
    assert {r["pid"] for r in rows1 if "pid" in r} == {os.getpid()}
    assert len({r["pid"] for r in rows3 if "pid" in r} - {os.getpid()}) >= 2     # built in worker processes
