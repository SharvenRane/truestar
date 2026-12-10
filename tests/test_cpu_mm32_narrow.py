"""The narrow register tiles of kernel/cpu_mm32.py (NARROW: hosts whose vector registers hold 512
bytes, x86 without AVX-512 and arm64) give the bits of the wide tiles. The narrow form runs in a
child process (TRUESTAR_MM32_NARROW=1, its own numba cache: the flag is a global numba freezes into
the compiled code), on every form the tiles take: the panels of a packed block (columns read along
k, the transposing pack), the swapped roles of a weight read along k (16 rows and more), a block of
B read in place (K above INPLACE_K), constant weights in column panels (two and four panels, the
half panel of a classifier head) with the fused bias and GELU, an A read along k at a large stride
(copied into rows first: a weight gradient), tails of rows, columns and k, special
values. Its results are compared bitwise with this process's (wide or narrow, as the host is) and
with the contract's scalar loop."""

import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
pytest.importorskip("torch")

from test_cpu_mm32 import _check, _data, _loop, _panels  # noqa: E402
from truestar.kernel import cpu_mm32 as MM  # noqa: E402

_as = np.lib.stride_tricks.as_strided

# (rows, k, columns, form): kn = B [K, N] rows along k, nk = a linear weight [N, K] (read along
# k: swapped roles from SWAP_MIN rows, the transposing pack below), pnl / pnl_ep0 / pnl_ep1 =
# constant weights in column panels
CASES = [(5, 70, 45, "kn"), (64, 300, 96, "kn"), (13, 257, 33, "kn"), (3, 40, 100, "nk"),
         (15, 130, 70, "nk"), (16, 33, 64, "nk"), (64, 200, 50, "nk"), (40, 129, 7, "nk"),
         (7, 300, 130, "pnl"), (64, 96, 10, "pnl"), (2, 50, 128, "pnl"), (20, 70, 80, "pnl_ep0"),
         (33, 64, 100, "pnl_ep1"), (64, 40, 10, "pnl_ep1"), (20, 70, 40, "pnl"), (40, 50, 8, "pnl_ep1"),
         (64, 90, 50, "tn"), (100, 33, 70, "tn"), (80, 40, 64, "tnq")]


def _run(m, k, n, form, a, w, b):
    if form == "kn":
        C = np.full((m, n), 7.0, np.float32)
        B = np.ascontiguousarray(w.T)
        MM.mm32(a.reshape(1, 1, m, k), _as(B, (1, 1, 1, k, n), (0, 0, 0) + B.strides), C, 0, m)
    elif form == "nk":
        C = np.full((m, n), 7.0, np.float32)
        MM.mm32(a.reshape(1, 1, m, k), _as(w, (1, 1, 1, k, n), (0, 0, 0, w.strides[1], w.strides[0])), C, 0, m)
    elif form in ("tn", "tnq"):
        # A read along k at a stride of m float32 (a weight gradient's dY^T); tnq: rows 3 .. m
        At = np.ascontiguousarray(a.T)
        q = 3 if form == "tnq" else 0
        C = np.full((m - q, n), 7.0, np.float32)
        B = np.ascontiguousarray(w.T)
        MM.mm32(_as(At, (1, 1, m, k), (0, 0, 4, 4 * m)), _as(B, (1, 1, 1, k, n), (0, 0, 0) + B.strides), C, q, m - q)
    else:
        C = np.full((m, n), 7.0, np.float32)
        if form == "pnl":
            MM.mm32_pnl(a.reshape(1, 1, m, k), _panels(w), C, 0, m)
        else:
            MM.mm32_pnl_ep(a.reshape(1, 1, m, k), _panels(w), C, 0, m, b, int(form[-1]))
    return C


def _inputs(m, k, n, i):
    a = _data((m, k), 100 + i, special=True) * np.float32(0.25)
    w = _data((n, k), 200 + i, special=True)
    b = _data((n,), 300 + i)
    return a, w, b


_CHILD = """
import sys
import numba
import numpy as np
sys.path.insert(0, sys.argv[3])
numba.set_num_threads(min(int(sys.argv[1]), numba.config.NUMBA_NUM_THREADS))
import test_cpu_mm32_narrow as T
assert T.MM.NARROW
outs = {}
for i, (m, k, n, form) in enumerate(T.CASES):
    outs[str(i)] = T._run(m, k, n, form, *T._inputs(m, k, n, i))
np.savez(sys.argv[2], **outs)
"""


@pytest.mark.parametrize("nth", [1, 2])
def test_narrow_tiles_keep_the_wide_bits(nth, tmp_path):
    """Fails before (no narrow form): TRUESTAR_MM32_NARROW is ignored and MM.NARROW is missing."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = tmp_path / "narrow.py"
    src.write_text(_CHILD)
    out = tmp_path / "c.npz"
    env = dict(os.environ, TRUESTAR_MM32_NARROW="1", NUMBA_CACHE_DIR=str(tmp_path / "nc"),
               TRUESTAR_CACHE_DIR=str(tmp_path / "tc"),
               PYTHONPATH=os.pathsep.join(p for p in [os.path.join(os.path.dirname(here), "src"), here,
                                                       os.environ.get("PYTHONPATH")] if p))
    r = subprocess.run([sys.executable, str(src), str(nth), str(out), here], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, (r.returncode, r.stderr[-3000:])
    got = np.load(out)
    for i, (m, k, n, form) in enumerate(CASES):
        a, w, b = _inputs(m, k, n, i)
        mine = _run(m, k, n, form, a, w, b)
        assert got[str(i)].view(np.int32).tobytes() == mine.view(np.int32).tobytes(), (m, k, n, form)
        if form in ("kn", "nk", "pnl", "tn"):
            _check(got[str(i)], _loop(a, np.ascontiguousarray(w.T)), (m, k, n, form))
        if form == "tnq":
            _check(got[str(i)], _loop(a[3:], np.ascontiguousarray(w.T)), (m, k, n, form))


def test_narrow_follows_the_compiled_target(monkeypatch):
    """The flag reads numba's own target features: no avx512f there (AVX2 code, as on the AMD EPYC
    7R13) means narrow; TRUESTAR_MM32_NARROW forces either form."""
    monkeypatch.setenv("TRUESTAR_MM32_NARROW", "1")
    assert MM._narrow_registers() is True
    monkeypatch.setenv("TRUESTAR_MM32_NARROW", "0")
    assert MM._narrow_registers() is False
    monkeypatch.delenv("TRUESTAR_MM32_NARROW")
    import platform
    if platform.machine().lower() in ("x86_64", "amd64"):
        from numba.core.registry import cpu_target
        feats = cpu_target.target_context.codegen()._tm_features.split(",")
        assert MM._narrow_registers() is ("+avx512f" not in feats)
