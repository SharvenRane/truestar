"""The narrow conv tiles of kernel/cpu_shared.py (CONV32_NARROW: hosts whose vector registers hold
512 bytes, x86 without AVX-512 and arm64) give the contract's bits. On AVX2 the wide grid tile (8
pixels by 2 blocks of 16 channels, 32 ymm accumulators) spilled on every tap; the narrow tiles keep
one block by 7 or 6 pixels of a row, or 3 x 2 and 2 x 3 pixels (CONV32_NGRIDS).

The narrow and the wide form each run in a child process (TRUESTAR_MM32_NARROW=1 / 0, each its own
numba cache: the flag is a global numba freezes into the compiled code) at 1, 2 and 4 threads, on
every tile and its tails: 7 column rows (widths a multiple of 7, and not), 6 column rows, the few
pixel tiles, strides 1 and 2, 1 x 1, 3 x 3 and 7 x 7 kernels, a padded feed read in place, a last
block of fewer than 16 channels (stored through the scratch tile), two images, special values. Both
must be bitwise the exact contract (tests/cpu_acc_ref.py) and each other."""

import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
pytest.importorskip("torch")

import cpu_acc_ref as R  # noqa: E402
from test_cpu_conv_f32 import _blocks, _out, _planted  # noqa: E402

# (NB, Ci, H, W, O, K, stride, pad): output widths 14 (7 x 2), 15 (7 tail), 12 and 8 (6), 5, 4, 3
# (3 x 2), 2 and 1 (2 x 3); O 16 (one full block), 20 and 37 (a short last block)
CASES = [(1, 5, 14, 14, 16, 3, 1, 1), (1, 4, 9, 15, 20, 3, 1, 1), (2, 3, 7, 12, 37, 3, 1, 1),
         (1, 6, 10, 8, 32, 3, 1, 1), (1, 3, 9, 9, 16, 3, 2, 1), (1, 5, 8, 8, 20, 3, 2, 1),
         (1, 7, 5, 5, 16, 3, 1, 1), (2, 4, 6, 3, 33, 3, 1, 1), (1, 6, 2, 2, 16, 3, 1, 1),
         (1, 5, 3, 1, 20, 3, 1, 1), (1, 3, 28, 28, 16, 7, 2, 3), (1, 3, 15, 13, 20, 7, 2, 3),
         (1, 9, 14, 14, 32, 1, 1, 0), (1, 9, 14, 14, 20, 1, 2, 0), (2, 6, 7, 7, 16, 1, 2, 0),
         (1, 8, 4, 4, 16, 1, 1, 0)]


def _inputs(i, case):
    NB, Ci, H, W, O, K, s, p = case
    rng = np.random.default_rng(1000 + i)
    x = _planted(rng.standard_normal((NB, Ci, H, W)).astype(np.float32))
    w = rng.standard_normal((O, Ci, K, K)).astype(np.float32)
    w.reshape(-1)[:3] = [-0.0, 1e-42, 2e38]
    return x, w


def _run(i, case):
    from truestar.kernel import cpu_shared as S
    NB, Ci, H, W, O, K, s, p = case
    x, w = _inputs(i, case)
    c = np.full(_out(x, w, s, p, 1), 7.0)
    getattr(S, f"conv_f32_{K}x{K}")(x, _blocks(w), c, s, s, p, p, 1, 1, 0.0)
    return c


def _run_feed(i):
    """A 3 x 3 conv reading a padded feed in place (no padding to add): the zero bordered float32
    copy a producer kernel writes (width 14 + 2: the 7 column tiles end on the row)."""
    from truestar.kernel import cpu_shared as S
    rng = np.random.default_rng(77)
    x = rng.standard_normal((1, 6, 14, 14)).astype(np.float32)
    xp = np.zeros((1, 6, 16, 16), np.float32)
    xp[:, :, 1:-1, 1:-1] = x
    w = rng.standard_normal((32, 6, 3, 3)).astype(np.float32)
    c = np.full((1, 32, 14, 14), 7.0)
    S.conv_f32_3x3(xp, _blocks(w), c, 1, 1, 0, 0, 1, 1, 0.0)
    return c, x, w


_CHILD = """
import sys
import numba
import numpy as np
sys.path.insert(0, sys.argv[3])
numba.set_num_threads(min(int(sys.argv[1]), numba.config.NUMBA_NUM_THREADS))
import test_cpu_conv_f32_narrow as T
from truestar.kernel import cpu_shared as S
assert S.CONV32_NARROW == (sys.argv[4] == "1")
outs = {str(i): T._run(i, case) for i, case in enumerate(T.CASES)}
outs["feed"] = T._run_feed(0)[0]
np.savez(sys.argv[2], **outs)
"""


def _child(tmp_path, nth, narrow):
    here = os.path.dirname(os.path.abspath(__file__))
    src = tmp_path / "child.py"
    src.write_text(_CHILD)
    out = tmp_path / f"c{nth}{narrow}.npz"
    env = dict(os.environ, TRUESTAR_MM32_NARROW=narrow, NUMBA_CACHE_DIR=str(tmp_path / f"nc{narrow}"),
               TRUESTAR_CACHE_DIR=str(tmp_path / f"tc{narrow}"),
               PYTHONPATH=os.pathsep.join(p for p in [os.path.join(os.path.dirname(here), "src"), here,
                                                       os.environ.get("PYTHONPATH")] if p))
    r = subprocess.run([sys.executable, str(src), str(nth), str(out), here, narrow], env=env, capture_output=True,
                       text=True, timeout=1800)
    assert r.returncode == 0, (r.returncode, r.stderr[-3000:])
    return np.load(out)


@pytest.mark.parametrize("nth", [1, 2, 4])
def test_narrow_conv_tiles_give_the_contract_bits(nth, tmp_path):
    """Fails before (no narrow form): TRUESTAR_MM32_NARROW does not reach the conv tiles and
    S.CONV32_NARROW is missing."""
    nar = _child(tmp_path, nth, "1")
    wide = _child(tmp_path, nth, "0")
    for i, case in enumerate(CASES):
        NB, Ci, H, W, O, K, s, p = case
        x, w = _inputs(i, case)
        want = R.conv2d(x, w, s, p, 1)
        assert R.same_bits(nar[str(i)].astype(np.float32), want), case
        assert nar[str(i)].view(np.int64).tobytes() == wide[str(i)].view(np.int64).tobytes(), case
    c, x, w = _run_feed(0)
    assert R.same_bits(nar["feed"].astype(np.float32), R.conv2d(x, w, 1, 1, 1))
    assert nar["feed"].view(np.int64).tobytes() == wide["feed"].view(np.int64).tobytes()


def test_narrow_conv_tiles_fit_the_registers():
    """The narrow tile (_conv32t_ir) is one block of 16 lanes by at most 7 pixels: per step of its loop one
    tap, one offset load, P fused multiply adds and no other add on the values."""
    from llvmlite import ir as lir
    from truestar.kernel import cpu_shared as S
    assert S.CONV32_NGRIDS == ((6, 1, False), (4, 1, False), (3, 2, True), (2, 3, True))
    for L, Rr, pf in S.CONV32_NGRIDS:
        m = lir.Module()
        i64 = lir.IntType(64)
        fn = lir.Function(m, lir.FunctionType(lir.VoidType(), [i64] * 12), "t")
        b = lir.IRBuilder(fn.append_basic_block())
        S._conv32t_ir(b, list(fn.args), L * Rr, 1, (L, Rr, 4), pf, Rr == 1)
        b.ret_void()
        text = str(m)
        assert text.count('call <16 x float> @"llvm.fma.v16f32"') == L * Rr
        assert "fadd" not in text and text.count("load i64") == 1
        for s in (1, 2):
            assert callable(getattr(S, f"_conv32t_n{L}x{Rr}s{s}"))
