"""The KxK CPU conv bodies and their entry points come from one template per mode (NQ296: they were 8
near copies in cpu_shared.py). The rendered functions must keep what the written out copies had:
numba's disk cache across processes (cache=True and the cfuncs of need), and their file and line."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

numba = pytest.importorskip("numba")

from truestar.kernel import cpu_shared as S  # noqa: E402

SIZES = ("1x1", "3x3", "5x5", "7x7")


def test_every_size_and_mode_is_rendered_from_the_template():
    for k in SIZES:
        for m in ("pad", "plain"):
            # one cfunc entry per dtype code (cpu_shared.need names conv_{m}_{k}_c0 .. c3)
            for name in (f"_impl_conv_{m}_{k}", f"conv_{m}_{k}", f"_inl_conv_{m}_{k}",
                         *(f"_c_conv_{m}_{k}_c{c}" for c in range(4))):
                assert hasattr(S, name), name
            assert f"conv_{m}_{k}_c0" in S._SIGS
            body = getattr(S, f"_impl_conv_{m}_{k}").py_func.__code__
            assert body.co_filename == S.__file__
            src = S._CONV_BODY_PAD if m == "pad" else S._CONV_BODY_PLAIN
            line = S._CONV_BODY_PAD_LINE if m == "pad" else S._CONV_BODY_PLAIN_LINE
            # the function's line is the template's line for it in this file
            with open(S.__file__, encoding="utf-8") as f:
                file_lines = f.read().split("\n")
            assert file_lines[body.co_firstlineno - 1] in ("def _impl_conv_{M}_{K}(x, wt, C, sh, sw, ph, pw, dh, dw, padval):",
                                                           "@numba.njit(parallel=True, cache=True, fastmath=False)")
            assert line < body.co_firstlineno <= line + src.count("\n")
            doc = getattr(S, f"conv_{m}_{k}").__doc__
            assert doc.startswith(("Padded " if m == "pad" else "Unpadded ") + k)
    assert "_impl_conv_pad_3x3" not in open(S.__file__, encoding="utf-8").read()   # one template, no copies


_PROBE = textwrap.dedent("""
    import json, sys
    import numpy as np
    from truestar.kernel import cpu_shared as S
    x = np.arange(2 * 3 * 6 * 6, dtype=np.float32).reshape(2, 3, 6, 6) / 7
    w = (np.arange(4 * 3 * 3 * 3, dtype=np.float32).reshape(4, 3, 3, 3) - 50) / 11
    C = np.zeros((2, 4, 6, 6))
    S.conv_pad_3x3(x, w, C, 1, 1, 1, 1, 1, 1, 0.0)
    f = S.need("conv_plain_3x3_c0")
    st = S._impl_conv_pad_3x3.stats
    print(json.dumps({"hits": sum(st.cache_hits.values()), "misses": sum(st.cache_misses.values()),
                      "cfunc_hits": f.cache_hits, "sum": float(C.sum()), "first": float(C[0, 0, 0, 0])}))
""")


def test_rendered_bodies_load_from_numba_disk_cache_in_a_new_process(tmp_path):
    """A rendering compiled without a real file name (plain exec) is not cached: every process would compile
    each body again (seconds each). The second process must load the body and the cfunc from the cache."""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / "nb"), PYTHONPATH=os.pathsep.join(sys.path))
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE, encoding="utf-8")
    runs = []
    for _ in range(2):
        out = subprocess.run([sys.executable, str(probe)], env=env, capture_output=True, text=True, timeout=900)
        assert out.returncode == 0, out.stderr[-3000:]
        runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
    first, second = runs
    assert first["misses"] >= 1 and first["hits"] == 0, first
    assert second["hits"] >= 1 and second["misses"] == 0, second
    assert second["cfunc_hits"] >= 1, second
    assert first["sum"] == second["sum"] and first["first"] == second["first"]
