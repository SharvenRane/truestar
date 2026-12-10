"""Elements read at constant indices (a scalar operand such as an optimizer's step size, a [1] or
[2] buffer) are read once at the top of the generated CPU kernel (kernel/cpu_backend.py, _Gen.ex),
not on every iteration of its loops: the same values, so the same bits as the loop that reads
them in place (the kernel's own source with the reads put back, run on edge values)."""

import importlib.util
import os
import re
import tempfile

import pytest

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))
np = pytest.importorskip("numpy")
pytest.importorskip("numba")

from truestar import kernel as K  # noqa: E402
from truestar.kernel import cpu_backend as cb  # noqa: E402
from truestar.kernel import ir  # noqa: E402


def _kernel():
    n = K.sym("n")
    a, b = K.buffer("a", (n,)), K.buffer("b", (n,))
    s = K.buffer("s", (2,))
    i = K.axis("i", n)
    # y = a * s[0] - b / sqrt(s[1]): s read twice, at two constant indices
    y = ir.Binary("sub", ir.Binary("mul", a[i], s[0]), ir.Binary("div", b[i], ir.Unary("sqrt", s[1])))
    z = ir.Binary("add", b[i], s[0])
    return K.kernel("scalar_hoist", [K.output("y", (i,), y), K.output("z", (i,), z)])


def test_constant_index_reads_sit_before_the_loops():
    """Fails before: s[0] and s[1] were read inside the loop body."""
    src = cb.generate(_kernel(), {})
    body = src[src.index("def kern("):]
    loop = body.index("for ")
    assert "= s[0]" in body[:loop] and "= s[1]" in body[:loop], body
    assert "s[0]" not in body[loop:] and "s[1]" not in body[loop:], body
    assert body[:loop].count("= s[0]") == 1      # one read per element, shared by both outputs


def _load(src, tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kern


def test_hoisted_scalars_keep_the_bits(tmp_path):
    """The kernel against its own source with every hoisted name put back as the read in place."""
    src = cb.generate(_kernel(), {})
    names = re.findall(r"^    (hl\d+_\w+) = (\w+\[\d+\])$", src, flags=re.M)
    assert len(names) == 2
    old = src
    for nm, rd in names:
        old = old.replace(f"    {nm} = {rd}\n", "").replace(nm, rd)
    assert "hl" not in old.split("def kern(")[1]
    new_k, old_k = _load(src, tmp_path, "hoisted"), _load(old, tmp_path, "in_place")
    rng = np.random.default_rng(0)
    n = 4099                                          # vector bodies and scalar tails
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    a[:4] = [0.0, np.inf, np.nan, 1e-40]
    b[4:7] = [-np.inf, 3e38, -0.0]
    for s in ([0.3, 2.5], [-1e-40, 0.0], [np.inf, -1.0], [np.nan, 4.0]):
        s = np.array(s, np.float32)
        outs = []
        for kern in (new_k, old_k):
            y, z = np.empty(n, np.float32), np.empty(n, np.float32)
            kern(a, b, s, y, z, n)
            outs.append((y, z))
        for u, v in zip(*outs):
            assert u.view(np.int32).tobytes() == v.view(np.int32).tobytes(), s
