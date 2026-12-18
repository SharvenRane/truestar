"""Every Triton launch in src/truestar passes enable_fp_fusion=False.

Triton 3.7 defaults enable_fp_fusion to True: the compiler may contract a*b+c into one rounding
wherever it likes, so a change of block size or tile shape changes which products fuse and the
bits follow the autotuner. Truestar pins it off on every launch and spells a wanted fused multiply
add as tl.fma. This test reads the source: a call of the form ``kernel[grid](...)`` in a module
that uses Triton must name enable_fp_fusion itself, or expand a keyword dict listed in PINNED
(built by a function that pins it), or be a non Triton callable listed in NOT_TRITON. A new
unpinned launch fails here, and so does a stale entry in either list.

The fingerprint records the value the launches pass (read from the backend) and Triton's own
default, not a literal.
"""
import ast
import os

import pytest
import torch

SRC = os.path.join(os.path.dirname(__file__), os.pardir, "src", "truestar")

# (file relative to src/truestar, the ** expression): keyword dicts that carry the pin
PINNED = {
    ("kernel/compiler.py", "meta"): "from triton_backend.prepare / split_k_epilogue (_no_fusion)",
    ("kernel/compiler.py", "post[2]"): "from triton_backend.split_k_epilogue (_no_fusion)",
    ("runtime/triton_launch.py", "meta"): "dict(meta, enable_fp_fusion=False) just above",
    ("runtime/triton_launch.py", "L.meta"): "from triton_backend.prepare (_no_fusion)",
    ("runtime/triton_launch.py", "pmeta"): "from triton_backend.split_k_epilogue (_no_fusion)",
    ("autotune.py", "current"): "setdefault('enable_fp_fusion', False) just above",
    ("compiler/fused_ce.py", "meta"): "_launch's callers pass dict(..., enable_fp_fusion=False)",
    ("compiler/conv_bwd.py", "self.meta"): "_Run.__init__ sets enable_fp_fusion=False in it",
    ("compiler/gather_native.py", "meta"): "_index_copy_launches builds every launch's meta with enable_fp_fusion=False",
    ("compiler/index_copy_strided.py", "meta"): "_launch builds its meta with enable_fp_fusion=False",
}

# (file, the subscripted callee): subscript calls that are not Triton launches
NOT_TRITON = {
    ("compiler/gather_native.py", "_numba_kernels()"): "numba CPU kernel tuple",
    ("compiler/conv_bwd.py", "d"): "the C launch of a binary compiled by self.fn[...] (pinned) in _Run, in the lean launch's form",
    ("compiler/conv_bwd.py", "o"): "the C launch of a binary compiled by self.fn[...] (pinned) in _Run, in Triton 3.6's spread form",
    ("compiler/lower.py", "rules or RULES"): "lowering rule table (or the caller's own)",
    ("compiler/runtime.py", "iref.IMPLS"): "reference implementation table",
    ("kernel/compiler.py", "make_launch(c)"): "tuple of Python closures",
    ("kernel/graph.py", "t.attrs"): "attribute dict holding a Python function",
    ("kernel/metal_backend.py", "self.brk"): "source text hook table (Metal)",
    ("kernel/roundonce.py", "ALGORITHMS"): "Python algorithm table",
    ("kernel/triton_backend.py", "brk"): "source text hook table (code generation)",
    ("kernel/triton_backend.py", "self.opts['_break']"): "source text hook table (code generation)",
    ("runtime/graphs.py", "_SCREEN"): "the host read screen class, a dispatch mode constructor",
    ("runtime/graphs.py", "spec"): "a pytree spec's sequence constructor",
    ("kvquant/__init__.py", "IMPLS"): "implementation table",
    ("tpu/same_bits.py", "CASES"): "JAX case table of the TPU same_bits path (the module names triton only in comments)",
    ("certs/links.py", "LINKS"): "certificate link table of Python functions (the module names triton only in a helper name)",
}


def _launches():
    found = []
    for d, _, files in os.walk(SRC):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(d, f)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            if "triton" not in src:
                continue
            rel = os.path.relpath(path, SRC).replace(os.sep, "/")
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript):
                    found.append((rel, n))
    return found


def test_every_triton_launch_pins_fp_fusion_off():
    bad, used_pinned, used_not = [], set(), set()
    for rel, call in _launches():
        callee = ast.unparse(call.func.value)
        if (rel, callee) in NOT_TRITON:
            used_not.add((rel, callee))
            continue
        named = [k for k in call.keywords if k.arg == "enable_fp_fusion"]
        if named:
            v = named[0].value
            if not (isinstance(v, ast.Constant) and v.value is False):
                bad.append(f"{rel}:{call.lineno} {callee}: enable_fp_fusion={ast.unparse(v)}, not False")
            continue
        stars = [ast.unparse(k.value) for k in call.keywords if k.arg is None]
        hits = [(rel, s) for s in stars if (rel, s) in PINNED]
        if hits:
            used_pinned.update(hits)
            continue
        bad.append(f"{rel}:{call.lineno} {callee}[...]: no enable_fp_fusion=False")
    assert not bad, "Triton launches without the fusion pin:\n" + "\n".join(bad)
    assert used_pinned == set(PINNED), f"stale PINNED entries: {set(PINNED) - used_pinned}"
    assert used_not == set(NOT_TRITON), f"stale NOT_TRITON entries: {set(NOT_TRITON) - used_not}"


def test_the_lint_catches_an_unpinned_launch(tmp_path, monkeypatch):
    pkg = tmp_path / "truestar"
    pkg.mkdir()
    (pkg / "k.py").write_text("import triton\n\ndef go(x):\n    _k[(1,)](x, BLOCK=4)\n", encoding="utf-8")
    monkeypatch.setitem(globals(), "SRC", str(pkg))
    with pytest.raises(AssertionError, match=r"k.py:4 _k"):
        test_every_triton_launch_pins_fp_fusion_off()


def test_fingerprint_records_the_pin_the_launches_use(monkeypatch):
    import importlib
    compare = importlib.import_module("truestar.fingerprint.compare")
    run = importlib.import_module("truestar.fingerprint.run")
    from truestar.kernel import triton_backend as tb
    env = run._fp_fusion()
    assert env["enable_fp_fusion"] is tb.FP_FUSION is False
    assert tb._no_fusion(None, {"BLOCK": 4}) == {"BLOCK": 4, "enable_fp_fusion": False}
    try:
        from triton import knobs
    except ImportError:
        assert env["triton_default_fp_fusion"] is None
    else:
        assert env["triton_default_fp_fusion"] is bool(knobs.language.default_fp_fusion)
    # read, not assumed: a backend that pinned it on would be recorded as on
    monkeypatch.setattr(tb, "FP_FUSION", True)
    assert run._fp_fusion()["enable_fp_fusion"] is True
    assert {"enable_fp_fusion", "triton_default_fp_fusion"} <= set(compare.ENV_KEYS)


def test_fingerprint_records_the_fpstrict_hook_state(monkeypatch):
    """Whether the PTX stage hook that scalarizes packed float32 instructions (truestar/fpstrict.py)
    is installed decides the bits of a fusion free launch from sm_100 on, so a fingerprint says so:
    True, False (a Triton without the stage hook, or a hook replaced by somebody else) or None
    (no Triton), with the rewrite's key."""
    import importlib
    compare = importlib.import_module("truestar.fingerprint.compare")
    run = importlib.import_module("truestar.fingerprint.run")
    from truestar import fpstrict
    env = run._fp_fusion()
    assert env["fpstrict_key"] == fpstrict.KEY
    try:
        import triton  # noqa: F401
    except ImportError:
        assert env["fpstrict_hook"] is None
    else:
        assert env["fpstrict_hook"] is fpstrict.installed()
        from triton import knobs
        if hasattr(knobs.runtime, "add_stages_inspection_hook"):
            assert env["fpstrict_hook"] is True        # the package installs it when Triton is imported
            # read, not assumed: a hook somebody replaced is recorded as not installed
            monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", None)
            assert run._fp_fusion()["fpstrict_hook"] is False
    assert {"fpstrict_hook", "fpstrict_key"} <= set(compare.ENV_KEYS)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (the launches are built for a CUDA tensor)")
@pytest.mark.parametrize("rows", [2, 40])
@pytest.mark.parametrize("fused,n", [("1", 1), ("0", 2)])
def test_the_native_index_copy_launches_carry_the_pin(rows, fused, n, monkeypatch):
    """The PINNED entry for gather_native's ``**meta``: every launch of a native index_copy passes
    enable_fp_fusion=False, the fused check and copy kernel (one launch, the default) and the two
    launch path (gather_native.INDEX_COPY_FUSED off: the one row check, or the many row one, and the copy)."""
    pytest.importorskip("triton")
    from truestar.compiler import gather_native as GN
    monkeypatch.setattr("truestar.compiler.gather_native.INDEX_COPY_FUSED", fused != "0")
    x = torch.zeros(64, 8, device="cuda")
    i = torch.arange(rows, device="cuda")
    _, launches = GN._index_copy_launches(x, 0, i, torch.ones(rows, 8, device="cuda"))
    assert len(launches) == n and all(meta.get("enable_fp_fusion") is False for *_, meta in launches)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (the launch is built for a CUDA tensor)")
def test_the_strided_index_copy_launch_carries_the_pin():
    """The PINNED entry for index_copy_strided's ``**meta``: its one launch passes enable_fp_fusion=False."""
    pytest.importorskip("triton")
    from truestar.compiler import index_copy_strided as ICS
    x = torch.zeros(2, 3, 16, 8, device="cuda")
    src = torch.ones(2, 1, 5, 8, device="cuda")[:, :, :3].transpose(1, 2)      # strided [2, 3, 1, 8]
    i = torch.tensor([4], device="cuda")
    pl = ICS.plan(x, 2, i, src)
    assert pl is not None
    *_, meta = ICS._launch(x, 2, i, src, pl, torch.zeros(1, dtype=torch.int8, device="cuda"))
    assert meta.get("enable_fp_fusion") is False
