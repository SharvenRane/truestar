"""Strict rounding of Triton launches on GPUs with packed float32 instructions (truestar/fpstrict.py).

From sm_100 on LLVM packs two float32 values into one register and ptxas contracts a packed
multiply into the packed add after it, in spite of enable_fp_fusion=False. The PTX stage hook
rewrites the packed add, sub and mul into scalar round to nearest instructions.
"""

import os
import subprocess
import sys
import warnings

import pytest
import torch

from truestar import fpstrict

PTX = """\
	mov.b64 	%rd12, {%r1, %r6};
	mov.b64 	%rd13, {%r4, %r8};
	mul.rn.f32x2 	%rd14, %rd12, %rd13;
	mov.b64 	{_, %r19}, %rd14;
	mov.b64 	%rd18, {%r19, %r20};
	add.rn.f32x2 	%rd19, %rd14, %rd18;
	sub.f32x2 	%rd20, %rd19, %rd14; // a comment
	fma.rn.f32x2 	%rd21, %rd12, %rd13, %rd20;
	mul.rn.f32 	%r30, %r1, %r4;
"""


def test_packed_add_sub_mul_become_scalar_round_to_nearest_instructions():
    out = fpstrict.scalarize(PTX)
    lines = [ln.strip() for ln in out.split("\n")]
    assert not [ln for ln in lines if "f32x2" in ln and not ln.startswith("fma")]
    assert "fma.rn.f32x2 \t%rd21, %rd12, %rd13, %rd20;" in lines          # a spelled fma stays
    assert "mul.rn.f32 \t%r30, %r1, %r4;" in lines                        # scalar code is untouched
    i = lines.index("mov.b64 {%tsx0, %tsx1}, %rd12;")
    assert lines[i - 2:i + 6] == ["{", ".reg .b32 %tsx<6>;", "mov.b64 {%tsx0, %tsx1}, %rd12;",
                                  "mov.b64 {%tsx2, %tsx3}, %rd13;", "mul.rn.f32 %tsx4, %tsx0, %tsx2;",
                                  "mul.rn.f32 %tsx5, %tsx1, %tsx3;", "mov.b64 %rd14, {%tsx4, %tsx5};", "}"]
    assert "add.rn.f32 %tsx4, %tsx0, %tsx2;" in lines
    assert "sub.rn.f32 %tsx5, %tsx1, %tsx3;" in lines                     # .rn added where it was missing
    assert fpstrict.scalarize(out) == out
    plain = "\tmul.rn.f32 \t%r30, %r1, %r4;\n\tret;"
    assert fpstrict.scalarize(plain) is plain


def test_an_unknown_packed_form_is_left_and_reported():
    odd = "\t@%p1 mul.rn.f32x2 \t%rd14, %rd12, %rd13;"
    with pytest.warns(RuntimeWarning, match="packed float32"):
        assert fpstrict.scalarize(odd) == odd
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fpstrict.scalarize("\t// mul.rn.f32x2 in a comment\n\tfma.rn.f32x2 \t%rd1, %rd2, %rd3, %rd4;")


def test_the_hook_wraps_only_launches_with_fusion_off_and_keeps_an_earlier_hook(monkeypatch):
    class Opts:
        def __init__(self, fusion):
            self.enable_fp_fusion = fusion

    seen = []

    def earlier(*args):
        if not args:
            return "theirs-", "h-"
        seen.append(args[1])

    monkeypatch.setattr(fpstrict, "_PREV", [earlier])
    assert fpstrict._hook() == ("theirs-" + fpstrict.KEY, "h-" + fpstrict.KEY)
    for fusion, want in ((False, fpstrict.scalarize(PTX)), (True, PTX)):
        stages = {"ptx": lambda src, metadata: PTX, "cubin": None}
        fpstrict._hook(None, stages, Opts(fusion), None, 120)
        assert stages["ptx"](None, {}) == want and seen[-1] is stages
    stages = {"llir": None}                 # a backend without a PTX stage
    fpstrict._hook(None, stages, Opts(False), None, None)
    assert list(stages) == ["llir"]
    monkeypatch.setattr(fpstrict, "_PREV", [None])
    assert fpstrict._hook() == (fpstrict.KEY, fpstrict.KEY)


def test_the_package_installs_the_hook_when_triton_is_imported():
    pytest.importorskip("triton")
    import truestar  # noqa: F401  (its __init__ watches for the Triton import)
    assert fpstrict.install() and fpstrict.installed()
    from triton import knobs
    assert knobs.runtime.add_stages_inspection_hook()[0].endswith(fpstrict.KEY)
    # truestar first, Triton later (the package import loads neither Triton nor torch)
    code = ("import sys, truestar; assert 'triton' not in sys.modules and 'torch' not in sys.modules; "
            "import triton; from truestar import fpstrict; assert fpstrict.installed(); print('ok')")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(truestar.__file__)),
                                                       os.environ.get("PYTHONPATH", "")]))
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert got.stdout.strip() == "ok", got.stderr[-2000:]


def test_a_lookup_of_triton_before_its_import_still_installs_the_hook():
    """importlib.util.find_spec("triton") before the import (torch's has_triton makes that lookup):
    before 2026-11-29 the watch finder left sys.meta_path on the lookup, the spec it returned was
    never loaded, and the import that followed ran without the hook, so every launch in such a
    process compiled with packed float32 contractions. Twice, and with torch imported in between."""
    pytest.importorskip("triton")
    import truestar
    code = ("import sys, importlib.util, truestar; assert 'triton' not in sys.modules; "
            "assert importlib.util.find_spec('triton') is not None; "
            "assert importlib.util.find_spec('triton') is not None; "
            "import torch, triton; from truestar import fpstrict; "
            "assert fpstrict.installed(), 'hook not installed'; "
            "assert not any(type(f).__module__ == 'truestar.fpstrict' for f in sys.meta_path); print('ok')")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(truestar.__file__)),
                                                       os.environ.get("PYTHONPATH", "")]))
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert got.stdout.strip() == "ok", got.stderr[-2000:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_sum_of_two_products_is_not_contracted_on_cuda():
    """q * c + r * s over loaded values: LLVM packs the two products on sm_100 and later, and ptxas
    then gave fma(q, c, r * s) in every element (16181 of 65536 differ from the plain rounding on
    an RTX 5070 Ti) although the launch passes enable_fp_fusion=False. With one multiply and one
    add (never packed) and with the rewrite, each operation is rounded on its own."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    import truestar  # noqa: F401

    @triton.jit
    def two_products(q, r, c, s, o, n, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        m = i < n
        tl.store(o + i, tl.load(q + i, mask=m, other=0.0) * tl.load(c + i, mask=m, other=0.0)
                 + tl.load(r + i, mask=m, other=0.0) * tl.load(s + i, mask=m, other=0.0), mask=m)

    @triton.jit
    def difference(q, r, c, s, o, n, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        m = i < n
        tl.store(o + i, tl.load(q + i, mask=m, other=0.0) * tl.load(c + i, mask=m, other=0.0)
                 - tl.load(r + i, mask=m, other=0.0) * tl.load(s + i, mask=m, other=0.0), mask=m)

    n = 1 << 16
    g = torch.Generator(device="cuda").manual_seed(0)
    q, r, c, s = (torch.randn(n, device="cuda", generator=g) for _ in range(4))
    for kern, want in ((two_products, q * c + r * s), (difference, q * c - r * s)):
        for block in (1, 256, 1024):
            o = torch.empty(n, device="cuda")
            kern[(n // block,)](q, r, c, s, o, n, B=block, enable_fp_fusion=False)
            assert int((o != want).sum()) == 0, (kern.__name__, block)
            ptx = kern.warmup(q, r, c, s, o, n, B=block, enable_fp_fusion=False, grid=(1,)).asm["ptx"]
            assert not [ln for ln in ptx.split("\n") if "f32x2" in ln and "fma" not in ln]
