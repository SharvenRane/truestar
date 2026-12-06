"""A ProgramMismatchError names the op, the value's shape and dtype, the first divergent element with the
device's and float64's numbers, how many elements are over the bar, and a fix hint."""
import math

import pytest
import torch

from truestar import ir
from truestar.compiler import compile_program

from truestar.compiler.runtime import ProgramMismatchError

F32 = torch.float32


def _wrong_triu(monkeypatch):
    """triu that keeps the diagonal below: a planted compiler bug in one rule."""
    from truestar.compiler import lower
    orig = lower.RULES["triu"]

    def wrong(L, node):
        node.attrs["diagonal"] = node.attrs.get("diagonal", 0) - 1
        try:
            return orig(L, node)
        finally:
            node.attrs["diagonal"] += 1
    monkeypatch.setitem(lower.RULES, "triu", wrong)


def test_a_region_mismatch_names_shape_dtype_first_element_and_a_fix(monkeypatch):
    _wrong_triu(monkeypatch)
    b = ir.Builder("bad_triu")
    x = b.input("x", F32, (4, 5))
    prog = b.build([b.op("triu", b.op("mul", x, x), diagonal=0)])
    xv = torch.arange(1.0, 21.0).reshape(4, 5)
    cp = compile_program(prog, "cpu", "float32")
    with pytest.raises(ProgramMismatchError) as ei:
        cp([xv])
    e, text = ei.value, str(ei.value)
    d = e.divergence
    assert d is not None and d["shape"] == [4, 5] and d["dtype"] == "float32"
    # the planted rule keeps the first subdiagonal: [1, 0], [2, 1], [3, 2] are x*x instead of 0
    assert d["first"]["index"] == [1, 0]
    assert d["first"]["got"] == 36.0 and d["first"]["want"] == 0.0
    assert d["over"] == 3 and d["numel"] == 20
    assert "first divergent element [1, 0] (row major): got 36, float64 0" in text
    assert "3 of 20 elements over the bar" in text
    assert "[4, 5] float32" in text
    assert e.op == "triu" and "op: triu" in text
    assert "\n  fix: " in text and e.hint.startswith("fix: ")
    assert text.rstrip().endswith("only to debug.") or "The result was not returned" in text.splitlines()[-1]


def test_first_divergence_nan_and_integers():
    from truestar.kernel import diverge
    out = torch.tensor([[1.0, 2.0], [3.0, 0.0]])
    ref = torch.tensor([[1.0, 2.0], [3.0, math.nan]], dtype=torch.float64)
    d = diverge.first_divergence(out, ref, 1e-5)
    assert d["first"]["index"] == [1, 1] and math.isinf(d["first"]["error"]) and d["over"] == 1
    assert "NaN or infinity" in diverge.fix_hint("region", d, "relu")
    i = diverge.first_divergence(torch.tensor([0, 1, 2, 3]), torch.tensor([0, 1, 3, 2]), 0.0)
    assert i["first"]["index"] == [2] and i["worst"]["index"] == [2] and i["over"] == 2
    assert diverge.first_divergence(out, out.double(), 1e-5) is None      # nothing over the bar


def test_first_divergence_scans_in_chunks(monkeypatch):
    from truestar.kernel import diverge
    monkeypatch.setattr(diverge, "CHUNK", 7)
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(5, 11, generator=g, dtype=torch.float64)
    ref[3, 4], ref[4, 10] = 2.0, -3.0
    out = ref.to(F32).clone()
    out[3, 4] = 2.0 * (1 + 1e-3)          # planted: relative error 1e-3
    out[4, 10] = -3.0 * (1 + 1e-1)        # the worst (1e-1), later in row major order
    d = diverge.first_divergence(out, ref, 1e-5)
    assert d["first"]["index"] == [3, 4] and d["worst"]["index"] == [4, 10] and d["over"] == 2


def test_a_kernel_mismatch_names_the_first_divergent_element_and_a_fix():
    """The kernel level check (a broken code generator: exp scaled by 0.97 on the CPU backend) names the
    output's shape and dtype and its first divergent element in the KernelMismatchError, which the
    ProgramMismatchError (stage kernel) carries as its cause, and both end with a fix line."""
    from truestar.kernel.verify import KernelMismatchError
    b = ir.Builder("softmax_kernel")
    x = b.input("x", F32, (5, 8))
    prog = b.build([b.op("softmax", b.op("mul", x, x), dim=-1)])
    xv = torch.linspace(-1.0, 1.0, 40).reshape(5, 8)
    cp = compile_program(prog, "cpu", _break={"exp": lambda v: f"math.exp(({v}) * 0.97)"})
    with pytest.raises(ProgramMismatchError) as ei:
        cp([xv])
    e = ei.value
    assert e.stage == "kernel" and "\n  fix: " in str(e)
    cause = e.__cause__
    assert isinstance(cause, KernelMismatchError)
    text = str(cause)
    assert "first divergent element [" in text and "(row major): got " in text and ", float64 " in text
    assert " float32: first divergent element" in text and "\n  fix: " in text   # the kernel output's own layout
