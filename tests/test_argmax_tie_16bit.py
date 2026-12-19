"""SEM-ARGMAX-6: the argmax of a 16 bit program is judged by value within a proven band.

Two logits float64 tells apart can be equal after bfloat16 rounding; the kernel then returns the
first of them (SEM-ARGMAX-2) and the end to end check accepts it, named as a near tie, when its
float64 value lies within half a bfloat16 step plus the producing kernel's error bound of the
float64 maximum. An index outside that band is refused with the rule in the message. A float32
program is unchanged (the noise verdict).
"""
import warnings

import pytest
import torch

from truestar.compiler import ProgramMismatchError, compile_program
from truestar.compiler import runtime as R
from truestar.ir.core import Builder


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
C = 4


def _program():
    """logits = x @ W, W stacking two identities, so logits[:, c] = x[:, c] + x[:, C + c]; then the
    argmax of each row. Every input is exact in bfloat16; the sums are not."""
    b = Builder("argmax16")
    x = b.input("x", torch.float32, ("B", 2 * C))
    w = torch.cat([torch.eye(C), torch.eye(C)], 0)
    logits = b.op("matmul", x, b.param("w", w))
    return b.build([b.op("argmax", logits, dim=1)])


def _inputs():
    x = torch.zeros(3, 2 * C)
    # row 0: columns 0, 1 and 2 are 2.1806640625, 2.1884765625 and 2.1943359375 in float64 (the
    # last is the float64 maximum); all three round to 2.1875 in bfloat16, column 3 is far below
    x[0, :C] = 2.0
    x[0, C:] = torch.tensor([0.1806640625, 0.1884765625, 0.1943359375, -1.0])
    # rows 1 and 2: clear winners (columns 3 and 1)
    x[1, :C] = torch.tensor([0.5, -1.0, 0.25, 3.0])
    x[2, :C] = torch.tensor([-2.0, 4.0, 1.0, 0.0])
    assert torch.equal(x, x.to(torch.bfloat16).float())
    return [x]


def test_the_case_is_a_bfloat16_tie():
    x = _inputs()[0].double()
    logits = x[:, :C] + x[:, C:]
    assert int(logits[0].argmax()) == 2
    assert torch.equal(logits[0, :3].to(torch.bfloat16).float(), torch.full((3,), 2.1875))


@pytest.mark.parametrize("device", DEVICES)
def test_ties_after_bfloat16_rounding_give_the_first_index_and_are_accepted(device):
    cp = compile_program(_program(), device, "bfloat16")
    with pytest.warns(R.NearTieWarning, match="SEM-ARGMAX-6"):
        out = cp([t.to(device) for t in _inputs()])
    out = out[0] if isinstance(out, (list, tuple)) else out
    # the documented first index among the values equal after rounding, on the CPU and on the GPU
    assert out.cpu().tolist() == [0, 3, 1]
    [tie] = cp.near_ties
    assert tie["op"] == "argmax" and tie["at"] == [0] and tie["near"] and tie["tie_rule"]
    assert tie["short"] <= tie["band"]


def test_float32_is_unchanged():
    cp = compile_program(_program(), "cpu", "float32")
    with warnings.catch_warnings():
        warnings.simplefilter("error", R.NearTieWarning)
        out = cp(_inputs())
    out = out[0] if isinstance(out, (list, tuple)) else out
    assert out.tolist() == [2, 3, 1] and not cp.near_ties


def _flipped_program():
    """logits [B, C] by a checked matmul, a transpose (a layout step, not region checked) whose rows a
    test reverses, then eye @ that (a checked matmul) and the argmax over dim 0."""
    b = Builder("argmax16_wiring")
    x = b.input("x", torch.float32, ("B", 2 * C))
    logits = b.op("matmul", x, b.param("w", torch.cat([torch.eye(C), torch.eye(C)], 0)))
    t = b.op("permute", logits, dims=[1, 0])
    z = b.op("matmul", b.param("e", torch.eye(C)), t)
    return b.build([b.op("argmax", z, dim=0)])


@pytest.mark.parametrize("device", DEVICES)
def test_an_index_outside_the_band_is_refused_with_the_rule(device):
    cp = compile_program(_flipped_program(), device, "bfloat16")
    step = next(s for s in cp.plan.steps if s.kind == "layout" and s.nodes[0].op == "permute")
    real = step.fn
    step.fn = lambda attrs, args, shape: real(attrs, [args[0].flip(1)], shape)   # columns reversed
    with pytest.raises(ProgramMismatchError, match="SEM-ARGMAX-6") as e:
        cp([t.to(device) for t in _inputs()])
    msg = str(e.value)
    assert "proven band" in msg and "first index wins" in msg


def test_half_step():
    t = torch.tensor([2.18, 1.0, 0.0, 3.0e-40], dtype=torch.float64)
    h = R._half_step(t, torch.bfloat16)
    assert h[0] == 2.0 ** -7 and h[1] == 2.0 ** -8 and h[2] == 2.0 ** -134 and h[3] == 2.0 ** -134
    h = R._half_step(torch.tensor([1.0, 0.0], dtype=torch.float64), torch.float16)
    assert h[0] == 2.0 ** -11 and h[1] == 2.0 ** -25
    assert R._half_step(t, torch.float32).eq(0).all()
