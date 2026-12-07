"""A conv of a symbolic batch (a training step compiled for any batch size) reads a small image, or a
strided spatial conv's wide input, from a channels last copy, as a conv of a fixed batch does
(conv_rules.small_image, channels_last_input). Before 2026-12-06 any symbolic size left the input
read NCHW in place. The copy moves no bit: the same values, summed in the same order."""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_convcl_"))

from truestar.compiler import compile_program, conv_rules  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.kernel.ir import Sym  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


def test_a_symbolic_batch_keeps_the_channels_last_rules():
    """No GPU needed. Fails before: a symbolic batch made small_image and channels_last_input
    false."""
    B = Sym("B")
    assert conv_rules.small_image((B, 512, 7, 7))
    assert conv_rules.small_image((32, 512, 7, 7))
    assert not conv_rules.small_image((B, 64, 56, 56))
    assert not conv_rules.small_image((B, Sym("C"), 7, 7))       # the channels are a sum's length
    assert not conv_rules.small_image((B, 512, Sym("H"), 7))
    assert conv_rules.channels_last_input((B, 128, 28, 28), (2, 2), 9)
    assert not conv_rules.channels_last_input((B, 64, 56, 56), (2, 2), 9)
    assert not conv_rules.channels_last_input((B, 128, 28, 28), (2, 2), 1)


CASES = {"small": (64, 32, 7, 1, torch.bfloat16), "small_f32": (64, 32, 7, 1, torch.float32),
         "strided": (128, 16, 12, 2, torch.bfloat16)}


@pytest.mark.skipif(not _has_gpu(), reason="the channels last copy is a CUDA lowering")
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_symbolic_batch_conv_reads_channels_last_with_the_same_bits(case, monkeypatch):
    """Fails before: no copy (the kernel count is the same as reading in place). After: one copy
    kernel more and the bits of the in place read, at two batch sizes."""
    C, O, H, S, dt = CASES[case]
    b = Builder("conv_cl_batch")
    x = b.input("x", dt, ("B", C, H, H))
    w = b.input("w", dt, (O, C, 3, 3))
    prog = b.build([b.op("conv2d", x, w, None, stride=S, padding=1, dilation=1, groups=1)])
    name = "bfloat16" if dt == torch.bfloat16 else "float32"
    g = torch.Generator().manual_seed(0)
    ins = [[torch.randn(n, C, H, H, generator=g).to(dt).cuda(), (torch.randn(O, C, 3, 3, generator=g) / 30).to(dt).cuda()]
           for n in (3, 8)]
    old = conv_rules._fixed_image
    monkeypatch.setattr(conv_rules, "_fixed_image", lambda shape: all(isinstance(d, int) for d in shape) and old(shape))
    inplace = compile_program(prog, "cuda", name)
    want = [inplace(i)[0] for i in ins]
    monkeypatch.setattr(conv_rules, "_fixed_image", old)
    cl = compile_program(prog, "cuda", name)
    assert cl.num_kernels == inplace.num_kernels + 1
    for i, ref in zip(ins, want):
        got = cl(i)[0]
        assert torch.equal(got.float(), ref.float()) and got.dtype == ref.dtype
