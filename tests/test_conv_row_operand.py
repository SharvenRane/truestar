"""A tap mode conv addresses its A tile per tile row (triton_conv.ROW_OPERAND, _row_operand_dim).

Before 2026-12-06 every K step of the implicit GEMM computed the A tile's address and padding mask
for each of its BM x BK elements. The row path computes them once per tile row and adds the
contiguous channel block: resnet18's layer 4 3 x 3 conv (bfloat16, batch 32, L40S) 97.8 us before,
83.7 us after on the same tile. The same elements are read, the same ones are zero and the dot
runs in the same order, so the result has the bits of the former path; the CUDA tests compare them.
"""

import os
import tempfile

import pytest
import torch

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_convrow_"))

from truestar.compiler import compile_program  # noqa: E402
from truestar.ir.core import Builder  # noqa: E402
from truestar.kernel import compiler as kc  # noqa: E402
from truestar.kernel import triton_conv as tc  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _has_gpu(), reason="the implicit GEMM conv is a CUDA kernel")

# (C, O, H, stride, padding, kernel, dtype, symbolic batch): channels last copies (a small image, a
# strided wide input), an NCHW input read in place, a 1 x 1 conv, float32, a fixed batch
CASES = {
    "small_cl": (64, 32, 7, 1, 1, 3, torch.bfloat16, True),
    "strided_cl": (128, 16, 12, 2, 1, 3, torch.bfloat16, True),
    "nchw": (32, 48, 20, 1, 1, 3, torch.bfloat16, True),
    "one_by_one": (64, 32, 9, 1, 0, 1, torch.bfloat16, True),
    "f32": (32, 16, 7, 1, 1, 3, torch.float32, True),
    "fixed": (48, 32, 10, 1, 2, 5, torch.bfloat16, False),
}


def _prog(C, O, H, S, P, KS, dt, sym):
    b = Builder("conv_row_operand")
    x = b.input("x", dt, ("B" if sym else 4, C, H, H))
    w = b.input("w", dt, (O, C, KS, KS))
    return b.build([b.op("conv2d", x, w, None, stride=S, padding=P, dilation=1, groups=1)])


def _conv_sources(cp):
    out = []
    for _, s in cp.plan.all_steps():
        ck = getattr(s, "ck", None)
        if ck is not None and getattr(ck.art, "plan", None) is not None and ck.art.plan.kind == "conv":
            out.append(ck.source)
    return out


def _compile(prog, name, rows, monkeypatch):
    monkeypatch.setattr(tc, "ROW_OPERAND", rows)
    kc.clear_memory_cache()
    return compile_program(prog, "cuda", name)


@gpu
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_conv_reads_its_a_tile_per_row_with_the_bits_of_the_element_path(case, monkeypatch):
    """Fails before: triton_conv has no ROW_OPERAND (and the A load is masked per element)."""
    C, O, H, S, P, KS, dt, sym = CASES[case]
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    prog = _prog(C, O, H, S, P, KS, dt, sym)
    name = "bfloat16" if dt == torch.bfloat16 else "float32"
    g = torch.Generator().manual_seed(1)
    batches = (3, 8) if sym else (4,)
    ins = [[torch.randn(n, C, H, H, generator=g).to(dt).cuda(),
            (torch.randn(O, C, KS, KS, generator=g) / 30).to(dt).cuda()] for n in batches]
    old = _compile(prog, name, False, monkeypatch)
    src_old = _conv_sources(old)
    want = [old(i)[0] for i in ins]
    new = _compile(prog, name, True, monkeypatch)
    src_new = _conv_sources(new)
    assert src_old and src_new
    assert not any("mask=(rv" in s for s in src_old)
    assert all("mask=(rv" in s for s in src_new), src_new[0]
    for i, ref in zip(ins, want):
        got = new(i)[0]
        assert got.dtype == ref.dtype
        assert torch.equal(got.view(torch.int16) if dt == torch.bfloat16 else got.view(torch.int32),
                           ref.view(torch.int16) if dt == torch.bfloat16 else ref.view(torch.int32))
        r64 = torch.nn.functional.conv2d(i[0].double(), i[1].double(), stride=S, padding=P)
        assert torch.allclose(got.double(), r64, rtol=2e-2, atol=2e-2)
