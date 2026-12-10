"""The split K merge fused into the main kernel (kernel/triton_backend.py, gen_contraction FUSE,
splitk_tickets; triton_backend.SPLITK_MERGE).

A decode row contraction splits along its K chunks; the last program of each output tile to store
its partials adds them in the fixed order and runs the epilogue, instead of a second kernel
(kern_splitk). What must hold: the same bits as the two kernel form, call after call (the tickets
go back to zero), graphed and not, and no kern_splitk launch with the merge on.
"""

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2048, 2048, bias=False)
        self.b = nn.Linear(2048, 5632, bias=True)
        self.c = nn.Linear(5632, 2048, bias=False)

    def forward(self, x):
        return self.c(torch.relu(self.b(self.a(x)))) + x


def _compile(monkeypatch, merge: str, dtype: str):
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as kc
    from truestar.ir import sibling_linear as SL
    from truestar.kernel import triton_backend as TB
    monkeypatch.setattr(TB, "SPLITK_MERGE", merge != "0")
    monkeypatch.setattr(SL, "ENABLED", False)
    kc.clear_memory_cache()
    torch.manual_seed(0)
    prog = ir.import_module(Proj().eval(), (torch.randn(4, 1, 2048),), name="splitk_proj")
    return compile_program(prog, "cuda", dtype)


def _kernels(fn):
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return [e.name for e in p.events() if e.device_type.name == "CUDA"]


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_the_fused_merge_gives_the_two_kernel_bits_call_after_call(monkeypatch, dtype):
    # FOLDED_TILE's 16 x 64 tile, which splits along K at 4 rows (DECODE_TILE gives enough tiles to
    # run one program per tile, so nothing would merge)
    from truestar.kernel import triton_backend as tb
    monkeypatch.setattr(tb, "DECODE_TILE", None)
    g = torch.Generator(device="cuda").manual_seed(3)
    xs = [torch.randn(4, 1, 2048, device="cuda", generator=g).to(getattr(torch, dtype)) for _ in range(4)]
    two = _compile(monkeypatch, "0", dtype)
    want = [two([x])[0].clone() for x in xs]
    assert any("kern_splitk" in k for k in _kernels(lambda: two([xs[0]])))
    one = _compile(monkeypatch, "1", dtype)
    for _ in range(3):              # the tickets are back at zero after every launch
        for x, w in zip(xs, want):
            assert torch.equal(one([x])[0].view(torch.uint8), w.view(torch.uint8))
    names = _kernels(lambda: one([xs[0]]))
    assert not any("kern_splitk" in k for k in names), names
    gp = one.graphed()
    for _ in range(3):
        for x, w in zip(xs, want):
            assert torch.equal(gp([x])[0].view(torch.uint8), w.view(torch.uint8))


def test_the_merge_is_a_module_flag_not_an_environment_switch():
    from truestar import switches as sw
    from truestar.kernel import triton_backend as TB
    assert TB.SPLITK_MERGE is True and TB.splitk_merge_on()
    assert "TRUESTAR_SPLITK_MERGE" not in sw.SWITCHES
