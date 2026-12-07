"""The copies of a CUDA graph's inputs and output slots (compiler/graphs.py ``_copy_all``).

torch's foreach copy gives a large tensor few blocks (one per 65536 elements): the output slot copy
of the gapinfer MLP's 512 x 1024 float32 output took 10.4 us of every replay where a plain copy takes
2.9 (L40S, 1500 MHz). A tensor of COPY_OWN_BYTES or more now gets a copy of its own; the smaller ones
still share one foreach launch. The values (and so the bits) are the same either way.
"""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import graphs as G


class _Count:
    def __init__(self, monkeypatch):
        self.calls = []
        real = torch._foreach_copy_

        def counted(dsts, srcs, *a, **k):
            self.calls.append([s.numel() * s.element_size() for s in srcs])
            return real(dsts, srcs, *a, **k)
        monkeypatch.setattr(torch, "_foreach_copy_", counted)


def test_copy_all_routes_large_tensors_to_their_own_copy(monkeypatch):
    c = _Count(monkeypatch)
    big = [torch.randn(256, 128) for _ in range(2)]          # 128 KiB each
    small = [torch.randn(8, 8) for _ in range(3)]
    srcs = big + small
    dsts = [torch.empty_like(s) for s in srcs]
    G._copy_all(dsts, srcs)
    assert all(torch.equal(d, s) for d, s in zip(dsts, srcs))
    assert c.calls == [[256] * 3]          # one foreach launch, the small tensors only


def test_copy_all_one_small_tensor_is_a_plain_copy(monkeypatch):
    c = _Count(monkeypatch)
    s = torch.randn(4, 4)
    d = torch.empty_like(s)
    G._copy_all([d], [s])
    assert torch.equal(d, s) and c.calls == []


class Lin(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(64, 256)

    def forward(self, x):
        return torch.relu(self.l(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_output_slot_of_a_large_output_takes_no_foreach_copy(monkeypatch):
    """A 128 x 256 float32 output (128 KiB): its ring slot copy is a copy of its own, and every
    replay is bitwise the ordinary call (graphs off)."""
    torch.manual_seed(0)
    m = Lin().double().eval()
    prog = ir.import_module(m, (torch.randn(128, 64, dtype=torch.float64),))
    plain = compile_program(prog, "cuda", "float32", graphs="off")
    cp = compile_program(prog, "cuda", "float32")
    x = torch.randn(128, 64, device="cuda")
    ref = plain([x])[0].clone()
    c = _Count(monkeypatch)
    outs = []
    for _ in range(8):
        o = cp([x])[0]
        outs.append(o.clone())
    gp = next(iter(cp._autos.values()))
    assert gp.replays > 0
    assert all(torch.equal(o, ref) for o in outs)
    assert not any(n >= 64 << 10 for call in c.calls for n in call), c.calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_copied_input_of_a_large_input_takes_no_foreach_copy(monkeypatch):
    """A graph that copies its 256 x 64 float32 input (64 KiB, a fresh tensor every call, adoption
    off): the copy into the graph's buffer is a copy of its own, and every replay is bitwise the
    ordinary call."""
    torch.manual_seed(0)
    m = Lin().double().eval()
    prog = ir.import_module(m, (torch.randn(256, 64, dtype=torch.float64),))
    plain = compile_program(prog, "cuda", "float32", graphs="off")
    cp = compile_program(prog, "cuda", "float32")
    g = cp.graphed(adopt=False)
    c = _Count(monkeypatch)
    for _ in range(4):
        x = torch.randn(256, 64, device="cuda")
        assert torch.equal(g([x])[0], plain([x])[0])
    assert g.replays > 0
    assert not any(n >= 64 << 10 for call in c.calls for n in call), c.calls
