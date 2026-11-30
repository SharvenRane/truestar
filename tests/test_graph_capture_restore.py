"""CMP-01: a failure while recording a CUDA graph leaves the bound inputs as the verified call left them.

The recording replays the step from the state before the verified call, so an update= input is
rolled back during capture. Only two refusal types used to put the verified state back; any other
exception (out of memory, a driver error) left the caller's tensors one step behind.
"""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler.graphs import GraphedProgram

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Accumulate(nn.Module):
    def forward(self, x, s):
        return x * 2.0, s + x


def _program():
    x = torch.randn(4, 8, dtype=torch.float64)
    return ir.import_module(Accumulate(), (x, torch.zeros(4, 8, dtype=torch.float64)))


def _planted(monkeypatch, exc):
    real = GraphedProgram._capture

    def capture(self, key, inputs, outs, before, after):
        for i, v in before.items():           # what the real recording does first
            inputs[i].copy_(v)
        raise exc

    monkeypatch.setattr(GraphedProgram, "_capture", capture)
    return real


@pytest.mark.parametrize("exc", [RuntimeError("planted driver failure"), MemoryError("planted out of memory")])
def test_graphed_update_restores_after_any_capture_failure(monkeypatch, exc):
    cp = compile_program(_program(), "cuda", "float32")
    g = cp.graphed(update={1: 1})
    x = torch.randn(4, 8, device="cuda")
    s = torch.zeros(4, 8, device="cuda")
    _planted(monkeypatch, exc)
    with pytest.raises(type(exc)) as e:
        g([x, s])
    assert torch.equal(s, x)                              # the verified call's write, not the rollback
    outs = e.value.ordinary_outputs
    assert torch.equal(outs[0], x * 2.0) and outs[1] is s


def test_auto_graph_falls_back_to_the_ordinary_outputs(monkeypatch):
    cp = compile_program(_program(), "cuda", "float32")
    x = torch.randn(4, 8, device="cuda")
    s = torch.zeros(4, 8, device="cuda")
    cp([x, s], update={1: 1})                             # ordinary
    _planted(monkeypatch, RuntimeError("planted driver failure"))
    outs = cp([x, s], update={1: 1})                      # the recording fails: ordinary outputs
    assert torch.equal(s, 2 * x) and torch.equal(outs[0], x * 2.0)
    assert any("recording failed" in v for v in cp.auto_graph_refusals.values())
    cp([x, s], update={1: 1})                             # that signature stays ordinary
    assert torch.equal(s, 3 * x) and cp.auto_graph_replays == 0
