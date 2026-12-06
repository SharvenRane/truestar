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


def _oom_in_graph_copies(monkeypatch):
    """torch.Tensor.clone raises CUDA out of memory when the graph module keeps copies for a
    recording (GraphedProgram._keep_updated / _replay_kept; before 2026-12-01 _first, _ring_add and
    _adopt cloned directly), and nowhere else."""
    import sys
    real = torch.Tensor.clone

    def clone(self, *a, **k):
        names = ("_keep_updated", "_replay_kept", "_first", "_ring_add", "_adopt")
        f = sys._getframe(1)
        for g in (f, f.f_back):     # Python before 3.12 runs a comprehension in a frame of its own
            if g is not None and g.f_globals.get("__name__") == "truestar.compiler.graphs" and \
                    g.f_code.co_name in names:
                raise torch.cuda.OutOfMemoryError("planted: CUDA out of memory")
        return real(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "clone", clone)


def test_auto_graph_without_room_for_its_copies_stays_on_ordinary_calls(monkeypatch):
    """2026-12-01 (tests/test_memory_rows.py): the copies an automatic recording of a state updating
    call keeps ran a capped AdamW step out of GPU memory on its second call."""
    cp = compile_program(_program(), "cuda", "float32")
    x = torch.randn(4, 8, device="cuda")
    s = torch.zeros(4, 8, device="cuda")
    cp([x, s], update={1: 1})                             # ordinary, verified
    want = x.clone()                                      # the state after k calls: x added k times
    _oom_in_graph_copies(monkeypatch)
    for _ in range(3):
        outs = cp([x, s], update={1: 1})
        want += x
        assert torch.equal(s, want) and torch.equal(outs[0], x * 2.0)
    assert cp.auto_graph_replays == 0
    assert any("do not fit on the GPU" in v for v in cp.auto_graph_refusals.values())


def test_a_ring_slot_without_room_replays_the_recording_once(monkeypatch):
    """Making an output slot (or a bound recording) keeps copies of one replay; without room for them
    the replay's writes are undone and the call replays the recording as before, once."""
    cp = compile_program(_program(), "cuda", "float32")
    x = torch.randn(4, 8, device="cuda")
    s = torch.zeros(4, 8, device="cuda")
    cp([x, s], update={1: 1})
    cp([x, s], update={1: 1})                             # recorded
    want = x + x                                          # the state after k calls: x added k times
    assert torch.equal(s, want)
    _oom_in_graph_copies(monkeypatch)
    for _ in range(4):
        outs = cp([x, s], update={1: 1})
        want += x
        assert torch.equal(s, want) and torch.equal(outs[0], x * 2.0)
    gp = next(iter(cp._autos.values()))
    assert gp.ring_slots == 0 and any("do not fit on the GPU" in r for r in gp.ring_refusals)
