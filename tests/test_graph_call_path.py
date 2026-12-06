"""The per call host path of a CUDA graph replay (compiler/graphs.py ``GraphedProgram.__call__``
and the automatic graph call, runtime ``_auto_call``): a synced small batch step pays every
microsecond of it (S6 hostpath and gapinfer synced rows, 2026-12-05). A replay does not parse
TRUESTAR_VERIFY again (the parsed mode is kept per text of the variable), and it checks and keys
its inputs in one pass; the behaviour is the same: a change of the variable between calls takes
effect on the next call, and a host tensor is refused with its index."""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import graphs as G
from truestar.compiler import runtime as R

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Two(nn.Module):
    def forward(self, x, y):
        return torch.tanh(x) * 3.0 + y


def _prog():
    return ir.import_module(Two(), (torch.randn(16, 32, dtype=torch.float64), torch.randn(16, 32, dtype=torch.float64)))


def _count_parses(monkeypatch):
    calls = []
    real = R.verify_mode

    def counted(override=None):
        calls.append(override)
        return real(override)
    monkeypatch.setattr(R, "verify_mode", counted)
    G._VM.clear()                       # graphs imports runtime.verify_mode once: take the counted one
    G._VCALL.clear()
    return calls


@pytest.mark.parametrize("outputs", ["static", "ring"])
def test_a_graphed_replay_does_not_parse_the_verify_mode_again(monkeypatch, outputs):
    cp = compile_program(_prog(), "cuda", "float32")
    g = cp.graphed(outputs=outputs)
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    want = (torch.tanh(x) * 3.0 + y)
    for _ in range(3):
        g([x, y])
    calls = _count_parses(monkeypatch)
    for _ in range(20):
        out = g([x, y])
    assert torch.allclose(out[0], want, rtol=1e-5, atol=1e-5)
    assert len(calls) <= 1, f"{len(calls)} parses of TRUESTAR_VERIFY over 20 replays"
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")     # still read on every call
    with pytest.raises(G.HostSyncError):
        g([x, y])
    monkeypatch.delenv("TRUESTAR_VERIFY")
    g([x, y])
    with pytest.raises(G.CaptureError, match="input 1 must be a CUDA tensor"):
        g([x, y.cpu()])


def test_an_automatic_graph_call_does_not_parse_the_verify_mode_again(monkeypatch):
    cp = compile_program(_prog(), "cuda", "float32")
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    ref = cp([x, y])[0].clone()
    for _ in range(4):
        cp([x, y])
    assert cp.auto_graph_replays > 0
    calls = _count_parses(monkeypatch)
    for _ in range(20):
        out = cp([x, y])
    assert torch.equal(out[0], ref)
    # the ordinary path (not replayed) parses it on its own; the replay path adds none
    assert len(calls) <= 1, f"{len(calls)} parses over 20 automatic graph replays"
    n = cp.auto_graph_replays
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")     # an ordinary call again, checked
    assert torch.equal(cp([x, y])[0], ref) and cp.auto_graph_replays == n
