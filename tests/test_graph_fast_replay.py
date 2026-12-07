"""The replay fast path of compiler/graphs.py (GraphedProgram._fast_entry): a replay that needs
nothing but the graph (every input bound by address, no copy in, no index check or sentinel to
read, outputs="static", no updated inputs, no L2 window) skips the signature dict, the bound
recording's address scan and the launch bookkeeping. S4 decode attention B1 N1024 on the L40S
(2026-12-06): the static graphed replay cost 11.4 us of host time per call against 3.6 us for a
bare CUDA graph replay, more than its 9.6 us of kernels, so the row was host bound. Every other
input, option or recording takes the full path, and every check of the full path still runs."""

import os

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler import graphs as G


class Two(nn.Module):
    def forward(self, x, y):
        return torch.tanh(x) * 3.0 + y


def _prog():
    return ir.import_module(Two(), (torch.randn(16, 32, dtype=torch.float64), torch.randn(16, 32, dtype=torch.float64)))


def test_getenv_sees_every_change_through_os_environ(monkeypatch):
    monkeypatch.delenv("TRUESTAR_FAST_REPLAY_PROBE", raising=False)
    assert G._getenv("TRUESTAR_FAST_REPLAY_PROBE") is None
    monkeypatch.setenv("TRUESTAR_FAST_REPLAY_PROBE", "0.0")
    v = G._getenv("TRUESTAR_FAST_REPLAY_PROBE")
    assert v in (b"0.0", "0.0") and v in G._NO_SAMPLE
    os.environ["TRUESTAR_FAST_REPLAY_PROBE"] = "1"
    assert G._getenv("TRUESTAR_FAST_REPLAY_PROBE") in (b"1", "1")
    assert G._getenv("TRUESTAR_FAST_REPLAY_PROBE") not in G._NO_SAMPLE
    del os.environ["TRUESTAR_FAST_REPLAY_PROBE"]
    assert G._getenv("TRUESTAR_FAST_REPLAY_PROBE") is None


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _count_picks(monkeypatch):
    n = [0]
    real = G.GraphedProgram._pick

    def counted(self, e, inputs):
        n[0] += 1
        return real(self, e, inputs)
    monkeypatch.setattr(G.GraphedProgram, "_pick", counted)
    return n


@cuda
def test_a_static_replay_on_the_bound_inputs_skips_the_full_path_with_the_same_bits(monkeypatch):
    cp = compile_program(_prog(), "cuda", "float32")
    g = cp.graphed(outputs="static")
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    want = cp([x, y])[0].clone()
    for _ in range(6):                       # record, adopt the inputs (3 calls in a row), replay
        g([x, y])
    picks = _count_picks(monkeypatch)
    r0 = g.replays
    for _ in range(20):
        out = g([x, y])
    assert picks[0] == 0, f"{picks[0]} full path picks over 20 replays of the bound recording"
    assert g.replays == r0 + 20
    assert torch.equal(out[0], want)
    x.copy_(torch.randn(16, 32, device="cuda"))             # the same memory, new values: replayed
    assert torch.equal(g([x, y])[0], cp([x, y])[0])


@cuda
def test_other_memory_shape_strides_or_dtype_take_the_full_path(monkeypatch):
    cp = compile_program(_prog(), "cuda", "float32")
    g = cp.graphed(outputs="static")
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    for _ in range(6):
        g([x, y])
    picks = _count_picks(monkeypatch)
    x2 = torch.randn(16, 32, device="cuda")                  # other memory
    assert torch.equal(g([x2, y])[0], cp([x2, y])[0])
    assert picks[0] == 1
    xt = torch.randn(32, 16, device="cuda").t()              # other strides
    assert torch.equal(g([xt, y])[0], cp([xt, y])[0])
    assert picks[0] >= 2
    with pytest.raises(G.CaptureError, match="input 1 must be a CUDA tensor"):
        g([x, y.cpu()])
    with pytest.raises(Exception):
        g([x, 3.0])


@cuda
def test_every_check_of_the_full_path_still_runs_on_the_fast_path(monkeypatch):
    cp = compile_program(_prog(), "cuda", "float32")
    g = cp.graphed(outputs="static")
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    for _ in range(6):
        g([x, y])
    assert g._fast is not None
    monkeypatch.setenv("TRUESTAR_VERIFY", "all")
    with pytest.raises(G.HostSyncError, match="TS800"):
        g([x, y])
    monkeypatch.delenv("TRUESTAR_VERIFY")
    monkeypatch.setenv("TRUESTAR_VERIFY_SAMPLE", "0.5")
    with pytest.raises(G.HostSyncError, match="TS800"):
        g([x, y])
    monkeypatch.setenv("TRUESTAR_VERIFY_SAMPLE", "0")
    g([x, y])
    monkeypatch.delenv("TRUESTAR_VERIFY_SAMPLE")
    assert torch.equal(g([x, y])[0], cp([x, y])[0])


@cuda
@pytest.mark.parametrize("outputs", ["ring", "copy"])
def test_ring_and_copy_outputs_keep_the_full_path(outputs):
    cp = compile_program(_prog(), "cuda", "float32")
    g = cp.graphed(outputs=outputs)
    x, y = torch.randn(16, 32, device="cuda"), torch.randn(16, 32, device="cuda")
    outs = [g([x, y])[0] for _ in range(8)]
    assert g._fast is None
    want = cp([x, y])[0]
    assert all(torch.equal(o, want) for o in outs)
    assert len({o.data_ptr() for o in outs[-2:]}) == 2 or outputs == "copy"
