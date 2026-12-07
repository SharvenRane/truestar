"""The cuBLAS workspace the float64 checks of a verified call made is given back only while no CUDA
graph is alive in the process: a recorded graph replays its cuBLAS calls into the
workspace it captured by address, so releasing it could let later tensors take that memory."""

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program, runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(64, 128), nn.Linear(128, 32)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def _compiled(rows=16):
    torch.manual_seed(0)
    m = _Mlp().eval()
    return compile_program(ir.import_module(m, (torch.randn(rows, 64),), name=f"wsrel{rows}"), "cuda", "float32")


def _spy(monkeypatch):
    calls = []
    real = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)

    def spy():
        calls.append(1)
        if real is not None:
            real()
    monkeypatch.setattr(torch._C, "_cuda_clearCublasWorkspaces", spy, raising=False)
    return calls


def test_a_live_cuda_graph_is_seen():
    g = torch.cuda.CUDAGraph()
    assert not runtime._no_live_cuda_graph()
    del g


def test_a_user_graph_with_a_cublas_step_keeps_its_workspace(monkeypatch):
    """A user's own graph of a matmul (cuBLAS) recorded on its own stream, then a verified call of a
    compiled program: no release, and the graph's replay stays bitwise the eager matmul while new
    tensors of the workspace's size sit untouched beside it."""
    a = torch.randn(64, 8192, device="cuda")
    b = torch.randn(8192, 64, device="cuda")
    want = a @ b                                  # eager (also makes this stream's workspace)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        a @ b                                     # warm the capture stream's workspace
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=side):
        out = a @ b
    calls = _spy(monkeypatch)
    cp = _compiled()
    cp([torch.randn(16, 64, device="cuda")])      # the verified first call
    assert calls == []
    fill = [torch.full((2 ** 21,), 7.0, device="cuda") for _ in range(8)]   # 8 MiB each
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)
    assert all(bool((f == 7.0).all()) for f in fill)


def test_a_second_signature_after_a_recording_keeps_the_workspace_and_both_replays_hold(monkeypatch):
    """The review's case: a program recorded at one signature (automatic graph), then a verified
    call at a second signature (the same model imported at another batch): no release while the
    first recording lives, and the replays of both signatures give the bits of their verified calls."""
    cp1, cp2 = _compiled(16), _compiled(48)
    x1 = torch.randn(16, 64, device="cuda")
    x2 = torch.randn(48, 64, device="cuda")
    want1 = cp1([x1])[0].clone()                  # verified
    cp1([x1])                                     # recorded
    calls = _spy(monkeypatch)
    want2 = cp2([x2])[0].clone()                  # verified at a second signature
    assert calls == []
    cp2([x2])                                     # recorded
    for _ in range(3):
        assert torch.equal(cp1([x1])[0], want1)
        assert torch.equal(cp2([x2])[0], want2)
    assert cp1.auto_graph_replays >= 3 and cp2.auto_graph_replays >= 3


def test_without_a_graph_the_workspace_is_given_back(monkeypatch):
    import gc
    gc.collect()
    if not runtime._no_live_cuda_graph():
        pytest.skip("another test of this process keeps a CUDA graph alive")
    calls = _spy(monkeypatch)
    cp = _compiled()
    cp([torch.randn(16, 64, device="cuda")])
    assert calls


GRAPHS = r'''
import gc, json, sys
import torch
if sys.argv[1] == "cuda_first":
    torch.zeros(1, device="cuda")          # CUDA initialized before Truestar: graphs may exist already
from truestar.compiler import runtime
scans = [0]
orig = gc.get_objects
def counted(*a, **k):
    scans[0] += 1
    return orig(*a, **k)
gc.get_objects = counted
empty = runtime._no_live_cuda_graph()
class Mine(torch.cuda.CUDAGraph):
    pass
g = torch.cuda.CUDAGraph()
live = runtime._no_live_cuda_graph()
del g
gc.collect()
freed = runtime._no_live_cuda_graph()
h = Mine()
sub = runtime._no_live_cuda_graph()
print(json.dumps({"empty": empty, "live": live, "freed": freed, "sub": sub, "scans": scans[0]}))
'''


@pytest.mark.parametrize("order", ["truestar_first", "cuda_first"])
def test_live_graphs_are_seen_without_a_scan_when_tracked_from_the_start(order):
    """Imported before CUDA starts, runtime tracks every CUDAGraph made (subclasses too) and checks
    without scanning gc.get_objects(); imported after, it scans as before. Both see the same."""
    import json
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", GRAPHS, order], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH=os.path.join(root, "src")))
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert (got["empty"], got["live"], got["freed"], got["sub"]) == (True, False, True, False), got
    assert got["scans"] == (0 if order == "truestar_first" else 4), got
