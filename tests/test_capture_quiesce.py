"""m192 (12-01): an automatic graph recording failed now and then with cudaErrorStreamCaptureInvalidated
when run after other GPU test files in one process (test_mean_symbolic merge_cap cases after
test_xvendor + test_lumen_gemm_f32_gpu), with "operation not permitted when stream is capturing
(function reset)" on stderr. torch 2.11's torch.cuda.graph no longer runs gc.collect() before a
recording (only with torch.compiler.config.force_cudagraph_gc), so the cyclic collector can run
inside a recording and free an unreachable CUDAGraph left by earlier work: its reset() is a CUDA call
the capture forbids, and the recording is invalidated.

Two hypotheses, each with a test that recreates it on purpose:
* the cyclic collector frees a dead CUDAGraph during a recording (the cause: fails before the fix);
* the background compile pool (kernel/compiler.py, prefetch) compiles a Triton kernel during a
  recording (not the cause: Triton 3.7's warmup compiles without loading the module, so the pool
  makes no CUDA call the capture forbids; kept as a guard).
"""

import gc

import pytest
import torch
from torch import nn

from truestar import ir
from truestar.compiler import compile_program
from truestar.compiler.graphs import GraphedProgram

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Affine(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0


def _program():
    return ir.import_module(_Affine(), (torch.randn(4, 8, dtype=torch.float64),))


def _dead_graph_cycle():
    """A recorded CUDAGraph reachable only through a reference cycle: freed by the cyclic collector,
    never by a reference count reaching zero."""
    x = torch.ones(8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        x * 3.0
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = x * 3.0
    box = {"g": g, "x": x, "y": y}
    box["self"] = box


def _inside_recording(monkeypatch, action):
    """Run `action` once inside the next recording (the GraphedProgram._run under capture)."""
    real = GraphedProgram._run
    fired = []

    def run(self, *a, **k):
        if torch.cuda.is_current_stream_capturing() and not fired:
            fired.append(1)
            action()
        return real(self, *a, **k)

    monkeypatch.setattr(GraphedProgram, "_run", run)
    return fired


@cuda
def test_the_collector_freeing_a_dead_graph_cannot_invalidate_a_recording(monkeypatch):
    cp = compile_program(_program(), "cuda", "float32")
    g = cp.graphed()
    x = torch.randn(4, 8, device="cuda")
    want = x * 2.0 + 1.0
    old = gc.get_threshold()
    gc.collect()
    gc.set_threshold(10 ** 8)                  # no automatic collection while the dead graph is made

    def collector_due():
        gc.set_threshold(1)                    # the next tracked allocation runs the collector
        _ = [[i] for i in range(64)]

    try:
        _dead_graph_cycle()
        fired = _inside_recording(monkeypatch, collector_due)
        out = g([x])
        torch.cuda.synchronize()
    finally:
        gc.set_threshold(*old)
        gc.collect()
    assert fired, "the recording did not run"
    assert g.num_graphs == 1
    assert torch.equal(out[0], want)
    assert torch.equal(g([x])[0], want)        # the replay


@cuda
def test_a_pool_compile_during_a_recording_does_not_invalidate_it(monkeypatch):
    """The prefetch pool compiling a new Triton kernel while a recording runs on another thread."""
    import random
    import triton
    import triton.language as tl
    from truestar.kernel import compiler as K

    @triton.jit
    def scale(x_ptr, y_ptr, n, C: tl.constexpr, B: tl.constexpr):
        o = tl.program_id(0) * B + tl.arange(0, B)
        m = o < n
        tl.store(y_ptr + o, tl.load(x_ptr + o, mask=m) * C, mask=m)

    cp = compile_program(_program(), "cuda", "float32")
    g = cp.graphed()
    x = torch.randn(4, 8, device="cuda")
    buf = torch.empty(16, device="cuda")
    c = random.randint(10 ** 6, 10 ** 9)       # a constant no cache holds: a real compile

    def pool_compile():
        f = K._submit_prefetch(("test_capture_quiesce", c), scale, (1,), {"C": c, "B": 128}, None,
                               (K._PtrArg(buf), K._PtrArg(buf), 16), buf.device)
        f.result()

    fired = _inside_recording(monkeypatch, pool_compile)
    out = g([x])
    torch.cuda.synchronize()
    assert fired and g.num_graphs == 1
    assert torch.equal(out[0], x * 2.0 + 1.0)


def test_collector_paused_nests_and_restores():
    """CPU: the collector is off inside, back on after the outermost pause, and left off if it was."""
    from truestar.runtime.recording import collector_paused
    was = gc.isenabled()
    try:
        gc.enable()
        with collector_paused():
            assert not gc.isenabled()
            with collector_paused():
                assert not gc.isenabled()
            assert not gc.isenabled()
        assert gc.isenabled()
        gc.disable()
        with collector_paused():
            assert not gc.isenabled()
        assert not gc.isenabled()
        gc.enable()
        with pytest.raises(KeyError):
            with collector_paused():
                raise KeyError("x")
        assert gc.isenabled()
    finally:
        (gc.enable if was else gc.disable)()


def test_collector_paused_overlapping_threads():
    """CPU: two overlapping pauses on two threads; the collector comes back only when both end."""
    import threading
    from truestar.runtime.recording import collector_paused
    was = gc.isenabled()
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def a():
        with collector_paused():
            a_in.set()
            b_in.wait(10)
        a_out.set()

    def b():
        a_in.wait(10)
        with collector_paused():
            b_in.set()
            a_out.wait(10)
            seen["after_a"] = gc.isenabled()

    try:
        gc.enable()
        ts = [threading.Thread(target=a), threading.Thread(target=b)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(20)
        assert seen == {"after_a": False}
        assert gc.isenabled()
    finally:
        (gc.enable if was else gc.disable)()
