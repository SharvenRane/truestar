"""A garbage collection inside a CUDA graph recording must not break it (runtime.graphs.capturing).

Python runs finalizers on the thread whose allocation triggered the collection, so a collection
during a recording runs them on the capturing thread, where thread_local capture mode gives no
cover. torch's statically launched Triton kernels unload their module when collected; that unload
during a recording invalidated torch.compile's own graph capture on an A10G (compute-sanitizer:
"API call conflicts with a stream capture sequence initiated from the calling thread"). The same
collection inside a Truestar recording would break it the same way.
"""

import gc

import pytest
import torch

from truestar.runtime.graphs import capturing

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _SyncsWhenCollected:
    """Garbage in a reference cycle whose finalizer calls a CUDA API a recording refuses (a device
    synchronize, standing in for a module unload)."""

    fired = []

    def __init__(self):
        self.me = self

    def __del__(self):
        try:
            torch.cuda.synchronize()
            _SyncsWhenCollected.fired.append("ok")
        except Exception as e:  # noqa: BLE001 (a finalizer cannot raise; record what happened)
            _SyncsWhenCollected.fired.append(type(e).__name__)


def test_a_collection_during_the_recording_waits_until_it_ends_cuda():
    """Fails before: with the collector free to run while the graph records, the cycle's finalizer
    synchronizes inside the recording and capture_end raises (cudaErrorStreamCaptureInvalidated).
    After: the collector is off while recording, the graph replays the right values, the
    finalizers run once the recording ended (with no error), and the collector is on again."""
    x = torch.ones(1024, device="cuda")
    y = torch.empty_like(x)
    y.copy_(x * 2)                         # warm the kernel outside the recording
    torch.cuda.synchronize()
    gc.collect()
    _SyncsWhenCollected.fired.clear()
    old = gc.get_threshold()
    g = torch.cuda.CUDAGraph()
    gc.set_threshold(1, 1, 1)              # any allocation of a container may start a collection
    try:
        with capturing(g):
            for _ in range(200):
                _SyncsWhenCollected()
                [[] for _ in range(4)]
            y.copy_(x * 3)
    finally:
        gc.set_threshold(*old)
    assert gc.isenabled()
    y.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, torch.full_like(x, 3.0))
    gc.collect()
    assert len(_SyncsWhenCollected.fired) == 200
    assert set(_SyncsWhenCollected.fired) == {"ok"}


def test_the_collector_stays_off_after_a_recording_if_it_was_off_cuda():
    x = torch.ones(16, device="cuda")
    (x * 2).sum()
    torch.cuda.synchronize()
    gc.disable()
    try:
        g = torch.cuda.CUDAGraph()
        with capturing(g):
            x.mul_(1.0)
        assert not gc.isenabled()
    finally:
        gc.enable()
