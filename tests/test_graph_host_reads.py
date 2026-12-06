"""Steps that read a device value on the host and CUDA graph recording (2026-12-01, stream E's
matrix_exp: its 1 norm require at the top of the program read the host while the automatic graph
recorded the second call, and the call after failed with cudaErrorStreamCaptureInvalidated).

* The plan lists its host reads (compiler.runtime.host_reads): require, cond, a loop with a condition,
  also inside cond branches and loop bodies. A program with any is never recorded: the automatic
  graph path keeps it on ordinary calls with the TS800 reason, graphed() raises TS800 before recording.
* A host read the plan cannot know (a step that reads only on some runs) still breaks the recording;
  the capture now always gives its stream back (runtime.graphs.capturing), so the call keeps the
  ordinary call's result and every later call runs."""

import pytest
import torch

from truestar import ir

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return self.fn(*xs)


def _matrix_exp(t):
    return torch.linalg.matrix_exp(t * 0.5)


def _inv(t):
    return torch.linalg.inv(t / 9.0 + 3 * torch.eye(t.shape[-1], dtype=t.dtype))


def _compiled(fn, n, device, **kw):
    from truestar.compiler import compile_program

    x = torch.randn(2, n, n, generator=torch.Generator().manual_seed(33), dtype=torch.float64)
    prog = ir.import_module(_Call(fn), (x,))
    return compile_program(prog, device, "float32", **kw), x


def test_the_plan_lists_its_host_reads_at_the_top_and_inside_loops():
    cp, _ = _compiled(_matrix_exp, 3, "cpu")
    reads = cp.host_reads()
    assert reads and all("require reads its condition on the host" in r for r in reads), reads
    assert any("/" not in r.split(":")[0] for r in reads), reads      # matrix_exp's require is at the top
    top = [r for r in _compiled(_generic_require, 3, "cpu")[0].host_reads() if "/" not in r.split(":")[0]]
    assert top and all("require" in r for r in top), top
    # cholesky's pivot require: top level when unrolled (base c4034a66), in the loop body since the
    # linalg loops (stream E); listed either way
    chol = _compiled(_cholesky, 3, "cpu")[0].host_reads()
    assert chol and all("require" in r for r in chol), chol
    cp_inv, _ = _compiled(_inv, 80, "cpu")
    nested = [r for r in cp_inv.host_reads() if "/" in r.split(":")[0]]
    assert nested, cp_inv.host_reads()                                # inside a loop body


def test_a_plain_program_has_no_host_reads():
    cp, _ = _compiled(lambda t: (t * 2.0).sin(), 3, "cpu")
    assert cp.host_reads() == []


def _three_calls(cp, x):
    xf = x.float().cuda()
    outs = [cp([xf])[0] for _ in range(3)]
    torch.cuda.synchronize()
    return outs


@cuda
@pytest.mark.parametrize("n", [3, 80])
def test_a_program_with_a_host_read_stays_on_ordinary_calls_with_its_reason(n):
    cp, x = _compiled(_matrix_exp, n, "cuda")
    outs = _three_calls(cp, x)
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert cp.auto_graph_replays == 0
    (why,) = cp.auto_graph_refusals.values()
    assert why.startswith("[TS800]") and "require" in why, why
    want = torch.linalg.matrix_exp(x * 0.5)
    assert ((outs[0].double().cpu() - want).abs().max() <= 1e-4 * want.abs().max()).item()


def _cholesky(t):
    # unrolled at 3 by 3: the positive pivot require is a top level step (review, R11e)
    return torch.linalg.cholesky(t @ t.mT + torch.eye(t.shape[-1], dtype=t.dtype, device=t.device))


def _generic_require(t):
    import truestar.ir.require  # noqa: F401 - registers torch.ops.truestar.require
    ok = torch.ops.truestar.require(t.abs().amax(-1) < 100.0, "every row is below 100")
    return torch.where(ok[..., None], t * 2.0 + 1.0, torch.zeros_like(t))


@cuda
@pytest.mark.parametrize("fn,ref", [(_cholesky, _cholesky), (_generic_require, lambda t: t * 2.0 + 1.0)],
                         ids=["cholesky_3x3", "generic_require"])
def test_every_top_level_require_program_stays_on_ordinary_calls(fn, ref):
    """Review: any top level require broke the calls after an automatic recording, not only
    matrix_exp's (base c4034a66: cudaErrorStreamCaptureInvalidated on the third call)."""
    cp, x = _compiled(fn, 3, "cuda")
    outs = _three_calls(cp, x)
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert cp.auto_graph_replays == 0
    (why,) = cp.auto_graph_refusals.values()
    assert why.startswith("[TS800]") and "require" in why, why
    want = ref(x)
    assert ((outs[0].double().cpu() - want).abs().max() <= 1e-4 * want.abs().max()).item()


@cuda
def test_a_require_still_stops_the_program_after_the_refused_recording():
    from truestar.ir.require import RuntimeRequirementError

    cp, x = _compiled(_generic_require, 3, "cuda")
    outs = _three_calls(cp, x)
    with pytest.raises(RuntimeRequirementError, match="TS505"):
        cp([(x * 1000).float().cuda()])
    assert torch.equal(cp([x.float().cuda()])[0], outs[0])      # and the next call runs


@cuda
def test_graphed_refuses_a_host_read_before_recording():
    from truestar.runtime.graphs import HostSyncError

    cp, x = _compiled(_matrix_exp, 3, "cuda", graphs="off")
    gp = cp.graphed()
    xf = x.float().cuda()
    with pytest.raises(HostSyncError, match="TS800.*require"):
        gp([xf])
    assert torch.equal(cp([xf])[0], cp([xf])[0])          # the program still runs after the refusal


@cuda
@pytest.mark.parametrize("layer", ["warm_up_guard", "capture_recovery"])
def test_a_host_read_the_plan_does_not_list_still_leaves_the_next_calls_working(monkeypatch, layer):
    """With the plan's list switched off the read reaches the recording (the 2026-12-01 crash: the next
    call failed with cudaErrorStreamCaptureInvalidated). warm_up_guard: the warm up run before the
    capture finds it (sync debug mode) and refuses. capture_recovery: that guard off too, the capture
    itself fails and runtime.graphs.capturing leaves CUDA usable. Either way every call gives the bits
    of the ordinary call."""
    import contextlib

    from truestar.compiler import runtime as R

    monkeypatch.setattr(R.CompiledProgram, "host_reads", lambda self: [], raising=False)
    if layer == "capture_recovery":
        from truestar.compiler import graphs as CG
        monkeypatch.setattr(CG, "no_host_sync", lambda what: contextlib.nullcontext(), raising=False)
    cp, x = _compiled(_matrix_exp, 3, "cuda")
    default = torch.cuda.current_stream()
    outs = _three_calls(cp, x)
    assert torch.cuda.current_stream() == default
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert cp.auto_graph_replays == 0 and len(cp.auto_graph_refusals) == 1, cp.auto_graph_refusals


@cuda
def test_capturing_gives_the_stream_back_when_the_body_reads_the_host():
    from truestar.runtime.graphs import capturing

    default = torch.cuda.current_stream()
    t = torch.ones(4, device="cuda")
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError):
        with capturing(g):
            float((t * 2).sum().item())       # a host read: not allowed while capturing
    assert torch.cuda.current_stream() == default
    assert float((t + 1).sum()) == 8.0       # ordinary work after the refused capture


@cuda
def test_a_failed_capture_leaves_the_cuda_generator_as_it_was():
    """m244 tip check: a capture that failed after drawing from the CUDA generator left it in capture mode
    (torch's capture_end raised before the generator's epilogue), and every later CUDA draw in the process
    failed with "Offset increment outside graph capture" (test_capture_quiesce, test_graph_capture_restore).
    Now the generator gets its state from before the capture back: the next draw is the one it would
    have been with no capture at all."""
    from truestar.runtime.graphs import capturing

    torch.cuda.manual_seed(7)
    want = torch.randn(16, device="cuda")
    torch.cuda.manual_seed(7)
    t = torch.ones(4, device="cuda")
    g = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError):
        with capturing(g):
            torch.randn(16, device="cuda")      # the generator joins the capture
            float((t * 2).sum().item())         # then a host read fails it
    got = torch.randn(16, device="cuda")
    assert torch.equal(got, want)
    assert torch.randn(3, device="cuda").shape == (3,)


def _plain(t):
    return (t @ t).tanh() * 2.0 + t.sin()


@cuda
def test_another_threads_host_read_during_the_warm_up_and_the_capture_runs(monkeypatch):
    """the warm up screen used torch's process wide sync debug mode, so another
    thread's .item() during a recording's warm up raised ("called a synchronizing CUDA operation"), and
    the capture's global error mode made a read during the capture raise ("operation not permitted when
    stream is capturing"). Now the screen is a per thread dispatch mode and captures run in thread_local
    mode: a read on another thread at exactly those two moments runs, and the program still gets its graph."""
    import threading

    from truestar.compiler import graphs as CG

    seen = {}
    real = CG.GraphedProgram._run

    def run(self, *a, **k):
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "warm_up"
        if phase not in seen:
            got = []

            def other():
                try:
                    got.append(float(torch.ones(8, device="cuda").sum().item()))
                except Exception as e:  # noqa: BLE001
                    got.append(f"{type(e).__name__}: {str(e).splitlines()[0][:120]}")
            t = threading.Thread(target=other)
            t.start()
            t.join(60)
            seen[phase] = got
        return real(self, *a, **k)

    monkeypatch.setattr(CG.GraphedProgram, "_run", run)
    cp, x = _compiled(_plain, 16, "cuda")
    outs = _three_calls(cp, x)
    assert seen.get("warm_up") == [8.0], seen
    assert seen.get("capture") == [8.0], seen
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert cp.auto_graph_replays >= 1 and not cp.auto_graph_refusals, (cp.auto_graph_replays, cp.auto_graph_refusals)


@cuda
def test_a_reading_thread_beside_six_recordings_sees_no_error():
    """Review's probe (tools/review03_r10_capsync_thread_pc.out: 4 errors in 1850 reads before): a
    second thread reads in a loop while 6 fresh programs compile and record their graphs."""
    import threading
    import time

    from truestar.compiler import compile_program

    x = torch.randn(64, 64, generator=torch.Generator().manual_seed(3))
    stop, errs, reads = threading.Event(), [], [0]

    def other():
        y = torch.ones(1024, device="cuda")
        while not stop.is_set():
            try:
                float(y.sum().item())
                reads[0] += 1
            except Exception as e:  # noqa: BLE001
                errs.append(f"{type(e).__name__}: {str(e).splitlines()[0][:160]}")
            time.sleep(0.0005)

    t = threading.Thread(target=other, daemon=True)
    t.start()
    try:
        replays = []
        for rep in range(6):
            cp = compile_program(ir.import_module(_Call(_plain), (x * (1 + rep),)), "cuda", "float32")
            xf = (x * (1 + rep)).cuda()
            outs = [cp([xf])[0] for _ in range(4)]
            torch.cuda.synchronize()
            assert all(torch.equal(outs[0], o) for o in outs[1:])
            replays.append(cp.auto_graph_replays)
    finally:
        stop.set()
        t.join(5)
    assert reads[0] > 0 and not errs, (reads[0], errs[:3])
    assert all(r > 0 for r in replays), replays


@cuda
@pytest.mark.parametrize("read", ["item", "cpu", "to_cpu", "to_cpu_non_blocking", "copy_pageable",
                                  "copy_pageable_non_blocking", "copy_pinned_blocking", "equal", "nonzero"])
def test_the_warm_up_screen_still_refuses_every_host_read(read):
    """Every way of reading a CUDA value on the host raises TS800 under no_host_sync, a copy to the CPU
    included unless it is the one asynchronous form (next test)."""
    from truestar.runtime.graphs import HostSyncError, no_host_sync

    t = torch.arange(4, device="cuda", dtype=torch.int32)
    pageable = torch.zeros(4, dtype=torch.int32)
    pinned = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    ops = {"item": lambda: t.sum().item(), "cpu": lambda: t.cpu(), "to_cpu": lambda: t.to("cpu"),
           "to_cpu_non_blocking": lambda: t.to("cpu", non_blocking=True),
           "copy_pageable": lambda: pageable.copy_(t),
           "copy_pageable_non_blocking": lambda: pageable.copy_(t, non_blocking=True),
           "copy_pinned_blocking": lambda: pinned.copy_(t), "equal": lambda: torch.equal(t, t),
           "nonzero": lambda: t.nonzero()}
    with pytest.raises(HostSyncError, match="TS800"):
        with no_host_sync("probe"):
            ops[read]()


@cuda
def test_an_async_copy_into_pinned_memory_is_not_a_host_read_and_records():
    """copy_(pinned, cuda, non_blocking=True) is a device to host memcpy the host never waits for (the
    sentinel flag buffer is written that way, compiler.checks._fold_triggers): the screen lets it and a
    device to device copy through, and a CUDA graph records it; each replay writes the current value.
    Before the fix the screen called it a host read and graphed() refused every program with sentinels
    (tests/test_xfmr_perf.py::test_graphed_program_carries_the_sentinel_flags, TS800)."""
    from truestar.runtime.graphs import capturing, no_host_sync

    src = torch.arange(4, device="cuda", dtype=torch.int32)
    dev = torch.zeros(4, device="cuda", dtype=torch.int32)
    pinned = torch.zeros(4, dtype=torch.int32, pin_memory=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), no_host_sync("probe"):
        dev.copy_(src)
        pinned[1:].copy_((src * 2)[1:], non_blocking=True)          # a view of pinned memory too
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert pinned.tolist() == [0, 2, 4, 6]
    g = torch.cuda.CUDAGraph()
    with capturing(g):
        pinned.copy_(src + 7, non_blocking=True)
    src.fill_(1)
    g.replay()
    torch.cuda.synchronize()
    assert pinned.tolist() == [8, 8, 8, 8]


@cuda
@pytest.mark.parametrize("read", ["item", "sum", "any", "clone", "equal", "add", "copy_out", "slice_item",
                                  "view_then_read"])
def test_a_host_read_of_pinned_memory_an_async_copy_writes_is_refused(read):
    """Inside no_host_sync, pinned.copy_(cuda, non_blocking=True) is let through (it
    records), but the host has not waited for it: a later host op that reads those bytes would read a
    partial value, and inside a capture the recording's value forever. Fail before: no TS800 (the screen
    looked only at ops with a CUDA input)."""
    from truestar.runtime.graphs import HostSyncError, no_host_sync

    src = torch.arange(8, device="cuda", dtype=torch.int32)
    pinned = torch.zeros(8, dtype=torch.int32, pin_memory=True)
    other = torch.zeros(8, dtype=torch.int32)
    ops = {"item": lambda: pinned[3].item(), "sum": lambda: pinned.sum(), "any": lambda: bool(pinned.any()),
           "clone": lambda: pinned.clone(), "equal": lambda: torch.equal(pinned, other),
           "add": lambda: other.add_(pinned), "copy_out": lambda: other.copy_(pinned),
           "slice_item": lambda: pinned[4:6].max(), "view_then_read": lambda: pinned.view(2, 4)[1].sum()}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with pytest.raises(HostSyncError, match="TS800.*asynchronous copy"):
        with torch.cuda.stream(side), no_host_sync("probe"):
            pinned[2:6].copy_(src[2:6] * 3, non_blocking=True)
            ops[read]()
    torch.cuda.synchronize()


@cuda
def test_pinned_memory_the_block_does_not_read_back_stays_free():
    """The reviewed rule only refuses reads of the bytes an async copy in the same block writes: views of
    them (to copy into again), pure writes (copy_ destination, fill_, zero_), metadata, other pinned
    memory and bytes beside the written range all run; after the block the buffer reads as usual."""
    from truestar.runtime.graphs import no_host_sync

    src = torch.arange(8, device="cuda", dtype=torch.int32)
    pinned = torch.zeros(8, dtype=torch.int32, pin_memory=True)
    spare = torch.full((4,), 5, dtype=torch.int32, pin_memory=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), no_host_sync("probe"):
        pinned[-1:].copy_(src[-1:], non_blocking=True)
        pinned[-1:].copy_(src[-1:] + 1, non_blocking=True)        # sliced again, written again
        assert pinned.is_pinned()
        twin = torch.empty_like(pinned)
        pinned[:4].fill_(9)                                        # host writes beside the copy
        head = int(pinned[:4].sum())                               # bytes no async copy writes
        assert spare.sum().item() == 20                            # other pinned memory
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert head == 36 and twin.shape == pinned.shape
    assert pinned.tolist() == [9, 9, 9, 9, 0, 0, 0, 8]


@cuda
@pytest.mark.parametrize("read", ["tolist", "numpy", "asarray", "slice_numpy", "slice_tolist", "array_dtype"])
def test_a_host_read_of_async_written_pinned_memory_outside_the_dispatcher_is_refused(read):
    """tolist(), numpy() and numpy.asarray() read host memory without an aten op, so
    the reviewed screen did not see them; they are the forms Truestar reads its flags with. Fail before:
    no TS800 for any of these."""
    import numpy as np

    from truestar.runtime.graphs import HostSyncError, no_host_sync

    src = torch.arange(8, device="cuda", dtype=torch.int32)
    pinned = torch.zeros(8, dtype=torch.int32, pin_memory=True)
    ops = {"tolist": lambda: pinned.tolist(), "numpy": lambda: pinned.numpy(), "asarray": lambda: np.asarray(pinned),
           "slice_numpy": lambda: pinned[1:].numpy(), "slice_tolist": lambda: pinned[3:5].tolist(),
           "array_dtype": lambda: np.asarray(pinned, dtype=np.int64)}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with pytest.raises(HostSyncError, match="TS800.*Tensor\.(tolist|numpy|__array__)"):
        with torch.cuda.stream(side), no_host_sync("probe"):
            pinned[2:6].copy_(src[2:6] * 3, non_blocking=True)
            ops[read]()
    torch.cuda.synchronize()


@cuda
def test_tolist_and_numpy_stay_free_outside_the_written_bytes_the_block_and_other_threads():
    """The reviewed wrappers refuse only the bytes an async copy in this thread's active block writes:
    other bytes, other tensors, the same tensor after the block, and another thread during the block
    all read as usual."""
    import threading

    import numpy as np

    from truestar.runtime.graphs import no_host_sync

    src = torch.arange(8, device="cuda", dtype=torch.int32)
    pinned = torch.zeros(8, dtype=torch.int32, pin_memory=True)
    other = torch.full((3,), 4, dtype=torch.int32)
    seen = {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), no_host_sync("probe"):
        pinned[6:].copy_(src[6:], non_blocking=True)
        seen["head"] = pinned[:6].tolist()
        seen["other"] = np.asarray(other).tolist()
        th = threading.Thread(target=lambda: seen.__setitem__("thread", len(pinned.numpy())))
        th.start()
        th.join()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    assert seen == {"head": [0] * 6, "other": [4, 4, 4], "thread": 8}
    assert pinned.tolist() == [0, 0, 0, 0, 0, 0, 6, 7]
    assert np.asarray(pinned).tolist() == [0, 0, 0, 0, 0, 0, 6, 7]


def _wrapped():
    return {name: bool(getattr(getattr(torch.Tensor, name), "_truestar_host_view", False))
            for name in ("tolist", "numpy", "__array__")}


def test_the_host_view_wrappers_live_only_while_a_screen_is_open():
    """torch.Tensor.tolist, .numpy and .__array__ carry the screen's wrapper only while a no_host_sync
    block is open on some thread: nested blocks, a block on another thread and a block left by an
    exception keep it while any block is open, and the last block to close gives torch its own
    entries back (the class dict as it was), so other torch users in the process see torch's methods."""
    import threading

    from truestar.runtime.graphs import no_host_sync

    before = {n: torch.Tensor.__dict__.get(n) for n in ("tolist", "numpy", "__array__")}
    assert _wrapped() == dict.fromkeys(before, False)
    with no_host_sync("outer"):
        assert _wrapped() == dict.fromkeys(before, True)
        with no_host_sync("inner"):
            assert torch.arange(3).tolist() == [0, 1, 2]
        assert _wrapped() == dict.fromkeys(before, True)
    assert _wrapped() == dict.fromkeys(before, False)
    assert {n: torch.Tensor.__dict__.get(n) for n in before} == before

    with pytest.raises(ZeroDivisionError):
        with no_host_sync("raises"):
            1 / 0
    assert _wrapped() == dict.fromkeys(before, False)

    opened, release, seen = threading.Event(), threading.Event(), {}

    def other():
        with no_host_sync("other thread"):
            opened.set()
            release.wait(30)

    th = threading.Thread(target=other)
    th.start()
    assert opened.wait(30)
    with no_host_sync("main"):
        pass
    seen["main closed, other open"] = _wrapped()
    release.set()
    th.join(30)
    assert seen["main closed, other open"] == dict.fromkeys(before, True)
    assert _wrapped() == dict.fromkeys(before, False)
    assert {n: torch.Tensor.__dict__.get(n) for n in before} == before
