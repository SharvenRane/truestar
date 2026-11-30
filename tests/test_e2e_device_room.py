"""Where the end to end float64 check of a CUDA program runs when the card has no room (G14, RTX 5060 8 GB).

The whole program float64 run goes to the GPU only when gpu_room says it fits beside the program
(iref.device_peak_bytes against the program's own peak plus the headroom). Two gaps are closed here:

* an allocation failure that torch reports as torch.AcceleratorError "out of memory" (cuBLAS inside a
  float64 backward on an 8 GB card) fell through the torch.cuda.OutOfMemoryError fallback;
* a compile cache record stored the device of the check that made it, and a call accepted from the
  record reported that device. The device of a check is decided in the call that runs it: a record
  holds none, a call accepted from one in this process reports "record", and a call from another
  process (rechecked, TS1355) runs its check where gpu_room puts it now.
"""

import os
import subprocess
import sys
import tempfile
import textwrap

import pytest
import torch

from truestar.compiler import compile_program
from truestar.compiler import runtime as R
from truestar.ir.core import Builder

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def program(seed=0):
    b = Builder("e2e_room")
    x = b.input("x", torch.float32, ("B", 64))
    w = b.param("w", torch.randn(64, 64, generator=torch.Generator().manual_seed(seed)) / 8)
    return b.build([b.op("relu", b.op("matmul", x, w))]), [torch.randn(32, 64, generator=torch.Generator().manual_seed(1))]


def no_room(monkeypatch):
    """A full card: the program has reached no peak beyond what it holds, no headroom, and nothing is
    free beyond the reserve (runtime.free_less_reserve, the room a call that writes no state may also
    use since 2026-11-29): no float64 run fits. The headroom constants are set, not
    TRUESTAR_VERIFY_HEADROOM_MB: that variable is part of the compile cache key, and a changed key
    would make every call a miss instead of a hit or a recheck."""
    monkeypatch.setattr(R, "GPU_HEADROOM_MB", 0)
    monkeypatch.setattr(R, "GPU_HEADROOM_STATE_MB", 0)
    monkeypatch.setattr(R, "free_less_reserve", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)


def test_allocation_failures_of_both_kinds_are_recognised():
    assert R.device_oom(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    acc = getattr(torch, "AcceleratorError", None)
    if acc is not None:
        assert R.device_oom(acc("CUDA error: out of memory"))
        assert not R.device_oom(acc("CUDA error: an illegal memory access was encountered"))
    assert not R.device_oom(RuntimeError("out of memory"))       # a host error is not the device's


def test_gpu_room_refuses_with_no_peak_and_no_headroom(monkeypatch):
    monkeypatch.delenv("TRUESTAR_VERIFY_HEADROOM_MB", raising=False)
    no_room(monkeypatch)
    assert not R.gpu_room(1, "cuda:0")
    monkeypatch.setattr(R, "GPU_HEADROOM_MB", 1)
    assert R.gpu_room(1 << 20, "cuda:0") and not R.gpu_room((1 << 20) + 1, "cuda:0")


@cuda
def test_a_reference_that_does_not_fit_runs_on_the_cpu_and_a_record_never_brings_the_gpu_back(monkeypatch):
    """The compile cache stays on. A record made while there was room is accepted later in this
    process without any float64 reference: the call reports "record", not the device of the earlier
    check. A program the cache has not seen is checked, and with no room its reference runs on the CPU."""
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    prog, inputs = program(seed=101)
    roomy = compile_program(prog, "cuda", "float32")
    roomy([t.cuda() for t in inputs])
    assert roomy.verified and roomy.end_to_end_device.startswith("cuda")
    no_room(monkeypatch)
    again = compile_program(prog, "cuda", "float32")
    again([t.cuda() for t in inputs])
    assert again.compile_cache["verify"] == "hit" and again.end_to_end_device == "record"
    prog2, inputs2 = program(seed=102)
    tight = compile_program(prog2, "cuda", "float32")
    tight([t.cuda() for t in inputs2])
    assert tight.verified and tight.compile_cache["verify"] == "stored" and tight.end_to_end_device == "cpu"


@cuda
def test_a_record_from_another_process_is_rechecked_where_there_is_room_now():
    """Process 1 verifies with room and stores the record; process 2, with no room, rechecks the call
    (TS1355) and its float64 reference runs on the CPU, whatever the record's process did."""
    body = textwrap.dedent('''
        import sys, torch
        sys.path.insert(0, {tests!r})
        import test_e2e_device_room as T
        from truestar.compiler import compile_program
        class MP:
            def setenv(self, k, v):
                import os; os.environ[k] = v
            def setattr(self, obj, name, val):
                setattr(obj, name, val)
        if sys.argv[1] == "tight":
            T.no_room(MP())
        prog, inputs = T.program(seed=104)
        cp = compile_program(prog, "cuda", "float32")
        cp([t.cuda() for t in inputs])
        print("RESULT", cp.compile_cache["verify"], cp.end_to_end_device, cp.verified, flush=True)
    ''').format(tests=os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, TRUESTAR_VERIFY_DEVICE="gpu", TRUESTAR_CACHE_DIR=tempfile.mkdtemp(prefix="e2e_room_"))
    got = []
    for mode in ("roomy", "tight"):
        r = subprocess.run([sys.executable, "-c", body, mode], env=env, capture_output=True, text=True, timeout=900)
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")), r.stderr[-600:])
        got.append(line)
    assert got[0].startswith("RESULT stored cuda") and got[0].endswith("True"), got
    assert got[1] == "RESULT rechecked cpu True", got


@cuda
def test_an_accelerator_out_of_memory_falls_back_to_the_cpu(monkeypatch):
    acc = getattr(torch, "AcceleratorError", None)
    if acc is None:
        pytest.skip("this torch has no AcceleratorError")
    monkeypatch.setenv("TRUESTAR_VERIFY_DEVICE", "gpu")
    prog, inputs = program(seed=103)                      # a program no record holds: its call is checked
    real = R.iref.run

    def run(*a, **k):
        if k.get("device") is not None and torch.device(k["device"]).type == "cuda":
            raise acc("CUDA error: out of memory")
        return real(*a, **k)
    monkeypatch.setattr(R.iref, "run", run)
    cp = compile_program(prog, "cuda", "float32")
    cp([t.cuda() for t in inputs])
    assert cp.verified and cp.end_to_end_device == "cpu"
