"""Windows commit memory and the float64 checks (docs/VERIFY_COST.md, Out of commit on Windows).

The CPU allocator of torch 2.11 writes to memory it failed to commit for blocks of about 16 to 200
MB: the process dies with an access violation instead of an error. The SmolLM2-360M serve warm up
died this way on a 16 GB laptop (0xC0000005 at c10.dll+0x8EC04, under Tensor.to). Here a job object
caps the commit of a child process, which is what a full page file does to VirtualAlloc.

* the reference interpreter near the limit raises TS1650 (it faulted before);
* parameters are widened one reader at a time, with the same bits.
"""

import subprocess
import sys
import textwrap

import pytest
import torch

from truestar import ir
from truestar.ir.core import Builder
from truestar.kernel import verify as KV

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows commit accounting")

CAP = '''
import ctypes, sys
from ctypes import wintypes as w
k = ctypes.WinDLL("kernel32", use_last_error=True)
class Limits(ctypes.Structure):
    _fields_ = [("t", ctypes.c_int64 * 2), ("flags", w.DWORD), ("ws", ctypes.c_size_t * 2), ("active", w.DWORD),
                ("affinity", ctypes.c_size_t), ("cls", w.DWORD * 2), ("io", ctypes.c_uint64 * 6),
                ("process", ctypes.c_size_t), ("job", ctypes.c_size_t), ("peaks", ctypes.c_size_t * 2)]
k.CreateJobObjectW.restype = w.HANDLE
k.GetCurrentProcess.restype = w.HANDLE
k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
lim = Limits()
lim.flags, lim.process = 0x100, 4 << 30
job = k.CreateJobObjectW(None, None)
assert k.SetInformationJobObject(job, 9, ctypes.byref(lim), ctypes.sizeof(lim))
assert k.AssignProcessToJobObject(job, k.GetCurrentProcess())
'''


def chain(n_params, size):
    b = Builder("chain")
    x = b.input("x", torch.float32, (size,))
    for i in range(n_params):
        x = b.op("add", x, b.param(f"p{i}", torch.full((size,), 0.1 * (i + 1), dtype=torch.float32)))
    return b.build([x])


@windows
def test_the_reference_raises_ts1650_before_the_allocator_faults():
    body = CAP + textwrap.dedent('''
        import torch
        from truestar import ir
        from truestar.ir.core import Builder
        size = 3 << 20                       # 24 MB a float64 value, 400 of them kept: 9.6 GB against 4
        b = Builder("chain")
        x = b.input("x", torch.float32, (size,))
        p = b.param("p", torch.ones(size))
        for _ in range(400):
            x = b.op("add", x, p)
        try:
            ir.run(b.build([x]), torch.ones(size), return_all=True)
        except MemoryError as e:
            print("RAISED", type(e).__name__, str(e)[:60], flush=True)
    ''')
    r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "RAISED VerifyMemoryError [TS1650]" in r.stdout, (r.returncode, r.stdout, r.stderr[-800:])


@windows
def test_commit_available_follows_the_job_limit():
    body = CAP + textwrap.dedent('''
        import torch
        from truestar.kernel.verify import commit_available
        a = commit_available()
        keep = torch.ones(64 << 20)          # 256 MB
        b = commit_available()
        print("SEEN", a < 4 << 30, 200 << 20 < a - b < 500 << 20, flush=True)
    ''')
    r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, timeout=600)
    assert "SEEN True True" in r.stdout, (r.returncode, r.stdout, r.stderr[-800:])


def test_the_guard_refuses_by_the_reserve_and_ignores_small_blocks(monkeypatch):
    from truestar.tolerance import VerifyMemoryError
    monkeypatch.setattr(KV, "commit_available", lambda: 1 << 30)
    monkeypatch.delenv("TRUESTAR_VERIFY_COMMIT_RESERVE_MB", raising=False)
    KV.commit_guard(64 << 20)
    KV.commit_guard(1 << 20)
    with pytest.raises(VerifyMemoryError, match="TS1650"):
        KV.commit_guard(256 << 20)
    monkeypatch.setenv("TRUESTAR_VERIFY_COMMIT_RESERVE_MB", "0")
    KV.commit_guard(256 << 20)
    monkeypatch.setattr(KV, "commit_available", lambda: None)
    KV.commit_guard(1 << 40)


def test_parameters_are_widened_at_their_first_reader_with_the_same_bits(monkeypatch):
    from truestar.ir import reference as iref
    prog = chain(6, 1000)
    x = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    want = x.double()
    for i in range(6):
        want = want + prog.param_data[f"p{i}"].double()
    live, most = set(), [0]
    real_to, real_add = iref._to_host, iref.IMPLS["add"]
    by_id = {id(t): n for n, t in prog.param_data.items()}

    def to_host(t):
        if id(t) in by_id:
            live.add(by_id[id(t)])
        return real_to(t)

    def add(attrs, args, shape):
        most[0] = max(most[0], len(live))
        live.clear()
        return real_add(attrs, args, shape)

    monkeypatch.setattr(iref, "_to_host", to_host)
    monkeypatch.setitem(iref.IMPLS, "add", add)
    (got,) = ir.run(prog, x)
    assert torch.equal(got, want) and most[0] == 1


def test_a_parameter_returned_as_an_output_is_still_converted():
    b = Builder("param_out")
    x = b.input("x", torch.float32, (3,))
    p = b.param("p", torch.arange(3, dtype=torch.float32))
    prog = b.build([b.op("add", x, x), p])
    out = ir.run(prog, torch.ones(3))
    assert out[1].dtype == torch.float64 and out[1].tolist() == [0.0, 1.0, 2.0]
