"""Memory bounded float64 verification (docs/VERIFY_COST.md, "Memory bound"): the sigma of a
contraction or a sum is computed in blocks within TRUESTAR_VERIFY_BLOCK_MB, derive holds fewer
float64 copies of the outputs, the CPU noise is drawn ahead with the very same stream, and a
derivation that does not fit raises [TS1650] instead of faulting. Verdicts and errors are the
same as before."""


import pytest
import torch
import torch.nn as nn

from truestar import ir, tolerance as TL, train as T
from truestar.ir import reference as iref


def _loop_sigma(x, y, u):
    """The plain chunk loop of _partial_sum_sigma (its definition)."""
    s = acc = lin = smax = None
    ex = 0.0
    for k0 in range(0, x.shape[-1], TL.CHUNK):
        xb, yb = x[..., k0:k0 + TL.CHUNK], y[..., k0:k0 + TL.CHUNK, :]
        p, a = xb @ yb, xb.abs() @ yb.abs()
        s0 = torch.zeros_like(p) if s is None else s
        ex = ex + TL._chunk_square_sum(float(xb.shape[-1]), s0, p, (xb * xb) @ (yb * yb))
        s = p if s is None else s + p
        m = s.abs() + a
        acc = m.pow(2) * xb.shape[-1] if acc is None else acc + m.pow(2) * xb.shape[-1]
        lin = m * xb.shape[-1] if lin is None else lin + m * xb.shape[-1]
        smax = s.abs() if smax is None else torch.maximum(smax, s.abs())
    ok = TL._independent((x != 0).to(x.dtype) @ (y != 0).to(y.dtype), s, (x * x) @ (y * y), smax, u)
    return torch.where(ok, u * torch.sqrt(torch.minimum(acc, ex)), u * lin)


@pytest.mark.parametrize("xs,ys", [((70, 1000), (1000, 45)), ((2, 3, 40, 70), (3, 70, 33)),
                                   ((9, 33), (33, 1)), ((5, 20), (20, 7))])
def test_tiled_partial_sums_match_the_chunk_loop(xs, ys, monkeypatch):
    """A tiny block budget splits the output into many tiles (rows and columns) and takes the in
    place chunk loop; the bound is the chunk loop's within float64 rounding, for random terms and a
    constant (the linear tier), and want_sq returns sum (x y)^2."""
    monkeypatch.setattr(TL, "block_budget_bytes", lambda: 8 * TL._TILE_ARRAYS * 64)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(xs, dtype=torch.float64, generator=g)
    y = torch.randn(ys, dtype=torch.float64, generator=g)
    for xx in (x, torch.ones_like(x)):
        a, sq = TL._partial_sum_sigma(xx, y, 2.0 ** -24, want_sq=True)
        b = _loop_sigma(xx, y, 2.0 ** -24)
        assert a.shape == b.shape
        assert float(((a - b).abs() / b.abs()).max()) < 1e-14
        assert torch.allclose(sq, (xx * xx) @ (y * y), rtol=1e-14, atol=0)


def test_partial_sum_of_an_empty_contraction_is_zero():
    x, y = torch.zeros(3, 0, dtype=torch.float64), torch.zeros(0, 4, dtype=torch.float64)
    assert torch.equal(TL._partial_sum_sigma(x, y, 2.0 ** -24), torch.zeros(3, 4, dtype=torch.float64))


def test_row_blocked_running_sigma_is_the_same(monkeypatch):
    g = torch.Generator().manual_seed(1)
    t = torch.randn(37, 300, dtype=torch.float64, generator=g)
    t[3] = 0.25                                    # a constant row: the rigorous tier
    whole = TL._running_sigma(t, 2.0 ** -24)
    monkeypatch.setattr(TL, "block_budget_bytes", lambda: 8 * 12 * 300 * 4)   # 4 rows a block
    blocked = TL._running_sigma(t, 2.0 ** -24)
    assert torch.allclose(whole, blocked, rtol=1e-14, atol=0)


def _mlp_step(width=512, batch=8):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10)).eval()
    x = torch.randn(batch, width)
    y = torch.randint(0, 10, (batch,))
    prog = ir.import_module(m, (x,), name="vm")
    st = T.build_train_step(prog, T.CrossEntropy(), T.AdamW(1e-3), params=m)
    ins = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        ins.append(x if i == 0 else y if i == 1 else torch.tensor(1e-3) if n == "lr" else st.initial[n].float())
    fl = [k for k, v in enumerate(st.program.outputs) if v.type.dtype.is_floating_point]

    def fn(*xs):
        # on the inputs' device: iref.run computes on the CPU unless told otherwise, so a CUDA
        # derivation's reference would land on the host whatever its device (test_cuda_derivation...)
        dev = next((x.device for x in xs if isinstance(x, torch.Tensor)), None)
        r = iref.run(st.program, *xs, device=None if dev is None or dev.type == "cpu" else dev)
        return tuple(r[k] for k in fl)
    return fn, tuple(ins), st


def _live_peak(f):
    """Peak of the bytes torch's CPU allocator holds while f runs, from the profiler's allocation
    and free events in order. Unlike the resident set it does not depend on the C heap (Windows
    kept 2.3 copies resident for a live peak of 7.9, glibc 8.7 with freed blocks unmapped) and
    gives the same number every run."""
    from torch.profiler import ProfilerActivity, profile
    # CUDA activity too where there is a GPU, and only the host allocator's events counted: a
    # process whose first profiler session traced the CPU alone saw no CUDA kernel in any later
    # session (torch 2.14.1, Triton 3.8.0: tests/test_decode_step_launches.py and the launch counts
    # of tests/test_source_order.py read 0 after this helper ran in the same process)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts, profile_memory=True) as prof:
        out = f()
    events = sorted((e for e in prof.profiler.kineto_results.events()
                     if e.name() == "[memory]" and e.device_type() == torch.autograd.DeviceType.CPU),
                    key=lambda e: e.start_ns())
    cur = peak = 0
    for e in events:
        cur += e.nbytes()
        peak = max(peak, cur)
    return out, peak


def test_derive_holds_few_float64_copies_of_the_outputs(monkeypatch):
    """A training step whose outputs (weights, AdamW moments) dominate memory: derive's live peak
    stays under 9.5 float64 copies of the outputs, measured 7.9 (the reference, the rounded run in
    float32, the sum of squares, and one run in flight with its own inputs, outputs, noise and
    sigma). Before: a widened master copy of the inputs, the rounded run's inputs, a full second
    reference run and two runs' outputs at once, measured 12.1. The noise drawn ahead has its own
    budget (TRUESTAR_VERIFY_PREFETCH_MB), off here so the number is the same every run."""
    monkeypatch.setenv("TRUESTAR_VERIFY_PREFETCH_MB", "0")
    fn, ins, _ = _mlp_step(width=1024)
    got = tuple(o.float() for o in fn(*ins))
    out_bytes = sum(8 * o.numel() for o in got)
    TL.derive(fn, ins, like=got, cache=False)            # warm up (allocator, imports)
    tol, peak = _live_peak(lambda: TL.derive(fn, ins, like=got, cache=False))
    assert all(o.ok for o in tol.check(got, explain=False).outputs)
    assert 0 < peak < 9.5 * out_bytes, (peak / out_bytes, out_bytes)


def test_rounded_outputs_are_kept_compact_with_the_same_values():
    fn, ins, _ = _mlp_step(width=64)
    got = tuple(o.float() for o in fn(*ins))
    tol = TL.derive(fn, ins, like=got, cache=False)
    assert isinstance(tol.rounded, TL._Compact)
    assert any(t.dtype == torch.float32 for t in tol.rounded._items)
    for r in tol.rounded:
        assert r.dtype == torch.float64
    assert len(list(tol.rounded)) == len(tol.reference)


def test_noise_drawn_ahead_is_the_same_stream(monkeypatch):
    """The second thread's draws equal drawing each when needed, and a run that leaves the plan
    (a shape not in it) continues the exact stream from where it left."""
    shapes = [(5,), (7, 3), (2,), (11,)]
    g1 = torch.Generator().manual_seed(7)
    direct = [torch.randn(s, generator=g1, dtype=torch.float64) for s in shapes[:2]]
    direct.append(torch.randn((4,), generator=g1, dtype=torch.float64))    # off the plan
    direct.append(torch.randn((2,), generator=g1, dtype=torch.float64))
    g2 = torch.Generator().manual_seed(7)
    pf = TL._NoisePrefetch(g2, shapes, max_bytes=16)
    got = [pf.take((5,)), pf.take((7, 3))]
    assert pf.take((4,)) is None                   # stops the thread, rewinds the generator
    got.append(torch.randn((4,), generator=g2, dtype=torch.float64))
    got.append(torch.randn((2,), generator=g2, dtype=torch.float64))
    for a, b in zip(direct, got):
        assert torch.equal(a, b)
    pf.close()


def test_derive_with_and_without_prefetch_is_bitwise_the_same(monkeypatch):
    fn, ins, _ = _mlp_step(width=128)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setattr(TL, "PREFETCH_MIN_BYTES", 0)
    monkeypatch.setenv("TRUESTAR_VERIFY_PREFETCH_MB", "0.01")
    a = TL.derive(fn, ins, like=got, cache=False)
    monkeypatch.setenv("TRUESTAR_VERIFY_PREFETCH_MB", "0")
    b = TL.derive(fn, ins, like=got, cache=False)
    for x, y in zip(a.sigma, b.sigma):
        assert torch.equal(x, y)


def test_a_derivation_past_the_host_reserve_raises_ts1650(monkeypatch):
    fn, ins, _ = _mlp_step(width=64)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", str(10 ** 9))      # more than any host has
    with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]") as e:
        TL.derive(fn, ins, like=got, cache=False)
    assert e.value.code == "TS1650" and e.value.available > 0
    # the growth budget alone: no host reserve, so a loaded host (0.3 to 1.25 GB available on the
    # shared CPU test box) cannot trip the reserve check before the budget check this part is about
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", "0")
    monkeypatch.setenv("TRUESTAR_VERIFY_MEM_MB", "0.001")               # growth budget
    monkeypatch.setattr(TL, "GUARD_INTERVAL", 0.0)
    with pytest.raises(TL.VerifyMemoryError, match="TRUESTAR_VERIFY_MEM_MB"):
        TL.derive(fn, ins, like=got, cache=False)


def test_a_failed_allocation_becomes_ts1650(monkeypatch):
    fn, ins, _ = _mlp_step(width=64)
    got = tuple(o.float() for o in fn(*ins))

    def boom(*a, **k):
        raise RuntimeError("[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough "
                           "memory: you tried to allocate 1073741824 bytes.")
    monkeypatch.setattr(TL, "_running_sigma", boom)
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", "0")    # the allocation failure, not the host reserve
    with pytest.raises(TL.VerifyMemoryError, match="out of host memory"):
        TL.derive(fn, ins, like=got, cache=False)


def test_the_compiled_step_raises_ts1650_instead_of_falling_back(monkeypatch):
    """The end to end derived verdict of a training step that cannot fit says so with TS1650; it
    used to be swallowed (the weaker fixed bar decided, or the process faulted)."""
    from truestar.compiler import compile_program
    _, ins, st = _mlp_step(width=64)
    # no program record from an earlier run may stand for this call (the default cache directory
    # persists on a test machine, and a replayed record never derives)
    monkeypatch.setenv("TRUESTAR_COMPILE_CACHE", "0")
    cp = compile_program(st.program, "cpu", "float32", end_to_end="derived")
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", str(10 ** 9))
    with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]"):
        cp([t.clone() for t in ins], update=upd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_derivation_held_on_the_host_gives_the_same_sigma(monkeypatch):
    fn, ins, _ = _mlp_step(width=128)
    ins = tuple(t.cuda() for t in ins)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setenv("TRUESTAR_VERIFY_OFFLOAD", "0")
    a = TL.derive(fn, ins, like=got, cache=False)
    monkeypatch.setenv("TRUESTAR_VERIFY_OFFLOAD", "1")
    b = TL.derive(fn, ins, like=got, cache=False)
    assert b.reference[0].device.type == "cpu" and a.reference[0].device.type == "cuda"
    for x, y in zip(a.sigma, b.sigma):
        assert torch.equal(x.cpu(), y)
    ra, rb = a.check(got, explain=False), b.check(got, explain=False)
    assert [o.ok for o in ra.outputs] == [o.ok for o in rb.outputs]
    assert [o.max_err for o in ra.outputs] == [o.max_err for o in rb.outputs]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("samples", [3, 5, 6])
def test_cuda_host_held_sigma_is_the_device_sigma_for_any_sample_count(monkeypatch, samples):
    """sigma = sqrt(sum of squares / samples). torch's CUDA division by a Python number multiplies by
    the rounded reciprocal, while the CPU divides: with 8 samples (the default, a power of two) both are
    exact, with 3, 5 or 6 the host held sigma was one ulp off the device held one on some elements."""
    fn, ins, _ = _mlp_step(width=128)
    ins = tuple(t.cuda() for t in ins)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setenv("TRUESTAR_VERIFY_OFFLOAD", "0")
    a = TL.derive(fn, ins, like=got, cache=False, samples=samples)
    monkeypatch.setenv("TRUESTAR_VERIFY_OFFLOAD", "1")
    b = TL.derive(fn, ins, like=got, cache=False, samples=samples)
    assert b.sigma[0].device.type == "cpu" and a.sigma[0].device.type == "cuda"
    differ = [i for i, (x, y) in enumerate(zip(a.sigma, b.sigma)) if not torch.equal(x.cpu(), y)]
    assert not differ, f"sigma tensors {differ} of {len(a.sigma)} differ between device and host held"


def test_fast_noise_is_deterministic_and_keeps_the_verdicts(monkeypatch):
    """TRUESTAR_VERIFY_NOISE=fast: other normal numbers (counter keyed streams on several threads),
    the same for a seed whatever the thread count; verdicts and errors match the exact stream's,
    a wrong output still fails."""
    monkeypatch.setattr(TL, "NOISE_CHUNK", 64)
    fn, ins, _ = _mlp_step(width=128)
    got = tuple(o.float() for o in fn(*ins))
    bad = list(got)
    bad[3] = bad[3] * (1 + 3e-5)
    exact = TL.derive(fn, ins, like=got, cache=False)
    monkeypatch.setenv("TRUESTAR_VERIFY_NOISE", "fast")
    monkeypatch.setattr(TL, "_NOISE_POOL", [])
    monkeypatch.setenv("TRUESTAR_VERIFY_NOISE_THREADS", "1")
    one = TL.derive(fn, ins, like=got, cache=False)
    monkeypatch.setattr(TL, "_NOISE_POOL", [])
    monkeypatch.setenv("TRUESTAR_VERIFY_NOISE_THREADS", "4")
    four = TL.derive(fn, ins, like=got, cache=False)
    for x, y in zip(one.sigma, four.sigma):
        assert torch.equal(x, y)
    assert any(not torch.equal(x, y) for x, y in zip(exact.sigma, one.sigma))
    for out in (tuple(got), tuple(bad)):
        re, rf = exact.check(out, explain=False), one.check(out, explain=False)
        assert [o.ok for o in re.outputs] == [o.ok for o in rf.outputs]
        assert [o.max_err for o in re.outputs] == [o.max_err for o in rf.outputs]
    assert not exact.check(tuple(bad), explain=False).ok


def test_the_host_guards_work_without_psutil(monkeypatch):
    """Fails on the code before: without psutil the host memory queries returned None and the
    TS1650 guards were silently off (both TS1650 tests above passed on Linux and did not raise on
    a Windows test machine whose environment lacks psutil)."""
    import sys
    monkeypatch.setitem(sys.modules, "psutil", None)          # import psutil raises ImportError
    avail, rss = TL._host_available(), TL._rss()
    assert isinstance(avail, int) and avail > 0 and isinstance(rss, int) and rss > 0
    fn, ins, _ = _mlp_step(width=64)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setenv("TRUESTAR_VERIFY_RESERVE_MB", str(10 ** 9))
    with pytest.raises(TL.VerifyMemoryError, match=r"\[TS1650\]"):
        TL.derive(fn, ins, like=got, cache=False)


def test_a_derivation_fits_on_the_device_only_when_the_whole_run_does():
    GB = 1 << 30
    # the 94M step (2.26 GB a copy, a 7.2 GB reference run, 1 GB memo, 256 MB blocks) needs 16.4 GB beyond
    # what is held and the card's reserve: it stays on the host of a 16 GB card, fits a 24 GB one
    args = dict(rest=int(4.5 * GB), peak=int(7.2 * GB), memo_cap=GB, block=256 << 20)
    assert not TL._room_to_hold(free=int(14.5 * GB), total=16 * GB, **args)
    assert TL._room_to_hold(free=20 * GB, total=24 * GB, **args)
    assert not TL._room_to_hold(free=16 * GB, total=24 * GB, **args)                      # reserve 2.4 GB of 24
    assert not TL._room_to_hold(free=20 * GB, total=24 * GB, **dict(args, peak=int(11 * GB)))   # a bigger run
    # the reserve is a tenth of a big card: 1 + 1.25 + 8 = 10.25 GB
    assert TL._room_to_hold(free=int(10.5 * GB), total=80 * GB, rest=GB, peak=GB, memo_cap=0, block=0)
    assert not TL._room_to_hold(free=int(9.9 * GB), total=80 * GB, rest=GB, peak=GB, memo_cap=0, block=0)


def test_outputs_streamed_to_the_hold_one_at_a_time_give_the_same_derivation(monkeypatch):
    """The held tensors on a second device (here a CPU derivation told to hold on the CPU: the code path of
    a CUDA derivation held on the host) take each run's outputs one at a time; reference, rounded run and
    the verdicts are bitwise those of the plain derivation, sigma differs only by the exact NumPy sqrt of
    the hosted path (torch's AVX512 sqrt is one ulp off on about 1% of elements)."""
    fn, ins, _ = _mlp_step(width=64)
    got = tuple(o.float() for o in fn(*ins))
    plain = TL.derive(fn, ins, like=got, cache=False)
    monkeypatch.setattr(TL, "_hold_plan", lambda device, likes, force_host=False: (torch.device("cpu"), False))
    held = TL.derive(fn, ins, like=got, cache=False)
    for x, y in zip(plain.reference, held.reference):
        assert torch.equal(x, y)
    for x, y in zip(plain.sigma, held.sigma):
        assert float(((x - y).abs() / x.abs().clamp_min(1e-300)).max()) <= 2.3e-16
    bad = list(got)
    bad[3] = bad[3] * (1 + 3e-5)
    for out in (tuple(got), tuple(bad)):
        a, b = plain.check(out, explain=False), held.check(out, explain=False)
        assert [o.ok for o in a.outputs] == [o.ok for o in b.outputs]
    assert not held.check(tuple(bad), explain=False).ok and held.check(tuple(got), explain=False).ok


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_auto_hold_decides_after_the_reference_run_and_retries_on_the_host_after_an_oom(monkeypatch):
    fn, ins, _ = _mlp_step(width=128)
    ins = tuple(t.cuda() for t in ins)
    got = tuple(o.float() for o in fn(*ins))
    monkeypatch.setenv("TRUESTAR_VERIFY_OFFLOAD", "auto")
    monkeypatch.setattr(TL, "_hold_plan", lambda device, likes, force_host=False: (
        (torch.device("cpu"), False) if force_host else (None, True)))   # a derivation too big for a quarter of the card
    monkeypatch.setattr(TL, "_room_to_hold", lambda *a, **k: True)
    dev = TL.derive(fn, ins, like=got, cache=False)
    assert dev.reference[0].device.type == "cuda"
    monkeypatch.setattr(TL, "_room_to_hold", lambda *a, **k: False)
    host = TL.derive(fn, ins, like=got, cache=False)
    assert host.reference[0].device.type == "cpu"
    for x, y in zip(dev.sigma, host.sigma):
        assert torch.equal(x.cpu(), y)                 # a device hold and a host hold give the same sigma
    real, calls = TL._derive_runs, []

    def oom_first(*a, **k):
        calls.append(a[-1] if len(a) > 10 else k.get("force_host"))
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("planted")
        return real(*a, **k)
    monkeypatch.setattr(TL, "_room_to_hold", lambda *a, **k: True)
    monkeypatch.setattr(TL, "_derive_runs", oom_first)
    again = TL.derive(fn, ins, like=got, cache=False)
    assert len(calls) == 2 and again.reference[0].device.type == "cpu"
