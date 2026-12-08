"""The GPU half of the live checks (docs/LIVE.md, plan 0.4 item 11). Owed: written, not run on a GPU
yet (OWED_GPU.md, "Live checks"). Skips without CUDA (ROCm builds report CUDA too).

TRUESTAR_OWED_OUT=file.json writes the measured cost and latency."""

import json
import os
import time

import pytest
import torch

from truestar.live import LiveGuard, LiveMismatchError, LivePolicy, compare, device_digest, flip_bit, with_bit_flip

OWED = "owed: needs a CUDA or ROCm GPU (OWED_GPU.md, Live checks)"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason=OWED)


@pytest.fixture(scope="module")
def program():
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    ex = CompiledExecutor("cuda", "float32", policy_invariant=True)

    @truestar.native(executor=ex)
    def mlp(x: Tensor["B", 256], w1: Tensor[256, 1024], w2: Tensor[1024, 256]) -> Tensor["B", 256]:
        return ops.softmax(ops.gelu(x @ w1) @ w2, dim=-1)

    g = torch.Generator().manual_seed(0)
    w1 = (0.05 * torch.randn(256, 1024, generator=g)).cuda()
    w2 = (0.05 * torch.randn(1024, 256, generator=g)).cuda()
    return mlp, w1, w2


def test_device_digest_on_cuda_equals_the_cpu_digest():
    """Integer sums do not depend on order: the CUDA digest of a tensor equals its CPU digest, and a
    single bit flip made on the device changes it."""
    x = torch.randn(1 << 20, generator=torch.Generator().manual_seed(1))
    assert torch.equal(device_digest(x.cuda()).cpu(), device_digest(x))
    y = flip_bit(x.cuda(), index=123457, bit=9)
    assert not torch.equal(device_digest(y).cpu(), device_digest(x))


def test_guard_on_a_cuda_program_no_false_alarm_and_a_flip_caught(program):
    mlp, w1, w2 = program
    g = LiveGuard(mlp)
    for i in range(50):
        g(torch.randn(512, 256, generator=torch.Generator().manual_seed(i)).cuda(), w1, w2)
    assert g.stats.mismatches == 0 and g.stats.checked == 50
    bad = LiveGuard(mlp, twin=with_bit_flip(mlp, calls=[7], index=1000, bit=30))
    for i in range(10):
        x = torch.randn(512, 256, generator=torch.Generator().manual_seed(i)).cuda()
        if i == 7:
            with pytest.raises(LiveMismatchError):
                bad(x, w1, w2)
        else:
            bad(x, w1, w2)


def test_twin_on_a_second_stream_agrees(program):
    mlp, w1, w2 = program
    side = torch.cuda.Stream()

    def twin(*a):
        with torch.cuda.stream(side):
            out = mlp(*a)
        side.synchronize()
        return out

    g = LiveGuard(mlp, twin=twin)
    for i in range(20):
        g(torch.randn(512, 256, generator=torch.Generator().manual_seed(i)).cuda(), w1, w2)
    assert g.stats.mismatches == 0


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="owed: needs 2 GPUs (OWED_GPU.md, Live checks)")
def test_twin_on_a_second_gpu_agrees():
    """The same policy_invariant program on cuda:0 and cuda:1, compared bit for bit on every call."""
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    progs = []
    for d in (0, 1):
        ex = CompiledExecutor(f"cuda:{d}", "float32", policy_invariant=True)

        @truestar.native(executor=ex)
        def f(x: Tensor["B", 256], w: Tensor[256, 256]) -> Tensor["B", 256]:
            return ops.tanh(x @ w)

        progs.append(f)
    w = 0.1 * torch.randn(256, 256, generator=torch.Generator().manual_seed(3))
    g = LiveGuard(lambda x: progs[0](x.cuda(0), w.cuda(0)), twin=lambda x: progs[1](x.cuda(1), w.cuda(1)))
    for i in range(20):
        g(torch.randn(128, 256, generator=torch.Generator().manual_seed(i)))
    assert g.stats.mismatches == 0


def test_cost_and_latency_measurement(program):
    """A measurement: cost (LiveStats.cost, one check over one call times the share checked) and the
    wall time per call at rate 1, 0.1 and 0.01 against the unguarded program, and the detection
    latency of a flip under inline and behind timing. The program is warmed first, so no compile
    lands in a timed call. The only bound: the cost falls with the rate (the 2026-12-07 row 6 anomaly,
    rate 0.1 above rate 1, tests/test_live.py::test_cost_falls_with_the_rate_on_a_cold_program)."""
    mlp, w1, w2 = program
    x = torch.randn(4096, 256, generator=torch.Generator().manual_seed(9)).cuda()
    for _ in range(5):
        mlp(x, w1, w2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        mlp(x, w1, w2)
    torch.cuda.synchronize()
    rows = {"bare": {"wall_ms_per_call": (time.perf_counter() - t0) / 200 * 1e3}}
    for rate in (1.0, 0.1, 0.01):
        g = LiveGuard(mlp, policy=LivePolicy(rate=rate, seed=1))
        t0 = time.perf_counter()
        for _ in range(200):
            g(x, w1, w2)
        torch.cuda.synchronize()
        rows[f"rate_{rate}"] = {"checked": g.stats.checked, "cost": g.stats.cost,
                                "wall_ms_per_call": (time.perf_counter() - t0) / 200 * 1e3,
                                "check_ms_per_check": g.stats.twin_s / g.stats.checked * 1e3,
                                "primary_ms_per_check": g.stats.checked_primary_s / g.stats.checked * 1e3}
    for timing in ("inline", "behind"):
        g = LiveGuard(mlp, twin=with_bit_flip(mlp, calls=[3]), policy=LivePolicy(timing=timing))
        t0 = time.perf_counter()
        for i in range(10):
            try:
                g(x, w1, w2)
            except LiveMismatchError:
                break
        if timing == "behind":
            try:
                g.close()
            except LiveMismatchError:
                pass
        det = g.stats.detections[0]
        rows[f"latency_{timing}"] = {"call": det.call, "seen_at": det.seen_at, "latency_s": det.latency_s,
                                     "wall_s": time.perf_counter() - t0}
    out = os.environ.get("TRUESTAR_OWED_OUT")
    if out:
        with open(out, "w") as f:
            json.dump({"device": torch.cuda.get_device_name(0), "rows": rows}, f, indent=1)
    assert rows["rate_1.0"]["checked"] == 200 and compare(mlp(x, w1, w2), mlp(x, w1, w2)) is None
    assert rows["rate_1.0"]["cost"] > rows["rate_0.1"]["cost"] > rows["rate_0.01"]["cost"] > 0
