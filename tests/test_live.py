"""truestar.live: exact redundancy at run time (docs/LIVE.md, plan 0.4 item 11).

CPU tests. Each one fails on the base commit (no truestar.live there) and passes here. The GPU half
(a CUDA twin, device side flips, the cost on the ranking machine) is in tests/test_live_gpu.py and is
owed (OWED_GPU.md).
"""

import os
import warnings

import numpy as np
import pytest
import torch

from truestar.codes import ts_code_of
from truestar.live import (LiveGuard, LiveInputsMutatedError, LiveLaneFencedError, LiveMismatchError, LivePolicy,
                           LivePolicyError, LiveTreeError, compare, device_digest, flip_bit, leaves, live, seal,
                           with_bit_flip)

# ----------------------------------------------------------------------------- bits


def test_compare_reads_bits_not_values():
    assert compare(torch.zeros(4), torch.zeros(4)) is None
    d = compare(torch.zeros(4), -torch.zeros(4))           # equal values, other bits
    assert d is not None and d.what == "bits" and d.count == 4 and d.index == 0
    nan_a = torch.tensor([float("nan")])
    nan_b = nan_a.clone()
    nan_b.view(torch.int32)[0] ^= 1                          # another NaN payload
    assert compare(nan_a, nan_a.clone()) is None             # a NaN equals itself by bits
    assert compare(nan_a, nan_b).what == "bits"
    assert compare(np.float32([0.0]), np.float32([-0.0])).what == "bits"
    assert compare(torch.ones(2), torch.ones(2, dtype=torch.float64)).what == "dtype"
    assert compare(torch.ones(2), torch.ones(3)).what == "shape"
    assert compare({"a": torch.ones(1)}, {"b": torch.ones(1)}).what == "structure"
    assert compare((1.0, "x", None), (1.0, "x", None)) is None
    assert compare((1.0,), (-1.0,)).what == "bits"


def test_compare_names_the_leaf_and_first_element():
    a = {"loss": torch.tensor(1.5), "grads": [torch.zeros(5), torch.arange(6.0)]}
    b = {"loss": torch.tensor(1.5), "grads": [torch.zeros(5), flip_bit(torch.arange(6.0), index=4, bit=0)]}
    d = compare(a, b)
    assert d.path == "/grads[1]" and d.index == 4 and d.count == 1
    assert "first at flat index 4" in d.text()


def test_seal_is_equal_for_equal_bits_only():
    t = {"x": torch.arange(5.0), "y": np.int32([1, 2]), "s": "a"}
    assert seal(t) == seal({"s": "a", "y": np.int32([1, 2]), "x": torch.arange(5.0)})   # key order free
    assert seal(t) != seal({"x": flip_bit(torch.arange(5.0), 2, 7), "y": np.int32([1, 2]), "s": "a"})
    assert seal(np.float32([1])) != seal(np.float64([1]))
    assert seal(torch.ones(2, 3)) != seal(torch.ones(3, 2))


def test_unsupported_leaf_is_refused_with_a_code():
    with pytest.raises(LiveTreeError) as e:
        list(leaves({"x": object()}))
    assert ts_code_of(e.value) == "TS2303"


def test_device_digest_sees_every_single_bit_flip():
    """A flip of any one bit changes the digest (the proof in device_digest's docstring), for
    float32, float16 and int8 data; equal bits give equal digests."""
    for x in (torch.randn(16, generator=torch.Generator().manual_seed(0)),
              torch.randn(9, generator=torch.Generator().manual_seed(1)).half(),
              torch.arange(-7, 6, dtype=torch.int8)):
        base = device_digest(x)
        assert torch.equal(base, device_digest(x.clone()))
        nbits = 8 * x.element_size()
        for i in range(x.numel()):
            for b in range(nbits):
                assert not torch.equal(base, device_digest(flip_bit(x, i, b))), (x.dtype, i, b)


def test_device_digest_does_not_depend_on_layout():
    x = torch.randn(6, 7, generator=torch.Generator().manual_seed(2))
    assert torch.equal(device_digest(x.t().contiguous().t()), device_digest(x))
    assert device_digest(torch.zeros(0)).tolist()[-1] == 0


# ----------------------------------------------------------------------------- guard


def _f(x):
    return {"y": torch.tanh(x) * 3, "s": (x * x).sum()}


def test_every_call_policy_refuses_exactly_the_faulty_call():
    g = LiveGuard(_f, twin=with_bit_flip(_f, calls=[3], leaf=1, index=2, bit=5))
    x = torch.linspace(-2, 2, 8)
    for i in range(6):
        if i == 3:
            with pytest.raises(LiveMismatchError) as e:
                g(x)
            assert ts_code_of(e.value) == "TS2300" and e.value.call == 3
            assert e.value.difference.path == "/y" and e.value.difference.index == 2
        else:
            assert compare(g(x), _f(x)) is None
    assert g.stats.calls == 6 and g.stats.checked == 6 and g.stats.mismatches == 1
    assert g.stats.detections[0].call == g.stats.detections[0].seen_at == 3


def test_alarm_policy_returns_the_result_and_warns():
    seen = []
    g = LiveGuard(_f, twin=with_bit_flip(_f, calls=[1]), policy=LivePolicy(on_mismatch="alarm"),
                  on_alarm=lambda i, d: seen.append((i, d.path)))
    x = torch.ones(3)
    g(x)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = g(x)
    assert compare(out, _f(x)) is None
    assert seen == [(1, "/s")]
    assert any("TS2304" in str(m.message) for m in w)


def test_strikes_fence_the_lane_until_reset():
    g = LiveGuard(_f, twin=with_bit_flip(_f, calls=range(100)), policy=LivePolicy(on_mismatch="alarm", strikes=2))
    x = torch.ones(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g(x)
        g(x)
    assert g.stats.fenced
    with pytest.raises(LiveLaneFencedError) as e:
        g(x)
    assert ts_code_of(e.value) == "TS2301"
    g.reset()
    assert not g.stats.fenced


def test_rate_picks_are_seeded_and_reproducible():
    def picks(seed, rate, n=2000):
        return [i for i in range(n) if LivePolicy(rate=rate, seed=seed, first=0).picks(i)]

    a, b = picks(7, 0.1), picks(7, 0.1)
    assert a == b and abs(len(a) / 2000 - 0.1) < 0.025
    assert picks(8, 0.1) != a
    assert picks(7, 0.0) == [] and len(picks(7, 1.0)) == 2000
    assert [i for i in range(10) if LivePolicy(every=4, first=0).picks(i)] == [0, 4, 8]
    assert [i for i in range(5) if LivePolicy(rate=0.0, first=2).picks(i)] == [0, 1]


def test_rate_guard_checks_only_picked_calls():
    pol = LivePolicy(rate=0.25, seed=3, first=0)
    g = LiveGuard(_f, policy=pol)
    for i in range(40):
        g(torch.full((2,), float(i)))
    assert g.stats.checked == sum(pol.picks(i) for i in range(40))
    assert 0 < g.stats.checked < 40


class _QueuedDevice:
    """A device with a work queue on a virtual clock, the way a GPU runs: a launch costs the host
    ``host`` seconds and queues ``work`` device seconds; a sync waits until the queue is empty. A
    cold program adds ``cold`` host seconds (its compile) to the first launch. Counts syncs and
    launches, so the tests below do not depend on timing noise."""

    def __init__(self, host, work, cold=0.0):
        self.now, self.free, self.host, self.work, self.cold = 0.0, 0.0, host, work, cold
        self.syncs = self.launches = 0

    def perf_counter(self):
        return self.now

    def run(self, x):
        self.now += self.host + self.cold
        self.cold = 0.0
        self.free = max(self.free, self.now) + self.work
        self.launches += 1
        return x * np.float32(2)

    def sync(self, *a, **k):
        self.syncs += 1
        self.now = max(self.now, self.free)
        return None


def _on_queued_device(monkeypatch, dev):
    from truestar.live import guard as gm

    digest = gm._input_digest

    def device_digest_read(tree):        # the real input digest reads its sums to the host: a sync
        dev.sync()
        return digest(tree)

    monkeypatch.setattr(gm, "time", dev)
    monkeypatch.setattr(gm, "_sync", dev.sync)
    monkeypatch.setattr(gm, "_input_digest", device_digest_read)


def _costs(dev, rates=(1.0, 0.1, 0.01), calls=200):
    x = np.arange(8, dtype=np.float32)
    rows = {}
    for rate in rates:
        s0, l0 = dev.syncs, dev.launches
        g = LiveGuard(dev.run, policy=LivePolicy(rate=rate, seed=1))
        for _ in range(calls):
            g(x)
        dev.sync()
        rows[rate] = (g.stats, dev.syncs - 1 - s0, dev.launches - l0)
    return rows


def test_cost_is_one_check_over_one_call_times_the_share_checked(monkeypatch):
    """Row 6 (2026-12-07): the cost at rate 0.1 came out above the cost at rate 1 on the L40S (0.72
    vs 0.29) and the A10G (0.57 vs 0.23), steady over 10 runs. Cause: a call that is not checked is not
    synchronized, so the old ratio (twin seconds over all primary seconds) charged it only its host
    part (here 0.01 s of 0.11 s), and the denominator shrank faster than the twin time as the rate
    fell; on a cold program the compile of the first call also sat in the rate 1 denominator. Now
    both sides are timed the same way: the cost is one check over one checked call, times the share
    of calls checked, so it falls with the rate. On this queued device the twin is the call itself,
    so the cost must equal the share checked. Fails before (0.56 at rate 0.1, share 0.105)."""
    dev = _QueuedDevice(host=0.01, work=0.1)
    _on_queued_device(monkeypatch, dev)
    rows = _costs(dev)
    for rate, (st, syncs, launches) in rows.items():
        assert st.cost == pytest.approx(st.checked / st.calls, rel=1e-9), (rate, st.cost, st.checked)
        assert launches == st.calls + st.checked              # one twin per checked call, nothing more
        per_check = syncs / st.checked
        assert per_check == int(per_check) and per_check <= 6   # a call that is not checked never syncs
    assert rows[1.0][0].cost > rows[0.1][0].cost > rows[0.01][0].cost > 0
    assert len({syncs / st.checked for st, syncs, _ in rows.values()}) == 1


def test_cost_falls_with_the_rate_on_a_cold_program(monkeypatch):
    """The L40S and A10G pattern itself: a program whose first call compiles (here 50 s of host time
    on the virtual clock), measured at rate 1 first, then 0.1, then 0.01 as tests/test_live_gpu.py
    does. Before: 0.31, 0.56, 0.05 (rate 0.1 above rate 1). Now the cost falls with the rate."""
    dev = _QueuedDevice(host=0.01, work=0.1, cold=50.0)
    _on_queued_device(monkeypatch, dev)
    rows = _costs(dev)
    assert rows[1.0][0].cost > rows[0.1][0].cost > rows[0.01][0].cost > 0


def test_budget_caps_the_twin_cost():
    import time

    def slow(x):
        time.sleep(0.004)
        return x + 1

    g = LiveGuard(lambda x: x + 1, twin=slow, policy=LivePolicy(budget=0.5))
    for _ in range(30):
        g(torch.ones(1000))
    assert g.stats.skipped_budget > 0 and g.stats.checked < 30
    assert g.stats.checked + g.stats.skipped_budget == 30


def test_inputs_written_by_the_call_are_refused_or_cloned():
    def inplace(x):
        x.mul_(2)
        return x.clone()

    with pytest.raises(LiveInputsMutatedError) as e:
        LiveGuard(inplace)(torch.ones(3))
    assert ts_code_of(e.value) == "TS2302"
    g = LiveGuard(inplace, policy=LivePolicy(clone_inputs=True))
    x = torch.ones(3)
    out = g(x)                       # the twin ran on the copy taken before the call
    assert torch.equal(out, torch.full((3,), 2.0)) and g.stats.mismatches == 0


def test_behind_timing_reports_at_the_next_call_and_at_drain():
    g = LiveGuard(_f, twin=with_bit_flip(_f, calls=[2]), policy=LivePolicy(timing="behind"))
    x = torch.ones(4)
    for _ in range(3):
        g(x)                          # call 2 returns its (correct) primary result at once
    g._collect(g.stats.calls, block=True)
    with pytest.raises(LiveMismatchError) as e:
        g(x)                          # call 3 is refused, naming call 2
    assert e.value.call == 2 and g.stats.detections[0].seen_at >= 2
    g.close()
    h = LiveGuard(_f, twin=with_bit_flip(_f, calls=[0]), policy=LivePolicy(timing="behind"))
    h(x)
    with pytest.raises(LiveMismatchError):
        h.drain()
    h.close()


def test_policy_values_are_checked():
    for bad in (dict(rate=1.5), dict(first=-1), dict(budget=-0.1), dict(on_mismatch="ignore"), dict(timing="later")):
        with pytest.raises(LivePolicyError) as e:
            LivePolicy(**bad)
        assert ts_code_of(e.value) == "TS2306"


def test_live_decorator():
    @live(rate=1.0)
    def scale(x):
        return x * np.float32(3)

    assert np.array_equal(scale(np.float32([1, 2])), np.float32([3, 6]))
    assert scale.stats.checked == 1


# ----------------------------------------------------------------------------- Truestar programs as lanes


@pytest.fixture(scope="module")
def compiled_mlp():
    import truestar
    from truestar import Tensor, ops
    from truestar.compiler import CompiledExecutor

    ex = CompiledExecutor("cpu", "float32")

    @truestar.native(executor=ex)
    def mlp(x: Tensor["B", 32], w1: Tensor[32, 64], w2: Tensor[64, 8]) -> Tensor["B", 8]:
        return ops.softmax(ops.tanh(x @ w1) @ w2, dim=-1)

    g = torch.Generator().manual_seed(0)
    return mlp, 0.3 * torch.randn(32, 64, generator=g), 0.3 * torch.randn(64, 8, generator=g)


def _threads(n, fn):
    import numba

    def run(*a, **k):
        old = numba.get_num_threads()
        numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
        try:
            return fn(*a, **k)
        finally:
            numba.set_num_threads(old)

    return run


def test_observer_the_guard_never_changes_bits(compiled_mlp):
    """Outputs with a live check on are the outputs with it off, bit for bit, on every call."""
    mlp, w1, w2 = compiled_mlp
    xs = [torch.randn(16, 32, generator=torch.Generator().manual_seed(10 + i)) for i in range(12)]
    plain = [mlp(x, w1, w2) for x in xs]
    g = LiveGuard(mlp, policy=LivePolicy(rate=0.5, seed=4))
    guarded = [g(x, w1, w2) for x in xs]
    assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(plain, guarded))
    assert g.stats.mismatches == 0 and g.stats.checked >= 1


def test_twin_on_another_thread_count_agrees_and_catches_a_flip(compiled_mlp):
    """The primary runs the compiled CPU program on 4 threads, the twin on 1: a real second lane.
    No difference on 10 clean calls, the flip of one bit caught on the call it was put in."""
    mlp, w1, w2 = compiled_mlp
    prim = _threads(4, mlp)
    g = LiveGuard(prim, twin=_threads(1, mlp))
    for i in range(10):
        g(torch.randn(8, 32, generator=torch.Generator().manual_seed(i)), w1, w2)
    assert g.stats.mismatches == 0 and g.stats.checked == 10
    bad = LiveGuard(prim, twin=with_bit_flip(_threads(1, mlp), calls=[5], index=17, bit=0))
    for i in range(8):
        x = torch.randn(8, 32, generator=torch.Generator().manual_seed(i))
        if i == 5:
            with pytest.raises(LiveMismatchError) as e:
                bad(x, w1, w2)
            assert e.value.difference.index == 17
        else:
            bad(x, w1, w2)
    assert bad.stats.detections[0].latency_s >= 0


def test_training_step_under_a_live_check():
    """A compiled training step, checked every call with a cloned input state: no false alarm over
    5 steps, and a flipped bit in one parameter of the twin's new state is refused at that step."""
    import truestar
    from truestar import Tensor, nn, optim

    net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 1))

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 8], y: Tensor["B", 1]):
        return nn.mse(net(p, x), y)

    step = truestar.train_step(loss, optim.SGD(lr=0.05, momentum=0.9), executor="cpu")
    ts0 = step.init(net.init(seed=0))
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(4, 8, generator=g), torch.randn(4, 1, generator=g)) for _ in range(5)]

    def run(ts, x, y):
        ts2, r = step(ts, x, y)
        return {"params": ts2.params, "loss": torch.tensor(r.loss)}, ts2

    guard = LiveGuard(lambda ts, x, y: run(ts, x, y)[0], policy=LivePolicy(clone_inputs=True))
    ts = ts0
    for x, y in data:
        guard(ts, x, y)
        ts = run(ts, x, y)[1]
    assert guard.stats.mismatches == 0 and guard.stats.checked == 5
    twin = with_bit_flip(lambda ts, x, y: run(ts, x, y)[0], calls=[2], leaf=1, index=3, bit=1)
    bad = LiveGuard(lambda ts, x, y: run(ts, x, y)[0], twin=twin, policy=LivePolicy(clone_inputs=True))
    ts = ts0
    refused = []
    for i, (x, y) in enumerate(data):
        try:
            bad(ts, x, y)
        except LiveMismatchError as e:
            refused.append((i, e.difference.path))
        ts = run(ts, x, y)[1]
    assert [i for i, _ in refused] == [2] and refused[0][1].startswith("/params")


# ----------------------------------------------------------------------------- lockstep across processes


def _lockstep_worker(rank, world, init, flip_rank, mode, out):
    import torch.distributed as dist

    from truestar.live import Lockstep, LockstepMismatchError

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    ls = Lockstep(on_mismatch=mode)
    res = []
    try:
        for step in range(4):
            y = {"loss": torch.tensor(float(step) / 3), "g": torch.arange(10.0) * step}
            if rank == flip_rank and step == 2:
                y["g"] = flip_bit(y["g"], index=7, bit=3)
            try:
                v = ls.check(step, y)
                res.append((step, "ok" if v.agree else "continued", list(v.odd)))
            except LockstepMismatchError as e:
                res.append((step, "refused", list(e.verdict.odd), list(e.verdict.differing_leaves)))
                break
    finally:
        dist.destroy_process_group()
    with open(os.path.join(out, f"r{rank}.txt"), "w") as f:
        f.write(repr(res))


def _run_lockstep(tmp_path, world, flip_rank, mode):
    import torch.multiprocessing as mp

    init = "file:///" + str(tmp_path / "store").replace("\\", "/").lstrip("/")
    mp.spawn(_lockstep_worker, args=(world, init, flip_rank, mode, str(tmp_path)), nprocs=world, join=True)
    import ast

    return [ast.literal_eval((tmp_path / f"r{r}.txt").read_text()) for r in range(world)]


@pytest.mark.slow
def test_lockstep_vote_names_the_odd_lane(tmp_path):
    res = _run_lockstep(tmp_path, 3, flip_rank=2, mode="vote")
    assert res[2][-1] == (2, "refused", [2], ["/g"])
    for r in (0, 1):
        assert res[r][2] == (2, "continued", [2]) and len(res[r]) == 4 and res[r][3][1] == "ok"


@pytest.mark.slow
def test_lockstep_two_lanes_both_refuse(tmp_path):
    res = _run_lockstep(tmp_path, 2, flip_rank=1, mode="vote")
    for r in (0, 1):
        assert res[r][-1][0] == 2 and res[r][-1][1] == "refused" and res[r][-1][2] == [0, 1]


# ----------------------------------------------------------------------------- lockstep stats and every


def _lockstep_every_worker(rank, world, init, out):
    import json

    import torch.distributed as dist

    from truestar.live import Lockstep, LockstepMismatchError

    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    ls = Lockstep(on_mismatch="vote", every=2)
    res = []
    try:
        for step in range(6):
            y = {"g": torch.arange(6.0) * step}
            if rank == 2 and step == 3:
                y["g"] = flip_bit(y["g"], index=1, bit=2)
            try:
                v = ls.check(step, y)
                res.append([step, None if v is None else bool(v.agree)])
            except LockstepMismatchError:
                res.append([step, "refused"])
                break
    finally:
        dist.destroy_process_group()
    with open(os.path.join(out, f"e{rank}.json"), "w") as f:
        json.dump({"res": res, "report": ls.report()}, f)


@pytest.mark.slow
def test_lockstep_every_skips_steps_and_reports_cost_and_detection(tmp_path):
    """every=2 exchanges at steps 0, 2 and 4 only: a flip made at step 3 alone is never exchanged (the
    documented blind spot of a sparse check), and the report counts checks, skips and seconds."""
    import json

    import torch.multiprocessing as mp

    init = "file:///" + str(tmp_path / "store").replace("\\", "/").lstrip("/")
    mp.spawn(_lockstep_every_worker, args=(3, init, str(tmp_path)), nprocs=3, join=True)
    for r in range(3):
        d = json.loads((tmp_path / f"e{r}.json").read_text())
        assert d["res"] == [[0, True], [1, None], [2, True], [3, None], [4, True], [5, None]]
        rep = d["report"]
        assert rep["checks"] == 3 and rep["skipped"] == 3 and rep["every"] == 2 and rep["mismatches"] == 0
        assert rep["digest_seconds"] >= 0 and rep["exchange_seconds"] > 0


def test_lockstep_settings_are_checked():
    from truestar.live import Lockstep

    for bad in (0, -1, 1.5, True):
        with pytest.raises(LivePolicyError) as e:
            Lockstep(every=bad)
        assert ts_code_of(e.value) == "TS2306"
    assert Lockstep(every=3).report()["every"] == 3


@pytest.mark.slow
def test_lockstep_training_step_driver_names_the_flipped_lane(tmp_path, monkeypatch):
    """scripts/live_lockstep.py on 3 CPU lanes with a compiled AdamW training step: lane 2 flips one
    bit of its state after step 2; the vote names lane 2 at step 2 (latency 0 steps), lane 2 refuses,
    lanes 0 and 1 run every step and end with equal losses."""
    import importlib
    import json
    import sys

    # imported by name from scripts/, so the lanes (spawned processes) unpickle the same function
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
    monkeypatch.delitem(sys.modules, "live_lockstep", raising=False)
    mod = importlib.import_module("live_lockstep")
    out = tmp_path / "ll.json"
    assert mod.main(["--spawn", "3", "--steps", "5", "--flip-step", "2", "--flip-rank", "2",
                     "--out", str(out)]) == 0
    lanes = json.loads(out.read_text())["lanes"]
    assert lanes[2]["outcome"] == "refused at step 2" and lanes[2]["steps"][-1]["odd"] == [2]
    for r in (0, 1):
        L = lanes[r]
        assert L["outcome"] == "completed" and [s["verdict"] for s in L["steps"]] == \
            ["agree", "agree", "continued", "agree", "agree"]
        assert L["detection_latency_steps"] == 0 and L["lockstep"]["checks"] == 5
        assert L["steps"][2]["leaves"] and all(p.startswith("/state") for p in L["steps"][2]["leaves"])
    assert lanes[0]["loss_last"] == lanes[1]["loss_last"]
