"""A slow first call on one replica does not end a data parallel job: replicas meet through the key
value store after a call that ran its first call checks, before their next collective
(fitting.Step._first_call_rendezvous). Two real gloo processes whose collectives time out after 4 s;
replica 1's first backward and first update are 10 s slower. Before the rendezvous, replica 0's first
gradient sum gave up after 4 s (on NCCL: the 600 s watchdog ended a 124M GPT job on 2 x T4)."""

import os
import sys
import time

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402

SLOW = 10.0


def _rank(rank, world, d, mode="slow"):
    import truestar
    from truestar import Tensor, nn, optim
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave
    import torch.distributed as dist

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=4)
    g = tuple(range(world))
    import datetime     # the group's own timeout: new_group does not take the init timeout
    comm = DeviceComm(rank, world, "cpu", info.backend, {g: dist.new_group(list(g), timeout=datetime.timedelta(seconds=4))})
    net = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 3))
    globals().update(Tensor=Tensor, nn=nn, net=net)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)

    step = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, data_parallel=comm, bucket_bytes=256)
    if rank == 1:      # this replica's first calls are slow (a float64 check on the CPU, say)
        for attr in ("_grad_run", "_run"):
            real = getattr(step, attr)
            state = {"first": True}

            def slow(*a, _real=real, _state=state, **k):
                if _state["first"]:
                    _state["first"] = False
                    if mode == "refuse":       # a first call check that refuses, as a mismatch would
                        raise AssertionError("[TS1655] planted refusal of this replica's first call check")
                    time.sleep(SLOW)
                return _real(*a, **k)
            setattr(step, attr, slow)
    ts = step.init(net.init(seed=0))
    t0 = time.time()
    gen = torch.Generator().manual_seed(1)
    out = {"rank": rank}
    try:
        for _ in range(3):
            x, y = torch.randn(8, 8, generator=gen), torch.randint(0, 3, (8,), generator=gen)
            ts, r = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
        out["loss"] = float(r.loss)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"[:400]
        out["code"] = getattr(exc, "code", None)
        out["seconds"] = time.time() - t0
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
def test_a_slow_first_call_on_one_replica_does_not_time_out_the_others(tmp_path):
    t0 = time.time()
    codes = _spawn(_rank, 2, str(tmp_path), timeout=180)
    assert codes == [0, 0], codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(2)]
    assert all("error" not in g for g in got), got
    assert got[0]["loss"] == got[1]["loss"]
    assert time.time() - t0 > 2 * SLOW        # both slow calls were waited for, not skipped


@needs_gloo
def test_a_refusal_on_one_replica_stops_every_replica_at_once_with_its_code(tmp_path):
    codes = _spawn(_rank, 2, str(tmp_path), "refuse", timeout=180)
    assert codes == [0, 0], codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(2)]
    assert "planted refusal" in got[1]["error"]                     # the refusing replica: its own error
    assert got[0]["error"].startswith("ReplicaRefused") and got[0]["code"] == "TS1655", got[0]
    assert "replica 1 refused" in got[0]["error"]
    assert got[0]["seconds"] < 60                                    # at once, not after the 6 h wait


class _Slow:
    """A prepared program whose first call on this replica sleeps SLOW seconds (a float64 check on the
    CPU, say); every attribute (binds_symbols, bind, ...) is the real program's."""

    def __init__(self, real):
        self._real, self._first = real, True

    def __call__(self, *a, **k):
        if self._first:
            self._first = False
            time.sleep(SLOW)
        return self._real(*a, **k)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _sharded_rank(rank, world, d, target):
    """NQ299 rest: the first calls whose next collective comes from outside the data parallel step's
    grad and update meetings. 'parts': the gradient norm shares of a step with sharded gradients (its
    all gather follows at once). With shard=2 and layers: 'layer_forward' (layer 0's forward, then layer
    1's all gather), 'layer_backward' (layer 1's backward, then layer 0's all gather) and
    'sharded_update' (the update, then the next step's first collective)."""
    import test_pipeline_step as P
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave
    import torch.distributed as dist
    import datetime

    P._SRC_DIR = os.path.join(d, f"src{rank}")
    os.makedirs(P._SRC_DIR, exist_ok=True)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=4)
    g = tuple(range(world))
    comm = DeviceComm(rank, world, "cpu", info.backend, {g: dist.new_group(list(g), timeout=datetime.timedelta(seconds=4))})
    truestar, optim, whole, layers, init = P._model(3)
    if target == "parts":
        step = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, data_parallel=comm, shard=1,
                                   shard_gradients=True)
        owner, attr = step, "_parts_run"
    else:
        step = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, data_parallel=comm, shard=2, layers=layers)
        owner, attr = {"layer_forward": (step.layers[0], "fwd_run"), "layer_backward": (step.layers[1], "grad_run"),
                       "sharded_update": (step.step, "_run")}[target]
    if rank == 1:
        setattr(owner, attr, _Slow(getattr(owner, attr)))
    ts = step.init(init)
    gen = torch.Generator().manual_seed(1)
    out = {"rank": rank}
    t0 = time.time()
    try:
        for _ in range(3):
            x, y = torch.randn(8, 8, generator=gen), torch.randint(0, 3, (8,), generator=gen)
            ts, r = step(ts, x.chunk(world)[rank], y.chunk(world)[rank])
        out["loss"] = float(r.loss)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"[:400]
    out["seconds"] = time.time() - t0
    torch.save(out, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("target", ["parts", "layer_forward", "layer_backward", "sharded_update"])
def test_a_slow_first_call_of_a_sharded_step_does_not_time_out_the_others(tmp_path, target):
    """Before: replica 0's next collective (an all gather, or the next step's batch check) gave up after the
    group's 4 s timeout while replica 1 ran its slow first call."""
    codes = _spawn(_sharded_rank, 2, str(tmp_path), target, timeout=180)
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False)
           if os.path.exists(os.path.join(str(tmp_path), f"r{r}.pt")) else {"error": "no result"} for r in range(2)]
    assert codes == [0, 0], (codes, got)
    assert all("error" not in g for g in got), got
    assert got[0]["loss"] == got[1]["loss"]
    assert got[0]["seconds"] > SLOW          # replica 0 waited for the slow call instead of skipping it
