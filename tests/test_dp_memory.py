"""What a data parallel replica holds beyond the single device step (item 40, 2x T4 per GPU memory gap).

A replica of the native data parallel step keeps its gradient sums in persistent bucket buffers.
The backward pass's own gradient outputs are copied into them, so once every bucket is filled those
outputs are dead weight: kept alive through the update, they made a replica hold two gradient copies
next to the old and the new optimizer state. These tests pin that a replica holds one.

* CPU (two gloo rank processes): no gradient output of the backward pass is alive when the update program
  starts, on the first step (the buckets are laid out from it) and on steady steps, with one and two
  micro batches; the step stays bitwise the one process step.
* CUDA (two rank processes on one GPU over gloo): the step's peak above what a replica keeps between
  steps is the new optimizer state plus at most half a gradient copy; nothing the first call's
  float64 checks allocate stays on the GPU; a bucket sum staged through the host is written back into
  its bucket (no second device copy); bitwise the one process step with two micro batches.
"""

import json
import os
import sys
import weakref

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

WIDTH, DEPTH = 1024, 8


def _mlp(width=WIDTH, depth=DEPTH, classes=10):
    import truestar
    from truestar import Tensor, nn

    layers = []
    for _ in range(depth):
        layers += [nn.Linear(width, width), nn.GELU()]
    net = nn.Sequential(*layers, nn.Linear(width, classes))
    globals().update(Tensor=Tensor, net=net, nn=nn)

    @truestar.native
    def loss(p: net.spec, x: Tensor["B", width], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, x), y)

    return net, loss


def _data(rows, width=WIDTH, classes=10, n=4, seed=7):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(rows, width, generator=g), torch.randint(0, classes, (rows,), generator=g)) for _ in range(n)]


def _leaves(t):
    return [x for k in sorted(t) for x in _leaves(t[k])] if isinstance(t, dict) else [t]


class _GradSpy:
    """Stands in for the step's backward runner: keeps weak references to its gradient outputs."""

    def __init__(self, inner, n_fwd):
        self.inner, self.n_fwd, self.refs = inner, n_fwd, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, *a, **k):
        outs = self.inner(*a, **k)
        self.refs = [weakref.ref(t) for t in outs[self.n_fwd:]]
        return outs


class _UpdateSpy:
    """Stands in for the step's update runner: counts the backward outputs still alive at its start."""

    def __init__(self, inner, grad_spy):
        self.inner, self.spy, self.alive = inner, grad_spy, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, *a, **k):
        self.alive.append(sum(r() is not None for r in self.spy.refs))
        return self.inner(*a, **k)


def _cpu_rank(rank, world, d, acc):
    sys.path.insert(0, HERE)
    import test_dp_memory as T
    from test_multirank import _join
    import truestar
    from truestar import optim
    from truestar.parallel.devices import leave

    comm = _join(rank, world, d)
    net, loss = T._mlp(64, 3)
    st = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor="cpu", data_parallel=comm,
                             accumulate=acc, bucket_bytes=4096)
    g = T._GradSpy(st._grad_run, st._n_fwd)
    st._grad_run = g
    st._run = T._UpdateSpy(st._run, g)
    ts = st.init(net.init(seed=0))
    for x, y in T._data(8 * acc * world, 64):
        ts, _ = st(ts, x.chunk(world)[rank], y.chunk(world)[rank])
    torch.save({"params": ts.params, "alive": st._run.alive, "buckets": len(st._sums.buckets)},
               os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("acc", [1, 2])
def test_no_backward_output_is_alive_when_the_update_runs(tmp_path, acc):
    """Fail before (2026-12-01): every gradient output of the last micro batch (and at accumulate 1 on
    the first step, a clone of each) was still referenced when the update program ran. Two gloo rank
    processes (thread ranks would run two first call float64 checks in one process at once)."""
    sys.path.insert(0, HERE)
    from test_multirank import _spawn
    import truestar
    from truestar import optim

    world = 2
    codes = _spawn(_cpu_rank, world, str(tmp_path), acc)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    assert got[0]["buckets"] >= 2
    for gg in got:
        assert gg["alive"] == [0] * 4, gg["alive"]
    net, loss = _mlp(64, 3)
    ref = truestar.train_step(loss, optim.AdamW(lr=1e-2), clip=1.0, executor="cpu", accumulate=acc * world)
    ts = ref.init(net.init(seed=0))
    for x, y in _data(8 * acc * world, 64):
        ts, _ = ref(ts, x, y)
    for gg in got:
        for a, b in zip(_leaves(gg["params"]), _leaves(ts.params)):
            if acc == 1:
                assert torch.equal(a, b)
            else:   # per replica micro batch sums first: another association of the same additions
                assert float((a - b).abs().max()) <= 1e-4 * float(b.abs().max())


# ----------------------------------------------------------------------------- CUDA, two ranks on one GPU


def _cuda_rank(rank, world, d):
    os.environ["TRUESTAR_GRAPHS"] = "off"   # see the test's docstring
    import faulthandler
    faulthandler.enable(all_threads=True)
    sys.path.insert(0, HERE)
    import test_dp_memory as T
    import truestar
    from truestar import optim
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave

    dev = torch.device("cuda:0")
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cuda:0", backend="gloo", timeout=600)
    import torch.distributed as dist

    g = tuple(range(world))
    comm = DeviceComm(rank, world, "cuda:0", info.backend, {g: dist.new_group(list(g))})
    net, loss = T._mlp()
    data = [(x.chunk(world)[rank].to(dev), y.chunk(world)[rank].to(dev)) for x, y in T._data(16)]
    step = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0, executor="cuda", data_parallel=comm)
    ts = step.init(_to(net.init(seed=0), dev))
    ts.opt = {k: _to(v, dev) for k, v in ts.opt.items()}
    state = sum(t.numel() * t.element_size() for t in _leaves(ts.params) + [x for v in ts.opt.values() for x in _leaves(v)])
    grads = sum(t.numel() * t.element_size() for t in _leaves(ts.params))
    rows = []
    for x, y in data:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        before = torch.cuda.memory_allocated(dev)
        ts, _ = step(ts, x, y)
        torch.cuda.synchronize()
        rows.append({"before": before, "peak": torch.cuda.max_memory_allocated(dev),
                     "after": torch.cuda.memory_allocated(dev)})
    buckets = sum(b.numel() * b.element_size() for b in step._sums.bufs)
    torch.save({"params": {k: v.cpu() for k, v in _flat(ts.params).items()}, "rows": rows, "state": state,
                "grads": grads, "buckets": buckets, "n_buckets": len(step._sums.bufs)},
               os.path.join(d, f"r{rank}.pt"))
    leave()
    os._exit(0)


def _to(t, dev):
    return {k: _to(v, dev) for k, v in t.items()} if isinstance(t, dict) else t.to(dev)


def _flat(t, pre=""):
    if isinstance(t, dict):
        out = {}
        for k in sorted(t):
            out.update(_flat(t[k], f"{pre}{k}."))
        return out
    return {pre: t}


@needs_cuda
@needs_gloo
def test_cuda_replica_holds_one_gradient_copy_and_no_first_call_leftovers(tmp_path, monkeypatch):
    """Fail before (2026-12-01, base 6a40e635): the update ran with the backward outputs alive and a
    bucket staged through the host came back as a second device tensor of the bucket's size.

    Automatic CUDA graphs are off on both sides: a recorded call keeps its whole working set in the
    graph's pool (here the update program, 240 MB above the state on the base tree), the same on one
    device as on a replica, and calls with a working set over AUTO_GRAPHS_POOL_MB (the 124M GPT's) are
    never recorded. What is measured here is what a replica holds beyond the one device step."""
    import torch.multiprocessing as mp

    import truestar
    from truestar import optim

    world = 2
    ps = [mp.get_context("spawn").Process(target=_cuda_rank, args=(r, world, str(tmp_path))) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(1500)
        if p.is_alive():
            p.kill()
    assert [p.exitcode for p in ps] == [0] * world
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    r0 = got[0]
    report = {k: r0[k] for k in ("rows", "state", "grads", "buckets", "n_buckets")}
    print("dp_memory", json.dumps(report))
    S, G, B = r0["state"], r0["grads"], r0["buckets"]
    assert r0["n_buckets"] >= 2
    MiB = 1 << 20
    for gg in got:
        steady = gg["rows"][2:]
        for row in steady:
            # what the step allocates above what a replica keeps between steps: the new optimizer state
            # (parameters and AdamW slots) and the update's temporaries; with the backward outputs kept
            # through the update it was the new state plus a whole second gradient copy
            assert row["peak"] - row["before"] <= S + G // 2, (row, S, G)
        # between steps a replica keeps its state, its buckets and the batch; the first call's float64
        # checks leave nothing behind on the GPU
        assert gg["rows"][-1]["after"] <= gg["rows"][0]["after"] + MiB, gg["rows"]
    # bitwise: both replicas and the one process step with the same two micro batches
    for k in got[0]["params"]:
        assert torch.equal(got[0]["params"][k], got[1]["params"][k]), k
    sys.path.insert(0, HERE)
    monkeypatch.setenv("TRUESTAR_GRAPHS", "off")   # this process only for this test: later tests in the worker keep automatic graphs
    net, loss = _mlp()
    dev = torch.device("cuda:0")
    ref = truestar.train_step(loss, optim.AdamW(lr=1e-3), clip=1.0, executor="cuda", accumulate=world)
    ts = ref.init(_to(net.init(seed=0), dev))
    ts.opt = {k: _to(v, dev) for k, v in ts.opt.items()}
    for x, y in _data(16):
        ts, _ = ref(ts, x.to(dev), y.to(dev))
    torch.cuda.synchronize()
    ref_resident = torch.cuda.memory_allocated(dev)   # its state and the executor's own scratch
    print("dp_memory one device resident", ref_resident)
    for gg in got:   # a replica keeps what the one device step keeps, plus its buckets
        assert gg["rows"][-1]["after"] <= ref_resident + B + MiB, (gg["rows"][-1], ref_resident, B)
    want = {k: v.cpu() for k, v in _flat(ts.params).items()}
    for k in want:
        assert torch.equal(got[0]["params"][k], want[k]), k
