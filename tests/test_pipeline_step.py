"""Pipeline parallel native step (`truestar.pipeline_step`, docs/history/TRAINING_LOG.md, Pipeline parallel): 2, 3
and 4 real gloo processes on the CPU, one stage each, micro batches on the one forward one backward
schedule. Bitwise the one process step `train_step(loss, accumulate=micro_batches)`: parameters,
optimizer state, loss and the clipping norm; a rank holds its stage's parameters and state only.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_multirank import _spawn, needs_gloo  # noqa: E402

ROWS = 24


def _model(n_stages):
    """A stack of n_stages blocks written as stages and as the loss that calls them in order."""
    import truestar
    from truestar import Tensor, nn, optim

    first = nn.Sequential(nn.Linear(8, 16), nn.GELU())
    mid = [nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 16)) for _ in range(n_stages - 2)]
    head = nn.Linear(16, 3)
    g = globals()
    from truestar.parallel.pipeline import boundary
    g.update(Tensor=Tensor, nn=nn, first=first, head=head, mid=mid, truestar=truestar, boundary=boundary)

    @truestar.native
    def s_first(p: first.spec, x: Tensor["B", 8]) -> Tensor["B", 16]:
        return boundary(first(p, x))

    mids = []
    for j, blk in enumerate(mid):
        g[f"mid{j}"] = blk
        src = (f"@truestar.native\n"
               f"def s_mid{j}(p: mid{j}.spec, h: Tensor['B', 16]) -> Tensor['B', 16]:\n"
               f"    return boundary(h + mid{j}(p, h) * h)\n")     # h is read three times: its gradient is a sum
        path = os.path.join(g["_SRC_DIR"], f"pipe_stage_{n_stages}_{j}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write("import truestar\nfrom truestar import Tensor, nn\n" + src)
        ns = dict(g)
        exec(compile(open(path, encoding="utf-8").read(), path, "exec"), ns)
        mids.append(ns[f"s_mid{j}"])
        g[f"s_mid{j}"] = ns[f"s_mid{j}"]

    @truestar.native
    def s_last(p: head.spec, h: Tensor["B", 16], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(head(p, h), y)

    g.update(s_first=s_first, s_last=s_last)
    keys = ["a"] + [f"m{j}" for j in range(len(mid))] + ["z"]
    spec = {"a": first.spec, **{f"m{j}": blk.spec for j, blk in enumerate(mid)}, "z": head.spec}
    g["whole_spec"] = spec
    body = "    h = s_first(p['a'], x)\n" + "".join(f"    h = s_mid{j}(p['m{j}'], h)\n" for j in range(len(mid)))
    src = ("@truestar.native\n"
           "def whole(p: whole_spec, x: Tensor['B', 8], y: Tensor['B', 'i64']) -> Tensor[()]:\n" + body +
           "    return s_last(p['z'], h, y)\n")
    path = os.path.join(g["_SRC_DIR"], f"pipe_whole_{n_stages}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    ns = dict(g)
    exec(compile(src, path, "exec"), ns)
    stages = list(zip(keys, [s_first] + mids + [s_last]))
    init = {"a": first.init(seed=0), **{f"m{j}": blk.init(seed=10 + j) for j, blk in enumerate(mid)},
            "z": head.init(seed=1)}
    return truestar, optim, ns["whole"], stages, init


def _data():
    g = torch.Generator().manual_seed(5)
    return [(torch.randn(ROWS, 8, generator=g), torch.randint(0, 3, (ROWS,), generator=g)) for _ in range(3)]


def _tree(t):
    return [x for k in sorted(t) for x in _tree(t[k])] if isinstance(t, dict) else [t]


def _rank(rank, world, d, micro, executor, kind="1f1b"):
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups

    globals()["_SRC_DIR"] = os.path.join(d, f"src{rank}")
    os.makedirs(globals()["_SRC_DIR"], exist_ok=True)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=60)
    comm = DeviceComm(rank, world, "cpu", info.backend, make_pipeline_groups(world))
    truestar, optim, whole, stages, init = _model(world)
    step = truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), comm, micro_batches=micro, clip=0.05,
                                  executor=executor, schedule=kind)
    ts = step.init(init)
    res = []
    for x, y in _data():
        batch = (x,) if rank == 0 else (y,) if rank == world - 1 else ()
        ts, r = step(ts, *batch)
        res.append((r.loss, r.grad_norm))
    held_p = sum(t.numel() for t in _tree(ts.params))
    held_o = sum(t.numel() for s in ts.opt.values() for t in _tree(s))
    whole_ts = step.gather_state(ts)
    torch.save({"params": _tree(whole_ts.params), "opt": {s: _tree(v) for s, v in whole_ts.opt.items()},
                "res": res, "held_p": held_p, "held_o": held_o, "peak": step.held_peak,
                "ticks": len(step.table)}, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("world,micro,executor,kind", [
    (2, 1, None, "1f1b"), (2, 4, None, "1f1b"), (3, 4, None, "1f1b"), (4, 6, None, "1f1b"), (3, 2, "cpu", "1f1b"),
    # the zero bubble schedule: other ticks, the same additions, so the bits of the one forward one backward step
    (2, 4, None, "zero_bubble"), (4, 6, None, "zero_bubble"), (3, 2, "cpu", "zero_bubble")])
def test_pipeline_step_is_bitwise_the_one_process_accumulated_step(tmp_path, world, micro, executor, kind):
    codes = _spawn(_rank, world, str(tmp_path), micro, executor, kind)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    globals()["_SRC_DIR"] = str(tmp_path)
    truestar, optim, whole, stages, init = _model(world)
    # compiled executors: against the canonical norm (every tensor's share stored, docs/TRAINING.md);
    # the reference executor runs one op at a time, so there the default norm has the same bits
    step = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, executor=executor, accumulate=micro,
                               canonical_norm=executor is not None)
    ts = step.init(init)
    res = []
    for x, y in _data():
        ts, r = step(ts, x, y)
        res.append((r.loss, r.grad_norm))
    params, opt = _tree(ts.params), {s: _tree(v) for s, v in ts.opt.items()}
    assert all(n > 0.05 for _, n in res), res        # every step clipped
    for g in got:
        assert len(g["params"]) == len(params) and g["res"] == got[0]["res"]
        # Bitwise on the reference and on the compiled CPU executor. Compiled: a stage's forward program
        # fuses values the single device backward program stores (the pre activation of a GELU), and
        # a fused value has the stored value's bits (docs/KERNEL_IR.md, section 4b).
        assert g["res"] == res, (g["res"], res)      # the loss and the norm before clipping, on every rank
        assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(g["params"], params))
        for s in opt:
            assert all(torch.equal(a, b) for a, b in zip(g["opt"][s], opt[s])), s
    n_p = sum(t.numel() for t in params)
    assert sum(g["held_p"] for g in got) == n_p and max(g["held_p"] for g in got) < n_p   # a stage each
    assert sum(g["held_o"] for g in got) == sum(t.numel() for s in opt.values() for t in s)
    # inputs kept for a pending backward: at most stages - stage, and never more than the micro batches
    for r, g in enumerate(got[:-1]):
        if kind == "1f1b":
            assert 1 <= g["peak"] <= min(world - r, micro), (r, g["peak"])
        else:          # a "W" keeps its micro batch's input until it runs
            assert 1 <= g["peak"] <= micro, (r, g["peak"])


def test_schedule_is_one_forward_one_backward():
    from truestar.parallel.pipeline import schedule

    for S, k in [(2, 1), (2, 4), (3, 4), (4, 6), (4, 2), (5, 3)]:
        table = schedule(S, k)
        for s in range(S):
            ops = [row[s] for row in table if row[s] is not None]
            kinds = [o[0] for o in ops]
            if s == S - 1:
                assert ops == [("FB", m) for m in range(k)]
                continue
            assert [o[1] for o in ops if o[0] == "F"] == list(range(k))      # micro batch order, both ways
            assert [o[1] for o in ops if o[0] == "B"] == list(range(k))
            w = min(S - 1 - s, k)
            assert kinds[:w] == ["F"] * w and kinds[w:w + 2 * (k - w)] == ["F", "B"] * (k - w)
            inflight = peak = 0
            for o in kinds:
                inflight += 1 if o == "F" else -1
                peak = max(peak, inflight)
            assert peak == w if w == k else peak == w + 1
        # an op never runs in the tick that produces what it reads
        at = {(s, o): t for t, row in enumerate(table) for s, o in enumerate(row) if o is not None}
        for (s, (kind, m)), t in at.items():
            if kind in ("F", "FB") and s:
                assert at[(s - 1, ("F", m))] < t
            if kind == "B":
                assert at[(s + 1, ("FB" if s + 1 == S - 1 else "B", m))] < t
    assert len(schedule(4, 8)) < 4 * 8 * 2          # stages overlap: far fewer ticks than ops


def test_zero_bubble_schedule_keeps_the_order_and_its_cost_is_stated():
    from truestar.parallel.pipeline import schedule, schedule_time

    for S, k in [(2, 1), (2, 4), (3, 4), (4, 6), (4, 8), (4, 2), (5, 3), (8, 16)]:
        one, zb = schedule(S, k), schedule(S, k, "zero_bubble")
        for s in range(S):
            a = [row[s] for row in one if row[s] is not None]
            b = [row[s] for row in zb if row[s] is not None]
            # forwards and "B"s in the order of the one forward one backward schedule
            assert [o for o in b if o[0] != "W"] == a
            w = [o[1] for o in b if o[0] == "W"]
            assert w == (list(range(k)) if s > 0 else [])       # weight gradients in micro batch order
            for m in range(k):
                if s > 0:      # a "W" runs after the "B" of its micro batch
                    kind_b = "FB" if s == S - 1 else "B"
                    assert b.index((kind_b, m)) < b.index(("W", m))
        at = {(s, o): t for t, row in enumerate(zb) for s, o in enumerate(row) if o is not None}
        for (s, (kind, m)), t in at.items():
            if kind in ("F", "FB") and s:
                assert at[(s - 1, ("F", m))] < t
            if kind == "B":
                assert at[(s + 1, ("FB" if s + 1 == S - 1 else "B", m))] < t
    # Our own counting model, not a measurement: the statement in docs/TRAINING.md. The stages recompute
    # their forward in every backward program, so the split costs more than the waiting it fills.
    ratio = {(S, k): schedule_time(schedule(S, k, "zero_bubble"), "zero_bubble")[0] / schedule_time(schedule(S, k))[0]
             for S in range(2, 9) for k in range(S, 25)}
    assert 1.07 <= min(ratio.values()) and max(ratio.values()) <= 1.62, (min(ratio.values()), max(ratio.values()))
    with pytest.raises(ValueError, match="interleaved"):
        schedule(2, 2, "interleaved")


def _dp_rank(rank, world, d, stages, micro, executor, kind):
    """stages x replicas ranks (rank = replica * stages + stage): the pipeline step with replicas, then on
    the same processes the data parallel step over the replicas of one stage (whole model each)."""
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, GroupView, join, leave, make_pipeline_groups

    globals()["_SRC_DIR"] = os.path.join(d, f"src{rank}")
    os.makedirs(globals()["_SRC_DIR"], exist_ok=True)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=60)
    comm = DeviceComm(rank, world, "cpu", info.backend, make_pipeline_groups(world, stages))
    D = world // stages
    stage, replica = rank % stages, rank // stages
    truestar, optim, whole, stage_fns, init = _model(stages)
    step = truestar.pipeline_step(whole, stage_fns, optim.AdamW(lr=1e-2), comm, micro_batches=micro, clip=0.05,
                                  executor=executor, data_parallel=D, schedule=kind)
    ts = step.init(init)
    res = []
    for x, y in _data():
        xs, ys = x.chunk(D)[replica], y.chunk(D)[replica]
        batch = (xs,) if stage == 0 else (ys,) if stage == stages - 1 else ()
        ts, r = step(ts, *batch)
        res.append((r.loss, r.grad_norm))
    whole_ts = step.gather_state(ts)
    held_o = sum(t.numel() for s in ts.opt.values() for t in _tree(s))
    # the data parallel step over the D replicas of this stage, each with the whole model and its rows
    dp = GroupView(comm, [q * stages + stage for q in range(D)])
    ref = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=0.05, executor=executor,
                              data_parallel=dp if D > 1 else None, accumulate=micro,
                              canonical_norm=executor is not None, bucket_bytes=200)
    rts = ref.init(init)
    ref_res = []
    for x, y in _data():
        rts, r = ref(rts, x.chunk(D)[replica], y.chunk(D)[replica])
        ref_res.append((r.loss, r.grad_norm))
    torch.save({"params": _tree(whole_ts.params), "opt": {s: _tree(v) for s, v in whole_ts.opt.items()},
                "res": res, "ref_params": _tree(rts.params), "ref_opt": {s: _tree(v) for s, v in rts.opt.items()},
                "ref_res": ref_res, "held_o": held_o,
                "log": [c[1] for c in comm.log if "replicas" in c[1]][:4]}, os.path.join(d, f"r{rank}.pt"))
    leave()


@needs_gloo
@pytest.mark.parametrize("stages,replicas,micro,executor,kind", [
    (2, 2, 1, None, "1f1b"), (2, 2, 2, None, "1f1b"), (2, 2, 2, "cpu", "zero_bubble"), (2, 1, 2, None, "1f1b")])
def test_pipeline_with_data_parallel_replicas_is_bitwise_the_data_parallel_step(tmp_path, stages, replicas, micro,
                                                                                executor, kind):
    world = stages * replicas
    codes = _spawn(_dp_rank, world, str(tmp_path), stages, micro, executor, kind)
    assert codes == [0] * world, codes
    got = [torch.load(os.path.join(str(tmp_path), f"r{r}.pt"), weights_only=False) for r in range(world)]
    for g in got:
        assert all(n > 0.05 for _, n in g["ref_res"]), g["ref_res"]       # every step clipped
        assert g["res"] == g["ref_res"], (g["res"], g["ref_res"])        # loss and clipping norm
        assert len(g["params"]) == len(g["ref_params"])
        assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(g["params"], g["ref_params"]))
        for s in g["opt"]:
            assert all(torch.equal(a, b) for a, b in zip(g["opt"][s], g["ref_opt"][s])), s
        assert g["res"] == got[0]["res"]
    if replicas > 1:   # the stage sums over replicas ran, and a rank holds one stage's state
        assert any("replicas" in line for line in got[0]["log"]), got[0]["log"]
        whole = sum(t.numel() for s in got[0]["ref_opt"].values() for t in s)
        assert sum(g["held_o"] for g in got[:stages]) == whole
    if micro == 1:     # and the one process step over replicas x micro batches
        globals()["_SRC_DIR"] = str(tmp_path)
        truestar, optim, whole_fn, stage_fns, init = _model(stages)
        one = truestar.train_step(whole_fn, optim.AdamW(lr=1e-2), clip=0.05, accumulate=replicas)
        ts = one.init(init)
        for x, y in _data():
            ts, r = one(ts, x, y)
        assert all(torch.equal(a, b) for a, b in zip(got[0]["params"], _tree(ts.params)))


def test_pipeline_settings_that_cannot_run_are_refused(tmp_path):
    from truestar.fitting import FitError

    globals()["_SRC_DIR"] = str(tmp_path)
    truestar, optim, whole, stages, init = _model(3)

    class One:
        rank, world = 0, 2

    with pytest.raises(FitError, match="3 pipeline stages need 3 ranks"):
        truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), One(), micro_batches=2)
    with pytest.raises(FitError, match="3 stages times 2 replicas need 6 ranks"):
        truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), One(), micro_batches=2, data_parallel=2)
    with pytest.raises(FitError, match="schedule 'gpipe'"):
        truestar.pipeline_step(whole, stages, optim.AdamW(lr=1e-2), One(), micro_batches=2, schedule="gpipe")
    import inspect

    assert inspect.signature(truestar.pipeline_step).parameters["schedule"].default == "1f1b"
    One.world = 3
    with pytest.raises(FitError, match="one entry per stage"):
        truestar.pipeline_step(whole, [("a", stages[0][1]), ("b", stages[1][1]), ("z", stages[2][1])],
                               optim.AdamW(lr=1e-2), One(), micro_batches=2)
    with pytest.raises(FitError, match="takes parameters"):
        truestar.pipeline_step(whole, [("a", stages[2][1]), ("m0", stages[1][1]), ("z", stages[2][1])],
                               optim.AdamW(lr=1e-2), One(), micro_batches=2)
