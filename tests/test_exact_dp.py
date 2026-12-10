"""Exact data parallel training (src/truestar/parallel/exact_dp.py): the same parameter and loss bits at
W = 1, 2, 4 and 8 over gloo, across transport modes, bucket splits, arrival jitter and checkpoint resume
at another world size; the refusals TS1940, TS1945, TS1946 and TS1947; and a float all reduce negative
control. Each world is spawned once (module fixtures) and runs every scenario it serves."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from truestar.parallel.exact_dp import ExactDataParallel, JitterTransport, RankError, run_world, state_sha256
from truestar.parallel.fixedpoint import FixedPointError
from truestar.parallel.transport import LoopbackTransport, Transport

B, UNITS, STEPS = 16, 8, 4
D_IN, VOCAB, HID, OUT = 6, 11, 16, 3
FLOAT_SEED = 0   # a seed whose float all reduce run differs at W = 1, 2 and 4 (asserted below)


class Net(nn.Module):
    def __init__(self, p_drop: float) -> None:
        super().__init__()
        self.inp = nn.Linear(D_IN, HID)
        self.emb = nn.Embedding(VOCAB, HID)
        self.norm = nn.LayerNorm(HID)
        self.drop = nn.Dropout(p_drop)
        self.out = nn.Linear(HID, OUT)

    def forward(self, x, tok):
        return self.out(self.drop(F.gelu(self.norm(self.inp(x) + self.emb(tok)))))


def build(opt: str, seed: int = 0, p_drop: float = 0.1):
    torch.manual_seed(1000 + seed)
    net = Net(p_drop)
    if opt == "sgd":
        o = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9)
    else:
        o = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.01)
    return net, o


def batch(step: int, rows: int = B, seed: int = 0):
    g = torch.Generator().manual_seed(77 + 1000 * seed + step)
    return {"x": torch.randn(rows, D_IN, generator=g), "tok": torch.randint(0, VOCAB, (rows,), generator=g),
            "y": torch.randint(0, OUT, (rows,), generator=g)}


def loss_fn(model, b):
    return F.cross_entropy(model(b["x"], b["tok"]), b["y"])


def snapshot(net):
    return {"params": [p.detach().clone() for p in net.parameters()], "sha": state_sha256(net)}


def train(tr, opt="sgd", steps=STEPS, mode="bytes", buckets=None, jitter=None, load=None, save=None,
          save_at=None, units=UNITS, overlap=False):
    """One scenario: returns losses, step results and the final parameters."""
    if jitter is not None:
        tr = JitterTransport(tr, seed=jitter, max_ms=20)
    net, o = build(opt)
    if load is not None:
        dp = ExactDataParallel.load(load, net, o, loss_fn, transport=tr, mode=mode, bucket_entries=buckets,
                                    overlap=overlap)
    else:
        dp = ExactDataParallel(net, o, loss_fn, units=units, transport=tr, mode=mode, bucket_entries=buckets,
                               overlap=overlap)
    losses, grads, shas = [], [], []
    while dp.step_count < steps:
        r = dp.step(batch(dp.step_count))
        losses.append(r.loss)
        grads.append(r.grads_sha256)
        shas.append(r.params_sha256)
        if save is not None and dp.step_count == save_at:
            dp.save(save)
    return dict(losses=losses, grads=grads, shas=shas, **snapshot(net))


def float_dp(tr, steps=STEPS, seed=FLOAT_SEED):
    """Negative control: a plain float32 data parallel step (each rank sums its rows' losses, the float
    gradients are summed by dist.all_reduce, then divided by B)."""
    net, o = build("sgd", seed=seed, p_drop=0.0)
    net.eval()
    for k in range(steps):
        b = batch(k, seed=seed)
        lo, hi = tr.rank * B // tr.world, (tr.rank + 1) * B // tr.world
        o.zero_grad()
        F.cross_entropy(net(b["x"][lo:hi], b["tok"][lo:hi]), b["y"][lo:hi], reduction="sum").backward()
        for p in net.parameters():
            if tr.world > 1:
                import torch.distributed as dist
                dist.all_reduce(p.grad)
            p.grad /= B
        o.step()
    return state_sha256(net)


def int_dp_nodrop(tr, steps=STEPS, seed=FLOAT_SEED):
    """The same model and data as float_dp through the exact trainer."""
    net, o = build("sgd", seed=seed, p_drop=0.0)
    dp = ExactDataParallel(net, o, loss_fn, units=UNITS, transport=tr)
    for k in range(steps):
        dp.step(batch(k, seed=seed))
    return state_sha256(net)


def refused(fn, *args, **kw):
    try:
        return ("ok", fn(*args, **kw))
    except FixedPointError as exc:
        return ("err", exc.code, str(exc))


def nan_case(tr):
    """Step 1 has a nan in one row of unit 5: every rank refuses the step and keeps step 0's parameters."""
    net, o = build("sgd")
    dp = ExactDataParallel(net, o, loss_fn, units=UNITS, transport=tr)
    dp.step(batch(0))
    before = state_sha256(net)
    b = batch(1)
    b["x"][5 * (B // UNITS), 0] = float("nan")
    out = refused(dp.step, b)
    return out[:2], before == state_sha256(net), dp.step_count


def perturb_case(tr):
    """The last rank changes one parameter entry after the update of step 1: every rank raises TS1947."""
    net, o = build("sgd")
    dp = ExactDataParallel(net, o, loss_fn, units=UNITS, transport=tr)

    def hook(d):
        if d.step_count == 2 and d.rank == d.world - 1:
            with torch.no_grad():
                d.params[0].view(-1)[0] += 1.0

    dp.debug_after_update = hook
    dp.step(batch(0))
    return refused(dp.step, batch(1))


def world_suite(tr, scen):
    """Every scenario this world serves, in one spawn."""
    out = {}
    for name, kind, kw in scen:
        if kind == "train":
            out[name] = train(tr, **kw)
        elif kind == "float":
            out[name] = (float_dp(tr), int_dp_nodrop(tr))
        elif kind == "nan":
            out[name] = nan_case(tr)
        elif kind == "perturb":
            out[name] = perturb_case(tr)
        elif kind == "bad_units":
            net, o = build("sgd")
            out[name] = refused(ExactDataParallel, net, o, loss_fn, units=kw["units"], transport=tr)[:2]
    return out


def _main_scenarios(w):
    return [("sgd", "train", dict(opt="sgd", jitter=w)),
            ("adamw", "train", dict(opt="adamw", jitter=w + 100)),
            ("sgd_native", "train", dict(opt="sgd", mode="native", jitter=w + 200)),
            ("adamw_native", "train", dict(opt="adamw", mode="native")),
            ("sgd_b7", "train", dict(opt="sgd", buckets=7)),
            ("adamw_b100", "train", dict(opt="adamw", buckets=100, mode="native")),
            ("nan", "nan", {}), ("perturb", "perturb", {})]


def _same_on_every_rank(res):
    for r in res:
        assert not isinstance(r, RankError), r
    first = res[0]
    for r in res[1:]:
        assert r.keys() == first.keys()
        for k in first:
            a, b = first[k], r[k]
            if isinstance(a, dict):
                assert a["losses"] == b["losses"] and a["shas"] == b["shas"] and a["grads"] == b["grads"], k
                assert all(torch.equal(x, y) for x, y in zip(a["params"], b["params"])), k
            else:
                assert a == b, (k, a, b)
    return first


@pytest.fixture(scope="module")
def ckdir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("exact_dp_ck"))


@pytest.fixture(scope="module")
def world2(ckdir):
    scen = _main_scenarios(2) + [
        ("save_sgd", "train", dict(opt="sgd", steps=2, save=os.path.join(ckdir, "w2_sgd.pt"), save_at=2)),
        ("save_adamw", "train", dict(opt="adamw", steps=2, save=os.path.join(ckdir, "w2_adamw.pt"), save_at=2)),
        ("float", "float", {}), ("bad_units", "bad_units", dict(units=3))]
    return _same_on_every_rank(run_world(world_suite, 2, scen, timeout=150))


@pytest.fixture(scope="module")
def world4(ckdir, world2):
    scen = _main_scenarios(4) + [
        ("resume_sgd", "train", dict(opt="sgd", load=os.path.join(ckdir, "w2_sgd.pt"), jitter=44)),
        ("resume_adamw", "train", dict(opt="adamw", load=os.path.join(ckdir, "w2_adamw.pt"))),
        ("float", "float", {}), ("bad_units", "bad_units", dict(units=6))]
    return _same_on_every_rank(run_world(world_suite, 4, scen, timeout=150))


@pytest.fixture(scope="module")
def world8(ckdir):
    scen = _main_scenarios(8) + [
        ("save_sgd", "train", dict(opt="sgd", steps=2, save=os.path.join(ckdir, "w8_sgd.pt"), save_at=2, jitter=8)),
        ("save_adamw", "train", dict(opt="adamw", steps=2, save=os.path.join(ckdir, "w8_adamw.pt"), save_at=2))]
    return _same_on_every_rank(run_world(world_suite, 8, scen, timeout=180))


class _OneThread:
    def __enter__(self):
        self.n = torch.get_num_threads()
        torch.set_num_threads(1)

    def __exit__(self, *a):
        torch.set_num_threads(self.n)


@pytest.fixture(scope="module")
def ref():
    """The single process reference: the same trainer over LoopbackTransport at W = 1, one thread."""
    tr = LoopbackTransport()
    with _OneThread():
        return {"sgd": train(tr, "sgd"), "adamw": train(tr, "adamw"), "float": float_dp(tr),
                "int_nodrop": int_dp_nodrop(tr)}


def assert_same(a, b):
    assert a["losses"] == b["losses"]
    assert [x.hex() for x in a["losses"]] == [x.hex() for x in b["losses"]]
    assert a["grads"] == b["grads"]
    assert a["shas"] == b["shas"]
    assert len(a["params"]) == len(b["params"])
    assert all(torch.equal(x, y) for x, y in zip(a["params"], b["params"]))


@pytest.mark.parametrize("w", [2, 4, 8])
def test_bits_equal_single_process(w, ref, request):
    res = request.getfixturevalue(f"world{w}")
    for name, opt in [("sgd", "sgd"), ("adamw", "adamw"), ("sgd_native", "sgd"), ("adamw_native", "adamw"),
                      ("sgd_b7", "sgd"), ("adamw_b100", "adamw")]:
        assert_same(res[name], ref[opt])
    assert len(ref["sgd"]["losses"]) == STEPS and ref["sgd"]["params"][0].dtype == torch.float32


def test_reference_buckets_and_modes_agree(ref):
    with _OneThread():
        tr = LoopbackTransport()
        for kw in (dict(buckets=1), dict(buckets=50, mode="native"), dict(mode="native")):
            assert_same(train(tr, "adamw", **kw), ref["adamw"])


def test_resume_w2_to_w4(world4, ref):
    for opt in ("sgd", "adamw"):
        got = world4[f"resume_{opt}"]
        assert_same(got, {k: (v[2:] if isinstance(v, list) and k != "params" else v) for k, v in ref[opt].items()})


def test_resume_w8_to_w1(world8, ckdir, ref):
    with _OneThread():
        for opt in ("sgd", "adamw"):
            got = train(LoopbackTransport(), opt, load=os.path.join(ckdir, f"w8_{opt}.pt"))
            assert world8[f"save_{opt}"]["shas"] == ref[opt]["shas"][:2]
            assert got["shas"] == ref[opt]["shas"][2:] and got["losses"] == ref[opt]["losses"][2:]
            assert all(torch.equal(x, y) for x, y in zip(got["params"], ref[opt]["params"]))


def test_checkpoint_mismatch_ts1946(world8, ckdir):
    path = os.path.join(ckdir, "w8_sgd.pt")
    with _OneThread():
        net, o = build("sgd")
        with pytest.raises(FixedPointError, match=r"\[TS1946\]"):
            ExactDataParallel.load(path, net, o, loss_fn, units=4)
        dp = ExactDataParallel(net, o, loss_fn, units=4)
        with pytest.raises(FixedPointError, match=r"\[TS1946\].*units: checkpoint 8, this run 4"):
            dp.load_state_dict(torch.load(path, weights_only=True))
        net, o = build("adamw")   # another optimizer layout
        with pytest.raises(FixedPointError, match=r"\[TS1946\].*optimizer_layout"):
            ExactDataParallel.load(path, net, o, loss_fn)
        net, o = build("sgd")
        dp = ExactDataParallel.load(path, net, o, loss_fn)
        with pytest.raises(FixedPointError, match=r"\[TS1946\].*global batch of 16"):
            dp.step(batch(2, rows=8))
    n = torch.get_num_threads()
    if n > 1:   # another thread count than the checkpoint's
        net, o = build("sgd")
        with pytest.raises(FixedPointError, match=r"\[TS1946\].*num_threads"):
            ExactDataParallel.load(path, net, o, loss_fn)


def test_partition_refusals_ts1945(world2, world4):
    net, o = build("sgd")
    dp = ExactDataParallel(net, o, loss_fn, units=UNITS)
    with pytest.raises(FixedPointError, match=r"\[TS1945\]"):
        dp.step(batch(0, rows=12))      # 12 rows do not cut into 8 units
    with pytest.raises(FixedPointError, match=r"\[TS1945\]"):
        dp.step((torch.zeros(16, D_IN), torch.zeros(8)))
    assert world2["bad_units"] == ("err", "TS1945")   # 3 units over 2 ranks, every rank
    assert world4["bad_units"] == ("err", "TS1945")   # 6 units over 4 ranks

    class Two(Transport):
        rank, world = 0, 2
    with pytest.raises(FixedPointError, match=r"\[TS1945\]"):
        ExactDataParallel(net, o, loss_fn, units=5, transport=Two())


@pytest.mark.parametrize("w", [2, 8])
def test_replica_divergence_ts1947(w, request):
    res = request.getfixturevalue(f"world{w}")["perturb"]
    assert res[:2] == ("err", "TS1947") and f"rank {w - 1}'s parameters" in res[2]


@pytest.mark.parametrize("w", [2, 8])
def test_nonfinite_unit_ts1940(w, request):
    code, unchanged, steps = request.getfixturevalue(f"world{w}")["nan"]
    assert code == ("err", "TS1940") and unchanged and steps == 1
    with _OneThread():
        assert nan_case(LoopbackTransport()) == (("err", "TS1940"), True, 1)


def test_float_allreduce_differs_integer_does_not(world2, world4, ref):
    f1, f2, f4 = ref["float"], world2["float"][0], world4["float"][0]
    assert f1 != f2 and f2 != f4 and f1 != f4      # plain float32 sums: bits change with W
    assert ref["int_nodrop"] == world2["float"][1] == world4["float"][1]   # the integer path: they do not


def _fail_on_one(tr):
    if tr.rank == 1:
        raise FixedPointError("TS1944", "planned failure")
    tr.all_gather_bytes(torch.zeros(1, dtype=torch.uint8))   # never completes: its peer is gone
    return "unreachable"


def test_run_world_reports_failures_without_hanging():
    res = run_world(_fail_on_one, 2, timeout=60, grace=2)
    assert isinstance(res[1], RankError) and res[1].code == "TS1944" and res[1].kind == "error"
    assert isinstance(res[0], RankError) and res[0].kind in ("aborted", "error")


def test_padded_grid_equals_the_flat_grid():
    """fp.PaddedGrid (the trainer's one buffer layout) gives the exponents, integers and decoded floats
    of block_exponents, encode and decode on the flat tensors, for shapes that end mid block, empty
    tensors and mixed dtypes."""
    from truestar.parallel import fixedpoint as fp

    g = torch.Generator().manual_seed(3)
    vals = [torch.randn(1000, generator=g) * 1e-30, torch.zeros(0), torch.randn(3, 5, generator=g).double() * 1e20,
            torch.randn(70, generator=g).to(torch.bfloat16), torch.zeros(9), torch.randn(1, generator=g)]
    for block in (1, 7, 64, 1024):
        plan = fp.ScalePlan.of(vals, block=block)
        grid = fp.PaddedGrid(plan, "cpu")
        buf = grid.pack(vals)
        e = fp.block_exponents(vals, plan)
        assert grid.exponents(buf).equal(e)
        for bad in (float("nan"), float("inf"), -float("inf")):     # NONFINITE through the block max too
            v2 = [v.clone() for v in vals]
            v2[2].view(-1)[7] = bad
            assert grid.exponents(grid.pack(v2)).equal(fp.block_exponents(v2, plan))
        s = fp.shifts(e, 6)
        q, qp = fp.encode(vals, plan, s), grid.encode(buf, s)
        assert torch.cat([qp[st:st + n] for st, n in zip(grid.starts, plan.sizes)]).equal(q)
        pad = torch.ones(grid.numel, dtype=torch.bool)
        for st, n in zip(grid.starts, plan.sizes):
            pad[st:st + n] = False
        assert not qp[pad].any()
        dt = [v.dtype for v in vals]
        for a, b in zip(fp.decode(q * 6 - 1, plan, s, divisor=6, dtypes=dt),
                        grid.decode(qp * 6 - pad.logical_not().long(), s, divisor=6, dtypes=dt)):
            assert a.view(torch.uint8).equal(b.contiguous().view(torch.uint8))


def _adversarial(dtype, g):
    """Values that stress the grid: zeros of both signs, subnormals of ``dtype``, values next to its
    largest and smallest normal, and blocks that mix magnitudes 2**100 apart."""
    fi = torch.finfo(dtype)
    x = torch.randn(3000, generator=g, dtype=torch.float64) * torch.exp2(
        torch.randint(-80, 80, (3000,), generator=g).to(torch.float64))
    special = torch.tensor([0.0, -0.0, fi.tiny, -fi.tiny, fi.tiny / 2, fi.tiny / 8, -fi.tiny / 1024, fi.max, -fi.max,
                            fi.max / 3, 1.0, -1.0, 0.5, 2.5, -2.5, 3.5, 2.0 ** -100, -(2.0 ** 100)], dtype=torch.float64)
    if dtype == torch.float64:
        special = torch.cat([special, torch.tensor([2.0 ** -1060, -(2.0 ** -1074), 2.0 ** -950, 2.0 ** 1023])])
    else:
        special = torch.cat([special, torch.tensor([2.0 ** -149, -(2.0 ** -149), 2.0 ** -126 * 3, 2.0 ** 127])])
    x = torch.cat([special.clamp(-fi.max, fi.max), x.clamp(-fi.max, fi.max), special.flip(0).clamp(-fi.max, fi.max)])
    return x.to(dtype)   # finite: TS1940 refuses an inf or a nan before any encode


def check_grid_fast_path(device):
    """PaddedGrid on a float32 or float64 buffer (the fast path: one pass kernels on CUDA) against the
    reference functions block_exponents, encode and decode on the flat tensors, bit for bit."""
    from truestar.parallel import fixedpoint as fp

    g = torch.Generator().manual_seed(11)
    narrow = [_adversarial(torch.float32, g), torch.zeros(0), _adversarial(torch.float32, g)[:1029].flip(0),
              _adversarial(torch.bfloat16, g)[:333], torch.zeros(7), -torch.zeros(5), _adversarial(torch.float16, g)[:70],
              torch.full((3,), 2.0 ** -149)]
    wide = narrow[:2] + [_adversarial(torch.float64, g), torch.full((9,), 2.0 ** -1070, dtype=torch.float64)] + narrow[2:]
    for vals in (narrow, wide):
        dts = [v.dtype for v in vals]
        for block in (1, 7, 1024):
            plan = fp.ScalePlan.of(vals, block=block)
            grid = fp.PaddedGrid(plan, device)
            bdt = grid.buffer_dtype(dts)
            assert bdt == (torch.float64 if vals is wide else torch.float32)
            dev = [v.to(device) for v in vals]
            buf = grid.pack(dev, dtype=bdt)
            e = fp.block_exponents(vals, plan)
            assert grid.exponents(buf).cpu().equal(e)
            for i, bad in ((0, float("nan")), (2, float("inf")), (2, -float("inf")), (3, float("nan"))):
                v2 = [v.clone() for v in vals]
                v2[i].view(-1)[min(5, v2[i].numel() - 1)] = bad
                assert grid.exponents(grid.pack([v.to(device) for v in v2], dtype=bdt)).cpu().equal(
                    fp.block_exponents(v2, plan))
            other = [(v * 0.75).to(v.dtype) if v.dtype != torch.float64 else v / 7 for v in vals]   # a second summand
            e2 = torch.maximum(e, fp.block_exponents(other, plan))
            for units in (1, 6, 1 << 24):
                s = fp.shifts(e2, units)
                q = fp.encode(vals, plan, s)
                qp = grid.encode(buf, s.to(device))
                assert torch.cat([qp[st:st + n] for st, n in zip(grid.starts, plan.sizes)]).cpu().equal(q)
                pad = torch.ones(grid.numel, dtype=torch.bool)
                for st, n in zip(grid.starts, plan.sizes):
                    pad[st:st + n] = False
                assert not qp.cpu()[pad].any()
                q2 = fp.encode(other, plan, s)
                acc = grid.encode(grid.pack([v.to(device) for v in other], dtype=bdt), s.to(device), qp.clone())
                total = q + q2
                assert torch.cat([acc[st:st + n] for st, n in zip(grid.starts, plan.sizes)]).cpu().equal(total)
                for divisor in (1, 3, 4, 6, 8):
                    for dt in (dts, [torch.float32] * len(vals), [torch.float64] * len(vals)):
                        want = fp.decode(total, plan, s, divisor=divisor, dtypes=dt)
                        got = grid.decode(acc, s.to(device), divisor=divisor, dtypes=dt)
                        for a, b in zip(want, got):
                            assert a.dtype == b.dtype
                            assert a.view(torch.uint8).equal(b.cpu().contiguous().view(torch.uint8))
                    one = grid.decode_of(acc, s.to(device), divisor, torch.float32)
                    ref = grid.decode(acc, s.to(device), divisor=divisor)
                    for (st, n), r in zip(zip(grid.starts, plan.sizes), ref):
                        assert one[st:st + n].cpu().view(torch.int32).equal(r.to(torch.float32).cpu().view(torch.int32))
    empty = fp.PaddedGrid(fp.ScalePlan((0, 0), 7), device)
    b0 = empty.new(torch.float32)
    e0 = empty.exponents(b0)
    assert e0.numel() == 0 and empty.encode(b0, e0).numel() == 0
    assert [t.numel() for t in empty.decode(empty.encode(b0, e0), e0, divisor=3, dtypes=[torch.float32] * 2)] == [0, 0]


def test_padded_grid_fast_path_equals_the_flat_grid():
    """A float32 unit buffer (every gradient float32, float16 or bfloat16) and the out of place and
    accumulating encode give the reference functions' exponents, integers and decoded bits."""
    check_grid_fast_path("cpu")


def test_check_every_takes_the_digests_on_checking_steps_only():
    """The two sha256 digests (a host copy and a CPU hash each) are the cost of the replica check, so
    they are taken every check_every steps and skipped otherwise; the parameter bits do not change."""
    def run(check_every):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        dp = ExactDataParallel(net, opt, lambda m, b: ((m(b[0]) - b[1]) ** 2).mean(), units=4,
                               check_every=check_every)
        g = torch.Generator().manual_seed(2)
        res = [dp.step((torch.randn(8, 4, generator=g), torch.randn(8, 1, generator=g))) for _ in range(6)]
        return res, state_sha256(net)

    every, h1 = run(1)
    third, h3 = run(3)
    never, h0 = run(0)
    assert h1 == h3 == h0
    assert all(r.params_sha256 and r.grads_sha256 for r in every)
    assert [r.params_sha256 is not None for r in third] == [False, False, True, False, False, True]
    assert third[2].params_sha256 == every[2].params_sha256 and third[5].grads_sha256 == every[5].grads_sha256
    assert all(r.params_sha256 is None and r.grads_sha256 is None for r in never)
    assert [r.loss for r in never] == [r.loss for r in every]


def _overlap_case(tr, buckets):
    return train(tr, opt="adamw", mode="native", buckets=buckets, overlap=True)



@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("buckets", [None, 64, 300])
def test_overlapped_sum_has_the_flat_paths_bits(world, buckets):
    """overlap=True (exponent MAX and int64 reduce scatter per bucket during the last unit's backward,
    the decoded shards all gathered) gives the losses, gradient digests and parameters of the flat
    path at W = 1, at every world size and bucket size."""
    with _OneThread():   # the ranks of run_world run with one intra op thread
        ref = train(LoopbackTransport(), opt="adamw", mode="native")
        got = [_overlap_case(LoopbackTransport(), buckets)] if world == 1 else run_world(_overlap_case, world,
                                                                                         buckets, timeout=240.0)
    for r, g in enumerate(got):
        assert not isinstance(g, RankError), g
        assert g["losses"] == ref["losses"] and g["grads"] == ref["grads"] and g["shas"] == ref["shas"], r


def _overlap_nan(tr, units, unit):
    net, o = build("sgd")
    dp = ExactDataParallel(net, o, loss_fn, units=units, transport=tr, mode="native", overlap=True,
                           bucket_entries=64)
    dp.step(batch(0))
    before = state_sha256(net)
    b = batch(1)
    b["x"][unit * (B // units), 0] = float("nan")
    out = refused(dp.step, b)
    return out[:2], before == state_sha256(net), dp.step_count


# (world, units, the unit holding the nan): the int64 sum (W = 4, two units per rank), the exchange of
# one unit per rank with the nan on the last rank and on the first, and the exchange of two units per
# rank at W = 2 with the nan in an earlier unit
@pytest.mark.parametrize("world,units,unit", [(4, UNITS, 5), (4, 4, 3), (4, 4, 0), (2, 4, 2)])
def test_overlapped_sum_refuses_a_nan_on_every_rank(world, units, unit):
    for res in run_world(_overlap_nan, world, units, unit, timeout=240.0):
        assert not isinstance(res, RankError), res
        assert res == (("err", "TS1940"), True, 1)


def test_overlap_needs_native_mode():
    net, o = build("sgd")
    with pytest.raises(FixedPointError, match="TS1944"):
        ExactDataParallel(net, o, loss_fn, units=UNITS, mode="bytes", overlap=True)


def _exchange_case(tr, units):
    return train(tr, opt="adamw", mode="native", buckets=64, overlap=True, units=units)


@pytest.mark.parametrize("world", [2, 4])
def test_overlapped_exchange_of_unit_gradients_has_the_flat_paths_bits(world):
    """With one unit per rank the overlapped sum exchanges the float unit gradients (an all to all of
    each rank's shard) and every rank sums its shard in int64: the bits of the flat path at W = 1."""
    with _OneThread():
        ref = train(LoopbackTransport(), opt="adamw", mode="native", units=world)
        got = run_world(_exchange_case, world, world, timeout=240.0)
    for r, g in enumerate(got):
        assert not isinstance(g, RankError), g
        assert g["losses"] == ref["losses"] and g["grads"] == ref["grads"] and g["shas"] == ref["shas"], r


def _multi_exchange_case(tr, units, max_bytes):
    import torch.distributed as dist

    calls = []
    real = dist.all_to_all_single

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    dist.all_to_all_single = counted
    old = ExactDataParallel.EXCHANGE_MAX_BYTES
    ExactDataParallel.EXCHANGE_MAX_BYTES = max_bytes
    try:
        out = train(tr, opt="adamw", mode="native", buckets=64, overlap=True, units=units)
    finally:
        dist.all_to_all_single = real
        ExactDataParallel.EXCHANGE_MAX_BYTES = old
    out["all_to_alls"] = len(calls)
    return out


@pytest.mark.parametrize("world,units,max_bytes", [(2, 4, 8), (2, 8, 16)])
def test_overlapped_exchange_with_several_units_per_rank_has_the_flat_paths_bits(world, units, max_bytes):
    """At W = 2 with two or more units per rank the overlapped sum still exchanges the float unit gradients (the
    earlier units' all to alls start right after their backward) and every rank sums its shard of all
    units in int64: the bits of the flat path at W = 1, and all to alls were sent."""
    with _OneThread():
        ref = train(LoopbackTransport(), opt="adamw", mode="native", units=units)
        got = run_world(_multi_exchange_case, world, units, max_bytes, timeout=240.0)
    for r, g in enumerate(got):
        assert not isinstance(g, RankError), g
        assert g["all_to_alls"] > 0, r
        assert g["losses"] == ref["losses"] and g["grads"] == ref["grads"] and g["shas"] == ref["shas"], r


def test_overlap_buckets_are_smaller_with_one_unit_per_rank():
    """With one unit per rank the overlapped sum cuts its buckets at OVERLAP_BUCKET_ONE_UNIT entries, with
    more units per rank at OVERLAP_BUCKET (the plan only: the bits do not depend on the bucket size)."""
    net = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 64))
    o = torch.optim.SGD(net.parameters(), lr=0.1)
    old = ExactDataParallel.OVERLAP_BUCKET, ExactDataParallel.OVERLAP_BUCKET_ONE_UNIT
    ExactDataParallel.OVERLAP_BUCKET, ExactDataParallel.OVERLAP_BUCKET_ONE_UNIT = 1 << 14, 1 << 12
    try:
        sizes = {}
        for units in (1, 2):
            dp = ExactDataParallel(net, o, lambda m, b: m(b).sum(), units=units, mode="native", overlap=True,
                                   block=64)
            sizes[units] = len(dp._overlap_plan(dp._grid())["buckets"])
    finally:
        ExactDataParallel.OVERLAP_BUCKET, ExactDataParallel.OVERLAP_BUCKET_ONE_UNIT = old
    assert sizes[1] > sizes[2] >= 1, sizes


def _fill_run(fill):
    import torch.utils.deterministic as det

    old = ExactDataParallel.FILL_UNINITIALIZED
    ExactDataParallel.FILL_UNINITIALIZED = fill
    seen = []
    try:
        net, o = build("adamw")
        dp = ExactDataParallel(net, o, loss_fn, units=UNITS, mode="native")
        dp.debug_after_update = lambda _dp: seen.append(det.fill_uninitialized_memory)
        losses = [dp.step(batch(k)).loss for k in range(STEPS)]
    finally:
        ExactDataParallel.FILL_UNINITIALIZED = old
    return seen, losses, state_sha256(net)


def test_a_step_runs_without_torchs_uninitialized_memory_fill_and_restores_it():
    """With deterministic algorithms on, torch fills every new tensor before its kernel writes it unless
    torch.utils.deterministic.fill_uninitialized_memory is off: a step turns it off (every kernel of the
    step writes its whole output), puts the caller's value back after the step, and gives the bits of a
    step that keeps the fill."""
    import torch.utils.deterministic as det

    prev_alg, prev_fill = torch.are_deterministic_algorithms_enabled(), det.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    det.fill_uninitialized_memory = True
    try:
        seen, losses, sha = _fill_run(False)
        after = det.fill_uninitialized_memory
        seen_on, losses_on, sha_on = _fill_run(True)
    finally:
        torch.use_deterministic_algorithms(prev_alg)
        det.fill_uninitialized_memory = prev_fill
    assert seen == [False] * STEPS and after is True
    assert seen_on == [True] * STEPS
    assert losses == losses_on and sha == sha_on


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "1"])
def test_nccl_max_ctas_takes_a_positive_int_with_overlap(bad):
    """nccl_max_ctas caps the CTAs of the overlapped sum's communicators: a positive int with overlap=True
    is taken (and kept through load), anything else and any value without overlap is refused with TS1944."""
    net = nn.Sequential(nn.Linear(8, 8))
    o = torch.optim.SGD(net.parameters(), lr=0.1)
    loss = lambda m, b: m(b).sum()  # noqa: E731
    dp = ExactDataParallel(net, o, loss, units=2, mode="native", overlap=True, nccl_max_ctas=1)
    assert dp.nccl_max_ctas == 1
    with pytest.raises(FixedPointError, match="TS1944"):
        ExactDataParallel(net, o, loss, units=2, mode="native", overlap=True, nccl_max_ctas=bad)
    with pytest.raises(FixedPointError, match="TS1944"):
        ExactDataParallel(net, o, loss, units=2, mode="native", nccl_max_ctas=1)


def test_bench_side_names_carry_a_cta_cap():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bench_dist_scaling", os.path.join(os.path.dirname(__file__), "..", "scripts", "bench_dist_scaling.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    assert b.parse_side("ddp_cta1") == ("ddp", None, None, None) and b.side_ctas("ddp_cta1") == 1
    assert b.parse_side("truestar_u4_ovl_c50_cta2") == ("truestar", 4, "ovl", 50)
    assert b.side_ctas("truestar_u4_ovl_c50_cta2") == 2 and b.side_ctas("ddp") is None


def test_overlapping_steps_share_one_save_and_restore_of_the_fill_setting():
    """Two steps that overlap (threads) save the caller's fill setting once and the last one out puts it
    back; a save and restore per step would leave it off (first saves on, second saves off, first restores
    on, second restores off). Fails before: the per step version ends with False."""
    import torch.utils.deterministic as det
    from truestar.parallel import exact_dp

    prev = det.fill_uninitialized_memory
    det.fill_uninitialized_memory = True
    try:
        a = exact_dp._fill_scope(False)
        b = exact_dp._fill_scope(False)
        a.__enter__()
        assert det.fill_uninitialized_memory is False
        b.__enter__()
        a.__exit__(None, None, None)
        assert det.fill_uninitialized_memory is False      # b still runs
        b.__exit__(None, None, None)
        assert det.fill_uninitialized_memory is True
        with exact_dp._fill_scope(True):
            assert det.fill_uninitialized_memory is True
        det.fill_uninitialized_memory = False
        with exact_dp._fill_scope(True):                    # True keeps the caller's setting, here off
            assert det.fill_uninitialized_memory is False
        assert det.fill_uninitialized_memory is False
    finally:
        det.fill_uninitialized_memory = prev
