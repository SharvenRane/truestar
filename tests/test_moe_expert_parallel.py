"""Expert parallel routed experts (truestar.moe.expert_parallel): real gloo ranks, each holding its own
tokens and E / ep experts, against one process running the single device routed experts over the
group's tokens with all E experts.

Bitwise, every bit: the layer output and dx per token, dw (through the router), every expert weight
gradient, the router gradient (summed over ranks in rank order, as one process sums per rank pieces)
and the parameters after one AdamW step. On the CPU at ep 2 and 4 and at ep 2 x dp 2; on one shared
GPU at ep 2 (two gloo ranks on cuda:0). A planted arrival order combine (k = 4) is caught. Layouts the
path does not run are refused on every rank (TS680), an expert index out of range too (TS1180).
"""

import os
import sys

import pytest
import torch

needs_gloo = pytest.mark.skipif(not (torch.distributed.is_available() and torch.distributed.is_gloo_available()),
                                reason="needs torch.distributed with gloo")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

E, H, I, K = 8, 32, 48, 4
DT = {"float32": torch.float32, "float64": torch.float64, "bfloat16": torch.bfloat16}


def _rank_entry(target, *args):
    """One rank; its exit code is its verdict (os._exit skips a teardown that can abort, as in
    tests/test_multirank.py)."""
    import traceback
    code = 0
    try:
        target(*args)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _spawn(target, world, *args, timeout=300):
    import torch.multiprocessing as mp

    ps = [mp.get_context("spawn").Process(target=_rank_entry, args=(target, r, world) + args) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout)
        if p.is_alive():
            p.kill()
    return [p.exitcode for p in ps]


SKEW = {"on": False, "world": 0}


def _tokens(r):
    """Unequal token counts per rank; skewed: the last rank holds no token at all."""
    if SKEW["on"] and r == SKEW["world"] - 1:
        return 0
    return 7 + 5 * r


def _data(world, dtype, device):
    """Every rank's tokens and targets and the full layer's parameters, the same on every process."""
    g = torch.Generator().manual_seed(1234)
    xs = [torch.randn(_tokens(r), H, generator=g, dtype=torch.float64) for r in range(world)]
    ts = [torch.randn(_tokens(r), H, generator=g, dtype=torch.float64) for r in range(world)]
    wr = torch.randn(E, H, generator=g, dtype=torch.float64) * 0.5
    gu = torch.randn(E, 2 * I, H, generator=g, dtype=torch.float64) * H ** -0.5
    dn = torch.randn(E, H, I, generator=g, dtype=torch.float64) * I ** -0.5
    c = lambda t: t.to(dtype).to(device)                     # noqa: E731
    return [c(x) for x in xs], [c(t) for t in ts], c(wr), c(gu), c(dn)


def _route(x, wr):
    from truestar.moe.routing import route_topk
    logits = (x @ wr.t()).float()
    if SKEW["on"]:          # every token picks the lower half of the experts: their members only
        logits = logits + torch.cat([torch.zeros(E // 2), torch.full((E - E // 2,), -1e4)]).to(logits.device)
    probs = torch.softmax(logits, -1)
    v, i = route_topk(probs, K)
    return i, v / v.sum(-1, keepdim=True)


def _opt(params):
    return torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1, foreach=False)


def _bits(t):
    t = t.detach().cpu().contiguous()
    m = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32, torch.float64: torch.int64}
    return t.view(m[t.dtype])


# ----------------------------------------------------------------------------- rank side


def _ep_rank(rank, world, d, ep, dtype_name, device, plant):
    import faulthandler
    faulthandler.enable(all_threads=True)
    torch.set_num_threads(1)
    from truestar.moe import expert_parallel as EP
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join

    dev = "cuda:0" if device == "cuda" else "cpu"
    SKEW.update(on=plant == "skew", world=world)
    info = join(rank, world, file_init_method(os.path.join(d, "init")), device=dev, backend="gloo", timeout=120)
    groups = EP.make_expert_parallel_groups(world, ep)
    comm = DeviceComm(rank, world, dev, info.backend, groups)
    eg, dg = EP.expert_parallel_groups(world, ep)
    mine = [g for g in eg if rank in g][0]
    rep = [g for g in dg if rank in g][0]
    group = EP.ExpertGroup(comm, mine, E)
    xs, ts, wr0, gu0, dn0 = _data(world, DT[dtype_name], dev)
    x = xs[rank].clone().requires_grad_(True)
    wr = wr0.clone().requires_grad_(True)
    gu = gu0[group.local()].clone().requires_grad_(True)
    dn = dn0[group.local()].clone().requires_grad_(True)
    idx, w = _route(x, wr)
    if plant == "arrival":
        _plant_arrival_order(EP, idx, group.per)
    out = EP.ep_routed_experts(x, idx, w, gu, dn, "silu", group)
    loss = (out.float() * ts[rank].float()).sum()
    loss.backward()
    grads = {"x": x.grad.clone(), "wr_local": wr.grad.clone()}
    wr.grad = comm.all_reduce(wr.grad, tuple(range(world)), "router gradient")
    if len(rep) > 1:
        gu.grad = comm.all_reduce(gu.grad, rep, "expert gradient over data parallel")
        dn.grad = comm.all_reduce(dn.grad, rep, "expert gradient over data parallel")
    grads.update(wr=wr.grad.clone(), gu=gu.grad.clone(), dn=dn.grad.clone())
    opt = _opt([wr, gu, dn])
    opt.step()
    res = {"out": out.detach(), "idx": idx, "w": w.detach(), **grads, "wr_new": wr.detach(), "gu_new": gu.detach(),
           "dn_new": dn.detach(), "first": group.first, "per": group.per, "stats": dict(group.stats)}
    torch.save({k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in res.items()},
               os.path.join(d, f"rank{rank}.pt"))
    from truestar.parallel.devices import leave
    leave()


def _plant_arrival_order(EP, idx, per):
    """The mutation, injected from the test only: the forward combine sums each token's slots in the
    order their members answer (by member), not slot order, by wrapping the module's private
    ``_combine`` in this rank's process."""
    real = EP._combine
    dest = torch.div(idx, per, rounding_mode="floor")
    T, k = dest.shape
    o = torch.sort(dest, dim=1, stable=True).indices
    perm = (torch.arange(T, device=dest.device)[:, None] * k + o).reshape(-1)

    def arrival(y, w, T_, k_, out_dtype, cuda):
        if w is None or T_ != T or k_ != k:
            return real(y, w, T_, k_, out_dtype, cuda)
        return real(y.index_select(0, perm), w.reshape(-1).index_select(0, perm).view(T, k), T_, k_, out_dtype, cuda)
    EP._combine = arrival


# ----------------------------------------------------------------------------- one process reference


def _reference(world, ep, dtype, device, skew=False):
    """One process: per rank routers (as each rank routes its own tokens), then per expert group the
    single device routed experts over the group's tokens in group order with all E experts; router
    gradients summed over ranks in rank order, expert gradients over groups in group order."""
    from truestar.moe import expert_parallel as EP
    from truestar.moe import routed as R

    dev = "cuda:0" if device == "cuda" else "cpu"
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    SKEW.update(on=skew, world=world)
    try:
        xs, ts, wr0, gu0, dn0 = _data(world, dtype, dev)
        eg, _ = EP.expert_parallel_groups(world, ep)
        res = {}
        wr_parts, gu_parts, dn_parts = [None] * world, [], []
        for g in eg:
            gu = gu0.clone().requires_grad_(True)
            dn = dn0.clone().requires_grad_(True)
            xl, wl, idx, w = [], [], [], []
            for r in g:
                xr = xs[r].clone().requires_grad_(True)
                wrr = wr0.clone().requires_grad_(True)
                i, ww = _route(xr, wrr)
                xl.append(xr), wl.append(wrr), idx.append(i), w.append(ww)
            out = R.routed_experts(torch.cat(xl), torch.cat(idx), torch.cat(w), gu, dn, "silu")
            loss = None
            for j, (r, o) in enumerate(zip(g, out.split([_tokens(r) for r in g]))):
                part = (o.float() * ts[r].float()).sum()
                loss = part if loss is None else loss + part
                res[r] = {"out": o.detach()}
            loss.backward()
            for j, r in enumerate(g):
                res[r].update(x=xl[j].grad, wr_local=wl[j].grad, idx=idx[j], w=w[j].detach())
                wr_parts[r] = wl[j].grad
            gu_parts.append(gu.grad)
            dn_parts.append(dn.grad)

        def fold(parts):
            acc = parts[0].clone()
            for p in parts[1:]:
                acc = acc + p
            return acc

        wr = wr0.clone().requires_grad_(True)
        gu = gu0.clone().requires_grad_(True)
        dn = dn0.clone().requires_grad_(True)
        wr.grad, gu.grad, dn.grad = fold(wr_parts), fold(gu_parts), fold(dn_parts)
        grads = dict(wr=wr.grad.clone(), gu=gu.grad.clone(), dn=dn.grad.clone())
        _opt([wr, gu, dn]).step()
        return res, grads, dict(wr_new=wr.detach(), gu_new=gu.detach(), dn_new=dn.detach())
    finally:
        torch.set_num_threads(prev)
        SKEW.update(on=False)


def _compare(d, world, ep, dtype, device, skew=False):
    """Names of every quantity that is not bitwise equal, per rank."""
    res, grads, new = _reference(world, ep, dtype, device, skew)
    bad = []
    for r in range(world):
        got = torch.load(os.path.join(d, f"rank{r}.pt"))
        s = slice(got["first"], got["first"] + got["per"])
        want = dict(res[r], wr=grads["wr"], gu=grads["gu"][s], dn=grads["dn"][s], wr_new=new["wr_new"],
                    gu_new=new["gu_new"][s], dn_new=new["dn_new"][s])
        assert torch.equal(got["idx"].cpu(), want["idx"].cpu()), f"rank {r}: routing differs"
        for name in ("out", "x", "w", "wr_local", "wr", "gu", "dn", "wr_new", "gu_new", "dn_new"):
            if not torch.equal(_bits(got[name]), _bits(want[name])):
                diff = (got[name].double().cpu() - want[name].double().cpu()).abs().max().item()
                bad.append(f"rank {r} {name} max diff {diff:.3e}")
    return bad


def _run(tmp_path, world, ep, dtype_name, device, plant="", timeout=300):
    codes = _spawn(_ep_rank, world, str(tmp_path), ep, dtype_name, device, plant, timeout=timeout)
    assert codes == [0] * world, f"rank exit codes {codes} (None: still running at the timeout, a hang)"
    return _compare(str(tmp_path), world, ep, DT[dtype_name], device, skew=plant == "skew")


@needs_gloo
@pytest.mark.parametrize("world,ep,dtype", [(2, 2, "float32"), (4, 4, "float32"), (4, 2, "float32"),
                                            (2, 2, "bfloat16")])
def test_skewed_routing_finishes_and_is_bitwise(tmp_path, world, ep, dtype):
    """Uneven load: every token routes to the lower half of the experts, so the upper members
    receive no rows at all, and the last rank holds no token. Every rank must finish within the
    timeout (a member that received nothing used to crash in its local experts while the others
    waited in the return exchange) and every bit must equal the single process step."""
    bad = _run(tmp_path, world, ep, dtype, "cpu", plant="skew", timeout=120)
    assert not bad, bad


@needs_gloo
@pytest.mark.parametrize("world,ep,dtype", [(2, 2, "float32"), (4, 4, "float32"), (4, 2, "float32"),
                                            (2, 2, "float64"), (2, 2, "bfloat16")])
def test_expert_parallel_cpu_is_bitwise_the_single_process_step(tmp_path, world, ep, dtype):
    bad = _run(tmp_path, world, ep, dtype, "cpu")
    assert not bad, bad


@needs_gloo
def test_arrival_order_combine_is_caught(tmp_path):
    """The planted mutation: each token's k = 4 slots summed in the order their members answer, not
    slot order. The output (and what follows from it) is no longer the single device bits."""
    bad = _run(tmp_path, 2, 2, "float32", "cpu", plant="arrival")
    assert any(b.startswith("rank 0 out") or b.startswith("rank 1 out") for b in bad), bad


@needs_gloo
@needs_cuda
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_expert_parallel_shared_gpu_is_bitwise_the_single_gpu_step(tmp_path, dtype):
    """Two gloo ranks on one GPU (simulated ranks, staged through the host): the Triton routed
    kernels run each rank's experts with the single GPU call's block sizes; every bit matches."""
    bad = _run(tmp_path, 2, 2, dtype, "cuda")
    assert not bad, bad


@needs_gloo
@needs_cuda
def test_arrival_order_combine_is_caught_on_gpu(tmp_path):
    bad = _run(tmp_path, 2, 2, "float32", "cuda", plant="arrival")
    assert any(" out " in b for b in bad), bad


@needs_gloo
@needs_cuda
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_skewed_routing_finishes_and_is_bitwise_on_gpu(tmp_path, dtype):
    bad = _run(tmp_path, 2, 2, dtype, "cuda", plant="skew", timeout=180)
    assert not bad, bad


# ----------------------------------------------------------------------------- refusals


def _refusal_rank(rank, world, d, case):
    torch.set_num_threads(1)
    from truestar.moe import expert_parallel as EP
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", backend="gloo", timeout=60)
    comm = DeviceComm(rank, world, "cpu", info.backend, EP.make_expert_parallel_groups(world, world))
    msg = "no error"
    one = rank == 1                     # every case goes wrong on rank 1 only
    try:
        group = EP.ExpertGroup(comm, tuple(range(world)), 7 if (case == "split" and one) else E)
        h = H + (8 if (case == "hidden" and one) else 0)
        x = torch.randn(5, h)
        idx = torch.tensor([[0, 1, 4, 5]] * 5)
        if case == "index" and rank == 0:
            idx[2, 1] = E               # out of range on one rank only
        w = torch.full((5, K), 0.25)
        per = group.per + (1 if (case == "experts" and one) else 0)
        gu = torch.randn(per, 2 * I, h)
        dn = torch.randn(per, h, I)
        if case == "shape" and one:
            x = x[:, None]
        if case == "dtype" and one:
            x, gu, dn, w = x.double(), gu.double(), dn.double(), w.double()
        if case == "segments" and one:
            os.environ["TRUESTAR_MOE_METHOD"] = "segments"
        if case == "compute" and one:
            import truestar.moe.experts as X

            def broken(*a, **k):
                raise MemoryError("planted: out of memory in the local experts")
            X.grouped_experts_unchecked = broken
        act = "swish" if (case == "act" and one) else "silu"
        EP.ep_routed_experts(x, idx, w, gu, dn, act, group)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
    with open(os.path.join(d, f"msg{rank}.txt"), "w", encoding="utf-8") as f:
        f.write(msg)
    leave()


@needs_gloo
@pytest.mark.parametrize("case,code", [("split", "[TS680]"), ("hidden", "[TS680]"), ("index", "[TS1180]"),
                                       ("experts", "[TS680]"), ("shape", "[TS680]"), ("dtype", "[TS680]"),
                                       ("act", "[TS680]"), ("compute", "planted: out of memory")])
def test_refusals_reach_every_rank(tmp_path, case, code):
    """Whatever only one rank gets wrong (its expert count, width, local expert count, a shape, the
    dtypes, the activation, an index, or a failure inside its local experts) is raised on every rank
    within the timeout: no rank waits in an exchange the others left."""
    codes = _spawn(_refusal_rank, 2, str(tmp_path), case, timeout=90)
    assert codes == [0, 0], f"rank exit codes {codes} (None: a hang)"
    msgs = [open(os.path.join(tmp_path, f"msg{r}.txt"), encoding="utf-8").read() for r in range(2)]
    assert all(code in m for m in msgs), msgs


@needs_gloo
@needs_cuda
def test_a_segments_method_on_one_rank_is_refused_on_every_rank(tmp_path):
    codes = _spawn(_refusal_rank_cuda, 2, str(tmp_path), "segments", timeout=120)
    assert codes == [0, 0], f"rank exit codes {codes} (None: a hang)"
    msgs = [open(os.path.join(tmp_path, f"msg{r}.txt"), encoding="utf-8").read() for r in range(2)]
    assert all("[TS680]" in m and "method" in m for m in msgs), msgs


def _refusal_rank_cuda(rank, world, d, case):
    """The segments case on CUDA tensors (the method is read only where the Triton kernels run)."""
    torch.set_num_threads(1)
    from truestar.moe import expert_parallel as EP
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave

    info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cuda:0", backend="gloo", timeout=60)
    comm = DeviceComm(rank, world, "cuda:0", info.backend, EP.make_expert_parallel_groups(world, world))
    msg = "no error"
    try:
        if rank == 1:
            os.environ["TRUESTAR_MOE_METHOD"] = "segments"
        group = EP.ExpertGroup(comm, tuple(range(world)), E)
        x = torch.randn(5, H, device="cuda:0")
        idx = torch.tensor([[0, 1, 4, 5]] * 5, device="cuda:0")
        w = torch.full((5, K), 0.25, device="cuda:0")
        EP.ep_routed_experts(x, idx, w, torch.randn(group.per, 2 * I, H, device="cuda:0"),
                             torch.randn(group.per, H, I, device="cuda:0"), "silu", group)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
    with open(os.path.join(d, f"msg{rank}.txt"), "w", encoding="utf-8") as f:
        f.write(msg)
    leave()


def test_members_out_of_rank_order_are_refused():
    from truestar.moe.expert_parallel import ExpertGroup, ExpertParallelError

    class C:
        rank = 1
    with pytest.raises(ExpertParallelError, match=r"ascending rank order"):
        ExpertGroup(C(), (1, 0), E)


def test_world_that_ep_does_not_divide_is_refused():
    from truestar.moe.expert_parallel import ExpertParallelError, expert_parallel_groups
    with pytest.raises(ExpertParallelError, match=r"\[TS680\].*does not divide a world of 6"):
        expert_parallel_groups(6, 4)
    eg, dg = expert_parallel_groups(4, 2)
    assert eg == [(0, 1), (2, 3)] and dg == [(0, 2), (1, 3)]


# ----------------------------------------------------------------------------- the bench script runs


def _bench(argv, tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import ep_dispatch_bench as B
    return B.main(argv + ["--tokens", "64", "--experts", "8", "--hidden", "64", "--inter", "96", "--warm", "1",
                          "--reps", "2", "--threads", "1", "--out", str(tmp_path / "ep.json")])


@needs_gloo
def test_bench_runs_on_cpu_ranks_and_is_bitwise(tmp_path):
    res = _bench(["--device", "cpu", "--dtype", "float32"], tmp_path)
    assert "error" not in res, res
    assert res["bitwise"] is True and res["ep"]["ms"] > 0 and len(res["ep_exchange_share"]) == 2


@needs_gloo
@needs_cuda
def test_bench_runs_on_a_shared_gpu_and_is_bitwise(tmp_path):
    """The script the lead runs on 2 x T4 over NCCL, here as two gloo ranks on one GPU in float16."""
    res = _bench(["--device", "shared", "--dtype", "float16"], tmp_path)
    assert "error" not in res, res
    assert res["bitwise"] is True and res["ep"]["ms"] > 0
