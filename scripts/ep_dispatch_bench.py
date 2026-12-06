"""Expert parallel MoE layer speed: one routed experts layer (forward + backward) spread over `world`
GPU ranks against the same layer on one GPU, and the share of the step spent in the exchanges.

    PYTHONPATH=src python scripts/ep_dispatch_bench.py --world 2 --device cuda --backend nccl \
        --tokens 4096 --experts 16 --k 2 --hidden 1024 --inter 1408 --dtype float16 --out ep.json

Self contained: the parent process times the one GPU rows (on cuda:0) and then spawns `world` ranks
(file store rendezvous, one GPU each with `--device cuda`, all on cuda:0 with `--device shared`,
gloo on the CPU with `--device cpu`). Every rank holds `--tokens` tokens and E / world experts
(`truestar.moe.expert_parallel`); routing comes from a fixed random router under moe.TIE_RULE.

Rows (median over `--reps` timed steps after `--warm` steps; every step is forward plus backward
with a fixed output gradient, synchronized at the end):

* ``one_gpu_same_tokens``: the whole layer (all E experts) on one GPU over world x tokens (the
  same global work as one expert parallel step);
* ``one_gpu_rank_tokens``: the whole layer on one GPU over one rank's tokens (information);
* ``ep``: the expert parallel step, the slowest rank's median;
* ``ep_exchange_share``: from a second pass with the exchanges timed (device synchronized around
  each all to all, so that pass is slower): exchange seconds over step seconds, per rank;
* ``bitwise``: the expert parallel output and dx on every rank against the one GPU layer over the
  concatenated tokens, every bit (the claim of the module), checked once after timing.

Timings from `--device shared` or from a machine other than the locked reference PC are
PROVISIONAL. Prints wall seconds per phase.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import torch  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _data(a, dev):
    """Every rank's tokens, routing and output gradient, and the full layer's weights (seeded)."""
    from truestar.moe.routing import route_topk

    g = torch.Generator().manual_seed(a.seed)
    dt = DTYPES[a.dtype]
    E, H, I = a.experts, a.hidden, a.inter
    wr = torch.randn(E, H, generator=g)
    gu = (torch.randn(E, 2 * I, H, generator=g) * H ** -0.5).to(dt).to(dev)
    dn = (torch.randn(E, H, I, generator=g) * I ** -0.5).to(dt).to(dev)
    ranks = []
    for _ in range(a.world):
        x = torch.randn(a.tokens, H, generator=g)
        v, i = route_topk(torch.softmax(x @ wr.t(), -1), a.k)
        dout = torch.randn(a.tokens, H, generator=g)
        ranks.append((x.to(dt).to(dev), i.to(dev), (v / v.sum(-1, keepdim=True)).to(dev), dout.to(dt).to(dev)))
    return ranks, gu, dn


def _pin_threads(n):
    """The same CPU thread counts in the one process reference and in every rank (intra op and inter
    op): a CPU matmul's bits can depend on how many threads split it, so the bitwise check compares
    like with like. Inter op threads can be set once per process, before any parallel work."""
    n = max(1, int(n))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(n)
    except RuntimeError:          # already set or parallel work already ran: keep it, but say so
        if torch.get_num_interop_threads() != n:
            print(f"note: inter op threads stay {torch.get_num_interop_threads()} (asked {n})", flush=True)
    return torch.get_num_threads()


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def _time(step, dev, warm, reps):
    t0 = time.perf_counter()
    for _ in range(warm):
        step()
    _sync(dev)
    t1 = time.perf_counter()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        step()
        _sync(dev)
        ts.append(time.perf_counter() - s)
    return statistics.median(ts), t1 - t0, time.perf_counter() - t1


def _one_gpu(a, dev):
    from truestar.moe.routed import routed_experts

    ranks, gu0, dn0 = _data(a, dev)
    rows = {}
    for name, sel in (("one_gpu_same_tokens", ranks), ("one_gpu_rank_tokens", ranks[:1])):
        x = torch.cat([r[0] for r in sel]).requires_grad_(True)
        idx = torch.cat([r[1] for r in sel])
        w = torch.cat([r[2] for r in sel]).requires_grad_(True)
        dout = torch.cat([r[3] for r in sel])
        gu = gu0.clone().requires_grad_(True)
        dn = dn0.clone().requires_grad_(True)

        def step():
            out = routed_experts(x, idx, w, gu, dn, a.act)
            torch.autograd.grad(out, (x, w, gu, dn), dout)

        med, warm_s, timed_s = _time(step, dev, a.warm, a.reps)
        rows[name] = {"ms": med * 1e3, "tokens": x.shape[0], "warm_s": round(warm_s, 2), "timed_s": round(timed_s, 2)}
        print(f"{name}: {med * 1e3:.3f} ms ({x.shape[0]} tokens; warm {warm_s:.1f} s, timed {timed_s:.1f} s)", flush=True)
        if name == "one_gpu_same_tokens":
            out = routed_experts(x, idx, w, gu, dn, a.act)
            dx, = torch.autograd.grad(out, (x,), dout)
            ref = (out.detach().cpu(), dx.cpu())
    return rows, ref


def _rank(rank, a, d):
    import faulthandler
    faulthandler.enable(all_threads=True)
    _pin_threads(a.threads)
    from truestar.moe import expert_parallel as EP
    from truestar.parallel.comm import file_init_method
    from truestar.parallel.devices import DeviceComm, join, leave

    dev = {"cuda": f"cuda:{rank}", "shared": "cuda:0", "cpu": "cpu"}[a.device]
    backend = a.backend if a.device == "cuda" else "gloo"
    t0 = time.perf_counter()
    info = join(rank, a.world, file_init_method(os.path.join(d, "init")), device=dev, backend=backend,
                timeout=a.join_timeout)
    comm = DeviceComm(rank, a.world, dev, info.backend, EP.make_expert_parallel_groups(a.world, a.world))
    group = EP.ExpertGroup(comm, tuple(range(a.world)), a.experts)
    ranks, gu0, dn0 = _data(a, dev)
    x0, idx, w0, dout = ranks[rank]
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    gu = gu0[group.local()].clone().requires_grad_(True)
    dn = dn0[group.local()].clone().requires_grad_(True)
    print(f"rank {rank}: joined ({info.backend}, {dev}) in {time.perf_counter() - t0:.1f} s", flush=True)

    def step():
        out = EP.ep_routed_experts(x, idx, w, gu, dn, a.act, group)
        torch.autograd.grad(out, (x, w, gu, dn), dout)

    med, warm_s, timed_s = _time(step, dev, a.warm, a.reps)
    group.timing = True
    group.stats.update(exchange_s=0.0, exchanges=0, rows_sent=0)
    s = time.perf_counter()
    for _ in range(a.reps):
        step()
    _sync(dev)
    tot = time.perf_counter() - s
    share = group.stats["exchange_s"] / tot if tot > 0 else float("nan")
    group.timing = False
    out = EP.ep_routed_experts(x, idx, w, gu, dn, a.act, group)
    dx, = torch.autograd.grad(out, (x,), dout)
    torch.save({"ms": med * 1e3, "warm_s": warm_s, "timed_s": timed_s, "exchange_share": share,
                "timed_pass_ms": tot / a.reps * 1e3, "rows_sent_per_step": group.stats["rows_sent"] / a.reps,
                "out": out.detach().cpu(), "dx": dx.cpu()}, os.path.join(d, f"rank{rank}.pt"))
    print(f"rank {rank}: ep step {med * 1e3:.3f} ms, exchange share {share:.1%} (warm {warm_s:.1f} s, "
          f"timed {timed_s:.1f} s)", flush=True)
    leave()


def _entry(rank, a, d):
    code = 0
    try:
        _rank(rank, a, d)
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _bits(t):
    m = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
    return t.contiguous().view(m[t.dtype])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--device", choices=("cuda", "shared", "cpu"), default="cuda")
    p.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    p.add_argument("--tokens", type=int, default=4096, help="tokens per rank")
    p.add_argument("--experts", type=int, default=16)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--inter", type=int, default=1408)
    p.add_argument("--dtype", choices=tuple(DTYPES), default="float16")
    p.add_argument("--act", default="silu")
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--join-timeout", type=float, default=600.0)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if a.device == "cuda" and torch.cuda.device_count() < a.world:
        raise SystemExit(f"--device cuda needs {a.world} GPUs; this machine has {torch.cuda.device_count()} "
                         "(use --device shared for simulated ranks on one GPU)")
    res = {"args": vars(a), "torch": torch.__version__, "backend": a.backend if a.device == "cuda" else "gloo"}
    t0 = time.perf_counter()
    dev0 = "cpu" if a.device == "cpu" else "cuda:0"
    if dev0 != "cpu":
        res["gpu"] = torch.cuda.get_device_name(0)
    prev = torch.get_num_threads()
    res["threads"] = _pin_threads(a.threads)      # the reference uses the ranks' thread count
    try:
        rows, ref = _one_gpu(a, dev0)
    finally:
        torch.set_num_threads(prev)
    res.update(rows)
    if dev0 != "cpu":
        torch.cuda.empty_cache()
    print(f"phase one_gpu: {time.perf_counter() - t0:.1f} s", flush=True)
    t1 = time.perf_counter()
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        ps = [mp.get_context("spawn").Process(target=_entry, args=(r, a, d)) for r in range(a.world)]
        for q in ps:
            q.start()
        for q in ps:
            q.join(a.join_timeout + 1800)
            if q.is_alive():
                q.kill()
        codes = [q.exitcode for q in ps]
        res["rank_exit_codes"] = codes
        if codes != [0] * a.world:
            res["error"] = f"rank exit codes {codes}"
        else:
            got = [torch.load(os.path.join(d, f"rank{r}.pt")) for r in range(a.world)]
            res["ep"] = {"ms": max(g["ms"] for g in got), "per_rank_ms": [g["ms"] for g in got],
                         "warm_s": [round(g["warm_s"], 2) for g in got], "timed_s": [round(g["timed_s"], 2) for g in got]}
            res["ep_exchange_share"] = [g["exchange_share"] for g in got]
            res["ep_timed_pass_ms"] = [g["timed_pass_ms"] for g in got]
            res["ep_rows_sent_per_step"] = [g["rows_sent_per_step"] for g in got]
            out = torch.cat([g["out"] for g in got])
            dx = torch.cat([g["dx"] for g in got])
            res["bitwise"] = bool(torch.equal(_bits(out), _bits(ref[0])) and torch.equal(_bits(dx), _bits(ref[1])))
            res["speedup_vs_one_gpu_same_tokens"] = res["one_gpu_same_tokens"]["ms"] / res["ep"]["ms"]
    print(f"phase ep ranks: {time.perf_counter() - t1:.1f} s", flush=True)
    if "ep" in res:
        print(f"ROW world {a.world} {a.device}/{res['backend']} {a.dtype} T/rank {a.tokens} E {a.experts} k {a.k} H {a.hidden} "
              f"I {a.inter}: one GPU (same tokens) {res['one_gpu_same_tokens']['ms']:.3f} ms, ep {res['ep']['ms']:.3f} ms, "
              f"x{res['speedup_vs_one_gpu_same_tokens']:.2f}, exchange share "
              f"{', '.join(f'{s:.1%}' for s in res['ep_exchange_share'])}, bitwise {res['bitwise']}", flush=True)
    else:
        print(f"ROW failed: {res.get('error')}", flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
