"""Data parallel scaling of the native training step (`truestar.train_step(..., data_parallel=comm)`)
against torch DDP and FSDP2 on the same GPUs, with the bitwise check against one GPU.

    PYTHONPATH=src python scripts/native_dp_bench.py --model mlp --worlds 1,2 --out mlp.json
    PYTHONPATH=src python scripts/native_dp_bench.py --model gpt --dim 768 --depth 12 --heads 12 \
        --vocab 50304 --ctx 1024 --batch 8 --worlds 1,2,4 --out gpt.json

Models: "mlp" is the 3 layer MLP of docs/TRAINING.md (width 1024, batch 512, cross entropy); "gpt" is
a GPT style language model (token and position embeddings, pre norm causal transformer blocks, GELU
MLP of 4 x dim, final layer norm, untied head), written once in truestar.nn and once in torch.nn.
Every arm: AdamW (lr 3e-4, weight decay 0.01), clipping at 1.0, float32, TF32 off. Strong scaling:
the global batch stays fixed, W GPUs get 1 / W of it each.

Arms (W GPUs, one process each): ts (the defaults: fixed order sums, which at W = 2 are the backend's
in place all reduce, bitwise the rank order sum; overlap 'auto', on only with two or more gradient
buckets), ts_nooverlap (sums after the backward pass, automatic CUDA graphs kept), ts_overlap (sums
always started from the launch loop), ts_scatter (the fixed order by all to all, fold and all gather
at every W, the default before 2026-11-29), ts_native (the backend's own all reduce order); torch: ddp (DistributedDataParallel, gradient_as_bucket_view) and fsdp2
(fully_shard per block and on the root). At W = 1: ts_single (the one program step, whole batch) and
torch_single. Sharded state (pass with --arms): ts_shard1 (optimizer state and summed gradients
sharded), ts_shard2 (parameters sharded between steps, gathered for the whole step); for --model mlp
also ts_layers (the MLP written as three layers, replicated) and ts_shard2_layers (the same, parameters
gathered one layer at a time). Every arm runs twice (ABBA order) with 0.5 s of warm steps before each timed round;
the reported time is the slowest rank's median over every timed step, with the 10th and 90th
percentiles; peak memory is torch's max allocated during the arm's own steps minus what other arms
held: peak_mb_per_gpu over the first call and the timed steps, first_call_peak_mb_per_gpu (compile and
the float64 checks) and steady_peak_mb_per_gpu (the timed steps only) apart. Bitwise: after timing, the ts arm restarts from the initial weights for `--check-steps` steps
and rank 0 compares every parameter with one GPU running the same step with accumulate = W (the
same per replica gradients added in rank order); the compiled executor's own float64 check of the
first call is on in every arm (TRUESTAR_VERIFY default).

Devices (--device): cuda (rank r on cuda:r, NCCL), cpu (every rank a CPU process with --threads
threads, gloo: the multi process run of a box without several GPUs; torch DDP and FSDP2 run on gloo
too) and shared (every rank on cuda:0 over gloo: simulated ranks on one GPU, for the bitwise check
only, its times say nothing about scaling).

Every rank runs the same number of steps: the warm count comes from the slowest rank (agreed by a
collective), and an arm that fails on one rank is skipped on every rank. Before 2026-11-28 each rank
warmed for 0.5 s of its own clock, so ranks ran different step counts and the next collective never
matched (the first 2x T4 runs hung there: rank 0 in the barrier, a one element all reduce,
rank 1 still in a gradient all reduce).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time


def _det():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ----------------------------------------------------------------------------- models


def ts_model(a):
    import truestar
    from truestar import Tensor, nn

    if a.model == "mlp":
        h = a.dim
        net = nn.Sequential(nn.Linear(64, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 10))
        globals().update(Tensor=Tensor, nn=nn, net=net)

        @truestar.native
        def loss(p: net.spec, x: Tensor["B", 64], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(net(p, x), y)
        return net, loss

    @nn.layer
    class GPT(nn.Layer):
        vocab: int
        dim: int
        heads: int
        depth: int
        ctx: int

        def children(self):
            out = {"tok": nn.Embedding(self.vocab, self.dim, std=0.02), "pos": nn.Embedding(self.ctx, self.dim, std=0.02)}
            for i in range(self.depth):
                out[f"b{i}"] = nn.TransformerBlock(self.dim, self.heads)
            out["norm"] = nn.LayerNorm(self.dim)
            out["head"] = nn.Linear(self.dim, self.vocab, bias=False)
            return out

        def forward(self, p, ids, pos):
            x = self.tok(p["tok"], ids) + self.pos(p["pos"], pos)
            for i in range(self.depth):
                x = self.parts["b" + str(i)](p["b" + str(i)], x)
            return self.head(p["head"], self.norm(p["norm"], x))

    net = GPT(a.vocab, a.dim, a.heads, a.depth, a.ctx)
    globals().update(Tensor=Tensor, nn=nn, net=net)

    @truestar.native
    def loss(p: net.spec, ids: Tensor["B", "T", "i64"], pos: Tensor["B", "T", "i64"], tgt: Tensor["B", "T", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(net(p, ids, pos), tgt)
    return net, loss


def ts_layered(a):
    """The MLP as three layer functions and the loss that calls them (`shard=2, layers=...`): one
    parameter entry per layer, each layer returning a stored value (pipeline.boundary)."""
    import truestar
    from truestar import Tensor, nn, ops
    from truestar.parallel.pipeline import boundary

    if a.model != "mlp":
        raise ValueError("the layered arms are built for --model mlp (one parameter entry per layer)")
    h = a.dim
    l0, l1, l2 = nn.Linear(64, h), nn.Linear(h, h), nn.Linear(h, 10)
    globals().update(Tensor=Tensor, nn=nn, ops=ops, l0=l0, l1=l1, l2=l2, boundary=boundary, H=h,
                     LSPEC={"l0": l0.spec, "l1": l1.spec, "l2": l2.spec})

    @truestar.native
    def f0(p: l0.spec, x: Tensor["B", 64]) -> Tensor["B", H]:
        return boundary(ops.gelu(l0(p, x)))

    @truestar.native
    def f1(p: l1.spec, h: Tensor["B", H]) -> Tensor["B", H]:
        return boundary(ops.gelu(l1(p, h)))

    @truestar.native
    def f2(p: l2.spec, h: Tensor["B", H], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(l2(p, h), y)

    globals().update(f0=f0, f1=f1, f2=f2)

    @truestar.native
    def lloss(p: LSPEC, x: Tensor["B", 64], y: Tensor["B", "i64"]) -> Tensor[()]:
        return f2(p["l2"], f1(p["l1"], f0(p["l0"], x)), y)

    def init(seed=0):
        return {"l0": l0.init(seed=seed), "l1": l1.init(seed=seed + 1), "l2": l2.init(seed=seed + 2)}
    return init, lloss, [("l0", f0), ("l1", f1), ("l2", f2)]


def torch_model(a):
    import torch
    import torch.nn.functional as F

    if a.model == "mlp":
        h = a.dim
        m = torch.nn.Sequential(torch.nn.Linear(64, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(),
                                torch.nn.Linear(h, 10))
        m.blocks = [m[0], m[2], m[4]]
        return m

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            d = a.dim
            self.n1, self.n2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
            self.q, self.k, self.v, self.o = (torch.nn.Linear(d, d) for _ in range(4))
            self.fc1, self.fc2 = torch.nn.Linear(d, 4 * d), torch.nn.Linear(4 * d, d)

        def forward(self, x):
            b, t, d = x.shape
            h = self.n1(x)
            q, k, v = (f(h).view(b, t, a.heads, d // a.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
            x = x + self.o(y)
            return x + self.fc2(F.gelu(self.fc1(self.n2(x))))

    class GPT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tok, self.pos = torch.nn.Embedding(a.vocab, a.dim), torch.nn.Embedding(a.ctx, a.dim)
            self.blocks = torch.nn.ModuleList(Block() for _ in range(a.depth))
            self.norm = torch.nn.LayerNorm(a.dim)
            self.head = torch.nn.Linear(a.dim, a.vocab, bias=False)

        def forward(self, ids, pos):
            x = self.tok(ids) + self.pos(pos)
            for b in self.blocks:
                x = b(x)
            return self.head(self.norm(x))

    return GPT()


def batches(a, n, seed=5):
    import torch

    g = torch.Generator().manual_seed(seed)
    if a.model == "mlp":
        return [(torch.randn(a.batch, 64, generator=g), torch.randint(0, 10, (a.batch,), generator=g)) for _ in range(n)]
    out = []
    for _ in range(n):
        ids = torch.randint(0, a.vocab, (a.batch, a.ctx + 1), generator=g)
        out.append((ids[:, :-1].contiguous(), ids[:, 1:].contiguous()))
    return out


# ----------------------------------------------------------------------------- arms


def _leaves(t):
    return [x for k in sorted(t) for x in _leaves(t[k])] if isinstance(t, dict) else [t]


def _to(tree, dev):
    return {k: _to(v, dev) for k, v in tree.items()} if isinstance(tree, dict) else tree.to(dev)


class TsArm:
    def __init__(self, a, dev, comm, order_comm, overlap, accumulate=1, whole=False, shard=0, layered=False,
                 canonical=False):
        import truestar
        from truestar import optim

        self.a, self.dev = a, dev
        if layered:     # the same MLP written as three layers (ts_shard2_layers and its baselines)
            self._init, loss, layers = ts_layered(a)
        else:
            net, loss = ts_model(a)
            self._init, layers = net.init, None
        import inspect

        kw = {} if whole else dict(data_parallel=order_comm)
        if not whole and 'overlap' in inspect.signature(truestar.train_step).parameters:
            # older trees have no overlap switch (the before run), or no 'auto' (their default was True)
            auto_ok = inspect.signature(truestar.train_step).parameters['overlap'].default == "auto"
            kw['overlap'] = overlap if (overlap != "auto" or auto_ok) else True
        if accumulate > 1:
            kw["accumulate"] = accumulate
        if shard:       # sharded gradients: every replica keeps only its tensors' summed gradients
            kw.update(shard=shard, shard_gradients=True)
            if shard == 2 and layered:
                kw["layers"] = layers
        if shard or layered or canonical:     # the norm a sharded step computes, so every sharded arm has the same program
            kw["canonical_norm"] = True
        ex = "cuda" if dev.type == "cuda" else "cpu"
        self.step = truestar.train_step(loss, optim.AdamW(lr=3e-4, weight_decay=0.01), clip=1.0, executor=ex, **kw)
        self.reset()

    def reset(self):
        ts = self.step.init(_to(self._init(seed=0), self.dev))
        ts.opt = {k: _to(v, self.dev) for k, v in ts.opt.items()}
        self.ts = ts

    def __call__(self, b):
        import torch

        if self.a.model == "mlp":
            self.ts, r = self.step(self.ts, b[0], b[1])
        else:
            # positions per row, so that micro batches split them with the rows
            pos = torch.arange(b[0].shape[1], device=self.dev).expand(b[0].shape[0], -1).contiguous()
            self.ts, r = self.step(self.ts, b[0], pos, b[1])
        return r.loss

    def params(self):
        import torch

        sharded = getattr(self.step, "shard", 0) == 2 or hasattr(self.step, "layers")
        ts = self.step.gather_state(self.ts) if sharded else self.ts      # a collective: every rank calls params()
        return torch.cat([p.detach().reshape(-1) for p in _leaves(ts.params)])


class TorchArm:
    def __init__(self, a, dev, kind):
        import torch

        self.a, self.dev = a, dev
        torch.manual_seed(0)
        m = torch_model(a).to(dev)
        if kind == "ddp":
            from torch.nn.parallel import DistributedDataParallel as DDP

            m = DDP(m, device_ids=[dev.index] if dev.type == "cuda" else None, gradient_as_bucket_view=True)
        elif kind == "fsdp2":
            from torch.distributed.fsdp import fully_shard

            for blk in m.blocks:
                fully_shard(blk)
            fully_shard(m)
        self.m = m
        self.opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01, foreach=True)

    def __call__(self, b):
        import torch
        import torch.nn.functional as F

        if self.a.model == "mlp":
            out = self.m(b[0])
            loss = F.cross_entropy(out, b[1])
        else:
            pos = torch.arange(b[0].shape[1], device=self.dev)
            out = self.m(b[0], pos)
            loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), b[1].reshape(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
        self.opt.step()
        return float(loss)


# ----------------------------------------------------------------------------- one rank


def _sync(dev):
    import torch

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _agree_max(world):
    """max over ranks of an int, by a collective every rank calls (identity at world 1)."""
    def agree(n):
        if world == 1:
            return n
        import torch.distributed as dist

        got = [None] * world
        dist.all_gather_object(got, int(n))
        return max(got)
    return agree


def time_arm(arm, data, dev, reps, warm_s=0.5, agree=lambda n: n, clock=time.perf_counter):
    """Two warm steps, then as many more as the slowest rank needs to fill warm_s (agreed, so every
    rank runs the same number of steps and their collectives match), then `reps` timed steps."""
    t0 = clock()
    for i in range(2):
        arm(data[i % len(data)])
    _sync(dev)
    per = max((clock() - t0) / 2, 1e-9)
    extra = agree(max(0, math.ceil((warm_s - 2 * per) / per)))
    for i in range(2, 2 + extra):
        arm(data[i % len(data)])
    _sync(dev)
    ts = []
    for k in range(reps):
        _sync(dev)
        t = time.perf_counter()
        arm(data[k % len(data)])
        _sync(dev)
        ts.append(time.perf_counter() - t)
    return ts


def _progress(out_path, rank, what):
    """Last phase each rank reached, next to the output file: a run that hangs says where."""
    try:
        with open(f"{out_path}.rank{rank}", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {what}\n")
    except OSError:
        pass


# the arms whose parameters after --check-steps steps are compared with one GPU (accumulate = W)
BITWISE_ARMS = ("ts", "ts_shard1", "ts_shard2")


def rank_main(rank, world, init, a, out_path):
    _progress(out_path, rank, "start")
    _det()
    import torch
    import torch.distributed as dist

    from truestar.parallel.devices import DeviceComm, join, leave

    if a.device == "cpu":
        dev = torch.device("cpu")
        torch.set_num_threads(a.threads)
    else:
        # multi host: the GPU index on this rank's own machine (scripts/multinode_ranks.py)
        local = rank if getattr(a, "local", -1) < 0 else a.local
        dev = torch.device(f"cuda:{local if a.device == 'cuda' else 0}")
    backend = "nccl" if (a.device == "cuda" and world > 1) else ("gloo" if world > 1 else "auto")
    # a first call's float64 checks can take one rank much longer than the other (one check on the GPU,
    # the same on the CPU): the collectives wait for the slower rank, so their timeout is the job's
    info = join(rank, world, init, device=str(dev), backend=backend, timeout=a.collective_timeout)
    agree = _agree_max(world)
    cuda = dev.type == "cuda"
    g = tuple(range(world))
    import datetime
    groups = {g: dist.new_group(list(g), timeout=datetime.timedelta(seconds=a.collective_timeout))
              if world > 1 else None}
    comm = DeviceComm(rank, world, str(dev), info.backend, groups, order="fixed")
    try:        # trees before 2026-11-29 have no pair_native: their fixed order is the scatter path
        scomm = DeviceComm(rank, world, str(dev), info.backend, groups, order="fixed", pair_native=False)
    except TypeError:
        scomm = comm
    ncomm = DeviceComm(rank, world, str(dev), info.backend, groups, order="native")
    full = batches(a, 4)
    shard = [tuple(x.chunk(world)[rank].to(dev) for x in b) for b in full]
    wholeb = [tuple(x.to(dev) for x in b) for b in full]
    arms = a.arms.split(",") if a.arms else (["ts_single", "torch_single"] if world == 1 else
                                              ["ts", "ts_nooverlap", "ts_overlap", "ts_scatter", "ts_native",
                                               "ddp", "fsdp2"])
    res = {}

    def build(name):
        if name == "ts_single":
            return TsArm(a, dev, None, None, True, whole=True), wholeb
        if name == "torch_single":
            return TorchArm(a, dev, "single"), wholeb
        if name == "ts":
            return TsArm(a, dev, comm, comm, "auto"), shard
        if name == "ts_nooverlap":
            return TsArm(a, dev, comm, comm, False), shard
        if name == "ts_overlap":
            return TsArm(a, dev, comm, comm, True), shard
        if name == "ts_scatter":
            return TsArm(a, dev, scomm, scomm, "auto"), shard
        if name == "ts_native":
            return TsArm(a, dev, comm, ncomm, "auto"), shard
        # sharded state (docs/history/TRAINING_LOG.md, Sharded state): optimizer state (shard1), parameters between
        # steps gathered for the whole step (shard2), or one layer at a time (shard2_layers, mlp only;
        # ts_layers is the replicated step of the same layered model)
        if name == "ts_shard1":
            return TsArm(a, dev, comm, comm, True, shard=1), shard
        if name == "ts_shard2":
            return TsArm(a, dev, comm, comm, True, shard=2), shard
        if name == "ts_layers":
            return TsArm(a, dev, comm, comm, True, layered=True), shard
        if name == "ts_shard2_layers":
            return TsArm(a, dev, comm, comm, True, shard=2, layered=True), shard
        return TorchArm(a, dev, name), shard

    for name in arms:
        res[name] = {"times": [], "error": None}
    for rnd, order in enumerate([arms, list(reversed(arms))][:a.rounds]):
        for name in order:
            r = res[name]
            _progress(out_path, rank, f"round {rnd} arm {name}")
            if r["error"]:
                continue
            try:
                if cuda:
                    torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated(dev) if cuda else 0
                t0 = time.perf_counter()
                arm, data = build(name)
                if cuda:
                    torch.cuda.reset_peak_memory_stats(dev)
                arm(data[0])                    # first call: compile and the float64 check
                _sync(dev)
                if rnd == 0:
                    r["first_call_s"] = time.perf_counter() - t0
                if cuda:
                    # the first call's peak (its float64 checks) and the steady peak of the timed steps apart
                    r["first_peak_mb"] = max(r.get("first_peak_mb", 0),
                                             (torch.cuda.max_memory_allocated(dev) - base) / 2**20)
                    torch.cuda.reset_peak_memory_stats(dev)
                tt = time_arm(arm, data, dev, a.reps, agree=agree)
                r["times"] += tt
                if cuda:
                    r["steady_peak_mb"] = max(r.get("steady_peak_mb", 0),
                                              (torch.cuda.max_memory_allocated(dev) - base) / 2**20)
                    r["peak_mb"] = max(r["first_peak_mb"], r["steady_peak_mb"])
                sums = getattr(getattr(arm, "step", None), "_sums", None)
                if hasattr(sums, "start_points") and getattr(sums, "arrival", None):
                    # when each gradient bucket could start, as a fraction of the pieces in (last step)
                    r["buckets"] = len(sums.buckets)
                    r["bucket_start_points"] = [round(x, 3) for x in sums.start_points()]
                if name in BITWISE_ARMS and rnd == a.rounds - 1 and world > 1 and a.check_steps:
                    arm.reset()
                    for b in shard[:a.check_steps]:
                        arm(b)
                    r["final"] = arm.params().cpu()
                del arm
            except Exception as exc:  # noqa: BLE001 - reported, the other arms go on
                import traceback

                r["error"] = f"{type(exc).__name__}: {exc}"[:600] + "\n" + traceback.format_exc()[-1500:]
            if world > 1:
                # a failure on one rank skips the arm on every rank (else the next round's collectives
                # would not match); the failing rank's message is kept, the others say why they stopped
                if agree(1 if r["error"] else 0) and not r["error"]:
                    r["error"] = "stopped: the arm failed on another rank"
                dist.barrier()
    summary = {}
    for name, r in res.items():
        med = statistics.median(r["times"]) if r["times"] else float("nan")
        mine = [med, r.get("peak_mb", float("nan")), r["error"], r.get("first_peak_mb", float("nan")),
                r.get("steady_peak_mb", float("nan"))]
        meds = comm.gather_objects(mine, dst=0) if world > 1 else [mine]
        if rank == 0:
            q = sorted(r["times"])
            summary[name] = {"ms": 1e3 * max(m[0] for m in meds),
                             "p10_ms": 1e3 * q[len(q) // 10] if q else None, "p90_ms": 1e3 * q[(9 * len(q)) // 10] if q else None,
                             "n": len(q), "peak_mb_per_gpu": max(m[1] for m in meds),
                             "first_call_peak_mb_per_gpu": max(m[3] for m in meds),
                             "steady_peak_mb_per_gpu": max(m[4] for m in meds),
                             "first_call_s": r.get("first_call_s"), "errors": [m[2] for m in meds if m[2]],
                             "buckets": r.get("buckets"), "bucket_start_points": r.get("bucket_start_points")}
    if world > 1 and a.check_steps and any(n in res for n in BITWISE_ARMS):
        if rank == 0:
            refs = {}
            for name in BITWISE_ARMS:
                if "final" not in res.get(name, {}):
                    continue
                # ts: the replicated step's own norm; the sharded arms compute the canonical norm, so their
                # one GPU reference does too (the same program at every W)
                canon = name != "ts"
                key = "" if name == "ts" else f"_{name}"
                try:
                    if canon not in refs:
                        ref = TsArm(a, dev, None, None, True, accumulate=world, whole=True, canonical=canon)
                        for b in wholeb[:a.check_steps]:
                            ref(b)
                        refs[canon] = ref.params().cpu()
                        del ref
                    p_ref, p_dp = refs[canon], res[name]["final"]
                    summary["bitwise_vs_one_gpu_accumulate" + key] = bool(torch.equal(p_ref, p_dp))
                    summary["max_abs_diff" + key] = float((p_ref - p_dp).abs().max())
                    import hashlib
                    summary["params_sha256" + key] = hashlib.sha256(p_dp.numpy().tobytes()).hexdigest()
                except Exception as exc:  # noqa: BLE001
                    summary["bitwise_error" + key] = f"{type(exc).__name__}: {exc}"[:600]
        dist.barrier()
    if rank == 0:
        tokens = a.batch * (a.ctx if a.model == "gpt" else 1)
        for v in summary.values():
            if isinstance(v, dict) and v["ms"] == v["ms"]:
                v["tokens_per_s"] = tokens / (v["ms"] / 1e3)
        summary["device"] = torch.cuda.get_device_name(dev) if cuda else f"cpu ({a.threads} threads per rank)"
        summary["mode"] = a.device
        summary["world"] = world
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, default=str)
    leave()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=("mlp", "gpt"))
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--vocab", type=int, default=50304)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--worlds", default="1,2")
    ap.add_argument("--arms", default="")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--check-steps", type=int, default=3)
    ap.add_argument("--out", default="native_dp_bench.json")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu", "shared"))
    ap.add_argument("--threads", type=int, default=2, help="torch threads per rank with --device cpu")
    ap.add_argument("--join-timeout", type=float, default=3000, help="seconds before hung ranks are killed")
    ap.add_argument("--collective-timeout", type=float, default=1200,
                    help="seconds a collective waits for the other ranks (a first call's checks can take long)")
    ap.add_argument("--rounds", type=int, default=2, choices=(1, 2), help="1: one round of every arm (no ABBA)")
    ap.add_argument("--hosts", default="", help="multi host: the machines' addresses, the first one runs this "
                    "parent and rank 0 (scripts/multinode_ranks.py: node major)")
    ap.add_argument("--gpus-per-node", default="", help="multi host: GPUs per machine, one count or one per host (4,1,1,1,1); empty: this machine's count on every host")
    ap.add_argument("--port", type=int, default=29660, help="multi host: rendezvous port base (plus W)")
    ap.add_argument("--remote-shell", default=None, help="multi host: the command prefix that runs a line on {host}")
    ap.add_argument("--rank-main", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--init", default="", help=argparse.SUPPRESS)
    ap.add_argument("--part", default="", help=argparse.SUPPRESS)
    ap.add_argument("--local", type=int, default=-1, help=argparse.SUPPRESS)
    raw = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(raw)
    if a.rank_main >= 0:        # one rank of a multi host job, started by the parent below
        return rank_main(a.rank_main, a.world, a.init, a, a.part)
    import torch
    import torch.multiprocessing as mp

    from truestar.parallel.comm import file_init_method

    import multinode_ranks as MN

    hosts = MN.parse_hosts(a.hosts)
    shell = a.remote_shell or MN.REMOTE_SHELL
    gpn = a.gpus_per_node or torch.cuda.device_count()
    capacity = MN.capacity(hosts, gpn) if hosts else torch.cuda.device_count()
    allres = {"args": vars(a), "torch": torch.__version__}
    if hosts:
        allres["hosts"] = {"count": len(hosts), "gpus_per_node": gpn,
                           "placement": "node major: the first host's GPUs, then the next host's (a job that fits the first host stays there)"}
    for w in [int(x) for x in a.worlds.split(",")]:
        if a.device == "cuda" and w > capacity:
            allres[f"w{w}"] = {"skipped": f"{capacity} GPUs"}
            continue
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, "out.json")
            t0 = time.time()
            if hosts:
                env = dict(os.environ)
                env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(x) for x in
                                                    env.get("PYTHONPATH", "src").split(os.pathsep) if x)
                init = MN.init_url(hosts, a.port + w)
                base = [sys.executable, os.path.abspath(__file__)] + raw + ["--world", str(w), "--init", init,
                                                                           "--part", part]
                nodes = MN.nodes_used(w, hosts, gpn)
                remote = [MN.remote_gpu_state(h, shell) for h in hosts[1:nodes]]
                ps = MN.start_ranks(w, lambda r, local: base + ["--rank-main", str(r), "--local", str(local)],
                                    hosts=hosts, gpus_per_node=gpn, env=env, cwd=os.getcwd(), shell=shell)
                while time.time() - t0 < a.join_timeout and any(p.poll() is None for p in ps):
                    time.sleep(1.0)
                for p in ps:
                    if p.poll() is None:    # a hung rank: report it instead of waiting forever
                        p.kill()
                ps_codes = [p.wait() for p in ps]
            else:
                nodes, remote = 1, []
                ps = [mp.get_context("spawn").Process(target=rank_main, args=(r, w, file_init_method(os.path.join(d, "init")), a, part))
                      for r in range(w)]
                for p in ps:
                    p.start()
                for p in ps:
                    p.join(max(1.0, a.join_timeout - (time.time() - t0)))
                for p in ps:
                    if p.is_alive():            # a hung rank: report it instead of waiting forever
                        p.kill()
                ps_codes = [p.exitcode for p in ps]
            if os.path.exists(part):
                allres[f"w{w}"] = json.load(open(part))
            else:
                last = {}
                for r in range(w):
                    try:
                        last[r] = open(f"{part}.rank{r}", encoding="utf-8").read().strip().splitlines()[-1]
                    except (OSError, IndexError):
                        last[r] = None
                allres[f"w{w}"] = {"error": ps_codes, "last_phase": last}
            allres[f"w{w}"]["wall_s"] = time.time() - t0
            allres[f"w{w}"]["nodes"] = nodes
            if remote:
                allres[f"w{w}"]["remote_preflight"] = remote
        print(json.dumps({f"w{w}": allres[f"w{w}"]}, indent=1, default=str), flush=True)
    one = allres.get("w1", {})
    for k, v in allres.items():
        if k.startswith("w") and k != "w1" and isinstance(v, dict):
            for arm in ("ts", "ts_nooverlap", "ts_overlap", "ts_scatter", "ts_native", "ts_shard1", "ts_shard2"):
                if arm in v and "ts_single" in one:
                    v[arm]["speedup_vs_ts_single"] = one["ts_single"]["ms"] / v[arm]["ms"]
            for arm in ("ddp", "fsdp2"):
                if arm in v and "torch_single" in one:
                    v[arm]["speedup_vs_torch_single"] = one["torch_single"]["ms"] / v[arm]["ms"]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(allres, f, indent=1, default=str)
    print("FINAL " + json.dumps(allres, default=str))
    return allres


if __name__ == "__main__":
    main()
