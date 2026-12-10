"""Data parallel scaling on the GPUs of one box: Truestar's ExactDataParallel against PyTorch DDP and FSDP.

    PYTHONPATH=src python scripts/bench_run.py --result out.json -- scripts/bench_dist_scaling.py --json out.json
    PYTHONPATH=src python scripts/bench_dist_scaling.py --worlds 4 --profile --json prof.json   # a study

Workload: a GPT style decoder LM written here with torch.nn (token and learned position embeddings,
pre norm blocks of LayerNorm, causal self attention through F.scaled_dot_product_attention, a 4x MLP
with tanh GELU, Dropout(0.1) after the attention and the MLP, final LayerNorm, the head tied to the
token embedding). Default: d 512, 8 layers, 8 heads, vocabulary 16384, 33.7M parameters, float32 with
TF32 off on every side, sequence 256 and a GLOBAL batch of 32 sequences per optimizer step (8192
tokens) at every world size. AdamW (lr 3e-4, betas 0.9 and 0.95, weight decay 0.1, fused=True on
every side). The data: 8 fixed random token batches, step k reads batch k mod 8; every side starts
from the same initial weights.

Sides at each world size W (one process per GPU, NCCL, a file store):
  ddp                  torch DistributedDataParallel (default gradient buckets), each rank one forward
                       and backward of its global/W rows
  fsdp                 torch FSDP2 (torch.distributed.fsdp.fully_shard per block and at the root), the
                       same per rank micro batch
  truestar_u<N>_<mode>_c<K>
                       ExactDataParallel with units = N at every W (N / W units of global/N rows per
                       rank, run one after the other) and check_every = K (the parameter and gradient
                       digests and the replica check on every K-th step; 1 is the default). Default
                       sides: u4 (one unit per rank at W = 4) and u8, native, c1 and c50; u8 bytes c1.
                       For a fixed N the parameter bits are the same at W = 1, 2 and 4 and in both
                       modes, which the run checks (``bits``). units = W (``uW``) is accepted too: its
                       grid changes with W, so its bits differ between world sizes by design
  mode native: NCCL's int64 SUM and MAX; bytes: NCCL moves bytes, Truestar adds; ovl: native with
  overlap=True (per bucket exponent MAX and int64 reduce scatter during the last unit's backward, the
  decoded float32 shards all gathered; the same bits as native).

Timing: one warm process per rank holds every side; ``--warmup`` steps per side first, then
``--rounds`` interleaved rounds (every side once per round, in an order shuffled per round, the same
on every rank), each round ``--steps`` optimizer steps between a barrier and a CUDA synchronize; a
round's sample is the slowest rank's mean step time (ms). tokens/s = global tokens per step over the
median sample. Efficiency = tokens/s(W) / (W * tokens/s(1)) per side; ``vs_ddp`` = side tokens/s over
DDP tokens/s at the same W. Inside the gate the parent process takes a preflight (benchspec.gate_case)
before it starts the W rank processes of each world size, while none of them exists yet.

``--profile``: one Truestar step at the largest W split into its phases with synchronizing timers
(forward, backward with the gradient copy to the host, the exponent and encode passes, the int64 all
reduces, decode, optimizer, replica hash), next to DDP's step and the floors an on device design would
pay (an int64 NCCL all reduce of the gradient, an on device encode). A study, not a gate row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(HERE, "..", "src"))

LR, BETAS, WD = 3e-4, (0.9, 0.95), 0.1
NBATCH = 8


# the model -------------------------------------------------------------------------------------------

def build_model(cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, d, heads, layers, p):
            super().__init__()
            self.h = heads
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.drop1, self.drop2 = nn.Dropout(p), nn.Dropout(p)
            for m in (self.proj, self.out):
                nn.init.normal_(m.weight, 0.0, 0.02 / math.sqrt(2 * layers))

        def forward(self, x):
            B, T, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).split(D, dim=2)
            q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.drop1(self.proj(a.transpose(1, 2).reshape(B, T, D)))
            return x + self.drop2(self.out(F.gelu(self.fc(self.ln2(x)), approximate="tanh")))

    class GPT(nn.Module):
        def __init__(self, d, layers, heads, vocab, seq, p):
            super().__init__()
            self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(seq, d)
            self.blocks = nn.ModuleList(Block(d, heads, layers, p) for _ in range(layers))
            self.ln = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab, bias=False)
            self.head.weight = self.wte.weight
            for m in self.modules():
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)
            nn.init.normal_(self.wte.weight, 0.0, 0.02)
            nn.init.normal_(self.wpe.weight, 0.0, 0.02)

        def forward(self, idx):
            T = idx.shape[1]
            x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
            for b in self.blocks:
                x = b(x)
            return self.head(self.ln(x))

    return GPT(cfg["d"], cfg["layers"], cfg["heads"], cfg["vocab"], cfg["seq"], cfg["dropout"])


def lm_loss(model, batch):
    import torch.nn.functional as F
    x, y = batch
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def batches(cfg, device):
    import torch
    g = torch.Generator().manual_seed(1234)
    out = []
    for _ in range(NBATCH):
        t = torch.randint(0, cfg["vocab"], (cfg["batch"], cfg["seq"] + 1), generator=g)
        out.append((t[:, :-1].contiguous().to(device), t[:, 1:].contiguous().to(device)))
    return out


def adamw(params):
    import torch
    try:
        return torch.optim.AdamW(params, lr=LR, betas=BETAS, weight_decay=WD, fused=True), "fused"
    except (RuntimeError, TypeError, ValueError):
        return torch.optim.AdamW(params, lr=LR, betas=BETAS, weight_decay=WD), "foreach"


# sides -----------------------------------------------------------------------------------------------

def parse_side(name):
    """('ddp', None, None, None), ('fsdp', None, None, None) or ('truestar', units, mode, check_every) from
    truestar_u<units>_<mode>[_c<check_every>]: units an int or W (the world size), check_every default 1.
    A ``_cta<N>`` suffix (``ddp_cta1``, ``truestar_u4_ovl_c50_cta1``) runs the side's communicators with
    NCCL's max_ctas = N: DDP on a process group of its own made with it, Truestar through
    ``nccl_max_ctas`` (overlap sides); ``side_ctas`` reads it. A ``_fp`` suffix (before any ``_cta``:
    ``truestar_u4_ovl_c1_fp_cta1``) checks the replicas with the device fingerprint
    (``replica_check="fingerprint"``) instead of sha256; ``side_check`` reads it. A ``_i32`` suffix
    (before any ``_fp``: ``truestar_u4_ovl_c1_i32_fp``) sums on the int32 grid (``grid="int32"``);
    ``side_grid`` reads it."""
    name = name.split("_cta")[0]
    if name.endswith("_fp"):
        name = name[:-3]
    if name.endswith("_i32"):
        name = name[:-4]
    if name in ("ddp", "fsdp"):
        return name, None, None, None
    parts = name.split("_")
    u, mode = parts[1][1:], parts[2]
    check = int(parts[3][1:]) if len(parts) > 3 else 1
    return "truestar", (u if u == "W" else int(u)), mode, check


def side_check(name):
    """ExactDataParallel's replica_check of a side: "fingerprint" with a ``_fp`` suffix, else "sha256"."""
    return "fingerprint" if name.split("_cta")[0].endswith("_fp") else "sha256"


def side_grid(name):
    """ExactDataParallel's grid of a side: "int32" with a ``_i32`` suffix, else "int64"."""
    base = name.split("_cta")[0]
    if base.endswith("_fp"):
        base = base[:-3]
    return "int32" if base.endswith("_i32") else "int64"


def side_ctas(name):
    """The N of a ``_cta<N>`` suffix, None without one."""
    return int(name.split("_cta")[1]) if "_cta" in name else None


class deterministic_kernels:
    """torch.use_deterministic_algorithms(True) for one Truestar step, the setting before restored: the
    exact trainer makes the float work independent of W, it cannot make a kernel whose bits depend on
    the SM schedule (atomics) deterministic, and with overlap=True NCCL kernels share the SMs with the
    backward. DDP and FSDP keep torch's default dispatch. CUBLAS_WORKSPACE_CONFIG (which deterministic
    cuBLAS needs) is set for the whole worker process before CUDA starts."""

    def __enter__(self):
        import torch
        self.prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)

    def __exit__(self, *exc):
        import torch
        torch.use_deterministic_algorithms(self.prev)


def mode_args(mode):
    """ExactDataParallel keywords of a side's mode: native, bytes, or ovl (native with overlap=True: the
    per bucket exponent MAX and int64 reduce scatter start during the last unit's backward)."""
    return {"mode": "native", "overlap": True} if mode == "ovl" else {"mode": mode}


def make_side(name, cfg, base, data, rank, world, dev):
    """A function that runs one optimizer step of side ``name`` (step index k picks the batch)."""
    import torch
    from torch.nn.parallel import DistributedDataParallel

    kind, units, mode, check = parse_side(name)
    ctas = side_ctas(name)
    m = build_model(cfg).to(dev)
    m.load_state_dict(base)
    per = cfg["batch"] // world
    info = {}
    if kind == "ddp":
        group = None
        if ctas is not None:
            import torch.distributed as dist
            from torch.distributed import ProcessGroupNCCL
            opts = ProcessGroupNCCL.Options()
            opts.config.max_ctas = ctas
            group = dist.new_group(list(range(world)), pg_options=opts)
            info["nccl_max_ctas"] = ctas
        ddp = DistributedDataParallel(m, device_ids=[dev.index], process_group=group)
        opt, info["optimizer"] = adamw(ddp.parameters())

        def step(k):
            x, y = data[k % NBATCH]
            loss = lm_loss(ddp, (x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return step, info
    if kind == "fsdp":
        from torch.distributed.fsdp import fully_shard
        for b in m.blocks:
            fully_shard(b)
        fully_shard(m)
        opt, info["optimizer"] = adamw(m.parameters())

        def step(k):
            x, y = data[k % NBATCH]
            loss = lm_loss(m, (x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        info["fsdp"] = "fully_shard (FSDP2)"
        return step, info
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.transport import TorchDistTransport
    u = world if units == "W" else units
    opt, info["optimizer"] = adamw(m.parameters())
    kw = mode_args(mode)
    if ctas is not None:
        kw["nccl_max_ctas"] = ctas
        info["nccl_max_ctas"] = ctas
    dp = ExactDataParallel(m, opt, lm_loss, units=u, transport=TorchDistTransport(device=str(dev)),
                           check_every=check, replica_check=side_check(name), grid=side_grid(name), **kw)
    info.update(units=u, rows_per_unit=cfg["batch"] // u, units_per_rank=u // world, mode=mode, check_every=check,
                replica_check=side_check(name), grid=side_grid(name), deterministic_algorithms=True)

    def step(k):
        with deterministic_kernels():
            dp.step(data[k % NBATCH])
    step.dp = dp
    return step, info


def bits_check(name, cfg, base, data, world, dev, steps=2):
    """A fresh ExactDataParallel from the initial weights, ``steps`` steps: the loss and parameter digests
    (check_every 1 here whatever the side's setting, so every step has its digests; the bits do not depend
    on it)."""
    import torch
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.transport import TorchDistTransport
    _, units, mode, _ = parse_side(name)
    u = world if units == "W" else units
    m = build_model(cfg).to(dev)
    m.load_state_dict(base)
    opt, _ = adamw(m.parameters())
    kw = mode_args(mode)
    if side_ctas(name) is not None:
        kw["nccl_max_ctas"] = side_ctas(name)
    dp = ExactDataParallel(m, opt, lm_loss, units=u, transport=TorchDistTransport(device=str(dev)),
                           grid=side_grid(name), **kw)   # the int32 grid has bits of its own
    out = []
    for k in range(steps):
        with deterministic_kernels():
            r = dp.step(data[k])
        out.append({"loss": float(r.loss).hex(), "params_sha256": r.params_sha256, "grads_sha256": r.grads_sha256})
    del dp, m, opt
    torch.cuda.empty_cache()
    return out


# the rank process ------------------------------------------------------------------------------------

def _timed(fn, k0, steps, dev):
    import torch
    import torch.distributed as dist
    dist.barrier()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for i in range(steps):
        fn(k0 + i)
    torch.cuda.synchronize(dev)
    dt = torch.tensor([(time.perf_counter() - t0) * 1000.0 / steps], dtype=torch.float64, device=dev)
    dist.all_reduce(dt, op=dist.ReduceOp.MAX)
    return float(dt.item())


def worker(a):
    import torch
    import torch.distributed as dist
    import benchspec as BS
    from truestar.parallel.comm import file_init_method

    rank, world, cfg = a.rank, a.world, json.loads(a.cfg)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before CUDA starts (deterministic_kernels)
    pinned = BS.pin_fp32()               # a fresh interpreter: TF32 off as in the harness's own process
    torch.set_num_threads(a.threads)    # every side, every rank: 4 ranks do not oversubscribe the cores
    dev = torch.device("cuda", rank if a.local < 0 else a.local)   # multi host: the GPU index on its machine
    torch.cuda.set_device(dev)
    import datetime
    init = a.init or file_init_method(os.path.join(a.dir, "store"))
    dist.init_process_group("nccl", init_method=init, rank=rank,
                            world_size=world, timeout=datetime.timedelta(seconds=1800), device_id=dev)
    out = {"world": world, "rank": rank, "threads": torch.get_num_threads(), "tf32_pinned_off": pinned is not None}
    try:
        torch.manual_seed(0)
        base = {k: v.clone() for k, v in build_model(cfg).state_dict().items()}
        out["params"] = sum(v.numel() for k, v in base.items() if k != "head.weight")
        data = batches(cfg, dev)
        if a.profile:
            out["profile"] = profile_rank(cfg, base, data, rank, world, dev, a.steps)
        else:
            out.update(time_sides(a, cfg, base, data, rank, world, dev))
    except Exception as exc:  # noqa: BLE001, recorded and the rank exits non zero
        import traceback
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-4000:]
        print(out["trace"], file=sys.stderr, flush=True)
    if rank == 0:
        with open(os.path.join(a.dir, "rank0.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, default=str)
    try:
        dist.barrier()
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass
    return 1 if "error" in out else 0


def time_sides(a, cfg, base, data, rank, world, dev):
    import torch
    import benchspec as BS
    sides = [s for s in a.sides.split(",") if s]
    fns, infos, raw, errors = {}, {}, {s: [] for s in sides}, {}
    for s in sides:
        try:
            fns[s], infos[s] = make_side(s, cfg, base, data, rank, world, dev)
        except Exception as exc:  # noqa: BLE001
            errors[s] = f"{type(exc).__name__}: {exc}"
    k = 0
    warm = {}
    for s in list(fns):
        t0 = time.perf_counter()
        for _ in range(a.warmup):
            fns[s](k)
            k += 1
        torch.cuda.synchronize(dev)
        warm[s] = round((time.perf_counter() - t0) * 1000.0, 1)
    prec = {}
    for r in range(a.rounds):
        order = list(fns)
        random.Random(f"round:{r}").shuffle(order)
        for s in order:
            raw[s].append(_timed(fns[s], k, a.steps, dev))
            k += a.steps
            prec[s] = BS.precision_state()
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20
    bits = {}
    for s in list(fns):
        if s.startswith("truestar"):
            del fns[s]
    fns.clear()
    torch.cuda.empty_cache()
    for s in sides:
        if s.startswith("truestar") and s not in errors:
            bits[s] = bits_check(s, cfg, base, data, world, dev)
    tok = cfg["batch"] * cfg["seq"]
    res = {}
    for s in sides:
        if s in errors:
            res[s] = {"error": errors[s]}
            continue
        med = statistics.median(raw[s])
        res[s] = {"raw": raw[s], "median_ms": round(med, 3), "tokens_per_s": round(tok / med * 1000.0, 1),
                  "min_ms": round(min(raw[s]), 3), "max_ms": round(max(raw[s]), 3),
                  "warmup_ms": warm.get(s), "info": infos.get(s), "precision_state": prec.get(s)}
    return {"sides": res, "bits": bits, "peak_mib_rank0": round(peak, 1)}


# the profile (a study) -------------------------------------------------------------------------------

def profile_rank(cfg, base, data, rank, world, dev, steps):
    import torch
    import torch.distributed as dist
    import truestar.parallel.exact_dp as ED
    import truestar.parallel.fixedpoint as FP
    from truestar.parallel.exact_dp import ExactDataParallel
    from truestar.parallel.transport import TorchDistTransport

    acc = {}

    def sync():
        torch.cuda.synchronize(dev)

    def timer(key, fn):
        def wrapped(*args, **kw):
            sync()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                sync()
                acc[key] = acc.get(key, 0.0) + (time.perf_counter() - t0) * 1000.0
        return wrapped

    rep = {}
    # DDP for reference, and the bare local forward and backward of one rank's rows
    ddp_step, _ = make_side("ddp", cfg, base, data, rank, world, dev)
    for i in range(3):
        ddp_step(i)
    rep["ddp_step_ms"] = round(_timed(ddp_step, 3, steps, dev), 2)
    del ddp_step
    m = build_model(cfg).to(dev)
    m.load_state_dict(base)
    per = cfg["batch"] // world

    def local(k, rows):
        x, y = data[k % NBATCH]
        for p in m.parameters():
            p.grad = None
        lm_loss(m, (x[:rows], y[:rows])).backward()
    for rows in sorted({per, 4}):
        for i in range(2):
            local(i, rows)
        sync()
        t0 = time.perf_counter()
        for i in range(steps):
            local(i, rows)
        sync()
        rep[f"local_fwd_bwd_{rows}rows_ms"] = round((time.perf_counter() - t0) * 1000.0 / steps, 2)
    params = [p for p in m.parameters()]
    n = sum(p.numel() for p in params)
    rep["grad_entries"] = n
    # the host copy of one unit's gradients, as _unit_grads makes it
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        [p.grad.detach().to("cpu").clone() for p in params]
    rep["d2h_grad_copy_per_unit_ms"] = round((time.perf_counter() - t0) * 1000.0 / steps, 2)
    # floors of an on device design: int64 and float32 NCCL all reduce of n entries, an on device encode
    for dt, key in ((torch.int64, "nccl_allreduce_int64_ms"), (torch.float32, "nccl_allreduce_f32_ms")):
        buf = torch.ones(n, dtype=dt, device=dev)
        dist.all_reduce(buf)
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            dist.all_reduce(buf)
        sync()
        rep[key] = round((time.perf_counter() - t0) * 1000.0 / steps, 2)
        del buf
    g = torch.cat([p.grad.reshape(-1) for p in params])
    blk = FP.DEFAULT_BLOCK
    nb = -(-n // blk)
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        pad = torch.nn.functional.pad(g, (0, nb * blk - n)).view(nb, blk).to(torch.float64)
        e = torch.frexp(pad.abs().amax(dim=1))[1].to(torch.int64)
        s = 62 - 3 - e
        q = torch.round(pad * torch.pow(2.0, s.to(torch.float64))[:, None]).to(torch.int64)
    sync()
    rep["on_device_exponent_encode_per_unit_ms"] = round((time.perf_counter() - t0) * 1000.0 / steps, 2)
    del g, pad, q, m, params
    torch.cuda.empty_cache()

    # Truestar steps, their phases timed: whichever grid functions this head has (the per tensor
    # fixedpoint functions, or the padded buffer methods), the host copies of the digests, the hashes
    cands = [(FP, "block_exponents"), (FP, "encode"), (FP, "decode"), (ED, "state_sha256"),
             (ED, "_bytes_of"), (ExactDataParallel, "_unit_grads"), (ExactDataParallel, "check_replicas")]
    grid_cls = getattr(FP, "PaddedGrid", None)
    if grid_cls is not None:
        cands += [(grid_cls, "exponents"), (grid_cls, "encode"), (grid_cls, "decode"), (grid_cls, "pack")]
    label = {"_unit_grads": "unit_fwd_bwd_and_grad_copy", "check_replicas": "replica_check_collective",
             "_bytes_of": "digest_host_copy"}
    saved = [(mod, nm, mod.__dict__[nm]) for mod, nm in cands if nm in getattr(mod, "__dict__", {})]
    saved_ar = ED.exact_all_reduce
    out = {}
    for units, mode, check in ((8, "native", 1), (8, "native", 50), (8, "bytes", 1), (4, "native", 1),
                               (4, "native", 50)):
        if units % world:
            continue
        mm = build_model(cfg).to(dev)
        mm.load_state_dict(base)
        opt, _ = adamw(mm.parameters())
        opt.step = timer("optimizer_step", opt.step)
        loss_fn = timer("forward_and_loss", lm_loss)
        dp = ExactDataParallel(mm, opt, loss_fn, units=units, transport=TorchDistTransport(device=str(dev)),
                               mode=mode, check_every=check)
        for i in range(2):
            dp.step(data[i])
        try:
            for mod, nm, fn in saved:
                key = label.get(nm) or (f"grid.{nm}" if mod is grid_cls else nm)
                setattr(mod, nm, timer(key, fn))

            def ar(t, tr, op="sum", mode="bytes", buckets=None):
                return timer(f"all_reduce_{op}", saved_ar)(t, tr, op=op, mode=mode, buckets=buckets)
            ED.exact_all_reduce = ar
            acc.clear()
            sync()
            dist.barrier()
            t0 = time.perf_counter()
            for i in range(steps):
                dp.step(data[(i + 2) % NBATCH])
            sync()
            total = (time.perf_counter() - t0) * 1000.0 / steps
        finally:
            for mod, nm, fn in saved:
                setattr(mod, nm, fn)
            ED.exact_all_reduce = saved_ar
        ph = {k2: round(v / steps, 2) for k2, v in acc.items()}
        fwd = ph.get("forward_and_loss", 0.0)
        ph["backward_and_grad_copy"] = round(ph.get("unit_fwd_bwd_and_grad_copy", 0.0) - fwd, 2)
        top = [k2 for k2 in ph if k2 not in ("forward_and_loss", "backward_and_grad_copy")]
        # the outermost timers only: forward is inside the unit timer, pack inside the unit, and the
        # digest host copy is both inside state_sha256 (parameters) and on its own (the gradient digest)
        nested = {"forward_and_loss", "grid.pack", "digest_host_copy"}
        named = sum(ph[k2] for k2 in top if k2 not in nested)
        ph["other"] = round(total - named, 2)   # slicing, p.grad copies back, the sha256 updates themselves
        ph["step_ms"] = round(total, 2)
        ph["units_per_rank"] = units // world
        ph["timed_steps"] = steps
        out[f"u{units}_{mode}_c{check}"] = ph
        del dp, mm, opt
        torch.cuda.empty_cache()
    rep["truestar"] = out
    return rep


# the parent ------------------------------------------------------------------------------------------

def run_world_size(a, world, cfg, d, profile=False, sides=None):
    import multinode_ranks as MN
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--world", str(world), "--dir", d,
           "--cfg", json.dumps(cfg), "--sides", sides or a.sides, "--rounds", str(a.rounds), "--steps", str(a.steps),
           "--warmup", str(a.warmup), "--threads", str(a.threads)] + (["--profile"] if profile else [])
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", os.path.join(HERE, "..", "src"))
    hosts = MN.parse_hosts(a.hosts)
    if hosts:
        # one rendezvous at the first host; a port per world size so a closing job's socket never collides
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(x) for x in env["PYTHONPATH"].split(os.pathsep) if x)
        cmd += ["--init", MN.init_url(hosts, a.port + world)]
        procs = MN.start_ranks(world, lambda r, local: cmd + ["--rank", str(r), "--local", str(local)],
                               hosts=hosts, gpus_per_node=a.gpus_per_node, env=env, cwd=os.getcwd(),
                               shell=a.remote_shell)
    else:
        procs = [subprocess.Popen(cmd + ["--rank", str(r)], env=env) for r in range(world)]
    t0 = time.time()
    codes = [None] * world
    while any(c is None for c in codes):
        for r, p in enumerate(procs):
            if codes[r] is None:
                codes[r] = p.poll()
        if any(c not in (None, 0) for c in codes):
            # one rank failed: give the others a while, then stop them so nothing waits forever
            deadline = time.time() + 60
            while time.time() < deadline and any(p.poll() is None for p in procs):
                time.sleep(0.5)
            for p in procs:
                if p.poll() is None:
                    p.kill()
            codes = [p.wait() for p in procs]
            break
        if time.time() - t0 > a.timeout:
            for p in procs:
                p.kill()
            codes = [p.wait() for p in procs]
            break
        time.sleep(0.5)
    import benchspec as BS
    for r, c in enumerate(codes):
        BS.check_child(c, f"rank {r} of W={world}")
    path = os.path.join(d, "rank0.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if any(c != 0 for c in codes) and "error" not in res:
        res["error"] = f"rank exit codes {codes}"
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def side_set(sides, world):
    """The sides that run at ``world``: a side with a fixed unit count runs where its units split over the
    ranks (units 4 sits W = 8 out); DDP, FSDP and units = W run at every W."""
    return [s for s in sides if not (isinstance(parse_side(s)[1], int) and parse_side(s)[1] % world)]


def summarize(rows, sides):
    tput = {s: {} for s in sides}
    for row in rows:
        for s, v in (row.get("sides") or {}).items():
            if isinstance(v, dict) and "tokens_per_s" in v:
                tput[s][row["world"]] = v["tokens_per_s"]
    table = []
    for s in sides:
        one = tput[s].get(1)
        for w, t in sorted(tput[s].items()):
            ddp = tput.get("ddp", {}).get(w)
            table.append({"side": s, "world": w, "tokens_per_s": t,
                          "efficiency": round(t / (w * one), 3) if one else None,
                          "vs_ddp": round(t / ddp, 3) if ddp else None})
    return table


def bits_summary(rows):
    out = {}
    for row in rows:
        for s, v in (row.get("bits") or {}).items():
            out.setdefault(s, {})[row["world"]] = v[-1]["params_sha256"]
    res = {}
    for s, by_w in out.items():
        res[s] = {"params_sha256_after_2_steps": {str(w): h[:16] for w, h in sorted(by_w.items())},
                  "same_bits_every_world": len(set(by_w.values())) == 1 if len(by_w) > 1 else None}
    for u in sorted({parse_side(s)[1] for s in out if parse_side(s)[1] != "W"}):
        hs = {h for s, by_w in out.items() if parse_side(s)[1] == u for h in by_w.values()}
        res[f"u{u}_every_mode_and_check_setting_agree"] = len(hs) == 1
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="result file")
    ap.add_argument("--worlds", default="1,2,4")
    ap.add_argument("--sides", default="ddp,fsdp,truestar_u4_native_c1,truestar_u4_native_c50,"
                                       "truestar_u4_ovl_c1,truestar_u4_ovl_c50,truestar_u8_native_c1,truestar_u8_native_c50,"
                                       "truestar_u8_ovl_c50,truestar_u8_bytes_c1")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3, help="optimizer steps per round")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32, help="global batch (sequences per optimizer step)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=4, help="intra op CPU threads per rank process")
    ap.add_argument("--timeout", type=float, default=7200.0, help="seconds per world size before its ranks are killed")
    ap.add_argument("--profile", action="store_true", help="the phase profile at the largest world size (a study)")
    ap.add_argument("--hosts", default="", help="multi host: the machines' addresses, the first one runs this "
                    "parent and rank 0 (scripts/multinode_ranks.py: node major)")
    ap.add_argument("--gpus-per-node", default="", help="multi host: GPUs per machine, one count or one per host (4,1,1,1,1); empty: this machine's count on every host")
    ap.add_argument("--port", type=int, default=29560, help="multi host: rendezvous port base (plus W)")
    ap.add_argument("--remote-shell", default=None, help="multi host: the command prefix that runs a line on "
                    "{host} (default: ssh in batch mode)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--local", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--init", default="", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--dir", help=argparse.SUPPRESS)
    ap.add_argument("--cfg", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    import benchspec as BS
    import torch
    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "vocab": a.vocab, "seq": a.seq, "batch": a.batch,
           "dropout": a.dropout}
    import multinode_ranks as MN
    if a.remote_shell is None:
        a.remote_shell = MN.REMOTE_SHELL
    worlds = [int(w) for w in a.worlds.split(",")]
    hosts = MN.parse_hosts(a.hosts)
    ngpu = torch.cuda.device_count()
    if not a.gpus_per_node:  # every host has as many GPUs as this one
        a.gpus_per_node = ngpu
    capacity = MN.capacity(hosts, a.gpus_per_node) if hosts else ngpu
    sides = [s for s in a.sides.split(",") if s]
    doc = {"bench": "dist_scaling", "workload": dict(cfg, model="GPT decoder LM, tied head, float32, TF32 off",
                                                     optimizer="AdamW lr 3e-4 betas (0.9, 0.95) wd 0.1",
                                                     tokens_per_step=a.batch * a.seq),
           "gpus": ngpu, "gpu": torch.cuda.get_device_name(0) if ngpu else None,
           "rounds": a.rounds, "steps_per_round": a.steps, "warmup_steps": a.warmup, "sides": sides, "rows": []}
    if hosts:
        doc["hosts"] = {"count": len(hosts), "gpus_per_node": a.gpus_per_node,
                        "placement": "node major: the first host's GPUs, then the next host's (a job that fits the first host stays there)"}
    if a.profile:
        w = max(worlds)
        with tempfile.TemporaryDirectory(prefix="ts_dist_") as d:
            res = run_world_size(a, w, cfg, d, profile=True)
        doc["profile"] = res
        print(json.dumps(res.get("profile", res), indent=1))
    else:
        for w in worlds:
            if w > capacity:
                doc["rows"].append({"world": w, "skipped": f"{capacity} GPU(s) here"})
                continue
            # a side whose unit count does not split over W (units 4 at W = 8) sits this W out; the others run
            sides_w = side_set(sides, w)
            left_out = [s for s in sides if s not in sides_w]
            if a.batch % w or not sides_w:
                doc["rows"].append({"world": w, "skipped": f"global batch {a.batch} or every unit count does not split over {w}"})
                continue
            nodes = MN.nodes_used(w, hosts, a.gpus_per_node) if hosts else 1
            pre = BS.gate_case(f"dist scaling W={w}")     # inside the gate: before this W's ranks start
            remote = [MN.remote_gpu_state(h, a.remote_shell) for h in hosts[1:nodes]]
            with tempfile.TemporaryDirectory(prefix="ts_dist_") as d:
                res = run_world_size(a, w, cfg, d, sides=",".join(sides_w))
            row = {"case": f"gpt d{a.d} L{a.layers} seq{a.seq} global batch {a.batch}", "world": w, "nodes": nodes, **res}
            if left_out:
                row["sides_left_out"] = {s: f"units do not split over W={w}" for s in left_out}
            if pre is not None:
                row["preflight"] = pre
            if remote:
                row["remote_preflight"] = remote
            # the raw samples per side, grouped for benchspec (side groups need every required side)
            row["raw"] = {s: v["raw"] for s, v in (res.get("sides") or {}).items() if isinstance(v, dict) and "raw" in v}
            for s, v in (res.get("sides") or {}).items():
                v.pop("raw", None) if isinstance(v, dict) else None
            doc["rows"].append(row)
            print(json.dumps({"world": w, **{s: (v.get("tokens_per_s") if isinstance(v, dict) else None)
                                              for s, v in (res.get("sides") or {}).items()},
                              "error": res.get("error")}), flush=True)
        doc["scaling"] = summarize(doc["rows"], sides)
        doc["bits"] = bits_summary(doc["rows"])
        for t in doc["scaling"]:
            print(f"{t['side']:22s} W={t['world']}  {t['tokens_per_s']:10.1f} tok/s  eff {t['efficiency']}  "
                  f"vs ddp {t['vs_ddp']}", flush=True)
        print(json.dumps(doc["bits"], indent=1), flush=True)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        tmp = a.json + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)
        os.replace(tmp, a.json)
    bad = [r for r in doc["rows"] if r.get("error")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
