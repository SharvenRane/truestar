"""Tensor parallel MLP forward on the GPUs of one box: Truestar's canonical tree layers against PyTorch's own tensor parallel (DTensor).

    PYTHONPATH=src python scripts/bench_run.py --result out.json -- scripts/bench_tp_tree.py --json out.json
    PYTHONPATH=src python scripts/bench_tp_tree.py --worlds 1,2,4 --tokens 16,2048 --json out.json   # outside the gate

Workload: the gated MLP of a Llama style block, down(silu(gate(x)) * up(x)), d 4096, ffn 14336, no
biases, bfloat16 weights and activations (the Llama 3 8B shapes), forward only (rollout and serving
use). The weights come from one seed on every rank; each rank keeps its pieces. Cases: ``--tokens``
rows of x (16 a decode batch, 2048 a prefill chunk) at every world size W.

Sides (one process per GPU, NCCL, a file store; every side runs at every W):
  dtensor              torch.distributed.tensor.parallel.parallelize_module on a 1 D device mesh:
                       gate and up ColwiseParallel, down RowwiseParallel (PyTorch's documented
                       Megatron style plan); the all reduce of the row output is NCCL's
  dtensor_compile      the same module under torch.compile (default mode)
  manual               the same split written by hand: two F.linear, silu, mul, F.linear, one
                       dist.all_reduce (an information side: what the plan costs without DTensor)
  truestar_tree        truestar.parallel.treedot.TreeMLP: gate and up as one interleaved column
                       GEMM with silu(gate) * up in its epilogue, down through the canonical tree
                       (8 groups, float32 exchange); NCCL only moves bytes (all gather, or all to
                       all plus all gather), Truestar's finish kernel adds
  truestar_tree_x16    the same with a bfloat16 exchange (8 groups in 4 blocks, each block root
                       rounded once to bfloat16): the bytes of a bfloat16 all reduce at W=4,
                       twice them at W=2 (a rank then holds 2 block roots, sent apart)
  truestar_tree_b<B>   bfloat16 exchange with 8 groups in B blocks, run at W <= B (b2: the bytes of a bfloat16
                       all reduce at W=2); every Truestar side keeps one tree at every W
  ..._c<N>             either with the rows in N pieces (each piece's exchange overlaps the next
                       pieces' GEMMs); without it 8 pieces from 1024 rows at tp > 1, else 1

Bits: each Truestar side's output at every W is hashed (sha256 of the bytes) on every rank; the run
records whether every rank and every W gave the same bits (``bits``). Float64 check: on rank 0 at
every W, the gated GEMM's output (the ranks' pieces gathered) against float64 silu(x gate^T) * (x up^T)
and the MLP output against float64 h down^T, each within its derived bound (treedot.check_gated,
treedot.check_linear), on the first ``--check-rows`` rows.

Timing: one warm process per rank holds every side; ``--warmup`` calls per side first, then
``--rounds`` interleaved rounds (every side once per round in an order shuffled per round, the same
on every rank), each round ``--reps`` samples, each sample ``--calls`` chained forward calls (each
call's input is the last call's output, as in a stack of blocks, so no side can overlap one call's
all reduce with the next call's GEMMs; DTensor's row output is an async collective) between a
barrier and a CUDA synchronize; a sample is the slowest rank's mean call time (ms). Ratios are the best
DTensor side's median over a Truestar side's median at the same case and W.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SIDES = ("dtensor", "dtensor_compile", "dtensor_compile_max", "manual", "truestar_tree", "truestar_tree_x16",
         "truestar_tree_b2")
# --layer row | column: one linear layer instead of the MLP, the per layer cost of each split.
#   row     y = x W^T with W [d, ffn] (the down projection's shape, K = ffn split over the ranks): each rank
#           holds x [M, ffn / W] and returns the full [M, d]; DTensor RowwiseParallel (an all reduce of
#           the partial outputs), manual F.linear plus dist.all_reduce, Truestar TreeLinear(kind="row")
#   column  y = x W^T with W [ffn, d] (gate's shape, N = ffn split): each rank holds the full x [M, d] and
#           returns its own [M, ffn / W] columns, no bytes move; DTensor ColwiseParallel, manual F.linear,
#           TreeLinear(kind="column")
# Calls are not chained there (a layer's output is not its input's shape): each sample is ``--calls``
# calls on the same input. A side name ending in _g (truestar sides only) replays the side as a CUDA
# graph (treedot.capture, collectives inside); dtensor_compile_max is torch.compile(mode="max-autotune"),
# which captures CUDA graphs itself.
LAYERS = ("mlp", "row", "column")


def full_weights(cfg, dev):
    import torch
    g = torch.Generator().manual_seed(1234)
    d, f = cfg["d"], cfg["ffn"]
    gate = (torch.randn(f, d, generator=g) / d ** 0.5).to(torch.bfloat16)
    up = (torch.randn(f, d, generator=g) / d ** 0.5).to(torch.bfloat16)
    down = (torch.randn(d, f, generator=g) / f ** 0.5).to(torch.bfloat16)
    return gate.to(dev), up.to(dev), down.to(dev)


def inputs(cfg, m, dev):
    """The full input of a case: [m, d] for the MLP and a column layer, [m, ffn] for a row layer (each
    rank then takes its own features, ``local_input``)."""
    import torch
    g = torch.Generator().manual_seed(77 + m)
    width = cfg["ffn"] if cfg.get("layer") == "row" else cfg["d"]
    return torch.randn(m, width, generator=g).to(torch.bfloat16).to(dev)


def local_input(cfg, x, rank, world):
    """This rank's input: its ffn / W features for a row layer, else the full x."""
    if cfg.get("layer") != "row":
        return x
    kl = x.shape[1] // world
    return x[:, rank * kl:(rank + 1) * kl].contiguous()


def layer_weight(cfg, w):
    """The one weight of a per layer case: down [d, ffn] for a row layer, gate [ffn, d] for a column one."""
    gate, _, down = w
    return down if cfg["layer"] == "row" else gate


def _waited(y):
    """DTensor's row output can be an async collective tensor: wait for it inside the call."""
    w = getattr(y, "trigger_wait", None)
    return w() if callable(w) else y


def make_layer_side(name, cfg, w, rank, world, dev):
    """One side of a per layer case (``--layer row`` or ``column``)."""
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    W = layer_weight(cfg, w)
    row = cfg["layer"] == "row"
    if name.startswith("dtensor"):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

        class One(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(W.shape[1], W.shape[0], bias=False, dtype=W.dtype, device=W.device)
                with torch.no_grad():
                    self.lin.weight.copy_(W)

            def forward(self, x):
                return self.lin(x)

        mesh = init_device_mesh("cuda", (world,))
        mod = parallelize_module(One(), mesh, {"lin": RowwiseParallel() if row else ColwiseParallel()})
        mod.eval()
        if name == "dtensor_compile":
            mod = torch.compile(mod)
        elif name == "dtensor_compile_max":
            mod = torch.compile(mod, mode="max-autotune")

        def fn(x):
            with torch.no_grad():
                return _waited(mod(x))
        return fn, {"torch": torch.__version__, "plan": "RowwiseParallel" if row else "ColwiseParallel"}
    if name == "manual":
        if row:
            kl = W.shape[1] // world
            wl = W[:, rank * kl:(rank + 1) * kl].contiguous()
        else:
            nl = W.shape[0] // world
            wl = W[rank * nl:(rank + 1) * nl].contiguous()

        def fn(x):
            y = F.linear(x, wl)
            if row and world > 1:
                dist.all_reduce(y)
            return y
        return fn, {}
    if name.startswith("truestar_tree"):
        from truestar.parallel import treedot as TD
        canon = tree_canon(name)
        mover = TD.NcclMover() if (world > 1 and row) else None
        layer = TD.TreeLinear(W, None, kind=cfg["layer"], tp=world, rank=rank, mover=mover, canon=canon)

        def fn(x):
            return layer(x)
        fn.layer = layer
        return fn, {"canon": {"groups": canon.groups, "blocks": canon.blocks, "exchange": str(canon.exchange)}}
    raise ValueError(name)


def tree_canon(name):
    """The canonical tree a truestar_tree side names: _x16 Canon(8, 4, bf16), _b<B> Canon(8, B, bf16),
    else Canon(8, 8) with a float32 exchange."""
    import torch
    from truestar.parallel import treedot as TD
    tags = name.split("_")[2:]
    blocks = next((int(t[1:]) for t in tags if t.startswith("b") and t[1:].isdigit()), None)
    if blocks:
        return TD.Canon(8, blocks, torch.bfloat16)
    return TD.Canon(8, 4, torch.bfloat16) if "x16" in tags else TD.Canon(8, 8)


def graphed(name, fn, x):
    """A truestar side named ..._g replays as a CUDA graph recorded on this case's input shape."""
    if not (name.startswith("truestar_tree") and "g" in name.split("_")[2:]):
        return fn
    from truestar.parallel import treedot as TD
    run = TD.capture(fn, x)
    for attr in ("mlp", "layer"):
        if hasattr(fn, attr):
            setattr(run, attr, getattr(fn, attr))
    return run


def torch_mlp(gate, up, down):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(gate.shape[1], gate.shape[0], bias=False, dtype=gate.dtype, device=gate.device)
            self.up = nn.Linear(gate.shape[1], gate.shape[0], bias=False, dtype=gate.dtype, device=gate.device)
            self.down = nn.Linear(down.shape[1], down.shape[0], bias=False, dtype=gate.dtype, device=gate.device)
            with torch.no_grad():
                self.gate.weight.copy_(gate)
                self.up.weight.copy_(up)
                self.down.weight.copy_(down)

        def forward(self, x):
            return self.down(F.silu(self.gate(x)) * self.up(x))

    return MLP()


def make_side(name, cfg, w, rank, world, dev):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    if cfg.get("layer", "mlp") != "mlp":
        return make_layer_side(name, cfg, w, rank, world, dev)
    gate, up, down = w
    if name in ("dtensor", "dtensor_compile", "dtensor_compile_max"):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
        mesh = init_device_mesh("cuda", (world,))
        mod = parallelize_module(torch_mlp(gate, up, down), mesh,
                                 {"gate": ColwiseParallel(), "up": ColwiseParallel(), "down": RowwiseParallel()})
        mod.eval()
        if name == "dtensor_compile":
            mod = torch.compile(mod)
        elif name == "dtensor_compile_max":
            mod = torch.compile(mod, mode="max-autotune")

        def fn(x):
            with torch.no_grad():
                return mod(x)
        return fn, {"torch": torch.__version__}
    if name == "manual":
        fl = cfg["ffn"] // world
        g_, u_ = gate[rank * fl:(rank + 1) * fl].contiguous(), up[rank * fl:(rank + 1) * fl].contiguous()
        d_ = down[:, rank * fl:(rank + 1) * fl].contiguous()

        def fn(x):
            y = F.linear(F.silu(F.linear(x, g_)) * F.linear(x, u_), d_)
            if world > 1:
                dist.all_reduce(y)
            return y
        return fn, {}
    if name.startswith("truestar_tree"):
        from truestar.parallel import treedot as TD
        tags = name.split("_")[2:]
        canon_down = tree_canon(name)
        chunks = next((int(t[1:]) for t in tags if t.startswith("c") and t[1:].isdigit()), None)
        mover = TD.NcclMover() if world > 1 else None
        mlp = TD.TreeMLP(gate, up, down, tp=world, rank=rank, mover=mover, canon_down=canon_down)
        info = {"canon_down": {"groups": canon_down.groups, "blocks": canon_down.blocks,
                               "exchange": str(canon_down.exchange)}, "chunks": chunks}

        def fn(x):
            return mlp(x, chunks=chunks)
        fn.mlp = mlp
        return fn, info
    raise ValueError(name)


def _splits(side: str, world: int) -> bool:
    """A b<B> tree splits over at most B ranks (TS1102 beyond); such a side is not run at a larger W,
    and the bits it records stay those of the W it runs at."""
    tags = side.split("_")[2:] if side.startswith("truestar_tree") else []
    b = next((int(t[1:]) for t in tags if t.startswith("b") and t[1:].isdigit()), None)
    return b is None or world <= b


def _timed(fn, x, calls, dev, chain=True):
    import torch
    import torch.distributed as dist
    dist.barrier()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    y = x
    for _ in range(calls):
        y = fn(y if chain else x)   # chained: each call consumes the last output, as in a stack of blocks
    torch.cuda.synchronize(dev)
    dt = torch.tensor([(time.perf_counter() - t0) * 1000.0 / calls], dtype=torch.float64, device=dev)
    dist.all_reduce(dt, op=dist.ReduceOp.MAX)
    return float(dt.item())


def check_side(fn, cfg, w, x, rank, world, dev, rows, xfull=None):
    """Bits digest on every rank and the float64 check on rank 0 (the first ``rows`` rows). A per layer
    case passes this rank's input as x and the full input as xfull; a column layer's pieces are
    gathered first, so every W hashes the full output."""
    import torch
    import torch.distributed as dist
    from truestar.parallel import treedot as TD
    y = fn(x)
    torch.cuda.synchronize(dev)
    digs = [None] * world
    if cfg.get("layer", "mlp") == "column":
        ys = [torch.empty_like(y) for _ in range(world)]
        dist.all_gather(ys, y.contiguous())
        y = torch.cat(ys, 1)           # the full output: the same bits at every W
    dist.all_gather_object(digs, TD.digest(y))
    if cfg.get("layer", "mlp") != "mlp":
        out = {"digest": digs[0], "ranks_agree": len(set(digs)) == 1}
        if rank == 0:
            r = min(rows, x.shape[0])
            canon = fn.layer.canon
            out["check_down"] = TD.check_linear(xfull[:r], layer_weight(cfg, w), None, y[:r], canon)
            out["check_gated"] = {"worst_ratio": 0.0, "pass": True, "note": "per layer case: no gated GEMM"}
            out["check_rows"] = r
            out["float64_pass"] = out["check_down"]["pass"]
        return out
    mlp = fn.mlp
    h = TD.gemm(x, mlp.gu, mlp.canon_in, gated=True)
    hs = [torch.empty_like(h) for _ in range(world)]
    dist.all_gather(hs, h.contiguous())
    out = {"digest": digs[0], "ranks_agree": len(set(digs)) == 1}
    if rank == 0:
        gate, up, down = w
        r = min(rows, x.shape[0])
        hfull = torch.cat(hs, 1)[:r]
        out["check_gated"] = TD.check_gated(x[:r], gate, up, hfull, mlp.canon_in)
        out["check_down"] = TD.check_linear(hfull, down, None, y[:r], mlp.canon_down)
        out["check_rows"] = r
        out["float64_pass"] = out["check_gated"]["pass"] and out["check_down"]["pass"]
    return out


def worker(a):
    import torch
    import torch.distributed as dist
    import benchspec as BS
    from truestar.parallel.comm import file_init_method

    rank, world, cfg = a.rank, a.world, json.loads(a.cfg)
    BS.pin_fp32()
    torch.set_num_threads(a.threads)
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    import datetime
    dist.init_process_group("nccl", init_method=file_init_method(os.path.join(a.dir, "store")), rank=rank,
                            world_size=world, timeout=datetime.timedelta(seconds=1800), device_id=dev)
    out = {"world": world, "rank": rank, "cases": {}}
    try:
        w = full_weights(cfg, dev)
        sides = [s for s in a.sides.split(",") if s and _splits(s, world)]
        fns, infos, errors = {}, {}, {}
        for s in sides:
            try:
                fns[s], infos[s] = make_side(s, cfg, w, rank, world, dev)
            except Exception as exc:  # noqa: BLE001
                errors[s] = f"{type(exc).__name__}: {exc}"
        for m in [int(t) for t in a.tokens.split(",")]:
            xfull = inputs(cfg, m, dev)
            x = local_input(cfg, xfull, rank, world)
            chain = cfg.get("layer", "mlp") == "mlp"
            raw = {s: [] for s in fns}
            warm, errs, cfns = {}, dict(errors), {}
            for s in list(fns):
                try:
                    t0 = time.perf_counter()
                    cfns[s] = graphed(s, fns[s], x)
                    for _ in range(a.warmup):
                        cfns[s](x)
                    torch.cuda.synchronize(dev)
                    warm[s] = round((time.perf_counter() - t0) * 1000.0, 1)
                except Exception as exc:  # noqa: BLE001
                    errs[s] = f"{type(exc).__name__}: {exc}"
            live = [s for s in fns if s not in errs]
            for r in range(a.rounds):
                order = list(live)
                random.Random(f"round:{m}:{r}").shuffle(order)
                for s in order:
                    for _ in range(a.reps):
                        raw[s].append(_timed(cfns[s], x, a.calls, dev, chain))
            checks = {}
            for s in live:
                if s.startswith("truestar"):
                    checks[s] = check_side(cfns[s], cfg, w, x, rank, world, dev, a.check_rows, xfull)
            res = {}
            for s in sides:
                if s in errs:
                    res[s] = {"error": errs[s]}
                    continue
                med = statistics.median(raw[s])
                res[s] = {"raw": raw[s], "median_ms": round(med, 4), "min_ms": round(min(raw[s]), 4),
                          "max_ms": round(max(raw[s]), 4), "warmup_ms": warm.get(s), "info": infos.get(s)}
            out["cases"][str(m)] = {"sides": res, "checks": checks,
                                    "peak_mib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 20, 1)}
            if rank == 0:
                print(json.dumps({"world": world, "tokens": m, **{s: v.get("median_ms", v.get("error"))
                                                                   for s, v in res.items()}}), flush=True)
    except Exception as exc:  # noqa: BLE001, recorded and the rank exits non zero
        import traceback
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()[-4000:]
        print(out["trace"], file=sys.stderr, flush=True)
    if rank == 0:
        with open(os.path.join(a.dir, "rank0.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, default=str)
    code = 1 if "error" in out else 0
    try:
        dist.barrier()
        torch.cuda.synchronize(dev)
    except Exception:  # noqa: BLE001
        pass
    # Leave without destroy_process_group: with CUDA graphs that recorded NCCL collectives still alive
    # (the _g sides, and max-autotune's own graphs) it never returned on 4x A10G (W = 2 ranks sat 25 min
    # after their results were written). Everything is on disk and every rank has passed the barrier.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def run_world_size(a, world, cfg, d):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--world", str(world), "--dir", d,
           "--cfg", json.dumps(cfg), "--sides", a.sides, "--rounds", str(a.rounds), "--reps", str(a.reps),
           "--calls", str(a.calls), "--warmup", str(a.warmup), "--threads", str(a.threads), "--tokens", a.tokens,
           "--check-rows", str(a.check_rows)]
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", os.path.join(HERE, "..", "src"))
    procs = [subprocess.Popen(cmd + ["--rank", str(r)], env=env) for r in range(world)]
    t0 = time.time()
    codes = [None] * world
    while any(c is None for c in codes):
        for r, p in enumerate(procs):
            if codes[r] is None:
                codes[r] = p.poll()
        if any(c not in (None, 0) for c in codes) or time.time() - t0 > a.timeout:
            deadline = time.time() + 60
            while time.time() < deadline and any(p.poll() is None for p in procs):
                time.sleep(0.5)
            for p in procs:
                if p.poll() is None:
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


def summarize(rows):
    table = []
    for row in rows:
        meds = {s: statistics.median(v) for s, v in (row.get("raw") or {}).items() if v}
        base = {s: t for s, t in meds.items() if s.startswith("dtensor")}
        if not base:
            continue
        bs = min(base, key=base.get)
        for s, t in meds.items():
            if s.startswith("truestar"):
                r = base[bs] / t
                table.append({"tokens": row["tokens"], "world": row["world"], "side": s, "median_ms": round(t, 4),
                              "best_baseline": bs, "baseline_ms": round(base[bs], 4), "ratio": round(r, 3),
                              "verdict": "WIN" if r >= 1.15 else ("TIE" if r >= 0.95 else "LOSS")})
    return table


def bits_summary(rows):
    by = {}
    for row in rows:
        for s, c in (row.get("checks") or {}).items():
            by.setdefault((s, row["tokens"]), {})[row["world"]] = c
    out = {}
    for (s, m), per_w in sorted(by.items()):
        digs = {w: c.get("digest") for w, c in per_w.items()}
        out[f"{s}@{m}"] = {"digest_by_world": {str(w): d for w, d in sorted(digs.items())},
                           "same_bits_every_world": len(set(digs.values())) == 1,
                           "ranks_agree_every_world": all(c.get("ranks_agree") for c in per_w.values()),
                           "float64_pass_every_world": all(c.get("float64_pass") for c in per_w.values()),
                           "worst_ratio": max(max(c["check_gated"]["worst_ratio"], c["check_down"]["worst_ratio"])
                                              for c in per_w.values() if "check_down" in c)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", help="result file")
    ap.add_argument("--worlds", default="1,2,4")
    ap.add_argument("--tokens", default="16,2048", help="rows of x per case")
    ap.add_argument("--sides", default=",".join(SIDES))
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--ffn", type=int, default=14336)
    ap.add_argument("--layer", default="mlp", choices=LAYERS, help="mlp, or one row or column linear layer")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--calls", type=int, default=20, help="forward calls per sample")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--check-rows", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--world", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--dir", help=argparse.SUPPRESS)
    ap.add_argument("--cfg", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.worker:
        return worker(a)
    import benchspec as BS
    import torch
    cfg = {"d": a.d, "ffn": a.ffn, "layer": a.layer}
    model = {"mlp": "gated MLP down(silu(gate x) * up x), bfloat16, no bias",
             "row": f"one row parallel linear [{a.d}, {a.ffn}] (K {a.ffn} split), bfloat16, no bias",
             "column": f"one column parallel linear [{a.ffn}, {a.d}] (N {a.ffn} split), bfloat16, no bias"}[a.layer]
    label = {"mlp": "gated MLP", "row": "row linear", "column": "column linear"}[a.layer]
    ngpu = torch.cuda.device_count()
    doc = {"bench": "tp_tree", "workload": dict(cfg, model=model,
                                                forward_only=True),
           "gpus": ngpu, "gpu": torch.cuda.get_device_name(0) if ngpu else None, "rounds": a.rounds,
           "reps": a.reps, "calls_per_sample": a.calls, "warmup": a.warmup, "sides": a.sides.split(","), "rows": []}
    for w in [int(v) for v in a.worlds.split(",")]:
        if w > ngpu:
            doc["rows"].append({"world": w, "skipped": f"{ngpu} GPU(s) here"})
            continue
        pre = BS.gate_case(f"tp tree W={w}")
        with tempfile.TemporaryDirectory(prefix="ts_tp_") as d:
            res = run_world_size(a, w, cfg, d)
        for m, c in (res.get("cases") or {}).items():
            row = {"case": f"{label} d{a.d} ffn{a.ffn} bf16 tokens {m}", "tokens": int(m), "world": w,
                   "sides": c["sides"], "checks": c["checks"], "peak_mib_rank0": c.get("peak_mib")}
            if pre is not None:
                row["preflight"] = pre
            row["raw"] = {s: v["raw"] for s, v in c["sides"].items() if isinstance(v, dict) and "raw" in v}
            for v in c["sides"].values():
                v.pop("raw", None)
            doc["rows"].append(row)
        if res.get("error"):
            doc["rows"].append({"world": w, "error": res["error"], "trace": res.get("trace")})
    doc["ratios"] = summarize(doc["rows"])
    doc["bits"] = bits_summary(doc["rows"])
    for t in doc["ratios"]:
        print(f"tokens {t['tokens']:5d} W={t['world']} {t['side']:18s} {t['median_ms']:9.4f} ms  "
              f"{t['best_baseline']} {t['baseline_ms']:9.4f} ms  ratio {t['ratio']:.3f} {t['verdict']}", flush=True)
    print(json.dumps(doc["bits"], indent=1), flush=True)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json + ".part", "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, default=str)
        os.replace(a.json + ".part", a.json)
    bad = [r for r in doc["rows"] if r.get("error")]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
