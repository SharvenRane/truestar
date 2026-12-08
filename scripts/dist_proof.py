"""The headline proof of exact data parallel training on real GPUs: the same bits at 1, 2 and 4 GPUs.

    PYTHONPATH=src python scripts/dist_proof.py --json out/dist_proof_a10g.json --steps 50

Trains one small GPT style decoder LM (embedding, causal attention, MLP, LayerNorm, dropout 0.1,
AdamW with weight decay) with ``ExactDataParallel`` on NCCL ranks, one process per GPU, the model and
its gradients on the GPU, ``TorchDistTransport(device="cuda:r")``. The global batch (4 sequences of
128 tokens per unit, 32 at the default 8 units) and the unit count are fixed, so W = 1, 2 and 4 see the same global batch every step.

Runs:

* ``exact`` at W = 1 (cuda:0 alone), W = 2, W = 4, each twice (a rerun of the same command), in
  ``native`` mode (NCCL int64 SUM), at W = 4 also in ``bytes`` mode (NCCL moves bytes only) and at
  W = 4 and 2 with ``overlap=True`` (the sum during the backward);
* ``exact`` at W = 1 on the last GPU of the box (another device of the same model);
* ``exact`` resumed: half the steps at W = 4, a checkpoint, the rest at W = 2;
* ``ddp``: plain ``torch.nn.parallel.DistributedDataParallel`` at W = 1, 2, 4 with the same model,
  data and global batch (W = 1 is a single process), as the contrast: its float all reduce groups the
  gradient sum by W.

Each run records the sha256 of the parameter and buffer bytes at every ``--every`` steps and at the
end, and the hex of the final loss. Every rank of a run must report the same final hash (else the
run is marked ``ranks differ``). The script exits 0 when every ``exact`` run has the same final hash
and the same hash at every checkpointed step, 1 otherwise. DDP hashes are reported, not judged.

The GPU float kernels must give the same bits run to run for any of this to hold, so every process
runs with ``torch.use_deterministic_algorithms(True)``, ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` and TF32
off (the exact trainer makes the float work independent of W; it cannot make a nondeterministic
kernel deterministic).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import sys
import tempfile
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn

ROWS, SEQ, UNITS = 32, 128, 8   # defaults; --units sets UNITS and ROWS = 4 UNITS
TRAINER = {"grid": "int64", "replica_check": "sha256"}   # --grid and --replica-check
VOCAB, DIM, LAYERS, HEADS = 4096, 256, 4, 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.fc, self.out = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(DIM // HEADS)
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        att = self.drop(att.masked_fill(mask, float("-inf")).softmax(-1))
        x = x + self.drop(self.proj((att @ v).transpose(1, 2).reshape(b, t, DIM)))
        return x + self.drop(self.out(torch.nn.functional.gelu(self.fc(self.ln2(x)))))


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, DIM), nn.Embedding(SEQ, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln, self.head = nn.LayerNorm(DIM), nn.Linear(DIM, VOCAB, bias=False)
        self.drop = nn.Dropout(0.1)

    def forward(self, idx):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device)))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def setup_determinism():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def build(device):
    torch.manual_seed(0)
    model = TinyGPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    return model, opt


def loss_fn(model, batch):
    x, y = batch
    return nn.functional.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))


def batch_at(step, device):
    g = torch.Generator().manual_seed(1000 + step)   # ROWS and UNITS come from --units in every process
    tok = torch.randint(0, VOCAB, (ROWS, SEQ + 1), generator=g)
    return tok[:, :-1].to(device), tok[:, 1:].to(device)


def train_exact(transport, device, mode, start, stop, every, ckpt_in=None, ckpt_out=None):
    from truestar.parallel.exact_dp import ExactDataParallel, state_sha256

    model, opt = build(device)
    if ckpt_in:
        dp = ExactDataParallel.load(ckpt_in, model, opt, loss_fn, transport=transport, mode=mode, **TRAINER)
    else:
        kw = {"mode": "native", "overlap": True} if mode == "overlap" else {"mode": mode}
        dp = ExactDataParallel(model, opt, loss_fn, units=UNITS, transport=transport, **kw, **TRAINER)
    hashes, loss = {}, None
    t0 = time.time()
    for k in range(start, stop):
        r = dp.step(batch_at(k, device))
        loss = r.loss
        if (k + 1) % every == 0 or k + 1 == stop:
            hashes[k + 1] = r.params_sha256 or state_sha256(model)   # None under the fingerprint check
    torch.cuda.synchronize(device)
    out = {"hashes": hashes, "final": state_sha256(model), "loss_hex": float(loss).hex(),
           "seconds": round(time.time() - t0, 2)}
    if ckpt_out:
        dp.save(ckpt_out)
    return out


def train_ddp(rank, world, device, steps, every):
    from torch.nn.parallel import DistributedDataParallel as DDP

    from truestar.parallel.exact_dp import state_sha256

    model, _ = build(device)
    net = DDP(model, device_ids=[device.index]) if world > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    per = ROWS // world
    hashes, loss = {}, None
    torch.manual_seed(1)
    for k in range(steps):
        x, y = batch_at(k, device)
        x, y = x[rank * per:(rank + 1) * per], y[rank * per:(rank + 1) * per]
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(x).reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        opt.step()
        if (k + 1) % every == 0 or k + 1 == steps:
            hashes[k + 1] = state_sha256(model)
    return {"hashes": hashes, "final": state_sha256(model), "loss_hex": float(loss).hex()}


def _rank_main(rank, world, d, job):
    import torch.distributed as dist

    global ROWS, UNITS
    ROWS, UNITS = job["rows"], job["units"]
    TRAINER.update(job["trainer"])
    torch.set_num_threads(4)   # four ranks of the default 48 threads each oversubscribe the cores

    from truestar.parallel.comm import file_init_method
    from truestar.parallel.transport import LoopbackTransport, TorchDistTransport

    setup_determinism()
    gpu = job.get("gpu0", 0) + rank
    torch.cuda.set_device(gpu)
    device = torch.device(f"cuda:{gpu}")
    if world > 1:
        dist.init_process_group("nccl", init_method=file_init_method(os.path.join(d, "init")), rank=rank,
                                world_size=world, timeout=datetime.timedelta(seconds=600),
                                device_id=device)
    try:
        if job["kind"] == "ddp":
            res = train_ddp(rank, world, device, job["stop"], job["every"])
        else:
            tr = TorchDistTransport(device=str(device)) if world > 1 else LoopbackTransport()
            res = train_exact(tr, device, job["mode"], job["start"], job["stop"], job["every"],
                              job.get("ckpt_in"), job.get("ckpt_out"))   # save is collective
        res["device"] = torch.cuda.get_device_name(device)
        with open(os.path.join(d, f"rank{rank}.json"), "w") as f:
            json.dump(res, f)
    finally:
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()


def run(world, job):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix="ts_proof_") as d:
        mp.start_processes(_rank_main, args=(world, d, job), nprocs=world, start_method="spawn", join=True)
        got = []
        for r in range(world):
            with open(os.path.join(d, f"rank{r}.json")) as f:
                got.append(json.load(f))
    same = len({g["final"] for g in got}) == 1 and len({json.dumps(g["hashes"]) for g in got}) == 1
    res = dict(got[0])
    res["ranks_agree"] = same
    res["world"] = world
    return res


def main(argv=None):
    global ROWS, UNITS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--no-ddp", action="store_true")
    ap.add_argument("--units", type=int, default=UNITS,
                    help="units per global batch (a multiple of 4; the batch is 4 rows per unit). 12 checks a "
                         "unit count that is not a power of two")
    ap.add_argument("--grid", choices=["int64", "int32"], default="int64",
                    help="the exact sum's grid (ExactDataParallel grid=, docs/DISTRIBUTED.md G8)")
    ap.add_argument("--replica-check", choices=["sha256", "fingerprint"], default="sha256",
                    help="ExactDataParallel replica_check= (the recorded hashes are sha256 either way)")
    a = ap.parse_args(argv)
    UNITS, ROWS = a.units, 4 * a.units
    TRAINER.update(grid=a.grid, replica_check=a.replica_check)
    n_gpu = torch.cuda.device_count()
    worlds = [w for w in (1, 2, 4) if w <= n_gpu]
    S, E = a.steps, a.every
    runs = []

    def add(label, world, job):
        job = {"start": 0, "stop": S, "every": E, "mode": "native", "rows": ROWS, "units": UNITS,
               "trainer": dict(TRAINER), **job}
        t0 = time.time()
        res = run(world, job)
        res.update(label=label, kind=job["kind"], mode=job.get("mode"), start=job["start"], stop=job["stop"],
                   wall_s=round(time.time() - t0, 1))
        runs.append(res)
        print(f"{label:34s} W={world} final {res['final'][:16]} ranks_agree={res['ranks_agree']} "
              f"loss {res['loss_hex']} ({res['wall_s']} s)", flush=True)

    for rep in (1, 2):
        for w in worlds:
            add(f"exact native W={w} run {rep}", w, {"kind": "exact"})
    if 4 in worlds:
        add("exact bytes W=4", 4, {"kind": "exact", "mode": "bytes"})
        add("exact native overlap W=4", 4, {"kind": "exact", "mode": "overlap"})
        add("exact native overlap W=2", 2, {"kind": "exact", "mode": "overlap"})
    if n_gpu > 1:
        add(f"exact native W=1 on cuda:{n_gpu - 1}", 1, {"kind": "exact", "gpu0": n_gpu - 1})
    if 4 in worlds:
        with tempfile.TemporaryDirectory(prefix="ts_proof_ckpt_") as cd:
            ck = os.path.join(cd, "exact.ckpt")
            half = S // 2
            add(f"exact W=4 steps 0..{half} (checkpoint)", 4, {"kind": "exact", "stop": half, "ckpt_out": ck})
            add(f"exact W=2 resumed steps {half}..{S}", 2, {"kind": "exact", "start": half, "ckpt_in": ck})
    if not a.no_ddp:
        for w in worlds:
            add(f"torch DDP W={w}", w, {"kind": "ddp"})

    exact = [r for r in runs if r["kind"] == "exact"]
    # a run that stops early (the checkpoint half) is judged at its steps, not by its final state
    finals = {r["final"] for r in exact if r["stop"] == S}
    per_step = {}
    for r in exact:
        for k, h in r["hashes"].items():
            per_step.setdefault(k, set()).add(h)
    ok = len(finals) == 1 and all(r["ranks_agree"] for r in exact) and all(len(v) == 1 for v in per_step.values())
    doc = {
        "what": "exact data parallel: same parameter bits at W = 1, 2, 4 GPUs (scripts/dist_proof.py)",
        "ok": ok,
        "steps": S, "global_rows": ROWS, "seq": SEQ, "units": UNITS, **TRAINER,
        "model": {"vocab": VOCAB, "dim": DIM, "layers": LAYERS, "heads": HEADS,
                  "params": sum(p.numel() for p in TinyGPT().parameters())},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "nccl": ".".join(map(str, torch.cuda.nccl.version())),
                "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)], "python": platform.python_version(),
                "host": platform.node(), "utc": datetime.datetime.utcnow().isoformat(timespec="seconds")},
        "runs": runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    with open(a.json, "w") as f:
        json.dump(doc, f, indent=1)
    ddp_finals = {r["world"]: r["final"] for r in runs if r["kind"] == "ddp"}
    print("EXACT: one final hash over every run" if ok else f"EXACT: DIFFERENT final hashes {sorted(finals)}")
    if ddp_finals:
        print(f"DDP: {len(set(ddp_finals.values()))} distinct final hashes over W = {sorted(ddp_finals)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
