"""Lockstep lanes on a compiled training step: every lane runs the same Truestar step on the same
batch, digests its loss, gradient norm and whole new training state on its own device after each
step, and the lanes vote on the digests (truestar.live.Lockstep, docs/LIVE.md). One lane can flip
one bit of its state after a chosen step, as a stand in for a silent fault; the record gives the
step it was found at, the lanes named, the time from check point to verdict and the cost of the
checks against the step time.

Local lanes (one process each, gloo over a file store; CPU, or one GPU each):

    PYTHONPATH=src python scripts/live_lockstep.py --spawn 3 --device cpu --model mlp \\
        --steps 6 --flip-step 3 --flip-rank 2 --mode vote --out live_lockstep.json

Lanes on other machines (two vendors: one NVIDIA box, one AMD box, gloo over TCP): on each lane set
RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT and run

    PYTHONPATH=src python scripts/live_lockstep.py --device cuda --model llama --preset 94m \\
        --same-bits --steps 20 --flip-step 10 --flip-rank 1 --out live_lockstep.json

Every lane starts from rank 0's initial state (broadcast bit for bit), and the batches come from an
integer hash of (seed, step), not from a host random generator, so every lane sees the same bits
whatever its platform. Each lane writes ``<out stem>.r<rank>.json``; with --spawn, rank 0 also
writes ``--out`` holding every lane's record.

Author: Sharven Rane, 2026-12-07. Plan 0.4 item 11 (the lockstep prototype).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _words(seed: int, step: int, n: int) -> np.ndarray:
    """n uint32 words from sha256 of (seed, step, block): the same on every platform."""
    out = bytearray()
    blk = 0
    while len(out) < 4 * n:
        out += hashlib.sha256(f"live_lockstep|{seed}|{step}|{blk}".encode()).digest()
        blk += 1
    return np.frombuffer(bytes(out[:4 * n]), dtype="<u4").astype(np.int64)


def _mlp(width: int):
    import torch.nn as nn

    return nn.Sequential(nn.Linear(16, width), nn.Tanh(), nn.Linear(width, 4))


def _batch(args, step: int):
    """(x, y) of the step. mlp: x and y are multiples of 2**-10 in [-2, 2), exact in float32. llama:
    tokens below the vocabulary size, the target is the input (causal LM)."""
    if args.model == "mlp":
        w = _words(args.seed, step, args.batch * 20)
        v = torch.from_numpy(((w % 4096) - 2048).astype(np.float32) / 1024.0)
        return v[:args.batch * 16].reshape(args.batch, 16), v[args.batch * 16:].reshape(args.batch, 4)
    from bench_train_llama import PRESETS

    d, layers, heads, ffn, vocab, seq = PRESETS[args.preset]
    w = _words(args.seed, step, args.batch * seq)
    t = torch.from_numpy(w % vocab).reshape(args.batch, seq)
    return t, t


def _build(args):
    """The compiled training step (CompiledTrainStep) of the chosen model."""
    from torch.export import Dim

    from truestar import ir, train as T
    from truestar.train.compiled import CompiledTrainStep

    kw = {"same_bits": True} if args.same_bits else {}
    if args.model == "mlp":
        torch.manual_seed(0)
        model = _mlp(args.width)
        x, _ = _batch(args, 0)
        prog = ir.import_module(copy.deepcopy(model).eval(), (x,))
        step = T.build_train_step(prog, T.MSE(), T.AdamW(1e-2, weight_decay=0.01), params=model)
        return CompiledTrainStep(step, args.device, "float32", **kw), 1e-2
    from bench_train_llama import LR, PRESETS, Llama

    d, layers, heads, ffn, vocab, seq = PRESETS[args.preset]
    model = Llama(d, layers, heads, ffn, vocab, seq)
    x, _ = _batch(args, 0)
    prog = ir.import_module(copy.deepcopy(model).eval(), (x[:2],), dynamic_shapes=({0: Dim("B", max=256)},))
    step = T.build_train_step(prog, T.CausalLM(), T.AdamW(LR, weight_decay=0.01), params=model)
    return CompiledTrainStep(step, args.device, "float32", accept_ill_conditioned=True, **kw), LR


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def lane(rank: int, world: int, init: str, args) -> dict:
    """Run one lane; returns its record (also written to ``<out stem>.r<rank>.json``)."""
    import torch.distributed as dist

    from truestar.live import Lockstep, LockstepMismatchError, flip_bit

    if args.device == "cuda" and torch.cuda.device_count() > 1:
        torch.cuda.set_device(rank % torch.cuda.device_count())
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    rec = {"rank": rank, "world": world, "device": args.device, "model": args.model,
           "preset": args.preset if args.model == "llama" else f"width {args.width}",
           "same_bits": bool(args.same_bits), "every": args.every, "mode": args.mode,
           "flip": {"step": args.flip_step, "rank": args.flip_rank, "index": args.flip_index, "bit": args.flip_bit},
           "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
           "torch": torch.__version__}
    try:
        t0 = time.perf_counter()
        cs, lr = _build(args)
        rec["build_seconds"] = time.perf_counter() - t0
        # every lane starts from rank 0's state, bit for bit (host draws differ between platforms)
        for n in sorted(cs.state):
            t = cs.state[n]
            h = t.detach().cpu().contiguous()
            w = h.to(torch.uint8) if h.dtype == torch.bool else h      # gloo has no bool
            dist.broadcast(w, 0)
            cs.state[n] = (w.to(torch.bool) if h.dtype == torch.bool else w).to(t.device)
        names = sorted(cs.state)
        target = args.flip_name or next(n for n in names if cs.state[n].is_floating_point())
        rec["flip"]["name"] = target
        ls = Lockstep(on_mismatch=args.mode, every=args.every)
        step_s, steps, outcome = [], [], "completed"
        for s in range(args.steps):
            x, y = _batch(args, s)
            _sync(args.device)
            t1 = time.perf_counter()
            loss, gnorm, nonfinite = cs(x, y, lr=lr)
            _sync(args.device)
            step_s.append(time.perf_counter() - t1)
            if rank == args.flip_rank and s == args.flip_step:
                cs.state[target] = flip_bit(cs.state[target], index=args.flip_index, bit=args.flip_bit)
            tree = {"loss": loss, "grad_norm": gnorm, "state": cs.carried_state()}
            try:
                v = ls.check(s, tree)
            except LockstepMismatchError as e:
                steps.append({"step": s, "verdict": "refused", "odd": list(e.verdict.odd),
                              "leaves": list(e.verdict.differing_leaves)})
                outcome = f"refused at step {s}"
                break
            if v is not None:
                steps.append({"step": s, "verdict": "agree" if v.agree else "continued", "odd": list(v.odd),
                              "leaves": list(v.differing_leaves)})
            rec["loss_last"] = float(loss)
        rep = ls.report()
        # the first call compiles and runs the first call check: the cost is judged on the later steps
        later = step_s[1:] or step_s
        mean_step = float(np.median(later)) if later else 0.0
        rec.update(steps=steps, outcome=outcome, lockstep=rep, step_seconds=step_s,
                   median_later_step_seconds=mean_step,
                   check_cost=(rep["seconds_per_check"] / mean_step) if mean_step else None)
        det = rep["detections"]
        if det and args.flip_step >= 0:
            rec["detection_latency_steps"] = det[0]["step"] - args.flip_step
            rec["detection_seconds"] = det[0]["seconds"]
    finally:
        dist.destroy_process_group()
    stem = os.path.splitext(args.out)[0]
    with open(f"{stem}.r{rank}.json", "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def _spawned(rank, world, init, args):
    lane(rank, world, init, args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spawn", type=int, default=0, help="start this many local lanes (else read RANK, WORLD_SIZE)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--model", default="mlp", choices=("mlp", "llama"))
    ap.add_argument("--preset", default="tiny", help="llama preset of scripts/bench_train_llama.py (tiny, small, 94m)")
    ap.add_argument("--width", type=int, default=32, help="hidden width of the mlp")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--every", type=int, default=1, help="exchange digests at steps that are multiples of this")
    ap.add_argument("--mode", default="vote", choices=("vote", "refuse"))
    ap.add_argument("--same-bits", action="store_true", help="compile with same_bits=True (lanes of different vendors)")
    ap.add_argument("--flip-step", type=int, default=-1, help="step after which one lane flips a bit (-1: none)")
    ap.add_argument("--flip-rank", type=int, default=-1)
    ap.add_argument("--flip-name", default="", help="carried value to flip (default: the first float one by name)")
    ap.add_argument("--flip-index", type=int, default=0)
    ap.add_argument("--flip-bit", type=int, default=30)
    ap.add_argument("--out", default="live_lockstep.json")
    a = ap.parse_args(argv)
    if a.spawn:
        import torch.multiprocessing as mp

        d = tempfile.mkdtemp(prefix="live_lockstep_")
        init = "file:///" + os.path.join(d, "store").replace("\\", "/").lstrip("/")
        mp.spawn(_spawned, args=(a.spawn, init, a), nprocs=a.spawn, join=True)
        stem = os.path.splitext(a.out)[0]
        recs = []
        for r in range(a.spawn):
            with open(f"{stem}.r{r}.json") as f:
                recs.append(json.load(f))
        with open(a.out, "w") as f:
            json.dump({"lanes": recs}, f, indent=1)
        for r in recs:
            print(f"rank {r['rank']}: {r['outcome']}, checks {r['lockstep']['checks']}, "
                  f"cost {r.get('check_cost')}, latency steps {r.get('detection_latency_steps')}")
        return 0
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    r = lane(rank, world, "env://", a)
    print(f"rank {rank}: {r['outcome']}, cost {r.get('check_cost')}, latency steps {r.get('detection_latency_steps')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
