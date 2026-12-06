"""Memory planner and recompute measurements (docs/MEMORY.md), the A2 gate script
(docs/BENCHMARKING.md, "Memory").

    PYTHONPATH=src python scripts/bench_memory.py --json out.json             # every part, 5 rounds
    PYTHONPATH=src python scripts/bench_memory.py --part plan --rounds 7
    python scripts/bench_run.py --result out.json -- scripts/bench_memory.py --json out.json

Truestar sides run with automatic CUDA graphs off: an automatic graph keeps the call's peak
allocated in its memory pool between calls, so a peak above what was allocated before the call would
read 0 for it. Printed lines are text (the rows are only in the --json file).

Every part writes rows: ``raw`` holds each side's peak in MiB per round (torch.cuda.max_memory_allocated
after reset_peak_memory_stats, above what was allocated before the call), with the sides of a round
in a shuffled order. ``row_kind`` names the rule that rates the row (benchspec.memory_ratings):

Part "plan" (row_kind infer): MLP, TransformerEncoderLayer, resnet18 and an attention block at
several batch sizes. Sides: Truestar with reuse (the planner's schedule), Truestar with every value
held to the end of the call (before the planner), Truestar split into blocks of rows
(compiler.split_batch on the deterministic program, docs/MEMORY.md, Batch splitting; its outputs
checked bitwise against the unsplit deterministic call, ``bitwise_equal``), and PyTorch eager under
no_grad. The planned peaks of the unsplit Truestar sides are kept next to the measured ones.

Part "donate" (row_kind train_step): a training step (forward, MSE, backward, SGD with momentum).
Truestar sides: the step with and without donating params and momentum, and the step built with
``monitor=False`` (no gradient norm and the loss alone checked for non finite values; the eager step
computes neither), donated, whose loss, params and momentum are checked bitwise against the
monitored step. Baselines: the same step in PyTorch eager (torch.optim.SGD) and in eager with the
optimizer step fused into backward (one SGD per parameter, run from its
register_post_accumulate_grad_hook, which frees each gradient once its parameter is updated).

Part "recompute": a transformer language model's training program (forward, loss, backward). Rows:
Truestar with reuse and with every value held (row_kind train), and recomputation at budgets of 75,
50 and 35% of the peak (row_kind recompute), each against PyTorch eager and eager with
torch.utils.checkpoint per layer. Every row also carries ``truestar_recompute_min``, the program
compiled with memory_budget="min" (the lowest peak the recompute pass reaches, gradients checked
bitwise), the counterpart of checkpointing every layer; a budget row only when its worst sample is
under that budget. ``ms_raw`` holds the time per step of every side per round. A
budget the planner cannot meet is a row with a ``refused`` record (TS420) and no Truestar side: the
rule scores it LOSS. Any other failure is recorded as an error.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import statistics
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.export import Dim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar import ir  # noqa: E402
from truestar.compiler import compile_program, split_batch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec as BS  # noqa: E402  (bench gate: per part preflight)

MiB = 2 ** 20


def _stats():
    s = torch.cuda.memory_stats()
    return s.get("requested_bytes.all.current", 0), s.get("requested_bytes.all.peak", 0)


def measure(fn):
    """(peak allocated, peak requested) of one call of fn, above what existed before it."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    req0, _ = _stats()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    _, reqp = _stats()
    del out
    return peak, reqp - req0


class Attention(nn.Module):
    def __init__(self, d=256, h=8):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


def cases():
    import torchvision
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.ReLU(),
                        nn.Linear(2048, 1000), nn.Softmax(-1)).eval()
    tel = nn.TransformerEncoderLayer(256, 4, 1024, dropout=0.0, batch_first=True).eval()
    rn = torchvision.models.resnet18().eval()
    att = Attention().eval()
    return [("MLP 1024-2048x2-1000", mlp, (1024,), [1, 64, 256]),
            ("TransformerEncoderLayer d256 seq128", tel, (128, 256), [1, 8, 64]),
            ("resnet18 224px", rn, (3, 224, 224), [1, 16, 64]),
            ("causal attention d256 h8 seq512", att, (512, 256), [1, 8, 32])]


GATE_CASES = []   # inside the bench gate: one preflight record per part (benchspec.gate_case)


def gate(note):
    pre = BS.gate_case(note)        # inside the gate: refuses a busy or shared GPU before this part
    if pre is not None:
        GATE_CASES.append({"case": note, "preflight": pre})


def peak_mib(fn):
    return measure(fn)[0] / MiB


def sample_rounds(sides, rounds, seed, timed=None, reps=5):
    """{side: [peak MiB per round]} and, for the sides in ``timed``, {side: [ms per call per round]}:
    every round runs every side once, in a shuffled order."""
    rng = random.Random(seed)
    raw = {k: [] for k in sides}
    ms = {k: [] for k in (timed or ())}
    for f in sides.values():
        f()
    for _ in range(rounds):
        order = list(sides)
        rng.shuffle(order)
        for k in order:
            raw[k].append(peak_mib(sides[k]))
            if k in ms:
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(reps):
                    sides[k]()
                torch.cuda.synchronize()
                ms[k].append(1e3 * (time.perf_counter() - t) / reps)
    return raw, ms


def part_plan(rounds=5):
    rows = []
    for name, model, shape, batches in cases():
        B = Dim("B", max=max(batches))
        prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, *shape),), dynamic_shapes=({0: B},))
        cps = {"truestar_reuse": compile_program(prog, "cuda", "float32", graphs="off"),
               "truestar_hold": compile_program(prog, "cuda", "float32", memory_reuse=False, graphs="off")}
        det = compile_program(prog, "cuda", "float32", deterministic=True, graphs="off")
        split = split_batch(det)
        gm = model.cuda()
        for b in batches:
            x = torch.randn(b, *shape, device="cuda")
            gate(f"plan {name} B{b}")
            row = {"part": "plan", "case": name, "batch": b, "row_kind": "infer", "planned_mib": {}}
            for k, cp in cps.items():
                t0 = time.perf_counter()
                mp = cp.memory_plan({"B": b})
                plan_s = time.perf_counter() - t0
                req = cp.memory_plan({"B": b}, rounding=False)
                cp([x])
                cp([x])                       # past the first call checks
                row["planned_mib"][k] = mp.peak_bytes / MiB
                row.setdefault("plan", {})[k] = {
                    "planned_requested_mib": req.peak_bytes / MiB, "plan_seconds": plan_s,
                    "inplace_steps": mp.inplace_steps, "notes": mp.notes,
                    "peak_at": f"{mp.peak_step.get('name')} ({mp.peak_step.get('source')})"}

            det([x])
            whole = [t.clone() for t in det([x])]          # the unsplit deterministic call's bits
            split([x])
            row["bitwise_equal"] = {"truestar_split": all(torch.equal(a, b) for a, b in zip(split([x]), whole))}
            row["split_rows"] = split.block_rows(b)
            del whole

            def eager_no_grad(x=x):
                with torch.no_grad():
                    return gm(x)
            sides = {k: (lambda c=cp, x=x: c([x])) for k, cp in cps.items()}
            sides["truestar_split"] = lambda x=x: split([x])
            sides["eager_no_grad"] = eager_no_grad
            row["raw"], _ = sample_rounds(sides, rounds, seed=b)
            rows.append(row)
            med = {k: statistics.median(v) for k, v in row["raw"].items()}
            print(f"{name:38s} B={b:<4d} " + "  ".join(f"{k} {v:9.2f}" for k, v in med.items())
                  + "  planned " + "  ".join(f"{k} {v:.2f}" for k, v in row["planned_mib"].items())
                  + " MiB", flush=True)
        del cps, gm, det, split
        torch.cuda.empty_cache()
    return rows


# ----------------------------------------------------------------------------- recompute


class LM(nn.Module):
    def __init__(self, d=256, layers=6, vocab=512, ckpt=False):
        super().__init__()
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True)
                                     for _ in range(layers)])
        self.head = nn.Linear(d, vocab)
        self.ckpt = ckpt

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if self.ckpt else layer(x)
        return self.head(x)


def recompute_rows(case, batch, raw, ms, planned, budgets, low_info):
    """The rows of part recompute from the sampled sides: the train row (no budget) with Truestar
    reuse, every value held and the lowest peak (``truestar_recompute_min``), then one row per
    budget with its own plan and, when the lowest peak's worst sample is under that budget, the
    lowest peak too. A refused budget keeps no Truestar side (LOSS). ``low_info``: the lowest
    peak's compile record, with ``gradients_bitwise_equal_to_no_recompute``."""
    baselines = ("eager", "eager_checkpoint")
    mine = ("truestar_reuse", "truestar_hold", "truestar_recompute_min")
    eq = {"truestar_recompute_min": low_info["gradients_bitwise_equal_to_no_recompute"]}
    rows = [{"part": "recompute", "case": case, "batch": batch, "row_kind": "train", "budget": "none",
             "raw": {k: raw[k] for k in mine + baselines}, "ms_raw": {k: ms[k] for k in mine + baselines},
             "planned_mib": {k: planned[k] for k in mine}, "recompute_min": low_info, "bitwise_equal": dict(eq)}]
    for row, side in budgets:
        fits = side is not None and max(raw["truestar_recompute_min"]) <= row["budget_peak_mib"]
        keep = ((side,) if side else ()) + (("truestar_recompute_min",) if fits else ()) + baselines
        row["raw"] = {k: raw[k] for k in keep}
        row["ms_raw"] = {k: ms[k] for k in keep}
        row["planned_mib"] = {k: planned[k] for k in keep if k in planned}
        if fits:
            row["recompute_min"] = low_info
            row["bitwise_equal"] = dict(eq)
        rows.append(row)
    return rows


def part_recompute(batch=16, seq=128, rounds=5):
    from truestar import train as T
    from truestar.compiler.memory import MemoryBudgetError
    torch.manual_seed(0)
    model = LM().eval()
    names = [n for n, _ in model.named_parameters()]
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, seq, 256),),
                            dynamic_shapes=({0: Dim("B", max=64)},))
    gp, _, _ = T.step.loss_and_grad(prog, T.CausalLM(), names)
    x = torch.randn(batch, seq, 256, device="cuda")
    y = torch.randint(0, 512, (batch, seq), device="cuda")
    params = [dict(model.named_parameters())[n].detach().cuda() for n in names]
    inputs = [x, y] + params
    dims = {"B": batch}
    base = compile_program(gp, "cuda", "float32", accept_ill_conditioned=True, graphs="off")
    mp0 = base.memory_plan(dims)
    base(inputs)
    ref = [t.clone() for t in base(inputs)]       # past the first call: the bits every later call has
    hold = compile_program(gp, "cuda", "float32", memory_reuse=False, accept_ill_conditioned=True, graphs="off")
    hold(inputs)
    hold(inputs)
    sides = {"truestar_reuse": lambda: base(inputs), "truestar_hold": lambda: hold(inputs)}
    planned = {"truestar_reuse": mp0.peak_bytes / MiB, "truestar_hold": hold.memory_plan(dims).peak_bytes / MiB}
    resident = mp0.resident_bytes
    budgets = []
    for frac in (0.75, 0.5, 0.35):
        budget = resident + int(frac * mp0.peak_bytes)
        side = f"truestar_recompute_{round(frac * 100)}"
        row = {"part": "recompute", "case": f"LM 6 layers d256 B{batch} seq{seq}", "batch": batch,
               "row_kind": "recompute", "budget": f"{frac:.0%} of the peak",
               "budget_peak_mib": (budget - resident) / MiB}
        t = time.perf_counter()
        try:
            cp = compile_program(gp, "cuda", "float32", memory_budget=budget, memory_dims=dims, recompute=True,
                                 accept_ill_conditioned=True, graphs="off")
        except MemoryBudgetError as e:   # the planner's own floor: a row with no Truestar side (LOSS)
            row["refused"] = {"code": e.code, "message": str(e).splitlines()[0]}
            budgets.append((row, None))
            print(f"budget {row['budget']}: refused, {row['refused']['message']}", flush=True)
            continue
        except Exception as e:  # noqa: BLE001 (any other failure is an error of the row)
            row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
            budgets.append((row, None))
            print(f"budget {row['budget']}: {row['error']}", flush=True)
            continue
        row["compile_seconds"] = time.perf_counter() - t
        outs = cp(inputs)                      # check run: every recomputed value compared bitwise
        cp(inputs)
        outs = cp(inputs)
        row["gradients_bitwise_equal_to_no_recompute"] = all(torch.equal(a, b) for a, b in zip(outs, ref))
        row["recomputed"] = len(cp.recompute_report)
        planned[side] = cp.memory_plan(dims).peak_bytes / MiB
        sides[side] = (lambda c: (lambda: c(inputs)))(cp)
        budgets.append((row, side))
    # the lowest peak the pass reaches (memory_budget="min"): Truestar's way to the least memory,
    # as checkpointing every layer is PyTorch's; it runs in every row, a budget row only when its
    # measured peak is under that row's budget (benchspec checks every Truestar side against it)
    t = time.perf_counter()
    low = compile_program(gp, "cuda", "float32", memory_budget="min", memory_dims=dims, recompute=True,
                          accept_ill_conditioned=True, graphs="off")
    low_seconds = time.perf_counter() - t
    outs = low(inputs)
    low(inputs)
    outs = low(inputs)
    low_equal = all(torch.equal(a, b) for a, b in zip(outs, ref))
    del outs
    planned["truestar_recompute_min"] = low.memory_plan(dims).peak_bytes / MiB
    sides["truestar_recompute_min"] = lambda: low(inputs)
    for ckpt in (False, True):
        m = LM(ckpt=ckpt).cuda().train()
        m.load_state_dict(model.state_dict())

        def step(m=m):
            out = m(x)
            loss = F.cross_entropy(out[:, :-1].reshape(-1, 512), y[:, 1:].reshape(-1))
            return torch.autograd.grad(loss, list(m.parameters()))
        sides["eager_checkpoint" if ckpt else "eager"] = step
    gate(f"recompute LM B{batch}")
    raw, ms = sample_rounds(sides, rounds, seed=batch, timed=list(sides))
    low_info = {"compile_seconds": low_seconds, "recomputed": len(low.recompute_report),
                "gradients_bitwise_equal_to_no_recompute": low_equal}
    rows = recompute_rows(f"LM 6 layers d256 B{batch} seq{seq}", batch, raw, ms, planned, budgets, low_info)
    for r in rows:
        print(json.dumps({"budget": r["budget"], **{k: round(statistics.median(v), 2) for k, v in r["raw"].items()},
                          "ms": {k: round(statistics.median(v), 2) for k, v in r["ms_raw"].items()},
                          **({"refused": r["refused"]["code"]} if "refused" in r else {})}), flush=True)
    return rows


def part_donate(batch=64, rounds=5):
    """A training step (forward, MSE, backward, SGD with momentum) whose params and momentum are
    donated: the update writes over the old buffers instead of a second copy. Baseline: the same
    step in PyTorch eager, torch.optim.SGD updating in place."""
    from truestar import train as T
    from truestar.ir.core import eval_dim, symbol
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1024, 4096), nn.Tanh(), nn.Linear(4096, 1024)).eval()
    prog = ir.import_module(copy.deepcopy(model), (torch.randn(2, 1024),), dynamic_shapes=({0: Dim("B", max=256)},))
    step = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model)
    cp = compile_program(step.program, "cuda", "float32", graphs="off")
    # the same step without gradient monitoring (no grad_norm, the loss alone checked for non finite
    # values): each weight is updated in its gradient kernel and no gradient is stored
    quiet = T.build_train_step(prog, T.MSE(), T.SGD(1e-3, momentum=0.9), params=model, monitor=False)
    cpq = compile_program(quiet.program, "cuda", "float32", graphs="off")
    g = torch.Generator().manual_seed(1)
    base = []
    for v in step.program.inputs:
        if v.name in step.initial:
            t = step.initial[v.name].clone()
        elif v.name == "lr":
            t = torch.tensor(1e-3, dtype=torch.float64)
        else:
            t = torch.randn(tuple(eval_dim(d, {symbol("B"): batch}) for d in v.type.shape), generator=g)
        base.append(t.to("cuda", torch.float32) if t.dtype.is_floating_point else t.cuda())
    ref = cp([t.clone() for t in base])
    cp([t.clone() for t in base])
    row = {"part": "donate", "case": f"MLP 1024-4096-1024 SGD momentum B{batch}", "batch": batch,
           "row_kind": "train_step", "planned_mib": {}, "bitwise_equal": {}}
    ins = {}
    sides = {}
    for donate in (False, True):
        k = "truestar_donate" if donate else "truestar"
        row["planned_mib"][k] = cp.memory_plan({"B": batch}, donate=donate).peak_bytes / MiB
        row["bitwise_equal"][k] = all(torch.equal(a, b) for a, b in
                                      zip(cp([t.clone() for t in base], donate=donate), ref))

        def call(donate=donate, k=k):
            ins[k] = [t.clone() for t in base]     # a fresh copy outside the measured call
            torch.cuda.synchronize()
            return measure(lambda: cp(ins[k], donate=donate))[0]
        sides[k] = call
    assert [v.name for v in quiet.program.inputs] == [v.name for v in step.program.inputs]
    cpq([t.clone() for t in base])
    k = "truestar_donate_nomonitor"
    row["planned_mib"][k] = cpq.memory_plan({"B": batch}, donate=True).peak_bytes / MiB
    got = cpq([t.clone() for t in base], donate=True)
    # the loss, the new params and the new state: the bits of the monitored step (grad_norm is NaN)
    row["bitwise_equal"][k] = torch.equal(got[0], ref[0]) and all(torch.equal(a, b) for a, b in zip(got[3:], ref[3:]))
    del got

    def call_quiet():
        ins[k] = [t.clone() for t in base]
        torch.cuda.synchronize()
        return measure(lambda: cpq(ins[k], donate=True))[0]
    sides[k] = call_quiet
    em = copy.deepcopy(model).cuda().train()
    opt = torch.optim.SGD(em.parameters(), lr=1e-3, momentum=0.9)
    xs = torch.randn(batch, 1024, device="cuda")
    ys = torch.randn(batch, 1024, device="cuda")

    def eager_step():
        F.mse_loss(em(xs), ys).backward()
        opt.step()

    def eager():
        opt.zero_grad(set_to_none=True)            # outside the call: its gradients count inside it
        return measure(eager_step)[0]
    for _ in range(2):
        eager()                                    # momentum buffers exist before the measured step

    # the same step with the optimizer fused into backward: each parameter's SGD runs from its post
    # accumulate grad hook and frees that gradient at once, so the step never holds every gradient
    fm = copy.deepcopy(model).cuda().train()
    per_param = {p: torch.optim.SGD([p], lr=1e-3, momentum=0.9, foreach=False) for p in fm.parameters()}

    def hook(p):
        per_param[p].step()
        per_param[p].zero_grad(set_to_none=True)
    for p in fm.parameters():
        p.register_post_accumulate_grad_hook(hook)

    def fused():
        return measure(lambda: F.mse_loss(fm(xs), ys).backward())[0]
    # two warm up steps (momentum exists), the same two steps eager took: the parameters must agree
    for _ in range(2):
        fused()
    row["optim_in_backward_bitwise_equal_to_eager"] = all(
        torch.equal(a, b) for a, b in zip(fm.parameters(), em.parameters()))
    sides_m = {"truestar": sides["truestar"], "truestar_donate": sides["truestar_donate"],
               "truestar_donate_nomonitor": sides["truestar_donate_nomonitor"],
               "eager": eager, "eager_optim_in_backward": fused}
    gate(f"donate B{batch}")
    rng = random.Random(batch)
    raw = {k: [] for k in sides_m}
    for _ in range(rounds):
        order = list(raw)
        rng.shuffle(order)
        for k in order:
            raw[k].append(sides_m[k]() / MiB)
    row["raw"] = raw
    row["params_and_state_mib"] = sum(t.numel() * 4 for n, t in zip([v.name for v in step.program.inputs], base)
                                      if n in step.initial) / MiB
    print(json.dumps({k: round(statistics.median(v), 2) for k, v in raw.items()}), flush=True)
    return [row]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["plan", "recompute", "donate", "all"], default="all")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--json", "--out", dest="json", default="")
    a = ap.parse_args()
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "rows": []}
    if a.part in ("plan", "all"):
        res["rows"] += part_plan(a.rounds)
    if a.part in ("donate", "all"):
        res["rows"] += part_donate(rounds=a.rounds)
    if a.part in ("recompute", "all"):
        res["rows"] += part_recompute(rounds=a.rounds)
    if GATE_CASES:
        res["gate_cases"] = GATE_CASES
        res["precision_state"] = BS.precision_state()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
