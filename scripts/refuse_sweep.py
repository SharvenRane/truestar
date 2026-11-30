"""False refuse and false pass counts of the default verification over training steps.

    PYTHONPATH=src python scripts/refuse_sweep.py --model lm --batch 16 --seed 0 --opt sgd
    PYTHONPATH=src python scripts/refuse_sweep.py --sweep lm:4,8,16,32 --seeds 0,1,2 --opts sgd,adamw \
        --faults none,elem,bf16,f16 --json out.jsonl

One case = the training step of scripts/bench_train.py (``lm``: six TransformerEncoderLayer d 256,
4 heads, relu feed forward 1024, sequence 128, vocabulary 512, causal LM loss; ``mlp``: Linear 1024,
2048, 2048, 1000 with relu and gelu, cross entropy), with model weights and batch drawn from
``--seed``, built by ``truestar.train.build_train_step`` and compiled by ``compile_program(program,
device, "float32")`` with default verification, called once with ``update=`` (every carried input
to its output, as ``CompiledTrainStep`` does). Each case runs in its own process (``--sweep``).

Faults are injected after every region check passed, into the program's outputs, so only the end
to end check stands between them and the caller:

* ``none``: the correct step (a refusal is a false refusal);
* ``elem``: one element of one output 1% off: the element of largest magnitude of the first
  optimizer state output (the momentum or first moment: the gradient on step one), times 1.01;
* ``elem_w``: the same on the first parameter's new value;
* ``bf16`` / ``f16``: that state output rounded to bfloat16 / float16, as a step that accumulates or
  stores its gradient in the wrong dtype would return it;
* ``kacc``: inside the program, one contraction kernel's result rounded to bfloat16 (a kernel with a
  16 bit accumulator), caught by the region check of that kernel.

A pass on a fault is a false pass. One JSON line per case.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)


def build(model: str, batch: int, seed: int, opt: str):
    from torch.export import Dim
    from truestar import ir, train as T
    import bench_train as BT
    torch.manual_seed(seed)
    m, ex, _, _, loss, _ = BT.make_case(model, 2)
    g = torch.Generator().manual_seed(1000 + seed)
    if model == "lm":
        x = torch.randn(batch, 128, 256, generator=g)
        y = torch.randint(0, 512, (batch, 128), generator=g)
    else:
        x = torch.randn(batch, 1024, generator=g)
        y = torch.randint(0, 1000, (batch,), generator=g)
    prog = ir.import_module(copy.deepcopy(m).eval(), (ex,), dynamic_shapes=({0: Dim("B", max=512)},))
    step = T.build_train_step(prog, loss, BT.truestar_opt(opt), params=m)
    return step, x, y


def inputs_of(step, x, y, dev, lr=1e-3):
    names = [v.name for v in step.program.inputs]
    b = {step.batch_inputs[0]: x.to(dev), step.batch_inputs[1]: y.to(dev)}
    out = []
    for n in names:
        if n in b:
            out.append(b[n])
        elif n == "lr":
            out.append(torch.tensor(lr, dtype=torch.float32, device=dev))
        else:
            t = step.initial[n].detach()
            out.append(t.to(dev, torch.float32 if t.dtype.is_floating_point else t.dtype).clone())
    return out


def install_fault(cp, step, fault: str):
    """Wrap the compiled plan so its outputs carry the fault (see the module docstring)."""
    if fault == "none":
        return None
    outs = [v.name for v in step.program.outputs]
    head = 3
    # a weight's optimizer state (momentum or first moment, shape of the weight), not a step counter
    state = [k for k, n in enumerate(outs) if k >= head and not n.endswith("_new")
             and step.program.outputs[k].type.dtype.is_floating_point and len(step.program.outputs[k].type.shape) >= 2]
    params = [k for k, n in enumerate(outs) if k >= head and n.endswith("_new")
              and len(step.program.outputs[k].type.shape) >= 2]
    if fault == "kacc":
        steps = [s for _, s in cp.plan.all_steps() if s.kind == "kernel"
                 and any(n.op == "matmul" for n in s.nodes)]
        s = steps[len(steps) // 2]
        real, real_into = s.run, s.run_into

        def run(env, rt):
            real(env, rt)
            env[s.out] = env[s.out].to(torch.bfloat16).to(env[s.out].dtype)

        def run_into(env, rt, j):
            real_into(env, rt, j)
            env[s.out] = env[s.out].to(torch.bfloat16).to(env[s.out].dtype)
        s.run, s.run_into = run, run_into
        return {"step": s.name}
    k = (params if fault == "elem_w" else state or params)[0]
    orig = cp.plan.run

    def corrupt(*a, **kw):
        res = orig(*a, **kw)
        t = res[k]
        if fault in ("elem", "elem_w", "elem_rms"):
            t = t.clone()
            a = t.detach().abs().reshape(-1)
            # elem, elem_w: the element of largest magnitude; elem_rms: the one nearest the rms
            i = int(a.argmax()) if fault != "elem_rms" else int((a - a.pow(2).mean().sqrt()).abs().argmin())
            t.view(-1)[i] = t.view(-1)[i] * 1.01
        elif fault == "bf16":
            t = t.to(torch.bfloat16).to(t.dtype)
        elif fault == "f16":
            t = t.to(torch.float16).to(t.dtype)
        else:
            raise SystemExit(f"unknown fault {fault!r}")
        res[k] = t
        return res
    cp.plan.run = corrupt
    return {"output": outs[k]}


def one(args) -> dict:
    from truestar import compile_cache as CC
    from truestar.compiler import compile_program
    from truestar.compiler.runtime import ProgramMismatchError
    # every case is verified afresh: a program record from an earlier verified call on the same inputs
    # would replay it (and a fault that leaves the output bits alone would not even be looked at);
    # kernel binaries stay cached
    CC.verify_key = lambda *a, **k: None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rec = {"model": args.model, "batch": args.batch, "seed": args.seed, "opt": args.opt,
           "device": args.device, "fault": args.fault}
    t0 = time.perf_counter()
    step, x, y = build(args.model, args.batch, args.seed, args.opt)
    cp = compile_program(step.program, args.device, "float32")
    rec["compile_s"] = round(time.perf_counter() - t0, 1)
    where = install_fault(cp, step, args.fault)
    if where:
        rec["fault_at"] = where
    ins = inputs_of(step, x, y, args.device)
    names = [v.name for v in step.program.inputs]
    upd = {names.index(n): 3 + j for j, n in enumerate(step.carried)}
    t0 = time.perf_counter()
    try:
        cp(ins, update=upd)
        rec["verdict"] = "passed"
    except ProgramMismatchError as e:
        rec["verdict"] = "refused"
        rec["stage"] = e.stage
        rec["value"] = e.value
        rec["error"] = e.error
        rec["tolerance"] = e.tolerance
        rec["near_ties"] = len(e.near_ties)
        rec["message"] = str(e)[:4000]
    rec["first_call_s"] = round(time.perf_counter() - t0, 1)
    for k in ("derived_accepts", "conditioning", "noise_accepts", "tie_accepts"):
        v = getattr(cp, k, None)
        if v:
            rec[k] = [{a: (b if not isinstance(b, float) else float(f"{b:.4g}")) for a, b in d.items()
                       if not isinstance(b, (list, dict)) or a in ("via_outputs",)} for d in v][:20]
            rec[k + "_n"] = len(v)
    rec["max_error"] = getattr(cp, "max_error", None)
    rows = getattr(cp, "noise_bounds", None) or []
    fl = [r for r in rows if r.get("bar")]
    if fl:
        # the measured margin behind NOISE_FACTOR: compiled error over the float32 evaluation's error
        ratios = [r["error"] / r["float32_error"] for r in fl if r.get("float32_error", 0) > 0]
        rec["noise_ratio_max"] = max(ratios) if ratios else None
        rec["error_over_bar_max"] = max(r["error"] / r["bar"] for r in fl)
        worst = max(fl, key=lambda r: r["error"] / r["bar"])
        rec["closest"] = {k: worst[k] for k in ("output", "error", "bar", "float32_error", "level")}
    rec["near_ties_adjudicated"] = sum(f["count"] for f in getattr(cp, "near_ties", []) or [])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lm", choices=["lm", "mlp"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opt", default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fault", default="none")
    ap.add_argument("--sweep", default="", help="model:batch,batch;model:batch ... (one process per case)")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--opts", default="sgd")
    ap.add_argument("--faults", default="none")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if not args.sweep:
        rec = one(args)
        line = json.dumps(rec)
        print(line, flush=True)
        if args.json:
            with open(args.json, "a") as f:
                f.write(line + "\n")
        return
    cases = []
    for part in args.sweep.split(";"):
        m, bs = part.split(":")
        for b in bs.split(","):
            for s in args.seeds.split(","):
                for o in args.opts.split(","):
                    for fl in args.faults.split(","):
                        cases.append((m, b, s, o, fl))
    for m, b, s, o, fl in cases:
        cmd = [sys.executable, os.path.abspath(__file__), "--model", m, "--batch", b, "--seed", s, "--opt", o,
               "--device", args.device, "--fault", fl] + (["--json", args.json] if args.json else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode != 0:
            err = (r.stderr.strip().splitlines() or ["?"])[-1]
            rec = {"model": m, "batch": int(b), "seed": int(s), "opt": o, "fault": fl, "verdict": "crashed",
                   "message": err[:500]}
            print(json.dumps(rec), flush=True)
            if args.json:
                with open(args.json, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        else:
            print(tail, flush=True)


if __name__ == "__main__":
    main()
