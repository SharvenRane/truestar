"""Pipeline parallel on GPU ranks (``truestar.pipeline_step(..., executor="cuda")``): one stage per rank,
checked bitwise against one GPU running ``train_step(loss, accumulate=micro_batches,
canonical_norm=True)`` on the same compiled executor: every parameter, every optimizer slot, the
loss and the clipping norm of every step.

Two models: "native" (stages written as native functions), whose bitwise verdict is the gate, and
"bridge" (a torch.nn.Sequential cut into stages by the TS680 bridge, parallel/nn_pipeline.py): its
stages run torch's own ops and inherit torch's op determinism, so it must run on every rank but its
bits are reported, not gated. Devices: "cuda" (rank r on cuda:r, NCCL;
needs as many GPUs as stages) or "shared" (every rank on cuda:0 over gloo: one GPU, bitwise only).

    PYTHONPATH=src python scripts/pp_gpu_check.py --device cuda --world 2 --out pp.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # cuBLAS calls of the bridge's torch ops
import torch

ROWS = 24


def _det():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _tree(t):
    return [x for k in sorted(t) for x in _tree(t[k])] if isinstance(t, dict) else [t]


def _to(t, dev):
    return {k: _to(v, dev) for k, v in t.items()} if isinstance(t, dict) else t.to(dev)


def native_model(world, d):
    import truestar
    from truestar import Tensor, nn
    from truestar.parallel.pipeline import boundary
    assert world in (2, 3, 4), "the native model here has 2, 3 or 4 stages"
    first = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 64))
    mid = nn.Sequential(nn.GELU(), nn.Linear(64, 64))
    head = nn.Sequential(nn.GELU(), nn.Linear(64, 3))
    mids = [f"m{i}" for i in range(1, world - 1)]
    spec = {"a": first.spec, **{k: mid.spec for k in mids}, "z": head.spec}
    globals().update(Tensor=Tensor, nn=nn, first=first, mid=mid, head=head, truestar=truestar, boundary=boundary,
             SPEC=spec)

    @truestar.native
    def s_first(p: first.spec, x: Tensor["B", 8]) -> Tensor["B", 64]:
        return boundary(first(p, x))

    @truestar.native
    def s_last(p: head.spec, h: Tensor["B", 64], y: Tensor["B", "i64"]) -> Tensor[()]:
        return nn.cross_entropy(head(p, h), y)
    @truestar.native
    def s_mid(p: mid.spec, h: Tensor["B", 64]) -> Tensor["B", 64]:
        return boundary(mid(p, h))
    globals().update(s_first=s_first, s_mid=s_mid, s_last=s_last)

    # only the chain of this world is decorated: decoration checks the body against SPEC
    if world == 2:
        @truestar.native
        def whole(p: SPEC, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
            return s_last(p["z"], s_first(p["a"], x), y)
    elif world == 3:
        @truestar.native
        def whole(p: SPEC, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
            return s_last(p["z"], s_mid(p["m1"], s_first(p["a"], x)), y)
    else:
        @truestar.native
        def whole(p: SPEC, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
            return s_last(p["z"], s_mid(p["m2"], s_mid(p["m1"], s_first(p["a"], x))), y)
    gen = torch.Generator().manual_seed(5)
    data = [(torch.randn(ROWS, 8, generator=gen), torch.randint(0, 3, (ROWS,), generator=gen)) for _ in range(3)]
    stages = [("a", s_first)] + [(k, s_mid) for k in mids] + [("z", s_last)]
    init = {"a": first.init(seed=0), **{k: mid.init(seed=2 + i) for i, k in enumerate(mids)}, "z": head.init(seed=1)}
    return whole, stages, init, data


def bridge_model(world, d):
    from truestar.parallel.nn_pipeline import sequential_stages
    torch.manual_seed(0)
    if world <= 2:
        m = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.GELU(), torch.nn.LayerNorm(32),
                                torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 3))
    else:
        # two children per stage, each stage with parameters (the bridge cannot cut out a stage that
        # holds none: its parameter structure would be empty, TS1813)
        body = [torch.nn.Linear(6, 32), torch.nn.GELU(), torch.nn.LayerNorm(32), torch.nn.Linear(32, 32),
                torch.nn.Tanh(), torch.nn.Linear(32, 32)]
        for _ in range(world - 3):
            body += [torch.nn.GELU(), torch.nn.Linear(32, 32)]
        m = torch.nn.Sequential(*body, torch.nn.GELU(), torch.nn.Linear(32, 3))
    gen = torch.Generator().manual_seed(3)
    x, y = torch.randn(ROWS, 6, generator=gen), torch.randn(ROWS, 3, generator=gen)
    whole, stages, init = sequential_stages(m, world, [x], y, lambda out, t: ((out - t) ** 2).mean(), directory=d)
    return whole, stages, init, [(x, y)] * 3


MODELS = {"native": native_model, "bridge": bridge_model}


def opt():
    from truestar import optim
    return optim.AdamW(lr=1e-2)


def rank_main(rank, world, init_path, a, d, out):
    import truestar
    from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups
    res = {"rank": rank}
    _det()
    try:
        dev = f"cuda:{rank}" if a.device == "cuda" else "cuda:0"
        backend = "nccl" if a.device == "cuda" else "gloo"
        info = join(rank, world, init_path, device=dev, backend=backend, timeout=600)
        comm = DeviceComm(rank, world, dev, info.backend, make_pipeline_groups(world))
        whole, stages, init, data = MODELS[a.model](world, os.path.join(d, f"src{rank}"))
        step = truestar.pipeline_step(whole, stages, opt(), comm, micro_batches=a.micro, clip=0.05,
                                      executor="cuda", schedule=a.schedule)
        ts = step.init(_to(init, dev))
        res["steps"] = []
        t0 = time.perf_counter()
        for x, y in data:
            batch = (x.to(dev),) if rank == 0 else (y.to(dev),) if rank == world - 1 else ()
            ts, r = step(ts, *batch)
            res["steps"].append([float(r.loss), float(r.grad_norm)])
        res["seconds"] = time.perf_counter() - t0
        w = step.gather_state(ts)
        torch.save({"params": [t.cpu() for t in _tree(w.params)],
                    "opt": {s: [t.cpu() for t in _tree(v)] for s, v in w.opt.items()}},
                   os.path.join(d, f"r{rank}.pt"))
        leave()
    except Exception as exc:  # noqa: BLE001
        import traceback
        res["error"] = f"{type(exc).__name__}: {exc}"[:800] + "\n" + traceback.format_exc()[-2500:]
    with open(os.path.join(d, f"res{rank}.json"), "w") as f:
        json.dump(res, f)
    sys.stdout.flush()
    os._exit(0)


def reference(a, d):
    import truestar
    _det()
    whole, _, init, data = MODELS[a.model](a.world, os.path.join(d, "srcref"))
    step = truestar.train_step(whole, opt(), clip=0.05, executor="cuda", accumulate=a.micro, canonical_norm=True)
    ts = step.init(_to(init, "cuda:0"))
    steps = []
    for x, y in data:
        ts, r = step(ts, x.to("cuda:0"), y.to("cuda:0"))
        steps.append([float(r.loss), float(r.grad_norm)])
    return steps, [t.cpu() for t in _tree(ts.params)], {s: [t.cpu() for t in _tree(v)] for s, v in ts.opt.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=("cuda", "shared"))
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--models", default="native,bridge")
    ap.add_argument("--schedule", default="1f1b", choices=("1f1b", "zero_bubble"))
    ap.add_argument("--out", default="pp_gpu_check.json")
    a = ap.parse_args(argv)
    import torch.multiprocessing as mp
    from truestar.parallel.comm import file_init_method
    report = {"device": a.device, "world": a.world, "micro": a.micro, "schedule": a.schedule,
              "gpu": torch.cuda.get_device_name(0), "gpus": torch.cuda.device_count()}
    for name in a.models.split(","):
        a.model = name
        with tempfile.TemporaryDirectory() as d:
            for r in range(a.world):
                os.makedirs(os.path.join(d, f"src{r}"), exist_ok=True)
            os.makedirs(os.path.join(d, "srcref"), exist_ok=True)
            ps = [mp.get_context("spawn").Process(target=rank_main,
                                                  args=(r, a.world, file_init_method(os.path.join(d, "init")), a, d, None))
                  for r in range(a.world)]
            for p in ps:
                p.start()
            for p in ps:
                p.join(1800)
                if p.is_alive():
                    p.kill()
            ranks = []
            for r in range(a.world):
                try:
                    ranks.append(json.load(open(os.path.join(d, f"res{r}.json"))))
                except OSError:
                    ranks.append({"rank": r, "error": "no result (killed or crashed)"})
            row = {"ranks": ranks}
            if not any("error" in x for x in ranks):
                steps, params, opt_ = reference(a, d)
                got = [torch.load(os.path.join(d, f"r{r}.pt"), weights_only=False) for r in range(a.world)]
                row["reference_steps"] = steps
                row["steps_equal"] = all(x["steps"] == steps for x in ranks)
                row["params_bitwise"] = all(len(g["params"]) == len(params) and
                                            all(torch.equal(u, v) for u, v in zip(g["params"], params)) for g in got)
                row["opt_bitwise"] = all(all(torch.equal(u, v) for u, v in zip(g["opt"][s], opt_[s])) for g in got
                                         for s in opt_)
                row["max_abs_diff"] = max(float((u - v).abs().max()) for u, v in zip(got[0]["params"], params))
            report[name] = row
            print(json.dumps({name: {k: v for k, v in row.items() if k != "ranks"} | {
                "errors": [x.get("error", "")[:300] for x in ranks if "error" in x]}}, default=str), flush=True)
    # the verdict: the native model, which the guarantee covers. A bridged torch module runs torch's own
    # ops inside its stages and inherits their determinism; it is reported, not gated.
    ok = all(isinstance(report.get(n), dict) and report[n].get("params_bitwise") and report[n].get("opt_bitwise")
             and report[n].get("steps_equal") for n in a.models.split(",") if n != "bridge")
    ok = ok and all(isinstance(report.get(n), dict) and "ranks" in report[n]
                    and not any("error" in x for x in report[n]["ranks"]) for n in a.models.split(","))
    summary = {n: [report[n].get(k) for k in ("steps_equal", "params_bitwise", "opt_bitwise", "max_abs_diff")]
               if isinstance(report.get(n), dict) else None for n in a.models.split(",")}
    print("PP_GPU_CHECK", "PASS" if ok else "FAIL", json.dumps(summary), flush=True)
    report["summary"] = summary
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
