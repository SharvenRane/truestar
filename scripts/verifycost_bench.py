"""Cost of the verified first call of a training step: time and peak host and GPU memory, split by
phase (docs/VERIFY_COST.md).

    PYTHONPATH=src python scripts/verifycost_bench.py --model resnet18 --batch 2 [--res 224]
        [--opt adamw] [--device cuda] [--max-rss-gb 4] [--json out.jsonl]
    PYTHONPATH=src python scripts/verifycost_bench.py --model llama --preset 94m --batch 8 --max-rss-gb 28

The workloads are the fair benchmark's (scripts/trainverify_bench.py ``build``) with the batch and
the image size as options. A watchdog thread samples the process's resident set every 50 ms and
ends the process (exit code 3, a ``KILLED`` row) when it exceeds ``--max-rss-gb``, so a run that
would take the machine's memory stops first. Phases: the region checks, the end to end float64
reference, the derivation of the end to end bound (``_derived_verdict``), the cut verdicts. With
``--device cpu`` the program is compiled for the CPU (the server has no GPU).
"""

import argparse
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _watchdog(limit_bytes, peak):
    import psutil
    proc = psutil.Process()

    def loop():
        while True:
            try:
                rss = proc.memory_info().rss
            except Exception:  # noqa: BLE001
                return
            peak[0] = max(peak[0], rss)
            if rss > limit_bytes:
                print("ROW " + json.dumps({"killed": True, "rss_gb": rss / 2 ** 30}), flush=True)
                os._exit(3)
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--opt", default="adamw")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-rss-gb", type=float, default=4.0)
    ap.add_argument("--calls", type=int, default=1, help="calls after the first (not verified)")
    ap.add_argument("--preset", default="small", help="--model llama: a bench_train_llama.py preset")
    ap.add_argument("--json")
    a = ap.parse_args()
    peak = [0]
    _watchdog(int(a.max_rss_gb * 2 ** 30), peak)

    import copy
    import torch
    import torch.nn as nn
    from truestar import ir, train as T
    from truestar import tolerance as TL
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    import trainverify_bench as TB

    g = torch.Generator().manual_seed(1234)
    torch.manual_seed(0)
    if a.model == "resnet18":
        import torchvision
        m = torchvision.models.resnet18()
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.running_mean.normal_(0, 0.1, generator=g)
                    mod.running_var.uniform_(0.5, 1.5, generator=g)
                    mod.weight.uniform_(0.5, 1.5, generator=g)
                    mod.bias.normal_(0, 0.1, generator=g)
        ins = (torch.randn(a.batch, 3, a.res, a.res, generator=g),)
        target = torch.randint(0, 1000, (a.batch,), generator=g)
        m = m.eval()
    elif a.model == "convnet":
        m = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                          nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10)).eval()
        ins = (torch.randn(a.batch, 3, a.res, a.res, generator=g),)
        target = torch.randint(0, 10, (a.batch,), generator=g)
    elif a.model == "llama":   # the decoder of scripts/bench_train_llama.py, causal LM loss
        import bench_train_llama as BL
        d, layers, heads, ffn, vocab, seq = BL.PRESETS[a.preset]
        m = BL.Llama(d, layers, heads, ffn, vocab, seq).eval()
        ins = (torch.randint(0, vocab, (a.batch, seq), generator=g),)
        target = ins[0]
    else:
        m, ins, target = TB.build(a.model)
    dev = a.device
    m32 = copy.deepcopy(m).to(torch.float32).eval()
    prog = ir.import_module(m32, ins, name=f"{a.model}_train")
    loss = T.MSE() if a.model == "tel" else T.CausalLM() if a.model == "llama" else T.CrossEntropy()
    opt = (T.SGD(TB.SGD_LR, momentum=TB.SGD_MOM) if a.opt == "sgd"
           else T.AdamW(TB.LR, betas=TB.BETAS, eps=TB.EPS, weight_decay=TB.WD))
    st = T.build_train_step(prog, loss, opt, params=m32)
    lst = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        if i == 0:
            lst.append(ins[0].to(dev))
        elif i == 1:
            lst.append(target.to(dev) if a.model != "tel" else target.to(dev, torch.float32))
        elif n == "lr":
            lst.append(torch.tensor(TB.SGD_LR if a.opt == "sgd" else TB.LR, dtype=torch.float32, device=dev))
        else:
            t = st.initial[n]
            lst.append(t.to(dev, torch.float32) if t.is_floating_point() else t.to(dev))
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}

    phases = {"iref_run_s": 0.0, "iref_runs": 0, "derive_s": 0.0, "derives": 0, "derived_verdict_s": 0.0,
              "cut_verdict_s": 0.0, "cuts": 0}
    run0, derive0 = R.iref.run, TL.derive

    def run(*x, **k):
        t = time.perf_counter()
        try:
            return run0(*x, **k)
        finally:
            phases["iref_run_s"] += time.perf_counter() - t
            phases["iref_runs"] += 1

    def derive(*x, **k):
        t = time.perf_counter()
        try:
            return derive0(*x, **k)
        finally:
            phases["derive_s"] += time.perf_counter() - t
            phases["derives"] += 1
    R.iref.run, TL.derive = run, derive
    tl_run0 = TL._run
    phases["tl_runs_s"] = []

    def tl_run(*x, **k):
        t = time.perf_counter()
        try:
            return tl_run0(*x, **k)
        finally:
            phases["tl_runs_s"].append(round(time.perf_counter() - t, 2))
    TL._run = tl_run
    CP = R.CompiledProgram
    dv0, cv0 = CP._derived_verdict, CP._cut_verdict

    def dv(self, *x, **k):
        t = time.perf_counter()
        try:
            return dv0(self, *x, **k)
        finally:
            phases["derived_verdict_s"] += time.perf_counter() - t

    def cv(self, *x, **k):
        t = time.perf_counter()
        try:
            return cv0(self, *x, **k)
        finally:
            phases["cut_verdict_s"] += time.perf_counter() - t
            phases["cuts"] += 1
    CP._derived_verdict, CP._cut_verdict = dv, cv

    row = {"model": a.model if a.model != "llama" else f"llama_{a.preset}", "batch": a.batch, "res": a.res,
           "opt": a.opt, "device": dev, "f64": os.environ.get("TRUESTAR_VERIFY_F64", "native"),
           "noise": os.environ.get("TRUESTAR_VERIFY_NOISE", "exact"),
           "verify_device": os.environ.get("TRUESTAR_VERIFY_DEVICE", "auto"),
           "rss_start_gb": None}
    import psutil
    row["rss_start_gb"] = psutil.Process().memory_info().rss / 2 ** 30
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        cp = compile_program(st.program, dev, "float32")
        row["compile_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        cp(lst, update=upd)
        if dev == "cuda":
            torch.cuda.synchronize()
        row["first_call_s"] = time.perf_counter() - t1
        for _ in range(a.calls):
            cp(lst, update=upd)
        row["passed"] = True
        row["derived_accepts"] = len(cp.derived_accepts)
        row["via_cut"] = sum(1 for d in cp.derived_accepts if "via_outputs" in d)
        row["region_s"] = cp.region_verify_seconds
        row["end_to_end_s"] = cp.end_to_end_verify_seconds
        row["e2e_device"] = cp.end_to_end_device
        row["compile_cache"] = cp.compile_cache.get("verify")
        row["derived_unavailable"] = bool(getattr(cp, "derived_unavailable", False))
    except TL.VerifyMemoryError as e:   # [TS1650]: the derivation does not fit this machine
        row["passed"] = False
        row["refusal"] = str(e)[:900]
        row["ts1650"] = True
    except Exception as e:  # noqa: BLE001  the refusal is the result
        lines = [ln.strip() for ln in f"{type(e).__name__}: {e}".splitlines() if ln.strip()]
        row["passed"] = False
        row["refusal"] = " | ".join(lines[:6])[:900]
    row.update(phases)
    row["peak_rss_gb"] = peak[0] / 2 ** 30
    if dev == "cuda":
        row["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    row["total_s"] = time.perf_counter() - t0
    print("ROW " + json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
