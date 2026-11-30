"""Where the first call's verification time goes, kernel by kernel (one process, empty caches).

    python scripts/profile_first_call.py --workload resnet18 --device cuda [--batch 32] [--out r.json]
        [--cprofile] [--env K=V ...]

Builds a workload of bench_compile_cold.py (or ``mlp_train``: the fair benchmark's MLP AdamW step
in small), compiles it with a new TRUESTAR_CACHE_DIR, runs the first call and reports, besides the
totals the compiled program keeps (region, end to end, kernel layer checks), for every kernel layer
check: its time, the reference device, the float64 reference run, the size compare, the derived
second measure (the rounded run and the error model runs, docs/TOLERANCE.md) when the size compare
called for it, the magnitude second measure, and the lean test. Nothing is changed: the wrappers
only time the functions the check calls. ``--cprofile`` adds the top functions of the first call.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _timed(mod, name, acc, key):
    orig = getattr(mod, name)

    def w(*a, **k):
        t = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t
            acc[key + "_n"] = acc.get(key + "_n", 0) + 1
    setattr(mod, name, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="resnet18")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--batch", type=int, default=0, help="resnet18 only: batch size (default 2)")
    ap.add_argument("--out")
    ap.add_argument("--cprofile", action="store_true")
    ap.add_argument("--env", nargs="*", default=[])
    a = ap.parse_args()
    for kv in a.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="tsprof_"))
    sys.path.insert(0, HERE)
    import torch
    from truestar import ir
    from truestar.compiler import compile_program
    from truestar.kernel import compiler as kc
    from truestar.kernel import reference as kref
    from truestar.kernel import verify as kv

    acc: dict = {}
    _timed(kref, "run_reference_torch", acc, "ref_torch")
    _timed(kref, "run_reference", acc, "ref_numpy")
    _timed(kc, "_derived_runs", acc, "derived_runs")
    _timed(kv, "check_lean", acc, "lean")
    _timed(kv, "compare", acc, "compare")
    per_kernel = []
    orig_check = kc.CompiledKernel.check

    def check(self, inputs, outs, env=None):
        before = dict(acc)
        t = time.perf_counter()
        try:
            return orig_check(self, inputs, outs, env)
        finally:
            row = {"kernel": self.name, "s": time.perf_counter() - t}
            for k, v in acc.items():
                d = v - before.get(k, 0)
                if d:
                    row[k] = d
            per_kernel.append(row)
    kc.CompiledKernel.check = check

    if a.workload == "mlp_train":
        m, ins, upd = _mlp_train()
        prog = m
    else:
        from bench_compile_cold import build
        m, ins, upd = build(a.workload)
        if a.batch and a.workload == "resnet18":
            g = torch.Generator().manual_seed(7)
            ins = (torch.randn(a.batch, 3, 224, 224, generator=g),)
        prog = ir.import_module(m.eval(), ins, name=a.workload)
    dev = torch.device(a.device)
    xs = [t.to(dev) for t in ins]
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    prof = None
    if a.cprofile:
        import cProfile
        prof = cProfile.Profile()
    sync()
    t1 = time.perf_counter()
    cp = compile_program(prog, a.device, a.dtype)
    t2 = time.perf_counter()
    if prof is not None:
        prof.enable()
    cp(xs, update=upd)
    sync()
    t3 = time.perf_counter()
    res = {"workload": a.workload, "device": a.device, "batch": a.batch or None,
           "compile_s": t2 - t1, "first_call_s": t3 - t2,
           "verify_region_s": cp.region_verify_seconds, "verify_end_to_end_s": cp.end_to_end_verify_seconds,
           "verify_kernel_s": cp.kernel_verify_seconds, "totals": acc,
           "kernels": sorted(per_kernel, key=lambda r: -r["s"])}
    if prof is not None:
        prof.disable()
        import io
        import pstats
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(40)
        res["cprofile"] = s.getvalue()
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(30)
        res["cprofile_tottime"] = s.getvalue()
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    print(text)


def _mlp_train():
    """A small AdamW training step of an MLP as an IR program (the fair benchmark's MLP train row in
    small): returns (program, inputs, update)."""
    import torch
    import torch.nn as nn
    from truestar import ir
    from truestar import train as T
    g = torch.Generator().manual_seed(7)
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(256, 512), nn.GELU(approximate="tanh"), nn.Linear(512, 256))
    x = torch.randn(64, 256, generator=g)
    y = torch.randn(64, 256, generator=g)
    prog = ir.import_module(m, (x,), name="mlp_train")
    st = T.build_train_step(prog, T.MSE(), T.AdamW(1e-3), params=m)
    lst = []
    for i, v in enumerate(st.program.inputs):
        if i == 0:
            lst.append(x)
        elif i == 1:
            lst.append(y)
        elif v.name == "lr":
            lst.append(torch.tensor(1e-3, dtype=torch.float32))
        else:
            lst.append(st.initial[v.name].to(torch.float32) if st.initial[v.name].is_floating_point()
                       else st.initial[v.name])
    n_out = len(st.program.outputs)
    return st.program, lst, {3 + k: 3 + k for k in range(n_out - 3)}


if __name__ == "__main__":
    main()
