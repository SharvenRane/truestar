"""Time the per kernel checks of a verified first call (the lean test and the size check).

    PYTHONPATH=src python scripts/verifycost_profile.py --model llama --preset 94m --layers 1 --batch 2
    PYTHONPATH=src python scripts/verifycost_profile.py --model resnet18 --batch 2
        [--device cpu] [--json rows.jsonl] [--dump DIR --dump-mb 1500] [--cprofile out.txt]

Builds the training step of scripts/verifycost_bench.py (one layer of the 94M decoder, resnet18,
the small decoder), compiles it, makes the first call and prints one ROW: the first call's wall
seconds and the seconds spent in ``bias.lean_test``, ``verify.compare_numpy`` and
``verify.compare_torch`` (count and total). ``--dump`` saves the arguments of every lean test and
size check call (up to ``--dump-mb``) for scripts/verifycost_corpus.py.
"""

import argparse
import cProfile
import copy
import io
import json
import os
import pstats
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build(a):
    import torch
    import torch.nn as nn
    from truestar import ir, train as T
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
        loss = T.CrossEntropy()
    else:
        import bench_train_llama as BLL
        d, layers, heads, ffn, vocab, seq = BLL.PRESETS[a.preset]
        layers = a.layers or layers
        m = BLL.Llama(d, layers, heads, ffn, vocab, seq)
        ins = (torch.randint(0, vocab, (a.batch, seq), generator=g),)
        target = ins[0]
        loss = T.CausalLM()
    m32 = copy.deepcopy(m).to(torch.float32).eval()
    prog = ir.import_module(m32, ins, name=f"{a.model}_train")
    opt = T.AdamW(TB.LR, betas=TB.BETAS, eps=TB.EPS, weight_decay=TB.WD)
    st = T.build_train_step(prog, loss, opt, params=m32)
    dev = a.device
    lst = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        if i == 0:
            lst.append(ins[0].to(dev))
        elif i == 1:
            lst.append(target.to(dev))
        elif n == "lr":
            lst.append(torch.tensor(TB.LR, dtype=torch.float32, device=dev))
        else:
            t = st.initial[n]
            lst.append(t.to(dev, torch.float32) if t.is_floating_point() else t.to(dev))
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    return st, lst, upd


class Recorder:
    def __init__(self, dump, dump_mb):
        self.t = {}
        self.depth = []
        self.dump, self.left, self.k = dump, dump_mb * 2 ** 20, 0
        if dump:
            os.makedirs(dump, exist_ok=True)

    def wrap(self, mod, attr, kind):
        f0 = getattr(mod, attr)
        rec = self

        def f(*x, **kw):
            nested = bool(rec.depth)        # a check called from inside another timed check
            rec.depth.append(kind)
            t = time.perf_counter()
            try:
                return f0(*x, **kw)
            finally:
                dt = time.perf_counter() - t
                rec.depth.pop()
                if not nested:
                    c = rec.t.setdefault(kind, [0, 0.0])
                    c[0] += 1
                    c[1] += dt
                    rec.save(kind, x, kw)
        setattr(mod, attr, f)

    def save(self, kind, x, kw):
        if not self.dump or self.left <= 0 or kind == "lean_handover":
            return
        import numpy as np
        import torch

        def host(v):
            if isinstance(v, torch.Tensor):
                v = v.detach().cpu()
                return v.numpy() if v.dtype != torch.bfloat16 else v.to(torch.float32).numpy()
            return np.asarray(v)
        out, ref = host(x[1]), host(x[2])
        size = out.nbytes + ref.nbytes
        if size > self.left:
            return
        meta = {"kind": kind, "name": x[0], "args": [a for a in x[3:] if not hasattr(a, "shape") and not
                                                      isinstance(a, (list, tuple))]}
        if kind == "lean":
            meta["groupings"] = [list(g) for g in (kw.get("groupings") if "groupings" in kw else
                                                   (x[5] if len(x) > 5 else None)) or []] or None
        arrs = {"out": out, "ref": ref}
        mag = kw.get("mag", x[5] if kind != "lean" and len(x) > 5 else None)
        if mag is not None:
            arrs["mag"] = host(mag)
            size += arrs["mag"].nbytes
        np.savez(os.path.join(self.dump, f"{self.k:05d}_{kind}.npz"), meta=json.dumps(meta), **arrs)
        self.k += 1
        self.left -= size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama", choices=["llama", "resnet18"])
    ap.add_argument("--preset", default="94m")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json")
    ap.add_argument("--dump")
    ap.add_argument("--dump-mb", type=float, default=1500.0)
    ap.add_argument("--cprofile")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch default)")
    a = ap.parse_args()

    import torch
    from truestar import bias as B
    from truestar.compiler import compile_program
    from truestar.kernel import verify as V

    if a.threads:
        torch.set_num_threads(a.threads)
    rec = Recorder(a.dump, a.dump_mb)
    rec.wrap(B, "lean_test", "lean")
    if hasattr(B, "lean_from_errors"):     # the handover route of check_outputs (after the change)
        rec.wrap(B, "lean_from_errors", "lean_handover")
    rec.wrap(V, "compare_numpy", "compare_numpy")
    rec.wrap(V, "compare_torch", "compare_torch")
    st, lst, upd = build(a)
    t0 = time.perf_counter()
    cp = compile_program(st.program, a.device, "float32")
    compile_s = time.perf_counter() - t0
    prof = cProfile.Profile() if a.cprofile else None
    t1 = time.perf_counter()
    if prof:
        prof.enable()
    out = cp(lst, update=upd)
    if a.device == "cuda":
        torch.cuda.synchronize()
    if prof:
        prof.disable()
    first = time.perf_counter() - t1
    loss = float(out[0].detach().cpu().reshape(-1)[0]) if isinstance(out, (list, tuple)) else None
    name = a.model if a.model != "llama" else f"llama_{a.preset}_L{a.layers or 'all'}"
    row = {"model": name, "batch": a.batch, "device": a.device, "threads": torch.get_num_threads(),
           "compile_s": round(compile_s, 2), "first_call_s": round(first, 2), "loss": loss,
           "region_s": round(getattr(cp, "region_verify_seconds", 0.0) or 0.0, 2),
           "end_to_end_s": round(getattr(cp, "end_to_end_verify_seconds", 0.0) or 0.0, 2),
           **{f"{k}_n": v[0] for k, v in rec.t.items()}, **{f"{k}_s": round(v[1], 2) for k, v in rec.t.items()}}
    print("ROW " + json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    if prof:
        s = io.StringIO()
        ps = pstats.Stats(prof, stream=s).sort_stats("cumulative")
        ps.print_stats(60)
        s.write("\n==== callees of lean_test and compare_numpy\n")
        ps.print_callees("lean_test|compare_numpy")
        with open(a.cprofile, "w", encoding="utf-8") as f:
            f.write(s.getvalue())


if __name__ == "__main__":
    main()
