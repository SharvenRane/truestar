"""First call of a verified CUDA program: where its region checks run (GPU or CPU) and what they say.

    PYTHONPATH=src python scripts/verifygpu_bench.py --case attn --S 4096 --D 128 [--causal 1] [--step]
    PYTHONPATH=src python scripts/verifygpu_bench.py --case llama94m        (one layer, batch 2)
    PYTHONPATH=src python scripts/verifygpu_bench.py --case resnet18        (batch 2)

Prints one ROW: compile and first call seconds, the region and end to end check seconds, how many
region checks ``compiler.runtime.check_device`` placed on the GPU and on the CPU (and the largest
working set placed on the CPU), and a VERDICTS line: for every ``kernel.verify.compare`` call of the
first call, its name, whether it passed and its error. Run with two source trees (PYTHONPATH) to
compare where checks run before and after a change, and that every verdict is the same.
"""

import argparse
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build(a):
    import torch
    import torch.nn.functional as F
    from truestar import ir
    g = torch.Generator().manual_seed(7)
    if a.case == "attn":
        D, S = a.D, a.S
        H, B = 1024 // D, max(1, 16384 // S)
        dt = torch.bfloat16
        q, k, v, do = (torch.randn(B, H, S, D, generator=g).to("cuda", dt) for _ in range(4))
        causal = bool(a.causal)

        class Attn(torch.nn.Module):
            def forward(self, q_, k_, v_):
                return F.scaled_dot_product_attention(q_, k_, v_, is_causal=causal, scale=D ** -0.5)
        prog = ir.import_module(Attn(), tuple(torch.zeros(q.shape) for _ in range(3)))
        if a.step:
            prog = ir.grad(prog, [x.name for x in prog.inputs], seed="input")
            return prog, [q, k, v, do], None, "bfloat16"
        return prog, [q, k, v], None, "bfloat16"
    import torch.nn as nn
    from truestar import train as T
    import trainverify_bench as TB
    if a.case == "resnet18":
        import torchvision
        m = torchvision.models.resnet18()
        ins = (torch.randn(2, 3, 224, 224, generator=g),)
        target = torch.randint(0, 1000, (2,), generator=g)
        loss = T.CrossEntropy()
    else:
        import bench_train_llama as BLL
        d, layers, heads, ffn, vocab, seq = BLL.PRESETS["94m"]
        m = BLL.Llama(d, 1, heads, ffn, vocab, seq)
        ins = (torch.randint(0, vocab, (2, seq), generator=g),)
        target = ins[0]
        loss = T.CausalLM()
    m32 = copy.deepcopy(m).to(torch.float32).eval()
    prog = ir.import_module(m32, ins, name=a.case)
    st = T.build_train_step(prog, loss, T.AdamW(TB.LR, betas=TB.BETAS, eps=TB.EPS, weight_decay=TB.WD), params=m32)
    lst = []
    for i, n in enumerate(v.name for v in st.program.inputs):
        if i == 0:
            lst.append(ins[0].to("cuda"))
        elif i == 1:
            lst.append(target.to("cuda"))
        elif n == "lr":
            lst.append(torch.tensor(TB.LR, dtype=torch.float32, device="cuda"))
        else:
            t = st.initial[n]
            lst.append(t.to("cuda", torch.float32) if t.is_floating_point() else t.to("cuda"))
    upd = {3 + k: 3 + k for k in range(len(st.program.outputs) - 3)}
    return st.program, lst, upd, "float32"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="attn", choices=["attn", "llama94m", "resnet18"])
    ap.add_argument("--S", type=int, default=4096)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--causal", type=int, default=1)
    ap.add_argument("--step", action="store_true", help="attn: forward and backward as one program")
    a = ap.parse_args()

    import torch
    from truestar.compiler import compile_program
    from truestar.compiler import runtime as R
    from truestar.kernel import verify as V

    place = {"gpu": 0, "cpu": 0, "cpu_max_mb": 0.0, "gpu_max_mb": 0.0}
    cd0 = R.check_device

    def check_device(opts, work, peak_elements, like, tight=False):
        d = cd0(opts, work, peak_elements, like, tight)
        k = "gpu" if d is not None else "cpu"
        if opts.device == "cuda" and like.device.type == "cuda":
            place[k] += 1
            place[k + "_max_mb"] = max(place[k + "_max_mb"], 8 * peak_elements / 2 ** 20)
        return d
    R.check_device = check_device
    verdicts = []
    cmp0 = V.compare

    def compare(name, out, ref, tol, *x, **kw):
        c = cmp0(name, out, ref, tol, *x, **kw)
        verdicts.append([str(name), bool(c.ok), float(c.error), float(c.tol)])
        return c
    V.compare = compare

    prog, xs, upd, dt = build(a)
    t0 = time.perf_counter()
    cp = compile_program(prog, "cuda", dt)
    compile_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    err = ""
    try:
        cp(xs, update=upd) if upd is not None else cp(xs)
        torch.cuda.synchronize()
        ok = True
    except Exception as e:  # noqa: BLE001 (the verdict of the first call is the result)
        ok, err = False, f"{type(e).__name__}: {str(e)[:300]}"
    first = time.perf_counter() - t1
    name = a.case if a.case != "attn" else f"attn{'_step' if a.step else ''}_S{a.S}_D{a.D}_c{a.causal}"
    row = {"case": name, "compile_s": round(compile_s, 2), "first_call_s": round(first, 2), "passed": ok,
           "error": err, "region_s": round(getattr(cp, "region_verify_seconds", 0.0) or 0.0, 2),
           "end_to_end_s": round(getattr(cp, "end_to_end_verify_seconds", 0.0) or 0.0, 2),
           "e2e_device": str(getattr(cp, "end_to_end_device", "")),
           "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
           "gpu_mb_env": os.environ.get("TRUESTAR_VERIFY_GPU_MB"), **place, "compares": len(verdicts)}
    print("ROW " + json.dumps(row), flush=True)
    print("VERDICTS " + json.dumps(verdicts), flush=True)


if __name__ == "__main__":
    main()
