"""Which launch config each kernel of a fair bench workload runs with (Triton tile or cuBLAS LIB).

    PYTHONPATH=src python scripts/gap_configs.py --workload mlp --cfg infer_fp32
"""

import argparse
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fairbench"))
import fb_models as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="mlp")
    ap.add_argument("--cfg", default="infer_fp32")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from truestar import ir
    from truestar.compiler import compile_program
    m64, ins64, _ = M.build(a.workload, a.cfg)
    bf = M.is_bf16(a.cfg)
    dt = torch.bfloat16 if bf else torch.float32
    m32 = copy.deepcopy(m64).float().eval()
    ex = tuple(t.float() for t in ins64)
    prog = ir.import_module(m32, ex, name=a.workload)
    cp = compile_program(prog, "cuda", "bfloat16" if bf else "float32")
    xs = [t.to("cuda", dt) for t in ins64]
    cp(xs)
    from truestar.kernel import tune
    for r in tune.stats.log:
        print("TUNE", {k: r.get(k) for k in ("kernel", "chosen", "triton_ms", "library_ms")})
    cp(xs)
    for _, st in cp.plan.all_steps():
        ck = getattr(st, "ck", None)
        if ck is None:
            continue
        for sig, cfg, src in ck.launch_configs():
            print(f"{st.name[:50]:50} {ck.plan_kind:12} {src:12} {cfg}")
        if os.environ.get("GAP_IR"):
            print(ck.ck.to_text())


if __name__ == "__main__":
    main()
