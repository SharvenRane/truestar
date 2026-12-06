"""Video DiT import measurements: tiny random Wan 2.1, Wan 2.2 TI2V and LTX-Video (truestar.testing_video,
diffusers configs built in code, nothing downloaded) through ir.import_module in float64: forward error
against PyTorch float64, the worst gradient error against torch.autograd, op count, import seconds, and a
float32 CPU compile's first call check and fallbacks. Run where diffusers is installed."""
import sys
import time

import torch

from truestar import ir
from truestar.ir.autodiff import grad
from truestar.testing_video import VIDEO_FLOW_MODELS, build_video_flow_model


def measure(name):
    m, args = build_video_flow_model(name, 0)
    m64 = m.double()
    a64 = tuple(a.double() if a.is_floating_point() else a for a in args)
    t0 = time.perf_counter()
    prog = ir.import_module(m64, a64)
    t_imp = time.perf_counter() - t0
    got = ir.run(prog, *a64)
    got = got[0] if isinstance(got, (list, tuple)) else got
    with torch.no_grad(), ir.reference.exact_float32_casts():
        want = m64(*a64)
    fwd = ((got - want).abs().max() / want.abs().max()).item()
    sd = m64.state_dict(keep_vars=True)
    names = [v.name for v in prog.params if v.name in sd and isinstance(sd[v.name], torch.nn.Parameter)]
    cot = torch.randn(got.shape, generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    g = ir.run(grad(prog, wrt=names, of=[0], seed="input"), *a64, cot)[len(prog.outputs):]
    m64.zero_grad(set_to_none=True)
    with ir.reference.exact_float32_casts():
        m64(*a64).backward(cot)
    scale = max(sd[n].grad.abs().max().item() for n in names)
    gerr = max((x - sd[n].grad).abs().max().item() for x, n in zip(g, names)) / scale
    from truestar.compiler import compile_program
    cp = compile_program(prog, "cpu", "float32")
    t0 = time.perf_counter()
    cp(list(args))
    t_first = time.perf_counter() - t0
    print(f"{name}: ops {len(prog.nodes)}, params {len(names)}, import {t_imp:.1f} s, forward rel err {fwd:.1e}, "
          f"grad rel err {gerr:.1e}, cpu f32 first call {t_first:.1f} s verified {cp.verified} "
          f"max_error {cp.max_error:.1e} fallbacks {[f['ops'] for f in cp.report.fallbacks]}", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or sorted(VIDEO_FLOW_MODELS):
        measure(n)
