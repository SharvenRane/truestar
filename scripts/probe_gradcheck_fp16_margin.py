"""How far the float16 resnet18 gradient check stays from its threshold, per input size and seed.

tests/test_gradcheck.py::test_clean_float16_resnet_reports_clean failed on some CI runners: at
batch 2 and 32 x 32, layer4 sees a 1 x 1 map, so each BatchNorm there normalizes over 2 values, and
a few ReLU inputs that round to the other side of 0 in float16 (near ties, which depend on the
runner's float16 kernels) moved layer4.1.bn2.weight's gradient 12 times past its threshold (TS188).

For each (batch, side, seed) this prints one JSON line: the check's status and codes, the worst
error over threshold of the whole model replay and of any module, and the near ties of the float16
forward: ReLU inputs whose float16 and float64 values differ in sign (flips), and those within 4
float16 ulps of 0 relative to their layer's RMS (the inputs another float16 kernel could flip).

    PYTHONPATH=src python scripts/probe_gradcheck_fp16_margin.py --sizes 2x32,4x64 --seeds 0-7
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch


def _relu_inputs(model, x):
    got = []
    hooks = [m.register_forward_hook(lambda m, a, o: got.append(a[0].detach().double()))
             for m in model.modules() if isinstance(m, torch.nn.ReLU)]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()
    return got


def near_ties(model, x):
    """(sign flips, inputs within 4 float16 ulps of 0 at their layer's scale) of the float16 run."""
    import copy
    m16, m64 = copy.deepcopy(model).half().eval(), copy.deepcopy(model).double().eval()
    # train mode, as grad_check runs it: batch statistics
    m16.train(), m64.train()
    a16 = _relu_inputs(m16, x.half())
    a64 = _relu_inputs(m64, x.double())
    flips = close = 0
    for h, d in zip(a16, a64):
        flips += int(((h > 0) != (d > 0)).sum())
        rms = float(d.pow(2).mean().sqrt()) or 1.0
        close += int((d.abs() < 4 * 2.0 ** -10 * rms).sum())
    return flips, close


def one(batch: int, side: int, seed: int):
    import torchvision
    from truestar.gradcheck import grad_check

    torch.manual_seed(seed)
    model = torchvision.models.resnet18(num_classes=10)
    x = torch.randn(batch, 3, side, side)
    flips, close = near_ties(model, x)
    t0 = time.time()
    rep = grad_check(model.half(), x, backends=["cpu"])
    r = rep.results[0]
    whole = next((l for l in r.layers if l.key.startswith("<model>")), None)
    worst = max((t.ratio for l in r.layers for t in l.tensors), default=0.0)
    return {"batch": batch, "side": side, "seed": seed, "threads": torch.get_num_threads(),
            "capability": torch.backends.cpu.get_cpu_capability(), "status": rep.status,
            "codes": r.codes, "model_ratio": max((t.ratio for t in whole.tensors), default=0.0) if whole else None,
            "worst_ratio": worst, "flips": flips, "near": close, "s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", default="2x32,4x64")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    for s in a.sizes.split(","):
        b, side = (int(v) for v in s.split("x"))
        for seed in seeds:
            print(json.dumps(one(b, side, seed)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
