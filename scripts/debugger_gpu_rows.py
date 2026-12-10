"""GPU rows of docs/DEBUGGER.md: splice bisection with a seeded broken CUDA rsqrt at every layer
position, both directions (a CPU recording spliced into a CUDA run, a CUDA recording into a CPU
run), and the cost of NaN and Inf provenance in a CUDA training step against detect_anomaly.

    python scripts/debugger_gpu_rows.py --out rows.json

Same chains and fault as tests/test_debugger_splice.py; same 8 block MLP as the CPU cost row.
"""

import argparse
import json
import math
import platform
import statistics
import time

import torch
from torch import nn

import truestar.recdiff as R
from truestar.recdiff.provenance import NonfiniteWatch
from truestar.recdiff.splice import splice_bisect
from truestar.testing import OpFault


class ISRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        y = self.fc(x)
        return y * torch.rsqrt(1.0 + y * y)


class Chain(nn.Module):
    def __init__(self, n, loud, width=16):
        super().__init__()
        self.layers = nn.ModuleList([ISRU(width) for _ in range(n)])
        self.head = nn.Linear(width, 4)
        with torch.no_grad():
            for layer in self.layers:
                nn.init.normal_(layer.fc.weight, std=2.0 / width ** 0.5)
            self.layers[loud].fc.weight.mul_(100.0)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


def fault(device):
    kw = {"skip_float64": True} if device == "cpu" else {}
    return OpFault("aten.rsqrt.default", device, amount=2.0 ** -7,
                   when=lambda a, k: a[0].dtype == torch.float32 and bool((a[0] >= 1024).any()), **kw)


def sweep(record_on, splice_on):
    rows = []
    for n in (16, 24, 32):
        named, reps, secs = 0, [], []
        for k in range(n):
            torch.manual_seed(0)
            model = Chain(n, k).eval()
            torch.manual_seed(1)
            x = torch.randn(8, 16)
            a = R.record(model, x, device=record_on)
            t0 = time.perf_counter()
            with fault(splice_on):
                rep = splice_bisect(a, model, device=splice_on, drill=True, repro_dir=None)
            if splice_on == "cuda":
                torch.cuda.synchronize()
            secs.append(time.perf_counter() - t0)
            ok = (rep.first is not None and rep.first.layer == f"layers.{k}" and rep.first.kind == "layer"
                  and rep.blamed_op is not None and rep.blamed_op.op == "aten.rsqrt.default")
            named += ok
            reps.append(rep.replays)
        rows.append({"record_on": record_on, "splice_on": splice_on, "L": n, "positions": n,
                     "culprit_and_op_named": named, "replays_min": min(reps),
                     "replays_mean": round(statistics.mean(reps), 2), "replays_max": max(reps),
                     "bound": math.ceil(math.log2(n)) + 4, "seconds_per_search_median": round(statistics.median(secs), 3)})
        print(rows[-1], flush=True)
    return rows


def mlp():
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.LayerNorm(256)) for _ in range(8)],
                         nn.Linear(256, 1)).cuda()


def cost(reps=50):
    import warnings

    m = mlp()
    x = torch.randn(64, 256, device="cuda")

    def step():
        m.zero_grad(set_to_none=True)
        m(x).pow(2).mean().backward()

    def timed(ctx):
        for _ in range(5):
            with ctx():
                step()
        torch.cuda.synchronize()
        out = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with ctx():
                step()
            torch.cuda.synchronize()
            out.append((time.perf_counter() - t0) * 1e3)
        return round(statistics.median(out), 3)

    import contextlib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = timed(contextlib.nullcontext)
        anomaly = timed(torch.autograd.detect_anomaly)
        watch = timed(lambda: NonfiniteWatch(m, backward=True))
    return {"model": "8 x (Linear 256, GELU, LayerNorm) + head, batch 64, one training step", "reps": reps,
            "plain_ms": plain, "detect_anomaly_ms": anomaly, "watch_backward_ms": watch,
            "anomaly_x": round(anomaly / plain, 2), "watch_x": round(watch / plain, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
           "date_utc": time.strftime("%Y-%m-%d", time.gmtime()),
           "splice": sweep("cpu", "cuda") + sweep("cuda", "cpu"), "provenance_cost": cost()}
    print(json.dumps(doc["provenance_cost"]))
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=2)


if __name__ == "__main__":
    main()
