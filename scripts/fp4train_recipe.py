"""A small end to end FP4 training run that works today (docs/FP4_TRAINING.md).

A 3 layer MLP student (64 -> 256 -> 256 -> 16, GELU, bfloat16 activations, float32 master weights,
AdamW) learns a fixed random teacher's labels. Rows: bf16 (every linear in bfloat16), fp8e
(emulated E4M3, 32 blocks), nvfp4, nvfp4 without the Hadamard rotation, mxfp4, and on CUDA the FP8
tensor core linear (quant/fp8train.py). The output head stays in bfloat16 in every row (the recipe
keeps the last layers in higher precision). Every row sees the same batches. The FP4 rows run twice
and must end with bitwise equal weights; their first step bar verdicts are reported.

    PYTHONPATH=src python scripts/fp4train_recipe.py [--steps 300] [--device cpu|cuda] [--json out.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from typing import Dict, List

import torch
import torch.nn.functional as Fn
from torch import nn

from truestar.quant import fp4train as T

D_IN, D_H, D_OUT, BATCH = 64, 256, 16, 256


class BF16Linear(nn.Module):
    """A linear in the activation dtype (bfloat16), master weight float32."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias

    def forward(self, x):
        return Fn.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype))


def _teacher(dev):
    g = torch.Generator().manual_seed(1234)
    w1 = torch.randn(128, D_IN, generator=g) / math.sqrt(D_IN)
    w2 = torch.randn(D_OUT, 128, generator=g) / math.sqrt(128)
    return w1.to(dev), w2.to(dev)


def _batch(step: int, dev, teacher, n=BATCH):
    g = torch.Generator().manual_seed(10_000 + step)
    x = torch.randn(n, D_IN, generator=g).to(dev)
    w1, w2 = teacher
    y = (torch.tanh(x @ w1.t()) @ w2.t()).argmax(1)
    return x.to(torch.bfloat16), y


def _student(row: str, dev, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(D_IN, D_H), nn.GELU(), nn.Linear(D_H, D_H), nn.GELU(),
                        nn.Linear(D_H, D_OUT)).to(dev)
    body = [0, 2]
    for i in body + [4]:
        lin = net[i]
        if i == 4 or row == "bf16":
            net[i] = BF16Linear(lin)
        elif row == "fp8":
            from truestar.quant import fp8train
            net[i] = fp8train.FP8TrainLinear(lin)
        else:
            fmt, _, opt = row.partition("_")
            net[i] = T.FP4TrainLinear(lin, fmt, seed=seed + 77, layer_id=i,
                                      hadamard=0 if opt == "norht" else 16)
    return net


def run_row(row: str, steps: int, dev) -> Dict:
    T._SEEN.keys.clear()
    teacher = _teacher(dev)
    net = _student(row, dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.0)
    curve: List[float] = []
    bars: Dict[str, float] = {}
    t0 = time.time()
    for s in range(steps):
        x, y = _batch(s, dev, teacher)
        loss = Fn.cross_entropy(net(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
        if s == 0:
            for m in net:
                if isinstance(m, T.FP4TrainLinear):
                    for g, v in m.last_check.items():
                        if isinstance(v, dict):
                            for k in ("kernel_ratio", "format_ratio", "worst_ratio"):
                                bars[k] = max(bars.get(k, 0.0), v[k])
    xe, ye = _batch(99_999, dev, teacher, 2048)
    with torch.no_grad():
        net.eval()
        logits = net(xe).float()
        ev = float(Fn.cross_entropy(logits, ye))
        acc = float((logits.argmax(1) == ye).float().mean())
    h = hashlib.sha256()
    for p in net.parameters():
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return {"row": row, "curve": curve, "eval_loss": ev, "eval_acc": acc, "bars": bars,
            "sha": h.hexdigest()[:16], "seconds": time.time() - t0}


def main(steps: int = 300, device: str = "cpu", out: str = "") -> Dict:
    dev = torch.device(device)
    rows = ["bf16", "fp8e", "nvfp4", "nvfp4_norht", "mxfp4", "mxfp4_norht"]
    if dev.type == "cuda":
        rows.insert(1, "fp8")
    res = {}
    for r in rows:
        try:
            res[r] = run_row(r, steps, dev)
        except Exception as e:                      # the native FP8 row only: a device without it
            if r != "fp8":
                raise
            print(f"fp8 (native FP8 tensor cores) skipped: {type(e).__name__}: {e}")
    rerun = {r: run_row(r, steps, dev)["sha"] for r in ("nvfp4", "mxfp4")}
    base = res["bf16"]
    marks = [0, steps // 4, steps // 2, 3 * steps // 4, steps - 1]

    def avg(c, i, w=10):
        lo = max(0, i - w + 1)
        return sum(c[lo:i + 1]) / (i + 1 - lo)

    print(f"fp4train recipe: {steps} steps, batch {BATCH}, device {device}, torch {torch.__version__}")
    print("row          " + " ".join(f"loss@{m:<4d}" for m in marks) + "  eval   acc    vs_bf16  bar_fmt bar_ker bits")
    for r, v in res.items():
        c = v["curve"]
        bits = "" if r not in rerun else ("EQUAL" if rerun[r] == v["sha"] else "DIFFER")
        b = v["bars"]
        print(f"{r:<12s} " + " ".join(f"{avg(c, m):9.4f}" for m in marks)
              + f"  {v['eval_loss']:.4f} {v['eval_acc']:.3f}  {v['eval_loss'] / base['eval_loss']:6.3f}"
              + (f"   {b['format_ratio']:.3f}   {b['kernel_ratio']:.3f}" if b else "      -       -  ")
              + f" {bits}  ({v['seconds']:.1f} s)")
    summary = {"steps": steps, "device": device, "rows": res, "rerun_sha": rerun}
    if out:
        with open(out, "w") as f:
            json.dump(summary, f)
    return summary


def failures(res: Dict) -> List[str]:
    """What the run must show, as a list of failed conditions (empty = pass): every row learns
    (the last 20 losses average under 0.6 of the first 20), no non finite loss, every quantized row
    within 1.5x of bfloat16's eval loss, every first step bar at most 1, FP4 reruns bitwise equal."""
    out = []
    rows = res["rows"]
    base = rows["bf16"]["eval_loss"]
    for r, v in rows.items():
        c = v["curve"]
        if not all(z == z and abs(z) < 1e9 for z in c):
            out.append(f"{r}: a non finite loss")
            continue
        if sum(c[-20:]) / 20 >= 0.6 * sum(c[:20]) / 20:
            out.append(f"{r}: did not learn")
        if r != "bf16" and v["eval_loss"] >= 1.5 * base:
            out.append(f"{r}: eval loss {v['eval_loss']:.4f} over 1.5x bf16 {base:.4f}")
        b = v["bars"]
        if b and (b["format_ratio"] > 1 or b["kernel_ratio"] > 1):
            out.append(f"{r}: first step bar over 1 ({b})")
    for r, sha in res["rerun_sha"].items():
        if sha != rows[r]["sha"]:
            out.append(f"{r}: rerun weights differ bitwise")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    main(a.steps, a.device, a.json)
