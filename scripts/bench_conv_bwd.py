"""resnet18's convolution gradients per layer: Truestar's native kernels (compiler/conv_bwd.py) against
cuDNN (default, benchmark and deterministic modes) and Truestar's kernel rule lowering
(conv_rules.py, compiled with TRUESTAR_NATIVE_CONV_GRAD=0).

    PYTHONPATH=src python scripts/bench_conv_bwd.py --batch 16 --modes fp32,tf32,bf16
    PYTHONPATH=src python scripts/bench_conv_bwd.py --batch 16 --modes fp32 --sweep      # tile candidates
    PYTHONPATH=src python scripts/bench_conv_bwd.py --batch 16 --ir                      # add the IR lowering

Shapes: every distinct convolution of torchvision's resnet18 at 224 x 224 (the stem has no input
gradient). Modes: fp32 (IEEE float32 on every side, cuDNN TF32 off), tf32 (TF32 on every side),
bf16 (operands in bfloat16, float32 accumulation on every side).

cuDNN sides call ``torch.ops.aten.convolution_backward`` with one output asked for:
``cudnn`` = PyTorch defaults (benchmark off, nondeterministic algorithms allowed),
``cudnn_bench`` = benchmark on (cuDNN times its algorithms and keeps the fastest),
``cudnn_det`` = deterministic on with benchmark on (the fastest deterministic algorithm).

Timing: one process, one GPU. Each round warms every side for about 0.5 s, then runs the sides in a
shuffled order, ``--reps`` calls each, every call timed with its own CUDA events; median and the
spread (25th to 75th percentile) over all rounds. TFLOPS = 2 x outputs x sum length / time.

Verification: each side's result against float64 (torch on the GPU in float64): max abs error over
max abs reference. Bitwise determinism: two calls of the native kernel compared with torch.equal.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec as BS  # noqa: E402  (bench gate: per case preflight)

from truestar.compiler import conv_bwd as CB  # noqa: E402

# (name, Cin, Cout, k, stride, pad, H in, count in resnet18)
LAYERS = [
    ("stem7x7s2", 3, 64, 7, 2, 3, 224, 1),
    ("l1_3x3", 64, 64, 3, 1, 1, 56, 4),
    ("l2_3x3s2", 64, 128, 3, 2, 1, 56, 1),
    ("l2_1x1s2", 64, 128, 1, 2, 0, 56, 1),
    ("l2_3x3", 128, 128, 3, 1, 1, 28, 3),
    ("l3_3x3s2", 128, 256, 3, 2, 1, 28, 1),
    ("l3_1x1s2", 128, 256, 1, 2, 0, 28, 1),
    ("l3_3x3", 256, 256, 3, 1, 1, 14, 3),
    ("l4_3x3s2", 256, 512, 3, 2, 1, 14, 1),
    ("l4_1x1s2", 256, 512, 1, 2, 0, 14, 1),
    ("l4_3x3", 512, 512, 3, 1, 1, 7, 3),
]

WG_CANDIDATES = [(64, 64, 16, 4, 3), (64, 64, 32, 4, 3), (128, 64, 16, 4, 3), (64, 128, 16, 4, 3),
                 (128, 128, 16, 8, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 128, 32, 8, 2),
                 (32, 64, 32, 4, 3), (64, 32, 32, 4, 3), (128, 64, 32, 8, 3), (64, 64, 64, 4, 2)]
DG_CANDIDATES = WG_CANDIDATES
# larger register tiles for the float32 FMA path (more multiply adds per shared memory read)
FMA_CANDIDATES = [(128, 128, 8, 8, 2), (128, 64, 8, 4, 3), (64, 128, 8, 4, 3), (128, 128, 16, 8, 2),
                  (128, 64, 16, 8, 3), (64, 128, 16, 8, 3), (256, 64, 8, 8, 2), (64, 256, 8, 8, 2),
                  (128, 32, 16, 4, 3), (32, 128, 16, 4, 3), (128, 128, 32, 8, 2), (64, 64, 8, 2, 3)]


def flags(mode, bench=False, det=False):
    torch.backends.cudnn.allow_tf32 = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
    torch.backends.cudnn.benchmark = bench
    torch.backends.cudnn.deterministic = det


def cudnn_side(kind, mode, x, g, w, geo, bench, det):
    s, p = geo

    def f():
        flags(mode, bench, det)
        mask = [False, True, False] if kind == "wgrad" else [True, False, False]
        r = torch.ops.aten.convolution_backward(g, x, w, None, [s, s], [p, p], [1, 1], False, [0, 0], 1, mask)
        return r[1] if kind == "wgrad" else r[0]
    return f


def native_side(kind, mode, x, g, w, geo, tiles=None, impl="fwd"):
    s, p = geo
    tf32 = mode == "tf32"
    if kind == "wgrad":
        return lambda: CB.conv_weight_grad(x, g, w.shape[2:], s, p, 1, tf32=tf32, tiles=tiles)
    return lambda: CB.conv_input_grad(g, w, x.shape[2:], s, p, 1, tf32=tf32, tiles=tiles, impl=impl)


def fwd_candidates(mode, layer, small=False):
    """Forward convolution input gradient sweep: (BM, BN, BK, warps, stages, pair, across, cl)."""
    name, C, O, k, s, p, H, _ = layer
    if mode == "bf16":
        base = [(64, 64, 32, 4, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (128, 128, 32, 8, 3),
                (64, 64, 64, 4, 3), (128, 64, 64, 4, 3), (64, 128, 64, 4, 3), (32, 64, 32, 4, 4)]
    elif mode == "tf32":
        base = [(64, 64, 16, 4, 3), (64, 64, 32, 4, 3), (128, 64, 16, 4, 3), (64, 128, 16, 4, 3),
                (128, 128, 16, 8, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (32, 64, 32, 4, 3)]
    else:
        base = [(64, 64, 16, 4, 3), (64, 64, 32, 4, 3), (128, 64, 16, 4, 3), (64, 128, 16, 4, 3),
                (128, 128, 16, 8, 2), (128, 128, 32, 8, 2), (64, 64, 64, 4, 2), (32, 128, 16, 4, 3)]   # BK 8: no dot on sm_120
    if small:     # the table's tile only, every flag
        key = (C, O, k, k, s, H, H)
        dt = torch.bfloat16 if mode == "bf16" else torch.float32
        base = [CB.fwd_dgrad_config(dt, mode == "tf32", key, k, s)[:5]]
    flags = [(False, False)]
    if s == 2:
        flags.append((True, False))
    if H // s <= 14:
        flags.append((False, True))
    return [tuple(t) + f + (cl,) for t in base for f in flags for cl in (False, True)]


def ir_side(kind, mode, x, g, w, geo):
    from truestar.compiler import compile_program
    from truestar.ir.core import Builder
    s, p = geo
    b = Builder(f"{kind}")
    dt = {"fp32": "float32", "tf32": "float32", "bf16": "bfloat16"}[mode]
    if kind == "wgrad":
        xi = b.input("x", torch.float32, tuple(x.shape))
        gi = b.input("g", torch.float32, tuple(g.shape))
        prog = b.build([b.op("conv2d_weight_grad", xi, gi, kernel_size=list(w.shape[2:]), stride=s, padding=p,
                             dilation=1, groups=1)])
        args = [x, g]
    else:
        gi = b.input("g", torch.float32, tuple(g.shape))
        wi = b.input("w", torch.float32, tuple(w.shape))
        prog = b.build([b.op("conv2d_input_grad", gi, wi, input_size=list(x.shape[2:]), stride=s, padding=p,
                             dilation=1, groups=1)])
        args = [g, w]
    old = os.environ.get("TRUESTAR_NATIVE_CONV_GRAD")
    os.environ["TRUESTAR_NATIVE_CONV_GRAD"] = "0"      # the kernel rule lowering (conv_rules.py)
    try:
        cp = compile_program(prog, "cuda", dt, allow_tf32=(mode == "tf32"))
        cp(list(args))
    finally:
        if old is None:
            os.environ.pop("TRUESTAR_NATIVE_CONV_GRAD")
        else:
            os.environ["TRUESTAR_NATIVE_CONV_GRAD"] = old
    assert not cp.report.library, "the IR side must not run the native kernel"
    return lambda: cp(list(args))[0]


def time_sides(sides, rounds, reps, raw=None):
    """{side: (median, 25th, 75th percentile)} in ms; with ``raw`` (a dict) it also fills
    {side: [[ms of each call in round 0], [round 1], ...]} (the truestar_bench_stop.Row raw layout)."""
    times = {k: [] for k in sides}
    if raw is not None:
        raw.update({k: [] for k in sides})
    names = list(sides)
    for _ in range(rounds):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.5:
            for k in names:
                sides[k]()
        torch.cuda.synchronize()
        random.shuffle(names)
        for k in names:
            this = []
            for _ in range(reps):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                sides[k]()
                b.record()
                b.synchronize()
                this.append(a.elapsed_time(b))
            times[k] += this
            if raw is not None:
                raw[k].append(this)
    out = {}
    for k, ts in times.items():
        ts = sorted(ts)
        q = lambda f: ts[min(len(ts) - 1, int(f * len(ts)))]  # noqa: E731
        out[k] = (statistics.median(ts), q(0.25), q(0.75))
    return out


def make(layer, batch, mode, dev="cuda"):
    name, C, O, k, s, p, H, _ = layer
    OH = (H + 2 * p - k) // s + 1
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(batch, C, H, H, generator=gen)
    g = torch.randn(batch, O, OH, OH, generator=gen)
    w = torch.randn(O, C, k, k, generator=gen) / (C * k * k) ** 0.5
    dt = torch.bfloat16 if mode == "bf16" else torch.float32
    return x.to(dev, dt), g.to(dev, dt), w.to(dev, dt), (s, p)


def truth(kind, x, g, w, geo):
    s, p = geo
    xd, gd, wd = (t.double() for t in (x, g, w))
    mask = [False, True, False] if kind == "wgrad" else [True, False, False]
    r = torch.ops.aten.convolution_backward(gd, xd, wd, None, [s, s], [p, p], [1, 1], False, [0, 0], 1, mask)
    return r[1] if kind == "wgrad" else r[0]


def err(out, ref):
    return float((out.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30))


def flops(kind, x, g, w):
    N, C, H, W = x.shape
    _, O, OH, OW = g.shape
    taps = w.shape[2] * w.shape[3]
    s = H // OH if kind == "dgrad" else 1
    if kind == "wgrad":
        return 2.0 * O * C * taps * N * OH * OW
    return 2.0 * N * C * H * W * O * taps / (s * s)   # the useful terms (exact divisions only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--modes", default="fp32,tf32,bf16")
    ap.add_argument("--kinds", default="wgrad,dgrad")
    ap.add_argument("--layers", default="")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--fma", action="store_true", help="sweep also the large register tiles")
    ap.add_argument("--base", action="store_true", help="add the native kernel on the one tile per dtype (before the layer table)")
    ap.add_argument("--ir", action="store_true")
    ap.add_argument("--across", action="store_true", help="add the input gradient tiled across images")
    ap.add_argument("--impl", default="fwd", choices=["fwd", "residue"],
                    help="input gradient kernel swept (--sweep): the forward convolution one or the residue one")
    ap.add_argument("--small", action="store_true", help="input gradient sweep: the table tile with every flag only")
    ap.add_argument("--chunks", default="", help="weight gradient sweep: also fixed chunks of these image counts")
    ap.add_argument("--residue", action="store_true", help="add the residue input gradient kernel as a side")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    random.seed(0)
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                      "cudnn": torch.backends.cudnn.version()}), flush=True)
    rows = []
    layers = [l for l in LAYERS if not a.layers or l[0] in a.layers.split(",")]
    for mode in a.modes.split(","):
        for kind in a.kinds.split(","):
            for layer in layers:
                if kind == "dgrad" and layer[0].startswith("stem"):
                    continue
                x, g, w, geo = make(layer, a.batch, mode)
                ref = truth(kind, x, g, w, geo)
                fl = flops(kind, x, g, w)
                if a.sweep:
                    sides = {}
                    t0 = time.perf_counter()
                    cands = list(WG_CANDIDATES if kind == "wgrad" else DG_CANDIDATES)
                    if kind == "dgrad" and a.impl == "fwd":
                        cands = fwd_candidates(mode, layer, a.small)
                    elif kind == "wgrad" and a.small:
                        cands = []
                    elif a.fma:
                        cands += [t for t in FMA_CANDIDATES if t not in cands]
                    for t in cands:
                        f = native_side(kind, mode, x, g, w, geo, t, impl=a.impl)
                        try:
                            e = err(f(), ref)
                        except Exception as ex:  # noqa: BLE001  (a tile that does not fit shared memory)
                            print(json.dumps({"layer": layer[0], "tiles": t, "error": str(ex)[:120]}), flush=True)
                            continue
                        sides[str(t)] = f
                    if kind == "wgrad" and a.chunks:     # fixed chunks of m images on the table tile
                        key = (layer[1], layer[2], layer[3], layer[3], layer[4], g.shape[2], g.shape[3])
                        tt = CB.wgrad_tiles(x.dtype, mode == "tf32", key)
                        sides["table"] = native_side(kind, mode, x, g, w, geo)
                        for m in [int(v) for v in a.chunks.split(",")]:
                            f = (lambda tt=tt, m=m: CB.conv_weight_grad(x, g, w.shape[2:], geo[0], geo[1], 1,
                                                                        tf32=mode == "tf32", tiles=tt, chunk_images=m))
                            err(f(), ref)
                            sides[f"{tt}|m{m}"] = f
                    t1 = time.perf_counter()
                    if kind == "dgrad" and a.impl == "fwd":
                        sides["residue_default"] = native_side(kind, mode, x, g, w, geo, impl="residue")
                    sides["cudnn"] = cudnn_side(kind, mode, x, g, w, geo, False, False)
                    sides["cudnn_bench"] = cudnn_side(kind, mode, x, g, w, geo, True, False)
                    pre = BS.gate_case(f"{mode} {kind} {layer[0]} sweep", tf32=mode == "tf32")
                    raw = {}
                    res = time_sides(sides, 3, 5, raw=raw)
                    gate = {} if pre is None else {"preflight": pre, "precision_state": BS.precision_state()}
                    gate.update(raw=raw, raw_unit="ms")
                    resid = res.pop("residue_default", (float("nan"),))[0]
                    flags("fp32")
                    cud = min(res.pop("cudnn")[0], res.pop("cudnn_bench")[0])
                    best = min(res, key=lambda k: res[k][0])
                    row = {"mode": mode, "kind": kind, "layer": layer[0], "best": best,
                           "best_ms": round(res[best][0], 4), "cudnn_best_ms": round(cud, 4),
                           "default_ms": round(res.get(str(CB.wgrad_tiles(x.dtype, mode == "tf32") if kind == "wgrad"
                                                           else (CB.fwd_dgrad_config(x.dtype, mode == "tf32", (layer[1], layer[2], layer[3], layer[3], layer[4], layer[6], layer[6]), layer[3], layer[4]) if a.impl == "fwd" else CB.dgrad_tiles(x.dtype, mode == "tf32"))),
                                                       (float("nan"),))[0], 4),
                           "residue_default_ms": round(resid, 4),
                           "compile_s": round(t1 - t0, 1), "timed_s": round(time.perf_counter() - t1, 1),
                           "all": {k: round(v[0], 4) for k, v in sorted(res.items(), key=lambda kv: kv[1][0])},
                           **gate}
                    print(json.dumps(row), flush=True)
                    rows.append(row)
                    continue
                sides = {"truestar": native_side(kind, mode, x, g, w, geo),
                         **({"truestar_base": native_side(kind, mode, x, g, w, geo,
                                                          CB._TILES[CB._kind(x.dtype, mode == "tf32")])}
                            if a.base else {}),
                         **({"truestar_across": (lambda: CB.conv_input_grad(g, w, x.shape[2:], geo[0], geo[1], 1,
                                                                            tf32=mode == "tf32", across=True))}
                            if kind == "dgrad" and a.across else {}),
                         **({"truestar_residue": native_side(kind, mode, x, g, w, geo, impl="residue")}
                            if kind == "dgrad" and a.residue else {}),
                         "cudnn": cudnn_side(kind, mode, x, g, w, geo, False, False),
                         "cudnn_bench": cudnn_side(kind, mode, x, g, w, geo, True, False),
                         "cudnn_det": cudnn_side(kind, mode, x, g, w, geo, True, True)}
                if a.ir:
                    try:
                        sides["truestar_ir"] = ir_side(kind, mode, x, g, w, geo)
                    except Exception as ex:  # noqa: BLE001
                        print(json.dumps({"layer": layer[0], "ir_error": str(ex)[:300]}), flush=True)
                errs = {k: err(f(), ref) for k, f in sides.items()}
                o1 = sides["truestar"]().clone()
                o2 = sides["truestar"]()
                same_as_base = bool(torch.equal(o1, sides["truestar_base"]())) if a.base else None
                same_as_res = bool(torch.equal(o1, sides["truestar_residue"]())) if "truestar_residue" in sides else None
                pre = BS.gate_case(f"{mode} {kind} {layer[0]}", tf32=mode == "tf32")
                raw = {}
                res = time_sides(sides, a.rounds, a.reps, raw=raw)
                gate = {} if pre is None else {"preflight": pre, "precision_state": BS.precision_state()}
                gate.update(raw=raw, raw_unit="ms")
                flags("fp32")
                row = {"mode": mode, "kind": kind, "layer": layer[0], "count": layer[7], "batch": a.batch,
                       "bitwise_repeat": bool(torch.equal(o1, o2)), "bitwise_vs_base": same_as_base,
                       "bitwise_vs_residue": same_as_res,
                       "ms": {k: [round(v, 4) for v in res[k]] for k in res},
                       "tflops": {k: round(fl / res[k][0] / 1e9, 2) for k in res},
                       "err_vs_f64": {k: float(f"{v:.3e}") for k, v in errs.items()},
                       "vs_cudnn": round(res["cudnn"][0] / res["truestar"][0], 2),
                       "vs_cudnn_best": round(min(res["cudnn"][0], res["cudnn_bench"][0]) / res["truestar"][0], 2),
                       "vs_cudnn_det": round(res["cudnn_det"][0] / res["truestar"][0], 2), **gate}
                print(json.dumps(row), flush=True)
                rows.append(row)
    if not a.sweep:
        for mode in a.modes.split(","):
            for kind in a.kinds.split(","):
                rr = [r for r in rows if r["mode"] == mode and r["kind"] == kind]
                if not rr:
                    continue
                tot = {k: round(sum(r["ms"][k][0] * r["count"] for r in rr if k in r["ms"]), 3)
                       for k in rr[0]["ms"]}
                print(json.dumps({"mode": mode, "kind": kind, "weighted_total_ms": tot}), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
