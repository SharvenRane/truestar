"""Small Veloformer flow matching training step: Truestar's train_step against the same model and step in
PyTorch eager and torch.compile (forward, backward, AdamW). Rounds interleave the sides
(scripts/truestar_bench_stop.py); prints the median step time per side, the first call seconds
(Truestar: compile plus its float64 first call check) and whether two Truestar runs from the same
start are bitwise equal.

    PYTHONPATH=src python scripts/velo_step_bench.py --batch 16 --size 32 --dim 256 --depth 4 --rounds 12

Timings off the locked PC are PROVISIONAL.
"""

import argparse
import contextlib
import os as _os
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # torch deterministic CUDA matmuls need it set before CUDA starts
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402

import truestar  # noqa: E402
from truestar import Tensor, nn, ops, optim  # noqa: E402


def leaves(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out.update(leaves(v, f"{prefix}{k}."))
        else:
            out[prefix + k] = v
    return out


def unflat(flat):
    out = {}
    for k, v in flat.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out


def _sincos(pos, d, dt):
    om = torch.exp(-math.log(10000.0) * torch.arange(d // 2, device=pos.device, dtype=dt) / (d // 2))
    a = pos.to(dt)[:, None] * om[None]
    return torch.cat([a.sin(), a.cos()], -1)


def torch_velo(net, p, x, t, y):
    """nn.Veloformer written with torch ops (image latents)."""
    D, P, C, H = net.dim, net.patch, net.channels, net.heads
    B = x.shape[0]
    tok = F.conv2d(x, p["embed"]["proj"]["w"].reshape(D, C, P, P), p["embed"]["proj"]["b"], stride=P)
    gh, gw = tok.shape[2:]
    r, c_ = torch.meshgrid(torch.arange(gh, device=x.device), torch.arange(gw, device=x.device), indexing="ij")
    pos = torch.cat([_sincos(r.reshape(-1), D // 2, x.dtype), _sincos(c_.reshape(-1), D // 2, x.dtype)], -1)
    h = tok.flatten(2).transpose(1, 2) + pos[None]
    half = net.freq_dim // 2
    fr = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / half)
    a = (t * 1000.0)[:, None] * fr[None]
    tm = p["time"]
    c = F.linear(F.silu(F.linear(torch.cat([a.cos(), a.sin()], -1), tm["fc1"]["w"], tm["fc1"]["b"])),
                 tm["fc2"]["w"], tm["fc2"]["b"])
    c = c + p["label"]["w"][y]
    for i in range(net.depth):
        q = p[f"block{i}"]
        sh1, sc1, g1, sh2, sc2, g2 = F.linear(F.silu(c), q["ada_w"], q["ada_b"]).chunk(6, -1)
        z = F.layer_norm(h, [D], eps=1e-6) * (1 + sc1[:, None]) + sh1[:, None]
        at = q["attn"]
        qkv = [F.linear(z, at[k]["w"], at[k]["b"]).reshape(B, -1, H, D // H).transpose(1, 2) for k in "qkv"]
        o = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape(B, -1, D)
        h = h + g1[:, None] * F.linear(o, at["o"]["w"], at["o"]["b"])
        z = F.layer_norm(h, [D], eps=1e-6) * (1 + sc2[:, None]) + sh2[:, None]
        m = q["mlp"]
        h = h + g2[:, None] * F.linear(F.gelu(F.linear(z, m["fc1"]["w"], m["fc1"]["b"]), approximate="tanh"),
                                       m["fc2"]["w"], m["fc2"]["b"])
    sh, sc = F.linear(F.silu(c), p["final_ada_w"], p["final_ada_b"]).chunk(2, -1)
    out = F.linear(F.layer_norm(h, [D], eps=1e-6) * (1 + sc[:, None]) + sh[:, None], p["final"]["w"], p["final"]["b"])
    out = out.reshape(B, gh, gw, C, P, P).permute(0, 3, 1, 4, 2, 5)
    return out.reshape(B, C, gh * P, gw * P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--steps", type=int, default=5, help="steps per sample")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compile-mode", default="max-autotune")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-det", action="store_true", help="leave out the deterministic torch sides")
    ap.add_argument("--json")
    a = ap.parse_args()
    dev = a.device
    net = nn.Veloformer(channels=a.channels, dim=a.dim, depth=a.depth, heads=a.heads, patch=2, freq_dim=256, classes=10)
    globals().update(NET=net)

    @truestar.native(seed=7)
    def loss(p: NET.spec, x0: Tensor["B", a.channels, "2*h", "2*w"], y: Tensor["B", "i64"]):
        t = nn.flow_timesteps(x0.shape[0], shift=3.0)
        noise = ops.randn_like(x0)
        xt, v = nn.flow_interpolate(x0, noise, t)
        return nn.mse(NET(p, xt, t, y), v)

    live = {"*ada*": nn.normal(0.02), "final.*": nn.normal(0.02)}
    p0 = net.init(seed=1, rules=live)

    def to(tr):
        return {k: to(v) for k, v in tr.items()} if isinstance(tr, dict) else tr.to(dev)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(a.batch, a.channels, a.size, a.size, generator=g).to(dev)
    y = torch.randint(0, 10, (a.batch,), generator=g).to(dev)
    executor = "cuda" if dev == "cuda" else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)

    # Truestar: first call (compile + float64 first call check), then a second run for the bitwise check
    phase = {}
    t0 = time.perf_counter()
    step = truestar.train_step(loss, optim.AdamW(lr=1e-4), executor=executor)
    ts = step.init(to(p0))
    phase["truestar_build_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ts, r = step(ts, x0, y)
    sync()
    first_call = time.perf_counter() - t0
    ver = step.verification()
    for _ in range(3):
        ts, r = step(ts, x0, y)
    step2 = truestar.train_step(loss, optim.AdamW(lr=1e-4), executor=executor)
    ts2 = step2.init(to(p0))
    for _ in range(4):
        ts2, _ = step2(ts2, x0, y)
    la, lb = leaves(ts.params), leaves(ts2.params)
    bitwise = all(torch.equal(la[k], lb[k]) for k in la)
    print(f"truestar first call {first_call:.1f} s, verified {ver}, bitwise across reruns {bitwise}", flush=True)

    # PyTorch: the same model and step
    params = {k: v.clone().requires_grad_(True) for k, v in leaves(to(p0)).items()}
    topt = torch.optim.AdamW(params.values(), lr=1e-4)

    def torch_step(x0, y):
        tr = unflat(params)
        t = torch.sigmoid(torch.randn(x0.shape[0], device=x0.device))
        t = 3 * t / (1 + 2 * t)
        noise = torch.randn_like(x0)
        tb = t[:, None, None, None]
        xt = (1 - tb) * x0 + tb * noise
        return F.mse_loss(torch_velo(net, tr, xt, t, y), noise - x0)

    def eager():
        topt.zero_grad(set_to_none=True)
        torch_step(x0, y).backward()
        topt.step()

    @contextlib.contextmanager
    def deterministic():
        """torch.use_deterministic_algorithms(True) for one call: torch picks its deterministic attention
        backward and kernels (the owner's 11-28 rule judges attention rows against these)."""
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(prev)

    def eager_det():
        with deterministic():
            eager()

    def grad_bits(fn_loss, det):
        """Gradients of one forward and backward from the same parameters and the same torch seed, twice."""
        outs = []
        for _ in range(2):
            torch.manual_seed(123)
            for v in params.values():
                v.grad = None
            with (deterministic() if det else contextlib.nullcontext()):
                fn_loss(x0, y).backward()
            outs.append([v.grad.clone() for v in params.values()])
        return all(torch.equal(u, w) for u, w in zip(*outs))

    sides = {"truestar": None, "torch_eager": eager}
    torch_bitwise = {"torch_eager": grad_bits(torch_step, False)}
    if not a.no_det:
        sides["torch_eager_det"] = eager_det
        torch_bitwise["torch_eager_det"] = grad_bits(torch_step, True)
    if not a.no_compile and not a.no_det:
        with deterministic():
            comp_det = torch.compile(torch_step, mode=a.compile_mode)

            def compiled_det():
                with deterministic():
                    topt.zero_grad(set_to_none=True)
                    comp_det(x0, y).backward()
                    topt.step()
            t0 = time.perf_counter()
            compiled_det()
            sync()
        phase["torch_compile_det_first_call_s"] = time.perf_counter() - t0
        sides["torch_compile_det"] = compiled_det
        torch_bitwise["torch_compile_det"] = grad_bits(comp_det, True)
    print("torch gradients bitwise across two runs:", torch_bitwise, flush=True)
    if not a.no_compile:
        comp = torch.compile(torch_step, mode=a.compile_mode)

        def compiled():
            topt.zero_grad(set_to_none=True)
            comp(x0, y).backward()
            topt.step()
        t0 = time.perf_counter()
        compiled()
        sync()
        phase["torch_compile_first_call_s"] = time.perf_counter() - t0
        print(f"torch.compile first call {phase['torch_compile_first_call_s']:.1f} s", flush=True)
        sides["torch_compile"] = compiled
    state = {"ts": ts}

    def tstep():
        state["ts"], _ = step(state["ts"], x0, y)
    sides["truestar"] = tstep

    def sample(fn):
        fn()
        sync()
        t0 = time.perf_counter()
        for _ in range(a.steps):
            fn()
        sync()
        return (time.perf_counter() - t0) / a.steps * 1e3
    row = ST.Row(list(sides), truestar=["truestar"], max_rounds=a.rounds)
    for order in row.rounds(seed=1):
        got = {n: sample(sides[n]) for n in order}
        row.add_round(got)
        print("round ms", {n: round(v, 3) for n, v in got.items()}, flush=True)
    times = row.samples()
    med = {n: sorted(v)[len(v) // 2] for n, v in times.items()}
    best = min(v for n, v in med.items() if n != "truestar")
    dets = [v for n, v in med.items() if n.endswith("_det")]
    best_det = min(dets) if dets else None
    out = {"config": vars(a), "median_ms": med, "ratio_vs_best_baseline": best / med["truestar"],
           "ratio_vs_best_deterministic": (best_det / med["truestar"]) if best_det else None,
           "torch_bitwise": torch_bitwise,
           "first_call_s": first_call, "verified": ver, "bitwise": bitwise, "phase_s": phase,
           "stop": row.result(), "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
           "torch": torch.__version__}
    for n, v in med.items():
        print(f"{n:14s} {v:8.3f} ms/step")
    print(f"ratio (best baseline / truestar) {out['ratio_vs_best_baseline']:.3f}")
    if best_det:
        print(f"ratio (best deterministic baseline / truestar) {out['ratio_vs_best_deterministic']:.3f}")
    print("stop", json.dumps(out["stop"], default=str)[:400])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
