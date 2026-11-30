"""Decode (one token from a state) A/B on one GPU: the chunk kernels (the path before 2026-11-27)
against the step kernel ``_la_step``, both replayed from CUDA graphs, interleaved shuffled rounds,
median over ``--rounds``; plus the whole ``linear_attention`` call without graphs (host cost
included). Every arm's output and final state are compared with the float64 recurrence.

    python scripts/bench_linattn_decode_ab.py --rounds 20
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time

import torch

from truestar.linattn import op as LO
from truestar.linattn import triton_kernels as TK
from truestar.linattn.reference import recurrent

SHAPES = {   # rule, B, H, dk, dv
    "ssd_zoo": ("add", 4, 8, 4, 8),
    "gdn_zoo": ("delta", 4, 4, 8, 8),
    "ssd_real": ("add", 2, 32, 128, 64),
    "gdn_real": ("delta", 2, 16, 128, 128),
    "falcon_h1_zoo": ("add", 4, 128, 256, 16),
}


def graphed(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--warm", type=float, default=0.2)
    a = ap.parse_args()
    rng = random.Random(0)
    res = {"gpu": torch.cuda.get_device_name()}
    for name, (rule, B, H, dk, dv) in SHAPES.items():
        gen = torch.Generator().manual_seed(0)
        q = (torch.randn(B, 1, H, dk, generator=gen) / dk ** 0.5).cuda()
        k = torch.nn.functional.normalize(torch.randn(B, 1, H, dk, generator=gen), dim=-1).cuda()
        v = torch.randn(B, 1, H, dv, generator=gen).cuda()
        g = (-torch.rand(B, 1, H, generator=gen) * 0.5).cuda()
        beta = torch.rand(B, 1, H, generator=gen).cuda() if rule == "delta" else None
        s0 = (torch.randn(B, H, dk, dv, generator=gen) * 0.1).cuda()
        o64, S64 = recurrent(*(None if x is None else x.double() for x in (q, k, v, g, beta)), rule=rule,
                             initial_state=s0.double())
        ccfg = TK.config(B, H, dk, dv, deterministic=True)
        scfg = TK.step_config(dk, dv)
        chunk = lambda: TK.forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=ccfg)  # noqa: E731
        step = lambda: TK.step_forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=scfg)  # noqa: E731
        call = lambda: LO.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0,  # noqa: E731
                                           output_final_state=True)
        row = {"err_vs_float64": {}}
        for n, f in (("chunk", chunk), ("step", step), ("op_call", call)):
            o, S = f()
            sc = max(o64.abs().max().item(), 1e-30)
            row["err_vs_float64"][n] = {"o": (o.double() - o64).abs().max().item() / sc,
                                        "S": (S.double() - S64).abs().max().item() / max(S64.abs().max().item(), 1e-30)}
        o1, S1 = call()
        o2, S2 = call()
        row["op_bitwise_repeat"] = bool(torch.equal(o1, o2) and torch.equal(S1, S2))
        row["op_impl"] = LO.last_call()["config"]
        arms = {"chunk_graph": graphed(chunk), "step_graph": graphed(step), "op_call": call}
        times = {n: [] for n in arms}
        names = list(arms)
        for _ in range(a.rounds):
            rng.shuffle(names)
            for n in names:
                t_end = time.perf_counter() + a.warm
                while time.perf_counter() < t_end:
                    arms[n]()
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(a.inner):
                    arms[n]()
                torch.cuda.synchronize()
                times[n].append(1e6 * (time.perf_counter() - t) / a.inner)
        row["us"] = {n: {"median": statistics.median(ts), "min": min(ts), "max": max(ts)} for n, ts in times.items()}
        row["step_speedup"] = row["us"]["chunk_graph"]["median"] / row["us"]["step_graph"]["median"]
        res[name] = row
        print(name, json.dumps(row), flush=True)
    print("RESULT_JSON", json.dumps(res))


if __name__ == "__main__":
    main()
