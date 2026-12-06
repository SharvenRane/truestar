"""Decode (one token from a state) A/B on one GPU: the chunk kernels (the path before 2026-11-27)
against the step kernel ``_la_step`` and the anchored decode (anchored.py: bitwise the whole
sequence call; timed with 7 tail tokens and with 15, where the token completes a chunk and the
boundary state is folded), fla's fused recurrent kernel when fla imports (a baseline only), all
replayed from CUDA graphs, interleaved shuffled rounds,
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

from truestar.linattn import anchored as AN
from truestar.linattn import op as LO
from truestar.linattn import triton_kernels as TK
from truestar.linattn.reference import recurrent

SHAPES = {   # rule, B, H, dk, dv
    "ssd_zoo": ("add", 4, 8, 4, 8),
    "gdn_zoo": ("delta", 4, 4, 8, 8),
    "ssd_real": ("add", 2, 32, 128, 64),
    "gdn_real": ("delta", 2, 16, 128, 128),
    "falcon_h1_zoo": ("add", 4, 128, 256, 16),
    "gdn_64": ("delta", 4, 16, 64, 64),
    "ssd_64": ("add", 4, 16, 64, 64),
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
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    rng = random.Random(0)
    res = {"gpu": torch.cuda.get_device_name()}
    for name in a.shapes.split(","):
        rule, B, H, dk, dv = SHAPES[name]
        gen = torch.Generator().manual_seed(0)
        q = (torch.randn(B, 1, H, dk, generator=gen) / dk ** 0.5).cuda()
        k = torch.nn.functional.normalize(torch.randn(B, 1, H, dk, generator=gen), dim=-1).cuda()
        v = torch.randn(B, 1, H, dv, generator=gen).cuda()
        g = (-torch.rand(B, 1, H, generator=gen) * 0.5).cuda()
        beta = torch.rand(B, 1, H, generator=gen).cuda() if rule == "delta" else None
        s0 = (torch.randn(B, H, dk, dv, generator=gen) * 0.1).cuda()
        o64, S64 = recurrent(*(None if x is None else x.double() for x in (q, k, v, g, beta)), rule=rule,
                             initial_state=s0.double())
        ccfg = TK.config(B, H, dk, dv, deterministic=True)   # strict float32
        scfg = TK.step_config(dk, dv)
        chunk = lambda: TK.forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=ccfg)  # noqa: E731
        step = lambda: TK.step_forward(q, k, v, g, beta, rule=rule, scale=1.0, initial_state=s0, cfg=scfg)  # noqa: E731
        call = lambda: LO.linear_attention(q, k, v, g, beta, rule=rule, initial_state=s0,  # noqa: E731
                                           output_final_state=True)
        anch = {}
        for tail in (7, 15):
            st = AN.AnchoredState(B, H, dk, dv, rule=rule, decay="scalar", device="cuda", initial_state=s0)
            gen2 = torch.Generator().manual_seed(1)
            pre_n = tail - 3       # graphed() runs the call 3 times before it captures
            pre = [torch.randn(B, pre_n, H, d, generator=gen2).cuda() * 0.1 for d in (dk, dk, dv)]
            AN.anchored_step(st, *pre, -torch.rand(B, pre_n, H, generator=gen2).cuda() * 0.5,
                             torch.rand(B, pre_n, H, generator=gen2).cuda() if rule == "delta" else None)
            anch[tail] = (lambda st=st: (AN.anchored_step(st, q, k, v, g, beta), None))
        row = {"err_vs_float64": {}}
        try:
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
            from fla.ops.simple_gla import fused_recurrent_simple_gla
            if rule == "delta":
                fla = lambda: fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, scale=1.0,  # noqa: E731
                                                               initial_state=s0, output_final_state=True)
            else:
                fla = lambda: fused_recurrent_simple_gla(q, k, v, g=g, scale=1.0,  # noqa: E731
                                                         initial_state=s0, output_final_state=True)
            fla()
        except Exception as e:   # noqa: BLE001
            fla = None
            row["fla"] = f"not run: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
        for n, f in (("chunk", chunk), ("step", step), ("op_call", call)):
            o, S = f()
            sc = max(o64.abs().max().item(), 1e-30)
            row["err_vs_float64"][n] = {"o": (o.double() - o64).abs().max().item() / sc,
                                        "S": (S.double() - S64).abs().max().item() / max(S64.abs().max().item(), 1e-30)}
        o1, S1 = call()
        o2, S2 = call()
        row["op_bitwise_repeat"] = bool(torch.equal(o1, o2) and torch.equal(S1, S2))
        row["op_impl"] = LO.last_call()["config"]
        comp = None
        if a.compile:   # the one step recurrence in PyTorch (float32) under torch.compile max autotune
            def step_torch(q, k, v, g, beta, s0):
                return recurrent(q, k, v, g, beta, rule=rule, initial_state=s0, dtype=torch.float32)
            try:
                t0 = time.perf_counter()
                cf = torch.compile(step_torch, mode="max-autotune", dynamic=False)
                cf(q, k, v, g, beta, s0)

                def comp(cf=cf):
                    torch.compiler.cudagraph_mark_step_begin()
                    o, S = cf(q, k, v, g, beta, s0)
                    return o.clone(), S.clone()
                o, S = comp()
                row["compile_s"] = round(time.perf_counter() - t0, 1)
                row["err_vs_float64"]["compile_recurrent"] = {
                    "o": (o.double() - o64).abs().max().item() / max(o64.abs().max().item(), 1e-30)}
            except Exception as e:   # noqa: BLE001
                comp = None
                row["compile"] = f"failed: {type(e).__name__}: {str(e).splitlines()[0][:160]}"
        arms = {"chunk_graph": graphed(chunk), "step_graph": graphed(step), "op_call": call,
                "anchored7_graph": graphed(anch[7]), "anchored15_graph": graphed(anch[15]), "anchored7_call": anch[7]}
        if fla is not None:
            arms["fla_graph"] = graphed(fla)
        if comp is not None:
            arms["compile_recurrent"] = comp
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
        row["anchored7_vs_chunk"] = row["us"]["chunk_graph"]["median"] / row["us"]["anchored7_graph"]["median"]
        if fla is not None:
            row["anchored7_vs_fla"] = row["us"]["fla_graph"]["median"] / row["us"]["anchored7_graph"]["median"]
            row["step_vs_fla"] = row["us"]["fla_graph"]["median"] / row["us"]["step_graph"]["median"]
        res[name] = row
        print(name, json.dumps(row), flush=True)
    print("RESULT_JSON", json.dumps(res))


if __name__ == "__main__":
    main()
