"""Host cost of a compiled call at small batch (hostpath, 2026-11-28): where the time between a
raw CUDA graph replay and ``cp.graphed()`` / an automatic graph call goes, and the before/after
rows of the graphed() output modes against PyTorch.

    PYTHONPATH=src python scripts/bench_hostpath.py --rows ladder,decode,mlp --json out.json
    PYTHONPATH=src python scripts/bench_hostpath.py --rows profile        # cProfile of one call path

Rows:
  ladder   per call HOST time (calls issued back to back with no sync, 200 per sample, so the GPU
           queue never fills) of each layer of a graphed decode attention call, from the raw
           ``CUDAGraph.replay()`` of its recording up to ``cp(...)``: the differences are the cost
           of each component (input copy launch, flag reads, output slot choice or clone, the
           signature lookup and checks of ``GraphedProgram.__call__``, the automatic graph lookup).
  decode   decode attention (bf16, 16 query heads, 4 KV heads, head dim 128) B1 and B8, 1024 and
           4096 keys: PyTorch SDPA eager, SDPA in a CUDA graph (static buffers), torch.compile
           reduce-overhead, Truestar graphed() outputs static / copy / ring and the automatic graph
           call; per call time pipelined (G calls then one sync) and synced (a sync after every call).
  mlp      MLP 1024-2048x3-1000 ReLU float32 at batch 3 and 64: eager, eager CUDA graph,
           torch.compile reduce-overhead and max-autotune, Truestar automatic graphs, graphed() ring
           and the ordinary call with graphs off.
  profile  cProfile of 3000 calls: graphed() (ring) and the automatic graph call of the B1 1024
           decode attention, the ordinary call (graphs off) and eager of the MLP at batch 3.

Method: every tool in one process; before every sample a 0.3 s warm up; tools in a shuffled order
in each of --rounds rounds (default 25); median, p10, p90. Every Truestar output is compared
bitwise with the ordinary call (graphs off) before timing; PyTorch rows are compared within
bf16 / fp32 tolerance of a float64 reference. Inputs: the same tensors every call (a decode step
writes its query into the same buffer), outputs dropped after each call.
"""

from __future__ import annotations

import argparse
import contextlib
import cProfile
import io
import json
import os
import pstats
import random
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchspec as BS  # noqa: E402  (bench gate: per case preflight, child refusals)

GATE_CASES = []   # inside the bench gate: one preflight record per timed region (benchspec.gate_case)


def _fresh_compile():
    """every case starts from a clean torch.compile state (scripts/bench_compile_state.py),
    before its torch.compile sides are built and outside every timer."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    from bench_compile_state import fresh_compile_state
    fresh_compile_state()


def _bl():
    try:
        import truestar_bench_lock as BL
        return BL
    except Exception:  # noqa: BLE001
        return None


@contextlib.contextmanager
def cpu_phase(note):
    BL = _bl()
    if BL is None:
        yield
        return
    with BL.cpu_phase(note):
        yield


@contextlib.contextmanager
def timed_region(note, warm=None):
    pre = BS.gate_case(note)        # inside the gate: refuses a busy or shared GPU before this case
    if pre is not None:
        GATE_CASES.append({"case": note, "preflight": pre})
    BL = _bl()
    if BL is None:
        yield
        return
    with BL.timed_region(note, warm=warm):
        yield


def q(xs, f):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(f * (len(s) - 1)))))]


def stats(v):
    """Summary of one tool's per round samples (us per call), with the raw samples kept (``raw``: one
    list per round, the truestar_bench_stop.Row layout; here one mean per call per round)."""
    return {"median_us": statistics.median(v), "p10_us": q(v, 0.1), "p90_us": q(v, 0.9), "samples": len(v),
            "raw": [[float(x)] for x in v], "raw_unit": "us"}


def interleaved(tools, rounds, warm_s=0.3, sample_s=0.02, mode="pipelined"):
    """{name: stats in us per call}. mode: pipelined (G calls, one sync), synced (sync after each
    call) or host (200 calls, no sync inside the timing, then a sync outside it)."""
    if mode == "synced":
        tools = {n: (lambda f=f: (f(), torch.cuda.synchronize())) for n, f in tools.items()}
    G = {}
    for n, f in tools.items():
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            f()
        torch.cuda.synchronize()
        est = max((time.perf_counter() - t) / 5, 1e-6)
        G[n] = 200 if mode == "host" else int(min(2000, max(1, round(sample_s / est))))
    out = {n: [] for n in tools}
    names = list(tools)
    rng = random.Random(11)
    for _ in range(rounds):
        rng.shuffle(names)
        for n in names:
            f = tools[n]
            t_end = time.perf_counter() + warm_s
            while time.perf_counter() < t_end:
                f()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(G[n]):
                f()
            if mode != "host":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t
            if mode == "host":
                torch.cuda.synchronize()
            out[n].append(dt * 1e6 / G[n])
    return {n: stats(v) for n, v in out.items()}


# ----------------------------------------------------------------------------- programs


class DecodeAttn(torch.nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)


def decode_program(B, N):
    from truestar import ir
    ex = (torch.randn(B, 16, 1, 128), torch.randn(B, 4, N, 128), torch.randn(B, 4, N, 128))
    return ir.import_module(DecodeAttn(), ex, name="gqa_decode")


def decode_inputs(B, N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(*sh, device="cuda", generator=g).bfloat16()
            for sh in ((B, 16, 1, 128), (B, 4, N, 128), (B, 4, N, 128))]


def small_mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 2048),
                               torch.nn.ReLU(), torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
                               torch.nn.Linear(2048, 1000)).eval()


def torch_graph(fn):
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


def graphed_variants(cp, ins, want):
    """graphed() in each output mode, warmed past adoption and slot recording, bitwise checked."""
    out = {}
    for mode in ("static", "copy", "ring"):
        try:
            gp = cp.graphed(outputs=mode)
        except ValueError:
            continue                  # a tree from before outputs="ring" (the --ab before side)
        for _ in range(8):
            o = gp(ins)
            assert torch.equal(o[0], want), mode
            del o
        out[mode] = gp
    return out


def _entry(gp):
    e = next(iter(gp._entries.values()))
    return e.bound if e.bound is not None else e


# ----------------------------------------------------------------------------- rows


def row_ladder(args, B=1, N=1024):
    from truestar.compiler import compile_program
    with cpu_phase("ladder compile and verify"):
        cp = compile_program(decode_program(B, N), "cuda", "bfloat16")
        off = compile_program(decode_program(B, N), "cuda", "bfloat16", graphs="off")
        ins = decode_inputs(B, N)
        want = off(ins)[0].clone()
        gps = graphed_variants(cp, ins, want)
        for _ in range(4):
            assert torch.equal(cp(ins)[0], want)
        ring = gps.get("ring", gps["copy"])
        e = _entry(ring)
        slot = e.ring[0] if getattr(e, "ring", None) else e
        raw = slot.graph.replay
    tools = {"raw_replay": raw}
    if hasattr(ring, "_launch"):
        tools["launch"] = lambda: ring._launch(slot, ins)
        tools["replay_one_ring"] = lambda: ring._replay_one(e, ins)
    tools.update({"graphed_static": lambda: gps["static"](ins), "graphed_copy": lambda: gps["copy"](ins)})
    if "ring" in gps:
        tools["graphed_ring"] = lambda: ring(ins)
    tools["auto_call"] = lambda: cp(ins)
    res = {}
    with timed_region("ladder", warm=lambda: ring(ins)):
        for mode in ("host", "synced"):
            res[mode] = interleaved(tools, args.rounds, mode=mode)
    for mode, t in res.items():
        print(f"ladder B{B} N{N} {mode} (us per call):", flush=True)
        for n, v in t.items():
            print(f"    {n:18} {v['median_us']:8.2f} [{v['p10_us']:.2f}, {v['p90_us']:.2f}]", flush=True)
    return {"row": "ladder", "B": B, "N": N, "times": res}


def row_decode(args):
    from truestar.compiler import compile_program
    rows = []
    for B, N in ((1, 1024), (1, 4096), (8, 1024), (8, 4096)):
        _fresh_compile()
        with cpu_phase(f"decode B{B} N{N}"):
            cp = compile_program(decode_program(B, N), "cuda", "bfloat16")
            off = compile_program(decode_program(B, N), "cuda", "bfloat16", graphs="off")
            ins = decode_inputs(B, N)
            want = off(ins)[0].clone()
            gps = graphed_variants(cp, ins, want)
            for _ in range(4):
                assert torch.equal(cp(ins)[0], want)
            ref = F.scaled_dot_product_attention(*[t.double() for t in ins], enable_gqa=True)
            sd = lambda: F.scaled_dot_product_attention(*ins, enable_gqa=True)  # noqa: E731
            err = float((sd().double() - ref).abs().max() / ref.abs().max())
            terr = float((want.double() - ref).abs().max() / ref.abs().max())
            sg = torch_graph(sd)
            cs = torch.compile(lambda a, b, c: F.scaled_dot_product_attention(a, b, c, enable_gqa=True),
                               mode="reduce-overhead")
            for _ in range(4):
                cs(*ins)
        tools = {"sdpa_eager": sd, "sdpa_graph": sg, "compile_reduce_overhead": lambda: cs(*ins),
                 "ts_graphed_static": lambda: gps["static"](ins), "ts_graphed_copy": lambda: gps["copy"](ins),
                 "ts_auto": lambda: cp(ins)}
        if "ring" in gps:
            tools["ts_graphed_ring"] = lambda: gps["ring"](ins)
        with timed_region(f"decode B{B} N{N}", warm=sd):
            t = interleaved(tools, args.rounds)
            ts = interleaved(tools, args.rounds, mode="synced")
        row = {"row": "decode", "B": B, "N": N, "err_sdpa": err, "err_truestar": terr, "pipelined": t, "synced": ts}
        print(f"decode B{B} N{N}: err sdpa {err:.2e} truestar {terr:.2e}", flush=True)
        for n in tools:
            print(f"    {n:24} pipelined {t[n]['median_us']:8.2f} us  synced {ts[n]['median_us']:8.2f} us", flush=True)
        rows.append(row)
    return rows


def row_mlp(args):
    import copy as _copy
    from truestar import ir
    from truestar.compiler import compile_program
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = []
    m = small_mlp()
    m64 = _copy.deepcopy(m).double()
    prog = ir.import_module(m64, (torch.randn(2, 1024, dtype=torch.float64),),
                            dynamic_shapes=({0: torch.export.Dim("B", min=1, max=512)},))
    eager = _copy.deepcopy(m).float().cuda().eval()
    for batch in (3, 64):
        _fresh_compile()
        with cpu_phase(f"mlp B{batch}"):
            cp = compile_program(prog, "cuda", "float32")
            off = compile_program(prog, "cuda", "float32", graphs="off")
            x = torch.randn(batch, 1024, device="cuda")
            want = off([x])[0].clone()
            gp = cp.graphed()
            ring_ok = getattr(gp, "outputs", "") == "ring"
            for _ in range(6):
                assert torch.equal(cp([x])[0], want) and torch.equal(gp([x])[0], want)
            assert torch.equal(off([x])[0], want)
            with torch.no_grad():
                ref = m64.cuda()(x.double())
                m64.cpu()

            def eag():
                with torch.no_grad():
                    return eager(x)
            err_e = float((eag().double() - ref).abs().max() / ref.abs().max())
            err_t = float((want.double() - ref).abs().max() / ref.abs().max())
            eg = torch_graph(eag)
            cro = torch.compile(_copy.deepcopy(eager), mode="reduce-overhead")
            cma = torch.compile(_copy.deepcopy(eager), mode="max-autotune")
            with torch.no_grad():
                for _ in range(4):
                    cro(x)
                    cma(x)

            def c1():
                with torch.no_grad():
                    return cro(x)

            def c2():
                with torch.no_grad():
                    return cma(x)
        tools = {"eager": eag, "eager_graph": eg, "compile_reduce_overhead": c1, "compile_max_autotune": c2,
                 "ts_auto": lambda: cp([x]), "ts_graphs_off": lambda: off([x])}
        tools["ts_graphed_ring" if ring_ok else "ts_graphed_copy"] = lambda: gp([x])
        with timed_region(f"mlp B{batch}", warm=eag):
            t = interleaved(tools, args.rounds)
            ts = interleaved(tools, args.rounds, mode="synced")
        print(f"mlp B{batch}: err eager {err_e:.2e} truestar {err_t:.2e}", flush=True)
        for n in tools:
            print(f"    {n:24} pipelined {t[n]['median_us']:8.2f} us  synced {ts[n]['median_us']:8.2f} us", flush=True)
        rows.append({"row": "mlp", "B": batch, "err_eager": err_e, "err_truestar": err_t, "pipelined": t, "synced": ts})
    return rows


def row_profile(args, B=1, N=1024, calls=3000):
    from truestar.compiler import compile_program
    with cpu_phase("profile compile"):
        cp = compile_program(decode_program(B, N), "cuda", "bfloat16")
        ins = decode_inputs(B, N)
        gp = cp.graphed()
        for _ in range(10):
            gp(ins)
        import copy as _copy
        from truestar import ir
        m = small_mlp().double()
        prog = ir.import_module(m, (torch.randn(3, 1024, dtype=torch.float64),))
        off = compile_program(prog, "cuda", "float32", graphs="off")
        x = [torch.randn(3, 1024, device="cuda")]
        for _ in range(3):
            off(x)
        eager = _copy.deepcopy(m).float().cuda()
        torch.cuda.synchronize()
    out = {}

    def eag():
        with torch.no_grad():
            return eager(x[0])
    for name, f in (("graphed_ring", lambda: gp(ins)), ("auto_call", lambda: cp(ins)),
                    ("mlp_b3_graphs_off", lambda: off(x)), ("mlp_b3_eager", eag)):
        pr = cProfile.Profile()
        pr.enable()
        for i in range(calls):
            f()
            if i % 100 == 99:
                torch.cuda.synchronize()
        pr.disable()
        torch.cuda.synchronize()
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(25)
        print(f"profile {name} ({calls} calls):\n{s.getvalue()}", flush=True)
        out[name] = s.getvalue()
    return {"row": "profile", "text": out}


def run_ab(args):
    """Before and after trees alternated: before, after, before, after... (--reps each), every run
    a child process of this script with PYTHONPATH=<tree>/src, the job's GPU claim handed to it."""
    import subprocess
    trees = args.ab.split(",")
    BL = _bl()
    out = {t: [] for t in trees}
    for r in range(args.reps):
        for t in (trees if r % 2 == 0 else trees[::-1]):
            js = f"{args.json or 'hostpath'}.{os.path.basename(t.rstrip('/'))}.{r}.json"
            env = dict(os.environ, PYTHONPATH=os.path.join(t, "src") + os.pathsep + HERE)
            cmd = [sys.executable, os.path.abspath(__file__), "--rows", args.rows, "--rounds", str(args.rounds),
                   "--json", js]
            print(f"== rep {r} tree {t}", flush=True)
            ctx = BL.hand_over(f"hostpath {os.path.basename(t)}") if BL is not None else contextlib.nullcontext()
            with ctx:
                p = subprocess.run(cmd, env=env)
            BS.check_child(p.returncode, f"tree {t} rep {r}")
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, cmd)
            with open(js) as f:
                out[t].append(json.load(f))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="ladder,decode,mlp")
    ap.add_argument("--rounds", type=int, default=25)
    ap.add_argument("--json", default="")
    ap.add_argument("--ab", default="", help="BEFORE_TREE,AFTER_TREE: alternate child runs of the two trees")
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args(argv)
    if args.ab:
        return run_ab(args)
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "rows": []}
    for r in args.rows.split(","):
        got = {"ladder": row_ladder, "decode": row_decode, "mlp": row_mlp, "profile": row_profile}[r](args)
        res["rows"] += got if isinstance(got, list) else [got]
    if GATE_CASES:
        res["gate_cases"] = GATE_CASES
        res["precision_state"] = BS.precision_state()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
