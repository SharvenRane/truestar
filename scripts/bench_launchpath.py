"""Ordinary call host cost at small batch (launchpath, 2026-11-29): the MLP 1024-2048x3-1000 ReLU in
float32 at batch 1, 3 and 64, Truestar with graphs off (every kernel launched by the host on each
call) and with automatic graphs (the default), against PyTorch eager and torch.compile
reduce-overhead.

    PYTHONPATH=src python scripts/bench_launchpath.py --json out.json
    python scripts/bench_launchpath.py --ab BEFORE_TREE,AFTER_TREE --json out.json   # one child per tree

Method: one warm process per tree. Per batch, every side is checked first (Truestar outputs bitwise
against the graphs off call, PyTorch within float32 tolerance of a float64 reference), then rounds
run through the adaptive rule of scripts/truestar_bench_stop.py (rel_precision 0.03, at most
--rounds): each round runs every side in a shuffled order, each warmed 0.2 s and then sampled 3
times (pipelined: G calls then one sync, G sized for about 20 ms). Ratio = baseline / Truestar
time (above 1: Truestar faster). Also reported: the host time per call of the graphs off call and
eager (200 calls issued with no sync inside the timing). Wall seconds per phase are printed.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import truestar_bench_stop as ST  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchspec as BS  # noqa: E402  (bench gate: per case preflight, child refusals)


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
def phase(note, timed=False, warm=None):
    BL = _bl()
    t = time.perf_counter()
    if BL is None:
        yield
    elif timed:
        with BL.timed_region(note, warm=warm):
            yield
    else:
        with BL.cpu_phase(note):
            yield
    print(f"[phase] {note}: {time.perf_counter() - t:.1f} s wall", flush=True)


def small_mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.ReLU(), torch.nn.Linear(2048, 2048),
                               torch.nn.ReLU(), torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
                               torch.nn.Linear(2048, 1000)).eval()


def sample(f, G, n=3):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(G):
            f()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1e6 / G)
    return out


def host_us(f, n=200, reps=15):
    v = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            f()
        v.append((time.perf_counter() - t) * 1e6 / n)
        torch.cuda.synchronize()
    return statistics.median(v)


def run(args):
    from truestar import ir
    from truestar.compiler import compile_program
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = small_mlp()
    m64 = copy.deepcopy(m).double()
    eager = copy.deepcopy(m).float().cuda().eval()
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "tree": os.environ.get("PYTHONPATH", ""),
           "rows": []}
    with phase("import"):
        prog = ir.import_module(m64, (torch.randn(2, 1024, dtype=torch.float64),),
                                dynamic_shapes=({0: torch.export.Dim("B", min=1, max=512)},))
    for batch in [int(b) for b in args.batches.split(",")]:
        _fresh_compile()
        with phase(f"B{batch} compile + verify"):
            auto = compile_program(prog, "cuda", "float32")
            off = compile_program(prog, "cuda", "float32", graphs="off")
            x = torch.randn(batch, 1024, device="cuda")
            want = off([x])[0].clone()
            for _ in range(6):
                assert torch.equal(off([x])[0], want), "graphs off is not bitwise call to call"
                assert torch.equal(auto([x])[0], want), "auto graphs is not bitwise the graphs off call"
            with torch.no_grad():
                ref = m64.cuda()(x.double())
                m64.cpu()

            def eag():
                with torch.no_grad():
                    return eager(x)
            cro = torch.compile(copy.deepcopy(eager), mode="reduce-overhead")

            def c1():
                with torch.no_grad():
                    return cro(x)
            for _ in range(5):
                c1()
            errs = {n: float((f().double() - ref).abs().max() / ref.abs().max())
                    for n, f in (("eager", eag), ("compile_reduce_overhead", c1), ("truestar", lambda: want))}
            assert all(e < 1e-4 for e in errs.values()), errs
        sides = {"eager": eag, "compile_reduce_overhead": c1, "ts_graphs_off": lambda: off([x]),
                 "ts_auto_graph": lambda: auto([x])}
        G = {}
        for n, f in sides.items():
            for _ in range(5):
                f()
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                f()
            torch.cuda.synchronize()
            G[n] = int(min(2000, max(5, round(0.02 / max((time.perf_counter() - t) / 10, 1e-6)))))
        row = ST.Row(list(sides), truestar=["ts_graphs_off", "ts_auto_graph"], max_rounds=args.rounds,
                     label=f"mlp B{batch}", rel_precision=0.03)
        with phase(f"B{batch} timed", timed=True, warm=eag):
            for order in row.rounds(seed=batch):
                got = {}
                for n in order:
                    f = sides[n]
                    t_end = time.perf_counter() + 0.2
                    while time.perf_counter() < t_end:
                        f()
                    got[n] = sample(f, G[n])
                row.add_round(got)
                print(f"  B{batch} round {row.rounds_done()}: " +
                      "  ".join(f"{n} {statistics.median(v):.1f}" for n, v in got.items()), flush=True)
            hosts = {n: host_us(sides[n]) for n in ("eager", "ts_graphs_off")}
        smp = row.samples()
        med = {n: statistics.median(v) for n, v in smp.items()}
        out = row.result()
        print(f"mlp B{batch}: err {errs}; rounds {out['rounds_used']} ({out['stopped']})", flush=True)
        for n in sides:
            print(f"    {n:24} {med[n]:8.2f} us", flush=True)
        for k, p in out["pairs"].items():
            print(f"    ratio {k:48} {p.get('ratio', p.get('point', 0)):.3f}", flush=True)
        print(f"    host per call: eager {hosts['eager']:.1f} us, graphs off {hosts['ts_graphs_off']:.1f} us", flush=True)
        res["rows"].append({"B": batch, "median_us": med, "host_us": hosts, "errs": errs, "stop": out})
    return res


def run_ab(args):
    import subprocess
    BL = _bl()
    out = {}
    for t in args.ab.split(","):
        js = f"{args.json or 'launchpath'}.{os.path.basename(t.rstrip('/'))}.json"
        env = dict(os.environ, PYTHONPATH=os.path.join(t, "src") + os.pathsep + HERE)
        cmd = [sys.executable, os.path.abspath(__file__), "--rounds", str(args.rounds), "--batches", args.batches,
               "--json", js]
        print(f"== tree {t}", flush=True)
        ctx = BL.hand_over(f"launchpath {os.path.basename(t)}") if BL is not None else contextlib.nullcontext()
        with ctx:
            p = subprocess.run(cmd, env=env, timeout=args.timeout)
        BS.check_child(p.returncode, f"tree {t}")
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
        with open(js) as f:
            out[t] = json.load(f)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--batches", default="1,3,64")
    ap.add_argument("--json", default="")
    ap.add_argument("--ab", default="", help="TREE,TREE,...: one child run per tree, in this order")
    ap.add_argument("--timeout", type=int, default=1500, help="seconds per child run")
    args = ap.parse_args(argv)
    if args.ab:
        return run_ab(args)
    res = run(args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
