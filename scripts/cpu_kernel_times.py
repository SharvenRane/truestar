"""Per kernel CPU time of a scripts/bench_cpu.py case: the numba kernels of one verified call are
recorded (kernel, arrays) and each is timed alone (200 calls), next to the whole call and torch
eager; for finding the kernels that hold a CPU row back.

    PYTHONPATH=src python scripts/cpu_kernel_times.py resnet18 [--threads 2] [--top 15]
"""

import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)
    import numpy as np
    import numba
    import torch
    torch.set_num_threads(a.threads)
    numba.set_num_threads(a.threads)
    import bench_cpu as BC
    from truestar.kernel import compiler as KC
    _, arms, _ = BC.CASES[a.case](False)
    ts, te = arms["truestar"], arms["torch eager"]
    for f in (ts, te):
        for _ in range(4):
            f()

    def tm(f, n=20):
        v = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(n):
                f()
            v.append((time.perf_counter() - t) / n * 1e3)
        return statistics.median(v)
    print(f"{a.case}: truestar {tm(ts):.3f} ms, torch eager {tm(te):.3f} ms", flush=True)
    rec = []
    orig = KC.CompiledKernel._run_cpu_lean

    def capture(self, args, T, _env=None):
        sig = tuple([(v.shape, v.stride(), v.dtype, v.device) for v in args])
        L = self._fast.get(sig)
        plan = None if L is None else L.cpu_lean
        if plan:
            pos, outs, syms, kern, _ = plan
            arrays = [args[i].detach().numpy() for i in pos]
            res = [np.empty(s, dtype=d) for s, d, _ in outs]
            rec.append((self.name, kern, tuple(arrays + res + list(syms))))
        return orig(self, args, T, _env)
    KC.CompiledKernel._run_cpu_lean = capture
    try:
        from truestar.compiler import cpu_tape   # noqa: F401  (tapes off: every launch takes the lean path)
        os.environ["TRUESTAR_CPU_TAPE"] = "0"
    except ImportError:
        pass
    _, arms2, _ = BC.CASES[a.case](False)
    arms2["truestar"]()
    KC.CompiledKernel._run_cpu_lean = orig
    per = []
    for name, k, args in rec:
        for _ in range(3):
            k(*args)
        t = time.perf_counter()
        for _ in range(100):
            k(*args)
        shapes = " ".join("x".join(map(str, v.shape)) for v in args if hasattr(v, "shape"))
        per.append(((time.perf_counter() - t) / 100 * 1e6, f"{name} [{shapes}]"))
    print(f"{len(rec)} kernels, sum {sum(p for p, _ in per) / 1e3:.3f} ms", flush=True)
    for us, name in sorted(per, reverse=True)[:a.top]:
        print(f"  {us:9.1f} us  {name}", flush=True)


if __name__ == "__main__":
    main()
