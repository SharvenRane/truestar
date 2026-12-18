"""Which other schedules of a Lumen tile kernel give its default bits (roadmap 04-15), no GPU needed.

For a few row kernels and shapes: the default schedule (the Triton backend's default config, as
Lumen launches it), every other block row count and warp count (lumen.sametree.variants), and the
certificate read from both PTX texts (lumen.sametree.certify). Certified schedules may be timed
against the default without a golden change; the others change bits.

    PYTHONPATH=src python scripts/lumen_same_tree.py [--arch sm_89] [--verbose]
"""

from __future__ import annotations

import argparse
import sys
import time


def _kern(name):
    from truestar import kernel as K
    M, N = K.sym("M"), K.sym("N")
    x = K.buffer("x", (M, N)); w = K.buffer("w", (N,)); b = K.buffer("b", (N,))
    i, j = K.axis("i", M), K.axis("j", N)
    r1, r2 = K.axis("r1", N), K.axis("r2", N)
    v = x[i, j]
    if name == "layernorm":
        mean = K.reduce_sum(r1, x[i, r1]) / K.dim(N)
        d = x[i, r2] - mean
        var = K.reduce_sum(r2, d * d) / K.dim(N)
        return K.kernel(name, [K.output("y", (i, j), (v - mean) * K.rsqrt(var + 1e-5) * w[j] + b[j])])
    if name == "rmsnorm":
        return K.kernel(name, [K.output("y", (i, j), v * K.rsqrt(K.reduce_sum(r1, x[i, r1] * x[i, r1])
                                                                / K.dim(N) + 1e-6) * w[j])])
    if name == "softmax":
        return K.kernel(name, [K.output("y", (i, j), K.softmax_weight(v * 0.125, over=j))])
    if name == "stats":
        return K.kernel(name, [K.output("m", (i,), K.reduce_sum(r1, x[i, r1]) / K.dim(N), "float32"),
                               K.output("q", (i,), K.reduce_sum(r2, x[i, r2] * x[i, r2]), "float32")])
    raise KeyError(name)


SHAPES = [(64, 1024), (37, 1000), (512, 128), (300, 16), (16, 4096), (4, 20000)]


TIME_SHAPES = [(4096, 1024), (16384, 512), (2048, 4096), (65536, 128)]


def time_certified(reps=200):
    """--time (needs a CUDA GPU, sm_80 or newer): every certified schedule of each kernel at
    TIME_SHAPES launched on the GPU, its outputs checked bit for bit against the default schedule's,
    and its median launch time (CUDA events over `reps` launches, after 20 warm up) printed next to the
    default's. A dev number, not a ranking one."""
    import statistics
    import torch
    from truestar import lumen
    from truestar.lumen import driver, sametree as ST
    arch = driver.arch(0)
    rows = []
    for name in ("stats", "layernorm", "rmsnorm", "softmax"):
        for m, n in TIME_SHAPES:
            k = _kern(name)
            lk = lumen.compile(k)
            _, env = lk._env({b.name: ((m, n) if len(b.shape) == 2 else (n,)) for b in k.inputs})
            aligned = n % 16 == 0
            base = lk._schedule(env, 4, aligned)
            prog = lk.progs[base.mode == "looped"]
            acc = lk._lane_accesses()

            def spec(s, acc=acc, aligned=aligned, n=n):
                d = {f"unit_{b}_{ld}": True for b, _, ld, _ in acc}
                d["vec_ok"] = s.v > 1 and aligned and n % s.v == 0
                return d

            g = torch.Generator(device="cuda").manual_seed(3)
            ins = {b.name: torch.randn(*((m, n) if len(b.shape) == 2 else (n,)), device="cuda", generator=g)
                   for b in k.inputs}
            orig = lk._schedule

            def run(sched):
                lk._schedule = (lambda env, esize, al, s=sched: s) if sched is not None else orig
                out = lk(**ins)
                for _ in range(20):
                    lk(**ins)
                ts = []
                for _ in range(reps):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    lk(**ins)
                    e1.record()
                    e1.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1e3)
                lk._schedule = orig
                return {o: t.clone() for o, t in out.items()}, statistics.median(ts)

            ref, t_base = run(None)
            best = (t_base, base)
            n_same = n_refused = 0
            for c, cert in ST.admissible(prog, base, spec, arch, ST.variants(base, 4, aligned)):
                if not cert.same:
                    continue
                try:
                    got, t = run(c)
                except lumen.Unsupported:      # the assembler step refuses it (spills): not a candidate
                    lk._schedule = orig
                    n_refused += 1
                    continue
                same = all(torch.equal(ref[o].view(torch.int32), got[o].view(torch.int32)) for o in ref)
                if not same:
                    raise SystemExit(f"certified schedule gave other bits: {name} {m}x{n} BR {c.BR} W {c.W} v {c.v}")
                n_same += 1
                if t < best[0]:
                    best = (t, c)
            t, c = best
            rows.append((name, m, n, t_base, t, n_same))
            print(f"{name:9s} {m:6d}x{n:<5d} default BR {base.BR} W {base.W} v {base.v}: {t_base:8.1f} us; "
                  f"{n_same} certified launched, all same bits ({n_refused} refused by the assembler); "
                  f"fastest BR {c.BR} W {c.W} v {c.v}: {t:8.1f} us "
                  f"({t_base / t:.2f}x)")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--time", action="store_true", help="time certified schedules on the GPU (dev number)")
    a = ap.parse_args(argv)
    if a.time:
        time_certified()
        return 0
    from truestar import lumen
    from truestar.lumen import sametree as ST
    tot_same = tot = 0
    for name in ("stats", "layernorm", "rmsnorm", "softmax"):
        for m, n in SHAPES:
            k = _kern(name)
            lk = lumen.compile(k)
            _, env = lk._env({b.name: ((m, n) if len(b.shape) == 2 else (n,)) for b in k.inputs})
            aligned = n % 16 == 0
            base = lk._schedule(env, 4, aligned)
            prog = lk.progs[base.mode == "looped"]
            acc = lk._lane_accesses()

            def spec(s, acc=acc, aligned=aligned, n=n):
                d = {f"unit_{b}_{ld}": True for b, _, ld, _ in acc}
                d["vec_ok"] = s.v > 1 and aligned and n % s.v == 0
                return d

            t0 = time.perf_counter()
            res = ST.admissible(prog, base, spec, a.arch, ST.variants(base, 4, aligned))
            same = [c for c, cert in res if cert.same]
            judged = [c for c, cert in res if not cert.reason.startswith("not generated")]
            tot_same += len(same)
            tot += len(judged)
            print(f"{name:9s} {m:4d}x{n:<6d} default {base.mode} BR {base.BR} BC {base.BC} W {base.W} v {base.v}: "
                  f"{len(same)} of {len(judged)} other schedules certified ({time.perf_counter() - t0:.1f} s)")
            if a.verbose:
                for c, cert in res:
                    print(f"    BR {c.BR:3d} W {c.W:2d} v {c.v:2d}: {'same' if cert.same else 'refused'} ({cert.reason[:90]})")
    print(f"\ncertified {tot_same} of {tot} candidate schedules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
