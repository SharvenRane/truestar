"""CPU sweep of the round once float32 pairs through the NumPy mirror (docs/ROUND_ONCE.md, "Derived
bounds"). CPU dev box only: these are counts, not speed numbers.

    PYTHONPATH=src python scripts/roundonce_cpu_sweep.py exp log erf tanh rsqrt sigmoid \
        --out docs/data/roundonce_cpu_sweep.json --processes 6

For every float32 input of a function's certified range (erf and tanh: the positive half; the pair
runs on |x| and the counts for negative x are the same, so they are doubled), through the mirror of
the generated Triton pair (kernel/pairmirror.py):

* the inputs the certificate does not pass under FAST_BOUND (the measured default) and under
  DERIVED_CERT (the derived opt in);
* every certified result against the round once float64 sequence's float32 result (numba): the
  certificate's claim, 0 differences expected under both bounds;
* the largest pair error |h + l - v| / |v| against the unpatched float64 value v;
* for float16 and bfloat16 outputs, the inputs the narrow certificate (pairmirror.narrow_certified,
  with the derived bound) does not pass, and the narrow bits of every certified one against the
  float64 sequence's float32 result rounded to the narrow format;
* for rsqrt and sigmoid (new pairs and wrappers) also the whole mirrored ``_ro_<f>`` (pair,
  certificate, special values, fallback) on all 2^32 inputs against the float64 sequence's bits.

``--sample N`` instead sweeps N inputs spread evenly over the range (a smoke run).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from truestar.kernel import pairbound as B  # noqa: E402
from truestar.kernel import pairmirror as M  # noqa: E402
from truestar.kernel import roundonce as R  # noqa: E402


def _bits(v: float) -> int:
    return int(np.array([v], dtype=np.float32).view(np.uint32)[0])


def ranges(name: str):
    """[(start, stop), ...] float32 bit ranges holding the certified range (a superset), and the
    factor the counts are multiplied by (2 for the odd functions swept on x > 0)."""
    if name == "exp":
        return [(0, _bits(R.FAST_EXP_HI) + 1), (0x80000000, _bits(R.FAST_EXP_LO) + 1)], 1
    if name == "log":
        return [(0x00800000, 0x7F800000)], 1
    if name == "erf":
        return [(_bits(R.FAST_TINY), _bits(4.0))], 2
    if name == "tanh":
        return [(_bits(R.FAST_TINY), _bits(10.0))], 2
    if name in ("rsqrt", "sigmoid"):
        return [(0, 1 << 32)], 1                       # all inputs: the whole wrapper is checked too
    raise ValueError(name)


def _ns(name):
    fs = tuple(R.FAST_FUNCTIONS) + tuple(n for n in R.FAST_OPT_IN if n not in R.FAST_FUNCTIONS)
    return M.module([name], functions=fs)


def chunk_stats(name: str, start: int, stop: int):
    ns = _ns(name)
    x = np.arange(start, stop, dtype=np.uint64).astype(np.uint32).view(np.float32)
    out = M.call(ns, f"_ro_{name}_pair", x)
    if name in ("exp", "rsqrt", "sigmoid"):
        h, l, sc, live = out
        sc = np.asarray(sc).astype(np.int64)
        if name in ("rsqrt", "sigmoid"):
            sc = -sc
    else:
        h, l, live = out
        sc = np.zeros(x.shape, np.int64)
    h, l, live = np.asarray(h), np.asarray(l), np.asarray(live).astype(bool)
    sure = ns["_ro_sure"]
    with np.errstate(all="ignore"):
        okF = live & np.asarray(sure(M._arr(h), M._arr(l), R.FAST_BOUND[name])).astype(bool)
        okD = live & np.asarray(sure(M._arr(h), M._arr(l), R.DERIVED_CERT[name])).astype(bool)
        v64, r32 = M.ref_values(name, x)
        y = np.ldexp(h.astype(np.float64), sc).astype(np.float32)
        if name in ("erf", "tanh"):
            y = np.where(x < 0, -y, y)
        same = y.view(np.int32) == r32.view(np.int32)
        vu = np.ldexp(v64, -sc)
        if name in ("erf", "tanh"):
            vu = np.abs(vu)
        err = np.where(live, np.abs((h.astype(np.float64) - vu) + l.astype(np.float64))
                       / np.where(live, np.abs(vu), 1.0), 0.0)
    st = {"inputs": int(x.size), "live": int(live.sum()), "unsure_fast": int((live & ~okF).sum()),
          "unsure_derived": int((live & ~okD).sum()), "diff_fast": int((okF & ~same).sum()),
          "diff_derived": int((okD & ~same).sum()), "max_err": float(err.max()) if err.size else 0.0,
          "max_err_input": hex(int(x.view(np.uint32)[int(np.argmax(err))])) if err.size else None,
          "unsure_derived_inputs": [hex(int(b)) for b in x.view(np.uint32)[live & ~okD][:40]]}
    for fmt in ("float16", "bfloat16"):
        okn, nb = M.narrow_certified(h, l, sc, R.DERIVED_CERT[name], fmt)
        okn = okn & live
        nb = np.where(x < 0, M.narrow_bits(-np.ldexp(h.astype(np.float64), sc).astype(np.float32), fmt), nb) \
            if name in ("erf", "tanh") else nb
        want = M.narrow_bits(r32, fmt)
        st[f"unsure_{fmt}"] = int((live & ~okn).sum())
        st[f"diff_{fmt}"] = int((okn & (nb != want)).sum())
        st[f"unsure_{fmt}_but_f32_certified"] = int((okD & ~okn).sum())
        st[f"unsure_{fmt}_inputs"] = [hex(int(b)) for b in x.view(np.uint32)[live & ~okn][:40]]
    if name in ("rsqrt", "sigmoid"):
        yf = M.call(ns, f"_ro_{name}", x)          # its certificate constant is DERIVED_CERT
        st["full_diff"] = int((np.asarray(yf).view(np.int32) != r32.view(np.int32)).sum())
        st["full_diff_inputs"] = [hex(int(b)) for b in x.view(np.uint32)[np.asarray(yf).view(np.int32)
                                                                          != r32.view(np.int32)][:20]]
    return st


def _merge(a, b):
    if a is None:
        return b
    out = {}
    for k, v in a.items():
        if k.endswith("_inputs"):
            out[k] = (v + b[k])[:40]
        elif k == "max_err":
            out[k] = max(v, b[k])
            out["max_err_input"] = a["max_err_input"] if v >= b[k] else b["max_err_input"]
        elif k == "max_err_input":
            continue
        else:
            out[k] = v + b[k]
    return out


def _work(args):
    name, start, stop = args
    return chunk_stats(name, start, stop)


def sweep(name: str, processes: int, chunk: int, sample: int = 0):
    import multiprocessing as mp
    rs, factor = ranges(name)
    tasks = []
    if sample:
        total = sum(b - a for a, b in rs)
        per = max(1, sample // 4096)
        for a, b in rs:
            n = max(1, int(4096 * (b - a) / total))
            for s in np.linspace(a, b - per, n).astype(np.int64):
                tasks.append((name, int(s), int(s) + per))
    else:
        for a, b in rs:
            for s in range(a, b, chunk):
                tasks.append((name, s, min(b, s + chunk)))
    t0 = time.time()
    tot = None
    ctx = mp.get_context("fork")
    with ctx.Pool(processes) as pool:
        for i, st in enumerate(pool.imap_unordered(_work, tasks, chunksize=1)):
            tot = _merge(tot, st)
            if i % 2000 == 0:
                print(f"{name} {i}/{len(tasks)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    rec = {"function": name, "mode": f"sample {sample}" if sample else "all inputs of the certified range",
           "count_factor": factor, "seconds_cpu_dev_box": round(time.time() - t0, 1), "processes": processes}
    for k, v in tot.items():
        rec[k] = v * factor if isinstance(v, int) else v
    rec["inputs_swept"] = tot["inputs"]
    rec["max_err_log2"] = math.log2(tot["max_err"]) if tot["max_err"] > 0 else None
    rec["fast_bound"] = R.FAST_BOUND[name]
    rec["derived_bound"] = B.RECORDED[name]["bound"]
    rec["derived_bound_log2"] = B.RECORDED[name]["bound_log2"]
    rec["derived_cert"] = R.DERIVED_CERT[name]
    rec["pair_sha256"] = B.pair_sha256(name)
    rec["source_sha256"] = R.fast_source_sha256(name) if name in R.FAST_FUNCTIONS else None
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=1 << 17)
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    for name in a.names:
        rec = sweep(name, min(a.processes, 6), a.chunk, a.sample)
        print(json.dumps(rec), flush=True)
        if a.out:
            data = {"about": "CPU sweeps of the round once float32 pairs through the NumPy mirror of the "
                             "generated Triton source (scripts/roundonce_cpu_sweep.py, docs/ROUND_ONCE.md "
                             "'Derived bounds'). Counts for erf and tanh are doubled from the positive half.",
                    "records": {}}
            if os.path.exists(a.out):
                data = json.load(open(a.out, encoding="utf-8"))
            data["records"][name] = rec
            with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(data, fh, indent=1)
                fh.write("\n")


if __name__ == "__main__":
    main()
