"""Sweep of the kernel check's magnitude rescue on 16 bit kernels: planted wrong outputs that must be
refused, and correct outputs (a false refusal corpus) that must pass.

    PYTHONPATH=src python scripts/checker_sum_sweep.py --json out.json

Run it once with the tree under test on PYTHONPATH; the verdicts are those of that tree.

Part 1, planted wrong outputs. Kernel ``o[i] = op(sum_r x[i, r])`` (the ops of the 0.4 K-04 audit),
float16 and bfloat16, 4 rows of 50 or 1024 terms, random data or rows that cancel to 0 exactly.
Wrong outputs: each element times 1.01 / 1.03 ("rel") and plus 1% / 3% of max(max |ref|, 1)
("off"). The check is ``verify.check_outputs`` as the compiled kernel calls it: with the magnitude
rescue and the derived run (``compiler._derived_runs``). A "pass" of a wrong output whose plain
error is over the tolerance is a false pass; "rel" on a cancelling row is about 1e-15 absolute,
rounding level, so those rows are left out of the false pass count.

Part 2, correct outputs (false refusal corpus). The same check on outputs a correct kernel returns:

* tensor cores: ``o[i, j] = sum_r a[i, r] b[r, j]`` computed by the bit accurate matrix unit models
  of ``truestar.devsim.tensorcore`` (v100, a100, h100, b200, cdna3; float16 and bfloat16 inputs;
  float32 accumulator, truncating or late round down adds) and stored in float16, bfloat16 or float32;
* float32 software sums: every audit op, its sum accumulated in float32 in four orders (sequential,
  reversed, pairwise, four way split merged in order), the rest of the expression in float32,
  stored in the kernel's 16 bit dtype.

K from 16 to 4096, data random normal, positive uniform, exactly cancelling, nearly cancelling
(cancelling plus 1e-3 noise), heavy tailed and offset (normal plus 10), seeds 0 to 2. A refusal
(size, KernelMismatchError, or lean, KernelBiasError) of one of these is a false refusal.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from truestar.devsim import tensorcore as tc
from truestar.kernel import compiler, ir, reference, verify

OPS = ["sum", "exp(sum)", "tanh(sum)", "sigmoid(sum)", "sum*sum", "sum*y", "sum+y", "sum/y",
       "maximum(sum,y)", "where(y>0,sum,-sum)", "sum*x0"]
DTYPES = ("float16", "bfloat16")


def _np16(dt):
    if dt == "float16":
        return lambda a: np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)
    import torch
    return lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64)).to(torch.bfloat16).double().numpy()


def rnd_to(a, dt):
    if dt == "float32":
        return np.asarray(a, dtype=np.float64).astype(np.float32).astype(np.float64)
    return _np16(dt)(a)


def build(op, dt, out_dt=None):
    n, m = ir.sym("N"), ir.sym("M")
    x = ir.buffer("x", (n, m), dt)
    y = ir.buffer("y", (n,), dt)
    i, r = ir.axis("i", n), ir.axis("r", m)
    s = ir.reduce_sum(r, ir.Load(x, (i, r)))
    yi = ir.Load(y, (i,))
    e = {"sum": lambda: s, "exp(sum)": lambda: ir.Unary("exp", s), "tanh(sum)": lambda: ir.Unary("tanh", s),
         "sigmoid(sum)": lambda: ir.Unary("sigmoid", s), "sum*sum": lambda: s * s, "sum*y": lambda: s * yi,
         "sum+y": lambda: s + yi, "sum/y": lambda: s / yi, "maximum(sum,y)": lambda: ir.Binary("maximum", s, yi),
         "where(y>0,sum,-sum)": lambda: ir.Where(ir.Binary("gt", yi, 0.0), s, ir.Unary("neg", s)),
         "sum*x0": lambda: ir.reduce_sum(r, ir.Load(x, (i, r)) * yi)}[op]()
    return ir.kernel("sweep", [ir.output("o", [i], e, out_dt or dt)])


def matmul_kernel(dt, out_dt):
    m, k, n = ir.sym("M"), ir.sym("K"), ir.sym("N")
    a = ir.buffer("a", (m, k), dt)
    b = ir.buffer("b", (k, n), dt)
    i, j, r = ir.axis("i", m), ir.axis("j", n), ir.axis("r", k)
    return ir.kernel("sweep_mm", [ir.output("o", [i, j], ir.reduce_sum(r, ir.Load(a, (i, r)) * ir.Load(b, (r, j))),
                                            out_dt)])


def data(kind, rows, k, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        a = rng.uniform(0.0, 1.0, (rows, k))
    elif kind == "heavy":
        a = rng.standard_normal((rows, k)) * np.exp(2.0 * rng.standard_normal((rows, k)))
    elif kind == "offset":
        a = rng.standard_normal((rows, k)) + 10.0
    else:
        a = rng.standard_normal((rows, k))
    if kind in ("cancel", "nearcancel"):
        h = k // 2
        a[:, :h] = np.abs(a[:, :h]) * 2
        a[:, h:2 * h] = -a[:, :h]
        if kind == "nearcancel":
            a = a + 1e-3 * rng.standard_normal((rows, k))
    return a


def check(k, inputs, out, sizes):
    """'pass', 'size' (KernelMismatchError) or 'lean' (KernelBiasError) for ``out`` on kernel ``k``."""
    ref = reference.run_reference(k, inputs)
    tol = verify.output_tolerances(k, sizes)
    mk = verify.magnitude_kernel(k, tol)

    def mag():
        return None if mk is None else reference.run_reference(mk, inputs)

    def rounded():
        return compiler._derived_runs(k, inputs, ref)
    try:
        verify.check_outputs(k, "sweep", {"o": out}, ref, tol, mag, False, rounded)
        return "pass"
    except verify.KernelBiasError:
        return "lean"
    except verify.KernelMismatchError:
        return "size"


def plain_error_over(k, inputs, out, sizes):
    ref = reference.run_reference(k, inputs)
    tol = verify.output_tolerances(k, sizes)["o"]
    c = verify.compare("o", out, ref["o"], tol, verify._floor_of(k, "o"))
    return not c.ok


def planted(res):
    rows = 4
    for dt in DTYPES:
        r16 = _np16(dt)
        for K in (50, 256, 1024):
            for kind in ("random", "cancel"):
                for op in OPS:
                    k = build(op, dt)
                    a = data(kind, rows, K, 0)
                    rng = np.random.default_rng(1)
                    y = rng.uniform(0.5, 2.0, rows) * np.where(rng.standard_normal(rows) > 0, 1, -1)
                    inputs = {"x": r16(a), "y": r16(y)}
                    sizes = {"N": rows, "M": K}
                    ref = reference.run_reference(k, inputs)["o"]
                    big = max(float(np.max(np.abs(ref))), 1.0)
                    for name, f in (("exact", lambda v: v), ("rel+1%", lambda v: v * 1.01),
                                    ("rel+3%", lambda v: v * 1.03), ("off+1%", lambda v: v + 0.01 * big),
                                    ("off+3%", lambda v: v + 0.03 * big)):
                        out = r16(f(ref))
                        v = check(k, inputs, out, sizes)
                        over = plain_error_over(k, inputs, out, sizes)
                        res.append({"part": "planted", "dtype": dt, "K": K, "data": kind, "op": op, "wrong": name,
                                    "verdict": v, "plain_over": over})


def _f32_sum(t, order):
    t = np.asarray(t, dtype=np.float32)
    if order == "seq":
        acc = np.zeros(t.shape[:-1], np.float32)
        for q in range(t.shape[-1]):
            acc = (acc + t[..., q]).astype(np.float32)
        return acc
    if order == "rev":
        return _f32_sum(t[..., ::-1], "seq")
    if order == "pair":
        while t.shape[-1] > 1:
            if t.shape[-1] % 2:
                t = np.concatenate([t, np.zeros(t.shape[:-1] + (1,), np.float32)], -1)
            t = (t[..., 0::2] + t[..., 1::2]).astype(np.float32)
        return t[..., 0]
    if order == "split4":
        parts = np.array_split(t, 4, axis=-1)
        acc = np.zeros(t.shape[:-1], np.float32)
        for p in parts:
            acc = (acc + _f32_sum(p, "seq")).astype(np.float32)
        return acc
    raise KeyError(order)


def _f32_op(op, s, x, y):
    f = np.float32
    s = s.astype(f)
    y = y.astype(f)
    if op == "sum":
        return s
    if op == "exp(sum)":
        return np.exp(s.astype(np.float64)).astype(f)
    if op == "tanh(sum)":
        return np.tanh(s.astype(np.float64)).astype(f)
    if op == "sigmoid(sum)":
        return (1.0 / (1.0 + np.exp(-s.astype(np.float64)))).astype(f)
    if op == "sum*sum":
        return (s * s).astype(f)
    if op == "sum*y":
        return (s * y).astype(f)
    if op == "sum+y":
        return (s + y).astype(f)
    if op == "sum/y":
        return (s / y).astype(f)
    if op == "maximum(sum,y)":
        return np.maximum(s, y)
    if op == "where(y>0,sum,-sum)":
        return np.where(y > 0, s, -s)
    raise KeyError(op)


def corpus_software(res, seeds):
    rows = 8
    for dt in DTYPES:
        r16 = _np16(dt)
        for K in (16, 64, 256, 1024, 4096):
            for kind in ("random", "uniform", "cancel", "nearcancel", "heavy", "offset"):
                for seed in seeds:
                    a = r16(data(kind, rows, K, seed))
                    rng = np.random.default_rng(100 + seed)
                    y = r16(rng.uniform(0.5, 2.0, rows) * np.where(rng.standard_normal(rows) > 0, 1, -1))
                    inputs = {"x": a, "y": y}
                    sizes = {"N": rows, "M": K}
                    for op in OPS:
                        k = build(op, dt)
                        for order in ("seq", "rev", "pair", "split4"):
                            if op == "sum*x0":
                                s = _f32_sum((a.astype(np.float32) * y.astype(np.float32)[:, None]), order)
                                out = r16(s)
                            else:
                                out = r16(_f32_op(op, _f32_sum(a, order), a, y))
                            with np.errstate(all="ignore"):
                                v = check(k, inputs, out, sizes)
                            res.append({"part": "software", "dtype": dt, "K": K, "data": kind, "seed": seed,
                                        "op": op, "order": order, "verdict": v})


def corpus_tensorcore(res, seeds):
    M = N = 8
    for gen in ("v100", "a100", "h100", "b200", "cdna3"):
        for dt, fmt in (("float16", "fp16"), ("bfloat16", "bf16")):
            try:
                unit = tc.unit_for(gen, fmt)
            except tc.UnmodelledFormat:
                continue
            r16 = _np16(dt)
            for out_dt in (dt, "float32"):
                k = matmul_kernel(dt, out_dt)
                for K in (16, 64, 256, 1024, 4096):
                    for kind in ("random", "uniform", "cancel", "nearcancel", "heavy", "offset"):
                        for seed in seeds:
                            a = r16(data(kind, M, K, seed))
                            b = r16(np.abs(data("random", N, K, seed + 50)).T
                                    if kind in ("cancel", "nearcancel") else data("random", N, K, seed + 50).T)
                            if kind in ("cancel", "nearcancel"):
                                h = K // 2
                                b[h:2 * h] = b[:h]          # a's halves cancel term by term
                            got = tc.unit_matmul(a, b, None, unit, fmt)
                            out = rnd_to(got, out_dt)
                            # the accumulation error in units of K 2^-23 sum |terms| (the worst case
                            # verify.ACC_ULP assumes is 1)
                            terms = np.abs(a) @ np.abs(b)
                            acc_units = float(np.max(np.abs(got - a @ b) / (K * 2.0 ** -23 * np.maximum(terms, 1e-300))))
                            with np.errstate(all="ignore"):
                                v = check(k, {"a": a, "b": b}, out, {"M": M, "K": K, "N": N})
                            res.append({"part": "tensorcore", "gen": gen, "dtype": dt, "out": out_dt, "K": K,
                                        "data": kind, "seed": seed, "verdict": v, "acc_units": acc_units})


def summary(res):
    lines = []
    pl = [r for r in res if r["part"] == "planted"]
    wrong = [r for r in pl if r["wrong"] != "exact" and r["plain_over"]
             and not (r["data"] == "cancel" and r["wrong"].startswith("rel"))]
    fp = [r for r in wrong if r["verdict"] == "pass"]
    ex = [r for r in pl if r["wrong"] == "exact"]
    lines.append(f"planted: {len(fp)} false passes of {len(wrong)} wrong outputs over the plain tolerance; "
                 f"exact outputs refused {sum(r['verdict'] != 'pass' for r in ex)} of {len(ex)}")
    for r in fp:
        lines.append(f"  false pass: {r['dtype']} K={r['K']} {r['data']} {r['op']} {r['wrong']}")
    for part in ("software", "tensorcore"):
        rs = [r for r in res if r["part"] == part]
        bad = [r for r in rs if r["verdict"] != "pass"]
        lines.append(f"{part}: {len(bad)} false refusals of {len(rs)} correct outputs "
                     f"({len([r for r in bad if r['verdict'] == 'size'])} size, "
                     f"{len([r for r in bad if r['verdict'] == 'lean'])} lean)")
        for r in bad[:40]:
            lines.append("  refused: " + " ".join(f"{k}={v}" for k, v in r.items() if k != "part"))
        units = [r["acc_units"] for r in rs if "acc_units" in r]
        if units:
            lines.append(f"  largest accumulation error: {max(units):.3f} x K 2^-23 sum |terms|")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", help="write every row here")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--parts", default="planted,software,tensorcore")
    a = p.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",")]
    res = []
    parts = a.parts.split(",")
    if "planted" in parts:
        planted(res)
    if "software" in parts:
        corpus_software(res, seeds)
    if "tensorcore" in parts:
        corpus_tensorcore(res, seeds)
    print(summary(res))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
