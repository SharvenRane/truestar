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

Part 3 (``--parts gridprobe``, not in the default run), the grid bound of kernel/verify.py (DUET-146,
comment at GRID_BITS) against every accumulator above: the error of each float32 order and of each
matrix unit model, on loads and on products of two loads, over that bound (at most 1 is required:
the bound is proved for monotone adds, and measured here for the matrix units' aligned groups) and
over K 2^-23 sum |terms|.

Part 4 (``--parts gpu``, a CUDA GPU): the same checks on real GPU accumulators. Every audit kernel,
the sum stored in float32 and the 8 x 8 matmul (16 bit and float32 out) are compiled by Truestar for
CUDA (Triton, the first call check on every call) and cuBLAS runs the 16 bit matmul; the data are
part 2's. A refusal of their output is a false refusal; each output made wrong as in part 1 and still
passed is a false pass; a float32 stored sum or matmul is measured against the grid bound.

"Over the plain tolerance" is measured as check_outputs measures it, with the output's stored dtype
(``plain_error_over``): an infinity that is the reference correctly rounded past the format's largest
value matches it. Before 2026-12-10 the sweep measured without the stored dtype, so an output whose
elements overflowed counted as wrong even when the planted output was bit for bit the correct one
(224 of the 655 GPU false passes of that day); both counts are printed.

``--parts gpuwhy`` runs part 4 again and names, for each false pass, the part of the check that passed
it (``why_pass``), and measures it against correct outputs of the same kernel on the same data: the
GPU's own and the float32 accumulators of part 2 and the matrix unit models (``_correct_spread``). A
planted error below the largest correct error at every element is passed by every bar that passes
those correct outputs. It also measures a candidate bar for outputs that are their sum (the
probabilistic sum bound plus half an ulp of the store) on both the correct and the planted outputs.

``--parts gpureplay`` (A3d, DUET-146) runs ``gpuwhy`` with TRUESTAR_LUMEN=1. On a row whose launch ran
on Lumen with an exact spec (no native approximation), the kernel's order is proven, so the declared
tree evaluated on the operands (``LumenKernel.spec``) is the expected output: the replay compare
passes an output only when its stored bits equal that, so a correct output is never refused there
and a planted error of one ulp or more always is. The summary counts how many of the check's false
passes fall on such rows.
"""

from __future__ import annotations

import argparse
import json
import math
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


def plain_error_over(k, inputs, out, sizes, stored=True):
    """Is ``out`` over the plain tolerance, measured as check_outputs measures it: with the output's stored dtype,
    so an infinity that is the reference correctly rounded past the format's largest value matches (the
    overflow rule) and the floor's rms leaves such elements out. ``stored=False`` is the measure before
    2026-12-10 (no stored dtype: such an infinity counted as a wrong element), kept for the before and
    after report."""
    ref = reference.run_reference(k, inputs)
    tol = verify.output_tolerances(k, sizes)["o"]
    c = verify.compare("o", out, ref["o"], tol, verify._floor_of(k, "o"),
                       stored=k.outputs[0].dtype if stored else None)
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
                                    "verdict": v, "plain_over": over,
                                    "plain_over_old": plain_error_over(k, inputs, out, sizes, stored=False)})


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
    if order == "rz":                       # sequential, every add truncated toward zero
        acc = np.zeros(t.shape[:-1], np.float64)
        for q in range(t.shape[-1]):
            v = acc + t[..., q].astype(np.float64)
            r = v.astype(np.float32)
            r = np.where(np.abs(r.astype(np.float64)) > np.abs(v), np.nextafter(r, np.float32(0)), r)
            acc = r.astype(np.float64)
        return acc.astype(np.float32)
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




def grid_bound(t):
    """The grid bound of rows of exact terms, as kernel/verify.py builds it (comment at GRID_BITS)."""
    K = t.shape[-1]
    S = np.abs(t).sum(-1)
    p = S * (K * 2.0 ** -22 + 1.0) * (1.0 + verify.GRID_SLACK)
    q = p * 2.0 ** 53
    lo = np.abs((q + p) - q)
    Q = np.where(lo == 0, p, lo) * 2.0 ** -verify.GRID_BITS
    c = Q * (3.0 * 2.0 ** 51)
    d = ((t + c[..., None]) - c[..., None]) - t
    off = d != 0
    A = np.where(off, np.where(d >= 0, d, d + Q[..., None]), 0.0).sum(-1)
    return np.maximum(A, off.sum(-1) * Q - A)


def gridprobe(res, seeds):
    """The accumulation error of every float32 order and every matrix unit model over the grid bound
    (must be at most 1) and over K 2^-23 sum |terms| (the older bound without its margin)."""
    import math
    for dt, fmt in (("float16", "fp16"), ("bfloat16", "bf16")):
        r16 = _np16(dt)
        units = []
        for gen in ("v100", "a100", "h100", "b200", "cdna3"):
            try:
                units.append((gen, tc.unit_for(gen, fmt)))
            except tc.UnmodelledFormat:
                pass
        for K in (16, 64, 256, 1024, 4096):
            for kind in ("random", "uniform", "cancel", "nearcancel", "heavy", "offset"):
                for seed in seeds:
                    a = r16(data(kind, 8, K, seed))
                    b = r16(np.abs(data("random", 8, K, seed + 50)) if kind in ("cancel", "nearcancel")
                            else data("random", 8, K, seed + 50))
                    if kind in ("cancel", "nearcancel"):
                        b[:, K // 2:2 * (K // 2)] = b[:, :K // 2]
                    rows = []
                    for body, t in (("load", a), ("mul", a * b)):
                        ex = np.array([math.fsum(r) for r in t])
                        for order in ("seq", "rev", "pair", "split4", "rz"):
                            rows.append((body, order, np.abs(_f32_sum(t, order).astype(np.float64) - ex), t))
                    t3 = a[:, None, :] * b[None, :, :]
                    ex3 = np.array([[math.fsum(t3[i, j]) for j in range(8)] for i in range(8)])
                    ex1 = np.array([math.fsum(r) for r in a])
                    for gen, unit in units:
                        rows.append(("mul", gen, np.abs(tc.unit_matmul(a, b.T, None, unit, fmt) - ex3), t3))
                        rows.append(("load", gen, np.abs(tc.unit_matmul(a, np.ones((K, 1)), None, unit, fmt)[:, 0] - ex1),
                                     a))
                    for body, acc, err, t in rows:
                        B = grid_bound(t)
                        old = K * 2.0 ** -23 * np.abs(t).sum(-1)
                        with np.errstate(all="ignore"):
                            rq = float(np.max(np.where(B > 0, err / B, np.where(err > 0, np.inf, 0.0))))
                            ro = float(np.max(np.where(old > 0, err / old, 0.0)))
                            shrink = float(np.median(np.where(old > 0, B / old, 0.0)))
                        res.append({"part": "gridprobe", "dtype": dt, "K": K, "data": kind, "seed": seed, "body": body,
                                    "acc": acc, "err_over_grid": rq, "err_over_old": ro, "grid_over_old": shrink,
                                    "err": float(np.max(err))})




def _wrong_variants(ref, big):
    return (("rel+1%", lambda v: v * 1.01), ("rel+3%", lambda v: v * 1.03),
            ("off+1%", lambda v: v + 0.01 * big), ("off+3%", lambda v: v + 0.03 * big))



_DIRECT = ("sum", "sum->f32", "matmul", "sum*x0", "where(y>0,sum,-sum)")   # the output is the sum itself (or -sum)
_GENS = ("v100", "a100", "h100", "b200", "cdna3")


def _half_ulp(v, dt):
    """Half the spacing of ``dt`` at |v|: the most the store of a value of that size to ``dt`` rounds."""
    a = np.abs(np.asarray(v, dtype=np.float64))
    a = np.where(np.isfinite(a), a, 0.0)
    if dt == "float16":
        return np.spacing(np.minimum(a, 65504.0).astype(np.float16)).astype(np.float64) / 2
    if dt == "bfloat16":
        return np.spacing(a.astype(np.float32)).astype(np.float64) * 2.0 ** 15
    return np.spacing(a.astype(np.float32)).astype(np.float64) / 2


def _elem_err(x, ref):
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(ref), np.abs(x - ref), np.where(x == ref, 0.0, np.inf))


def _correct_spread(alt, out, ref, out_dt):
    """The error, element by element, of correct outputs of the same kernel on the same data: the GPU's own
    output and the float32 accumulation orders of part 2 (sequential, reversed, pairwise, four way split,
    sequential truncating), plus the matrix unit models of truestar.devsim.tensorcore for the matmul. Their
    largest error per element (``corr``) is what any bar that passes every one of them must allow. For an
    output that is its sum (``_DIRECT``), also a candidate bar: the probabilistic rounding bound of a float32
    sum (verify.sum_bound, from the float64 sum and the sum of its terms' squares) plus half an ulp of the
    output's store, with the ratio of each correct output's error to it."""
    T = np.asarray(alt["terms"], dtype=np.float64)
    cands = [np.asarray(out, dtype=np.float64)]
    for order in ("seq", "rev", "pair", "split4", "rz"):
        s = _f32_sum(T, order)
        v = s if alt["op"] in ("sum->f32", "matmul", "sum*x0") else _f32_op(alt["op"], s, alt["x"], alt["y"])
        cands.append(rnd_to(v, out_dt))
    if alt["op"] == "matmul":
        fmt = {"float16": "fp16", "bfloat16": "bf16"}[alt["dtype"]]
        for gen in _GENS:
            try:
                unit = tc.unit_for(gen, fmt)
            except tc.UnmodelledFormat:
                continue
            cands.append(rnd_to(tc.unit_matmul(alt["a"], alt["b"], None, unit, fmt), out_dt))
    errs = np.stack([_elem_err(c, ref) for c in cands])
    sp = {"corr": errs.max(0), "ref": ref, "bound": None, "exact": {"n_correct": len(cands)}}
    if alt["op"] in _DIRECT:
        bnd = verify.sum_bound(T.sum(-1), (T * T).sum(-1), T.shape[-1])
        if out_dt != "float32":
            bnd = bnd + _half_ulp(ref, out_dt)
        rat = np.nan_to_num(errs / bnd, nan=0.0)
        sp["bound"] = bnd
        sp["exact"].update(sb_out=float(rat[0].max()), sb_alt=float(rat[1:].max()))
    return sp


def _planted_against(sp, bad):
    """A planted wrong output against the correct outputs' spread: ``over_correct``, the largest ratio of its
    error to the largest correct error at the same element (at most 1: no bar that passes every correct
    output refuses it), and ``sb_bad``, its error over the candidate bar of ``_correct_spread``."""
    eb = _elem_err(bad, sp["ref"])
    q = np.where(sp["corr"] > 0, eb / sp["corr"], np.where(eb > 0, np.inf, 0.0))
    q = np.nan_to_num(q, nan=0.0, posinf=np.inf)
    r = {"over_correct": float(q.max()), "below_correct": bool(q.max() <= 1.0)}
    if sp["bound"] is not None:
        r["sb_bad"] = float(np.nan_to_num(eb / sp["bound"], nan=0.0).max())
    return r


def why_pass(k, inputs, out, sizes):
    """Which part of verify.check_outputs accepts ``out`` (a measurement, mirroring its order): "plain"
    (within the output tolerance), "derived" (within the rounded run's band, docs/TOLERANCE.md),
    "magnitude" (within the tolerance against the magnitude of its sums' terms), or "refused"; with
    the ratios each part measured (error over its bar). ``check`` stays the verdict: a row whose
    mirror and verdict disagree is reported as such by the summary."""
    o = k.outputs[0]
    ref = reference.run_reference(k, inputs)
    tols = verify.output_tolerances(k, sizes)
    t = verify._tol_of(tols, o.name)
    c = verify.compare(o.name, out, ref[o.name], t, verify._floor_of(k, o.name), stored=o.dtype)
    row = {"plain_ratio": c.error / c.tol if c.tol > 0 else math.inf}
    if c.ok:
        return "plain", row
    if c.detail:
        return "refused", row
    if not any(x.dtype == "float64" for x in k.outputs):
        derived = compiler._derived_runs(k, inputs, ref)
        if derived is not None and verify._within_derived(out, ref[o.name], *derived[o.name], dtype=o.dtype):
            return "derived", row
    mk = verify.magnitude_kernel(k, tols)
    if mk is not None:
        mags = verify._finite_magnitudes(reference.run_reference(mk, inputs))
        if mags is not None:
            c2 = verify.compare(o.name, out, ref[o.name], t, verify._floor_of(k, o.name), mags[o.name], stored=o.dtype)
            row["magnitude_ratio"] = c2.error / c2.tol if c2.tol > 0 else math.inf
            if c2.ok:
                return "magnitude", row
    return "refused", row

def _replay_verdict(out, want, out_dt):
    """"pass" when out, stored in out_dt, has the bits of the replayed declared tree, else "mismatch".
    NaN equals NaN; a zero's sign counts."""
    a = rnd_to(np.asarray(out, dtype=np.float64), out_dt).reshape(-1)
    b = rnd_to(np.asarray(want, dtype=np.float64), out_dt).reshape(-1)
    if a.shape != b.shape:
        return "mismatch"
    na, nb = np.isnan(a), np.isnan(b)
    same = np.array_equal(na, nb) and np.array_equal(a[~na], b[~nb]) \
        and np.array_equal(np.signbit(a[~na]), np.signbit(b[~nb]))
    return "pass" if same else "mismatch"


def gpu(res, seeds, why=False, replay=False):
    """Part 4: the real accumulators of a CUDA GPU (``--parts gpu``). Each audit kernel and the 8 x 8
    matmul are compiled by Truestar for CUDA (Triton; the first call check runs on every call here)
    and cuBLAS (torch.matmul, 16 bit out) runs the matmul. Their outputs are correct outputs:
    a refusal, by the compiled kernel's own check or by ``check``, is a false refusal. Each output
    is then made wrong as in part 1 and checked again (a pass over the plain tolerance is a false
    pass), and the accumulation error of a sum or matmul stored in float32 is measured against the
    grid bound."""
    import math
    import os
    import torch
    os.environ["TRUESTAR_VERIFY"] = "all"
    if replay:
        os.environ["TRUESTAR_LUMEN"] = "1"      # route covered kernels to Lumen; see _replay_verdict
    tdt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

    def cublas(a, b, strict):
        m = torch.backends.cuda.matmul
        keep = (m.allow_fp16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction)
        m.allow_fp16_reduced_precision_reduction = m.allow_bf16_reduced_precision_reduction = not strict
        try:
            return torch.matmul(a, b)
        finally:
            m.allow_fp16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction = keep

    def args_of(k, inputs, dt):
        return [cuda(inputs[b.name], dt) for b in k.inputs]      # the buffers the kernel loads, in its order

    def cuda(a, dt):
        return torch.as_tensor(np.asarray(a, dtype=np.float64)).to(tdt[dt]).cuda()

    def one(kind_name, k, inputs, sizes, run, out_dt, exact=None, terms=None, alt=None, ck=None):
        n0 = getattr(ck, "lumen_launches", None)
        try:
            got = run()
            got = got[0] if isinstance(got, (tuple, list)) else got
            first = "pass"
        except verify.KernelBiasError:
            got, first = None, "lean"
        except verify.KernelMismatchError:
            got, first = None, "size"
        except Exception as e:                     # anything else is recorded, never a pass
            got, first = None, "error " + type(e).__name__ + ": " + str(e)[:200]
        row = {"part": "gpu", **kind_name, "first_call": first}
        if got is None:
            res.append(dict(row, wrong="exact", verdict=first))
            return
        out = got.double().cpu().numpy()
        with np.errstate(all="ignore"):
            row_v = check(k, inputs, out, sizes)
        want = None
        if replay and n0 is not None and ck.lumen_launches > n0:
            # Lumen ran this launch: its order is proven (translation validator, fused multiply add
            # audit), so the declared tree on these operands is the expected output, bit for bit
            sp, sp_exact = ck._lk.spec({b.name: np.asarray(inputs[b.name], dtype=np.float32) for b in k.inputs})
            want = sp[k.outputs[0].name] if sp_exact else None
            row["lumen"] = "exact" if sp_exact else "inexact"
        elif replay:
            row["lumen"] = "no"
        exact_row = dict(row, wrong="exact", verdict=row_v)
        if want is not None:
            exact_row["replay"] = _replay_verdict(out, want, out_dt)
            if exact_row["replay"] != "pass":     # name the first elements that differ, sign of zero shown
                a = rnd_to(out, out_dt).reshape(-1)
                b = rnd_to(np.asarray(want, dtype=np.float64), out_dt).reshape(-1)
                d = [i for i in range(a.size) if not (a[i] == b[i] and np.signbit(a[i]) == np.signbit(b[i]))
                     and not (np.isnan(a[i]) and np.isnan(b[i]))]
                exact_row["replay_diff"] = [(repr(float(a[i])), repr(float(b[i]))) for i in d[:4]]
        res.append(exact_row)
        spread = None
        if why and alt is not None:
            with np.errstate(all="ignore"):
                spread = _correct_spread(alt, out, reference.run_reference(k, inputs)["o"], out_dt)
            exact_row.update(spread["exact"])
        if exact is not None and hasattr(verify, "GRID_BITS"):       # the parent tree has no grid bound
            err = np.abs(out - exact).reshape(-1)
            B = grid_bound(terms).reshape(-1)
            with np.errstate(all="ignore"):
                rq = float(np.max(np.where(B > 0, err / B, np.where(err > 0, np.inf, 0.0))))
            res.append(dict(row, part="gpugrid", err_over_grid=rq, err=float(np.max(err))))
        ref = reference.run_reference(k, inputs)["o"]
        big = max(float(np.max(np.abs(ref))), 1.0)
        for name, f in _wrong_variants(ref, big):
            bad = rnd_to(f(out), out_dt)
            with np.errstate(all="ignore"):
                v = check(k, inputs, bad, sizes)
            r = dict(row, wrong=name, verdict=v, plain_over=plain_error_over(k, inputs, bad, sizes),
                     plain_over_old=plain_error_over(k, inputs, bad, sizes, stored=False))
            if want is not None:
                r["replay"] = _replay_verdict(bad, want, out_dt)
            if why and (r["plain_over"] or r["plain_over_old"]) and v == "pass":
                with np.errstate(all="ignore"):
                    r["via"], ratios = why_pass(k, inputs, bad, sizes)
                    r.update(ratios)
                    if spread is not None:
                        r.update(_planted_against(spread, bad))
            res.append(r)

    for dt in DTYPES:
        r16 = _np16(dt)
        compiled = {}
        for K in (16, 64, 256, 1024, 4096):
            for kind in ("random", "uniform", "cancel", "nearcancel", "heavy", "offset"):
                for seed in seeds:
                    rows = 8
                    a = r16(data(kind, rows, K, seed))
                    rng = np.random.default_rng(100 + seed)
                    y = r16(rng.uniform(0.5, 2.0, rows) * np.where(rng.standard_normal(rows) > 0, 1, -1))
                    inputs, sizes = {"x": a, "y": y}, {"N": rows, "M": K}
                    for op in OPS:
                        k = build(op, dt)
                        if op not in compiled:
                            compiled[op] = compiler.compile(k, "cuda", tune=False)
                        ck = compiled[op]
                        tm = a * y[:, None] if op == "sum*x0" else a      # the terms of the kernel's sum
                        one({"src": "truestar", "dtype": dt, "K": K, "data": kind, "seed": seed, "op": op},
                            k, inputs, sizes, lambda ck=ck, k=k: ck(*args_of(k, inputs, dt)), dt,
                            alt={"op": op, "terms": tm, "x": a, "y": y}, ck=ck)
                    # the same sums stored in float32: the GPU accumulator itself against the grid bound
                    k32 = build("sum", dt, "float32")
                    if "sum32" not in compiled:
                        compiled["sum32"] = compiler.compile(k32, "cuda", tune=False)
                    ex = np.array([math.fsum(r) for r in a])
                    one({"src": "truestar", "dtype": dt, "K": K, "data": kind, "seed": seed, "op": "sum->f32"},
                        k32, inputs, sizes, lambda: compiled["sum32"](*args_of(k32, inputs, dt)), "float32", ex, a,
                        alt={"op": "sum->f32", "terms": a, "x": a, "y": y}, ck=compiled["sum32"])
                    # 8 x 8 matmul, Truestar's Triton dot and cuBLAS
                    b = r16(np.abs(data("random", 8, K, seed + 50)) if kind in ("cancel", "nearcancel")
                            else data("random", 8, K, seed + 50))
                    if kind in ("cancel", "nearcancel"):
                        b[:, K // 2:2 * (K // 2)] = b[:, :K // 2]
                    bt = np.ascontiguousarray(b.T)
                    t3 = a[:, None, :] * b[None, :, :]
                    ex3 = np.array([[math.fsum(t3[i, j]) for j in range(8)] for i in range(8)])
                    for out_dt in (dt, "float32"):
                        km = matmul_kernel(dt, out_dt)
                        key = "mm" + out_dt
                        if key not in compiled:
                            compiled[key] = compiler.compile(km, "cuda", tune=False)
                        one({"src": "truestar", "dtype": dt, "K": K, "data": kind, "seed": seed, "op": "matmul",
                             "out": out_dt}, km, {"a": a, "b": bt}, {"M": 8, "K": K, "N": 8},
                            lambda key=key, km=km: compiled[key](*args_of(km, {"a": a, "b": bt}, dt)), out_dt,
                            ex3 if out_dt == "float32" else None, t3.reshape(64, K) if out_dt == "float32" else None,
                            alt={"op": "matmul", "terms": t3, "a": a, "b": bt, "dtype": dt}, ck=compiled[key])
                    km = matmul_kernel(dt, dt)
                    for strict in (False, True):    # cuBLAS with and without its reduced precision split K
                        name = "cublas_strict" if strict else "cublas"
                        one({"src": name, "dtype": dt, "K": K, "data": kind, "seed": seed, "op": "matmul", "out": dt},
                            km, {"a": a, "b": bt}, {"M": 8, "K": K, "N": 8},
                            lambda strict=strict: cublas(cuda(a, dt), cuda(bt, dt), strict), dt)


def summary(res):
    lines = []
    pl = [r for r in res if r["part"] == "planted"]
    wrong = [r for r in pl if r["wrong"] != "exact" and r["plain_over"]
             and not (r["data"] == "cancel" and r["wrong"].startswith("rel"))]
    fp = [r for r in wrong if r["verdict"] == "pass"]
    ex = [r for r in pl if r["wrong"] == "exact"]
    lines.append(f"planted: {len(fp)} false passes of {len(wrong)} wrong outputs over the plain tolerance; "
                 f"exact outputs refused {sum(r['verdict'] != 'pass' for r in ex)} of {len(ex)}")
    if any("plain_over_old" in r for r in pl):
        w_old = [r for r in pl if r["wrong"] != "exact" and r["plain_over_old"]
                 and not (r["data"] == "cancel" and r["wrong"].startswith("rel"))]
        lines.append(f"  plain measure before (no stored dtype): {sum(r['verdict'] == 'pass' for r in w_old)} false passes "
                     f"of {len(w_old)}")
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
    gp = [r for r in res if r["part"] == "gridprobe"]
    if gp:
        over = [r for r in gp if r["err_over_grid"] > 1.0]
        lines.append(f"gridprobe: {len(over)} of {len(gp)} accumulations above the grid bound; largest "
                     f"{max(r['err_over_grid'] for r in gp):.4f} of it; the grid bound is a median "
                     f"{np.median([r['grid_over_old'] for r in gp]):.3f} of K 2^-23 sum |terms|")
        for acc in sorted({r["acc"] for r in gp}):
            rs = [r for r in gp if r["acc"] == acc]
            lines.append(f"  {acc}: largest {max(r['err_over_grid'] for r in rs):.4f} of the grid bound, "
                         f"{max(r['err_over_old'] for r in rs):.4f} of K 2^-23 sum |terms|")
        cz = [r for r in gp if r["data"] == "cancel" and r["K"] == 1024 and r["body"] == "mul"]
        if cz:
            lines.append(f"  exactly cancelling products, K 1024: largest accumulation error {max(r['err'] for r in cz):.4g} "
                         f"(the planted offset is 0.01)")
        for r in over[:20]:
            lines.append("  above: " + " ".join(f"{k}={v}" for k, v in r.items() if k != "part"))
    gp4 = [r for r in res if r["part"] == "gpu"]
    if gp4:
        ex4 = [r for r in gp4 if r["wrong"] == "exact"]
        # torch's default cuBLAS (reduced precision reduction on) may add split k partial sums in
        # float16 or bfloat16, outside the float32 accumulation model: its refusals are counted on a
        # line of their own, each next to the same product with the flag off (cublas_strict)
        rpr = [r for r in ex4 if r["src"] == "cublas" and (r["verdict"] != "pass" or r["first_call"] != "pass")]
        strict = {(r["dtype"], r["K"], r["data"], r["seed"], r.get("out")): r["verdict"]
                  for r in ex4 if r["src"] == "cublas_strict"}
        bad4 = [r for r in ex4 if (r["verdict"] != "pass" or r["first_call"] != "pass") and r not in rpr]
        wr4 = [r for r in gp4 if r["wrong"] != "exact" and r.get("plain_over")
               and not (r["data"] == "cancel" and r["wrong"].startswith("rel"))]
        fp4 = [r for r in wr4 if r["verdict"] == "pass"]
        lines.append(f"gpu: {len(bad4)} false refusals of {len(ex4)} correct GPU outputs (Truestar's Triton kernels with "
                     f"their own first call check, and cuBLAS); {len(fp4)} false passes of {len(wr4)} wrong outputs "
                     f"over the plain tolerance")
        if any("via" in r for r in fp4):
            from collections import Counter
            lines.append("  false passes by the part of the check that passed them: "
                         + ", ".join(f"{k} {v}" for k, v in Counter(r.get("via", "?") for r in fp4).most_common()))
            for via in sorted({r.get("via", "?") for r in fp4}):
                sub = [r for r in fp4 if r.get("via", "?") == via]
                lines.append(f"    {via}: by op " + ", ".join(f"{k} {v}" for k, v in Counter(r["op"] for r in sub).most_common())
                             + "; by data " + ", ".join(f"{k} {v}" for k, v in Counter(r["data"] for r in sub).most_common())
                             + "; by K " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["K"] for r in sub).items())))
        if any("plain_over_old" in r for r in gp4):
            ts = lambda rs: [r for r in rs if r["src"] == "truestar"]      # noqa: E731
            wr_old = [r for r in gp4 if r["wrong"] != "exact" and r.get("plain_over_old")
                      and not (r["data"] == "cancel" and r["wrong"].startswith("rel"))]
            fp_old = [r for r in wr_old if r["verdict"] == "pass"]
            lines.append(f"  plain measure, before (no stored dtype) and after (the stored dtype, as check_outputs): "
                         f"wrong outputs over it {len(wr_old)} -> {len(wr4)}, false passes {len(fp_old)} -> {len(fp4)}; "
                         f"Truestar's kernels {len(ts(fp_old))} -> {len(ts(fp4))}")
        mag = [r for r in fp4 if r.get("via") == "magnitude" and "over_correct" in r]
        if mag:
            below = [r for r in mag if r["below_correct"]]
            lines.append(f"  magnitude class: {len(below)} of {len(mag)} planted errors below the correct accumulators' "
                         f"own error at every element (no bar that passes every correct output refuses them); "
                         f"the other {len(mag) - len(below)} exceed it, largest ratio "
                         f"{max(r['over_correct'] for r in mag):.3g}, median {np.median([r['over_correct'] for r in mag]):.3g}")
            sbx = [r for r in ex4 if "sb_out" in r]
            sbw = [r for r in mag if "sb_bad" in r]
            if sbx:
                refused = [r for r in sbx if max(r["sb_out"], r["sb_alt"]) > 1.0]
                lines.append(f"  candidate bar, sum_bound + half an ulp of the store, on outputs that are their sum: "
                             f"correct outputs over it in {len(refused)} of {len(sbx)} rows (GPU {sum(r['sb_out'] > 1 for r in sbx)}, "
                             f"other accumulators {sum(r['sb_alt'] > 1 for r in sbx)}; largest {max(max(r['sb_out'], r['sb_alt']) for r in sbx):.3g}); "
                             f"planted false passes over it {sum(r['sb_bad'] > 1 for r in sbw)} of {len(sbw)}")
                for r in sorted(refused, key=lambda r: -max(r["sb_out"], r["sb_alt"]))[:12]:
                    lines.append("    correct over the candidate: " + " ".join(
                        f"{k}={r[k]}" for k in ("src", "dtype", "K", "data", "seed", "op", "out", "sb_out", "sb_alt") if k in r))
        if any("lumen" in r for r in gp4):
            from collections import Counter
            tsx = [r for r in ex4 if r["src"] == "truestar"]
            lines.append("  replay (TRUESTAR_LUMEN=1): Truestar correct outputs by route: "
                         + ", ".join(f"{k} {v}" for k, v in Counter(r.get("lumen", "?") for r in tsx).most_common()))
            rx = [r for r in tsx if "replay" in r]
            lines.append(f"  replay on Lumen rows (declared tree on the operands, exact): correct outputs refused "
                         f"{sum(r['replay'] != 'pass' for r in rx)} of {len(rx)}")
            fpt = [r for r in fp4 if r["src"] == "truestar"]
            cov = [r for r in fpt if "replay" in r]
            lines.append(f"  Truestar false passes of the check: {len(fpt)}; on Lumen exact rows {len(cov)}, of those "
                         f"the replay refuses {sum(r['replay'] != 'pass' for r in cov)}; by op on Lumen rows "
                         + ", ".join(f"{k} {v}" for k, v in Counter(r["op"] for r in cov).most_common()))
            wrt = [r for r in wr4 if "replay" in r]
            lines.append(f"  every wrong output over the plain tolerance on Lumen exact rows: replay passes "
                         f"{sum(r['replay'] == 'pass' for r in wrt)} of {len(wrt)}")
        sp = sum(strict.get((r["dtype"], r["K"], r["data"], r["seed"], r.get("out"))) == "pass" for r in rpr)
        lines.append(f"gpu cuBLAS with reduced precision reduction (torch's default): {len(rpr)} refused; "
                     f"the same product with the flag off passes for {sp} of them")
        for r in (bad4 + fp4 + rpr)[:40]:
            lines.append("  gpu: " + " ".join(f"{k}={v}" for k, v in r.items() if k != "part"))
        gg = [r for r in res if r["part"] == "gpugrid"]
        if gg:
            lines.append(f"  gpu accumulators stored in float32: {sum(r['err_over_grid'] > 1.0 for r in gg)} of {len(gg)} above "
                         f"the grid bound, largest {max(r['err_over_grid'] for r in gg):.4f} of it")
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
    if "gpu" in parts:
        gpu(res, seeds)
    if "gpuwhy" in parts:          # part 4 again, naming the part of the check that passed each false pass
        gpu(res, seeds, why=True)
    if "gpureplay" in parts:       # part 4 with TRUESTAR_LUMEN=1 and the replay compare on Lumen rows
        gpu(res, seeds, why=True, replay=True)
    if "gridprobe" in parts:
        gridprobe(res, seeds)
    print(summary(res))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
