"""Spec semantics (bit exact CPU emulator) and real semantics (float64 reference) of a Program.

`emulate` evaluates a tile program with every declared rounding applied exactly in NumPy:
float32 add, sub and mul are IEEE (NumPy float32 arithmetic), fma is computed exactly and
rounded once (`fma32`), div_rn and sqrt_rn round the float64 result once (double rounding is
innocuous for these: 53 >= 2 * 24 + 2), reductions follow their declared tree slot by slot
(trees.py). The native approximations (ex2_approx, rsqrt_approx, sqrt_approx, div_full) have no
published bit model; the emulator uses the correctly rounded value in their place and reports
`exact=False` (TS1607): for such programs the spec gives a value within the instruction's error,
not the device's bits.

`reference` is the same program with every rounding removed: float64 operations, an fma is
a * b + c, approximations are the exact functions, and every reduction is a pairwise float64
tree (fixed, so the reference has the same bits on every OS and NumPy version).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from . import trees as T
from .errors import LumenError
from .tile import NATIVE_OPS, Program
from .types import round_to


def fma32(a, b, c) -> np.ndarray:
    """IEEE fused multiply add of float32 operands, rounded once to float32 (nearest even).

    a * b is exact in float64 (48 bit product); s = p + c is rounded to float64, and its error e
    is recovered exactly (TwoSum). Rounding s to odd (if e != 0 and s is even, step one ulp
    toward e) and then to float32 gives the correctly rounded result, since float64 has more
    than 24 + 2 bits.

    Args:
        a: first factor (array like, converted to float32).
        b: second factor (array like, converted to float32).
        c: addend (array like, converted to float32).

    Returns:
        The float32 array ``fl32(a * b + c)``, broadcast from the operands.
    """
    a = np.asarray(a, dtype=np.float32).astype(np.float64)
    b = np.asarray(b, dtype=np.float32).astype(np.float64)
    c = np.asarray(c, dtype=np.float32).astype(np.float64)
    with np.errstate(all="ignore"):
        p = a * b
        s = p + c
        bb = s - p
        e = (p - (s - bb)) + (c - bb)
        bits = s.view(np.int64) if s.ndim else np.array(s).view(np.int64)
        even = (bits & 1) == 0
        fix = np.isfinite(s) & (e != 0) & even
        s2 = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
        out = s2.astype(np.float32)
        # p + c where the exact sum is zero: +0 except (-0) + (-0) (IEEE)
        out = np.where((s == 0) & (e == 0), (p + c).astype(np.float32), out)
    return out


def _rows_index(prog: Program, env: Dict[str, int]):
    sizes = [s if isinstance(s, int) else env[s.name] for s in prog.rows]
    R = int(np.prod(sizes)) if sizes else 1
    idx = np.unravel_index(np.arange(R), sizes) if sizes else ()
    return R, sizes, [i[:, None] for i in idx]


def _extent(prog: Program, env) -> int:
    s = prog.lane if prog.lane is not None else prog.rsize
    if s is None:
        return 1
    return s if isinstance(s, int) else env[s.name]


def _eval(prog: Program, inputs: Dict[str, np.ndarray], env: Dict[str, int], f64: bool):
    R, sizes, ridx = _rows_index(prog, env)
    L = _extent(prog, env)
    lane = np.arange(L)[None, :]
    dt = np.float64 if f64 else np.float32
    vals: Dict[int, np.ndarray] = {}
    native = False
    err = np.errstate(all="ignore")
    err.__enter__()
    try:
        for nid, n in enumerate(prog.nodes):
            op, a = n.op, [vals.get(x) for x in n.args]
            if op == "const":
                v = prog.const_value(nid)
                v = dt(v) if n.ty == "f32" else v
            elif op == "sym":
                v = np.int64(env[n.attr[0]])
            elif op == "lane":
                v = lane
            elif op == "lmask":
                v = lane < L
            elif op == "rowidx":
                v = ridx[n.attr[0]]
            elif op == "load":
                info = prog.loads[nid]
                arr = inputs[info.buffer]
                ix = []
                for d in info.index:
                    ix.append(ridx[d[1]] if d[0] == "row" else (lane if d[0] == "lane" else d[1]))
                v = np.asarray(arr[tuple(ix)], dtype=dt)
            elif op == "cvt_f32_s32":
                v = np.asarray(a[0]).astype(dt)
            elif op in ("add_i", "sub_i", "mul_i"):
                v = {"add_i": np.add, "sub_i": np.subtract, "mul_i": np.multiply}[op](a[0], a[1])
            elif op == "add":
                v = (a[0] + a[1]).astype(dt)
            elif op == "sub":
                v = (a[0] - a[1]).astype(dt)
            elif op == "mul":
                v = (a[0] * a[1]).astype(dt)
            elif op == "fma":
                x, y, z = a
                if len(n.attr) > 2 and n.attr[2]:     # rcp_approx (native): stand in 1 / y
                    native = True
                    y = (1.0 / np.float64(y)).astype(dt) if not f64 else 1.0 / y
                if n.attr[0]:
                    x = -x
                if n.attr[1]:
                    z = -z
                v = (x * y + z) if f64 else fma32(x, y, z)
            elif op in ("div_full", "div_rn"):
                v = (np.float64(a[0]) / np.float64(a[1])).astype(dt) if not f64 else a[0] / a[1]
            elif op == "max":
                v = np.maximum(a[0], a[1])      # NaN propagating, as max.NaN.f32
            elif op == "min":
                v = np.minimum(a[0], a[1])
            elif op == "abs":
                v = np.abs(a[0])
            elif op == "ex2_approx":
                v = np.exp2(np.float64(a[0])).astype(dt)
            elif op == "rsqrt_approx":
                v = (1.0 / np.sqrt(np.float64(a[0]))).astype(dt)
            elif op in ("sqrt_approx", "sqrt_rn"):
                v = np.sqrt(np.float64(a[0])).astype(dt)
            elif op == "select":
                v = np.where(a[0], a[1], a[2])
            elif op == "cmp":
                cop = n.attr[0]
                v = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
                     "eq": np.equal, "ne": np.not_equal}[cop](a[0], a[1])
            elif op == "and":
                v = np.logical_and(a[0], a[1])
            elif op == "or":
                v = np.logical_or(a[0], a[1])
            elif op == "not":
                v = np.logical_not(a[0])
            elif op == "reduce":
                info = prog.red[nid]
                x = np.broadcast_to(a[0], (R, L)).astype(dt)
                if f64:
                    tree = T.instantiate(T.pairwise(), L)
                else:
                    if info.tree is None:
                        raise LumenError("TS1609", f"reduction {n.attr[1]} has no tree (no schedule)")
                    tree = T.instantiate(info.tree, L)
                v = tree.evaluate(x, {"sum": "add", "max": "max", "min": "min"}[info.op],
                                  info.neutral, dtype=dt)[:, None]
            else:
                raise LumenError("TS1607", f"no spec semantics for op {op}")
            if op in NATIVE_OPS:
                native = True
            vals[nid] = v
    finally:
        err.__exit__(None, None, None)
    outs = {}
    for o in prog.outputs:
        v = np.broadcast_to(vals[o.value], (R, L) if o.lane else (R, 1))
        shape = tuple(sizes) + ((L,) if o.lane else ())
        v = np.asarray(v, dtype=np.float64).reshape(shape)
        if o.lane:   # dims are (rows..., lane); the output's own order may put the lane elsewhere
            pos = [d for d, ix in enumerate(o.index) if ix[0] == "lane"][0]
            v = np.moveaxis(v, -1, pos)
        if not f64 and o.dtype != "float32":
            v = round_to("f16" if o.dtype == "float16" else "bf16", v, "rne")
        outs[o.name] = v
    return outs, not native


def emulate(prog: Program, inputs: Dict[str, np.ndarray], env: Dict[str, int]
            ) -> Tuple[Dict[str, np.ndarray], bool]:
    """Spec semantics: ({output: float64 array of the output dtype's values}, exact). `exact` is
    False when the program uses a native approximation (TS1607): then the values are the
    correctly rounded stand ins, not device bits.

    Args:
        prog: the tile program.
        inputs: ``{canonical input name: array}``.
        env: ``{size symbol: value}``.
    """
    return _eval(prog, inputs, env, f64=False)


def reference(prog: Program, inputs: Dict[str, np.ndarray], env: Dict[str, int]
              ) -> Dict[str, np.ndarray]:
    """Real semantics: the program with every rounding removed, in float64.

    Args:
        prog: the tile program.
        inputs: ``{canonical input name: array}``.
        env: ``{size symbol: value}``.

    Returns:
        ``{output name: float64 array}``.
    """
    return _eval(prog, inputs, env, f64=True)[0]
