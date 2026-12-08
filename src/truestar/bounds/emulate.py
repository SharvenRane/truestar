"""Re-execute a program from its exported rounding model alone (docs/VERIFIER_BOUNDS.md).

This module reads only the JSON document ``truestar.bounds.export_rounding_model`` writes and uses
only NumPy: no torch, no numba, no other Truestar code. It evaluates every kernel output as the
document states it, vectorized over the output's points: each node in the format the model says
it holds, each arithmetic step rounded once to its stated format (NumPy's float32 and float64
operations are IEEE round to nearest even), each sum added term by term in index order into a
float64 accumulator that starts at +0.0, each top level product of a sum taken exactly in float64,
each order free sum on its integer grid, each store rounded to float32 and then to a 16 bit output
dtype. Layout steps move data exactly.

For a model whose ``emulation`` is "exact" the result has the compiled CPU executor's bits (NaN
payloads aside); tests/test_bounds_export.py checks it. Nodes marked ``libm`` (exp, log, tanh, ...)
use NumPy's functions, which are not the platform libm the compiled code calls, so a "bounded"
model is reproduced within the stated ulps, not bit for bit.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Dict, List, Sequence

import numpy as np

F16, BF16, F32, F64, I64, BOOL = "float16", "bfloat16", "float32", "float64", "int64", "bool"
_NP = {F32: np.float32, F64: np.float64, I64: np.int64, BOOL: np.bool_}


class EmulationError(ValueError):
    """The document holds a step or node this emulator does not run (its ``emulation`` is
    "unsupported"), or an input does not fit it."""


def round_bf16(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to bfloat16 (nearest even, overflow to infinity), as float32.

    Args:
        x: an array, converted to float32 first.

    Returns:
        A float32 array whose values are bfloat16 values.
    """
    f = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    b = f.view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    out = r.view(np.float32).copy()
    nan = np.isnan(f)
    out[nan] = f[nan]
    return out


def round_to(x: np.ndarray, fmt: str) -> np.ndarray:
    """x rounded to ``fmt`` (round to nearest even), returned in the format that holds it.

    Args:
        x: an array.
        fmt: "float64", "float32", "float16" or "bfloat16".

    Returns:
        A float64 or float32 array (16 bit values come back as float32, which holds them exactly).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        if fmt == F64:
            return np.asarray(x, dtype=np.float64)
        y = np.asarray(x).astype(np.float32)
        if fmt == F32:
            return y
        if fmt == F16:
            return y.astype(np.float16).astype(np.float32)
        if fmt == BF16:
            return round_bf16(y)
    raise EmulationError(f"unknown format {fmt!r}")


def decode(data: Dict[str, Any], dtype: str, shape: Sequence[int]) -> np.ndarray:
    """A constant tensor of the document as an array in its storage format (16 bit values as float32).

    Args:
        data: the ``data`` entry of a slot (``encoding``, ``base64``).
        dtype: the slot dtype.
        shape: the slot shape.

    Returns:
        The array.
    """
    if "base64" not in data:
        raise EmulationError("the document lists this constant by hash only (exported with params=False); "
                             "pass it in constants=")
    raw = base64.b64decode(data["base64"])
    if data["encoding"] == "bfloat16_bits_le":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).reshape(shape).copy()
    a = np.frombuffer(raw, dtype=np.dtype({"float16": "<f2", "float32": "<f4", "float64": "<f8",
                                            "int64": "<i8", "int32": "<i4", "bool": "|b1",
                                            "uint8": "|u1", "int8": "|i1", "int16": "<i2"}[dtype]))
    a = a.reshape(shape).copy()
    return a.astype(np.float32) if dtype == F16 else a


def _const(v):
    if isinstance(v, bool):
        return np.bool_(v)
    if isinstance(v, str):
        if v.startswith(("0x", "-0x")):
            return np.float64(float.fromhex(v))
        return np.float64(float(v))
    return np.float64(v)


def _max(a, b):
    # the CPU kernels' maximum (kernel/cpu_backend.py _max): NaN wins, a zero tie is a + b
    take_a = (a > b) | np.isnan(a)
    zt = (a == b) & (a == 0)
    return np.where(take_a, a, np.where(zt, a + b, b))


def _min(a, b):
    take_a = (a < b) | np.isnan(a)
    zt = (a == b) & (a == 0)
    return np.where(take_a, a, np.where(zt, -((-a) + (-b)), b))


def _cast(x, t):
    return np.asarray(x).astype(_NP[t]) if np.asarray(x).dtype != _NP[t] else np.asarray(x)


_OS_BITS = 39


def _os_exp(v):
    a = np.abs(v)
    ok = np.isfinite(v) & (v != 0)
    e = np.frexp(np.where(ok, a, 1.0))[1].astype(np.int64)
    return np.where(ok, np.maximum(e + 126, 1), 1)


def _os_q(v, emax):
    a = np.abs(v)
    ok = np.isfinite(v) & (v != 0)
    av = np.where(ok, a, 1.0)
    ee = np.maximum(np.frexp(av)[1].astype(np.int64) + 126, 1)
    m = np.ldexp(av, (150 - ee).astype(np.int32)).astype(np.int64)
    sh = ee - emax + (_OS_BITS - 24)
    up = np.left_shift(m, np.clip(sh, 0, 62))
    s = np.clip(-sh, 1, 62)
    hi = np.right_shift(m, s)
    rem = m & (np.left_shift(np.int64(1), s) - 1)
    half = np.left_shift(np.int64(1), s - 1)
    down = hi + ((rem > half) | ((rem == half) & ((hi & 1) == 1))).astype(np.int64)
    q = np.where(sh >= 0, up, down)
    q = np.where(v < 0, -q, q)
    return np.where(ok, q, 0)


def _os_finish(tot, emax, nan, pinf, ninf):
    with np.errstate(over="ignore", invalid="ignore"):
        f = tot.astype(np.float32)
        L = emax - 126 - _OS_BITS
        small = L < -126
        r_small = (f * np.ldexp(np.float32(1.0), np.where(small, L + 64, 0).astype(np.int32)).astype(np.float32)
                   ) * np.float32(2.0 ** -64)
        r_big = f * np.ldexp(np.float32(1.0), np.where(small, 0, L).astype(np.int32)).astype(np.float32)
        r = np.where(small, r_small, r_big).astype(np.float64)
        r = np.where(tot == 0, 0.0, r)
        r = np.where(ninf > 0, -np.inf, r)
        r = np.where(pinf > 0, np.inf, r)
        r = np.where((nan > 0) | ((pinf > 0) & (ninf > 0)), np.nan, r)
    return r


class _Kernel:
    def __init__(self, step: Dict[str, Any], env: Dict[int, np.ndarray]):
        self.step = step
        self.nodes = step["nodes"]
        self.sizes = step["axes"]
        self.bufs = {}
        for name, b in step["buffers"].items():
            a = env[b["slot"]]
            shape = tuple(b["shape"])
            if a.shape != shape:
                a = a.reshape(shape)
            if a.dtype != np.float64:
                a = a.astype(np.float32)
            self.bufs[name] = a

    def run(self, out: Dict[str, Any]) -> np.ndarray:
        # one universe of axes for this output: its own axes, then every reduction axis
        order = list(out["axes"])
        for n in self.nodes:
            if n["kind"] == "reduce" and n["axis"] not in order:
                order.append(n["axis"])
        self.order = order
        self.pos = {a: i for i, a in enumerate(order)}
        self.memo: Dict[int, np.ndarray] = {}
        v = self.ev(out["expr"])
        full = np.broadcast_to(v, tuple(self.sizes[a] for a in out["axes"]) + (1,) * (len(order) - len(out["axes"])))
        full = full.reshape(tuple(self.sizes[a] for a in out["axes"]))
        with np.errstate(over="ignore", invalid="ignore"):
            res = np.asarray(full).astype(np.float64) if out["dtype"] == F64 else np.asarray(full).astype(np.float32)
            if out["dtype"] in (F16, BF16):
                res = round_to(res, out["dtype"])
        return res

    def iota(self, axis: str) -> np.ndarray:
        shape = [1] * len(self.order)
        shape[self.pos[axis]] = self.sizes[axis]
        return np.arange(self.sizes[axis], dtype=np.int64).reshape(shape)

    def ev(self, i: int) -> np.ndarray:
        if i in self.memo:
            return self.memo[i]
        n = self.nodes[i]
        k = n["kind"]
        U = len(self.order)
        with np.errstate(all="ignore"):
            if k == "const":
                v = np.asarray(_const(n["value"])).reshape((1,) * U)
            elif k == "dim":
                v = np.full((1,) * U, float(n["value"]))
            elif k == "index":
                v = self.iota(n["axis"])
            elif k == "load":
                v = self.load(n)
            elif k == "unary":
                v = self.unary(n, self.ev(n["x"]))
            elif k == "binary":
                v = self.binary(n, self.ev(n["a"]), self.ev(n["b"]))
            elif k == "where":
                c, a, b = self.ev(n["cond"]), self.ev(n["a"]), self.ev(n["b"])
                t = n["holds"]
                v = np.where(c.astype(bool), _cast(a, t), _cast(b, t))
            elif k == "reduce":
                v = self.reduce(n)
            else:
                raise EmulationError(f"node kind {k!r}")
        v = np.asarray(v)
        if v.ndim < U:
            v = v.reshape((1,) * (U - v.ndim) + v.shape)
        self.memo[i] = v
        return v

    def load(self, n) -> np.ndarray:
        buf = self.bufs[n["buffer"]]
        idx, valid = [], None
        for d, a in enumerate(n["index"]):
            if "axis" in a:
                idx.append(self.iota(a["axis"]))
                continue
            if "const" in a:
                idx.append(np.full((1,) * len(self.order), a["const"], dtype=np.int64))
                continue
            num = np.full((1,) * len(self.order), a["offset"], dtype=np.int64)
            for t in a["terms"]:
                x = (self.iota(t["axis"]) * t["mul"]) // t["div"]
                if t["mod"]:
                    x = x % t["mod"]
                num = num + t["coeff"] * x
            ok = np.ones_like(num, dtype=bool)
            if a["exact"] != 1:
                ok = ok & (num % a["exact"] == 0)
                num = num // a["exact"]
            ok = ok & (num >= 0) & (num < buf.shape[d])
            valid = ok if valid is None else (valid & ok)
            idx.append(np.clip(num, 0, buf.shape[d] - 1))
        idx = np.broadcast_arrays(*idx) if idx else []
        v = buf[tuple(idx)] if idx else buf.reshape((1,) * len(self.order))
        if n["pad"] is not None:
            pad = float(n["pad"])
            if valid is None:
                valid = np.ones((1,) * len(self.order), dtype=bool)
            v = np.where(np.broadcast_to(valid, v.shape), v.astype(np.float64), pad)
        return v.astype(_NP[n["holds"]])

    def unary(self, n, x) -> np.ndarray:
        op, rounds = n["op"], n.get("rounds") or []
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "not":
            return ~x.astype(bool)
        if op == "round32":
            return x.astype(np.float32)
        if op.startswith("rnd_"):
            return round_to(x.astype(np.float32), op[4:]).astype(np.float64)
        xf = x.astype(np.float64) if x.dtype.kind in "iub" else x
        if op == "sqrt":
            r = np.sqrt(xf.astype(_NP[rounds[0]]))
            return r.astype(_NP[n["holds"]])
        if op == "rsqrt":
            if n.get("math") == "round_once":
                return (1.0 / np.sqrt(xf.astype(np.float64))).astype(np.float32)
            s = np.sqrt(xf.astype(_NP[rounds[0]])).astype(np.float64)
            r = 1.0 / s
            return np.where(xf > 0, r, np.where(xf == 0, np.inf, np.nan))
        if op == "sigmoid":
            e = xf.astype(_NP[rounds[0]])
            pos = 1.0 / (1.0 + np.exp(-e).astype(np.float64))
            ex = np.exp(e).astype(np.float64)
            return np.where(xf >= 0, pos, ex / (1.0 + ex))
        fn = {"exp": np.exp, "log": np.log, "tanh": np.tanh, "cos": np.cos, "sin": np.sin,
              "expm1": np.expm1}.get(op)
        if op == "erf":
            fn = np.vectorize(math.erf, otypes=[np.float64])
        if fn is None:
            raise EmulationError(f"unary op {op!r}")
        t = rounds[0] if rounds else F64
        return np.asarray(fn(xf.astype(_NP[t]))).astype(_NP[t]).astype(_NP[n["holds"]])

    def binary(self, n, a, b) -> np.ndarray:
        op = n["op"]
        if op in ("add", "sub", "mul", "div"):
            t = (n.get("rounds") or [I64])[0]
            aa, bb = _cast(a, t), _cast(b, t)
            r = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[op](aa, bb)
            return np.asarray(r).astype(_NP[n["holds"]])
        if op in ("maximum", "minimum"):
            t = n["holds"]
            aa, bb = _cast(a, t), _cast(b, t)
            return (_max if op == "maximum" else _min)(aa, bb)
        cmp = {"lt": np.less, "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal,
               "eq": np.equal, "ne": np.not_equal, "and": np.logical_and, "or": np.logical_or}
        if op in cmp:
            if op in ("and", "or"):
                return cmp[op](a.astype(bool), b.astype(bool))
            return cmp[op](a, b)
        raise EmulationError(f"binary op {op!r}")

    def reduce(self, n) -> np.ndarray:
        ax = self.pos[n["axis"]]
        K = self.sizes[n["axis"]]
        body = self.nodes[n["body"]]
        if n["op"] == "sum" and n["terms"] == "exact_products":
            terms = self.ev(body["a"]).astype(np.float64) * self.ev(body["b"]).astype(np.float64)
        else:
            terms = self.ev(n["body"])
            if n["op"] == "osum":
                terms = terms.astype(np.float32).astype(np.float64)
            else:
                terms = terms.astype(np.float64)
        shape = list(terms.shape)
        shape[ax] = K
        terms = np.broadcast_to(terms, shape)
        sl = [slice(None)] * terms.ndim
        if n["op"] == "osum":
            emax = _os_exp(terms).max(axis=ax, keepdims=True) if K else np.ones_like(terms[..., :0])
            q = _os_q(terms, emax)
            tot = q.sum(axis=ax, keepdims=True, dtype=np.int64)
            cnt = lambda m: m.sum(axis=ax, keepdims=True)  # noqa: E731
            return _os_finish(tot, emax, cnt(np.isnan(terms)), cnt(terms == np.inf), cnt(terms == -np.inf))
        out_shape = list(shape)
        out_shape[ax] = 1
        at = _NP[n.get("accumulator") or "float64"]     # the compiled kernels state float64
        acc = np.full(out_shape, 0.0 if n["op"] == "sum" else (-np.inf if n["op"] == "max" else np.inf), dtype=at)
        if at != np.float64:
            terms = terms.astype(at)
        for j in range(K):
            sl[ax] = slice(j, j + 1)
            t = terms[tuple(sl)]
            if n["op"] == "sum":
                acc = (acc + t).astype(at)
            elif n["op"] == "max":
                acc = _max(acc, t)
            else:
                acc = _min(acc, t)
        return acc.astype(np.float64) if at != np.float64 else acc


def _canonical_nan(a: np.ndarray) -> np.ndarray:
    if a.dtype == np.float32 and np.isnan(a).any():
        a = a.copy()
        a.view(np.uint32)[np.isnan(a)] = 0x7FC00000
    return a


def _layout(step: Dict[str, Any], env: Dict[int, np.ndarray]) -> np.ndarray:
    op, a = step["op"], step["attrs"]
    xs = [env[s] for s in step["inputs"]]
    x = xs[0]
    if op == "reshape":
        return x.reshape(step["shape"])
    if op == "permute":
        return np.transpose(x, a["dims"])
    if op == "expand":
        return np.broadcast_to(x, step["shape"]).copy()
    if op == "select":
        return np.take(x, a["index"], axis=a["dim"])
    if op == "slice":
        d = a["dim"] % x.ndim
        sl = [slice(None)] * x.ndim
        sl[d] = slice(a.get("start"), a.get("end"), a.get("step", 1))
        return x[tuple(sl)]
    if op == "cat":
        return np.concatenate(xs, axis=a["dim"])
    raise EmulationError(f"layout op {op!r}")


def emulate(model: Dict[str, Any], inputs: Sequence[np.ndarray],
            constants: Dict[int, np.ndarray] = None) -> List[np.ndarray]:
    """Run a program from its rounding model with NumPy.

    Args:
        model: the dict ``export_rounding_model`` returns (or its JSON, loaded).
        inputs: one array per program input (any float dtype; rounded to the slot dtype as the
            compiled executor casts its inputs, SEM-GEN-4).
        constants: arrays for constant slots exported without data (slot number to array), optional.

    Returns:
        One array per program output: float32 for float32 outputs, float32 arrays holding the
        16 bit values for float16 and bfloat16 outputs, float64 for float64 outputs, integer and
        bool arrays as stored. Every NaN of a float32 output is the canonical quiet NaN.

    Raises:
        EmulationError: when a step is not emulated (``emulation`` "unsupported") or an input does
            not match its slot.
    """
    env: Dict[int, np.ndarray] = {}
    slots = {s["slot"]: s for s in model["slots"]}
    if len(inputs) != len(model["inputs"]):
        raise EmulationError(f"the model takes {len(model['inputs'])} inputs, got {len(inputs)}")
    for s, x in zip(model["inputs"], inputs):
        meta = slots[s]
        x = np.asarray(x)
        if list(x.shape) != list(meta["shape"]):
            raise EmulationError(f"input {meta['name']} has shape {list(x.shape)}, the model {meta['shape']}")
        if meta.get("rounding"):
            x = round_to(x.astype(np.float64), meta["rounding"]["to"])
        env[s] = x
    for s, meta in slots.items():
        if meta["role"] == "constant":
            if constants and s in constants:
                env[s] = np.asarray(constants[s])
            else:
                env[s] = decode(meta["data"], meta["dtype"], meta["shape"])
    for st in model["steps"]:
        if st["emulation"] == "unsupported":
            raise EmulationError(f"step {st['index']} ({st['name']}): {st.get('reason', 'no rounding model')}")
        if "nodes" in st:
            k = _Kernel(st, env)
            for o in st["outputs"]:
                r = k.run(o)
                env[o["slot"]] = r.reshape(slots[o["slot"]]["shape"]) if slots[o["slot"]]["shape"] != list(r.shape) \
                    else r
        else:
            env[st["out"]] = _layout(st, env)
    return [_canonical_nan(env[s]) for s in model["outputs"]]
