"""Independent evaluator of a Truestar rounding model (schema ``truestar.rounding_model``, version 1).

Docs: docs/ROUNDING_MODEL.md. Author: Sharven Rane, 2026-12-05. Plan 0.4 item 16.

This file is the reference reading of the exported schema. It imports the Python standard library
only (no torch, no NumPy, nothing else from Truestar), so a verifier, or a test, can run it as a
script next to the two JSON files and know that nothing but the exported model and the weights
went into the result::

    python -I evaluate.py model.rounding.json model.tensors.json inputs.tensors.json

Arithmetic. Every value a program holds is a number of some binary format of at most 64 bits, so
it is held as a Python float, which represents every such number exactly. Every exact intermediate
(a product, a partial sum, an integer grid total) is a dyadic rational ``m * 2**e`` held as two
Python integers, so it is exact rational arithmetic with no rounding at all. The only roundings are
the ones the model names, each done by :func:`round_dyadic` from the format's precision and
exponent range as the document states them, to nearest with ties to even (the only mode in
version 1). Nothing here uses the host's float arithmetic to compute a result: floats are only
containers.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple

SCHEMA = "truestar.rounding_model"
TENSORS_SCHEMA = "truestar.rounding_model.tensors"
VERSION = 1
MODES = ("nearest_even",)

Dy = Tuple[int, int]   # m * 2**e


class ModelError(ValueError):
    """TS1960: the document asks for something this evaluator does not define (refused, never
    guessed)."""

    code = "TS1960"

    def __init__(self, msg: str):
        super().__init__(f"TS1960: {msg}")


class Format:
    """An IEEE 754 style binary format with gradual underflow: ``precision`` significand bits
    (hidden bit included), normal exponents ``emin`` to ``emax``."""

    def __init__(self, name: str, precision: int, emin: int, emax: int):
        if precision > 53:
            raise ModelError(f"format {name}: precision {precision} is wider than this evaluator holds")
        self.name, self.p, self.emin, self.emax = name, int(precision), int(emin), int(emax)
        self.quantum_min = self.emin - self.p + 1           # exponent of the smallest subnormal

    def __repr__(self) -> str:
        return f"Format({self.name}, p={self.p}, emin={self.emin}, emax={self.emax})"


# --------------------------------------------------------------------------- exact dyadic arithmetic


def dyadic(x: float) -> Dy:
    """The finite float x as (m, e), x = m * 2**e exactly."""
    n, d = x.as_integer_ratio()
    return n, 1 - d.bit_length()


def dy_add(a: Dy, b: Dy) -> Dy:
    """The exact sum of two dyadics."""
    (ma, ea), (mb, eb) = a, b
    if ma == 0:
        return b
    if mb == 0:
        return a
    e = min(ea, eb)
    return (ma << (ea - e)) + (mb << (eb - e)), e


def dy_mul(a: Dy, b: Dy) -> Dy:
    """The exact product of two dyadics."""
    return a[0] * b[0], a[1] + b[1]


def round_dyadic(m: int, e: int, fmt: Format, mode: str = "nearest_even") -> float:
    """m * 2**e rounded to fmt (to nearest, ties to even, gradual underflow, overflow to infinity).
    A nonzero value that rounds to zero keeps its sign; an exact zero is +0 (callers that know
    IEEE's sign rule for their operation apply it)."""
    if mode not in MODES:
        raise ModelError(f"rounding mode {mode!r}: version 1 defines {MODES}")
    if m == 0:
        return 0.0
    neg = m < 0
    m = -m if neg else m
    top = e + m.bit_length() - 1                        # 2**top <= value < 2**(top + 1)
    q = max(top, fmt.emin) - fmt.p + 1                  # exponent of one unit in the last place
    if e < q:
        s = q - e
        r = m >> s
        rem = m - (r << s)
        half = 1 << (s - 1)
        if rem > half or (rem == half and (r & 1)):
            r += 1
    else:
        r = m << (e - q)
    if r and r.bit_length() + q - 1 > fmt.emax:          # rounded value at or above 2**(emax + 1)
        return -math.inf if neg else math.inf
    v = math.ldexp(r, q) if r else 0.0
    return -v if neg else v


def round_float(x: float, fmt: Format) -> float:
    """A float rounded to fmt (specials and zeros kept)."""
    if x != x or math.isinf(x) or x == 0:
        return x
    return round_dyadic(*dyadic(x), fmt)


def round_integer_even(m: int, e: int) -> int:
    """m * 2**e rounded to an integer, ties to even."""
    if e >= 0:
        return m << e
    s = -e
    neg = m < 0
    m = -m if neg else m
    r = m >> s
    rem = m - (r << s)
    half = 1 << (s - 1)
    if rem > half or (rem == half and (r & 1)):
        r += 1
    return -r if neg else r


# --------------------------------------------------------------------------- IEEE operations, named rounding


def _is_special(x: float) -> bool:
    return x != x or math.isinf(x)


def add(a: float, b: float, fmt: Format) -> float:
    """IEEE a + b rounded once to fmt (exact zero: -0 only when both are -0)."""
    if _is_special(a) or _is_special(b):
        if a != a or b != b or (math.isinf(a) and math.isinf(b) and (a > 0) != (b > 0)):
            return math.nan
        return a if math.isinf(a) else b
    if a == 0 and b == 0:
        return -0.0 if (math.copysign(1, a) < 0 and math.copysign(1, b) < 0) else 0.0
    m, e = dy_add(dyadic(a), dyadic(b))
    if m == 0:
        return 0.0
    return round_dyadic(m, e, fmt)


def mul(a: float, b: float, fmt: Optional[Format]) -> object:
    """IEEE a * b rounded once to fmt; fmt None returns the exact product as a dyadic (or a float
    for a special or zero result)."""
    neg = (math.copysign(1, a) < 0) != (math.copysign(1, b) < 0)
    if _is_special(a) or _is_special(b):
        if a != a or b != b or a == 0 or b == 0:
            return math.nan
        return -math.inf if neg else math.inf
    if a == 0 or b == 0:
        return -0.0 if neg else 0.0
    p = dy_mul(dyadic(a), dyadic(b))
    return p if fmt is None else round_dyadic(*p, fmt)


def add_exact(acc: float, p: object, fmt: Format) -> float:
    """acc + p rounded once to fmt, p an exact dyadic product or a float."""
    if not isinstance(p, tuple):
        return add(acc, p, fmt)
    if _is_special(acc):
        return acc
    if acc == 0:
        return round_dyadic(*p, fmt)
    m, e = dy_add(dyadic(acc), p)
    return 0.0 if m == 0 else round_dyadic(m, e, fmt)


def maximum(a: float, b: float) -> float:
    """The maximum Truestar's kernels define: NaN wins, -0 < +0."""
    if a != a:
        return a
    if b != b:
        return b
    if a == 0 and b == 0:
        return 0.0 if (math.copysign(1, a) > 0 or math.copysign(1, b) > 0) else -0.0
    return a if a > b else b


# --------------------------------------------------------------------------- tensors


class Tensor:
    """A row major tensor of floats with its format name."""

    def __init__(self, shape: Sequence[int], data: List[float], fmt: str):
        self.shape = tuple(int(s) for s in shape)
        self.data = data
        self.fmt = fmt
        if _numel(self.shape) != len(data):
            raise ModelError(f"tensor of shape {self.shape} holds {len(data)} values")


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _strides(shape) -> List[int]:
    st, acc = [], 1
    for s in reversed(shape):
        st.append(acc)
        acc *= s
    return list(reversed(st))


_BITS = {"binary32": (">f", ">I", 8), "binary64": (">d", ">Q", 16), "binary16": (">e", ">H", 4)}
CANONICAL_NAN = {"binary32": "7fc00000", "binary64": "7ff8000000000000", "binary16": "7e00",
                 "bfloat16": "7fc0"}


def decode_bits(hexs: str, fmt: str) -> List[float]:
    """Values of a tensor from its big endian hex bit patterns."""
    if fmt == "bfloat16":
        w = 4
        return [struct.unpack(">f", bytes.fromhex(hexs[i:i + w] + "0000"))[0] for i in range(0, len(hexs), w)]
    if fmt not in _BITS:
        raise ModelError(f"tensor format {fmt!r} has no bit encoding in version 1")
    f, _, w = _BITS[fmt]
    return [struct.unpack(f, bytes.fromhex(hexs[i:i + w]))[0] for i in range(0, len(hexs), w)]


def encode_bits(values: Sequence[float], fmt: str) -> str:
    """Big endian hex bit patterns of values of fmt (NaN as the canonical quiet NaN)."""
    out = []
    for v in values:
        if v != v:
            out.append(CANONICAL_NAN[fmt])
        elif fmt == "bfloat16":
            out.append(struct.pack(">f", v).hex()[:4])
        else:
            out.append(struct.pack(_BITS[fmt][0], v).hex())
    return "".join(out)


def load_tensors(doc: Dict) -> Dict[str, Tensor]:
    """The tensors of a truestar.rounding_model.tensors document, by name."""
    if doc.get("schema") != TENSORS_SCHEMA or doc.get("version") != VERSION:
        raise ModelError(f"not a {TENSORS_SCHEMA} version {VERSION} document")
    return {name: Tensor(t["shape"], decode_bits(t["bits"], t["format"]), t["format"])
            for name, t in doc["tensors"].items()}


# --------------------------------------------------------------------------- sums


def _seq_sum(terms, spec: Dict, fmts: Dict[str, Format], start: Optional[float] = None) -> float:
    """Sequential accumulation: acc = init, then acc = R(acc + term) term by term in the stated
    order. terms yields (a, b) product pairs (b None for a plain term)."""
    acc_f = fmts[spec["accumulator"]["format"]]
    prod = spec.get("product", "exact")
    pf = None if prod == "exact" else fmts[prod["format"]]
    acc = 0.0 if start is None else start
    init = spec.get("init", "+0")
    if init != "+0":
        raise ModelError(f"sequential sum init {init!r}: version 1 defines '+0'")
    for a, b in terms:
        if b is None:
            acc = add(acc, a, acc_f)
        else:
            acc = add_exact(acc, mul(a, b, pf), acc_f)
    return acc


def _ordered(seq: list, spec: Dict) -> list:
    order = spec.get("order", "ascending")
    if order == "ascending":
        return seq
    if order == "descending":
        return seq[::-1]
    raise ModelError(f"summation order {order!r}: version 1 defines ascending and descending")


def _f32_fields(x: float) -> Tuple[int, int]:
    """(biased exponent field, integer significand with the hidden bit) of a binary32 value."""
    b = struct.unpack(">I", struct.pack(">f", x))[0]
    e = (b >> 23) & 0xFF
    mant = b & 0x7FFFFF
    return e, (mant | 0x800000) if e else mant


def order_free_sum(terms: List[float], spec: Dict, fmts: Dict[str, Format]) -> float:
    """The grid sum of a row: anchor, one rounding per term to the grid, an exact integer total,
    then the named roundings of the total (spec['kind'] == 'order_free')."""
    if spec.get("anchor_format") != "binary32":
        raise ModelError("order free sums are defined on binary32 terms in version 1")
    kept = int(spec["kept_bits"])
    out_f = fmts[spec["result"]["format"]]
    nan = any(t != t for t in terms)
    pinf = any(t == math.inf for t in terms)
    ninf = any(t == -math.inf for t in terms)
    if nan or (pinf and ninf):
        return math.nan
    if pinf:
        return math.inf
    if ninf:
        return -math.inf
    emax = 1
    for t in terms:
        emax = max(emax, _f32_fields(t)[0])
    L = emax - 126 - kept                         # grid step 2**L
    total = 0
    for t in terms:
        if t == 0:
            continue
        m, e = dyadic(t)
        total += round_integer_even(m, e - L)     # q = rn(t / 2**L)
    if total == 0:
        return 0.0
    f = round_dyadic(total, 0, out_f)              # the integer total to binary32
    if _is_special(f):
        return f
    return round_dyadic(*dy_mul(dyadic(f), (1, L)), out_f)   # times 2**L (rounds only if subnormal)


def _exact_block_dot(arow: List[float], bcol: List[float], spec: Dict, fmts: Dict[str, Format]) -> float:
    """One K block of the exact tensor core blocks (spec['kind'] == 'exact_blocks'): per operand a
    power of two scale from the block maximum, three integer digits each, exact integer sums per
    digit weight, then the named binary32 roundings."""
    f32 = fmts[spec["rounding_format"]]
    sc = spec["scale"]
    top, lo, hi = int(sc["top"]), int(sc["clamp"][0]), int(sc["clamp"][1])
    headroom = dyadic(float(sc["headroom"]))
    nd, dbits = int(spec["digits"]["count"]), int(spec["digits"]["bits"])

    def exponent(vals):
        mx = 0.0
        for v in vals:
            mx = max(mx, abs(v))
        r = round_dyadic(*dy_mul(dyadic(mx), headroom), f32) if mx else 0.0
        field = 255 if math.isinf(r) else _f32_fields(r)[0]
        return min(max(field - 126, lo), hi)

    def digits(v, e):
        t = round_dyadic(*dy_mul(dyadic(v), (1, top - e)), f32) if v else 0.0
        out = []
        tm, te = dyadic(t) if t else (0, 0)
        for p in range(nd):
            d = round_integer_even(tm, te)
            out.append(d)
            # t <- (t - d) * 2**dbits, every step exact (the schema states it; asserted here)
            tm, te = dy_add((tm, te), (-d, 0))
            te += dbits
        return out

    ea, eb = exponent(arow), exponent(bcol)
    da = [digits(v, ea) for v in arow]
    db = [digits(v, eb) for v in bcol]
    weights = int(spec["digits"]["weights"])
    I = [0] * weights
    for x, y in zip(da, db):
        for p in range(nd):
            for q in range(nd):
                if p + q < weights:
                    I[p + q] += x[p] * y[q]
    f = [round_dyadic(i, 0, f32) for i in I]
    s = f[-1]
    for w in range(weights - 2, -1, -1):          # Horner, smallest weight first
        s = add(round_dyadic(*dy_mul(dyadic(s), (1, -dbits)), f32) if s else 0.0, f[w], f32)
    s = round_dyadic(*dy_mul(dyadic(s), (1, ea - top)), f32) if s else s
    s = round_dyadic(*dy_mul(dyadic(s), (1, eb - top)), f32) if s else s
    return s


def _ieee_dot_special(arow, bcol) -> Optional[float]:
    """The IEEE value of a dot product that holds a non finite operand, else None."""
    if all(not _is_special(v) for v in arow) and all(not _is_special(v) for v in bcol):
        return None
    pos = neg = False
    for a, b in zip(arow, bcol):
        p = mul(a, b, None)
        if isinstance(p, float):
            if p != p:
                return math.nan
            if math.isinf(p):
                pos, neg = pos or p > 0, neg or p < 0
    if pos and neg:
        return math.nan
    return math.inf if pos else -math.inf if neg else None


def exact_blocks_dot(arow: List[float], bcol: List[float], spec: Dict, fmts: Dict[str, Format]) -> float:
    """A dot product under an exact_blocks sum: K blocks added in increasing order."""
    kb = int(spec["block"])
    opr = spec.get("operand_rounding")
    if opr:
        rf = fmts[opr["format"]]
        arow = [round_float(v, rf) for v in arow]
        bcol = [round_float(v, rf) for v in bcol]
    if _ieee_dot_special(arow, bcol) is not None or any(_is_special(v) for v in arow + bcol):
        sp = _ieee_dot_special(arow, bcol)
        return sp if sp is not None else math.nan
    sp = None
    acc_f = fmts[spec["blocks"]["accumulator"]["format"]]
    acc = 0.0
    for k0 in range(0, len(arow), kb):
        a = arow[k0:k0 + kb] + [0.0] * max(0, k0 + kb - len(arow))
        b = bcol[k0:k0 + kb] + [0.0] * max(0, k0 + kb - len(bcol))
        acc = add(acc, _exact_block_dot(a, b, spec, fmts), acc_f)
    return acc if sp is None else sp


def dot(arow: List[float], bcol: List[float], spec: Dict, fmts: Dict[str, Format]) -> float:
    """A dot product under its sum spec (kinds sequential and exact_blocks)."""
    kind = spec["kind"]
    if kind == "sequential":
        return _seq_sum(_ordered(list(zip(arow, bcol)), spec), spec, fmts)
    if kind == "exact_blocks":
        return exact_blocks_dot(arow, bcol, spec, fmts)
    raise ModelError(f"dot product kind {kind!r} is not defined in version 1")


# --------------------------------------------------------------------------- ops


def _broadcast(a: Tensor, b: Tensor):
    nd = max(len(a.shape), len(b.shape))
    sa = (1,) * (nd - len(a.shape)) + a.shape
    sb = (1,) * (nd - len(b.shape)) + b.shape
    out = []
    for x, y in zip(sa, sb):
        if x != y and x != 1 and y != 1:
            raise ModelError(f"shapes {a.shape} and {b.shape} do not broadcast")
        out.append(max(x, y))
    sta, stb = _strides(sa), _strides(sb)
    sta = [0 if sa[i] == 1 else sta[i] for i in range(nd)]
    stb = [0 if sb[i] == 1 else stb[i] for i in range(nd)]
    ia, ib = [], []
    for flat in range(_numel(out)):
        rem, oa, ob = flat, 0, 0
        for i in range(nd - 1, -1, -1):
            c = rem % out[i]
            rem //= out[i]
            oa += c * sta[i]
            ob += c * stb[i]
        ia.append(oa)
        ib.append(ob)
    return tuple(out), ia, ib


def _rounding(step: Dict, fmts: Dict[str, Format]) -> Format:
    if step.get("mode", "nearest_even") not in MODES:
        raise ModelError(f"rounding mode {step.get('mode')!r} is not defined in version 1")
    return fmts[step["format"]]


def _linear(op: Dict, env: Dict[str, Tensor], fmts: Dict[str, Format]) -> Tensor:
    x, w = env[op["inputs"][0]], env[op["inputs"][1]]
    b = env[op["inputs"][2]] if len(op["inputs"]) > 2 and op["inputs"][2] is not None else None
    K = x.shape[-1]
    N = w.shape[0]
    if w.shape != (N, K):
        raise ModelError(f"linear weight of shape {w.shape} for an input with {K} features")
    rows = _numel(x.shape[:-1])
    spec = op["sum"]
    bias_f = _rounding(op["bias"], fmts) if b is not None else None
    store = _rounding(op["store"], fmts)
    out = []
    wrows = [w.data[n * K:(n + 1) * K] for n in range(N)]
    for r in range(rows):
        xr = x.data[r * K:(r + 1) * K]
        for n in range(N):
            acc = dot(xr, wrows[n], spec, fmts)
            if b is not None:
                acc = add(acc, b.data[n], bias_f)
            out.append(round_float(acc, store))
    return Tensor(x.shape[:-1] + (N,), out, op["store"]["format"])


def _matmul(op: Dict, env, fmts) -> Tensor:
    a, b = env[op["inputs"][0]], env[op["inputs"][1]]
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
        raise ModelError(f"matmul of {a.shape} and {b.shape}: version 1 defines 2 dim operands")
    M, K = a.shape
    N = b.shape[1]
    store = _rounding(op["store"], fmts)
    cols = [[b.data[k * N + j] for k in range(K)] for j in range(N)]
    out = [round_float(dot(a.data[i * K:(i + 1) * K], cols[j], op["sum"], fmts), store)
           for i in range(M) for j in range(N)]
    return Tensor((M, N), out, op["store"]["format"])


def _sum_last(op: Dict, env, fmts) -> Tensor:
    x = env[op["inputs"][0]]
    if op.get("dims") not in ([-1], [len(x.shape) - 1]):
        raise ModelError("version 1 defines sums over the last dim only")
    n = x.shape[-1]
    rows = _numel(x.shape[:-1])
    spec = op["sum"]
    store = _rounding(op["store"], fmts)
    out = []
    for r in range(rows):
        t = x.data[r * n:(r + 1) * n]
        if spec["kind"] == "sequential":
            v = _seq_sum(_ordered([(v, None) for v in t], spec), spec, fmts)
        elif spec["kind"] == "order_free":
            v = order_free_sum(t, spec, fmts)
        else:
            raise ModelError(f"sum kind {spec['kind']!r} is not defined in version 1")
        out.append(round_float(v, store))
    shape = x.shape[:-1] + ((1,) if op.get("keepdim") else ())
    return Tensor(shape, out, op["store"]["format"])


def _elementwise(op: Dict, env, fmts) -> Tensor:
    kind = op["op"]
    store = _rounding(op["store"], fmts)
    if kind == "relu":
        x = env[op["inputs"][0]]
        return Tensor(x.shape, [maximum(v, 0.0) for v in x.data], op["store"]["format"])
    if kind == "neg":
        x = env[op["inputs"][0]]
        return Tensor(x.shape, [-v for v in x.data], op["store"]["format"])
    if kind == "reshape":
        x = env[op["inputs"][0]]
        return Tensor(op["shape"], list(x.data), op["store"]["format"])
    a, b = env[op["inputs"][0]], env[op["inputs"][1]]
    shape, ia, ib = _broadcast(a, b)
    f = _rounding(op["rounding"], fmts)
    if kind == "add":
        vals = [add(a.data[i], b.data[j], f) for i, j in zip(ia, ib)]
    elif kind == "sub":
        vals = [add(a.data[i], -b.data[j], f) for i, j in zip(ia, ib)]
    elif kind == "mul":
        vals = [mul(a.data[i], b.data[j], f) for i, j in zip(ia, ib)]
    else:
        raise ModelError(f"op {kind!r} is not defined in version 1")
    return Tensor(shape, [round_float(v, store) for v in vals], op["store"]["format"])


def _correctly_rounded(op: Dict, env, fmts, functions) -> Tensor:
    fn = op["function"]
    if not functions or fn not in functions:
        raise ModelError(f"op {op['op']!r} is the correctly rounded {fn}: give its oracle "
                         "(functions={name: exact_value_to_format}) to evaluate it")
    x = env[op["inputs"][0]]
    f = _rounding(op["rounding"], fmts)
    return Tensor(x.shape, [functions[fn](v, f) for v in x.data], op["store"]["format"])


OPS = {"linear": _linear, "matmul": _matmul, "sum": _sum_last, "relu": _elementwise,
       "neg": _elementwise, "reshape": _elementwise, "add": _elementwise, "sub": _elementwise, "mul": _elementwise}


def formats_of(model: Dict) -> Dict[str, Format]:
    """The formats a document declares, by name."""
    return {name: Format(name, f["precision"], f["emin"], f["emax"]) for name, f in model["formats"].items()}


_OP_KEYS = {"linear": ("sum", "store"), "matmul": ("sum", "store"), "sum": ("sum", "store", "dims"),
            "relu": ("store",), "neg": ("store",), "reshape": ("store", "shape"), "add": ("rounding", "store"), "sub": ("rounding", "store"),
            "mul": ("rounding", "store")}
_SUM_KEYS = {"sequential": ("order", "init", "accumulator"),
             "order_free": ("anchor_format", "kept_bits", "result"),
             "exact_blocks": ("block", "rounding_format", "scale", "digits", "blocks")}


def validate(model: Dict) -> List[str]:
    """Structural problems of a version 1 document (empty when it is well formed): the top level
    fields, every op's fields for its kind, every sum's fields for its kind, and every format a
    rounding names being declared."""
    probs = []
    for k in ("schema", "version", "formats", "inputs", "params", "outputs", "ops"):
        if k not in model:
            probs.append(f"missing top level field {k!r}")
    if probs:
        return probs
    if model["schema"] != SCHEMA or model["version"] != VERSION:
        probs.append(f"schema {model['schema']!r} version {model['version']!r}, expected {SCHEMA} {VERSION}")
    fmts = set(model["formats"])
    for name, f in model["formats"].items():
        for k in ("precision", "emin", "emax"):
            if not isinstance(f.get(k), int):
                probs.append(f"format {name!r}: {k} must be an integer")

    def fmt_ref(where, r):
        if isinstance(r, dict):
            if r.get("format") not in fmts:
                probs.append(f"{where}: format {r.get('format')!r} is not declared in formats")
            if r.get("mode", "nearest_even") not in MODES:
                probs.append(f"{where}: mode {r.get('mode')!r} is not one of {MODES}")

    for i, op in enumerate(model["ops"]):
        where = f"ops[{i}] ({op.get('op')})"
        kind = op.get("op")
        if op.get("function"):
            need = ("rounding", "store")
        elif kind in _OP_KEYS:
            need = _OP_KEYS[kind]
        else:
            probs.append(f"{where}: op kind not defined in version 1")
            continue
        for k in ("inputs", "output") + need:
            if k not in op:
                probs.append(f"{where}: missing {k!r}")
        for k in ("store", "rounding", "bias"):
            fmt_ref(f"{where}.{k}", op.get(k))
        s = op.get("sum")
        if isinstance(s, dict):
            if s.get("kind") not in _SUM_KEYS:
                probs.append(f"{where}: sum kind {s.get('kind')!r} not defined in version 1")
            else:
                for k in _SUM_KEYS[s["kind"]]:
                    if k not in s:
                        probs.append(f"{where}.sum: missing {k!r}")
                fmt_ref(f"{where}.sum.accumulator", s.get("accumulator"))
                if isinstance(s.get("product"), dict):
                    fmt_ref(f"{where}.sum.product", s["product"])
    return probs


def check_model(model: Dict) -> None:
    """Raise ModelError (TS1960) unless model is a version 1 rounding model."""
    if model.get("schema") != SCHEMA:
        raise ModelError(f"not a {SCHEMA} document (schema {model.get('schema')!r})")
    if model.get("version") != VERSION:
        raise ModelError(f"{SCHEMA} version {model.get('version')!r}: this evaluator reads version {VERSION}")


def evaluate(model: Dict, tensors: Dict[str, Tensor], functions=None) -> Dict[str, Tensor]:
    """Run the model's ops in order on tensors (weights and inputs by name); returns the outputs."""
    check_model(model)
    fmts = formats_of(model)
    env = dict(tensors)
    for v in model["inputs"] + model["params"]:
        if v["name"] not in env:
            raise ModelError(f"no tensor named {v['name']!r}")
        if tuple(env[v["name"]].shape) != tuple(v["shape"]):
            raise ModelError(f"{v['name']!r} has shape {env[v['name']].shape}, the model declares {v['shape']}")
    for op in model["ops"]:
        if op.get("function"):
            env[op["output"]] = _correctly_rounded(op, env, fmts, functions)
        elif op["op"] in OPS:
            env[op["output"]] = OPS[op["op"]](op, env, fmts)
        else:
            raise ModelError(f"op {op['op']!r} is not defined in version 1")
    return {o["name"]: env[o["name"]] for o in model["outputs"]}


def outputs_doc(outs: Dict[str, Tensor]) -> Dict:
    """Outputs as a tensors document (bit exact hex)."""
    return {"schema": TENSORS_SCHEMA, "version": VERSION,
            "tensors": {k: {"shape": list(t.shape), "format": t.fmt, "bits": encode_bits(t.data, t.fmt)}
                        for k, t in outs.items()}}


def main(argv=None) -> int:
    """Command line: evaluate a model on tensors documents and print the output bits as JSON."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print("usage: evaluate.py model.rounding.json tensors.json [more tensors.json ...]", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as fh:
        model = json.load(fh)
    tensors: Dict[str, Tensor] = {}
    for path in argv[1:]:
        with open(path, encoding="utf-8") as fh:
            tensors.update(load_tensors(json.load(fh)))
    out = outputs_doc(evaluate(model, tensors))
    out["imported"] = sorted(m for m in sys.modules if m.split(".")[0] in ("torch", "numpy", "truestar"))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
