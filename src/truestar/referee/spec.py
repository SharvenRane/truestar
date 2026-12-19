"""The program spec of a referee request log: a versioned JSON description of a chain of ops.

A request log has to be replayable by someone who holds only the log. The kernels of a referee
``Program`` are Python objects, so the log stores the program as a spec instead: the program
inputs with their shapes and dtypes, and per op the value it writes and one expression over the
values it reads, in the vocabulary of ``truestar.kernel.graph.Graph``. ``build`` turns a spec into a
``Program`` (one fused Truestar kernel per op) on any machine, and ``program_id`` names it by the
sha256 of its canonical JSON, so a log line can point at a program by hash.

Format ``truestar.referee.program`` versions 1 and 2 (docs/REFEREE.md, request log)::

    {"format": "truestar.referee.program", "version": 1,
     "inputs": [{"name": "x", "shape": ["M", 1000], "dtype": "float32"}],
     "ops": [{"name": "silu", "writes": "a", "expr": ["mul", "x", ["sigmoid", "x"]]}, ...],
     "outputs": ["s"]}

An expression is a value name (a JSON string) or a list whose head names the operation:

    unary      ["exp" | "log" | "sqrt" | "rsqrt" | "sigmoid" | "tanh" | "relu" | "abs" | "neg", e]
    binary     ["add" | "sub" | "mul" | "div" | "maximum" | "minimum", e, e]   (broadcast)
    constant   ["const", c]
    scale      ["scale", e, c]
    reduction  ["sum" | "max" | "min" | "mean", e, axis, keepdims]
    softmax    ["softmax", e, axis]
    layer norm ["layer_norm", e, weight or null, bias or null, eps]

``c`` and ``eps`` are floats written as canonical hex strings (``float.hex``), so a spec names one
program exactly and two spellings of one constant cannot give two hashes. ``axis`` is an int and
``keepdims`` a bool. A dim of an input shape is a positive int or a symbol name, bound by the
request's tensors. Value names are identifiers; every op writes a new name.

Version 2 adds matrix products, as an op of their own (the whole expression of the op):

    matmul     ["matmul", a, b] or ["matmul", a, b, "tf32"]   (a [M, K], b [K, N], value names)

float16 and bfloat16 operands run as exact tensor core blocks on a GPU (``portable_tensor_cores``,
docs/PORTABLE_TC.md: every tensor core instruction sums integers exactly and all rounding happens
in a fixed order in float32, K blocks of 64) and as the same arithmetic in NumPy on a CPU (the twin
``kernel.tcexact.emulate_matmul``), so one product has one answer on every device; the result is
rounded once to the operand dtype. float32 operands need "tf32": they are rounded to TF32 first
(10 fraction bits, nearest even, by integer arithmetic), a different product than float32, chosen
on purpose. A plain float32 product is refused: a float32 contraction keeps its own sum order per
device, so its bits are not one answer everywhere. ``make_spec`` writes version 1 for a program
without a matmul, so a version 1 program keeps its id. A spec that asks for anything else is
refused with ``SpecError`` (TS2601), never guessed at.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..kernel.ir import IRError

SPEC_FORMAT = "truestar.referee.program"
SPEC_VERSION = 2
READ_VERSIONS = (1, 2)

DTYPES = ("float32", "float16", "bfloat16")
UNARY = ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "relu", "abs", "neg")
BINARY = ("add", "sub", "mul", "div", "maximum", "minimum")
REDUCE = ("sum", "max", "min", "mean")
OPERATIONS = UNARY + BINARY + REDUCE + ("const", "scale", "softmax", "layer_norm", "matmul")
MATMUL_DTYPES = ("float16", "bfloat16")   # plus float32 with "tf32"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}$")
_TOP_FIELDS = {"format", "version", "inputs", "ops", "outputs"}
_INPUT_FIELDS = {"name", "shape", "dtype"}
_OP_FIELDS = {"name", "writes", "expr"}


class SpecError(IRError):
    """TS2601: a referee program spec is refused (unknown format or version, unknown operation,
    bad field, a name read before it is written, or an op that does not fuse into one kernel).

    Args:
        message: what is wrong, a str.
    """

    code = "TS2601"


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, no whitespace, ASCII: the bytes every hash in the request log is taken over.

    Args:
        obj: a JSON value (dicts with str keys, lists, str, int, bool, None; no floats).
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def program_id(spec: Dict[str, Any]) -> str:
    """The program's identity: sha256 over a domain tag and the canonical JSON of the checked spec.

    Args:
        spec: a program spec; it is checked first (SpecError when it is not valid).
    """
    check_spec(spec)
    return hashlib.sha256(b"truestar.referee.program|" + canonical_json(spec)).hexdigest()


def hexfloat(c: Any, what: str) -> float:
    """The float a canonical hex string names; SpecError for anything else.

    Args:
        c: the JSON value.
        what: where it was found, for the error.
    """
    if not isinstance(c, str):
        raise SpecError(f"[TS2601] {what}: a constant is a hex float string such as {0.5.hex()!r}, got {c!r}")
    try:
        v = float.fromhex(c)
    except (ValueError, OverflowError):
        raise SpecError(f"[TS2601] {what}: {c!r} is not a hex float") from None
    if v.hex() != c:
        raise SpecError(f"[TS2601] {what}: {c!r} is not canonical; write {v.hex()!r} (float.hex) so one "
                        f"program has one hash")
    return v


def _fields(obj: Any, known: set, required: set, what: str) -> None:
    if not isinstance(obj, dict):
        raise SpecError(f"[TS2601] {what} must be a JSON object, got {type(obj).__name__}")
    extra = sorted(set(obj) - known)
    if extra:
        raise SpecError(f"[TS2601] {what}: unknown field(s) {extra}; this truestar reads spec version "
                        f"{SPEC_VERSION}")
    missing = sorted(required - set(obj))
    if missing:
        raise SpecError(f"[TS2601] {what}: missing field(s) {missing}")


def _name(v: Any, what: str) -> str:
    if not isinstance(v, str) or not _NAME.match(v):
        raise SpecError(f"[TS2601] {what}: {v!r} is not a value name (letters, digits, underscore; "
                        f"not starting with a digit; at most 64 characters)")
    return v


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_expr(e: Any, known: set, what: str) -> None:
    if isinstance(e, str):
        if e not in known:
            raise SpecError(f"[TS2601] {what}: reads {e!r} before anything writes it")
        return
    if not isinstance(e, list) or not e or not isinstance(e[0], str):
        raise SpecError(f"[TS2601] {what}: an expression is a value name or [operation, ...], got {e!r}")
    op, args = e[0], e[1:]
    sub = f"{what} {op}"

    def arity(n: int) -> None:
        if len(args) != n:
            raise SpecError(f"[TS2601] {sub}: takes {n} argument(s), got {len(args)}")
    if op in UNARY:
        arity(1)
        _check_expr(args[0], known, sub)
    elif op in BINARY:
        arity(2)
        _check_expr(args[0], known, sub)
        _check_expr(args[1], known, sub)
    elif op == "const":
        arity(1)
        hexfloat(args[0], sub)
    elif op == "scale":
        arity(2)
        _check_expr(args[0], known, sub)
        hexfloat(args[1], sub)
    elif op in REDUCE:
        arity(3)
        _check_expr(args[0], known, sub)
        if not _is_int(args[1]) or not isinstance(args[2], bool):
            raise SpecError(f"[TS2601] {sub}: takes [expr, axis (int), keepdims (bool)]")
    elif op == "softmax":
        arity(2)
        _check_expr(args[0], known, sub)
        if not _is_int(args[1]):
            raise SpecError(f"[TS2601] {sub}: takes [expr, axis (int)]")
    elif op == "layer_norm":
        arity(4)
        _check_expr(args[0], known, sub)
        for k in (1, 2):
            if args[k] is not None:
                _check_expr(args[k], known, sub)
        hexfloat(args[3], sub)
    elif op == "matmul":
        raise SpecError(f"[TS2601] {what}: a matmul is an op of its own: write [\"matmul\", a, b] as the whole "
                        f"expression of an op and use its value in the next op")
    else:
        raise SpecError(f"[TS2601] {what}: unknown operation {op!r}; known: {', '.join(OPERATIONS)}")


def _check_matmul(e: List[Any], known: set, what: str, version: Any) -> None:
    if version == 1:
        raise SpecError(f"[TS2601] {what}: matmul needs program spec version 2 (this spec says version 1)")
    args = e[1:]
    if len(args) not in (2, 3) or (len(args) == 3 and args[2] != "tf32"):
        raise SpecError(f"[TS2601] {what} matmul: takes [a, b] or [a, b, \"tf32\"], got {args!r}")
    for a in args[:2]:
        if not isinstance(a, str):
            raise SpecError(f"[TS2601] {what} matmul: its operands are value names, got {a!r} (compute it in "
                            f"an op before the matmul)")
        _check_expr(a, known, what)


def check_spec(spec: Any) -> None:
    """Raise SpecError unless ``spec`` is a valid version 1 or 2 program spec (fields, names, every read
    after its write, known operations). Shapes are checked when the program is built.

    Args:
        spec: the parsed JSON object.
    """
    if isinstance(spec, dict) and spec.get("format") == SPEC_FORMAT:
        ver = spec.get("version")
        if _is_int(ver) and ver > SPEC_VERSION:
            raise SpecError(f"[TS2601] program spec version {ver} was written by a newer truestar (this one "
                            f"reads version {SPEC_VERSION}); upgrade truestar to replay it")
        if ver not in READ_VERSIONS:
            raise SpecError(f"[TS2601] unknown program spec version {ver!r}; this truestar reads versions "
                            f"{', '.join(map(str, READ_VERSIONS))}")
    _fields(spec, _TOP_FIELDS, _TOP_FIELDS, "program spec")
    if spec["format"] != SPEC_FORMAT:
        raise SpecError(f"[TS2601] not a referee program spec: format {spec['format']!r}")
    if not isinstance(spec["inputs"], list) or not spec["inputs"]:
        raise SpecError("[TS2601] program spec: inputs must be a non empty list")
    known: set = set()
    for k, inp in enumerate(spec["inputs"]):
        what = f"input {k}"
        _fields(inp, _INPUT_FIELDS, _INPUT_FIELDS, what)
        nm = _name(inp["name"], what)
        if nm in known:
            raise SpecError(f"[TS2601] {what}: name {nm!r} is used twice")
        if inp["dtype"] not in DTYPES:
            raise SpecError(f"[TS2601] {what}: dtype {inp['dtype']!r} is not one of {', '.join(DTYPES)}")
        if not isinstance(inp["shape"], list) or not inp["shape"]:
            raise SpecError(f"[TS2601] {what}: shape must be a non empty list of sizes")
        for d in inp["shape"]:
            if _is_int(d):
                if d <= 0:
                    raise SpecError(f"[TS2601] {what}: size {d} is not positive")
            else:
                _name(d, f"{what} symbolic size")
        known.add(nm)
    if not isinstance(spec["ops"], list) or not spec["ops"]:
        raise SpecError("[TS2601] program spec: ops must be a non empty list")
    op_names: set = set()
    for k, op in enumerate(spec["ops"]):
        what = f"op {k}"
        _fields(op, _OP_FIELDS, _OP_FIELDS, what)
        nm = _name(op["name"], f"{what} name")
        if nm in op_names:
            raise SpecError(f"[TS2601] {what}: op name {nm!r} is used twice")
        op_names.add(nm)
        what = f"op {k} ({nm})"
        e = op["expr"]
        if isinstance(e, list) and e and e[0] == "matmul":
            _check_matmul(e, known, what, spec["version"])
        else:
            _check_expr(e, known, what)
        if isinstance(op["expr"], str):
            raise SpecError(f"[TS2601] {what}: an op must compute something, not copy {op['expr']!r}")
        w = _name(op["writes"], f"{what} writes")
        if w in known:
            raise SpecError(f"[TS2601] {what}: writes {w!r}, which already exists (every op writes a new name)")
        known.add(w)
    outs = spec["outputs"]
    written = {op["writes"] for op in spec["ops"]}
    if not isinstance(outs, list) or not outs:
        raise SpecError("[TS2601] program spec: outputs must be a non empty list of written names")
    for o in outs:
        if o not in written:
            raise SpecError(f"[TS2601] program spec: output {o!r} is not written by any op")
    if len(set(outs)) != len(outs):
        raise SpecError("[TS2601] program spec: an output is listed twice")


def make_spec(inputs: Sequence[Tuple[str, Sequence[Any], str]], ops: Sequence[Tuple[str, str, Any]],
              outputs: Sequence[str]) -> Dict[str, Any]:
    """A checked spec from Python values (version 2 when an op is a matmul, else version 1); Python
    floats in constant positions (a ``const``, a ``scale`` factor, a layer norm eps) become canonical
    hex strings.

    Args:
        inputs: (name, shape, dtype) per program input; a size is an int or a symbol name.
        ops: (op name, value written, expression) per op, in run order.
        outputs: the names of the program outputs.
    """
    def canon(e):
        if isinstance(e, list) and e and isinstance(e[0], str):
            op, args = e[0], list(e[1:])
            if op == "const" and args and isinstance(args[0], (int, float)) and not isinstance(args[0], bool):
                return ["const", float(args[0]).hex()]
            if op == "scale" and len(args) == 2:
                return ["scale", canon(args[0]),
                        float(args[1]).hex() if isinstance(args[1], (int, float)) else args[1]]
            if op == "layer_norm" and len(args) == 4:
                return ["layer_norm", canon(args[0]), canon(args[1]) if args[1] is not None else None,
                        canon(args[2]) if args[2] is not None else None,
                        float(args[3]).hex() if isinstance(args[3], (int, float)) else args[3]]
            if op in REDUCE or op == "softmax":
                return [op, canon(args[0])] + args[1:]
            return [op] + [canon(a) for a in args]
        return e
    has_mm = any(isinstance(e, list) and e and e[0] == "matmul" for _, _, e in ops)
    spec = {"format": SPEC_FORMAT, "version": 2 if has_mm else 1,
            "inputs": [{"name": n, "shape": list(s), "dtype": d} for n, s, d in inputs],
            "ops": [{"name": n, "writes": w, "expr": canon(e)} for n, w, e in ops],
            "outputs": list(outputs)}
    check_spec(spec)
    return spec


def _lower(g, e, vals):
    """The graph tensor of expression ``e`` (vals: value name -> graph input tensor)."""
    if isinstance(e, str):
        return vals[e]
    op, args = e[0], e[1:]
    if op in UNARY:
        x = _lower(g, args[0], vals)
        return -x if op == "neg" else getattr(g, op)(x)
    if op in BINARY:
        a, b = _lower(g, args[0], vals), _lower(g, args[1], vals)
        if op == "add":
            return a + b
        if op == "sub":
            return a - b
        if op == "mul":
            return a * b
        if op == "div":
            return a / b
        return getattr(g, op)(a, b)
    if op == "const":
        return g._wrap(float.fromhex(args[0]))
    if op == "scale":
        return g.scale(_lower(g, args[0], vals), float.fromhex(args[1]))
    if op in REDUCE:
        return getattr(g, op)(_lower(g, args[0], vals), args[1], args[2])
    if op == "softmax":
        return g.softmax(_lower(g, args[0], vals), args[1])
    if op == "layer_norm":
        w = _lower(g, args[1], vals) if args[1] is not None else None
        b = _lower(g, args[2], vals) if args[2] is not None else None
        return g.layer_norm(_lower(g, args[0], vals), w, b, float.fromhex(args[3]))
    raise SpecError(f"[TS2601] unknown operation {op!r}")  # check_spec ran first


def _names_in(e, acc: List[str]) -> List[str]:
    if isinstance(e, str):
        if e not in acc:
            acc.append(e)
    elif isinstance(e, list) and e:
        op, args = e[0], e[1:]
        if op == "const":
            exprs = []
        elif op in ("scale", "softmax") or op in REDUCE or op == "matmul":
            exprs = args[:2] if op == "matmul" else args[:1]
        elif op == "layer_norm":
            exprs = [a for a in args[:3] if a is not None]
        else:
            exprs = args
        for a in exprs:
            _names_in(a, acc)
    return acc


def build(spec: Dict[str, Any]):
    """The referee ``Program`` of a spec: one fused Truestar kernel per op, its reads in the kernel's
    input order. Raises SpecError for an invalid spec, a shape that does not broadcast, or an op
    that does not fuse into exactly one kernel.

    Args:
        spec: a program spec (checked here).

    Returns:
        A ``truestar.referee.Program``.
    """
    from ..kernel.graph import Graph
    from ..kernel.ir import sym
    from .core import Op, Program

    check_spec(spec)
    types: Dict[str, Tuple[tuple, str]] = {}
    for inp in spec["inputs"]:
        types[inp["name"]] = (tuple(sym(d) if isinstance(d, str) else d for d in inp["shape"]), inp["dtype"])
    ops = []
    for k, o in enumerate(spec["ops"]):
        what = f"op {k} ({o['name']})"
        g = Graph()
        vals = {n: g.input(n, types[n][0], types[n][1]) for n in _names_in(o["expr"], [])}
        mm = _matmul_of(o["expr"], types, what)
        try:
            root = g.matmul(vals[o["expr"][1]], vals[o["expr"][2]]) if mm else _lower(g, o["expr"], vals)
            if root.op in ("input", "const"):
                raise SpecError(f"[TS2601] {what}: the expression computes nothing")
            parts = g.fuse({o["writes"]: root})
        except SpecError:
            raise
        except Exception as exc:  # ShapeError, Unschedulable, IRError: the spec does not build
            raise SpecError(f"[TS2601] {what}: does not build: {exc}") from None
        if len(parts) != 1:
            raise SpecError(f"[TS2601] {what}: fuses into {len(parts)} kernels; split it into {len(parts)} ops "
                            f"so every op is one kernel")
        (_, kern), = parts
        reads = tuple(b.name for b in kern.inputs)
        if set(reads) - set(vals):
            raise SpecError(f"[TS2601] {what}: its kernel reads {sorted(set(reads) - set(vals))}, not values")
        types[o["writes"]] = (tuple(root.shape), root.dtype)
        if mm:
            reads = (o["expr"][1], o["expr"][2])
            if tuple(b.name for b in kern.inputs) != reads:   # a @ a, or an order the kernel does not keep
                raise SpecError(f"[TS2601] {what}: matmul operands must be two different values")
        ops.append(Op(o["name"], kern, reads, o["writes"], mm))
    return Program(ops, tuple(i["name"] for i in spec["inputs"]))


def _matmul_of(e: Any, types: Dict[str, Tuple[tuple, str]], what: str) -> Optional[Dict[str, Any]]:
    """The exact product a matmul op runs as ({"kind": "matmul", "tf32": bool}), None for another op.
    Raises SpecError for operands that are not 2 dim or whose dtypes have no exact product."""
    if not (isinstance(e, list) and e and e[0] == "matmul"):
        return None
    (sa, da), (sb, db) = types[e[1]], types[e[2]]
    tf32 = len(e) == 4
    if len(sa) != 2 or len(sb) != 2:
        raise SpecError(f"[TS2601] {what}: matmul takes a [M, K] and b [K, N], got {len(sa)} and {len(sb)} dims")
    if da != db:
        raise SpecError(f"[TS2601] {what}: matmul operands have dtypes {da} and {db}; cast them to one")
    if tf32 and da != "float32":
        raise SpecError(f"[TS2601] {what}: \"tf32\" rounds float32 operands; these are {da}, drop it")
    if not tf32 and da not in MATMUL_DTYPES:
        raise SpecError(f"[TS2601] {what}: a float32 matmul keeps its own sum order per device, so its bits are "
                        f"not one answer everywhere; use float16 or bfloat16 operands, or [\"matmul\", a, b, "
                        f"\"tf32\"] to round them to TF32 (a different product, chosen on purpose)")
    return {"kind": "matmul", "tf32": tf32}


def mlp_spec(width: int = 256, hidden: int = 1024, dtype: str = "float16", tf32: bool = False) -> Dict[str, Any]:
    """A two layer MLP block with exact products (spec version 2): h = x @ w1, a = silu(h),
    y = a @ w2, then a softmax and row sums of y times it. Inputs x [M, width], w1 [width, hidden],
    w2 [hidden, width] of ``dtype`` (float32 needs ``tf32``).

    Args:
        width: the model width.
        hidden: the hidden width.
        dtype: "float16", "bfloat16", or "float32" with tf32.
        tf32: round float32 operands to TF32 in both products.
    """
    mm = (lambda a, b: ["matmul", a, b, "tf32"]) if tf32 else (lambda a, b: ["matmul", a, b])
    return make_spec([("x", ["M", width], dtype), ("w1", [width, hidden], dtype), ("w2", [hidden, width], dtype)],
                     [("up", "h", mm("x", "w1")),
                      ("silu", "a", ["mul", "h", ["sigmoid", "h"]]),
                      ("down", "y", mm("a", "w2")),
                      ("softmax", "p", ["softmax", "y", -1]),
                      ("rowsum", "s", ["sum", ["mul", "p", "y"], 1, False])],
                     ["s"])


def demo_spec(width: int = 1000) -> Dict[str, Any]:
    """The spec of ``demo_program``: x -> silu -> softmax -> times x -> row sums.

    Args:
        width: the last dimension of the float32 input; the first is the symbol M.
    """
    return make_spec([("x", ["M", width], "float32")],
                     [("silu", "a", ["mul", "x", ["sigmoid", "x"]]),
                      ("softmax", "p", ["softmax", "a", -1]),
                      ("mul", "m", ["mul", "p", "x"]),
                      ("rowsum", "s", ["sum", "m", 1, False])],
                     ["s"])


def chain_spec(n_ops: int, width: int = 1000, dtype: str = "float32") -> Dict[str, Any]:
    """A chain of ``n_ops`` ops over one [M, width] float32 input, cycling through silu, softmax,
    a product with the input, tanh and layer norm, ending in row sums of squares (the cost table's
    programs; squares, since a plain row sum of a layer norm output cancels to near zero).

    Args:
        n_ops: the number of ops, at least 1.
        width: the last dimension; the first is the symbol M.
        dtype: the input dtype, default float32 (the program id of a float32 chain is unchanged).
    """
    if n_ops < 1:
        raise SpecError("[TS2601] chain_spec needs at least one op")
    cycle = [("silu", lambda v: ["mul", v, ["sigmoid", v]]),
             ("softmax", lambda v: ["softmax", v, -1]),
             ("mulx", lambda v: ["mul", v, "x"]),
             ("tanh", lambda v: ["tanh", v]),
             ("norm", lambda v: ["layer_norm", v, None, None, 1e-5])]
    ops, prev = [], "x"
    for k in range(n_ops - 1):
        nm, fn = cycle[k % len(cycle)]
        ops.append((f"{nm}{k}", f"v{k}", fn(prev)))
        prev = f"v{k}"
    ops.append(("rowsum", "s", ["sum", ["mul", prev, prev], 1, False]))
    return make_spec([("x", ["M", width], dtype)], ops, ["s"])
