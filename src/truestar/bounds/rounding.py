"""Export the per op rounding model of a program compiled for the CPU (docs/VERIFIER_BOUNDS.md).

A verifier that proves a property of real arithmetic proves nothing about the bits that run unless
it knows how the deployed code sums and rounds. Truestar fixes that order (docs/SEMANTICS.md), so a
compiled CPU program can say it exactly: for every step, the arithmetic of each kernel output as an
expression tree whose nodes carry the format each operation rounds to (IEEE round to nearest even),
every reduction with its accumulator, start value and order, and the stores that round to the
executor dtype. ``export_rounding_model`` derives it from the kernel IR the compiled program
actually runs (``CompiledKernel.ck``, after every rewrite: fusion, ``round32`` store points, order
free sums), with the formats the numba code generator gives each node (kernel/cpu_backend.py):

* two float32 values combine in float32; a Python float literal, an index, a reduction's
  accumulator or a helper's result (``_div``, ``_sqrt``, ``_log``, ``_rsqrt``) is float64, and any
  operation with a float64 operand is float64;
* the top level product a sum adds takes its float32 operands widened to float64 (exact);
* ``round32`` rounds to float32, ``rnd_float16`` and ``rnd_bfloat16`` round through float32 to the
  16 bit format;
* a store rounds to float32 (numba writes a float32 array), and a float16 or bfloat16 output is
  then rounded again to its dtype (SEM-MATMUL-6, SEM-SUM-7).

Every step entry names the docs/SEMANTICS.md rules for its IR ops and the verdict of comparing the
derived model with each rule (bounds/rules.py). ``truestar.bounds.emulate`` re-executes a model from
this document alone with NumPy; tests/test_bounds_export.py checks it gives the compiled CPU bits.

The schema is ``truestar.rounding_model`` version 1; a field is only removed or changes meaning
with a new version.

The contraction contract. The model states the CPU executor's float64 contraction contract
(``TRUESTAR_CPU_ACC=float64``, the 0.3.0 one: exact products added to a float64 accumulator, rounded
once at the store), the contract whose bits the verifier's exact intervals and the slope claims
describe. ``rounding_model``, ``truestar bounds`` and the compiled dot of bounds/slope.py compile and
run their programs under it (``float64_contract``); since 0.3.1 the default contract accumulates in
float32 with one fused multiply add per product, and ``export_rounding_model`` refuses a program
compiled under that one (TS2143) instead of stating a model its bits do not follow.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import rules as R

SCHEMA = "truestar.rounding_model"
SCHEMA_VERSION = 1

F16, BF16, F32, F64, I64, BOOL = "float16", "bfloat16", "float32", "float64", "int64", "bool"
_WIDTH = {F16: 1, BF16: 1, F32: 2, F64: 3}
LIBM_OPS = ("exp", "log", "tanh", "erf", "cos", "sin", "expm1", "sigmoid")
LIBM_ULPS = 4   # SEM-ELEM-9: the platform's libm stays within 4 float32 ulps of float64 on its windows


class BoundsError(ValueError):
    """A rounding model, a certification or a declared range cannot be produced as asked; the
    message starts with its TS code (TS2140 to TS2149, docs/VERIFIER_BOUNDS.md).

    Args:
        code: the TS code.
        message: what went wrong and what to do.
    """

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"[{code}] {message}")


CONTRACT = "float64"     # the CPU contraction contract the model states (TRUESTAR_CPU_ACC)


@contextlib.contextmanager
def float64_contract():
    """Compile and run CPU programs inside the block under the float64 contraction contract
    (``TRUESTAR_CPU_ACC=float64``), the one the rounding model states; the caller's setting comes
    back after the block. Prepare (or decorate with truestar.native) the program inside it; it keeps
    its contract (part of its kernel keys) afterwards, except that a call at a new size can compile
    again, so calls at new sizes belong inside it too."""
    old = os.environ.get("TRUESTAR_CPU_ACC")
    os.environ["TRUESTAR_CPU_ACC"] = CONTRACT
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TRUESTAR_CPU_ACC", None)
        else:
            os.environ["TRUESTAR_CPU_ACC"] = old


# what the generated source of a float32 contract kernel imports or calls (kernel/cpu_backend.py:
# _fma32 per product, the cpu_mm32 tiles, the conv_f32 shared convolutions)
_F32_CONTRACT_MARKS = ("as _fma32", "cpu_mm32 as _mm", "conv_f32")


def _float32_contract(ck) -> bool:
    """Whether compiled CPU kernel ``ck`` sums a contraction under the float32 contract."""
    src = getattr(ck, "source", "") or ""
    return any(m in src for m in _F32_CONTRACT_MARKS)


def _arith(a: str, b: str) -> str:
    """numba's result type of +, -, * on two operands of these types."""
    a = I64 if a == BOOL else a
    b = I64 if b == BOOL else b
    if a == I64 and b == I64:
        return I64
    if F64 in (a, b) or I64 in (a, b):
        return F64      # an int64 next to a float32 gives float64 in numba
    return F32


def _unify(a: str, b: str) -> str:
    """The type numba unifies two branches (or a helper's return values) to."""
    if a == b:
        return a
    return _arith(a, b)


def _grid_of_const(v: float) -> str:
    if not math.isfinite(v):
        return F16
    if float(np.float16(v)) == v and float(np.float32(v)) == v:
        return F16
    if float(np.float32(v)) == v:
        return F32
    return F64


def _within(grid: str, fmt: str) -> bool:
    """Every value on ``grid`` is representable in ``fmt``."""
    if grid in (I64, BOOL):
        return fmt == F64
    if grid == fmt:
        return True
    if grid in (F16, BF16):
        return fmt in (F32, F64)
    return grid == F32 and fmt == F64


def _wider(a: str, b: str) -> str:
    if _within(a, b):
        return b
    if _within(b, a):
        return a
    return F32      # float16 and bfloat16 values together: float32 holds both


def _store_narrowing(grid: str, out_dtype: str) -> List[str]:
    """The roundings a store of a value on ``grid`` makes into an output of ``out_dtype``."""
    if out_dtype == F64:
        return []
    steps = [] if _within(grid, F32) else [F32]
    if out_dtype in (F16, BF16):
        if not (_within(grid, out_dtype) and grid != F32):
            steps.append(out_dtype)
    return steps


def _index_atom(a) -> Dict[str, Any]:
    from ..kernel.ir import Axis, Strided
    if isinstance(a, Axis):
        return {"axis": a.name}
    if isinstance(a, Strided):
        return {"terms": [{"axis": t.axis.name, "coeff": t.coeff, "mul": t.mul, "div": t.div, "mod": t.mod}
                          for t in a.terms], "offset": a.offset, "exact": a.exact}
    return {"const": int(a)}


class _KernelExport:
    """One kernel's outputs as JSON nodes with the format each node holds and rounds to."""

    def __init__(self, kernel, sizes: Dict[str, int], math_mode: str):
        self.k = kernel
        self.sizes = sizes
        self.math = math_mode
        self.nodes: List[Dict[str, Any]] = []
        self.ids: Dict[Any, int] = {}
        self.axes: Dict[str, int] = {}
        self.reductions: List[Dict[str, Any]] = []
        self.libm = 0
        self.relu = 0

    def size(self, s) -> int:
        if isinstance(s, int):
            return s
        if s.name not in self.sizes:
            raise BoundsError("TS2143", f"kernel {self.k.name}: size {s.name} is not bound by the program inputs; "
                                        "export at fixed input shapes")
        return int(self.sizes[s.name])

    def axis(self, a) -> str:
        self.axes[a.name] = self.size(a.size)
        return a.name

    def node(self, e) -> int:
        from ..kernel import ir as K
        if e in self.ids:
            return self.ids[e]
        d: Dict[str, Any]
        if isinstance(e, K.Const):
            if isinstance(e.value, bool):
                d = {"kind": "const", "value": bool(e.value), "holds": BOOL, "grid": BOOL}
            else:
                v = float(e.value)
                d = {"kind": "const", "value": v.hex() if math.isfinite(v) else repr(v),
                     "holds": F64, "grid": _grid_of_const(v)}
        elif isinstance(e, K.Dim):
            v = self.size(e.size)
            d = {"kind": "dim", "value": v, "holds": F64, "grid": _grid_of_const(float(v))}
        elif isinstance(e, K.Index):
            d = {"kind": "index", "axis": self.axis(e.axis), "holds": I64, "grid": I64}
        elif isinstance(e, K.Load):
            for a in e.axes():
                self.axis(a)
            bdt = e.buffer.dtype
            held = F64 if bdt == F64 else F32
            d = {"kind": "load", "buffer": e.buffer.name, "index": [_index_atom(a) for a in e.index],
                 "pad": None if e.pad is None else repr(float(e.pad)),
                 "holds": F64 if e.pad is not None else held, "grid": bdt, "rounds": None}
            if e.pad is not None:
                d["grid"] = _wider(bdt, _grid_of_const(float(e.pad)))
        elif isinstance(e, K.Unary):
            x = self.node(e.x)
            xn = self.nodes[x]
            xt = xn["holds"]
            xf = F64 if xt in (I64, BOOL) else xt
            d = {"kind": "unary", "op": e.op, "x": x}
            if e.op in ("neg", "abs"):
                d.update(holds=xt, grid=xn["grid"], rounds=None, math="exact")
            elif e.op == "not":
                d.update(holds=BOOL, grid=BOOL, rounds=None, math="exact")
            elif e.op == "round32":
                d.update(holds=F32, grid=F32, rounds=[F32], math="ieee")
            elif e.op in K.ROUND_OPS:
                fmt = K.ROUND_OPS[e.op]
                d.update(holds=F64, grid=fmt, rounds=[F32, fmt], math="ieee")
            elif e.op in K.EXACT_ROUND_OPS:
                raise BoundsError("TS2143", f"kernel {self.k.name}: a cast to float8 ({e.op}) has no rounding "
                                            "model yet")
            elif e.op == "sqrt":
                d.update(holds=F64, grid=xf, rounds=[xf], math="ieee")
            elif e.op == "rsqrt":
                rounds = [xf, F64]
                d.update(holds=F64, grid=F64, rounds=rounds, math="ieee")
                if self.math == "round_once":
                    d.update(holds=F32, grid=F32, rounds=[F32], math="round_once")
            elif e.op in ("log",):
                d.update(holds=F64, grid=xf, rounds=[xf], math="libm")
            elif e.op == "sigmoid":
                d.update(holds=F64, grid=F64, rounds=[xf, F64], math="libm")
            else:   # exp, tanh, erf, cos, sin, expm1: math.<f> in the operand's float type
                d.update(holds=xf, grid=xf, rounds=[xf], math="libm")
            if d.get("math") == "libm":
                if self.math == "round_once" and e.op in ("exp", "log", "tanh", "erf", "sigmoid"):
                    d.update(holds=F32, grid=F32, rounds=[F32], math="round_once")
                else:
                    self.libm += 1
                    d["ulps"] = LIBM_ULPS
        elif isinstance(e, K.Binary):
            a, b = self.node(e.a), self.node(e.b)
            at, bt = self.nodes[a]["holds"], self.nodes[b]["holds"]
            d = {"kind": "binary", "op": e.op, "a": a, "b": b}
            if e.op in ("add", "sub", "mul"):
                t = _arith(at, bt)
                d.update(holds=t, grid=t, rounds=None if t == I64 else [t], math="ieee")
            elif e.op == "div":
                t = _arith(at, bt)
                t = F64 if t == I64 else t
                d.update(holds=F64, grid=t, rounds=[t], math="ieee")
            elif e.op in ("maximum", "minimum"):
                d.update(holds=_unify(at, bt), grid=_wider(self.nodes[a]["grid"], self.nodes[b]["grid"]),
                         rounds=None, math="exact")
                if e.op == "maximum" and isinstance(e.b, K.Const) and e.b.value == 0.0:
                    self.relu += 1
            else:
                d.update(holds=BOOL, grid=BOOL, rounds=None, math="exact")
        elif isinstance(e, K.Where):
            c, a, b = self.node(e.cond), self.node(e.a), self.node(e.b)
            d = {"kind": "where", "cond": c, "a": a, "b": b,
                 "holds": _unify(self.nodes[a]["holds"], self.nodes[b]["holds"]),
                 "grid": _wider(self.nodes[a]["grid"], self.nodes[b]["grid"]), "rounds": None, "math": "exact"}
        elif isinstance(e, K.Reduce):
            body = self.node(e.body)
            ax = self.axis(e.axis)
            d = {"kind": "reduce", "op": e.op, "axis": ax, "body": body}
            if e.op == "sum":
                exact = (isinstance(e.body, K.Binary) and e.body.op == "mul")
                d.update(holds=F64, grid=F64, accumulator=F64, start="+0.0", order="index_increasing",
                         terms="exact_products" if exact else "values", rounds=[F64], math="ieee",
                         adds=self.axes[ax])
                if exact:     # each term is the exact float64 product of its two operands, never rounded
                    self.nodes[body].update(holds=F64, grid=F64, rounds=None, math="exact",
                                            note="a term of the sum: the product is exact in float64")
            elif e.op == "osum":
                from ..kernel.ordersum import PRECISION_BITS
                d.update(holds=F64, grid=F32, accumulator="int64_grid", start="0", order="free",
                         terms="values_rounded_to_float32", grid_bits=PRECISION_BITS, rounds=[F32],
                         math="ieee")
            else:
                d.update(holds=F64, grid=self.nodes[body]["grid"], accumulator=F64,
                         start="-inf" if e.op == "max" else "+inf", order="index_increasing",
                         terms="values", rounds=None, math="exact")
        else:
            raise BoundsError("TS2143", f"kernel {self.k.name}: node {type(e).__name__} has no rounding model")
        d["id"] = len(self.nodes)
        self.nodes.append(d)
        self.ids[e] = d["id"]
        return d["id"]

    def reductions_of(self, root: int) -> List[Dict[str, Any]]:
        """Every reduction under ``root`` with its depth (enclosing reductions) and the length of its
        chain of single nested sums (a convolution: channel, kernel row, kernel column)."""
        out: Dict[int, Dict[str, Any]] = {}

        def inner_reduces(i, top=True):
            n = self.nodes[i]
            if n["kind"] == "reduce" and not top:
                return [i]
            got = []
            for key in ("x", "a", "b", "cond", "body"):
                if key in n and n[key] is not None:
                    got += inner_reduces(n[key], False)
            return got

        def go(i, depth):
            n = self.nodes[i]
            if n["kind"] == "reduce":
                if i not in out:
                    chain, j = 1, i
                    while True:
                        sub = inner_reduces(j)
                        if len(sub) != 1 or self.nodes[sub[0]]["op"] != "sum":
                            break
                        chain, j = chain + 1, sub[0]
                    inner = inner_reduces(i)
                    out[i] = {"node": i, "op": n["op"], "axis": n["axis"], "size": self.axes[n["axis"]],
                              "depth": depth, "accumulator": n["accumulator"], "start": n["start"],
                              "order": n["order"], "terms": n["terms"], "chain": chain,
                              "nested": inner[0] if inner else None}
                go(n["body"], depth + 1)
                return
            for key in ("x", "a", "b", "cond"):
                if key in n:
                    go(n[key], depth)

        go(root, 0)
        return list(out.values())

    def path_after_reduce(self, root: int, out_dtype: str) -> List[Dict[str, Any]]:
        """The operations from the outermost reduction on the root's path up to the store, each with
        the format it rounds to (None: exact)."""
        def find(i):
            n = self.nodes[i]
            if n["kind"] == "reduce":
                return [i]
            for key in ("x", "a", "b", "cond"):
                if key in n:
                    p = find(n[key])
                    if p:
                        return p + [i]
            return []

        path = find(root)
        steps = []
        for i in path[1:]:
            n = self.nodes[i]
            steps.append({"node": i, "op": n.get("op", n["kind"]), "rounds": n.get("rounds")})
        grid = self.nodes[root]["grid"]
        steps.append({"node": None, "op": "store", "rounds": _store_narrowing(grid, out_dtype) or None})
        return steps


def _canonical_sizes(ck, bindings: Dict[str, int]) -> Dict[str, int]:
    """The canonical kernel's symbol values (``kernel/compiler._bind`` maps them the same way)."""
    from ..kernel import ir as K
    user = dict(bindings)
    try:
        K.bind_derived(ck.kernel, user)
    except K.IRError:
        pass
    sizes: Dict[str, int] = {}
    byname = {b.name: b for b in ck.ck.inputs}
    for b in ck.kernel.inputs:
        cb = byname[ck.in_map[b.name]]
        for su, sc in zip(b.shape, cb.shape):
            if isinstance(sc, K.Sym) and isinstance(su, K.Sym) and su.name in user:
                sizes[sc.name] = int(user[su.name])
    try:
        K.bind_derived(ck.ck, sizes)
    except K.IRError as e:
        raise BoundsError("TS2143", f"kernel {ck.name}: {e}; export at fixed input shapes") from e
    return sizes


def _single_rounding(nodes: List[Dict[str, Any]], roots: List[int], store: Dict[int, List[str]]) -> Dict[str, Any]:
    """SEM-ELEM-5 and SEM-ELEM-6 on the derived nodes: every +, -, *, / and sqrt of float32 values is
    rounded to float32 once, either computed in float32 or computed in float64 and rounded by the
    ``round32`` (or the store) that reads it. float64 then float32 is a correct rounding for these ops
    (53 >= 2 * 24 + 2 bits). Returns the count checked and the node ids that break it."""
    parents: Dict[int, List[int]] = {}
    for n in nodes:
        for key in ("x", "a", "b", "cond", "body"):
            if key in n and n[key] is not None:
                parents.setdefault(n[key], []).append(n["id"])
    checked, bad = 0, []
    for n in nodes:
        if n.get("math") == "exact":
            continue      # an exact product, a term of a float64 sum
        if not ((n["kind"] == "binary" and n["op"] in ("add", "sub", "mul", "div"))
                or (n["kind"] == "unary" and n["op"] == "sqrt")):
            continue
        ops_ = [nodes[n[k]] for k in ("a", "b", "x") if k in n]
        if not all(o["kind"] == "const" or _within(o["grid"], F32) for o in ops_):
            continue
        checked += 1
        r = n.get("rounds") or []
        if r == [F32]:
            continue
        if r == [F64]:
            ps = parents.get(n["id"], [])
            ok = all(nodes[p]["kind"] == "unary" and nodes[p]["op"] == "round32" for p in ps)
            if n["id"] in roots:
                ok = ok and store.get(n["id"]) == [F32]
            if ok and (ps or n["id"] in roots):
                continue
        bad.append(n["id"])
    return {"checked": checked, "bad": bad}


def _narrow(rounds: Optional[List[str]]) -> List[str]:
    return [f for f in (rounds or []) if f != F64]


def _formula(nodes: List[Dict[str, Any]], i: int) -> str:
    n = nodes[i]
    k = n["kind"]
    if k == "const":
        v = n["value"]
        return repr(float.fromhex(v)) if isinstance(v, str) and v.startswith(("0x", "-0x")) else str(v)
    if k == "dim":
        return str(n["value"])
    if k == "index":
        return f"idx({n['axis']})"
    if k == "load":
        ix = []
        for a in n["index"]:
            if "axis" in a:
                ix.append(a["axis"])
            elif "const" in a:
                ix.append(str(a["const"]))
            else:
                t = " + ".join((f"{x['coeff']}*" if x["coeff"] != 1 else "") + x["axis"] for x in a["terms"])
                ix.append(f"{t}{a['offset']:+d}" if a["offset"] else t)
        return f"{n['buffer']}[{', '.join(ix)}]"
    tag = {F32: "32", F64: "64", F16: "16", BF16: "bf16"}
    if k == "unary":
        x = _formula(nodes, n["x"])
        if n["op"] == "round32":
            return f"rnd32({x})"
        if n["op"].startswith("rnd_"):
            return f"rnd{tag[n['op'][4:]]}(rnd32({x}))"
        r = n.get("rounds") or []
        return f"{n['op']}{tag.get(r[0], '') if r else ''}({x})"
    if k == "binary":
        a, b = _formula(nodes, n["a"]), _formula(nodes, n["b"])
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
        if n["op"] in sym:
            r = (n.get("rounds") or [I64])[0]
            return f"({a} {sym[n['op']]}{tag.get(r, '')} {b})"
        return f"{n['op']}({a}, {b})"
    if k == "where":
        return f"where({_formula(nodes, n['cond'])}, {_formula(nodes, n['a'])}, {_formula(nodes, n['b'])})"
    if k == "reduce":
        body = nodes[n["body"]]
        if n["op"] == "sum" and n["terms"] == "exact_products":
            inner = f"{_formula(nodes, body['a'])} *exact {_formula(nodes, body['b'])}"
        else:
            inner = _formula(nodes, n["body"])
        name = {"sum": "sum64", "osum": "osum", "max": "max", "min": "min"}[n["op"]]
        return f"{name}[{n['axis']}]({inner})"
    return "?"


def _encode(t) -> Dict[str, Any]:
    import torch
    t = t.detach().to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().astype("<u2").tobytes()
        enc = "bfloat16_bits_le"
    else:
        a = t.numpy()
        raw = a.astype(a.dtype.newbyteorder("<")).tobytes()
        enc = "raw_le"
    return {"encoding": enc, "base64": base64.b64encode(raw).decode("ascii"),
            "sha256": hashlib.sha256(raw).hexdigest()}


def _dt(t) -> str:
    return str(t.dtype).replace("torch.", "")


def export_rounding_model(compiled, inputs: Sequence, *, params: bool = True,
                          name: Optional[str] = None) -> Dict[str, Any]:
    """The rounding model of a program compiled for the CPU, as a JSON ready dict.

    Args:
        compiled: a ``truestar.compiler.CompiledProgram`` compiled with device "cpu".
        inputs: the input tensors of one call (they fix every symbolic size). The call is run once,
            verified against float64 as every first call is, before the model is derived.
        params: True (default) embeds every constant tensor the steps read (weights, rounded to the
            executor dtype), so the document alone re-executes the model; False lists their shapes
            and hashes only.
        name: the program name to record (default the program's own).

    Returns:
        A dict with ``schema``, ``schema_version``, ``device``, ``dtype``, ``slots`` (inputs,
        constants and step outputs), ``outputs``, ``steps`` (per step: ``ops`` with their
        docs/SEMANTICS.md rule ids and verdicts, the kernel expression ``nodes`` with the format
        each rounds to, the ``summary`` of reductions and rounding points, the ``formula``) and
        ``emulation`` ("exact", "bounded" when a libm function is involved, "partial" when a step
        has no model).

    Raises:
        BoundsError: TS2143 when the program is not a CPU program or a size cannot be bound.
    """
    import torch

    from ..compiler import runtime as RT
    from ..ir.reference import bind_symbols
    from ..kernel import ir as K
    from ..kernel.compiler import CODEGEN_VERSION
    from ..kernel.cpu_backend import PRODUCT_VERSION
    from .. import __version__

    opts = compiled.opts
    if opts.device != "cpu":
        raise BoundsError("TS2143", f"a rounding model is exported for programs compiled on 'cpu', not "
                                    f"{opts.device!r}; the GPU kernels' model is not stated yet "
                                    "(docs/VERIFIER_BOUNDS.md, Limits)")
    inputs = list(inputs)
    compiled(inputs)
    plan = compiled.plan
    prog = compiled.program
    dtype = opts.dtype
    bindings = {str(k): int(v) for k, v in bind_symbols(prog, inputs).items()}
    order_free = bool(getattr(opts, "policy_invariant", False) or getattr(opts, "same_bits", False))

    slots: Dict[int, Dict[str, Any]] = {}
    for i, (s, v, t) in enumerate(zip(plan.in_slots, prog.inputs, inputs)):
        fl = t.dtype.is_floating_point
        sd = (compiled._in_dtypes[i] if compiled._in_dtypes[i] else dtype) if fl else _dt(t)
        sd = str(sd).replace("torch.", "")
        slots[s] = {"slot": s, "role": "input", "index": i, "name": v.name, "shape": list(t.shape),
                    "dtype": sd,
                    "rounding": ({"at": "call", "to": sd, "mode": "nearest_even", "rule": R.INPUT_RULE}
                                 if fl and sd != F64 else None)}
    names = {}
    for p in prog.params:
        names[id(prog.param_data.get(p.name))] = p.name
    for s, t in enumerate(plan.template):
        if t is None or not isinstance(t, torch.Tensor) or s in slots:
            continue
        e = {"slot": s, "role": "constant", "shape": list(t.shape), "dtype": _dt(t)}
        enc = _encode(t)
        if params:
            e["data"] = enc
        else:
            e["data"] = {"encoding": enc["encoding"], "sha256": enc["sha256"]}
        slots[s] = e

    steps = []
    emulation = "exact"
    for si, st in enumerate(plan.steps):
        ops = [n.op for n in st.nodes]
        entry: Dict[str, Any] = {"index": si, "kind": st.kind, "name": st.name, "ops": []}
        if isinstance(st, RT.KernelStep):
            ck = st.ck
            if ck.backend != "cpu":
                raise BoundsError("TS2143", f"step {st.name} runs on {ck.backend!r}, not the CPU backend")
            if _float32_contract(ck):
                raise BoundsError("TS2143", f"step {st.name} sums under the float32 contraction contract "
                                            "(the default since 0.3.1); the rounding model states the float64 "
                                            "one: compile under TRUESTAR_CPU_ACC=float64 (truestar.bounds."
                                            "rounding.float64_contract, as rounding_model does)")
            kern = ck.ck
            sizes = _canonical_sizes(ck, bindings)
            math_mode = "round_once" if (ck.opts or {}).get("math") == "round_once" else "libm"
            ex = _KernelExport(kern, sizes, math_mode)
            inv = {ck.in_map[n]: n for n in ck.in_map}
            in_pos = {n: i for i, n in enumerate(ck._in_names)}
            buffers = {}
            for b in kern.inputs:
                slot = st.in_slots[in_pos[inv[b.name]]]
                buffers[b.name] = {"slot": slot, "shape": [ex.size(x) for x in b.shape], "dtype": b.dtype}
            outs_slots = st.outs if st.outs is not None else [st.out]
            outputs = []
            summary_outs = []
            reductions: List[Dict[str, Any]] = []
            for j, (ko, co) in enumerate(zip(ck.kernel.outputs, kern.outputs)):
                root = ex.node(co.expr)
                axes = [ex.axis(a) for a in co.axes]
                out_dtype = co.dtype
                slot = outs_slots[j]
                shape = [] if (st.scalar and not co.axes) or not co.axes else [ex.axes[a] for a in axes]
                path = ex.path_after_reduce(root, out_dtype)
                store = _store_narrowing(ex.nodes[root]["grid"], out_dtype)
                outputs.append({"name": co.name, "slot": slot, "axes": axes, "dtype": out_dtype, "expr": root,
                                "store": {"to": [F32] + ([out_dtype] if out_dtype in (F16, BF16) else [])
                                          if out_dtype != F64 else [], "rounds": store, "mode": "nearest_even",
                                          "nan": "canonical quiet NaN (0x7FC00000) in the tiled forms; a computed "
                                                 "NaN's sign and payload are not part of the model (SEM-ELEM-12)"},
                                "formula": _formula(ex.nodes, root)})
                nar = [f for p in path for f in _narrow(p["rounds"])]
                summary_outs.append({"output": co.name, "has_reduce": any(n["kind"] == "reduce" for n in ex.nodes),
                                     "after_last_reduce": path, "narrowings_after_last_reduce": nar})
                slots[slot] = {"slot": slot, "role": "value", "step": si, "shape": shape,
                               "dtype": str(getattr(st, "out_dtype", None) or "").replace("torch.", "") or out_dtype}
                reductions += ex.reductions_of(root)
            points = []
            for n in ex.nodes:
                r = n.get("rounds")
                if not r:
                    continue
                if n["kind"] == "reduce":
                    if n["op"] == "sum":
                        points.append({"node": n["id"], "op": "sum", "to": F64, "count": n["adds"],
                                       "mode": "nearest_even", "math": "ieee", "where": "each add of the accumulator"})
                    else:
                        points.append({"node": n["id"], "op": "osum", "to": F32, "count": 1, "mode": "nearest_even",
                                       "math": "ieee", "where": "the grid total, once (each term onto the "
                                                                "row's 2^L grid before it, exactly in int64)"})
                    continue
                for f in r:
                    points.append({"node": n["id"], "op": n["op"], "to": f, "count": 1, "mode": "nearest_even",
                                   "math": n["math"], **({"ulps": n["ulps"]} if "ulps" in n else {})})
            for o in outputs:
                for f in o["store"]["rounds"]:
                    points.append({"node": None, "op": "store", "output": o["name"], "to": f, "count": 1,
                                   "mode": "nearest_even", "math": "ieee"})
            single = _single_rounding(ex.nodes, [o["expr"] for o in outputs],
                                      {o["expr"]: o["store"]["rounds"] for o in outputs})
            summary = {"single_rounding": single, "reductions": reductions, "outputs": summary_outs, "rounding_points": points,
                       "libm_nodes": ex.libm, "relu_nodes": ex.relu, "transcendentals": math_mode}
            step_osum = any(r["op"] == "osum" for r in reductions)
            for n in st.nodes:
                ids = R.rules_for(n.op, dtype, order_free=step_osum)
                checks = []
                for rid in ids:
                    verdict, why = R.check_rule(rid, n.op, summary, dtype)
                    checks.append({"rule": rid, "verdict": verdict, "reason": why})
                entry["ops"].append({"op": n.op, "values": [o.name for o in n.outputs], "rules": ids,
                                     "rule_checks": checks})
            entry.update(buffers=buffers, axes=dict(ex.axes), nodes=ex.nodes, outputs=outputs, summary=summary,
                         emulation="bounded" if ex.libm else "exact")
            if ex.libm and emulation == "exact":
                emulation = "bounded"
        elif isinstance(st, RT.ImplStep) and ops and ops[0] in ("reshape", "permute", "expand", "select",
                                                                  "slice", "cat"):
            node = st.nodes[0]
            from ..ir.core import eval_dim
            out_shape = [int(eval_dim(d, {k: v for k, v in bind_symbols(prog, inputs).items()}))
                         for d in node.outputs[0].type.shape]
            attrs = {k: (list(v) if isinstance(v, tuple) else v) for k, v in node.attrs.items()
                     if isinstance(v, (int, float, str, list, tuple, type(None)))}
            entry.update(op=ops[0], inputs=list(st.in_slots), out=st.out, shape=out_shape, attrs=attrs,
                         emulation="exact")
            entry["ops"].append({"op": ops[0], "values": [o.name for o in node.outputs],
                                 "rules": R.rules_for(ops[0], dtype),
                                 "rule_checks": [{"rule": r, "verdict": "consistent",
                                                  "reason": "data movement, no arithmetic"}
                                                 for r in R.rules_for(ops[0], dtype)]})
            src = slots.get(st.in_slots[0], {})
            slots[st.out] = {"slot": st.out, "role": "value", "step": si, "shape": out_shape,
                             "dtype": src.get("dtype", dtype)}
        else:
            e = st.entry()
            entry.update(emulation="unsupported",
                         reason=f"a {st.kind} step has no exported rounding model"
                                + (f" ({e.get('path')})" if e.get("path") else ""))
            for n in st.nodes:
                entry["ops"].append({"op": n.op, "values": [o.name for o in n.outputs],
                                     "rules": R.rules_for(n.op, dtype), "rule_checks": []})
            emulation = "partial"
        steps.append(entry)

    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "program": name or prog.name,
        "device": "cpu",
        "dtype": dtype,
        "truestar_version": __version__,
        "kernel_contract": {"codegen": CODEGEN_VERSION, "product": PRODUCT_VERSION, "cpu_acc": CONTRACT},
        "order_free_sums": order_free,
        "semantics": "docs/SEMANTICS.md",
        "rounding_mode": "IEEE 754 round to nearest, ties to even, at every listed point; no fused "
                         "multiply add except on exact float64 products; subnormals kept",
        "symbols": bindings,
        "slots": [slots[k] for k in sorted(slots)],
        "inputs": list(plan.in_slots),
        "outputs": list(plan.out_slots),
        "steps": steps,
        "emulation": emulation,
    }


def rounding_model(model, inputs, dtype: str = "float32", *, policy_invariant: bool = False,
                   params: bool = True) -> Tuple[Dict[str, Any], Any]:
    """Import an ``nn.Module``, compile it for the CPU under the float64 contraction contract
    (``float64_contract``) and export its rounding model. Calls of the returned program at a new
    input size compile again: make them inside ``float64_contract()`` too.

    Args:
        model: a torch ``nn.Module`` (put in eval mode by the caller when that matters).
        inputs: a tensor or a tuple of forward argument tensors.
        dtype: the executor dtype, "float32" (default), "float16" or "bfloat16".
        policy_invariant: True compiles with order free row sums (SEM-OSUM-1).
        params: True (default) embeds the constants.

    Returns:
        (model_dict, compiled_program).
    """
    import torch

    from .. import ir
    from ..compiler import CompiledExecutor

    args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    with torch.no_grad():
        prog = ir.import_module(model, args)
    with float64_contract():     # the contract the model states (module docstring)
        cp = CompiledExecutor("cpu", dtype, policy_invariant=policy_invariant).prepare(prog)
        return export_rounding_model(cp, args, params=params, name=type(model).__name__), cp
