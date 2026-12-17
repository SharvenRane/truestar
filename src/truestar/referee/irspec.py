"""IR program requests: a Truestar IR program (``truestar.ir.Program``, a ``.tstar`` artifact's program)
turned into a referee program spec, node by node, so a request of a native program is logged and
replayed like any other (docs/REFEREE.md, IR program requests).

Every IR node becomes one spec op of its own (one kernel each), so a divergence is named at the
IR node that computed it, by the node's own value name. The translation covers the nodes the spec
can express with one answer on every device:

    exp log sqrt rsqrt sigmoid tanh relu abs neg      unary, no attributes
    add sub mul div maximum minimum                    binary; a one element ``full`` or param operand
                                                       becomes a constant
    sum mean amax amin                                 over one dim (``dims`` of length one)
    softmax                                            over ``dim``
    layer_norm                                         over the last dim, weight and bias optional
    matmul                                             2 dim operands, float16 or bfloat16 (float32 with tf32)
    linear                                             a 2 dim input and a weight param: the product
                                                       with the param's transpose (stored as a new input
                                                       ``<weight>_t``), then the bias add as its own op

Params are program inputs of the spec, their data passed with every request (``ir_inputs``), so
the log alone replays the request. Anything else (another op, an attribute the spec does not
carry, a symbolic size that is an expression, float64 or integer values, a float32 product
without ``tf32``) is refused with SpecError (TS2601) naming the node, never approximated.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import torch

from .spec import DTYPES, SpecError, build, make_spec

UNARY_NODES = ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "relu", "abs", "neg")
BINARY_NODES = ("add", "sub", "mul", "div", "maximum", "minimum")
REDUCE_NODES = {"sum": "sum", "mean": "mean", "amax": "max", "amin": "min"}
NODES = UNARY_NODES + BINARY_NODES + tuple(REDUCE_NODES) + ("softmax", "layer_norm", "matmul", "linear", "full")

_OK = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}$")


class _Names:
    """IR value names to spec names: kept when valid, else cleaned and made unique."""

    def __init__(self) -> None:
        self.map: Dict[str, str] = {}
        self.used: set = set()

    def __call__(self, ir_name: str) -> str:
        if ir_name in self.map:
            return self.map[ir_name]
        nm = ir_name if _OK.match(ir_name) else re.sub(r"[^A-Za-z0-9_]", "_", ir_name)[:56] or "v"
        if not _OK.match(nm):
            nm = "v_" + nm
        base, k = nm, 1
        while nm in self.used:
            nm, k = f"{base[:56]}_{k}", k + 1
        self.used.add(nm)
        self.map[ir_name] = nm
        return nm


def _dtype(v, what: str) -> str:
    nm = str(v.type.dtype).replace("torch.", "")
    if nm not in DTYPES:
        raise SpecError(f"[TS2601] {what}: value {v.name} is {nm}; the referee spec takes {', '.join(DTYPES)}")
    return nm


def _dims(v, what: str) -> List[Any]:
    out = []
    for d in v.type.shape:
        if isinstance(d, int):
            out.append(d)
        elif getattr(d, "is_Symbol", False):
            out.append(str(d))
        elif getattr(d, "is_Integer", False):
            out.append(int(d))
        else:
            raise SpecError(f"[TS2601] {what}: value {v.name} has the size {d}, an expression; the referee spec "
                            f"takes ints and plain symbols")
    return out


def _scalar(t: torch.Tensor) -> Optional[float]:
    if t.numel() == 1 and (t.dtype.is_floating_point or t.dtype in (torch.int64, torch.int32)):
        return float(t.reshape(-1)[0])
    return None


def from_ir(program, tf32: bool = False) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor], Dict[str, str]]:
    """The referee spec of an IR program, node by node.

    Args:
        program: a ``truestar.ir.Program`` (no state, no random key).
        tf32: let float32 matmul and linear nodes round their operands to TF32 (a different product
            than float32, chosen on purpose); without it they are refused.

    Returns:
        (spec, params, names): the spec; the param tensors keyed by their spec input names (a
        linear weight as its transpose); and each IR input name's spec name.
    """
    if getattr(program, "state", None) or getattr(program, "key", None):
        raise SpecError("[TS2601] IR program: training state and random keys have no referee form")
    names = _Names()
    inputs: List[Tuple[str, List[Any], str]] = []
    params: Dict[str, torch.Tensor] = {}
    consts: Dict[int, float] = {}       # id(value) -> a one element value used as a constant
    for v in program.inputs:
        inputs.append((names(v.name), _dims(v, f"input {v.name}"), _dtype(v, f"input {v.name}")))
    param_vals = {}
    for v in program.params:
        data = program.param_data[v.name]
        param_vals[id(v)] = v
        s = _scalar(data)
        if s is not None:
            consts[id(v)] = s
    used_params: Dict[int, Any] = {}
    ops: List[Tuple[str, str, Any]] = []

    def operand(x, what: str, const_ok: bool):
        if x is None:
            raise SpecError(f"[TS2601] {what}: an operand is missing")
        if const_ok and id(x) in consts:
            return ["const", float(consts[id(x)]).hex()]
        if id(x) in param_vals:
            used_params[id(x)] = x
        if id(x) in consts and id(x) not in param_vals:
            raise SpecError(f"[TS2601] {what}: the one element value {x.name} is used where a tensor is needed")
        return names(x.name)

    for k, n in enumerate(program.nodes):
        what = f"IR node {k} ({n.op} -> {n.output.name})"
        if n.extra_outputs:
            raise SpecError(f"[TS2601] {what}: defines several values; the referee spec has one per op")
        if n.op not in NODES:
            raise SpecError(f"[TS2601] {what}: the IR op {n.op!r} has no referee form; the spec covers "
                            f"{', '.join(NODES)}")
        out = n.output
        if n.op == "full":
            shape = [int(d) for d in out.type.shape] if all(isinstance(d, int) for d in out.type.shape) else None
            val = n.attrs.get("value")
            bad_val = isinstance(val, bool) or not isinstance(val, (int, float))
            if shape is None or any(d != 1 for d in shape) or bad_val:
                raise SpecError(f"[TS2601] {what}: only a one element numeric full is a constant here")
            consts[id(out)] = float(val)
            continue
        dt = _dtype(out, what)
        w = names(out.name)
        a = n.attrs
        if n.op in UNARY_NODES or n.op in BINARY_NODES:
            if a:
                raise SpecError(f"[TS2601] {what}: attributes {sorted(a)} have no referee form")
        if n.op in UNARY_NODES:
            ops.append((f"n{k}_{n.op}", w, [n.op, operand(n.inputs[0], what, False)]))
        elif n.op in BINARY_NODES:
            x, y = (operand(i, what, True) for i in n.inputs)
            if isinstance(x, list) and isinstance(y, list):
                raise SpecError(f"[TS2601] {what}: both operands are constants")
            ops.append((f"n{k}_{n.op}", w, [n.op, x, y]))
        elif n.op in REDUCE_NODES:
            dims = a.get("dims")
            if not dims or len(dims) != 1 or set(a) - {"dims", "keepdim"}:
                raise SpecError(f"[TS2601] {what}: a reduction over one dim only (dims {dims})")
            ops.append((f"n{k}_{n.op}", w, [REDUCE_NODES[n.op], operand(n.inputs[0], what, False), int(dims[0]),
                                            bool(a.get("keepdim", False))]))
        elif n.op == "softmax":
            if set(a) - {"dim"}:
                raise SpecError(f"[TS2601] {what}: attributes {sorted(set(a) - {'dim'})} have no referee form")
            ops.append((f"n{k}_softmax", w, ["softmax", operand(n.inputs[0], what, False), int(a["dim"])]))
        elif n.op == "layer_norm":
            if len(a.get("normalized_shape", ())) != 1 or set(a) - {"normalized_shape", "eps"}:
                raise SpecError(f"[TS2601] {what}: a layer norm over the last dim only")
            x, wt, b = (list(n.inputs) + [None, None])[:3]
            ops.append((f"n{k}_layer_norm", w, ["layer_norm", operand(x, what, False),
                                                None if wt is None else operand(wt, what, False),
                                                None if b is None else operand(b, what, False),
                                                float(a.get("eps", 1e-5))]))
        elif n.op == "matmul":
            if a:
                raise SpecError(f"[TS2601] {what}: attributes {sorted(a)} have no referee form")
            e = ["matmul", operand(n.inputs[0], what, False), operand(n.inputs[1], what, False)]
            ops.append((f"n{k}_matmul", w, e + (["tf32"] if tf32 and dt == "float32" else [])))
        elif n.op == "linear":
            x, wt, b = (list(n.inputs) + [None, None])[:3]
            if wt is None or id(wt) not in param_vals:
                raise SpecError(f"[TS2601] {what}: a linear node's weight must be a param (its transpose is stored "
                                f"as an input)")
            if a:
                raise SpecError(f"[TS2601] {what}: attributes {sorted(a)} have no referee form")
            tname = names(wt.name + "_t")
            if tname not in params:
                params[tname] = program.param_data[wt.name].detach().t().contiguous()
                inputs.append((tname, [int(d) for d in reversed(wt.type.shape)], _dtype(wt, what)))
            mm = ["matmul", operand(x, what, False), tname] + (["tf32"] if tf32 and dt == "float32" else [])
            if b is None:
                ops.append((f"n{k}_linear", w, mm))
            else:
                ops.append((f"n{k}_linear", names(out.name + "_mm"), mm))
                ops.append((f"n{k}_bias", w, ["add", names(out.name + "_mm"), operand(b, what, False)]))
    for v in program.outputs:
        if id(v) in consts:
            raise SpecError(f"[TS2601] IR output {v.name} is a constant, not computed")
    for v in used_params.values():
        inputs.append((names(v.name), _dims(v, f"param {v.name}"), _dtype(v, f"param {v.name}")))
        params[names(v.name)] = program.param_data[v.name].detach()
    spec = make_spec(inputs, ops, [names(v.name) for v in program.outputs])
    build(spec)   # refuse here what the spec checks cannot see (shapes, product dtypes), not at record time
    return spec, params, {v.name: names(v.name) for v in program.inputs}


def ir_inputs(program, inputs: Dict[str, torch.Tensor], tf32: bool = False):
    """(spec, request inputs) for one request of an IR program: the caller's inputs under their spec
    names plus every param the spec reads.

    Args:
        program: the IR program.
        inputs: tensors keyed by the IR input names.
        tf32: as ``from_ir``.
    """
    spec, params, names = from_ir(program, tf32)
    missing = sorted(set(names) - set(inputs))
    if missing:
        raise SpecError(f"[TS2601] IR program: inputs {missing} are not given")
    out = {names[k]: t for k, t in inputs.items() if k in names}
    out.update(params)
    return spec, out
