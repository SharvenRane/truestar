"""Declared input ranges: prove that no value of a program overflows a target format
(docs/VERIFIER_BOUNDS.md, Declared ranges; docs/RANGE.md).

``truestar range`` measures peaks on calibration inputs and proves safety only for the box those
inputs span. A static analyzer that proves the absence of float overflow needs the
user to declare the input ranges instead: then the proof covers every input the deployment can see.
``prove_no_overflow`` takes such a declaration, runs the interval rules of rangecheck/interval.py
from the declared box (the same propagation ``truestar range`` uses for its static bounds), widens
every op's interval by the rounding the target can add to it, and either proves every float value
(and every intermediate of a composite op the target runs decomposed) stays within the format's
largest finite value, or refuses:

* TS2140: the declared range can overflow; the first op whose bound passes the maximum is named
  with its module, source line, bound and margin;
* TS2141: an op has no interval rule (or its rule cannot bound it from finite inputs), so the
  values from there on are not proved; the op is named;
* TS2142: the declaration is invalid (a missing input, min above max, a non finite end).

Proof scope, stated in every result: every input inside the declared box at the shapes of
``get_inputs()``; weights as stored; each op's computed result within ``e_op`` of its exact value on
the computed inputs, relative to its interval's magnitude, with ``e_op`` one unit roundoff of the
format for a stored value, plus ``gamma_n`` of float32 for an op that accumulates n terms in float32,
plus 4 float32 ulps for a transcendental function (the op model of docs/TOLERANCE.md). Not covered:
inputs outside the box, other shapes, NaN from invalid operations (0/0, log of a negative), and a
runtime whose kernels break the op model (a float16 accumulator).

Declaration JSON (``schema`` ``truestar.input_ranges``, ``version`` 1)::

    {"schema": "truestar.input_ranges", "version": 1,
     "inputs": [{"index": 0, "min": -4.0, "max": 4.0}]}

An input may be named (``"name"``, the forward argument's name in the imported program) instead of
indexed. Python: ``declare((-4, 4))`` or ``declare(x=(-4, 4))``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .formats import Target, get_target
from .interval import UNBOUNDED, Interval, concrete_shapes, mag, propagate

DECL_SCHEMA = "truestar.input_ranges"
DECL_VERSION = 1
U32 = 2.0 ** -24
TRANSCENDENTAL = ("exp", "log", "tanh", "sigmoid", "erf", "gelu", "silu", "softmax", "log_softmax", "cos",
                  "sin", "rsqrt", "expm1", "attention", "hardswish")
ACCUMULATING = ("linear", "matmul", "conv2d", "sum", "mean", "cumsum", "layer_norm", "rms_norm", "group_norm",
                "batch_norm", "softmax", "log_softmax", "attention", "vector_norm", "avg_pool2d",
                "adaptive_avg_pool2d", "conv_transpose2d")
EXACT = ("reshape", "permute", "expand", "select", "slice", "flip", "contiguous", "max_pool2d",
         "adaptive_max_pool2d", "amax", "amin", "index_select", "gather", "select_dynamic", "sort", "topk",
         "index", "cat", "relu", "neg", "abs", "clamp", "maximum", "minimum", "where", "pad", "triu", "tril",
         "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or", "logical_not", "any", "cast")


class DeclarationError(ValueError):
    """TS2142: an input range declaration that cannot be used."""

    code = "TS2142"

    def __init__(self, message: str):
        super().__init__(f"[TS2142] {message}")


@dataclass
class Declaration:
    """Declared ranges per program input: ``ranges[i]`` is (lo, hi) or None (not declared).

    Args:
        by_index: {input index: (lo, hi)}.
        by_name: {input name: (lo, hi)}.
    """

    by_index: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    by_name: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def to_json(self) -> Dict[str, Any]:
        """The declaration as its JSON document."""
        items = [{"index": i, "min": lo, "max": hi} for i, (lo, hi) in sorted(self.by_index.items())]
        items += [{"name": n, "min": lo, "max": hi} for n, (lo, hi) in sorted(self.by_name.items())]
        return {"schema": DECL_SCHEMA, "version": DECL_VERSION, "inputs": items}

    def box(self, prog) -> List[Interval]:
        """The input box of ``prog`` (one interval per program input).

        Args:
            prog: the imported Program.

        Returns:
            A list of intervals; a float input that is not declared raises DeclarationError, a
            non float input (token ids) gets the unbounded interval.
        """
        names = [v.name for v in prog.inputs]
        unknown = [n for n in self.by_name if n not in names]
        if unknown:
            raise DeclarationError(f"declared inputs {unknown} are not inputs of the program; its inputs are "
                                   f"{names}")
        bad = [i for i in self.by_index if not 0 <= i < len(names)]
        if bad:
            raise DeclarationError(f"declared input indices {bad} are out of range; the program has "
                                   f"{len(names)} inputs")
        box = []
        for i, v in enumerate(prog.inputs):
            r = self.by_index.get(i, self.by_name.get(v.name))
            if not v.type.dtype.is_floating_point:
                box.append(UNBOUNDED if r is None else (float(r[0]), float(r[1])))
                continue
            if r is None:
                raise DeclarationError(f"float input {i} ({v.name}) has no declared range; declare every float "
                                       "input")
            box.append((float(r[0]), float(r[1])))
        return box


def _check_range(where: str, r) -> Tuple[float, float]:
    try:
        lo, hi = float(r[0]), float(r[1])
    except (TypeError, ValueError, IndexError) as e:
        raise DeclarationError(f"{where}: a range is a (min, max) pair of numbers, got {r!r}") from e
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise DeclarationError(f"{where}: min and max must be finite, got {lo}, {hi}")
    if lo > hi:
        raise DeclarationError(f"{where}: min {lo} is above max {hi}")
    return lo, hi


def declare(*ranges, **named) -> Declaration:
    """Declare input ranges in Python.

    Args:
        *ranges: (min, max) per input, in order; None leaves an input undeclared.
        **named: (min, max) per input name.

    Returns:
        A Declaration.

    Raises:
        DeclarationError: TS2142 for a range that is not a finite (min, max) pair with min <= max.
    """
    d = Declaration()
    for i, r in enumerate(ranges):
        if r is not None:
            d.by_index[i] = _check_range(f"input {i}", r)
    for n, r in named.items():
        d.by_name[n] = _check_range(f"input {n}", r)
    return d


def load_declaration(src: Union[str, Dict[str, Any]]) -> Declaration:
    """Read a declaration from a JSON file path or an already parsed dict.

    Args:
        src: a path or a dict in the ``truestar.input_ranges`` schema.

    Returns:
        A Declaration.

    Raises:
        DeclarationError: TS2142 when the file cannot be read or the document is not valid.
    """
    if isinstance(src, str):
        try:
            with open(src, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            raise DeclarationError(f"cannot read the declaration {src}: {e}") from e
    else:
        doc = src
    if not isinstance(doc, dict) or doc.get("schema") != DECL_SCHEMA:
        raise DeclarationError(f"the declaration must be a JSON object with \"schema\": \"{DECL_SCHEMA}\"")
    if doc.get("version") != DECL_VERSION:
        raise DeclarationError(f"declaration version {doc.get('version')!r} is not supported (version {DECL_VERSION})")
    items = doc.get("inputs")
    if not isinstance(items, list) or not items:
        raise DeclarationError("the declaration needs a non empty \"inputs\" list")
    d = Declaration()
    for k, it in enumerate(items):
        if not isinstance(it, dict) or ("index" not in it and "name" not in it):
            raise DeclarationError(f"inputs[{k}] needs \"index\" or \"name\", and \"min\" and \"max\"")
        r = _check_range(f"inputs[{k}]", (it.get("min"), it.get("max")))
        if "index" in it:
            if not isinstance(it["index"], int) or isinstance(it["index"], bool):
                raise DeclarationError(f"inputs[{k}].index must be an int")
            d.by_index[it["index"]] = r
        else:
            d.by_name[str(it["name"])] = r
    return d


def op_error(node, tgt: Target, in_shapes, out_shape) -> float:
    """The relative rounding error ``e_op`` the proof allows on top of an op's exact value.

    Args:
        node: the IR node.
        tgt: the target.
        in_shapes: concrete input shapes.
        out_shape: the output shape.

    Returns:
        e_op, a float.
    """
    op = node.op
    u = 2.0 ** -tgt.fmt.bits
    if op in EXACT:
        return 0.0
    e = u
    if op in ACCUMULATING:
        n = 1
        try:
            if op in ("linear", "matmul"):
                n = int(in_shapes[0][-1])
            elif op == "conv2d":
                n = int(math.prod(in_shapes[1][1:]))
            elif in_shapes and in_shapes[0]:
                n = max(1, int(math.prod(in_shapes[0])) // max(1, int(math.prod(out_shape or (1,)))))
        except (TypeError, IndexError):
            n = 1 << 20
        acc = u if tgt.decomposed and op in ("sum", "mean") else U32
        e += n * acc / max(1e-300, 1 - n * acc) + U32
    if op in TRANSCENDENTAL:
        e += 8 * U32
    return e


@dataclass
class ProofResult:
    """The outcome of ``prove_no_overflow``.

    Args:
        status: "proved" or "refused".
        target: the target name.
        code: None when proved, else TS2140 or TS2141.
        op, value, module, source: the op the refusal names (empty when proved).
        bound: that op's bound magnitude; ``max`` the format's largest finite value.
        values: float values checked; ``hidden``: composite intermediates checked.
        worst: the smallest margin to the maximum in bits over the proved values.
        scope: the proof scope sentence.
        message: one line.
    """

    status: str
    target: str
    code: Optional[str]
    message: str
    scope: str
    max: float
    values: int = 0
    hidden: int = 0
    op: str = ""
    value: str = ""
    module: str = ""
    source: str = ""
    bound: float = 0.0
    headroom_bits: Optional[float] = None
    declared: Dict[str, Any] = field(default_factory=dict)
    unproven: List[Dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """JSON ready form."""
        d = dict(self.__dict__)
        for k in ("bound", "max", "headroom_bits"):
            v = d.get(k)
            if isinstance(v, float) and not math.isfinite(v):
                d[k] = "inf" if v > 0 else "-inf"
        return d


def _bits(fmt_max: float, b: float) -> float:
    if b == 0:
        return math.inf
    if not math.isfinite(b):
        return -math.inf
    return math.log2(fmt_max / b)


def prove_no_overflow(model, inputs, declared: Union[Declaration, Dict[str, Any], str], target: str = "fp16",
                      program=None) -> ProofResult:
    """Prove that no float value of the program leaves the target format's range for any input in the
    declared box, or name the op where it can.

    Args:
        model: the ``nn.Module`` (imported once with ``inputs``), or None when ``program`` is given.
        inputs: forward argument tensors (they fix the shapes; their values need not lie in the box).
        declared: a Declaration, a parsed declaration dict or a JSON file path.
        target: a ``truestar range`` target (fp16, bf16, fp8-e4m3, fp8-e5m2, ane, webgpu-f16).
        program: an already imported Program (optional).

    Returns:
        A ProofResult.

    Raises:
        DeclarationError: TS2142 for an invalid declaration.
    """
    from .. import ir
    from ..ir.reference import bind_symbols
    from .analysis import parse_source
    from .composite import HARMFUL_HIDDEN

    tgt = get_target(target)
    fmt = tgt.fmt
    decl = declared if isinstance(declared, Declaration) else load_declaration(declared)
    args = (inputs,) if isinstance(inputs, torch.Tensor) else tuple(inputs)
    if program is None:
        with torch.no_grad():
            program = ir.import_module(model, args)
    prog = program
    box = decl.box(prog)
    shapes = concrete_shapes(prog, bind_symbols(prog, list(args)))

    def widen(node, iv, shp, out_shape):
        lo, hi = iv
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return iv
        e = op_error(node, tgt, shp, out_shape)
        if e == 0:
            return iv
        tiny = fmt.min_subnormal
        return (lo - abs(lo) * e - tiny, hi + abs(hi) * e + tiny)

    bounds = propagate(prog, box, shapes, widen=widen)
    scope = (f"every input in the declared box {[list(b) for b in box]} at the shapes of the given inputs; weights "
             f"as stored; each op's result within e_op of its exact value on the computed inputs (one unit "
             f"roundoff of {fmt.name}, plus gamma_n of float32 for an op that sums n terms, plus 8 float32 unit "
             f"roundoffs for a transcendental function: the op model of docs/TOLERANCE.md); "
             f"{'composite ops decomposed, every intermediate stored in ' + fmt.name if tgt.decomposed else 'composite ops fused with float32 internals'}. "
             "Not covered: inputs outside the box, other shapes, NaN from invalid operations, kernels that break "
             "the op model (a float16 accumulator).")
    res = ProofResult("proved", tgt.name, None, "", scope, fmt.max, declared=decl.to_json())
    worst = math.inf
    first_inf_input = None
    for n in prog.nodes:
        if not n.output.type.dtype.is_floating_point:
            continue
        b = bounds.of(n.output)
        m = mag(b)
        ins_finite = all(x is None or not getattr(x.type, "dtype", torch.float32).is_floating_point
                         or math.isfinite(mag(bounds.of(x))) for x in n.inputs)
        w = parse_source(n.source)
        where = f"{w.file}:{w.line}" if w.file else ""
        module = w.module
        if id(n) in bounds.no_rule and ins_finite:
            res.unproven.append({"op": n.op, "value": n.output.name, "module": module, "source": where,
                                 "reason": bounds.no_rule[id(n)]})
            if first_inf_input is None:
                first_inf_input = n
            continue
        if not ins_finite:
            continue       # downstream of an op already named
        res.values += 1
        hid = bounds.hidden.get(id(n), {}) if tgt.decomposed else {}
        hm = {k: mag(v) for k, v in hid.items() if k in HARMFUL_HIDDEN.get(n.op, ())}
        res.hidden += len(hm)
        over = None
        if not math.isfinite(m) or m > fmt.max:
            over = (n.output.name, m, "")
        else:
            for k, v in hm.items():
                if not math.isfinite(v) or v > fmt.max:
                    over = (f"{n.output.name}.{k}", v, k)
                    break
        if over is not None:
            res.status, res.code = "refused", "TS2140"
            res.op, res.value, res.module, res.source, res.bound = n.op, over[0], module, where, over[1]
            res.headroom_bits = _bits(fmt.max, over[1])
            what = f"the {over[2]} inside {n.op}" if over[2] else n.op
            res.message = (f"the declared range can overflow {fmt.name} at {what} ({over[0]}"
                           f"{', module ' + module if module else ''}{', ' + where if where else ''}): its bound "
                           f"{over[1]:.4g} passes the largest finite value {fmt.max:.6g}"
                           + (f" by {-res.headroom_bits:.2f} bits" if math.isfinite(over[1]) else
                              " (the rule cannot bound it: a divisor whose range holds 0, or an exp of a large range)"))
            return res
        worst = min(worst, _bits(fmt.max, max([m] + list(hm.values()))))
    res.headroom_bits = worst if math.isfinite(worst) else None
    if res.unproven:
        u = res.unproven[0]
        res.status, res.code = "refused", "TS2141"
        res.op, res.value, res.module, res.source = u["op"], u["value"], u["module"], u["source"]
        res.message = (f"not proved: {u['op']} ({u['value']}{', ' + u['source'] if u['source'] else ''}) has "
                       f"{u['reason']}, so the values computed from it are not covered; {res.values} values before "
                       "it are within range")
        return res
    res.message = (f"proved: all {res.values} float values{' and ' + str(res.hidden) + ' composite intermediates' if res.hidden else ''} "
                   f"stay within +-{fmt.max:.6g} for every input in the declared box"
                   + (f" (smallest margin {worst:.2f} bits)" if math.isfinite(worst) else ""))
    return res
