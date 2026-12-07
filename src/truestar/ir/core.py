"""Core data structures of the Truestar tensor IR.

A program is a list of nodes in SSA form. Every value has a type: a dtype and a shape whose dims are
ints or symbolic expressions over named symbols (for example ``B`` or ``4*B``). Ops are pure: a
node reads its input values and defines exactly one new value. Nothing is ever mutated and no two
values share storage, so a pass can reorder or fuse nodes without alias analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from ..codes import CODES, CodedError

Dim = Union[int, "sympy.Expr"]   # a string: sympy is imported on first use (truestar._sympy)
Shape = Tuple[Dim, ...]


# ----------------------------------------------------------------------------- dims


def declared_data(data: torch.Tensor, dtype: torch.dtype, exact_only: bool = False) -> torch.Tensor:
    """The stored data of a constant table of declared ``dtype``: a float tensor with at least one dim
    rounded once to that dtype (an exported artifact stores every tensor in its declared dtype,
    ir/serialize.py, so a float32 program with a float64 table could not be written); a float scalar
    keeps its float64 value (exact, the way scalar constants are typed like Python numbers); other
    data unchanged. ``exact_only``: round only when no entry changes, else keep float64 (autodiff
    tables, whose float64 evaluation must stay exact: 1/3 of an adaptive pool gradient)."""
    if data.dtype.is_floating_point and dtype.is_floating_point:
        if data.dim() == 0:
            return data.to(torch.float64)
        out = data.to(dtype)
        if exact_only and not torch.equal(out.to(torch.float64), data.to(torch.float64)):
            return data.to(torch.float64)
        return out
    return data


def symbol(name: str) -> sympy.Symbol:
    """A named symbolic dim. Symbolic dims are positive integers.

    Args:
        name: the symbol name.
    Example:
        from truestar import ir

        B = ir.symbol("B")
        assert str(B) == "B" and (2 * B).subs(B, 3) == 6
        print(B.is_positive)
    """
    return sympy.Symbol(name, integer=True, positive=True)


def _min_max_pick(e):
    """The argument a Min or Max takes for every value of its symbols, when its arguments differ by
    numbers only (Min(15*T + 10, 15*T + 20) is 15*T + 10); None otherwise. Matched by class name, so
    sympy's Min and Max and torch's own (torch.utils._sympy.functions, which torch.export records for
    aten.istft output lengths and does not fold) are read alike."""
    name = type(e).__name__
    if name not in ("Min", "Max") or not e.args:
        return None
    best = e.args[0]
    for a in e.args[1:]:
        diff = sympy.expand(a - best)
        if not diff.is_number:
            return None
        if (diff < 0) if name == "Min" else (diff > 0):
            best = a
    return best


def _fold_min_max(d):
    if not any(type(x).__name__ in ("Min", "Max") for x in sympy.preorder_traversal(d)):
        return d
    return d.replace(lambda x: _min_max_pick(x) is not None, _min_max_pick)


def norm_dim(d: Any) -> Dim:
    """Canonical form of a dim: a plain int when it is a constant, else an expanded expression."""
    if isinstance(d, bool):
        raise TypeError(f"[TS023] a dim cannot be a bool: {d!r}")
    if isinstance(d, int):
        return d
    if is_a(d, "Basic"):
        d = sympy.expand(_fold_min_max(d))
        if d.is_Integer:
            return int(d)
        return d
    raise TypeError(f"[TS023] a dim must be an int or a sympy expression, got {type(d).__name__}: {d!r}")


def dims_equal(a: Dim, b: Dim) -> bool:
    """True only when the two dims are provably equal for every value of their symbols."""
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if is_a(a, "Basic"):
        a = norm_dim(a)
    if is_a(b, "Basic"):
        b = norm_dim(b)
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if sympy.simplify(sympy.sympify(a) - sympy.sympify(b)) == 0:
        return True
    return _quasi_affine_equal(sympy.sympify(a), sympy.sympify(b))


_EXHAUSTIVE_BUDGET = 20000    # a box of symbol values this small is checked point by point (a proof)


def _lattice_under_assumptions(e):
    """Every Min and Max (sympy's or torch's, matched by name) rebuilt as sympy's, which drops an
    argument its symbols' ASSUMPTIONS rule out. Used only by dims_agree's range proof, after each
    symbol is shifted to its minimum (Max(2*a, a + 3) with a >= 3 is 2*a). The fold of arguments that
    differ by a number is norm_dim's (_fold_min_max)."""
    def lattice(x):
        return type(x).__name__ in ("Min", "Max")
    return e.replace(lattice, lambda x: (sympy.Min if type(x).__name__ == "Min" else sympy.Max)(*x.args))


def _range_of(s, ranges) -> Tuple[int, Optional[int]]:
    lo, hi = (ranges or {}).get(str(s), (1, None))
    lo = 1 if lo is None else int(lo)
    return max(lo, 0), (None if hi is None or hi == sympy.oo or hi == float("inf") else int(hi))


def dims_agree(a: Dim, b: Dim, ranges: Optional[Dict[str, Tuple[int, Optional[int]]]] = None) -> bool:
    """Whether two dims are the same SIZE for every value of their symbols in ``ranges`` (symbol
    name -> (min, max or None); a symbol not named ranges over 1, 2, ...). The importer's check of an
    IR shape rule against the size torch.export recorded uses this, so it compares values, never the
    way torch happens to write an expression (torch 2.14 writes istft's 15*T as
    Min(15*T + 10, 15*T + 20) - 10). Only PROOFS count, in order: the proofs of ``dims_equal``
    (which folds a Min/Max whose arguments differ by a number, norm_dim); the same
    after each symbol is shifted to start at its minimum (so a Min/Max the range settles reduces); and
    every point of a bounded box of at most _EXHAUSTIVE_BUDGET points. With no proof the answer is
    False and the importer raises: a size that agrees on many values but not all (a cap past a
    million) must never be accepted, and a size torch writes in a new unprovable way shows as a named
    import refusal, never a silent wrong size.
    """
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    ea, eb = sympy.sympify(a), sympy.sympify(b)
    if dims_equal(ea, eb):          # folds Min/Max whose arguments differ by a number (norm_dim)
        return True
    syms = sorted((ea - eb).free_symbols, key=str)
    if not syms:
        return sympy.simplify(ea - eb) == 0
    bounds = {s: _range_of(s, ranges) for s in syms}
    shift = {s: bounds[s][0] + sympy.Symbol(f"_o{i}", integer=True, nonnegative=True) for i, s in enumerate(syms)}
    sa, sb = _lattice_under_assumptions(ea.xreplace(shift)), _lattice_under_assumptions(eb.xreplace(shift))
    if sympy.simplify(sa - sb) == 0 or (not sa.has(sympy.Min, sympy.Max) and not sb.has(sympy.Min, sympy.Max)
                                        and _quasi_affine_equal(sa, sb)):
        return True
    import itertools
    d = ea - eb

    def zero_at(point) -> bool:
        v = d.xreplace(dict(zip(syms, point)))
        v = sympy.simplify(v) if not v.is_Number else v
        return v == 0

    size = 1
    for s in syms:
        lo, hi = bounds[s]
        size = size * (hi - lo + 1) if hi is not None and size else 0
    if size and size <= _EXHAUSTIVE_BUDGET:
        return all(zero_at(p) for p in itertools.product(*(range(bounds[s][0], bounds[s][1] + 1) for s in syms)))
    return False


def _quasi_affine_period(e) -> int:
    """For a dim built from integer symbols, sums, products by rational constants, floor, ceiling
    and Mod by a positive integer (the output sizes of strided windows and slices): a period P with
    e(x + P) - e(x) the same for every integer x, in each symbol (the product of every denominator
    and modulus, a multiple of the least one). 0 when the dim has another form."""
    if e.is_Symbol or e.is_Integer:
        return 1
    if e.is_Rational:
        return int(e.q)
    if e.is_Add or e.is_Mul:
        if e.is_Mul and sum(1 for t in e.args if not t.is_Rational) > 1:
            return 0              # a product of two sizes is not quasi affine
        out = 1
        for t in e.args:
            p = _quasi_affine_period(t)
            if not p:
                return 0
            out *= p
        return out
    if isinstance(e, (sympy.floor, sympy.ceiling)):
        return _quasi_affine_period(e.args[0])
    if isinstance(e, sympy.Mod) and e.args[1].is_Integer and int(e.args[1]) > 0:
        p = _quasi_affine_period(e.args[0])
        return p * int(e.args[1]) if p else 0
    return 0


def _quasi_affine_equal(a, b) -> bool:
    """Equality of two quasi affine dims for every integer value of their symbols. Their difference
    is a linear function plus one periodic in each symbol with period P (above), so it vanishes
    everywhere when it vanishes on the grid of 2 P consecutive values per symbol: two points a
    period apart fix each linear coefficient at 0, one period fixes the periodic part. torch.export
    and the IR shape rules write one size in different forms (floor(floor(H/2 - 1/2)/2) + 1 and
    floor(H/4 - 1/4) + 1, ceiling(T/2) and floor(T/2 + 1/2)) that simplify does not match (shapes03)."""
    import itertools
    pa, pb = _quasi_affine_period(sympy.expand(a)), _quasi_affine_period(sympy.expand(b))
    syms = sorted((a - b).free_symbols, key=str)
    if not syms or not pa or not pb:
        return False
    from math import lcm
    period = lcm(pa, pb)
    if (2 * period) ** len(syms) > 4096:
        return False
    d = a - b
    for point in itertools.product(range(1, 2 * period + 1), repeat=len(syms)):
        if d.subs(dict(zip(syms, point))) != 0:
            return False
    return True


def is_const(d: Dim) -> bool:
    """True when the dim is a plain int (not symbolic).

    Args:
        d: the dim.
    """
    return isinstance(d, int)


def eval_dim(d: Dim, bindings: Dict[sympy.Symbol, int]) -> int:
    """Value of a dim once every symbol has a concrete value."""
    if isinstance(d, int):
        return d
    v = sympy.sympify(d).subs(bindings)
    if not v.is_Integer:
        raise ValueError(f"[TS023] dim {d} does not evaluate to an integer with {bindings} (got {v})")
    return int(v)


def dim_str(d: Dim) -> str:
    """The dim as text.

    Args:
        d: the dim.
    """
    return str(d)


# ----------------------------------------------------------------------------- types

_DTYPE_NAMES = {
    torch.float64: "f64", torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16",
    torch.int64: "i64", torch.int32: "i32", torch.int16: "i16", torch.int8: "i8",
    torch.uint8: "u8", torch.bool: "bool",
}


@dataclass(frozen=True)
class TensorType:
    """The type of an IR value: a torch ``dtype`` and a ``shape`` whose dims are ints or sympy
    expressions over the program's symbols. Prints as ``f32[B, 128]``.

    Args:
        dtype: the element type.
        shape: the dims, each an int or a sympy expression.
    Example:
        import torch
        from truestar import ir

        t = ir.TensorType(torch.float32, (ir.symbol("B"), 128))
        assert t.rank == 2 and str(t) == "f32[B, 128]"
        print(t)
    """

    dtype: torch.dtype
    shape: Shape

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(norm_dim(d) for d in self.shape))

    @property
    def rank(self) -> int:
        """The number of dims in ``shape``."""
        return len(self.shape)

    def same_as(self, other: "TensorType") -> bool:
        """Same dtype, rank and sizes, each size compared as written (``dims_equal``).

        Args:
            other: the type to compare with.
        """
        return (self.dtype == other.dtype and self.rank == other.rank
                and all(dims_equal(a, b) for a, b in zip(self.shape, other.shape)))

    def agrees_with(self, other: "TensorType", ranges=None) -> bool:
        """Same dtype, rank and sizes, each size compared by value over the symbols' ``ranges``
        (``dims_agree``), not by how the expression is written.

        Args:
            other: the type to compare with.
            ranges: each symbol's (min, max); None uses only what the symbols declare.
        """
        return (self.dtype == other.dtype and self.rank == other.rank
                and all(dims_agree(a, b, ranges) for a, b in zip(self.shape, other.shape)))

    def __str__(self) -> str:
        name = _DTYPE_NAMES.get(self.dtype, str(self.dtype).replace("torch.", ""))
        return f"{name}[{', '.join(dim_str(d) for d in self.shape)}]"


@dataclass(eq=False)
class Value:
    """An SSA value.

    Args:
        name: the value name, unique in its program.
        type: its ``TensorType``.
        kind: "input", "param" (weights and constants) or "op".
    """

    name: str
    type: TensorType
    kind: str = "op"

    def __repr__(self) -> str:
        sigil = "@" if self.kind == "param" else "%"
        return f"{sigil}{self.name}: {self.type}"

    @property
    def ref(self) -> str:
        """The name as the program text writes it: ``@name`` for a param, ``%name`` otherwise."""
        return ("@" if self.kind == "param" else "%") + self.name


@dataclass(eq=False)
class Node:
    """One pure op.

    Args:
        op: the op name.
        inputs: the operand values; None for an absent optional operand (for example no bias).
        attrs: the op's attributes.
        output: the value it defines.
        source: where it came from: ATen target, node name or user source line.
        extra_outputs: the further values a control flow op (``cond``, ``loop``) defines.
    """

    op: str
    inputs: Tuple[Optional[Value], ...]
    attrs: Dict[str, Any]
    output: Value
    source: str = ""  # where it came from: ATen target, node name, user source line
    extra_outputs: Tuple[Value, ...] = ()  # control flow ops (cond, loop) define more than one value

    @property
    def outputs(self) -> Tuple[Value, ...]:
        """Every value this node defines: ``output`` first, then ``extra_outputs``."""
        return (self.output,) + tuple(self.extra_outputs)


# ----------------------------------------------------------------------------- errors


class IRError(CodedError, Exception):
    """The base of Truestar's compile time and run time errors. When the message names a TS code (or
    the error has a ``code`` attribute), the printed error ends with that code's fix (docs/ERRORS.md).

    Args:
        The arguments are those of ``Exception``: the message.
        code: the TS code of this refusal, keyword only, default None (then the class's ``code``, if any).
    Example:
        import torch
        from truestar import ir

        b = ir.Builder("sq")
        x = b.input("x", torch.float64, (3,))
        prog = b.build([b.op("mul", x, x)])
        try:
            ir.grad(prog, ["z"])
        except ir.IRError as e:
            assert "not an input or param" in str(e)
        else:
            raise AssertionError("an unknown name must be refused")
        print("ok")
    """

    def __init__(self, *args, code: Optional[str] = None):
        super().__init__(*args)
        if code:
            self.code = code


class ShapeError(IRError):
    """A shape or dtype mismatch found before anything runs. Names the op and every operand type.

    Args:
        op: the op that does not fit.
        reason: what does not fit.
        operands: (label, type) of each operand, printed one per line.
        source: where the op came from, printed after ``at:``.
    Attributes:
        code: TS2172, or the TS code the reason names (a shape rule with a code of its own).
    Example:
        import torch
        from truestar import ir

        b = ir.Builder("bad")
        x = b.input("x", torch.float32, (3,))
        y = b.input("y", torch.float32, (4,))
        try:
            b.op("add", x, y)
        except ir.ShapeError as e:
            print("refused:", str(e).splitlines()[0])
        else:
            raise AssertionError("adding [3] and [4] must be refused")
    """

    code = "TS2172"

    def __init__(self, op: str, reason: str, operands: Sequence[Tuple[str, Any]] = (), source: str = ""):
        self.op = op
        self.reason = reason
        self.operands = list(operands)
        self.source = source
        super().__init__(self._message())
        named = re.search(r"\bTS\d{3,4}\b", reason)
        if named and named.group(0) in CODES and type(self).code == ShapeError.code:
            self.code = named.group(0)

    def _message(self) -> str:
        lines = [f"shape error in {self.op}: {self.reason}"]
        for label, t in self.operands:
            lines.append(f"  {label}: {t}")
        if self.source:
            lines.append(f"  at: {self.source}")
        return "\n".join(lines)

    def with_source(self, source: str) -> "ShapeError":
        """A copy of this error that also names where the op came from.

        Args:
            source: the location to print after ``at:`` (an ATen target, node name or source line).
        """
        return ShapeError(self.op, self.reason, self.operands, source)


class UnsupportedOpError(IRError):
    """An op (or an op setting) the IR cannot represent. Raised, never skipped.

    Args:
        The arguments are those of ``Exception``: the message.
    """


# ----------------------------------------------------------------------------- program


@dataclass
class Program:
    """A pure SSA program: ``inputs`` and ``params`` (with their data in ``param_data``), the
    ``nodes`` in order and the ``outputs``. ``symbols`` holds each symbolic dim's (min, max);
    training programs also carry ``state``, ``state_init`` and a random ``key`` input
    (docs/RANDOM.md). ``verify()`` re checks SSA form and every shape rule.

    Args:
        name: the program name.
        inputs: the input values, in call order.
        params: the param values.
        param_data: each param's tensor, keyed by param name.
        nodes: the nodes in order.
        outputs: the returned values, in order.
        symbols: each symbolic dim's (min, max); max None is unbounded.
        state: the training state entries (name, input index, output index).
        state_init: each state entry's starting tensor, keyed by name.
        key: the name of the random key input, or None.
    """

    name: str
    inputs: List[Value]
    params: List[Value]
    param_data: Dict[str, torch.Tensor]
    nodes: List[Node]
    outputs: List[Value]
    symbols: Dict[str, Tuple[int, Optional[int]]] = field(default_factory=dict)  # name: (min, max)
    # Training programs (docs/RANDOM.md): state carried from one call to the next, as
    # (name, input index, output index), with starting values; and the name of the int64 key input
    # that every random op reads, when the program has one.
    state: List[Tuple[str, int, int]] = field(default_factory=list)
    state_init: Dict[str, torch.Tensor] = field(default_factory=dict)
    key: Optional[str] = None

    def verify(self) -> None:
        """Re check SSA form and every shape rule. Raises IRError or ShapeError."""
        from .shapes import infer_outputs

        defined = {id(v) for v in self.inputs} | {id(v) for v in self.params}
        names = set()
        for v in self.inputs + self.params:
            if v.name in names:
                raise IRError(f"value name defined twice: {v.name}", code="TS2215")
            names.add(v.name)
        for v in self.params:
            data = self.param_data.get(v.name)
            if data is None:
                raise IRError(f"param @{v.name} has no data", code="TS2215")
            if tuple(data.shape) != tuple(v.type.shape):
                raise ShapeError("param", "stored data does not match the declared type",
                                 [(f"@{v.name}", v.type), ("data", tuple(data.shape))])
        for node in self.nodes:
            for x in node.inputs:
                if x is not None and id(x) not in defined:
                    raise IRError(f"{node.op} uses {x.ref} before it is defined", code="TS2215")
            ts = infer_outputs(node.op, [None if x is None else x.type for x in node.inputs], node.attrs)
            if len(ts) != len(node.outputs):
                raise IRError(f"{node.op} defines {len(node.outputs)} values but its rule gives {len(ts)}",
                              code="TS2215")
            for out, t in zip(node.outputs, ts):
                if not t.same_as(out.type):
                    raise ShapeError(node.op, "stored output type does not match the shape rule",
                                     [("stored", out.type), ("rule", t)], node.source)
                if id(out) in defined or out.name in names:
                    raise IRError(f"value defined twice: {out.ref}", code="TS2215")
                defined.add(id(out))
                names.add(out.name)
        for v in self.outputs:
            if id(v) not in defined:
                raise IRError(f"output {v.ref} is never defined", code="TS2215")

    def to_text(self, show_params: bool = True, _region: str = "") -> str:
        """The program as text: its signature, symbols, params, one line per node and the return.

        Args:
            show_params: list each param with its type (the param count is printed either way).
            _region: internal, the attribute name when printing a control flow sub program.
        """
        ins = ", ".join(f"%{v.name}: {v.type}" for v in self.inputs)
        outs = ", ".join(str(v.type) for v in self.outputs)
        if _region:
            lines = [f"{_region}({ins}) -> ({outs}) {{"]
            if show_params:
                for p in self.params:
                    lines.append(f"    @{p.name}: {p.type}")
        else:
            lines = [f"program {self.name}({ins}) -> ({outs})"]
            for s, (lo, hi) in self.symbols.items():
                lines.append(f"  symbol {s} in [{lo}, {'inf' if hi is None else hi}]")
            n_values = sum(int(self.param_data[p.name].numel()) for p in self.params)
            lines.append(f"  params: {len(self.params)} tensors, {n_values} values")
            if show_params:
                for p in self.params:
                    lines.append(f"    @{p.name}: {p.type}")
        for node in self.nodes:
            args = ", ".join("_" if x is None else x.ref for x in node.inputs)
            attrs = "".join(f" {k}={_fmt_attr(v)}" for k, v in node.attrs.items() if not isinstance(v, Program))
            outs_ = ", ".join(f"%{o.name}" for o in node.outputs)
            types = ", ".join(str(o.type) for o in node.outputs)
            lines.append(f"  {outs_} = {node.op}({args}){attrs} : {types}")
            for k, v in node.attrs.items():
                if isinstance(v, Program):
                    lines.extend("    " + ln for ln in v.to_text(show_params, _region=k).splitlines())
        lines.append(("  yield " if _region else "  return ") + ", ".join(v.ref for v in self.outputs))
        if _region:
            lines.append("}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def op_counts(self) -> Dict[str, int]:
        """How many nodes use each op name, in this program only (sub programs are not counted)."""
        counts: Dict[str, int] = {}
        for n in self.nodes:
            counts[n.op] = counts.get(n.op, 0) + 1
        return counts

    def regions(self) -> List["Program"]:
        """Sub programs held by control flow nodes (cond branches, loop bodies), direct children only."""
        return [v for n in self.nodes for v in n.attrs.values() if isinstance(v, Program)]


def _fmt_attr(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt_attr(x) for x in v) + "]"
    if isinstance(v, torch.dtype):
        return _DTYPE_NAMES.get(v, str(v))
    return str(v)


# ----------------------------------------------------------------------------- builder


class Builder:
    """Builds a program op by op. Every op is shape checked the moment it is added.

    Args:
        name: the name of the program it builds.

    >>> b = Builder("mlp")
    >>> x = b.input("x", torch.float32, ("B", 16))
    >>> w = b.param("w", torch.randn(8, 16))
    >>> y = b.op("linear", x, w, None)
    >>> prog = b.build([y])
    Example:
        import torch
        from truestar import ir

        b = ir.Builder("affine")
        x = b.input("x", torch.float32, ("B", 4))
        w = b.param("w", torch.ones(2, 4))
        prog = b.build([b.op("linear", x, w, None)])
        (y,) = ir.run(prog, torch.ones(3, 4))
        assert torch.equal(y, torch.full((3, 2), 4.0, dtype=torch.float64))
        print(prog)
    """

    def __init__(self, name: str = "program"):
        self.name = name
        self.inputs: List[Value] = []
        self.params: List[Value] = []
        self.param_data: Dict[str, torch.Tensor] = {}
        self.nodes: List[Node] = []
        self.symbols: Dict[str, Tuple[int, Optional[int]]] = {}
        self._names: set = set()
        self._counter = 0

    def _fresh(self, base: str) -> str:
        name = base
        while name in self._names:
            self._counter += 1
            name = f"{base}_{self._counter}"
        self._names.add(name)
        return name

    def symbol(self, name: str, lo: int = 1, hi: Optional[int] = None) -> sympy.Symbol:
        """Declare a symbolic dim and return it. A name declared before keeps its first range.

        Args:
            name: the symbol name.
            lo: the smallest value the dim takes.
            hi: the largest value, or None for no upper bound.
        """
        self.symbols.setdefault(name, (lo, hi))
        return symbol(name)

    def input(self, name: str, dtype: torch.dtype, shape: Sequence[Union[int, str, sympy.Expr]]) -> Value:
        """Add a program input and return its value.

        Args:
            name: the input name (made unique if taken).
            dtype: the input dtype.
            shape: the dims; a string declares a symbol of that name with range [1, inf).
        """
        dims = [self.symbol(d) if isinstance(d, str) else d for d in shape]
        v = Value(self._fresh(name), TensorType(dtype, tuple(dims)), "input")
        self.inputs.append(v)
        return v

    def param(self, name: str, data: torch.Tensor) -> Value:
        """Add a param (a weight or constant) holding ``data`` and return its value.

        Args:
            name: the param name (made unique if taken).
            data: the tensor; stored detached, its dtype and shape give the type.
        """
        data = data.detach()
        v = Value(self._fresh(name), TensorType(data.dtype, tuple(data.shape)), "param")
        self.params.append(v)
        self.param_data[v.name] = data
        return v

    def op(self, op: str, *inputs: Optional[Value], name: Optional[str] = None,
           source: str = "", **attrs: Any) -> Value:
        """Add one op, shape check it now and return its output value.

        Raises ``ShapeError`` (with ``source`` attached) when the operand types do not fit the op.

        Args:
            op: the op name.
            *inputs: the operands; None for an absent optional operand.
            name: the output name (defaults to the op name, made unique).
            source: where the op came from, kept on the node and in errors.
            **attrs: the op's attributes.
        """
        from .shapes import infer

        try:
            t = infer(op, [None if x is None else x.type for x in inputs], attrs)
        except ShapeError as e:
            raise e.with_source(source) if source else e
        out = Value(self._fresh(name or op), t, "op")
        self.nodes.append(Node(op, tuple(inputs), dict(attrs), out, source))
        return out

    def op_multi(self, op: str, *inputs: Optional[Value], names: Optional[Sequence[str]] = None,
                 source: str = "", **attrs: Any) -> Tuple[Value, ...]:
        """Add an op that defines several values (``cond``, ``loop``). Returns them in order.

        Args:
            op: the op name.
            *inputs: the operands; None for an absent optional operand.
            names: a name per output (missing or empty names default to the op name).
            source: where the op came from, kept on the node and in errors.
            **attrs: the op's attributes.
        """
        from .shapes import infer_outputs

        try:
            ts = infer_outputs(op, [None if x is None else x.type for x in inputs], attrs)
        except ShapeError as e:
            raise e.with_source(source) if source else e
        names = list(names or [])
        outs = tuple(Value(self._fresh(names[i] if i < len(names) and names[i] else op), t, "op")
                     for i, t in enumerate(ts))
        self.nodes.append(Node(op, tuple(inputs), dict(attrs), outs[0], source, outs[1:]))
        return outs

    def build(self, outputs: Sequence[Value]) -> Program:
        """Finish the program with these outputs and verify it (``Program.verify``).

        Args:
            outputs: the values the program returns, in order.
        """
        prog = Program(self.name, list(self.inputs), list(self.params), dict(self.param_data),
                       list(self.nodes), list(outputs), dict(self.symbols))
        prog.verify()
        return prog
