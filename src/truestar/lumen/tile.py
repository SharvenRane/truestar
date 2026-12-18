"""Lumen tile IR: a typed SSA program for one loop shape, with every rounding point explicit.

A `Program` is what the three Lumen semantics are derived from:

* spec semantics (spec.py): the program evaluated on the CPU with every declared rounding, tree
  and MMA model applied exactly;
* real semantics (spec.reference): the same program with every rounding removed, in float64;
* device code (ptx.py): PTX text whose reduction trees the validator (validate.py) checks
  against the trees declared here.

Values are SSA nodes, hash consed (equal subexpressions share one node). Each node has a type
(f32, i32, pred) and a space: 'scalar' (the same for the whole launch), 'row' (one value per
output row) or 'elem' (one value per element of the row). Every float operation names its
rounding: add/sub/mul/fma/div_rn/sqrt_rn are IEEE round to nearest even, and the native
approximations (ex2_approx, rsqrt_approx, sqrt_approx, div_full) are named as such (spec.py has
no bit model for them, they are `native`).

Lowering (`lower_tile`) mirrors the expression structure Truestar's Triton backend generates for
the same kernel (triton_backend.gen_tile), so that the same rounding points exist: masked lanes
read 0, a reduction operand is where(lane mask, body + 0.0, neutral), an output that does not
span the block is val + 0.0. The fusion of a multiply into a following add (FMA contraction) is
an explicit pass (`contract`) with a fixed rule, not something a downstream compiler decides:
an add or sub with a multiply operand becomes an fma; when both operands are multiplies the
first is fused unless it has more uses than the second (the rule LLVM applied to Triton's code
with fusion on). Truestar's Triton launches pin fusion off (enable_fp_fusion=False), so
``for_mode`` applies no contraction by default and Lumen's bits match those launches. Every
emitted PTX add, sub and mul carries .rn, so ptxas cannot contract anything else.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..kernel import ir
from ..kernel.ir import Axis, Binary, Const, Dim, Expr, Index, Load, Reduce, Unary, Where
from . import trees as T
from .errors import Unsupported

LOG2E = 1.4426950408889634

FLOAT_OPS = {"add", "sub", "mul", "fma", "div_full", "div_rn", "max", "min", "abs", "neg",
             "ex2_approx", "rsqrt_approx", "sqrt_approx", "sqrt_rn"}
NATIVE_OPS = {"div_full", "ex2_approx", "rsqrt_approx", "sqrt_approx", "rcp_approx"}


def f32(v: float) -> float:
    """Python float rounded to the nearest float32 (ties to even)."""
    if math.isnan(v) or math.isinf(v):
        return v
    return struct.unpack("<f", struct.pack("<f", v))[0] if abs(v) < 3.4028235677973366e38 else \
        math.copysign(math.inf, v)


@dataclass
class Node:
    """One node of a tile program: op, argument node ids, attributes, type (f32, i32, pred) and the
    space it varies over (scalar, row, elem).
    """
    op: str
    args: Tuple[int, ...]
    attr: Tuple
    ty: str          # f32 | i32 | pred
    space: str       # scalar | row | elem


@dataclass
class LoadInfo:
    """A load of a tile program: the buffer, its dtype and how each of its dims is indexed."""
    buffer: str      # canonical buffer name
    dtype: str       # kernel IR dtype of the buffer
    index: Tuple     # per buffer dim: ('row', k) | ('lane',) | ('const', c)


@dataclass
class ReduceInfo:
    """A reduction of a tile program: sum, max or min of a masked operand node, its neutral value and
    the summation tree the schedule sets.
    """
    op: str          # sum | max | min
    operand: int     # node: where(lmask, body + 0.0, neutral), space elem
    neutral: float
    tree: Optional[T.Kind] = None   # set by the schedule (ptx.TileSchedule.tree)


@dataclass
class OutputInfo:
    """An output of a tile program: the buffer, its dtype, the value node, whether it varies along the
    lanes, and how each of its dims is indexed.
    """
    name: str        # canonical output name
    dtype: str
    value: int       # node
    lane: bool       # output varies along the lane axis
    index: Tuple = ()   # per output dim: ('row', k) | ('lane',)


@dataclass
class Program:
    """A tile kernel as a node graph with explicit rounding points, read by the PTX generator and the spec emulator.

    Nodes are deduplicated: ``node`` returns the id of an equal node when one exists.

    Args:
        kind: ``"pointwise"`` or ``"rowreduce"``.
        name: the kernel name.
        rows: sizes of the row axes, row major.
        lane: size of the lane axis; None means one value per row.
        rsize: extent of every reduction.
        inputs: ``(name, shape, dtype)`` per input buffer.
        symbols: size symbols passed to the kernel as integers.
        nodes: the node list; a node id is its index.
        reduces: reduce node ids, in dependency order.
        outputs: one ``OutputInfo`` per output.
        loads: ``{load node id: LoadInfo}``.
        red: ``{reduce node id: ReduceInfo}``.
    """

    kind: str                         # pointwise | rowreduce
    name: str
    rows: Tuple[ir.Size, ...]         # sizes of the row axes, row major
    lane: Optional[ir.Size]           # size of the lane axis (None: one value per row)
    rsize: Optional[ir.Size]          # extent of every reduction
    inputs: List[Tuple[str, Tuple, str]] = field(default_factory=list)   # (name, shape, dtype)
    symbols: List[str] = field(default_factory=list)
    nodes: List[Node] = field(default_factory=list)
    reduces: List[int] = field(default_factory=list)   # reduce nodes, dependency order
    outputs: List[OutputInfo] = field(default_factory=list)
    loads: Dict[int, LoadInfo] = field(default_factory=dict)
    red: Dict[int, ReduceInfo] = field(default_factory=dict)
    _cse: Dict = field(default_factory=dict, repr=False)

    # ---- construction
    def node(self, op: str, args: Sequence[int], attr: Tuple = (), ty: str = "f32",
             space: Optional[str] = None) -> int:
        """Add a node (or find the equal one) and return its id.

        Args:
            op: the operation name.
            args: ids of the operand nodes.
            attr: constant attributes of the op.
            ty: result type, ``"f32"``, ``"i32"`` or ``"pred"``.
            space: ``"scalar"``, ``"row"`` or ``"elem"``; None is the widest space of the operands.
        """
        args = tuple(args)
        if space is None:
            order = {"scalar": 0, "row": 1, "elem": 2}
            space = max((self.nodes[a].space for a in args), key=order.get, default="scalar")
        key = (op, args, attr, ty, space)
        hit = self._cse.get(key)
        if hit is not None:
            return hit
        self.nodes.append(Node(op, args, attr, ty, space))
        nid = len(self.nodes) - 1
        self._cse[key] = nid
        return nid

    def const(self, v, ty: str = "f32") -> int:
        """Add a scalar constant node and return its id; float constants are rounded to float32
        and keyed by their bits, so -0.0 and +0.0 stay apart.

        Args:
            v: the value.
            ty: ``"f32"``, ``"pred"`` or ``"i32"``.
        """
        if ty == "f32":
            v = f32(float(v))
            # keep -0.0 and +0.0 apart in the CSE key
            return self.node("const", (), (struct.pack("<f", v),), "f32", "scalar")
        if ty == "pred":
            return self.node("const", (), (bool(v),), "pred", "scalar")
        return self.node("const", (), (int(v),), "i32", "scalar")

    def const_value(self, nid: int):
        """The value of a const node (a Python float for f32), or None when the node is not a constant.

        Args:
            nid: the node id.
        """
        n = self.nodes[nid]
        if n.op != "const":
            return None
        if n.ty == "f32":
            return struct.unpack("<f", n.attr[0])[0]
        return n.attr[0]

    def uses(self) -> List[int]:
        """Use count per node id: operands of nodes, reduction operands and output values."""
        u = [0] * len(self.nodes)
        for n in self.nodes:
            for a in n.args:
                u[a] += 1
        for r in self.red.values():
            u[r.operand] += 1
        for o in self.outputs:
            u[o.value] += 1
        return u

    def native_ops(self) -> List[str]:
        """Sorted names of the ops in the program that run as native approximations (``NATIVE_OPS``)."""
        return sorted({n.op for n in self.nodes if n.op in NATIVE_OPS})

    def describe(self) -> str:
        """The numerics record: every reduction with its declared tree, and the native ops."""
        parts = [f"{self.kind} {self.name}"]
        for k, rid in enumerate(self.reduces):
            r = self.red[rid]
            parts.append(f"  reduce{k}: {r.op} tree={r.tree}")
        nat = self.native_ops()
        parts.append(f"  native ops: {', '.join(nat) if nat else 'none (fully declared)'}")
        return "\n".join(parts)


# ============================================================ lowering from the kernel IR


_UNSUPPORTED_UNARY = {"log", "tanh", "erf", "cos", "sin", "expm1", "rnd_bfloat16", "rnd_float16",
                      "rnd_float8_e4m3fn"}


class _Lower:
    def __init__(self, prog: Program, plan):
        self.P = prog
        self.plan = plan
        self.memo: Dict[Tuple[Expr, bool], int] = {}

    def to_f32(self, v: int) -> int:
        n = self.P.nodes[v]
        if n.ty == "f32":
            return v
        if n.ty == "i32":
            return self.P.node("cvt_f32_s32", (v,), (), "f32")
        raise Unsupported("TS1600", "a boolean used as a number")

    def index(self, a: Axis, lane_axes) -> int:
        if a in lane_axes:
            return self.P.node("lane", (), (), "i32", "elem")
        if a in self.plan.rows:
            return self.P.node("rowidx", (), (self.plan.rows.index(a),), "i32", "row")
        raise Unsupported("TS1600", f"axis {a.name} is neither a row nor the lane axis")

    def size(self, s) -> int:
        if isinstance(s, int):
            return self.P.const(s, "i32")
        return self.P.node("sym", (), (s.name,), "i32", "scalar")

    def ex(self, e: Expr, lane_axes: frozenset) -> int:
        key = (e, lane_axes)
        if key in self.memo:
            return self.memo[key]
        v = self._ex(e, lane_axes)
        self.memo[key] = v
        return v

    def _ex(self, e: Expr, lane_axes) -> int:
        P = self.P
        if isinstance(e, Reduce):
            return self.reduce_value(e)
        if isinstance(e, Const):
            if isinstance(e.value, bool):
                return P.const(e.value, "pred")
            return P.const(e.value)
        if isinstance(e, Dim):
            return self.size(e.size)
        if isinstance(e, Index):
            return self.index(e.axis, lane_axes)
        if isinstance(e, Load):
            if e.is_strided:
                raise Unsupported("TS1600", "strided loads (conv and window shapes) stay on Triton")
            idx = []
            for d, a in enumerate(e.index):
                if isinstance(a, Axis):
                    if a in lane_axes:
                        idx.append(("lane",))
                    elif a in self.plan.rows:
                        idx.append(("row", self.plan.rows.index(a)))
                    else:
                        raise Unsupported("TS1600", f"load index axis {a.name} not bound")
                else:
                    idx.append(("const", int(a)))
            space = "elem" if any(i[0] == "lane" for i in idx) else (
                "row" if any(i[0] == "row" for i in idx) else "scalar")
            if e.buffer.dtype not in ("float32", "float16", "bfloat16"):
                raise Unsupported("TS1600", f"buffer dtype {e.buffer.dtype} (float64 islands stay on Triton)")
            v = P.node("load", (), (e.buffer.name, tuple(idx)), "f32", space)
            P.loads[v] = LoadInfo(e.buffer.name, e.buffer.dtype, tuple(idx))
            return v
        if isinstance(e, Unary):
            x = self.ex(e.x, lane_axes)
            op = e.op
            if op in _UNSUPPORTED_UNARY:
                raise Unsupported("TS1601", f"{op} is a libdevice function in the Triton backend; "
                                            f"Lumen has no bitwise equal lowering for it yet")
            if op == "not":
                return P.node("not", (x,), (), "pred")
            x = self.to_f32(x)
            if op == "round32":                # a float32 register value has its stored bits
                return x
            if op == "neg":                    # Triton's unary minus is 0 - x
                return P.node("sub", (P.const(0.0), x))
            if op == "abs":
                return P.node("abs", (x,))
            if op == "exp":                    # Triton's _ts_exp (CODEGEN 22, triton_backend.EXP_SOURCE)
                return self.exp_two_part(x)
            if op == "sqrt":                   # float32 compute: tl.math.sqrt_rn (OP-06)
                return P.node("sqrt_rn", (x,))
            if op == "rsqrt":
                return P.node("rsqrt_approx", (x,))
            if op == "sigmoid":                # 1 / (1 + exp(0 - x))
                t = P.node("ex2_approx", (P.node("mul", (P.node("sub", (P.const(0.0), x)), P.const(LOG2E))),))
                return P.node("div_full", (P.const(1.0), P.node("add", (t, P.const(1.0)))))
            raise Unsupported("TS1601", f"unary {op}")
        if isinstance(e, Binary):
            a, b = self.ex(e.a, lane_axes), self.ex(e.b, lane_axes)
            op = e.op
            ta, tb = P.nodes[a].ty, P.nodes[b].ty
            if op in ("and", "or"):
                return P.node(op, (a, b), (), "pred")
            if op in ("lt", "le", "gt", "ge", "eq", "ne"):
                if ta == "i32" and tb == "i32":
                    return P.node("cmp", (a, b), (op, "s32"), "pred")
                return P.node("cmp", (self.to_f32(a), self.to_f32(b)), (op, "f32"), "pred")
            if ta == "i32" and tb == "i32" and op in ("add", "sub", "mul"):
                return P.node(op + "_i", (a, b), (), "i32")
            a, b = self.to_f32(a), self.to_f32(b)
            if op == "div":
                c = P.const_value(b)
                if c is not None and c != 0 and math.isfinite(c) and math.frexp(c)[0] in (0.5, -0.5) \
                        and abs(math.frexp(c)[1]) < 120:
                    return self.mul(a, P.const(1.0 / c))   # exact reciprocal: a multiply
                # float32 compute: tl.math.div_rn (OP-06); a power of two divisor above gives the
                # same correctly rounded quotient as a multiply by its reciprocal
                return P.node("div_rn", (a, b))
            if op == "mul":
                return self.mul(a, b)
            if op == "add":
                return P.node("add", (a, b))
            if op == "sub":
                return P.node("sub", (a, b))
            if op == "maximum":
                return P.node("max", (a, b))
            if op == "minimum":
                return P.node("min", (a, b))
            raise Unsupported("TS1601", f"binary {op}")
        if isinstance(e, Where):
            c = self.ex(e.cond, lane_axes)
            a, b = self.ex(e.a, lane_axes), self.ex(e.b, lane_axes)
            if P.nodes[a].ty != P.nodes[b].ty:
                a, b = self.to_f32(a), self.to_f32(b)
            return P.node("select", (c, a, b), (), P.nodes[a].ty)
        raise Unsupported("TS1600", f"cannot lower {type(e).__name__}")

    def exp_two_part(self, x: int) -> int:
        """exp(x) as the Triton backend computes a float32 kernel expression's exp since CODEGEN 22
        (triton_backend.EXP_SOURCE): p = x * L_HI; r = fma(x, L_HI, 0 - p) (the product's
        exact rounding error); q = p + fma(x, L_LO, r); ex2.approx of q, or of p where q is NaN (x infinite
        or NaN). L_HI + L_LO is log2 e in two float32 parts. Every kernel whose math is float32 takes it,
        float16 and bfloat16 inputs included (their math is float32 too); sigmoid keeps tl.sigmoid's plain
        product below, as Triton does. Lumen launches round every op to nearest with no contraction, as
        Truestar's Triton launches do (fpstrict), so the bits are Triton's."""
        from ..kernel.triton_backend import LOG2E_HI, LOG2E_LO
        P = self.P
        hi, lo = P.const(LOG2E_HI), P.const(LOG2E_LO)
        p = P.node("mul", (x, hi))
        r = P.node("fma", (x, hi, P.node("sub", (P.const(0.0), p))), (False, False))
        q = P.node("add", (p, P.node("fma", (x, lo, r), (False, False))))
        ok = P.node("cmp", (q, q), ("eq", "f32"), "pred")
        return P.node("ex2_approx", (P.node("select", (ok, q, p)),))

    def mul(self, a: int, b: int) -> int:
        """x * 1.0 is x and x * 2.0 is x + x (exact identities the Triton path also applies)."""
        P = self.P
        for x, y in ((a, b), (b, a)):
            c = P.const_value(y)
            if c == 1.0:
                return x
            if c == 2.0:
                return P.node("add", (x, x))
        return P.node("mul", (a, b))

    def reduce_value(self, r: Reduce) -> int:
        key = (r, "reduce")
        if key in self.memo:
            return self.memo[key]
        v = self._reduce_value(r)
        self.memo[key] = v
        return v

    def _reduce_value(self, r: Reduce) -> int:
        P = self.P
        if r.op not in ("sum", "max", "min"):
            raise Unsupported("TS1600", f"reduction {r.op} (order free sums stay on Triton in E1)")
        body = self.to_f32(self.ex(r.body, frozenset({r.axis})))
        neutral = {"sum": 0.0, "max": -math.inf, "min": math.inf}[r.op]
        lmask = P.node("lmask", (), (), "pred", "elem")
        operand = P.node("select", (lmask, P.node("add", (body, P.const(0.0))), P.const(neutral)))
        v = P.node("reduce", (operand,), (r.op, len(P.reduces)), "f32", "row")
        if v not in P.red:
            P.red[v] = ReduceInfo(r.op, operand, neutral)
            P.reduces.append(v)
        return v


def lower_tile(k: ir.Kernel, plan) -> Program:
    """Program for a kernel the Triton scheduler maps to the tile loop shape.

    Args:
        k: the canonicalized kernel IR kernel.
        plan: the Triton scheduler's plan of ``k``; its ``kind`` must be ``"tile"``.

    Raises:
        Unsupported: TS1600 for another loop shape, float64 outputs, per row outputs of a row
            reduction, an unrolled short reduction, and other forms the lowering does not cover.
    """
    if plan.kind != "tile":
        raise Unsupported("TS1600", f"loop shape {plan.kind} has no Lumen tile lowering")
    if any(o.dtype == "float64" for o in k.outputs):
        raise Unsupported("TS1600", "float64 outputs (float64 islands) stay on Triton")
    from ..kernel import triton_backend as _tb
    if getattr(plan, "row_outputs", None):
        raise Unsupported("TS1600", "a row reduction kernel with outputs per row stays on Triton")
    if _tb.unrolled(plan):
        raise Unsupported("TS1600", "a short reduction written out term by term (triton_backend.unrolled) "
                                    "stays on Triton")
    P = Program("rowreduce" if plan.reduces else "pointwise", k.name,
                tuple(a.size for a in plan.rows), plan.lane.size if plan.lane is not None else None,
                plan.rsize)
    P.inputs = [(b.name, tuple(b.shape), b.dtype) for b in sorted(k.inputs, key=lambda b: b.name)]
    P.symbols = [s.name for s in sorted(k.symbols(), key=lambda s: s.name)]
    L = _Lower(P, plan)
    for r in plan.reduces:
        L.reduce_value(r)
    lane_axes = frozenset({plan.lane}) if plan.lane is not None else frozenset()
    for o in k.outputs:
        if o.dtype not in ("float32", "float16", "bfloat16"):
            raise Unsupported("TS1600", f"output dtype {o.dtype}")
        v = L.to_f32(L.ex(o.expr, lane_axes))
        full = (plan.lane is None or plan.lane in ir.free_axes(o.expr)) and \
            any(a in ir.free_axes(o.expr) for a in plan.rows)
        if not full:          # Triton broadcasts with val + zeros(block): one more add of 0.0
            v = P.node("add", (v, P.const(0.0)), space="elem" if plan.lane is not None else "row")
        index = tuple(("lane",) if a == plan.lane else ("row", plan.rows.index(a)) for a in o.axes)
        P.outputs.append(OutputInfo(o.name, o.dtype, v, plan.lane is not None, index))
    return P


def for_mode(P: Program, looped: bool, arch: str = "sm_120", fusion: Optional[bool] = None) -> Program:
    """A copy of P for one loop structure, contracted the way the Triton backend's launches are.

    ``fusion`` defaults to the Triton backend's pin (triton_backend.FP_FUSION): every Truestar
    Triton launch passes enable_fp_fusion=False, so no multiply or division is fused into
    an add and the copy is not contracted. With fusion on (the Triton default before the pin) the
    contraction is the explicit pass below: in a looped row kernel a row value is computed once
    per row, outside the loops over the row's blocks, so a multiply (or division) of row values
    is fused only into an add of row values, never into an element add inside a loop (the
    contraction the Triton path got after loop invariant code motion: LLVM and ptxas fuse within
    one basic block). Single pass and pointwise kernels are one block."""
    import copy
    if fusion is None:
        from ..kernel import triton_backend as _tb
        fusion = bool(_tb.FP_FUSION)
    Q = copy.deepcopy(P)
    if fusion:
        contract(Q, same_space=looped, mixed_half=int(arch.split("_")[1]) >= 100)
    return Q


# ============================================================ FMA contraction (explicit pass)


def contract(P: Program, same_space: bool = False, mixed_half: bool = False) -> None:
    """Fuse multiplies into the adds and subs that consume them, in two explicit phases.

    Phase 1 (multiplies written in the kernel): the rule in the module doc.
    Phase 2 (the multiply inside a native division): div_full(a, b) is a * rcp_approx(b)
    bit for bit (probed on sm_120: 2^20 random normal range pairs, 100%), and an add or sub that
    consumes a division becomes fma(a, rcp_approx(b), c). This is the contraction ptxas applies to
    Triton's bare div.full.f32 + add.f32 pairs (probed: 100% equal to the explicit fma, 63% equal
    to the unfused sum); Lumen makes it a declared rounding point instead of leaving it to ptxas.

    Rewrites nodes in place; a fused multiply or division stays if it has other uses. An fma
    node's attr is (negate the product, negate the addend, the second factor is rcp_approx of the
    operand): sign flips are exact, never a rounding."""
    _contract(P, "mul", same_space, False)
    _contract(P, "div_full", same_space, mixed_half)


def _half_load(P: Program, i: int) -> bool:
    n = P.nodes[i]
    return n.op == "load" and P.loads[i].dtype in ("float16", "bfloat16")


def _contract(P: Program, kind: str, same_space: bool, mixed_half: bool) -> None:
    """mixed_half (sm_100 and newer): an add or sub of a converted half precision load and a
    float32 value is one mixed precision instruction with an explicit rounding (PTX 8.6
    add.rn.f32.f16), which nothing fuses; such adds keep their division unfused."""
    uses = P.uses()
    rcp = kind == "div_full"

    for nid in range(len(P.nodes)):
        n = P.nodes[nid]
        if n.op not in ("add", "sub") or n.ty != "f32":
            continue

        def is_mul(i):
            m = P.nodes[i]
            return m.op == kind and m.ty == "f32" and (not same_space or m.space == n.space)

        a, b = n.args
        if mixed_half and (_half_load(P, a) or _half_load(P, b)):
            continue
        ma, mb = is_mul(a), is_mul(b)
        if not (ma or mb):
            continue
        if n.op == "add":
            if ma and mb:
                first = a if uses[a] <= uses[b] else b
            else:
                first = a if ma else b
            other = b if first == a else a
            x, y = P.nodes[first].args
            n.op, n.args, n.attr = "fma", (x, y, other), (False, False, rcp)
        else:
            if ma and (not mb or uses[a] <= uses[b]):
                x, y = P.nodes[a].args          # (a*b) - c = fma(a, b, -c)
                n.op, n.args, n.attr = "fma", (x, y, b), (False, True, rcp)
            else:
                x, y = P.nodes[b].args          # c - (a*b) = fma(-a, b, c)
                n.op, n.args, n.attr = "fma", (x, y, a), (True, False, rcp)
