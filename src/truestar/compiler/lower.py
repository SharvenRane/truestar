"""Lower the tensor IR to the kernel layer.

Every IR op that has a kernel rule is turned into one or more *lowered values*. A lowered value
is defined only by its index function: given one kernel IR index per dim, return the expression
for that element (the lowering contract of docs/KERNEL_IR.md, section 4). Fusion is then the
choice of which lowered values become buffers:

* values read by something that is not a kernel (a layout op, a library kernel, control flow, a
  fallback, the program outputs) and values with more than one reader are materialized;
* everything else is inlined into its reader, and the backend scheduler
  (``triton_backend.plan``) is asked whether the fused kernel fits a loop shape. If it does not,
  the nearest reduction producer is materialized and the question is asked again. This is the
  fusion loop of ``kernel.graph.Graph.fuse`` driven from the tensor IR;
* on the CPU backend a reduction is never inlined under another reduction, because the numba
  loop nest would redo the inner reduction for every element of the outer one.

Ops without a kernel rule run on a declared path that the compile report lists: layout ops (views
and copies, no arithmetic), library kernels (convolution and pooling through torch), host scalars
(integer bookkeeping) and the fallback (the float64 reference implementation of the op).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from .. import kernel as K
from ..ir import reference as iref
from ..ir.core import IRError, Node, Program, UnsupportedOpError, Value
from ..kernel import ir as kir
from ..kernel.triton_backend import Unschedulable, plan as gpu_plan, unrolled


class NotLowerable(Exception):
    """An op (or this use of it) has no kernel form. The reason goes into the compile report.

    Args:
        message: the reason the op has no kernel form, which goes into the compile report.
    """


# ----------------------------------------------------------------------------- sizes

_SIZE_NAMES: Dict[str, K.Sym] = {}
_SIZE_TAKEN: Dict[str, str] = {}
# kernel symbol -> {source symbol: rule}: how a kernel binds it from another size when no input dim
# carries it (the output size of a strided window over a symbolic input size, window_size below).
# Like _SIZE_NAMES, a name stands for one dim expression, so each rule holds in every program.
_SIZE_RULES: Dict[str, Dict[str, "kir.Derived"]] = kir.WINDOW_SIZES


def window_size(out_dim, in_dim, pad_total: int, dilation: int, taps: int, stride: int) -> None:
    """Record how a kernel binds the output size ``out_dim`` of a window (convolution or pooling
    without ceil mode) over the symbolic input size ``in_dim``: ``(in + pad_total - dilation *
    (taps - 1) - 1) // stride + 1``. The dim expressions are checked to agree at 64 sizes, so a rule
    never binds another value than the one the program's shapes give; NotLowerable otherwise."""
    if isinstance(out_dim, int) or isinstance(in_dim, int):
        return
    so, si = size_of(out_dim), size_of(in_dim)
    if so == si:                  # the same size (a stride 1 window that keeps the size)
        return
    add = int(pad_total) - int(dilation) * (int(taps) - 1) - 1
    rule = kir.Derived(si.name, add, int(stride), 1)
    if _SIZE_RULES.get(so.name, {}).get(si.name) == rule:
        return
    eo, ei = sympy.sympify(str(out_dim)), sympy.sympify(str(in_dim))
    free = sorted(ei.free_symbols | eo.free_symbols, key=str)
    for n in range(1, 65):
        env = {x: n + 3 * k for k, x in enumerate(free)}
        vi = int(ei.subs(env))
        if vi + add < 0:
            continue
        if int(eo.subs(env)) != rule.value(vi):
            raise NotLowerable(f"output size {out_dim} is not the window size of {in_dim} "
                               f"(stride {stride}, {taps} taps)")
    _SIZE_RULES.setdefault(so.name, {})[si.name] = rule


def _with_rules(k):
    """Attach the rule of every kernel symbol no input dim carries (window_size)."""
    carried = {s.name for b in k.inputs for s in b.shape if isinstance(s, kir.Sym)}
    need = [s.name for s in k.symbols() if s.name not in carried]
    while need:
        nm = need.pop()
        rules = _SIZE_RULES.get(nm)
        if not rules or nm in k.derived:
            continue
        r = next((r for s, r in rules.items() if s in carried), None) or next(iter(rules.values()))
        k.derive_size(nm, r)
        if r.src not in carried:
            need.append(r.src)
    return k


def size_of(d) -> kir.Size:
    """Kernel size of an IR dim: an int, or one symbol per distinct dim expression."""
    if isinstance(d, int):
        if d < 1:
            raise NotLowerable(f"a dim of size {d} has no kernel form")
        return d
    text = str(d)
    hit = _SIZE_NAMES.get(text)
    if hit is None:
        name = text if text.isidentifier() else "d" + re.sub(r"\W+", "_", text.replace("**", "e").replace(
            "*", "x").replace("+", "p").replace("-", "m").replace("/", "q"))
        base, n = name, 0
        while _SIZE_TAKEN.get(name, text) != text:
            n += 1
            name = f"{base}_{n}"
        _SIZE_TAKEN[name] = text
        hit = _SIZE_NAMES[text] = K.Sym(name)
    return hit


def kind_of(dtype: torch.dtype) -> str:
    """'f' float, 'b' bool, 'i' integer."""
    if dtype.is_floating_point:
        return "f"
    return "b" if dtype == torch.bool else "i"


class DimTable:
    """Every dim expression the runtime needs as a number, evaluated once per set of symbol values."""

    def __init__(self, symbols: Sequence[str]):
        self.symbols = sorted(symbols)
        self._syms = [sympy.Symbol(s, integer=True, positive=True) for s in self.symbols]
        self.exprs: List[Any] = []
        self._index: Dict[str, int] = {}
        self._cache: Dict[Tuple[int, ...], List[int]] = {}

    def add(self, d) -> int:
        """Index of dim ``d`` in the evaluated table (ints are registered too, for uniform access)."""
        key = str(d)
        i = self._index.get(key)
        if i is None:
            if not isinstance(d, int):
                free = {str(s) for s in sympy.sympify(d).free_symbols}
                if not free <= set(self.symbols):
                    raise NotLowerable(f"dim {d} uses symbols {sorted(free - set(self.symbols))} that the "
                                       f"program inputs do not bind")
            i = self._index[key] = len(self.exprs)
            self.exprs.append(d)
            self._cache.clear()
        return i

    def shape(self, dims: Sequence[Any]) -> Tuple[int, ...]:
        return tuple(self.add(d) for d in dims)

    def evaluate(self, values: Tuple[int, ...]) -> List[int]:
        hit = self._cache.get(values)
        if hit is None:
            sub = dict(zip(self._syms, values))
            hit = [d if isinstance(d, int) else int(sympy.sympify(d).subs(sub)) for d in self.exprs]
            self._cache[values] = hit
        return hit


# ----------------------------------------------------------------------------- lowered values


def nominal_float(prog, opts=None) -> Optional[torch.dtype]:
    """The program's own float dtype: the float dtype that holds the most elements among its
    weights, the params of rank 1 or more (a symbolic dim counts as 1); a program without such
    params counts its params and inputs. An import of ``model.double()`` is float64 throughout;
    float32 quantization scales next to float64 weights, or float32 constants next to float64
    inputs, are the minority and so do not decide it. Ties go to the first seen.

    Inputs do not count when there are weights: a decode step's inputs hold the state a module
    keeps in its own dtype, whatever the weights' (transformers' Falcon H1 and Mamba 2 keep the SSM
    state in float32 in a float64 model). Two such float32 states of the Falcon H1 test model hold
    524288 elements against its 296230 float64 weight elements, so the step program was taken as
    float32 and every float64 value in it became a float64 island, while its prefill program, whose
    inputs are token ids, had none. Rank 0
    params are traced literals (``torch.tensor(1.0)``), whose dtype is torch's default, not the
    model's.

    With ``opts.mixed`` (a mixed precision program compiled in a 16 bit working precision, such as an
    autocast training step) the program's own dtype is the working precision: every value declared
    in it is computed in it, and every value declared float32 or float64 (master weights, optimizer
    state, the loss, the loss scale) is a float32 island, whatever holds the most elements."""
    if opts is not None and getattr(opts, "mixed", False):
        return opts.torch_dtype
    weight: Dict[torch.dtype, int] = {}
    weights = [v for v in prog.params if v.type.dtype.is_floating_point and v.type.shape]
    for v in weights or list(prog.params) + list(prog.inputs):
        dt = v.type.dtype
        if not dt.is_floating_point:
            continue
        n = 1
        for d in v.type.shape:
            n *= d if isinstance(d, int) else 1     # a symbolic dim adds nothing: concrete sizes decide
        weight[dt] = weight.get(dt, 0) + max(n, 1)
    if not weight:
        return None
    return max(weight, key=lambda d: weight[d])


def island_dtype(opts) -> Optional[str]:
    """The storage and math dtype of this program's islands: float32 in a 16 bit program, float64 in
    a float32 program, none in a float64 program."""
    return {"float16": "float32", "bfloat16": "float32", "float32": "float64"}.get(opts.dtype)


def is_island(opts, nominal: Optional[torch.dtype], dtype: torch.dtype) -> bool:
    """A mixed precision island: a float value the model declares in a wider dtype than the
    program's own, at least as wide as the island dtype. In a float16 or bfloat16 program: a value
    declared in 32 or 64 bits (an explicit ``.float()`` in a ``.double()`` import, or in a model
    imported in float16); it keeps float32 storage and math. In a float32 program imported in
    float32: a value declared float64 (an explicit ``.double()``, such as rotary angles at long
    positions); it keeps float64 storage and math. Every other float value is computed in the
    working precision, as before, so a program without such a declaration is unchanged."""
    isl = island_dtype(opts)
    if isl is None or nominal is None or not dtype.is_floating_point or dtype == nominal:
        return False
    if torch.finfo(nominal).bits > torch.finfo(opts.torch_dtype).bits and opts.dtype == "float32":
        return False     # a .double() import compiled in float32: float64 is every value's dtype
    return torch.finfo(dtype).bits >= torch.finfo(getattr(torch, isl)).bits


def storage_dtype(opts, nominal: Optional[torch.dtype], dtype: torch.dtype) -> torch.dtype:
    """The torch dtype a float value of declared ``dtype`` is stored in."""
    return getattr(torch, island_dtype(opts)) if is_island(opts, nominal, dtype) else opts.torch_dtype


def convention_values(prog, opts) -> set:
    """ids of the float64 values of a float32 program that are float64 by calling convention, not
    because the model declares them so: program inputs declared float64 (a train step's ``lr``, its
    optimizer ``step``, the loss scaler's growth tracker: Python numbers are float64), every value
    computed from one of them, and the scalar constants only such values read. They are computed and
    stored in the working precision, as before float64 islands; a float64 island starts only where
    the model declares float64 (a ``.double()`` cast, a float64 param). Empty for other programs."""
    if island_dtype(opts) != "float64":
        return set()
    f64 = torch.float64
    conv = {id(v) for v in prog.inputs if v.type.dtype == f64}
    if not conv:
        return conv
    readers: Dict[int, List[bool]] = {}
    for node in prog.nodes:
        tainted = any(id(v) in conv for v in node.inputs)
        if tainted:
            conv.update(id(o) for o in node.outputs if o.type.dtype == f64)
        for v in node.inputs:
            readers.setdefault(id(v), []).append(tainted)
    for p in prog.params:   # a float64 scalar constant read only by convention values
        if p.type.dtype == f64 and not p.type.shape and readers.get(id(p)) and all(readers[id(p)]):
            conv.add(id(p))
    return conv


def input_storage_dtypes(prog, opts) -> List[Optional[torch.dtype]]:
    """The storage dtype of each program input: its island dtype or the working dtype for a float
    input (see convention_values), None for others."""
    nom, conv = nominal_float(prog, opts), convention_values(prog, opts)
    return [(opts.torch_dtype if id(v) in conv else storage_dtype(opts, nom, v.type.dtype))
            if v.type.dtype.is_floating_point else None for v in prog.inputs]


class LV:
    """A lowered value: a tensor defined by an index function, or a leaf that already is a buffer."""

    __slots__ = ("id", "shape", "kind", "fn", "args", "heavy", "node", "value", "leaf", "const", "slot",
                 "kslot", "uses", "must_mat", "need_true", "force_mat", "pos", "name", "contract", "fdtype",
                 "need_pos", "sdims", "round_only", "rnd_inline")

    def __init__(self, id_, shape, kind, fn=None, args=(), heavy=False, node=None, value=None, leaf=False,
                 const=None, pos=0.0, name=""):
        self.id = id_
        self.shape = None if shape is None else tuple(shape)   # None: a zero sized leaf (shape_of_leaf)
        self.kind = kind
        self.fn = fn
        self.args = tuple(args)
        self.heavy = heavy
        self.node = node
        self.value = value      # the IR value this is, or None for a step inside one IR op
        self.leaf = leaf
        self.const = const      # Python number for a scalar constant (inlined), else None
        self.slot = None        # runtime slot of the tensor in its declared dtype
        self.kslot = None       # runtime slot of the form kernels read (floats for bool and int)
        self.uses = 0
        self.must_mat = False
        self.need_true = False
        self.force_mat = False
        self.contract = False   # a matrix product (matmul, linear, attention scores)
        self.pos = pos
        self.name = name
        self.fdtype = None      # float storage dtype (str) of a float value: working, or float32 (island)
        self.need_pos = math.inf   # position counter at the first read by a step that is not a kernel (need)
        # View fusion (Lowering.view_fusion_on). ``sdims``: the dims at which this value may be read
        # at an index that is not a plain axis (a strided index or a constant) while it is inlined:
        # an elementwise value hands the index on to its operands, a slice or a reshape maps it. None:
        # nowhere (a reduction, a product), so such a read needs the value stored.
        self.sdims = None
        # stored only so that it rounds to its 16 bit dtype where the model casts (_cast_rule): it
        # may be computed inside its reader instead, rounded there (Lowering._inline_rounded)
        self.round_only = False
        # a 16 bit value that a store used to round before its reader loaded it: computed inline it
        # is rounded with the kernel IR's rnd, so the reader uses the number the buffer held
        self.rnd_inline = False


def row_drop(head_shape, row_shape) -> int:
    """1 when ``row_shape`` is ``head_shape`` without its last dim (or with a 1 there), 2 when it
    is without its last two dims (or with 1s there; the head has at least three dims), else 0."""
    if head_shape is None or row_shape is None:
        return 0
    hs, rs = tuple(head_shape), tuple(row_shape)
    if len(hs) >= 2 and rs in (hs[:-1], hs[:-1] + (1,)):
        return 1
    if len(hs) >= 3 and rs in (hs[:-2], hs[:-2] + (1, 1)):
        return 2
    return 0


def same_storage(members: Sequence["LV"]) -> bool:
    """True when the values one kernel would write side by side are all IR values or all steps
    inside a longer reduction (no IR value, no store of their own). The runtime checks a kernel of
    several outputs against float64 with each IR value's own bound; a kernel whose head stores no
    IR value carries the head's bound to its reader instead (compiler/runtime.py _kernel_step). A
    stored value next to an unstored partial sum would then go unchecked, so such a kernel is
    never formed (_reduction_pairs, _row_bundles refuse it; _fuse raises if one reaches it)."""
    has = {m.value is not None for m in members}
    return len(has) <= 1


def bidx(a_shape, out_shape, idx):
    """Index of an operand of shape ``a_shape`` inside a broadcast result indexed by ``idx``."""
    off = len(out_shape) - len(a_shape)
    return tuple(0 if (a_shape[k] == 1 and out_shape[off + k] != 1) else idx[off + k]
                 for k in range(len(a_shape)))


def _num(e, kind):
    return K.where(e, 1.0, 0.0) if kind == "b" else e


def _bool(e, kind):
    return e if kind == "b" else K.ne(e, 0.0)


def _index_expr(a):
    return kir.Index(a) if isinstance(a, kir.Axis) else kir.Const(float(a))


# ----------------------------------------------------------------------------- elementwise tables

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _clamp(x, lo, hi):
    if lo is not None:
        x = K.maximum(x, float(lo))
    if hi is not None:
        x = K.minimum(x, float(hi))
    return x


def _gelu(x, attrs):
    if attrs.get("approximate", "none") == "tanh":
        return 0.5 * x * (1.0 + K.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))
    if "erf" not in kir.UNARY_OPS:
        raise NotLowerable("the kernel IR has no erf")
    return 0.5 * x * (1.0 + kir.Unary("erf", x * (1.0 / math.sqrt(2.0))))


UNARY: Dict[str, Callable] = {
    "neg": lambda x, a: -x,
    "exp": lambda x, a: K.exp(x),
    "sqrt": lambda x, a: K.sqrt(x),
    "rsqrt": lambda x, a: K.rsqrt(x),
    "tanh": lambda x, a: K.tanh(x),
    "relu": lambda x, a: K.relu(x),
    "sigmoid": lambda x, a: K.sigmoid(x),
    "silu": lambda x, a: x * K.sigmoid(x),
    "hardsigmoid": lambda x, a: _clamp(x + 3.0, 0.0, 6.0) / 6.0,
    "hardswish": lambda x, a: x * _clamp(x + 3.0, 0.0, 6.0) / 6.0,
    "clamp": lambda x, a: _clamp(x, a.get("min"), a.get("max")),
    "gelu": _gelu,
    # added 2026-11-24 for rotary positions and Hugging Face models
    "cos": lambda x, a: kir.Unary("cos", x),
    "sin": lambda x, a: kir.Unary("sin", x),
    "log": lambda x, a: kir.Unary("log", x),
    "abs": lambda x, a: kir.Unary("abs", x),
    "reciprocal": lambda x, a: 1.0 / x,
    # added 2026-11-24 for training programs: the exact gelu gradient reads erf, and AdamW's bias
    # correction 1 - b^t is -expm1(t ln b), which keeps its digits where 1 - exp cancels
    "erf": lambda x, a: kir.Unary("erf", x),
    "expm1": lambda x, a: kir.Unary("expm1", x),
    # added 2026-11-24 with the op coverage work: the value itself (no derivative, docs/AUTODIFF.md)
    "frozen": lambda x, a: x,
}

BINARY: Dict[str, Tuple[Callable, str, str]] = {   # op: (expression, operand form, result kind)
    "add": (lambda a, b: a + b, "n", "f"),
    "sub": (lambda a, b: a - b, "n", "f"),
    "mul": (lambda a, b: a * b, "n", "f"),
    "div": (lambda a, b: a / b, "n", "f"),
    "eq": (lambda a, b: K.eq(a, b), "n", "b"),
    "ne": (lambda a, b: K.ne(a, b), "n", "b"),
    "lt": (lambda a, b: a < b, "n", "b"),
    "le": (lambda a, b: a <= b, "n", "b"),
    "gt": (lambda a, b: a > b, "n", "b"),
    "ge": (lambda a, b: a >= b, "n", "b"),
    "logical_and": (lambda a, b: a & b, "b", "b"),
    "logical_or": (lambda a, b: a | b, "b", "b"),
}


# ----------------------------------------------------------------------------- rules
# A rule takes (lowering, node) and returns the lowered value of the node's output. It may create
# intermediate lowered values (a reduction over two dims is two single axis reductions).

RULES: Dict[str, Callable] = {}


def rule(*names):
    def deco(fn):
        for n in names:
            RULES[n] = fn
        return fn
    return deco


def _unary_rule(L: "Lowering", node: Node):
    f, attrs = UNARY[node.op], node.attrs
    x = L.operand(node.inputs[0])
    shape = L.shape_of(node.output)
    return L.pointwise(L.new(shape, "f", lambda idx, lo: f(_num(lo(x, idx), x.kind), attrs), (x,), node=node))


for _op in UNARY:
    RULES[_op] = _unary_rule


@rule("cast")
def _cast_rule(L, node):
    """Every float value is computed in the executor's one precision, so a cast to float32, float64 or
    the executor's own dtype is a copy; a bool or integer source becomes its number (integers exact
    up to 2^24 in float32). A cast that rounds to another 16 bit dtype, or to an integer or bool
    result, is not a kernel (it takes the fallback)."""
    x = L.operand(node.inputs[0])
    to = node.output.type.dtype
    if not to.is_floating_point:
        raise NotLowerable("a cast to an integer or bool dtype has no kernel type")
    if torch.finfo(to).bits < 32 and to != L.opts.torch_dtype:
        # the reference rounds through 16 bit dtypes; a copy in the working precision would not
        raise NotLowerable(f"a cast to {to} rounds, and the executor computes in {L.opts.dtype}")
    isl = island_dtype(L.opts)
    island = isl is not None and L.value_fdtype(node.output) == isl
    if island and x.leaf and x.kind == "f" and L.is_param(x.value):
        x.fdtype = isl           # a param read through an island cast is stored in the island dtype (inv_freq)
    if (L.opts.mixed and x.kind == "f" and not x.leaf and island and x.fdtype != isl
            and torch.finfo(node.inputs[0].type.dtype).bits < 32):
        # mixed=True: a value declared in 16 bits read through a cast up to its float32 island is
        # stored first, so it rounds (and overflows) in 16 bits as declared; fused into the cast's
        # kernel it would stay a float32 register value (a float16 gradient that never overflows)
        if not x.force_mat:
            x.round_only = L.is_16bit(x)     # stored only to round: may be computed, and rounded, in its reader
        x.force_mat = True
    out = L.pointwise(L.new(L.shape_of(node.output), "f", lambda idx, lo: _num(lo(x, idx), x.kind), (x,), node=node))
    if x.kind == "f" and isl is not None and x.fdtype == isl and out.fdtype != isl and not out.force_mat:
        out.force_mat = True     # back from an island: stored, so it rounds where the model casts
        out.round_only = L.is_16bit(out)
        if isl == "float64" and not x.leaf:
            # a float64 island's value is stored too: the kernel that computes it then has a float64
            # output and so float64 math (kernel math follows the output dtype, triton_backend
            # Emitter.cdt); inlined into the cast's float32 kernel it would be computed in float32
            x.force_mat = True
    return out


_POW = {2.0: lambda x: x * x, 3.0: lambda x: x * x * x, 1.0: lambda x: x, 0.5: lambda x: K.sqrt(x),
        -0.5: lambda x: K.rsqrt(x), -1.0: lambda x: 1.0 / x}


@rule("pow")
def _pow_rule(L, node):
    """x ** c for a constant exponent the kernel IR writes exactly (2, 3, 1, 0.5, -0.5, -1: RMSNorm's
    ``x.pow(2)``). Other exponents take the fallback."""
    a, b = node.inputs
    xb = L.operand(b)
    if xb.const is None or float(xb.const) not in _POW or node.inputs[1].type.rank != 0:
        raise NotLowerable("pow with an exponent other than a constant 2, 3, 1, 0.5, -0.5 or -1")
    f = _POW[float(xb.const)]
    x = L.operand(a)
    shape = L.shape_of(node.output)
    return L.pointwise(L.new(shape, "f", lambda idx, lo: f(_num(lo(x, bidx(x.shape, shape, idx)), x.kind)), (x,),
                             node=node))


@rule("logical_not")
def _logical_not(L, node):
    x = L.operand(node.inputs[0])
    return L.pointwise(L.new(L.shape_of(node.output), "b", lambda idx, lo: ~_bool(lo(x, idx), x.kind), (x,),
                             node=node))


def _binary_rule(L: "Lowering", node: Node):
    f, form, kind = BINARY[node.op]
    a, b = L.operand(node.inputs[0]), L.operand(node.inputs[1])
    shape = L.shape_of(node.output)
    conv = _num if form == "n" else _bool

    def fn(idx, lo):
        return f(conv(lo(a, bidx(a.shape, shape, idx)), a.kind), conv(lo(b, bidx(b.shape, shape, idx)), b.kind))

    return L.pointwise(L.new(shape, kind, fn, (a, b), node=node))


for _op in BINARY:
    RULES[_op] = _binary_rule


@rule("where")
def _where(L, node):
    c, a, b = (L.operand(v) for v in node.inputs)
    shape = L.shape_of(node.output)

    kind = kind_of(node.output.type.dtype)
    conv = _bool if kind == "b" else _num

    def fn(idx, lo):
        return K.where(_bool(lo(c, bidx(c.shape, shape, idx)), c.kind),
                       conv(lo(a, bidx(a.shape, shape, idx)), a.kind),
                       conv(lo(b, bidx(b.shape, shape, idx)), b.kind))

    return L.pointwise(L.new(shape, kind, fn, (a, b, c), node=node))


# Longest reduction a run of merged dims makes (_reduce_runs): a row of up to this many terms is
# one tile program per row; a longer merged row would leave few programs for the whole tensor (a
# loss's mean over 256 x 512 per sample ran as one program per sample), so the dims stay apart.
REDUCE_MERGE_MAX = 16384


def _size_bounds(L, s) -> Tuple[int, Optional[int]]:
    """(least, greatest) value of the kernel size ``s`` over the program's declared symbol ranges;
    greatest None when a symbol is unbounded or the dim expression is not a sum of products of
    symbols with positive coefficients (the only form whose extremes are at the range ends)."""
    if isinstance(s, int):
        return s, s
    e = sympy.sympify(_SIZE_TAKEN.get(s.name, s.name))
    free = sorted(e.free_symbols, key=str)
    ranges = {str(k): v for k, v in (getattr(getattr(L, "prog", None), "symbols", None) or {}).items()}
    try:
        coeffs = sympy.Poly(e, *free).coeffs() if free else [e]
    except Exception:   # noqa: BLE001  (not a polynomial: no proof)
        return 1, None
    if any(c < 0 for c in coeffs):
        return 1, None
    los = {x: int(ranges.get(str(x), (1, None))[0] or 1) for x in free}
    his = {x: ranges.get(str(x), (1, None))[1] for x in free}
    lo = max(int(e.subs(los)), 1)
    if any(h is None for h in his.values()):
        return lo, None
    return lo, int(e.subs({x: int(h) for x, h in his.items()}))


def _product_size(sym: "kir.Sym", n: int) -> "kir.Sym":
    """The kernel size ``sym * n`` (a merged reduction axis: a symbolic outer dim times the static
    inner count), bound at call time from ``sym`` (kir.Derived with factor ``n``)."""
    so = size_of(sympy.expand(sympy.sympify(_SIZE_TAKEN.get(sym.name, sym.name)) * int(n)))
    _SIZE_RULES.setdefault(so.name, {})[sym.name] = kir.Derived(sym.name, 0, 1, 0, int(n))
    return so


def _reduce_runs(x: LV, dims: List[int], L=None) -> List[List[int]]:
    """``dims`` as runs of neighbouring dims, last run first. A run of several dims is reduced as one
    axis over their product when it holds at most REDUCE_MERGE_MAX terms: a batch norm's
    weight gradient over (N, H, W) is two kernels, H * W then N, where one kernel per axis made
    three. TRUESTAR_REDUCE_MERGE=0 reduces one axis per kernel as before.

    A run whose outer dim is symbolic (static inner dims) merges when its product stays within
    the cap over the WHOLE declared range of the symbol, so a program compiled with the dim fixed
    at any size in the range reduces in the same order (2026-12-01: a full mean over
    [B, 6, 10] summed 180 terms as one axis at B = 3 and 60 then B with B symbolic). When the range
    crosses the cap, or the run cannot be one axis (a symbolic inner dim), the run stays apart and
    the lowering records an order hazard: a static compile merges it at some sizes of the range,
    so compile_dynamic(bitwise_static=True) refuses the program (TS1429)."""
    ds = sorted(dims)
    if os.environ.get("TRUESTAR_REDUCE_MERGE", "1").strip().lower() in ("0", "off", "false", "no"):
        return [[d] for d in reversed(ds)]
    runs: List[List[int]] = []
    for d in ds:
        if runs and runs[-1][-1] == d - 1:
            run = runs[-1] + [d]
            sizes = [x.shape[k] for k in run]
            if all(isinstance(z, int) for z in sizes):
                ok = math.prod(sizes) <= REDUCE_MERGE_MAX
            else:
                bounds = [_size_bounds(L, z) for z in sizes]
                least = math.prod(b[0] for b in bounds)
                one_axis = not isinstance(sizes[0], int) and all(isinstance(z, int) for z in sizes[1:])
                most = None if any(b[1] is None for b in bounds) else math.prod(b[1] for b in bounds)
                ok = L is not None and one_axis and most is not None and most <= REDUCE_MERGE_MAX
                if not ok and least <= REDUCE_MERGE_MAX and L is not None:
                    L.order_hazards.append(
                        f"a reduction over sizes {[str(z) for z in sizes]} is one merged axis in a static "
                        f"compile while its product is at most {REDUCE_MERGE_MAX} (least {least}, greatest "
                        f"{'unbounded' if most is None else most} over the declared ranges)")
            if ok:
                runs[-1].append(d)
                continue
        runs.append([d])
    return list(reversed(runs))


def _reduce_chain(L: "Lowering", node: Node, x: LV, op: str, dims: List[int], keep: bool, first=None) -> LV:
    """Reduce ``x`` over ``dims``, one run of neighbouring dims at a time (the GPU tile shape takes
    one reduced size; ``_reduce_runs``)."""
    cur = x
    for n, run in enumerate(_reduce_runs(x, dims, L)):
        src = cur
        sizes = [src.shape[d] for d in run]
        if all(isinstance(z, int) for z in sizes):
            size = math.prod(sizes)
        else:                                   # a symbolic outer dim, static inner dims (_reduce_runs)
            size = sizes[0] if len(sizes) == 1 else _product_size(sizes[0], math.prod(sizes[1:]))
        shape = list(src.shape)
        if keep:
            for d in run:
                shape[d] = 1
        else:
            del shape[run[0]:run[-1] + 1]
        lid = len(L.lvs)
        conv = first if (first is not None and n == 0) else (lambda e, k: _num(e, k))

        def fn(idx, lo, src=src, run=run, sizes=sizes, size=size, lid=lid, conv=conv):
            r = K.axis(f"r{lid}", size)
            if len(run) == 1:
                parts = [r]
            else:                                       # the last dim of the run varies fastest
                parts, rest = [], 1
                for k in range(len(run) - 1, -1, -1):
                    parts.append(kir.Strided([kir.Term(r, 1, 1, rest, sizes[k] if k else 0)], 0, 1))
                    if k:
                        rest *= sizes[k]
                parts.reverse()
            ix = list(idx)
            if keep:
                for d, e in zip(run, parts):
                    ix[d] = e
            else:
                ix[run[0]:run[0]] = parts
            return kir.Reduce(op, r, conv(lo(src, tuple(ix)), src.kind))

        cur = L.new(shape, "f", fn, (src,), heavy=True, node=node)
        if keep:
            # the entries at the reduced dims are replaced by the reduction's axis, so any index may
            # stand there (an expand of a kept dim reads it at 0); the other dims hand theirs on
            cur.sdims = frozenset(set(run) | {k for k in L.sd(src) if k not in run})
    return cur


def _reduce_dims(node: Node, x: LV) -> List[int]:
    dims = node.attrs.get("dims")
    rank = len(x.shape)
    if dims is None or len(dims) == 0:
        return list(range(rank))
    return sorted({d % max(rank, 1) for d in dims})


@rule("sum")
def _sum(L, node):
    x = L.operand(node.inputs[0])
    dims = _reduce_dims(node, x)
    if not dims:
        return L.new(x.shape, "f", lambda idx, lo: _num(lo(x, idx), x.kind) + 0.0, (x,), node=node)
    return _stored(node, _reduce_chain(L, node, x, "sum", dims, node.attrs.get("keepdim", False)))


def _stored(node: Node, out: LV) -> LV:
    """``stored=True`` on a reduction (train/optim.py ``monitor``: a gradient's row sums and row
    flags) says its result is a value of its own: stored, never inlined into a longer reduction
    that reads it. Without it a chain over many such results is split greedily from its end, one
    kernel per result; with the row results stored, the reductions over them that have one length
    stay one kernel."""
    if node.attrs.get("stored"):
        out.force_mat = True
    return out


def _count(sizes):
    """The element count of a mean as one divisor: a float literal when every size is fixed, else
    the product of the sizes (and the fixed part) as a float. One division either way, so the mean of
    a symbolic program rounds as the static compile's does at the same sizes (before shapes03 a mean
    over two symbolic dims divided twice). Exact while the count is below 2**24."""
    static, syms = 1, []
    for n in sizes:
        if isinstance(n, int):
            static *= n
        else:
            syms.append(n)
    if not syms:
        return float(static)
    d = K.dim(syms[0])
    for n in syms[1:]:
        d = d * K.dim(n)
    return d * float(static) if static != 1 else d


@rule("mean")
def _mean(L, node):
    x = L.operand(node.inputs[0])
    dims = _reduce_dims(node, x)
    sizes = [x.shape[d] for d in dims]
    s = _reduce_chain(L, node, x, "sum", dims, node.attrs.get("keepdim", False)) if dims else x
    static = 1
    for n in sizes:
        if isinstance(n, int):
            static *= n

    def fn(idx, lo):
        e = _num(lo(s, idx), s.kind)
        c = _count(sizes)
        return e + 0.0 if isinstance(c, float) and c == 1.0 else e / c

    return L.pointwise(L.new(s.shape, "f", fn, (s,), node=node))


@rule("any")
def _any(L, node):
    x = L.operand(node.inputs[0])
    dims = _reduce_dims(node, x)
    if not dims:
        return L.new(x.shape, "b", lambda idx, lo: _bool(lo(x, idx), x.kind) | False, (x,), node=node)
    m = _reduce_chain(L, node, x, "max", dims, node.attrs.get("keepdim", False),
                      first=lambda e, k: K.where(_bool(e, k), 1.0, 0.0))
    return _stored(node, L.pointwise(L.new(m.shape, "b", lambda idx, lo: lo(m, idx) > 0.5, (m,), node=node)))


def _softmax_lv(L: "Lowering", node: Node, x: LV, a: int) -> LV:
    lid = len(L.lvs)
    size = x.shape[a]

    def fn(idx, lo):
        def at(ax):
            ix = list(idx)
            ix[a] = ax
            return lo(x, tuple(ix))

        r1, r2 = K.axis(f"r{lid}m", size), K.axis(f"r{lid}s", size)
        m = kir.Reduce("max", r1, at(r1))
        total = kir.Reduce("sum", r2, K.exp(at(r2) - m))
        return K.exp(lo(x, idx) - m) / total

    return L.new(x.shape, "f", fn, (x,), heavy=True, node=node)


@rule("amax", "amin")
def _amax(L, node):
    """A max (or min, as -max(-x)) reduction, one axis at a time."""
    x = L.operand(node.inputs[0])
    dims = _reduce_dims(node, x)
    keep = node.attrs.get("keepdim", False)
    if x.kind != "f":
        raise NotLowerable(f"{node.op} of a non float tensor has no kernel type")
    if not dims:
        return L.new(x.shape, "f", lambda idx, lo: _num(lo(x, idx), x.kind) + 0.0, (x,), node=node)
    if node.op == "amax":
        return _reduce_chain(L, node, x, "max", dims, keep)
    m = _reduce_chain(L, node, x, "max", dims, keep, first=lambda e, k: -_num(e, k))
    return L.new(m.shape, "f", lambda idx, lo: -lo(m, idx), (m,), node=node)


@rule("softmax")
def _softmax(L, node):
    x = L.operand(node.inputs[0])
    if x.kind != "f" or not x.shape:
        raise NotLowerable("softmax needs a float tensor with at least one dim")
    return _softmax_lv(L, node, x, node.attrs["dim"] % len(x.shape))


@rule("log_softmax")
def _log_softmax(L, node):
    """x - m - log(sum(exp(x - m))) with m the max along the dim: the reference's stable form, one
    kernel with two reductions (a training program's cross entropy reads it)."""
    x = L.operand(node.inputs[0])
    if x.kind != "f" or not x.shape:
        raise NotLowerable("log_softmax needs a float tensor with at least one dim")
    a = node.attrs["dim"] % len(x.shape)
    lid = len(L.lvs)
    size = x.shape[a]

    def fn(idx, lo):
        def at(ax):
            ix = list(idx)
            ix[a] = ax
            return lo(x, tuple(ix))

        r1, r2 = K.axis(f"r{lid}m", size), K.axis(f"r{lid}s", size)
        m = kir.Reduce("max", r1, at(r1))
        total = kir.Reduce("sum", r2, K.exp(at(r2) - m))
        return (lo(x, idx) - m) - kir.Unary("log", total)

    return L.new(x.shape, "f", fn, (x,), heavy=True, node=node)


_EXACT_UNARY = ("neg", "abs", "not")


def _computes(e) -> bool:
    """True when e does rounding arithmetic: anything but loads, constants, selects (where, the pieces
    of a cat, a padded read) and the exact neg and abs."""
    for n in kir.walk(e):
        if isinstance(n, kir.Binary) and n.op in ("add", "sub", "mul", "div"):
            return True
        if isinstance(n, kir.Unary) and n.op not in _EXACT_UNARY and n.op not in kir.ROUND_OPS:
            return True
        if isinstance(n, kir.Reduce):
            return True
    return False


def _dot_rounded(*operands):
    """The operands of one attention product as its tensor core dot reads them: when every buffer they
    load is of one 16 bit dtype the Triton kernel rounds each operand to that dtype for the dot
    (triton_backend._dot_dtype), so an operand computed inside the kernel (a rotary query: x cos +
    rotate_half(x) sin) is the 16 bit number its store used to hold, said in the kernel IR (rnd) for the
    float64 check's rounded run and error model. Loads and exact selects are left as they are. A fused
    rotary attention with large scores was otherwise judged against an unrounded query and failed its
    first call check (12-02, a float16 EXL2 model's B 1 prefill: 0.00311 > 0.003)."""
    dts = {n.buffer.dtype for x in operands for n in kir.walk(x) if isinstance(n, kir.Load)}
    if len(dts) != 1 or next(iter(dts)) not in kir.ROUND_OPS.values():
        return operands
    dt = next(iter(dts))
    return tuple(kir.rnd(x, dt) if _computes(x) and not (isinstance(x, kir.Unary) and x.op in kir.ROUND_OPS)
                 else x for x in operands)


def _matmul_lv(L: "Lowering", node: Node, a: LV, b: LV, shape, round_b: bool = False) -> LV:
    """``round_b``: the attention's weights times v: v is read as the product's dot reads it
    (``_dot_rounded``)."""
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise NotLowerable("matmul with a one dim operand has no kernel rule yet")
    lid = len(L.lvs)
    nb = len(shape) - 2
    inner = a.shape[-1]

    def fn(idx, lo):
        r = K.axis(f"r{lid}", inner)
        ia = bidx(a.shape[:-2], shape[:nb], idx[:nb]) + (idx[-2], r)
        ib = bidx(b.shape[:-2], shape[:nb], idx[:nb]) + (r, idx[-1])
        eb = _num(lo(b, ib), b.kind)
        if round_b:
            eb = _dot_rounded(eb)[0]
        return kir.Reduce("sum", r, _num(lo(a, ia), a.kind) * eb)

    lv = L.new(shape, "f", fn, (a, b), heavy=True, node=node)
    lv.contract = True
    return lv


@rule("matmul")
def _matmul(L, node):
    a, b = L.operand(node.inputs[0]), L.operand(node.inputs[1])
    return _matmul_lv(L, node, a, b, L.shape_of(node.output))


def kn_weights(prog: Program, opts: "Options") -> set:
    """Names of the constant weights stored [K, N] in memory (prepacked at compile time).

    A strict float32 contraction (CUDA, TF32 off) reads a linear weight W [N, K] stored K
    contiguous as the B tile of x @ W^T; Triton then stages that tile K major in shared memory
    and the FMA loop reads it with 8 way bank conflicts. The same values stored [K, N] (the logical
    shape and every index unchanged, only the strides) give the same fused multiply add chain per
    output, so the same bits, and 1.06x to 1.98x faster kernels (measured on 96 cases,
    <research> lossmm/REPORT.md section 3). Only a 2 dim float32 param whose every use in
    the program is the weight operand of a linear, and which is not itself an output, is
    relaid; a weight that is an input (computed or passed at run time) is read as it is. The copy
    replaces the param's device buffer, so no memory is added, and nothing is keyed by address."""
    if not (opts.device == "cuda" and not opts.platform and opts.dtype == "float32"
            and not opts.allow_tf32):
        return set()
    uses: Dict[str, List[bool]] = {}
    pids = {id(p): p.name for p in prog.params}
    for node in prog.nodes:
        for i, x in enumerate(node.inputs):
            if x is not None and id(x) in pids:
                uses.setdefault(pids[id(x)], []).append(node.op == "linear" and i == 1)
        for v in node.attrs.values():   # a region that reads an outer value keeps the plain layout
            if isinstance(v, Program):
                for x in list(v.inputs) + list(v.params):
                    if id(x) in pids:
                        uses.setdefault(pids[id(x)], []).append(False)
    outs = {id(v) for v in prog.outputs}
    out = set()
    for p in prog.params:
        data = prog.param_data.get(p.name)
        if (data is None or data.dim() != 2 or data.dtype != torch.float32 or id(p) in outs
                or not uses.get(p.name) or not all(uses[p.name]) or min(data.shape) < 2):
            continue
        out.add(p.name)
    return out


def store_kn(data: torch.Tensor) -> torch.Tensor:
    """``data`` [N, K] with the same values and shape, stored [K, N] (strides (1, N))."""
    return data.t().contiguous().t()


@rule("linear")
def _linear(L, node):
    x, w = L.operand(node.inputs[0]), L.operand(node.inputs[1])
    b = None if node.inputs[2] is None else L.operand(node.inputs[2])
    if len(x.shape) < 2:
        raise NotLowerable("linear on a one dim input has no kernel rule yet")
    lid = len(L.lvs)
    inner = w.shape[1]

    def fn(idx, lo):
        r = K.axis(f"r{lid}", inner)
        y = kir.Reduce("sum", r, lo(x, tuple(idx[:-1]) + (r,)) * lo(w, (idx[-1], r)))
        return y if b is None else y + lo(b, (idx[-1],))

    lv = L.new(L.shape_of(node.output), "f", fn, (x, w) + (() if b is None else (b,)), heavy=True, node=node)
    lv.contract = True
    return lv


@rule("batch_norm")
def _batch_norm(L, node):
    """Inference batch norm. With constant statistics it folds to x * scale[c] + shift[c]."""
    x = L.operand(node.inputs[0])
    w, b, mean, var = node.inputs[1:5]
    eps = node.attrs["eps"]
    if len(x.shape) < 2:
        raise NotLowerable("batch_norm needs a channel dim")
    data = L.prog.param_data
    if all(v is None or v.name in data for v in (w, b)) and mean.name in data and var.name in data \
            and all(v is None or L.is_param(v) for v in (w, b, mean, var)):
        m64, v64 = data[mean.name].double(), data[var.name].double()
        scale = 1.0 / torch.sqrt(v64 + eps)
        if w is not None:
            scale = scale * data[w.name].double()
        shift = -m64 * scale
        if b is not None:
            shift = shift + data[b.name].double()
        s_lv = L.derived(f"{node.output.name}.scale", scale)
        t_lv = L.derived(f"{node.output.name}.shift", shift)

        def fn(idx, lo):
            return lo(x, idx) * lo(s_lv, (idx[1],)) + lo(t_lv, (idx[1],))

        return L.new(x.shape, "f", fn, (x, s_lv, t_lv), node=node)
    ops = [None if v is None else L.operand(v) for v in (w, b, mean, var)]

    def fn(idx, lo):
        c = (idx[1],)
        y = (lo(x, idx) - lo(ops[2], c)) / K.sqrt(lo(ops[3], c) + eps)
        if ops[0] is not None:
            y = y * lo(ops[0], c)
        if ops[1] is not None:
            y = y + lo(ops[1], c)
        return y

    return L.new(x.shape, "f", fn, (x,) + tuple(o for o in ops if o is not None), node=node)


@rule("layer_norm")
def _layer_norm(L, node):
    x = L.operand(node.inputs[0])
    w = None if node.inputs[1] is None else L.operand(node.inputs[1])
    b = None if node.inputs[2] is None else L.operand(node.inputs[2])
    if len(node.attrs["normalized_shape"]) != 1:
        raise NotLowerable("layer_norm over more than the last dim has no kernel rule yet")
    eps = node.attrs["eps"]
    lid = len(L.lvs)
    n = x.shape[-1]

    def fn(idx, lo):
        def at(ax):
            return lo(x, tuple(idx[:-1]) + (ax,))

        r1, r2 = K.axis(f"r{lid}a", n), K.axis(f"r{lid}b", n)
        mean = kir.Reduce("sum", r1, at(r1)) / K.dim(n)
        d = at(r2) - mean
        var = kir.Reduce("sum", r2, d * d) / K.dim(n)
        y = (lo(x, idx) - mean) * K.rsqrt(var + eps)
        if w is not None:
            y = y * lo(w, (idx[-1],))
        if b is not None:
            y = y + lo(b, (idx[-1],))
        return y

    args = (x,) + tuple(o for o in (w, b) if o is not None)
    return L.new(x.shape, "f", fn, args, heavy=True, node=node)


# Ops in a value computed again in each reader (Lowering._recomputable_cheap): at most four of the
# value's own size, and at most this many in all (the rest on broadcast operands).
CHEAP_MAX_OPS = 8

ATTENTION_MAX_HEAD = 256  # limit of the GPU attention loop shape (docs/KERNEL_IR.md, section 8)


@rule("attention")
def _attention(L, node):
    """softmax(q k^T * scale + mask) v as scores, weights and a product; fusion joins them on the GPU."""
    q, k, v = (L.operand(x) for x in node.inputs[:3])
    mask = None if node.inputs[3] is None else L.operand(node.inputs[3])
    if min(len(q.shape), len(k.shape), len(v.shape)) < 2:
        raise NotLowerable("attention needs at least two dims")
    out_shape = L.shape_of(node.output)
    batch = out_shape[:-2]
    s_shape = batch + (q.shape[-2], k.shape[-2])
    e = q.shape[-1]
    scale = node.attrs.get("scale")
    causal = bool(node.attrs.get("is_causal", False))
    lid = len(L.lvs)
    nb = len(batch)

    def scores(idx, lo):
        c = K.axis(f"r{lid}", e)
        iq = bidx(q.shape[:-2], batch, idx[:nb]) + (idx[-2], c)
        ik = bidx(k.shape[:-2], batch, idx[:nb]) + (idx[-1], c)
        eq, ek = _dot_rounded(lo(q, iq), lo(k, ik))
        s = kir.Reduce("sum", c, eq * ek)
        if scale is not None:
            s = s * float(scale)
        elif isinstance(e, int):
            s = s * (1.0 / math.sqrt(e))
        else:
            s = s * K.rsqrt(K.dim(e))
        if causal:
            s = K.where(_index_expr(idx[-1]) <= _index_expr(idx[-2]), s, K.NEG_INF)
        if mask is not None:
            m = lo(mask, bidx(mask.shape, s_shape, idx))
            s = K.where(m, s, K.NEG_INF) if mask.kind == "b" else s + m
        return s

    s_lv = L.new(s_shape, "f", scores, (q, k) + (() if mask is None else (mask,)), heavy=True, node=node)
    s_lv.contract = True
    w_lv = _softmax_lv(L, node, s_lv, len(s_shape) - 1)
    heads = [d for d in (e, v.shape[-1])]
    if any(not isinstance(d, int) or d > ATTENTION_MAX_HEAD for d in heads):
        s_lv.force_mat = w_lv.force_mat = True   # too wide for the fused attention shape: three kernels
    out = _matmul_lv(L, node, w_lv, v, out_shape, round_b=True)
    if mask is None and not s_lv.force_mat:
        L.attention_scores[out.id] = s_lv      # for a log sum exp output of the same kernel (request_lse)
    return out


# ----------------------------------------------------------------------------- op classes

LAYOUT_OPS = ("reshape", "permute", "expand", "select", "slice", "select_dynamic", "cat")
CREATE_OPS = ("full", "full_like", "arange")
# Layout and create ops tried by their kernel rule first (coverage_rules.py): a float ``cat`` is read
# where it is used instead of copied, a constant ``full`` is a number inside its reader. When the
# rule refuses, the op keeps its step. TRUESTAR_KERNEL_CAT=0 turns this off (the steps as before).
KERNEL_FIRST_OPS = ("cat", "full")


# Ops with a torch library kernel (cuDNN on the GPU). Since 2026-11-24 they all have kernel rules;
# the library runs them only when asked (``library=``) or when the rule cannot take this use of the
# op (a symbolic spatial size, for example), and the report says so.
LIBRARY_OPS = ("conv2d", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d")
# Data movement and sorting through torch on the executor's device (runtime.IndexStep): exact copies
# of entries, checked against the reference like library kernels (2026-11-24).
INDEX_OPS = ("sort", "topk", "gather", "scatter_add", "index_select", "index_copy", "index",
             "kvq_attention",   # quantized KV decode attention (truestar.kvquant), opted into by the model
             "quant_linear",   # a quantized linear of a loaded GPTQ, AWQ or FP8 model (truestar.quant.native)
             "mla_attention",   # fused MLA latent attention (truestar.mla.latent), decode="fused"
             "paged_attention",   # truestar serve's fused paged attention (serve/paged.py)
             "linear_attention", "linear_attention_vjp", "linear_attention_jvp",   # truestar.linattn (P60)
             # the same with a recurrent state in and out (generation with a cache)
             "linear_attention_state", "linear_attention_state_vjp", "linear_attention_state_jvp",
             "linear_attention_anchored",   # the anchored decode of one layer (linattn/anchored.py)
             # the short causal convolution with its state (truestar.linattn.conv_state)
             "causal_conv_state", "causal_conv_state_vjp", "causal_conv_state_jvp",
             "attention_grad",   # the fused attention backward (compiler/attention_bwd.py)
             "fused_cross_entropy",   # fused cross entropy forward (compiler/fused_ce.py, EW-12)
             "moe_experts", "moe_experts_grad",   # routed mixture of experts (truestar.moe.routed)
             "linear_cross_entropy")   # the head and its loss, logits never held whole (compiler/fused_ce.py)
# Integer tensor arithmetic (positions, slot and block indices) on the device through the reference
# implementation itself, which is plain torch integer arithmetic and therefore exact anywhere.
INT_DEVICE_OPS = ("add", "sub", "mul", "neg", "abs", "remainder", "fmod", "maximum", "minimum", "where",
                  "sum", "cumsum", "amax", "amin",   # these four added with the op coverage work
                  "clamp",                           # DeBERTa v2 and v3 relative positions (text sweep)
                  "bitwise_and", "bitwise_or", "bitwise_xor", "shift_left", "shift_right")   # coverage 3
# Ops with an integer or bool result read from float operands (a cast to an integer dtype, argmax):
# run by the reference implementation on the device's own tensors, checked exactly (2026-11-24).
INT_RESULT_OPS = ("cast", "argmax", "argmin",
                  "require")      # the identity on a bool tensor, raising on a False entry (ir/require.py)
# Ops whose result is bool when every operand is bool (docs/DTYPES.md): run like INT_DEVICE_OPS
BOOL_ARITH_OPS = ("add", "mul", "maximum", "minimum", "relu", "clamp")
CONTROL_OPS = ("cond", "loop")
HOST_OPS = ("dim_scalar",)
# Convolution gradients that can run as Truestar's native implicit GEMM kernels on CUDA
# (compiler/conv_bwd.py) whenever conv_grad_native accepts the use. On by default since 2026-11-29
# (measured ahead of the kernel rules: resnet18 fp32 train step 1.24x on the G14, conv backward
# 1.1x to 1.2x more on the RTX 5070 Ti with the layer tiles); mixed precision steps too since
# 2026-12-05 (portable tensor cores still take the kernel rules); TRUESTAR_NATIVE_CONV_GRAD=0 keeps
# the kernel rule lowering (conv_rules.py).
CONV_GRAD_OPS = ("conv2d_weight_grad", "conv2d_input_grad")


def conv_grad_native(node: Node, opts: "Options") -> Optional[str]:
    """None when a convolution gradient runs as compiler/conv_bwd.py's kernel, else why not.
    On by default; TRUESTAR_NATIVE_CONV_GRAD=0 keeps the kernel rule lowering.

    Portable tensor cores (and same_bits, which turns them on) keep the kernel rule: its 16 bit and
    TF32 dot products are exact tensor core blocks (kernel/tcexact.py), the same bits on every GPU,
    which conv_bwd.py's tl.dot does not promise. A mixed precision program (``mixed=True``, an
    autocast training step) runs the native kernel when both operands and the result are stored in
    one dtype (storage_dtype): 16 bit operands multiply in that dtype with float32 accumulation and
    the result is rounded once to it, as the kernel rule's contraction does; a float32 island
    multiplies in IEEE float32 (TF32 only ever in a float32 program). Operands stored in two dtypes
    keep the kernel rule (conv_bwd.py would round the wider one to the narrower). Either way the
    step is checked against float64 on its first call and the program end to end against the bars
    of the declared precision (TS1480), which do not depend on the kernels."""
    if os.environ.get("TRUESTAR_NATIVE_CONV_GRAD", "1") == "0":
        return "turned off (TRUESTAR_NATIVE_CONV_GRAD=0)"
    if opts.device != "cuda" or opts.platform == "rocm":
        return "CUDA only"
    if opts.portable_tensor_cores:
        return "portable tensor cores ask for the kernel rule (exact tensor core blocks, the same bits on every GPU)"
    if opts.dtype not in ("float32", "float16", "bfloat16"):
        return f"working dtype {opts.dtype}"
    a, b = node.inputs
    if a is None or b is None:
        return "a missing operand"
    if opts.mixed:
        # a mixed program's nominal dtype is its working precision (nominal_float)
        stored = {storage_dtype(opts, opts.torch_dtype, v.type.dtype) for v in (a, b, node.output)}
        if len(stored) != 1:
            return ("mixed precision operands stored in "
                    + " and ".join(sorted(str(d).replace("torch.", "") for d in stored)) + " ask for the kernel rule")
    from .conv_bwd import native_reason
    if node.op == "conv2d_weight_grad":
        return native_reason(node.op, a.type.shape, b.type.shape, node.attrs)
    return native_reason(node.op, node.output.type.shape, a.type.shape, node.attrs)


@dataclass
class Options:
    """Compiler options: target ``device`` and ``dtype``, TF32 and determinism, ``memory_reuse``, compiled in
    ``checks``, ``library`` ops routed to torch kernels, and the precision switches noted per field.

    Args:
        device: the target device, "cuda" by default.
        dtype: the float precision, "float32" by default.
        allow_tf32: the resolved TF32 setting (default False).
        deterministic: True means no split K (default False).
        hidden: test hooks passed to the kernel compiler (default empty dict).
        memory_reuse: True (default) frees values after their last reader and reuses dead buffers.
        checks: the compiled in check classes, a frozenset (default empty).
        sentinel_read: "call" (default) reads the flags before returning, "deferred" at a later call.
        library: ops the user asked to run through torch library kernels (default none).
        cublas: True lets float32 contractions run as a timed, verified cuBLAS call (default False).
        platform: "rocm" when the "cuda" device is an AMD GPU, "" otherwise (default).
        accept_ill_conditioned: True accepts float32 outputs within 4x of an independent float32 evaluation (default
            False).
        portable_tensor_cores: True runs half and TF32 dot products as exact tensor core blocks (default False).
        mixed: True keeps every value's declared dtype (default False).
        same_bits: True compiles every kernel in the cross vendor mode (default False).
        attention_lse: True (default) lets the attention forward also store its rows' log sum exp when the backward
            reads it.
        row_outputs: True (default) stores a row statistic in the kernel that reads the same rows.
    """

    device: str = "cuda"
    dtype: str = "float32"
    allow_tf32: bool = False   # resolved: None ("follow torch") is resolved by CompiledProgram
    deterministic: bool = False  # no split K; None ("follow torch") is resolved by CompiledProgram
    hidden: Dict[str, Any] = field(default_factory=dict)   # test hooks passed to the kernel compiler
    memory_reuse: bool = True   # free values after their last reader and reuse dead buffers (docs/MEMORY.md)
    checks: frozenset = frozenset()   # compiled in check classes (kernel/checks.py, compiler/checks.py)
    sentinel_read: str = "call"          # "call": read the flags before returning; "deferred": at a later call
    library: Tuple[str, ...] = ()   # ops the user asked to run through torch library kernels
    cublas: bool = False   # float32 contractions may run as a timed, verified cuBLAS call (kernel/library.py):
    #                        only when the program follows PyTorch's TF32 setting and is not deterministic
    platform: str = ""   # "rocm" when the "cuda" device is an AMD GPU (a ROCm build of torch, docs/ROCM.md)
    accept_ill_conditioned: bool = False   # end to end: accept float32 outputs within 4x of an independent float32 evaluation (TS782)
    portable_tensor_cores: bool = False   # half and TF32 dot products as exact tensor core blocks (kernel/tcexact.py)
    mixed: bool = False   # values keep their declared dtype: 16 bit ones in the working precision, wider ones in float32 islands (nominal_float)
    attention_lse: bool = True   # the attention forward also stores its rows' log sum exp when the backward reads it (request_lse)
    row_outputs: bool = True     # a row statistic is stored by the kernel that reads the same rows (Lowering._row_groups)
    same_bits: bool = False      # every kernel round once and order free too: the cross vendor mode (docs/CROSS_VENDOR.md)
    policy_invariant: bool = False   # one attention launch config per dtype, no split KV, deterministic (docs/ONPOLICY.md)

    def kernel_mode(self) -> Dict[str, Any]:
        """K.compile options of the cross vendor mode: round once math and order free row sums."""
        mode = {"math": "round_once", "order_free": True} if self.same_bits else {}
        if self.policy_invariant:
            # truestar.onpolicy: every row reduction sum is order free too. A tl.sum's tree follows the
            # block width and the layout, which follow the row length: a softmax written out (an
            # imported eager attention: matmul, softmax, matmul) sums a trainer row of T keys and a
            # step row of S keys in other trees, so the sampler's bits moved (Qwen3.5 attention,
            # the backlog; docs/ONPOLICY.md)
            mode["policy_invariant"] = True
            mode["order_free"] = True
        return mode

    @property
    def torch_dtype(self) -> torch.dtype:
        """The torch dtype named by ``dtype`` (for example "float32" gives torch.float32)."""
        return getattr(torch, self.dtype)

    @property
    def torch_device(self) -> torch.device:
        """The torch device these options run on; the Metal backend uses the MPS device."""
        # Metal kernels run on the MPS device's tensors
        return torch.device("mps" if self.device == "metal" else self.device)


@dataclass
class KernelSpec:
    """One fused kernel: what the runtime needs to launch it and to check it."""

    root: LV
    kernel: Any                 # kernel.ir.Kernel
    inputs: List[LV]            # in the order of kernel.inputs
    nodes: List[Node]           # IR nodes whose work is in this kernel
    plan_kind: str = ""
    # a kernel with several outputs (Lowering._output_groups): every stored value it writes, in the
    # order of kernel.outputs; ``root`` is the last one (the reader of the others, and the step's
    # position). None: the one output kernel of ``root``.
    roots: Optional[List[LV]] = None
    # the slot of a second output, each query row's log sum exp of an attention kernel (request_lse)
    lse_slot: Optional[int] = None
    # stored values with one value per row that this kernel also writes, after ``roots`` in the
    # kernel's outputs (Lowering._row_groups); the step then runs at ``pos`` (the last member's
    # position) and its region check covers ``check_nodes`` (the nodes of the outputs that are IR
    # values; a row output inside a longer reduction is checked with its reader, as before)
    rows: Optional[List[LV]] = None
    pos: Optional[float] = None
    check_nodes: Optional[List[Node]] = None


MULTI_OUTPUT_MAX = 8      # most outputs one fused kernel writes (an optimizer update writes 2 to 4)


class Lowering:
    """Lowers one program (or one region) and partitions it into steps. See ``build``."""

    def __init__(self, prog: Program, opts: Options, table: DimTable, path: str):
        self.prog = prog
        self.opts = opts
        self.table = table
        self.path = path
        # reductions a static compile would merge into one axis at some sizes of the declared ranges
        # but this one keeps apart (_reduce_runs): compile_dynamic's bitwise_static refuses them
        self.order_hazards: List[str] = []
        self.lvs: List[LV] = []
        self.vals: Dict[int, LV] = {}
        self.node_index: Dict[int, int] = {id(n): i for i, n in enumerate(prog.nodes)}
        self.nslots = 0
        self.vec_caps: Dict[int, set] = {}   # reader id -> 16 bit values it loads 4 wide (_same_width_loads)
        self._pos = 0.0
        self.events: List[Tuple[float, str, Any]] = []      # (position, kind, payload) for non kernel steps
        self.derived_params: List[Tuple[LV, torch.Tensor]] = []
        self.wide_derived: set = set()     # ids of the wide derived constants (derived): no islands
        self.adapters: List[LV] = []
        self._param_ids = {id(p) for p in prog.params}
        self.nominal = nominal_float(prog, opts)
        self._conv = convention_values(prog, opts)   # float64 by calling convention: no island
        self._cur_fdtype = opts.dtype   # float dtype of the values the node being lowered makes
        self.kernels: List[KernelSpec] = []
        self.marks: List[Tuple[int, LV, str, bool]] = []    # (rule start, operand, field, value before): undone when the rule fails
        self._body_pos = 0.0     # the position count after the inputs and params (lower_nodes)
        self.attention_scores: Dict[int, LV] = {}   # attention output (lowered value id): its scores
        self.lse_requests: Dict[int, int] = {}      # attention output id: slot asked for its log sum exp
        self.lse_made: set = set()                  # the slots a kernel does write (_fuse)
        self.wgrad_heads: set = set()               # group heads whose kernel also computes the weight gradient

    # ---- bookkeeping
    def tick(self) -> float:
        self._pos += 1.0
        return self._pos

    def slot(self) -> int:
        self.nslots += 1
        return self.nslots - 1

    def is_param(self, v: Value) -> bool:
        return id(v) in self._param_ids

    def shape_of(self, v: Value):
        return tuple(size_of(d) for d in v.type.shape)

    def fdtype_of(self, dtype: torch.dtype) -> str:
        return island_dtype(self.opts) if is_island(self.opts, self.nominal, dtype) else self.opts.dtype

    def value_fdtype(self, v: Value) -> str:
        """fdtype_of the value's declared dtype, except a float64 value by calling convention."""
        return self.opts.dtype if id(v) in self._conv else self.fdtype_of(v.type.dtype)

    def new(self, shape, kind, fn, args, heavy=False, node=None) -> LV:
        lv = LV(len(self.lvs), shape, kind, fn, args, heavy, node, pos=self.tick())
        lv.fdtype = self._cur_fdtype
        self.lvs.append(lv)
        return lv

    def leaf(self, v: Value, const=None) -> LV:
        lv = LV(len(self.lvs), self.shape_of_leaf(v), kind_of(v.type.dtype), leaf=True, value=v, const=const,
                pos=self.tick(), name=v.name)
        lv.fdtype = self.value_fdtype(v)
        lv.slot = self.slot()
        if lv.kind == "f":
            lv.kslot = lv.slot
        self.lvs.append(lv)
        self.vals[id(v)] = lv
        return lv

    def shape_of_leaf(self, v: Value):
        try:
            return self.shape_of(v)
        except NotLowerable:
            return None   # a zero sized dim: usable by non kernel steps only

    # ---- view fusion: reads at mapped indices that pass through inlined values
    def view_fusion_on(self) -> bool:
        """View fusion (2026-11-28) is on for CUDA programs. It lets a kernel read an inlined value
        at an index that is not its own: a ``cat`` operand, a ``slice``, ``reshape``, ``permute`` or
        ``expand`` of an elementwise value become index maps inside their reader instead of a stored
        tensor and a layout step, and a value stored only to round it to 16 bits is computed, and
        rounded, inside its reader. TRUESTAR_VIEW_FUSION=0 turns all of it off (the plan as before);
        =all also applies it on the CPU backend (tests of the lowering without a GPU). Off with
        compiled in checks: an overflow check sits on the 16 bit store it would remove."""
        v = os.environ.get("TRUESTAR_VIEW_FUSION", "1").strip().lower()
        if v in ("0", "off", "false", "no") or self.opts.checks:
            return False
        if v in ("all", "force"):
            return self.opts.device in ("cuda", "cpu")
        return self.opts.device == "cuda"

    # the parts that put a row reduction into a kernel with other work: the reduction's float32
    # bits then follow that kernel's Triton layout, not the layout of the kernel that computed it
    # alone, so the step's bits are no longer the unfused step's (measured 2026-11-28, below)
    REORDERING = ("reduce_inline", "rows", "rowonly")

    def _skip(self, part: str) -> bool:
        """Measurement hook: TRUESTAR_FUSE_SKIP names parts of view fusion and of the groupings to
        leave out (comma separated: cat, views, rnd, reduce_inline, reduce_same, reduce_vec, epi_round, rows, rows_same, rowonly_same, rowonly, rowpairs, pairs,
        redpairs, rowbundles, normfold, foldinline),
        to find which one a difference comes from (the program record key includes it).

        The parts in ``REORDERING`` are left out unless TRUESTAR_ROW_FUSION=1. Each computes a row
        reduction inside a kernel that also does other work: an RMSNorm forward that stores its
        mean of squares next to the normalized output (``rows``), an RMSNorm backward whose row sum
        is computed inside the kernel that reads it (``rowonly``), a value rounded inline into a
        kernel that reduces (``reduce_inline``; the float32 values of float32 loads only stay on by
        default, ``reduce_same``, _same_width_loads). Triton sums a block in the order of the register
        layout it picks for the whole kernel, so the same sum over the same row can come out in
        other float32 bits than in the kernel that computed it alone. Measured on the two block
        Llama step (bfloat16, AdamW, RTX 5070 Ti, gpu bisect of 2026-11-28): with these parts the
        norm weights' gradients differed in about half their entries (up to 4e-6 at a scale of
        5e-3) and so did the step from there on; without them every stored value and every output
        had the unfused step's bits, with every other part on. Each part is still checked
        against float64 when it is on."""
        v = os.environ.get("TRUESTAR_FUSE_SKIP", "")
        if v and part in {x.strip() for x in v.split(",")}:
            return True
        if part in self.REORDERING:
            return os.environ.get("TRUESTAR_ROW_FUSION", "0").strip().lower() not in ("1", "on", "true", "yes")
        return False

    def is_16bit(self, lv: LV) -> bool:
        return lv.kind == "f" and (lv.fdtype or self.opts.dtype) in ("bfloat16", "float16")

    def sd(self, lv: LV) -> frozenset:
        """The dims of ``lv`` that may be read at a strided or constant index (LV.sdims): every dim
        of a buffer (a leaf, a value that is always stored), what its rule recorded otherwise."""
        if lv.shape is None:
            return frozenset()
        if lv.leaf or lv.const is not None or (lv.force_mat and not lv.round_only):
            return frozenset(range(len(lv.shape)))
        return lv.sdims if lv.sdims is not None else frozenset()

    def pointwise(self, out: LV) -> LV:
        """Record that ``out`` reads every operand at its own index (elementwise rules): a strided
        read of it is a strided read of its operands, so the dims where all of them allow one are
        the dims where it does. A broadcast operand dim is read at 0 whatever the index."""
        n = len(out.shape)
        ok = set(range(n))
        for a in out.args:
            if a.const is not None or a.shape is None:
                continue
            sa, off = self.sd(a), n - len(a.shape)
            for k in range(len(a.shape)):
                if a.shape[k] == 1 and out.shape[off + k] != 1:
                    continue
                if k not in sa:
                    ok.discard(off + k)
        out.sdims = frozenset(ok)
        return out

    def keep_rounding(self, lv: LV) -> None:
        """``lv`` used to be stored before its reader (a cat operand, the input of a layout step) and
        is now computed inside it: a 16 bit value is rounded there (kernel IR ``rnd``), so the reader
        uses the number the buffer held and the result keeps its bits. A negation or an absolute
        value of a stored 16 bit tensor is exact and needs no rounding."""
        if lv.leaf or lv.const is not None or not self.is_16bit(lv):
            return
        if lv.node is not None and lv.node.op in ("neg", "abs") and len(lv.args) == 1 and lv.args[0].leaf \
                and self.is_16bit(lv.args[0]) \
                and (lv.args[0].fdtype or self.opts.dtype) == (lv.fdtype or self.opts.dtype):
            return
        if not lv.rnd_inline:
            lv.rnd_inline = True
            self.marks.append((len(self.lvs), lv, "rnd_inline", False))

    def masked_operand(self, v: Value, dims: Sequence[int]) -> LV:
        """Operand of a rule that reads it at shifted indices along ``dims`` and never uses what a
        read outside the tensor gives (``cat`` selects each piece only where its index is valid).
        With view fusion an elementwise chain over stored values need not be stored for that: the
        shifted read passes through it to its operands. Otherwise as ``strided_operand``."""
        lv = self.operand(v)
        if lv.kind != "f":
            raise NotLowerable("a shifted read needs a float input")
        if self.view_fusion_on() and not lv.leaf and not lv.force_mat and lv.sdims is not None \
                and set(dims) <= self.sd(lv) and (lv.fdtype or self.opts.dtype) != "float64" \
                and not self._skip("cat"):
            self.keep_rounding(lv)
            return lv
        return self.strided_operand(v)

    def strided_operand(self, v: Value) -> LV:
        """Operand of a convolution or pooling rule. It is read at strided indices with a pad value,
        which only a buffer can serve, so it is materialized (its own producer then takes any
        elementwise chain as an epilogue)."""
        lv = self.operand(v)
        if lv.kind != "f":
            raise NotLowerable("convolution and pooling need a float input")
        if not lv.leaf and not lv.force_mat:
            lv.force_mat = True
            self.marks.append((len(self.lvs), lv, "force_mat", False))
        elif lv.round_only:          # stored for the strided read now, not only to round
            lv.round_only = False
            self.marks.append((len(self.lvs), lv, "round_only", True))
        return lv

    def derived(self, name: str, data: torch.Tensor, wide: bool = False) -> LV:
        """A constant computed at compile time from params (float64 in, working dtype at run time).
        wide: stored as float64 holding the working dtype's values exactly (each value rounded to
        the working dtype, then widened back: runtime.build_plan), for a kernel that reads its
        operand widened anyway (the CPU conv weight blocks of conv_rules._cpu_weight_blocks)."""
        lv = LV(len(self.lvs), tuple(int(s) for s in data.shape), "f", leaf=True, pos=self.tick(), name=name)
        lv.fdtype = "float64" if wide else self.opts.dtype
        if wide:
            self.wide_derived.add(lv.id)
        lv.slot = lv.kslot = self.slot()
        self.lvs.append(lv)
        self.derived_params.append((lv, data))
        return lv

    def operand(self, v: Value) -> LV:
        """Lowered value of an IR value, for use inside a kernel expression."""
        lv = self.vals[id(v)]
        if lv.shape is None:
            raise NotLowerable(f"{v.ref} has a zero sized dim")
        return lv

    def need(self, v: Value, true_typed: bool = True) -> int:
        """Slot of ``v`` as a real tensor, for a reader that is not a kernel. Forces materialization."""
        lv = self.vals[id(v)]
        if lv.leaf:
            return lv.slot
        lv.must_mat = True
        # the step being built is placed after this count (its handler ticks after its needs), so a
        # kernel at a position up to it runs before the step (_output_groups)
        lv.need_pos = min(lv.need_pos, self._pos)
        if lv.kind == "f" or true_typed:
            lv.need_true = lv.need_true or lv.kind != "f"
            if lv.slot is None:
                lv.slot = self.slot()
            return lv.slot
        if lv.kslot is None:
            lv.kslot = self.slot()
        return lv.kslot

    def kernel_slot(self, lv: LV) -> int:
        """Slot of the form of ``lv`` that kernels load (a float tensor)."""
        if lv.kslot is None:
            if lv.leaf:                      # bool or int leaf: one cast step, shared by every kernel
                lv.kslot = self.slot()
                self.adapters.append(lv)
            elif lv.kind == "f":
                if lv.slot is None:
                    lv.slot = self.slot()
                lv.kslot = lv.slot
            else:
                lv.kslot = self.slot()
        return lv.kslot

    # ---- kernel construction
    def buffer(self, lv: LV):
        dtype = "float32" if lv.kind == "i" else (lv.fdtype or self.opts.dtype) if lv.kind == "f" else self.opts.dtype
        # a 16 bit value read in float32 sized vectors by the kernel being built (_same_width_loads)
        vec = 4 if lv.id in self.__dict__.get("_kernel_caps", ()) else 0
        return K.Buffer(f"b{lv.id}", lv.shape or (1,), dtype, vec)   # a scalar is loaded as one element

    def _caps_of(self, roots) -> set:
        caps = self.__dict__.get("vec_caps") or {}
        out: set = set()
        for r in roots:
            out |= caps.get(r.id, set())
        return out

    def expr(self, lv: LV, idx, mat, root: LV, pad=None, memo: Optional[Dict] = None):
        """Expression of ``lv`` at ``idx``. ``pad`` is for strided reads (convolution and pooling):
        the value read where a strided index falls outside the tensor. Only a buffer can be read
        that way, so the reader's rule marks its operand ``force_mat``.

        ``memo``: the expressions already built in this kernel, keyed by (value id, index, pad). One
        top level call (``memo`` None) builds one kernel's expression with fixed ``mat`` and ``root``,
        so a value read twice at the same index is the same expression, and it is built once: a
        shared subexpression read by both sides of a where() used to be rebuilt per reader, so a
        chain of n such steps built 2^n nodes (the QAT binary search exponent scan, 19 GB). The
        result is equal (kernel IR expressions compare by structure), so the kernels are the same."""
        if memo is None:
            memo = {}
        key = (lv.id, tuple(idx), pad)
        hit = memo.get(key)
        if hit is not None:
            return hit
        e = self._expr(lv, idx, mat, root, pad, memo)
        memo[key] = e
        return e

    def _expr(self, lv: LV, idx, mat, root: LV, pad, memo: Dict):
        if lv.const is not None:
            return kir.Const(bool(lv.const) if lv.kind == "b" else float(lv.const))
        if lv.leaf or (lv.id in mat and lv is not root):
            e = kir.Load(self.buffer(lv), tuple(idx) if lv.shape else (0,), pad)
            return K.ne(e, 0.0) if lv.kind == "b" else e
        strided = any(isinstance(a, kir.Strided) for a in idx)
        if (pad is not None or strided) and lv.sdims is None:
            raise kir.IRError(f"internal: a strided read of {self.kernel_name(lv)}, which is not a buffer")
        # a strided read of a value that hands its index on (LV.sdims): its operands are read there,
        # with the same value outside (only a load of a buffer at a strided index uses it)
        below = pad if strided else None
        e = kir.as_expr(lv.fn(tuple(idx), lambda a, ix, pad=None: self.expr(a, ix, mat, root,
                                                                           below if pad is None else pad,
                                                                           memo)))
        if lv is not root:
            if lv.rnd_inline:
                e = kir.rnd(e, lv.fdtype or self.opts.dtype)     # the rounding its store used to do
            else:
                e = self._as_stored(lv, e)
        return e

    def _as_stored(self, lv: LV, e):
        """e, the expression of a float value inlined into another value's kernel, with the bits the
        value has when it is stored. The fusion pass relies on the two being equal (a scalar with one
        reader is inlined, the same scalar with two readers is stored, and both programs must give the
        same result). In a Triton kernel they are: a float32 kernel computes every value in float32.
        In a numba kernel they were not: a float32 load times a Python float literal, a division
        helper's result and a reduction's accumulator are float64 there, so an inlined float32 value
        stayed a float64 register value that no store ever rounded. On the CPU it is rounded here, once,
        where the store would have rounded it (round32, the identity in the float64 reference).
        float32 values only: a float64 island is float64 in the register and in the buffer, and a
        16 bit value is stored through float32 and rounded outside the kernel (kernel/compiler.py
        _run_cpu), which no numba expression reproduces."""
        if self.opts.device != "cpu" or lv.kind != "f" or (lv.fdtype or self.opts.dtype) != "float32":
            return e
        if isinstance(e, kir.Unary) and e.op == "round32":
            return e                  # a copy of a value that is rounded already (a cast)
        if isinstance(e, kir.Load) and e.buffer.dtype == "float32":
            return e                  # a float32 load is a float32 value
        return kir.round32(e)

    def kernel_for(self, root: LV, mat) -> Any:
        self._kernel_caps = self._caps_of([root])
        try:
            return self._kernel_for(root, mat)
        finally:
            self._kernel_caps = set()

    def _kernel_for(self, root: LV, mat) -> Any:
        axes = tuple(K.axis(f"o{root.id}_{k}", s) for k, s in enumerate(root.shape))
        e = self.expr(root, axes, mat, root)
        if root.kind == "b":
            e = K.where(e, 1.0, 0.0)
        if not axes:   # a scalar is computed as one element; the runtime drops the unit dim
            axes = (K.axis(f"o{root.id}_unit", 1),)
        dt = (root.fdtype or self.opts.dtype) if root.kind == "f" else self.opts.dtype
        return _with_rules(K.kernel(self.kernel_name(root), [K.output(f"o{root.id}", axes, e, dt)]))

    def kernel_for_group(self, roots: Sequence[LV], stored, rows: Sequence[LV] = ()) -> Any:
        """One kernel writing every root of a group, with the capabilities of its roots and rows."""
        self._kernel_caps = self._caps_of(list(roots) + list(rows))
        try:
            return self._kernel_for_group(roots, stored, rows)
        finally:
            self._kernel_caps = set()

    def _kernel_for_group(self, roots: Sequence[LV], stored, rows: Sequence[LV] = ()) -> Any:
        """One kernel that writes every value of ``roots`` (``_output_groups``; the head last).
        ``stored``: the stored values outside the group, the only ones loaded. The outputs share one
        set of axes, and a member read by another member is its expression there, not a load, so the
        backend computes it once and both stores it and uses it. ``rows``: values with one entry per
        row that the kernel also stores (``_row_groups``), over the head's axes without the last
        (plus a unit axis for a kept dim)."""
        head = roots[-1]
        axes = tuple(K.axis(f"o{head.id}_{k}", s) for k, s in enumerate(head.shape))
        # scalars (the monitor's flag and sum of one length, _reduction_pairs) are computed as one
        # element over a unit axis, as kernel_for writes a scalar: the same tile program
        oaxes = axes or (K.axis(f"o{head.id}_unit", 1),)
        outs = []
        for r in roots:
            e = self.expr(r, axes, stored, r)
            if r.kind == "b":           # a bool is stored as 0 or 1 in the working dtype (kernel_for)
                e = K.where(e, 1.0, 0.0)
            outs.append(K.output(f"o{r.id}", oaxes, e, (r.fdtype or self.opts.dtype) if r.kind == "f" else self.opts.dtype))
        for h in rows:
            # without the last dim, or without the last two (a sum over a channel's pixels next
            # to an output over [B, C, H, W], _split_rows), then unit axes for kept dims
            d = row_drop(head.shape, h.shape) or 1
            units = tuple(K.axis(f"o{h.id}_unit" + (str(j) if j else ""), 1)
                          for j in range(len(h.shape) - (len(axes) - d)))
            hax = axes[:-d] + units
            e = self.expr(h, hax, stored, h)
            if h.kind == "b":
                e = K.where(e, 1.0, 0.0)
            outs.append(K.output(f"o{h.id}", hax, e, (h.fdtype or self.opts.dtype) if h.kind == "f" else self.opts.dtype))
        return _with_rules(K.kernel(self.kernel_name(head), outs))

    def kernel_name(self, root: LV) -> str:
        out = root.node.output.name if root.node is not None else root.name
        return f"{self.path}:%{out}" + ("" if root.value is not None else f".step{root.id}")

    def inlined(self, root: LV, mat) -> List[LV]:
        """Lowered values inlined into root's kernel, nearest first."""
        out, seen, frontier = [], {root.id}, [root]
        while frontier:
            nxt = []
            for t in frontier:
                for a in t.args:
                    if a.id in seen or a.leaf or a.id in mat:
                        continue
                    seen.add(a.id)
                    out.append(a)
                    nxt.append(a)
            frontier = nxt
        return out

    def _nested_heavy(self, root: LV, mat) -> Optional[LV]:
        """CPU rule: the nearest inlined value that the loop nest would recompute, or None. That is a
        reduction under another reduction, or anything under a matrix product (the product's loop
        would redo it for every output column)."""
        frontier, seen = [(root, root.heavy, root.contract)], {root.id}
        while frontier:
            nxt = []
            for t, under, product in frontier:
                for a in t.args:
                    if a.id in seen or a.leaf or a.id in mat:
                        continue
                    seen.add(a.id)
                    if product or (a.heavy and under):
                        return a
                    nxt.append((a, under or a.heavy, product or a.contract))
            frontier = nxt
        return None

    def reject(self, root: LV, mat, pick: bool = True) -> Optional[Tuple[str, Optional[LV]]]:
        """None when root's fused kernel is accepted, else (reason, value to materialize or None).

        The kernel, and so the verdict and the split point, depend only on root and the values
        inlined into it, so a verdict is kept per (root, inlined set): the fusion pass re-checks
        every stored value after each split, and ResNet-18's training step (754 kernels) built
        200 000 kernels to check, 200 s of its compile."""
        memo = self.__dict__.get("_verdicts")
        if memo is None:          # outside fuse (values are still being lowered, ids are reused)
            return self._reject(root, mat, pick)
        key = (root.id, pick, frozenset(m.id for m in self.inlined(root, mat)))
        if key in memo:
            return memo[key]
        out = self._reject(root, mat, pick)
        memo[key] = out
        return out

    def _reject(self, root: LV, mat, pick: bool = True) -> Optional[Tuple[str, Optional[LV]]]:
        try:
            k = self.kernel_for(root, mat)
        except kir.IRError as e:
            prods = self.inlined(root, mat)
            return str(e), (prods[0] if prods else None)
        if self.opts.device == "cpu":
            bad = self._nested_heavy(root, mat)
            return None if bad is None else ("the CPU loop nest would recompute an inlined value", bad)
        try:
            gpu_plan(kir.canonicalize(k)[0], fused=self.opts.device == "cuda")
            return None
        except Unschedulable as e:
            return str(e), (self._split_point(root, mat) if pick else None)

    def _unmaterialize(self, mat, required):
        """Undo split points the greedy pass above no longer needs. A split point is chosen while
        other values are still inlined; a value materialized later can make an earlier one
        unnecessary (a batch norm's gamma gradient sum read g * xhat through the forward
        convolution until xhat itself was stored, so g * xhat stayed a kernel of its own: a write
        and a read of the activation's size per batch norm). A value leaves the set when exactly
        one kernel would then inline it and that kernel still fits a loop shape; only elementwise
        values over stored inputs. float32 programs
        only: there an inlined value is the same float32 number as the stored one (a Triton kernel
        computes in float32; a numba kernel rounds an inlined value where its store would be,
        _as_stored), so the result does not change by a bit."""
        if self.opts.dtype != "float32":
            return mat
        mat = set(mat)
        for lid in sorted(mat - required, reverse=True):
            lv = self.lvs[lid]
            if lv.fdtype not in (None, "float32") or lv.kind != "f" or lv.heavy:
                continue        # a reduction stays stored: inlined into a smaller reduction it runs in fewer programs
            trial = mat - {lid}
            if any(m.heavy for m in self.inlined(lv, trial)):
                continue        # it would pull a reduction or a product into its reader (measured: a
                                # matmul pulled into a relu backward epilogue ran 40x slower)
            readers = [r for r in trial if any(m.id == lid for m in self.inlined(self.lvs[r], trial))]
            if len(readers) == 1 and self.accepts(self.lvs[readers[0]], trial):
                mat = trial
        return mat

    def _inline_rounded(self, mat):
        """Compute stored elementwise values of a mixed precision program inside their readers
        (view fusion, GPU). The passes above store a 16 bit value whenever two kernels read it, and
        whenever the model casts across an island boundary, because a kernel computes in float32
        and only a store rounds to 16 bits (``_keeps_rounding``, ``_cast_rule``). The kernel IR's
        ``rnd`` does that rounding inside a kernel, so such a value can be an expression of its
        reader and still be the number its buffer held: the plan computes the same bits with one
        kernel, one write and one read less per value.

        A value leaves the stored set when

        * it is elementwise over stored values (no reduction, no product inside), a float of 16
          bits or of the float32 island dtype, not read by a step that is not a kernel and not
          stored for a strided read;
        * no reader is a contraction or an attention (a prologue inside a tile loop is computed
          again for every output tile), and every reader's kernel still fits a loop shape;
        * it has one reader, or computing it again in each reader moves no more bytes than storing
          it once and loading it in each (``_repeat_cost``): SwiGLU's ``silu(gate)`` is read by the
          product and by the backward, which then both load ``gate``.

        A 16 bit value is marked ``rnd_inline`` (``expr`` rounds it where it is inlined); a float32
        island value needs nothing: inline it is the float32 number the buffer held (launches run
        with contraction of a * b + c off, triton_backend._no_fusion)."""
        if not self.view_fusion_on() or not getattr(self.opts, "mixed", False) \
                or self.opts.dtype not in ("bfloat16", "float16") or self._skip("rnd"):
            return mat
        mat = set(mat)
        self._verdicts = {}
        users: Dict[int, List[LV]] = {}
        for t in self.lvs:
            for a in t.args:
                users.setdefault(a.id, []).append(t)

        def kernel_readers(lv: LV, stored) -> List[LV]:
            """The stored values whose kernels would inline ``lv`` (the roots above it)."""
            out, seen, frontier = [], {lv.id}, [lv]
            while frontier:
                t = frontier.pop()
                for u in users.get(t.id, ()):
                    if u.id in seen:
                        continue
                    seen.add(u.id)
                    if u.id in stored:
                        out.append(u)
                    else:
                        frontier.append(u)
            return sorted(out, key=lambda r: r.id)

        for lid in sorted(mat, reverse=True):
            lv = self.lvs[lid]
            if lv.leaf or lv.kind != "f" or lv.heavy or lv.contract or lv.must_mat or not lv.shape \
                    or (lv.force_mat and not lv.round_only) or lv.sdims is None:
                continue
            if (lv.fdtype or self.opts.dtype) not in ("bfloat16", "float16", "float32"):
                continue
            trial = mat - {lid}
            sub = self.inlined(lv, trial)
            if len(sub) > 16 or any(m.heavy or m.contract for m in sub):
                continue
            readers = kernel_readers(lv, trial)
            if not readers:
                continue
            if any(r.contract or (r.fdtype or self.opts.dtype) == "float64"
                   or any(m.contract for m in self.inlined(r, trial)) for r in readers):
                continue
            if len(readers) > 1 and not self._repeat_cost(lv, readers, trial):
                continue
            caps = None
            if self._skip("reduce_inline") and any(r.heavy or any(m.heavy for m in self.inlined(r, trial))
                                                   for r in readers) \
                    and (self._skip("reduce_same") or (caps := self._same_width_loads(lv, readers, mat, trial)) is None):
                continue
            was = lv.rnd_inline
            lv.rnd_inline = was or self.is_16bit(lv)
            if all(self.accepts(r, trial) for r in readers):
                mat = trial
                if caps:
                    for r in readers:
                        self.vec_caps.setdefault(r.id, set()).update(caps)
            else:
                lv.rnd_inline = was
            self._verdicts = {}
        # a 16 bit product stored only to round it, whose one reader is an elementwise value of its
        # shape (the encoder layer's ``d_add_6 = d_add_5 + float32(dW1 product)``): that reader
        # becomes the product's epilogue, the accumulator rounded to 16 bits there (rnd) as its
        # store did (``epi_round``)
        if not self._skip("epi_round"):
            for lid in sorted(mat, reverse=True):
                lv = self.lvs[lid]
                if not (lv.contract and lv.round_only and lv.force_mat and not lv.must_mat and self.is_16bit(lv)):
                    continue
                trial = mat - {lid}
                readers = kernel_readers(lv, trial)
                if len(readers) != 1:
                    continue
                r = readers[0]
                if r.heavy or r.contract or r.kind != "f" or tuple(r.shape or ()) != tuple(lv.shape) \
                        or (r.fdtype or self.opts.dtype) not in ("float32",) \
                        or any(m.contract and m is not lv for m in self.inlined(r, trial)) \
                        or any(m.heavy and not m.contract for m in self.inlined(r, trial)):
                    continue
                was = lv.rnd_inline
                lv.rnd_inline = True
                if self.accepts(r, trial):
                    mat = trial
                else:
                    lv.rnd_inline = was
                self._verdicts = {}
        return mat

    def _same_width_loads(self, lv: LV, readers: List[LV], mat, trial) -> Optional[set]:
        """None when ``lv`` may not join its reducing readers on this rule, else the ids of the 16
        bit values it loads (each then read in vectors of 4 elements there, below). True when every load ``lv`` brings into a kernel that reduces has the element width of
        ``lv``'s own store: a float32 value computed from float32 values only (broadcast scalars
        aside). Such a value inlined into its reducing reader leaves that reader's loads as wide as
        the load of the stored value they replace, so Triton gives the reduction the register
        layout, and the order of its sums, of the kernel that read the stored value: the step keeps
        its bits (measured on the encoder layer and Llama steps, tests/test_reduce_same_width.py).
        A 16 bit or integer load next to it (a residual add of a 16 bit product, cast up) makes
        Triton vectorize that load wider and lay the whole block out for it, and the same sum then
        comes out in other float32 bits; that fusion stays behind TRUESTAR_ROW_FUSION=1. No reader
        may come to compute a reduction again that it did not compute before, and no load may be a
        reduction's result (a matrix product's is fine): the row grouping (_row_groups) computes a row statistic inside the
        kernel that reads it, and a LayerNorm's row statistics recomputed inside a column sum came
        out in that kernel's layout (measured, tel step).

        A 16 bit load is allowed where the block's layout can still be the float32 one: ``lv`` is
        elementwise over values of its own shape, read at the reader's own index, each reader
        reduces over the last dim (a row reduction, or a row program over ``lv``'s shape), and the
        reader loads nothing narrower than float32 itself. Such a buffer is then loaded in vectors
        of 4 elements (ir.Buffer.vec, the Triton backend's max_contiguous on the lanes), the vector
        a float32 load gets, so Triton lays the block out as for the float32 loads (the residual
        add of the encoder layer's 16 bit products into its LayerNorm statistics)."""
        mine = self._bytes_per(lv, lv)
        if lv.kind != "f" or mine != 4:
            return None
        for r in readers:
            had = {m.id for m in self.inlined(r, mat) if m.heavy}
            if any(m.heavy and m.id not in had for m in self.inlined(r, trial)):
                return None
        narrow: set = set()
        members = [lv] + self.inlined(lv, trial)
        for m in members:
            for a in m.args:
                if a.const is None and (a.leaf or a.id in trial):
                    w = self._bytes_per(a, lv)
                    if a.heavy and not a.contract:     # a reduction's result (a product's is a buffer)
                        return None
                    if w and w != mine:
                        if w != 2 or a.kind != "f" or a.shape != lv.shape:
                            return None
                        narrow.add(a.id)
        if narrow:
            if self._skip("reduce_vec") or self.opts.device != "cuda" or not lv.shape \
                    or any(m.shape != lv.shape for m in members):
                return None
            for r in readers:
                if not r.shape or tuple(r.shape[:-1]) != tuple(lv.shape[:-1]):
                    return None
                if any(self._bytes_per(self.lvs[i], lv) not in (0, mine) for i in self._reads(r, mat)):
                    return None
        return narrow

    def _repeat_cost(self, lv: LV, readers: List[LV], mat) -> bool:
        """True when computing ``lv`` again in each of ``readers`` moves no more bytes than storing
        it once and loading it in each: per reader, the loads of its operands that reader does not
        make already, against one write and one read per reader of its own size. At most 8 ops over
        at most 4 stored operands."""
        members = [lv] + self.inlined(lv, mat)
        if len(members) > 8:
            return False
        ops = {a.id: a for m in members for a in m.args if a.const is None and (a.leaf or a.id in mat)}
        if len(ops) > 4:
            return False
        own = self._bytes_per(lv, lv)
        store = own * (1 + len(readers))
        again = 0
        for r in readers:
            have = self._reads(r, mat | {lv.id})
            again += sum(self._bytes_per(a, lv) for a in ops.values() if a.id not in have)
        return again <= store

    def _bytes_per(self, x: LV, like: LV) -> int:
        """Bytes per element of ``like`` that reading ``x`` costs: a broadcast scalar costs nothing."""
        if x.const is not None or not x.shape or all(s == 1 for s in x.shape):
            return 0
        if x.kind != "f":
            return 1
        return {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}.get(x.fdtype or self.opts.dtype, 4)

    def _reads(self, root: LV, mat) -> set:
        """Ids of the stored values (leaves and materialized values) root's kernel loads."""
        out = set()
        for m in [root] + self.inlined(root, mat):
            for a in m.args:
                if a.const is None and (a.leaf or a.id in mat):
                    out.add(a.id)
        return out

    _BITS = {"float16": 16, "bfloat16": 16, "float32": 32, "float64": 64}

    def _keeps_rounding(self, lv: LV, readers: List[LV]) -> bool:
        """A value computed again inside its readers gives what storing it gives only when the
        readers' arithmetic is at least as wide as its storage: kernels compute in float32 whatever
        they store (16 bit and bool outputs included), so a 16 bit value inlined into its readers
        would skip its rounding to 16 bits; a float64 island value needs float64 readers."""
        if lv.kind == "b":
            return True
        if lv.kind != "f":
            return False
        mine = self._BITS.get(lv.fdtype or self.opts.dtype, 0)
        if mine < 32:
            return False
        return all(mine <= 32 or (r.kind == "f" and self._BITS.get(r.fdtype or self.opts.dtype, 0) >= mine)
                   for r in readers)

    def _fold_inline(self, lv: LV, readers: List[LV], mat) -> bool:
        """A shared elementwise value whose readers are one stored value D of its shape and first
        stage sums over the last two dims of that shape: the readers of a batch norm backward that
        _split_rows writes from one row program (the relu backward ``where(x > 0, g, 0)`` read by
        the input gradient and by the bias and weight gradient first stages). Not stored: the row
        program computes it from the loads of its operands, once in the sums and once in D
        (_split_outputs), as each would compute it inlined. A float32 value or a mask only: inlined it is the float32
        number or the flag its buffer held (_keeps_rounding).
        TRUESTAR_FUSE_SKIP=normfold stores it as before. When the row program does not form after
        all, each reader computes the value itself: the same bits, one load more per reader.
        TRUESTAR_FUSE_SKIP=foldinline stores it and keeps the row program."""
        if not self.row_outputs_on() or self._skip("normfold") or self._skip("foldinline") \
                or self.opts.device != "cuda":
            return False
        if lv.leaf or lv.kind not in "fb" or lv.heavy or lv.contract or lv.must_mat or lv.force_mat \
                or lv.shape is None or len(lv.shape) < 3:
            return False
        if (lv.kind == "f" and (lv.fdtype or self.opts.dtype) != "float32") or (lv.kind == "b" and lv.need_true):
            return False        # a float32 value or a mask (the relu mask x > 0 the value reads)
        if any(m.heavy or m.contract for m in self.inlined(lv, mat)):
            return False
        heads = [r for r in readers if r.value is not None]
        parts = [r for r in readers if r.value is None]
        if len(heads) != 1 or not parts:
            return False
        d = heads[0]
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        if d.kind != "f" or d.shape is None or tuple(d.shape) != tuple(lv.shape) or d.id in finals \
                or d.heavy or d.contract:
            return False
        if not all(r.kind == "f" and row_drop(d.shape, r.shape) == 2 and r.heavy for r in parts):
            return False
        return self._keeps_rounding(lv, readers)

    def _recomputable(self, lv: LV, readers: List[LV], mat) -> bool:
        """The one rule for computing a shared elementwise value again in each of its readers
        instead of storing it: the value keeps its rounding there (_keeps_rounding, the 16 bit
        guard), and either it is cheap (_recomputable_cheap) or recomputing moves fewer bytes in a
        mixed precision program (_recomputable_mixed)."""
        if not self._keeps_rounding(lv, readers):
            return False
        return self._recomputable_cheap(lv, readers, mat) or self._recomputable_mixed(lv, readers, mat)

    def _recomputable_mixed(self, lv: LV, readers: List[LV], mat) -> bool:
        """An elementwise value over stored values (no reduction, no product), read by several
        kernels: each reader computes it itself when that moves fewer bytes than storing it once and
        reading it in every reader. Storing costs one write and one read per reader of its own size;
        recomputing costs, per reader, the loads of its operands that reader does not load already.
        A mixed precision gradient cast up to float32 and read by the optimizer update, the gradient
        norm and the non finite check is read as its 16 bit self three times (one cast kernel and
        three float32 reads before); a float16 step's new momentum, read by the overflow skip of the
        momentum and by the param update, is recomputed from the 16 bit gradient and the old
        momentum both already read there. Every reader computes the same elementwise expression
        from the same stored operands, and each kernel is checked against float64 as before."""
        if not getattr(self.opts, "mixed", False):
            return False        # mixed precision programs only (measured there, docs/TRAINING.md)
        if lv.heavy or lv.must_mat or lv.force_mat or lv.leaf or lv.contract:
            return False
        members = self.inlined(lv, mat)
        if len(members) > 8 or any(m.heavy or m.contract or m.force_mat for m in members):
            return False
        # the storage width against the readers' arithmetic is checked by _keeps_rounding
        if self._bytes_per(lv, lv) == 0:
            return True         # a broadcast scalar or mask (SGD's first step test): computed where read
        ops = [a for m in [lv] + members for a in m.args if a.const is None and (a.leaf or a.id in mat)]
        if len({a.id for a in ops}) > 4:
            return False
        own = self._bytes_per(lv, lv)
        store = own * (1 + len(readers))
        recompute = 0
        for root in readers:
            have = self._reads(root, mat | {lv.id})
            recompute += sum(self._bytes_per(a, lv) for a in {a.id: a for a in ops}.values() if a.id not in have)
        return recompute < store

    def accepts(self, root: LV, mat) -> bool:
        return self.reject(root, mat, pick=False) is None

    def _split_point(self, root: LV, mat) -> Optional[LV]:
        """What to materialize when root's fused kernel fits no loop shape: the nearest reduction
        producer, or better the top of the elementwise chain that reads it, so that the chain becomes
        the producer's epilogue (computed once) and not the reader's prologue."""
        parent: Dict[int, LV] = {}
        order, seen, frontier = [], {root.id}, [root]
        while frontier:
            nxt = []
            for t in frontier:
                for a in t.args:
                    if a.id in seen or a.leaf or a.id in mat:
                        continue
                    seen.add(a.id)
                    parent[a.id] = t
                    order.append(a)
                    nxt.append(a)
            frontier = nxt
        heavy = [p for p in order if p.heavy]
        if not heavy:
            return order[0] if order else None
        for prod in heavy:
            path = [prod]
            while parent[path[-1].id] is not root:
                path.append(parent[path[-1].id])
            for cand in reversed(path):          # highest first: the longest epilogue that still fits
                if self.accepts(cand, mat | {cand.id}):
                    return cand
        return heavy[0]

    def standalone_ok(self, first: int) -> Optional[str]:
        """Check that every lowered value made since ``first`` is a valid kernel on its own."""
        everything = {lv.id for lv in self.lvs}
        for lv in self.lvs[first:]:
            if lv.leaf:
                continue
            try:
                bad = self.reject(lv, everything, pick=False)
            except (NotLowerable, kir.IRError) as e:
                return str(e)
            if bad is not None:
                return bad[0]
        return None

    # ---- the pass
    def lower_nodes(self, handlers) -> None:
        """Walk the nodes once. ``handlers`` builds the non kernel steps (see compiler.runtime)."""
        prog = self.prog
        for v in prog.inputs:
            self.leaf(v)
        for p in prog.params:
            data = prog.param_data[p.name]
            const = None
            if data.dim() == 0 and data.dtype != torch.bool:
                const = data.item()
                if data.dtype.is_floating_point:
                    from .runtime import const_dtype, saturate_scalar
                    const = saturate_scalar(const, const_dtype(self.opts, p.type.dtype))
            elif data.dim() == 0:
                const = bool(data.item())
            self.leaf(p, const)
        self._body_pos = self._pos
        for node in prog.nodes:
            self._lower_node(node, handlers)
        for v in prog.outputs:
            self.need(v)

    def islands(self) -> List[LV]:
        """Values kept in the island dtype (float32 inside a 16 bit program, float64 inside a float32
        program): the mixed precision islands."""
        isl = island_dtype(self.opts)
        return [lv for lv in self.lvs if lv.kind == "f" and isl is not None and lv.fdtype == isl
                and (lv.value is not None or lv.leaf) and lv.id not in self.wide_derived]

    def _lower_node(self, node: Node, handlers) -> None:
        op = node.op
        kinds = [kind_of(o.type.dtype) for o in node.outputs]
        out_f = [o for o in node.outputs if o.type.dtype.is_floating_point]
        self._cur_fdtype = self.value_fdtype(out_f[0]) if out_f else self.opts.dtype
        if op in CONTROL_OPS:
            try:
                handlers.control(self, node)
            except NotLowerable as e:
                handlers.fallback(self, node, f"control flow region not compiled: {e}")
            return
        if op in KERNEL_FIRST_OPS and op in RULES and kinds[0] == "f" and len(node.outputs) == 1 \
                and os.environ.get("TRUESTAR_KERNEL_CAT", "1") != "0" and self._try_rule(node) is None:
            return
        if op in VIEW_RULES and kinds[0] == "f" and len(node.outputs) == 1 and self._view_wanted(node) \
                and self._try_rule(node, VIEW_RULES) is None:
            return
        if op in LAYOUT_OPS:
            in_kinds = {kind_of(x.type.dtype) for x in node.inputs if x is not None and x.type.rank > 0}
            if op != "cat" or len(in_kinds) <= 1:
                handlers.layout(self, node)
                return
            handlers.fallback(self, node, "cat of mixed dtypes")
            return
        if op in CREATE_OPS:
            handlers.create(self, node)
            return
        if op in HOST_OPS:
            handlers.host(self, node)
            return
        if op in INT_RESULT_OPS and hasattr(handlers, "int_device") and all(k in "ib" for k in kinds)                 and node.inputs[0] is not None and node.inputs[0].type.rank > 0:
            handlers.int_device(self, node)
            return
        if op in ("random", "random_batched") and hasattr(handlers, "random"):
            handlers.random(self, node)
            return
        if op in LIBRARY_OPS and op in handlers.library_ops and (op in self.opts.library or op not in RULES):
            handlers.library(self, node)
            return
        if op in CONV_GRAD_OPS and hasattr(handlers, "conv_grad") and kinds[0] == "f" \
                and conv_grad_native(node, self.opts) is None:
            handlers.conv_grad(self, node)
            return
        if op in INDEX_OPS and hasattr(handlers, "index") and node.inputs[0] is not None                 and node.inputs[0].type.rank > 0:
            handlers.index(self, node)
            return
        if op == "pad" and hasattr(handlers, "int_device") and kinds[0] in "ib" and node.inputs[0] is not None                 and kind_of(node.inputs[0].type.dtype) != "f":
            # a bool or integer pad (Gemma 3's image block ids and their mask): the pad rule reads a float
            # buffer, so it runs on the device by the reference implementation, checked exactly
            handlers.int_device(self, node)
            return
        if op in BOOL_ARITH_OPS and hasattr(handlers, "int_device") and kinds == ["b"] \
                and all(x is None or kind_of(x.type.dtype) == "b" for x in node.inputs):
            # bool arithmetic (relu, clamp, x + y, x * y, maximum of bools) has a bool result; the float
            # kernel rules would store it as float32, so it runs by the reference implementation, exactly
            handlers.int_device(self, node)
            return
        if op in RULES and kinds[0] in "fb" and len(node.outputs) == 1:
            why = self._try_rule(node)
            if why is None:
                return
            if op in LIBRARY_OPS and op in handlers.library_ops:
                handlers.library(self, node, why)
                return
            handlers.fallback(self, node, why)
            return
        if all(k == "i" for k in kinds) and all(o.type.rank == 0 for o in node.outputs) \
                and all(x is None or x.type.rank == 0 for x in node.inputs) and op in iref.IMPLS:
            handlers.host(self, node)
            return
        if op in INT_DEVICE_OPS and hasattr(handlers, "int_device") and all(k == "i" for k in kinds)                 and any(x is not None and x.type.rank > 0 for x in node.inputs)                 and all(x is None or kind_of(x.type.dtype) != "f" for x in node.inputs):
            handlers.int_device(self, node)
            return
        if op not in iref.IMPLS:
            raise UnsupportedOpError(f"{op} has no kernel lowering and no reference implementation "
                                     f"({node.source or 'no source'}); the program cannot be compiled", code="TS2179")
        reason = (f"{op} has no kernel lowering yet" if op not in RULES
                  else f"{op} with an integer result has no kernel type")
        handlers.fallback(self, node, reason)

    def _users(self, v: Value) -> List[Any]:
        """The nodes that read ``v`` (None stands for the program's outputs)."""
        users = self.__dict__.get("_user_map")
        if users is None:
            users = self._user_map = {}
            for n in self.prog.nodes:
                for x in n.inputs:
                    if x is not None:
                        users.setdefault(id(x), []).append(n)
            for o in self.prog.outputs:
                users.setdefault(id(o), []).append(None)
        return users.get(id(v), [])

    def _view_readers_inline(self, v: Value, memo: Dict[int, bool]) -> bool:
        """True when every reader of layout result ``v`` is an op that computes inside a kernel
        without needing ``v`` as a tensor: elementwise ops, sums, ``cat``, or another layout op whose
        own readers are such. A contraction, a step that is not a kernel or a program output reads a
        tensor: for those the layout op stays a view of its stored input."""
        hit = memo.get(id(v))
        if hit is None:
            memo[id(v)] = False         # a cycle cannot happen; the entry only guards recursion
            users = self._users(v)
            hit = bool(users)
            for u in users:
                if u is None or len(u.outputs) != 1:
                    hit = False
                elif u.op in VIEW_RULES:
                    hit = self._view_readers_inline(u.output, memo)
                elif u.op not in VIEW_READERS:
                    hit = False
                if not hit:
                    break
            memo[id(v)] = hit
        return hit

    def _expand_adds_symbol(self, node: Node, x: "LV") -> bool:
        """True when the expand's result has a symbolic size that no dim of its input has."""
        have = {s.name for s in x.shape if isinstance(s, K.Sym)}
        return any(isinstance(s, K.Sym) and s.name not in have for s in self.shape_of(node.output))

    def _view_wanted(self, node: Node) -> bool:
        """A ``slice``, ``reshape``, ``permute`` or ``expand`` is lowered as an index map (VIEW_RULES)
        when its input is a value kernels compute inline (elementwise over stored values, or
        another such map; for ``expand`` also a kept dim reduction, read by its one reader per row)
        and its readers compute in kernels too. Then no tensor is stored for the input and no
        layout step runs: the reader's kernel loads the stored operands at the mapped index. A
        layout op of a stored tensor (a leaf, a product, a reduction) stays the view it was."""
        if not self.view_fusion_on() or self._skip("views"):
            return False
        x = self.vals.get(id(node.inputs[0])) if node.inputs and node.inputs[0] is not None else None
        if x is None or x.leaf or x.shape is None or x.kind != "f" or x.contract or x.must_mat \
                or (x.force_mat and not x.round_only) or x.sdims is None:
            return False
        if x.node is not None and x.node.attrs.get("out_order") is not None:
            return False        # stored in the order its layout readers view (layout_chain.choose_source_orders)
        if x.heavy and node.op != "expand":
            return False
        if node.op == "expand" and self._expand_adds_symbol(node, x):
            # an expand that brings a symbolic size its input does not have (transformers 5 Swin:
            # a shift mask built from constants, expand(B, ...) then reshape(-1, ...)): read through
            # a layout reader that may refuse its own rule (a reshape merging B with a static dim),
            # the map would be stored as a kernel with no input carrying B, which cannot bind it
            # (ShapeError at the first call). The layout step expands the stored input instead.
            if any(u is None or u.op in VIEW_RULES for u in self._users(node.output)):
                return False
        if (x.fdtype or self.opts.dtype) == "float64" or self.value_fdtype(node.output) == "float64":
            return False
        memo = self.__dict__.setdefault("_view_memo", {})
        return self._view_readers_inline(node.output, memo) or self._view_ends_copy(node)

    def _view_ends_copy(self, node: Node) -> bool:
        """True when ``node`` is in a chain of permutes and reshapes over an inlined elementwise value,
        each read only by the next, whose layout steps on the stored value would copy: torch
        cannot view the chain's last reshape (a merge of dims a permute moved apart). Lowered as
        index maps up to that reshape, the chain's result is stored by the kernel that computes the
        value, at the result's own index: the tensor the copy made (contiguous, the same entries),
        without storing the value in its own order first and copying it (an encoder layer's in_proj
        gradient: its q, k and v parts stacked, then [3, S, B, E] to [S, B, 3E], 25 MB a step).
        Readers after it see the stored result, as they saw the copy. TRUESTAR_VIEW_STORE=0 turns
        it off."""
        if os.environ.get("TRUESTAR_VIEW_STORE", "1") == "0" or node.op not in ("permute", "reshape"):
            return False
        chain_ops = ("permute", "reshape")

        def single(v):
            us = self._users(v)
            return us[0] if len(us) == 1 and us[0] is not None and len(us[0].outputs) == 1 else None

        def producer(v):
            pm = self.__dict__.get("_producer_map")
            if pm is None:
                pm = self._producer_map = {id(o): n for n in self.prog.nodes for o in n.outputs}
            return pm.get(id(v))

        # the chain's start: walk back over permutes and reshapes each read only by the next
        start = node
        while True:
            p = producer(start.inputs[0])
            if p is None or p.op not in chain_ops or len(p.outputs) != 1 or single(p.output) is not start:
                break
            start = p
        src = start.inputs[0]
        if src is None or single(src) is not start:
            return False
        sx = self.vals.get(id(src))
        if sx is None or sx.leaf or sx.heavy or sx.contract or sx.kind != "f" or sx.must_mat \
                or (sx.force_mat and not sx.round_only) or sx.sdims is None:
            return False
        from .layout_chain import _concrete
        from ..ir import reference as iref
        shape = _concrete(src.type.shape)
        if shape is None:
            return False
        t = torch.empty(shape, dtype=torch.int8)
        m, seen = start, False
        while m is not None and m.op in chain_ops:
            seen = seen or m is node
            oshape = _concrete(m.output.type.shape)
            if oshape is None:
                return False
            try:
                impl = iref.IMPLS[m.op]
                y = impl(m.attrs, [t], oshape)
            except Exception:  # noqa: BLE001
                return False
            if y.untyped_storage().data_ptr() != t.untyped_storage().data_ptr():
                return seen          # the copy: the chain is stored here
            t = y
            m = single(m.output)
        return False

    def _recompute_on(self) -> bool:
        return self.opts.device != "cpu" and os.environ.get("TRUESTAR_RECOMPUTE_CHEAP", "1") != "0"

    def _recomputable_cheap(self, lv: LV, readers: List[LV], mat) -> bool:
        """A cheap elementwise value read by several kernels is computed again in each of them instead
        of being stored (2026-11-25): an RMSNorm's ``x / rms`` (read by the scale and by two backward
        kernels), SwiGLU's ``silu(gate)`` (read by the product and by the backward). Cheap: at most four
        elementwise ops over at most one operand of its own size (the others broadcast, like the
        row statistic), so each reader loads what it would have loaded anyway and the store and its
        kernel go away. Readers that are contractions keep reading a stored value (a prologue in a
        tile loop would be recomputed for every output tile). Each recomputation runs the same
        float32 operations on the same operands, so the result is the same on every run; it is
        checked against float64 like every kernel. GPU only; TRUESTAR_RECOMPUTE_CHEAP=0 turns it off."""
        if not self._recompute_on():
            return False
        if lv.heavy or lv.contract or lv.kind != "f" or not lv.shape:
            return False
        sub = [lv] + self.inlined(lv, mat)
        if any(m.heavy or m.contract or m.kind != "f" for m in sub):
            return False
        # ops of the value's own size count; ops on a broadcast operand (a batch norm's per channel
        # ``sqrt(var + eps)``) are cheap at any count as long as the chain stays short
        if sum(1 for m in sub if m.shape == lv.shape) > 4 or len(sub) > CHEAP_MAX_OPS:
            return False
        full = {a.id for m in sub for a in m.args
                if (a.leaf or a.id in mat) and a.const is None and a.shape == lv.shape}
        if len(full) > 1:
            return False
        return not any(r.contract or any(m.contract for m in self.inlined(r, mat)) for r in readers)

    def _step_prologue(self, mat) -> set:
        """Ids of the values a decode step's projections compute in their own prologue: a short
        elementwise chain over one row statistic (an RMSNorm) that is the left operand of matrix
        products on a [rows, 1, K] activation (2026-11-28). Each reading kernel computes the
        statistic once per program, in a fixed order (triton_backend.PRE_LANES), so the norm is no
        kernel of its own: a decode step has few rows and the launches are what it pays for. The
        readers were accepted with the chain inlined (triton_backend._plan_step) before this is
        asked. CUDA only; TRUESTAR_DECODE_FUSION=0 turns it off."""
        from ..kernel.triton_backend import decode_fusion
        if self.opts.device != "cuda" or "norm" not in decode_fusion():
            return set()
        out = set()
        for lv in self.lvs:
            if not lv.contract or lv.leaf or not lv.args:
                continue
            a = lv.args[0]
            if a.leaf or a.id in mat or a.const is not None or a.kind != "f":
                continue
            if a.shape is None or len(a.shape) < 2 or a.shape[-2] != 1:
                continue
            sub = [a] + self.inlined(a, mat)
            heavy = [m for m in sub if m.heavy]
            if len(sub) > 8 or len(heavy) != 1 or heavy[0].contract:
                continue
            if any(m.kind != "f" or m.force_mat or m.must_mat for m in sub):
                continue
            out.update(m.id for m in sub)
        return out

    def _try_rule(self, node: Node, rules=None) -> Optional[str]:
        """Lower ``node`` by its kernel rule: None when it took, else the reason (nothing kept)."""
        first, pos = len(self.lvs), self._pos
        try:
            lv = (rules or RULES)[node.op](self, node)
            why = self.standalone_ok(first)
        except NotLowerable as e:
            why = str(e)
        if why is None:
            lv.value = node.output
            lv.name = node.output.name
            self.vals[id(node.output)] = lv
            return None
        del self.lvs[first:]
        self.attention_scores = {i: s for i, s in self.attention_scores.items() if i < first}
        self.derived_params = [d for d in self.derived_params if d[0].id < first]
        self._pos = pos
        while self.marks and self.marks[-1][0] >= first:   # undo what the failed rule marked
            _, lv_, field_, before = self.marks.pop()
            setattr(lv_, field_, before)
        return why

    def fuse(self) -> List[KernelSpec]:
        """Choose the materialized values, then build one kernel per materialized value."""
        self._verdicts = {}
        try:
            return self._fuse()
        finally:
            self._verdicts = None

    def _fuse(self) -> List[KernelSpec]:
        for lv in self.lvs:
            for a in lv.args:
                a.uses += 1
        # A value with several readers is materialized when it holds a reduction. An elementwise value
        # with several readers is inlined as long as all of them end up in one kernel (equal
        # subexpressions are shared there); if two kernels would each recompute it, it is materialized.
        mat = {lv.id for lv in self.lvs if not lv.leaf and (lv.must_mat or lv.force_mat
                                                            or (lv.uses > 1 and lv.heavy))}
        required = set(mat)
        changed = True
        while changed:
            changed = False
            for lid in sorted(mat):
                bad = self.reject(self.lvs[lid], mat)
                if bad is None:
                    continue
                reason, pick = bad
                if pick is None:
                    raise IRError(f"internal: {self.kernel_name(self.lvs[lid])} was accepted alone but is "
                                  f"rejected now: {reason}")
                mat.add(pick.id)
                changed = True
                break
            if changed:
                continue
            readers: Dict[int, int] = {}
            roots: Dict[int, List[LV]] = {}
            for lid in mat:
                for m in self.inlined(self.lvs[lid], mat):
                    readers[m.id] = readers.get(m.id, 0) + 1
                    roots.setdefault(m.id, []).append(self.lvs[lid])
            prologue = self._step_prologue(mat)
            shared = [i for i, n in readers.items()
                      if n > 1 and i not in prologue and not self._recomputable(self.lvs[i], roots[i], mat)
                      and not self._fold_inline(self.lvs[i], roots[i], mat)]
            if shared:
                # a shared reduction first: once it is stored, the elementwise chain over it may be
                # cheap enough to compute again in each reader (_recomputable)
                heavy = [i for i in shared if self.lvs[i].heavy] if self._recompute_on() else []
                mat.add(max(heavy or shared))
                changed = True
        mat = self._unmaterialize(mat, required)
        mat = self._inline_rounded(mat)
        carried: Dict[int, List[Node]] = {}   # virtual root id -> IR nodes whose work it holds
        specs = []
        groups = self._output_groups(mat)
        rowparts, rowpos, rowonly = self._row_groups(mat, groups)
        self._split_rows(mat, groups, rowparts, rowpos, rowonly)
        # values one row program writes (a batch norm's first stage sums next to its input
        # gradient): their second stages pair as those of a first stage pair do (_reduction_pairs)
        self._rowmates = {x: head for head, hs in rowparts.items() for x in hs}
        busy = {x for ids, _ in groups.values() for x in ids} | set(rowparts)
        busy |= {x for hs in rowparts.values() for x in hs} | {x for hs in rowonly.values() for x in hs}
        # where each grouped value's kernel runs (a row group runs at its last member's position)
        runs_at = {x: rowpos.get(head, self.lvs[head].pos) for head, (ids, _) in groups.items() for x in ids}
        for head in set(rowparts) | set(rowonly):
            for x in [head] + list(rowparts.get(head, ())) + list(rowonly.get(head, ())):
                runs_at[x] = rowpos[head]
        for later, first in self._sibling_pairs(mat, busy, rowonly, runs_at).items():
            # row values only one of the two reads stay inside the pair's kernel (rowonly)
            inner = list(rowonly.pop(first, ())) + list(rowonly.pop(later, ()))
            groups[later] = (inner + [first, later], [first, later])
            rowpos[later] = rowpos.pop(first, self.lvs[first].pos)      # the kernel runs where the first value did
        self._row_bundles(mat, groups, rowpos, runs_at)
        groups, where = self._wgrad_groups(mat, groups, busy, runs_at)
        for x, at in where.items():
            rowpos.setdefault(x, at)
        absorbed = {x for head, (ids, _) in groups.items() for x in ids if x != head}
        absorbed |= {x for hs in rowparts.values() for x in hs} | {x for hs in rowonly.values() for x in hs}
        # kernels in the order they run: a row program that runs before its head's own position
        # (_split_rows) writes first stage sums whose readers (the second stages) come before the
        # head in id order, and each reader takes their carried check nodes from it
        for lid in sorted(mat, key=lambda x: (rowpos.get(x, self.lvs[x].pos), x)):
            if lid in absorbed:
                continue                # computed by the kernel of its group's head
            root = self.lvs[lid]
            roots = None
            lse_slot = None
            rows = [self.lvs[x] for x in rowparts.get(lid, ())]
            check_nodes = None
            if rows or lid in rowonly:
                ids, out_ids = groups.get(lid, ([lid], [lid]))
                roots = [self.lvs[x] for x in out_ids]
                # a row value only the members read is computed in the kernel and not stored
                stored = set(mat) - set(ids) - {h.id for h in rows} - set(rowonly.get(lid, ()))
                k = self.kernel_for_group(roots, stored, rows)
                members = {}
                for r in list(reversed(roots)) + [h for h in rows if h.value is not None]:
                    for m in [r] + self.inlined(r, stored):
                        members.setdefault(m.id, m)
                check = {id(m.node): m.node for m in members.values() if m.node is not None}
                for h in rows:
                    if h.value is not None:
                        continue
                    # a step inside a longer reduction (a gradient's row sums before the sum over
                    # the rows): its nodes are carried to its reader's region check, as for a
                    # kernel of its own
                    mine = [h] + self.inlined(h, stored)
                    hn = {id(m.node): m.node for m in mine if m.node is not None}
                    for m in mine:
                        for a in m.args:
                            for n in carried.get(a.id, ()):
                                hn[id(n)] = n
                        members.setdefault(m.id, m)
                    carried[h.id] = sorted(hn.values(), key=lambda n: self.node_index[id(n)])
                members = list(members.values())
                check_nodes = sorted(check.values(), key=lambda n: self.node_index[id(n)])
                if not rows and len(roots) == 1:
                    roots = check_nodes = None      # one output after all: a kernel like any other
            elif lid not in groups:
                k = self.kernel_for(root, mat)
                members = [root] + self.inlined(root, mat)
                stored = mat
                if lid in self.lse_requests:
                    k2 = self._kernel_with_lse(root, mat)
                    if k2 is not None:
                        k, lse_slot = k2, self.lse_requests[lid]
                        self.lse_made.add(lse_slot)
            else:
                ids, out_ids = groups[lid]
                roots = [self.lvs[x] for x in out_ids]
                if not same_storage(roots):
                    raise IRError(f"internal: the kernel of {self.kernel_name(root)} would write a stored value "
                                  "next to an unstored partial sum, and the stored value would skip its float64 "
                                  "check (same_storage)")
                stored = set(mat) - set(ids)
                k = self.kernel_for_group(roots, stored)
                members = {}
                for r in reversed(roots):       # the head first, then outputs it does not read
                    for m in [r] + self.inlined(r, stored):
                        members.setdefault(m.id, m)
                members = list(members.values())
                if len(roots) == 1:
                    roots = None        # every other member is read inside the group only: inlined
            nodes = {id(m.node): m.node for m in members if m.node is not None}
            by_name = {}
            for m in members:
                for a in m.args:
                    if a.const is None and (a.leaf or a.id in stored):
                        by_name[f"b{a.id}"] = a
            inputs = [by_name[b.name] for b in k.inputs]
            for a in inputs:
                for n in carried.get(a.id, ()):
                    nodes[id(n)] = n
            ordered = sorted(nodes.values(), key=lambda n: self.node_index[id(n)])
            if root.value is None:
                carried[root.id] = ordered
            for r in roots or ():
                if r.value is None and r is not root:
                    # a step inside a longer reduction paired with another (_reduction_pairs): its
                    # own nodes go to its reader's region check, as from a kernel of its own
                    own = {}
                    for m in [r] + self.inlined(r, stored):
                        if m.node is not None:
                            own[id(m.node)] = m.node
                        for a in m.args:
                            for n in carried.get(a.id, ()):
                                own[id(n)] = n
                    carried[r.id] = sorted(own.values(), key=lambda n: self.node_index[id(n)])
            if any(n.op == "cast" and n.attrs.get("directed") for n in ordered):
                # a rounding the program means to lean (stochastic rounding finds the next bfloat16
                # number by rounding up on purpose): exempt from the lean test only (kernel/verify.py)
                k.directed_rounding = True
            if lid in self.wgrad_heads:
                k.wgrad_update = True   # the update in a product's epilogue (memory._update_epilogue)
            if check_nodes is not None:
                seen = {id(n) for n in check_nodes}
                for a in inputs:
                    for n in carried.get(a.id, ()):
                        if id(n) not in seen:
                            seen.add(id(n))
                            check_nodes.append(n)
                check_nodes.sort(key=lambda n: self.node_index[id(n)])
            specs.append(KernelSpec(root, k, inputs, ordered, roots=roots, lse_slot=lse_slot, rows=rows or None,
                                    pos=rowpos.get(lid), check_nodes=check_nodes))
        self.kernels = specs
        return specs

    # ---- a row statistic stored by the kernel that reads the same rows
    def row_outputs_on(self) -> bool:
        """Kernels with outputs per row next to outputs per element are formed for CUDA programs
        (``Options.row_outputs``; view fusion and kernels with several outputs on), also those
        compiled with ``recompute=``, whose passes rerun such a kernel whole. TRUESTAR_ROW_OUTPUTS=0 turns them off; =all also forms them on the CPU backend
        (each output keeps its own loop nest there), for tests of the runtime path without a GPU."""
        v = os.environ.get("TRUESTAR_ROW_OUTPUTS", "1").strip().lower()
        if v in ("0", "off", "false", "no"):
            return False
        devices = ("cuda", "cpu") if v in ("all", "force") else ("cuda",)
        return self.opts.device in devices and self.opts.row_outputs and self.view_fusion_on() \
            and self.multi_output_on()

    def _sibling_pairs(self, mat, busy, rowonly, runs_at) -> Dict[int, int]:
        """{later id: earlier id}: two stored elementwise values of one shape that one kernel
        writes (a kernel with two outputs, as ``_output_groups`` makes for an optimizer's values,
        here for values kept for later readers). Formed with the row outputs (``row_outputs_on``).

        Row pairs first: two row reductions of one tensor that follow each other (a gradient's
        row flags and row sums of squares, written by ``train/optim.py monitor``) become one row
        program with two outputs per row: one pass over the gradient instead of two.

        Then elementwise pairs: a SwiGLU backward's two products (``d * silu(gate)`` for the up projection and
        ``d * up * silu'(gate)`` for the gate) both read the incoming gradient and the gate, and an
        RMSNorm backward's float32 result is cast to 16 bits by the next kernel for the matmuls
        that read it. Each pair was two launches and two passes over the shared tensor.

        The later value B joins the earlier value A, and the kernel runs at A's position, when

        * both are IR values, floats of one shape, elementwise at their top (a row reduction may
          sit inside, as in a norm's backward; no product), not program outputs (those are
          ``_output_groups``' business), and neither is in another group;
        * B reads A, or both load a stored tensor of their shape;
        * everything B loads exists before A's position;
        * computing B earlier holds no more memory: no other step lies between the two, or a
          tensor of their shape that only the two read is released that much earlier (B's buffer
          takes its place);
        * the backend plans the kernel as one tile program (pointwise, or the row reduction shape).

        A's readers see A when they did before, B's readers come after B's old position. When B
        reads a 16 bit A it reads the rounded number (``rnd_inline``), so both keep their bits; each
        output is checked against float64 with its own bound."""
        if not self.row_outputs_on():
            return {}
        roots = sorted(mat)
        reads = {lid: self._reads(self.lvs[lid], mat) for lid in roots}
        kreaders: Dict[int, List[int]] = {}
        for lid in roots:
            for a in reads[lid]:
                kreaders.setdefault(a, []).append(lid)
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        import bisect
        steps_at = sorted(lv.pos for lv in self.lvs if lv.id in mat or (lv.leaf and lv.pos > self._body_pos))

        def plain(lv: LV) -> bool:
            if lv.leaf or lv.kind != "f" or lv.value is None or not lv.shape or lv.heavy or lv.contract \
                    or lv.id in finals or lv.id in busy or (lv.fdtype or self.opts.dtype) == "float64":
                return False
            return not any(m.contract for m in self.inlined(lv, mat))

        def row_value(lv: LV) -> bool:
            """A stored row reduction with one value per row (a gradient's row sums of squares, its
            row flags): an IR value whose kernel reduces and writes no output along the reduced
            size."""
            if lv.leaf or lv.kind not in "fb" or lv.value is None or not lv.shape or lv.contract \
                    or lv.id in finals or lv.id in busy or (lv.fdtype or self.opts.dtype) == "float64" \
                    or (lv.kind == "b" and lv.need_true):
                return False
            sub = [lv] + self.inlined(lv, mat)
            return any(m.heavy for m in sub) and not any(m.contract for m in sub)

        pairs: Dict[int, int] = {}
        used: set = set()
        # two row reductions of one tensor (the same stored inputs, one after the other): one row
        # program with two outputs per row, each reduction as its own kernel computed it
        rowvals = [] if self._skip("rowpairs") else [lid for lid in roots if row_value(self.lvs[lid])]
        for n_, bid in enumerate(rowvals):
            if n_ == 0 or bid in used:
                continue
            aid = rowvals[n_ - 1]
            a, b = self.lvs[aid], self.lvs[bid]
            if aid in used or tuple(a.shape) != tuple(b.shape) or reads[aid] != reads[bid] \
                    or aid in reads[bid] or bid in reads[aid]:
                continue
            if bisect.bisect_left(steps_at, b.pos) - bisect.bisect_right(steps_at, a.pos):
                continue            # another step lies between the two
            try:
                k = self.kernel_for_group([a, b], set(mat) - {aid, bid})
                p = gpu_plan(kir.canonicalize(k)[0])
                if p.kind != "tile" or p.lane is not None or not p.reduces:
                    continue
            except (kir.IRError, NotLowerable, Unschedulable):
                continue
            pairs[bid] = aid
            used.update((aid, bid))
        if not self._skip("redpairs"):
            self._reduction_pairs(mat, busy, finals, reads, runs_at, pairs, used)
        cands = [] if self._skip("pairs") else [lid for lid in roots if plain(self.lvs[lid]) and lid not in used]
        for bid in cands:
            b = self.lvs[bid]
            if bid in used:
                continue
            for aid in sorted((x for x in cands if x not in used and x != bid and self.lvs[x].pos < b.pos),
                              key=lambda x: -self.lvs[x].pos):
                a = self.lvs[aid]
                if tuple(a.shape) != tuple(b.shape):
                    continue
                same = {x for x in reads[aid] & reads[bid]
                        if self.lvs[x].shape is not None and tuple(self.lvs[x].shape) == tuple(b.shape)}
                if aid not in reads[bid] and not same:
                    continue
                if bid in reads[aid]:
                    continue
                # everything B loads exists before A's kernel runs (``runs_at``: a value of a row
                # group is written at that group's position, which can be later than its own)
                ready = all(x == aid or runs_at.get(x, self.lvs[x].pos) < a.pos for x in reads[bid])
                if not ready or runs_at.get(aid, a.pos) != a.pos:
                    continue
                between = bisect.bisect_left(steps_at, b.pos) - bisect.bisect_right(steps_at, a.pos)
                freed = any(not self.lvs[x].leaf and not self.lvs[x].must_mat and x not in finals
                            and set(kreaders.get(x, ())) <= {aid, bid} for x in same)
                if between and not freed:
                    continue
                try:
                    inner = set(rowonly.get(aid, ())) | set(rowonly.get(bid, ()))
                    k = self.kernel_for_group([a, b], set(mat) - {aid, bid} - inner)
                    if gpu_plan(kir.canonicalize(k)[0]).kind != "tile":
                        continue
                except (kir.IRError, NotLowerable, Unschedulable):
                    continue
                pairs[bid] = aid
                used.update((aid, bid))
                if aid in reads[bid] and self.is_16bit(a):
                    a.rnd_inline = True
                break
        return pairs

    # kernels of row values one bundle holds at most: each row program loads one row of every
    # member's tensor, so a bundle's registers grow with its size
    BUNDLE_MAX = 4

    def _row_bundles(self, mat, groups, rowpos, runs_at) -> None:
        """Joins kernels of row reductions with outputs per row only and one loop shape into one
        kernel, in place in ``groups`` (head id -> (ids, out ids)) and ``rowpos``. The monitor's
        row flags and row sums of squares (train/optim.py ``monitor``), paired per gradient by
        ``_sibling_pairs``, read a matrix gradient as [rows, row length]; a model's weights of one
        shape (ResNet-18: four 64 x 576 convolutions, three each of 128 x 1152, 256 x 2304 and
        512 x 4608) gave one kernel each, now one kernel per shape (up to ``BUNDLE_MAX``).

        A later group G joins an earlier one A (the bundle runs at A's position) when

        * both are groups of several outputs whose kernel plans as a tile reduction with outputs
          per row only (no lane), no member is a program output, and their plans have the same
          rows and reduced size; joined, the kernel plans with the same rows, reduced size and
          written out form (``unrolled``). The launch config of a tile program comes from those
          only (``triton_backend.default_config``), and each row program reduces each member's
          row over the same block layout as alone, so every output keeps its bits;
        * neither reads a value of the other, and everything G loads exists before A's position;
          G's outputs, values per row and so smaller than what they reduce, are held from there.

        Each output is checked against float64 with its own bound, as in every kernel with
        several outputs. TRUESTAR_FUSE_SKIP=rowbundles keeps the kernels apart."""
        if not self.row_outputs_on() or self._skip("rowbundles") or self.opts.device != "cuda":
            return      # CUDA only: the CPU backend runs each output as its own loop nest, no launch to save
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        head_of = {x: h for h, (ids, _) in groups.items() for x in ids}

        def kpos(h: int) -> float:
            return rowpos.get(h, self.lvs[h].pos)

        def at(x: int) -> float:
            h = head_of.get(x)
            return kpos(h) if h is not None else runs_at.get(x, self.lvs[x].pos)

        def key_of(k) -> Optional[tuple]:
            try:
                p = gpu_plan(kir.canonicalize(k)[0])
            except (kir.IRError, NotLowerable, Unschedulable):
                return None
            if p.kind != "tile" or not p.reduces or p.rsize is None or p.lane is not None:
                return None
            return (tuple(str(a.size) for a in p.rows), str(p.rsize), unrolled(p))

        cands = []
        for h, (ids, outs) in groups.items():
            if len(outs) < 2 or any(x in finals or self.lvs[x].kind not in "fb" for x in ids)                     or not same_storage([self.lvs[x] for x in outs]):
                continue
            stored = set(mat) - set(ids)
            try:
                key = key_of(self.kernel_for_group([self.lvs[x] for x in outs], stored))
            except (kir.IRError, NotLowerable, Unschedulable):
                key = None
            if key is not None:
                cands.append((kpos(h), h, key))
        cands.sort()
        bundles: List[Tuple[int, tuple, List[int]]] = []     # (head, key, heads joined into it)
        for pos, h, key in cands:
            ids, outs = groups[h]
            loads = set().union(*(self._reads(self.lvs[x], mat) for x in ids)) - set(ids)
            for n_, (a, akey, joined) in enumerate(bundles):
                if akey != key or len(joined) >= self.BUNDLE_MAX:
                    continue
                aids, aouts = groups[a]
                if loads & set(aids) or not all(at(x) < kpos(a) for x in loads):
                    continue
                if any(x in set(ids) for m in aids for x in self._reads(self.lvs[m], mat)):
                    continue
                new_ids, new_outs = list(aids) + list(ids), list(aouts) + list(outs)
                if not same_storage([self.lvs[x] for x in new_outs]):
                    continue
                try:
                    k = self.kernel_for_group([self.lvs[x] for x in new_outs], set(mat) - set(new_ids))
                    if key_of(k) != key:
                        continue
                except (kir.IRError, NotLowerable, Unschedulable):
                    continue
                groups[a] = (new_ids, new_outs)
                del groups[h]
                rowpos.pop(h, None)
                rowpos[a] = kpos(a)
                for x in ids:
                    head_of[x] = a
                    runs_at[x] = kpos(a)
                joined.append(h)
                break
            else:
                bundles.append((h, key, [h]))

    def _reduction_pairs(self, mat, busy, finals, reads, runs_at, pairs: Dict[int, int], used: set) -> None:
        """Adds to ``pairs`` {later id: earlier id} for two reductions of one loop shape that one
        kernel computes side by side, each in the order it had alone. A batch norm backward sums
        the incoming gradient (the bias gradient) and the gradient times the normalized input (the
        weight gradient) over the same axes: two kernels per stage over the same tensor, and the
        second stage of each reads only the first stage's partial sums. Paired, the first stage
        reads the gradient once and the second is one launch.

        B (later) joins A (earlier) and the kernel runs at A's position when

        * both are reductions (no product), floats or flags of one shape, not program outputs
          (``_output_groups``) and in no other group; a step inside a longer reduction counts too,
          and so does a scalar whose kernel adds or ors reductions (the monitor's chain over the
          per gradient sums or flags of one length: its flag and its sum are one kernel);
        * they load a common stored tensor of the shape they reduce, or every tensor B loads is
          the partner (``pairs``) of a tensor A loads: the second stages of a first stage pair;
        * everything B loads exists before A's position, and B does not read A;
        * the pair plans as one tile program whose rows, lane and reduced size are those of each
          reduction alone. The launch config of a tile program comes from those sizes only
          (``triton_backend.default_config``), so each sum runs over the same block layout in the
          same order as in its own kernel: the same bits. B's result is held from A's position,
          a reduction's output, smaller than what it reduced."""

        def red(lv: LV) -> bool:
            # a scalar counts (shape ()), and so does a value whose kernel ends in elementwise work
            # over its reductions: the monitor's chain that adds or ors the per gradient sums of one
            # length (train/optim.py monitor) is one kernel of one reduced size
            if lv.leaf or lv.kind not in "fb" or lv.shape is None or lv.contract or lv.id in finals \
                    or lv.id in busy or lv.id in used or (lv.fdtype or self.opts.dtype) == "float64" \
                    or (lv.kind == "b" and lv.need_true):
                return False
            sub = [lv] + self.inlined(lv, mat)
            return any(m.heavy for m in sub) and not any(m.contract for m in sub)

        def loop_key(k) -> Optional[tuple]:
            try:
                p = gpu_plan(kir.canonicalize(k)[0])
            except (kir.IRError, NotLowerable, Unschedulable):
                return None
            if p.kind != "tile" or not p.reduces or p.rsize is None:
                return None
            # a sum written out term by term has its order in the source (unrolled); with an any
            # beside it, it would become a block reduction: another order
            return (tuple(str(a.size) for a in p.rows), str(p.lane.size) if p.lane is not None else None,
                    str(p.rsize), unrolled(p))

        cands = [lid for lid in sorted(mat) if red(self.lvs[lid])]
        alone: Dict[int, Optional[tuple]] = {}
        for n_, bid in enumerate(cands):
            if bid in used:
                continue
            b = self.lvs[bid]
            for aid in reversed(cands[:n_]):
                if aid in used:
                    continue
                a = self.lvs[aid]
                if tuple(a.shape) != tuple(b.shape) or aid in reads[bid] or bid in reads[aid]:
                    continue
                if runs_at.get(aid, a.pos) != a.pos or runs_at.get(bid, b.pos) != b.pos:
                    continue
                big = {x for x in reads[aid] & reads[bid]
                       if self.lvs[x].shape is not None and len(self.lvs[x].shape) >= len(b.shape)
                       and tuple(self.lvs[x].shape) != tuple(b.shape)}
                partner = {pairs.get(x, x) for x in reads[bid]}
                mates = getattr(self, "_rowmates", None) or {}
                # or each reads first stages that one row program writes (_split_rows)
                same_row = bool(reads[bid]) and reads[aid] != reads[bid] and \
                    all(x in mates for x in reads[aid] | reads[bid]) and \
                    {mates[x] for x in reads[aid]} == {mates[x] for x in reads[bid]}
                if not big and not same_row and \
                        not (reads[bid] and partner == set(reads[aid]) and partner != reads[bid]):
                    continue
                # a value paired earlier in this pass is written at its partner's position
                if not all(runs_at.get(pairs.get(x, x), self.lvs[pairs.get(x, x)].pos) < a.pos for x in reads[bid]):
                    continue
                for x in (aid, bid):
                    if x not in alone:
                        try:
                            alone[x] = loop_key(self.kernel_for(self.lvs[x], mat))
                        except (kir.IRError, NotLowerable, Unschedulable):
                            alone[x] = None
                if not same_storage([a, b]):
                    continue        # a stored value next to an unstored partial (same_storage)
                if alone[aid] is None or alone[aid] != alone[bid]:
                    continue
                try:
                    both = loop_key(self.kernel_for_group([a, b], set(mat) - {aid, bid}))
                except (kir.IRError, NotLowerable, Unschedulable):
                    both = None
                if both != alone[aid]:
                    continue
                pairs[bid] = aid
                used.update((aid, bid))
                break

    def _split_rows(self, mat, groups, rowparts, rowpos, rowonly) -> None:
        """Adds to ``rowparts`` and ``rowpos`` (in place) the first stage sums over the last two dims
        that a stored elementwise value's kernel also writes. A batch norm backward with stored
        statistics (eval mode BN, the ResNet-18 training benchmark) reads the incoming gradient g
        [B, C, H, W] three times: for the input gradient (g * weight / sqrt(var + eps), a
        pointwise kernel) and twice for the first stages of the bias and weight gradients (sums of
        g and of g times the normalized input over each (b, c) row of H * W pixels, one kernel since
        _reduction_pairs). Here they are one row program over the rows (B, C) whose lane runs over
        H * W (triton_backend._lane_split): one launch and one read of g fewer per norm.

        A value S joins the kernel of a head D when

        * D is a stored float IR value of at least three dims, elementwise (no reduction or product
          inside), not a program output and in no other group; S is a step inside a longer
          reduction (no IR value), a float of the shape of D without its last two dims (or 1s
          there), in no group, and reduces over the merged last two dims (the first stage);
        * S and D load or compute inlined a common tensor of the shape of D (the relu backward of
          the norm, stored, or inlined by _fold_inline); candidates join nearest to D first;
        * the kernel runs at the position of its first member: everything a member loads exists
          before it, every reader of a member outside the kernel (a kernel or another step) comes
          after it. The buffer of D is taken earlier, past the steps between, which are the other
          first stage of the norm and its second stages only (both small);
        * each S alone plans as a tile reduction with no lane (not written out term by term,
          ``unrolled``), and the kernel plans as one row program with the lane over H * W and the
          same reduced size. The launch config of a tile reduction follows the reduced size only,
          the program reduces each row in the block layout of the kernel of S alone, and the
          outputs over [B, C, H, W] are emitted apart from the sums
          (triton_backend._split_outputs): the same bits.

        Each output is checked against float64 with its own bound (D as an IR value in the region
        check of the step, S with its reader). TRUESTAR_FUSE_SKIP=normfold keeps the kernels apart."""
        if not self.row_outputs_on() or self._skip("normfold") or self.opts.device != "cuda":
            return
        roots = sorted(mat)
        reads = {lid: self._reads(self.lvs[lid], mat) for lid in roots}
        kreaders: Dict[int, List[int]] = {}
        for lid in roots:
            for a in reads[lid]:
                kreaders.setdefault(a, []).append(lid)
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        head_of = {x: h for h, (ids, _) in groups.items() for x in ids}
        for h, hs in list(rowparts.items()) + list(rowonly.items()):
            head_of[h] = h
            for x in hs:
                head_of[x] = h
        taken = set(head_of)
        # what each kernel loads or computes inlined
        touch = {lid: reads[lid] | {m.id for m in self.inlined(self.lvs[lid], mat)} for lid in roots}
        touchers: Dict[int, List[int]] = {}
        for lid in roots:
            for a in touch[lid]:
                touchers.setdefault(a, []).append(lid)

        def at(x: int) -> float:
            h = head_of.get(x)
            if h is None:
                return self.lvs[x].pos
            return rowpos.get(h, self.lvs[h].pos)

        def pure(lv: LV) -> bool:
            return not any(m.heavy or m.contract for m in [lv] + self.inlined(lv, mat))

        def first_stage(lv: LV, head: LV) -> bool:
            if lv.leaf or lv.kind != "f" or lv.value is not None or lv.shape is None or lv.contract \
                    or (lv.fdtype or self.opts.dtype) == "float64" or row_drop(head.shape, lv.shape) != 2:
                return False
            sub = [lv] + self.inlined(lv, mat)
            return any(m.heavy for m in sub) and not any(m.contract for m in sub)

        def alone_key(lv: LV) -> Optional[str]:
            try:
                p = gpu_plan(kir.canonicalize(self.kernel_for(lv, mat))[0])
            except (kir.IRError, NotLowerable, Unschedulable):
                return None
            if p.kind != "tile" or not p.reduces or p.lane is not None or p.rsize is None or unrolled(p):
                return None
            return str(p.rsize)

        for rid in roots:
            r = self.lvs[rid]
            if rid in taken or r.leaf or r.kind != "f" or r.value is None or r.shape is None \
                    or len(r.shape) < 3 or rid in finals or (r.fdtype or self.opts.dtype) == "float64" \
                    or not pure(r):
                continue
            # first stages that load or compute inlined a tensor of the shape of D that D touches
            # too, nearest to D first; each joins when the kernel can still run at its first
            # member's position (a first stage of another norm reading the same gradient through
            # a residual cannot: what it loads is written later)
            near: List[int] = []
            for a in sorted(touch[rid]):
                if self.lvs[a].shape is None or tuple(self.lvs[a].shape) != tuple(r.shape):
                    continue
                near.extend(q for q in touchers[a] if q != rid and q not in taken and q not in near
                            and first_stage(self.lvs[q], r))
            near.sort(key=lambda q: (abs(self.lvs[q].pos - r.pos), q))

            def fits(members: List[int]) -> Optional[float]:
                P = min(self.lvs[x].pos for x in members)
                inside = set(members)
                if not all(self.lvs[x].need_pos > P for x in members):
                    return None
                if not all(q in inside or at(q) > P for x in members for q in kreaders.get(x, ())):
                    return None
                if not all(a in inside or at(a) < P for x in members for a in reads[x]):
                    return None
                return P

            cands: List[int] = []
            key = None
            for q in near:
                kq = alone_key(self.lvs[q])
                if kq is None or (key is not None and kq != key) or fits([rid] + cands + [q]) is None:
                    continue
                cands.append(q)
                key = kq
            if not cands:
                continue
            members = [rid] + cands
            P = fits(members)
            inside = set(members)
            try:
                k = self.kernel_for_group([r], set(mat) - inside, [self.lvs[q] for q in cands])
                p = gpu_plan(kir.canonicalize(k)[0])
            except (kir.IRError, NotLowerable, Unschedulable):
                continue
            if p.kind != "tile" or not getattr(p, "lane_split", ()) or str(p.rsize) != key:
                continue
            rowparts[rid] = cands
            rowpos[rid] = P
            taken.update(members)
            for x in members:
                head_of[x] = rid

    def _has_16bit_copy(self, r: LV) -> bool:
        """A 16 bit value computed from ``r`` alone (its cast), which the output groupings store from
        r's kernel: a 16 bit store there lays the row program out for 8 element vectors (measured,
        the encoder layer's ``d_add_5`` and its cast), so no row value is computed inside it."""
        users = self.__dict__.get("_users_of")
        if users is None:
            users = {}
            for t in self.lvs:
                for a in t.args:
                    users.setdefault(a.id, []).append(t)
            self._users_of = users
        return any(self.is_16bit(u) and all(a.id == r.id or a.const is not None for a in u.args)
                   for u in users.get(r.id, ()))

    def _float32_only(self, like: LV, stored: Sequence[LV], loads, capped=frozenset()) -> bool:
        """True when every value in ``stored`` is stored as float32 and every load in ``loads`` is
        float32 (or a broadcast scalar): a row program over such values gets the register layout of
        the row reduction kernel that computed its row value alone (both read float32 rows only), so
        the row value has that kernel's bits. With TRUESTAR_ROW_FUSION off this is the only row
        output fusion formed (``rows_same``; the encoder layer's LayerNorm mean joins the kernel that
        centers its rows, tests/test_reduce_same_width.py); a 16 bit load or store lays the block
        out for 8 element vectors and the same sum takes other bits (an RMSNorm forward that writes
        its 16 bit output, measured on the Llama step). A 16 bit load this kernel reads 4 wide
        (``capped``, _same_width_loads) counts as a float32 one."""
        for m in stored:
            if m.kind != "f" or self._bytes_per(m, like) not in (0, 4) or (m.fdtype or self.opts.dtype) != "float32":
                return False
        return all(self._bytes_per(self.lvs[a], like) in (0, 4) or a in capped for a in loads)

    def _row_groups(self, mat, groups) -> Tuple[Dict[int, List[int]], Dict[int, float], Dict[int, List[int]]]:
        """({head id: ids of the row values its kernel also stores}, {head id: the position its
        step runs at}, {head id: ids of row values only its members read: computed in the kernel,
        stored nowhere}).

        A stored value with one entry per row, computed by a reduction along the last dim of a
        stored tensor, joins the kernel of a stored elementwise value over (rows, last dim) that
        reads the same tensor and the row value: an RMSNorm's mean of squares joins the kernel that
        writes the normalized output (the forward was two kernels and read x twice). The kernel is
        the row reduction tile program with outputs per row (triton_backend._plan_tile_rows).

        A row value joins the head (a kernel root that is not a product or a reduction itself, or
        the head of an ``_output_groups`` group) when

        * its shape is the head's without the last dim, or with a 1 there (a kept dim), and it
          holds a reduction (it is not just a broadcast value);
        * it and the head load a common stored tensor of the head's shape, and a member of the
          head's kernel reads the row value (the head would load it anyway; a row value nothing
          in the kernel reads pairs with its sibling in ``_sibling_pairs``, see ``with_updates``);
        * the backend plans the kernel with all outputs as one row reduction program;
        * the kernel runs at the position of its last member, so every reader of a member outside
          the kernel, a kernel or another step, comes after that position, and a member moved to
          that position holds nothing longer than before: every tensor of the head's shape it
          loads is a program input or a param, or the last member loads it too.

        The memory passes (``recompute=``) rerun such a kernel whole when they recompute one of its
        outputs: every output is written again with the same bits (recompute.recomputable).
        Each output is checked against float64 with its own bound as for every kernel with several
        outputs, a row value that is an IR value in the step's region check too, and one that is a
        step inside a longer reduction with its reader, as before."""
        rows_all = not self._skip("rows")
        self._users_of = None          # _has_16bit_copy: built from the values as they are now
        if not self.row_outputs_on() or (not rows_all and (self._skip("rows_same") or self.opts.device != "cuda")):
            return {}, {}, {}
        roots = sorted(mat)
        reads = {lid: self._reads(self.lvs[lid], mat) for lid in roots}
        kreaders: Dict[int, List[int]] = {}
        for lid in roots:
            for a in reads[lid]:
                kreaders.setdefault(a, []).append(lid)
        head_of = {x: head for head, (ids, _) in groups.items() for x in ids}
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        taken: set = set()
        rowparts: Dict[int, List[int]] = {}
        rowpos: Dict[int, float] = {}
        rowonly: Dict[int, List[int]] = {}

        def row_shaped(h: LV, r: LV) -> bool:
            if h.shape is None or r.shape is None or len(r.shape) < 2:
                return False
            return tuple(h.shape) == tuple(r.shape[:-1]) or tuple(h.shape) == tuple(r.shape[:-1]) + (1,)

        def reduces(h: LV) -> bool:
            sub = [h] + self.inlined(h, mat)
            return any(m.heavy for m in sub) and not any(m.contract for m in sub)

        def pos_of(lid: int) -> float:
            head = head_of.get(lid, lid)
            return rowpos.get(head, self.lvs[head].pos)

        # TRUESTAR_ROW_OUTPUTS=update (with TRUESTAR_ROW_FUSION=1): a row value joins a kernel that reads the same tensor even when
        # no member reads the row value (a gradient's row sums and row flags as outputs of the
        # optimizer update). Measured slower than the default on an RTX 5070 Ti: the update then
        # runs as a row program (12.7 us against 6.7 us pointwise plus 1.7 us for the two row
        # values in a kernel of their own, AdamW over 1408 x 512), so it is off unless asked for.
        with_updates = os.environ.get("TRUESTAR_ROW_OUTPUTS", "1").strip().lower() == "update"
        heads = [lid for lid in roots if head_of.get(lid, lid) == lid]
        for rid in heads:
            r = self.lvs[rid]
            ids = groups[rid][0] if rid in groups else [rid]
            if r.leaf or r.kind != "f" or r.shape is None or len(r.shape) < 2 or rid in taken:
                continue
            full = [self.lvs[x] for x in ids]
            if any(m.heavy or m.contract or any(q.heavy or q.contract for q in self.inlined(m, mat)) for m in full):
                continue            # the head must be elementwise: its kernel becomes the row program
            if (r.fdtype or self.opts.dtype) == "float64":
                continue
            mine = set().union(*(reads[x] for x in ids))
            if not rows_all and not self._float32_only(r, [self.lvs[x] for x in ids], mine, self._caps_of(full)):
                continue
            big = {a for a in mine if self.lvs[a].shape is not None and tuple(self.lvs[a].shape) == tuple(r.shape)}
            cands = []
            for a in sorted(big):
                for q in kreaders.get(a, ()):
                    h = self.lvs[q]
                    if q in ids or q in taken or q in head_of or q in rowparts or q in cands:
                        continue
                    if h.leaf or h.kind not in "fb" or not row_shaped(h, r) or not reduces(h):
                        continue
                    if h.kind == "b" and h.need_true:
                        continue        # a step that is not a kernel reads it as a bool tensor
                    if (h.fdtype or self.opts.dtype) == "float64":
                        continue
                    if not rows_all and not self._float32_only(r, [h], reads[q], self._caps_of(full + [h])):
                        continue
                    if q not in mine and not with_updates:
                        continue        # no member reads it: it pairs with its sibling instead (_sibling_pairs)
                    cands.append(q)
            while cands:
                members = list(ids) + cands
                P = max(self.lvs[x].pos for x in members)
                last = max(members, key=lambda x: self.lvs[x].pos)
                inside = set(members)

                def fits(x: int) -> bool:
                    m = self.lvs[x]
                    if m.need_pos < P and x != last:
                        return False        # a step that is not a kernel reads it before the kernel runs
                    if any(q not in inside and pos_of(q) <= P for q in kreaders.get(x, ())):
                        return False        # a kernel outside reads it before the kernel runs
                    if m.pos < P:           # moved later: what it loads must not be held longer
                        for aid in reads[x]:
                            a = self.lvs[aid]
                            if aid in inside or a.shape is None or tuple(a.shape) != tuple(r.shape)                                     or aid in reads[last]:
                                continue
                            if a.leaf and a.value is not None and (self.is_param(a.value)
                                                                   or any(a.value is v for v in self.prog.inputs)):
                                continue
                            return False
                    return True

                bad = None
                if not all(fits(x) for x in members):
                    # the conditions get easier as the kernel runs earlier: drop the latest row
                    # value first; once the head is the last member, a row value that still does
                    # not fit is dropped itself
                    late = max(cands, key=lambda x: self.lvs[x].pos)
                    bad = late if self.lvs[late].pos >= P else next((x for x in cands if not fits(x)), late)
                if bad is None:
                    # a row value nothing outside the kernel reads is not stored
                    keep = [x for x in cands if self.lvs[x].must_mat
                            or any(q not in inside for q in kreaders.get(x, ()))]
                    # rowonly: with TRUESTAR_ROW_FUSION off only for the float32 row programs above
                    # (rows_same), whose in kernel sum is the one the row value's own kernel computes
                    if len(keep) < len(cands) and self._skip("rowonly") \
                            and (rows_all or self._skip("rows_same") or self._skip("rowonly_same")
                                 or self._has_16bit_copy(r)):
                        cands = []
                        break
                    try:
                        out_ids = groups[rid][1] if rid in groups else [rid]
                        stored = set(mat) - inside
                        k = self.kernel_for_group([self.lvs[x] for x in out_ids], stored,
                                                  [self.lvs[x] for x in keep])
                        p = gpu_plan(kir.canonicalize(k)[0])
                        if p.kind != "tile" or (keep and not getattr(p, "row_outputs", None)):
                            raise Unschedulable("not a row program")
                        break
                    except (kir.IRError, NotLowerable, Unschedulable):
                        bad = cands[-1]
                cands.remove(bad)
            if not cands:
                continue
            if keep:
                rowparts[rid] = keep
            if len(keep) < len(cands):
                rowonly[rid] = [x for x in cands if x not in keep]
            rowpos[rid] = max(self.lvs[x].pos for x in list(ids) + cands)
            for x in cands:
                # a member that reads a 16 bit row value used to load it from its buffer: inside
                # the kernel it reads the rounded number (expr, rnd_inline)
                if self.is_16bit(self.lvs[x]):
                    self.lvs[x].rnd_inline = True
            taken.update(cands)
            taken.update(ids)
        return rowparts, rowpos, rowonly

    # ---- the attention forward's log sum exp, for its backward
    def lse_on(self) -> bool:
        """The attention forward stores its rows' log sum exp for ``attention_grad`` on CUDA when the
        compiled backward takes it (``attention_bwd.attention_grad(..., lse=)``), also in a program
        compiled with ``recompute=`` (``Options.attention_lse``). TRUESTAR_ATTENTION_LSE=0 turns it off."""
        if self.opts.device != "cuda" or not self.opts.attention_lse \
                or os.environ.get("TRUESTAR_ATTENTION_LSE", "1").strip().lower() in ("0", "off", "false", "no"):
            return False
        import inspect
        from . import attention_bwd
        return "lse" in inspect.signature(attention_bwd.attention_grad).parameters

    def request_lse(self, node: Node) -> Optional[int]:
        """Called for an ``attention_grad(q, k, v, o, do)`` node: when ``o`` is, in this program, the
        output of the plain attention of the same q, k and v (no mask, the same scale and causal
        flag), ask that attention's kernel to also store each query row's natural log sum exp, and
        return the slot it will be in. The backward then skips the pass over all keys that
        recomputes it. None: nothing asked (the backward computes it itself, as before). ``_fuse``
        decides whether the kernel can (``lse_made``); a slot it did not make is dropped."""
        if not self.lse_on():
            return None
        o = node.inputs[3]
        lv = self.vals.get(id(o))
        if lv is None or lv.leaf or lv.node is None or lv.node.op != "attention" or lv.value is not o \
                or lv.id not in self.attention_scores:
            return None
        fwd = lv.node
        if any(a is not b for a, b in zip(fwd.inputs[:3], node.inputs[:3])) or fwd.inputs[3] is not None:
            return None
        if bool(fwd.attrs.get("is_causal", False)) != bool(node.attrs.get("is_causal", False)):
            return None
        e = self.shape_of(fwd.inputs[0])[-1]
        scale = fwd.attrs.get("scale")
        scale = float(scale) if scale is not None else (1.0 / math.sqrt(e) if isinstance(e, int) else None)
        if scale is None or scale != float(node.attrs["scale"]):
            return None
        if lv.id not in self.lse_requests:
            self.lse_requests[lv.id] = self.slot()
        return self.lse_requests[lv.id]

    def _kernel_with_lse(self, root: LV, mat) -> Optional[Any]:
        """root's attention kernel with a second output, ``log(sum_j exp(scores))`` per query row
        (float32, over the output's batch and query axes), or None when the backend does not plan
        the pair as one attention program (``triton_backend._plan_attention_lse``): then root keeps
        its one output kernel."""
        s_lv = self.attention_scores.get(root.id)
        if s_lv is None or s_lv.id in mat or root.kind != "f" or len(root.shape) < 3:
            return None
        try:
            axes = tuple(K.axis(f"o{root.id}_{k}", s) for k, s in enumerate(root.shape))
            e = self.expr(root, axes, mat, root)
            dt = root.fdtype or self.opts.dtype
            j = K.axis(f"l{root.id}_j", s_lv.shape[-1])
            scores = self.expr(s_lv, axes[:-1] + (j,), mat, root)
            lse = K.log(kir.Reduce("sum", j, K.exp(scores)))
            k = K.kernel(self.kernel_name(root), [K.output(f"o{root.id}", axes, e, dt),
                                                  K.output(f"l{root.id}", axes[:-1], lse, "float32")])
            p = gpu_plan(kir.canonicalize(k)[0])
        except (kir.IRError, NotLowerable, Unschedulable):
            return None
        return k if getattr(p, "lse", None) is not None else None

    # ---- kernels with several outputs
    def multi_output_on(self) -> bool:
        """Kernels with several outputs are formed for CUDA programs and, with the CPU loop nests
        on (TRUESTAR_CPU_TILE, the default) and no compiled in checks, for CPU programs, where the
        outputs share one loop nest (kernel/cpu_backend.py emit_fused: an AdamW update is one pass
        over the param instead of three). TRUESTAR_MULTI_OUTPUT=0 turns them off: one kernel per
        stored value, as before; =all also forms them with TRUESTAR_CPU_TILE=0, where each output
        keeps its own loop nest."""
        v = os.environ.get("TRUESTAR_MULTI_OUTPUT", "1").strip().lower()
        if v in ("0", "off", "false", "no"):
            return False
        if v in ("all", "force"):
            return self.opts.device in ("cuda", "cpu")
        if self.opts.device == "cpu":
            from ..kernel import cpu_backend
            # compiled in checks keep a loop nest per output (emit_fused refuses them), where the
            # head would recompute its members: one kernel per value there, as before
            return cpu_backend.tile_enabled() and not self.opts.checks
        return self.opts.device == "cuda"

    def _output_groups(self, mat) -> Dict[int, Tuple[List[int], List[int]]]:
        """{head id: (ids of the values its kernel computes, sorted, the head last; the ids among
        them it stores)}.

        A stored elementwise value read by another stored elementwise value of the same shape and
        float dtype joins its reader's kernel: an AdamW update's new moments are read by the new
        param, a momentum SGD's new buffer by the new param, so each parameter's update is one
        kernel that reads the gradient, the param and the old slots once and writes every new value
        (one launch and one pass over memory instead of one per slot, and the param kernel no
        longer loads the moments the kernel before it just stored).

        Only values the program returns are written this way (an optimizer's new state is; a member
        nothing outside the group reads is not stored at all). A value kept for a later reader, such
        as an activation the backward pass needs, keeps its own kernel: the memory passes that drop
        and recompute one value per step (docs/MEMORY.md) rely on that, and nothing was measured
        for such programs.

        What makes that the same computation:

        * the value keeps its rounding: it is stored in the dtype the kernel computes in (float32,
          or float64 for a float64 kernel), so the number the reader uses is the number stored
          (``_keeps_rounding``'s rule, with one dtype for all outputs so the kernel's arithmetic
          width is every output's);
        * nothing else needs it earlier: the group's kernel runs at its head's position, the last of
          the group, so every other reader of a member (a kernel, or a step that is not a kernel,
          through ``need_pos``) must come after the head, or be in the group itself;
        * nothing is held across other work: either no other step lies between the group's first
          value and its head (``adjacent``), or the values only the members read are covered by the
          members' own delayed buffers (``lingers``). What can still grow: the one launch allocates
          all its outputs before it releases what its earlier members read, so when the outputs are
          not written in place a call's peak can be higher by those values (a mixed precision
          step's 16 bit gradient, one parameter's worth). A donated call, which is how a training
          step runs, writes every output over its old buffer and plans the same peak as before;
        * no reduction and no product anywhere in the group, and the backend accepts the kernel as
          a pointwise tile program; otherwise the values keep their own kernels.

        A program output computed earlier from a full sized value the head also reads joins too,
        though the head does not read it (a float16 step's new param and new momentum, each a
        select between the old value and the same candidate).

        Each output is still checked against float64 with its own bound (compiler/runtime.py
        ``_kernel_step``, kernel/verify.py ``output_tolerances``)."""
        if not self.multi_output_on():
            return {}
        roots = sorted(mat)
        reads = {lid: self._reads(self.lvs[lid], mat) for lid in roots}
        kreaders: Dict[int, List[int]] = {}      # stored value: roots of the kernels that load it
        for lid in roots:
            for a in reads[lid]:
                kreaders.setdefault(a, []).append(lid)
        plain: Dict[int, bool] = {}

        def ok(lv: LV) -> bool:
            hit = plain.get(lv.id)
            if hit is None:
                hit = (not lv.leaf and lv.value is not None and lv.kind == "f" and bool(lv.shape)
                       and self._BITS.get(lv.fdtype or self.opts.dtype, 0) >= 32)
                if hit:
                    sub = [lv] + self.inlined(lv, mat)
                    hit = not any(m.heavy or m.contract for m in sub) and not any(
                        m.node is not None and m.node.op == "cast" and m.node.attrs.get("directed") for m in sub)
                plain[lv.id] = hit
            return hit

        head_of: Dict[int, int] = {}
        groups: Dict[int, List[int]] = {}

        def position(lid: int) -> float:
            return self.lvs[head_of.get(lid, lid)].pos

        def joins(x: LV, r: LV, allowed: set) -> bool:
            if not ok(x) or x.shape != r.shape or (x.fdtype or self.opts.dtype) != (r.fdtype or self.opts.dtype):
                return False
            if x.need_pos < r.pos:
                return False            # a step that is not a kernel reads it before the head runs
            return all(q in allowed or position(q) > r.pos for q in kreaders.get(x.id, ()))

        # positions of everything that becomes a step: the stored values' kernels and the outputs of
        # the steps that are not kernels (leaves made after the program's inputs and params)
        import bisect
        steps_at = sorted(lv.pos for lv in self.lvs if lv.id in mat or (lv.leaf and lv.pos > self._body_pos))

        def adjacent(ids: set, r: LV) -> bool:
            """No other step lies between the group's first value and its head, so running the
            members at the head's position holds nothing across another step's work."""
            lo = min(self.lvs[x].pos for x in ids)
            between = bisect.bisect_left(steps_at, r.pos) - bisect.bisect_right(steps_at, lo)
            return between == len(ids) - 2

        def stored_of(ids: List[int]) -> List[int]:
            """The members the group's kernel writes: its head, and every member something outside
            the group reads (another kernel, a step that is not a kernel, the program's outputs).
            A member read only inside the group is computed there and never stored."""
            inside = set(ids)
            return [x for x in ids if x == ids[-1] or self.lvs[x].must_mat
                    or any(q not in inside for q in kreaders.get(x, ()))]

        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}

        def lingers(pool: List[List[int]], r: LV, inside: set) -> Optional[List[int]]:
            """Other steps run between the group's members and its head: would computing the members
            at the head's position hold more memory in between? It delays the allocation of every
            stored member's buffer and the release of every full sized value only members read. As
            many such values, each of the outputs' size, as there are delayed buffers are covered
            (the old param under the new param, the old moment under the new one: the same bytes
            either way); anything more is refused. A value counts as released by the members unless
            the head reads it too, a kernel outside the group reads it at or after the head, the
            program returns it, or it is a param (never released). Scalars are not counted.
            Returns the group to leave out, or None when nothing lingers."""
            last, delayed = set(), 0
            for g in sorted(pool, key=lambda g: self.lvs[g[0]].pos):
                for xid in g:
                    for aid in reads[xid]:
                        a = self.lvs[aid]
                        if aid in inside or aid in last or not a.shape or all(s == 1 for s in a.shape):
                            continue
                        if aid in reads[r.id] or aid in finals \
                                or (a.leaf and a.value is not None and self.is_param(a.value)):
                            continue
                        if any(q not in inside and position(q) >= r.pos for q in kreaders.get(aid, ())):
                            continue
                        if a.shape != r.shape:
                            return g
                        last.add(aid)
                    if self.lvs[xid].must_mat or any(q not in inside for q in kreaders.get(xid, ())):
                        delayed += 1
            return min(pool, key=lambda g: self.lvs[g[0]].pos) if len(last) > delayed else None

        for rid in roots:
            r = self.lvs[rid]
            if rid not in finals or not ok(r):
                continue
            # the stored values the head reads, and the ones those read in turn (a decayed gradient
            # g + wd p that both moments read: inside the group it is computed once and not stored)
            pool, seen, frontier = [], {rid}, [rid]
            while frontier:
                nxt = []
                for lid in frontier:
                    for aid in sorted(reads[lid]):
                        if aid in seen or aid not in mat or aid in head_of:
                            continue    # a leaf, or a value another group's kernel already writes
                        if not ok(self.lvs[aid]) or self.lvs[aid].shape != r.shape:
                            continue    # cannot join: not looked through either
                        g = groups.get(aid, [aid])
                        seen.update(g)
                        pool.append(g)
                        nxt.extend(g)
                frontier = nxt
            # earlier program outputs computed from a full sized value the head reads too, though the
            # head does not read them: a float16 step's new param and new momentum each select between
            # the old value and the candidate (the overflow skip); both read the gradient and the old
            # momentum, and both compute the candidate
            for aid in sorted(reads[rid]):
                if self.lvs[aid].shape != r.shape:
                    continue            # a scalar every update reads (the learning rate) links nothing
                for q in kreaders.get(aid, ()):
                    if q < rid and q in finals and q not in seen and q not in head_of \
                            and ok(self.lvs[q]) and self.lvs[q].shape == r.shape:
                        g = groups.get(q, [q])
                        seen.update(g)
                        pool.append(g)
            while pool:
                allowed = {rid} | {x for g in pool for x in g}
                bad = next((g for g in pool if not all(joins(self.lvs[x], r, allowed) for x in g)), None)
                if bad is None:         # a member that would be stored without being a program output
                    bad = next((g for g in pool if any(
                        x not in finals and (self.lvs[x].must_mat or any(q not in allowed for q in kreaders.get(x, ())))
                        for x in g)), None)
                if bad is None and not adjacent(allowed, r):
                    bad = lingers(pool, r, allowed)
                if bad is None:
                    break
                pool.remove(bad)
            if not pool:
                continue
            ids = sorted({x for g in pool for x in g} | {rid})
            outs = stored_of(ids)
            if len(outs) > MULTI_OUTPUT_MAX or not all(x in finals for x in outs):
                continue
            try:
                k = self.kernel_for_group([self.lvs[x] for x in outs], set(mat) - set(ids))
                if k.reduces():
                    continue
                if self.opts.device != "cpu":
                    gpu_plan(kir.canonicalize(k)[0])
            except (kir.IRError, NotLowerable, Unschedulable):
                continue
            for g in pool:
                groups.pop(g[-1], None)
            for x in ids[:-1]:
                head_of[x] = rid
            groups[rid] = ids
        return {head: (ids, stored_of(ids)) for head, ids in groups.items()}

    # ---- the optimizer update inside the weight gradient kernel
    def wgrad_update_on(self) -> bool:
        """The update of a param runs in the epilogue of the kernel that computes its gradient
        (``_wgrad_groups``) where kernels with several outputs are formed (``multi_output_on``);
        TRUESTAR_WGRAD_UPDATE=0 turns it off. CUDA only: a Triton kernel computes in float32
        throughout, so the gradient in a register is the gradient a store and a load give. The CPU
        loops mix widths (a loaded value is float32, a sum or a rounded value float64), so an update
        there would see the gradient in float64 and its bits would change (measured: the second
        AdamW step's first moments). With compiled in checks a 16 bit gradient must stay stored (its
        overflow check sits on that store, _wgrad_groups). Needs the fpstrict stage hook
        (truestar/fpstrict.py), which keeps every multiply and add rounded on its own."""
        v = os.environ.get("TRUESTAR_WGRAD_UPDATE", "1").strip().lower()
        if v in ("0", "off", "false", "no") or self.opts.device != "cuda" \
                or not self.multi_output_on() or self.opts.platform:
            return False
        # ptxas contracts packed float32 code (mul.rn.f32x2 into the add after it) on sm_100 and
        # newer, so the fused kernel could round the update once where the separate kernels round
        # twice; the fpstrict stage hook scalarizes that code. Without the hook (a Triton without
        # stage hooks) the update stays a kernel of its own. install(), not installed(): the
        # package's deferred install misses when importlib.util.find_spec("triton") runs before
        # the import (torch's has_triton does), and this program's kernels are compiled after here.
        from .. import fpstrict
        return fpstrict.install()

    def _wgrad_groups(self, mat, groups, busy=frozenset(), runs_at=None):
        """(groups, positions): ``_output_groups``'s groups, where an update that reads a weight
        gradient also computes that gradient, and {kernel root id: step position} for the kernels
        that move.

        An update kernel (an optimizer's new param and slots, or one new value of its own) that
        reads exactly one stored matrix product of its own shape, and otherwise only the program's
        inputs and params and scalars computed from those alone, takes the product in: one
        contraction kernel whose epilogue applies the update to the float32 accumulator and writes
        the new param and slots (triton_backend._plan_contraction with several outputs). The
        gradient tensor is then not written at all, unless something else reads it (a gradient norm,
        a non finite check, a program output): then the same kernel stores it too.

        The bits are those of the separate kernels: the product's K walk is the product's own (one
        plan, one default; a tuned config moves only the output tile, warps, stages and program
        order, which keep the summation order, so kernel/compiler.py tunes the fused kernel on its
        own epilogue rather than reusing the product's tile), and the epilogue computes the update
        from the accumulator, which is the number the product would store. A gradient declared in 16 bits is rounded to that dtype first
        (``rnd_inline``), as its store would round it.

        Where it runs: at the gradient's position, in the backward pass, so the product's inputs are
        not held to the end of the step; or right after the last kernel that still reads a tensor the
        update replaces (a float32 step's data gradient reads the old weight after the weight
        gradient), so the new values keep taking the old buffers. When a step that is not a kernel
        reads such a tensor (a view other steps read through), the last reader is not known here
        and the update keeps its own kernel. The update's other inputs must exist there: the old param
        and slots and the learning rate are program inputs; the scalar kernels it reads (an Adam
        step's bias corrections, AdamW's decay) are computed from program inputs alone, so they move
        before the first such kernel. An update that reads anything else (a global norm for
        clipping, a loss scaler's overflow flag, a gradient made by a cat) keeps its own kernel."""
        self.wgrad_heads = set()
        if not self.wgrad_update_on():
            return groups, {}
        finals = {self.vals[id(v)].id for v in self.prog.outputs if not self.vals[id(v)].leaf}
        in_group = {x for ids, _ in groups.values() for x in ids} | set(busy)
        kreaders: Dict[int, List[int]] = {}
        for lid in sorted(mat):
            for a in self._reads(self.lvs[lid], mat):
                kreaders.setdefault(a, []).append(lid)
        cands = {h: (list(ids), list(outs)) for h, (ids, outs) in groups.items()}
        for lid in sorted(mat):
            lv = self.lvs[lid]
            if lid in in_group or lid not in finals or lv.kind != "f" or not lv.shape or lv.heavy \
                    or lv.contract or lv.leaf or lv.value is None:
                continue
            if self._BITS.get(lv.fdtype or self.opts.dtype, 0) < 32:
                continue
            cands[lid] = ([lid], [lid])

        def true_leaf(a: LV) -> bool:
            return a.leaf and a.pos <= self._body_pos      # a program input or param

        memo: Dict[int, bool] = {}

        def early(aid: int) -> bool:
            """Computable before any kernel: a program input, or a scalar kernel over such values."""
            hit = memo.get(aid)
            if hit is None:
                a = self.lvs[aid]
                if true_leaf(a):
                    hit = True
                elif aid not in mat or aid in in_group or a.leaf or a.contract or a.heavy \
                        or (a.shape and any(s != 1 for s in a.shape)):
                    hit = False
                else:
                    memo[aid] = False       # no cycle can make it early
                    hit = all(early(b) for b in self._reads(a, mat))
                memo[aid] = hit
            return hit

        def scalars(aids) -> set:
            out, todo = set(), list(aids)
            while todo:
                a = todo.pop()
                if a in out or true_leaf(self.lvs[a]):
                    continue
                out.add(a)
                todo.extend(self._reads(self.lvs[a], mat))
            return out

        new_groups = dict(groups)
        where: Dict[int, float] = {}
        moved: set = set()
        used: set = set()
        for head in sorted(cands):
            ids, outs = cands[head]
            stored = set(mat) - set(ids)
            rd: set = set()
            for x in outs:
                rd |= self._reads(self.lvs[x], stored)
            hv = self.lvs[head]
            gs = [a for a in rd if a in mat and self.lvs[a].contract and self.lvs[a].shape == hv.shape]
            if len(gs) != 1:
                continue
            gid = gs[0]
            g = self.lvs[gid]
            gdt = g.fdtype or self.opts.dtype
            if gid in used or gid in in_group or g.kind != "f" or self._BITS.get(gdt, 0) not in (16, 32) \
                    or gid in self.lse_requests or g.value is None:
                continue
            if not all(early(a) for a in rd - {gid}):
                continue
            at, inside, seen_all = g.pos, set(ids) | {gid}, True
            for a in rd - {gid}:
                la = self.lvs[a]
                if not la.leaf or la.shape != hv.shape:
                    continue
                if la.need_pos < math.inf:
                    seen_all = False
                for q in kreaders.get(a, ()):
                    if q not in inside:
                        at = max(at, (runs_at or {}).get(q, self.lvs[q].pos) + 0.25)
            if not seen_all:
                continue
            if at > g.pos and (g.need_pos < at or any(
                    q not in inside and (runs_at or {}).get(q, self.lvs[q].pos) < at for q in kreaders.get(gid, ()))):
                continue            # something reads the gradient before the update may run
            keep = g.must_mat or gid in finals or g.need_pos < math.inf \
                or any(q not in ids for q in kreaders.get(gid, ()))
            if self.opts.checks and self._BITS[gdt] == 16 and not keep:
                continue            # its overflow check sits on the 16 bit store, made only when stored
            new_ids = sorted(set(ids) | {gid})
            new_outs = ([gid] if keep else []) + list(outs)
            # program outputs computed from the update's values and program inputs alone (a mixed
            # precision step's 16 bit copy of the new weight, train/step.py _weight_copies) are stored
            # by the same kernel: one more store from the registers, no pass over the new weight
            for q in sorted(kreaders.get(head, ())):
                lq = self.lvs[q]
                if q in finals and q not in in_group and q not in cands and q not in new_ids \
                        and lq.kind == "f" and lq.shape == hv.shape and not lq.heavy and not lq.contract \
                        and lq.value is not None and not any(m.heavy or m.contract for m in self.inlined(lq, mat)) \
                        and all(a in new_ids or early(a) for a in self._reads(lq, mat)) \
                        and len(new_outs) < MULTI_OUTPUT_MAX:
                    # the value it replaces (the old copy: a program input of its shape and dtype the
                    # update does not read) is still read by the forward and the data gradient. Run
                    # after its last reader, so the new copy may take its buffer, or keep its own kernel
                    qdt = lq.fdtype or self.opts.dtype
                    q_at, ok = at, True
                    for lid2, a in enumerate(self.lvs):
                        if not true_leaf(a) or a.shape != lq.shape or a.kind != "f" \
                                or (a.fdtype or self.opts.dtype) != qdt or lid2 in rd:
                            continue
                        if a.need_pos < math.inf:
                            ok = False          # a step that is not a kernel reads it: its last reader is unknown here
                            break
                        for r2 in kreaders.get(lid2, ()):
                            if r2 not in inside:
                                q_at = max(q_at, (runs_at or {}).get(r2, self.lvs[r2].pos) + 0.25)
                    if not ok or (q_at > g.pos and (g.need_pos < q_at or any(
                            r2 not in inside and (runs_at or {}).get(r2, self.lvs[r2].pos) < q_at
                            for r2 in kreaders.get(gid, ())))):
                        continue        # its own kernel, as without the fusion
                    at = q_at
                    new_ids = new_ids[:-1] + [q, head]
                    new_outs = new_outs[:-1] + [q, head]
            if len(new_outs) > MULTI_OUTPUT_MAX:
                continue
            was = g.rnd_inline
            if self._BITS[gdt] == 16:
                g.rnd_inline = True
            try:
                k = self.kernel_for_group([self.lvs[x] for x in new_outs], set(mat) - set(new_ids))
                if self.opts.device != "cpu":
                    p = gpu_plan(kir.canonicalize(k)[0])
                    if p.kind != "contraction":
                        raise Unschedulable("not one product")
                    alone = gpu_plan(kir.canonicalize(self.kernel_for(g, mat))[0])
                    if alone.kind != "contraction":
                        raise Unschedulable("the gradient alone is not one product")
            except (kir.IRError, NotLowerable, Unschedulable):
                g.rnd_inline = was
                continue
            new_groups[head] = (new_ids, new_outs)
            where[head] = at
            self.wgrad_heads.add(head)
            used.add(gid)
            moved |= scalars(rd - {gid})
        if where and moved:
            # the scalars the moved updates read run before the first of them, in their own order
            first = min(where.values())
            for rank, aid in enumerate(sorted(moved, key=lambda a: self.lvs[a].pos)):
                if self.lvs[aid].pos > first:
                    where[aid] = first - 0.4 + 1e-4 * rank
        return new_groups, where


# Ops whose kernels read an operand at their own index or reduce it: a layout result read only by
# these never has to be a tensor (Lowering._view_wanted).
VIEW_READERS = frozenset(set(UNARY) | set(BINARY) | {"cast", "pow", "where", "logical_not", "sum", "mean", "cat"})
VIEW_RULES: Dict[str, Callable] = {}    # filled by view_rules.py

from . import conv_rules  # noqa: E402,F401  (registers the convolution and pooling rules)
from . import coverage_rules  # noqa: E402,F401  (masks, padding, scatters, pow: op coverage work)
from . import view_rules  # noqa: E402,F401  (slice, reshape, permute, expand as index maps)
