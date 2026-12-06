"""Truestar IR to ONNX, written node by node from the verified program.

Opsets (``write(low, opset)``):

* 17: plain ops only. Attention, RMS norm, rotary embedding and linear attention are written as
  their exact decompositions (MatMul and Softmax; ReduceMean and Sqrt; Slice, Neg and Concat; a
  Scan over the time axis).
* 23: the same program with ONNX's own ``Attention``, ``RMSNormalization`` and
  ``RotaryEmbedding`` where the verified program has that structure (``structure`` below says how
  each is recognized), so a runtime can run its fused kernels.
* 27: also ``LinearAttention`` for the linear attention and state space recurrences (Gated
  DeltaNet, Mamba 2 SSD, gated linear attention).

The IR version is pinned per opset (8, 11, 13: the version of the onnx release that introduced
the opset), never the newest the installed onnx writes, so an older runtime can still load it.

Every symbolic dim stays symbolic. A shape that needs a symbol (a reshape target, an expand, an
arange length, a slice bound) reads it at run time from the input that carries it (``Shape``),
with the program's arithmetic on dims (``B*T``, ``T - 1``, ``T // 2``) written as integer ops.

Ops without an exact ONNX form are refused (TS1412), never approximated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from ..._sympy import is_a, sympy
from ...ir.core import Node, Value, is_const
from .lower import Lowered, LoweringError, pair

T = "onnx"
OPSET = 17          # the default for a program with no structure op (kept from 0.2)
OPSETS = (17, 23, 27)
IR_FOR = {17: 8, 23: 11, 27: 13}
LINATTN_OPS = ("linear_attention", "linear_attention_state")

_UNARY = {"relu": "Relu", "sigmoid": "Sigmoid", "tanh": "Tanh", "exp": "Exp", "neg": "Neg", "abs": "Abs",
          "sqrt": "Sqrt", "sin": "Sin", "cos": "Cos", "log": "Log", "erf": "Erf", "reciprocal": "Reciprocal",
          "logical_not": "Not"}
_BINARY = {"add": "Add", "sub": "Sub", "mul": "Mul", "div": "Div", "maximum": "Max", "minimum": "Min",
           "eq": "Equal", "lt": "Less", "gt": "Greater", "le": "LessOrEqual", "ge": "GreaterOrEqual",
           "logical_and": "And", "logical_or": "Or"}


HANDLED = set(_UNARY) | set(_BINARY) | {
    "rsqrt", "frozen", "contiguous", "clone", "ne", "pow", "gelu", "silu", "clamp", "linear", "matmul", "conv2d",
    "batch_norm", "layer_norm", "rms_norm", "max_pool2d", "adaptive_avg_pool2d", "mean", "sum", "amax", "amin",
    "softmax", "log_softmax", "reshape", "permute", "select", "slice", "cat", "expand", "where", "cast", "arange",
    "full", "full_like", "vector_norm", "index", "index_select", "attention", "cumsum", "slice_scatter",
    "select_scatter", "causal_conv_state", "triu", "tril"} | set(LINATTN_OPS)

# element types ONNX Runtime's CPU Trilu kernel takes; any other dtype keeps the band with a Where
_TRILU_DTYPES = (torch.float32, torch.float64, torch.int64, torch.bool)


def _onnx():
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError:
        from ...deps import MissingDependencyError

        raise MissingDependencyError("onnx", "Writing a .onnx file (truestar export --to onnx)",
                                     extra="onnx") from None
    return onnx, TensorProto, helper, numpy_helper


def onnx_max_opset() -> int:
    """The newest default domain opset the installed onnx package defines (it writes and checks)."""
    onnx = _onnx()[0]
    return int(onnx.defs.onnx_opset_version())


def _elem(dtype: torch.dtype) -> int:
    _, TP, _, _ = _onnx()
    return {torch.float32: TP.FLOAT, torch.float64: TP.DOUBLE, torch.float16: TP.FLOAT16,
            torch.int64: TP.INT64, torch.int32: TP.INT32, torch.bool: TP.BOOL, torch.int8: TP.INT8,
            torch.uint8: TP.UINT8}[dtype]


_NPD = {torch.float32: np.float32, torch.float64: np.float64, torch.float16: np.float16, torch.int64: np.int64,
        torch.int32: np.int32, torch.bool: np.bool_}


def _dims(shape) -> List:
    return [int(d) if is_const(d) else str(d).replace(" ", "") for d in shape]


def _sym(d) -> bool:
    return is_a(d, "Basic") and not d.is_Integer


# ----------------------------------------------------------------------------- structure

@dataclass
class Structure:
    """What the writer recognized in the program: node groups it writes as one ONNX op.

    ``rms``: anchor node name -> (input value, weight value or None, eps, number of normalized
    trailing dims). ``rope``: anchor node name -> (input value, frequency value ``f``). ``causal``:
    attention node names whose mask is the top left causal mask of a square score matrix.
    ``covered``: node names folded into an anchor (not written on their own)."""

    rms: Dict[str, tuple] = field(default_factory=dict)
    rope: Dict[str, tuple] = field(default_factory=dict)
    causal: Set[str] = field(default_factory=set)
    cconv: Dict[str, tuple] = field(default_factory=dict)
    covered: Set[str] = field(default_factory=set)

    def counts(self) -> Dict[str, int]:
        """How many node groups of each kind were recognized."""
        return {"RMSNormalization": len(self.rms), "RotaryEmbedding": len(self.rope),
                "causal Attention": len(self.causal), "CausalConvWithState": len(self.cconv)}

    def reads(self, n: Node) -> List[Value]:
        """The values the ONNX form of node n reads."""
        name = n.output.name
        if name in self.rms:
            x, w = self.rms[name][:2]
            return [v for v in (x, w) if v is not None]
        if name in self.rope:
            x, f = self.rope[name]
            return [x] if isinstance(f, tuple) else [x, f]
        if name in self.cconv:
            return [v for v in self.cconv[name][:3] if v is not None]
        if name in self.causal:
            return list(n.inputs[:3])
        return [v for v in n.inputs if v is not None]


class _Graph:
    def __init__(self, low: Lowered):
        self.low = low
        self.prod: Dict[str, Node] = {n.output.name: n for n in low.nodes}
        self.uses: Dict[str, List[Node]] = {}
        for n in low.nodes:
            for i in n.inputs:
                if i is not None:
                    self.uses.setdefault(i.name, []).append(n)
        self.outs = {v.name for v in low.outputs}

    def p(self, v: Optional[Value]) -> Optional[Node]:
        return None if v is None else self.prod.get(v.name)

    def only_in(self, v: Value, group: Set[str]) -> bool:
        """v is read only by nodes of ``group`` and is not a program output."""
        return v.name not in self.outs and all(u.output.name in group for u in self.uses.get(v.name, []))

    def const_np(self, v: Optional[Value]):
        if v is None or v.name not in self.low.consts:
            return None
        return self.low.consts[v.name].detach().double().numpy()

    def through_casts(self, v: Value, chain: List[Node]) -> Value:
        """Step back over casts that do not change the dtype (float32 to float32)."""
        while True:
            n = self.p(v)
            if n is None or n.op != "cast" or n.inputs[0].type.dtype != n.output.type.dtype:
                return v
            chain.append(n)
            v = n.inputs[0]


def _same_shape(a: Value, b: Value) -> bool:
    return a.type.rank == b.type.rank and all(_same(x, y) for x, y in zip(a.type.shape, b.type.shape))


def _same(a, b) -> bool:
    try:
        return bool(sympy.simplify(sympy.sympify(a) - sympy.sympify(b)) == 0)
    except Exception:
        return str(a) == str(b)


def _match_rms(G: _Graph, n: Node):
    """y = w * (x * rsqrt(mean(x*x, trailing k dims, keepdim) + eps)), with identity casts allowed
    around x and the normalized value; w a constant over the normalized dims, or no w."""
    if n.op != "mul":
        return None
    chain: List[Node] = [n]
    a, b = n.inputs
    w = None
    for wv, other in ((a, b), (b, a)):
        if G.const_np(wv) is not None and G.p(G.through_casts(other, [])) is not None and \
                G.p(G.through_casts(other, [])).op == "mul":
            w, inner = wv, other
            break
    if w is None:
        inner_node = n
    else:
        inner = G.through_casts(inner, chain)
        inner_node = G.p(inner)
        if inner_node is None or inner_node.op != "mul":
            return None
        chain.append(inner_node)
    xa, xb = inner_node.inputs
    for x0, r in ((xa, xb), (xb, xa)):
        rn = G.p(r)
        if rn is None or rn.op != "rsqrt":
            continue
        an = G.p(rn.inputs[0])
        if an is None or an.op != "add":
            continue
        eps = None
        for m, e in (an.inputs, an.inputs[::-1]):
            ev = G.const_np(e)
            if ev is not None and ev.size == 1 and G.p(m) is not None and G.p(m).op == "mean":
                eps, mv = float(ev.reshape(())), m
                break
        if eps is None:
            continue
        mn = G.p(mv)
        if not mn.attrs.get("keepdim"):
            continue
        sq = G.p(mn.inputs[0])
        if sq is None or sq.inputs[0].name != x0.name:
            continue
        if sq.op == "mul":
            if sq.inputs[1].name != x0.name:
                continue
        elif sq.op == "pow":
            ev2 = G.const_np(sq.inputs[1])
            if ev2 is None or ev2.size != 1 or float(ev2.reshape(())) != 2.0:
                continue
        else:
            continue
        rank = x0.type.rank
        dims = mn.attrs.get("dims")
        dims = sorted({int(d) % rank for d in (range(rank) if dims is None or len(dims) == 0 else dims)})
        k = len(dims)
        if dims != list(range(rank - k, rank)) or k == 0 or k == rank:
            continue
        if not (x0.type.dtype == n.output.type.dtype and x0.type.dtype.is_floating_point):
            continue
        group = {c.output.name for c in chain} | {rn.output.name, an.output.name, mn.output.name, sq.output.name}
        # x itself may be an identity cast read only inside the group
        xin = x0
        xc = G.p(x0)
        if xc is not None and xc.op == "cast" and xc.inputs[0].type.dtype == x0.type.dtype and \
                G.only_in(x0, group):
            group.add(xc.output.name)
            xin = xc.inputs[0]
        inner_vals = [G.prod[g].output for g in group if g != n.output.name]
        if not all(G.only_in(v, group) for v in inner_vals):
            continue
        trailing = [x0.type.shape[d] for d in dims]
        if w is not None:
            wa = G.const_np(w)
            if wa.ndim > rank or any(s != 1 for s in wa.shape[:max(wa.ndim - k, 0)]):
                continue
            want = [int(d) if is_const(d) else -1 for d in trailing]
            got = list(wa.shape[-k:]) if wa.ndim >= k else [1] * (k - wa.ndim) + list(wa.shape)
            if any(g != t for g, t in zip(got, want)):
                continue
        return (xin, w, eps, k), group - {n.output.name}
    return None


def _match_rope(G: _Graph, n: Node):
    """y = x * C + cat(-x[..., h:], x[..., :h]) * S, x [B, H, T, D] with D = 2h, C = cos(cat(f, f)),
    S = sin(cat(f, f)) for one f [T, h] or [B, T, h] (identity casts and size 1 reshapes allowed),
    so C's two halves are equal and the rotation is ONNX's rotate half form."""
    if n.op != "add":
        return None
    m1, m2 = (G.p(v) for v in n.inputs)
    if m1 is None or m2 is None or m1.op != "mul" or m2.op != "mul":
        return None
    for ma, mb in ((m1, m2), (m2, m1)):
        for x, c in (ma.inputs, ma.inputs[::-1]):
            for r, s in (mb.inputs, mb.inputs[::-1]):
                got = _rope_parts(G, x, c, r, s)
                if got is None:
                    continue
                (f, inner) = got
                group = {ma.output.name, mb.output.name} | inner
                if all(G.only_in(G.prod[g].output, group | {n.output.name}) for g in group):
                    return (x, f), group
    return None


def _trig_source(G: _Graph, v: Value, op: str) -> Optional[Value]:
    """The f of ``op(cat(f, f))`` behind v, through identity casts and reshapes that only add or
    drop size 1 dims."""
    while True:
        nd = G.p(v)
        if nd is None:
            return None
        if nd.op == "cast" and nd.inputs[0].type.dtype == nd.output.type.dtype:
            v = nd.inputs[0]
            continue
        if nd.op == "reshape":
            a = [d for d in nd.inputs[0].type.shape if not (is_const(d) and int(d) == 1)]
            b = [d for d in nd.output.type.shape if not (is_const(d) and int(d) == 1)]
            if len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b)):
                v = nd.inputs[0]
                continue
            return None
        if nd.op == "mul" and nd.inputs[0].type.dtype == nd.output.type.dtype:
            # a scale that is exactly 1 (transformers' attention_scaling of plain rotary
            # embeddings; folded into the tables when T is static, kept as a multiply when it is not)
            one = [G.const_np(i) for i in nd.inputs]
            if one[1] is not None and one[1].size == 1 and float(one[1].reshape(-1)[0]) == 1.0 \
                    and _same_shape(nd.inputs[0], nd.output):
                v = nd.inputs[0]
                continue
            if one[0] is not None and one[0].size == 1 and float(one[0].reshape(-1)[0]) == 1.0 \
                    and _same_shape(nd.inputs[1], nd.output):
                v = nd.inputs[1]
                continue
            return None
        break
    if nd.op != op:
        return None
    z = G.p(nd.inputs[0])
    if z is None or z.op != "cat" or len(z.inputs) != 2 or z.inputs[0].name != z.inputs[1].name:
        return None
    if int(z.attrs.get("dim", 0)) % z.output.type.rank != z.output.type.rank - 1:
        return None
    return z.inputs[0]


def _rope_parts(G: _Graph, x: Value, c: Value, r: Value, s: Value):
    if x.type.rank != 4 or not x.type.dtype.is_floating_point:
        return None
    D = x.type.shape[-1]
    if not is_const(D) or int(D) % 2:
        return None
    h = int(D) // 2
    cat = G.p(r)
    if cat is None or cat.op != "cat" or len(cat.inputs) != 2 or int(cat.attrs.get("dim", 0)) % 4 != 3:
        return None
    neg, lo = G.p(cat.inputs[0]), G.p(cat.inputs[1])
    if neg is None or lo is None or neg.op != "neg" or lo.op != "slice":
        return None
    hi = G.p(neg.inputs[0])
    if hi is None or hi.op != "slice":
        return None
    for sl, start, end in ((hi, h, None), (lo, None, h)):
        a = sl.attrs
        if sl.inputs[0].name != x.name or int(a["dim"]) % 4 != 3 or (a.get("step") or 1) != 1:
            return None
        st, en = a.get("start"), a.get("end")
        st = 0 if st is None else st
        if start is None:
            if st != 0 or en != h:
                return None
        elif st != h or en not in (None, int(D)) and not (isinstance(en, int) and en >= int(D)):
            return None
    inner = {cat.output.name, neg.output.name, lo.output.name, hi.output.name}
    cc, sc = G.const_np(c), G.const_np(s)
    if cc is not None and sc is not None:
        # folded tables: the rotate half form holds when each table's two halves are equal
        T_ = x.type.shape[2]
        tabs = []
        for t in (cc, sc):
            t = t.reshape([d for i, d in enumerate(t.shape) if not (d == 1 and i < t.ndim - 2)] or [1])
            if t.ndim not in (2, 3) or t.shape[-1] != int(D) or not is_const(T_) or t.shape[-2] != int(T_):
                return None
            if t.ndim == 3 and not (is_const(x.type.shape[0]) and t.shape[0] == int(x.type.shape[0])):
                return None
            if not np.array_equal(t[..., :h], t[..., h:]):
                return None
            tabs.append(np.ascontiguousarray(t[..., :h]))
        if c.type.dtype != x.type.dtype or s.type.dtype != x.type.dtype:
            return None
        return ("const", tabs[0], tabs[1]), inner
    fc, fs = _trig_source(G, c, "cos"), _trig_source(G, s, "sin")
    if fc is None or fs is None or fc.name != fs.name:
        return None
    f = fc
    fshape = [d for d in f.type.shape]
    while len(fshape) > 2 and is_const(fshape[0]) and int(fshape[0]) == 1:
        fshape = fshape[1:]
    if not (is_const(fshape[-1]) and int(fshape[-1]) == h and _same(fshape[-2], x.type.shape[2])):
        return None
    if len(fshape) == 3 and not _same(fshape[0], x.type.shape[0]):
        return None
    if len(fshape) > 3 or f.type.dtype != x.type.dtype:
        return None
    return f, {cat.output.name, neg.output.name, lo.output.name, hi.output.name}


def _arange0(G: _Graph, v: Value, chain: List[Node]):
    """The length of ``arange(0, n, 1)`` behind v through reshapes, or None."""
    nd = G.p(v)
    while nd is not None and nd.op == "reshape":
        chain.append(nd)
        nd = G.p(nd.inputs[0])
    if nd is None or nd.op != "arange" or nd.attrs.get("start") != 0 or nd.attrs.get("step") != 1:
        return None
    chain.append(nd)
    return nd.attrs["end"]


def _causal_mask(G: _Graph, n: Node) -> bool:
    """attention's mask is ``tril(ones(L, S))`` with L == S, built from aranges (``le(row, col)``)
    or folded to a constant."""
    q, k, _, mask = n.inputs
    if mask is None or n.attrs.get("is_causal"):
        return False
    L, S = q.type.shape[-2], k.type.shape[-2]
    if not _same(L, S):
        return False
    mv = G.const_np(mask)
    if mv is not None:
        if mask.type.dtype != torch.bool or not (is_const(L) and is_const(S)):
            return False
        L, S = int(L), int(S)
        full = np.broadcast_to(mv.astype(bool), mv.shape)
        if full.shape[-2:] != (L, S) or any(int(d) != 1 for d in full.shape[:-2]):
            return False
        return bool(np.array_equal(full.reshape(L, S), np.tril(np.ones((L, S), bool))))
    m = G.p(mask)
    if m is None or m.op not in ("le", "ge") or mask.type.rank != 2:
        return False
    a, b = m.inputs if m.op == "le" else m.inputs[::-1]   # keep where a <= b: a = key index, b = query index
    ca, cb = [], []
    na, nb = _arange0(G, a, ca), _arange0(G, b, cb)
    if na is None or nb is None:
        return False
    return (list(a.type.shape) == [1, a.type.shape[1]] and is_const(a.type.shape[0]) and int(a.type.shape[0]) == 1
            and is_const(b.type.shape[1]) and int(b.type.shape[1]) == 1
            and _same(na, S) and _same(nb, L))


def _whole_slice(nd: Node) -> bool:
    """A slice that reads the whole of its dim (start 0, step 1, end at or past the size)."""
    if nd.op != "slice":
        return False
    a = nd.attrs
    d = int(a["dim"]) % nd.inputs[0].type.rank
    size, end = nd.inputs[0].type.shape[d], a.get("end")
    if (a.get("start") or 0) != 0 or (a.get("step") or 1) != 1:
        return False
    return end is None or (isinstance(end, int) and (end >= 2 ** 62 or (is_const(size) and end >= int(size))))


def _match_causal_conv(G: _Graph, n: Node):
    """The depthwise causal 1D convolution of Mamba and Gated DeltaNet layers: x [B, C, T] viewed
    as [B, C, 1, T], conv2d with groups C, a (1, k) kernel, padding (0, k - 1), stride and dilation
    1, viewed back as [B, C, T + k - 1], then its first T steps (index_select of arange(0, T), or a
    slice). That is ONNX's CausalConvWithState with no past state."""
    if n.op == "index_select":
        if int(n.attrs.get("dim", 0)) % 3 != 2 or n.inputs[0].type.rank != 3:
            return None
        chain: List[Node] = []
        length = _arange0(G, n.inputs[1], chain)
        if length is None or any(c.op != "arange" for c in chain):
            return None
        extra = {c.output.name for c in chain}
    elif n.op == "slice":
        a = n.attrs
        if n.inputs[0].type.rank != 3 or int(a["dim"]) % 3 != 2 or (a.get("start") or 0) != 0 or (a.get("step") or 1) != 1:
            return None
        length, extra = a.get("end"), set()
    else:
        return None
    r2 = G.p(n.inputs[0])
    while r2 is not None and _whole_slice(r2):
        # x[:, :, :T] slices every dim; the slices of the whole of a dim read everything
        extra = extra | {r2.output.name}
        r2 = G.p(r2.inputs[0])
    if r2 is None or r2.op != "reshape":
        return None
    cv = G.p(r2.inputs[0])
    if cv is None or cv.op != "conv2d" or cv.inputs[2] is not None and G.const_np(cv.inputs[2]) is None:
        return None
    x4, w, b = cv.inputs
    wa = G.const_np(w)
    r1 = G.p(x4)
    if wa is None or r1 is None or r1.op != "reshape" or x4.type.rank != 4:
        return None
    x = r1.inputs[0]
    if x.type.rank != 3 or not x.type.dtype.is_floating_point:
        return None
    C, T_ = x.type.shape[1], x.type.shape[2]
    if not is_const(C) or list(x4.type.shape[1:3]) != [C, 1] or not _same(x4.type.shape[3], T_):
        return None
    C = int(C)
    k = wa.shape[-1]
    a = cv.attrs
    if (int(a.get("groups", 1)) != C or wa.shape != (C, 1, 1, k) or pair(a.get("stride", 1)) != (1, 1)
            or pair(a.get("dilation", 1)) != (1, 1) or tuple(pair(a.get("padding", 0))) != (0, k - 1)
            or isinstance(a.get("padding"), str) or not _same(length, T_)):
        return None
    group = {r1.output.name, cv.output.name, r2.output.name} | extra
    if not all(G.only_in(G.prod[g_].output, group | {n.output.name}) for g_ in group):
        return None
    return (x, w, b, k), group


def structure(low: Lowered, opset: int) -> Structure:
    """The node groups of ``low`` that ``opset`` writes as one ONNX op: none below 23; causal
    attention, RMS norms and rotary embeddings from 23; depthwise causal convolutions from 27."""
    st = Structure()
    if opset < 23:
        return st
    G = _Graph(low)
    if opset >= 27:
        for n in reversed(low.nodes):
            got = _match_causal_conv(G, n)
            if got is not None and not (got[1] & st.covered):
                st.cconv[n.output.name] = got[0]
                st.covered |= got[1]
    for n in low.nodes:
        if n.output.name in st.covered:
            continue
        if n.op == "attention" and n.inputs[0].type.rank == 4 and _causal_mask(G, n):
            st.causal.add(n.output.name)
    # anchors last to first, so a node already folded into a later anchor is not matched again
    for n in reversed(low.nodes):
        if n.output.name in st.covered:
            continue
        got = _match_rms(G, n)
        if got is not None and not (got[1] & st.covered):
            st.rms[n.output.name] = got[0]
            st.covered |= got[1]
            continue
        got = _match_rope(G, n)
        if got is not None and not (got[1] & st.covered):
            st.rope[n.output.name] = got[0]
            st.covered |= got[1]
    return st


def wanted_opset(low: Lowered) -> int:
    """The opset that keeps the program's structure: 27 with a linear attention recurrence, 23 with
    attention, RMS norm or rotary structure, else 17."""
    if any(n.op in LINATTN_OPS or n.op == "causal_conv_state" for n in low.nodes):
        return 27
    st = structure(low, 23)
    if st.rms or st.rope or any(n.op == "attention" for n in low.nodes):
        return 23
    return 17


# ----------------------------------------------------------------------------- writer

class _G:
    def __init__(self, opset: int):
        self.onnx, self.TP, self.H, self.NH = _onnx()
        self.opset = opset
        self.nodes, self.inits = [], []
        self.n = 0
        self.consts: Dict[Tuple, str] = {}

    def fresh(self, base: str) -> str:
        self.n += 1
        return f"{base}__{self.n}"

    def const(self, base: str, a) -> str:
        a = np.asarray(a, order="C")   # keeps 0-d scalars 0-d (ascontiguousarray makes them [1])
        key = None
        if a.size <= 16:
            key = (base.split("__")[0], a.dtype.str, a.shape, a.tobytes())
            if key in self.consts:
                return self.consts[key]
        name = self.fresh(base)
        self.inits.append(self.NH.from_array(a, name))
        if key is not None:
            self.consts[key] = name
        return name

    def node(self, op: str, ins: List[str], out: Optional[str] = None, outs: Optional[List[str]] = None,
             domain: str = "", **attrs) -> str:
        out = out or self.fresh(op.lower())
        names = outs or [out]
        self.nodes.append(self.H.make_node(op, ins, names, name=names[0] + "_" + op, domain=domain or None, **attrs))
        return names[0]


def write(low: Lowered, opset: int = OPSET, *, decompose: Sequence[str] = ()) -> bytes:
    """The ONNX file of ``low`` at ``opset`` (17, 23 or 27). ``decompose``: structure kinds
    ("attention", "rms", "rope", "linear_attention") written as their decomposition even where the
    opset has the op."""
    if opset not in OPSETS:
        raise LoweringError(T, None, f"opset {opset} is not one Truestar writes (choose from {OPSETS})")
    onnx = _onnx()[0]
    have = onnx_max_opset()
    if opset > have:
        raise LoweringError(T, None, f"opset {opset} needs onnx >= {_ONNX_FOR[opset]} to write and check the file; "
                                     f"the installed onnx {onnx.__version__} knows opsets up to {have}")
    dec = set(decompose)
    st = _without(low, opset, dec) if dec & {"rms", "rope", "attention", "causal_conv"} else structure(low, opset)
    # only what the outputs need is written (a causal mask the Attention op replaces is not)
    needed = {v.name for v in low.outputs}
    live: Set[str] = set()
    for n in reversed(low.nodes):
        if n.output.name in st.covered:
            continue
        if n.output.name in needed or any(v.name in needed for v in n.extra_outputs or ()):
            live.add(n.output.name)
            needed |= {v.name for v in st.reads(n)}
    g = _G(opset)
    H = g.H
    names: Dict[str, str] = {v.name: v.name for v in low.inputs}
    G = _Graph(low)

    def nm(v: Optional[Value]) -> str:
        if v is None:
            return ""
        if v.name not in names:  # constants become initializers when first read
            g.inits.append(g.NH.from_array(np.asarray(low.consts[v.name].numpy(), order="C"), v.name))
            names[v.name] = v.name
        return names[v.name]

    def cast_like(name: str, v: Value, want: torch.dtype) -> str:
        if v.type.dtype == want:
            return name
        if v.name in low.consts:
            return g.const(v.name + "_as", low.consts[v.name].to(want).numpy())
        return g.node("Cast", [name], to=_elem(want))

    # --- symbolic dims: read from the input axis that carries each symbol
    src: Dict[str, Tuple[str, int]] = {}
    for v in low.inputs:
        for ax, d in enumerate(v.type.shape):
            if is_a(d, "Symbol") and str(d) not in src:
                src[str(d)] = (v.name, ax)
    dimcache: Dict[str, str] = {}

    def i64(vals) -> str:
        return g.const("i", np.asarray(vals, np.int64))

    def dim(expr, n: Optional[Node]) -> str:
        """An int64 [1] tensor holding the value of a dim expression at run time."""
        e = sympy.sympify(expr)
        key = str(e)
        if key in dimcache:
            return dimcache[key]
        if e.is_Integer:
            out = i64([int(e)])
        elif e.is_Symbol:
            if key not in src:
                raise LoweringError(T, n, f"symbol {key} is not a dim of any input, so the file cannot read it")
            inp, ax = src[key]
            out = g.node("Shape", [inp], start=ax, end=ax + 1)
        elif e.is_Add:
            terms = [dim(t, n) for t in e.args]
            out = terms[0]
            for t in terms[1:]:
                out = g.node("Add", [out, t])
        elif e.is_Mul:
            coef, rest = e.as_coeff_Mul()
            if not coef.is_Integer:
                raise LoweringError(T, n, f"dim {key} has a fractional coefficient")
            fs = [dim(t, n) for t in (rest.args if rest.is_Mul else (rest,))]
            out = fs[0]
            for t in fs[1:]:
                out = g.node("Mul", [out, t])
            if int(coef) != 1:
                out = g.node("Mul", [out, i64([int(coef)])])
        elif isinstance(e, sympy.floor) and e.args[0].is_Mul:
            num, den = e.args[0].as_numer_denom()
            if not den.is_Integer or int(den) <= 0:
                raise LoweringError(T, n, f"dim {key} divides by a non constant")
            # dims are non negative, so integer division (truncation) is the floor
            out = g.node("Div", [dim(num, n), i64([int(den)])])
        elif isinstance(e, sympy.Mod) and e.args[1].is_Integer:
            out = g.node("Mod", [dim(e.args[0], n), i64([int(e.args[1])])], fmod=0)
        elif isinstance(e, (sympy.Max, sympy.Min)):
            out = g.node("Max" if isinstance(e, sympy.Max) else "Min", [dim(a, n) for a in e.args])
        else:
            raise LoweringError(T, n, f"dim expression {key} has no ONNX form here")
        dimcache[key] = out
        return out

    def shape_t(shape, n: Optional[Node]) -> str:
        if not any(_sym(d) for d in shape):
            return i64([int(d) for d in shape])
        return g.node("Concat", [dim(d, n) for d in shape], axis=0)

    def scalar(t: str) -> str:
        return g.node("Reshape", [t, i64([])])

    def axes_in(op: str, x: str, dims: List[int], out: Optional[str], keep: int) -> str:
        """A reduction whose axes moved to an input at opset 18 (ReduceSum: 13)."""
        if op == "ReduceSum" or opset >= 18:
            return g.node(op, [x, i64(dims)], out, keepdims=keep)
        return g.node(op, [x], out, axes=dims, keepdims=keep)

    def unsq(x: str, axes: List[int]) -> str:
        return g.node("Unsqueeze", [x, i64(axes)])

    rope_cache: Dict[Tuple[str, str], Tuple[str, str]] = {}

    for n in low.nodes:
        out = n.output.name
        if out in st.covered or out not in live:
            continue
        a = n.attrs
        ins = n.inputs
        od = n.output.type.dtype
        if out in st.cconv:
            x, w, b, k = st.cconv[out]
            wc = g.const(w.name + "_dw", low.consts[w.name].numpy().reshape(-1, 1, k))
            g.node("CausalConvWithState", [nm(x), wc] + ([nm(b)] if b is not None else []),
                   outs=[out, g.fresh(out + "_state")], activation="none")
        elif out in st.rms:
            x, w, eps, k = st.rms[out]
            trailing = [x.type.shape[d] for d in range(x.type.rank - k, x.type.rank)]
            if w is not None:
                wa = low.consts[w.name].to(od).numpy()
                wa = wa.reshape([int(d) if is_const(d) else -1 for d in trailing]) if wa.size > 1 or \
                    all(is_const(d) for d in trailing) else wa.reshape([1] * k)
                sc = g.const(w.name + "_scale", wa)
            else:
                sc = g.const("one", np.ones([1] * k, _NPD[od]))
            g.node("RMSNormalization", [nm(x), sc], out, axis=-k, epsilon=float(eps), stash_type=1)
        elif out in st.rope:
            x, f = st.rope[out]
            if isinstance(f, tuple):   # folded tables: their first halves as constants [B, T, h]
                _, ch, sh_ = f
                key = (id(f), str(x.type.shape[0]))
                if key not in rope_cache:
                    npd = _NPD[x.type.dtype]   # the tables are read back in float64; the file holds x's dtype
                    cs, sn = g.const("rope_cos", ch.astype(npd)), g.const("rope_sin", sh_.astype(npd))
                    if ch.ndim == 2:
                        tgt = shape_t([x.type.shape[0]] + list(ch.shape), n)
                        cs, sn = g.node("Expand", [unsq(cs, [0]), tgt]), g.node("Expand", [unsq(sn, [0]), tgt])
                    rope_cache[key] = (cs, sn)
                cs, sn = rope_cache[key]
                g.node("RotaryEmbedding", [nm(x), cs, sn], out, interleaved=0)
                names[out] = out
                continue
            key = (f.name, str(x.type.shape[0]))
            if key not in rope_cache:
                fn = nm(f)
                fr = f.type.rank
                while fr > 3:  # leading size 1 dims of f
                    fn = g.node("Squeeze", [fn, i64([0])])
                    fr -= 1
                cs, sn = g.node("Cos", [fn]), g.node("Sin", [fn])
                fshape = [d for d in f.type.shape if True][-fr:]
                if fr == 3 and is_const(fshape[0]) and int(fshape[0]) == 1 and not (
                        is_const(x.type.shape[0]) and int(x.type.shape[0]) == 1):
                    fn_shape = shape_t([x.type.shape[0]] + fshape[1:], n)
                    cs, sn = g.node("Expand", [cs, fn_shape]), g.node("Expand", [sn, fn_shape])
                elif fr == 2:
                    fn_shape = shape_t([x.type.shape[0]] + fshape, n)
                    cs, sn = g.node("Expand", [unsq(cs, [0]), fn_shape]), g.node("Expand", [unsq(sn, [0]), fn_shape])
                rope_cache[key] = (cs, sn)
            cs, sn = rope_cache[key]
            g.node("RotaryEmbedding", [nm(x), cs, sn], out, interleaved=0)
        elif n.op in _UNARY:
            g.node(_UNARY[n.op], [nm(ins[0])], out)
        elif n.op == "rsqrt":
            g.node("Reciprocal", [g.node("Sqrt", [nm(ins[0])])], out)
        elif n.op in ("frozen", "contiguous", "clone"):
            g.node("Identity", [nm(ins[0])], out)
        elif n.op == "ne":
            want = ins[0].type.dtype if ins[0].type.dtype.is_floating_point else ins[1].type.dtype
            g.node("Not", [g.node("Equal", [cast_like(nm(ins[0]), ins[0], want), cast_like(nm(ins[1]), ins[1], want)])],
                   out)
        elif n.op == "pow":
            e = G.const_np(ins[1])
            if e is not None and e.size == 1 and float(e.reshape(())) == 2.0:
                x = cast_like(nm(ins[0]), ins[0], od)
                g.node("Mul", [x, x], out)   # x * x, correctly rounded, as the reference's x ** 2
            else:
                g.node("Pow", [cast_like(nm(ins[0]), ins[0], od), cast_like(nm(ins[1]), ins[1], od)], out)
        elif n.op in _BINARY:
            if n.op in ("eq", "lt", "gt", "le", "ge"):
                want = ins[0].type.dtype if ins[0].type.dtype.is_floating_point else ins[1].type.dtype
            else:
                want = od
            g.node(_BINARY[n.op], [cast_like(nm(ins[0]), ins[0], want), cast_like(nm(ins[1]), ins[1], want)], out)
        elif n.op == "gelu":
            x = nm(ins[0])
            np_t = _NPD[od]
            half = g.const("half", np_t(0.5))
            one = g.const("one", np_t(1.0))
            if a.get("approximate", "none") == "tanh":
                c = g.const("c", np_t(math.sqrt(2.0 / math.pi)))
                kk = g.const("k", np_t(0.044715))
                x3 = g.node("Mul", [g.node("Mul", [x, x]), x])
                inner = g.node("Mul", [c, g.node("Add", [x, g.node("Mul", [kk, x3])])])
                g.node("Mul", [g.node("Mul", [half, x]), g.node("Add", [one, g.node("Tanh", [inner])])], out)
            else:
                r2 = g.const("sqrt2", np_t(math.sqrt(2.0)))
                e = g.node("Erf", [g.node("Div", [x, r2])])
                g.node("Mul", [g.node("Mul", [half, x]), g.node("Add", [one, e])], out)
        elif n.op == "silu":
            x = nm(ins[0])
            g.node("Mul", [x, g.node("Sigmoid", [x])], out)
        elif n.op == "clamp":
            lo, hi = a.get("min"), a.get("max")
            np_t = _NPD[od]
            g.node("Clip", [nm(ins[0]), g.const("lo", np_t(lo)) if lo is not None else "",
                            g.const("hi", np_t(hi)) if hi is not None else ""], out)
        elif n.op == "linear":
            x, w, b = ins
            if not low.is_const(w):
                wt = g.node("Transpose", [nm(w)], perm=[1, 0])
            else:
                wt = g.const(w.name + "_t", low.consts[w.name].t().contiguous().numpy())
            if x.type.rank == 2:
                g.node("Gemm", [nm(x), wt] + ([nm(b)] if b is not None else []), out)
            elif b is None:
                g.node("MatMul", [nm(x), wt], out)
            else:
                g.node("Add", [g.node("MatMul", [nm(x), wt]), nm(b)], out)
        elif n.op == "matmul":
            g.node("MatMul", [nm(ins[0]), nm(ins[1])], out)
        elif n.op == "conv2d":
            x, w, b = ins
            (sh, sw), (ph, pw), (dh, dw) = pair(a.get("stride", 1)), pair(a.get("padding", 0)), pair(a.get("dilation", 1))
            if isinstance(a.get("padding"), str):
                raise LoweringError(T, n, f"string padding {a['padding']!r}")
            g.node("Conv", [nm(x), nm(w)] + ([nm(b)] if b is not None else []), out, strides=[sh, sw],
                   pads=[ph, pw, ph, pw], dilations=[dh, dw], group=int(a.get("groups", 1)))
        elif n.op == "batch_norm":
            x, w, b, mean, var = ins
            c = int(x.type.shape[1])
            sc = nm(w) if w is not None else g.const("ones", np.ones(c, np.float32))
            bi = nm(b) if b is not None else g.const("zeros", np.zeros(c, np.float32))
            g.node("BatchNormalization", [nm(x), sc, bi, nm(mean), nm(var)], out, epsilon=float(a["eps"]))
        elif n.op == "layer_norm":
            x, w, b = ins
            k = len(a["normalized_shape"])
            norm = [int(d) for d in a["normalized_shape"]]
            sc = nm(w) if w is not None else g.const("ones", np.ones(norm, np.float32))
            g.node("LayerNormalization", [nm(x), sc] + ([nm(b)] if b is not None else []), out, axis=-k,
                   epsilon=float(a["eps"]))
        elif n.op == "rms_norm":
            x, w = ins
            k = len(a["normalized_shape"])
            if opset >= 23 and "rms" not in dec:
                sc = nm(w) if w is not None else g.const("one", np.ones([1] * k, _NPD[od]))
                g.node("RMSNormalization", [nm(x), sc], out, axis=-k, epsilon=float(a["eps"]), stash_type=1)
            else:
                dims = list(range(x.type.rank - k, x.type.rank))
                xx = nm(x)
                ms = axes_in("ReduceMean", g.node("Mul", [xx, xx]), dims, None, 1)
                y = g.node("Div", [xx, g.node("Sqrt", [g.node("Add", [ms, g.const("eps", _NPD[od](a["eps"]))])])])
                g.node("Mul", [y, nm(w)], out) if w is not None else g.node("Identity", [y], out)
        elif n.op == "max_pool2d":
            (kh, kw), (ph, pw), (dh, dw) = pair(a["kernel_size"]), pair(a.get("padding", 0)), pair(a.get("dilation", 1))
            sh, sw = pair(a.get("stride") or a["kernel_size"])
            g.node("MaxPool", [nm(ins[0])], out, kernel_shape=[kh, kw], strides=[sh, sw], pads=[ph, pw, ph, pw],
                   dilations=[dh, dw], ceil_mode=int(bool(a.get("ceil_mode", False))))
        elif n.op == "adaptive_avg_pool2d":
            oh, ow = (int(d) for d in n.output.type.shape[-2:])
            h, w = ins[0].type.shape[-2:]
            if (oh, ow) == (1, 1):
                g.node("GlobalAveragePool", [nm(ins[0])], out)
            elif is_const(h) and is_const(w) and int(h) % oh == 0 and int(w) % ow == 0:
                kh, kw = int(h) // oh, int(w) // ow
                g.node("AveragePool", [nm(ins[0])], out, kernel_shape=[kh, kw], strides=[kh, kw])
            else:
                raise LoweringError(T, n, "adaptive average pooling with uneven cells")
        elif n.op in ("mean", "sum", "amax", "amin"):
            rank = ins[0].type.rank
            dims = a.get("dims")
            dims = list(range(rank)) if dims is None or len(dims) == 0 else [int(d) % max(rank, 1) for d in dims]
            keep = int(bool(a.get("keepdim", False)))
            op = {"mean": "ReduceMean", "sum": "ReduceSum", "amax": "ReduceMax", "amin": "ReduceMin"}[n.op]
            axes_in(op, nm(ins[0]), dims, out, keep)
        elif n.op == "softmax":
            g.node("Softmax", [nm(ins[0])], out, axis=int(a["dim"]))
        elif n.op == "log_softmax":
            g.node("LogSoftmax", [nm(ins[0])], out, axis=int(a["dim"]))
        elif n.op == "reshape":
            shape = list(n.output.type.shape)
            syms = [i for i, d in enumerate(shape) if _sym(d)]
            if len(syms) <= 1:
                tgt = i64([-1 if i in syms else int(d) for i, d in enumerate(shape)])
            else:
                tgt = shape_t(shape, n)
            g.node("Reshape", [nm(ins[0]), tgt], out)
        elif n.op == "permute":
            g.node("Transpose", [nm(ins[0])], out, perm=[int(d) % ins[0].type.rank for d in a["dims"]])
        elif n.op == "select":
            g.node("Gather", [nm(ins[0]), g.const("index", np.asarray(int(a["index"]), np.int64))], out,
                   axis=int(a["dim"]))
        elif n.op == "slice":
            start, end, step = a.get("start"), a.get("end"), a.get("step", 1)
            if not isinstance(step, int) or isinstance(step, bool):
                raise LoweringError(T, n, "a slice with a symbolic step")
            big = np.iinfo(np.int64).max

            def bound(v, default):
                if v is None:
                    return i64([default])
                if isinstance(v, int):
                    return i64([min(v, big)])
                return dim(v, n)
            g.node("Slice", [nm(ins[0]), bound(start, 0), bound(end, big), i64([int(a["dim"])]), i64([step])], out)
        elif n.op == "cat":
            g.node("Concat", [nm(v) for v in ins], out, axis=int(a["dim"]))
        elif n.op == "cumsum":
            g.node("CumSum", [cast_like(nm(ins[0]), ins[0], od), i64(int(a["dim"]) % ins[0].type.rank)], out)
        elif n.op in ("slice_scatter", "select_scatter"):
            # x[..., s:e:k, ...] = src (select: the one position i): ScatterND on dim d moved to the
            # front, at the positions Range(s, e, k), with src broadcast to the region's own shape
            x, srcv = ins
            r = x.type.rank
            d = int(a["dim"]) % r
            size = x.type.shape[d]
            src_t = cast_like(nm(srcv), srcv, od)
            if n.op == "select_scatter":
                start, end, step = int(a["index"]), None, 1
                if start < 0 and not is_const(size):
                    raise LoweringError(T, n, "select_scatter with a negative index into a symbolic dim")
                if start < 0:
                    start += int(size)
                end = start + 1
                src_t = g.node("Unsqueeze", [src_t, i64([d])])
            else:
                start, end, step = a.get("start"), a.get("end"), a.get("step") or 1
            if not isinstance(step, int) or step < 1:
                raise LoweringError(T, n, f"slice_scatter with step {step}")
            if is_const(size) and all(v is None or isinstance(v, int) for v in (start, end)):
                s_, e_, _ = slice(start, end, step).indices(int(size))
                s_t, e_t = i64([s_]), i64([max(e_, s_)])
            else:
                if any(isinstance(v, int) and v < 0 for v in (start, end)):
                    raise LoweringError(T, n, "slice_scatter with negative bounds into a symbolic dim")
                s_t = i64([start or 0]) if not is_a(start, "Basic") else dim(start, n)
                full = dim(size, n)
                e_t = full if end is None else g.node("Min", [full, i64([end]) if isinstance(end, int) else dim(end, n)])
            region = g.node("Slice", [nm(x), s_t, e_t, i64([d]), i64([step])])
            src_t = g.node("Expand", [src_t, g.node("Shape", [region])])
            perm = [d] + [i for i in range(r) if i != d]
            inv = [perm.index(i) for i in range(r)]
            xt = g.node("Transpose", [nm(x)], perm=perm)
            st_ = g.node("Transpose", [src_t], perm=perm)
            pos = g.node("Range", [scalar(s_t), scalar(e_t), g.const("r", np.asarray(step, np.int64))])
            sc = g.node("ScatterND", [xt, unsq(pos, [1]), st_])
            g.node("Transpose", [sc], out, perm=inv)
        elif n.op == "expand":
            g.node("Expand", [nm(ins[0]), shape_t(list(n.output.type.shape), n)], out)
        elif n.op == "where":
            c, x, y = ins
            g.node("Where", [nm(c), cast_like(nm(x), x, od), cast_like(nm(y), y, od)], out)
        elif n.op == "cast":
            g.node("Cast", [nm(ins[0])], out, to=_elem(od))
        elif n.op == "arange":
            st_, en, sp = a["start"], a["end"], a["step"]
            np_t = _NPD[od]

            def sc_(v):
                if isinstance(v, (int, float)) and not is_a(v, "Basic"):
                    return g.const("r", np.asarray(v, np_t))
                t = scalar(dim(v, n))
                return t if od == torch.int64 else g.node("Cast", [t], to=_elem(od))
            g.node("Range", [sc_(st_), sc_(en), sc_(sp)], out)
        elif n.op in ("full", "full_like"):
            shp = g.node("Shape", [nm(ins[0])]) if n.op == "full_like" and any(
                _sym(d) for d in n.output.type.shape) else shape_t(list(n.output.type.shape), n)
            g.node("ConstantOfShape", [shp], out, value=g.NH.from_array(np.asarray([a["value"]], _NPD[od])))
        elif n.op == "vector_norm":
            rank = ins[0].type.rank
            dims = a.get("dims")
            dims = list(range(rank)) if dims is None or len(dims) == 0 else [int(d) % max(rank, 1) for d in dims]
            keep = int(bool(a.get("keepdim", False)))
            ordv = float(a.get("ord", 2.0))
            if ordv == 2.0:
                axes_in("ReduceL2", nm(ins[0]), dims, out, keep)
            elif ordv == 1.0:
                axes_in("ReduceL1", nm(ins[0]), dims, out, keep)
            elif ordv == math.inf:
                axes_in("ReduceMax", g.node("Abs", [nm(ins[0])]), dims, out, keep)
            else:
                raise LoweringError(T, n, f"vector norm of order {ordv}")
        elif n.op == "index":
            x, idx = ins[0], list(ins[1:])
            if len(idx) == 1 and idx[0] is not None:
                g.node("Gather", [nm(x), nm(idx[0])], out, axis=0)
            elif idx and (lead := next((j for j, i in enumerate(idx) if i is not None), len(idx))) < len(idx) and all(
                    i is not None and i.type.dtype != torch.bool for i in idx[lead:]):
                # x[:, ..., i0, ..., ik-1]: ``lead`` whole dims, then k adjacent index tensors broadcast
                # together and stacked on a last axis: GatherND with the whole dims as batch dims
                # (the result keeps them first, then the broadcast shape, then the dims after k)
                k = len(idx) - lead
                orank = n.output.type.rank
                full = list(n.output.type.shape[:orank - (x.type.rank - lead - k)])   # lead dims + bshape
                bt = shape_t(full, n)
                cols = []
                for iv in idx[lead:]:
                    t = cast_like(nm(iv), iv, torch.int64)
                    cols.append(unsq(g.node("Expand", [t, bt]), [len(full)]))
                g.node("GatherND", [nm(x), g.node("Concat", cols, axis=len(full))], out, batch_dims=lead)
            else:
                raise LoweringError(T, n, "advanced indexing with a skipped dim before an index tensor")
        elif n.op == "index_select":
            ar = G.p(ins[1])
            if ar is not None and ar.op == "arange" and all(
                    isinstance(ar.attrs[k_], int) and not isinstance(ar.attrs[k_], bool) for k_ in ("start", "step")) \
                    and ar.attrs["start"] >= 0 and ar.attrs["step"] >= 1:
                # an index_select of arange(s, e, k) is the slice s:e:k (written so: ONNX Runtime's own
                # Gather of Range rewrite fails on the scalar Range bounds)
                en = ar.attrs["end"]
                g.node("Slice", [nm(ins[0]), i64([ar.attrs["start"]]),
                                 i64([en]) if isinstance(en, int) else dim(en, n), i64([int(a["dim"])]),
                                 i64([ar.attrs["step"]])], out)
            else:
                g.node("Gather", [nm(ins[0]), nm(ins[1])], out, axis=int(a["dim"]))
        elif n.op in ("triu", "tril"):
            _band(g, n, nm, i64, scalar)
        elif n.op == "attention":
            _attention(g, n, nm, dim, i64, opset >= 23 and "attention" not in dec, out in st.causal)
        elif n.op in LINATTN_OPS:
            _linear_attention(g, n, nm, shape_t, i64, unsq, opset >= 27 and "linear_attention" not in dec)
        elif n.op == "causal_conv_state":
            _causal_conv_state(g, n, nm, dim, i64, opset >= 27 and "causal_conv" not in dec)
        else:
            raise LoweringError(T, n, f"op {n.op} has no ONNX lowering")
        names[out] = out
        for v in n.extra_outputs or ():
            names[v.name] = v.name

    def vi(v: Value):
        return H.make_tensor_value_info(v.name, _elem(v.type.dtype), _dims(v.type.shape))

    for v in low.outputs:
        if v.name in low.consts:
            raise LoweringError(T, None, f"output %{v.name} does not depend on the inputs")
    graph = H.make_graph(g.nodes, low.name or "truestar", [vi(v) for v in low.inputs],
                         [vi(v) for v in low.outputs], g.inits)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", opset)], producer_name="truestar",
                         ir_version=IR_FOR[opset])
    try:
        g.onnx.checker.check_model(model, full_check=True)
    except Exception as e:
        raise LoweringError(T, None, f"the written graph fails onnx.checker ({type(e).__name__}: "
                                     f"{str(e).splitlines()[0][:300]})") from None
    return model.SerializeToString()


_ONNX_FOR = {17: "1.12", 23: "1.18", 27: "1.22"}


def _without(low: Lowered, opset: int, dec: Set[str]) -> Structure:
    st = structure(low, opset)
    if "rms" in dec:
        for k in list(st.rms):
            del st.rms[k]
    if "rope" in dec:
        for k in list(st.rope):
            del st.rope[k]
    if "attention" in dec:
        st.causal.clear()
    if "causal_conv" in dec:
        st.cconv.clear()
    # recompute what is covered by the kept anchors only
    keep = Structure(rms=st.rms, rope=st.rope, causal=st.causal, cconv=st.cconv)
    G = _Graph(low)
    for name in list(st.rms) + list(st.rope) + list(st.cconv):
        fn = _match_rms if name in st.rms else (_match_rope if name in st.rope else _match_causal_conv)
        keep.covered |= fn(G, G.prod[name])[1]
    return keep


def _band(g: _G, n: Node, nm, i64, scalar) -> None:
    """``triu`` / ``tril``: keep x[..., i, j] where j - i >= k (triu) or j - i <= k (tril), zero the
    rest. The two last dims may be symbolic (a causal mask over T); the diagonal is an int. Trilu
    (opset 14) for the dtypes the runtime's kernel takes; for the others the same band from two Range
    index vectors and a Where, so every kept element is x itself and every other is an exact zero."""
    x = n.inputs[0]
    upper = n.op == "triu"
    k = n.attrs.get("diagonal", 0)
    if not isinstance(k, int):
        # the IR's triu/tril rule (ir/shapes.py) takes an int diagonal only, so a symbolic one (k = T - 3)
        # never reaches here from an import; refuse it by name rather than write a k frozen at one T
        raise LoweringError(T, n, f"{n.op} with a non int diagonal {k!r} (the IR takes an int diagonal only)")
    k_t = g.const("k", np.asarray(k, np.int64))
    if x.type.rank < 2:
        raise LoweringError(T, n, f"{n.op} of a rank {x.type.rank} tensor (needs at least 2 dims)")
    if x.type.dtype in _TRILU_DTYPES:
        g.node("Trilu", [nm(x), k_t], n.output.name, upper=int(upper))
        return
    shp = g.node("Shape", [nm(x)])
    rows = g.node("Slice", [shp, i64([-2]), i64([-1])])
    cols = g.node("Slice", [shp, i64([-1]), i64([x.type.rank + 1])])
    zero, one = g.const("z", np.asarray(0, np.int64)), g.const("o", np.asarray(1, np.int64))
    r = g.node("Unsqueeze", [g.node("Range", [zero, scalar(rows), one]), i64([1])])   # [R, 1]
    c = g.node("Unsqueeze", [g.node("Range", [zero, scalar(cols), one]), i64([0])])   # [1, C]
    off = g.node("Sub", [c, r])
    keep = g.node("GreaterOrEqual" if upper else "LessOrEqual", [off, k_t])
    zx = g.const("zero", np.zeros([], _NPD[x.type.dtype]))
    g.node("Where", [keep, nm(x), zx], n.output.name)


def _attention(g: _G, n: Node, nm, dim, i64, native: bool, causal_square: bool) -> None:
    a = n.attrs
    out = n.output.name
    q, k, v, mask = n.inputs
    if a.get("is_causal") and mask is not None:
        raise LoweringError(T, n, "attention with both is_causal and a mask")
    e = q.type.shape[-1]
    scale = a.get("scale")
    if scale is None and not is_const(e):
        raise LoweringError(T, n, "attention with a symbolic head dim and no scale")
    scale = 1.0 / math.sqrt(int(e)) if scale is None else float(scale)
    L, S = q.type.shape[-2], k.type.shape[-2]
    is_causal = bool(a.get("is_causal")) or causal_square
    if native and q.type.rank == 4 and k.type.rank == 4 and v.type.rank == 4 and q.type.dtype in (
            torch.float32, torch.float16) and (not is_causal or _same(L, S)):
        ins = [nm(q), nm(k), nm(v)]
        if mask is not None and not causal_square:
            ins.append(nm(mask))
        g.node("Attention", ins, out, is_causal=int(is_causal), scale=float(scale))
        return
    rank = k.type.rank
    np_t = _NPD[q.type.dtype]
    kt = g.node("Transpose", [nm(k)], perm=list(range(rank - 2)) + [rank - 1, rank - 2])
    s = g.node("Mul", [g.node("MatMul", [nm(q), kt]), g.const("scale", np_t(scale))])
    ninf = g.const("ninf", np_t(-np.inf))
    if is_causal:
        if is_const(L) and is_const(S):
            keep = g.const("causal", np.tril(np.ones((int(L), int(S)), np.bool_)))
        else:   # key j kept for query i when j <= i, the top left form the IR defines
            row = g.node("Unsqueeze", [g.node("Range", [g.const("z", np.asarray(0, np.int64)),
                                                        g.node("Reshape", [dim(L, n), i64([])]),
                                                        g.const("o", np.asarray(1, np.int64))]), i64([1])])
            col = g.node("Unsqueeze", [g.node("Range", [g.const("z", np.asarray(0, np.int64)),
                                                        g.node("Reshape", [dim(S, n), i64([])]),
                                                        g.const("o", np.asarray(1, np.int64))]), i64([0])])
            keep = g.node("LessOrEqual", [col, row])
        s = g.node("Where", [keep, s, ninf])
    if mask is not None and not causal_square:
        if mask.type.dtype == torch.bool:
            s = g.node("Where", [nm(mask), s, ninf])
        else:
            s = g.node("Add", [s, nm(mask)])
    g.node("MatMul", [g.node("Softmax", [s], axis=-1), nm(v)], out)


def _causal_conv_state(g: _G, n: Node, nm, dim, i64, native: bool) -> None:
    """The IR's ``causal_conv_state(x, s0, w, b) width= activation=`` (y [B, C, T] and the state
    S [B, C, width]): z = [s0 | x] on the steps (zeros without s0), y = act(b + depthwise conv of
    z's last K - 1 + T steps with w [C, K]), S = z[:, :, T:]. At opset 27 with width = K - 1 that is
    ONNX's CausalConvWithState (weight [C, 1, K], past_state, present_state); otherwise its exact
    decomposition: Pad or Concat, Slice, a depthwise Conv, Sigmoid and Mul for SiLU, Slice."""
    x, s0, w, b = n.inputs[:4]
    a = n.attrs
    width, act = int(a["width"]), a.get("activation") or ""
    K = int(w.type.shape[1])
    C = x.type.shape[1]
    out = n.output.name
    state = n.extra_outputs[0].name if n.extra_outputs else g.fresh(out + "_state")
    w3 = g.node("Reshape", [nm(w), i64([-1, 1, K])])
    if native and width == K - 1:
        ins = [nm(x), w3, nm(b) if b is not None else "", nm(s0) if s0 is not None else ""]
        while ins[-1] == "":
            ins.pop()
        g.node("CausalConvWithState", ins, outs=[out, state], activation="silu" if act == "silu" else "none")
        return
    if not is_const(C):
        raise LoweringError(T, n, "causal_conv_state over a symbolic channel count (the Conv group must be fixed)")
    if s0 is not None:
        z = g.node("Concat", [nm(s0), nm(x)], axis=2)
    else:
        z = g.node("Pad", [nm(x), i64([0, 0, width, 0, 0, 0])], mode="constant")
    big = i64([2 ** 62])
    zw = z if width == K - 1 else g.node("Slice", [z, i64([width - (K - 1)]), big, i64([2])])
    conv_ins = [zw, w3] + ([nm(b)] if b is not None else [])
    if act == "silu":
        y = g.node("Conv", conv_ins, group=int(C), kernel_shape=[K], pads=[0, 0], strides=[1], dilations=[1])
        g.node("Mul", [y, g.node("Sigmoid", [y])], out)
    else:
        g.node("Conv", conv_ins, out, group=int(C), kernel_shape=[K], pads=[0, 0], strides=[1], dilations=[1])
    g.node("Slice", [z, dim(x.type.shape[2], n), big, i64([2])], state)


def _linear_attention(g: _G, n: Node, nm, shape_t, i64, unsq, native: bool) -> None:
    """``linear_attention`` / ``linear_attention_state`` as ONNX LinearAttention (opset 27) or as an
    exact Scan over the time axis."""
    a = n.attrs
    rule, scale = a["rule"], float(a["scale"])
    q, k, v, gg, beta = n.inputs[:5]
    s0 = n.inputs[5] if n.op == "linear_attention_state" else None
    out = n.output.name
    state_out = n.extra_outputs[0].name if n.op == "linear_attention_state" else None
    H_, dk, dv = q.type.shape[2], q.type.shape[3], v.type.shape[3]
    if not all(is_const(d) for d in (H_, dk, dv)):
        raise LoweringError(T, n, "linear attention with a symbolic head count or head dim")
    H_, dk, dv = int(H_), int(dk), int(dv)
    if v.type.dtype != torch.float32:
        raise LoweringError(T, n, f"linear attention in {v.type.dtype} (the writer emits float32 recurrences)")
    per_channel = gg is not None and gg.type.rank == 4
    if native and scale != 0.0:
        upd = {("add", False): "linear", ("add", True): "gated", ("delta", False): "delta",
               ("delta", True): "gated_delta"}[(rule, gg is not None)]
        pack = lambda x, d: g.node("Reshape", [nm(x), i64([0, 0, H_ * d])])  # noqa: E731
        ins = [pack(q, dk), pack(k, dk), pack(v, dv), nm(s0) if s0 is not None else ""]
        ins.append("" if gg is None else (pack(gg, dk) if per_channel else nm(gg)))
        ins.append("" if beta is None else nm(beta))
        while ins and ins[-1] == "":
            ins.pop()
        o = g.fresh(out + "_packed")
        outs = [o, state_out or g.fresh(out + "_state")]
        g.node("LinearAttention", ins, outs=outs, q_num_heads=H_, kv_num_heads=H_, update_rule=upd, scale=scale)
        g.node("Reshape", [o, i64([0, 0, H_, dv])], out)
        return
    # Scan over axis 1 (time): state [B, H, dk, dv] float32
    H = g.H
    TP = g.TP
    F = TP.FLOAT
    body: List = []
    bn = [0]

    def b(op, ins, **attrs):
        bn[0] += 1
        o = f"{out}_b{bn[0]}"
        body.append(H.make_node(op, ins, [o], **attrs))
        return o

    def bconst(arr):
        bn[0] += 1
        o = f"{out}_bc{bn[0]}"
        body.append(H.make_node("Constant", [], [o], value=g.NH.from_array(np.asarray(arr, order="C"))))
        return o

    # every body value has its shape (older runtimes refuse a Scan body without them); the batch
    # dim is left unknown
    S_in, q_t, k_t, v_t = f"{out}_S", f"{out}_qt", f"{out}_kt", f"{out}_vt"
    b_ins = [H.make_tensor_value_info(S_in, F, [None, H_, dk, dv]), H.make_tensor_value_info(q_t, F, [None, H_, dk]),
             H.make_tensor_value_info(k_t, F, [None, H_, dk]), H.make_tensor_value_info(v_t, F, [None, H_, dv])]
    scan_ins = [nm(q), nm(k), nm(v)]
    Sd = S_in
    if gg is not None:
        g_t = f"{out}_gt"
        b_ins.append(H.make_tensor_value_info(g_t, F, [None, H_, dk] if per_channel else [None, H_]))
        scan_ins.append(nm(gg))
        ex = b("Exp", [g_t])
        ex = b("Unsqueeze", [ex, bconst(np.asarray([3] if per_channel else [2, 3], np.int64))])
        Sd = b("Mul", [S_in, ex])
    k4 = b("Unsqueeze", [k_t, bconst(np.asarray([3], np.int64))])
    if rule == "delta":
        be_t = f"{out}_bt"
        b_ins.append(H.make_tensor_value_info(be_t, F, [None, H_]))
        scan_ins.append(nm(beta))
        pred = b("ReduceSum", [b("Mul", [Sd, k4]), bconst(np.asarray([2], np.int64))], keepdims=0)
        u = b("Mul", [b("Unsqueeze", [be_t, bconst(np.asarray([2], np.int64))]), b("Sub", [v_t, pred])])
    else:
        u = v_t
    Sn = b("Add", [Sd, b("Mul", [k4, b("Unsqueeze", [u, bconst(np.asarray([2], np.int64))])])])
    o_t = b("ReduceSum", [b("Mul", [Sn, b("Unsqueeze", [q_t, bconst(np.asarray([3], np.int64))])]),
                          bconst(np.asarray([2], np.int64))], keepdims=0)
    o_t = b("Mul", [o_t, bconst(np.asarray(scale, np.float32))])
    S_out = b("Identity", [Sn])
    graph = H.make_graph(body, f"{out}_step", b_ins,
                         [H.make_tensor_value_info(S_out, F, [None, H_, dk, dv]), H.make_tensor_value_info(o_t, F, [None, H_, dv])])
    if s0 is not None:
        init = nm(s0)
    else:
        bsz = [q.type.shape[0], H_, dk, dv]
        init = g.node("ConstantOfShape", [shape_t(bsz, n)], value=g.NH.from_array(np.zeros([1], np.float32)))
    S_fin = state_out or g.fresh(out + "_state")
    # time major (axis 0) scan: what every Scan implementation, the reference evaluator included, runs
    tm = []
    for nme, v_ in zip(scan_ins, [q, k, v] + ([gg] if gg is not None else []) + ([beta] if rule == "delta" else [])):
        r = v_.type.rank
        tm.append(g.node("Transpose", [nme], perm=[1, 0] + list(range(2, r))))
    o_tm = g.fresh(out + "_tmajor")
    g.node("Scan", [init] + tm, outs=[S_fin, o_tm], body=graph, num_scan_inputs=len(tm))
    g.node("Transpose", [o_tm], out, perm=[1, 0, 2, 3])
