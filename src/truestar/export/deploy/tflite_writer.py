"""Truestar IR to LiteRT (.tflite), written from the verified program with static shapes.

Convolutions in LiteRT are NHWC, the IR is NCHW. The writer keeps a layout per value: a conv,
pool or batch norm output is stored NHWC, elementwise ops keep their operand's layout, and a value
is transposed back to NCHW only where an op needs the logical layout (a reshape, a program output).
Padding that LiteRT's SAME rule does not reproduce exactly is written as an explicit PADV2 (with
-inf for max pooling) followed by a VALID window. Batch norm is written as a per channel multiply
and add whose constants are computed in float64 and rounded once.

Ops without an exact LiteRT form are refused (TS1412).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ...conform.tflite_build import TfliteBuildError, _Writer
from ...ir.core import Node, Value
from .lower import Lowered, LoweringError, pair, static_shape

T = "litert"
NHWC, NCHW = "nhwc", "nchw"
TO_NHWC, TO_NCHW = (0, 2, 3, 1), (0, 3, 1, 2)

_UNARY = {"relu": "RELU", "sigmoid": "LOGISTIC", "tanh": "TANH", "exp": "EXP", "neg": "NEG", "abs": "ABS",
          "sqrt": "SQRT", "rsqrt": "RSQRT", "sin": "SIN", "cos": "COS", "log": "LOG",
          "logical_not": "LOGICAL_NOT"}
_BINARY = {"add": ("ADD", "AddOptions"), "sub": ("SUB", "SubOptions"), "mul": ("MUL", "MulOptions"),
           "div": ("DIV", "DivOptions"), "maximum": ("MAXIMUM", None), "minimum": ("MINIMUM", None)}


class _W(_Writer):
    def tensor(self, name, shape, dtype=np.float32, data=None):
        S = self.S
        kinds = {np.dtype(np.float32): S.TensorType.FLOAT32, np.dtype(np.int32): S.TensorType.INT32,
                 np.dtype(np.int64): S.TensorType.INT64, np.dtype(np.bool_): S.TensorType.BOOL}
        t = S.TensorT()
        t.name = name
        t.shape = [int(s) for s in shape]
        t.type = kinds[np.dtype(dtype)]
        t.buffer = 0 if data is None else self.buffer(np.asarray(data, dtype=dtype))
        self.tensors.append(t)
        return len(self.tensors) - 1

    def subgraph(self, name: str, build) -> int:
        """A further subgraph (a loop body or condition): ``build()`` adds its tensors and ops and
        returns (inputs, outputs). Buffers and operator codes stay shared with the model; returns
        the subgraph's index (the main graph is 0)."""
        S = self.S
        saved = self.tensors, self.ops
        self.tensors, self.ops = [], []
        try:
            ins, outs = build()
            sg = S.SubGraphT()
            sg.tensors, sg.inputs, sg.outputs, sg.operators, sg.name = self.tensors, list(ins), list(outs), self.ops, name
        finally:
            self.tensors, self.ops = saved
        if not hasattr(self, "extra_subgraphs"):
            self.extra_subgraphs = []
        self.extra_subgraphs.append(sg)
        return len(self.extra_subgraphs)


_NP = {torch.float32: np.float32, torch.int64: np.int64, torch.int32: np.int32, torch.bool: np.bool_}
_COMPARE = {"eq": "EQUAL", "ne": "NOT_EQUAL", "lt": "LESS", "le": "LESS_EQUAL", "gt": "GREATER",
            "ge": "GREATER_EQUAL"}
HANDLED = set(_UNARY) | set(_BINARY) | set(_COMPARE) | {
    "gelu", "linear", "conv2d", "batch_norm", "max_pool2d", "adaptive_avg_pool2d", "mean", "sum", "amax", "amin",
    "vector_norm", "logical_and", "logical_or", "silu", "clamp", "cast", "full", "full_like", "cat", "expand",
    "frozen", "pow", "index_select", "rms_norm", "linear_attention", "linear_attention_state", "softmax",
    "layer_norm", "reshape", "permute", "select", "slice", "matmul", "where", "index", "attention",
    "causal_conv_state"}


def _head_repeats(low: Lowered):
    """reshape (insert a size 1 axis a) -> expand (that axis to r) -> reshape (merge axes a - 1 and
    a): the repeat_interleave of axis a - 1 by r that grouped query attention uses for its key and
    value heads. Returns {final reshape: (input, a - 1, r)} and the two node names it replaces."""
    prod = {n.output.name: n for n in low.nodes}
    uses: Dict[str, int] = {}
    for n in low.nodes:
        for i in n.inputs:
            if i is not None:
                uses[i.name] = uses.get(i.name, 0) + 1
    outs = {v.name for v in low.outputs}
    rep, skip = {}, set()
    for r2 in low.nodes:
        if r2.op != "reshape":
            continue
        e = prod.get(r2.inputs[0].name)
        if e is None or e.op != "expand" or uses.get(e.output.name) != 1 or e.output.name in outs:
            continue
        r1 = prod.get(e.inputs[0].name)
        if r1 is None or r1.op != "reshape" or uses.get(r1.output.name) != 1 or r1.output.name in outs:
            continue
        try:
            xs = [int(d) for d in r1.inputs[0].type.shape]
            s1 = [int(d) for d in r1.output.type.shape]
            se = [int(d) for d in e.output.type.shape]
            s2 = [int(d) for d in r2.output.type.shape]
        except TypeError:
            continue
        if len(s1) != len(xs) + 1:
            continue
        a = next((i for i in range(len(xs)) if s1[i] != xs[i]), len(xs))
        if a == 0 or s1[a] != 1 or s1[:a] + s1[a + 1:] != xs:
            continue
        r = se[a]
        if se[:a] + se[a + 1:] != xs or s2 != xs[:a - 1] + [xs[a - 1] * r] + xs[a:]:
            continue
        rep[r2.output.name] = (r1.inputs[0], a - 1, r)
        skip |= {r1.output.name, e.output.name}
    return rep, skip


def int32_ids(low: Lowered) -> set:
    """int64 program inputs (token ids) used only as gather indices, compared with integer
    constants, or reshaped on the way there: the file takes them as int32 (with the reshapes and
    the compared constants), the index type phone NPU delegates gather with. Values are equal for
    every id below 2^31 (deploy refuses a sample outside that range)."""
    uses: Dict[str, list] = {}
    for n in low.nodes:
        for j, i in enumerate(n.inputs):
            if i is not None:
                uses.setdefault(i.name, []).append((n, j))
    outs = {v.name for v in low.outputs}

    def only_indices(name: str, seen: set) -> bool:
        if name in outs or not uses.get(name):
            return False
        for n, j in uses[name]:
            if (n.op == "index" and j >= 1 and low.is_const(n.inputs[0])) or (n.op == "index_select" and j == 1):
                continue
            if n.op in _COMPARE:
                other = n.inputs[1 - j]
                if other is not None and low.is_const(other):
                    c = low.consts[other.name]
                    if not c.is_floating_point() and (c.numel() == 0 or int(c.abs().max()) < 2 ** 31):
                        continue
                return False
            if n.op == "reshape" and j == 0 and only_indices(n.output.name, seen):
                seen.add(n.output.name)
                continue
            return False
        return True

    found: set = set()
    for v in low.inputs:
        seen: set = set()
        if v.type.dtype == torch.int64 and only_indices(v.name, seen):
            found |= {v.name} | seen
    return found


def _TT(S, dtype: torch.dtype) -> int:
    return {torch.float32: S.TensorType.FLOAT32, torch.int32: S.TensorType.INT32, torch.int64: S.TensorType.INT64,
            torch.bool: S.TensorType.BOOL}[dtype]


def _linear_attention_unrolled(w, S, B, O, n: Node, get, i32, f32, low: Lowered, new, env, shapes) -> None:
    """``linear_attention`` (and ``_state``) with a static T as T steps of plain ops: per step the
    decay, the delta rule correction, the rank one state update and the readout, then PACK of the
    T outputs on the time axis. Exact: the recurrence of truestar.ir.linattn_ops, step by step."""
    a = n.attrs
    rule, scale = a["rule"], float(a["scale"])
    q, k, v, gg, beta = n.inputs[:5]
    s0 = n.inputs[5] if n.op == "linear_attention_state" else None
    qs, vs = static_shape(T, q, n), static_shape(T, v, n)
    Bn, Tn, H, dk = qs
    dv = vs[3]
    if v.type.dtype != torch.float32:
        raise LoweringError(T, n, f"linear attention in {v.type.dtype}")
    per_channel = gg is not None and gg.type.rank == 4
    base = n.output.name
    tens = lambda nm_, shp: w.tensor(f"{base}/{nm_}", shp)  # noqa: E731

    def mul(x, y, shp, nm_):
        o = tens(nm_, shp)
        w.op(B.MUL, [x, y], [o], O.MulOptions, S.MulOptionsT())
        return o

    def binop(code, opt, x, y, shp, nm_):
        o = tens(nm_, shp)
        w.op(code, [x, y], [o], getattr(O, opt), getattr(S, opt + "T")())
        return o

    def rs(x, shp, nm_):
        o = tens(nm_, shp)
        w.op(B.RESHAPE, [x, i32(f"{base}/{nm_}.shape", shp)], [o])
        return o

    def rsum(x, axis, shp, nm_):
        o = tens(nm_, shp)
        opt = S.ReducerOptionsT()
        opt.keepDims = False
        w.op(B.SUM, [x, i32(f"{base}/{nm_}.axes", [axis])], [o], O.ReducerOptions, opt)
        return o

    def step_of(val, t, nm_):
        vsh = static_shape(T, val, n)
        begin, end = [0] * len(vsh), list(vsh)
        begin[1], end[1] = t, t + 1
        opt = S.StridedSliceOptionsT()
        opt.shrinkAxisMask = 1 << 1
        o = tens(f"{nm_}{t}", vsh[:1] + vsh[2:])
        w.op(B.STRIDED_SLICE, [get(val), i32(f"{base}/{nm_}{t}.b", begin), i32(f"{base}/{nm_}{t}.e", end),
                               i32(f"{base}/{nm_}{t}.s", [1] * len(vsh))], [o], O.StridedSliceOptions, opt)
        return o

    full = (Bn, H, dk, dv)
    if s0 is not None:
        Sv = get(s0)
    else:
        Sv = w.tensor(f"{base}/S_init", full, np.float32, np.zeros(full, np.float32))
    scale_t = f32(f"{base}/scale", scale)
    outs = []
    for t in range(Tn):
        if gg is not None:
            gt = step_of(gg, t, "g")
            ex = tens(f"exp{t}", (Bn, H, dk) if per_channel else (Bn, H))
            w.op(B.EXP, [gt], [ex])
            ex4 = rs(ex, [Bn, H, dk, 1] if per_channel else [Bn, H, 1, 1], f"exp4_{t}")
            Sd = mul(Sv, ex4, full, f"Sd{t}")
        else:
            Sd = Sv
        k4 = rs(step_of(k, t, "k"), [Bn, H, dk, 1], f"k4_{t}")
        vt = step_of(v, t, "v")
        if rule == "delta":
            pred = rsum(mul(Sd, k4, full, f"Sk{t}"), 2, (Bn, H, dv), f"pred{t}")
            diff = binop(B.SUB, "SubOptions", vt, pred, (Bn, H, dv), f"diff{t}")
            b3 = rs(step_of(beta, t, "beta"), [Bn, H, 1], f"beta3_{t}")
            u = mul(b3, diff, (Bn, H, dv), f"u{t}")
        else:
            u = vt
        u4 = rs(u, [Bn, H, 1, dv], f"u4_{t}")
        Sv = binop(B.ADD, "AddOptions", Sd, mul(k4, u4, full, f"kuT{t}"), full, f"S{t}")
        q4 = rs(step_of(q, t, "q"), [Bn, H, dk, 1], f"q4_{t}")
        ot = rsum(mul(Sv, q4, full, f"Sq{t}"), 2, (Bn, H, dv), f"oraw{t}")
        outs.append(mul(ot, scale_t, (Bn, H, dv), f"o{t}"))
    opt = S.PackOptionsT()
    opt.valuesCount, opt.axis = Tn, 1
    w.op(B.PACK, outs, [new(n, NCHW)], O.PackOptions, opt)
    if n.op == "linear_attention_state":
        sv = n.extra_outputs[0]
        env[sv.name] = (Sv, NCHW)
        shapes[sv.name] = full


def _linear_attention_loop(w, S, B, O, n: Node, get, i32, f32, low: Lowered, new, env, shapes) -> None:
    """``linear_attention`` (and ``_state``) as one WHILE over the time steps: the body is the step
    of ``_linear_attention_unrolled`` once (GATHER of step t, the decay, the delta rule correction,
    the rank one state update, the readout) and DYNAMIC_UPDATE_SLICE writes the step's output into
    the [B, T, H, dv] result, which starts as a FILL of zeros. The file holds the same ops for every
    T. Exact: the same float32 operations in the same order as the unrolled form."""
    a = n.attrs
    rule, scale = a["rule"], float(a["scale"])
    q, k, v, gg, beta = n.inputs[:5]
    s0 = n.inputs[5] if n.op == "linear_attention_state" else None
    qs, vs = static_shape(T, q, n), static_shape(T, v, n)
    Bn, Tn, H, dk = qs
    dv = vs[3]
    if v.type.dtype != torch.float32:
        raise LoweringError(T, n, f"linear attention in {v.type.dtype}")
    per_channel = gg is not None and gg.type.rank == 4
    base = n.output.name
    full = (Bn, H, dk, dv)
    seqs = [(q, "q"), (k, "k"), (v, "v")] + ([(gg, "g")] if gg is not None else []) \
        + ([(beta, "beta")] if rule == "delta" else [])
    seq_shapes = [static_shape(T, x, n) for x, _ in seqs]
    # loop carried values: t, the state, the output so far, then the sequences (read only)
    carried = [((), np.int32), (full, np.float32), ((Bn, Tn, H, dv), np.float32)] + \
        [(shp, np.float32) for shp in seq_shapes]

    def placeholders(tag):
        return [w.tensor(f"{base}/{tag}/in{j}", shp, dt) for j, (shp, dt) in enumerate(carried)]

    def cond():
        ins = placeholders("cond")
        o = w.tensor(f"{base}/cond/more", (), np.bool_)
        w.op(B.LESS, [ins[0], w.tensor(f"{base}/cond/T", (), np.int32, np.asarray(Tn, np.int32))], [o])
        return ins, [o]

    def body():
        ins = placeholders("body")
        t, Sv, acc = ins[:3]
        seq = {nm_: ins[3 + j] for j, (_, nm_) in enumerate(seqs)}
        tens = lambda nm_, shp: w.tensor(f"{base}/body/{nm_}", shp)  # noqa: E731

        def ci32(nm_, vals):
            arr = np.asarray(vals, np.int32)
            return w.tensor(f"{base}/body/{nm_}", arr.shape, np.int32, arr)

        def mul(x, y, shp, nm_):
            o = tens(nm_, shp)
            w.op(B.MUL, [x, y], [o], O.MulOptions, S.MulOptionsT())
            return o

        def binop(code, opt, x, y, shp, nm_):
            o = tens(nm_, shp)
            w.op(code, [x, y], [o], getattr(O, opt), getattr(S, opt + "T")())
            return o

        def rs(x, shp, nm_):
            o = tens(nm_, shp)
            w.op(B.RESHAPE, [x, ci32(nm_ + ".shape", shp)], [o])
            return o

        def rsum(x, axis, shp, nm_):
            o = tens(nm_, shp)
            opt = S.ReducerOptionsT()
            opt.keepDims = False
            w.op(B.SUM, [x, ci32(nm_ + ".axes", [axis])], [o], O.ReducerOptions, opt)
            return o

        def step(nm_):
            j = [x for _, x in seqs].index(nm_)
            shp = seq_shapes[j]
            o = tens(f"{nm_}_t", shp[:1] + shp[2:])
            opt = S.GatherOptionsT()
            opt.axis = 1
            w.op(B.GATHER, [seq[nm_], t], [o], O.GatherOptions, opt)
            return o

        if gg is not None:
            ex = tens("exp", (Bn, H, dk) if per_channel else (Bn, H))
            w.op(B.EXP, [step("g")], [ex])
            Sd = mul(Sv, rs(ex, [Bn, H, dk, 1] if per_channel else [Bn, H, 1, 1], "exp4"), full, "Sd")
        else:
            Sd = Sv
        k4 = rs(step("k"), [Bn, H, dk, 1], "k4")
        vt = step("v")
        if rule == "delta":
            pred = rsum(mul(Sd, k4, full, "Sk"), 2, (Bn, H, dv), "pred")
            diff = binop(B.SUB, "SubOptions", vt, pred, (Bn, H, dv), "diff")
            u = mul(rs(step("beta"), [Bn, H, 1], "beta3"), diff, (Bn, H, dv), "u")
        else:
            u = vt
        S_new = binop(B.ADD, "AddOptions", Sd, mul(k4, rs(u, [Bn, H, 1, dv], "u4"), full, "kuT"), full, "S")
        q4 = rs(step("q"), [Bn, H, dk, 1], "q4")
        ot = rsum(mul(S_new, q4, full, "Sq"), 2, (Bn, H, dv), "oraw")
        o_t = mul(ot, w.tensor(f"{base}/body/scale", (), np.float32, np.asarray(scale, np.float32)),
                  (Bn, H, dv), "o")
        start = w.tensor(f"{base}/body/start", (4,), np.int32)
        w.op(B.MUL, [ci32("onehot_t", [0, 1, 0, 0]), t], [start], O.MulOptions, S.MulOptionsT())
        acc_new = w.tensor(f"{base}/body/acc", (Bn, Tn, H, dv))
        w.op(B.DYNAMIC_UPDATE_SLICE, [acc, rs(o_t, [Bn, 1, H, dv], "o4"), start], [acc_new],
             O.DynamicUpdateSliceOptions, S.DynamicUpdateSliceOptionsT())
        t_next = w.tensor(f"{base}/body/t1", (), np.int32)
        w.op(B.ADD, [t, ci32("one", 1)], [t_next], O.AddOptions, S.AddOptionsT())
        return ins, [t_next, S_new, acc_new] + ins[3:]

    ci = w.subgraph(f"{base}/cond", cond)
    bi = w.subgraph(f"{base}/body", body)
    t0 = i32(f"{base}/t0", np.asarray(0, np.int32))
    if s0 is not None:
        Sv0 = get(s0, NCHW)
    else:
        Sv0 = w.tensor(f"{base}/S_init", full, np.float32, np.zeros(full, np.float32))
    acc0 = w.tensor(f"{base}/acc0", (Bn, Tn, H, dv))
    w.op(B.FILL, [i32(f"{base}/acc0.dims", [Bn, Tn, H, dv]), f32(f"{base}/zero", 0.0)], [acc0],
         O.FillOptions, S.FillOptionsT())
    outs = [w.tensor(f"{base}/t_end", (), np.int32), w.tensor(f"{base}/S_end", full), new(n, NCHW)] + \
        [w.tensor(f"{base}/{nm_}_end", shp) for (_, nm_), shp in zip(seqs, seq_shapes)]
    opt = S.WhileOptionsT()
    opt.condSubgraphIndex, opt.bodySubgraphIndex = ci, bi
    w.op(B.WHILE, [t0, Sv0, acc0] + [get(x, NCHW) for x, _ in seqs], outs, O.WhileOptions, opt)
    if n.op == "linear_attention_state":
        sv = n.extra_outputs[0]
        env[sv.name] = (outs[1], NCHW)
        shapes[sv.name] = full


def write(low: Lowered, recurrence: str = "loop") -> bytes:
    """``recurrence``: "loop" writes a linear attention recurrence as one WHILE over the time steps
    (the file does not grow with T); "unroll" writes T steps of plain ops (every op one a phone NPU
    delegate takes; the file grows with T)."""
    if recurrence not in ("loop", "unroll"):
        raise LoweringError(T, None, f"recurrence must be 'loop' or 'unroll', got {recurrence!r}")
    try:
        w = _W()
    except TfliteBuildError as e:
        from ...deps import MissingDependencyError

        raise MissingDependencyError("ai_edge_litert", "Writing a .tflite file (truestar export --to litert)",
                                     extra="litert", package="ai-edge-litert") from e
    S, B, O = w.S, w.S.BuiltinOperator, w.S.BuiltinOptions
    env: Dict[str, Tuple[int, str]] = {}  # value name -> (tensor index, layout)
    shapes: Dict[str, Tuple[int, ...]] = {}

    as32 = int32_ids(low)

    def np_dtype(v: Value):
        if v.name in as32:
            return np.int32
        if v.type.dtype not in _NP:
            raise LoweringError(T, None, f"%{v.name} has dtype {v.type.dtype}, which this writer does not emit")
        return _NP[v.type.dtype]

    for v in low.inputs:
        shapes[v.name] = static_shape(T, v)
        env[v.name] = (w.tensor(v.name, shapes[v.name], np_dtype(v)), NCHW)

    def const_t(v: Value, layout=NCHW) -> int:
        a = low.consts[v.name].numpy()
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        if layout == NHWC:
            a = a.transpose(TO_NHWC)
        return w.tensor(v.name, a.shape, a.dtype.type, a)

    def i32(name, vals) -> int:
        a = np.asarray(vals, np.int32)
        return w.tensor(name, a.shape, np.int32, a)

    def f32(name, val) -> int:
        a = np.asarray(val, np.float32)
        return w.tensor(name, a.shape, np.float32, a)

    def get(v: Value, want: Optional[str] = None) -> int:
        """Tensor index of v in layout `want` (None: as stored)."""
        if v.name in low.consts:
            return const_t(v, want or NCHW)
        idx, lay = env[v.name]
        if want is None or want == lay or len(shapes[v.name]) != 4:
            return idx
        if v.name + "@" + want in env:
            return env[v.name + "@" + want][0]
        perm = TO_NHWC if want == NHWC else TO_NCHW
        shp = shapes[v.name]
        tshape = tuple(shp[p] for p in TO_NHWC) if want == NHWC else shp
        out = w.tensor(f"{v.name}/{want}", tshape, np_dtype(v))
        w.op(B.TRANSPOSE, [idx, i32(f"{v.name}/{want}.perm", perm)], [out])
        env[v.name + "@" + want] = (out, want)
        return out

    def layout(v: Value) -> str:
        return NCHW if v.name in low.consts else env[v.name][1]

    def new(n: Node, lay: str) -> int:
        shp = static_shape(T, n.output, n)
        shapes[n.output.name] = shp
        stored = tuple(shp[p] for p in TO_NHWC) if lay == NHWC else shp
        idx = w.tensor(n.output.name, stored, np_dtype(n.output))
        env[n.output.name] = (idx, lay)
        return idx

    def pad_for(n, x_idx, hw, k, s, d, p, value) -> Tuple[int, int]:
        """(input tensor, padding enum): SAME when LiteRT's split equals the IR's padding, else an
        explicit PADV2 and VALID."""
        (H, W), (kh, kw), (sh, sw), (dh, dw), (ph, pw) = hw, k, s, d, p
        if ph == 0 and pw == 0:
            return x_idx, S.Padding.VALID
        same = True
        for size, kk, ss, dd, pp in ((H, kh, sh, dh, ph), (W, kw, sw, dw, pw)):
            out = -(-size // ss)
            total = max((out - 1) * ss + (kk - 1) * dd + 1 - size, 0)
            torch_out = (size + 2 * pp - dd * (kk - 1) - 1) // ss + 1
            if out != torch_out or total // 2 != pp or total - total // 2 != pp:
                same = False
        if same:
            return x_idx, S.Padding.SAME
        n_, c = shapes[n.inputs[0].name][0], shapes[n.inputs[0].name][1]
        padded = w.tensor(f"{n.output.name}/pad", (n_, H + 2 * ph, W + 2 * pw, c))
        pads = i32(f"{n.output.name}/pads", [[0, 0], [ph, ph], [pw, pw], [0, 0]])
        if value == 0.0:  # PAD: XNNPACK takes it, PADV2 it leaves on the builtin kernel
            w.op(B.PAD, [x_idx, pads], [padded], O.PadOptions, S.PadOptionsT())
        else:
            w.op(B.PADV2, [x_idx, pads, f32(f"{n.output.name}/padval", value)], [padded], O.PadV2Options,
                 S.PadV2OptionsT())
        return padded, S.Padding.VALID

    repeat, skip = _head_repeats(low)
    for n in low.nodes:
        a, ins, od = n.attrs, n.inputs, n.output.type.dtype
        if n.output.name in skip:
            continue
        if n.output.name in repeat:
            # repeat_interleave of axis `ax` by r, written as a rank preserving GATHER (indices i // r)
            # instead of the 5-D RESHAPE, BROADCAST_TO, RESHAPE it was imported as: the Galaxy S24
            # NPU computes that BROADCAST_TO wrong (11-30, export03 device bisection)
            x, ax, r = repeat[n.output.name]
            size = static_shape(T, x, n)[ax]
            opt = S.GatherOptionsT()
            opt.axis = ax
            w.op(B.GATHER, [get(x, NCHW), i32(n.output.name + "/heads", np.repeat(np.arange(size), r))],
                 [new(n, NCHW)], O.GatherOptions, opt)
            continue
        if n.op in _UNARY:
            lay = layout(ins[0])
            w.op(getattr(B, _UNARY[n.op]), [get(ins[0])], [new(n, lay)])
        elif n.op == "gelu":
            lay = layout(ins[0])
            opt = S.GeluOptionsT()
            opt.approximate = a.get("approximate", "none") == "tanh"
            w.op(B.GELU, [get(ins[0])], [new(n, lay)], O.GeluOptions, opt)
        elif n.op in _BINARY:
            code, oname = _BINARY[n.op]
            x, y = ins
            r4 = [v for v in (x, y) if len(static_shape(T, v, n)) == 4 and v.name not in low.consts]
            lay = NHWC if r4 and all(layout(v) == NHWC for v in r4) else NCHW
            ops = []
            for v in (x, y):
                vs = static_shape(T, v, n)
                if v.name in low.consts:
                    c = low.consts[v.name].to(od).numpy()
                    if lay == NHWC and c.ndim == 4:
                        c = c.transpose(TO_NHWC)
                    elif lay == NHWC and c.ndim > 0 and c.size > 1:
                        raise LoweringError(T, n, "a broadcast constant against an NHWC value")
                    ops.append(w.tensor(f"{n.output.name}/{v.name}", c.shape, c.dtype.type, c))
                else:
                    ops.append(get(v, lay if len(vs) == 4 else None))
            if oname:
                w.op(getattr(B, code), ops, [new(n, lay)], getattr(O, oname), getattr(S, oname + "T")())
            else:
                w.op(getattr(B, code), ops, [new(n, lay)])
        elif n.op == "linear":
            x, wt, b = ins
            if not low.is_const(wt):
                raise LoweringError(T, n, "linear with a computed weight")
            opt = S.FullyConnectedOptionsT()
            opt.keepNumDims = len(static_shape(T, x, n)) > 2
            w.op(B.FULLY_CONNECTED, [get(x, NCHW), const_t(wt), const_t(b) if b is not None else -1],
                 [new(n, NCHW)], O.FullyConnectedOptions, opt)
        elif n.op == "conv2d":
            x, wt, b = ins
            if not low.is_const(wt):
                raise LoweringError(T, n, "convolution with a computed weight")
            xs = static_shape(T, x, n)
            groups = int(a.get("groups", 1))
            if groups != 1:
                wraw = low.consts[wt.name].numpy().astype(np.float32)   # [C, 1, kh, kw]
                if not (groups == xs[1] == wraw.shape[0] and wraw.shape[1] == 1):
                    raise LoweringError(T, n, "grouped convolution other than depthwise with multiplier 1")
                wdw = np.ascontiguousarray(wraw.transpose(1, 2, 3, 0))  # [1, kh, kw, C]
                bias = (low.consts[b.name].numpy().astype(np.float32) if b is not None
                        else np.zeros(wdw.shape[-1], np.float32))
                (sh, sw), (dh, dw), (ph, pw) = pair(a.get("stride", 1)), pair(a.get("dilation", 1)), pair(a.get("padding", 0))
                src, padding = pad_for(n, get(x, NHWC), xs[2:], wdw.shape[1:3], (sh, sw), (dh, dw), (ph, pw), 0.0)
                opt = S.DepthwiseConv2DOptionsT()
                opt.padding, opt.strideH, opt.strideW, opt.depthMultiplier = padding, sh, sw, 1
                opt.dilationHFactor, opt.dilationWFactor = dh, dw
                w.op(B.DEPTHWISE_CONV_2D, [src, w.tensor(wt.name, wdw.shape, np.float32, wdw),
                                           w.tensor(f"{n.output.name}/bias", bias.shape, np.float32, bias)],
                     [new(n, NHWC)], O.DepthwiseConv2DOptions, opt)
                continue
            wnp = low.consts[wt.name].numpy().astype(np.float32).transpose(0, 2, 3, 1)  # OHWI
            bias = (low.consts[b.name].numpy().astype(np.float32) if b is not None
                    else np.zeros(wnp.shape[0], np.float32))
            (sh, sw), (dh, dw), (ph, pw) = pair(a.get("stride", 1)), pair(a.get("dilation", 1)), pair(a.get("padding", 0))
            src, padding = pad_for(n, get(x, NHWC), xs[2:], wnp.shape[1:3], (sh, sw), (dh, dw), (ph, pw), 0.0)
            opt = S.Conv2DOptionsT()
            opt.padding, opt.strideH, opt.strideW = padding, sh, sw
            opt.dilationHFactor, opt.dilationWFactor = dh, dw
            w.op(B.CONV_2D, [src, w.tensor(wt.name, wnp.shape, np.float32, wnp),
                             w.tensor(f"{n.output.name}/bias", bias.shape, np.float32, bias)],
                 [new(n, NHWC)], O.Conv2DOptions, opt)
        elif n.op == "batch_norm":
            x, g_, b_, mean, var = ins
            if not all(v is None or low.is_const(v) for v in (g_, b_, mean, var)):
                raise LoweringError(T, n, "batch norm with computed statistics")
            m = low.consts[mean.name].double()
            inv = 1.0 / torch.sqrt(low.consts[var.name].double() + float(a["eps"]))
            scale = inv * (low.consts[g_.name].double() if g_ is not None else 1.0)
            shift = (low.consts[b_.name].double() if b_ is not None else 0.0) - m * scale
            xs = static_shape(T, x, n)
            lay = NHWC if len(xs) == 4 else NCHW
            if len(xs) != 4 and len(xs) != 2:
                raise LoweringError(T, n, f"batch norm on a rank {len(xs)} tensor")
            sc, sf = scale.float().numpy(), shift.float().numpy()
            mid = w.tensor(f"{n.output.name}/scaled", tuple(xs[p] for p in TO_NHWC) if lay == NHWC else xs)
            w.op(B.MUL, [get(x, lay if len(xs) == 4 else None), f32(f"{n.output.name}/scale", sc)], [mid],
                 O.MulOptions, S.MulOptionsT())
            w.op(B.ADD, [mid, f32(f"{n.output.name}/shift", sf)], [new(n, lay)], O.AddOptions, S.AddOptionsT())
        elif n.op == "max_pool2d":
            x = ins[0]
            xs = static_shape(T, x, n)
            k, (sh, sw) = pair(a["kernel_size"]), pair(a.get("stride") or a["kernel_size"])
            if pair(a.get("dilation", 1)) != (1, 1):
                raise LoweringError(T, n, "dilated max pooling")
            ph, pw = pair(a.get("padding", 0))
            os_ = static_shape(T, n.output, n)
            if a.get("ceil_mode") and any(o != (s + 2 * p - kk) // st + 1 for o, s, p, kk, st in
                                          zip(os_[2:], xs[2:], (ph, pw), k, (sh, sw))):
                raise LoweringError(T, n, "ceil mode pooling that adds a partial window")
            src, padding = pad_for(n, get(x, NHWC), xs[2:], k, (sh, sw), (1, 1), (ph, pw), -np.inf)
            opt = S.Pool2DOptionsT()
            opt.padding, opt.strideH, opt.strideW, opt.filterHeight, opt.filterWidth = padding, sh, sw, k[0], k[1]
            w.op(B.MAX_POOL_2D, [src], [new(n, NHWC)], O.Pool2DOptions, opt)
        elif n.op == "adaptive_avg_pool2d":
            if tuple(int(d) for d in n.output.type.shape[-2:]) != (1, 1):
                raise LoweringError(T, n, "adaptive average pooling to more than one cell")
            opt = S.ReducerOptionsT()
            opt.keepDims = True
            w.op(B.MEAN, [get(ins[0], NHWC), i32(f"{n.output.name}/axes", [1, 2])], [new(n, NHWC)],
                 O.ReducerOptions, opt)
        elif n.op in ("mean", "sum", "amax", "amin"):
            dims = a.get("dims")
            rank = len(static_shape(T, ins[0], n))
            dims = list(range(rank)) if dims is None or len(dims) == 0 else (
                [dims] if isinstance(dims, int) else list(dims))
            opt = S.ReducerOptionsT()
            opt.keepDims = bool(a.get("keepdim", False))
            code = {"mean": B.MEAN, "sum": B.SUM, "amax": B.REDUCE_MAX, "amin": B.REDUCE_MIN}[n.op]
            w.op(code, [get(ins[0], NCHW), i32(f"{n.output.name}/axes", [d % rank for d in dims])],
                 [new(n, NCHW)], O.ReducerOptions, opt)
        elif n.op == "vector_norm":
            if float(a.get("ord", 2.0)) != 2.0:
                raise LoweringError(T, n, f"vector norm of order {a.get('ord')}")
            xs = static_shape(T, ins[0], n)
            rank = len(xs)
            dims = a.get("dims")
            dims = list(range(rank)) if dims is None or len(dims) == 0 else [int(d) % rank for d in dims]
            base = n.output.name
            xi = get(ins[0], NCHW)
            sq = w.tensor(base + "/sq", xs)
            w.op(B.MUL, [xi, xi], [sq], O.MulOptions, S.MulOptionsT())
            opt = S.ReducerOptionsT()
            opt.keepDims = bool(a.get("keepdim", False))
            ss = w.tensor(base + "/sumsq", static_shape(T, n.output, n))
            w.op(B.SUM, [sq, i32(base + "/axes", dims)], [ss], O.ReducerOptions, opt)
            w.op(B.SQRT, [ss], [new(n, NCHW)])
        elif n.op in _COMPARE:
            x, y = ins
            want = x.type.dtype if x.type.dtype.is_floating_point else y.type.dtype
            ops = []
            ids32 = any(v.name in as32 for v in (x, y))
            for v in (x, y):
                if v.name in low.consts:
                    c = low.consts[v.name].to(want).numpy()
                    if ids32:   # compared with int32 token ids (int32_ids checked the range)
                        c = c.astype(np.int32)
                    ops.append(w.tensor(f"{n.output.name}/{v.name}", c.shape, c.dtype.type, c))
                elif v.type.dtype != want:
                    raise LoweringError(T, n, "a comparison of two computed values of different dtypes")
                else:
                    ops.append(get(v, NCHW))
            w.op(getattr(B, _COMPARE[n.op]), ops, [new(n, NCHW)])
        elif n.op in ("logical_and", "logical_or"):
            w.op(B.LOGICAL_AND if n.op == "logical_and" else B.LOGICAL_OR, [get(ins[0], NCHW), get(ins[1], NCHW)],
                 [new(n, NCHW)])
        elif n.op == "silu":
            lay = layout(ins[0])
            xi = get(ins[0])
            shp = static_shape(T, n.output, n)
            sg = w.tensor(n.output.name + "/sigmoid", tuple(shp[p] for p in TO_NHWC) if lay == NHWC else shp)
            w.op(B.LOGISTIC, [xi], [sg])
            w.op(B.MUL, [xi, sg], [new(n, lay)], O.MulOptions, S.MulOptionsT())
        elif n.op == "clamp":
            lo, hi = a.get("min"), a.get("max")
            cur = get(ins[0], NCHW)
            shp = static_shape(T, n.output, n)
            npd = _NP[od]
            if lo is not None:
                nxt = new(n, NCHW) if hi is None else w.tensor(n.output.name + "/lo", shp, npd)
                w.op(B.MAXIMUM, [cur, w.tensor(n.output.name + "/min", (), npd, np.asarray(lo, npd))], [nxt])
                cur = nxt
            if hi is not None:
                w.op(B.MINIMUM, [cur, w.tensor(n.output.name + "/max", (), npd, np.asarray(hi, npd))], [new(n, NCHW)])
        elif n.op == "cast":
            src_dt = ins[0].type.dtype
            if src_dt == od:   # an identity cast: the value itself
                idx, lay = env[ins[0].name] if ins[0].name not in low.consts else (const_t(ins[0]), NCHW)
                env[n.output.name] = (idx, lay)
                shapes[n.output.name] = static_shape(T, n.output, n)
                continue
            opt = S.CastOptionsT()
            opt.inDataType, opt.outDataType = _TT(S, src_dt), _TT(S, od)
            w.op(B.CAST, [get(ins[0], NCHW)], [new(n, NCHW)], O.CastOptions, opt)
        elif n.op in ("full", "full_like"):
            shp = static_shape(T, n.output, n)
            c = np.full(shp, a["value"], _NP[od])
            idx = w.tensor(n.output.name, shp, _NP[od], c)
            env[n.output.name] = (idx, NCHW)
            shapes[n.output.name] = shp
        elif n.op == "cat":
            rank = len(static_shape(T, n.output, n))
            opt = S.ConcatenationOptionsT()
            opt.axis = int(a["dim"]) % rank
            w.op(B.CONCATENATION, [get(v, NCHW) for v in ins], [new(n, NCHW)], O.ConcatenationOptions, opt)
        elif n.op == "expand":
            shp = static_shape(T, n.output, n)
            # op version 2: LiteRT's builtin BROADCAST_TO starts at 2 (version 1 was the select TF op)
            w.op(B.BROADCAST_TO, [get(ins[0], NCHW), i32(n.output.name + "/shape", shp)], [new(n, NCHW)], version=2)
        elif n.op == "frozen":   # the identity (no derivative): the value itself
            src = ins[0]
            env[n.output.name] = env[src.name] if src.name not in low.consts else (const_t(src), NCHW)
            shapes[n.output.name] = static_shape(T, n.output, n)
        elif n.op == "pow":
            ev = low.consts[ins[1].name].double().numpy() if low.is_const(ins[1]) else None
            if ev is not None and ev.size == 1 and float(ev.reshape(())) == 2.0:
                xi = get(ins[0], NCHW)
                w.op(B.MUL, [xi, xi], [new(n, NCHW)], O.MulOptions, S.MulOptionsT())
            elif ev is not None and ev.size == 1:
                w.op(B.POW, [get(ins[0], NCHW), f32(n.output.name + "/exp", float(ev.reshape(())))], [new(n, NCHW)])
            else:
                raise LoweringError(T, n, "pow with a computed exponent")
        elif n.op == "index_select":
            xs = static_shape(T, ins[0], n)
            d = int(a["dim"]) % len(xs)
            if not low.is_const(ins[1]):   # an embedding lookup: GATHER with the computed indices
                opt = S.GatherOptionsT()
                opt.axis = d
                w.op(B.GATHER, [const_t(ins[0]) if low.is_const(ins[0]) else get(ins[0], NCHW), get(ins[1], NCHW)],
                     [new(n, NCHW)], O.GatherOptions, opt)
                continue
            idx = low.consts[ins[1].name].numpy().astype(np.int64).reshape(-1)
            if idx.size and np.array_equal(idx, np.arange(idx[0], idx[0] + idx.size)) and idx[0] >= 0:
                begin, end = [0] * len(xs), list(xs)
                begin[d], end[d] = int(idx[0]), int(idx[0]) + idx.size
                base = n.output.name
                w.op(B.STRIDED_SLICE, [get(ins[0], NCHW), i32(base + "/begin", begin), i32(base + "/end", end),
                                       i32(base + "/strides", [1] * len(xs))], [new(n, NCHW)],
                     O.StridedSliceOptions, S.StridedSliceOptionsT())
            else:
                opt = S.GatherOptionsT()
                opt.axis = d
                w.op(B.GATHER, [get(ins[0], NCHW), i32(n.output.name + "/idx", idx)], [new(n, NCHW)],
                     O.GatherOptions, opt)
        elif n.op == "rms_norm":
            x, g_ = ins
            k = len(a["normalized_shape"])
            xs = static_shape(T, x, n)
            red = xs[:-k] + (1,) * k
            base = n.output.name
            xi = get(x, NCHW)
            sq = w.tensor(base + "/sq", xs)
            w.op(B.MUL, [xi, xi], [sq], O.MulOptions, S.MulOptionsT())
            ro = S.ReducerOptionsT()
            ro.keepDims = True
            ms = w.tensor(base + "/ms", red)
            w.op(B.MEAN, [sq, i32(base + "/axes", list(range(len(xs) - k, len(xs))))], [ms], O.ReducerOptions, ro)
            me = w.tensor(base + "/ms_eps", red)
            w.op(B.ADD, [ms, f32(base + "/eps", float(a["eps"]))], [me], O.AddOptions, S.AddOptionsT())
            inv = w.tensor(base + "/inv", red)
            w.op(B.RSQRT, [me], [inv])
            last = new(n, NCHW) if g_ is None else w.tensor(base + "/normed", xs)
            w.op(B.MUL, [xi, inv], [last], O.MulOptions, S.MulOptionsT())
            if g_ is not None:
                w.op(B.MUL, [last, const_t(g_) if low.is_const(g_) else get(g_, NCHW)], [new(n, NCHW)],
                     O.MulOptions, S.MulOptionsT())
        elif n.op == "causal_conv_state":
            # z = [s0 | x] (zeros without s0); y = act(b + sum_j w[:, j] * z[:, :, off + j : off + j + T])
            # with off = width - (K - 1); S = z[:, :, T:]. Plain ops, each one a phone NPU takes.
            x, s0, wv, bv = ins[:4]
            if not low.is_const(wv) or (bv is not None and not low.is_const(bv)):
                raise LoweringError(T, n, "causal_conv_state with computed weights")
            Bn, Cn, Tn = static_shape(T, x, n)
            width, K = int(a["width"]), int(wv.type.shape[1])
            base = n.output.name
            wa = low.consts[wv.name].numpy().astype(np.float32)
            if s0 is not None:
                zst = get(s0, NCHW)
            else:
                zst = w.tensor(base + "/s0", (Bn, Cn, width), np.float32, np.zeros((Bn, Cn, width), np.float32))
            z = w.tensor(base + "/z", (Bn, Cn, width + Tn))
            co = S.ConcatenationOptionsT()
            co.axis = 2
            w.op(B.CONCATENATION, [zst, get(x, NCHW)], [z], O.ConcatenationOptions, co)

            def window(start, length, nm_):
                o = w.tensor(f"{base}/{nm_}", (Bn, Cn, length))
                w.op(B.STRIDED_SLICE, [z, i32(f"{base}/{nm_}.b", [0, 0, start]),
                                       i32(f"{base}/{nm_}.e", [Bn, Cn, start + length]),
                                       i32(f"{base}/{nm_}.s", [1, 1, 1])], [o], O.StridedSliceOptions,
                     S.StridedSliceOptionsT())
                return o
            off = width - (K - 1)
            acc = None
            for j in range(K):
                term = w.tensor(f"{base}/t{j}", (Bn, Cn, Tn))
                w.op(B.MUL, [window(off + j, Tn, f"win{j}"),
                             w.tensor(f"{base}/w{j}", (1, Cn, 1), np.float32, wa[:, j].reshape(1, Cn, 1))],
                     [term], O.MulOptions, S.MulOptionsT())
                if acc is None:
                    acc = term
                else:
                    nxt = w.tensor(f"{base}/acc{j}", (Bn, Cn, Tn))
                    w.op(B.ADD, [acc, term], [nxt], O.AddOptions, S.AddOptionsT())
                    acc = nxt
            if bv is not None:
                nxt = w.tensor(base + "/biased", (Bn, Cn, Tn))
                w.op(B.ADD, [acc, w.tensor(base + "/b", (1, Cn, 1), np.float32,
                                           low.consts[bv.name].numpy().astype(np.float32).reshape(1, Cn, 1))],
                     [nxt], O.AddOptions, S.AddOptionsT())
                acc = nxt
            if a.get("activation") == "silu":
                sg = w.tensor(base + "/sigmoid", (Bn, Cn, Tn))
                w.op(B.LOGISTIC, [acc], [sg])
                w.op(B.MUL, [acc, sg], [new(n, NCHW)], O.MulOptions, S.MulOptionsT())
            else:
                w.op(B.RESHAPE, [acc, i32(base + "/shape", [Bn, Cn, Tn])], [new(n, NCHW)])
            if n.extra_outputs:
                sv = n.extra_outputs[0]
                env[sv.name] = (window(Tn, width, "state"), NCHW)
                shapes[sv.name] = (Bn, Cn, width)
        elif n.op in ("linear_attention", "linear_attention_state"):
            (_linear_attention_loop if recurrence == "loop" else _linear_attention_unrolled)(
                w, S, B, O, n, get, i32, f32, low, new, env, shapes)
        elif n.op == "softmax":
            rank = len(static_shape(T, ins[0], n))
            if int(a["dim"]) % rank != rank - 1:
                raise LoweringError(T, n, "softmax over a dim other than the last")
            opt = S.SoftmaxOptionsT()
            opt.beta = 1.0
            w.op(B.SOFTMAX, [get(ins[0], NCHW)], [new(n, NCHW)], O.SoftmaxOptions, opt)
        elif n.op == "layer_norm":
            x, g_, b_ = ins
            if len(a["normalized_shape"]) != 1:
                raise LoweringError(T, n, "layer norm over more than one dim")
            xs = static_shape(T, x, n)
            red = xs[:-1] + (1,)
            base = n.output.name
            xi = get(x, NCHW)
            axis = i32(base + "/axis", [len(xs) - 1])
            ro = S.ReducerOptionsT()
            ro.keepDims = True
            mu = w.tensor(base + "/mean", red)
            w.op(B.MEAN, [xi, axis], [mu], O.ReducerOptions, ro)
            sq = w.tensor(base + "/sqdiff", xs)
            w.op(B.SQUARED_DIFFERENCE, [xi, mu], [sq])
            var = w.tensor(base + "/var", red)
            w.op(B.MEAN, [sq, axis], [var], O.ReducerOptions, ro)
            ve = w.tensor(base + "/var_eps", red)
            w.op(B.ADD, [var, f32(base + "/eps", float(a["eps"]))], [ve], O.AddOptions, S.AddOptionsT())
            inv = w.tensor(base + "/inv", red)
            w.op(B.RSQRT, [ve], [inv])
            cen = w.tensor(base + "/centered", xs)
            w.op(B.SUB, [xi, mu], [cen], O.SubOptions, S.SubOptionsT())
            last = new(n, NCHW) if g_ is None and b_ is None else w.tensor(base + "/normed", xs)
            w.op(B.MUL, [cen, inv], [last], O.MulOptions, S.MulOptionsT())
            if g_ is not None:
                gout = new(n, NCHW) if b_ is None else w.tensor(base + "/scaled", xs)
                w.op(B.MUL, [last, const_t(g_)], [gout], O.MulOptions, S.MulOptionsT())
                last = gout
            if b_ is not None:
                w.op(B.ADD, [last, const_t(b_)], [new(n, NCHW)], O.AddOptions, S.AddOptionsT())
        elif n.op == "reshape":
            shp = static_shape(T, n.output, n)
            w.op(B.RESHAPE, [get(ins[0], NCHW), i32(n.output.name + "/shape", shp)], [new(n, NCHW)])
        elif n.op == "permute":
            rank = len(static_shape(T, ins[0], n))
            w.op(B.TRANSPOSE, [get(ins[0], NCHW), i32(n.output.name + "/perm", [d % rank for d in a["dims"]])],
                 [new(n, NCHW)])
        elif n.op in ("select", "slice"):
            xs = static_shape(T, ins[0], n)
            d = int(a["dim"]) % len(xs)
            begin, end, strides = [0] * len(xs), list(xs), [1] * len(xs)
            opt = S.StridedSliceOptionsT()
            if n.op == "select":
                i = int(a["index"]) % xs[d]
                begin[d], end[d] = i, i + 1
                opt.shrinkAxisMask = 1 << d
            else:
                st = a.get("step", 1) or 1
                if st < 1:
                    raise LoweringError(T, n, "a slice with a negative step")
                s0, e0, _ = slice(a.get("start"), a.get("end"), st).indices(xs[d])
                begin[d], end[d], strides[d] = s0, e0, st
            base = n.output.name
            w.op(B.STRIDED_SLICE, [get(ins[0], NCHW), i32(base + "/begin", begin), i32(base + "/end", end),
                                   i32(base + "/strides", strides)], [new(n, NCHW)], O.StridedSliceOptions, opt)
        elif n.op == "matmul":
            opt = S.BatchMatMulOptionsT()
            w.op(B.BATCH_MATMUL, [get(ins[0], NCHW), get(ins[1], NCHW)], [new(n, NCHW)], O.BatchMatMulOptions, opt)
        elif n.op == "where":
            c, x, y = ins
            ops = []
            for v in (c, x, y):
                if v.name in low.consts:
                    arr = low.consts[v.name]
                    arr = (arr.to(od) if v is not c else arr).numpy()
                    ops.append(w.tensor(f"{n.output.name}/{v.name}", arr.shape, arr.dtype.type, arr))
                else:
                    ops.append(get(v, NCHW))
            w.op(B.SELECT_V2, ops, [new(n, NCHW)], O.SelectV2Options, S.SelectV2OptionsT())
        elif n.op == "index":
            x, idx = ins[0], list(ins[1:])
            if len(idx) != 1 or idx[0] is None or not low.is_const(x):
                raise LoweringError(T, n, "advanced indexing other than a constant table gathered on dim 0")
            opt = S.GatherOptionsT()
            opt.axis = 0
            w.op(B.GATHER, [const_t(x), get(idx[0])], [new(n, NCHW)], O.GatherOptions, opt)
        elif n.op == "attention":
            q, k, v, mask = ins
            qs = static_shape(T, q, n)
            ks = static_shape(T, k, n)
            scale = a.get("scale")
            scale = 1.0 / math.sqrt(qs[-1]) if scale is None else float(scale)
            base = n.output.name
            sshape = qs[:-1] + (ks[-2],)
            s = w.tensor(base + "/scores", sshape)
            opt = S.BatchMatMulOptionsT()
            opt.adjY = True
            w.op(B.BATCH_MATMUL, [get(q, NCHW), get(k, NCHW)], [s], O.BatchMatMulOptions, opt)
            s2 = w.tensor(base + "/scaled", sshape)
            w.op(B.MUL, [s, f32(base + "/scale", scale)], [s2], O.MulOptions, S.MulOptionsT())
            s = s2
            keep = None
            if a.get("is_causal"):
                keep = np.tril(np.ones((qs[-2], ks[-2]), np.bool_))
            computed = None
            if mask is not None:
                if low.is_const(mask) and mask.type.dtype == torch.bool:
                    mk = low.consts[mask.name].numpy()
                    keep = mk if keep is None else (keep & mk)
                elif mask.type.dtype == torch.bool:
                    computed = get(mask, NCHW)
                elif low.is_const(mask) or mask.type.dtype == torch.float32:
                    s_add = w.tensor(base + "/biased", sshape)
                    w.op(B.ADD, [s, get(mask, NCHW)], [s_add], O.AddOptions, S.AddOptionsT())
                    s = s_add
                else:
                    raise LoweringError(T, n, f"attention mask of dtype {mask.type.dtype}")
            if keep is not None:
                s3 = w.tensor(base + "/masked", sshape)
                w.op(B.SELECT_V2, [w.tensor(base + "/keep", keep.shape, np.bool_, keep), s,
                                   f32(base + "/ninf", -np.inf)], [s3], O.SelectV2Options, S.SelectV2OptionsT())
                s = s3
            if computed is not None:
                s4 = w.tensor(base + "/masked2", sshape)
                w.op(B.SELECT_V2, [computed, s, f32(base + "/ninf2", -np.inf)], [s4], O.SelectV2Options,
                     S.SelectV2OptionsT())
                s = s4
            p = w.tensor(base + "/probs", sshape)
            so = S.SoftmaxOptionsT()
            so.beta = 1.0
            w.op(B.SOFTMAX, [s], [p], O.SoftmaxOptions, so)
            w.op(B.BATCH_MATMUL, [p, get(v, NCHW)], [new(n, NCHW)], O.BatchMatMulOptions, S.BatchMatMulOptionsT())
        else:
            raise LoweringError(T, n, f"op {n.op} has no LiteRT lowering")

    outs = []
    for v in low.outputs:
        if v.name in low.consts:
            raise LoweringError(T, None, f"output %{v.name} does not depend on the inputs")
        outs.append(get(v, NCHW))
    in_idx = [env[v.name][0] for v in low.inputs]
    return w.finish(in_idx, outs, [v.name for v in low.inputs], [v.name for v in low.outputs])
