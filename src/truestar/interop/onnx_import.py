"""ONNX to Truestar IR: a one way importer (docs/ONNX_IMPORT.md, 2026-11-25).

    from truestar.interop.onnx_import import import_onnx
    prog = import_onnx("model.onnx")              # a truestar.ir.Program; weights become params
    (y,) = truestar.ir.run(prog, x)               # the float64 reference
    cp = compile_program(prog, "cuda", "float32") # Truestar's own kernels

Every ONNX node becomes IR ops with the ONNX semantics written out (Gemm's transposes and scales,
Conv's pads, Clip's optional bounds, numpy broadcasting). Shapes are static except dims the model
names (``dim_param``), which become Truestar symbols, so an exported dynamic batch stays one program.
Shape arithmetic (Shape, Gather, Concat, Unsqueeze, Reshape targets, ConstantOfShape) is folded at
import time, with symbolic dims carried as expressions; any other node whose inputs are all
constants is folded by ONNX's own reference evaluator.

Loud: every node without a rule is listed at once (TS1490) and nothing is returned; an attribute
or dtype outside what is translated (Conv 3D, auto_pad SAME, a non float tensor where a float is
needed) raises TS1491 naming the node.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from .._sympy import sympy, is_a  # noqa: F401 (imported on first use)
import torch

from ..ir.core import Builder, Program, Value


class OnnxImportError(ValueError):
    """An ONNX model this importer cannot translate exactly (TS1490, TS1491)."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


_NP_TO_TORCH = {np.dtype(np.float32): torch.float32, np.dtype(np.float64): torch.float64,
                np.dtype(np.float16): torch.float16, np.dtype(np.int64): torch.int64,
                np.dtype(np.int32): torch.int32, np.dtype(np.bool_): torch.bool, np.dtype(np.int8): torch.int8,
                np.dtype(np.uint8): torch.uint8}

UNARY = {"Relu": "relu", "Sigmoid": "sigmoid", "Tanh": "tanh", "Erf": "erf", "Sqrt": "sqrt", "Exp": "exp",
         "Log": "log", "Neg": "neg", "Reciprocal": "reciprocal", "Sin": "sin", "Cos": "cos",
         "HardSwish": "hardswish", "Abs": "abs"}
BINARY = {"Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div", "Pow": "pow"}
COMPARE = {"Equal": "eq", "Less": "lt", "Greater": "gt", "LessOrEqual": "le", "GreaterOrEqual": "ge"}


def _attrs(node) -> Dict[str, Any]:
    from onnx import helper

    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


class _Importer:
    def __init__(self, model, name: Optional[str]):
        import onnx
        from onnx import numpy_helper

        self.onnx = onnx
        self.nh = numpy_helper
        self.model = model
        g = model.graph
        self.b = Builder(name or g.name or "onnx")
        self.env: Dict[str, Any] = {}       # name -> Value (tensor) or np.ndarray (constant, maybe object dtype)
        self.opset = max([o.version for o in model.opset_import if o.domain in ("", "ai.onnx")] or [13])
        for init in g.initializer:
            self.env[init.name] = numpy_helper.to_array(init)
        for vi in g.input:
            if vi.name in self.env:
                continue
            tt = vi.type.tensor_type
            dtype = _NP_TO_TORCH[np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type))]
            shape = []
            for k, d in enumerate(tt.shape.dim):
                if d.HasField("dim_value"):
                    shape.append(int(d.dim_value))
                else:
                    shape.append(_sym_name(d.dim_param or f"{vi.name}_{k}"))
            self.env[vi.name] = self.b.input(_ident(vi.name), dtype, shape)
        self.n_param = 0

    # -------------------------------------------------------------- values

    def err(self, node, msg):
        return OnnxImportError("TS1491", f"ONNX node {node.name or node.op_type} ({node.op_type}): {msg}")

    def tensor(self, x, like: Optional[Value] = None) -> Value:
        """A constant becomes a param (float constants take ``like``'s float dtype when given)."""
        if isinstance(x, Value):
            return x
        a = np.asarray(x)
        if a.dtype == object:
            raise OnnxImportError("TS1491", "a shape computed from symbolic dims is used as tensor data")
        t = torch.from_numpy(np.ascontiguousarray(a).copy())
        if like is not None and t.dtype.is_floating_point and like.type.dtype.is_floating_point:
            t = t.to(like.type.dtype)
        elif like is not None and not t.dtype.is_floating_point and like.type.dtype.is_floating_point:
            t = t.to(like.type.dtype)
        self.n_param += 1
        return self.b.param(f"c{self.n_param}", t)

    def pair(self, a, b):
        if isinstance(a, Value) and not isinstance(b, Value):
            b = self.tensor(b, a)
        elif isinstance(b, Value) and not isinstance(a, Value):
            a = self.tensor(a, b)
        if a.type.dtype != b.type.dtype and a.type.dtype.is_floating_point != b.type.dtype.is_floating_point:
            raise OnnxImportError("TS1491", f"mixed dtypes {a.type.dtype} and {b.type.dtype}")
        return a, b

    def op(self, name, *ins, **attrs) -> Value:
        return self.b.op(name, *ins, **attrs)

    def shape_of(self, x) -> List[Any]:
        return list(x.type.shape) if isinstance(x, Value) else list(np.shape(x))

    def ints(self, x, node) -> List[Any]:
        if isinstance(x, Value):
            raise self.err(node, "needs a shape or index known at import time, got a run time tensor")
        return [_dim(v) for v in np.asarray(x).reshape(-1).tolist()]

    # -------------------------------------------------------------- run

    def run(self) -> Program:
        g = self.model.graph
        missing = sorted({n.op_type for n in g.node if not hasattr(self, "op_" + n.op_type)})
        if missing:
            raise OnnxImportError("TS1490", f"no import rule for ONNX op(s) {missing}; nothing was imported. "
                                            f"Supported: {sorted(SUPPORTED)}")
        for node in g.node:
            ins = [self.env[n] if n else None for n in node.input]
            if all(not isinstance(v, Value) for v in ins if v is not None) and node.op_type not in ("Constant",) \
                    and not any(isinstance(v, np.ndarray) and v.dtype == object for v in ins if v is not None):
                outs = self.fold(node, ins)
            else:
                outs = getattr(self, "op_" + node.op_type)(node, ins, _attrs(node))
            outs = outs if isinstance(outs, (list, tuple)) else [outs]
            for n, v in zip(node.output, outs):
                if n:
                    self.env[n] = v
        results = []
        for o in g.output:
            v = self.env[o.name]
            results.append(self.tensor(v) if not isinstance(v, Value) else v)
        return self.b.build(results)

    def fold(self, node, ins):
        if node.op_type == "Constant":
            return self.op_Constant(node, ins, _attrs(node))
        from onnx.reference import ReferenceEvaluator

        g = self.onnx.helper.make_graph(
            [node], "fold",
            [self.onnx.helper.make_tensor_value_info(f"i{k}", self.onnx.helper.np_dtype_to_tensor_dtype(np.asarray(v).dtype),
                                                     np.shape(v)) for k, v in enumerate(ins) if v is not None],
            [self.onnx.helper.make_tensor_value_info(o, 0, None) for o in node.output if o])
        g.node[0].ClearField("input")
        k = 0
        for v in ins:
            g.node[0].input.append("" if v is None else f"i{k}")
            k += v is not None
        m = self.onnx.helper.make_model(g, opset_imports=list(self.model.opset_import))
        feeds = {f"i{k}": np.asarray(v) for k, v in enumerate([v for v in ins if v is not None])}
        return list(ReferenceEvaluator(m).run(None, feeds))

    # -------------------------------------------------------------- constants and shapes

    def op_Constant(self, node, ins, a):
        if "value" in a:
            return self.nh.to_array(a["value"])
        for k, dt in (("value_float", np.float32), ("value_int", np.int64)):
            if k in a:
                return np.array(a[k], dtype=dt)
        for k, dt in (("value_floats", np.float32), ("value_ints", np.int64)):
            if k in a:
                return np.array(list(a[k]), dtype=dt)
        raise self.err(node, f"Constant with {sorted(a)} is not supported")

    def op_Shape(self, node, ins, a):
        s = self.shape_of(ins[0])
        s = s[a.get("start", 0):a.get("end", len(s))] if ("start" in a or "end" in a) else s
        return _vec(s)

    def op_Size(self, node, ins, a):
        n = 1
        for d in self.shape_of(ins[0]):
            n = n * d
        return _vec([n]).reshape(())

    def op_ConstantOfShape(self, node, ins, a):
        shape = self.ints(ins[0], node)
        val = self.nh.to_array(a["value"]) if "value" in a else np.zeros(1, np.float32)
        if any(not isinstance(d, int) for d in shape):
            dt = _NP_TO_TORCH[val.dtype]
            return self.op("full", shape=shape, value=float(val.reshape(-1)[0]) if dt.is_floating_point
                           else int(val.reshape(-1)[0]), dtype=dt)
        return np.full(shape, val.reshape(-1)[0], dtype=val.dtype)

    def _shape_op(self, node, ins, fn):
        x = ins[0]
        if isinstance(x, Value):
            return None
        return fn(np.asarray(x))

    # -------------------------------------------------------------- elementwise

    def _unary(self, node, ins, a):
        return self.op(UNARY[node.op_type], ins[0])

    def _binary(self, node, ins, a):
        if not isinstance(ins[0], Value) and not isinstance(ins[1], Value):   # symbolic shape arithmetic
            x, y = np.asarray(ins[0]), np.asarray(ins[1])
            f = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.floor_divide}[node.op_type]
            return f(x, y)
        x, y = self.pair(ins[0], ins[1])
        if node.op_type == "Div" and not x.type.dtype.is_floating_point:
            raise self.err(node, "integer Div on run time tensors is not supported")
        return self.op(BINARY[node.op_type], x, y)

    def _compare(self, node, ins, a):
        x, y = self.pair(ins[0], ins[1])
        return self.op(COMPARE[node.op_type], x, y)

    def op_Not(self, node, ins, a):
        return self.op("logical_not", ins[0])

    def op_Where(self, node, ins, a):
        c = self.tensor(ins[0]) if not isinstance(ins[0], Value) else ins[0]
        x, y = self.pair(ins[1], ins[2])
        return self.op("where", c, x, y)

    def op_Max(self, node, ins, a):
        return self._fold_pairwise(ins, "maximum")

    def op_Min(self, node, ins, a):
        return self._fold_pairwise(ins, "minimum")

    def _fold_pairwise(self, ins, op):
        acc = ins[0]
        for x in ins[1:]:
            p, q = self.pair(acc, x)
            acc = self.op(op, p, q)
        return acc

    def op_Clip(self, node, ins, a):
        lo = a.get("min") if len(ins) < 2 or ins[1] is None else float(np.asarray(ins[1]))
        hi = a.get("max") if len(ins) < 3 or ins[2] is None else float(np.asarray(ins[2]))
        return self.op("clamp", ins[0], min=lo, max=hi)

    def op_LeakyRelu(self, node, ins, a):
        x = ins[0]
        alpha = float(a.get("alpha", 0.01))
        neg = self.op("mul", x, self.tensor(np.array(alpha), x))
        return self.op("where", self.op("lt", x, self.tensor(np.array(0.0), x)), neg, x)

    def op_HardSigmoid(self, node, ins, a):
        x = ins[0]
        al, be = float(a.get("alpha", 0.2)), float(a.get("beta", 0.5))
        y = self.op("add", self.op("mul", x, self.tensor(np.array(al), x)), self.tensor(np.array(be), x))
        return self.op("clamp", y, min=0.0, max=1.0)

    def op_Gelu(self, node, ins, a):
        return self.op("gelu", ins[0], approximate=a.get("approximate", b"none").decode()
                       if isinstance(a.get("approximate"), bytes) else a.get("approximate", "none"))

    def op_Softplus(self, node, ins, a):
        x = ins[0]   # log(1 + exp(x)) = max(x, 0) + log(1 + exp(-|x|)), no overflow
        zero = self.tensor(np.array(0.0), x)
        m = self.op("maximum", x, zero)
        t = self.op("exp", self.op("neg", self.op("abs", x)))
        return self.op("add", m, self.op("log", self.op("add", t, self.tensor(np.array(1.0), x))))

    def op_Identity(self, node, ins, a):
        return ins[0]

    def op_Dropout(self, node, ins, a):
        return ins[0]

    def op_Cast(self, node, ins, a):
        to = _NP_TO_TORCH[np.dtype(self.onnx.helper.tensor_dtype_to_np_dtype(a["to"]))]
        x = ins[0]
        if not isinstance(x, Value):
            return np.asarray(x).astype(self.onnx.helper.tensor_dtype_to_np_dtype(a["to"]))
        return x if x.type.dtype == to else self.op("cast", x, dtype=to)

    # -------------------------------------------------------------- linear algebra

    def op_MatMul(self, node, ins, a):
        x, y = self.pair(ins[0], ins[1])
        xs, ys = list(x.type.shape), list(y.type.shape)
        if len(xs) == 1:
            x = self.op("reshape", x, shape=[1] + xs)
        if len(ys) == 1:
            y = self.op("reshape", y, shape=ys + [1])
        out = self.op("matmul", x, y)
        s = list(out.type.shape)
        if len(ys) == 1:
            s = s[:-1]
        if len(xs) == 1:
            s = s[:-2] + s[-1:] if len(ys) != 1 else s[:-1]
        return out if s == list(out.type.shape) else self.op("reshape", out, shape=s)

    def op_Gemm(self, node, ins, a):
        A, B = ins[0], ins[1]
        C = ins[2] if len(ins) > 2 else None
        alpha, beta = float(a.get("alpha", 1.0)), float(a.get("beta", 1.0))
        like = A if isinstance(A, Value) else B
        A, B = self.tensor(A, like), self.tensor(B, like)
        if a.get("transA", 0):
            A = self.op("permute", A, dims=[1, 0])
        if not a.get("transB", 0):
            B = self.op("permute", B, dims=[1, 0])        # linear takes weight [out, in]
        bias = None
        if C is not None and beta != 0.0:
            c = np.asarray(C) if not isinstance(C, Value) else None
            if c is not None and c.ndim == 1 and alpha == 1.0:
                bias = self.tensor(c * beta if beta != 1.0 else c, like)
            else:
                bias = None
        y = self.op("linear", A, B, bias)
        if alpha != 1.0:
            y = self.op("mul", y, self.tensor(np.array(alpha), y))
        if C is not None and beta != 0.0 and bias is None:
            cc = self.tensor(C, y)
            if beta != 1.0:
                cc = self.op("mul", cc, self.tensor(np.array(beta), y))
            y = self.op("add", y, cc)
        return y

    # -------------------------------------------------------------- normalization, softmax

    def op_Softmax(self, node, ins, a):
        x = ins[0]
        axis = a.get("axis", -1 if self.opset >= 13 else 1)
        if self.opset < 13 and axis % x.type.rank != x.type.rank - 1:
            raise self.err(node, "opset < 13 Softmax over a flattened tail is not supported")
        return self.op("softmax", x, dim=axis)

    def op_LogSoftmax(self, node, ins, a):
        x = ins[0]
        axis = a.get("axis", -1 if self.opset >= 13 else 1)
        if self.opset < 13 and axis % x.type.rank != x.type.rank - 1:
            # before opset 13 the normalization runs over the flattened tail [axis:], not one axis
            raise self.err(node, "opset < 13 LogSoftmax over a flattened tail is not supported")
        return self.op("log_softmax", x, dim=axis)

    def op_LayerNormalization(self, node, ins, a):
        x = ins[0]
        axis = a.get("axis", -1) % x.type.rank
        ns = list(x.type.shape[axis:])
        w = self.tensor(ins[1], x) if len(ins) > 1 and ins[1] is not None else None
        bias = self.tensor(ins[2], x) if len(ins) > 2 and ins[2] is not None else None
        return self.op("layer_norm", x, w, bias, normalized_shape=ns, eps=float(a.get("epsilon", 1e-5)))

    def op_BatchNormalization(self, node, ins, a):
        if a.get("training_mode", 0):
            raise self.err(node, "training_mode=1 is not supported")
        x = ins[0]
        w, b_, m, v = (self.tensor(t, x) for t in ins[1:5])
        return self.op("batch_norm", x, w, b_, m, v, eps=float(a.get("epsilon", 1e-5)))

    # -------------------------------------------------------------- convolution and pooling

    def _pads2d(self, node, a, k):
        if a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET", b"VALID", "VALID"):
            raise self.err(node, f"auto_pad={a['auto_pad']!r} is not supported, export with explicit pads")
        p = list(a.get("pads", [0] * (2 * k)))
        if p[:k] != p[k:]:
            raise self.err(node, f"asymmetric pads {p} are not supported")
        return p[:k]

    def op_Conv(self, node, ins, a):
        x, w = ins[0], self.tensor(ins[1], ins[0])
        if x.type.rank != 4:
            raise self.err(node, f"only 2D convolution is translated, got rank {x.type.rank}")
        bias = self.tensor(ins[2], x) if len(ins) > 2 and ins[2] is not None else None
        return self.op("conv2d", x, w, bias, stride=list(a.get("strides", [1, 1])), padding=self._pads2d(node, a, 2),
                       dilation=list(a.get("dilations", [1, 1])), groups=int(a.get("group", 1)))

    def op_MaxPool(self, node, ins, a):
        x = ins[0]
        if x.type.rank != 4 or len(node.output) > 1 and node.output[1]:
            raise self.err(node, "only 2D MaxPool without indices is translated")
        k = list(a["kernel_shape"])
        return self.op("max_pool2d", x, kernel_size=k, stride=list(a.get("strides", k)),
                       padding=self._pads2d(node, a, 2), dilation=list(a.get("dilations", [1, 1])),
                       ceil_mode=bool(a.get("ceil_mode", 0)))

    def op_AveragePool(self, node, ins, a):
        x = ins[0]
        if x.type.rank != 4:
            raise self.err(node, "only 2D AveragePool is translated")
        k = list(a["kernel_shape"])
        return self.op("avg_pool2d", x, kernel_size=k, stride=list(a.get("strides", k)),
                       padding=self._pads2d(node, a, 2), ceil_mode=bool(a.get("ceil_mode", 0)),
                       count_include_pad=bool(a.get("count_include_pad", 0)), divisor_override=None)

    def op_GlobalAveragePool(self, node, ins, a):
        x = ins[0]
        return self.op("mean", x, dims=list(range(2, x.type.rank)), keepdim=True)

    def op_GlobalMaxPool(self, node, ins, a):
        x = ins[0]
        return self.op("amax", x, dims=list(range(2, x.type.rank)), keepdim=True)

    # -------------------------------------------------------------- reductions

    def _axes(self, node, ins, a, x):
        if len(ins) > 1 and ins[1] is not None:
            return [int(v) for v in self.ints(ins[1], node)]
        return list(a["axes"]) if "axes" in a else []

    def _reduce(self, node, ins, a, op):
        x = ins[0]
        axes = self._axes(node, ins, a, x)
        if not axes and a.get("noop_with_empty_axes", 0):
            return x
        axes = axes or list(range(x.type.rank))
        return self.op(op, x, dims=[d % x.type.rank for d in axes], keepdim=bool(a.get("keepdims", 1)))

    def op_ReduceMean(self, node, ins, a):
        return self._reduce(node, ins, a, "mean")

    def op_ReduceSum(self, node, ins, a):
        return self._reduce(node, ins, a, "sum")

    def op_ReduceMax(self, node, ins, a):
        return self._reduce(node, ins, a, "amax")

    def op_ReduceMin(self, node, ins, a):
        return self._reduce(node, ins, a, "amin")

    # -------------------------------------------------------------- shape ops

    def op_Reshape(self, node, ins, a):
        x = ins[0]
        target = self.ints(ins[1], node)
        src = self.shape_of(x)
        out = []
        for k, d in enumerate(target):
            if d == 0 and not a.get("allowzero", 0):
                d = src[k]
            out.append(d)
        if -1 in out:
            known = 1
            for d in out:
                if d != -1:
                    known = known * d
            total = 1
            for d in src:
                total = total * d
            out[out.index(-1)] = _dim(sympy.simplify(total / known) if not isinstance(total * known, int)
                                      else total // known)
        if not isinstance(x, Value):
            return np.asarray(x).reshape([int(d) for d in out])
        return self.op("reshape", x, shape=out)

    def op_Flatten(self, node, ins, a):
        x = ins[0]
        s = self.shape_of(x)
        axis = a.get("axis", 1) % (len(s) + 1) if s else 0
        lead, tail = 1, 1
        for d in s[:axis]:
            lead = lead * d
        for d in s[axis:]:
            tail = tail * d
        return self.op("reshape", x, shape=[lead, tail])

    def _squeeze_axes(self, node, ins, a):
        if len(ins) > 1 and ins[1] is not None:
            return [int(v) for v in self.ints(ins[1], node)]
        return list(a.get("axes", []))

    def op_Squeeze(self, node, ins, a):
        x = ins[0]
        s = self.shape_of(x)
        axes = [d % len(s) for d in self._squeeze_axes(node, ins, a)] or [k for k, d in enumerate(s) if d == 1]
        out = [d for k, d in enumerate(s) if k not in axes]
        if not isinstance(x, Value):
            return np.asarray(x).reshape(out)
        return self.op("reshape", x, shape=out)

    def op_Unsqueeze(self, node, ins, a):
        x = ins[0]
        s = self.shape_of(x)
        axes = sorted(d % (len(s) + len(self._squeeze_axes(node, ins, a)))
                      for d in self._squeeze_axes(node, ins, a))
        out = list(s)
        for d in axes:
            out.insert(d, 1)
        if not isinstance(x, Value):
            return np.asarray(x).reshape(out)
        return self.op("reshape", x, shape=out)

    def op_Transpose(self, node, ins, a):
        x = ins[0]
        perm = list(a.get("perm", list(range(x.type.rank))[::-1]))
        return self.op("permute", x, dims=perm)

    def op_Concat(self, node, ins, a):
        if all(not isinstance(v, Value) for v in ins):
            return np.concatenate([np.asarray(v).reshape(-1) if np.asarray(v).ndim == 0 else np.asarray(v)
                                   for v in ins], axis=a["axis"])
        like = next(v for v in ins if isinstance(v, Value))
        return self.op("cat", *[self.tensor(v, like) for v in ins], dim=a["axis"])

    def op_Gather(self, node, ins, a):
        x, idx = ins
        axis = a.get("axis", 0)
        if not isinstance(x, Value):
            return np.take(np.asarray(x), np.asarray(idx).astype(np.int64), axis=axis)
        if isinstance(idx, Value):
            flat = self.op("reshape", idx, shape=[_numel(idx.type.shape)])
            y = self.op("index_select", x, flat, dim=axis)   # non negative run time indices
            s = list(x.type.shape)
            return self.op("reshape", y, shape=s[:axis % len(s)] + list(idx.type.shape) + s[axis % len(s) + 1:])
        i = np.asarray(idx)
        n = x.type.shape[axis % x.type.rank]
        if i.ndim == 0:
            return self.op("select", x, dim=axis, index=int(i) % n if isinstance(n, int) else int(i))
        y = self.op("index_select", x, self.tensor(i.reshape(-1).astype(np.int64)), dim=axis)
        s = list(x.type.shape)
        ax = axis % len(s)
        return self.op("reshape", y, shape=s[:ax] + list(i.shape) + s[ax + 1:])

    def op_Slice(self, node, ins, a):
        x = ins[0]
        starts, ends = self.ints(ins[1], node), self.ints(ins[2], node)
        axes = self.ints(ins[3], node) if len(ins) > 3 and ins[3] is not None else list(range(len(starts)))
        steps = self.ints(ins[4], node) if len(ins) > 4 and ins[4] is not None else [1] * len(starts)
        if not isinstance(x, Value):
            arr = np.asarray(x)
            sl = [slice(None)] * arr.ndim
            for s0, e0, ax, st in zip(starts, ends, axes, steps):
                sl[ax] = slice(int(s0), int(e0), int(st))
            return arr[tuple(sl)]
        for s0, e0, ax, st in zip(starts, ends, axes, steps):
            ax = ax % x.type.rank
            n = x.type.shape[ax]
            if st != 1:
                raise self.err(node, "Slice with a step other than 1 is not supported")
            s0 = max(s0 + n, 0) if isinstance(n, int) and s0 < 0 else s0
            e0 = None if (isinstance(n, int) and e0 >= n) or e0 >= 2 ** 62 else (
                e0 + n if isinstance(n, int) and e0 < 0 else e0)
            x = self.op("slice", x, dim=ax, start=s0, end=e0, step=1)
        return x

    def op_Split(self, node, ins, a):
        x = ins[0]
        axis = a.get("axis", 0) % x.type.rank
        n = len(node.output)
        if len(ins) > 1 and ins[1] is not None:
            sizes = [int(v) for v in self.ints(ins[1], node)]
        elif "split" in a:
            sizes = list(a["split"])
        else:
            total = x.type.shape[axis]
            sizes = [total // n] * n
        outs, start = [], 0
        for s in sizes:
            outs.append(self.op("slice", x, dim=axis, start=start, end=start + s, step=1))
            start += s
        return outs

    def op_Expand(self, node, ins, a):
        x = ins[0]
        target = self.ints(ins[1], node)
        s = self.shape_of(x)
        r = max(len(s), len(target))
        s = [1] * (r - len(s)) + s
        target = [1] * (r - len(target)) + target
        out = [t if d == 1 else d for d, t in zip(s, target)]
        if len(self.shape_of(x)) < r:
            x = self.op("reshape", x, shape=s)
        return self.op("expand", x, shape=out)


def _sym_name(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s) or "d"


def _ident(s: str) -> str:
    out = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in s)
    return out if out and not out[0].isdigit() else "v_" + out


def _dim(v):
    if isinstance(v, (int, np.integer)):
        return int(v)
    if is_a(v, "Basic"):
        v = sympy.simplify(v)
        return int(v) if v.is_Integer else v
    if isinstance(v, str):
        return sympy.Symbol(v, integer=True, positive=True)
    return v


def _vec(dims) -> np.ndarray:
    if all(isinstance(d, (int, np.integer)) for d in dims):
        return np.array([int(d) for d in dims], dtype=np.int64)
    out = np.empty(len(dims), dtype=object)
    for k, d in enumerate(dims):
        out[k] = d
    return out


def _numel(shape):
    n = 1
    for d in shape:
        n = n * d
    return n


for _k in UNARY:
    setattr(_Importer, "op_" + _k, _Importer._unary)
for _k in BINARY:
    setattr(_Importer, "op_" + _k, _Importer._binary)
for _k in COMPARE:
    setattr(_Importer, "op_" + _k, _Importer._compare)

SUPPORTED = sorted(n[3:] for n in dir(_Importer) if n.startswith("op_"))


def import_onnx(model: Union[str, bytes, Any], name: Optional[str] = None) -> Program:
    """Translate an ONNX model (a path, serialized bytes or a ModelProto) into a Truestar IR program.
    Graph inputs become program inputs (symbolic where the model names a dim), initializers become
    params, graph outputs the program's outputs, in order."""
    import onnx

    if isinstance(model, (str, bytes)) and not isinstance(model, bytes):
        model = onnx.load(model)
    elif isinstance(model, bytes):
        model = onnx.load_from_string(model)
    return _Importer(model, name).run()


def supported_onnx_ops() -> List[str]:
    return list(SUPPORTED)
