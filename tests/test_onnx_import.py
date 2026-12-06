"""ONNX import into Truestar IR (2026-11-25): models exported by torch.onnx are imported, run on the
float64 reference and compiled in float32, and compared with the same PyTorch model in float64 and
with onnxruntime."""

import io
import math

import numpy as np
import pytest
import torch
import torch.nn as tnn

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from truestar import ir  # noqa: E402
from truestar.interop.onnx_import import OnnxImportError, import_onnx  # noqa: E402

F64 = torch.float64


class MLP(tnn.Module):
    def __init__(self):
        super().__init__()
        self.a = tnn.Linear(12, 32)
        self.n = tnn.LayerNorm(32)
        self.b = tnn.Linear(32, 5)

    def forward(self, x):
        return torch.log_softmax(self.b(torch.nn.functional.gelu(self.n(self.a(x)))), -1)


class CNN(tnn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = tnn.Conv2d(3, 8, 3, padding=1)
        self.bn = tnn.BatchNorm2d(8)
        self.c2 = tnn.Conv2d(8, 8, 3, stride=2, dilation=1, groups=2)
        self.fc = tnn.Linear(8, 4)

    def forward(self, x):
        h = torch.relu(self.bn(self.c1(x)))
        h = torch.nn.functional.max_pool2d(h, 2)
        h = torch.clamp(self.c2(h), -1.0, 2.0)
        h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
        return torch.softmax(self.fc(h), dim=-1)


class Attn(tnn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = tnn.Linear(16, 48)
        self.o = tnn.Linear(16, 16)

    def forward(self, x):                          # x [B, T, 16], 2 heads
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(16, dim=-1)
        q = q.reshape(B, T, 2, 8).transpose(1, 2)
        k = k.reshape(B, T, 2, 8).transpose(1, 2)
        v = v.reshape(B, T, 2, 8).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / 8 ** 0.5, dim=-1)
        y = (a @ v).transpose(1, 2).reshape(B, T, 16)
        return self.o(y) + x


def _export(model, x, dynamic=None):
    buf = io.BytesIO()
    kw = dict(input_names=["x"], output_names=["y"], opset_version=17)
    if dynamic:
        kw["dynamic_axes"] = {"x": dynamic, "y": {0: dynamic[0]}}
    try:
        torch.onnx.export(model, (x,), buf, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, (x,), buf, **kw)
    return buf.getvalue()


_LayerNormF64 = None    # the truth's own ops (_layer_norm_f64_op), built once onnx is imported


def _layer_norm_f64_op():
    """Erf and LayerNormalization for the float64 truth. LayerNormalization: mean and variance in the input's dtype (float64). onnx 1.22's
    reference evaluator honours stash_type (default 1, float32 statistics) and refuses stash_type 11, so the
    truth brings its own op; onnx 1.17 computed in the input dtype anyway."""
    from onnx.reference.op_run import OpRun

    class LayerNormalization(OpRun):
        def _run(self, X, Scale, B=None, axis=-1, epsilon=1e-5, stash_type=1):  # noqa: N803  (ONNX names)
            ax = axis if axis >= 0 else X.ndim + axis
            dims = tuple(range(ax, X.ndim))
            mean = X.mean(axis=dims, keepdims=True)
            d = X - mean
            var = (d * d).mean(axis=dims, keepdims=True)
            inv = 1.0 / np.sqrt(var + epsilon)
            y = d * inv * Scale
            if B is not None:
                y = y + B
            return (y.astype(X.dtype), mean.astype(X.dtype), inv.astype(X.dtype))

    class Erf(OpRun):
        # onnx 1.22's reference Erf is an approximation (2.2e-8 off math.erf in float64); the truth is exact
        def _run(self, x):  # noqa: D102
            return (np.vectorize(math.erf, otypes=[x.dtype])(x),)

    return [LayerNormalization, Erf]


def _onnx_f64(data, x):
    """The model's own float64 truth: every float tensor (weights, constants, the input) widened to
    float64, evaluated by ONNX's reference evaluator. Its constants keep their float32 values (the
    exporter writes LayerNorm's eps and GELU's 1/sqrt 2 as float32), as the import does."""
    from onnx import TensorProto, numpy_helper
    from onnx.reference import ReferenceEvaluator
    global _LayerNormF64
    _LayerNormF64 = _layer_norm_f64_op()

    mo = onnx.load_from_string(data)
    g = mo.graph
    for i, init in enumerate(list(g.initializer)):
        a = numpy_helper.to_array(init)
        if a.dtype == np.float32:
            g.initializer[i].CopyFrom(numpy_helper.from_array(a.astype(np.float64), init.name))
    for n in g.node:
        for at in n.attribute:
            if at.name == "value" and at.t.data_type == TensorProto.FLOAT:
                at.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(at.t).astype(np.float64), at.t.name))
            if at.name == "to" and at.i == TensorProto.FLOAT:
                at.i = TensorProto.DOUBLE
    for vi in list(g.input) + list(g.output):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.DOUBLE
    (y,) = ReferenceEvaluator(mo, new_ops=_LayerNormF64).run(None, {"x": x.double().numpy()})
    return torch.from_numpy(y)


def _bn_stats(m):
    for mod in m.modules():
        if isinstance(mod, tnn.BatchNorm2d):
            g = torch.Generator().manual_seed(9)
            mod.running_mean.copy_(torch.randn(mod.num_features, generator=g) * 0.1)
            mod.running_var.copy_(torch.rand(mod.num_features, generator=g) + 0.5)


CASES = {
    "mlp": (MLP, (6, 12), None),
    "cnn": (CNN, (2, 3, 16, 16), None),
    "attn_dynamic_batch": (Attn, (3, 7, 16), {0: "B"}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_import_matches_torch_float64_and_onnxruntime(case):
    cls, shape, dyn = CASES[case]
    torch.manual_seed(0)
    m = cls().eval()
    with torch.no_grad():
        _bn_stats(m)
    x = torch.randn(*shape)
    data = _export(m, x, dyn)
    prog = import_onnx(data)
    assert isinstance(prog, ir.Program)
    for xx in ([x] if dyn is None else [x, torch.randn(5, *shape[1:])]):
        with torch.no_grad():
            want = m.double()(xx.double())
            m.float()
        (got,) = ir.run(prog, xx)                   # float64 reference from the float32 weights
        truth = _onnx_f64(data, xx)
        assert float((got.double() - truth).abs().max()) <= 1e-12 * max(1.0, float(truth.abs().max())), case
        # the exported model itself differs from the PyTorch one by its float32 constants only
        assert float((got.double() - want).abs().max()) <= 1e-7, case
        (o,) = ort.InferenceSession(data, providers=["CPUExecutionProvider"]).run(None, {"x": xx.numpy()})
        ort_err = float((torch.from_numpy(o).double() - want).abs().max())
        assert ort_err < 1e-5
    if dyn is not None:
        assert "B" in str(prog.inputs[0].type)


HAVE_NUMBA = __import__("importlib").util.find_spec("numba") is not None


@pytest.mark.skipif(not HAVE_NUMBA, reason="needs numba (the compiled CPU executor computes in real float32)")
@pytest.mark.parametrize("case", list(CASES))
def test_compiled_float32_error_is_at_most_10x_onnxruntimes(case):
    from truestar.compiler import compile_program

    cls, shape, dyn = CASES[case]
    torch.manual_seed(0)
    m = cls().eval()
    with torch.no_grad():
        _bn_stats(m)
    x = torch.randn(*shape)
    data = _export(m, x, dyn)
    cp = compile_program(import_onnx(data), "cpu", "float32", verify="off")
    (got,) = cp([x])
    assert got.dtype == torch.float32
    with torch.no_grad():
        want = m.double()(x.double())
    (o,) = ort.InferenceSession(data, providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})
    ours = float((got.double() - want).abs().max())
    theirs = float((torch.from_numpy(o).double() - want).abs().max())
    assert ours < 1e-5 and ours <= 10 * max(theirs, 1e-7), (case, ours, theirs)


def test_unsupported_ops_listed_at_once():
    from onnx import TensorProto, helper

    g = helper.make_graph([helper.make_node("Relu", ["x"], ["h"]), helper.make_node("NonMaxSuppression", ["h"], ["y"]),
                           helper.make_node("TopK", ["h", "k"], ["v", "i"])], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
                          [helper.make_tensor("k", TensorProto.INT64, [1], [2])])
    with pytest.raises(OnnxImportError, match=r"TS1490.*NonMaxSuppression.*TopK"):
        import_onnx(helper.make_model(g))


def test_gemm_transposes_and_scales_against_numpy():
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    A, B, C = rng.standard_normal((5, 3)), rng.standard_normal((4, 5)), rng.standard_normal((4, 4))
    node = helper.make_node("Gemm", ["a", "b", "c"], ["y"], transA=1, transB=1, alpha=0.5, beta=2.0)
    g = helper.make_graph([node], "g", [helper.make_tensor_value_info("a", TensorProto.DOUBLE, [5, 3])],
                          [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [3, 4])],
                          [numpy_helper.from_array(B, "b"), numpy_helper.from_array(C[:3], "c")])
    (y,) = ir.run(import_onnx(helper.make_model(g)), torch.from_numpy(A))
    want = 0.5 * A.T @ B.T + 2.0 * C[:3]
    assert np.abs(y.numpy() - want).max() < 1e-14


@pytest.mark.parametrize("op", ["Softmax", "LogSoftmax"])
def test_opset_below_13_softmax_flattens_the_tail_so_only_the_last_axis_imports(op):
    """Before opset 13, Softmax and LogSoftmax normalize over the flattened tail [axis:], not over one
    axis. A tail of more than one axis is refused (TS1491); the last axis alone imports exactly."""
    from onnx import TensorProto, helper

    def model(axis, opset):
        kw = {} if axis is None else {"axis": axis}
        g = helper.make_graph([helper.make_node(op, ["x"], ["y"], **kw)], "g",
                              [helper.make_tensor_value_info("x", TensorProto.DOUBLE, [2, 3, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.DOUBLE, [2, 3, 4])])
        return helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])

    for axis in (None, 0, 1, -2):           # default axis 1 before opset 13: the tail (3, 4)
        with pytest.raises(OnnxImportError, match="TS1491"):
            import_onnx(model(axis, 11))
    x = np.random.default_rng(0).standard_normal((2, 3, 4))
    sm = np.exp(x - x.max(-1, keepdims=True))
    sm /= sm.sum(-1, keepdims=True)
    want = sm if op == "Softmax" else np.log(sm)
    for axis, opset in ((2, 11), (-1, 11), (None, 13), (-1, 17)):
        (y,) = ir.run(import_onnx(model(axis, opset)), torch.from_numpy(x))
        assert np.abs(y.numpy() - want).max() < 1e-14, (axis, opset)
