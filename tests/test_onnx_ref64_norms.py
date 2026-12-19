"""The float64 ONNX evaluator rules (truestar.conform.onnx_ref64) for the normalizations and for the
opset 29 attributes onnx 1.24 passes to every call.

onnx 1.24's own LayerNormalization casts its input to float32 (stash_type 1, the default), which
turned the "file in float64" check of a LayerNorm file from about 1e-13 into about 1e-3, and its
opset 29 schemas pass CausalConvWithState ``dilation`` and LinearAttention ``v_num_heads`` to every
call, which the 0.7.0 rules did not take, so every linear attention and causal conv file fell to
runtime_only (TS1786).
"""

import numpy as np
import pytest
import torch

from truestar.conform import onnx_ref64 as R

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper  # noqa: E402


def _model(op, inputs, outputs, **attrs):
    node = helper.make_node(op, inputs, outputs, **attrs)
    vi = [helper.make_tensor_value_info(n, TensorProto.DOUBLE, None) for n in inputs]
    vo = [helper.make_tensor_value_info(n, TensorProto.DOUBLE, None) for n in outputs]
    return helper.make_model(helper.make_graph([node], "g", vi, vo))


@pytest.mark.parametrize("axis", [-1, -2, 1])
def test_layer_norm64_equals_torch_float64(axis):
    g = np.random.default_rng(0)
    x = g.standard_normal((2, 3, 5)) * 3e4 + 1e4        # large offset: float32 would lose digits
    shape = x.shape[axis % x.ndim:]
    scale, bias = g.standard_normal(shape), g.standard_normal(shape)
    y, mean, inv = R._layer_norm64(x, scale, bias, axis, 1e-5)
    want = torch.nn.functional.layer_norm(torch.from_numpy(x), shape, torch.from_numpy(scale),
                                          torch.from_numpy(bias), 1e-5).numpy()
    assert y.dtype == np.float64 and np.max(np.abs(y - want)) < 1e-12
    assert mean.shape == x.shape[:axis % x.ndim] + (1,) * len(shape) and inv.shape == mean.shape


def test_rms_norm64_equals_its_definition_in_float64():
    g = np.random.default_rng(1)
    x = g.standard_normal((4, 6)) * 3e4
    scale = g.standard_normal(6)
    want = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * scale
    assert np.max(np.abs(R._rms_norm64(x, scale, -1, 1e-5) - want)) == 0.0


def test_new_ops_hands_the_evaluator_a_float64_layer_norm():
    m = _model("LayerNormalization", ["X", "S", "B"], ["Y"], axis=-1)
    assert [c.__name__ for c in R.new_ops(m)] == ["LayerNormalization"]
    from onnx.reference import ReferenceEvaluator
    g = np.random.default_rng(2)
    x = g.standard_normal((3, 8)) * 3e4 + 1e4
    s, b = g.standard_normal(8), g.standard_normal(8)
    (y,) = ReferenceEvaluator(m, new_ops=R.new_ops(m)).run(None, {"X": x, "S": s, "B": b})
    want = R._layer_norm64(x, s, b, -1, 1e-5)[0]
    assert y.dtype == np.float64 and np.array_equal(y, want)


def test_a_model_without_these_ops_gets_no_rules():
    assert R.new_ops(_model("Relu", ["X"], ["Y"])) == []


def test_opset29_defaults_are_taken_and_other_values_refused():
    ops = {c.__name__: c for c in R.new_ops(_model("CausalConvWithState", ["X", "W"], ["Y", "S"]))}
    conv = ops["CausalConvWithState"]
    x = np.arange(12, dtype=np.float64).reshape(1, 2, 6)
    w = np.ones((2, 1, 3))
    y, _ = conv._run(None, x, w, activation="none", dilation=1)
    assert np.array_equal(y, R._causal_conv64(x, w, None, None, "none")[0])
    with pytest.raises(NotImplementedError, match="TS1786"):
        conv._run(None, x, w, activation="none", dilation=2)
    att = {c.__name__: c for c in R.new_ops(_model("LinearAttention", ["Q", "K", "V"], ["O", "S"]))}["LinearAttention"]
    with pytest.raises(NotImplementedError, match="TS1786"):
        att._run(None, x, x, x, kv_num_heads=1, q_num_heads=1, scale=0.0, update_rule="linear", v_num_heads=2)
