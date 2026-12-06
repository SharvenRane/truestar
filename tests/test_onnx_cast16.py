"""A float16 cast inside a float32 program, exported to ONNX. Truestar's float64 reference
rounds a cast to a 16 bit float (ir.reference ``cast``), so the float64 reading of the written file
must round its Cast to float16 too: otherwise every such program is falsely refused TS1418. The same
rule must still catch a float16 rounding the program does not have."""

import numpy as np
import pytest
import torch
from torch import nn

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from truestar.conform.artifact import OnnxArtifact  # noqa: E402
from truestar.export.deploy import DeployError, export_to, onnx_writer  # noqa: E402


def _x(nan):
    x = torch.randn(2, 6, 5, generator=torch.Generator().manual_seed(1)) * 4
    if nan:
        x[0, 0, 0] = float("nan"); x[0, 1, 1] = float("inf"); x[1, 2, 0] = float("-inf")
    return x


def _same_bits(r, m, ts=(1, 3, 11)):
    s = ort.InferenceSession(r.data, providers=["CPUExecutionProvider"])
    for t in ts:
        xt = torch.randn(3, t, 5, generator=torch.Generator().manual_seed(t)) * 4
        got = s.run(None, {s.get_inputs()[0].name: xt.numpy()})[0]
        want = m(xt).numpy()
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), t


class Half(nn.Module):
    def forward(self, x):
        sq = x[..., 0].unsqueeze(1).expand(-1, x.shape[1], -1).to(torch.float16)
        return torch.cat([sq * 1, x.to(torch.float16) * 1], -1)


@pytest.mark.parametrize("nan", [True, False])
def test_float16_cast_in_float32_program_is_verified(nan):
    m = Half()
    r = export_to(m, _x(nan), None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert r.status == "verified" and r.conversion["passed"] is True
    if not nan:
        assert r.conversion["error"] == 0.0     # both sides hold the same 16 bit values
    _same_bits(r, m)


class Band16(nn.Module):
    def __init__(self, upper, k):
        super().__init__()
        self.upper, self.k = upper, k

    def forward(self, x):
        sq = x[..., 0].unsqueeze(1).expand(-1, x.shape[1], -1).to(torch.float16)
        f = torch.triu if self.upper else torch.tril
        return torch.cat([f(sq, self.k), f(x.to(torch.float16), self.k)], -1)


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("k", [0, 1, 7, -7])
def test_float16_band_range_where_form_bitwise(upper, k):
    m = Band16(upper, k)
    r = export_to(m, _x(True), None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert r.status == "verified"
    ops = [nd.op_type for nd in onnx.load_from_string(r.data).graph.node]
    assert "Trilu" not in ops and "Where" in ops
    _same_bits(r, m)


def test_meaning64_rounds_a_float16_cast_only():
    from onnx import TensorProto, helper

    g = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16),
         helper.make_node("Cast", ["h"], ["y"], to=TensorProto.FLOAT),
         helper.make_node("Mul", ["x", "x"], ["z"])],
        "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [64]),
         helper.make_tensor_value_info("z", TensorProto.FLOAT, [64])])
    data = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]).SerializeToString()
    x = np.random.default_rng(0).standard_normal(64) * 1e3
    x[:3] = [65520.0, 1e-8, np.nan]          # rounds to inf, flushes to a float16 subnormal or 0, NaN
    y, z = OnnxArtifact("m.onnx", data).meaning64({"x": x}, ["y", "z"])
    assert y.tobytes() == x.astype(np.float16).astype(np.float64).tobytes()
    assert np.isinf(y[0]) and not np.array_equal(y[3:], x[3:])
    assert z.tobytes() == (x * x).tobytes()  # the float32 math stays float64 exact


class Lin(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(5, 7)

    def forward(self, x):
        return self.fc(x) * 3.0


def test_float16_rounding_the_program_lacks_is_refused_TS1418(monkeypatch):
    """A writer that slips a float16 round trip into a float32 program must be refused by the
    conversion check itself (TS1418), not only by the runtime's numbers."""
    from onnx import TensorProto, helper

    real = onnx_writer.write

    def lossy(low, opset=onnx_writer.OPSET, *, decompose=()):
        m = onnx.load_from_string(real(low, opset, decompose=decompose))
        out = m.graph.output[0].name
        for nd in m.graph.node:
            nd.output[:] = [o + "__pre" if o == out else o for o in nd.output]
        m.graph.node.extend([helper.make_node("Cast", [out + "__pre"], [out + "__h"], to=TensorProto.FLOAT16),
                             helper.make_node("Cast", [out + "__h"], [out], to=TensorProto.FLOAT)])
        return m.SerializeToString()

    x = torch.randn(4, 5, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(0)
    m = Lin()
    assert export_to(m, x, None, to="onnx").status == "verified"   # the honest file passes
    monkeypatch.setattr(onnx_writer, "write", lossy)
    with pytest.raises(DeployError) as e:
        export_to(m, x, None, to="onnx")
    assert e.value.code == "TS1418", str(e.value)[:400]
    assert e.value.report.conversion["passed"] is False
