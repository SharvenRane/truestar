"""ONNX lowering of triu / tril (docs/EXPORT.md, "Deploy targets"): the band of the two last dims,
with a symbolic sequence length T (a causal mask over T), diagonals 0, 1 and -1, as Trilu and as the
Range + Where form the writer uses for dtypes the runtime's Trilu kernel does not take. Kept values
are copies, so the file must match torch bit for bit."""

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from truestar.export.deploy import export_to, onnx_writer  # noqa: E402


class Band(nn.Module):
    def __init__(self, upper, k):
        super().__init__()
        self.upper, self.k = upper, k

    def forward(self, x):
        # square [B, T, T] (both band dims symbolic) and non square [B, T, 5]
        sq = x[..., 0].unsqueeze(1).expand(-1, x.shape[1], -1)
        f = torch.triu if self.upper else torch.tril
        return torch.cat([f(sq, self.k), f(x, self.k)], -1)   # copies only: exact bits


def _run(upper, k):
    x = torch.randn(2, 6, 5, generator=torch.Generator().manual_seed(1))
    m = Band(upper, k)
    r = export_to(m, x, None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert r.status == "verified" and all(c["passed"] for c in r.checks)
    s = ort.InferenceSession(r.data, providers=["CPUExecutionProvider"])
    for t in (1, 3, 11):
        xt = torch.randn(3, t, 5, generator=torch.Generator().manual_seed(t))
        got = s.run(None, {s.get_inputs()[0].name: xt.numpy()})[0]
        assert np.array_equal(got, m(xt).numpy()), (upper, k, t)
    return r


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("k", [0, 1, -1])
def test_band_symbolic_T_is_trilu(upper, k):
    import onnx
    r = _run(upper, k)
    ops = [nd.op_type for nd in onnx.load_from_string(r.data).graph.node]
    assert ops.count("Trilu") == 2


@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("k", [0, 1, -1])
def test_band_symbolic_T_range_where_form(upper, k, monkeypatch):
    import onnx
    monkeypatch.setattr(onnx_writer, "_TRILU_DTYPES", ())
    r = _run(upper, k)
    ops = [nd.op_type for nd in onnx.load_from_string(r.data).graph.node]
    assert "Trilu" not in ops and ops.count("Where") >= 2


@pytest.mark.parametrize("form", ["trilu", "range_where"])
@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("k", [0, 2, -3, 7, -7])
def test_band_far_diagonals_nan_inf_bitwise(form, upper, k, monkeypatch):
    """Diagonals inside and past the band, NaN and inf inputs, T from 1 to 17: every byte of the
    file's output (onnxruntime) equals torch's, NaN payloads included."""
    import onnx
    if form == "range_where":
        monkeypatch.setattr(onnx_writer, "_TRILU_DTYPES", ())
    x = torch.randn(2, 6, 5, generator=torch.Generator().manual_seed(1))
    m = Band(upper, k)
    r = export_to(m, x, None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    assert r.status == "verified" and all(c["passed"] for c in r.checks)
    ops = [nd.op_type for nd in onnx.load_from_string(r.data).graph.node]
    assert ("Trilu" in ops) == (form == "trilu")
    s = ort.InferenceSession(r.data, providers=["CPUExecutionProvider"])
    for t in (1, 2, 3, 6, 11, 17):
        xt = torch.randn(3, t, 5, generator=torch.Generator().manual_seed(t)) * 4
        xt[0, 0, 0] = float("nan")
        xt[1, t - 1, 4] = float("inf")
        xt[2, t // 2, 1] = float("-inf")
        got = s.run(None, {s.get_inputs()[0].name: xt.numpy()})[0]
        want = m(xt).numpy()
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (form, upper, k, t)


class SymBand(nn.Module):
    def forward(self, x):
        return torch.triu(x, x.shape[1] - 3)


def test_band_symbolic_diagonal_is_refused_by_name():
    """The IR takes an int diagonal only (ir/shapes.py), so a diagonal from the symbolic T is refused
    at import with nothing written, and the writer refuses one by name should it ever get one, rather
    than freeze k at the example's T."""
    from types import SimpleNamespace

    import sympy

    from truestar.export.deploy import DeployError
    from truestar.export.deploy.lower import LoweringError

    x = torch.randn(2, 6, 6, generator=torch.Generator().manual_seed(1))
    with pytest.raises(DeployError, match="diagonal must be an int"):
        export_to(SymBand(), x, None, to="onnx", dynamic_dims={"x": {1: ("T", 2, 64)}})
    n = SimpleNamespace(op="triu", attrs={"diagonal": sympy.Symbol("T") - 3}, inputs=[None],
                        output=SimpleNamespace(name="y"), source="")
    with pytest.raises(LoweringError, match="non int diagonal"):
        onnx_writer._band(None, n, None, None, None)
