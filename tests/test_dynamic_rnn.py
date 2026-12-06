"""Recurrent layers over a symbolic sequence length (shapes03, ir/import_rnn.py, ROADMAP section 8):
torch.nn.LSTM, GRU and RNN import as one IR loop per layer and direction, so one compile serves every
length, each result bitwise the static (unrolled) compile's and close to torch in float64. Before
shapes03 a Dim on the length failed in torch.export ("specialized it to be a constant")."""

import os
import tempfile

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("TRUESTAR_CACHE_DIR", tempfile.mkdtemp(prefix="truestar_kcache_"))

from truestar import ir  # noqa: E402
from truestar.compiler.dynamic import DynamicShapeError, compile_dynamic  # noqa: E402


def _has_gpu():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


DEVICES = ["cpu"] + (["cuda"] if _has_gpu() else [])
g = torch.Generator().manual_seed(0)


class Seq(nn.Module):
    """The layer's output sequence and last hidden state."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out, h = self.m(x)
        return out, (h[0] if isinstance(h, tuple) else h)


def _layers():
    torch.manual_seed(0)
    return {
        "lstm": nn.LSTM(8, 16, batch_first=True),
        "gru_2_layers_bidirectional": nn.GRU(8, 12, num_layers=2, bidirectional=True),
        "rnn_relu": nn.RNN(8, 16, nonlinearity="relu", batch_first=True),
        # shapes03b: an LSTM with a projection (h is [B, P], c [B, H]); before, the import refused it
        # at any length and a symbolic length kept the layer's own forward (export fixed the length)
        "lstm_proj_2_layers_bidirectional": nn.LSTM(8, 12, num_layers=2, bidirectional=True, proj_size=5),
        "lstm_proj_no_bias": nn.LSTM(8, 10, proj_size=4, bias=False, batch_first=True),
    }


def _input(m, t):
    return torch.randn(3, t, 8, generator=g) if m.batch_first else torch.randn(t, 3, 8, generator=g)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", sorted(_layers()))
def test_one_loop_for_every_length_bitwise_static(device, name):
    m = _layers()[name]
    model = Seq(m).eval()
    t_axis = 1 if m.batch_first else 0
    dp = compile_dynamic(model, (_input(m, 5),), axes=[{t_axis: "T"}], dims={"T": (2, 64)}, device=device)
    assert "loop" in [getattr(s, "kind", "") for _, s in dp.cp.plan.all_steps()]
    rows = dp.prove([(_input(m, t),) for t in (2, 3, 7, 16, 33, 64)])       # TS1426 on a differing element
    assert [r["differing"] for r in rows] == [0] * 6
    for t in (4, 29):
        x = _input(m, t)
        want = model.double()(x.double())
        model.float()
        got = dp([x.to(device)])
        for a, b in zip(got, want):
            assert a.shape == b.shape
            assert (a.double().cpu() - b).abs().max().item() < 1e-4
    assert dp.stats.compiles == 1
    with pytest.raises(DynamicShapeError, match="TS1420"):          # outside the declared range: no compile
        dp([_input(m, 65).to(device)])
    assert dp.stats.compiles == 1


def test_fixed_length_projection_matches_torch():
    """The unrolled import of an LSTM with proj_size (a fixed length) agrees with torch in float64."""
    m = nn.LSTM(6, 9, num_layers=2, proj_size=3, batch_first=True).double().eval()
    x = torch.randn(2, 5, 6, generator=g, dtype=torch.float64)
    got = ir.run(ir.import_module(Seq(m), (x,)), x)
    for a, b in zip(got, Seq(m)(x)):
        assert a.shape == b.shape and (a - b).abs().max().item() < 1e-12


def test_fixed_length_import_is_unchanged():
    """Without a symbolic length the layer keeps torch's forward and the unrolled import (no loop)."""
    m = _layers()["lstm"]
    prog = ir.import_module(Seq(m).eval(), (_input(m, 5),))
    assert "loop" not in [n.op for n in prog.nodes]
