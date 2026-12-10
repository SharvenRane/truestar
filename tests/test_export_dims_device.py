"""Device verification at every checked size (docs/EXPORT.md, Device verification).

Before 2026-12-09 an artifact stored one probe, the example, so ``verify_device`` checked a device at
one shape: a device that computed a symbolic dim right at the example's size and wrong at another
passed. Now the export stores one probe per size it checked (the example, the second batch, each
named dim at its second size) and the device runs all of them. Every test here fails on the tree
before that change (one probe, one check per kind).
"""

import torch
from torch import nn

import pytest

from truestar.export import export, load
from truestar.export import runner as R
from truestar.export.probe import PROBE_MAX_BYTES, DeviceVerificationError
from truestar.ir import serialize as S


class Seq(nn.Module):
    """x [B, T, 4] -> [B, T, 3]: a length T beyond the batch."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)

    def forward(self, x):
        return torch.tanh(self.lin(x)) * 2.0


def _seq_artifact(tmp_path):
    torch.manual_seed(0)
    m = Seq().eval()
    path = str(tmp_path / "s.tstar")
    res = export(m, torch.randn(3, 6, 4), path, dynamic_dims={"x": {1: "T"}})
    return m, path, res


def test_every_symbolic_dim_is_stored_at_its_second_size(tmp_path):
    _, path, res = _seq_artifact(tmp_path)
    art = S.load(path)
    names = [p["name"] for p in art.probes]
    assert names == ["example", "second_batch", "second_T"]
    shapes = [tuple(p["inputs"][0].shape) for p in art.probes]
    assert shapes[0] == (3, 6, 4) and shapes[1][0] != 3 and shapes[2][1] != 6 and shapes[2][0] == 3
    recs = res.evidence["device_probe"]["probes"]
    assert [r["name"] for r in recs] == names and all(r["stored"] for r in recs)


def test_device_runs_every_probe(tmp_path):
    _, path, _ = _seq_artifact(tmp_path)
    rep = load(path, verify_device=True).device_report
    assert rep.passed and rep.probe == "example, second_batch, second_T"
    assert len(rep.checks) == 3 and any(c["name"].startswith("[second_T [[3,") for c in rep.checks)


def test_a_device_wrong_only_at_another_length_is_caught(tmp_path, monkeypatch):
    """An executor right at the example's T and off by 1e-5 at any other T: one probe passed it."""
    _, path, _ = _seq_artifact(tmp_path)

    def wrong_off_example(prog, ins):
        outs = R._reference(prog, ins)
        return outs if ins[0].shape[1] == 6 else [o * (1 + 1e-5) for o in outs]

    monkeypatch.setitem(R.EXECUTORS, "lenbug", wrong_off_example)
    with pytest.raises(DeviceVerificationError) as ei:
        load(path, executor="lenbug", verify_device=True, device_tolerance=1e-6)
    text = str(ei.value)
    assert "[second_T [[3, 9, 4]]] lenbug outputs against the stored outputs: FAIL" in text
    assert "\n  lenbug outputs against the stored outputs: PASS" in text      # the example alone passes


def test_a_planted_error_in_the_second_size_probe_fails(tmp_path):
    _, path, _ = _seq_artifact(tmp_path)
    art = S.load(path)
    probes = [dict(p) for p in art.probes]
    probes[2]["outputs"] = [o * (1 + 1e-8) for o in probes[2]["outputs"]]
    bad = str(tmp_path / "bad.tstar")
    S.write_bytes(S.dumps(art.program, art.metadata, probes), bad)
    with pytest.raises(DeviceVerificationError, match=r"\[second_T .*stored outputs against the float64 interpreter here: FAIL"):
        load(bad, verify_device=True)


def test_compiled_executor_checks_every_size(tmp_path):
    pytest.importorskip("numba")
    _, path, _ = _seq_artifact(tmp_path)
    rep = load(path, executor="cpu", verify_device=True).device_report
    firsts = [c for c in rep.checks if "first call checked against float64" in c["name"]]
    assert rep.passed and len(firsts) == 3


def test_a_sliced_second_batch_keeps_a_batch_unlike_the_example(tmp_path):
    torch.manual_seed(0)
    m = nn.Linear(16384, 4).eval()      # 7 rows of the second batch are 458 KiB: over the budget too
    res = export(m, torch.randn(64, 16384), str(tmp_path / "big.tstar"))
    recs = res.evidence["device_probe"]["probes"]
    assert recs[0]["rows"] == 2 and recs[1]["name"] == "second_batch" and recs[1]["rows"] == 3
    assert all(r["bytes"] <= PROBE_MAX_BYTES for r in recs)
    assert load(str(tmp_path / "big.tstar"), verify_device=True).device_report.passed


def test_native_symbols_get_their_own_probe(tmp_path):
    import truestar
    from truestar import Tensor

    net = truestar.nn.Sequential(truestar.nn.Linear(8, 16), truestar.nn.GELU(), truestar.nn.Linear(16, 3))

    @truestar.native
    def predict(p: net.spec, x: Tensor["B", "T", 8]) -> Tensor["B", "T", 3]:
        return net(p, x)

    path = str(tmp_path / "n.tstar")
    export(predict, (net.init(seed=0), torch.randn(4, 5, 8)), path, weights=["p"])
    art = S.load(path)
    assert [p["name"] for p in art.probes] == ["example", "second_B", "second_T"]
    assert load(path, verify_device=True).device_report.passed
