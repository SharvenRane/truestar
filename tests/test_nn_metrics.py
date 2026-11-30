"""Metrics beyond accuracy (2026-11-25) against scikit-learn in float64, eager and compiled."""

import numpy as np
import pytest
import torch

import truestar
from truestar import Tensor, nn

skm = pytest.importorskip("sklearn.metrics")
F64 = torch.float64
N, C = 40, 5


@truestar.native
def topk3(z: Tensor[40, 5, "f64"], t: Tensor[40, "i64"]) -> Tensor["f64"]:
    return nn.top_k_accuracy(z, t, k=3)


@truestar.native
def prf_macro(z: Tensor[40, 5, "f64"], t: Tensor[40, "i64"]):
    return nn.precision_recall_f1(z, t)


@truestar.native
def prf_bin(z: Tensor[40, 2, "f64"], t: Tensor[40, "i64"]):
    return nn.precision_recall_f1(z, t, average="binary")


@truestar.native
def auc(s: Tensor[40, "f64"], t: Tensor[40, "i64"]) -> Tensor["f64"]:
    return nn.auroc(s, t)


def _data(seed):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(N, C, dtype=F64, generator=g)
    t = torch.randint(0, C, (N,), generator=g)
    t[:4] = 4      # every class present but some never predicted, depending on the draw
    return z, t


@pytest.mark.parametrize("seed", range(5))
def test_top_k_and_macro_prf_match_sklearn(seed):
    z, t = _data(seed)
    want = skm.top_k_accuracy_score(t.numpy(), z.numpy(), k=3, labels=list(range(C)))
    assert abs(float(topk3(z, t)) - want) < 1e-15
    assert abs(float(nn.top_k_accuracy(z, t, k=3)) - want) < 1e-15            # eager
    pred = z.argmax(-1).numpy()
    p, r, f, _ = skm.precision_recall_fscore_support(t.numpy(), pred, average="macro", labels=list(range(C)),
                                                     zero_division=0)
    for got in (prf_macro(z, t), nn.precision_recall_f1(z, t)):
        assert np.allclose([float(v) for v in got], [p, r, f], rtol=0, atol=1e-15), (got, (p, r, f))
    assert abs(float(nn.f1_score(z, t)) - f) < 1e-15


@pytest.mark.parametrize("seed", range(5))
def test_binary_prf_and_auroc_match_sklearn(seed):
    g = torch.Generator().manual_seed(100 + seed)
    t = torch.randint(0, 2, (N,), generator=g)
    s = torch.randn(N, dtype=F64, generator=g) + t.double()
    s = torch.round(s * 4) / 4                     # ties, which count one half
    z = torch.stack([-s, s], dim=-1)
    pred = (z.argmax(-1)).numpy()
    p, r, f, _ = skm.precision_recall_fscore_support(t.numpy(), pred, average="binary", zero_division=0)
    assert np.allclose([float(v) for v in prf_bin(z, t)], [p, r, f], rtol=0, atol=1e-15)
    want = skm.roc_auc_score(t.numpy(), s.numpy())
    assert abs(float(auc(s, t)) - want) < 1e-14
    assert abs(float(nn.auroc(s, t)) - want) < 1e-14
