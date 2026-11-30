"""kernel.verify.compare_chunked: the comparison of compare_numpy, a chunk at a time (docs/VERIFY_COST.md,
Out of commit on Windows: the region check of a serve step compared whole KV pools in float64)."""

import numpy as np
import pytest
import torch

from truestar.kernel import verify as KV


def both(out, ref, chunk, tol=1e-6):
    a = KV.compare_numpy("o", out.double().numpy(), ref.double().numpy(), tol)
    b = KV.compare_chunked("o", out, ref, tol, chunk=chunk)
    return a, b


@pytest.mark.parametrize("chunk", [1, 7, 64, 1000, 1 << 22])
def test_the_same_verdict_and_worst_element(chunk):
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(37, 11, generator=g, dtype=torch.float64)
    ref[5, :] = 0.0                                      # elements under the floor
    out = (ref + 1e-7 * torch.randn(37, 11, generator=g, dtype=torch.float64)).float()
    out[20, 3] += 0.01
    a, b = both(out, ref, chunk)
    assert b.at == a.at == "[20, 3]" and b.ok == a.ok and b.detail == a.detail
    assert b.error == pytest.approx(a.error, rel=1e-12)


@pytest.mark.parametrize("chunk", [3, 1 << 22])
def test_nan_and_infinities_as_compare_numpy(chunk):
    ref = torch.arange(30, dtype=torch.float64)
    cases = []
    o = ref.float().clone()
    o[7] = float("nan")
    cases.append(o)
    o = ref.float().clone()
    o[11] = float("inf")
    cases.append(o)
    r2 = ref.clone()
    r2[4], r2[9] = float("inf"), float("nan")
    o = r2.float().clone()
    for out, r in ((cases[0], ref), (cases[1], ref), (o, r2)):
        a, b = both(out, r, chunk)
        assert (a.ok, a.detail, a.error) == (b.ok, b.detail, b.error) or (
            a.ok == b.ok and a.detail == b.detail and b.error == pytest.approx(a.error, rel=1e-12))


def test_ties_take_the_first_element_and_empty_or_all_nan_pass():
    ref = torch.ones(10, dtype=torch.float64)
    out = ref.float().clone()
    out[2] = out[8] = 1.5
    a, b = both(out, ref, 4)
    assert a.at == b.at == "[2]"
    nan = torch.full((5,), float("nan"), dtype=torch.float64)
    a, b = both(nan.float(), nan, 2)
    assert a.ok and b.ok and b.error == 0.0
    a, b = both(torch.zeros(0), torch.zeros(0, dtype=torch.float64), 2)
    assert b.ok and a.ok


def test_a_shape_difference_is_refused():
    b = KV.compare_chunked("o", torch.zeros(3), torch.zeros(4, dtype=torch.float64), 1e-6)
    assert not b.ok and "shape" in b.detail


def test_large_region_outputs_take_the_chunked_comparison(monkeypatch):
    from truestar.compiler import runtime as R
    seen = []
    real = KV.compare_chunked
    monkeypatch.setattr(KV, "compare_chunked", lambda *a, **k: seen.append(1) or real(*a, **k))
    monkeypatch.setattr(KV, "CHUNK_ELEMENTS", 8)
    ref = torch.randn(100, dtype=torch.float64)
    c = R._compare("o", ref.float(), ref, 1e-6)
    assert seen and c.ok
    R._compare("o", ref[:10].float(), ref[:10], 1e-6)
    assert len(seen) == 1
    assert np.isfinite(c.error)
