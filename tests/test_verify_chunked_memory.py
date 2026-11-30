"""Large outputs in the first call's float64 check: compare and the lean test work a slice at a time
(G19: the 124M GPT ran out of a 15 GiB T4 in compare_torch and lean_test on its logits). The verdicts
are those of the whole tensor tests; the GPU working set is a few slices, not about ten float64
copies of the output."""

import math

import numpy as np
import pytest
import torch

from truestar import bias as B
from truestar.kernel import verify as KV


def _case(shape, seed, lean=0.0, nan_at=None, inf_at=None):
    g = torch.Generator().manual_seed(seed)
    ref = torch.randn(*shape, generator=g, dtype=torch.float64)
    noise = torch.randn(*shape, generator=g, dtype=torch.float64) * 1e-7 * ref.abs().clamp(min=1e-3)
    out = ref + noise + lean * ref.abs()
    if nan_at is not None:
        ref.view(-1)[nan_at] = float("nan")
        out.view(-1)[nan_at] = float("nan")
    if inf_at is not None:
        ref.view(-1)[inf_at] = float("inf")
        out.view(-1)[inf_at] = float("inf")
    return out.float(), ref


def _same(a: B.LeanResult, b: B.LeanResult):
    assert a.n == b.n and a.note == b.note and a.biased == b.biased
    assert len(a.leans) == len(b.leans)
    for x, y in zip(a.leans, b.leans):
        assert x.direction == y.direction and x.groups == y.groups and x.grouping == y.grouping
        assert y.mean == pytest.approx(x.mean, rel=1e-9, abs=1e-300)
        if math.isfinite(x.t):
            assert y.t == pytest.approx(x.t, rel=1e-9, abs=1e-12)
        else:
            assert y.t == x.t
        assert y.p == pytest.approx(x.p, rel=1e-6, abs=1e-300)


@pytest.mark.parametrize("shape", [(37, 11), (5, 7, 9), (64, 3, 2), (3, 50)])
@pytest.mark.parametrize("chunk", [1, 13, 200, 1 << 22])
@pytest.mark.parametrize("lean", [0.0, 3e-7])
def test_chunked_lean_test_gives_the_whole_tests_statistics(shape, chunk, lean):
    out, ref = _case(shape, 1, lean=lean, nan_at=4, inf_at=9)
    for grp in (None, [(0,), (len(shape) - 1,)], [()]):
        a = B.lean_test("o", out, ref, 1e-8, 1.0, grp, min_groups=4)
        b = B._lean_test_chunked("o", out, ref, 1e-8, 1.0, grp, 4, B.ALPHA, None, chunk=chunk)
        _same(a, b)


def test_chunked_lean_test_with_magnitudes_and_a_real_lean():
    out, ref = _case((40, 30), 2, lean=1e-5)
    mag = ref.abs() * 3.0
    a = B.lean_test("o", out, ref, 1e-8, 1.0, None, min_groups=4, mag=mag)
    b = B._lean_test_chunked("o", out, ref, 1e-8, 1.0, None, 4, B.ALPHA, mag, chunk=17)
    _same(a, b)
    assert a.biased and b.biased


def test_lean_test_takes_the_chunked_path_above_two_chunks(monkeypatch):
    seen = []
    real = B._lean_test_chunked
    monkeypatch.setattr(B, "_lean_test_chunked", lambda *a, **k: seen.append(1) or real(*a, **k))
    monkeypatch.setattr(B, "LEAN_CHUNK_ELEMENTS", 16)
    out, ref = _case((10, 10), 3)
    B.lean_test("o", out, ref, 1e-8)
    assert seen
    B.lean_test("o", out[:2, :10], ref[:2, :10], 1e-8)
    assert len(seen) == 1


@pytest.mark.parametrize("chunk", [1, 9, 1 << 22])
def test_chunked_compare_with_magnitudes_as_compare_numpy(chunk):
    out, ref = _case((23, 19), 4)
    out[3, 4] += 1e-3
    mag = (ref.abs() * 50.0).numpy()
    a = KV.compare_numpy("o", out.double().numpy(), ref.numpy(), 1e-6, mag=mag)
    b = KV.compare_chunked("o", out, ref, 1e-6, chunk=chunk, mag=mag)
    assert a.at == b.at and a.ok == b.ok and b.error == pytest.approx(a.error, rel=1e-12)


def test_nan_differences_are_counted_past_an_infinity_difference():
    ref = torch.arange(20, dtype=torch.float64)
    out = ref.float().clone()
    out[2] = float("inf")
    out[15] = float("nan")
    a = KV.compare_numpy("o", out.double().numpy(), ref.numpy(), 1e-6)
    b = KV.compare_chunked("o", out, ref, 1e-6, chunk=4)
    assert a.detail == b.detail and "NaN" in b.detail


def test_large_host_arrays_are_compared_by_chunks(monkeypatch):
    seen = []
    real = KV.compare_chunked
    monkeypatch.setattr(KV, "compare_chunked", lambda *a, **k: seen.append(1) or real(*a, **k))
    monkeypatch.setattr(KV, "CHUNK_ELEMENTS", 8)
    out, ref = _case((10, 10), 5)
    c = KV.compare("o", out.double().numpy(), ref.numpy(), 1e-6)
    assert seen and c.ok


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_gpu_working_set_of_compare_and_lean_test_is_a_few_slices(monkeypatch):
    """Fails before G19's fix: compare_torch held about eight float64 copies of the output and the
    lean test about ten. With 1M element slices (8 MB of float64), a 24M element output (a 192 MB
    float64 copy) must now be checked with less than one more float64 copy of it on the GPU, in the
    same verdicts. (The slice size only sets the working set; the default 4M slices need about ten
    slices, more than one copy of an output this small.)"""
    monkeypatch.setattr(KV, "CHUNK_ELEMENTS", 1 << 20, raising=False)
    monkeypatch.setattr(B, "LEAN_CHUNK_ELEMENTS", 1 << 20, raising=False)
    dev = torch.device("cuda")
    n_rows, n_cols = 3000, 8192
    g = torch.Generator(device=dev).manual_seed(0)
    ref = torch.randn(n_rows, n_cols, generator=g, device=dev, dtype=torch.float64)
    out = (ref + 1e-7 * torch.randn(n_rows, n_cols, generator=g, device=dev, dtype=torch.float64)).float()
    copy = ref.numel() * 8
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    c = KV.compare("o", out, ref, 1e-5, KV.FLOOR_REDUCE)
    r = B.lean_test("o", out, ref, 1e-9, KV.FLOOR_REDUCE, [(0,), (1,)])
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated(dev) - base
    assert c.ok and not r.biased
    assert extra < copy, f"the checks took {extra / 2**20:.0f} MiB more, one float64 copy is {copy / 2**20:.0f} MiB"
    # the same verdicts as the CPU's whole tensor tests
    a = KV.compare_numpy("o", out.double().cpu().numpy(), ref.cpu().numpy(), 1e-5, KV.FLOOR_REDUCE)
    assert a.at == c.at and c.error == pytest.approx(a.error, rel=1e-9)
