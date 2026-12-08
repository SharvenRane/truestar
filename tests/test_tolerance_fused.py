"""The fused numba passes of the partial sum bound (truestar/tolerance_fused.py) give the bits of the
torch expressions they replace: every bound, on the blocked and the chunk loop paths, with lead
dimensions, tiles, constants, cancellation and special values (NaN compared as NaN: its sign and
payload never reach a bound, docs in tolerance_fused.py)."""
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numba")

from truestar import tolerance as T  # noqa: E402
from truestar import tolerance_fused as F  # noqa: E402

U = 2.0 ** -24


def rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale


def both(monkeypatch, fn):
    monkeypatch.setenv("TRUESTAR_VERIFY_FUSED", "0")
    want = fn()
    monkeypatch.setenv("TRUESTAR_VERIFY_FUSED", "1")
    got = fn()
    return got, want


def same(a, b):
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    return len(a) == len(b) and all(F._bits_equal(x, y) for x, y in zip(a, b))


def test_self_check_passes():
    assert F.self_check()
    assert T._fused_ok(torch.zeros(2, dtype=torch.float64))
    assert not T._fused_ok(torch.zeros(2, dtype=torch.float32))


@pytest.mark.parametrize("m,k,n", [(1, 7, 5), (3, 33, 4), (17, 70, 9), (64, 1000, 16), (2, 5000, 3),
                                   (300, 64, 200), (2048, 96, 64), (40000, 70, 5), (33, 1, 7)])
@pytest.mark.parametrize("want_sq,nearest", [(False, False), (False, True), (True, True)])
def test_partial_sum_sigma_bits_equal_the_torch_expressions(m, k, n, want_sq, nearest, monkeypatch):
    x, y = rnd(m, k, seed=m + k), rnd(k, n, seed=n + 7)
    x[:, : k // 2] = 0.5                       # repeated terms: the independence test fails there
    if k > 1:
        x[0] = torch.where(torch.arange(k) % 2 == 0, 1e8, -1e8).to(torch.float64)   # cancellation
    got, want = both(monkeypatch, lambda: T._partial_sum_sigma(x, y, U, want_sq=want_sq, nearest=nearest))
    assert same(got, want)


def test_lead_dims_tiles_and_special_values(monkeypatch):
    x, y = rnd(3, 5, 200, seed=1), rnd(3, 200, 4, seed=2)
    x[0, 0, :4] = torch.tensor([float("inf"), float("nan"), -0.0, 1e-310])
    y[1, 3, :] = float("-inf")
    got, want = both(monkeypatch, lambda: T._partial_sum_sigma(x, y, 2.0 ** -11))
    assert same(got, want)
    yb = rnd(200, 6, seed=3)
    got, want = both(monkeypatch, lambda: T._partial_sum_sigma(x, yb, U, nearest=True))
    assert same(got, want)
    monkeypatch.setenv("TRUESTAR_VERIFY_BLOCK_MB", "1")
    x2, y2 = rnd(300, 700, seed=4), rnd(700, 90, seed=5)
    got, want = both(monkeypatch, lambda: T._partial_sum_sigma(x2, y2, U, want_sq=True, nearest=True))
    assert same(got, want)


def test_derived_tolerance_bits_equal(monkeypatch):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 40))
    x = torch.randn(300, 64)

    def run():
        tol = T.derive(model, (x,), dtype=torch.float32, device="cpu", cache=False)
        return tuple(tol.sigma) + (tol.bound(0),)
    got, want = both(monkeypatch, run)
    assert same(got, want)


def test_switch_off_keeps_the_torch_path(monkeypatch):
    calls = []
    monkeypatch.setattr(F, "blocked_pass", lambda *a: calls.append(1) or (_ for _ in ()).throw(AssertionError))
    monkeypatch.setenv("TRUESTAR_VERIFY_FUSED", "0")
    T._partial_sum_sigma(rnd(4, 300, seed=6), rnd(300, 5, seed=7), U)
    assert not calls
    if os.environ.get("TRUESTAR_VERIFY_FUSED") == "0":
        monkeypatch.delenv("TRUESTAR_VERIFY_FUSED")
