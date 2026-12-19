"""runtime.saturate: a float64 tensor with every entry inside the working dtype's range (every
imported weight but a mask) is checked in one pass (torch.aminmax), not the five of the isfinite,
abs, compare, and, any chain: a ResNet 18 imported in float64 spent 0.15 s of its warm compile on
it. The result is the one the long form gives, bit for bit, for every input."""

import pytest

torch = pytest.importorskip("torch")

from truestar.compiler import runtime as RT  # noqa: E402


def _long_form(t, dtype):
    if t.dtype.itemsize <= torch.empty((), dtype=dtype).itemsize or t.numel() == 0:
        return t
    big = torch.finfo(dtype).max
    finite = torch.isfinite(t)
    if not bool((finite & (t.abs() > big)).any()):
        return t
    return torch.where(finite, t.clamp(-big, big), t)


def _bits(t):
    return t.contiguous().view(torch.uint8).flatten().tolist() if t.numel() else []


def _cases():
    g = torch.Generator().manual_seed(0)
    big = torch.finfo(torch.float32).max
    x = torch.randn(64, generator=g, dtype=torch.float64)
    yield "in range", x
    yield "empty", torch.zeros(0, dtype=torch.float64)
    yield "at the limit", torch.tensor([big, -big, 0.0, -0.0], dtype=torch.float64)
    yield "just over", torch.tensor([big * 1.0000001, 1.0], dtype=torch.float64)
    yield "mask", torch.tensor([torch.finfo(torch.float64).min, 0.0, 3.0], dtype=torch.float64)
    yield "inf only", torch.tensor([float("inf"), -float("inf"), 1.0], dtype=torch.float64)
    yield "nan only", torch.tensor([float("nan"), 1.0], dtype=torch.float64)
    yield "nan and over", torch.tensor([float("nan"), 1e300, -1e300, float("inf")], dtype=torch.float64)
    yield "2d view", torch.randn(8, 8, generator=g, dtype=torch.float64).t()
    yield "int64", torch.arange(5, dtype=torch.int64)
    yield "float32 target already", x.float()


@pytest.mark.parametrize("name,t", list(_cases()), ids=[n for n, _ in _cases()])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_fast_path_gives_the_long_forms_bits(name, t, dtype):
    got, want = RT.saturate(t, dtype), _long_form(t, dtype)
    assert got.dtype == want.dtype and got.shape == want.shape and _bits(got) == _bits(want)


def test_an_in_range_tensor_is_never_scanned_for_finiteness(monkeypatch):
    t = torch.randn(1000, dtype=torch.float64)

    def refuse(*a, **k):
        raise AssertionError("isfinite ran for a tensor inside the range")
    monkeypatch.setattr(torch, "isfinite", refuse)
    assert RT.saturate(t, torch.float32) is t
