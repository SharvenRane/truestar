"""Regression tests for audit fixes that shipped without one.

TL-01  randint with high == 0 (a range below zero): the compiled engines substituted 1 for a falsy
       high, so [-5, 0) was drawn as [-5, 1).
db43aee  the compiled engines computed high - low for every distribution; with high None (uniform,
       normal, bernoulli) that raised TypeError.
TL-02  Muon.adam_lr_scale read both schedules at step 0 only; a warmup from 0 gave the ratio 1.0, so
       the AdamW leaves trained at Muon's learning rate.
"""

import pytest
import torch

from truestar import optim, rng

try:
    import numba  # noqa: F401
    NUMBA = True
except ImportError:  # pragma: no cover
    NUMBA = False
CUDA = torch.cuda.is_available()


def _engines():
    out = [("torch", "cpu")]
    if NUMBA:
        out.append(("numba", "cpu"))
    if CUDA:
        try:
            import triton  # noqa: F401
            out.append(("triton", "cuda"))
        except ImportError:  # pragma: no cover
            pass
    return out


@pytest.mark.parametrize("low,high", [(-5, 0), (-1, 0), (-(1 << 31), 0)])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_tl01_randint_with_high_zero(low, high, dtype):
    shape = (41, 23)
    ref = rng.generate("randint", shape, dtype, 12345, "tl01", low=low, high=high, backend="python")
    assert int(ref.min()) >= low and int(ref.max()) < high
    for backend, device in _engines():
        got = rng.generate("randint", shape, dtype, 12345, "tl01", low=low, high=high,
                           device=device, backend=backend).cpu()
        assert torch.equal(got, ref), f"{backend} on {device}"
        assert int(got.max()) < high, f"{backend} drew {int(got.max())}, outside [{low}, {high})"


@pytest.mark.parametrize("dist,dtype,kw", [("uniform", torch.float32, {}), ("normal", torch.float64, {}),
                                           ("bernoulli", torch.bool, {"p": 0.25})])
def test_db43aee_compiled_engines_without_high(dist, dtype, kw):
    ref = rng.generate(dist, (300,), dtype, 7, "nohigh", backend="python", **kw)
    for backend, device in _engines():
        got = rng.generate(dist, (300,), dtype, 7, "nohigh", device=device, backend=backend, **kw).cpu()
        assert torch.equal(got, ref), f"{backend} on {device}"


def test_tl02_adam_lr_scale_through_a_warmup_from_zero():
    lr = optim.warmup(0.02, 10)               # lr(0) == 0
    alr = optim.warmup(0.003, 10)
    assert lr(0) == 0.0 and lr(5) > 0
    opt = optim.Muon(lr=lr, adam_lr=alr)
    assert opt.adam_lr_scale == pytest.approx(0.15, rel=1e-12)
    assert optim.Muon(lr=0.02, adam_lr=0.003).adam_lr_scale == pytest.approx(0.15, rel=1e-12)
    assert optim.Muon(lr=lr).adam_lr_scale == 1.0


def test_tl02_adam_lr_scale_refuses_a_zero_muon_lr():
    with pytest.raises(ValueError, match="lr is 0"):
        optim.Muon(lr=0.0, adam_lr=0.003).adam_lr_scale


@pytest.mark.parametrize("cls", [0, 1])
def test_auroc_of_one_class_is_nan(cls):
    """AUROC is undefined when the targets hold one class (no positive and negative pair):
    nn.auroc returns NaN, eager and compiled (scikit-learn raises instead)."""
    import truestar
    from truestar import Tensor, nn

    @truestar.native
    def auc(s: Tensor[8, "f64"], t: Tensor[8, "i64"]) -> Tensor["f64"]:
        return nn.auroc(s, t)

    s = torch.linspace(-1, 1, 8, dtype=torch.float64)
    t = torch.full((8,), cls, dtype=torch.int64)
    assert torch.isnan(torch.as_tensor(nn.auroc(s, t))).item()
    assert torch.isnan(torch.as_tensor(auc(s, t))).item()
