"""Float64 reference canary for pytorch#204610.

On Windows, AVX2 layer_norm in float64 can silently return wrong values when
the ATEN_CPU_CAPABILITY override is not set. Since Truestar's reference runs in
float64, a wrong float64 result makes the check unsound. This test compares
torch.nn.functional.layer_norm in float64 against a manual computation (the
definition: (x - mean) / sqrt(var + eps) * weight + bias) and against NumPy's
sum for the mean. A mismatch is a canary that the platform's float64 math is
not trustworthy.
"""

import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize("N", [128, 2048, 8192])
def test_layer_norm_f64_matches_manual(N):
    torch.manual_seed(42)
    x = torch.randn(4, N, dtype=torch.float64)
    w = torch.randn(N, dtype=torch.float64)
    b = torch.randn(N, dtype=torch.float64)
    eps = 1e-5

    got = F.layer_norm(x, [N], weight=w, bias=b, eps=eps)

    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    want = (x - mean) / torch.sqrt(var + eps) * w + b

    err = (got - want).abs().max().item()
    assert err < 1e-12, f"layer_norm f64 off by {err} at N={N} (pytorch#204610 canary)"


@pytest.mark.parametrize("N", [128, 2048, 8192])
def test_f64_sum_matches_numpy(N):
    torch.manual_seed(99)
    x = torch.randn(8, N, dtype=torch.float64)

    torch_sum = x.sum(-1)
    np_sum = torch.from_numpy(np.array(x.numpy().sum(-1)))

    rel = (torch_sum - np_sum).abs() / np_sum.abs().clamp_min(1e-300)
    worst = rel.max().item()
    assert worst < 1e-10, (
        f"torch f64 sum differs from NumPy by {worst:.2e} relative at N={N}; "
        f"platform {sys.platform}, this may indicate a vectorized float64 bug"
    )
