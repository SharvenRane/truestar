"""Planted library bugs: proof on this machine that the sentinel's bounds are not vacuous.

Each planted bug replaces one case's library call with a wrong one of a kind seen in real kernels
(a dropped K tail, a stale output tile, an off by one causal mask, a softmax denominator without
its last element, a reduction without its tail, a wrong border in a convolution, one NaN). The
sentinel must refuse every one (TS2501). ``truestar sentinel --planted`` runs them and prints, per
bug, how far over the bound the wrong result lands.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Dict, List, Tuple

import torch

from .cases import BY_NAME, Case
from .run import FAIL, run_case

TAIL = 32  # the tile a planted tail bug drops the remainder of


def _drop_k_tail(dev, a, b):
    k = a.shape[-1]
    kd = k - k % TAIL
    return a[..., :kd] @ b[:kd]


def _stale_tile(dev, a, b):
    c = a @ b
    c[:, -16:] = c[:, -32:-16].clone() if c.shape[1] >= 32 else 0  # the last 16 columns keep the tile before
    return c


def _bmm_drop_k_tail(dev, a, b):
    kd = a.shape[-1] - a.shape[-1] % TAIL
    return torch.bmm(a[..., :kd], b[..., :kd].transpose(1, 2))


def _conv_border(dev, x, w):
    y = torch.nn.functional.conv2d(x, w, padding=1)
    y[..., -1, :] = 0  # the last output row of every image is never written
    return y


def _sdpa_mask_off_by_one(dev, q, k, v):
    s = q.shape[-2]
    allowed = torch.ones(s, s, dtype=torch.bool, device=q.device).tril(1)  # each query also sees the next key
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


def _sdpa_scale(dev, q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=1.0 / q.shape[-1])  # 1/D for 1/sqrt(D)


def _softmax_short_sum(dev, x):
    e = torch.exp(x.float() - x.float().amax(-1, keepdim=True))
    return (e / e[..., 1:].sum(-1, keepdim=True)).to(x.dtype)  # the denominator misses the first column


def _sum_tail(dev, x):
    n = x.shape[-1]
    return x[..., :n - n % 128].sum(-1)  # a reduction that drops the last partial block of 128


def _one_nan(dev, a, b):
    c = a @ b
    c[0, 0] = float("nan")
    return c


# (planted bug name, case name, wrong library call)
PLANTED: List[Tuple[str, str, Callable[..., torch.Tensor]]] = []
for _dn in ("float32", "float16", "bfloat16"):
    PLANTED += [
        (f"gemm_k_tail_{_dn}", f"gemm_129x1031x127_{_dn}", _drop_k_tail),
        (f"gemv_k_tail_{_dn}", f"gemm_1x4099x257_{_dn}", _drop_k_tail),
        (f"splitk_k_tail_{_dn}", f"gemm_16x8195x48_{_dn}", _drop_k_tail),
        (f"gemm_stale_tile_{_dn}", f"gemm_129x1031x127_{_dn}", _stale_tile),
        (f"bmm_k_tail_{_dn}", f"bmm_3x65x300x33_{_dn}", _bmm_drop_k_tail),
        (f"conv_border_{_dn}", f"conv2d_2x13x17x19_k3s1_{_dn}", _conv_border),
        (f"sdpa_mask_off_by_one_{_dn}", f"sdpa_2x3x77x64_causal_{_dn}", _sdpa_mask_off_by_one),
        (f"sdpa_scale_{_dn}", f"sdpa_1x2x129x128_full_{_dn}", _sdpa_scale),
        (f"softmax_short_sum_{_dn}", f"softmax_33x4097_masked_{_dn}", _softmax_short_sum),
        (f"sum_tail_{_dn}", f"sum_7x100003_{_dn}", _sum_tail),
        (f"gemm_one_nan_{_dn}", f"gemm_129x1031x127_{_dn}", _one_nan),
    ]
PLANTED.append(("gemm_k_tail_tf32", "gemm_129x1031x127_tf32", _drop_k_tail))


def planted_case(bug: str) -> Case:
    """The case of planted bug ``bug`` with its library call replaced by the wrong one."""
    for name, case_name, fn in PLANTED:
        if name == bug:
            return replace(BY_NAME[case_name], name=f"{case_name}+{bug}", lib=fn)
    raise KeyError(f"no planted bug {bug}")


def run_planted(device: str = "cpu") -> Dict[str, Any]:
    """Run every planted bug on ``device``; ``missed`` lists any the sentinel let through."""
    recs = []
    for name, _case_name, _fn in PLANTED:
        r = run_case(planted_case(name), device)
        r["planted"] = name
        recs.append(r)
    return {"schema": "truestar.sentinel.planted/1", "device": device, "cases": recs,
            "missed": [r["planted"] for r in recs if r["status"] != FAIL]}
