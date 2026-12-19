"""The 16 bit attention backward's delta (compiler/attention_bwd.exact_delta, DONE_05_ATTNBWD197.md).

ViT-B/16's first call check refused blocks.11's attention backward (bfloat16, [32, 12, 197, 64]):
relative error 0.0953 against a bar of 0.0305. The kernels took delta = rowsum(o * do) from the
forward's 16 bit o; its rounding moves every score gradient of a row by p * (delta error), their
sum (0 in exact math) stops cancelling, and dq takes delta error * scale * sum p k, large where the
keys share a common part (as a ViT's do). Now delta is sum p dp over the probabilities the backward
recomputes. These tests build such keys and hold dq, dk and dv to the error that float64 math with
the kernels' own rounding points has, over a grid of sequence lengths around the tile sizes, both
dtypes, causal and not, with and without the forward's log sum exp, both visit orders.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from truestar.compiler import attention_bwd as AB

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")
VC, VN = 4.0, 0.05      # the values' common part and spread (_inputs)


def _inputs(B, H, S, D, dtype, causal, seed, device="cuda", vc=VC, vn=VN, dense=False):
    """Keys with a common part three times their spread, values with a common part vc and a spread
    vn (o is then close to that common part, and its 16 bit rounding is large next to dp - delta),
    o the float64 output rounded to the dtype as a forward stores it, and do on one row of each head
    only (the first, a class token head as in ViT-B/16's last block; the last when causal)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, S, D, generator=g, dtype=torch.float64)
    common = torch.randn(1, H, 1, D, generator=g, dtype=torch.float64) * 3.0
    k = torch.randn(B, H, S, D, generator=g, dtype=torch.float64) + common
    v = (torch.randn(1, H, 1, D, generator=g, dtype=torch.float64) * vc
         + torch.randn(B, H, S, D, generator=g, dtype=torch.float64) * vn)
    do = torch.zeros(B, H, S, D, dtype=torch.float64)
    do[..., S - 1 if causal else 0, :] = torch.randn(B, H, D, generator=g, dtype=torch.float64)   # causal: a row that sees every key
    if dense:     # every row
        do = torch.randn(B, H, S, D, generator=g, dtype=torch.float64)
    q, k, v, do = (t.to(dtype).to(device) for t in (q, k, v, do))
    leaves = [t.double().requires_grad_(True) for t in (q, k, v)]
    o64 = F.scaled_dot_product_attention(*leaves, is_causal=causal)
    want = torch.stack(torch.autograd.grad(o64, leaves, do.double()))
    s = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(D)
    if causal:
        s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool, device=s.device).tril(), -math.inf)
    lse = torch.logsumexp(s, -1).float()
    return q, k, v, o64.detach().to(dtype), do, lse, want


def _rounded_math(q, k, v, do, causal):
    """float64 math with the kernels' rounding points: p and ds rounded to the dtype before their
    products, delta from the same p. Its error is what the dtype itself costs."""
    dt = q.dtype
    Q, Kd, V, DO = (t.double() for t in (q, k, v, do))
    D = Q.shape[-1]
    s = torch.matmul(Q, Kd.transpose(-1, -2)) / math.sqrt(D)
    if causal:
        n = s.shape[-1]
        s = s.masked_fill(~torch.ones(n, n, dtype=torch.bool, device=s.device).tril(), -math.inf)
    p = torch.softmax(s, -1)
    dp = torch.matmul(DO, V.transpose(-1, -2))
    ds = (p * (dp - (p * dp).sum(-1, keepdim=True))).to(dt).double()
    return torch.stack([torch.matmul(ds, Kd) / math.sqrt(D), torch.matmul(ds.transpose(-1, -2), Q) / math.sqrt(D),
                        torch.matmul(p.to(dt).double().transpose(-1, -2), DO)])


def _err(got, want):
    """Largest error of each of dq, dk and dv over the largest reference value of the three."""
    den = want.abs().max()
    return [((got[i].double() - want[i]).abs().max() / den).item() for i in range(3)]


@gpu
@pytest.mark.parametrize("S", [1, 196, 197, 200, 255, 257])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("order", ["two", "onepass"])
@pytest.mark.parametrize("dense", [False, True])
def test_16bit_delta_keeps_dq_at_the_dtypes_own_error(S, dtype, causal, order, dense, monkeypatch):
    monkeypatch.setenv("TRUESTAR_ATTENTION_BWD_ORDER", order)
    q, k, v, o, do, lse, want = _inputs(4, 12, S, 64, dtype, causal, S * 4 + int(causal), dense=dense)
    base = _err(_rounded_math(q, k, v, do, causal), want)
    for lse_arg in (lse, None):
        got = AB.attention_grad(q, k, v, o, do, 1.0 / 8.0, causal, lse=lse_arg)
        e = _err(got, want)
        for i, name in enumerate(("dq", "dk", "dv")):
            # 3x the rounded float64 math, plus one unit of the dtype on the largest value for the
            # tiny sequences whose reference is 0 up to rounding (S = 1: dq = dk = 0)
            bar = 3.0 * base[i] + (2.0 ** -8 if dtype == torch.bfloat16 else 2.0 ** -11)
            assert e[i] <= bar, (name, S, str(dtype), causal, order, lse_arg is not None, e, base)


@gpu
def test_vit_block11_shape_against_the_verifiers_measure():
    """blocks.11's shape and dtype, measured as the first call check measures it (kernel.verify
    compare: each element against max(|ref|, 4 rms)); the bar is the runtime's for this op."""
    from truestar.kernel.verify import compare
    q, k, v, o, do, lse, want = _inputs(32, 12, 197, 64, torch.bfloat16, False, 11)
    got = AB.attention_grad(q, k, v, o, do, 1.0 / 8.0, False, lse=lse, out_order=[1, 3, 0, 2, 4], pos_zero=True)
    c = compare("attention_grad", got.contiguous(), want, 0.0305)
    assert c.error <= 0.0305, c.error


@gpu
@pytest.mark.parametrize("causal", [False, True])
def test_the_two_orders_share_dk_and_dv_bits_and_delta(causal):
    """The dq kernel's sum p dp (two kernel order) and _rowpdp (one pass) sum the same tiles in the
    same order: dk and dv keep their bits across the orders."""
    q, k, v, o, do, lse, _ = _inputs(2, 3, 200, 64, torch.bfloat16, causal, 5)
    two = AB._triton(q, k, v, o, do, 0.125, causal, False, lse=lse, use_ds=False, schedule="two")
    one = AB._triton(q, k, v, o, do, 0.125, causal, False, lse=lse, use_ds=False, schedule="onepass")
    assert torch.equal(two[1].view(torch.int16), one[1].view(torch.int16))
    assert torch.equal(two[2].view(torch.int16), one[2].view(torch.int16))


def test_cpu_blocks_take_the_same_delta():
    """The CPU blocks (float32 torch) take sum p dp for 16 bit operands as well: dq at the rounded
    math's error on keys with a common part."""
    q, k, v, o, do, lse, want = _inputs(1, 2, 197, 32, torch.bfloat16, False, 3, device="cpu")
    got = AB.attention_grad(q, k, v, o, do, 1.0 / math.sqrt(32), False, lse=lse)
    base = _err(_rounded_math(q, k, v, do, False), want)
    e = _err(got, want)
    assert e[0] <= 3.0 * base[0] + 2.0 ** -8, (e, base)


@gpu
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_tree_row_sums_follow_the_keys_alone(D, causal, monkeypatch):
    """exact_mode 3 (_rowsum_tree: a fixed pairwise tree inside each 16 key group, groups in key order):
    dq, dk and dv keep their bits across dq tiles (query rows, key step, warps) and across the two visit
    orders, and stay at the rounded math's error on keys with a common part."""
    monkeypatch.setattr(AB, "exact_mode", lambda dtype, portable=False, d=64: 3 if AB.exact_delta(dtype) else 0)
    q, k, v, o, do, lse, want = _inputs(2, 3, 300, D, torch.bfloat16, causal, 9 + D, dense=True)
    ref = AB._triton(q, k, v, o, do, D ** -0.5, causal, False, lse=lse, use_ds=False, schedule="two").clone()
    tiles = [(32, 32, 4), (64, 64, 4), (64, 32, 8), (32, 64, 2), (16, 16, 1)] + ([(128, 32, 8)] if D == 128 else [])
    for cfg in tiles:
        got = AB._triton(q, k, v, o, do, D ** -0.5, causal, False, lse=lse, use_ds=False, schedule="two",
                         cfg={"q": cfg})
        for i in range(3):
            assert torch.equal(ref[i].view(torch.int16), got[i].view(torch.int16)), (cfg, i)
    one = AB._triton(q, k, v, o, do, D ** -0.5, causal, False, lse=lse, use_ds=False, schedule="onepass")
    assert torch.equal(ref[1].view(torch.int16), one[1].view(torch.int16))
    assert torch.equal(ref[2].view(torch.int16), one[2].view(torch.int16))
    base = _err(_rounded_math(q, k, v, do, causal), want)
    e = _err(ref, want)
    assert all(e[i] <= 3.0 * base[i] + 2.0 ** -8 for i in range(3)), (e, base)


def test_exact_mode_keeps_ieee_in_the_same_bits_modes(monkeypatch):
    """The pairwise tree of the delta's row sums (exact_mode 3) runs outside the same bits modes and off
    AMD at every head dim; the same bits modes and AMD keep the IEEE ones product (1), float32 keeps
    rowsum(o * do) (0)."""
    monkeypatch.setattr(AB, "_rocm", lambda: False)
    assert AB.exact_mode(torch.bfloat16) == 3 and AB.exact_mode(torch.float16) == 3
    assert AB.exact_mode(torch.bfloat16, portable=True) == 1
    assert AB.exact_mode(torch.bfloat16, d=128) == 3 and AB.exact_mode(torch.float16, d=32) == 3
    assert AB.exact_mode(torch.float32) == 0
    monkeypatch.setattr(AB, "_rocm", lambda: True)
    assert AB.exact_mode(torch.float16) == 1
