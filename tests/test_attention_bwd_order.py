"""Row 04-26: the attention backward's one pass visit order (compiler/attention_bwd.py, ``order()``,
TRUESTAR_ATTENTION_BWD_ORDER=onepass, opt in). One kernel visits each tile pair once and adds the dq
shares of a query tile in increasing key block order through turn counters. Its contract: the same
bits on every run, dk and dv bitwise those of the default two kernel order, dq within the float64
bar (and bitwise the default's where the products are operand symmetric, docs/TRAINING.md)."""

import math

import pytest
import torch

from truestar.compiler import attention_bwd as AB

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_order_default_and_switch(monkeypatch):
    monkeypatch.delenv("TRUESTAR_ATTENTION_BWD_ORDER", raising=False)
    assert AB.order() == "two"
    monkeypatch.setenv("TRUESTAR_ATTENTION_BWD_ORDER", "onepass")
    assert AB.order() == "onepass"
    monkeypatch.setenv("TRUESTAR_ATTENTION_BWD_ORDER", "fastest")
    with pytest.raises(ValueError, match="TS1828"):
        AB.order()


def test_onepass_workspace_is_planned(monkeypatch):
    q = torch.empty((2, 4, 300, 64), dtype=torch.bfloat16, device="meta")
    monkeypatch.delenv("TRUESTAR_ATTENTION_BWD_ORDER", raising=False)
    base = AB.workspace_bytes(q, q, q, q, q, has_lse=True)
    monkeypatch.setenv("TRUESTAR_ATTENTION_BWD_ORDER", "onepass")
    more = AB.workspace_bytes(q, q, q, q, q, has_lse=True)
    nq = math.ceil(300 / 32)
    assert more == base + [2 * 4 * nq * 32 * 64 * 4, 2 * 4 * nq * 4]


def inputs(shape, dtype, causal, seed):
    """Operands, the forward output and its natural log sum exp per row (float32, from float64)."""
    g = torch.Generator().manual_seed(seed)
    q, k, v, do = (torch.randn(shape, generator=g).to(dtype).cuda() for _ in range(4))
    scale = 1 / math.sqrt(shape[-1])
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale).contiguous()
    sc = (q.double() @ k.double().transpose(-1, -2)) * scale
    if causal:
        T = shape[-2]
        sc = sc.masked_fill(torch.ones(T, T, dtype=torch.bool, device="cuda").triu(1), -math.inf)
    return q, k, v, o, do, torch.logsumexp(sc, -1).float()


def ref64(q, k, v, o, do, scale, causal):
    return AB._blocked_torch(*(t.double() for t in (q, k, v, o, do)), scale, causal)


def bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


@gpu
@pytest.mark.parametrize("dtype,D", [(torch.bfloat16, 64), (torch.float16, 64), (torch.bfloat16, 128),
                                     (torch.float32, 64)])
@pytest.mark.parametrize("T", [64, 200, 512])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("with_lse", [True, False])
def test_onepass_bits_are_reproducible_and_match_the_two_kernel_order(dtype, D, T, causal, with_lse):
    q, k, v, o, do, lse = inputs((2, 3, T, D), dtype, causal, T + D + causal)
    lse = lse if with_lse else None
    s = 1 / math.sqrt(D)
    kw = dict(lse=lse, use_ds=False)
    two = AB._triton(q, k, v, o, do, s, causal, False, schedule="two", **kw).clone()
    one = AB._triton(q, k, v, o, do, s, causal, False, schedule="onepass", **kw).clone()
    again = AB._triton(q, k, v, o, do, s, causal, False, schedule="onepass", **kw).clone()
    assert torch.equal(bits(one), bits(again))                         # run to run
    single = AB._triton(q, k, v, o, do, s, causal, False, schedule="onepass1", **kw)
    assert torch.equal(bits(single), bits(one))       # one or two key blocks per program: the same sums
    assert torch.equal(bits(one[1]), bits(two[1])) and torch.equal(bits(one[2]), bits(two[2]))   # dk, dv
    r = ref64(q, k, v, o, do, s, causal)
    e1 = (one[0].double() - r[0]).abs().max().item()
    e2 = (two[0].double() - r[0]).abs().max().item()
    assert e1 <= 1.5 * e2 + 1e-30, (e1, e2)
    # 16 bit: the two kernel order corrects dq by (sum p dp - delta) sum p k (exact_delta), the one pass
    # order takes sum p dp before its score gradients: dq within the float64 bar above, other bits
    if not AB.exact_delta(dtype) and AB.precision(dtype, False) == "ieee":
        assert torch.equal(bits(one[0]), bits(two[0]))                  # dq too: symmetric products


@gpu
@pytest.mark.parametrize("causal", [True, False])
def test_onepass_many_programs_wait_their_turn(causal):
    """Many heads and key blocks (the turn counters under load): the bits of ten runs are one."""
    q, k, v, o, do, _ = inputs((4, 16, 1024, 64), torch.bfloat16, causal, 7)
    first = AB._triton(q, k, v, o, do, 0.125, causal, False, schedule="onepass").clone()
    for _ in range(9):
        assert torch.equal(bits(AB._triton(q, k, v, o, do, 0.125, causal, False, schedule="onepass")), bits(first))


@gpu
def test_the_env_switch_reaches_attention_grad(monkeypatch):
    q, k, v, o, do, _ = inputs((1, 2, 256, 64), torch.bfloat16, True, 3)
    monkeypatch.setenv("TRUESTAR_ATTENTION_BWD_ORDER", "onepass")
    a = AB.attention_grad(q, k, v, o, do, 0.125, True).clone()
    b = AB._triton(q, k, v, o, do, 0.125, True, False, schedule="onepass")
    assert torch.equal(bits(a), bits(b))
