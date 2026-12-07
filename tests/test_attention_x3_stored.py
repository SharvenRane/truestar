"""float32 attention backward under x3 products on the stored schedule (compiler/attention_bwd.py
``x3_stores``, TRUESTAR_ATTENTION_X3_STORED): dk, dv and the score gradients per key block, then dq
from the stored gradients, five split products per tile pair instead of the recompute schedule's seven.

* the choice is a function of the dtype, the sequence length and the switch only;
* within the float32 bar of float64, as the x3 recompute schedule is, with and without the forward's
  log sum exp, causal or not, head dims 48 to 128, lengths off the tile grid;
* every call gives the same bits, and a head's bits do not depend on the other heads of the batch
  (the heads held at once change with the batch; each head is its own programs);
* TRUESTAR_ATTENTION_X3_STORED=0 keeps the x3 recompute schedule and its bits.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from truestar.compiler import attention_bwd as AB
from truestar.ir.attention_grad import reference_grad

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")
BAR = 2e-6      # the float32 bar of tests/test_attention_grad.py


def _qkvd(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g, dtype=torch.float64) for _ in range(4)]


def _rel(a, b):
    return float((a.double() - b).norm() / b.norm())


def _case(B, H, T_, D, causal, seed):
    q, k, v, do = _qkvd((B, H, T_, D), seed=seed)
    scale = 1.0 / math.sqrt(D)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        s = s.masked_fill(torch.ones(T_, T_, dtype=torch.bool).triu(1), -math.inf)
    lse = torch.logsumexp(s, -1).float().cuda()
    dev = [t.float().cuda() for t in (q, k, v, o, do)]
    return (q, k, v, do), dev, lse, scale


def test_x3_takes_the_stored_schedule_unless_switched_off(monkeypatch):
    monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED", raising=False)
    assert AB.x3_stores()
    assert AB.stores_ds(torch.float32, 1024, prec="x3")
    assert AB.stores_ds(torch.float32, 4096, prec="x3") and AB.X3_DS_MAX_T == AB.DS_MAX_T == 4096
    assert AB.ds_heads(AB.X3_DS_MAX_T, 64) == 4        # 4 heads or more per stored launch
    assert AB.DS_WORKSPACE_BYTES == 256 * 2 ** 20
    assert not AB.stores_ds(torch.float32, AB.X3_DS_MAX_T + 1, prec="x3")    # recomputes
    assert AB.stores_ds(torch.float32, AB.DS_MAX_T, prec="ieee")
    assert not AB.stores_ds(torch.bfloat16, 1024, prec="ieee")
    monkeypatch.setenv("TRUESTAR_ATTENTION_X3_STORED", "0")
    assert not AB.x3_stores()
    assert not AB.stores_ds(torch.float32, 1024, prec="x3")
    assert AB.stores_ds(torch.float32, 1024, prec="ieee")       # IEEE keeps its stored schedule


def _recompute_or_skip(dev, scale, causal, kw):
    """The recompute schedule's gradient, the baseline of the comparison. Its float32 head dim 128
    backward needs 106496 bytes of shared memory at one stage: an A10G (sm_86, 101376 bytes per block)
    refuses it with TS700, which is right, and the comparison then has no baseline on that GPU. Skip
    only on that refusal: one whose need is above this GPU's own per block limit."""
    from truestar.kernel.triton_backend import ConfigResourceError
    try:
        return AB.attention_grad(*dev, scale, causal, **kw)
    except ConfigResourceError as e:
        pr = torch.cuda.get_device_properties(dev[0].device)
        limit = int(getattr(pr, "shared_memory_per_block_optin", 0) or pr.shared_memory_per_block)
        shared = getattr(e, "shared", None)
        if shared and shared[0] > shared[1] == limit:
            pytest.skip(f"the recompute baseline does not fit this GPU's shared memory: {str(e)[:200]}")
        raise


@gpu
@pytest.mark.parametrize("T_,D,causal", [(1024, 64, True), (1024, 64, False), (333, 128, True),
                                         (257, 64, False), (77, 48, True), (513, 128, False)])
def test_x3_stored_against_float64_bitwise_and_as_good_as_recompute(monkeypatch, T_, D, causal):
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    ref, dev, lse, scale = _case(2, 2, T_, D, causal, seed=T_ * 3 + D)
    want = reference_grad(*ref, scale, causal)
    for kw in ({}, {"lse": lse}):
        monkeypatch.setenv("TRUESTAR_ATTENTION_X3_STORED", "0")
        old = _recompute_or_skip(dev, scale, causal, kw)
        monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED")
        ev = []
        got = AB._triton(*dev, scale, causal, False, events=ev, **kw)
        assert len(ev) == 3          # the stored schedule's marks: before, after the first dk and dv, end
        assert torch.equal(got, AB.attention_grad(*dev, scale, causal, **kw))
        assert torch.equal(got, AB.attention_grad(*dev, scale, causal, **kw))
        assert not torch.equal(got, old)     # other bits than the recompute schedule (documented)
        for a, b, c in zip(got.cpu(), old.cpu(), want):
            assert _rel(a, c) < BAR, (kw.keys(), _rel(a, c))
            assert _rel(a, c) <= 1.5 * _rel(b, c) + 1e-8, (kw.keys(), _rel(a, c), _rel(b, c))


@gpu
def test_x3_stored_bits_of_a_head_do_not_depend_on_the_batch(monkeypatch):
    """Heads run in groups that fit the workspace (here 16 heads of T 1024: a batch of 24 heads in two
    groups), one head alone in one, all 24 at once with the default 256 MiB; each head gives the same
    bits every way."""
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED", raising=False)
    _, dev, lse, scale = _case(3, 8, 1024, 64, True, seed=11)
    assert AB.ds_heads(1024, 24) == 24
    every = AB.attention_grad(*dev, scale, True, lse=lse)
    monkeypatch.setattr(AB, "DS_WORKSPACE_BYTES", 16 * 1024 * 1024 * 4)
    assert AB.ds_heads(1024, 24) == 16
    whole = AB.attention_grad(*dev, scale, True, lse=lse)
    assert torch.equal(whole, every)
    for b, h in ((0, 0), (1, 7), (2, 5)):
        one = [t[b:b + 1, h:h + 1].contiguous() for t in dev]
        alone = AB.attention_grad(*one, scale, True, lse=lse[b:b + 1, h:h + 1].contiguous())
        assert torch.equal(alone[:, 0, 0], whole[:, b, h])


@gpu
@pytest.mark.parametrize("mag", [1e30, 1e-30])
def test_x3_stored_outside_the_float16_range(monkeypatch, mag):
    monkeypatch.delenv("TRUESTAR_ATTENTION_F32", raising=False)
    monkeypatch.delenv("TRUESTAR_ATTENTION_X3_STORED", raising=False)
    q, k, v, do = _qkvd((1, 2, 300, 64), seed=5)
    q, k = q * mag, k / mag
    scale = 0.125
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    want = reference_grad(q, k, v, do, scale, True)
    got = AB.attention_grad(*(t.float().cuda() for t in (q, k, v, o, do)), scale, True)
    for a, b in zip(got.cpu(), want):
        assert torch.isfinite(a).all() and _rel(a, b) < BAR, _rel(a, b)
