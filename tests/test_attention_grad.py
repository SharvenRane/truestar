"""The fused attention backward (ir/attention_grad.py, compiler/attention_bwd.py; docs/TRAINING.md).

* the float64 reference equals torch.autograd through float64 attention, causal and not;
* the gradient pass keeps plain self attention whole and emits one ``attention_grad``; a masked or
  cross attention keeps the old lowering; the two paths give the same float64 gradients;
* compiled (CPU torch blocks, CUDA Triton kernels) against float64, with odd sequence lengths and
  head dims that are not a power of two; the CUDA kernels give the same bits on every call;
* a compiled training step of a small decoder passes its float64 checks with the fused op.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.export import Dim

from truestar import ir
from truestar import train as T
from truestar.compiler.attention_bwd import _blocked_torch, attention_grad
from truestar.ir.attention_grad import reference_grad

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="needs CUDA")


def _qkvd(shape, dtype=torch.float64, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g, dtype=torch.float64).to(device, dtype) for _ in range(4)]


@pytest.mark.parametrize("causal", [False, True])
def test_reference_equals_autograd_in_float64(causal):
    q, k, v, do = _qkvd((2, 3, 7, 5))
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    o = F.scaled_dot_product_attention(*leaves, is_causal=causal, scale=0.3)
    want = torch.autograd.grad(o, leaves, do)
    got = reference_grad(q, k, v, do, 0.3, causal)
    for a, b in zip(got, want):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-12)


class _Attn(nn.Module):
    def __init__(self, causal=True, mask=False):
        super().__init__()
        self.causal, self.mask = causal, mask

    def forward(self, q, k, v):
        if self.mask:
            m = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool).tril()
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)


def _grad_prog(mod, shapes):
    xs = [torch.randn(s, dtype=torch.float64) for s in shapes]
    prog = ir.import_module(mod, tuple(xs))
    return prog, ir.grad(prog, [v.name for v in prog.inputs], seed="ones")


@pytest.mark.parametrize("causal", [False, True])
def test_self_attention_is_kept_whole_and_matches_the_lowering(causal, monkeypatch):
    shapes = [(2, 2, 9, 4)] * 3
    _, g = _grad_prog(_Attn(causal), shapes)
    ops = g.op_counts()
    assert ops.get("attention_grad") == 1 and ops.get("attention") == 1 and "softmax" not in ops
    monkeypatch.setattr("truestar.ir.attention_grad.ENABLED", False)
    _, g0 = _grad_prog(_Attn(causal), shapes)
    assert "attention_grad" not in g0.op_counts() and "softmax" in g0.op_counts()
    xs = _qkvd((2, 2, 9, 4), seed=3)[:3]
    a = ir.run(g, *xs)
    b = ir.run(g0, *xs)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, rtol=1e-12, atol=1e-13)


def test_masked_self_attention_is_whole_and_cross_attention_keeps_the_lowering(monkeypatch):
    # a boolean mask is attention_grad's sixth operand (PLAN_06 M7); the float64 gradients are the
    # lowering's (the check of the unmasked case above)
    _, g = _grad_prog(_Attn(mask=True), [(1, 2, 6, 4)] * 3)
    assert g.op_counts().get("attention_grad") == 1
    monkeypatch.setattr("truestar.ir.attention_grad.ENABLED", False)
    _, g0 = _grad_prog(_Attn(mask=True), [(1, 2, 6, 4)] * 3)
    monkeypatch.setattr("truestar.ir.attention_grad.ENABLED", True)
    assert "attention_grad" not in g0.op_counts()
    xs = _qkvd((1, 2, 6, 4), seed=5)[:3]
    for x, y in zip(ir.run(g, *xs), ir.run(g0, *xs)):
        assert torch.allclose(x, y, rtol=1e-12, atol=1e-13)
    _, g = _grad_prog(_Attn(causal=False), [(1, 2, 6, 4), (1, 2, 5, 4), (1, 2, 5, 4)])
    assert "attention_grad" not in g.op_counts()


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


@pytest.mark.parametrize("causal", [False, True])
def test_cpu_blocks_against_float64(causal):
    q, k, v, do = _qkvd((2, 3, 70, 16))
    scale = 0.25
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    got = _blocked_torch(*(t.float() for t in (q, k, v, o, do)), scale, causal)
    for a, b in zip(got, reference_grad(q, k, v, do, scale, causal)):
        assert _rel(a, b) < 1e-5


def _grad_or_skip(*args, **kw):
    """attention_grad, or a skip only on the expected shared memory refusal (smem_skip: a GPU below a
    T4's 64 KiB). A T4 plans TILES_SM75 and fits (tests/test_t4_refusals.py); the PC fits its table:
    a TS700 on either fails."""
    from truestar.kernel.triton_backend import ConfigResourceError
    try:
        return attention_grad(*args, **kw)
    except ConfigResourceError as e:
        from smem_skip import expected_shared_refusal
        if expected_shared_refusal(e, args[0].device):     # only where expected, never on the PC or a T4
            pytest.skip(f"this GPU's shared memory is too small for these tiles: {e}")
        raise


@gpu
@pytest.mark.parametrize("T_,D,causal", [(512, 64, True), (77, 64, True), (130, 40, False), (64, 128, True),
                                          (200, 80, True)])
def test_triton_kernels_against_float64_and_bitwise_repeatable(T_, D, causal):
    q, k, v, do = _qkvd((2, 3, T_, D))
    scale = 1.0 / math.sqrt(D)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    dev = [t.float().cuda() for t in (q, k, v, o, do)]
    got = _grad_or_skip(*dev, scale, causal)
    again = attention_grad(*dev, scale, causal)
    assert torch.equal(got, again)
    for a, b in zip(got.cpu(), reference_grad(q, k, v, do, scale, causal)):
        assert _rel(a, b) < 2e-6


@gpu
def test_triton_reads_strided_heads():
    """q, k, v as the transposed [B, T, H, D] views a decoder makes."""
    q, k, v, do = (t.float().cuda().transpose(1, 2) for t in _qkvd((2, 100, 3, 32)))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    got = attention_grad(q, k, v, o, do, 32 ** -0.5, True)
    want = reference_grad(*(t.double() for t in (q, k, v, do)), 32 ** -0.5, True)
    for a, b in zip(got, want):
        assert _rel(a, b) < 2e-6


@gpu
def test_triton_bfloat16_against_float64():
    q, k, v, do = _qkvd((2, 4, 256, 64))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    dev = [t.to(torch.bfloat16).cuda() for t in (q, k, v, o, do)]
    got = attention_grad(*dev, 0.125, True)
    for a, b in zip(got.cpu(), reference_grad(q, k, v, do, 0.125, True)):
        assert _rel(a, b) < 2e-2


def _lse64(q, k, scale, causal):
    """Natural log sum exp of the scaled (masked) scores per query row, in float64."""
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    if causal:
        T_ = q.shape[-2]
        s = s.masked_fill(torch.ones(T_, T_, dtype=torch.bool).triu(1), -math.inf)
    return torch.logsumexp(s, dim=-1)


def test_cpu_blocks_with_the_forward_log_sum_exp():
    q, k, v, do = _qkvd((2, 3, 70, 16), seed=5)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.25)
    lse = _lse64(q, k, 0.25, True).float()
    got = _blocked_torch(*(t.float() for t in (q, k, v, o, do)), 0.25, True, lse=lse)
    for a, b in zip(got, reference_grad(q, k, v, do, 0.25, True)):
        assert _rel(a, b) < 1e-5


@gpu
@pytest.mark.parametrize("dtype,bar", [(torch.float32, 2e-6), (torch.bfloat16, 2e-2), (torch.float16, 4e-3)])
@pytest.mark.parametrize("T_,D,causal", [(1024, 64, True), (333, 128, True), (257, 64, False), (96, 80, False)])
def test_triton_with_and_without_the_forward_log_sum_exp_against_float64(dtype, bar, T_, D, causal):
    """The kernels read the forward's natural log sum exp (``lse=``) or recompute it: both within
    the dtype's bar of float64, every call the same bits."""
    q, k, v, do = _qkvd((2, 2, T_, D), seed=T_ + D)
    scale = 1.0 / math.sqrt(D)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    lse = _lse64(q, k, scale, causal).float().cuda()
    dev = [t.to(dtype).cuda() for t in (q, k, v, o, do)]
    want = reference_grad(q, k, v, do, scale, causal)
    for kw in ({}, {"lse": lse}):
        got = _grad_or_skip(*dev, scale, causal, **kw)
        assert torch.equal(got, attention_grad(*dev, scale, causal, **kw))
        for a, b in zip(got.cpu(), want):
            assert _rel(a, b) < bar, (kw.keys(), _rel(a, b))


@gpu
def test_triton_reads_a_padded_log_sum_exp():
    """torch's SDPA kernels return the log sum exp with the rows padded: only the first T are read."""
    q, k, v, do = _qkvd((1, 2, 100, 32), seed=9)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    lse = torch.full((1, 2, 128), float("nan"), dtype=torch.float32)
    lse[..., :100] = _lse64(q, k, 32 ** -0.5, True).float()
    dev = [t.float().cuda() for t in (q, k, v, o, do)]
    got = attention_grad(*dev, 32 ** -0.5, True, lse=lse.cuda())
    assert torch.isfinite(got).all()
    for a, b in zip(got.cpu(), reference_grad(q, k, v, do, 32 ** -0.5, True)):
        assert _rel(a, b) < 2e-6


@gpu
@pytest.mark.parametrize("dtype,f32,stored", [(torch.bfloat16, "x3", "1"), (torch.float32, "x3", "1"),
                                              (torch.float32, "x3", "0"), (torch.float32, "ieee", "1")])
def test_triton_backward_workspace_is_bounded(monkeypatch, dtype, f32, stored):
    """Peak memory of the backward: the gradients and two float32 rows per head. 16 bit operands and
    float32 under the x3 recompute schedule (TRUESTAR_ATTENTION_X3_STORED=0) hold nothing [T, T];
    float32 otherwise (IEEE or x3 products) holds the score gradients of the heads it works on,
    64 MiB at most whatever the batch (the stored schedule, compiler/attention_bwd.py)."""
    from truestar.compiler import attention_bwd as AB
    monkeypatch.setenv("TRUESTAR_ATTENTION_F32", f32)
    monkeypatch.setenv("TRUESTAR_ATTENTION_X3_STORED", stored)
    B, H, T_, D = 2, 4, 512, 64
    q, k, v, do = (t.float().cuda().to(dtype) for t in _qkvd((B, H, T_, D), seed=2))
    # contiguous like do: an output in another layout is copied once (a q sized workspace_bytes entry)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True).contiguous()
    attention_grad(q, k, v, o, do, D ** -0.5, True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # the bytes asked for, not the blocks handed out: the caching allocator gives a whole cached block
    # when the rest of it is too small to split off, so memory_allocated depends on the tests before
    # (0.33 and 0.87 MiB over in the two orders seen, with the same four allocations)
    base = torch.cuda.memory_stats()["requested_bytes.all.current"]
    attention_grad(q, k, v, o, do, D ** -0.5, True)
    torch.cuda.synchronize()
    extra = torch.cuda.memory_stats()["requested_bytes.all.peak"] - base
    assert extra >= 3 * q.numel() * q.element_size()       # the statistic saw the gradients
    ds = AB.ds_heads(T_, B * H, dtype) * T_ * T_ * 4 if AB.stores_ds(dtype, T_) else 0
    assert (ds > 0) == (dtype == torch.float32 and (f32 == "ieee" or stored == "1")) and ds <= AB.DS_WORKSPACE_BYTES
    assert AB.ds_heads(T_, 4096, torch.float32) * T_ * T_ * 4 <= AB.DS_WORKSPACE_BYTES      # any batch
    assert extra <= 3 * q.numel() * q.element_size() + 2 * B * H * T_ * 4 + ds + 2048, extra


class _Decoder(nn.Module):
    def __init__(self, d=32, heads=4, vocab=64):
        super().__init__()
        self.heads = heads
        self.emb = nn.Embedding(vocab, d)
        self.norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return self.head(x)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_compiled_train_step_with_the_fused_backward(device):
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = _Decoder().eval()
    idx = torch.randint(0, 64, (4, 48))
    prog = ir.import_module(copy.deepcopy(m), (idx[:2],), dynamic_shapes=({0: Dim("B", max=64)},))
    step = T.build_train_step(prog, T.CausalLM(), T.SGD(0.1, momentum=0.9), params=m)
    assert step.program.op_counts().get("attention_grad") == 1
    cs = CompiledTrainStep(step, device, "float32")
    x = idx.to(device)
    losses = [float(cs(x, x, lr=0.1)[0]) for _ in range(3)]     # the first call is checked against float64
    # the same steps in torch float64
    ref = copy.deepcopy(m).double()
    opt = torch.optim.SGD(ref.parameters(), lr=0.1, momentum=0.9)
    want = []
    for _ in range(3):
        out = ref(idx)
        loss = F.cross_entropy(out[:, :-1].reshape(-1, 64), idx[:, 1:].reshape(-1))
        want.append(float(loss))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert max(abs(a - b) / abs(b) for a, b in zip(losses, want)) < 1e-5


@gpu
def test_graph_step_with_an_embedding_checks_token_ids_after_each_replay():
    """CompiledTrainStep(graph=True) on a model with an embedding: the token id range check is
    recorded in the graph and read after every replay (it used to break the capture with a host
    read). Replays equal plain calls bit for bit, and an out of range id still raises."""
    from truestar.compiler.checks import bounds_error  # noqa: F401  (the error type raised)
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = _Decoder().eval()
    idx = torch.randint(0, 64, (4, 48))
    prog = ir.import_module(copy.deepcopy(m), (idx[:2],), dynamic_shapes=({0: Dim("B", max=64)},))
    step = T.build_train_step(prog, T.CausalLM(), T.SGD(0.1, momentum=0.9), params=m)
    plain = CompiledTrainStep(step, "cuda", "float32")
    graph = CompiledTrainStep(step, "cuda", "float32", graph=True)
    x = idx.cuda()
    for _ in range(5):
        a = plain(x, x, lr=0.1)[0]
        b = graph(x, x, lr=0.1)[0]
        assert torch.equal(a, b)
    assert graph._g is not None and graph._pending
    bad = x.clone()
    bad[0, 0] = 64
    with pytest.raises(Exception, match="index|range"):
        graph(bad, x, lr=0.1)


@pytest.mark.parametrize("causal", [True, False])
def test_cpu_references_hold_no_score_sized_value(monkeypatch, causal):
    """The float64 references of attention and of attention_grad on the CPU work in blocks of query
    rows: no product of [.., T, T] is ever made (a first call check of attention at B 4, H 16, S 4096
    reached 74 GB of host memory with the whole score matrix, 2026-11-28), and the results equal the
    unblocked rules in float64."""
    from truestar.ir import attention_grad as AG
    from truestar.ir import reference as R
    B, H, T_, D = 2, 3, 96, 16
    q, k, v, do = _qkvd((B, H, T_, D), seed=11)
    whole_o = R._attention({"is_causal": causal, "scale": 0.2}, (q, k, v, None), q.shape)
    whole_g = AG.reference_grad(q, k, v, do, 0.2, causal)     # default chunk: one block here
    chunk = B * H * T_ * 16                          # 16 query rows per block
    monkeypatch.setattr(R, "DEVICE_CHUNK_ELEMENTS", chunk)
    biggest = [0]
    mm = torch.matmul

    def spy(a, b, *args, **kw):
        r = mm(a, b, *args, **kw)
        if r.shape[-1] == T_:                        # a block of scores
            biggest[0] = max(biggest[0], r.numel())
        return r
    monkeypatch.setattr(torch, "matmul", spy)
    o = R.IMPLS["attention"]({"is_causal": causal, "scale": 0.2}, (q, k, v, None), q.shape)
    g = AG.reference_grad(q, k, v, do, 0.2, causal)
    assert 0 < biggest[0] <= chunk < B * H * T_ * T_
    assert torch.allclose(o, whole_o, rtol=1e-13, atol=1e-15)
    for a, b in zip(g, whole_g):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-14)


@gpu
@pytest.mark.parametrize("dtype,use_ds", [(torch.float32, True), (torch.float32, False), (torch.bfloat16, False)])
@pytest.mark.parametrize("T_", [96, 352, 1000])
def test_causal_pairing_keeps_every_bit(monkeypatch, dtype, use_ds, T_):
    """A causal launch pairs block i with block n - 1 - i in one program (attention_bwd.pairs): the
    gradients have the same bits as one block per program, for the stored and the recompute schedule,
    odd and even block counts, with and without the forward's log sum exp; full masks are unchanged."""
    from truestar.compiler import attention_bwd as AB
    q, k, v, do = (t.to(dtype).cuda() for t in _qkvd((2, 3, T_, 64), seed=T_))
    for causal in (True, False):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal).contiguous()
        lse = torch.logsumexp((q.double() @ k.double().transpose(-1, -2)) * 0.125 + (
            torch.full((T_, T_), -math.inf, device="cuda", dtype=torch.float64).triu(1) if causal else 0), -1).float()
        for kw in ({}, {"lse": lse}):
            monkeypatch.setattr(AB, "PAIR", False)
            one = AB._triton(q, k, v, o, do, 0.125, causal, False, use_ds=use_ds, **kw)
            monkeypatch.setattr(AB, "PAIR", True)
            assert AB.pairs(causal) == causal
            two = AB._triton(q, k, v, o, do, 0.125, causal, False, use_ds=use_ds, **kw)
            assert torch.equal(one, two), (causal, kw.keys())
    want = reference_grad(*(t.double().cpu() for t in (q, k, v, do)), 0.125, True)
    got = AB._triton(q, k, v, F.scaled_dot_product_attention(q, k, v, is_causal=True).contiguous(), do, 0.125, True,
                     False, use_ds=use_ds)
    bar = 2e-6 if dtype == torch.float32 else 2e-2
    for a, b in zip(got.cpu(), want):
        assert _rel(a, b) < bar


@gpu
def test_smem_cache_avoids_repeated_device_property_reads():
    """The shared memory lookup is cached after the first call per device."""
    from truestar.compiler.attention_bwd import _SMEM_CACHE
    _SMEM_CACHE.clear()
    B, H, T, D = 1, 2, 64, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    do = torch.randn_like(o)
    scale = 1.0 / math.sqrt(D)
    dq1, dk1, dv1 = attention_grad(q, k, v, o, do, scale=scale, causal=True)
    assert 0 in _SMEM_CACHE, "smem should be cached after first call"
    smem = _SMEM_CACHE[0]
    assert smem > 0
    dq2, dk2, dv2 = attention_grad(q, k, v, o, do, scale=scale, causal=True)
    assert torch.equal(dq1, dq2)
    assert torch.equal(dk1, dk2)
    assert torch.equal(dv1, dv2)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_d128_tiles_give_same_bits_as_the_old_larger_tiles(dtype):
    """The 64 x 32 / 32 x 64 tiles for 16 bit head dim 128 give the same bits as the 128 x 32 /
    32 x 128 tiles they replace: both step along the sequence in blocks of 32."""
    from truestar.compiler.attention_bwd import _triton
    B, H, T, D = 4, 8, 1024, 128
    q, k, v, do = (torch.randn(B, H, T, D, device="cuda", dtype=dtype) for _ in range(4))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    scale = 1.0 / math.sqrt(D)
    got = _triton(q, k, v, o, do, scale, True, False)
    old_cfg = {"q": (128, 32, 8), "kv": (32, 128, 8), "rowstats": (64, 64, 4)}
    old = _triton(q, k, v, o, do, scale, True, False, cfg=old_cfg, num_stages=1)
    assert torch.equal(got, old)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_d128_tiles_non_causal_and_odd_seq(dtype):
    """Non causal case and a sequence length not a multiple of 64: the new D128 tiles
    give the same bits as the old larger tiles (ATTN review finding)."""
    from truestar.compiler.attention_bwd import _triton
    B, H, T, D = 2, 4, 97, 128
    q, k, v, do = (torch.randn(B, H, T, D, device="cuda", dtype=dtype) for _ in range(4))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    scale = 1.0 / math.sqrt(D)
    got = _triton(q, k, v, o, do, scale, False, False)
    old_cfg = {"q": (128, 32, 8), "kv": (32, 128, 8), "rowstats": (64, 64, 4)}
    old = _triton(q, k, v, o, do, scale, False, False, cfg=old_cfg, num_stages=1)
    assert torch.equal(got, old)


# where the poison goes, and the gradient rows that must not depend on it (gradient index 0 = dq, 1 = dk,
# 2 = dv); the row o gets from a poisoned input is NaN, the rest of o comes from the clean inputs
_POISON = {
    "last_key_inf_value_nan": (lambda q, k, v, do: (k[:, :, -1].fill_(float("inf")), v[:, :, -1].fill_(float("nan"))),
                               -1, [(0, slice(0, -1))]),
    "first_query_nan": (lambda q, k, v, do: q[:, :, 0].fill_(float("nan")), 0, [(1, slice(1, None)), (2, slice(1, None))]),
    "first_grad_row_nan": (lambda q, k, v, do: do[:, :, 0].fill_(float("nan")), None,
                           [(0, slice(1, None)), (1, slice(1, None))]),
}


@gpu
@pytest.mark.parametrize("use_ds", [True, False])
@pytest.mark.parametrize("T", [128, 97])
@pytest.mark.parametrize("case", sorted(_POISON))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_d128_causal_masked_positions_do_not_leak_nan(dtype, case, T, use_ds):
    """Inf or NaN that the causal mask hides from some rows must leave those rows' gradients finite
    and bit for bit the gradients of clean inputs: a masked pair adds an exact 0, never 0 * NaN.
    Recorded, not cleared: a NaN row of do still reaches dv of the keys it cannot see inside a diagonal
    tile (dv = p^T do, and zeroing do there would hide a NaN dv where the pair is visible)."""
    from truestar.compiler.attention_bwd import _triton
    B, H, D = 2, 4, 128
    g = torch.Generator(device="cuda").manual_seed(42)
    clean = [torch.randn(B, H, T, D, device="cuda", dtype=dtype, generator=g) for _ in range(4)]
    poisoned = [t.clone() for t in clean]
    put, orow, must = _POISON[case]
    put(*poisoned)
    o = F.scaled_dot_product_attention(*clean[:3], is_causal=True)
    o_bad = o.clone()
    if orow is not None:
        o_bad[:, :, orow] = float("nan")
    scale = 1.0 / math.sqrt(D)
    q, k, v, do = clean
    ref = _triton(q, k, v, o, do, scale, True, False, use_ds=use_ds)
    q, k, v, do = poisoned
    got = _triton(q, k, v, o_bad, do, scale, True, False, use_ds=use_ds)
    for gi, rows in must:
        name = "dq dk dv".split()[gi]
        assert torch.isfinite(got[gi][:, :, rows]).all(), f"{case}: non finite {name} rows leaked"
        assert torch.equal(got[gi][:, :, rows], ref[gi][:, :, rows]), f"{case}: {name} rows changed bits"


class _GQA(nn.Module):
    def __init__(self, causal=True):
        super().__init__()
        self.causal = causal

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal, enable_gqa=True)


@pytest.mark.parametrize("causal", [False, True])
def test_grouped_query_attention_is_kept_whole_and_matches_the_lowering(causal, monkeypatch):
    """The importer's grouped query form (k and v of size 1 on a head group dim, ir/importer.py
    _gqa_grouped) gets the fused backward: k and v are expanded to q's shape and the node is kept
    whole, so no softmax and no [.., T, T] value is in the gradient program. Before (PLAN_06 M9) it
    was lowered to its parts. Its float64 gradients equal the lowering's and torch.autograd's."""
    shapes = [(2, 4, 9, 4), (2, 2, 9, 4), (2, 2, 9, 4)]
    _, g = _grad_prog(_GQA(causal), shapes)
    ops = g.op_counts()
    assert ops.get("attention_grad") == 1 and ops.get("attention") == 1 and "softmax" not in ops
    monkeypatch.setattr("truestar.ir.attention_grad.ENABLED", False)
    _, g0 = _grad_prog(_GQA(causal), shapes)
    assert "attention_grad" not in g0.op_counts() and "softmax" in g0.op_counts()
    gen = torch.Generator().manual_seed(5)
    xs = [torch.randn(s, generator=gen, dtype=torch.float64) for s in shapes]
    a = ir.run(g, *xs)
    b = ir.run(g0, *xs)
    leaves = [t.clone().requires_grad_() for t in xs]
    o = F.scaled_dot_product_attention(*leaves, is_causal=causal, enable_gqa=True)
    want = torch.autograd.grad(o, leaves, torch.ones_like(o))
    assert [tuple(t.shape) for t in a[-3:]] == [tuple(s) for s in shapes]
    for x, y, w in zip(a[-3:], b[-3:], want):
        assert torch.allclose(x, y, rtol=1e-12, atol=1e-13)
        assert torch.allclose(x, w, rtol=1e-12, atol=1e-13)


class _GQADecoder(nn.Module):
    def __init__(self, d=64, heads=4, kv=2, vocab=64):
        super().__init__()
        self.h, self.kv, self.hd = heads, kv, d // heads
        self.emb = nn.Embedding(vocab, d)
        self.norm = nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv * self.hd, bias=False)
        self.v = nn.Linear(d, kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        b, t, d = x.shape
        h = self.norm(x)
        q = self.q(h).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k(h).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.v(h).view(b, t, self.kv, self.hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, t, d))
        return self.head(x)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_compiled_train_step_with_grouped_query_attention(device):
    """A grouped query attention decoder trains with the fused backward (one attention_grad) and its
    compiled steps pass the float64 first call checks and follow torch float64."""
    from truestar.train.compiled import CompiledTrainStep
    torch.manual_seed(0)
    m = _GQADecoder().eval()
    idx = torch.randint(0, 64, (4, 40))
    prog = ir.import_module(copy.deepcopy(m), (idx,))
    step = T.build_train_step(prog, T.CausalLM(), T.SGD(0.1, momentum=0.9), params=m)
    ops = step.program.op_counts()
    assert ops.get("attention_grad") == 1 and "softmax" not in ops
    cs = CompiledTrainStep(step, device, "float32")
    x = idx.to(device)
    losses = [float(cs(x, x, lr=0.1)[0]) for _ in range(3)]
    ref = copy.deepcopy(m).double()
    opt = torch.optim.SGD(ref.parameters(), lr=0.1, momentum=0.9)
    want = []
    for _ in range(3):
        out = ref(idx)
        loss = F.cross_entropy(out[:, :-1].reshape(-1, 64), idx[:, 1:].reshape(-1))
        want.append(float(loss))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert max(abs(a - b) / abs(b) for a, b in zip(losses, want)) < 1e-5
