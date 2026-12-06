"""Anchored decode (truestar.linattn.anchored): outputs and states bitwise the whole sequence call's.

docs/LINEAR_ATTENTION.md section 14. The trainer's log probabilities come from one
``linear_attention`` call over the whole sequence; the sampler decodes the same sequence in pieces
(a prompt, single tokens, multi token pieces). These tests demand bit equality, not closeness, for
every split, both rules, the three decay kinds, float32 / bfloat16 / float16 inputs, strict and
TF32 dots, and rows of one batch at different positions; and they show that a planted change of the
summation order (chunks anchored one token off, or the one step kernel) is caught.
"""

from __future__ import annotations

import pytest
import torch

from truestar import linattn as LA
from truestar.linattn import anchored as AN
from truestar.linattn import op
from truestar.linattn import triton_kernels as TK
from truestar.linattn.reference import LinAttnError, recurrent

CUDA = LA.available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")

CASES = [(r, kd) for r in ("add", "delta") for kd in ("none", "scalar", "channel")]
SPLITS = {
    "7+1s": [7] + [1] * 33,
    "16+1s": [16] + [1] * 24,
    "1s": [1] * 40,
    "5+20+1s": [5, 20] + [1] * 15,
    "3+16+13+1+7": [3, 16, 13, 1, 7],
}


def make(B, T, H, dk, dv, rule, kind, *, dtype=torch.float32, gscale=1.0, seed=0, s0=False):
    gen = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    q = f(B, T, H, dk) * dk ** -0.5
    k = torch.nn.functional.normalize(f(B, T, H, dk), dim=-1)
    v = f(B, T, H, dv)
    g = None
    if kind == "scalar":
        g = -torch.rand(B, T, H, generator=gen, dtype=torch.float64) * gscale
    elif kind == "channel":
        g = -torch.rand(B, T, H, dk, generator=gen, dtype=torch.float64) * gscale
    beta = torch.sigmoid(f(B, T, H)) if rule == "delta" else None
    init = f(B, H, dk, dv) * 0.1 if s0 else None
    mv = lambda x, d=dtype: None if x is None else x.to(device="cuda", dtype=d)  # noqa: E731
    return mv(q), mv(k), mv(v), mv(g, torch.float32), mv(beta, torch.float32), mv(init, torch.float32)


def bits(x):
    """The raw bits: torch.equal on these also tells -0.0 from 0.0."""
    return x.contiguous().view({4: torch.int32, 2: torch.int16}[x.element_size()])


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))


def whole(q, k, v, g, beta, rule, s0=None, upto=None, tf32=False):
    sl = lambda x: None if x is None else x[:, :upto]  # noqa: E731
    return LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, initial_state=s0, impl="triton",
                               passes=1, allow_tf32=tf32, output_final_state=True)


def decode(q, k, v, g, beta, rule, kind, pieces, s0=None, tf32=False, boundaries=None):
    B, T, H, dk = q.shape
    st = AN.AnchoredState(B, H, dk, v.shape[-1], rule=rule, decay=kind, device="cuda", initial_state=s0,
                          allow_tf32=tf32)
    outs, pos = [], 0
    for n in pieces:
        sl = lambda x: None if x is None else x[:, pos:pos + n]  # noqa: E731
        outs.append(AN.anchored_step(st, sl(q), sl(k), sl(v), sl(g), sl(beta)))
        pos += n
        if boundaries is not None:
            boundaries.append((pos // st.chunk * st.chunk, st.S.clone()))
    return torch.cat(outs, 1), st


@needs_cuda
@pytest.mark.parametrize("rule,kind", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_anchored_decode_is_bitwise_the_whole_sequence_for_every_split(rule, kind, dtype):
    AN.reset()
    q, k, v, g, beta, s0 = make(3, 40, 2, 32, 24, rule, kind, dtype=dtype, s0=True)
    o_all, s_all = whole(q, k, v, g, beta, rule, s0)
    for name, pieces in SPLITS.items():
        assert sum(pieces) == 40
        bnd = []
        o, st = decode(q, k, v, g, beta, rule, kind, pieces, s0=s0, boundaries=bnd)
        assert same(o, o_all), (name, (o.double() - o_all.double()).abs().max().item())
        assert same(AN.anchored_final_state(st), s_all), name
        for upto, S in bnd:      # every boundary state is the whole call's final state of that prefix
            if upto:
                assert same(S, whole(q, k, v, g, beta, rule, s0, upto)[1]), (name, upto)
    assert st.last["impl"] == "triton anchored"


@needs_cuda
@pytest.mark.parametrize("rule,kind", CASES)
def test_anchored_decode_at_real_widths_and_tf32(rule, kind):
    # Gated DeltaNet and Mamba 2 widths, strong decays (down to -13 per step), TF32 dots as well
    AN.reset()
    for dk, dv, tf32 in ((128, 128, False), (128, 128, True), (64, 64, True), (256, 64, False)):
        if kind == "channel" and dk > 128:
            continue
        q, k, v, g, beta, _ = make(2, 37, 3, dk, dv, rule, kind, gscale=13.0, seed=dk + tf32)
        o_all, s_all = whole(q, k, v, g, beta, rule, tf32=tf32)
        o, st = decode(q, k, v, g, beta, rule, kind, [5, 20] + [1] * 12, tf32=tf32)
        assert same(o, o_all) and same(AN.anchored_final_state(st), s_all), (dk, dv, tf32)


@needs_cuda
@pytest.mark.parametrize("rule,kind", [("delta", "scalar"), ("add", "channel"), ("add", "none")])
def test_rows_at_different_positions_decode_together_bitwise(rule, kind):
    # row 0 has seen 3 tokens, row 1 has seen 21, row 2 has seen 16; one batch of single tokens
    # and then a piece of 9 tokens: each row equals its own whole sequence call
    AN.reset()
    q, k, v, g, beta, s0 = make(3, 60, 2, 32, 32, rule, kind, s0=True)
    seen = [3, 21, 16]
    sts = []
    for b, n in enumerate(seen):
        sl = lambda x: None if x is None else x[b:b + 1]  # noqa: E731
        st = AN.AnchoredState(1, 2, 32, 32, rule=rule, decay=kind, device="cuda", initial_state=sl(s0))
        AN.anchored_step(st, *(None if x is None else x[b:b + 1, :n] for x in (q, k, v, g, beta)))
        sts.append(st)
    st = AN.AnchoredState.cat(sts)
    got = [[] for _ in seen]
    for piece in [1, 1, 1, 9, 1]:
        ins = []
        for x in (q, k, v, g, beta):
            ins.append(None if x is None else torch.stack([x[b, n:n + piece] for b, n in enumerate(seen)]))
        o = AN.anchored_step(st, *ins)
        for b in range(3):
            got[b].append(o[b:b + 1])
        seen = [n + piece for n in seen]
    for b, n in enumerate(seen):
        sl = lambda x: None if x is None else x[b:b + 1]  # noqa: E731
        o_all, s_all = whole(sl(q), sl(k), sl(v), sl(g), sl(beta), rule, sl(s0), n)
        assert same(torch.cat(got[b], 1), o_all[:, n - 13:]), b
    fs = AN.anchored_final_state(st)
    for b, n in enumerate(seen):
        sl = lambda x: None if x is None else x[b:b + 1]  # noqa: E731
        assert same(fs[b:b + 1], whole(sl(q), sl(k), sl(v), sl(g), sl(beta), rule, sl(s0), n)[1]), b
    # regrouping the batch (a row alone, rows reordered) keeps every row's bits
    alone = st.select([2])
    mixed = st.select([2, 0, 1])
    a = AN.anchored_step(alone, *(None if x is None else x[2:3, 59:60] for x in (q, k, v, g, beta)))
    r = AN.anchored_step(mixed, *(None if x is None else x[[2, 0, 1], 59:60] for x in (q, k, v, g, beta)))
    assert same(a, r[0:1])


@needs_cuda
@pytest.mark.parametrize("rule,kind", [("delta", "scalar"), ("add", "channel")])
def test_planted_reorders_break_the_equality(rule, kind, monkeypatch):
    # the bit check is not vacuous: chunks anchored one token later (a left pad of one token), or
    # the one step kernel, sum in another order and differ from the whole call, while every one of
    # them agrees with float64
    q, k, v, g, beta, _ = make(2, 40, 2, 32, 32, rule, kind)
    o_all, _ = whole(q, k, v, g, beta, rule)
    o_ok, _ = decode(q, k, v, g, beta, rule, kind, [7] + [1] * 33)
    assert same(o_ok, o_all)
    # planted 1: the anchor moved by one token (the first token decoded alone as its own chunk)
    st = AN.AnchoredState(2, 2, 32, 32, rule=rule, decay=kind, device="cuda")
    o1 = AN.anchored_step(st, *(None if x is None else x[:, :1] for x in (q, k, v, g, beta)))
    st.ns[st.cur].zero_()                       # drop the token from the tail: its chunk starts at 1
    st.S.copy_(LA.linear_attention(*(None if x is None else x[:, :1] for x in (q, k, v, g, beta)), rule=rule,
                                   impl="triton", output_final_state=True)[1])
    rest = AN.anchored_step(st, *(None if x is None else x[:, 1:] for x in (q, k, v, g, beta)))
    o_shift = torch.cat([o1, rest], 1)
    # planted 2: the one step kernel, token by token
    monkeypatch.setattr(TK, "STEP_MAX_T", 1)
    S, outs = None, []
    for t in range(40):
        sl = lambda x: None if x is None else x[:, t:t + 1]  # noqa: E731
        o, S = LA.linear_attention(sl(q), sl(k), sl(v), sl(g), sl(beta), rule=rule, initial_state=S,
                                   output_final_state=True)
        outs.append(o)
    o_step = torch.cat(outs, 1)
    o64, _ = recurrent(*(None if x is None else x.double() for x in (q, k, v, g, beta)), rule=rule)
    scale = o64.abs().max().item()
    for name, o in (("shifted anchor", o_shift), ("step kernel", o_step)):
        assert (o.double() - o64).abs().max().item() < 1e-5 * scale, name
        assert not same(o, o_all), f"{name} gave the whole call's bits: the check would not see a reorder"


@needs_cuda
def test_anchored_first_call_is_checked_against_float64_and_a_planted_error_is_caught(monkeypatch):
    AN.reset()
    q, k, v, g, beta, s0 = make(2, 20, 2, 16, 16, "delta", "scalar", s0=True)
    st = AN.AnchoredState(2, 2, 16, 16, rule="delta", decay="scalar", device="cuda", initial_state=s0)
    AN.anchored_step(st, q[:, :18], k[:, :18], v[:, :18], g[:, :18], beta[:, :18])
    assert st.last["checked"] and st.last["errors"]["o"] < 1e-5 and st.last["errors"]["boundary_state"] < 1e-5
    AN.anchored_step(st, q[:, 18:19], k[:, 18:19], v[:, 18:19], g[:, 18:19], beta[:, 18:19])
    assert st.last["checked"]
    AN.anchored_step(st, q[:, 19:], k[:, 19:], v[:, 19:], g[:, 19:], beta[:, 19:])
    assert not st.last["checked"]                     # same signature: checked once
    # a planted error of 1e-3 of the largest output in one element is caught (TS1060)
    real = TK._launch

    def broken(*a, **kw):
        o, s = real(*a, **kw)
        o.view(-1)[0] += 1e-3 * o.abs().max()
        return o, s
    AN.reset()
    monkeypatch.setattr(TK, "_launch", broken)
    st2 = AN.AnchoredState(2, 2, 16, 16, rule="delta", decay="scalar", device="cuda", initial_state=s0)
    with pytest.raises(LA.LinAttnMismatchError, match="TS1060"):
        AN.anchored_step(st2, q[:, :5], k[:, :5], v[:, :5], g[:, :5], beta[:, :5])


@needs_cuda
def test_anchored_refusals():
    q, k, v, g, beta, _ = make(2, 4, 2, 16, 16, "delta", "scalar")
    st = AN.AnchoredState(2, 2, 16, 16, rule="delta", decay="scalar", device="cuda")
    with pytest.raises(LinAttnError, match="TS1061"):
        AN.anchored_step(st, q, k, v, None, beta)                     # decay kind differs
    with pytest.raises(LinAttnError, match="TS1061"):
        AN.anchored_step(st, q[:1], k[:1], v[:1], g[:1], beta[:1])    # batch differs
    with pytest.raises(LinAttnError, match="TS1061"):
        AN.anchored_step(st, q.requires_grad_(), k, v, g, beta)       # no backward


def test_anchored_refused_off_cuda():
    with pytest.raises(LinAttnError, match="TS1061"):
        AN.AnchoredState(1, 1, 4, 4, rule="add", decay="none", device="cpu")


@needs_cuda
@pytest.mark.parametrize("T", [7, 1])
def test_falcon_h1_strong_decays_pass_the_float64_check(T):
    # Falcon H1's default SSD layer (state width 256, value width 8, 128 heads; here 16 heads):
    # per head log decays per step from -1.1 to -193. Before the float64 running sums the kernel's
    # final state was 1.2e-4 off float64 (its own first call check refused, TS1060): two sums of the
    # same steps taken along different branches of the scan tree differed by ulps of about 1000.
    op.reset()
    gen = torch.Generator().manual_seed(3)
    B, H, dk, dv = 3, 16, 256, 8
    A = torch.exp(torch.linspace(0.0, 4.85, H, dtype=torch.float64))              # 1 .. 128
    dt = torch.nn.functional.softplus(torch.randn(B, T, H, generator=gen, dtype=torch.float64)) + 0.3
    g = -(dt * A).clamp(1.1, 193.0)
    f = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    q, k, v = f(B, T, H, dk) * 0.01, f(B, T, H, dk) * 0.01, f(B, T, H, dv) * 0.02
    s0 = f(B, H, dk, dv) * 1e-4 if T == 1 else None
    c = lambda x: None if x is None else x.float().cuda()  # noqa: E731
    o, S = LA.linear_attention(c(q), c(k), c(v), c(g), rule="add", initial_state=c(s0), output_final_state=True)
    last = LA.last_call()
    assert last["impl"] == "triton" and last["checked"]
    assert last["errors"]["o"] < 1e-5 and last["errors"]["final_state"] < 1e-5, last["errors"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_the_bit_comparison_refuses_one_ulp_and_a_signed_zero(dtype):
    # every bitwise claim in this file goes through same(): no tolerance, no fallback. A one ulp change
    # of a single element, and -0.0 against 0.0, are both refused
    x = torch.linspace(0.5, 3, 101, dtype=torch.float64).to(dtype)
    assert same(x, x.clone())
    y = x.clone()
    bits(y)[37] += 1                # the next representable value: one ulp
    assert y[37] != x[37]
    assert not torch.equal(bits(x), bits(y)) and not same(x, y)
    z = torch.zeros(3, dtype=dtype)
    assert not same(z, -z)
