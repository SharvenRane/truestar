"""The linear attention decode modes (truestar.linattn.op.decode_mode, LinAttnDecoder).

* "fast" (the default since 2026-12-01): a one token call from a state runs the one step kernel on
  CUDA (the chunked form on the CPU). It must be deterministic and batch invariant: a bitwise repeat,
  and a row alone equal to the same row inside batches of 2, 5 and 8 at different positions, compared
  as raw bits, both rules, the three decay kinds, float32 / bfloat16 / float16.
* "trainer": LinAttnDecoder runs the anchored decode, bitwise the whole sequence call, and the fast
  mode is not (the flag routes).
"""

from __future__ import annotations

import pytest
import torch

import truestar
from truestar import linattn as LA
from truestar.linattn import op
from truestar.linattn import triton_kernels as TK
from truestar.linattn.reference import LinAttnError, recurrent

CUDA = LA.available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])
CASES = [(r, kd) for r in ("add", "delta") for kd in ("none", "scalar", "channel")]
DTYPES = [torch.float32, torch.bfloat16, torch.float16]


def bits(x):
    return x.contiguous().view({8: torch.int64, 4: torch.int32, 2: torch.int16}[x.element_size()])


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(bits(a), bits(b))


def make(B, T, H, dk, dv, rule, kind, dtype, device, seed=0):
    gen = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)  # noqa: E731
    q = f(B, T, H, dk) * dk ** -0.5
    k = torch.nn.functional.normalize(f(B, T, H, dk), dim=-1)
    v = f(B, T, H, dv)
    g = None
    if kind == "scalar":
        g = -torch.rand(B, T, H, generator=gen, dtype=torch.float64)
    elif kind == "channel":
        g = -torch.rand(B, T, H, dk, generator=gen, dtype=torch.float64)
    beta = torch.sigmoid(f(B, T, H)) if rule == "delta" else None
    s0 = f(B, H, dk, dv) * 0.1
    mv = lambda x, d=dtype: None if x is None else x.to(device=device, dtype=d)  # noqa: E731
    return mv(q), mv(k), mv(v), mv(g, torch.float32), mv(beta, torch.float32), mv(s0, torch.float32)


def test_decode_mode_resolution_and_refusal():
    assert op.decode_mode() == "fast" and op.decode_mode("trainer") == "trainer"
    with truestar.options(linattn_decode="trainer"):
        assert op.decode_mode() == "trainer" and op.decode_mode("fast") == "fast"
    assert op.decode_mode() == "fast"
    with pytest.raises(LinAttnError, match="TS1061"):
        op.decode_mode("sometimes")
    assert TK.STEP_MAX_T == 1      # the step kernel is the default decode (0 before 2026-12-01)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rule,kind", CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_fast_decode_is_bitwise_repeatable_and_batch_invariant(device, rule, kind, dtype):
    dk, dv, H = 32, 24, 3
    row = make(1, 1, H, dk, dv, rule, kind, dtype, device, seed=1)
    o1, S1 = LA.linear_attention(*row[:5], rule=rule, initial_state=row[5], output_final_state=True)
    if device == "cuda":
        assert LA.last_call()["config"].get("STEP") == 1
    o2, S2 = LA.linear_attention(*row[:5], rule=rule, initial_state=row[5], output_final_state=True)
    assert same(o1, o2) and same(S1, S2), "not a bitwise repeat"
    for B in (2, 5, 8):
        for pos in sorted({0, B // 2, B - 1}):
            batch = list(make(B, 1, H, dk, dv, rule, kind, dtype, device, seed=10 + B))
            for i, x in enumerate(row):
                if x is not None:
                    batch[i][pos] = x[0]
            o, S = LA.linear_attention(*batch[:5], rule=rule, initial_state=batch[5], output_final_state=True)
            assert same(o[pos:pos + 1], o1) and same(S[pos:pos + 1], S1), (B, pos)


@pytest.mark.skipif(not CUDA, reason="needs CUDA and Triton")
@pytest.mark.parametrize("rule,kind", [("delta", "scalar"), ("add", "channel"), ("add", "none")])
def test_trainer_mode_is_the_whole_call_bitwise_and_fast_mode_is_not(rule, kind):
    q, k, v, g, beta, _ = make(2, 40, 2, 32, 32, rule, kind, torch.float32, "cuda", seed=5)
    o_all, s_all = LA.linear_attention(q, k, v, g, beta, rule=rule, impl="triton", passes=1, output_final_state=True)
    pieces = [7] + [1] * 33

    def run(**kw):
        dec = LA.LinAttnDecoder(2, 2, 32, 32, rule=rule, decay=kind, device="cuda", **kw)
        outs, pos = [], 0
        for n in pieces:
            sl = lambda x: None if x is None else x[:, pos:pos + n]  # noqa: E731
            outs.append(dec.step(sl(q), sl(k), sl(v), sl(g), sl(beta)))
            pos += n
        return dec, torch.cat(outs, 1)

    with truestar.options(linattn_decode="trainer"):
        dec_t, o_t = run()
    assert dec_t.mode == "trainer" and same(o_t, o_all) and same(dec_t.final_state(), s_all)
    dec_k, o_k = run(mode="trainer")                   # the keyword routes the same way
    assert same(o_k, o_all)
    dec_f, o_f = run()                                 # the default: fast
    assert dec_f.mode == "fast" and LA.last_call()["config"].get("STEP") == 1
    assert not same(o_f, o_all), "the fast decode gave the whole call's bits: the routing test would be vacuous"
    o64, _ = recurrent(*(None if x is None else x.double() for x in (q, k, v, g, beta)), rule=rule)
    assert (o_f.double() - o64).abs().max().item() < 1e-5 * o64.abs().max().item()
