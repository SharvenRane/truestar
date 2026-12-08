"""Speculate then certify (truestar.specdec.certified_greedy, docs/SPEC_DECODE.md): a fast path
guesses, the exact path certifies a window in one call, refused rows are rolled back. Tokens, logits
and the KV cache must be bitwise those of plain exact greedy decoding."""

import copy
import os
import sys
import types

import pytest
import torch

from truestar import specdec as SD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import llama_paged_decode as P  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
CAP = 80
FILL = 3.25          # cache rows past the prompt start as this, so a missed rollback shows


def model(seed, layers=2, dim=64):
    torch.manual_seed(seed)
    c = P.Cfg(vocab=64, dim=dim, heads=4, kv_heads=2, head_dim=dim // 4, layers=layers, ffn=2 * dim, block=16)
    m = P.Llama(c).eval()
    with torch.no_grad():   # larger weights so greedy tokens vary (exercise the cache)
        for blk in m.blocks:
            for lin in (blk.q, blk.k, blk.v, blk.o, blk.gate, blk.up, blk.down):
                lin.weight.mul_(3.0)
    return m


def cache(m, device="cpu", dtype=torch.float64):
    k = torch.full((m.c.layers, 1, m.c.kv_heads, CAP, m.c.head_dim), FILL, device=device, dtype=dtype)
    return k, k.clone() - 1.0


def one_row(m, dtype=torch.float64, inplace=False):
    """A row invariant exact step on the CPU: a call over T rows is T one row calls (eager PyTorch
    is not row invariant even in float64, tests/test_specdec.py)."""
    m = copy.deepcopy(m).to(dtype)

    def step(ids, pos, kc, vc):
        outs = []
        k1, v1 = kc, vc
        with torch.no_grad():
            for r in range(ids.shape[1]):
                lg, k1, v1 = m.dense_step(ids[:, r:r + 1], pos[r:r + 1], k1, v1)
                outs.append(lg)
        if inplace:
            kc.copy_(k1)
            vc.copy_(v1)
            k1, v1 = kc, vc
        return torch.cat(outs, 1), k1, v1
    return step


def noisy(m, scale, seed=7, inplace=False):
    """A fast path: the same model with its weights nudged, in float32 (it guesses right often, not
    always). ``scale`` 0 is the model itself in float32."""
    f = copy.deepcopy(m)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in f.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale * p.abs().mean())
    f = f.float()

    def step(ids, pos, kc, vc):
        with torch.no_grad():
            lg, k1, v1 = f.dense_step(ids, pos, kc.float(), vc.float())
        k1, v1 = k1.to(kc.dtype), v1.to(vc.dtype)     # every row rounded through float32
        if inplace:      # an in place step writes its own rows only (a compiled step's index_copy)
            kc[:, :, :, pos] = k1[:, :, :, pos]
            vc[:, :, :, pos] = v1[:, :, :, pos]
            return lg.to(kc.dtype), kc, vc
        return lg.to(kc.dtype), k1, v1
    return step


def reference(exact, prompt, steps, m):
    """Plain one row exact greedy decoding with the cache and the logits of each emitted token."""
    kc, vc = cache(m)
    t0 = prompt.shape[1]
    lg, kc, vc = exact(prompt, torch.arange(t0), kc, vc)
    toks, rows = [lg[:, -1].argmax(-1)], [lg[:, -1]]
    for s in range(1, steps):
        lg, kc, vc = exact(toks[-1][:, None], torch.arange(t0 + s - 1, t0 + s), kc, vc)
        toks.append(lg[:, -1].argmax(-1))
        rows.append(lg[:, -1])
    return torch.stack(toks, 1), kc, vc, torch.stack(rows, 1)


def table_rope(m):
    """Rotary cos and sin read from float64 rounded tables by position (no cos op in the program)."""
    f = torch.arange(CAP, dtype=torch.float64)[:, None] * m.inv_freq.double()[None, :]
    e = torch.cat((f, f), -1)
    m.register_buffer("rope_cos", e.cos().float())
    m.register_buffer("rope_sin", e.sin().float())

    def rope(self, pos):         # pos [T] (dense step) or [B, T] (paged step)
        cos = self.rope_cos.index_select(0, pos.reshape(-1)).reshape(pos.shape + (-1,))
        sin = self.rope_sin.index_select(0, pos.reshape(-1)).reshape(pos.shape + (-1,))
        return (cos[:, None], sin[:, None]) if pos.dim() == 2 else (cos, sin)
    m.rope = types.MethodType(rope, m)
    return m


PROMPT = torch.randint(0, 64, (1, 9), generator=torch.Generator().manual_seed(4))


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("window", [1, 2, 4, 7])
@pytest.mark.parametrize("scale", [0.0, 0.08, 5.0])
def test_tokens_logits_and_cache_are_exact_greedy(window, scale, inplace):
    m = model(0)
    exact = one_row(m, inplace=inplace)
    ref_t, ref_k, ref_v, ref_l = reference(one_row(m), PROMPT, 37, m)
    toks, kc, vc, st, lg = SD.certified_greedy(noisy(m, scale, inplace=inplace), exact, PROMPT, 37, window,
                                               *cache(m), logits=True)
    assert torch.equal(toks, ref_t)
    assert torch.equal(lg, ref_l)
    assert torch.equal(kc, ref_k) and torch.equal(vc, ref_v)
    assert st.fast_calls == st.proposed and st.accepted <= st.proposed
    if window == 1:
        assert st.proposed == 0 and st.exact_calls == 37


def test_a_wrong_fast_path_is_rolled_back_and_costs_only_speed():
    m = model(0)
    st = SD.certified_greedy(noisy(m, 5.0), one_row(m), PROMPT, 40, 6, *cache(m))[3]
    assert st.rejected_windows > 0 and st.rows_rolled_back > 0 and st.agreement < 0.5


def test_an_exact_fast_path_is_accepted_everywhere():
    m = model(0)
    st = SD.certified_greedy(one_row(m), one_row(m), PROMPT, 41, 5, *cache(m))[3]
    assert st.agreement == 1.0 and st.rejected_windows == 0 and st.windows == 8      # 1 + 8 windows of 5 tokens


def test_rows_past_the_last_token_keep_their_contents():
    """The cache contract: rows [T0 + steps - 1, S) are untouched, also when the last window ends early."""
    m = model(0)
    k0, v0 = cache(m)
    _, kc, vc, _ = SD.certified_greedy(noisy(m, 0.08), one_row(m), PROMPT, 20, 8, k0.clone(), v0.clone())
    end = PROMPT.shape[1] + 20 - 1
    assert torch.equal(kc[:, :, :, end:], k0[:, :, :, end:]) and torch.equal(vc[:, :, :, end:], v0[:, :, :, end:])
    assert not torch.equal(kc[:, :, :, end - 1], k0[:, :, :, end - 1])


def test_check_refuses_a_row_variant_exact_step_ts705():
    m = model(0)
    inner = one_row(m)

    def skewed(ids, pos, kc, vc):        # rounding that follows the row count
        lg, kc, vc = inner(ids, pos, kc, vc)
        return lg + 1e-9 * ids.shape[1], kc, vc
    with pytest.raises(ValueError, match="TS705"):
        SD.certified_greedy(noisy(m, 0.0), skewed, PROMPT, 10, 4, *cache(m), check=True)
    toks = SD.certified_greedy(noisy(m, 0.0), inner, PROMPT, 10, 4, *cache(m), check=True)[0]
    assert toks.shape == (1, 10)


def test_refusals():
    m = model(0)
    with pytest.raises(ValueError, match="TS023"):
        SD.certified_greedy(one_row(m), one_row(m), PROMPT.repeat(2, 1), 5, 2, *cache(m))
    with pytest.raises(ValueError, match="TS023"):
        SD.certified_greedy(one_row(m), one_row(m), PROMPT, 5, 0, *cache(m))
    with pytest.raises(ValueError, match="TS023"):
        SD.certified_greedy(one_row(m), one_row(m), PROMPT, CAP, 2, *cache(m))


@pytest.mark.slow
@gpu
def test_compiled_same_bits_exact_with_a_fast_compile():
    """GPU: the exact path compiled same_bits, the fast path compiled with TF32 and no determinism;
    tokens, logits and cache equal the same_bits one row greedy decoding."""
    from truestar.compiler import compile_program
    m = table_rope(model(0, layers=3))      # same_bits has no round once cos (TS1092): angles as a table
    ir, _ = P.import_steps(m, capacity=CAP)
    ex = compile_program(ir, "cuda", "float32", same_bits=True)
    fa = compile_program(ir, "cuda", "float32", deterministic=False, allow_tf32=True)
    exact = lambda ids, pos, kc, vc: ex([ids, pos, kc, vc])     # noqa: E731
    fast = lambda ids, pos, kc, vc: fa([ids, pos, kc, vc])      # noqa: E731
    p = PROMPT.cuda()
    kc0, vc0 = cache(m, "cuda", torch.float32)
    r = SD.check_rows(exact, p, kc0.clone(), vc0.clone(), rows=6)
    assert r.invariant
    kc, vc = kc0.clone(), vc0.clone()
    lg, kc, vc = exact(p, torch.arange(9, device="cuda"), kc, vc)
    toks, rows = [lg[:, -1].argmax(-1)], [lg[:, -1]]
    for s in range(1, 48):
        lg, kc, vc = exact(toks[-1][:, None], torch.arange(8 + s, 9 + s, device="cuda"), kc, vc)
        toks.append(lg[:, -1].argmax(-1))
        rows.append(lg[:, -1])
    ref_t, ref_l = torch.stack(toks, 1), torch.stack(rows, 1)
    for w in (2, 4, 6):
        t, k1, v1, st, l1 = SD.certified_greedy(fast, exact, p, 48, w, kc0.clone(), vc0.clone(), logits=True)
        assert torch.equal(t, ref_t) and torch.equal(l1, ref_l)
        assert torch.equal(k1, kc) and torch.equal(v1, vc)


def test_every_exact_call_after_the_prefill_has_window_rows():
    """Fixed shapes (one CUDA graph per path): the last window runs past ``steps`` instead of shrinking,
    and what it adds past the end is dropped and rolled back."""
    m = model(0)
    seen = []
    inner = one_row(m)

    def exact(ids, pos, kc, vc):
        seen.append(ids.shape[1])
        return inner(ids, pos, kc, vc)
    ref_t, ref_k, ref_v, _ = reference(one_row(m), PROMPT, 23, m)
    toks, kc, vc, st = SD.certified_greedy(noisy(m, 0.08), exact, PROMPT, 23, 5, *cache(m))
    assert seen[0] == PROMPT.shape[1] and set(seen[1:]) == {5}
    assert torch.equal(toks, ref_t) and torch.equal(kc, ref_k) and torch.equal(vc, ref_v)
