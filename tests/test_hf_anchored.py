"""The anchored decode of imported hybrids: sampler logits equal the trainer's bitwise (truestar.ir.hf_cache
in decode mode "trainer", truestar.linattn.anchored, docs/LINEAR_ATTENTION.md section 15).

A hybrid or SSM decoder imported with ``import_decoder(..., decode="trainer")`` runs every recurrent
layer as ``linear_attention_anchored``: the cache keeps the state at the last chunk boundary, the
inputs since it (the tail) and their number. Compiled on ``CompiledExecutor(policy_invariant=True)``
(``CachedDecoder.compile(..., policy_invariant=True)``), the prefill and step programs then give every
sampled token's logits bitwise equal to the trainer's whole sequence forward of the same model (the
imported forward without a cache, one ``linear_attention`` per layer), across chunk boundaries.

* float64 reference: the anchored programs equal transformers' own cached forward under 1e-10, and the
  tail lengths count the tokens since the last boundary.
* ``anchored_call``: the CPU chunked form against the float64 definition, the new tail exact; on CUDA
  token by token pieces bitwise the whole sequence call.
* CUDA, compiled, policy invariant: Qwen3 Next, Qwen3.5, Mamba 2 (and the other cached families that
  decode on CUDA) sampled logits == trainer logits in raw bits, prompts shorter and longer than a chunk.
* TS1875: a policy invariant compile of a decoder imported in decode mode "fast" is refused.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import ir, testing_hf  # noqa: E402
from truestar.ir import hf_cache  # noqa: E402
from truestar.ir.core import UnsupportedOpError  # noqa: E402
from truestar.linattn import anchored as AN  # noqa: E402
from truestar.linattn import linear_attention  # noqa: E402

CACHED = sorted(testing_hf.cached_families())
CUDA = torch.cuda.is_available()
NEW = 12
pytestmark = pytest.mark.skipif(not CACHED, reason="needs a transformers with the SSD and Gated DeltaNet module "
                                                    "functions (5.x)")
# the three families the RL sampler work names first, then every other cached family that decodes on CUDA
HYBRIDS = [n for n in ("qwen3_next", "qwen3_5", "mamba2") if n in CACHED]
CUDA_FAMILIES = [n for n in CACHED if n not in testing_hf.LOWERED_CUDA_GAPS
                 and n not in testing_hf.LOWERED_CUDA_DECODE_GAPS]


def same(a, b):
    """Raw bit equality (no tolerance; a signed zero or one ulp differs)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    iv = {torch.float32: torch.int32, torch.float64: torch.int64, torch.bfloat16: torch.int16,
          torch.float16: torch.int16}[a.dtype]
    return torch.equal(a.contiguous().view(iv), b.contiguous().view(iv))


_IMPORTS = {}


def _imports(name, dtype=torch.float32):
    """(model, trainer program, anchored cached decoder) of ``name`` in ``dtype``, once per session."""
    key = (name, dtype)
    if key not in _IMPORTS:
        model = testing_hf.build_cached(name, dtype)
        ids = testing_hf._ids(2, seq=6, seed=3)
        dec = hf_cache.import_decoder(model, ids, name=name, decode="trainer")
        train = hf_cache.import_trainer(model, ids, name) if dtype != torch.float64 else None
        _IMPORTS[key] = (model, train, dec)
    return _IMPORTS[key]


# ----------------------------------------------------------------------------- float64 reference


@pytest.mark.parametrize("name", CACHED)
def test_anchored_programs_equal_transformers_cached_forward_in_float64(name):
    """Prompt 7, then 12 single tokens (the boundary at 16 is crossed inside the decode): every logit
    under 1e-10 of transformers' cached forward; the slots carry each recurrent layer's tail and
    count, the count is the number of tokens since the last boundary, and the programs hold the
    anchored op and no plain state op."""
    model, _, dec = _imports(name, torch.float64)
    assert dec.decode == "trainer"
    kinds = [s.kind for s in dec.slots]
    assert kinds.count("tail") == kinds.count("count") == kinds.count("recurrent") > 0
    for prog in (dec.prefill, dec.step):
        ops = [n.op for n in prog.nodes]
        assert "linear_attention_anchored" in ops and "linear_attention_state" not in ops, name
    ids = testing_hf._ids(3, seq=7 + NEW, seed=5)
    kw = (lambda a, z: {"position_ids": torch.arange(a, z).unsqueeze(0).expand(3, -1)}) \
        if hf_cache.takes_positions(model) else (lambda a, z: {})
    with torch.no_grad(), ir.reference.exact_float32_casts():
        # the cache by the keyword the forward takes (one that takes ``past_key_values`` ignores ``cache=``)
        key = hf_cache.cache_keyword(model)
        out = model(input_ids=ids[:, :7], use_cache=True, **kw(0, 7))
        cache = hf_cache.output_cache(out)
        want = [out.logits]
        for t in range(7, ids.shape[1] - 1):
            out = model(input_ids=ids[:, t:t + 1], use_cache=True, **{key: cache}, **kw(t, t + 1))
            want.append(out.logits)
    logits, states = dec.run_prefill(ids[:, :7])
    got = [logits]
    counts = [s for s, k in zip(states, kinds) if k == "count"]
    assert all(c.dtype == torch.int32 and c.tolist() == [7] * 3 for c in counts)
    for t in range(7, ids.shape[1] - 1):
        logits, states = dec.run_step(ids[:, t:t + 1], states)
        got.append(logits)
        counts = [s for s, k in zip(states, kinds) if k == "count"]
        assert all(c.tolist() == [(t + 1) % 16] * 3 for c in counts), (t, [c.tolist() for c in counts])
    for g, w in zip(got, want):
        scale = w.abs().max().item() or 1.0
        assert (g.double() - w.double()).abs().max().item() / scale < 1e-10, name


def test_a_fast_import_refuses_a_policy_invariant_compile_with_ts1875():
    name = HYBRIDS[0] if HYBRIDS else CACHED[0]
    model = testing_hf.build_cached(name, torch.float64)
    dec = hf_cache.import_decoder(model, testing_hf._ids(2, seq=6, seed=3), name=name, decode="fast")
    assert dec.decode == "fast" and not any(s.kind == "tail" for s in dec.slots)
    with pytest.raises(UnsupportedOpError, match="TS1875"):
        dec.compile("cpu", "float32", policy_invariant=True)


# ----------------------------------------------------------------------------- anchored_call


def _inputs(B, T, H, dk, dv, rule, decay, seed, device="cpu", dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)

    def r(*s):
        return torch.randn(*s, generator=g, dtype=torch.float64)
    q, k = r(B, T, H, dk) * 0.3, r(B, T, H, dk) * 0.3
    k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-3) if rule == "delta" else k
    v = r(B, T, H, dv)
    gg = None if decay == "none" else (-torch.rand(B, T, H, generator=g, dtype=torch.float64) - 0.05 if decay == "scalar"
                                       else -torch.rand(B, T, H, dk, generator=g, dtype=torch.float64) * 0.3)
    beta = torch.rand(B, T, H, generator=g, dtype=torch.float64) if rule == "delta" else None
    return [None if x is None else x.to(device, dtype) for x in (q, k, v, gg, beta)]


def _empty(B, H, dk, dv, device, sd=torch.float32):
    C, TW = AN.tail_shape(dk, dv)
    return (torch.zeros(B, H, dk, dv, dtype=sd, device=device), torch.zeros(B, H, C, TW, dtype=sd, device=device),
            torch.zeros(B, dtype=torch.int32, device=device))


@pytest.mark.parametrize("rule,decay", [("add", "scalar"), ("delta", "scalar"), ("delta", "channel"), ("add", "none")])
def test_anchored_call_pieces_match_the_float64_definition_on_the_cpu(rule, decay):
    """Pieces of 5, 1, 13, 1, 9 tokens (two boundaries crossed): each piece's outputs within the op's
    tolerance of the whole sequence's float64 recurrence; the tail holds exactly the inputs since the
    last boundary and the count is their number."""
    B, H, dk, dv = 2, 3, 8, 6
    q, k, v, g, beta = _inputs(B, 29, H, dk, dv, rule, decay, seed=1)
    from truestar.linattn import recurrent
    want, _ = recurrent(q, k, v, g, beta, rule=rule, scale=0.5)
    sb, tail, n = _empty(B, H, dk, dv, "cpu")
    a = 0
    for piece in (5, 1, 13, 1, 9):
        sl = [None if x is None else x[:, a:a + piece] for x in (q, k, v, g, beta)]
        o, sb, tail, n = AN.anchored_call(*sl, sb, tail, n, rule=rule, scale=0.5)
        assert (o.double() - want[:, a:a + piece]).abs().max().item() < 1e-4
        a += piece
        assert n.tolist() == [a % 16] * B
        assert torch.equal(tail[:, :, :a % 16, :dk].transpose(1, 2), q[:, a - a % 16:a])
        assert not tail[:, :, a % 16:].any()


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("rule,decay", [("add", "scalar"), ("delta", "scalar"), ("delta", "channel"), ("add", "none")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("pieces", [(7, 1, 1, 9, 1, 15, 6), (15, 1, 15, 1, 1, 7)])   # the second ends calls on boundaries
def test_anchored_call_pieces_are_bitwise_the_whole_sequence_call_on_cuda(rule, decay, dtype, pieces):
    B, H, dk, dv = 3, 2, 64, 32
    q, k, v, g, beta = _inputs(B, sum(pieces), H, dk, dv, rule, decay, seed=2, device="cuda", dtype=dtype)
    whole = linear_attention(q, k, v, g, beta, rule=rule, scale=0.25, deterministic=True, impl="triton", passes=1)
    sb, tail, n = _empty(B, H, dk, dv, "cuda")
    a = 0
    for piece in pieces:
        sl = [None if x is None else x[:, a:a + piece] for x in (q, k, v, g, beta)]
        o, sb, tail, n = AN.anchored_call(*sl, sb, tail, n, rule=rule, scale=0.25, deterministic=True)
        assert same(o, whole[:, a:a + piece]), (piece, a)
        a += piece


# ----------------------------------------------------------------------------- CUDA: sampler == trainer


def sampler_and_trainer_logits(name, prompt, new, batch=3, seed=5, dtype=torch.float32):
    """(sampled token logits [B, new, V] from the anchored prefill and steps, the trainer's logits at the
    same positions, the tokens) on CUDA, both compiled on CompiledExecutor(policy_invariant=True)."""
    from truestar.compiler import CompiledExecutor
    model, train, dec = _imports(name)
    exdt = {torch.float32: "float32", torch.bfloat16: "bfloat16"}[dtype]
    dec = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots, decode=dec.decode)
    dec.compile("cuda", exdt, policy_invariant=True)
    trainer = CompiledExecutor("cuda", exdt, policy_invariant=True).prepare(train)
    ids = testing_hf._ids(batch, seq=prompt, seed=seed).cuda()
    toks, got = dec.generate(ids, new, return_logits=True)
    want = trainer([toks[:, :-1]])[0][:, prompt - 1:]
    return got, want, toks


# Qwen3.5 / Qwen3 Next attention (2026-12-01): these imported programs run their attention as matmul,
# softmax and matmul kernels (no fused attention launch), and the softmax's row sum was a tl.sum whose
# tree followed the row length (a trainer row of T keys, a step row of S keys), so after a prompt of 7
# the steps from KV length 16 lost the bits (was a strict xfail, ATTENTION_GAPS). A policy invariant
# executor now compiles every row reduction sum order free (compiler/lower.py Options.kernel_mode).


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("prompt", [7, 20])
@pytest.mark.parametrize("name", CUDA_FAMILIES)
def test_sampled_logits_are_bitwise_the_trainers_on_cuda(name, prompt):
    """Greedy decode of 12 tokens from prompts of 7 and 20 (the boundaries at 16 and 32 fall inside the
    prefill or the decode): every sampled token's logits, and so its logprob, raw bit equal to the
    trainer's whole sequence forward over the sampled sequence."""
    got, want, _ = sampler_and_trainer_logits(name, prompt, NEW)
    assert got.shape == want.shape
    bad = [i for i in range(NEW) if not same(got[:, i], want[:, i])]
    assert not bad, (name, prompt, bad, (got.double() - want.double()).abs().max().item())
    lp_s = torch.log_softmax(got.double(), -1)
    lp_t = torch.log_softmax(want.double(), -1)
    assert same(lp_s, lp_t)


@pytest.mark.skipif(not CUDA or "mamba2" not in CACHED, reason="needs CUDA and the Mamba 2 module functions")
def test_rl_bitwise_demo_hybrid_row_samples_with_the_trainers_logprobs():
    """scripts/rl_bitwise_demo.py --hybrid: temperature sampling from the anchored decoder, every sampled
    token's logprob raw bit equal to the trainer's."""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "scripts", "rl_bitwise_demo.py")
    spec = importlib.util.spec_from_file_location("rl_bitwise_demo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.hybrid_rows(["mamba2"], prompts=(7,), new=10)
    assert rows and all(e == n for e, n in rows.values()), rows
