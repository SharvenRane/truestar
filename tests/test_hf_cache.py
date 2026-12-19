"""Generation with a cache for imported hybrid and SSM decoders (truestar.ir.hf_cache,
docs/LINEAR_ATTENTION.md section 13).

The Mamba 2 SSD and Gated DeltaNet families of testing_hf.LOWERED_2026 (small configs, random
weights, nothing downloaded) are imported as a prefill program and a one token step program whose
inputs and outputs are the tensors of transformers' cache: the convolution state and the recurrent
state of each SSD or Gated DeltaNet layer and the keys and values of each attention layer.

* float64: the reference of the two programs against transformers' own cached forward (the prompt,
  then one token at a time), logits and every state, under 1e-10, at a batch, a prompt length and
  positions the import did not see.
* float32, compiled: greedy decoding equals transformers' cached ``generate`` token for token, the
  logits agree to float32 rounding, and two runs give the same bits.
* Tests that prove the tests can fail: a zeroed recurrent state, a zeroed convolution state and
  stale keys each move the logits far above the bar.
"""

import os

import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import ir, testing_hf  # noqa: E402
from truestar.ir import hf_cache, hf_linattn  # noqa: E402
from truestar.ir.core import UnsupportedOpError  # noqa: E402

LOWERED = sorted(testing_hf.lowered_families())
# the lowered families plus Qwen3 Next (testing_hf.CACHED_2026): every family decoded here
CACHED = sorted(testing_hf.cached_families())
CUDA = torch.cuda.is_available()
PROMPT, NEW = 7, 12
pytestmark = pytest.mark.skipif(not CACHED, reason="needs a transformers with the SSD and Gated DeltaNet module "
                                                    "functions (5.x)")


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def _model(name, dtype=torch.float32):
    return testing_hf.build_cached(name, dtype)


_DECODERS = {}
STALE = {}      # measured effect of each stale state, printed by the last test


def _decoder(name):
    """The float64 import of ``name`` (prefill and step programs), once per session."""
    if name not in _DECODERS:
        m64 = _model(name, torch.float64)
        _DECODERS[name] = (m64, hf_cache.import_decoder(m64, testing_hf._ids(2, seq=6, seed=3), name=name))
    return _DECODERS[name]


def _transformers_cached(model, ids, prompt):
    """transformers' own cached forward, called as ``generate`` calls it (position ids when the
    forward takes them, no mask): the prompt, then one token per call. Returns the logits of every
    call and the cache's tensors after every call."""
    def kw(start, stop):
        if not hf_cache.takes_positions(model):
            return {}
        return {"position_ids": torch.arange(start, stop).unsqueeze(0).expand(ids.shape[0], -1)}
    # the cache goes in by the keyword the forward takes and comes out of the field the release names:
    # a forward that takes ``past_key_values`` or ``cache_params`` puts ``cache=`` into its ``**kwargs``
    # and ignores it, which would decode every token without the cache
    key = hf_cache.cache_keyword(model)
    logits, states = [], []
    with torch.no_grad():
        out = model(input_ids=ids[:, :prompt], use_cache=True, **kw(0, prompt))
        cache = hf_cache.output_cache(out)
        logits.append(out.logits)
        states.append([t.clone() for t in hf_cache.read_cache(cache)[1]])
        for t in range(prompt, ids.shape[1]):
            out = model(input_ids=ids[:, t:t + 1], use_cache=True, **{key: cache}, **kw(t, t + 1))
            logits.append(out.logits)
            states.append([s.clone() for s in hf_cache.read_cache(cache)[1]])
    return logits, states


# ----------------------------------------------------------------------------- float64


# plain attention decoders (KV cache only): the same two programs, as a check that the cached import
# is not special to the recurrent layers
ATTENTION = [n for n in ("llama", "gpt2", "qwen3")
             if n in testing_hf.MODELS or n in testing_hf.available(testing_hf.MODELS_2026)]


@pytest.mark.parametrize("name", CACHED)
def test_prefill_and_step_programs_match_transformers_cached_forward_in_float64(name):
    """Batch 3 and a prompt of 5 (the import saw batch 2 and 6 tokens), then 6 single token steps
    from the states: logits and every state tensor against transformers' cache, in float64."""
    _check_float64(name)


@pytest.mark.parametrize("name", ATTENTION)
def test_plain_attention_decoders_import_with_their_kv_cache(name):
    """Llama, GPT 2 and Qwen3 (no recurrent layer): the prefill and step programs carry the keys and
    values of every layer, the KV length symbolic, and match transformers' cached forward."""
    dec = _check_float64(name)
    assert {s.kind for s in dec.slots} == {"keys", "values"} and "S" in dec.step.symbols


def _check_float64(name):
    m64, dec = _decoder(name)
    ids = testing_hf._ids(3, seq=11, seed=5)
    with ir.reference.exact_float32_casts():
        want_logits, want_states = _transformers_cached(m64, ids, 5)
    logits, states = dec.run_prefill(ids[:, :5])
    got_logits, got_states = [logits], [states]
    for t in range(5, ids.shape[1]):
        logits, states = dec.run_step(ids[:, t:t + 1], states)
        got_logits.append(logits)
        got_states.append(states)
    assert len(dec.slots) == len(want_states[0]) > 0
    for call, (g, w) in enumerate(zip(got_logits, want_logits)):
        assert g.shape == w.shape
        assert _rel(g, w) < 1e-10, (name, call, _rel(g, w))
    for call, (gs, ws) in enumerate(zip(got_states, want_states)):
        for slot, g, w in zip(dec.slots, gs, ws):
            assert g.shape == w.shape, (name, call, slot.name)
            assert _rel(g, w) < 1e-10, (name, call, slot.name, _rel(g, w))
    return dec


@pytest.mark.parametrize("name", CACHED)
def test_each_recurrent_layer_is_one_state_op_in_both_programs(name):
    """Every SSD or Gated DeltaNet layer is one causal_conv_state op and one linear_attention_state
    op in the prefill program and in the step program (the one token functions are lowered too, and
    no conv1d, pad or state copy of the plain chain is left), each layer has its recurrent and
    convolution state among the slots, and the step program's KV length is symbolic."""
    m64, dec = _decoder(name)
    layers = len(hf_linattn.lowerable(m64))
    for prog in (dec.prefill, dec.step):
        counts = prog.op_counts()
        assert counts.get("linear_attention_state") == layers > 0
        assert counts.get("causal_conv_state") == layers
        assert "linear_attention" not in counts and "conv2d" not in counts
    kinds = [s.kind for s in dec.slots]
    assert kinds.count("recurrent") == kinds.count("conv") == layers
    assert set(dec.prefill.symbols) == {"B", "T"}
    assert set(dec.step.symbols) == ({"B", "S"} if "keys" in kinds else {"B"})


@pytest.mark.parametrize("name", CACHED)
@pytest.mark.parametrize("kind", ["recurrent", "conv", "keys"])
def test_a_stale_state_moves_the_logits_far_above_the_bar(name, kind):
    """The comparison above can fail: a step from a zeroed recurrent state, a zeroed convolution
    state or zeroed keys differs from transformers by at least 100 times the 1e-10 bar. The
    recurrent states of the Falcon H1, Zamba 2 and Bamba test models move the next logits least
    (2.0e-8, 1.6e-7 and 1.8e-7: their SSD layers write little into the residual stream), which
    is why the test above also compares every state tensor itself; every other case is above
    4e-5 (the last test prints them)."""
    m64, dec = _decoder(name)
    if kind not in [s.kind for s in dec.slots]:
        pytest.skip(f"{name} has no {kind} state")
    ids = testing_hf._ids(3, seq=8, seed=5)
    with ir.reference.exact_float32_casts():
        want, _ = _transformers_cached(m64, ids, 7)
    _, states = dec.run_prefill(ids[:, :7])
    logits, _ = dec.run_step(ids[:, 7:8], states)
    assert _rel(logits, want[1]) < 1e-10
    broken = [torch.zeros_like(t) if s.kind == kind else t for s, t in zip(dec.slots, states)]
    logits, _ = dec.run_step(ids[:, 7:8], broken)
    STALE[(name, kind)] = _rel(logits, want[1])
    assert _rel(logits, want[1]) > 1e-8, (name, kind, _rel(logits, want[1]))


@pytest.mark.parametrize("name", CACHED)
def test_reference_decode_matches_transformers_generate_in_float64(name):
    """The whole loop against ``generate`` itself (which builds its own inputs for the model):
    equal tokens and the logits of every new token under 1e-10 in float64."""
    m64, dec = _decoder(name)
    ids = testing_hf._ids(2, seq=5, seed=8)
    with ir.reference.exact_float32_casts():
        want, want_logits = _generate(m64, ids, 6)
    got, got_logits = dec.generate(ids, 6, return_logits=True)
    assert torch.equal(got, want)
    assert _rel(got_logits, want_logits) < 1e-10, (name, _rel(got_logits, want_logits))


# ----------------------------------------------------------------------------- float32, compiled


def _generate(model, ids, new):
    """transformers' greedy ``generate`` with its cache, no end of sequence stop. Returns the tokens
    and the logits each new token was chosen from."""
    cfg = transformers.GenerationConfig(max_new_tokens=new, do_sample=False, use_cache=True, pad_token_id=0)
    # the test configs keep an end of sequence id, at which generate would stop a row and pad it
    model.generation_config.eos_token_id = model.config.eos_token_id = None
    with torch.no_grad():
        # the mask is given, all ones: without it generate masks every prompt token equal to the pad id
        out = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg, output_logits=True,
                             return_dict_in_generate=True)
    return out.sequences, torch.stack(list(out.logits), dim=1)


def _decode_check(name, device):
    m64, dec = _decoder(name)
    model = _model(name).to(device)
    compiled = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots).compile(device, "float32")
    ids = testing_hf._ids(3, seq=PROMPT, seed=5).to(device)
    want, want_logits = _generate(model, ids, NEW)
    got, got_logits = compiled.generate(ids, NEW, return_logits=True)
    assert want.shape == (3, PROMPT + NEW)
    err = (got_logits.double() - want_logits.double()).abs().max().item()
    top = want_logits.double().topk(2, dim=-1).values
    gap = (top[..., 0] - top[..., 1]).min().item()
    # equal tokens is a real check only when the closest pair of logits is further apart than the error
    assert gap > 4 * err, (name, gap, err)
    assert torch.equal(got.cpu(), want.cpu()), (name, got.cpu(), want.cpu())
    assert _rel(got_logits, want_logits) < 1e-4, (name, _rel(got_logits, want_logits))
    # bitwise deterministic: a second decode gives the same tokens and the same logit bits
    again, again_logits = compiled.generate(ids, NEW, return_logits=True)
    assert torch.equal(again, got) and torch.equal(again_logits, got_logits)
    # a row decoded alone gives the tokens it gives in the batch (the step program at batch 1)
    alone = compiled.generate(ids[1:2], NEW)
    assert torch.equal(alone, got[1:2])
    for which, cp in compiled.compiled.items():
        assert not cp.report.fallbacks, (which, [f["ops"] for f in cp.report.fallbacks])
    return compiled


@pytest.mark.parametrize("name", CACHED)
def test_prefill_and_step_programs_have_the_weights_dtype(name):
    """The step program's own dtype is its weights' (float64 here), as the prefill's is, though
    its state inputs may be float32 (Falcon H1 and Mamba 2 keep the SSM state in float32): before,
    the Falcon H1 step program was taken as float32 and every float64 value in it compiled as a
    float64 island (falcon_h1_step:%mul_7)."""
    from truestar.compiler.lower import nominal_float
    _, dec = _decoder(name)
    assert nominal_float(dec.prefill) == torch.float64
    assert nominal_float(dec.step) == torch.float64


@pytest.mark.parametrize("name", CACHED)
def test_compiled_cpu_decode_equals_transformers_cached_generate_token_for_token(name):
    _decode_check(name, "cpu")


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("name", CACHED)
def test_compiled_cuda_decode_equals_transformers_cached_generate_token_for_token(name):
    if name in testing_hf.LOWERED_CUDA_GAPS:      # refused loudly by the kernel's own check, never a quiet result
        from truestar.compiler.runtime import ProgramMismatchError
        _, dec = _decoder(name)
        compiled = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots).compile("cuda", "float32")
        with pytest.raises(ProgramMismatchError, match="TS1060"):
            compiled.generate(testing_hf._ids(3, seq=PROMPT, seed=5).cuda(), NEW)
        return
    if name in testing_hf.LOWERED_CUDA_DECODE_GAPS:   # the step program's own check refuses, loudly
        from truestar.compiler.runtime import ProgramMismatchError
        _, dec = _decoder(name)
        compiled = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots).compile("cuda", "float32")
        with pytest.raises(ProgramMismatchError, match="does not match its float64 reference"):
            compiled.generate(testing_hf._ids(3, seq=PROMPT, seed=5).cuda(), NEW)
        return
    _decode_check(name, "cuda")


# ----------------------------------------------------------------------------- the lowered functions


def _ssd_inputs(T, seed=0, groups=1):
    g = torch.Generator().manual_seed(seed)
    B, H, P, N = 2, 4, 3, 5
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    return dict(x=r(B, T, H, P), dt=r(B, T, H), A=-torch.rand(H, generator=g, dtype=torch.float64) - 0.1,
                Bm=r(B, T, groups, N), C=r(B, T, groups, N), D=r(H), dt_bias=r(H), state=r(B, H, P, N))


@pytest.mark.skipif("mamba2" not in LOWERED, reason="needs transformers' Mamba 2 module functions (5.x)")
@pytest.mark.parametrize("groups", [1, 2])
def test_ssd_lowerings_with_a_state_equal_transformers_functions(groups):
    """``mamba2_chunk_scan`` with an initial state and the final state, and the one token
    ``mamba2_selective_state_update`` (which writes the state in place), against the lowerings in
    float64: outputs and states, with the state transpose and the grouped B and C."""
    from transformers.models.mamba2 import modeling_mamba2 as M

    i = _ssd_inputs(6, groups=groups)
    with ir.reference.exact_float32_casts():
        want, want_state = M.mamba2_chunk_scan(i["x"], i["dt"], i["A"], i["Bm"], i["C"], chunk_size=4, D=i["D"],
                                               dt_bias=i["dt_bias"], initial_states=i["state"], dt_softplus=True,
                                               return_final_states=True)
        got, got_state = hf_linattn.ssd_chunk_scan(i["x"], i["dt"], i["A"], i["Bm"], i["C"], chunk_size=4, D=i["D"],
                                                   dt_bias=i["dt_bias"], initial_states=i["state"],
                                                   dt_softplus=True, return_final_states=True)
        assert got_state.shape == want_state.shape == i["state"].shape
        assert _rel(got, want) < 1e-12 and _rel(got_state, want_state) < 1e-12
        # no initial state, the final state asked for (the prompt of a cached generation)
        want, want_state = M.mamba2_chunk_scan(i["x"], i["dt"], i["A"], i["Bm"], i["C"], chunk_size=4,
                                               dt_softplus=True, return_final_states=True)
        got, got_state = hf_linattn.ssd_chunk_scan(i["x"], i["dt"], i["A"], i["Bm"], i["C"], chunk_size=4,
                                                   dt_softplus=True, return_final_states=True)
        assert _rel(got, want) < 1e-12 and _rel(got_state, want_state) < 1e-12

        # one token, as the layers call it: dt and A one value per head, expanded
        i = _ssd_inputs(1, seed=1, groups=groups)
        B, _, H, P = i["x"].shape
        N = i["state"].shape[-1]
        args = (i["x"][:, 0], i["dt"][:, 0, :, None].expand(-1, -1, P), i["A"][:, None, None].expand(-1, P, N),
                i["Bm"][:, 0], i["C"][:, 0], i["D"][:, None].expand(-1, P))
        kw = dict(dt_bias=i["dt_bias"][:, None].expand(-1, P), dt_softplus=True)
        s_want, s_got = i["state"].clone(), i["state"].clone()
        want = M.mamba2_selective_state_update(s_want, *args, **kw)
        got = hf_linattn.ssd_state_update(s_got, *args, **kw)
    assert got.shape == want.shape == (B, H, P)
    assert _rel(got, want) < 1e-12
    assert _rel(s_got, s_want) < 1e-12 and not torch.equal(s_got, i["state"])     # written in place, like theirs


@pytest.mark.skipif("qwen3_5" not in LOWERED, reason="needs transformers' Qwen3.5 module functions (5.x)")
def test_gated_delta_lowerings_with_a_state_equal_transformers_functions():
    """The chunked and the token by token Gated DeltaNet functions with an initial state and the
    final state against the lowerings in float64 (2 key heads shared by 4 value heads)."""
    import inspect

    from transformers.models.qwen3_5 import modeling_qwen3_5 as Q

    # a release whose layer repeats each key head for its value heads (5.20 does) calls the functions
    # with equal head counts, and they take only that; later functions repeat them (repeat_interleave)
    grouped = "repeat_interleave" not in inspect.getsource(Q.Qwen3_5GatedDeltaNet.forward)
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    for T, theirs, ours in ((6, Q.torch_chunk_gated_delta_rule, hf_linattn.gdn_chunk),
                            (1, Q.torch_recurrent_gated_delta_rule, hf_linattn.gdn_step),
                            (3, Q.torch_recurrent_gated_delta_rule, hf_linattn.gdn_step)):
        q, k, v = r(2, T, 2, 5), r(2, T, 2, 5), r(2, T, 4, 3)
        decay = -torch.rand(2, T, 4, generator=g, dtype=torch.float64)
        beta, state = torch.sigmoid(r(2, T, 4)), r(2, 4, 5, 3)
        for s0 in (state, None):
            kw = dict(g=decay, beta=beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)
            with ir.reference.exact_float32_casts():
                want, want_state = (theirs(q, k, v, **kw) if grouped else
                                    theirs(q.repeat_interleave(2, dim=2), k.repeat_interleave(2, dim=2), v, **kw))
                got, got_state = ours(q, k, v, **kw)
            assert _rel(got, want) < 1e-12 and _rel(got_state, want_state) < 1e-12, (T, s0 is None)
    # the final state is returned only when asked for, as in transformers
    assert hf_linattn.gdn_chunk(q, k, v, g=decay, beta=beta, initial_state=state)[1] is None


def test_kimi_delta_lowerings_with_a_state_equal_transformers_functions():
    """Row 05-21: the chunked and the token by token Kimi Delta Attention functions (one log decay per
    key channel) with an initial state and the final state against the lowerings in float64. Before,
    the chunked lowering refused any state (TS1150) and the token by token one was not lowered."""
    K = pytest.importorskip("transformers.models.kimi_linear.modeling_kimi_linear")
    if not hasattr(K, "recurrent_kimi_delta_attention"):
        pytest.skip("needs transformers' token by token Kimi Delta function (5.24 or later)")
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    for T, theirs, ours, kw0 in ((6, K.chunk_kimi_delta_attention, hf_linattn.kda_chunk, {"chunk_size": 4}),
                                 (1, K.recurrent_kimi_delta_attention, hf_linattn.kda_step, {}),
                                 (3, K.recurrent_kimi_delta_attention, hf_linattn.kda_step, {})):
        q, k, v = r(2, T, 3, 4), r(2, T, 3, 4), r(2, T, 3, 5)
        decay = -torch.rand(2, T, 3, 4, generator=g, dtype=torch.float64) * 2     # per key channel
        beta, state = torch.sigmoid(r(2, T, 3)), r(2, 3, 4, 5)
        for s0 in (state, None):
            kw = dict(g=decay, beta=beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)
            with ir.reference.exact_float32_casts():
                want, want_state = theirs(q, k, v, **kw0, **kw)
                got, got_state = ours(q, k, v, **kw)
            assert _rel(got, want) < 1e-12 and _rel(got_state, want_state) < 1e-12, (T, s0 is None)
    # the final state is returned only when asked for, as in transformers
    assert hf_linattn.kda_chunk(q, k, v, g=decay, beta=beta, initial_state=state)[1] is None
    # a wrong state would show: the planted zero state moves the output far above the bar
    with ir.reference.exact_float32_casts():
        want, _ = K.recurrent_kimi_delta_attention(q, k, v, g=decay, beta=beta, initial_state=state,
                                                   output_final_state=True)
        stale, _ = hf_linattn.kda_step(q, k, v, g=decay, beta=beta, initial_state=torch.zeros_like(state),
                                       output_final_state=True)
    assert _rel(stale, want) > 1e-3


def test_a_one_token_update_with_another_decay_layout_is_refused_with_ts1150():
    """The one token SSD lowering reads one log decay per head from dt and A expanded over the
    channels; an A of another rank cannot be that and is refused, never mis mapped."""
    x = torch.randn(1, 2, 4)
    with pytest.raises(UnsupportedOpError) as info:
        hf_linattn.ssd_state_update(torch.zeros(1, 2, 4, 3), x, torch.rand(1, 2, 4), -torch.ones(2),
                                    torch.randn(1, 1, 3), torch.randn(1, 1, 3))
    assert info.value.code == "TS1150"


# ----------------------------------------------------------------------------- refusals and limits


def test_a_cache_layer_that_holds_more_than_tensors_is_refused_with_ts1150():
    """A sliding window layer counts the tokens it has dropped: that is state the tensor slots do
    not carry, so a cache with one is refused by name instead of imported without it."""
    from transformers.cache_utils import Cache, DynamicLayer, DynamicSlidingWindowLayer

    layer = DynamicLayer()
    layer.update(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, 4))
    slots, tensors = hf_cache.read_cache(Cache(layers=[layer]))
    assert [s.name for s in slots] == ["keys0", "values0"] and len(tensors) == 2
    sliding = DynamicSlidingWindowLayer(sliding_window=4)
    sliding.update(torch.zeros(1, 2, 3, 4), torch.zeros(1, 2, 3, 4))
    with pytest.raises(UnsupportedOpError) as info:
        hf_cache.read_cache(Cache(layers=[layer, sliding]))
    assert info.value.code == "TS1150" and "DynamicSlidingWindowLayer" in str(info.value)


def test_import_decoder_refuses_an_example_prompt_no_longer_than_the_convolution_state():
    """The prefill program covers prompts of at least the convolution state (4 tokens here): the
    cache pads a shorter prompt in a Python branch. The example must be longer, and says so."""
    if "mamba2" not in LOWERED:
        pytest.skip("needs a transformers with the Mamba 2 module function (5.x)")
    m64, dec = _decoder("mamba2")
    assert dec.prefill.symbols["T"][0] == 4
    with pytest.raises(ValueError, match="longer than the model's convolution state"):
        hf_cache.import_decoder(m64, testing_hf._ids(2, seq=4, seed=3))
    with pytest.raises(ValueError, match="at least 2"):
        hf_cache.import_decoder(m64, testing_hf._ids(1, seq=6, seed=3))


def test_the_export_patches_are_undone():
    """``repeat_kv``, the scan and convolution functions and the cache's convolution update are
    replaced during the two exports only."""
    if "qwen3_5" not in LOWERED:
        pytest.skip("needs a transformers with the Qwen3.5 module functions (5.x)")
    import sys
    from transformers.cache_utils import LinearAttentionLayer
    from transformers.integrations import sdpa_attention

    m64, _ = _decoder("qwen3_5")
    mod = sys.modules[type(m64.model.layers[0].linear_attn).__module__]

    def now():
        return (sdpa_attention.repeat_kv, LinearAttentionLayer.update_conv_state,
                *[getattr(mod, f) for f in (hf_linattn.GDN_FN, hf_linattn.GDN_STEP_FN, hf_linattn.CONV_FN,
                                            hf_linattn.CONV_STEP_FN)])
    before = now()
    hf_cache.import_decoder(m64, testing_hf._ids(2, seq=6, seed=4))
    assert now() == before and hf_linattn.pending_updates() == 0
    x = torch.randn(2, 2, 5, 4)
    assert torch.equal(hf_cache._repeat_kv(x, 3), sdpa_attention.repeat_kv(x, 3))


# ----------------------------------------------------------------------------- a real checkpoint (opt in)

CHECKPOINT = os.environ.get("TRUESTAR_FALCON_H1_TINY", "")


@pytest.mark.skipif(not os.path.isdir(CHECKPOINT), reason="set TRUESTAR_FALCON_H1_TINY to a local folder of "
                    "tiiuae/Falcon-H1-Tiny-90M-Instruct (182 MB; the tests download nothing)")
def test_real_falcon_h1_tiny_checkpoint_decodes_like_transformers():
    """The 24 layer hybrid checkpoint (an SSD mixer and grouped query attention per layer, 96 state
    tensors): float64 against transformers' cached forward, then 8 new tokens on the CPU in float32
    against generate, token for token and bitwise repeatable (scripts/linattn_decode_checkpoint.py)."""
    import argparse
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "linattn_decode_checkpoint.py")
    spec = importlib.util.spec_from_file_location("linattn_decode_checkpoint", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = script.check(argparse.Namespace(folder=CHECKPOINT, device="cpu", new=8, steps=2, skip_float64=False,
                                          prompt="The capital of France is Paris. The capital of Italy is"))
    assert out["state_ops"] == [24, 24] and out["slots"] == 96
    assert out["float64"] < 1e-10, out
    assert out["tokens_equal"] and out["bitwise_repeat"], out
    assert out["smallest_top2_gap"] > 4 * out["logit_error"], out
    assert out["fallbacks"] == {"prefill": 0, "step": 0}, out


def test_zz_report_measured_stale_state_effects(capsys):
    with capsys.disabled():
        print()
        for (name, kind), v in sorted(STALE.items()):
            print(f'  stale {kind} state, {name}: logits move by {v:.1e}')


# ----------------------------------------------------------------------------- Qwen3 Next at real widths (opt in)

CLASS = os.environ.get("TRUESTAR_QWEN3_NEXT_CLASS", "")


@pytest.mark.skipif(CLASS not in ("cpu", "cuda"), reason="set TRUESTAR_QWEN3_NEXT_CLASS=cpu or cuda (about 7 GB "
                    "resident with 8 experts: OVH under tsrun 8G, or a GPU of 8 GB; TRUESTAR_QWEN3_NEXT_CLASS_EXPERTS)")
def test_qwen3_next_class_config_decodes_like_transformers():
    """testing_hf.QWEN3_NEXT_CLASS (scripts/qwen3_next_class_check.py): one conv state op and one
    linear attention state op per Gated DeltaNet layer, float64 against transformers' cached forward
    (on the CPU run; the CUDA run trusts it), then compiled float32 greedy decode token for token
    with the gap check, bitwise repeatable, a row alone equal, no fallback."""
    import argparse
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "qwen3_next_class_check.py")
    spec = importlib.util.spec_from_file_location("qwen3_next_class_check", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = script.check(argparse.Namespace(device=CLASS, experts=int(os.environ.get(
        "TRUESTAR_QWEN3_NEXT_CLASS_EXPERTS", "8")), prompt=7, steps=3, new=12, skip_float64=CLASS == "cuda"))
    assert all(o["causal_conv_state"] == o["linear_attention_state"] == 3 and o["conv2d"] == 0 for o in out["ops"])
    if CLASS == "cpu":
        assert out["float64"] < 1e-10, out
    assert out["tokens_equal"] and out["bitwise_repeat"] and out["row_alone_equal"], out
    assert out["gap_over_error"] > 4, out
    assert not any(out["fallbacks"].values()), out


def test_nested_lowered_restores_every_level():
    """Review 03 L3: ``lowered`` nests. Inside an outer ``lowered`` an inner one (an export inside an
    export) leaves the outer patches in place when it exits, and the outer exit restores
    transformers' own functions and cache update (one global slot used to restore None there)."""
    if "qwen3_5" not in LOWERED:
        pytest.skip("needs a transformers with the Qwen3.5 module functions (5.x)")
    import sys
    from transformers.cache_utils import LinearAttentionLayer

    m64, _ = _decoder("qwen3_5")
    mod = sys.modules[type(m64.model.layers[0].linear_attn).__module__]
    names = (hf_linattn.GDN_FN, hf_linattn.GDN_STEP_FN, hf_linattn.CONV_FN, hf_linattn.CONV_STEP_FN)

    def now():
        return (LinearAttentionLayer.update_conv_state, *[getattr(mod, f) for f in names])
    before = now()
    with hf_linattn.lowered(m64):
        patched = now()
        assert patched[0] is not before[0] and patched[3] is hf_linattn.conv_fn
        with hf_linattn.lowered(m64):
            assert now() == patched
        assert now() == patched                      # the outer level is still lowered
        # and still works: a cached export inside the outer level after the inner one exited
        hf_cache.import_decoder(m64, testing_hf._ids(2, seq=6, seed=4))
    assert now() == before and hf_linattn.pending_updates() == 0
