"""truestar.models.from_pretrained: Hugging Face decoders built natively from a local folder.

Each family: a tiny transformers model with random weights (built from a config in code, nothing
downloaded), saved with save_pretrained, loaded natively, and compared with transformers in
float64 at 1e-10 relative (the bar of tests/test_hf_models.py, with transformers' float32 casts
kept exact the same way), for the compiled native function, the eager layer, and a prompt plus
decode steps through the KV cache.
"""

import json
import os

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")

from truestar import models  # noqa: E402
from truestar.interop import safetensors_np as stnp  # noqa: E402
from truestar.ir import reference  # noqa: E402
from truestar.ir.hf_cache import cache_keyword, output_cache  # noqa: E402

import contextlib  # noqa: E402


@contextlib.contextmanager
def _exact(m):
    """``exact_float32_casts`` with longrope's long table held at the float32 values a transformers
    run holds (set in ``_hf``). transformers 5.0 to 5.20 look for that table under the attribute
    ``None_long_inv_freq`` and so recompute it on every call, inside the mode in float64 arithmetic:
    the reference then differs from transformers' own float32 table by about 1e-7."""
    table = getattr(m, "_float32_long_table", None)
    with contextlib.ExitStack() as stack:
        if table is not None:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS as funcs
            orig = funcs["longrope"]
            funcs["longrope"] = lambda *a, **k: (table.clone(), orig(*a, **k)[1])
            stack.callback(funcs.__setitem__, "longrope", orig)
        stack.enter_context(torch.no_grad())
        stack.enter_context(reference.exact_float32_casts())
        yield

BAR = 1e-10
VOCAB = 96


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def _cfg(name):
    t = transformers
    base = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
                num_key_value_heads=2, max_position_embeddings=64)
    if name == "llama":
        return t.LlamaConfig(**base, rope_theta=500000.0, attention_bias=True,
                             rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                           "high_freq_factor": 4.0, "original_max_position_embeddings": 16})
    if name == "llama_tied":
        return t.LlamaConfig(**base, tie_word_embeddings=True, rope_scaling={"rope_type": "linear", "factor": 2.0})
    if name == "mistral":
        return t.MistralConfig(**base, sliding_window=3, head_dim=8)
    if name == "qwen2":
        return t.Qwen2Config(**base, tie_word_embeddings=True)
    if name == "qwen3":
        return t.Qwen3Config(**base, head_dim=16)
    if name == "phi3":
        return t.Phi3Config(**base, sliding_window=4, pad_token_id=0)
    if name == "gemma2":
        return t.Gemma2Config(**base, head_dim=16, query_pre_attn_scalar=12, sliding_window=3,
                              attn_logit_softcapping=5.0, final_logit_softcapping=3.0)
    if name == "gemma3":
        return t.Gemma3TextConfig(**base, head_dim=16, query_pre_attn_scalar=12, sliding_window=3,
                                  sliding_window_pattern=2, rope_local_base_freq=100.0,
                                  rope_scaling={"rope_type": "linear", "factor": 4.0})
    # rope scaling: yarn (original == max_position_embeddings, which every transformers version reads
    # the same way) and longrope (switches to the long factors at 6 positions)
    if name == "qwen2_yarn":
        return t.Qwen2Config(**base, rope_scaling={"type": "yarn", "factor": 4.0,
                                                   "original_max_position_embeddings": 64})
    if name == "phi3_longrope":
        return t.Phi3Config(**dict(base, max_position_embeddings=64), original_max_position_embeddings=6,
                            pad_token_id=0, rope_scaling={"type": "longrope", "short_factor": [1.0, 1.1, 1.3, 1.7],
                                                          "long_factor": [1.5, 2.5, 4.0, 7.0]})
    # mixture of experts
    if name == "mixtral":
        return t.MixtralConfig(**base, num_local_experts=4, num_experts_per_tok=2)
    if name == "qwen2_moe":   # layer 1 dense, a gated shared expert, renormalized top k
        return t.Qwen2MoeConfig(**base, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=24,
                                shared_expert_intermediate_size=40, norm_topk_prob=True, mlp_only_layers=[1])
    if name == "qwen3_moe":
        return t.Qwen3MoeConfig(**base, head_dim=16, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=24)
    if name == "olmoe":       # q and k norms over the whole projection, clip_qkv
        return t.OlmoeConfig(**base, num_experts=4, num_experts_per_tok=2, clip_qkv=1.5, pad_token_id=0,
                             eos_token_id=1)
    # DeepSeek: key/value heads = heads, as in the published configs (latent attention expands per head;
    # the sdpa path of transformers 5.24 fails on fewer)
    if name == "deepseek_v3":   # latent attention, groups, score bias, shared expert, first layer dense, yarn
        return t.DeepseekV3Config(**dict(base, num_key_value_heads=4), n_routed_experts=8, num_experts_per_tok=2,
                                  moe_intermediate_size=24, n_shared_experts=1, n_group=4, topk_group=2,
                                  first_k_dense_replace=1, q_lora_rank=16, kv_lora_rank=8, qk_nope_head_dim=8,
                                  qk_rope_head_dim=4, v_head_dim=12, routed_scaling_factor=2.5,
                                  rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                                "original_max_position_embeddings": 16, "mscale": 0.8,
                                                "mscale_all_dim": 0.9, "beta_fast": 8, "beta_slow": 1})
    if name == "deepseek_v3_plain":   # q without a low rank, one group, the rotate half layout
        return t.DeepseekV3Config(**dict(base, num_key_value_heads=4), n_routed_experts=4, num_experts_per_tok=3,
                                  moe_intermediate_size=24, n_shared_experts=2, n_group=1, topk_group=1,
                                  first_k_dense_replace=0, q_lora_rank=None, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8,
                                  v_head_dim=8, norm_topk_prob=False, rope_interleave=False)
    raise KeyError(name)


_NEEDS = {"qwen3": "Qwen3Config", "gemma3": "Gemma3TextConfig", "qwen3_moe": "Qwen3MoeConfig",
          "deepseek_v3": "DeepseekV3Config", "deepseek_v3_plain": "DeepseekV3Config"}


def _has(name):
    cls = _NEEDS.get(name)
    return cls is None or hasattr(transformers, cls)


ALL = ("llama", "llama_tied", "mistral", "qwen2", "qwen3", "phi3", "gemma2", "gemma3", "qwen2_yarn", "phi3_longrope",
       "mixtral", "qwen2_moe", "qwen3_moe", "olmoe", "deepseek_v3", "deepseek_v3_plain")
FAMILIES = [n for n in ALL if _has(n)]
SKIPPED = sorted(set(ALL) - set(FAMILIES))
MOE_FAMILIES = [n for n in ("mixtral", "qwen2_moe", "qwen3_moe", "olmoe", "deepseek_v3", "deepseek_v3_plain")
                if _has(n)]


def _hf(name, seed=0):
    cfg = _cfg(name)
    attn = "eager" if name.startswith("gemma") else "sdpa"
    torch.manual_seed(seed)
    kw = {}
    if int(transformers.__version__.split(".")[0]) >= 5:
        kw["experts_implementation"] = "eager"   # the per expert loop (grouped_mm takes no float64)
    m = transformers.AutoModelForCausalLM.from_config(cfg, attn_implementation=attn, torch_dtype=torch.float64, **kw)
    m = m.double().eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():   # every weight random, norms and biases included: a swapped name shows
        for p in m.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.2)
        for n, b in m.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.add_(torch.randn(b.shape, generator=g, dtype=b.dtype) * 0.2)
    if name == "phi3_longrope":
        # transformers computes the long table on first use, in float32; computed inside
        # exact_float32_casts it would be float64 arithmetic. Compute it now, as a float32 run does.
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        rot = m.model.rotary_emb
        rot.long_inv_freq = ROPE_INIT_FUNCTIONS["longrope"](m.config, None, seq_len=7)[0]
        m._float32_long_table = rot.long_inv_freq.clone()     # what _exact gives transformers 5.0 to 5.20
    return m


_SAVED = {}


def _saved(name, tmp_path_factory):
    if name not in _SAVED:
        m = _hf(name)
        d = tmp_path_factory.mktemp(name)
        m.save_pretrained(str(d), safe_serialization=True)
        _SAVED[name] = (m, str(d))
    return _SAVED[name]


def _want(m, ids):
    with _exact(m):
        return m(input_ids=ids, use_cache=False).logits


def _want_steps(m, ids, first):
    """transformers' logits for the prompt ids[:, :first] and then one token steps through its cache."""
    with _exact(m):
        out = m(input_ids=ids[:, :first], use_cache=True)
        rows, pkv = [out.logits], output_cache(out)
        for t in range(first, ids.shape[1]):
            out = m(input_ids=ids[:, t:t + 1], use_cache=True, **{cache_keyword(m): pkv})
            rows.append(out.logits)
            pkv = output_cache(out)
    return torch.cat(rows, dim=1)


def _ids(b, t, seed=3):
    return torch.randint(0, VOCAB, (b, t), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("name", FAMILIES)
def test_native_logits_match_transformers_float64(name, tmp_path_factory):
    m, path = _saved(name, tmp_path_factory)
    lm = models.from_pretrained(path)
    assert lm.model.dtype == "f64" and lm.info.cast == {}
    for b, t in ((2, 7), (1, 5)):
        ids = _ids(b, t, seed=b + t)
        want = _want(m, ids)
        got = lm(ids)
        assert got.shape == want.shape
        assert _rel(got, want) < BAR, (name, b, t, _rel(got, want))
        eager = lm.model(lm.params, ids, torch.arange(t))
        assert _rel(eager, want) < BAR, (name, "eager", _rel(eager, want))
    assert lm.fns[0].compile_count == 1   # one compile for both shapes


@pytest.mark.parametrize("name", FAMILIES)
def test_native_decode_steps_match_the_full_forward(name, tmp_path_factory):
    m, path = _saved(name, tmp_path_factory)
    lm = models.from_pretrained(path)
    ids = _ids(2, 8, seed=11)
    # longrope picks its table per call (max position + 1 > 6 uses the long factors), so a cached
    # decode differs from one full forward: compare with transformers' own cached steps there
    want = _want_steps(m, ids, 5) if name == "phi3_longrope" else _want(m, ids)
    cache = lm.init_cache(2, 10)
    logits, cache = lm.step(ids[:, :5], torch.arange(5), cache)
    assert _rel(logits, want[:, :5]) < BAR
    for t in (5, 6, 7):
        logits, cache = lm.step(ids[:, t:t + 1], torch.tensor([t]), cache)
        assert _rel(logits[:, 0], want[:, t]) < BAR, (name, t, _rel(logits[:, 0], want[:, t]))
    assert lm.fns[1].compile_count == 1
    if name == "phi3_longrope":
        full = _want(m, ids)            # the long table for every position: not what the steps saw
        assert _rel(full[:, :5], want[:, :5]) > 1e-6
        return
    out = lm.generate(ids[:, :4], 3)
    ref = ids[:, :4]
    for _ in range(3):   # greedy by full recomputation in transformers (its generate stops at eos)
        ref = torch.cat([ref, _want(m, ref)[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(out, ref), (name, out, ref)


def test_sharded_folder_loads_the_same(tmp_path):
    m = _hf("llama")
    m.save_pretrained(str(tmp_path), safe_serialization=True, max_shard_size="40KB")
    assert os.path.isfile(tmp_path / stnp.INDEX_NAME)
    ck = stnp.open_checkpoint(str(tmp_path))
    assert len(ck.files) > 2
    lm = models.from_pretrained(str(tmp_path))
    assert lm.info.shards == len(ck.files)
    ids = _ids(2, 6)
    assert _rel(lm(ids), _want(m, ids)) < BAR


def test_broken_index_is_refused_with_every_problem(tmp_path):
    m = _hf("qwen2")
    m.save_pretrained(str(tmp_path), safe_serialization=True, max_shard_size="40KB")
    idx_path = tmp_path / stnp.INDEX_NAME
    idx = json.loads(idx_path.read_text())
    shards = sorted(set(idx["weight_map"].values()))
    os.remove(tmp_path / shards[-1])
    name = next(k for k, v in idx["weight_map"].items() if v == shards[0])
    idx["weight_map"][name] = shards[1]
    idx_path.write_text(json.dumps(idx))
    with pytest.raises(stnp.SafetensorsError) as e:
        models.from_pretrained(str(tmp_path))
    assert e.value.ts_code == "TS1395"
    text = str(e.value)
    assert "not found next to it" in text and f"{name}: the index maps it to {shards[1]}" in text


def test_config_and_weights_that_disagree_are_refused(tmp_path):
    m = _hf("llama")
    m.save_pretrained(str(tmp_path), safe_serialization=True)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["intermediate_size"] = 40
    cfg["num_hidden_layers"] = 4
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained(str(tmp_path))
    assert e.value.code == "TS1392"
    probs = "\n".join(e.value.problems)
    assert "TS1392 model.layers.3.input_layernorm.weight" in probs
    assert "TS1394 model.layers.0.mlp.gate_proj.weight: [48, 32] stored, [40, 32] expected" in probs


def test_unsupported_settings_and_hub_ids_are_refused(tmp_path):
    with pytest.raises(models.ModelLoadError) as e:
        models.from_pretrained("meta-llama/Llama-3.2-1B")
    assert e.value.code == "TS1397"
    raw = _cfg("llama").to_dict()
    raw["rope_scaling"] = {"rope_type": "dynamic", "factor": 4.0}
    with pytest.raises(models.ModelLoadError) as e:
        models.decoder_config(raw)
    assert e.value.code == "TS1391" and "dynamic" in str(e.value)
    with pytest.raises(models.ModelLoadError) as e:
        models.decoder_config({"model_type": "gpt2"})
    assert e.value.code == "TS1390"


def test_bf16_checkpoint_widens_exactly(tmp_path):
    m = _hf("llama").to(torch.bfloat16)
    m.save_pretrained(str(tmp_path), safe_serialization=True)
    ck = stnp.open_checkpoint(str(tmp_path))
    assert set(ck.dtypes()) == {"BF16"}
    w = ck["model.layers.0.self_attn.q_proj.weight"]
    ref = m.model.layers[0].self_attn.q_proj.weight.detach()
    assert np.array_equal(w.numpy(), ref.float().numpy())          # NumPy only, no torch in the widening
    assert torch.equal(w.torch(), ref)                              # zero copy view in the stored dtype
    lm = models.from_pretrained(str(tmp_path))                      # float32 by default
    assert lm.model.dtype == "f32" and lm.info.cast.get("BF16->f32")
    lm16 = models.from_pretrained(str(tmp_path), dtype="bf16")
    assert lm16.info.cast == {} and lm16.info.zero_copy == lm16.info.tensors


def test_fp8_tables_match_torch():
    bits = torch.arange(256, dtype=torch.uint8)
    for name, dt in (("F8_E4M3", torch.float8_e4m3fn), ("F8_E5M2", torch.float8_e5m2)):
        want = bits.view(dt).float().numpy()
        got = stnp.widen(bits.numpy(), name)
        assert np.array_equal(np.isnan(got), np.isnan(want)), name
        ok = ~np.isnan(want)
        assert np.array_equal(got[ok], want[ok]), name


def test_reader_does_not_import_torch():
    import subprocess
    import sys
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    code = ("import sys, importlib.util as u; s = u.spec_from_file_location('stnp', r'%s'); m = u.module_from_spec(s); "
            "sys.modules['stnp'] = m; s.loader.exec_module(m); print('torch' in sys.modules)"
            % os.path.join(src, "truestar", "interop", "safetensors_np.py"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_bar_has_teeth(tmp_path_factory):
    """Two same shape weights swapped, or the rotary table off by one float32 step, fail the bar."""
    m, path = _saved("llama", tmp_path_factory)
    ids = _ids(2, 7)
    want = _want(m, ids)
    lm = models.from_pretrained(path)
    p = lm.params
    a1 = p["l1"]["self_attn"]
    swapped = dict(p, l1=dict(p["l1"], self_attn=dict(a1, q_proj=a1["o_proj"], o_proj=a1["q_proj"])))
    assert _rel(lm.fns[0](swapped, ids, torch.arange(7)), want) > 1e-3
    inv = p["rope"]["inv"]
    nudged = dict(p, rope={"inv": torch.nextafter(inv, torch.full_like(inv, 2.0))})
    assert _rel(lm.fns[0](nudged, ids, torch.arange(7)), want) > BAR


# ----------------------------------------------------------------------------- padding masks


PAD_FAMILIES = [n for n in ("llama", "gemma2", "phi3", "qwen2_moe", "mixtral", "deepseek_v3", "phi3_longrope")
                if _has(n)]


def _padded(b=3, t=7, seed=21):
    ids = _ids(b, t, seed)
    mask = torch.ones(b, t, dtype=torch.long)
    mask[1, :3] = 0          # left padding of different lengths
    mask[2, :1] = 0
    return ids, mask


def _want_masked(m, ids, mask):
    pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)   # the positions transformers' generate passes
    with _exact(m):
        return m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).logits


@pytest.mark.parametrize("name", PAD_FAMILIES)
def test_padded_batch_matches_transformers_float64(name, tmp_path_factory):
    m, path = _saved(name, tmp_path_factory)
    lm = models.from_pretrained(path)
    for b, t in ((3, 7), (3, 5)):
        ids, mask = _padded(b, t, seed=b + t)
        want = _want_masked(m, ids, mask)
        got = lm(ids, mask=mask)
        keep = mask.bool()
        assert _rel(got[keep], want[keep]) < BAR, (name, b, t, _rel(got[keep], want[keep]))
        if name == "phi3_longrope":
            continue   # a row alone has a smaller largest position, so longrope may pick the other table
        for r in range(b):   # each row alone, unpadded, gives the same logits at its real tokens
            alone = lm(ids[r:r + 1, keep[r]])
            assert _rel(got[r, keep[r]], alone[0]) < BAR
    assert lm.masked_fns[0].compile_count == 1


@pytest.mark.parametrize("name", PAD_FAMILIES)
def test_padded_decode_matches_transformers_float64(name, tmp_path_factory):
    m, path = _saved(name, tmp_path_factory)
    lm = models.from_pretrained(path)
    ids, mask = _padded(3, 9, seed=5)
    T0 = 6
    full = torch.zeros(3, 10, dtype=torch.bool)
    full[:, :9] = mask.bool()
    cache = lm.init_cache(3, 10)
    logits, cache = lm.step(ids[:, :T0], torch.arange(T0), cache, mask=full)
    steps = [logits]
    for t in range(T0, 9):
        logits, cache = lm.step(ids[:, t:t + 1], torch.tensor([t]), cache, mask=full)
        steps.append(logits)
    got = torch.cat(steps, dim=1)
    if name == "phi3_longrope":
        # per call tables: compare with the cached steps of transformers under the same mask
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        with _exact(m):
            out = m(input_ids=ids[:, :T0], attention_mask=mask[:, :T0], position_ids=pos[:, :T0], use_cache=True)
            rows, pkv = [out.logits], output_cache(out)
            for t in range(T0, 9):
                out = m(input_ids=ids[:, t:t + 1], attention_mask=mask[:, :t + 1], position_ids=pos[:, t:t + 1],
                        use_cache=True, **{cache_keyword(m): pkv})
                rows.append(out.logits)
                pkv = output_cache(out)
        want = torch.cat(rows, dim=1)
    else:
        want = _want_masked(m, ids, mask)
    keep = mask.bool()
    assert _rel(got[keep], want[keep]) < BAR, (name, _rel(got[keep], want[keep]))
    assert lm.masked_fns[1].compile_count == 1
    if name == "phi3_longrope":
        return
    out = lm.generate(ids[:, :T0], 3, mask=mask[:, :T0])
    ref, rm = ids[:, :T0], mask[:, :T0]
    for _ in range(3):
        nxt = _want_masked(m, ref, rm)[:, -1].argmax(-1, keepdim=True)
        ref = torch.cat([ref, nxt], dim=1)
        rm = torch.cat([rm, torch.ones(3, 1, dtype=rm.dtype)], dim=1)
    assert torch.equal(out, ref), (name, out, ref)


def test_bad_masks_are_refused(tmp_path_factory):
    m, path = _saved("llama", tmp_path_factory)
    lm = models.from_pretrained(path)
    ids = _ids(2, 4)
    for bad, text in ((torch.ones(2, 3), "shape"), (torch.full((2, 4), 2), "0 or 1"),
                      (torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]]), "no real token")):
        with pytest.raises(models.ModelLoadError) as e:
            lm(ids, mask=bad)
        assert e.value.code == "TS1399" and text in str(e.value)


# ----------------------------------------------------------------------------- mixture of experts


@pytest.mark.parametrize("name", MOE_FAMILIES)
def test_moe_tree_and_routing(name, tmp_path_factory):
    m, path = _saved(name, tmp_path_factory)
    lm = models.from_pretrained(path)
    c = lm.config
    assert c.moe is not None and any(c.moe_layers) and "experts top" in repr(lm)
    r = [i for i, x in enumerate(c.moe_layers) if x][0]
    node = lm.params[f"l{r}"]["mlp"]
    assert set(node["experts"]) == {str(e) for e in range(c.moe.experts)}
    # two experts' weights swapped: the bar fails
    ids = _ids(2, 7)
    want = _want(m, ids)
    ex = node["experts"]
    moved = dict(node, experts=dict(ex, **{"0": ex["1"], "1": ex["0"]}))
    p2 = dict(lm.params, **{f"l{r}": dict(lm.params[f"l{r}"], mlp=moved)})
    assert _rel(lm.fns[0](p2, ids, torch.arange(7)), want) > 1e-6


def test_router_ties_follow_the_moe_tie_rule():
    """Equal router scores go to the lower expert index (truestar.moe.TIE_RULE), eager and compiled."""
    from truestar import moe as tmoe
    from truestar.frontend.function import NativeFunction
    from truestar.frontend.types import Tensor

    blk = models.SparseMoE(8, 4, 2, 6, dtype="f64", upcast="f64")
    p = blk.init(seed=1)
    p["gate"]["w"] = torch.zeros(4, 8, dtype=torch.float64)       # every score equal
    x = torch.randn(1, 3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))

    def f(p: blk.spec, x: Tensor["B", "T", 8, "f64"]):
        return blk(p, x)
    got = NativeFunction(f, eager=False)(p, x)
    _, idx = tmoe.route_topk(torch.zeros(3, 4, dtype=torch.float64), 2)
    assert idx.tolist() == [[0, 1]] * 3
    h = x.reshape(3, 8)
    ref = (blk.experts.parts["0"](p["experts"]["0"], h) * 0.25 +
           blk.experts.parts["1"](p["experts"]["1"], h) * 0.25).reshape(1, 3, 8)
    assert _rel(got, ref) < 1e-14 and _rel(blk(p, x), ref) < 1e-14


# ----------------------------------------------------------------------------- from_hf, LoRA, Gemma 3


@pytest.mark.parametrize("name", [n for n in ("llama", "qwen2_moe", "deepseek_v3", "gemma2") if _has(n)])
def test_from_hf_in_memory_matches(name, tmp_path_factory):
    m, _ = _saved(name, tmp_path_factory)
    lm = models.from_hf(m)
    ids = _ids(2, 6)
    assert _rel(lm(ids), _want(m, ids)) < BAR


def test_lora_targets_hugging_face_names_on_a_loaded_moe(tmp_path_factory):
    from truestar import lora
    m, path = _saved("qwen2_moe", tmp_path_factory)
    lm = models.from_pretrained(path)
    wrapped = lora.wrap(lm.model, targets=("q_proj", "v_proj", "down_proj"), rank=2)
    assert "l0.self_attn.q_proj" in wrapped.adapted and "l0.mlp.experts.3.down_proj" in wrapped.adapted
    ids = _ids(2, 5)
    assert torch.equal(wrapped(lm.params, wrapped.init(seed=0), ids), lm.model(lm.params, ids))


@pytest.mark.skipif(not hasattr(transformers, "Gemma3ForConditionalGeneration"), reason="no Gemma 3 here")
def test_multimodal_gemma3_folder_loads_its_text_model(tmp_path):
    t = transformers
    tc = dict(vocab_size=VOCAB + 4, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, max_position_embeddings=64, sliding_window=3,
              sliding_window_pattern=2, query_pre_attn_scalar=12, rope_local_base_freq=100.0)
    vc = dict(hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2, image_size=28,
              patch_size=14)
    cfg = t.Gemma3Config(text_config=tc, vision_config=vc, mm_tokens_per_image=1, image_token_index=VOCAB + 3,
                         boi_token_index=VOCAB + 1, eoi_token_index=VOCAB + 2)
    torch.manual_seed(0)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)   # built in float64, as from_config(torch_dtype=float64) builds:
    try:                                     # the embedding scale buffer is then sqrt(hidden) in float64
        m = t.Gemma3ForConditionalGeneration(cfg).eval()
    finally:
        torch.set_default_dtype(prev)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for prm in m.parameters():
            prm.add_(torch.randn(prm.shape, generator=g, dtype=prm.dtype) * 0.2)
    m.save_pretrained(str(tmp_path), safe_serialization=True)
    lm = models.from_pretrained(str(tmp_path))
    assert lm.config.family == "gemma3" and lm.info.vision
    assert any(f["code"] == "TS1520" for f in lm.info.findings())
    ids = _ids(2, 7)
    with _exact(m):
        want = m(input_ids=ids, use_cache=False).logits
    assert _rel(lm(ids), want) < BAR
    with pytest.raises(models.ModelLoadError) as e:
        lm(torch.tensor([[1, VOCAB + 3, 2]]))
    assert e.value.code == "TS1521"
