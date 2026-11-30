"""truestar serve with a real checkpoint folder: weights through Truestar's own safetensors loader,
text through tokenizer.json, greedy tokens equal to Hugging Face transformers float32, refusals by
name, and requests that read no logits on the host."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from truestar.serve.check import drive  # noqa: E402
from truestar.serve.engine import Engine, Request, StepRunner  # noqa: E402
from truestar.serve.model import TinyLM, config  # noqa: E402
from truestar.serve.pretrained import PretrainedServeError, load  # noqa: E402

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

CORPUS = ["the quick brown fox jumps over the lazy dog", "serving a model gives the same bits in any batch",
          "kv blocks, prefix caches and chunked prefill", "hello world, hello truestar"] * 8


def _tokenizer(path, vocab):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    t.save(str(path / "tokenizer.json"))
    return t


def _folder(tmp_path, family="llama", tie=True, seed=0):
    """A small random checkpoint written by transformers' save_pretrained (safetensors) plus a BPE
    tokenizer.json. Weights are drawn wider than the default init so greedy logits are not near ties."""
    torch.manual_seed(seed)
    kw = dict(vocab_size=320, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              intermediate_size=160, rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=256,
              tie_word_embeddings=tie, eos_token_id=0)
    if family == "qwen2":
        cfg = transformers.Qwen2Config(**kw)
        hf = transformers.Qwen2ForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(head_dim=16, **kw)
        hf = transformers.LlamaForCausalLM(cfg)
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if p.dim() == 2:
                p.copy_(torch.randn_like(p) * (1.5 / p.shape[1] ** 0.5) if "embed" not in name else torch.randn_like(p) * 0.5)
            elif "bias" in name:
                p.copy_(torch.randn_like(p) * 0.1)
            else:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
    hf = hf.float().eval()
    hf.save_pretrained(str(tmp_path), safe_serialization=True)
    _tokenizer(tmp_path, 300)
    return hf


def _hf_greedy(hf, ids, n):
    with torch.no_grad():
        out = hf.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False, min_new_tokens=n,
                          pad_token_id=0, eos_token_id=None)
    return out[0, len(ids):].tolist()


@pytest.mark.parametrize("family,tie", [("llama", True), ("llama", False), ("qwen2", True)])
def test_checkpoint_greedy_tokens_equal_transformers_float32(tmp_path, family, tie):
    hf = _folder(tmp_path, family, tie)
    model, tok = load(tmp_path, max_len=64, max_batch=4)
    assert model.c.tie == tie and model.c.qkv_bias == (family == "qwen2") and model.c.vocab == 320
    assert tok.eos_ids == (0,)
    prompts = ["the quick brown fox", "hello world, hello", "kv blocks and chunked prefill gives"]
    eng = Engine(model, runner=StepRunner(model, "cpu"), max_batch=4, tokenizer=tok)
    reqs = [Request(tok.encode(p), max_tokens=12, logprobs=False, rid=f"r{i}") for i, p in enumerate(prompts)]
    got = drive(eng, [(0, r) for r in reqs])
    for r, s in zip(reqs, got):
        assert s.out == _hf_greedy(hf, r.prompt, 12), (family, tie, r.rid)
        assert s.logprobs == []                       # not asked: no logits were read for it
    # text out is the tokenizer's decode of the tokens
    assert eng.tok.decode(got[0].out) == tok.tok.decode(got[0].out).encode()


def test_checkpoint_weights_are_the_stored_bits(tmp_path):
    hf = _folder(tmp_path, "llama", False)
    model, _ = load(tmp_path, max_len=64, max_batch=2)
    sd = hf.state_dict()
    assert torch.equal(model.embed, sd["model.embed_tokens.weight"].double())
    assert torch.equal(model.head_w, sd["lm_head.weight"].double())
    assert torch.equal(model.lw(1)["down"], sd["model.layers.1.mlp.down_proj.weight"].double())
    inv = hf.model.rotary_emb.inv_freq.double()
    assert torch.equal(model.inv_freq, inv)        # transformers' float32 rotary frequencies, exactly


def test_a_checkpoint_with_an_unimplemented_setting_is_refused_by_name(tmp_path):
    _folder(tmp_path, "llama", True)
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["rope_scaling"] = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                           "original_max_position_embeddings": 128}
    cfg["mlp_bias"] = True
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(PretrainedServeError) as e:
        load(tmp_path)
    assert e.value.code == "TS1530" and "rope scaling 'llama3'" in str(e.value) and "MLP biases" in str(e.value)


def test_a_request_without_logprobs_gets_the_same_tokens_and_reads_no_logits(monkeypatch):
    """Greedy rows that ask for no logprobs take their token from the device argmax; the host copy of
    the logits (KV.to_host_f64) is not made for them, and their tokens equal the logprobs run's."""
    from truestar.serve import engine as E

    m = TinyLM(config("tiny"))
    run = StepRunner(m, "cpu")
    rng = np.random.default_rng(3)
    prompts = [rng.integers(0, 256, size=k).tolist() for k in (3, 9, 17)]
    a = drive(Engine(m, runner=run), [(0, Request(p, max_tokens=10, rid=f"a{i}")) for i, p in enumerate(prompts)])
    calls = []
    real = E.KV.to_host_f64
    # logits copies only ([rows, vocab]; the compiled program's own first call checks use it too)
    monkeypatch.setattr(E.KV, "to_host_f64", lambda t: (t.dim() == 2 and t.shape[1] == m.c.vocab
                                                         and calls.append(tuple(t.shape))) or real(t))
    b = drive(Engine(m, runner=run), [(0, Request(p, max_tokens=10, logprobs=False, rid=f"b{i}"))
                                      for i, p in enumerate(prompts)])
    assert [s.out for s in a] == [s.out for s in b]
    assert calls == [] and all(s.logprobs == [] for s in b)
    # mixed: one row asks, only that row is copied
    calls.clear()
    c = drive(Engine(m, runner=run), [(0, Request(prompts[0], max_tokens=4, logprobs=False, rid="c0")),
                                      (0, Request(prompts[1], max_tokens=4, rid="c1"))])
    assert c[1].logprobs == a[1].logprobs[:4] and c[0].logprobs == []
    assert calls and all(s[0] == 1 for s in calls)


def test_http_text_prompt_goes_through_the_checkpoint_tokenizer(tmp_path):
    from truestar.serve.http import Server

    hf = _folder(tmp_path, "llama", True)
    model, tok = load(tmp_path, max_len=64, max_batch=2)
    eng = Engine(model, runner=StepRunner(model, "cpu"), max_batch=2, tokenizer=tok)
    srv = Server(eng, "tiny-ckpt")
    req, info = srv.completion_request({"prompt": "hello world, hello", "max_tokens": 6, "temperature": 0})
    assert req.prompt == tok.encode("hello world, hello") and req.stop_ids == (0,) and not req.logprobs
    seq = eng.submit(req)
    eng.run_until_idle()
    body = srv.completion_body(seq, info)
    want = _hf_greedy(hf, req.prompt, 6)
    n = want.index(0) + 1 if 0 in want else 6                 # the end of text token stops it
    assert seq.out == want[:n]
    assert body["choices"][0]["text"] == tok.tok.decode(seq.out)
