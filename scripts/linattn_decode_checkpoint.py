"""Decode a real hybrid checkpoint with its recurrent state and KV cache, against transformers'
cached generate (docs/LINEAR_ATTENTION.md section 13).

    python scripts/linattn_decode_checkpoint.py <folder> --device cpu --new 32

``<folder>`` is a local Hugging Face folder (config.json, model.safetensors, tokenizer.json), for
example tiiuae/Falcon-H1-Tiny-90M-Instruct (182 MB, 24 layers, each a Mamba 2 SSD mixer next to
grouped query attention). Nothing is downloaded here. It prints one JSON line:

* ``float64``: the largest relative error of the imported programs (prefill, then ``--steps`` single
  token steps, the float64 reference) against transformers' own cached forward in float64, logits
  and every state tensor;
* ``tokens_equal``: greedy decoding of the compiled float32 programs against ``model.generate`` in
  float32, token for token, with the largest logit difference and the smallest gap between the top
  two logits (equal tokens mean something only when the gap is larger than the difference);
* ``bitwise_repeat``: a second decode gives the same tokens and logit bits.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from truestar import ir
from truestar.ir import hf_cache


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt", default="The capital of France is Paris. The capital of Italy is")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--steps", type=int, default=4, help="single token steps of the float64 check")
    ap.add_argument("--skip-float64", action="store_true")
    print(json.dumps(check(ap.parse_args())))


def check(args):
    """The checks of this script for ``args`` (folder, device, prompt, new, steps, skip_float64) as a dict."""
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(args.folder)
    model = transformers.AutoModelForCausalLM.from_pretrained(args.folder, dtype=torch.float32).eval()
    model.generation_config.eos_token_id = model.config.eos_token_id = None      # decode all --new tokens
    ids = tok(args.prompt, return_tensors="pt").input_ids
    out = {"folder": args.folder, "model": type(model).__name__, "transformers": transformers.__version__,
           "parameters": sum(p.numel() for p in model.parameters()), "prompt_tokens": int(ids.shape[1]),
           "device": args.device}
    m64 = copy.deepcopy(model).double()
    t0 = time.perf_counter()
    example = torch.cat([ids, ids.flip(1)], 0)                   # batch 2: torch.export specializes a batch of 1
    dec = hf_cache.import_decoder(m64, example)
    out["import_s"] = round(time.perf_counter() - t0, 1)
    out["slots"] = len(dec.slots)
    out["state_ops"] = [dec.prefill.op_counts().get("linear_attention_state", 0),
                        dec.step.op_counts().get("linear_attention_state", 0)]

    if not args.skip_float64:
        full = torch.cat([ids, ids[:, :args.steps]], 1)          # the prompt, then --steps given tokens
        n = ids.shape[1]
        worst = 0.0
        with torch.no_grad(), ir.reference.exact_float32_casts():
            kw = (lambda a, b: {"position_ids": torch.arange(a, b).unsqueeze(0)}) if hf_cache.takes_positions(m64) \
                else (lambda a, b: {})
            o = m64(input_ids=full[:, :n], use_cache=True, **kw(0, n))
            cache = o.cache
            logits, states = dec.run_prefill(full[:, :n])
            worst = max(worst, _rel(logits, o.logits),
                        *[_rel(g, w) for g, w in zip(states, hf_cache.read_cache(cache)[1])])
            for t in range(n, full.shape[1]):
                o = m64(input_ids=full[:, t:t + 1], cache=cache, use_cache=True, **kw(t, t + 1))
                logits, states = dec.run_step(full[:, t:t + 1], states)
                worst = max(worst, _rel(logits, o.logits),
                            *[_rel(g, w) for g, w in zip(states, hf_cache.read_cache(cache)[1])])
        out["float64"] = worst
    del m64

    model = model.to(args.device)
    ids = ids.to(args.device)
    cfg = transformers.GenerationConfig(max_new_tokens=args.new, do_sample=False, use_cache=True, pad_token_id=0)
    with torch.no_grad():
        ref = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg, output_logits=True,
                             return_dict_in_generate=True)
    want, want_logits = ref.sequences, torch.stack(list(ref.logits), 1)
    t0 = time.perf_counter()
    dec.compile(args.device, "float32")
    got, got_logits = dec.generate(ids, args.new, return_logits=True)
    out["compile_and_first_decode_s"] = round(time.perf_counter() - t0, 1)
    again, again_logits = dec.generate(ids, args.new, return_logits=True)
    top = want_logits.double().topk(2, dim=-1).values
    out["tokens_equal"] = bool(torch.equal(got.cpu(), want.cpu()))
    out["logit_error"] = (got_logits.double() - want_logits.double()).abs().max().item()
    out["smallest_top2_gap"] = (top[..., 0] - top[..., 1]).min().item()
    out["bitwise_repeat"] = bool(torch.equal(again, got) and torch.equal(again_logits, got_logits))
    out["fallbacks"] = {k: len(cp.report.fallbacks or []) for k, cp in dec.compiled.items()}
    out["text"] = tok.decode(got[0, ids.shape[1]:].tolist())
    out["text_transformers"] = tok.decode(want[0, ids.shape[1]:].tolist())
    return out


if __name__ == "__main__":
    main()
