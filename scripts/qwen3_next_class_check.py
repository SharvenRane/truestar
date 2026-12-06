"""Qwen3 Next at its real layer widths through truestar.ir.hf_cache (docs/LINEAR_ATTENTION.md section 14).

The config is ``testing_hf.QWEN3_NEXT_CLASS`` (hidden 2048; 3 Gated DeltaNet layers of 16 key heads
and 32 value heads of 128 with a kernel 4 convolution, 1 gated attention layer of 16 heads on 2 KV
heads of 256 with a quarter rotated, in the real 3 : 1 pattern; routed experts of 512 with a gated
shared expert; random weights, norms included). Checks, in order:

1. the import: one causal_conv_state and one linear_attention_state per Gated DeltaNet layer in the
   prefill and the step program, no conv1d left;
2. float64: the prefill (the forward of the prompt) and ``--steps`` single token steps against
   transformers' cached forward in float64, logits and every state tensor;
3. float32 compiled on ``--device``: greedy decoding of ``--new`` tokens against transformers'
   ``generate`` in float32, token for token, with the gap check (the smallest gap between the top
   two logits must exceed 4 times the largest logit difference), a second decode bitwise equal, a
   row alone equal to the row in the batch, no float64 fallback.

Prints one JSON line per stage and a final summary. Memory: about 7 GB resident with 8 experts
(``--experts``); run it on the OVH box under tsrun --mem 8G, the CUDA half on a GPU of 8 GB.

    python scripts/qwen3_next_class_check.py --device cpu --experts 8
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time

import torch

T0 = time.perf_counter()


def say(stage, **kw):
    rss = None
    try:
        import resource
        rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)     # Linux: KB
    except Exception:   # noqa: BLE001  (no resource module on Windows)
        pass
    print(json.dumps({"stage": stage, "wall_s": round(time.perf_counter() - T0, 1), "peak_rss_gb": rss, **kw}),
          flush=True)


def _rel(got, want):
    scale = want.abs().max().item() or 1.0
    return (got.double() - want.double()).abs().max().item() / scale


def _transformers_cached(model, ids, prompt):
    from truestar.ir import hf_cache

    def kw(a, b):
        return {"position_ids": torch.arange(a, b).unsqueeze(0).expand(ids.shape[0], -1)}
    logits, states = [], []
    with torch.no_grad():
        out = model(input_ids=ids[:, :prompt], use_cache=True, **kw(0, prompt))
        cache = out.cache if getattr(out, "cache", None) is not None else out.past_key_values
        logits.append(out.logits)
        states.append([t.clone() for t in hf_cache.read_cache(cache)[1]])
        for t in range(prompt, ids.shape[1]):
            out = model(input_ids=ids[:, t:t + 1], cache=cache, use_cache=True, **kw(t, t + 1))
            logits.append(out.logits)
            states.append([s.clone() for s in hf_cache.read_cache(cache)[1]])
    return logits, states


def _generate(model, ids, new):
    import transformers
    cfg = transformers.GenerationConfig(max_new_tokens=new, do_sample=False, use_cache=True, pad_token_id=0)
    model.generation_config.eos_token_id = model.config.eos_token_id = None
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=cfg, output_logits=True,
                             return_dict_in_generate=True)
    return out.sequences, torch.stack(list(out.logits), dim=1)


def check(args):
    from truestar import ir, testing_hf as th
    from truestar.ir import hf_cache, hf_linattn

    out = {"experts": args.experts}
    model = th.qwen3_next_class(num_experts=args.experts)
    out["parameters_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    say("built", parameters_m=out["parameters_m"])
    m64 = copy.deepcopy(model).double()
    g = torch.Generator().manual_seed(3)
    vocab = model.config.vocab_size
    dec = hf_cache.import_decoder(m64, torch.randint(0, vocab, (2, 6), generator=g), name="qwen3_next_class")
    layers = len(hf_linattn.lowerable(m64))
    out["ops"] = [{k: p.op_counts().get(k, 0) for k in ("causal_conv_state", "linear_attention_state", "conv2d",
                                                        "attention", "moe_experts")} for p in (dec.prefill, dec.step)]
    out["layers_lowered"] = layers
    out["slots"] = [s.name for s in dec.slots]
    say("imported", ops=out["ops"], slots=len(dec.slots))

    if not args.skip_float64:
        ids = torch.randint(0, vocab, (2, args.prompt + args.steps), generator=g)
        with ir.reference.exact_float32_casts():
            want_logits, want_states = _transformers_cached(m64, ids, args.prompt)
        logits, states = dec.run_prefill(ids[:, :args.prompt])
        errs = [_rel(logits, want_logits[0])] + [_rel(a, b) for a, b in zip(states, want_states[0])]
        for i, t in enumerate(range(args.prompt, ids.shape[1])):
            logits, states = dec.run_step(ids[:, t:t + 1], states)
            errs += [_rel(logits, want_logits[i + 1])] + [_rel(a, b) for a, b in zip(states, want_states[i + 1])]
        out["float64"] = max(errs)
        out["float64_logits_prefill"] = errs[0]
        say("float64", worst=out["float64"])
    del m64
    gc.collect()

    device = args.device
    model = model.to(device)
    ids = torch.randint(0, vocab, (2, args.prompt), generator=g).to(device)
    want, want_logits = _generate(model, ids, args.new)
    say("transformers_generate")
    del model                     # the reference tokens are in hand: its weights are not needed beside the programs
    gc.collect()
    compiled = hf_cache.CachedDecoder(dec.prefill, dec.step, dec.slots).compile(device, "float32")
    got, got_logits = compiled.generate(ids, args.new, return_logits=True)
    say("truestar_generate")
    err = (got_logits.double() - want_logits.double()).abs().max().item()
    top = want_logits.double().topk(2, dim=-1).values
    gap = (top[..., 0] - top[..., 1]).min().item()
    again, again_logits = compiled.generate(ids, args.new, return_logits=True)
    alone = compiled.generate(ids[1:2], args.new)
    out.update(device=device, tokens_equal=bool(torch.equal(got.cpu(), want.cpu())),
               tokens=int(want.numel() - ids.numel()), logit_error=err, smallest_top2_gap=gap,
               gap_over_error=gap / err if err else float("inf"),
               bitwise_repeat=bool(torch.equal(again, got) and torch.equal(again_logits, got_logits)),
               row_alone_equal=bool(torch.equal(alone, got[1:2])),
               fallbacks={k: len(cp.report.fallbacks) for k, cp in compiled.compiled.items()})
    say("summary", **out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=7)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--new", type=int, default=12)
    ap.add_argument("--skip-float64", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = check(args)
    ok = (out["tokens_equal"] and out["bitwise_repeat"] and out["row_alone_equal"] and out["gap_over_error"] > 4
          and not any(out["fallbacks"].values()) and out.get("float64", 0.0) < 1e-10
          and all(o["causal_conv_state"] == o["linear_attention_state"] == out["layers_lowered"] == 3
                  and o["conv2d"] == 0 for o in out["ops"]))
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
