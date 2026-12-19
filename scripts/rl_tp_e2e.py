"""Exact rollouts at TP n: a real checkpoint sampled at TP 2 over NCCL, scored by the trainer on one GPU.

    PYTHONPATH=src python scripts/rl_tp_e2e.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --dtype bf16 \
        --tp 2 --steps 1 --json out.json

The checkpoint is built with ``row_segments=4`` (every row parallel projection a fixed tree of four
segments, the same parameters). Each step:

1. ``onpolicy.tp.tp_generate`` samples the prompts at TP ``--tp``: one process per rank on cuda:r, the
   rank's slice of the weights (``TPPolicy.shard``), segment results all gathered over NCCL, every rank
   finishing the same tree and drawing the same keyed tokens;
2. the trainer recomputes every token's logprob on one GPU with ``tp_score`` at TP 1 (and, as a measured
   row, with the whole trainer program ``PolicyModel.score``, equal in float32);
3. a GRPO style update (group normalized rewards, PPO clipped surrogate whose importance weight is
   exp(trainer minus sampler), AdamW on float32 masters, eager PyTorch: gradients are not claimed
   bitwise) gives the next policy's sampler weights.

The pitch is exactness, not speed: the TP sampler recomputes its fixed buffer every step (no KV cache).
Prints STEP and RESULT lines; ``--json`` writes them. Exit 1 when a step is not bitwise.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from truestar import onpolicy as OP  # noqa: E402
from truestar.models.loader import from_pretrained  # noqa: E402
from truestar.onpolicy.programs import with_fields  # noqa: E402
from truestar.onpolicy.tp import tp_generate, tp_score  # noqa: E402


def tree_map(f, t, *rest):
    if isinstance(t, dict):
        return {k: tree_map(f, v, *[r[k] for r in rest]) for k, v in t.items()}
    return f(t, *rest)


def float_leaves(t, out=None):
    out = [] if out is None else out
    for k, v in t.items():
        if isinstance(v, dict):
            float_leaves(v, out)
        elif v.is_floating_point() and k != "inv":
            out.append(v)
    return out


def bit_diffs(a, b):
    return sum(int((x.view(np.int64) != y.view(np.int64)).sum()) for x, y in zip(a, b))


def prompts_of(folder, n, vocab):
    texts = ["Write one short sentence about the sea.", "List three prime numbers:", "The capital of France is",
             "def add(a, b):"]
    try:
        from truestar.serve.pretrained import tokenizer_of
        tok = tokenizer_of(folder, required=True)
        return [np.asarray(tok.encode(texts[i % len(texts)]), dtype=np.int64) for i in range(n)]
    except Exception:
        g = np.random.default_rng(7)
        return [g.integers(0, vocab, size=int(g.integers(5, 12))).astype(np.int64) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="a local folder or a Hub id (fetched)")
    ap.add_argument("--dtype", default="bf16", choices=["f32", "bf16"])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: gloo ranks (a smoke run)")
    ap.add_argument("--steps", type=int, default=1, help="optimizer steps (policies sampled: steps + 1)")
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=2)
    ap.add_argument("--gen", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    folder = a.model
    if not os.path.isdir(folder):
        from truestar.serve.pretrained import fetch
        folder = fetch(folder)
    t0 = time.time()
    out = {"model": a.model, "dtype": a.dtype, "tp": a.tp, "steps": [], "torch": torch.__version__,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
           if torch.cuda.is_available() else []}
    dev = a.device
    backend = "nccl" if dev == "cuda" else "gloo"
    lm32 = from_pretrained(folder, dtype="f32")
    ref = from_pretrained(folder, dtype=a.dtype)
    m32 = with_fields(lm32.model, row_segments=4)
    m = with_fields(ref.model, row_segments=4)                   # the one model definition, segmented
    master = tree_map(lambda t: t.to(dev), lm32.params)
    lv = float_leaves(master)
    for t in lv:
        t.requires_grad_(True)
    opt = torch.optim.AdamW(lv, lr=a.lr)

    def sampler_weights():                                      # on the host: each rank takes its slice
        return tree_map(lambda t, r: t.detach().to("cpu", r.dtype).clone(), master, ref.params)

    pm = OP.PolicyModel(m, device=dev)
    V = int(m.vocab)
    base = prompts_of(folder, a.prompts, V)
    prompts = [p for p in base for _ in range(a.group)]
    keys = list(range(len(prompts)))
    sw = sampler_weights()
    clock = OP.PolicyClock(sw, max_lag=0)
    ok = True
    for step in range(a.steps + 1):
        ts = time.time()
        rolls = tp_generate(m, sw, prompts, a.gen, a.tp, device=dev, ranks="process", backend=backend,
                            temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, seed=2000 + step,
                            row_ids=keys, version=clock.current)
        t_sample = time.time() - ts
        swc = tree_map(lambda t: t.to(dev), sw)
        ts = time.time()
        lps = tp_score(m, swc, rolls, 1, device=dev, clock=clock)
        t_score = time.time() - ts
        whole = pm.score(swc, rolls)
        sl = [r.logprobs for r in rolls]
        n = sum(len(x) for x in sl)
        nd = bit_diffs(sl, lps)
        same = OP.rollouts_equal(sl, lps)
        ratio = np.concatenate([np.exp(x - y) for x, y in zip(lps, sl)])
        kl = float(np.mean(np.concatenate([np.exp(y - x) - (y - x) - 1 for x, y in zip(lps, sl)])))
        rec = {"step": step, "policy_step": int(rolls[0].version.step), "tokens": n, "differ": nd,
               "bitwise": bool(same),
               "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()), "k3_kl": kl,
               "whole_program_differ": bit_diffs(sl, whole), "sample_s": round(t_sample, 2),
               "score_s": round(t_score, 2)}
        ok = ok and same
        print(f"STEP {step}: policy step {rec['policy_step']}, sampler TP {a.tp} over {backend} vs trainer TP 1: {n} "
              f"tokens, bitwise {same} ({n - nd}/{n}), ratio min {rec['ratio_min']!r} max {rec['ratio_max']!r}, "
              f"k3 KL {kl!r}; whole trainer program differs on {rec['whole_program_differ']}/{n}", flush=True)
        out["steps"].append(rec)
        if step == a.steps:
            break
        reward = np.array([float(np.mean(r.tokens % 2 == 0)) for r in rolls])
        adv = np.zeros(len(rolls))
        for g0 in range(0, len(rolls), a.group):
            grp = reward[g0:g0 + a.group]
            adv[g0:g0 + a.group] = (grp - grp.mean()) / (grp.std() + 1e-6)
        ids = [np.concatenate([r.prompt, r.tokens]) for r in rolls]
        L = max(len(x) for x in ids)
        x = torch.zeros(len(ids), L, dtype=torch.long)
        for b, s in enumerate(ids):
            x[b, :len(s)] = torch.from_numpy(s)
        with torch.device(dev):
            lg = m32(master, x[:, :-1].to(dev), torch.arange(L - 1, device=dev)).float()
        terms = []
        for b, r in enumerate(rolls):
            P, k = len(r.prompt), len(r.tokens)
            z = lg[b, P - 1:P - 1 + k] / r.temperature
            mk = OP.unpack_mask(r.masks, V)
            if mk is not None:
                z = z.masked_fill(~torch.from_numpy(mk).to(dev), float("-inf"))
            lp_new = torch.log_softmax(z, -1).gather(-1, torch.from_numpy(r.tokens).to(dev)[:, None])[:, 0]
            w = torch.from_numpy(np.exp(lps[b] - r.logprobs)).to(dev, torch.float32)   # exactly 1
            rt = torch.exp(lp_new - lp_new.detach()) * w
            A = float(adv[b])
            terms.append(-torch.minimum(rt * A, torch.clamp(rt, 1 - a.clip, 1 + a.clip) * A))
        loss = torch.cat(terms).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sw = sampler_weights()
        clock.advance(sw)
        print(f"  update: loss {float(loss):.5f}, reward {reward.mean():.4f}", flush=True)
    out["bitwise"] = ok
    out["seconds"] = round(time.time() - t0, 1)
    print(f"RESULT bitwise: {ok}, tp {a.tp}, steps {a.steps}, {out['seconds']} s", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
