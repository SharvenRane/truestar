"""A few on policy RL steps where the trainer's and the sampler's logprobs are bitwise equal every step.

Each step: sample (the sampler's compiled programs: left padded prefill in pieces, lockstep decode,
top k / top p masks, routes on a routed model, a policy version tag), score (the trainer's compiled
teacher forced forward over the right padded batch, the sampler's masks and routes replayed, the
staleness check), update (a policy gradient step, AdamW on float32 masters through the same model
source in PyTorch autograd; the same for every arm), delta sync (only the changed words of the
sampler's weights, hash checked).

Arms, timed per phase in one process, interleaved per step:
  invariant  Truestar compiled programs, the policy invariant executor (bitwise trainer == sampler)
  default    Truestar compiled programs, the default executor
  eager      the same model source run eagerly through PyTorch

Usage: python scripts/rl_bitwise_demo.py --device cuda --dtype bf16 --steps 4 [--moe] [--size small]
Prints one line per step and arm, then a summary of seconds per phase and the overhead ratios.

Hybrid rows (imported Hugging Face hybrids, transformers 5.x): --hybrid qwen3_next,qwen3_5,mamba2 imports each
test family (testing_hf, random weights) as the anchored cached decoder (hf_cache.import_decoder(decode="trainer"))
and the trainer's whole sequence forward (hf_cache.import_trainer), compiles both on
CompiledExecutor(policy_invariant=True), samples, and prints per family whether every sampled token's logprob is
bitwise the trainer's. A correctness row only: it prints no timings (docs/LINEAR_ATTENTION.md section 16).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from truestar import onpolicy as OP  # noqa: E402
from truestar.compiler import CompiledExecutor  # noqa: E402
from truestar.models import build_model, decoder_config  # noqa: E402

SIZES = {"tiny": dict(vocab=512, dim=128, depth=2, heads=4, kv=2, hd=32, ffn=256),
         "small": dict(vocab=8192, dim=512, depth=4, heads=8, kv=4, hd=64, ffn=1536),
         "medium": dict(vocab=32000, dim=1024, depth=8, heads=16, kv=8, hd=64, ffn=2816)}


def build(size, dtype, moe):
    s = SIZES[size]
    raw = dict(model_type="qwen3_moe" if moe else "qwen3", vocab_size=s["vocab"], hidden_size=s["dim"],
               intermediate_size=s["ffn"], num_hidden_layers=s["depth"], num_attention_heads=s["heads"],
               num_key_value_heads=s["kv"], head_dim=s["hd"], max_position_embeddings=4096, rms_norm_eps=1e-6,
               rope_theta=1e6, tie_word_embeddings=False)
    if moe:
        raw.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=s["ffn"] // 4, norm_topk_prob=True)
    return build_model(decoder_config(raw), dtype), build_model(decoder_config(raw), "f32")


def tree_map(f, t):
    return {k: tree_map(f, v) for k, v in t.items()} if isinstance(t, dict) else f(t)


def leaves(t, out=None):
    out = [] if out is None else out
    for k, v in t.items():
        if isinstance(v, dict):
            leaves(v, out)
        elif v.is_floating_point() and k != "inv":
            out.append(v)
    return out


class Timer:
    def __init__(self, dev):
        self.dev, self.t = dev, {}

    def __call__(self, arm, phase, fn):
        if self.dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        if self.dev == "cuda":
            torch.cuda.synchronize()
        self.t.setdefault(arm, {}).setdefault(phase, []).append(time.perf_counter() - t0)
        return r


def hybrid_rows(names, device="cuda", dtype="float32", prompts=(7, 20), new=12, batch=3, temperature=1.0, seed=5):
    """One row per family and prompt length: sampled with the anchored cached decoder at ``temperature``,
    scored by the trainer's whole sequence forward; returns {(name, prompt): (equal tokens, tokens)}."""
    from truestar import testing_hf
    from truestar.ir import hf_cache
    out = {}
    for name in names:
        model = testing_hf.build_cached(name, torch.float32)
        ex_ids = testing_hf._ids(2, seq=6, seed=3)
        dec = hf_cache.import_decoder(model, ex_ids, name=name, decode="trainer")
        train = hf_cache.import_trainer(model, ex_ids, name)
        dec.compile(device, dtype, policy_invariant=True)
        trainer = CompiledExecutor(device, dtype, policy_invariant=True).prepare(train)
        for P in prompts:
            g = torch.Generator().manual_seed(seed)
            ids = testing_hf._ids(batch, seq=P, seed=seed).to(device)
            logits, states = dec.run_prefill(ids)
            last, toks, lps = logits[:, -1], [ids], []
            for i in range(new):
                lp = torch.log_softmax(last.double() / temperature, -1)
                nxt = torch.multinomial(lp.exp().cpu(), 1, generator=g).to(device)
                lps.append(lp.gather(-1, nxt))
                toks.append(nxt)
                if i + 1 < new:
                    logits, states = dec.run_step(nxt, states)
                    last = logits[:, -1]
            seq = torch.cat(toks, 1)
            tl = trainer([seq[:, :-1]])[0][:, P - 1:]
            t_lp = torch.log_softmax(tl.double() / temperature, -1).gather(-1, seq[:, P:, None])[..., 0]
            s_lp = torch.cat(lps, 1)
            eq = int((s_lp.contiguous().view(torch.int64) == t_lp.contiguous().view(torch.int64)).sum())
            out[(name, P)] = (eq, s_lp.numel())
            print(f"hybrid {name:10s} prompt {P:2d} {dtype}: trainer == sampler logprobs bitwise: {eq == s_lp.numel()} "
                  f"({eq}/{s_lp.numel()} tokens)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bf16", choices=["f32", "bf16"])
    ap.add_argument("--size", default="tiny", choices=sorted(SIZES))
    ap.add_argument("--moe", action="store_true")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=48)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--arms", default="invariant,default,eager")
    ap.add_argument("--hybrid", default="", help="comma separated cached families (qwen3_next,qwen3_5,mamba2): "
                                                 "the hybrid correctness rows only, no timings")
    a = ap.parse_args()
    if a.hybrid:
        rows = hybrid_rows(a.hybrid.split(","), a.device, {"f32": "float32", "bf16": "bfloat16"}[a.dtype])
        ok = all(e == n for e, n in rows.values())
        print(f"hybrid rows: {'ALL BITWISE' if ok else 'NOT BITWISE'}")
        sys.exit(0 if ok else 1)
    dev, exdt = a.device, {"f32": "float32", "bf16": "bfloat16"}[a.dtype]
    tdt = {"f32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    m, m32 = build(a.size, a.dtype, a.moe)
    master = tree_map(lambda t: t.to(dev), m32.init(0))   # float32 masters on the device
    lv = leaves(master)
    for t in lv:
        t.requires_grad_(True)
    opt = torch.optim.AdamW(lv, lr=a.lr)

    def policy():
        return cast_tree(master, tdt, dev)

    sampler_p = policy()
    sender = OP.DeltaSender(sampler_p)
    clock = OP.PolicyClock(sampler_p, max_lag=0)
    arms = {}
    for name in a.arms.split(","):
        if name == "invariant":
            arms[name] = OP.PolicyModel(m, CompiledExecutor(dev, exdt, policy_invariant=True), device=dev)
        elif name == "default":
            arms[name] = OP.PolicyModel(m, CompiledExecutor(dev, exdt), device=dev)
        else:
            arms[name] = OP.PolicyModel(m, "torch", device=dev)
    g = torch.Generator().manual_seed(1)
    V = SIZES[a.size]["vocab"]
    T = Timer(dev)
    print(f"model {a.size} {'moe' if a.moe else 'dense'} {a.dtype} {dev}: {m.num_params():,} params, batch {a.batch}, "
          f"prompt <= {a.prompt}, gen {a.gen}, prefill chunk {a.chunk}", flush=True)
    # warm up: compile and the float64 first call check, outside the timings
    t0 = time.perf_counter()
    for name, pm in arms.items():
        pr = [torch.randint(0, V, (5,), generator=g) for _ in range(2)]
        r = pm.generate(sampler_p, pr, 2, temperature=1.0, seed=0, chunk=3)
        pm.score(sampler_p, r)
    print(f"warm up (compile + first call checks) {time.perf_counter() - t0:.1f} s", flush=True)
    sent = full = 0
    for step in range(a.steps):
        lens = torch.randint(a.prompt // 2, a.prompt + 1, (a.batch,), generator=g).tolist()
        prompts = [torch.randint(0, V, (n,), generator=g) for n in lens]
        res = {}
        for name, pm in arms.items():
            rolls = T(name, "sample", lambda: pm.generate(sampler_p, prompts, a.gen, temperature=1.0, top_k=50,
                                                         top_p=0.95, seed=100 + step, chunk=a.chunk,
                                                         version=clock.current))
            lps = T(name, "score", lambda: pm.score(sampler_p, rolls, clock=clock))
            same = OP.rollouts_equal([r.logprobs for r in rolls], lps)
            nd = sum(int((x.view(np.int64) != y.view(np.int64)).sum()) for x, y in zip([r.logprobs for r in rolls], lps))
            n = sum(len(x) for x in lps)
            res[name] = (rolls, lps, same)
            print(f"step {step} {name:9s}: trainer == sampler logprobs bitwise: {same} ({n - nd}/{n} tokens)",
                  flush=True)
        rolls, lps, _ = res[next(iter(arms))]

        def update():
            ids = [np.concatenate([r.prompt, r.tokens]) for r in rolls]
            L = max(len(x) for x in ids)
            x = torch.zeros(len(ids), L, dtype=torch.long)
            for b, s in enumerate(ids):
                x[b, :len(s)] = torch.from_numpy(s)
            with torch.device(dev):      # the model source's arange follows the device
                lg = m32(master_dev(), x[:, :-1].to(dev), torch.arange(L - 1, device=dev))
            lp = torch.log_softmax(lg.float(), -1).gather(-1, x[:, 1:].to(dev).unsqueeze(-1))[..., 0]
            w = torch.zeros_like(lp)
            adv = np.array([float(r.logprobs.mean()) for r in rolls])
            adv = adv - adv.mean()
            for b, r in enumerate(rolls):
                P = len(r.prompt)
                w[b, P - 1:P - 1 + len(r.tokens)] = float(adv[b])
            loss = -(w * lp).sum() / max(1, sum(len(r.tokens) for r in rolls))
            opt.zero_grad()
            loss.backward()
            opt.step()

        def master_dev():
            return master

        T("all", "update", update)
        newp = policy()

        def sync():
            d = sender.encode(newp, OP.PolicyVersion(clock.step + 1, ""))
            OP.apply_delta(sampler_p, d)
            return d
        d = T("all", "delta_sync", sync)
        clock.advance(newp)
        assert OP.param_digest(sampler_p) == clock.current.digest
        sent += d.nbytes
        full += d.full
        print(f"step {step} delta sync: {d.nbytes:,} of {d.full:,} bytes ({d.nbytes / d.full:.4%}), forms {d.forms}",
              flush=True)
    print(f"delta sync total: {sent:,} of {full:,} bytes ({sent / max(1, full):.4%})")
    print("seconds per step (median over steps):")
    med = {arm: {ph: float(np.median(v)) for ph, v in d.items()} for arm, d in T.t.items()}
    upd = sum(med.get("all", {}).values())
    for arm in arms:
        e2e = med[arm]["sample"] + med[arm]["score"] + upd
        print(f"  {arm:9s} sample {med[arm]['sample']:.4f}  score {med[arm]['score']:.4f}  update+sync {upd:.4f}  "
              f"end to end {e2e:.4f}")
    if "invariant" in arms:
        for base in [x for x in arms if x != "invariant"]:
            for ph in ("sample", "score"):
                print(f"  overhead invariant / {base} {ph}: {med['invariant'][ph] / med[base][ph]:.3f}x")
            e_i = med["invariant"]["sample"] + med["invariant"]["score"] + upd
            e_b = med[base]["sample"] + med[base]["score"] + upd
            print(f"  overhead invariant / {base} end to end: {e_i / e_b:.3f}x")


def cast_tree(t, dt, dev):
    """The sampler's weights: the masters cast to the model dtype (the rotary table stays float32)."""
    return {k: cast_tree(v, dt, dev) if isinstance(v, dict) else
            v.detach().to(dev, torch.float32 if k == "inv" else dt).clone() for k, v in t.items()}


if __name__ == "__main__":
    main()
