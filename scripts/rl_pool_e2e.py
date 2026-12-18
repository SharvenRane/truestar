"""End to end exact RL rollout pool: `truestar serve --rollout` servers sample, a trainer updates and
recomputes, and every sampled logprob equals the trainer's recomputation bit for bit.

Steps (docs/ONPOLICY.md, Rollout servers):
  1. start --servers rollout servers (`python -m truestar serve --rollout --wait-sync`, one process each)
     on the checkpoint folder, holding no policy;
  2. the trainer loads the same folder (float32 masters, Truestar's loader), casts them to the sampler
     dtype and pushes one full sync to every server (`RolloutPool.sync(full_delta(...))`);
  3. per step: the pool samples --prompts x --group rollouts (prompts split over the servers, each draw
     keyed by its row in the batch, top k / top p masks and policy versions returned), the trainer scores
     them with its own compiled programs (`PolicyModel.score`, the same model definition) and compares bits;
     then one GRPO style update (group normalized rewards, PPO clipped surrogate, importance weight
     exp(trainer - sampler) which is exactly 1, AdamW on the float32 masters through the same model source
     in PyTorch autograd), and a delta weight sync of only the changed words to every server;
  4. controls: a request that expects the new policy before the sync is refused (TS1831); the same tokens
     scored by the same source run eagerly through PyTorch (the baseline) are counted, not gated.

Prints one STEP line per step and a RESULT line; writes --json. Exit 0 only when every step is bitwise
equal and the refusal control fired.

Usage: python scripts/rl_pool_e2e.py --model HuggingFaceTB/SmolLM2-135M --device cuda --dtype bf16 --servers 2
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from truestar import onpolicy as OP  # noqa: E402
from truestar.models.loader import from_pretrained  # noqa: E402

_URL = re.compile(r"(http://[0-9.]+:\d+)/v1")


def start_servers(folder, n, dtype, device, log_dir):
    """n server processes; returns (procs, urls) once each prints its URL."""
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), PYTHONUNBUFFERED="1")
    procs, urls = [], []
    for i in range(n):
        log = open(os.path.join(log_dir, f"server{i}.log"), "w")
        p = subprocess.Popen([sys.executable, "-m", "truestar", "serve", "--rollout", "--model", folder, "--dtype", dtype,
                              "--device", device, "--port", "0", "--wait-sync"], stdout=subprocess.PIPE,
                             stderr=log, text=True, env=env)
        procs.append((p, log))
    for i, (p, _) in enumerate(procs):
        t0 = time.time()
        while True:
            line = p.stdout.readline()
            if not line:
                stop_servers(procs)
                raise SystemExit(f"server {i} exited before it listened (see server{i}.log)")
            m = _URL.search(line)
            if m:
                urls.append(m.group(1))
                print(f"server {i}: {line.strip()} ({time.time() - t0:.1f} s)", flush=True)
                break
    return procs, urls


def stop_servers(procs):
    for p, log in procs:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()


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


def prompts_of(folder, n, vocab, seed):
    texts = ["Write one short sentence about the sea.", "List three prime numbers:", "The capital of France is",
             "def add(a, b):", "Once upon a time", "Translate to French: good morning"]
    try:
        from truestar.serve.pretrained import tokenizer_of
        tok = tokenizer_of(folder, required=True)
        return [np.asarray(tok.encode(texts[i % len(texts)]), dtype=np.int64) for i in range(n)]
    except Exception:
        g = np.random.default_rng(seed)
        return [g.integers(0, vocab, size=int(g.integers(5, 12))).astype(np.int64) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a Hugging Face folder or Hub id")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bf16", choices=["f32", "bf16"])
    ap.add_argument("--servers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1, help="optimizer steps (rollouts are scored at steps + 1 policies)")
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--no-eager", action="store_true", help="skip the eager PyTorch scoring baseline")
    ap.add_argument("--json", default=None)
    ap.add_argument("--log-dir", default=".")
    a = ap.parse_args()
    dev = a.device
    folder = a.model
    if not os.path.isdir(folder):
        from truestar.serve.pretrained import fetch
        folder = fetch(folder)
    os.makedirs(a.log_dir, exist_ok=True)
    t0 = time.time()
    procs, urls = start_servers(folder, a.servers, a.dtype, dev, a.log_dir)
    out = {"model": a.model, "device": dev, "dtype": a.dtype, "servers": a.servers, "steps": [], "torch": torch.__version__}
    if dev == "cuda":
        out["gpu"] = torch.cuda.get_device_name(0)
    ok = True
    try:
        lm32 = from_pretrained(folder, dtype="f32")
        ref = from_pretrained(folder, dtype=a.dtype)            # the sampler dtype of every leaf
        m32 = lm32.model
        master = tree_map(lambda t: t.to(dev), lm32.params)
        lv = float_leaves(master)
        for t in lv:
            t.requires_grad_(True)
        opt = torch.optim.AdamW(lv, lr=a.lr)

        def sampler_weights():
            return tree_map(lambda t, r: t.detach().to(dev, r.dtype).clone(), master, ref.params)

        pm = OP.PolicyModel(ref.model, device=dev)                # the trainer's scorer: the servers' programs
        eager = None if a.no_eager else OP.PolicyModel(ref.model, executor="torch", device=dev)
        sw = sampler_weights()
        clock = OP.PolicyClock(sw, max_lag=0)
        pool = OP.RolloutPool(urls)
        d0 = OP.full_delta(sw, clock.current)
        t1 = time.time()
        pool.sync(d0)
        out["full_sync_bytes"] = d0.nbytes
        print(f"full sync {d0.nbytes:,} bytes to {a.servers} servers in {time.time() - t1:.1f} s; digest "
              f"{d0.digest[:12]}", flush=True)
        sender = OP.DeltaSender(sw)
        V = int(ref.model.vocab)
        base = prompts_of(folder, a.prompts, V, 7)
        prompts = [p for p in base for _ in range(a.group)]
        refused = False
        for step in range(a.steps + 1):
            ts = time.time()
            rolls = pool.rollouts(prompts, a.gen, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p,
                                  seed=1000 + step)
            t_sample = time.time() - ts
            ts = time.time()
            lps = pm.score(sw, rolls, clock=clock)
            t_score = time.time() - ts
            sl = [r.logprobs for r in rolls]
            n = sum(len(x) for x in sl)
            nd = bit_diffs(sl, lps)
            same = OP.rollouts_equal(sl, lps)
            ratio = np.concatenate([np.exp(x - y) for x, y in zip(lps, sl)])
            kl = float(np.mean(np.concatenate([np.exp(y - x) - (y - x) - 1 for x, y in zip(lps, sl)])))
            rec = {"step": step, "policy_step": int(rolls[0].version.step), "digest": rolls[0].version.digest,
                   "tokens": n, "differ": nd, "bitwise": bool(same), "ratio_min": float(ratio.min()),
                   "ratio_max": float(ratio.max()), "k3_kl": kl, "masks": sum(r.masks is not None for r in rolls),
                   "sample_s": round(t_sample, 3), "score_s": round(t_score, 3)}
            if eager is not None:
                el = eager.score(sw, rolls)
                rec["eager_differ"] = bit_diffs(sl, el)
                rec["eager_max_abs"] = float(max(np.abs(x - y).max() for x, y in zip(sl, el)))
            ok = ok and same
            msg = f"STEP {step}: policy step {rec['policy_step']}, {n} tokens, trainer == sampler bitwise: {same} " \
                  f"({n - nd}/{n}), ratio min {rec['ratio_min']!r} max {rec['ratio_max']!r}, k3 KL {kl!r}"
            if eager is not None:
                msg += f"; eager PyTorch scoring differs on {rec['eager_differ']}/{n} (max {rec['eager_max_abs']:.3g})"
            print(msg, flush=True)
            if step == a.steps:
                out["steps"].append(rec)
                break
            # GRPO style update on the float32 masters (any trainer; gradients are not claimed bitwise)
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
            loss_terms = []
            for b, r in enumerate(rolls):
                P, k = len(r.prompt), len(r.tokens)
                z = lg[b, P - 1:P - 1 + k] / r.temperature
                mk = OP.unpack_mask(r.masks, V)
                if mk is not None:
                    z = z.masked_fill(~torch.from_numpy(mk).to(dev), float("-inf"))
                lp_new = torch.log_softmax(z, -1).gather(-1, torch.from_numpy(r.tokens).to(dev)[:, None])[:, 0]
                w = torch.from_numpy(np.exp(lps[b] - r.logprobs)).to(dev, torch.float32)   # exactly 1
                ratio_t = torch.exp(lp_new - lp_new.detach()) * w
                A = float(adv[b])
                loss_terms.append(-torch.minimum(ratio_t * A, torch.clamp(ratio_t, 1 - a.clip, 1 + a.clip) * A))
            loss = torch.cat(loss_terms).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sw_new = sampler_weights()
            v = clock.advance(sw_new)
            d = sender.encode(sw_new, v)
            # control: a request that expects the new policy before the servers have it is refused
            pool.digest = d.digest
            try:
                pool.rollouts(prompts[:1], 1, seed=0)
            except OP.PolicyError as e:
                refused = refused or e.code == "TS1831"
                rec["refused_before_sync"] = e.code
            ts = time.time()
            pool.sync(d)
            rec.update(loss=float(loss), reward_mean=float(reward.mean()), delta_bytes=d.nbytes, delta_full=d.full,
                       delta_forms=d.forms, sync_s=round(time.time() - ts, 3))
            sw = sw_new
            print(f"  update: loss {float(loss):.5f}, reward {reward.mean():.4f}; delta sync {d.nbytes:,} of {d.full:,} "
                  f"bytes ({d.nbytes / d.full:.4%}) to {a.servers} servers, forms {d.forms}; refused before sync: "
                  f"{rec.get('refused_before_sync')}", flush=True)
            out["steps"].append(rec)
        ok = ok and (refused or a.steps == 0)
        out["refused_before_sync"] = refused
        out["bitwise"] = bool(ok)
        out["seconds"] = round(time.time() - t0, 1)
        print(f"RESULT bitwise: {ok}, steps {a.steps}, servers {a.servers}, refusal control fired: {refused}, "
              f"{out['seconds']} s", flush=True)
    except BaseException:
        ok = False
        raise
    finally:
        stop_servers(procs)
        if not ok:
            for i in range(a.servers):
                with open(os.path.join(a.log_dir, f"server{i}.log")) as f:
                    print(f"--- server{i}.log (tail)\n" + f.read()[-3000:], file=sys.stderr)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(out, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
