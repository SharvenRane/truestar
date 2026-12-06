"""Certify rate experiment (edge research bet 1): how many greedy next token decisions of a ~1B
model certify against float64, and is the shadow test ever wrong?

    python scripts/decisions_rate_1b.py MODEL_DIR out.json [--dtype bfloat16] [--seqs 8] [--len 256]
        [--samples 16] [--batch 2] [--text docs]

Teacher forced: the next token decision at every position of SEQS sequences of LEN tokens of
English text (the repo's docs). Per batch: one plain run, SAMPLES shadow runs (Perturb), one
streamed float64 run (the truth). Each row (position) gets, for S in 4, 8 and SAMPLES (first S
shadows): the Bonferroni shadow test (alpha 1e-3 over the vocabulary), the same test at a fixed
lambda of 8, and the rigorous head only bound (conditional on the hidden state). Reported: rates,
certified but wrong (must be 0), the calibration ratio |plain gap - float64 gap| / shadow sigma for
the 5 closest rivals, and the cost of each phase.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import torch

from truestar.decisions.core import SCORE_ROUNDOFF
from truestar.decisions import Perturb, certify_bound, certify_shadow, float64_run, head_bound

F64 = torch.float64


def text_tokens(tok, root: str, n: int) -> torch.Tensor:
    parts = []
    for p in sorted(glob.glob(os.path.join(root, "*.md"))):
        with open(p, encoding="utf-8", errors="ignore") as f:
            parts.append(f.read())
    ids = tok("\n\n".join(parts), return_tensors="pt").input_ids[0]
    if ids.numel() < n:
        raise SystemExit(f"not enough text: {ids.numel()} tokens < {n}")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--text", default="docs")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dt = getattr(torch, a.dtype)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, attn_implementation="eager")
    model.eval()
    ids = text_tokens(tok, a.text, a.seqs * a.len)
    # spread the sequences over the corpus
    stride = (ids.numel() - a.len) // max(1, a.seqs - 1) if a.seqs > 1 else 0
    seqs = torch.stack([ids[i * stride:i * stride + a.len] for i in range(a.seqs)])
    V = model.config.vocab_size
    head = model.get_output_embeddings()
    captured = {}
    head.register_forward_hook(lambda m, inp, out: captured.__setitem__("h", inp[0].detach()))
    S_list = sorted({s for s in (4, 8, a.samples) if s <= a.samples})
    rows = {"plain_vs_f64_flips": 0, "n": 0}
    stats = {S: {"bonf": 0, "bonf_wrong": 0, "lam8": 0, "lam8_wrong": 0, "ratio_max": 0.0, "ratios": []}
             for S in S_list}
    stats_head = {"cert": 0, "wrong": 0}
    sec = {"plain": 0.0, "shadow": 0.0, "float64": 0.0}
    print(f"model {a.model} dtype {a.dtype} V {V} seqs {a.seqs} len {a.len} samples {a.samples}", flush=True)
    for b0 in range(0, a.seqs, a.batch):
        x = seqs[b0:b0 + a.batch]
        t0 = time.perf_counter()
        with torch.no_grad():
            z0 = model(x).logits.detach()
        sec["plain"] += time.perf_counter() - t0
        hb = head_bound(head.weight, captured["h"], dt, torch.float32,
                        getattr(head, "bias", None))
        t0 = time.perf_counter()
        shadows = []
        for s in range(a.samples):
            g = torch.Generator().manual_seed(7919 * b0 + s)
            with torch.no_grad(), Perturb(g):
                shadows.append(model(x).logits.detach())
        sec["shadow"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        z64 = float64_run(model, (x,)).logits.detach()
        sec["float64"] += time.perf_counter() - t0
        zr = z0.reshape(-1, V)
        z64r = z64.reshape(-1, V)
        d0 = zr.argmax(-1)
        d64 = z64r.argmax(-1)
        wrong = d0 != d64
        rows["plain_vs_f64_flips"] += int(wrong.sum())
        rows["n"] += d0.numel()
        h = certify_bound(z0, hb)
        stats_head["cert"] += int(h.certified.sum())
        stats_head["wrong"] += int((h.certified & wrong).sum())
        for S in S_list:
            sh = shadows[:S]
            t = certify_shadow(z0, sh)
            stats[S]["bonf"] += int(t.certified.sum())
            stats[S]["bonf_wrong"] += int((t.certified & wrong).sum())
            t8 = certify_shadow(z0, sh, lam=8.0)
            stats[S]["lam8"] += int(t8.certified.sum())
            stats[S]["lam8_wrong"] += int((t8.certified & wrong).sum())
            # calibration on the 5 closest rivals by plain gap
            zf = zr.to(F64)
            gap0 = zf.gather(1, d0[:, None]) - zf
            gap0.scatter_(1, d0[:, None], float("inf"))
            near = torch.topk(-gap0, 5, dim=1).indices
            g0 = gap0.gather(1, near)
            z64f = z64r.to(F64)
            g64 = z64f.gather(1, d0[:, None]) - z64f.gather(1, near)
            gs = torch.stack([s.reshape(-1, V).to(F64).gather(1, d0[:, None]) - s.reshape(-1, V).to(F64).gather(1, near)
                              for s in sh])
            sig = gs.std(dim=0, unbiased=True).clamp_min(1e-300)
            floor = SCORE_ROUNDOFF.get(z0.dtype, 0.0) * (zf.gather(1, d0[:, None]).abs() + zf.gather(1, near).abs())
            # multiples of sigma the error needs beyond the hard storage rounding
            ratio = ((g0 - g64).abs() - floor).clamp_min(0) / sig
            stats[S]["ratio_max"] = max(stats[S]["ratio_max"], float(ratio.max()))
            stats[S]["ratios"].append(ratio.reshape(-1))
        done = min(a.seqs, b0 + a.batch)
        print(f"[{done}/{a.seqs}] n {rows['n']} flips {rows['plain_vs_f64_flips']} "
              + " ".join(f"S{S} {stats[S]['bonf'] / rows['n']:.4f}/{stats[S]['lam8'] / rows['n']:.4f}" for S in S_list)
              + f" head {stats_head['cert'] / rows['n']:.4f} sec {json.dumps({k: round(v, 1) for k, v in sec.items()})}",
              flush=True)
    n = rows["n"]
    res = {"model": a.model, "dtype": a.dtype, "vocab": V, "seqs": a.seqs, "len": a.len, "decisions": n,
           "plain_vs_float64_flips": rows["plain_vs_f64_flips"], "seconds": sec,
           "head_only": {"rate": stats_head["cert"] / n, "certified_but_wrong": stats_head["wrong"]},
           "torch": torch.__version__, "threads": torch.get_num_threads()}
    for S in S_list:
        r = torch.cat(stats[S]["ratios"])
        q = torch.quantile(r[: min(r.numel(), 1 << 24)].float(), torch.tensor([0.5, 0.99, 0.999]))
        from truestar.decisions import shadow_lambda
        res[f"S{S}"] = {"lambda_bonferroni": shadow_lambda(S, V - 1),
                        "rate_bonferroni": stats[S]["bonf"] / n, "certified_but_wrong_bonferroni": stats[S]["bonf_wrong"],
                        "rate_lambda8": stats[S]["lam8"] / n, "certified_but_wrong_lambda8": stats[S]["lam8_wrong"],
                        "calibration_ratio_max": stats[S]["ratio_max"],
                        "calibration_ratio_q50_q99_q999": [float(v) for v in q],
                        "cost_x_plain": 1 + S * sec["shadow"] / max(1e-9, sec["plain"]) / a.samples,
                        }
    res["float64_x_plain"] = sec["float64"] / max(1e-9, sec["plain"])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
