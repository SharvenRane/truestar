"""Replay the adaptive stopping rule (truestar_bench_stop) on benchmark rows measured before it existed.

Two kinds of evidence, kept apart in the output:

* RAW replay: rows whose files kept every sample in order. The rule reads the rounds in their
  recorded order and stops where it would have stopped; its verdict and zone are compared with the
  verdict and zone of the full recorded row (what the fixed rule reported).
* SIMULATED replay: rows that kept only summary numbers (median with p10..p90, or min..max, and the
  sample count). Each side is modelled as log normal noise around its recorded median with the
  recorded spread; 200 synthetic rows per case; the adaptive rule and the fixed rule each judge the
  same synthetic rows. Reported: how often they agree, how often the adaptive rule stopped early
  in a different zone than the TRUE (recorded) ratio, and the mean rounds used.

usage: python scripts/bench_stop_replay.py --raw-round PATH... --raw-kaggle DIR --sim-json PATH... --out out.json
CPU only.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import truestar_bench_stop as ST  # noqa: E402

Z = 1.2815515655446004      # standard normal 90th percentile


def judge_raw(label, t_rounds, b_rounds, thresholds, n_boot):
    full = ST.pair_stats(t_rounds, b_rounds, 0.99, thresholds, n_boot=1000)
    r = ST.simulate(t_rounds, b_rounds, thresholds=thresholds, n_boot=n_boot)
    p = r["pairs"]["t|b"]
    same_verdict = p["verdict"] == full["verdict"]
    same_zone = ST.zone(p["ratio"], thresholds) == ST.zone(full["ratio"], thresholds)
    return {"row": label, "recorded_rounds": len(t_rounds), "rounds_used": r["rounds_used"],
            "stopped_early": r["stopped_early"], "decisive": r["decisive"],
            "full_ratio": round(full["ratio"], 4), "full_verdict": full["verdict"],
            "adaptive_ratio": round(p["ratio"], 4), "adaptive_verdict": p["verdict"],
            "same_verdict": same_verdict, "same_zone": same_zone}


def raw_round_files(paths, thresholds, n_boot):
    """b32decode driver files: samples_ms_per_step['<tree>|<tool>|<B>|<lp>'], one sample per round,
    every key of a file taken in the same interleaved rounds."""
    out = []
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        s = d["samples_ms_per_step"]
        keys = {tuple(k.split("|")) for k in s}
        for tree, tool, B, lp in sorted(keys):
            if tool != "serve":
                continue
            ours = [[x] for x in s[f"{tree}|serve|{B}|{lp}"]]
            eager = s.get(f"{tree}|eager|{B}|{lp}")
            if eager:
                out.append(judge_raw(f"{os.path.basename(p)} {tree} serve vs eager B{B} lp{lp}", ours,
                                     [[x] for x in eager], thresholds, n_boot))
            if tree == "now" and f"before|serve|{B}|{lp}" in s:
                out.append(judge_raw(f"{os.path.basename(p)} now vs before serve B{B} lp{lp} (A/B)", ours,
                                     [[x] for x in s[f"before|serve|{B}|{lp}"]], thresholds, n_boot))
    return out


def raw_kaggle(d, thresholds, n_boot):
    """Kaggle T4 decode: results/<engine>_r<k>.json with samples_s[<case>] (8 per run, 3 runs, one
    process per engine run: NOT interleaved; paired by run and sample index)."""
    out = []
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, "results", "*_r*.json"))):
        eng, k = os.path.basename(f)[:-5].rsplit("_r", 1)
        runs.setdefault(eng, {})[int(k)] = json.load(open(f, encoding="utf-8")).get("samples_s", {})
    if "truestar" not in runs:
        return out
    ts = runs["truestar"]
    for eng, er in runs.items():
        if eng == "truestar":
            continue
        ks = sorted(set(ts) & set(er))
        cases = set.intersection(*(set(ts[k]) & set(er[k]) for k in ks)) if ks else set()
        for c in sorted(cases):
            t = [[x] for k in ks for x in ts[k][c]]
            b = [[x] for k in ks for x in er[k][c]]
            n = min(len(t), len(b))
            if n >= 2:
                out.append(judge_raw(f"kaggle T4 truestar vs {eng} {c} (separate processes)", t[:n], b[:n],
                                     thresholds, n_boot))
    return out


def sigma_from(side):
    """Log scale sample spread from a summary: p10..p90 (normal quantiles) or min..max (range of n)."""
    med = side["median"]
    if side.get("p10") and side.get("p90") and side["p90"] > side["p10"]:
        return max(1e-4, math.log(side["p90"] / side["p10"]) / (2 * Z))
    if side.get("min") and side.get("max") and side["max"] > side["min"]:
        n = max(2, side.get("n", 20))
        expected_range = 2 * math.sqrt(2 * math.log(n)) if n > 2 else 1.13
        return max(1e-4, math.log(side["max"] / side["min"]) / expected_range)
    return 0.01


def simulate_pair(label, t, b, rounds, per_round, thresholds, reps, seed, n_boot):
    rng = random.Random(seed)
    true_ratio = b["median"] / t["median"]
    true_zone = ST.zone(true_ratio, thresholds)
    st, sb = sigma_from(t), sigma_from(b)
    agree = early = wrong_early = used = amb_fixed = 0
    for _ in range(reps):
        tr = [[t["median"] * math.exp(rng.gauss(0, st)) for _ in range(per_round)] for _ in range(rounds)]
        br = [[b["median"] * math.exp(rng.gauss(0, sb)) for _ in range(per_round)] for _ in range(rounds)]
        fixed = ST.verdict(ST._median([x for r in br for x in r]) / ST._median([x for r in tr for x in r]))
        r = ST.simulate(tr, br, thresholds=thresholds, n_boot=n_boot)
        p = r["pairs"]["t|b"]
        agree += p["verdict"] == fixed
        used += r["rounds_used"]
        if r["stopped_early"]:
            early += 1
            wrong_early += ST.zone(p["ratio"], thresholds) != true_zone
        amb_fixed += r["ambiguous_at_max"]
    return {"row": label, "true_ratio": round(true_ratio, 4), "true_verdict": ST.verdict(true_ratio),
            "rounds": rounds, "per_round": per_round, "sigma_t": round(st, 4), "sigma_b": round(sb, 4),
            "reps": reps, "verdict_agrees_with_fixed": agree / reps, "stopped_early": early / reps,
            "early_in_wrong_zone": wrong_early / reps, "ambiguous_at_max": amb_fixed / reps,
            "mean_rounds_used": round(used / reps, 2)}


def sim_rows(path):
    """(label, truestar side summary, baseline summary, rounds, per_round) from the G14/PC JSON files
    of bench_decode_gap (rows[].times), bench_attention_fwdbwd (rows[].sides) and bench_gapinfer."""
    d = json.load(open(path, encoding="utf-8"))
    rows = d if isinstance(d, list) else d.get("rows", [])
    base = os.path.basename(path)
    for r in rows:
        if not isinstance(r, dict):
            continue
        if "times" in r and isinstance(r["times"], dict):          # decode_gap / gapinfer
            tm = r["times"]
            ours = [k for k in tm if k.startswith("truestar") and "_before" not in k and isinstance(tm[k], dict)]
            bases = [k for k in tm if not k.startswith("truestar") and isinstance(tm[k], dict)]
            n = next((tm[k].get("n") or tm[k].get("samples") for k in tm if isinstance(tm[k], dict)), 20)
            per = 3 if "G" in next(iter(tm.values())) else 1
            for o in ours:
                for bb in bases:
                    t, b = tm[o], tm[bb]
                    if "median_ms" not in t or "median_ms" not in b:
                        continue
                    lab = f"{base} {r.get('what', r.get('case', ''))} {r.get('dtype', '')} B{r.get('B', '')} N{r.get('N', '')} {o} vs {bb}"
                    yield (lab, {"median": t["median_ms"], "p10": t.get("p10_ms"), "p90": t.get("p90_ms"), "n": n},
                           {"median": b["median_ms"], "p10": b.get("p10_ms"), "p90": b.get("p90_ms"), "n": n},
                           max(1, int(n) // per), per)
        elif "sides" in r:                                          # attention fwd+bwd
            sd = r["sides"]
            for what in ("fwdbwd_ms", "bwd_ms"):
                ours = [k for k in sd if k.startswith("truestar") and "_before" not in k and what in sd[k]]
                bases = [k for k in sd if not k.startswith("truestar") and what in sd.get(k, {})]
                for o in ours:
                    for bb in bases:
                        t, b = sd[o][what], sd[bb][what]
                        lab = f"{base} {r.get('dtype')} S{r.get('S')} D{r.get('D')} {'causal' if r.get('causal') else 'full'} {what[:-3]} {o} vs {bb}"
                        yield lab, dict(t, n=t.get("n", 25)), dict(b, n=b.get("n", 25)), 5, 5


def lumen_rows(path):
    for line in open(path, encoding="utf-8", errors="replace"):
        if "RESULT {" not in line:
            continue
        r = json.loads(line[line.index("RESULT ") + 7:])
        res = r["results"]
        for bb in [k for k in res if k != "lumen"]:
            t, b = res["lumen"], res[bb]
            yield (f"{os.path.basename(path)} {r['kind']} {r['M']}x{r['N']}x{r['K']} {r['dtype']} lumen vs {bb}",
                   {"median": t["med"], "min": t["min"], "max": t["max"], "n": t["n"]},
                   {"median": b["med"], "min": b["min"], "max": b["max"], "n": b["n"]}, t["n"], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-round", nargs="*", default=[])
    ap.add_argument("--raw-kaggle", nargs="*", default=[])
    ap.add_argument("--sim-json", nargs="*", default=[])
    ap.add_argument("--sim-lumen-log", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    report = {}
    for name, th in (("default", ST.THRESHOLDS), ("gate_only", ST.GATE_THRESHOLDS)):
        raw = raw_round_files(a.raw_round, th, a.n_boot)
        for d in a.raw_kaggle:
            raw += raw_kaggle(d, th, a.n_boot)
        sims = []
        seed = 0
        for p in a.sim_json:
            for lab, t, b, rounds, per in sim_rows(p):
                seed += 1
                sims.append(simulate_pair(lab, t, b, rounds, per, th, a.reps, seed, a.n_boot))
        for p in a.sim_lumen_log:
            for lab, t, b, rounds, per in lumen_rows(p):
                seed += 1
                sims.append(simulate_pair(lab, t, b, rounds, per, th, a.reps, seed, a.n_boot))
        report[name] = {"thresholds": list(th), "raw": raw, "simulated": sims}
        nr = len(raw)
        print(f"[{name}] raw rows {nr}: same verdict {sum(r['same_verdict'] for r in raw)}/{nr}, same zone "
              f"{sum(r['same_zone'] for r in raw)}/{nr}, rounds {sum(r['rounds_used'] for r in raw)}/"
              f"{sum(r['recorded_rounds'] for r in raw)}", flush=True)
        if sims:
            print(f"[{name}] simulated pairs {len(sims)}: mean agreement "
                  f"{sum(s['verdict_agrees_with_fixed'] for s in sims) / len(sims):.4f}, early in wrong zone max "
                  f"{max(s['early_in_wrong_zone'] for s in sims):.4f}, rounds "
                  f"{sum(s['mean_rounds_used'] for s in sims):.0f}/{sum(s['rounds'] for s in sims)}", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
