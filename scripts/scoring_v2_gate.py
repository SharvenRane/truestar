"""Scoring v2 over the rows of the v2 gate passes (docs: reports/SCORING_V2.md section 2).

    python scripts/scoring_v2_gate.py --results DIR [--md OUT.md] [--json OUT.json]

DIR holds JSON lines of rows (one side of one row each), for example the ``rows`` of every stamped file
written by ``bench_run.py -- scripts/bench_v2_<group>.py``. Every set (ts, pt, jx) is read from them, so no
official v1 file is needed: a gate pass times Truestar, PyTorch and JAX on every row.

Rules (SCORING_V2.md 2.2): per row and framework the best side (information sides left out); the ratio of a
framework is the minimum over the other two of their time over its own (flipped when higher is better);
WIN at 1.15 or more, LOSS below 0.95, else TIE; a framework with no time on a row is a LOSS; a row with fewer
than two timed frameworks is dropped. The 63 conv layer rows of S2 are one row (geomean of the layers, only
when a framework has all of them). A group rate is the mean over its sets of the set's mean row rate; points
are weight times rate. A set without rows is PENDING, and a total with a PENDING set is not quotable.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

W = dict(S1=6, S2=3, S3=4, S4=6, S5=2, S6=3, S7=3, S8=2, A1=5, A2=5, A8=3)
FW = ("truestar", "torch", "jax")
SETS = ("ts", "pt", "jx")
RATE = {"WIN": 1.0, "TIE": 0.5, "LOSS": 0.0}


def verdict(r):
    return "LOSS" if r < 0.95 else "WIN" if r >= 1.15 else "TIE"


def load(path):
    """{group: {set: {row: {fw: {"best": (value, side) or None, "errors": [...], "hb": bool}}}}}"""
    T = {}
    for f in sorted(glob.glob(os.path.join(path, "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            fw = r.get("framework")
            if fw not in FW or r.get("group") not in W or r.get("set") not in SETS or r.get("info"):
                continue
            cell = T.setdefault(r["group"], {}).setdefault(r["set"], {}).setdefault(r["row"], {}).setdefault(
                fw, {"best": None, "errors": [], "hb": False})
            cell["hb"] = cell["hb"] or bool(r.get("higher_better"))
            if r.get("error") or r.get("ms") is None:
                cell["errors"].append(f"{r.get('side')}: {str(r.get('error'))[:160]}")
                continue
            v = float(r["ms"])
            if cell["best"] is None or (v > cell["best"][0] if cell["hb"] else v < cell["best"][0]):
                cell["best"] = (v, r.get("side"))
    return T


def rate_row(t, hb):
    have = {f: v for f, v in t.items() if v is not None}
    if len(have) < 2:
        return None
    out = {}
    for f in FW:
        if t.get(f) is None:
            out[f] = (None, "LOSS")
            continue
        r = min((t[f] / o) if hb else (o / t[f]) for g, o in have.items() if g != f)
        out[f] = (r, verdict(r))
    return out


def gm(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def score(T):
    S, rows_out = {}, {}
    for grp in W:
        g = {"sets": {}, "fw": {}}
        per = {f: {} for f in FW}
        errors = 0
        for st in SETS:
            rows = {n: ({f: (c[f]["best"][0] if f in c and c[f]["best"] else None) for f in FW},
                        any(x["hb"] for x in c.values()), c)
                    for n, c in T.get(grp, {}).get(st, {}).items()}
            if grp == "S2" and st == "ts":
                conv = {n: v for n, v in rows.items() if n.startswith("conv ")}
                if conv:
                    rows = {n: v for n, v in rows.items() if n not in conv}
                    tt = {f: (gm([v[0][f] for v in conv.values()]) if all(v[0][f] is not None for v in conv.values()) else None)
                          for f in FW}
                    rows["S2_conv_bwd %d layers (geomean of layer times)" % len(conv)] = (tt, False, {})
            scored, dropped = {}, []
            for n, (t, hb, c) in rows.items():
                errors += sum(len(x["errors"]) for x in c.values())
                rr = rate_row(t, hb)
                (dropped.append(n) if rr is None else scored.__setitem__(n, (t, rr)))
            g["sets"][st] = {"rows": len(scored), "dropped": len(dropped)}
            rows_out[(grp, st)] = scored
            for f in FW:
                vs = [rr[f][1] for _, rr in scored.values()]
                per[f][st] = ({"W": vs.count("WIN"), "T": vs.count("TIE"), "L": vs.count("LOSS"),
                               "rate": sum(RATE[v] for v in vs) / len(vs)} if vs else None)
        for f in FW:
            present = [p["rate"] for p in per[f].values() if p]
            rate = sum(present) / len(present) if present else None
            g["fw"][f] = {"per": per[f], "rate": rate, "points": None if rate is None else W[grp] * rate}
        g["pending"] = [f"{st} set: no rows" for st in SETS if not g["sets"][st]["rows"]]
        g["error_sides"] = errors
        S[grp] = g
    return S, rows_out


def table(S):
    out = ["| group | w | Truestar pts | PyTorch pts | JAX pts | W/T/L Truestar (ts,pt,jx) | sets with rows | pending | error sides |",
           "|---|---|---|---|---|---|---|---|---|"]
    tot = {f: 0.0 for f in FW}
    pend = False
    for grp in W:
        g = S[grp]
        pts = []
        for f in FW:
            p = g["fw"][f]["points"]
            pts.append("-" if p is None else f"{p:.2f}")
            tot[f] += p or 0.0
        wtl = "; ".join("-" if g["fw"]["truestar"]["per"][st] is None else "{W}/{T}/{L}".format(**g["fw"]["truestar"]["per"][st]) for st in SETS)
        have = ",".join(st for st in SETS if g["sets"][st]["rows"])
        pend = pend or bool(g["pending"])
        out.append(f"| {grp} | {W[grp]} | " + " | ".join(pts) + f" | {wtl} | {have} | {'; '.join(g['pending']) or 'none'} | {g['error_sides']} |")
    out.append(f"| **sum** | 42 | **{tot['truestar']:.2f}** | **{tot['torch']:.2f}** | **{tot['jax']:.2f}** | | | | |")
    out.append("")
    out.append("Total NOT QUOTABLE (a set has no rows: PENDING)" if pend else "No PENDING set (quotable only if every gate file is QUOTABLE under benchspec --check)")
    return "\n".join(out), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--md", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    S, rows = score(load(a.results))
    text, tot = table(S)
    print(text)
    if a.md:
        det = []
        for (grp, st), scored in rows.items():
            if not scored:
                continue
            det.append(f"\n#### {grp} {st}\n\n| row | Truestar | PyTorch | JAX | Truestar | PyTorch | JAX |\n|---|---|---|---|---|---|---|")
            for n, (t, rr) in scored.items():
                c = lambda f: "fail" if t[f] is None else f"{t[f]:.4g}"
                q = lambda f: rr[f][1] if rr[f][0] is None else f"{rr[f][0]:.3f} {rr[f][1]}"
                det.append(f"| {n} | {c('truestar')} | {c('torch')} | {c('jax')} | {q('truestar')} | {q('torch')} | {q('jax')} |")
        open(a.md, "w", encoding="utf-8").write(text + "\n" + "\n".join(det) + "\n")
    if a.json:
        json.dump({"summary": S, "totals": tot}, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
