"""Tables from the raw JSON of the fair benchmark (fb_run.py).

    python fb_report.py --out OUT_DIR      # the fb_run.py output: writes tables.md (merged into REPORT.md), summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PEAK_TFLOPS_BF16 = 87.9     # RTX 5070 Ti dense FP16/BF16 with FP32 accumulate at 2452 MHz (NVIDIA whitepaper)
PEAK_GBS = 896.0
DEC_W_BYTES = 2 * (2048 * (2048 + 512 + 512 + 2048) + 3 * 2048 * 5632)


def work(w, c):
    """(flops, bytes) of one call, for the rows where a roofline number means something."""
    if w == "matmul":
        M, K, N = (16, 8192, 8192) if c == "bf16_m16" else (4096, 4096, 4096)
        el = 2 if "bf16" in c else 4
        return 2 * M * K * N, el * (M * K + K * N + M * N)
    if w == "attn":
        B, H, S, D = 4, 16, 2048, 64
        return 2 * B * H * S * S * D, 2 * 4 * B * H * S * D      # causal: half of 4 B H S^2 D
    if w in ("decode", "kvattn"):
        b, n = c.split("_")
        B, N = int(b[1:]), int(n[1:])
        kv = B * 4 * N * 128 * 2 * 2
        return None, kv + (DEC_W_BYTES if w == "decode" else 0)
    return None, None


def fnum(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:.0f}"
    if abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{nd}g}"


def err_of(r):
    e = r.get("errors") or {}
    if "grad_worst_max_rel_to_max" in e:
        return e.get("grad_worst_max_rel_to_max"), e.get("loss_rel")
    o = e.get("out") or {}
    return o.get("max_rel_to_max"), o.get("rel_l2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {}
    for p in glob.glob(os.path.join(a.out, "raw", "*.json")):
        r = json.load(open(p))
        rows[(r["workload"], r["cfg"], r["tool"], r.get("phase", "cold"))] = r
    groups = {}
    for (w, c, t, ph), r in rows.items():
        groups.setdefault((w, c), {}).setdefault(t, {})[ph] = r
    order = ["mlp", "tel", "resnet18", "decode", "kvattn", "matmul", "attn"]
    lines, summary = [], []
    for (w, c) in sorted(groups, key=lambda k: (order.index(k[0]), k[1])):
        g = groups[(w, c)]
        desc = next((r["cold"].get("describe") for r in g.values() if "cold" in r and r["cold"].get("describe")), "")
        lines.append(f"\n### {w} / {c}\n\n{desc}\n")
        flops, nbytes = work(w, c)
        train = c.startswith("train")
        hdr = ["tool", "median ms", "p10 / p90 ms", "latency ms (flushed, synced)", "CUDA event ms",
               "vs best non Truestar",
               ("grad err (max/max)" if train else "max err / max|ref|"), ("loss rel err" if train else "rel L2"),
               "cold first result s", "warm first result s", "Truestar verify s"]
        if flops:
            hdr.insert(6, "TFLOPS (% of 87.9)")
        elif nbytes:
            hdr.insert(6, "GB/s (% of 896)")
        lines.append("| " + " | ".join(hdr) + " |")
        lines.append("|" + "---|" * len(hdr))
        med = {t: x["cold"]["timing"]["wall_ms"]["median"] for t, x in g.items()
               if "cold" in x and "timing" in x["cold"]}
        # bf16 mixed precision rows (*_amp) are compared only with each other
        others = {t: m for t, m in med.items() if not t.startswith("truestar") and not t.endswith("_amp")}
        amp_others = {t: m for t, m in med.items() if t.endswith("_amp") and not t.startswith("truestar")}
        best_amp = min(amp_others, key=amp_others.get) if amp_others else None
        diag = {t for t in g if t == "truestar_verifyoff"}
        best_other = min(others, key=others.get) if others else None
        for t in sorted(g, key=lambda t: med.get(t, 1e18)):
            x = g[t]
            r = x.get("cold", {})
            if r.get("error"):
                lines.append(f"| {t} | failed: {r['error'][:200].replace('|', '/').replace(chr(10), ' ')} |"
                             + " |" * (len(hdr) - 2))
                continue
            tm = r.get("timing", {})
            wm = tm.get("wall_ms", {})
            ev = tm.get("cuda_event_ms", {}).get("median")
            m = wm.get("median")
            bo, pool = (best_amp, amp_others) if t.endswith("_amp") else (best_other, others)
            rel = (pool[bo] / m) if (bo and m and t != bo) else (1.0 if t == bo else None)
            e1, e2 = err_of(r)
            warm = x.get("warm", {})
            lat = tm.get("latency_ms", {}).get("median")
            cells = [t + (" (diagnostic: verification off, not user mode)" if t in diag else ""), fnum(m), f"{fnum(wm.get('p10'))} / {fnum(wm.get('p90'))}", fnum(lat), fnum(ev),
                     (f"{rel:.2f}x" if rel else "-") + (f" (vs {bo})" if t.startswith("truestar") and bo else ""),
                     fnum(e1), fnum(e2),
                     fnum(r.get("time_to_first_result_s")),
                     fnum(warm.get("time_to_first_result_s")) if not warm.get("error") else "failed",
                     fnum(r.get("verify_s")) if t.startswith("truestar") else "-"]
            if flops and m:
                tf = flops / (m * 1e-3) / 1e12
                cells.insert(6, f"{tf:.1f} ({100 * tf / PEAK_TFLOPS_BF16:.0f}%)" if "bf16" in c else f"{tf:.1f}")
            elif nbytes and m:
                gbs = nbytes / (m * 1e-3) / 1e9
                cells.insert(6, f"{gbs:.0f} ({100 * gbs / PEAK_GBS:.0f}%)")
            elif flops or nbytes:
                cells.insert(6, "-")
            lines.append("| " + " | ".join(cells) + " |")
        clk = [x["cold"]["timing"]["clocks"] for x in g.values() if "cold" in x and x["cold"].get("timing", {}).get("clocks")]
        if clk:
            sm = [c["sm_mhz"]["median"] for c in clk]
            tc = [c["temp_c"]["max"] for c in clk]
            lines.append("\n" + f"Clocks during the timed rounds: SM clock median per tool {min(sm):.0f} to {max(sm):.0f} MHz, "
                         f"peak temperature {min(tc):.0f} to {max(tc):.0f} C.")
        ts = {t: m for t, m in med.items() if t.startswith("truestar") and t not in diag
              and t != "truestar_kvq_int8" and not t.endswith("_amp")}
        if "truestar_amp" in med and best_amp:
            summary.append({"workload": w, "cfg": c + " bf16 amp", "truestar_best": "truestar_amp",
                            "truestar_ms": med["truestar_amp"], "best_other": best_amp,
                            "best_other_ms": amp_others[best_amp],
                            "ratio_other_over_truestar": amp_others[best_amp] / med["truestar_amp"]})
        if ts and best_other:
            bt = min(ts, key=ts.get)
            summary.append({"workload": w, "cfg": c, "truestar_best": bt, "truestar_ms": ts[bt],
                            "best_other": best_other, "best_other_ms": others[best_other],
                            "ratio_other_over_truestar": others[best_other] / ts[bt]})
        if diag and best_other and "truestar_verifyoff" in med:
            summary.append({"workload": w, "cfg": c, "diagnostic_verifyoff_ms": med["truestar_verifyoff"],
                            "best_other": best_other, "best_other_ms": others[best_other]})
        failed = [t for t, x in g.items() if x.get("cold", {}).get("error")]
        if failed:
            summary.append({"workload": w, "cfg": c, "failed": failed})
    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
