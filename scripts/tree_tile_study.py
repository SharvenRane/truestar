"""Tile study of the tree GEMM leaf (truestar.parallel.treedot.gemm) on one GPU: every tile of
treedot.TILES on the layer shapes of a Llama 3 8B MLP at tp 1, 2 and 4, timed against F.linear, with the
output bits of every tile compared to the default tile's (they must be equal: the tile changes speed only).

    PYTHONPATH=src python scripts/tree_tile_study.py --json tiles.json

A dev study (one GPU, CUDA event timing, median of --reps calls after --warm), not a gate row.
Prints one line per (case, tile): ms, ratio to F.linear, and whether the bits equal the default tile's.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

import torch
import torch.nn.functional as F

from truestar.parallel import treedot as TD


def _time(fn, warm, reps):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def cases(m, d, f):
    """(name, x, w, gemm kwargs, F.linear equivalent operands) for the row piece and the gated column piece."""
    g = torch.Generator().manual_seed(5)
    rnd = lambda *s: (torch.randn(*s, generator=g) * s[-1] ** -0.5).to(torch.bfloat16).cuda()  # noqa: E731
    canon = TD.Canon(8, 4, torch.bfloat16)
    out = []
    for tp in (1, 2, 4):
        kl = f // tp
        x, w = rnd(m, kl), rnd(d, kl)
        if tp == 1:
            kw = dict(canon=canon)
            for pieces in (1, 2, 4):     # the whole layer in one kernel, or as entries and the finish
                out.append((f"row tp1 m{m} k{kl} n{d} p{pieces}", x, w, dict(canon=canon, pieces=pieces)))
        else:
            parts, _ = TD.row_entries(canon, tp, False)
            kw = dict(canon=canon, local_groups=canon.groups // tp, parts=parts,
                      scatter=tp if m >= 64 * tp else 0)
        out.append((f"row tp{tp} m{m} k{kl} n{d}", x, w, kw))
        fl = f // tp
        xg, gu = rnd(m, d), rnd(2 * fl, d)
        out.append((f"gated tp{tp} m{m} k{d} n{2 * fl}", xg, gu, dict(canon=TD.Canon(1, 1), gated=True)))
        wc = rnd(fl, d)     # the column layer of bench_tp_tree (gate alone, Canon(8, 4, bf16))
        for pieces in (1, None):
            out.append((f"column tp{tp} m{m} k{d} n{fl} p{pieces or 'auto'}", xg, wc, dict(canon=canon, pieces=pieces)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokens", default="16,2048")
    ap.add_argument("--d", type=int, default=4096)
    ap.add_argument("--ffn", type=int, default=14336)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--json")
    ap.add_argument("--tiles", default="", help="comma list of tile names to time (default: every tile)")
    a = ap.parse_args(argv)
    rows, bad = [], 0
    for m in [int(t) for t in a.tokens.split(",")]:
        for name, x, w, kw in cases(m, a.d, a.ffn):
            canon = kw.pop("canon")
            ref = TD.digest(TD.gemm(x, w, canon, **kw))
            lin = _time(lambda: F.linear(x, w), a.warm, a.reps)
            for tile in [None] + [t for t in TD.TILES if not a.tiles or t in a.tiles.split(",")]:
                try:
                    y = TD.gemm(x, w, canon, tile=tile, **kw)
                    same = TD.digest(y) == ref
                    ms = _time(lambda: TD.gemm(x, w, canon, tile=tile, **kw), a.warm, a.reps)
                    row = {"case": name, "tile": tile or "default", "ms": round(ms, 4), "linear_ms": round(lin, 4),
                           "vs_linear": round(lin / ms, 3), "same_bits": same}
                except Exception as exc:  # noqa: BLE001  a tile that does not fit (shared memory) is recorded
                    row = {"case": name, "tile": tile or "default", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
                    same = True
                bad += not same
                rows.append(row)
                print(json.dumps(row), flush=True)
    doc = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "rows": rows, "bits_differ": bad}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
    print(f"TILES bits_differ={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
