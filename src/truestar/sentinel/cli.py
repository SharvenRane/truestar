"""``truestar sentinel``: argument parsing and the command (see the package docstring)."""

from __future__ import annotations

import json
import sys
import time


def add_parser(sub) -> None:
    """Register ``truestar sentinel`` on the CLI subparsers ``sub``."""
    p = sub.add_parser("sentinel", help="check the installed CUDA, ROCm, CPU and XLA libraries against float64 on "
                                        "op classes with known silent wrong results (docs/SENTINEL.md)")
    p.add_argument("--device", default="cpu", help="cpu (default), cuda, cuda:N (NVIDIA or ROCm) or xla (JAX)")
    p.add_argument("--case", action="append", default=None, help="run only this case (repeatable)")
    p.add_argument("--op", action="append", default=None,
                   help="run only this op class: gemm, bmm, conv2d, sdpa, softmax, sum (repeatable)")
    p.add_argument("--dtype", action="append", default=None,
                   help="run only this dtype: float32, float16, bfloat16, tf32 (repeatable)")
    p.add_argument("--every", type=float, default=None, metavar="SECONDS",
                   help="run again every SECONDS until stopped (or --count runs)")
    p.add_argument("--count", type=int, default=None, help="with --every: stop after this many runs")
    p.add_argument("--record", metavar="PATH", help="write the record of the last run as JSON")
    p.add_argument("--list", action="store_true", help="list the cases and exit")
    p.add_argument("--planted", action="store_true",
                   help="run the planted library bugs instead: every one must be refused (proof the bounds bite)")
    p.add_argument("--format", choices=("text", "json"), default="text",
                   help="text: a report for people; json: the record on stdout")


def run(a) -> int:
    """Exit 0: every case within its float64 bound. 1: a case failed or raised. 2: usage error or no device."""
    from .cases import shapes_text
    from .run import run as run_sentinel, save, to_text

    if a.list:
        for name, shape, why in shapes_text():
            print(f"{name:<44} {shape:<44} {why}")
        return 0
    if a.planted:
        from .planted import run_planted

        try:
            doc = run_planted(a.device)
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 2
        if a.record:
            save(doc, a.record)
        if a.format == "json":
            print(json.dumps(doc, indent=1, sort_keys=True))
        else:
            for r in doc["cases"]:
                tag = "caught" if r["status"] != "pass" else "MISSED"
                ratio = r.get("worst_ratio")
                print(f"  [{tag}] {r['planted']:<32} error/bound {ratio if ratio is None else f'{ratio:.2e}'}")
            print(f"{len(doc['cases']) - len(doc['missed'])} of {len(doc['cases'])} planted bugs refused")
        return 1 if doc["missed"] else 0
    if a.count is not None and a.every is None:
        print("[TS2503] --count needs --every", file=sys.stderr)
        return 2
    rc, n = 0, 0
    while True:
        try:
            doc = run_sentinel(a.device, cases=a.case, ops=a.op, dtypes=a.dtype)
        except (RuntimeError, KeyError) as e:
            print(str(e).strip("'\""), file=sys.stderr)
            return 2
        n += 1
        rc = 1 if doc["failed"] else 0
        if a.record:
            save(doc, a.record)
        print(json.dumps(doc, indent=1, sort_keys=True) if a.format == "json" else to_text(doc), flush=True)
        if a.every is None or (a.count is not None and n >= a.count):
            return rc
        time.sleep(max(0.0, a.every))
