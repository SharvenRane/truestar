"""``python -m truestar.gpuaudit run|combine`` (see the package docstring).

Exit codes: run 0 every case repeatable, 1 a case failed or did not repeat; combine 0 every device
healthy, 1 a device is faulty; 2 usage error."""

import argparse
import json
import math
import sys

from .audit import combine, run_device, text


def main(argv=None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(prog="python -m truestar.gpuaudit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the audit cases on one device and write JSON")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--label", help="device name in the report (default: --device)")
    r.add_argument("--out", required=True)
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--cases", help="comma separated case names (default: the device's set)")
    r.add_argument("--fault", help="CASE:REPEAT, flip one output bit there (to prove the audit)")
    c = sub.add_parser("combine", help="fleet verdict over per device JSON files")
    c.add_argument("files", nargs="+")
    c.add_argument("--golden", help="a known good run: every device is checked against it")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        fault = None
        if a.fault:
            case, rep = a.fault.rsplit(":", 1)
            fault = {"case": case, "repeat": int(rep)}
        try:
            res = run_device(a.device, a.cases.split(",") if a.cases else None, a.repeats, fault, a.label)
        except ValueError as e:      # TS1331: a GPU the same bits mode does not run on
            print(e)
            return 2
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        bad = [n for n, c in res["cases"].items()
               if "error" in c or not c["repeatable"] or c.get("nonfinite", 0)
               or not math.isfinite(c["err64"]) or c["err64"] > c["bar"]]
        print(f"{res['device']} {res.get('gpu') or ''}: {len(res['cases'])} cases, failed, not repeatable, "
              f"non finite or over the float64 bar: {bad}")
        return 1 if bad else 0
    runs = [json.load(open(p)) for p in a.files]
    golden = json.load(open(a.golden)) if a.golden else None
    try:
        v = combine(runs, golden)
    except ValueError as e:
        print(e)
        return 2
    print(text(v))
    return 0 if not v["faulty"] else 1


if __name__ == "__main__":
    sys.exit(main())
