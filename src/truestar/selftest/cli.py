"""``truestar selftest``: argument parsing and the command (see the package docstring)."""

from __future__ import annotations

import json
import os
import sys


def add_parser(sub) -> None:
    """Register ``truestar selftest`` on the CLI subparsers ``sub``."""
    p = sub.add_parser("selftest", help="install time self test: compiled results against float64 and the bits "
                                        "shipped with this version (docs/SELFTEST.md)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="cpu (default); cuda runs the GPU cases")
    p.add_argument("--case", action="append", default=None, help="run only this case (repeatable)")
    p.add_argument("--record", metavar="PATH", help="write the sealed record of this run as JSON")
    p.add_argument("--against", metavar="PATH", help="compare with an earlier record (its seal is checked)")
    p.add_argument("--key-env", metavar="NAME", default="TRUESTAR_SELFTEST_KEY",
                   help="environment variable holding the sealing key (HMAC, or ed25519:<hex>); unset: digest only")
    p.add_argument("--list", action="store_true", help="list the cases and exit")
    p.add_argument("--on-change", action="store_true",
                   help="run only when the stack changed since the last passing run kept in --state (driver, "
                        "toolkit, torch, numba, Truestar or switch change); keep this run there when it passes")
    p.add_argument("--state", metavar="DIR", default=None,
                   help="where --on-change keeps the last passing record (default ~/.cache/truestar/selftest)")
    p.add_argument("--kit", metavar="DIR", help="write the qualification kit record to DIR (docs/QUALIFICATION.md)")
    p.add_argument("--tests", metavar="ROOT", help="with --kit: a source checkout of this version whose listed "
                                                   "tests are run")
    p.add_argument("--selftest", metavar="PATH", help="with --kit: use this sealed record instead of running now")
    p.add_argument("--format", choices=("text", "json"), default="text",
                   help="text: a report for people; json: the selftest record on stdout")


def run(a) -> int:
    """Exit 0: every case passed (and, with --against, no exact case changed bits). 1: a case failed or an
    exact case changed. 2: usage error, unreadable or tampered --against record, or the device is missing."""
    from . import compare_records, run as run_selftest, verify_record
    from .cases import CASES

    if a.list:
        rows = [{"name": c.name, "tier": c.tier, "rules": list(c.rules), "devices": list(c.devices),
                 "note": c.note} for c in CASES]
        print(json.dumps(rows, indent=1) if a.format == "json" else
              "\n".join(f"{r['name']:<16} {r['tier']:<7} {','.join(r['devices']):<9} {r['note']}" for r in rows))
        return 0
    key = os.environ.get(a.key_env)
    key = key.encode() if key else None
    if a.kit:
        return _kit(a, key)
    if a.on_change:
        if a.against:
            print("truestar selftest: --on-change compares with the record it keeps; drop --against", file=sys.stderr)
            return 2
        return _on_change(a, key)
    old = None
    if a.against:
        try:
            with open(a.against, encoding="utf-8") as f:
                old = json.load(f)
            verify_record(old, key=key)
        except (OSError, ValueError) as e:
            print(f"truestar selftest: --against {a.against}: {e}", file=sys.stderr)
            return 2
    try:
        doc = run_selftest(device=a.device, cases=a.case, key=key)
    except (ValueError, RuntimeError) as e:     # TS1823 unknown case, TS1824 no CUDA
        print(f"truestar selftest: {e}", file=sys.stderr)
        return 2
    except ImportError as e:                    # TS022: numba missing for the CPU executor
        print(f"truestar selftest: {e}", file=sys.stderr)
        return 2
    cmp = compare_records(old, doc) if old is not None else None
    return _finish(a, doc, cmp, key)


def _on_change(a, key) -> int:
    """--on-change: compare the stack fingerprint with the last passing record; run only on a change."""
    from . import compare_records, run as run_selftest, verify_record
    from .qualkit import default_state_path, stack_fingerprint
    from .run import environment
    state = a.state or default_state_path()
    path = os.path.join(state, f"last-{a.device}.json")
    old = None
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
            verify_record(old, key=key)
        except (OSError, ValueError) as e:
            print(f"truestar selftest: the kept record {path} is not usable ({e}); running", file=sys.stderr)
            old = None
    fp = stack_fingerprint(environment(), a.device, "float32")
    if old is not None and old.get("stack_fingerprint") == fp and not a.case:
        msg = (f"[TS2204] stack unchanged since the passing run of {old.get('written')} ({fp[:16]}...): "
               f"not run again")
        print(json.dumps({"code": "TS2204", "ran": False, "stack_fingerprint": fp, "kept": path}, indent=1)
              if a.format == "json" else f"truestar selftest: {msg}")
        return 0
    try:
        doc = run_selftest(device=a.device, cases=a.case, key=key)
    except (ValueError, RuntimeError, ImportError) as e:
        print(f"truestar selftest: {e}", file=sys.stderr)
        return 2
    cmp = compare_records(old, doc) if old is not None else None
    rc = _finish(a, doc, cmp, key)
    if rc == 0 and not a.case:
        os.makedirs(state, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
    return rc


def _kit(a, key) -> int:
    """--kit DIR: the qualification kit record (docs/QUALIFICATION.md)."""
    from . import run as run_selftest, verify_record
    from .qualkit import build
    if a.selftest:
        try:
            with open(a.selftest, encoding="utf-8") as f:
                doc = json.load(f)
            verify_record(doc, key=key)
        except (OSError, ValueError) as e:
            print(f"truestar selftest: --selftest {a.selftest}: {e}", file=sys.stderr)
            return 2
    else:
        try:
            doc = run_selftest(device=a.device, key=key)
        except (ValueError, RuntimeError, ImportError) as e:
            print(f"truestar selftest: {e}", file=sys.stderr)
            return 2
    try:
        kit = build(a.kit, doc, tests_root=a.tests, key=key)
    except (OSError, ValueError) as e:
        print(f"truestar selftest: --kit: {e}", file=sys.stderr)
        return 2
    if a.format == "json":
        print(json.dumps(kit, indent=1, sort_keys=True))
    else:
        print(f"truestar selftest --kit {a.kit}: {kit['verdict'].upper()} "
              f"({', '.join(f'{v} {k}' for k, v in kit['counts'].items())}), selftest {kit['selftest_verdict']}")
        for r in kit["requirements"]:
            print(f"  [{r['code']}] {r['id']:<7} {r['status']:<8} {r['detail']}")
    return 1 if kit["verdict"] == "failed" else 0


def _finish(a, doc, cmp, key) -> int:
    from . import to_text
    if a.record:
        with open(a.record, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
    if a.format == "json":
        out = dict(doc)
        if cmp is not None:
            out["comparison"] = cmp
        print(json.dumps(out, indent=1, sort_keys=True))
    else:
        print(to_text(doc, cmp))
    failed = doc["verdict"] != "pass" or (cmp is not None and cmp["exact_changed"])
    return 1 if failed else 0
