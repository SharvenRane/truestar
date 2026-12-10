"""``truestar witness``: argument parsing and the command (see the package docstring)."""

from __future__ import annotations

import json
import os
import sys


def add_parser(sub) -> None:
    """Register ``truestar witness`` on the CLI subparsers ``sub``."""
    p = sub.add_parser("witness", help="one command outsider check: the published corpus and the selftest "
                                       "against the shipped bits and float64, a one ulp tamper, OWED status "
                                       "(docs/WITNESS.md)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="cpu (default); cuda runs the same cases on the GPU (corpus bits there are owed)")
    p.add_argument("--case", action="append", default=None,
                   help="run only this corpus case id (repeatable; the selftest cases are then skipped)")
    p.add_argument("--no-selftest", action="store_true", help="run the corpus only, not the selftest cases")
    p.add_argument("--corpus", metavar="PATH", default=None,
                   help="another corpus file (default: the one shipped with this version)")
    p.add_argument("--record", metavar="PATH", help="write the sealed record of this run as JSON")
    p.add_argument("--compare", metavar="RECORD", nargs="+",
                   help="compare witness records written on several machines (exit 1 when an exact case's bits differ)")
    p.add_argument("--strict", action="store_true",
                   help="exit 1 when anything is owed (a case with no recorded bits for this device)")
    p.add_argument("--key-env", metavar="NAME", default="TRUESTAR_WITNESS_KEY",
                   help="environment variable holding the sealing key (HMAC, or ed25519:<hex>); unset: digest only")
    p.add_argument("--list", action="store_true", help="list the corpus cases and exit")
    p.add_argument("--format", choices=("text", "json"), default="text",
                   help="text: a report for people; json: the witness record on stdout")


def run(a) -> int:
    """Exit 0: nothing failed and the tamper was refused (owed cases are reported). 1: a case failed,
    the tamper was accepted, records disagree, or --strict with something owed. 2: usage error, a
    corpus or record that fails its digest or seal, or a device that cannot run here."""
    from . import compare, compare_text, load_corpus, run as run_witness, to_text, verify_record

    key = os.environ.get(a.key_env)
    key = key.encode() if key else None
    if a.list:
        try:
            corpus = load_corpus(a.corpus)
        except ValueError as e:
            print(f"truestar witness: {e}", file=sys.stderr)
            return 2
        rows = [{"id": c["id"], "op": c["op"], "tier": c["tier"], "rules": c["rules"], "bound": c["bound"],
                 "recorded": sorted(c.get("expected", {}))} for c in corpus["cases"]]
        print(json.dumps(rows, indent=1) if a.format == "json" else
              "\n".join(f"{r['id']:<30} {r['tier']:<7} {','.join(r['recorded']):<12} {' '.join(r['rules'])}"
                        for r in rows))
        return 0
    if a.compare:
        docs = []
        for path in a.compare:
            try:
                with open(path, encoding="utf-8") as f:
                    doc = json.load(f)
                verify_record(doc, key=key)
            except (OSError, ValueError) as e:
                print(f"truestar witness: --compare {path}: {e}", file=sys.stderr)
                return 2
            docs.append(doc)
        labels = [os.path.splitext(os.path.basename(p))[0] for p in a.compare]
        cmp = compare(docs, labels)
        print(json.dumps(cmp, indent=1, sort_keys=True) if a.format == "json" else compare_text(cmp))
        return 1 if cmp["disagree"] else 0
    try:
        doc = run_witness(device=a.device, corpus_path=a.corpus, selftest=not a.no_selftest, key=key, cases=a.case)
    except (ValueError, RuntimeError, ImportError) as e:   # TS2526 corpus, TS1824 no CUDA, TS022 no numba
        print(f"truestar witness: {e}", file=sys.stderr)
        return 2
    if a.record:
        with open(a.record, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
    print(json.dumps(doc, indent=1, sort_keys=True) if a.format == "json" else to_text(doc))
    if doc["verdict"] != "pass":
        return 1
    return 1 if a.strict and doc["owed"] else 0
