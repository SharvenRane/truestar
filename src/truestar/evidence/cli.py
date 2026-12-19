"""`truestar evidence`: the reproducibility evidence report for one `.tstar` artifact
(docs/EVIDENCE_REPORT.md).

    truestar evidence model.tstar pc.tsgold t4.tsgold -o evidence.html --labels PC,T4
    truestar evidence model.tstar a.tsgold b.tsgold --label "PC, run 1" --label "PC, run 2"
    truestar evidence model.tstar pc.tsgold model.tsrec fp_pc.json --date 2026-12-05 --signer "A. Person"
    truestar evidence demo OUTDIR          built in example model, this machine's CPU only

Exit codes: 0 report written and every check passed, 1 report written with a finding (an output
beyond its float64 bound, bits that differ between runs, a bundle for another artifact or other
inputs), 2 usage error (missing or damaged file, not a .tstar artifact, bad arguments).
"""

from __future__ import annotations

import json
import os
import sys

from ..outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_FINDING, EXIT_USAGE = 0, 1, 2


def add_parser(sub) -> None:
    """Add the `evidence` subcommand to the `truestar` parser.

    Args:
        sub: the subparsers action of the `truestar` parser.
    """
    p = sub.add_parser("evidence", help="write the reproducibility evidence report (one self contained HTML "
                                        "file) for a .tstar artifact from conform bundles, or 'demo OUTDIR'")
    p.add_argument("artifact", help="the .tstar artifact, or 'demo'")
    p.add_argument("evidence", nargs="*", help="conform bundles (.tsgold) from each machine, plus optional "
                                               "recordings (.tsrec) and fingerprint files (.json) as context; "
                                               "for demo: the output directory")
    p.add_argument("-o", "--out", default="evidence.html", help="the HTML report (default evidence.html)")
    p.add_argument("--labels", default=None, help="comma list, one machine label per evidence file, in order "
                                                  "(default: file names)")
    p.add_argument("--label", action="append", default=None,
                   help="one machine label, repeated once per evidence file in order (labels may hold commas)")
    p.add_argument("--date", default=None, help="report date YYYY-MM-DD (default today)")
    p.add_argument("--signer", default="", help="name printed in the signature block (default blank, to sign by hand)")
    p.add_argument("--signer-title", default="", help="title printed in the signature block")
    _add_json_out(p, help="also write the report data as JSON here")
    p.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text for people, agent for one JSON document on stdout")


def _envelope(status, exit_code, issues, body):
    from truestar import __version__

    return {"schema_version": 1, "tool": "truestar", "command": "evidence", "truestar_version": __version__,
            "status": status, "exit_code": exit_code, "codes": sorted({c for c, _ in issues}),
            "issues": [{"code": c, "message": m} for c, m in issues], **body}


def _usage(a, code, msg) -> int:
    if a.format == "agent":
        print(json.dumps(_envelope("error", EXIT_USAGE, [(code, msg)], {"next_actions": []})))
    else:
        print(f"truestar evidence: [{code}] {msg}", file=sys.stderr)
    return EXIT_USAGE


def run(a) -> int:
    """Run `truestar evidence` (or its demo) and return the exit code: 0 clean, 1 a finding, 2 usage.

    Args:
        a: the parsed arguments of the `evidence` subcommand.
    """
    from . import EvidenceError, build, write

    if a.artifact == "demo":
        if len(a.evidence) != 1:
            return _usage(a, "TS710", "usage: truestar evidence demo OUTDIR")
        from .demo import make_demo

        p = make_demo(a.evidence[0], date=a.date, signer=a.signer, signer_title=a.signer_title)
        if a.format == "agent":
            print(json.dumps(_envelope("ok", EXIT_OK, [], {"files": p, "next_actions": []})))
        else:
            for k, v in p.items():
                print(f"{k:<10} {v}")
        return EXIT_OK
    if a.labels and a.label:
        return _usage(a, "TS710", "give --labels or --label, not both")
    labels = a.label or ([s.strip() for s in a.labels.split(",")] if a.labels else None)
    try:
        rep = build(a.artifact, a.evidence, labels=labels, date=a.date, signer=a.signer,
                    signer_title=a.signer_title)
    except EvidenceError as exc:
        return _usage(a, exc.code, str(exc))
    sha = write(rep, a.out)
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(rep.as_dict(), f, indent=1, sort_keys=True, allow_nan=False)
    code = EXIT_OK if rep.status == "ok" else EXIT_FINDING
    if a.format == "agent":
        print(json.dumps(_envelope(rep.status, code, rep.issues,
                                   {"report": os.path.abspath(a.out), "report_sha256": sha,
                                    "evidence": rep.as_dict(), "next_actions": []}), allow_nan=False))
    else:
        print(rep.to_text())
        print(f"wrote {a.out} (sha256 {sha})")
    return code
