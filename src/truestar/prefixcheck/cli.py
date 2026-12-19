"""`truestar prefixcheck`: compare an engine's cached prefix run with its full prefill, from files.

    truestar prefixcheck full.pt cached.pt [--reference ref.pt] [--tolerance 1e-3] [--format agent]

Each file is ``.pt`` (a logits tensor, or a dict with ``logits`` and optionally ``layers``) or ``.npz``
(``logits`` and ``layers/<name>``), the logits at the same new tokens. Exit codes: 0 bitwise equal
(TS704), 1 they differ (TS702, and TS703 when the cached run is less accurate than the full prefill
against the reference), 2 usage error (a file missing or unreadable, shapes that differ).
"""

from __future__ import annotations

import json
import sys
from ..outflags import add_json_out as _add_json_out

EXIT_OK, EXIT_FINDING, EXIT_USAGE = 0, 1, 2


def add_parser(sub) -> None:
    """Add the ``prefixcheck`` subcommand to the parser.

    Args:
        sub: the subparsers.
    """
    p = sub.add_parser("prefixcheck", help="does a cached prefix run give the full prefill's bits (files from "
                                           "any engine)")
    p.add_argument("full", help="logits of the full prefill at the new tokens (.pt or .npz)")
    p.add_argument("cached", help="logits of the cached prefix run at the same tokens")
    p.add_argument("--reference", help="float64 reference logits, to tell rounding from a less accurate path")
    p.add_argument("--tolerance", type=float, default=None, help="TS703 extra relative error allowed")
    _add_json_out(p, help="also write the report as JSON here")
    p.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")
    p.add_argument("--allow-pickle", action="store_true",
                   help="read .pt files you trust (in a separate process); refused by default (TS1980)")


def run(a) -> int:
    """Run ``truestar prefixcheck``: compare the cached prefix logits with the full prefill's.

    Args:
        a: the parsed arguments.

    Returns:
        0 when the bits match, 1 when they do not, 2 (TS021) when the files cannot be read.
    """
    from truestar import __version__

    from . import DEFAULT_TOL, check_files
    try:
        rep = check_files(a.full, a.cached, a.reference, a.tolerance if a.tolerance is not None else DEFAULT_TOL,
                          allow_pickle=getattr(a, "allow_pickle", False))
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if a.format == "agent":
            print(json.dumps({"schema_version": 1, "tool": "truestar", "command": "prefixcheck",
                              "truestar_version": __version__, "status": "error", "exit_code": EXIT_USAGE,
                              "codes": ["TS021"], "issues": [{"code": "TS021", "message": msg}],
                              "next_actions": []}))
        else:
            print(f"truestar prefixcheck: {msg}", file=sys.stderr)
        return EXIT_USAGE
    code = EXIT_OK if rep.bitwise else EXIT_FINDING
    body = rep.to_dict()
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            json.dump(body, f, indent=1)
    if a.format == "agent":
        print(json.dumps({"schema_version": 1, "tool": "truestar", "command": "prefixcheck",
                          "truestar_version": __version__, "status": "ok" if rep.bitwise else "finding",
                          "exit_code": code, "codes": sorted(set(rep.codes)), "issues": rep.issues,
                          "next_actions": [], **body}))
    else:
        print(rep.to_text())
    return code
