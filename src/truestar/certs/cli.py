"""`truestar certs check`: check every error certificate against the code (docs/CERTIFICATES.md).

Exit 0 every certificate checks at every grid point, 1 one does not (TS221 a proof step is wrong,
TS222 the code's bound is below the proven one or no longer the one certified, TS223 a malformed
certificate), 2 usage error.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict
from ..outflags import add_json_out as _add_json_out

EXIT_USAGE = 2


def add_parser(sub) -> None:
    """Register ``truestar certs`` and its subcommand.

    Args:
        sub: the subparsers object of the ``truestar`` parser.
    """
    c = sub.add_parser("certs", help="machine checked error certificates of the verifier's bound constants "
                                     "(docs/CERTIFICATES.md)")
    cs = c.add_subparsers(dest="certs_cmd", required=True)
    k = cs.add_parser("check", help="check every certificate's proof and compare it with the bound the code uses")
    k.add_argument("--dir", default=None, help="the certificate directory (default proofs/certs of this checkout, "
                                               "else the copy shipped in the package)")
    k.add_argument("--id", action="append", default=[], help="check only this certificate id (repeatable)")
    _add_json_out(k, help="also write the JSON here")
    k.add_argument("--format", choices=("text", "agent"), default="text",
                   help="text: a report for people; agent: one JSON document on stdout (docs/AGENT_INTERFACE.md)")


def _envelope(status: str, code: int) -> Dict[str, Any]:
    from .. import __version__
    from ..agent import SCHEMA_VERSION, _torch_version
    return {"schema_version": SCHEMA_VERSION, "tool": "truestar", "command": "certs check",
            "truestar_version": __version__, "torch_version": _torch_version(), "status": status,
            "exit_code": code}


def run(a) -> int:
    """Run ``truestar certs check``.

    Args:
        a: the parsed arguments.

    Returns:
        The exit code.
    """
    from ..agent import dumps
    from ..codes import Issue
    from .checker import check_dir
    from .forms import CertError
    try:
        results = check_dir(a.dir, a.id)
    except CertError as e:
        if a.format == "agent":
            from ..agent import error_to_agent
            doc = error_to_agent(e.code, e.message, None)
            doc["command"] = "certs check"
            print(dumps(doc))
        else:
            print(f"error [{e.code}]: {e.message}", file=sys.stderr)
        return EXIT_USAGE
    if a.id and len(results) < len(set(a.id)):
        found = {r.id for r in results}
        msg = f"no certificate with id {', '.join(sorted(set(a.id) - found))}"
        print(f"error [TS223]: {msg}", file=sys.stderr)
        return EXIT_USAGE
    bad = [r for r in results if not r.ok]
    code = 1 if bad else 0
    doc = _envelope("finding" if bad else "ok", code)
    doc["certificates"] = [r.as_dict() for r in results]
    doc["issues"] = [Issue(r.failure["code"], f"{r.id}: {r.failure['where']}: {r.failure['message']}").as_dict()
                     for r in bad]
    lines = [f"{'certificate':<22} {'result':<7} {'points':>7}  {'largest proven / code':>21}  link"]
    for r in results:
        lines.append(f"{r.id:<22} {'ok' if r.ok else 'FAIL':<7} {r.points:>7}  {r.worst_ratio:>21.6f}  {r.link}")
        if not r.ok:
            f = r.failure
            lines.append(f"    [{f['code']}] {f['where']}: {f['message']}  at {f.get('at')}")
    lines.append(f"{len(results) - len(bad)} of {len(results)} certificates check")
    if a.format == "agent":
        print(dumps(doc))
    else:
        print("\n".join(lines))
    if a.json_path:
        with open(a.json_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(doc, indent=2, default=str))
    return code
