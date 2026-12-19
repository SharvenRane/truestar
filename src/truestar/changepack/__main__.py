"""``python -m truestar.changepack compare BEFORE.json AFTER.json [--key FILE] [--md OUT] [--json-out OUT]
[--format text|json]``.

Exit code: 0 IDENTICAL or BOUNDED, 1 REVALIDATE, MODEL_CHANGED or INPUTS_CHANGED, 2 usage error."""

import argparse
import json
import os
import sys

from .pack import compare, load
from ..outflags import add_json_out as _add_json_out, unify as _unify


def main(argv=None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(prog="python -m truestar.changepack")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="before and after report of two manifests")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--key", help="file holding the HMAC key the manifests were sealed with")
    c.add_argument("--pubkey", help="hex Ed25519 public key of the trusted signer")
    c.add_argument("--integrity-only", action="store_true",
                   help="no key: check digests only and say so (without it, no key = REVALIDATE, unsigned)")
    c.add_argument("--md", help="write the Markdown report here")
    _add_json_out(c, help="write the JSON report here", dest="json")
    c.add_argument("--format", choices=("text", "json"), default="text",
                   help="text: the Markdown report (default); json: the JSON report on stdout")
    a = _unify(ap).parse_args(argv)
    key = open(a.key, "rb").read().rstrip(b"\r\n") if a.key else None  # only the line ending: a key may end in spaces
    b, f = load(a.before), load(a.after)

    def side(path, doc):
        name = doc.get("outputs_file")
        p = os.path.join(os.path.dirname(os.path.abspath(path)), name) if name else None
        return p if p and os.path.exists(p) else None
    rep = compare(b, f, key=key, before_outputs=side(a.before, b), after_outputs=side(a.after, f),
                  public_key=a.pubkey, integrity_only=a.integrity_only)
    md = rep.markdown()
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
    if a.json:
        json.dump(rep.to_dict(), open(a.json, "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep.to_dict(), indent=1) if a.format == "json" else md)
    return 0 if rep.verdict in ("IDENTICAL", "BOUNDED") else 1


if __name__ == "__main__":
    sys.exit(main())
