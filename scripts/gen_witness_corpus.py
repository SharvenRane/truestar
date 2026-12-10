"""Write (or check) the published witness corpus, src/truestar/witness/corpus.json.

    python scripts/gen_witness_corpus.py            # run every case here and write the file
    python scripts/gen_witness_corpus.py --check    # exit 1 when this machine's bits differ from the file

The cases, their inputs and bounds are defined in truestar/witness/corpus.py (CASES_SPEC). A run
that changes a recorded output is a change of the semantics: the same commit must change the rule in
docs/SEMANTICS.md and say so in CHANGELOG.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the file instead of writing it")
    ap.add_argument("--out", default=None, help="write here instead of the shipped corpus.json")
    a = ap.parse_args(argv)
    from truestar.witness.corpus import CORPUS_PATH, generate, load_corpus

    doc = generate()
    if a.check:
        old = load_corpus()
        key = "cpu:float32"
        bad = [c["id"] for c, o in zip(doc["cases"], old["cases"])
               if c["id"] != o["id"] or c["expected"][key]["sha256"] != o["expected"][key]["sha256"]
               or c["inputs"] != o["inputs"] or c["reference"] != o["reference"]]
        if len(doc["cases"]) != len(old["cases"]):
            bad.append(f"{len(doc['cases'])} cases here, {len(old['cases'])} in the file")
        print("corpus check: " + ("OK, every case has the recorded inputs, reference and bits" if not bad
                                  else "DIFFERS: " + ", ".join(bad)))
        return 1 if bad else 0
    out = Path(a.out) if a.out else CORPUS_PATH
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    worst = max(doc["cases"], key=lambda c: c["measured_err"] / c["bound"] if c["bound"] else 0.0)
    print(f"wrote {out} ({len(doc['cases'])} cases, {out.stat().st_size} bytes, digest {doc['digest'][:16]}...; "
          f"closest to its bound: {worst['id']} {worst['measured_err']:.3g} of {worst['bound']:.3g})")
    for c in doc["cases"]:
        print(f"  {c['id']:<30} {c['tier']:<7} err {c['measured_err']:.3g} bound {c['bound']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
