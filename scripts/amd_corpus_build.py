"""Build the Kiln corpus: code objects for the AMD targets plus the bitwise CPU reference (06-05).

Run on a Linux box with the pinned ROCm LLVM (truestar.lumen.amd.toolchain.PIN), never on an AMD GPU:

    PYTHONPATH=src python scripts/amd_corpus_build.py --out /tmp/kiln_corpus [--targets gfx1103,gfx942,gfx950,gfx1100]
        [--cases name,name] [--no-irsim] [--commit <sha>]

Per case it writes the inputs, the expected output bits (the spec emulator under the device rules,
equal to irsim's run of every target's IR in its wave size), the launch record and one sieve checked
code object per target; manifest.json holds every file's SHA256 and the toolchain hashes. The folder
is what scripts/amd_corpus_check.py runs on the device. Exit 0 when every case built, 1 otherwise.
"""

import argparse
import json
import os
import subprocess
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--no-irsim", action="store_true")
    ap.add_argument("--commit", default="")
    ap.add_argument("--routed", default="seq,pairwise",
                    help="also add every case as Lumen routes it, per Triton thread fold (empty: none)")
    a = ap.parse_args(argv)
    from truestar.lumen.amd import corpus
    targets = [t for t in a.targets.split(",") if t] or corpus.CORPUS_TARGETS
    names = [c for c in a.cases.split(",") if c]
    cases = [c for c in corpus.CASES if not names or c[0] in names]
    for fold in [x for x in a.routed.split(",") if x]:
        cases += corpus.routed_cases(fold, names or None)
    commit = a.commit
    if not commit:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except OSError:
            commit = ""
    t0 = time.time()
    m = corpus.build(a.out, targets, cases=cases, commit=commit, check_irsim=not a.no_irsim)
    print(json.dumps({"out": os.path.abspath(a.out), "cases": len(m["cases"]), "targets": m["targets"],
                      "files": len(m["files"]), "digest": m["digest"], "toolchain": m["toolchain"]["version"],
                      "seconds": round(time.time() - t0, 1)}, indent=1))
    return 0 if len(m["cases"]) == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
