"""Run the Kiln corpus on an AMD GPU and compare the device bits with the CPU reference (06-05, 06-07).

    python scripts/amd_corpus_check.py --corpus <dir> [--arch gfx1103] [--out result.json] [--cases a,b]
    python scripts/amd_corpus_check.py --corpus <dir> --rebuild-with <LLVM bin folder> [--out result.json]

The second form needs no GPU: it rebuilds every stored IR text with the given ROCm LLVM (the Windows
tarball of the pinned release, for example) and requires byte identical code objects (06-07 leg).

Needs only the HIP runtime (amdhip64; TRUESTAR_HIP_LIB names it when it is not found) and numpy on the device side: no
compiler and no torch GPU call (truestar itself imports as usual). The device's processor is read from the runtime unless --arch is given; its
feature suffix (":sramecc+:xnack-") is dropped. Every case's code object for that processor is
loaded with hipModuleLoadData, launched once on the stored inputs, and its outputs compared bit for
bit with the stored reference. Prints a summary, writes the full report as JSON.

Exit codes: 0 every case equal; 1 a case differs or failed to launch; 2 the corpus is damaged (a
SHA256 differs from the manifest) or has no object for the processor.
"""

import argparse
import json
import os
import platform
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--arch", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--triton", action="store_true",
                    help="also run every case through the Triton same bits path (torch on the device) and compare")
    ap.add_argument("--rebuild-with", default="",
                    help="an LLVM bin folder: rebuild every stored IR with it and compare the bytes (no GPU)")
    a = ap.parse_args(argv)
    from truestar.lumen.amd import corpus, hip
    if a.rebuild_with:
        from truestar.lumen.amd import toolchain
        rep = corpus.rebuild_compare(a.corpus, toolchain.find(a.rebuild_with, strict=True))
        rep.update({"host": platform.node(), "platform": platform.platform(), "files_bad": corpus.verify_files(a.corpus)})
        print(f"{rep['same']} of {rep['total']} code objects rebuilt byte identical with {rep['toolchain']}; "
              f"sieve findings {len(rep['sieve'])}; damaged files {len(rep['files_bad'])}")
        for d in rep["differ"][:10]:
            print("DIFFER", *d)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump(rep, f, indent=1, sort_keys=True)
        return 0 if rep["same"] == rep["total"] and not rep["sieve"] and not rep["files_bad"] else 1
    h = hip.Hip()
    dev_arch = h.arch()
    arch = (a.arch or dev_arch).split(":")[0]
    t0 = time.time()
    rep = corpus.check(a.corpus, arch, lambda *x: h.run(*x), [c for c in a.cases.split(",") if c] or None)
    rep.update({"device_arch": dev_arch, "host": platform.node(), "platform": platform.platform(),
                "seconds": round(time.time() - t0, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S %z")})
    for name, c in rep["cases"].items():
        state = "EQUAL" if c.get("equal") else ("ERROR " + c["error"] if "error" in c else
                                                f"DIFFER {c['differ']} of {c['of']} first {c['first'][:2]}")
        print(f"{name:28s} {state}")
    print(f"{rep['equal']} of {rep['total']} cases bitwise equal on {arch} ({dev_arch}); "
          f"corpus {rep['manifest_digest']} commit {rep['commit']}")
    triton_ok = True
    if a.triton:
        tr = corpus.triton_check(a.corpus, [c for c in a.cases.split(",") if c] or None)
        rep["triton_same_bits"] = tr
        for name, c in tr["cases"].items():
            state = "EQUAL" if c.get("equal") else ("ERROR " + c["error"] if "error" in c else
                                                    f"DIFFER {c['differ']} of {c['of']}")
            print(f"triton {name:28s} {state}")
        print(f"Triton {tr['triton']}: {tr['equal']} of {tr['total']} cases equal to the reference "
              f"(the @lumen_<fold> cases are the ones Lumen routing promises; plain cases use Kiln test schedules)")
        routed = [v for k, v in tr["cases"].items() if "@lumen_" in k]
        triton_ok = all(v.get("equal") for v in routed)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
    if rep["files_bad"] or all("error" in c and c["error"].startswith("no code") for c in rep["cases"].values()):
        print("corpus damaged or no object for this processor:", rep["files_bad"][:5])
        return 2
    return 0 if rep["equal"] == rep["total"] and triton_ok else 1


if __name__ == "__main__":
    sys.exit(main())
