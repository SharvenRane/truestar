"""Key the shipped Lumen validations (src/truestar/lumen/shipped/v_*.json) under this tree's proof key, on the CPU.

    PYTHONPATH=src python scripts/rekey_lumen_validations.py --old-from REV VERSION NUMPY [--arch sm_89]
    PYTHONPATH=src python scripts/rekey_lumen_validations.py --old-id HEX [--arch sm_89]
    PYTHONPATH=src python scripts/rekey_lumen_validations.py --check [--arch sm_89]

A shipped validation entry is stored under sha256(tag | proof key | PTX text) (lumen/gemm.py,
``validated``) and holds only that key, the verdict and the validator's info. When only the proof key
changes (an edit of a proof source, or the 0.4 change that took the Truestar and NumPy versions out of
it), the PTX texts and checks of the library are the same, but every key moves. This script finds them
again without a GPU: it generates, for the arch, the PTX of every float32 GEMM build a library build
can validate (every schedule list of lumen/gemm_f32.py, both kinds, both B and A layouts, every
epilogue, the split K chunk kernel), and for every shipped key the one (tag, text) whose key under the
OLD proof key it is: a sha256 match, not a guess. Then it builds each matched kernel again the way
the library builder does (``compile_gemm32(..., load=False)`` with TRUESTAR_AOT_RECORD, the shipped
library off and an empty cache), so the validator of this tree runs again on the CPU, and requires
each recorded entry to pass with the shipped entry's info (every field but the timing ``seconds``)
under the key this tree computes. Only then are the shipped entries replaced: the same verdict and
info under the new key. Nothing is written when one shipped key has no match or one validation fails.

--old-from REV VERSION NUMPY computes the old proof key of the 0.3 and 0.4 keying (the Truestar and
NumPy versions and the proof sources as committed at REV); --old-id gives it directly. --check writes
nothing and exits 1 unless every shipped key is this tree's key for a generated build.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import lumen_archs  # noqa: E402
from truestar.lumen import gemm, gemm_f32 as g  # noqa: E402

SHIPPED = gemm.SHIPPED


def old_proof_key(rev: str, version: str, numpy_version: str) -> str:
    """The proof key of the keying before 0.4 (Truestar and NumPy versions in it) for the proof
    sources as committed at ``rev``."""
    h = hashlib.sha256(f"truestar {version}|numpy {numpy_version}|".encode())
    for name in gemm._PROOF_SOURCES:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:src/truestar/lumen/{name}"], capture_output=True,
                             check=True).stdout
        h.update(name.encode() + b"|" + hashlib.sha256(src).digest())
    return h.hexdigest()[:32]


def _configs():
    cfgs = list(g.SCONFIGS.values()) + list(g.TCONFIGS.values()) + list(g.AUTO) + list(g.AUTO_BIG) \
        + list(g.AUTO_MID) + list(g.AUTO_SMALL) + [c for v in g.FALLBACK.values() for c in v]
    for bl in ("kn", "nk"):
        for al in ("mk", "km"):
            cfgs += g.tune_space(bl, 64, 64, 64, al)
    for M, N in ((1, 64), (512, 512), (64, 4096), (4096, 4096)):
        for al in ("mk", "km"):
            cfgs.append(g.default_v2(M, N, 142, al))
    out, seen = [], set()
    for c in cfgs:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def builds(arch: str):
    """Every (unit, tag, text) of a float32 GEMM build for ``arch``: unit = (cfg, kind, b_layout,
    epi, a_layout, split); a split unit validates two chunks under two tags, as compile_gemm32 does."""
    epis = [g.Epilogue(*b) for b in itertools.product((False, True), repeat=4)]
    for cfg, kind, bl, al, epi, split in itertools.product(_configs(), ("fma", "tf32"), ("kn", "nk"), ("mk", "km"),
                                                           epis, (0, g.SPLIT_KM)):
        if split and epi != g.PLAIN:
            continue
        try:
            text = g.generate(cfg, kind, bl, epi, arch, al, split)
        except Exception:  # noqa: BLE001 (a combination the generator refuses is not a build)
            continue
        ks, order = g.ORDERS[kind].kstep, g.ORDERS[kind]
        smem = f"smem {g.smem_bytes(cfg)} {g.smem_bytes(cfg, bl, al)}"
        unit = (cfg, kind, bl, epi, al, split)
        if split:
            M = cfg.BM - (4 if al == "km" else 1) if cfg.BM > 16 else cfg.BM
            sz = (M, cfg.BN, split + cfg.BK * (cfg.stages + 1) - 4)
            tag = f"check32|{cfg!r}|{kind}|{bl}|{epi!r}|{sz}|{al}|{split}|{smem}|kstep {ks}|{order}"
            yield unit, tag + "|0", text
            yield unit, tag + "|1", text
        else:
            yield unit, f"check32|{cfg!r}|{kind}|{bl}|{epi!r}|{al}|{smem}|kstep {ks}|{order}", text


def key(tag: str, proof: str, text: str) -> str:
    return hashlib.sha256(f"{tag}|{proof}|".encode() + text.encode()).hexdigest()[:40]


def shipped_entries(directory: str = SHIPPED, arch: str = None):
    """{key: entry} of the validations in ``directory``; with ``arch``, without those the arch record
    (lumen_archs) lists under another arch (their PTX targets that arch, no ``arch`` build has it)."""
    out = {}
    other = lumen_archs.of_other_archs(directory, arch) if arch is not None else set()
    for f in sorted(os.listdir(directory)):
        if f.startswith("v_") and f.endswith(".json") and f[2:-5] not in other:
            with open(os.path.join(directory, f)) as fh:
                out[f[2:-5]] = json.load(fh)
    return out


def match(old_proof: str, arch: str, directory: str = SHIPPED):
    """{shipped key: (unit, tag, text)} for the shipped keys made under ``old_proof``, and the
    shipped keys that match no build."""
    want = shipped_entries(directory, arch)
    found = {}
    for unit, tag, text in builds(arch):
        k = key(tag, old_proof, text)
        if k in want:
            found[k] = (unit, tag, text)
    return found, sorted(set(want) - set(found))


def _no_seconds(info):
    return {k: v for k, v in (info or {}).items() if k != "seconds"}


def rebuild(units, arch: str):
    """Build each unit as the library builder does and return {key: entry} of the recorded
    validations (TRUESTAR_AOT_RECORD/lumen/v_*.json): the validator of this tree runs on the CPU."""
    rec, cache = tempfile.mkdtemp(prefix="tsrekey_rec_"), tempfile.mkdtemp(prefix="tsrekey_cache_")
    saved = {k: os.environ.get(k) for k in ("TRUESTAR_AOT", "TRUESTAR_AOT_RECORD", "TRUESTAR_CACHE_DIR",
                                            "TRUESTAR_LUMEN_DISK_CACHE")}
    os.environ.update(TRUESTAR_AOT="0", TRUESTAR_AOT_RECORD=rec, TRUESTAR_CACHE_DIR=cache)
    os.environ.pop("TRUESTAR_LUMEN_DISK_CACHE", None)
    try:
        for cfg, kind, bl, epi, al, split in units:
            g._cache.clear()
            g.compile_gemm32(cfg, kind, bl, epi, arch=arch, load=False, a_layout=al, split=split)
        return shipped_entries(os.path.join(rec, "lumen"))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(rec, ignore_errors=True)
        shutil.rmtree(cache, ignore_errors=True)


def check(arch: str, directory: str = SHIPPED) -> list:
    """The shipped keys that are not this tree's key for any generated build (empty: current)."""
    gemm._VALIDATOR_ID = None
    _, missing = match(gemm._validator_id(), arch, directory)
    return missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--old-from", nargs=3, metavar=("REV", "VERSION", "NUMPY"))
    src.add_argument("--old-id")
    src.add_argument("--check", action="store_true")
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--dir", default=SHIPPED)
    a = ap.parse_args(argv)
    if a.check:
        missing = check(a.arch, a.dir)
        n = len(shipped_entries(a.dir, a.arch))
        print(f"{n - len(missing)} of {n} shipped validations carry this tree's key"
              + ("" if not missing else f"; stale, first: {missing[:3]}"))
        return 1 if missing else 0
    old = a.old_id or old_proof_key(*a.old_from)
    gemm._VALIDATOR_ID = None
    new = gemm._validator_id()
    shipped = shipped_entries(a.dir, a.arch)
    found, missing = match(old, a.arch, a.dir)
    print(f"old proof key {old}, new {new}: {len(found)} of {len(shipped)} shipped keys matched")
    if missing:
        print(f"REFUSED: {len(missing)} shipped keys match no build, first: {missing[:3]}")
        return 1
    units = list(dict.fromkeys(u for u, _, _ in found.values()))
    fresh = rebuild(units, a.arch)
    out, bad = {}, []
    for k, (unit, tag, text) in sorted(found.items()):
        nk = key(tag, new, text)
        got = fresh.get(nk)
        if got is None or got.get("passed") is not True or _no_seconds(got.get("info")) != _no_seconds(shipped[k].get("info")):
            bad.append((k, nk, got))
            continue
        out[k] = (nk, {"key": nk, "passed": True, "info": shipped[k].get("info")})
    if bad:
        print(f"REFUSED: {len(bad)} entries did not validate again to the shipped info, first: {bad[0]}")
        return 1
    for k, (nk, body) in out.items():
        os.remove(os.path.join(a.dir, f"v_{k}.json"))
    for k, (nk, body) in out.items():
        with open(os.path.join(a.dir, f"v_{nk}.json"), "wb") as f:
            f.write(json.dumps(body, default=str).encode())
    record = lumen_archs.read(a.dir)
    if record:
        for other in record.values():
            other.difference_update(out)
        record[a.arch] = record.get(a.arch, set()) | {nk for nk, _ in out.values()}
        lumen_archs.write(a.dir, record)
    print(f"rekeyed {len(out)} entries: each validated again on the CPU under {new}, verdict and info the shipped ones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
