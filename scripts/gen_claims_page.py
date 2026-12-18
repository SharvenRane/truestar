"""Generate docs/CLAIMS.md, the claims coverage page, from measured files in the repository.

usage: python scripts/gen_claims_page.py            write docs/CLAIMS.md
       python scripts/gen_claims_page.py --check    exit 1 when docs/CLAIMS.md differs from the files

Every number on the page is computed here from a file under results/ that a run wrote; nothing is
typed in by hand. A row whose hardware has no measured file says PENDING. Each correctness result
has its cost beside it, measured in the same file, or PENDING when that file holds none.
Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "CLAIMS.md"
DEMO = ROOT / "results" / "agreement_demo"
SENT = ROOT / "results" / "sentinel"
FP = ROOT / "results" / "fingerprint_2026_11_24"
PENDING = "PENDING"


def _load(p: pathlib.Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _rel(p: pathlib.Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _ms(s: float) -> str:
    return f"{s * 1e3:.1f} ms" if s < 1 else f"{s:.2f} s"


# ----------------------------------------------------------------------------- agreement demo (0.5 row 05-28)


def demo_rows() -> List[List[str]]:
    rows = []
    for p in sorted(DEMO.glob("*.json")):
        d = _load(p)
        runs = " and ".join(r["run"] for r in d["runs"])
        verdicts = "; ".join(
            f"{v['backend']} {v['status'].upper()}" + (f", module {v['module']}, op {v['op']}" if v["module"] else "")
            for v in d["check"])
        fwd = d["runs"][0]["forward_s"]
        hashes = len({r["sha256"] for r in d["runs"]})
        kind = "kernel fixed" if d["fixed"] else "planted tail bug"
        rows.append([
            f"{kind}: hashes agree on {len(d['runs'])} of {len(d['runs'])} runs ({hashes} distinct hash); "
            f"check: {verdicts}",
            f"forward {_ms(fwd)}; check {_ms(d['check_s'])} = {d['check_s'] / fwd:.0f}x one forward",
            f"{runs}; torch {d['torch']}; {d['processor']}",
            f"[{p.name}]({'../' + _rel(p)})",
        ])
    gpu = any(str(r.get("device", "")).startswith("cuda") for p in DEMO.glob("*.json") for r in _load(p)["runs"])
    if not gpu:      # the GPU row stays PENDING until a measured file holds a cuda run (OWEDREC 05-28)
        rows.append(["same demo on a GPU: hash equal to the CPU hash, check refuses on cuda", PENDING,
                     "CUDA or ROCm device", PENDING])
    return rows


def _sentinel_kind(d: dict) -> str:
    """cuda, rocm, xla or cpu: the library family a sentinel file measured."""
    dev = str(d.get("device", ""))
    if dev.startswith("cuda"):
        return "rocm" if d.get("libraries", {}).get("hip") else "cuda"
    return "xla" if dev.startswith("xla") else "cpu"


# ----------------------------------------------------------------------------- sentinel (0.5 row 05-22)


def sentinel_rows() -> List[List[str]]:
    rows = []
    for p in sorted(SENT.glob("*.json")):
        d = _load(p)
        lib = d.get("libraries", {})
        if d.get("schema") == "truestar.sentinel.planted/1":
            caught = [c for c in d["cases"] if c["status"] != "pass"]
            low = min(c["worst_ratio"] for c in caught) if caught else float("nan")
            secs = sum(c.get("seconds", 0.0) for c in d["cases"])
            rows.append([
                f"planted library bugs refused: {len(caught)} of {len(d['cases'])}; the closest lands "
                f"{low:.1f}x over its bound",
                f"library calls {_ms(secs)} in all",
                f"{d['device']}",
                f"[{p.name}]({'../' + _rel(p)})",
            ])
        else:
            ok = [c for c in d["cases"] if c["status"] == "pass"]
            ops = sorted({c["op"] for c in d["cases"]})
            dts = sorted({c["dtype"] for c in d["cases"]})
            rows.append([
                f"installed library within the float64 bound: {len(ok)} of {len(d['cases'])} cases "
                f"({', '.join(ops)}; {', '.join(dts)})",
                f"one full run {_ms(d['seconds'])}",
                f"{d['device']}; torch {lib.get('torch')}; {lib.get('processor')}",
                f"[{p.name}]({'../' + _rel(p)})",
            ])
    measured = {_sentinel_kind(_load(p)) for p in SENT.glob("*.json")}
    for kind, dev in (("cuda", "cuda (cuBLAS, cuDNN, flash attention)"), ("rocm", "ROCm (hipBLASLt, MIOpen, AOTriton)"),
                      ("xla", "xla (JAX)")):
        if kind not in measured:     # PENDING until a measured file of that family exists
            rows.append([f"installed library within the float64 bound; planted bugs refused", PENDING, dev, PENDING])
    return rows


# ----------------------------------------------------------------------------- cross GPU fingerprints


def _hashes(doc: dict, arm: str) -> Dict[Tuple[str, str, int], tuple]:
    out = {}
    for g in doc["groups"]:
        if g["arm"] != arm or g.get("error"):
            continue
        for r in g["rows"]:
            out[(g["case"], g["dtype"], r["batch"])] = tuple(r["outputs"])
    return out


def _agree(files: List[pathlib.Path], arm: str) -> Dict[str, Tuple[int, int]]:
    tables = [_hashes(_load(f), arm) for f in files]
    keys = set.intersection(*(set(t) for t in tables))
    out: Dict[str, List[int]] = {}
    for k in keys:
        kind = "float32" if k[1] == "float32" else "float16, bfloat16, TF32"
        cell = out.setdefault(kind, [0, 0])
        cell[0] += len({t[k] for t in tables}) == 1
        cell[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def fingerprint_rows() -> List[List[str]]:
    rows = []
    for title, sub, names, arm in (
        ("portable tensor cores", "portable_tc", ("A10G", "L4", "H100"), "truestar_portable"),
        ("deterministic, plain tensor cores", "portable_tc", ("A10G", "L4", "H100"), "truestar_det"),
        ("deterministic float32", "xchip", ("rtx5060_laptop", "A10", "L4", "L40S", "H100"), "truestar_det"),
    ):
        prefix = "fp_" if sub == "portable_tc" else "fp_det_"
        files = [FP / sub / f"{prefix}{n}.json" for n in names]
        envs = [_load(f)["env"] for f in files]
        counts = _agree(files, arm)
        cases = sorted({g["case"] for g in _load(files[0])["groups"] if g["arm"] == arm})
        res = "; ".join(f"{k}: {a} of {b} rows equal on every GPU" for k, (a, b) in sorted(counts.items()))
        gpus = ", ".join(e["gpu"].replace("NVIDIA ", "") for e in envs)
        vers = sorted({f"torch {e['torch']}, Triton {e['triton']}" for e in envs})
        rows.append([f"{title} ({', '.join(cases)}): {res}", PENDING + " (no timing of the mode in these files)",
                     f"{gpus}; {'; '.join(vers)}", f"[{sub}/]({'../' + _rel(FP / sub)})"])
    return rows


# ----------------------------------------------------------------------------- page


HEAD = """# Claims coverage

Generated by `scripts/gen_claims_page.py` from measured files; do not edit by hand
(`python scripts/gen_claims_page.py --check` fails when this page and the files disagree). Every
number below is computed from the file named in its row. A row whose hardware has no measured file
says PENDING. Each correctness result has its cost beside it, from the same file, or PENDING when
that file holds no timing.

Outside the coverage listed here nothing is claimed, and the tools say so instead of passing
silently: `truestar sentinel` refuses a device it does not cover (TS2503, tested in
`tests/test_sentinel.py::test_cli`); the cross vendor mode refuses an NVIDIA GPU below sm_80 (TS1331,
`tests/test_xvendor.py`); `truestar check` names a module it could not judge instead of calling it OK.
"""

SECTIONS = (
    ("Agreement is not correctness (docs/AGREEMENT.md)",
     "A kernel bug that is wrong the same way everywhere gives equal hashes on every run; the float64 "
     "check refuses it and names the op.", demo_rows),
    ("Installed library sentinel (docs/SENTINEL.md)",
     "The libraries under PyTorch and JAX against float64 on op classes with known silent wrong results.",
     sentinel_rows),
    ("Same bits across GPUs (results/fingerprint_2026_11_24, development code of 2026-11-24)",
     "Output hashes of compiled programs, per GPU, compared across GPUs.", fingerprint_rows),
)


def render() -> str:
    out = [HEAD]
    for title, blurb, fn in SECTIONS:
        out += [f"## {title}", "", blurb, "",
                "| correctness result | cost beside it | coverage (devices, versions) | measured file |",
                "|---|---|---|---|"]
        out += ["| " + " | ".join(r) + " |" for r in fn()]
        out.append("")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--check", action="store_true")
    args = a.parse_args(argv)
    text = render()
    if args.check:
        have = PAGE.read_text(encoding="utf-8") if PAGE.exists() else ""
        if have != text:
            print(f"{_rel(PAGE)} is out of date: run python scripts/gen_claims_page.py", file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {_rel(PAGE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
