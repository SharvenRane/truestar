"""Write proofs/lean/TruestarProofs/Constants.lean from the constants of src/truestar/kernel/tcexact.py
the AMD CDNA3 matrix core rule of src/truestar/devsim/tensorcore.py and the order free gradient all
reduce of src/truestar/parallel/gridsum.py (T11, Headroom.lean), and AccConstants.lean from those of
kernel/accwidth.py and kernel/ozaki2.py (T10, the accumulator range contract).

The Lean proofs (proofs/lean/TruestarProofs/Instances.lean) are instantiated at these constants and
check their side conditions with `decide`, so a weakened constant (a narrower tensor core window,
another accumulator start, a larger K block or wider digits) makes `lake build` fail;
`AmdInstances.lean` does the same for the CDNA3 widths (a product window below TC_FRAC_BITS_MIN, a
product sum or normalized stage below 23 fraction bits, a normalization floor above 23);
`Headroom.lean` does the same for a grid or a contribution count without int64 headroom.

The constants are read with `ast` (no import of truestar, no torch). Usage:

    python scripts/gen_lean_constants.py            # write the file
    python scripts/gen_lean_constants.py --check    # exit 1 if the file is out of date
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "src" / "truestar" / "kernel"
SRC = KERNEL / "tcexact.py"
SRC_AMD = ROOT / "src" / "truestar" / "devsim" / "tensorcore.py"
GRIDSUM = ROOT / "src" / "truestar" / "parallel" / "gridsum.py"
OUT = ROOT / "proofs" / "lean" / "TruestarProofs" / "Constants.lean"
OUT_ACC = ROOT / "proofs" / "lean" / "TruestarProofs" / "AccConstants.lean"

# (Python name, Lean name, Lean type, meaning)
CONSTANTS = (
    ("TC_FRAC_BITS_MIN", "TC_FRAC_BITS_MIN", "Nat", "narrowest alignment window accepted (fraction bits)"),
    ("_RN", "ACC_START", "Int", "fp16 engine accumulator start C = 1.5 * 2**23"),
    ("TOP_MAX", "TOP_MAX", "Nat", "|d0| <= TOP_MAX"),
    ("LOW_MAX", "LOW_MAX", "Nat", "|d1|, |d2| <= LOW_MAX"),
    ("DIGIT_BITS", "DIGIT_BITS", "Nat", "digit weight 2**-DIGIT_BITS"),
    ("DIGITS", "DIGITS", "Nat", "digits per operand value"),
    ("SUM_BITS", "SUM_BITS", "Nat", "every |I_w| is below 2**SUM_BITS"),
    ("PORTABLE_BK", "PORTABLE_BK", "Nat", "K block of the portable mode"),
    ("MAX_KB", "MAX_KB", "Nat", "largest K block of one exact block"),
)

# The CDNA3 FP16 and BF16 MFMA rule (devsim/tensorcore.py, docs/TENSOR_CORE_MODELS.md section 7)
AMD_CONSTANTS = (
    ("CDNA3_GROUP", "CDNA3_GROUP", "Nat", "CDNA3 products per fused step"),
    ("CDNA3_PROD_FRAC_BITS", "CDNA3_PROD_FRAC_BITS", "Nat", "CDNA3 product window (fraction bits, cut toward zero)"),
    ("CDNA3_DOT_FRAC_BITS", "CDNA3_DOT_FRAC_BITS", "Nat", "CDNA3 product sum aligned to c (fraction bits, round down)"),
    ("CDNA3_NORM_FRAC_BITS", "CDNA3_NORM_FRAC_BITS", "Nat", "CDNA3 normalized sum (fraction bits, round down)"),
    ("CDNA3_NORM_MIN_EXP", "CDNA3_NORM_MIN_EXP", "Int", "CDNA3 lowest exponent of the normalization"),
)

# the order free gradient all reduce (parallel/gridsum.py, T11 Headroom.lean)
GRIDSUM_CONSTANTS = (
    ("GRID_BITS", "OF_GRID_BITS", "Nat", "order free all reduce: grid bits below each element's top"),
    ("SUMMAND_LIMIT", "OF_SUMMAND_LIMIT", "Nat", "order free all reduce: most contributions in one sum"),
    ("GRID_TOP", "OF_GRID_TOP", "Nat", "order free all reduce: largest grid integer magnitude"),
)

# (source file, Python name, Lean name, Lean type, meaning)
ACC_CONSTANTS = (
    ("accwidth.py", "INT32_MAX", "ACC_INT32_MAX", "Int", "largest value of a signed int32 accumulator"),
    ("accwidth.py", "INT64_MAX", "ACC_INT64_MAX", "Int", "largest value of a signed int64 accumulator"),
    ("accwidth.py", "INT8_MAG", "INT8_MAG", "Nat", "declared bound of an int8 operand, |v| <= INT8_MAG"),
    ("accwidth.py", "RESIDUE_MAG", "RESIDUE_MAG", "Nat", "declared bound of a balanced CRT residue"),
    ("ozaki2.py", "MAX_K", "CRT_MAX_K", "Nat", "longest K of one CRT residue GEMM"),
)


def _literals(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            names = [target] if isinstance(target, ast.Name) else (
                list(target.elts) if isinstance(target, ast.Tuple) else [])
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(target, ast.Tuple) and not isinstance(value, (tuple, list)):
                continue
            values = [value] if isinstance(target, ast.Name) else list(value)
            for n, v in zip(names, values):
                if isinstance(n, ast.Name) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    found[n.id] = v
    return found


def _whole(py: str, v, path: Path) -> int:
    if isinstance(v, float) and not v.is_integer():
        raise SystemExit(f"{py} = {v} in {path} is not a whole number")
    return int(v)


def read_acc_constants() -> dict:
    """The constants of the accumulator range contract (accwidth.py, ozaki2.py)."""
    out = {}
    for f, py, lean, _, _ in ACC_CONSTANTS:
        found = _literals(KERNEL / f)
        if py not in found:
            raise SystemExit(f"{py} not found as a literal in {KERNEL / f}")
        out[lean] = _whole(py, found[py], KERNEL / f)
    return out


def render_acc(values: dict) -> str:
    lines = [
        "-- Generated by scripts/gen_lean_constants.py from src/truestar/kernel/accwidth.py and ozaki2.py.",
        "-- Do not edit by hand: rerun the script (tests/test_lean_constants.py checks it is current).",
        "namespace Truestar.Const",
        "",
    ]
    for _, _, lean, typ, meaning in ACC_CONSTANTS:
        lines.append(f"/-- {meaning} -/")
        lines.append(f"def {lean} : {typ} := {values[lean]}")
    lines += ["", "end Truestar.Const", ""]
    return "\n".join(lines)


def read_constants(path: Path = SRC, table=CONSTANTS) -> dict:
    """Module level integer constants of tcexact.py (floats must be whole numbers); ``table`` and
    ``path`` select another source (the CDNA3 rule)."""
    found = _literals(path)
    out = {}
    for py, lean, _, _ in table:
        if py not in found:
            raise SystemExit(f"{py} not found as a literal in {path}")
        v = found[py]
        if float(v) != int(v):
            raise SystemExit(f"{py} = {v} is not a whole number")
        out[lean] = int(v)
    return out


def all_constants() -> dict:
    return {**read_constants(), **read_constants(SRC_AMD, AMD_CONSTANTS),
            **read_constants(GRIDSUM, GRIDSUM_CONSTANTS)}


read_all = all_constants   # the name wt/v04-intreduce used


def render(values: dict) -> str:
    lines = [
        "-- Generated by scripts/gen_lean_constants.py from src/truestar/kernel/tcexact.py,",
        "-- src/truestar/devsim/tensorcore.py (the CDNA3 rule) and src/truestar/parallel/gridsum.py.",
        "-- Do not edit by hand: rerun the script (tests/test_lean_constants.py checks it is current).",
        "namespace Truestar.Const",
        "",
    ]
    for _, lean, typ, meaning in CONSTANTS + AMD_CONSTANTS + GRIDSUM_CONSTANTS:
        lines.append(f"/-- {meaning} -/")
        lines.append(f"def {lean} : {typ} := {values[lean]}")
    lines += ["", "end Truestar.Const", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the Lean file is out of date")
    args = ap.parse_args(argv)
    files = ((OUT, render(all_constants())), (OUT_ACC, render_acc(read_acc_constants())))
    if args.check:
        stale = [o for o, text in files if (o.read_text(encoding="utf-8") if o.exists() else "") != text]
        for o in stale:
            print(f"{o} is out of date: run scripts/gen_lean_constants.py", file=sys.stderr)
        return 1 if stale else 0
    for o, text in files:
        o.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {o}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
