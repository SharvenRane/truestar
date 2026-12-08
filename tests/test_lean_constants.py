"""The Lean proofs (proofs/lean) are instantiated at tcexact's and gridsum's constants.

* proofs/lean/TruestarProofs/Constants.lean must be the file scripts/gen_lean_constants.py writes
  from the current src/truestar/kernel/tcexact.py and src/truestar/parallel/gridsum.py, and its
  values must equal the imported modules';
* with `lake` on PATH: `lake build` passes, `lake exe tccheck` agrees with the Python simulator on
  every probe vector, and a weakened TC_FRAC_BITS_MIN, accumulator start or CDNA3 width (the
  AMD instance, AmdInstances.lean) makes the build fail.
  Skipped where Lean is not installed (Lean runs on the server, see docs/PROOFS.md).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from truestar.devsim import tensorcore as TC
from truestar.kernel import tcexact as X
from truestar.parallel import gridsum as GS

ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / "proofs" / "lean"
CONSTS = LEAN / "TruestarProofs" / "Constants.lean"
ACC_CONSTS = LEAN / "TruestarProofs" / "AccConstants.lean"


def _gen():
    spec = importlib.util.spec_from_file_location("gen_lean_constants",
                                                  ROOT / "scripts" / "gen_lean_constants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_file_is_current():
    g = _gen()
    assert CONSTS.read_text(encoding="utf-8") == g.render(g.all_constants()), \
        "Constants.lean is stale: run scripts/gen_lean_constants.py"


def test_lean_values_equal_python_constants():
    text = CONSTS.read_text(encoding="utf-8")
    vals = {m.group(1): int(m.group(2)) for m in re.finditer(r"^def (\w+) : \w+ := (-?\d+)$", text, re.M)}
    assert vals == {
        "TC_FRAC_BITS_MIN": X.TC_FRAC_BITS_MIN,
        "ACC_START": int(X._RN),
        "TOP_MAX": X.TOP_MAX,
        "LOW_MAX": X.LOW_MAX,
        "DIGIT_BITS": X.DIGIT_BITS,
        "DIGITS": X.DIGITS,
        "SUM_BITS": X.SUM_BITS,
        "PORTABLE_BK": X.PORTABLE_BK,
        "MAX_KB": X.MAX_KB,
        "CDNA3_GROUP": TC.CDNA3_GROUP,
        "CDNA3_PROD_FRAC_BITS": TC.CDNA3_PROD_FRAC_BITS,
        "CDNA3_DOT_FRAC_BITS": TC.CDNA3_DOT_FRAC_BITS,
        "CDNA3_NORM_FRAC_BITS": TC.CDNA3_NORM_FRAC_BITS,
        "CDNA3_NORM_MIN_EXP": TC.CDNA3_NORM_MIN_EXP,
        "OF_GRID_BITS": GS.GRID_BITS,
        "OF_SUMMAND_LIMIT": GS.SUMMAND_LIMIT,
        "OF_GRID_TOP": GS.GRID_TOP,
    }
    assert X._RN == 1.5 * 2 ** 23
    # the Lean CDNA3 instance is about the rule the simulator and the checker use
    u = TC.GENERATIONS["cdna3"]["fp16"]
    assert (u.group, u.frac_bits, u.dot_frac_bits, u.norm_frac_bits, u.norm_min_exp) == (
        vals["CDNA3_GROUP"], vals["CDNA3_PROD_FRAC_BITS"], vals["CDNA3_DOT_FRAC_BITS"],
        vals["CDNA3_NORM_FRAC_BITS"], vals["CDNA3_NORM_MIN_EXP"])
    assert TC.GENERATIONS["cdna3"]["bf16"].frac_bits == vals["CDNA3_PROD_FRAC_BITS"]
    # what Headroom.lean (T11) decides at these values, in Python too
    assert GS.SUMMAND_LIMIT * GS.GRID_TOP < 2 ** 63 and GS.SUMMAND_LIMIT <= 2 ** 24 - 1
    assert GS.GRID_TOP == (2 ** 24 - 1) * 2 ** (GS.GRID_BITS - 24) and GS.GRID_TOP < 2 ** 39


def _lean_values(path):
    text = path.read_text(encoding="utf-8")
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^def (\w+) : \w+ := (-?\d+)$", text, re.M)}


def test_acc_constants_file_is_current_and_equal_to_python():
    from truestar.kernel import accwidth as W
    from truestar.kernel import ozaki2 as O
    g = _gen()
    assert ACC_CONSTS.read_text(encoding="utf-8") == g.render_acc(g.read_acc_constants()), \
        "AccConstants.lean is stale: run scripts/gen_lean_constants.py"
    assert _lean_values(ACC_CONSTS) == {
        "ACC_INT32_MAX": W.INT32_MAX, "ACC_INT64_MAX": W.INT64_MAX, "INT8_MAG": W.INT8_MAG,
        "RESIDUE_MAG": W.RESIDUE_MAG, "CRT_MAX_K": O.MAX_K,
    }


def test_acc_instances_hold_in_python():
    """The side conditions AccWidth.lean checks with `decide`, as numbers (the Lean build owes the
    proof where Lean is not installed)."""
    from truestar.kernel import accwidth as W
    from truestar.kernel import ozaki2 as O
    assert W.INT32_MAX == 2 ** 31 - 1 == int(np.iinfo(np.int32).max)
    assert W.INT64_MAX == 2 ** 63 - 1 == int(np.iinfo(np.int64).max)
    assert W.INT8_MAG == 128 == -int(np.iinfo(np.int8).min)
    assert O.MAX_K * W.RESIDUE_MAG * W.RESIDUE_MAG <= W.INT32_MAX
    assert (O.MAX_K + 1) * W.RESIDUE_MAG * W.RESIDUE_MAG > W.INT32_MAX
    assert X.MAX_KB * X.TOP_MAX * X.TOP_MAX <= W.INT32_MAX
    assert all(abs(m // 2) <= W.RESIDUE_MAG and (m - 1) // 2 <= W.RESIDUE_MAG for m in O.MODULI)
    text = (LEAN / "TruestarProofs" / "AccWidth.lean").read_text(encoding="utf-8")
    for name in ("dot_abs_le", "partial_le", "chunk_int32_exact", "combine_int64_exact",
                 "int32_limit_ok", "int64_limit_ok", "int8_mag_ok", "crt_k_ok", "tc_digit_k_ok"):
        assert f"theorem {name}" in text, name
    assert "sorry" not in text
    assert "import TruestarProofs.AccWidth" in (LEAN / "TruestarProofs.lean").read_text(encoding="utf-8")


def test_fixture_present():
    import json
    data = json.loads((LEAN / "fixtures" / "tc_probes.json").read_text(encoding="utf-8"))
    fams = {p["family"] for p in data["probes"]}
    assert {"xchip", "random", "digits", "variants"} <= fams
    assert len(data["probes"]) >= 200 and len(data["fp8"]) == 256


needs_lake = pytest.mark.skipif(shutil.which("lake") is None, reason="Lean (lake) not installed")


def _lake(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["lake", *args], cwd=cwd, capture_output=True, text=True, timeout=1800)


@needs_lake
def test_lake_build_and_cross_check():
    r = _lake(LEAN, "build")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sorry" not in (r.stdout + r.stderr)
    r = _lake(LEAN, "exe", "tccheck", "fixtures/tc_probes.json")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "mismatches: 0" in r.stdout


@needs_lake
@pytest.mark.parametrize("name,value", [("TC_FRAC_BITS_MIN", "23"), ("TC_FRAC_BITS_MIN", "22"),
                                        ("ACC_START", "8388608"), ("ACC_START", "16000000"),
                                        ("MAX_KB", "256"), ("CDNA3_PROD_FRAC_BITS", "23"),
                                        ("CDNA3_DOT_FRAC_BITS", "22"), ("CDNA3_NORM_FRAC_BITS", "22"),
                                        ("CDNA3_NORM_MIN_EXP", "24"), ("OF_SUMMAND_LIMIT", "33554432"),
                                        ("OF_GRID_TOP", "1099511562240"), ("OF_GRID_BITS", "40")])
def test_weakened_constant_fails_build(tmp_path, name, value):
    work = tmp_path / "lean"
    shutil.copytree(LEAN, work, ignore=shutil.ignore_patterns("fixtures"))
    c = work / "TruestarProofs" / "Constants.lean"
    text, n = re.subn(rf"^(def {name} : \w+ := )-?\d+$", rf"\g<1>{value}", c.read_text(), flags=re.M)
    assert n == 1
    c.write_text(text)
    target = ("TruestarProofs.AmdInstances" if name.startswith("CDNA3") else
              "TruestarProofs.Headroom" if name.startswith("OF_") else "TruestarProofs.Instances")
    r = _lake(work, "build", target)
    assert r.returncode != 0, f"build passed with {name} = {value}"


@needs_lake
@pytest.mark.parametrize("name,value", [("ACC_INT32_MAX", "2147483648"), ("ACC_INT64_MAX", "9223372036854775808"),
                                        ("INT8_MAG", "127"), ("CRT_MAX_K", "131072")])
def test_weakened_acc_constant_fails_build(tmp_path, name, value):
    work = tmp_path / "lean"
    shutil.copytree(LEAN, work, ignore=shutil.ignore_patterns("fixtures"))
    c = work / "TruestarProofs" / "AccConstants.lean"
    text, n = re.subn(rf"^(def {name} : \w+ := )-?\d+$", rf"\g<1>{value}", c.read_text(), flags=re.M)
    assert n == 1
    c.write_text(text)
    r = _lake(work, "build", "TruestarProofs.AccWidth")
    assert r.returncode != 0, f"build passed with {name} = {value}"
