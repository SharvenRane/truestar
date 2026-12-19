"""The shipped Lumen validations (lumen/shipped/v_*.json) are keyed on what decides their verdict.

Up to 0.4 the key held the Truestar and NumPy versions, so every version bump left the whole shipped
library unreachable and a pip install validated every schedule again in its first call. The key is
now the PTX text, the check's tag and the proof sources (gemm._validator_id). These tests run on the
CPU: scripts/rekey_lumen_validations.py generates the PTX of every float32 GEMM build for sm_89 (the
arch the library is built for) and finds each shipped key among them by its sha256.
"""

import importlib.util
import json
import os
import shutil

import pytest

from truestar.lumen import gemm, gemm_f32 as g32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rekey():
    spec = importlib.util.spec_from_file_location("rekey_lumen_validations",
                                                  os.path.join(ROOT, "scripts", "rekey_lumen_validations.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _rekey()
ARCH = "sm_89"


@pytest.fixture(scope="module")
def found():
    gemm._VALIDATOR_ID = None
    got, missing = R.match(gemm._validator_id(), ARCH)
    return got, missing


def test_every_shipped_validation_carries_this_trees_key(found):
    got, missing = found
    assert got, "no shipped validation found"
    assert not missing, (f"{len(missing)} shipped validations are stale for this tree's proof sources: run "
                         "scripts/rekey_lumen_validations.py (CPU) or scripts/build_aot_library.py --clean")


def test_a_version_bump_changes_no_shipped_key(monkeypatch):
    import numpy
    import truestar
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    before = gemm._validator_id()
    monkeypatch.setattr(truestar, "__version__", "99.1.0")
    monkeypatch.setattr(numpy, "__version__", "0.0.0-other")
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    assert gemm._validator_id() == before
    assert R.check(ARCH) == []
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)


def test_a_changed_kernel_changes_its_key(found, monkeypatch, tmp_path):
    got, _ = found
    shipped = set(R.shipped_entries(arch=ARCH))
    k, (unit, tag, text) = sorted(got.items())[0]
    proof = gemm._validator_id()
    assert R.key(tag, proof, text) == k
    # the kernel's text: one instruction more is another key, and no shipped one
    edited = text.replace("ret;", "bar.sync 0;\n    ret;", 1)
    assert edited != text
    assert R.key(tag, proof, edited) not in shipped
    # the same text under another check (another tag) is another key
    assert R.key(tag + "|other", proof, text) not in shipped
    # a proof source edited (one byte appended to gemm_validate.py on a copy): every shipped key goes stale
    here = os.path.dirname(gemm.__file__)
    for name in gemm._PROOF_SOURCES:
        shutil.copy(os.path.join(here, name), tmp_path / name)
    (tmp_path / "gemm_validate.py").write_bytes((tmp_path / "gemm_validate.py").read_bytes() + b"# edited")
    monkeypatch.setattr(gemm.os.path, "abspath", lambda p, _real=os.path.abspath: str(tmp_path / "gemm.py")
                        if os.path.basename(p) == "gemm.py" else _real(p))
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    assert gemm._validator_id() != proof
    assert len(R.check(ARCH)) == len(shipped)
    monkeypatch.undo()
    gemm._VALIDATOR_ID = None


def test_crlf_sources_give_the_lf_key(monkeypatch, tmp_path):
    here = os.path.dirname(gemm.__file__)
    for name in gemm._PROOF_SOURCES:
        data = open(os.path.join(here, name), "rb").read().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(data.replace(b"\n", b"\r\n"))
    gemm._VALIDATOR_ID = None
    lf = gemm._validator_id()
    monkeypatch.setattr(gemm.os.path, "abspath", lambda p, _real=os.path.abspath: str(tmp_path / "gemm.py")
                        if os.path.basename(p) == "gemm.py" else _real(p))
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    assert gemm._validator_id() == lf
    monkeypatch.undo()
    gemm._VALIDATOR_ID = None


def test_shipped_validations_are_what_a_fresh_build_records(found):
    """A subset (one build of each epilogue found in the library) built again as the
    library builder does, the validator running on the CPU: the recorded entries carry the shipped
    keys, a pass and the shipped info (every field but the timing seconds)."""
    got, _ = found
    shipped = R.shipped_entries(arch=ARCH)
    pick = {}
    for k, (unit, tag, text) in sorted(got.items()):
        pick.setdefault(unit[3], (k, unit))
    assert len(pick) >= 2
    fresh = R.rebuild([u for _, u in pick.values()], ARCH)
    g32._cache.clear()
    for k, _ in pick.values():
        assert k in fresh, k
        assert fresh[k]["passed"] is True and fresh[k]["key"] == k
        assert R._no_seconds(fresh[k]["info"]) == R._no_seconds(shipped[k]["info"])


def _builder():
    spec = importlib.util.spec_from_file_location("build_aot_library", os.path.join(ROOT, "scripts", "build_aot_library.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_arch_record_lists_every_shipped_validation_under_its_arch(found):
    """VALIDATION_ARCHS.json lists each shipped validation under one arch, and the sm_89 list is
    exactly the validations an sm_89 build has (their PTX says .target sm_89)."""
    got, _ = found
    import lumen_archs
    record = lumen_archs.read(R.SHIPPED)
    listed = [k for keys in record.values() for k in keys]
    assert len(listed) == len(set(listed))
    assert sorted(listed) == lumen_archs.validation_keys(R.SHIPPED)
    assert record[ARCH] == set(got)


def test_a_clean_build_on_another_arch_keeps_this_archs_validations(found, tmp_path):
    """The A10G gate (2026-12-14) rebuilt the library on sm_86 with --clean: the build removed every
    shipped sm_89 validation and recorded sm_86 ones, and the shipped keys tests went red there. A
    clean build of one arch now replaces that arch's validations only. Replayed on the CPU: the
    shipped validations copied, the builder's clean and install for an sm_86 stack with validations
    of two units recorded at sm_86 by the builder's own path (R.rebuild)."""
    got, _ = found
    b = _builder()
    lout, out, rec = tmp_path / "shipped", tmp_path / "aotlib", tmp_path / "rec"
    lout.mkdir()
    for f in os.listdir(R.SHIPPED):
        if os.path.isfile(os.path.join(R.SHIPPED, f)):
            shutil.copy(os.path.join(R.SHIPPED, f), lout / f)
    tag, sub = "triton-3.9.0_cuda-86", "ptxas-12.9.86_sm_86"
    units = []
    for k, (unit, tag89, text) in sorted(got.items()):
        if unit not in units:
            units.append(unit)
        if len(units) == 2:
            break
    fresh = R.rebuild(units, "sm_86")
    g32._cache.clear()
    assert fresh and not set(fresh) & set(got)
    (rec / "lumen").mkdir(parents=True)
    for k, body in fresh.items():
        (rec / "lumen" / f"v_{k}.json").write_text(json.dumps(body))
    b.clean_stack(str(out), str(lout), tag, sub)
    assert b.install(str(rec), str(out), str(lout), tag, sub)
    assert set(R.shipped_entries(str(lout), "sm_89")) == set(got)
    assert R.check(ARCH, str(lout)) == []
    assert R.check("sm_86", str(lout)) == []
    assert set(R.shipped_entries(str(lout), "sm_86")) == set(fresh)
    # a second clean of sm_86 takes its own validations away again and nothing of sm_89
    b.clean_stack(str(out), str(lout), tag, sub)
    assert set(R.shipped_entries(str(lout))) == set(got)
