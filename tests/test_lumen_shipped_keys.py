"""The shipped Lumen validations (lumen/shipped/v_*.json) are keyed on what decides their verdict.

Up to 0.4 the key held the Truestar and NumPy versions, so every version bump left the whole shipped
library unreachable and a pip install validated every schedule again in its first call. The key is
now the PTX text, the check's tag and the proof sources (gemm._validator_id). These tests run on the
CPU: scripts/rekey_lumen_validations.py generates the PTX of every float32 GEMM build for sm_89 (the
arch the library is built for) and finds each shipped key among them by its sha256.
"""

import importlib.util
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
    shipped = set(R.shipped_entries())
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
    shipped = R.shipped_entries()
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
