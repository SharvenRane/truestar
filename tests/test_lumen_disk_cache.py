"""Lumen's disk cache (2026-11-30): a passed validation and an assembled cubin are kept under
TRUESTAR_CACHE_DIR/lumen, keyed on the exact PTX text (and the validator source, the arch and the
pinned ptxas), so a new process does not validate and assemble every timed schedule again. Only
passes are stored, a changed validator or text misses, a corrupt cubin is rebuilt, and the switch
TRUESTAR_LUMEN_DISK_CACHE=0 turns it off. Every test runs on the CPU (ptxas runs on the host) except
the last, which needs CUDA."""

import pytest

from truestar.lumen import gemm, gemm_f32 as g32, gemm_validate
from truestar.lumen.errors import ValidationError

CFG = g32.SCONFIGS["mid"]
EPI = g32.Epilogue(bias=True, relu=True)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUESTAR_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRUESTAR_LUMEN_DISK_CACHE", raising=False)
    monkeypatch.setenv("TRUESTAR_AOT", "0")
    yield tmp_path


def _text(cfg=CFG):
    return g32.generate(cfg, "fma", "kn", EPI, "sm_120")


def _check(text, cfg=CFG):
    return gemm_validate.check32(text, cfg, "fma", "kn", EPI)


def test_a_passed_validation_is_read_back_for_the_same_text(monkeypatch):
    text, calls = _text(), []

    def run():
        calls.append(1)
        return _check(text)
    first = gemm.validated(text, "t", run)
    again = gemm.validated(text, "t", run)
    assert len(calls) == 1 and again["cached"] is True and "cached" not in first
    assert again["chain_nodes"] == first["chain_nodes"]


def test_another_text_another_tag_or_another_validator_validates_again(monkeypatch):
    text, calls = _text(), []

    def run():
        calls.append(1)
        return _check(text)
    gemm.validated(text, "t", run)
    gemm.validated(text + "\n// changed", "t", run)
    gemm.validated(text, "t2", run)
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", "another validator")
    gemm.validated(text, "t", run)
    assert len(calls) == 4


def test_a_failed_validation_is_never_stored(_cache):
    bad = _text()          # a bias and a relu the plain epilogue does not declare: the validator refuses
    for _ in range(2):
        with pytest.raises(ValidationError):
            gemm.validated(bad, "t", lambda: gemm_validate.check32(bad, CFG, "fma", "kn", g32.PLAIN))
    assert not list(_cache.glob("lumen/v_*.json"))


def test_the_switch_turns_the_cache_off(monkeypatch, _cache):
    monkeypatch.setenv("TRUESTAR_LUMEN_DISK_CACHE", "0")
    text, calls = _text(), []
    for _ in range(2):
        gemm.validated(text, "t", lambda: calls.append(1) or _check(text))
    assert len(calls) == 2 and not (_cache / "lumen").exists()


def test_a_cubin_is_read_back_and_a_corrupt_one_is_rebuilt(_cache):
    if gemm.ptxas() is None:
        pytest.skip("no pinned ptxas on this machine")
    text = _text()
    n0 = gemm.stats.get("assembles_cached", 0)
    image, info = gemm.assemble(text, "sm_120")
    image2, info2 = gemm.assemble(text, "sm_120")
    assert image2 == image and info2 == info and gemm.stats["assembles_cached"] == n0 + 1
    (cubin,) = (_cache / "lumen").glob("a_*.cubin")
    cubin.write_bytes(image[:-16] + b"\0" * 16)
    image3, _ = gemm.assemble(text, "sm_120")
    assert image3 == image and gemm.stats["assembles_cached"] == n0 + 1
    assert cubin.read_bytes() == image
    gemm.assemble(g32.generate(CFG, "fma", "kn", EPI, "sm_89"), "sm_89")
    assert gemm.stats["assembles_cached"] == n0 + 1      # another arch (and text) is another key


def test_an_autotune_winner_is_kept_only_for_the_current_candidates(monkeypatch, tmp_path):
    p = tmp_path / "w.json"
    g32._autotune_store(p, g32.AUTO[3])
    assert g32._autotune_load(p) == g32.AUTO[3]
    g32._autotune_store(p, g32.SgemmConfig(16, 16, 16, 2, 2, 2, body="v2"))
    assert g32._autotune_load(p) is None
    p.write_text("not json")
    assert g32._autotune_load(p) is None


@pytest.mark.parametrize("lst", ["AUTO", "AUTO_MID", "AUTO_SMALL"])
def test_a_winner_of_every_timed_list_is_read_back(tmp_path, lst):
    """autotune times AUTO_MID for 9 to 128 rows (auto_list); its winner was not read back, so every
    warm process timed those GEMMs again (the A1 mlp, M = 64, 2026-12-10)."""
    p = tmp_path / "w.json"
    for c in getattr(g32, lst):
        g32._autotune_store(p, c)
        assert g32._autotune_load(p) == c, c


_CHILD = r"""
import hashlib, json, sys, torch
from truestar.lumen import gemm, gemm_f32 as g32
g = torch.Generator().manual_seed(3)
a = torch.randn(256, 512, generator=g).cuda()
b = torch.randn(512, 384, generator=g).cuda()
bias = torch.randn(384, generator=g).cuda()
c = g32.matmul(a, b, bias=bias, relu=True)
torch.cuda.synchronize()
print(json.dumps({"sha": hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest(),
                  "autotunes": g32.stats.get("autotunes", 0), "autotunes_cached": g32.stats.get("autotunes_cached", 0),
                  "validations_cached": gemm.stats.get("validations_cached", 0),
                  "assembles_cached": gemm.stats.get("assembles_cached", 0)}))
"""


def test_a_new_process_reuses_the_builds_and_the_winner_with_the_same_bits(tmp_path):
    import json
    import os
    import subprocess
    import sys
    import torch
    if not torch.cuda.is_available() or gemm.ptxas() is None:
        pytest.skip("needs CUDA and the pinned ptxas")
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    script = tmp_path / "child.py"
    script.write_text(_CHILD)
    env = dict(os.environ, PYTHONPATH=src, TRUESTAR_CACHE_DIR=str(tmp_path / "cache"),
               TRUESTAR_AOT="0")     # the disk cache, not the shipped entries (test_aotlib.py)
    env.pop("TRUESTAR_LUMEN_DISK_CACHE", None)
    runs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    cold, warm = runs
    assert cold["autotunes"] == 1 and cold["autotunes_cached"] == 0
    assert warm["autotunes"] == 0 and warm["autotunes_cached"] == 1
    assert warm["assembles_cached"] >= 1 and warm["validations_cached"] >= 1
    assert warm["sha"] == cold["sha"]


def test_a_pass_never_stands_for_a_changed_generator_constant(monkeypatch):
    """the validation reads gemm_f32.smem_bytes; with it halved the direct check refuses
    (cp.async past the dynamic shared memory). A pass stored with the real value must not stand for
    it: the tag carries the concrete smem bytes and kstep, the key the sha of every source read."""
    g32._cache.clear()
    g32.compile_gemm32(CFG, "fma", "kn", EPI, arch="sm_120", load=False)       # stores the pass
    real = g32.smem_bytes
    monkeypatch.setattr(g32, "smem_bytes", lambda cfg, b=None, a=None: real(cfg, b, a) // 2)
    g32._cache.clear()
    with pytest.raises(ValidationError):
        g32.compile_gemm32(CFG, "fma", "kn", EPI, arch="sm_120", load=False)


def test_the_proof_key_follows_every_source_not_the_versions(monkeypatch, tmp_path):
    """0.4: the Truestar and NumPy versions decide no verdict (gemm._validator_id says why), so
    they are not in the key; a version bump keeps every stored and shipped pass."""
    import numpy
    import truestar
    base = gemm._validator_id()
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    monkeypatch.setattr(numpy, "__version__", "0.0.0-other")
    monkeypatch.setattr(truestar, "__version__", "99.0.0")
    assert gemm._validator_id() == base
    monkeypatch.undo()
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    assert gemm._validator_id() == base
    assert set(gemm._PROOF_SOURCES) >= {"gemm_validate.py", "gemm_f32.py", "gemm.py", "mma.py", "errors.py"}
    # an edited source: the same check on a copy of the package with one byte changed in gemm_f32.py
    import os
    import shutil
    here = os.path.dirname(gemm.__file__)
    for name in gemm._PROOF_SOURCES:
        shutil.copy(os.path.join(here, name), tmp_path / name)
    (tmp_path / "gemm_f32.py").write_bytes((tmp_path / "gemm_f32.py").read_bytes() + b"# edited")
    monkeypatch.setattr(gemm, "_VALIDATOR_ID", None)
    monkeypatch.setattr(gemm.os.path, "abspath", lambda p, _real=os.path.abspath: str(tmp_path / "gemm.py")
                        if os.path.basename(p) == "gemm.py" else _real(p))
    assert gemm._validator_id() != base
