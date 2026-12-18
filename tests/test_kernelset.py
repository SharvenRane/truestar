"""Kernel set ID and the one gate for bit affecting settings (roadmap 04-18, truestar.kernelset): an ID that
moves with the bit deciding code and never with comments, docstrings or reporting modules; the gate
that names the set switches the table marks as changing the bits, and refuses them (or an unknown
name) in strict mode; the run manifest records the kernel set and a certificate check names a change.

Fail before (e7d67f20): truestar.kernelset does not exist, `truestar switches` has no --id."""

import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_source_digest_ignores_comments_docstrings_and_layout():
    from truestar.kernelset import source_digest
    a = 'def f(x):\n    return x * 2\n'
    assert source_digest(a) == source_digest('"""mod."""\n# note\ndef f(x):  # c\n    """Doc."""\n    return (x * 2)\n')
    assert source_digest(a) != source_digest('def f(x):\n    return x * 3\n')
    assert source_digest(a) != source_digest('def f(y):\n    return y * 2\n')
    assert source_digest('def f():\n    """only a doc"""\n') == source_digest('def f():\n    pass\n')


def _fake_package(tmp_path):
    root = tmp_path / "truestar"
    (root / "kernel" / "aotlib").mkdir(parents=True)
    (root / "attest").mkdir()
    (root / "kernel" / "gemm.py").write_text('"""GEMM."""\nBLOCK = 64\n', encoding="utf-8")
    (root / "kernel" / "aotlib" / "k.json").write_text('{"cubin": "00"}', encoding="utf-8")
    (root / "cli.py").write_text("def main():\n    return 0\n", encoding="utf-8")
    (root / "attest" / "sign.py").write_text("KEY = 1\n", encoding="utf-8")
    return root


def test_id_moves_with_bit_code_only(tmp_path):
    from truestar.kernelset import kernelset_id, parts
    root = _fake_package(tmp_path)
    base = kernelset_id(str(root))
    assert sorted(parts(str(root))) == ["kernel/aotlib/k.json", "kernel/gemm.py"]
    (root / "cli.py").write_text("def main():\n    return 1\n", encoding="utf-8")            # not bit code
    (root / "attest" / "sign.py").write_text("KEY = 2\n", encoding="utf-8")
    (root / "kernel" / "gemm.py").write_text('"""GEMM, documented."""\n# tile\nBLOCK = 64\n', encoding="utf-8")
    assert kernelset_id(str(root)) == base
    (root / "kernel" / "gemm.py").write_text('BLOCK = 128\n', encoding="utf-8")
    moved = kernelset_id(str(root))
    assert moved != base
    (root / "kernel" / "gemm.py").write_text('BLOCK = 64\n', encoding="utf-8")
    (root / "kernel" / "aotlib" / "k.json").write_text('{"cubin": "01"}', encoding="utf-8")     # a prebuilt kernel
    assert kernelset_id(str(root)) not in (base, moved)
    (root / "kernel" / "aotlib" / "k.json").write_text('{"cubin": "00"}', encoding="utf-8")
    (root / "newmod.py").write_text("X = 1\n", encoding="utf-8")                              # unclassified: bit code
    assert kernelset_id(str(root)) != base


class _FrozenStat:
    """os for kernelset with stat frozen at given mtime and ctime: a filesystem whose timestamps do
    not move between two writes (E2B's ext4 kept st_mtime_ns over 194 of 200 same size rewrites)."""

    def __init__(self, at_ns):
        self.at_ns = at_ns

    def __getattr__(self, name):
        return getattr(os, name)

    def stat(self, path, *a, **k):
        import types
        s = os.stat(path, *a, **k)
        return types.SimpleNamespace(st_size=s.st_size, st_mtime_ns=self.at_ns, st_ctime_ns=self.at_ns,
                                     st_ino=s.st_ino, st_dev=s.st_dev, st_mode=s.st_mode)


def test_a_rewrite_that_keeps_the_stat_still_moves_the_id(tmp_path, monkeypatch):
    """Fail before (12-16, E2B): the digest cache was keyed on (size, mtime), so a same size rewrite
    inside one timestamp tick served the old digest and the ID did not move
    (test_id_moves_with_bit_code_only failed on E2B alone). A file changed within SETTLE_NS of its read
    is now hashed again on every call."""
    import time
    from truestar import kernelset
    monkeypatch.setattr(kernelset, "os", _FrozenStat(time.time_ns()))
    root = _fake_package(tmp_path)
    base = kernelset.kernelset_id(str(root))
    (root / "kernel" / "gemm.py").write_text('"""GEMM."""\nBLOCK = 32\n', encoding="utf-8")     # same size
    assert kernelset.kernelset_id(str(root)) != base
    (root / "kernel" / "aotlib" / "k.json").write_text('{"cubin": "01"}', encoding="utf-8")
    moved = kernelset.kernelset_id(str(root))
    (root / "kernel" / "aotlib" / "k.json").write_text('{"cubin": "00"}', encoding="utf-8")
    assert kernelset.kernelset_id(str(root)) not in (base, moved)


def test_a_settled_stat_is_not_read_again(tmp_path, monkeypatch):
    """The speedup stays: a file last changed long before it was read is hashed once per stat."""
    import builtins
    import time
    from truestar import kernelset
    monkeypatch.setattr(kernelset, "os", _FrozenStat(time.time_ns() - 3600 * 10 ** 9))
    root = _fake_package(tmp_path)
    first = kernelset.kernelset_id(str(root))
    opened = []
    monkeypatch.setattr(kernelset, "open", lambda p, *a, **k: opened.append(p) or builtins.open(p, *a, **k),
                        raising=False)
    assert kernelset.kernelset_id(str(root)) == first and not opened


def test_a_same_size_rewrite_on_this_filesystem_moves_the_id(tmp_path):
    """The same without any stand in: write, rewrite at once with the same size, as fast as possible."""
    from truestar.kernelset import kernelset_id
    root = _fake_package(tmp_path)
    for k in range(20):
        a = kernelset_id(str(root))
        (root / "kernel" / "gemm.py").write_text(f'"""GEMM."""\nBLOCK = {10 + k}\n', encoding="utf-8")
        assert kernelset_id(str(root)) != a, k


def test_id_is_the_same_for_crlf_and_lf_data_files(tmp_path):
    """A Windows checkout (git autocrlf) writes text data files with CRLF; the wheel has LF. Both are one
    kernel set. A binary file (a NUL byte) is hashed as it is. Fail before: windows CI, the CLI run from the
    CRLF checkout printed another ID than the installed LF wheel (test_switches_id_command)."""
    from truestar.kernelset import kernelset_id
    lf = _fake_package(tmp_path / "lf")
    crlf = _fake_package(tmp_path / "crlf")
    (lf / "kernel" / "aotlib" / "t.json").write_bytes(b'{\n  "a": 1\n}\n')
    (crlf / "kernel" / "aotlib" / "t.json").write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
    assert kernelset_id(str(lf)) == kernelset_id(str(crlf))
    (lf / "kernel" / "aotlib" / "b.bin").write_bytes(b"\0\x01\n")
    (crlf / "kernel" / "aotlib" / "b.bin").write_bytes(b"\0\x01\r\n")
    assert kernelset_id(str(lf)) != kernelset_id(str(crlf))


def test_not_bits_lists_real_paths_and_the_package_id_is_stable():
    from truestar import kernelset as K
    pkg = K.package_root()
    for p in K.NOT_BITS:
        assert os.path.exists(os.path.join(pkg, p.rstrip("/"))), p
    for rel in ("kernel/verify.py", "compiler/lower.py", "lumen/__init__.py", "nn/__init__.py"):
        assert K.is_bit_path(rel), rel
    for rel in ("cli.py", "codes.py", "attest/trust.py", "kernelset.py", "switches.py"):
        assert not K.is_bit_path(rel), rel
    d = K.parts()
    assert "kernel/verify.py" in d and "cli.py" not in d and any(k.startswith("kernel/aotlib/") for k in d)
    assert K.kernelset_id() == K.kernelset_id(digests=d) and len(K.kernelset_id()) == 64


def test_gate_names_bit_settings_and_refuses_them_in_strict_mode():
    from truestar.kernelset import KernelSetError, bit_settings, effective_id, gate
    clean = {"PATH": "/bin"}
    assert bit_settings(clean) == {"settings": {}, "unknown": []}
    env = {"TRUESTAR_TUNE": "off", "TRUESTAR_ROW_FUSION": "0", "TRUESTAR_VERIFY": "all",
           "TRUESTAR_KERNEL_CACHE_DIR_TYPO": "x"}
    st = bit_settings(env)
    # ROW_FUSION=0 is its default; VERIFY changes the checks, not the outputs
    assert st == {"settings": {"TRUESTAR_TUNE": "off"}, "unknown": ["TRUESTAR_KERNEL_CACHE_DIR_TYPO"]}
    assert gate(env) == st
    with pytest.raises(KernelSetError) as e:
        gate(env, strict=True)
    assert e.value.code == "TS2402"
    with pytest.raises(KernelSetError) as e:
        gate({"TRUESTAR_TUNE": "off"}, strict=True)
    assert e.value.code == "TS2401" and "TRUESTAR_TUNE=off" in str(e.value)
    assert gate({"TRUESTAR_VERIFY": "all"}, strict=True)["settings"] == {}
    kid = "ab" * 32
    assert effective_id(kid, bit_settings(clean)) == effective_id(kid, bit_settings({"TRUESTAR_VERIFY": "0"}))
    assert effective_id(kid, bit_settings(clean)) != effective_id(kid, bit_settings({"TRUESTAR_TUNE": "off"}))


def test_record_and_check():
    from truestar import kernelset as K
    rec = K.record({})
    assert rec["schema"] == K.SCHEMA and rec["settings"] == {} and len(rec["effective_id"]) == 64
    assert K.check(rec, environ={})["settings_differ"] is False
    assert K.check(rec, environ={"TRUESTAR_TUNE": "off"})["settings_differ"] is True
    with pytest.raises(K.KernelSetError) as e:
        K.check(dict(rec, id="0" * 64), environ={})
    assert e.value.code == "TS2400"
    with pytest.raises(K.KernelSetError):
        K.check({}, environ={})


def test_manifest_records_the_kernel_set_and_a_certificate_names_a_change():
    torch = pytest.importorskip("torch")
    from truestar import kernelset, manifest
    m = manifest.run_manifest()
    assert m["kernelset"]["id"] == kernelset.kernelset_id()
    cert = manifest.certify(lambda: torch.arange(4.0) * 2, runs=2)
    v = manifest.verify_certificate(cert, lambda: torch.arange(4.0) * 2)
    assert v["same_bits"] and v["kernelset_change"] == {}
    cert["manifest"]["kernelset"]["id"] = "0" * 64
    v = manifest.verify_certificate(cert, lambda: torch.arange(4.0) * 2)
    assert v["kernelset_change"]["id"] == ["0" * 64, kernelset.kernelset_id()]
    del cert["manifest"]["kernelset"]                         # a certificate from before the ID
    assert manifest.verify_certificate(cert, lambda: torch.arange(4.0) * 2)["kernelset_change"] == {}


def _cli(args, extra_env):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRUESTAR_")}
    env.update(extra_env)
    env["PYTHONPATH"] = os.path.join(ROOT, "src")
    return subprocess.run([sys.executable, "-m", "truestar", *args], capture_output=True, text=True, env=env,
                          cwd=ROOT, timeout=300)


def test_switches_id_command():
    from truestar import kernelset
    r = _cli(["switches", "--id"], {})
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["kernelset"]["id"] == kernelset.kernelset_id() and doc["kernelset"]["settings"] == {}
    r = _cli(["switches", "--id", "--strict"], {"TRUESTAR_TUNE": "off"})
    assert r.returncode == 1
    doc = json.loads(r.stdout)
    assert doc["kernelset"]["refused"]["code"] == "TS2401"
    assert doc["kernelset"]["settings"] == {"TRUESTAR_TUNE": "off"}
    assert _cli(["switches", "--id", "--strict"], {"TRUESTAR_VERIFY": "all"}).returncode == 0
