"""A compile cache record never outlives an edit of the code that computed it.

The program record key (compile_cache.verify_key) holds environment()["sources"], a sha256 over every
Truestar source under compiler/, kernel/ and ir/ (compile_cache.source_digest). Kernels that are not
kernel cache entries, such as the native convolution gradients that runtime.ConvGradStep runs through
compiler/conv_bwd.py at run time, reach a record only through that digest. So a change of their bits
(a new wgrad chunk rule, 2026-11-29) must change the digest, and with it the key: the
record written before the change then misses, and the program is verified again.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from truestar import compile_cache as CC


@pytest.fixture
def fresh_digest(monkeypatch):
    monkeypatch.setattr(CC, "_src_digest", None)
    yield
    CC._src_digest = None


def _digest_with(path: Path, extra: bytes, monkeypatch) -> str:
    real = Path.read_bytes

    def read(self):
        data = real(self)
        return data + extra if self.resolve() == path.resolve() else data

    monkeypatch.setattr(Path, "read_bytes", read)
    CC._src_digest = None
    try:
        return CC.source_digest()
    finally:
        monkeypatch.setattr(Path, "read_bytes", real)
        CC._src_digest = None


@pytest.mark.parametrize("rel", ["compiler/conv_bwd.py", "compiler/runtime.py", "kernel/compiler.py",
                                 "ir/reference.py", "compile_cache.py"])
def test_an_edit_of_a_source_the_record_depends_on_changes_the_key(rel, fresh_digest, monkeypatch):
    base = Path(CC.__file__).parent
    path = base / rel
    assert path.is_file(), rel
    before = CC.source_digest()
    after = _digest_with(path, b"\n# WG_FIXED_CHUNK changed\n", monkeypatch)
    assert after != before, f"an edit of {rel} leaves the program record key unchanged"


def test_the_record_key_carries_the_source_digest(fresh_digest):
    env = CC.environment("cpu")
    assert env["sources"] == CC.source_digest()


def test_a_file_outside_the_hashed_packages_does_not_change_the_key(fresh_digest, monkeypatch):
    """The digest is not a hash of everything: docs and scripts do not invalidate records."""
    base = Path(CC.__file__).parent
    outside = next(p for p in sorted(base.glob("*.py")) if p.name not in ("compile_cache.py", "__init__.py"))
    before = CC.source_digest()
    assert _digest_with(outside, b"\n# unrelated\n", monkeypatch) == before


def test_the_digest_is_the_one_the_pathlib_walk_gave(fresh_digest):
    """source_digest walks the packages with os.scandir (a warm process start pays the walk): same
    files, same order, same bytes as the sorted pathlib rglob it replaced, so no record key moves."""
    import hashlib
    base = Path(CC.__file__).parent
    h = hashlib.sha256()
    for pkg in ("compiler", "kernel", "ir"):
        for p in sorted((base / pkg).rglob("*.py")):
            h.update(p.relative_to(base).as_posix().encode() + b"\0")
            h.update(p.read_bytes())
    h.update((base / "compile_cache.py").read_bytes())
    assert CC.source_digest() == h.hexdigest()
    for pkg in ("compiler", "kernel", "ir"):
        assert CC._py_sources(str(base / pkg)) == [str(p) for p in sorted((base / pkg).rglob("*.py"))]
