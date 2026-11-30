"""Several ranks of one job compile the same kernel at the same moment. On Windows the rename into the
kernel cache is refused (WinError 5) while another rank holds the target; before `_publish` that
killed 2 of 4 ranks of a compiled 4 rank step (PermissionError out of kernel/compiler.py `_build`).
"""

import os

import pytest


def test_a_refused_rename_keeps_the_copy_another_rank_wrote(tmp_path, monkeypatch):
    from truestar.kernel import compiler as kc

    path, tmp = tmp_path / "k_abc.py", tmp_path / "k_abc.1.tmp"
    path.write_text("SRC", encoding="utf-8")      # the other rank's copy, same source
    tmp.write_text("SRC", encoding="utf-8")
    calls = []

    def refused(a, b):
        calls.append((str(a), str(b)))
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(os, "replace", refused)
    kc._publish(tmp, path, "SRC")
    assert len(calls) == 1 and path.read_text(encoding="utf-8") == "SRC" and not tmp.exists()


def test_a_rename_refused_for_good_still_raises(tmp_path, monkeypatch):
    import time

    from truestar.kernel import compiler as kc

    path, tmp = tmp_path / "k_abc.py", tmp_path / "k_abc.1.tmp"
    path.write_text("OTHER", encoding="utf-8")    # not this source: keeping it would load a wrong kernel
    tmp.write_text("SRC", encoding="utf-8")
    monkeypatch.setattr(time, "sleep", lambda s: None)

    def refused(a, b):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(os, "replace", refused)
    with pytest.raises(PermissionError):
        kc._publish(tmp, path, "SRC")
    assert path.read_text(encoding="utf-8") == "OTHER"


def test_a_rename_that_succeeds_on_a_retry_publishes(tmp_path, monkeypatch):
    import time

    from truestar.kernel import compiler as kc

    path, tmp = tmp_path / "k_abc.py", tmp_path / "k_abc.1.tmp"
    tmp.write_text("SRC", encoding="utf-8")
    real, n = os.replace, [0]
    monkeypatch.setattr(time, "sleep", lambda s: None)

    def flaky(a, b):
        n[0] += 1
        if n[0] < 3:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    kc._publish(tmp, path, "SRC")
    assert n[0] == 3 and path.read_text(encoding="utf-8") == "SRC"
