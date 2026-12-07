"""The host memory gate of tests/conftest.py: a test marked host_memory(gb) starts only when the host
can hold it next to the marked tests already running, in any process on the host. On the shared CPU
test box many such tests at once ran the host out of memory (OOM killed workers, ranks ended by signal
9, TS1650 refusals; docs/FLAKY_TESTS.md). A fake MemAvailable makes it deterministic."""

import os
import sys
import threading
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import conftest as G  # noqa: E402

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the gate needs flock (Linux)")


def _start(d, mb, admitted, release):
    def body():
        with G.hold(mb, d):
            admitted.set()
            release.wait(30)
    t = threading.Thread(target=body, daemon=True)
    t.start()
    return t


def test_a_second_large_test_waits_until_the_first_ends(monkeypatch, tmp_path):
    """8 GB available, 2 GB margin: a 4 GB test starts; a second 4 GB test would leave the host 2 GB
    short of need plus margin next to the first, so it waits, and starts as soon as the first ends."""
    monkeypatch.setattr(G, "available_mb", lambda: 8192)
    monkeypatch.setattr(G, "POLL_S", 0.05)
    a, ra, b, rb = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    ta = _start(str(tmp_path), 4096, a, ra)
    assert a.wait(5)
    tb = _start(str(tmp_path), 4096, b, rb)
    assert not b.wait(1.0)              # fail before (no gate): both ran at once
    ra.set()
    ta.join(5)
    assert b.wait(5)
    rb.set()
    tb.join(5)
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".mb")]     # every hold was let go


def test_tests_that_fit_run_together_and_one_alone_always_starts(monkeypatch, tmp_path):
    """With room for both (12 GB available) two 4 GB tests run at once; a test alone starts even
    when the host is short (the gate never stops the only marked test)."""
    monkeypatch.setattr(G, "available_mb", lambda: 12288)
    a, ra, b, rb = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    ta, tb = _start(str(tmp_path), 4096, a, ra), _start(str(tmp_path), 4096, b, rb)
    assert a.wait(5) and b.wait(5)
    ra.set(), rb.set()
    ta.join(5), tb.join(5)
    monkeypatch.setattr(G, "available_mb", lambda: 512)
    t0 = time.monotonic()
    with G.hold(8192, str(tmp_path)):
        pass
    assert time.monotonic() - t0 < 1.0


def test_the_hold_of_a_process_that_ended_is_dropped(monkeypatch, tmp_path):
    """A worker killed while it held memory (the OOM killer, a timeout) leaves its hold file behind;
    a process that no longer runs holds nothing, so the next test does not wait for it."""
    monkeypatch.setattr(G, "available_mb", lambda: 4096)
    import subprocess

    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    stale = tmp_path / f"{p.pid}-gone.mb"
    stale.write_text("100000")
    t0 = time.monotonic()
    with G.hold(1024, str(tmp_path)):
        pass
    assert time.monotonic() - t0 < 1.0 and not stale.exists()


def test_the_hold_of_a_zombie_is_dropped(monkeypatch, tmp_path):
    """An xdist worker the OOM killer ended stays a zombie until the controller exits, and signal 0
    still reaches a zombie: its hold must not count, or every marked test after it waits the full
    MAX_WAIT_S (a full suite on the CPU test box sat at 99% for an hour)."""
    monkeypatch.setattr(G, "available_mb", lambda: 4096)
    import subprocess

    p = subprocess.Popen([sys.executable, "-c", "pass"])
    deadline = time.monotonic() + 10      # not waited for: it stays a zombie of this process
    while time.monotonic() < deadline:
        with open(f"/proc/{p.pid}/stat") as f:
            if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                break
        time.sleep(0.05)
    try:
        stale = tmp_path / f"{p.pid}-zombie.mb"
        stale.write_text("100000")
        t0 = time.monotonic()
        with G.hold(1024, str(tmp_path)):
            pass
        assert time.monotonic() - t0 < 1.0 and not stale.exists()
    finally:
        p.wait()
