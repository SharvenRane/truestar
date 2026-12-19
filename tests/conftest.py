"""Settings every test gets the same way, whichever test modules a run collects, and the host memory gate.

The kernel cache. 66 test modules set TRUESTAR_CACHE_DIR at import (``os.environ.setdefault`` to a new
temporary folder). The first module a process imported chose the folder for the whole process: under
xdist every worker imports every module, so each worker compiled every kernel again into an empty
folder of its own, and the child processes of tests/test_examples.py and tests/test_cookbook.py
inherited whatever the worker had; a run of a module that sets nothing used ~/.cache/truestar/kernels.
What a test found in the cache depended on what else was collected. Here the controller sets it once,
before collection (xdist workers inherit it): one new folder per session, shared by its workers and
removed at the end. A TRUESTAR_CACHE_DIR set by the caller is kept.

The host memory gate. A test marked ``host_memory(gb)`` needs about that much host memory at its peak
(measured: docs/FLAKY_TESTS.md). Before it starts, it waits until the host can hold it next to the
marked tests already running on the same host, in any pytest process (every xdist worker and every
suite at once on a shared box): until MemAvailable minus what those tests hold is at least its
need plus MARGIN_MB, or until no other marked test runs. The wait is outside the test's own timeout
(pytest-timeout starts its timer after this hook). On the shared CPU test box four suites of 14
workers each ran up to that many of these tests at once on 123 GB without swap: the kernel's OOM
killer ended 133 processes in two days ("worker crashed", a rank ended by signal 9) and the float64
derivation refused with TS1650 in the same runs. Linux only (MemAvailable, flock); elsewhere, and with
TRUESTAR_TEST_MEMORY_GATE=0, marked tests start at once. A hold counts while its process runs; the hold of
a process that ended, or of a zombie (an OOM killed xdist worker the controller never reaps), is dropped.

Compile workers. Under xdist the controller sets TRUESTAR_CPU_COMPILE_WORKERS=2 unless the caller set
it: each worker would otherwise keep min(8, CPUs - 1) compile processes (kernel/cpu_procs.py) for the
whole session, about 30 GB for 14 workers on the CPU test box (208 such processes held 62 GB for two suites).
"""

import contextlib
import os
import shutil
import sys
import tempfile
import time
import uuid

import pytest

MARGIN_MB = 2048            # free memory kept past a test's need (TS1650 keeps a 1 GB reserve of its own)
POLL_S = 0.5
MAX_WAIT_S = 3600.0         # past this a marked test starts anyway (it then fails or passes on its own)
_CREATED = []


def gate_dir():
    """The folder of the gate's lock and holds, one per user and host."""
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return os.path.join(tempfile.gettempdir(), f"truestar-test-memory-{uid}")


def available_mb():
    """MemAvailable of /proc/meminfo in MB, None where there is none."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def _alive(pid):
    """Whether process ``pid`` still runs. A zombie does not: an xdist worker the OOM killer ended
    stays a zombie until the controller exits (it never reaps it), and its hold must not count."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state not in ("Z", "X")


def _held(d):
    """MB held by the live holds in ``d``; the holds of processes that ended are removed."""
    total = 0
    for name in os.listdir(d):
        if not name.endswith(".mb"):
            continue
        path = os.path.join(d, name)
        try:
            pid = int(name.split("-", 1)[0])
            if not _alive(pid):
                os.remove(path)
                continue
            with open(path) as f:
                total += int(f.read().strip() or 0)
        except (OSError, ValueError):
            continue
    return total


@contextlib.contextmanager
def hold(mb, d=None):
    """Wait until the host can hold ``mb`` more next to the other holds (the module docstring), then
    hold it until the block ends."""
    import fcntl

    d = d or gate_dir()
    os.makedirs(d, exist_ok=True)
    mine = os.path.join(d, f"{os.getpid()}-{uuid.uuid4().hex}.mb")
    t0 = time.monotonic()
    with open(os.path.join(d, "lock"), "a+") as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                held, avail = _held(d), available_mb()
                if held == 0 or avail is None or avail - held >= mb + MARGIN_MB \
                        or time.monotonic() - t0 > MAX_WAIT_S:
                    with open(mine + ".tmp", "w") as f:
                        f.write(str(int(mb)))
                    os.replace(mine + ".tmp", mine)
                    break
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(POLL_S)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            os.remove(mine)


def _gate_on():
    return sys.platform.startswith("linux") and os.environ.get("TRUESTAR_TEST_MEMORY_GATE", "1") != "0"


def pytest_configure(config):
    config.addinivalue_line("markers", "host_memory(gb): the test's measured peak host memory in GB; it waits "
                            "until the host can hold it next to the other such tests (tests/conftest.py)")
    # 05-35: the CUDA driver never JIT compiles PTX in tests, so no test passes on machine code a
    # driver version chose; a path that hands PTX text to the driver fails here instead of running.
    # Set before any test module initializes CUDA (the driver reads it once); a caller's value is kept.
    os.environ.setdefault("CUDA_DISABLE_PTX_JIT", "1")
    if "TRUESTAR_CACHE_DIR" not in os.environ and not hasattr(config, "workerinput"):
        os.environ["TRUESTAR_CACHE_DIR"] = tempfile.mkdtemp(prefix="truestar_kcache_session_")
        _CREATED.append(os.environ["TRUESTAR_CACHE_DIR"])
    if "TRUESTAR_CPU_COMPILE_WORKERS" not in os.environ and not hasattr(config, "workerinput") \
            and getattr(config.option, "numprocesses", None):
        # each xdist worker would start min(8, CPUs - 1) compile worker processes that stay for the
        # session (kernel/cpu_procs.py): 14 workers held 112 of them, about 30 GB, on the CPU test box
        os.environ["TRUESTAR_CPU_COMPILE_WORKERS"] = "2"


def pytest_unconfigure(config):
    for d in _CREATED:
        shutil.rmtree(d, ignore_errors=True)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    m = item.get_closest_marker("host_memory")
    if m is None or not _gate_on():
        yield
        return
    with hold(int(float(m.args[0]) * 1024)):
        yield
