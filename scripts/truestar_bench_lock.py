"""The PC GPU lock, held only while a benchmark needs a quiet GPU.

The PC has one GPU and one lock for it (``gpulock.py -- <command>``, kept outside this repository):
every command that reports a time waits its turn in a fair queue and then for an idle GPU. A
benchmark that first verifies its program against float64 used to hold that lock for the whole
verification, most of it on the CPU, while GPU tests waited. This module lets a script say which
phases need the quiet GPU::

    import truestar_bench_lock as BL

    with BL.cpu_phase("compile and verify"):      # lock kept, open to test slots; nothing is timed
        cp = compile_program(...)
        cp(inputs)                                # the verified first call
    with BL.timed_region("step time", warm=step): # lock held, GPU idle, clocks warm
        ms = timed(step)

Rules the two contexts keep:

* ``timed_region`` never yields without the lock (where the machine has one) and an idle GPU check
  (everywhere): it takes the lock at benchmark priority when the process does not hold it, waits
  until the GPU is under 20% busy for 5 s, then runs ``warm`` for about half a second because the
  clocks drop while it waits. It works the same whether the script was started under gpulock.py or
  not, so a script that uses it cannot time anything unlocked.
* ``cpu_phase`` still launches GPU work (Triton's autotune, the verified first call), so the job
  KEEPS the lock for it, or takes it when the script was started without gpulock.py: no other
  benchmark can time anything meanwhile. The lock is only opened to shared test slots, and
  ``held()`` is False until the phase ends; then no new slot starts, the running ones finish and
  the GPU goes idle. Inside it, on a machine with the lock, the float64 references of Truestar's
  checks are sent to the CPU (TRUESTAR_VERIFY_DEVICE=cpu, unless the caller set that variable).
  Never time anything inside it; a duration reported anyway (``first_call_s``) is written next
  to ``phase()``, which says what the GPU was shared with.
* One process of a job at a time uses the GPU: each has its own sub token (wrapper token / pid)
  and takes the job's claim. A parent that starts a child which times something hands its claim
  over for that long with ``hand_over()`` (truestar_bench_det.run_child does).
* ``require()`` raises when the lock exists and this job does not hold it: a cheap guard for a
  timing function that may be called from more than one place.

On a machine without gpulock.py (the benchmark laptop, a cloud GPU) there is no lock to take; the
idle check still runs. The lock's location and this job's token come from the environment that
gpulock.py sets (GPULOCK_PY, GPULOCK_FILE, GPULOCK_QDIR, GPULOCK_TOKEN); every child process of a
locked command inherits them, so a benchmark that runs one process per config shares one turn.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import os
import subprocess
import sys
import time

def _default_gpulock() -> str:
    """The machine's gpulock.py when GPULOCK_PY is not set: TRUESTAR_GPULOCK_PY, else the path written
    in ~/.truestar/gpulock_path (one line), else none. No machine path is written in the repository."""
    v = os.environ.get("TRUESTAR_GPULOCK_PY", "").strip()
    if v:
        return v
    try:
        with open(os.path.expanduser("~/.truestar/gpulock_path"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


DEFAULT_GPULOCK = _default_gpulock()
WARM_S = 0.5
IDLE_PCT = 20
IDLE_S = 5

_mod_cache: list = []
_own_token: list = []
stats = {"released_s": 0.0, "waited_s": 0.0, "releases": 0, "regions": 0, "verify_on_cpu": False, "cpu_depth": 0}


def _log(s: str) -> None:
    print(f"[benchlock] {s}", flush=True)


def _lock():
    """gpulock.py as a module (GPULOCK_PY, else the machine default of _default_gpulock), or None on a machine without it."""
    if not _mod_cache:
        path = os.environ.get("GPULOCK_PY") or DEFAULT_GPULOCK
        mod = None
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("truestar_gpulock", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not all(hasattr(mod, n) for n in ("acquire", "release", "held", "wait_idle", "open_lock", "is_open",
                                              "claim", "try_claim", "unclaim", "holds_claim", "family_holds")):
                raise RuntimeError(f"{path} has no open_lock/claim: an old gpulock.py; timing refused")
        _mod_cache.append(mod)
    return _mod_cache[0]


def _token() -> str:
    """This process's own token: "<wrapper token>/<pid>" under gpulock.py (a sub token of the job, so
    a parent and a child never both hold), else "<pid>-self"."""
    t = os.environ.get("GPULOCK_TOKEN")
    tok = f"{t}/{os.getpid()}" if t else f"{os.getpid()}-self"
    if tok not in _own_token:
        _own_token.append(tok)
        if len(_own_token) == 1:
            atexit.register(_release_own)
    return tok


def _release_own() -> None:
    """At exit: the claim of a sub token, the lock of a "<pid>-self" token. The wrapper's lock stays."""
    m = _lock()
    if m is not None:
        for tok in _own_token:
            if "/" not in tok or tok.endswith(f"/{os.getpid()}"):
                m.release(tok, final=True)


def under_wrapper() -> bool:
    return bool(os.environ.get("GPULOCK_TOKEN"))


def available() -> bool:
    return _lock() is not None


def held() -> bool:
    m = _lock()
    if m is None:
        return False
    tok = _token()
    # the job's turn and no process of it claims the GPU yet: this one takes the claim
    return m.held(tok) or ("/" in tok and m.try_claim(tok) and m.held(tok))


def require(what: str = "a timed region") -> None:
    if available() and not held():
        raise RuntimeError(f"[benchlock] {what} without the GPU lock: wrap it in truestar_bench_lock.timed_region()")


def _gpu_busy() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001  no nvidia-smi: nothing to wait for
        return 0


def wait_idle() -> float:
    m = _lock()
    if m is not None:
        return m.wait_idle(log=_log)
    t0 = time.time()
    quiet = 0
    told = t0
    while quiet < IDLE_S:
        quiet = quiet + 1 if _gpu_busy() < IDLE_PCT else 0
        time.sleep(1)
        if time.time() - told > 60:
            told = time.time()
            _log(f"waiting for an idle GPU ({told - t0:.0f} s)")
    return time.time() - t0


def _sync() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def release(note: str = "", final: bool | None = None) -> bool:
    """Stop holding the GPU exclusively. Under the wrapper or inside a cpu_phase the job keeps the
    lock and opens it to test slots; otherwise (``final``) the lock is removed."""
    m = _lock()
    if m is None or not held():
        return False
    if final is None:
        final = not (under_wrapper() or stats["cpu_depth"] > 0)
    _sync()                      # nothing of ours still running on the GPU when the next job starts
    ok = m.release(_token(), final=True) if final else m.open_lock(_token())
    if ok:
        stats["releases"] += 1
        _log(f"{'released' if final else 'lock kept, open to test slots'} ({note})")
    return ok


def phase() -> str:
    """What a duration measured right now shares the GPU with; written next to such a number."""
    m = _lock()
    if m is None:
        return "no lock on this machine"
    if m.held(_token()):
        return "lock held, exclusive"
    if m.is_open(_token()):
        return "lock held, open to test slots"
    return "without the lock"


@contextlib.contextmanager
def hand_over(note: str = "a child process"):
    """Let a child of this process take the GPU while this process only waits for it."""
    m = _lock()
    tok = _token() if m is not None else ""
    claimed = m is not None and m.holds_claim(tok)
    own = m is not None and "/" not in tok and m.family_holds(tok)     # no wrapper: the lock itself
    was_open = (claimed or own) and m.is_open(tok)
    if claimed or own:
        _sync()
        m.release(tok, final=True)
    try:
        yield
    finally:
        if claimed or own:
            acquire(f"after {note}")
            if was_open:
                release(f"after {note}", final=False)


def acquire(note: str = "") -> float:
    """Hold the lock (benchmark priority) with an idle GPU. Returns the seconds waited."""
    m = _lock()
    t0 = time.time()
    if m is None:
        w = wait_idle()
    else:
        w = m.acquire(0, _token(), f"{note} [{' '.join(sys.argv)[:120]}]", idle=True, log=_log)
    stats["waited_s"] += w
    if w > IDLE_S + 3:
        _log(f"{'lock held' if m is not None else 'no gpulock on this machine'}, GPU idle after {time.time() - t0:.0f} s ({note})")
    return w


@contextlib.contextmanager
def cpu_phase(note: str = "cpu phase", verify_on_cpu: bool = True, gpu: bool = True):
    """A phase that times nothing: the job keeps (or takes) the lock, open to test slots. ``gpu=False``
    (nothing in it touches the GPU) takes no lock it does not have. See the module text."""
    m = _lock()
    opened = took = False
    if m is not None and not m.is_open(_token()):      # already open: a phase inside a phase
        had = m.family_holds(_token())
        if had or gpu:
            if not held():
                m.acquire(0, _token(), f"{note} [{' '.join(sys.argv)[:120]}]", idle=False, log=_log)
            opened = release(note, final=False)
            took = opened and not had
    prev = os.environ.get("TRUESTAR_VERIFY_DEVICE")
    # only where a lock exists: on a machine of its own the checks keep their default device
    force = verify_on_cpu and prev is None and available()
    if force:
        os.environ["TRUESTAR_VERIFY_DEVICE"] = "cpu"
        stats["verify_on_cpu"] = True
    t0 = time.time()
    stats["cpu_depth"] += 1
    try:
        yield
    finally:
        stats["cpu_depth"] -= 1
        if force:
            os.environ.pop("TRUESTAR_VERIFY_DEVICE", None)
        if opened:
            stats["released_s"] += time.time() - t0
            if took and stats["cpu_depth"] == 0 and not under_wrapper():
                _sync()
                m.release(_token(), final=True)        # taken for this phase only
            else:
                acquire(f"after {note}")


@contextlib.contextmanager
def timed_region(note: str = "timed", warm=None, gpu: bool = True):
    """Hold the lock and an idle, warm GPU for the body. ``warm``: a callable run for about half a
    second after the idle wait. ``gpu=False`` (a CPU benchmark) does nothing."""
    if not gpu:
        yield
        return
    mine = not held()
    acquire(note)
    stats["regions"] += 1
    if warm is not None:
        t_end = time.time() + WARM_S
        while time.time() < t_end:
            warm()
        _sync()
    require(note)
    try:
        yield
        require(f"{note} (the lock was lost during the region: its times are void)")
    finally:
        # taken here and nothing after it needs it: a process of its own, or a timed part (a
        # profile) inside a cpu_phase
        if mine and (not under_wrapper() or stats["cpu_depth"] > 0):
            _sync()
            release(f"end of {note}")


def summary() -> dict:
    """What the lock cost this process: for the benchmark's JSON."""
    return {"under_gpulock": under_wrapper(), "lock_on_machine": available(),
            "lock_released_s": 0.0, "lock_open_to_tests_s": round(stats["released_s"], 1), "lock_waited_s": round(stats["waited_s"], 1),
            "releases": stats["releases"], "timed_regions": stats["regions"],
            "verify_device": "cpu" if stats["verify_on_cpu"] else os.environ.get("TRUESTAR_VERIFY_DEVICE", "auto")}
