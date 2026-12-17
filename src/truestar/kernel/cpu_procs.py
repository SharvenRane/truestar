"""Compile numba code of the CPU backend in worker processes, ahead of the calls that need it.

numba compiles on the calling thread and holds a global lock while it does, so a program's first
call compiled its kernels one after the other: the shared contraction kernels (kernel/cpu_shared.py,
tens of seconds each on a fresh install) and then every generated kernel (about 0.5 to 2.5 s each).
Here worker processes do those compiles at the same time, before the first call reaches them, and
write each result to numba's disk cache; the calling process then loads it from there, as any
later process would. A compiled function is the same whichever process compiles it (the same
source, types and compiler), so results do not change; a job that fails or did not finish in time
changes nothing either: the calling process compiles that code itself, as before.

Workers are plain ``python -m truestar.kernel.cpu_procs`` children talking over their pipes (no
multiprocessing: its spawn start would run the user's script again in every child). They exit when
the parent's pipe closes. ``TRUESTAR_CPU_COMPILE_WORKERS`` sets their number (0 or 1: compile in
the calling process only, the behaviour before this module).

Workers live while there is work: once every job is done and none arrives for
``TRUESTAR_CPU_COMPILE_IDLE`` seconds (default 30; 0 keeps them for the process lifetime), a timer
closes their pipes and they exit, giving back their memory (about 300 MB each). The next compile
starts a new set. Any new job cancels the timer, so a compile burst keeps the same workers. A forked
child drops the parent's workers (it closes its copies of their pipe ends) and starts its own on demand.

Workers run at the lowest CPU priority (``NICE``, POSIX only): they inherit the program's CPU
affinity, so at its own priority a compile still running (a warm_start kernel this program never
calls, say) took cores from the program's threads in the calls after its first one. At nice 19 a
worker runs on a core the program leaves idle, as it is while the program waits for that job.

A worker compiling a generated kernel gives the shared kernels' symbols a placeholder address
(cpu_shared.stub_symbols): it never runs the kernel, and numba's cache keeps the object code
before linking, so the calling process links the real shared kernels when it loads it.
"""

from __future__ import annotations

import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
from concurrent.futures import Future
from typing import Dict, Optional

_lock = threading.RLock()
_pool: Optional["_Pool"] = None
_shared_jobs: Dict[str, Future] = {}     # cpu_shared name -> its compile job
_kernel_jobs: Dict[tuple, Future] = {}   # (module path, signature text) -> its compile job
jobs_sent = [0]                          # jobs handed to workers (tests read it)
_orphans: list = []                      # a forked child's copy of the parent's pool, never used
pools_started = [0]                      # worker sets started (tests read it)
IDLE_S = 30.0                            # default seconds without a job before the workers exit
NICE = 19                                # CPU priority of a worker (_lower_priority): the lowest


def workers() -> int:
    """Worker processes to use: TRUESTAR_CPU_COMPILE_WORKERS, else one fewer than the CPUs, at most 8."""
    v = os.environ.get("TRUESTAR_CPU_COMPILE_WORKERS", "").strip()
    if v:
        try:
            return max(0, int(v))
        except ValueError:
            return 0
    return max(0, min(8, (os.cpu_count() or 1) - 1))


def idle_seconds() -> float:
    """Seconds without a job before the workers exit: TRUESTAR_CPU_COMPILE_IDLE, else IDLE_S; 0 never."""
    v = os.environ.get("TRUESTAR_CPU_COMPILE_IDLE", "").strip()
    if v:
        try:
            return max(0.0, float(v))
        except ValueError:
            pass
    return IDLE_S


def enabled() -> bool:
    """Whether compile workers are used: at least 2 of them (workers())."""
    return workers() >= 2


# ----------------------------------------------------------------------------- framing
def _send(fh, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    fh.write(struct.pack("<Q", len(data)) + data)
    fh.flush()


def _recv(fh):
    head = fh.read(8)
    if len(head) < 8:
        raise EOFError
    (n,) = struct.unpack("<Q", head)
    data = fh.read(n)
    if len(data) < n:
        raise EOFError
    return pickle.loads(data)


# ----------------------------------------------------------------------------- parent side
class _Worker:
    def __init__(self, pool: "_Pool"):
        import truestar
        env = dict(os.environ)
        root = os.path.dirname(os.path.dirname(os.path.abspath(truestar.__file__)))
        env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        env["TRUESTAR_CPU_COMPILE_WORKERS"] = "0"      # a worker never starts workers of its own
        self.proc = subprocess.Popen([sys.executable, "-m", "truestar.kernel.cpu_procs"], env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL)
        self.pool = pool
        threading.Thread(target=self._loop, daemon=True, name="truestar-cpu-compile").start()

    def _loop(self):
        while True:
            item = self.pool.next_job()
            if item is None:     # stop marker (_Pool.retire): close the pipes, the worker exits on EOF
                break
            job, fut = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                _send(self.proc.stdin, job)
                ok, val = _recv(self.proc.stdout)
            except Exception as e:  # noqa: BLE001 (a dead worker: the caller compiles the code itself)
                fut.set_exception(e)
                self.pool.lost()
                break
            if ok:
                fut.set_result(val)
            else:
                fut.set_exception(RuntimeError(val))
        self.close()

    def close(self, wait: bool = True) -> None:
        for fh in (self.proc.stdin, self.proc.stdout):
            try:
                fh.close()
            except Exception:  # noqa: BLE001 (already closed or the worker is gone)
                pass
        if wait:
            try:
                self.proc.wait(timeout=30)       # reap it: no zombie left behind
            except Exception:  # noqa: BLE001
                pass


class _Pool:
    def __init__(self, n: int):
        self.q: "queue.PriorityQueue" = queue.PriorityQueue()
        self.seq = 0
        self.alive = n
        self.busy = 0            # jobs queued or running
        self.timer: Optional[threading.Timer] = None
        self.retired = False
        self.idle = idle_seconds()
        self.ws = []
        try:
            for _ in range(n):
                self.ws.append(_Worker(self))
        except Exception:
            self.retire()
            raise
        pools_started[0] += 1

    def submit(self, job, prio: int) -> Future:
        """Queue ``job``. Callers hold _lock from _get_pool to here, so the pool is not retired."""
        fut: Future = Future()
        with _lock:
            self.seq += 1
            seq = self.seq
            self.busy += 1
            if self.timer is not None:       # work again: the idle countdown stops
                self.timer.cancel()
                self.timer = None
        fut.add_done_callback(self._done)
        self.q.put((prio, seq, job, fut))
        jobs_sent[0] += 1
        return fut

    def _done(self, _fut) -> None:
        with _lock:
            self.busy -= 1
            if self.busy > 0 or self.retired or self.idle <= 0 or self.timer is not None:
                return
            t = threading.Timer(self.idle, self._idle_out)
            t.daemon = True                  # never holds the interpreter at exit
            t.name = "truestar-cpu-compile-idle"
            self.timer = t
            t.start()

    def _idle_out(self) -> None:
        try:
            with _lock:
                if self.busy > 0 or self.retired or self.timer is not threading.current_thread():
                    return
                self.retire()
        except Exception:  # noqa: BLE001 (interpreter shutting down: the workers exit with it)
            pass

    def retire(self) -> None:
        """Stop the workers: no new job reaches this pool, each worker thread takes a stop marker
        (queued after any job), closes its pipes and reaps its process."""
        global _pool
        with _lock:
            if self.retired:
                return
            self.retired = True
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if _pool is self:
                _pool = None
            for _ in self.ws:
                self.seq += 1
                self.q.put((1 << 62, self.seq, None, None))

    def next_job(self):
        _, _, job, fut = self.q.get()
        if job is None:
            return None
        return job, fut

    def lost(self):
        with _lock:
            self.alive -= 1
            last = self.alive <= 0
        if last:     # no worker left: fail what is queued, its callers compile it themselves
            while True:
                try:
                    _, _, job, fut = self.q.get_nowait()
                except queue.Empty:
                    break
                if fut is not None and fut.set_running_or_notify_cancel():
                    fut.set_exception(RuntimeError("no compile worker left"))


def _get_pool() -> Optional[_Pool]:
    """The live pool, started when there is none (first use, or after the last one retired). The
    caller holds _lock through its submit, so the pool cannot retire in between."""
    global _pool
    with _lock:
        if _pool is None:
            n = workers()
            if n < 2:
                return None
            try:
                _pool = _Pool(n)
            except Exception:  # noqa: BLE001 (no workers: compile in this process as before)
                return None
        return _pool if _pool.alive > 0 else None


def retire() -> None:
    """Stop the compile workers now (the idle timer does this on its own); the next compile starts new ones."""
    with _lock:
        p = _pool
    if p is not None:
        p.retire()


def live_workers() -> int:
    """Worker processes of the current pool still running (tests read it)."""
    with _lock:
        p = _pool
        return 0 if p is None else sum(1 for w in p.ws if w.proc.poll() is None)


def _after_fork_in_child() -> None:
    """A forked child holds copies of the parent's worker pipes but none of its threads: drop the
    pool without touching the parent's workers, close the child's copies of the pipes (so a retire
    in the parent still gives the workers EOF), and forget jobs the parent had not finished."""
    global _lock, _pool
    _lock = threading.RLock()
    p, _pool = _pool, None
    if p is not None:
        p.retired = True
        p.timer = None
        for w in p.ws:
            # os.close, not the file objects' close: a parent thread may have held their buffer
            # lock at the fork; the objects are kept (_orphans) so nothing touches those fds again
            for fh in (w.proc.stdin, w.proc.stdout):
                try:
                    os.close(fh.fileno())
                except Exception:  # noqa: BLE001
                    pass
            w.proc.returncode = 0        # the parent's child, never waited for here
        _orphans.append(p)
    for d in (_shared_jobs, _kernel_jobs):
        for k in [k for k, f in d.items() if not f.done()]:
            del d[k]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def submit_shared(name: str) -> Optional[Future]:
    """Start compiling shared kernel ``name`` (cpu_shared.need's name) in a worker, once per process."""
    with _lock:
        f = _shared_jobs.get(name)
        if f is not None:
            return f
        pool = _get_pool()
        if pool is None:
            return None
        f = _shared_jobs[name] = pool.submit(("shared", name), 0)
    return f


def shared_job(name: str) -> Optional[Future]:
    """The compile job of shared kernel ``name`` a worker runs, or None when none was started."""
    with _lock:
        return _shared_jobs.get(name)


def submit_kernel(path: str, modname: str, sig) -> Optional[Future]:
    """Start compiling the generated kernel module at ``path`` (its ``kern``) for numba signature
    ``sig`` (a tuple of numba types) in a worker. ``modname``: the name the calling process loaded
    it under, part of the names of numba's cache files."""
    key = (str(path), repr(sig))
    with _lock:
        f = _kernel_jobs.get(key)
        if f is not None:        # started before (perhaps by workers retired since): done or running
            return f
        pool = _get_pool()
        if pool is None:
            return None
        f = _kernel_jobs[key] = pool.submit(("kernel", str(path), modname, sig), 1)
    return f


def attach(kern) -> None:
    """Make the generated kernel ``kern`` (a numba dispatcher) wait, before numba looks a signature up
    in its disk cache, for a worker that is compiling that signature: the call then loads the
    worker's result instead of compiling the same kernel a second time. Nothing when no job exists."""
    cache = getattr(kern, "_cache", None)
    load = getattr(cache, "load_overload", None)
    if load is None or getattr(load, "_truestar_waits", False):
        return
    path = kern.py_func.__code__.co_filename

    def load_overload(sig, target_context):
        if _kernel_jobs:
            from numba.core import sigutils
            args, _ = sigutils.normalize_signature(sig)
            with _lock:
                f = _kernel_jobs.get((str(path), repr(tuple(args))))
            if f is not None:
                try:
                    f.result()
                except Exception:  # noqa: BLE001 (the worker failed: numba compiles it here)
                    pass
        return load(sig, target_context)

    load_overload._truestar_waits = True
    cache.load_overload = load_overload


# ----------------------------------------------------------------------------- worker side
def _load(path: str, name: str):
    import importlib.util
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


def _run(job):
    import warnings
    warnings.simplefilter("ignore")
    from . import cpu_shared, cpu_threads
    cpu_threads.ensure()     # the threading layer the calling process starts (kernel/compiler._build)
    if job[0] == "shared":
        from . import cpu_mm32
        if job[1].startswith(cpu_mm32.JOB):
            cpu_mm32.need(job[1][len(cpu_mm32.JOB):])
        else:
            cpu_shared.need(job[1])
        return job[1]
    _, path, name, sig = job
    cpu_shared.stub_symbols(True)
    try:
        kern = _load(path, name).kern
        kern.compile(sig)
    finally:
        cpu_shared.stub_symbols(False)
    return path


def _lower_priority() -> int:
    """Lower this worker's CPU priority to NICE (POSIX ``os.nice``; elsewhere nothing). Returns the
    new niceness, or -1 when the OS has no such call or refused it."""
    if not hasattr(os, "nice"):
        return -1
    try:
        return os.nice(max(0, NICE - os.nice(0)))
    except OSError:
        return -1


def _serve() -> None:
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr      # nothing a job prints may reach the pipe
    _lower_priority()
    while True:
        try:
            job = _recv(inp)
        except EOFError:
            return
        try:
            res = (True, _run(job))
        except BaseException as e:  # noqa: BLE001 (reported to the parent, which compiles it itself)
            res = (False, f"{type(e).__name__}: {e}")
        _send(out, res)


if __name__ == "__main__":
    _serve()
