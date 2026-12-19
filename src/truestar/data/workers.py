"""Process workers for the loader: one pipe per worker, no queue threads.

Each worker answers its jobs in the order it got them, so a job's answer is a later message on its
own worker's pipe: reading that pipe until the answer is in needs no shared result queue, no feeder
or manager thread and no future bookkeeping beyond one small object per job. A new job goes to the
worker with the fewest unanswered jobs (answers already sent are taken in first), so a worker that is
quicker on its batches gets more of them, as with one shared queue. A job sends one pickled call (a
module level function and its arguments) and gets back one pickled answer; with shared memory
batches the answer is only the batch's layout. Measured on 8 vCPUs (docs/DATA.md): the main process
cost per batch drops enough that the numeric rows go from about 1.1 to 2.0 million samples/s.

``WorkerPool`` keeps the part of ``concurrent.futures.Executor`` the loader uses: ``submit`` returns a
``Future`` whose ``result()`` reads the pipe up to its answer, ``cancel()`` on a sent job returns
False (its answer is read and dropped later), callbacks run when the answer arrives, and a worker
that dies raises ``concurrent.futures.process.BrokenProcessPool`` from ``submit`` or ``result``.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import concurrent.futures.process as cfp
import multiprocessing as mp
import weakref
from multiprocessing.connection import wait
from typing import Any, Callable, List, Optional


def _serve(conn, initializer: Optional[Callable], initargs: tuple) -> None:
    if initializer is not None:
        initializer(*initargs)
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        fn, args = msg
        try:
            answer = (True, fn(*args))
        except BaseException as e:  # noqa: BLE001 - every failure goes back to the loader
            answer = (False, e)
        try:
            conn.send(answer)
        except Exception as e:  # noqa: BLE001 - an answer that cannot be pickled
            conn.send((False, RuntimeError(f"the result could not be sent back: {type(e).__name__}: {e}")))


class _Job(cf.Future):
    """A sent job; ``result()`` reads its worker's pipe until this job's answer is in."""

    __slots__ = ("_wp", "_w")

    def __init__(self, pool: "WorkerPool", w: int):
        super().__init__()
        self._wp, self._w = pool, w
        self.set_running_or_notify_cancel()

    def result(self, timeout: Optional[float] = None):
        if not self.done():
            self._wp._read_until(self)
        return super().result(0)


def _stop(procs: List[Any], conns: List[Any]) -> None:
    """Without waiting: ask every worker to stop, then end the ones still alive (a worker blocked on
    sending an answer nobody reads would never see the request)."""
    for c in conns:
        try:
            c.close()
        except OSError:
            pass
    for p in procs:
        try:
            if p.is_alive():
                p.terminate()
        except (OSError, ValueError, AttributeError):
            pass


class WorkerPool:
    """``n`` worker processes, each running ``initializer(*initargs)`` once, then jobs."""

    def __init__(self, n: int, initializer: Optional[Callable] = None, initargs: tuple = ()):
        ctx = mp.get_context()
        self._procs: List[Any] = []
        self._conns: List[Any] = []
        self._queues: List[collections.deque] = []
        self._sent = 0
        self._broken: Optional[str] = None
        try:
            for _ in range(n):
                a, b = ctx.Pipe(duplex=True)
                p = ctx.Process(target=_serve, args=(b, initializer, initargs), daemon=True,
                                name="truestar-data")
                p.start()
                b.close()
                self._procs.append(p)
                self._conns.append(a)
                self._queues.append(collections.deque())
        except BaseException:
            _stop(self._procs, self._conns)
            raise
        # a pool dropped without shutdown() ends its workers without waiting for them
        self._finalizer = weakref.finalize(self, _stop, list(self._procs), list(self._conns))
        self._finalizer.atexit = True

    @property
    def pids(self) -> List[int]:
        """The worker process ids."""
        return [p.pid for p in self._procs]

    def submit(self, fn: Callable, *args) -> cf.Future:
        """Send ``fn(*args)`` to the worker with the fewest unanswered jobs.

        Args:
            fn: a module level function (it is pickled by name).
            *args: its picklable arguments.
        Returns:
            A future for the answer.
        Raises:
            BrokenProcessPool: when a worker died or the pool was shut down.
        """
        if self._broken is not None:
            raise cfp.BrokenProcessPool(self._broken)
        # take in the answers already there, then give the job to the worker with the fewest
        # unanswered jobs (ties in turn): a worker that is quicker on its batches gets more of them,
        # as with one shared job queue
        n = len(self._procs)
        for v in range(n):
            self._take_ready(v)
        start = self._sent % n
        w = min(range(n), key=lambda v: (len(self._queues[v]), (v - start) % n))
        try:
            self._conns[w].send((fn, args))
        except (OSError, EOFError, ValueError) as e:
            self._break(f"a worker process could not take a job ({type(e).__name__}: {e})")
            raise cfp.BrokenProcessPool(self._broken) from None
        self._sent += 1
        job = _Job(self, w)
        self._queues[w].append(job)
        return job

    def _take_ready(self, w: int) -> None:
        """Deliver the answers worker ``w`` has already sent, without waiting."""
        q, conn = self._queues[w], self._conns[w]
        try:
            while q and conn.poll():
                ok, value = conn.recv()
                head = q.popleft()
                if ok:
                    head.set_result(value)
                else:
                    head.set_exception(value)
        except (EOFError, OSError):
            pass            # a dead worker is found by the read that needs its answer

    def _read_until(self, job: _Job) -> None:
        w = job._w
        q, conn, proc = self._queues[w], self._conns[w], self._procs[w]
        while not job.done():
            if self._broken is not None:
                raise cfp.BrokenProcessPool(self._broken)
            ready = wait([conn, proc.sentinel])
            if conn not in ready:
                self._break(f"a worker process terminated abruptly (exit code {proc.exitcode})")
                continue
            try:
                ok, value = conn.recv()
            except (EOFError, OSError):
                proc.join(1)
                self._break(f"a worker process terminated abruptly (exit code {proc.exitcode})")
                continue
            head = q.popleft()
            if ok:
                head.set_result(value)
            else:
                head.set_exception(value)

    def _break(self, why: str) -> None:
        self._broken = why
        err = cfp.BrokenProcessPool(why)
        for q in self._queues:
            while q:
                j = q.popleft()
                if not j.done():
                    j.set_exception(err)
        self._finalizer()

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        """Stop the workers. With ``wait`` each worker answers the jobs it was already sent (at most
        the loader's prefetch window), then exits; the answers are delivered to their futures. Jobs
        left unanswered end with BrokenProcessPool (their callbacks run).

        Args:
            wait: let the workers finish their sent jobs and join them (default True).
            cancel_futures: accepted for the Executor interface; a sent job cannot be taken back.
        """
        if self._broken is None:
            self._broken = "the worker pool was shut down"
            if wait:
                for c in self._conns:
                    try:
                        c.send(None)
                    except (OSError, ValueError):
                        pass
                live = {c: (w, p) for w, (c, p) in enumerate(zip(self._conns, self._procs))}
                while live:
                    ready = _wait(list(live), 5)
                    if not ready:
                        for c, (_w, p) in list(live.items()):
                            if not p.is_alive():
                                live.pop(c)
                        continue
                    for c in ready:
                        try:
                            ok, value = c.recv()
                        except (EOFError, OSError):
                            live.pop(c, None)
                            continue
                        q = self._queues[live[c][0]]
                        if q:
                            j = q.popleft()
                            j.set_result(value) if ok else j.set_exception(value)
        err = cfp.BrokenProcessPool(self._broken)
        for q in self._queues:
            while q:
                j = q.popleft()
                if not j.done():
                    j.set_exception(err)
        self._finalizer()
        for p in self._procs:
            p.join(5 if wait else 0)


def _wait(objs: list, timeout: float) -> list:
    return wait(objs, timeout)


__all__ = ["WorkerPool"]
