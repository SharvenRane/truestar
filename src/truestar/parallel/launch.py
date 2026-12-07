"""``truestar launch``: start the rank processes of a training script on this node, watch them, and
restart the whole job from its last checkpoint when a rank fails (docs/PARALLEL.md, Launching).

    truestar launch --nproc 2 train.py --lr 3e-4
    # two machines, two GPUs each: the same line on both, with this machine's node rank
    truestar launch --nproc 2 --nnodes 2 --node-rank 0 --master 192.0.2.10:29515 train.py
    truestar launch --nproc 2 --nnodes 2 --node-rank 1 --master 192.0.2.10:29515 train.py

Every rank process gets the variables ``truestar.parallel.devices.join_from_env`` reads: ``RANK``,
``WORLD_SIZE``, ``LOCAL_RANK``, ``TRUESTAR_MASTER`` (rank 0's ``host:port``), and two of the
launcher's own: ``TRUESTAR_RESTART`` (0 on the first attempt, then 1, 2, ...) and
``TRUESTAR_LOCAL_WORLD`` (ranks on this node).

A job ends when every rank exits. When one exits with an error, the launcher stops the others on
this node, waits for them, and starts every rank again, up to ``--max-restarts`` times. With
``--attempt-timeout S`` an attempt still running after S seconds is stopped the same way and counts
as a failure, so no wait of the launcher is without an end. On Windows the rank processes live in a
job object that ends them when the launcher ends, however it ends (a killed launcher used to leave
its ranks running, holding the job's address and waiting on each other). The script
resumes by itself: ``Step.load_replicas`` reads the last folder ``Step.save_replica`` completed, on
any number of replicas. ``--restart-nproc N`` restarts with N ranks per node instead (an elastic
restart, for a node that lost a device); the script keeps its global batch by raising ``accumulate``,
and the step stays bitwise the one the uninterrupted job would have taken, since W replicas are
bitwise one device with ``accumulate=W`` (docs/TRAINING.md, Several devices).

Across nodes each node runs its own launcher. A rank that fails ends its node's ranks; the other
nodes' ranks fail at their next collective (the process group timeout), so every launcher restarts
its ranks and they meet again at the same master address.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class Attempt:
    """One start of the job on this node: the exit code of each local rank (None while it ran)."""

    number: int
    nproc: int
    codes: List[Optional[int]] = field(default_factory=list)
    failed_rank: Optional[int] = None
    seconds: float = 0.0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        """Every rank exited 0. ``failed_rank`` is the first rank that exited with an error; a timed
        out attempt (``timed_out``) is a hang of the whole job, so it names no rank (None) and is
        not ok."""
        return self.failed_rank is None and not self.timed_out



def last_complete(root: str) -> Optional[str]:
    """The newest checkpoint folder under ``root`` (by name, e.g. ``ck-0003``) that holds the part of
    every replica ``Step.save_replica`` writes (``replica-<rank>-of-<world>.safetensors`` for every rank
    of one world; each part is written atomically), or None. A folder a crashed replica never finished
    is skipped, so a resuming job needs no marker file and no barrier after its saves: a barrier made of
    a GPU collective does not hold the host (NCCL returns at once), and on 2 x T4 rank 0 marked a folder
    complete that rank 1 never wrote (Kaggle 2026-11-30). ``load_replicas`` still checks every part."""
    import re

    pat = re.compile(r"replica-(\d+)-of-(\d+)\.safetensors$")
    if not os.path.isdir(root):
        return None
    for name in sorted(os.listdir(root), reverse=True):
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            continue
        parts = {}
        for f in os.listdir(folder):
            m = pat.match(f)
            if m:
                parts.setdefault(int(m.group(2)), set()).add(int(m.group(1)))
        if len(parts) == 1:
            (world, ranks), = parts.items()
            if ranks == set(range(world)):
                return folder
    return None


def rank_env(node_rank: int, nnodes: int, nproc: int, local: int, master: str, restart: int,
             base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment of local rank ``local`` of node ``node_rank``."""
    env = dict(os.environ if base is None else base)
    env.update({"RANK": str(node_rank * nproc + local), "WORLD_SIZE": str(nnodes * nproc),
                "LOCAL_RANK": str(local), "TRUESTAR_MASTER": master, "TRUESTAR_RESTART": str(restart),
                "TRUESTAR_LOCAL_WORLD": str(nproc)})
    for k in ("TRUESTAR_RANK", "TRUESTAR_WORLD", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)      # the launcher's variables decide; stale ones from the shell would not agree
    return env


class _RankGroup:
    """The rank processes of one launcher attempt. On Windows a job object with kill on close holds
    them, so they end with the launcher's process even when it is killed (Windows ends no child with
    its parent; the venv python.exe is itself a small launcher whose real interpreter is its child,
    and a process a job member starts joins the job too). Elsewhere it only keeps the list."""

    def __init__(self, say=None) -> None:
        self.procs: List[subprocess.Popen] = []
        self.say = say or (lambda m: None)
        self._job = _windows_kill_on_close_job() if sys.platform == "win32" else None
        if sys.platform == "win32" and self._job is None:
            self.say("could not create a Windows job object: a killed launcher may leave its ranks running")

    def start(self, cmd: Sequence[str], env: Dict[str, str]) -> subprocess.Popen:
        if self._job is None:
            p = subprocess.Popen(list(cmd), env=env)
            self.procs.append(p)
            return p
        # Started suspended, put in the job, then resumed: a rank (or the venv python.exe's real
        # interpreter, its child) can start no process before it is in the job.
        p = subprocess.Popen(list(cmd), env=env, creationflags=0x4)      # CREATE_SUSPENDED
        self.procs.append(p)
        err = _windows_assign(self._job, p)
        if err:
            self.say(f"rank process {p.pid} is not in the launcher's job object (Windows error {err}): "
                     "it may outlive a killed launcher")
        _windows_resume(p)
        return p

    def close(self) -> None:
        """Kill every process still in the group (the caller stopped them politely first)."""
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        if self._job is not None:
            import ctypes

            ctypes.windll.kernel32.CloseHandle(self._job)    # ends anything a rank started on its own
            self._job = None


def _windows_kill_on_close_job():
    """A new Windows job object whose processes end when its last handle closes, or None."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Counters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes",
                                                   "OtherBytes")]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", Counters), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.Basic.LimitFlags = 0x2000      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):   # 9: extended limits
        k32.CloseHandle(job)
        return None
    return job


def _windows_assign(job, p: subprocess.Popen) -> int:
    """Put ``p`` in the job; 0, or the Windows error code (``_stop`` and ``close`` still end ``p``)."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    k32.AssignProcessToJobObject.restype = wintypes.BOOL
    if k32.AssignProcessToJobObject(job, int(p._handle)):
        return 0
    return ctypes.get_last_error() or -1


def _windows_resume(p: subprocess.Popen) -> None:
    """Resume a process started with CREATE_SUSPENDED (Popen keeps no thread handle, so the process
    is resumed as a whole)."""
    import ctypes
    from ctypes import wintypes

    nt = ctypes.WinDLL("ntdll")
    nt.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    nt.NtResumeProcess.restype = ctypes.c_long
    status = nt.NtResumeProcess(int(p._handle))
    if status != 0:
        p.kill()
        raise OSError(f"could not resume rank process {p.pid} (NTSTATUS {status & 0xFFFFFFFF:#x})")


def _stop(procs: Sequence[subprocess.Popen], grace: float) -> None:
    for p in procs:
        if p.poll() is None:
            p.terminate()
    end = time.time() + grace
    for p in procs:
        left = max(0.0, end - time.time())
        try:
            p.wait(timeout=left)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def launch(cmd: Sequence[str], nproc: int, *, nnodes: int = 1, node_rank: int = 0, master: Optional[str] = None,
           max_restarts: int = 0, restart_nproc: Optional[int] = None, grace: float = 10.0, poll: float = 0.2,
           log=None, env: Optional[Dict[str, str]] = None, attempt_timeout: Optional[float] = None) -> List[Attempt]:
    """Run ``cmd`` (a full command line, for example ``[sys.executable, "train.py"]``) as ``nproc`` ranks
    of this node, restarting the job up to ``max_restarts`` times when a rank fails. Returns every
    attempt; the job succeeded when the last one's codes are all 0.

    ``master``: rank 0's ``host:port``; required with ``nnodes > 1``, else a free local port (a new
    one for each attempt, so a restart never meets the last attempt's store). ``restart_nproc``:
    ranks per node after the first failure (single node only: the other nodes cannot learn it).
    ``attempt_timeout``: seconds an attempt may run; then its ranks are stopped and it counts as a
    failed attempt (``timed_out``, a hang of the job: ``failed_rank`` stays None, ``ok`` is
    False). Every rank process this call started has ended when it returns or raises."""
    if nproc < 1 or nnodes < 1 or not 0 <= node_rank < nnodes:
        raise ValueError(f"[TS1819] nproc {nproc}, nnodes {nnodes}, node rank {node_rank}: need nproc >= 1 and "
                         f"0 <= node rank < nnodes")
    if nnodes > 1 and not master:
        raise ValueError("[TS1819] a job over several nodes needs --master host:port (rank 0's address), the same on "
                         "every node")
    if restart_nproc is not None and nnodes > 1:
        raise ValueError("[TS1819] --restart-nproc changes the world size, which the other nodes' launchers cannot "
                         "learn; it is for a single node job")
    say = log or (lambda m: print(f"[truestar launch] {m}", file=sys.stderr, flush=True))
    attempts: List[Attempt] = []
    n = nproc
    for number in range(max_restarts + 1):
        if master is not None:
            addr = master
        else:
            from .devices import free_port
            addr = f"127.0.0.1:{free_port()}"
        a = Attempt(number, n, [None] * n)
        attempts.append(a)
        t0 = time.time()
        group = _RankGroup(say)
        try:
            procs = [group.start(cmd, rank_env(node_rank, nnodes, n, r, addr, number, env)) for r in range(n)]
            while True:
                codes = [p.poll() for p in procs]
                bad = [r for r, c in enumerate(codes) if c not in (None, 0)]
                if bad:
                    a.failed_rank = node_rank * n + bad[0]
                    _stop(procs, grace)
                    a.codes = [p.returncode for p in procs]
                    break
                if all(c == 0 for c in codes):
                    a.codes = codes
                    break
                if attempt_timeout is not None and time.time() - t0 > attempt_timeout:
                    a.timed_out = True        # a hang of the job: no rank is named
                    _stop(procs, grace)
                    a.codes = [p.returncode for p in procs]
                    break
                time.sleep(poll)
        except BaseException:
            _stop(group.procs, grace)
            raise
        finally:
            group.close()
        a.seconds = time.time() - t0
        if a.ok:
            say(f"attempt {number}: {n} ranks on node {node_rank} exited 0 after {a.seconds:.1f} s")
            return attempts
        if a.timed_out:
            what = f"the job was still running after {attempt_timeout:g} s (--attempt-timeout), stopped"
        else:
            what = f"rank {a.failed_rank} exited {a.codes[a.failed_rank - node_rank * a.nproc]}"
        if number == max_restarts:
            say(f"attempt {number}: {what}; no restart left (--max-restarts {max_restarts})")
            return attempts
        if restart_nproc is not None:
            n = int(restart_nproc)
        say(f"attempt {number}: {what}; restarting {n} ranks on node {node_rank} "
            f"(restart {number + 1} of {max_restarts})")
    return attempts


def add_parser(sub) -> None:
    """Register the ``launch`` subcommand and its options on an argparse subparsers object.

    Args:
        sub: the object ``add_subparsers`` returned.
    """
    p = sub.add_parser("launch", help="start the rank processes of a training script, restart them from the last "
                                      "checkpoint when one fails (docs/PARALLEL.md, Launching)")
    p.add_argument("--nproc", type=int, required=True, help="rank processes on this node (one per GPU)")
    p.add_argument("--nnodes", type=int, default=1, help="nodes in the job (each runs this command)")
    p.add_argument("--node-rank", type=int, default=0, help="this node's index, 0 to nnodes - 1")
    p.add_argument("--master", help="rank 0's host:port; required with --nnodes above 1")
    p.add_argument("--max-restarts", type=int, default=0, help="restart the whole job this many times on a failure")
    p.add_argument("--restart-nproc", type=int, help="ranks on this node after a failure (single node elastic restart)")
    p.add_argument("--grace", type=float, default=10.0, help="seconds a rank gets to exit before it is killed")
    p.add_argument("--attempt-timeout", type=float, help="seconds one attempt may run before its ranks are stopped "
                                                         "and it counts as failed (default: no limit)")
    p.add_argument("script", help="the training script (run with this Python)")
    p.add_argument("args", nargs="*", help="arguments of the script (put -- before ones that start with -)")


def run(a) -> int:
    """Run ``truestar launch``: start the rank processes, restarting from the last checkpoint on failure.

    Args:
        a: the parsed arguments.

    Returns:
        0 when the last attempt succeeded, 124 when it timed out, 2 for bad arguments, else the failed
        rank's exit code (1 when it has none).
    """
    try:
        att = launch([sys.executable, a.script] + list(a.args), a.nproc, nnodes=a.nnodes, node_rank=a.node_rank,
                     master=a.master, max_restarts=a.max_restarts, restart_nproc=a.restart_nproc, grace=a.grace,
                     attempt_timeout=getattr(a, "attempt_timeout", None))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    last = att[-1]
    if last.ok:
        return 0
    if last.timed_out:
        return 124
    code = last.codes[last.failed_rank - a.node_rank * last.nproc]
    return code if isinstance(code, int) and code > 0 else 1
