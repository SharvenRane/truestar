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
this node, waits for them, and starts every rank again, up to ``--max-restarts`` times. The script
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
           log=None, env: Optional[Dict[str, str]] = None) -> List[Attempt]:
    """Run ``cmd`` (a full command line, for example ``[sys.executable, "train.py"]``) as ``nproc`` ranks
    of this node, restarting the job up to ``max_restarts`` times when a rank fails. Returns every
    attempt; the job succeeded when the last one's codes are all 0.

    ``master``: rank 0's ``host:port``; required with ``nnodes > 1``, else a free local port (a new
    one for each attempt, so a restart never meets the last attempt's store). ``restart_nproc``:
    ranks per node after the first failure (single node only: the other nodes cannot learn it)."""
    if nproc < 1 or nnodes < 1 or not 0 <= node_rank < nnodes:
        raise ValueError(f"nproc {nproc}, nnodes {nnodes}, node rank {node_rank}: need nproc >= 1 and "
                         f"0 <= node rank < nnodes")
    if nnodes > 1 and not master:
        raise ValueError("a job over several nodes needs --master host:port (rank 0's address), the same on "
                         "every node")
    if restart_nproc is not None and nnodes > 1:
        raise ValueError("--restart-nproc changes the world size, which the other nodes' launchers cannot "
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
        procs = [subprocess.Popen(list(cmd), env=rank_env(node_rank, nnodes, n, r, addr, number, env))
                 for r in range(n)]
        try:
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
                time.sleep(poll)
        except BaseException:
            _stop(procs, grace)
            raise
        a.seconds = time.time() - t0
        if a.failed_rank is None:
            say(f"attempt {number}: {n} ranks on node {node_rank} exited 0 after {a.seconds:.1f} s")
            return attempts
        code = a.codes[a.failed_rank - node_rank * a.nproc]
        if number == max_restarts:
            say(f"attempt {number}: rank {a.failed_rank} exited {code}; no restart left (--max-restarts {max_restarts})")
            return attempts
        if restart_nproc is not None:
            n = int(restart_nproc)
        say(f"attempt {number}: rank {a.failed_rank} exited {code}; restarting {n} ranks on node {node_rank} "
            f"(restart {number + 1} of {max_restarts})")
    return attempts


def add_parser(sub) -> None:
    p = sub.add_parser("launch", help="start the rank processes of a training script, restart them from the last "
                                      "checkpoint when one fails (docs/PARALLEL.md, Launching)")
    p.add_argument("--nproc", type=int, required=True, help="rank processes on this node (one per GPU)")
    p.add_argument("--nnodes", type=int, default=1, help="nodes in the job (each runs this command)")
    p.add_argument("--node-rank", type=int, default=0, help="this node's index, 0 to nnodes - 1")
    p.add_argument("--master", help="rank 0's host:port; required with --nnodes above 1")
    p.add_argument("--max-restarts", type=int, default=0, help="restart the whole job this many times on a failure")
    p.add_argument("--restart-nproc", type=int, help="ranks on this node after a failure (single node elastic restart)")
    p.add_argument("--grace", type=float, default=10.0, help="seconds a rank gets to exit before it is killed")
    p.add_argument("script", help="the training script (run with this Python)")
    p.add_argument("args", nargs="*", help="arguments of the script (put -- before ones that start with -)")


def run(a) -> int:
    try:
        att = launch([sys.executable, a.script] + list(a.args), a.nproc, nnodes=a.nnodes, node_rank=a.node_rank,
                     master=a.master, max_restarts=a.max_restarts, restart_nproc=a.restart_nproc, grace=a.grace)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    last = att[-1]
    if last.failed_rank is None:
        return 0
    code = last.codes[last.failed_rank - a.node_rank * last.nproc]
    return code if isinstance(code, int) and code > 0 else 1
