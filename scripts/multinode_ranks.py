"""Where the ranks of a benchmark run when the job spans several machines, and how a parent process on
the first machine starts the ranks of the others.

A job of W ranks on hosts h0, h1, ... with G GPUs each places rank r on host r // G and GPU r % G
(node major, the order `truestar launch` uses for node rank * ranks per node + local rank). A job of
W <= G ranks stays on h0, so the world sizes 1, 2, 4 of a sweep run on one machine and W = 8 on two
machines of 4 GPUs: the same script, the same rank numbering, the same parameter bits to compare.
Hosts may differ in GPU count (``--gpus-per-node 4,1,1,1,1``): the first host's GPUs take the first
ranks, then the next host's, and so on.

The parent starts the ranks of h0 itself and the ranks of every other host through a remote shell
prefix (default ``ssh -o BatchMode=yes -o StrictHostKeyChecking=no <host>``) in the same tree and the
same interpreter path, which both machines must have. Every rank meets at ``tcp://<h0>:<port>``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.environ.get("TRUESTAR_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from truestar.switches import BENCH_PREFIX  # noqa: E402  (the harness's variables travel to remote ranks)

REMOTE_SHELL = "ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=20 {host}"
# the variables a remote rank needs from the parent's environment (a remote shell starts a fresh one)
FORWARD = ("PYTHONPATH", "CUBLAS_WORKSPACE_CONFIG", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
           "TRUESTAR_VERIFY", "OMP_NUM_THREADS", "PYTHONUNBUFFERED")
FORWARD_PREFIXES = ("NCCL_", BENCH_PREFIX, "TORCH_NCCL_", "TORCH_DISTRIBUTED_")   # BENCH_PREFIX: the bench harness names


def parse_hosts(text: Optional[str]) -> List[str]:
    """The host list of ``--hosts`` ("10.0.0.1,10.0.0.2"); empty means this machine alone."""
    return [h.strip() for h in (text or "").split(",") if h.strip()]


def gpu_counts(gpus_per_node, nodes: int) -> List[int]:
    """GPUs of each host: one count for every host (4), or one per host ("4,1,1,1,1" or [4, 1, 1, 1, 1])."""
    if isinstance(gpus_per_node, str):
        gpus_per_node = [int(x) for x in gpus_per_node.split(",") if x.strip()]
        if len(gpus_per_node) == 1:
            gpus_per_node = gpus_per_node[0]
    counts = [gpus_per_node] * nodes if isinstance(gpus_per_node, int) else list(gpus_per_node)
    if len(counts) != nodes:
        raise ValueError(f"{len(counts)} GPU counts for {nodes} host(s)")
    if any(c < 1 for c in counts):
        raise ValueError(f"every host needs at least 1 GPU, got {counts}")
    return counts


def capacity(hosts: Sequence[str], gpus_per_node) -> int:
    """How many one GPU ranks the hosts hold."""
    return sum(gpu_counts(gpus_per_node, max(1, len(hosts))))


def placement(world: int, hosts: Sequence[str], gpus_per_node) -> List[Tuple[int, int]]:
    """(host index, local GPU index) of every rank 0 .. world - 1, node major: the first host's GPUs
    first, then the next host's. ``gpus_per_node``: one count for every host or one per host.

    Raises ValueError when the hosts cannot hold ``world`` ranks of one GPU each."""
    counts = gpu_counts(gpus_per_node, max(1, len(hosts)))
    if world < 1 or world > sum(counts):
        raise ValueError(f"{world} ranks do not fit on {len(counts)} host(s) of {counts} GPU(s)")
    out = []
    for h, c in enumerate(counts):
        out += [(h, g) for g in range(c)]
    return out[:world]


def nodes_used(world: int, hosts: Sequence[str], gpus_per_node: int) -> int:
    """How many machines a job of ``world`` ranks spans."""
    return len({h for h, _ in placement(world, hosts, gpus_per_node)})


def init_url(hosts: Sequence[str], port: int) -> str:
    """The rendezvous address every rank of a multi host job meets at: the first host."""
    h = hosts[0]
    return f"tcp://{'[' + h + ']' if ':' in h else h}:{port}"


def forwarded_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The parent's variables a remote rank gets (FORWARD and FORWARD_PREFIXES), sorted by name."""
    env = os.environ if env is None else env
    keep = {k: v for k, v in env.items() if k in FORWARD or k.startswith(FORWARD_PREFIXES)}
    return dict(sorted(keep.items()))


def remote_argv(host: str, argv: Sequence[str], *, cwd: str, env: Dict[str, str],
                shell: str = REMOTE_SHELL) -> List[str]:
    """The local command that runs ``argv`` on ``host`` in directory ``cwd`` with ``env`` set (one shell
    line, every word quoted), through the remote shell prefix ``shell`` (``{host}`` filled in)."""
    line = "cd " + shlex.quote(cwd) + " && exec env " + " ".join(
        shlex.quote(f"{k}={v}") for k, v in env.items()) + " " + " ".join(shlex.quote(x) for x in argv)
    return shlex.split(shell.format(host=host)) + [line]


def start_ranks(world: int, argv_of_rank, *, hosts: Sequence[str], gpus_per_node: int,
                env: Dict[str, str], cwd: str, shell: str = REMOTE_SHELL) -> List[subprocess.Popen]:
    """Start every rank: ``argv_of_rank(rank, local_gpu)`` is the rank's command. Ranks of host 0 run
    here with ``env``; the others through ``remote_argv`` with the forwarded part of ``env``."""
    procs = []
    fwd = forwarded_env(env)
    for r, (h, local) in enumerate(placement(world, hosts or ["local"], gpus_per_node)):
        argv = argv_of_rank(r, local)
        if h == 0:
            procs.append(subprocess.Popen(argv, env=env, cwd=cwd))
        else:
            procs.append(subprocess.Popen(remote_argv(hosts[h], argv, cwd=cwd, env=fwd, shell=shell),
                                          stdin=subprocess.DEVNULL))
    return procs


def remote_gpu_state(host: str, shell: str = REMOTE_SHELL, timeout: float = 60.0) -> Dict[str, object]:
    """A remote host's GPUs right before a multi host case (clocks, utilization, memory in use, the
    compute processes): the remote half of the preflight the gate takes on the first host."""
    q = ("nvidia-smi --query-gpu=index,name,clocks.gr,clocks.mem,utilization.gpu,memory.used,temperature.gpu "
         "--format=csv,noheader; echo ---; nvidia-smi --query-compute-apps=pid,process_name,used_memory "
         "--format=csv,noheader")
    try:
        out = subprocess.run(shlex.split(shell.format(host=host)) + [q], capture_output=True, text=True,
                             timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"host": host, "error": f"{type(exc).__name__}: {exc}"}
    gpus, _, apps = out.stdout.partition("---")
    return {"host": host, "returncode": out.returncode,
            "gpus": [x.strip() for x in gpus.strip().splitlines() if x.strip()],
            "compute_apps": [x.strip() for x in apps.strip().splitlines() if x.strip()]}


if __name__ == "__main__":     # print the placement of a job: multinode_ranks.py 8 h0,h1 4
    w, hs, g = int(sys.argv[1]), parse_hosts(sys.argv[2]), int(sys.argv[3])
    for r, (h, local) in enumerate(placement(w, hs, g)):
        print(r, hs[h] if hs else "local", local)
