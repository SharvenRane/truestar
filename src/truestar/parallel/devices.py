"""Real ranks: one process per device, joined by torch.distributed (NCCL on Linux GPUs, gloo otherwise).

`DeviceComm` has the interface of the simulated communicators in comm.py (`all_reduce`,
`all_gather`, `reduce_scatter`, each logged with its purpose), so the layout runtime of
`truestar parallel` runs unchanged on real GPUs, plus asynchronous bucket reductions for the
gradient sync (gradsync.py).

Two reduction orders:

* `order="fixed"` (the default): every element of a sum over ranks is the left to right sum of the
  ranks' values in rank order, the same on every rank. The result is bitwise the same on every rank,
  from run to run, and equal to the sum one device computes when it adds the same pieces in rank
  order. Two ways to get it (`fixed_algo`), bitwise equal to each other:
  - `"scatter"` (the default): cut the flat tensor into `world` equal pieces, an all to all hands
    rank r piece r of every rank, rank r adds those in rank order, and an all gather returns the
    summed pieces. Each rank sends and receives 2 (world - 1) / world times the tensor, the bytes of
    a ring all reduce, and adds only its own piece.
  - `"gather"`: an all gather of the whole tensor and the rank order sum of all of it on every rank;
    world - 1 times the tensor on the wire and world - 1 full additions. Kept for comparison.
* `order="native"`: the backend's own all reduce (NCCL picks ring or tree by size and topology).
  For 2 ranks every element is one addition `a + b`, which is commutative in IEEE arithmetic, so it
  equals the fixed order bitwise; for 3 or more ranks the association depends on the algorithm and
  is not the rank order sum.

With gloo and CUDA tensors every collective goes through a host copy (gloo's CUDA support is partial
and Windows has no NCCL); `staged` in the log says so.
"""

from __future__ import annotations

import dataclasses
import datetime
import os
import socket
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .comm import Comm, check_even_split


class RendezvousError(RuntimeError):
    """The ranks could not join (TS822): a port that does not answer, a firewall, a wrong address.

    Args:
        message: the error text, naming the rank, the address and the underlying failure.
    """

    code = "TS822"


class DevicesUnavailable(RuntimeError):
    """Fewer devices than ranks, or the requested backend is missing (TS821).

    Args:
        message: the error text, naming what is missing.
    """

    code = "TS821"


@dataclasses.dataclass
class RankInfo:
    """What `join` returns: where this rank runs and which process group backend it joined.

    Args:
        rank: this process's rank, 0 to world - 1.
        world: the number of ranks of the job.
        device: the torch device string of this rank, e.g. "cpu" or "cuda:0".
        backend: the process group backend, "nccl" or "gloo".
        device_name: the GPU's name from torch.cuda.get_device_name, or "cpu".
        host: this machine's host name.
    """

    rank: int
    world: int
    device: str
    backend: str
    device_name: str
    host: str

    def text(self) -> str:
        """One line: rank, host, device, device name and backend."""
        return f"rank {self.rank} on {self.host} {self.device} ({self.device_name}, {self.backend})"


def pick_backend(device: str, backend: str = "auto") -> str:
    """The process group backend to use: "auto" gives nccl for a CUDA device when torch has NCCL, else gloo.

    Args:
        device: the rank's torch device string.
        backend: "auto", "nccl" or "gloo".

    Returns:
        "nccl" or "gloo". Raises DevicesUnavailable for an unknown name or a backend this torch build lacks.
    """
    import torch.distributed as dist

    if backend not in ("auto", "nccl", "gloo"):
        raise DevicesUnavailable(f"unknown process group backend {backend!r}; use auto, nccl or gloo")
    if backend == "auto":
        return "nccl" if device.startswith("cuda") and dist.is_nccl_available() else "gloo"
    if backend == "nccl" and not dist.is_nccl_available():
        raise DevicesUnavailable("backend nccl is not available in this torch build (Windows has none); use gloo")
    if backend == "gloo" and not dist.is_gloo_available():
        raise DevicesUnavailable("backend gloo is not available in this torch build")
    return backend


def device_name(device: str) -> str:
    """The GPU's name (torch.cuda.get_device_name) for a CUDA device, else "cpu".

    Args:
        device: a torch device string.
    """
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(torch.device(device))
    return "cpu"


def free_port(host: str = "127.0.0.1") -> int:
    """A TCP port the operating system reports free on `host` (bound to port 0, then closed again).

    Args:
        host: the address to bind.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def route_ip(host: str) -> Optional[str]:
    """This machine's address on the route to `host` (no packet is sent: a UDP connect only picks it)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((socket.gethostbyname(host), 9))
            return s.getsockname()[0]
    except OSError:
        return None


def pin_gloo_interface(master_host: str) -> Optional[str]:
    """Point gloo at the interface that reaches rank 0. Gloo otherwise binds the first address the host
    name resolves to, which on a machine with a WSL or VPN adapter is often one the other machine cannot
    reach (measured: the desktop's name resolved to 172.30.32.1, its WSL adapter, first, and the job
    hung until the timeout). Sets GLOO_SOCKET_IFNAME unless the user set it; needs psutil to map the
    address to an interface name, else leaves gloo's choice alone. Returns the interface used."""
    if os.environ.get("GLOO_SOCKET_IFNAME") or master_host in ("127.0.0.1", "localhost"):
        return os.environ.get("GLOO_SOCKET_IFNAME")
    ip = route_ip(master_host)
    try:
        import psutil
    except ImportError:
        return None
    for name, addrs in psutil.net_if_addrs().items():
        if ip and any(a.family == socket.AF_INET and a.address == ip for a in addrs):
            os.environ["GLOO_SOCKET_IFNAME"] = name
            return name
    return None


def join(rank: int, world: int, init_method: str, *, device: str = "cpu", backend: str = "auto",
         timeout: float = 120.0) -> RankInfo:
    """init_process_group for this process. `device` is "cpu", "cuda" (this process's local GPU) or
    "cuda:N". A rendezvous that does not complete raises RendezvousError naming the address.

    Args:
        rank: this process's rank, 0 to world - 1.
        world: the number of ranks of the job.
        init_method: the rendezvous address, e.g. "tcp://host:port" or a torch init method URL.
        device: "cpu", "cuda" or "cuda:N"; a CUDA device without CUDA raises DevicesUnavailable.
        backend: "auto", "nccl" or "gloo" (see `pick_backend`).
        timeout: seconds the rendezvous and every later collective of the job may wait.

    Returns:
        The RankInfo of this rank.
    """
    import torch.distributed as dist

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise DevicesUnavailable(f"rank {rank}: device {device} requested but CUDA is not available here")
        if device == "cuda":
            device = f"cuda:{torch.cuda.current_device()}"
        torch.cuda.set_device(torch.device(device))
    be = pick_backend(device, backend)
    if be == "gloo" and init_method.startswith("tcp://"):
        pin_gloo_interface(init_method[len("tcp://"):].rsplit(":", 1)[0].strip("[]"))
    kw = {}
    if be == "nccl":
        kw["device_id"] = torch.device(device)
    global _GROUP_TIMEOUT
    _GROUP_TIMEOUT = datetime.timedelta(seconds=timeout)
    try:
        if init_method.startswith("tcp://"):
            store = _fresh_job_store(rank, world, init_method, timeout)
            dist.init_process_group(be, store=store, rank=rank, world_size=world, timeout=_GROUP_TIMEOUT, **kw)
            if rank == 0:
                store.set(_STARTED_KEY, "1")    # a late rank of a later attempt now knows this store is stale
        else:
            dist.init_process_group(be, init_method=init_method, rank=rank, world_size=world,
                                    timeout=_GROUP_TIMEOUT, **kw)
        _start_heartbeat(rank)
    except Exception as exc:  # noqa: BLE001 - every rendezvous failure is reported the same way
        raise RendezvousError(f"rank {rank} of {world} could not join {init_method} ({type(exc).__name__}: {exc}). "
                              "Check that rank 0's address is reachable from this machine and that its port is "
                              "open in the firewall; with gloo across machines, GLOO_SOCKET_IFNAME names the interface that reaches "
                              f"rank 0 (now {os.environ.get('GLOO_SOCKET_IFNAME') or 'unset'})") from None
    return RankInfo(rank, world, device, be, device_name(device), socket.gethostname())


# The timeout of the last join(): every group made after it (subgroup) waits at most this long. A group
# made by torch's new_group without a timeout waits torch's default, 30 minutes for gloo, whatever the
# job asked: on Windows, where gloo sees no error when a peer process dies (only the timeout ends the
# wait), a crashed rank then held every other rank of the job for 30 minutes (tests/test_multinode.py).
_GROUP_TIMEOUT: Optional[datetime.timedelta] = None
_STARTED_KEY = "truestar/job_started"
_ATTEMPT_KEY = "truestar/attempt"       # rank 0's TRUESTAR_RESTART, set as it opens the store
_BEAT_S = 1.0           # a rank's heartbeat period (rendezvous reads it to tell a slow rank from a dead one)
# A waiting rank looks at the others' heartbeats every _BEAT_S (its loop sleeps 50 ms between looks);
# a look this much later than the one before means this rank itself did not run in between (_Beats).
_LOOK_LATE_S = 3 * _BEAT_S
_heartbeat = None
# A rank alive by its heartbeat whose progress count (truestar.progress: kernels compiled, programs
# called, meetings reached) stands still this long while the others wait for it at a meeting is taken
# as hung. Long enough for any one kernel compile or first call check; TRUESTAR_HANG_TIMEOUT
# (seconds) sets it.
HANG_S = 1800.0


def hang_timeout() -> float:
    """TRUESTAR_HANG_TIMEOUT in seconds when set to a positive number, else HANG_S."""
    try:
        v = float(os.environ.get("TRUESTAR_HANG_TIMEOUT", ""))
    except ValueError:
        return HANG_S
    return v if v > 0 else HANG_S


def meet_first_step(comm, owner, what: str) -> None:
    """Every rank of ``comm`` meets the others (``DeviceComm.rendezvous``, up to the first call wait,
    ``fitting.FIRST_CALL_WAIT_S``) before the first collective of ``owner``'s first step, once per
    owner and communicator. Ranks reach their first step at different times (a cold compile or a
    long load on one node); without the meeting the first collective waits under the job's
    collective timeout, meant for steady steps. Every parallel step calls it: data parallel
    (fitting.Step), pipeline (PipelineStep), layer sharded (LayerShardStep) and tensor parallel
    (tree.run_step), a review finding. A dead rank fails the meeting within the job timeout, a hung one
    within ``hang_timeout()``. Communicators without a store (simulated ranks) do not meet."""
    meet = getattr(comm, "rendezvous", None)
    if meet is None or getattr(comm, "world", 1) < 2:
        return
    met = owner.__dict__.setdefault("_truestar_first_step_met", set())
    if id(comm) in met:
        return
    met.add(id(comm))
    from ..fitting import FIRST_CALL_WAIT_S

    meet(f"the first step's start ({what})", FIRST_CALL_WAIT_S)


def _restart() -> Optional[int]:
    try:
        return int(os.environ["TRUESTAR_RESTART"])
    except (KeyError, ValueError):
        return None


def _same_attempt(store) -> bool:
    """False when the store's rank 0 belongs to another attempt of the job than this rank (both run
    under ``truestar launch``): a node that crashed before it claimed anything in the old attempt's
    store and restarted must not complete that old group (a review's node claim covers only a
    node whose ranks claimed before the crash). A store not marked yet is not joined either: rank 0
    marks it as it opens it, so a retry sees the mark."""
    mine = _restart()
    if mine is None:
        return True
    if not store.check([_ATTEMPT_KEY]):
        return False
    got = store.get(_ATTEMPT_KEY)
    got = got.decode() if isinstance(got, bytes) else str(got)
    return got in ("", str(mine))


def _node_attempt(rank: int) -> Optional[Tuple[int, int]]:
    """(node rank, attempt) of this rank from the variables ``truestar launch`` sets, or None."""
    try:
        local_world = int(os.environ["TRUESTAR_LOCAL_WORLD"])
        attempt = int(os.environ["TRUESTAR_RESTART"])
    except (KeyError, ValueError):
        return None
    return (rank // local_world, attempt) if local_world > 0 else None


def _claim_node_attempt(store, rank: int) -> bool:
    """Record this rank's (node, attempt) in the store; False when another attempt of this node is
    already recorded there, which makes the store an older attempt's (an attempt that crashed
    DURING rendezvous never got the started mark, and a restarted rank of that node must not complete
    the old group with its own old peers' keys)."""
    na = _node_attempt(rank)
    if na is None:
        return True
    node, attempt = na
    got = store.compare_set(f"truestar/node_attempt/{node}", "", str(attempt))
    return (got.decode() if isinstance(got, bytes) else str(got)) == str(attempt)


class _Heartbeat:
    """A daemon thread that adds 1 to ``truestar/beat/<rank>`` in the job's store every _BEAT_S seconds,
    so a rank waiting in ``DeviceComm.rendezvous`` with a long timeout can tell a peer that is still
    working (a cold compile, a long first call check) from one that died: a dead peer's count stops.
    It also publishes this process's progress count (truestar.progress) in ``truestar/progress/<rank>``:
    the thread beats while the main thread hangs, the progress count does not move."""

    def __init__(self, store, rank: int) -> None:
        import threading

        self.store, self.key = store, f"truestar/beat/{rank}"
        self.pkey, self.sent = f"truestar/progress/{rank}", None
        self.stop = threading.Event()
        self.store.add(self.key, 1)
        self._publish()
        self.thread = threading.Thread(target=self._run, name=f"truestar-heartbeat-{rank}", daemon=True)
        self.thread.start()

    def _publish(self) -> None:
        from .. import progress

        n = progress.done()
        if n != self.sent:
            self.store.set(self.pkey, str(n))
            self.sent = n

    def _run(self) -> None:
        while not self.stop.wait(_BEAT_S):
            try:
                self.store.add(self.key, 1)
                self._publish()
            except Exception:  # noqa: BLE001 - the store is gone (rank 0 ended): nothing to beat for
                return


def _start_heartbeat(rank: int) -> None:
    global _heartbeat
    import torch.distributed as dist

    _stop_heartbeat()
    try:
        store = dist.distributed_c10d._get_default_store()
    except Exception:  # noqa: BLE001
        return
    _heartbeat = _Heartbeat(store, rank)


def _stop_heartbeat() -> None:
    global _heartbeat
    if _heartbeat is not None:
        _heartbeat.stop.set()
        _heartbeat = None


def subgroup(ranks: Sequence[int], timeout: Optional[float] = None):
    """``torch.distributed.new_group(ranks)`` with the job's timeout (``timeout`` seconds, else the
    one the last ``join`` used), so a collective on the group never waits longer than the job's own
    collectives do. Collective: every rank calls it in the same order.

    Args:
        ranks: the global ranks of the group.
        timeout: seconds a collective on the group may wait; None takes the last `join`'s timeout.
    """
    import torch.distributed as dist

    t = datetime.timedelta(seconds=timeout) if timeout is not None else _GROUP_TIMEOUT
    return dist.new_group(list(ranks), timeout=t) if t is not None else dist.new_group(list(ranks))


def _tcp_address(init_method: str) -> Tuple[str, int]:
    rest = init_method[len("tcp://"):]
    host, _, port = rest.rpartition(":")
    return host.strip("[]"), int(port)


def _fresh_job_store(rank: int, world: int, init_method: str, timeout: float):
    """The key value store of this attempt of the job at ``init_method``. Rank 0 serves it; another
    rank connects to it, and when the store it reached belongs to a job that already started (rank 0
    marks it right after the group forms), that store is a previous attempt's whose rank 0 is still
    alive, waiting for a peer that crashed: the rank lets it go and connects again until rank 0 of
    the new attempt serves the address. Without this, ranks a launcher restarted at once joined the
    old attempt's store and its stale keys, and both attempts waited on each other (seen on Windows,
    where the old ranks live until their timeout). Waits at most twice ``timeout``: the old ranks end
    within one timeout, and then the new rank 0 has one more.

    Each rank also records its node's attempt (``TRUESTAR_RESTART``, node = rank // ``TRUESTAR_LOCAL_WORLD``)
    and lets go of a store where its node holds another attempt: one that crashed during the rendezvous
    itself, before the started mark. Rank 0 marks the store with its attempt as it opens it, and a rank
    of another attempt lets go of it too: a node that crashed before claiming anything there."""
    from torch.distributed import TCPStore

    host, port = _tcp_address(init_method)
    # what torch's own tcp:// rendezvous picks: libuv where torch has it (not in its Windows builds)
    libuv = os.environ.get("USE_LIBUV", "0" if sys.platform == "win32" else "1") == "1"
    if rank == 0:
        store = TCPStore(host, port, world, True, datetime.timedelta(seconds=timeout), wait_for_workers=False,
                         multi_tenant=True, use_libuv=libuv)
        mine = _restart()
        store.set(_ATTEMPT_KEY, "" if mine is None else str(mine))     # whose attempt this store is
        _claim_node_attempt(store, rank)        # a fresh store: rank 0 records its node's attempt first
        return store
    end = time.monotonic() + 2.0 * timeout
    while True:
        left = end - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"only a store of an earlier attempt of this job answered at {host}:{port} "
                               f"within {2.0 * timeout:.0f} s")
        store = TCPStore(host, port, world, False, datetime.timedelta(seconds=max(left, 1.0)),
                         wait_for_workers=False, use_libuv=libuv)
        if not store.check([_STARTED_KEY]) and _same_attempt(store) and _claim_node_attempt(store, rank):
            return store
        del store
        time.sleep(min(0.5, max(0.0, end - time.monotonic())))


class ProcessGroupEnvError(ValueError):
    """The environment does not describe a rank of a job (TS828); every problem is named at once.

    Args:
        message: the error text, listing every missing or unusable variable.
    """


def env_rank(env: Optional[Dict[str, str]] = None) -> Tuple[int, int, str, int]:
    """(rank, world, init method, local rank) of this process from the environment a launcher sets on
    every node of a job:

    * `TRUESTAR_MASTER=host:port`, or `MASTER_ADDR` and `MASTER_PORT`: where rank 0 listens;
    * `TRUESTAR_RANK` or `RANK`: this process's rank, 0 to world - 1;
    * `TRUESTAR_WORLD` or `WORLD_SIZE`: the number of processes of the job;
    * `LOCAL_RANK` (optional): this process's index on its own node, which picks its GPU.

    The TRUESTAR names win when both are set. Raises ProcessGroupEnvError (TS828) listing every
    variable that is missing or not usable, before any socket is opened, so a rank with a bad
    environment fails at once instead of timing out in the rendezvous.

    Args:
        env: the variables to read; None reads os.environ.

    Returns:
        (rank, world, "tcp://host:port", local rank); an IPv6 host is put in brackets.
    """
    env = os.environ if env is None else env
    bad: List[str] = []

    def number(names, what, lo, hi=None):
        for n in names:
            v = env.get(n)
            if v is None or v == "":
                continue
            try:
                k = int(v)
            except ValueError:
                bad.append(f"{n}={v!r} is not an integer ({what})")
                return None
            if k < lo or (hi is not None and k > hi):
                bad.append(f"{n}={k} is out of range ({what}: {lo} to {hi if hi is not None else 'any'})")
                return None
            return k
        bad.append(f"{' or '.join(names)} is not set ({what})")
        return None

    world = number(("TRUESTAR_WORLD", "WORLD_SIZE"), "the number of processes", 1)
    rank = number(("TRUESTAR_RANK", "RANK"), "this process's rank", 0, None if world is None else world - 1)
    host, port = None, None
    master = env.get("TRUESTAR_MASTER")
    if master:
        host, sep, ptxt = master.rpartition(":")
        if not sep or not host:
            bad.append(f"TRUESTAR_MASTER={master!r} is not host:port")
        else:
            try:
                port = int(ptxt)
                if not 1 <= port <= 65535:
                    bad.append(f"TRUESTAR_MASTER={master!r}: port {port} is not 1 to 65535")
            except ValueError:
                bad.append(f"TRUESTAR_MASTER={master!r}: the port is not an integer")
    else:
        host = env.get("MASTER_ADDR") or None
        if host is None:
            bad.append("TRUESTAR_MASTER (host:port) or MASTER_ADDR is not set (where rank 0 listens)")
        port = number(("MASTER_PORT",), "rank 0's port", 1, 65535)
    local = 0
    if env.get("LOCAL_RANK"):
        try:
            local = int(env["LOCAL_RANK"])
            if local < 0:
                bad.append(f"LOCAL_RANK={local} is negative")
        except ValueError:
            bad.append(f"LOCAL_RANK={env['LOCAL_RANK']!r} is not an integer")
    if bad:
        raise ProcessGroupEnvError("TS828: the environment does not describe a rank of a job: " + "; ".join(bad))
    h = host.strip("[]")
    return rank, world, f"tcp://{'[' + h + ']' if ':' in h else h}:{port}", local   # an IPv6 literal in brackets


def join_from_env(*, device: str = "cpu", backend: str = "auto", timeout: float = 120.0, order: str = "fixed",
                  pipeline: bool = False, env: Optional[Dict[str, str]] = None) -> "DeviceComm":
    """Join the job the environment describes (`env_rank`) and return this rank's communicator with the
    group of all ranks (and, with `pipeline=True`, the groups of neighbouring ranks). The same line on
    every process of every node. `device="cuda"` takes GPU `LOCAL_RANK` of this node (0 without it).

    Args:
        device: "cpu", "cuda" (GPU LOCAL_RANK) or "cuda:N".
        backend: "auto", "nccl" or "gloo".
        timeout: seconds the rendezvous and every collective may wait.
        order: "fixed" (rank order sums, bitwise the same on every rank) or "native" (the backend's all reduce).
        pipeline: True creates the groups of `make_pipeline_groups(world)` instead of only the group of all ranks.
        env: the variables to read; None reads os.environ.

    Returns:
        This rank's DeviceComm, with its RankInfo as `.info`.
    """
    rank, world, init, local = env_rank(env)
    if device == "cuda":
        device = f"cuda:{local}"
    info = join(rank, world, init, device=device, backend=backend, timeout=timeout)
    if pipeline:
        groups = make_pipeline_groups(world)
    else:
        g = tuple(range(world))
        groups = {g: subgroup(g) if world > 1 else None}
    comm = DeviceComm(rank, world, info.device, info.backend, groups, order=order)
    comm.info = info
    return comm


def make_groups(layout) -> Dict[Tuple[int, ...], object]:
    """Every tp group and every dp group, created in the same order on every rank (new_group is
    collective). A group of one rank needs no process group.

    Args:
        layout: an object with integer `tp` and `dp` (a parallel layout); rank = d * tp + t.

    Returns:
        A dict from each group's tuple of ranks to its process group (None for a group of one rank).
    """
    groups: Dict[Tuple[int, ...], object] = {}
    for d in range(layout.dp):
        g = tuple(d * layout.tp + j for j in range(layout.tp))
        groups[g] = subgroup(g) if len(g) > 1 else None
    for t in range(layout.tp):
        g = tuple(i * layout.tp + t for i in range(layout.dp))
        if g not in groups:
            groups[g] = subgroup(g) if len(g) > 1 else None
    return groups


_WIRE_DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.bool]


def pipeline_group_list(world: int, stages: Optional[int] = None) -> List[Tuple[int, ...]]:
    """The rank groups a pipeline step uses, in one order: all ranks; then per pipeline (replica d:
    ranks d * stages + s) its ranks and every pair of neighbours in it; then per stage the ranks of its
    replicas. Without `stages` there is one pipeline of `world` stages."""
    S = int(stages or world)
    if S < 1 or world % S:
        raise ValueError(f"[TS1819] {world} ranks do not split into pipelines of {S} stages")
    D = world // S
    out: List[Tuple[int, ...]] = [tuple(range(world))]
    for d in range(D):
        members = [d * S + s for s in range(S)]
        out.append(tuple(members))
        out += [(members[s], members[s + 1]) for s in range(S - 1)]
    for s in range(S):
        out.append(tuple(d * S + s for d in range(D)))
    return list(dict.fromkeys(out))


def make_pipeline_groups(world: int, stages: Optional[int] = None) -> Dict[Tuple[int, ...], object]:
    """The process group of every group in `pipeline_group_list(world, stages)`, created in the same
    order on every rank (new_group is collective). A group of one rank needs no process group.

    Args:
        world: the number of ranks.
        stages: the stages per pipeline; None gives one pipeline of `world` stages. Raises ValueError (TS1819)
            when `world` is not a multiple of it.

    Returns:
        A dict from each group's tuple of ranks to its process group (None for a group of one rank).
    """
    return {g: (subgroup(g) if len(g) > 1 else None) for g in pipeline_group_list(world, stages)}


class GroupView:
    """The communicator of a subset of ranks of `comm` (one pipeline, one stage's replicas): rank and
    world are the position in `members` and its length, and every group, source and destination is
    given in those positions and passed on as the ranks of `comm`. The collectives are `comm`'s own,
    so their order of additions is the same. Its log is the log of `comm`."""

    def __init__(self, comm, members: Sequence[int]) -> None:
        members = tuple(int(m) for m in members)
        if comm.rank not in members:
            raise ValueError(f"[TS1819] rank {comm.rank} is not in the group {members}")
        self.base, self.members = comm, members
        self.rank, self.world = members.index(comm.rank), len(members)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _g(self, group: Sequence[int]) -> Tuple[int, ...]:
        return tuple(self.members[i] for i in group)

    def all_reduce(self, t, group, purpose):
        return self.base.all_reduce(t, self._g(group), purpose)

    def all_gather(self, t, group, dim, purpose):
        return self.base.all_gather(t, self._g(group), dim, purpose)

    def reduce_scatter(self, t, group, dim, purpose):
        return self.base.reduce_scatter(t, self._g(group), dim, purpose)

    def all_reduce_start(self, t, group, purpose, **kw):
        return self.base.all_reduce_start(t, self._g(group), purpose, **kw)

    def all_reduce_maximum(self, t, group, purpose):
        """`comm`'s elementwise maximum over the ranks at these positions of the view."""
        return self.base.all_reduce_maximum(t, self._g(group), purpose)

    def all_gather_start(self, t, group, dim, purpose):
        return self.base.all_gather_start(t, self._g(group), dim, purpose)

    def broadcast(self, t, src, group, purpose):
        """`comm`'s broadcast from the rank at position `src` of the view."""
        return self.base.broadcast(t, self.members[src], self._g(group), purpose)

    def rendezvous(self, purpose, timeout, members=None, refusal=None):
        return self.base.rendezvous(purpose, timeout, self._g(members if members is not None else
                                                                tuple(range(self.world))), refusal)

    def send(self, t, dst, purpose):
        return self.base.send(t, self.members[dst], purpose)

    def recv(self, src, purpose):
        return self.base.recv(self.members[src], purpose)


class Pending:
    """An asynchronous bucket reduction; `wait()` returns the reduced tensor on the caller's device.

    Made by `DeviceComm.all_reduce_start`, not by user code.

    Args:
        comm: the DeviceComm that started the reduction.
        work: the torch.distributed work handle to wait on, or None.
        out: the tensor that holds the result once the work is done.
        parts: the gathered per rank tensors to add in rank order on wait, or None when `out` is the sum.
        device: the device the result is returned on.
        stream: the CUDA side stream the reduction ran on, or None.
        into: a donated caller tensor the sum is copied back into, or None.
    """

    def __init__(self, comm: "DeviceComm", work, out: torch.Tensor, parts: Optional[List[torch.Tensor]],
                 device: torch.device, stream=None, into: Optional[torch.Tensor] = None) -> None:
        self.comm, self.work, self.out, self.parts, self.device = comm, work, out, parts, device
        self.stream = stream
        self.into = into    # a donated tensor off the wire device: the sum is written back over it

    def wait(self) -> torch.Tensor:
        """Wait for the reduction and return the sum (in `into` when one was donated, else on `device`)."""
        if self.work is not None:
            self.work.wait()
        if self.stream is not None:
            cur = torch.cuda.current_stream(self.out.device)
            cur.wait_stream(self.stream)
            self.out.record_stream(cur)
        if self.parts is not None:
            res = self.comm._fold(self.parts)
        else:
            res = self.out
        if self.into is not None:
            # a donated bucket staged through the host (gloo with GPU tensors): the sum goes back into the
            # caller's buffer instead of a second device tensor of the bucket's size
            self.into.copy_(res)
            return self.into
        return res.to(self.device, non_blocking=False)


class Gathering:
    """A started ``all_gather``; ``wait()`` returns the gathered tensor on the caller's device."""

    def __init__(self, work, bufs, dim: int, device) -> None:
        self.work, self.bufs, self.dim, self.device = work, bufs, dim, device

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return torch.cat(self.bufs, dim=self.dim).to(self.device)


class _Beats:
    """The heartbeat and progress counts of a rendezvous's other members, read while a rank waits there.
    A member whose heartbeat has not moved for the job timeout (the last join's, at least 10 s) is
    taken as dead: its process ended or stopped as a whole. A member whose heartbeat moves but whose
    progress count (truestar.progress) has stood still for ``hang_timeout()`` and that has not reached
    the meeting is taken as hung: alive, but its main thread does no work. A member that
    never started a heartbeat (no key) is never judged, so the long timeout alone applies to it.

    Only time this rank spent watching counts as silence. A rank looks every _BEAT_S; when a look
    comes more than _LOOK_LATE_S after the one before, this rank itself did not run in between (the
    host stalled it as a whole: memory reclaim on a box out of memory, a stopped or suspended
    machine), and the others on that host most likely did not run either. A heartbeat that did not
    move while nobody ran says nothing about its rank, so the gap past one look period is taken off
    every member's quiet and still clocks. Before, a host stall longer than the job timeout made the
    first look after it judge a live rank dead (TS1821 "no heartbeat for 16 s" and "for 57 s" with a
    10 s job timeout, tests/test_first_step_meeting.py on the shared CPU test box: a rank that kept
    looking every second would have spoken at 11 s)."""

    def __init__(self, store, members: Sequence[int], me: int, base: str) -> None:
        self.store, self.base = store, base
        self.limit = max(10.0, _GROUP_TIMEOUT.total_seconds() if _GROUP_TIMEOUT is not None else 120.0)
        self.hang = hang_timeout()
        self.others = [m for m in members if m != me]
        self.seen: Dict[int, Tuple[int, float]] = {}
        self.moved: Dict[int, Tuple[bytes, float]] = {}
        self.next = 0.0
        self.looked: Optional[float] = None

    def _unwatched(self, now: float) -> None:
        """Take the part of the gap since the last look that this rank did not watch off every clock."""
        if self.looked is not None and now - self.looked > _LOOK_LATE_S:
            lost = now - self.looked - _BEAT_S
            self.seen = {m: (n, t + lost) for m, (n, t) in self.seen.items()}
            self.moved = {m: (p, t + lost) for m, (p, t) in self.moved.items()}
        self.looked = now

    def silent(self) -> Optional[Tuple[int, float, str]]:
        """(rank, seconds, "dead" or "hung") of the first member judged so, else None. The seconds
        count only time this rank was watching (the class docstring)."""
        now = time.monotonic()
        if now < self.next:
            return None
        self.next = now + _BEAT_S
        self._unwatched(now)
        for m in self.others:
            key = f"truestar/beat/{m}"
            if not self.store.check([key]):
                continue
            n = self.store.add(key, 0)
            last = self.seen.get(m)
            if last is None or last[0] != n:
                self.seen[m] = (n, now)
            elif now - last[1] > self.limit:
                return m, now - last[1], "dead"
            pkey = f"truestar/progress/{m}"
            if self.store.check([f"{self.base}/at/{m}"]) or not self.store.check([pkey]):
                self.moved.pop(m, None)         # it is here (waiting is no work), or it publishes nothing
                continue
            p = self.store.get(pkey)
            prev = self.moved.get(m)
            if prev is None or prev[0] != p:
                self.moved[m] = (p, now)
            elif now - prev[1] > self.hang:
                return m, now - prev[1], "hung"
        return None


class DeviceComm(Comm):
    """The communicator of one real rank: the collectives of comm.py over torch.distributed process groups.

    Every collective is logged in ``log`` with its purpose. With gloo every tensor goes over the wire
    on the CPU (``staged`` is True for a CUDA device). Usually made by `join_from_env`.

    Args:
        rank: this process's rank.
        world: the number of ranks.
        device: this rank's torch device string; results are returned there.
        backend: the process group backend, "nccl" or "gloo".
        groups: a dict from each group's tuple of global ranks to its process group (None for one rank),
            as `make_groups` or `make_pipeline_groups` returns.
        order: "fixed" (rank order sums, bitwise the same on every rank) or "native" (the backend's
            all reduce); anything else raises ValueError (TS1819).
        fixed_algo: "scatter" or "gather", the two ways to the fixed order sum (see the module docstring).
        pair_native: with order "fixed", use the backend's all reduce for a group of two ranks on float32,
            float64 and integer tensors, which gives the same bits.
    """

    def __init__(self, rank: int, world: int, device: str, backend: str, groups: Dict[Tuple[int, ...], object],
                 order: str = "fixed", fixed_algo: str = "scatter", pair_native: bool = True) -> None:
        super().__init__()
        if order not in ("fixed", "native"):
            raise ValueError(f"[TS1819] order {order!r}: fixed or native")
        if fixed_algo not in ("scatter", "gather"):
            raise ValueError(f"[TS1819] fixed_algo {fixed_algo!r}: scatter or gather")
        self.rank, self.world, self.groups, self.order, self.backend = rank, world, groups, order, backend
        self.fixed_algo = fixed_algo
        self.pair_native = bool(pair_native)
        self._side = None
        self.device = torch.device(device)
        self.staged = backend == "gloo" and self.device.type == "cuda"
        self.wire = torch.device("cpu") if (backend == "gloo") else self.device

    def _pg(self, group: Sequence[int]):
        return self.groups[tuple(group)]

    def _on_wire(self, t: torch.Tensor) -> torch.Tensor:
        return t.detach().to(self.wire).contiguous().clone()

    @staticmethod
    def _fold(parts: List[torch.Tensor]) -> torch.Tensor:
        acc = parts[0].clone()
        for p in parts[1:]:
            acc = acc + p
        return acc

    def _fixed_scatter(self, x: torch.Tensor, group: Sequence[int]) -> torch.Tensor:
        """Rank order sum of `x` over `group`: all to all, a fold of this rank's piece, all gather.

        Element e lands in piece e // c (c = ceil(numel / n)); member j of the group receives piece j
        of every member in group order and adds them left to right, the same additions the gather fold
        makes for that element, so both give the same bits. A tail that does not fill the last piece
        is padded with zeros and cut off again (the padded entries are never read)."""
        import torch.distributed as dist

        n, pg = len(group), self._pg(group)
        flat = x.reshape(-1)
        size = flat.numel()
        c = -(-size // n)
        if c * n != size:
            flat = torch.cat([flat, flat.new_zeros(c * n - size)])
        recv = torch.empty_like(flat)
        dist.all_to_all_single(recv, flat, group=pg)
        rows = recv.view(n, c)
        mine = rows[0] + rows[1]
        for j in range(2, n):
            mine = mine + rows[j]
        out = torch.empty_like(flat)
        dist.all_gather_into_tensor(out, mine, group=pg)
        return (out[:size] if c * n != size else out).view(x.shape)

    def _pair(self, group: Sequence[int], t: torch.Tensor) -> bool:
        """The fixed order sum over two ranks done by the backend's own all reduce (``pair_native``,
        default on). With two members every entry of the sum is one addition of the two ranks' values,
        a + b on one rank and b + a on the other at worst; IEEE addition is commutative, so every
        algorithm the backend may pick gives the rank order sum's bits. That holds for float32,
        float64 and integers; 16 bit floats keep the fixed path (a backend may add them in another
        precision). One in place collective instead of an all to all, a fold and an all gather."""
        return (self.pair_native and self.order == "fixed" and len(group) == 2
                and (t.dtype in (torch.float32, torch.float64)
                     or not (t.is_floating_point() or t.is_complex() or t.dtype == torch.bool)))

    def rendezvous(self, purpose: str, timeout: float, members: Optional[Sequence[int]] = None,
                   refusal: Optional[Tuple[str, str]] = None) -> Optional[Tuple[int, str, str]]:
        """Wait until every rank of ``members`` (default all) reaches this call, through the process
        group's key value store, with ``timeout`` seconds instead of the collectives' timeout. The
        data parallel step meets here after a call that ran a first call check, before its next
        collective: one rank's float64 check can take far longer than another's (one on the GPU,
        one on the CPU), and NCCL's watchdog would end a collective that waited that long (600 s by
        default; a 124M GPT step on 2 x T4, 2026-11-29). Every member must call it in the same order.

        The meeting carries a verdict. ``refusal``: (code, message) when this rank's call raised; it
        is posted and this rank returns at once. A rank that waits returns the first posted refusal,
        (rank, code, message), as soon as it is posted, or None when every member arrived without one.
        Raises RuntimeError (TS1821) on the timeout, or when a member is judged dead or hung by its heartbeat.

        Args:
            purpose: what the meeting is for, named in the errors.
            timeout: seconds to wait for every member.
            members: the global ranks that meet; None means all ranks.
            refusal: (TS code, message) when this rank's call raised, else None.
        """
        import torch.distributed as dist

        members = tuple(range(self.world)) if members is None else tuple(members)
        if len(members) < 2:
            return None
        # one count per member set: a rank that meets two different sets (a middle pipeline stage
        # meets the stage before it and the stage after it) keeps each set's count equal on its members
        counts = self.__dict__.setdefault("_rdv_by", {})
        counts[members] = n = counts.get(members, 0) + 1
        try:
            store = dist.distributed_c10d._get_default_store()
        except Exception:  # noqa: BLE001 (no store: a barrier of the group, no verdict)
            store = None
        if store is None:
            if refusal is None:
                dist.barrier(group=self._pg(members))
            return None
        base = "truestar/rdv/" + ",".join(map(str, members)) + f"/{n}"
        from .. import progress

        progress.tick()                         # reaching a meeting is progress
        store.set(f"{base}/at/{self.rank}", "1")
        if refusal is not None:
            store.set(base + "/refused", "\x1f".join([str(self.rank), refusal[0], refusal[1][:2000]]))
            store.add(base, 1)
            return None
        store.add(base, 1)
        t0 = time.time()
        beats = _Beats(store, members, self.rank, base)
        while True:
            if store.check([base + "/refused"]):
                r, code, msg = store.get(base + "/refused").decode("utf-8", "replace").split("\x1f", 2)
                return int(r), code, msg
            if store.add(base, 0) >= len(members):
                if store.check([base + "/refused"]):
                    continue
                return None
            if time.time() - t0 > timeout:
                raise RuntimeError(f"[TS1821] rank {self.rank}: the other ranks did not reach '{purpose}' within {timeout:.0f} s")
            dead = beats.silent()
            if dead is not None:
                r, quiet, how = dead
                if how == "dead":
                    raise RuntimeError(f"[TS1821] rank {self.rank}: rank {r} stopped answering while the others waited "
                                       f"at '{purpose}' (no heartbeat for {quiet:.0f} s; the job timeout is "
                                       f"{beats.limit:.0f} s): its process ended or stopped as a whole, so the job "
                                       "cannot go on")
                raise RuntimeError(f"[TS1821] rank {self.rank}: rank {r} is alive but hangs: while the others waited "
                                   f"at '{purpose}' its heartbeat went on but it compiled no kernel, called no "
                                   f"program and reached no meeting for {quiet:.0f} s (TRUESTAR_HANG_TIMEOUT, now "
                                   f"{beats.hang:.0f} s), so the job cannot go on. A hang this check cannot see "
                                   "(inside one call, or past the first step) ends with truestar launch "
                                   "--attempt-timeout")
            time.sleep(0.005 if time.time() - t0 < 1.0 else 0.05)

    def _side_stream(self):
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        return self._side

    def _note(self, op, purpose, group, t):
        super()._note(op + (" (staged through the host)" if self.staged else ""), purpose, group, t)

    def all_reduce(self, t, group, purpose):
        """The sum of `t` over the ranks of `group`, in the order `order` selects, on `t`'s device.

        Args:
            t: this rank's tensor; it is not modified.
            group: the global ranks taking part, a key of `groups`; this rank among them.
            purpose: what the sum is for, recorded in the log.
        """
        import torch.distributed as dist

        self._note("all_reduce", purpose, group, t)
        if self._pair(group, t):
            x = self._on_wire(t)
            dist.all_reduce(x, group=self._pg(group))
            return x.to(t.device)
        if len(group) > 1 and self.order == "fixed" and self.fixed_algo == "scatter":
            # reads its input only, so no defensive copy
            return self._fixed_scatter(t.detach().to(self.wire).contiguous(), group).to(t.device)
        x = self._on_wire(t)
        if len(group) > 1:
            if self.order == "fixed":
                bufs = [torch.empty_like(x) for _ in group]
                dist.all_gather(bufs, x, group=self._pg(group))
                x = self._fold(bufs)
            else:
                dist.all_reduce(x, group=self._pg(group))
        return x.to(t.device)

    def all_reduce_maximum(self, t, group, purpose):
        """Elementwise maximum with the backend's own MAX (exact, so any algorithm gives the same bits;
        the anchor of the order free all reduce, gridsum.py).

        Args:
            t: this rank's tensor; every rank's must have the same shape and dtype.
            group: the global ranks taking part, a key of `groups`.
            purpose: what the maximum is for, recorded in the log.
        """
        import torch.distributed as dist

        self._note("all_reduce_maximum", purpose, group, t)
        x = self._on_wire(t)
        if len(group) > 1:
            dist.all_reduce(x, op=dist.ReduceOp.MAX, group=self._pg(group))
        return x.to(t.device)

    def all_gather(self, t, group, dim, purpose):
        """Every rank's `t` of `group`, concatenated along `dim` in group order, on `t`'s device.

        Args:
            t: this rank's tensor; every rank's must have the same shape.
            group: the global ranks taking part, a key of `groups`.
            dim: the dimension to concatenate along.
            purpose: what the gather is for, recorded in the log.
        """
        import torch.distributed as dist

        self._note("all_gather", purpose, group, t)
        x = self._on_wire(t)
        if len(group) == 1:
            return x.to(t.device)
        bufs = [torch.empty_like(x) for _ in group]
        dist.all_gather(bufs, x, group=self._pg(group))
        return torch.cat(bufs, dim=dim).to(t.device)

    def broadcast(self, t, src, group, purpose):
        """Rank `src`'s `t` on every member of `group` with the backend's broadcast (`src` is a rank of
        the world, as in `group`); the others pass a buffer of the same shape and dtype. Moves bytes
        only (the bytes only all reduce, bytesreduce.py).

        Args:
            t: the tensor to send on rank `src`, a buffer of the same shape and dtype elsewhere.
            src: the sending rank, a rank of the world.
            group: the global ranks taking part, a key of `groups`.
            purpose: what the broadcast is for, recorded in the log.
        """
        import torch.distributed as dist

        self._note("broadcast", purpose, group, t)
        x = self._on_wire(t)
        if len(group) > 1:
            dist.broadcast(x, src=src, group=self._pg(group))
        return x.to(t.device)

    def all_gather_start(self, t, group, dim, purpose) -> "Gathering":
        """``all_gather`` without waiting: ``wait()`` returns what ``all_gather`` returns. A small
        collective a step needs only later (the equal shards check of the data parallel step) then
        runs while the step launches its forward and backward passes, instead of holding the host
        before the first launch.

        Args:
            t: this rank's tensor; every rank's must have the same shape.
            group: the global ranks taking part, a key of `groups`.
            dim: the dimension to concatenate along.
            purpose: what the gather is for, recorded in the log.

        Returns:
            A Gathering.
        """
        import torch.distributed as dist

        self._note("all_gather (async)", purpose, group, t)
        x = self._on_wire(t)
        if len(group) == 1:
            return Gathering(None, [x], dim, t.device)
        bufs = [torch.empty_like(x) for _ in group]
        work = dist.all_gather(bufs, x, group=self._pg(group), async_op=True)
        return Gathering(work, bufs, dim, t.device)

    def reduce_scatter(self, t, group, dim, purpose):
        """This rank's chunk along `dim` of the sum of `t` over `group`: chunk i of the sum goes to the
        i-th rank of the group. The sum has the bits of `all_reduce` with the same settings.

        Args:
            t: this rank's tensor; its size along `dim` must split evenly over the group.
            group: the global ranks taking part, a key of `groups`.
            dim: the dimension to split.
            purpose: what the reduction is for, recorded in the log.
        """
        import torch.distributed as dist

        n = len(group)
        idx = list(group).index(self.rank)
        check_even_split(t, group, dim, purpose)
        if n == 1:
            self._note("reduce_scatter", purpose, group, t)
            return t.detach().clone()
        if self._pair(group, t) and self.backend == "nccl":
            self._note("reduce_scatter", purpose, group, t)
            x = t.detach().movedim(dim, 0).contiguous().to(self.wire)
            out = torch.empty((x.shape[0] // n,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
            dist.reduce_scatter_tensor(out, x, group=self._pg(group))
            return out.movedim(0, dim).contiguous().to(t.device)
        if self.order == "fixed" and self.fixed_algo == "scatter":
            # the scatter half of the fixed sum: piece j of the flat tensor (dim moved first) is
            # chunk j along dim, so this rank's folded piece is its reduce scatter result
            import torch.distributed as dist

            self._note("reduce_scatter", purpose, group, t)
            x = t.detach().movedim(dim, 0).contiguous().to(self.wire)
            recv = torch.empty_like(x)
            dist.all_to_all_single(recv, x, group=self._pg(group))
            rows = recv.view(n, -1)
            mine = rows[0] + rows[1]
            for j in range(2, n):
                mine = mine + rows[j]
            mine = mine.view((x.shape[0] // n,) + tuple(x.shape[1:]))
            return mine.movedim(0, dim).contiguous().to(t.device)
        if self.order == "fixed" or self.backend != "nccl":
            # fixed: every rank sums all pieces in rank order; gloo has no reduce scatter of its own
            full = self.all_reduce(t, group, purpose)
            return full.chunk(n, dim=dim)[idx].contiguous()
        self._note("reduce_scatter", purpose, group, t)
        x = t.detach().movedim(dim, 0).contiguous().to(self.wire)
        out = torch.empty((x.shape[0] // n,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.reduce_scatter_tensor(out, x, group=self._pg(group))
        return out.movedim(0, dim).contiguous().to(t.device)

    def all_reduce_start(self, t: torch.Tensor, group: Sequence[int], purpose: str, *,
                         donate: bool = False) -> Pending:
        """Start the sum of `t` over `group` without waiting (a gradient bucket). `donate=True`: the
        caller hands `t` over (a bucket buffer it leaves alone until `wait()`), so a reduction on the
        wire device works on it directly instead of on a copy.

        Args:
            t: this rank's tensor.
            group: the global ranks taking part, a key of `groups`.
            purpose: what the sum is for, recorded in the log.
            donate: let the reduction work in `t`'s memory.

        Returns:
            A Pending whose `wait()` returns the sum.
        """
        import torch.distributed as dist

        self._note("all_reduce (async)", purpose, group, t)
        x = t.detach() if (donate and t.device == self.wire and t.is_contiguous()) else self._on_wire(t)
        into = t.detach() if (donate and t.device != self.wire and t.is_contiguous()) else None
        if len(group) == 1:
            return Pending(self, None, x, None, t.device, into=into)
        if self._pair(group, x):
            work = dist.all_reduce(x, group=self._pg(group), async_op=True)
            return Pending(self, work, x, None, t.device, into=into)
        if self.order == "fixed" and self.fixed_algo == "scatter":
            if x.device.type == "cuda":
                # all to all, fold and all gather on a side stream: the fold waits for the all to all
                # there, not on the stream the backward pass is still computing on
                side, cur = self._side_stream(), torch.cuda.current_stream(x.device)
                side.wait_stream(cur)
                with torch.cuda.stream(side):
                    res = self._fixed_scatter(x, group)
                x.record_stream(side)
                return Pending(self, None, res, None, t.device, stream=side)
            return Pending(self, None, self._fixed_scatter(x, group), None, t.device, into=into)
        if self.order == "fixed":
            bufs = [torch.empty_like(x) for _ in group]
            work = dist.all_gather(bufs, x, group=self._pg(group), async_op=True)
            return Pending(self, work, x, bufs, t.device, into=into)
        work = dist.all_reduce(x, group=self._pg(group), async_op=True)
        return Pending(self, work, x, None, t.device, into=into)

    def send(self, t: torch.Tensor, dst: int, purpose: str) -> None:
        """`t` to rank `dst`, which calls `recv(this rank, ...)` (pipeline stages, pipeline.py). Two
        broadcasts in the group of the two ranks (it must be in `groups`, see `make_pipeline_groups`): a
        header with the dtype and shape, then the values. A broadcast, because NCCL has no send; both
        ranks must reach the pair in the same order, which the pipeline schedule guarantees.
        Raises ValueError (TS1820) for more than 8 dims or a dtype outside float32, float64, float16,
        bfloat16, int64, int32 and bool.

        Args:
            t: the tensor to send.
            dst: the receiving global rank.
            purpose: what is sent, recorded in the log.
        """
        import torch.distributed as dist

        self._note("send", purpose, (self.rank, dst), t)
        pg = self._pg(tuple(sorted((self.rank, dst))))
        x = t.detach().to(self.wire).contiguous()
        if x.dim() > 8 or x.dtype not in _WIRE_DTYPES:
            raise ValueError(f"[TS1820] send: {x.dtype} with {x.dim()} dims is not supported ({purpose})")
        head = torch.tensor([_WIRE_DTYPES.index(x.dtype), x.dim()] + list(x.shape) + [0] * (8 - x.dim()),
                            dtype=torch.int64, device=self.wire)
        dist.broadcast(head, src=self.rank, group=pg)
        dist.broadcast(x, src=self.rank, group=pg)

    def recv(self, src: int, purpose: str) -> torch.Tensor:
        """The tensor rank `src` sends with `send(t, this rank, ...)`, on this rank's device.

        Args:
            src: the sending global rank.
            purpose: what is received, recorded in the log.
        """
        import torch.distributed as dist

        pg = self._pg(tuple(sorted((self.rank, src))))
        head = torch.zeros(10, dtype=torch.int64, device=self.wire)
        dist.broadcast(head, src=src, group=pg)
        h = [int(v) for v in head.tolist()]
        x = torch.empty(h[2:2 + h[1]], dtype=_WIRE_DTYPES[h[0]], device=self.wire)
        dist.broadcast(x, src=src, group=pg)
        self._note("recv", purpose, (src, self.rank), x)
        return x.to(self.device)

    def gather_objects(self, obj, dst: int = 0):
        """Every rank's picklable `obj` on rank `dst` (a list in rank order), None elsewhere.

        Collective over all ranks of the default group.

        Args:
            obj: this rank's picklable object.
            dst: the rank that receives the list.
        """
        import torch.distributed as dist

        out = [None] * self.world if self.rank == dst else None
        dist.gather_object(obj, out, dst=dst)
        return out

    def broadcast_object(self, obj, src: int = 0):
        """Rank `src`'s picklable `obj`, returned on every rank of the default group.

        Args:
            obj: the object to send on rank `src`; ignored on the other ranks.
            src: the sending rank.
        """
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=src)
        return box[0]


def leave() -> None:
    """Stop this rank's heartbeat and destroy the process group when one is initialized; errors are ignored."""
    import torch.distributed as dist

    _stop_heartbeat()
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass


def local_devices(world: int, device: str) -> List[str]:
    """One device per local rank: "cuda" gives cuda:0..world-1 and needs that many GPUs; "cpu" gives
    cpu for every rank.

    Args:
        world: the number of local ranks.
        device: "cpu" or "cuda"; too few GPUs, or no CUDA, raises DevicesUnavailable.
    """
    if device == "cpu":
        return ["cpu"] * world
    if not torch.cuda.is_available():
        raise DevicesUnavailable(f"{world} GPU ranks requested but CUDA is not available on this machine")
    n = torch.cuda.device_count()
    if n < world:
        raise DevicesUnavailable(f"{world} GPU ranks need {world} GPUs; this machine has {n} "
                                 f"({', '.join(torch.cuda.get_device_name(i) for i in range(n))}). Two ranks never "
                                 "share one GPU here, because that would not be a multi GPU run")
    return [f"cuda:{i}" for i in range(world)]


__all__ = ["DeviceComm", "Pending", "RankInfo", "RendezvousError", "DevicesUnavailable", "join", "leave",
           "make_groups", "make_pipeline_groups", "subgroup", "env_rank", "join_from_env", "ProcessGroupEnvError", "pick_backend", "free_port", "local_devices", "device_name"]
