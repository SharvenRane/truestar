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
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .comm import Comm, check_even_split


class RendezvousError(RuntimeError):
    """The ranks could not join (TS822): a port that does not answer, a firewall, a wrong address."""


class DevicesUnavailable(RuntimeError):
    """Fewer devices than ranks, or the requested backend is missing (TS821)."""


@dataclasses.dataclass
class RankInfo:
    rank: int
    world: int
    device: str
    backend: str
    device_name: str
    host: str

    def text(self) -> str:
        return f"rank {self.rank} on {self.host} {self.device} ({self.device_name}, {self.backend})"


def pick_backend(device: str, backend: str = "auto") -> str:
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
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(torch.device(device))
    return "cpu"


def free_port(host: str = "127.0.0.1") -> int:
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
    "cuda:N". A rendezvous that does not complete raises RendezvousError naming the address."""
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
    try:
        dist.init_process_group(be, init_method=init_method, rank=rank, world_size=world,
                                timeout=datetime.timedelta(seconds=timeout), **kw)
    except Exception as exc:  # noqa: BLE001 - every rendezvous failure is reported the same way
        raise RendezvousError(f"rank {rank} of {world} could not join {init_method} ({type(exc).__name__}: {exc}). "
                              "Check that rank 0's address is reachable from this machine and that its port is "
                              "open in the firewall; with gloo across machines, GLOO_SOCKET_IFNAME names the interface that reaches "
                              f"rank 0 (now {os.environ.get('GLOO_SOCKET_IFNAME') or 'unset'})") from None
    return RankInfo(rank, world, device, be, device_name(device), socket.gethostname())


class ProcessGroupEnvError(ValueError):
    """The environment does not describe a rank of a job (TS828); every problem is named at once."""


def env_rank(env: Optional[Dict[str, str]] = None) -> Tuple[int, int, str, int]:
    """(rank, world, init method, local rank) of this process from the environment a launcher sets on
    every node of a job:

    * `TRUESTAR_MASTER=host:port`, or `MASTER_ADDR` and `MASTER_PORT`: where rank 0 listens;
    * `TRUESTAR_RANK` or `RANK`: this process's rank, 0 to world - 1;
    * `TRUESTAR_WORLD` or `WORLD_SIZE`: the number of processes of the job;
    * `LOCAL_RANK` (optional): this process's index on its own node, which picks its GPU.

    The TRUESTAR names win when both are set. Raises ProcessGroupEnvError (TS828) listing every
    variable that is missing or not usable, before any socket is opened, so a rank with a bad
    environment fails at once instead of timing out in the rendezvous."""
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
    every process of every node. `device="cuda"` takes GPU `LOCAL_RANK` of this node (0 without it)."""
    rank, world, init, local = env_rank(env)
    if device == "cuda":
        device = f"cuda:{local}"
    info = join(rank, world, init, device=device, backend=backend, timeout=timeout)
    if pipeline:
        groups = make_pipeline_groups(world)
    else:
        import torch.distributed as dist

        g = tuple(range(world))
        groups = {g: dist.new_group(list(g)) if world > 1 else None}
    comm = DeviceComm(rank, world, info.device, info.backend, groups, order=order)
    comm.info = info
    return comm


def make_groups(layout) -> Dict[Tuple[int, ...], object]:
    """Every tp group and every dp group, created in the same order on every rank (new_group is
    collective). A group of one rank needs no process group."""
    import torch.distributed as dist

    groups: Dict[Tuple[int, ...], object] = {}
    for d in range(layout.dp):
        g = tuple(d * layout.tp + j for j in range(layout.tp))
        groups[g] = dist.new_group(list(g)) if len(g) > 1 else None
    for t in range(layout.tp):
        g = tuple(i * layout.tp + t for i in range(layout.dp))
        if g not in groups:
            groups[g] = dist.new_group(list(g)) if len(g) > 1 else None
    return groups


_WIRE_DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.bool]


def pipeline_group_list(world: int, stages: Optional[int] = None) -> List[Tuple[int, ...]]:
    """The rank groups a pipeline step uses, in one order: all ranks; then per pipeline (replica d:
    ranks d * stages + s) its ranks and every pair of neighbours in it; then per stage the ranks of its
    replicas. Without `stages` there is one pipeline of `world` stages."""
    S = int(stages or world)
    if S < 1 or world % S:
        raise ValueError(f"{world} ranks do not split into pipelines of {S} stages")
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
    order on every rank (new_group is collective). A group of one rank needs no process group."""
    import torch.distributed as dist

    return {g: (dist.new_group(list(g)) if len(g) > 1 else None) for g in pipeline_group_list(world, stages)}


class GroupView:
    """The communicator of a subset of ranks of `comm` (one pipeline, one stage's replicas): rank and
    world are the position in `members` and its length, and every group, source and destination is
    given in those positions and passed on as the ranks of `comm`. The collectives are `comm`'s own,
    so their order of additions is the same. Its log is the log of `comm`."""

    def __init__(self, comm, members: Sequence[int]) -> None:
        members = tuple(int(m) for m in members)
        if comm.rank not in members:
            raise ValueError(f"rank {comm.rank} is not in the group {members}")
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

    def all_gather_start(self, t, group, dim, purpose):
        return self.base.all_gather_start(t, self._g(group), dim, purpose)

    def rendezvous(self, purpose, timeout, members=None, refusal=None):
        return self.base.rendezvous(purpose, timeout, self._g(members if members is not None else
                                                                tuple(range(self.world))), refusal)

    def send(self, t, dst, purpose):
        return self.base.send(t, self.members[dst], purpose)

    def recv(self, src, purpose):
        return self.base.recv(self.members[src], purpose)


class Pending:
    """An asynchronous bucket reduction; `wait()` returns the reduced tensor on the caller's device."""

    def __init__(self, comm: "DeviceComm", work, out: torch.Tensor, parts: Optional[List[torch.Tensor]],
                 device: torch.device, stream=None) -> None:
        self.comm, self.work, self.out, self.parts, self.device = comm, work, out, parts, device
        self.stream = stream

    def wait(self) -> torch.Tensor:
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
        return res.to(self.device, non_blocking=False)


class Gathering:
    """A started ``all_gather``; ``wait()`` returns the gathered tensor on the caller's device."""

    def __init__(self, work, bufs, dim: int, device) -> None:
        self.work, self.bufs, self.dim, self.device = work, bufs, dim, device

    def wait(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        return torch.cat(self.bufs, dim=self.dim).to(self.device)


class DeviceComm(Comm):
    def __init__(self, rank: int, world: int, device: str, backend: str, groups: Dict[Tuple[int, ...], object],
                 order: str = "fixed", fixed_algo: str = "scatter", pair_native: bool = True) -> None:
        super().__init__()
        if order not in ("fixed", "native"):
            raise ValueError(f"order {order!r}: fixed or native")
        if fixed_algo not in ("scatter", "gather"):
            raise ValueError(f"fixed_algo {fixed_algo!r}: scatter or gather")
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
        (rank, code, message), as soon as it is posted, or None when every member arrived without one."""
        import torch.distributed as dist

        members = tuple(range(self.world)) if members is None else tuple(members)
        if len(members) < 2:
            return None
        self._rdv = getattr(self, "_rdv", 0) + 1
        try:
            store = dist.distributed_c10d._get_default_store()
        except Exception:  # noqa: BLE001 (no store: a barrier of the group, no verdict)
            store = None
        if store is None:
            if refusal is None:
                dist.barrier(group=self._pg(members))
            return None
        base = "truestar/rdv/" + ",".join(map(str, members)) + f"/{self._rdv}"
        if refusal is not None:
            store.set(base + "/refused", "\x1f".join([str(self.rank), refusal[0], refusal[1][:2000]]))
            store.add(base, 1)
            return None
        store.add(base, 1)
        t0 = time.time()
        while True:
            if store.check([base + "/refused"]):
                r, code, msg = store.get(base + "/refused").decode("utf-8", "replace").split("\x1f", 2)
                return int(r), code, msg
            if store.add(base, 0) >= len(members):
                if store.check([base + "/refused"]):
                    continue
                return None
            if time.time() - t0 > timeout:
                raise RuntimeError(f"rank {self.rank}: the other ranks did not reach '{purpose}' within {timeout:.0f} s")
            time.sleep(0.005)

    def _side_stream(self):
        if self._side is None:
            self._side = torch.cuda.Stream(device=self.device)
        return self._side

    def _note(self, op, purpose, group, t):
        super()._note(op + (" (staged through the host)" if self.staged else ""), purpose, group, t)

    def all_reduce(self, t, group, purpose):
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

    def all_gather(self, t, group, dim, purpose):
        import torch.distributed as dist

        self._note("all_gather", purpose, group, t)
        x = self._on_wire(t)
        if len(group) == 1:
            return x.to(t.device)
        bufs = [torch.empty_like(x) for _ in group]
        dist.all_gather(bufs, x, group=self._pg(group))
        return torch.cat(bufs, dim=dim).to(t.device)

    def all_gather_start(self, t, group, dim, purpose) -> "Gathering":
        """``all_gather`` without waiting: ``wait()`` returns what ``all_gather`` returns. A small
        collective a step needs only later (the equal shards check of the data parallel step) then
        runs while the step launches its forward and backward passes, instead of holding the host
        before the first launch."""
        import torch.distributed as dist

        self._note("all_gather (async)", purpose, group, t)
        x = self._on_wire(t)
        if len(group) == 1:
            return Gathering(None, [x], dim, t.device)
        bufs = [torch.empty_like(x) for _ in group]
        work = dist.all_gather(bufs, x, group=self._pg(group), async_op=True)
        return Gathering(work, bufs, dim, t.device)

    def reduce_scatter(self, t, group, dim, purpose):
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
        wire device works on it directly instead of on a copy."""
        import torch.distributed as dist

        self._note("all_reduce (async)", purpose, group, t)
        x = t.detach() if (donate and t.device == self.wire and t.is_contiguous()) else self._on_wire(t)
        if len(group) == 1:
            return Pending(self, None, x, None, t.device)
        if self._pair(group, x):
            work = dist.all_reduce(x, group=self._pg(group), async_op=True)
            return Pending(self, work, x, None, t.device)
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
            return Pending(self, None, self._fixed_scatter(x, group), None, t.device)
        if self.order == "fixed":
            bufs = [torch.empty_like(x) for _ in group]
            work = dist.all_gather(bufs, x, group=self._pg(group), async_op=True)
            return Pending(self, work, x, bufs, t.device)
        work = dist.all_reduce(x, group=self._pg(group), async_op=True)
        return Pending(self, work, x, None, t.device)

    def send(self, t: torch.Tensor, dst: int, purpose: str) -> None:
        """`t` to rank `dst`, which calls `recv(this rank, ...)` (pipeline stages, pipeline.py). Two
        broadcasts in the group of the two ranks (it must be in `groups`, see `make_pipeline_groups`): a
        header with the dtype and shape, then the values. A broadcast, because NCCL has no send; both
        ranks must reach the pair in the same order, which the pipeline schedule guarantees."""
        import torch.distributed as dist

        self._note("send", purpose, (self.rank, dst), t)
        pg = self._pg(tuple(sorted((self.rank, dst))))
        x = t.detach().to(self.wire).contiguous()
        if x.dim() > 8 or x.dtype not in _WIRE_DTYPES:
            raise ValueError(f"send: {x.dtype} with {x.dim()} dims is not supported ({purpose})")
        head = torch.tensor([_WIRE_DTYPES.index(x.dtype), x.dim()] + list(x.shape) + [0] * (8 - x.dim()),
                            dtype=torch.int64, device=self.wire)
        dist.broadcast(head, src=self.rank, group=pg)
        dist.broadcast(x, src=self.rank, group=pg)

    def recv(self, src: int, purpose: str) -> torch.Tensor:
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
        """Every rank's picklable `obj` on rank `dst` (a list in rank order), None elsewhere."""
        import torch.distributed as dist

        out = [None] * self.world if self.rank == dst else None
        dist.gather_object(obj, out, dst=dst)
        return out

    def broadcast_object(self, obj, src: int = 0):
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=src)
        return box[0]


def leave() -> None:
    import torch.distributed as dist

    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass


def local_devices(world: int, device: str) -> List[str]:
    """One device per local rank: "cuda" gives cuda:0..world-1 and needs that many GPUs; "cpu" gives
    cpu for every rank."""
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
           "make_groups", "make_pipeline_groups", "env_rank", "join_from_env", "ProcessGroupEnvError", "pick_backend", "free_port", "local_devices", "device_name"]
