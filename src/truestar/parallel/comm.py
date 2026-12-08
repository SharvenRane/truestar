"""Collectives for simulated ranks, and the autograd functions tensor and sequence parallel layers use.

Two communicators share one interface:

* `ThreadComm`: every rank is a thread of this process; a collective is a barrier over the group, a
  read of every member's tensor, and a sum in rank order, so every rank computes bitwise the same
  result. No process start up, no ports.
* `GlooComm`: every rank is a separate CPU process with torch.distributed and the gloo backend,
  the same library calls a real job makes (reduce scatter is an all reduce and a slice, since gloo
  has no reduce scatter).

Both are simulations of a multi GPU job on one machine: the arithmetic of the layout is real, the
interconnect is not. Every call is logged with its purpose, so a finding can name the collective.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
from typing import Dict, List, Sequence, Tuple

import torch


def file_init_method(path: str) -> str:
    """The `init_method` URL of a torch.distributed file store at `path`, right on every OS.

    torch adds the rank and world size to the URL and joins it again with urlunparse. On POSIX a
    URL with four slashes (`"file:///" + "/tmp/x"`) comes back as `file://tmp/x`, so `tmp` becomes
    the host and every rank waits on a file in a directory that does not exist until the store
    times out. A Windows path needs the third slash before its drive letter instead."""
    path = os.path.abspath(path)
    if sys.platform == "win32":
        return "file:///" + path.replace("\\", "/")
    return "file://" + path


class CollectiveAborted(RuntimeError):
    """Another rank failed, so this rank's collective can never complete."""

    code = "TS689"


class UnevenSplit(ValueError):
    """TS1211: a reduce scatter over n ranks of a dim whose length n does not divide."""

    code = "TS1211"


def check_even_split(t: torch.Tensor, group: Sequence[int], dim: int, purpose: str) -> None:
    """Refuse a reduce scatter whose dim does not split into equal pieces: chunk would hand out unequal
    pieces and NCCL's reduce scatter needs equal ones, so every backend refuses it the same way."""
    n = len(group)
    if n > 1 and t.shape[dim] % n:
        raise UnevenSplit(f"[TS1211] reduce_scatter ({purpose}): dim {dim} has {t.shape[dim]} entries, which do not "
                          f"split into {n} equal pieces over ranks {tuple(group)}; pad it to a multiple of {n} "
                          "(FlatShard pads the flat state that way)")


class Comm:
    """Interface of a communicator for one rank: collectives over a group of ranks, each logged.

    ``log`` holds one (op, purpose, group, shape) tuple per call.
    """
    rank: int
    world: int

    def __init__(self) -> None:
        self.log: List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]] = []

    def _note(self, op: str, purpose: str, group: Sequence[int], t: torch.Tensor) -> None:
        self.log.append((op, purpose, tuple(group), tuple(t.shape)))

    def all_reduce(self, t: torch.Tensor, group: Sequence[int], purpose: str) -> torch.Tensor:
        """Sum ``t`` over the ranks of ``group``. Subclasses implement it.

        Args:
            t: this rank's tensor.
            group: the ranks taking part, in order.
            purpose: what the collective is for, kept in the log.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def all_gather(self, t: torch.Tensor, group: Sequence[int], dim: int, purpose: str) -> torch.Tensor:
        """Concatenate the ``t`` of every rank of ``group`` along ``dim``. Subclasses implement it.

        Args:
            t: this rank's tensor.
            group: the ranks taking part, in order.
            dim: the dim to concatenate along.
            purpose: what the collective is for, kept in the log.

        Raises:
            NotImplementedError: always, in this base class.
        """
        raise NotImplementedError

    def all_reduce_maximum(self, t: torch.Tensor, group: Sequence[int], purpose: str) -> torch.Tensor:
        """Elementwise maximum over `group` (exact, so order free): an all gather and a maximum unless
        the communicator has a MAX collective of its own (the order free all reduce's anchor, gridsum.py)."""
        if len(group) == 1:
            self._note("all_reduce_maximum", purpose, group, t)
            return t.detach().clone()
        return self.all_gather(t.detach().unsqueeze(0), group, 0, purpose).amax(dim=0)

    def reduce_scatter(self, t: torch.Tensor, group: Sequence[int], dim: int, purpose: str) -> torch.Tensor:
        """Sum ``t`` over ``group`` with all_reduce, then keep this rank's piece of ``dim``.

        The sum is split into len(group) equal chunks along ``dim``; this rank gets the chunk at its
        position in ``group``, made contiguous.

        Args:
            t: this rank's tensor.
            group: the ranks taking part, in order.
            dim: the dim to split.
            purpose: what the collective is for, kept in the log.

        Returns:
            This rank's chunk of the sum.

        Raises:
            UnevenSplit: TS1211 when the length of ``dim`` is not a multiple of len(group).
        """
        check_even_split(t, group, dim, purpose)
        full = self.all_reduce(t, group, purpose)
        idx = list(group).index(self.rank)
        return full.chunk(len(group), dim=dim)[idx].contiguous()


class _Hub:
    """Shared state of the thread ranks: one barrier and one slot list per group."""

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        self.lock = threading.Lock()
        self.groups: Dict[Tuple[int, ...], Tuple[threading.Barrier, list]] = {}
        self.boxes: Dict[Tuple[int, int], "queue.Queue"] = {}
        self.aborted = False

    def box(self, src: int, dst: int):
        with self.lock:
            if (src, dst) not in self.boxes:
                self.boxes[(src, dst)] = queue.Queue()
            return self.boxes[(src, dst)]

    def group(self, members: Tuple[int, ...]):
        with self.lock:
            if members not in self.groups:
                self.groups[members] = (threading.Barrier(len(members), timeout=self.timeout),
                                        [None] * len(members))
            return self.groups[members]

    def abort(self) -> None:
        with self.lock:
            self.aborted = True
            for b, _ in self.groups.values():
                b.abort()


class ThreadComm(Comm):
    """A rank that is a thread of this process, exchanging tensors through a shared ``_Hub``."""
    def __init__(self, hub: _Hub, rank: int, world: int) -> None:
        super().__init__()
        self.hub, self.rank, self.world = hub, rank, world

    def _exchange(self, t: torch.Tensor, group: Sequence[int]) -> List[torch.Tensor]:
        members = tuple(group)
        if len(members) == 1:
            return [t]
        barrier, slots = self.hub.group(members)
        try:
            slots[members.index(self.rank)] = t.clone()  # the caller may overwrite t once we return
            barrier.wait()
            got = list(slots)
            barrier.wait()  # nobody overwrites a slot before every member has read it
        except threading.BrokenBarrierError:
            raise CollectiveAborted("a collective could not complete: another rank failed or never "
                                    "called it") from None
        return got

    def all_reduce(self, t, group, purpose):
        """Sum the ``t`` of every rank of ``group`` in group order, so every rank gets the same bits.

        Args:
            t: this rank's tensor (detached before the exchange).
            group: the ranks taking part, in order.
            purpose: what the collective is for, kept in the log.

        Returns:
            The sum, a new tensor.

        Raises:
            CollectiveAborted: TS689 when the group's barrier breaks (another rank failed or timed out).
        """
        self._note("all_reduce", purpose, group, t)
        got = self._exchange(t.detach(), group)
        acc = got[0].clone()
        for g in got[1:]:
            acc = acc + g
        return acc

    def all_gather(self, t, group, dim, purpose):
        """Concatenate the ``t`` of every rank of ``group`` along ``dim``, in group order.

        Args:
            t: this rank's tensor (detached and made contiguous before the exchange).
            group: the ranks taking part, in order.
            dim: the dim to concatenate along.
            purpose: what the collective is for, kept in the log.

        Returns:
            The concatenated tensor.

        Raises:
            CollectiveAborted: TS689 when the group's barrier breaks (another rank failed or timed out).
        """
        self._note("all_gather", purpose, group, t)
        return torch.cat(self._exchange(t.detach().contiguous(), group), dim=dim)

    def all_reduce_maximum(self, t, group, purpose):
        """Elementwise maximum over `group`, folded in rank order (exact, so any order gives these bits)."""
        self._note("all_reduce_maximum", purpose, group, t)
        got = self._exchange(t.detach(), group)
        acc = got[0].clone()
        for g in got[1:]:
            acc = torch.maximum(acc, g)
        return acc

    def broadcast(self, t: torch.Tensor, src: int, group: Sequence[int], purpose: str) -> torch.Tensor:
        """Rank `src`'s `t` on every member of `group` (the others pass a buffer of the same shape and
        dtype): a copy of the source's tensor, no arithmetic (the bytes only all reduce, bytesreduce.py)."""
        self._note("broadcast", purpose, group, t)
        got = self._exchange(t.detach(), group)
        return got[tuple(group).index(src)].clone()

    def send(self, t: torch.Tensor, dst: int, purpose: str) -> None:
        """`t` to rank `dst` (pipeline stages): a copy into the mailbox of the pair."""
        self._note("send", purpose, (self.rank, dst), t)
        self.hub.box(self.rank, dst).put(t.detach().clone())

    def recv(self, src: int, purpose: str) -> torch.Tensor:
        """The next tensor rank ``src`` sent to this rank, polling its mailbox every 0.05 seconds.

        Args:
            src: the sending rank.
            purpose: what the transfer is for, kept in the log.

        Returns:
            The received tensor.

        Raises:
            CollectiveAborted: TS689 when the hub is aborted, or when nothing arrives within the hub's
                timeout.
        """
        box = self.hub.box(src, self.rank)
        waited = 0.0
        while True:
            if self.hub.aborted:
                raise CollectiveAborted("a transfer could not complete: another rank failed")
            try:
                x = box.get(timeout=0.05)
                break
            except queue.Empty:
                waited += 0.05
                if waited > self.hub.timeout:
                    raise CollectiveAborted(f"rank {src} never sent {purpose}") from None
        self._note("recv", purpose, (src, self.rank), x)
        return x


_WIRE = [torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.bool]


class GlooComm(Comm):
    """A rank that is a separate CPU process, using torch.distributed with the gloo backend.

    ``groups`` maps a tuple of ranks to its torch.distributed process group.
    """
    def __init__(self, rank: int, world: int, groups: Dict[Tuple[int, ...], object]) -> None:
        super().__init__()
        self.rank, self.world, self.groups = rank, world, groups

    def all_reduce(self, t, group, purpose):
        """Sum ``t`` over ``group`` with dist.all_reduce on a detached contiguous copy.

        A group of one rank returns the copy without a call.

        Args:
            t: this rank's tensor.
            group: the ranks taking part; ``tuple(group)`` must be a key of ``groups``.
            purpose: what the collective is for, kept in the log.

        Returns:
            The sum, a new tensor.
        """
        import torch.distributed as dist

        self._note("all_reduce", purpose, group, t)
        out = t.detach().clone().contiguous()
        if len(group) > 1:
            dist.all_reduce(out, group=self.groups[tuple(group)])
        return out

    def all_reduce_maximum(self, t, group, purpose):
        """Elementwise maximum over `group` with gloo's own MAX (exact, so order free)."""
        import torch.distributed as dist

        self._note("all_reduce_maximum", purpose, group, t)
        out = t.detach().clone().contiguous()
        if len(group) > 1:
            dist.all_reduce(out, op=dist.ReduceOp.MAX, group=self.groups[tuple(group)])
        return out

    def broadcast(self, t, src, group, purpose):
        """Rank `src`'s `t` on every member of `group` with gloo's broadcast (`src` is a rank of the
        world, as in `group`); the others pass a buffer of the same shape and dtype."""
        import torch.distributed as dist

        self._note("broadcast", purpose, group, t)
        out = t.detach().clone().contiguous()
        if len(group) > 1:
            dist.broadcast(out, src=src, group=self.groups[tuple(group)])
        return out

    def all_gather(self, t, group, dim, purpose):
        """Concatenate the ``t`` of every rank of ``group`` along ``dim`` with dist.all_gather.

        A group of one rank returns a copy of ``t``.

        Args:
            t: this rank's tensor (detached and made contiguous).
            group: the ranks taking part; ``tuple(group)`` must be a key of ``groups``.
            dim: the dim to concatenate along.
            purpose: what the collective is for, kept in the log.

        Returns:
            The concatenated tensor.
        """
        import torch.distributed as dist

        self._note("all_gather", purpose, group, t)
        t = t.detach().contiguous()
        if len(group) == 1:
            return t.clone()
        bufs = [torch.empty_like(t) for _ in group]
        dist.all_gather(bufs, t, group=self.groups[tuple(group)])
        return torch.cat(bufs, dim=dim)

    def send(self, t: torch.Tensor, dst: int, purpose: str) -> None:
        """`t` to rank `dst` (pipeline stages): a header with the dtype and shape, then the values,
        with gloo's point to point send."""
        import torch.distributed as dist

        self._note("send", purpose, (self.rank, dst), t)
        x = t.detach().contiguous()
        if x.dim() > 8 or x.dtype not in _WIRE:
            raise ValueError(f"[TS1820] send: {x.dtype} with {x.dim()} dims is not supported ({purpose})")
        head = torch.tensor([_WIRE.index(x.dtype), x.dim()] + list(x.shape) + [0] * (8 - x.dim()), dtype=torch.int64)
        dist.send(head, dst)
        dist.send(x, dst)

    def recv(self, src: int, purpose: str) -> torch.Tensor:
        """Receive a tensor that ``send`` on rank ``src`` sent: a 10 entry int64 header, then the values.

        The header holds the dtype index in the wire list, the number of dims and up to 8 sizes.

        Args:
            src: the sending rank.
            purpose: what the transfer is for, kept in the log.

        Returns:
            The received tensor.
        """
        import torch.distributed as dist

        head = torch.zeros(10, dtype=torch.int64)
        dist.recv(head, src)
        h = [int(v) for v in head.tolist()]
        x = torch.empty(h[2:2 + h[1]], dtype=_WIRE[h[0]])
        dist.recv(x, src)
        self._note("recv", purpose, (src, self.rank), x)
        return x


# ----------------------------------------------------------------------------- autograd functions
# Each pairs a forward collective with the backward collective its gradient needs.


class ToColumn(torch.autograd.Function):
    """Input of a column layer, no sequence parallel: forward identity, backward sum over tp (each
    rank's weight shard contributes part of the input gradient)."""

    @staticmethod
    def forward(ctx, x, comm, group, purpose, reduce_grad):
        """Return ``x`` as a view and keep the arguments for the backward.

        Args:
            ctx: the autograd context.
            x: the input of the column layer.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            purpose: what the collective is for, kept in the log.
            reduce_grad: whether the backward sums the gradient over ``group``.
        """
        ctx.comm, ctx.group, ctx.purpose, ctx.reduce_grad = comm, group, purpose, reduce_grad
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        """All reduce the gradient over the group when ``reduce_grad`` is set, else pass it through.

        Args:
            ctx: the autograd context.
            g: the gradient of the output.

        Returns:
            The gradient of ``x`` and None for each other forward argument.
        """
        if ctx.reduce_grad:
            g = ctx.comm.all_reduce(g, ctx.group, ctx.purpose + " (backward)")
        return g, None, None, None, None


class FromRow(torch.autograd.Function):
    """Output of a row layer, no sequence parallel: forward sum over tp, backward identity."""

    @staticmethod
    def forward(ctx, x, comm, group, purpose):
        """All reduce ``x`` over ``group``.

        Args:
            ctx: the autograd context.
            x: this rank's partial output of the row layer.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            purpose: what the collective is for, kept in the log.

        Returns:
            The sum over ``group``.
        """
        return comm.all_reduce(x, group, purpose)

    @staticmethod
    def backward(ctx, g):
        """Pass the gradient through unchanged.

        Args:
            ctx: the autograd context.
            g: the gradient of the output.

        Returns:
            ``g`` and None for each other forward argument.
        """
        return g, None, None, None


class GatherSeq(torch.autograd.Function):
    """Input of a column layer under sequence parallel: forward all gather along the sequence,
    backward reduce scatter (sum the partial input gradients, keep this rank's sequence piece)."""

    @staticmethod
    def forward(ctx, x, comm, group, dim, purpose, reduce_grad=True):
        """All gather ``x`` along ``dim`` over ``group`` and keep the arguments for the backward.

        Args:
            ctx: the autograd context.
            x: this rank's sequence piece.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            dim: the sequence dim.
            purpose: what the collective is for, kept in the log.
            reduce_grad: whether the backward reduce scatters the gradient (True) or slices this rank's piece.

        Returns:
            The full sequence.
        """
        ctx.comm, ctx.group, ctx.dim, ctx.purpose, ctx.reduce_grad = comm, group, dim, purpose, reduce_grad
        return comm.all_gather(x, group, dim, purpose)

    @staticmethod
    def backward(ctx, g):
        """Reduce scatter the gradient along ``dim``, or slice this rank's chunk when ``reduce_grad`` is off.

        Args:
            ctx: the autograd context.
            g: the gradient of the full sequence.

        Returns:
            The gradient of this rank's piece and None for each other forward argument.
        """
        if ctx.reduce_grad:
            g = ctx.comm.reduce_scatter(g, ctx.group, ctx.dim, ctx.purpose + " (backward)")
        else:
            g = g.chunk(len(ctx.group), dim=ctx.dim)[list(ctx.group).index(ctx.comm.rank)].contiguous()
        return g, None, None, None, None, None


class ScatterSeqReduce(torch.autograd.Function):
    """Output of a row layer under sequence parallel: forward reduce scatter, backward all gather."""

    @staticmethod
    def forward(ctx, x, comm, group, dim, purpose):
        """Reduce scatter ``x`` along ``dim`` over ``group`` and keep the arguments for the backward.

        Args:
            ctx: the autograd context.
            x: this rank's partial output of the row layer.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            dim: the sequence dim.
            purpose: what the collective is for, kept in the log.

        Returns:
            This rank's piece of the sum.
        """
        ctx.comm, ctx.group, ctx.dim, ctx.purpose = comm, group, dim, purpose
        return comm.reduce_scatter(x, group, dim, purpose)

    @staticmethod
    def backward(ctx, g):
        """All gather the gradient along ``dim`` over the group.

        Args:
            ctx: the autograd context.
            g: the gradient of this rank's piece.

        Returns:
            The gathered gradient and None for each other forward argument.
        """
        return ctx.comm.all_gather(g, ctx.group, ctx.dim, ctx.purpose + " (backward)"), None, None, None, None


class SplitSeq(torch.autograd.Function):
    """Entering the sequence parallel region: forward keep this rank's piece, backward all gather."""

    @staticmethod
    def forward(ctx, x, comm, group, dim, purpose):
        """Keep this rank's chunk of ``x`` along ``dim`` (len(group) equal chunks, made contiguous).

        Args:
            ctx: the autograd context.
            x: the full tensor, the same on every rank.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            dim: the sequence dim.
            purpose: what the backward collective is for, kept in the log.

        Returns:
            This rank's chunk.
        """
        ctx.comm, ctx.group, ctx.dim, ctx.purpose = comm, group, dim, purpose
        idx = list(group).index(comm.rank)
        return x.chunk(len(group), dim=dim)[idx].contiguous()

    @staticmethod
    def backward(ctx, g):
        """All gather the gradient along ``dim`` over the group.

        Args:
            ctx: the autograd context.
            g: the gradient of this rank's chunk.

        Returns:
            The gathered gradient and None for each other forward argument.
        """
        return ctx.comm.all_gather(g, ctx.group, ctx.dim, ctx.purpose + " (backward)"), None, None, None, None


class GatherOut(torch.autograd.Function):
    """Leaving the sequence parallel region: forward all gather, backward keep this rank's piece of a
    gradient every rank computed in full."""

    @staticmethod
    def forward(ctx, x, comm, group, dim, purpose):
        """All gather ``x`` along ``dim`` over ``group`` and keep the group and dim for the backward.

        Args:
            ctx: the autograd context.
            x: this rank's sequence piece.
            comm: this rank's communicator.
            group: the tensor parallel ranks.
            dim: the sequence dim.
            purpose: what the collective is for, kept in the log.

        Returns:
            The full sequence.
        """
        ctx.comm, ctx.group, ctx.dim = comm, group, dim
        return comm.all_gather(x, group, dim, purpose)

    @staticmethod
    def backward(ctx, g):
        """Keep this rank's chunk of the gradient along ``dim``, with no collective.

        Args:
            ctx: the autograd context.
            g: the gradient of the full sequence, computed in full on every rank.

        Returns:
            This rank's chunk of ``g`` and None for each other forward argument.
        """
        idx = list(ctx.group).index(ctx.comm.rank)
        return g.chunk(len(ctx.group), dim=ctx.dim)[idx].contiguous(), None, None, None, None
