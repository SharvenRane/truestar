"""Data parallel and accumulated steps for the native training step (`truestar.train_step(...,
data_parallel=comm, accumulate=k)`, docs/history/TRAINING_LOG.md, Multi GPU).

The native step is one IR program per step on one device. With data parallel it becomes two
programs (fitting.Step): forward and backward, run once per micro batch, and the update (clipping
and the optimizer), run once. Between them, on the host:

1. the micro batch losses and gradients are summed in micro batch order;
2. the sums are summed over replicas, gradients in fixed buckets (in parameter order, filled up to
   `bucket_bytes`), each started as soon as it is flattened, so the transfer of one bucket overlaps
   the flattening of the next;
3. everything is divided once by the number of micro batches over all replicas.

With equal micro batches and a loss that is a mean over its rows this is the whole batch mean, and
every replica then runs the same update program on the same inputs, so replicas stay bitwise equal.
On the compiled executor the backward pass reports each gradient from its launch loop (``on_output``),
so a full bucket's sum starts while later layers' gradients are still being computed (BucketSum,
``overlap``); buckets start strictly in order on every rank, so the bits are those of the sum after
the backward pass. Once in its bucket a gradient output of the backward pass is dropped, so a replica
holds one gradient copy through the update.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch


def _buckets(ts: Sequence[torch.Tensor], cap: int) -> List[List[int]]:
    out, cur, size = [], [], 0
    for i, t in enumerate(ts):
        cur.append(i)
        size += t.numel() * t.element_size()
        if size >= cap:
            out.append(cur)
            cur, size = [], 0
    if cur:
        out.append(cur)
    return out


def reduce_mean(comm, loss_sum: torch.Tensor, grad_sums: List[torch.Tensor], count: float,
                bucket_bytes: int = 25 << 20) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """(sum over replicas of loss_sum) / count and the same for every gradient, in fixed buckets."""
    if comm is None or comm.world == 1:
        return loss_sum / count, [g / count for g in grad_sums]
    group = tuple(range(comm.world))
    start = getattr(comm, "all_reduce_start", None)
    pend = []
    for b, idx in enumerate(_buckets(grad_sums, bucket_bytes)):
        flat = torch.cat([grad_sums[i].reshape(-1) for i in idx]) if len(idx) > 1 else grad_sums[idx[0]].reshape(-1)
        what = f"native step gradient bucket {b} ({flat.numel()} entries) over replicas"
        if start is None:
            pend.append((idx, comm.all_reduce(flat, group, what)))
        else:   # a fresh concatenation is donated: the communicator may reduce it in place
            pend.append((idx, start(flat, group, what, donate=len(idx) > 1)))
    loss = comm.all_reduce(loss_sum.reshape(1), group, "native step loss over replicas").reshape(loss_sum.shape)
    out: List[Optional[torch.Tensor]] = [None] * len(grad_sums)
    for idx, p in pend:
        red = p.wait() if hasattr(p, "wait") else p
        off = 0
        for i in idx:
            k = grad_sums[i].numel()
            out[i] = red[off:off + k].view_as(grad_sums[i]) / count
            off += k
    return loss / count, out


_ALIGN = 64   # entries: every piece of a bucket starts on a 256 byte boundary (float32), as a fresh tensor would


class BucketSum:
    """The sums of a data parallel native step, fused into persistent bucket buffers.

    Built once from the first step's gradients. The pieces (every gradient, then the loss) go into
    buckets in reverse parameter order, the order a backward pass finishes them in, each bucket one
    flat buffer of one dtype and device, filled up to `bucket_bytes`, its pieces aligned, its length a
    multiple of the replica count (the fixed order sum cuts it into equal pieces without a copy). The
    loss rides in the last bucket when it has the dtype and device of it, so a step makes no
    collective of its own for it.

    Per step: `add(mb, i, t)` writes piece i of micro batch mb into its place (a copy for the first
    micro batch, an in place add after: the same additions, in micro batch order, as summing the
    tensors); on the last micro batch a bucket whose pieces are all in starts its sum over replicas at
    once, buckets strictly in order, so every rank issues the same collectives in the same order. With
    the compiled executor's `on_output` hook, `add` runs while the backward pass is still being
    launched, so the transfer of late layers overlaps the compute of early ones. `finish(count)`
    starts what is left, waits in order, divides each whole bucket by `count` in place (elementwise
    the same as dividing each tensor) and returns views of the sums.

    The sum over replicas is the communicator's: with `order="fixed"` it is the rank order sum of every
    entry, so the step is bitwise the single device step that adds the same per replica sums in rank
    order. Bucketing, alignment and overlap change where entries sit and when they move, never what
    is added to what."""

    def __init__(self, comm, bucket_bytes: int, accumulate: int):
        self.comm, self.k = comm, int(accumulate)
        self.cap = int(bucket_bytes)
        self.group = tuple(range(comm.world))
        self.ready = False
        self.arrival: List[int] = []    # piece order of the last micro batch's adds, kept for one step

    def setup(self, loss: torch.Tensor, grads: Sequence[torch.Tensor]) -> None:
        """Lay out the buckets for this step's loss and gradient shapes, dtypes and devices.

        Gradients go in reverse parameter order, one dtype and device per bucket, the loss last.

        Args:
            loss: the loss tensor.
            grads: the gradient tensors, in parameter order.
        """
        n = max(1, self.comm.world)
        pieces = [(i, grads[i]) for i in reversed(range(len(grads)))] + [(-1, loss)]
        self.sig = [(tuple(t.shape), t.dtype, t.device) for t in [loss] + list(grads)]
        buckets: List[List[Tuple[int, int, int]]] = []    # (piece, offset, numel)
        meta: List[Tuple[torch.dtype, torch.device]] = []
        cur, off, size = [], 0, 0
        for i, t in pieces:
            key = (t.dtype, t.device)
            if cur and (key != meta[-1] or (i >= 0 and size >= self.cap)):
                buckets.append(cur)
                cur, off, size = [], 0, 0
            if not cur:
                meta.append(key)
            cur.append((i, off, t.numel()))
            off += -(-t.numel() // _ALIGN) * _ALIGN
            size += t.numel() * t.element_size()
        buckets.append(cur)
        self.buckets, self.meta = buckets, meta
        self.where = {}
        for b, members in enumerate(buckets):
            for i, o, k in members:
                self.where[i] = (b, o, k)
        self.bufs = []
        for b, members in enumerate(buckets):
            end = members[-1][1] + members[-1][2]
            length = -(-max(end, 1) // n) * n
            dt, dev = meta[b]
            self.bufs.append(torch.zeros(length, dtype=dt, device=dev))
        self.ready = True

    def matches(self, loss, grads) -> bool:
        """True when the buckets is laid out for exactly these shapes, dtypes and devices.

        Args:
            loss: the loss tensor.
            grads: the gradient tensors.
        """
        return self.ready and self.sig == [(tuple(t.shape), t.dtype, t.device) for t in [loss] + list(grads)]

    def begin(self) -> None:
        """Start a step. The bucket counters and arrival order are reset."""
        self.arrival = []
        self.left = [len(m) for m in self.buckets]
        self.pend: List[Optional[object]] = [None] * len(self.buckets)
        self.next = 0

    def add(self, mb: int, i: int, t: torch.Tensor) -> None:
        """Accumulate one micro batch's tensor into its place in the bucket (copied for micro batch 0,
        added after).

        Args:
            mb: the micro batch index.
            i: the gradient index, or -1 for the loss.
            t: the tensor.
            A bucket whose every tensor has arrived for the last micro batch starts its all reduce.
        """
        b, o, k = self.where[i]
        view = self.bufs[b][o:o + k]
        src = t.reshape(-1)
        if mb == 0:
            view.copy_(src)
        else:
            view.add_(src)
        if mb == self.k - 1:
            self.arrival.append(i)
            self.left[b] -= 1
            while self.next < len(self.buckets) and self.left[self.next] == 0:
                self._start(self.next)
                self.next += 1

    def start_points(self) -> List[float]:
        """For the last step: per bucket, the fraction of all pieces that had arrived when it could
        start (its own pieces in, and every earlier bucket started). A bucket that starts at 1.0 waited
        for the end of the backward pass; with overlap the earlier the better."""
        left = [len(m) for m in self.buckets]
        out, nxt = [], 0
        for pos, i in enumerate(self.arrival):
            left[self.where[i][0]] -= 1
            while nxt < len(left) and left[nxt] == 0:
                out.append((pos + 1) / len(self.arrival))
                nxt += 1
        return out

    def _start(self, b: int) -> None:
        buf = self.bufs[b]
        what = f"native step gradient bucket {b} of {len(self.buckets)} ({buf.numel()} entries) over replicas"
        start = getattr(self.comm, "all_reduce_start", None)
        if start is None:
            self.pend[b] = self.comm.all_reduce(buf, self.group, what)
        else:   # the buffer is handed over until wait(): the communicator may reduce it in place
            self.pend[b] = start(buf, self.group, what, donate=True)

    def finish(self, count: float, loss_shape, n_grads: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Start the buckets left, wait in order, divide once by ``count`` and return the results.

        Args:
            count: the divisor of every sum (the step's count of samples or tokens).
            loss_shape: the loss's shape.
            n_grads: the number of gradients.

        Returns:
            The pair (loss, gradients).
        """
        while self.next < len(self.buckets):
            self._start(self.next)
            self.next += 1
        red = []
        for p in self.pend:
            r = p.wait() if hasattr(p, "wait") else p
            r.div_(count)
            red.append(r)
        out: List[Optional[torch.Tensor]] = [None] * n_grads
        loss = None
        for b, members in enumerate(self.buckets):
            for i, o, k in members:
                shape = self.sig[0][0] if i < 0 else self.sig[i + 1][0]
                v = red[b][o:o + k].view(shape)
                if i < 0:
                    loss = v
                else:
                    out[i] = v
        return loss.reshape(loss_shape), out


def fingerprint(params: Sequence[torch.Tensor]) -> torch.Tensor:
    """Two float64 numbers per tensor (sum and sum of magnitudes): cheap to all gather, and equal on
    two replicas only if they hold the same values in practice."""
    return torch.stack([torch.stack([p.double().sum(), p.double().abs().sum()]) for p in params]).reshape(-1)


def replicas_agree(comm, names: Sequence[str], params: Sequence[torch.Tensor], step: int) -> None:
    """Raise FitError TS824 when the replicas hold different parameters after `step`."""
    from ..fitting import FitError

    fp = fingerprint(params)
    got = comm.all_gather(fp.reshape(1, -1), tuple(range(comm.world)), 0, "replica fingerprint check")
    for r in range(1, got.shape[0]):
        bad = (got[r] != got[0]).nonzero()
        if bad.numel():
            i = int(bad[0]) // 2
            raise FitError(f"after step {step} replica {r} holds other values than replica 0 for {names[i]} (sum "
                           f"{float(got[r, 2 * i]):.17g} against {float(got[0, 2 * i]):.17g}); {bad.numel()} of "
                           f"{fp.numel()} fingerprint entries differ. The replicas no longer train one model: the "
                           "gradient sum or the update differs between ranks", "TS824")
