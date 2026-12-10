"""Context parallel attention whose bits do not depend on the context parallel size.

The sequence of S tokens is cut into 2 * cp equal chunks; rank r holds chunk r and chunk
2 cp - 1 - r (an early and a late chunk, so every rank has the same causal work: chunk c sees c + 1
chunks of keys, and (r + 1) + (2 cp - r) = 2 cp + 1 for every r). Inside a chunk the tokens are cut
into tiles of ``block`` tokens; a tile is the unit of every product, so every matmul has the same
shape at every cp, and a tile's result is the same bits wherever it is computed.

The canonical order (fixed by S and ``block`` alone, never by cp, rank or arrival time):

* forward, per query tile i: the online softmax state (running max, sum, output) folds the key tiles
  j = 0, 1, ..., i in increasing order;
* backward, per query tile i: dq folds the key tiles in increasing j; per key tile j: dk and dv fold
  the query tiles in increasing i. The query tiles of one key tile live on several ranks, so the
  dk, dv accumulator of tile j travels with k_j and v_j along the chunks that need it, in increasing
  chunk order (the relay chain), and the last rank of the chain sends the result to the owner;
* weight gradients of a model (``tree_over_tiles``): per tile partials summed by the pairwise tree
  over the global tile index; a chunk of 2^a tiles is an aligned subtree, so each rank sums its own
  subtrees and one all gather of the 2 cp roots finishes the same tree.

So a result at cp = 1, 2, 4, ... is bitwise the same: the same additions in the same order, on tiles
of the same shape. The order a ring of ranks receives blocks in (own first, then the neighbour's) is
not canonical; ``order="arrival"`` keeps that fold for the negative control in the tests.

Sparse attention (an indexer's top k per query, ``select_topk_keys``, ties by
``truestar.moe.TIE_RULE``): a key tile is fetched only by the ranks whose queries selected a key in
it, and a tile with no selected key is skipped. The skip is exact: every update keeps the old state
of a row (or key column) with no selected key in the tile (``torch.where``), so the sparse result is
bitwise the dense masked computation that visits every causal tile (``visit_all=True``).

Ranks talk through a ``Links`` object (point to point sends with tags and an all gather):
``SoloLinks`` (cp = 1), ``ThreadLinks`` (ranks as threads, optional random delays to shuffle
arrival times) and ``GlooLinks`` (torch.distributed processes; CUDA tensors are staged through the
host with gloo). Design, memory and exchange arithmetic: docs/CONTEXT_PARALLEL.md.
"""

from __future__ import annotations

import dataclasses
import queue
import random
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .tree import ptree

NEG_INF = float("-inf")


# ----------------------------------------------------------------------------- layout


@dataclasses.dataclass(frozen=True)
class ContextLayout:
    """Where the tokens of one sequence live under context parallel size ``cp``.

    Args:
        seq: tokens in the sequence.
        cp: ranks in the context parallel group.
        block: tokens per tile; ``seq`` must be a multiple of ``2 * cp * block``.

    Example:
        lay = ContextLayout(seq=64, cp=2, block=8)
        lay.chunks_of(0)        # (0, 3): rank 0 holds the first and the last chunk
    """

    seq: int
    cp: int
    block: int

    def __post_init__(self) -> None:
        if self.cp < 1 or self.block < 1 or self.seq % (2 * self.cp * self.block):
            raise ValueError(f"[TS1791] context parallel layout: seq {self.seq} must be a multiple of 2 * cp * block "
                             f"= 2 * {self.cp} * {self.block}; pad the sequence or pick a smaller block")

    @property
    def chunk(self) -> int:
        """Tokens per chunk, seq / (2 cp)."""
        return self.seq // (2 * self.cp)

    @property
    def tiles(self) -> int:
        """Tiles in the sequence, seq / block."""
        return self.seq // self.block

    @property
    def tiles_per_chunk(self) -> int:
        """Tiles per chunk."""
        return self.chunk // self.block

    def chunks_of(self, rank: int) -> Tuple[int, int]:
        """The two chunks rank ``rank`` holds, early one first.

        Args:
            rank: a rank of the group.
        """
        return rank, 2 * self.cp - 1 - rank

    def owner(self, chunk: int) -> int:
        """The rank that holds chunk ``chunk``.

        Args:
            chunk: a chunk index, 0 to 2 cp - 1.
        """
        return chunk if chunk < self.cp else 2 * self.cp - 1 - chunk

    def chunk_of_tile(self, tile: int) -> int:
        """The chunk of global tile ``tile``.

        Args:
            tile: a global tile index.
        """
        return tile // self.tiles_per_chunk

    def local_tiles(self, rank: int) -> List[int]:
        """Global tile indices of rank ``rank``, in local order (early chunk, then late chunk).

        Args:
            rank: a rank of the group.
        """
        t = self.tiles_per_chunk
        return [c * t + i for c in self.chunks_of(rank) for i in range(t)]

    def positions(self, rank: int) -> torch.Tensor:
        """Global token positions of rank ``rank`` in local order, an int64 tensor of seq / cp entries.

        Args:
            rank: a rank of the group.
        """
        L = self.chunk
        return torch.cat([torch.arange(c * L, (c + 1) * L) for c in self.chunks_of(rank)])

    def shard(self, x: torch.Tensor, rank: int, dim: int) -> torch.Tensor:
        """Rank ``rank``'s tokens of a full sequence tensor ``x`` along ``dim`` (a copy).

        Args:
            x: a tensor whose ``dim`` has ``seq`` entries.
            rank: a rank of the group.
            dim: the sequence dim.
        """
        return x.index_select(dim, self.positions(rank).to(x.device)).contiguous()

    def unshard(self, parts: Sequence[torch.Tensor], dim: int) -> torch.Tensor:
        """The full sequence tensor from every rank's shard (rank order), the inverse of ``shard``.

        Args:
            parts: one shard per rank.
            dim: the sequence dim.
        """
        out = torch.empty_like(torch.cat(list(parts), dim=dim))
        for r, p in enumerate(parts):
            out.index_copy_(dim, self.positions(r).to(p.device), p)
        return out


# ----------------------------------------------------------------------------- links


class Links:
    """Point to point messages and an all gather between the ranks of one context parallel group.

    Every message has a (source, destination, tag) key that occurs once per call, so the order in which
    messages are posted or arrive never matters. ``sent_bytes`` counts what this rank put on the wire.
    """

    rank: int
    world: int

    def __init__(self) -> None:
        self.sent_bytes = 0
        self.sent_messages = 0

    def isend(self, t: torch.Tensor, dst: int, tag: int):
        """Start sending ``t`` to rank ``dst`` under ``tag``; returns a handle whose ``wait()`` completes it.

        Args:
            t: the tensor (not changed until the handle completes).
            dst: destination rank.
            tag: the message tag.
        """
        raise NotImplementedError("[TS1793] a Links subclass must define isend")

    def irecv(self, shape, dtype, device, src: int, tag: int):
        """Start receiving a tensor from ``src`` under ``tag``; ``wait()`` returns it on ``device``.

        Args:
            shape: the tensor's shape.
            dtype: its dtype.
            device: where the result goes.
            src: source rank.
            tag: the message tag.
        """
        raise NotImplementedError("[TS1793] a Links subclass must define irecv")

    def all_gather(self, t: torch.Tensor) -> List[torch.Tensor]:
        """Every rank's ``t`` (same shape on every rank), in rank order.

        Args:
            t: this rank's tensor.
        """
        raise NotImplementedError("[TS1793] a Links subclass must define all_gather")

    def _count(self, t: torch.Tensor) -> None:
        self.sent_bytes += t.numel() * t.element_size()
        self.sent_messages += 1


class _Done:
    def __init__(self, value=None) -> None:
        self.value = value

    def wait(self):
        return self.value

    def done(self) -> bool:
        return True


class _BoxRecv:
    # Handles are plain instances of module level classes: a class made per call sits in a reference
    # cycle, so the tensor it held stayed alive until the cyclic collector ran (measured: per rank peak
    # memory did not fall with cp).
    __slots__ = ("box", "device")

    def __init__(self, box, device) -> None:
        self.box, self.device = box, device

    def wait(self):
        return self.box.get(timeout=300).to(self.device)


class _WorkSend:
    __slots__ = ("work", "buf")

    def __init__(self, work, buf) -> None:
        self.work, self.buf = work, buf

    def wait(self):
        self.work.wait()
        self.buf = None

    def done(self) -> bool:
        if self.buf is not None and self.work.is_completed():
            self.buf = None
        return self.buf is None


class _WorkRecv:
    __slots__ = ("work", "buf", "device")

    def __init__(self, work, buf, device) -> None:
        self.work, self.buf, self.device = work, buf, device

    def wait(self):
        self.work.wait()
        buf, self.buf = self.buf, None
        return buf.to(self.device)


def _settle(sends: list, key) -> list:
    """Complete the sends whose receiver consumes them at a schedule key below ``key`` and drop them, so
    their buffers are freed while the schedule runs (holding every send to the end kept O(seq) of
    relayed tiles per rank; gloo marks a send complete only in ``wait``). Waiting is safe: keys are
    unique per rank pair and the receiver of such a send has already passed that key or is posting
    the receive, so a wait never closes a cycle (docs/CONTEXT_PARALLEL.md, Schedule)."""
    keep = []
    for k, h in sends:
        if k < key:
            h.wait()
        else:
            keep.append((k, h))
    return keep


class SoloLinks(Links):
    """The links of a group of one rank (cp = 1): no message is ever sent."""

    def __init__(self) -> None:
        super().__init__()
        self.rank, self.world = 0, 1

    def isend(self, t, dst, tag):
        """See ``Links.isend``."""
        raise RuntimeError("[TS1793] cp = 1 sends no message")

    def irecv(self, shape, dtype, device, src, tag):
        """See ``Links.irecv``."""
        raise RuntimeError("[TS1793] cp = 1 receives no message")

    def all_gather(self, t):
        """See ``Links.all_gather``."""
        return [t.clone()]


class ThreadHub:
    """Mailboxes shared by the ``ThreadLinks`` of one group (ranks as threads of this process).

    Args:
        world: ranks in the group.
        jitter: the largest random delay, in seconds, before a sent message becomes visible (0: none).
            Delays shuffle arrival order, which must not change a bit of the result.
        seed: seed of the delays.
    """

    def __init__(self, world: int, jitter: float = 0.0, seed: int = 0) -> None:
        self.world = world
        self.jitter = jitter
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.boxes: Dict[Tuple[int, int, int], "queue.Queue"] = {}
        self.barrier = threading.Barrier(world)
        self.slots: List[Optional[torch.Tensor]] = [None] * world

    def box(self, key):
        """The mailbox of one (source, destination, tag) key.

        Args:
            key: (source, destination, tag).
        """
        with self.lock:
            if key not in self.boxes:
                self.boxes[key] = queue.Queue()
            return self.boxes[key]

    def delay(self) -> float:
        """A random delivery delay in seconds."""
        with self.lock:
            return self.rng.uniform(0.0, self.jitter) if self.jitter else 0.0


class ThreadLinks(Links):
    """Links between ranks that are threads of this process (tests; random delays shuffle arrivals).

    Args:
        hub: the group's ``ThreadHub``.
        rank: this thread's rank.
    """

    def __init__(self, hub: ThreadHub, rank: int) -> None:
        super().__init__()
        self.hub, self.rank, self.world = hub, rank, hub.world

    def isend(self, t, dst, tag):
        """See ``Links.isend``."""
        self._count(t)
        msg = t.detach().clone()
        box = self.hub.box((self.rank, dst, tag))
        d = self.hub.delay()
        if d:
            timer = threading.Timer(d, box.put, args=(msg,))
            timer.daemon = True
            timer.start()
        else:
            box.put(msg)
        return _Done()

    def irecv(self, shape, dtype, device, src, tag):
        """See ``Links.irecv``."""
        return _BoxRecv(self.hub.box((src, self.rank, tag)), device)

    def all_gather(self, t):
        """See ``Links.all_gather``."""
        self.hub.barrier.wait()
        self.hub.slots[self.rank] = t.detach().clone()
        self.hub.barrier.wait()
        out = [s.clone().to(t.device) for s in self.hub.slots]
        self.hub.barrier.wait()
        return out


class GlooLinks(Links):
    """Links over torch.distributed (the default group, already initialized). With gloo a CUDA tensor
    goes through a host copy, as ``DeviceComm`` does; with NCCL tags are ignored by the library, so
    use gloo (the context parallel schedule relies on tags)."""

    def __init__(self) -> None:
        import torch.distributed as dist

        super().__init__()
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.wire = torch.device("cpu") if dist.get_backend() == "gloo" else None

    def isend(self, t, dst, tag):
        """See ``Links.isend``."""
        import torch.distributed as dist

        self._count(t)
        x = t.detach().to(self.wire or t.device).contiguous().clone()
        return _WorkSend(dist.isend(x, dst, tag=tag), x)

    def irecv(self, shape, dtype, device, src, tag):
        """See ``Links.irecv``."""
        import torch.distributed as dist

        buf = torch.empty(tuple(shape), dtype=dtype, device=self.wire or device)
        return _WorkRecv(dist.irecv(buf, src, tag=tag), buf, device)

    def all_gather(self, t):
        """See ``Links.all_gather``."""
        import torch.distributed as dist

        x = t.detach().to(self.wire or t.device).contiguous()
        bufs = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(bufs, x)
        return [b.to(t.device) for b in bufs]


# ----------------------------------------------------------------------------- tile kernels


def _fwd_tile(st, qi, kj, vj, mask, scale):
    """Fold key tile j into query tile i's online softmax state (m, l, acc), canonical formula."""
    m_old, l_old, a_old = st
    s = torch.matmul(qi, kj.transpose(-1, -2)) * scale
    if mask is not None:
        s = s.masked_fill(~mask, NEG_INF)
    m_new = torch.maximum(m_old, s.amax(-1))
    base = torch.where(m_new == NEG_INF, torch.zeros_like(m_new), m_new)
    alpha = torch.exp(m_old - base)
    p = torch.exp(s - base.unsqueeze(-1))
    l_new = l_old * alpha + p.sum(-1)
    a_new = a_old * alpha.unsqueeze(-1) + torch.matmul(p, vj)
    if mask is not None:
        rows = mask.any(-1)                     # rows with no allowed key keep their state exactly
        m_new = torch.where(rows, m_new, m_old)
        l_new = torch.where(rows, l_new, l_old)
        a_new = torch.where(rows.unsqueeze(-1), a_new, a_old)
    return m_new, l_new, a_new


def _bwd_tile(qi, kj, vj, doi, lsei, deltai, mask, scale, dq, dk, dv):
    """One (query tile, key tile) pair of the backward: returns dq_i, dk_j, dv_j with this pair folded in."""
    s = torch.matmul(qi, kj.transpose(-1, -2)) * scale
    if mask is not None:
        s = s.masked_fill(~mask, NEG_INF)
    p = torch.exp(s - lsei.unsqueeze(-1))
    dv_new = dv + torch.matmul(p.transpose(-1, -2), doi)
    dp = torch.matmul(doi, vj.transpose(-1, -2))
    ds = p * (dp - deltai.unsqueeze(-1)) * scale
    dq_new = dq + torch.matmul(ds, kj)
    dk_new = dk + torch.matmul(ds.transpose(-1, -2), qi)
    if mask is not None:
        rows = mask.any(-1).unsqueeze(-1)
        cols = mask.any(-2).unsqueeze(-1)
        dq_new = torch.where(rows, dq_new, dq)
        dk_new = torch.where(cols, dk_new, dk)
        dv_new = torch.where(cols, dv_new, dv)
    return dq_new, dk_new, dv_new


# ----------------------------------------------------------------------------- schedule helpers


def _tiles(x: torch.Tensor, block: int) -> List[torch.Tensor]:
    """[BH, n, D] -> n / block separate contiguous [BH, block, D] tiles (fresh storage each)."""
    return [x[:, i * block:(i + 1) * block].contiguous().clone() for i in range(x.shape[1] // block)]


def _dense_need(lay: ContextLayout) -> torch.Tensor:
    """need[c, j]: chunk c has a query tile that sees key tile j (causal)."""
    t = lay.tiles_per_chunk
    j = torch.arange(lay.tiles)
    return torch.stack([j < (c + 1) * t for c in range(2 * lay.cp)])


def _tile_mask(lay, select, li, gi, gj, device="cpu"):
    """The [block, block] boolean mask of local query tile li (global gi) against key tile gj, or None
    when every pair is allowed (dense, below the diagonal)."""
    B = lay.block
    if select is None:
        if gi == gj:
            return torch.ones(B, B, dtype=torch.bool, device=device).tril()
        return None
    return select[li * B:(li + 1) * B, gj * B:(gj + 1) * B]


def _need_table(lay, links, select, visit_all) -> torch.Tensor:
    """need[c, j] for every chunk: the dense causal table, or for sparse attention the chunks whose
    selected keys hit tile j (each rank computes its two rows; one all gather)."""
    if select is None or visit_all:
        return _dense_need(lay)
    B, L = lay.block, lay.chunk
    rows = []
    for half in range(2):
        sel = select[half * L:(half + 1) * L]                         # [L, S]
        rows.append(sel.reshape(L, lay.tiles, B).any(-1).any(0))
    mine = torch.stack(rows).to(torch.uint8)
    parts = links.all_gather(mine.to(select.device)) if lay.cp > 1 else [mine]
    need = torch.zeros(2 * lay.cp, lay.tiles, dtype=torch.bool)
    for r, p in enumerate(parts):
        a, b = lay.chunks_of(r)
        need[a], need[b] = p[0].bool().cpu(), p[1].bool().cpu()
    return need


def _visits(lay, select, visit_all, li, gi, gj, device="cpu"):
    """Whether query tile gi visits key tile gj, and its mask."""
    if gj > gi:
        return False, None
    mask = _tile_mask(lay, select, li, gi, gj, device)
    if mask is not None and select is not None and not visit_all and not bool(mask.any()):
        return False, None
    return True, mask


# ----------------------------------------------------------------------------- forward


@dataclasses.dataclass
class ContextSaved:
    """What the forward keeps for the backward on one rank: the layout, its tiles, the output and the
    log sum exp per query row, and the sparse selection."""

    lay: ContextLayout
    rank: int
    q: List[torch.Tensor]
    k: List[torch.Tensor]
    v: List[torch.Tensor]
    o: List[torch.Tensor]
    lse: List[torch.Tensor]
    scale: float
    select: Optional[torch.Tensor]
    visit_all: bool
    need: torch.Tensor
    visits: int = 0


def cp_attention_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lay: ContextLayout, links: Links, *,
                         scale: Optional[float] = None, select: Optional[torch.Tensor] = None,
                         visit_all: bool = False, order: str = "canonical"):
    """Causal attention of this rank's queries over the whole sequence, bitwise the same at every cp.

    Args:
        q: this rank's queries [BH, seq / cp, D] in local order (``ContextLayout.shard``); k and v alike.
        k: this rank's keys.
        v: this rank's values.
        lay: the layout.
        links: this rank's ``Links`` (``SoloLinks`` for cp = 1).
        scale: score scale, default 1 / sqrt(D).
        select: None for dense causal attention, or a bool [seq / cp, seq] mask of the keys each local
            query reads (causal, for example ``select_topk_keys``): sparse attention.
        visit_all: with ``select``, visit every causal tile (the dense masked computation) instead of
            only the tiles holding a selected key; the bits are the same.
        order: "canonical", or "arrival" (fold key tiles in the order a ring of ranks receives them;
            NOT cp invariant, kept as the tests' negative control; it gathers every key, O(seq) memory).

    Returns:
        (o [BH, seq / cp, D], lse [BH, seq / cp], saved) with ``saved`` for ``cp_attention_backward``.
    """
    lay_rank = links.rank
    D = q.shape[-1]
    scale = float(scale if scale is not None else D ** -0.5)
    B = lay.block
    qt, kt, vt = _tiles(q, B), _tiles(k, B), _tiles(v, B)
    glob = lay.local_tiles(lay_rank)
    where = {g: li for li, g in enumerate(glob)}
    need = _need_table(lay, links, select, visit_all)
    BH = q.shape[0]
    st = [(torch.full((BH, B), NEG_INF, dtype=q.dtype, device=q.device),
           torch.zeros(BH, B, dtype=q.dtype, device=q.device),
           torch.zeros(BH, B, D, dtype=q.dtype, device=q.device)) for _ in glob]

    count = [0]

    def fold(gj, kj, vj):
        for li, gi in enumerate(glob):
            ok, mask = _visits(lay, select, visit_all, li, gi, gj, q.device)
            if ok:
                st[li] = _fwd_tile(st[li], qt[li], kj, vj, mask, scale)
                count[0] += 1

    if order == "arrival":
        allk = links.all_gather(k) if lay.cp > 1 else [k]
        allv = links.all_gather(v) if lay.cp > 1 else [v]
        for step in range(lay.cp):
            src = (lay_rank - step) % lay.cp
            ks, vs = _tiles(allk[src], B), _tiles(allv[src], B)
            for n, gj in enumerate(lay.local_tiles(src)):
                fold(gj, ks[n], vs[n])
    elif order == "canonical":
        _forward_relay(lay, links, need, glob, where, kt, vt, fold)
    else:
        raise ValueError(f"[TS1793] order {order!r}: canonical or arrival")

    o, lse = [], []
    for m, l, a in st:
        o.append(a / l.unsqueeze(-1))
        base = torch.where(m == NEG_INF, torch.zeros_like(m), m)
        lse.append(base + torch.log(l))
    saved = ContextSaved(lay, lay_rank, qt, kt, vt, o, lse, scale, select, visit_all, need, count[0])
    return torch.cat(o, dim=1), torch.cat(lse, dim=1), saved


def _route(lay, need, gj) -> List[int]:
    """Ranks that need key tile gj, owner first, then in the order of the chunks that need it."""
    owner = lay.owner(lay.chunk_of_tile(gj))
    out = [owner]
    for c in range(2 * lay.cp):
        r = lay.owner(c)
        if need[c, gj] and r not in out:
            out.append(r)
    return out


def _forward_relay(lay, links, need, glob, where, kt, vt, fold):
    """Key tiles in increasing global order; each is relayed owner -> next consumer -> ... (tag 4 j)."""
    me = links.rank
    sends = []
    shape = (2,) + tuple(kt[0].shape)
    for gj in range(lay.tiles):
        sends = _settle(sends, gj)
        route = _route(lay, need, gj)
        if me not in route:
            continue
        pos = route.index(me)
        if pos == 0:
            kv = torch.stack([kt[where[gj]], vt[where[gj]]])
        else:
            kv = links.irecv(shape, kt[0].dtype, kt[0].device, route[pos - 1], 4 * gj).wait()
        if pos + 1 < len(route):
            sends.append((gj, links.isend(kv, route[pos + 1], 4 * gj)))
        fold(gj, kv[0], kv[1])
    for _, h in sends:
        h.wait()


# ----------------------------------------------------------------------------- backward


def cp_attention_backward(do: torch.Tensor, saved: ContextSaved, links: Links):
    """Gradients of ``cp_attention_forward`` with the saved log sum exp, bitwise the same at every cp.

    Args:
        do: gradient of this rank's output, [BH, seq / cp, D].
        saved: the forward's ``ContextSaved``.
        links: the same links as the forward.

    Returns:
        (dq, dk, dv), each [BH, seq / cp, D] in local order.
    """
    lay, me, B = saved.lay, links.rank, saved.lay.block
    glob = lay.local_tiles(me)
    where = {g: li for li, g in enumerate(glob)}
    dot = _tiles(do, B)
    delta = [(dot[li] * saved.o[li]).sum(-1) for li in range(len(glob))]
    dq = [torch.zeros_like(t) for t in saved.q]
    dk_out: Dict[int, torch.Tensor] = {}
    dv_out: Dict[int, torch.Tensor] = {}
    need = saved.need
    proto = saved.k[0]
    T = lay.tiles_per_chunk

    # chains: for key tile j, the chunks that need it, increasing
    def chain(gj):
        return [c for c in range(2 * lay.cp) if need[c, gj]]

    # this rank's jobs (key tile, query chunk), ordered by (j + chunk, chunk): every message a job waits
    # for comes from a job with a smaller key, so no rank waits on a cycle, and the chain of tile j
    # runs one step behind across chunks while each rank works on other tiles.
    jobs = []
    for c in lay.chunks_of(me):
        for gj in range(lay.tiles):
            if need[c, gj]:
                jobs.append((gj + c, c, gj))
    jobs.sort()
    sends = []
    finals = {}
    local = {}
    # the owner posts its start messages and its final receives up front (its own tiles; no extra wait)
    for gj in range(lay.tiles):
        if lay.owner(lay.chunk_of_tile(gj)) != me:
            continue
        ch = chain(gj)
        kv = torch.stack([saved.k[where[gj]], saved.v[where[gj]]])
        if not ch:
            dk_out[gj], dv_out[gj] = torch.zeros_like(proto), torch.zeros_like(proto)
            continue
        first = lay.owner(ch[0])
        if first != me:
            sends.append(((gj + ch[0], ch[0]), links.isend(kv, first, 4 * gj + 3)))
        else:
            local[(gj, ch[0])] = torch.cat([kv, torch.zeros_like(kv)])
        last = lay.owner(ch[-1])
        if last != me:
            finals[gj] = links.irecv((2,) + tuple(proto.shape), proto.dtype, proto.device, last, 4 * gj + 2)

    for key, c, gj in jobs:
        sends = _settle(sends, (key, c))
        ch = chain(gj)
        pos = ch.index(c)
        if (gj, c) in local:
            msg = local.pop((gj, c))
        elif pos == 0:
            kv = links.irecv((2,) + tuple(proto.shape), proto.dtype, proto.device,
                             lay.owner(lay.chunk_of_tile(gj)), 4 * gj + 3).wait()
            msg = torch.cat([kv, torch.zeros_like(kv)])
        else:
            msg = links.irecv((4,) + tuple(proto.shape), proto.dtype, proto.device, lay.owner(ch[pos - 1]),
                              4 * gj + 1).wait()
        kj, vj, dkj, dvj = msg[0], msg[1], msg[2], msg[3]
        for n in range(T):
            gi = c * T + n
            li = where[gi]
            ok, mask = _visits(lay, saved.select, saved.visit_all, li, gi, gj, proto.device)
            if ok:
                dq[li], dkj, dvj = _bwd_tile(saved.q[li], kj, vj, dot[li], saved.lse[li], delta[li], mask,
                                              saved.scale, dq[li], dkj, dvj)
        if pos + 1 < len(ch):
            nxt = lay.owner(ch[pos + 1])
            out = torch.stack([kj, vj, dkj, dvj])
            if nxt == me:
                local[(gj, ch[pos + 1])] = out
            else:
                sends.append(((gj + ch[pos + 1], ch[pos + 1]), links.isend(out, nxt, 4 * gj + 1)))
        else:
            owner = lay.owner(lay.chunk_of_tile(gj))
            if owner == me:
                dk_out[gj], dv_out[gj] = dkj, dvj
            else:
                sends.append(((-1, -1), links.isend(torch.stack([dkj, dvj]), owner, 4 * gj + 2)))  # recv posted
    for gj, h in finals.items():
        r = h.wait()
        dk_out[gj], dv_out[gj] = r[0], r[1]
    for _, h in sends:
        h.wait()
    dqc = torch.cat(dq, dim=1)
    dkc = torch.cat([dk_out[g] for g in glob], dim=1)
    dvc = torch.cat([dv_out[g] for g in glob], dim=1)
    return dqc, dkc, dvc


# ----------------------------------------------------------------------------- sparse selection


def select_topk_keys(index_q: torch.Tensor, index_k: torch.Tensor, weights: torch.Tensor, positions: torch.Tensor,
                     topk: int, block: int) -> torch.Tensor:
    """The keys each query reads under a token sparse indexer: the ``topk`` best causal keys by
    score_ts = sum_h weights[h, t] * relu(index_q[h, t] . index_k[s]), ties by ``truestar.moe.TIE_RULE``
    (larger first, equal scores to the lower key index). Rows are scored ``block`` at a time, so a row's
    score has the same bits at every cp.

    Args:
        index_q: indexer queries of this rank's tokens, [H_I, n, d_I].
        index_k: indexer keys of the whole sequence, [seq, d_I] (an all gather of every rank's keys).
        weights: per head weights of this rank's tokens, [H_I, n].
        positions: global positions of this rank's tokens, [n] (``ContextLayout.positions``).
        topk: keys per query (a query with fewer causal keys reads all of them).
        block: rows scored per product, the layout's block.

    Returns:
        A bool [n, seq] mask.
    """
    from ..moe.routing import route_topk

    n, S = index_q.shape[1], index_k.shape[0]
    out = torch.zeros(n, S, dtype=torch.bool, device=index_q.device)
    cols = torch.arange(S, device=index_q.device)
    kT = index_k.transpose(0, 1).contiguous()
    for i in range(0, n, block):
        qi = index_q[:, i:i + block].contiguous()
        sc = torch.relu(torch.matmul(qi, kT))                               # [H_I, block, S]
        sc = (sc * weights[:, i:i + block].unsqueeze(-1)).sum(0)            # [block, S]
        pos = positions[i:i + block].to(index_q.device)
        causal = cols.unsqueeze(0) <= pos.unsqueeze(1)
        sc = sc.masked_fill(~causal, NEG_INF)
        vals, idx = route_topk(sc, min(topk, S), dim=-1)
        keep = vals > NEG_INF
        rows = torch.arange(idx.shape[0], device=idx.device).unsqueeze(1).expand_as(idx)
        out[i + rows[keep], idx[keep]] = True
    return out


# ----------------------------------------------------------------------------- canonical weight gradient sums


def tree_over_tiles(partials: Sequence[torch.Tensor], lay: ContextLayout, links: Links) -> torch.Tensor:
    """The sum over every tile of the sequence of per tile partials, by the pairwise tree over the
    global tile index: each rank sums its two chunks (aligned subtrees), one all gather of the 2 cp
    roots, and the same top of the tree on every rank. Needs seq / block a power of two.

    Args:
        partials: this rank's per tile values in local order (``ContextLayout.local_tiles``).
        lay: the layout.
        links: this rank's links.

    Returns:
        The sum, the same bits on every rank and at every cp.
    """
    n = lay.tiles
    if n & (n - 1):
        raise ValueError(f"[TS1792] tree_over_tiles: seq / block = {n} tiles is not a power of two, so a chunk is not "
                         "an aligned subtree of the canonical tree; pick seq and block so it is")
    T = lay.tiles_per_chunk
    roots = torch.stack([ptree(torch.stack(list(partials[h * T:(h + 1) * T])), 0) for h in range(2)])
    parts = links.all_gather(roots) if lay.cp > 1 else [roots]
    by_chunk: List[Optional[torch.Tensor]] = [None] * (2 * lay.cp)
    for r, p in enumerate(parts):
        a, b = lay.chunks_of(r)
        by_chunk[a], by_chunk[b] = p[0], p[1]
    return ptree(torch.stack(by_chunk), 0)


# ----------------------------------------------------------------------------- running ranks as threads


def run_threads(cp: int, fn, *, jitter: float = 0.0, seed: int = 0, timeout: float = 600.0):
    """Run ``fn(links)`` on cp ranks that are threads of this process; returns the results in rank order.
    torch's intra op thread count is the caller's again afterwards: a rank job sets it to 1 for its
    process (context_train.rank_job, memory_job), and with ranks as threads that process is this one,
    for the rest of its life (on an A10G suite worker the compiled CPU training step of a later test
    then ran its MKL matmuls on 1 thread instead of 2, tests/test_dp_memory.py, 2026-12-09).

    Args:
        cp: ranks.
        fn: called with each rank's ``Links``.
        jitter: random message delays up to this many seconds (shuffles arrival order).
        seed: seed of the delays.
        timeout: seconds to wait for every rank.
    """
    threads = torch.get_num_threads()
    try:
        return _run_threads(cp, fn, jitter=jitter, seed=seed, timeout=timeout)
    finally:
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)


def _run_threads(cp: int, fn, *, jitter: float = 0.0, seed: int = 0, timeout: float = 600.0):
    if cp == 1:
        return [fn(SoloLinks())]
    hub = ThreadHub(cp, jitter, seed)
    out: List[object] = [None] * cp
    err: List[Optional[BaseException]] = [None] * cp

    def body(r):
        try:
            out[r] = fn(ThreadLinks(hub, r))
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            err[r] = exc

    ts = [threading.Thread(target=body, args=(r,), daemon=True) for r in range(cp)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join(max(1.0, timeout - (time.time() - t0)))
    for r, e in enumerate(err):
        if e is not None:
            raise RuntimeError(f"[TS1794] context parallel rank {r} of {cp} failed: {type(e).__name__}: {e}") from e
    if any(t.is_alive() for t in ts):
        raise RuntimeError(f"[TS1794] context parallel ranks ({cp}) did not finish in {timeout} s")
    return out


__all__ = ["ContextLayout", "Links", "SoloLinks", "ThreadHub", "ThreadLinks", "GlooLinks", "ContextSaved",
           "cp_attention_forward", "cp_attention_backward", "select_topk_keys", "tree_over_tiles", "run_threads"]
