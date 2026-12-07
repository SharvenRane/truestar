"""State sharded over data parallel replicas: each replica keeps a slice of the optimizer state (and
optionally of the parameters) instead of a full copy.

All trained parameters of a rank are laid out in one flat vector, in registration order, padded with
zeros to a multiple of the group size n. Replica i owns entries [i * per, (i + 1) * per). One step:

1. the flat gradient is reduce scattered over the group: replica i receives the sum over replicas
   of its own slice only;
2. the squared norm of the slice is summed over the group (and over tp, by the caller) for clipping;
3. the optimizer steps one flat parameter, the slice, with its own state; SGD and AdamW act per
   element, so the slice steps exactly as the same entries of the whole tensors would;
4. the updated slices are all gathered and written back into the parameters (level 1), or kept as
   the only copy until the next step gathers them for compute (level 2).

Optimizer state per replica is 1/n of the unsharded state; with level 2 the parameters between
steps are too. Written from the description above, no code from any sharding library.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .devices import meet_first_step


class FlatShard:
    """The trainable parameters of a module as one flat vector split into equal shards, one per rank of
    the group (padded to a multiple of the group size).

    Args:
        params: the named parameters; those that need no gradient are left out.
        group_rank: this rank's position in the group.
        group_size: the ranks in the group.
    """
    def __init__(self, params: Sequence[Tuple[str, torch.nn.Parameter]], group_rank: int, group_size: int):
        self.params = [(n, p) for n, p in params if p.requires_grad]
        self.sizes = [p.numel() for _, p in self.params]
        self.shapes = [tuple(p.shape) for _, p in self.params]
        self.total = sum(self.sizes)
        self.n = group_size
        self.per = -(-self.total // group_size)
        self.padded = self.per * group_size
        self.lo, self.hi = group_rank * self.per, (group_rank + 1) * self.per
        ref = self.params[0][1]
        self.dtype, self.device = ref.dtype, ref.device

    def _cat(self, ts: List[Optional[torch.Tensor]]) -> torch.Tensor:
        parts = [(t.reshape(-1) if t is not None else torch.zeros(k, dtype=self.dtype, device=self.device))
                 for t, k in zip(ts, self.sizes)]
        if self.padded > self.total:
            parts.append(torch.zeros(self.padded - self.total, dtype=self.dtype, device=self.device))
        return torch.cat(parts)

    def flat_params(self) -> torch.Tensor:
        """Every parameter, flattened and concatenated (padded), detached."""
        return self._cat([p.detach() for _, p in self.params])

    def flat_grads(self) -> torch.Tensor:
        """Every parameter's gradient, flattened and concatenated (padded)."""
        return self._cat([p.grad for _, p in self.params])

    def flat_mask(self, keep) -> torch.Tensor:
        """1 for entries of parameters where keep(name) is true, else 0 (for norms counted once)."""
        return self._cat([torch.full((k,), 1.0 if keep(n) else 0.0, dtype=self.dtype, device=self.device)
                          for (n, _), k in zip(self.params, self.sizes)])

    def mine(self, flat: torch.Tensor) -> torch.Tensor:
        """This rank's shard of a flat vector.

        Args:
            flat: the flat vector.

        Returns:
            The view of entries ``lo`` to ``hi``.
        """
        return flat[self.lo:self.hi]

    def pieces(self, flat: torch.Tensor) -> List[torch.Tensor]:
        """Views of a flat vector in each parameter's shape, in order.

        Args:
            flat: the flat vector.

        Returns:
            The views.
        """
        out, off = [], 0
        for k, sh in zip(self.sizes, self.shapes):
            out.append(flat[off:off + k].view(sh))
            off += k
        return out

    def write_params(self, flat: torch.Tensor) -> None:
        """Make every parameter a view of `flat` (one buffer, no copy per parameter)."""
        for (_, p), piece in zip(self.params, self.pieces(flat)):
            p.data = piece

    def release_params(self) -> None:
        """Drop the full parameters (level 2 between steps): each becomes an empty tensor."""
        for _, p in self.params:
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)

    def state_bytes(self, slots: int) -> int:
        """Bytes of optimizer state for this shard.

        Args:
            slots: state tensors per parameter entry (2 for Adam).

        Returns:
            The bytes.
        """
        return slots * self.per * torch.empty((), dtype=self.dtype).element_size()


# ----------------------------------------------------------------------------- whole tensor shards (the native step)
#
# FlatShard cuts the flat parameter vector into equal slices, so a tensor can straddle two replicas.
# That balances the shards exactly, but a cut tensor cannot give the single device bits where the
# single device program reduces over the whole tensor: its gradient norm is `sum(g * g)` of the
# tensor, and a sum of two partial sums is another association. The native training step
# (`truestar.train_step(..., shard=1)`) therefore shards by whole tensors: the steps above, but a
# replica owns tensors, not entries. The owner runs the update ops of the single device program on
# the same shapes, and computes each owned tensor's share of the norm with the single device ops; the
# shares are combined in parameter order. Nothing is associated differently, so the step is bitwise
# the unsharded data parallel step, clipping included (exact statement per executor: docs/TRAINING.md,
# Several devices). The price is balance (see `assign_owners`).


_ALIGN = 64   # entries: pieces start on a 256 byte boundary (float32), as in the bucket sums of native.py


def assign_owners(sizes: Sequence[int], world: int) -> List[int]:
    """The replica that owns each parameter tensor: a pure function of the sizes and the replica count,
    so every replica computes the same table without a collective. Largest tensor first, each to the
    replica that holds the fewest bytes so far (ties: the lowest tensor index, the lowest replica).
    The largest shard is at most total / world plus the largest tensor."""
    owner = [0] * len(sizes)
    load = [0] * max(1, int(world))
    for i in sorted(range(len(sizes)), key=lambda j: (-int(sizes[j]), j)):
        r = min(range(len(load)), key=lambda q: (load[q], q))
        owner[i] = r
        load[r] += int(sizes[i])
    return owner


def _count(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def gather_owned(comm, owner: Sequence[int], shapes: Sequence[Tuple[int, ...]], dtypes: Sequence[torch.dtype],
                 mine: Sequence[torch.Tensor], device, what: str) -> List[torch.Tensor]:
    """Every tensor of a list whose tensors are each held by one replica (`owner`): this replica passes
    the ones it owns (`mine`, in index order) and gets all of them, in index order (step 4 above).

    One all gather per dtype: a replica's tensors of that dtype laid in one row, rows padded with zeros
    to the longest. Values are copied, never added, so what comes back is bit for bit what the owner
    computed, on every replica. Every tensor starts on a 64 entry boundary of a fresh buffer, as a tensor
    of its own would (the bucket sums of native.py do the same): compiled kernels and BLAS pick their
    vector head and tail by address."""
    world, me = comm.world, comm.rank
    group = tuple(range(world))
    out: List[Optional[torch.Tensor]] = [None] * len(owner)
    held = dict(zip([i for i, o in enumerate(owner) if o == me], mine))
    pad = lambda k: -(-k // _ALIGN) * _ALIGN   # noqa: E731
    for dt in dict.fromkeys(dtypes):
        rows = [[i for i, d in enumerate(dtypes) if d == dt and owner[i] == r] for r in range(world)]
        c = max(_ALIGN, max(sum(pad(_count(shapes[i])) for i in row) for row in rows))
        row = torch.zeros(c, dtype=dt, device=device)
        off = 0
        for i in rows[me]:
            k = _count(shapes[i])
            row[off:off + k] = held[i].reshape(-1)
            off += pad(k)
        name = str(dt).replace("torch.", "")
        got = comm.all_gather(row.reshape(1, c), group, 0, f"{what} ({name}, {c} entries per replica)")
        for r in range(world):
            off = 0
            for i in rows[r]:
                k = _count(shapes[i])
                out[i] = got[r, off:off + k].view(tuple(shapes[i]))
                off += pad(k)
    return out


class ShardSum:
    """Step 1 above for whole tensor shards, with the interface of native.BucketSum: the sums of a data
    parallel step after which a replica holds the summed gradient of the tensors it owns and no other.

    One flat buffer of world equal regions; region r holds the gradients of the tensors replica r owns
    (reverse parameter order, pieces aligned). `add` writes the micro batch gradients in place (a copy
    for the first micro batch, an in place add after). `finish` reduce scatters the buffer: replica r
    receives the sum over replicas of region r only (with the fixed order the rank order sum of every
    entry, the additions an all reduce makes for that entry), divides it once by `count`, and returns
    views for the tensors it owns and None for the others. The loss is one scalar all reduce.

    The local buffer still holds the gradient of every parameter (a replica computes all of them, and
    the regions are padded to the largest shard). What shrinks to this replica's share is everything
    from the sum over replicas on: the summed gradient, the clipped gradient, and the bytes received
    (the all gather half of an all reduce is not made)."""

    def __init__(self, comm, owner: Sequence[int], accumulate: int):
        self.comm, self.owner, self.k = comm, list(owner), int(accumulate)
        self.group = tuple(range(comm.world))
        self.ready = False
        self.kept_entries = 0

    def setup(self, loss: torch.Tensor, grads: Sequence[torch.Tensor]) -> None:
        """Lay out the buffer for this step's loss and gradient shapes, dtypes and devices.

        Args:
            loss: the loss tensor.
            grads: the gradient tensors, in parameter order.

        Raises:
            FitError: TS826 when the gradients are not all one dtype on one device.
        """
        from ..fitting import FitError

        n = self.comm.world
        kinds = {(g.dtype, g.device) for g in grads}
        if len(kinds) > 1:
            raise FitError("sharded gradients need every gradient in one dtype on one device (one buffer is "
                           f"reduce scattered); this step has {sorted(str(k[0]) for k in kinds)}. Pass "
                           "shard_gradients=False: the gradients are then summed in buckets per dtype and only "
                           "the optimizer state is sharded", "TS826")
        self.sig = [(tuple(t.shape), t.dtype, t.device) for t in [loss] + list(grads)]
        self.where = {}
        ends = [0] * n
        for i in reversed(range(len(grads))):
            r = self.owner[i]
            self.where[i] = (r, ends[r], grads[i].numel())
            ends[r] += -(-grads[i].numel() // _ALIGN) * _ALIGN
        self.c = max(_ALIGN, max(ends))
        ref = grads[0] if grads else loss
        self.buf = torch.zeros(n * self.c, dtype=ref.dtype, device=ref.device)
        self.loss_buf = torch.zeros_like(loss)
        self.ready = True

    def matches(self, loss, grads) -> bool:
        """True when the buffer is laid out for exactly these shapes, dtypes and devices.

        Args:
            loss: the loss tensor.
            grads: the gradient tensors.
        """
        return self.ready and self.sig == [(tuple(t.shape), t.dtype, t.device) for t in [loss] + list(grads)]

    def begin(self) -> None:
        """Start a step. Nothing to reset."""
        pass

    def add(self, mb: int, i: int, t: torch.Tensor) -> None:
        """Accumulate one micro batch's tensor into its place in the buffer (copied for micro batch 0,
        added after).

        Args:
            mb: the micro batch index.
            i: the gradient index, or -1 for the loss.
            t: the tensor.
        """
        if i < 0:
            view = self.loss_buf
            src = t.reshape(view.shape)
        else:
            r, o, k = self.where[i]
            view = self.buf[r * self.c + o:r * self.c + o + k]
            src = t.reshape(-1)
        if mb == 0:
            view.copy_(src)
        else:
            view.add_(src)

    def finish(self, count: float, loss_shape, n_grads: int) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        """Reduce scatter over replicas, divide once by ``count`` and return the results.

        Args:
            count: the divisor of every sum (the step's count of samples or tokens).
            loss_shape: the loss's shape.
            n_grads: the number of gradients.

        Returns:
            The pair (loss, gradients).
            A gradient this replica does not own is None.
        """
        n, me = self.comm.world, self.comm.rank
        red = self.comm.reduce_scatter(self.buf.view(n, self.c), self.group, 0,
                                       f"native step gradient reduce scatter over replicas ({self.c} of "
                                       f"{self.buf.numel()} entries kept, sharded gradients)")
        red = red.reshape(-1)
        red.div_(count)
        loss = self.comm.all_reduce(self.loss_buf.reshape(1), self.group, "native step loss over replicas")
        loss = loss.div_(count).reshape(loss_shape)
        out: List[Optional[torch.Tensor]] = [None] * n_grads
        self.kept_entries = 0
        for i, (r, o, k) in self.where.items():
            if r == me:
                out[i] = red[o:o + k].view(self.sig[i + 1][0])
                self.kept_entries += k
        return loss, out


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def reduce_to_owners(comm, owner: Sequence[int], grads: Sequence[torch.Tensor], count: float,
                     what: str) -> List[Optional[torch.Tensor]]:
    """The sum over replicas of every tensor of `grads`, divided by `count`, kept only by the replica
    that owns it (`owner`); None for the others. One reduce scatter per dtype of a buffer of world equal
    regions, region r holding the tensors replica r owns (pieces on 64 entry boundaries): the layout of
    ShardSum, so every entry gets the rank order sum the data parallel step's reduce scatter makes."""
    n, me = comm.world, comm.rank
    group = tuple(range(n))
    out: List[Optional[torch.Tensor]] = [None] * len(grads)
    pad = lambda k: -(-k // _ALIGN) * _ALIGN   # noqa: E731
    for dt in dict.fromkeys(g.dtype for g in grads):
        idx = [i for i, g in enumerate(grads) if g.dtype == dt]
        ends = [0] * n
        where = {}
        for i in reversed(idx):
            r = owner[i]
            where[i] = (r, ends[r], grads[i].numel())
            ends[r] += pad(grads[i].numel())
        c = max(_ALIGN, max(ends))
        buf = torch.zeros(n * c, dtype=dt, device=grads[idx[0]].device)
        for i, (r, o, k) in where.items():
            buf[r * c + o:r * c + o + k] = grads[i].reshape(-1)
        name = str(dt).replace("torch.", "")
        red = comm.reduce_scatter(buf.view(n, c), group, 0, f"{what} ({name}, {c} of {n * c} entries kept)")
        red = red.reshape(-1)
        red.div_(count)
        for i, (r, o, k) in where.items():
            if r == me:
                out[i] = red[o:o + k].view(grads[i].shape)
    return out


class LayerShardStep:
    """Parameters sharded between steps and gathered one layer at a time (`truestar.train_step(loss,
    ..., data_parallel=comm, shard=2, layers=[(key, layer_fn), ...])`, docs/history/TRAINING_LOG.md, Sharded state).

    The model is written as a stack of layers, native functions in the form of pipeline stages
    (pipeline.StageProgram), and the loss that calls them in order. Between steps a replica holds the
    whole tensors it owns (`assign_owners`) and their optimizer slots, nothing else. One step, per
    micro batch: every layer in order gathers its parameters (`gather_owned`, values copied), runs its
    forward and frees them; the last layer keeps them for its backward. Then every layer in reverse
    order gathers again, runs its backward program (which recomputes its forward from the kept layer
    input, so no activation is stored), adds its weight gradients in micro batch order and frees the
    parameters. After the last micro batch a layer's gradient sum goes to the owners at once
    (`reduce_to_owners`) and the replica drops the rest. The update is the sharded gradient update of
    the pipeline step: the canonical norm from every tensor's share, each owner updating its tensors.

    Bitwise the data parallel step with sharded gradients (and the one device step built with
    canonical_norm=True) when the layers compose to the loss: the same ops on the same values and every
    sum in the same order. `peak` holds what the last step held at most, counted as the step runs:
    `gathered` bytes of parameters beyond this replica's own, `gradients` entries not yet reduced
    (entries, because the reference executor computes in float64)."""

    def __init__(self, loss_fn, layers: Sequence[Tuple[str, Any]], optimizer, comm, *, params: str = "p",
                 accumulate: int = 1, clip: Optional[float] = None, clip_value: Optional[float] = None,
                 clip_norm_type: float = 2.0, executor=None, static: Optional[Dict[str, Any]] = None):
        from ..fitting import FitError, Step
        from .pipeline import StageProgram, owner_by_entry

        if comm is None:
            raise FitError("shard=2 shards parameters over data parallel replicas: pass data_parallel=<communicator>",
                           "TS826")
        self.comm, self.k = comm, int(accumulate)
        if self.k < 1:
            raise FitError(f"accumulate must be at least 1, got {accumulate}")
        if len(layers) < 1:
            raise FitError("shard=2 with layers needs at least one layer", "TS826")
        keys = [k for k, _ in layers]
        self.keys, self.params_name = keys, params
        self.layer_of = owner_by_entry(loss_fn, params, keys, what="layer")
        self.step = Step(loss_fn, optimizer, params=params, clip=clip, clip_value=clip_value,
                         clip_norm_type=clip_norm_type, executor=executor, static=static, data_parallel=comm,
                         accumulate=self.k, shard=1, shard_gradients=True, _prepare_grad=False)
        st = self.step
        if comm.world < 2:
            raise FitError("shard=2 shards parameters over data parallel replicas; this communicator has one "
                           "replica: use train_step without shard", "TS826")
        self.idx = [[i for i, j in enumerate(self.layer_of) if j == q] for q in range(len(keys))]
        self.layers = []
        loss_batch = [n for n in loss_fn.py_signature.parameters if n != params and n not in (static or {})]
        self.batch_names = loss_batch
        for j, (key, fn) in enumerate(layers):
            want = [(st._p_shapes[i], st._p_dtypes[i]) for i in self.idx[j]]
            sp = StageProgram(fn, j, len(layers), params, static or {}, st.executor, want, key, f"layer {j}")
            extra = [n for n in sp.batch_names if n not in loss_batch]
            if extra:
                raise FitError(f"layer {j} ({fn.name}) reads batch values {extra} that the loss {loss_fn.name} does "
                               f"not take (its batch values: {loss_batch}); a layer reads them by name", "TS826")
            self.layers.append(sp)
        self.peak = {"gathered": 0, "gradients": 0}
        self.gathers = 0

    # ------------------------------------------------------------------ state

    def init(self, params):
        """The state before the first step from the whole parameter tree: this replica keeps the tensors
        it owns and their optimizer slots; an empty tensor stands in every other place."""
        from ..fitting import TrainState

        own = set(self.step._own)
        leaves = self.step._leaves_of(params)
        kept = [t if i in own else torch.empty(0, dtype=t.dtype, device=t.device) for i, t in enumerate(leaves)]
        return TrainState(self.step._unflatten_params(kept), self.step._owned_slots(params), 0, None, None)

    def gather_state(self, ts):
        """The whole training state on every replica (all gathers, so every replica calls it)."""
        from ..fitting import TrainState

        st = self.step
        leaves = st._leaves_of(ts.params)
        mine = [leaves[i] for i in st._own]
        full = gather_owned(self.comm, st._owner, st._p_shapes, [t.dtype for t in leaves], mine,
                            leaves[0].device, "parameter all gather over replicas (sharded parameters)")
        whole = st.gather_state(ts)
        return TrainState(st._unflatten_params(full), whole.opt, ts.step, None, None)

    def state_bytes(self, ts) -> Dict[str, int]:
        """Bytes this replica holds between steps (`params`, `optimizer`) against the whole state
        (`params_whole`, `optimizer_whole`), and the peaks of the last step (`gathered_peak`: gathered
        parameters beyond this replica's own; `gradient_entries_peak`: gradient entries not yet reduced)."""
        st = self.step
        out = st.state_bytes(ts)
        out["params"] = sum(_nbytes(t) for t in st._leaves_of(ts.params))
        out["params_whole"] = sum(_count(sh) * torch.empty((), dtype=d).element_size()
                                  for sh, d in zip(st._p_shapes, st._p_dtypes))
        out["gathered_peak"], out["gradient_entries_peak"] = self.peak["gathered"], self.peak["gradients"]
        return out

    # ------------------------------------------------------------------ one step

    def _batch(self, batch, batch_kw) -> Dict[str, Any]:
        from ..fitting import FitError

        if len(batch) > len(self.batch_names):
            raise FitError(f"{len(batch)} batch values for the batch parameters {self.batch_names}", "TS760")
        vals = dict(zip(self.batch_names, batch))
        for n, v in batch_kw.items():
            if n in vals or n not in self.batch_names:
                raise FitError(f"batch value {n!r}: given twice or not a batch parameter of the loss "
                               f"({self.batch_names})", "TS760")
            vals[n] = v
        return vals

    def _micro(self, vals: Dict[str, Any]) -> List[Dict[str, Any]]:
        from ..fitting import FitError

        k = self.k

        def split(x, name):
            if not isinstance(x, torch.Tensor) or x.dim() == 0:
                return [x] * k
            if x.shape[0] % k:
                raise FitError(f"batch value {name} has {x.shape[0]} rows, which does not split into accumulate={k} "
                               "equal micro batches", "TS823")
            return list(x.chunk(k, dim=0))
        cols = {n: split(v, n) for n, v in vals.items()}
        return [{n: c[m] for n, c in cols.items()} for m in range(k)]

    def __call__(self, ts, *batch, **batch_kw):
        from ..fitting import StepResult
        from .pipeline import sharded_update

        t0 = time.perf_counter()
        st, comm = self.step, self.comm
        meet_first_step(comm, self, "layer sharded step")      # before the first collective
        st._replicas_hold_equal_batches(batch, batch_kw)
        micro = self._micro(self._batch(batch, batch_kw))
        leaves = st._leaves_of(ts.params)
        own = set(st._own)
        owner = st._owner
        L = len(self.layers)
        dev = next((t.device for t in leaves if t.numel()), torch.device("cpu"))
        live = {"gathered": 0, "gradients": 0}
        self.peak = {"gathered": 0, "gradients": 0}

        def note(kind, delta):
            live[kind] += delta
            self.peak[kind] = max(self.peak[kind], live[kind])

        def gather(j):
            ix = self.idx[j]
            mine = [leaves[i] for i in ix if i in own]
            got = gather_owned(comm, [owner[i] for i in ix], [st._p_shapes[i] for i in ix],
                               [st._p_dtypes[i] for i in ix], mine, dev,
                               f"layer {j} parameter all gather (sharded parameters)")
            self.gathers += 1
            full = list(leaves)
            for i, t in zip(ix, got):
                if i not in own:
                    full[i] = t
            extra = sum(_nbytes(t) for i, t in zip(ix, got) if i not in own)
            note("gathered", extra)
            return st._unflatten_params(full)[self.keys[j]], extra

        def met(j, kind, named, call, cot=None):
            # a layer program's first call meets every replica before the next all gather (Step._met): one
            # replica's float64 check can outlast the collectives' timeout (NCCL's watchdog, 600 s)
            args = [named[n] for n in sorted(named)] + ([cot] if cot is not None else [])
            return st._met_fresh((f"layer {j}", kind), args, f"layer {j}'s {kind} first call", call)

        sums: List[Optional[List[torch.Tensor]]] = [None] * L
        loss_sum = None
        reduced: Dict[int, torch.Tensor] = {}
        count = float(self.k * comm.world)
        for m, kw in enumerate(micro):
            inp: Dict[int, Optional[torch.Tensor]] = {}
            h = None
            last_named = None
            last_bytes = 0
            for j, sp in enumerate(self.layers):
                w, nb = gather(j)
                named = sp.inputs(w, h, (), {n: kw[n] for n in sp.batch_names})
                inp[j] = h
                del w
                if j < L - 1:
                    h = met(j, "forward", named, lambda: sp.forward(named))
                    del named
                    note("gathered", -nb)
                else:
                    last_named, last_bytes = named, nb     # the last layer's backward follows at once
            cot = None
            for j in reversed(range(L)):
                sp = self.layers[j]
                if j == L - 1:
                    named, nb = last_named, last_bytes
                    last_named = None
                else:
                    w, nb = gather(j)
                    named = sp.inputs(w, inp[j], (), {n: kw[n] for n in sp.batch_names})
                    del w
                loss_v, grads, cot = met(j, "backward", named, lambda: sp.backward(named, cot), cot)
                del named
                note("gathered", -nb)
                inp.pop(j, None)
                if sums[j] is None:
                    sums[j] = grads if self.k == 1 else [g.clone() for g in grads]
                    note("gradients", sum(g.numel() for g in grads))
                else:
                    sums[j] = [a + g for a, g in zip(sums[j], grads)]
                if loss_v is not None:
                    loss_sum = (loss_v if self.k == 1 else loss_v.clone()) if m == 0 else loss_sum + loss_v
                if m == self.k - 1:
                    ix = self.idx[j]
                    got = reduce_to_owners(comm, [owner[i] for i in ix], sums[j], count,
                                           f"layer {j} gradient reduce scatter over replicas")
                    note("gradients", -sum(g.numel() for g in sums[j]))
                    for i, g in zip(ix, got):
                        if g is not None:
                            reduced[i] = g
                    sums[j] = None
        loss = comm.all_reduce(loss_sum.reshape(1), tuple(range(comm.world)), "native step loss over replicas")
        loss = loss.div_(count).reshape(loss_sum.shape)
        new, loss_r, norm = sharded_update(st, ts, loss, reduced, dev, None, "sharded parameter training step")
        return new, StepResult(ts.step, float(loss_r), float(norm), st.optimizer.lr_at(ts.step), False, None,
                               time.perf_counter() - t0)
