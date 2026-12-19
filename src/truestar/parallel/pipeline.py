"""Pipeline parallel training for the native step: a stack of stages, micro batches on a schedule all
ranks share (`truestar.pipeline_step`, docs/history/TRAINING_LOG.md, Pipeline parallel).

The model is written twice in the same native functions: the stages (`stage(p, h, ...) -> h`, the last
one `-> loss`) and the loss that calls them in order. The loss is the single device program; the
ranks of one pipeline run its stages, rank s stage s, and hold that stage's parameters and optimizer
state only. With `data_parallel=D` there are D pipelines (D x stages ranks, rank = replica * stages +
stage); the D ranks that run one stage are that stage's data parallel replicas.

One step, for `micro_batches` = k equal micro batches:

1. Every rank follows the same table (`schedule`): at each tick a stage runs one op on one micro
   batch or waits. "F" forwards; "B" takes a micro batch back (the gradient of the stage input, which
   goes to the stage before, and on the one forward one backward schedule also the weight gradients);
   "W" (zero bubble schedule) computes the weight gradients of a micro batch whose "B" ran earlier, in
   a tick the stage would otherwise wait; "FB" is the last stage's forward and "B" in one program. A
   stage keeps only the inputs of the micro batches it has forwarded and not yet finished: its
   backward programs recompute its own forward from that input, so no activation is stored.
2. After a tick the activations and input gradients it produced move one rank on, link by link, in one
   order all ranks share (tick, link, forward before backward), so no two ranks wait for each other.
3. A stage adds its weight gradients over micro batches in micro batch order and divides once by
   k * D: the additions of the single device step with `accumulate=k`. With D replicas the sums of
   the replicas of a stage are added in replica order first (one fixed order all reduce), the
   additions of the data parallel step with D replicas.
4. The update is the sharded gradient update of fitting.Step (sharded.py): every rank computes its
   tensors' shares of the gradient norm with the single device ops, one small all gather over the
   pipeline gives every rank every share and the loss, the norm is combined in parameter order, and
   each rank clips and updates its own tensors.

A step whose programs run their first call float64 checks (the first step, and any step with batch
shapes not seen before, agreed over all ranks by one small maximum) meets neighbour by neighbour
through the key value store before every send and receive of its schedule (`_PairMeet`): one stage's
check can take far longer than the receiving stage waits under the job's collective timeout (NCCL's
watchdog), and a meeting of all ranks inside the schedule would deadlock, because the ranks are at
different ticks. Each pair meets exactly where it would exchange the tensor anyway, in the same order
on both sides, so the meetings add no wait the schedule does not have. A stage whose call raised posts
its code to both neighbours, which stop with ReplicaRefused instead of waiting; the replicas of a stage
meet before their gradient sum too. Steady steps send without meeting.

Every op a rank runs is an op of the single device program on the same values, and every sum has the
single device order, so the step is bitwise `train_step(loss, ..., accumulate=k)` on one device (and,
with D replicas, the data parallel step over D replicas) when the stages compose to the loss
(tests/test_pipeline_step.py). Which schedule runs changes when an op runs, never what it adds, so
the zero bubble schedule gives the bits of the one forward one backward schedule. The cost of storing
no activations: a stage that is not the last runs its forward twice per micro batch, and three times
on the zero bubble schedule, whose "W" also runs the cotangent chain again. On the counting model of
`op_cost` (2 to 8 stages, 1 to 24 micro batches) that extra work is larger than the waiting it fills:
with at least as many micro batches as stages the zero bubble table takes 1.07 to 1.61 times the one
forward one backward table. With stored activations (not built) it takes 0.70 to 1.07 times, so the
placement is not good for many micro batches either. "1f1b" is the default and "zero_bubble" is
correct but not a speedup.

`StageProgram` (one stage's programs and argument binding) is also what the layer sharded step
(sharded.py, `shard=2` with layers) runs layer by layer. Written from this description; no code from
any pipeline scheduler.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .devices import meet_first_step

SCHEDULES = ("1f1b", "zero_bubble")


def schedule(stages: int, micro: int, kind: str = "1f1b") -> List[List[Optional[Tuple[str, int]]]]:
    """The table of a pipeline schedule: `table[tick][stage]` is ("F", m), ("B", m), ("W", m), ("FB",
    m) for the last stage (its forward and "B" are one program) or None (the stage waits).

    "1f1b" (one forward one backward): stage s first forwards min(stages - 1 - s, micro) micro
    batches, then alternates one forward and one backward, then takes the remaining backwards. A "B"
    computes the input gradient and the weight gradients.

    "zero_bubble": the same order of forwards and "B"s, but on every stage after the first a "B"
    computes the input gradient only, which is what the stage before waits for; the weight gradients
    are a "W" of their own, run in micro batch order in the ticks where the stage's next forward or "B"
    is not ready yet, and after its last "B". The first stage has no input gradient, so its "B" stays
    whole.

    An op runs at the first tick after the tick that produced what it reads (the activation from stage
    s - 1, the input gradient from stage s + 1). A pure function of the counts and the kind: every rank
    computes the same table."""
    S, k = int(stages), int(micro)
    if kind not in SCHEDULES:
        raise ValueError(f"[TS1819] schedule {kind!r}: one of {', '.join(SCHEDULES)}")
    seqs: List[List[Tuple[str, int]]] = []
    for s in range(S):
        if s == S - 1:
            seqs.append([("FB", m) for m in range(k)])
            continue
        w = min(S - 1 - s, k)
        seq = [("F", m) for m in range(w)]
        for j in range(k - w):
            seq += [("F", w + j), ("B", j)]
        seq += [("B", m) for m in range(k - w, k)]
        seqs.append(seq)
    if kind == "zero_bubble":
        seqs = _place_weight_passes(seqs, S, k)
    return _ticks(seqs, S, k)


def _deps(s: int, op: str, m: int, S: int) -> List[Tuple[int, Tuple[str, ...], int]]:
    """What (stage, kinds, micro batch) an op of stage s reads from another stage."""
    if op in ("F", "FB"):
        return [] if s == 0 else [(s - 1, ("F", "FB"), m)]
    if op == "B":
        return [(s + 1, ("B", "FB"), m)]
    return []          # "W" reads what its own stage's "B" kept


def _place_weight_passes(seqs, S: int, k: int):
    """Zero bubble: the forwards and "B"s of every stage after the first keep their order, and each
    "B" leaves a "W" of the same micro batch to place. Simulated on the time of `op_cost`: a stage that
    is free runs its next forward or "B" when what it reads is done, else its oldest waiting "W" (micro
    batch order), else waits for the next op to finish anywhere. Returns each stage's op order."""
    free = [0] * S
    end: Dict[Tuple[int, str, int], int] = {}
    pos = [0] * S
    pending: List[List[int]] = [[] for _ in range(S)]
    out: List[List[Tuple[str, int]]] = [[] for _ in range(S)]
    t = 0
    while any(pos[s] < len(seqs[s]) or pending[s] for s in range(S)):
        progressed = False
        for s in range(S):
            if free[s] > t:
                continue
            op = None
            if pos[s] < len(seqs[s]):
                kind_op, m = seqs[s][pos[s]]
                deps = _deps(s, kind_op, m, S)
                if all(any(end.get((q, p, mm), t + 1) <= t for p in ps) for q, ps, mm in deps):
                    op = (kind_op, m)
                    pos[s] += 1
                    if s > 0 and kind_op in ("B", "FB"):
                        pending[s].append(m)
            if op is None and pending[s]:
                op = ("W", pending[s].pop(0))
            if op is None:
                continue
            c = op_cost(s, S, op[0], "zero_bubble")
            end[(s, op[0], op[1])] = t + c
            free[s] = t + c
            out[s].append(op)
            progressed = True
        future = [e for e in list(free) + list(end.values()) if e > t]
        if not progressed and not future:
            raise RuntimeError(f"[TS1822] zero bubble placement for {S} stages and {k} micro batches cannot advance")
        t = min(future) if future else t + 1
    return out


def _ticks(seqs, S: int, k: int) -> List[List[Optional[Tuple[str, int]]]]:
    """Each stage's op order as a table of ticks: an op runs at the first tick after the tick that
    produced what it reads; a "W" runs at the first tick its stage is free."""
    done = {}                                 # (stage, kind, micro batch) -> tick it ran
    pos = [0] * S
    table: List[List[Optional[Tuple[str, int]]]] = []
    t = 0
    while any(pos[s] < len(seqs[s]) for s in range(S)):
        row: List[Optional[Tuple[str, int]]] = [None] * S
        for s in range(S):
            if pos[s] >= len(seqs[s]):
                continue
            op, m = seqs[s][pos[s]]
            if all(any(0 <= done.get((q, p, mm), -1) < t for p in ps) for q, ps, mm in _deps(s, op, m, S)):
                row[s] = (op, m)
        if not any(row):
            raise RuntimeError(f"[TS1822] pipeline schedule for {S} stages and {k} micro batches cannot advance at tick {t}")
        for s, op in enumerate(row):
            if op is not None:
                pos[s] += 1
                done[(s, op[0], op[1])] = t
        table.append(row)
        t += 1
    return table


def op_cost(stage: int, stages: int, op: str, kind: str = "1f1b", recompute: bool = True) -> int:
    """Time units of one op on a counting model of our own (not a measurement): a stage forward, its
    input gradient pass and its weight gradient pass cost one unit each; the first stage has no input
    gradient. `recompute=True` is what `StageProgram` does: no activation is stored, so every backward
    program that is not the last stage's "FB" runs the forward again, and a "W" also runs the
    cotangent chain again. `recompute=False` is a stage that stores its activations (not built)."""
    split = kind == "zero_bubble" and stage > 0
    inp = 1 if stage > 0 else 0
    again = 1 if recompute else 0
    if op == "F":
        return 1
    if op == "W":
        return (again + inp + 1) if recompute else 1
    if op == "B":
        return again + inp + (0 if split else 1)
    if op == "FB":
        return 1 + inp + (0 if split else 1)
    raise ValueError(f"[TS1829] unknown pipeline op {op!r}")


def schedule_time(table, kind: str = "1f1b", recompute: bool = True) -> Tuple[int, float]:
    """(makespan, bubble fraction) of a table on the cost model of `op_cost`: each stage runs its ops in
    table order, an op starts when the stage is free and what it reads is done, transfers take no
    time. The bubble is the share of stage time spent waiting."""
    S = len(table[0]) if table else 0
    free = [0] * S
    end: Dict[Tuple[int, str, int], int] = {}
    busy = [0] * S
    for row in table:
        for s, op in enumerate(row):
            if op is None:
                continue
            kind_op, m = op
            start = free[s]
            if kind_op in ("F", "FB") and s > 0:
                start = max(start, max(end.get((s - 1, p, m), 0) for p in ("F", "FB")))
            if kind_op == "B":
                start = max(start, max(end.get((s + 1, p, m), 0) for p in ("B", "FB")))
            c = op_cost(s, S, kind_op, kind, recompute)
            end[(s, kind_op, m)] = start + c
            free[s] = start + c
            busy[s] += c
    span = max(free) if free else 0
    return span, (1.0 - sum(busy) / (span * S)) if span else 0.0


class StageProgram:
    """One stage of a stack of native functions: its forward program, its backward programs (the
    autodiff of the stage with the cotangent of its output as an input; they recompute the forward)
    and the binding of its arguments. `split=True` also builds the input gradient and the weight
    gradient programs of the zero bubble schedule.

    `label` names the stage in errors ("stage 1", "layer 1"). `want` is [(shape, dtype)] of the
    parameter entry of the loss this stage must read, checked against the stage's own parameters."""

    def __init__(self, fn, index: int, count: int, params: str, static: Dict[str, Any], executor, want,
                 key: str, label: str, split: bool = False):
        from ..fitting import FitError, _leaf_indices
        from ..train import ops as train_ops

        self.fn, self.index, self.label, self.params_name = fn, index, label, params
        self.static = dict(static or {})
        last, first = index == count - 1, index == 0
        self.first, self.last = first, last
        if params not in getattr(fn, "trees", {}) and params not in getattr(fn, "specs", {}):
            raise FitError(f"{label} ({getattr(fn, 'name', fn)}) has no parameter {params!r} for its weights", "TS827")
        c = fn.specialize(**self.static)
        self.compiled = c
        P = c.program
        if c.key_input:
            raise FitError(f"{label} ({fn.name}) draws random numbers; a pipeline step refuses them as the data "
                           "parallel step does (TS823)", "TS827")
        p_idx = _leaf_indices(c.signature, params)
        self.p_in = [P.inputs[i].name for i in p_idx]
        mine = [(tuple(P.inputs[i].type.shape), P.inputs[i].type.dtype) for i in p_idx]
        if mine != list(want):
            raise FitError(f"{label} ({fn.name}) takes parameters {mine} but {params}[{key!r}] of the loss holds "
                           f"{list(want)}: the {label.split()[0]} must read exactly that entry", "TS827")
        names = [v.name for v in P.inputs]
        if not first and "h" not in names:
            raise FitError(f"{label} ({fn.name}) needs a tensor parameter named h: the output of the "
                           f"{label.split()[0]} before it", "TS827")
        if first and "h" in fn.py_signature.parameters:
            raise FitError(f"{label} ({fn.name}) reads the batch, not another {label.split()[0]}: it must not take h",
                           "TS827")
        out0 = P.outputs[0]
        if last and (out0.type.rank != 0 or not out0.type.dtype.is_floating_point):
            raise FitError(f"the last {label.split()[0]} ({fn.name}) must return the loss (a float scalar) first; it "
                           f"returns {out0.type}", "TS827")
        if not last and len(P.outputs) != 1:
            raise FitError(f"{label} ({fn.name}) must return one tensor, the input of the next {label.split()[0]}",
                           "TS827")
        if last:     # the head and loss as one op, as fitting.train_step builds them (bitwise the same step)
            from ..ir.fused_ce import fuse_linear_heads
            P = fuse_linear_heads(P)
        self.program = P
        self.n_fwd = len(P.outputs)
        self.n_p = len(self.p_in)
        self.batch_names = [n for n in fn.py_signature.parameters
                            if n not in (params, "h") and n not in self.static]

        def build(wrt, tag):
            G = train_ops.grad(P, wrt, of=[0], name=f"{tag}_{fn.name}")
            extra = [v.name for v in G.inputs if v.name not in names]
            if (last and extra) or (not last and len(extra) != 1):
                raise FitError(f"internal: the backward program of {label} has cotangent inputs {extra}", "TS827")
            return G, (extra[0] if extra else None)

        wrt = list(self.p_in) + ([] if first else ["h"])
        self.grad_program, self.cot = build(wrt, "stage_grad")
        ex = executor
        self.fwd_run = None if last else ex.prepare(P)
        self.grad_run = ex.prepare(self.grad_program)
        self.b_run = self.w_run = None
        if split and not first:
            self.b_program, _ = build(["h"], "stage_input_grad")
            self.w_program, _ = build(list(self.p_in), "stage_weight_grad")
            self.b_run = ex.prepare(self.b_program)
            self.w_run = ex.prepare(self.w_program)

    def inputs(self, stage_params, h, args=(), kwargs=None) -> Dict[str, torch.Tensor]:
        """The program inputs by name for these weights, the stage input `h` (None for the first) and
        the batch values (positional, in the order of the stage's batch parameters, or by name)."""
        from ..fitting import FitError

        fn = self.fn
        call = dict(kwargs or {})
        call[self.params_name] = stage_params
        if h is not None:
            # bound in the declared dtype for the argument checks; the program reads the tensor the
            # stage before computed (the reference executor carries float64 between ops, and rounding
            # at the link would not be the single device program)
            ht = next(v.type for v in self.program.inputs if v.name == "h")
            call["h"] = h if h.dtype == ht.dtype else h.to(ht.dtype)
        call.update(self.static)
        free = [n for n in fn.py_signature.parameters if n not in call]
        if len(args) > len(free):
            raise FitError(f"{self.label} ({fn.name}) got {len(args)} batch values for its batch parameters {free}",
                           "TS760")
        call.update(dict(zip(free, args)))
        try:
            bound = fn.py_signature.bind(**call)
        except TypeError as e:
            raise FitError(f"bad batch for {self.label} ({fn.name}): {e}", "TS760") from None
        bound.apply_defaults()
        calls = fn.calls
        try:
            tensors = fn._flat_arguments(self.compiled, bound)
        finally:
            fn.calls = calls
        named = {v.name: x for v, x in zip(self.program.inputs, tensors)}
        if h is not None:
            named["h"] = h
        return named

    @staticmethod
    def _call(run, inputs):
        if getattr(run, "binds_symbols", False):
            run.bind(inputs)
        return run(inputs)

    def forward(self, named) -> torch.Tensor:
        """Run the stage's forward on its inputs.

        Args:
            named: the input tensors by value name.

        Returns:
            The stage's output.
        """
        return self._call(self.fwd_run, [named[v.name] for v in self.program.inputs])[0]

    def backward(self, named, cot=None):
        """(loss or None, weight gradients, input gradient or None) of one micro batch."""
        if not self.last:
            named = dict(named)
            named[self.cot] = cot
        outs = self._call(self.grad_run, [named[v.name] for v in self.grad_program.inputs])
        grads = list(outs[self.n_fwd:self.n_fwd + self.n_p])
        h_grad = None if self.first else outs[self.n_fwd + self.n_p]
        return (outs[0] if self.last else None), grads, h_grad

    def backward_input(self, named, cot=None):
        """Zero bubble "B": (loss or None, input gradient)."""
        if not self.last:
            named = dict(named)
            named[self.cot] = cot
        outs = self._call(self.b_run, [named[v.name] for v in self.b_program.inputs])
        return (outs[0] if self.last else None), outs[self.n_fwd]

    def backward_weights(self, named, cot=None) -> List[torch.Tensor]:
        """Zero bubble "W": the weight gradients."""
        if not self.last:
            named = dict(named)
            named[self.cot] = cot
        outs = self._call(self.w_run, [named[v.name] for v in self.w_program.inputs])
        return list(outs[self.n_fwd:self.n_fwd + self.n_p])


def owner_by_entry(loss_fn, params: str, keys: Sequence[str], what: str = "stage") -> List[int]:
    """For a loss whose `params` argument is a dict with one entry per key: the index of the key each
    parameter leaf (in the step's leaf order) belongs to. TS827 when the dict keys are not the keys."""
    from .. import pytree
    from ..fitting import FitError

    tree = loss_fn.trees.get(params)
    if tree is None or tree["kind"] != "dict" or sorted(map(str, tree["keys"])) != sorted(map(str, keys)):
        have = None if tree is None or tree["kind"] != "dict" else list(tree["keys"])
        raise FitError(f"the loss parameter {params!r} must be a dict with one entry per {what}, the {what} keys "
                       f"{list(keys)}; it has {have}. {what.capitalize()} s reads {params}[key of {what} s] and "
                       "nothing else", "TS827")
    owner: List[int] = []
    for key, child in zip(tree["keys"], tree["children"]):
        owner += [list(keys).index(key)] * len(pytree.leaf_paths(child))
    return owner


def sharded_update(st, ts, loss_mean, grads: Dict[int, torch.Tensor], dev, loss_from: Optional[int], what: str):
    """The update of a step whose gradients live with their owners (fitting.Step built with shard=1,
    shard_gradients=True and an owner table): the norm shares, one all gather, the update program.
    Returns (TrainState, loss, norm); the parameters other ranks own keep their stand in."""
    from ..fitting import NonFiniteStep, TrainState

    named = st._state_inputs(ts)
    loss_t = st.program.inputs[[v.name for v in st.program.inputs].index("sync_loss")].type
    named["sync_loss"] = loss_mean if loss_mean is not None else torch.zeros((), dtype=loss_t.dtype, device=dev)
    for i, g in grads.items():
        named[f"sync_grad_{i}"] = g
    st._norm_parts(named, dev, loss_from=loss_from)
    uin = [named[v.name] for v in st.program.inputs]
    # a first call meets every rank before the next step's first collective (Step._met)
    outs = st._met_fresh("update", uin, "the sharded update's first call", lambda: StageProgram._call(st._run, uin))
    outs = st._whole_outputs(outs, named, dev, gather=False)
    loss, norm, bad = outs[0], outs[1], bool(outs[2])
    if bad:
        raise NonFiniteStep(f"{what} {ts.step}: the loss or a gradient is not finite (loss {float(loss):.4g}, grad "
                            f"norm {float(norm):.4g}); the step was not applied", {})
    n = st._n_params
    params = st._unflatten_params(outs[3:3 + n])
    opt = {s: st._unflatten_params(outs[3 + n * (j + 1):3 + n * (j + 2)]) for j, s in enumerate(st._slots)}
    return TrainState(params, opt, ts.step + 1, None, None), loss, norm


def sum_over_replicas(comm, tensors: Sequence[torch.Tensor], what: str) -> List[torch.Tensor]:
    """The rank order sum over all ranks of `comm` of every tensor in the list: one fixed order all
    reduce of one buffer (pieces on 64 entry boundaries, one buffer per dtype), the additions the
    data parallel step's bucket sums make for every entry. Returns fresh views in list order."""
    from .sharded import _ALIGN

    out: List[Optional[torch.Tensor]] = [None] * len(tensors)
    if comm.world == 1:
        return list(tensors)
    group = tuple(range(comm.world))
    pad = lambda k: -(-k // _ALIGN) * _ALIGN   # noqa: E731
    for dt in dict.fromkeys(t.dtype for t in tensors):
        idx = [i for i, t in enumerate(tensors) if t.dtype == dt]
        total = max(_ALIGN, sum(pad(tensors[i].numel()) for i in idx))
        buf = torch.zeros(total, dtype=dt, device=tensors[idx[0]].device)
        off = 0
        for i in idx:
            k = tensors[i].numel()
            buf[off:off + k] = tensors[i].reshape(-1)
            off += pad(k)
        name = str(dt).replace("torch.", "")
        red = comm.all_reduce(buf, group, f"{what} ({name}, {total} entries)")
        off = 0
        for i in idx:
            k = tensors[i].numel()
            out[i] = red[off:off + k].view(tensors[i].shape)
            off += pad(k)
    return out


class _PairMeet:
    """The neighbour meetings of one first call pipeline step (module docstring). ``comm`` is the
    pipeline's communicator, ``r`` this stage. Every meeting goes through ``comm.rendezvous`` with the
    two ranks of one link, which counts meetings per pair, so a middle stage meeting the stage before it
    and the stage after it keeps both counts equal on both sides."""

    def __init__(self, comm, r: int, S: int, dp=None) -> None:
        from ..fitting import FIRST_CALL_WAIT_S

        self.comm, self.r, self.S, self.wait = comm, r, S, FIRST_CALL_WAIT_S
        self.dp, self.dp_met = dp, False      # the replicas of this stage (data_parallel > 1), met yet?

    def before(self, peer: int, what: str) -> None:
        """Meet ``peer`` before the send or receive ``what``; raise ReplicaRefused when it refused."""
        from ..fitting import ReplicaRefused

        got = self.comm.rendezvous(f"{what} (pipeline first call)", self.wait, tuple(sorted((self.r, peer))))
        if got is not None:
            rr, code, msg = got
            raise ReplicaRefused(f"pipeline rank {rr} refused its first call, so stage {self.r} stops too: {msg}",
                                 code, rr)

    def refuse(self, exc: BaseException) -> None:
        """Post this stage's error to both neighbours' next meeting with it, so neither waits for a
        tensor that will not come. A neighbour that already stopped never reads it."""
        from ..fitting import _code_of

        note = (_code_of(exc), f"{type(exc).__name__}: {exc}")
        for peer in (self.r - 1, self.r + 1):
            if 0 <= peer < self.S:
                try:
                    self.comm.rendezvous(f"stage {self.r} refused (pipeline first call)", self.wait,
                                         tuple(sorted((self.r, peer))), refusal=note)
                except Exception:  # noqa: BLE001 (the store itself failed: the first error is the one raised)
                    pass
        if self.dp is not None and not self.dp_met:
            self.dp_met = True
            try:
                self.dp.rendezvous(f"stage {self.r} replica refused (pipeline first call)", self.wait, refusal=note)
            except Exception:  # noqa: BLE001 (as above)
                pass


class PipelineStep:
    """One pipeline parallel training step (see the module docstring). Build it with
    `truestar.pipeline_step`."""

    def __init__(self, loss_fn, stages: Sequence[Tuple[str, Any]], optimizer, comm, *, micro_batches: int,
                 params: str = "p", clip: Optional[float] = None, clip_value: Optional[float] = None,
                 clip_norm_type: float = 2.0, executor=None, static: Optional[Dict[str, Any]] = None,
                 data_parallel: int = 1, schedule_kind: str = "1f1b"):
        from ..fitting import FitError, Step
        from .devices import GroupView

        self.k, self.S, self.D = int(micro_batches), len(stages), int(data_parallel)
        if self.k < 1:
            raise FitError(f"micro_batches must be at least 1, got {micro_batches}", "TS827")
        if self.D < 1:
            raise FitError(f"data_parallel must be at least 1 replica per stage, got {data_parallel}", "TS827")
        if schedule_kind not in SCHEDULES:
            raise FitError(f"schedule {schedule_kind!r}: one of {', '.join(SCHEDULES)}", "TS827")
        if comm.world != self.S * self.D:
            per = f"{self.S} stages times {self.D} replicas" if self.D > 1 else f"{self.S} pipeline stages"
            raise FitError(f"{per} need {self.S * self.D} ranks, one each; the communicator has {comm.world}",
                           "TS827")
        if self.S == 1:
            raise FitError("one stage is the single device step: use truestar.train_step(loss, ..., "
                           f"accumulate={self.k}" + (", data_parallel=comm)" if self.D > 1 else ")"), "TS827")
        self.base = comm
        self.rank, self.replica = comm.rank % self.S, comm.rank // self.S
        if self.D > 1:
            self.comm = GroupView(comm, [self.replica * self.S + s for s in range(self.S)])
            self.dp = GroupView(comm, [d * self.S + self.rank for d in range(self.D)])
        else:
            self.comm, self.dp = comm, None
        keys = [k for k, _ in stages]
        owner = owner_by_entry(loss_fn, params, keys)
        self.keys, self.params_name = keys, params
        self.kind = schedule_kind
        # the update: fitting.Step's sharded gradient update, a rank owning the tensors of its stage
        self.step = Step(loss_fn, optimizer, params=params, clip=clip, clip_value=clip_value,
                         clip_norm_type=clip_norm_type, executor=executor, static=static, data_parallel=self.comm,
                         shard=1, shard_gradients=True, _owner=owner, _prepare_grad=False)
        self.table = schedule(self.S, self.k, schedule_kind)
        st = self.step
        want = [(st._p_shapes[i], st._p_dtypes[i]) for i in st._own]
        self.stage = StageProgram(stages[self.rank][1], self.rank, self.S, params, static or {}, st.executor, want,
                                  keys[self.rank], f"stage {self.rank}", split=schedule_kind == "zero_bubble")
        self.fn = self.stage.fn
        self.program, self.grad_program = self.stage.program, self.stage.grad_program
        self.held_peak = 0

    # ------------------------------------------------------------------ state

    def init(self, params) -> Any:
        """The state before the first step from the whole parameter tree (every rank builds the same
        one): this rank keeps its stage's tensors and optimizer slots, an empty tensor stands in every
        other place."""
        from ..fitting import TrainState

        own = set(self.step._own)
        leaves = self.step._leaves_of(params)
        kept = [t if i in own else torch.empty(0, dtype=t.dtype) for i, t in enumerate(leaves)]
        tree = self.step._unflatten_params(kept)
        return TrainState(tree, self.step._owned_slots(params), 0, None, None)

    def gather_state(self, ts):
        """The whole training state (every stage's parameters and optimizer state) on every rank of
        this pipeline: all gathers over the pipeline, so every rank calls it. What
        `train_step(loss, ...)` holds after the same steps."""
        from ..fitting import TrainState
        from .sharded import gather_owned

        st = self.step
        leaves = st._leaves_of(ts.params)
        mine = [leaves[i] for i in st._own]
        full = gather_owned(self.comm, st._owner, st._p_shapes, [t.dtype for t in leaves], mine,
                            mine[0].device if mine else None, "pipeline parameters all gather over stages")
        whole = st.gather_state(ts)
        return TrainState(st._unflatten_params(full), whole.opt, ts.step, None, None)

    # ------------------------------------------------------------------ one step

    def _micro(self, batch, batch_kw):
        k = self.k
        from ..fitting import FitError

        def split(x, name):
            if not isinstance(x, torch.Tensor) or x.dim() == 0:
                return [x] * k
            if x.shape[0] % k:
                raise FitError(f"batch value {name} has {x.shape[0]} rows, which does not split into "
                               f"micro_batches={k} equal micro batches", "TS823")
            return list(x.chunk(k, dim=0))
        cols = [split(x, f"#{i}") for i, x in enumerate(batch)]
        kws = {n: split(x, n) for n, x in batch_kw.items()}
        return [(tuple(c[m] for c in cols), {n: v[m] for n, v in kws.items()}) for m in range(k)]

    def _first_call_meet(self, batch, batch_kw) -> Optional[_PairMeet]:
        """The neighbour meetings when this step runs first call checks on some rank, else None.
        A rank sees only its own batch (a middle stage none), so the ranks agree with one maximum of
        their flags over all ranks; the first step needs no agreement (every rank is new). Only
        communicators with a key value store meet (real ranks); simulated ranks run as before."""
        base = self.base
        root = getattr(base, "base", base)
        if getattr(base, "world", 1) < 2 or getattr(root, "rendezvous", None) is None:
            return None
        vals = list(batch) + [batch_kw[n] for n in sorted(batch_kw)]
        new = self.step._fresh_call("pipeline step", vals)
        first = not self.__dict__.get("_stepped", False)
        self._stepped = True
        if not first:
            flag = torch.tensor([1 if new else 0], dtype=torch.int64)
            got = base.all_reduce_maximum(flag, tuple(range(base.world)), "pipeline first call agreement")
            new = bool(int(got.reshape(-1)[0]))
        return _PairMeet(self.comm, self.rank, self.S, self.dp) if (first or new) else None

    def __call__(self, ts, *batch, **batch_kw):
        t0 = time.perf_counter()
        meet_first_step(self.base, self, "pipeline step")   # every rank, before the first send
        meet = self._first_call_meet(batch, batch_kw)
        if meet is None:
            return self._step(ts, t0, None, batch, batch_kw)
        try:
            return self._step(ts, t0, meet, batch, batch_kw)
        except BaseException as exc:
            meet.refuse(exc)
            raise

    def _step(self, ts, t0, meet, batch, batch_kw):
        from ..fitting import ReplicaRefused, StepResult

        st, comm, r, S = self.step, self.comm, self.rank, self.S
        stage = self.stage
        last = r == S - 1
        micro = self._micro(batch, batch_kw)
        stage_params = ts.params[self.keys[r]]
        h_in: Dict[int, torch.Tensor] = {}      # inputs of the micro batches forwarded and not yet finished
        cot: Dict[int, torch.Tensor] = {}       # zero bubble: input gradients kept for the "W" of a micro batch
        loss_sum, grad_sums = None, None
        split = stage.w_run is not None
        n_loss = n_grad = 0
        inflight = 0

        def add_grads(grads):
            nonlocal grad_sums, n_grad
            if n_grad == 0:            # micro batch order: the additions of the single device step
                grad_sums = grads if self.k == 1 else [g.clone() for g in grads]
            else:
                grad_sums = [a + g for a, g in zip(grad_sums, grads)]
            n_grad += 1

        def add_loss(v):
            nonlocal loss_sum, n_loss
            loss_sum = (v if self.k == 1 else v.clone()) if n_loss == 0 else loss_sum + v
            n_loss += 1

        for row in self.table:
            op = row[r]
            send_f = send_b = None
            if op is not None:
                kind, m = op
                named = stage.inputs(stage_params, h_in.get(m) if r else None, *micro[m])
                if kind == "F":
                    send_f = stage.forward(named)
                    inflight += 1
                    self.held_peak = max(self.held_peak, inflight)   # forwarded and not yet finished
                elif kind == "W":
                    add_grads(stage.backward_weights(named, cot.pop(m, None)))
                    h_in.pop(m, None)
                    if not last:
                        inflight -= 1
                elif split:                         # zero bubble "B" or "FB": the input gradient only
                    loss_v, send_b = stage.backward_input(named, None if last else cot[m])   # cot kept for "W"
                    if last:
                        add_loss(loss_v)
                else:
                    loss_v, grads, send_b = stage.backward(named, None if last else cot.pop(m))
                    add_grads(grads)
                    if last:
                        add_loss(loss_v)
                    if r:
                        h_in.pop(m)
                    if not last:
                        inflight -= 1
            # what this tick produced moves one rank on: link by link, forward before backward
            for link in (r - 1, r):
                if link < 0 or link >= S - 1:
                    continue
                f_op, b_op = row[link], row[link + 1]
                if f_op is not None and f_op[0] == "F":
                    if meet is not None:
                        meet.before(r + 1 if link == r else r - 1, f"activation of micro batch {f_op[1]}, link {link}")
                    if link == r:
                        comm.send(send_f, r + 1, f"pipeline activation of micro batch {f_op[1]}, stage {r} to {r + 1}")
                    else:
                        h_in[f_op[1]] = comm.recv(r - 1, f"pipeline activation of micro batch {f_op[1]}, stage "
                                                         f"{r - 1} to {r}")
                if b_op is not None and b_op[0] in ("B", "FB"):
                    if meet is not None:
                        meet.before(r + 1 if link == r else r - 1,
                                    f"input gradient of micro batch {b_op[1]}, link {link}")
                    if link == r:
                        cot[b_op[1]] = comm.recv(r + 1, f"pipeline input gradient of micro batch {b_op[1]}, stage "
                                                        f"{r + 1} to {r}")
                    else:
                        comm.send(send_b, r - 1, f"pipeline input gradient of micro batch {b_op[1]}, stage {r} to "
                                                 f"{r - 1}")
        count = float(self.k * self.D)
        ref = grad_sums[0] if grad_sums else None
        dev = ref.device if ref is not None else torch.device("cpu")
        if self.dp is not None:
            # the replicas of this stage: the sums of their micro batch sums in replica order
            if meet is not None:       # the replicas of this stage may finish their first calls apart
                meet.dp_met = True
                got = self.dp.rendezvous(f"pipeline stage {r} replicas before their gradient sum (first call)",
                                         meet.wait)
                if got is not None:
                    raise ReplicaRefused(f"replica rank {got[0]} of stage {r} refused its first call: {got[2]}",
                                         got[1], got[0])
            both = list(grad_sums) + ([loss_sum.reshape(1)] if last else [])
            both = sum_over_replicas(self.dp, both, f"pipeline stage {r} gradient sum over {self.D} replicas")
            grad_sums = both[:len(grad_sums)]
            if last:
                loss_sum = both[-1].reshape(loss_sum.shape)
        grads = {i: g / count for i, g in zip(st._own, grad_sums)}
        new, loss, norm = sharded_update(st, ts, (loss_sum / count) if last else None, grads, dev, S - 1,
                                         "pipeline training step")
        return new, StepResult(ts.step, float(loss), float(norm), st.optimizer.lr_at(ts.step), False, None,
                               time.perf_counter() - t0)


def pipeline_step(loss_fn: Any, stages: Sequence[Tuple[str, Any]], optimizer: Any, comm: Any, *,
                  micro_batches: int, params: str = "p", clip: Optional[float] = None,
                  clip_value: Optional[float] = None, clip_norm_type: float = 2.0, executor: Any = None, static: Optional[Dict[str, Any]] = None,
                  data_parallel: int = 1, schedule: str = "1f1b") -> PipelineStep:
    """A pipeline parallel training step over ``len(stages)`` ranks, bitwise the single device accumulated step.

    With ``data_parallel`` replicas of every stage it runs over ``len(stages) * data_parallel`` ranks, rank =
    replica * stages + stage (docs/history/TRAINING_LOG.md, Pipeline parallel). Each rank holds its stage's
    parameters and optimizer state only. Each rank calls ``step(ts, *its batch values)``: stage 0 the inputs, the
    last stage the targets, the others nothing; replica d its own rows. The result is bitwise
    ``train_step(loss_fn, optimizer, accumulate=micro_batches)`` on one device, and with replicas the data parallel
    step over that many replicas, provided the stages compose to the loss.

    Args:
        loss_fn: the single device loss, a native function whose ``params`` argument is a dict with one entry per
            stage and whose body calls the stages in order.
        stages: ``[(key, stage_fn), ...]``; ``stage_fn`` is a native function ``(p, ...batch values) -> h`` for the
            first, ``(p, h) -> h`` between, ``(p, h, ...batch values) -> loss`` for the last, ``p`` being
            ``params[key]``. A stage must not draw random numbers.
        optimizer: a ``truestar.optim`` optimizer.
        comm: a ``DeviceComm`` with a group for every pipeline, every pair of neighbours in it and every stage's
            replicas (``truestar.parallel.devices.make_pipeline_groups(world, stages)``).
        micro_batches: the rank's batch values are split into that many equal micro batches.
        params: default "p"; the loss parameter holding the per stage dict.
        clip: default None; the largest global gradient norm (the canonical norm, computed over all stages).
        clip_value: default None; clamp every gradient entry instead.
        clip_norm_type: default 2.0; 1, 2 or inf.
        executor: default None, "reference"; or "cpu", "cuda" and so on, as ``train_step``.
        static: default None; values of the loss function's static parameters.
        data_parallel: default 1; replicas of every stage.
        schedule: default "1f1b"; "1f1b" or "zero_bubble" (the same bits, other ticks).
    Returns:
        A ``PipelineStep``: ``init(params)`` takes the whole parameter tree and keeps this rank's stage, ``step(ts,
        *batch)`` returns ``(ts, StepResult)``, ``gather_state(ts)`` collects the whole state on every rank, and
        ``table`` and ``held_peak`` describe the schedule.
    Raises:
        TS827 (FitError): when the step cannot be built as given: stages times replicas is not the rank count, the
            loss parameters are not one entry per stage, a stage has the wrong inputs or draws random numbers,
            ``micro_batches`` is below 1, or the schedule is unknown.
        TS823 (FitError): when a rank's batch does not split into ``micro_batches`` equal micro batches.
    Example:
        import os
        import tempfile

        import torch
        import torch.multiprocessing as mp
        import truestar
        from truestar import Tensor, nn, optim
        from truestar.parallel.pipeline import boundary

        first = nn.Sequential(nn.Linear(8, 16), nn.GELU())
        head = nn.Linear(16, 3)
        SPEC = {"a": first.spec, "z": head.spec}


        @truestar.native
        def s_first(p: first.spec, x: Tensor["B", 8]) -> Tensor["B", 16]:
            return boundary(first(p, x))


        @truestar.native
        def s_last(p: head.spec, h: Tensor["B", 16], y: Tensor["B", "i64"]) -> Tensor[()]:
            return nn.cross_entropy(head(p, h), y)


        @truestar.native
        def whole(p: SPEC, x: Tensor["B", 8], y: Tensor["B", "i64"]) -> Tensor[()]:
            return s_last(p["z"], s_first(p["a"], x), y)


        def batches():
            g = torch.Generator().manual_seed(5)
            return [(torch.randn(24, 8, generator=g), torch.randint(0, 3, (24,), generator=g)) for _ in range(3)]


        def init_params():
            return {"a": first.init(seed=0), "z": head.init(seed=1)}


        def rank_main(rank, world, d):
            from truestar.parallel.comm import file_init_method
            from truestar.parallel.devices import DeviceComm, join, leave, make_pipeline_groups

            info = join(rank, world, file_init_method(os.path.join(d, "init")), device="cpu", timeout=60)
            comm = DeviceComm(rank, world, "cpu", info.backend, make_pipeline_groups(world))
            step = truestar.pipeline_step(whole, [("a", s_first), ("z", s_last)], optim.AdamW(lr=1e-2), comm,
                                          micro_batches=2, clip=1.0)
            ts = step.init(init_params())
            losses = []
            for x, y in batches():
                ts, r = step(ts, *((x,) if rank == 0 else (y,)))     # stage 0 reads the inputs, the last the targets
                losses.append(r.loss)
            leave()
            torch.save(losses, os.path.join(d, f"r{rank}.pt"))


        if __name__ == "__main__":
            d = tempfile.mkdtemp()
            mp.spawn(rank_main, args=(2, d), nprocs=2, join=True)
            single = truestar.train_step(whole, optim.AdamW(lr=1e-2), clip=1.0, accumulate=2)
            ts = single.init(init_params())
            want = []
            for x, y in batches():
                ts, r = single(ts, x, y)
                want.append(r.loss)
            for rank in range(2):
                got = torch.load(os.path.join(d, f"r{rank}.pt"))
                assert got == want, (rank, got, want)                  # bitwise the one process accumulated step
    """
    return PipelineStep(loss_fn, stages, optimizer, comm, micro_batches=micro_batches, params=params, clip=clip,
                        clip_value=clip_value, clip_norm_type=clip_norm_type, executor=executor, static=static,
                        data_parallel=data_parallel, schedule_kind=schedule)


def __getattr__(name):
    # `boundary(h)`: what a stage returns so that the single device program stores the value between two
    # stages instead of fusing across them (optim.stored; needed for bitwise equality on compiled executors)
    if name == "boundary":
        from ..optim import stored
        return stored
    raise AttributeError(name)


__all__ = ["PipelineStep", "StageProgram", "pipeline_step", "schedule", "schedule_time", "boundary"]
