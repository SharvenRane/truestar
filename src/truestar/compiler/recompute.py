"""Recomputation as a verified compiler pass (docs/MEMORY.md).

A training program (forward, loss and backward in one IR program, ``truestar.train``) keeps forward
values alive until the backward reads them. This pass chooses values to drop after their last
forward reader and compute again right before their next reader, until the planned peak fits the
memory budget.

Why the recomputed value is the same bits: the pass works on the compiled program, not on the IR.
A recomputed value is the same compiled step run again: the same kernel binary, the same launch
config (chosen per input shape signature, which does not change), reading inputs that are either
kept (IR values are never mutated, and in place reuse only writes over buffers no later step reads,
which now includes the recompute) or recomputed the same way. Truestar kernels have no atomics, so
the result is bitwise equal. Recomputing at the IR level instead would let fusion put the copy into
a different kernel, with a different summation order. Library steps (cuDNN convolutions) are never
recomputed: cuDNN may pick another algorithm when free memory differs.

Verified: on every check run (the first call, or every call with verify="all") the stored value is
copied aside before the step that drops it, and the recomputed value is compared with it bit for bit;
a difference raises RecomputeMismatchError (TS421) naming the op and line, and nothing is returned.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..ir.core import IRError
from ..kernel import ir as kir
from . import memory as M


def _work(ck, bindings: Dict[str, int]) -> int:
    """Rough cost of a kernel: output elements times the length of its reductions (at least 1)."""
    o = ck.kernel.outputs[0]
    n = 1
    for a in o.axes:
        n *= M.eval_ksize(a.size, bindings)
    red = 0
    for node in kir.walk(o.expr):
        if isinstance(node, kir.Reduce):
            red += M.eval_ksize(node.axis.size, bindings)
    return n * max(1, red)


class _Trial:
    """The plan with another step order, without touching the real plan."""

    def __init__(self, plan, steps):
        self.steps = steps
        self.in_slots, self.template, self.out_slots = plan.in_slots, plan.template, plan.out_slots
        self.opts, self.alias_out, self.path = plan.opts, plan.alias_out, plan.path


def recomputable(st, facts) -> bool:
    """Steps whose rerun gives the same bits: Truestar kernels (deterministic: no atomics, launch
    config fixed per shape), layout copies and dtype adapters (exact copies and casts). Views are not
    worth it (they hold no storage of their own); library, index, host and fallback steps are never
    recomputed (cuDNN may pick another algorithm when free memory differs).

    A kernel with several outputs (an attention kernel that also stores its rows' log sum exp, a
    row reduction that stores its row statistic beside the elementwise output) is recomputable too:
    its rerun writes every output again, each into a new buffer, with the same bits. The planner
    sees all of them written at the recompute (memory.step_io of the producer), so a stored sibling
    output's life ends at its last read before the recompute and later readers read the new copy;
    check runs compare every one of them with the stored value (TS421)."""
    from . import runtime as R
    if type(st) in (R.KernelStep, R.MultiKernelStep, R.ConvTailStep):
        return True
    if type(st) is R.AdapterStep:
        return True
    if type(st) is R.ImplStep:      # a copy, or a view (no storage: only as part of a chain)
        return True
    return False


def _alias_candidates(at_peak, peak_at, steps, producer, io, reads_of, outs, out_slots, out_bytes, work, chain, R):
    """Candidates for a stored value held over the peak only by views of it: a projection whose
    output is split into q, k and v by reshapes, permutes and selects, read by the attention
    backward through those views alone. The views hold no storage and the value's own slot has no
    reader after the peak, so the walk in apply_recompute finds no candidate for it. Here a view
    live at the peak is followed up its view steps to the step that wrote the storage; that step
    is run again together with every view step that derives an alias from it (in their order)
    before the first reader of any alias after the peak. Each alias is then a view of the new copy,
    and the stored copy is free after its last read before the peak. The rerun has the bits of the
    stored value (the producer is a recomputable step, the views are exact) and check runs compare
    every recomputed value with the stored one (TS421)."""
    def is_view(st):
        return type(st) is R.ImplStep and out_bytes(st) == 0

    bases = set()
    for s in at_peak:
        i = producer.get(s)
        hops = 0
        while i is not None and is_view(steps[i]) and hops < 16:
            ins = io[i][0]
            if len(ins) != 1:
                i = None
                break
            s = ins[0]
            i = producer.get(s)
            hops += 1
        if i is not None and not is_view(steps[i]):
            bases.add(s)
    out = []
    for s in bases:
        i = producer.get(s)
        if i is None or s in outs or i >= peak_at:
            continue
        if any(x in outs for x in io[i][1]):
            continue
        alias, views, frontier = {s}, [], [s]
        while frontier:
            q = frontier.pop()
            for r in reads_of.get(q, []):
                st = steps[r]
                if not (i < r < peak_at) or not is_view(st) or r in views:
                    continue
                if any(o in outs for o in out_slots(st)):
                    continue
                views.append(r)
                for o in out_slots(st):
                    if o not in alias:
                        alias.add(o)
                        frontier.append(o)
        if not views:
            continue
        after = sorted(r for a in alias for r in reads_of.get(a, []) if r > peak_at)
        if not after:
            continue
        rb = after[0]
        vs = [steps[r] for r in sorted(views)]
        last = None
        for depth in (0, 1, 2, 3):
            prods = chain(i, rb, depth, set(alias)) + vs
            if last is not None and len(prods) == len(last):
                break
            last = prods
            est = out_bytes(steps[i])
            out.append((est / sum(work(p) for p in prods), rb, prods))
    return out


def apply_recompute(cp, budget: int, dims: Dict[str, int], max_rounds: int = 2000,
                exact_per_round: int = 6, floor: bool = False) -> List[Dict[str, Any]]:
    """Insert recompute steps into ``cp.plan`` until the planned total at ``dims`` fits ``budget``
    (or nothing more helps; the caller's budget check then raises). Returns what was recomputed.

    Greedy over the values live at the planned peak: each candidate is a value and, when it helps,
    the chain of producers it would otherwise keep alive (up to three levels, like a checkpointed
    segment). Candidates are ranked by bytes freed per unit of recompute work; the best few are
    planned exactly and the best exact gain per work is taken.

    ``floor`` (memory_budget="min"): once nothing lowers the peak of a call that keeps its inputs (the
    budget's walk), the pass goes on lowering the peak of a call that donates them, the way the
    lowest peak is used, and takes a recompute only where the first peak does not rise. Without a
    donation the end of the step holds every updated param and optimizer state beside the old ones,
    and that floor hid every peak below it."""
    from . import runtime as R
    plan = cp.plan
    if not plan.opts.memory_reuse:
        raise IRError("recompute needs memory_reuse=True: a value that is never freed cannot be recomputed later",
                      code="TS1823")
    values, metas = M.input_metas(cp, dims)
    tab = plan.table.evaluate(tuple(values[s] for s in plan.table.symbols))
    base_facts, base_env = M.dry_run(plan, tab, values, metas)
    cov = M.covers_of(base_env)
    facts_of = {id(st): f for st, f in zip(plan.steps, base_facts)}
    dev = plan.opts.device
    resident = sum(M.block_bytes(t.numel() * t.element_size(), dev) for t in M._distinct(plan.template)
                   if t.device.type == dev)
    resident += sum(M.block_bytes(m.numel() * m.element_size(), dev) for m in metas)
    target = budget - resident
    costs: Dict[int, int] = {}
    recompute_facts: Dict[int, Any] = {}     # keyed by the producer's facts (they live as long as the pass)

    def facts_for(steps):
        out = []
        for st in steps:
            if type(st) is R.RecomputeStep:   # new storages of the producer's outputs, never in place
                p = facts_of[id(st.producer)]
                f = recompute_facts.get(id(p))
                if f is None:      # the same writes: a view again, a copy or kernel output new
                    f = recompute_facts[id(p)] = M.StepFacts(list(p.writes))
            else:
                f = facts_of[id(st)]
            out.append(f)
        return out

    in_bytes = [M.block_bytes(m.numel() * m.element_size(), dev) for m in metas]

    def evaluate(steps, live=False, donated=False):
        t = _Trial(plan, steps)
        return M.walk(t, facts_for(steps), M.schedule(t, True), donated=donated, clone_outputs=cp._clone,
                      want_live=live, covers=cov, input_bytes=in_bytes if donated else ())

    def out_slots(st):
        """Every slot the step writes: one, or each output of a kernel with several."""
        if type(st) is R.AdapterStep:
            return [st.dst]
        return list(st.outs) if type(st) in (R.MultiKernelStep, R.ConvTailStep) else [st.out]

    def out_bytes(st):
        return sum(b for _, b, _ in facts_of[id(st)].writes)

    def work(st):
        k = id(st)
        if k not in costs:
            costs[k] = _work(st.ck, values) if isinstance(st, R.KernelStep) else max(1, out_bytes(st) // 4)
        return costs[k]

    steps = list(plan.steps)
    w = evaluate(steps, live=True)
    chosen: List[Dict[str, Any]] = []
    outs = set(plan.out_slots)
    rounds = 0
    names = None
    donated = False    # floor, second part: the walk of a call that donates its inputs
    cap = None         # and the peak without the donation, which a recompute may not raise
    while (donated or w.peak > target) and rounds < max_rounds:
        rounds += 1
        peak_at = w.peak_step
        live, io = M.ranges(_Trial(plan, steps))
        producer: Dict[int, int] = {}
        for i, st in enumerate(steps):
            if type(st) is not R.RecomputeStep and recomputable(st, facts_of[id(st)]):
                for o in out_slots(st):
                    producer[o] = i
        reads_of: Dict[int, List[int]] = {}
        for i, (reads, _) in enumerate(io):
            for s in reads:
                reads_of.setdefault(s, []).append(i)

        def alive_at(q, at):
            return any(a < at <= b for a, b in live.get(q, ()))

        def chain(i, rb, depth, seen):
            """Producer steps to run again before rb, dependencies first."""
            pre = []
            for q in io[i][0]:
                j = producer.get(q)
                if depth > 0 and j is not None and q not in outs and q not in seen and not alive_at(q, rb):
                    seen.add(q)
                    pre += chain(j, rb, depth - 1, seen)
            return pre + [steps[i]]

        at_peak = {s for slots, _ in w.live_at_peak for s in slots}
        cands = []
        for s in at_peak:
            i = producer.get(s)
            if i is None or s in outs or i >= peak_at:
                continue
            st = steps[i]
            if any(x in outs for x in io[i][1]):
                continue
            after = [r for r in reads_of.get(s, []) if r > peak_at]
            if not after:
                continue
            rb = after[0]
            last = None
            for depth in (0, 1, 2, 3, 4, 5):
                prods = chain(i, rb, depth, {s})
                if last is not None and len(prods) == len(last):
                    break
                last = prods
                # estimate: bytes no longer stored over the peak, per unit of work
                est = sum(out_bytes(p) for p in prods if any(o in at_peak for o in out_slots(p)))
                if est <= 0:
                    continue
                cands.append((est / sum(work(p) for p in prods), rb, prods))
        cands += _alias_candidates(at_peak, peak_at, steps, producer, io, reads_of, outs, out_slots, out_bytes,
                                   work, chain, R)
        cands.sort(key=lambda c: -c[0])
        best = None
        for k, (_, rb, prods) in enumerate(cands):
            if best is not None and k >= exact_per_round:
                break
            trial = steps[:rb] + [R.RecomputeStep(p) for p in prods] + steps[rb:]
            tw = evaluate(trial, donated=donated)
            gain = w.peak - tw.peak
            if gain <= 0 or (cap is not None and evaluate(trial).peak > cap):
                continue
            score = gain / sum(work(p) for p in prods)
            if best is None or score > best[0]:
                best = (score, rb, trial, tw, prods)
        if best is None:
            if floor and not donated:
                donated, cap = True, w.peak
                w = evaluate(steps, live=True, donated=True)
                continue
            break
        _, rb, steps, w, prods = best
        w = evaluate(steps, live=True, donated=donated)
        if names is None:
            names = M._names(plan)
        for st in prods:
            name, src = names.get(out_slots(st)[0], (st.name, ""))
            chosen.append({"value": name, "step": st.name, "kind": st.kind, "ops": st.ops(), "source": src,
                           "bytes": out_bytes(st), "recomputed_before": steps[rb + len(prods)].name,
                           "work": work(st)})
    if chosen:
        plan.steps = steps
        plan.set_schedule(M.schedule(plan, True))
    return chosen
